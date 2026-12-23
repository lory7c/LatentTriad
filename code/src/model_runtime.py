"""Shared Hugging Face loading helpers for single- and multi-GPU extraction."""

from __future__ import annotations

import json
import inspect
from pathlib import Path
from typing import Any


DEVICE_MAP_CHOICES = ("single", "auto", "balanced", "balanced_low_0")


def model_context_limit(config: Any) -> int:
    """Return the native context limit across common model-config field names."""
    for name in (
        "max_position_embeddings",
        "model_max_length",
        "max_sequence_length",
        "seq_length",
    ):
        value = getattr(config, name, None)
        if value is not None and int(value) > 0:
            return int(value)
    return 0


def normalized_model_config(
    model_path: Any, *, attn_implementation: str | None = None
) -> Any:
    """Bridge equivalent RoPE field names used by older remote model code."""
    from transformers import AutoConfig

    raw_config_path = Path(model_path) / "config.json"
    raw_config = (
        json.loads(raw_config_path.read_text(encoding="utf-8"))
        if raw_config_path.is_file()
        else {}
    )
    if raw_config.get("model_type") == "phi3" and attn_implementation == "sdpa":
        # Early Phi-3 snapshots force an obsolete remote implementation that
        # rejects SDPA. Current Transformers ships the same architecture with
        # native SDPA support; normalize the legacy LongRoPE schema so that
        # implementation can load the unchanged checkpoint.
        from transformers import Phi3Config

        native_config = dict(raw_config)
        native_config.pop("auto_map", None)
        try:
            config = Phi3Config.from_dict(native_config)
            compatibility = "native_sdpa_same_checkpoint"
        except ValueError:
            # Newer Transformers releases renamed ``type`` to ``rope_type``
            # and moved the original context limit into the LongRoPE mapping.
            # Retry only that schema-equivalent representation.
            rope_scaling = dict(native_config.get("rope_scaling") or {})
            if not rope_scaling or "type" not in rope_scaling:
                raise
            rope_scaling["rope_type"] = rope_scaling.pop("type")
            rope_scaling["original_max_position_embeddings"] = int(
                native_config["original_max_position_embeddings"]
            )
            native_config["rope_scaling"] = rope_scaling
            config = Phi3Config.from_dict(native_config)
            compatibility = "normalized_longrope_schema_same_checkpoint"
        config._latenttriad_phi3_compatibility = compatibility
    else:
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    if attn_implementation is not None:
        # Remote model implementations are inconsistent: modern Transformers
        # reads the private property while InternLM reads the public field.
        config.attn_implementation = attn_implementation
        config._attn_implementation = attn_implementation
    if raw_config.get("rope_scaling") is None:
        if isinstance(getattr(config, "rope_parameters", None), dict):
            return config
        config.rope_scaling = None
        return config
    rope_scaling = getattr(config, "rope_scaling", None)
    if (
        isinstance(rope_scaling, dict)
        and "type" not in rope_scaling
        and "rope_type" in rope_scaling
    ):
        config.rope_scaling = {**rope_scaling, "type": rope_scaling["rope_type"]}
    return config


def parse_max_memory(values: list[str]) -> dict[int | str, str] | None:
    if not values:
        return None
    result: dict[int | str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Maximum memory must use DEVICE=VALUE: {value}")
        key, memory = value.split("=", 1)
        if not key or not memory:
            raise ValueError(f"Maximum memory must use DEVICE=VALUE: {value}")
        normalized: int | str
        if key.isdigit():
            normalized = int(key)
        elif key in {"cpu", "disk"}:
            normalized = key
        else:
            raise ValueError(f"Unsupported maximum-memory device: {key}")
        result[normalized] = memory
    return result


def model_load_kwargs(
    *,
    torch_module: Any,
    dtype: str,
    device: str,
    device_map_mode: str,
    max_memory_values: list[str],
    allow_cpu_offload: bool,
    attn_implementation: str,
    experts_implementation: str | None = None,
) -> dict[str, Any]:
    if device_map_mode not in DEVICE_MAP_CHOICES:
        raise ValueError(f"Unsupported device-map mode: {device_map_mode}")
    max_memory = parse_max_memory(max_memory_values)
    if device_map_mode == "single":
        if max_memory is not None:
            raise ValueError("--max-memory requires a sharded device map")
        device_map: Any = {"": device}
    else:
        device_map = device_map_mode
        if max_memory and not allow_cpu_offload:
            forbidden = {"cpu", "disk"} & set(max_memory)
            if forbidden:
                raise ValueError(
                    "CPU/disk memory requires --allow-cpu-offload diagnostic mode"
                )
    result = {
        "torch_dtype": getattr(torch_module, dtype),
        "device_map": device_map,
        "max_memory": max_memory,
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
        "attn_implementation": attn_implementation,
    }
    if experts_implementation is not None:
        result["experts_implementation"] = experts_implementation
    return result


def load_causal_lm(model_path: Any, load_kwargs: dict[str, Any]) -> Any:
    """Load a causal LM, enabling verified remote SDPA implementations.

    Some Phi-3 snapshots ship a complete ``Phi3SdpaAttention`` implementation
    and dispatch-table entry while leaving ``_supports_sdpa`` false. Modern
    Transformers rejects that internally supported path before model loading.
    This bridge changes only the capability declaration on the dynamically
    loaded class; model files, weights, token IDs, and attention semantics stay
    unchanged.
    """
    from transformers import AutoModelForCausalLM

    attention = load_kwargs.get("attn_implementation")
    config = load_kwargs.get("config")
    model_path = Path(model_path)
    experts_implementation = load_kwargs.get("experts_implementation")
    if (
        experts_implementation is not None
        and getattr(config, "model_type", None) == "qwen3_moe"
    ):
        if experts_implementation != "eager":
            raise ValueError(
                "Formal Qwen3 extraction requires experts_implementation=eager"
            )
        from transformers.models.qwen3_moe.modeling_qwen3_moe import (
            Qwen3MoeSparseMoeBlock,
        )

        forward_source = inspect.getsource(Qwen3MoeSparseMoeBlock.forward)
        eager_markers = ("expert_mask", "for expert_idx in expert_hit", "index_add_")
        if not all(marker in forward_source for marker in eager_markers):
            raise RuntimeError(
                "Installed Qwen3-MoE implementation does not expose the audited "
                "eager expert loop"
            )
        # Transformers 4.56 implements Qwen3-MoE eagerly but does not accept the
        # legacy loader keyword. Record the verified contract on the config and
        # consume only that compatibility keyword before model construction.
        load_kwargs = dict(load_kwargs)
        load_kwargs.pop("experts_implementation")
        config.experts_implementation = "eager"
        config._latenttriad_experts_compatibility = (
            "verified_native_qwen3_moe_eager_loop"
        )
    if attention == "sdpa" and config is not None:
        auto_map = getattr(config, "auto_map", None) or {}
        class_reference = auto_map.get("AutoModelForCausalLM")
        source_path = model_path / "modeling_phi3.py"
        if class_reference and source_path.is_file():
            source = source_path.read_text(encoding="utf-8")
            if (
                "class Phi3SdpaAttention" in source
                and '"sdpa": Phi3SdpaAttention' in source
            ):
                from transformers.dynamic_module_utils import (
                    get_class_from_dynamic_module,
                )

                model_class = get_class_from_dynamic_module(
                    class_reference,
                    str(model_path),
                )
                model_class._supports_sdpa = True
                config._latenttriad_sdpa_compatibility = (
                    "verified_snapshot_implementation"
                )
                return model_class.from_pretrained(model_path, **load_kwargs)
    return AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)


def validate_loaded_device_map(model: Any, *, allow_cpu_offload: bool) -> dict[str, Any]:
    raw = getattr(model, "hf_device_map", None)
    if not raw:
        raw = {"": str(next(model.parameters()).device)}
    normalized = {str(key): str(value) for key, value in raw.items()}
    offloaded = sorted(
        {value for value in normalized.values() if value in {"cpu", "disk"}}
    )
    if offloaded and not allow_cpu_offload:
        raise RuntimeError(
            "Formal extraction forbids CPU/disk offload; observed "
            + ", ".join(offloaded)
        )
    return {
        "device_map": normalized,
        "offloaded_targets": offloaded,
        "formal_gpu_only": not offloaded,
    }


def model_input_device(model: Any):
    embedding = model.get_input_embeddings()
    if embedding is None or not hasattr(embedding, "weight"):
        raise ValueError("Model does not expose an input embedding device")
    device = embedding.weight.device
    if str(device) == "meta":
        raise RuntimeError("Input embedding remains on the meta device")
    return device


def cuda_device_indices(model: Any) -> list[int]:
    values = set()
    raw = getattr(model, "hf_device_map", None) or {}
    for value in raw.values():
        text = str(value)
        if isinstance(value, int):
            values.add(int(value))
        elif text.startswith("cuda:"):
            values.add(int(text.split(":", 1)[1]))
    if not values:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            return []
        if device.type == "cuda":
            values.add(int(device.index or 0))
    return sorted(values)


def synchronize_model(model: Any, torch_module: Any) -> None:
    if not torch_module.cuda.is_available():
        return
    for index in cuda_device_indices(model):
        torch_module.cuda.synchronize(index)
