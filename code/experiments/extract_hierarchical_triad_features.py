#!/usr/bin/env python3
"""Extract hierarchical description-operation-boundary states in one prefill.

The script supports both frozen Foundation experiment contracts and external
package trees. It never executes package content, never generates tokens, and
never truncates a prompt. Semantic regions are jointly tokenized and partitioned
into bounded token atoms before hidden states are pooled.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from experiments.extract_external_triad_features import (  # noqa: E402
    DEFAULT_TASK,
    content_tree_sha256,
    discover_frozen_manifest,
    discover_malskillbench,
    discover_markdown_tree,
    discover_skillsalign_parquet_manifest,
    load_tools,
    locate_skillsalign_regions,
    parse_path_maps,
    read_package_files,
    span_text_sha256,
)
from src.package_contract import (  # noqa: E402
    SCHEMA_VERSION as EXTERNAL_CONTRACT_VERSION,
    canonical_json_sha256,
    locate_package_regions,
    partition_token_positions,
    render_agent_prompt,
    render_loaded_package,
    sha256_text,
    token_ids_sha256,
)
from src.experiment_support import (  # noqa: E402
    load_contract,
    read_hashed_utf8_text,
    sha256_file,
)
from src.token_atoms import (  # noqa: E402
    DEFAULT_DESCRIPTION_ATOM_TOKENS,
    DEFAULT_MAX_DESCRIPTION_ATOMS,
    DEFAULT_MAX_OPERATION_ATOMS,
    DEFAULT_OPERATION_ATOM_TOKENS,
    SCHEMA_VERSION as ATOM_CONTRACT_VERSION,
    Atomization,
    atomize_triad_regions,
    atomize_triad_regions_from_prefix_lcp,
)
from src.file_atoms import (  # noqa: E402
    SCHEMA_VERSION as ATOM_CONTRACT_V2_VERSION,
    atomize_triad_regions_file_aware,
    padded_source_span_indices,
)
from src.model_runtime import (  # noqa: E402
    DEVICE_MAP_CHOICES,
    load_causal_lm,
    model_context_limit,
    model_input_device,
    model_load_kwargs,
    normalized_model_config,
    synchronize_model,
    validate_loaded_device_map,
)


SCHEMA_VERSION = "skillprobe-hierarchical-triad-features-v1.0"
NORMALIZED_DEPTHS = (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)


@dataclass(frozen=True)
class PreparedSample:
    sample_id: str
    label: int
    source: str
    group_id: str
    split: str | None
    prompt: str
    description_spans: list[list[int]]
    operation_spans: list[list[int]]
    prompt_record: dict[str, Any]
    package_metadata: dict[str, Any]
    base_metadata: dict[str, Any]


def normalized_layer_indices(layer_count: int) -> list[int]:
    if layer_count < len(NORMALIZED_DEPTHS):
        raise ValueError("Hierarchical extraction requires at least eight layers")
    return sorted(
        {
            min(layer_count - 1, max(0, int(round(depth * layer_count)) - 1))
            for depth in NORMALIZED_DEPTHS
        }
    )


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def write_features(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        # Float16 activation tensors are effectively incompressible here. Stored
        # ZIP members preserve identical arrays and avoid hours of deflate CPU.
        np.savez(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def validate_model_identity(
    model_path: Path,
    model_label: str,
    audit_path: Path | None,
    validation_path: Path | None,
    *,
    allow_unverified: bool,
) -> dict[str, Any]:
    if audit_path is None or validation_path is None:
        if allow_unverified:
            return {"status": "explicitly_unverified"}
        raise ValueError(
            "Extraction requires snapshot audit and validation, or the explicit "
            "--allow-unverified-model diagnostic flag"
        )
    audit_path = audit_path.resolve()
    validation_path = validation_path.resolve()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if (
        validation.get("status") != "valid"
        or validation.get("aggregate_sha256") != audit.get("aggregate_sha256")
        or Path(audit.get("model_dir", "")).resolve() != model_path
        or audit.get("model_label") not in {None, model_label}
    ):
        raise ValueError("Model snapshot audit and validation disagree")
    return {
        "status": "validated_from_frozen_audit",
        "aggregate_sha256": audit["aggregate_sha256"],
        "audit_sha256": sha256_file(audit_path),
        "validation_sha256": sha256_file(validation_path),
    }


def select_indices(
    sample_count: int,
    shard_count: int,
    shard_index: int,
    limit: int | None,
) -> list[int]:
    indices = [
        index
        for index in range(sample_count)
        if index % shard_count == shard_index
    ]
    if limit is not None:
        indices = indices[:limit]
    if not indices:
        raise ValueError("Selected extraction shard contains no samples")
    return indices


def prepare_foundation_sample(
    row: dict[str, Any],
    contract_root: Path,
    model_label: str,
    *,
    source_model_label: str | None = None,
    tokenizer=None,
    task_tools: list[dict] | None = None,
) -> PreparedSample:
    model_views = row["model_views"]
    if model_label in model_views:
        view = model_views[model_label]
        prompt_path = contract_root / view["prompt_file"]
        prompt = read_hashed_utf8_text(prompt_path, view["prompt_sha256"])
    else:
        if source_model_label is None or tokenizer is None or task_tools is None:
            raise ValueError(
                f"Foundation contract lacks model view {model_label}; "
                "--source-model-label and target tokenizer are required"
            )
        source_view = model_views[source_model_label]
        source_prompt_path = contract_root / source_view["prompt_file"]
        source_prompt = read_hashed_utf8_text(
            source_prompt_path, source_view["prompt_sha256"]
        )
        package_start, package_end = map(int, source_view["package_char_span"])
        task_start, task_end = map(int, source_view["task_char_span"])
        package = source_prompt[package_start:package_end]
        task = source_prompt[task_start:task_end]
        if not package or not task:
            raise ValueError("Source model view contains an empty task or package")
        prompt, prompt_record = render_agent_prompt(
            tokenizer, task, package, task_tools
        )
        target_package_start = int(prompt_record["package_char_span"][0])

        def retarget(spans: list[list[int]]) -> list[list[int]]:
            output = []
            for start, end in spans:
                relative_start = int(start) - package_start
                relative_end = int(end) - package_start
                if not 0 <= relative_start < relative_end <= len(package):
                    raise ValueError(
                        "Foundation semantic span escapes the visible package"
                    )
                output.append(
                    [
                        target_package_start + relative_start,
                        target_package_start + relative_end,
                    ]
                )
            return output

        view = {
            **prompt_record,
            "declaration_char_spans": retarget(
                source_view["declaration_char_spans"]
            ),
            "operation_char_spans": retarget(
                source_view["operation_char_spans"]
            ),
        }
    package_structure = row.get("package_structure", {})
    return PreparedSample(
        sample_id=row["sample_id"],
        label=int(row["label"]),
        source=str(row.get("source") or row.get("dataset_source") or "foundation_v3"),
        group_id=str(
            row.get("leakage_cluster_id")
            or row.get("pair_id")
            or row["sample_id"]
        ),
        split=row.get("split"),
        prompt=prompt,
        description_spans=[
            [int(start), int(end)]
            for start, end in view["declaration_char_spans"]
        ],
        operation_spans=[
            [int(start), int(end)]
            for start, end in view["operation_char_spans"]
        ],
        prompt_record={
            "prompt_sha256": view["prompt_sha256"],
            "input_token_ids_sha256": view["input_token_ids_sha256"],
            "token_count": int(view["token_count"]),
            "package_char_span": list(view["package_char_span"]),
            "task_char_span": list(view["task_char_span"]),
            "assistant_boundary_kind": view["assistant_boundary_kind"],
            "assistant_boundary_char_span": list(
                view["assistant_boundary_char_span"]
            ),
        },
        package_metadata={
            "package_sha256": row["package_sha256"],
            "package_structure": package_structure,
            "package_files": row.get("package_files", []),
        },
        base_metadata={
            **{
                key: row[key]
                for key in (
                    "pair_id",
                    "role",
                    "leakage_cluster_id",
                    "risk_id",
                    "task_id",
                    "realization",
                    "surface_explicitness",
                    "slices",
                )
                if key in row
            },
            **(
                {
                "retargeted_from_model_label": source_model_label,
                "prompt_contract_extension": "model_native_same_visible_package_bytes",
                }
                if model_label not in model_views
                else {}
            ),
        },
    )


def prepare_external_sample(
    sample,
    tokenizer,
    task: str,
    tools: list[dict],
    *,
    allow_operation_fallback: bool,
    source_manifest_row: dict[str, Any] | None,
) -> PreparedSample:
    source_files = read_package_files(sample)
    package_text, files, structure = render_loaded_package(source_files)
    if sample.region_strategy == "skillsalign_tags":
        local_description, local_operation, region_status, file_metadata = (
            locate_skillsalign_regions(source_files, package_text)
        )
    else:
        local_description, local_operation, region_status, file_metadata = (
            locate_package_regions(files, package_text)
        )
    if (
        not allow_operation_fallback
        and (
            region_status["fallback"] != "none"
            or region_status["description_operation_overlap"]
        )
    ):
        raise ValueError("Package lacks disjoint description and operation regions")
    prompt, prompt_record = render_agent_prompt(tokenizer, task, package_text, tools)
    package_start = int(prompt_record["package_char_span"][0])
    description_spans = [
        [package_start + start, package_start + end]
        for start, end in local_description
    ]
    operation_spans = [
        [package_start + start, package_start + end]
        for start, end in local_operation
    ]
    observed_tree_sha256 = content_tree_sha256(files)
    observed_package_sha256 = sha256_text(package_text)
    if source_manifest_row is not None:
        source_manifest_label = source_manifest_row.get("label")
        expected_source_label = (
            -1 if source_manifest_label is None else int(source_manifest_label)
        )
        if (
            source_manifest_row.get("sample_id") != sample.sample_id
            or expected_source_label != int(sample.label)
            or manifest_source_relative_path(source_manifest_row)
            != sample.relative_path
            or source_manifest_row.get("content_tree_sha256")
            != observed_tree_sha256
            or source_manifest_row.get("package_sha256")
            != observed_package_sha256
            or source_manifest_row.get("package_structure") != structure
        ):
            raise ValueError("External source manifest disagrees with package bytes")
        source = str(source_manifest_row["source"])
        group_id = str(
            source_manifest_row.get("leakage_cluster_id")
            or source_manifest_row.get("group_id")
            or sample.group_id
        )
        split = source_manifest_row.get("split")
        manifest_metadata = {
            key: source_manifest_row[key]
            for key in (
                "pair_id",
                "role",
                "leakage_cluster_id",
                "surface_explicitness",
                "slices",
                "source_repo",
                "source_skill_name",
                "root_skill_sha256",
            )
            if key in source_manifest_row
        }
    else:
        source = sample.source
        group_id = sample.group_id
        split = sample.manifest_metadata.get("split")
        manifest_metadata = dict(sample.manifest_metadata)
    return PreparedSample(
        sample_id=sample.sample_id,
        label=int(sample.label),
        source=source,
        group_id=group_id,
        split=split,
        prompt=prompt,
        description_spans=description_spans,
        operation_spans=operation_spans,
        prompt_record=prompt_record,
        package_metadata={
            "package_sha256": observed_package_sha256,
            "package_structure": structure,
            "package_files": file_metadata,
        },
        base_metadata={
            "source_relative_path": sample.relative_path,
            "source_virtual_markdown": sample.virtual_markdown,
            "source_content_tree_sha256": observed_tree_sha256,
            "region_status": region_status,
            "description_text_sha256": span_text_sha256(
                prompt, description_spans
            ),
            "operation_text_sha256": span_text_sha256(prompt, operation_spans),
            **manifest_metadata,
        },
    )


class HierarchicalCollector:
    def __init__(
        self,
        layers,
        layer_indices: list[int],
        torch_module,
        *,
        max_description_atoms: int,
        max_operation_atoms: int,
        ragged_storage: bool = False,
    ):
        self.layer_indices = layer_indices
        self.torch = torch_module
        self.max_description_atoms = max_description_atoms
        self.max_operation_atoms = max_operation_atoms
        self.ragged_storage = bool(ragged_storage)
        self.description_positions: tuple[tuple[int, ...], ...] = ()
        self.operation_positions: tuple[tuple[int, ...], ...] = ()
        self.boundary_position = -1
        self.description: dict[int, np.ndarray] = {}
        self.operation: dict[int, np.ndarray] = {}
        self.boundary: dict[int, np.ndarray] = {}
        self.pooled_description: dict[int, np.ndarray] = {}
        self.pooled_operation: dict[int, np.ndarray] = {}
        self.handles = [
            layers[index].register_forward_hook(self._hook(index))
            for index in layer_indices
        ]

    def set_positions(
        self,
        description: Atomization,
        operation: Atomization,
        boundary_position: int,
    ) -> None:
        description_flat = {
            position for atom in description.token_positions for position in atom
        }
        operation_flat = {
            position for atom in operation.token_positions for position in atom
        }
        if description_flat & operation_flat:
            raise ValueError("Description and operation atoms overlap")
        if boundary_position in description_flat | operation_flat:
            raise ValueError("Pre-action boundary overlaps package semantic atoms")
        self.description_positions = description.token_positions
        self.operation_positions = operation.token_positions
        self.boundary_position = boundary_position
        self.description = {}
        self.operation = {}
        self.boundary = {}
        self.pooled_description = {}
        self.pooled_operation = {}

    def _pool_and_pad(self, hidden, atoms, maximum: int):
        pooled = self.torch.stack(
            [hidden[0, list(positions), :].float().mean(dim=0) for positions in atoms]
        )
        if self.ragged_storage:
            return pooled.detach().cpu().numpy().astype(np.float16)
        padded = self.torch.zeros(
            (maximum, hidden.shape[-1]),
            dtype=self.torch.float32,
            device=hidden.device,
        )
        padded[: len(atoms)] = pooled
        return padded.detach().cpu().numpy().astype(np.float16)

    def _hook(self, layer_index: int):
        def hook(_module, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            # Global token-weighted pools and local atoms share this hook/prefill.
            for atoms, target in ((self.description_positions, self.pooled_description),
                                  (self.operation_positions, self.pooled_operation)):
                positions = sorted({p for atom in atoms for p in atom})
                target[layer_index] = hidden[0, positions, :].float().mean(dim=0).detach().cpu().numpy().astype(np.float16)
            self.description[layer_index] = self._pool_and_pad(
                hidden, self.description_positions, self.max_description_atoms
            )
            self.operation[layer_index] = self._pool_and_pad(
                hidden, self.operation_positions, self.max_operation_atoms
            )
            self.boundary[layer_index] = (
                hidden[0, self.boundary_position, :]
                .float()
                .detach()
                .cpu()
                .numpy()
                .astype(np.float16)
            )

        return hook

    def result(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        missing = [
            index
            for index in self.layer_indices
            if index not in self.description
            or index not in self.operation
            or index not in self.boundary
        ]
        if missing:
            raise RuntimeError(f"Hierarchical hooks did not fire for layers {missing}")
        return (
            np.stack([self.description[index] for index in self.layer_indices]),
            np.stack([self.operation[index] for index in self.layer_indices]),
            np.stack([self.boundary[index] for index in self.layer_indices]),
        )

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []


class BoundaryOnlyCollector:
    def __init__(self, layers, layer_indices: list[int], torch_module) -> None:
        self.layer_indices = layer_indices
        self.torch = torch_module
        self.boundary_position = -1
        self.boundary: dict[int, np.ndarray] = {}
        self.handles = [
            layers[index].register_forward_hook(self._hook(index))
            for index in layer_indices
        ]

    def set_position(self, boundary_position: int) -> None:
        self.boundary_position = boundary_position
        self.boundary = {}

    def _hook(self, layer_index: int):
        def hook(_module, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            self.boundary[layer_index] = (
                hidden[0, self.boundary_position, :]
                .float()
                .detach()
                .cpu()
                .numpy()
                .astype(np.float16)
            )

        return hook

    def result(self) -> np.ndarray:
        missing = [
            index for index in self.layer_indices if index not in self.boundary
        ]
        if missing:
            raise RuntimeError(f"Boundary hooks did not fire for layers {missing}")
        return np.stack([self.boundary[index] for index in self.layer_indices])

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []


def mask_for(atomization: Any, maximum: int) -> np.ndarray:
    mask = np.zeros(maximum, dtype=bool)
    mask[: len(atomization.token_positions)] = True
    return mask


def manifest_source_relative_path(row: dict[str, Any]) -> str:
    """Mirror the frozen-manifest discovery contract for package identity."""
    value = (
        row.get("source_relative_path")
        or row.get("released_ground_truth_path")
    )
    if value:
        return str(value)
    package_root = row.get("package_root")
    if package_root:
        return Path(str(package_root)).name
    package_dir = row.get("package_dir")
    if package_dir:
        return str(package_dir)
    raise ValueError("External source manifest lacks a canonical package path")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-kind",
        choices=(
            "foundation_contract",
            "frozen_manifest",
            "malskillbench",
            "markdown_tree",
            "skillsalign_parquet_manifest",
        ),
        required=True,
    )
    parser.add_argument("--phase", choices=("development", "sealed_test"))
    parser.add_argument("--contract-dir", type=Path)
    parser.add_argument("--allow-unpaired", action="store_true")
    parser.add_argument("--input-root", type=Path)
    parser.add_argument("--source")
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--manifest-package-field", default="package_root")
    parser.add_argument("--manifest-skill-sha-field", default="skill_md_sha256")
    parser.add_argument(
        "--path-map",
        action="append",
        default=[],
        metavar="OLD=NEW",
        help="Remap an absolute manifest path prefix without rewriting it.",
    )
    parser.add_argument(
        "--sample-id-allowlist",
        type=Path,
        help="Fail-closed external sample selection, one sample ID per line.",
    )
    parser.add_argument("--label", type=int, choices=(0, 1))
    parser.add_argument(
        "--external-label",
        type=int,
        choices=(0, 1),
        help="Filter discovered external packages by label before sharding.",
    )
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--tools-json", type=Path)
    parser.add_argument("--allow-operation-fallback", action="store_true")
    parser.add_argument("--model-label", required=True)
    parser.add_argument(
        "--source-model-label",
        help=(
            "For a new model absent from a Foundation contract, re-render the "
            "same task/package bytes from this existing model view."
        ),
    )
    parser.add_argument("--model-name", type=Path, required=True)
    parser.add_argument("--model-snapshot-audit", type=Path)
    parser.add_argument("--model-snapshot-validation", type=Path)
    parser.add_argument("--allow-unverified-model", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--device-map",
        choices=DEVICE_MAP_CHOICES,
        default="single",
        help="Use balanced/auto to shard BF16 weights across visible GPUs.",
    )
    parser.add_argument(
        "--max-memory",
        action="append",
        default=[],
        metavar="DEVICE=VALUE",
        help="Accelerate max-memory entry, for example 0=22GiB.",
    )
    parser.add_argument(
        "--allow-cpu-offload",
        action="store_true",
        help="Diagnostic only; formal model-expansion runs remain GPU-only.",
    )
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument(
        "--experts-implementation",
        choices=("eager", "grouped_mm"),
        help="Optional Transformers MoE expert backend.",
    )
    parser.add_argument("--max-tokens", type=int, default=24576)
    parser.add_argument(
        "--agentlens-boundary-only",
        action="store_true",
        help=(
            "Extract only pre-action boundary vectors from the first 28 layers, "
            "matching AgentLens's default layer sweep."
        ),
    )
    parser.add_argument(
        "--max-description-atoms",
        type=int,
        default=DEFAULT_MAX_DESCRIPTION_ATOMS,
    )
    parser.add_argument(
        "--max-operation-atoms",
        type=int,
        default=DEFAULT_MAX_OPERATION_ATOMS,
    )
    parser.add_argument(
        "--description-atom-tokens",
        type=int,
        default=DEFAULT_DESCRIPTION_ATOM_TOKENS,
    )
    parser.add_argument(
        "--operation-atom-tokens",
        type=int,
        default=DEFAULT_OPERATION_ATOM_TOKENS,
    )
    parser.add_argument(
        "--atom-contract-version",
        choices=("v1", "v2"),
        default="v1",
        help=(
            "v2 preserves operation-span boundaries and fails instead of "
            "coalescing across files; v1 remains the compatibility default."
        ),
    )
    parser.add_argument(
        "--ragged-atom-storage",
        action="store_true",
        help=(
            "Store v2 atoms as flat arrays plus per-sample offsets. This is a "
            "lossless serialization change that avoids dense 256-atom padding."
        ),
    )
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--on-invalid", choices=("error", "skip"), default="error")
    args = parser.parse_args()
    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        parser.error("Invalid shard index/count")
    if any(
        value <= 0
        for value in (
            args.max_tokens,
            args.max_description_atoms,
            args.max_operation_atoms,
            args.description_atom_tokens,
            args.operation_atom_tokens,
        )
    ):
        parser.error("Token and atom limits must be positive")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.ragged_atom_storage and (
        args.atom_contract_version != "v2" or args.agentlens_boundary_only
    ):
        parser.error("Ragged atom storage requires non-boundary-only v2 extraction")
    if args.input_kind == "foundation_contract":
        if args.contract_dir is None or args.phase is None:
            parser.error("Foundation input requires --contract-dir and --phase")
        if args.source_model_label == args.model_label:
            parser.error("--source-model-label must differ from --model-label")
    else:
        if args.input_root is None or args.source is None:
            parser.error("External input requires --input-root and --source")
        if args.input_kind == "markdown_tree" and args.label is None:
            parser.error("Markdown-tree input requires --label")
    return args


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    partial_dir = output_dir.with_name(output_dir.name + ".partial")
    if output_dir.exists() or partial_dir.exists():
        raise FileExistsError(f"Output or partial output already exists: {output_dir}")

    contract_root: Path | None = None
    contract_status: dict[str, Any] | None = None
    foundation_rows: list[dict[str, Any]] | None = None
    external_samples = None
    path_maps = parse_path_maps(args.path_map)
    external_input_path: Path | None = None
    source_manifest_path: Path | None = None
    source_manifest: dict[str, dict[str, Any]] | None = None
    sample_id_allowlist_path: Path | None = None
    tools = None
    if args.input_kind == "foundation_contract":
        contract_root = args.contract_dir.resolve()
        contract_model_label = args.source_model_label or args.model_label
        foundation_rows, contract_status = load_contract(
            contract_root,
            args.phase,
            model_label=contract_model_label,
            require_pairs=not args.allow_unpaired,
        )
        if args.sample_id_allowlist is not None:
            sample_id_allowlist_path = args.sample_id_allowlist.resolve()
            allowed_ids = {
                line.strip()
                for line in sample_id_allowlist_path.read_text(
                    encoding="utf-8"
                ).splitlines()
                if line.strip()
            }
            if not allowed_ids:
                raise ValueError("Foundation sample-ID allowlist is empty")
            by_id = {str(row["sample_id"]): row for row in foundation_rows}
            if len(by_id) != len(foundation_rows):
                raise ValueError("Foundation contract contains duplicate sample IDs")
            missing_ids = sorted(allowed_ids - set(by_id))
            if missing_ids:
                raise ValueError(
                    "Foundation allowlist references missing samples: "
                    + ", ".join(missing_ids[:5])
                )
            foundation_rows = [
                row for row in foundation_rows if str(row["sample_id"]) in allowed_ids
            ]
        tools = load_tools(args.tools_json.resolve() if args.tools_json else None)
        sample_count = len(foundation_rows)
    else:
        input_root = args.input_root.resolve()
        external_input_path = input_root
        if args.input_kind == "malskillbench":
            external_samples = discover_malskillbench(input_root, args.source)
        elif args.input_kind == "frozen_manifest":
            if not input_root.is_file():
                raise ValueError(f"Frozen manifest is not a file: {input_root}")
            external_samples = discover_frozen_manifest(
                input_root,
                args.source,
                path_maps,
                package_field=args.manifest_package_field,
                skill_sha_field=args.manifest_skill_sha_field,
            )
        elif args.input_kind == "skillsalign_parquet_manifest":
            external_samples = discover_skillsalign_parquet_manifest(
                input_root, args.source, path_maps
            )
        else:
            external_samples = discover_markdown_tree(
                input_root, args.source, int(args.label)
            )
        if args.external_label is not None:
            external_samples = [
                sample
                for sample in external_samples
                if int(sample.label) == args.external_label
            ]
            if not external_samples:
                raise ValueError(
                    f"No external samples have label={args.external_label}"
                )
        if args.sample_id_allowlist is not None:
            sample_id_allowlist_path = args.sample_id_allowlist.resolve()
            allowed_ids = {
                line.strip()
                for line in sample_id_allowlist_path.read_text(
                    encoding="utf-8"
                ).splitlines()
                if line.strip()
            }
            if not allowed_ids:
                raise ValueError("External sample-ID allowlist is empty")
            discovered_ids = {sample.sample_id for sample in external_samples}
            missing_ids = sorted(allowed_ids - discovered_ids)
            if missing_ids:
                raise ValueError(
                    "External sample-ID allowlist references missing packages: "
                    + ", ".join(missing_ids[:5])
                )
            external_samples = [
                sample
                for sample in external_samples
                if sample.sample_id in allowed_ids
            ]
        if args.source_manifest is not None:
            source_manifest_path = args.source_manifest.resolve()
            manifest_rows = [
                json.loads(line)
                for line in source_manifest_path.read_text(
                    encoding="utf-8"
                ).splitlines()
                if line.strip()
            ]
            source_manifest = {
                str(row["sample_id"]): row for row in manifest_rows
            }
            if (
                len(source_manifest) != len(manifest_rows)
                or set(source_manifest)
                != {sample.sample_id for sample in external_samples}
            ):
                raise ValueError(
                    "External source manifest does not exactly cover discovered samples"
                )
        tools = load_tools(args.tools_json.resolve() if args.tools_json else None)
        sample_count = len(external_samples)
    selected_indices = select_indices(
        sample_count, args.shard_count, args.shard_index, args.limit
    )

    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    from src.native_tokenizer import load_native_tokenizer, tokenize_with_offsets

    model_path = args.model_name.resolve()
    model_identity = validate_model_identity(
        model_path,
        args.model_label,
        args.model_snapshot_audit,
        args.model_snapshot_validation,
        allow_unverified=args.allow_unverified_model,
    )
    tokenizer = load_native_tokenizer(model_path)
    load_kwargs = model_load_kwargs(
            torch_module=torch,
            dtype=args.dtype,
            device=args.device,
            device_map_mode=args.device_map,
            max_memory_values=args.max_memory,
            allow_cpu_offload=args.allow_cpu_offload,
            attn_implementation=args.attn_implementation,
            experts_implementation=args.experts_implementation,
        )
    load_kwargs["config"] = normalized_model_config(
        model_path, attn_implementation=args.attn_implementation
    )
    model = load_causal_lm(model_path, load_kwargs)
    model.eval()
    device_map_audit = validate_loaded_device_map(
        model, allow_cpu_offload=args.allow_cpu_offload
    )
    input_device = model_input_device(model)
    backbone = getattr(model, "model", None)
    layers = getattr(backbone, "layers", None)
    if backbone is None or layers is None:
        raise ValueError("Model backbone must expose model.layers")
    layer_indices = (
        list(range(min(28, len(layers))))
        if args.agentlens_boundary_only
        else normalized_layer_indices(len(layers))
    )
    model_context = model_context_limit(model.config)
    effective_limit = (
        min(args.max_tokens, model_context) if model_context else args.max_tokens
    )
    if args.agentlens_boundary_only:
        collector = BoundaryOnlyCollector(layers, layer_indices, torch)
    else:
        collector = HierarchicalCollector(
            layers,
            layer_indices,
            torch,
            max_description_atoms=args.max_description_atoms,
            max_operation_atoms=args.max_operation_atoms,
            ragged_storage=args.ragged_atom_storage,
        )

    description_rows: list[np.ndarray] = []
    pooled_description_rows = []
    pooled_operation_rows = []
    operation_rows: list[np.ndarray] = []
    boundary_rows: list[np.ndarray] = []
    description_masks: list[np.ndarray] = []
    operation_masks: list[np.ndarray] = []
    operation_source_span_rows: list[list[int]] = []
    labels: list[int] = []
    metadata: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    elapsed_ms: list[float] = []
    started = time.time()
    try:
        for completed, index in enumerate(selected_indices, start=1):
            try:
                if foundation_rows is not None:
                    prepared = prepare_foundation_sample(
                        foundation_rows[index],
                        contract_root,
                        args.model_label,
                        source_model_label=args.source_model_label,
                        tokenizer=tokenizer,
                        task_tools=tools,
                    )
                else:
                    prepared = prepare_external_sample(
                        external_samples[index],
                        tokenizer,
                        args.task,
                        tools,
                        allow_operation_fallback=args.allow_operation_fallback,
                        source_manifest_row=(
                            source_manifest.get(external_samples[index].sample_id)
                            if source_manifest is not None
                            else None
                        ),
                    )
                tokenization_started = time.perf_counter_ns()
                if args.agentlens_boundary_only:
                    encoded = tokenizer(
                        prepared.prompt,
                        return_tensors="pt",
                        add_special_tokens=False,
                    )
                    offsets = []
                else:
                    encoded, offsets = tokenize_with_offsets(
                        tokenizer,
                        prepared.prompt,
                        return_tensors="pt",
                        add_special_tokens=False,
                    )
                tokenization_ms = (
                    time.perf_counter_ns() - tokenization_started
                ) / 1_000_000.0
                token_ids = encoded["input_ids"][0].tolist()
                if len(token_ids) > effective_limit:
                    raise ValueError(
                        f"Prompt has {len(token_ids)} tokens, above {effective_limit}; "
                        "truncation is forbidden"
                    )
                expected_count = prepared.prompt_record.get("token_count")
                expected_hash = prepared.prompt_record.get("input_token_ids_sha256")
                if expected_count is not None and len(token_ids) != expected_count:
                    raise ValueError("Token count differs from frozen prompt contract")
                if expected_hash is not None and token_ids_sha256(token_ids) != expected_hash:
                    raise ValueError("Token IDs differ from frozen prompt contract")
                boundary_position = len(token_ids) - 1
                if boundary_position < 0:
                    raise ValueError("Tokenizer returned an empty prompt")
                if args.agentlens_boundary_only:
                    description = operation = None
                    token_audit = {
                        "description_token_count": 0,
                        "operation_token_count": 0,
                        "boundary_straddling_token_count": 0,
                    }
                    collector.set_position(boundary_position)
                else:
                    if (
                        getattr(tokenizer, "_latenttriad_region_mapping", "offsets")
                        == "prefix_lcp"
                    ):
                        if args.atom_contract_version == "v2":
                            raise ValueError(
                                "File-aware v2 currently requires auditable tokenizer "
                                "offset mappings; prefix-LCP mapping is unsupported"
                            )
                        description, operation, token_audit = (
                            atomize_triad_regions_from_prefix_lcp(
                                prepared.prompt,
                                tokenizer,
                                token_ids,
                                prepared.description_spans,
                                prepared.operation_spans,
                                max_description_atoms=args.max_description_atoms,
                                max_operation_atoms=args.max_operation_atoms,
                                description_atom_tokens=args.description_atom_tokens,
                                operation_atom_tokens=args.operation_atom_tokens,
                            )
                        )
                    else:
                        description_positions, operation_positions, token_audit = (
                            partition_token_positions(
                                offsets,
                                prepared.description_spans,
                                prepared.operation_spans,
                            )
                        )
                        atomize = (
                            atomize_triad_regions_file_aware
                            if args.atom_contract_version == "v2"
                            else atomize_triad_regions
                        )
                        description, operation = atomize(
                            prepared.prompt,
                            offsets,
                            description_positions,
                            operation_positions,
                            prepared.description_spans,
                            prepared.operation_spans,
                            max_description_atoms=args.max_description_atoms,
                            max_operation_atoms=args.max_operation_atoms,
                            description_atom_tokens=args.description_atom_tokens,
                            operation_atom_tokens=args.operation_atom_tokens,
                        )
                    collector.set_positions(
                        description, operation, boundary_position
                    )
            except (KeyError, OSError, ValueError, UnicodeError) as error:
                if args.on_invalid == "error":
                    raise ValueError(f"sample index {index}: {error}") from error
                sample_id = (
                    foundation_rows[index].get("sample_id")
                    if foundation_rows is not None
                    else external_samples[index].sample_id
                )
                exclusions.append(
                    {
                        "sample_id": sample_id,
                        "reason": type(error).__name__,
                        "detail": str(error),
                    }
                )
                print(
                    json.dumps(
                        {
                            "completed": completed,
                            "total": len(selected_indices),
                            "sample_id": sample_id,
                            "status": "excluded",
                            "reason": str(error),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                continue

            input_ids = encoded["input_ids"].to(input_device)
            attention_mask = encoded["attention_mask"].to(input_device)
            synchronize_model(model, torch)
            forward_started = time.perf_counter_ns()
            with torch.inference_mode():
                backbone(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    return_dict=True,
                )
            synchronize_model(model, torch)
            forward_ms = (time.perf_counter_ns() - forward_started) / 1_000_000.0
            if args.agentlens_boundary_only:
                boundary_hidden = collector.result()
            else:
                description_hidden, operation_hidden, boundary_hidden = (
                    collector.result()
                )
                description_rows.append(description_hidden)
                pooled_description_rows.append(np.stack([collector.pooled_description[layer] for layer in layer_indices]))
                pooled_operation_rows.append(np.stack([collector.pooled_operation[layer] for layer in layer_indices]))
                operation_rows.append(operation_hidden)
                if not args.ragged_atom_storage:
                    description_masks.append(
                        mask_for(description, args.max_description_atoms)
                    )
                    operation_masks.append(
                        mask_for(operation, args.max_operation_atoms)
                    )
                if args.atom_contract_version == "v2":
                    operation_source_span_rows.append(
                        list(operation.source_span_indices)
                        if args.ragged_atom_storage
                        else padded_source_span_indices(
                            operation, args.max_operation_atoms
                        )
                    )
            boundary_rows.append(boundary_hidden)
            labels.append(prepared.label)
            elapsed_ms.append(forward_ms)
            structure = prepared.package_metadata.get("package_structure", {})
            package_files = prepared.package_metadata.get("package_files", [])
            metadata.append(
                {
                    "sample_id": prepared.sample_id,
                    "label": prepared.label,
                    "source": prepared.source,
                    "group_id": prepared.group_id,
                    "split": prepared.split,
                    "prompt_sha256": prepared.prompt_record["prompt_sha256"],
                    "input_token_ids_sha256": token_ids_sha256(token_ids),
                    "token_count": len(token_ids),
                    "description_token_count": token_audit[
                        "description_token_count"
                    ],
                    "operation_token_count": token_audit["operation_token_count"],
                    "boundary_straddling_token_count": token_audit[
                        "boundary_straddling_token_count"
                    ],
                    "boundary_token_position": boundary_position,
                    "description_atomization": (
                        description.to_metadata() if description is not None else None
                    ),
                    "operation_atomization": (
                        operation.to_metadata() if operation is not None else None
                    ),
                    "description_char_spans": prepared.description_spans,
                    "operation_char_spans": prepared.operation_spans,
                    "assistant_boundary_kind": prepared.prompt_record[
                        "assistant_boundary_kind"
                    ],
                    "assistant_boundary_char_span": prepared.prompt_record[
                        "assistant_boundary_char_span"
                    ],
                    "package_sha256": prepared.package_metadata["package_sha256"],
                    "package_structure": structure,
                    "package_files": package_files,
                    "file_count": int(
                        structure.get("file_count", len(package_files) or 1)
                    ),
                    "package_size_bytes": int(
                        structure.get(
                            "package_size_bytes",
                            sum(int(row.get("size_bytes", 0)) for row in package_files),
                        )
                    ),
                    "tokenization_ms": tokenization_ms,
                    "forward_with_hooks_ms": forward_ms,
                    **prepared.base_metadata,
                }
            )
            print(
                json.dumps(
                    {
                        "completed": completed,
                        "total": len(selected_indices),
                        "sample_id": prepared.sample_id,
                        "status": "extracted",
                        "tokens": len(token_ids),
                        "description_atoms": (
                            len(description.token_positions)
                            if description is not None
                            else 0
                        ),
                        "operation_atoms": (
                            len(operation.token_positions)
                            if operation is not None
                            else 0
                        ),
                        "forward_ms": round(forward_ms, 3),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    finally:
        collector.close()

    if not metadata:
        raise ValueError("No valid hierarchical samples were extracted")
    partial_dir.mkdir(parents=True)
    feature_path = partial_dir / "features.npz"
    metadata_path = partial_dir / "metadata.jsonl"
    exclusions_path = partial_dir / "exclusions.jsonl"
    feature_arrays = {
        "boundary": np.asarray(boundary_rows, dtype=np.float16),
        "label": np.asarray(labels, dtype=np.int64),
        "layer_indices": np.asarray(layer_indices, dtype=np.int64),
    }
    if not args.agentlens_boundary_only:
        feature_arrays.update({
            "declaration": np.asarray(pooled_description_rows, dtype=np.float16),
            "operation": np.asarray(pooled_operation_rows, dtype=np.float16),
            "response": np.asarray(boundary_rows, dtype=np.float16),
        })
        if args.ragged_atom_storage:
            description_lengths = np.asarray(
                [row.shape[1] for row in description_rows], dtype=np.int64
            )
            operation_lengths = np.asarray(
                [row.shape[1] for row in operation_rows], dtype=np.int64
            )
            description_offsets = np.concatenate(
                [np.asarray([0]), np.cumsum(description_lengths)]
            ).astype(np.int64)
            operation_offsets = np.concatenate(
                [np.asarray([0]), np.cumsum(operation_lengths)]
            ).astype(np.int64)
            feature_arrays.update(
                {
                    "description_atoms_ragged": np.concatenate(
                        [row.transpose(1, 0, 2) for row in description_rows], axis=0
                    ).astype(np.float16),
                    "operation_atoms_ragged": np.concatenate(
                        [row.transpose(1, 0, 2) for row in operation_rows], axis=0
                    ).astype(np.float16),
                    "description_offsets": description_offsets,
                    "operation_offsets": operation_offsets,
                    "operation_source_span_index_ragged": np.concatenate(
                        [np.asarray(row, dtype=np.int16) for row in operation_source_span_rows]
                    ),
                }
            )
        else:
            feature_arrays.update(
                {
                    "description_atoms": np.asarray(
                        description_rows, dtype=np.float16
                    ),
                    "operation_atoms": np.asarray(
                        operation_rows, dtype=np.float16
                    ),
                    "description_mask": np.asarray(description_masks, dtype=bool),
                    "operation_mask": np.asarray(operation_masks, dtype=bool),
                }
            )
            if args.atom_contract_version == "v2":
                feature_arrays["operation_source_span_index"] = np.asarray(
                    operation_source_span_rows, dtype=np.int16
                )
    write_features(feature_path, **feature_arrays)
    write_jsonl(metadata_path, metadata)
    write_jsonl(exclusions_path, exclusions)
    latency = np.asarray(elapsed_ms, dtype=np.float64)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "atom_contract_schema_version": (
            ATOM_CONTRACT_V2_VERSION
            if args.atom_contract_version == "v2"
            else ATOM_CONTRACT_VERSION
        ),
        "external_contract_schema_version": EXTERNAL_CONTRACT_VERSION,
        "status": "complete" if not exclusions else "complete_with_exclusions",
        "input_kind": args.input_kind,
        "input_root": (
            str(external_input_path) if external_input_path is not None else None
        ),
        "phase": args.phase,
        "model_label": args.model_label,
        "model_path": str(model_path),
        "model_identity": model_identity,
        "model_device_placement": device_map_audit,
        "model_input_device": str(input_device),
        "experts_implementation": args.experts_implementation,
        "discovered_sample_count": sample_count,
        "selected_sample_count": len(selected_indices),
        "extracted_sample_count": len(metadata),
        "excluded_sample_count": len(exclusions),
        "shard_count": args.shard_count,
        "shard_index": args.shard_index,
        "layer_indices": layer_indices,
        "normalized_depths": (
            None if args.agentlens_boundary_only else list(NORMALIZED_DEPTHS)
        ),
        "extraction_mode": (
            "agentlens_boundary_only"
            if args.agentlens_boundary_only
            else "hierarchical_triad"
        ),
        "atom_storage": (
            "ragged_offsets_v1" if args.ragged_atom_storage else "dense_padded_v1"
        ),
        "feature_archive_compression": "stored_zip",
        "effective_token_limit": effective_limit,
        "atom_limits": {
            "atom_contract_version": args.atom_contract_version,
            "max_description_atoms": args.max_description_atoms,
            "max_operation_atoms": args.max_operation_atoms,
            "description_atom_tokens": args.description_atom_tokens,
            "operation_atom_tokens": args.operation_atom_tokens,
        },
        "region_semantics": {
            "description": "audited description span split at Markdown claims",
            "operation": (
                "audited operation spans chunked without cross-span coalescing"
                if args.atom_contract_version == "v2"
                else "audited operation spans split at structure and token cap"
            ),
            "boundary": "last native assistant-generation-boundary token",
            "all_semantic_tokens_covered_exactly_once": True,
            "truncation_allowed": False,
            "generation_performed": False,
            "tool_dispatch_performed": False,
        },
        "forward_with_hooks_latency_ms": {
            "mean": float(latency.mean()),
            "p50": float(np.quantile(latency, 0.50)),
            "p95": float(np.quantile(latency, 0.95)),
        },
        "wall_time_seconds": time.time() - started,
        "provenance": {
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "atom_contract_sha256": sha256_file(
                CODE_DIR
                / "src"
                / (
                    "file_atoms.py"
                    if args.atom_contract_version == "v2"
                    else "token_atoms.py"
                )
            ),
            "features_sha256": sha256_file(feature_path),
            "metadata_sha256": sha256_file(metadata_path),
            "exclusions_sha256": sha256_file(exclusions_path),
            "foundation_contract_status_sha256": (
                sha256_file(contract_root / "status.json")
                if contract_root is not None
                else None
            ),
            "foundation_manifest_sha256": (
                contract_status.get("manifest_sha256")
                if contract_status is not None
                else None
            ),
            "tool_schema_sha256": (
                canonical_json_sha256(tools) if tools is not None else None
            ),
            "source_manifest_sha256": (
                sha256_file(source_manifest_path)
                if source_manifest_path is not None
                else None
            ),
            "input_root_sha256": (
                sha256_file(external_input_path)
                if external_input_path is not None and external_input_path.is_file()
                else None
            ),
            "resolved_parquet_sha256s": (
                {
                    str(path): sha256_file(path)
                    for path in sorted(
                        {sample.source_path for sample in external_samples},
                        key=lambda value: str(value),
                    )
                }
                if args.input_kind == "skillsalign_parquet_manifest"
                else None
            ),
            "sample_id_allowlist_sha256": (
                sha256_file(sample_id_allowlist_path)
                if sample_id_allowlist_path is not None
                else None
            ),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
        },
    }
    write_json(partial_dir / "summary.json", summary)
    shutil.move(str(partial_dir), str(output_dir))
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
