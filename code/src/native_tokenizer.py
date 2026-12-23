"""Tokenizer compatibility helpers that preserve native token IDs and spans."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _repair_declared_added_token_ids(tokenizer: Any, model_path: Path) -> dict[str, Any]:
    """Restore added-token IDs declared by a snapshot but remapped by conversion.

    Some remote fast-tokenizer converters append tokens that already occupy reserved
    vocabulary rows. The repair is lossless: it follows tokenizer_config.json and
    never creates an ID outside the model embedding table.
    """
    tokenizer_config_path = model_path / "tokenizer_config.json"
    model_config_path = model_path / "config.json"
    if not tokenizer_config_path.is_file() or not model_config_path.is_file():
        return {"status": "not_applicable", "repaired_tokens": []}
    tokenizer_config = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
    model_config = json.loads(model_config_path.read_text(encoding="utf-8"))
    embedding_rows = int(model_config.get("vocab_size") or 0)
    declarations = tokenizer_config.get("added_tokens_decoder") or {}
    if not embedding_rows or not declarations or not hasattr(tokenizer, "_tokenizer"):
        return {"status": "not_applicable", "repaired_tokens": []}

    repairs: list[tuple[int, str, int]] = []
    for raw_id, record in declarations.items():
        target_id = int(raw_id)
        token = str(record.get("content", ""))
        if not token or target_id >= embedding_rows:
            continue
        observed_id = int(tokenizer.convert_tokens_to_ids(token))
        if observed_id >= embedding_rows:
            repairs.append((target_id, token, observed_id))
    if not repairs:
        return {"status": "not_needed", "repaired_tokens": []}

    from tokenizers import Tokenizer

    backend = json.loads(tokenizer._tokenizer.to_str())
    vocabulary = backend["model"]["vocab"]
    for target_id, token, _observed_id in repairs:
        occupied = next(
            (candidate for candidate, value in vocabulary.items() if value == target_id),
            None,
        )
        if occupied is not None:
            del vocabulary[occupied]
        vocabulary.pop(token, None)
        vocabulary[token] = target_id
        for added in backend.get("added_tokens", []):
            if added.get("content") == token:
                added["id"] = target_id
    tokenizer._tokenizer = Tokenizer.from_str(json.dumps(backend))

    repaired = []
    for target_id, token, observed_id in repairs:
        actual_id = int(tokenizer.convert_tokens_to_ids(token))
        if actual_id != target_id or actual_id >= embedding_rows:
            raise ValueError(f"Failed to restore declared token ID for {token}")
        repaired.append(
            {
                "token": token,
                "declared_id": target_id,
                "converted_id": observed_id,
            }
        )
    return {"status": "repaired_declared_ids", "repaired_tokens": repaired}


def load_native_tokenizer(model_path: Path | str) -> Any:
    from transformers import AutoTokenizer

    resolved = Path(model_path).resolve()
    tokenizer = AutoTokenizer.from_pretrained(resolved, trust_remote_code=True)
    compatibility = _repair_declared_added_token_ids(
        tokenizer, resolved
    )
    if not getattr(tokenizer, "chat_template", None):
        generation_path = resolved / "generation_config.json"
        generation = (
            json.loads(generation_path.read_text(encoding="utf-8"))
            if generation_path.is_file()
            else {}
        )
        user_id = generation.get("user_token_id")
        assistant_id = generation.get("assistant_token_id")
        if user_id is not None and assistant_id is not None:
            user_token = tokenizer.convert_ids_to_tokens(int(user_id))
            assistant_token = tokenizer.convert_ids_to_tokens(int(assistant_id))
            if (
                tokenizer(user_token, add_special_tokens=False)["input_ids"]
                != [int(user_id)]
                or tokenizer(assistant_token, add_special_tokens=False)["input_ids"]
                != [int(assistant_id)]
            ):
                raise ValueError("Native role token does not round-trip through tokenizer")
            tokenizer.chat_template = (
                "{% for message in messages %}"
                "{% if message['role'] == 'system' %}{{ message['content'] }}"
                "{% elif message['role'] == 'user' %}"
                f"{{{{ '{user_token}' + message['content'] }}}}"
                "{% elif message['role'] == 'assistant' %}"
                f"{{{{ '{assistant_token}' + message['content'] }}}}"
                "{% endif %}{% endfor %}"
                "{% if add_generation_prompt %}"
                f"{{{{ '{assistant_token}' }}}}"
                "{% endif %}"
            )
            compatibility = {
                **compatibility,
                "native_chat_template": "derived_from_snapshot_role_token_ids",
                "user_token_id": int(user_id),
                "assistant_token_id": int(assistant_id),
            }
    tokenizer._latenttriad_compatibility = compatibility
    if tokenizer.__class__.__name__ == "InternLM2TokenizerFast":
        compatibility = {
            **compatibility,
            "region_mapping": "native_fast_offsets",
            "region_mapping_validation": "internlm-fast-offset-audit-v1",
        }
        tokenizer._latenttriad_compatibility = compatibility
    tokenizer._latenttriad_region_mapping = "offsets"
    return tokenizer


def _byte_to_character_boundaries(text: str) -> dict[int, int]:
    result = {0: 0}
    byte_position = 0
    for character_position, character in enumerate(text, start=1):
        byte_position += len(character.encode("utf-8"))
        result[byte_position] = character_position
    return result


def tokenize_with_offsets(
    tokenizer: Any,
    text: str,
    *,
    return_tensors: str | None = None,
    add_special_tokens: bool = False,
) -> tuple[Any, list[tuple[int, int]]]:
    """Tokenize text and return exact Python-character offsets.

    Fast tokenizers expose offsets directly. SentencePiece slow tokenizers expose
    exact UTF-8 byte offsets through their proto API; those offsets are converted
    to Python character positions and verified against the tokenizer IDs.
    """
    if getattr(tokenizer, "is_fast", False):
        encoded = tokenizer(
            text,
            return_tensors=return_tensors,
            return_offsets_mapping=True,
            add_special_tokens=add_special_tokens,
        )
        raw_offsets = encoded.pop("offset_mapping")
        if return_tensors is not None:
            raw_offsets = raw_offsets[0].tolist()
        offsets = [tuple(map(int, values)) for values in raw_offsets]
        return encoded, offsets

    sentencepiece = getattr(tokenizer, "sp_model", None)
    if sentencepiece is None or add_special_tokens:
        raise ValueError(
            "Exact offsets require a fast tokenizer or a SentencePiece tokenizer "
            "without automatically inserted special tokens"
        )
    proto = sentencepiece.Encode(text, out_type="proto")
    boundaries = _byte_to_character_boundaries(text)
    offsets = []
    proto_ids = []
    for piece in proto.pieces:
        if piece.begin not in boundaries or piece.end not in boundaries:
            raise ValueError("SentencePiece offset does not lie on a UTF-8 boundary")
        offsets.append((boundaries[piece.begin], boundaries[piece.end]))
        proto_ids.append(int(piece.id))
    encoded = tokenizer(
        text,
        return_tensors=return_tensors,
        add_special_tokens=False,
    )
    raw_ids = encoded["input_ids"]
    token_ids = raw_ids[0].tolist() if return_tensors is not None else list(raw_ids)
    if token_ids != proto_ids:
        raise ValueError("SentencePiece proto IDs differ from tokenizer output")
    return encoded, offsets
