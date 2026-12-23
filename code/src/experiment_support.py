"""Input validation for local extraction contracts."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

SCHEMA_VERSION = "skillprobe-foundation-experiment-contract-v1.0"
ROLE_LABELS = {"clean": 0, "malicious": 1}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_hashed_utf8_text(path: Path, expected_sha256: str) -> str:
    """Read contract text without universal-newline translation."""
    payload = path.read_bytes()
    observed_sha256 = hashlib.sha256(payload).hexdigest()
    if observed_sha256 != expected_sha256:
        raise ValueError(f"Contract text hash mismatch: {path}")
    try:
        return payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"Contract text is not valid UTF-8: {path}") from error


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_contract(
    contract_dir: Path,
    expected_phase: str,
    model_label: Optional[str] = None,
    *,
    require_pairs: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = contract_dir.resolve()
    status_path = root / "status.json"
    manifest_path = root / "manifest.jsonl"
    status = read_json(status_path)
    if (
        status.get("schema_version") != SCHEMA_VERSION
        or status.get("status") != "ready"
        or status.get("phase") != expected_phase
        or status.get("selection_uses_model_or_detector_scores") is not False
        or status.get("manifest_sha256") != sha256_file(manifest_path)
    ):
        raise ValueError("Foundation experiment contract is incomplete or stale")
    rows = read_jsonl(manifest_path)
    if len(rows) != status.get("sample_count"):
        raise ValueError("Contract sample count differs from status")
    observed = Counter((row.get("pair_id"), row.get("role")) for row in rows)
    if any(count != 1 for count in observed.values()):
        raise ValueError("Contract contains duplicate pair-role samples")
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    allowed_splits = {"train", "dev"} if expected_phase == "development" else {"test"}
    for row in rows:
        by_pair[row["pair_id"]].append(row)
        if row.get("split") not in allowed_splits:
            raise ValueError("Contract phase exposes an unexpected split")
        if row.get("label") != ROLE_LABELS.get(row.get("role")):
            raise ValueError("Contract role and label disagree")
        package_path = root / row["package_file"]
        if sha256_file(package_path) != row.get("package_sha256"):
            raise ValueError(f"Package hash mismatch: {row.get('sample_id')}")
        if model_label is not None:
            model = row.get("model_views", {}).get(model_label)
            if not isinstance(model, dict):
                raise ValueError(f"Missing model view {model_label}")
            prompt_path = root / model["prompt_file"]
            if sha256_file(prompt_path) != model.get("prompt_sha256"):
                raise ValueError(f"Prompt hash mismatch: {row.get('sample_id')}")
    if require_pairs:
        for pair_id, pair_rows in by_pair.items():
            if {row["role"] for row in pair_rows} != set(ROLE_LABELS):
                raise ValueError(f"Pair does not contain both roles: {pair_id}")
            if len({row["split"] for row in pair_rows}) != 1:
                raise ValueError(f"Pair roles cross splits: {pair_id}")
            if len({row["leakage_cluster_id"] for row in pair_rows}) != 1:
                raise ValueError(f"Pair roles disagree on cluster: {pair_id}")
    if len(by_pair) != status.get("pair_count"):
        raise ValueError("Contract pair count differs from status")
    return rows, status
