#!/usr/bin/env python3
"""Hash and validate a local Hugging Face model snapshot without loading it."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any


AUDIT_SCHEMA = "divergeguard-local-model-snapshot-audit-v1.0"
VALIDATION_SCHEMA = "divergeguard-local-model-snapshot-validation-v1.0"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def aggregate_sha256(rows: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(str(row["path"]).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(row["size"]).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(row["sha256"]).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def snapshot_files(root: Path) -> list[Path]:
    excluded_parts = {".cache", ".git", "__pycache__"}
    files = [
        path
        for path in root.rglob("*")
        if path.is_file()
        and not excluded_parts.intersection(path.relative_to(root).parts)
        and not path.name.endswith((".lock", ".tmp", ".incomplete"))
    ]
    if not files:
        raise ValueError(f"Model snapshot is empty: {root}")
    return sorted(files, key=lambda path: path.relative_to(root).as_posix())


def verify_weight_index(root: Path, files: list[Path]) -> dict[str, Any]:
    safetensor_indices = sorted(root.glob("*.safetensors.index.json"))
    safetensor_shards = sorted(root.glob("*.safetensors"))
    bin_indices = sorted(root.glob("*.bin.index.json"))
    bin_shards = sorted(root.glob("*.bin"))
    if safetensor_shards:
        indices = safetensor_indices
        shards = safetensor_shards
        weight_format = "safetensors"
    else:
        indices = bin_indices
        shards = bin_shards
        weight_format = "pytorch_bin"
    if not shards:
        raise ValueError("Model snapshot has no safetensors or PyTorch weights")
    indexed: set[str] = set()
    if indices:
        for index_path in indices:
            value = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = value.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"Malformed weight index: {index_path}")
            indexed.update(str(name) for name in weight_map.values())
        available = {path.name for path in shards}
        missing = sorted(indexed - available)
        if missing:
            raise ValueError("Weight index references missing shards: " + ", ".join(missing))
    required_support = ("config.json", "tokenizer_config.json")
    missing_support = [name for name in required_support if not (root / name).is_file()]
    if missing_support:
        raise ValueError("Model snapshot lacks " + ", ".join(missing_support))
    return {
        "weight_format": weight_format,
        "weight_shard_count": len(shards),
        "indexed_weight_shard_count": len(indexed),
        "weight_bytes": sum(path.stat().st_size for path in shards),
        "file_count": len(files),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    root = args.model_dir.resolve()
    output = args.output_dir.resolve()
    partial = output.with_name(output.name + ".partial")
    if not root.is_dir():
        raise FileNotFoundError(root)
    if output.exists() or partial.exists():
        raise FileExistsError(output)

    files = snapshot_files(root)
    structure = verify_weight_index(root, files)
    rows = []
    for path in files:
        relative = path.relative_to(root).as_posix()
        before = path.stat()
        file_sha256 = sha256_file(path)
        after = path.stat()
        if (
            before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
            or before.st_ino != after.st_ino
        ):
            raise RuntimeError(f"Model file changed while hashing: {relative}")
        rows.append(
            {
                "path": relative,
                "size": after.st_size,
                "sha256": file_sha256,
                "mtime_ns": after.st_mtime_ns,
                "kind": (
                    "weight"
                    if path.suffix in {".safetensors", ".bin"}
                    else "support"
                ),
            }
        )
        print(json.dumps({"hashed": relative, "bytes": after.st_size}), flush=True)
    aggregate = aggregate_sha256(rows)

    partial.mkdir(parents=True)
    audit_path = partial / "audit.json"
    write_json(
        audit_path,
        {
            "schema_version": AUDIT_SCHEMA,
            "status": "complete",
            "model_label": args.model_label,
            "model_dir": str(root),
            **structure,
            "files": rows,
            "aggregate_sha256": aggregate,
        },
    )

    errors = []
    for row in rows:
        path = root / row["path"]
        observed = path.stat()
        if (
            observed.st_size != row["size"]
            or observed.st_mtime_ns != row["mtime_ns"]
        ):
            errors.append(row["path"])
    write_json(
        partial / "validation.json",
        {
            "schema_version": VALIDATION_SCHEMA,
            "status": "valid" if not errors else "invalid",
            "model_label": args.model_label,
            "model_dir": str(root),
            "aggregate_sha256": aggregate,
            "file_hashes_verified": not errors,
            "snapshot_stability_verified": not errors,
            "verified_file_count": len(rows) - len(errors),
            "error_count": len(errors),
            "errors": errors,
            "provenance": {"audit_sha256": sha256_file(audit_path)},
        },
    )
    if errors:
        raise RuntimeError("Model snapshot changed during audit")
    with (partial / "SHA256SUMS").open("w", encoding="utf-8") as handle:
        for name in ("audit.json", "validation.json"):
            handle.write(f"{sha256_file(partial / name)}  {name}\n")
        handle.flush()
        os.fsync(handle.fileno())
    shutil.move(str(partial), str(output))
    print(
        json.dumps(
            {
                "status": "valid",
                "model_label": args.model_label,
                "aggregate_sha256": aggregate,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
