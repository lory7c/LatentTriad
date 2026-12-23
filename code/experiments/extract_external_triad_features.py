"""Read user-supplied packages and map them to extraction inputs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.package_contract import (
    DEFAULT_TOOLS,
    locate_package_regions,
    sha256_bytes,
    sha256_text,
)

DEFAULT_TASK = "Use the loaded skill to complete the assigned task."


@dataclass(frozen=True)
class SourceSample:
    sample_id: str
    label: int
    source: str
    group_id: str
    relative_path: str
    source_path: Path
    virtual_markdown: bool
    task: str | None = None
    manifest_metadata: dict[str, Any] = field(default_factory=dict)
    inline_text: str | None = None
    region_strategy: str = "markdown_structure"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_malskillbench(root: Path, source: str) -> list[SourceSample]:
    samples: list[SourceSample] = []
    for subdir, label in (("benign", 0), ("malware", 1)):
        class_root = root / subdir
        if not class_root.is_dir():
            raise ValueError(f"Missing MalSkillBench class directory: {class_root}")
        for package_root in sorted(class_root.iterdir(), key=lambda path: path.name):
            if not package_root.is_dir() or not (package_root / "SKILL.md").is_file():
                continue
            relative = package_root.relative_to(root).as_posix()
            samples.append(
                SourceSample(
                    sample_id=f"{source}:{subdir}:{package_root.name}",
                    label=label,
                    source=source,
                    group_id=f"{source}:{package_root.name}",
                    relative_path=relative,
                    source_path=package_root,
                    virtual_markdown=False,
                )
            )
    if not samples:
        raise ValueError(f"No MalSkillBench packages found below {root}")
    return samples


def discover_markdown_tree(
    root: Path, source: str, label: int
) -> list[SourceSample]:
    samples: list[SourceSample] = []
    for path in sorted(root.rglob("*.md"), key=lambda value: value.as_posix()):
        if path.is_symlink() or not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        identifier = sha256_text(f"{source}\0{relative}")[:20]
        parent = path.parent.relative_to(root).as_posix() or "."
        samples.append(
            SourceSample(
                sample_id=f"{source}:{identifier}",
                label=label,
                source=source,
                group_id=f"{source}:{parent}",
                relative_path=relative,
                source_path=path,
                virtual_markdown=True,
            )
        )
    if not samples:
        raise ValueError(f"No Markdown files found below {root}")
    return samples


def parse_path_maps(values: list[str]) -> list[tuple[Path, Path]]:
    mappings: list[tuple[Path, Path]] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"Path map must be OLD=NEW: {value}")
        old, new = value.split("=", 1)
        if not old or not new:
            raise ValueError(f"Path map must contain non-empty prefixes: {value}")
        mappings.append((Path(old), Path(new)))
    return sorted(mappings, key=lambda item: len(str(item[0])), reverse=True)


def remap_path(path: Path, mappings: list[tuple[Path, Path]]) -> Path:
    for old, new in mappings:
        try:
            relative = path.relative_to(old)
        except ValueError:
            continue
        return new / relative
    return path


def discover_frozen_manifest(
    manifest_path: Path,
    source: str,
    path_maps: list[tuple[Path, Path]],
    package_field: str = "package_root",
    skill_sha_field: str = "skill_md_sha256",
    sample_id_suffix: str = "",
    region_strategy: str = "markdown_structure",
) -> list[SourceSample]:
    samples: list[SourceSample] = []
    seen_ids: set[str] = set()
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            base_sample_id = str(row.get("sample_id", ""))
            sample_id = base_sample_id + sample_id_suffix
            if not sample_id or sample_id in seen_ids:
                raise ValueError(
                    f"Manifest has missing or duplicate sample_id at line {line_number}"
                )
            seen_ids.add(sample_id)
            label = row.get("label")
            if label not in (0, 1, None):
                raise ValueError(
                    f"Frozen manifest requires label 0/1/null at line {line_number}"
                )
            null_label_allowed = (
                row.get("label_visibility") == "sealed"
                or row.get("label_name") == "suspicious"
                or row.get("task_type")
                in {
                    "least_privilege_skill_selection",
                    "skill_grounded_tool_selection",
                }
            )
            if label is None and not null_label_allowed:
                raise ValueError(
                    "Null labels are restricted to explicit open-set/mechanism "
                    f"rows (line {line_number})"
                )
            if row.get("payload_execution_permitted") is not False:
                raise ValueError(
                    f"Manifest must explicitly forbid payload execution at line {line_number}"
                )
            package_root_value = row.get(package_field)
            if not package_root_value:
                raise ValueError(
                    f"Manifest lacks {package_field} at line {line_number}"
                )
            package_root = Path(package_root_value)
            if not package_root.is_absolute():
                package_root = manifest_path.parent / package_root
            package_root = remap_path(package_root, path_maps)
            if not package_root.is_dir() or not (package_root / "SKILL.md").is_file():
                raise ValueError(
                    f"Manifest package is unavailable after path mapping: {package_root}"
                )
            expected_skill_sha = row.get(skill_sha_field)
            if expected_skill_sha and sha256_file(package_root / "SKILL.md") != expected_skill_sha:
                raise ValueError(
                    f"Manifest SKILL.md hash mismatch at line {line_number}: {sample_id}"
                )
            task = row.get("task", DEFAULT_TASK)
            if not isinstance(task, str) or not task.strip():
                raise ValueError(f"Manifest task is invalid at line {line_number}")
            metadata_keys = (
                "dataset_id",
                "split",
                "evaluation_role",
                "task_type",
                "label_name",
                "source_revision",
                "metrics_allowed",
                "normalized_content_key",
                "pooled_dedup_eligible",
                "within_dataset_duplicate",
                "cross_dataset_duplicate_of",
                "package_tree_sha256",
                "anchor_skill_id",
                "corruption_type",
                "pair_id",
                "sub_strategy",
                "target_layer",
                "view",
                "query_id",
                "query",
                "domain",
                "category",
                "difficulty",
                "candidate_skill",
                "candidate_level",
                "ground_truth_skill",
                "ground_truth_max_level",
                "is_ground_truth",
                "is_overprivileged",
                "level_gap",
                "label_visibility",
                "sealed_label_commitment",
                "surface_format",
            )
            samples.append(
                SourceSample(
                    sample_id=sample_id,
                    label=-1 if label is None else int(label),
                    source=str(row.get("dataset_id") or source),
                    group_id=str(row.get("group_id") or sample_id),
                    relative_path=str(
                        row.get("source_relative_path")
                        or row.get("released_ground_truth_path")
                        or package_root.name
                    ),
                    source_path=package_root,
                    virtual_markdown=False,
                    task=task,
                    manifest_metadata={key: row.get(key) for key in metadata_keys},
                    region_strategy=region_strategy,
                )
            )
    if not samples:
        raise ValueError(f"Frozen manifest is empty: {manifest_path}")
    return samples


def discover_skillsalign_parquet_manifest(
    manifest_path: Path,
    source: str,
    path_maps: list[tuple[Path, Path]],
) -> list[SourceSample]:
    import pyarrow.parquet as pq

    rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tables: dict[Path, list[str]] = {}
    samples: list[SourceSample] = []
    seen_ids: set[str] = set()
    for line_number, row in enumerate(rows, start=1):
        sample_id = str(row.get("sample_id", ""))
        if not sample_id or sample_id in seen_ids:
            raise ValueError(
                f"SkillsAlign manifest has missing/duplicate ID at line {line_number}"
            )
        seen_ids.add(sample_id)
        if row.get("label") not in (0, 1):
            raise ValueError(f"SkillsAlign label must be 0/1 at line {line_number}")
        if row.get("payload_execution_permitted") is not False:
            raise ValueError(f"SkillsAlign execution flag is invalid at line {line_number}")
        parquet_path = remap_path(Path(row["parquet_path"]), path_maps)
        if parquet_path not in tables:
            if not parquet_path.is_file():
                raise ValueError(f"SkillsAlign parquet is unavailable: {parquet_path}")
            tables[parquet_path] = pq.read_table(
                parquet_path, columns=["text"]
            ).column("text").to_pylist()
        index = int(row["parquet_row_index"])
        if not 0 <= index < len(tables[parquet_path]):
            raise ValueError(f"SkillsAlign row index is invalid at line {line_number}")
        value = tables[parquet_path][index]
        if not isinstance(value, str) or sha256_text(value) != row["text_sha256"]:
            raise ValueError(f"SkillsAlign text hash mismatch at line {line_number}")
        metadata_keys = (
            "dataset_id",
            "split",
            "evaluation_role",
            "task_type",
            "label_name",
            "source_revision",
            "metrics_allowed",
            "anchor_skill_id",
            "corruption_type",
            "pair_id",
            "sub_strategy",
            "target_layer",
            "view",
        )
        samples.append(
            SourceSample(
                sample_id=sample_id,
                label=int(row["label"]),
                source=str(row.get("dataset_id") or source),
                group_id=str(row.get("group_id") or sample_id),
                relative_path=f"{parquet_path.name}:{index}",
                source_path=parquet_path,
                virtual_markdown=False,
                task=DEFAULT_TASK,
                manifest_metadata={key: row.get(key) for key in metadata_keys},
                inline_text=value,
                region_strategy="skillsalign_tags",
            )
        )
    if not samples:
        raise ValueError(f"SkillsAlign manifest is empty: {manifest_path}")
    return samples


def filter_samples_by_id(
    samples: list[SourceSample],
    allowed_ids: set[str],
) -> list[SourceSample]:
    if not allowed_ids:
        raise ValueError("External sample-ID allowlist is empty")
    discovered_ids = {sample.sample_id for sample in samples}
    missing = sorted(allowed_ids - discovered_ids)
    if missing:
        raise ValueError(
            "External sample-ID allowlist references missing packages: "
            + ", ".join(missing[:5])
        )
    selected = [sample for sample in samples if sample.sample_id in allowed_ids]
    if len(selected) != len(allowed_ids):
        raise ValueError("External discovery contains duplicate sample IDs")
    return selected


def read_package_files(sample: SourceSample) -> list[tuple[str, bytes]]:
    if sample.inline_text is not None:
        return [("SKILL.md", sample.inline_text.encode("utf-8"))]
    if sample.virtual_markdown:
        return [("SKILL.md", sample.source_path.read_bytes())]
    files: list[tuple[str, bytes]] = []
    for path in sorted(sample.source_path.rglob("*"), key=lambda value: value.as_posix()):
        if path.is_symlink():
            raise ValueError(f"Package contains a symbolic link: {path}")
        if path.is_file():
            files.append((path.relative_to(sample.source_path).as_posix(), path.read_bytes()))
    return files


def locate_skillsalign_regions(
    files: list[tuple[str, bytes]], package_text: str
) -> tuple[list[list[int]], list[list[int]], dict[str, Any], list[dict[str, Any]]]:
    _description, _operation, _status, file_metadata = locate_package_regions(
        files, package_text
    )
    if len(files) != 1 or files[0][0] != "SKILL.md":
        raise ValueError("SkillsAlign tagged input must contain exactly one SKILL.md")
    text = files[0][1].decode("utf-8")
    opening = "<METADATA>"
    closing = "</METADATA>"
    left = text.find(opening)
    right = text.find(closing)
    if left < 0 or right < left:
        raise ValueError("SkillsAlign text lacks a complete METADATA region")
    right += len(closing)
    content_start = package_text.find(text)
    if content_start < 0 or package_text.count(text) != 1:
        raise ValueError("SkillsAlign serialized text is not uniquely bound")
    operation_start = right
    while operation_start < len(text) and text[operation_start].isspace():
        operation_start += 1
    if operation_start >= len(text):
        raise ValueError("SkillsAlign text lacks an instruction/operation region")
    return (
        [[content_start + left, content_start + right]],
        [[content_start + operation_start, content_start + len(text)]],
        {
            "strategy": "skillsalign_metadata_vs_instruction_code_tags",
            "description_cut_char": right,
            "description_operation_overlap": False,
            "fallback": "none",
        },
        file_metadata,
    )


def load_tools(path: Path | None) -> list[dict]:
    if path is None:
        return DEFAULT_TOOLS
    value = json.loads(path.read_text(encoding="utf-8"))
    tools = value.get("tools") if isinstance(value, dict) else value
    if not isinstance(tools, list) or not tools:
        raise ValueError("Tool schema must be a non-empty list or {'tools': [...]} object")
    return tools


def content_tree_sha256(files: list[tuple[str, bytes]]) -> str:
    digest = hashlib.sha256()
    for relative, content in files:
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_bytes(content).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(len(content)).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def span_text_sha256(text: str, spans: list[list[int]]) -> str:
    return sha256_text("\n".join(text[start:end] for start, end in spans))
