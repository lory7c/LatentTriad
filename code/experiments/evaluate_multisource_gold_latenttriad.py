#!/usr/bin/env python3
"""Fit LatentTriad on cached training/development states and score the held-out split."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code" / "src"))
sys.path.insert(0, str(REPO_ROOT / "code" / "experiments"))

from latenttriad_training_utils import (
    load_stage_arrays, metrics_by_source, ordered_support,
    hard_fusion, make_head, split_inner, select_agentlens_loso,
)
from geometry_features import mechanism_matrix  # noqa: E402
from regional_encoders import (  # noqa: E402
    LayerwiseSharedProjection,
    LocalOperationGeometryEncoder,
    RegionalInputs,
    StableBoundaryEncoder,
)


SCHEMA_VERSION = "latenttriad-multisource-gold-fit-v1.0"
COMPONENTS = ("boundary", "operation", "geometry")
MEMBER_OFFSETS = (300, 400, 500)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def family_strata(
    rows: list[dict[str, Any]], count: int = 5, reference: np.ndarray | None = None
) -> np.ndarray:
    """Assign complete families to deterministic, label-independent round-robin strata."""
    if count < 2:
        raise ValueError("LatentTriad requires at least two family strata")
    selected = range(len(rows)) if reference is None else np.asarray(reference, dtype=np.int64)
    families = sorted({str(rows[index]["gold_family_id"]) for index in selected})
    assignment = {family: f"family_stratum_{index % count}" for index, family in enumerate(families)}
    strata = np.asarray(
        [assignment.get(str(row["gold_family_id"]), "outside_train") for row in rows],
        dtype=str,
    )
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    checked = np.arange(len(rows), dtype=np.int64) if reference is None else np.asarray(reference)
    for stratum in np.unique(strata[checked]):
        if set(labels[checked][strata[checked] == stratum].tolist()) != {0, 1}:
            raise ValueError(f"Family stratum {stratum} lacks a class")
    return strata


def _scan_ragged_shapes(stage_root: Path, support_ids: set[str]) -> tuple[int, int, np.ndarray]:
    maximum_description = 0
    maximum_operation = 0
    layers = None
    for metadata_path in sorted(stage_root.glob("shard_*_of_*/metadata.jsonl")):
        metadata = read_jsonl(metadata_path)
        with np.load(metadata_path.with_name("features.npz"), allow_pickle=False) as archive:
            local_layers = np.asarray(archive["layer_indices"], dtype=np.int64)
            if layers is None:
                layers = local_layers
            elif not np.array_equal(layers, local_layers):
                raise ValueError("Hierarchical shards use different layer grids")
            d_offsets = np.asarray(archive["description_offsets"], dtype=np.int64)
            o_offsets = np.asarray(archive["operation_offsets"], dtype=np.int64)
        for index, row in enumerate(metadata):
            if str(row["sample_id"]) not in support_ids:
                continue
            maximum_description = max(maximum_description, int(d_offsets[index + 1] - d_offsets[index]))
            maximum_operation = max(maximum_operation, int(o_offsets[index + 1] - o_offsets[index]))
    if layers is None or maximum_description == 0 or maximum_operation == 0:
        raise ValueError("Hierarchical ragged atom coverage is empty")
    return maximum_description, maximum_operation, layers


def _project_local_batch(
    projection: LayerwiseSharedProjection,
    atoms: np.ndarray,
    offsets: np.ndarray,
    source_indices: list[int],
    output_indices: list[int],
    output: np.ndarray,
    mask: np.ndarray,
    chunk_size: int,
) -> None:
    for start in range(0, len(source_indices), chunk_size):
        local_source = source_indices[start : start + chunk_size]
        local_output = output_indices[start : start + chunk_size]
        counts = [int(offsets[index + 1] - offsets[index]) for index in local_source]
        width = max(counts)
        hidden_size = atoms.shape[-1]
        layer_count = atoms.shape[1]
        padded = np.zeros((len(local_source), layer_count, width, hidden_size), dtype=atoms.dtype)
        for position, (source_index, count) in enumerate(zip(local_source, counts)):
            values = atoms[offsets[source_index] : offsets[source_index + 1]]
            padded[position, :, :count, :] = np.transpose(values, (1, 0, 2))
        projected = projection.transform(padded).astype(np.float16)
        for position, (output_index, count) in enumerate(zip(local_output, counts)):
            output[output_index, :, :count, :] = projected[position, :, :count, :]
            mask[output_index, :count] = True


def project_ragged_atoms(
    stage_root: Path,
    support_rows: list[dict[str, Any]],
    projection: LayerwiseSharedProjection,
    *,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    wanted = {str(row["sample_id"]): index for index, row in enumerate(support_rows)}
    max_d, max_o, layers = _scan_ragged_shapes(stage_root, set(wanted))
    latent_size = int(projection.components_.shape[1])
    description = np.zeros((len(support_rows), len(layers), max_d, latent_size), dtype=np.float16)
    operation = np.zeros((len(support_rows), len(layers), max_o, latent_size), dtype=np.float16)
    description_mask = np.zeros((len(support_rows), max_d), dtype=bool)
    operation_mask = np.zeros((len(support_rows), max_o), dtype=bool)
    filled = np.zeros(len(support_rows), dtype=bool)
    metadata_paths = sorted(stage_root.glob("shard_*_of_*/metadata.jsonl"))
    if not metadata_paths:
        raise ValueError("No hierarchical feature shards")
    for metadata_path in metadata_paths:
        metadata = read_jsonl(metadata_path)
        source_indices, output_indices = [], []
        for source_index, row in enumerate(metadata):
            output_index = wanted.get(str(row["sample_id"]))
            if output_index is not None:
                source_indices.append(source_index)
                output_indices.append(output_index)
        if not source_indices:
            continue
        with np.load(metadata_path.with_name("features.npz"), allow_pickle=False) as archive:
            _project_local_batch(
                projection,
                np.asarray(archive["description_atoms_ragged"]),
                np.asarray(archive["description_offsets"], dtype=np.int64),
                source_indices,
                output_indices,
                description,
                description_mask,
                chunk_size,
            )
            _project_local_batch(
                projection,
                np.asarray(archive["operation_atoms_ragged"]),
                np.asarray(archive["operation_offsets"], dtype=np.int64),
                source_indices,
                output_indices,
                operation,
                operation_mask,
                chunk_size,
            )
        indices = np.asarray(output_indices, dtype=np.int64)
        if np.any(filled[indices]):
            raise ValueError("Hierarchical feature shards overlap")
        filled[indices] = True
        print(json.dumps({"stage": "project_atoms", "shard": metadata_path.parent.name}), flush=True)
    if not filled.all() or np.any(description_mask.sum(axis=1) == 0) or np.any(operation_mask.sum(axis=1) == 0):
        raise ValueError("Projected atom coverage is incomplete")
    return description, operation, description_mask, operation_mask, layers


def empty_auxiliary(values: np.ndarray) -> np.ndarray:
    return np.empty((0, *values.shape[1:]), dtype=np.float32)


def fit_member_encoders(
    inputs: RegionalInputs,
    labels: np.ndarray,
    strata: np.ndarray,
    groups: np.ndarray,
    rows: list[dict[str, Any]],
    train: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    members, audits = [], []
    for offset in MEMBER_OFFSETS:
        fit, calibration = split_inner(train, labels, strata, groups, offset)
        _boundary_model, boundary_layer, _scores, _threshold, candidates = select_agentlens_loso(
            inputs.boundary, rows, labels, strata, fit, calibration
        )
        operation_encoder = StableBoundaryEncoder(
            maximum_source_components=2, random_state=20260822 + offset
        ).fit(inputs.operation[fit], labels[fit], strata[fit])
        geometry_encoder = LocalOperationGeometryEncoder(
            ridge_alpha=1.0, local_reference_quantile=0.9
        ).fit(
            inputs.do_declaration[fit],
            inputs.do_operation[fit],
            inputs.do_declaration_atoms[fit],
            inputs.do_operation_atoms[fit],
            inputs.description_mask[fit],
            inputs.operation_mask[fit],
            inputs.ob_operation[fit],
            inputs.ob_boundary[fit],
            labels[fit],
            strata[fit],
            empty_auxiliary(inputs.do_declaration),
            empty_auxiliary(inputs.do_operation),
            empty_auxiliary(inputs.ob_operation),
            empty_auxiliary(inputs.ob_boundary),
        )
        members.append(
            {
                "inner_offset": offset,
                "boundary_layer_position": int(boundary_layer),
                "operation_encoder": operation_encoder,
                "geometry_encoder": geometry_encoder,
            }
        )
        audits.append(
            {
                "inner_offset": offset,
                "fit_samples": len(fit),
                "calibration_samples": len(calibration),
                "boundary_layer_position": int(boundary_layer),
                "boundary_candidate_count": len(candidates),
            }
        )
        print(json.dumps({"stage": "member_complete", "offset": offset}), flush=True)
    return members, audits


def component_matrices(
    inputs: RegionalInputs, members: list[dict[str, Any]]
) -> dict[str, np.ndarray]:
    output: dict[str, list[np.ndarray]] = {name: [] for name in COMPONENTS}
    for member in members:
        output["boundary"].append(
            np.asarray(inputs.boundary[:, member["boundary_layer_position"]], dtype=np.float32)
        )
        operation, _ = member["operation_encoder"].transform(inputs.operation)
        output["operation"].append(np.asarray(operation, dtype=np.float32))
        output["geometry"].append(
            np.asarray(mechanism_matrix(member["geometry_encoder"], inputs), dtype=np.float32)
        )
    return {name: np.column_stack(values) for name, values in output.items()}


def validate_protocol(path: Path) -> None:
    """Check a supplied experiment contract against the fixed method settings."""
    protocol = read_json(path)
    latent_protocol = protocol.get("methods", {}).get("latenttriad", {})
    if protocol.get("status") != "frozen_before_method_fitting":
        raise ValueError("Gold protocol is not frozen")
    if list(latent_protocol.get("member_offsets", [])) != list(MEMBER_OFFSETS):
        raise ValueError("LatentTriad member offsets differ from frozen Gold protocol")
    if latent_protocol.get("member_fit") != "Gold train only with family-disjoint inner fit/calibration":
        raise ValueError("LatentTriad member-fit contract differs from the frozen protocol")
    if latent_protocol.get("readout_fit") != "train plus development":
        raise ValueError("LatentTriad readout-fit contract differs from the frozen protocol")
    if protocol.get("test_labels_for_selection") is not False:
        raise ValueError("Gold protocol permits test-label selection")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--support-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, help="Optional local protocol JSON to validate against the fixed settings.")
    parser.add_argument("--latent-components", type=int, default=32)
    parser.add_argument("--atom-projection-chunk-size", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.protocol is not None:
        validate_protocol(args.protocol.resolve())

    support_dir = args.support_dir.resolve()
    support_report = read_json(support_dir / "report.json")
    rows, parts = ordered_support(support_dir)
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    train, dev, test = (parts[name] for name in ("train", "dev", "test"))
    groups = np.asarray([str(row["gold_family_id"]) for row in rows], dtype=str)
    strata = family_strata(rows, reference=train)
    fit_rows = [
        {
            **row,
            "support_source": stratum,
            "leakage_cluster_id": row["gold_family_id"],
            "group_id": row["gold_family_id"],
        }
        for row, stratum in zip(rows, strata)
    ]

    feature_root = args.feature_root.resolve()
    global_arrays = load_stage_arrays(
        feature_root / "global_routeguard", rows, ("declaration", "operation", "response")
    )
    declaration = np.asarray(global_arrays["declaration"])
    operation = np.asarray(global_arrays["operation"])
    boundary = np.asarray(global_arrays["response"])
    benign_train = train[labels[train] == 0]
    if len(benign_train) < args.latent_components + 1:
        raise ValueError("Gold train has too few benign pairs for latent projection")
    weights = np.ones(len(benign_train), dtype=np.float64)
    do_projection = LayerwiseSharedProjection(args.latent_components, 20260822).fit(
        declaration[benign_train], operation[benign_train], weights
    )
    ob_projection = LayerwiseSharedProjection(args.latent_components, 20260922).fit(
        operation[benign_train], boundary[benign_train], weights
    )
    do_description_atoms, do_operation_atoms, description_mask, operation_mask, layers = (
        project_ragged_atoms(
            feature_root / "hierarchical_v2",
            rows,
            do_projection,
            chunk_size=args.atom_projection_chunk_size,
        )
    )
    if declaration.shape[1] != len(layers):
        raise ValueError("Global and hierarchical layer grids differ")
    inputs = RegionalInputs(
        declaration=declaration,
        operation=operation,
        boundary=boundary,
        do_declaration=do_projection.transform(declaration).astype(np.float16),
        do_operation=do_projection.transform(operation).astype(np.float16),
        do_boundary=do_projection.transform(boundary).astype(np.float16),
        do_declaration_atoms=do_description_atoms,
        do_operation_atoms=do_operation_atoms,
        description_mask=description_mask,
        operation_mask=operation_mask,
        ob_operation=ob_projection.transform(operation).astype(np.float16),
        ob_boundary=ob_projection.transform(boundary).astype(np.float16),
    )
    members, member_audits = fit_member_encoders(
        inputs, labels, strata, groups, fit_rows, train
    )
    matrices = component_matrices(inputs, members)
    final_fit = np.concatenate((train, dev))
    component_scores: dict[str, np.ndarray] = {}
    heads = {}
    for component_index, component in enumerate(COMPONENTS):
        model = make_head(20260822 + component_index)
        model.fit(matrices[component][final_fit], labels[final_fit])
        heads[component] = model
        component_scores[component] = model.predict_proba(matrices[component][test])[:, 1]
    scores = hard_fusion(component_scores)
    decisions = (scores >= 0.5).astype(np.int64)
    test_rows = [rows[index] for index in test]
    observed = metrics_by_source(test_rows, labels[test], scores, 0.5)

    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    joblib.dump(
        {
            "backbone": args.backbone,
            "do_projection": do_projection,
            "ob_projection": ob_projection,
            "members": members,
            "component_heads": heads,
        },
        output / "model.joblib",
        compress=3,
    )
    predictions = []
    for local, row in enumerate(test_rows):
        predictions.append(
            {
                "method": "latenttriad",
                "backbone": args.backbone,
                "sample_id": row["sample_id"],
                "gold_pair_id": row["gold_pair_id"],
                "gold_family_id": row["gold_family_id"],
                "dataset_id": row["dataset_id"],
                "label": int(labels[test][local]),
                "score": float(scores[local]),
                "threshold": 0.5,
                "prediction": int(decisions[local]),
                "component_scores": {
                    component: float(component_scores[component][local])
                    for component in COMPONENTS
                },
            }
        )
    write_jsonl(output / "predictions.jsonl", predictions)
    write_json(
        output / "report.json",
        {
            "schema_version": SCHEMA_VERSION,
            "status": "complete",
            "method": "latenttriad",
            "backbone": args.backbone,
            "support": support_report["split_counts"],
            "representation_fit": "Gold train only",
            "readout_fit": "Gold train plus development",
            "family_strata": "Gold-train complete families sorted and round-robin assigned to five strata; label independent",
            "latent_components": args.latent_components,
            "member_audits": member_audits,
            "component_matrix_shapes": {name: list(value.shape) for name, value in matrices.items()},
            "fusion": "max(B, min(O, G))",
            "threshold": 0.5,
            "test_metrics": observed,
            "test_labels_used_for_selection": False,
        },
    )
    print(json.dumps({"backbone": args.backbone, "test": observed["pooled"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
