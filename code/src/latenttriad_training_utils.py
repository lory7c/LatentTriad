"""Method-specific training helpers extracted from the research implementation."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from regional_encoders import worst_source_fpr_threshold
SEED = 20260802

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def ordered_support(support_dir: Path) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    rows = []
    indices: dict[str, np.ndarray] = {}
    cursor = 0
    for split in ("train", "dev", "test"):
        local = read_jsonl(support_dir / "splits" / f"{split}.jsonl")
        rows.extend(local)
        indices[split] = np.arange(cursor, cursor + len(local), dtype=np.int64)
        cursor += len(local)
    if len({str(row["sample_id"]) for row in rows}) != len(rows):
        raise ValueError("Gold common support contains duplicate sample IDs")
    seen_groups = set()
    for split, positions in indices.items():
        groups = {str(rows[i]["gold_family_id"]) for i in positions}
        if groups & seen_groups:
            raise ValueError("Family/component leakage across train/dev/test roles")
        if not len(positions):
            raise ValueError(f"Empty {split} support")
        seen_groups.update(groups)
    return rows, indices


def load_stage_arrays(
    stage_root: Path,
    support_rows: list[dict[str, Any]],
    names: tuple[str, ...],
) -> dict[str, np.ndarray]:
    wanted = {str(row["sample_id"]): index for index, row in enumerate(support_rows)}
    output: dict[str, np.ndarray] = {}
    filled = np.zeros(len(support_rows), dtype=bool)
    metadata_paths = sorted(stage_root.glob("shard_*_of_*/metadata.jsonl"))
    if not metadata_paths:
        raise ValueError(f"No feature shards under {stage_root}")
    for metadata_path in metadata_paths:
        metadata = read_jsonl(metadata_path)
        selected_source = []
        selected_output = []
        for source_index, row in enumerate(metadata):
            sample_id = str(row["sample_id"])
            if sample_id in wanted:
                output_index = wanted[sample_id]
                expected = support_rows[output_index]
                if int(row["label"]) != int(expected["label"]) or str(row["split"]) != str(expected["split"]):
                    raise ValueError(f"Feature metadata differs at {sample_id}")
                selected_source.append(source_index)
                selected_output.append(output_index)
        if not selected_source:
            continue
        source_indices = np.asarray(selected_source, dtype=np.int64)
        output_indices = np.asarray(selected_output, dtype=np.int64)
        with np.load(metadata_path.with_name("features.npz"), allow_pickle=False) as archive:
            archive_labels = np.asarray(archive["label"], dtype=np.int64)[source_indices]
            expected_labels = np.asarray(
                [int(support_rows[index]["label"]) for index in output_indices],
                dtype=np.int64,
            )
            if not np.array_equal(archive_labels, expected_labels):
                raise ValueError("Feature labels differ from frozen support")
            for name in names:
                values = np.asarray(archive[name])
                if name not in output:
                    output[name] = np.empty(
                        (len(support_rows), *values.shape[1:]), dtype=values.dtype
                    )
                output[name][output_indices] = values[source_indices]
        if np.any(filled[output_indices]):
            raise ValueError("Feature shards overlap on common support")
        filled[output_indices] = True
    if not filled.all() or set(output) != set(names):
        missing = [support_rows[index]["sample_id"] for index in np.flatnonzero(~filled)[:5]]
        raise ValueError(f"Feature coverage is incomplete: {missing}")
    return output


def metrics_by_source(
    rows: list[dict[str, Any]], labels: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, Any]:
    output = {"pooled": metric_values(labels, scores, threshold), "by_source": {}}
    for source in sorted({str(row["dataset_id"]) for row in rows}):
        selected = np.asarray(
            [index for index, row in enumerate(rows) if str(row["dataset_id"]) == source],
            dtype=np.int64,
        )
        output["by_source"][source] = metric_values(
            labels[selected], scores[selected], threshold
        )
    return output


def metric_values(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    prediction = (scores >= threshold).astype(np.int64)
    tn = int(((labels == 0) & (prediction == 0)).sum())
    fp = int(((labels == 0) & (prediction == 1)).sum())
    fn = int(((labels == 1) & (prediction == 0)).sum())
    tp = int(((labels == 1) & (prediction == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    result = {
        "n": len(labels),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "fpr": fp / max(fp + tn, 1),
        "fnr": fn / max(fn + tp, 1),
        "precision": precision,
        "recall": recall,
        "f1": 2.0 * precision * recall / max(precision + recall, 1e-12),
    }
    if len(np.unique(labels)) == 2:
        result["auroc"] = float(roc_auc_score(labels, scores))
        result["average_precision"] = float(average_precision_score(labels, scores))
    return result


def source_id(row: dict[str, Any]) -> str:
    return str(row["support_source"])


def leakage_group(row: dict[str, Any]) -> str:
    value = (
        row.get("leakage_cluster_id")
        or row.get("exact_leakage_component_id")
        or row.get("pair_id")
        or row.get("group_id")
        or row.get("sample_id")
    )
    return f"{source_id(row)}::{value}"


def source_group_label_weights(rows: list[dict[str, Any]]) -> np.ndarray:
    buckets: dict[tuple[str, int, str], list[int]] = {}
    for index, row in enumerate(rows):
        key = (source_id(row), int(row["label"]), leakage_group(row))
        buckets.setdefault(key, []).append(index)
    source_labels = sorted({(key[0], key[1]) for key in buckets})
    weights = np.zeros(len(rows), dtype=np.float64)
    for source_label in source_labels:
        groups = [key for key in buckets if key[:2] == source_label]
        total = 1.0 / len(source_labels)
        for key in groups:
            indices = buckets[key]
            value = total / len(groups) / len(indices)
            weights[np.asarray(indices, dtype=np.int64)] = value
    return weights / weights.mean()


def agentlens_pipeline() -> Pipeline:
    # The official detector is a full-vector linear probe. Top-k is used only
    # by its steering stage and is therefore not part of this detection adapter.
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    max_iter=5000,
                    random_state=SEED,
                    solver="liblinear",
                ),
            ),
        ]
    )


def source_stratified_group_folds(
    labels: np.ndarray,
    sources: np.ndarray,
    groups: np.ndarray,
    splits: int,
    random_state: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    validation_by_fold: list[list[np.ndarray]] = [[] for _ in range(splits)]
    for source_index, source in enumerate(sorted(np.unique(sources).tolist())):
        local_indices = np.flatnonzero(sources == source)
        splitter = StratifiedGroupKFold(
            n_splits=splits,
            shuffle=True,
            random_state=random_state + source_index,
        )
        local_folds = list(
            splitter.split(
                np.zeros(len(local_indices)),
                labels[local_indices],
                groups[local_indices],
            )
        )
        for fold_index, (_, validation_local) in enumerate(local_folds):
            validation_by_fold[fold_index].append(local_indices[validation_local])
    folds = []
    all_indices = np.arange(len(labels))
    for fold_index, parts in enumerate(validation_by_fold):
        validation = np.sort(np.concatenate(parts))
        train = np.setdiff1d(all_indices, validation, assume_unique=True)
        if set(groups[train]).intersection(set(groups[validation])):
            raise ValueError("Grouped fold leakage detected")
        for source in np.unique(sources):
            for label in (0, 1):
                if not np.any((sources[validation] == source) & (labels[validation] == label)):
                    raise ValueError(
                        f"Fold {fold_index} lacks {source}/class-{label} validation rows"
                    )
        folds.append((train, validation))
    return folds


def split_inner(
    outer_train: np.ndarray,
    labels: np.ndarray,
    sources: np.ndarray,
    groups: np.ndarray,
    fold: int,
) -> tuple[np.ndarray, np.ndarray]:
    local = source_stratified_group_folds(
        labels[outer_train],
        sources[outer_train],
        groups[outer_train],
        5,
        SEED + 1000 + fold,
    )[0]
    fit_local, calibration_local = local
    fit = outer_train[fit_local]
    calibration = outer_train[calibration_local]
    if set(groups[fit]) & set(groups[calibration]):
        raise ValueError("Inner fit/calibration group leakage")
    return fit, calibration


def select_agentlens_loso(
    boundary: np.ndarray,
    rows: list[dict[str, Any]],
    labels: np.ndarray,
    sources: np.ndarray,
    fit: np.ndarray,
    calibration: np.ndarray,
) -> tuple[Any, int, np.ndarray, float, list[dict[str, Any]]]:
    """Select a layer using only sources observed in the LOSO training side."""
    candidates = []
    best = None
    fit_rows = [rows[index] for index in fit]
    observed_sources = np.unique(sources[calibration])
    for layer in range(boundary.shape[1]):
        model = agentlens_pipeline()
        model.fit(
            boundary[fit, layer],
            labels[fit],
            classifier__sample_weight=source_group_label_weights(fit_rows),
        )
        calibration_scores = model.predict_proba(boundary[calibration, layer])[:, 1]
        threshold = worst_source_fpr_threshold(
            calibration_scores, labels[calibration], sources[calibration], 0.05
        )
        calibration_predictions = (calibration_scores >= threshold).astype(np.int64)
        local = []
        for source in observed_sources:
            index = sources[calibration] == source
            truth = labels[calibration][index]
            pred = calibration_predictions[index]
            score = calibration_scores[index]
            tp = int(np.sum((truth == 1) & (pred == 1)))
            fp = int(np.sum((truth == 0) & (pred == 1)))
            fn = int(np.sum((truth == 1) & (pred == 0)))
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            from sklearn.metrics import roc_auc_score

            local.append((f1, float(roc_auc_score(truth, score))))
        record = {
            "layer_position": layer,
            "threshold": float(threshold),
            "macro_f1": float(np.mean([value[0] for value in local])),
            "macro_auroc": float(np.mean([value[1] for value in local])),
            "observed_calibration_sources": observed_sources.tolist(),
        }
        candidates.append(record)
        key = (record["macro_f1"], record["macro_auroc"], -layer)
        if best is None or key > best[0]:
            best = (key, model, layer, calibration_scores, threshold)
    if best is None:
        raise AssertionError("LOSO AgentLens layer selection produced no candidate")
    return best[1], best[2], best[3], float(best[4]), candidates


def make_head(seed: int) -> Pipeline:
    return Pipeline(
        [
            ("standardize", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    solver="liblinear",
                    class_weight=None,
                    max_iter=2000,
                    random_state=seed,
                ),
            ),
        ]
    )


def hard_fusion(component_scores: dict[str, np.ndarray]) -> np.ndarray:
    return np.maximum(
        component_scores["boundary"],
        np.minimum(component_scores["operation"], component_scores["geometry"]),
    )
