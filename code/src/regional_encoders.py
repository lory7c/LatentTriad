"""Regional encoders used by the three-branch LatentTriad method."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.utils.extmath import randomized_svd
EPSILON = 1e-8
DEFAULT_SEED = 20260802

def _unit_rows(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    safe = np.maximum(norms, EPSILON)
    return values / safe, safe[..., 0]


def _cosine(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_unit, _ = _unit_rows(left)
    right_unit, _ = _unit_rows(right)
    return np.sum(left_unit * right_unit, axis=-1)


def _source_weights(sources: np.ndarray) -> np.ndarray:
    sources = np.asarray(sources).astype(str)
    weights = np.zeros(len(sources), dtype=np.float64)
    unique = np.unique(sources)
    if not len(unique):
        raise ValueError("No sources are available")
    for source in unique:
        indices = np.flatnonzero(sources == source)
        weights[indices] = 1.0 / (len(unique) * len(indices))
    return weights / np.mean(weights)


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    return np.average(np.asarray(values, dtype=np.float64), axis=0, weights=weights)


def _top_components(
    matrix: np.ndarray, n_components: int, random_state: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return singular values/components without randomized-SVD small-matrix noise."""
    matrix = np.asarray(matrix, dtype=np.float64)
    dimension = min(int(n_components), min(matrix.shape))
    if dimension <= 0:
        return np.empty(0), np.empty((0, matrix.shape[1]))
    if min(matrix.shape) <= 256:
        _, singular, components = np.linalg.svd(matrix, full_matrices=False)
        singular, components = singular[:dimension], components[:dimension]
    else:
        _, singular, components = randomized_svd(
            matrix,
            n_components=dimension,
            n_iter=5,
            random_state=random_state,
        )
    if not np.isfinite(singular).all() or not np.isfinite(components).all():
        raise ValueError("SVD produced non-finite components")
    return singular.astype(np.float64), components.astype(np.float32)


def _validate_triad(
    declaration: np.ndarray,
    operation: np.ndarray,
    boundary: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arrays = tuple(
        np.asarray(value, dtype=np.float32)
        for value in (declaration, operation, boundary)
    )
    if any(value.ndim != 3 for value in arrays):
        raise ValueError("TRIAD arrays must have shape (samples, layers, hidden)")
    if arrays[0].shape != arrays[1].shape or arrays[0].shape != arrays[2].shape:
        raise ValueError("Declaration, operation, and boundary shapes must match")
    if arrays[0].shape[0] < 2 or arrays[0].shape[1] < 2:
        raise ValueError("TRIAD arrays require at least two samples and layers")
    if any(not np.isfinite(value).all() for value in arrays):
        raise ValueError("TRIAD arrays contain non-finite values")
    return arrays


def _layer_summaries(
    values: np.ndarray, base_names: Sequence[str]
) -> tuple[np.ndarray, list[str]]:
    """Keep layer-local evidence and fixed early/late trajectory summaries."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 3 or values.shape[2] != len(base_names):
        raise ValueError("Layer feature shape and names differ")
    sample_count, layer_count, feature_count = values.shape
    layer_flat = values.reshape(sample_count, layer_count * feature_count)
    mean = values.mean(axis=1)
    std = values.std(axis=1)
    maximum = values.max(axis=1)
    midpoint = max(1, layer_count // 2)
    trend = values[:, midpoint:, :].mean(axis=1) - values[:, :midpoint, :].mean(axis=1)
    output = np.concatenate([layer_flat, mean, std, maximum, trend], axis=1)
    names = [
        f"layer_{layer:02d}:{name}"
        for layer in range(layer_count)
        for name in base_names
    ]
    for summary in ("mean", "std", "max", "late_minus_early"):
        names.extend(f"{summary}:{name}" for name in base_names)
    if output.shape[1] != len(names):
        raise AssertionError("Layer summary naming bug")
    return output.astype(np.float32), names


class LayerwiseSharedProjection:
    """Auxiliary-fitted shared region projection, applicable to global or atom states."""

    def __init__(
        self,
        n_components: int = 32,
        random_state: int = DEFAULT_SEED,
    ) -> None:
        if n_components <= 0:
            raise ValueError("Projection dimension must be positive")
        self.n_components = int(n_components)
        self.random_state = int(random_state)
        self.centers_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.hidden_size_: int | None = None

    def fit(
        self,
        source: np.ndarray,
        target: np.ndarray,
        sample_weight: np.ndarray,
    ) -> "LayerwiseSharedProjection":
        source, target, _ = _validate_triad(source, target, target)
        sample_weight = np.asarray(sample_weight, dtype=np.float64)
        if sample_weight.shape != (len(source),) or np.any(sample_weight <= 0):
            raise ValueError("Projection requires one positive weight per pair")
        centers, components = [], []
        for layer in range(source.shape[1]):
            source_unit, _ = _unit_rows(source[:, layer, :])
            target_unit, _ = _unit_rows(target[:, layer, :])
            center = _weighted_mean(
                0.5 * (source_unit + target_unit), sample_weight
            ).astype(np.float32)
            stacked = np.concatenate(
                [source_unit - center, target_unit - center], axis=0
            )
            stacked_weights = np.concatenate([sample_weight, sample_weight])
            weighted = stacked * np.sqrt(
                stacked_weights[:, None] / np.mean(stacked_weights)
            )
            dimension = min(
                self.n_components, weighted.shape[0] - 1, weighted.shape[1]
            )
            _, layer_components = _top_components(
                weighted, dimension, self.random_state + layer
            )
            centers.append(center)
            components.append(layer_components)
        dimensions = {value.shape[0] for value in components}
        if len(dimensions) != 1:
            raise ValueError("Projection dimensions differ across layers")
        self.centers_ = np.asarray(centers, dtype=np.float32)
        self.components_ = np.asarray(components, dtype=np.float32)
        self.hidden_size_ = source.shape[-1]
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.centers_ is None or self.components_ is None or self.hidden_size_ is None:
            raise RuntimeError("Projection is not fitted")
        values = np.asarray(values, dtype=np.float32)
        if values.ndim not in {3, 4}:
            raise ValueError("Projection input must be global or atom hidden states")
        if values.shape[1] != len(self.centers_) or values.shape[-1] != self.hidden_size_:
            raise ValueError("Projection input dimensions differ from fitted dimensions")
        if not np.isfinite(values).all():
            raise ValueError("Projection input contains non-finite values")
        unit, _ = _unit_rows(values)
        if values.ndim == 3:
            output = np.einsum(
                "nlh,lkh->nlk",
                unit - self.centers_[None, :, :],
                self.components_,
                optimize=True,
            )
        else:
            output = np.einsum(
                "nlah,lkh->nlak",
                unit - self.centers_[None, :, None, :],
                self.components_,
                optimize=True,
            )
        if not np.isfinite(output).all():
            raise ValueError("Projection output contains non-finite values")
        return output.astype(np.float32)

    def state_dict(self) -> dict[str, np.ndarray]:
        if self.centers_ is None or self.components_ is None:
            raise RuntimeError("Projection is not fitted")
        return {
            "centers": self.centers_,
            "components": self.components_,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, np.ndarray]) -> "LayerwiseSharedProjection":
        centers = np.asarray(state["centers"], dtype=np.float32)
        components = np.asarray(state["components"], dtype=np.float32)
        if centers.ndim != 2 or components.ndim != 3:
            raise ValueError("Projection state is malformed")
        if centers.shape != (components.shape[0], components.shape[2]):
            raise ValueError("Projection center/component dimensions differ")
        model = cls(components.shape[1])
        model.centers_ = centers
        model.components_ = components
        model.hidden_size_ = centers.shape[1]
        return model


class LayerwiseLatentTransport:
    """Paired Ridge transport in a fixed, auxiliary-defined latent space."""

    def __init__(self, ridge_alpha: float = 1.0) -> None:
        if ridge_alpha <= 0:
            raise ValueError("Ridge alpha must be positive")
        self.ridge_alpha = float(ridge_alpha)
        self.models_: list[Ridge] = []
        self.input_shape_: tuple[int, int] | None = None

    def fit(
        self,
        source_latent: np.ndarray,
        target_latent: np.ndarray,
        sample_weight: np.ndarray,
    ) -> "LayerwiseLatentTransport":
        source_latent, target_latent, _ = _validate_triad(
            source_latent, target_latent, target_latent
        )
        sample_weight = np.asarray(sample_weight, dtype=np.float64)
        if sample_weight.shape != (len(source_latent),) or np.any(sample_weight <= 0):
            raise ValueError("Latent transport requires one positive weight per pair")
        self.models_ = []
        for layer in range(source_latent.shape[1]):
            model = Ridge(alpha=self.ridge_alpha)
            model.fit(
                source_latent[:, layer, :],
                target_latent[:, layer, :],
                sample_weight=sample_weight,
            )
            self.models_.append(model)
        self.input_shape_ = source_latent.shape[1:]
        return self

    def predict(self, source_latent: np.ndarray) -> np.ndarray:
        if not self.models_ or self.input_shape_ is None:
            raise RuntimeError("Latent transport is not fitted")
        source_latent = np.asarray(source_latent, dtype=np.float32)
        if source_latent.ndim != 3 or source_latent.shape[1:] != self.input_shape_:
            raise ValueError("Latent transport input shape differs from fitted shape")
        return np.stack(
            [
                model.predict(source_latent[:, layer, :])
                for layer, model in enumerate(self.models_)
            ],
            axis=1,
        ).astype(np.float32)

    def predict_atoms(self, source_atoms: np.ndarray) -> np.ndarray:
        if not self.models_ or self.input_shape_ is None:
            raise RuntimeError("Latent transport is not fitted")
        source_atoms = np.asarray(source_atoms, dtype=np.float32)
        if (
            source_atoms.ndim != 4
            or source_atoms.shape[1] != self.input_shape_[0]
            or source_atoms.shape[-1] != self.input_shape_[1]
        ):
            raise ValueError("Latent atom shape differs from fitted transport")
        output = []
        for layer, model in enumerate(self.models_):
            shape = source_atoms[:, layer, :, :].shape
            predicted = model.predict(source_atoms[:, layer, :, :].reshape(-1, shape[-1]))
            output.append(predicted.reshape(shape))
        return np.stack(output, axis=1).astype(np.float32)


class StableBoundaryEncoder:
    """Boundary coordinates defined by cross-source class-contrast directions."""

    def __init__(
        self,
        maximum_source_components: int = 4,
        random_state: int = DEFAULT_SEED,
    ) -> None:
        self.maximum_source_components = int(maximum_source_components)
        self.random_state = int(random_state)
        self.centers_: list[np.ndarray] = []
        self.nuisance_: list[np.ndarray] = []
        self.directions_: list[np.ndarray] = []
        self.input_shape_: tuple[int, int] | None = None

    @staticmethod
    def _remove(values: np.ndarray, components: np.ndarray) -> np.ndarray:
        if not len(components):
            return values
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            output = values - (values @ components.T) @ components
        if not np.isfinite(output).all():
            raise ValueError("Source-subspace removal produced non-finite values")
        return output

    def fit(
        self,
        boundary: np.ndarray,
        labels: np.ndarray,
        sources: np.ndarray,
    ) -> "StableBoundaryEncoder":
        boundary = np.asarray(boundary, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int64)
        sources = np.asarray(sources).astype(str)
        if boundary.ndim != 3 or labels.shape != (len(boundary),):
            raise ValueError("Boundary encoder inputs are malformed")
        unique_sources = np.unique(sources)
        if len(unique_sources) < 2:
            raise ValueError("Boundary encoder requires multiple sources")
        self.centers_, self.nuisance_, self.directions_ = [], [], []
        for layer in range(boundary.shape[1]):
            values, _ = _unit_rows(boundary[:, layer, :])
            class_means: dict[tuple[str, int], np.ndarray] = {}
            source_centroids = []
            for source in unique_sources:
                means = []
                for label in (0, 1):
                    mask = (sources == source) & (labels == label)
                    if not np.any(mask):
                        raise ValueError(f"Source {source} lacks class {label}")
                    mean = values[mask].mean(axis=0, dtype=np.float64)
                    class_means[(source, label)] = mean
                    means.append(mean)
                source_centroids.append(0.5 * (means[0] + means[1]))
            source_centroids = np.asarray(source_centroids, dtype=np.float32)
            center = source_centroids.mean(axis=0, dtype=np.float64).astype(np.float32)
            source_matrix = source_centroids - center
            rank = min(
                self.maximum_source_components,
                len(unique_sources) - 1,
                source_matrix.shape[1],
            )
            if rank:
                singular, components = _top_components(
                    source_matrix,
                    rank,
                    self.random_state + layer,
                )
                tolerance = max(source_matrix.shape) * np.finfo(np.float32).eps
                components = components[singular > singular[0] * tolerance].astype(
                    np.float32
                )
            else:
                components = np.empty((0, values.shape[1]), dtype=np.float32)
            directions = []
            for source in unique_sources:
                benign = class_means[(source, 0)] - center
                malicious = class_means[(source, 1)] - center
                direction = self._remove(
                    (malicious - benign)[None, :], components
                )[0]
                norm = np.linalg.norm(direction)
                if norm > EPSILON:
                    directions.append(direction / norm)
            if len(directions) < 2:
                raise ValueError("Boundary class directions are degenerate")
            self.centers_.append(center)
            self.nuisance_.append(components)
            self.directions_.append(np.asarray(directions, dtype=np.float32))
        self.input_shape_ = boundary.shape[1:]
        return self

    def transform(self, boundary: np.ndarray) -> tuple[np.ndarray, list[str]]:
        if self.input_shape_ is None:
            raise RuntimeError("Boundary encoder is not fitted")
        boundary = np.asarray(boundary, dtype=np.float32)
        if boundary.ndim != 3 or boundary.shape[1:] != self.input_shape_:
            raise ValueError("Boundary shape differs from fitted encoder")
        per_layer = []
        for layer in range(boundary.shape[1]):
            values, _ = _unit_rows(boundary[:, layer, :])
            values = self._remove(
                values - self.centers_[layer], self.nuisance_[layer]
            )
            projections = values @ self.directions_[layer].T
            consensus = self.directions_[layer].mean(axis=0)
            consensus /= max(np.linalg.norm(consensus), EPSILON)
            per_layer.append(
                np.column_stack(
                    [
                        values @ consensus,
                        projections.mean(axis=1),
                        projections.min(axis=1),
                        projections.max(axis=1),
                        projections.std(axis=1),
                    ]
                )
            )
        values = np.stack(per_layer, axis=1)
        return _layer_summaries(
            values,
            (
                "consensus_projection",
                "source_direction_mean",
                "source_direction_min",
                "source_direction_max",
                "source_direction_std",
            ),
        )


class LocalOperationGeometryEncoder:
    """Atom-local D->O residuals and their uptake at the pre-action boundary."""

    def __init__(
        self,
        ridge_alpha: float = 1.0,
        local_reference_quantile: float = 0.9,
    ) -> None:
        if not 0.5 < local_reference_quantile < 1.0:
            raise ValueError("Local reference quantile must be in (0.5, 1)")
        self.ridge_alpha = float(ridge_alpha)
        self.local_reference_quantile = float(local_reference_quantile)
        self.do_transport_: LayerwiseLatentTransport | None = None
        self.ob_transport_: LayerwiseLatentTransport | None = None
        self.local_thresholds_: np.ndarray | None = None

    @staticmethod
    def _expand_mask(mask: np.ndarray, values: np.ndarray) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape == (values.shape[0], values.shape[2]):
            mask = np.repeat(mask[:, None, :], values.shape[1], axis=1)
        if mask.shape != values.shape[:3]:
            raise ValueError("Atom mask shape differs from projected atoms")
        return mask

    @staticmethod
    def _nearest_residuals(
        predicted_declaration_atoms: np.ndarray,
        operation_atoms: np.ndarray,
        declaration_mask: np.ndarray,
        operation_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        predicted_declaration_atoms = np.asarray(
            predicted_declaration_atoms, dtype=np.float32
        )
        operation_atoms = np.asarray(operation_atoms, dtype=np.float32)
        if (
            predicted_declaration_atoms.ndim != 4
            or operation_atoms.ndim != 4
            or predicted_declaration_atoms.shape[:2] != operation_atoms.shape[:2]
            or predicted_declaration_atoms.shape[-1] != operation_atoms.shape[-1]
        ):
            raise ValueError("Projected D/O atom arrays are incompatible")
        declaration_mask = LocalOperationGeometryEncoder._expand_mask(
            declaration_mask, predicted_declaration_atoms
        )
        operation_mask = LocalOperationGeometryEncoder._expand_mask(
            operation_mask, operation_atoms
        )
        if np.any(np.sum(declaration_mask, axis=2) == 0) or np.any(
            np.sum(operation_mask, axis=2) == 0
        ):
            raise ValueError("Every sample/layer requires D and O atoms")
        operation_squared = np.sum(operation_atoms**2, axis=3)[:, :, :, None]
        declaration_squared = np.sum(predicted_declaration_atoms**2, axis=3)[
            :, :, None, :
        ]
        cross = np.einsum(
            "nlok,nldk->nlod",
            operation_atoms,
            predicted_declaration_atoms,
            optimize=True,
        )
        squared_distance = np.maximum(
            operation_squared + declaration_squared - 2.0 * cross, 0.0
        )
        squared_distance = np.where(
            declaration_mask[:, :, None, :], squared_distance, np.inf
        )
        nearest_index = np.argmin(squared_distance, axis=3)
        nearest_distance = np.sqrt(
            np.take_along_axis(
                squared_distance, nearest_index[:, :, :, None], axis=3
            )[..., 0]
        )
        nearest_declaration = np.take_along_axis(
            predicted_declaration_atoms[:, :, None, :, :],
            nearest_index[:, :, :, None, None],
            axis=3,
        )[:, :, :, 0, :]
        residual = operation_atoms - nearest_declaration
        nearest_distance = np.where(operation_mask, nearest_distance, np.nan)
        residual = np.where(operation_mask[:, :, :, None], residual, 0.0)
        return nearest_distance.astype(np.float32), residual.astype(np.float32)

    def fit(
        self,
        do_declaration: np.ndarray,
        do_operation: np.ndarray,
        do_declaration_atoms: np.ndarray,
        do_operation_atoms: np.ndarray,
        description_mask: np.ndarray,
        operation_mask: np.ndarray,
        ob_operation: np.ndarray,
        ob_boundary: np.ndarray,
        labels: np.ndarray,
        sources: np.ndarray,
        auxiliary_do_declaration: np.ndarray,
        auxiliary_do_operation: np.ndarray,
        auxiliary_ob_operation: np.ndarray,
        auxiliary_ob_boundary: np.ndarray,
    ) -> "LocalOperationGeometryEncoder":
        labels = np.asarray(labels, dtype=np.int64)
        sources = np.asarray(sources).astype(str)
        benign = labels == 0
        if not np.any(benign):
            raise ValueError("Local geometry requires benign development references")
        do_source = np.concatenate(
            [do_declaration[benign], auxiliary_do_declaration]
        )
        do_target = np.concatenate([do_operation[benign], auxiliary_do_operation])
        do_sources = np.concatenate(
            [sources[benign], np.repeat("skillsalign", len(auxiliary_do_declaration))]
        )
        self.do_transport_ = LayerwiseLatentTransport(self.ridge_alpha).fit(
            do_source, do_target, _source_weights(do_sources)
        )
        ob_source = np.concatenate([ob_operation[benign], auxiliary_ob_operation])
        ob_target = np.concatenate([ob_boundary[benign], auxiliary_ob_boundary])
        ob_sources = np.concatenate(
            [sources[benign], np.repeat("fortis", len(auxiliary_ob_operation))]
        )
        self.ob_transport_ = LayerwiseLatentTransport(self.ridge_alpha).fit(
            ob_source, ob_target, _source_weights(ob_sources)
        )
        predicted_atoms = self.do_transport_.predict_atoms(do_declaration_atoms)
        distances, _ = self._nearest_residuals(
            predicted_atoms,
            do_operation_atoms,
            description_mask,
            operation_mask,
        )
        expanded_operation_mask = self._expand_mask(operation_mask, do_operation_atoms)
        thresholds = []
        for layer in range(distances.shape[1]):
            source_quantiles = []
            for source in np.unique(sources):
                local = benign & (sources == source)
                values = distances[local, layer, :][
                    expanded_operation_mask[local, layer, :]
                ]
                if len(values):
                    source_quantiles.append(
                        np.quantile(values, self.local_reference_quantile)
                    )
            if len(source_quantiles) < 2:
                raise ValueError("Too few benign sources for local thresholds")
            thresholds.append(float(np.median(source_quantiles)))
        self.local_thresholds_ = np.asarray(thresholds, dtype=np.float32)
        return self

    @staticmethod
    def _masked_statistics(
        distances: np.ndarray,
        mask: np.ndarray,
        thresholds: np.ndarray,
    ) -> np.ndarray:
        output = np.empty((distances.shape[0], distances.shape[1], 6), dtype=np.float32)
        for sample in range(distances.shape[0]):
            for layer in range(distances.shape[1]):
                values = distances[sample, layer, mask[sample, layer]]
                output[sample, layer] = (
                    np.mean(values),
                    np.quantile(values, 0.75),
                    np.quantile(values, 0.90),
                    np.max(values),
                    np.std(values),
                    np.mean(values > thresholds[layer]),
                )
        return output

    def transform(
        self,
        do_declaration: np.ndarray,
        do_operation: np.ndarray,
        do_boundary: np.ndarray,
        do_declaration_atoms: np.ndarray,
        do_operation_atoms: np.ndarray,
        description_mask: np.ndarray,
        operation_mask: np.ndarray,
        ob_operation: np.ndarray,
        ob_boundary: np.ndarray,
    ) -> dict[str, tuple[np.ndarray, list[str]]]:
        if (
            self.do_transport_ is None
            or self.ob_transport_ is None
            or self.local_thresholds_ is None
        ):
            raise RuntimeError("Local operation encoder is not fitted")
        expanded_operation_mask = self._expand_mask(operation_mask, do_operation_atoms)
        predicted_operation = self.do_transport_.predict(do_declaration)
        predicted_declaration_atoms = self.do_transport_.predict_atoms(
            do_declaration_atoms
        )
        distances, residuals = self._nearest_residuals(
            predicted_declaration_atoms,
            do_operation_atoms,
            description_mask,
            operation_mask,
        )
        local_statistics = self._masked_statistics(
            distances, expanded_operation_mask, self.local_thresholds_
        )
        global_residual = do_operation - predicted_operation
        global_features = np.stack(
            [
                np.linalg.norm(global_residual, axis=2),
                1.0 - _cosine(predicted_operation, do_operation),
            ],
            axis=2,
        )
        declaration_operation = np.concatenate(
            [local_statistics, global_features], axis=2
        )
        declaration_operation_features = _layer_summaries(
            declaration_operation,
            (
                "local_residual_mean",
                "local_residual_q75",
                "local_residual_q90",
                "local_residual_max",
                "local_residual_std",
                "unexplained_operation_fraction",
                "global_transport_residual",
                "global_transport_angular_gap",
            ),
        )

        exceedance = np.maximum(
            distances - self.local_thresholds_[None, :, None], 0.0
        )
        exceedance = np.where(expanded_operation_mask, exceedance, 0.0)
        weight_sum = np.sum(exceedance, axis=2, keepdims=True)
        fallback = expanded_operation_mask.astype(np.float32)
        fallback /= np.maximum(fallback.sum(axis=2, keepdims=True), 1.0)
        weights = np.where(
            weight_sum > EPSILON,
            exceedance / np.maximum(weight_sum, EPSILON),
            fallback,
        )
        unexplained_residual = np.sum(residuals * weights[:, :, :, None], axis=2)
        boundary_increment = do_boundary - predicted_operation
        predicted_boundary = self.ob_transport_.predict(ob_operation)
        ob_residual = ob_boundary - predicted_boundary
        uptake_per_layer = np.stack(
            [
                _cosine(unexplained_residual, boundary_increment),
                _cosine(unexplained_residual, do_boundary),
                np.linalg.norm(boundary_increment, axis=2)
                / np.maximum(np.linalg.norm(unexplained_residual, axis=2), EPSILON),
                np.linalg.norm(unexplained_residual, axis=2),
                np.sum(exceedance, axis=2)
                / np.maximum(np.sum(expanded_operation_mask, axis=2), 1.0),
            ],
            axis=2,
        )
        operation_boundary_uptake_features = _layer_summaries(
            uptake_per_layer,
            (
                "boundary_unexplained_residual_cosine",
                "boundary_unexplained_operation_cosine",
                "boundary_uptake_ratio",
                "unexplained_residual_norm",
                "unexplained_residual_mass",
            ),
        )
        boundary_per_layer = np.stack(
            [
                np.linalg.norm(ob_residual, axis=2),
                1.0 - _cosine(predicted_boundary, ob_boundary),
                1.0 - _cosine(ob_operation, ob_boundary),
                np.linalg.norm(ob_residual, axis=2)
                / np.maximum(np.linalg.norm(ob_boundary, axis=2), EPSILON),
                np.linalg.norm(boundary_increment, axis=2),
                1.0 - _cosine(predicted_operation, do_boundary),
            ],
            axis=2,
        )
        boundary_features = _layer_summaries(
            boundary_per_layer,
            (
                "operation_boundary_transport_residual",
                "predicted_boundary_angular_gap",
                "direct_operation_boundary_gap",
                "boundary_unexplained_fraction",
                "boundary_increment_norm",
                "declaration_predicted_operation_boundary_gap",
            ),
        )
        return {
            "declaration_operation_deviation": declaration_operation_features,
            "operation_boundary_uptake": operation_boundary_uptake_features,
            "boundary_risk": boundary_features,
        }


def primary_feature_matrix(
    channels: dict[str, tuple[np.ndarray, list[str]]]
) -> tuple[np.ndarray, list[str]]:
    order = (
        "declaration_operation_deviation",
        "operation_boundary_uptake",
        "boundary_risk",
    )
    arrays = [channels[name][0] for name in order]
    names = [f"{channel}:{name}" for channel in order for name in channels[channel][1]]
    compact = []
    compact_names = []
    for channel, values in zip(order, arrays):
        compact.extend(
            [
                values.mean(axis=1),
                values.std(axis=1),
                values.max(axis=1),
                np.quantile(values, 0.9, axis=1),
            ]
        )
        compact_names.extend(
            [
                f"summary:{channel}:mean",
                f"summary:{channel}:std",
                f"summary:{channel}:max",
                f"summary:{channel}:q90",
            ]
        )
    summaries = np.column_stack(compact)
    align_mean = summaries[:, 0]
    uptake_mean = summaries[:, 4]
    boundary_mean = summaries[:, 8]
    interactions = np.column_stack(
        [
            np.sqrt(np.maximum(align_mean, 0.0) * np.maximum(uptake_mean, 0.0)),
            np.minimum(align_mean, uptake_mean),
            np.maximum(align_mean, uptake_mean),
            align_mean * boundary_mean,
            uptake_mean * boundary_mean,
        ]
    )
    interaction_names = [
        "interaction:alignment_uptake_chain",
        "interaction:alignment_uptake_min",
        "interaction:alignment_uptake_max",
        "interaction:alignment_boundary",
        "interaction:uptake_boundary",
    ]
    output = np.concatenate(arrays + [summaries, interactions], axis=1)
    return output.astype(np.float32), names + compact_names + interaction_names


def worst_source_fpr_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    sources: np.ndarray,
    target_fpr: float = 0.05,
) -> float:
    """Return a tie-safe threshold that bounds every observed source FPR."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    sources = np.asarray(sources).astype(str)
    if scores.shape != labels.shape or labels.shape != sources.shape:
        raise ValueError("Threshold arrays must have the same one-dimensional shape")
    if not 0.0 < target_fpr < 1.0:
        raise ValueError("target_fpr must be in (0, 1)")
    thresholds = []
    for source in np.unique(sources):
        benign = np.sort(scores[(sources == source) & (labels == 0)])[::-1]
        if not len(benign) or not np.isfinite(benign).all():
            raise ValueError(f"Source {source} lacks finite benign calibration scores")
        allowed = int(np.floor(target_fpr * len(benign) + 1e-12))
        thresholds.append(float(np.nextafter(benign[allowed], np.inf)))
    return max(thresholds)


@dataclass
class RegionalInputs:
    """All hidden-state views derived from the same pre-action prefill."""

    declaration: np.ndarray
    operation: np.ndarray
    boundary: np.ndarray
    do_declaration: np.ndarray
    do_operation: np.ndarray
    do_boundary: np.ndarray
    do_declaration_atoms: np.ndarray
    do_operation_atoms: np.ndarray
    description_mask: np.ndarray
    operation_mask: np.ndarray
    ob_operation: np.ndarray
    ob_boundary: np.ndarray

    def __len__(self) -> int:
        return int(len(self.declaration))

    def take(self, indices: np.ndarray) -> "RegionalInputs":
        return RegionalInputs(
            **{
                field: np.asarray(getattr(self, field))[indices]
                for field in self.__dataclass_fields__
            }
        )
