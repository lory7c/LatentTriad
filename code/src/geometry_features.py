"""Geometry feature adapter for branch readouts."""
from __future__ import annotations
from typing import Any
import numpy as np
from regional_encoders import primary_feature_matrix

def mechanism_matrix(encoder: Any, inputs: Any) -> np.ndarray:
    channels = encoder.transform(
        inputs.do_declaration,
        inputs.do_operation,
        inputs.do_boundary,
        inputs.do_declaration_atoms,
        inputs.do_operation_atoms,
        inputs.description_mask,
        inputs.operation_mask,
        inputs.ob_operation,
        inputs.ob_boundary,
    )
    matrix, _names = primary_feature_matrix(channels)
    return matrix
