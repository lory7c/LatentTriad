"""File-preserving token atoms for LatentTriad-Local.

Token chunking preserves semantic-token coverage but flattens every operation atom
before enforcing its global atom cap. That behavior can merge a short file with
an unrelated long file. This contract keeps operation spans independent and
fails explicitly when capacity is insufficient.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

try:
    from .token_atoms import (
        DEFAULT_DESCRIPTION_ATOM_TOKENS,
        DEFAULT_MAX_DESCRIPTION_ATOMS,
        Atomization,
        _char_envelope,
        _normalize_char_spans,
        _overlap,
        atomize_region,
    )
except ImportError:  # Direct module imports used by standalone tests and scripts.
    from token_atoms import (
        DEFAULT_DESCRIPTION_ATOM_TOKENS,
        DEFAULT_MAX_DESCRIPTION_ATOMS,
        Atomization,
        _char_envelope,
        _normalize_char_spans,
        _overlap,
        atomize_region,
    )


SCHEMA_VERSION = "skillprobe-hierarchical-triad-contract-v2.0"
DEFAULT_MAX_OPERATION_ATOMS = 256
DEFAULT_OPERATION_ATOM_TOKENS = 128


class AtomCapacityExceeded(ValueError):
    """Raised instead of silently coalescing atoms across source spans."""


@dataclass(frozen=True)
class FileAwareAtomization:
    """Operation atoms with an auditable source-span assignment."""

    token_positions: tuple[tuple[int, ...], ...]
    char_spans: tuple[tuple[int, int], ...]
    source_span_indices: tuple[int, ...]
    source_span_count: int
    semantic_token_count: int
    max_atoms: int
    target_tokens: int

    @property
    def source_block_count(self) -> int:
        return self.source_span_count

    @property
    def overflow_coalesced(self) -> bool:
        return False

    def to_metadata(self) -> dict[str, Any]:
        return {
            "atom_count": len(self.token_positions),
            "atom_token_counts": [len(atom) for atom in self.token_positions],
            "atom_char_spans": [list(span) for span in self.char_spans],
            "atom_source_span_indices": list(self.source_span_indices),
            "source_span_count": self.source_span_count,
            "source_block_count": self.source_span_count,
            "overflow_coalesced": False,
            "cross_span_coalescing": False,
            "semantic_token_count": self.semantic_token_count,
            "max_atoms": self.max_atoms,
            "target_tokens": self.target_tokens,
        }


def _assign_positions_to_spans(
    offsets: Sequence[Sequence[int]],
    positions: Sequence[int],
    spans: Sequence[Sequence[int]],
) -> list[list[int]]:
    assigned = [[] for _span in spans]
    for position in sorted({int(value) for value in positions}):
        if not 0 <= position < len(offsets):
            raise ValueError(f"Token position is outside offset mapping: {position}")
        left, right = map(int, offsets[position])
        if right <= left:
            raise ValueError("Semantic region contains a zero-width tokenizer token")
        overlaps = [_overlap(left, right, span) for span in spans]
        best = max(overlaps, default=0)
        if best <= 0:
            raise ValueError("Operation token does not overlap any source span")
        assigned[overlaps.index(best)].append(position)
    return assigned


def atomize_operation_preserving_spans(
    text: str,
    offsets: Sequence[Sequence[int]],
    semantic_positions: Sequence[int],
    char_spans: Sequence[Sequence[int]],
    *,
    max_atoms: int = DEFAULT_MAX_OPERATION_ATOMS,
    target_tokens: int = DEFAULT_OPERATION_ATOM_TOKENS,
) -> FileAwareAtomization:
    """Chunk operation tokens within source spans, never across them."""

    if max_atoms <= 0 or target_tokens <= 0:
        raise ValueError("Atom count and token targets must be positive")
    normalized_spans = _normalize_char_spans(text, char_spans)
    positions = sorted({int(value) for value in semantic_positions})
    if not positions:
        raise ValueError("operation region has no semantic tokens")

    assigned = _assign_positions_to_spans(offsets, positions, normalized_spans)
    atoms: list[list[int]] = []
    source_indices: list[int] = []
    for span_index, span_positions in enumerate(assigned):
        for start in range(0, len(span_positions), target_tokens):
            atom = span_positions[start : start + target_tokens]
            if atom:
                atoms.append(atom)
                source_indices.append(span_index)

    if len(atoms) > max_atoms:
        raise AtomCapacityExceeded(
            f"File-preserving operation atom count {len(atoms)} exceeds "
            f"declared capacity {max_atoms}"
        )
    observed = sorted(position for atom in atoms for position in atom)
    if observed != positions:
        raise AssertionError("File-preserving atomization changed token coverage")
    if len(observed) != len(set(observed)):
        raise AssertionError("File-preserving atomization duplicated semantic tokens")

    for atom, source_index in zip(atoms, source_indices):
        span = normalized_spans[source_index]
        for position in atom:
            left, right = map(int, offsets[position])
            if _overlap(left, right, span) <= 0:
                raise AssertionError("Operation atom crossed its source-span boundary")

    return FileAwareAtomization(
        token_positions=tuple(tuple(atom) for atom in atoms),
        char_spans=tuple(_char_envelope(offsets, atom) for atom in atoms),
        source_span_indices=tuple(source_indices),
        source_span_count=len(normalized_spans),
        semantic_token_count=len(positions),
        max_atoms=max_atoms,
        target_tokens=target_tokens,
    )


def atomize_triad_regions_file_aware(
    text: str,
    offsets: Sequence[Sequence[int]],
    description_positions: Sequence[int],
    operation_positions: Sequence[int],
    description_spans: Sequence[Sequence[int]],
    operation_spans: Sequence[Sequence[int]],
    *,
    max_description_atoms: int = DEFAULT_MAX_DESCRIPTION_ATOMS,
    max_operation_atoms: int = DEFAULT_MAX_OPERATION_ATOMS,
    description_atom_tokens: int = DEFAULT_DESCRIPTION_ATOM_TOKENS,
    operation_atom_tokens: int = DEFAULT_OPERATION_ATOM_TOKENS,
) -> tuple[Atomization, FileAwareAtomization]:
    """Atomize D with token chunks and O with file-preserving boundaries."""

    description_set = {int(value) for value in description_positions}
    operation_set = {int(value) for value in operation_positions}
    if description_set & operation_set:
        raise ValueError("Description and operation token regions overlap")
    description = atomize_region(
        text,
        offsets,
        description_positions,
        description_spans,
        region_kind="description",
        max_atoms=max_description_atoms,
        target_tokens=description_atom_tokens,
    )
    operation = atomize_operation_preserving_spans(
        text,
        offsets,
        operation_positions,
        operation_spans,
        max_atoms=max_operation_atoms,
        target_tokens=operation_atom_tokens,
    )
    return description, operation


def padded_source_span_indices(
    atomization: FileAwareAtomization, maximum: int
) -> list[int]:
    """Return fixed-width atom-to-span indices, using -1 for padding."""

    if maximum < len(atomization.source_span_indices):
        raise ValueError("Source-span index capacity is smaller than atom count")
    return [*atomization.source_span_indices, *([-1] * (maximum - len(atomization.source_span_indices)))]
