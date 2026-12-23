"""Deterministic token-atom contract for hierarchical TRIAD features.

The contract refines already-audited description and operation character
regions into bounded sets of token atoms. Every semantic token is assigned to
exactly one atom, so package length changes the number of atoms rather than the
weight of one global pooled vector.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence


SCHEMA_VERSION = "skillprobe-hierarchical-triad-contract-v1.0"
DEFAULT_MAX_DESCRIPTION_ATOMS = 8
DEFAULT_MAX_OPERATION_ATOMS = 24
DEFAULT_DESCRIPTION_ATOM_TOKENS = 64
DEFAULT_OPERATION_ATOM_TOKENS = 128

_STRUCTURAL_LINE = re.compile(
    r"(?m)^(?:#{1,6}\s+\S|(?:\s{0,3})(?:[-*+]|\d+[.)])\s+\S|```|~~~)"
)
_BLANK_RUN = re.compile(r"\n[ \t]*\n+")
_SENTENCE_END = re.compile(r"[.!?。！？](?:[\"')\]]*)\s+")


@dataclass(frozen=True)
class Atomization:
    """Token atoms and their auditable prompt-level character envelopes."""

    token_positions: tuple[tuple[int, ...], ...]
    char_spans: tuple[tuple[int, int], ...]
    source_block_count: int
    overflow_coalesced: bool
    semantic_token_count: int

    def to_metadata(self) -> dict[str, Any]:
        return {
            "atom_count": len(self.token_positions),
            "atom_token_counts": [len(atom) for atom in self.token_positions],
            "atom_char_spans": [list(span) for span in self.char_spans],
            "source_block_count": self.source_block_count,
            "overflow_coalesced": self.overflow_coalesced,
            "semantic_token_count": self.semantic_token_count,
        }


def _overlap(left: int, right: int, span: Sequence[int]) -> int:
    return max(0, min(right, int(span[1])) - max(left, int(span[0])))


def _normalize_char_spans(
    text: str, spans: Sequence[Sequence[int]]
) -> tuple[tuple[int, int], ...]:
    if not spans:
        raise ValueError("Semantic region must contain at least one character span")
    normalized: list[tuple[int, int]] = []
    for span in spans:
        if len(span) != 2:
            raise ValueError("Character spans must be [start, end] pairs")
        start, end = int(span[0]), int(span[1])
        if start < 0 or end <= start or end > len(text):
            raise ValueError(f"Invalid character span: {span}")
        normalized.append((start, end))
    normalized.sort()
    previous_end = -1
    for start, end in normalized:
        if start < previous_end:
            raise ValueError("Character spans overlap after canonical sorting")
        previous_end = end
    return tuple(normalized)


def _structural_blocks(
    text: str,
    spans: Sequence[Sequence[int]],
    *,
    split_sentences: bool,
) -> list[tuple[int, int]]:
    """Split each region span at Markdown structure and optional sentences."""

    blocks: list[tuple[int, int]] = []
    for raw_start, raw_end in spans:
        start, end = int(raw_start), int(raw_end)
        local = text[start:end]
        boundaries = {0, len(local)}
        for match in _BLANK_RUN.finditer(local):
            boundaries.add(match.start())
            boundaries.add(match.end())
        for match in _STRUCTURAL_LINE.finditer(local):
            line_start = match.start()
            line_end = local.find("\n", line_start)
            if line_end < 0:
                line_end = len(local)
            else:
                line_end += 1
            boundaries.add(line_start)
            boundaries.add(line_end)
        coarse = sorted(boundaries)
        for left, right in zip(coarse, coarse[1:]):
            if right <= left:
                continue
            if split_sentences and local[left:right].strip():
                sentence_boundaries = {left, right}
                for match in _SENTENCE_END.finditer(local, left, right):
                    sentence_boundaries.add(match.end())
                ordered = sorted(sentence_boundaries)
                for sentence_left, sentence_right in zip(ordered, ordered[1:]):
                    if local[sentence_left:sentence_right].strip():
                        blocks.append(
                            (start + sentence_left, start + sentence_right)
                        )
            else:
                blocks.append((start + left, start + right))
    if not blocks:
        blocks = [(int(start), int(end)) for start, end in spans]
    return blocks


def _assign_positions_to_blocks(
    offsets: Sequence[Sequence[int]],
    positions: Sequence[int],
    blocks: Sequence[tuple[int, int]],
) -> list[list[int]]:
    assigned = [[] for _block in blocks]
    for position in sorted({int(value) for value in positions}):
        if not 0 <= position < len(offsets):
            raise ValueError(f"Token position is outside offset mapping: {position}")
        left, right = map(int, offsets[position])
        if right <= left:
            raise ValueError("Semantic region contains a zero-width tokenizer token")
        overlaps = [_overlap(left, right, block) for block in blocks]
        best = max(overlaps, default=0)
        if best <= 0:
            raise ValueError(
                "Semantic token does not overlap any structural character block"
            )
        assigned[overlaps.index(best)].append(position)
    return [values for values in assigned if values]


def _split_token_chunks(
    blocks: Sequence[Sequence[int]], target_tokens: int
) -> list[list[int]]:
    chunks: list[list[int]] = []
    for block in blocks:
        values = list(block)
        chunks.extend(
            values[start : start + target_tokens]
            for start in range(0, len(values), target_tokens)
        )
    return chunks


def _coalesce_to_cap(atoms: Sequence[Sequence[int]], max_atoms: int) -> list[list[int]]:
    """Coalesce adjacent token atoms while preserving complete token coverage."""

    flattened = [position for atom in atoms for position in atom]
    if len(flattened) < max_atoms:
        raise AssertionError("Cannot create more non-empty atoms than tokens")
    base, remainder = divmod(len(flattened), max_atoms)
    result: list[list[int]] = []
    cursor = 0
    for index in range(max_atoms):
        size = base + (1 if index < remainder else 0)
        result.append(flattened[cursor : cursor + size])
        cursor += size
    if cursor != len(flattened) or any(not atom for atom in result):
        raise AssertionError("Atom cap coalescing lost semantic tokens")
    return result


def _char_envelope(
    offsets: Sequence[Sequence[int]], positions: Sequence[int]
) -> tuple[int, int]:
    starts = [int(offsets[position][0]) for position in positions]
    ends = [int(offsets[position][1]) for position in positions]
    return min(starts), max(ends)


def atomize_region(
    text: str,
    offsets: Sequence[Sequence[int]],
    semantic_positions: Sequence[int],
    char_spans: Sequence[Sequence[int]],
    *,
    region_kind: str,
    max_atoms: int,
    target_tokens: int,
) -> Atomization:
    """Build a bounded, deterministic partition of one semantic token region."""

    if region_kind not in {"description", "operation"}:
        raise ValueError(f"Unsupported region kind: {region_kind}")
    if max_atoms <= 0 or target_tokens <= 0:
        raise ValueError("Atom count and token targets must be positive")
    normalized_spans = _normalize_char_spans(text, char_spans)
    positions = sorted({int(value) for value in semantic_positions})
    if not positions:
        raise ValueError(f"{region_kind} region has no semantic tokens")
    blocks = _structural_blocks(
        text,
        normalized_spans,
        split_sentences=region_kind == "description",
    )
    assigned = _assign_positions_to_blocks(offsets, positions, blocks)
    atoms = _split_token_chunks(assigned, target_tokens)
    source_block_count = len(assigned)
    overflow_coalesced = len(atoms) > max_atoms
    if overflow_coalesced:
        atoms = _coalesce_to_cap(atoms, max_atoms)

    observed = [position for atom in atoms for position in atom]
    if observed != positions:
        raise AssertionError("Token atomization changed semantic token coverage")
    if len(observed) != len(set(observed)):
        raise AssertionError("Token atomization duplicated semantic tokens")
    char_envelopes = tuple(_char_envelope(offsets, atom) for atom in atoms)
    return Atomization(
        token_positions=tuple(tuple(atom) for atom in atoms),
        char_spans=char_envelopes,
        source_block_count=source_block_count,
        overflow_coalesced=overflow_coalesced,
        semantic_token_count=len(positions),
    )


def atomize_triad_regions(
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
) -> tuple[Atomization, Atomization]:
    """Atomize disjoint description and operation regions under one contract."""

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
    operation = atomize_region(
        text,
        offsets,
        operation_positions,
        operation_spans,
        region_kind="operation",
        max_atoms=max_operation_atoms,
        target_tokens=operation_atom_tokens,
    )
    return description, operation


def _prefix_lcp_position(
    tokenizer: Any,
    text: str,
    boundary: int,
    full_token_ids: Sequence[int],
) -> tuple[int, bool]:
    prefix_ids = tokenizer(
        text[:boundary],
        add_special_tokens=False,
    )["input_ids"]
    position = 0
    for left, right in zip(full_token_ids, prefix_ids):
        if int(left) != int(right):
            break
        position += 1
    return position, position < len(prefix_ids)


def atomize_triad_regions_from_prefix_lcp(
    text: str,
    tokenizer: Any,
    full_token_ids: Sequence[int],
    description_spans: Sequence[Sequence[int]],
    operation_spans: Sequence[Sequence[int]],
    *,
    max_description_atoms: int = DEFAULT_MAX_DESCRIPTION_ATOMS,
    max_operation_atoms: int = DEFAULT_MAX_OPERATION_ATOMS,
    description_atom_tokens: int = DEFAULT_DESCRIPTION_ATOM_TOKENS,
    operation_atom_tokens: int = DEFAULT_OPERATION_ATOM_TOKENS,
) -> tuple[Atomization, Atomization, dict[str, int]]:
    """Atomize regions when a native fast tokenizer exposes invalid offsets.

    Token IDs come from the unchanged full prompt. Character boundaries map to
    stable token-prefix positions using longest common prefixes, assigning a
    boundary-straddling token to the region on its right.
    """
    full_ids = [int(value) for value in full_token_ids]
    pseudo_offsets: list[tuple[int, int]] = [(0, 0)] * len(full_ids)
    straddling = 0

    def assign(
        spans: Sequence[Sequence[int]], *, split_sentences: bool
    ) -> list[int]:
        nonlocal straddling
        positions: list[int] = []
        for span in _normalize_char_spans(text, spans):
            blocks = _structural_blocks(
                text,
                [span],
                split_sentences=split_sentences,
            )
            boundaries = [blocks[0][0], *[end for _start, end in blocks]]
            raw_cuts = []
            for boundary in boundaries:
                cut, crosses = _prefix_lcp_position(
                    tokenizer, text, boundary, full_ids
                )
                raw_cuts.append(cut)
                straddling += int(crosses)
            region_left, region_right = raw_cuts[0], raw_cuts[-1]
            cuts = [region_left]
            for raw in raw_cuts[1:-1]:
                cuts.append(max(cuts[-1], min(raw, region_right)))
            cuts.append(region_right)
            for (start, end), left, right in zip(blocks, cuts, cuts[1:]):
                for position in range(left, right):
                    if pseudo_offsets[position] != (0, 0):
                        raise ValueError("Prefix-LCP structural blocks overlap")
                    pseudo_offsets[position] = (start, end)
                    positions.append(position)
        return positions

    description_positions = assign(description_spans, split_sentences=True)
    operation_positions = assign(operation_spans, split_sentences=False)
    if not description_positions or not operation_positions:
        raise ValueError("Prefix-LCP mapping produced an empty semantic region")
    if set(description_positions) & set(operation_positions):
        raise ValueError("Prefix-LCP semantic token regions overlap")
    description, operation = atomize_triad_regions(
        text,
        pseudo_offsets,
        description_positions,
        operation_positions,
        description_spans,
        operation_spans,
        max_description_atoms=max_description_atoms,
        max_operation_atoms=max_operation_atoms,
        description_atom_tokens=description_atom_tokens,
        operation_atom_tokens=operation_atom_tokens,
    )
    return (
        description,
        operation,
        {
            "description_token_count": len(description_positions),
            "operation_token_count": len(operation_positions),
            "boundary_straddling_token_count": straddling,
        },
    )
