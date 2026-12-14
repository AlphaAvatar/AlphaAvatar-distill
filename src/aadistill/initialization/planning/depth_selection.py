"""Search-free depth selections: which teacher blocks a depth-compressed student keeps, by position alone.

Generic over the teacher's depth ``n_layers`` and the student's ``keep``; nothing here names a model, an experiment
or a layer count. A selection is a sorted list of 0-based teacher block indices, read by the builders that copy those
blocks (`frozen_mapping.keep_blocks`) and by the recurrent schedule (`layer_merge.spans_from_kept_blocks`: each kept
block stands for itself and the removed blocks after it).

``uniform_endpoint_kept`` keeps the first and the last block and splits the ``n_layers - 2`` interior blocks into
``keep - 2`` contiguous groups of near-equal size, keeping the first block of each group:

    s_i = 1 + round_half_up(i * (n_layers - 2) / (keep - 2)),   i = 0 .. keep - 3

computed on exact integers (no floating point, so the same on every platform), plus ``0`` and ``n_layers - 1``.
"""
from __future__ import annotations


class DepthSelectionError(ValueError):
    pass


def round_half_up(numerator: int, denominator: int) -> int:
    """``numerator / denominator`` rounded to the nearest integer, an exact half rounded up; integers only."""
    if denominator <= 0 or numerator < 0:
        raise DepthSelectionError("round_half_up takes a non-negative numerator and a positive denominator")
    return (2 * numerator + denominator) // (2 * denominator)


def endpoint_layers(n_layers: int) -> tuple[int, int]:
    """The first and the last teacher block (0-based)."""
    if int(n_layers) < 2:
        raise DepthSelectionError(f"a teacher of {n_layers} block(s) has no distinct first and last block")
    return 0, int(n_layers) - 1


def uniform_endpoint_kept(n_layers: int, keep: int) -> list[int]:
    """The first and last block, and the first block of each of ``keep - 2`` near-equal contiguous interior groups."""
    n, k = int(n_layers), int(keep)
    first, last = endpoint_layers(n)
    if not 2 <= k <= n:
        raise DepthSelectionError(f"keep must be between 2 and the teacher's {n} blocks, got {k}")
    if k == 2:
        return [first, last]
    interior = [1 + round_half_up(i * (n - 2), k - 2) for i in range(k - 2)]
    kept = [first, *interior, last]
    if len(set(kept)) != k or kept != sorted(kept):
        raise DepthSelectionError(f"the uniform selection of {k} of {n} blocks is not {k} distinct ordered blocks")
    return kept


def groups_of(n_layers: int, kept: list[int]) -> list[list[int]]:
    """Each kept block's contiguous teacher range: itself and the removed blocks up to the next kept one."""
    ks = [int(x) for x in kept]
    if not ks or ks[0] != 0 or ks != sorted(set(ks)) or ks[-1] >= int(n_layers):
        raise DepthSelectionError(f"{kept} is not a sorted selection that starts at block 0 of {n_layers}")
    ends = ks[1:] + [int(n_layers)]
    return [list(range(a, b)) for a, b in zip(ks, ends)]
