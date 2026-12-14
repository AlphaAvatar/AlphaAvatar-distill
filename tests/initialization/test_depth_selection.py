"""`aadistill.initialization.planning.depth_selection`: the search-free endpoint-preserving uniform selection, on any
teacher depth and student depth (the maintainer's 36 -> 16 table of 2026-12-14 is one case among many)."""
from __future__ import annotations

from fractions import Fraction

import pytest

from aadistill.initialization.planning import depth_selection as DS
from aadistill.initialization.planning.layer_merge import spans_from_kept_blocks

#: the maintainer's frozen U-FL-16 table (brief 2026-12-14), 1-based teacher layers -> here 0-based
TABLE_36_16 = [0, 1, 3, 6, 8, 11, 13, 16, 18, 20, 23, 25, 28, 30, 33, 35]
CALLS_36_16 = [1, 2, 3, 2, 3, 2, 3, 2, 2, 3, 2, 3, 2, 3, 2, 1]


def test_the_36_to_16_selection_is_the_frozen_table():
    kept = DS.uniform_endpoint_kept(36, 16)
    assert kept == TABLE_36_16
    assert [len(g) for g in DS.groups_of(36, kept)] == CALLS_36_16
    assert [len(s) for s in spans_from_kept_blocks(36, kept)] == CALLS_36_16


def _reference(n: int, k: int) -> list[int]:
    """The formula on exact rationals, an exact half rounded up (independent of the integer arithmetic)."""
    out = [0]
    for i in range(k - 2):
        q = Fraction(i * (n - 2), k - 2)
        out.append(1 + int(q) + (1 if q - int(q) >= Fraction(1, 2) else 0))
    return out + [n - 1] if k >= 2 else out


@pytest.mark.parametrize("n", [2, 3, 4, 7, 12, 24, 28, 36, 48, 64, 80])
def test_every_legal_depth_is_endpoint_preserving_ordered_and_balanced(n):
    for k in range(2, n + 1):
        kept = DS.uniform_endpoint_kept(n, k)
        assert kept == _reference(n, k)
        assert len(kept) == k and kept == sorted(set(kept)) and kept[0] == 0 and kept[-1] == n - 1
        if k > 2:
            groups = DS.groups_of(n, kept)
            assert groups[0] == [0] and groups[-1] == [n - 1]           #: the endpoints stand alone
            sizes = [len(g) for g in groups[1:-1]]                      #: the interior groups
            assert sum(sizes) + 2 == n and max(sizes) - min(sizes) <= 1, (n, k, sizes)


def test_keep_two_and_keep_all_are_the_endpoints_and_the_identity():
    assert DS.uniform_endpoint_kept(36, 2) == [0, 35]
    assert DS.uniform_endpoint_kept(36, 36) == list(range(36))


def test_an_exact_half_rounds_up():
    #: 7 blocks, keep 6: the interior 5 blocks in 4 groups, i = 2 gives 10/4 = 2.5 -> 3 (Python's round() gives 2)
    assert DS.round_half_up(10, 4) == 3 and round(10 / 4) == 2
    assert DS.uniform_endpoint_kept(7, 6) == [0, 1, 2, 4, 5, 6]


@pytest.mark.parametrize("n,k", [(1, 1), (36, 1), (36, 37), (0, 0)])
def test_an_impossible_selection_is_refused(n, k):
    with pytest.raises(DS.DepthSelectionError):
        DS.uniform_endpoint_kept(n, k)


def test_groups_refuse_a_selection_without_the_first_block():
    with pytest.raises(DS.DepthSelectionError):
        DS.groups_of(36, [1, 5, 35])
