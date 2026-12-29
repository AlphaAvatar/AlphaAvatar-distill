"""The persistent upper-outlier rule (`aadistill.training.module_outliers`): per batch, per point, log1p + modified
z-score (MAD) > threshold; persistent when flagged in at least ``min_batches`` batches; and its boundaries.

The rule is generic: term keys are any hashables, the thresholds the caller's. These tests use the frozen MOI rule's
values (3.5, 5 of 8, ``min_samples`` 5) only as numbers.
"""
from __future__ import annotations

import math
import statistics

import pytest

from aadistill.training import module_outliers as MOUT

RULE = {"threshold": 3.5, "min_samples": 5, "min_batches": 5}


def normal_errors(n=36, base=1.0, spread=0.05, seed=0):
    """Deterministic, mildly varied errors around ``base``."""
    return {l: base * (1 + spread * math.sin(1.7 * l + seed)) for l in range(n)}


def batches(k=8, **kw):
    return [normal_errors(seed=b, **kw) for b in range(k)]


def test_all_normal_terms_flag_nothing_and_the_robust_mean_is_the_mean():
    bs = batches()
    got = MOUT.persistent_upper_outliers(bs, RULE)
    assert got["persistent"] == [] and got["retained"] == list(range(36))
    assert all(c == 0 for c in got["counts"].values())
    for b in bs:
        assert MOUT.retained_mean(b, got["persistent"]) == pytest.approx(statistics.fmean(b.values()))


def test_one_persistent_extreme_term_is_flagged_in_every_batch_and_excluded():
    bs = batches()
    for b in bs:
        b[7] = 5000.0
    got = MOUT.persistent_upper_outliers(bs, RULE)
    assert got["persistent"] == [7] and got["counts"][7] == 8
    assert all(p["method"] == "mad" and p["outliers"] == [7] for p in got["batches"])
    b0 = bs[0]
    assert MOUT.retained_mean(b0, [7]) == pytest.approx(statistics.fmean(v for k, v in b0.items() if k != 7))


def test_an_outlier_in_fewer_batches_than_min_batches_is_not_persistent():
    bs = batches()
    for b in bs[:4]:                          #: 4 of 8 < 5
        b[3] = 900.0
    got = MOUT.persistent_upper_outliers(bs, RULE)
    assert got["counts"][3] == 4 and got["persistent"] == []
    bs[4][3] = 900.0                          #: 5 of 8 reaches it
    assert MOUT.persistent_upper_outliers(bs, RULE)["persistent"] == [3]


def test_several_persistent_terms_are_all_excluded_and_the_rest_retained():
    bs = batches()
    for b in bs:
        b[4], b[13], b[30] = 80.0, 300.0, 40.0
    got = MOUT.persistent_upper_outliers(bs, RULE)
    assert got["persistent"] == [4, 13, 30]
    assert got["retained"] == [l for l in range(36) if l not in (4, 13, 30)]


def test_the_lower_side_is_never_flagged_and_equality_with_the_threshold_is_not_an_outlier():
    b = normal_errors()
    b[5] = 0.0                                #: far below: an upper rule never excludes a small error
    got = MOUT.batch_upper_outliers(b, RULE)
    assert 5 not in got["outliers"] and got["z"][5] < -3.5
    b[11] = 40.0
    top = MOUT.batch_upper_outliers(b, RULE)["z"][11]
    assert top > 3.5
    at = MOUT.batch_upper_outliers(b, {**RULE, "threshold": top})       #: exactly at the threshold: not flagged
    assert 11 not in at["outliers"]
    assert 11 in MOUT.batch_upper_outliers(b, {**RULE, "threshold": top * (1 - 1e-12)})["outliers"]


def test_points_are_read_independently():
    """The rule takes one point's terms per call: an extreme FFN term never moves the attention reading."""
    att, ffn = normal_errors(), normal_errors()
    ffn[7] = 1e6
    a, f = MOUT.batch_upper_outliers(att, RULE), MOUT.batch_upper_outliers(ffn, RULE)
    assert a["outliers"] == [] and f["outliers"] == [7]
    assert a["median"] == MOUT.batch_upper_outliers(normal_errors(), RULE)["median"]


def test_mad_zero_falls_back_to_the_mean_absolute_deviation_and_a_single_extreme_term_never_escapes():
    b = {l: 1.0 for l in range(36)}
    b[9] = 50.0
    got = MOUT.batch_upper_outliers(b, RULE)
    assert got["mad"] == 0 and got["method"] == "meanad_fallback" and got["outliers"] == [9]
    assert got["z"][9] == pytest.approx(36 / MOUT.MEANAD_CONSTANT)          #: n / 1.2533 for one term among equals
    #: the smallest testable batch still catches one extreme term among equal ones: 5 / 1.2533 > 3.5
    small = {l: 1.0 for l in range(5)}
    small[4] = 1e4
    assert MOUT.batch_upper_outliers(small, RULE)["outliers"] == [4]


def test_every_equal_error_flags_nothing():
    got = MOUT.batch_upper_outliers({l: 2.0 for l in range(10)}, RULE)
    assert got["method"] == "constant" and got["outliers"] == []


def test_too_few_terms_are_not_testable_and_flag_nothing():
    got = MOUT.batch_upper_outliers({0: 1.0, 1: 1.0, 2: 1.0, 3: 1e9}, RULE)
    assert got["testable"] is False and got["outliers"] == [] and "min_samples" in got["why"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, "1.0", None, True])
def test_a_non_finite_or_negative_error_is_a_numerical_fault_not_an_outlier(bad):
    b = normal_errors()
    b[3] = bad
    with pytest.raises(MOUT.OutlierInputError, match="finite non-negative"):
        MOUT.batch_upper_outliers(b, RULE)


def test_batches_with_other_terms_and_impossible_rules_are_refused():
    bs = batches()
    del bs[2][5]
    with pytest.raises(MOUT.OutlierInputError, match="other terms"):
        MOUT.persistent_upper_outliers(bs, RULE)
    with pytest.raises(MOUT.OutlierInputError, match="min_batches"):
        MOUT.persistent_upper_outliers(batches(k=3), RULE)
    for bad in ({"threshold": 0, "min_samples": 5, "min_batches": 5}, {"threshold": 3.5, "min_samples": 2,
                                                                         "min_batches": 5},
                {"threshold": 3.5, "min_samples": 5}, {**RULE, "extra": 1}, {**RULE, "id": "other"}):
        with pytest.raises(MOUT.OutlierInputError):
            MOUT.validate_rule(bad)


def test_an_empty_retained_set_is_refused():
    with pytest.raises(MOUT.OutlierInputError, match="no retained term"):
        MOUT.retained_mean({0: 1.0, 1: 2.0}, [0, 1])


def test_the_rule_identity_is_its_canonical_json():
    a = MOUT.rule_identity(RULE)
    assert a == MOUT.rule_identity({"min_batches": 5, "threshold": 3.5, "min_samples": 5, "id": MOUT.RULE_ID})
    assert a != MOUT.rule_identity({**RULE, "threshold": 3.0})
    assert MOUT.persistent_upper_outliers(batches(), RULE)["rule_sha256"] == a
