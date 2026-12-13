"""V3-MSE-R's post-hoc diagnostics (`v3_mse_posthoc`) on synthetic scored rows: the outcome classes, the termination
matrix and the both-natural subset, family concentration, thinking against non-thinking, and where a stop fell. The
real run reads the formal comparison's own rows and is refused unless they score like the committed result."""
from __future__ import annotations

from stages.depth_recurrence import v3_mse_posthoc as P


def row(i, correct, stop="eos", fam="f@v1", reason=None, valid=True, boxed=True):
    return {"task_id": i, "correct": correct, "stop_reason": stop, "generator_id": fam,
            "reason": reason or ("ok" if correct else "wrong_answer"), "protocol_valid": valid, "boxed_present": boxed}


def with_outcome(rows):
    return {r["task_id"]: {**r, "outcome": P.outcome(r)} for r in rows}


def test_outcome_classes():
    assert P.outcome(row("a", True)) == "correct"
    assert P.outcome(row("a", False)) == "natural_wrong_answer"
    assert P.outcome(row("a", False, reason="no_boxed", boxed=False)) == "natural_protocol_error"
    assert P.outcome(row("a", False, stop="degeneration", reason="unusable", valid=False)) == "degeneration_stop"
    assert P.outcome(row("a", False, stop="context_limit", reason="unusable", valid=False)) == "context_limit_hit"


def test_termination_matrix_and_both_natural():
    R = with_outcome([row("1", True), row("2", False), row("3", False, stop="degeneration"), row("4", False)])
    X = with_outcome([row("1", True), row("2", True), row("3", True), row("4", False, stop="degeneration")])
    t = P.terminations(R, X)
    m = t["matrix_R_rows_V3_columns"]
    assert m["natural_wrong_answer"]["correct"] == 1 and m["degeneration_stop"]["correct"] == 1
    assert m["natural_wrong_answer"]["degeneration_stop"] == 1 and m["correct"]["correct"] == 1
    b = t["both_naturally_terminated"]
    assert (b["n"], b["R_wrong_V3_right"], b["net_V3_minus_R"]) == (2, 1, 1)
    a = t["accuracy_among_own_natural_terminations"]
    assert (a["R"]["naturally_terminated"], a["R"]["correct"]) == (3, 1)
    assert (a["V3"]["naturally_terminated"], a["V3"]["correct"]) == (3, 3)


def test_family_concentration():
    R = with_outcome([row("1", False, fam="a@v1"), row("2", False, fam="a@v1"), row("3", False, fam="b@v1"),
                      row("4", True, fam="c@v1")])
    X = with_outcome([row("1", True, fam="a@v1"), row("2", True, fam="a@v1"), row("3", True, fam="b@v1"),
                      row("4", False, fam="c@v1")])
    c = P.families(R, X)["concentration"]
    assert c["net_total"] == 2 and c["top2"]["families"] == ["a@v1", "b@v1"] and c["top2"]["net"] == 3
    assert (c["families_positive"], c["families_negative"]) == (2, 1)


def test_modes_relation():
    T = with_outcome([row("1", True), row("2", True), row("3", False, stop="degeneration"), row("4", False)])
    N = with_outcome([row("1", True), row("2", False), row("3", True), row("4", False)])
    RT = with_outcome([row(i, False) for i in "1234"])
    RN = with_outcome([row(i, False) for i in "1234"])
    m = P.modes({"R": {"H-T": RT, "H-N": RN}, "V3": {"H-T": T, "H-N": N}})["V3"]
    assert (m["both_modes"], m["only_thinking"], m["only_non_thinking"], m["neither"]) == (1, 1, 1, 1)
    assert m["only_non_thinking_by_thinking_outcome"] == {"degeneration_stop": 1}


def test_either_mode_coverage_and_the_non_thinking_gains_by_r_s_thinking():
    """The second 2026-12-13 review's two summaries: the items right in at least one mode (a post-hoc union, never a
    deployment accuracy), and V3's non-thinking gains split by R's thinking answer (right / both R modes wrong)."""
    RT = with_outcome([row("1", True), row("2", False), row("3", False), row("4", False)])
    RN = with_outcome([row("1", False), row("2", False), row("3", True), row("4", False)])
    T = with_outcome([row(i, False) for i in "1234"])
    N = with_outcome([row("1", True), row("2", True), row("3", True), row("4", False)])
    m = P.modes({"R": {"H-T": RT, "H-N": RN}, "V3": {"H-T": T, "H-N": N}})
    assert (m["R"]["either_mode_correct"], m["V3"]["either_mode_correct"]) == (2, 3)
    cov = m["either_mode_coverage"]
    assert (cov["items"], cov["R"], cov["V3"], cov["V3_minus_R"]) == (4, 2, 3, 1)
    assert "not a deployment accuracy" in cov["reading"] and "not a formal metric" in cov["reading"]
    g = m["V3_non_thinking_gains"]
    assert (g["n"], g["R_thinking_correct"], g["R_both_modes_wrong"]) == (2, 1, 1)


def test_training_rows_are_compared_row_by_row_beside_the_interval_means():
    """The interval mean of V3 - R can be positive while some rows are negative: both are reported, each with its
    scope (the second 2026-12-13 review: 127 CE and 140 KD rows of 970 have V3 below R)."""
    curve = lambda vals: [{"step": s, "ce": v, "kd": v, "hidden": 0.1} for s, v in vals]      # noqa: E731
    val = lambda: [{"step": 0, "val_ce": 1.0, "val_kd": 1.0}, {"step": 3, "val_ce": 0.9, "val_kd": 0.9}]  # noqa: E731
    tr = {"R": {"curve": curve([(1, 1.0), (2, 1.0), (3, 1.0)]), "validation": val()},
          "V3": {"curve": curve([(1, 0.9), (2, 1.2), (3, 1.2)]), "validation": val()}}
    sched = [0] * 23 + [14] * 9 + [15] * 4
    result = {"layers": {"by_layer": [{"layer": 0, "probe_norm_ratio": [1.0, 1.0], "probe_rel_sq_err": [0.0, 0.1]}],
                         "probe": {}, "validation": {}},
              "training": tr, "structure": {"V3": {"layer_to_block": sched}},
              "monitor": {"summary": [{"step": 10, "batch": 0, "rho": 0.2, "cos": 0.1, "cos_total": 0.9}]}}
    h = P.hidden_and_gradients(result)
    gap = h["train_vs_validation"][0]
    assert gap["ce"]["train_V3_minus_R"] > 0 and gap["rows_V3_below_R"] == {"ce": 1, "kd": 1}
    p = h["train_rows_paired"]
    assert (p["rows"], p["ce"]["V3_below_R"], p["ce"]["V3_above_R"], p["ce"]["equal"]) == (3, 1, 2, 0)
    assert "interval means" in p["reading"]


def test_a_preclosed_think_span_puts_every_stop_in_the_answer():
    assert P.region("preclosed", False) == "answer_think_preclosed"
    assert P.region("self_opening", False) == "inside_thinking_span"
    assert P.region("self_opening", True) == "after_think_close"
