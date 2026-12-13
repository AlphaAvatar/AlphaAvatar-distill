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


def test_a_preclosed_think_span_puts_every_stop_in_the_answer():
    assert P.region("preclosed", False) == "answer_think_preclosed"
    assert P.region("self_opening", False) == "inside_thinking_span"
    assert P.region("self_opening", True) == "after_think_close"
