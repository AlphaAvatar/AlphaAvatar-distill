"""A pair kind's attempt terms (maintainer review 2026-12-15, P1-B5) and its resume and launch chain (P1-B4): the pair
and each arm alone priced by an attempt rule recomputed at every issue, the barrier and the relay serialization in
the bounds, the terms carried by the artifact into the command and the on-pod gate, a pair resume naming one archive
per arm, and no launch of a ruled kind without its terms."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from stages.depth_merge import attempt_budget as AB
from stages.depth_merge import session as S

KIND = "v3_mse_fl_train"
A, B = "depth_loop_rfl_mse", "depth_loop_ufl_mse"


def _rule(pair: bool = True) -> dict:
    from stages.depth_recurrence import fl_quote as Q
    pr, one = Q.attempt_rules(Q.v3_measured(), 1.11)
    return pr if pair else one


def _state(from_step=0, final=False, done=()):
    return {"fresh": from_step == 0 and not final, "units": {"u": {"from_step": from_step, "total_steps": 9701,
                                                                 "final_durable": final, "modes": ["H-T", "H-N"],
                                                                 "modes_complete": list(done), "evidence": True}}}


SESSION = {"hard_terminate_minutes": 2000.0, "before_driver_minutes": 30.0, "training_reserve_seconds": 3000.0,
           "restore_seconds": {"save_point": 600.0, "final": 200.0}}


def test_the_pair_rule_prices_the_barrier_the_relay_queue_and_the_slowdown_into_each_arm():
    pr, one = _rule(True), _rule(False)
    ar = AB.arm_rule(pr)
    b, b1 = AB.bounds(ar, ["H-T", "H-N"]), AB.bounds(one, ["H-T", "H-N"])
    assert b["barrier_allowance_minutes"] == pr["pair"]["barrier_timeout_minutes"] + pr["pair"]["child_margin_minutes"]
    assert b["pre_training_minutes"] > b1["pre_training_minutes"] + b["barrier_allowance_minutes"] - 0.1
    assert b["post_training_minutes"] == pytest.approx(b1["post_training_minutes"] + pr["pair"]["relay_serialization_minutes"], abs=0.11)
    assert ar["training"]["step_seconds_expected"] == pytest.approx(one["training"]["step_seconds_expected"] * 1.05, abs=1e-3)
    assert "barrier_allowance_minutes" not in b1                          #: one arm alone: V3-MSE-R's own bounds


def test_every_arm_of_a_pair_must_fit_and_a_done_arm_resumes_alone():
    pr = _rule()
    t = AB.pair_attempt_terms(pr, driver_minutes=1768.1, states={A: _state(), B: _state()}, session=SESSION)
    assert t["feasible"] and set(t["unit_deadline_hours"]) == {A, B} and AB.training_rule_of(t, A)["total_steps"] == 9701
    t = AB.pair_attempt_terms(pr, driver_minutes=1500.0, states={A: _state(), B: _state(6624)}, session=SESSION)
    assert not t["feasible"] and A in t["why"]                             #: the arm from step 0 does not fit
    with pytest.raises(AB.NoFeasibleAttempt, match="resumes alone"):
        AB.pair_attempt_terms(pr, driver_minutes=1768.1, states={A: _state(), B: _state(final=True, done=("H-T", "H-N"))},
                              session=SESSION)


def test_a_later_attempt_s_cap_is_what_the_kind_s_one_envelope_leaves():
    got = AB.available_cap(per_session_cap_usd=35.3253, teardown_reserve_usd=1.0, envelope_remaining_usd=71.9681 - 50.0,
                           project_remaining_usd=27.3, balance_usd=27.31)
    assert got["cap_usd"] == 21.96 and got["binding"] == "envelope_remaining"
    got = AB.available_cap(per_session_cap_usd=35.3253, teardown_reserve_usd=1.0, envelope_remaining_usd=21.9681,
                           project_remaining_usd=15.0, balance_usd=40.0)
    assert got["cap_usd"] == 14.0 and got["binding"] == "project_remaining_less_reserve"


def test_the_pod_gate_reads_its_own_arm_s_rule_from_a_pair_artifact():
    from stages.depth_merge import train_driver as TDR
    pr = _rule()
    t = AB.pair_attempt_terms(pr, driver_minutes=1768.1, states={A: _state(), B: _state(3312)}, session=SESSION)
    gate = TDR.start_gate({"attempt_terms": json.dumps(t)}, B)
    assert gate(3312, 9701, 1e9)["fits"] and not gate(0, 9701, 60.0)["fits"]
    assert TDR.start_gate({}, B) is None


def test_a_pair_resume_names_one_archive_per_arm():
    sha = "a" * 64
    spec = f"{A}=transfer/stage1_depth_recurrence/r/resume_r_{A}.tgz@{sha},{B}=transfer/stage1_depth_recurrence/r/resume_r_{B}.tgz@{sha}"
    assert set(S.parse_resume(spec)) == {A, B} and S.parse_resume(f"transfer/x.tgz@{sha}") == {None: f"transfer/x.tgz@{sha}"}
    from stages.depth_recurrence import launch as L
    ins = S.resume_input(L.VARIANT, spec)
    assert len(ins) == 2 and all(i.dest == S.resume_dest(L.VARIANT) for i in ins)
    pod = S.resume_on_pod(L.VARIANT, spec)
    assert pod[A].endswith(f"resume_r_{A}.tgz") and pod[B].endswith(f"resume_r_{B}.tgz")
    with pytest.raises(Exception):
        S.parse_resume(f"{A}=x@{sha},{A}=y@{sha}")


def test_the_pair_command_carries_the_artifact_s_terms_the_allowance_and_each_arm_s_archive(monkeypatch):
    from stages.depth_recurrence import launch as L
    v = L.VARIANT
    pr = _rule()
    t = AB.pair_attempt_terms(pr, driver_minutes=1768.1, states={A: _state(), B: _state()}, session=SESSION)
    t["unit_deadline_hours"] = {A: 25.5, B: 24.25}
    sha = "b" * 64
    spec = f"{A}=transfer/stage1_depth_recurrence/r/resume_r_{A}.tgz@{sha},{B}=transfer/stage1_depth_recurrence/r/resume_r_{B}.tgz@{sha}"
    monkeypatch.setattr(S, "kind_grant", lambda *a, **k: {"kinds": {KIND: {"attempt_rule": pr, "per_arm": {}}}})
    launch = SimpleNamespace(status=lambda: "/s", relay_inputs=(), output_root="/o")
    monkeypatch.setattr(S.SE, "evidence_dir", lambda launch, rid: "/ev")
    ctx = SimpleNamespace(args=SimpleNamespace(run_id="r1", dry_run=False),
                          auth=SimpleNamespace(stage_conditions={"attempt_terms": json.dumps(t), "resume_from": spec}),
                          evidence={"relay_need": {"peak_bytes": 62_803_716_096}})
    cmd = S.command(v, launch, KIND, None, ctx, None)
    assert "--unit-deadline-hours 25.5,24.25" in cmd and "--relay-capacity-bytes 62803716096" in cmd
    assert f"--barrier-timeout-minutes {pr['pair']['barrier_timeout_minutes']}" in cmd
    assert f"--resume {A}=" in cmd and f",{B}=" in cmd and "pair_driver.py" in cmd
    ctx.evidence = {}
    with pytest.raises(S.SE.AuthorizationError, match="relay allowance"):
        S.command(v, launch, KIND, None, ctx, None)


def test_a_ruled_kind_never_launches_an_artifact_without_its_terms(tmp_path, monkeypatch, capsys):
    from stages.depth_recurrence import launch as L
    art = tmp_path / "authorization.json"
    art.write_text(json.dumps({"stage_conditions": {"kind": KIND}}))
    monkeypatch.setattr(S.SE, "require_open", lambda st: None)
    monkeypatch.setattr(S.SE, "require_kind_open", lambda st, k: None)
    monkeypatch.setattr(S, "kind_grant", lambda *a, **k: {"kinds": {KIND: {"attempt_rule": _rule()}}, "_source": "g"})
    monkeypatch.setattr(S, "grant_scope_problems", lambda *a, **k: [])
    monkeypatch.setattr(S, "arm_binding_problems", lambda *a, **k: [])
    rc = S.main(L.VARIANT, L.Authorization, ["--kind", KIND, "launch", "--run-id", "r1", "--authorization", str(art)])
    assert rc == 11 and "binds no attempt terms" in capsys.readouterr().out


def test_a_pair_artifact_is_checked_against_every_arm_s_plan_at_launch():
    """The pair launch's own check (`arm_binding_problems`, no ``--arm``): the artifact's ``pair:<arm>:*`` keys must be
    the plans this tree would run; a single-arm launch is never funded by a pair artifact. (Its earlier form compared
    the single-arm keys and raised KeyError on a pair artifact: the launch tests stubbed it away.)"""
    from stages.depth_recurrence import launch as L
    sc = {**S.kind_conditions(L.VARIANT, KIND, S.REPO, None), "kind": KIND}
    assert S.arm_binding_problems(L.VARIANT, sc, None) == []
    a = L.V3_FL_ARMS[0]
    bad = S.arm_binding_problems(L.VARIANT, {**sc, f"pair:{a}:plan_sha256": "0" * 64}, None)
    assert len(bad) == 1 and f"pair:{a}:plan_sha256" in bad[0]
    assert S.arm_binding_problems(L.VARIANT, sc, a)                    #: the pair artifact funds no single arm
