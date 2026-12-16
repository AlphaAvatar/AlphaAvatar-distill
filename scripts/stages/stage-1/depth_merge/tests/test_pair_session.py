"""The pair session (maintainer brief 2026-12-14: V3-MSE-R-FL and V3-MSE-U-FL trained together on one pod, one GPU
each, released at once): the pod-side rehearsal of `pair_driver` with the real barrier and relay lock; the dev-box
session's pair branch (which arms, the artifact's bindings, the relay need under the lock); the training driver's
pair authorization."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from stages.depth_merge import pair_rehearsal as PR
from stages.depth_merge import session as S


@pytest.fixture(scope="module")
def rehearsal():
    return PR.rehearse()["scenarios"]


A, B = PR.ARMS


def test_both_released_together_on_their_own_gpus_inside_the_relay_allowance(rehearsal):
    r = rehearsal["both_released_both_finish"]
    assert r["terminal"] == "ALL_DONE" and r["barrier"]["released"] is True and r["barrier"]["trainers"] == [A, B]
    assert {a: x["gpu"] for a, x in r["arms"].items()} == {A: "0", B: "1"}
    assert all(x["released"] and x["trained"] for x in r["arms"].values())
    for x in r["arms"].values():                    #: every READY check passed, the window checked after the wait
        assert {"authorization", "authorized_plan", "engine_validation", "attempt", "gpu", "relay_ledger",
                "init_staged", "attention_and_admission", "training_window_after_wait",
                "attempt_budget_after_wait"} <= set(x["ready_checks"])
        t = x["start_timing"]
        assert t["ready_utc"] <= t["release_utc"] <= t["trainer_start_utc"]
    assert r["relay"]["never_above_capacity"] and r["relay"]["refused"] == 0


@pytest.mark.parametrize("name,why", [("one_fails_before_ready", "ended before the release"),
                                      ("one_ready_late", "not READY within")])
def test_no_arm_trains_when_the_other_is_not_ready(rehearsal, name, why):
    r = rehearsal[name]
    assert r["barrier"]["released"] is False and why in r["barrier"]["why"] and r["terminal"] == "RUN_FAILED"
    assert not any(x["trained"] for x in r["arms"].values()) and r["relay"]["measured_peak_bytes"] == 0


def test_after_the_release_a_failing_arm_never_stops_the_other_and_resumes_alone(rehearsal):
    r = rehearsal["one_fails_after_release_then_resumes_alone"]
    assert r["arms"][A]["terminal"] == "ALL_DONE" and r["arms"][B]["terminal"] == "RUN_FAILED"
    res = r["resume"]
    assert res["archive"].startswith("transfer/") and B in res["archive"]
    assert res["archive_rooted_at_the_arm"] == [f"{B}-s{PR.SEED}/savepoints.json", "resume_manifest.json"]
    assert res["resume_state"]["from_step"] == 20 and res["resume_state"]["pair_release"]["released"] is True
    assert res["admission"]["alone_after_release"] == [] and res["admission"]["alone_first_attempt"]
    assert res["alone_terminal"] == "ALL_DONE" and res["restored_savepoint"] == "step_000020"
    c = res["closeout"]
    assert c["finished_arm_on_its_pair_root"] == c["finished_arm_again"] == "COMPLETE"
    assert c["finished_arm_record_unchanged_by_a_repeat"] and c["resumed_arm_on_its_own_run"] == "COMPLETE"
    assert c["pair_evidence_under_the_rebuilt_session_root (the review's counterexample)"] == "INCOMPLETE"
    bud = res["budget_after_a_spent_first_attempt"]
    assert bud["binding"] == "envelope_remaining" and bud["cap_usd"] <= bud["ceiling_usd"] - 50.0


def test_a_failed_handoff_beside_the_other_arm_s_rotation_defers_never_exceeds(rehearsal):
    r = rehearsal["handoff_fails_while_the_other_rotates"]
    assert r["terminal"] == "ALL_DONE" and r["relay"]["refused"] > 0
    assert r["relay"]["held_at_start_bytes"] == 0
    assert r["relay"]["measured_added_peak_bytes"] <= r["relay"]["capacity_bytes"] == 3 * PR.SP
    assert sum(x["deferred_uploads"] for x in r["arms"].values()) > 0


def test_an_arm_that_finishes_early_ends_on_its_own(rehearsal):
    r = rehearsal["one_finishes_early"]
    assert r["terminal"] == "ALL_DONE" and all(x["terminal"] == "ALL_DONE" for x in r["arms"].values())


def _need(sp, fin, saves):
    """A unit's rotation trace as `rotation_need` writes it (``saves`` save points, then the final)."""
    from stages.single_operator_budget import launch as SL
    plan = {"unit_order": ["u"], "units": [{"unit": "u", "config": {"checkpoint": {"save_every": 10},
                                                                    "schedule": {"total_steps": 10 * (saves + 1)}}}]}
    rot = SL.rotation_need(plan, {}, {"save_point": sp, "final_fp32": fin})
    return {"trace": rot["trace"], "end_bytes": rot["end_bytes"], "archive_bytes": 0, "need_bytes": rot["peak_bytes"] + 1,
            "margin_bytes": 1}


def test_the_pair_relay_need_is_three_save_points_under_the_lock_four_without():
    sp, fin = 20_934_572_032, 8_015_407_104          #: V3-MSE-R's measured save point and final
    n = {"a": _need(sp, fin, 8), "b": _need(sp, fin, 8)}
    got = S.pair_relay_need(n, 1 << 30)
    assert got["peak_bytes"] == 3 * sp                #: two settled save points + one transient at a time
    assert got["need_bytes"] == 3 * sp + (1 << 30)
    assert got["unlocked_need_bytes"] == 2 * (2 * sp + 1)    #: each arm's own two-save-point peak, both at once


def test_the_pair_kind_runs_every_arm_without_an_arm_and_one_arm_with_one():
    from stages.depth_recurrence import launch as L
    v = L.VARIANT
    assert S.pair_arms(v, "v3_mse_fl_train", None) == ("depth_loop_rfl_mse", "depth_loop_ufl_mse")
    assert v.arm_of("v3_mse_fl_train", None) is None
    assert S.pair_arms(v, "v3_mse_fl_train", "depth_loop_ufl_mse") == ()
    assert v.arm_of("v3_mse_fl_train", "depth_loop_ufl_mse") == "depth_loop_ufl_mse"
    assert S.pair_arms(v, "v3_mse_train", None) == () and v.arm_of("v3_mse_train", None) == "depth_loop_real_mse"


def test_one_artifact_binds_every_arm_s_plan_and_init_record(monkeypatch):
    from stages.depth_recurrence import launch as L
    real = S.kind_conditions

    def one(v, kind, root=S.REPO, arm=None):
        if arm is None:
            return real(v, kind, root, arm)
        return {"identity:x": "i", "arm": arm, "plan": f"p/{arm}", "plan_sha256": f"ps-{arm}",
                "init_record_sha256": f"is-{arm}"}
    monkeypatch.setattr(S, "kind_conditions", one)
    got = real(L.VARIANT, "v3_mse_fl_train")
    assert got["pair_arms"] == "depth_loop_rfl_mse,depth_loop_ufl_mse"
    for arm in ("depth_loop_rfl_mse", "depth_loop_ufl_mse"):
        assert got[f"pair:{arm}:plan_sha256"] == f"ps-{arm}" and got[f"pair:{arm}:init_record_sha256"] == f"is-{arm}"
    assert "arm" not in got and "plan_sha256" not in got


def test_the_driver_trains_only_an_arm_the_pair_artifact_funds(tmp_path, monkeypatch):
    from stages.single_operator_budget import train_driver as SD
    from stages.teacher_parent_initialization import relay as R
    init = tmp_path / "init.json"
    init.write_text("{}")
    plan_p = tmp_path / "plan.json"
    plan = {"arm": "x", "init_record": {"path": str(init)}}
    plan_p.write_text(json.dumps(plan))
    monkeypatch.setattr(SD, "REPO", Path("/"))
    sc = {"kind": "k", "pair_arms": "x,y", "pair:x:plan_sha256": R.sha256_file(plan_p),
          "pair:x:init_record_sha256": R.sha256_file(init), "pair:y:plan_sha256": "other"}
    assert SD.authorized_plan_problems(sc, plan, plan_p, "k") == []
    assert SD.authorized_plan_problems({**sc, "pair:x:plan_sha256": "bad"}, plan, plan_p, "k")
    assert SD.authorized_plan_problems({**sc, "pair_arms": "y,z"}, plan, plan_p, "k")
    assert SD.authorized_plan_problems(sc, plan, plan_p, "other_kind")


def test_the_pair_launch_asks_one_gpu_per_arm_and_one_disk_per_arm():
    from types import SimpleNamespace
    from stages.depth_recurrence import launch as L
    gate = next(g for g in S.gates(L.VARIANT, None) if g.__name__ == "the_pair_has_one_gpu_per_arm")
    def ctx(n, sc):
        return SimpleNamespace(args=SimpleNamespace(gpu_count=n), auth=SimpleNamespace(stage_conditions=sc))
    pair = {"kind": "v3_mse_fl_train", "pair_arms": "depth_loop_rfl_mse,depth_loop_ufl_mse"}
    assert gate(ctx(2, pair))[0] and not gate(ctx(1, pair))[0]
    one = {"kind": "v3_mse_fl_train", "arm": "depth_loop_ufl_mse"}
    assert gate(ctx(1, one))[0] and not gate(ctx(2, one))[0]


def test_both_arms_failing_at_different_points_resume_together_each_from_its_own_state(rehearsal):
    r = rehearsal["both_fail_then_resume_as_a_pair"]
    assert r["terminal"] == "RUN_FAILED" and all(x["released"] for x in r["arms"].values())
    res = r["resume"]
    assert res["spec_arms"] == [A, B] and res["from_step"] == {A: 10, B: 20}
    assert res["unpack_dirs"] == [f".resume.{A}", f".resume.{B}"]          #: each arm's own scratch
    again = res["resumed"]
    assert again["terminal"] == "ALL_DONE" and again["barrier"]["released"]
    assert {a: x["restored_savepoint"] for a, x in again["arms"].items()} == {A: "step_000010", B: "step_000020"}
    assert all(x["ledger_baseline_bytes"] == PR.SP for x in again["arms"].values())
    #: the earlier run's two save points (and the archives) were already held: the allowance bounds what is added
    assert again["relay"]["held_at_start_bytes"] >= 2 * PR.SP and again["relay"]["never_above_capacity"]


def test_a_pair_session_s_secured_products_pass_the_teardown_gate(tmp_path, monkeypatch):
    """v3_mse_fl_train_20261215_153450 (2026-12-16): ALL_DONE, nothing pending, every file hash-equal to the pod's
    final listing -- and the gate held the pod, because it required ``out/report.json`` and a pair session writes
    ``pair.json`` and one ``report.json`` per arm. On the runner's real gate: the pair's layout passes; an arm's report
    missing refuses; a single session's layout still passes."""
    import json
    from shared import study_engineering as SE
    from stages.depth_merge.tests.gate_harness import LocalPod, pod_path, teardown_gate
    from stages.depth_recurrence import launch as L
    launch, run_id = L.launch_spec(L.V3_FL_TRAIN_KIND), "v3_mse_fl_train_test"

    def pod_with(root, *, pair: bool, drop: str | None = None):
        pod = LocalPod(root)
        out = pod_path(pod, SE.evidence_dir(launch, run_id))
        status = pod_path(pod, launch.status())
        status.parent.mkdir(parents=True, exist_ok=True)
        status.write_text("2026-12-16T17:57:38Z MARKER:ALL_DONE\n")
        if pair:
            (out).mkdir(parents=True, exist_ok=True)
            (out / "pair.json").write_text(json.dumps({"terminal": "ALL_DONE",
                                                       "arms": {a: {"terminal": "ALL_DONE"} for a in L.V3_FL_ARMS}}))
            for a in L.V3_FL_ARMS:
                if a != drop:
                    (out / a).mkdir(parents=True, exist_ok=True)
                    (out / a / "report.json").write_text(json.dumps({"arm": a}))
        else:
            out.mkdir(parents=True, exist_ok=True)
            (out / "report.json").write_text("{}")
        return pod
    ok, why, _ = teardown_gate(monkeypatch, launch, run_id, pod_with(tmp_path / "p1", pair=True), tmp_path / "s1")
    assert ok, why
    ok, why, _ = teardown_gate(monkeypatch, launch, run_id, pod_with(tmp_path / "p2", pair=True,
                                                                     drop=L.V3_FL_ARMS[1]), tmp_path / "s2")
    assert not ok and "not all finished work is secured" in why
    ok, why, _ = teardown_gate(monkeypatch, launch, run_id, pod_with(tmp_path / "p3", pair=False), tmp_path / "s3")
    assert ok, why
