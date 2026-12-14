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
    return PR.run()["scenarios"]


def test_both_ready_are_released_together_pinned_to_their_own_gpus_and_never_rotate_at_once(rehearsal):
    r = rehearsal["both_ready"]
    assert r["terminal"] == "ALL_DONE" and r["barrier"]["released"] is True
    assert {a: c["cuda_visible_devices"] for a, c in r["children"].items()} == {"arm_a": "0", "arm_b": "1"}
    assert all(c["trained"] for c in r["children"].values()) and r["rotations_overlap"] is False
    assert r["session_terminal_lines"] == 1 and r["terminal_is_last_line"]


@pytest.mark.parametrize("name", ["one_fails_before_ready", "late_arrival_times_out"])
def test_no_arm_trains_alone_when_the_other_is_not_ready(rehearsal, name):
    r = rehearsal[name]
    assert r["barrier"]["released"] is False and r["terminal"] == "RUN_FAILED"
    assert not any(c and c["trained"] for c in r["children"].values())


def test_after_the_release_a_failing_arm_never_stops_the_other(rehearsal):
    r = rehearsal["one_fails_after_release"]
    assert r["arms"]["arm_a"]["terminal"] == "ALL_DONE" and r["arms"]["arm_b"]["terminal"] == "RUN_FAILED"
    assert r["terminal"] == "RUN_FAILED" and r["children"]["arm_a"]["rotations"] == 3


def test_an_arm_that_finishes_early_ends_on_its_own(rehearsal):
    r = rehearsal["one_finishes_early"]
    assert r["terminal"] == "ALL_DONE" and r["children"]["arm_b"]["rotations"] == 1
    assert r["arms"]["arm_b"]["ended_utc"] <= r["arms"]["arm_a"]["ended_utc"]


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
