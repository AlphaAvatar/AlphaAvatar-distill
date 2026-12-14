"""V3-MSE-R-FL and V3-MSE-U-FL's preparation (`v3_mse_fl`; maintainer brief 2026-12-14): the mappings from the kept
layers (never block 14 or nine calls assumed), the design derived from V3-MSE-R's with only the declared keys changed,
the recurrent init record over a selection init (nothing written), R-FL derived from its checked selection record."""
from __future__ import annotations

import copy
import json

import pytest

from stages.depth_recurrence import v3_mse_fl as FL
from stages.depth_recurrence import v3_mse_training as VT

UFL, RFL = "depth_loop_ufl_mse", "depth_loop_rfl_mse"


def test_u_fl_s_mapping_is_derived_from_its_kept_layers_and_its_longest_blocks_are_named():
    s = FL.schedule(UFL)
    assert s["kept_layers"] == [0, 1, 3, 6, 8, 11, 13, 16, 18, 20, 23, 25, 28, 30, 33, 35]
    assert s["executions_per_block"] == [1, 2, 3, 2, 3, 2, 3, 2, 2, 3, 2, 3, 2, 3, 2, 1]
    assert s["n_logical_layers"] == 36 and s["n_parameter_blocks"] == 16
    assert s["root_layer_of_layer"] == list(range(36))                  #: logical layer p stands at teacher layer p
    assert s["endpoints"] == {"first_block_teacher_layer": 0, "first_block_calls": 1, "last_block_teacher_layer": 35,
                              "last_block_calls": 1, "last_is_teacher_last": True}
    assert s["longest"]["calls"] == 3 and s["longest"]["blocks"] == [2, 4, 6, 9, 11, 13]


def test_the_longest_block_is_derived_never_assumed():
    assert FL.longest([[0, 1], [2], [3, 4, 5, 6]]) == {"calls": 4, "blocks": [2], "teacher_layers": [3],
                                                       "logical_layers": {"2": [3, 4, 5, 6]}}
    r = VT.V3.schedule()                                                  #: V3-MSE-R's own: block 14 nine times
    assert FL.longest(r["spans"])["blocks"] == [14] and FL.longest(r["spans"])["calls"] == 9


def test_r_fl_s_mapping_is_derived_from_its_complete_checked_selection_record():
    """After Phase A (dms_select_fl_20261214_163419): R-FL's kept layers are its adopted selection record's (COMPLETE,
    with a passed check bound to it), never typed; its mapping, endpoints and longest run derive from them."""
    rec = FL.selection_record(RFL)
    assert rec is not None and rec["status"] == "COMPLETE" and rec["checks"]["ok"] is True
    s = FL.schedule(RFL)
    assert s["kept_layers"] == [int(k) for k in rec["checkpoint"]["kept"]]
    assert s["kept_layers"][0] == 0 and s["kept_layers"][-1] == 35 and len(s["kept_layers"]) == 16
    assert s["endpoints"]["last_block_teacher_layer"] == 35 and s["endpoints"]["last_block_calls"] == 1
    assert sum(s["executions_per_block"]) == 36 and s["longest"] == FL.longest(s["spans"])
    assert FL.config_problems(RFL) == [] and FL.init_record_problems(FL.init_record(RFL), RFL) == []
    assert not FL.design_doc()["schedules"]["RFL"].get("status", "").startswith("PENDING")


def test_the_committed_design_config_and_diff_are_the_derivations():
    assert FL.design_problems() == [] and FL.config_problems(UFL) == [] and FL.config_problems(RFL) == []
    assert json.loads(FL.DIFF.read_text()) == json.loads(FL.dumps(FL.design_diff()))


def test_the_design_changes_only_the_declared_keys_and_keeps_v3_mse_r_s_science():
    diff = FL.design_diff()
    assert diff["outside_allowed"] == [] and diff["arm_outside_allowed"] == {RFL: [], UFL: []}
    d, src = FL.design_doc(), json.loads(VT.DESIGN.read_text())
    for arm in FL.ORDER:
        a, b = d["arms"][arm], src["arms"][VT.ARM]
        assert a["hidden_state"]["config"] == b["hidden_state"]["config"]   #: the frozen term, unchanged
        for k in ("seeds", "num_parameters", "checkpoint_bytes", "execution", "variant"):
            assert a[k] == b[k], k
    for k in ("recipe", "data", "seeds", "changed_fields", "memory", "single_seed", "durability"):
        assert d["training"][k] == src["training"][k], k
    assert d["diagnostics"]["gradient_monitor"]["config"]["steps"] == [0, *VT.MONITOR_STEPS]
    assert d["diagnostics"]["gradient_monitor"]["config"]["batches"] == src["diagnostics"]["gradient_monitor"]["config"]["batches"]


def test_the_recurrent_init_record_over_a_selection_init_writes_nothing(monkeypatch, tmp_path):
    """A COMPLETE U-FL-16 selection record (synthetic, never written into the tree) -> V3-MSE-R's record shape."""
    from stages.depth_merge import common as DC  # noqa: F401
    r_rec = json.loads((FL.REPO / VT.V3.baseline()["init_record"]["path"]).read_text())
    sel = copy.deepcopy(r_rec)
    sel.update(arm="depth_uniform_fl")
    sel["checkpoint"] = {**sel["checkpoint"], "kept": FL.schedule(UFL)["kept_layers"],
                         "files_sha256": {"model.safetensors": "a" * 64,
                                          "config.json": r_rec["checkpoint"]["files_sha256"]["config.json"]},
                         "artifact_digest": "b" * 64}
    sel["relay"] = {"init": {**r_rec["relay"]["init"], "bytes": {"init/model.safetensors": 4007722928}}}
    p = tmp_path / "init_record.json"
    p.write_text(json.dumps(sel))
    monkeypatch.setattr(FL, "selection_record", lambda arm, root=FL.REPO: sel if arm == UFL else None)
    monkeypatch.setattr(FL, "selection_record_path", lambda arm: p)
    monkeypatch.setattr(FL, "rel", lambda q: str(q) if str(q).startswith(str(tmp_path)) else VT.V3.rel(q))
    before = sorted(x.name for x in (FL.REPO / "logs/stages/stage-1/depth_recurrence/inits").iterdir())
    rec = FL.init_record(UFL)
    assert rec["path"] == "UFL" and rec["arms"] == [UFL] and rec["checkpoint"]["files_sha256"]["model.safetensors"] == "a" * 64
    assert rec["execution"]["layer_to_block"] == FL.schedule(UFL)["layer_to_block"]
    assert rec["checkpoint"]["num_parameters"] == 2003851776
    assert FL.init_record_problems(rec, UFL) == []
    assert FL.init_record_problems({**rec, "path": "REAL"}, UFL)
    assert sorted(x.name for x in (FL.REPO / "logs/stages/stage-1/depth_recurrence/inits").iterdir()) == before


def test_the_plan_differences_from_v3_mse_r_s_plan_are_the_declared_ones():
    src = json.loads(FL.V3_PLAN.read_text())
    plan = copy.deepcopy(src)
    plan["arm"] = UFL
    u = plan["units"][0]
    u["unit"], u["arm"] = f"{UFL}-s20260726", UFL
    u["config"]["run_name"] = f"dmr1_{UFL}-s20260726"
    u["config"]["gradient_monitor"]["steps"] = [0, *VT.MONITOR_STEPS]
    assert FL.plan_diff(UFL, plan)["outside_allowed"] == []
    u["config"]["schedule"]["total_steps"] = 9000
    assert FL.plan_diff(UFL, plan)["outside_allowed"] == ["units.0.config.schedule.total_steps"]


def test_a_selection_record_without_a_passed_bound_check_is_not_trainable(tmp_path):
    """A COMPLETE selection record that carries no passed check bound to its artifact is refused (maintainer review
    2026-12-15, P1-A3): R's own record, renamed to U-FL-16's, in an isolated root."""
    r_rec = json.loads((FL.REPO / VT.V3.baseline()["init_record"]["path"]).read_text())
    rec = {**copy.deepcopy(r_rec), "arm": "depth_uniform_fl"}
    p = tmp_path / FL.rel(FL.selection_record_path(UFL))
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(rec))
    with pytest.raises(FL.FLError, match="no passed check"):
        FL.selection_record(UFL, tmp_path)
