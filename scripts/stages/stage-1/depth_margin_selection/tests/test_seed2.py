"""The real-margin arm's second training seed (maintainer 2026-12-07), at $0:

* its own registered design and plan: seed 20260801 only, the same untrained init, D's seed-20260801 unit with only
  the declared fields replaced; the first seed's design, plan and records unchanged;
* the session mechanism takes the plan, the design, the finals record and the kind from the session's own kind and
  authorization -- never from the arm alone;
* D's seed-20260801 unit is verified as the control before it is read, and an impostor is refused;
* the two-seed comparison keeps each item's two seeds paired: duplicating a seed never narrows an interval.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    sys.path.insert(0, str(REPO / _p))

from stages.depth_margin_selection import seed2_analysis as A  # noqa: E402
from stages.depth_margin_selection import training_design as TD  # noqa: E402
from stages.depth_merge import common as DC  # noqa: E402
from stages.depth_merge import plan as PL  # noqa: E402

SEED2_DESIGN = "configs/stages/stage-1/depth_margin_selection/training_design_s20260801.json"
PLAN1 = REPO / "logs/stages/stage-1/depth_margin_selection/plans/training_plan_depth_margin_real.json"
PLAN2 = REPO / "logs/stages/stage-1/depth_margin_selection/plans/training_plan_depth_margin_real_s20260801.json"
INIT = REPO / "logs/stages/stage-1/depth_margin_selection/inits/depth_margin_real/init_record.json"
D_STORE = Path("~/aad-artifacts/stage1_single_operator_budget/sob1_train_depth_only_20261122_223829/store/out").expanduser()
needs_store = pytest.mark.skipif(not D_STORE.is_dir(), reason="D's secured evidence is local to the dev box")


def test_the_second_seed_s_design_is_generated_and_replaces_only_its_declared_keys():
    assert TD.SEED2_OUT.read_text() == TD.render_seed2()
    assert TD.OUT.read_text() == TD.render()                  #: the first seed's design is untouched
    a, b = json.loads(TD.OUT.read_text()), json.loads(TD.SEED2_OUT.read_text())
    assert b["derived_from"]["sha256"] == TD.sha256_file(TD.OUT)
    changed_top = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert changed_top <= {"schema", "status", "derived_from", "arms", "training", "storage", "first_seed", "control",
                           "analysis", "authorizes"}
    changed_tr = {k for k in set(a["training"]) | set(b["training"]) if a["training"].get(k) != b["training"].get(k)}
    assert changed_tr == {"seeds", "unit_order", "plan", "plans", "seed_decision"}
    changed_st = {k for k in set(a["storage"]) | set(b["storage"]) if a["storage"].get(k) != b["storage"].get(k)}
    assert changed_st == {"phase_2_finals", "finals_record"}
    assert b["training"]["seeds"] == [20260801] and list(b["arms"]) == ["depth_margin_real"]
    assert {k: v for k, v in b["arms"]["depth_margin_real"].items() if k != "seeds"} == \
        {k: v for k, v in a["arms"]["depth_margin_real"].items() if k != "seeds"}
    assert b["storage"]["phase_2_finals"]["placement"] == {"depth_margin_real": "relay"}


def test_the_second_seed_s_plan_is_d_s_seed_20260801_unit_from_the_same_untrained_init():
    p1, p2 = json.loads(PLAN1.read_text()), json.loads(PLAN2.read_text())
    assert PL.render(PL.derive("depth_margin_real", INIT, design=SEED2_DESIGN)) == PLAN2.read_text()
    assert PL.render(PL.derive("depth_margin_real", REPO / p1["init_record"]["path"])) == PLAN1.read_text()
    assert p2["init_record"] == p1["init_record"]              #: the same untrained init, never a trained final
    assert p2["init_record"]["model_safetensors_sha256"].startswith("a16c81adb7f88059")
    assert p2["init_record"]["artifact_digest"].startswith("f7bff85acd6ddbd7")
    assert p2["unit_order"] == ["depth_margin_real-s20260801"] and [u["seed"] for u in p2["units"]] == [20260801]
    chk = p2["derivation_checks"]["depth_margin_real-s20260801"]
    assert chk["sob1_unit"] == "depth_only-s20260801" and chk["outside_declared"] == []
    assert p2["training_design"] == {"path": SEED2_DESIGN, "sha256": TD.sha256_file(REPO / SEED2_DESIGN)}
    u1, u2 = p1["units"][0], p2["units"][0]
    assert u2["initialization"] == u1["initialization"]
    c1, c2 = copy.deepcopy(u1["config"]), copy.deepcopy(u2["config"])
    for c in (c1, c2):
        for k in ("seed", "run_name", "out_dir"):
            c.pop(k)
    assert c1 == c2                                            #: the recipe is the first seed's but for its seed


def test_an_extra_design_binds_only_the_arms_it_registers(tmp_path):
    assert DC.design_path("depth_margin_real", SEED2_DESIGN) == REPO / SEED2_DESIGN
    with pytest.raises(DC.DMR1Error):
        DC.design_path("depth_margin_grad", SEED2_DESIGN)
    fake = tmp_path / "training_design_s20260801.json"
    fake.write_text((REPO / SEED2_DESIGN).read_text())
    with pytest.raises(DC.DMR1Error):
        DC.design_path("depth_margin_real", fake)
    plan = json.loads(PLAN2.read_text())
    assert DC.plan_design(plan) == REPO / SEED2_DESIGN and DC.plan_design(json.loads(PLAN1.read_text())) is None
    plan["training_design"]["sha256"] = "0" * 64
    with pytest.raises(DC.DMR1Error, match="not the bytes"):
        DC.plan_design(plan)


def test_the_session_takes_plan_design_and_finals_record_from_its_kind():
    from stages.depth_margin_selection import launch as L
    from stages.depth_merge import session as S
    from stages.single_operator_budget import common as SC
    from stages.single_operator_budget import completion as CP
    assert S.kind_plan(L.VARIANT, L.TRAIN, "depth_margin_real") == str(PLAN1.relative_to(REPO))
    assert S.kind_plan(L.VARIANT, L.TRAIN_S2, "depth_margin_real") == str(PLAN2.relative_to(REPO))
    assert S.finals_record(L.VARIANT, L.TRAIN, "depth_margin_real").name == "finals_depth_margin_real.json"
    assert S.finals_record(L.VARIANT, L.TRAIN_S2, "depth_margin_real").name == \
        "finals_depth_margin_real_s20260801.json"
    k1 = L.kind_conditions(L.TRAIN, arm="depth_margin_real")
    k2 = L.kind_conditions(L.TRAIN_S2)
    assert k1["plan"] != k2["plan"] and k1["init_record_sha256"] == k2["init_record_sha256"]
    assert f"identity:{SEED2_DESIGN}" in k2 and f"identity:{SEED2_DESIGN}" not in k1
    with pytest.raises(Exception):
        L.VARIANT.arm_of(L.TRAIN_S2, "depth_margin_grad")
    before = DC.bind_plan(json.loads(PLAN2.read_text()))
    try:                                                       #: what the completion and retain checks then read
        assert CP.train_targets("depth_margin_real") == ["depth_margin_real_s20260801"]
        assert SC.final_placement("depth_margin_real") == "relay"
    finally:
        SC.restore(before)
    before = DC.bind_plan(json.loads(PLAN1.read_text()))
    try:
        assert CP.train_targets("depth_margin_real") == ["depth_margin_real_s20260726"]
        assert SC.final_placement("depth_margin_real") == "dev_box"
    finally:
        SC.restore(before)


def test_the_driver_takes_the_kind_from_the_authorization_never_a_default():
    from stages.depth_merge import train_driver as TDR
    _, k = TDR.launcher_of("depth_margin_real", "dms_train_real_s20260801")
    assert k == "dms_train_real_s20260801"
    assert TDR.launcher_of("depth_margin_real")[1] == "dms_train"        #: the old default, still for one-kind arms
    with pytest.raises(TDR.DriverError):
        TDR.launcher_of("depth_margin_grad", "dms_train_real_s20260801")
    with pytest.raises(TDR.DriverError):
        TDR.launcher_of("depth_margin_real", "dms_generate")


@needs_store
def test_d_s_seed_20260801_unit_is_verified_and_an_impostor_refused(monkeypatch):
    doc = A.control_check()
    assert doc["status"] == "VERIFIED" and doc["problems"] == []
    assert all(len(v) == 10 for v in doc["generations_sha256"].values())
    #: another unit's directory under the control's name: no seed-20260801 unit there
    r1 = Path("~/aad-artifacts/stage1_depth_margin_selection/dms_train_20261204_214016/store/out").expanduser()
    if r1.is_dir():
        assert A.control_check(r1)["problems"]
    real = A.design()

    def edited(edit):
        d = copy.deepcopy(real)
        edit(d)
        monkeypatch.setattr(A, "design", lambda: d)
        try:
            return A.recipe_problems() + A.completion_problems()
        finally:
            monkeypatch.setattr(A, "design", lambda: real)
    assert any("pins" in p for p in edited(lambda d: d["control"]["training_plan"].__setitem__("sha256", "0" * 64)))
    assert any("registered completion" in p
               for p in edited(lambda d: d["control"]["completion"].__setitem__("sha256", "0" * 64)))
    assert any("registered final" in p for p in edited(lambda d: d["control"].__setitem__("final_sha256", "1" * 64)))
    with pytest.raises(Exception):                              #: a control final other than DMR1's registration
        bad = copy.deepcopy(real)
        bad["control"]["final_sha256"] = "1" * 64
        monkeypatch.setattr(A, "design", lambda: bad)
        A.registered_units(with_r2=False)


def _y(rng, items, p):
    return {i: int(rng.random() < p) for i in items}


def test_two_seeds_keep_each_item_paired_and_never_count_it_twice():
    """Duplicating a seed (R2 = R1, D2 = D1) gives the one-seed estimate AND the one-seed interval: the pooled
    bootstrap resamples whole groups with both seeds inside, so a second copy of the same answers adds nothing. Items
    treated as independent across seeds would halve the variance and narrow the interval by about 1/sqrt(2)."""
    rng = np.random.default_rng(0)
    groups = {f"g{k:03d}": [f"i{k:03d}"] + ([f"j{k:03d}"] if k % 7 == 0 else []) for k in range(200)}
    items = [i for v in groups.values() for i in v]
    r1, d1 = _y(rng, items, 0.3), _y(rng, items, 0.2)
    one = A.compare({"R1": {"H-T": r1}, "D1": {"H-T": d1}, "R2": {"H-T": r1}, "D2": {"H-T": d1}}, groups)["H-T"]
    assert one["R-D two seeds"]["estimate_pp"] == one["R-D seed 20260726"]["estimate_pp"]
    assert one["R-D two seeds"]["ci95_pp"] == one["R-D seed 20260726"]["ci95_pp"]
    assert one["R-D two seeds"]["n_paired_records"] == 2 * len(items)
    assert one["R seed 20260801 - R seed 20260726"]["estimate_pp"] == 0.0
    #: two different seeds: the pooled estimate is the mean of the two seeds' estimates (equal item counts)
    r2, d2 = _y(rng, items, 0.35), _y(rng, items, 0.2)
    two = A.compare({"R1": {"H-T": r1}, "D1": {"H-T": d1}, "R2": {"H-T": r2}, "D2": {"H-T": d2}}, groups)["H-T"]
    per = [two["R-D seed 20260726"]["estimate_pp"], two["R-D seed 20260801"]["estimate_pp"]]
    assert abs(two["R-D two seeds"]["estimate_pp"] - sum(per) / 2) < 0.011
    assert two["R-D two seeds"]["accuracy_pct"]["R"] == round((two["accuracy_pct"]["R1"] + two["accuracy_pct"]["R2"]) / 2, 2)
    #: a unit missing an item: nothing pooled, nothing invented
    r2.pop(items[0])
    miss = A.compare({"R1": {"H-T": r1}, "D1": {"H-T": d1}, "R2": {"H-T": r2}, "D2": {"H-T": d2}}, groups)["H-T"]
    assert miss["R-D two seeds"]["status"] == "not_computed" and miss["R-D seed 20260801"]["status"] == "not_computed"
    assert miss["R-D seed 20260726"]["estimate_pp"] == two["R-D seed 20260726"]["estimate_pp"]


def _run_driver_to_the_contract(tmp_path, monkeypatch, kind: str, plan: Path) -> dict:
    """The on-pod driver's entry up to its contract (`train_driver.main`), with the authorization the session would
    carry for ``kind``; the teacher lookup that follows is stopped, nothing is fetched or trained."""
    from types import SimpleNamespace
    from shared import study_engineering as SE
    from shared.pod import teacher_cache
    from stages.depth_margin_selection import launch as L
    from stages.depth_merge import train_driver as TDR
    from stages.single_operator_budget import common as SC
    sc = {"kind": kind, "arm": "depth_margin_real", "plan_sha256": TD.sha256_file(plan),
          "init_record_sha256": TD.sha256_file(INIT)}
    monkeypatch.setattr(L.Authorization, "load", classmethod(lambda cls, p: SimpleNamespace(stage_conditions=sc)))
    monkeypatch.setattr(SE, "require_on_pod", lambda *a, **k: {"authorization_id": f"test-{kind}"})

    def stop(*a, **k):
        raise RuntimeError("stopped before the teacher (test)")
    monkeypatch.setattr(teacher_cache, "local_snapshot", stop)
    #: the artifact's file names its kind: the driver reads it to pick the study that loads it (`read_authorization`)
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "a.json").write_text(json.dumps({"stage_conditions": sc}))
    before = {k: getattr(SC, k) for k in ("DESIGN", "SELECTION", "STRUCTURES", "LOGS")}
    try:
        TDR.main(["--authorization", str(tmp_path / "a.json"), "--out", str(tmp_path / "out"), "--status",
                  str(tmp_path / "status"), "--plan", str(plan), "--unit-deadline-hours", "19.5"])
    finally:
        SC.restore(before)
    return json.loads((tmp_path / "out" / "report.json").read_text())


def test_the_driver_runs_the_second_seed_s_plan_only_under_its_own_kind(tmp_path, monkeypatch):
    rec = _run_driver_to_the_contract(tmp_path / "ok", monkeypatch, "dms_train_real_s20260801", PLAN2)
    assert rec["authorization"] == "test-dms_train_real_s20260801"
    assert rec["authorized_plan"]["problems"] == [] and "stopped before the teacher" in rec["error"]["error"]
    #: the first kind's authorization over the second seed's plan, and the second kind's over the first plan: refused
    rec = _run_driver_to_the_contract(tmp_path / "k1", monkeypatch, "dms_train", PLAN2)
    assert "trains under" in rec["error"]["error"] and "authorized_plan" not in rec
    rec = _run_driver_to_the_contract(tmp_path / "k2", monkeypatch, "dms_train_real_s20260801", PLAN1)
    assert "trains under" in rec["error"]["error"]
