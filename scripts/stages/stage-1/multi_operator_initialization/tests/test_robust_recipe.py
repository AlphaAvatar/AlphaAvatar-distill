"""The robust MOS recovery recipe (maintainer brief 2026-12-29, third) at $0: the frozen 7.2 and what it binds, its
scope (the robust objective only), the recipe's design and plan against round 1's, the kind and its readiness, the
resume boundary against the stopped lambda = 0.019 training, and the single-L40S quote."""
from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1", "scripts/stages/stage-0/calibration_volume"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402
from stages.multi_operator_initialization import robust_recipe as RR  # noqa: E402

HYBRID = C.hybrid_arm()


def _design() -> dict:
    return C.read_json(C.REPO / C.rel(C.ROBUST_RECIPE))


# ---- 1. the frozen coefficient -------------------------------------------------------------------------------------

def test_the_coefficient_is_frozen_once_at_the_measured_value_and_stands():
    rec = C.read_json(C.REPO / C.rel(C.ROBUST_COEFFICIENT))
    lam = C.read_json(C.REPO / "logs/stages/stage-1/multi_operator_initialization/results/moi_robust_lambda.json")
    assert rec["status"] == "FROZEN" and rec["weight"] == 7.2 == lam["coefficient"]["value"]
    assert lam["coefficient"]["status"] == "COMPUTED" and lam["coefficient"]["frozen"] is False   #: left as measured
    assert rec["objective"]["excluded_terms"] == RR.measured_objective()["excluded_terms"]
    assert "full MOS" in rec["applies_to"]["never"]
    assert RR.coefficient_problems(design=_design()) == []
    with pytest.raises(SystemExit, match="never replaced"):
        RR.freeze("again")


def test_the_historical_full_mos_coefficient_is_untouched():
    """Round 1's 0.019 (the FULL MOS's) stays the committed record it was; the measurement stays COMPUTED."""
    for rel in ("configs/stages/stage-1/multi_operator_initialization/coefficient.json",
                "logs/stages/stage-1/multi_operator_initialization/results/moi_robust_lambda.json"):
        head = subprocess.run(["git", "show", f"6fc721d5:{rel}"], cwd=REPO, capture_output=True).stdout
        assert head and head == (REPO / rel).read_bytes(), rel


def _design_with(fn) -> dict:
    d = copy.deepcopy(_design())
    fn(d["arms"][HYBRID]["module_output"]["config"], d)
    return d


@pytest.mark.parametrize("what,change,match", [
    ("7.2 on the full MOS", lambda cfg, d: cfg.pop("excluded_terms"), "measured robust objective"),
    ("another exclusion", lambda cfg, d: cfg.update(excluded_terms={"ffn": [3, 4, 7]}), "measured robust objective"),
    ("another layer map", lambda cfg, d: cfg.update(layers="same_index"), "measured robust objective"),
    ("another record", lambda cfg, d: d["training"]["coefficient"].update(record_sha256="x"), "by sha256"),
])
def test_the_coefficient_refuses_a_design_it_was_not_measured_for(what, change, match):
    bad = RR.coefficient_problems(design=_design_with(change))
    assert any(match in b for b in bad), (what, bad)


def test_the_coefficient_refuses_a_changed_measurement(tmp_path, monkeypatch):
    """A binding file whose bytes changed (here the measurement) refuses; so does an implementation that differs from
    the measured one with no EQUAL tree-compatibility record."""
    rel = "logs/stages/stage-1/multi_operator_initialization/results/moi_robust_lambda.json"
    real = C.sha256_file

    def fake(p):
        return "0" * 64 if str(p).endswith(rel) else real(p)
    monkeypatch.setattr(C, "sha256_file", fake)
    assert any("not the bytes the coefficient binds" in b for b in RR.coefficient_problems(design=_design()))
    monkeypatch.setattr(C, "sha256_file", real)
    rec = C.read_json(C.REPO / C.rel(C.ROBUST_COEFFICIENT))
    rec2 = copy.deepcopy(rec)
    rec2["measured_implementation"]["files_sha256"]["src/aadistill/training/train.py"] = "f" * 64
    from stages.multi_operator_initialization import compat_tree as CT
    monkeypatch.setattr(CT, "OUT", tmp_path / "absent.json")
    assert any("not EQUAL" in b for b in RR.implementation_problems(rec2))


# ---- 2. the design and the plan ------------------------------------------------------------------------------------

def test_the_design_changes_only_the_recipe():
    """Against the hybrid's design: the term's config, the coefficient, the plan / finals / relay roots, the run names,
    the status, the decision and the analysis's question -- the teacher, lineage, data, recipe, schedule, evaluation
    protocol and comparator are verbatim."""
    d, h = _design(), C.read_json(C.REPO / C.rel(C.DESIGN))
    for k in ("teacher", "lineage", "operators", "calibration", "training_execution_stage", "baseline", "structure",
              "selection", "engine_validation"):
        assert d[k] == h[k], k
    assert d["evaluation"]["protocol"] == h["evaluation"]["protocol"]
    for k in ("same_for_every_arm", "recipe", "data", "counted_before_packing", "durability", "memory"):
        assert d["training"][k] == h["training"][k], k
    cfg = d["arms"][HYBRID]["module_output"]["config"]
    assert {k: v for k, v in cfg.items() if k not in ("excluded_terms", "diagnose_excluded")} == \
        h["arms"][HYBRID]["module_output"]["config"]
    assert cfg["excluded_terms"] == {"ffn": [3, 4, 7, 13]} and cfg["diagnose_excluded"] is True
    assert d["storage"]["relay_prefix_root"] != h["storage"]["relay_prefix_root"]


def test_the_plan_is_the_derivation_binds_the_recipe_and_differs_only_by_reasons():
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import plans as P
    plan = C.read_json(P.robust_path())
    assert P.render(P.robust()) == P.robust_path().read_text()
    assert L.robust_plan_problems() == []
    mo = plan["units"][0]["config"]["loss"]["module_output"]
    assert mo["weight"] == 7.2 and mo["excluded_terms"] == {"ffn": [3, 4, 7, 13]} and mo["diagnose_excluded"] is True
    diff = C.read_json(C.REPO / "logs/stages/stage-1/multi_operator_initialization/results/moi_plan_diff_robust.json")
    assert diff["ok"] and diff["not_allowed"] == []
    leaves = {r["leaf"] for r in diff["leaves"]}
    assert "units.0.config.loss.module_output.weight" in leaves
    assert not any(x.startswith(("units.0.config.optimizer", "units.0.config.data", "units.0.config.teacher",
                                 "units.0.effective_schedule", "units.0.config.loss.kd", "units.0.config.loss.ce"))
                   for x in leaves)
    #: the stopped training's plan is the committed bytes
    rel = "logs/stages/stage-1/multi_operator_initialization/plans/training_plan_moi_ffn4864_q24_u28.json"
    head = subprocess.run(["git", "show", f"6fc721d5:{rel}"], cwd=REPO, capture_output=True).stdout
    assert head == (REPO / rel).read_bytes()


def test_a_frozen_seven_point_two_on_a_full_mos_plan_refuses(tmp_path, monkeypatch):
    """The plan check refuses a unit config that carries 7.2 without the exclusion (the full MOS)."""
    from stages.depth_merge import plan as PL
    from stages.multi_operator_initialization import launch as L
    plan = C.read_json(L.PL.out_path(HYBRID, L.ROBUST_DESIGN)) if hasattr(L, "PL") else \
        C.read_json(PL.out_path(HYBRID, L.ROBUST_DESIGN))
    plan["units"][0]["config"]["loss"]["module_output"].pop("excluded_terms")
    p = tmp_path / "plan.json"
    C.write_json(p, plan)
    monkeypatch.setattr(PL, "out_path", lambda arm, design=None: p)
    bad = L.robust_plan_problems()
    assert any("not the design's robust term" in b for b in bad) and any("frozen set" in b for b in bad)


def test_the_stopped_training_is_never_a_resume_source():
    """Another config hash (the trainer refuses a checkpoint written under another config: `Trainer.load_checkpoint`)
    and another relay root: no save point of the lambda = 0.019 run is found or accepted."""
    from aadistill.training.train import sha256_json
    from stages.multi_operator_initialization import plans as P
    new = C.read_json(P.robust_path())
    old = C.read_json(C.REPO / C.rel(P.hybrid_formal_path()))
    assert sha256_json(new["units"][0]["config"]) != sha256_json(old["units"][0]["config"])
    assert new["relay_prefix_root"] != old["relay_prefix_root"]
    assert new["units"][0]["config"]["run_name"] != old["units"][0]["config"]["run_name"]


def test_the_plans_unit_config_is_a_valid_trainer_config():
    """The real trainer's config validator accepts the plan's unit config (the term with its exclusion and the
    diagnostic) -- the formal entry starts from it."""
    from aadistill.training.train import validate_train_config
    from stages.multi_operator_initialization import plans as P
    validate_train_config(copy.deepcopy(C.read_json(P.robust_path())["units"][0]["config"]))


# ---- 3. the kind, its readiness and its quote ----------------------------------------------------------------------

def test_the_robust_kind_is_a_single_arm_training_kind_of_its_own():
    from shared import study_engineering as SE
    from stages.multi_operator_initialization import launch as L
    v = L.VARIANT
    assert v.train_kinds[L.ROBUST] == (HYBRID,) and L.ROBUST not in v.pair_kinds
    assert v.design_for(L.ROBUST, HYBRID) == L.ROBUST_DESIGN and v.issue_checks[L.ROBUST] is L.robust_ready
    assert C.rel(C.ROBUST_COEFFICIENT) in v.kind_files[L.ROBUST]
    with pytest.raises(SE.AuthorizationError, match="CLOSED"):
        SE.require_kind_open(L.STUDY, L.TRAIN)                  #: the stopped kind stays closed
    cond = L.kind_conditions(L.ROBUST, arm=HYBRID)
    assert cond[f"identity:{C.rel(C.ROBUST_COEFFICIENT)}"] == C.sha256_file(C.REPO / C.rel(C.ROBUST_COEFFICIENT))


def test_the_readiness_on_the_dev_box_names_only_the_live_reads():
    from stages.multi_operator_initialization import launch as L
    r = L.robust_ready(HYBRID, {}, dev={"free_bytes": 10 * 2 ** 30, "free_gib": 10.0})
    assert r["problems"] == ["account: no live position read"], r["problems"]


def test_the_relay_check_refuses_a_shortfall_and_passes_room():
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import quote as Q
    need = Q.robust_storage()["relay"]["need_bytes"]
    assert L.robust_relay_problems(live={"headroom_bytes": need - 1}) and \
        not L.robust_relay_problems(live={"headroom_bytes": need})


def test_the_quote_is_the_hybrids_measured_pace_through_the_one_arm_rule():
    from stages.multi_operator_initialization import quote as Q
    t = Q.robust_terms(Q.price())
    s = t["measured_step"]
    assert s["to_step"] > s["from_step"] and 5.0 < s["seconds_per_step"] < 9.0
    assert t["parts_minutes_expected"]["training"] == pytest.approx(t["steps"] * s["seconds_per_step"] / 60, abs=0.01)
    assert t["steps"] == 9701 and t["gpus"] == 1 and t["container_disk_gb"] == 150
    assert t["cap"]["all_in_usd"] > t["expected_usd"] > 0
    assert t["driver_minutes"] > t["parts_minutes_expected"]["training"]


# ---- 4. the trainer change is certified, never assumed ---------------------------------------------------------------

def test_the_tree_record_certifies_the_trainer_on_every_measured_path():
    from stages.multi_operator_initialization import compat_tree as CT
    doc = C.read_json(C.REPO / C.rel(CT.OUT))
    assert doc["status"] == "EQUAL" and doc["base"]["is_the_measured_identity"] is True
    assert {r["case"]["path"] for r in doc["cases"]} == {"recurrent", "ordinary"}
    assert any(r["case"]["excluded"] for r in doc["cases"]) and any(not r["case"]["excluded"] for r in doc["cases"])
    for r in doc["cases"]:
        assert all(r["off"].values()) and r["diagnose"]["gradients_equal"] and r["diagnose"]["parameters_equal"]
    for f in CT.FILES:
        assert doc["current"]["files_sha256"][f] == C.sha256_file(C.REPO / f)


def test_without_the_tree_record_no_sealed_identity_stands(tmp_path, monkeypatch):
    """Non-vacuity: the trainer differs from every sealed identity, so with the cross-tree record gone the MOS
    compatibility record is not EQUAL, the round-1 calibration identity and the robust measurement's no longer match,
    and the frozen 7.2 does not stand."""
    from stages.multi_operator_initialization import calibration as CAL
    from stages.multi_operator_initialization import compat as CO
    from stages.multi_operator_initialization import compat_tree as CT
    from stages.multi_operator_initialization import recal_driver as RD
    sealed = RD.sealed_calibration()["identity"]
    session = RD.strip_robust(C.read_json(RR.run_dir() / "evidence" / "report.json")["identity"])
    assert CAL.identity_matches(sealed, session)
    monkeypatch.setattr(CT, "OUT", tmp_path / "absent.json")
    assert not CAL.identity_matches(sealed, session)
    assert RR.coefficient_problems(design=_design())
    assert CO.compare(tmp=tmp_path / "c")["status"] == "DIFFERENT"


def test_a_trainer_of_unknown_bytes_is_not_certified():
    from stages.multi_operator_initialization import calibration as CAL
    f = "src/aadistill/training/train.py"
    assert CAL.certified_to_current(f, C.sha256_file(C.REPO / f))
    assert not CAL.certified_to_current(f, "0" * 64) and not CAL.certified_to_current(f, None)


def test_the_launch_runs_the_recipes_plan_from_its_own_relay_root():
    """The formal entry (`depth_merge.session` -> `train_driver.py --plan ... --prefix-root ...`): the recipe's plan,
    whose unit starts from the adopted untrained init, and the recipe's own relay root (never the stopped run's)."""
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import plans as P
    assert S.kind_plan(L.VARIANT, L.ROBUST, HYBRID) == C.rel(P.robust_path())
    assert S.kind_relay_root(L.VARIANT, L.ROBUST, (HYBRID,)) == _design()["storage"]["relay_prefix_root"]
    assert S.kind_relay_root(L.VARIANT, L.ROBUST, (HYBRID,)) != S.kind_relay_root(L.VARIANT, L.TRAIN, (HYBRID,))
    spec = L.launch_spec(L.ROBUST, 1.0, None, HYBRID)
    assert spec.driver == "scripts/stages/stage-1/depth_merge/train_driver.py" and spec.disk_gb == 150
    plan = C.read_json(P.robust_path())
    assert plan["init_record"]["model_safetensors_sha256"].startswith("761ba4aa")
