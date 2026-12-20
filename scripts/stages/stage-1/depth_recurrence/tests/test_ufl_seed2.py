"""U-FL's second training seed (maintainer decision 2026-12-20): the seed-2 design, plan, seed effects, kind, quote,
pre-issue checks and archive, checked on the dev box at $0. Nothing here writes a real record: every write goes to a
temporary directory; the network and the account are stand-ins."""
from __future__ import annotations

import copy
import json
import runpy
import shutil
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_merge import attempt_budget as AB  # noqa: E402
from stages.depth_merge import common as DC  # noqa: E402
from stages.depth_merge import session as S  # noqa: E402
from stages.depth_recurrence import launch as L  # noqa: E402
from stages.depth_recurrence import ufl_seed2 as U  # noqa: E402

V = L.VARIANT


def _j(p: Path):
    return json.loads(Path(p).read_text())


def _plan2() -> dict:
    return _j(U.PLAN)


def _plan1() -> dict:
    return _j(U.FIRST_PLAN)


# ---- the design and the plan --------------------------------------------------------------------------------------

def test_the_design_is_the_fl_design_with_only_the_seed_s_bookkeeping():
    assert U.design_problems() == []
    d = U.design_diff()
    assert d["outside_allowed"] == [] and d["arm_outside_allowed"] == []
    assert [r["field"] for r in d["arm_against_u_fl_seed1"]] == ["seeds.0"]
    assert d["arm_against_u_fl_seed1"][0]["u_fl_seed1"] == 20260726 and d["arm_against_u_fl_seed1"][0]["this"] == 20260801
    assert d["arms_dropped"] == ["depth_loop_rfl_mse"]
    src, new = _j(U.SOURCE_DESIGN), _j(U.DESIGN)
    #: the science the seed may not touch: recipe, data, loss, structure, evaluation, engine check, diagnostics
    for k in ("teacher", "lineage", "evaluation", "schedules", "engine_validation", "diagnostics", "cost_model",
              "training_execution_stage", "stage", "design"):
        assert new[k] == src[k], k
    for k in ("derived_from", "changed_fields", "recipe", "data", "durability", "memory", "single_seed",
              "changed_fields_rule"):
        assert new["training"][k] == src["training"][k], k
    for k in ("relay_prefix_root", "pod_root", "local_store", "relay_rotation", "relay_margin_gib",
              "closeout_archive_bytes_bound", "rotation", "object_allowance"):
        assert new["storage"][k] == src["storage"][k], k
    assert new["training"]["seeds"] == [20260801] and new["arms"][U.ARM]["seeds"] == [20260801]
    assert new["storage"]["finals_record"] == U.rel(U.FINALS) != U.rel(U.FIRST_FINALS)
    assert "parallel" not in new["storage"]


def test_a_design_change_outside_the_allowed_keys_or_inside_the_arm_is_seen(monkeypatch):
    real = U.design_doc

    def bent(root=U.REPO):
        d = real(root)
        d["training"]["recipe"] = {**d["training"]["recipe"], "lr": 1.0} if isinstance(d["training"]["recipe"], dict) \
            else "changed"
        d["arms"][U.ARM]["hidden_state"] = {"config": {"weight": 1.0}}
        return d
    monkeypatch.setattr(U, "design_doc", bent)
    d = U.design_diff()
    assert any(f.startswith("training.recipe") for f in d["outside_allowed"])
    assert any(f.startswith("hidden_state") for f in d["arm_outside_allowed"])


def test_the_plan_differs_from_seed_1_s_only_by_the_seed_and_what_it_derives():
    assert U.plan_problems() == []
    p1, p2 = _plan1(), _plan2()
    d = U.plan_diff(p2)
    assert d["outside_allowed"] == [] and d["equal_broken"] == []
    assert d["unit_config_differences"] == ["out_dir", "run_name", "seed"] and d["unit_config_outside_seed"] == []
    assert p2["init_record"] == p1["init_record"]
    assert p2["units"][0]["initialization"] == p1["units"][0]["initialization"]
    assert p2["units"][0]["data"] == p1["units"][0]["data"]
    assert p2["evaluation_protocol"] == p1["evaluation_protocol"] and p2["execution"] == p1["execution"]
    assert p2["units"][0]["config"]["loss"] == p1["units"][0]["config"]["loss"]       #: 0.25 CE + KD + 2.5 MSE pairs
    assert (p2["unit_order"], p2["units"][0]["seed"]) == ([U.UNIT], 20260801)
    assert p2["derivation_checks"][U.UNIT]["sob1_unit"] == "depth_only-s20260801"
    assert p2["derivation_checks"][U.UNIT]["differs_from_sob1_depth_unit"] == \
        p1["derivation_checks"][U.FIRST_UNIT]["differs_from_sob1_depth_unit"]
    assert p2["training_design"] == {"path": U.rel(U.DESIGN), "sha256": U.sha256_file(U.DESIGN)}
    assert "training_design" not in p1                                     #: seed 1's frozen plan, untouched
    assert p2["engine_validation"]["mode"] == "run"                        #: its own engine check, never seed 1's


@pytest.mark.parametrize("leaf", ["units.0.config.loss", "units.0.initialization", "units.0.config.data_dir",
                                  "evaluation_protocol"])
def test_a_changed_science_leaf_in_the_plan_is_refused(leaf):
    p2 = copy.deepcopy(_plan2())
    node, *rest = leaf.split(".")
    obj = p2[node]
    path = rest
    if node == "units":
        obj, path = p2["units"][0], rest[1:]
    for k in path[:-1]:
        obj = obj[k]
    if path:
        obj[path[-1]] = {"changed": True}
    else:
        p2[node] = {"changed": True}
    d = U.plan_diff(p2)
    assert d["equal_broken"], leaf


# ---- what the seed controls -----------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def effects():
    pack = REPO / _plan1()["units"][0]["config"]["data_dir"] / "blocks.npz"
    if not pack.is_file():
        pytest.skip("the sealed pack is not on this machine")
    return U.seed_effects()


def test_the_seed_changes_the_data_order_and_the_validation_order_alone(effects):
    e = effects
    assert sorted(e["sob1_seed_units_differ_in"]) == sorted(["config.out_dir", "config.run_name", "config.seed",
                                                             "effective_schedule.data_order", "seed", "unit"])
    assert e["seed_2_unit_config_differs_in"] == ["out_dir", "run_name", "seed"]
    assert e["pack"]["bound"] and e["pack"]["same_data_both_seeds"]
    assert e["pack"]["packing_spec"]["shuffle_seed"] == 20261106                #: the pack's own, not the training seed
    do = e["data_order"]
    assert (do["sequences_read"], do["full_epochs"], do["extra_sequences"]) == (19402, 3, 1)
    a, b = do["per_seed"]["20260726"], do["per_seed"]["20260801"]
    for s in (a, b):
        assert s["each_sequence_read"] == {"3": 6466, "4": 1} and len(s["read_four_times"]) == 1
    assert a["first_step_sequences"] != b["first_step_sequences"]
    assert do["positions_reading_the_same_sequence"] < 50                      #: two different orders
    assert do["exposure_difference"] == b["supervised_token_exposure"] - a["supervised_token_exposure"]
    assert abs(do["exposure_difference"]) < 8192                              #: one packed sequence's tokens at most
    assert e["validation"]["sequences"] == e["validation"]["evaluated_each_time"] == 64
    gm = e["gradient_monitor"]
    assert gm["same_both_seeds"]
    assert all(gm["is_the_seeds_training_batch"]["20260726"].values())
    assert not any(gm["is_the_seeds_training_batch"]["20260801"].values())
    assert e["evaluation"]["same_protocol_both_seeds"]
    assert "training seed" in e["evaluation"]["seed_rule"]["independent_of"]


def test_the_committed_seed_record_is_the_computation(effects):
    rec = _j(U.SEED_EFFECTS)
    drop = ("computed_utc",)
    assert {k: v for k, v in rec.items() if k not in drop} == {k: v for k, v in effects.items() if k not in drop}


# ---- the kind: its own plan, records and checks; seed 1's untouched -------------------------------------------------

def test_the_kind_trains_the_seed_2_plan_and_seed_1_s_kind_keeps_its_own():
    assert V.kind_designs[U.KIND] == U.rel(U.DESIGN)
    assert V.train_kinds[U.KIND] == (U.ARM,) and U.KIND not in V.pair_kinds
    assert S.kind_plan(V, U.KIND, U.ARM) == U.rel(U.PLAN)
    assert S.kind_plan(V, U.FIRST_KIND, U.ARM) == U.rel(U.FIRST_PLAN)
    assert S.finals_record(V, U.KIND, U.ARM) == U.FINALS
    assert S.finals_record(V, U.FIRST_KIND, U.ARM) == U.FIRST_FINALS
    with pytest.raises(DC.DMR1Error):
        DC.design_path("depth_loop_rfl_mse", U.rel(U.DESIGN))             #: registered for U-FL alone
    from stages.depth_merge import train_driver as TDR
    assert TDR.launcher_of(U.ARM, U.KIND)[1] == U.KIND
    assert TDR.launcher_of(U.ARM)[1] == U.FIRST_KIND                       #: the arm's default stays seed 1's kind
    #: the pod driver's own check (`train_driver.main`): the kind's design must be the plan's
    p1, p2 = _plan1(), _plan2()
    assert V.kind_designs.get(U.KIND) == (p2.get("training_design") or {}).get("path")
    assert V.kind_designs.get(U.FIRST_KIND) != (p2.get("training_design") or {}).get("path")
    assert V.kind_designs.get(U.KIND) != (p1.get("training_design") or {}).get("path")


def test_the_artifact_binds_the_seed_2_plan_and_u_fl_s_own_init():
    c = S.kind_conditions(V, U.KIND, arm=U.ARM)
    assert (c["arm"], c["plan"]) == (U.ARM, U.rel(U.PLAN))
    assert c["plan_sha256"] == U.sha256_file(U.PLAN)
    assert c["init_record_sha256"] == U.sha256_file(U.INIT_RECORD) == _plan1()["init_record"]["sha256"]
    one = S.kind_conditions(V, U.FIRST_KIND, arm=U.ARM)                    #: seed 1's single-arm binding unchanged
    assert one["plan"] == U.rel(U.FIRST_PLAN) and one["init_record_sha256"] == c["init_record_sha256"]


def test_relay_prefixes_finals_and_archive_name_the_seed_s_own_unit():
    p1, p2 = _plan1(), _plan2()
    up = lambda p: f"{p['relay_prefix_root']}/{p['arm']}/{p['unit_order'][0]}"   # noqa: E731
    assert up(p2) == f"durable/stage1_depth_recurrence/{U.ARM}/{U.UNIT}" != up(p1)
    assert p2["units"][0]["config"]["out_dir"].endswith(f"{U.UNIT}/train")
    ar = _j(U.DESIGN)["storage"]["archive"]["objects"]["final"]
    assert ar["product"] == f"{U.UNIT}/final" and ar["retention"] == U.rel(U.FINALS)
    with pytest.raises(U.Seed2Error):
        U.archive_object(U.FIRST_RUN)                                       #: seed 1's final is never this kind's


# ---- boundaries: seed 1's completion, save points and final are never seed 2's ---------------------------------------

COPY = ("configs/stages/stage-1/depth_recurrence", "configs/stages/stage-1/depth_margin_selection",
        "logs/stages/stage-1/depth_recurrence", "logs/stages/stage-1/depth_margin_selection/runs/"
        "dms_train_real_s20260801_20261207_095731/evidence/depth_margin_real-s20260801",
        "logs/stages/stage-1/depth_margin_selection/storage", "logs/stages/stage-1/depth_margin_selection/plans",
        "logs/maintenance/storage", "logs/state/current.json")


@pytest.fixture(scope="module")
def tree_src(tmp_path_factory):
    base = tmp_path_factory.mktemp("records")
    for c in COPY:
        src, dst = REPO / c, base / c
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst) if src.is_dir() else shutil.copy2(src, dst)
    return base


@pytest.fixture
def tree(tree_src, tmp_path):
    t = tmp_path / "t"
    shutil.copytree(tree_src, t)
    return t


def test_seed_1_s_completion_never_makes_the_seed_2_unit_done(tree):
    #: seed 1's session is COMPLETE in the records, with its final and both modes
    first = _j(tree / U.rel(U.LOGS) / "runs" / U.FIRST_RUN / "closeout/session_completion.json")
    assert first["status"] == "COMPLETE"
    assert U.unit_done(tree) is None
    #: its secured evidence read as a resume of the seed-2 plan holds nothing of the seed-2 unit: a fresh start
    st = AB.resume_state(REPO / U.rel(U.FIRST_EVIDENCE).rsplit("/", 1)[0], _plan2())
    assert st["fresh"] and st["units"][U.UNIT]["evidence"] is False and st["units"][U.UNIT]["from_step"] == 0
    assert st["units"][U.UNIT]["final_durable"] is False
    #: a closeout of THIS kind that found the seed-2 unit complete does make it done
    run = f"{U.KIND}_20270101_000000"
    d = tree / U.rel(U.LOGS) / "runs" / run / "closeout"
    d.mkdir(parents=True)
    (d / "session_completion.json").write_text(json.dumps({
        "run_id": run, "kind": U.KIND, "arm": U.ARM, "status": "COMPLETE", "unfinished": {},
        "session": {"arm": U.ARM, "complete": True, "finals": {U.UNIT: {"model_safetensors_sha256": "f" * 64,
                                                                       "problems": []}}}}))
    assert U.unit_done(tree) == run


def _record(tmp: Path, monkeypatch, *, staged_for: str, source: str, units: dict, arm: str = U.ARM,
            manifest_plan_sha: str | None = None) -> str:
    archive = f"transfer/stage1_depth_recurrence/{staged_for}/resume_{arm}.tgz@{'cd' * 32}"
    monkeypatch.setattr(AB, "resume_record_path", lambda logs, a: tmp / "resume" / f"resume_{a.partition('@')[2][:16]}.json")
    ev = tmp / "evidence"
    ev.mkdir(parents=True, exist_ok=True)
    if manifest_plan_sha:
        (ev / "resume_manifest.json").write_text(json.dumps({"arm": arm, "plan": {"sha256": manifest_plan_sha}}))
    p = AB.resume_record_path(None, archive)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"archive": archive, "staged_for_run": staged_for, "source_evidence": source,
                             "arm": arm, "evidence_root": str(ev), "state": {"fresh": False, "units": units}}))
    return archive


def test_no_seed_1_archive_save_point_or_final_is_a_seed_2_resume_source(tmp_path, monkeypatch):
    seed1 = _record(tmp_path / "a", monkeypatch, staged_for=f"{U.FIRST_KIND}_20270101_000000",
                    source=f"~/aad-artifacts/stage1_depth_recurrence/{U.FIRST_RUN}",
                    units={U.FIRST_UNIT: {"from_step": 9701, "final_durable": True}},
                    manifest_plan_sha=U.sha256_file(U.FIRST_PLAN))
    bad = U.resume_problems(seed1, logs=tmp_path / "a")
    assert any("not a v3_mse_ufl_train_s20260801 session" in b for b in bad), bad
    assert any("seed 1's session" in b for b in bad) and any("not [" in b for b in bad)
    assert any("another plan" in b for b in bad)
    own = _record(tmp_path / "b", monkeypatch, staged_for=f"{U.KIND}_20270102_000000",
                  source=f"~/aad-artifacts/stage1_depth_recurrence/{U.KIND}_20270101_000000",
                  units={U.UNIT: {"from_step": 4416}}, manifest_plan_sha=U.sha256_file(U.PLAN))
    assert U.resume_problems(own, logs=tmp_path / "b") == []
    #: the pod driver refuses a taken-over archive made under seed 1's plan, whatever the issuer read
    from stages.depth_merge import train_driver as TDR
    out = tmp_path / "pod_out"
    out.mkdir()
    (out / "resume_manifest.json").write_text(json.dumps({"arm": U.ARM, "plan": {"sha256": U.sha256_file(U.FIRST_PLAN)},
                                                          "files_sha256": {}}))
    assert any("another plan" in b for b in TDR.resume_manifest_problems(out, U.ARM, U.PLAN))
    (out / "resume_manifest.json").write_text(json.dumps({"arm": U.ARM, "plan": {"sha256": U.sha256_file(U.PLAN)},
                                                          "files_sha256": {}}))
    assert TDR.resume_manifest_problems(out, U.ARM, U.PLAN) == []


def test_the_archive_s_relay_removal_waits_for_an_evaluated_closeout_and_the_grant(tree, monkeypatch):
    run = f"{U.KIND}_20270101_000000"
    rd = tree / U.rel(U.LOGS) / "runs" / run
    (rd / "evidence" / U.UNIT).mkdir(parents=True)
    sha = "e" * 64
    (rd / "evidence" / U.UNIT / "final.json").write_text(json.dumps({"files_sha256": {"model.safetensors": sha}}))
    (rd / "governance").mkdir()
    (rd / "governance/authorization.json").write_text(json.dumps({"stage_conditions": {
        "plan": U.rel(U.PLAN), "plan_sha256": U.sha256_file(U.PLAN)}}))
    o = U.archive_object(run, tree)
    assert (o["final_sha256"], o["product"], o["retention"]) == (sha, f"{U.UNIT}/final", U.rel(U.FINALS))
    bad = U.retire_problems(run, tree)
    assert any("evaluated in both modes" in b for b in bad) and any("no v3_mse_ufl_train" in b for b in bad)
    modes = _j(U.DESIGN)["evaluation"]["protocol"]["modes"]
    (rd / "closeout").mkdir()
    (rd / "closeout/session_completion.json").write_text(json.dumps({
        "run_id": run, "kind": U.KIND, "arm": U.ARM, "status": "COMPLETE", "unfinished": {},
        "session": {"arm": U.ARM, "complete": True,
                    "finals": {U.UNIT: {"model_safetensors_sha256": sha, "problems": []}},
                    "sets": {f"{U.TARGET}/{m}": {"complete": True, "binding": {
                        "unit": U.UNIT, "mode": m, "weights_sha256": {"model.safetensors": sha}}} for m in modes}}}))
    bad = U.retire_problems(run, tree)
    assert bad == ["no v3_mse_ufl_train_s20260801 grant: the archive plan's relay removal is accepted with the grant"]
    g = tree / V.grant_path(U.KIND)
    g.parent.mkdir(parents=True, exist_ok=True)
    g.write_text("{}")
    assert U.retire_problems(run, tree) == []


def test_seed_1_s_sealed_records_are_pinned_and_a_change_is_seen(tree):
    assert U.first_seed_problems(tree) == []
    p = tree / U.rel(U.FIRST_PLAN)
    p.write_text(p.read_text() + " ")
    assert any("plan" in b for b in U.first_seed_problems(tree))


# ---- money ---------------------------------------------------------------------------------------------------------

def test_the_quote_prices_one_l40s_under_the_fl_one_arm_rule_on_the_largest_measured_parts():
    t = U.terms()
    m = t["measured"]
    for x in U.PARTS:
        assert m["largest"][x] == max(v[x] for v in m["sessions"].values())
    assert "pair" not in t["attempt_rule"] and t["attempt_rule"]["price_usd_per_hour"] == U.PRICE_BOUND
    assert t["first_attempt"]["feasible"] and t["expected_usd"] < t["cap_usd"]
    at = S.launcher_pricing(V, L.Authorization, U.KIND, U.ARM, U.PRICE_BOUND)(t["driver_minutes"])
    assert t["cap_usd"] == at["all_in"]["all_in_usd"] and at["launch"].disk_gb == 150
    prop = _j(U.PROPOSAL)
    arm = prop["kinds"][U.KIND]["per_arm"][U.ARM]
    assert arm["attempt_rule"] == t["attempt_rule"] and arm["per_session_hard_cap_usd"] == t["cap_usd"]
    assert prop["ceiling_usd"] == prop["per_session_hard_cap_usd"] == t["cap_usd"] and prop["gpu_count_max"] == 1


def test_funding_shows_the_cap_shortfall_and_no_other_grant_funds_the_kind():
    t = {"ceiling_usd": 36.1008, "expected_usd": 27.86}
    f = U.funding(t, {"project_cap_usd": 1510.0, "project_remaining_usd": 34.7209, "balance_usd": 39.7282})
    assert f["need_usd"] == 37.1008 and not f["project_fits"] and f["balance_fits"]
    assert f["shortfall_project_cap_usd"] == 2.3799 and f["shortfall_balance_usd"] == 0.0
    assert f["proposed"] == {**f["proposed"], "project_cap_raise_usd": 5, "project_cap_to_usd": 1515.0, "top_up_usd": 0}
    rich = U.funding(t, {"project_cap_usd": 1515.0, "project_remaining_usd": 39.7209, "balance_usd": 39.7282})
    assert rich["project_fits"] and rich["balance_fits"] and rich["proposed"]["project_cap_raise_usd"] == 0
    left = U.fl_next_grant_left()
    assert left["kind"] == "v3_mse_fl_next_train" and left["remaining_usd"] == pytest.approx(19.2547)
    g = _j(U.PROPOSAL)
    from shared import study_engineering as SE
    env = SE.envelope(L.STUDY, {**g, "_source": "x"}, REPO, U.KIND)
    assert env["spent_usd"] == 0.0 and env["runs"] == []                   #: its envelope counts its own runs only


# ---- the real issue entry ------------------------------------------------------------------------------------------

POS = {"project_cap_usd": 1510.0, "project_remaining_usd": 34.7209, "balance_usd": 39.7282, "committed_usd": 1475.2791,
       "account_pods": [], "account_volumes": [], "fetched_utc": "t"}
DEV = {"free_bytes": 40 * 2 ** 30, "free_gib": 40.0}


def _issue_world(monkeypatch, pos: dict):
    from shared import study_engineering as SE
    from stages.depth_merge import storage as ST
    g = {**_j(U.PROPOSAL), "status": "granted", "granted_by": "maintainer",
         "_source": str(V.grant_path(U.KIND))}
    monkeypatch.setattr(S, "kind_grant", lambda v, kind, dry_run=False, arm=None: dict(g))
    monkeypatch.setattr(SE, "envelope", lambda *a, **k: {"ceiling_usd": g["ceiling_usd"], "spent_usd": 0.0,
                                                         "remaining_usd": g["ceiling_usd"], "runs": []})
    monkeypatch.setattr(SE, "live_position", lambda *a, **k: dict(pos))
    monkeypatch.setattr(ST, "dev_box_live", lambda: dict(DEV))


def _issue(argv: list[str], tmp: Path, monkeypatch) -> tuple[int, dict]:
    from shared import study_engineering as SE
    seen = {}

    def issue(st, run_id, **k):
        seen.update(k, run_id=run_id)
        out = Path(k["out"])
        out.write_text("{}")
        return out
    monkeypatch.setattr(SE, "issue", issue)
    rc = L.main(argv + ["--dry-run", "--out", str(tmp / "auth.json")])
    return rc, seen


def test_the_real_issue_entry_refuses_the_cap_the_project_cannot_fund(tmp_path, monkeypatch, capsys):
    _issue_world(monkeypatch, POS)
    argv = U.commands(f"{U.KIND}_20270101_000000", expected_usd="27.86", hard_cap_usd="36.10")["5_issue"]["argv"]
    rc, seen = _issue(argv, tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert rc == 11 and not seen and "exceeds the $34.7209 the project cap leaves" in out, out


def test_the_real_issue_entry_issues_a_fresh_attempt_once_funded_and_records_its_readiness(tmp_path, monkeypatch,
                                                                                         capsys):
    _issue_world(monkeypatch, {**POS, "project_cap_usd": 1515.0, "project_remaining_usd": 39.7209})
    argv = U.commands(f"{U.KIND}_20270101_000000", expected_usd="27.86", hard_cap_usd="36.10")["5_issue"]["argv"]
    rc, seen = _issue(argv, tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert rc == 0, out
    ready = _j(tmp_path / "readiness.json")
    assert ready["ok"] and ready["kind"] == U.KIND, ready["problems"]
    c = seen["conditions"]
    assert seen["kind"] == U.KIND and seen["hard_cap_usd"] == 36.10
    assert (c["arm"], c["plan"], c["resume_from"]) == (U.ARM, U.rel(U.PLAN), "")
    assert c["plan_sha256"] == U.sha256_file(U.PLAN) and c["init_record_sha256"] == U.sha256_file(U.INIT_RECORD)
    at = json.loads(c["attempt_terms"])
    assert at["feasible"] and at["unit"] == U.UNIT and at["resume"]["fresh"]


def test_the_real_issue_entry_refuses_a_resume_from_seed_1(tmp_path, monkeypatch, capsys):
    _issue_world(monkeypatch, {**POS, "project_cap_usd": 1515.0, "project_remaining_usd": 39.7209})
    archive = _record(tmp_path / "r", monkeypatch, staged_for=f"{U.FIRST_KIND}_20270101_000000",
                      source=f"~/aad-artifacts/stage1_depth_recurrence/{U.FIRST_RUN}",
                      units={U.FIRST_UNIT: {"from_step": 9701, "final_durable": True}})
    argv = U.commands(f"{U.KIND}_20270101_000000", expected_usd="27.86", hard_cap_usd="36.10",
                      archive=archive)["resume"]["argv"][1]
    rc, seen = _issue(argv, tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert rc == 11 and not seen and "pre-issue checks refuse" in out and "resume:" in out, out


def test_the_readiness_refuses_a_pod_on_the_account_or_a_done_unit(tree, monkeypatch):
    from stages.depth_merge import storage as ST
    monkeypatch.setattr(ST, "dev_box_live", lambda: dict(DEV))
    ok = U.readiness({"position": POS})
    assert ok["ok"], ok["problems"]
    pod = U.readiness({"position": {**POS, "account_pods": ["p"]}})
    assert any(p.startswith("account:") for p in pod["problems"])
    monkeypatch.setattr(U, "unit_done", lambda root=U.REPO: f"{U.KIND}_x")
    assert any(p.startswith("not_done:") for p in U.readiness({"position": POS})["problems"])
    assert not U.ready_for_issue("depth_loop_rfl_mse", {"position": POS})["ok"]


# ---- the commands and the CLI --------------------------------------------------------------------------------------

def _runner_argv(argv: list[str]) -> list[str]:
    rest = list(argv[1:])
    for flag in ("--kind", "--minutes", "--resume-from", "--arm"):
        rest, _ = S._pop(rest, flag)
    return rest


def test_the_launch_grant_and_archive_templates_parse_through_the_real_entry_points(monkeypatch):
    from shared import study_engineering as SE
    c = U.commands(f"{U.KIND}_20270101_000000", "a" * 40, expected_usd=27.86, hard_cap_usd=36.10,
                   project_cap_usd=1515.0)
    a = SE.build_parser("x", gpu=S.GPU).parse_args(_runner_argv(c["8_launch"]["argv"]))
    assert (a.gpu_count, a.disk_gb, a.max_price, a.bundle) == (1, 150, 1.11, "aad_autoinit_aaaaaaaa.bundle")
    ctx = types.SimpleNamespace(args=a, auth=types.SimpleNamespace(
        stage_conditions={"kind": U.KIND, "gpus": json.dumps({S.GPU: U.PRICE_BOUND}), "gpu_count_max": "1"},
        hard_cap_usd=36.10), evidence={})
    gate = {g.__name__: g for g in S.gates(V, U.ARM)}["the_pair_has_one_gpu_per_arm"]
    assert gate(ctx)[0]
    pre = {g.__name__: g for g in SE.prechecks(V.study(), L.launch_spec(U.KIND, arm=U.ARM))}
    assert pre["the_gpu_and_price_are_the_grants"](ctx)[0] and pre["the_storage_is_the_kinds"](ctx)[0]
    got = {}
    monkeypatch.setattr(SE, "write_grant", lambda st, **k: got.update(k) or Path("g"))
    assert L.main(c["2_grant"]["argv"]) == 0
    assert got["kind"] == U.KIND and got["project_cap_usd"] == 1515.0
    from maintenance.consolidation import relocate_dms_option_a as RL
    with pytest.raises(SystemExit) as e:
        RL.main(["--ufl-s2-final", U.FIRST_RUN])
    assert "is not a v3_mse_ufl_train_s20260801 session" in str(e.value)


def test_the_cli_runs_as_the_package_module():
    old = sys.argv
    sys.argv = ["ufl_seed2.py", "check"]
    try:
        with pytest.raises(SystemExit) as e:
            runpy.run_path(str(REPO / "scripts/stages/stage-1/depth_recurrence/ufl_seed2.py"), run_name="__main__")
    finally:
        sys.argv = old
    assert e.value.code == 0
