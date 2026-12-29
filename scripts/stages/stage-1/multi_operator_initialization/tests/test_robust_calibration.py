"""Robust MOS Calibration's records and its GPU chain ($0): the committed outlier analysis and frozen exclusion are the
re-derivation of the sealed records, the frozen sets are the rule's (never a chosen index), the recalibration's
readout refuses what it must and computes lambda by the registered rule, the session kind is wired with its own
conditions, completion and readiness, and its quote comes from measured parts. Nothing here writes a real record:
every write goes to ``tmp_path``.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402
from stages.multi_operator_initialization import recal_analysis as RA  # noqa: E402
from stages.multi_operator_initialization import recal_driver as RD  # noqa: E402
from stages.multi_operator_initialization import robust_calibration as RC  # noqa: E402


def _stores_here() -> bool:
    return all(Path(s["store"]).is_dir() for s in RC.sources().values())


@pytest.mark.skipif(not _stores_here(), reason="the sealed calibration stores are on the dev box only")
def test_the_committed_analysis_and_frozen_sets_are_the_rederivation_of_the_sealed_records():
    assert RC.check() == []
    doc = C.read_json(C.REPO / C.rel(RC.RESULT))
    frozen = C.read_json(C.REPO / C.rel(RC.FROZEN))
    for m, x in doc["models"].items():
        assert x["problems"] == [] and len(x["steps"]) == 8
        assert frozen["sets"][m]["excluded_terms"] == {p: v for p, v in x["persistent"].items() if v}
        #: persistent means flagged in at least min_batches of the 8 batches, attention and FFN read independently
        for p in RC.POINTS:
            for l in x["persistent"][p]:
                assert x["counts"][p][str(l)] >= doc["rule"]["min_batches"]
            assert all(c < doc["rule"]["min_batches"] for l, c in x["counts"][p].items()
                       if int(l) not in x["persistent"][p])
    #: Q24's robust objective is its original one, and its sealed gradients give its frozen 3.8 again
    q = doc["models"]["q24_mos"]
    assert q["robust_equals_original"] and q["lambda_robust_from_sealed_gradients"]["same_as_frozen"]
    assert q["sealed_full_mos_rho"]["matches_the_frozen_coefficients_inputs"]


def test_the_frozen_rule_is_the_designs_and_its_identity_is_recorded():
    d = RC.design()
    r = RC.rule()
    assert r == {"id": d["outlier_rule"]["id"], **{k: float(v) if k == "threshold" else v
                                                    for k, v in d["outlier_rule"]["parameters"].items()}}
    frozen = C.read_json(C.REPO / C.rel(RC.FROZEN))
    from aadistill.training import module_outliers as MOUT
    assert frozen["rule_sha256"] == MOUT.rule_identity(r) and frozen["status"] == "FROZEN"


def test_freeze_never_replaces_a_frozen_exclusion(tmp_path, monkeypatch):
    root = tmp_path
    (root / C.rel(RC.FROZEN)).parent.mkdir(parents=True)
    (root / C.rel(RC.FROZEN)).write_text("{}")
    with pytest.raises(SystemExit, match="never replaced"):
        RC.freeze("x", root)


def test_term_errors_reproduce_the_pass_and_refuse_inconsistent_records():
    terms = {f"{l}:{p}": float(10 + l + (5 if p == "ffn" else 0)) for l in range(3) for p in RC.POINTS}
    n = 10
    joint = sum(sum(v for k, v in terms.items() if k.endswith(p)) / n / (2 * 3) for p in RC.POINTS)
    doc = {"step": 0, "passes": {"aux": {"module_total": n, "module_by_term": dict(terms), "module_sum": joint * n},
                                 "attention": {"module_by_term": {k: v for k, v in terms.items() if "attention" in k}},
                                 "ffn": {"module_by_term": {k: v for k, v in terms.items() if "ffn" in k}}}}
    e, bad = RC.term_errors(doc)
    assert bad == [] and e["ffn"][2] == pytest.approx(1.7)
    doc2 = copy.deepcopy(doc)
    doc2["passes"]["ffn"]["module_by_term"]["1:ffn"] += 1.0
    assert RC.term_errors(doc2)[1]
    doc3 = copy.deepcopy(doc)
    doc3["passes"]["aux"]["module_sum"] *= 1.01
    assert RC.term_errors(doc3)[1]


def test_scalar_losses_re_average_each_point_over_its_retained_terms():
    e = {"attention": {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}, "ffn": {0: 1.0, 1: 1.0, 2: 1.0, 3: 97.0}}
    s = RC.scalar(e, {"ffn": [3]})
    assert s["ffn"]["all"] == pytest.approx(25.0) and s["ffn"]["robust"] == pytest.approx(1.0)
    assert s["ffn"]["excluded_share"] == pytest.approx(0.97)
    assert s["joint"]["robust"] == pytest.approx(1.0) and s["joint"]["all"] == pytest.approx(13.0)
    assert s["joint"]["excluded_share"] == pytest.approx((97 / 8) / 13.0)
    assert s["attention"]["excluded_share"] == 0.0


# ---- the readout of a completed session -------------------------------------------------------------------------

EX = {"ffn": [3, 7]}


def _rec(step, bb, aa, ff, xx, schema=RD.STEP_SCHEMA, ident=None, built=None):
    built = built if built is not None else [f"{l}:{p}" for l in range(10) for p in ("attention", "ffn")
                                              if not (p == "ffn" and l in EX["ffn"])]
    return {"schema": schema, "step": step, "batch": {"block_indices": [step, step + 1], "kd_total": 100},
            "identity": ident if ident is not None else {"inputs": {"init": "a"}, "robust": {"excluded_terms": EX}},
            "gram": {"whole": {"bb": bb, "aa": aa, "ff": ff, "xx": xx}}, "nonfinite_tensors": [],
            "passes": {"aux": {"module_by_term": dict.fromkeys(built, 1.0)}}}


def _sealed(step, bb, aa, ff, xx):
    return {"step": step, "batch": {"block_indices": [step, step + 1], "kd_total": 100},
            "identity": {"inputs": {"init": "a"}}, "gram": {"whole": {"bb": bb, "aa": aa, "ff": ff, "xx": xx}}}


def _pair(k=8):
    rob = [_rec(s, 100.0, 1.0, 4.0 * (1 + s / 10), 9.0 * (1 + s / 10)) for s in range(k)]
    seal = [_sealed(s, 100.0, 1.0, 400.0, 900.0) for s in range(k)]
    return rob, seal


def test_the_readout_computes_lambda_by_the_registered_rule_and_reports_both_ratios():
    rob, seal = _pair()
    rep = {"identity": rob[0]["identity"]}
    out = RA.readout(rob, seal, {"sets": {"hybrid": {"excluded_terms": EX}}}, rep)
    assert out["problems"] == []
    rhos = sorted(math.sqrt(9.0 * (1 + s / 10)) / 10 for s in range(8))
    med = (rhos[3] + rhos[4]) / 2
    assert out["coefficient"]["raw"] == pytest.approx(0.25 / med)
    from stages.module_output_supervision import diagnostic as MD
    assert out["coefficient"]["value"] == MD.round_sig(0.25 / med) and out["coefficient"]["frozen"] is False
    row = out["per_batch"][0]
    assert row["rho_full"] == pytest.approx(3.0) and row["rho_attention"] == pytest.approx(0.1)
    assert row["weighted"]["lambda_robust_x_rho_full"] == pytest.approx(out["coefficient"]["value"] * 3.0)
    assert row["reuse_check"]["base_norm_relative_difference"] == pytest.approx(0.0)


@pytest.mark.parametrize("mutate,match", [
    (lambda r, s: r[2].update(schema="other"), "schema"),
    (lambda r, s: r[1].update(identity={"inputs": {"init": "b"}, "robust": {"excluded_terms": EX}}), "identity"),
    (lambda r, s: r[0]["passes"]["aux"]["module_by_term"].update({"3:ffn": 1.0}), "excluded term was built"),
    (lambda r, s: r[4]["identity"]["robust"].update(excluded_terms={"ffn": [3]}), "not the frozen set"),
    (lambda r, s: s[5]["batch"].update(kd_total=99), "another batch"),
    (lambda r, s: r.pop(), "not 8 each"),
    (lambda r, s: r[3].update(nonfinite_tensors=["w"]), "non-finite")])
def test_the_readout_refuses_records_it_cannot_read_as_the_frozen_robust_objective(mutate, match):
    rob, seal = _pair()
    rob = [copy.deepcopy(r) for r in rob]
    for r in rob:                                          #: every record its own identity object, equal to the report's
        r["identity"] = copy.deepcopy(r["identity"])
    rep = {"identity": copy.deepcopy(rob[0]["identity"])}
    mutate(rob, seal)
    out = RA.readout(rob, seal, {"sets": {"hybrid": {"excluded_terms": EX}}}, rep)
    assert any(match in p for p in out["problems"]) and "coefficient" not in out


# ---- the session kind -------------------------------------------------------------------------------------------

def test_the_recalibration_kind_is_wired_with_its_own_driver_conditions_and_readiness():
    from stages.multi_operator_initialization import launch as L
    assert L.RECAL == C.recal_session()["kind"] and L.RECAL in L.VARIANT.custom
    ck = L.VARIANT.custom[L.RECAL]
    assert ck.driver == "scripts/stages/stage-1/multi_operator_initialization/recal_driver.py"
    assert ck.relay_need_bytes == 0 and ck.disk_gb == C.recal_session()["container_disk_gb"]
    assert L.VARIANT.issue_checks[L.RECAL] is L.recal_ready
    assert C.rel(C.ROBUST_DESIGN) in L.VARIANT.identity_files
    cond = L.recal_conditions(C.REPO)
    assert cond["robust_exclusion_sha256"] == C.sha256_file(C.REPO / C.rel(C.ROBUST_EXCLUSION))
    #: round 1's formal plan and its coefficient are never what the recalibration's readiness reads
    r = L.recal_ready(None, {}, dev=None)
    assert not any("formal" in p or "frozen coefficient" in p for p in r["problems"]), r["problems"]


def test_the_completion_needs_every_registered_batch_under_the_reports_identity(tmp_path):
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import prep_driver as PD
    steps = [int(b["step"]) for b in PD.mos_diagnostic()["batches"]["block_indices"]]
    ident = {"x": 1}
    C.write_json(tmp_path / "report.json", {"status": "COMPLETE", "run_id": "r2", "attempt_chain": ["r1"],
                                            "identity": ident})
    for i, s in enumerate(steps):
        C.write_json(RD.step_path(tmp_path, s), {"schema": RD.STEP_SCHEMA, "identity": ident,
                                                             "run_id": "r1" if i % 2 else "r2"})
    assert L.recal_completion(tmp_path) == {}
    C.write_json(RD.step_path(tmp_path, steps[3]), {"schema": RD.STEP_SCHEMA, "identity": {"x": 2},
                                                                "run_id": "r2"})
    assert list(L.recal_completion(tmp_path)) == [f"batch:{steps[3]}"]


def test_the_driver_contract_refuses_an_empty_hybrid_set_and_a_stale_analysis(monkeypatch):
    monkeypatch.setattr(RC, "check", lambda root=C.REPO: ["stale"])
    with pytest.raises(RD.DriverError, match="stale"):
        RD.contract()
    monkeypatch.setattr(RC, "check", lambda root=C.REPO: [])
    monkeypatch.setattr(RD, "frozen", lambda root=C.REPO: {"sets": {"hybrid": {"excluded_terms": {}}},
                                                           "rule_sha256": "r"})
    with pytest.raises(RD.DriverError, match="excludes nothing"):
        RD.contract()


def test_the_quote_is_measured_parts_times_the_bound_plus_the_fetch_floor():
    t = RA.terms()
    m = t["parts_minutes_measured"]["minutes"]
    expected = round(sum(v for k, v in m.items() if k != "setup"), 1)
    assert t["driver_minutes_expected"] == expected
    assert t["driver_minutes"] == round(1.5 * expected + t["init_fetch_bound"]["minutes"], 1)
    assert t["cap"]["all_in_usd"] > t["expected_usd"] > 0 and t["gpus"] == 1
    prop = RA.proposal({"terms": t, "funding": {"need_usd": 0}, "hardware": "h"})
    assert prop["kind"] == "moi_recal" and prop["authorizes"].startswith("nothing")
    assert prop["per_session_hard_cap_usd"] == t["cap"]["all_in_usd"]
