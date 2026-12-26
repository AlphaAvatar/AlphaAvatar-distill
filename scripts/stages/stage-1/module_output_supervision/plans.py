#!/usr/bin/env python3
"""MOS's training plan ($0): the EXPECTED plan while the coefficient is not frozen, its leaf-by-leaf difference from
FAA's Q24 plan with every differing leaf classified, and the formal plan's derivation and check once the coefficient
is frozen.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/module_output_supervision/plans.py {write-expected | check-expected | formal [--write] |
                                                                   formal-check | review [--write] | check-review}

The plan is DMR1's own derivation (`depth_merge.plan.derive`) from FAA's Q24 unit (``training.source_plan``) with the
SAME init record (FAA's adopted Q24 record, bound by sha256). Expected: ``loss.module_output.weight`` null and the
coefficient binding null (``status: EXPECTED``); the trainer refuses a null weight and the issue reads only the formal
plan at ``plans/training_plan_mos_q24.json``, which derives only from the frozen coefficient record
(``configs/stages/stage-1/module_output_supervision/coefficient.json``, `diagnostic.py freeze`).

A REVIEW plan (``plans/review/training_plan_mos_q24.json``, `review`) is the expected plan with the coefficient the
rule revision PROPOSES (``results/mos_diagnostic_r1.json``) in the three leaves a formal plan may change (`FROZEN`)
and nothing else: what the formal plan would be after a freeze at that value, for the maintainer's review. It is not
the formal plan, the issue never reads it, and it derives only while the coefficient is NOT frozen.

Every leaf that differs from FAA's Q24 plan is classified as one of: the added auxiliary objective, the diagnostic it
needs, its execution implementation, or the run's identity. A leaf of none of these is ``NOT ALLOWED`` and the check
refuses (the maintainer's brief: every change falls into one of the four).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.module_output_supervision import common as C  # noqa: E402

DIFF = "mos_plan_diff.json"
REVIEW_DIFF = "mos_plan_diff_review.json"
FORMAL_DIFF = "mos_plan_diff_formal.json"
AUX, DIAG, EXEC, RUN = "auxiliary_objective", "diagnostic", "execution_implementation", "run_identity"
#: leaf prefix of the UNIT -> (category, why it may differ from FAA's Q24 unit)
UNIT_REASONS = {
    "unit": (RUN, "the unit name (arm + seed)"),
    "arm": (RUN, "the arm name"),
    "config.run_name": (RUN, "the run name (derived from the unit name)"),
    "config.student_path": (RUN, "the pod path the SAME init bytes are placed at (this study's pod root); the init's "
                                 "identity -- lineage.initialization, initialization.* -- is unchanged"),
    "config.out_dir": (RUN, "the unit's training directory on the pod"),
    "config.loss.module_output": (AUX, "the added module-output term (loss.module_output: points, layer map, rows, "
                                       "error, combine, weight)"),
}
#: leaf prefix of the PLAN (outside its units) -> (category, why)
PLAN_REASONS = {
    "study_id": (RUN, "the study"),
    "arm": (RUN, "the arm name"),
    "status": (AUX, "EXPECTED while the coefficient is not frozen"),
    "derived_from": (RUN, "the source plan (FAA's Q24 plan itself)"),
    "design_sha256": (RUN, "this study's design"),
    "unit_order": (RUN, "the arm's one unit"),
    "pod_root": (RUN, "the output path on the pod"),
    "relay_prefix_root": (RUN, "the output path on the relay"),
    "derivation_checks": (RUN, "derived: this derivation's own comparison"),
    "execution": (EXEC, "the same trainer environment (expandable segments) from this study's own execution file"),
    "coefficient": (AUX, "the coefficient's binding: the frozen record's path, sha256 and value (null while EXPECTED)"),
    "units": (RUN, "units are compared leaf by leaf (UNIT_REASONS)"),
}
#: the plan-level fields that must equal FAA's Q24 plan's
PLAN_EQUAL = ("schema", "seed_order", "units_dir", "durability", "evaluation_protocol", "checkpoint_policy",
              "init_record", "seed_policy")
#: the leaves a FORMAL plan may differ from its EXPECTED plan in: the coefficient alone
FROZEN = ("status", "coefficient", "units.0.config.loss.module_output.weight")


def expected_path() -> Path:
    return C.EXPECTED_PLANS / f"training_plan_{C.arm()}.json"


def formal_path() -> Path:
    from stages.depth_merge import plan as PL
    return PL.out_path(C.arm())


def review_path() -> Path:
    return C.REVIEW_PLANS / f"training_plan_{C.arm()}.json"


def init_problems(rec: dict, rec_path: str, root: Path = REPO) -> list[str]:
    """The init record a MOS plan may bind: FAA's adopted Q24 record, its pinned bytes, legal as FAA checks it."""
    from stages.ffn_attention_allocation import inits as FAAI
    s = C.source(root)
    bad = []
    if rec_path != s["init_record"]:
        bad.append(f"is not FAA's Q24 init record ({s['init_record']})")
    elif C.sha256_file(Path(root) / rec_path) != s["init_record_sha256"]:
        bad.append("is not the pinned bytes of FAA's Q24 init record")
    sha = (rec.get("checkpoint") or {}).get("files_sha256", {}).get("model.safetensors")
    if sha != s["init_model_safetensors_sha256"]:
        bad.append(f"binds model.safetensors {str(sha)[:12]}, not the untrained Q24 "
                   f"{s['init_model_safetensors_sha256'][:12]}")
    return bad + list(FAAI.record_problems(s["arm"], rec, root))


def expected(root: Path = REPO) -> dict:
    from stages.depth_merge import plan as PL
    return PL.derive(C.arm(root), Path(root) / C.source(root)["init_record"], root, expected=True)


def formal(root: Path = REPO) -> dict:
    """The formal plan: refused unless the coefficient is frozen (`depth_merge.plan.arm_module_output`)."""
    from stages.depth_merge import plan as PL
    return PL.derive(C.arm(root), Path(root) / C.source(root)["init_record"], root)


def _flat(o, prefix: str = "") -> dict:
    if isinstance(o, dict) and o:
        out = {}
        for k, v in o.items():
            out.update(_flat(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    if isinstance(o, list) and o and all(isinstance(x, dict) for x in o):
        out = {}
        for i, v in enumerate(o):
            out.update(_flat(v, f"{prefix}.{i}"))
        return out
    return {prefix: o}


def _reason(leaf: str, table: dict):
    return next((r for k, r in table.items() if leaf == k or leaf.startswith(k + ".")), None)


def plan_diff(doc: dict, root: Path = REPO) -> dict:
    """``doc`` (the expected or the formal plan) against FAA's Q24 plan and unit, leaf by leaf, each differing leaf
    with its category."""
    sp, su = C.source_plan(root), C.source_unit(root)
    u = doc["units"][0]
    a, b = _flat(su), _flat(u)
    unit_rows = []
    for k in sorted(set(a) | set(b)):
        if a.get(k, "<absent>") == b.get(k, "<absent>"):
            continue
        r = _reason(k, UNIT_REASONS)
        unit_rows.append({"leaf": f"units.0.{k}", "faa_q24": a.get(k, "<absent>"), "this": b.get(k, "<absent>"),
                          "category": r[0] if r else "NOT ALLOWED", "reason": r[1] if r else "NOT ALLOWED"})
    pa, pb = _flat({k: v for k, v in sp.items() if k != "units"}), _flat({k: v for k, v in doc.items() if k != "units"})
    plan_rows = []
    for k in sorted(set(pa) | set(pb)):
        if pa.get(k, "<absent>") == pb.get(k, "<absent>"):
            continue
        r = _reason(k, PLAN_REASONS)
        plan_rows.append({"leaf": k, "faa_q24": pa.get(k, "<absent>"), "this": pb.get(k, "<absent>"),
                          "category": r[0] if r else "NOT ALLOWED", "reason": r[1] if r else "NOT ALLOWED"})
    equal = {k: sp.get(k) == doc.get(k) for k in PLAN_EQUAL}
    same = {"effective_schedule": su["effective_schedule"] == u["effective_schedule"],
            "evaluations": su["evaluations"] == u["evaluations"], "kind": su["kind"] == u["kind"],
            "seed": su["seed"] == u["seed"], "initialization": su["initialization"] == u["initialization"],
            "lineage": su["config"]["lineage"] == u["config"]["lineage"],
            "config_outside_declared": {k: su["config"][k] == u["config"][k] for k in su["config"]
                                        if k not in ("run_name", "student_path", "out_dir", "loss")},
            "loss_outside_module_output": {k: su["config"]["loss"][k] == u["config"]["loss"].get(k)
                                           for k in su["config"]["loss"]}}
    rows = unit_rows + plan_rows
    by_cat = {c: [r["leaf"] for r in rows if r["category"] == c] for c in (AUX, DIAG, EXEC, RUN)}
    not_allowed = ([r["leaf"] for r in rows if r["category"] == "NOT ALLOWED"]
                   + [k for k, v in equal.items() if not v]
                   + [k for k in ("effective_schedule", "evaluations", "kind", "seed", "initialization", "lineage")
                      if not same[k]]
                   + [f"config.{k}" for k, v in same["config_outside_declared"].items() if not v]
                   + [f"config.loss.{k}" for k, v in same["loss_outside_module_output"].items() if not v])
    return {"arm": doc["arm"], "unit": u["unit"], "source_unit": su["unit"],
            "source_plan": {"path": C.source(root)["training_plan"],
                            "sha256": C.sha256_file(C.source_path("training_plan", root))},
            "leaves_compared": len(set(a) | set(b)) + len(set(pa) | set(pb)), "differing": rows,
            "by_category": by_cat, "plan_fields_equal": equal, "same_as_faa_q24": same,
            "not_allowed": not_allowed, "ok": not not_allowed}


def write_expected(root: Path = REPO) -> dict:
    from stages.depth_merge import plan as PL
    doc = expected(root)
    p = expected_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(PL.render(doc))
    d = plan_diff(doc, root)
    out = {"schema": "aadistill.stage1.module_output_supervision.plan_diff/v1", "plans": "expected",
           "rule": "every leaf that differs from FAA's Q24 unit and plan is the added auxiliary objective, the "
                   "diagnostic it needs, its execution implementation or the run's identity; the formal plan must "
                   "later differ from this one in the coefficient alone (plans.py formal-check)",
           "categories": {AUX: "the added term and its coefficient", DIAG: "a diagnostic the term needs inside the "
                          "training run (none: the coefficient diagnostic is its own session, no gradient monitor in "
                          "the training)", EXEC: "how the same arithmetic is executed (allocator)",
                          RUN: "names and paths of this run"},
           **d}
    C.write_json(C.RESULTS / DIFF, out)
    return out


def check_expected(root: Path = REPO) -> list[str]:
    """The committed expected plan is its derivation and classified. Once the coefficient is frozen the expected plan
    no longer derives (the formal plan does): a refusal, never a crash of the check that reads it."""
    from stages.depth_merge import plan as PL
    p = expected_path()
    try:
        derived = PL.render(expected(root))
    except PL.PlanError as exc:
        return [f"the expected plan no longer derives: {exc}"]
    if not p.is_file() or p.read_text() != derived:
        return [f"{C.rel(p)} is not the derivation"]
    d = plan_diff(json.loads(p.read_text()), root)
    return [] if d["ok"] else [f"leaves outside the declared changes: {d['not_allowed']}"]


def review(root: Path = REPO) -> dict:
    """The review plan (module docstring): refused unless the committed revised analysis gives the revision's
    proposed value; the expected plan's derivation refuses it once the coefficient is frozen."""
    import copy
    from stages.module_output_supervision import diagnostic as G
    p = Path(root) / C.rel(C.RESULTS / G.R1_RESULT)
    if not p.is_file():
        raise C.MOSError(f"no {C.rel(C.RESULTS / G.R1_RESULT)}: diagnostic.py revise --write first")
    c = C.read_json(p)["coefficient"]
    if c.get("value") is None or not c.get("agrees_with_proposal"):
        raise C.MOSError(f"the revised analysis gives {c.get('value')!r}, not the revision's proposal")
    lam = float(c["value"])
    doc = copy.deepcopy(expected(root))
    doc["status"] = (f"REVIEW: the expected plan with the PROPOSED coefficient {lam} (rule revision r1) in the "
                     "coefficient's leaves; NOT FROZEN, not the formal plan, never issued")
    doc["coefficient"] = {**doc["coefficient"], "weight": lam, "status": "PROPOSED (rule revision r1): not frozen",
                          "proposal": {"path": C.rel(C.RESULTS / G.R1_RESULT), "sha256": C.sha256_file(p)}}
    doc["units"][0]["config"]["loss"]["module_output"]["weight"] = lam
    return doc


def _moved(a: dict, b: dict) -> list[dict]:
    fa, fb = _flat(a), _flat(b)
    return [{"leaf": k, "expected": fa.get(k, "<absent>"), "review": fb.get(k, "<absent>"),
             "in_frozen_leaves": any(k == x or k.startswith(x + ".") for x in FROZEN)}
            for k in sorted(set(fa) | set(fb)) if fa.get(k, "<absent>") != fb.get(k, "<absent>")]


def write_review(root: Path = REPO) -> dict:
    """The review plan and ``results/mos_plan_diff_review.json``: every leaf it differs from the expected plan in
    (each inside `FROZEN`), every leaf it differs from FAA's Q24 unit and plan (classified, `plan_diff`), the items
    still owed before a freeze, and the formal plan's refusal now."""
    from stages.depth_merge import plan as PL
    from stages.module_output_supervision import diagnostic as G
    doc = review(root)
    p = review_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(PL.render(doc))
    r1 = C.read_json(Path(root) / C.rel(C.RESULTS / G.R1_RESULT))
    rv = G.revision(root) or {}
    moved = _moved(json.loads(expected_path().read_text()), doc)
    out = {"schema": "aadistill.stage1.module_output_supervision.plan_diff_review/v1", "plans": "review",
           "review_plan": {"path": C.rel(p), "sha256": C.sha256_file(p)},
           "expected_plan": {"path": C.rel(expected_path()), "sha256": C.sha256_file(expected_path())},
           "proposed_weight": doc["units"][0]["config"]["loss"]["module_output"]["weight"],
           "versus_expected": {"leaves": moved, "only_frozen_leaves": all(m["in_frozen_leaves"] for m in moved)},
           "versus_faa_q24": plan_diff(doc, root),
           "pending_before_freeze": {"requires": rv.get("freeze_requires"), "open_items": r1["open_items"]},
           "formal_plan_now": formal_problems(root),
           "authorizes": "nothing: the issue reads only the formal plan, which derives only from a frozen coefficient"}
    C.write_json(C.RESULTS / REVIEW_DIFF, out)
    return out


def check_review(root: Path = REPO) -> list[str]:
    from stages.depth_merge import plan as PL
    p = review_path()
    if not p.is_file() or p.read_text() != PL.render(review(root)):
        return [f"{C.rel(p)} is not the derivation"]
    moved = _moved(json.loads(expected_path().read_text()), json.loads(p.read_text()))
    bad = [m["leaf"] for m in moved if not m["in_frozen_leaves"]]
    return [f"the review plan differs from the expected plan outside the coefficient: {bad}"] if bad else []


def formal_diff(root: Path = REPO) -> dict:
    """The committed formal plan against FAA's Q24 plan and unit (classified, `plan_diff`) and against the expected
    plan (every leaf it moved, each inside `FROZEN`), with the frozen coefficient it binds."""
    f = formal_path()
    doc = json.loads(f.read_text())
    moved = _moved(json.loads(expected_path().read_text()), doc)
    return {"schema": "aadistill.stage1.module_output_supervision.plan_diff_formal/v1", "plans": "formal",
            "formal_plan": {"path": C.rel(f), "sha256": C.sha256_file(f)},
            "expected_plan": {"path": C.rel(expected_path()), "sha256": C.sha256_file(expected_path())},
            "coefficient": {"path": C.rel(C.COEFFICIENT), "sha256": C.sha256_file(Path(root) / C.rel(C.COEFFICIENT)),
                            "weight": doc["units"][0]["config"]["loss"]["module_output"]["weight"]},
            "versus_expected": {"leaves": [{**m, "formal": m.pop("review")} for m in moved],
                                "only_frozen_leaves": all(m["in_frozen_leaves"] for m in moved)},
            "versus_faa_q24": plan_diff(doc, root),
            "authorizes": "nothing: the training's issue reads this plan; its grant decides"}


def formal_problems(root: Path = REPO) -> list[str]:
    """The formal plan exists, is the derivation from the frozen coefficient, differs from the expected plan in the
    coefficient alone and binds a frozen positive weight."""
    from stages.depth_merge import plan as PL
    from stages.module_output_supervision import diagnostic as G
    f, e = formal_path(), expected_path()
    if C.frozen_coefficient(root) is None:
        return [f"the coefficient is not frozen ({C.rel(C.COEFFICIENT)} does not exist): no formal plan"]
    stand = G.coefficient_problems(root)
    if stand:
        return [f"the frozen coefficient does not stand on its diagnostic: {stand}"]
    if not f.is_file():
        return [f"{C.rel(f)} does not exist: plans.py formal --write"]
    try:
        derived = PL.render(formal(root))
    except Exception as exc:                                    # noqa: BLE001
        return [f"the formal plan does not derive: {exc}"]
    bad = [] if f.read_text() == derived else [f"{C.rel(f)} is not the derivation"]
    doc, exp = json.loads(f.read_text()), json.loads(e.read_text())
    a, b = _flat(exp), _flat(doc)
    moved = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))
    outside = [k for k in moved if not any(k == x or k.startswith(x + ".") for x in FROZEN)]
    if outside:
        bad.append(f"the formal plan differs from the expected plan outside the coefficient: {outside}")
    w = doc["units"][0]["config"]["loss"].get("module_output", {}).get("weight")
    if not isinstance(w, (int, float)) or not w > 0 or doc.get("status"):
        bad.append(f"the formal plan binds weight {w!r} / status {doc.get('status')!r}")
    if not plan_diff(doc, root)["ok"]:
        bad.append("the formal plan has leaves outside the declared changes")
    d = Path(root) / C.rel(C.RESULTS / FORMAL_DIFF)
    if not d.is_file() or json.loads(d.read_text()) != json.loads(json.dumps(formal_diff(root), default=str)):
        bad.append(f"{C.rel(C.RESULTS / FORMAL_DIFF)} is not the formal plan's derived difference: plans.py formal --write")
    return bad


def main(argv=None) -> int:
    from stages.depth_merge import plan as PL
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("write-expected", "check-expected", "formal", "formal-check", "review",
                                    "check-review"))
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "write-expected":
        d = write_expected()
        print(f"wrote {C.rel(expected_path())} and results/{DIFF}: ok={d['ok']}; by category "
              f"{ {k: len(v) for k, v in d['by_category'].items()} }")
        return 0 if d["ok"] else 1
    if a.cmd == "check-expected":
        bad = check_expected()
        print("the expected plan is the derivation" if not bad else f"REFUSED: {bad}")
        return 0 if not bad else 1
    if a.cmd == "review":
        if not a.write:
            review()
            print(f"derived {C.rel(review_path())}")
            return 0
        d = write_review()
        print(f"wrote {C.rel(review_path())} and results/{REVIEW_DIFF}: only the coefficient's leaves moved "
              f"{d['versus_expected']['only_frozen_leaves']}; classified ok {d['versus_faa_q24']['ok']}")
        return 0 if d["versus_expected"]["only_frozen_leaves"] and d["versus_faa_q24"]["ok"] else 1
    if a.cmd == "check-review":
        bad = check_review()
        print("the review plan is the derivation" if not bad else f"REFUSED: {bad}")
        return 0 if not bad else 1
    if a.cmd == "formal":
        doc = formal()                                           #: refuses while the coefficient is not frozen
        if a.write:
            formal_path().write_text(PL.render(doc))
            d = formal_diff()
            C.write_json(C.RESULTS / FORMAL_DIFF, d)
            print(f"wrote results/{FORMAL_DIFF}: only the coefficient's leaves moved "
                  f"{d['versus_expected']['only_frozen_leaves']}; classified ok {d['versus_faa_q24']['ok']}")
        print(f"{'wrote' if a.write else 'derived'} {C.rel(formal_path())}")
        return 0
    bad = formal_problems()
    print("the formal plan is the frozen coefficient's derivation" if not bad else f"REFUSED: {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
