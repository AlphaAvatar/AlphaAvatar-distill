#!/usr/bin/env python3
"""MOI round 2's per-arm exclusion set and coefficient ($0, dev box): the registered robust MOS rules applied to the
eight batch records an arm's calibration session sealed, frozen once per arm, and re-derived whenever a plan or
launch reads them.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/round2_calibration.py \\
        {adopt --run-id <moi_r2_prep run> | analyze --arm <arm> --evidence <dir>
         | freeze --arm <arm> --evidence <dir> --run-id <run> | check --arm <arm>}

The rules are round 1's, unchanged (``robust_calibration.json``: ``outlier_rule`` and ``lambda_rule``, read through
`robust_calibration.rule` and `aadistill.training.module_outliers`), applied to each arm's OWN untrained init:

1. **Outliers** -- from the FULL-term records (``calibration/full/step_<n>.json``: MOS's gradient passes with every
   term built): per batch and point the term errors ``e_(p,l) = module_by_term[l:p] / module_total`` of the whole-term
   pass (`robust_calibration.term_errors`, its consistency checks included); the persistent upper outliers per point.
2. **Coefficient** -- with no persistent outlier the robust term IS the full term: ``rho_b`` from the full records'
   gradients (``sqrt(xx) / sqrt(bb)``), measured once. Otherwise from the ROBUST records
   (``calibration/robust/step_<n>.json``: the same passes with the excluded terms not built), which must declare
   exactly the set step 1 derives. ``lambda = round_2sf(0.25 / median_b rho_b)``.
0. **Adopt** (``adopt``, $0 after the prep session's closeout): the session's secured evidence (its closeout's
   ``scr``/store/out) complete (`r2_prep_driver.completion_problems`); each candidate's init record, with its smoke
   record embedded, copied to ``logs/.../inits/<arm>/init_record.json`` (never replaced) and the session's reading per
   candidate (its outliers, lambda and engineering completeness) to ``results/moi_round2_calibration.json``.
3. **Freeze** (``configs/.../round2/coefficient_<arm>.json``, refused if it exists): the set and the weight, bound to
   the rule's identity, the records' sha256, the arm's design and structure; ``check`` re-derives it from the bound
   records. No value is ever written before the records exist: until then the arm's exclusion and coefficient are
   UNDETERMINED (its design and expected plan carry null).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from aadistill.training import module_outliers as MOUT  # noqa: E402
from stages.multi_operator_initialization import common as C  # noqa: E402
from stages.multi_operator_initialization import robust_calibration as RCAL  # noqa: E402

RESULT = C.RESULTS / "moi_round2_calibration.json"
RESULT_SCHEMA = "aadistill.stage1.multi_operator_initialization.round2_calibration/v1"
POINTS = RCAL.POINTS
TARGET_RATIO = RCAL.TARGET_RATIO
N_BATCHES = 8


def records(evidence: Path, arm: str, kind: str) -> list[dict]:
    """The arm's sealed ``kind`` (full / robust) batch records in step order, each with its sha256."""
    d = Path(evidence) / arm / "calibration" / kind
    out = []
    for p in sorted(d.glob("step_*.json")) if d.is_dir() else []:
        out.append({"path": C.rel(p, Path(evidence)), "sha256": C.sha256_file(p), "doc": C.read_json(p)})
    out.sort(key=lambda r: int(r["doc"]["step"]))
    return out


def _rho(doc: dict) -> float | None:
    w = (doc.get("gram") or {}).get("whole") or {}
    xx, bb = w.get("xx"), w.get("bb")
    if not isinstance(xx, (int, float)) or not isinstance(bb, (int, float)) or bb <= 0 or xx < 0:
        return None
    return math.sqrt(xx) / math.sqrt(bb)


def _declared(doc: dict) -> dict:
    """The excluded terms a robust record was measured with (its layout's ``excluded_terms``), as sorted lists."""
    ex = ((doc.get("layout") or {}).get("excluded_terms")) or {}
    return {p: sorted(int(x) for x in v) for p, v in ex.items() if v}


def analyze_arm(arm: str, evidence: Path, root: Path = C.REPO) -> dict:
    """Steps 1-2 (module docstring) on the arm's records; ``problems`` names anything that keeps it from a value."""
    r = RCAL.rule(root)
    full = records(evidence, arm, "full")
    out = {"arm": arm, "rule": r, "rule_sha256": MOUT.rule_identity(r),
           "records": {"full": {x["path"]: x["sha256"] for x in full}}, "problems": []}
    if len(full) != N_BATCHES:
        out["problems"].append(f"{len(full)} full-term records, not {N_BATCHES}")
        return out
    errs = []
    for x in full:
        e, b = RCAL.term_errors(x["doc"])
        out["problems"] += b
        errs.append(e)
    if out["problems"]:
        return out
    det = {p: MOUT.persistent_upper_outliers([e[p] for e in errs], r) for p in POINTS}
    excluded = {p: sorted(int(x) for x in det[p]["persistent"]) for p in POINTS}
    out.update(steps=[int(x["doc"]["step"]) for x in full], positions={p: len(errs[0][p]) for p in POINTS},
               counts={p: {str(l): c for l, c in det[p]["counts"].items() if c} for p in POINTS},
               persistent=excluded, retained_counts={p: len(det[p]["retained"]) for p in POINTS},
               scalar=[RCAL.scalar(e, excluded) for e in errs])
    any_ex = any(excluded.values())
    out["robust_equals_full"] = not any_ex
    if not any_ex:
        rho = [_rho(x["doc"]) for x in full]
        source = "full"
    else:
        rob = records(evidence, arm, "robust")
        out["records"]["robust"] = {x["path"]: x["sha256"] for x in rob}
        if len(rob) != N_BATCHES:
            out["problems"].append(f"{len(rob)} robust records, not {N_BATCHES} (the set excludes terms: a real "
                                   "backward of the robust objective is required)")
            return out
        if [int(x["doc"]["step"]) for x in rob] != out["steps"]:
            out["problems"].append("the robust records are not the full records' batches")
        want = {p: v for p, v in excluded.items() if v}
        for x in rob:
            if _declared(x["doc"]) != want:
                out["problems"].append(f"{x['path']} was measured excluding {_declared(x['doc'])}, the rule derives "
                                       f"{want}")
        rho = [_rho(x["doc"]) for x in rob]
        source = "robust"
    if any(v is None for v in rho):
        out["problems"].append(f"a {source} record has no valid gradient ratio")
    if out["problems"]:
        return out
    raw = TARGET_RATIO / statistics.median(rho)
    out["rho"] = {"source": source, "per_batch": rho, "median": statistics.median(rho), "min": min(rho),
                  "max": max(rho)}
    out["lambda"] = {"raw": raw, "value": RCAL.round_sig(raw),
                     "rule": "round_2sf(0.25 / median_b rho_b) (robust_calibration.json :: lambda_rule)"}
    return out


def _bound(arm: str, root: Path) -> dict:
    from stages.multi_operator_initialization import round2 as R2
    from stages.multi_operator_initialization import round2_structure as R2S
    return {"design": {"path": C.rel(R2.design_path(arm)), "sha256_at_freeze": C.sha256_file(Path(root) / C.rel(
                R2.design_path(arm)))},
            "structure": {"path": C.rel(R2S.structure_path()),
                          "sha256": C.sha256_file(Path(root) / C.rel(R2S.structure_path()))},
            "calibration_design": {"path": C.rel(RCAL.DESIGN), "sha256": C.sha256_file(Path(root) / C.rel(RCAL.DESIGN))}}


def freeze(arm: str, evidence: Path, run_id: str, root: Path = C.REPO) -> dict:
    """Step 3: the arm's record written once (refused if it exists or the analysis has a problem)."""
    from stages.multi_operator_initialization import round2 as R2
    p = Path(root) / C.rel(R2.coefficient_path(arm))
    if p.exists():
        raise C.MOIError(f"{C.rel(p)} exists: a frozen record is never replaced")
    a = analyze_arm(arm, evidence, root)
    if a["problems"]:
        raise C.MOIError(f"{arm}: not freezable: {a['problems'][:4]}")
    ex = {k: v for k, v in a["persistent"].items() if v} or None
    doc = {"schema": R2.COEFFICIENT_SCHEMA, "status": "FROZEN", "arm": arm, "run_id": run_id,
           "frozen_utc": C.utc(), "by": "the registered rules (round2.json :: objective), no discretion",
           "excluded_terms": ex, "weight": a["lambda"]["value"], "lambda": a["lambda"], "rho": a["rho"],
           "persistent": a["persistent"], "counts": a["counts"], "rule": a["rule"], "rule_sha256": a["rule_sha256"],
           "evidence": str(evidence), "records": a["records"], "bound": _bound(arm, root),
           "role": "the arm's training objective for all 9,701 steps: 0.25 CE + KD + weight x L_MOS^robust over the "
                   "terms not excluded; the excluded terms diagnosed without gradient"}
    C.write_json(p, doc)
    return doc


def evidence_of(run_id: str, root: Path = C.REPO) -> Path:
    """A COMPLETE moi_r2_prep session's secured evidence on the dev box (its closeout's ``scr``/store/out)."""
    p = Path(root) / C.rel(C.LOGS / "runs" / run_id / "closeout" / "session_completion.json")
    if not p.is_file():
        raise C.MOIError(f"{run_id} has no closeout session_completion.json")
    doc = C.read_json(p)
    if doc.get("kind") != "moi_r2_prep" or doc.get("status") != "COMPLETE":
        raise C.MOIError(f"{run_id} is a {doc.get('kind')!r} session closed {doc.get('status')!r}, not a COMPLETE "
                         "moi_r2_prep")
    return Path(doc["scr"]) / "store" / "out"


def adopt(run_id: str, root: Path = C.REPO, evidence: Path | None = None) -> dict:
    """Step 0 (module docstring): never replaces an adopted record; refused unless the session is complete."""
    from stages.multi_operator_initialization import r2_prep_driver as D
    from stages.multi_operator_initialization import round2 as R2
    out = Path(evidence) if evidence is not None else evidence_of(run_id, root)
    bad = D.completion_problems(out, root)
    if bad:
        raise C.MOIError(f"{run_id}: the session's evidence is not complete: {dict(list(bad.items())[:4])}")
    rep = C.read_json(out / "report.json")
    arms = {}
    for arm in R2.arm_names(root):
        rec = C.read_json(out / arm / "init_record.json")
        rec["vllm_smoke"] = C.read_json(out / arm / "checks" / "vllm_smoke.json")
        dest = Path(root) / C.rel(R2.adopted_path(arm))
        if dest.exists():
            if C.read_json(dest) != rec:
                raise C.MOIError(f"{C.rel(dest)} exists with other content: an adopted record is never replaced")
        else:
            bad = R2.record_problems(arm, rec, root)
            if bad:
                raise C.MOIError(f"{arm}: the record is not legal: {bad}")
            C.write_json(dest, rec)
        a = analyze_arm(arm, out, root)
        eng = C.read_json(out / arm / "calibration" / "engineering.json")
        arms[arm] = {"init_record": {"path": C.rel(dest), "sha256": C.sha256_file(dest)},
                     "persistent": a.get("persistent"), "lambda": (a.get("lambda") or {}).get("value"),
                     "rho": a.get("rho"), "problems": a["problems"],
                     "engineering": {k: {"status": v["status"], "steps": len(v["steps"]),
                                         "median_step_seconds": (sorted(float(x["seconds"]) for x in v["steps"])[
                                             len(v["steps"]) // 2] if v["steps"] else None),
                                         "peak_allocated_gib": v.get("peak_allocated_gib"),
                                         "peak_reserved_gib": v.get("peak_reserved_gib")}
                                     for k, v in eng["cases"].items()},
                     "engineering_problems": list(eng.get("problems") or [])}
    doc = {"schema": RESULT_SCHEMA, "run_id": run_id, "attempt_chain": rep.get("attempt_chain") or [],
           "evidence": str(out), "computed_utc": C.utc(), "arms": arms,
           "next": "round2_calibration.py freeze --arm <arm> --evidence <evidence> --run-id <run> per candidate, then "
                   "round2.py formal --arm <arm>", "authorizes": "nothing"}
    C.write_json(Path(root) / C.rel(RESULT), doc)
    return doc


def standing_problems(rec: dict, root: Path = C.REPO) -> list[str]:
    """A frozen record stands when its bound records still hash to what it froze and re-derive its set and weight."""
    ev = Path(rec.get("evidence") or "")
    if not ev.is_dir():
        return [f"the frozen record's evidence {ev} is not on this machine: its records cannot be re-derived"]
    a = analyze_arm(rec["arm"], ev, root)
    bad = list(a["problems"])
    if a.get("records") != rec.get("records"):
        bad.append("the evidence's records are not the ones the record froze")
    if a.get("rule_sha256") != rec.get("rule_sha256"):
        bad.append("the outlier rule changed since the freeze")
    ex = {k: v for k, v in (a.get("persistent") or {}).items() if v} or None
    if ex != rec.get("excluded_terms") or (a.get("lambda") or {}).get("value") != rec.get("weight"):
        bad.append("the records re-derive another set or weight than the frozen one")
    st = rec.get("bound", {}).get("structure", {})
    if st.get("sha256") != C.sha256_file(Path(root) / st.get("path", "")):
        bad.append("the round-2 structure changed since the freeze")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("adopt", "analyze", "freeze", "check"))
    ap.add_argument("--arm", default=None)
    ap.add_argument("--evidence", default=None)
    ap.add_argument("--run-id", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "adopt":
        if not a.run_id:
            ap.error("adopt needs --run-id")
        d = adopt(a.run_id, evidence=Path(a.evidence) if a.evidence else None)
        print(json.dumps({k: {x: v[x] for x in ("persistent", "lambda", "engineering_problems")}
                          for k, v in d["arms"].items()}, indent=1, default=str))
        return 0
    if not a.arm:
        ap.error(f"{a.cmd} needs --arm")
    if a.cmd == "analyze":
        print(json.dumps(analyze_arm(a.arm, Path(a.evidence)), indent=1, default=str)[:20000])
        return 0
    if a.cmd == "freeze":
        if not (a.evidence and a.run_id):
            ap.error("freeze needs --evidence and --run-id")
        d = freeze(a.arm, Path(a.evidence), a.run_id)
        print(f"FROZEN {a.arm}: excluded {d['excluded_terms']}, weight {d['weight']}")
        return 0
    from stages.multi_operator_initialization import round2 as R2
    p = C.REPO / C.rel(R2.coefficient_path(a.arm))
    if not p.is_file():
        print(f"UNDETERMINED: {C.rel(p)} does not exist")
        return 1
    bad = standing_problems(C.read_json(p))
    print("REFUSED: " + "; ".join(bad) if bad else "the frozen record stands")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
