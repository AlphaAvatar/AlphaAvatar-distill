#!/usr/bin/env python3
"""Robust MOS Calibration's records ($0, dev box): the frozen outlier rule (``robust_calibration.json``) applied to
the SEALED eight-batch calibration records of Q24 + MOS and of the hybrid, the persistent outlier sets frozen once,
and Q24's coefficient re-derived from its sealed gradients when its robust objective is its original one.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/robust_calibration.py \\
        {analyze [--write] | freeze --decision "<text>" | check}

* ``analyze``: each model's sealed records read and re-hashed against the record that sealed them (the hybrid's
  ``results/moi_calibration.json``, Q24's ``module_output_supervision/coefficient.json``); per batch and point the
  term errors ``e_(p,l) = module_by_term[l:p] / module_total`` of the whole-term ("aux") pass -- cross-checked
  against the split passes' and against the pass's own ``module_sum`` -- read by the rule
  (`aadistill.training.module_outliers`); the persistent sets; the scalar MOS before and after the exclusion per batch
  (attention, FFN, joint) and the excluded terms' share; for a model whose sets are empty, the coefficient from its
  sealed gradients (``rho_b = sqrt(xx) / sqrt(bb)``, ``round_2sf(0.25 / median)``). ``--write`` writes
  ``results/moi_robust_outliers.json`` (a derived record; the sealed records are never touched).
* ``freeze``: ``configs/stages/stage-1/multi_operator_initialization/robust_exclusion.json`` written ONCE from that
  analysis (refused if it exists): the sets every later gradient pass excludes, bound to the rule's sha256, the
  analysis's sha256 and every source record's sha256.
* ``check``: the frozen sets are the analysis's and the analysis is this tree's re-derivation.

Nothing here reads a position by its index or a model by its name: the rule decides, the models are the records'.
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

SCHEMA = "aadistill.stage1.multi_operator_initialization.robust_outliers/v1"
FROZEN_SCHEMA = "aadistill.stage1.multi_operator_initialization.robust_exclusion/v1"
DESIGN = C.CONFIGS / "robust_calibration.json"
FROZEN = C.CONFIGS / "robust_exclusion.json"
RESULT = C.RESULTS / "moi_robust_outliers.json"
POINTS = ("attention", "ffn")
TARGET_RATIO = 0.25


def design(root: Path = C.REPO) -> dict:
    return C.read_json(Path(root) / C.rel(DESIGN))


def rule(root: Path = C.REPO) -> dict:
    r = design(root)["outlier_rule"]
    return MOUT.validate_rule({"id": r["id"], **r["parameters"]})


def sources(root: Path = C.REPO) -> dict:
    """``{model: {store, files: {rel: sha256}, sealed_by}}``: the hybrid's from its calibration result, Q24's from its
    frozen coefficient's sealed diagnostic -- the same records the two coefficients were computed from."""
    root = Path(root)
    hyb = C.read_json(root / C.rel(C.RESULTS / "moi_calibration.json"))
    q24 = C.read_json(root / "configs/stages/stage-1/module_output_supervision/coefficient.json")
    return {
        "q24_mos": {"store": q24["diagnostic"]["store"], "run_id": q24["diagnostic"]["run_id"],
                    "files": {k: v for k, v in q24["diagnostic"]["files_sha256"].items() if "/records/" in k},
                    "sealed_by": "configs/stages/stage-1/module_output_supervision/coefficient.json :: diagnostic",
                    "coefficient": float(q24["weight"]),
                    "coefficient_rho_per_batch": list(q24["rule_inputs"]["rho_per_batch"])},
        "hybrid": {"store": hyb["store"], "run_id": hyb["verification"]["run_id"],
                   "files": {k: v for k, v in hyb["verification"]["files"].items() if "/records/" in k},
                   "sealed_by": "logs/stages/stage-1/multi_operator_initialization/results/moi_calibration.json :: "
                                "verification",
                   "coefficient": float(hyb["coefficient"]["value"]),
                   "coefficient_rho_per_batch": list(hyb["rule_inputs"]["rho_per_batch"])}}


def read_records(src: dict) -> tuple[list[dict], list[str]]:
    """The sealed per-batch records in step order, each re-hashed against its sealing record; problems listed."""
    recs, bad = [], []
    for rel_path, want in sorted(src["files"].items()):
        p = Path(src["store"]) / rel_path
        if not p.is_file():
            bad.append(f"{p}: missing")
            continue
        got = C.sha256_file(p)
        if got != want:
            bad.append(f"{p}: sha256 {got[:12]} is not the sealed {want[:12]}")
            continue
        recs.append({"path": rel_path, "sha256": got, "doc": C.read_json(p)})
    recs.sort(key=lambda r: int(r["doc"]["step"]))
    return recs, bad


def term_errors(doc: dict) -> tuple[dict, list[str]]:
    """``{point: {logical position: e}}`` from the whole-term pass, with its consistency checks: the split passes
    carry the same per-term sums, and the pass's ``module_sum`` is the configured weights over them."""
    a = doc["passes"]["aux"]
    n = int(a["module_total"])
    bad = []
    if n <= 0:
        return {}, [f"step {doc['step']}: no KD rows"]
    e = {p: {} for p in POINTS}
    for k, v in a["module_by_term"].items():
        l, p = k.split(":")
        e[p][int(l)] = float(v) / n
    for p in POINTS:
        split = doc["passes"][p]["module_by_term"]
        if any(abs(float(split[k]) - float(a["module_by_term"][k])) > 1e-6 * max(1.0, abs(float(split[k])))
               for k in split):
            bad.append(f"step {doc['step']}: the {p} pass's term sums differ from the whole-term pass's")
    joint = sum(sum(e[p].values()) / (len(POINTS) * len(e[p])) for p in POINTS)
    if abs(joint - float(a["module_sum"]) / n) > 1e-6 * max(1.0, joint):
        bad.append(f"step {doc['step']}: the term errors do not give the pass's module_sum")
    return e, bad


def scalar(e: dict, excluded: dict) -> dict:
    """The per-point means over all and over the retained terms, the joint (each point 1/2), and the excluded terms'
    share of each."""
    out = {}
    for p in POINTS:
        allm = statistics.fmean(e[p].values())
        rob = MOUT.retained_mean(e[p], excluded.get(p, []))
        ex = sum(v for l, v in e[p].items() if l in set(excluded.get(p, [])))
        out[p] = {"all": allm, "robust": rob, "excluded_share": ex / sum(e[p].values())}
    joint = statistics.fmean(out[p]["all"] for p in POINTS)
    out["joint"] = {"all": joint, "robust": statistics.fmean(out[p]["robust"] for p in POINTS),
                    "excluded_share": sum(sum(v for l, v in e[p].items() if l in set(excluded.get(p, [])))
                                          / (len(POINTS) * len(e[p])) for p in POINTS) / joint}
    return out


def round_sig(x: float, sig: int = 2) -> float:
    """MOS's rounding (half up to ``sig`` significant digits)."""
    from stages.module_output_supervision import diagnostic as MD
    return MD.round_sig(x, sig)


def spread(xs) -> dict:
    xs = list(xs)
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs)}


def model_analysis(name: str, src: dict, r: dict) -> dict:
    recs, bad = read_records(src)
    errs = []
    for rec in recs:
        e, b = term_errors(rec["doc"])
        bad += b
        errs.append(e)
    out = {"model": name, "run_id": src["run_id"], "sealed_by": src["sealed_by"],
           "records": {x["path"]: x["sha256"] for x in recs}, "steps": [int(x["doc"]["step"]) for x in recs],
           "problems": bad}
    if bad or len(recs) != 8:
        out["problems"] = bad + ([] if len(recs) == 8 else [f"{len(recs)} sealed records, not 8"])
        return out
    det = {p: MOUT.persistent_upper_outliers([e[p] for e in errs], r) for p in POINTS}
    out["positions"] = {p: len(errs[0][p]) for p in POINTS}
    out["per_batch"] = []
    for i, rec in enumerate(recs):
        row = {"step": int(rec["doc"]["step"])}
        for p in POINTS:
            b = det[p]["batches"][i]
            row[p] = {"median_log1p": b["median"], "mad": b["mad"], "meanad": b["meanad"], "method": b["method"],
                      "testable": b["testable"], "outliers": b["outliers"],
                      "z": {str(l): round(z, 4) for l, z in b["z"].items()},
                      "errors": {str(l): v for l, v in errs[i][p].items()}}
        out["per_batch"].append(row)
    excluded = {p: det[p]["persistent"] for p in POINTS}
    out["counts"] = {p: {str(l): c for l, c in det[p]["counts"].items() if c} for p in POINTS}
    out["persistent"] = excluded
    out["retained_counts"] = {p: len(det[p]["retained"]) for p in POINTS}
    sc = [scalar(e, excluded) for e in errs]
    for row, s in zip(out["per_batch"], sc):
        row["scalar"] = s
    out["scalar_summary"] = {k: {f: spread(s[k][f] for s in sc) for f in ("all", "robust", "excluded_share")}
                             for k in (*POINTS, "joint")}
    out["robust_equals_original"] = not any(excluded.values())
    rho = []
    for rec in recs:
        w = rec["doc"]["gram"]["whole"]
        rho.append(math.sqrt(w["xx"]) / math.sqrt(w["bb"]))
    out["sealed_full_mos_rho"] = {"per_batch": rho, **spread(rho),
                                  "matches_the_frozen_coefficients_inputs": all(
                                      abs(a - b) <= 1e-9 * max(1.0, abs(b))
                                      for a, b in zip(rho, src["coefficient_rho_per_batch"]))}
    if out["robust_equals_original"]:
        raw = TARGET_RATIO / statistics.median(rho)
        out["lambda_robust_from_sealed_gradients"] = {
            "status": "REDERIVED: the robust objective is the original one, so the sealed full-MOS gradients are its "
                      "gradients",
            "raw": raw, "value": round_sig(raw), "frozen_coefficient": src["coefficient"],
            "same_as_frozen": round_sig(raw) == src["coefficient"]}
    else:
        out["lambda_robust_from_sealed_gradients"] = {
            "status": "NOT DERIVABLE at $0: the robust objective excludes terms, so its gradient needs a real "
                      "backward (no scalar-loss ratio, no subtraction of an excluded term's norm)",
            "frozen_coefficient": src["coefficient"]}
    return out


def analyze(root: Path = C.REPO) -> dict:
    r = rule(root)
    src = sources(root)
    models = {name: model_analysis(name, s, r) for name, s in src.items()}
    q, h = models["q24_mos"], models["hybrid"]
    comparison = {}
    if not q["problems"] and not h["problems"]:
        comparison = {
            "persistent": {"q24_mos": q["persistent"], "hybrid": h["persistent"]},
            "excluded_share_of_joint_mos": {"q24_mos": q["scalar_summary"]["joint"]["excluded_share"],
                                            "hybrid": h["scalar_summary"]["joint"]["excluded_share"]},
            "joint_mos_all": {"q24_mos": q["scalar_summary"]["joint"]["all"],
                              "hybrid": h["scalar_summary"]["joint"]["all"]},
            "joint_mos_robust": {"q24_mos": q["scalar_summary"]["joint"]["robust"],
                                 "hybrid": h["scalar_summary"]["joint"]["robust"]}}
    return {"schema": SCHEMA, "computed_utc": C.utc(), "design": C.rel(DESIGN),
            "design_sha256": C.sha256_file(Path(root) / C.rel(DESIGN)), "rule": r,
            "rule_sha256": MOUT.rule_identity(r),
            "implementation_sha256": {"src/aadistill/training/module_outliers.py": C.sha256_file(
                Path(root) / "src/aadistill/training/module_outliers.py"),
                "scripts/stages/stage-1/multi_operator_initialization/robust_calibration.py": C.sha256_file(
                    Path(root) / "scripts/stages/stage-1/multi_operator_initialization/robust_calibration.py")},
            "indexing": "logical positions are 0-based (index 7 is the 8th logical position)",
            "models": models, "comparison": comparison,
            "role": "derived from the sealed records; changes no measurement and no frozen coefficient"}


def _stable(doc: dict) -> dict:
    return {k: v for k, v in doc.items() if k != "computed_utc"}


def freeze(decision: str, root: Path = C.REPO) -> dict:
    root = Path(root)
    p = root / C.rel(FROZEN)
    if p.exists():
        raise SystemExit(f"{C.rel(FROZEN)} exists: a frozen exclusion is never replaced")
    res = root / C.rel(RESULT)
    if not res.is_file():
        raise SystemExit(f"{C.rel(RESULT)} is not written: run analyze --write first")
    doc = C.read_json(res)
    if _stable(doc) != _stable(analyze(root)):
        raise SystemExit(f"{C.rel(RESULT)} is not this tree's analysis: re-run analyze --write")
    bad = [m for m, x in doc["models"].items() if x["problems"]]
    if bad:
        raise SystemExit(f"the analysis of {bad} has problems")
    frozen = {"schema": FROZEN_SCHEMA, "status": "FROZEN", "frozen_utc": C.utc(), "decision": decision,
              "rule": doc["rule"], "rule_sha256": doc["rule_sha256"], "analysis": C.rel(RESULT),
              "analysis_sha256": C.sha256_file(res), "design_sha256": doc["design_sha256"],
              "indexing": doc["indexing"],
              "sets": {m: {"excluded_terms": {p: x["persistent"][p] for p in POINTS if x["persistent"][p]},
                           "retained_counts": x["retained_counts"], "positions": x["positions"],
                           "records_sha256": x["records"], "run_id": x["run_id"]}
                       for m, x in doc["models"].items()},
              "binding": "every later robust gradient pass of a model excludes exactly its excluded_terms on all eight "
                         "batches (loss.module_output.excluded_terms); never edited, never re-chosen after a reading"}
    C.write_json(p, frozen)
    return frozen


def check(root: Path = C.REPO) -> list[str]:
    root = Path(root)
    bad = []
    res, fz = root / C.rel(RESULT), root / C.rel(FROZEN)
    if not res.is_file():
        return [f"{C.rel(RESULT)} missing"]
    doc = C.read_json(res)
    if _stable(doc) != _stable(analyze(root)):
        bad.append(f"{C.rel(RESULT)} is not this tree's re-derivation")
    if fz.is_file():
        f = C.read_json(fz)
        if f["analysis_sha256"] != C.sha256_file(res):
            bad.append("the frozen exclusion names another analysis")
        for m, x in doc["models"].items():
            want = {p: x["persistent"][p] for p in POINTS if x["persistent"][p]}
            if f["sets"][m]["excluded_terms"] != want:
                bad.append(f"{m}: the frozen set is not the analysis's")
    else:
        bad.append(f"{C.rel(FROZEN)} not frozen yet")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--write", action="store_true")
    f = sub.add_parser("freeze")
    f.add_argument("--decision", required=True)
    sub.add_parser("check")
    args = ap.parse_args(argv)
    if args.cmd == "analyze":
        doc = analyze()
        if args.write:
            C.write_json(C.REPO / C.rel(RESULT), doc)
        print(C.dumps({m: {k: x.get(k) for k in ("problems", "persistent", "counts", "retained_counts",
                                                  "robust_equals_original", "lambda_robust_from_sealed_gradients",
                                                  "scalar_summary")}
                       for m, x in doc["models"].items()}))
        return 0 if all(not x["problems"] for x in doc["models"].values()) else 1
    if args.cmd == "freeze":
        print(C.dumps(freeze(args.decision)))
        return 0
    bad = check()
    print(C.dumps({"problems": bad}))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
