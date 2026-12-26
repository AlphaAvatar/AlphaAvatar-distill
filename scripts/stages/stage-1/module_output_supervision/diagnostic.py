#!/usr/bin/env python3
"""MOS's coefficient diagnostic on the dev box ($0): the analysis of the secured records, the registered rule
(`round.json :: diagnostic.coefficient_rule`) with its suitability criteria, and the freeze after review.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/module_output_supervision/diagnostic.py \\
        {analyze --store <scr>/store/out [--write] | freeze --decision "<the maintainer's decision, dated>"}

``analyze`` reads the driver's records (``module_output_supervision/records/step_*.json``, ``rows/step_*.npz``,
``engineering.json``) and writes ``results/mos_diagnostic.json``:

* per batch, from the Gram entries: ``rho = ||g_aux|| / ||g_b||`` (weight 1) and the same for each point; the cosines
  ``cos(g_b, g_aux)``, ``cos(g_b, g_A)``, ``cos(g_b, g_F)``, ``cos(g_A, g_F)``; the cancellation ratio
  ``||g_A + g_F||^2 / (||g_A||^2 + ||g_F||^2)``; the linearity ``||g_aux - (g_A + g_F)|| / ||g_aux||``; grouped by
  parameter category and block (description: one term's gradient split by parameters, never separate losses);
* per point and block the mean relative error over the rows; per point the teacher energy's minimum and low
  quantiles, the zero / non-finite / inverse-overflow counts; the share of the relative error and of the squared
  module-output gradient ``4 r / ||t||^2`` carried by each module's lowest-1%-energy rows, and the largest single
  unit's share of a batch's term;
* the suitability criteria, each pass / fail with its reading, and the rule's coefficient ONLY when every one passes;
* the engineering steps: step seconds (median after the first), peak memory and the least free device memory per
  case, and the term's measured step-time ratio to the base objective on the same batches.

``freeze`` writes ``configs/.../coefficient.json`` (status FROZEN) with the rule's value, binding the analysis file
and the rule by sha256 and recording the maintainer's decision; it refuses when the analysis gives no coefficient or
is not the derivation of its records. No other path writes a coefficient.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.module_output_supervision import common as C  # noqa: E402

RESULT = "mos_diagnostic.json"
SCHEMA = "aadistill.stage1.module_output_supervision.diagnostic/v1"
COEFFICIENT_SCHEMA = "aadistill.stage1.module_output_supervision.coefficient/v1"
LOW_QUANTILE = 0.01


def round_sig(x: float, digits: int = 2) -> float:
    """``x`` rounded half-up to ``digits`` significant digits (decimal arithmetic: 0.125 -> 0.13, 2.45 -> 2.5)."""
    if not (x > 0 and math.isfinite(x)):
        raise C.MOSError(f"no coefficient from {x!r}")
    d = Decimal(repr(x))
    q = Decimal(1).scaleb(d.adjusted() - digits + 1)
    return float(d.quantize(q, rounding=ROUND_HALF_UP))


def geometry(g: dict) -> dict:
    """The batch's gradient readings from its whole-model Gram entries (float64): None with a reason where a norm in a
    denominator is zero or an entry is not finite."""
    e = {k: float(v) for k, v in g.items()}
    if not all(math.isfinite(v) for v in e.values()):
        return {"undefined": "nonfinite_gradient"}
    nb, na, nf, nx = (math.sqrt(max(e[k], 0.0)) for k in ("bb", "aa", "ff", "xx"))

    def ratio(n):
        return n / nb if nb > 0 else None

    def cos(dot, n1, n2):
        return dot / (n1 * n2) if n1 > 0 and n2 > 0 else None
    sum_sq = e["aa"] + e["ff"]
    return {"base_norm": nb, "aux_norm": nx, "attention_norm": na, "ffn_norm": nf,
            "rho_aux": ratio(nx), "rho_attention": ratio(na), "rho_ffn": ratio(nf),
            "cos_base_aux": cos(e["bx"], nb, nx), "cos_base_attention": cos(e["ba"], nb, na),
            "cos_base_ffn": cos(e["bf"], nb, nf), "cos_attention_ffn": cos(e["af"], na, nf),
            "cancellation_ratio": (e["aa"] + e["ff"] + 2 * e["af"]) / sum_sq if sum_sq > 0 else None,
            "linearity_rel_error": math.sqrt(max(e["x_minus_s"], 0.0)) / nx if nx > 0 else None}


def suitability(batches: list[dict], rows: dict, crit: dict) -> dict:
    """The registered criteria (`round.json :: diagnostic.suitability.criteria`) on the readings, each with its
    value and pass / fail; ``passed`` only when every one passes."""
    out = {}
    refused = [b["step"] for b in batches if b.get("refused")]
    counts = rows["counts_total"]
    bad_counts = {k: v for k, v in counts.items() if v}
    out["computable"] = {"value": {"refused_batches": refused, "counts": counts},
                         "passed": not refused and not bad_counts}
    le = rows["low_energy_error_share"]
    out["low_energy_error_share"] = {"value": le, "max": crit["low_energy_error_share_max"],
                                     "passed": bool(le) and all(v is not None and v <= crit["low_energy_error_share_max"]
                                                                for v in le.values())}
    su = rows["single_unit_share_max"]
    out["single_unit_share"] = {"value": su, "max": crit["single_unit_share_max"],
                                "passed": su is not None and su <= crit["single_unit_share_max"]}
    lg = rows["low_energy_gradient_share"]
    out["low_energy_gradient_share"] = {"value": lg, "max": crit["low_energy_gradient_share_max"],
                                        "passed": bool(lg) and all(v is not None and
                                                                   v <= crit["low_energy_gradient_share_max"]
                                                                   for v in lg.values())}
    rho = [b["geometry"].get("rho_aux") for b in batches if not b.get("refused")]
    rho_ok = [r for r in rho if r is not None and r > 0]
    spread = (max(rho_ok) / min(rho_ok)) if len(rho_ok) == len(rho) and rho_ok else None
    out["batch_spread"] = {"value": spread, "max": crit["batch_spread_max"],
                           "passed": spread is not None and spread <= crit["batch_spread_max"]}
    g = [b["gram_whole"] for b in batches if not b.get("refused")]
    aa, ff, af = (sum(float(x[k]) for x in g) for k in ("aa", "ff", "af"))
    canc = (aa + ff + 2 * af) / (aa + ff) if g and aa + ff > 0 else None
    out["point_cancellation"] = {"value": canc, "min": crit["point_cancellation_min"],
                                 "passed": canc is not None and canc >= crit["point_cancellation_min"]}
    lin = [b["geometry"].get("linearity_rel_error") for b in batches if not b.get("refused")]
    lin_max = max(lin) if lin and all(x is not None for x in lin) else None
    out["linearity"] = {"value": lin_max, "max": crit["linearity_max"],
                        "passed": lin_max is not None and lin_max <= crit["linearity_max"]}
    return {"criteria": out, "passed": all(v["passed"] for v in out.values()),
            "failed": [k for k, v in out.items() if not v["passed"]]}


def coefficient(batches: list[dict], rule: dict, suit: dict) -> dict:
    """The registered rule's coefficient: ``target / median_k rho_k`` rounded to two significant digits, only when
    every suitability criterion passes; otherwise none, with the failed criteria (a revision for review)."""
    rho = [b["geometry"]["rho_aux"] for b in batches if not b.get("refused")]
    out = {"rule": rule["id"], "target_ratio": rule["target_ratio"], "rho_per_batch": rho,
           "rho_median": statistics.median(rho) if rho and all(r is not None for r in rho) else None}
    if not suit["passed"]:
        return {**out, "value": None, "status": "NO COEFFICIENT: the suitability criteria failed "
                                                f"({suit['failed']}); a revision of the definition is proposed for "
                                                "review, never an automatic change of the loss"}
    raw = float(rule["target_ratio"]) / out["rho_median"]
    lam = round_sig(raw)
    return {**out, "raw": raw, "value": lam,
            "rho_at_value": {"per_batch": [lam * r for r in rho], "median": lam * out["rho_median"]},
            "status": "RULE VALUE: not frozen until the maintainer's review (freeze)"}


def _quantiles(x, qs=(0.0, 0.001, 0.01, 0.05, 0.5)) -> dict:
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {}
    return {f"q{q:g}": float(np.quantile(x, q)) for q in qs}


def rows_analysis(recs: list[dict], npz: list[dict]) -> dict:
    """The per-row readings pooled over the batches (module docstring)."""
    import numpy as np
    terms = recs[0]["terms"]
    points = sorted({t.split(":")[1] for t in terms})
    e = np.concatenate([z["e64"] for z in npz], axis=1).astype(np.float64)
    err = np.concatenate([z["err"] for z in npz], axis=1).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(e > 0, err / e, np.nan)
        grad = np.where(e > 0, 4.0 * r / e, np.nan)
    low = np.zeros_like(e, dtype=bool)
    for i in range(e.shape[0]):
        fin = e[i][np.isfinite(e[i])]
        if fin.size:
            low[i] = e[i] <= np.quantile(fin, LOW_QUANTILE)
    by_point_layer, err_share, grad_share, energy = {}, {}, {}, {}
    for p in points:
        idx = [i for i, t in enumerate(terms) if t.endswith(f":{p}")]
        rp, gp, lp = r[idx], grad[idx], low[idx]
        tot = np.nansum(rp)
        err_share[p] = float(np.nansum(rp[lp]) / tot) if tot > 0 else None
        gt = np.nansum(gp)
        grad_share[p] = float(np.nansum(gp[lp]) / gt) if gt > 0 else None
        by_point_layer[p] = {terms[i].split(":")[0]: float(np.nanmean(r[i])) for i in idx}
        energy[p] = {**_quantiles(e[idx].ravel()), "min_per_block": {terms[i].split(":")[0]: float(np.nanmin(e[i]))
                                                                     for i in idx}}
    #: the largest single unit's share of its batch's term (equal point weights per block: shares of the sum of r)
    single, start = [], 0
    for z in npz:
        n = z["e64"].shape[1]
        rb = r[:, start:start + n]
        tot = np.nansum(rb)
        single.append(float(np.nanmax(rb) / tot) if tot > 0 else None)
        start += n
    counts = {}
    for rec in recs:
        for c in rec["counts"].values():
            for k, v in c.items():
                counts[k] = counts.get(k, 0) + int(v)
    mean_err = {p: float(np.nanmean(r[[i for i, t in enumerate(terms) if t.endswith(f":{p}")]])) for p in points}
    return {"rows": int(e.shape[1]), "terms": len(terms), "mean_relative_error": mean_err,
            "by_point_layer": by_point_layer, "teacher_energy": energy, "counts_total": counts,
            "low_energy_error_share": err_share, "low_energy_gradient_share": grad_share,
            "single_unit_share_per_batch": single,
            "single_unit_share_max": max(single) if single and all(x is not None for x in single) else None,
            "low_energy_rule": f"each module's rows at or below its {LOW_QUANTILE:g} quantile of teacher energy"}


def engineering_summary(eng: dict | None) -> dict | None:
    if not eng:
        return None
    out = {"weight": eng["weight"], "weight_role": eng["weight_role"], "cases": {}}
    for name, c in eng["cases"].items():
        secs = [s["seconds"] for s in c.get("steps", [])]
        out["cases"][name] = {"status": c.get("status"), "steps": len(secs),
                              "median_seconds_after_first": statistics.median(secs[1:]) if len(secs) > 1 else None,
                              "peak_allocated_gib": c.get("peak_allocated_gib"),
                              "peak_reserved_gib": c.get("peak_reserved_gib"),
                              "device_free_gib_after": (c.get("memory_after") or {}).get("device_free_gib"),
                              "module_host_buffer_bytes": c.get("module_host_buffer_bytes")}
    cs = out["cases"]
    for kind in ("typical", "worst"):
        b, m = cs.get(f"base_{kind}") or {}, cs.get(f"module_{kind}") or {}
        if b.get("median_seconds_after_first") and m.get("median_seconds_after_first"):
            out[f"step_time_ratio_{kind}"] = m["median_seconds_after_first"] / b["median_seconds_after_first"]
        if b.get("peak_reserved_gib") is not None and m.get("peak_reserved_gib") is not None:
            out[f"peak_reserved_increase_gib_{kind}"] = round(m["peak_reserved_gib"] - b["peak_reserved_gib"], 3)
    return out


def analyze(store_out: Path, root: Path = REPO) -> dict:
    import numpy as np
    d = C.read_json(Path(root) / C.rel(C.DESIGN))
    r = C.round_doc(root)
    dd = Path(store_out) / "module_output_supervision"
    steps = d["diagnostic"]["batches"]["steps"]
    recs, npz = [], []
    for s in steps:
        p = dd / "records" / f"step_{s:05d}.json"
        z = dd / "rows" / f"step_{s:05d}.npz"
        if not (p.is_file() and z.is_file()):
            raise C.MOSError(f"batch {s}: no secured record or rows under {dd}")
        recs.append(C.read_json(p))
        npz.append(dict(np.load(z)))
    batches = []
    for rec in recs:
        g = rec.get("gram", {}).get("whole")
        batches.append({"step": rec["step"], "kd_total": rec["batch"]["kd_total"], "refused": rec.get("refused"),
                        "gram_whole": g, "geometry": geometry(g) if g else {},
                        "by_category": {k: geometry(v) for k, v in (rec.get("gram", {}).get("by_category") or {}).items()},
                        "losses": {k: {"ce": v["ce_sum"] / v["ce_total"] if v["ce_total"] else None,
                                       "kd": v["kd_sum"] / v["kd_total"] if v["kd_total"] else None,
                                       "module": v["module_sum"] / v["module_total"] if v["module_total"] else None}
                                   for k, v in (rec.get("passes") or {}).items()}})
    ra = rows_analysis(recs, npz)
    suit = suitability(batches, ra, r["diagnostic"]["suitability"]["criteria"])
    coef = coefficient(batches, r["diagnostic"]["coefficient_rule"], suit)
    ep = dd / "engineering.json"
    eng = engineering_summary(C.read_json(ep) if ep.is_file() else None)
    rep = dd / "report.json"
    return {"schema": SCHEMA, "computed_utc": C.utc(), "store": str(store_out),
            "design_sha256": C.sha256_file(Path(root) / C.rel(C.DESIGN)),
            "report_status": C.read_json(rep).get("status") if rep.is_file() else None,
            "records_sha256": {f"step_{s:05d}": C.sha256_file(dd / "records" / f"step_{s:05d}.json") for s in steps},
            "batches": batches, "rows": ra, "suitability": suit, "coefficient": coef, "engineering": eng,
            "role": "the registered rule's reading at the untrained init; no coefficient is frozen here"}


def freeze(decision: str, root: Path = REPO) -> dict:
    """``coefficient.json`` from the committed analysis (module docstring); refused unless it gives a value."""
    p = Path(root) / C.rel(C.RESULTS / RESULT)
    if not p.is_file():
        raise C.MOSError(f"no {C.rel(C.RESULTS / RESULT)}: analyze the secured diagnostic first")
    a = C.read_json(p)
    if a["coefficient"].get("value") is None:
        raise C.MOSError(f"the analysis gives no coefficient: {a['coefficient']['status']}")
    if a.get("report_status") != "COMPLETE":
        raise C.MOSError(f"the diagnostic's report is {a.get('report_status')!r}, not COMPLETE")
    again = analyze(Path(a["store"]), root)
    if again["coefficient"]["value"] != a["coefficient"]["value"] or again["records_sha256"] != a["records_sha256"]:
        raise C.MOSError("the committed analysis is not the derivation of its secured records")
    if not decision or len(decision) < 10:
        raise C.MOSError("the maintainer's decision (dated, with who decided) is required")
    if Path(root, C.rel(C.COEFFICIENT)).is_file():
        raise C.MOSError(f"{C.rel(C.COEFFICIENT)} exists: a frozen coefficient is never rewritten")
    return {"schema": COEFFICIENT_SCHEMA, "status": "FROZEN", "weight": a["coefficient"]["value"],
            "rule": C.round_doc(root)["diagnostic"]["coefficient_rule"],
            "rule_inputs": {k: a["coefficient"][k] for k in ("rho_per_batch", "rho_median", "raw", "target_ratio")},
            "diagnostic": {"path": C.rel(p), "sha256": C.sha256_file(p)},
            "design_sha256": C.sha256_file(Path(root) / C.rel(C.DESIGN)),
            "decision": decision, "frozen_utc": C.utc(),
            "binding": "the formal plan carries this weight in loss.module_output.weight and this file's sha256; the "
                       "unit config's hash binds the weight, every checkpoint binds the config hash; no schedule, "
                       "no adaptation during training"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("analyze", "freeze"))
    ap.add_argument("--store", default=None)
    ap.add_argument("--decision", default=None)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "analyze":
        if not a.store:
            ap.error("analyze needs --store <scr>/store/out")
        doc = analyze(Path(a.store))
        if a.write:
            C.write_json(C.RESULTS / RESULT, doc)
        print(json.dumps({"suitability": doc["suitability"]["failed"] or "all passed",
                          "coefficient": doc["coefficient"].get("value"), "status": doc["coefficient"]["status"]},
                         indent=1))
        return 0
    doc = freeze(a.decision or "")
    C.write_json(C.COEFFICIENT, doc)
    print(f"wrote {C.rel(C.COEFFICIENT)}: weight {doc['weight']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
