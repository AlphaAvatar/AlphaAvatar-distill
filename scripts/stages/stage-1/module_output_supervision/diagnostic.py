#!/usr/bin/env python3
"""MOS's coefficient diagnostic on the dev box ($0): the analysis of the secured records, the registered rule
(`round.json :: diagnostic.coefficient_rule`) with its suitability criteria, and the freeze after review.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/module_output_supervision/diagnostic.py \\
        {analyze --store <scr>/store/out [--write] | freeze --decision "<the maintainer's decision, dated>"}

``analyze`` first VERIFIES the secured records (`verify`): the report, every batch's record, statistics and rows,
and the engineering record, each made under the identity THIS tree expects (`expected_identity`: the design's sha256,
the term's implementation -- its objective id and the sha256 of each source file that computes it -- and the
design's registered inputs), on the design's batches, by the run that measured it (the report's run, or a run whose
records it took over, by name), every file the bytes its record binds; any problem refuses the analysis. Only then
does it read them and write ``results/mos_diagnostic.json`` -- every file it read bound by sha256:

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

``freeze`` re-derives the analysis from the secured records now (`verify` included) and refuses unless the
re-derivation equals the committed analysis in full (only ``computed_utc`` excluded), the report is COMPLETE, all
four engineering cases are OK and the rule gives a value; it writes ``configs/.../coefficient.json`` (status FROZEN)
with that value, binding the analysis file and the rule by sha256 and recording the maintainer's decision. No other
path writes a coefficient. `coefficient_problems` repeats every one of these checks for a frozen record: the formal
plan's derivation and the training's issue read it, so a record whose diagnostic no longer verifies (another design
or implementation, a corrected engineering case, a failed report) funds no plan and no session.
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


def _f(x):
    """A recorded number (strict JSON writes a non-finite one as its name) as a float; None stays None."""
    return None if x is None else float(x)


def expected_identity(root: Path = REPO) -> dict:
    """The identity this tree expects every record of the diagnostic to carry (`driver.run_identity`)."""
    from stages.module_output_supervision import driver as DR
    d = C.read_json(Path(root) / C.rel(C.DESIGN))
    return {"design_sha256": C.sha256_file(Path(root) / C.rel(C.DESIGN)),
            "implementation": DR.implementation_identity(), "inputs": d["diagnostic"]["inputs"]}


def _diff(a: dict | None, b: dict) -> list[str]:
    a = a or {}
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def verify(store_out: Path, root: Path = REPO) -> dict:
    """The secured records' verification (module docstring): problems, and the sha256 of every file the analysis
    reads."""
    import numpy as np
    d = C.read_json(Path(root) / C.rel(C.DESIGN))
    dd = Path(store_out) / "module_output_supervision"
    want = expected_identity(root)
    bad, files = [], {}

    def read(p: Path, what: str):
        if not p.is_file():
            bad.append(f"no {what} ({p.relative_to(store_out) if p.is_relative_to(store_out) else p})")
            return None
        files[p.relative_to(store_out).as_posix()] = C.sha256_file(p)
        try:
            return C.read_json(p)
        except ValueError as exc:
            bad.append(f"an unreadable {what}: {exc}")
            return None
    rep = read(dd / "report.json", "report") or {}
    run_id = rep.get("run_id")
    if rep and rep.get("identity") != want:
        bad.append(f"the report was made under another identity ({_diff(rep.get('identity'), want)})")
    restored = rep.get("restored") or {}
    allowed = {run_id, *(restored.get("source_runs") or [])} - {None}
    store = Path(store_out)
    if store.parent.name == "store" and store.parent.parent.name != run_id:
        bad.append(f"the report names run {run_id}, the store is {store.parent.parent.name}'s")
    batches = {b["step"]: b for b in d["diagnostic"]["batches"]["block_indices"]}
    for s in d["diagnostic"]["batches"]["steps"]:
        rec = read(dd / "records" / f"step_{s:05d}.json", f"record of batch {s}")
        if rec is None:
            continue
        if rec.get("schema") != "aadistill.stage1.module_output_supervision.diag.step/v1" or rec.get("step") != s:
            bad.append(f"batch {s}: another record")
        if rec.get("identity") != want:
            bad.append(f"batch {s}: made under another identity ({_diff(rec.get('identity'), want)})")
        if rec.get("run_id") not in allowed:
            bad.append(f"batch {s}: measured by {rec.get('run_id')!r}, neither the report's run nor one it took over")
        b = rec.get("batch") or {}
        if b.get("block_indices") != batches[s]["block_indices"] or b.get("kd_total") != batches[s]["kd_total"]:
            bad.append(f"batch {s}: not the design's batch")
        st = read(dd / (rec.get("stats") or {}).get("file", f"stats/step_{s:05d}.json"), f"statistics of batch {s}")
        rp = dd / (rec.get("rows") or {}).get("file", f"rows/step_{s:05d}.npz")
        for key, path in (("stats", dd / (rec.get("stats") or {}).get("file", "-")), ("rows", rp)):
            got = C.sha256_file(path) if path.is_file() else None
            if got is None or got != (rec.get(key) or {}).get("sha256"):
                bad.append(f"batch {s}: its {key} file is missing or not the bytes its record binds")
        if st is not None and (st.get("identity") != want or st.get("run_id") != rec.get("run_id")
                               or st.get("terms") != rec.get("terms")):
            bad.append(f"batch {s}: its statistics are another run's or another identity's")
        if rp.is_file():
            files[rp.relative_to(store_out).as_posix()] = C.sha256_file(rp)
            z = np.load(rp)
            n_t, n_r = len(rec.get("terms") or []), int(b.get("rows_recorded") or -1)
            for k, dt in (("e64", np.float64), ("err", np.float64), ("s2", np.float64), ("dot", np.float64),
                          ("e32", np.float32)):
                if k not in z or z[k].dtype != dt or z[k].shape != (n_t, n_r):
                    bad.append(f"batch {s}: rows {k} is not a {np.dtype(dt).name} [{n_t}, {n_r}] array")
    eng = read(dd / "engineering.json", "engineering record")
    if eng is not None:
        if eng.get("identity") != want or eng.get("run_id") != run_id:
            bad.append("the engineering record is another run's or another identity's")
        if rep.get("engineering_sha256") != files.get("module_output_supervision/engineering.json"):
            bad.append("the report does not bind this engineering record")
    return {"ok": not bad, "problems": bad, "files_sha256": dict(sorted(files.items())), "identity": want,
            "run_id": run_id, "runs_taken_over": sorted(allowed - {run_id})}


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
    nonfinite = [b["step"] for b in batches if not b.get("refused") and
                 (b.get("nonfinite_tensors") or b["geometry"].get("undefined"))]
    counts = rows["counts_total"]
    bad_counts = {k: v for k, v in counts.items() if v}
    out["computable"] = {"value": {"refused_batches": refused, "nonfinite_gradient_batches": nonfinite,
                                   "counts": counts},
                         "passed": not refused and not nonfinite and not bad_counts}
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
    rho = [b["geometry"].get("rho_aux") for b in batches if not b.get("refused")]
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


def _mean_finite(x):
    """The mean of the finite values, None when there is none (a module whose every row has no relative error)."""
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(x.mean()) if x.size else None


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
        by_point_layer[p] = {terms[i].split(":")[0]: _mean_finite(r[i]) for i in idx}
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
    mean_err = {p: _mean_finite(r[[i for i, t in enumerate(terms) if t.endswith(f":{p}")]]) for p in points}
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
    """The analysis of the secured diagnostic, refused unless `verify` passes (module docstring)."""
    import numpy as np
    v = verify(store_out, root)
    if not v["ok"]:
        raise C.MOSError(f"the secured diagnostic does not verify under this tree: {v['problems'][:6]}")
    d = C.read_json(Path(root) / C.rel(C.DESIGN))
    r = C.round_doc(root)
    dd = Path(store_out) / "module_output_supervision"
    steps = d["diagnostic"]["batches"]["steps"]
    recs, npz = [], []
    for s in steps:
        rec = C.read_json(dd / "records" / f"step_{s:05d}.json")
        recs.append(rec)
        npz.append(dict(np.load(dd / rec["rows"]["file"])))
    batches = []
    for rec in recs:
        g = (rec.get("gram") or {}).get("whole")
        batches.append({"step": rec["step"], "run_id": rec["run_id"], "kd_total": rec["batch"]["kd_total"],
                        "refused": rec.get("refused"), "nonfinite_tensors": rec.get("nonfinite_tensors") or [],
                        "gram_whole": g, "geometry": geometry(g) if g else {},
                        "by_category": {k: geometry(x) for k, x in ((rec.get("gram") or {}).get("by_category")
                                                                   or {}).items()},
                        "losses": {k: {"ce": _f(x["ce_sum"]) / x["ce_total"] if x["ce_total"] else None,
                                       "kd": _f(x["kd_sum"]) / x["kd_total"] if x["kd_total"] else None,
                                       "module": _f(x["module_sum"]) / x["module_total"] if x["module_total"] else None}
                                   for k, x in (rec.get("passes") or {}).items()}})
    ra = rows_analysis(recs, npz)
    suit = suitability(batches, ra, r["diagnostic"]["suitability"]["criteria"])
    coef = coefficient(batches, r["diagnostic"]["coefficient_rule"], suit)
    eng = engineering_summary(C.read_json(dd / "engineering.json"))
    rep = C.read_json(dd / "report.json")
    return {"schema": SCHEMA, "computed_utc": C.utc(), "store": str(store_out),
            "design_sha256": v["identity"]["design_sha256"], "identity": v["identity"],
            "verification": {k: v[k] for k in ("ok", "problems", "files_sha256", "run_id", "runs_taken_over")},
            "report_status": rep.get("status"), "batches": batches, "rows": ra, "suitability": suit,
            "coefficient": coef, "engineering": eng,
            "role": "the registered rule's reading at the untrained init; no coefficient is frozen here"}


def write_analysis(doc: dict, root: Path = REPO) -> Path:
    """``results/mos_diagnostic.json`` in strict JSON: a non-finite reading (an anomaly's) is written as its name, so
    an analysis that gives no coefficient is never lost to a serialization error."""
    from aadistill.training.train import _strict
    p = Path(root) / C.rel(C.RESULTS / RESULT)
    C.write_json(p, _strict(doc))
    return p


def normalized(doc: dict) -> str:
    """An analysis as compared on re-derivation: canonical strict JSON without ``computed_utc`` (the only field that
    does not follow from the records)."""
    from aadistill.training.train import _strict
    return json.dumps(_strict({k: v for k, v in doc.items() if k != "computed_utc"}), sort_keys=True, allow_nan=False)


def rederivation_problems(a: dict, root: Path = REPO) -> tuple[list[str], dict | None]:
    """The committed analysis ``a`` against its re-derivation from the secured records now: verification, equality
    in full, the report COMPLETE, the four engineering cases OK, a coefficient. Returns (problems, re-derivation)."""
    try:
        again = analyze(Path(a["store"]), root)
    except (C.MOSError, OSError, KeyError, ValueError) as exc:
        return [f"the diagnostic no longer derives: {exc}"], None
    bad = []
    if normalized(again) != normalized(a):
        bad.append("the committed analysis is not the derivation of its secured records now")
    if again.get("report_status") != "COMPLETE":
        bad.append(f"the diagnostic's report is {again.get('report_status')!r}, not COMPLETE")
    cases = ((again.get("engineering") or {}).get("cases") or {})
    want = {"base_typical", "module_typical", "base_worst", "module_worst"}
    if set(cases) != want or any(c.get("status") != "OK" for c in cases.values()):
        bad.append(f"the engineering cases are {({k: c.get('status') for k, c in cases.items()})}, not the four OK")
    if again["coefficient"].get("value") is None:
        bad.append(f"the analysis gives no coefficient: {again['coefficient']['status']}")
    return bad, again


def freeze(decision: str, root: Path = REPO) -> dict:
    """``coefficient.json`` from the committed analysis (module docstring); refused unless its re-derivation holds."""
    p = Path(root) / C.rel(C.RESULTS / RESULT)
    if not p.is_file():
        raise C.MOSError(f"no {C.rel(C.RESULTS / RESULT)}: analyze the secured diagnostic first")
    if Path(root, C.rel(C.COEFFICIENT)).is_file():
        raise C.MOSError(f"{C.rel(C.COEFFICIENT)} exists: a frozen coefficient is never rewritten")
    if not decision or len(decision) < 10:
        raise C.MOSError("the maintainer's decision (dated, with who decided) is required")
    a = C.read_json(p)
    bad, again = rederivation_problems(a, root)
    if bad:
        raise C.MOSError(f"refused: {bad}")
    return {"schema": COEFFICIENT_SCHEMA, "status": "FROZEN", "weight": again["coefficient"]["value"],
            "rule": C.round_doc(root)["diagnostic"]["coefficient_rule"],
            "rule_inputs": {k: again["coefficient"][k] for k in ("rho_per_batch", "rho_median", "raw", "target_ratio")},
            "diagnostic": {"path": C.rel(p), "sha256": C.sha256_file(p), "store": a["store"],
                           "run_id": a["verification"]["run_id"],
                           "files_sha256": a["verification"]["files_sha256"]},
            "identity": again["identity"], "design_sha256": again["design_sha256"],
            "decision": decision, "frozen_utc": C.utc(),
            "binding": "the formal plan carries this weight in loss.module_output.weight and this file's sha256; the "
                       "unit config's hash binds the weight, every checkpoint binds the config hash; no schedule, "
                       "no adaptation during training. The plan's derivation and the training's issue re-check this "
                       "record against its diagnostic (coefficient_problems)"}


def coefficient_problems(root: Path = REPO) -> list[str]:
    """Why the frozen coefficient does not stand (empty when it does): the record FROZEN with a positive weight, the
    committed analysis the one it binds, that analysis the re-derivation of its secured records now (verification
    under this tree's identity, equality in full, the report COMPLETE, the four engineering cases OK) and its value
    the record's weight, the design the record's."""
    rec = C.frozen_coefficient(root)
    if rec is None:
        return [f"the coefficient is not frozen ({C.rel(C.COEFFICIENT)} does not exist)"]
    w = rec.get("weight")
    if rec.get("status") != "FROZEN" or not isinstance(w, (int, float)) or isinstance(w, bool) or not w > 0:
        return [f"{C.rel(C.COEFFICIENT)} is not a frozen positive coefficient"]
    p = Path(root) / C.rel(C.RESULTS / RESULT)
    if not p.is_file() or C.sha256_file(p) != (rec.get("diagnostic") or {}).get("sha256"):
        return ["the committed analysis is not the one the frozen coefficient binds"]
    bad, again = rederivation_problems(C.read_json(p), root)
    if again is not None and again["coefficient"].get("value") != w:
        bad.append(f"the diagnostic's rule now gives {again['coefficient'].get('value')}, the record {w}")
    if rec.get("design_sha256") != C.sha256_file(Path(root) / C.rel(C.DESIGN)):
        bad.append("the frozen coefficient was frozen under another design")
    return bad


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
            write_analysis(doc)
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
