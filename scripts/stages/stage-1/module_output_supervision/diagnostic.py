#!/usr/bin/env python3
"""MOS's coefficient diagnostic on the dev box ($0): the analysis of the secured records, the registered rule
(`round.json :: diagnostic.coefficient_rule`) with its suitability criteria, and the freeze after review.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/module_output_supervision/diagnostic.py \\
        {analyze --store <scr>/store/out [--write] | revise [--write] |
         freeze --decision "<the maintainer's decision, dated>"}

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

**Rule revision r1** (the maintainer's decision of 2026-12-26, ``configs/.../rule_revision.json``; the sealed
analysis and its NO COEFFICIENT stand as they were). ``revise`` re-derives the sealed analysis from its records under
the identity they were MADE under (never this tree's in its place, never re-stamped) and requires it equal in full;
then it reads the revision's hard correctness checks (identity and evidence, finiteness, the loss definition against
a float64 recomputation from the independently captured rows, reduction / weights / points / rows), keeps the five
former criteria as descriptive readings beside their historical thresholds, locates the joint / split gradient
difference, and gives the registered rule's value as a PROPOSAL against the maintainer's. With a revision present,
``freeze`` and `coefficient_problems` read ``results/mos_diagnostic_r1.json`` instead: every hard check passed,
every open item RESOLVED in the revision with a basis (a maintainer decision with its text, who and when; or a
measurement record in the tree bound by sha256), no required item missing or empty, this tree's identity the
sealed one, the value the proposal.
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


def verify(store_out: Path, root: Path = REPO, want: dict | None = None) -> dict:
    """The secured records' verification (module docstring): problems, and the sha256 of every file the analysis
    reads. ``want``: the identity the records must carry -- this tree's (`expected_identity`) unless a caller names
    the identity a SEALED measurement was made under (`revise`: the records keep their own identity, never
    re-stamped as another design's)."""
    import numpy as np
    d = C.read_json(Path(root) / C.rel(C.DESIGN))
    dd = Path(store_out) / "module_output_supervision"
    want = want if want is not None else expected_identity(root)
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


def analyze(store_out: Path, root: Path = REPO, want: dict | None = None) -> dict:
    """The analysis of the secured diagnostic, refused unless `verify` passes (module docstring); ``want`` as in
    `verify`."""
    import numpy as np
    v = verify(store_out, root, want)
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
    if revision(root) is not None:
        return _freeze_revised(decision, a, root)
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


def _freeze_revised(decision: str, sealed: dict, root: Path) -> dict:
    """`freeze` under the rule revision: refused unless `revised_problems` is empty; the record binds the sealed
    analysis, the revised analysis and the revision by sha256, and the sealed identity."""
    bad, again = revised_problems(root)
    if bad:
        raise C.MOSError(f"refused: {bad}")
    c = again["coefficient"]
    r1 = Path(root) / C.rel(C.RESULTS / R1_RESULT)
    return {"schema": COEFFICIENT_SCHEMA, "status": "FROZEN", "weight": c["value"],
            "rule": C.round_doc(root)["diagnostic"]["coefficient_rule"],
            "rule_revision": again["revision"],
            "rule_inputs": {k: c[k] for k in ("rho_per_batch", "rho_median", "raw", "target_ratio")},
            "diagnostic": {"path": C.rel(C.RESULTS / RESULT), "sha256": again["sealed"]["sha256"],
                           "store": sealed["store"], "run_id": sealed["verification"]["run_id"],
                           "files_sha256": sealed["verification"]["files_sha256"]},
            "diagnostic_r1": {"path": C.rel(C.RESULTS / R1_RESULT), "sha256": C.sha256_file(r1)},
            "identity": again["sealed"]["identity"], "design_sha256": again["sealed"]["identity"]["design_sha256"],
            "decision": decision, "frozen_utc": C.utc(),
            "binding": "the formal plan carries this weight in loss.module_output.weight and this file's sha256; the "
                       "unit config's hash binds the weight, every checkpoint binds the config hash; no schedule, "
                       "no adaptation during training. The plan's derivation and the training's issue re-check this "
                       "record against the revised analysis of its sealed diagnostic (coefficient_problems)"}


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
    if revision(root) is not None:
        r1 = Path(root) / C.rel(C.RESULTS / R1_RESULT)
        if not r1.is_file() or C.sha256_file(r1) != (rec.get("diagnostic_r1") or {}).get("sha256"):
            return ["the committed revised analysis is not the one the frozen coefficient binds"]
        if C.sha256_file(Path(root) / C.rel(C.REVISION)) != (rec.get("rule_revision") or {}).get("sha256"):
            return ["the rule revision is not the one the frozen coefficient was frozen under"]
        bad, again = revised_problems(root)
        if again is not None and again["coefficient"].get("value") != w:
            bad.append(f"the revised rule now gives {again['coefficient'].get('value')}, the record {w}")
        if rec.get("design_sha256") != C.sha256_file(Path(root) / C.rel(C.DESIGN)):
            bad.append("the frozen coefficient was frozen under another design")
        return bad
    p = Path(root) / C.rel(C.RESULTS / RESULT)
    if not p.is_file() or C.sha256_file(p) != (rec.get("diagnostic") or {}).get("sha256"):
        return ["the committed analysis is not the one the frozen coefficient binds"]
    bad, again = rederivation_problems(C.read_json(p), root)
    if again is not None and again["coefficient"].get("value") != w:
        bad.append(f"the diagnostic's rule now gives {again['coefficient'].get('value')}, the record {w}")
    if rec.get("design_sha256") != C.sha256_file(Path(root) / C.rel(C.DESIGN)):
        bad.append("the frozen coefficient was frozen under another design")
    return bad


# ---- rule revision r1 (the maintainer's decision of 2026-12-26 on the sealed result of 6d4abfaa) -------------------

REVISION_SCHEMA = "aadistill.stage1.module_output_supervision.rule_revision/v1"
R1_RESULT = "mos_diagnostic_r1.json"
R1_SCHEMA = "aadistill.stage1.module_output_supervision.diagnostic_r1/v1"
#: float32 unit roundoff (round to nearest): the a-priori rounding bounds of `loss_definition` and `reduction_checks`
U32 = 2.0 ** -24
#: the sealed criteria the revision turns into descriptive readings, each with the key of its historical threshold
DESCRIPTIVE = {"low_energy_error_share": "max", "single_unit_share": "max", "low_energy_gradient_share": "max",
               "batch_spread": "max", "point_cancellation": "min"}


#: the items revision r1 registered as open: each must stay present and is closed only with a basis (`closure_problems`)
REQUIRED_OPEN_ITEMS = ("joint_split_consistency",)


def _text(x) -> bool:
    return isinstance(x, str) and bool(x.strip())


def _utc_date(x) -> bool:
    from datetime import datetime
    if not _text(x):
        return False
    try:
        datetime.fromisoformat(x.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def closure_problems(res, root: Path = REPO) -> list[str]:
    """Why a RESOLVED item's ``resolution`` is not a basis (empty when it is): a maintainer decision (its text, who
    decided, a UTC date) or a measurement (its run, its record in the tree bound by sha256 and naming that run, the
    reading that resolves the item). No numerical threshold: what the basis says is the maintainer's to judge."""
    if not isinstance(res, dict) or not res:
        return ["RESOLVED without a resolution (a maintainer decision or a measurement)"]
    kind, bad = res.get("kind"), []
    if kind == "maintainer_decision":
        if not _text(res.get("decision")):
            bad.append("the decision's text is empty")
        if not _text(res.get("decided_by")):
            bad.append("the decision names nobody")
        if not _utc_date(res.get("decided_utc")):
            bad.append("the decision carries no UTC date")
        return bad
    if kind == "measurement":
        rec, sha = res.get("record"), res.get("sha256")
        p = Path(root) / rec if _text(rec) else None
        doc = None
        if p is None or not p.is_file():
            bad.append("the measurement record is not in the tree")
        elif sha != C.sha256_file(p):
            bad.append("the measurement record is not the bytes the resolution binds")
        else:
            try:
                doc = C.read_json(p)
            except ValueError:
                doc = {}
            if doc.get("run_id") != res.get("run_id"):
                bad.append(f"the measurement record names run {doc.get('run_id')!r}, not {res.get('run_id')!r}")
        #: the files the record references, when the resolution binds them: each in the tree with its bytes, and
        #: together exactly the files the record itself binds (its ``files_sha256``, by name)
        files = res.get("files")
        if files is not None:
            if not isinstance(files, dict) or not files:
                bad.append("the resolution's files are not a non-empty map of paths to sha256")
            else:
                for f, h in files.items():
                    q = Path(root) / f
                    if not q.is_file() or C.sha256_file(q) != h:
                        bad.append(f"{f} is not in the tree with the bytes the resolution binds")
                named = (doc or {}).get("files_sha256")
                if isinstance(named, dict) and {Path(f).name: h for f, h in files.items()} != named:
                    bad.append("the bound files are not the ones the measurement record binds")
        if not _text(res.get("run_id")):
            bad.append("the measurement names no run")
        if not _text(res.get("reading")):
            bad.append("the measurement's reading is empty")
        return bad
    return [f"resolution kind {kind!r} is neither a maintainer decision nor a measurement"]


def open_item_problems(rv: dict, root: Path = REPO) -> tuple[list[str], list[str]]:
    """The revision's items still OPEN, and the entries that are not well-formed: a required item missing (deleting
    an item never closes it), an empty or non-object entry, a status that is neither OPEN nor RESOLVED, a RESOLVED
    item without a basis (`closure_problems`)."""
    items = rv.get("open_items")
    still, bad = [], []
    if not isinstance(items, dict):
        bad.append("open_items is not an object")
        items = {}
    bad += [f"the required item {k} is missing (deleting an item never closes it)" for k in REQUIRED_OPEN_ITEMS
            if k not in items]
    for k, v in sorted(items.items()):
        if not isinstance(v, dict) or not v:
            bad.append(f"{k}: an empty or non-object entry")
            continue
        st = v.get("status")
        if st == "OPEN":
            still.append(k)
        elif st != "RESOLVED":
            bad.append(f"{k}: status {st!r} is neither OPEN nor RESOLVED")
        else:
            bad += [f"{k}: {x}" for x in closure_problems(v.get("resolution"), root)]
    return still, bad


def revision(root: Path = REPO) -> dict | None:
    """The maintainer's rule revision (``configs/.../rule_revision.json``), None without one."""
    p = Path(root) / C.rel(C.REVISION)
    return C.read_json(p) if p.is_file() else None


def _sealed_records(store_out: Path, d: dict) -> tuple[list[dict], list[dict], dict]:
    import numpy as np
    dd = Path(store_out) / "module_output_supervision"
    recs = [C.read_json(dd / "records" / f"step_{s:05d}.json") for s in d["diagnostic"]["batches"]["steps"]]
    return recs, [dict(np.load(dd / r["rows"]["file"])) for r in recs], C.read_json(dd / "report.json")


def loss_definition(recs: list[dict], npz: list[dict], width: int) -> dict:
    """Each term's value as the trainer computed it in the measurement (``passes.aux.module_by_term``) against the
    registered formula recomputed in float64 from the rows the statistics pass captured on its own
    (``sum_rows err / e64``, per (block, point)), and each batch's L_aux (the weights ``1 / (P L_p)`` and the step's
    KD-row divisor) likewise. Passed when every relative difference is within the a-priori float32 rounding bound of
    the trainer's arithmetic, ``(2 W + ROW_CHUNK + chunks + 3) u`` (``||s - t||^2`` and ``||t||^2`` each a float32 sum
    of ``W`` squares, the inverse and the product one rounding each, a chunk's sum of rows, the sum over chunks; the
    first-order bound for sums of non-negative float32 terms): derived from the arithmetic, never from the readings."""
    import numpy as np
    from aadistill.training.module_output import ROW_CHUNK
    per, ok = [], True
    for r, z in zip(recs, npz):
        n = int(r["batch"]["kd_total"])
        bound = (2 * int(width) + ROW_CHUNK + -(-n // ROW_CHUNK) + 3) * U32
        with np.errstate(divide="ignore", invalid="ignore"):
            ref = (z["err"] / z["e64"]).sum(axis=1)
        tr = np.array([float(r["passes"]["aux"]["module_by_term"][t]) for t in r["terms"]])
        pts = [t.split(":")[1] for t in r["terms"]]
        w = {p: 1.0 / (len(set(pts)) * pts.count(p)) for p in set(pts)}
        aux_tr = float(r["passes"]["aux"]["module_sum"]) / int(r["passes"]["aux"]["module_total"])
        aux_ref = float(sum(w[p] * v for p, v in zip(pts, ref))) / n
        fin = bool(np.isfinite(ref).all() and np.isfinite(tr).all() and ref.min() > 0)
        rel = float(np.max(np.abs(tr - ref) / ref)) if fin else None
        rel_aux = abs(aux_tr - aux_ref) / aux_ref if fin and aux_ref > 0 else None
        good = rel is not None and rel_aux is not None and rel <= bound and rel_aux <= bound + len(pts) * U32
        ok = ok and good
        per.append({"step": r["step"], "terms": len(pts), "max_term_relative_difference": rel,
                    "aux_relative_difference": rel_aux, "bound": bound, "passed": good})
    return {"passed": ok and bool(per), "per_batch": per, "width": int(width), "row_chunk": ROW_CHUNK,
            "rule": "the trainer's per-(block, point) values and L_aux against sum_rows ||s - t||^2 / ||t||^2 in "
                    "float64 from the statistics pass's own capture, within (2 W + ROW_CHUNK + chunks + 3) 2^-24"}


def reduction_checks(recs: list[dict]) -> dict:
    """From the records: each pass built the points it names (base none, the attention pass and the FFN pass one
    each, the whole term both); every (block, point) term exactly once (blocks x points); each module pass over the
    batch's KD rows (``module_total = kd_total``); its weighted sum the registered weights ``1 / (P L_p)`` over its own
    terms' values; the two point passes' values bit-identical to the whole term's (the same forward) and their sums
    adding up to it; no CE / KD in a module pass and no term in the base pass."""
    problems = []
    for r in recs:
        s, P, terms = r["step"], r["passes"], r["terms"]
        pts = sorted({t.split(":")[1] for t in terms})
        blocks = {t.split(":")[0] for t in terms}
        if len(set(terms)) != len(terms) or len(terms) != len(pts) * len(blocks):
            problems.append(f"batch {s}: the terms are not every (block, point) exactly once")
        w = {p: 1.0 / (len(pts) * sum(1 for t in terms if t.endswith(f":{p}"))) for p in pts}
        n = int(r["batch"]["kd_total"])
        for key, want in (("base", []), ("attention", ["attention"]), ("ffn", ["ffn"]), ("aux", pts)):
            x = P[key]
            if sorted(x.get("module_points") or []) != sorted(want):
                problems.append(f"batch {s}: the {key} pass built {x.get('module_points')}, not {want}")
            by = x.get("module_by_term") or {}
            if set(by) != {t for t in terms if t.split(":")[1] in want}:
                problems.append(f"batch {s}: the {key} pass's terms are not its points' every block")
            if key == "base":
                if by or float(x["module_sum"]) != 0.0:
                    problems.append(f"batch {s}: the base pass carries a module-output term")
                continue
            if int(x["module_total"]) != n or int(x["kd_total"]) != n:
                problems.append(f"batch {s}: the {key} pass is not over the batch's {n} KD rows")
            if float(x["ce_sum"]) != 0.0 or float(x["kd_sum"]) != 0.0:
                problems.append(f"batch {s}: the {key} pass carries CE / KD")
            ws = sum(w[t.split(":")[1]] * float(v) for t, v in by.items())
            if abs(ws - float(x["module_sum"])) > (len(terms) + 4) * U32 * abs(ws):
                problems.append(f"batch {s}: the {key} pass's sum is not its terms under the weights 1 / (P L_p)")
        for key in ("attention", "ffn"):
            mine = P[key].get("module_by_term") or {}
            if any(float(v) != float(P["aux"]["module_by_term"].get(t, float("nan"))) for t, v in mine.items()):
                problems.append(f"batch {s}: the {key} pass's term values are not the whole term's")
        tot = float(P["attention"]["module_sum"]) + float(P["ffn"]["module_sum"])
        if abs(tot - float(P["aux"]["module_sum"])) > (len(terms) + 4) * U32 * abs(tot):
            problems.append(f"batch {s}: the point passes' sums do not add up to the whole term's")
    return {"passed": not problems and bool(recs), "problems": problems}


def joint_split(recs: list[dict]) -> dict:
    """The whole term's pass against the two point passes' (``x = g_aux``, ``S = g_A + g_F``), from the Gram entries:
    the forward (term values, sums), and the gradient difference by norm, direction and parameter group -- readings
    that locate a difference, never a correctness verdict on their own."""
    out = []
    for r in recs:
        g = {k: float(v) for k, v in r["gram"]["whole"].items()}
        ss = g["aa"] + g["ff"] + 2 * g["af"]
        xs = (g["xx"] + ss - g["x_minus_s"]) / 2
        P = r["passes"]
        same = all(float(P[k]["module_by_term"][t]) == float(P["aux"]["module_by_term"][t])
                   for k in ("attention", "ffn") for t in P[k]["module_by_term"])
        tot = float(P["attention"]["module_sum"]) + float(P["ffn"]["module_sum"])

        def lin(e):
            return math.sqrt(max(float(e["x_minus_s"]), 0.0) / float(e["xx"])) if float(e["xx"]) > 0 else None
        bb = r["gram"]["by_block"]
        dsum = sum(float(v["x_minus_s"]) for v in bb.values())
        blocks = sorted((k for k in bb if k.isdigit()), key=int)
        out.append({
            "step": r["step"], "forward_terms_bit_identical": same,
            "forward_sum_relative_difference": abs(tot - float(P["aux"]["module_sum"])) / float(P["aux"]["module_sum"]),
            "linearity_rel_error": math.sqrt(max(g["x_minus_s"], 0.0) / g["xx"]),
            "norm_ratio_S_over_x": math.sqrt(ss / g["xx"]), "cos_x_S": xs / math.sqrt(g["xx"] * ss),
            "cos_difference_base": ((g["bx"] - g["ba"] - g["bf"]) / math.sqrt(g["x_minus_s"] * g["bb"])
                                    if g["x_minus_s"] > 0 and g["bb"] > 0 else None),
            "by_block": {k: {"linearity_rel_error": lin(bb[k]),
                             "difference_share": float(bb[k]["x_minus_s"]) / dsum if dsum > 0 else None}
                         for k in blocks},
            "by_category": {k: {"linearity_rel_error": lin(v),
                                "difference_share": float(v["x_minus_s"]) / dsum if dsum > 0 else None}
                            for k, v in r["gram"]["by_category"].items()}})
    keys = sorted(out[0]["by_block"], key=int) if out and out[0]["by_block"] else ["0"]
    first, last = keys[0], keys[-1]

    def rng(f):
        xs = [f(b) for b in out]
        xs = [x for x in xs if x is not None]
        return [min(xs), max(xs)] if xs else None
    return {"per_batch": out, "summary": {
        "forward_terms_bit_identical_every_batch": all(b["forward_terms_bit_identical"] for b in out),
        "linearity_rel_error": rng(lambda b: b["linearity_rel_error"]),
        "norm_ratio_S_over_x": rng(lambda b: b["norm_ratio_S_over_x"]), "cos_x_S": rng(lambda b: b["cos_x_S"]),
        "cos_difference_base": rng(lambda b: b["cos_difference_base"]),
        f"last_block_{last}_linearity": rng(lambda b: b["by_block"][last]["linearity_rel_error"]),
        f"first_block_{first}_linearity": rng(lambda b: b["by_block"][first]["linearity_rel_error"]),
        "first_two_blocks_difference_share": rng(lambda b: sum(b["by_block"][k]["difference_share"]
                                                                for k in sorted(b["by_block"], key=int)[:2]))}}


def _flips(lam: float, target: float) -> list[float]:
    """The median-rho interval inside which the two-digit rounding gives ``lam``: ``[target / (lam + q/2),
    target / (lam - q/2))``, ``q`` the rounding step at ``lam``."""
    q = float(Decimal(1).scaleb(Decimal(repr(lam)).adjusted() - 1))
    return [target / (lam + q / 2), target / (lam - q / 2)]


def proposal(sealed: dict, rv: dict, recs: list[dict], root: Path = REPO) -> dict:
    """The registered rule's arithmetic (``target / median_k rho_k``, two significant digits) on the sealed readings
    under the revised decision rule, against the maintainer's proposed value, with its sensitivity: the median
    interval that rounds to the same value, and the value from ``||g_A + g_F||`` in place of ``||g_aux||`` (the
    joint / split difference)."""
    rule = C.round_doc(root)["diagnostic"]["coefficient_rule"]
    target = float(rule["target_ratio"])
    rho = [b["geometry"]["rho_aux"] for b in sealed["batches"]]
    if not rho or any(r is None or not r > 0 for r in rho):
        return {"rule": rule["id"], "value": None, "status": "NO VALUE: a batch has no ratio"}
    med = statistics.median(rho)
    raw = target / med
    lam = round_sig(raw)
    rho_s = []
    for b, r in zip(sealed["batches"], recs):
        g = {k: float(v) for k, v in r["gram"]["whole"].items()}
        rho_s.append(b["geometry"]["rho_aux"] * math.sqrt((g["aa"] + g["ff"] + 2 * g["af"]) / g["xx"]))
    raw_s = target / statistics.median(rho_s)
    want = (rv.get("coefficient") or {}).get("proposal")
    return {"rule": rule["id"], "target_ratio": target, "rho_per_batch": rho, "rho_median": med, "raw": raw,
            "value": lam, "maintainer_proposal": want, "agrees_with_proposal": want == lam,
            "rounds_to_value_for_median_in": _flips(lam, target),
            "from_split_passes": {"rho_median": statistics.median(rho_s), "raw": raw_s, "value": round_sig(raw_s)},
            "rho_at_value": {"per_batch": [lam * r for r in rho], "median": lam * med},
            "status": "PROPOSED under rule revision r1: not frozen; freezing needs the maintainer's approval and every "
                      "open item resolved (diagnostic.py freeze)"}


def revise(root: Path = REPO) -> dict:
    """The revised analysis (r1) of the SEALED measurement: the sealed analysis (``results/mos_diagnostic.json``,
    bound by the revision by sha256) re-derived from its records under the identity it was made under (its design,
    implementation, inputs and run -- never this tree's in their place) and equal to it in full; then the revision's
    hard correctness checks on those records, the five former criteria as descriptive readings beside their
    historical thresholds, the joint / split localization, the rule's value against the maintainer's proposal, the
    open items, and whether this tree's identity is the sealed one (a coefficient is only ever applied to the
    computation that measured it)."""
    rv = revision(root)
    if rv is None or rv.get("schema") != REVISION_SCHEMA:
        raise C.MOSError(f"no rule revision at {C.rel(C.REVISION)}")
    sp = Path(root) / C.rel(C.RESULTS / RESULT)
    want_sha = rv["sealed"]["analysis_sha256"]
    if not sp.is_file() or C.sha256_file(sp) != want_sha:
        raise C.MOSError(f"{C.rel(C.RESULTS / RESULT)} is not the sealed analysis the revision binds "
                         f"({want_sha[:12]})")
    sealed = C.read_json(sp)
    want = sealed["identity"]
    if want.get("design_sha256") != rv["sealed"]["design_sha256"]:
        raise C.MOSError("the sealed analysis was made under another design than the revision names")
    if C.sha256_file(Path(root) / C.rel(C.DESIGN)) != want["design_sha256"]:
        raise C.MOSError("this tree's design file is not the sealed measurement's: its batches cannot be read here, "
                         "and the records are never re-stamped as another design's")
    again = analyze(Path(sealed["store"]), root, want=want)
    if normalized(again) != normalized(sealed):
        raise C.MOSError("the sealed analysis is not the derivation of its records under their own identity")
    d = C.read_json(Path(root) / C.rel(C.DESIGN))
    recs, npz, rep = _sealed_records(Path(sealed["store"]), d)
    width = int(rep["loaded"]["teacher"]["hidden_size"])
    crit = sealed["suitability"]["criteria"]
    hard = {
        "identity_and_evidence": {"passed": sealed["verification"]["ok"] and again["verification"]["ok"],
                                  "files": len(again["verification"]["files_sha256"]),
                                  "run_id": again["verification"]["run_id"],
                                  "rule": "every file re-verified under the sealed identity and bound by sha256; the "
                                          "sealed analysis re-derived equal in full"},
        "finite": {"passed": bool(crit["computable"]["passed"]), "value": crit["computable"]["value"],
                   "rule": "no refused batch, no non-finite gradient inner product, no zero / non-finite / "
                           "inverse-overflowing teacher energy (the sealed 'computable' criterion, still gating)"},
        "loss_definition": loss_definition(recs, npz, width),
        "reduction_weights_points_rows": reduction_checks(recs),
        "backward": {"passed": None, "cpu": rv["hard_checks"]["backward"]["cpu"],
                     "gpu": _gpu_backward(rv)}}
    desc = {k: {"value": crit[k]["value"], f"historical_{t}": crit[k][t], "historical_passed": crit[k]["passed"],
                "definition": rv["descriptive"][k]["definition"], "role": rv["descriptive"][k].get("note")
                or "descriptive: not a training-eligibility condition"}
            for k, t in DESCRIPTIVE.items()}
    open_items, item_problems = open_item_problems(rv, root)
    tree = expected_identity(root)
    return {"schema": R1_SCHEMA, "computed_utc": C.utc(),
            "revision": {"path": C.rel(C.REVISION), "sha256": C.sha256_file(Path(root) / C.rel(C.REVISION)),
                         "id": rv["id"]},
            "sealed": {"analysis": C.rel(C.RESULTS / RESULT), "sha256": want_sha, "store": sealed["store"],
                       "identity": want, "run_id": sealed["verification"]["run_id"],
                       "conclusion": sealed["coefficient"]["status"], "report_status": again["report_status"],
                       "engineering_cases": {k: c.get("status") for k, c in
                                             ((again.get("engineering") or {}).get("cases") or {}).items()}},
            "hard_checks": hard, "descriptive": desc, "joint_split": joint_split(recs),
            "coefficient": proposal(sealed, rv, recs, root), "open_items": open_items,
            "open_item_problems": item_problems,
            "tree_identity": {"equal": tree == want, "differing": _diff(tree, want)},
            "role": "the revised rule's reading of the sealed measurement; it changes no measurement and freezes "
                    "nothing"}


def _gpu_backward(rv: dict) -> str:
    """The backward check's GPU half as the revision's item states it: OPEN, or what resolved it."""
    items = rv.get("open_items") if isinstance(rv.get("open_items"), dict) else {}
    item = items.get("joint_split_consistency")
    if not isinstance(item, dict) or item.get("status") != "RESOLVED":
        return "OPEN: open_items.joint_split_consistency"
    res = item.get("resolution") if isinstance(item.get("resolution"), dict) else {}
    return (f"RESOLVED by {res.get('kind')} {res.get('run_id') or res.get('decided_by')} "
            f"({res.get('record') or 'the maintainer decision'}): open_items.joint_split_consistency")


def revised_problems(root: Path = REPO) -> tuple[list[str], dict | None]:
    """Why the revised analysis does not fund a freeze (empty when it does): it is committed and is the derivation of
    the sealed records now; the sealed report COMPLETE and its four engineering cases OK; every hard check passed;
    every open item RESOLVED; this tree's identity the sealed one; the rule's value the maintainer's proposal."""
    p = Path(root) / C.rel(C.RESULTS / R1_RESULT)
    if not p.is_file():
        return [f"no {C.rel(C.RESULTS / R1_RESULT)}: diagnostic.py revise --write"], None
    try:
        again = revise(root)
    except (C.MOSError, OSError, KeyError, ValueError) as exc:
        return [f"the revised analysis no longer derives: {exc}"], None
    bad = []
    if normalized(again) != normalized(C.read_json(p)):
        bad.append("the committed revised analysis is not the derivation of the sealed records now")
    if again["sealed"]["report_status"] != "COMPLETE":
        bad.append(f"the diagnostic's report is {again['sealed']['report_status']!r}, not COMPLETE")
    cases = again["sealed"]["engineering_cases"]
    if set(cases) != {"base_typical", "module_typical", "base_worst", "module_worst"} or any(
            v != "OK" for v in cases.values()):
        bad.append(f"the engineering cases are {cases}, not the four OK")
    bad += [f"hard check {k} failed" for k, v in again["hard_checks"].items() if v.get("passed") is False]
    if again["open_items"]:
        bad.append(f"open items not resolved: {again['open_items']} (each is RESOLVED in the revision by a recorded "
                   "decision or measurement before any freeze)")
    bad += [f"open item: {x}" for x in again.get("open_item_problems") or []]
    if not again["tree_identity"]["equal"]:
        bad.append(f"this tree's identity is not the sealed measurement's ({again['tree_identity']['differing']}): "
                   "the sealed rho is never applied to another computation")
    c = again["coefficient"]
    if c.get("value") is None or not c.get("agrees_with_proposal"):
        bad.append(f"the rule gives {c.get('value')!r}, the revision proposes {c.get('maintainer_proposal')!r}")
    return bad, again


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("analyze", "revise", "freeze"))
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
    if a.cmd == "revise":
        doc = revise()
        if a.write:
            from aadistill.training.train import _strict
            C.write_json(C.RESULTS / R1_RESULT, _strict(doc))
        bad, _ = (revised_problems() if a.write else ([], None))
        print(json.dumps({"hard_checks": {k: v.get("passed") for k, v in doc["hard_checks"].items()},
                          "coefficient": doc["coefficient"].get("value"), "status": doc["coefficient"]["status"],
                          "open_items": doc["open_items"], "tree_identity_equal": doc["tree_identity"]["equal"],
                          "freeze_refused_because": bad}, indent=1))
        return 0
    doc = freeze(a.decision or "")
    C.write_json(C.COEFFICIENT, doc)
    print(f"wrote {C.rel(C.COEFFICIENT)}: weight {doc['weight']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
