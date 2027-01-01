#!/usr/bin/env python3
"""The robust recipe's analysis for its single-arm training session (kind ``moi_robust_train``): the registered
decision of ``robust_recipe_design.json :: analysis`` (the hybrid design's analysis, registered 2026-12-27 and inherited
unchanged), and two descriptive readings the maintainer asked for (2026-12-29): the training losses and the resources.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/robust_analysis.py \\
        --evidence <scr>/store/out --run <run id> [--write]

``--evidence``: the session's secured evidence; the robust arm's set of each mode is the one
``<unit>/<mode dir>/generations`` under it, its training log ``<unit>/train/train_log.jsonl``. ``--run``: the run whose
records (``runs/<run>/runtime/session.json``, ``closeout/billing.json``) give its time and cost.

1. **The registered decision** (`analysis.py`'s reading of the hybrid's pair, one arm per session): per mode the
   570-item static fluid core of the robust arm against the COMPLETED Q24 + MOS seed-20260726 unit's sealed sets (as
   MOS's analysis read them, `analysis.seed1_sets`, never regenerated), both under one protocol digest; delta, the
   two-sided group-level paired sign-flip test (B = 100,000), the 95% group-bootstrap interval over the 558
   independence groups, Holm m = 1, the non-thinking pair tested only if the thinking pair rejects
   (`single_operator_budget.analysis.decide`); ``<X>_BETTER`` / ``NOT_DISTINGUISHED``, never equivalence. Every
   eval-set-1 unit, axis, termination and generated-token count is reported beside it, descriptive.
2. **Repeatability** (registered against Q24 + MOS seed 20260801): that unit has no sealed set (its training was
   cancelled and its save points retired, ``storage/retirement_round1_savepoints.json``), so it is NOT_COMPUTED;
   nothing stands in for it.
3. **Losses** (descriptive process diagnostics; the decision never reads them): window means of every logged
   training loss of both runs over ten equal step windows, and their validation readings at the same steps. The full
   MOS is compared with the comparator's MOS (both every term); the robust MOS (the optimized term) and the excluded
   terms exist for the robust arm only.
4. **Resources** (descriptive): parameters and their allocation, training FLOPs per token, executed positions, step
   time, CUDA memory, wall-clock and cost of both runs, from their records.

Scope: a unified rule, not identical weights (λ 7.2 over 68 terms against 3.8 over 72); a similar parameter count, a
different compute (FLOPs per token 1.114 x); a method iteration (the rule was set after diagnosing the failed hybrid
training), one seed; eval-set-1 is development-exposed.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import analysis as A  # noqa: E402
from stages.multi_operator_initialization import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.multi_operator_initialization.robust_analysis/v1"
RESULT = C.RESULTS / "moi_robust_analysis.json"
RETIREMENT = C.LOGS / "storage" / "retirement_round1_savepoints.json"
WINDOWS = 10


class AnalysisError(RuntimeError):
    pass


def design(root: Path = C.REPO) -> dict:
    return C.read_json(Path(root) / C.rel(C.ROBUST_RECIPE))


def _arm(d: dict) -> tuple[str, str, int]:
    pairs = [tuple(p) for p in d["analysis"]["comparisons"]]
    if len(pairs) != 1:
        raise AnalysisError(f"the design registers {len(pairs)} pairs; this analysis reads one")
    arm, ref = pairs[0]
    seeds = [int(s) for s in d["arms"][arm]["seeds"]]
    if seeds != [A.SEED1]:
        raise AnalysisError(f"the arm registers seeds {seeds}; this analysis reads {A.SEED1}")
    return arm, ref, seeds[0]


def comparator(root: Path = C.REPO) -> dict:
    """The comparator unit's records: its training run's evidence beside MOS's plans (``baseline.comparator``)."""
    b = design(root)["baseline"]["comparator"]
    logs = (Path(root) / b["training_plan"]).parents[1]
    return {"unit": b["unit"], "run": b["training_run"], "run_dir": logs / "runs" / b["training_run"],
            "evidence": logs / "runs" / b["training_run"] / "evidence" / b["unit"]}


def repeatability(root: Path = C.REPO) -> dict:
    """The registered repeatability reading, or why it cannot be computed (never a substitute)."""
    s2 = C.seed2(root)
    rec = Path(root) / C.rel(RETIREMENT)
    doc = C.read_json(rec) if rec.is_file() else {}
    retired = [o.get("name") or o.get("prefix") for o in doc.get("objects", []) if s2["unit"] in json.dumps(o)]
    return {"status": "NOT_COMPUTED", "unit": s2["unit"],
            "why": (f"{s2['unit']} has no sealed set: its training was cancelled before step 9,701 and its save points "
                    f"were retired ({C.rel(rec)}: {len(retired)} object(s) of the unit)"
                    if retired else f"no sealed set of {s2['unit']} exists"),
            "registered": design(root)["analysis"]["repeatability"]["what"]}


def decision(evidence: Path, root: Path = C.REPO, tmp: Path | None = None) -> dict:
    from stages.ffn_attention_allocation import analysis as FA
    from stages.single_operator_budget import analysis as SA
    from stages.teacher_parent_initialization import analysis as TA
    d = design(root)
    arm, ref, seed = _arm(d)
    unit = f"{arm}-s{seed}"
    primary = TA.registered_items(d)
    groups = TA.independence_groups(primary, d)
    modes = {m: v["dir"] for m, v in d["evaluation"]["protocol"]["modes"].items()}
    if modes != A.mode_dirs(root):
        raise AnalysisError(f"the robust design's modes {modes} are not the hybrid design's {A.mode_dirs(root)}")
    ref_sets = A.seed1_sets(root)
    owned = tempfile.TemporaryDirectory(prefix="moi_robust_analysis_") if tmp is None else None
    tmp = Path(owned.name) if owned else Path(tmp)
    try:
        y, desc, items = {}, {}, FA.eval_items()
        for mode, sub in modes.items():
            dirs = {arm: FA.find_set(Path(evidence), unit, sub), ref: ref_sets[mode]}
            dig = {a: A._complete_digest(gd) for a, gd in dirs.items()}
            if len(set(dig.values())) != 1:
                raise AnalysisError(f"{mode}: the two arms' sets were generated under different protocols: {dig}")
            for a, gd in dirs.items():
                r = FA.read_set(gd, primary, tmp / f"{a}_{mode}")
                y.setdefault(a, {}).setdefault(mode, {})[seed] = r["static"]
                desc.setdefault(mode, {})[a] = {
                    "label": r["label"], "generations": str(gd), "protocol_digest": dig[a],
                    "static_core": {"n": len(r["static"]), "correct": sum(r["static"].values()),
                                    "accuracy_pct": SA._pp(sum(r["static"].values()) / len(primary))},
                    "by_axis": TA.by_axis(None, r["static_rows"]),
                    "interactive_episodes": {"n": len(r["interactive"]), "correct": sum(r["interactive"].values())},
                    "eval_set_1": FA.full_set(gd, tmp / f"{a}_{mode}_full", items),
                    "terminations": r["terminations"], "generated_tokens": FA.generated_tokens(Path(gd), primary)}
        return {"arms": {arm: unit, ref: C.source(root)["unit"]}, "seed": seed, "n_items": len(primary),
                "n_groups": len(groups), "decision": SA.decide(y, [(arm, ref)], groups, [seed]),
                "descriptive": desc}
    finally:
        if owned:
            owned.cleanup()


def _log(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def _mean(rows: list[dict], f) -> float | None:
    v = [f(r) for r in rows]
    v = [x for x in v if x is not None]
    return round(sum(v) / len(v), 6) if v else None


def _robust_row(r: dict) -> dict:
    diag = r.get("module_diagnostic") or {}
    bp = diag.get("by_point") or {}
    ex = (diag.get("diagnosed_terms") or {}).get("ffn") or []
    layer = (r.get("module_by_point_layer") or {}).get("ffn") or {}
    return {"ce": r["ce"], "kd": r["kd"], "mos_robust": r["module"], "mos_full": diag.get("mos_full"),
            "attention": (bp.get("attention") or {}).get("full"), "ffn_retained": (bp.get("ffn") or {}).get("retained"),
            "ffn_excluded": (bp.get("ffn") or {}).get("excluded"), "ffn_full": (bp.get("ffn") or {}).get("full"),
            **{f"ffn_{k}": layer.get(str(k)) for k in ex}}


def _ref_row(r: dict) -> dict:
    bp = r.get("module_by_point") or {}
    return {"ce": r["ce"], "kd": r["kd"], "mos_full": r["module"], "attention": bp.get("attention"),
            "ffn_full": bp.get("ffn")}


def _windows(rows: list[dict], total: int, read) -> list[dict]:
    edges = [round(i * total / WINDOWS) for i in range(WINDOWS + 1)]
    out = []
    for lo, hi in zip(edges, edges[1:]):
        w = [read(r) for r in rows if lo < r["step"] <= hi]
        if w:
            out.append({"steps": [lo + 1, hi], "rows": len(w), **{k: _mean(w, lambda x, k=k: x[k]) for k in w[0]}})
    return out


def _val(rows: list[dict], robust: bool) -> dict:
    out = {}
    for r in rows:
        v = {"val_ce": r.get("val_ce"), "val_kd": r.get("val_kd")}
        if robust:
            diag = r.get("val_module_diagnostic") or {}
            bp = diag.get("by_point") or {}
            layer = (r.get("val_module_by_point_layer") or {}).get("ffn") or {}
            v.update(val_mos_robust=r.get("val_module"), val_mos_full=diag.get("mos_full"),
                     val_attention=(bp.get("attention") or {}).get("full"),
                     val_ffn_retained=(bp.get("ffn") or {}).get("retained"),
                     val_ffn_excluded=(bp.get("ffn") or {}).get("excluded"),
                     **{f"val_ffn_{k}": layer.get(str(k)) for k in (diag.get("diagnosed_terms") or {}).get("ffn", [])})
        else:
            v.update(val_mos_full=r.get("val_module"), val_attention=(r.get("val_module_by_point") or {}).get("attention"),
                     val_ffn_full=(r.get("val_module_by_point") or {}).get("ffn"))
        out[int(r["step"])] = v
    return out


def _ratio(a, b):
    return None if a is None or not b else round(a / b, 4)


def losses(robust_log: Path, ref_log: Path) -> dict:
    rl, fl = _log(robust_log), _log(ref_log)
    total = next(r["total_steps"] for r in rl if r["event"] == "run_start")
    if total != next(r["total_steps"] for r in fl if r["event"] == "run_start"):
        raise AnalysisError("the two runs were planned for different step counts")
    rs = [r for r in rl if r["event"] == "train_step"]
    fs = [r for r in fl if r["event"] == "train_step"]
    rw, fw = _windows(rs, total, _robust_row), _windows(fs, total, _ref_row)
    #: each ratio over the steps BOTH runs logged in the window, so a window one run has only begun is never
    #: compared with the other's whole window
    common = {r["step"] for r in rs} & {r["step"] for r in fs}
    rc = {tuple(w["steps"]): w for w in _windows([r for r in rs if r["step"] in common], total, _robust_row)}
    fc = {tuple(w["steps"]): w for w in _windows([r for r in fs if r["step"] in common], total, _ref_row)}
    ratios = [{"steps": list(s), "rows": rc[s]["rows"],
               **{k: _ratio(rc[s].get(k), fc[s].get(k)) for k in ("ce", "kd", "mos_full", "attention", "ffn_full")}}
              for s in rc if s in fc]
    rv, fv = (_val([r for r in log if r["event"] == "eval_result"], robust) for log, robust in ((rl, True), (fl, False)))
    first, last = (rw[0], rw[-1]) if rw else ({}, {})
    keys = [k for k in first if k not in ("steps", "rows")]
    return {"total_steps": total, "logged_steps": {"robust": len(rs), "comparator": len(fs)},
            "last_logged_step": {"robust": rs[-1]["step"] if rs else None, "comparator": fs[-1]["step"] if fs else None},
            "first_row": {"robust": _robust_row(rs[0]) if rs else None, "comparator": _ref_row(fs[0]) if fs else None},
            "windows": {"robust": rw, "comparator": fw, "robust_over_comparator": ratios},
            "first_to_last_window": {k: {"first": first.get(k), "last": last.get(k),
                                         "relative_change": _ratio(last.get(k), first.get(k))} for k in keys},
            "validation": {"robust": rv, "comparator": fv, "common_steps": sorted(set(rv) & set(fv))},
            "reading": "window means of the logged training rows (every 10 steps) and the validation readings; "
                       "descriptive process diagnostics: the registered decision never reads them. full MOS is every "
                       "term of each model (the robust arm's diagnostic aggregate, the comparator's optimized term); "
                       "the two models' module outputs are different functions, so the values are not the same "
                       "quantity on the same model"}


def _train_resources(log: Path, root: Path = C.REPO) -> dict:
    """The run's resources from its log; its training scale exact (`shared.training_exposure`: the terminal record's
    consumed count on the frozen pack, equal to every logged step), never the last periodic row's counter."""
    from shared import training_exposure as TX
    rows = _log(log)
    steps = [r for r in rows if r["event"] == "train_step"]
    probes = [p for r in rows if r["event"] == "memory_probe" for p in r.get("phases", [])]
    end = next((r for r in rows if r["event"] == "run_end"), None)
    sec = [r["seconds"] for r in steps if r.get("seconds") is not None]
    return {"steps_logged": len(steps), "run_end": end and {"steps": end.get("steps"), "seconds": end.get("seconds")},
            "exposure": TX.from_train_dir(Path(log).parent, root),
            "last_logged_step": steps[-1].get("step") if steps else None,
            "step_seconds": {"mean": round(statistics.fmean(sec), 3) if sec else None,
                             "median": round(statistics.median(sec), 3) if sec else None,
                             "note": "a sample: the logged rows' own step seconds (every 10th step, the optimizer step "
                                     "alone), not the exact mean of every step"},
            "cuda_memory_gib": {"max_allocated_logged": max((r.get("gpu_mem_gb") or 0) for r in steps) if steps else None,
                                "max_reserved_logged": max((r.get("gpu_mem_reserved_gb") or 0) for r in steps)
                                if steps else None,
                                "probe_peak_allocated": max((p.get("peak_allocated_gib") or 0) for p in probes)
                                if probes else None,
                                "probe_peak_reserved": max((p.get("peak_reserved_gib") or 0) for p in probes)
                                if probes else None,
                                "probe_min_device_free": min((p.get("device_free_gib") or 0) for p in probes)
                                if probes else None,
                                "device_total": probes[0].get("device_total_gib") if probes else None}}


def _money(run_dir: Path) -> dict:
    s = Path(run_dir) / "runtime" / "session.json"
    b = Path(run_dir) / "closeout" / "billing.json"
    cost = C.read_json(s).get("cost") if s.is_file() else None
    bill = C.read_json(b) if b.is_file() else {}
    return {"session_cost": cost, "recorded_all_in_usd": bill.get("recorded_all_in_usd"),
            "reconciliation": bill.get("status"), "billing_record": C.rel(b) if b.is_file() else None}


def resources(robust_log: Path, robust_run: Path, root: Path = C.REPO) -> dict:
    st = C.read_json(Path(root) / C.rel(C.STRUCTURE))
    hy, cp = st["hybrid"]["final"], st["comparator"]

    def alloc(m: dict) -> dict:
        att = sum(v for k, v in m["modules"].items() if k.startswith("attention."))
        ffn = sum(v for k, v in m["modules"].items() if k.startswith("ffn."))
        emb = m["modules"].get("embedding (tied head)", 0)
        return {"num_parameters": m["num_parameters"], "trainable_parameters": m["trainable_parameters"],
                "attention": att, "ffn": ffn, "embedding_tied_head": emb,
                "norms": m["num_parameters"] - att - ffn - emb, "geometry": m["geometry"],
                "training_flops_per_token": m["training_flops_per_token"]["with_attention"]}

    ref = comparator(root)
    rt, ft = _train_resources(robust_log, root), _train_resources(ref["evidence"] / "train" / "train_log.jsonl", root)
    ha, ca = alloc(hy), alloc(cp)
    return {"robust": {**ha, **rt, "money": _money(robust_run)},
            "comparator": {**ca, **ft, "money": _money(ref["run_dir"]), "run": ref["run"]},
            "differences": {"parameters": ha["num_parameters"] - ca["num_parameters"],
                            "parameters_relative": round(ha["num_parameters"] / ca["num_parameters"] - 1, 5),
                            "attention": ha["attention"] - ca["attention"], "ffn": ha["ffn"] - ca["ffn"],
                            "training_flops_per_token_ratio": round(ha["training_flops_per_token"]
                                                                   / ca["training_flops_per_token"], 5),
                            "step_seconds_mean_ratio": _ratio(rt["step_seconds"]["mean"], ft["step_seconds"]["mean"]),
                            "run_seconds_ratio": _ratio((rt["run_end"] or {}).get("seconds"),
                                                        (ft["run_end"] or {}).get("seconds"))},
            "flops_note": hy["flops_note"],
            "scope": "the same packed sequences, steps and executed positions (step- and token-matched), not "
                     "FLOPs-matched; parameter counts close, compute not equal"}


def run(evidence: Path, run_id: str, root: Path = C.REPO) -> dict:
    d = design(root)
    arm, _ref, seed = _arm(d)
    unit = f"{arm}-s{seed}"
    log = Path(evidence) / unit / "train" / "train_log.jsonl"
    if not log.is_file():
        raise AnalysisError(f"{log}: the robust arm's training log is not in the evidence")
    run_dir = Path(root) / C.rel(C.LOGS) / "runs" / run_id
    return {"schema": SCHEMA, "computed_utc": C.utc(), "run": run_id,
            "registered": {k: d["analysis"][k] for k in ("comparisons", "primary", "key_secondary", "statistic", "test",
                                                         "effect_interval", "multiplicity", "decision", "scope",
                                                         "caveats", "question")},
            **decision(evidence, root), "repeatability": repeatability(root),
            "losses": losses(log, comparator(root)["evidence"] / "train" / "train_log.jsonl"),
            "resources": resources(log, run_dir, root),
            "role": "the registered decision recomputed from the sealed sets; repeatability, losses and resources are "
                    "descriptive; nothing here is equivalence, a FLOPs-matched comparison or a multi-seed claim"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    doc = run(Path(a.evidence), a.run)
    if a.write:
        C.write_json(RESULT, doc)
    print(json.dumps({m: {k: {kk: v.get(kk) for kk in ("status", "delta", "p_two_sided", "verdict")}
                          for k, v in doc["decision"][m].items() if not k.startswith("_")} for m in ("H-T", "H-N")},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
