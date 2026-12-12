#!/usr/bin/env python3
"""V3-MSE-R's formal result against R's same-seed unit (maintainer 2026-12-12; $0, dev box).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/v3_mse_result.py [--store <V3's secured store/out>] [--write]

Everything is read from the committed evidence and the secured stores, and re-derived here:

* **the units**: V3-MSE-R's one committed completed training (the kind's run whose evidence holds the unit's final;
  refused when none or more than one distinct final exists) and R's seed-20260726 unit (the training design's
  comparator, never retrained or re-evaluated), each read as its registered result
  (`depth_end_residual_selection.analysis.condition_check`: the final complete and the registered one, both modes'
  sets complete and bound to it, the committed evidence byte-identical to the store read; the files scored re-checked
  after the scoring);
* **eval-set-1, both modes**: the 570-item static fluid formal core (558 independence groups): each unit's accuracy,
  V3-MSE-R - R as the paired per-item difference with its percentile 95% group-bootstrap interval
  (`single_operator_budget.analysis._paired`), the correctness transitions by axis and task family with the wrong
  answer's termination (`depth_margin_selection.mix_training.item_changes`); every other capability unit and the
  behaviour unit's terminations from the committed formal reports; the terminations and context-limit hits of the
  core and of the whole set;
* **decoding**: per mode and unit, the generated tokens, the runs' wall time, the aggregate decode rate and the
  per-turn decode rate (generated tokens / (seconds - time to first token)) and time to first token, from the sealed
  generation records -- the same engine, protocol and card for both units; the KV cache and decode work per token
  (36 logical layers against R's 16) are structural;
* **training**: V3-MSE-R's training log -- the loss curve (CE, KD, hidden-state MSE, weighted total, gradient norm, LR),
  the validation readings with the hidden-state probe of all 36 logical layers at each validation, the first steps'
  memory phases, step times, save points; R's validation curve and step times beside it;
* **the gradient monitor**: step 0 (the diagnostic's records, reused) and the six training nodes, both fixed batches:
  rho, cos and C_total for the whole model, the 16 blocks and the parameter categories (squared-norm shares), and per
  logical layer the relative error, cosine, norm ratio and direct auxiliary share; each node's time and memory;
* **block 14** (teacher layer 25, logical layers 24-32, executed nine times): per execution, the hidden-state probe at
  each validation and the monitor's per-layer states, and whether the error still grows with the execution index;
* **money**: every attempt of the kind, from its closeout.

Descriptive and exploratory (one seed, maintainer 2026-12-12): no test, winner, promotion threshold, second seed or
baseline replacement. V3-MSE-R against R measures recurrent execution and the hidden-state term TOGETHER (no V2-R);
no gain is attributed to the term alone.
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_recurrence import v3_mse_training as VT  # noqa: E402

SCHEMA = "aadistill.stage1.depth_recurrence.v3_mse_r_result/v1"
ARM, KIND, SEED = VT.ARM, VT.KIND, VT.SEED
UNIT = f"{ARM}-s{SEED}"
MODES = ("H-T", "H-N")
DIRS = {"H-T": "evaluation_thinking", "H-N": "evaluation_non_thinking"}
RESULT = VT.LOGS / "results" / "v3_mse_r_result.json"
STEP0 = VT.STEP0


class ResultError(RuntimeError):
    pass


def rel(p: Path) -> str:
    p = Path(p)
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def _expand(p: str | Path) -> Path:
    import os
    return Path(os.path.expanduser(str(p)))


def registration(root: Path = REPO) -> dict:
    """V3-MSE-R's own completed training: the one committed run of its kind whose evidence holds the unit's final."""
    hits: dict[str, list[Path]] = {}
    for run in sorted((Path(root) / rel(VT.LOGS) / "runs").glob(f"{KIND}_*")):
        fp = run / "evidence" / UNIT / "final.json"
        if fp.is_file():
            sha = (json.loads(fp.read_text()).get("files_sha256") or {}).get("model.safetensors")
            if sha:
                hits.setdefault(sha, []).append(run)
    if len(hits) != 1:
        raise ResultError(f"V3-MSE-R needs exactly one completed final among its committed runs, found {len(hits)}")
    sha, runs = next(iter(hits.items()))
    return {"final_sha256": sha, "evidence_dir": runs[-1] / "evidence" / UNIT, "training_run": runs[-1].name,
            "store": _expand(f"~/aad-artifacts/stage1_depth_recurrence/{runs[-1].name}/store/out")}


def units(store: Path | None = None, root: Path = REPO) -> dict:
    c = VT.read_json(Path(root) / rel(VT.DESIGN))["comparator"]
    v = registration(root)
    return {"R": {"arm": c["arm"], "final_sha256": c["final_sha256"], "evidence_dir": Path(root) / c["evidence_dir"],
                  "store": _expand(c["secured_evaluation"]), "training_run": c["training_run"]},
            "V3": {"arm": ARM, "final_sha256": v["final_sha256"], "evidence_dir": v["evidence_dir"],
                   "store": Path(store) if store else v["store"], "training_run": v["training_run"]}}


# ---- training ------------------------------------------------------------------------------------------------------

def _rows(evidence_dir: Path) -> list[dict]:
    p = Path(evidence_dir) / "train/train_log.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _q(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, round(q * (len(xs) - 1))))]


def training(evidence_dir: Path) -> dict:
    """The training log, read whole: the logged steps (every 10th), 1,000-step windows, validations with the
    hidden-state probe, memory probes, step times, save points, the run's end."""
    rows = _rows(evidence_dir)
    ts = [r for r in rows if r.get("event") == "train_step"]
    keys = ("loss", "ce", "kd", "hidden", "grad_norm", "lr")
    curve = [{"step": r["step"], **{k: r.get(k) for k in keys}} for r in ts]
    win = collections.defaultdict(list)
    for r in ts:
        win[(int(r["step"]) - 1) // 1000].append(r)

    def mean(v, k):
        xs = [x[k] for x in v if x.get(k) is not None]
        return round(statistics.fmean(xs), 6) if xs else None
    windows = [{"steps": f"{1000 * k + 1}-{min(1000 * (k + 1), 9701)}", "n_logged": len(v),
                **{k2: mean(v, k2) for k2 in ("loss", "ce", "kd", "hidden", "grad_norm")}} for k, v in sorted(win.items())]
    ev = [r for r in rows if r.get("event") == "eval_result" and r.get("val_set") == "val"]
    validation = [{"step": r["step"], "val_ce": r.get("val_ce"), "val_kd": r.get("val_kd"), "val_ppl": r.get("val_ppl"),
                   "state_probe": (r.get("state_probe") or {}).get("by_layer")} for r in ev]
    secs = [float(r["seconds"]) for r in ts if r.get("seconds") is not None]
    end = next((r for r in rows if r.get("event") == "run_end"), None)
    probes = [{"step": r["step"], "phases": r["phases"]} for r in rows if r.get("event") == "memory_probe"]
    hidden_layers = {r["step"]: r.get("hidden_by_layer") for r in ts if r.get("hidden_by_layer")
                     and int(r["step"]) % 500 == 0}
    return {"logged_steps": len(ts), "curve": curve, "windows": windows, "validation": validation,
            "hidden_by_layer_every_500": hidden_layers,
            "step_seconds": {"median": _q(secs, 0.5), "p95": _q(secs, 0.95), "max": max(secs) if secs else None,
                             "n": len(secs), "basis": "each logged step's own seconds (every 10th step)"},
            "run_seconds": end.get("seconds") if end else None, "steps": end.get("steps") if end else None,
            "memory_probes": probes,
            "peak_allocated_gib": max((r.get("gpu_mem_gb") or 0) for r in ts) if ts else None,
            "peak_reserved_gib": max((r.get("gpu_mem_reserved_gb") or 0) for r in ts) if ts else None,
            "checkpoints": [r["step"] for r in rows if r.get("event") == "checkpoint_saved"],
            "execution_options": next((r for r in rows if r.get("event") == "execution_options"), None),
            "nonfinite_refused": [r for r in rows if r.get("event") == "nonfinite_refused"],
            "memory_oom": [r for r in rows if r.get("event") == "memory_oom"]}


# ---- the gradient monitor ----------------------------------------------------------------------------------------

def _node(step: int, batches: dict, seconds=None, memory=None, source=None) -> dict:
    out = {"step": int(step), "seconds": seconds, "memory": memory, "source": source, "batches": {}}
    for name, b in sorted(batches.items()):
        if b.get("failed"):
            out["batches"][name] = {"failed": b["failed"]}
            continue
        out["batches"][name] = {
            "losses": b.get("losses"), "kd_positions": b.get("kd_positions"),
            "whole": b["whole"],
            "blocks": {k: v for k, v in b["blocks"].items()},
            "categories": b["categories"], "logical_layers": b["logical_layers"]}
    return out


def monitor(evidence_dir: Path, root: Path = REPO) -> dict:
    """Step 0 (the diagnostic's records at R's untrained init, reused) and every training node, both fixed batches."""
    s0 = VT.read_json(Path(root) / rel(STEP0))
    nodes = [_node(0, s0["batches"], source=rel(STEP0))]
    for r in _rows(evidence_dir):
        if r.get("event") == "gradient_monitor":
            nodes.append(_node(r["step"], r["batches"], r.get("seconds"), r.get("memory"), "train_log.jsonl"))
    summary = []
    for n in nodes:
        for name, b in n["batches"].items():
            if "whole" not in b:
                summary.append({"step": n["step"], "batch": name, "failed": b.get("failed")})
                continue
            w = b["whole"]
            summary.append({"step": n["step"], "batch": name, "rho": w.get("rho"), "cos": w.get("cos"),
                            "cos_total": w.get("cos_total"),
                            "block14": {k: b["blocks"]["14"].get(k) for k in ("rho", "cos", "base_sq_share",
                                                                              "aux_sq_share")},
                            "block15": {k: b["blocks"]["15"].get(k) for k in ("rho", "cos", "base_sq_share",
                                                                              "aux_sq_share")},
                            "losses": b.get("losses")})
    return {"nodes": nodes, "summary": summary,
            "overhead": {"seconds": [n["seconds"] for n in nodes[1:]],
                         "memory": [n["memory"] for n in nodes[1:]]}}


def block14(train: dict, mon: dict, sched: list[int]) -> dict:
    """Block 14's executions (the logical layers it runs at, in order): the probe's relative error, cosine and norm
    ratio at each validation, and the monitor's per-layer states at each node; per reading, the error's change from
    the first execution to the last and how many consecutive executions increase it."""
    layers = [p for p, b in enumerate(sched) if b == 14]

    def trend(vals: list[float]) -> dict:
        ups = sum(1 for a, b in zip(vals, vals[1:]) if b > a)
        return {"first": vals[0], "last": vals[-1], "last_over_first": (vals[-1] / vals[0]) if vals[0] else None,
                "increasing_steps": ups, "of": len(vals) - 1, "monotone_increasing": ups == len(vals) - 1}
    probe = []
    for v in train["validation"]:
        by = v.get("state_probe") or {}
        if not all(str(p) in by for p in layers):
            continue
        err = [by[str(p)]["rel_sq_err"] for p in layers]
        cos = [by[str(p)]["cosine"] for p in layers]
        ratio = [by[str(p)]["student_norm"] / by[str(p)]["teacher_norm"] for p in layers]
        probe.append({"step": v["step"], "rel_sq_err": err, "cosine": cos, "norm_ratio": ratio,
                      "error_trend": trend(err), "cosine_first_last": [cos[0], cos[-1]]})
    nodes = []
    for n in mon["nodes"]:
        for name, b in n["batches"].items():
            ll = b.get("logical_layers") or {}
            if not all(str(p) in ll for p in layers):
                continue
            err = [ll[str(p)]["rel_sq_err"] for p in layers]
            nodes.append({"step": n["step"], "batch": name, "rel_sq_err": err,
                          "cosine": [ll[str(p)]["cosine"] for p in layers],
                          "norm_ratio": [ll[str(p)]["norm_ratio"] for p in layers],
                          "direct_aux_share": [ll[str(p)]["direct_aux_share"] for p in layers],
                          "error_trend": trend(err)})
    return {"logical_layers": layers, "executions": len(layers), "probe": probe, "monitor": nodes}


# ---- decoding -------------------------------------------------------------------------------------------------------

def decoding(store: Path, arm: str) -> dict:
    """Per mode: the static fluid unit's sealed turns and runs (its summary's run seconds), and the capability units
    pooled (their run record's seconds): generated tokens, the aggregate decode rate over the runs' wall time, the
    per-turn decode rate (generated tokens / (seconds - time to first token)) and the time to first token."""
    out = {}
    for m, sub in DIRS.items():
        ed = Path(store) / f"{arm}-s{SEED}" / sub
        gd = ed / "generations"

        def turns_of(files):
            toks, rates, ttft, n = 0.0, [], [], 0
            for f in files:
                for line in f.read_text().splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    for t in rec.get("turns") or [rec]:
                        g, s_, f0 = t.get("generated_tokens"), t.get("seconds"), t.get("ttft_seconds")
                        if g is None or s_ is None:
                            continue
                        n += 1
                        toks += float(g)
                        if f0 is not None:
                            ttft.append(float(f0))
                            if float(s_) - float(f0) > 0 and g:
                                rates.append(float(g) / (float(s_) - float(f0)))
            return toks, rates, ttft, n

        def block(files, wall):
            toks, rates, ttft, n = turns_of(files)
            return {"turns": n, "generated_tokens": int(toks), "run_wall_seconds": wall,
                    "aggregate_tokens_per_second": round(toks / wall, 1) if wall else None,
                    "per_turn_decode_tokens_per_second_median": round(_q(rates, 0.5), 2) if rates else None,
                    "ttft_seconds_median": round(_q(ttft, 0.5), 3) if ttft else None}
        fluid = sorted(gd.glob("fluid_reasoning_*.jsonl"))
        fwall = None
        for f in fluid:
            sj = gd / f.name.replace(".jsonl", ".summary.json")
            if sj.is_file():
                fwall = (fwall or 0.0) + sum(float(r.get("seconds") or 0) for r in json.loads(sj.read_text()).get("runs") or [])
        cap = sorted(gd.glob("stage3_capability_*.jsonl"))
        cwall = sum(float(json.loads(c.read_text()).get("seconds") or 0) for c in ed.glob("capability_run.*.json")) or None
        out[m] = {"static_fluid": block(fluid, fwall), "capability_units": block(cap, cwall)}
    return out


def kv_cache(store: Path, arm: str) -> dict:
    """Per mode and evaluation run log: the engine's measured KV cache (vLLM's own lines: the memory it gave the cache,
    the tokens that fit, the concurrency at the 8,192-token context)."""
    import re
    pat = {"kv_cache_memory_gib": r"Available KV cache memory: ([0-9.]+) GiB",
           "kv_cache_tokens": r"GPU KV cache size: ([0-9,]+) tokens",
           "max_concurrency_at_8192": r"Maximum concurrency for 8,192 tokens per request: ([0-9.]+)x"}
    out = {}
    for m, sub in DIRS.items():
        for f in sorted((Path(store) / f"{arm}-s{SEED}" / sub / "logs").glob("*.log")):
            text = f.read_text(errors="replace")
            got = {}
            for k, rx in pat.items():
                hit = re.findall(rx, text)
                if hit:
                    got[k] = float(hit[-1].replace(",", ""))
            if got:
                out.setdefault(m, {})[f.name.split(".")[0]] = got
    return out


# ---- eval-set-1 ------------------------------------------------------------------------------------------------------

def evaluation(us: dict) -> dict:
    """mix_training.run's comparison, for V3-MSE-R against R."""
    from stages.depth_end_residual_selection import analysis as EA
    from stages.depth_margin_selection import mix_training as MT
    from stages.depth_margin_selection import seed2_analysis as S2
    from stages.depth_merge import analysis as DA
    from stages.depth_merge import common as DC
    from stages.single_operator_budget import analysis as SA
    from stages.teacher_parent_initialization import analysis as TA
    checks = {k: EA.condition_check(k, u["store"], u["arm"], SEED, u["final_sha256"], u["evidence_dir"])
              for k, u in us.items()}
    bad = [b for v in checks.values() for b in v["problems"]]
    if bad:
        raise ResultError(f"a unit read is not its registered result: {bad[:6]}")
    primary = TA.registered_items(DC.design())
    groups = TA.independence_groups(primary, DC.design())
    dirs = DC.read_json(DC.DESIGN)["evaluation"]["protocol"]["modes"]
    pct = lambda x: round(100 * x, 2)                                                         # noqa: E731
    modes, terms, changes, digests = {}, {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        y = {}
        for k, u in us.items():
            yk, dk, tk = DA.read_arm(u["store"], u["arm"], [SEED], primary, Path(tmp) / f"y_{k}")
            digests.update(dk)
            terms[k] = {mm: tk[f"{u['arm']}_s{SEED}/{mm}"] for mm in MODES}
            y[k] = {mm: yk[mm][SEED] for mm in MODES}
        for mm in MODES:
            if any(not all(i in y[k][mm] for i in primary) for k in us):
                raise ResultError(f"{mm}: a unit does not cover the {len(primary)} static core items")
            r = SA._paired({SEED: y["V3"][mm]}, {SEED: y["R"][mm]}, groups, [SEED])
            modes[mm] = {"correct": {k: sum(int(y[k][mm][i]) for i in primary) for k in us},
                         "accuracy_pct": {k: pct(sum(int(y[k][mm][i]) for i in primary) / len(primary)) for k in us},
                         "V3_minus_R": {"estimate_pp": pct(r["delta"]),
                                        "ci95_pp": [pct(v) for v in r["effect_interval"]["ci95_percentile"]],
                                        "n_paired_records": r["n_paired_records"]}}
            rows = {}
            for k, u in us.items():
                gd = Path(u["store"]) / f"{u['arm']}-s{SEED}" / dirs[mm]["dir"] / "generations"
                got = TA.rescore(gd, f"{k}_{mm}", Path(tmp) / f"r_{k}_{mm}")
                rows[{"R": "R", "V3": "M"}[k]] = {x["task_id"]: x for x in got["static"] if x["task_id"] in set(primary)}
            for i in primary:
                if int(bool(rows["R"][i]["correct"])) != int(y["R"][mm][i]) or \
                        int(bool(rows["M"][i]["correct"])) != int(y["V3"][mm][i]):
                    raise ResultError(f"{mm} {i}: the item rows do not score like the comparison")
            ch = MT.item_changes(rows)
            changes[mm] = json.loads(json.dumps(ch).replace("mix", "V3"))
    after = [b for k in us for b in EA.generations_problems(k, checks[k])]
    if after:
        raise ResultError(f"the files scored are not the files checked: {after[:6]}")
    return {"n_items": len(primary), "n_groups": len(groups), "modes": modes, "terminations": terms,
            "item_changes": changes, "scored_digests": digests,
            "formal": {k: S2.formal_rows(u["evidence_dir"]) for k, u in us.items()}}


# ---- money -----------------------------------------------------------------------------------------------------------

def money(root: Path = REPO) -> dict:
    runs = []
    for run in sorted((Path(root) / rel(VT.LOGS) / "runs").glob(f"{KIND}_*")):
        o = run / "closeout/outcome.json"
        doc = json.loads(o.read_text()) if o.is_file() else {}
        runs.append({"run": run.name, "terminal": doc.get("terminal"), "money": doc.get("money")})
    total = sum(float((r["money"] or {}).get("all_in_usd") or 0) for r in runs)
    return {"attempts": runs, "all_in_usd_total": round(total, 4), "ceiling_usd": VT.TARGET["ceiling_usd"]}


def run(store: Path | None = None, root: Path = REPO) -> dict:
    us = units(store, root)
    sched = VT.read_json(Path(root) / rel(VT.INIT_RECORD))["execution"]["layer_to_block"]
    tr = {k: training(u["evidence_dir"]) for k, u in us.items()}
    mon = monitor(us["V3"]["evidence_dir"], root)
    return {"schema": SCHEMA, "arm": ARM, "control": us["R"]["arm"], "seed": SEED,
            "question": "R's untrained init executed on 36 logical layers (block 14 nine times) and trained with "
                        "0.25 CE + KD + 2.5 per-token hidden-state MSE, every other recovery condition R's: does the "
                        "combination improve recovered reasoning over R?",
            "units": {k: {"arm": u["arm"], "unit": f"{u['arm']}-s{SEED}", "final_sha256": u["final_sha256"],
                          "training_run": u["training_run"], "evidence_dir": rel(u["evidence_dir"]),
                          "store": str(u["store"])} for k, u in us.items()},
            "evaluation": evaluation(us),
            "decoding": {k: decoding(u["store"], u["arm"]) for k, u in us.items()},
            "kv_cache": {k: kv_cache(u["store"], u["arm"]) for k, u in us.items()},
            "training": tr, "monitor": mon, "block14": block14(tr["V3"], mon, sched),
            "money": money(root),
            "structure": {"V3": {"parameter_blocks": 16, "logical_layers": 36, "parameters": 2003851776},
                          "R": {"parameter_blocks": 16, "logical_layers": 16, "parameters": 2003851776},
                          "decode_work_and_kv_per_token": "36 / 16 = 2.25 x R's (one KV entry per logical layer)"},
            "no_decision_rule": "descriptive single-seed exploration: no test, winner, promotion threshold, second "
                                "seed or baseline replacement; no multiplicity correction",
            "scope": "V3-MSE-R against R measures recurrent execution and the hidden-state term together (no V2-R)",
            "exposure": "eval-set-1 is development-exposed: nothing here is a never-seen blind result",
            "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--store", default=None)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    doc = run(Path(a.store) if a.store else None)
    text = json.dumps(doc, indent=1, allow_nan=False) + "\n"
    if a.write:
        RESULT.write_text(text)
    print(json.dumps({m: doc["evaluation"]["modes"][m] for m in MODES}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
