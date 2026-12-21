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
* **decoding**, per mode, each statistic over ONE scope (`fluid_scopes`; numerator and denominator never mixed):
  the fluid unit's whole engine run (all 720 tasks: the run's wall time and its generation-phase time,
  `generation_seconds`, each with its throughput), the formal core (714 = the 570 static items + the 144 interactive
  episodes) and the static core (570), whose turns ran inside that one batched run and so have no wall or generation
  time of their own (throughput "not available"); for every scope the turns, the generated tokens and the per-turn
  decode rate (generated tokens / (seconds - time to first token)); each capability unit's own engine wave
  (generation-phase time and throughput) and the capability run's wall time over all nine units -- the same engine,
  protocol and card for both units;
* **structure**: the logical Transformer-block executions per token (36 against R's 16: 2.25x, the KV cache per token
  at the same engine configuration likewise); V2-D's schedule beside V3-MSE-R's (background only: another
  initialization, another schedule, no hidden-state term);
* **training**: V3-MSE-R's training log -- the loss curve (CE, KD, hidden-state MSE, weighted total, gradient norm, LR),
  every validation reading (CE, KD, the hidden-state MSE over the 64 validation sequences, mean and per logical layer,
  and the fixed state probe: 613 rows of the first two validation sequences, every 8th KD row, per logical layer), the
  first steps' memory phases, step times (the 970 logged rows, every 10th step), the nine local checkpoint saves and
  the eight intermediate save points' upload and verification; R's beside it; V2-D's validation readings from its
  secured log (background);
* **layers**: the 36 logical layers from the first validation to the last, on the probe and on the 64 sequences apart:
  which improved and which did not;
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
import math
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
V2D_ARM = "depth_loop_kept"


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


def rises(validation: list[dict]) -> dict:
    """Per validation metric, the readings that rose against the reading before: a curve is 'falling throughout' only
    when this list is empty."""
    out = {}
    for k in ("val_ce", "val_kd", "val_hidden"):
        v = [(x["step"], x.get(k)) for x in validation if x.get(k) is not None]
        out[k] = [{"from_step": a[0], "to_step": b[0], "from": a[1], "to": b[1]} for a, b in zip(v, v[1:]) if b[1] > a[1]]
    return out


def durable_copies(evidence_dir: Path) -> dict | None:
    """The intermediate save points uploaded to the relay and verified (savepoints.json) and the final (final.json):
    the local checkpoint saves include the final's, which is not a save point."""
    sp, fp = Path(evidence_dir) / "savepoints.json", Path(evidence_dir) / "final.json"
    if not sp.is_file():
        return None
    pts = json.loads(sp.read_text())
    fin = json.loads(fp.read_text()) if fp.is_file() else {}
    return {"savepoints": [{"step": x["step"], "upload_seconds": x.get("upload_seconds"),
                            "verify_seconds": x.get("verify_seconds"), "verified": x.get("verified")} for x in pts],
            "final": {"upload_seconds": fin.get("upload_seconds"), "verify_seconds": fin.get("verify_seconds"),
                      "verified": fin.get("verified")}}


def training(evidence_dir: Path, log: Path | None = None) -> dict:
    """The training log, read whole: the logged steps (every 10th), 1,000-step windows, validations with the
    hidden-state probe, memory probes, step times, save points, the run's end. ``log`` reads a training log kept
    elsewhere (V2-D's secured copy). Only the EFFECTIVE trajectory counts (`a1_units.effective_trajectory`): rows an
    attempt logged past its last checkpoint, or of another attempt's checkpoint that was not the one resumed, are left
    out and counted (``trajectory``); a log with no resume is read unchanged."""
    from stages.teacher_modes.a1_units import effective_trajectory
    rows = [json.loads(x) for x in Path(log).read_text().splitlines() if x.strip()] if log else _rows(evidence_dir)
    traj = effective_trajectory(rows)
    rows = traj["rows"]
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
    validation = [{"step": r["step"], "val_sequences": r.get("val_blocks"), "val_ce": r.get("val_ce"),
                   "val_kd": r.get("val_kd"), "val_ppl": r.get("val_ppl"), "val_hidden": r.get("val_hidden"),
                   "val_hidden_by_layer": r.get("val_hidden_by_layer"),
                   "state_probe_rows": {k: (r.get("state_probe") or {}).get(k) for k in ("blocks", "row_stride", "rows")},
                   "state_probe": (r.get("state_probe") or {}).get("by_layer")} for r in ev]
    secs = [float(r["seconds"]) for r in ts if r.get("seconds") is not None]
    end = next((r for r in rows if r.get("event") == "run_end"), None)
    probes = [{"step": r["step"], "phases": r["phases"]} for r in rows if r.get("event") == "memory_probe"]
    hidden_layers = {r["step"]: r.get("hidden_by_layer") for r in ts if r.get("hidden_by_layer")
                     and int(r["step"]) % 500 == 0}
    return {"logged_steps": len(ts), "curve": curve, "windows": windows, "validation": validation,
            "hidden_by_layer_every_500": hidden_layers,
            "validation_rises": rises(validation),
            "step_seconds": {"median": _q(secs, 0.5), "p95": _q(secs, 0.95), "max": max(secs) if secs else None,
                             "n": len(secs), "basis": f"the {len(secs)} logged train_step rows (every 10th step), each "
                                                      "its own step's seconds; not every step"},
            "run_seconds": end.get("seconds") if end else None, "steps": end.get("steps") if end else None,
            "memory_probes": probes,
            "peak_allocated_gib": max((r.get("gpu_mem_gb") or 0) for r in ts) if ts else None,
            "peak_reserved_gib": max((r.get("gpu_mem_reserved_gb") or 0) for r in ts) if ts else None,
            "checkpoints": [r["step"] for r in rows if r.get("event") == "checkpoint_saved"],
            "local_checkpoint_saves": len([r for r in rows if r.get("event") == "checkpoint_saved"]),
            "durable_copies": durable_copies(evidence_dir),
            "execution_options": next((r for r in rows if r.get("event") == "execution_options"), None),
            "nonfinite_refused": [r for r in rows if r.get("event") == "nonfinite_refused"],
            "memory_oom": [r for r in rows if r.get("event") == "memory_oom"],
            "trajectory": {k: traj[k] for k in ("segments", "abandoned_step_rows", "gaps")}}


def layers(train: dict) -> dict:
    """The 36 logical layers from the first validation to the last, on two different readings kept apart: the fixed
    state probe (613 rows of the first two validation sequences, every 8th KD row: relative squared error, cosine,
    norm ratio) and the hidden-state MSE over the 64 validation sequences (the training term's own relative squared
    error at every supervised position). A layer improved when its relative squared error fell."""
    v0, v1 = train["validation"][0], train["validation"][-1]
    p0, p1 = v0.get("state_probe") or {}, v1.get("state_probe") or {}
    h0, h1 = v0.get("val_hidden_by_layer") or {}, v1.get("val_hidden_by_layer") or {}
    keys = sorted(set(p0) & set(p1), key=int)
    rows = []
    for k in keys:
        a, b = p0[k], p1[k]
        rows.append({"layer": int(k),
                     "probe_rel_sq_err": [a["rel_sq_err"], b["rel_sq_err"]], "probe_cosine": [a["cosine"], b["cosine"]],
                     "probe_norm_ratio": [a["student_norm"] / a["teacher_norm"], b["student_norm"] / b["teacher_norm"]],
                     "validation_rel_sq_err": [h0.get(k), h1.get(k)]})

    def reading(key: str) -> dict:
        have = [r for r in rows if None not in r[key]]
        worse = [r["layer"] for r in have if r[key][1] >= r[key][0]]
        return {"layers": len(have), "improved": len(have) - len(worse), "not_improved": worse,
                "mean": [round(statistics.fmean(r[key][i] for r in have), 6) for i in (0, 1)] if have else None}
    return {"from_step": v0["step"], "to_step": v1["step"], "by_layer": rows,
            "probe": {**reading("probe_rel_sq_err"), "rows": v1.get("state_probe_rows"),
                      "mean_cosine": [round(statistics.fmean(r["probe_cosine"][i] for r in rows), 6) for i in (0, 1)]
                      if rows else None},
            "validation": {**reading("validation_rel_sq_err"), "sequences": v1.get("val_sequences"),
                           "val_hidden": [v0.get("val_hidden"), v1.get("val_hidden")]},
            "metric": "relative squared error ||s - h||^2 / ||h||^2 (相对平方误差) on both readings"}


def _longest_run(s: list[int]) -> tuple[int, int]:
    best, cur, blk = 1, 1, s[0]
    for a, b in zip(s, s[1:]):
        cur = cur + 1 if a == b else 1
        if cur > best:
            best, blk = cur, b
    return best, blk


def structure(root: Path = REPO) -> dict:
    """V3-MSE-R's executed schedule against R's (one execution per block) and V2-D's (background): the logical
    Transformer-block executions per token and where V2-D's schedule differs from V3-MSE-R's."""
    def sched(rec: dict) -> dict:
        s = rec["execution"]["layer_to_block"]
        run, blk = _longest_run(s)
        return {"init": rec["base"]["arm"], "layer_to_block": s, "logical_layers": len(s),
                "parameter_blocks": rec["execution"]["n_parameter_blocks"],
                "executions_per_block": rec["execution"]["executions_per_block"],
                "longest_consecutive_execution": {"executions": run, "block": blk}}
    inits = {}
    for f in sorted((Path(root) / rel(VT.INIT_RECORD)).parent.parent.glob("*/init_record.json")):
        for a in json.loads(f.read_text()).get("arms") or []:
            inits[a] = json.loads(f.read_text())
    v3, v2d = sched(inits[ARM]), sched(inits[V2D_ARM])
    diff = [i for i, (a, b) in enumerate(zip(v3["layer_to_block"], v2d["layer_to_block"])) if a != b]
    return {"V3": v3, "R": {"logical_layers": 16, "parameter_blocks": 16, "executions_per_block": [1] * 16},
            "V2-D (background)": v2d,
            "V3_vs_V2D": {"positions_with_a_different_block": len(diff), "of": len(v3["layer_to_block"]),
                          "positions": diff,
                          "differs_in": ["initialization (R's real-margin kept layers vs SOB1 depth_only's kept layers)",
                                         "the executed layer_to_block schedule", "the hidden-state MSE term (V3 only)"]},
            "parameters": 2003851776,
            "logical_block_executions_per_token": {"V3": len(v3["layer_to_block"]), "R": 16,
                                                   "ratio": round(len(v3["layer_to_block"]) / 16, 4)},
            "kv_cache_per_token": "at the same engine configuration, one KV entry per logical layer: 36 / 16 = 2.25x "
                                  "R's; end-to-end decoding is measured (decoding, kv_cache), not derived from it"}


def background_v2d(root: Path = REPO) -> dict | None:
    """V2-D's validation readings (background only: another initialization, another schedule, no hidden-state term)
    from its secured training log, checked against its committed final evaluation; None without the log."""
    hits = [d for d in sorted((Path(root) / rel(VT.LOGS) / "runs").glob(f"*/evidence/{V2D_ARM}-s{SEED}"))
            if (d / "final.json").is_file()]
    if len(hits) != 1:
        raise ResultError(f"V2-D needs exactly one committed completed unit, found {len(hits)}")
    log = _expand(f"~/aad-artifacts/stage1_depth_recurrence/{hits[0].parents[1].name}/store/out/{V2D_ARM}-s{SEED}"
                  "/train/train_log.jsonl")
    if not log.is_file():
        return None
    t = training(hits[0], log)
    fin = json.loads((hits[0] / "train/run_completion.json").read_text())["summary"]["final_eval"]
    last = t["validation"][-1]
    if (last["val_ce"], last["val_kd"], last["state_probe"]) != (fin["val_ce"], fin["val_kd"],
                                                                   fin["state_probe"]["by_layer"]):
        raise ResultError("V2-D's secured log does not end at its committed final evaluation")
    import hashlib
    return {"arm": V2D_ARM, "training_run": hits[0].parents[1].name, "log": str(log),
            "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
            "checked_against": rel(hits[0] / "train/run_completion.json"),
            "validation": t["validation"], "validation_rises": t["validation_rises"], "windows": t["windows"]}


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

FLUID = "fluid_reasoning_720__dev_v1"
NOT_TIMED = ("not available: the 720 fluid tasks ran as one batched engine run, so no wall time and no generation-phase "
             "time exists for a subset of them; only per-turn rates and token counts are")


def fluid_scopes() -> dict[str, frozenset]:
    """The fluid unit's three scopes: every registered task (720), the formal core (the scorer's validity exclusions
    removed: 714 = 570 static + 144 interactive) and the static formal core the paired comparison reads (570)."""
    from shared import eval_sets as ES
    from shared.evaluation import eval_set_scoring as S
    from stages.depth_merge import common as DC
    from stages.teacher_parent_initialization import analysis as TA
    comp = ES.manifest("eval-set-1")["components"]["fluid_reasoning_720"]
    spec = comp["units"]["dev_v1"]
    items = {r[spec["id_field"]] for r in ES.items("eval-set-1", "fluid_reasoning_720", "dev_v1")}
    formal = items - set(S.unit_masks("eval-set-1", "fluid_reasoning_720", comp)["dev_v1"]["exclude"])
    static = frozenset(TA.registered_items(DC.design()))
    if not static <= formal <= items:
        raise ResultError("the static core is not inside the formal core, or the formal core not inside the unit")
    return {"full_720": frozenset(items), "formal_core_714": frozenset(formal), "static_core_570": static}


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def _turns(records: list[dict], ids: frozenset | None = None) -> list[dict]:
    """Every turn of the records (an episode's turns; a static record is its own one turn), optionally of ``ids``."""
    out = []
    for rec in records:
        if ids is not None and rec.get("task_id", rec.get("id")) not in ids:
            continue
        out.extend(rec.get("turns") or [rec])
    return out


def _decode(turns: list[dict]) -> dict:
    """Turns, generated tokens, and the per-turn decode rate (generated tokens / (seconds - time to first token)) and
    time to first token over these turns."""
    toks, rates, ttft = 0, [], []
    for t in turns:
        g, sec, f0 = t.get("generated_tokens"), t.get("seconds"), t.get("ttft_seconds")
        if g is None:
            raise ResultError("a turn without generated_tokens")
        toks += int(g)
        if f0 is not None:
            ttft.append(float(f0))
            if sec is not None and float(sec) - float(f0) > 0 and g:
                rates.append(int(g) / (float(sec) - float(f0)))
    r2 = lambda x: round(x, 2) if x is not None else None                                       # noqa: E731
    return {"turns": len(turns), "generated_tokens": toks,
            "per_turn_decode_tokens_per_second": {"median": r2(_q(rates, 0.5)), "p10": r2(_q(rates, 0.1)),
                                                  "p90": r2(_q(rates, 0.9)), "n": len(rates)},
            "ttft_seconds_median": round(_q(ttft, 0.5), 3) if ttft else None}


def _seconds(x) -> float | None:
    """A recorded duration, if it is one: a finite number above zero. A missing, zero, negative, NaN or infinite
    value, a string or a bool is no time (None), never zero time."""
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0:
        return None
    return float(x)


def _total(parts: dict[str, object]) -> tuple[float | None, list[str]]:
    """The summed time of parts whose tokens are ALL in the numerator, and the parts without a valid time. One part
    without one makes the total unavailable: a part's tokens are never kept while its time is dropped (the second
    2026-12-13 review: 50 tokens / 5 s and 150 tokens / 5 s pool to 20 tokens/s; with the second time missing, the old
    sum read 40)."""
    bad = sorted(k for k, x in parts.items() if _seconds(x) is None)
    if bad or not parts:
        return None, bad
    return round(sum(_seconds(x) for x in parts.values()), 1), []


def _rate(tokens: int, seconds) -> float | None:
    s = _seconds(seconds)
    return round(tokens / s, 1) if s is not None else None


def _untimed(**missing: list[str]) -> dict:
    """The note an aggregate carries when a part has no valid time (nothing when every part has one)."""
    bad = {k: v for k, v in missing.items() if v}
    return {"timing": "not available: no valid time for " + "; ".join(f"{k} of {', '.join(v)}" for k, v in bad.items())
            } if bad else {}


def decoding(store: Path, arm: str, scopes: dict[str, frozenset], seed: int = SEED) -> dict:
    """Per mode, each over one scope: the fluid unit's whole engine run (720 tasks: wall time and generation-phase
    time, `generation_seconds`, each with its throughput; the records must add up to the run's own summary), its
    formal core (714) and static core (570) (turns and per-turn rates only: no time of their own); each capability
    unit's own engine wave (its generation-phase time and throughput) and the nine units pooled (their generation
    time and the capability run's wall time). A pooled time is a sum over EVERY part whose tokens are counted: one
    part without a valid time (missing, zero, negative, non-finite, not a number) makes that total and its throughput
    "not available" (`_total`), never a sum that drops the part's time and keeps its tokens. ``seed``: the unit's
    training seed (a later seed's unit, U-FL's second)."""
    out = {}
    for m, sub in DIRS.items():
        ed = Path(store) / f"{arm}-s{int(seed)}" / sub
        gd = ed / "generations"
        recs = _jsonl(gd / f"{FLUID}.jsonl")
        runs = json.loads((gd / f"{FLUID}.summary.json").read_text())["runs"]
        if {r["task_id"] for r in recs} != scopes["full_720"]:
            raise ResultError(f"{arm} {m}: the fluid records are not the unit's 720 tasks")
        full = _decode(_turns(recs))
        said = (sum(int(r["summary"]["turns"]) for r in runs), sum(int(r["summary"]["output_tokens"]) for r in runs))
        if (full["turns"], full["generated_tokens"]) != said:
            raise ResultError(f"{arm} {m}: the records' turns and tokens {full['turns'], full['generated_tokens']} "
                              f"are not the run summaries' {said}")
        wall, wbad = _total({f"engine run {i}": r.get("seconds") for i, r in enumerate(runs)})
        gen, gbad = _total({f"engine run {i}": (r.get("summary") or {}).get("generation_seconds")
                            for i, r in enumerate(runs)})
        fluid = {"full_720": {"tasks": len(scopes["full_720"]), "engine_runs": len(runs), **full,
                              "run_wall_seconds": wall, "wall_tokens_per_second": _rate(full["generated_tokens"], wall),
                              "generation_seconds": gen,
                              "generation_tokens_per_second": _rate(full["generated_tokens"], gen),
                              **_untimed(run_wall_seconds=wbad, generation_seconds=gbad)}}
        for name in ("formal_core_714", "static_core_570"):
            fluid[name] = {"tasks": len(scopes[name]), **_decode(_turns(recs, scopes[name])),
                           "run_wall_seconds": None, "wall_tokens_per_second": None, "generation_seconds": None,
                           "generation_tokens_per_second": None, "timing": NOT_TIMED}
        units = {}
        for f in sorted(gd.glob("*.summary.json")):
            unit = f.name.removesuffix(".summary.json")
            if unit == FLUID:
                continue
            th = json.loads(f.read_text()).get("throughput") or {}
            d = _decode(_turns(_jsonl(gd / f"{unit}.jsonl")))
            if th.get("output_tokens") is not None and int(th["output_tokens"]) != d["generated_tokens"]:
                raise ResultError(f"{arm} {m} {unit}: the records' tokens are not its summary's")
            gs = th.get("generation_wall_seconds")
            gs = gs if _seconds(gs) is not None else None
            units[unit] = {**d, "generation_seconds": gs,
                           "generation_tokens_per_second": _rate(d["generated_tokens"], gs),
                           **_untimed(generation_seconds=[] if gs is not None else [unit])}
        cr = {c.name: json.loads(c.read_text()) for c in sorted(ed.glob("capability_run.*.json"))}
        ran = sorted({u for c in cr.values() for u in c.get("units") or []})
        if ran != sorted(units):
            raise ResultError(f"{arm} {m}: the capability run's units {ran} are not the sealed units {sorted(units)}")
        tok = sum(u["generated_tokens"] for u in units.values())
        gsum, gbad = _total({u: v["generation_seconds"] for u, v in units.items()})
        cwall, cbad = _total({c: v.get("seconds") for c, v in cr.items()})
        pooled = {"units": len(units), **_decode([t for u in sorted(units) for t in _turns(_jsonl(gd / f"{u}.jsonl"))]),
                  "generation_seconds": gsum, "generation_tokens_per_second": _rate(tok, gsum),
                  "run_wall_seconds": cwall, "wall_tokens_per_second": _rate(tok, cwall),
                  "run_wall_includes": "engine start, the nine units' waves and their scoring",
                  **_untimed(generation_seconds=gbad, run_wall_seconds=cbad)}
        out[m] = {"fluid_reasoning_720": fluid, "capability_units": {"per_unit": units, "pooled": pooled}}
    return out


def kv_cache(store: Path, arm: str, seed: int = SEED) -> dict:
    """Per mode and evaluation run log: the engine's measured KV cache (vLLM's own lines: the memory it gave the cache,
    the tokens that fit, the concurrency at the 8,192-token context)."""
    import re
    pat = {"kv_cache_memory_gib": r"Available KV cache memory: ([0-9.]+) GiB",
           "kv_cache_tokens": r"GPU KV cache size: ([0-9,]+) tokens",
           "max_concurrency_at_8192": r"Maximum concurrency for 8,192 tokens per request: ([0-9.]+)x"}
    out = {}
    for m, sub in DIRS.items():
        for f in sorted((Path(store) / f"{arm}-s{int(seed)}" / sub / "logs").glob("*.log")):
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
    scopes = fluid_scopes()
    return {"schema": SCHEMA, "arm": ARM, "control": us["R"]["arm"], "seed": SEED,
            "question": "R's untrained init executed on 36 logical layers (block 14 nine times) and trained with "
                        "0.25 CE + KD + 2.5 per-token hidden-state MSE, every other recovery condition R's: does the "
                        "combination improve recovered reasoning over R?",
            "units": {k: {"arm": u["arm"], "unit": f"{u['arm']}-s{SEED}", "final_sha256": u["final_sha256"],
                          "training_run": u["training_run"], "evidence_dir": rel(u["evidence_dir"]),
                          "store": str(u["store"])} for k, u in us.items()},
            "evaluation": evaluation(us),
            "decoding": {k: decoding(u["store"], u["arm"], scopes) for k, u in us.items()},
            "fluid_scopes": {k: len(v) for k, v in scopes.items()},
            "kv_cache": {k: kv_cache(u["store"], u["arm"]) for k, u in us.items()},
            "training": tr, "layers": layers(tr["V3"]), "monitor": mon, "block14": block14(tr["V3"], mon, sched),
            "background": {"V2-D": background_v2d(root)},
            "money": money(root),
            "structure": structure(root),
            "no_decision_rule": "descriptive single-seed exploration: no test, winner, promotion threshold, second "
                                "seed or baseline replacement; no multiplicity correction",
            "scope": "V3-MSE-R against R measures recurrent execution and the hidden-state term together; the V2 route "
                     "is cancelled (maintainer 2026-12-13): no V2 control will separate them",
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
