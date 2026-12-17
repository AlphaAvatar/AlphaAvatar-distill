#!/usr/bin/env python3
"""Phase B's formal results (maintainer 2026-12-15, grant of v3_mse_fl_train): V3-MSE-R-FL and V3-MSE-U-FL against
V3-MSE-R and R, all four at seed 20260726 under one protocol; $0, dev box.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/fl_b_result.py [--write]

Everything is read from the committed evidence and the secured stores and re-derived here, by V3-MSE-R's own readers
(`v3_mse_result`), never retyped:

* **the units**: R's seed-20260726 unit and V3-MSE-R (the design's comparators, sealed: never retrained or
  re-evaluated) and each FL arm's one completed training of this kind (the committed runs whose evidence holds the
  unit's final -- exactly one distinct final, else refused -- read from the run that holds its evaluations), each
  checked as its registered result (`depth_end_residual_selection.analysis.condition_check`, the FL arms under the
  FL training design);
* **eval-set-1, both modes**: the 570-item static fluid formal core (558 independence groups), each unit's accuracy
  and, for the design's three comparisons and each FL arm against R, the paired per-item difference with its
  percentile 95% group-bootstrap interval (`single_operator_budget.analysis._paired`, as every one-seed depth
  comparison); per-item transitions by axis and task family; every capability and behaviour unit's formal rows; the
  terminations; decoding and the engine's KV cache per unit (`v3_mse_result.decoding`, `kv_cache`);
* **structure**: each recurrent model's 16 parameter blocks on 36 logical layers (its init record): executions per
  block, the longest consecutive execution, the endpoints, the parameters; R's 16 single executions beside them;
  training compute (supervised tokens, optimizer steps and logical block executions per token);
* **training**: each FL arm's log through `a1_units.effective_trajectory` (the trajectory the final continues): the
  curve, the validations with the per-layer hidden-state readings and the fixed state probe, the layers that improved,
  step times, memory, save points and resumes; the gradient monitor's nodes (step 0 measured in-run); the longest
  block's executions and the endpoints (`diagnostics.longest_block`);
* **money and time**: every attempt of the kind, from its closeout.

Descriptive and exploratory (one seed; the design's ``analysis``): no test, winner, promotion threshold, second seed
or baseline replacement; no multiplicity correction. R stays the Stage 1 depth initialization baseline.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_recurrence import v3_mse_fl as FL  # noqa: E402
from stages.depth_recurrence import v3_mse_result as VR  # noqa: E402

SCHEMA = "aadistill.stage1.depth_recurrence.v3_mse_fl_result/v1"
KIND, SEED, MODES, DIRS = FL.KIND, FL.SEED, VR.MODES, VR.DIRS
LOGS = REPO / "logs/stages/stage-1/depth_recurrence"
RESULT = LOGS / "results" / "v3_mse_fl_result.json"
KEYS = {"depth_loop_rfl_mse": "RFL", "depth_loop_ufl_mse": "UFL"}
#: the design's three comparisons (``analysis.comparisons``), then each FL arm against R (the Stage 1 baseline)
PAIRS = (("RFL", "V3"), ("UFL", "RFL"), ("UFL", "V3"), ("RFL", "R"), ("UFL", "R"))


class ResultError(RuntimeError):
    pass


def design() -> dict:
    return FL.read_json(FL.DESIGN)


def fl_unit(arm: str, root: Path = REPO, kind: str | None = None) -> dict:
    """An FL arm's one completed training of this kind (``kind``: another training kind of the same chain, e.g.
    U-FL-Merge's): the committed runs whose evidence holds its final (exactly one distinct final), read from the latest
    such run whose evidence holds both modes' evaluations."""
    unit = f"{arm}-s{SEED}"
    finals: dict[str, list[Path]] = {}
    for fp in sorted((Path(root) / VR.rel(LOGS) / "runs").glob(f"{kind or KIND}_*/evidence/**/{unit}/final.json")):
        sha = (json.loads(fp.read_text()).get("files_sha256") or {}).get("model.safetensors")
        if sha and json.loads(fp.read_text()).get("verified"):
            finals.setdefault(sha, []).append(fp.parent)
    if len(finals) != 1:
        raise ResultError(f"{unit}: needs exactly one completed final among the kind's committed runs, found "
                          f"{len(finals)}")
    sha, dirs = next(iter(finals.items()))
    full = [d for d in dirs if all((d / DIRS[m]).is_dir() for m in MODES)]
    if not full:
        raise ResultError(f"{unit}: no committed run holds both modes' evaluations of final {sha[:12]}")
    ev = full[-1]
    run = ev.relative_to(Path(root) / VR.rel(LOGS) / "runs").parts[0]
    inner = ev.relative_to(Path(root) / VR.rel(LOGS) / "runs" / run / "evidence")
    store = VR._expand(f"~/aad-artifacts/stage1_depth_recurrence/{run}/store/out") / inner.parent
    return {"arm": arm, "final_sha256": sha, "evidence_dir": ev, "store": store, "training_run": run,
            "runs_holding_the_final": sorted({d.relative_to(Path(root) / VR.rel(LOGS) / "runs").parts[0]
                                              for d in dirs})}


def units(root: Path = REPO, *, only: tuple[str, ...] | None = None) -> dict:
    """R and V3 (V3-MSE-R's readers) and, unless ``only`` leaves them out, the two FL arms."""
    base = VR.units(None, root)
    out = {"R": {**base["R"], "bind": False}, "V3": {**base["V3"], "bind": False}}
    for arm, k in KEYS.items():
        if only is None or k in only:
            out[k] = {**fl_unit(arm, root), "bind": True}      #: read under its own design (`DC.ARMS`)
    return {k: v for k, v in out.items() if only is None or k in only}


# ---- eval-set-1 ------------------------------------------------------------------------------------------------------

def evaluation(us: dict, pairs=PAIRS) -> dict:
    """Each unit's static-core accuracy per mode and, per pair (a, b), the paired per-item difference a - b with its
    percentile 95% group-bootstrap interval; per-item transitions per pair; terminations; each unit's formal rows."""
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
    modes, terms, changes, digests, y, rows = {}, {}, {}, {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for k, u in us.items():
            before = DC.bind_for(u["arm"]) if u.get("bind") else None
            try:
                yk, dk, tk = DA.read_arm(u["store"], u["arm"], [SEED], primary, Path(tmp) / f"y_{k}")
            finally:
                if before is not None:
                    from stages.single_operator_budget import common as SC
                    SC.restore(before)
            digests.update(dk)
            terms[k] = {mm: tk[f"{u['arm']}_s{SEED}/{mm}"] for mm in MODES}
            y[k] = {mm: yk[mm][SEED] for mm in MODES}
        for mm in MODES:
            if any(not all(i in y[k][mm] for i in primary) for k in us):
                raise ResultError(f"{mm}: a unit does not cover the {len(primary)} static core items")
            got = {"correct": {k: sum(int(y[k][mm][i]) for i in primary) for k in us},
                   "accuracy_pct": {k: pct(sum(int(y[k][mm][i]) for i in primary) / len(primary)) for k in us},
                   "differences": {}}
            for a, b in pairs:
                if a in us and b in us:
                    r = SA._paired({SEED: y[a][mm]}, {SEED: y[b][mm]}, groups, [SEED])
                    got["differences"][f"{a}_minus_{b}"] = {
                        "estimate_pp": pct(r["delta"]), "ci95_pp": [pct(v) for v in r["effect_interval"]["ci95_percentile"]],
                        "n_paired_records": r["n_paired_records"]}
            modes[mm] = got
            for k, u in us.items():
                gd = Path(u["store"]) / f"{u['arm']}-s{SEED}" / dirs[mm]["dir"] / "generations"
                sc = TA.rescore(gd, f"{k}_{mm}", Path(tmp) / f"r_{k}_{mm}")
                rows[(k, mm)] = {x["task_id"]: x for x in sc["static"] if x["task_id"] in set(primary)}
                for i in primary:
                    if int(bool(rows[(k, mm)][i]["correct"])) != int(y[k][mm][i]):
                        raise ResultError(f"{k} {mm} {i}: the item rows do not score like the comparison")
            changes[mm] = {}
            for a, b in pairs:
                if a in us and b in us:
                    ch = MT.item_changes({"R": rows[(b, mm)], "M": rows[(a, mm)]})
                    changes[mm][f"{a}_vs_{b}"] = json.loads(json.dumps(ch).replace("mix", a))
    after = [x for k in us for x in EA.generations_problems(k, checks[k])]
    if after:
        raise ResultError(f"the files scored are not the files checked: {after[:6]}")
    return {"n_items": len(primary), "n_groups": len(groups), "modes": modes, "terminations": terms,
            "item_changes": changes, "scored_digests": digests,
            "formal": {k: S2.formal_rows(u["evidence_dir"]) for k, u in us.items()}}


# ---- structure, training, diagnostics ------------------------------------------------------------------------------

def structure(us: dict, root: Path = REPO) -> dict:
    """Each recurrent model's executed schedule (its init record) and R's: parameter blocks, logical layers, executions
    per block, the longest consecutive execution, the endpoints, the parameters and the logical block executions per
    token; the training compute per optimizer step is the same supervised positions for all four (one plan of data),
    so compute scales with the logical block executions per token."""
    from stages.depth_recurrence import v3_mse_training as VT
    recs = {"V3": VT.read_json(Path(root) / VR.rel(VT.INIT_RECORD))}
    for arm, k in KEYS.items():
        if k in us:
            recs[k] = FL.read_json(FL.init_record_path(arm))
    out = {}
    for k, rec in recs.items():
        s = rec["execution"]["layer_to_block"]
        run, blk = VR._longest_run(s)
        out[k] = {"init": rec["base"].get("arm"), "init_record": VR.rel(FL.init_record_path(us[k]["arm"]))
                  if k in KEYS.values() else VR.rel(VT.INIT_RECORD),
                  "layer_to_block": s, "logical_layers": len(s), "parameter_blocks": rec["execution"]["n_parameter_blocks"],
                  "executions_per_block": rec["execution"]["executions_per_block"],
                  "longest_consecutive_execution": {"executions": run, "block": blk},
                  "endpoints": {"first_block_executions": rec["execution"]["executions_per_block"][0],
                                "last_block_executions": rec["execution"]["executions_per_block"][-1]},
                  "kept_teacher_layers": rec.get("kept_layers") or (rec.get("base") or {}).get("kept_layers"),
                  "logical_block_executions_per_token": len(s)}
    out["R"] = {"logical_layers": 16, "parameter_blocks": 16, "executions_per_block": [1] * 16,
                "logical_block_executions_per_token": 16}
    out["parameters"] = {k: (design()["arms"].get(us[k]["arm"]) or {}).get("num_parameters") if k in KEYS.values()
                         else 2003851776 for k in us}
    return out


def monitor(evidence_dir: Path) -> dict:
    """Every gradient-monitor node of the run (step 0 measured in-run, before the first update), both fixed batches."""
    nodes = [VR._node(r["step"], r["batches"], r.get("seconds"), r.get("memory"), "train_log.jsonl")
             for r in VR._rows(evidence_dir) if r.get("event") == "gradient_monitor"]
    summary = []
    for n in nodes:
        for name, b in n["batches"].items():
            if "whole" not in b:
                summary.append({"step": n["step"], "batch": name, "failed": b.get("failed")})
                continue
            w = b["whole"]
            summary.append({"step": n["step"], "batch": name, "rho": w.get("rho"), "cos": w.get("cos"),
                            "cos_total": w.get("cos_total"), "losses": b.get("losses")})
    return {"nodes": nodes, "summary": summary,
            "overhead": {"seconds": [n["seconds"] for n in nodes], "memory": [n["memory"] for n in nodes]}}


def blocks_of_interest(train: dict, mon: dict, sched: list[int]) -> dict:
    """The longest-executed block (ties all listed) and the two endpoint blocks: per execution, the probe's error,
    cosine and norm ratio at each validation and the monitor's per-layer states (`v3_mse_result.block14`'s reading,
    for any block)."""
    counts = {b: sched.count(b) for b in set(sched)}
    top = max(counts.values())
    out = {}
    for b in sorted({*[x for x, c in counts.items() if c == top], sched[0], sched[-1]}):
        layers = [p for p, x in enumerate(sched) if x == b]
        if len(layers) < 2:
            out[str(b)] = {"logical_layers": layers, "executions": 1,
                           "role": "endpoint" if b in (sched[0], sched[-1]) else "longest"}
            continue
        r = _block(train, mon, layers)
        out[str(b)] = {**r, "role": ("longest" if counts[b] == top else "") +
                       (" endpoint" if b in (sched[0], sched[-1]) else "")}
    return out


def _block(train: dict, mon: dict, layers: list[int]) -> dict:
    def trend(vals: list[float]) -> dict:
        ups = sum(1 for a, b in zip(vals, vals[1:]) if b > a)
        return {"first": vals[0], "last": vals[-1], "last_over_first": (vals[-1] / vals[0]) if vals[0] else None,
                "increasing_steps": ups, "of": len(vals) - 1, "monotone_increasing": ups == len(vals) - 1}
    probe = []
    for v in train["validation"]:
        by = v.get("state_probe") or {}
        if all(str(p) in by for p in layers):
            err = [by[str(p)]["rel_sq_err"] for p in layers]
            probe.append({"step": v["step"], "rel_sq_err": err, "cosine": [by[str(p)]["cosine"] for p in layers],
                          "norm_ratio": [by[str(p)]["student_norm"] / by[str(p)]["teacher_norm"] for p in layers],
                          "error_trend": trend(err)})
    nodes = []
    for n in mon["nodes"]:
        for name, b in n["batches"].items():
            ll = b.get("logical_layers") or {}
            if all(str(p) in ll for p in layers):
                err = [ll[str(p)]["rel_sq_err"] for p in layers]
                nodes.append({"step": n["step"], "batch": name, "rel_sq_err": err, "error_trend": trend(err)})
    return {"logical_layers": layers, "executions": len(layers), "probe": probe, "monitor": nodes}


def money(root: Path = REPO) -> dict:
    runs = []
    for run in sorted((Path(root) / VR.rel(LOGS) / "runs").glob(f"{KIND}_*")):
        o = run / "closeout/outcome.json"
        doc = json.loads(o.read_text()) if o.is_file() else {}
        runs.append({"run": run.name, "terminal": doc.get("terminal"), "money": doc.get("money"),
                     "minutes": (doc.get("money") or {}).get("billable_minutes")})
    total = sum(float((r["money"] or {}).get("all_in_usd") or 0) for r in runs)
    g = json.loads((Path(root) / VR.rel(LOGS) / "budget/approvals/dmr1_v3_mse_fl_train_grant.json").read_text())
    return {"attempts": runs, "all_in_usd_total": round(total, 4), "ceiling_usd": g.get("ceiling_usd"),
            "expected_usd": (g.get("kinds") or {}).get(KIND, {}).get("expected_usd")}


def run(root: Path = REPO) -> dict:
    us = units(root)
    scopes = VR.fluid_scopes()
    tr = {k: VR.training(us[k]["evidence_dir"]) for k in KEYS.values()}
    mons = {k: monitor(us[k]["evidence_dir"]) for k in KEYS.values()}
    st = structure(us, root)
    return {"schema": SCHEMA, "kind": KIND, "seed": SEED,
            "units": {k: {"arm": u["arm"], "unit": f"{u['arm']}-s{SEED}", "final_sha256": u["final_sha256"],
                          "training_run": u["training_run"], "evidence_dir": VR.rel(u["evidence_dir"]),
                          "store": str(u["store"]), **({"runs_holding_the_final": u["runs_holding_the_final"]}
                                                       if "runs_holding_the_final" in u else {})} for k, u in us.items()},
            "comparisons": [{"pair": f"{a}_minus_{b}"} for a, b in PAIRS],
            "evaluation": evaluation(us),
            "decoding": {k: VR.decoding(u["store"], u["arm"], scopes) for k, u in us.items()},
            "fluid_scopes": {k: len(v) for k, v in scopes.items()},
            "kv_cache": {k: VR.kv_cache(u["store"], u["arm"]) for k, u in us.items()},
            "structure": st, "training": tr, "layers": {k: VR.layers(t) for k, t in tr.items()}, "monitor": mons,
            "blocks_of_interest": {k: blocks_of_interest(tr[k], mons[k], st[k]["layer_to_block"]) for k in tr},
            "money": money(root),
            "no_decision_rule": design()["analysis"]["no_rule"], "multiplicity": design()["analysis"]["multiplicity"],
            "exposure": "eval-set-1 is development-exposed: nothing here is a never-seen blind result",
            "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    doc = run()
    text = json.dumps(doc, indent=1, allow_nan=False) + "\n"
    if a.write:
        RESULT.write_text(text)
    print(json.dumps({m: doc["evaluation"]["modes"][m] for m in MODES}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
