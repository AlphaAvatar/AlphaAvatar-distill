#!/usr/bin/env python3
"""FL-Next's formal result (after its v3_mse_fl_next_train session; $0, dev box): each next-kept arm against its
original FL arm (R-FL-Next against R-FL, U-FL-Next against U-FL), both modes, with R and V3-MSE-R beside them as
existing references, all at seed 20260726 under one protocol.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/fl_next_result.py [--write]

Everything is read from the committed evidence and the secured stores by the FL Phase B readers (`fl_b_result`, on
V3-MSE-R's `v3_mse_result`), never retyped:

* **the units**: R's seed-20260726 unit and V3-MSE-R (sealed references), R-FL and U-FL (their sealed FL pair
  session, the direct comparators) and the two arms' one completed training of kind ``v3_mse_fl_next_train``; each
  checked as its registered result (`depth_end_residual_selection.analysis.condition_check`);
* **eval-set-1, both modes** (`fl_b_result.evaluation`): the 570-item static fluid core (558 independence groups),
  each unit's accuracy and, for each pair, the paired per-item difference with its percentile 95% group-bootstrap
  interval -- item sampling at the FIXED checkpoints, not training randomness; eval-set-1 is development-exposed;
  per-item transitions; the terminations (natural, degeneration, context limit: right-censored in length); every
  capability and behaviour unit's formal rows; decoding (generated tokens) and the engine's KV cache;
* **structure**: each arm's init record against its original's: the SAME weights, the next-kept schedule against the
  previous-kept one (which logical layers execute another block);
* **training**: each arm's effective trajectory, validations, state probe and gradient monitor (step 0 in-run) beside
  its original's at the same steps (the same data order), the blocks of interest on its OWN schedule. No span-start
  reader (`fl_next.SPAN_START_READERS`) is called: they read a span's first member as its block's teacher layer, wrong
  for the next-kept rule. DIAGNOSTICS, never a substitute for the formal evaluation and never a threshold;
* **money**: every attempt of the kind, from its closeout, against the grant.

Descriptive and exploratory (one seed; the design's ``analysis``): no test, winner, promotion threshold, second seed
or baseline replacement; no multiplicity correction. R stays the Stage 1 depth baseline.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_recurrence import fl_b_result as FB  # noqa: E402
from stages.depth_recurrence import fl_next as FN  # noqa: E402
from stages.depth_recurrence import v3_mse_fl as FL  # noqa: E402
from stages.depth_recurrence import v3_mse_result as VR  # noqa: E402

SCHEMA = "aadistill.stage1.depth_recurrence.fl_next_result/v1"
SEED, MODES = FN.SEED, VR.MODES
RESULT = FN.LOGS / "results" / "fl_next_result.json"
GRANT = FN.LOGS / "budget/approvals/dmr1_v3_mse_fl_next_train_grant.json"
#: each new arm's key and its original's (`fl_next.ARMS`: RFLN / RFL, UFLN / UFL)
NEW = {FN.ARMS[a]["base"]: a for a in FN.ORDER}
ORIG = {FN.ARMS[a]["original_base"]: FN.ARMS[a]["original_arm"] for a in FN.ORDER}
OF = {FN.ARMS[a]["base"]: FN.ARMS[a]["original_base"] for a in FN.ORDER}
#: the design's two comparisons (new minus original), then the existing references
PAIRS = (("RFLN", "RFL"), ("UFLN", "UFL"), ("RFLN", "R"), ("UFLN", "R"), ("RFLN", "V3"), ("UFLN", "V3"))
VAL_KEYS = ("val_ce", "val_kd", "val_hidden")
WIN_KEYS = ("loss", "ce", "kd", "hidden", "grad_norm")


def units(root: Path = REPO) -> dict:
    base = VR.units(None, root)
    out = {"R": {**base["R"], "bind": False}, "V3": {**base["V3"], "bind": False}}
    for k, arm in ORIG.items():
        out[k] = {**FB.fl_unit(arm, root), "bind": True}
    for k, arm in NEW.items():
        out[k] = {**FB.fl_unit(arm, root, kind=FN.KIND), "bind": True}
    return out


def structure(root: Path = REPO) -> dict:
    """Each new arm's executed schedule against its original's (their init records): the same weights byte for byte,
    the same parameter blocks; the logical layers whose executed block differs."""
    out = {}
    for k, arm in NEW.items():
        me = FN.read_json(Path(root) / FN.rel(FN.init_record_path(arm)))
        og = FL.read_json(Path(root) / FN.rel(FL.init_record_path(ORIG[OF[k]])))
        w = {x: r["checkpoint"]["files_sha256"]["model.safetensors"] for x, r in ((k, me), (OF[k], og))}
        if len(set(w.values())) != 1:
            raise FB.ResultError(f"{k}: the init does not hold its original's weights: {w}")
        s, so = me["execution"]["layer_to_block"], og["execution"]["layer_to_block"]
        if len(s) != len(so) or me["execution"]["n_parameter_blocks"] != og["execution"]["n_parameter_blocks"]:
            raise FB.ResultError(f"{k}: the schedule's shape is not its original's")
        run, blk = VR._longest_run(s)
        run_o, blk_o = VR._longest_run(so)
        out[k] = {"arm": arm, "original_arm": ORIG[OF[k]], "fill": me["execution"].get("fill"),
                  "same_weights_sha256": w[k], "layer_to_block": s, "original_layer_to_block": so,
                  "logical_layers": len(s), "parameter_blocks": me["execution"]["n_parameter_blocks"],
                  "executions_per_block": me["execution"]["executions_per_block"],
                  "original_executions_per_block": og["execution"]["executions_per_block"],
                  "logical_layers_on_another_block": [p for p, (a, b) in enumerate(zip(s, so)) if a != b],
                  "longest_consecutive_execution": {"executions": run, "block": blk},
                  "original_longest_consecutive_execution": {"executions": run_o, "block": blk_o},
                  "init_record": FN.rel(FN.init_record_path(arm)),
                  "original_init_record": FN.rel(FL.init_record_path(ORIG[OF[k]]))}
    return out


def against_original(new: dict, orig: dict) -> dict:
    """The validations at the steps both logged and the 1,000-step training windows, new beside original with the
    difference (new minus original): the same data order, so the same sequences at the same step."""
    ov = {v["step"]: v for v in orig["validation"]}
    val = []
    for v in new["validation"]:
        o = ov.get(v["step"])
        if o is None:
            continue
        val.append({"step": v["step"], **{f"{x}": [v[x], o[x], None if v[x] is None or o[x] is None else
                                                   round(v[x] - o[x], 6)] for x in VAL_KEYS}})
    ow = {w["steps"]: w for w in orig["windows"]}
    win = [{"steps": w["steps"], **{x: [w[x], ow[w["steps"]][x], None if w[x] is None or ow[w["steps"]][x] is None
                                        else round(w[x] - ow[w["steps"]][x], 6)] for x in WIN_KEYS}}
           for w in new["windows"] if w["steps"] in ow]
    step0 = {}
    if new["validation"] and orig["validation"] and new["validation"][0]["step"] == orig["validation"][0]["step"] == 0:
        a, b = new["validation"][0], orig["validation"][0]
        step0 = {"val_hidden_by_layer": {p: [a["val_hidden_by_layer"].get(p), (b["val_hidden_by_layer"] or {}).get(p)]
                                         for p in sorted(a.get("val_hidden_by_layer") or {}, key=int)},
                 **{x: [a[x], b[x]] for x in VAL_KEYS}}
    return {"columns": ["new", "original", "new_minus_original"], "validation": val, "windows": win, "step0": step0}


def money(root: Path = REPO) -> dict:
    runs = []
    for run in sorted((Path(root) / VR.rel(FN.LOGS) / "runs").glob(f"{FN.KIND}_*")):
        o = run / "closeout/outcome.json"
        doc = json.loads(o.read_text()) if o.is_file() else {}
        runs.append({"run": run.name, "terminal": doc.get("terminal"), "money": doc.get("money"),
                     "minutes": (doc.get("money") or {}).get("elapsed_minutes")})
    g = json.loads((Path(root) / VR.rel(GRANT)).read_text())
    return {"attempts": runs,
            "all_in_usd_total": round(sum(float((r["money"] or {}).get("all_in_usd") or 0) for r in runs), 4),
            "ceiling_usd": g.get("ceiling_usd"), "expected_usd": (g.get("kinds") or {}).get(FN.KIND, {}).get(
                "expected_usd")}


def run(root: Path = REPO) -> dict:
    us = units(root)
    scopes = VR.fluid_scopes()
    st = structure(root)
    tr = {k: VR.training(us[k]["evidence_dir"]) for k in (*NEW, *ORIG)}
    mons = {k: FB.monitor(us[k]["evidence_dir"]) for k in NEW}
    d = FN.read_json(FN.DESIGN)
    return {"schema": SCHEMA, "kind": FN.KIND, "seed": SEED,
            "units": {k: {"arm": u["arm"], "unit": f"{u['arm']}-s{SEED}", "final_sha256": u["final_sha256"],
                          "training_run": u["training_run"], "evidence_dir": VR.rel(u["evidence_dir"]),
                          "store": str(u["store"])} for k, u in us.items()},
            "comparisons": [{"pair": f"{a}_minus_{b}"} for a, b in PAIRS],
            "design_comparisons": d["analysis"]["comparisons"],
            "evaluation": FB.evaluation(us, PAIRS),
            "decoding": {k: VR.decoding(u["store"], u["arm"], scopes) for k, u in us.items()},
            "kv_cache": {k: VR.kv_cache(u["store"], u["arm"]) for k, u in us.items()},
            "structure": st,
            "training": {k: tr[k] for k in NEW},
            "against_original": {k: against_original(tr[k], tr[OF[k]]) for k in NEW},
            "layers": {k: VR.layers(tr[k]) for k in NEW},
            "monitor": mons,
            "blocks_of_interest": {k: FB.blocks_of_interest(tr[k], mons[k], st[k]["layer_to_block"]) for k in NEW},
            "money": money(root),
            "primary": d["analysis"]["primary"], "consistency": d["analysis"]["consistency"],
            "no_decision_rule": d["analysis"]["no_rule"], "multiplicity": d["analysis"]["multiplicity"],
            "exposure": "eval-set-1 is development-exposed: nothing here is a never-seen blind result",
            "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    doc = run()
    if a.write:
        RESULT.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    print(json.dumps({m: doc["evaluation"]["modes"][m] for m in MODES}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
