#!/usr/bin/env python3
"""U-FL-Merge's formal result (after its ufl_merge_train session; $0, dev box): the merged-init arm against U-FL,
both modes, with V3-MSE-R and R beside them as existing references, all at seed 20260726 under one protocol.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/ufl_merge_result.py [--write]

Everything is read from the committed evidence and the secured stores by the FL Phase B readers (`fl_b_result`, on
V3-MSE-R's `v3_mse_result`), never retyped:

* **the units**: R's seed-20260726 unit and V3-MSE-R (sealed references), U-FL (``depth_loop_ufl_mse-s20260726``, the
  direct comparator, its sealed FL session) and this arm's one completed training of kind ``ufl_merge_train``; each
  checked as its registered result (`depth_end_residual_selection.analysis.condition_check`);
* **eval-set-1, both modes** (`fl_b_result.evaluation`): the 570-item static fluid core (558 independence groups),
  each unit's accuracy and, for each pair, the paired per-item difference with its percentile 95% group-bootstrap
  interval -- item sampling at the FIXED checkpoints, not training randomness; eval-set-1 is development-exposed;
  per-item transitions; the terminations (natural, degeneration, context limit: right-censored in length); every
  capability and behaviour unit's formal rows; decoding (generated tokens) and the engine's KV cache;
* **structure and training**: the two recurrent models' init records (the same schedule), this arm's effective
  trajectory, validations, state probe and gradient monitor (step 0 in-run), the endpoints and the longest blocks:
  DIAGNOSTICS, never a substitute for the formal evaluation and never a threshold;
* **money**: every attempt of both kinds, from its closeout.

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
from stages.depth_recurrence import ufl_merge as UM  # noqa: E402
from stages.depth_recurrence import v3_mse_result as VR  # noqa: E402

SCHEMA = "aadistill.stage1.depth_recurrence.ufl_merge_result/v1"
SEED, MODES = UM.SEED, VR.MODES
RESULT = UM.LOGS / "results" / "ufl_merge_result.json"
#: the design's comparison (the merged init against U-FL), then the existing references
PAIRS = (("UFLM", "UFL"), ("UFLM", "V3"), ("UFLM", "R"))


def units(root: Path = REPO) -> dict:
    base = VR.units(None, root)
    return {"R": {**base["R"], "bind": False}, "V3": {**base["V3"], "bind": False},
            "UFL": {**FB.fl_unit(UM.UFL_ARM, root), "bind": True},
            "UFLM": {**FB.fl_unit(UM.ARM, root, kind=UM.TRAIN_KIND), "bind": True}}


def structure(root: Path = REPO) -> dict:
    """U-FL's and this arm's executed schedules from their init records: they must be the same schedule."""
    ufl = UM.imported("ufl_init_record", root)
    me = UM.read_json(Path(root) / UM.rel(UM.INITS / "init_record.json"))
    keys = ("layer_to_block", "root_layer_of_layer", "n_logical_layers", "n_parameter_blocks", "executions_per_block")
    same = {k: ufl["execution"][k] == me["execution"][k] for k in keys}
    if not all(same.values()):
        raise FB.ResultError(f"the merged arm's schedule is not U-FL's: {same}")
    return {"same_schedule_as_u_fl": same, "layer_to_block": me["execution"]["layer_to_block"],
            "weights": {"UFL": ufl["checkpoint"]["files_sha256"]["model.safetensors"],
                        "UFLM": me["checkpoint"]["files_sha256"]["model.safetensors"]}}


def money(root: Path = REPO) -> dict:
    runs = []
    for kind in (UM.BUILD_KIND, UM.TRAIN_KIND):
        for run in sorted((Path(root) / VR.rel(UM.LOGS) / "runs").glob(f"{kind}_*")):
            o = run / "closeout/outcome.json"
            doc = json.loads(o.read_text()) if o.is_file() else {}
            runs.append({"kind": kind, "run": run.name, "terminal": doc.get("terminal"), "money": doc.get("money")})
    return {"attempts": runs, "all_in_usd_total": round(sum(float((r["money"] or {}).get("all_in_usd") or 0)
                                                            for r in runs), 4)}


def run(root: Path = REPO) -> dict:
    us = units(root)
    scopes = VR.fluid_scopes()
    tr = VR.training(us["UFLM"]["evidence_dir"])
    mon = FB.monitor(us["UFLM"]["evidence_dir"])
    st = structure(root)
    d = UM.read_json(UM.DESIGN)
    return {"schema": SCHEMA, "kind": UM.TRAIN_KIND, "seed": SEED,
            "units": {k: {"arm": u["arm"], "unit": f"{u['arm']}-s{SEED}", "final_sha256": u["final_sha256"],
                          "training_run": u["training_run"], "evidence_dir": VR.rel(u["evidence_dir"]),
                          "store": str(u["store"])} for k, u in us.items()},
            "comparisons": [{"pair": f"{a}_minus_{b}"} for a, b in PAIRS],
            "evaluation": FB.evaluation(us, PAIRS),
            "decoding": {k: VR.decoding(u["store"], u["arm"], scopes) for k, u in us.items()},
            "kv_cache": {k: VR.kv_cache(u["store"], u["arm"]) for k, u in us.items()},
            "structure": st, "training": tr, "layers": VR.layers(tr), "monitor": mon,
            "blocks_of_interest": FB.blocks_of_interest(tr, mon, st["layer_to_block"]),
            "money": money(root), "interval": d["analysis"]["interval"], "set": d["analysis"]["set"],
            "no_decision_rule": d["analysis"]["no_rule"], "multiplicity": d["analysis"]["multiplicity"],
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
