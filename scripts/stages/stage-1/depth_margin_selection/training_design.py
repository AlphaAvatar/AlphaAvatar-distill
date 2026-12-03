"""The training design of depth_margin_selection's two new arms, in the schema DMR1's training chain reads ($0).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_margin_selection/training_design.py write|check

The arms are trained by the chain that trained D's own seed-20260726 unit's successors (DMR1's `train_driver`, SOB1's
unit state machine, TPI1's durability helpers), registered in `depth_merge.common.ARMS` as variant ``DMS``. That
chain reads its arm's design for the teacher, the recipe's derivation, the seeds and unit order, the evaluation
protocol and the storage. This file is generated from v1-new's committed design (``split_design.json``, the last
single-seed arm of SOB1's depth recipe) with ONLY these keys kept and these replaced (`KEEP`, `doc`); a test compares
every kept key. The recipe is not restated anywhere: each unit is SOB1's depth unit with ``training.changed_fields``
replaced (`depth_merge.plan.derive` compares every other field).
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.depth_margin_selection.common import ARMS, DMSError, REPO, design, rel, sha256_file  # noqa: E402

SOURCE = REPO / "configs/stages/stage-1/depth_merge/split_design.json"
OUT = REPO / "configs/stages/stage-1/depth_margin_selection/training_design.json"
#: the keys taken from the source unchanged (each read by the training chain)
KEEP = ("teacher", "lineage", "evaluation", "training_execution_stage", "stage", "cost_model")
#: SOB1's depth structure: 16 kept teacher blocks (structures.json :: arms.depth_only)
STRUCTURES = REPO / "logs/stages/stage-1/single_operator_budget/plans/structures.json"
#: D's own training session: the same 16-layer geometry, recipe and chain as these arms; its memory probes are the
#: basis of the memory expectation (v1-new's, which the source design carries, had two more trainable blocks)
D_TRAIN_REPORT = REPO / ("logs/stages/stage-1/single_operator_budget/runs/sob1_train_depth_only_20261122_223829/"
                         "evidence/report.json")


def memory_expected() -> dict:
    """The memory these 16-layer arms expect: D's MEASURED L40S probes (both seeds, first four optimizer steps)."""
    units = json.loads(D_TRAIN_REPORT.read_text())["units"]
    probes = [p for u in units.values() for p in (u.get("memory") or {}).get("probes") or []]
    if not probes:
        raise DMSError(f"{rel(D_TRAIN_REPORT)} holds no memory probes")
    alloc = max(p["peak_allocated_gib"] for p in probes)
    res = [min(p["peak_reserved_gib"] for p in probes), max(p["peak_reserved_gib"] for p in probes)]
    free = min(p["min_device_free_gib"] for p in probes)
    total = max(p["device_total_gib"] for p in probes)
    return {"basis": f"D's MEASURED L40S peaks ({rel(D_TRAIN_REPORT)} :: units.*.memory.probes, {len(probes)} probes "
                     "over both seeds): the same 16 layers, recipe, trainable parameters and chain as these arms",
            "measured_gib": {"peak_allocated": round(alloc, 2), "peak_reserved": [round(x, 2) for x in res],
                             "least_device_free": round(free, 2), "device_total": round(total, 2)},
            "estimate_gib": {"peak_allocated": round(alloc, 2), "peak_reserved": [round(x, 2) for x in res]},
            "risk": f"LOW-MODERATE: D ran this geometry with {free:.2f} GiB least free of {total:.2f}; each arm's "
                    "first four steps' memory_probe measures its own peak, reported after the run",
            "replaces": "v1-new's estimate in the source design (two more trainable fp32 blocks than D, about 42.4 GiB "
                        "allocated), which does not apply to 16-layer arms"}


def doc() -> dict:
    src = json.loads(SOURCE.read_text())
    d = design()
    sizes = json.loads(STRUCTURES.read_text())["arms"]["depth_only"]["checkpoint_bytes"]
    out = {"schema": "aadistill.stage1.depth_margin_selection.training_design/v1", "study_id": "DMS",
           "experiment": "depth_margin_selection",
           "status": "PREPARED at $0: nothing granted, issued, selected, built, trained or evaluated",
           "derived_from": {"path": rel(SOURCE), "sha256": sha256_file(SOURCE),
                            "rule": f"keys {list(KEEP)} kept verbatim; every other key below is this experiment's"},
           "design": {"path": "configs/stages/stage-1/depth_margin_selection/design.json",
                      "sha256": sha256_file(REPO / "configs/stages/stage-1/depth_margin_selection/design.json")}}
    for k in KEEP:
        out[k] = copy.deepcopy(src[k])
    tr = copy.deepcopy(src["training"])
    tr["seeds"] = [int(d["training"]["seed"])]
    tr["unit_order"] = {"arms": list(ARMS), "seeds": [int(d["training"]["seed"])]}
    tr["plans"] = "logs/stages/stage-1/depth_margin_selection/plans/training_plan_<arm>.json (depth_merge/plan.py " \
                  "--arm <arm> --init-record <its committed init record>)"
    tr["single_seed"] = copy.deepcopy(d["training"]["single_seed"])
    tr["memory"]["expected"] = memory_expected()
    if tr["derived_from"]["sha256"][:8] != d["training"]["source_plan"]["sha256_prefix"]:
        raise DMSError("v1-new's design derives from another depth plan than this design pins")
    out["training"] = tr
    out["arms"] = {a: {"label": d["arms"][a]["selection"], "geometry": {"num_hidden_layers": int(d["selection"]["keep"])},
                       "num_parameters": 2003851776, "execution": "each layer once",
                       "seeds": [int(d["training"]["seed"])],
                       "checkpoint_bytes": {"init_bf16": int(sizes["init_bf16"]), "final_fp32": int(sizes["final_fp32"]),
                                            "save_point": int(sizes["save_point"]), "rule": sizes["rule"]}}
                   for a in ARMS}
    st = d["storage"]
    out["storage"] = {"relay_prefix_root": st["relay_prefix_root"], "pod_root": st["pod_root"],
                      "local_store": st["local_store"],
                      "phase_2_finals": {"placement": {a: st["finals_placement"] for a in ARMS},
                                         "_placement": st["_finals_placement"]},
                      "relay_rotation": "keep",
                      "relay_margin_gib": float(src["storage"]["relay_margin_gib"]),
                      "closeout_archive_bytes_bound": int(src["storage"]["closeout_archive_bytes_bound"])}
    out["analysis"] = {"comparisons": d["analysis"]["comparisons"], "module": "depth_margin_selection/analysis.py"}
    out["authorizes"] = "nothing"
    return out


def render() -> str:
    return json.dumps(doc(), indent=1) + "\n"


def main(argv=None) -> int:
    cmd = (argv or sys.argv[1:] or ["check"])[0]
    if cmd == "write":
        OUT.write_text(render())
        print(f"wrote {rel(OUT)}")
        return 0
    same = OUT.is_file() and OUT.read_text() == render()
    print("the training design is the generated one" if same else "REFUSED: the training design is not generated")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
