#!/usr/bin/env python3
"""FAA's design ($0): SOB1's design with only this round's keys replaced, and its leaf-by-leaf difference from the
central comparator's design.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/ffn_attention_allocation/design.py --write | --check

The design has SOB1's schema, so SOB1's phase-2 chain (`single_operator_budget.common.bind`: the protocol, a
complete set, the unit state machine, the takeover) and DMR1's session (`depth_merge.session`: the pair driver, the
relay ledger, the attempt rule, the closeout) read it unchanged. Kept VERBATIM from SOB1's design: the teacher, the
lineage, the operators, the calibration, the evaluation protocol and the training execution stage. Its own: the arms
(two FFN / query-head splits, built with SOB1's FFN + attention operators on the teacher), the training block (the
units copy SOB1's FFN + attention unit of seed 20260726: ``source_plan``), the analysis, the storage and the status.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.ffn_attention_allocation import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.ffn_attention_allocation.design/v1"
VERBATIM = ("teacher", "lineage", "operators", "calibration", "evaluation", "training_execution_stage")
#: the training keys copied from SOB1's design unchanged (the recipe, the data, durability and memory rules)
TRAINING_VERBATIM = ("changed_fields", "same_for_every_arm", "recipe", "data", "counted_before_packing", "durability")
#: the analysis protocol keys kept from SOB1's design (the central comparator's own registered protocol)
ANALYSIS_VERBATIM = ("primary_items", "units_of_independence", "exposure", "no_elimination")
#: the per-object allowance over the formula size: FL-Next's rule, at least 4 x the largest measured overhead rounded
#: up to a whole MiB, measured here on the central arm's own save points and final (the same 36-block family)
MIB = 1 << 20
ALLOWANCE_FACTOR = 4


def central_sizes(root: Path = REPO) -> dict:
    """The central arm's measured relay objects (its eight save points and its final) against SOB1's formula."""
    run = Path(root) / "logs/stages/stage-1/single_operator_budget/runs" / C.central(root)["training_run"]
    u = C.central(root)["unit"]
    sp = C.read_json(run / f"evidence/{u}/savepoints.json")
    fin = C.read_json(run / f"evidence/{u}/final.json")
    form = C.read_json(Path(root) / C.central(root)["structures"])["arms"][C.central(root)["arm"]]["checkpoint_bytes"]
    sp_b = sorted({sum(int(v) for v in r["bytes"].values()) for r in sp})
    fin_b = sum(int(v) for v in fin["bytes"].values())
    return {"source": C.rel(run / f"evidence/{u}") + "/{savepoints,final}.json", "save_points": len(sp),
            "save_point_bytes": sp_b, "final_bytes": fin_b,
            "formula_bytes": {"save_point": int(form["save_point"]), "final": int(form["final_fp32"])},
            "overhead_bytes": {"save_point": max(sp_b) - int(form["save_point"]), "final": fin_b - int(form["final_fp32"])}}


def analysis(root: Path = REPO) -> dict:
    src = C.central_design(root)["analysis"]
    arms = C.arm_names(root)
    cen = "central"
    r = C.round_doc(root)
    return {
        "registered_before": "any initialization of this round is built, any unit trained or any set evaluated",
        "reference": {"central": f"SOB1's {C.central(root)['arm']} unit {C.central(root)['unit']}: its sealed final and "
                                 "both modes' sets (results/central_reuse.json), never retrained or re-evaluated"},
        "comparisons": [[arms[0], cen], [arms[1], cen], [arms[0], arms[1]]],
        "comparison_roles": {
            f"{arms[0]} - central": "more FFN compression, less attention compression, against the central split",
            f"{arms[1]} - central": "more attention compression, less FFN compression, against the central split",
            f"{arms[0]} - {arms[1]}": "the two new splits directly (registered before training)"},
        "primary": "thinking mode (H-T), static fluid formal core (570 items), after the same recovery: the three pairwise "
                   "differences, each record paired with the other arm's record of the same item (seed 20260726)",
        "key_secondary": "non-thinking mode (H-N), the same three comparisons, reported separately",
        **{k: copy.deepcopy(src[k]) for k in ANALYSIS_VERBATIM},
        "statistic": "per pair (X, Y): delta = (1 / 570) sum_items (y_X - y_Y) at seed 20260726; per independence group g, "
                     "d_g sums the group's item differences, n_g = |g| (SOB1's statistic at one seed)",
        "test": f"per pair, TPI1's two-sided group-level paired sign-flip test, B = 100,000, numpy default_rng("
                f"{r['analysis_seeds']['sign_flip']}) (SOB1's)",
        "effect_interval": f"per pair, the percentile 95% group-bootstrap interval of sum d / sum n, 10,000 resamples, "
                           f"default_rng({r['analysis_seeds']['bootstrap']}); reported beside the test, not the decision",
        "multiplicity": "family 1 (primary): the three thinking-mode pairs, Holm at family-wise alpha 0.05 with m = 3 "
                        "always (a pair that cannot be tested still counts in m and is never rejected). Family 2 (key "
                        "secondary): the three non-thinking pairs, Holm at 0.05 with m = 3, tested only if family 1 "
                        "rejects all three (SOB1's serial gatekeeping); otherwise every non-thinking pair is reported "
                        "descriptively (delta and interval, no test)",
        "decision": "formal only when the three arms' records cover all 570 items in the mode; then per pair X_BETTER / "
                    "Y_BETTER when the Holm-adjusted p <= 0.05, NOT_DISTINGUISHED otherwise -- never equivalence. A pair "
                    "that is NOT_DISTINGUISHED is reported as no distinguishable difference under this design, never as "
                    "equal, equivalent or stable",
        "scope": ["one training seed (20260726): the intervals resample items at FIXED checkpoints and say nothing about "
                  "training randomness",
                  "eval-set-1 is development-exposed: no result here is a never-seen blind one",
                  "near the same parameter scale, not strictly equal: each new arm differs from the central one by about "
                  "+/-0.585% of its parameters (reported exactly, never called parameter-matched)",
                  "a difference is that of the whole split (FFN width and query heads together); the two are not separated"],
        "descriptive": [
            "per arm and mode: the static core by reasoning axis (items, independence groups and records apart), the "
            "interactive episodes, every supporting unit's registered headline",
            "terminations apart from correctness: natural termination, repetition / degeneration stop, context-limit hit "
            "(right-censored length), protocol validity, generated tokens (mean and per termination kind)",
            "measured cost: optimizer-step seconds, GPU memory peaks, FLOPs per token (structures.json), training and "
            "evaluation minutes, dollars per arm (the pod's share)",
            "process diagnostics only: step-0 and validation CE / KD and training curves; never a basis for changing a "
            "structure, the recipe or adding an early-stop gate mid-run"],
        "main_judgement": "the formal reasoning evaluation after the full recovery; validation loss is a process "
                          "diagnostic only (maintainer brief 2026-12-23)",
        "no_elimination": "no arm is dropped or stopped on its initial or validation figures: both are trained 9,701 steps "
                          "and evaluated in both modes",
        "module": "ffn_attention_allocation/analysis.py (written before any result exists; reads the sealed sets)"}


def storage(root: Path = REPO) -> dict:
    r = C.round_doc(root)["storage"]
    meas = central_sizes(root)
    over = max(meas["overhead_bytes"].values())
    allowance = -(-ALLOWANCE_FACTOR * over // MIB) * MIB
    return {"relay_prefix_root": r["relay_prefix_root"], "pod_root": r["pod_root"], "local_store": r["local_store"],
            "phase_2_finals": {"placement": {a: "relay" for a in C.arm_names(root)},
                               "_placement": "each fp32 final stays on the relay where its session verified it (its "
                                             "rotation's room is free again after the save points are removed); the dev "
                                             "box receives the evidence. The storage plan (results/faa_storage.json) "
                                             "re-reads both live before every step"},
            "relay_rotation": "keep", "relay_margin_gib": 1.0, "closeout_archive_bytes_bound": 134217728,
            "rotation": "SOB1's two-copy save-point rotation, unchanged: a new save point is uploaded, re-downloaded "
                        "and re-hashed and its pointer handed off while the previous one stays; only then is the previous "
                        "one removed; the final is put beside ONE save point",
            "object_allowance": {"bytes": allowance,
                                 "rule": f"{ALLOWANCE_FACTOR} x the largest measured overhead over the formula size, "
                                         "rounded up to a whole MiB; every relay object (save point, final) is priced "
                                         "and admitted at its formula size + this",
                                 #: NOT under ``measured``: session.training_relay_need replays a ``measured`` block's
                                 #: byte sizes as THIS arm's, and these are the central arm's (another parameter count)
                                 "measured_on_central": {**meas, "factor_vs_overhead": round(allowance / max(1, over), 2)}},
            "parallel": "both arms' save-point rotations share the relay: every relay mutation of a rotation (upload, "
                        "verify, handoff, removal) and each final's put holds one pod-wide lock, so at most one transient "
                        "save point exists at a time (session.pair_relay_need)",
            "physical_objects": "an object on the relay or the dev box is counted once by its sha256 (a path that shares "
                                "an object adds nothing)"}


def design_doc(root: Path = REPO) -> dict:
    src = C.central_design(root)
    st = C.read_json(Path(root) / C.rel(C.STRUCTURES))
    sel = C.read_json(Path(root) / C.rel(C.SELECTION))
    r = C.round_doc(root)
    cplan = Path(root) / C.central(root)["training_plan"]
    tr = {k: copy.deepcopy(src["training"][k]) for k in TRAINING_VERBATIM}
    tr.update(
        derived_from={"path": C.central(root)["training_plan"], "sha256": C.sha256_file(cplan),
                      "rule": "each unit is SOB1's FFN + attention unit of seed 20260726 with only changed_fields "
                              "replaced (depth_merge/plan.py compares every other field): the central arm's recovery "
                              "recipe, unchanged"},
        source_plan={"path": C.central(root)["training_plan"], "sha256": C.sha256_file(cplan),
                     "unit": C.central(root)["unit"]},
        run_name_prefix="stage1_ffn_attention_allocation_",
        seeds=[C.seed(root)],
        unit_order={"arms": list(C.arm_names(root)), "seeds": [C.seed(root)]},
        plans="logs/stages/stage-1/ffn_attention_allocation/plans/training_plan_<arm>.json (depth_merge/plan.py --arm "
              "<arm> --init-record <its adopted init record>); before the build: plans/expected/ (status EXPECTED)",
        memory={**{k: copy.deepcopy(src["training"]["memory"][k]) for k in ("first_steps", "on_oom")},
                "card": "one NVIDIA L40S per arm (44.39 GiB as the central arm's probes read it)",
                "estimate": "plans/structures.json :: arms.<arm>.memory (from the central arm's MEASURED peaks)"},
        single_seed={"rule": "AGENTS.md 4.3: one seed per condition; a second seed only after this round's review; "
                             "no promotion threshold"},
        parallel={"rule": "the two new arms train at the same time on one pod with two L40S: one independent single-GPU "
                          "trainer per arm (its own model, optimizer, unit, output path, log, save points, resume "
                          "identity, final and evaluation binding), started together by the pair driver's barrier; "
                          "never DDP, never one after the other. The pod shares the teacher download, the pack and the "
                          "environment, never training state",
                  "failure": "an arm that fails ends alone: the other arm runs on; what it made durable is kept; a "
                             "later attempt of one arm alone (pair kind, --arm) resumes only that arm from its own "
                             "save points, never the other arm's or the central arm's"})
    arms = {}
    for arm, a in C.arms(root).items():
        s = st["arms"][arm]
        arms[arm] = {"label": a["label"], "label_zh": a["label_zh"], "geometry": dict(a["geometry"]),
                     "unchanged": ["num_hidden_layers", "hidden_size", "num_key_value_heads", "head_dim", "vocab_size",
                                   "tie_word_embeddings", "rope and norms", "every other configuration of the teacher"],
                     "build": ["FFN", "ATTENTION"],
                     "selection": {"FFN": f"ffn.activation_importance_v0 at {a['geometry']['intermediate_size']} on the "
                                          "teacher (calib.hybrid_d4_base@v2, the journal's config hash), on the pod",
                                   "ATTENTION": f"attention.activation_importance_v1 at {a['geometry']['num_attention_heads']} "
                                                "query heads on the teacher, from the journal's recorded full score "
                                                "table (selection.json :: attention.arms)",
                                   "composition": "one FrozenMapping keyed by root indices, materialized onto the teacher "
                                                  "(SOB1's FFN + attention build): neither operator reads a model the "
                                                  "other already pruned"},
                     "num_parameters": s["num_parameters"], "difference_from_central": s["difference_from_central"],
                     "query_heads_per_kv_group": s["query_heads_per_kv_group"],
                     "seeds": [C.seed(root)], "checkpoint_bytes": s["checkpoint_bytes"]}
    doc = {"schema": SCHEMA, "study_id": r["study_id"], "experiment": r["experiment"], "stage": r["stage"],
           "status": r["status"], "question": r["decided"]["question"], "decided": r["decided"],
           "round": {"path": C.rel(C.ROUND), "sha256": C.sha256_file(Path(root) / C.rel(C.ROUND))},
           "derived_from": {"path": C.central(root)["design"],
                            "sha256": C.sha256_file(Path(root) / C.central(root)["design"]),
                            "rule": f"keys {list(VERBATIM)} kept verbatim; training keys {list(TRAINING_VERBATIM)} "
                                    "verbatim; every other key below is this round's"},
           **{k: copy.deepcopy(src[k]) for k in VERBATIM},
           "baseline": {"central": dict(C.central(root)),
                        "rule": "the central comparator is SOB1's sealed FFN + attention unit of seed 20260726, reused; "
                                "U-FL stays the fixed depth-initialization reference for later combined studies and is "
                                "not part of this round (no 16-block sharing, recurrence or hidden-state MSE)"},
           "selection": {"path": C.rel(C.SELECTION), "sha256": C.sha256_file(Path(root) / C.rel(C.SELECTION))},
           "structures": {"path": C.rel(C.STRUCTURES), "sha256": C.sha256_file(Path(root) / C.rel(C.STRUCTURES))},
           "arms": arms, "training": tr,
           "engine_validation": None,
           "engine_validation_rule": "none in the plans: both arms are stock Qwen3 (36 blocks, each executed once), the "
                                     "architecture the evaluation engine already runs for the central arm; the adopted "
                                     "engine check (depth_recurrence.engine_check) is for recurrent execution. The "
                                     "build session loads each built init in vLLM at the formal context and generates "
                                     "(a smoke check of the 3- and 1-head-per-group configs), recorded with the build",
           "analysis": analysis(root), "storage": storage(root),
           "budget": {"proposals": {k: f"logs/stages/stage-1/ffn_attention_allocation/plans/proposal_{k}.json"
                                    for k in C.kinds(root).values()}, "grants": None},
           "authorizes": "nothing"}
    sel_ok = sel["attention"]["all_ok"]
    if not sel_ok:
        raise C.FAAError("the selection record does not hold a reusable attention table")
    return doc


def _flat(o, prefix: str = "") -> dict:
    if isinstance(o, dict) and o:
        out = {}
        for k, v in o.items():
            out.update(_flat(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    return {prefix: o}


def design_diff(root: Path = REPO) -> dict:
    """The FAA design against SOB1's design, leaf by leaf, by top-level key: verbatim keys must be equal; the rest are
    this round's (the arms' SOB1 counterpart is the central arm)."""
    src, new = C.central_design(root), C.read_json(Path(root) / C.rel(C.DESIGN))
    verbatim = {k: src[k] == new[k] for k in VERBATIM}
    tr = {k: src["training"][k] == new["training"][k] for k in TRAINING_VERBATIM}
    a, b = _flat(src["training"]), _flat(new["training"])
    tr_changed = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))
    ca = src["arms"][C.central(root)["arm"]]
    arm_rows = {arm: {"geometry": {"central": {k: ca["geometry"].get(k) for k in v["geometry"]}, "this": v["geometry"]},
                      "build": {"central": ca["build"], "this": v["build"]}}
                for arm, v in new["arms"].items()}
    return {"against": {"path": C.central(root)["design"], "sha256": C.sha256_file(Path(root) / C.central(root)["design"])},
            "verbatim_equal": verbatim, "training_verbatim_equal": tr,
            "training_leaves_changed": tr_changed, "arms": arm_rows,
            "own_keys": sorted(set(new) - set(VERBATIM)),
            "ok": all(verbatim.values()) and all(tr.values())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    doc = C.dumps(design_doc())
    if a.check:
        same = C.DESIGN.is_file() and C.DESIGN.read_text() == doc
        print("design.json is the derivation" if same else "REFUSED: design.json is not the derivation")
        return 0 if same else 1
    C.DESIGN.write_text(doc)
    (C.RESULTS).mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "faa_design_diff.json").write_text(C.dumps(design_diff()))
    print(f"wrote {C.rel(C.DESIGN)} and results/faa_design_diff.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
