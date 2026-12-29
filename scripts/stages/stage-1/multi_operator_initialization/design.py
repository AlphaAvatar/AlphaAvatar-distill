#!/usr/bin/env python3
"""MOI's two training designs ($0, dev box), each MOS's design with only this round's keys replaced, in SOB1's schema
so that SOB1's phase-2 chain and DMR1's session (`depth_merge.plan`, `depth_merge.session`) read them unchanged.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/design.py --write | --check

* ``design.json`` -- the hybrid arm's own design (`depth_merge.common.ARMS`). Its unit is the completed Q24 + MOS
  seed-20260726 unit (MOS's FROZEN formal plan, pinned by sha256) with only the declared fields replaced: the names,
  the pod paths, the initialization's identity (the hybrid's built init) and the term (``layers: logical_position``,
  the weight the hybrid's own calibrated coefficient -- null until it is measured and frozen). The recurrent
  execution (the recurrent config the init record binds, ``layer_to_block``) enters the plan beside the unit config
  (`depth_merge.plan.derive`'s recurrent branch), and the engine validation is U-FL's (run in the arm's own session).
* ``mos_training_design_s20260801.json`` -- a training design registered BESIDE MOS's for the arm ``mos_q24``
  (`depth_merge.common.EXTRA_DESIGNS`, the mechanism R's and U-FL's second seeds used). Its unit is SOB1's FFN +
  attention unit of THE SAME SEED (``ffn_attention-s20260801``) with FAA's declared changes (the Q24 init) and MOS's
  (the term, at MOS's frozen 3.8, its record unchanged); its plan, finals record, relay prefix and pod paths are this
  round's. `plans.py` compares the derived plan leaf by leaf with seed 1's frozen plan.

Kept VERBATIM from MOS's design: the teacher, the lineage, the operators, the calibration, the training execution
stage, the evaluation protocol, the training recipe / data / durability / memory steps, and the analysis's registered
items, independence groups, statistic, test and interval.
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

from stages.multi_operator_initialization import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.multi_operator_initialization.design/v1"
VERBATIM = ("teacher", "lineage", "operators", "calibration", "training_execution_stage")
TRAINING_VERBATIM = ("same_for_every_arm", "recipe", "data", "counted_before_packing", "durability")
ANALYSIS_VERBATIM = ("primary_items", "units_of_independence", "exposure", "statistic", "test", "effect_interval")
SOB1_PLAN = "logs/stages/stage-1/single_operator_budget/plans/training_plan_ffn_attention.json"
FL_DESIGN = "configs/stages/stage-1/depth_recurrence/v3_mse_fl_training_design.json"
SEED2_PLAN = "logs/stages/stage-1/multi_operator_initialization/plans/training_plan_mos_q24_s20260801.json"
SEED2_FINALS = "logs/stages/stage-1/multi_operator_initialization/storage/finals_mos_q24_s20260801.json"


def mos_design(root: Path = C.REPO) -> dict:
    return C.read_json(C.source_path("design", root))


def pin(rel: str, root: Path = C.REPO) -> dict:
    return {"path": rel, "sha256": C.sha256_file(Path(root) / rel)}


def storage(src: dict, r: dict, placement: dict) -> dict:
    return {**{k: copy.deepcopy(src["storage"][k]) for k in
               ("relay_rotation", "relay_margin_gib", "closeout_archive_bytes_bound", "rotation", "object_allowance",
                "physical_objects")},
            **r["storage"],
            "phase_2_finals": {"placement": placement,
                               "_placement": "each fp32 final stays on the relay where its session verified it; the dev "
                                             "box receives the evidence"}}


def analysis(src: dict, hybrid: str, seed2: dict, st: dict) -> dict:
    a = {k: copy.deepcopy(src["analysis"][k]) for k in ANALYSIS_VERBATIM}
    h = st["hybrid"]
    dl, vs = h["deletions"], h["versus_comparator"]
    fl = h["estimates"]["step"]["training_flops_ratio_to_q24_mos"]
    blocks, logical = h["depth"]["n_parameter_blocks"], h["depth"]["n_logical_layers"]
    a.update(
        registered_before=("any MOI set exists, the hybrid's init is built or its coefficient measured (2026-12-27; "
                           "the hybrid's configuration revised 2026-12-28, still before any of them)"),
        comparator={"mos_q24-s20260726": "the completed Q24 + MOS seed 20260726 unit (mos_train_20261226_185111): its "
                                         "final e4175b18... and both modes' sealed sets as MOS's analysis read them "
                                         "(results/mos_analysis.json), never retrained or regenerated"},
        comparisons=[[hybrid, "mos_q24"]],
        comparison_roles={f"{hybrid} - mos_q24": (
            f"the hybrid (width {dl['width']:,} + depth {dl['depth']:,} deleted, r = {dl['ratio_width_to_depth']}) "
            f"against Q24 + MOS (width {st['teacher']['num_parameters'] - vs['comparator_parameters']:,} "
            "deleted): the same objective, data, recipe and recovery budget, seed 20260726 both, the hybrid's final "
            f"count {vs['difference']:+,} ({100 * vs['relative']:+.3f}%) from the comparator's")},
        primary=(f"thinking mode (H-T), static fluid formal core (570 items), after the full recovery: the one pair "
                 f"{hybrid} - mos_q24 at seed 20260726, each record paired with the other arm's record of the same "
                 "item"),
        key_secondary="non-thinking mode (H-N), the same pair",
        multiplicity=("one pair per mode, so Holm with m = 1 (the plain two-sided test at 0.05). Family 1 (primary): "
                      "the thinking-mode pair. Family 2 (key secondary): the non-thinking pair, tested only if family 1 "
                      "rejects (SOB1's serial gatekeeping); otherwise reported descriptively (delta and interval, no "
                      "test). MOS's registered analysis, one pair"),
        decision=("formal only when both arms' records cover all 570 items in the mode; then HYBRID_BETTER / "
                  "Q24_MOS_BETTER when the (m = 1) p <= 0.05, NOT_DISTINGUISHED otherwise -- never equivalence"),
        repeatability={
            "what": (f"Q24 + MOS seed {seed2['seed']} ({seed2['unit']}) and seed 20260726 (mos_q24-s20260726), each "
                     "reported per mode in full (correct items, axes, terminations), and their difference "
                     "(seed 20260801 - seed 20260726) with a 95% group-bootstrap interval that resamples the "
                     "independence groups -- each item's two seeds together -- (10,000 resamples, "
                     "default_rng(20261120)); DESCRIPTIVE: no test, no decision"),
            "never": ["pooled with the hybrid into a two-seed paired comparison (one hybrid seed against two baseline "
                      "seeds is not a two-seed comparison)",
                      "a choice of the lower baseline seed as the hybrid's comparator: the primary pair is fixed "
                      "above, before any set exists",
                      "read as equivalence or stability: two seeds do not characterize training randomness"]},
        no_elimination="no arm is dropped or stopped on its initial or validation figures: both train 9,701 steps "
                       "and are evaluated in both modes",
        scope=["eval-set-1 has been used in development: not a blind result",
               "the intervals resample item groups at FIXED checkpoints: they do not contain the distribution of "
               "training randomness",
               "one hybrid seed: exploratory evidence (AGENTS.md 4.1); two Q24 + MOS seeds cannot establish "
               "equivalence or stability",
               f"token- and step-matched, not FLOPs-matched: the hybrid executes {logical} logical layers on {blocks} "
               f"parameter blocks with a wider FFN (training FLOPs per token {fl:.3f} x the comparator's, "
               "structure.json); a fixed-budget comparison of parameters, not of compute"])
    return a


def hybrid_design(root: Path = C.REPO) -> dict:
    src = mos_design(root)
    r = C.round_doc(root)
    st = C.read_json(Path(root) / C.rel(C.STRUCTURE))
    h = st["hybrid"]
    arm = C.hybrid_arm(root)
    hy = r["arms"]["hybrid"]
    mos_plan = C.source(root)["training_plan"]
    fl = C.read_json(Path(root) / FL_DESIGN)
    tr = {k: copy.deepcopy(src["training"][k]) for k in TRAINING_VERBATIM}
    tr.update(
        changed_fields=["unit", "arm", "config.run_name", "config.student_path", "config.out_dir",
                        "config.lineage.initialization", "config.loss.module_output"],
        changed_fields_rule="the unit's name, run name and pod paths (this round's), the initialization's identity "
                            "(the hybrid's built untrained init) and the term's layer map and weight (layers "
                            "logical_position, the hybrid's own calibrated coefficient); every other field of the "
                            "unit config is the completed Q24 + MOS unit's (depth_merge/plan.py compares them)",
        derived_from={**pin(mos_plan, root), "rule": "the unit is the completed Q24 + MOS seed-20260726 unit (MOS's "
                                                     "FROZEN formal plan) with only changed_fields replaced"},
        source_plan={**pin(mos_plan, root), "unit": C.source(root)["unit"]},
        run_name_prefix="stage1_multi_operator_initialization_",
        seeds=[int(hy["seed"])],
        unit_order={"arms": [arm], "seeds": [int(hy["seed"])]},
        plans=("logs/stages/stage-1/multi_operator_initialization/plans/training_plan_" + arm + ".json, derived only "
               "from the adopted init record and the frozen coefficient (plans.py formal); before: plans/expected/ "
               "(status EXPECTED, the initialization's identity and the coefficient null)"),
        memory={**{k: copy.deepcopy(src["training"]["memory"][k]) for k in ("first_steps", "on_oom")},
                "card": "one NVIDIA L40S per arm",
                "estimate": "plans/structure.json :: hybrid.estimates (DERIVED); the real peaks are the prep session's "
                            "engineering steps on the built init (typical and worst-case KD rows)"},
        single_seed={"rule": "AGENTS.md 4.3: one seed per condition; no second hybrid seed this round (maintainer "
                             "brief 2026-12-27); no promotion threshold"},
        coefficient={"record": C.rel(C.COEFFICIENT), "status": "NOT MEASURED",
                     "rule": "the round's: rho_b = ||g_MOS,b|| / ||g_(0.25 CE + KD),b|| at the built untrained init on "
                             "MOS's eight registered batches, lambda = round_2sig(0.25 / median rho) "
                             "(calibration.py; MOS's gradient passes and rounding, a shared parameter counted once)",
                     "binding": "the formal plan carries the frozen value in loss.module_output.weight and the record's "
                                "sha256; the config hash binds the value and every checkpoint binds the config hash"})
    mo = {k: hy["module_output"][k] for k in ("points", "layers", "rows", "error", "combine")}
    mo = {"weight": None, **mo}
    g = h["final"]["geometry"]
    arms = {arm: {"label": hy["label"], "label_zh": hy["label_zh"],
                  "structure": (f"FAA's attention ({g['num_attention_heads']} of 32 query heads, every KV head) and FFN "
                                f"{g['intermediate_size']:,} on the teacher's {h['depth']['n_logical_layers']} blocks "
                                f"(the width step: {h['stages']['after_width']:,} parameters, never persisted), then "
                                f"U-FL's {h['depth']['n_parameter_blocks']} kept blocks executed on "
                                f"{h['depth']['n_logical_layers']} logical positions (previous-kept fill, recurrent "
                                f"sharing): {h['stages']['after_depth']:,}"),
                  "initialization": {"record": C.rel(C.INITS / arm / "init_record.json"), "status": "NOT BUILT",
                                     "rule": "built once by moi_prep from the original teacher (width -> depth, no "
                                             "recovery between them), adopted by inits.py; never a trained weight"},
                  "module_output": {"config": mo, "status": hy["module_output"]["weight_status"],
                                    "objective_id": "module_output_relative_squared_error/v1"},
                  "num_parameters": h["final"]["num_parameters"], "seeds": [int(hy["seed"])],
                  "checkpoint_bytes": h["final"]["checkpoint_bytes"],
                  "execution": {"layer_to_block": h["depth"]["layer_to_block"],
                                "recurrent_config": dict(h["recurrent_config"])}}}
    ev = copy.deepcopy(fl["engine_validation"])
    ev["where"] = ("the hybrid's own training session (its arm of the pair), on the pod, after setup and before its "
                   "READY: a result that does not stand trains nothing (the pair then releases neither arm)")
    evaluation = {"set": src["evaluation"]["set"],
                  "every_item": "every item of every unit, in both modes, for the recovered hybrid",
                  "protocol": copy.deepcopy(src["evaluation"]["protocol"]),
                  "models": {"post_recovery": f"{arm} x seed {hy['seed']} after the full recovery, both modes"},
                  "comparator": "the completed Q24 + MOS seed 20260726 unit's sealed sets (both modes), reused after "
                                "their identity and protocol are re-checked, never regenerated",
                  "not_planned": "no evaluation of the untrained initialization (the study compares recovered models)"}
    return {"schema": SCHEMA, "study_id": r["study_id"], "experiment": r["experiment"], "stage": r["stage"],
            "status": r["status"], "question": r["decided"]["question"], "decided": r["decided"],
            "round": pin(C.rel(C.ROUND), root),
            "derived_from": {**pin(C.source(root)["design"], root),
                             "rule": f"keys {list(VERBATIM)}, evaluation.protocol, training keys {list(TRAINING_VERBATIM)}"
                                     f", training.memory steps and analysis keys {list(ANALYSIS_VERBATIM)} kept "
                                     "verbatim; every other key below is this round's"},
            **{k: copy.deepcopy(src[k]) for k in VERBATIM},
            "evaluation": evaluation,
            "baseline": {"comparator": {"study": "MOS", "arm": "mos_q24", "unit": C.source(root)["unit"],
                                        "training_plan": mos_plan, "training_run": C.source(root)["training_run"],
                                        "finals_record": C.source(root)["finals_record"],
                                        "analysis": C.source(root)["analysis"]},
                         "rule": "the one comparator is the completed Q24 + MOS seed 20260726 unit, reused"},
            "arms": arms, "training": tr,
            "structure": pin(C.rel(C.STRUCTURE), root), "selection": pin(C.rel(C.SELECTION), root),
            "engine_validation": ev,
            "engine_validation_rule": "U-FL's (depth_recurrence/engine_check.py): vLLM generates the recurrent model's "
                                      "and its unrolled stock control's continuations, HF re-scores them; run in the "
                                      "hybrid's own session (mode run), never reused from another schedule",
            "analysis": analysis(src, arm, C.seed2(root), st),
            "design_history": {"superseded": copy.deepcopy(r["superseded"]), "revisions": r["decided"]["revisions"],
                               "rule": "a superseded candidate is never built, trained or used as a control in this "
                                       "round; its figures are not carried to the current one"},
            "storage": storage(src, r, {arm: "relay"}),
            "budget": {"proposals": {k: f"logs/stages/stage-1/multi_operator_initialization/plans/proposal_{k}.json"
                                     for k in C.kinds(root).values()}, "grants": None},
            "authorizes": "nothing"}


def seed2_design(root: Path = C.REPO) -> dict:
    """MOS's design with only the second seed's keys replaced (module docstring)."""
    src = mos_design(root)
    r = C.round_doc(root)
    s2 = C.seed2(root)
    faa = C.read_json(Path(root) / "configs/stages/stage-1/ffn_attention_allocation/design.json")
    d = copy.deepcopy(src)
    seed = int(s2["seed"])
    d.update(study_id=r["study_id"], status=("MOI round 1, the second seed of Q24 + MOS: PREPARED at $0, nothing "
                                              "granted or issued"),
             decided=r["decided"], round=pin(C.rel(C.ROUND), root),
             derived_from={**pin(C.source(root)["design"], root),
                           "rule": "MOS's design with ONLY the seed, its source unit, the unit order, the plan and "
                                   "finals paths, the storage roots and the status replaced (design_diff in plans.py "
                                   "lists every changed leaf)"})
    tr = d["training"]
    tr.update(
        changed_fields=sorted(set(faa["training"]["changed_fields"]) | set(src["training"]["changed_fields"])),
        changed_fields_rule="FAA's declared changes (the Q24 init's identity and paths) and MOS's (the term) over "
                            "SOB1's FFN + attention unit of the same seed: the two derivations seed 1's unit went "
                            "through, in one step",
        derived_from={**pin(SOB1_PLAN, root),
                      "rule": f"the unit is SOB1's ffn_attention-s{seed} with only changed_fields replaced; FAA's Q24 "
                              "plan and MOS's plan hold no unit of this seed"},
        source_plan={**pin(SOB1_PLAN, root), "unit": f"ffn_attention-s{seed}"},
        run_name_prefix="stage1_multi_operator_initialization_",
        seeds=[seed], unit_order={"arms": ["mos_q24"], "seeds": [seed]},
        plan=SEED2_PLAN,
        plans=f"{SEED2_PLAN} (plans.py seed2 --write); seed 1's plan stays as frozen",
        seed_decision={"by": r["decided"]["by"],
                       "what": f"a second training seed ({seed}) of the reference recipe; the seed changes the data "
                               "order and the validation order only (plans.py :: seed_effects); lambda 3.8 unchanged",
                       "independence": "the unit's name, relay prefix, finals record, evidence and closeouts are its "
                                       "own; seed 1's completion never counts for it and no seed-1 save point or final "
                                       "is a resume source"},
        single_seed={"rule": "one seed in THIS design: the second seed's unit alone (seed 1's unit is MOS's design's)"})
    tr["coefficient"] = {**copy.deepcopy(src["training"]["coefficient"]), "status": "FROZEN",
                         "record_sha256": C.sha256_file(Path(root) / src["training"]["coefficient"]["record"]),
                         "binding": "MOS's frozen record (3.8), unchanged and bound by sha256; its standing for this "
                                    "unit is coefficients.seed2_problems (the sealed measurement re-derived under its "
                                    "own identity; the implementation difference exactly the compat record's)"}
    d["arms"]["mos_q24"]["seeds"] = [seed]
    d["arms"]["mos_q24"]["module_output"]["status"] = "FROZEN: MOS's coefficient.json, 3.8"
    d["storage"] = {**d["storage"], **r["storage"], "finals_record": SEED2_FINALS}
    d["evaluation"]["models"] = {"post_recovery": f"mos_q24 x seed {seed} after the full recovery, both modes"}
    d["analysis"] = {"see": "design.json :: analysis.repeatability (descriptive)", "registered_in": C.rel(C.DESIGN)}
    d["budget"] = {"proposals": {"train": "logs/stages/stage-1/multi_operator_initialization/plans/proposal_moi_train.json"},
                   "grants": None}
    d.pop("diagnostic", None)
    d["diagnostic"] = {"see": "MOS's design (the sealed coefficient diagnostic); not repeated for a second seed"}
    return d


ROBUST_PLAN = "logs/stages/stage-1/multi_operator_initialization/plans/training_plan_moi_ffn4864_q24_u28_rmos.json"
ROBUST_FINALS = "logs/stages/stage-1/multi_operator_initialization/storage/finals_moi_ffn4864_q24_u28_rmos.json"
ROBUST_RELAY_ROOT = "durable/stage1_multi_operator_initialization_rmos"
ROBUST_DECISION = ("maintainer brief 2026-12-29 (UTC, third), on 6fc721d5: the robust MOS calibration's result and the "
                   "engineering repairs accepted; the hybrid's formal recovery recipe changed -- the outlier exclusion "
                   "is used in TRAINING as well as in the calibration, at the fixed lambda 7.2 on the robust MOS "
                   "(68 terms), for all 9,701 steps; no re-measurement, no coefficient search, no continuation of the "
                   "stopped lambda = 0.019 training, no Q24 second seed")


def robust_design(root: Path = C.REPO) -> dict:
    """The robust MOS recovery recipe's design: the hybrid's committed design (``design.json``) with ONLY the recipe's
    keys replaced (module docstring of `robust_recipe`): the term's config (the frozen exclusion, the no-gradient
    diagnostic of the excluded terms), the coefficient (the frozen 7.2), the plan, finals and relay roots (its own),
    the run name prefix and the status. Every other key -- the teacher, lineage, data, packing, KD mask, optimizer,
    schedule, precision, evaluation protocol, comparator -- is the hybrid design's, verbatim."""
    from stages.multi_operator_initialization import recal_driver as RD
    src = C.read_json(Path(root) / C.rel(C.DESIGN))
    arm = C.hybrid_arm(root)
    sess = C.robust_train_session(root)
    d = copy.deepcopy(src)
    ex = {p: sorted(int(x) for x in ls) for p, ls in RD.excluded_terms(root).items() if ls}
    coef = Path(root) / C.rel(C.ROBUST_COEFFICIENT)
    d.update(status=("the robust MOS recovery recipe: PREPARED at $0 (READY_FOR_REVIEW), nothing granted, issued or "
                     "trained"),
             decided={**copy.deepcopy(src["decided"]), "recipe": {"by": ROBUST_DECISION}},
             derived_from={**pin(C.rel(C.DESIGN), root),
                           "rule": "the hybrid's design with ONLY the term's config, the coefficient, the plan / finals "
                                   "/ relay roots, the run name prefix, the kind and the status replaced "
                                   "(plans.py robust_diff lists every changed leaf of the plan)"})
    mo = d["arms"][arm]["module_output"]
    mo["config"] = {**mo["config"], "excluded_terms": ex, "diagnose_excluded": True}
    mo["status"] = "FROZEN: robust_coefficient.json, 7.2 -- the ROBUST objective's coefficient only (never the full MOS)"
    mo["recipe"] = {
        "objective": "L_train = 0.25 L_CE + L_KD + 7.2 L_MOS^robust; L_MOS^robust = 1/2 (mean over the retained "
                     "attention terms + mean over the retained FFN terms), the frozen exclusion's terms not built",
        "fixed": "the exclusion and the coefficient fixed for all steps: no dynamic outlier detection, no reselection, "
                 "no warmup, no dynamic or grouped weights, no extra loss",
        "not_a_layer_deletion": "an excluded term is the module-output supervision of that logical position only: every "
                                "logical position still executes; nothing is frozen or detached; CE, KD and later "
                                "terms' gradients flow through it; the shared block's other calls keep their terms",
        "diagnostic": "the excluded terms' errors are read on the same forwards without gradient "
                      "(loss.module_output.diagnose_excluded) and logged beside the optimized term, with the full MOS "
                      "as a diagnostic aggregate"}
    d["arms"] = {arm: d["arms"][arm]}
    tr = d["training"]
    tr.update(run_name_prefix="stage1_moi_rmos_", seeds=[int(d["arms"][arm]["seeds"][0])],
              unit_order={"arms": [arm], "seeds": [int(d["arms"][arm]["seeds"][0])]},
              plan=ROBUST_PLAN,
              plans=f"{ROBUST_PLAN} (plans.py robust --write); round 1's hybrid plan stays as committed",
              kind=sess["kind"],
              independence=("its own unit run name, relay prefix root, finals record, evidence and closeouts; the "
                            "stopped lambda = 0.019 training's save points are never a resume source (another config "
                            "hash), and its plan, logs and checkpoints are left as they are"))
    tr["coefficient"] = {"record": C.rel(C.ROBUST_COEFFICIENT), "status": "FROZEN",
                         "record_sha256": C.sha256_file(coef) if coef.is_file() else None,
                         "rule": "robust_calibration.json :: re_measurement (lambda = round_2sf(0.25 / median_b "
                                 "rho_b^robust), measured once by moi_recal_20261229_201109)",
                         "binding": "the frozen robust record (7.2) by sha256; its standing is "
                                    "robust_recipe.coefficient_problems"}
    d["storage"] = {**d["storage"], "relay_prefix_root": ROBUST_RELAY_ROOT, "finals_record": ROBUST_FINALS,
                    "phase_2_finals": {**d["storage"]["phase_2_finals"], "placement": {arm: "relay"}}}
    d["evaluation"] = {**d["evaluation"], "models": {"post_recovery": f"{arm} (robust recipe) after the full "
                                                                      "recovery, both modes"}}
    d["analysis"] = {**d["analysis"], "question": (
        "at a near-equal final parameter budget, recovered under ONE robust rule for the auxiliary term (persistent "
        "outliers excluded, lambda by the same gradient-ratio rule), does the ~3.3:1 width-depth hybrid beat pure "
        "attention + FFN width compression (Q24 + MOS seed 20260726, whose robust set is empty, lambda 3.8)?"),
        "caveats": ["a comparison of two structures under one rule that generates each recipe, not of two models at "
                    "the same coefficient and supervision set (3.8 / 72 terms against 7.2 / 68 terms)",
                    "the robust rule was set after diagnosing the failed hybrid training: a method iteration, not a "
                    "confirmatory experiment blind to earlier results",
                    "the final parameter counts are close (2.029B / 2.022B); the training compute is not equal (36 "
                    "independent blocks against 28 blocks at 36 logical positions, FFN 3,200 against 4,864)",
                    "one seed: no evidence across training seeds",
                    "eval-set-1 is development-exposed and reported as such"]}
    d["budget"] = {"proposals": {sess["kind"]: f"logs/stages/stage-1/multi_operator_initialization/plans/"
                                               f"proposal_{sess['kind']}.json"}, "grants": None}
    return d


FILES = {"hybrid": (C.DESIGN, hybrid_design), "seed2": (C.SEED2_DESIGN, seed2_design),
         "robust": (C.ROBUST_RECIPE, robust_design)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    bad = []
    for name, (p, fn) in FILES.items():
        text = C.dumps(fn())
        if a.check:
            if not p.is_file() or p.read_text() != text:
                bad.append(C.rel(p))
        else:
            p.write_text(text)
            print(f"wrote {C.rel(p)}")
    if a.check:
        print("REFUSED: not the derivation: " + ", ".join(bad) if bad else "both designs are the derivation")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
