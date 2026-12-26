#!/usr/bin/env python3
"""MOS's design and evidence ($0, dev box): FAA's design with only this study's keys replaced, and the check of every
record the study binds -- the untrained Q24 initialization, the teacher, FAA's Q24 plan, its pack, its training run,
its final and both modes' sealed sets.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/module_output_supervision/design.py {design --write|--check | evidence [--write]}

The design has SOB1's schema, so SOB1's phase-2 chain (`single_operator_budget.common.bind`) and DMR1's session
(`depth_merge.session`) read it unchanged. Kept VERBATIM from FAA's design: the teacher, the lineage, the operators,
the calibration, the training execution stage, the evaluation PROTOCOL, the training recipe / data / durability, the
analysis's registered items and independence groups. Its own: the arm (Q24's structure and init, the module-output
term), the coefficient's status, the diagnostic, the analysis (one pair), the evaluation's models (the recovered arm
in both modes; the sealed Q24 sets as the comparator; NO evaluation of the untrained initialization is planned), the
storage and the status.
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

from stages.module_output_supervision import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.module_output_supervision.design/v1"
VERBATIM = ("teacher", "lineage", "operators", "calibration", "training_execution_stage")
TRAINING_VERBATIM = ("same_for_every_arm", "recipe", "data", "counted_before_packing", "durability")
ANALYSIS_VERBATIM = ("primary_items", "units_of_independence", "exposure", "no_elimination", "statistic", "test",
                     "effect_interval")
EVIDENCE = "mos_evidence.json"
PACK = "artifacts/stages/stage-2/teacher_modes/packs_6cat/A-MIX-6cat-sr"


def faa_design(root: Path = REPO) -> dict:
    return C.read_json(C.source_path("design", root))


def registered_batches(ids, mask, content, cfg: dict, n: int, worst_rule: str) -> dict:
    """The diagnostic's batches and worst-case pair from a pack's training blocks (one rule, used where the design is
    derived and by the pod driver on the pack it fetched): optimizer steps floor(k x total / n) of the unit's stream,
    each step's block indices and KD rows; the worst case the ``blocks_per_step`` sequences with the most KD rows
    (ties by index); the per-sequence KD-row quantiles."""
    from aadistill.training.train import prediction_mask, stream_block_indices
    kd = prediction_mask(mask, cfg["loss"]["kd_scope"], content, input_ids=ids, think_ids=None).sum(1)
    total = int(cfg["schedule"]["total_steps"])
    bps = int(cfg["batch"]["blocks_per_step"])
    batches = []
    for s in [(k * total) // n for k in range(n)]:
        ix = [int(i) for i in stream_block_indices(int(ids.shape[0]), int(cfg["seed"]), s * bps, bps)]
        batches.append({"step": s, "block_indices": ix, "kd_rows": [int(kd[i]) for i in ix],
                        "kd_total": int(sum(int(kd[i]) for i in ix))})
    order = sorted(range(int(ids.shape[0])), key=lambda i: (-int(kd[i]), i))[:bps]
    q = sorted(int(x) for x in kd.tolist())
    return {"batches": batches,
            "worst_case": {"block_indices": [int(i) for i in order], "kd_rows": [int(kd[i]) for i in order],
                           "rule": worst_rule},
            "kd_rows_per_sequence": {"min": q[0], "median": q[len(q) // 2], "mean": round(sum(q) / len(q), 2),
                                     "p99": q[int(0.99 * (len(q) - 1))], "max": q[-1]}}


def pack_rows(root: Path = REPO) -> dict:
    """The source unit's pack on the dev box, re-hashed against the unit's lineage, and the registered batches and
    worst-case pair from it (`registered_batches`)."""
    from aadistill.data.ladder import ladder_blocks
    from aadistill.training.train import _unpack_blocks
    u = C.source_unit(root)
    cfg = u["config"]
    pack = Path(root) / PACK
    want = cfg["lineage"]["data"][0]["files_sha256"]
    got = {n: C.sha256_file(pack / n) for n in want}
    if got != want:
        raise C.MOSError(f"the dev box's pack is not the unit's: {got} vs {want}")
    train, _val, _stats = ladder_blocks(pack, cfg["rung"], n_val=cfg.get("val_blocks", 16))
    ids, mask, content, _pos = _unpack_blocks(train)
    r = C.round_doc(root)["diagnostic"]
    rb = registered_batches(ids, mask, content, cfg, int(r["batches"]["n"]), r["engineering"]["worst_case_rule"])
    return {"pack": {"dir": PACK, "files_sha256": got, "rung": cfg["rung"], "packed_sequences": int(ids.shape[0]),
                     "sequence_length": int(ids.shape[1])}, **rb}


def _v3_batches(root: Path = REPO) -> list | None:
    """V3-MSE's recorded batches (the same rule, pack and seed), for the identity check of the batches."""
    p = Path(root) / "logs/stages/stage-1/depth_recurrence/results/v3_mse_diagnostic.json"
    if not p.is_file():
        return None
    return [{"step": b["step"], "block_indices": b["block_indices"]} for b in C.read_json(p)["batches"]]


def analysis(root: Path = REPO) -> dict:
    a = faa_design(root)["analysis"]
    arm, src = C.arm(root), C.source(root)["arm"]
    return {"registered_before": "the coefficient is frozen, the diagnostic or the training runs, or any set of the new "
                                 "arm exists (2026-12-26)",
            "comparator": {src: f"FAA's sealed Q24 CE + KD unit {C.source(root)['unit']}: its final and both modes' "
                                "sets as FAA's analysis read them (results/mos_evidence.json :: comparator), never "
                                "retrained or regenerated"},
            "comparisons": [[arm, src]],
            "comparison_roles": {f"{arm} - {src}": "Q24 + module-output relative MSE against Q24 with CE + KD alone: "
                                                  "the same structure, initialization, data, recipe and budget"},
            "primary": f"thinking mode (H-T), static fluid formal core (570 items), after the full recovery: the one "
                       f"pair {arm} - {src}, each record paired with the other arm's record of the same item (seed "
                       "20260726)",
            "key_secondary": "non-thinking mode (H-N), the same pair",
            **{k: copy.deepcopy(a[k]) for k in ANALYSIS_VERBATIM},
            "multiplicity": "one pair per mode, so Holm with m = 1 (the plain two-sided test at 0.05). Family 1 "
                            "(primary): the thinking-mode pair. Family 2 (key secondary): the non-thinking pair, tested "
                            "only if family 1 rejects (two-sided, in either direction: SOB1's serial gatekeeping, "
                            "`single_operator_budget.analysis.decide`); otherwise the non-thinking pair is reported "
                            "descriptively (delta and interval, no test). FAA's three-pair families are not copied",
            "decision": "formal only when both arms' records cover all 570 items in the mode; then "
                        f"{arm.upper()}_BETTER / {src.upper()}_BETTER when the (m = 1) p <= 0.05, NOT_DISTINGUISHED "
                        "otherwise -- never equivalence",
            "scope": ["one training seed (20260726): the intervals resample items at FIXED checkpoints and say nothing "
                      "about training randomness",
                      "eval-set-1 is development-exposed: no result here is a never-seen blind one",
                      "the same parameters, structure and initialization: the auxiliary objective is the one "
                      "difference in the recipe (plans/expected and results/mos_plan_diff.json list every other leaf)",
                      "no claim against a whole-block hidden-state MSE: Q24 has no such arm here",
                      "no initialization damage or recovery amount: the untrained initialization is not evaluated "
                      "(FAA's open item stays open)",
                      "a lower auxiliary loss or validation loss is never read as a capability gain"],
            "descriptive": ["per arm and mode: the static core by reasoning axis, the interactive episodes, every "
                            "eval-set-1 unit's registered headline (correct and usable), reported apart, never pooled "
                            "into a new score",
                            "terminations apart from correctness: natural termination, repetition / degeneration stop, "
                            "context-limit hit (right-censored length), generated tokens (all turns, and natural "
                            "terminations as their own subset)",
                            "measured cost: optimizer-step seconds, GPU memory peaks, training and evaluation minutes",
                            "process diagnostics only: training curves, validation CE / KD and the per-point / per-block "
                            "auxiliary error (never a basis for changing anything mid-run)"],
            "teacher_reference": "the teacher's sets under the same protocol digests (FAA's teacher column), descriptive "
                                 "only, never a comparison arm",
            "main_judgement": "the formal reasoning evaluation after the full recovery",
            "module": "module_output_supervision/analysis.py (written before any result exists; reads the sealed sets)"}


def design_doc(root: Path = REPO) -> dict:
    src = faa_design(root)
    r = C.round_doc(root)
    s = C.source(root)
    arm = C.arm(root)
    plan_p = C.source_path("training_plan", root)
    st = C.read_json(C.source_path("structures", root))["arms"][s["arm"]]
    tr = {k: copy.deepcopy(src["training"][k]) for k in TRAINING_VERBATIM}
    tr.update(
        changed_fields=["unit", "arm", "config.run_name", "config.student_path", "config.out_dir",
                        "config.loss.module_output"],
        changed_fields_rule="the unit's name, its run name, the pod paths of its initialization and its output (run "
                            "identity: this study's pod root), and the added auxiliary objective; the initialization's "
                            "identity (lineage.initialization, the unit's initialization block) is the SOURCE unit's "
                            "own, unchanged",
        derived_from={"path": s["training_plan"], "sha256": C.sha256_file(plan_p),
                      "rule": "the unit is FAA's Q24 unit of seed 20260726 with only changed_fields replaced "
                              "(depth_merge/plan.py compares every other field)"},
        source_plan={"path": s["training_plan"], "sha256": C.sha256_file(plan_p), "unit": s["unit"]},
        run_name_prefix="stage1_module_output_supervision_",
        seeds=[C.seed(root)],
        unit_order={"arms": [arm], "seeds": [C.seed(root)]},
        plans="logs/stages/stage-1/module_output_supervision/plans/training_plan_mos_q24.json, derived only from a "
              "frozen coefficient (plans.py formal); before: plans/expected/ (status EXPECTED, the coefficient null)",
        memory={**{k: copy.deepcopy(src["training"]["memory"][k]) for k in ("first_steps", "on_oom")},
                "card": "one NVIDIA L40S (44.39 GiB as Q24's probes read it)",
                "estimate": "results/mos_memory.json (an ESTIMATE from Q24's measured probes); the real peaks are the "
                            "diagnostic's engineering steps (typical and worst-case KD rows)"},
        single_seed={"rule": "AGENTS.md 4.3: one seed per condition; a second seed only after this round's review; no "
                             "promotion threshold"},
        coefficient={"record": C.rel(C.COEFFICIENT), "status": "NOT FROZEN",
                     "rule": r["diagnostic"]["coefficient_rule"]["id"],
                     "binding": "the formal plan carries the frozen value in loss.module_output.weight and the record's "
                                "sha256; the config hash binds the value and every checkpoint binds the config hash"})
    arms = {arm: {"label": r["arm"]["label"], "label_zh": r["arm"]["label_zh"],
                  "structure": f"FAA's {s['arm']} unchanged: 36 independent decoder blocks, FFN 3,200, 24 query heads, "
                               "8 KV heads, hidden 2,560, head_dim 128, the teacher's embedding / tied head and norms",
                  "initialization": {"record": s["init_record"], "record_sha256": s["init_record_sha256"],
                                     "model_safetensors_sha256": s["init_model_safetensors_sha256"],
                                     "rule": "the SAME untrained bytes FAA's Q24 trained from; never the trained final "
                                             f"({s['final_model_safetensors_sha256'][:8]}...)"},
                  "module_output": {"config": C.module_output_spec(root),
                                    "status": r["arm"]["module_output"]["weight_status"],
                                    "objective_id": "module_output_relative_squared_error/v1"},
                  "num_parameters": st["num_parameters"], "seeds": [C.seed(root)],
                  "checkpoint_bytes": st["checkpoint_bytes"]}}
    ev = src["evaluation"]
    evaluation = {"set": ev["set"], "every_item": "every item of every unit, in both modes, for the recovered arm",
                  "protocol": copy.deepcopy(ev["protocol"]),
                  "models": {"post_recovery": f"{arm} x seed {C.seed(root)} after the full recovery, both modes"},
                  "comparator": f"FAA's sealed {s['unit']} sets (both modes), reused after their identity and protocol "
                                "are re-checked (results/mos_evidence.json), never regenerated",
                  "teacher_reference": "FAA's teacher column (SOB1 phase 1's sets under the same protocol digests), "
                                       "descriptive only",
                  "not_planned": "no evaluation of the untrained initialization: this study's question is the recovery "
                                 "objective from a fixed initialization. FAA's unmeasured initialization damage and "
                                 "recovery stay FAA's open item (FAA RESULT.md 4.4 / 6), not rewritten here"}
    diag = copy.deepcopy(r["diagnostic"])
    rows = pack_rows(root)
    diag["batches"].update(steps=[b["step"] for b in rows["batches"]], block_indices=rows["batches"],
                           same_as_v3_mse=_v3_batches(root) == [{"step": b["step"], "block_indices": b["block_indices"]}
                                                                for b in rows["batches"]])
    diag["engineering"]["worst_case"] = rows["worst_case"]
    lin = C.source_unit(root)["config"]["lineage"]
    diag["inputs"] = {"init_model_safetensors_sha256": s["init_model_safetensors_sha256"],
                      "pack_files_sha256": dict(lin["data"][0]["files_sha256"]),
                      "teacher_weights_sha256": dict(lin["teacher"]["weights_sha256"])}
    diag["inputs_rule"] = ("the driver's measured inputs (the fetched init, the fetched pack, the teacher's shards) must "
                           "be these, and every record carries them; the analysis refuses a record made on others")
    diag["pack_kd_rows_per_sequence"] = rows["kd_rows_per_sequence"]
    diag["passes"] = {"statistics": "no graph: per (block, point, KD row) ||t||^2, ||s||^2, ||s - t||^2 and <s, t> "
                                    "(float64), with zero / non-finite / inverse-overflow counts read BEFORE any refusal",
                      "gradients": "through aadistill.training.train.objective_gradient (the trainer's own accumulation, "
                                   "pre-clip, no optimizer step): g_b (0.25, 1, 0, 0); g_A (0, 0, 0, 1) attention only; "
                                   "g_F (0, 0, 0, 1) FFN only; g_aux (0, 0, 0, 1) both. Each point pass keeps the "
                                   "configured point weights, so g_aux = g_A + g_F by construction (checked)",
                      "gram": "per trainable tensor the float64 inner products among g_b, g_A, g_F, g_aux; grouped by "
                              "parameter category and block for description only",
                      "unchanged": "the parameters' sha256 before and after, no optimizer state, the init file's sha256"}
    diag["outputs"] = ("module_output_supervision/stats/step_<n>.json and rows/step_<n>.npz (written before the "
                       "gradient passes), records/step_<n>.json, engineering.json, report.json, restored.json on a "
                       "resume; every one carries the run's identity (design, implementation, inputs) and the run id "
                       "that measured it")
    doc = {"schema": SCHEMA, "study_id": r["study_id"], "experiment": r["experiment"], "stage": r["stage"],
           "status": r["status"], "question": r["decided"]["question"], "decided": r["decided"],
           "round": {"path": C.rel(C.ROUND), "sha256": C.sha256_file(Path(root) / C.rel(C.ROUND))},
           "derived_from": {"path": s["design"], "sha256": C.sha256_file(C.source_path("design", root)),
                            "rule": f"keys {list(VERBATIM)}, evaluation.protocol, training keys "
                                    f"{list(TRAINING_VERBATIM)} and analysis keys {list(ANALYSIS_VERBATIM)} kept verbatim; "
                                    "every other key below is this study's"},
           **{k: copy.deepcopy(src[k]) for k in VERBATIM},
           "evaluation": evaluation,
           "baseline": {"comparator": {k: s[k] for k in ("study", "arm", "unit", "seed", "training_plan",
                                                         "training_run", "finals_record",
                                                         "final_model_safetensors_sha256", "analysis")},
                        "rule": "the one comparator is FAA's sealed Q24 unit, reused; no other arm is trained"},
           "arms": arms, "training": tr, "diagnostic": diag,
           "engine_validation": None,
           "engine_validation_rule": "none: the arm is stock Qwen3 (Q24's 36 blocks, each run once), the architecture "
                                     "the evaluation engine ran for Q24; the term adds no module, parameter or buffer "
                                     "to the model, so the saved checkpoint and its HF / vLLM loading are Q24's",
           "analysis": analysis(root),
           "storage": {**{k: copy.deepcopy(src["storage"][k]) for k in
                          ("relay_rotation", "relay_margin_gib", "closeout_archive_bytes_bound", "rotation",
                           "object_allowance", "physical_objects")},
                       **r["storage"],
                       "phase_2_finals": {"placement": {arm: "relay"},
                                          "_placement": "the fp32 final stays on the relay where its session verified "
                                                        "it; the dev box receives the evidence"}},
           "budget": {"proposals": {k: f"logs/stages/stage-1/module_output_supervision/plans/proposal_{k}.json"
                                    for k in C.kinds(root).values()}, "grants": None},
           "authorizes": "nothing"}
    return doc


def render(doc: dict) -> str:
    return C.dumps(doc)


def design_problems(root: Path = REPO) -> list[str]:
    p = Path(root) / C.rel(C.DESIGN)
    if not p.is_file():
        return [f"{C.rel(C.DESIGN)} does not exist"]
    if p.read_text() != render(design_doc(root)):
        return [f"{C.rel(C.DESIGN)} is not the derivation"]
    return []


# ---- evidence ----------------------------------------------------------------------------------------------------

def _store_out(root: Path = REPO) -> Path:
    run = C.source(root)["training_run"]
    comp = C.read_json(Path(root) / f"logs/stages/stage-1/ffn_attention_allocation/runs/{run}/closeout/"
                                     "session_completion.json")
    return Path(comp["scr"]) / "store" / "out"


def evidence(root: Path = REPO, *, rescore: bool = True) -> dict:
    """Every record the study binds, checked ($0): pins, the plan unit against the run that trained it, the final,
    both sets (complete, bound to the final, the registered protocol) and -- ``rescore`` -- their static core
    re-scored against FAA's analysis."""
    from aadistill.infrastructure.manifest import sha256_json
    s = C.source(root)
    bad, out = [], {"schema": "aadistill.stage1.module_output_supervision.evidence/v1", "checked_utc": C.utc()}
    pins = {}
    for key, sha_key in (("design", "design_sha256"), ("training_plan", "training_plan_sha256"),
                         ("init_record", "init_record_sha256"), ("structures", "structures_sha256"),
                         ("analysis", "analysis_sha256")):
        got = C.sha256_file(C.source_path(key, root))
        pins[key] = {"path": s[key], "sha256": got, "pinned": s[sha_key], "equal": got == s[sha_key]}
        if got != s[sha_key]:
            bad.append(f"{s[key]} is not the pinned bytes")
    out["pins"] = pins
    u = C.source_unit(root)
    rec = C.read_json(C.source_path("init_record", root))
    init = {"record_status": rec.get("status"), "arm": rec.get("arm"),
            "model_safetensors_sha256": rec["checkpoint"]["files_sha256"]["model.safetensors"]
            if "files_sha256" in rec["checkpoint"] else rec["checkpoint"]["shards"][0]["sha256"],
            "plan_binds": u["config"]["lineage"]["initialization"]["model_safetensors_sha256"],
            "relay": {k: rec["relay"]["init"][k] for k in ("relay", "prefix", "files_sha256")},
            "relay_verified_at_build": bool(rec["relay"]["init"].get("verified"))}
    init["equal"] = (init["model_safetensors_sha256"] == init["plan_binds"] == s["init_model_safetensors_sha256"])
    if not init["equal"] or rec.get("status") != "COMPLETE":
        bad.append(f"the init record / plan do not bind {s['init_model_safetensors_sha256'][:12]}")
    out["initialization"] = init
    teacher = {"plan": u["config"]["teacher"], "round": C.round_doc(root)["teacher"],
               "equal": (u["config"]["teacher"]["model_id"], u["config"]["teacher"]["revision"])
               == (C.round_doc(root)["teacher"]["model"], C.round_doc(root)["teacher"]["revision"])}
    if not teacher["equal"]:
        bad.append("the plan's teacher is not the round's")
    out["teacher"] = {**teacher, "weights_sha256": u["config"]["lineage"]["teacher"]["weights_sha256"]}
    so = _store_out(root)
    ud = so / s["arm"] / s["unit"]
    rc = C.read_json(ud / "train" / "run_completion.json")
    cfg_sha = sha256_json(u["config"])
    run = {"run": s["training_run"], "config_sha256_recorded": rc["config_sha256"],
           "config_sha256_of_the_plan_unit": cfg_sha, "equal": rc["config_sha256"] == cfg_sha,
           "completed_all_steps": rc.get("completed_all_steps"), "final_step": rc.get("final_step"),
           "planned_total_steps": rc.get("planned_total_steps")}
    if not (run["equal"] and run["completed_all_steps"]):
        bad.append("the plan unit is not the config that trained, or the run did not complete")
    out["training_run"] = run
    fin = C.read_json(C.source_path("finals_record", root))["products"][f"{s['unit']}/final"]
    final = {"model_safetensors_sha256": fin["files_sha256"]["model.safetensors"], "verified": fin.get("verified"),
             "kept_on": fin.get("kept_on"), "prefix": fin.get("prefix"),
             "equal": fin["files_sha256"]["model.safetensors"] == s["final_model_safetensors_sha256"]}
    if not (final["equal"] and final["verified"]):
        bad.append("the finals record does not bind the pinned, verified final")
    out["final"] = final
    an = C.read_json(C.source_path("analysis", root))
    sets = {}
    for mode, sub in (("H-T", "evaluation_thinking"), ("H-N", "evaluation_non_thinking")):
        gd = ud / sub / "generations"
        comp = C.read_json(gd.parent / "completion.json")
        binding = comp.get("binding") or {}
        ws = (binding.get("weights_sha256") or {}).get("model.safetensors")
        sets[mode] = {"dir": str(gd), "complete": bool(comp.get("complete")),
                      "protocol_digest": comp.get("protocol_digest"),
                      "bound_to_the_final": ws == s["final_model_safetensors_sha256"],
                      "faa_analysis_static_correct": an["descriptive"][mode][s["arm"]]["static_core"]["correct"]}
    if rescore:
        import tempfile
        from stages.ffn_attention_allocation import analysis as FA
        from stages.teacher_parent_initialization import analysis as TA
        primary = TA.registered_items(faa_design(root))
        with tempfile.TemporaryDirectory(prefix="mos_evidence_") as t:
            for mode, v in sets.items():
                r = FA.read_set(Path(v["dir"]), primary, Path(t) / mode)
                v["rescored_static_correct"] = sum(r["static"].values())
                v["rescored_n"] = len(r["static"])
                v["rescore_equal"] = v["rescored_static_correct"] == v["faa_analysis_static_correct"]
    for mode, v in sets.items():
        if not (v["complete"] and v["bound_to_the_final"] and v.get("rescore_equal", True)):
            bad.append(f"the comparator's {mode} set is not reusable: {v}")
    if len({v["protocol_digest"] for v in sets.values()}) != 2:
        bad.append("the two modes' sets share a protocol digest (one per mode is expected)")
    out["comparator"] = {"unit": s["unit"], "sets": sets,
                         "rule": "complete, bound to the pinned final, the registered protocol per mode, and the "
                                 "static core re-scored equal to FAA's analysis: reused, never regenerated"}
    out["problems"] = bad
    out["ok"] = not bad
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("design", "evidence"))
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "design":
        if a.write:
            C.DESIGN.write_text(render(design_doc()))
            print(f"wrote {C.rel(C.DESIGN)}")
            return 0
        bad = design_problems()
        print("the design is the derivation" if not bad else f"REFUSED: {bad}")
        return 0 if not bad else 1
    doc = evidence()
    if a.write:
        C.write_json(C.RESULTS / EVIDENCE, doc)
    print(json.dumps({"ok": doc["ok"], "problems": doc["problems"]}, indent=1))
    return 0 if doc["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
