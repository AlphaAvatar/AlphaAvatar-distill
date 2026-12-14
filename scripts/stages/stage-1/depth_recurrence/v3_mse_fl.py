#!/usr/bin/env python3
"""V3-MSE-R-FL and V3-MSE-U-FL: V3-MSE-R's recovery from the two endpoint-preserving inits, trained in parallel
(maintainer brief 2026-12-14; prepared at $0, NOT granted, issued or run).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/v3_mse_fl.py {schedules|configs|design|diff|init-records|plans} [--write]

Two arms of variant DMR1-R (`depth_merge.common.ARMS`), one kind ``v3_mse_fl_train`` (`depth_recurrence.launch`):

* ``depth_loop_rfl_mse`` (V3-MSE-R-FL): base ``RFL``, the R-FL init (`depth_margin_selection`, arm
  ``depth_margin_real_fl``: R's real-margin search with the first and the last teacher block protected);
* ``depth_loop_ufl_mse`` (V3-MSE-U-FL): base ``UFL``, the U-FL-16 init (arm ``depth_uniform_fl``: the endpoints and
  the first block of each of 14 near-equal interior groups).

Everything else is V3-MSE-R's, read from its committed training design (`v3_mse_training_design.json`, never
regenerated here): ``0.25 CE + KD + 2.5 L_MSE`` (per-token normalized, all 36 logical layers, the KD rows), seed
20260726, 9,701 steps, the data, order, packing, batch, optimizer, schedule, precision and execution settings, the
non-finite refusals, the save points, eval-set-1. What may differ is listed and checked (`design_diff`):

* the init (each arm's selection init record, its weights verbatim teacher blocks) and so the executed mapping:
  ``layer_merge.spans_from_kept_blocks`` -> ``recurrent_depth.schedule_from_spans`` over the arm's kept layers (V2-D's
  and V3-MSE-R's rule: block j runs once per teacher layer of its span, consecutively);
* the gradient monitor also reads step 0 IN the run (both inits are new: V3-MSE-R's step 0 was its diagnostic's, on
  R's init, and is never reused), on V3-MSE-R's two fixed batches;
* the longest recurrent block is derived from each mapping (`longest`), never assumed to be block 14 or nine calls;
* the arms, the kind, the storage placement and the run identities.

The R-FL mapping exists only once the ``dms_select_fl`` session has searched: until then its schedule, recurrent
config, init record and plan are PENDING (named so, never guessed); U-FL-16's mapping is known now.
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

from stages.depth_recurrence import v3_mse as V3  # noqa: E402
from stages.depth_recurrence import v3_mse_training as VT  # noqa: E402

KIND = "v3_mse_fl_train"
SEED = VT.SEED
#: arm -> its base path, the selection arm whose init it executes, its label
ARMS = {"depth_loop_rfl_mse": {"base": "RFL", "selection_arm": "depth_margin_real_fl", "label": "V3-MSE-R-FL"},
        "depth_loop_ufl_mse": {"base": "UFL", "selection_arm": "depth_uniform_fl", "label": "V3-MSE-U-FL"}}
BASES = {v["base"]: a for a, v in ARMS.items()}
ORDER = ("depth_loop_rfl_mse", "depth_loop_ufl_mse")
DESIGN = REPO / "configs/stages/stage-1/depth_recurrence/v3_mse_fl_training_design.json"
V3_DESIGN = VT.DESIGN
V3_PLAN = REPO / "logs/stages/stage-1/depth_recurrence/plans/training_plan_depth_loop_real_mse.json"
FL_DESIGN = REPO / "configs/stages/stage-1/depth_margin_selection/fl_design.json"
SELECTION_INITS = REPO / "logs/stages/stage-1/depth_margin_selection/inits"
DIFF = REPO / "logs/stages/stage-1/depth_recurrence/results/v3_mse_fl_design_diff.json"
MONITOR_STEPS = (0,) + tuple(VT.MONITOR_STEPS)
PENDING = "PENDING: the dms_select_fl session (Phase A) has not searched R-FL yet"


class FLError(RuntimeError):
    pass


def rel(p: Path) -> str:
    return V3.rel(p)


def read_json(p: Path):
    return json.loads(Path(p).read_text())


def sha256_file(p: Path) -> str:
    return V3.sha256_file(p)


def dumps(doc) -> str:
    return VT.dumps(doc)


def recurrent_config_path(arm: str) -> Path:
    return REPO / f"configs/stages/stage-1/depth_recurrence/recurrent_config_{ARMS[arm]['base'].lower()}.json"


def selection_record_path(arm: str) -> Path:
    return SELECTION_INITS / ARMS[arm]["selection_arm"] / "init_record.json"


def init_record_path(arm: str) -> Path:
    from stages.depth_recurrence import schedule as SCH
    return SCH.init_record_path(ARMS[arm]["base"])


# ---- the mapping ------------------------------------------------------------------------------------------------

def teacher_depth(root: Path = REPO) -> tuple[int, int]:
    """(the teacher's blocks, the student's) from the selection design (never retyped)."""
    d = read_json(Path(root) / "configs/stages/stage-1/depth_margin_selection/design.json")
    return int(d["selection"]["n_layers"]), int(d["selection"]["keep"])


def selection_record(arm: str, root: Path = REPO) -> dict | None:
    """The arm's selection init record when it is COMPLETE and trainable (`inits.record_problems`) and carries a
    passed check bound to its artifact (`init_check.record_check_problems`, maintainer review 2026-12-15), else None
    (no record yet); a record that is neither is refused."""
    from stages.depth_margin_selection import init_check as IC
    from stages.depth_margin_selection import inits as I
    p = Path(root) / rel(selection_record_path(arm))
    if not p.is_file():
        return None
    rec = read_json(p)
    bad = I.record_problems(ARMS[arm]["selection_arm"], rec) + IC.record_check_problems(rec)
    if bad:
        raise FLError(f"{rel(selection_record_path(arm))} is not trainable: {bad}")
    return rec


def kept_layers(arm: str, root: Path = REPO) -> list[int] | None:
    """U-FL-16: the uniform selection (checked against the registered table); R-FL: its COMPLETE selection record's
    kept blocks, or None before the search."""
    from aadistill.initialization.planning.depth_selection import uniform_endpoint_kept
    n, k = teacher_depth(root)
    if ARMS[arm]["base"] == "UFL":
        kept = uniform_endpoint_kept(n, k)
        want = read_json(Path(root) / rel(FL_DESIGN))["arms"]["depth_uniform_fl"]["expected_kept"]
        if kept != want:
            raise FLError(f"the uniform selection {kept} is not the registered table {want}")
        rec = selection_record(arm, root)
        if rec is not None and list(rec["checkpoint"]["kept"]) != kept:
            raise FLError("U-FL-16's init record keeps other blocks than the uniform selection")
        return kept
    rec = selection_record(arm, root)
    return None if rec is None else [int(x) for x in rec["checkpoint"]["kept"]]


def longest(spans: list[list[int]]) -> dict:
    """The longest recurrent blocks of a mapping (ties all named), derived, never assumed."""
    from aadistill.initialization.adapters.recurrent_depth import block_calls, schedule_from_spans
    calls = block_calls(schedule_from_spans([tuple(s) for s in spans])["layer_to_block"])
    m = max(len(s) for s in spans)
    blocks = [j for j, s in enumerate(spans) if len(s) == m]
    return {"calls": m, "blocks": blocks, "teacher_layers": [spans[j][0] for j in blocks],
            "logical_layers": {str(j): list(calls[j]) for j in blocks}}


def schedule(arm: str, root: Path = REPO) -> dict | None:
    """The arm's executed mapping from its kept layers (None before R-FL's search)."""
    from aadistill.initialization.adapters.recurrent_depth import block_calls, schedule_from_spans
    from aadistill.initialization.planning.layer_merge import spans_from_kept_blocks
    kept = kept_layers(arm, root)
    if kept is None:
        return None
    n, _k = teacher_depth(root)
    spans = spans_from_kept_blocks(n, kept)
    got = schedule_from_spans(spans)
    calls = block_calls(got["layer_to_block"])
    return {"kept_layers": kept, "spans": [list(s) for s in spans], **got,
            "n_logical_layers": len(got["layer_to_block"]), "n_parameter_blocks": len(spans),
            "executions_per_block": [len(s) for s in spans],
            "calls": {str(j): len(calls[j]) for j in range(len(spans))},
            "table_1based": [{"teacher_layer": s[0] + 1, "calls": len(s), "supervised_teacher_layers": [s[0] + 1, s[-1] + 1]}
                             for s in spans],
            "endpoints": {"first_block_teacher_layer": spans[0][0], "first_block_calls": len(spans[0]),
                          "last_block_teacher_layer": spans[-1][0], "last_block_calls": len(spans[-1]),
                          "last_is_teacher_last": spans[-1][0] == n - 1},
            "longest": longest([list(s) for s in spans])}


def config_text(arm: str, root: Path = REPO) -> str | None:
    """The arm's recurrent config: R's 16-block config (the selection init's own, byte for byte; the FL tensor check
    requires it) through `recurrent_config_from`, two-space JSON + newline (V3-MSE-R's format)."""
    from aadistill.initialization.adapters.recurrent_depth import recurrent_config_from
    sch = schedule(arm, root)
    if sch is None:
        return None
    base = Path(root) / rel(V3.BASE_CONFIG)
    want = read_json(Path(root) / V3.baseline(root)["init_record"]["path"])["checkpoint"]["files_sha256"]["config.json"]
    if sha256_file(base) != want:
        raise FLError(f"{rel(V3.BASE_CONFIG)} is not R's 16-block init config")
    rec = selection_record(arm, root)
    if rec is not None and rec["checkpoint"]["files_sha256"]["config.json"] != want:
        raise FLError(f"{arm}'s init config is not R's 16-block config")
    cfg = recurrent_config_from(read_json(base), sch["layer_to_block"])
    return json.dumps(cfg, indent=2, sort_keys=True) + "\n"


def config_problems(arm: str, root: Path = REPO) -> list[str]:
    text = config_text(arm, root)
    p = Path(root) / rel(recurrent_config_path(arm))
    if text is None:
        return [] if not p.is_file() else [f"{rel(recurrent_config_path(arm))} exists before its mapping"]
    if not p.is_file() or p.read_text() != text:
        return [f"{rel(recurrent_config_path(arm))} is not the derivation"]
    return []


def write_configs(root: Path = REPO) -> list[str]:
    out = []
    for arm in ORDER:
        text = config_text(arm, root)
        if text is not None:
            (Path(root) / rel(recurrent_config_path(arm))).write_text(text)
            out.append(rel(recurrent_config_path(arm)))
    return out


# ---- the recurrent init record (V3-MSE-R's shape, over the selection init) --------------------------------------

def init_record(arm: str, root: Path = REPO) -> dict:
    """``inits/<RFL|UFL>/init_record.json`` in `depth_recurrence.schedule`'s schema (V3-MSE-R's REAL record's shape):
    the selection init's weights and verified relay copy, the arm's recurrent config, its schedule; its identity the
    execution digest. Refused before the selection init is COMPLETE."""
    from stages.depth_recurrence import schedule as SCH
    rec = selection_record(arm, root)
    if rec is None:
        raise FLError(f"{arm}: {PENDING if ARMS[arm]['base'] == 'RFL' else 'the U-FL-16 init is not built yet'}")
    ck = rec["checkpoint"]
    w = ck["files_sha256"]["model.safetensors"]
    cfg = Path(root) / rel(recurrent_config_path(arm))
    if config_problems(arm, root):
        raise FLError("; ".join(config_problems(arm, root)))
    csha = sha256_file(cfg)
    sch = schedule(arm, root)
    digest = SCH.execution_digest(w, csha)
    base = ARMS[arm]["base"]
    sel_p = selection_record_path(arm)
    return {"schema": SCH.SCHEMA, "status": "COMPLETE", "arms": [arm], "path": base,
            "root_teacher": rec["root_teacher"],
            "commit": {"selected_rows": [{"state_id": f"recurrent_{base.lower()}/{digest[:32]}",
                                          "path": f"the {base} base executed on its 36-logical-layer schedule",
                                          "artifact_digest": digest, "single_shard_sha256": w}]},
            "checkpoint": {"artifact_digest": digest, "artifact_digest_rule": "execution_digest: sha256 over the "
                           "weights' and the config file's sha256 (identify_checkpoint's digest is the base's)",
                           "shards": [{"filename": "model.safetensors", "sha256": w,
                                       "size_bytes": int(rec["relay"]["init"]["bytes"]["init/model.safetensors"])}],
                           "files_sha256": {"model.safetensors": w, "config.json": csha},
                           "num_parameters": int(ck["num_parameters"]), "base_artifact_digest": ck["artifact_digest"]},
            "execution": {**{k: sch[k] for k in ("layer_to_block", "root_layer_of_layer", "n_logical_layers",
                                                 "n_parameter_blocks", "spans")},
                          "executions_per_block": sch["executions_per_block"],
                          "config": {"path": rel(recurrent_config_path(arm)), "sha256": csha}},
            "base": {"init_record": {"path": rel(sel_p), "sha256": sha256_file(Path(root) / rel(sel_p))},
                     "arm": rec.get("arm"), "artifact_digest": ck["artifact_digest"]},
            "fixed_by": f"{rel(DESIGN)} :: arms.{arm}.base = {base}",
            "relay": {"init": rec["relay"]["init"]},
            "staging": "the pod fetches the selection init's relay copy (its weights and config, re-hashed) and writes "
                       "the recurrent config over the config (depth_merge.train_driver.stage_init)"}


def init_record_problems(rec: dict, arm: str, root: Path = REPO) -> list[str]:
    try:
        want = init_record(arm, root)
    except (FLError, V3.V3Error, OSError, KeyError) as exc:
        return [f"the {ARMS[arm]['base']} init record does not derive: {exc}"]
    bad = [k for k in sorted(set(want) | set(rec)) if rec.get(k) != want.get(k)]
    return [f"the record differs from the derivation in {bad}"] if bad else []


def write_init_records(root: Path = REPO) -> list[str]:
    out = []
    for arm in ORDER:
        try:
            rec = init_record(arm, root)
        except FLError:
            continue
        p = Path(root) / rel(init_record_path(arm))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=1) + "\n")
        out.append(rel(p))
    return out


# ---- the training design (V3-MSE-R's, the arms and their mappings replaced) -------------------------------------

def schedule_entry(arm: str, root: Path = REPO) -> dict:
    sch = schedule(arm, root)
    base = ARMS[arm]["base"]
    sel = ARMS[arm]["selection_arm"]
    head = {"of": f"the {base} base ({ARMS[arm]['label']}): the {sel} init's 16 kept blocks",
            "rule": "recurrent_depth.schedule_from_spans(layer_merge.spans_from_kept_blocks(36, the kept layers)): "
                    "V2-D's and V3-MSE-R's rule; block j runs |S_j| times in a row; logical layer p stands where "
                    "teacher layer p stood",
            "base_config": {"path": rel(V3.BASE_CONFIG), "sha256": sha256_file(Path(root) / rel(V3.BASE_CONFIG))}}
    if sch is None:
        return {**head, "status": PENDING, "config": {"path": rel(recurrent_config_path(arm)), "sha256": None}}
    return {**head, "status": "DERIVED", **{k: sch[k] for k in ("kept_layers", "spans", "layer_to_block",
                                                                 "root_layer_of_layer", "n_parameter_blocks",
                                                                 "n_logical_layers", "executions_per_block",
                                                                 "table_1based", "endpoints", "longest")},
            "config": {"path": rel(recurrent_config_path(arm)),
                       "sha256": (sha256_file(Path(root) / rel(recurrent_config_path(arm)))
                                  if (Path(root) / rel(recurrent_config_path(arm))).is_file() else None)}}


def arm_entry(arm: str, src_arm: dict, root: Path = REPO) -> dict:
    a = copy.deepcopy(src_arm)
    sch = schedule(arm, root)
    base, sel = ARMS[arm]["base"], ARMS[arm]["selection_arm"]
    rec = selection_record(arm, root)
    a.update({
        "label": f"{ARMS[arm]['label']}: the {sel} init's 16 blocks executed on 36 logical layers (V3-MSE-R's rule) with "
                 "V3-MSE-R's per-token normalized hidden-state term at weight 2.5 on every logical layer",
        "base": base,
        "init": {"init_record": rel(init_record_path(arm)),
                 "selection_init_record": rel(selection_record_path(arm)),
                 "selection_design": {"path": rel(FL_DESIGN), "sha256": sha256_file(Path(root) / rel(FL_DESIGN))},
                 "model_safetensors_sha256": (rec["checkpoint"]["files_sha256"]["model.safetensors"] if rec else None),
                 "artifact_digest": (rec["checkpoint"]["artifact_digest"] if rec else None),
                 "status": "COMPLETE" if rec else "PENDING: built by the dms_select_fl session (Phase A)",
                 "rule": "the selection's untrained init, teacher blocks verbatim: never merged, averaged or rebuilt"}})
    if sch is not None:
        a["geometry"] = {"num_hidden_layers": int(sch["n_logical_layers"]),
                         "num_parameter_blocks": int(sch["n_parameter_blocks"])}
    hs = a["hidden_state"]
    hs.pop("chosen_from", None)
    hs["frozen_from"] = {"path": rel(V3_DESIGN), "sha256": sha256_file(Path(root) / rel(V3_DESIGN)),
                         "rule": "V3-MSE-R's term unchanged: the same error, weight, rows and pairs (logical layer p "
                                 "against teacher layer p: root_layer_of_layer is the identity for every kept-layer "
                                 "mapping)"}
    return a


#: V3-MSE-R's training session: the same architecture, recipe, trainer and serializer as the FL arms, so its sealed
#: save points and final are the measured sizes the formula sizes are checked against
V3_RUN = "logs/stages/stage-1/depth_recurrence/runs/v3_mse_train_20261212_122313"
#: the allowance over the formula sizes is this many times the largest overhead measured, rounded up to a whole MiB
#: (maintainer review 2026-12-15, P1): the overhead is the safetensors headers (tensor names, shapes, offsets), the
#: pickled trainer state's framing (optimizer groups, scheduler, RNG states), the configs and the resume identity --
#: all of it grows with names and metadata, none with the parameters; 4x covers doubled names and metadata twice over
ALLOWANCE_FACTOR = 4
MIB = 2 ** 20


def object_allowance(root: Path = REPO) -> dict:
    """The bytes each relay object may carry beyond its formula size (``checkpoint_bytes``): measured from V3-MSE-R's
    sealed records -- every save point's files and the final's, as uploaded and verified -- minus the formula sizes;
    the allowance is ``ALLOWANCE_FACTOR`` x the largest overhead, rounded up to a whole MiB. The quote, the launch's
    relay check, the pod's ledger and a one-arm resume all price each object at formula + allowance
    (`depth_merge.session.training_relay_need`)."""
    cb = read_json(Path(root) / rel(V3_DESIGN))["arms"][VT.ARM]["checkpoint_bytes"]
    ev = Path(root) / V3_RUN / f"evidence/{VT.ARM}-s{SEED}"
    sps = [r for r in read_json(ev / "savepoints.json") if r.get("verified")]
    fin = read_json(ev / "final.json")
    sp_bytes = sorted({sum(int(v) for v in r["bytes"].values()) for r in sps})
    fin_bytes = sum(int(v) for v in fin["bytes"].values())
    over = {"save_point": max(sp_bytes) - int(cb["save_point"]), "final": fin_bytes - int(cb["final_fp32"])}
    if min(over.values()) < 0:
        raise FLError(f"a measured object is SMALLER than its formula size: {over}")
    a = -(-ALLOWANCE_FACTOR * max(over.values()) // MIB) * MIB
    return {"bytes": a, "rule": f"{ALLOWANCE_FACTOR} x the largest measured overhead over the formula size, rounded up "
                                "to a whole MiB; every relay object (save point, final) is priced and admitted at its "
                                "formula size + this",
            "formula_bytes": {"save_point": int(cb["save_point"]), "final": int(cb["final_fp32"])},
            "measured": {"source": f"{V3_RUN}/evidence/{VT.ARM}-s{SEED}/{{savepoints,final}}.json",
                         "save_points": len(sps), "save_point_bytes": sp_bytes, "final_bytes": fin_bytes,
                         "save_point_files": sps[0]["bytes"], "final_files": fin["bytes"]},
            "overhead_bytes": over, "factor": ALLOWANCE_FACTOR}


def design_doc(root: Path = REPO) -> dict:
    """V3-MSE-R's committed training design with ONLY: schema, status, arms, the training keys naming the arms
    (unit_order, plans, seed_decision), schedules, the monitor's steps and its step-0 source, storage placement,
    comparator, analysis, execution (the parallel session), not_authorized, authorizes and derived_from."""
    src = read_json(Path(root) / rel(V3_DESIGN))
    out = copy.deepcopy(src)
    out["schema"] = "aadistill.stage1.depth_recurrence.v3_mse_fl_training_design/v1"
    out["status"] = ("PREPARED 2026-12-14 at $0 (maintainer brief 2026-12-14): nothing granted, issued or run; the "
                     f"kind {KIND} awaits its own grant after the dms_select_fl session has built both inits")
    out["derived_from_v3_mse_r"] = {"path": rel(V3_DESIGN), "sha256": sha256_file(Path(root) / rel(V3_DESIGN)),
                                    "rule": "every key not replaced here is V3-MSE-R's (design_diff lists each "
                                            "replaced key and why)"}
    src_arm = src["arms"][VT.ARM]
    out["arms"] = {arm: arm_entry(arm, src_arm, root) for arm in ORDER}
    tr = out["training"]
    tr["unit_order"] = {"arms": list(ORDER), "seeds": [SEED]}
    tr["plans"] = {arm: f"logs/stages/stage-1/depth_recurrence/plans/training_plan_{arm}.json (depth_merge/plan.py "
                        f"--arm {arm} --init-record {rel(init_record_path(arm))})" for arm in ORDER}
    tr["seed_decision"] = {**tr["seed_decision"], "arm": list(ORDER), "kind": KIND,
                           "decision": "maintainer brief 2026-12-14: one seed (20260726) per arm, both arms trained "
                                       "in parallel; no second seed"}
    out["schedules"] = {"rule": src["schedules"]["rule"], **{ARMS[a]["base"]: schedule_entry(a, root) for a in ORDER}}
    gm = out["diagnostics"]["gradient_monitor"]
    gm["config"] = {**gm["config"], "steps": list(MONITOR_STEPS)}
    gm["step0"] = ("measured IN each run at step 0 (the untrained init, before the first update), on the same two "
                   "fixed batches: both inits are new, so V3-MSE-R's step 0 (its diagnostic's, on R's init) is never "
                   "reused")
    gm["what"] = gm["what"].replace("each of the 16 parameter blocks", "each parameter block")
    out["diagnostics"]["longest_block"] = {
        "rule": "derived from each arm's mapping (schedules.<base>.longest: every block with the most calls, ties all "
                "named), never assumed to be block 14 or nine calls",
        "endpoints": "the first and the last logical layer and their blocks reported apart at every validation and "
                     "monitor node (state probe, per-layer validation MSE, per-block gradient)",
        "ranking": "every validation node: the 36 logical layers' validation MSE ranked, the top 10 named"}
    st = out["storage"]
    st["phase_2_finals"] = {"placement": {a: "relay" for a in ORDER},
                            "_placement": "each final kept on the relay like V3-MSE-R's; R's init, both R finals and "
                                          "V3-MSE-R's final are KEPT (protected, never deleted): their bytes and "
                                          "identity never change, their place may, by a verified relocation record "
                                          "(maintainer brief 2026-12-15)"}
    st["object_allowance"] = object_allowance(root)
    st["parallel"] = ("both arms' save-point rotations share the relay: every relay mutation of a rotation (upload, "
                      "verify, handoff, removal) and each final's put holds one pod-wide lock, so at most one transient "
                      "save point exists at a time (session.pair_relay_need)")
    out["comparator"] = {"v3_mse_r": {"unit": f"{VT.ARM}-s{SEED}", "result": "logs/stages/stage-1/depth_recurrence/"
                                      "results/v3_mse_r_result.json", "reuse": "sealed, never retrained or regenerated"},
                         "r": {**{k: v for k, v in src["comparator"].items() if k not in ("reuse", "scope")},
                               "reuse": "R's seed-20260726 training and evaluation, never retrained or re-evaluated"}}
    out["analysis"] = {
        "comparisons": [
            {"pair": [f"depth_loop_rfl_mse-s{SEED}", f"{VT.ARM}-s{SEED}"],
             "reads": "the endpoint protection with the re-selection, together (R-FL vs R's mapping)"},
            {"pair": [f"depth_loop_ufl_mse-s{SEED}", f"depth_loop_rfl_mse-s{SEED}"],
             "reads": "uniform selection vs real-margin selection, both endpoint-preserving"},
            {"pair": [f"depth_loop_ufl_mse-s{SEED}", f"{VT.ARM}-s{SEED}"],
             "reads": "the uniform structure against the existing V3"}],
        "statistic": src["analysis"]["statistic"],
        "beside": "per task family, terminations (natural, degeneration, context limit), per-item transitions, decode "
                  "speed, throughput and KV cache, every capability and behaviour unit; the hidden-state diagnostics "
                  "(per-layer validation MSE with its ranking, state probe, per-execution error, the endpoints, the "
                  "longest block); R as the Stage 1 depth baseline",
        "multiplicity": "no correction; every interval is descriptive",
        "no_rule": "single seed, exploratory: no test, winner, promotion threshold, second seed or baseline replacement"}
    out["execution"] = {
        "mode": "parallel: both arms in ONE session on ONE pod with two NVIDIA L40S, one training process per arm pinned "
                "to its own GPU (CUDA_VISIBLE_DEVICES), separate state, optimizer, save points, logs, finals and "
                "evaluations; no cross-model DDP, no shared GPU",
        "release": "neither arm takes its first optimizer step before both are READY (init, plan, data, teacher, GPU, "
                   "engine check, budget and storage checked); one pod-wide barrier releases both, recording each "
                   "side's ready, release and first-step times; a side that fails before READY, or a barrier timeout, "
                   "stops both before any training (pair_driver)",
        "after_release": "each arm proceeds on its own; a failing arm keeps its last verified save point and its "
                         "closeout record, and never stops the other; a later attempt resumes only the arms not done"}
    out["not_authorized"] = ["the dms_select_fl session and the formal training until their own grants",
                             "eval-set-1 before the training", "a second seed", "V3-MSE-Mix", "a cosine, delta or other "
                             "auxiliary loss", "a recurrence-aware margin search", "19-layer inits",
                             "R-FL or U-FL non-recurrent recovery", "retraining or re-evaluating R or V3-MSE-R",
                             "any V2 work", "a cap raise or top-up", "deleting or moving a protected weight"]
    out["authorizes"] = f"nothing: a {KIND} grant would fund the one parallel session"
    return out


def write_design(root: Path = REPO) -> dict:
    d = design_doc(root)
    (Path(root) / rel(DESIGN)).write_text(dumps(d))
    return d


def design_problems(root: Path = REPO) -> list[str]:
    p = Path(root) / rel(DESIGN)
    if not p.is_file():
        return [f"{rel(DESIGN)} is not written"]
    return [] if p.read_text() == dumps(design_doc(root)) else [f"{rel(DESIGN)} is not the generated design"]


#: every key of V3-MSE-R's design the FL design may change, with why (design_diff refuses any other)
ALLOWED = {
    "schema": "the FL design's own schema",
    "status": "the FL design's own status",
    "derived_from_v3_mse_r": "names the design it is derived from",
    "arms": "the two new arms replace V3-MSE-R's (their inits and geometry; everything else of the arm is V3-MSE-R's)",
    "training.unit_order": "the two arms",
    "training.plans": "the two arms' plan paths",
    "training.seed_decision": "the arms and the kind of this round (seed 20260726 unchanged)",
    "schedules": "each arm's mapping from its own kept layers",
    "diagnostics.gradient_monitor.config.steps": "step 0 measured in the run (new inits)",
    "diagnostics.gradient_monitor.step0": "step 0 is measured, never V3-MSE-R's reused",
    "diagnostics.gradient_monitor.what": "'each of the 16 parameter blocks' -> 'each parameter block' (wording)",
    "diagnostics.longest_block": "the longest recurrent block derived per mapping, the endpoints and the ranking",
    "storage.phase_2_finals": "both finals on the relay",
    "storage.parallel": "the shared relay lock of the parallel session",
    "storage.object_allowance": "each relay object priced and admitted at its formula size + the allowance measured "
                                "from V3-MSE-R's sealed objects (maintainer review 2026-12-15, P1)",
    "comparator": "V3-MSE-R (the direct control) and R (the baseline), both reused",
    "analysis": "the three comparisons of the brief",
    "execution": "the parallel session",
    "not_authorized": "this round's exclusions",
    "authorizes": "the kind of this round",
}


def _flat(o, prefix: str = "") -> dict:
    """Every leaf by its dotted path (list items by index); an empty dict or list is a leaf."""
    if isinstance(o, dict) and o:
        items = o.items()
    elif isinstance(o, list) and o:
        items = enumerate(o)
    else:
        return {prefix: o}
    out = {}
    for k, v in items:
        out.update(_flat(v, f"{prefix}.{k}" if prefix else str(k)))
    return out


def design_diff(root: Path = REPO) -> dict:
    """Field by field: the FL design against V3-MSE-R's (every changed leaf, each under an ALLOWED key with its
    reason), and each new arm's entry against V3-MSE-R's arm (every changed leaf named)."""
    src = read_json(Path(root) / rel(V3_DESIGN))
    new = design_doc(root)
    a, b = _flat(src), _flat(new)
    changed = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))

    def key_of(path: str) -> str | None:
        return next((k for k in sorted(ALLOWED, key=len, reverse=True) if path == k or path.startswith(k + ".")), None)
    rows = [{"field": f, "v3_mse_r": a.get(f, "<absent>"), "fl": b.get(f, "<absent>"), "allowed_by": key_of(f),
             "why": ALLOWED.get(key_of(f) or "", None)} for f in changed if not f.startswith("arms.")]
    outside = [r["field"] for r in rows if r["allowed_by"] is None]
    arm_rows = {}
    sa = _flat(src["arms"][VT.ARM])
    for arm in ORDER:
        na = _flat(new["arms"][arm])
        arm_rows[arm] = [{"field": f, "v3_mse_r": sa.get(f, "<absent>"), "fl": na.get(f, "<absent>")}
                         for f in sorted(set(sa) | set(na)) if sa.get(f, "<absent>") != na.get(f, "<absent>")]
    arm_allowed = ("label", "base", "init", "geometry", "hidden_state.chosen_from", "hidden_state.frozen_from")
    arm_outside = {arm: [r["field"] for r in rs if not any(r["field"] == k or r["field"].startswith(k + ".")
                                                          for k in arm_allowed)] for arm, rs in arm_rows.items()}
    return {"schema": "aadistill.stage1.depth_recurrence.v3_mse_fl_design_diff/v1",
            "v3_mse_r_design": {"path": rel(V3_DESIGN), "sha256": sha256_file(Path(root) / rel(V3_DESIGN))},
            "design": rel(DESIGN), "changed": rows, "outside_allowed": outside,
            "arms": arm_rows, "arm_fields_allowed": list(arm_allowed), "arm_outside_allowed": arm_outside,
            "allowed": ALLOWED,
            "rule": "the science may change only by the selection method, the init weights, the mapping derived from "
                    "the kept layers and the run identities and storage; every other changed leaf is refused"}


# ---- the plans (derived after Phase A; projected now) -----------------------------------------------------------

#: the plan leaves that may differ from V3-MSE-R's committed plan, per unit config and per plan
PLAN_DIFF = REPO / "logs/stages/stage-1/depth_recurrence/results/v3_mse_fl_plan_diff.json"
PLAN_ALLOWED = ("arm", "unit_order", "design_sha256", "init_record", "derivation_checks", "engine_validation.record",
                "engine_validation.engine_context", "execution.source", "units.0.unit", "units.0.arm",
                "units.0.initialization", "units.0.config.run_name", "units.0.config.student_path",
                "units.0.config.out_dir", "units.0.config.lineage.initialization",
                "units.0.config.gradient_monitor.steps",
                #: found by the first real derivation (2026-12-14, after Phase A): descriptive records only -- the seed
                #: value, the trainer environment and every recipe leaf stay V3-MSE-R's (not allowed, so compared)
                "execution.deviation", "execution.evidence.v3_mse_r_run", "seed_decision.decision",
                "seed_decision.arm", "seed_decision.kind")


#: why each allowed key may differ from V3-MSE-R's plan (maintainer review 2026-12-15, section 7.4)
PLAN_REASONS = {
    "arm": "the arm's own name",
    "unit_order": "the arm's unit name",
    "design_sha256": "the FL training design (V3-MSE-R's with the arms and their mappings replaced)",
    "init_record": "the arm's own recurrent init record (its selection init, its mapping)",
    "derivation_checks": "the derivation's checks name the arm's own records",
    "engine_validation.record": "the engine check is run for this arm's own init and mapping",
    "engine_validation.engine_context": "the engine check's context names this arm's init",
    "execution.source": "the arm's own execution config (the same trainer environment as V3-MSE-R's)",
    "units.0.unit": "the arm's unit name",
    "units.0.arm": "the arm's own name",
    "units.0.initialization": "the arm's selection init (weights) and its execution mapping",
    "units.0.config.run_name": "the arm's run name",
    "units.0.config.student_path": "where the arm's init is staged on the pod",
    "units.0.config.out_dir": "where the arm's training writes on the pod",
    "units.0.config.lineage.initialization": "the arm's init lineage",
    "units.0.config.gradient_monitor.steps": "step 0 measured on each arm's own init (the brief), then V3-MSE-R's nodes",
    "execution.deviation": "prose: V3-MSE-R's execution settings reused unchanged (the trainer environment's leaves are "
                           "compared and equal)",
    "execution.evidence.v3_mse_r_run": "names the V3-MSE-R run those settings were measured in",
    "seed_decision.decision": "this round's seed decision (maintainer brief 2026-12-14: one seed per arm, in parallel); "
                              "the seed value itself is compared and equal",
    "seed_decision.arm": "the two arms this decision covers",
    "seed_decision.kind": "the pair kind that trains them"}


def plan_diff(arm: str, plan: dict, root: Path = REPO) -> dict:
    """The arm's derived plan against V3-MSE-R's committed plan, leaf by leaf; every changed leaf must be under
    PLAN_ALLOWED, and each is listed with both values and its allowed key's reason."""
    src = read_json(Path(root) / rel(V3_PLAN))
    a, b = _flat(src), _flat(plan)
    changed = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))
    outside = [f for f in changed if not any(f == k or f.startswith(k + ".") for k in PLAN_ALLOWED)]

    def key(f):
        return next((k for k in PLAN_ALLOWED if f == k or f.startswith(k + ".")), None)
    rows = [{"leaf": f, "v3_mse_r": a.get(f, "<absent>"), "this_arm": b.get(f, "<absent>"), "allowed_by": key(f),
             "reason": PLAN_REASONS.get(key(f)) if key(f) else "NOT ALLOWED"} for f in changed]
    return {"arm": arm, "leaves_compared": len(set(a) | set(b)), "changed": changed, "outside_allowed": outside,
            "rows": rows}


def plan(arm: str, root: Path = REPO) -> dict:
    """The arm's training plan (`depth_merge.plan.derive`) from its recurrent init record; refused while PENDING."""
    from stages.depth_merge import plan as PL
    p = Path(root) / rel(init_record_path(arm))
    if not p.is_file():
        raise FLError(f"{arm}: no {rel(init_record_path(arm))} ({PENDING})")
    return PL.derive(arm, p, root)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("schedules", "configs", "design", "diff", "init-records", "plans"))
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "schedules":
        print(json.dumps({arm: (schedule(arm) or PENDING) for arm in ORDER}, indent=1, default=str))
    elif a.cmd == "configs":
        print(write_configs() if a.write else {arm: config_problems(arm) for arm in ORDER})
    elif a.cmd == "design":
        d = write_design() if a.write else design_doc()
        print(json.dumps({"arms": list(d["arms"]), "problems": design_problems()}, indent=1))
    elif a.cmd == "diff":
        doc = design_diff()
        if a.write:
            DIFF.parent.mkdir(parents=True, exist_ok=True)
            DIFF.write_text(dumps(doc))
        print(json.dumps({"changed": len(doc["changed"]), "outside_allowed": doc["outside_allowed"],
                          "arm_outside_allowed": doc["arm_outside_allowed"]}, indent=1))
    elif a.cmd == "init-records":
        print(write_init_records() if a.write else {arm: init_record_path(arm).is_file() for arm in ORDER})
    elif a.cmd == "plans":
        from stages.depth_merge import plan as PL
        for arm in ORDER:
            try:
                doc = plan(arm)
            except FLError as exc:
                print(f"{arm}: {exc}")
                continue
            d = plan_diff(arm, doc)
            if d["outside_allowed"]:
                raise FLError(f"{arm}: the plan differs from V3-MSE-R's outside the declared fields: {d['outside_allowed']}")
            if a.write:
                PL.out_path(arm).write_text(PL.render(doc))
                out = PLAN_DIFF.parent / f"v3_mse_fl_plan_diff_{arm}.json"
                out.write_text(dumps({"schema": "aadistill.stage1.depth_recurrence.plan_diff/v1",
                                      "against": {"path": rel(V3_PLAN), "sha256": sha256_file(Path(REPO) / rel(V3_PLAN))},
                                      "plan": {"path": rel(PL.out_path(arm)), "sha256": sha256_file(PL.out_path(arm))},
                                      **d}))
            print(arm, "plan differs in", d["changed"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
