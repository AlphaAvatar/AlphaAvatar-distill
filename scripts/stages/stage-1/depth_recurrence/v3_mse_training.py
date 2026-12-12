#!/usr/bin/env python3
"""V3-MSE-R's formal single-seed recovery, prepared at $0 (maintainer 2026-12-11; NOT granted, issued or run).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/v3_mse_training.py \\
        {design|init-record|step0|preflight|proposal} [--write]

The maintainer froze the first V3-MSE-R after the diagnostic's review (6aef60c2): R's untrained init (`a16c81ad…`,
artifact `f7bff85a…`, through `depth_margin_selection.baseline`) executed on 36 logical layers over its 16 blocks by
V2-D's rule (`v3_mse.schedule`, block 14 = teacher layer 25 nine times), trained by R's seed-20260726 recipe with ONE
change to the objective: ``0.25 CE + KD + 2.5 L_MSE``, ``L_MSE`` the per-token teacher-energy-normalized squared error
(`hidden_state.relative_squared_error_v1`) of every logical layer at the KD rows, reduced over the whole effective
batch. Seed 20260726, 9,701 steps, eval-set-1 in both modes; R's seed-20260726 unit is the same-seed control, reused.

The chain is DMR1's (`depth_merge.plan` / `train_driver` / `session`, SOB1's unit state machine, TPI1's durability),
the arm ``depth_loop_real_mse`` of variant DMR1-R (`depth_merge.common.ARMS`), the kind ``v3_mse_train``
(`depth_recurrence.launch`). This module writes what that chain reads and checks what it must not change:

* ``design`` -- ``v3_mse_training_design.json``: R's training design (the one R's committed plan binds) with only the
  arm, the seed's decision, the recurrent keys DMR1-R's design gives a loop arm (the schedule ``REAL``, the engine
  validation, the eval-only state probe), the frozen hidden-state term, the read-only gradient monitor, the
  execution settings' memory basis, the storage of a DMR1-R arm and the comparator replaced (`design_doc`).
* ``init-record`` -- ``inits/REAL/init_record.json``: R's weights (byte for byte, its verified relay copy) with the
  recurrent config of R's blocks (`v3_mse.config_text`), its identity the execution digest of both.
* ``step0`` -- the monitor's step-0 values of its two fixed batches, read from the diagnostic's sealed records (no
  GPU is run again): ``results/v3_mse_monitor_step0.json``.
* ``preflight`` -- the plan derives; it differs from R's seed-20260726 unit ONLY in the declared fields (field by
  field); the 36-layer mapping, the supervised rows and the term are the frozen ones; the closed diagnostic grant
  funds nothing here; R's control verified (``results/v3_mse_training_preflight.json``).
* ``proposal`` -- the formal budget request (``plans/proposal_v3_mse_train.json``), priced from MEASURED records only,
  checked through the launcher's own arithmetic. A proposal authorizes nothing.

Nothing in ``src/aadistill`` names this experiment, a depth, a mapping, a step or a dollar amount (P3).
"""
from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_recurrence import v3_mse as V3  # noqa: E402

ARM = "depth_loop_real_mse"
KIND = "v3_mse_train"
SEED = 20260726
BASE = "REAL"
LAMBDA = 2.5
ERROR = "relative_squared_error_v1"
LOGS = REPO / "logs/stages/stage-1/depth_recurrence"
DESIGN = REPO / "configs/stages/stage-1/depth_recurrence/v3_mse_training_design.json"
R_DESIGN = REPO / "configs/stages/stage-1/depth_margin_selection/training_design.json"
DMR1R_DESIGN = REPO / "configs/stages/stage-1/depth_recurrence/design.json"
EXECUTION = REPO / "configs/stages/stage-1/depth_recurrence/execution_v3_mse.json"
INIT_RECORD = LOGS / "inits" / BASE / "init_record.json"
STEP0 = LOGS / "results/v3_mse_monitor_step0.json"
PREFLIGHT = LOGS / "results/v3_mse_training_preflight.json"
PROPOSAL = LOGS / "plans" / f"proposal_{KIND}.json"
DIAG_RUN = "v3_mse_diag_20261211_101527"
DIAG_STEPS = LOGS / "runs" / DIAG_RUN / "evidence/v3_mse_diag/steps"
DIAG_RESULT = V3.RESULT
#: the read-only monitor (maintainer 2026-12-11): after these optimizer steps' updates; step 0 is the diagnostic's
#: own reading, reused (``step0``). 1,212 x {1, 3, 5, 7} are R's validation steps (eval_every 1,212); 9,701 the last
MONITOR_STEPS = (100, 1212, 3636, 6060, 8484, 9701)
#: two of the diagnostic's eight batches, chosen by POSITION before any training (the first, and the first of the
#: sample's second half: streams steps 0 and 4,850), never by a measured value
MONITOR_POSITIONS = (0, 4)
MONITOR_PATTERN = r"^model\.layers\.(\d+)\."
MONITOR_CATEGORIES = {"attention": r"\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.",
                      "attention_norm": r"\.self_attn\.(q_norm|k_norm)\.",
                      "ffn": r"\.mlp\.(gate_proj|up_proj|down_proj)\.",
                      "block_norm": r"(input_layernorm|post_attention_layernorm)",
                      "final_norm": r"^model\.norm\."}
#: the maintainer's decision, as the design and the plan carry it
DECISION = (
    "Maintainer 2026-12-11（独立审核 6aef60c2 后）：接受 V3-MSE-R 前置诊断，不重新运行。冻结第一版 V3-MSE-R：Token-normalized MSE"
    "（relative_squared_error_v1），固定 λ = 2.5，L_total = 0.25 CE + KD + 2.5 L_MSE，L_MSE = 1/(L|M|) Σ_l Σ_t ||h_S - h_T||² / "
    "||h_T||²，L = 36，M 为完整有效 batch 的 KD 预测位置；与 CE、KD 相同的预测位置；全部 36 个逻辑层等权监督；R 的未训练初始化"
    "（a16c81ad…，artifact f7bff85a…），16 个参数块，2,003,851,776 参数，36 次逻辑层计算，映射按 V2-D 规则从 R 的保留层动态推导；"
    "单种子 20260726；完整 9,701 步；训练期间固定节点只读梯度诊断（不用于动态调整 λ、层权重、学习率或训练计划，不设基于科学表现的"
    "自动停训）。除循环结构、隐藏状态辅助损失、只读诊断及必要的运行身份和资源配置外，不改变 R 20260726 的训练配方。本轮预算 $0："
    "不签发正式训练授权，不创建付费资源，不启动训练；目标报价（非授权）单次 $36.00、累计 $38.00、收尾预留 $1.00。不执行 V2-R；"
    "V3-MSE-R 与 R 的比较只衡量循环计算与辅助监督组合方案的整体收益。")


class V3TrainError(RuntimeError):
    pass


def sha256_file(p: Path) -> str:
    return V3.sha256_file(p)


def rel(p: Path) -> str:
    return V3.rel(p)


def read_json(p: Path):
    return json.loads(Path(p).read_text())


def dumps(doc) -> str:
    """Every record this module writes: strict JSON (no bare NaN or Infinity)."""
    return json.dumps(doc, indent=1, allow_nan=False) + "\n"


# ---- what the run executes ------------------------------------------------------------------------------------------

def hidden_config(root: Path = REPO) -> dict:
    """The frozen term: every logical layer p against teacher layer root_layer_of_layer[p] (here p), weight 2.5."""
    sch = V3.schedule(root)
    return {"weight": LAMBDA, "pairs": [[p, int(t)] for p, t in enumerate(sch["root_layer_of_layer"])], "rows": "kd",
            "error": ERROR}


def monitor_batches(root: Path = REPO) -> list[dict]:
    """The monitor's two batches: the diagnostic's records at MONITOR_POSITIONS of its registered steps, their block
    indices re-derived from the training stream (`stream_block_indices` over the pack's 6,467 sequences, seed
    20260726, batch size 2): the very batches the step-0 values were measured on."""
    from aadistill.training.train import stream_block_indices
    d = V3.design(root)
    steps = d["diagnostic"]["batches"]["steps"]
    n = int(read_json(Path(root) / rel(DMR1R_DESIGN))["training"]["data"]["after_packing"]["packed_sequences"])
    bps = int(d["diagnostic"]["data"]["batch_size"])
    out = []
    for i in MONITOR_POSITIONS:
        s = int(steps[i])
        rec = read_json(Path(root) / rel(DIAG_STEPS) / f"step_{s:05d}.json")
        want = stream_block_indices(n, int(d["diagnostic"]["data"]["seed"]), s * bps, bps)
        if rec["batch"]["block_indices"] != want or rec["step"] != s:
            raise V3TrainError(f"the diagnostic's batch at step {s} is not the stream's {want}")
        out.append({"name": f"diag_step_{s:05d}", "block_indices": [int(x) for x in want]})
    return out


def monitor_config(root: Path = REPO) -> dict:
    return {"steps": list(MONITOR_STEPS), "batches": monitor_batches(root), "block_pattern": MONITOR_PATTERN,
            "categories": dict(MONITOR_CATEGORIES)}


def comparator(root: Path = REPO) -> dict:
    """R's seed-20260726 unit as the depth baseline record names it (`depth_margin_selection.baseline.comparator`),
    with every binding checked EXCEPT an untracked ``artifacts/`` file absent from this tree (`v3_mse._shipped_only`:
    the selection method's calibration items, which nothing here reads). On the dev box every binding is present and
    the result is the full resolver's; in a clean checkout of the commit it is the same comparator (the bundle check
    found the full resolver refusing there, 2026-12-11)."""
    from stages.depth_margin_selection import baseline as B
    doc = B.load(Path(root))
    bad = B.problems(V3._shipped_only(doc, Path(root)), Path(root))
    if bad:
        raise V3TrainError(f"{B.RECORD} does not hold: {bad[:4]}")
    seeds = doc["post_training_comparators"]["seeds"]
    return {"baseline_id": doc["baseline_id"], "arm": B.ARM, "seed": SEED, **seeds[str(SEED)]}


# ---- the design -----------------------------------------------------------------------------------------------------

def schedule_entry(root: Path = REPO) -> dict:
    """``schedules.REAL`` as DMR1-R's design writes a base's schedule (`depth_recurrence.schedule.schedule` checks a
    re-derivation against it)."""
    sch = V3.schedule(root)
    d = V3.design(root)
    return {"of": "the REAL base (V3-MSE-R): R's 16 kept blocks (depth_initialization_baseline, stage1.depth.real_margin_v1)",
            "rule": "recurrent_depth.schedule_from_spans(layer_merge.spans_from_kept_blocks(36, R's kept layers)): V2-D's "
                    "rule; block j runs |S_j| times in a row; logical layer p stands where teacher layer p stood",
            "spans": sch["spans"], "layer_to_block": sch["layer_to_block"],
            "root_layer_of_layer": sch["root_layer_of_layer"], "n_parameter_blocks": sch["n_parameter_blocks"],
            "n_logical_layers": sch["n_logical_layers"], "executions_per_block": [len(s) for s in sch["spans"]],
            "table_1based": sch["table_1based"], "longest_block": sch["longest_block"],
            "base_config": dict(d["configs"]["base"]), "config": dict(d["configs"]["recurrent"])}


def design_doc(root: Path = REPO) -> dict:
    """R's training design, unchanged but for the keys this function replaces or adds (module docstring); a test
    compares every key it keeps."""
    src = read_json(Path(root) / rel(R_DESIGN))
    rec_d = read_json(Path(root) / rel(DMR1R_DESIGN))
    v3d = V3.design(root)
    sch = V3.schedule(root)
    out = copy.deepcopy(src)
    out["schema"] = "aadistill.stage1.depth_recurrence.v3_mse_training_design/v1"
    out["study_id"] = "DMR1-R"
    out["experiment"] = "depth_recurrence"
    out["status"] = ("FROZEN 2026-12-11 (maintainer), PREPARED at $0: nothing granted, issued or run; one session "
                     f"kind ({KIND}) awaits its own grant")
    out["derived_from"] = {
        "path": rel(R_DESIGN), "sha256": sha256_file(Path(root) / rel(R_DESIGN)),
        "rule": "R's training design (R's committed seed-20260726 plan binds it), unchanged but for ONLY schema, "
                "study_id, experiment, status, derived_from, design, arms, training.changed_fields / seeds / "
                "unit_order / plans / seed_decision / memory, storage, analysis, comparator and authorizes, and the "
                "recurrent keys a DMR1-R loop arm reads (schedules, engine_validation, diagnostics), taken from "
                "DMR1-R's design with the schedule REAL"}
    out["design"] = {"path": rel(V3.DESIGN), "sha256": sha256_file(Path(root) / rel(V3.DESIGN)),
                     "recurrent_design": {"path": rel(DMR1R_DESIGN), "sha256": sha256_file(Path(root) / rel(DMR1R_DESIGN))}}
    hs = hidden_config(root)
    ini = V3.baseline(root)
    arm = copy.deepcopy(src["arms"]["depth_margin_real"])
    arm.update({
        "label": "V3-MSE-R: R's 16 kept blocks executed on 36 logical layers (V2-D's rule) with the per-token "
                 "normalized hidden-state term at weight 2.5 on every logical layer",
        "variant": "DMR1-R", "base": BASE, "seeds": [SEED],
        "geometry": {"num_hidden_layers": int(sch["n_logical_layers"]), "num_parameter_blocks": int(sch["n_parameter_blocks"])},
        "execution": "block j once per teacher layer of its span, consecutively; shared parameters and optimizer state; "
                     "a KV-cache entry per logical layer; no detach between iterations; no new parameter",
        "init": {"init_record": rel(INIT_RECORD), "base_init_record": ini["init_record"],
                 "model_safetensors_sha256": ini["model_safetensors_sha256"], "artifact_digest": ini["artifact_digest"],
                 "execution_digest": v3d["initialization"]["execution_digest"],
                 "rule": "R's untrained init reused: never re-selected, merged, rebuilt or replaced by R's trained final"},
        "hidden_state": {
            "config": hs,
            "objective": "L_total = 0.25 CE + KD + 2.5 L_MSE; L_MSE = 1/(L|M|) sum_l sum_t ||h_S - h_T||^2 / ||h_T||^2, "
                         "L = 36 logical layers, M the KD prediction rows of the whole effective batch (every "
                         "micro-batch of the optimizer step)",
            "rows": "the KD rows (kd_scope assistant): with this recipe the CE, KD and MSE rows are the same set; the "
                    "state at position t is the one predicting token t + 1 (no extra offset); context positions are "
                    "computed causally and never supervised",
            "states": "the residual stream after each whole block, teacher and student; the last logical layer before "
                      "the final norm; each iteration of a block against its own teacher layer; the teacher's states "
                      "are targets only (no graph), from the KD teacher's own forward",
            "weight_rule": "fixed 2.5 for the whole run: no dynamic weight, no per-layer or per-block weight, no "
                           "GradNorm / PCGrad or any gradient surgery",
            "chosen_from": {"result": rel(DIAG_RESULT), "sha256": sha256_file(Path(root) / rel(DIAG_RESULT)),
                            "basis": "at the untrained init, 8 batches: rho(lambda=1) 0.090 [0.071, 0.102], cos 0.375; "
                                     "lambda 2.5 gives ||2.5 g_m|| / ||g_b|| about 0.224 and cos(g_b, g_b + 2.5 g_m) "
                                     "about 0.982 -- an initialization reading, never a ratio the run keeps",
                            "layer_x_token_cos": 0.987,
                            "why_token": "the per-layer energies of the layer-normalized error depend on a few "
                                         "massive-activation rows per batch (CV 0.094 vs 0.051 at teacher layers 17-25); "
                                         "raw MSE puts 87% of its loss in the last six logical layers"},
            "decision": DECISION}})
    arm.pop("execution_note", None)
    out["arms"] = {ARM: arm}
    tr = out["training"]
    tr["changed_fields"] = list(src["training"]["changed_fields"]) + ["config.loss.hidden_state", "config.state_probe",
                                                                      "config.gradient_monitor"]
    tr["changed_fields_rule"] = ("R's declared fields, plus: config.loss.hidden_state (the frozen term), "
                                 "config.state_probe (DMR1-R's eval-only validation diagnostic) and "
                                 "config.gradient_monitor (the read-only fixed-step gradient measurement); every other "
                                 "field is SOB1's depth unit of seed 20260726 -- R's own recipe (plan.py compares it), "
                                 "and v3_mse_training.preflight compares the unit with R's committed unit field by field")
    tr["seeds"] = [SEED]
    tr["unit_order"] = {"arms": [ARM], "seeds": [SEED]}
    tr["plans"] = (f"logs/stages/stage-1/depth_recurrence/plans/training_plan_{ARM}.json (depth_merge/plan.py --arm "
                   f"{ARM} --init-record {rel(INIT_RECORD)})")
    tr["seed_decision"] = {"decision": DECISION, "seed": SEED, "arm": ARM, "kind": KIND,
                           "no_rule": "descriptive: no winner, promotion threshold, second seed or baseline replacement"}
    tr["memory"] = memory_basis(root)
    out["training_execution_stage"] = rec_d["training_execution_stage"]
    out["schedules"] = {"rule": rec_d["schedules"]["rule"], BASE: schedule_entry(root)}
    out["engine_validation"] = copy.deepcopy(rec_d["engine_validation"])
    out["diagnostics"] = {
        "role": "mechanism diagnostics: never a loss term, never a reason to stop, select, re-weight or re-tune the run",
        "state_probe": copy.deepcopy(rec_d["diagnostics"]["state_probe"]),
        "gradient_monitor": {
            "what": "after the optimizer step of each listed step, on two FIXED training batches: the gradient of "
                    "0.25 CE + KD (g_b) and of L_MSE (g_m, weight 1) at the current weights, compared tensor by tensor "
                    "in float64 (g_b staged in host memory); rho = ||2.5 g_m|| / ||g_b||, C = cos(g_b, g_m), "
                    "C_total = cos(g_b, g_b + 2.5 g_m), the losses (raw and weighted), whole model, each of the 16 "
                    "parameter blocks and each parameter category (gradient squared-norm shares), and per logical "
                    "layer the relative error, cosine, norm ratio and direct share of L_MSE "
                    "(aadistill.training.train.Trainer.gradient_monitor, logged as gradient_monitor events)",
            "config": monitor_config(root),
            "step0": f"{rel(STEP0)}: the diagnostic's own reading of the same two batches at the untrained init, reused "
                     "(no paid re-measurement)",
            "batches_rule": "the first and the fifth of the diagnostic's eight batches (stream steps 0 and 4,850), by "
                            "position only, fixed before any training; both are training sequences (each is trained on "
                            "once per epoch): the monitor reads the objective's gradient geometry on fixed data, not "
                            "generalization",
            "read_only": "no optimizer step; the parameters, optimizer state, step counter, data position, learning "
                         "rate, RNG streams and execution counters are handed back exactly; the gradients are dropped "
                         "(tests/training/test_gradient_monitor.py)",
            "no_rule": "never changes lambda, a layer weight, the learning rate or the plan; no science-based stop"}}
    out["storage"] = storage_doc(src, rec_d)
    cmp = comparator(root)
    out["comparator"] = {**cmp, "unit": f"depth_margin_real-s{SEED}",
                         "reuse": "R's seed-20260726 training and evaluation, never retrained or re-evaluated (its final, "
                                  "recipe, protocol and generation files verified, v3_mse_training.control_check)",
                         "scope": "no V2-R: V3-MSE-R against R measures recurrent execution and the hidden-state term "
                                  "TOGETHER; it cannot identify the term's own causal contribution"}
    out["analysis"] = {
        "comparison": [f"{ARM}-s{SEED}", f"depth_margin_real-s{SEED}"],
        "statistic": "the static fluid formal core (570 items, 558 independence groups), both modes: the paired per-item "
                     "difference with its percentile 95% group-bootstrap interval, as every one-seed comparison of the "
                     "depth experiments",
        "beside": "whether the term improved the intermediate representation (per-layer relative error and cosine at "
                  "each validation's state probe and each monitor step) and whether that became reasoning: the other "
                  "capability units, terminations, context-limit hits, decode speed, KV cache and logical-layer compute; "
                  "V2-D, V2-M and v1.1-mix as background only, never in place of R's same-seed control",
        "multiplicity": "no correction; every interval is descriptive",
        "no_rule": "no test, winner, promotion threshold, second seed or baseline replacement"}
    out["not_authorized"] = ["formal V3-MSE-R training until its own grant", "eval-set-1 before it", "V2-R",
                             "V3-MSE-Mix rebuild or training", "another MSE normalization's training", "a second seed",
                             "a dynamic lambda", "a cap raise or top-up", "deleting a protected weight",
                             "closing Stage 1 depth-initialization research"]
    out["authorizes"] = f"nothing: a {KIND} grant would fund the one session"
    return out


def memory_basis(root: Path = REPO) -> dict:
    """What the memory expectation stands on: V2-D's MEASURED training (the same 16 blocks x 36 logical layers, the
    same recipe and execution settings) and the diagnostic's measured passes (the term's increment); never measured
    for V3 with a real AdamW state."""
    res = read_json(Path(root) / rel(DIAG_RESULT))
    pj = res["formal_estimate"]["projection"]
    src = read_json(Path(root) / rel(DMR1R_DESIGN))["training"]["memory"]
    return {"card": "one NVIDIA L40S (44.39 GiB)",
            "measured": {"v2d_training": {"run": "dmr1_loop_train_20261129_142639", "peak_allocated_gib": V3.V2D["peak_allocated_gib"],
                                          "peak_reserved_gib": V3.V2D["peak_reserved_gib"],
                                          "settings": "expandable segments, single-tensor AdamW (execution_v3_mse.json)"},
                         "diagnostic_term_increment_gib": round(pj["token"]["measured_peak_allocated_gib"]
                                                                - pj["base"]["measured_peak_allocated_gib"], 3)},
            "estimate_gib": {"peak_allocated": round(pj["token"]["formal_peak_allocated_gib_est"], 2),
                             "peak_reserved": round(pj["token"]["formal_peak_reserved_gib_est"], 2)},
            "least_free_measured_gib": {"diagnostic_twin_buffer_passes": [0.079, 0.667, 2.581, 0.314],
                                        "note": "the diagnostic's AdamW-sized twin-buffer passes, which also held "
                                                "~1.5 GiB of diagnostic-only gradient copies: no claim of a steady "
                                                "~2 GiB margin is made"},
            "first_steps": src["first_steps"], "on_oom": src["on_oom"],
            "execution": f"{rel(EXECUTION)} (trainer_env), carried into the plan; never in the config hash",
            "risk": "MODERATE: estimated, not measured with a real AdamW state; the first four steps' memory probe "
                    "measures it, the gradient monitor logs whether it raised the peak (raised_the_peak)"}


def storage_doc(src: dict, rec_d: dict) -> dict:
    st = rec_d["storage"]
    return {"relay_prefix_root": st["relay_prefix_root"], "pod_root": st["pod_root"], "local_store": st["local_store"],
            "phase_2_finals": {"placement": {ARM: "relay"},
                               "_placement": "maintainer 2026-12-11: the V3-MSE-R final is kept on the relay; R's "
                                             "untrained init and both R finals are baseline anchors, never deleted or "
                                             "moved"},
            "relay_rotation": src["storage"]["relay_rotation"],
            "relay_margin_gib": float(src["storage"]["relay_margin_gib"]),
            "closeout_archive_bytes_bound": int(src["storage"]["closeout_archive_bytes_bound"]),
            "rotation": "the two-copy save-point rotation, unchanged: a new save point is uploaded, re-downloaded and "
                        "re-hashed and its pointer handed off while the previous one stays; only then is the previous "
                        "one removed; the final is put beside ONE save point"}


def write_design(root: Path = REPO) -> dict:
    d = design_doc(root)
    DESIGN.write_text(dumps(d))
    return d


def design_problems(root: Path = REPO) -> list[str]:
    p = Path(root) / rel(DESIGN)
    if not p.is_file():
        return [f"{rel(DESIGN)} is not written"]
    return [] if p.read_text() == dumps(design_doc(root)) else [f"{rel(DESIGN)} is not the generated design"]


# ---- the recurrent init record over R's weights ---------------------------------------------------------------------

def init_record(root: Path = REPO) -> dict:
    """``inits/REAL/init_record.json`` in `depth_recurrence.schedule`'s schema: R's untrained weights and verified
    relay copy, the recurrent config of R's blocks, the schedule; its identity the execution digest."""
    from stages.depth_recurrence import schedule as SCH
    ini = V3.baseline(root)
    base_p = Path(root) / ini["init_record"]["path"]
    if sha256_file(base_p) != ini["init_record"]["sha256"]:
        raise V3TrainError(f"{ini['init_record']['path']} is not the baseline's init record")
    base = read_json(base_p)
    bck = base["checkpoint"]
    w = bck["files_sha256"]["model.safetensors"]
    if w != ini["model_safetensors_sha256"] or not (base["relay"]["init"] or {}).get("verified"):
        raise V3TrainError("R's init record does not hold the baseline's weights with a verified relay copy")
    cfg = Path(root) / rel(V3.RECURRENT_CONFIG)
    if cfg.read_text() != V3.config_text(root):
        raise V3TrainError(f"{rel(V3.RECURRENT_CONFIG)} is not the derivation")
    csha = sha256_file(cfg)
    sch = V3.schedule(root)
    digest = SCH.execution_digest(w, csha)
    size = int(base["relay"]["init"]["bytes"]["init/model.safetensors"])
    return {"schema": SCH.SCHEMA, "status": "COMPLETE", "arms": [ARM], "path": BASE,
            "root_teacher": base["root_teacher"],
            "commit": {"selected_rows": [{"state_id": f"recurrent_real/{digest[:32]}",
                                          "path": "the REAL base executed on its 36-logical-layer schedule",
                                          "artifact_digest": digest, "single_shard_sha256": w}]},
            "checkpoint": {"artifact_digest": digest, "artifact_digest_rule": "execution_digest: sha256 over the "
                           "weights' and the config file's sha256 (identify_checkpoint's digest is the base's)",
                           "shards": [{"filename": "model.safetensors", "sha256": w, "size_bytes": size}],
                           "files_sha256": {"model.safetensors": w, "config.json": csha},
                           "num_parameters": int(bck["num_parameters"]),
                           "base_artifact_digest": bck["artifact_digest"]},
            "execution": {**{k: sch[k] for k in ("layer_to_block", "root_layer_of_layer", "n_logical_layers",
                                                 "n_parameter_blocks", "spans")},
                          "executions_per_block": [len(s) for s in sch["spans"]],
                          "config": {"path": rel(V3.RECURRENT_CONFIG), "sha256": csha}},
            "base": {"init_record": dict(ini["init_record"]), "arm": base.get("arm"),
                     "artifact_digest": bck["artifact_digest"]},
            "fixed_by": f"{rel(DESIGN)} :: arms.{ARM}.base = {BASE}",
            "relay": {"init": base["relay"]["init"]},
            "staging": "the pod fetches R's relay copy (its weights and config, re-hashed) and writes the recurrent "
                       "config over the config (depth_merge.train_driver.stage_init)"}


def init_record_problems(rec: dict, root: Path = REPO) -> list[str]:
    """Why ``rec`` is not V3-MSE-R's recurrent initialization (empty when it is): exactly what `init_record` derives
    from this tree's records."""
    try:
        want = init_record(root)
    except (V3TrainError, V3.V3Error, OSError, KeyError) as exc:
        return [f"the REAL init record does not derive: {exc}"]
    bad = [k for k in sorted(set(want) | set(rec)) if rec.get(k) != want.get(k)]
    return [f"the record differs from the derivation in {bad}"] if bad else []


# ---- step 0 of the monitor (reused) ---------------------------------------------------------------------------------

def step0_doc(store_out: Path | None = None, root: Path = REPO) -> dict:
    """The monitor's fields for its two batches at the untrained init, from the diagnostic's sealed records: the
    per-tensor float64 Gram (base and token) and the per-row states (``rows.npz``, the dev box's secured store, its
    sha256 recorded). Exactly the monitor's definitions; lambda 2.5."""
    import numpy as np
    from aadistill.training.train import gradient_geometry
    store_out = Path(store_out) if store_out else Path(read_json(
        Path(root) / f"logs/stages/stage-1/depth_recurrence/runs/{DIAG_RUN}/closeout/session_completion.json")["scr"]) / "store/out"
    rows_p = store_out / "v3_mse_diag" / "rows.npz"
    z = np.load(rows_p)
    import re
    blk_re = re.compile(MONITOR_PATTERN)
    cats = {k: re.compile(v) for k, v in MONITOR_CATEGORIES.items()}
    out = {"schema": "aadistill.stage1.depth_recurrence.v3_mse_monitor_step0/v1", "step": 0, "weight": LAMBDA,
           "source": {"run": DIAG_RUN, "records": rel(DIAG_STEPS), "rows": {"path": str(rows_p),
                                                                            "sha256": sha256_file(rows_p)},
                      "design_sha256": sha256_file(Path(root) / rel(V3.DESIGN))},
           "batches": {}}
    for b in monitor_batches(root):
        s = int(b["name"].rsplit("_", 1)[1])
        rec = read_json(Path(root) / rel(DIAG_STEPS) / f"step_{s:05d}.json")
        g = rec["gram"]
        whole, blocks, catv = [0.0] * 3, {}, {}
        for n, e in g.items():
            v = (e["base.base"], e["token.token"], e["base.token"])
            m = blk_re.search(n)
            for acc, key in ((None, None), (blocks, m.group(1) if m else "none"),
                             (catv, next((k for k, r in cats.items() if r.search(n)), "other"))):
                tgt = whole if acc is None else acc.setdefault(key, [0.0] * 3)
                for j in range(3):
                    tgt[j] += v[j]

        def geo(v):
            return gradient_geometry(v[0], v[1], v[2], LAMBDA)

        def shares(parts):
            return {k: {"base_sq_share": v[0] / whole[0], "aux_sq_share": v[1] / whole[1], **geo(v)}
                    for k, v in sorted(parts.items(), key=lambda kv: (len(kv[0]), kv[0]))}
        mask = z["step"] == s
        layers = {}
        tot = sum(float(x) for x in rec["passes"]["token"]["hidden_by_layer"].values())
        for p in range(z["s2"].shape[1]):
            s2, h2, d2, sh = (z[k][mask, p] for k in ("s2", "h2", "d2", "sh"))
            ns, nh = np.sqrt(s2), np.sqrt(h2)
            layers[str(p)] = {"rel_sq_err": float((d2 / h2).mean()), "student_norm": float(ns.mean()),
                              "teacher_norm": float(nh.mean()), "cosine": float((sh / (ns * nh)).mean()),
                              "norm_ratio": float((ns / nh).mean()),
                              "direct_aux_share": float(rec["passes"]["token"]["hidden_by_layer"][str(p)]) / tot}
        tp, bp = rec["passes"]["token"], rec["passes"]["base"]
        out["batches"][b["name"]] = {
            "block_indices": b["block_indices"], "kd_positions": rec["batch"]["kd_total"], "rows": int(mask.sum()),
            "losses": {"ce": bp["ce_mean"], "kd": bp["kd_mean"], "mse": tp["value"],
                       "weighted": {"ce": 0.25 * bp["ce_mean"], "kd": bp["kd_mean"], "mse": LAMBDA * tp["value"]}},
            "whole": geo(whole), "blocks": shares(blocks), "categories": shares(catv), "logical_layers": layers}
    return out


# ---- the preflight ($0) ---------------------------------------------------------------------------------------------

#: what may differ from R's seed-20260726 unit and plan (everything else is compared and must be equal)
UNIT_KEYS = ("unit", "arm", "config", "initialization")
PLAN_KEYS = ("arm", "design_sha256", "init_record", "unit_order", "units", "derivation_checks", "seed_decision",
             "engine_validation", "execution",
             #: run identity and storage only: a DMR1-R arm's study id, pod root and relay prefix (its final's place)
             "study_id", "pod_root", "relay_prefix_root")


def plan_against_r(root: Path = REPO) -> dict:
    """The committed V3-MSE-R plan against R's committed seed-20260726 unit, field by field: every config difference is
    a declared field, the initialization is R's weights, the term and the monitor are the frozen ones."""
    from stages.depth_merge import plan as PL
    from stages.teacher_parent_initialization.plan import differences
    p = PL.out_path(ARM)
    mine = read_json(p)
    bad = []
    if PL.render(PL.derive(ARM, Path(root) / mine["init_record"]["path"])) != p.read_text():
        bad.append(f"{rel(p)} is not the derivation's")
    rp = read_json(Path(root) / rel(V3.R_PLAN))
    ru = next(u for u in rp["units"] if int(u["seed"]) == SEED)
    if len(mine["units"]) != 1:
        bad.append(f"the plan holds {len(mine['units'])} units, not one")
    mu = mine["units"][0]
    cfg = differences(ru["config"], mu["config"])
    allowed = PL.allowed_fields(read_json(Path(root) / rel(DESIGN)), ARM)
    out_cfg = PL.outside(cfg, allowed)
    unit_keys = sorted(k for k in set(mu) | set(ru) if mu.get(k) != ru.get(k))
    plan_keys = sorted(k for k in set(mine) | set(rp) if mine.get(k) != rp.get(k))
    if out_cfg:
        bad.append(f"the config differs from R's unit outside the declared fields: {out_cfg}")
    if set(unit_keys) - set(UNIT_KEYS):
        bad.append(f"the unit differs from R's in {sorted(set(unit_keys) - set(UNIT_KEYS))}")
    if set(plan_keys) - set(PLAN_KEYS):
        bad.append(f"the plan differs from R's in {sorted(set(plan_keys) - set(PLAN_KEYS))}")
    c = mu["config"]
    if c["loss"].get("hidden_state") != hidden_config(root):
        bad.append("the unit's hidden-state term is not the frozen one")
    if c.get("gradient_monitor") != monitor_config(root):
        bad.append("the unit's gradient monitor is not the registered one")
    li, rli = c["lineage"]["initialization"], ru["config"]["lineage"]["initialization"]
    if li["model_safetensors_sha256"] != rli["model_safetensors_sha256"]:
        bad.append("the unit's weights are not R's untrained init")
    if li["root_teacher"] != rli["root_teacher"]:
        bad.append("the unit names another root teacher than R's")
    sch = V3.schedule(root)
    ex = mu["initialization"]["execution"]
    if (ex["layer_to_block"], ex["n_logical_layers"], ex["n_parameter_blocks"]) != (
            sch["layer_to_block"], 36, 16):
        bad.append("the unit's execution is not R's 16 blocks on the 36-layer V2-D schedule")
    for k in ("ce_weight", "kd_weight", "kd_temperature", "kd_scope", "kd_support"):
        if c["loss"].get(k) != ru["config"]["loss"].get(k):
            bad.append(f"loss.{k} differs from R's")
    if rp.get("evaluation_protocol") != mine.get("evaluation_protocol"):
        bad.append("the evaluation protocol is not R's")
    if rp.get("checkpoint_policy") != mine.get("checkpoint_policy") or rp.get("durability") != mine.get("durability"):
        bad.append("the checkpoint policy or the durability terms are not R's")
    return {"plan": {"path": rel(p), "sha256": sha256_file(p)},
            "r_plan": {"path": rel(V3.R_PLAN), "sha256": sha256_file(Path(root) / rel(V3.R_PLAN)), "unit": ru["unit"]},
            "config_differences": cfg, "declared_config_fields": sorted(allowed), "config_outside_declared": out_cfg,
            "unit_keys_differing": unit_keys, "plan_keys_differing": plan_keys,
            "initialization": {"v3": li["model_safetensors_sha256"], "r": rli["model_safetensors_sha256"],
                               "execution_digest": mu["initialization"]["artifact_digest"]},
            "problems": bad}


def rows_problems(root: Path = REPO) -> list[str]:
    """The supervised rows ARE the KD rows: the trainer reads the hidden targets at ``flat_rows(kd_pos)`` with
    ``kd_scope`` of the unit (tests/training: the rows equal the KD rows); and with ``kd_scope = assistant`` the CE
    rows (the loss mask) and the KD rows are one set -- checked here on the unit's configuration."""
    from stages.depth_merge import plan as PL
    c = read_json(PL.out_path(ARM))["units"][0]["config"]
    bad = []
    if c["loss"]["kd_scope"] != "assistant":
        bad.append(f"kd_scope is {c['loss']['kd_scope']!r}: the CE and KD rows would differ")
    if c["loss"]["hidden_state"]["rows"] != "kd":
        bad.append("the hidden-state rows are not the KD rows")
    return bad


def closed_grant_problems(root: Path = REPO) -> list[str]:
    """The diagnostic's grant is CLOSED and funds no other kind. The training kind is funded only by its OWN grant: none
    before the maintainer's decision; since 2026-12-12 the maintainer's, for this arm alone, with the quoted envelope
    ($38 per session, $38 over all attempts, the $1 reserve, the project cap unchanged) and its attempt rule."""
    from shared import study_engineering as SE
    from stages.depth_recurrence import launch as L
    bad = []
    diag = SE.kind_closure(L.STUDY, L.V3_KIND, Path(root))
    if not diag or diag.get("status") != "CLOSED":
        bad.append("the v3_mse_diag grant is not closed")
    try:
        g = L.S.kind_grant(L.VARIANT, KIND, arm=ARM)
    except SE.AuthorizationError:
        return bad
    if str(g.get("_source")) != str(L.VARIANT.grant_path(KIND)):
        bad.append(f"{KIND} is funded by {g.get('_source')}, not its own grant")
    want = {"status": "granted", "arms_granted": [ARM], "ceiling_usd": TARGET["ceiling_usd"],
            "per_session_hard_cap_usd": TARGET["per_session_hard_cap_usd"],
            "teardown_reserve_usd": TARGET["teardown_reserve_usd"], "project_cumulative_cap_usd": 1350.0}
    bad += [f"the {KIND} grant's {k} is {g.get(k)!r}, not {v!r}" for k, v in want.items() if g.get(k) != v]
    if not (((g.get("kinds") or {}).get(KIND) or {}).get("per_arm") or {}).get(ARM, {}).get("attempt_rule"):
        bad.append(f"the {KIND} grant carries no attempt rule for {ARM}")
    return bad


def control_check(root: Path = REPO) -> dict:
    """R's seed-20260726 unit verified as the same-seed control (`mix_training.control_check`'s rule: the comparator
    the baseline resolves, the condition's secured sets against its final, its train config and completion record),
    and its registered correct counts on the static fluid core in both modes."""
    from aadistill.infrastructure.manifest import sha256_json
    from stages.depth_end_residual_selection import analysis as EA
    d = read_json(Path(root) / rel(DESIGN))
    c = d["comparator"]
    bad = []
    now = comparator(root)
    if any(now.get(k) != c.get(k) for k in now):
        bad.append("the design's comparator is not what the depth baseline record resolves now")
    store = Path(c["secured_evaluation"]).expanduser()
    ev = Path(root) / c["evidence_dir"]
    rec = EA.condition_check("R", store, "depth_margin_real", SEED, c["final_sha256"], ev)
    bad += rec["problems"]
    rp = read_json(Path(root) / c["training_plan"]["path"])
    ru = next(u for u in rp["units"] if int(u["seed"]) == SEED)
    cfg = read_json(ev / "train/config.json")
    if sha256_json(cfg) != sha256_json(ru["config"]):
        bad.append("R's committed train config is not its plan unit")
    comp = read_json(ev / "train/run_completion.json")
    if (comp.get("final_step"), comp.get("completed_all_steps")) != (int(ru["config"]["schedule"]["total_steps"]), True):
        bad.append(f"R's training stopped at {comp.get('final_step')}")
    #: the static fluid core re-scored from the verified generation files (the registered scorer, $0), against the
    #: counts the earlier comparison registered (mix_training_comparison.json :: modes.*.correct.R)
    import tempfile
    from stages.depth_merge import analysis as DA
    from stages.depth_merge import common as DC
    from stages.teacher_parent_initialization import analysis as TA
    primary = TA.registered_items(DC.design())
    registered = read_json(Path(root) / "logs/stages/stage-1/depth_margin_selection/results/mix_training_comparison.json")
    scores = {}
    with tempfile.TemporaryDirectory() as tmp:
        y, _dk, _tk = DA.read_arm(store, "depth_margin_real", [SEED], primary, Path(tmp) / "y")
    for m in ("H-T", "H-N"):
        if not all(i in y[m][SEED] for i in primary):
            bad.append(f"{m}: R's sets do not cover the {len(primary)} static core items")
            continue
        n = sum(int(y[m][SEED][i]) for i in primary)
        want = registered["modes"][m]["correct"]["R"]
        scores[m] = {"correct": n, "n": len(primary), "accuracy_pct": round(100 * n / len(primary), 2),
                     "registered": want}
        if n != want:
            bad.append(f"{m}: R re-scores {n}/{len(primary)}, the registered {want}")
    return {"unit": f"depth_margin_real-s{SEED}", "session": c["training_run"], "evidence_dir": c["evidence_dir"],
            "final_sha256": c["final_sha256"], "kept_on": c["kept_on"], "static_fluid_core": scores,
            "modes": {m: {k: v.get(k) for k in ("generations_sha256",) if k in v} for m, v in rec["modes"].items()},
            "problems": bad, "status": "VERIFIED" if not bad else "REFUSED",
            "rule": "reused as it is: never retrained, re-evaluated or regenerated; re-scored from its files only"}


def preflight(root: Path = REPO) -> dict:
    from stages.depth_merge import plan as PL
    plan = read_json(PL.out_path(ARM))
    rec = read_json(Path(root) / rel(INIT_RECORD))
    parts = {"design": design_problems(root), "init_record": init_record_problems(rec, root),
             "plan_init": PL.init_problems(ARM, rec, rel(INIT_RECORD), root), "rows": rows_problems(root),
             "grants": closed_grant_problems(root)}
    diff = plan_against_r(root)
    ctl = control_check(root)
    bad = [f"{k}: {x}" for k, v in parts.items() for x in v] + diff["problems"] + ctl["problems"]
    sch = V3.schedule(root)
    return {"schema": "aadistill.stage1.depth_recurrence.v3_mse_training_preflight/v1", "kind": KIND, "arm": ARM,
            "design": {"path": rel(DESIGN), "sha256": sha256_file(Path(root) / rel(DESIGN))},
            "init_record": {"path": rel(INIT_RECORD), "sha256": sha256_file(Path(root) / rel(INIT_RECORD)),
                            "execution_digest": rec["checkpoint"]["artifact_digest"]},
            "mapping": {"table_1based": sch["table_1based"], "layer_to_block": sch["layer_to_block"],
                        "calls_total": sum(t["calls"] for t in sch["table_1based"]),
                        "longest_block": sch["longest_block"]},
            "engine_validation": plan.get("engine_validation"), "execution": plan.get("execution"),
            "checks": parts, "plan_against_r": diff, "control": ctl, "problems": bad,
            "status": "PASSED" if not bad else "REFUSED"}


# ---- the proposal ---------------------------------------------------------------------------------------------------

#: the envelope the maintainer selected for the quote (2026-12-12, after reviewing 6792129f: one session up to $38,
#: every attempt together up to $38, the closeout reserve $1 outside it, $39 in all; the project cap unchanged). It replaces
#: the 2026-12-11 target ($36 per session), which the frozen design's decision quote still records as that day's.
#: A QUOTE, never an authorization
TARGET = {"per_session_hard_cap_usd": 38.00, "ceiling_usd": 38.00, "teardown_reserve_usd": 1.00, "total_usd": 39.00}
BUDGET_DECISION = ("Maintainer 2026-12-12（独立审查 6792129f 后）：科学设计通过并保持冻结；预算方案选择单次 $38、累计 $38、独立收尾"
                   "预留 $1，总额 $39，项目总预算不变；单张 L40S，GPU 价格上限 $1.11/h，容器盘 150 GB。本轮 $0，不签发正式授权。")
V2D_RUN = "dmr1_loop_train_20261129_142639"


def measured(root: Path = REPO) -> dict:
    """Every timing the quote stands on, read from MEASURED records: V2-D's training session (the same structure,
    recipe and execution settings; its driver markers and its report) and the diagnostic (the term's relative step
    time and the monitor's pass times, on one L40S)."""
    import calendar
    run = Path(root) / "logs/stages/stage-1/depth_recurrence/runs" / V2D_RUN
    marks = {}
    for line in (run / "evidence/driver.status").read_text().splitlines():
        t, _, m = line.partition(" MARKER:")
        marks.setdefault(m.split(":")[0] + (":" + m.split(":")[-1] if m.startswith(("EVAL_START", "EVAL_DONE")) else ""),
                         calendar.timegm(time.strptime(t, "%Y-%m-%dT%H:%M:%SZ")))
    rep = read_json(run / "evidence/report.json")
    unit = next(iter(rep["units"].values()))
    ses = read_json(run / "runtime/session.json")
    res = read_json(Path(root) / rel(DIAG_RESULT))
    pj = res["formal_estimate"]["projection"]
    recs = [read_json(p) for p in sorted((Path(root) / rel(DIAG_STEPS)).glob("step_*.json"))]
    created = calendar.timegm(time.strptime(ses["pod_record"]["createdAt"][:19], "%Y-%m-%dT%H:%M:%S"))

    def mins(a, b):
        return round((marks[b] - marks[a]) / 60, 2)
    return {
        "v2d": {"run": V2D_RUN, "pod_created_utc": ses["pod_record"]["createdAt"],
                "create_to_setup_done_min": round((marks["SETUP_DONE"] - created) / 60, 2),
                "setup_done_to_train_start_min": mins("SETUP_DONE", "TRAIN_START"),
                "engine_check_min": mins("ENGINE_CHECK_START", "ENGINE_CHECK_PASSED"),
                "train_seconds": unit["train_seconds"], "steps": 9701,
                "seconds_per_step_with_validation_and_save_points": unit["train_seconds"] / 9701,
                "median_step_seconds": unit["telemetry"]["median_seconds_per_step"],
                "p95_step_seconds": unit["telemetry"]["p95_seconds_per_step"],
                "trained_to_final_durable_min": mins("TRAINED", "FINAL_DURABLE"),
                "eval_thinking_min": mins("EVAL_START:H-T", "EVAL_DONE:H-T"),
                "eval_non_thinking_min": mins("EVAL_START:H-N", "EVAL_DONE:H-N"),
                "unit_done_to_all_done_min": mins("UNIT_DONE", "ALL_DONE"),
                "elapsed_minutes": ses["cost"]["elapsed_minutes"], "gpu_usd": ses["cost"]["actual_usd"],
                "all_in_usd": V3.V2D["all_in_usd"], "price_per_hour": ses["cost"]["price_per_hour"],
                "training_deadline_reserve_seconds": unit["training_deadline"]["reserve_seconds"],
                "peak_allocated_gib": unit["telemetry"]["peak_gpu_mem_gb"],
                "peak_reserved_gib": unit["telemetry"]["peak_gpu_mem_reserved_gb"]},
        "diagnostic": {"run": DIAG_RUN, "token_over_base_pass_ratio": pj["token"]["ratio_to_base"],
                       "base_pass_seconds_mean": statistics.fmean(r["passes"]["base"]["seconds"] for r in recs),
                       "token_pass_seconds_mean": statistics.fmean(r["passes"]["token"]["seconds"] for r in recs),
                       "base_pass_seconds_max": max(r["passes"]["base"]["seconds"] for r in recs),
                       "token_pass_seconds_max": max(r["passes"]["token"]["seconds"] for r in recs)}}


def attempt_rule(root: Path = REPO) -> dict:
    """The arm's ``attempt_rule`` (proposal per-arm terms, carried into the grant; `depth_merge.attempt_budget`):
    every MEASURED time the quote stands on and the bounds built from them, so that every attempt -- the first and each
    resume -- recomputes its driver minutes, its training deadline and its caps from what is left, by one formula."""
    from stages.single_operator_budget.proposal import MAX_PRICE
    m = measured(root)
    v, dg = m["v2d"], m["diagnostic"]
    step = v["seconds_per_step_with_validation_and_save_points"] * dg["token_over_base_pass_ratio"]
    #: one monitor node: both batches' two passes (base and term) + staging 6 GiB to host and the float64 Gram, twice
    node_s = 2 * (dg["base_pass_seconds_mean"] + dg["token_pass_seconds_mean"]) + 2 * 3.0
    return {"schema": "aadistill.dmr1.attempt_rule/v1", "price_usd_per_hour": float(MAX_PRICE), "bound_factor": 1.5,
            "setup_to_train_start_minutes_measured": v["setup_done_to_train_start_min"], "init_fetch_minutes": 30.0,
            "evaluation_minutes_measured": {"H-T": v["eval_thinking_min"], "H-N": v["eval_non_thinking_min"]},
            "final_copy_minutes_measured": v["trained_to_final_durable_min"], "closeout_minutes": 10.0,
            "training": {"total_steps": 9701, "step_seconds_expected": round(step, 4),
                         "monitor_steps": list(MONITOR_STEPS), "monitor_node_seconds": round(node_s, 1)},
            "measured_in": {"v2d": V2D_RUN, "diagnostic": DIAG_RUN},
            "rule": "pre-training bound = 1.5 x V2-D's measured setup-to-training time + 30 min (the init fetch); "
                    "post-training bound = 1.5 x V2-D's measured evaluation of each mode still open + 2 x its measured "
                    "final copy + 10 min (the closeout); remaining training = the steps after the latest durable "
                    "save point at the expected step time (V2-D's measured step x the diagnostic's measured "
                    "token-pass ratio, a DERIVED time) + the monitor nodes still ahead"}


def terms(root: Path = REPO, cap_usd: float = TARGET["per_session_hard_cap_usd"]) -> dict:
    """The session's minutes, expected and bounded, part by part, and the cap's consequences (the training deadline
    the driver derives, the runner's soft stop and hard terminate), through the launcher's own arithmetic. The driver
    minutes and the training deadline are the first attempt's terms under `attempt_rule` (`depth_merge
    .attempt_budget`: the same functions every later attempt is priced with)."""
    from stages.depth_merge import attempt_budget as AB
    from stages.depth_merge import plan as PL
    m = measured(root)
    v, dg = m["v2d"], m["diagnostic"]
    rule = attempt_rule(root)
    step = rule["training"]["step_seconds_expected"]
    node_s = rule["training"]["monitor_node_seconds"]
    node_s_bound = 2 * (dg["base_pass_seconds_max"] + dg["token_pass_seconds_max"]) * 1.5 + 2 * 10.0
    train_min = 9701 * step / 60
    monitor_min = len(MONITOR_STEPS) * node_s / 60
    parts = {"setup_to_train_start": v["setup_done_to_train_start_min"],
             "training": round(train_min, 1), "gradient_monitor": round(monitor_min, 2),
             "final_durable": v["trained_to_final_durable_min"],
             "evaluation_thinking": v["eval_thinking_min"], "evaluation_non_thinking": v["eval_non_thinking_min"],
             "session_end": v["unit_done_to_all_done_min"]}
    expected_driver = round(sum(parts.values()), 1)
    #: the driver's own clock: the largest the launcher's arithmetic (setup, contingency, disk, price) admits,
    #: searched over integer ticks of 0.1 minute
    search = _driver_search(cap_usd)
    d_max = search["driver_minutes"]
    lc = _launcher_check(d_max, cap_usd)
    plan = read_json(PL.out_path(ARM))
    window = AB.session_window(hard_terminate_minutes=lc["hard_terminate_minutes_exact"],
                               before_driver_minutes=lc["before_driver_minutes"], plan=plan)
    first = AB.attempt_terms(rule, driver_minutes=d_max, state=AB.resume_state(None, plan), session=window)
    unit_deadline_h = first["unit_deadline_hours"]
    train_with_monitor_h = first["training_need_minutes_expected"] / 60
    reserve_h = v["training_deadline_reserve_seconds"] / 3600
    from stages.depth_merge import proposal as DP
    rate = DP.sob1_proposal().rate(DP.cost_model())
    expected_usd = round((expected_driver + v["create_to_setup_done_min"]) / 60 * rate, 2)
    return {
        "step_seconds_expected": round(step, 4),
        "step_rule": "V2-D's MEASURED training seconds per step (validations, state probe and save points included: "
                     f"{v['train_seconds']:.0f} s / 9,701) x the diagnostic's MEASURED token pass / base pass time "
                     f"({dg['token_over_base_pass_ratio']:.4f}, the same pod and batches). A derivation from two "
                     "measurements, NOT a measurement of V3's training: the formula gives V2-D's own time for the "
                     "base pass by construction, so that equality validates nothing",
        "monitor_node_seconds": {"expected": round(node_s, 1), "bound": round(node_s_bound, 1),
                                 "rule": "2 batches x (base pass + term pass), the diagnostic's measured pass times, + "
                                         "staging and the Gram"},
        "parts_minutes_expected": parts, "driver_minutes_expected": expected_driver,
        "expected_usd": expected_usd, "rate_usd_per_hour_all_in": round(rate, 4),
        "driver_minutes": d_max, "driver_search": search, "launcher": lc,
        "unit_deadline_hours": unit_deadline_h, "first_attempt": first,
        "deadline_rule": "the driver's minutes the cap admits, less the pre-training bound (1.5 x V2-D's setup-to-train "
                         "start + 30 min) and the post-training bound (1.5 x V2-D's evaluation in both modes + 2 x its "
                         "final copy + 10 min): training may not run into the time the evaluation needs. Every later "
                         "attempt is recomputed by the same rule from what is left (attempt_rule)",
        "timeline_hours": {
            "training_expected_with_monitor": round(train_with_monitor_h, 2),
            "unit_deadline": unit_deadline_h,
            "training_margin_fraction": round(unit_deadline_h / train_with_monitor_h - 1, 3),
            "session_reserve_for_last_save_point_and_final": round(reserve_h, 2),
            "rule": "the trainer stops at min(unit deadline, the billed window's end - now - the floor-rate copy of "
                    "one save point and the final - the closeout reserve) (training_deadline_s); the last completed "
                    "save point is made durable first; the watchdog deletes the pod at the hard terminate"},
        "risks": [f"a host whose training is more than {100 * (unit_deadline_h / train_with_monitor_h - 1):.0f}% slower "
                  "than V2-D's stops at the training deadline with a durable save point and no final: the session is "
                  "INCOMPLETE; a resume is priced from what the one $38 ceiling leaves (attempt_rule), which after a "
                  "full-length attempt admits no feasible attempt -- a new maintainer decision, never a cap raise here",
                  "the evaluation's time is V2-D's measured 89 min; a model whose generations run longer takes longer "
                  "(the bound allows 1.5x)",
                  "memory is estimated (40.1 GiB allocated, about 42.1-42.3 GiB reserved of 44.39), not measured with "
                  "AdamW's state"]}


def _launcher_check(driver_minutes: float, cap_usd: float, price: float | None = None) -> dict:
    from types import SimpleNamespace
    from shared import study_engineering as SE
    from stages.depth_recurrence import launch as L
    from stages.single_operator_budget.proposal import MAX_PRICE
    price = float(price or MAX_PRICE)
    lspec = L.launch_spec(KIND, minutes=driver_minutes, arm=ARM)
    spec = SE.session_spec(L.STUDY, lspec, SimpleNamespace(run_id="price_check", dry_run=True), REPO)
    plan = spec.budget.plan(price_per_hour=price, authorized_usd=10 ** 6)
    b = SE.all_in(plan, price, lspec.disk_gb, cap_usd)
    return {"driver_minutes": driver_minutes, "setup_minutes": lspec.setup_minutes,
            "contingency_fraction": lspec.contingency_fraction, "disk_gb": lspec.disk_gb, "price_per_hour": price,
            "expected_minutes": round(plan.expected_minutes, 2), "soft_stop_minutes": round(plan.soft_stop_minutes, 2),
            "hard_terminate_minutes": round(plan.hard_terminate_minutes, 2), "all_in": b,
            "within_cap": b["all_in_usd"] <= cap_usd,
            "hard_terminate_minutes_exact": plan.hard_terminate_minutes,
            "before_driver_minutes": float(spec.budget.setup_minutes) + float(spec.budget.transfer_minutes)}


def _driver_search(cap_usd: float, price: float | None = None) -> dict:
    """`attempt_budget.max_driver_minutes` on the launcher's own all-in (`_launcher_check`): the largest tick of 0.1
    minute inside ``cap_usd``, its all-in and the next tick's; a cap that admits none is refused."""
    from stages.depth_merge import attempt_budget as AB
    from stages.single_operator_budget.proposal import MAX_PRICE
    price = float(price or MAX_PRICE)
    return AB.max_driver_minutes(cap_usd, price, lambda mm: _launcher_check(mm, cap_usd, price)["all_in"]["all_in_usd"])


def _max_driver_minutes(cap_usd: float) -> float:
    """The largest driver minutes (0.1-minute grain) whose launcher all-in bound stays inside ``cap_usd``. Integer
    ticks (`_driver_search`): the float bisection this replaced looped forever at some caps ($37.9076: lo 1865.3, hi
    1865.4, hi - lo = 0.10000000000013642 > 0.1, and the midpoint rounded back to 1865.3)."""
    return _driver_search(cap_usd)["driver_minutes"]


def storage_terms(root: Path = REPO, position: dict | None = None) -> dict:
    """The relay's, the dev box's and the container disk's needs: the rotation (`session.training_relay_need`, the
    launch gate's own computation) against the live headroom; the dev box's evidence bound; the pod's disk."""
    import shutil
    from stages.depth_merge import plan as PL
    from stages.depth_merge import session as S
    import os
    from aadistill.runtime.hub_capacity import would_accept
    from shared.deployment import MAIN_RELAY
    from stages.single_operator_budget import launch as SL
    plan = read_json(PL.out_path(ARM))
    need = S.training_relay_need(ARM, plan, {})
    tok = Path(os.path.expanduser("~/.cache/huggingface/token")).read_text().strip()
    #: the launch gate's own question (`session.relay_room`), asked live at $0: would the account's LFS quota accept
    #: the remaining rotation's peak plus the registered margin (no byte is uploaded)
    verdict = would_accept(MAIN_RELAY, SL.chunks(need["need_bytes"]), tok)
    st = shutil.disk_usage(Path.home())
    d = read_json(Path(root) / rel(DESIGN))
    sizes = d["arms"][ARM]["checkpoint_bytes"]
    return {"relay": {"need": {k: v for k, v in need.items() if k != "trace"},
                      "would_accept_live": {"accepted": bool(verdict.accepted), "verdict": str(verdict),
                                            "read_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                      "rule": "every launch re-asks it (the gate the_relay_has_room); R's init stays on the relay"},
            "dev_box": {"free_gib": round(st.free / 2 ** 30, 2), "evidence_bound_gib": S.evidence_bound_gib(KIND, _variant()),
                        "keeps": "R's seed-20260726 final (8.0 GB, dev box) and the diagnostic's rows.npz stay"},
            "container_disk_gb": 150,
            "container_disk_rule": "V2-D's 150 GB, measured sufficient for the same chain: the teacher (8.0 GB bf16), "
                                   f"R's init ({int(sizes['init_bf16']) / 1e9:.1f} GB), the pack (0.33 GB), one local "
                                   f"save point ({int(sizes['save_point']) / 1e9:.1f} GB, keep_last 1) and the next "
                                   f"while it is written, the final ({int(sizes['final_fp32']) / 1e9:.1f} GB fp32) and "
                                   "its evaluation package, the environments and caches",
            "protected": "R's untrained init and both R finals are never deleted or moved by this session"}


def _variant():
    from stages.depth_recurrence import launch as L
    return L.VARIANT


def proposal_doc(position: dict, root: Path = REPO) -> dict:
    from stages.depth_merge import proposal as DP
    t = terms(root)
    cap, ceiling, reserve = (TARGET["per_session_hard_cap_usd"], TARGET["ceiling_usd"], TARGET["teardown_reserve_usd"])
    remaining = position.get("project_remaining_usd")
    fits = {"session_cap_within_ceiling": cap <= ceiling,
            "ceiling_plus_reserve_within_project_remaining": (remaining is not None and ceiling + reserve <= remaining),
            "ceiling_plus_reserve_within_balance": (position.get("balance_usd") is not None
                                                    and ceiling + reserve <= position["balance_usd"]),
            "expected_within_session_cap": t["expected_usd"] <= cap,
            "launcher_bound_within_session_cap": t["launcher"]["within_cap"]}
    return {"schema": "aadistill.dmr1.proposal/v1", "study": "DMR1-R", "status": "proposed", "kind": KIND,
            "recorded_utc": position["fetched_utc"][:10], "design_sha256": sha256_file(Path(root) / rel(DESIGN)),
            "scope": (f"V3-MSE-R's single-seed recovery ({ARM}, seed {SEED}, 9,701 steps, the frozen term at weight "
                      "2.5, the read-only gradient monitor) and eval-set-1 in both modes, in ONE session of its own "
                      "engine validation; R's seed-20260726 unit reused as the control"),
            "ceiling_usd": ceiling, "per_session_hard_cap_usd": cap, "teardown_reserve_usd": reserve,
            "budget_decision": BUDGET_DECISION,
            "kinds": {KIND: {"per_arm": {ARM: {"driver_minutes": t["driver_minutes"], "expected_usd": t["expected_usd"],
                                               "per_session_hard_cap_usd": cap,
                                               "unit_deadline_hours": t["unit_deadline_hours"],
                                               "attempt_rule": attempt_rule(root)}}}},
            "gpus": {"NVIDIA L40S": 1.11}, "gpu_count_max": 1,
            "hardware": "one NVIDIA L40S, secure cloud, at most $1.11/h, any datacenter, 150 GB container disk, no "
                        "network volume; an A100 only after a reported, measured L40S out-of-memory",
            "usd_per_hour_all_in": round(DP.sob1_proposal().rate(DP.cost_model()), 4),
            "project_cumulative_cap_usd": position.get("project_cap_usd"), "position_at_proposal": position,
            "terms": t, "fits": fits, "storage": storage_terms(root, position),
            "money_rules": {"own_envelope": "its own grant; the envelope counts only this kind's runs; the CLOSED "
                                            "v3_mse_diag grant funds nothing here",
                            "cumulative": "every attempt of the kind inside the one ceiling: a resume restores the "
                                          "relay's last verified save point, so a later attempt's cap is what earlier "
                                          "ones leave",
                            "per_attempt": "the first attempt's driver minutes and training deadline are these; every "
                                           "later attempt's are recomputed at issue from the cap available then (the "
                                           "per-session cap, the ceiling's remainder, the project's and the balance's "
                                           "less the reserve), the launcher's arithmetic and what the earlier "
                                           "attempt's secured evidence holds (attempt_rule; "
                                           "depth_merge.attempt_budget), bound into that attempt's artifact; an "
                                           "attempt whose remaining work does "
                                           "not fit is refused",
                            "no_raise": "the project cap stays $1,350; no top-up"},
            "authorizes": "nothing: a proposal; the maintainer's grant decides"}


def write_proposal(root: Path = REPO) -> dict:
    from shared import study_engineering as SE
    position = SE.live_position(REPO)
    doc = proposal_doc(position, root)
    PROPOSAL.write_text(dumps(doc))
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("design", "init-record", "step0", "preflight", "proposal", "terms"))
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--store", default=None, help="step0: the diagnostic's secured store/out (default: its closeout's)")
    a = ap.parse_args(argv)
    if a.cmd == "design":
        if a.write:
            write_design()
            print(json.dumps({"design": rel(DESIGN), "sha256": sha256_file(DESIGN)}))
            return 0
        bad = design_problems()
        print("the training design is the generated one" if not bad else f"REFUSED: {bad}")
        return 1 if bad else 0
    if a.cmd == "init-record":
        doc = init_record()
        if a.write:
            INIT_RECORD.parent.mkdir(parents=True, exist_ok=True)
            INIT_RECORD.write_text(dumps(doc))
        else:
            bad = init_record_problems(read_json(INIT_RECORD)) if INIT_RECORD.is_file() else ["not written"]
            print("the REAL init record is the derivation" if not bad else f"REFUSED: {bad}")
            return 1 if bad else 0
        print(json.dumps({"path": rel(INIT_RECORD), "artifact_digest": doc["checkpoint"]["artifact_digest"]}))
        return 0
    if a.cmd == "step0":
        doc = step0_doc(a.store)
        if a.write:
            STEP0.write_text(dumps(doc))
        print(json.dumps({b: {k: x["whole"][k] for k in ("rho", "cos", "cos_total")}
                          for b, x in doc["batches"].items()}, indent=1))
        return 0
    if a.cmd == "preflight":
        doc = preflight()
        doc["checked_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if a.write:
            PREFLIGHT.write_text(dumps(doc))
        print(json.dumps({"status": doc["status"], "problems": doc["problems"]}, indent=1))
        return 0 if doc["status"] == "PASSED" else 1
    if a.cmd == "terms":
        print(json.dumps(terms(), indent=1, allow_nan=False))
        return 0
    if a.write:
        doc = write_proposal()
    else:
        from shared import study_engineering as SE
        doc = proposal_doc(SE.live_position(REPO))
    print(json.dumps({k: doc.get(k) for k in ("fits", "kinds")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
