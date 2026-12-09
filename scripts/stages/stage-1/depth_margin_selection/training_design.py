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
from stages.depth_margin_selection.common import ARM_REAL, ARMS, LOGS, DMSError, REPO, design, rel, sha256_file  # noqa: E402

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


# ---- the real-margin arm's second training seed (maintainer 2026-12-07) ------------------------------------------

SEED2 = 20260801
SEED2_ARM = ARM_REAL
SEED2_KIND = "dms_train_real_s20260801"
SEED2_OUT = REPO / "configs/stages/stage-1/depth_margin_selection/training_design_s20260801.json"
SEED2_PLAN = "logs/stages/stage-1/depth_margin_selection/plans/training_plan_depth_margin_real_s20260801.json"
SEED2_FINALS = "logs/stages/stage-1/depth_margin_selection/storage/finals_depth_margin_real_s20260801.json"
#: the first seed's completed session of the arm, and D's two-seed session (its seed-20260801 unit is the control)
FIRST_SEED_RUN = "dms_train_20261204_214016"
D_SESSION = "sob1_train_depth_only_20261122_223829"
DMR1_DESIGN = REPO / "configs/stages/stage-1/depth_merge/design.json"
SEED2_DECISION = (
    "Maintainer 2026-12-07: 完成真实 margin 组 depth_margin_real 的第二个训练种子 20260801，包括完整恢复训练、两种模式评估、"
    "同种子对照比较和收尾。复用已冻结的选层结果和未训练初始化（init_record.json，model.safetensors a16c81ad…，artifact "
    "f7bff85a…），核验身份后直接使用，不重新构造偏好数据、不重新选层、不重新构建初始化；第二种子必须从这份未训练初始化开始，不能"
    "从种子 20260726 的 final 接着训练。完整 9,701 步，沿用原 Teacher、训练数据、packing、上下文、batch、损失、优化器、调度和"
    "可训练参数范围，使用与 D 的 20260801 对应的恢复配方和随机顺序规则；DMS 偏好对只用于 Stage 1 选层，不加入训练数据，也不新增 "
    "margin loss。L40S；完整完成 eval-set-1 思考和非思考两种模式。D 的 20260801 已完成，直接复用其同种子对照，不重训、不重复评测。"
    "描述性分析，不设自动胜出或晋级门槛，不自动增加第三个种子。预算：单次硬上限 $33.05，全部尝试累计 $33.05，收尾预留 $1.00。"
    "新 final 放在 relay；保留未训练初始化、第一种子 final 和第二种子 final。")


def seed2_doc() -> dict:
    """The second seed's training design: the first seed's (OUT, unchanged -- its committed plans bind it) with ONLY
    the seed, the one arm, the plan it names, the finals' placement and record, and the registrations of the first
    seed and of D's same-seed control replaced. Every recipe field stays the first design's; the plan derivation
    compares each unit with SOB1's depth unit of the same seed (D's own seed-20260801 unit)."""
    from stages.teacher_parent_initialization.relay import sha256_file as _sha
    base = json.loads(OUT.read_text())
    out = copy.deepcopy(base)
    out["schema"] = "aadistill.stage1.depth_margin_selection.training_design_seed2/v1"
    out["status"] = ("APPROVED 2026-12-07 (maintainer): the real-margin arm's second training seed 20260801 from the same "
                     "untrained initialization, one session (kind " + SEED2_KIND + ")")
    out["derived_from"] = {
        "path": rel(OUT), "sha256": _sha(OUT),
        "rule": "the first seed's training design, unchanged as its plans bind it, with ONLY schema, status, "
                "derived_from, arms, training.seeds / unit_order / plan / plans / seed_decision, "
                "storage.phase_2_finals / finals_record, first_seed, control, analysis and authorizes replaced"}
    arm = copy.deepcopy(base["arms"][SEED2_ARM])
    arm["seeds"] = [SEED2]
    out["arms"] = {SEED2_ARM: arm}
    tr = out["training"]
    tr["seeds"] = [SEED2]
    tr["unit_order"] = {"arms": [SEED2_ARM], "seeds": [SEED2]}
    tr["plan"] = SEED2_PLAN
    tr["plans"] = (f"{SEED2_PLAN} (depth_merge/plan.py --arm {SEED2_ARM} --design {rel(SEED2_OUT)} --init-record "
                   "logs/stages/stage-1/depth_margin_selection/inits/depth_margin_real/init_record.json)")
    tr["seed_decision"] = {
        "decision": SEED2_DECISION, "seed": SEED2, "arm": SEED2_ARM, "kind": SEED2_KIND,
        "init": "the arm's committed untrained init record (the same bytes as the first seed's); never the first "
                "seed's trained final",
        "recipe": "SOB1's depth unit of seed 20260801 -- D's own unit of that seed -- with only training.changed_fields "
                  "replaced (depth_merge/plan.py compares every other field): the data order follows the seed as D's",
        "preference_pairs": "the DMS preference pairs were read by the Stage-1 selection only; nothing of them enters "
                            "the training data or the loss",
        "no_rule": "descriptive: no winner, promotion threshold or third seed"}
    st = out["storage"]
    st["phase_2_finals"] = {"placement": {SEED2_ARM: "relay"},
                            "_placement": "maintainer 2026-12-07: the second seed's final stays on the relay; the "
                                          "untrained init (relay) and the first seed's final (dev box, "
                                          "storage/finals_depth_margin_real.json) are kept"}
    st["finals_record"] = SEED2_FINALS
    first_ev = LOGS / "runs" / FIRST_SEED_RUN / "evidence" / f"{SEED2_ARM}-s20260726"
    first_plan = LOGS / "plans" / f"training_plan_{SEED2_ARM}.json"
    out["first_seed"] = {
        "unit": f"{SEED2_ARM}-s20260726", "run": FIRST_SEED_RUN, "evidence_dir": rel(first_ev),
        "plan": {"path": rel(first_plan), "sha256": _sha(first_plan)},
        "final_sha256": json.loads((first_ev / "final.json").read_text())["files_sha256"]["model.safetensors"],
        "finals_record": "logs/stages/stage-1/depth_margin_selection/storage/finals_depth_margin_real.json",
        "secured_evidence": f"~/aad-artifacts/stage1_depth_margin_selection/{FIRST_SEED_RUN}/store/out",
        "unchanged": "its design, plan, session, evidence and results stay exactly as recorded"}
    base_d = json.loads(DMR1_DESIGN.read_text())["baseline"]
    cs = base_d["control_sessions"]
    d_unit = f"depth_only-s{SEED2}"
    out["control"] = {
        "arm": "depth_only", "unit": d_unit, "seed": SEED2, "session": cs["run_id"],
        "completion": cs["completion"], "final_sha256": cs["finals_sha256"][d_unit],
        "training_plan": base_d["training_plan"],
        "evidence_dir": f"logs/stages/stage-1/single_operator_budget/runs/{cs['run_id']}/evidence/{d_unit}",
        "secured_evidence": f"~/aad-artifacts/stage1_single_operator_budget/{cs['run_id']}/store/out",
        "registered_by": f"{rel(DMR1_DESIGN)} :: baseline.control_sessions (finals_sha256, completion)",
        "weights": "its model.safetensors was retired from the dev box 2026-12-01 (tombstone "
                   "devbox_20261201_sob1_depth_only_s20260801_final); its final's identity records and both modes' "
                   "sealed sets stay, and the comparison reads evidence only (AGENTS.md P8.4)",
        "reuse": "never retrained or re-evaluated: its final, recipe, protocol, completion and generations are verified "
                 "(seed2_analysis.control_check) and read as they are"}
    out["analysis"] = {
        "module": "depth_margin_selection/seed2_analysis.py",
        "comparisons": {"seed_20260726": ["depth_margin_real-s20260726", "depth_only-s20260726"],
                        "seed_20260801": ["depth_margin_real-s20260801", "depth_only-s20260801"],
                        "two_seeds": "R - D over both seeds, each item's two seeds kept together",
                        "seed_to_seed": "R s20260801 - R s20260726 and D s20260801 - D s20260726 (training "
                                        "randomness seen through one more seed; descriptive)"},
        "statistic": "the static fluid formal core (570 items, 558 independence groups), both modes: per seed the "
                     "paired per-item difference with its percentile 95% group-bootstrap interval "
                     "(single_operator_budget.analysis._paired); over both seeds the pooled group differences and their "
                     "group bootstrap (single_operator_budget.analysis.pair_comparison, test=False): an item's two "
                     "seeds stay paired and resample together, never counted as independent items",
        "multiplicity": "no correction; every interval is descriptive",
        "no_rule": "no test, winner, promotion threshold or third seed"}
    out["authorizes"] = f"nothing: the {SEED2_KIND} grant funds the one session"
    return out


def render_seed2() -> str:
    return json.dumps(seed2_doc(), indent=1) + "\n"


# ---- v1.1-mix's single-seed recovery (maintainer 2026-12-09) ------------------------------------------------------

MIX_ARM = "depth_margin_mix"
MIX_SEED = 20260726
MIX_KIND = "dms_train_mix"
MIX_OUT = REPO / "configs/stages/stage-1/depth_margin_selection/training_design_mix.json"
MIX_INIT_RECORD = "logs/stages/stage-1/depth_margin_selection/inits/depth_margin_mix/init_record.json"
MIX_SELECTION_RUN = "dms_mix_select_20261208_204404"
MIX_DECISION = (
    "Maintainer 2026-12-09: 批准启动 v1.1-mix 单种子恢复训练、正式评测、与 R 基线比较及完整收尾；选择阶段结果已通过审核，不重新"
    "选层。使用已保存并验证的未训练初始化（depth_margin_mix，model.safetensors 71a5930d…，artifact c9912f82…，16 层，"
    "2,003,851,776 参数；相对 R 唯一变化是学生第 5 层（0-based）由 Teacher 第 8 层变为 Teacher 第 8、9 层的 Alpha 合并块），"
    "不得重新选层、重新计算 Alpha 统计量或重建初始化，不能从 R 的训练后 final 开始训练。训练种子 20260726，完整 9,701 步；"
    "Teacher、训练数据、数据顺序、packing、截断、普通因果 attention、batch、loss、KD 配方、优化器、学习率调度、冻结参数范围、验证"
    "频率全部与 R 20260726 的正式训练单元一致；偏好对只用于 Stage 1 选择，不进入恢复训练，不引入 margin loss。从 R 的正式训练计划"
    "派生，除初始化来源、arm、运行名、输出路径及必要的记录绑定外不得有协议变化。一张 L40S，可换区域，不改 A100。训练后完整执行 "
    "eval-set-1 两种模式；直接复用 R 20260726 的训练与评测结果作同种子对照，核验其 final 身份、评测协议和生成文件绑定，不重训"
    "不重测。预算：项目累计上限 $1,310 -> $1,350；单次会话硬上限 $33.05，全部 attempts 累计 $44.62，收尾预留 $1.00；不充值。"
    "保留 v1.1-mix 未训练初始化与本次 final；R 的初始化和两个 final 不得删除。只授权一个训练种子，不自动增加第二个种子，不自动"
    "替换正式深度初始化基线。")


def mix_doc() -> dict:
    """v1.1-mix's training design: R's (OUT, unchanged -- R's committed plans bind it) with ONLY the schema, status,
    derived_from, the one arm (v1.1-mix's selected init; R's geometry, parameter count and checkpoint sizes),
    training.seeds / unit_order / plans / seed_decision, storage.phase_2_finals, the comparator, analysis and
    authorizes replaced. Every recipe field stays R's: the plan derivation compares the unit with SOB1's depth unit of
    seed 20260726, as R's own unit was, and `mix_training.plan_problems` compares it with R's unit field by field."""
    from stages.depth_margin_selection import baseline as B
    from stages.teacher_parent_initialization.relay import sha256_file as _sha
    base = json.loads(OUT.read_text())
    out = copy.deepcopy(base)
    out["schema"] = "aadistill.stage1.depth_margin_selection.training_design_mix/v1"
    out["status"] = ("APPROVED 2026-12-09 (maintainer): v1.1-mix's single-seed recovery, seed 20260726, from its "
                     "selected untrained init, and eval-set-1 in both modes; one session kind (" + MIX_KIND + ")")
    out["derived_from"] = {
        "path": rel(OUT), "sha256": _sha(OUT),
        "rule": "R's training design (its seed-20260726 plan binds it), unchanged but for ONLY schema, status, "
                "derived_from, arms, training.seeds / unit_order / plans / seed_decision, storage.phase_2_finals, "
                "comparator, analysis and authorizes"}
    rec_p = REPO / MIX_INIT_RECORD
    rec = json.loads(rec_p.read_text())
    mixd = REPO / "configs/stages/stage-1/depth_margin_selection/mix_design.json"
    arm = copy.deepcopy(base["arms"][ARM_REAL])
    arm["label"] = ("v1.1-mix: R's 16 kept teacher blocks with student layer 5 (0-based) the Alpha merge of teacher "
                    "blocks 8 and 9 (1-based) in place of block 8 alone; chosen per deletion run of R by R's response "
                    "preference margin J (mix_design.json)")
    arm["seeds"] = [MIX_SEED]
    arm["init"] = {"init_record": MIX_INIT_RECORD,
                   "model_safetensors_sha256": rec["checkpoint"]["files_sha256"]["model.safetensors"],
                   "artifact_digest": rec["checkpoint"]["artifact_digest"],
                   "num_parameters": int(rec["checkpoint"]["num_parameters"]),
                   "slots": list(rec["checkpoint"]["slots"]),
                   "mix_design": {"path": rel(mixd), "sha256": _sha(mixd)}, "selection_run": MIX_SELECTION_RUN,
                   "rule": "reused as selected and verified (mix.record_problems): never re-selected, its Alpha "
                           "statistics never recomputed, never rebuilt; never R's trained final"}
    if int(rec["checkpoint"]["num_parameters"]) != int(arm["num_parameters"]) or len(rec["checkpoint"]["slots"]) != int(
            arm["geometry"]["num_hidden_layers"]):
        raise DMSError("v1.1-mix's init is not R's geometry: its checkpoint sizes would not be R's")
    out["arms"] = {MIX_ARM: arm}
    tr = out["training"]
    tr["seeds"] = [MIX_SEED]
    tr["unit_order"] = {"arms": [MIX_ARM], "seeds": [MIX_SEED]}
    tr["plans"] = (f"logs/stages/stage-1/depth_margin_selection/plans/training_plan_{MIX_ARM}.json (depth_merge/"
                   f"plan.py --arm {MIX_ARM} --init-record {MIX_INIT_RECORD})")
    tr["seed_decision"] = {
        "decision": MIX_DECISION, "seed": MIX_SEED, "arm": MIX_ARM, "kind": MIX_KIND,
        "init": "v1.1-mix's committed untrained init record (mix.record_problems); never R's trained final",
        "recipe": "SOB1's depth unit of seed 20260726 -- the unit R's seed-20260726 plan derives from -- with only "
                  "training.changed_fields replaced (depth_merge/plan.py compares every other field); "
                  "mix_training.plan_problems compares the unit with R's own, field by field",
        "preference_pairs": "the DMS preference pairs were read by the Stage-1 selection only; nothing of them enters "
                            "the training data or the loss",
        "no_rule": "descriptive: no winner, promotion threshold, second seed or baseline replacement"}
    st = out["storage"]
    st["phase_2_finals"] = {"placement": {MIX_ARM: "relay"},
                            "_placement": "maintainer 2026-12-09: v1.1-mix's untrained init and this final are kept on "
                                          "the relay for later analysis; R's init and both finals are baseline "
                                          "anchors, never deleted"}
    cmp = B.comparator(MIX_SEED)
    out["comparator"] = {**cmp,
                         "unit": f"{ARM_REAL}-s{MIX_SEED}",
                         "reuse": "R's seed-20260726 training and evaluation, never retrained or re-evaluated: its "
                                  "final, recipe, protocol and generation files are verified "
                                  "(mix_training.control_check) and read as they are"}
    out["analysis"] = {
        "module": "depth_margin_selection/mix_training.py",
        "comparison": [f"{MIX_ARM}-s{MIX_SEED}", f"{ARM_REAL}-s{MIX_SEED}"],
        "statistic": "the static fluid formal core (570 items, 558 independence groups), both modes: the paired "
                     "per-item difference with its percentile 95% group-bootstrap interval "
                     "(single_operator_budget.analysis._paired), as every one-seed comparison of this experiment",
        "beside": "J(R) and J(v1.1-mix) on the selection's calibration pairs; the final validation CE / KD and the "
                  "training curves; each mode's capability units, terminations and context-limit hits; every item's "
                  "change (R correct / v1.1-mix wrong and the reverse)",
        "multiplicity": "no correction; every interval is descriptive",
        "no_rule": "no test, winner, promotion threshold, second seed or baseline replacement; the selection's metric "
                   "stays frozen whatever training shows"}
    out["authorizes"] = f"nothing: the {MIX_KIND} grant funds the one session"
    return out


def render_mix() -> str:
    return json.dumps(mix_doc(), indent=1) + "\n"


def main(argv=None) -> int:
    cmd = (argv or sys.argv[1:] or ["check"])[0]
    if cmd == "write-mix":
        MIX_OUT.write_text(render_mix())
        print(f"wrote {rel(MIX_OUT)}")
        return 0
    if cmd == "check-mix":
        same = MIX_OUT.is_file() and MIX_OUT.read_text() == render_mix()
        print("the v1.1-mix training design is the generated one" if same else
              "REFUSED: the v1.1-mix training design is not generated")
        return 0 if same else 1
    if cmd == "write":
        OUT.write_text(render())
        print(f"wrote {rel(OUT)}")
        return 0
    if cmd == "write-seed2":
        SEED2_OUT.write_text(render_seed2())
        print(f"wrote {rel(SEED2_OUT)}")
        return 0
    if cmd == "check-seed2":
        same = SEED2_OUT.is_file() and SEED2_OUT.read_text() == render_seed2()
        print("the seed-2 training design is the generated one" if same else
              "REFUSED: the seed-2 training design is not generated")
        return 0 if same else 1
    same = OUT.is_file() and OUT.read_text() == render()
    print("the training design is the generated one" if same else "REFUSED: the training design is not generated")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
