#!/usr/bin/env python3
"""U-FL's second training seed (maintainer decision 2026-12-20; prepared at $0, NOT granted): the original U-FL --
uniform layer selection, each deleted logical position filled by the PREVIOUS kept layer, the untrained copy
initialization, recurrence + MSE -- trained once more at seed 20260801 from the same sealed untrained init, and
evaluated in both modes, as a repeatability check of the U-FL recipe beside its sealed seed-20260726 unit.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/ufl_seed2.py \\
        {design|diff|plan|seed|quote|proposal|ready|commands|check} [--write] [--live]

* **One arm, one seed, one kind.** The arm is U-FL's own (``depth_loop_ufl_mse``); its seed-20260801 unit trains under
  a training design registered BESIDE the FL design (`depth_merge.common.EXTRA_DESIGNS`), the mechanism R's second
  seed used (2026-12-07): the FL design with ONLY the seed, the one arm, the plan path, the finals' record and archive,
  the first-seed and comparator registrations, the analysis, the single-arm execution and the authorization text
  replaced (`design_diff` lists every changed leaf with its reason). The kind ``v3_mse_ufl_train_s20260801`` trains it
  on one L40S (`depth_recurrence.launch`: ``kind_designs``), with its own grant, envelope and finals record.
* **The plan** is `depth_merge.plan.derive` under that design from U-FL's committed init record -- the same bytes, the
  same relay object, the same recurrent config and mapping -- each unit compared with SOB1's depth unit of THE SAME
  SEED (``depth_only-s20260801``). `plan_diff` compares it leaf by leaf with U-FL's frozen seed-20260726 plan: only the
  seed and what it derives (unit name, run name, output directory, data-order description, the design binding and the
  decision text) may differ; the weights, relay copy, recipe, data, loss, monitor, schedule, evaluation and execution
  must be equal.
* **What the seed does** (`seed_effects`, read from the code and the sealed pack, $0): the per-epoch order of the
  6,467 packed sequences and the validation order; nothing else is seeded. The pack, its packing and its own shuffle
  are the sealed ones; the evaluation's sampling seeds are the decoding protocol's, independent of the training seed.
* **Independence from seed 1**: the seed-2 unit's name, relay prefix, finals record, evidence and closeouts are its
  own; seed 1's completion never counts for it and no seed-1 save point, final or archive is a resume source
  (`ready_for_issue`, the issuer's pre-issue checks, and the pod driver's own plan checks).
* **Money and storage** (`quote`): one L40S under the FL round's one-arm attempt rule on the MEASURED terms of the
  three sessions of this structure and recipe; the live project position, the relay's live headroom and the dev
  box's live free space; the final archived to the dev box after its evaluation (``storage.archive``).

Nothing here grants, issues, launches or moves anything. Descriptive and exploratory: two seeds do not characterize
training randomness; no test, winner, threshold or third seed. R stays the Stage 1 depth baseline.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

ROUND = "U-FL seed 2"
LABEL = "V3-MSE-U-FL (seed 20260801)"
ARM = "depth_loop_ufl_mse"
BASE = "UFL"
SEED = 20260801
FIRST_SEED = 20260726
UNIT = f"{ARM}-s{SEED}"
FIRST_UNIT = f"{ARM}-s{FIRST_SEED}"
TARGET = f"{ARM}_s{SEED}"
KIND = "v3_mse_ufl_train_s20260801"
FIRST_KIND = "v3_mse_fl_train"
LOGS = REPO / "logs/stages/stage-1/depth_recurrence"
SOURCE_DESIGN = REPO / "configs/stages/stage-1/depth_recurrence/v3_mse_fl_training_design.json"
DESIGN = REPO / "configs/stages/stage-1/depth_recurrence/ufl_training_design_s20260801.json"
EXECUTION = REPO / "configs/stages/stage-1/depth_recurrence/execution_v3_mse_fl.json"
PLAN = LOGS / "plans" / f"training_plan_{ARM}_s{SEED}.json"
FIRST_PLAN = LOGS / "plans" / f"training_plan_{ARM}.json"
INIT_RECORD = LOGS / "inits" / BASE / "init_record.json"
FINALS = LOGS / "storage" / f"finals_{ARM}_s{SEED}.json"
FIRST_FINALS = LOGS / "storage" / f"finals_{ARM}.json"
FIRST_RUN = "v3_mse_fl_train_20261215_153450"
FIRST_EVIDENCE = LOGS / "runs" / FIRST_RUN / "evidence" / ARM / FIRST_UNIT
FL_RESULT = LOGS / "results/v3_mse_fl_result.json"
DESIGN_DIFF = LOGS / "results/ufl_s2_design_diff.json"
PLAN_DIFF = LOGS / "results/ufl_s2_plan_diff.json"
SEED_EFFECTS = LOGS / "results/ufl_s2_seed_effects.json"
QUOTE = LOGS / "results/ufl_s2_quote.json"
READINESS = LOGS / "results/ufl_s2_readiness.json"
PROPOSAL = LOGS / "plans" / f"proposal_{KIND}.json"
RELOCATION_RECORD = LOGS / "storage" / "relocation_ufl_s2.json"
#: R's two sealed seeds (depth_margin_selection): the seed-matched comparators AGENTS.md 4.3 names
DMS_LOGS = REPO / "logs/stages/stage-1/depth_margin_selection"
R_S2_RUN = "dms_train_real_s20260801_20261207_095731"
R_S2_EVIDENCE = DMS_LOGS / "runs" / R_S2_RUN / "evidence" / "depth_margin_real-s20260801"
R_S2_PLAN = DMS_LOGS / "plans" / "training_plan_depth_margin_real_s20260801.json"
R_S2_FINALS = DMS_LOGS / "storage" / "finals_depth_margin_real_s20260801.json"

DECISION = (
    "Maintainer 2026-12-20: 结束当前深度选层及前后补位规则的探索，暂不继续搜索新的保留层集合，也不为 R-FL-Next、U-FL-Next 追加 "
    "seed。下一项工作：对原版 U-FL（均匀选层、前一保留层补位、原复制初始化、循环 + MSE）进行第二个训练 seed 的重复性验证。候选为原"
    "版 depth_loop_ufl_mse；复用原版 U-FL 的保留层集合、16 个参数块、36 次逻辑执行及原来的前一保留层补位映射；使用封存的、尚未经过"
    "恢复训练的 U-FL 初始化权重，核对完整身份后复用现有物理对象。沿用既有 seed 顺序中的第二个 seed 20260801，与第一轮 20260726 分开"
    "登记；从原始初始化开始，完整执行原定 9,701 步，不从第一轮 final 或训练保存点开始。不修改已封存的 seed 1 计划、结果和证据，不重新"
    "构建相同初始化。沿用原版 U-FL 的教师及 revision、数据和数据包、packing 与截断规则、普通因果注意力、训练预算、优化器、学习率计"
    "划、精度、冻结规则、监控和评测协议；损失仍为 0.25 CE + KD + 2.5 hidden MSE，隐藏状态监督保持原来的逐逻辑位置对应。训练随机过程"
    "按原有 seed 机制运行；评测随机性继续使用既有协议，不随训练 seed 额外改变。复用现有对照结果；本次只新增原版 U-FL 的一个训练 "
    "seed，不自动扩展到 R、R-FL、V3-MSE-R、Next 或 Merge 的新训练，也不自动启动第三个 seed。付费执行在准备审核后另行授权。")


class Seed2Error(RuntimeError):
    pass


def read_json(p: Path):
    return json.loads(Path(p).read_text())


def sha256_file(p: Path) -> str:
    from stages.teacher_parent_initialization.relay import sha256_file as _s
    return _s(Path(p))


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(REPO.resolve())) if Path(p).is_absolute() else str(p)


def dumps(doc) -> str:
    return json.dumps(doc, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def pin(p: Path, root: Path = REPO) -> dict:
    return {"path": rel(p), "sha256": sha256_file(Path(root) / rel(p))}


# ---- seed 1: what is sealed and must stay as it is -------------------------------------------------------------------

#: seed 1's records this round reads and never writes: each pinned by sha256 in the design (``first_seed``); the
#: retention record alone may change by a verified relocation (`artifact_location.pinned_record_holds`)
FIRST_SEED_FILES = {"design": SOURCE_DESIGN, "plan": FIRST_PLAN, "init_record": INIT_RECORD,
                    "final": FIRST_EVIDENCE / "final.json", "savepoints": FIRST_EVIDENCE / "savepoints.json",
                    "result": FL_RESULT}


def first_seed_block(root: Path = REPO) -> dict:
    fin = read_json(Path(root) / rel(FIRST_EVIDENCE / "final.json"))
    return {"unit": FIRST_UNIT, "seed": FIRST_SEED, "kind": FIRST_KIND, "run": FIRST_RUN,
            "evidence_dir": rel(FIRST_EVIDENCE), "final_sha256": fin["files_sha256"]["model.safetensors"],
            "pins": {k: pin(p, root) for k, p in FIRST_SEED_FILES.items()},
            "finals_record": pin(FIRST_FINALS, root),
            "secured_evidence": f"~/aad-artifacts/stage1_depth_recurrence/{FIRST_RUN}/store/out/{ARM}",
            "unchanged": "its design, plan, init record, session, evidence, finals record and results stay exactly as "
                         "recorded: nothing of this round writes them (first_seed_problems re-hashes each)"}


def first_seed_problems(root: Path = REPO, d: dict | None = None) -> list[str]:
    """Why seed 1's sealed records are not the ones the design pinned (empty when every one is): each re-hashed;
    the finals record holds through a verified relocation only (`artifact_location.pinned_record_holds`)."""
    from shared import artifact_location as AL
    d = d if d is not None else read_json(Path(root) / rel(DESIGN))
    fs = d.get("first_seed") or {}
    bad = []
    for k, v in (fs.get("pins") or {}).items():
        p = Path(root) / v["path"]
        if not p.is_file() or sha256_file(p) != v["sha256"]:
            bad.append(f"seed 1's {k} {v['path']} is not the sealed bytes")
    fr = fs.get("finals_record") or {}
    fin = read_json(Path(root) / rel(FIRST_EVIDENCE / "final.json"))
    held = AL.pinned_record_holds(Path(root), fr.get("path", rel(FIRST_FINALS)), fr.get("sha256", ""),
                                  f"{FIRST_UNIT}/final", fin["files_sha256"])
    if not held.get("holds"):
        bad.append(f"seed 1's finals record {fr.get('path')}: {held.get('why') or held}")
    return bad


# ---- the design ------------------------------------------------------------------------------------------------------

def comparators(src: dict, root: Path = REPO) -> dict:
    """The sealed units the analysis reads beside the two U-FL seeds (never retrained or re-evaluated): R at both of
    its seeds (AGENTS.md 4.3: comparators are seed-matched) and V3-MSE-R at its one seed."""
    r2 = read_json(Path(root) / rel(R_S2_EVIDENCE / "final.json"))
    return {
        "u_fl_s20260726": {"unit": FIRST_UNIT, "role": "the same recipe's first seed (sealed)", "run": FIRST_RUN,
                           "result": rel(FL_RESULT), "reuse": "sealed training and evaluation, never retrained or "
                                                              "re-evaluated"},
        "r_s20260726": {**src["comparator"]["r"], "unit": "depth_margin_real-s20260726",
                        "role": "seed-matched reference at 20260726; the Stage 1 depth baseline"},
        "r_s20260801": {"baseline_id": src["comparator"]["r"].get("baseline_id"), "arm": "depth_margin_real",
                        "unit": "depth_margin_real-s20260801", "seed": SEED, "run": R_S2_RUN,
                        "evidence_dir": rel(R_S2_EVIDENCE),
                        "final_sha256": r2["files_sha256"]["model.safetensors"],
                        "finals_record": pin(R_S2_FINALS, root), "training_plan": pin(R_S2_PLAN, root),
                        "role": "seed-matched reference at 20260801 (R's sealed second seed)",
                        "reuse": "sealed training and evaluation, never retrained or re-evaluated; read from its "
                                 "committed evidence and secured store"},
        "v3_mse_r": {**src["comparator"]["v3_mse_r"], "role": "existing reference at 20260726 only (no second seed "
                                                              "exists and none is trained)"}}


def analysis_block(src: dict) -> dict:
    """The frozen analysis: what the result will report, fixed before any seed-2 generation exists."""
    return {
        "module": "depth_recurrence/ufl_seed2_result.py: written after the session, reading exactly this block (the "
                  "readers of the FL result: fl_b_result, v3_mse_result); nothing here is chosen after the result",
        "set": "eval-set-1, the 570-item static fluid formal core (558 independence groups), every registered unit of "
               "the full battery for completeness; development-exposed: not a new blind test",
        "modes": "thinking (H-T) and non-thinking (H-N), each reported on its own; never one mode alone, never a "
                 "mode-pooled figure",
        "per_seed": f"each seed's correct / 570 and accuracy per mode: {FIRST_UNIT} (sealed) and {UNIT} (this "
                    "session); both seeds always reported, never only the better one",
        "two_seed_mean": "per mode, the mean of the two seeds' accuracies (descriptive); its interval resamples the 558 "
                         "groups with BOTH seeds' results of each item together: the two evaluations of the same 570 "
                         "items are never counted as 1,140 independent items",
        "seed_difference": f"per mode {UNIT} minus {FIRST_UNIT}: the paired per-item difference with its percentile "
                           "95% group-bootstrap interval (single_operator_budget.analysis._paired) and the per-item "
                           "transitions: item sampling at the two FIXED checkpoints, not training randomness",
        "references": "seed-matched (AGENTS.md 4.3): U-FL minus R at 20260801 and at 20260726, each paired per item; "
                      "over both seeds U-FL minus R with each item's two seeds kept together and resampled together "
                      "(single_operator_budget.analysis.pair_comparison, test=False); V3-MSE-R beside the first seed "
                      "only. All existing sealed evaluations, never re-run",
        "beside": src["analysis"]["beside"] + "; per seed and mode: the fluid axes, the support units, generated "
                  "tokens, natural terminations, repetition / degeneration stops and context-limit hits (right-censored "
                  "in length; natural termination is not usable rollout), the recorded per-turn decode rates (not "
                  "task throughput)",
        "diagnostics": "the training and validation curves (the same 64 validation sequences for both seeds, in a "
                       "seed-dependent order; the state probe's two sequences may differ), the step-0 hidden-state "
                       "error and the gradient monitor are diagnostics: never a substitute for the formal evaluation, "
                       "no threshold, no stop",
        "randomness": "two seeds do not characterize training randomness: the seed difference is one draw; the "
                      "group-bootstrap intervals keep their registered meaning (item sampling at fixed checkpoints)",
        "multiplicity": src["analysis"]["multiplicity"],
        "no_rule": "descriptive repeatability check of the U-FL recipe: no test, winner, promotion threshold, third "
                   "seed or baseline replacement; R stays the Stage 1 depth baseline"}


def archive_block() -> dict:
    gib = 2 ** 30
    return {
        "rule": "the dev box keeps the seed-2 final for the long term: fetched from its verified relay record into the "
                "store, every file re-hashed against that record, the safetensors header and a tensor read back, its "
                "structure checked and its retention record rewritten (kept_on dev_box) BEFORE the relay copy goes; "
                "the relay copy is removed only after that, with no pod on the account, its tombstone first, the "
                "relay re-read and the local copy re-hashed (the relocation tool's procedure). A local copy added "
                "beside a relay copy frees nothing on the relay",
        "decision": "maintainer decision 2026-12-20, item 6: 「继续优先清理有充分依据的临时文件，并使用开发机磁盘。共享物理对象不重复"
                    "计数，迁移沿用核验和保留规则，不自动购买存储或扩大磁盘。」 The final's relay copy is removed under this "
                    "plan only once the maintainer's grant accepts it (logs/stages/stage-1/depth_recurrence/budget/"
                    "decisions.md)",
        "store": "~/aad-artifacts/stage1_depth_recurrence",
        "tool": "scripts/maintenance/consolidation/relocate_dms_option_a.py --ufl-s2-final RUN_ID [--fetch | --retire]",
        "dev_box_reserve_bytes": 2 * gib,
        "dev_box_reserve_rule": "what a fetch leaves free on the shared filesystem (the tool's reserve_bytes)",
        "objects": {"final": {
            "name": "U-FL's seed-20260801 final (fp32, 16 blocks on 36 logical layers)",
            "sealed": f"logs/stages/stage-1/depth_recurrence/runs/<run_id>/evidence/{UNIT}/final.json",
            "key": None, "product": f"{UNIT}/final", "weights": "model.safetensors", "config": "config.json",
            "retention": rel(FINALS),
            "expected": {"n_parameters": 2003851776, "dtype": "F32", "num_hidden_layers": 36},
            "fetch": "any time after the final's sealed record (runs/<run_id>/evidence/<unit>/final.json) is secured: "
                     "the local copy is a backup until the relay copy may go",
            "relay_copy_removed": "only after a closed-out training session of this kind shows THIS final evaluated "
                                  "(ufl_seed2.retire_problems -> final_evaluated): its closeout COMPLETE with nothing "
                                  "unfinished, the unit's final this model.safetensors sha256 and both modes' sets "
                                  "complete and bound to it under the granted plan"}},
        "stays_on_relay": "U-FL's untrained init (the registered object at durable/stage1_depth_margin_selection/"
                          "depth_uniform_fl/init/0e56ba04a21d7a50, shared with U-FL-Next's init record): kept, never "
                          "moved or re-uploaded by this round"}


def design_doc(root: Path = REPO) -> dict:
    """The FL training design with ONLY: schema, status, derived_from_fl, arms (U-FL's entry, its seeds 20260801),
    training.seeds / unit_order / plan / plans / seed_decision, storage (placement, finals record, archive, no
    parallel lock), first_seed, comparator, analysis, execution (one arm), not_authorized and authorizes. The recipe,
    data, loss, monitor, schedule, structure, evaluation and execution settings are the FL design's, so U-FL's."""
    src = read_json(Path(root) / rel(SOURCE_DESIGN))
    out = copy.deepcopy(src)
    out["schema"] = "aadistill.stage1.depth_recurrence.ufl_training_design_seed2/v1"
    out["status"] = ("PREPARED 2026-12-20 (UTC) at $0 (maintainer decision 2026-12-20): nothing granted, issued or run; "
                     f"the kind {KIND} awaits its own grant after the preparation's review")
    out["derived_from_fl"] = {**pin(SOURCE_DESIGN, root),
                              "rule": "every key not replaced here is the FL design's, so U-FL's seed-20260726 recipe "
                                      "(design_diff lists each replaced key and why)"}
    arm = copy.deepcopy(src["arms"][ARM])
    arm["seeds"] = [SEED]
    out["arms"] = {ARM: arm}
    tr = out["training"]
    tr["seeds"] = [SEED]
    tr["unit_order"] = {"arms": [ARM], "seeds": [SEED]}
    tr["plan"] = rel(PLAN)
    tr["plans"] = {ARM: f"{rel(PLAN)} (depth_merge/plan.py --arm {ARM} --design {rel(DESIGN)} --init-record "
                        f"{rel(INIT_RECORD)})"}
    tr["seed_decision"] = {
        "decision": DECISION, "seed": SEED, "arm": [ARM], "kind": KIND,
        "seed_order": "the second seed of the registered order [20260726, 20260801] (SOB1's depth plan :: seed_order)",
        "init": f"U-FL's committed untrained init record ({rel(INIT_RECORD)}): the same bytes and relay object as the "
                "first seed's; never the first seed's final or save points",
        "recipe": "SOB1's depth unit of seed 20260801 (depth_only-s20260801) with only training.changed_fields "
                  "replaced (depth_merge/plan.py compares every other field): the training seed decides the data "
                  "order as it did for D's and R's seed-20260801 units",
        "evaluation_seed": "the decoding protocol's own sampling seeds (nucleus_v1 :: seed_rule: base, item, turn and "
                           "sample; independent of the model, the arm and the training seed)",
        "no_rule": "descriptive: no winner, promotion threshold, third seed or baseline replacement"}
    st = out["storage"]
    st["phase_2_finals"] = {"placement": {ARM: "relay"},
                            "_placement": "the seed-2 final is put on the relay by the session (its durability), then "
                                          "archived to the dev box after its evaluation (storage.archive); U-FL's init "
                                          "and seed-1 final, both FL inits, R's init and finals and V3-MSE-R's final "
                                          "are KEPT (never deleted, moved or overwritten by this round)"}
    st["finals_record"] = rel(FINALS)
    st["archive"] = archive_block()
    st.pop("parallel", None)
    out["first_seed"] = first_seed_block(root)
    out["comparator"] = comparators(src, root)
    out["analysis"] = analysis_block(src)
    out["execution"] = {"mode": "one arm, one session, one NVIDIA L40S (V3-MSE-R's and U-FL-Merge's single-arm "
                                "chain); no pair, no shared GPU",
                        "settings": {"path": rel(EXECUTION), "rule": "U-FL's execution-only options, unchanged"}}
    out["not_authorized"] = ["the training session until its own grant", "eval-set-1 before the training",
                             "a third seed", "a second seed of R-FL-Next, U-FL-Next, U-FL-Merge, R-FL or V3-MSE-R",
                             "new training of R, R-FL, V3-MSE-R, Next or Merge", "a new kept-layer search",
                             "rebuilding U-FL's init", "resuming from the first seed's final or save points",
                             "retraining or re-evaluating any sealed unit", "a cap raise or top-up",
                             "a network volume or HF storage purchase", "deleting or moving a protected weight"]
    out["authorizes"] = f"nothing: a {KIND} grant would fund the one training session"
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


#: every key of the FL design this design may change, with why (design_diff refuses any other)
ALLOWED = {
    "schema": "this design's own schema",
    "status": "this design's own status",
    "derived_from_fl": "names the design it is derived from",
    "arms": "U-FL's entry alone (R-FL is not this round's); inside it only the seeds (ARM_ALLOWED)",
    "training.seeds": "the second seed of the registered order, 20260801",
    "training.unit_order": "the one arm at the one seed",
    "training.plan": "the plan this design names (session.kind_plan reads it)",
    "training.plans": "the arm's seed-2 plan path and command",
    "training.seed_decision": "the maintainer's 2026-12-20 decision: the seed, the arm, the kind",
    "storage.phase_2_finals": "the seed-2 final's placement during the session",
    "storage.finals_record": "the seed-2 final's own retention record (seed 1's stays as it is)",
    "storage.archive": "the seed-2 final archived to the dev box after its evaluation",
    "storage.parallel": "one arm: no shared relay lock",
    "first_seed": "seed 1's sealed records, pinned (never written)",
    "comparator": "the first seed and the seed-matched references (R at both seeds; V3-MSE-R at 20260726), reused",
    "analysis": "the frozen two-seed analysis",
    "execution": "one arm, one session",
    "not_authorized": "this round's exclusions",
    "authorizes": "the kind of this round",
}
#: the arm entry's leaves that may differ from U-FL's FL entry
ARM_ALLOWED = ("seeds",)


def _flat(o, prefix: str = "") -> dict:
    from stages.depth_recurrence import v3_mse_fl as FL
    return FL._flat(o, prefix)


def design_diff(root: Path = REPO) -> dict:
    """Field by field: this design against the FL design (every changed leaf under an ALLOWED key with its reason), and
    the arm's entry against U-FL's (every changed leaf named, each under ARM_ALLOWED)."""
    src = read_json(Path(root) / rel(SOURCE_DESIGN))
    new = design_doc(root)
    a, b = _flat(src), _flat(new)
    changed = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))

    def key_of(path: str) -> str | None:
        return next((k for k in sorted(ALLOWED, key=len, reverse=True) if path == k or path.startswith(k + ".")), None)
    rows = [{"field": f, "fl": a.get(f, "<absent>"), "this": b.get(f, "<absent>"), "allowed_by": key_of(f),
             "why": ALLOWED.get(key_of(f) or "")} for f in changed if not f.startswith("arms.")]
    sa, na = _flat(src["arms"][ARM]), _flat(new["arms"][ARM])
    arm_rows = [{"field": f, "u_fl_seed1": sa.get(f, "<absent>"), "this": na.get(f, "<absent>")}
                for f in sorted(set(sa) | set(na)) if sa.get(f, "<absent>") != na.get(f, "<absent>")]
    arm_outside = [r["field"] for r in arm_rows if not any(r["field"] == k or r["field"].startswith(k + ".")
                                                           for k in ARM_ALLOWED)]
    dropped_arms = sorted(set(src["arms"]) - set(new["arms"]))
    return {"schema": "aadistill.stage1.depth_recurrence.ufl_s2_design_diff/v1",
            "fl_design": pin(SOURCE_DESIGN, root), "design": rel(DESIGN),
            "changed": rows, "outside_allowed": [r["field"] for r in rows if r["allowed_by"] is None],
            "arm_against_u_fl_seed1": arm_rows, "arm_fields_allowed": list(ARM_ALLOWED),
            "arm_outside_allowed": arm_outside, "arms_dropped": dropped_arms, "allowed": ALLOWED,
            "rule": "the science may change only by the training seed; the run identities, plan path, finals record "
                    "and archive, comparators, analysis and the single-arm execution are bookkeeping; the structure, "
                    "init, recipe, data, steps, loss, monitor, evaluation and execution settings are U-FL's leaf for "
                    "leaf"}


# ---- the plan ---------------------------------------------------------------------------------------------------------

#: why each plan leaf may differ from U-FL's frozen seed-20260726 plan; every other leaf is compared and must be equal
PLAN_REASONS = {
    "training_design": "the plan names the registered extra design it was derived under (path and sha256)",
    "design_sha256": "this design's own bytes (the FL design with the seed's bookkeeping replaced)",
    "unit_order": "the seed's unit name",
    "derivation_checks": "the derivation's checks name the seed's unit and SOB1's depth unit of the same seed "
                         "(depth_only-s20260801), with the same declared fields differing",
    "seed_decision": "the maintainer's 2026-12-20 decision (seed 20260801, this kind)",
    "units.0.unit": "the seed's unit name",
    "units.0.seed": "THE TRAINING SEED: 20260801 (the scientific change)",
    "units.0.config.seed": "THE TRAINING SEED: 20260801 (the scientific change)",
    "units.0.config.run_name": "derived from the unit name",
    "units.0.config.out_dir": "derived from the unit name (where the unit writes on the pod)",
    "units.0.effective_schedule.data_order": "the description of the seed's data order (seed x 1,000,003 + epoch)",
}
PLAN_ALLOWED = tuple(PLAN_REASONS)
#: leaves that MUST equal seed 1's (named so a regression in a reason above cannot widen them): the same weights,
#: relay object and init record, the same structure and recipe, the same data and pack, the same evaluation
PLAN_EQUAL = ("init_record", "units.0.initialization", "units.0.config.lineage", "units.0.config.loss",
              "units.0.config.optim", "units.0.config.schedule", "units.0.config.batch", "units.0.config.data_dir",
              "units.0.config.packing", "units.0.config.block_len", "units.0.config.groups", "units.0.config.rung",
              "units.0.config.val_blocks", "units.0.config.intervals", "units.0.config.trainable_patterns",
              "units.0.config.dtype", "units.0.config.autocast_bf16", "units.0.config.gradient_checkpointing",
              "units.0.config.teacher", "units.0.config.stage", "units.0.config.student_path",
              "units.0.config.tokenizer_source", "units.0.config.tokenizer_sha256", "units.0.config.checkpoint",
              "units.0.config.gradient_monitor", "units.0.config.state_probe", "units.0.data", "units.0.bytes",
              "units.0.arm", "evaluation_protocol", "checkpoint_policy", "execution", "engine_validation",
              "seed_order", "relay_prefix_root", "pod_root", "units_dir", "durability", "arm", "study_id",
              "derived_from", "seed_policy", "authorizes")


def plan(root: Path = REPO) -> dict:
    """The seed-2 plan (`depth_merge.plan.derive`) from U-FL's committed init record, under this design."""
    from stages.depth_merge import plan as PL
    return PL.derive(ARM, Path(root) / rel(INIT_RECORD), root, design=rel(DESIGN))


def plan_diff(doc: dict, root: Path = REPO) -> dict:
    """The seed-2 plan against U-FL's frozen seed-1 plan, leaf by leaf: every changed leaf under PLAN_ALLOWED with its
    reason, every PLAN_EQUAL subtree equal, and the unit's config differing from seed 1's in the seed alone (and the
    two names derived from the unit)."""
    from stages.teacher_parent_initialization.plan import differences
    src = read_json(Path(root) / rel(FIRST_PLAN))
    a, b = _flat(src), _flat(doc)
    changed = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))

    def key(f):
        return next((k for k in PLAN_ALLOWED if f == k or f.startswith(k + ".")), None)
    rows = [{"leaf": f, "seed_1": a.get(f, "<absent>"), "seed_2": b.get(f, "<absent>"), "allowed_by": key(f),
             "reason": PLAN_REASONS.get(key(f)) if key(f) else "NOT ALLOWED"} for f in changed]
    equal_broken = [f for f in changed if any(f == k or f.startswith(k + ".") for k in PLAN_EQUAL)]
    cfg = differences(src["units"][0]["config"], doc["units"][0]["config"])
    return {"against": pin(FIRST_PLAN, root), "leaves_compared": len(set(a) | set(b)), "changed": changed,
            "outside_allowed": [f for f in changed if key(f) is None], "must_be_equal": list(PLAN_EQUAL),
            "equal_broken": equal_broken, "unit_config_differences": cfg,
            "unit_config_outside_seed": [x for x in cfg if x not in ("seed", "run_name", "out_dir")],
            "rows": rows}


def plan_problems(root: Path = REPO) -> list[str]:
    from stages.depth_merge import plan as PL
    try:
        doc = plan(root)
    except Exception as exc:  # noqa: BLE001
        return [f"the seed-2 plan does not derive: {exc}"]
    p = Path(root) / rel(PLAN)
    bad = [] if p.is_file() and p.read_text() == PL.render(doc) else [f"{rel(PLAN)} is not the derivation"]
    d = plan_diff(doc, root)
    bad += [f"plan leaf {f} differs from seed 1's outside the declared fields" for f in d["outside_allowed"]]
    bad += [f"plan leaf {f} must equal seed 1's" for f in d["equal_broken"]]
    bad += [f"the unit's config differs from seed 1's in {f}" for f in d["unit_config_outside_seed"]]
    return bad


def write_plan(root: Path = REPO) -> dict:
    from stages.depth_merge import plan as PL
    doc = plan(root)
    d = plan_diff(doc, root)
    if d["outside_allowed"] or d["equal_broken"] or d["unit_config_outside_seed"]:
        raise Seed2Error(f"{d['outside_allowed']} {d['equal_broken']} {d['unit_config_outside_seed']}")
    (Path(root) / rel(PLAN)).write_text(PL.render(doc))
    out = {"schema": "aadistill.stage1.depth_recurrence.ufl_s2_plan_diff/v1", "plan": pin(PLAN, root), **d,
           "rule": "the seed-2 plan against U-FL's frozen seed-20260726 plan, leaf by leaf (a leaf absent on one side "
                   "compared as '<absent>'): only the training seed and what it derives differ; the weights, relay "
                   "object, recipe, data, loss, monitor, schedule, evaluation and execution settings are equal"}
    (Path(root) / rel(PLAN_DIFF)).write_text(dumps(out))
    return out


# ---- what the training seed controls ($0: the trainer's code and the sealed pack) -------------------------------------

def _ladder_dir(doc: dict) -> Path:
    return REPO / doc["units"][0]["config"]["data_dir"]


def seed_effects(root: Path = REPO) -> dict:
    """What the seed changes and what it does not, read from the trainer (`aadistill.training.train`), the sealed pack
    and the two plans: the data order (the same 6,467 packed sequences per epoch, in another order), the one packed
    sequence the last step reads from a fourth epoch, the validation order (the same 64 sequences; the state probe
    reads the first two), and the evaluation's sampling seeds (the decoding protocol's, not the training seed's)."""
    import hashlib

    import numpy as np
    from aadistill.training import train as T
    from stages.teacher_parent_initialization.plan import differences
    p1, p2 = read_json(Path(root) / rel(FIRST_PLAN)), read_json(Path(root) / rel(PLAN))
    u1, u2 = p1["units"][0], p2["units"][0]
    sob1 = read_json(Path(root) / "logs/stages/stage-1/single_operator_budget/plans/training_plan_depth_only.json")
    s1, s2 = (next(u for u in sob1["units"] if int(u["seed"]) == s) for s in (FIRST_SEED, SEED))
    eff = u1["effective_schedule"]
    n, steps, bps = int(eff["packed_sequences"]), int(u1["config"]["schedule"]["total_steps"]), int(eff["batch_size"])
    nval = int(u1["config"]["val_blocks"])
    pack = _ladder_dir(p1)
    blocks = pack / "blocks.npz"
    sha = hashlib.sha256(blocks.read_bytes()).hexdigest()
    z = np.load(blocks)
    ce = z["ce_mask"][:n].sum(axis=1)
    out_seeds = {}
    for seed in (FIRST_SEED, SEED):
        perms = [T.epoch_permutation(n, seed, e) for e in range(4)]
        consumed = T.stream_block_indices(n, seed, 0, steps * bps)
        counts = np.bincount(np.asarray(consumed), minlength=n)
        extra = [int(i) for i in np.nonzero(counts == 4)[0]]
        val = T.epoch_permutation(nval, seed + 777, 0)
        out_seeds[str(seed)] = {
            "first_step_sequences": [int(x) for x in consumed[:bps]],
            "last_step_sequences": [int(x) for x in consumed[-bps:]],
            "epoch_starts": {str(e): [int(x) for x in perms[e][:4]] for e in range(4)},
            "sequences_read": len(consumed), "each_sequence_read": {str(k): int(v) for k, v in
                                                                    zip(*np.unique(counts, return_counts=True))},
            "read_four_times": extra,
            "supervised_token_exposure": int((counts * ce).sum()),
            "validation_order_first": [int(x) for x in val[:4]],
            "state_probe_validation_sequences": [int(x) for x in val[:int(u1["config"]["state_probe"]["blocks"])]]}
    a, b = out_seeds[str(FIRST_SEED)], out_seeds[str(SEED)]
    same_pos = sum(int(x == y) for x, y in zip(T.stream_block_indices(n, FIRST_SEED, 0, steps * bps),
                                                T.stream_block_indices(n, SEED, 0, steps * bps)))
    dec = read_json(REPO / p1["evaluation_protocol"]["decoding"])
    return {
        "schema": "aadistill.stage1.depth_recurrence.ufl_s2_seed_effects/v1", "computed_utc": utc(),
        "plans": {"seed_1": pin(FIRST_PLAN, root), "seed_2": pin(PLAN, root)},
        "sob1_seed_units_differ_in": differences(s1, s2),
        "seed_2_unit_config_differs_in": differences(u1["config"], u2["config"]),
        "pack": {"data_dir": u1["config"]["data_dir"], "blocks_npz_sha256": sha,
                 "plan_binds": u1["data"]["files_sha256"]["blocks.npz"], "bound": sha == u1["data"]["files_sha256"]["blocks.npz"],
                 "same_data_both_seeds": u1["data"] == u2["data"],
                 "packing_spec": u1["data"]["packing_spec"],
                 "rule": "the pack is sealed and the same file for both seeds: which turns share a packed sequence, "
                         "their truncation and their prefix restarts are fixed by the pack's own build (packing_spec, "
                         "shuffle_seed 20261106), never by the training seed"},
        "data_order": {
            "rule": eff["data_order"].replace(str(FIRST_SEED), "<seed>"),
            "code": "aadistill.training.train.epoch_permutation / stream_block_indices: block order is a pure function "
                    "of (n_blocks, seed); a run's position is step x batch size",
            "packed_sequences": n, "optimizer_steps": steps, "batch_size": bps,
            "sequences_read": steps * bps, "full_epochs": (steps * bps) // n, "extra_sequences": (steps * bps) % n,
            "positions_reading_the_same_sequence": same_pos,
            "per_seed": out_seeds,
            "exposure_difference": b["supervised_token_exposure"] - a["supervised_token_exposure"],
            "plan_exposure_figure": eff["supervised_token_exposure"],
            "reading": "both seeds read every packed sequence three times (three full epochs) and ONE more sequence "
                       "from a fourth epoch's permutation (9,701 steps x 2 = 3 x 6,467 + 1); which one is the seed's, so "
                       "the supervised-token exposure differs by that one sequence's supervised tokens; the plan's "
                       "figure counts the three full epochs"},
        "validation": {"sequences": nval, "evaluated_each_time": int(u1["config"]["intervals"]["eval_blocks"]),
                       "every_steps": int(u1["config"]["intervals"]["eval_every"]),
                       "rule": "the trainer orders the validation sequences by epoch_permutation(n, seed + 777, 0); all "
                               "64 are evaluated at every node, so both seeds' validation losses are over the same "
                               "sequences (order only); the state probe reads the FIRST two in that order, so its "
                               "sequences may differ between seeds (diagnostic only)"},
        "gradient_monitor": {
            "batches": u1["config"]["gradient_monitor"]["batches"],
            "same_both_seeds": u1["config"]["gradient_monitor"] == u2["config"]["gradient_monitor"],
            "is_the_seeds_training_batch": {
                str(seed): {b["name"]: [int(x) for x in T.stream_block_indices(n, seed, int(b["name"].rsplit("_", 1)[1])
                                                                                 * bps, bps)] == b["block_indices"]
                            for b in u1["config"]["gradient_monitor"]["batches"]}
                for seed in (FIRST_SEED, SEED)},
            "rule": "fixed packed-sequence indices in the config (v3_mse_design.json: seed 20260726's stream at steps 0 "
                    "and 4,850): the monitor reads the same sequences in both seeds, so its readings stay comparable "
                    "across seeds; under seed 20260801 they are not the batches the trainer takes at those steps "
                    "(a diagnostic's meaning, declared; the monitor is read-only and changes no update)"},
        "nothing_else": {"global_rng": "the trainer seeds no global RNG (no torch.manual_seed, random.seed or "
                                       "numpy seed in aadistill.training or the drivers); its only generator is "
                                       "epoch_permutation's own",
                         "dropout": "attention_dropout 0.0 (recurrent_config_ufl.json); no dropout module trains",
                         "lora": "none (lora.py's generator is unused)",
                         "gpu": "kernel-level floating-point nondeterminism is not controlled by any seed (as for "
                                "seed 1)"},
        "evaluation": {"decoding": p1["evaluation_protocol"]["decoding"], "seed_rule": dec["seed_rule"],
                       "same_protocol_both_seeds": p1["evaluation_protocol"] == p2["evaluation_protocol"],
                       "rule": "each sample's sampling seed is the protocol's (base, item, turn, sample), independent "
                               "of the training seed: both seeds' evaluations draw with the same per-item seeds"}}


# ---- the quote --------------------------------------------------------------------------------------------------------

GPU = "NVIDIA L40S"
PRICE_BOUND = 1.11                     #: the secure L40S ceiling of V3-MSE-R, the FL round, U-FL-Merge and FL-Next
TEARDOWN_RESERVE_USD = 1.0
CONTAINER_DISK_GB = 150                #: every single-arm session of this chain (V3-MSE-R, U-FL-Merge)
GIB = 2 ** 30
DEV_BOX_RESERVE_BYTES = 2 * GIB
#: the three MEASURED sessions of this structure (16 blocks on 36 logical layers) and recipe
MEASURED_SESSIONS = {
    "u_fl_merge": ("ufl_merge_train_20261218_114503", "depth_loop_ufl_merge_mse-s20260726", None),
    "u_fl_seed1": (FIRST_RUN, FIRST_UNIT, ARM),
    "v3_mse_r": ("v3_mse_train_20261212_122313", "depth_loop_real_mse-s20260726", None)}
PARTS = ("setup", "engine_check", "setup_to_train_start", "training", "final_durable", "evaluation_thinking",
         "evaluation_non_thinking", "session_end", "save_point_copy_max", "final_copy")


def measured(root: Path = REPO) -> dict:
    """Each measured session's parts (minutes) from its driver markers, records and closeout: U-FL-Merge (U-FL's
    schedule, one L40S), U-FL's own first seed (its arm of the FL pair: two trainers on one two-GPU pod) and V3-MSE-R
    (one L40S); and per part the largest of the three, which the attempt rule takes."""
    from stages.depth_recurrence import fl_quote as FQ
    out = {}
    for k, (run, unit, arm) in MEASURED_SESSIONS.items():
        d = Path(root) / rel(LOGS) / "runs" / run
        ms = FQ.markers(d / "evidence/driver.status")
        created = FQ.read(d / "runtime/session.json")["start"]["start_epoch"]
        pre = f"ARM_{arm}=" if arm else ""

        def at(m):
            return FQ.at(ms, pre + m)
        ev = d / "evidence" / arm / unit if arm else d / "evidence" / unit
        sp, fin = FQ.read(ev / "savepoints.json"), FQ.read(ev / "final.json")
        money = FQ.read(d / "closeout/outcome.json")["money"]
        m = {"setup": (FQ.at(ms, "SETUP_DONE") - created) / 60,
             "engine_check": (at("ENGINE_CHECK_PASSED") - at("ENGINE_CHECK_START")) / 60,
             "setup_to_train_start": (at(f"TRAIN_START:{unit}") - FQ.at(ms, "SETUP_DONE")) / 60,
             "training": (at(f"TRAINED:{unit}") - at(f"TRAIN_START:{unit}")) / 60,
             "final_durable": (at(f"FINAL_DURABLE:{unit}") - at(f"TRAINED:{unit}")) / 60,
             "evaluation_thinking": (at(f"EVAL_DONE:{unit}:H-T") - at(f"EVAL_START:{unit}:H-T")) / 60,
             "evaluation_non_thinking": (at(f"EVAL_DONE:{unit}:H-N") - at(f"EVAL_START:{unit}:H-N")) / 60,
             "session_end": (FQ.at(ms, "ALL_DONE") - at(f"UNIT_DONE:{unit}")) / 60,
             "save_point_copy_max": max(float(r["upload_seconds"]) + float(r["verify_seconds"]) for r in sp) / 60,
             "final_copy": (float(fin["upload_seconds"]) + float(fin["verify_seconds"])) / 60}
        out[k] = {"run": run, "unit": unit, "single_arm": arm is None, **{x: round(v, 2) for x, v in m.items()},
                  "elapsed_minutes": float(money["elapsed_minutes"]), "price_per_hour": float(money["price_per_hour"]),
                  "all_in_usd": float(money["all_in_usd"])}
    largest = {x: max(v[x] for v in out.values()) for x in PARTS}
    return {"sessions": out, "largest": largest,
            "rule": "per part the largest of the three sessions (U-FL's own thinking evaluation, 86.4 min, is the "
                    "longest: the model's generation decides it)"}


def terms(price: float = PRICE_BOUND, root: Path = REPO) -> dict:
    """The one-arm attempt rule, the driver minutes and the cap: the FL round's one-arm rule (`fl_quote.attempt_rules`,
    `driver_minutes_for`: 1.5 x the measured setup-to-train-start and evaluations, the init fetch, the closeout, the
    training window at 1.15 x the measured step time) on the largest measured parts, priced by the launcher's own
    arithmetic for this kind on one L40S and 150 GB; the expected cost from U-FL-Merge's measured single-arm session
    with U-FL's own (longer) evaluations."""
    from shared.study_engineering import DISK_USD_PER_GB_MONTH
    from stages.depth_merge import attempt_budget as AB
    from stages.depth_merge import session as S
    from stages.depth_recurrence import fl_quote as FQ
    from stages.depth_recurrence import launch as L
    m = measured(root)
    _pair, rule = FQ.attempt_rules(m["largest"], price)
    rule["measured_in"] = {k: v["run"] for k, v in m["sessions"].items()}
    rule["basis"] = ("measured: per part the largest of U-FL-Merge's single-arm session, U-FL's first-seed arm and "
                     "V3-MSE-R's single-arm session (setup-to-train-start, step time with validations, monitor nodes "
                     "and save points, both evaluations, the final's copy); assumed: 40 s per monitor node, 30 min for "
                     "the init's fetch, 10 min closeout")
    one = FQ.driver_minutes_for(rule, training_bound=FQ.TRAINING_BOUND)
    at = S.launcher_pricing(L.VARIANT, L.Authorization, KIND, ARM, price)
    p = at(one["driver_minutes"])
    cap = float(p["all_in"]["all_in_usd"])
    plan_doc = read_json(Path(root) / rel(PLAN))
    window = AB.session_window(hard_terminate_minutes=p["plan"].hard_terminate_minutes,
                               before_driver_minutes=p["before_driver_minutes"], plan=plan_doc)
    first = AB.attempt_terms(rule, driver_minutes=one["driver_minutes"], state=AB.resume_state(None, plan_doc),
                             session=window)
    uf, us = m["sessions"]["u_fl_merge"], m["sessions"]["u_fl_seed1"]
    exp_min = round(uf["elapsed_minutes"] + (us["evaluation_thinking"] - uf["evaluation_thinking"])
                    + (us["evaluation_non_thinking"] - uf["evaluation_non_thinking"]), 1)
    rate = price + CONTAINER_DISK_GB * DISK_USD_PER_GB_MONTH / (24 * 30.4375)
    return {"kind": KIND, "gpus": 1, "price_per_hour": price, "measured": m, "attempt_rule": rule, "driver": one,
            "driver_minutes": one["driver_minutes"], "unit_deadline_hours": one["unit_deadline_hours"],
            "first_attempt": first,
            "launcher": {"setup_minutes": p["launch"].setup_minutes,
                         "contingency_fraction": p["launch"].contingency_fraction, "disk_gb": p["launch"].disk_gb,
                         "expected_minutes": round(p["plan"].expected_minutes, 2),
                         "soft_stop_minutes": round(p["plan"].soft_stop_minutes, 2),
                         "hard_terminate_minutes": round(p["plan"].hard_terminate_minutes, 2), "all_in": p["all_in"],
                         "before_driver_minutes": p["before_driver_minutes"]},
            "cap_usd": cap, "ceiling_usd": cap, "teardown_reserve_usd": TEARDOWN_RESERVE_USD,
            "expected_minutes": exp_min, "expected_usd": round(exp_min / 60 * rate, 2),
            "expected_rule": (f"U-FL-Merge's measured {uf['elapsed_minutes']:.1f} billed minutes (the same schedule, "
                              "recipe and single-arm flow) with its evaluations replaced by U-FL's own first-seed "
                              f"evaluations ({us['evaluation_thinking']:.1f} + {us['evaluation_non_thinking']:.1f} min), "
                              f"at the price bound ${price:.2f}/h plus {CONTAINER_DISK_GB} GB of Container Disk"),
            "actual_beside": {k: {"elapsed_minutes": v["elapsed_minutes"], "all_in_usd": v["all_in_usd"],
                                  "price_per_hour": v["price_per_hour"]} for k, v in m["sessions"].items()},
            "resume": "a later attempt (a resume from this kind's own archive) is judged afresh at issue by the same "
                      "rule (depth_merge.attempt_budget): its cap is what the ceiling leaves after every earlier "
                      "attempt's actual spend; its driver minutes and deadline are recomputed from its legal resume "
                      "position (this unit's last verified save point, or its durable final with the evaluation "
                      "modes still open) and the training and evaluation still to do; it is issued only when the "
                      "rule finds that work feasible inside what is left"}


def live_position() -> dict:
    from shared import project_position as PP
    snap = PP._mg().provider_snapshot()
    p = PP.position(snapshot=snap)
    return {k: p.get(k) for k in ("fetched_utc", "provider_billed_usd", "committed_usd", "project_cap_usd",
                                  "project_remaining_usd", "balance_usd", "account_pods", "account_volumes",
                                  "spend_per_hour")}


def records_position(root: Path = REPO) -> dict:
    """The records basis (`derive_budget`): what the committed records have spent against the project cap. Not the
    headroom: the provider's committed figure decides funding."""
    cur = read_json(Path(root) / "logs/state/current.json")["budget"]
    return {k: cur.get(k) for k in ("authorized_cap_usd", "records_cumulative_spend_usd",
                                    "records_remaining_under_cap_usd")}


def fl_next_grant_left(root: Path = REPO) -> dict:
    """FL-Next's grant: what its ceiling leaves (it funds nothing here: a grant's envelope counts its own kind)."""
    from shared import study_engineering as SE
    from stages.depth_recurrence import launch as L
    g = read_json(Path(root) / rel(LOGS / "budget/approvals/dmr1_v3_mse_fl_next_train_grant.json"))
    env = SE.envelope(L.STUDY, g, Path(root), "v3_mse_fl_next_train")
    return {"kind": "v3_mse_fl_next_train", "ceiling_usd": env["ceiling_usd"], "spent_usd": env["spent_usd"],
            "remaining_usd": env["remaining_usd"],
            "rule": "not transferred: this kind is funded only by its own grant (the maintainer, 2026-12-20: FL-Next "
                    "剩余额度不自动转为本次新实验的授权)"}


def funding(t: dict, pos: dict | None) -> dict:
    need = round(float(t["ceiling_usd"]) + TEARDOWN_RESERVE_USD, 4)
    rem = None if pos is None else pos.get("project_remaining_usd")
    bal = None if pos is None else pos.get("balance_usd")
    cap = None if pos is None else pos.get("project_cap_usd")
    short_cap = None if rem is None else round(max(0.0, need - float(rem)), 4)
    short_bal = None if bal is None else round(max(0.0, need - float(bal)), 4)
    exp_short_bal = None if bal is None else round(max(0.0, float(t["expected_usd"]) + TEARDOWN_RESERVE_USD
                                                      - float(bal)), 4)

    def up5(x):
        import math
        return None if x is None else (0 if x <= 0 else int(5 * math.ceil(x / 5.0)))
    return {"need_usd": need, "need_rule": "the kind's ceiling (one attempt's cap) plus its $1.00 teardown reserve, "
                                           "against the project cap's remainder and the provider balance "
                                           "(SE.funding_problems: both must hold at issue)",
            "project_cap_usd": cap, "project_remaining_usd": rem, "balance_usd": bal,
            "project_fits": None if rem is None else need <= float(rem),
            "balance_fits": None if bal is None else need <= float(bal),
            "shortfall_project_cap_usd": short_cap, "shortfall_balance_usd": short_bal,
            "shortfall_balance_at_expected_usd": exp_short_bal,
            "proposed": {"project_cap_raise_usd": up5(short_cap),
                         "project_cap_to_usd": None if cap is None or short_cap is None else
                         round(float(cap) + (up5(short_cap) or 0), 2),
                         "top_up_usd": up5(short_bal),
                         "rule": "each shortfall rounded UP to the next $5 (ceilings round up); nothing raised or "
                                 "topped up here: the maintainer decides"}}


def storage(plan_doc: dict, relay_live: dict | None, dev_box: dict | None, root: Path = REPO) -> dict:
    """Where the session's bytes sit: the relay (the init already held -- the shared registered object -- and the
    rotation's peak, `session.training_relay_need`, the launch gate's own computation) and the dev box (the session's
    evidence, then the final's archive), against the live headroom and free space."""
    from stages.depth_merge import session as S
    from stages.depth_recurrence import launch as L
    need = S.training_relay_need(ARM, plan_doc, {})
    final_bytes = int(need["admission_sizes"]["final_fp32"])
    archive_bytes = int(need["archive_bytes"])
    rec = read_json(Path(root) / rel(INIT_RECORD))
    init_bytes = sum(int(v) for v in rec["relay"]["init"]["bytes"].values())

    def g(x):
        return None if x is None else round(x / GIB, 3)
    head = (relay_live or {}).get("headroom_bytes")
    used = (relay_live or {}).get("used_bytes")
    relay = {"live": relay_live, "init_held_bytes": init_bytes,
             "init": {"prefix": rec["relay"]["init"]["prefix"], "verified": rec["relay"]["init"].get("verified"),
                      "shared_with": "U-FL-Next's init record (FL-Next): the same physical object, counted once and "
                                     "already inside the live reading",
                      "adds_bytes": 0},
             "training_need": {k: v for k, v in need.items() if k != "trace"},
             "need_gib": g(need["need_bytes"]), "headroom_gib": g(head),
             "fits": None if head is None else head >= int(need["need_bytes"]),
             "rotation_peak_slack_gib": None if head is None else g(head - int(need["need_bytes"])),
             "increment_peak_bytes": int(need["peak_bytes"]), "increment_peak_gib": g(int(need["peak_bytes"])),
             "after_session_holds_gib": g(final_bytes + archive_bytes),
             "after_archive_holds_gib": g(archive_bytes),
             "used_after_archive_gib": None if used is None else g(used + archive_bytes),
             "rule": "the launch gate's own need (session.training_relay_need: the two-copy rotation's peak -- two save "
                     "points while the next is handed off -- or the final beside one save point, the closeout archive "
                     "and the registered margin, each object at formula + allowance); the init is already on the "
                     "relay and adds nothing; after the session the final (until archived) and the closeout archive "
                     "stay; every launch re-asks the live headroom"}
    ev_gib = S.evidence_bound_gib(KIND, L.VARIANT)
    steps = [{"stage": "training session", "adds_bytes": int(ev_gib * GIB),
              "what": "the session's evidence (generations, records), pulled at every poll; the save points never "
                      "leave the relay"},
             {"stage": "final archive", "adds_bytes": final_bytes,
              "what": "the seed-2 final fetched from the relay and verified (relocate_dms_option_a.py --ufl-s2-final); "
                      "its relay copy removed only after the evaluation is closed out"}]
    run = 0
    for s in steps:
        run += s["adds_bytes"]
        s.update(cumulative_bytes=run, cumulative_gib=g(run))
    free = (dev_box or {}).get("free_bytes")
    dev = {"live": dev_box, "stages": steps, "peak_bytes": run, "peak_gib": g(run),
           "reserve_bytes": DEV_BOX_RESERVE_BYTES, "free_after_peak_gib": None if free is None else g(free - run),
           "fits": None if free is None else free - run >= DEV_BOX_RESERVE_BYTES,
           "evidence_bound_gib": ev_gib,
           "rule": "the peak is the sum of the stages (nothing of the round leaves the dev box), against the live free "
                   "space, the 2 GiB reserve kept free; the filesystem is shared with another project"}
    return {"relay": relay, "dev_box": dev,
            "container_disk_gb": {"proposed": CONTAINER_DISK_GB,
                                  "rule": "V3-MSE-R's and U-FL-Merge's single-arm 150 GB (the teacher, the init, one "
                                          "local save point and the next, the fp32 final and its evaluation package); "
                                          "both sessions ran on it without a disk error"},
            "no_purchase": "no network volume, no HF storage purchase, no disk enlarged (maintainer 2026-12-20)"}


def live_l40s() -> dict:
    from stages.depth_recurrence import ufl_merge as UM
    return UM.live_l40s()


def quote(live: bool = False, root: Path = REPO) -> dict:
    """The session's money, storage and funding: live readings with ``live`` (read-only: the provider's billing and
    balance, the relay's quota bisection, the dev box's df, the GPU listing), else the last recorded quote's."""
    pos, relay, dev, l40s = None, None, None, None
    if live:
        from stages.depth_merge import storage as ST
        pos, relay, dev, l40s = live_position(), ST.live(), ST.dev_box_live(), live_l40s()
    elif (Path(root) / rel(QUOTE)).is_file():
        prev = read_json(Path(root) / rel(QUOTE))
        pos, relay, dev, l40s = (prev["position"], prev["storage"]["relay"]["live"], prev["storage"]["dev_box"]["live"],
                                 prev.get("l40s_live"))
    t = terms(PRICE_BOUND, root)
    plan_doc = read_json(Path(root) / rel(PLAN))
    return {"schema": "aadistill.stage1.depth_recurrence.ufl_s2_quote/v1", "recorded_utc": utc(),
            "position": pos, "records_basis": records_position(root), "l40s_live": l40s,
            "price_ceiling_per_hour": PRICE_BOUND, "terms": t, "funding": funding(t, pos),
            "fl_next_grant": fl_next_grant_left(root),
            "storage": storage(plan_doc, relay, dev, root),
            "estimates": ["the 40 s monitor nodes, the 30 min init fetch and the 10 min closeout (the FL rule's)",
                          "the seed-2 model's own generation lengths are unknown until its evaluation: the expected "
                          "time takes U-FL's first seed's, the bound 1.5 x the largest measured evaluation"],
            "authorizes": "nothing"}


def proposal(q: dict, root: Path = REPO) -> dict:
    """The kind's proposal (`plans/proposal_<kind>.json`, the launcher's dry-run grant): its ceiling, per-session cap
    and reserve, the attempt rule, the funding position. A proposal authorizes nothing."""
    t, pos = q["terms"], q["position"]
    rs, ds = q["storage"]["relay"], q["storage"]["dev_box"]
    return {"schema": "aadistill.dmr1.proposal/v1", "study": "DMR1-R", "status": "proposed",
            "recorded_utc": ((pos or {}).get("fetched_utc") or utc())[:10], "kind": KIND,
            "design_sha256": sha256_file(Path(root) / rel(DESIGN)), "plan": pin(PLAN, root),
            "scope": f"{LABEL}: U-FL's second training seed ({ARM}, seed {SEED}, 9,701 steps, U-FL's recipe: 0.25 CE + "
                     "KD + 2.5 hidden MSE, the read-only gradient monitor) from U-FL's sealed untrained init, its own "
                     "engine validation and eval-set-1 in both modes, in ONE session; U-FL's seed 20260726 and R's "
                     "two seeds reused as sealed results",
            "gpus": {GPU: q["price_ceiling_per_hour"]}, "gpu_count_max": 1,
            "ceiling_usd": t["ceiling_usd"], "per_session_hard_cap_usd": t["cap_usd"],
            "teardown_reserve_usd": TEARDOWN_RESERVE_USD,
            "kinds": {KIND: {"per_arm": {ARM: {"driver_minutes": t["driver_minutes"], "expected_usd": t["expected_usd"],
                                               "per_session_hard_cap_usd": t["cap_usd"],
                                               "unit_deadline_hours": t["unit_deadline_hours"],
                                               "attempt_rule": t["attempt_rule"]}}}},
            "hardware": f"one {GPU}, secure cloud, at most ${q['price_ceiling_per_hour']}/h, any datacenter, "
                        f"{CONTAINER_DISK_GB} GB container disk, no network volume; an A100 only after a reported, "
                        "measured L40S out-of-memory",
            "terms": t, "fits": q["funding"], "project_cumulative_cap_usd": (pos or {}).get("project_cap_usd"),
            "position_at_proposal": pos,
            "storage": {"relay_need_gib": rs["need_gib"], "relay_headroom_gib": rs["headroom_gib"],
                        "relay_rotation_peak_slack_gib": rs["rotation_peak_slack_gib"],
                        "dev_box_peak_gib": ds["peak_gib"], "dev_box_free_after_peak_gib": ds["free_after_peak_gib"],
                        "closeout": "the final fetched to the dev box and verified, its relay copy removed after the "
                                    "evaluation is closed out (storage.archive; the maintainer's acceptance); the "
                                    "init stays on the relay; the save points by the existing rotation"},
            "money_rules": {"own_envelope": "its own grant; the envelope counts only this kind's runs; no other "
                                            "grant's remainder (FL-Next's included) funds anything here",
                            "cumulative": "every attempt of the kind inside the one ceiling: a resume restores the "
                                          "relay's last verified save point of THIS unit",
                            "per_attempt": "every later attempt's driver minutes and training deadline recomputed at "
                                           "issue from the cap available then (attempt_rule; "
                                           "depth_merge.attempt_budget)",
                            "teardown_reserve": "$1.00, held outside the ceiling, never issued"},
            "decision": "PENDING", "granted_by": "nobody",
            "authorizes": "nothing: a proposal; the maintainer's grant decides"}


# ---- the session's records of this kind: done, resume, archive -------------------------------------------------------

def closeouts(root: Path = REPO) -> list[tuple[str, dict]]:
    """Every closeout record of THIS kind: (the run id its directory names, the record). A closeout of any other kind
    -- seed 1's v3_mse_fl_train above all -- is never read here."""
    return [(p.parent.parent.name, read_json(p)) for p in
            sorted((Path(root) / rel(LOGS) / "runs").glob(f"{KIND}_*/closeout/session_completion.json"))]


def unit_done(root: Path = REPO) -> str | None:
    """The run id of this kind's session whose closeout found the seed-2 unit complete, or None. Seed 1's sessions
    are of another kind and name another unit: they never make the seed-2 unit done."""
    for rid, doc in closeouts(root):
        fin = ((doc.get("session") or {}).get("finals") or {}).get(UNIT) or {}
        if (doc.get("kind"), doc.get("arm"), doc.get("status"), doc.get("unfinished")) == (KIND, ARM, "COMPLETE", {}) \
                and fin.get("model_safetensors_sha256") and not fin.get("problems"):
            return rid
    return None


def granted_plan(run_id: str, root: Path = REPO) -> dict | None:
    p = Path(root) / rel(LOGS) / "runs" / run_id / "governance" / "authorization.json"
    c = (read_json(p).get("stage_conditions") or {}) if p.is_file() else {}
    return {"plan": c["plan"], "plan_sha256": c["plan_sha256"]} if c.get("plan") and c.get("plan_sha256") else None


def evaluated_problems(doc: dict, run_id: str, final_sha256: str, plan_ref: dict, root: Path = REPO) -> list[str]:
    """Why one closeout record does not show THIS final evaluated (U-FL-Merge's rule, `ufl_merge.evaluated_problems`,
    for this kind and unit): COMPLETE with nothing unfinished, the unit's final this sha256 without problems, each
    mode's set complete and bound to this unit, mode and weights, and its grant the same plan."""
    bad = []
    if (doc.get("run_id"), doc.get("kind"), doc.get("arm")) != (run_id, KIND, ARM):
        bad.append(f"the record is {doc.get('run_id')} / {doc.get('kind')} / {doc.get('arm')}, not {run_id}'s "
                   f"{KIND} / {ARM}")
    if doc.get("status") != "COMPLETE" or doc.get("unfinished"):
        bad.append(f"status {doc.get('status')}, unfinished {sorted(doc.get('unfinished') or {})}")
    ses = doc.get("session") or {}
    if ses.get("arm") != ARM or ses.get("complete") is not True:
        bad.append("its completion check is not this arm's, complete")
    fin = (ses.get("finals") or {}).get(UNIT) or {}
    if fin.get("problems") or fin.get("model_safetensors_sha256") != final_sha256:
        bad.append(f"its {UNIT} final is {str(fin.get('model_safetensors_sha256'))[:16]} "
                   f"(problems {fin.get('problems')}), not {final_sha256[:16]}")
    for m in read_json(Path(root) / rel(DESIGN))["evaluation"]["protocol"]["modes"]:
        st = (ses.get("sets") or {}).get(f"{TARGET}/{m}") or {}
        b = st.get("binding") or {}
        got = (b.get("unit"), b.get("mode"), (b.get("weights_sha256") or {}).get("model.safetensors"))
        if st.get("complete") is not True or got != (UNIT, m, final_sha256):
            bad.append(f"{m}: complete={st.get('complete')}, bound to {got[0]} / {got[1]} / {str(got[2])[:16]}")
    if granted_plan(run_id, root) != plan_ref:
        bad.append(f"its grant's training plan {granted_plan(run_id, root)} is not the final's {plan_ref}")
    return bad


def final_evaluated(producer_run: str, final_sha256: str, root: Path = REPO) -> tuple[str | None, dict]:
    plan_ref = granted_plan(producer_run, root)
    if plan_ref is None:
        return None, {producer_run: ["no grant record with its training plan (governance/authorization.json)"]}
    why = {}
    for rid, doc in closeouts(root):
        bad = evaluated_problems(doc, rid, final_sha256, plan_ref, root)
        if not bad:
            return rid, {}
        why[rid] = bad
    return None, why


def archive_object(run_id: str, root: Path = REPO) -> dict:
    """The seed-2 final as a relocation object (`relocate_dms_option_a.py --ufl-s2-final RUN_ID`): every fact from
    the design's archive plan, the weights' sha256 and the producer from the session's sealed ``final.json``."""
    ar = read_json(Path(root) / rel(DESIGN))["storage"]["archive"]
    o = dict(ar["objects"]["final"])
    if not str(run_id).startswith(f"{KIND}_"):
        raise Seed2Error(f"{run_id} is not a {KIND} session: only this kind's final is archived here")
    o["sealed"] = o["sealed"].replace("<run_id>", run_id)
    p = Path(root) / o["sealed"]
    if not p.is_file():
        raise Seed2Error(f"no {o['sealed']}: the seed-2 final does not exist yet")
    rec = read_json(p)
    sha = rec["files_sha256"][o["weights"]]
    o.update(store=ar["store"], sha256_prefix=sha[:8], producer_run=run_id, experiment=f"depth_recurrence ({ROUND})",
             results=o["sealed"], record=rel(RELOCATION_RECORD), tombstone_prefix="relay_ufl_s2_final",
             decision=ar["decision"], reason=f"relocation to the dev box ({ROUND}'s archive plan): {ar['rule']}",
             final_sha256=sha)
    return o


def retire_problems(run_id: str, root: Path = REPO) -> list[str]:
    """Why the seed-2 final's relay copy must stay (empty: it may go, the tool's own checks still to pass): until a
    closed-out session of this kind shows THIS final evaluated in both modes under its plan; and until the maintainer's
    grant decision accepts the archive plan."""
    o = archive_object(run_id, root)
    done, why = final_evaluated(run_id, o["final_sha256"], root)
    bad = [] if done else [f"no {KIND} session closed out {UNIT}'s final {o['final_sha256'][:16]} evaluated in both "
                           "modes under its training plan: a resume attempt reads it from the relay until then",
                           *(f"{r}: {'; '.join(b)}" for r, b in sorted(why.items()))]
    from stages.depth_recurrence import launch as L
    gp = Path(root) / L.VARIANT.grant_path(KIND)
    if not gp.is_file():
        bad.append(f"no {KIND} grant: the archive plan's relay removal is accepted with the grant")
    return bad


# ---- the pre-issue checks (the issuer runs them: launch.VARIANT.issue_checks) -----------------------------------------

def resume_problems(resume: str | None, root: Path = REPO, logs: Path | None = None) -> list[str]:
    """Why ``resume`` is not a legal resume source for the seed-2 unit (empty for a fresh start or a legal one): its
    record must be one ``stage-resume`` staged for a session of THIS kind, of this arm, under the seed-2 plan, holding
    the seed-2 unit's evidence and no other unit's. A seed-1 archive (kind v3_mse_fl_train, its plan, its unit) is
    never one: seed 1's save points and final are not this unit's."""
    from stages.depth_merge import attempt_budget as AB
    if not resume:
        return []
    base = Path(logs) if logs is not None else Path(root) / rel(LOGS)
    try:
        p = AB.resume_record_path(base, resume)
    except ValueError as exc:
        return [str(exc)]
    if not p.is_file():
        return [f"--resume-from {resume}: no resume record at {p} (stage-resume --kind {KIND} records one)"]
    rec = read_json(p)
    bad = []
    if rec.get("archive") != resume:
        bad.append(f"the record names {rec.get('archive')}, not {resume}")
    if not str(rec.get("staged_for_run") or "").startswith(f"{KIND}_"):
        bad.append(f"the record was staged for {rec.get('staged_for_run')}, not a {KIND} session")
    src = str(rec.get("source_evidence") or "")
    if FIRST_RUN in src or f"/{FIRST_KIND}_" in src:
        bad.append(f"the archive's evidence is seed 1's session ({src}): not a source for {UNIT}")
    if rec.get("arm") != ARM:
        bad.append(f"the archive is {rec.get('arm')}'s evidence, not {ARM}'s")
    units = (rec.get("state") or {}).get("units") or {}
    if set(units) != {UNIT}:
        bad.append(f"the record's state names units {sorted(units)}, not [{UNIT}]")
    return bad + archive_manifest_problems(rec, root)


def archive_manifest_problems(rec: dict, root: Path = REPO) -> list[str]:
    """The manifest INSIDE the staged archive (`session.resume_manifest`, what the pod reads after the takeover): the
    archive ``stage-resume`` left beside its source evidence (``<source>/<archive file>``) at the record's sha256,
    naming this arm and binding the seed-2 plan by sha256. A manifest with no arm or no plan (staged without
    ``--arm``) refuses: the pod would skip its plan check (`train_driver.resume_manifest_problems`)."""
    import tarfile
    path, sha = str(rec.get("archive_path") or ""), str(rec.get("archive_sha256") or "")
    tgz = Path(str(rec.get("source_evidence") or "")).expanduser() / Path(path).name
    if not path or not tgz.is_file():
        return [f"the staged archive {tgz} is not on the dev box: its manifest cannot be read"]
    if sha256_file(tgz) != sha:
        return [f"{tgz} is not the archive the record names (sha256 {sha[:12]})"]
    try:
        with tarfile.open(tgz) as t:
            m = json.loads(t.extractfile("resume_manifest.json").read())
    except (KeyError, AttributeError, tarfile.TarError, ValueError) as exc:
        return [f"{tgz} holds no readable resume_manifest.json ({exc})"]
    bad = []
    if m.get("arm") != ARM:
        bad.append(f"the archive's manifest names arm {m.get('arm')}, not {ARM} (stage-resume --arm {ARM})")
    mp = m.get("plan") or {}
    if mp.get("sha256") != sha256_file(Path(root) / rel(PLAN)):
        bad.append(f"the archive's manifest binds plan {mp.get('path')} ({str(mp.get('sha256'))[:12]}), not the "
                   f"seed-2 plan {rel(PLAN)}")
    return bad


def readiness(request: dict | None = None, root: Path = REPO, *, live: dict | None = None) -> dict:
    """THIS attempt's pre-issue checks, each a reading with its problems:

    1. ``design``: the design is the generated one, its diff inside the allowed keys, the arm differing by its seeds;
    2. ``plan``: the committed seed-2 plan is the derivation under the design, its diff from seed 1's inside the
       declared leaves, binding the seed-2 design and naming the seed-2 unit alone;
    3. ``first_seed``: seed 1's design, plan, init record, final, save points, result and finals record are the sealed
       bytes (never written by this round);
    4. ``init``: the plan's init record is U-FL's, the same bytes, relay object and model as seed 1's plan's;
    5. ``not_done``: no closeout of THIS kind found the seed-2 unit complete (seed 1's of another kind never counts);
    6. ``resume``: a fresh start, or a resume record of this kind's own session under the seed-2 plan
       (`resume_problems`);
    7. ``account``: no pod and no network volume on the account (the issuer's live position);
    8. ``dev_box``: the session's evidence and the final's archive leave 2 GiB free (live df)."""
    request = request or {}
    live = live or {}
    out: dict = {}
    dd = design_diff(root)
    out["design"] = design_problems(root) + [f"design leaf {f} outside the allowed keys" for f in dd["outside_allowed"]] \
        + [f"arm leaf {f} outside the allowed keys" for f in dd["arm_outside_allowed"]]
    pp = plan_problems(root)
    p = Path(root) / rel(PLAN)
    if p.is_file():
        doc = read_json(p)
        td = doc.get("training_design") or {}
        if td.get("path") != rel(DESIGN) or td.get("sha256") != sha256_file(Path(root) / rel(DESIGN)):
            pp.append(f"the plan binds {td} , not {rel(DESIGN)} at its current bytes")
        if doc.get("unit_order") != [UNIT] or [int(u["seed"]) for u in doc["units"]] != [SEED]:
            pp.append(f"the plan's units {doc.get('unit_order')} are not [{UNIT}]")
    out["plan"] = pp
    out["first_seed"] = first_seed_problems(root)
    ib = []
    if p.is_file():
        s1, s2 = read_json(Path(root) / rel(FIRST_PLAN)), read_json(p)
        if s1["init_record"] != s2["init_record"]:
            ib.append(f"the seed-2 plan's init record {s2['init_record']} is not seed 1's {s1['init_record']}")
        if s1["units"][0]["initialization"] != s2["units"][0]["initialization"]:
            ib.append("the seed-2 unit's initialization (relay object, config, mapping) is not seed 1's")
        rec = read_json(Path(root) / rel(INIT_RECORD))
        if rec.get("status") != "COMPLETE" or not rec["relay"]["init"].get("verified"):
            ib.append(f"{rel(INIT_RECORD)} is not COMPLETE with a verified relay copy")
    out["init"] = ib
    done = unit_done(root)
    out["not_done"] = [] if done is None else [f"{done} closed the seed-2 unit out COMPLETE: no further attempt"]
    out["resume"] = resume_problems(request.get("resume"), root)
    pos = request.get("position") or live.get("position") or {}
    acc = []

    def count(x) -> int:
        #: the live position lists the resources (`project_position.position`); a count is accepted too
        return len(x) if isinstance(x, (list, tuple)) else int(x or 0)
    if pos:
        if count(pos.get("account_pods")):
            acc.append(f"the account holds pod(s) {pos.get('account_pods')}: reconcile before any session")
        if count(pos.get("account_volumes")):
            acc.append(f"the account holds network volume(s) {pos.get('account_volumes')}")
    else:
        acc.append("no live position read")
    out["account"] = acc
    dev = live.get("dev_box")
    if dev is None and live.get("read_dev_box", True):
        from stages.depth_merge import storage as ST
        dev = ST.dev_box_live()
    ds = storage(read_json(p) if p.is_file() else {}, None, dev, root)["dev_box"] if p.is_file() else None
    out["dev_box"] = [] if ds and ds["fits"] else [f"the dev box would keep {ds and ds['free_after_peak_gib']} GiB "
                                                   "after the evidence and the final's archive: less than 2 GiB"]
    problems = [f"{k}: {x}" for k, v in out.items() for x in v]
    return {"schema": "aadistill.stage1.depth_recurrence.ufl_s2_readiness/v1", "kind": KIND, "arm": ARM,
            "checked_utc": utc(), "ok": not problems, "problems": problems, "checks": out,
            "readings": {"unit_done_by": done, "resume": request.get("resume"),
                         "hard_cap_usd": request.get("hard_cap_usd"),
                         "position": {k: pos.get(k) for k in ("fetched_utc", "project_cap_usd",
                                                              "project_remaining_usd", "balance_usd",
                                                              "account_pods", "account_volumes")} if pos else None,
                         "dev_box_free_gib": (dev or {}).get("free_gib")}}


def ready_for_issue(arm: str | None = None, request: dict | None = None, root: Path = REPO) -> dict:
    """The issuer's hook (`launch.VARIANT.issue_checks`): this attempt's readiness from the issuer's own readings."""
    if arm not in (None, ARM):
        return {"ok": False, "problems": [f"{KIND} trains {ARM} alone, not {arm}"], "checks": {}, "readings": {}}
    return readiness(request or {}, root)


# ---- the commands -----------------------------------------------------------------------------------------------------

ENV = {"PYTHONPATH": "src:scripts:scripts/stages/stage-1"}
PY = ".venv/bin/python"
LAUNCHER = "scripts/stages/stage-1/depth_recurrence/launch.py"
RELOCATE = "scripts/maintenance/consolidation/relocate_dms_option_a.py"
CREATE_ATTEMPTS = 144                 #: 12 h of capacity retries at 300 s, U-FL-Merge's and FL-Next's window
CREATE_RETRY_SECONDS = 300


def commands(run_id: str = f"{KIND}_<UTC>", session_commit: str = "<SESSION_COMMIT>", *,
             expected_usd: float | str = "<EXPECTED>", hard_cap_usd: float | str = "<CAP>",
             project_cap_usd: float | str = "<PROJECT_CAP>", scr: str | None = None,
             archive: str = "<ARCHIVE@SHA256>", prev_scr: str = "<PREVIOUS_SCR>") -> dict:
    """Each step's argv, in order; the placeholders are filled at the step from the grant and the live quote."""
    scr = scr or f"~/aad-artifacts/stage1_depth_recurrence/{run_id}"
    c8 = session_commit[:8] if not session_commit.startswith("<") else "<C8>"
    launch = ["launch", "--kind", KIND, "--run-id", run_id, "--session-commit", session_commit,
              "--bundle", f"aad_autoinit_{c8}.bundle", "--scr", scr, "--max-price", f"{PRICE_BOUND:.2f}",
              "--disk-gb", str(CONTAINER_DISK_GB), "--create-attempts", str(CREATE_ATTEMPTS),
              "--create-retry-seconds", str(CREATE_RETRY_SECONDS)]
    issue = ["issue", "--kind", KIND, "--run-id", run_id, "--expected-usd", str(expected_usd),
             "--hard-cap-usd", str(hard_cap_usd)]
    me = "scripts/stages/stage-1/depth_recurrence/ufl_seed2.py"
    return {
        "1_quote": {"script": me, "argv": ["quote", "--live", "--write"],
                    "note": "the live position, relay headroom and dev-box free space; the proposal is rewritten only "
                            "while no grant exists"},
        "2_grant": {"script": LAUNCHER,
                    "argv": ["grant", "--kind", KIND, "--decision", "<the maintainer's decision, quoted>",
                             "--granted-by", "maintainer", "--project-cap-usd", str(project_cap_usd)],
                    "note": "--project-cap-usd only when the decision raises the cap (after a top-up has arrived)"},
        "3_readiness": {"script": me, "argv": ["ready", "--live", "--write"]},
        "4_dry_runs": {"script": LAUNCHER,
                       "argv": [issue + ["--dry-run", "--out", "<SCRATCH>/auth.json"],
                                [x if x != scr else "<SCRATCH>/scr" for x in launch]
                                + ["--dry-run", "--authorization", "<SCRATCH>/auth.json"]],
                       "note": "a dry-run artifact goes outside the run directory; a launch --dry-run needs a FRESH "
                               "out path"},
        "5_issue": {"script": LAUNCHER, "argv": issue,
                    "note": "the issuer runs the readiness again (issue_checks) and writes governance/readiness.json"},
        "6_session_commit": {"shell": f"git add -A logs/stages/stage-1/depth_recurrence/runs/{run_id} && git commit "
                                      f"&& git push origin HEAD:research/reasoning-inheritance"},
        "7_bundle": {"python": "from stages.phase_c1 import bundle as B; B.stage_bundle(Path('.'), SESSION_COMMIT, "
                               f"workdir=Path('{scr}/bundle_stage'))"},
        "8_launch": {"script": LAUNCHER, "argv": launch, "stdin": "/dev/null",
                     "note": "in a uniquely named tmux session; the watchdog starts with the pod id"},
        "9_closeout": {"script": LAUNCHER, "argv": ["closeout", "--kind", KIND, "--run-id", run_id, "--scr", scr]},
        "10_archive": {"script": RELOCATE,
                       "argv": [["--ufl-s2-final", run_id], ["--ufl-s2-final", run_id, "--fetch"],
                                ["--ufl-s2-final", run_id, "--retire"]],
                       "gate": "retire_problems (a closed-out session shows THIS final evaluated in both modes, the "
                               "grant) and the tool's own: no pod, the dev-box copy re-hashed, the tombstone first"},
        "resume": {"script": LAUNCHER,
                   "argv": [["stage-resume", "--kind", KIND, "--arm", ARM, "--run-id", run_id, "--from", prev_scr],
                            ["issue", "--kind", KIND, "--resume-from", archive, "--run-id", run_id,
                             "--expected-usd", str(expected_usd), "--hard-cap-usd", str(hard_cap_usd)]],
                   "readiness": {"script": me, "argv": ["ready", "--live", "--resume-from", archive,
                                                        "--hard-cap-usd", str(hard_cap_usd)]},
                   "note": "only from an earlier session of THIS kind (resume_problems); --arm binds the archive's "
                           "manifest to the arm and the seed-2 plan (without it the manifest names neither and the "
                           "pod skips the plan check); the launch then takes --resume-from with the same archive; "
                           "the cap is what the ceiling leaves"},
        "shell": {"export": ENV, "python": PY,
                  "preamble": [f"export PYTHONPATH={ENV['PYTHONPATH']}", f"PY={PY}"]}}


# ---- the whole preparation's check ------------------------------------------------------------------------------------

def check(root: Path = REPO) -> dict:
    bad = first_seed_problems(root) + design_problems(root)
    d = design_diff(root)
    bad += [f"design leaf {f} outside the allowed keys" for f in d["outside_allowed"]]
    bad += [f"arm leaf {f} outside the allowed keys" for f in d["arm_outside_allowed"]]
    bad += plan_problems(root)
    return {"ok": not bad, "problems": bad}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("design", "diff", "plan", "seed", "quote", "proposal", "ready", "commands",
                                    "check"))
    ap.add_argument("--hard-cap-usd", type=float, default=None)
    ap.add_argument("--resume-from", default=None)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args(argv)
    w = a.write
    if a.cmd == "design":
        if w:
            write_design()
        print(design_problems())
    elif a.cmd == "diff":
        doc = design_diff()
        if w:
            (REPO / rel(DESIGN_DIFF)).write_text(dumps(doc))
        print(json.dumps({"changed": len(doc["changed"]), "outside_allowed": doc["outside_allowed"],
                          "arm_outside_allowed": doc["arm_outside_allowed"]}, indent=1))
    elif a.cmd == "plan":
        if w:
            d = write_plan()
            print(json.dumps({"changed": d["changed"], "unit_config_differences": d["unit_config_differences"]},
                             indent=1))
        else:
            print(plan_problems())
    elif a.cmd == "seed":
        doc = seed_effects()
        if w:
            (REPO / rel(SEED_EFFECTS)).write_text(dumps(doc))
        dd = doc["data_order"]
        print(json.dumps({"same_pack": doc["pack"]["same_data_both_seeds"], "pack_bound": doc["pack"]["bound"],
                          "sob1": doc["sob1_seed_units_differ_in"], "config": doc["seed_2_unit_config_differs_in"],
                          "same_positions": dd["positions_reading_the_same_sequence"],
                          "exposure_difference": dd["exposure_difference"],
                          "first_steps": {s: v["first_step_sequences"] for s, v in dd["per_seed"].items()}}, indent=1))
    elif a.cmd in ("quote", "proposal"):
        q = quote(live=a.live)
        if w:
            (REPO / rel(QUOTE)).write_text(dumps(q))
            from stages.depth_recurrence import launch as L
            if not (REPO / L.VARIANT.grant_path(KIND)).is_file():      #: a granted proposal is never rewritten
                (REPO / rel(PROPOSAL)).write_text(dumps(proposal(q)))
        t, f, s = q["terms"], q["funding"], q["storage"]
        print(json.dumps({"expected_usd": t["expected_usd"], "cap_usd": t["cap_usd"],
                          "driver_minutes": t["driver_minutes"], "unit_deadline_hours": t["unit_deadline_hours"],
                          "first_attempt_feasible": t["first_attempt"]["feasible"], "funding": f,
                          "relay": {k: s["relay"][k] for k in ("need_gib", "headroom_gib", "fits",
                                                               "rotation_peak_slack_gib")},
                          "dev_box": {k: s["dev_box"][k] for k in ("peak_gib", "free_after_peak_gib", "fits")}},
                         indent=1, default=str))
    elif a.cmd == "ready":
        req = {k: x for k, x in (("hard_cap_usd", a.hard_cap_usd), ("resume", a.resume_from)) if x is not None}
        if a.live:
            req["position"] = live_position()
        r = readiness(req)
        if w:
            (REPO / rel(READINESS)).write_text(dumps(r))
        print(json.dumps({k: r[k] for k in ("ok", "problems", "readings")}, indent=1, ensure_ascii=False))
        return 0 if r["ok"] else 1
    elif a.cmd == "commands":
        print(json.dumps(commands(), indent=1))
    elif a.cmd == "check":
        r = check()
        print(json.dumps(r, indent=1))
        return 0 if r["ok"] else 1
    return 0


if __name__ == "__main__":
    #: run as the package's module, so every identity a reader computes names the module as the pod's driver does
    from stages.depth_recurrence import ufl_seed2 as _package
    raise SystemExit(_package.main())
