"""Storage option A for depth_margin_selection: move two kept relay objects to the dev box. $0 GPU.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/maintenance/consolidation/relocate_dms_option_a.py            # dry run: live checks, the plan
        ... --fetch      # each object into the dev box's store, every file re-hashed on the disk, read back, registered
        ... --retire     # after --fetch, with no pod on the account: re-hashed again, tombstone FIRST, relay copy
                         # removed, confirmed absent, the local copy re-hashed once more
        ... --dms-final ARM RUN_ID [--fetch | --retire]   # one DMS training final, the same procedure
        ... --ufl-merge init [--fetch | --retire]          # U-FL-Merge's init / final (its design's archive plan):
        ... --ufl-merge final RUN_ID [--fetch | --retire]  # --retire of the init after the unit is closed out, of the
                                                           # final after a closed-out session evaluated THAT final
        ... --fl-next-final ARM [--fetch | --retire]       # R-FL's or U-FL's final (FL-Next's relay room, maintainer
                                                           # brief 2026-12-19): --fetch only while the dev-box plan
                                                           # keeps 2 GiB after every later write; --retire only after
                                                           # the pair kind's grant and U-FL-Merge's COMPLETE closeout
        ... --ufl-s2-final RUN_ID [--fetch | --retire]     # U-FL's seed-20260801 final (its design's archive plan,
                                                           # maintainer 2026-12-20): --retire only after a closed-out
                                                           # session of its kind evaluated THAT final, and the grant

The maintainer's brief of 2026-12-04 (eighth round, storage option A) authorizes exactly this: the V2-D final
(b5d60710..., DMR1 variant 2) and the v1-new training-pre init (1d556a8d..., DMR1 arm depth_merge_split) move from the
relay to the dev box, in order: download -> full manifest and hashes -> location and retention registered -> migration
record and tombstone -> relay copy deleted -> re-checked. Every weight byte stays kept: only where it is kept changes.
Nothing else is touched (`relocate_relay_finals.py`'s procedure, for these two objects).

Each object's manifest is its sealed record (committed evidence): every file at its relay prefix by sha256, the pointer
excepted. `--retire` refuses while a pod exists: the relay's permanent LFS deletion rewrites the repository's history,
which a session committing to the same repository must not race.

The same brief: 「每个新的 DMS final 在会话完成后转到开发机并保留」 -- ``--dms-final`` applies the identical
procedure to one arm's final from its training session's sealed record (``runs/<run>/evidence/<unit>/final.json``),
registered in ``logs/stages/stage-1/depth_margin_selection/storage/finals_<arm>.json``.

Records: the object's retention record (the V2-D final's existing ``finals_depth_loop_kept.json`` entry; a new one of
the same schema for the v1-new init) becomes a dev-box entry with ``relocated``; the project's tombstones get one entry
per relay copy; ``logs/stages/stage-1/depth_margin_selection/storage/relocation_option_a.json`` records each step.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

GIB = 2 ** 30
DECISION = ("maintainer brief 2026-12-04 (eighth round, review of 442147a3), storage option A: 「将 V2-D final "
            "b5d60710… 从 relay 迁到开发机；将 v1-new 初始化 1d556a8d… 从 relay 迁到开发机……迁移必须依次完成：下载 → "
            "核对完整清单与哈希 → 更新位置和保留登记 → 写迁移记录及 tombstone → 删除 relay 副本 → 复查。全部权重字节继续保留。」")
RECORD = REPO / "logs/stages/stage-1/depth_margin_selection/storage/relocation_option_a.json"
TOMBSTONES = REPO / "logs/maintenance/inventories/checkpoint_tombstones.json"
#: what the disk keeps free after each fetch: a training session's evidence bound and the shared disk's margin
SHARED_DISK_MARGIN = 2 * GIB
OBJECTS = {
    "v2d_final": {
        "name": "V2-D final (DMR1 variant 2, arm depth_loop_kept, seed 20260726; fp32, 16 blocks)",
        "sealed": "logs/stages/stage-1/depth_recurrence/runs/dmr1_loop_train_20261129_142639/evidence/"
                  "depth_loop_kept-s20260726/final.json", "key": None,
        "retention": "logs/stages/stage-1/depth_recurrence/storage/finals_depth_loop_kept.json",
        "product": "depth_loop_kept-s20260726/final", "store": "~/aad-artifacts/stage1_depth_recurrence",
        "weights": "model.safetensors", "config": "config.json", "sha256_prefix": "b5d60710",
        "producer_run": "dmr1_loop_train_20261129_142639", "experiment": "DMR1 V2 (depth_recurrence)",
        "results": "logs/stages/stage-1/depth_recurrence/results/recurrence_seed20260726.json"},
    "v1new_init": {
        "name": "v1-new training-pre init (DMR1 arm depth_merge_split; V2-M's base; bf16, 18 blocks)",
        "sealed": "logs/stages/stage-1/depth_merge/runs/dmr1_split_build_20261128_171251/evidence/depth_merge_split/"
                  "records/relay.json", "key": "init",
        "retention": "logs/stages/stage-1/depth_merge/storage/init_depth_merge_split.json",
        "product": "depth_merge_split/init", "store": "~/aad-artifacts/stage1_depth_merge",
        "weights": "init/model.safetensors", "config": "init/config.json", "sha256_prefix": "1d556a8d",
        "producer_run": "dmr1_split_build_20261128_171251", "experiment": "DMR1 v1-new (depth_merge_split)",
        "results": "logs/stages/stage-1/depth_merge/results/split_seed20260726.json"},
}


DMS_DECISION = ("maintainer brief 2026-12-04 (eighth round), storage option A: 「每个新的 DMS final 在会话完成后转到开发机"
                "并保留……下载 → 核对完整清单与哈希 → 更新位置和保留登记 → 写迁移记录及 tombstone → 删除 relay 副本 → 复查。"
                "全部权重字节继续保留。」")
DMS_SEED = 20260726


def dms_final(arm: str, run_id: str) -> dict:
    """One DMS arm's trained final as a relocation object: its sealed record names the bytes (the brief names no hash
    in advance, so the prefix is the sealed record's own and the check is that the record is the verified one)."""
    from stages.depth_margin_selection.common import ARMS
    if arm not in ARMS:
        raise SystemExit(f"{arm!r} is not a DMS arm ({ARMS})")
    unit = f"{arm}-s{DMS_SEED}"
    sealed = f"logs/stages/stage-1/depth_margin_selection/runs/{run_id}/evidence/{unit}/final.json"
    rec = json.loads((REPO / sealed).read_text())
    return {"name": f"DMS {arm} final (seed {DMS_SEED}; fp32, 16 layers)", "sealed": sealed, "key": None,
            "retention": f"logs/stages/stage-1/depth_margin_selection/storage/finals_{arm}.json",
            "product": f"{unit}/final", "store": "~/aad-artifacts/stage1_depth_margin_selection",
            "weights": "model.safetensors", "config": "config.json",
            "sha256_prefix": rec["files_sha256"]["model.safetensors"][:8], "producer_run": run_id,
            "experiment": "depth_margin_selection (DMS)", "decision": DMS_DECISION,
            "results": f"logs/stages/stage-1/depth_margin_selection/runs/{run_id}/evidence/{unit}"}


#: depth_residual_selection (maintainer 2026-12-04, third brief): D's old init relocated relay -> dev box after
#: depth_margin_selection closes out and the uv cache is cleared; kept (not retired), its identity unchanged
DRS_DECISION = ("maintainer brief 2026-12-04 (third round of depth_residual_selection, review of d1ce6c28): 「为补足训练期间"
                "的 relay 峰值空间，批准在 DMS 全部完成并收尾后，迁移 D 的旧初始化，即 model.safetensors 哈希以 76c8ca19… 开头的 "
                "SOB1 depth-only 初始化……这是迁移并保留权重，不退役 D 初始化这个逻辑产物。」")
D_INIT = {
    "name": "D's init (SOB1 depth_only training-pre init; bf16, 16 teacher blocks)",
    "sealed": "logs/stages/stage-1/single_operator_budget/runs/sob1_phase1_20261119_194259/evidence/depth_only/"
              "init_record.json", "key": "relay.init",
    "retention": "logs/stages/stage-1/single_operator_budget/storage/init_depth_only.json",
    "product": "depth_only/init", "store": "~/aad-artifacts/stage1_single_operator_budget",
    "weights": "init/model.safetensors", "config": "init/config.json", "sha256_prefix": "76c8ca19",
    "producer_run": "sob1_phase1_20261119_194259", "experiment": "SOB1 (single_operator_budget): D's init",
    "results": "logs/stages/stage-1/single_operator_budget/runs/sob1_phase1_20261119_194259/evidence/depth_only/"
               "init_record.json",
    "decision": DRS_DECISION,
    "record": "logs/stages/stage-1/depth_residual_selection/storage/relocation_d_init.json",
    "tombstone_prefix": "relay_drs_d_init",
    "reason": ("relocation to the dev box (depth_residual_selection's storage decision): D's init is kept on the dev box, "
               "verified file by file and registered; the relay copy is redundant and its room is the residual arm's "
               "training save-point rotation")}


#: maintainer brief 2026-12-15 (third FL review, base d39cd8c9): the protected models are KEPT, their place may change;
#: moved in this order only while the relay lacks the room Phase B needs (the cleanup first), each verified before its
#: relay copy goes
PHASE_B_DECISION = ("maintainer brief 2026-12-15 (third FL review, base d39cd8c9), section 3: 「必须保留模型本身，允许改变模型的"
                    "物理存储位置。」「第三优先级：根据剩余容量缺口，迁移长期保留的历史模型」（R seed 20260801 final → V3-MSE-R final → "
                    "R 未训练初始化）「任何一份受保护模型没有完成上述必要核验之前，不得删除其 relay 副本。」")
PHASE_B_RECORD = "logs/maintenance/storage/relocation_fl_phase_b_20261214.json"
PHASE_B_REASON = ("relocation to the dev box (the 2026-12-15 brief, Phase B's relay room): the protected model is kept on "
                  "the dev box, verified file by file, structurally and registered; the relay copy is redundant and its "
                  "room is Phase B's two save-point rotations")
PHASE_B = {
    "r_s20260801_final": {
        "name": "R's seed-20260801 final (depth_margin_real; fp32, 16 layers; the depth baseline's comparator at 20260801)",
        "sealed": "logs/stages/stage-1/depth_margin_selection/runs/dms_train_real_s20260801_20261207_095731/evidence/"
                  "depth_margin_real-s20260801/final.json", "key": None,
        "retention": "logs/stages/stage-1/depth_margin_selection/storage/finals_depth_margin_real_s20260801.json",
        "product": "depth_margin_real-s20260801/final", "store": "~/aad-artifacts/stage1_depth_margin_selection",
        "weights": "model.safetensors", "config": "config.json", "sha256_prefix": "c3e85848",
        "producer_run": "dms_train_real_s20260801_20261207_095731", "experiment": "depth_margin_selection (R, seed 2)",
        "results": "logs/stages/stage-1/depth_margin_selection/runs/dms_train_real_s20260801_20261207_095731/evidence/"
                   "depth_margin_real-s20260801",
        "expected": {"n_parameters": 2003851776, "dtype": "F32", "num_hidden_layers": 16},
        "decision": PHASE_B_DECISION, "record": PHASE_B_RECORD, "tombstone_prefix": "relay_phase_b_r_s20260801_final",
        "reason": PHASE_B_REASON},
    "v3_mse_r_final": {
        "name": "V3-MSE-R's seed-20260726 final (depth_loop_real_mse; fp32, 16 blocks on 36 logical layers)",
        "sealed": "logs/stages/stage-1/depth_recurrence/runs/v3_mse_train_20261212_122313/evidence/"
                  "depth_loop_real_mse-s20260726/final.json", "key": None,
        "retention": "logs/stages/stage-1/depth_recurrence/storage/finals_depth_loop_real_mse.json",
        "product": "depth_loop_real_mse-s20260726/final", "store": "~/aad-artifacts/stage1_depth_recurrence",
        "weights": "model.safetensors", "config": "config.json", "sha256_prefix": "8eef0301",
        "producer_run": "v3_mse_train_20261212_122313", "experiment": "depth_recurrence (V3-MSE-R)",
        "results": "logs/stages/stage-1/depth_recurrence/results/v3_mse_r_result.json",
        "expected": {"n_parameters": 2003851776, "dtype": "F32", "num_hidden_layers": 36},
        "decision": PHASE_B_DECISION, "record": PHASE_B_RECORD, "tombstone_prefix": "relay_phase_b_v3_mse_r_final",
        "reason": PHASE_B_REASON},
    "r_init": {
        "name": "R's untrained 36 -> 16 init (depth_margin_real; bf16, 16 teacher blocks; the depth baseline's init)",
        "sealed": "logs/stages/stage-1/depth_margin_selection/inits/depth_margin_real/init_record.json",
        "key": "relay.init",
        "retention": "logs/stages/stage-1/depth_margin_selection/storage/init_depth_margin_real.json",
        "product": "depth_margin_real/init", "store": "~/aad-artifacts/stage1_depth_margin_selection",
        "weights": "init/model.safetensors", "config": "init/config.json", "sha256_prefix": "a16c81ad",
        "producer_run": "dms_select_20261203_183219", "experiment": "depth_margin_selection (R's init)",
        "results": "logs/stages/stage-1/depth_margin_selection/inits/depth_margin_real/init_record.json",
        "expected": {"n_parameters": 2003851776, "dtype": "BF16", "num_hidden_layers": 16},
        "decision": PHASE_B_DECISION, "record": PHASE_B_RECORD, "tombstone_prefix": "relay_phase_b_r_init",
        "reason": PHASE_B_REASON}}


UFL_INIT_DECISION = ("logs/maintenance/decisions.md 2026-12-23 (maintainer brief 2026-12-23, item 2): 「若 relay 仍不足，允许将 "
                     "U-FL 未训练初始化完整迁到开发机：保留权重、原 config、循环配置、映射和身份链；按现有流程逐文件核验、确认结构和"
                     "保留登记后，再移除 relay 副本。基线模型本身继续保留，物理位置可以改变。」")


def ufl_init() -> dict:
    """U-FL-16's untrained init (depth_uniform_fl), the U-FL baseline's init -- ONE relay object that U-FL's and
    U-FL-Next's recurrent init records both name -- moved to the dev box when FAA's pair still lacks relay room after
    the 2026-12-23 retirements. The weights and the original config are the relay prefix's files; the selection's
    record (its mapping: the 16 kept teacher blocks, ``search.kept``) and checks, the recurrent configs and the
    recurrent init records are committed records, pinned here by sha256 as the identity chain the relocation keeps."""
    chain = {}
    for name, rel in (("selection_init_record", "logs/stages/stage-1/depth_margin_selection/inits/depth_uniform_fl/"
                                                "init_record.json"),
                      ("selection_checks", "logs/stages/stage-1/depth_margin_selection/inits/depth_uniform_fl/"
                                           "checks.json"),
                      ("u_fl_recurrent_init_record", "logs/stages/stage-1/depth_recurrence/inits/UFL/init_record.json"),
                      ("u_fl_recurrent_config", "configs/stages/stage-1/depth_recurrence/recurrent_config_ufl.json"),
                      ("u_fl_next_recurrent_init_record", "logs/stages/stage-1/depth_recurrence/inits/UFLN/"
                                                          "init_record.json"),
                      ("u_fl_next_recurrent_config", "configs/stages/stage-1/depth_recurrence/"
                                                     "recurrent_config_ufl_next.json")):
        p = REPO / rel
        if not p.is_file():
            raise SystemExit(f"the U-FL init's identity chain lacks {rel}")
        chain[name] = {"path": rel, "sha256": SE_sha(p)}
    return {"name": "U-FL-16's untrained init (depth_uniform_fl; bf16, 16 teacher blocks): the U-FL baseline's init, "
                    "also named by U-FL-Next's records",
            "sealed": "logs/stages/stage-1/depth_margin_selection/inits/depth_uniform_fl/init_record.json",
            "key": "relay.init", "retention": "logs/stages/stage-1/depth_margin_selection/storage/init_depth_uniform_fl.json",
            "product": "depth_uniform_fl/init", "store": "~/aad-artifacts/stage1_depth_margin_selection",
            "weights": "init/model.safetensors", "config": "init/config.json", "sha256_prefix": "22dffb40",
            "producer_run": "dms_select_fl_20261214_163419",
            "experiment": "depth_margin_selection (U-FL-16's init) / depth_recurrence (the U-FL baseline)",
            "results": "logs/stages/stage-1/depth_margin_selection/inits/depth_uniform_fl/init_record.json",
            "expected": {"n_parameters": 2003851776, "dtype": "BF16", "num_hidden_layers": 16},
            "decision": UFL_INIT_DECISION, "record": "logs/maintenance/storage/relocation_ufl_init_20261223.json",
            "tombstone_prefix": "relay_20261223_ufl_init_copy", "identity_chain": chain,
            "reason": ("relocation to the dev box (maintainer brief 2026-12-23): the U-FL baseline's init is KEPT on "
                       "the dev box, verified file by file, structurally and registered; the relay copy is redundant "
                       "and its room is FAA's pair session")}


def ufl_merge(which: str, run_id: str | None = None) -> dict:
    """U-FL-Merge's init or final (maintainer brief 2026-12-18: the dev box is the long-term place of this round's
    weights): the object is the merge design's archive plan (`ufl_merge.archive_object`), the sha256 prefix and the
    producer its sealed record's. ``--fetch`` needs only the sealed record (a final may be backed up before its
    evaluation); a relay copy is removed only once its consumers are done (``retire_gate``, `ufl_merge.retire_problems`):
    the init's once the training unit is closed out, the final's once a closed-out session shows THIS final evaluated
    in both modes under its training plan -- until then a resume attempt reads it from the relay."""
    from stages.depth_recurrence import ufl_merge as UM
    try:
        o = UM.archive_object(which, run_id)
    except UM.MergeError as exc:
        raise SystemExit(str(exc)) from None
    o.pop("retire_gate", None)
    o["retire_problems"] = lambda: UM.retire_problems(which, run_id)
    return o


def fl_next_final(arm: str) -> dict:
    """R-FL's or U-FL's final, kept on the dev box so that the FL-Next pair's save points have relay room (maintainer
    brief 2026-12-19). The object is `fl_next.relocation_object`. Its two gates are FL-Next's:
    - ``fetch_problems``: the dev-box plan keeps 2 GiB after this fetch and every later write
      (`fl_next.relocation_fetch_problems`);
    - ``retire_problems``: the pair kind's grant and U-FL-Merge's COMPLETE closeout
      (`fl_next.relocation_retire_problems`).
    The tool's own checks apply to both, as to every object."""
    from stages.depth_recurrence import fl_next as FN
    try:
        o = FN.relocation_object(arm)
    except FN.NextError as exc:
        raise SystemExit(str(exc)) from None
    o["fetch_problems"] = lambda: FN.relocation_fetch_problems(arm)
    o["retire_problems"] = lambda: FN.relocation_retire_problems(arm)
    return o


def ufl_s2_final(run_id: str) -> dict:
    """U-FL's seed-20260801 final (maintainer decision 2026-12-20: the dev box keeps it): the object is the seed-2
    design's archive plan (`ufl_seed2.archive_object`), the sha256 prefix and the producer its session's sealed
    ``final.json``. ``--fetch`` needs only the sealed record; the relay copy is removed only once a closed-out session
    of the kind shows THIS final evaluated in both modes under its plan and the kind's grant exists
    (`ufl_seed2.retire_problems`) -- until then a resume attempt reads it from the relay."""
    from stages.depth_recurrence import ufl_seed2 as US
    try:
        o = US.archive_object(run_id)
    except US.Seed2Error as exc:
        raise SystemExit(str(exc)) from None
    o["retire_problems"] = lambda: US.retire_problems(run_id)
    return o


def structure(dest: Path, files: dict, o: dict) -> dict:
    """The local copy as the loading flow resolves it: the model class built from its own config on the meta device
    (no weights loaded; the recurrent class registered), its state-dict names and shapes against the file's (a head
    tied to the embedding legally absent), the parameter count, the dtype and the depth against the object's
    expected ones."""
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM
    from aadistill.initialization.adapters.recurrent_depth import register_auto_classes
    register_auto_classes()
    cfg = AutoConfig.from_pretrained(str((dest / o["config"]).parent))
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    want = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    with safe_open(str(dest / o["weights"]), framework="pt", device="cpu") as f:
        have = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
        dtypes = sorted({str(f.get_slice(k).get_dtype()) for k in f.keys()})
    #: an inner-model file (no ``model.`` prefix) is read against the causal LM's inner names
    if have and not any(k.startswith("model.") for k in have):
        want = {k[len("model."):]: v for k, v in want.items() if k.startswith("model.")}
    tied = bool(getattr(cfg, "tie_word_embeddings", False))
    missing = sorted(k for k in want if k not in have and not (tied and k.endswith("lm_head.weight")))
    extra = sorted(k for k in have if k not in want)
    shape_bad = sorted(k for k in have if k in want and have[k] != want[k])
    n = int(sum(int(torch.tensor(s).prod()) if s else 1 for s in have.values()))
    exp = o.get("expected") or {}
    out = {"model_class": type(model).__name__, "model_type": cfg.model_type, "tensors": len(have),
           "missing": missing, "unexpected": extra, "shape_mismatch": shape_bad, "n_parameters": n,
           "dtypes": dtypes, "num_hidden_layers": int(getattr(cfg, "num_hidden_layers", -1)),
           "head_tied": tied, "expected": exp}
    out["ok"] = bool(not missing and not extra and not shape_bad
                     and n == int(exp.get("n_parameters", n)) and dtypes == [exp.get("dtype", dtypes[0])]
                     and out["num_hidden_layers"] == int(exp.get("num_hidden_layers", out["num_hidden_layers"])))
    return out


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def SE_sha(p: Path) -> str | None:
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).is_file() else None


def reserve_bytes() -> int:
    from stages.depth_merge import launch as DL
    from stages.depth_merge import session as DS
    return int(max(DS.evidence_bound_gib(k, DL.VARIANT) for k in DL.VARIANT.kinds) * GIB) + SHARED_DISK_MARGIN


def manifest(o: dict) -> tuple[dict, dict]:
    """(the sealed relay record, its files without the pointer): verified, the weights' sha256 the decision's."""
    from stages.teacher_parent_initialization import relay as R
    doc = json.loads((REPO / o["sealed"]).read_text())
    rec = doc
    for k in (o["key"] or "").split(".") if o["key"] else ():
        rec = rec[k]
    files = {k: v for k, v in rec["files_sha256"].items() if k != R.POINTER}
    if not rec.get("verified") or not files.get(o["weights"], "").startswith(o["sha256_prefix"]):
        raise SystemExit(f"{o['name']}: the sealed record is not the verified {o['sha256_prefix']}... object")
    ret = REPO / o["retention"]
    if ret.is_file():
        entry = (json.loads(ret.read_text())["products"]).get(o["product"]) or {}
        if entry and (entry.get("files_sha256") != files or entry.get("prefix") != rec["prefix"]):
            raise SystemExit(f"{o['name']}: the sealed record and the retention record disagree")
    return rec, files


def dest_of(o: dict, rec: dict) -> Path:
    return Path(os.path.expanduser(o["store"])) / o["product"] / rec["prefix"].rsplit("/", 1)[-1]


def relay_check(rec: dict, files: dict) -> dict:
    from stages.single_operator_budget import launch as L
    want = {f"{rec['prefix']}/{k}": v for k, v in files.items()}
    got = L._lfs_sha(list(want))
    bad = sorted(q for q, v in want.items() if q not in got or (q.endswith(".safetensors") and got[q] != v))
    return {"paths": len(want), "present": sum(q in got for q in want), "weights_lfs_sha256_match": not bad,
            "problems": bad, "utc": utc()}


def readable(dest: Path, files: dict, o: dict) -> dict:
    """Every file's sha256 the manifest's, the safetensors header parsed, one tensor loaded finite, the config parsed."""
    import torch
    from safetensors import safe_open
    from shared import study_engineering as SE
    on_disk = {k: (SE.sha256_file(dest / k) if (dest / k).is_file() else None) for k in files}
    out = {"files_on_disk_sha256": on_disk, "sha256_match": on_disk == files}
    with safe_open(str(dest / o["weights"]), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        shapes = {k: list(f.get_slice(k).get_shape()) for k in keys}
        dtypes = sorted({str(f.get_slice(k).get_dtype()) for k in keys})
        probe = min(keys, key=lambda k: int(torch.tensor(shapes[k]).prod()) if shapes[k] else 1)
        t = f.get_tensor(probe)
    cfg = json.loads((dest / o["config"]).read_text())
    out.update(n_tensors=len(keys), n_elements=int(sum(int(torch.tensor(s).prod()) if s else 1 for s in shapes.values())),
               dtypes=dtypes, probe_tensor=probe, probe_finite=bool(torch.isfinite(t).all().item()),
               config={k: cfg.get(k) for k in ("model_type", "num_hidden_layers", "hidden_size", "torch_dtype")},
               utc=utc())
    out["ok"] = bool(out["sha256_match"] and out["probe_finite"] and keys)
    if o.get("expected"):
        out["structure"] = structure(dest, files, o)
        out["ok"] = bool(out["ok"] and out["structure"]["ok"])
    return out


def _record(path: Path = RECORD) -> dict:
    if Path(path).is_file():
        return json.loads(Path(path).read_text())
    return {"schema": "aadistill.stage1.depth_margin_selection.relocation/v1", "decision": DECISION,
            "procedure": "download -> full manifest and hashes -> location and retention registered -> migration record "
                         "and tombstone -> relay copy deleted -> re-checked", "objects": {}}


def _save(doc: dict, path: Path = RECORD) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    doc["updated_utc"] = utc()
    Path(path).write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")


def _record_path(objects: dict) -> Path:
    """The migration record the objects write: one per decision (option A's, or an object's own)."""
    paths = {REPO / o["record"] if o.get("record") else RECORD for o in objects.values()}
    if len(paths) != 1:
        raise SystemExit("objects of different decisions are relocated in separate calls")
    return paths.pop()


def _retention(o: dict) -> dict:
    p = REPO / o["retention"]
    if p.is_file():
        return json.loads(p.read_text())
    return {"schema": "aadistill.stage1.single_operator_budget.local/v1", "store": os.path.expanduser(o["store"]),
            "products": {}, "status": "COMPLETE", "expected_products": [o["product"]], "last_run": o["producer_run"]}


def plan(objects: dict = OBJECTS) -> dict:
    rows, total = [], 0
    for name, o in objects.items():
        rec, files = manifest(o)
        dest = dest_of(o, rec)
        need = sum(int(rec["bytes"][k]) for k in files if not (dest / k).is_file())
        total += need
        rows.append({"object": name, "prefix": rec["prefix"], "dest": str(dest), "files": sorted(files),
                     "bytes": sum(int(rec["bytes"][k]) for k in files), "to_fetch_bytes": need,
                     "relay": relay_check(rec, files),
                     **{g: o[g]() for g in ("fetch_problems", "retire_problems") if o.get(g) is not None}})
    store = Path(os.path.expanduser("~/aad-artifacts"))
    free = shutil.disk_usage(store).free
    return {"objects": rows, "free_gib": round(free / GIB, 2), "to_fetch_gib": round(total / GIB, 2),
            "reserve_gib": round(reserve_bytes() / GIB, 2), "free_after_gib": round((free - total) / GIB, 2),
            "fits": free - total >= reserve_bytes(), "utc": utc()}


def fetch(objects: dict = OBJECTS) -> dict:
    from stages.teacher_parent_initialization import relay as R
    rp = _record_path(objects)
    log = _record(rp)
    if rp != RECORD:
        log.update(decision=next(iter(objects.values()))["decision"])
    out = {}
    for name, o in objects.items():
        rec, files = manifest(o)
        dest = dest_of(o, rec)
        ret = _retention(o)
        entry = ret["products"].get(o["product"]) or {}
        if entry.get("kept_on") == "dev_box" and (entry.get("readable") or {}).get("ok"):
            out[name] = "already on the dev box, verified"
            continue
        gate = o.get("fetch_problems")
        bad = gate() if gate is not None else []
        if bad:                                     #: before any download: the object's own room rule
            raise SystemExit(f"{name}: {bad}; nothing is fetched")
        before = relay_check(rec, files)
        if not before["weights_lfs_sha256_match"] or before["present"] != before["paths"]:
            raise SystemExit(f"{name}: the relay copy is not as recorded: {before}")
        need = sum(int(rec["bytes"][k]) for k in files if not (dest / k).is_file())
        free = shutil.disk_usage(dest.parent if dest.parent.exists() else Path(os.path.expanduser("~"))).free
        if free - need < reserve_bytes():
            raise SystemExit(f"{name}: {need / GIB:.2f} GiB to fetch, {free / GIB:.2f} GiB free, reserve "
                             f"{reserve_bytes() / GIB:.2f} GiB: no room")
        dest.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        got = R.get({**rec, "files_sha256": files}, dest)
        rd = readable(dest, files, o)
        if not rd["ok"]:
            raise SystemExit(f"{name}: the local copy does not read back as the manifest: {rd}")
        ret["products"][o["product"]] = {
            "kept_on": "dev_box", "path": str(dest), "files_sha256": files,
            "files_on_disk_sha256": rd["files_on_disk_sha256"], "verified": True, "relay": rec["relay"],
            "prefix": rec["prefix"], "producer_run": o["producer_run"],
            "fetched": {**got, "seconds": round(time.time() - t0, 1), "free_bytes_before": free, "fetched_bytes": need},
            "readable": {k: v for k, v in rd.items() if k != "files_on_disk_sha256"},
            "relocated": {"from": "relay", "decision": o.get("decision", DECISION), "relay_check_before": before,
                          "utc": utc(),
                          "relay_copy": "kept until --retire"},
            "checked": "every file of the sealed manifest re-hashed on the dev box's disk; the safetensors header and "
                       "one tensor read back; the config parsed"}
        ret["checked_utc"] = utc()
        before_sha = SE_sha(REPO / o["retention"])
        (REPO / o["retention"]).write_text(json.dumps(ret, indent=1) + "\n")
        log["objects"].setdefault(name, {}).setdefault("retention_transitions", []).append(
            {"step": "fetch", "path": o["retention"], "before_sha256": before_sha,
             "after_sha256": SE_sha(REPO / o["retention"]), "utc": utc()})
        log["objects"].setdefault(name, {}).update(
            **({"identity_chain": o["identity_chain"]} if o.get("identity_chain") else {}),
            name=o["name"], sealed=o["sealed"], prefix=rec["prefix"], files_sha256=files,
            bytes={k: int(rec["bytes"][k]) for k in files}, dest=str(dest), retention=o["retention"],
            fetched={"utc": utc(), "seconds": round(time.time() - t0, 1), "relay_check_before": before,
                     "readable": {k: v for k, v in rd.items() if k != "files_on_disk_sha256"}})
        _save(log, rp)
        out[name] = {"dest": str(dest), "seconds": round(time.time() - t0, 1),
                     "free_gib_after": round(shutil.disk_usage(dest).free / GIB, 2)}
    return out


def retire(objects: dict = OBJECTS) -> dict:
    from shared import study_engineering as SE
    from stages.single_operator_budget import launch as L
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization import train_driver as TD
    pos = SE.live_position(REPO)
    if pos.get("account_pods"):
        raise SystemExit(f"REFUSED: {len(pos['account_pods'])} pod(s) exist; a session may be committing to the relay")
    rp = _record_path(objects)
    log = _record(rp)
    out = {}
    for name, o in objects.items():
        rec, files = manifest(o)
        ret = _retention(o)
        entry = ret["products"].get(o["product"]) or {}
        if (entry.get("relocated") or {}).get("relay_copy", {}) and isinstance(entry["relocated"]["relay_copy"], dict) \
                and entry["relocated"]["relay_copy"].get("retired"):
            out[name] = "retired already"
            continue
        if entry.get("kept_on") != "dev_box" or not (entry.get("readable") or {}).get("ok"):
            raise SystemExit(f"{name}: not verified on the dev box (run --fetch first); its relay copy stays")
        gate = o.get("retire_problems")
        bad = gate() if gate is not None else []
        if bad:                                     #: before the re-hash, the tombstone and any relay call
            raise SystemExit(f"{name}: {bad}; its relay copy stays")
        here = {k: SE.sha256_file(Path(entry["path"]) / k) for k in files}
        if here != files:
            raise SystemExit(f"{name}: the dev box's copy does not re-hash to the record now; its relay copy stays")
        size = sum(int(rec["bytes"][k]) for k in files)
        tid = f"{o.get('tombstone_prefix', 'relay_dms_option_a_' + name)}_{files[o['weights']][:16]}"
        tomb = {
            "canonical_id": tid, "historical_paths": [f"{rec['prefix']}/{k}" for k in sorted(files)],
            "store": "relay", "relay_path": rec["prefix"], "retention_tier": "REDUNDANT_REMOTE_COPY",
            "experiment": o["experiment"], "scientific_role": f"{o['name']}: the relay COPY; the dev box keeps the copy",
            "weights_sha256": files.get(o["weights"]), "config_sha256": files.get(o["config"]),
            "architecture": None, "size_bytes": size, "size_human": f"{size / GIB:.3f} GiB", "n_files": len(files),
            "members": [{"path": f"{rec['prefix']}/{k}", "sha256": v} for k, v in sorted(files.items())],
            "deletion_criterion": "byte_identical_duplicate",
            "deletion_criterion_meaning": "byte-identical to a copy that survives",
            "same_hash_copies": [{"location": entry["path"], "kind": "local",
                                  "verified": "every file re-hashed to the sealed record just before the removal"}],
            "canonical_surviving_evidence": entry["path"], "frozen_results_location": o["results"],
            "reason_physical_weights_deleted": o.get("reason") or (
                "relocation to the dev box (depth_margin_selection storage option A): the object is kept on the dev "
                "box, verified file by file and registered; the relay copy is redundant and its room is the DMS "
                "training sessions' save-point rotation"),
            "maintainer_decision": o.get("decision", DECISION), "tombstone_written_utc": utc(), "deleted_utc": None}
        t_doc = json.loads(TOMBSTONES.read_text())
        prior = next((x for x in t_doc["tombstones"] if x["canonical_id"] == tid), None)
        if prior is not None and any(prior.get(k) != tomb[k] for k in ("relay_path", "weights_sha256", "members")):
            raise SystemExit(f"{name}: tombstone {tid} exists for other bytes; nothing is removed")
        if prior is None:
            L.write_tombstone(tomb, TOMBSTONES)                  #: first: the tombstone, before any byte goes
        log["objects"].setdefault(name, {})["tombstone"] = {"id": tid, "written_utc": utc()}
        _save(log, rp)
        there = relay_check(rec, files)
        got = R.run_online("remove", {"record": TD.with_pointer(rec),
                                      "message": f"{o['name']}: a redundant relay copy (tombstone {tid})"},
                           timeout_s=3600)
        ok = bool(got.get("verified_absent"))
        after = relay_check(rec, files)
        local_after = {k: SE.sha256_file(Path(entry["path"]) / k) for k in files}
        t_doc = json.loads(TOMBSTONES.read_text())
        e = next(x for x in t_doc["tombstones"] if x["canonical_id"] == tid)
        att = [*((e.get("deletion") or {}).get("attempts") or []),
               {"utc": utc(), "verified_absent": ok, "relay_paths_present_after": after["present"],
                "error": got.get("error")}]
        e.update(deleted_utc=(e.get("deleted_utc") or utc()) if ok else None,
                 deletion={"status": "DELETED" if ok else "PENDING", "attempts": att,
                           "relay_remove": {k: got.get(k) for k in ("removed_paths", "lfs_left", "paths_left",
                                                                     "shared_oids_kept", "freed_bytes", "error")}})
        TOMBSTONES.write_text(json.dumps(t_doc, indent=1, ensure_ascii=False) + "\n")
        entry["relocated"]["relay_copy"] = ({"retired": True, "tombstone": tid, "freed_bytes": got.get("freed_bytes"),
                                             "utc": utc()} if ok else {"retired": False, "error": got.get("error")})
        ret["checked_utc"] = utc()
        before_sha = SE_sha(REPO / o["retention"])
        (REPO / o["retention"]).write_text(json.dumps(ret, indent=1) + "\n")
        log["objects"][name].setdefault("retention_transitions", []).append(
            {"step": "retire", "path": o["retention"], "before_sha256": before_sha,
             "after_sha256": SE_sha(REPO / o["retention"]), "utc": utc()})
        log["objects"][name]["removal"] = {
            "relay_check_before": there, "relay_remove": {k: got.get(k) for k in ("removed_paths", "lfs_objects_deleted",
                                                                                   "lfs_left", "paths_left",
                                                                                   "shared_oids_kept", "freed_bytes",
                                                                                   "verified_absent", "error")},
            "recheck": {"relay_paths_present_after": after["present"], "local_sha256_match": local_after == files,
                        "utc": utc()}}
        _save(log, rp)
        if not (ok and after["present"] == 0 and local_after == files):
            raise SystemExit(f"{name}: the removal did not verify ({got.get('error')}); see {rp}")
        out[name] = log["objects"][name]["removal"]["recheck"]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--retire", action="store_true")
    ap.add_argument("--dms-final", nargs=2, metavar=("ARM", "RUN_ID"))
    ap.add_argument("--d-init", action="store_true", help="D's old init (depth_residual_selection's decision)")
    ap.add_argument("--phase-b", choices=sorted(PHASE_B), action="append",
                    help="one of the 2026-12-15 brief's protected models (repeatable, in the brief's order)")
    ap.add_argument("--ufl-merge", nargs="+", metavar=("init|final", "RUN_ID"),
                    help="U-FL-Merge's init, or its final with the training session's run id")
    ap.add_argument("--fl-next-final", choices=("depth_loop_rfl_mse", "depth_loop_ufl_mse"),
                    help="R-FL's or U-FL's final (FL-Next's relay room, maintainer brief 2026-12-19)")
    ap.add_argument("--ufl-init", action="store_true",
                    help="U-FL-16's untrained init, the U-FL baseline's (FAA's relay room, maintainer 2026-12-23)")
    ap.add_argument("--ufl-s2-final", metavar="RUN_ID",
                    help="U-FL's seed-20260801 final, by its training session's run id (maintainer 2026-12-20)")
    a = ap.parse_args(argv)
    objects = ({"ufl_init": ufl_init()} if a.ufl_init
               else {f"dms_final_{a.dms_final[0]}": dms_final(*a.dms_final)} if a.dms_final
               else {f"fl_next_{a.fl_next_final}_final": fl_next_final(a.fl_next_final)} if a.fl_next_final
               else {"ufl_s2_final": ufl_s2_final(a.ufl_s2_final)} if a.ufl_s2_final
               else {f"ufl_merge_{a.ufl_merge[0]}": ufl_merge(*a.ufl_merge[:2])} if a.ufl_merge
               else {"d_init": D_INIT} if a.d_init
               else {k: PHASE_B[k] for k in a.phase_b} if a.phase_b else OBJECTS)
    if a.fetch:
        print(json.dumps({"fetch": fetch(objects)}, indent=1))
    elif a.retire:
        print(json.dumps({"retire": retire(objects)}, indent=1))
    else:
        print(json.dumps(plan(objects), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
