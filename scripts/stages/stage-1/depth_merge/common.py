"""What every DMR1 script reads the same way: the round's two designs (variant 1 in ``configs/stages/stage-1/depth_merge``;
variants 2 and 3 in ``configs/stages/stage-1/depth_recurrence`` -- all Stage 1 research, recovered by Stage 3), which variant an arm belongs to, and the binding of SOB1's phase-2 chain
(`single_operator_budget.common.bind`) to that variant's design and logs. Nothing here runs a model.

The round reuses SOB1's chain -- what a complete evaluation set is (`single_operator_budget.completion`), the unit
state machine with its takeover, save-point rotation and final handoff (`single_operator_budget.train_driver.run_unit`
on TPI1's durability helpers) -- by binding it to a design with SOB1's schema; its rules are unchanged. A DMR1 program
binds once, at its entry (`bind_for`), never at import.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
DESIGN = REPO / "configs/stages/stage-1/depth_merge/design.json"
#: v1-new (2026-11-28): V1's design with only its declared keys replaced (`split.design_doc`), its own arm and identity
SPLIT_DESIGN = REPO / "configs/stages/stage-1/depth_merge/split_design.json"
LOGS = REPO / "logs/stages/stage-1/depth_merge"
RECURRENCE_DESIGN = REPO / "configs/stages/stage-1/depth_recurrence/design.json"
RECURRENCE_LOGS = REPO / "logs/stages/stage-1/depth_recurrence"
RECURRENT_CONFIG = REPO / "configs/stages/stage-1/depth_recurrence/recurrent_config.json"
#: depth_margin_selection (Stage 1, 2026-12-03): two arms trained by this chain exactly as SOB1's depth unit, from
#: their own selected initializations; their training design is generated (`depth_margin_selection.training_design`)
DMS_DESIGN = REPO / "configs/stages/stage-1/depth_margin_selection/training_design.json"
DMS_LOGS = REPO / "logs/stages/stage-1/depth_margin_selection"
#: depth_residual_selection (Stage 1, 2026-12-04): one arm trained by this chain exactly as depth_margin_selection's,
#: from its own selected initialization; its training design is generated (`depth_residual_selection.training_design`)
DRS_DESIGN = REPO / "configs/stages/stage-1/depth_residual_selection/training_design.json"
DRS_LOGS = REPO / "logs/stages/stage-1/depth_residual_selection"
#: depth_end_residual_selection (Stage 1, 2026-12-06): one arm trained by this chain exactly as the residual arm, from
#: its own selected initialization; its training design is generated (`depth_end_residual_selection.training_design`)
DERS_DESIGN = REPO / "configs/stages/stage-1/depth_end_residual_selection/training_design.json"
DERS_LOGS = REPO / "logs/stages/stage-1/depth_end_residual_selection"
#: v1.1-mix (depth_margin_selection, maintainer 2026-12-09): one arm trained by this chain exactly as R's seed-20260726
#: unit, from v1.1-mix's selected untrained init; its training design is generated
#: (`depth_margin_selection.training_design` write-mix) from R's, with only the arm, the seed's decision and storage
DMS_MIX_DESIGN = REPO / "configs/stages/stage-1/depth_margin_selection/training_design_mix.json"

#: V3-MSE-R (maintainer 2026-12-11): R's untrained init executed on 36 logical layers (V2-D's rule over R's kept
#: layers) with the per-token hidden-state term at weight 2.5, one seed; its training design is generated
#: (`depth_recurrence.v3_mse_training` write-design) from R's training design and DMR1-R's recurrent keys
V3_MSE_DESIGN = REPO / "configs/stages/stage-1/depth_recurrence/v3_mse_training_design.json"
#: V3-MSE-R-FL and V3-MSE-U-FL (maintainer brief 2026-12-14): V3-MSE-R's recovery from the R-FL and U-FL-16 inits, two
#: arms trained in parallel; their design is generated (`depth_recurrence.v3_mse_fl` design) from V3-MSE-R's
V3_MSE_FL_DESIGN = REPO / "configs/stages/stage-1/depth_recurrence/v3_mse_fl_training_design.json"
#: U-FL-Merge (maintainer brief 2026-12-17): U-FL's structure and recipe from the aligned equal-weight merge of each
#: span; its design is generated (`depth_recurrence.ufl_merge` design) from the FL design, the arm and its init replaced
UFL_MERGE_DESIGN = REPO / "configs/stages/stage-1/depth_recurrence/ufl_merge_training_design.json"
#: FL-Next (maintainer brief 2026-12-18): R-FL's and U-FL's kept layers and weights, each deleted logical position filled
#: by the NEXT kept layer; its design is generated (`depth_recurrence.fl_next` design) from the FL design
FL_NEXT_DESIGN = REPO / "configs/stages/stage-1/depth_recurrence/fl_next_training_design.json"

#: FFN / attention allocation (Stage 1, maintainer brief 2026-12-23): two full 36-block arms with SOB1's FFN + attention
#: operators at other FFN / query-head splits, trained by this chain exactly as SOB1's FFN + attention unit (the plan
#: derives from that unit: ``training.source_plan``), two at once on one pod (`pair_driver`); its design is generated
#: (`ffn_attention_allocation.design`)
FAA_DESIGN = REPO / "configs/stages/stage-1/ffn_attention_allocation/design.json"
FAA_LOGS = REPO / "logs/stages/stage-1/ffn_attention_allocation"
#: module-output supervision (Stage 1, maintainer brief 2026-12-26): FAA's Q24 structure and untrained init with one
#: added auxiliary objective (every block's attention and FFN output against the teacher's), one arm trained by this
#: chain exactly as FAA's Q24 unit (the plan derives from that unit: ``training.source_plan``); its design is generated
#: (`module_output_supervision.design`); its coefficient is frozen in a record of its own before any formal plan
MOS_DESIGN = REPO / "configs/stages/stage-1/module_output_supervision/design.json"
MOS_LOGS = REPO / "logs/stages/stage-1/module_output_supervision"
#: multi-operator initialization (Stage 1, maintainer brief 2026-12-27): the hybrid -- FAA's attention + FFN width
#: initialization, then U-FL's depth (uniform selection, previous-kept fill, recurrent sharing) -- recovered with MOS per
#: logical call; its unit derives from the completed Q24 + MOS unit (``training.source_plan``); variant MOI-R
#: (recurrent: the plan carries its recurrent config and engine validation); its design is generated
#: (`multi_operator_initialization.design`)
MOI_DESIGN = REPO / "configs/stages/stage-1/multi_operator_initialization/design.json"
MOI_LOGS = REPO / "logs/stages/stage-1/multi_operator_initialization"
#: MOI round 2 (~1.66B, maintainer briefs of 2026-12-30, the sixth and its supplement; the ~1B proposal of d679bcef
#: superseded): each candidate's own design (`multi_operator_initialization.round2`) from the sealed untrained Q24 init;
#: D24 recurrent (MOI-R), W24 and W16
#: stock Qwen3 models of 36 blocks (MOI-W)
MOI_R2_DESIGNS = REPO / "configs/stages/stage-1/multi_operator_initialization/round2"
#: MOI round 3 (~1.39B, maintainer brief 2027-01-01): each candidate's own design from round 2's UNTRAINED W24 init;
#: R3-D24 recurrent (MOI-R), R3-W24 and R3-W16 stock Qwen3 models of 36 blocks (MOI-W)
MOI_R3_DESIGNS = REPO / "configs/stages/stage-1/multi_operator_initialization/round3"

#: arm -> (variant, its design, its logs)
ARMS = {"depth_merge": ("DMR1-M", DESIGN, LOGS),
        "depth_merge_split": ("DMR1-M", SPLIT_DESIGN, LOGS),
        "depth_loop_kept": ("DMR1-R", RECURRENCE_DESIGN, RECURRENCE_LOGS),
        #: V2-M since 2026-11-29: recurrent execution of v1-new's 18 blocks; the earlier V2-M over V1's 16 alpha-merged
        #: blocks (depth_loop_merged) is superseded and no longer an arm (its plan and init record stay as records)
        "depth_loop_split": ("DMR1-R", RECURRENCE_DESIGN, RECURRENCE_LOGS),
        "depth_loop_hidden": ("DMR1-RH", RECURRENCE_DESIGN, RECURRENCE_LOGS),
        "depth_margin_grad": ("DMS", DMS_DESIGN, DMS_LOGS),
        "depth_margin_real": ("DMS", DMS_DESIGN, DMS_LOGS),
        "depth_margin_mix": ("DMS", DMS_MIX_DESIGN, DMS_LOGS),
        "depth_residual": ("DRS", DRS_DESIGN, DRS_LOGS),
        "depth_end_residual": ("DERS", DERS_DESIGN, DERS_LOGS),
        "depth_loop_real_mse": ("DMR1-R", V3_MSE_DESIGN, RECURRENCE_LOGS),
        "depth_loop_rfl_mse": ("DMR1-R", V3_MSE_FL_DESIGN, RECURRENCE_LOGS),
        "depth_loop_ufl_mse": ("DMR1-R", V3_MSE_FL_DESIGN, RECURRENCE_LOGS),
        "depth_loop_ufl_merge_mse": ("DMR1-R", UFL_MERGE_DESIGN, RECURRENCE_LOGS),
        "depth_loop_rfl_next_mse": ("DMR1-R", FL_NEXT_DESIGN, RECURRENCE_LOGS),
        "depth_loop_ufl_next_mse": ("DMR1-R", FL_NEXT_DESIGN, RECURRENCE_LOGS),
        "faa_ffn3200_q24": ("FAA", FAA_DESIGN, FAA_LOGS),
        "faa_ffn4480_q8": ("FAA", FAA_DESIGN, FAA_LOGS),
        "mos_q24": ("MOS", MOS_DESIGN, MOS_LOGS),
        "moi_ffn4864_q24_u28": ("MOI-R", MOI_DESIGN, MOI_LOGS),
        "moi_r2_ffn1920_q24": ("MOI-W", MOI_R2_DESIGNS / "design_moi_r2_ffn1920_q24.json", MOI_LOGS),
        "moi_r2_ffn2560_q16": ("MOI-W", MOI_R2_DESIGNS / "design_moi_r2_ffn2560_q16.json", MOI_LOGS),
        "moi_r2_ffn3200_q24_u28": ("MOI-R", MOI_R2_DESIGNS / "design_moi_r2_ffn3200_q24_u28.json", MOI_LOGS),
        "moi_r3_ffn896_q24": ("MOI-W", MOI_R3_DESIGNS / "design_moi_r3_ffn896_q24.json", MOI_LOGS),
        "moi_r3_ffn1568_q16": ("MOI-W", MOI_R3_DESIGNS / "design_moi_r3_ffn1568_q16.json", MOI_LOGS),
        "moi_r3_ffn1920_q24_u28": ("MOI-R", MOI_R3_DESIGNS / "design_moi_r3_ffn1920_q24_u28.json", MOI_LOGS)}
#: training designs registered for an arm BESIDE its own (``ARMS``): a later decision's session of that arm on the same
#: chain under a design of its own (its seeds, its plan path, its storage); the arm's own design and committed plans
#: stay exactly as they were. design path -> the arms it may bind. depth_margin_selection's second training seed of the
#: real-margin arm (maintainer 2026-12-07): seed 20260801 only, the same untrained init.
DMS_SEED2_DESIGN = REPO / "configs/stages/stage-1/depth_margin_selection/training_design_s20260801.json"
#: U-FL's second training seed (maintainer 2026-12-20): seed 20260801 only, the same sealed untrained init; its own
#: plan, finals record and archive (`depth_recurrence.ufl_seed2`)
UFL_SEED2_DESIGN = REPO / "configs/stages/stage-1/depth_recurrence/ufl_training_design_s20260801.json"
#: Q24 + MOS's second training seed (MOI round 1, maintainer brief 2026-12-27): seed 20260801 only, the same untrained Q24
#: init, MOS's frozen coefficient; its own plan, finals record, relay prefix and pod paths (`multi_operator_initialization`)
MOI_SEED2_DESIGN = REPO / "configs/stages/stage-1/multi_operator_initialization/mos_training_design_s20260801.json"
#: the hybrid's robust MOS recovery recipe (MOI, maintainer brief 2026-12-29, third): the same arm and init, the frozen
#: exclusion and lambda 7.2; its own plan, finals record, relay prefix and run names (`multi_operator_initialization`)
MOI_ROBUST_DESIGN = REPO / "configs/stages/stage-1/multi_operator_initialization/robust_recipe_design.json"
EXTRA_DESIGNS = {DMS_SEED2_DESIGN: ("depth_margin_real",), UFL_SEED2_DESIGN: ("depth_loop_ufl_mse",),
                 MOI_SEED2_DESIGN: ("mos_q24",), MOI_ROBUST_DESIGN: ("moi_ffn4864_q24_u28",)}
#: the control arm of SOB1 (its sealed sets are reused, never regenerated)
SOB1_DEPTH = "depth_only"


class DMR1Error(RuntimeError):
    pass


def read_json(p: Path):
    return json.loads(Path(p).read_text())


def design() -> dict:
    return read_json(DESIGN)


def recurrence_design() -> dict:
    return read_json(RECURRENCE_DESIGN)


def design_path(arm: str, design: str | Path | None = None) -> Path:
    """``arm``'s training design: its own (``ARMS``) without ``design``; else ``design``, refused unless it is one
    `EXTRA_DESIGNS` registers for ``arm``."""
    if design is None:
        return files_of(arm)[0]
    p = Path(design) if Path(design).is_absolute() else REPO / design
    if arm not in next((arms for q, arms in EXTRA_DESIGNS.items() if q.resolve() == p.resolve()), ()):
        raise DMR1Error(f"{design} is not a training design registered for {arm} (common.EXTRA_DESIGNS)")
    return p


def design_of(arm: str, design: str | Path | None = None) -> dict:
    return read_json(design_path(arm, design))


def plan_design(plan: dict) -> Path | None:
    """The registered extra design a plan was derived under (its ``training_design``: path and sha256), checked;
    None for a plan of its arm's own design (every plan before 2026-12-07)."""
    import hashlib
    td = plan.get("training_design")
    if not td:
        return None
    p = design_path(plan["arm"], td["path"])
    if hashlib.sha256(p.read_bytes()).hexdigest() != td.get("sha256"):
        raise DMR1Error(f"the plan's training design {td['path']} is not the bytes it was derived under")
    return p


def files_of(arm: str) -> tuple[Path, Path]:
    if arm not in ARMS:
        raise DMR1Error(f"{arm!r} is not an arm of the round ({sorted(ARMS)})")
    _v, d, logs = ARMS[arm]
    return d, logs


def is_recurrent(arm: str) -> bool:
    return ARMS[arm][0] in ("DMR1-R", "DMR1-RH", "MOI-R")


def is_margin_selection(arm: str) -> bool:
    """An arm of depth_margin_selection: its init record and launcher are that experiment's."""
    return ARMS[arm][0] == "DMS"


def is_residual_selection(arm: str) -> bool:
    """An arm of depth_residual_selection: its init record and launcher are that experiment's."""
    return ARMS[arm][0] == "DRS"


def is_end_residual_selection(arm: str) -> bool:
    """An arm of depth_end_residual_selection: its init record and launcher are that experiment's."""
    return ARMS[arm][0] == "DERS"


def is_ffn_attention_allocation(arm: str) -> bool:
    """An arm of ffn_attention_allocation: its init record, plan source and launcher are that experiment's."""
    return ARMS[arm][0] == "FAA"


def is_module_output_supervision(arm: str) -> bool:
    """An arm of module_output_supervision: FAA's Q24 init record reused, its plan source and launcher that
    experiment's."""
    return ARMS[arm][0] == "MOS"


def rel_logs(arm: str) -> str:
    """``arm``'s experiment logs, repo-relative."""
    return str(files_of(arm)[1].relative_to(REPO))


def is_multi_operator(arm: str) -> bool:
    """An arm of multi_operator_initialization's own design: its init record, plan source, coefficient and launcher are
    that experiment's (a recurrent arm whose schedule lives in its design, not in depth_recurrence's)."""
    return ARMS[arm][0] in ("MOI-R", "MOI-W")


def bind_for(arm: str, design: str | Path | None = None) -> dict:
    """Bind SOB1's chain to ``arm``'s variant (its design -- or a registered extra one, `design_path` -- and logs);
    returns what was bound before (tests restore)."""
    from stages.single_operator_budget import common as SC
    return SC.bind(design=design_path(arm, design), logs=files_of(arm)[1])


def bind_plan(plan: dict) -> dict:
    """Bind SOB1's chain to the design ``plan`` was derived under (`plan_design`): what a driver or closeout that holds
    a plan binds, so the seeds, units and storage it checks are that plan's."""
    return bind_for(plan["arm"], plan_design(plan))


def local_store(arm: str) -> Path:
    return Path(os.path.expanduser(design_of(arm)["storage"]["local_store"]))


def relay_root(arm: str) -> str:
    return design_of(arm)["storage"]["relay_prefix_root"]


def pod_root(arm: str) -> str:
    return design_of(arm)["storage"]["pod_root"]


def merged_control_evidence() -> Path:
    """Variant 1's seed-20260726 control on the dev box (its training session's secured ``<scr>/store/out``, as the
    recurrence design names it; only that seed's final and sets are read)."""
    ses = recurrence_design()["base"]["merged_control"]["session"]
    p = REPO / ses["completion"]["path"]
    doc = read_json(p)
    if doc.get("arm") != "depth_merge" or doc.get("run_id") != ses["run_id"]:
        raise DMR1Error(f"{ses['completion']['path']} is not variant 1's training session {ses['run_id']}")
    return Path(doc["scr"]) / "store" / "out"


def split_control_evidence() -> Path:
    """v1-new's seed-20260726 control on the dev box (its COMPLETE training session's secured ``<scr>/store/out``, as
    the recurrence design names it: ``base.split_control``)."""
    ses = recurrence_design()["base"]["split_control"]["session"]
    doc = read_json(REPO / ses["completion"]["path"])
    if doc.get("arm") != "depth_merge_split" or doc.get("run_id") != ses["run_id"] or doc.get("status") != "COMPLETE":
        raise DMR1Error(f"{ses['completion']['path']} is not v1-new's COMPLETE training session {ses['run_id']}")
    return Path(doc["scr"]) / "store" / "out"


def sob1_depth_evidence() -> Path:
    """The control's secured evidence on the dev box (SOB1's COMPLETE depth session's ``<scr>/store/out``)."""
    sess = design()["baseline"]["control_sessions"]
    doc = read_json(REPO / sess["completion"]["path"])
    if doc.get("status") != "COMPLETE" or doc.get("arm") != SOB1_DEPTH:
        raise DMR1Error(f"{sess['completion']['path']} is not SOB1's COMPLETE depth session")
    return Path(doc["scr"]) / "store" / "out"
