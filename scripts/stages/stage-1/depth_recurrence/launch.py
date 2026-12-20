#!/usr/bin/env python3
"""DMR1 variant 2's sessions (study DMR1-R, revised 2026-11-29; Stage 1 research, Stage 3 recovery): grant, one-use artifacts, launch, closeout.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/launch.py {budget|grant|issue|launch|closeout|position|stage-resume} \\
        --kind dmr1_loop_train --arm {depth_loop_kept|depth_loop_split} ...

Two kinds. ``v3_mse_diag`` (maintainer 2026-12-11; `v3_mse_driver`, design ``v3_mse_design.json``): V3-MSE-R's
pre-training gradient diagnostic -- R's untrained init on 36 logical layers, the teacher, eight real training batches
of R's seed-20260726 stream, CE + KD's gradient against each candidate hidden-state term's (no optimizer step, nothing
saved or uploaded); funded by its own grant (``dmr1_v3_mse_diag_grant.json``), it authorizes no training.

``v3_mse_train`` (maintainer 2026-12-11; FROZEN and prepared at $0, NOT granted): V3-MSE-R's single-seed recovery,
arm ``depth_loop_real_mse`` -- R's untrained init on 36 logical layers with the per-token hidden-state term at weight
2.5 and the read-only gradient monitor -- on DMR1's training chain with its own engine validation and eval-set-1 in
both modes (`v3_mse_training`); the closed v3_mse_diag grant funds nothing of it.

One training kind, ``dmr1_loop_train``, on one L40S, funded by a grant of its own and NOT authorized yet: one session
per arm, each training that arm's single unit (seed 20260726) from the training-pre initialization the design FIXES
for it (V2-D: SOB1's depth init, 16 blocks; V2-M: v1-new's untrained init, 18 blocks), never from another arm's or a
recovered final. EACH session runs its own engine validation before any training (`depth_recurrence.engine_check`:
the two schedules differ, so neither PASS covers the other). The earlier V2-M (depth_loop_merged, V1's alpha-merged
init) is superseded (design ``superseded_2026_11_29``) and is no arm of the kind. Issued
only once `stages.depth_merge.plan` has derived the arm's plan from its recurrent init record. Variant 3 (revised as
V3-MSE) has only the diagnostic kind above. The mechanism and the gates are the round's (`stages.depth_merge.session`).

Two kinds of U-FL-Merge (maintainer brief 2026-12-17; prepared at $0, NOT granted): ``ufl_merge_build`` (the merged
init from the teacher, `ufl_merge_build`) and ``ufl_merge_train`` (arm ``depth_loop_ufl_merge_mse``: U-FL's recovery
from that init, eval-set-1 in both modes, one L40S), each funded by its own grant (`ufl_merge`).

One single-arm kind of U-FL's second training seed (maintainer decision 2026-12-20; prepared at $0, NOT granted):
``v3_mse_ufl_train_s20260801`` (arm ``depth_loop_ufl_mse``, seed 20260801 only, from U-FL's sealed untrained init, U-FL's
recipe, its own engine check and eval-set-1 in both modes; one L40S), training under its own registered design
(``kind_designs``: `depth_merge.common.EXTRA_DESIGNS`) and funded by its own grant (`ufl_seed2`).

One pair kind of FL-Next (maintainer brief 2026-12-18; prepared at $0, NOT granted): ``v3_mse_fl_next_train`` (arms
``depth_loop_rfl_next_mse`` and ``depth_loop_ufl_next_mse``: R-FL's and U-FL's kept layers and untrained weights with
each deleted logical position filled by the next kept layer, V3-MSE-R's recipe, eval-set-1 in both modes; one pod, two
L40S, the FL round's pair session), funded by its own grant (`fl_next`); each arm runs its own engine check.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from shared import study_engineering as SE  # noqa: E402
from stages.depth_merge import session as S  # noqa: E402

LOOP_KIND = "dmr1_loop_train"
#: V3-MSE-R's formal single-seed recovery (maintainer 2026-12-11: frozen, prepared at $0, NOT granted): one arm on
#: DMR1's training chain, its own grant when one is given (`v3_mse_training`)
V3_TRAIN_KIND = "v3_mse_train"
V3_ARM = "depth_loop_real_mse"
V3_TRAIN_FILES = ("configs/stages/stage-1/depth_recurrence/v3_mse_training_design.json",
                  "configs/stages/stage-1/depth_recurrence/execution_v3_mse.json",
                  "configs/stages/stage-1/depth_recurrence/v3_mse_design.json",
                  "configs/stages/stage-1/depth_recurrence/recurrent_config_real.json",
                  "configs/stages/stage-1/depth_recurrence/base_config_real.json",
                  "configs/stages/stage-1/depth_initialization_baseline.json")
#: V3-MSE-R-FL and V3-MSE-U-FL (maintainer brief 2026-12-14; prepared at $0, NOT granted): V3-MSE-R's recovery from the
#: R-FL and U-FL-16 inits, the two arms trained TOGETHER in one pair session (one pod, one GPU each, released at once:
#: `depth_merge.pair_driver`); with ``--arm`` one arm alone (a later attempt of an arm that is not done)
V3_FL_TRAIN_KIND = "v3_mse_fl_train"
V3_FL_ARMS = ("depth_loop_rfl_mse", "depth_loop_ufl_mse")
V3_FL_TRAIN_FILES = ("configs/stages/stage-1/depth_recurrence/v3_mse_fl_training_design.json",
                     "configs/stages/stage-1/depth_recurrence/execution_v3_mse_fl.json",
                     "configs/stages/stage-1/depth_recurrence/v3_mse_training_design.json",
                     "configs/stages/stage-1/depth_recurrence/recurrent_config_ufl.json",
                     "configs/stages/stage-1/depth_recurrence/base_config_real.json",
                     "configs/stages/stage-1/depth_margin_selection/fl_design.json") + tuple(
    #: R-FL's recurrent config exists only once the dms_select_fl session has searched (`v3_mse_fl.write_configs`)
    p for p in ("configs/stages/stage-1/depth_recurrence/recurrent_config_rfl.json",) if (REPO / p).is_file())
#: U-FL-Merge (maintainer brief 2026-12-17; prepared at $0, NOT granted): the merged init's build (its own driver,
#: `ufl_merge_build`) and the one arm's recovery from it on V3-MSE-R's single-arm chain, each kind its own grant
UFLM_BUILD_KIND = "ufl_merge_build"
UFLM_TRAIN_KIND = "ufl_merge_train"
UFLM_ARM = "depth_loop_ufl_merge_mse"
UFLM_BUILD_FILES = ("configs/stages/stage-1/depth_recurrence/ufl_merge_design.json",)
UFLM_TRAIN_FILES = ("configs/stages/stage-1/depth_recurrence/ufl_merge_training_design.json",
                    "configs/stages/stage-1/depth_recurrence/ufl_merge_design.json",
                    "configs/stages/stage-1/depth_recurrence/execution_ufl_merge.json",
                    "configs/stages/stage-1/depth_recurrence/v3_mse_fl_training_design.json",
                    "configs/stages/stage-1/depth_recurrence/recurrent_config_ufl.json",
                    "configs/stages/stage-1/depth_recurrence/base_config_real.json")
#: FL-Next (maintainer brief 2026-12-18; prepared at $0, NOT granted): R-FL's and U-FL's kept layers and untrained
#: weights with each deleted logical position filled by the NEXT kept layer's block, the two arms trained together in
#: one pair session as the FL arms were (`fl_next`); with ``--arm`` one arm alone (a later attempt of an arm not done)
FL_NEXT_TRAIN_KIND = "v3_mse_fl_next_train"
FL_NEXT_ARMS = ("depth_loop_rfl_next_mse", "depth_loop_ufl_next_mse")
FL_NEXT_TRAIN_FILES = ("configs/stages/stage-1/depth_recurrence/fl_next_training_design.json",
                       "configs/stages/stage-1/depth_recurrence/fl_next_design.json",
                       "configs/stages/stage-1/depth_recurrence/execution_fl_next.json",
                       "configs/stages/stage-1/depth_recurrence/v3_mse_fl_training_design.json",
                       "configs/stages/stage-1/depth_recurrence/recurrent_config_rfl_next.json",
                       "configs/stages/stage-1/depth_recurrence/recurrent_config_ufl_next.json",
                       "configs/stages/stage-1/depth_recurrence/base_config_real.json",
                       "configs/stages/stage-1/depth_margin_selection/fl_design.json")
#: U-FL's second training seed (maintainer decision 2026-12-20; prepared at $0, NOT granted): the FL arm U-FL alone at
#: seed 20260801 under its own registered design (`ufl_seed2`), one L40S; seed 1's kind and plan stay as they are
UFL_S2_KIND = "v3_mse_ufl_train_s20260801"
UFL_S2_ARM = "depth_loop_ufl_mse"
UFL_S2_DESIGN = "configs/stages/stage-1/depth_recurrence/ufl_training_design_s20260801.json"
UFL_S2_FILES = (UFL_S2_DESIGN,
                "configs/stages/stage-1/depth_recurrence/v3_mse_fl_training_design.json",
                "configs/stages/stage-1/depth_recurrence/execution_v3_mse_fl.json",
                "configs/stages/stage-1/depth_recurrence/v3_mse_training_design.json",
                "configs/stages/stage-1/depth_recurrence/recurrent_config_ufl.json",
                "configs/stages/stage-1/depth_recurrence/base_config_real.json",
                "configs/stages/stage-1/depth_margin_selection/fl_design.json")
#: V3-MSE-R's pre-training gradient diagnostic (maintainer 2026-12-11): a measurement kind of its own, its own grant
V3_KIND = "v3_mse_diag"
V3_FILES = ("configs/stages/stage-1/depth_recurrence/v3_mse_design.json",
            "configs/stages/stage-1/depth_recurrence/recurrent_config_real.json",
            "configs/stages/stage-1/depth_recurrence/base_config_real.json",
            "configs/stages/stage-1/depth_initialization_baseline.json")


def v3_conditions(root: Path) -> dict:
    from stages.depth_recurrence import v3_mse as V3
    return V3.conditions(root)


def v3_completion(out: Path) -> dict:
    from stages.depth_recurrence import v3_mse as V3
    return V3.completion_problems(out)


def uflm_conditions(root: Path) -> dict:
    from stages.depth_recurrence import ufl_merge as UM
    return UM.build_conditions(root)


def uflm_completion(out: Path) -> dict:
    from stages.depth_recurrence import ufl_merge as UM
    return UM.build_completion(out)


def uflm_relay_need_bytes() -> int:
    """What the build adds to the relay: the merged init (U-FL's init's files and sizes: the same tensors, dtype and
    config) and its statistics file's bound."""
    from stages.depth_recurrence import ufl_merge as UM
    d = UM.merge_design()
    sel = UM.imported("ufl_selection_init_record", d=d)
    return int(sum(int(v) for v in sel["checkpoint"]["bytes"].values())) + int(d["storage"]["statistics_bytes_bound"])


def fl_next_ready(arm: str | None, request: dict | None = None) -> dict:
    """FL-Next's pre-issue readiness of THIS attempt from live readings (`fl_next.ready_for_issue`).

    The checks: U-FL-Merge COMPLETE with its final evaluated; no pod; each trained arm's plan, init and engine check
    bound; the resume basis on the relay; the relay room for what the attempt still adds; the dev-box plan's 2 GiB;
    the attempt's funding."""
    from stages.depth_recurrence import fl_next as FN
    return FN.ready_for_issue(arm, request)


def ufl_s2_ready(arm: str | None, request: dict | None = None) -> dict:
    """U-FL seed 2's pre-issue readiness of THIS attempt (`ufl_seed2.ready_for_issue`): the design and plan as
    derived, seed 1's records sealed, the same init, the seed-2 unit not done, the resume source this kind's own, no
    pod or volume, the dev box's 2 GiB."""
    from stages.depth_recurrence import ufl_seed2 as US
    return US.ready_for_issue(arm, request)


def _teacher() -> tuple[str, str]:
    d = S.DC.design()
    return d["teacher"]["model"], d["teacher"]["revision"]


VARIANT = S.Variant(
    key="DMR1-R", plan_id="stage1.depth_recurrence", logs=Path("logs/stages/stage-1/depth_recurrence"),
    session_kind="dmr1_depth_recurrence",
    build_kinds={V3_KIND: "depth_loop_real_mse_diagnostic", UFLM_BUILD_KIND: UFLM_ARM},
    kind_files={V3_KIND: V3_FILES, V3_TRAIN_KIND: V3_TRAIN_FILES, V3_FL_TRAIN_KIND: V3_FL_TRAIN_FILES,
                UFLM_BUILD_KIND: UFLM_BUILD_FILES, UFLM_TRAIN_KIND: UFLM_TRAIN_FILES,
                FL_NEXT_TRAIN_KIND: FL_NEXT_TRAIN_FILES, UFL_S2_KIND: UFL_S2_FILES},
    scripts=tuple(f"scripts/stages/stage-1/depth_recurrence/{n}" for n in ("v3_mse.py", "v3_mse_driver.py",
                                                                           "v3_mse_training.py", "v3_mse_fl.py",
                                                                           "ufl_merge.py", "ufl_merge_build.py",
                                                                           "fl_next.py", "ufl_seed2.py"))
    + ("scripts/stages/stage-1/depth_margin_selection/common.py",
       "scripts/stages/stage-1/depth_margin_selection/init_check.py"),
    custom={V3_KIND: S.CustomKind(
        arm="depth_loop_real_mse_diagnostic", driver="scripts/stages/stage-1/depth_recurrence/v3_mse_driver.py",
        description="V3-MSE-R diagnostic: CE + KD's gradient against each candidate hidden-state term's at R's "
                    "untrained init on 36 logical layers (no optimizer step; nothing saved or uploaded)",
        teacher=_teacher(), conditions=v3_conditions, completion=v3_completion, relay_need_bytes=0,
        evidence_bound_gib=0.5, local_assets=(), disk_gb=100, takes_deadline=True),
        UFLM_BUILD_KIND: S.CustomKind(
            arm=UFLM_ARM, driver="scripts/stages/stage-1/depth_recurrence/ufl_merge_build.py",
            description="U-FL-Merge build: the alignment statistics over the calibration and the aligned equal-weight "
                        "merge (M-align-eq) of U-FL's 14 multi-member spans, from the teacher; checked, put on the "
                        "relay and handed off (no training, no eval-set-1)",
            teacher=_teacher(), conditions=uflm_conditions, completion=uflm_completion,
            relay_need_bytes=uflm_relay_need_bytes(), evidence_bound_gib=0.5,
            local_assets=("artifacts/stages/stage-2/teacher_modes/calibration_v3",
                          "artifacts/stages/stage-2/teacher_modes/state_eval_hybrid_v3"),
            disk_gb=100, takes_deadline=True)},
    train_kinds={LOOP_KIND: ("depth_loop_kept", "depth_loop_split"), V3_TRAIN_KIND: (V3_ARM,),
                 V3_FL_TRAIN_KIND: V3_FL_ARMS, UFLM_TRAIN_KIND: (UFLM_ARM,), FL_NEXT_TRAIN_KIND: FL_NEXT_ARMS,
                 UFL_S2_KIND: (UFL_S2_ARM,)},
    #: a later seed's kind trains its arm under the registered extra design (its plan, finals record and archive)
    kind_designs={UFL_S2_KIND: UFL_S2_DESIGN},
    pair_kinds={V3_FL_TRAIN_KIND: V3_FL_ARMS, FL_NEXT_TRAIN_KIND: FL_NEXT_ARMS},
    #: FL-Next's pod: the FL pair's derived peak (146.2 GB, results/phase_b_storage_2026-12-15.json) plus its margin
    #: (`fl_next.container_disk`): the gate refuses a larger --disk-gb without the maintainer's approval
    pair_disk_gb={FL_NEXT_TRAIN_KIND: 200},
    issue_checks={FL_NEXT_TRAIN_KIND: fl_next_ready, UFL_S2_KIND: ufl_s2_ready},
    primary_kind=LOOP_KIND,
    identity_files=("configs/stages/stage-1/depth_recurrence/design.json",
                    "configs/stages/stage-1/depth_recurrence/recurrent_config.json",
                    "configs/stages/stage-1/depth_recurrence/base_config.json",
                    "configs/stages/stage-1/depth_recurrence/recurrent_config_split.json",
                    "configs/stages/stage-1/depth_recurrence/execution.json",
                    "configs/stages/stage-1/depth_merge/split_config.json",
                    "configs/stages/stage-1/depth_merge/design.json"),
    artifact_spec="configs/stages/stage-1/depth_recurrence/artifacts.json", label="variant 2")
STUDY = VARIANT.study()


class Authorization(SE.EngineeringAuthorization):
    """The study's artifact type: setup's ``dmr1_depth_recurrence`` branch loads exactly this."""
    STUDY = STUDY


def kind_conditions(kind: str, root: Path = REPO, arm: str | None = None) -> dict:
    return S.kind_conditions(VARIANT, kind, root, arm)


def launch_spec(kind: str, minutes: float = 0.0, resume_from: str | None = None, arm: str | None = None):
    return S.launch_spec(VARIANT, Authorization, kind, minutes, resume_from, arm)


def main(argv=None) -> int:
    return S.main(VARIANT, Authorization, argv, description=__doc__.split("\n")[0])


if __name__ == "__main__":
    raise SystemExit(main())
