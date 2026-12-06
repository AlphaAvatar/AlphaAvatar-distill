#!/usr/bin/env python3
"""depth_end_residual_selection's sessions (study DERS): grant, one-use artifact, launch, closeout, resume staging ($0
except a granted launch).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_end_residual_selection/launch.py \\
        {budget|grant|issue|launch|closeout|position|stage-resume} --kind <kind> [--arm depth_end_residual] ...

Two kinds on DMR1's session mechanism (`stages.depth_merge.session`; one L40S, the container disk, no network volume),
each funded by its own grant (``logs/stages/stage-1/depth_end_residual_selection/budget/approvals/<kind>_grant.json``)
-- NONE EXISTS; the round is READY_FOR_REVIEW:

* ``ders_select`` (`driver`): the calibration identities checked before the teacher loads; the readout and
  prefix-reuse preflight; the end-residual search journaled with its per-round sums and resumable (``stage-resume``
  stages an earlier attempt's secured evidence; the search replays its journal and continues); the initialization put
  on the relay with its handoff (``relay_need_bytes``: the init and the margin).
* ``ders_train``: DMR1's training chain for the arm exactly as SOB1's depth unit (and the margin and residual arms),
  its plan derived from the arm's committed init record (`depth_merge.plan`); the session's relay gate asks for the
  remaining rotation (`depth_merge.session.training_relay_need`); a takeover resumes from the latest complete save
  point (`single_operator_budget.train_driver.run_unit`).

Dollar amounts live in the proposals and grants, never here. ``issue`` and ``launch`` are authorization actions: a
preparation round runs ``budget`` only. ``closeout`` takes ``--kind`` and ``--arm`` explicitly (Stage-1 experience
record: a closeout takes the run's kind from the command line).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from shared import study_engineering as SE  # noqa: E402
from stages.depth_merge import session as S  # noqa: E402

DESIGN = "configs/stages/stage-1/depth_end_residual_selection/design.json"
TRAINING_DESIGN = "configs/stages/stage-1/depth_end_residual_selection/training_design.json"
SEL, TRAIN = "ders_select", "ders_train"
SCRIPTS = tuple(f"scripts/stages/stage-1/depth_end_residual_selection/{n}" for n in (
    "__init__.py", "common.py", "data.py", "metric.py", "search.py", "teacher.py", "inits.py", "driver.py",
    "training_design.py", "plan.py", "reuse.py", "analysis.py", "launch.py")) + tuple(
    f"scripts/stages/stage-1/depth_residual_selection/{n}" for n in (
        "__init__.py", "common.py", "data.py", "windows.py", "metric.py", "search.py", "teacher.py", "inits.py",
        "driver.py", "plan.py", "reuse.py")) + tuple(
    f"scripts/stages/stage-1/depth_margin_selection/{n}" for n in (
        "__init__.py", "common.py", "pairs.py", "verdicts.py", "contract.py", "rows.py", "search.py", "teacher.py",
        "inits.py", "driver.py", "preference.py")) + ("scripts/stages/stage-2/teacher_modes/full_search.py",
                                                       "scripts/shared/pod/teacher_cache.py")
GIB = 2 ** 30


def _design(root: Path) -> dict:
    return json.loads((Path(root) / DESIGN).read_text())


def select_conditions(root: Path) -> dict:
    """The calibration file the search reads and the end-residual metric's code, by sha256 (setup re-derives them
    from the staged files)."""
    from stages.depth_margin_selection.pairs import ITEMS, ITEMS_SHA256
    items = Path(root) / ITEMS.relative_to(REPO)
    got = SE.sha256_file(items)
    if got != ITEMS_SHA256 or got != _design(root)["calibration"]["items_sha256"]:
        raise SE.AuthorizationError(f"{ITEMS.relative_to(REPO)} is not the calibration file D's search read")
    core = Path(root) / "src/aadistill/initialization/statistics/end_residual.py"
    return {"items_sha256": got, "end_residual_sha256": SE.sha256_file(core),
            "metric_sha256": SE.sha256_file(Path(root) / "scripts/stages/stage-1/depth_end_residual_selection/metric.py")}


def select_completion(out: Path) -> dict:
    from stages.depth_end_residual_selection import inits as I
    from stages.depth_end_residual_selection.common import ARM
    bad = {}
    rep = Path(out) / "report.json"
    if not rep.is_file() or json.loads(rep.read_text()).get("status") != "COMPLETE":
        bad["report"] = "the driver's report is not COMPLETE"
    p = Path(out) / "inits" / f"init_record_{ARM}.json"
    probs = I.record_problems(ARM, json.loads(p.read_text())) if p.is_file() else [f"no {p.name}"]
    if probs:
        bad[f"init:{ARM}"] = probs
    return bad


def _teacher() -> tuple[str, str]:
    t = _design(REPO)["teacher"]
    return t["model"], t["revision"]


def init_relay_bytes() -> int:
    """What the selection adds to the relay: the init (weights and config) and the registered margin."""
    sizes = json.loads((REPO / TRAINING_DESIGN).read_text())["arms"]["depth_end_residual"]["checkpoint_bytes"]
    return int(sizes["init_bf16"]) + (1 << 20) + GIB


VARIANT = S.Variant(
    key="DERS", plan_id="stage1.depth_end_residual_selection",
    logs=Path("logs/stages/stage-1/depth_end_residual_selection"),
    session_kind="stage1_depth_end_residual_selection",
    build_kinds={SEL: "depth_end_residual_selection"},
    train_kinds={TRAIN: ("depth_end_residual",)},
    identity_files=(DESIGN, TRAINING_DESIGN),
    artifact_spec="configs/stages/stage-1/depth_end_residual_selection/artifacts.json",
    label="DERS", grant_prefix="", scripts=SCRIPTS,
    custom={
        SEL: S.CustomKind(
            arm="depth_end_residual_selection",
            driver="scripts/stages/stage-1/depth_end_residual_selection/driver.py",
            description="DERS selection: the end-of-stack absolute residual greedy search 36 -> 16 and its "
                        "initialization",
            teacher=_teacher(), conditions=select_conditions, completion=select_completion,
            relay_need_bytes=init_relay_bytes(), evidence_bound_gib=0.5,
            local_assets=("artifacts/stages/stage-2/teacher_modes/calibration_v3",), disk_gb=150)})
STUDY = VARIANT.study()


class Authorization(SE.EngineeringAuthorization):
    """The study's artifact type: setup's ``stage1_depth_end_residual_selection`` branch loads exactly this."""
    STUDY = STUDY


def kind_conditions(kind: str, root: Path = REPO, arm: str | None = None) -> dict:
    return S.kind_conditions(VARIANT, kind, root, arm)


def launch_spec(kind: str, minutes: float = 0.0, resume_from: str | None = None, arm: str | None = None):
    return S.launch_spec(VARIANT, Authorization, kind, minutes, resume_from, arm)


def main(argv=None) -> int:
    return S.main(VARIANT, Authorization, argv, description=__doc__.split("\n")[0])


if __name__ == "__main__":
    raise SystemExit(main())
