#!/usr/bin/env python3
"""depth_margin_selection's sessions (study DMS): grant, one-use artifact, launch, closeout, resume staging ($0 except
a granted launch).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_margin_selection/launch.py \\
        {budget|grant|issue|launch|closeout|position|stage-resume} --kind <kind> [--arm <arm>] ...

The kinds, on DMR1's session mechanism (`stages.depth_merge.session`; one L40S, the container disk, no network
volume), each funded by its own grant (``logs/stages/stage-1/depth_margin_selection/budget/approvals/<kind>_grant.json``):

* ``dms_generate`` (`gen_driver`): the frozen generation requests (staged with the session, bound by sha256), the
  teacher checked by its bytes; every finished chunk sealed and secured to the dev box as it appears; a later
  attempt resumes from the secured shards (``stage-resume``) and generates only the rest. Nothing to the relay.
* ``dms_resample`` (`gen_driver --manifest pairs_v5/requests_manifest.json`): round 3, the positive resamples the
  v5 candidate still needs (`generation.resample_requests`); a kind of its own because dms_generate is CLOSED.
* ``dms_select`` (`driver`): refused on the pod unless the data contract is APPROVED over its own frozen set (and
  refused here at issue: `conditions`); both searches journaled and resumable; both initializations put on the relay
  with their handoff (``relay_need_bytes``: the two inits and the margin).
* ``dms_train``: DMR1's training chain for one arm (``--arm depth_margin_grad|depth_margin_real``) exactly as SOB1's
  depth unit, its plan derived from the arm's committed init record (`depth_merge.plan`); the session's relay gate
  asks for the remaining rotation (`depth_merge.session.training_relay_need`). CLOSED 2026-12-05.
* ``dms_train_real_s20260801`` (maintainer 2026-12-07): the real-margin arm's SECOND training seed, 20260801, from the
  same untrained init, on the same chain under its own registered design (``training_design_s20260801.json``,
  `depth_merge.common.EXTRA_DESIGNS`): its plan, seeds, finals' placement (relay) and finals record are that design's;
  the first seed's design, plan and records are untouched. Its own grant.
* ``dms_mix_select`` (maintainer 2026-12-08, v1.1-mix, `mix_driver`): from R's untrained init (the Stage 1 depth
  baseline), per deletion run Keep / Alpha / Delta chosen by R's response preference margin J
  (``mix_design.json``); refused unless the data contract is APPROVED over its frozen set and R's init record and the
  baseline record are the bound bytes; a new init, if any, put on the relay with its handoff (``mix_relay_bytes``).
  Its own grant.
* ``dms_train_mix`` (maintainer 2026-12-09): v1.1-mix's single-seed recovery (seed 20260726) of the arm
  ``depth_margin_mix`` from its selected untrained init, on the same chain as R's seed-20260726 unit, under its own
  generated training design (``training_design_mix.json``, the arm's own in `depth_merge.common.ARMS`): its plan is
  R's unit with only the initialization, the arm and unit names and the paths replaced; its final stays on the relay.
  Its own grant.
* ``dms_margin_diag`` (maintainer 2026-12-11, `margin_diag_driver`): the margin-retention diagnostic -- J, P, Q and
  the preference coverage of R's two recovered seeds, v1.1-mix's recovered seed and both untrained inits on the frozen
  558 pairs with the selection's own scorer (``margin_diag_design.json``); nothing trained, selected or uploaded, the
  teacher never loaded; the driver keeps inside the billed window's deadline (``takes_deadline``). Its own grant.

Dollar amounts live in the proposals and grants, never here. ``issue`` and ``launch`` are authorization actions: a
preparation round runs ``budget`` only.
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

DESIGN = "configs/stages/stage-1/depth_margin_selection/design.json"
TRAINING_DESIGN = "configs/stages/stage-1/depth_margin_selection/training_design.json"
GEN, SEL, TRAIN = "dms_generate", "dms_select", "dms_train"
#: the real-margin arm's second training seed (maintainer 2026-12-07): a kind of its own, under its own design
TRAIN_S2 = "dms_train_real_s20260801"
SEED2_DESIGN = "configs/stages/stage-1/depth_margin_selection/training_design_s20260801.json"
#: round 3 of generation (positive resamples only), a kind of its own: dms_generate is CLOSED and its remainder void
RES = "dms_resample"
RES_MANIFEST = "data/stages/stage-1/depth_margin_selection/pairs_v5/requests_manifest.json"
#: v1.1-mix (maintainer 2026-12-08): its selection, a build-like kind of its own funded by a grant of its own
MIX = "dms_mix_select"
MIX_DESIGN = "configs/stages/stage-1/depth_margin_selection/mix_design.json"
#: v1.1-mix's single-seed recovery (maintainer 2026-12-09): a training kind of its own, under the arm's own design
TRAIN_MIX = "dms_train_mix"
MIX_TRAINING_DESIGN = "configs/stages/stage-1/depth_margin_selection/training_design_mix.json"
#: the margin-retention diagnostic (maintainer 2026-12-11): a measurement kind of its own, funded by its own grant
DIAG = "dms_margin_diag"
DIAG_DESIGN = "configs/stages/stage-1/depth_margin_selection/margin_diag_design.json"
#: the endpoint-preserving selection (maintainer brief 2026-12-14): U-FL-16 and R-FL, both inits (`fl_driver`)
FLSEL = "dms_select_fl"
FL_DESIGN = "configs/stages/stage-1/depth_margin_selection/fl_design.json"
FL_IMPORT = "logs/stages/stage-1/depth_margin_selection/fl/inherited_rounds_real_fl.json"
BASELINE_RECORD = "configs/stages/stage-1/depth_initialization_baseline.json"
SCRIPTS = tuple(f"scripts/stages/stage-1/depth_margin_selection/{n}" for n in (
    "__init__.py", "common.py", "pairs.py", "verdicts.py", "generation.py", "gen_driver.py", "freeze.py",
    "contract.py", "rows.py", "search.py", "teacher.py", "inits.py", "driver.py", "training_design.py", "plan.py",
    "analysis.py", "seed2_analysis.py", "baseline.py", "mix.py", "mix_driver.py", "mix_training.py", "margin_diag.py",
    "margin_diag_driver.py", "inherit.py", "init_check.py", "fl_driver.py", "launch.py")) + (
    "scripts/stages/stage-1/depth_merge/merge.py", "scripts/stages/stage-1/reasoning_inheritance/layer_merge.py",
    "scripts/stages/stage-1/teacher_parent_initialization/init_driver.py") + ("scripts/stages/stage-2/teacher_modes/full_search.py",
                                    "scripts/stages/stage-2/teacher_modes/tool_episodes.py",
                                    "scripts/stages/stage-2/reasoning_data/generation_adapter.py",
                                    "scripts/shared/pod/teacher_cache.py")
GIB = 2 ** 30


def _design(root: Path) -> dict:
    return json.loads((Path(root) / DESIGN).read_text())


def generate_conditions(root: Path, manifest: str = "data/stages/stage-1/depth_margin_selection/pairs_v3/"
                                                  "requests_manifest.json") -> dict:
    """The frozen request file the generation reads (its manifest's current round), by sha256: setup re-derives it
    from the staged file."""
    man_p = Path(root) / manifest
    man = json.loads(man_p.read_text())
    rnd = man["rounds"][str(man["current_round"])]
    got = SE.sha256_file(Path(root) / rnd["path"])
    if got != rnd["sha256"]:
        raise SE.AuthorizationError(f"{rnd['path']} is not the frozen round-{man['current_round']} request file")
    return {"requests_manifest_sha256": SE.sha256_file(man_p), "requests_sha256": got,
            "round": str(man["current_round"])}


def resample_conditions(root: Path) -> dict:
    """dms_resample: round 3's frozen request file (`generation.MANIFEST_V5`), by sha256."""
    return generate_conditions(root, RES_MANIFEST)


def select_conditions(root: Path) -> dict:
    """The approved data contract and its frozen set (refused unless APPROVED and complete: `contract.problems`),
    and the calibration file, by sha256."""
    from stages.depth_margin_selection import contract as C
    from stages.depth_margin_selection.pairs import ITEMS
    cpath = Path(root) / C.CONTRACT.relative_to(REPO)
    con = json.loads(cpath.read_text())
    fz = (con.get("frozen") or {}).get("path")
    items = [json.loads(x) for x in (Path(root) / ITEMS.relative_to(REPO)).open()]
    bad = C.problems(con, items, Path(root) / fz if fz else None)
    if bad:
        raise SE.AuthorizationError("the data contract refuses the selection: " + "; ".join(bad))
    return {"contract_sha256": SE.sha256_file(cpath), "frozen_sha256": con["frozen"]["sha256"],
            "items_sha256": SE.sha256_file(Path(root) / ITEMS.relative_to(REPO))}


def mix_conditions(root: Path) -> dict:
    """v1.1-mix's inputs by sha256: the approved contract and its frozen set (`select_conditions`), the mix design, the
    depth baseline's record and R's init record (what the design binds); the pod re-derives them from its staged files."""
    d = json.loads((Path(root) / MIX_DESIGN).read_text())
    rec = d["base"]["init_record"]["path"]
    for p, want in ((BASELINE_RECORD, d["base"]["baseline_record"]["sha256"]), (rec, d["base"]["init_record"]["sha256"])):
        if SE.sha256_file(Path(root) / p) != want:
            raise SE.AuthorizationError(f"{p} is not the bytes the mix design binds")
    return {**select_conditions(root), "mix_design_sha256": SE.sha256_file(Path(root) / MIX_DESIGN),
            "baseline_record_sha256": SE.sha256_file(Path(root) / BASELINE_RECORD),
            "r_init_record_sha256": SE.sha256_file(Path(root) / rec)}


def fl_conditions(root: Path) -> dict:
    """dms_select_fl's inputs by sha256: the approved contract and its frozen set (`select_conditions`), the FL design,
    R's import record and R's init record (what the import binds); the FL design must bind this tree
    (`fl_driver.fl_design_problems`). The pod re-derives them from its tracked files."""
    from stages.depth_margin_selection import fl_driver as FD
    bad = FD.fl_design_problems(Path(root))
    if bad:
        raise SE.AuthorizationError("the FL design does not bind this tree: " + "; ".join(bad))
    imp = json.loads((Path(root) / FL_IMPORT).read_text())
    return {**select_conditions(root), "fl_design_sha256": SE.sha256_file(Path(root) / FL_DESIGN),
            "import_record_sha256": SE.sha256_file(Path(root) / FL_IMPORT),
            "r_init_record_sha256": SE.sha256_file(Path(root) / imp["source"]["init_record"]["path"])}


def fl_completion(out: Path) -> dict:
    from stages.depth_margin_selection import fl_driver as FD
    return FD.completion_problems(out)


def mix_completion(out: Path) -> dict:
    from stages.depth_margin_selection import mix_driver as MD
    return MD.completion_problems(out)


def mix_relay_bytes() -> int:
    """What the selection may add to the relay: a 17-layer init (R's init scaled by 17/16, an over-estimate: the
    embedding does not grow) and its config, plus the registered 1 GiB margin."""
    sizes = json.loads((REPO / TRAINING_DESIGN).read_text())["arms"]["depth_margin_real"]["checkpoint_bytes"]
    return int(int(sizes["init_bf16"]) * 17 / 16) + (1 << 20) + GIB


def diag_conditions(root: Path) -> dict:
    """The diagnostic's inputs by sha256 (`margin_diag.conditions`): the approved contract and its frozen set, the
    calibration file and the design, every model record re-deriving the design's sources; the pod re-derives them."""
    from stages.depth_margin_selection import margin_diag as MDG
    return MDG.conditions(root)


def diag_completion(out: Path) -> dict:
    from stages.depth_margin_selection import margin_diag as MDG
    return MDG.completion_problems(out)


def generate_completion(out: Path) -> dict:
    rep = Path(out) / "report.json"
    if not rep.is_file():
        return {"report": f"no {rep}"}
    r = json.loads(rep.read_text())
    return {} if r.get("status") == "COMPLETE" and not r.get("missing") else {"requests": f"{r.get('missing')} unsealed"}


def select_completion(out: Path) -> dict:
    from stages.depth_margin_selection import inits as I
    from stages.depth_margin_selection.common import ARMS
    bad = {}
    rep = Path(out) / "report.json"
    if not rep.is_file() or json.loads(rep.read_text()).get("status") != "COMPLETE":
        bad["report"] = "the driver's report is not COMPLETE"
    for arm in ARMS:
        p = Path(out) / "inits" / f"init_record_{arm}.json"
        probs = I.record_problems(arm, json.loads(p.read_text())) if p.is_file() else [f"no {p.name}"]
        if probs:
            bad[f"init:{arm}"] = probs
    return bad


def _teacher() -> tuple[str, str]:
    t = _design(REPO)["teacher"]
    return t["model"], t["revision"]


def init_relay_bytes() -> int:
    """What the selection adds to the relay: both inits (weights and config) and the registered margin."""
    sizes = json.loads((REPO / TRAINING_DESIGN).read_text())["arms"]["depth_margin_real"]["checkpoint_bytes"]
    return 2 * (int(sizes["init_bf16"]) + (1 << 20)) + GIB


VARIANT = S.Variant(
    key="DMS", plan_id="stage1.depth_margin_selection", logs=Path("logs/stages/stage-1/depth_margin_selection"),
    session_kind="stage1_depth_margin_selection",
    build_kinds={GEN: "depth_margin_generation", SEL: "depth_margin_selection", RES: "depth_margin_resample",
                 MIX: "depth_margin_mix", DIAG: "depth_margin_diagnostic", FLSEL: "depth_margin_fl_selection"},
    train_kinds={TRAIN: ("depth_margin_grad", "depth_margin_real"), TRAIN_S2: ("depth_margin_real",),
                 TRAIN_MIX: ("depth_margin_mix",)},
    kind_designs={TRAIN_S2: SEED2_DESIGN},
    kind_files={TRAIN_S2: (SEED2_DESIGN,), MIX: (MIX_DESIGN, BASELINE_RECORD),
                TRAIN_MIX: (MIX_TRAINING_DESIGN, MIX_DESIGN), DIAG: (DIAG_DESIGN, MIX_DESIGN),
                FLSEL: (FL_DESIGN, FL_IMPORT)},
    identity_files=(DESIGN, TRAINING_DESIGN), artifact_spec="configs/stages/stage-1/depth_margin_selection/artifacts.json",
    label="DMS", grant_prefix="", scripts=SCRIPTS,
    custom={
        GEN: S.CustomKind(
            arm="depth_margin_generation", driver="scripts/stages/stage-1/depth_margin_selection/gen_driver.py",
            description="DMS generation: derived positives and injection continuations from the frozen requests",
            teacher=_teacher(), conditions=generate_conditions, completion=generate_completion, relay_need_bytes=0,
            evidence_bound_gib=1.0, local_assets=("artifacts/stages/stage-1/depth_margin_selection/requests_v3",),
            disk_gb=120),
        RES: S.CustomKind(
            arm="depth_margin_resample", driver="scripts/stages/stage-1/depth_margin_selection/gen_driver.py",
            description="DMS resampling (round 3): derived positives for the turns the existing outputs left open",
            teacher=_teacher(), conditions=resample_conditions, completion=generate_completion, relay_need_bytes=0,
            evidence_bound_gib=1.0, local_assets=("artifacts/stages/stage-1/depth_margin_selection/requests_v5",),
            disk_gb=120, driver_args=f"--manifest {RES_MANIFEST}"),
        SEL: S.CustomKind(
            arm="depth_margin_selection", driver="scripts/stages/stage-1/depth_margin_selection/driver.py",
            description="DMS selection: the gradient and real-margin greedy searches 36 -> 16 and both initializations",
            teacher=_teacher(), conditions=select_conditions, completion=select_completion,
            relay_need_bytes=init_relay_bytes(), evidence_bound_gib=0.5,
            local_assets=("artifacts/stages/stage-2/teacher_modes/calibration_v3",), disk_gb=150),
        MIX: S.CustomKind(
            arm="depth_margin_mix", driver="scripts/stages/stage-1/depth_margin_selection/mix_driver.py",
            description="v1.1-mix: Keep / Alpha / Delta per deletion run of R, chosen by R's response preference margin",
            teacher=_teacher(), conditions=mix_conditions, completion=mix_completion,
            relay_need_bytes=mix_relay_bytes(), evidence_bound_gib=0.5,
            local_assets=("artifacts/stages/stage-2/teacher_modes/calibration_v3",
                          "artifacts/stages/stage-2/teacher_modes/state_eval_hybrid_v3"), disk_gb=150),
        DIAG: S.CustomKind(
            arm="depth_margin_diagnostic", driver="scripts/stages/stage-1/depth_margin_selection/margin_diag_driver.py",
            description="DMS margin diagnostic: J, P, Q and preference coverage of R's two recovered seeds, v1.1-mix's "
                        "recovered seed and both inits on the frozen pairs (nothing trained or uploaded)",
            teacher=_teacher(), conditions=diag_conditions, completion=diag_completion, relay_need_bytes=0,
            evidence_bound_gib=0.5, local_assets=("artifacts/stages/stage-2/teacher_modes/calibration_v3",),
            disk_gb=100, takes_deadline=True),
        FLSEL: S.CustomKind(
            arm="depth_margin_fl_selection", driver="scripts/stages/stage-1/depth_margin_selection/fl_driver.py",
            description="DMS-FL selection: U-FL-16 (uniform, endpoints kept) and R-FL (R's real-margin search with the "
                        "first and last teacher block protected; R's rounds 1-13 imported) and both initializations",
            teacher=_teacher(), conditions=fl_conditions, completion=fl_completion,
            relay_need_bytes=init_relay_bytes(), evidence_bound_gib=0.5,
            local_assets=("artifacts/stages/stage-2/teacher_modes/calibration_v3",), disk_gb=150)})
STUDY = VARIANT.study()


class Authorization(SE.EngineeringAuthorization):
    """The study's artifact type: setup's ``stage1_depth_margin_selection`` branch loads exactly this."""
    STUDY = STUDY


def kind_conditions(kind: str, root: Path = REPO, arm: str | None = None) -> dict:
    return S.kind_conditions(VARIANT, kind, root, arm)


def launch_spec(kind: str, minutes: float = 0.0, resume_from: str | None = None, arm: str | None = None):
    return S.launch_spec(VARIANT, Authorization, kind, minutes, resume_from, arm)


def main(argv=None) -> int:
    return S.main(VARIANT, Authorization, argv, description=__doc__.split("\n")[0])


if __name__ == "__main__":
    raise SystemExit(main())
