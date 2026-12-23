#!/usr/bin/env python3
"""FFN / attention allocation's sessions (study FAA): grant, one-use artifact, launch, closeout, resume staging ($0
except a granted launch).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/ffn_attention_allocation/launch.py \\
        {budget|grant|issue|launch|closeout|position|stage-resume} --kind <kind> [--arm <arm>] ...

Two kinds on DMR1's session mechanism (`stages.depth_merge.session`; the container disk, no network volume), each
funded by its own grant (``logs/stages/stage-1/ffn_attention_allocation/budget/approvals/<kind>_grant.json``) --
NONE EXISTS; the round is READY_FOR_REVIEW:

* ``faa_build`` (one L40S, `build_driver`): both arms' initializations from the original teacher (one FFN statistics
  pass shared by four sizes, two FFN gates, the attention gate and the re-measured table), checked, a vLLM smoke check
  each, put on the relay with their records (``relay_need_bytes``: both inits, their mappings and the margin);
* ``faa_train`` (two L40S on ONE pod, a pair kind): both arms trained at the same time, one independent single-GPU
  training process each (`depth_merge.pair_driver` around `depth_merge.train_driver`, SOB1's FFN + attention recipe),
  released together by the start barrier; each arm's final made durable and evaluated in both modes on its own GPU.
  With ``--arm`` the kind runs one arm alone -- only a later attempt that resumes an arm the pair released (failure
  recovery), never the first training.

The issue runs each kind's own pre-issue checks (`readiness`, ``Variant.issue_checks``): for ``faa_train`` the
formal plans derived from the adopted init records and their check against the expected plans; an expected plan is
never issued. Dollar amounts live in the proposals and grants, never here. ``issue`` and ``launch`` are authorization
actions: a preparation round runs ``budget`` only.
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
from stages.ffn_attention_allocation import common as C  # noqa: E402

ROUND = "configs/stages/stage-1/ffn_attention_allocation/round.json"
DESIGN = "configs/stages/stage-1/ffn_attention_allocation/design.json"
SELECTION = "configs/stages/stage-1/ffn_attention_allocation/selection.json"
STRUCTURES = "logs/stages/stage-1/ffn_attention_allocation/plans/structures.json"
BUILD, TRAIN = C.kinds()["build"], C.kinds()["train"]
ARMS = C.arm_names()
GIB = 2 ** 30
SCRIPTS = tuple(f"scripts/stages/stage-1/ffn_attention_allocation/{n}" for n in (
    "__init__.py", "common.py", "structures.py", "selection.py", "design.py", "plans.py", "inits.py", "baseline.py",
    "build_driver.py", "quote.py", "readiness.py", "launch.py")) + (
    "scripts/stages/stage-1/single_operator_budget/phase1_driver.py",
    "scripts/stages/stage-1/single_operator_budget/structures.py",
    "scripts/stages/stage-2/teacher_modes/full_search.py", "scripts/shared/pod/teacher_cache.py")


def _design(root: Path) -> dict:
    return json.loads((Path(root) / DESIGN).read_text())


def build_conditions(root: Path) -> dict:
    """The records the build artifact binds by sha256 (setup re-derives them from the pod's checkout): the round, its
    design, the selection (the attention heads and the FFN gates) and the structures."""
    return {"round_sha256": SE.sha256_file(Path(root) / ROUND), "design_sha256": SE.sha256_file(Path(root) / DESIGN),
            "selection_sha256": SE.sha256_file(Path(root) / SELECTION),
            "structures_sha256": SE.sha256_file(Path(root) / STRUCTURES)}


def build_completion(out: Path) -> dict:
    """Why the build session is not complete on its secured files (empty when it is): the driver's report COMPLETE,
    each arm's init record legal (`inits.record_problems`: products durable, gates, heads, smoke check)."""
    from stages.ffn_attention_allocation import inits as I
    bad = {}
    rep = Path(out) / "report.json"
    if not rep.is_file() or json.loads(rep.read_text()).get("status") != "COMPLETE":
        bad["report"] = "the driver's report is not COMPLETE"
    for arm in ARMS:
        p = Path(out) / arm / "init_record.json"
        sp = Path(out) / arm / "checks" / I.SMOKE
        smoke = json.loads(sp.read_text()) if sp.is_file() else {}
        probs = (I.record_problems(arm, json.loads(p.read_text()), smoke=smoke) if p.is_file()
                 else [f"no {arm}/init_record.json"])
        if probs:
            bad[f"init:{arm}"] = probs
    return bad


def _teacher() -> tuple[str, str]:
    t = _design(REPO)["teacher"]
    return t["model"], t["revision"]


def init_relay_bytes() -> int:
    """What the build adds to the relay: both arms' bf16 inits (weights and config), their mappings and the margin."""
    st = json.loads((REPO / STRUCTURES).read_text())["arms"]
    return int(sum(int(st[a]["checkpoint_bytes"]["init_bf16"]) + 4 * (1 << 20) for a in ARMS)) + GIB


def build_ready(arm: str | None, request: dict | None = None) -> dict:
    from stages.ffn_attention_allocation import readiness as R
    return R.build_ready(arm, request or {})


def train_ready(arm: str | None, request: dict | None = None) -> dict:
    from stages.ffn_attention_allocation import readiness as R
    return R.train_ready(arm, request or {})


def _pair_disk_gb() -> int:
    """The pair pod's Container Disk the round registers (``round.json :: gpu.container_disk_gb.train_pair``), checked
    against the derived peak by the storage plan (`quote.container_disk`)."""
    return int(C.round_doc()["gpu"]["container_disk_gb"]["train_pair"])


VARIANT = S.Variant(
    key="FAA", plan_id="stage1.ffn_attention_allocation", logs=Path("logs/stages/stage-1/ffn_attention_allocation"),
    session_kind="stage1_ffn_attention_allocation",
    build_kinds={BUILD: "ffn_attention_allocation"},
    train_kinds={TRAIN: ARMS},
    pair_kinds={TRAIN: ARMS},
    pair_disk_gb={TRAIN: _pair_disk_gb()},
    identity_files=(ROUND, DESIGN, SELECTION, STRUCTURES),
    artifact_spec="configs/stages/stage-1/ffn_attention_allocation/artifacts.json",
    label="FAA", grant_prefix="", scripts=SCRIPTS,
    issue_checks={BUILD: build_ready, TRAIN: train_ready},
    custom={
        BUILD: S.CustomKind(
            arm="ffn_attention_allocation",
            driver="scripts/stages/stage-1/ffn_attention_allocation/build_driver.py",
            description="FAA build: both arms' FFN + attention initializations from the original teacher (FFN 3,200 / "
                        "24 heads and 4,480 / 8 heads), gated, checked, smoke-loaded in vLLM and put on the relay",
            teacher=_teacher(), conditions=build_conditions, completion=build_completion,
            relay_need_bytes=init_relay_bytes(), evidence_bound_gib=0.5,
            local_assets=("artifacts/stages/stage-2/teacher_modes/calibration_v3",
                          "artifacts/stages/stage-2/teacher_modes/state_eval_hybrid_v3"),
            disk_gb=int(C.round_doc()["gpu"]["container_disk_gb"]["build"]),
            driver_args="--vllm-python /opt/vllm/bin/python")})
STUDY = VARIANT.study()


class Authorization(SE.EngineeringAuthorization):
    """The study's artifact type: setup's ``stage1_ffn_attention_allocation`` branch loads exactly this."""
    STUDY = STUDY


def kind_conditions(kind: str, root: Path = REPO, arm: str | None = None) -> dict:
    return S.kind_conditions(VARIANT, kind, root, arm)


def launch_spec(kind: str, minutes: float = 0.0, resume_from: str | None = None, arm: str | None = None):
    return S.launch_spec(VARIANT, Authorization, kind, minutes, resume_from, arm)


def main(argv=None) -> int:
    return S.main(VARIANT, Authorization, argv, description=__doc__.split("\n")[0])


if __name__ == "__main__":
    raise SystemExit(main())
