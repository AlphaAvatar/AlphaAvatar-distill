#!/usr/bin/env python3
"""P1's measurement session (study P1-DRI): grant, one-use artifact, launch, closeout ($0 except a granted launch).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_reasoning_importance/launch.py \\
        {budget|grant|issue|launch|closeout|position|stage-resume} --kind p1_dri_measure ...

One session kind, ``p1_dri_measure``, one L40S on the container disk (no network volume), funded by a grant of its
own (``logs/stages/stage-1/depth_reasoning_importance/budget/approvals/p1_dri_measure_grant.json``): `driver.py` on
the frozen probe data -- the teacher's gradient importance for every block, the 36 single-block deletions, the scaled
updates -- each unit secured to the dev box as it completes. Nothing goes to the relay; no weight is produced.

The mechanism and its gates are DMR1's (`stages.depth_merge.session`, a `CustomKind`); dollar amounts live in the
proposal and the grant, never here.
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

KIND = "p1_dri_measure"
ARM = "depth_reasoning_importance"
DESIGN = "configs/stages/stage-1/depth_reasoning_importance/design.json"
SCRIPTS = tuple(f"scripts/stages/stage-1/depth_reasoning_importance/{n}"
                for n in ("__init__.py", "probes.py", "build_data.py", "measure.py", "driver.py", "analysis.py",
                          "launch.py"))


def conditions(root: Path) -> dict:
    """The frozen probe data the session reads, by the design's pinned sha256 (setup re-derives these from the pod's
    checkout: the design is an identity file, the data files are hashed here)."""
    d = json.loads((Path(root) / DESIGN).read_text())
    dd = Path(root) / d["data"]["dir"]
    out = {}
    for n in ("manifest.json", "items.jsonl", "problems.jsonl"):
        got = SE.sha256_file(dd / n)
        if got != d["data_identity"][n]:
            raise SE.AuthorizationError(f"{d['data']['dir']}/{n} is not the design's pinned bytes")
        out[f"data:{n}"] = got
    return out


def completion(out: Path) -> dict:
    """Every unit of the design present among the secured records, complete, under one identity, and the driver's
    report COMPLETE."""
    from stages.depth_reasoning_importance import driver as DRV
    d = json.loads((REPO / DESIGN).read_text())
    problems = {}
    rep = Path(out) / "report.json"
    if not rep.is_file():
        problems["report"] = f"no {rep}"
    elif json.loads(rep.read_text()).get("status") != "COMPLETE":
        problems["report"] = f"the driver's report says {json.loads(rep.read_text()).get('status')}"
    got, idents = set(), set()
    for p in sorted((Path(out) / "records/units").glob("*.json")):
        r = json.loads(p.read_text())
        if r.get("complete") is True and r.get("schema") == DRV.SCHEMA:
            got.add(r["unit"])
            idents.add(json.dumps(r["identity"], sort_keys=True))
    missing = [u for u in DRV.unit_names(d) if u not in got]
    if missing:
        problems["units"] = f"{len(missing)} units not secured, e.g. {missing[:4]}"
    if len(idents) > 1:
        problems["identity"] = f"the secured units carry {len(idents)} different identities"
    return problems


def _teacher() -> tuple[str, str]:
    t = json.loads((REPO / DESIGN).read_text())["teacher"]
    return t["model"], t["revision"]


VARIANT = S.Variant(
    key="P1-DRI", plan_id="stage1.depth_reasoning_importance", logs=Path("logs/stages/stage-1/depth_reasoning_importance"),
    session_kind="stage1_depth_reasoning_importance", build_kinds={KIND: ARM}, identity_files=(DESIGN,),
    artifact_spec="configs/stages/stage-1/depth_reasoning_importance/artifacts.json", label="P1",
    grant_prefix="", scripts=SCRIPTS,
    custom={KIND: S.CustomKind(
        arm=ARM, driver="scripts/stages/stage-1/depth_reasoning_importance/driver.py",
        description=("P1: the teacher's gradient reasoning importance for every block, against its 36 real "
                     "single-block deletions, on the frozen probe data"),
        teacher=_teacher(), conditions=conditions, completion=completion, relay_need_bytes=0,
        evidence_bound_gib=0.5, disk_gb=120)})
STUDY = VARIANT.study()


class Authorization(SE.EngineeringAuthorization):
    """The study's artifact type: setup's ``stage1_depth_reasoning_importance`` branch loads exactly this."""
    STUDY = STUDY


def kind_conditions(kind: str, root: Path = REPO, arm: str | None = None) -> dict:
    return S.kind_conditions(VARIANT, kind, root, arm)


def launch_spec(kind: str, minutes: float = 0.0, resume_from: str | None = None, arm: str | None = None):
    return S.launch_spec(VARIANT, Authorization, kind, minutes, resume_from, arm)


def main(argv=None) -> int:
    return S.main(VARIANT, Authorization, argv, description=__doc__.split("\n")[0])


if __name__ == "__main__":
    raise SystemExit(main())
