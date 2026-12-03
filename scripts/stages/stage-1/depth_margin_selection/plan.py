#!/usr/bin/env python3
"""Each new arm's training plan: DMR1's derivation (`depth_merge.plan`) from the arm's committed init record ($0).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_margin_selection/plan.py \\
        adopt --arm depth_margin_grad --from <the selection session's secured store/out>
    ... plan.py --arm depth_margin_grad --init-record logs/stages/stage-1/depth_margin_selection/inits/<arm>/init_record.json --write

The unit is SOB1's depth unit of seed 20260726 (the plan the training design pins by sha256) with only
``training.changed_fields`` replaced -- the run name, the student path, the output directory and the initialization's
lineage (its ``model.safetensors`` sha256 and the init record's path and sha256); every other field (pack, data
order, packing, context, losses, optimizer, schedule, batch, trainable parameters, evaluation, save points) is
compared and must be D's (`depth_merge.plan.derive`). The init record must be COMPLETE and durable
(`inits.record_problems`); until it exists there is no plan.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_margin_selection.common import ARMS, LOGS, DMSError  # noqa: E402


def init_record_path(arm: str) -> Path:
    """Where closeout commits an arm's init record (from the selection session's secured evidence)."""
    return LOGS / "inits" / arm / "init_record.json"


def adopt(arm: str, secured_out: Path) -> Path:
    """The selection session's secured init record of ``arm`` (``<scr>/store/out/inits/init_record_<arm>.json``)
    copied into the repository where the plan derivation reads it -- only when it is COMPLETE and durable
    (`inits.record_problems`), never over a different committed record."""
    import json
    import shutil
    from stages.depth_margin_selection import inits as I
    src = Path(secured_out) / "inits" / f"init_record_{arm}.json"
    rec = json.loads(src.read_text())
    bad = I.record_problems(arm, rec)
    if bad:
        raise DMSError(f"{src}: not adoptable: {bad}")
    dest = init_record_path(arm)
    if dest.is_file() and dest.read_bytes() != src.read_bytes():
        raise DMSError(f"{dest} already holds another init record; refusing to replace it")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    return dest


def derive(arm: str, init_record: Path) -> dict:
    from stages.depth_merge import plan as PL
    if arm not in ARMS:
        raise DMSError(f"{arm!r} is not an arm of this experiment ({ARMS})")
    return PL.derive(arm, Path(init_record))


def out_path(arm: str) -> Path:
    from stages.depth_merge import plan as PL
    return PL.out_path(arm)


def main(argv=None) -> int:
    from stages.depth_merge import plan as PL
    a = list(sys.argv[1:] if argv is None else argv)
    if a[:1] == ["adopt"]:
        import argparse
        ap = argparse.ArgumentParser(prog="plan.py adopt")
        ap.add_argument("--arm", required=True, choices=ARMS)
        ap.add_argument("--from", dest="src", required=True, help="the selection session's secured <scr>/store/out")
        x = ap.parse_args(a[1:])
        print(adopt(x.arm, Path(x.src)))
        return 0
    return PL.main(a)


if __name__ == "__main__":
    raise SystemExit(main())
