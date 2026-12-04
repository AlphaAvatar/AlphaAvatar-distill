"""Paths, identities and small helpers shared by the depth_residual_selection scripts (Stage 1).

The experiment adds a fourth way of choosing the 16 of the teacher's 36 blocks a depth-only student keeps, beside
the registered KL greedy search (D) and depth_margin_selection's signed-gradient and real-margin searches: the same
greedy search scored by the LOCAL WINDOW RESIDUAL-UPDATE ERROR of bypassing a block in the current student
(`metric`). Everything here is the experiment's application layer; the reusable mechanism is
`aadistill.initialization.statistics.window_residual`.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_margin_selection.common import canonical, read_json, sha256_bytes, sha256_file  # noqa: E402,F401

DESIGN = REPO / "configs/stages/stage-1/depth_residual_selection/design.json"
TRAINING_DESIGN = REPO / "configs/stages/stage-1/depth_residual_selection/training_design.json"
LOGS = REPO / "logs/stages/stage-1/depth_residual_selection"
DOCS = REPO / "docs/stages/stage-1/depth_residual_selection"
#: the new arm (one training seed) and the conditions it is compared with
ARM = "depth_residual"
ARMS = (ARM,)
CONTROL = "depth_only"                      #: SOB1's KL-selected depth student, D
DMS_GRAD, DMS_REAL = "depth_margin_grad", "depth_margin_real"


class DRSError(RuntimeError):
    pass


def design() -> dict:
    return read_json(DESIGN)


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(REPO))
