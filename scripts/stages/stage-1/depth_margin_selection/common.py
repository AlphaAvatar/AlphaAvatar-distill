"""Paths, identities and small helpers shared by the depth_margin_selection scripts (Stage 1).

The experiment compares three ways of choosing the 16 of the teacher's 36 blocks a depth-only student keeps: the
registered KL greedy search (D, reused), the same greedy search scored by the signed first-order gradient of a fixed
positive-vs-negative response margin, and the same greedy search scored by that margin's real bypass damage.
Everything here is the experiment's application layer; the reusable mechanism is
`aadistill.initialization.statistics.response_margin`.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

DESIGN = REPO / "configs/stages/stage-1/depth_margin_selection/design.json"
LOGS = REPO / "logs/stages/stage-1/depth_margin_selection"
DATA = REPO / "data/stages/stage-1/depth_margin_selection"
DOCS = REPO / "docs/stages/stage-1/depth_margin_selection"
#: the two new arms (one training seed each) and the reused control
ARM_GRAD = "depth_margin_grad"
ARM_REAL = "depth_margin_real"
ARMS = (ARM_GRAD, ARM_REAL)
CONTROL = "depth_only"                      #: SOB1's KL-selected depth student, D


class DMSError(RuntimeError):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(p: Path):
    return json.loads(Path(p).read_text())


def design() -> dict:
    return read_json(DESIGN)


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(REPO))
