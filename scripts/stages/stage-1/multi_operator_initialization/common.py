"""What every MOI script reads the same way: the round (``configs/stages/stage-1/multi_operator_initialization/
round.json``), its paths and its two arms. Nothing here runs a model.

MOI (multi-operator initialization, maintainer brief 2026-12-27) asks how width and depth should share the parameter
deletion at a fixed final budget. Round 1 trains two arms at the same time on one pod: the hybrid (FAA's attention +
FFN initialization to ~2.49B, then U-FL's depth to ~2.02B, recovered with MOS per logical call) and Q24 + MOS at a second
seed. Round 2 is registered only.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
CONFIGS = REPO / "configs/stages/stage-1/multi_operator_initialization"
ROUND = CONFIGS / "round.json"
DESIGN = CONFIGS / "design.json"
SEED2_DESIGN = CONFIGS / "mos_training_design_s20260801.json"
SELECTION = CONFIGS / "selection.json"
RECURRENT_CONFIG = CONFIGS / "recurrent_config_hybrid.json"
EXECUTION = CONFIGS / "execution.json"
COEFFICIENT = CONFIGS / "coefficient.json"
ARTIFACTS = CONFIGS / "artifacts.json"
LOGS = REPO / "logs/stages/stage-1/multi_operator_initialization"
PLANS = LOGS / "plans"
RESULTS = LOGS / "results"
INITS = LOGS / "inits"
STRUCTURE = PLANS / "structure.json"


class MOIError(RuntimeError):
    pass


def read_json(p: Path):
    return json.loads(Path(p).read_text())


def dumps(doc) -> str:
    return json.dumps(doc, indent=1, ensure_ascii=False) + "\n"


def write_json(p: Path, doc) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.partial")
    tmp.write_text(dumps(doc))
    os.replace(tmp, p)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def rel(p: Path, root: Path = REPO) -> str:
    p = Path(p)
    try:
        return str(p.resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(p)


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def round_doc(root: Path = REPO) -> dict:
    return read_json(Path(root) / rel(ROUND))


def source(root: Path = REPO) -> dict:
    return round_doc(root)["source"]


def hybrid_arm(root: Path = REPO) -> str:
    return round_doc(root)["arms"]["hybrid"]["name"]


def seed2(root: Path = REPO) -> dict:
    return round_doc(root)["arms"]["seed2"]


def kinds(root: Path = REPO) -> dict:
    return dict(round_doc(root)["kinds"])


RECAL_SESSION = CONFIGS / "recal_session.json"
ROBUST_DESIGN = CONFIGS / "robust_calibration.json"
ROBUST_EXCLUSION = CONFIGS / "robust_exclusion.json"


#: the robust MOS recovery recipe (maintainer decision 2026-12-29, third brief): its session terms, its training design
#: (an extra design of the hybrid arm, `depth_merge.common.EXTRA_DESIGNS`) and its frozen coefficient
ROBUST_TRAIN_SESSION = CONFIGS / "robust_train_session.json"
ROBUST_RECIPE = CONFIGS / "robust_recipe_design.json"
ROBUST_COEFFICIENT = CONFIGS / "robust_coefficient.json"


def robust_train_session(root: Path = REPO) -> dict:
    """The robust recipe's training session terms (its kind, GPU, disk); its science is `ROBUST_RECIPE`."""
    return read_json(Path(root) / rel(ROBUST_TRAIN_SESSION))


def recal_session(root: Path = REPO) -> dict:
    """Robust MOS Calibration's session terms (its kind, GPU and disk); its science is `ROBUST_DESIGN`."""
    return read_json(Path(root) / rel(RECAL_SESSION))


def pair_arms(root: Path = REPO) -> tuple[str, str]:
    """The pair session's arms in GPU order: the hybrid on GPU 0, Q24 + MOS seed 2 on GPU 1. The hybrid is first
    because the pair driver passes ONE relay prefix root, the first arm's design's, and both plans carry that root."""
    return hybrid_arm(root), seed2(root)["name"]


def source_path(key: str, root: Path = REPO) -> Path:
    return Path(root) / source(root)[key]


def ffn_scores_path(root: Path = REPO) -> Path:
    return Path(os.path.expanduser(source(root)["ffn_scores"]["path"]))


def local_store() -> Path:
    return Path(os.path.expanduser(round_doc()["storage"]["local_store"]))
