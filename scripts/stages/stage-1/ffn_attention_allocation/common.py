"""What every FFN / attention allocation (study FAA) script reads the same way: the round's hand-written parameters
(``configs/stages/stage-1/ffn_attention_allocation/round.json``), the files this round generates from them, the
central comparator's files (SOB1's FFN + attention arm), and small helpers. Nothing here runs a model.

Experiment parameters live in the round's configuration, never in ``src/aadistill`` (AGENTS.md P3): the arms'
geometry, the seed, the kinds, the storage roots and the central comparator are read from ``round.json``.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
CONFIGS = REPO / "configs/stages/stage-1/ffn_attention_allocation"
ROUND = CONFIGS / "round.json"
#: the round's training design (SOB1's design schema, so SOB1's phase-2 chain and DMR1's session bind it)
DESIGN = CONFIGS / "design.json"
#: the selections: attention from the journal's full score table, the FFN steps and their gates
SELECTION = CONFIGS / "selection.json"
LOGS = REPO / "logs/stages/stage-1/ffn_attention_allocation"
DOCS = REPO / "docs/stages/stage-1/ffn_attention_allocation"
#: the two structures from the real model implementation (SOB1's structures schema, where SOB1's chain reads it)
STRUCTURES = LOGS / "plans/structures.json"
RESULTS = LOGS / "results"
#: the plans before the initializations exist: every field but the initialization's identity (`plans.py`)
EXPECTED_PLANS = LOGS / "plans/expected"
#: where a built initialization's record is adopted on the dev box (the formal plan binds it)
INITS = LOGS / "inits"


class FAAError(RuntimeError):
    pass


def read_json(p: Path):
    return json.loads(Path(p).read_text())


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def write_json(p: Path, doc) -> None:
    """Atomically (a partial file never stands where a reader looks)."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name("." + p.name + ".partial")
    tmp.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    tmp.replace(p)


def rel(p: Path) -> str:
    """Repo-relative when the path is inside the repository; any other path as it is (a test's copy, the dev box)."""
    p = Path(p)
    if not p.is_absolute():
        return str(p)
    try:
        return str(p.resolve().relative_to(REPO.resolve()))
    except ValueError:
        return str(p)


def dumps(doc) -> str:
    return json.dumps(doc, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def round_doc(root: Path = REPO) -> dict:
    return read_json(Path(root) / rel(ROUND))


def arms(root: Path = REPO) -> dict:
    """arm -> its round entry, in the round's order (the first is trained on GPU 0)."""
    return round_doc(root)["arms"]


def arm_names(root: Path = REPO) -> tuple[str, ...]:
    return tuple(arms(root))


def seed(root: Path = REPO) -> int:
    return int(round_doc(root)["seed"])


def unit_of(arm: str, root: Path = REPO) -> str:
    return f"{arm}-s{seed(root)}"


def central(root: Path = REPO) -> dict:
    return round_doc(root)["central"]


def kinds(root: Path = REPO) -> dict:
    return round_doc(root)["kinds"]


def central_design(root: Path = REPO) -> dict:
    return read_json(Path(root) / central(root)["design"])


def central_plan(root: Path = REPO) -> dict:
    return read_json(Path(root) / central(root)["training_plan"])


def central_unit(root: Path = REPO) -> dict:
    c = central(root)
    return next(u for u in central_plan(root)["units"] if u["unit"] == c["unit"])


def geometry_overrides(arm: str, root: Path = REPO) -> dict:
    """The arm's geometry over the teacher's config: its FFN width and query heads (everything else the teacher's)."""
    return dict(arms(root)[arm]["geometry"])
