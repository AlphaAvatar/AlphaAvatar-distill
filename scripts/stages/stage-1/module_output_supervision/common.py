"""What every module-output supervision (study MOS) script reads the same way: the round's hand-written parameters
(``configs/stages/stage-1/module_output_supervision/round.json``), the files this round generates, the source arm's
records (FAA's Q24: design, plan, init record, finals record, training run, analysis) and small helpers. Nothing
here runs a model.

Experiment parameters live in the round's configuration, never in ``src/aadistill`` (AGENTS.md P3): the arm, the
points, the seed, the diagnostic's batches and rules, the kinds and the storage roots are read from ``round.json``.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
CONFIGS = REPO / "configs/stages/stage-1/module_output_supervision"
ROUND = CONFIGS / "round.json"
#: the round's training design (SOB1's design schema, so SOB1's phase-2 chain and DMR1's session bind it)
DESIGN = CONFIGS / "design.json"
#: the frozen coefficient: written only by `diagnostic.py freeze` after the maintainer's review of the diagnostic
COEFFICIENT = CONFIGS / "coefficient.json"
EXECUTION = CONFIGS / "execution.json"
#: the maintainer's later revision of the coefficient's decision rule (r1, 2026-12-26): never part of the design, so the
#: sealed measurement keeps its own identity (`diagnostic.revise`)
REVISION = CONFIGS / "rule_revision.json"
#: the minimal GPU check of the revision's open joint / split item (kind ``mos_numerics``, `numerics_driver`): its own
#: registered design, outside round.json and design.json for the same reason
NUMERICS = CONFIGS / "numerics.json"
LOGS = REPO / "logs/stages/stage-1/module_output_supervision"
DOCS = REPO / "docs/stages/stage-1/module_output_supervision"
RESULTS = LOGS / "results"
#: the plan before the coefficient is frozen: every field but the coefficient (`plans.py`)
EXPECTED_PLANS = LOGS / "plans/expected"
#: the plan with a PROPOSED coefficient, for review only (`plans.py review`): never the formal plan, never issued
REVIEW_PLANS = LOGS / "plans/review"


class MOSError(RuntimeError):
    pass


def read_json(p: Path):
    return json.loads(Path(p).read_text())


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(p: Path, doc) -> None:
    """Atomically (a partial file never stands where a reader looks)."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name("." + p.name + ".partial")
    tmp.write_text(dumps(doc))
    tmp.replace(p)


def rel(p: Path) -> str:
    """Repo-relative when the path is inside the repository; any other path as it is."""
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


def arm(root: Path = REPO) -> str:
    return round_doc(root)["arm"]["name"]


def seed(root: Path = REPO) -> int:
    return int(round_doc(root)["seed"])


def unit(root: Path = REPO) -> str:
    return f"{arm(root)}-s{seed(root)}"


def kinds(root: Path = REPO) -> dict:
    return round_doc(root)["kinds"]


def source(root: Path = REPO) -> dict:
    return round_doc(root)["source"]


def source_path(key: str, root: Path = REPO) -> Path:
    return Path(root) / source(root)[key]


def source_plan(root: Path = REPO) -> dict:
    return read_json(source_path("training_plan", root))


def source_unit(root: Path = REPO) -> dict:
    s = source(root)
    return next(u for u in source_plan(root)["units"] if u["unit"] == s["unit"])


def module_output_spec(root: Path = REPO, weight=None) -> dict:
    """The term's configuration as a unit config carries it (``loss.module_output``), with ``weight`` -- None until
    the coefficient is frozen (the trainer refuses None)."""
    m = round_doc(root)["arm"]["module_output"]
    return {"weight": weight, **{k: m[k] for k in ("points", "layers", "rows", "error", "combine")}}


def frozen_coefficient(root: Path = REPO) -> dict | None:
    """The frozen coefficient record (`diagnostic.py freeze`), or None while it is not frozen."""
    p = Path(root) / rel(COEFFICIENT)
    return read_json(p) if p.is_file() else None
