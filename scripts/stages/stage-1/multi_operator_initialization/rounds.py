"""MOI's numbered rounds after round 1: where each round's records live and what its kinds and arms are called.

Round 2 (W24 / W16 / D24 at ~1.66B) and round 3 (~1.39B from round 2's untrained W24 init) run the same chain
(`round2_structure`, `round2`, `r2_prep_driver`, `round2_calibration`, `round2_quote`, `round2_analysis`); a `Round`
names one round's files, so the chain takes it as an argument instead of hardcoding round 2's paths. The round's
science (start, candidates, comparisons, storage roots) is its ``round<n>.json``; this module holds no figure.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from stages.multi_operator_initialization import common as C

_ARM = re.compile(r"^moi_r(\d+)_")


@dataclass(frozen=True)
class Round:
    n: int

    @property
    def config_path(self) -> Path:
        """The round's registered science (``configs/.../round<n>.json``)."""
        return C.CONFIGS / f"round{self.n}.json"

    @property
    def configs_dir(self) -> Path:
        """The candidates' designs, coefficient records and model configs."""
        return C.CONFIGS / f"round{self.n}"

    @property
    def plans_dir(self) -> Path:
        return C.PLANS / f"round{self.n}"

    @property
    def selection_path(self) -> Path:
        return C.CONFIGS / f"round{self.n}_selection.json"

    @property
    def structure_path(self) -> Path:
        return self.plans_dir / "structure.json"

    @property
    def label(self) -> str:
        """The prefix of the round's arm names and kinds (``moi_r<n>``)."""
        return f"moi_r{self.n}"

    @property
    def kinds(self) -> dict[str, str]:
        return {"prep": f"{self.label}_prep", "train": f"{self.label}_train"}

    def arm_name(self, q: int, f: int, blocks: int, logical: int) -> str:
        """A candidate's arm name from its structure (``moi_r<n>_ffn<F>_q<Q>[_u<blocks>]``)."""
        return f"{self.label}_ffn{f}_q{q}" + (f"_u{blocks}" if blocks < logical else "")

    def doc(self, root: Path = C.REPO) -> dict:
        return C.read_json(Path(root) / C.rel(self.config_path))


ROUND2 = Round(2)
ROUND3 = Round(3)
ROUNDS = {2: ROUND2, 3: ROUND3}


def get(n: int) -> Round:
    if int(n) not in ROUNDS:
        raise C.MOIError(f"MOI has no registered round {n} (rounds: {sorted(ROUNDS)})")
    return ROUNDS[int(n)]


def of_arm(arm: str) -> Round:
    """The round an arm belongs to, from its name (``moi_r<n>_...``)."""
    m = _ARM.match(str(arm))
    if not m:
        raise C.MOIError(f"{arm!r} is not a numbered-round MOI arm")
    return get(int(m.group(1)))


def of_kind(kind: str) -> Round:
    """The round of a kind (``moi_r<n>_prep`` / ``moi_r<n>_train``)."""
    for r in ROUNDS.values():
        if kind in r.kinds.values():
            return r
    raise C.MOIError(f"{kind!r} is not a numbered-round MOI kind")
