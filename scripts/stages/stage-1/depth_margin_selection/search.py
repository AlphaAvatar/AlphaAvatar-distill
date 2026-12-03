"""The two greedy depth searches of depth_margin_selection, on ONE margin objective; the round journal and resume.

Both searches start from the full teacher, remove one block per round and re-score every surviving block on the
CURRENT model until ``keep`` blocks remain. Candidate eligibility (every surviving block, none protected), the tie
rule (lowest score, then the lower index), the bypass (`contribution.bypassed_blocks`) and the round loop are the KL
search's own (`contribution.greedy_removal`); only the score differs:

* ``grad`` -- ``I_l = dJ/dg_l`` at ``g = 1`` for each surviving block (`response_margin.residual_gates`), one
  forward and one backward per packed row of the fixed weighted objective; both responses of every pair enter it.
  The block with the smallest signed ``I_l`` is removed. No absolute value, no KL or real-deletion re-screen.
* ``real`` -- ``J(S) - J(S without l)`` measured by bypassing ``l`` (`captured_block_inputs` /
  `resumed_after_block`: only the blocks after ``l`` are recomputed, exactly as the KL search does). The block with
  the smallest damage is removed.

``J = Σ_rows Σ_responses coef * Σ log p`` (`rows.row_specs`), computed per row with each negative branched from its
positive's context (`response_margin`). Each committed round is appended to the journal with the search's identity;
a restart replays the journal's rounds after checking them against the greedy rule and the identity, and continues.
The real search re-scores the last replayed choice and must reproduce it exactly (forwards are bitwise repeatable);
the gradient search records that re-score's difference (bf16 backward is not bitwise repeatable, P1) and does not
gate on it.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from stages.depth_margin_selection.common import DMSError, canonical, sha256_bytes

JOURNAL_SCHEMA = "aadistill.stage1.depth_margin_selection.journal/v1"
OBJECTIVES = ("grad", "real")


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class Layout:
    """A row moved to the device once: its branched layout and its responses' coefficients."""
    layout: Any
    responses: list
    coef: torch.Tensor


class MarginScorer:
    def __init__(self, adapter, model, specs, coef: dict, *, device=None, chunk: int = 1024):
        from aadistill.initialization.statistics.response_margin import branched_row
        self.adapter, self.model, self.chunk = adapter, model, int(chunk)
        self.n_layers = len(adapter.blocks(model))
        dev = device or next(model.parameters()).device
        self.rows = []
        for s in specs:
            if not s.responses:
                continue
            c = torch.tensor([coef[o] for o in s.owners], dtype=torch.float64, device=dev)
            self.rows.append(Layout(layout=branched_row(s.ids, s.branches, device=dev), responses=s.responses,
                                    coef=c))
        if not self.rows:
            raise DMSError("no row carries a scored pair")
        self.last: dict = {}

    # -- the objective -------------------------------------------------------------------------------------------

    def _row_j(self, r: Layout, *, checkpoint: bool = False) -> torch.Tensor:
        from aadistill.initialization.statistics.response_margin import response_logprob_sums
        s = response_logprob_sums(self.adapter, self.model, r.layout, r.responses, chunk=self.chunk,
                                  checkpoint=checkpoint)
        return (r.coef * s.sums.to(torch.float64)).sum()

    @torch.no_grad()
    def objective(self, skip=frozenset()) -> float:
        from aadistill.initialization.statistics.contribution import bypassed_blocks
        with bypassed_blocks(self.model, set(skip)):
            return float(sum(float(self._row_j(r)) for r in self.rows))

    # -- the real search -----------------------------------------------------------------------------------------

    @torch.no_grad()
    def real_round(self, skipped, candidates) -> list[float]:
        """``J(S) - J(S without c)`` per candidate, the prefix of each candidate reused from one capture forward."""
        from aadistill.initialization.statistics.contribution import (captured_block_inputs, has_suffix,
                                                                      resumed_after_block, bypassed_blocks)
        skipped = set(skipped)
        j_cur, j_after = 0.0, {int(c): 0.0 for c in candidates}
        for r in self.rows:
            with captured_block_inputs(self.model, skipped) as store:
                j_cur += float(self._row_j(r))
            for c in candidates:
                c = int(c)
                if has_suffix(self.n_layers, skipped, c):
                    with resumed_after_block(self.model, skipped, c, store[c]):
                        j_after[c] += float(self._row_j(r))
                else:
                    with bypassed_blocks(self.model, skipped | {c}):
                        j_after[c] += float(self._row_j(r))
        self.last = {"J_current": j_cur, "J_after": {str(c): v for c, v in j_after.items()}}
        return [j_cur - j_after[int(c)] for c in candidates]

    # -- the gradient search -------------------------------------------------------------------------------------

    def grad_round(self, skipped, candidates, *, checkpoint: bool = True) -> list[float]:
        """``dJ/dg_c`` per candidate: one forward and one backward per row through gates on the surviving blocks."""
        from aadistill.initialization.statistics.contribution import bypassed_blocks
        from aadistill.initialization.statistics.response_margin import residual_gates
        skipped = set(skipped)
        kept = [i for i in range(self.n_layers) if i not in skipped]
        total = torch.zeros(len(kept), dtype=torch.float64)
        j_cur = 0.0
        with bypassed_blocks(self.model, skipped):
            for r in self.rows:
                with torch.enable_grad(), residual_gates(self.adapter, self.model, checkpoint=checkpoint) as g:
                    j = self._row_j(r, checkpoint=checkpoint)
                    j.backward()
                total += g.grad.detach().to("cpu", torch.float64)
                j_cur += float(j.detach())
        by_block = {b: float(total[k]) for k, b in enumerate(kept)}
        self.last = {"J_current": j_cur, "gate_gradient": {str(b): v for b, v in by_block.items()}}
        return [by_block[int(c)] for c in candidates]


# ---- the journal -----------------------------------------------------------------------------------------------

def identity(objective: str, terms: dict) -> dict:
    """What the journal's rounds are bound to: the objective, the data, the packing, the teacher and the code."""
    if objective not in OBJECTIVES:
        raise DMSError(f"objective {objective!r} is not one of {OBJECTIVES}")
    body = {"objective": objective, **terms}
    return {**body, "identity_sha256": sha256_bytes(canonical(body).encode())}


def read_journal(path: Path, ident: dict) -> list[dict]:
    if not Path(path).is_file():
        return []
    doc = json.loads(Path(path).read_text())
    if doc.get("schema") != JOURNAL_SCHEMA or doc.get("identity", {}).get("identity_sha256") != ident["identity_sha256"]:
        raise DMSError(f"{path} belongs to another search identity; refusing to resume from it")
    return doc["rounds"]


def write_journal(path: Path, ident: dict, rounds: list[dict], extra: dict | None = None) -> None:
    doc = {"schema": JOURNAL_SCHEMA, "identity": ident, "rounds": rounds, **(extra or {})}
    tmp = Path(path).with_suffix(".partial")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    tmp.replace(path)


def run(scorer: MarginScorer, objective: str, journal: Path, ident: dict, *, keep: int,
        on_round=None) -> dict:
    """The greedy search to ``keep`` blocks, resumed from ``journal`` when it holds rounds of this identity."""
    from aadistill.initialization.statistics.contribution import greedy_removal, resumed_round_problems
    n = scorer.n_layers
    done = read_journal(journal, ident)
    bad = resumed_round_problems([x["record"] for x in done], n)
    if bad:
        raise DMSError(f"{journal}: the journal's rounds are not greedy rounds: {bad[:3]}")
    score_round = scorer.grad_round if objective == "grad" else scorer.real_round
    anchor = None
    if done:                                            #: re-score the last replayed choice
        rec = done[-1]["record"]
        again = score_round(frozenset(rec["removed_before"]), [rec["chosen"]])[0]
        anchor = {"round": rec["round"], "recorded": rec["chosen_score"], "rescored": again,
                  "abs_diff": abs(again - rec["chosen_score"]), "gate": objective == "real"}
        if objective == "real" and again != rec["chosen_score"]:
            raise DMSError(f"{journal}: round {rec['round']}'s choice re-scores to {again!r}, recorded "
                           f"{rec['chosen_score']!r}; the scorer is not the one that wrote the journal")
    rounds = list(done)
    t0 = [time.time()]

    def persist(record):
        rounds.append({"utc": _utc(), "seconds": round(time.time() - t0[0], 1), "record": record,
                       "extra": scorer.last})
        t0[0] = time.time()
        write_journal(journal, ident, rounds, {"resume_anchor": anchor})
        if on_round is not None:
            on_round(record)

    def _one_at_a_time(_skip):
        raise DMSError("score_round scores every round; a single-subset score is never asked for")

    greedy_removal(_one_at_a_time, n, n - int(keep), completed_rounds=[x["record"] for x in done],
                   on_round=persist, score_round=score_round)
    order = [int(x["record"]["chosen"]) for x in rounds]
    return {"objective": objective, "removal_order": order, "kept": [i for i in range(n) if i not in set(order)],
            "rounds_resumed": len(done), "resume_anchor": anchor}
