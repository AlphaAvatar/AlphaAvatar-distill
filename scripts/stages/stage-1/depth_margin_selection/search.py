"""The two greedy depth searches of depth_margin_selection, on ONE margin objective; the round journal and resume.

Both searches start from the full teacher, remove one block per round and re-score every surviving block on the
CURRENT model until ``keep`` blocks remain. Candidate eligibility (every surviving block, none protected), the tie
rule (lowest score, then the lower index), the bypass (`contribution.bypassed_blocks`) and the round loop are the KL
search's own (`contribution.greedy_removal`); only the score differs:

* ``grad`` -- ``I_l = dJ/dg_l`` at ``g = 1`` for each surviving block (`response_margin.residual_gates`), one
  forward and one backward per packed row of the fixed weighted objective; both responses of every pair enter it.
  The block with the smallest signed ``I_l`` is removed. No absolute value, no KL or real-deletion re-screen.
* ``real`` -- ``J(S) - J(S without l)`` measured by bypassing ``l`` (`captured_block_inputs` /
  `resumed_after_block`: only the blocks after ``l`` are recomputed, for the row and for each branch, exactly as the
  KL search does). The block with the smallest damage is removed.

``J = Σ_rows Σ_responses coef * Σ log p`` (`rows.row_specs`), computed per row: the row's causal forward and one
causal forward per branch (``row[:start] + branch``, its prefix keys and values read from the row's;
`response_margin`). Each committed round is appended to the journal with the search's identity;
a restart replays the journal's rounds after checking them against the greedy rule and the identity, and continues.
The real search re-scores the last replayed choice and must reproduce it exactly (forwards are bitwise repeatable);
the gradient search records that re-score's difference (bf16 backward is not bitwise repeatable, P1) and does not
gate on it.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from stages.depth_margin_selection.common import DMSError, canonical, sha256_bytes

JOURNAL_SCHEMA = "aadistill.stage1.depth_margin_selection.journal/v1"
OBJECTIVES = ("grad", "real")


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class MarginScorer:
    """``J`` of the current model over every packed row, each row moved to the device only while it is scored (its
    ids, its branches' tokens and its coefficients; no row's state outlives its own scoring)."""

    def __init__(self, adapter, model, specs, coef: dict, *, device=None, chunk: int = 1024,
                 max_length: int = 8192):
        self.adapter, self.model, self.chunk, self.max_length = adapter, model, int(chunk), int(max_length)
        self.n_layers = len(adapter.blocks(model))
        self.device = device or next(model.parameters()).device
        self.rows = [(sp, [coef[o] for o in sp.owners]) for sp in specs if sp.responses]
        if not self.rows:
            raise DMSError("no row carries a scored pair")
        self.last: dict = {}

    # -- the objective -------------------------------------------------------------------------------------------

    def _row_j(self, sp, c, *, checkpoint: bool = False, forward=None) -> torch.Tensor:
        from aadistill.initialization.statistics.response_margin import response_logprob_sums
        ids = torch.tensor([sp.ids], dtype=torch.long, device=self.device)
        s = response_logprob_sums(self.adapter, self.model, ids, sp.branches, sp.responses, chunk=self.chunk,
                                  checkpoint=checkpoint, max_length=self.max_length, device=self.device,
                                  forward=forward)
        return (torch.tensor(c, dtype=torch.float64, device=s.sums.device) * s.sums.to(torch.float64)).sum()

    @torch.no_grad()
    def objective(self, skip=frozenset()) -> float:
        from aadistill.initialization.statistics.contribution import bypassed_blocks
        with bypassed_blocks(self.model, set(skip)):
            return float(sum(float(self._row_j(sp, c)) for sp, c in self.rows))

    @torch.no_grad()
    def objective_by(self, groups: dict[str, set[int]], skip=frozenset()) -> dict[str, float]:
        """``J`` split over groups of items (the pair types: correct_vs_wrong, wrong_vs_wrong, ...), each item's
        weighted terms summed into its group, and the whole ``J`` as "all"; one forward per row, the same sums as
        `objective` (the groups add up to it). Reported, never searched."""
        from aadistill.initialization.statistics.contribution import bypassed_blocks
        from aadistill.initialization.statistics.response_margin import response_logprob_sums
        of = {i: g for g, members in groups.items() for i in members}
        out = {g: 0.0 for g in groups}
        out["all"] = 0.0
        with bypassed_blocks(self.model, set(skip)):
            for sp, c in self.rows:
                ids = torch.tensor([sp.ids], dtype=torch.long, device=self.device)
                s = response_logprob_sums(self.adapter, self.model, ids, sp.branches, sp.responses, chunk=self.chunk,
                                          max_length=self.max_length, device=self.device)
                terms = (torch.tensor(c, dtype=torch.float64, device=s.sums.device)
                         * s.sums.to(torch.float64)).tolist()
                for (i, _sign), x in zip(sp.owners, terms):
                    if i not in of:
                        raise DMSError(f"item {i} is in no reported group")
                    out[of[i]] += x
                    out["all"] += x
        return out

    # -- the real search -----------------------------------------------------------------------------------------

    @torch.no_grad()
    def real_round(self, skipped, candidates) -> list[float]:
        """``J(S) - J(S without c)`` per candidate. One capture forward of the row and of each branch records every
        surviving block's input; each candidate then recomputes only the blocks after it, for the row (its keys and
        values recorded anew) and for each branch (reading those) -- the KL search's own prefix reuse, applied to
        every sequence of the row."""
        from aadistill.initialization.statistics.contribution import (bypassed_blocks, captured_block_inputs,
                                                                      has_suffix, resumed_after_block)
        from aadistill.initialization.statistics.response_margin import branch_forward, row_forward
        skipped = set(skipped)
        j_cur, j_after = 0.0, {int(c): 0.0 for c in candidates}
        for sp, coef in self.rows:
            stores: dict = {}

            def capture(src, *a):
                with captured_block_inputs(self.model, skipped) as st:
                    out = row_forward(self.adapter, self.model, a[0]) if src == "row" else \
                        branch_forward(self.adapter, self.model, a[0], a[1], self.device)
                stores[src] = st
                return out

            j_cur += float(self._row_j(sp, coef, forward=capture))
            for c in candidates:
                c = int(c)
                if has_suffix(self.n_layers, skipped, c):
                    def resumed(src, *a, _c=c):
                        with resumed_after_block(self.model, skipped, _c, stores[src][_c]):
                            return row_forward(self.adapter, self.model, a[0]) if src == "row" else \
                                branch_forward(self.adapter, self.model, a[0], a[1], self.device)
                    j_after[c] += float(self._row_j(sp, coef, forward=resumed))
                else:
                    with bypassed_blocks(self.model, skipped | {c}):
                        j_after[c] += float(self._row_j(sp, coef))
            del stores
        self.last = {"J_current": j_cur, "J_after": {str(c): v for c, v in j_after.items()}}
        return [j_cur - j_after[int(c)] for c in candidates]

    # -- the gradient search -------------------------------------------------------------------------------------

    def grad_round(self, skipped, candidates, *, checkpoint: bool = True) -> list[float]:
        """``dJ/dg_c`` per candidate: per row, one forward of the row and of each branch through gates on the
        surviving blocks (activation checkpointing), and one backward of the row's ``J`` (both responses of every
        pair; a branch's gradient reaches the row's blocks through its prefix)."""
        from aadistill.initialization.statistics.contribution import bypassed_blocks
        from aadistill.initialization.statistics.response_margin import residual_gates
        skipped = set(skipped)
        kept = [i for i in range(self.n_layers) if i not in skipped]
        total = torch.zeros(len(kept), dtype=torch.float64)
        j_cur = 0.0
        with bypassed_blocks(self.model, skipped):
            for sp, coef in self.rows:
                with torch.enable_grad(), residual_gates(self.adapter, self.model, checkpoint=checkpoint) as g:
                    j = self._row_j(sp, coef, checkpoint=checkpoint)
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
        on_round=None, protect=()) -> dict:
    """The greedy search to ``keep`` blocks, resumed from ``journal`` when it holds rounds of this identity.

    ``protect``: teacher blocks no round may remove (`greedy_removal`'s own eligibility rule; empty for every
    search before 2026-12-14). With it, every recorded round is checked against the protected rule too, and the
    identity must name it (the caller's ``ident``)."""
    from aadistill.initialization.statistics.contribution import greedy_removal, resumed_round_problems
    n = scorer.n_layers
    protect = sorted({int(i) for i in protect})
    if protect and ident.get("protect") != protect:
        raise DMSError(f"the search protects {protect} but its identity names {ident.get('protect')!r}")
    done = read_journal(journal, ident)
    bad = resumed_round_problems([x["record"] for x in done], n, protect=protect)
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
                   on_round=persist, score_round=score_round, protect=protect)
    order = [int(x["record"]["chosen"]) for x in rounds]
    return {"objective": objective, "removal_order": order, "kept": [i for i in range(n) if i not in set(order)],
            "rounds_resumed": len(done), "resume_anchor": anchor, **({"protect": protect} if protect else {})}
