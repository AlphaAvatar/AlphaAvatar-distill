"""The residual search's score: the window-normalised squared error of bypassing a block in the CURRENT student.

For candidate ``B`` with window ``(A, B, C)`` (`windows`), calibration turn ``i`` and its scored positions ``M_i``:

    E_i(B) = sum_{p in M_i} ||y_-B,p - y_p||^2 / ( sum_{p in M_i} ||y_p - x_p||^2 + EPS )
    E(B)   = sum_i w_i E_i(B)

``x`` is the hidden state the current student feeds the window, ``y`` the window's output, ``y_-B`` its output with
``B`` bypassed (`window_residual`). Numerator and denominator are summed separately over every placement of the turn
(fragments included, each with its own context) and divided once: never a mean of per-token relative errors, and the
denominator is the window's reference RESIDUAL-UPDATE energy ``||y - x||^2``, never the energy of the hidden state.
Each round removes the candidate with the smallest ``E`` (ties: the lower teacher index; `contribution.greedy_removal`).

**What it measures.** How much bypassing ``B`` perturbs the CURRENT student's local computation around ``B``,
relative to what that window computes. It is not a measurement of the recovered student's reasoning.

**Numerical rules, fixed before any formal measurement** (`RULES`):

* precision -- the model computes in its own dtype (bf16 on the pod); every statistic is formed from the float64
  upcast of the model's tensors, and summed per position, per turn, over rows and over turns in float64;
* ``EPS = 1e-12`` -- it only makes the formula total; with the zero-reference rule below an admitted turn has
  ``den_i >= 1e-6 * m_i >= 1e-6``, so ``EPS`` moves ``E_i`` by at most ``1e-6`` relative and in practice by far less
  (each round records the smallest ``den_i / m_i``);
* zero reference energy -- a turn whose window reference energy per scored position is below ``1e-6``
  (``den_i < 1e-6 * m_i``, ``m_i`` its scored placements) is not scored: the round REFUSES and the search stops with
  the turn and window named, before any choice; no fallback, no exclusion;
* non-finite values -- any non-finite sum refuses the round the same way (no candidate is skipped, nothing is set
  to zero);
* ties -- the smallest ``E``, then the lower teacher index (the KL search's rule); every candidate tied at the minimum
  is recorded.

Diagnostics, recorded per candidate and never searched, re-screened or mixed in: the unnormalised squared error
``sum_i w_i num_i``, the reference energy ``sum_i w_i den_i``, the residual-update norm ratio
``sum_i w_i sqrt(alt_i / den_i)`` and cosine ``sum_i w_i dot_i / sqrt(alt_i den_i)`` (``alt_i`` the energy of
``y_-B - x``), and ``E`` by domain.
"""
from __future__ import annotations

import math
import time

import torch

from aadistill.initialization.statistics.window_residual import SUMS, row_window_sums
from stages.depth_residual_selection import windows as W
from stages.depth_residual_selection.common import DRSError, canonical, sha256_bytes

EPS = 1e-12
ZERO_REF_PER_POSITION = 1e-6
RULES = {"metric": "window_residual_error_v1", "window_rule": W.RULE, "eps": EPS,
         "zero_reference_per_position": ZERO_REF_PER_POSITION,
         "statistics_dtype": "float64 (upcast of the model's tensors before any difference)",
         "aggregation": "per turn: numerator and denominator summed over every scored placement position, then divided "
                        "once; over turns: the frozen full-set weights",
         "positions": "prediction positions of supervised_target_v1 (the hidden state whose next token is a scored "
                      "target); the forward runs over the whole row",
         "non_finite": "refuse the round", "zero_reference": "refuse the round",
         "tie_rule": "smallest E, then the lower teacher index"}


def student_id(teacher_sha256: str, kept: list[int]) -> str:
    """The current student: the root teacher's weights with exactly ``kept`` blocks, in order."""
    return sha256_bytes(canonical({"root_teacher_sha256": teacher_sha256, "kept": [int(k) for k in kept]}).encode())


class ResidualScorer:
    """``E`` of every candidate of a round over every packed row, each row moved to the device while it is scored."""

    def __init__(self, adapter, model, rows, weights: dict[int, float], positions: dict[int, int], *, device=None,
                 domains: dict[int, str] | None = None, teacher_sha256: str = ""):
        self.adapter, self.model = adapter, model
        self.n_layers = len(adapter.blocks(model))
        self.device = device or next(model.parameters()).device
        self.rows = rows
        self.items = sorted(weights)
        self.col = {i: k for k, i in enumerate(self.items)}
        self.w = torch.tensor([weights[i] for i in self.items], dtype=torch.float64)
        self.m = torch.tensor([positions[i] for i in self.items], dtype=torch.float64)
        self.domains = domains or {}
        self.teacher_sha256 = teacher_sha256
        self.last: dict = {}
        self.last_sums: torch.Tensor | None = None

    def _forward(self, ids):
        """One causal forward of the row (the model's own mask and positions); every capture and replay of the row
        is a call of this same function."""
        def f():
            return self.adapter.final_hidden_states(self.model, ids)
        return f

    @torch.no_grad()
    def sums(self, skipped, candidates) -> torch.Tensor:
        """``[candidate, turn, SUMS]`` float64 sums over every row (rows in packed order, turns by index)."""
        skipped = {int(s) for s in skipped}
        surv = [i for i in range(self.n_layers) if i not in skipped]
        wins = [W.window_for(surv, int(c)) for c in candidates]
        out = torch.zeros(len(wins), len(self.items), len(SUMS), dtype=torch.float64)
        for r in self.rows:
            ids = torch.tensor([r.ids], dtype=torch.long, device=self.device)
            groups = {i: torch.tensor(p, dtype=torch.long, device=self.device) for i, p in r.positions.items()}
            got = row_window_sums(self._forward(ids), self.model, skipped, wins, groups)
            for k, w in enumerate(wins):
                for i, s in got[int(w.candidate)].items():
                    out[k, self.col[i]] += torch.tensor(s, dtype=torch.float64)
            del ids, groups, got
        return out

    def scores_from(self, sums: torch.Tensor, skipped, candidates) -> tuple[list[float], dict]:
        """``E`` per candidate from the sums, every numerical rule applied; and the round's record."""
        skipped = sorted(int(s) for s in skipped)
        surv = [i for i in range(self.n_layers) if i not in set(skipped)]
        if not torch.isfinite(sums).all():
            k, i, _ = (~torch.isfinite(sums)).nonzero()[0].tolist()
            raise DRSError(f"non-finite window sums: candidate {candidates[k]}, turn index {self.items[i]}")
        num, den, alt, dot = (sums[..., j] for j in range(len(SUMS)))
        low = den < ZERO_REF_PER_POSITION * self.m
        if low.any():
            k, i = low.nonzero()[0].tolist()
            raise DRSError(f"zero reference energy: candidate {candidates[k]} (window "
                           f"{W.describe(surv, candidates[k])['path']}), turn index {self.items[i]}: den "
                           f"{float(den[k, i])!r} over {int(self.m[i])} positions")
        e_i = num / (den + EPS)
        E = (self.w * e_i).sum(-1)
        ratio = (self.w * torch.sqrt(alt / den)).sum(-1)
        cos = (self.w * dot / torch.sqrt(alt * den).clamp_min(torch.finfo(torch.float64).tiny)).sum(-1)
        incons = ((num - (alt + den - 2 * dot)).abs() / (alt + den)).max().item()
        scores = [float(x) for x in E.tolist()]
        if not all(math.isfinite(s) for s in scores):
            raise DRSError("a non-finite score")
        best = min(scores)
        cand = []
        for k, c in enumerate(candidates):
            row = {"candidate": int(c), "window": W.describe(surv, int(c)), "E": scores[k],
                   "squared_error_weighted": float((self.w * num[k]).sum()),
                   "reference_energy_weighted": float((self.w * den[k]).sum()),
                   "norm_ratio_weighted": float(ratio[k]), "cosine_weighted": float(cos[k]),
                   "min_reference_per_position": float((den[k] / self.m).min())}
            if self.domains:
                by = {}
                for dmn in sorted(set(self.domains.values())):
                    idx = [j for j, it in enumerate(self.items) if self.domains[it] == dmn]
                    wd = self.w[idx]
                    by[dmn] = float((wd * e_i[k, idx]).sum() / wd.sum())
                row["E_by_domain"] = by
            cand.append(row)
        record = {"student": {"kept": surv, "position_of": {str(b): j for j, b in enumerate(surv)},
                              "student_id": student_id(self.teacher_sha256, surv)},
                  "candidates": cand, "tied_at_minimum": [int(c) for c, s in zip(candidates, scores) if s == best],
                  "sum_consistency_max_rel": incons}
        return scores, record

    def round_scores(self, skipped, candidates) -> list[float]:
        t0 = time.time()
        s = self.sums(skipped, candidates)
        scores, record = self.scores_from(s, skipped, candidates)
        record["sums_seconds"] = round(time.time() - t0, 2)
        self.last, self.last_sums = record, s
        return scores
