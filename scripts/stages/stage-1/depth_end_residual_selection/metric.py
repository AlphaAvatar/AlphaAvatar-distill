"""The end-residual search's score: the ABSOLUTE squared change of the end-of-stack representation when a block of
the CURRENT student is actually bypassed.

With ``S`` the current student (the root teacher's surviving blocks, in order), ``S \\ l`` the same with block ``l``
bypassed, ``H_end`` the residual stream at the end of the full layer stack BEFORE the final norm (the final norm's
input), ``M_i`` the scored prediction positions of ORIGINAL calibration turn ``i`` (one of the 558 conversation turns,
never a search round) over every packed placement, and ``w_i`` the turn's frozen weight:

    N_i(l; S) = sum_{t in M_i} || H_end,t^{S \\ l}(x_i) - H_end,t^S(x_i) ||_2^2
    E_l(S)    = sum_{i=1}^{558} w_i N_i(l; S)

``||.||^2`` is summed over the hidden dimension. Nothing is divided -- not by a reference or residual-update energy, a
hidden-state energy, a token count or the hidden dimension -- and no square root is taken. The order is: (1) ``N_i``
accumulated over every scored position of every packed placement of turn ``i`` (`sums`: a ``[candidate, turn, SUMS]``
float64 tensor), (2) the frozen weights (`scores_from`). Each round removes the candidate with the smallest ``E``
(ties: the lower teacher index; `contribution.greedy_removal`).

* **Reference.** ``S`` is the current student: every round re-reads its end from a fresh forward of the student that
  round holds (`end_residual.captured_end`), never the full teacher's and never an earlier round's.
* **Candidate.** ``S \\ l`` is a real bypass: the surviving blocks after ``l`` re-run on ``l``'s recorded input over
  the whole row through the end of the stack (`end_residual.end_without`; proven equal to a full bypass forward). When
  ``l`` is the last surviving block, the end of ``S \\ l`` is the new last block's output (``l``'s input).
* **x_i** is the turn's ACTUAL context in D's packed stream (`data`), never an isolated re-rendering.

**What it measures.** How much actually removing ``l`` from the CURRENT student moves the representation the output
head reads (before its final norm), in absolute terms. It is a representation perturbation, not a measurement of the
recovered student's reasoning; an absolute pre-norm squared difference depends on the representation's scale; and a
small change relative to the current student does not imply a small accumulated departure from the teacher.

**Numerical rules, fixed before any formal measurement** (`RULES`):

* precision -- the model computes in its own dtype (bf16 on the pod), recorded as ``forward_dtype``; every statistic
  is formed from the float64 upcast of the model's tensors, before any difference, square or sum, and summed per
  position, per turn, over rows and over turns in float64;
* zero -- ``N_i = 0`` or ``E = 0`` is a legal value (no denominator exists, so no reference-energy refusal applies);
* non-finite values of the score's own term (``num``, or the weighted ``E``) -- the round makes no choice and raises
  `NumericalRefusal` with the candidate, the turn, its sums, the student and the forward's dtype; the driver saves it
  and stops for review;
* a diagnostic that cannot be computed (a non-finite diagnostic sum, a cosine left undefined by a zero-norm end) is
  recorded as ``None`` with its reason; it never refuses, never touches a score, the ranking or the candidates, and is
  never replaced by a value;
* incomplete input -- a turn with no scored position, a weight or count that does not match the rows, or a candidate
  or turn missing from a row's sums: `InputRefusal`, saved and stopped the same way;
* ties -- the smallest ``E``, then the lower teacher index; every candidate tied at the minimum is recorded.

Diagnostics, recorded per candidate from the SAME forwards and never searched, re-screened, gated or promoted on: the
weighted error after the final norm ``sum_i w_i post_i``, the weighted mean per-position cosine distance between the
two ends, the weighted mean per-position norms of the current and the candidate-bypassed ends (and their weighted
energies), ``E`` by domain and the number of turns with ``N_i = 0``.
"""
from __future__ import annotations

import math
import time

import torch

from aadistill.initialization.statistics.end_residual import SUMS, row_end_sums
from stages.depth_end_residual_selection.common import DERSError, canonical, sha256_bytes

J = {k: j for j, k in enumerate(SUMS)}


class Refusal(DERSError):
    """A registered stop rule fired: the round makes no choice and the search stops for review. ``record`` holds what
    the reviewer needs; nothing is skipped, re-normalised, excluded or re-thresholded."""

    def __init__(self, message: str, record: dict):
        super().__init__(message)
        self.record = record


class NumericalRefusal(Refusal):
    """A non-finite sum or score."""


class InputRefusal(Refusal):
    """An incomplete or inconsistent calibration input (a turn, count, weight or row result missing)."""


RULES = {"metric": "end_residual_abs_v1",
         "readout": "the end of the full layer stack BEFORE the final norm (the final norm's input); when the last "
                    "surviving block is the candidate, the new last block's output",
         "reference": "the current student S, re-read every round from a fresh forward of the student that round holds",
         "candidate": "a real bypass of l: the surviving blocks after l re-run on l's recorded input over the whole row "
                      "to the end of the stack (prefix reuse proven equal to a full bypass forward)",
         "per_turn": "N_i = sum over turn i's scored positions in EVERY packed placement of ||H_end^{S\\l} - H_end^S||^2 "
                     "(squared L2 over the hidden dimension, not divided by it)",
         "aggregate": "E = sum_i w_i N_i, w the frozen full-set weights",
         "normalisation": "none: no reference or residual-update energy, hidden-state energy, token count or hidden "
                          "dimension; no square root",
         "statistics_dtype": "float64 (upcast of the model's tensors before any difference)",
         "positions": "prediction positions of supervised_target_v1 (the hidden state whose next token is a scored "
                      "target); the forward runs over the whole row",
         "zero": "legal (no refusal)", "non_finite": "refuse the round when the score's own term (num) or E is not finite",
         "diagnostics_unavailable": "None with its reason; never a refusal, a substitute value or an input to the score",
         "incomplete_input": "refuse the round",
         "tie_rule": "smallest E, then the lower teacher index"}


def student_id(teacher_sha256: str, kept: list[int]) -> str:
    """The current student: the root teacher's weights with exactly ``kept`` blocks, in order."""
    return sha256_bytes(canonical({"root_teacher_sha256": teacher_sha256, "kept": [int(k) for k in kept]}).encode())


def readout(surviving: list[int], b: int) -> dict:
    """Where candidate ``b``'s end of stack comes from: the blocks that re-run after it, and what the end is."""
    surv = [int(i) for i in surviving]
    k = surv.index(int(b))
    after = surv[k + 1:]
    kind = "first" if k == 0 else ("last" if k == len(surv) - 1 else "middle")
    return {"kind": kind, "rerun": after, "prefix_reused_through": surv[k - 1] if k else "the embedding",
            "end_without": (f"final-norm input after block {after[-1]} (blocks {after[0]}..{after[-1]} re-run)" if after
                            else f"the input of {b}, i.e. the new last block's output"
                            + (f" ({surv[k - 1]})" if k else " (the embedding)"))}


class EndResidualScorer:
    """``E`` of every candidate of a round over every packed row, each row moved to the device while it is scored."""

    def __init__(self, adapter, model, rows, weights: dict[int, float], positions: dict[int, int], *, device=None,
                 domains: dict[int, str] | None = None, teacher_sha256: str = "",
                 item_ids: dict[int, str] | None = None, on_row=None):
        self.adapter, self.model = adapter, model
        self.final_norm = adapter.final_norm(model)
        self.n_layers = len(adapter.blocks(model))
        self.device = device or next(model.parameters()).device
        self.rows = rows
        self.items = sorted(weights)
        self.col = {i: k for k, i in enumerate(self.items)}
        self.w = torch.tensor([weights[i] for i in self.items], dtype=torch.float64)
        self.m = torch.tensor([positions.get(i, 0) for i in self.items], dtype=torch.float64)
        self.domains = domains or {}
        self.teacher_sha256 = teacher_sha256
        self.item_ids = item_ids or {}
        self.on_row = on_row
        #: the precision the model's forward runs in, recorded apart from the float64 of the statistics
        self.forward_dtype = str(next(model.parameters()).dtype).replace("torch.", "")
        self.last: dict = {}
        self.last_sums: torch.Tensor | None = None
        self._check_input(positions)

    def _check_input(self, positions: dict[int, int]) -> None:
        """The rows, the scored counts and the weights describe the same turns: every weighted turn is scored, every
        scored turn is weighted, and each turn's count is the sum of its placements' positions."""
        counted: dict[int, int] = {}
        for r in self.rows:
            for i, p in r.positions.items():
                counted[int(i)] = counted.get(int(i), 0) + len(p)
        problems = {}
        if set(counted) != set(self.items):
            problems["turns"] = {"scored_not_weighted": sorted(set(counted) - set(self.items))[:8],
                                 "weighted_not_scored": sorted(set(self.items) - set(counted))[:8]}
        bad = {i: (counted.get(i, 0), int(positions.get(i, 0))) for i in self.items
               if counted.get(i, 0) != int(positions.get(i, 0)) or counted.get(i, 0) == 0}
        if bad:
            problems["counts"] = {str(k): v for k, v in list(bad.items())[:8]}
        if not math.isfinite(float(self.w.sum())) or bool((self.w < 0).any()):
            problems["weights"] = "a negative or non-finite weight"
        if problems:
            raise InputRefusal(f"incomplete_input: {problems}", {
                "rule": "incomplete_input", "problems": problems, "turns": len(self.items),
                "action": "no round is scored; the search stops and waits for review"})

    def _forward(self, ids):
        """One causal forward of the row (the model's own mask and positions); every capture and re-run of the row
        is a call of this same function."""
        def f():
            return self.adapter.final_hidden_states(self.model, ids)
        return f

    @torch.no_grad()
    def sums(self, skipped, candidates) -> torch.Tensor:
        """``[candidate, turn, SUMS]`` float64 sums over every row (rows in packed order, turns by index)."""
        skipped = {int(s) for s in skipped}
        out = torch.zeros(len(candidates), len(self.items), len(SUMS), dtype=torch.float64)
        for n, r in enumerate(self.rows):
            ids = torch.tensor([r.ids], dtype=torch.long, device=self.device)
            groups = {i: torch.tensor(p, dtype=torch.long, device=self.device) for i, p in r.positions.items()}
            got = row_end_sums(self._forward(ids), self.model, self.final_norm, skipped, candidates, groups)
            for k, c in enumerate(candidates):
                per = got.get(int(c))
                if per is None or set(per) != set(groups):
                    raise InputRefusal(f"incomplete_input: row {n}, candidate {c}", {
                        "rule": "incomplete_input", "row": n, "candidate": int(c),
                        "groups_expected": sorted(int(g) for g in groups),
                        "groups_got": sorted(int(g) for g in (per or {})),
                        "action": "the round makes no choice; the search stops and waits for review"})
                for i, s in per.items():
                    out[k, self.col[int(i)]] += torch.tensor(s, dtype=torch.float64)
            del ids, groups, got
            if self.on_row is not None:
                self.on_row(n + 1, len(self.rows))
        return out

    def scores_from(self, sums: torch.Tensor, skipped, candidates) -> tuple[list[float], dict]:
        """``E`` per candidate from the sums, every numerical rule applied; and the round's record.

        Only the score's own term (``num``) and the weighted score can refuse the round. A diagnostic that cannot be
        computed (a non-finite sum, an undefined cosine) is recorded as ``None`` with its reason in ``unavailable``:
        it never refuses, never changes a score, the ranking or the candidates, and is never replaced by a value."""
        skipped = sorted(int(s) for s in skipped)
        surv = [i for i in range(self.n_layers) if i not in set(skipped)]
        num = sums[..., J["num"]]
        bad = ~torch.isfinite(num)
        if bad.any():
            k, i = bad.nonzero()[0].tolist()
            c = int(candidates[k])
            rec = {"rule": "non_finite", "why": "a non-finite num sum (the score's own term)", "candidate": c,
                   "readout": readout(surv, c), "turn_index": int(self.items[i]),
                   "turn_id": self.item_ids.get(int(self.items[i])),
                   "sums": {s: (float(sums[k, i, J[s]]) if bool(torch.isfinite(sums[k, i, J[s]])) else
                                str(float(sums[k, i, J[s]]))) for s in SUMS},
                   "scored_positions": int(self.m[i]),
                   "student": {"kept": surv, "removed": skipped, "student_id": student_id(self.teacher_sha256, surv)},
                   "forward_dtype": self.forward_dtype, "statistics_dtype": "float64",
                   "action": "the round makes no choice; the search stops and waits for review (no skip, no "
                             "re-normalisation, no exclusion, nothing set to zero)"}
            raise NumericalRefusal(f"non_finite: candidate {c}, turn {rec['turn_id'] or rec['turn_index']}", rec)
        E = (self.w * num).sum(-1)                          #: per-turn sums first (above), then the frozen weights
        scores = [float(x) for x in E.tolist()]
        if not all(math.isfinite(x) for x in scores):     #: finite sums can overflow only in the weighted sum
            k = next(j for j, x in enumerate(scores) if not math.isfinite(x))
            raise NumericalRefusal(f"non_finite: the weighted score of candidate {candidates[k]}", {
                "rule": "non_finite", "why": "a non-finite weighted score", "candidate": int(candidates[k]),
                "student": {"kept": surv, "removed": skipped}, "forward_dtype": self.forward_dtype,
                "statistics_dtype": "float64", "action": "the round makes no choice; the search stops for review"})
        best = min(scores)
        m = self.m.clamp_min(1.0)

        def diag(name: str, needs: tuple[str, ...], k: int, value, why_extra: str | None = None):
            """A diagnostic's value, or None and its reason when its inputs are not all finite (never a substitute)."""
            parts = [p for p in needs if not bool(torch.isfinite(sums[k, :, J[p]]).all())]
            if parts or why_extra:
                return None, (f"non-finite {', '.join(parts)} sums" if parts else why_extra)
            v = float(value())
            return (v, None) if math.isfinite(v) else (None, "non-finite weighted value")
        cand = []
        for k, c in enumerate(candidates):
            und = int(sums[k, :, J["cos_undefined"]].sum()) if bool(torch.isfinite(sums[k, :, J["cos_undefined"]]).all()) \
                else None
            spec = {
                "post_norm_error_weighted": (("post",), lambda k=k: (self.w * sums[k, :, J["post"]]).sum(), None),
                "cosine_distance_weighted": (("cosd", "cos_undefined"),
                                             lambda k=k: (self.w * sums[k, :, J["cosd"]] / m).sum(),
                                             None if und == 0 else f"{und} scored positions with a zero-norm end "
                                                                   "(cosine undefined)"),
                "end_norm_current_weighted": (("ref_norm",), lambda k=k: (self.w * sums[k, :, J["ref_norm"]] / m).sum(),
                                              None),
                "end_norm_candidate_weighted": (("alt_norm",),
                                                lambda k=k: (self.w * sums[k, :, J["alt_norm"]] / m).sum(), None),
                "end_energy_current_weighted": (("ref",), lambda k=k: (self.w * sums[k, :, J["ref"]]).sum(), None),
                "end_energy_candidate_weighted": (("alt",), lambda k=k: (self.w * sums[k, :, J["alt"]]).sum(), None)}
            row = {"candidate": int(c), "readout": readout(surv, int(c)), "E": scores[k],
                   "turns_with_zero_error": int((num[k] == 0).sum())}
            unavailable = {}
            for name, (needs, fn, extra) in spec.items():
                row[name], why = diag(name, needs, k, fn, extra)
                if why:
                    unavailable[name] = why
            row["cosine_undefined_positions"] = und
            if self.domains:
                by = {}
                for dmn in sorted(set(self.domains.values())):
                    idx = [j for j, it in enumerate(self.items) if self.domains[it] == dmn]
                    wd = self.w[idx]
                    by[dmn] = float((wd * num[k, idx]).sum() / wd.sum())
                row["E_by_domain"] = by
            row["unavailable"] = unavailable
            cand.append(row)
        ref, alt, dot = (sums[..., J[x]] for x in ("ref", "alt", "dot"))
        incons = None
        if bool(torch.isfinite(ref).all() and torch.isfinite(alt).all() and torch.isfinite(dot).all()):
            incons = float(((num - (alt + ref - 2 * dot)).abs() / (alt + ref).clamp_min(torch.finfo(torch.float64).tiny)).max())
        record = {"forward_dtype": self.forward_dtype, "statistics_dtype": "float64",
                  "student": {"kept": surv, "position_of": {str(b): j for j, b in enumerate(surv)},
                              "student_id": student_id(self.teacher_sha256, surv)},
                  "candidates": cand, "tied_at_minimum": [int(c) for c, s in zip(candidates, scores) if s == best],
                  "sum_consistency_max_rel": incons,
                  "diagnostics_role": "recorded, never searched or gated; an unavailable one is None with its reason"}
        return scores, record

    def round_scores(self, skipped, candidates) -> list[float]:
        t0 = time.time()
        s = self.sums(skipped, candidates)
        scores, record = self.scores_from(s, skipped, candidates)
        record["sums_seconds"] = round(time.time() - t0, 2)
        self.last, self.last_sums = record, s
        return scores
