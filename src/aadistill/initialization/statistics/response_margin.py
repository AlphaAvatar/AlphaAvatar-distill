"""A fixed preference margin between two responses to the same context, computed inside a packed row, and its
derivative with respect to each block's residual gate.

**Score and margin.** For a context ``x`` with a positive response ``y+`` and a negative response ``y-``::

    s(y | x) = (1 / |T_y|) Σ_{t ∈ T_y} log p(y_t | x, y_<t)
    m(x)     = s(y+ | x) - s(y- | x)
    J        = Σ_i w_i m(x_i)

``T_y`` are the response's scored tokens (the caller says which; the length normaliser is their count) and the
weights ``w_i`` are fixed by the caller. Nothing here decides what a positive or a negative is.

**Branches.** In a packed row the positive response sits where packing placed it, after everything packed before it
(earlier items included). Its negative must be read in EXACTLY that context. `branched_row` appends every negative
after the row and builds a boolean attention mask (True = attend) in which

* row tokens attend causally to row tokens only, so the row's forward is the row's own causal forward;
* the tokens of branch ``j`` attend to row positions ``[0, start_j)`` and causally to their own branch, with position
  ids continuing from ``start_j``,

so every branch is the causal forward of ``row[:start_j] + branch_j`` and nothing a branch adds is visible to the row
or to another branch (tree attention over a shared prefix). A negative that agrees with its positive up to some token
branches at the first differing token: the shared tokens are the same tokens in the same context, so their
log-probabilities are read once, from the row.

**Gates.** `residual_gates` runs each block of the adapter's current list as
``y = h_{l+1} + (g_l - stopgrad(g_l)) * (h_{l+1} - h_l)`` at ``g_l = 1``. The forward is the model's own, bit for bit
(the added term is exactly zero), and ``dJ/dg_l = Σ_t < ∂J/∂h_{l+1}(t), Δh_l(t) >``: the first-order estimate of what
bypassing block ``l`` does to ``J`` (``J(without l) ≈ J - dJ/dg_l``; see `layer_importance`). With ``checkpoint`` each
block runs under activation checkpointing, so one backward over a long row holds one block's activations at a time.

Model-generic: blocks, final hidden states (with explicit position ids) and the output head come from the caller's
adapter; no family, depth, data set or experiment lives here.
"""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint as _checkpoint

from aadistill.initialization.statistics.layer_importance import (
    _hidden_input,
    _hidden_output,
    _replace_output,
    _wide,
)


@dataclass(frozen=True)
class Branch:
    """Tokens read after row position ``start - 1``: the first branch token sits at position id ``start``."""
    start: int
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class ScoredResponse:
    """Where one response's scored tokens are: row positions (each predicted from the position before it), and
    offsets into one branch (``branch`` is its index in the row's branch list, ``None`` when the response is all
    row)."""
    row_targets: tuple[int, ...] = ()
    branch: int | None = None
    branch_targets: tuple[int, ...] = ()

    @property
    def n(self) -> int:
        return len(self.row_targets) + len(self.branch_targets)


@dataclass(frozen=True)
class Pair:
    positive: ScoredResponse
    negative: ScoredResponse
    weight: float


@dataclass
class BranchedRow:
    input_ids: torch.Tensor        # [1, N]
    position_ids: torch.Tensor     # [1, N]
    attention_mask: torch.Tensor   # [1, 1, N, N], bool, True = attend
    row_len: int
    branches: tuple[Branch, ...]
    offsets: tuple[int, ...]       # index of each branch's first token in the extended sequence

    @property
    def length(self) -> int:
        return int(self.input_ids.shape[1])


def branched_row(row_ids: Sequence[int], branches: Sequence[Branch], *, device: Any = None) -> BranchedRow:
    """The row followed by its branches, with the tree mask and position ids described in the module docstring."""
    row = [int(t) for t in row_ids]
    L = len(row)
    if L < 1:
        raise ValueError("an empty row")
    offsets, ids, pos = [], list(row), list(range(L))
    for j, b in enumerate(branches):
        if not 1 <= int(b.start) <= L:
            raise ValueError(f"branch {j} starts at {b.start}, outside [1, {L}] (its first token is predicted from "
                             "the row position before it)")
        if not b.tokens:
            raise ValueError(f"branch {j} is empty")
        offsets.append(len(ids))
        ids.extend(int(t) for t in b.tokens)
        pos.extend(int(b.start) + k for k in range(len(b.tokens)))
    N = len(ids)
    mask = torch.zeros(N, N, dtype=torch.bool)
    mask[:L, :L] = torch.ones(L, L, dtype=torch.bool).tril()
    for b, o in zip(branches, offsets):
        n = len(b.tokens)
        mask[o:o + n, :int(b.start)] = True
        mask[o:o + n, o:o + n] = torch.ones(n, n, dtype=torch.bool).tril()
    return BranchedRow(input_ids=torch.tensor([ids], dtype=torch.long, device=device),
                       position_ids=torch.tensor([pos], dtype=torch.long, device=device),
                       attention_mask=mask[None, None].to(device), row_len=L, branches=tuple(branches),
                       offsets=tuple(offsets))


def targets(layout: BranchedRow, response: ScoredResponse) -> tuple[list[int], list[int]]:
    """``(predicting index, target token)`` for each scored token of ``response``, in the extended sequence."""
    ids = layout.input_ids[0].tolist()
    pred, tok = [], []
    for p in response.row_targets:
        if not 1 <= int(p) < layout.row_len:
            raise ValueError(f"row target {p} outside [1, {layout.row_len})")
        pred.append(int(p) - 1)
        tok.append(ids[int(p)])
    if response.branch_targets:
        if response.branch is None:
            raise ValueError("branch targets without a branch")
        b, o = layout.branches[response.branch], layout.offsets[response.branch]
        for k in response.branch_targets:
            if not 0 <= int(k) < len(b.tokens):
                raise ValueError(f"branch target {k} outside the branch's {len(b.tokens)} tokens")
            pred.append(int(b.start) - 1 if int(k) == 0 else o + int(k) - 1)
            tok.append(int(b.tokens[int(k)]))
    return pred, tok


def _chunk_logprobs(adapter: Any, model: Any, hidden: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    logits = _wide(adapter.output_logits(model, hidden))
    return logits.gather(-1, target[:, None])[:, 0] - torch.logsumexp(logits, dim=-1)


def token_logprobs(adapter: Any, model: Any, hidden: torch.Tensor, pred: Sequence[int], tok: Sequence[int], *,
                   chunk: int = 1024, checkpoint: bool = False) -> torch.Tensor:
    """``log p(tok[i])`` read from the final hidden state at ``pred[i]`` (``hidden`` is ``[1, N, H]``), at least
    float32, ``chunk`` rows of the output head at a time. With ``checkpoint`` a chunk's logits are recomputed in the
    backward instead of being kept."""
    if not len(pred):
        return torch.zeros(0, dtype=torch.float32, device=hidden.device)
    idx = torch.as_tensor(list(pred), dtype=torch.long, device=hidden.device)
    tgt = torch.as_tensor(list(tok), dtype=torch.long, device=hidden.device)
    out = []
    for a in range(0, len(idx), int(chunk)):
        h, t = hidden[0, idx[a:a + chunk]], tgt[a:a + chunk]
        out.append(_checkpoint(_chunk_logprobs, adapter, model, h, t, use_reentrant=False) if checkpoint
                   else _chunk_logprobs(adapter, model, h, t))
    return torch.cat(out)


def model_mask(model: Any, mask: torch.Tensor) -> torch.Tensor:
    """The tree mask in the form the model's attention implementation reads: a boolean keep-mask for SDPA, an
    additive bias (0 where attended, the dtype's minimum elsewhere) for the eager path, which ADDS the mask to the
    scores. A kernel that takes no custom mask is refused rather than silently given a causal one."""
    impl = getattr(getattr(model, "config", None), "_attn_implementation", None)
    if impl == "sdpa":
        return mask
    if impl == "eager":
        dtype = next(model.parameters()).dtype
        bias = torch.zeros(mask.shape, dtype=dtype, device=mask.device)
        return bias.masked_fill(~mask, torch.finfo(dtype).min)
    raise ValueError(f"attention implementation {impl!r} takes no prepared tree mask (sdpa or eager only)")


@dataclass
class RowSums:
    sums: torch.Tensor             # [R] float32: Σ log p over each response's scored tokens in this row
    counts: list[int]              # [R] how many scored tokens each sum covers


def response_logprob_sums(adapter: Any, model: Any, layout: BranchedRow, responses: Sequence[ScoredResponse], *,
                          chunk: int = 1024, checkpoint: bool = False) -> RowSums:
    """One forward of the branched row; the sum of log-probabilities over each response's scored tokens.

    A token two responses share (same predicting index, same target: a negative's tokens before its branch point)
    goes through the output head once. Sums rather than means so that a caller can pool one response over several
    placements (a fragment and its restart) before normalising: the objective stays linear in these sums."""
    if not responses:
        raise ValueError("no responses in the row")
    hidden = adapter.final_hidden_states(model, layout.input_ids, model_mask(model, layout.attention_mask),
                                         position_ids=layout.position_ids)
    key: dict[tuple[int, int], int] = {}
    members: list[list[int]] = []
    for resp in responses:
        if resp.n == 0:
            raise ValueError("a response with no scored token")
        pred, tok = targets(layout, resp)
        members.append([key.setdefault((p, t), len(key)) for p, t in zip(pred, tok)])
    uniq = list(key)
    lp = token_logprobs(adapter, model, hidden, [p for p, _ in uniq], [t for _, t in uniq], chunk=chunk,
                        checkpoint=checkpoint)
    sums = torch.stack([lp[torch.as_tensor(m, dtype=torch.long, device=lp.device)].sum() for m in members])
    return RowSums(sums=sums, counts=[len(m) for m in members])


@dataclass
class RowMargins:
    margins: torch.Tensor          # [P] float32, one per pair
    positive: torch.Tensor         # [P] s(y+ | x)
    negative: torch.Tensor         # [P] s(y- | x)
    objective: torch.Tensor        # scalar Σ w m


def row_margins(adapter: Any, model: Any, layout: BranchedRow, pairs: Sequence[Pair], *, chunk: int = 1024,
                checkpoint: bool = False) -> RowMargins:
    """Every pair's length-normalised scores, margin and the weighted sum, from one forward of the branched row
    (each response wholly inside this row)."""
    if not pairs:
        raise ValueError("no pairs in the row")
    r = response_logprob_sums(adapter, model, layout, [x for pr in pairs for x in (pr.positive, pr.negative)],
                              chunk=chunk, checkpoint=checkpoint)
    n = torch.as_tensor(r.counts, dtype=r.sums.dtype, device=r.sums.device)
    means = r.sums / n
    pos, neg = means[0::2], means[1::2]
    w = torch.as_tensor([float(pr.weight) for pr in pairs], dtype=pos.dtype, device=pos.device)
    m = pos - neg
    return RowMargins(margins=m, positive=pos, negative=neg, objective=(w * m).sum())


@contextmanager
def residual_gates(adapter: Any, model: Any, *, checkpoint: bool = False):
    """Gate every block of ``adapter.blocks(model)`` (the CURRENT list: inside a bypass, the kept blocks) at
    ``g = 1``; yields the gate vector, aligned with that list. After ``J.backward()`` its ``.grad`` holds
    ``dJ/dg_l`` per block. The forward values are the model's own."""
    blocks = list(adapter.blocks(model))
    if not blocks:
        raise ValueError("the adapter returned no blocks")
    device = next(model.parameters()).device
    gates = torch.ones(len(blocks), dtype=torch.float32, device=device, requires_grad=True)
    patched = []
    for i, block in enumerate(blocks):
        if "forward" in vars(block):
            raise RuntimeError(f"block {i} already has an instance-level forward; refusing to stack gates")
        orig = block.forward

        def gated(*args, _orig=orig, _i=i, **kwargs):
            h = _hidden_input(args, kwargs)
            out = (_checkpoint(_orig, *args, use_reentrant=False, **kwargs) if checkpoint
                   else _orig(*args, **kwargs))
            o = _hidden_output(out)
            g = gates[_i]
            zero = ((g - g.detach()) * (_wide(o) - _wide(h))).to(o.dtype)
            return _replace_output(out, o + zero)

        block.forward = gated
        patched.append(block)
    try:
        yield gates
    finally:
        for block in patched:
            del block.forward


__all__ = ["Branch", "BranchedRow", "Pair", "RowMargins", "RowSums", "ScoredResponse", "branched_row", "model_mask",
           "residual_gates", "response_logprob_sums", "row_margins", "targets", "token_logprobs"]
