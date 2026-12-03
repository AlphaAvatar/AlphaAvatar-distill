"""A fixed preference margin between two responses to the same context, read inside a packed row, and its derivative
with respect to each block's residual gate.

**Score and margin.** For a context ``x`` with a positive response ``y+`` and a negative response ``y-``::

    s(y | x) = (1 / |T_y|) Σ_{t ∈ T_y} log p(y_t | x, y_<t)
    m(x)     = s(y+ | x) - s(y- | x)
    J        = Σ_i w_i m(x_i)

``T_y`` are the response's scored tokens (the caller says which; the length normaliser is their count) and the
weights ``w_i`` are fixed by the caller. Nothing here decides what a positive or a negative is.

**Branches are ordinary causal forwards.** In a packed row a response sits where packing placed it, after everything
packed before it (earlier items included). A response that is NOT the row's own continuation is a `Branch`: the
sequence ``row[:start] + branch.tokens``, read with standard causal attention and position ids ``0 .. start+n-1`` --
exactly what a separate forward of that sequence computes. Nothing a branch adds is visible to the row or to another
branch, and the row itself is the row's own causal forward.

**Prefix reuse.** In a causal model the keys and values of ``row[:start]`` at every layer are the same in the row's
forward and in the branch's (same tokens, same positions, nothing later visible), so a branch does not recompute its
prefix: the row's forward records each attention layer's keys and values (`RowKV`), and each branch's forward reads
the first ``start`` of them before its own (`BranchKV`) under the standard causal mask offset by ``start``. A
response's tokens before its branch point are the row's tokens in the row's context, so their log-probabilities are
read from the row. Both reuses are equalities, tested against separate forwards (values and gradients).

**Gates.** `residual_gates` runs each block of the adapter's current list as
``y = h_{l+1} + (g_l - stopgrad(g_l)) * (h_{l+1} - h_l)`` at ``g_l = 1``. The forward is the model's own, bit for bit
(the added term is exactly zero), and ``dJ/dg_l = Σ_t < ∂J/∂h_{l+1}(t), Δh_l(t) >``: the first-order estimate of what
bypassing block ``l`` does to ``J`` (``J(without l) ≈ J - dJ/dg_l``; see `layer_importance`). With ``checkpoint`` each
block runs under activation checkpointing; the recorded keys and values keep their autograd history, so a branch's
gradient reaches the row's blocks through its prefix exactly as in a separate forward.

Model-generic: blocks, final hidden states (with explicit position ids, a per-layer key/value store and its mask)
and the output head come from the caller's adapter; no family, depth, length, data set or experiment lives here.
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
    """The causal sequence ``row[:start] + tokens``: its first token sits at position id ``start`` and is predicted
    from row position ``start - 1``."""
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


class RowKV:
    """The row forward's per-layer keys and values, recorded as each attention layer computes them (passed to the
    model as its key/value store; returns them unchanged, so the row's forward is the model's own). Indexed by the
    attention layer's own index, so a bypass or a resumed forward records the layers that ran. `freeze` ends the
    recording: a block recomputed later by activation checkpointing does not replace what branches already read."""

    def __init__(self) -> None:
        self.keys: dict[int, torch.Tensor] = {}
        self.values: dict[int, torch.Tensor] = {}
        self.frozen = False

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if not self.frozen:
            self.keys[int(layer_idx)], self.values[int(layer_idx)] = key_states, value_states
        return key_states, value_states

    def freeze(self) -> RowKV:
        self.frozen = True
        return self


class BranchKV:
    """A branch's key/value store: each layer's keys and values are the row's first ``start`` (`RowKV`) followed by
    the branch's own. A layer the row's forward did not run is refused (the branch would read another model)."""

    def __init__(self, row: RowKV, start: int) -> None:
        self.row, self.start = row, int(start)

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        i = int(layer_idx)
        if i not in self.row.keys:
            raise RuntimeError(f"the row's forward recorded no keys for layer {i}: the branch runs another model")
        k, v = self.row.keys[i], self.row.values[i]
        if k.shape[-2] < self.start:
            raise RuntimeError(f"the row recorded {k.shape[-2]} positions, the branch starts at {self.start}")
        return (torch.cat([k[..., :self.start, :], key_states], dim=-2),
                torch.cat([v[..., :self.start, :], value_states], dim=-2))


def causal_mask(model: Any, start: int, n: int, device: Any) -> torch.Tensor | None:
    """The standard causal mask of ``n`` queries at positions ``start .. start+n-1`` over ``start + n`` keys, in the
    form the model's attention reads (``[1, 1, n, start+n]``: a boolean keep-mask for SDPA, an additive bias for the
    eager path, which adds it to the scores). ``None`` for the row itself under SDPA (its own causal path). Any other
    attention implementation is refused rather than given a mask it might not apply."""
    impl = getattr(getattr(model, "config", None), "_attn_implementation", None)
    if impl not in ("sdpa", "eager"):
        raise ValueError(f"attention implementation {impl!r}: only sdpa and eager take an explicit causal mask here")
    if impl == "sdpa" and start == 0:
        return None
    q = torch.arange(start, start + n, device=device)[:, None]
    keep = torch.arange(start + n, device=device)[None, :] <= q
    if impl == "sdpa":
        return keep[None, None]
    dtype = next(model.parameters()).dtype
    bias = torch.zeros(keep.shape, dtype=dtype, device=device).masked_fill(~keep, torch.finfo(dtype).min)
    return bias[None, None]


def row_forward(adapter: Any, model: Any, row_ids: torch.Tensor) -> tuple[torch.Tensor, RowKV]:
    """The row's causal forward (``row_ids`` ``[1, L]``): final hidden states ``[1, L, H]`` and its recorded keys and
    values (frozen)."""
    L = int(row_ids.shape[1])
    kv = RowKV()
    pos = torch.arange(L, device=row_ids.device)[None]
    h = adapter.final_hidden_states(model, row_ids, causal_mask(model, 0, L, row_ids.device), position_ids=pos,
                                    past_key_values=kv)
    return h, kv.freeze()


def branch_forward(adapter: Any, model: Any, branch: Branch, row: RowKV, device: Any) -> torch.Tensor:
    """``branch``'s own tokens' final hidden states ``[1, n, H]``: the causal forward of ``row[:start] + tokens``
    with the prefix's keys and values read from ``row``."""
    n = len(branch.tokens)
    ids = torch.tensor([list(branch.tokens)], dtype=torch.long, device=device)
    pos = torch.arange(branch.start, branch.start + n, device=device)[None]
    return adapter.final_hidden_states(model, ids, causal_mask(model, branch.start, n, device), position_ids=pos,
                                       past_key_values=BranchKV(row, branch.start))


def check_layout(row_len: int, branches: Sequence[Branch], responses: Sequence[ScoredResponse], *,
                 max_length: int | None = None) -> None:
    """Refuse a response that scores a position its sequence does not hold, a branch outside the row, an empty
    branch, or (``max_length``) a branch whose causal sequence ``start + n`` is longer than the caller's limit."""
    for j, b in enumerate(branches):
        if not 1 <= int(b.start) <= row_len:
            raise ValueError(f"branch {j} starts at {b.start}, outside [1, {row_len}] (its first token is predicted "
                             "from the row position before it)")
        if not b.tokens:
            raise ValueError(f"branch {j} is empty")
        if max_length is not None and int(b.start) + len(b.tokens) > int(max_length):
            raise ValueError(f"branch {j}: its sequence holds {int(b.start) + len(b.tokens)} positions, over the "
                             f"limit {max_length}")
    for r, resp in enumerate(responses):
        if resp.n == 0:
            raise ValueError(f"response {r} scores no token")
        if any(not 1 <= int(p) < row_len for p in resp.row_targets):
            raise ValueError(f"response {r}: a row target outside [1, {row_len})")
        if resp.branch_targets:
            if resp.branch is None or not 0 <= int(resp.branch) < len(branches):
                raise ValueError(f"response {r}: branch targets without a branch of this row")
            nb = len(branches[resp.branch].tokens)
            if any(not 0 <= int(k) < nb for k in resp.branch_targets):
                raise ValueError(f"response {r}: a branch target outside the branch's {nb} tokens")
            if len(set(resp.branch_targets)) != len(resp.branch_targets) or \
                    len(set(resp.row_targets)) != len(resp.row_targets):
                raise ValueError(f"response {r}: a scored position counted twice")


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


@dataclass
class RowSums:
    sums: torch.Tensor             # [R] float32: Σ log p over each response's scored tokens in this row
    counts: list[int]              # [R] how many scored tokens each sum covers


def response_logprob_sums(adapter: Any, model: Any, row_ids: Sequence[int] | torch.Tensor,
                          branches: Sequence[Branch], responses: Sequence[ScoredResponse], *, chunk: int = 1024,
                          checkpoint: bool = False, max_length: int | None = None, device: Any = None,
                          forward=None) -> RowSums:
    """The row's causal forward and one causal forward per branch; the sum of log-probabilities over each response's
    scored tokens.

    A token two responses share (the same position of the same sequence, the same target) goes through the output
    head once. A branch's first token is read from the row's state at ``start - 1``. Sums rather than means so that a
    caller can pool one response over several placements (a fragment and its restart) before normalising: the
    objective stays linear in these sums. ``forward`` (optional) replaces the two forwards with the caller's own
    (``forward("row", ids)`` -> ``(hidden, RowKV)``; ``forward(j, branch, row_kv)`` -> branch hidden), for a caller
    that resumes them from recorded block inputs; the default is `row_forward` / `branch_forward`."""
    if not responses:
        raise ValueError("no responses in the row")
    dev = device if device is not None else next(model.parameters()).device
    ids = row_ids if isinstance(row_ids, torch.Tensor) else torch.tensor([list(row_ids)], dtype=torch.long, device=dev)
    L = int(ids.shape[1])
    check_layout(L, branches, responses, max_length=max_length)
    row_list = ids[0].tolist()
    #: (source, index) -> the hidden state it is read from: source -1 = the row, j = branch j
    key: dict[tuple[int, int, int], int] = {}
    members: list[list[int]] = []
    for resp in responses:
        m = []
        for p in resp.row_targets:
            m.append(key.setdefault((-1, int(p) - 1, row_list[int(p)]), len(key)))
        if resp.branch_targets:
            b = branches[resp.branch]
            for k in resp.branch_targets:
                k = int(k)
                src = (-1, int(b.start) - 1) if k == 0 else (int(resp.branch), k - 1)
                m.append(key.setdefault((*src, int(b.tokens[k])), len(key)))
        members.append(m)
    if forward is None:
        h_row, kv = row_forward(adapter, model, ids)
    else:
        h_row, kv = forward("row", ids)
    by_src: dict[int, list[tuple[int, int, int]]] = {}
    for (src, idx, tok), slot in key.items():
        by_src.setdefault(src, []).append((idx, tok, slot))
    parts = []
    for src in sorted(by_src):
        if src == -1:
            h = h_row
        else:
            h = branch_forward(adapter, model, branches[src], kv, ids.device) if forward is None \
                else forward(src, branches[src], kv)
        rows = by_src[src]
        vals = token_logprobs(adapter, model, h, [r[0] for r in rows], [r[1] for r in rows], chunk=chunk,
                              checkpoint=checkpoint)
        parts.append((torch.as_tensor([r[2] for r in rows], dtype=torch.long, device=vals.device), vals))
    lp = torch.zeros(len(key), dtype=parts[0][1].dtype, device=parts[0][1].device)
    for slots, vals in parts:
        lp = lp.index_put((slots,), vals)
    sums = torch.stack([lp[torch.as_tensor(m, dtype=torch.long, device=lp.device)].sum() for m in members])
    return RowSums(sums=sums, counts=[len(m) for m in members])


@dataclass
class RowMargins:
    margins: torch.Tensor          # [P] float32, one per pair
    positive: torch.Tensor         # [P] s(y+ | x)
    negative: torch.Tensor         # [P] s(y- | x)
    objective: torch.Tensor        # scalar Σ w m


def row_margins(adapter: Any, model: Any, row_ids: Sequence[int], branches: Sequence[Branch], pairs: Sequence[Pair],
                *, chunk: int = 1024, checkpoint: bool = False, max_length: int | None = None) -> RowMargins:
    """Every pair's length-normalised scores, margin and the weighted sum, from the row's forward and its branches'
    (each response wholly inside this row)."""
    if not pairs:
        raise ValueError("no pairs in the row")
    r = response_logprob_sums(adapter, model, row_ids, branches, [x for pr in pairs for x in (pr.positive, pr.negative)],
                              chunk=chunk, checkpoint=checkpoint, max_length=max_length)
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


__all__ = ["Branch", "BranchKV", "Pair", "RowKV", "RowMargins", "RowSums", "ScoredResponse", "branch_forward",
           "causal_mask", "check_layout", "residual_gates", "response_logprob_sums", "row_forward", "row_margins",
           "token_logprobs"]
