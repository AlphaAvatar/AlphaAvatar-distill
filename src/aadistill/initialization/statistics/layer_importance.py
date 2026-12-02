"""What removing one block does to a scalar decision margin: the first-order estimate and its exact counterpart.

A residual block computes ``h_{l+1} = h_l + f_l(h_l)``. Bypassing it (`contribution.bypassed_blocks`) hands the
next block ``h_l`` instead of ``h_{l+1}`` at EVERY position of the sequence. For a scalar ``m`` read off the forward
(here a decision margin, ``logit(r+) - logit(r-)`` at one position), a first-order Taylor expansion in the removed
update ``Δh_l = h_{l+1} - h_l`` gives

    m(T without l)  ≈  m(T) - I_l,        I_l = Σ_t < ∂m / ∂h_{l+1}(t) , Δh_l(t) >

with the inner product summed over every position ``t`` of the row the margin is read in and every hidden unit:
causal attention carries a change at an earlier position (of the same item or of an earlier one packed before it)
to the decision position, and the bypass removes the update everywhere. Positions after the decision position get
zero gradient. ``∂m / ∂h_{l+1}`` is the TOTAL derivative at the block's output residual state -- through every later
block, the final norm and the output head -- not the gradient at an attention or MLP output, and not at a
normalized tensor.

One backward pass from one margin gives that gradient at every block output at once, so a decision's importance
for all blocks costs one forward (shared by every decision read in the row) and one backward. The weights stay
frozen: nothing here asks for a parameter gradient; autograd tracks the forward because the first block's input is
made a leaf that requires grad.

`scaled_block_update` is the continuous version of the bypass (``h_l + α Δh_l``; ``α = 0`` is the bypass,
``α = 1`` the model): a finite difference at small ``1 - α`` checks the gradient's sign and placement, and the
exact bypass is what the estimate is judged against. Both are approximations of nothing else: this is a proxy
for one block's removal, not a causal theorem, and a family's adapter decides what a block is.

Model-generic: blocks, the final hidden state and the output head come from the caller's adapter
(``blocks``, ``final_hidden_states``, ``output_logits``); no family, depth or experiment lives here.
"""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch


def _hidden_input(args, kwargs):
    return args[0] if args else kwargs["hidden_states"]


def _replace_input(args, kwargs, hidden):
    if args:
        return (hidden, *args[1:]), kwargs
    return args, {**kwargs, "hidden_states": hidden}


def _hidden_output(out):
    return out[0] if isinstance(out, tuple) else out


def _replace_output(out, hidden):
    return (hidden, *out[1:]) if isinstance(out, tuple) else hidden


def _wide(t: torch.Tensor) -> torch.Tensor:
    """``t`` in at least float32 (a float64 model keeps float64)."""
    return t.to(torch.promote_types(t.dtype, torch.float32))


@dataclass
class ResidualTrace:
    """Each block's residual input ``h_l`` and output ``h_{l+1}``, keyed by the block's index in the adapter's list.

    The tensors are the ones the forward used: a block's output IS the next block's input, so a gradient taken at
    ``outputs[l]`` is the total derivative through everything downstream."""
    inputs: dict[int, torch.Tensor] = field(default_factory=dict)
    outputs: dict[int, torch.Tensor] = field(default_factory=dict)

    @property
    def n_blocks(self) -> int:
        return len(self.outputs)

    def update(self, index: int) -> torch.Tensor:
        """``Δh_l = h_{l+1} - h_l`` in at least float32: the difference of the two stored states (what a bypass
        removes), computed after upcasting so no rounding of the low-precision subtraction enters it."""
        return _wide(self.outputs[index].detach()) - _wide(self.inputs[index].detach())


@contextmanager
def traced_residual_stream(adapter: Any, model: Any, *, requires_grad: bool = False):
    """Record every block's residual input and output during ONE forward run inside the context.

    With ``requires_grad`` the first block's input is replaced by a detached copy that requires grad, so autograd
    records the forward through frozen weights (no parameter gradient is ever requested); run the forward under
    ``torch.enable_grad()``. The values are unchanged: the copy holds the same numbers."""
    blocks = list(adapter.blocks(model))
    if not blocks:
        raise ValueError("the adapter returned no blocks")
    trace = ResidualTrace()
    handles = []

    def make_leaf(module, args, kwargs):
        return _replace_input(args, kwargs, _hidden_input(args, kwargs).detach().requires_grad_(True))

    for i, block in enumerate(blocks):
        if i == 0 and requires_grad:
            handles.append(block.register_forward_pre_hook(make_leaf, with_kwargs=True))

        def record_in(module, args, kwargs, _i=i):
            trace.inputs[_i] = _hidden_input(args, kwargs)

        def record_out(module, args, out, _i=i):
            trace.outputs[_i] = _hidden_output(out)

        handles.append(block.register_forward_pre_hook(record_in, with_kwargs=True))
        handles.append(block.register_forward_hook(record_out))
    try:
        yield trace
    finally:
        for h in handles:
            h.remove()


@contextmanager
def scaled_block_update(adapter: Any, model: Any, index: int, alpha: float):
    """Run block ``index`` as ``h_l + alpha * (h_{l+1} - h_l)``: its residual update scaled by ``alpha``.

    ``alpha = 1`` installs nothing (the model itself, bit for bit); ``alpha = 0`` hands the next block exactly
    ``h_l`` (the bypass's input to every later block). The mix is computed in at least float32 and cast back to the
    block's dtype."""
    blocks = list(adapter.blocks(model))
    if not 0 <= int(index) < len(blocks):
        raise ValueError(f"block {index} is out of range for {len(blocks)} blocks")
    alpha = float(alpha)
    if alpha == 1.0:
        yield model
        return
    held: dict[str, torch.Tensor] = {}

    def keep(module, args, kwargs):
        held["h"] = _hidden_input(args, kwargs)

    def mix(module, args, out):
        h_in, h_out = held.pop("h"), _hidden_output(out)
        new = (_wide(h_in) + alpha * (_wide(h_out) - _wide(h_in))).to(h_out.dtype)
        return _replace_output(out, new)

    b = blocks[int(index)]
    handles = [b.register_forward_pre_hook(keep, with_kwargs=True), b.register_forward_hook(mix)]
    try:
        yield model
    finally:
        for h in handles:
            h.remove()


def decision_logits(adapter: Any, model: Any, input_ids: torch.Tensor, rows: Sequence[int], cols: Sequence[int],
                    attention_mask: torch.Tensor | None = None) -> torch.Tensor:
    """``[N, V]`` logits (at least float32) read at ``(rows[i], cols[i])``: the next-token distribution AFTER token ``cols[i]``
    of row ``rows[i]`` (the decision position is the item's last token, whose successor the model predicts). Exactly
    the model's own logits there: ``output_logits(final_hidden_states)`` (the adapter's contract)."""
    hidden = adapter.final_hidden_states(model, input_ids, attention_mask)
    r = torch.as_tensor(list(rows), dtype=torch.long, device=hidden.device)
    c = torch.as_tensor(list(cols), dtype=torch.long, device=hidden.device)
    return _wide(adapter.output_logits(model, hidden[r, c]))


def margins(logits: torch.Tensor, positive: Sequence[int], negative: Sequence[int]) -> torch.Tensor:
    """``logit[r+] - logit[r-]`` per decision: for two single-token candidates read at the same position this equals
    ``log P(r+) - log P(r-)`` (the normalizer cancels)."""
    p = torch.as_tensor(list(positive), dtype=torch.long, device=logits.device)
    n = torch.as_tensor(list(negative), dtype=torch.long, device=logits.device)
    idx = torch.arange(int(logits.shape[0]), device=logits.device)
    return logits[idx, p] - logits[idx, n]


@dataclass
class GradientImportance:
    importance: torch.Tensor       #: [N, L] float64: I[c, l] = Σ_{t <= p_c} <∂m_c/∂h_{l+1}(t), Δh_l(t)>
    margins: torch.Tensor          #: [N] (at least float32), the forward's margins (the same forward the gradients are of)
    logits: torch.Tensor           #: [N, V] decision logits of that forward (at least float32)
    n_backward: int


def gradient_importance(adapter: Any, model: Any, input_ids: torch.Tensor, rows: Sequence[int],
                        cols: Sequence[int], positive: Sequence[int], negative: Sequence[int], *,
                        attention_mask: torch.Tensor | None = None) -> GradientImportance:
    """Every decision's first-order importance for every block, from one forward and one backward per decision.

    Decision ``c`` reads its margin at ``(rows[c], cols[c])``; its importance for block ``l`` is the float64 sum,
    over positions ``0 .. cols[c]`` of row ``rows[c]``, of the inner product (in at least float32) of the margin's
    gradient at the block's output with the block's update. (Other rows of the batch do not see this row; later positions have zero
    gradient by causality.)"""
    rows, cols = [int(r) for r in rows], [int(c) for c in cols]
    if not (len(rows) == len(cols) == len(positive) == len(negative)):
        raise ValueError("rows, cols, positive and negative must have one entry per decision")
    if not rows:
        raise ValueError("no decisions")
    with torch.enable_grad(), traced_residual_stream(adapter, model, requires_grad=True) as trace:
        logits = decision_logits(adapter, model, input_ids, rows, cols, attention_mask)
    m = margins(logits, positive, negative)
    n_blocks = trace.n_blocks
    outs = [trace.outputs[i] for i in range(n_blocks)]
    out = torch.zeros(len(rows), n_blocks, dtype=torch.float64)
    for k, (r, c) in enumerate(zip(rows, cols)):
        grads = torch.autograd.grad(m[k], outs, retain_graph=k < len(rows) - 1, allow_unused=True)
        with torch.no_grad():
            for i, g in enumerate(grads):
                if g is None:
                    continue
                upd = _wide(trace.outputs[i][r, : c + 1].detach()) - _wide(trace.inputs[i][r, : c + 1].detach())
                out[k, i] = float((_wide(g[r, : c + 1]) * upd).sum(dtype=torch.float64))
        del grads
    return GradientImportance(importance=out, margins=m.detach(), logits=logits.detach(), n_backward=len(rows))


@contextmanager
def _frozen(model: Any):
    """Every parameter ``requires_grad=False`` inside (restored after): no parameter gradient and no graph through
    a block whose input does not require grad."""
    flags = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in flags:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, f in flags:
            p.requires_grad_(f)


@dataclass
class SweepImportance(GradientImportance):
    #: per block, from the top: whether recomputing the block from its recorded input and call reproduced the
    #: recorded output bit for bit (the reverse sweep differentiates the recomputation)
    recompute_equal: dict[int, bool] = field(default_factory=dict)


def gradient_importance_sweep(adapter: Any, model: Any, input_ids: torch.Tensor, rows: Sequence[int],
                              cols: Sequence[int], positive: Sequence[int], negative: Sequence[int], *,
                              attention_mask: torch.Tensor | None = None) -> SweepImportance:
    """`gradient_importance`'s quantity with the memory of ONE block's graph instead of the whole model's.

    One forward without a graph records each block's residual input, output and call; the last block's output is
    made a grad leaf, so only the final norm and the output head are differentiated to give each decision's
    cotangent at ``h_L``. Then, from the last block down, each block is recomputed ONCE from its recorded input and
    call (with a graph for that block alone) and every decision's cotangent is pulled through it: the cotangent at
    its output, ``∂m_c/∂h_{l+1}``, is the total derivative (everything downstream already accumulated), its inner
    product with the block's update is ``I[c, l]``, and the pullback gives ``∂m_c/∂h_l`` for the block below.

    The same chain rule as one backward per decision through the whole graph, and the same compute (one extra
    forward); the peak memory is the stored residual states, one block's graph and two cotangents per decision."""
    rows, cols = [int(r) for r in rows], [int(c) for c in cols]
    if not (len(rows) == len(cols) == len(positive) == len(negative)):
        raise ValueError("rows, cols, positive and negative must have one entry per decision")
    if not rows:
        raise ValueError("no decisions")
    blocks = list(adapter.blocks(model))
    n_blocks, n = len(blocks), len(rows)
    calls: dict[int, tuple] = {}
    ins: dict[int, torch.Tensor] = {}
    outs: dict[int, torch.Tensor] = {}
    handles = []
    for i, block in enumerate(blocks):
        def rec_in(module, args, kwargs, _i=i):
            calls[_i] = (args, kwargs)
            ins[_i] = _hidden_input(args, kwargs)

        def rec_out(module, args, out, _i=i):
            h = _hidden_output(out)
            if _i == n_blocks - 1:
                leaf = h.detach().requires_grad_(True)
                outs[_i] = leaf
                return _replace_output(out, leaf)
            outs[_i] = h
            return None
        handles.append(block.register_forward_pre_hook(rec_in, with_kwargs=True))
        handles.append(block.register_forward_hook(rec_out))
    imp = torch.zeros(n, n_blocks, dtype=torch.float64)
    equal: dict[int, bool] = {}
    with _frozen(model):
        try:
            with torch.enable_grad():
                logits = decision_logits(adapter, model, input_ids, rows, cols, attention_mask)
                m = margins(logits, positive, negative)
        finally:
            for h in handles:
                h.remove()
        top = outs[n_blocks - 1]
        cot = [torch.autograd.grad(m[k], top, retain_graph=k < n - 1)[0] for k in range(n)]
        m, logits = m.detach(), logits.detach()
        for layer in reversed(range(n_blocks)):
            with torch.no_grad():
                upd = _wide(outs[layer].detach()) - _wide(ins[layer].detach())
                for k, (r, c) in enumerate(zip(rows, cols)):
                    imp[k, layer] = float((_wide(cot[k][r, : c + 1]) * upd[r, : c + 1]).sum(dtype=torch.float64))
                del upd
            if layer == 0:
                break
            leaf = ins[layer].detach().requires_grad_(True)
            args, kwargs = calls[layer]
            a2, k2 = _replace_input(args, kwargs, leaf)
            with torch.enable_grad():
                again = _hidden_output(blocks[layer](*a2, **k2))
            equal[layer] = bool(torch.equal(again.detach(), outs[layer].detach()))
            cot = [torch.autograd.grad(again, leaf, grad_outputs=cot[k], retain_graph=k < n - 1)[0]
                   for k in range(n)]
            del again, leaf
    return SweepImportance(importance=imp, margins=m, logits=logits, n_backward=n * n_blocks,
                           recompute_equal=equal)


@torch.no_grad()
def block_geometry(trace: ResidualTrace, mask: torch.Tensor) -> dict[str, list[float]]:
    """Per block, over the positions ``mask`` selects (``[B, T]`` bool): the sums of ``cos(h_l, h_{l+1})`` (Block
    Influence is ``1 - mean cos``), of ``||Δh_l||`` and of ``||h_l||``, and the position count -- float64 sums of
    per-position values (at least float32), so rows and batches merge by addition."""
    out = {"cos_sum": [], "update_norm_sum": [], "input_norm_sum": [], "positions": []}
    for i in range(trace.n_blocks):
        hin, hout = _wide(trace.inputs[i].detach()), _wide(trace.outputs[i].detach())
        msk = mask.to(hin.device)
        a, b = hin[msk], hout[msk]
        cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
        out["cos_sum"].append(float(cos.sum(dtype=torch.float64)))
        out["update_norm_sum"].append(float((b - a).norm(dim=-1).sum(dtype=torch.float64)))
        out["input_norm_sum"].append(float(a.norm(dim=-1).sum(dtype=torch.float64)))
        out["positions"].append(int(msk.sum()))
    return out


__all__ = ["GradientImportance", "ResidualTrace", "SweepImportance", "block_geometry", "decision_logits",
           "gradient_importance", "gradient_importance_sweep", "margins", "scaled_block_update",
           "traced_residual_stream"]
