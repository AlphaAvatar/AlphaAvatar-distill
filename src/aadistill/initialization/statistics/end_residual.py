"""End-of-stack representation change of bypassing one block of the CURRENT model (generic mechanism).

**Where it is read.** The end of the stack is the INPUT of the model's final norm: the residual stream after the last
surviving block, before the final norm. The caller hands in the final-norm module (an architecture adapter's
``final_norm(model)``); this module holds no layer index, dimension or model constant. The final norm's output is
recorded beside it, for diagnostics only.

**The reference** is the current model: ONE forward with ``skip`` bypassed (`captured_end`) records every surviving
block's input and the final norm's input and output. It is re-read for every current model; nothing of another
model's forward is kept.

**The model without candidate ``b``.** Bypassing ``b`` leaves every block before ``b`` computing what it computed
(each reads only its input, causally), so ``b``'s recorded input is what the first surviving block after ``b``
receives. `end_without` runs the surviving blocks AFTER ``b`` on that input to the end of the stack, over the whole
sequence, with the mask and position embeddings the model derives from the ids, and the final norm on what they
return (`contribution.resumed_after_block`). Every one of those blocks recomputes its attention's keys and values
from its changed input at every position; no key/value cache exists (``config.use_cache=False``, required by
`contribution.bypassed_blocks`). When ``b`` is the last surviving block, nothing runs after it: the end without it is
``b``'s input itself, and the final norm is applied to that tensor. `bypassed_end` computes the same pair from a FULL
forward bypassing ``skip | {b}``: the reference the prefix reuse must equal.

**Statistics** (`masked_end_sums`) are float64: each position's tensors are converted to float64 BEFORE any
difference, square or product, then summed per group of positions in float64 (`SUMS`). Nothing is divided by an
energy, a token count or the hidden dimension, and no square root is taken of the error; which positions form a group,
the weights and the aggregation over groups are the caller's.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import torch

from aadistill.initialization.statistics.contribution import (_decoder_layers, _hidden_input, bypassed_blocks,
                                                               resumed_after_block)

#: the float64 sums kept per group of positions, in this order (``y`` the current model's end, ``a`` the end with the
#: candidate bypassed, ``N`` the final norm):
#:   num      sum ||a - y||^2             (the score's term)
#:   ref      sum ||y||^2                 (diagnostic: the current model's end energy)
#:   alt      sum ||a||^2                 (diagnostic: the candidate-bypassed end energy)
#:   dot      sum <a, y>                  (num = alt + ref - 2 dot up to rounding: a consistency check)
#:   post     sum ||N(a) - N(y)||^2       (diagnostic: the error after the final norm)
#:   cosd     sum (1 - cos(a, y))         (diagnostic: per-position cosine distance, over positions where it is defined)
#:   ref_norm sum ||y||                   (diagnostic: per-position norm of the current model's end)
#:   alt_norm sum ||a||                   (diagnostic: per-position norm of the candidate-bypassed end)
#:   cos_undefined                        (the positions where a zero-norm end leaves the cosine undefined; such a
#:                                         position adds nothing to ``cosd`` and is never given a value)
SUMS = ("num", "ref", "alt", "dot", "post", "cosd", "ref_norm", "alt_norm", "cos_undefined")


def _out(out):
    return out[0] if isinstance(out, tuple) else out


@contextmanager
def _final_norm_io(final_norm):
    """Record the final norm's input and output over ONE forward; refuse a forward that calls it more than once
    (its input would then not be one end of the stack)."""
    got: dict[str, Any] = {"calls": 0}

    def hook(module, args, kwargs, out):
        got["calls"] += 1
        got["end"] = _hidden_input(args, kwargs)
        got["end_normed"] = _out(out)
    h = final_norm.register_forward_hook(hook, with_kwargs=True)
    try:
        yield got
    finally:
        h.remove()
    if got["calls"] != 1:
        raise RuntimeError(f"the final norm ran {got['calls']} times in one forward; its input is not one end of "
                           "the stack")


@contextmanager
def captured_end(model, final_norm, skip: Collection[int]):
    """Bypass ``skip`` and record, for ONE forward run inside: every surviving block's input (``store["in"][i]``,
    original indices), the final norm's input (``store["end"]``, the end of the stack) and output
    (``store["end_normed"]``)."""
    layers = _decoder_layers(model)
    skip = {int(i) for i in skip}
    store: dict[str, Any] = {"in": {}}
    handles = []
    for i in range(len(layers)):
        if i in skip:
            continue

        def record(module, args, kwargs, _i=i):
            store["in"][_i] = _hidden_input(args, kwargs)
        handles.append(layers[i].register_forward_pre_hook(record, with_kwargs=True))
    try:
        with _final_norm_io(final_norm) as io, bypassed_blocks(model, skip):
            yield store
    finally:
        for h in handles:
            h.remove()
    store["end"], store["end_normed"] = io["end"], io["end_normed"]


def surviving_after(n_layers: int, skip: Collection[int], candidate: int) -> list[int]:
    """The surviving blocks after ``candidate`` (original indices): what re-runs when it is bypassed."""
    skip = {int(i) for i in skip}
    return [i for i in range(int(candidate) + 1, int(n_layers)) if i not in skip]


def end_without(forward, model, final_norm, skip: Collection[int], candidate: int,
                store) -> tuple[torch.Tensor, torch.Tensor]:
    """(end, final-normed end) of the current model with ``candidate`` also bypassed, from ``candidate``'s recorded
    input in ``store`` (`captured_end` of the same ids): the surviving blocks after it re-run on that input through the
    end of the stack and the final norm, in one call of ``forward()``; or, when ``candidate`` is the last surviving
    block, its input itself and the final norm applied to it."""
    layers = _decoder_layers(model)
    skip = {int(i) for i in skip}
    c = int(candidate)
    if c in skip or c not in store["in"]:
        raise ValueError(f"block {c} does not survive {sorted(skip)}; it has no recorded input")
    h = store["in"][c]
    if not surviving_after(len(layers), skip, c):
        return h, _out(final_norm(h))
    with _final_norm_io(final_norm) as io, resumed_after_block(model, skip, c, h):
        forward()
    return io["end"], io["end_normed"]


@torch.no_grad()
def bypassed_end(forward, model, final_norm, skip: Collection[int], candidate: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(end, final-normed end) from a FULL forward of the model bypassing ``skip | {candidate}``: what `end_without`
    must equal (the equivalence check of the prefix reuse)."""
    with _final_norm_io(final_norm) as io, bypassed_blocks(model, {int(s) for s in skip} | {int(candidate)}):
        forward()
    return io["end"], io["end_normed"]


def masked_end_sums(end: torch.Tensor, end_alt: torch.Tensor, normed: torch.Tensor, normed_alt: torch.Tensor,
                    groups: Mapping[Any, torch.Tensor]) -> dict[Any, tuple[float, ...]]:
    """Per group of positions (``groups[key]``: a 1-D index tensor into the sequence axis of ``[1, L, H]`` or
    ``[L, H]`` tensors), the float64 sums `SUMS` of the current end ``end`` (y) and the candidate-bypassed end
    ``end_alt`` (a), and of their final-normed values. Each selected position is converted to float64 before any
    arithmetic. The cosine of a position where either end has zero norm is undefined: it is counted in
    ``cos_undefined`` and contributes nothing to ``cosd`` (never a substituted value)."""
    def flat(t):
        return t[0] if t.dim() == 3 else t
    y, a, yn, an = (flat(t) for t in (end, end_alt, normed, normed_alt))
    out = {}
    for key, idx in groups.items():
        idx = idx.to(y.device)
        if not idx.numel():
            out[key] = tuple(0.0 for _ in SUMS)
            continue
        Y, A = y.index_select(0, idx).to(torch.float64), a.index_select(0, idx).to(torch.float64)
        YN, AN = yn.index_select(0, idx).to(torch.float64), an.index_select(0, idx).to(torch.float64)
        ref, alt, dot = Y.pow(2).sum(-1), A.pow(2).sum(-1), (A * Y).sum(-1)
        ny, na = ref.sqrt(), alt.sqrt()
        defined = (ny * na) > 0
        cosd = (1.0 - dot[defined] / (ny[defined] * na[defined])).sum() if bool(defined.any()) \
            else torch.zeros((), dtype=torch.float64, device=Y.device)
        s = torch.stack([(A - Y).pow(2).sum(-1).sum(), ref.sum(), alt.sum(), dot.sum(), (AN - YN).pow(2).sum(-1).sum(),
                         cosd, ny.sum(), na.sum(), (~defined).sum().to(torch.float64)])
        out[key] = tuple(float(v) for v in s.tolist())
    return out


@torch.no_grad()
def row_end_sums(forward, model, final_norm, skip: Collection[int], candidates: Sequence[int],
                 groups: Mapping[Any, torch.Tensor]) -> dict[int, dict[Any, tuple[float, ...]]]:
    """For one sequence: candidate -> group -> `masked_end_sums`, from ONE captured forward of the current model
    (``skip`` bypassed) and, per candidate, the re-run of the surviving blocks after it (`end_without`)."""
    layers = _decoder_layers(model)
    skip = {int(s) for s in skip}
    surv = [i for i in range(len(layers)) if i not in skip]
    bad = [int(c) for c in candidates if int(c) not in surv]
    if bad:
        raise ValueError(f"candidates {bad} do not survive {sorted(skip)}")
    with captured_end(model, final_norm, skip) as store:
        forward()
    y, yn = store["end"], store["end_normed"]
    out = {}
    for c in candidates:
        a, an = end_without(forward, model, final_norm, skip, int(c), store)
        out[int(c)] = masked_end_sums(y, a, yn, an, groups)
        del a, an
    del store
    return out
