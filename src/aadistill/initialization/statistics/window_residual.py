"""Local window residual-update error of bypassing one block of the CURRENT model (generic mechanism).

A window is a run of consecutive SURVIVING blocks of the current model that contains one candidate block ``b``:
``path = (p_0, ..., p_k)``. With ``x`` the hidden state the current model feeds ``p_0`` and ``y`` what ``p_k``
returns (one forward of the current model, `captured_block_io`), the window's residual update is ``r = y - x``.
Bypassing ``b`` leaves every block of the path before ``b`` computing what it computed (their input is unchanged),
so the window's output without ``b`` is the path's blocks AFTER ``b`` run on ``b``'s own input -- or ``b``'s input
itself when ``b`` ends the path (`window_output_without`). Those later blocks are re-run on the changed input over the
whole sequence: their attention reads keys and values recomputed from that input at every position, with the masks
and position embeddings the model derives from the ids (`replayed_blocks`); only the statistics are restricted to
positions (`masked_sums`).

Which blocks form a window (the neighbours of ``b``, what happens at the ends), the scored positions, the weights and
the aggregation over items are the caller's: this module holds no layer index, window rule, data or model constant.
It requires ``config.use_cache=False`` (`contribution.bypassed_blocks`).

Statistics are float64: each position's squared norm and inner product are computed from the float64 upcast of the
model's tensors, and summed per group of positions in float64, numerator and denominator kept apart (never a mean of
per-position ratios).
"""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

from aadistill.initialization.statistics.contribution import (_decoder_layers, _hidden_input, bypassed_blocks)

#: the four float64 sums kept per group of positions, in this order
SUMS = ("num", "den", "alt", "dot")


@dataclass(frozen=True)
class Window:
    """``candidate`` and the consecutive surviving blocks ``path`` (original indices, increasing) that contain it."""
    candidate: int
    path: tuple[int, ...]

    def check(self, surviving: Sequence[int]) -> None:
        """Refuse a path that is not a contiguous run of ``surviving`` holding the candidate, or that would leave
        nothing to compare (a path of the candidate alone)."""
        surv = [int(i) for i in surviving]
        p = [int(i) for i in self.path]
        if int(self.candidate) not in p:
            raise ValueError(f"window {p} does not hold its candidate {self.candidate}")
        if len(p) < 2:
            raise ValueError(f"window {p}: a path of the candidate alone compares nothing")
        if any(i not in surv for i in p):
            raise ValueError(f"window {p} holds a block that does not survive ({sorted(set(p) - set(surv))})")
        k = surv.index(p[0])
        if surv[k:k + len(p)] != p:
            raise ValueError(f"window {p} is not a run of consecutive surviving blocks {surv}")

    @property
    def after(self) -> tuple[int, ...]:
        """The path's blocks after the candidate (re-run on the candidate's input when it is bypassed)."""
        return tuple(i for i in self.path if i > int(self.candidate))


class _Stop(Exception):
    """Raised by the hook that has what a replay needs, so no later block of the forward runs."""


@contextmanager
def captured_block_io(model, skip: Collection[int]):
    """Bypass ``skip`` and record, for ONE forward run inside, every surviving block's input (``store["in"][i]``)
    and what the last surviving block returns (``store["out_last"]``, ``store["last"]`` its index). A surviving
    block's output is the next surviving block's input, so these are every block's input and output."""
    layers = _decoder_layers(model)
    skip = {int(i) for i in skip}
    surv = [i for i in range(len(layers)) if i not in skip]
    store: dict[str, Any] = {"in": {}, "last": surv[-1] if surv else None, "out_last": None}
    handles = []
    for i in surv:
        def record(module, args, kwargs, _i=i):
            store["in"][_i] = _hidden_input(args, kwargs)
        handles.append(layers[i].register_forward_pre_hook(record, with_kwargs=True))

    def record_out(module, args, kwargs, out):
        store["out_last"] = out[0] if isinstance(out, tuple) else out
    if surv:
        handles.append(layers[surv[-1]].register_forward_hook(record_out, with_kwargs=True))
    try:
        with bypassed_blocks(model, skip):
            yield store
    finally:
        for h in handles:
            h.remove()


def output_of(store: Mapping[str, Any], block: int, surviving: Sequence[int]) -> torch.Tensor:
    """What surviving ``block`` returned in the captured forward: the next surviving block's input, or the recorded
    output of the last one."""
    surv = [int(i) for i in surviving]
    k = surv.index(int(block))
    return store["in"][surv[k + 1]] if k + 1 < len(surv) else store["out_last"]


def replayed_blocks(forward, model, skip: Collection[int], run: Sequence[int], hidden) -> torch.Tensor:
    """What the consecutive surviving blocks ``run`` return when the first of them receives ``hidden``: one call of
    ``forward()`` (the caller's forward of the SAME ids as the captured one) with every other block bypassed,
    ``hidden`` injected as ``run[0]``'s input and the forward stopped once ``run[-1]`` has returned. The blocks run
    over the whole sequence, with the mask and position embeddings the model derives from the ids."""
    layers = _decoder_layers(model)
    run = [int(i) for i in run]
    skip = {int(i) for i in skip}
    if not run or any(i in skip for i in run) or run != sorted(set(run)):
        raise ValueError(f"replay of {run} with {sorted(skip)} bypassed: not distinct increasing surviving blocks")
    surv = [i for i in range(len(layers)) if i not in skip]
    k = surv.index(run[0])
    if surv[k:k + len(run)] != run:
        raise ValueError(f"replay of {run}: not consecutive surviving blocks of {surv}")
    got: dict[str, Any] = {}

    def inject(module, args, kwargs):
        if args:
            return (hidden, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": hidden}

    def stop(module, args, kwargs, out):
        got["out"] = out[0] if isinstance(out, tuple) else out
        raise _Stop

    h1 = layers[run[0]].register_forward_pre_hook(inject, with_kwargs=True)
    h2 = layers[run[-1]].register_forward_hook(stop, with_kwargs=True)
    try:
        with bypassed_blocks(model, set(range(len(layers))) - set(run)):
            forward()
    except _Stop:
        pass
    finally:
        h1.remove()
        h2.remove()
    if "out" not in got:
        raise RuntimeError(f"the replay of {run} never reached block {run[-1]}")
    return got["out"]


def window_output_without(forward, model, skip: Collection[int], window: Window, store) -> torch.Tensor:
    """The window's output with its candidate bypassed: the path's later blocks re-run on the candidate's input from
    the captured forward, or that input itself when the candidate ends the path."""
    h = store["in"][int(window.candidate)]
    return replayed_blocks(forward, model, skip, window.after, h) if window.after else h


def window_reference(store, window: Window, surviving: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """(``x``, ``y``): the path's input and output in the captured forward of the current model."""
    return store["in"][int(window.path[0])], output_of(store, window.path[-1], surviving)


def masked_sums(x: torch.Tensor, y: torch.Tensor, y_alt: torch.Tensor,
                groups: Mapping[Any, torch.Tensor]) -> dict[Any, tuple[float, float, float, float]]:
    """Per group of positions (``groups[key]``: a 1-D index tensor into the sequence axis of ``[1, L, H]`` or
    ``[L, H]`` tensors), the float64 sums ``SUMS``:

    * ``num`` = sum ||y_alt - y||^2 (the squared error of the window's output, i.e. of its residual update),
    * ``den`` = sum ||y - x||^2 (the reference residual-update energy),
    * ``alt`` = sum ||y_alt - x||^2 (the energy of the residual update without the candidate),
    * ``dot`` = sum <y_alt - x, y - x>.

    ``num = alt + den - 2 dot`` up to rounding (a consistency check the caller may make)."""
    def flat(t):
        t = t[0] if t.dim() == 3 else t
        return t.to(torch.float64)
    x64, y64, a64 = flat(x), flat(y), flat(y_alt)
    r = y64 - x64
    ra = a64 - x64
    per = torch.stack([(a64 - y64).pow(2).sum(-1), r.pow(2).sum(-1), ra.pow(2).sum(-1), (ra * r).sum(-1)])
    out = {}
    for key, idx in groups.items():
        idx = idx.to(per.device)
        s = per.index_select(1, idx).sum(1) if idx.numel() else torch.zeros(4, dtype=torch.float64)
        out[key] = tuple(float(v) for v in s.tolist())
    return out


@torch.no_grad()
def row_window_sums(forward, model, skip: Collection[int], windows: Sequence[Window],
                    groups: Mapping[Any, torch.Tensor]) -> dict[int, dict[Any, tuple[float, float, float, float]]]:
    """For one sequence: candidate -> group -> `masked_sums`, from ONE captured forward of the current model
    (``skip`` bypassed) and, per window, the replay of the blocks after its candidate."""
    layers = _decoder_layers(model)
    surv = [i for i in range(len(layers)) if i not in {int(s) for s in skip}]
    for w in windows:
        w.check(surv)
    with captured_block_io(model, skip) as store:
        forward()
    out = {}
    for w in windows:
        x, y = window_reference(store, w, surv)
        y_alt = window_output_without(forward, model, skip, w, store)
        out[int(w.candidate)] = masked_sums(x, y, y_alt, groups)
        del y_alt
    del store
    return out


@torch.no_grad()
def bypassed_window_output(forward, model, skip: Collection[int], window: Window) -> torch.Tensor:
    """The window's output with its candidate bypassed, from a FULL forward of the model bypassing ``skip`` and the
    candidate: what the last block of the path without the candidate returns. The reference `row_window_sums`'s
    replay must equal (the equivalence check of the cached computation)."""
    layers = _decoder_layers(model)
    rest = [i for i in window.path if i != int(window.candidate)]
    got: dict[str, Any] = {}

    def keep(module, args, kwargs, out):
        got["out"] = out[0] if isinstance(out, tuple) else out
    h = layers[rest[-1]].register_forward_hook(keep, with_kwargs=True)
    try:
        with bypassed_blocks(model, set(int(s) for s in skip) | {int(window.candidate)}):
            forward()
    finally:
        h.remove()
    return got["out"]
