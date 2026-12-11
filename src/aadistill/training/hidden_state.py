"""Hidden-state distillation at logical layers: the student's layer outputs against the teacher's, row by row.

**What is compared.** For each configured pair ``(student layer s, teacher layer t)``: the student's residual stream
after logical layer ``s`` and the teacher's after its layer ``t`` -- both the raw output of a whole decoder block
(attention, FFN, both norms and both residual adds), before any final norm. The final RMSNorm's output is not a
hidden-state target; it reaches the loss only through the output head (CE and KD). Both models run the same packed
input ids under the same position rule; the teacher runs without a graph and its states are targets only, never
inputs to the student.

**Rows.** The prediction positions of the KD term (``rows``: flat indices ``b * T + t`` into the ``[B, T]`` sequence,
``t`` the position whose state predicts token ``t + 1``) -- the same positions, with no extra offset, whose final
state reaches the output head for KD.

**The error** is one of three (``loss.hidden_state.error``), each over the L configured pairs and the step's KD rows
M (the effective batch, every micro-batch of the optimizer step), d the hidden width:

``relative_squared_error_v1`` (per-token teacher-energy normalization)
    ``1 / (L |M|) sum_l sum_t ||s - h||^2 / ||h||^2``: each (row, layer) divided by the target's own energy at that
    row, so the term is dimensionless and every (row, layer) counts once whatever the residual norm there. The
    trainer divides the sum by (pairs x the step's KD rows).
``squared_error_v1`` (plain MSE)
    ``1 / (L |M| d) sum_l sum_t ||s - h||^2``: no denominator, so a layer or row with a large residual norm weighs
    in proportion to its squared scale. The trainer divides the sum by (pairs x KD rows x width).
``layer_relative_squared_error_v1`` (per-layer teacher-energy normalization; SquareHead's ratio)
    ``1 / L sum_l [sum_t ||s - h||^2] / [sum_t ||h||^2]``: per logical layer the summed squared error over the
    WHOLE step's rows divided by the summed target energy over the same rows, then a mean over layers. The
    denominator is a sum over every micro-batch of the step, so the trainer computes it before any micro-batch's
    backward (`layer_energy` over the step's teacher targets) and hands it to each micro-batch: the micro-batch
    sums ``sum_l (1/E_l) sum_{t in M_i} ||s - h||^2`` then add up to the formula exactly, and no micro-batch's graph
    waits for another's. A ratio per micro-batch, averaged, would be another estimator and is not computed.

**Numerics.** Teacher states are the teacher's own dtype (bfloat16 in training), student states the student's
residual stream; every error is accumulated in float32 (float64 for a float64 state) and a layer's energy sum in
float64. For EVERY error, a non-finite teacher target is refused; ``relative_squared_error_v1`` also refuses a row
energy that is zero or non-finite and an inverse energy that is not finite (a denominator so small that its inverse
overflows), ``layer_relative_squared_error_v1`` a layer energy that is zero or non-finite. A micro-batch's loss that
is not finite is refused at `finish`, for every error. Nothing is clamped, no epsilon is added, no row is skipped or
re-weighted beyond the formula. Each numeric refusal is a `NonFiniteHiddenState` (a `HiddenStateError`), so a trainer
can tell it from a configuration error and refuse the optimizer update with its evidence (2026-12-11: before, the
per-token branch skipped the target check and `finish` did not check its loss, so a NaN target passed silently and an
infinite one got the inverse energy 0).

**Memory.** `relative_squared_error_sum` is its own autograd function: it keeps a reference to the student state (the
tensor the next block's checkpoint keeps anyway), the target rows and their inverse energies -- never a gathered
copy of the student rows -- and builds the ``[B, T, H]`` gradient only in the backward.

**No double registration.** The student's states are handed over by its own logical-layer loop
(`RecurrentDepthModel.forward(hidden_supervision=...)`), outside any checkpointed block call; the teacher's are taken
by forward hooks in a forward without a graph, each hooked layer required to run exactly once.

Nothing here names a model, a depth or a schedule: the pairs and the weight are the caller's configuration (P3).
"""
from __future__ import annotations

import contextlib
from collections.abc import Iterable, Mapping, Sequence

import torch

OBJECTIVE_ID = "hidden_state_relative_squared_error/v1"
TOKEN, RAW, LAYER = "relative_squared_error_v1", "squared_error_v1", "layer_relative_squared_error_v1"
ERRORS = (TOKEN, RAW, LAYER)
ROW_SETS = ("kd",)
REDUCTION_ID = ("sum over pairs and KD rows of ||s - h||^2 / ||h||^2, divided by (pairs x the step's KD rows); "
                "s the student's logical-layer output, h the teacher's layer output, both before the final norm")
#: the two errors added 2026-12-11 (V3-MSE); ``relative_squared_error_v1`` keeps the identity above unchanged
OBJECTIVE_IDS = {TOKEN: OBJECTIVE_ID, RAW: "hidden_state_squared_error/v1",
                 LAYER: "hidden_state_layer_relative_squared_error/v1"}
REDUCTION_IDS = {
    TOKEN: REDUCTION_ID,
    RAW: ("sum over pairs and KD rows of ||s - h||^2, divided by (pairs x the step's KD rows x the hidden width); "
          "s the student's logical-layer output, h the teacher's layer output, both before the final norm"),
    LAYER: ("per pair, the sum over the step's KD rows (every micro-batch of the optimizer step) of ||s - h||^2 "
            "divided by the sum over the same rows of ||h||^2; the mean over pairs; the denominators are computed "
            "from the step's teacher targets before any backward"),
}

__all__ = ["OBJECTIVE_ID", "ERRORS", "TOKEN", "RAW", "LAYER", "ROW_SETS", "REDUCTION_ID", "STATE_PROBE_MEASURES",
           "HiddenStateError", "validate_config", "validate_probe_config", "objective_identity", "flat_rows",
           "relative_squared_error_sum", "HiddenSupervision", "StateProbe", "capture_layer_outputs", "layer_energy",
           "step_normalizer", "layer_summary", "NonFiniteHiddenState", "STATE_FIELDS"]

#: the eval-only state diagnostic (`StateProbe`): what it measures, never a loss
STATE_PROBE_MEASURES = ("state_probe/v1: per (student layer, teacher layer) pair at fixed KD rows of the first "
                        "validation sequences (every row_stride-th row), no graph: the mean relative squared error "
                        "||s - h||^2 / ||h||^2, the mean L2 norms ||s|| and ||h||, and the mean cosine similarity of "
                        "s and h")


class HiddenStateError(ValueError):
    pass


class NonFiniteHiddenState(HiddenStateError):
    """A numeric refusal (module docstring, Numerics): a non-finite target, a zero or non-finite energy, an inverse
    energy that overflows, or a non-finite loss. ``layers`` names the student layers it was found at."""

    def __init__(self, message: str, layers=()):
        super().__init__(message)
        self.layers = [int(x) for x in layers]


#: what `HiddenSupervision(record_states=True)` sums per layer over its rows (no graph): the relative squared error,
#: the student's and the teacher's L2 norms, their cosine similarity and the norm ratio ||s|| / ||h||
STATE_FIELDS = ("rel_sq_err", "student_norm", "teacher_norm", "cosine", "norm_ratio")


def validate_config(spec) -> dict:
    """``loss.hidden_state``: ``{weight >= 0, pairs: [[student_layer, teacher_layer], ...], rows: "kd", error: one of
    ERRORS}``; student layers unique, every index a non-negative int. A weight of 0 computes and reports the term and
    adds nothing to the objective (the step's gradient is the one without the key)."""
    if not isinstance(spec, dict):
        raise HiddenStateError("loss.hidden_state must be an object")
    extra = sorted(set(spec) - {"weight", "pairs", "rows", "error"})
    if extra:
        raise HiddenStateError(f"loss.hidden_state has unknown keys {extra}")
    w = spec.get("weight")
    if not isinstance(w, (int, float)) or isinstance(w, bool) or not (w >= 0 and w < float("inf")):
        raise HiddenStateError("loss.hidden_state.weight must be a finite number >= 0")
    pairs = spec.get("pairs")
    if (not isinstance(pairs, list) or not pairs or not all(
            isinstance(p, list) and len(p) == 2 and all(isinstance(x, int) and not isinstance(x, bool) and x >= 0
                                                         for x in p) for p in pairs)):
        raise HiddenStateError("loss.hidden_state.pairs must be a non-empty list of [student_layer, teacher_layer]")
    students = [p[0] for p in pairs]
    if len(set(students)) != len(students):
        raise HiddenStateError("loss.hidden_state.pairs names a student layer twice")
    if spec.get("rows") not in ROW_SETS:
        raise HiddenStateError(f"loss.hidden_state.rows must be one of {ROW_SETS}")
    if spec.get("error") not in ERRORS:
        raise HiddenStateError(f"loss.hidden_state.error must be one of {ERRORS}")
    return spec


def validate_probe_config(spec) -> dict:
    """``state_probe``: ``{pairs: [[student_layer, teacher_layer], ...], blocks: int >= 1, row_stride: int >= 1}`` --
    a diagnostic computed at validation only (`StateProbe`); it adds nothing to any loss."""
    if not isinstance(spec, dict):
        raise HiddenStateError("state_probe must be an object")
    extra = sorted(set(spec) - {"pairs", "blocks", "row_stride"})
    if extra:
        raise HiddenStateError(f"state_probe has unknown keys {extra}")
    validate_config({"weight": 1.0, "pairs": spec.get("pairs"), "rows": "kd", "error": ERRORS[0]})
    for k in ("blocks", "row_stride"):
        v = spec.get(k)
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise HiddenStateError(f"state_probe.{k} must be an integer >= 1")
    return spec


def objective_identity(spec: Mapping) -> dict:
    e = spec["error"]
    return {"objective": OBJECTIVE_IDS[e], "error": e, "rows": spec["rows"], "weight": float(spec["weight"]),
            "pairs": [list(p) for p in spec["pairs"]], "reduction": REDUCTION_IDS[e],
            "student_states": "logical-layer outputs from the model's own loop (no hook, no recomputed registration)",
            "teacher_states": "layer outputs by forward hook, no graph, each layer run exactly once"}


def flat_rows(mask: torch.Tensor) -> torch.Tensor:
    """``[B, T-1]`` prediction-position mask -> flat indices ``b * T + t`` into the ``[B, T]`` sequence."""
    b, tm1 = mask.shape
    idx = torch.nonzero(mask, as_tuple=False)
    return idx[:, 0] * (tm1 + 1) + idx[:, 1]


def _acc(dtype: torch.dtype) -> torch.dtype:
    """The accumulation dtype: float32, or float64 for a float64 state (never below float32)."""
    return torch.float64 if dtype == torch.float64 else torch.float32


class _RelativeSquaredErrorSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, rows, target, inv_energy):
        acc = _acc(hidden.dtype)
        h = hidden.reshape(-1, hidden.shape[-1])
        diff = h.index_select(0, rows).to(acc) - target.to(acc)
        out = ((diff * diff).sum(-1) * inv_energy.to(acc)).sum()
        ctx.save_for_backward(hidden, rows, target, inv_energy)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        hidden, rows, target, inv_energy = ctx.saved_tensors
        acc = _acc(hidden.dtype)
        h = hidden.reshape(-1, hidden.shape[-1])
        diff = h.index_select(0, rows).to(acc) - target.to(acc)
        g_rows = diff * (inv_energy.to(acc) * (2.0 * grad_out))[:, None]
        grad = torch.zeros_like(h)
        grad.index_add_(0, rows, g_rows.to(h.dtype))
        return grad.reshape(hidden.shape), None, None, None


def relative_squared_error_sum(hidden: torch.Tensor, rows: torch.Tensor, target: torch.Tensor,
                               inv_energy: torch.Tensor) -> torch.Tensor:
    """``sum_r ||hidden[rows[r]] - target[r]||^2 * inv_energy[r]`` (float32; float64 for a float64 state),
    differentiable in ``hidden``."""
    if rows.numel() == 0:
        return hidden.sum() * 0.0
    if hidden.requires_grad and torch.is_grad_enabled():
        return _RelativeSquaredErrorSum.apply(hidden, rows, target, inv_energy)
    with torch.no_grad():
        acc = _acc(hidden.dtype)
        h = hidden.reshape(-1, hidden.shape[-1]).index_select(0, rows).to(acc)
        return (((h - target.to(acc)) ** 2).sum(-1) * inv_energy.to(acc)).sum()


class HiddenSupervision:
    """The targets of one forward, handed to the student's logical-layer loop (``targets``, ``add``).

    ``rows``: flat row indices; ``targets``: student layer -> ``[N, H]`` teacher states at those rows (no graph).
    After the forward, ``loss_sum`` is the summed error over every pair and row (a graph-carrying float32 scalar),
    ``count`` the number of (pair, row) terms, ``by_layer`` each layer's detached sum. What a row contributes is
    ``||s - h||^2 x weight``: the row's inverse energy (``relative_squared_error_v1``), 1 (``squared_error_v1``), or
    the inverse of the layer's energy over the WHOLE step, ``layer_energy[layer]`` (``layer_relative_squared_error_v1``;
    the caller computes it with `layer_energy` before the step's first backward). The trainer divides ``loss_sum``
    by `step_normalizer`. ``sq_by_layer`` and ``energy_by_layer`` (detached float64) hold each layer's plain
    ``sum ||s - h||^2`` and ``sum ||h||^2`` over this forward's rows, whatever the error (logs and validation).

    **Lifetime.** `finish` drops this object's own references to the targets, their inverse energies and the rows:
    from then on the only holder of what the backward needs is the autograd graph of ``loss_sum`` (each term's
    saved tensors), which the backward frees. A caller that keeps this object after its micro-batch's backward
    (to read ``loss_sum`` or ``by_layer``) therefore keeps two scalars, never a micro-batch's teacher states."""

    def __init__(self, rows: torch.Tensor, targets: Mapping[int, torch.Tensor], error: str = TOKEN,
                 layer_energy: Mapping[int, float] | None = None, record_states: bool = False):
        if error not in ERRORS:
            raise HiddenStateError(f"error {error!r} is not one of {ERRORS}")
        self.rows = rows
        self.targets = dict(targets)
        self.error = error
        self._count = int(rows.shape[0]) * len(self.targets)
        self.inv_energy = {}
        for p, t in self.targets.items():
            if t.shape[0] != rows.shape[0]:
                raise HiddenStateError(f"layer {p}: {t.shape[0]} target rows for {rows.shape[0]} rows")
            if error == TOKEN:
                #: one device sync per layer: the target finite, every row energy finite and > 0, every inverse finite
                e = (t.to(_acc(t.dtype)) ** 2).sum(-1)
                inv = 1.0 / e
                ok = torch.stack([torch.isfinite(t).all(), torch.isfinite(e).all(), (e > 0).all(),
                                  torch.isfinite(inv).all()]).tolist()
                if not ok[0]:
                    raise NonFiniteHiddenState(f"layer {p}: a non-finite teacher target", [p])
                if not ok[1]:
                    raise NonFiniteHiddenState(f"layer {p}: a target row energy overflows (non-finite)", [p])
                if not ok[2]:
                    raise NonFiniteHiddenState(f"layer {p}: a target row with zero energy has no relative error", [p])
                if not ok[3]:
                    raise NonFiniteHiddenState(f"layer {p}: a target row energy so small its inverse overflows", [p])
                self.inv_energy[p] = inv
                continue
            if not bool(torch.isfinite(t).all()):
                raise NonFiniteHiddenState(f"layer {p}: a non-finite teacher target", [p])
            if error == RAW:
                self.inv_energy[p] = torch.ones(t.shape[0], dtype=_acc(t.dtype), device=t.device)
            else:
                if layer_energy is None or p not in layer_energy:
                    raise HiddenStateError(f"layer {p}: {LAYER} needs the step's layer energy")
                E = float(layer_energy[p])
                if not (E > 0 and E < float("inf")):
                    raise NonFiniteHiddenState(f"layer {p}: the step's layer energy {E} has no relative error", [p])
                self.inv_energy[p] = torch.full((t.shape[0],), 1.0 / E, dtype=_acc(t.dtype), device=t.device)
        self.loss_sum: torch.Tensor | None = None
        self.by_layer: dict[int, torch.Tensor] = {}
        self.sq_by_layer: dict[int, float] = {}
        self.energy_by_layer: dict[int, float] = {}
        self.seen: list[int] = []
        #: ``record_states``: per layer, float64 sums over the rows of `STATE_FIELDS` (no graph; a read-only
        #: diagnostic's, never a training step's -- it costs one [rows, width] float64 copy per layer)
        self.record_states = bool(record_states)
        self.states_by_layer: dict[int, list[float]] = {}

    @property
    def count(self) -> int:
        return self._count

    def add(self, layer: int, hidden: torch.Tensor) -> None:
        if self.targets is None:
            raise HiddenStateError("a state handed over after finish()")
        if layer in self.by_layer:
            raise HiddenStateError(f"logical layer {layer} handed over twice in one forward")
        s = relative_squared_error_sum(hidden, self.rows, self.targets[layer], self.inv_energy[layer])
        self.loss_sum = s if self.loss_sum is None else self.loss_sum + s
        self.by_layer[layer] = s.detach()
        if self.error != TOKEN:
            with torch.no_grad():
                t = self.targets[layer].double()
                d = hidden.detach().reshape(-1, hidden.shape[-1]).index_select(0, self.rows).double() - t
                self.sq_by_layer[layer] = float((d * d).sum())
                self.energy_by_layer[layer] = float((t * t).sum())
        if self.record_states:
            with torch.no_grad():
                sv = hidden.detach().reshape(-1, hidden.shape[-1]).index_select(0, self.rows).double()
                h = self.targets[layer].double()
                ns, nh = sv.norm(dim=-1), h.norm(dim=-1)
                #: a zero norm leaves the cosine / ratio undefined: refused, never clamped (the targets were checked
                #: non-zero for the relative errors; a zero student state is refused here)
                if bool((ns <= 0).any()) or bool((nh <= 0).any()):
                    raise NonFiniteHiddenState(f"layer {layer}: a zero state norm has no cosine", [layer])
                self.states_by_layer[layer] = [float((((sv - h) ** 2).sum(-1) / (nh * nh)).sum()),
                                               float(ns.sum()), float(nh.sum()),
                                               float(((sv * h).sum(-1) / (ns * nh)).sum()), float((ns / nh).sum())]
        self.seen.append(layer)

    def finish(self) -> None:
        """Every target layer must have been handed over exactly once; then this object's references to the targets
        are dropped (class docstring: the graph keeps what the backward needs, and nothing else does)."""
        if self.targets is None:
            raise HiddenStateError("finish() called twice")
        missing = sorted(set(self.targets) - set(self.by_layer))
        if missing:
            raise HiddenStateError(f"the student's forward handed over no state for layers {missing}")
        if self.loss_sum is not None and not bool(torch.isfinite(self.loss_sum.detach())):
            bad = [k for k, v in sorted(self.by_layer.items()) if not bool(torch.isfinite(v))]
            raise NonFiniteHiddenState(f"a non-finite {self.error} hidden-state loss (layers {bad})", bad)
        self.targets, self.inv_energy, self.rows = None, None, None


class StateProbe:
    """The state diagnostic of one forward (`STATE_PROBE_MEASURES`), handed to the student's logical-layer loop like
    `HiddenSupervision` (``targets``, ``add``, ``finish``), but without a graph and outside every loss.

    ``rows``: flat row indices; ``targets``: student layer -> ``[N, H]`` teacher states at those rows. Per layer,
    ``sums[layer]`` holds the float64 sums over the rows of the relative squared error, ``||s||``, ``||h||`` and the
    cosine similarity; `summary` turns sums (over any number of forwards) into means."""

    FIELDS = ("rel_sq_err", "student_norm", "teacher_norm", "cosine")

    def __init__(self, rows: torch.Tensor, targets: Mapping[int, torch.Tensor]):
        self.rows = rows
        self.targets = dict(targets)
        self.sums: dict[int, list[float]] = {}
        self.n_rows = int(rows.shape[0])

    def add(self, layer: int, hidden: torch.Tensor) -> None:
        if self.targets is None:
            raise HiddenStateError("a state handed over after finish()")
        if layer in self.sums:
            raise HiddenStateError(f"logical layer {layer} handed over twice in one forward")
        with torch.no_grad():
            s = hidden.detach().reshape(-1, hidden.shape[-1]).index_select(0, self.rows).double()
            h = self.targets[layer].double()
            ns, nh = s.norm(dim=-1), h.norm(dim=-1)
            if bool((nh <= 0).any()):
                raise HiddenStateError(f"layer {layer}: a target row with zero energy has no relative error")
            rel = ((s - h) ** 2).sum(-1) / (nh * nh)
            cos = (s * h).sum(-1) / (ns * nh).clamp_min(torch.finfo(torch.float64).tiny)
            self.sums[layer] = [float(rel.sum()), float(ns.sum()), float(nh.sum()), float(cos.sum())]

    def finish(self) -> None:
        if self.targets is None:
            raise HiddenStateError("finish() called twice")
        missing = sorted(set(self.targets) - set(self.sums))
        if missing:
            raise HiddenStateError(f"the student's forward handed over no state for layers {missing}")
        self.targets, self.rows = None, None

    @classmethod
    def summary(cls, sums: Mapping[int, Sequence[float]], rows: int) -> dict[str, dict[str, float]]:
        """Per student layer, each field's mean over ``rows`` (for logs)."""
        if not rows:
            return {}
        return {str(k): {f: round(float(v[i]) / rows, 6) for i, f in enumerate(cls.FIELDS)}
                for k, v in sorted(sums.items())}


@contextlib.contextmanager
def capture_layer_outputs(model, layers: Iterable[int], rows: torch.Tensor):
    """Forward hooks on ``model.get_decoder().layers[l]`` for each ``l``: yields a dict filled, during one forward
    without a graph, with ``l -> [N, H]`` outputs at ``rows`` (the layer's own dtype). A layer run twice in that
    forward is refused (its output would be ambiguous)."""
    decoder = model.get_decoder()
    mods = decoder.layers
    got: dict[int, torch.Tensor] = {}
    handles = []

    def hook_for(l):
        def hook(_m, _args, out):
            if l in got:
                raise HiddenStateError(f"teacher layer {l} ran twice in one forward")
            h = out[0] if isinstance(out, tuple) else out
            got[l] = h.detach().reshape(-1, h.shape[-1]).index_select(0, rows)
        return hook

    for l in sorted(set(int(x) for x in layers)):
        if not 0 <= l < len(mods):
            raise HiddenStateError(f"teacher layer {l} is not one of its {len(mods)} layers")
        handles.append(mods[l].register_forward_hook(hook_for(l)))
    try:
        yield got
    finally:
        for h in handles:
            h.remove()


def pairs_of(spec: Mapping) -> list[tuple[int, int]]:
    return [(int(s), int(t)) for s, t in spec["pairs"]]


def summarize_by_layer(sums: Mapping[int, float], rows: int) -> dict[str, float]:
    """Per student layer, the mean relative squared error over ``rows`` (for logs)."""
    return {str(k): round(float(v) / rows, 6) for k, v in sorted(sums.items())} if rows else {}


def teacher_layers(pairs: Sequence[tuple[int, int]]) -> list[int]:
    return sorted({t for _, t in pairs})


def layer_energy(targets: Iterable[Mapping[int, torch.Tensor]]) -> dict[int, float]:
    """Per student layer, ``sum ||h||^2`` (float64) over the rows of every forward of a step: the denominators of
    ``layer_relative_squared_error_v1``. A non-finite target or a zero sum is refused."""
    out: dict[int, float] = {}
    for tg in targets:
        for p, t in tg.items():
            if not bool(torch.isfinite(t).all()):
                raise NonFiniteHiddenState(f"layer {p}: a non-finite teacher target", [p])
            out[p] = out.get(p, 0.0) + float((t.double() ** 2).sum())
    bad = sorted(p for p, e in out.items() if not (e > 0 and e < float("inf")))
    if bad:
        raise NonFiniteHiddenState(f"layers {bad}: zero or non-finite target energy over the step has no relative "
                                   "error", bad)
    return out


def step_normalizer(error: str, n_pairs: int, kd_rows: int, width: int) -> int:
    """What the trainer divides the step's summed ``loss_sum`` by (module docstring): pairs x rows (``TOKEN``),
    pairs x rows x width (``RAW``), pairs (``LAYER``: the row sums are already divided by the layer energies)."""
    if error == TOKEN:
        return int(n_pairs) * int(kd_rows)
    if error == RAW:
        return int(n_pairs) * int(kd_rows) * int(width)
    if error == LAYER:
        return int(n_pairs)
    raise HiddenStateError(f"error {error!r} is not one of {ERRORS}")


def layer_summary(error: str, by_layer: Mapping[int, float], kd_rows: int, width: int,
                  sq: Mapping[int, float] | None = None, energy: Mapping[int, float] | None = None) -> dict[str, float]:
    """Per student layer, the layer's own term for logs: the mean relative error over the rows (``TOKEN``), the mean
    squared error per element (``RAW``), the summed squared error over the summed target energy (``LAYER``; from the
    detached sums ``sq`` / ``energy`` when given, else ``by_layer`` already holds the ratio)."""
    if error == TOKEN:
        return summarize_by_layer(by_layer, kd_rows)
    if error == RAW:
        return summarize_by_layer(by_layer, kd_rows * width)
    if error == LAYER:
        if sq is not None and energy is not None:
            return {str(k): round(float(sq[k]) / float(energy[k]), 6) for k in sorted(sq) if energy.get(k)}
        return {str(k): round(float(v), 6) for k, v in sorted(by_layer.items())}
    raise HiddenStateError(f"error {error!r} is not one of {ERRORS}")
