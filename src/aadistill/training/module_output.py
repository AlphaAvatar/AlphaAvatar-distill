"""Module-output distillation: each decoder block's residual writes -- the attention sublayer's output and the FFN
sublayer's output, each the tensor the block adds unchanged into its residual stream -- the student's against the
teacher's at the same block, row by row, as a relative squared error.

**What is compared.** For every supervised block ``l`` and every configured point ``p`` (``"attention"``,
``"ffn"``): the output of the module the family's architecture adapter names as that point's residual write
(`ArchitectureAdapter.residual_writes`; Qwen3: ``self_attn.o_proj`` and ``mlp.down_proj``) -- after the projection,
before the residual add. Not attention probabilities, not a head, not an FFN intermediate activation, not a residual
state after an add, not a final-norm output. The layer map says which teacher block each student module output is
compared with; nothing is projected and no head or neuron is re-matched, and both models must have the same residual
width:

* ``layers: "same_index"`` -- block ``l`` of the student with block ``l`` of the teacher: both models have the same
  number of blocks and the student executes each of its blocks once, in order.
* ``layers: "logical_position"`` (2026-12-27) -- the student's LOGICAL layer ``p`` (the ``p``-th block call of its
  forward: block ``config.layer_to_block[p]`` of a recurrent-depth family, block ``p`` itself of a model without a
  schedule) with block ``p`` of the teacher: the student executes as many logical layers as the teacher has blocks. A
  block executed at several logical layers is supervised at EACH of them, every call its own term against its own
  teacher block -- never once per shared block, and never all of its calls against the teacher layer its weights were
  copied from. Its parameters are registered once (the family's), so autograd sums every call's gradient into them.
  With an identity schedule it is ``same_index``'s computation exactly.

Both models run the same input ids, each its own whole network; the
teacher's outputs are targets only (no graph, never an input to the student), the student's keep their whole graph
(nothing upstream is detached). The error of a module's output therefore carries every upstream difference: it is
not that module's own causal damage.

**Rows.** The KD prediction positions (``rows: "kd"``): flat indices ``b * T + t`` into the ``[B, T]`` sequence,
``t`` the position whose final state predicts token ``t + 1`` -- the KD term's rows, with no extra shift.

**The error** (``error: "relative_squared_error_v1"``, ``combine: "point_mean_of_layer_means"``), with ``M`` the
optimizer step's KD rows over every micro-batch, ``P`` the configured points and ``L_p`` the supervised layers
carrying point ``p`` (blocks under ``same_index``, logical layers under ``logical_position``)::

    L_aux = sum_p (1 / P) * (1 / (L_p |M|)) * sum_l sum_{u in M} ||s_{l,p,u} - t_{l,p,u}||^2 / ||t_{l,p,u}||^2

each (block, point, row) divided by its own target's energy at that row before anything is summed (never a ratio of
sums over rows), magnitudes kept (neither side is normalized to unit length). With every block carrying both points
it is the mean over the ``2L`` module outputs. A micro-batch's ``loss_sum`` already carries the weights
``1 / (P L_p)``; the trainer divides the step's summed ``loss_sum`` by the step's KD row count (`step_normalizer`),
so micro-batches with different row counts reduce exactly as one batch would.

**Numerics.** Targets are the teacher's module outputs in its own dtype (bfloat16 under the trainer's autocast), the
student's in its own; every error and every energy is accumulated in float32 (float64 for a float64 state), rows in
blocks of `ROW_CHUNK` (the per-row values do not depend on the block; the float32 sum over rows does, by rounding).
Refused (`hidden_state.NonFiniteHiddenState`, with the offending blocks): a non-finite target, a row energy that is
zero or non-finite, an inverse energy that is not finite, a non-finite loss. Nothing is clamped, no epsilon is added,
no row is skipped or re-weighted beyond the formula (the token error of `hidden_state`, applied to module outputs).

**Memory.** The targets at the rows are moved to host memory as the teacher's forward makes them (pinned when the
state is on a CUDA device); only their inverse energies (one float per row and module) stay on the device. The
student's term at each module is one autograd function (`_ModuleRowError`) on the module's output: it gathers the
rows block by block, brings the targets over block by block, keeps the gathered student rows in host memory too, and
saves NOTHING through autograd's saved-tensor mechanism. Its backward brings both back block by block and returns
the output's gradient at the rows (zero elsewhere) in the output's dtype -- the per-row arithmetic of
`hidden_state.relative_squared_error_sum`. So the device holds no target and no student row between a module's
forward and its backward, and the transient per module is ``O(ROW_CHUNK x width)``.

**Activation checkpointing.** The student's hooks (`ModuleSupervision.attach`) exist for the student's forward call
only. Because the term saves no tensor through the saved-tensor hooks non-reentrant checkpointing packs, the
recompute in the backward reruns each block without the hooks and has nothing of the term to repack: it can neither
add a loss, register a point nor change any Python state a second time. One hook per distinct module and point: its
``k``-th call in a forward is the ``k``-th logical layer that executes the module (the schedule, in order), so a
module run more often than its schedule says -- or a term handed over twice -- is refused, and `finish` refuses a
term never handed over.

**Lifetime.** Two host buffers (targets, student rows) are leased by one micro-batch at a time (`HostBuffers`): the
teacher half leases them, the student's backward reads them, `ModuleSupervision.release` returns them. Every copy is
on the device's current stream, so a later micro-batch's writes into a released buffer are ordered after the
earlier backward's reads.

**Diagnosing the excluded terms** (``diagnose_excluded: true``, 2026-12-29). The excluded terms stay out of the
objective -- no student term, nothing in ``loss_sum``, no gradient, no refusal -- and their errors are measured beside
it. The teacher's forward that already runs captures their targets too (after the built terms' in the target buffer,
so a built term's slot, its inverse energies and every number of it are the ones without diagnostics); a diagnosed
term's target is not checked (it refuses nothing: a zero or non-finite energy gives a non-finite diagnostic value).
The student's hook of an excluded call computes the built terms' reduction (`_value`: the same per-row arithmetic,
row blocks and float32 sum over the rows as `_ModuleRowError`'s forward) on the detached output under ``no_grad``,
moves the scalar to the host at once (one device sync per diagnosed term) and drops the term's inverse energies;
nothing of it stays on the device past the hook, and no student row is kept for it. Hooks exist for the forward call
only, so a checkpoint recompute collects nothing a second time. A non-finite diagnostic value is kept as it is.
`summarize` reports the optimized term (``aux``, ``by_point``) over the built terms only, every term per logical
layer, and the diagnostics (``diagnostic``: the excluded means and the full term before exclusion).

Nothing here names a model, a depth, a width or an experiment: the points, the layer map and the weight are the
caller's configuration, the modules the family adapter's (P3).
"""
from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence

import torch

from .hidden_state import HiddenStateError, NonFiniteHiddenState, _acc

OBJECTIVE_ID = "module_output_relative_squared_error/v1"
POINTS = ("attention", "ffn")
LAYER_MAPS = ("same_index", "logical_position")
ROW_SETS = ("kd",)
ERRORS = ("relative_squared_error_v1",)
COMBINES = ("point_mean_of_layer_means",)
#: rows per block in every gather, copy and reduction (an implementation constant: it bounds the transient and fixes
#: the float32 summation order; recorded in `objective_identity`)
ROW_CHUNK = 1024
REDUCTION_ID = ("per (block, point, KD row) ||s - t||^2 / ||t||^2 (float32; target stop-gradient); summed over the "
                "rows, weighted 1 / (P x L_p) per point (P points, L_p blocks carrying point p), summed over blocks "
                "and points, and the optimizer step's sum divided by the step's KD row count; rows in blocks of "
                f"{ROW_CHUNK}")
POINT_IDS = {"attention": "the attention sublayer's output, after its output projection, before the first residual "
                          "add",
             "ffn": "the FFN sublayer's output, after its down projection, before the second residual add"}
LAYER_MAP_IDS = {"same_index": "student block l against teacher block l; each student block executed once",
                 "logical_position": "student logical layer p (the p-th block call of its forward, "
                                     "config.layer_to_block[p] under a schedule) against teacher block p; a block "
                                     "executed at several logical layers is supervised at each call, its gradient the "
                                     "sum over its calls"}
#: what `summarize`'s ``diagnostic`` block says about its own numbers
DIAGNOSTIC_RULE = ("aux = mos_robust: the optimized term over the built terms, each point weighted 1 / (P |S_p|); "
                   "mos_robust_weighted = weight x mos_robust is what enters the loss and the backward. excluded (per "
                   "point the mean over its excluded terms), full (per point the mean over all its terms) and "
                   "mos_full (every term, each point weighted 1 / (P L_p) over all its layers: the term before "
                   "excluded_terms) are diagnostics only: measured without a graph, never in the loss, the backward "
                   "or a refusal")

__all__ = ["OBJECTIVE_ID", "POINTS", "LAYER_MAPS", "LAYER_MAP_IDS", "ROW_SETS", "ERRORS", "COMBINES", "ROW_CHUNK",
           "REDUCTION_ID", "DIAGNOSTIC_RULE", "schedule_of",
           "validate_config", "excluded_terms", "diagnoses_excluded", "objective_identity", "implementation_identity",
           "Layout", "resolve",
           "HostBuffers",
           "TeacherTargets",
           "capture_teacher", "ModuleSupervision", "step_normalizer", "summarize"]


def validate_config(spec) -> dict:
    """``loss.module_output``: ``{weight: finite number >= 0, points: non-empty list of POINTS without repeats,
    layers: one of LAYER_MAPS, rows: "kd", error: "relative_squared_error_v1", combine: "point_mean_of_layer_means"}``.
    A weight of 0 computes and reports the term and adds nothing to the objective. An unset weight (None) is refused:
    a coefficient that is not frozen trains nothing.

    Optional ``excluded_terms: {point: [logical layer, ...]}`` (2026-12-29): those (layer, point) supervision terms
    are not built -- no target captured, nothing added, no gradient from them -- and each point is re-averaged over
    the layers it still supervises, its weight ``1 / (P |S_p|)``. Nothing else changes: the module's parameters stay
    trainable, every other term's gradient still flows through the excluded position, and a block executed at several
    logical layers keeps the terms of its other calls. The caller decides the set (a calibration's frozen record);
    nothing here chooses one. Without the key, or with every list empty, the term is the one before, bit for bit.

    Optional ``diagnose_excluded: bool`` (default false; `diagnoses_excluded`): true measures the excluded terms'
    errors beside the objective without building them (module docstring, Diagnosing the excluded terms); the
    objective, its gradient and its identity are the ones without the key."""
    if not isinstance(spec, dict):
        raise HiddenStateError("loss.module_output must be an object")
    extra = sorted(set(spec) - {"weight", "points", "layers", "rows", "error", "combine", "excluded_terms",
                                "diagnose_excluded"})
    if extra:
        raise HiddenStateError(f"loss.module_output has unknown keys {extra}")
    w = spec.get("weight")
    if not isinstance(w, (int, float)) or isinstance(w, bool) or not (w >= 0 and w < float("inf")):
        raise HiddenStateError("loss.module_output.weight must be a finite number >= 0 (an unfrozen coefficient "
                               "trains nothing)")
    pts = spec.get("points")
    if (not isinstance(pts, list) or not pts or len(set(pts)) != len(pts)
            or not all(isinstance(p, str) and p in POINTS for p in pts)):
        raise HiddenStateError(f"loss.module_output.points must be a non-empty list of distinct points from {POINTS}")
    for key, legal in (("layers", LAYER_MAPS), ("rows", ROW_SETS), ("error", ERRORS), ("combine", COMBINES)):
        if spec.get(key) not in legal:
            raise HiddenStateError(f"loss.module_output.{key} must be one of {legal}")
    excluded_terms(spec)
    diagnoses_excluded(spec)
    return spec


def excluded_terms(spec: Mapping) -> dict[str, frozenset]:
    """The configured ``excluded_terms`` as ``{point: frozenset(logical layers)}`` (empty sets for points without
    an entry); refused: a point that is not configured, a layer that is not a non-negative int, a repeated layer."""
    raw = spec.get("excluded_terms")
    if raw is None:
        return {p: frozenset() for p in spec["points"]}
    if not isinstance(raw, dict):
        raise HiddenStateError("loss.module_output.excluded_terms must be an object {point: [logical layer, ...]}")
    bad = sorted(set(raw) - set(spec["points"]))
    if bad:
        raise HiddenStateError(f"loss.module_output.excluded_terms names points {bad} that are not configured")
    out = {}
    for p in spec["points"]:
        ls = raw.get(p, [])
        if (not isinstance(ls, list) or len(set(ls)) != len(ls)
                or not all(isinstance(l, int) and not isinstance(l, bool) and l >= 0 for l in ls)):
            raise HiddenStateError(f"loss.module_output.excluded_terms.{p} must be a list of distinct logical layers "
                                   "(ints >= 0)")
        out[p] = frozenset(ls)
    return out


def diagnoses_excluded(spec: Mapping) -> bool:
    """The configured ``diagnose_excluded`` (absent: false); refused: a value that is not a bool, and true with no
    excluded term (nothing to diagnose)."""
    raw = spec.get("diagnose_excluded", False)
    if not isinstance(raw, bool):
        raise HiddenStateError("loss.module_output.diagnose_excluded must be true or false")
    if raw and not any(excluded_terms(spec).values()):
        raise HiddenStateError("loss.module_output.diagnose_excluded is true but excluded_terms excludes no term: "
                               "nothing to diagnose")
    return raw


class Layout:
    """What the configuration resolves to on two models: the supervised layers, the points, each (layer, point)'s
    student and teacher module, and each point's weight ``1 / (P L_p)``. ``layers`` index the student's logical layers
    -- its blocks under ``same_index`` -- and the teacher block each is compared with; ``schedule[l]`` is the student
    block logical layer ``l`` executes (``student[l]`` holds that block's modules, so a block executed at several
    layers appears at each)."""

    def __init__(self, spec: Mapping, student_modules: Sequence[Mapping], teacher_modules: Sequence[Mapping],
                 width: int, families: tuple[str, str], schedule: Sequence[int] | None = None):
        self.spec = dict(spec)
        self.points = tuple(spec["points"])
        self.layers = tuple(range(len(student_modules)))
        self.schedule = tuple(int(b) for b in schedule) if schedule is not None else self.layers
        if len(self.schedule) != len(self.layers):
            raise HiddenStateError(f"a schedule of {len(self.schedule)} entries for {len(self.layers)} layers")
        self.student = [dict(m) for m in student_modules]
        self.teacher = [dict(m) for m in teacher_modules]
        self.width = int(width)
        self.families = families
        self.excluded = excluded_terms(self.spec)
        for p, ls in self.excluded.items():
            out_of_range = sorted(l for l in ls if l >= len(self.layers))
            if out_of_range:
                raise HiddenStateError(f"excluded {p} terms at logical layers {out_of_range}: the student has "
                                       f"{len(self.layers)} logical layers")
        n = {p: sum(1 for l in self.layers if p in self.student[l] and l not in self.excluded[p])
             for p in self.points}
        empty = sorted(p for p in self.points if n[p] == 0)
        if empty:
            raise HiddenStateError(f"excluded_terms leaves no supervised layer for point(s) {empty}")
        self.weights = {p: 1.0 / (len(self.points) * n[p]) for p in self.points}
        self.terms = [(l, p) for l in self.layers for p in self.points if l not in self.excluded[p]]
        #: ``diagnose_excluded``: the excluded terms whose error is measured beside the objective (empty when off)
        self.diagnose = diagnoses_excluded(self.spec)
        self.diagnosed = ([(l, p) for l in self.layers for p in self.points if l in self.excluded[p]]
                          if self.diagnose else [])

    def supervised(self, layer: int, point: str) -> bool:
        """Whether the (logical layer, point) term is built (not in ``excluded_terms``)."""
        return layer not in self.excluded[point]

    def diagnoses(self, layer: int, point: str) -> bool:
        """Whether the (logical layer, point) term is excluded and its error measured (``diagnose_excluded``)."""
        return self.diagnose and layer in self.excluded[point]

    def built(self, points=None) -> tuple[str, ...]:
        """The configured points a pass builds: all (None), none (``()``), or a subset (refused if not configured)."""
        if points is None:
            return self.points
        bad = sorted(set(points) - set(self.points))
        if bad:
            raise HiddenStateError(f"points {bad} are not configured in loss.module_output ({list(self.points)})")
        return tuple(p for p in self.points if p in points)


def _adapter(reg, model):
    """The adapter that describes ``model``'s blocks: its family's, or -- a custom family whose blocks are a shipped
    family's decoder layers (`families.block_family`: the recurrent-depth family) -- that family's."""
    from ..initialization.adapters.families import block_family
    try:
        return reg.for_config(model.config)
    except KeyError:
        base = block_family(getattr(model.config, "model_type", None))
        if base is None:
            raise
        return reg.get(base)


def schedule_of(model, n_blocks: int) -> tuple[int, ...]:
    """The block each logical layer of ``model``'s forward executes, in order: ``config.layer_to_block`` when the
    config declares a schedule (the recurrent-depth family), else each of its ``n_blocks`` blocks once."""
    sched = getattr(model.config, "layer_to_block", None)
    if sched is None:
        return tuple(range(int(n_blocks)))
    s = tuple(int(b) for b in sched)
    if sorted(set(s)) != list(range(int(n_blocks))):
        raise HiddenStateError(f"the schedule executes blocks {sorted(set(s))}; the model holds {n_blocks}")
    return s


def resolve(spec: Mapping, student, teacher, registry=None) -> Layout:
    """The configuration on the student and the teacher, through each one's family adapter (resolved from its
    config's ``model_type`` in ``registry``, by default a new registry of the shipped families; a custom family
    through the family of its blocks, `_adapter`). Refused: a family without `residual_writes`; a teacher that does
    not execute each block once; under ``same_index`` a student that does not either, or another block count; under
    ``logical_position`` a student whose logical layers are not as many as the teacher's blocks; a residual width
    that differs between the models; a configured point a block lacks."""
    from ..initialization.adapters import build_registry
    from ..initialization.specs.arch import UnsupportedCapability

    reg = registry if registry is not None else build_registry()
    mods, fams, scheds = [], [], []
    for role, model in (("student", student), ("teacher", teacher)):
        try:
            ad = _adapter(reg, model)
            blocks = ad.blocks(model)
            writes = [ad.residual_writes(b) for b in blocks]
        except (KeyError, ValueError, UnsupportedCapability) as exc:
            raise HiddenStateError(f"the {role} ({type(model).__name__}) names no residual writes through its "
                                   f"family adapter: {exc}") from exc
        mods.append(writes)
        fams.append(ad.family)
        scheds.append(schedule_of(model, len(writes)))
    s, t = mods
    s_sched, t_sched = scheds
    if t_sched != tuple(range(len(t))):
        raise HiddenStateError(f"the teacher executes its blocks on the schedule {list(t_sched)}: its block outputs "
                               "are no layer-by-layer target")
    if spec["layers"] == "same_index":
        if s_sched != tuple(range(len(s))):
            raise HiddenStateError("layers 'same_index' needs a student that executes each block once, in order; a "
                                   f"student executing {list(s_sched)} is supervised by logical position "
                                   "('logical_position')")
        if len(s) != len(t):
            raise HiddenStateError(f"layers 'same_index' needs as many teacher blocks as student blocks: "
                                   f"{len(s)} vs {len(t)}")
    elif len(s_sched) != len(t):
        raise HiddenStateError(f"layers 'logical_position' needs as many student logical layers as teacher blocks: "
                               f"{len(s_sched)} vs {len(t)}")
    ws, wt = int(student.config.hidden_size), int(teacher.config.hidden_size)
    if ws != wt:
        raise HiddenStateError(f"the residual widths differ ({ws} vs {wt}); no projection is learned")
    logical = [s[b] for b in s_sched]
    for l, (a, b) in enumerate(zip(logical, t)):
        for p in spec["points"]:
            if p not in a or p not in b:
                raise HiddenStateError(f"block {l} has no {p!r} residual write in "
                                       f"{'the student' if p not in a else 'the teacher'}")
    return Layout(spec, [{p: a[p] for p in spec["points"]} for a in logical],
                  [{p: b[p] for p in spec["points"]} for b in t], ws, (fams[0], fams[1]), schedule=s_sched)


def objective_identity(spec: Mapping, layout: Layout | None = None) -> dict:
    out = {"objective": OBJECTIVE_ID, "points": {p: POINT_IDS[p] for p in spec["points"]},
           "layers": spec["layers"], "rows": spec["rows"], "error": spec["error"], "combine": spec["combine"],
           "weight": float(spec["weight"]), "reduction": REDUCTION_ID, "row_chunk": ROW_CHUNK,
           "teacher_outputs": "forward hooks on the family adapter's residual-write modules in the teacher's "
                              "no-graph forward; gathered at the KD rows, held in host memory",
           "student_outputs": "forward hooks on the same modules for the student's forward call only; one autograd "
                              "function per module that saves no tensor through the saved-tensor hooks (nothing for "
                              "activation checkpointing to pack or recompute)"}
    if spec["layers"] != "same_index":
        out["layer_map"] = LAYER_MAP_IDS[spec["layers"]]
        out["student_calls"] = ("one hook per distinct module and point; its k-th call in a forward is the k-th "
                                "logical layer of the schedule that executes the module")
    ex = excluded_terms(spec)
    if any(ex.values()):
        out["excluded_terms"] = {p: sorted(ls) for p, ls in ex.items() if ls}
        out["excluded_rule"] = ("the excluded (logical layer, point) terms are not built; each point re-averaged over "
                                "the layers it still supervises (1 / (P |S_p|)); no parameter frozen, no gradient "
                                "path cut")
    if layout is not None:
        out.update(blocks=len(layout.layers), terms=len(layout.terms), width=layout.width,
                   point_weights=dict(layout.weights), families=list(layout.families))
        if spec["layers"] != "same_index":
            out.update(blocks=len(set(layout.schedule)), logical_layers=len(layout.layers),
                       schedule=list(layout.schedule))
    return out


def implementation_identity(spec: Mapping, layout: Layout) -> dict:
    """What a checkpoint of a run with this term is bound to besides its config (whose hash already holds the points,
    the layer map, the rows, the error, the combine rule and the weight): the objective and reduction ids, the row
    chunk, the resolved terms and families, and the sha256 of this module's source; under a layer map other than
    ``same_index`` also the map and the student's schedule (the same weights on another schedule are another model,
    and another set of terms); with ``diagnose_excluded`` the diagnosed terms (`objective_identity`, what a
    coefficient binds, does not change with it: the objective optimized is the same)."""
    import hashlib
    from pathlib import Path
    ident = objective_identity(spec, layout)
    out = {"objective": ident["objective"], "reduction": ident["reduction"], "row_chunk": ROW_CHUNK,
           "terms": len(layout.terms), "families": list(layout.families),
           "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if spec["layers"] != "same_index":
        out.update(layers=spec["layers"], schedule=list(layout.schedule))
    if "excluded_terms" in ident:
        out["excluded_terms"] = ident["excluded_terms"]
    if layout.diagnosed:
        out["diagnosed_terms"] = {p: sorted(l for l, q in layout.diagnosed if q == p)
                                  for p in layout.points if any(q == p for _, q in layout.diagnosed)}
    return out


def step_normalizer(kd_rows: int) -> int:
    """What the trainer divides the step's summed ``loss_sum`` by: the step's KD rows (the point weights are in the
    sums already)."""
    return int(kd_rows)


class HostBuffers:
    """Two reusable buffers, one for the teacher targets and one for the student rows, each a flat tensor viewed as
    ``[terms, rows, width]``; in host memory, pinned when the device is CUDA. One micro-batch leases them at a time
    (`lease` / `release`). ``max_rows`` (the most KD rows a micro-batch can hold, the caller's: micro-batch x
    (sequence length - 1)) sizes each buffer once at its first use, so a larger micro-batch never re-allocates a
    pinned buffer of several GB mid-run; more rows than that still grow it."""

    def __init__(self, device, max_rows: int | None = None):
        self.device = torch.device(device)
        self.pin = self.device.type == "cuda"
        self.max_rows = int(max_rows) if max_rows else 0
        self._flat: dict[str, torch.Tensor] = {}
        self.leased = False

    def _get(self, role: str, numel: int, dtype: torch.dtype, capacity: int) -> torch.Tensor:
        cur = self._flat.get(role)
        if cur is None or cur.dtype != dtype or cur.numel() < numel:
            self._flat.pop(role, None)
            cur = torch.empty(max(numel, capacity), dtype=dtype, pin_memory=self.pin)
            self._flat[role] = cur
        return cur[:numel]

    def lease(self) -> None:
        if self.leased:
            raise HiddenStateError("the module-output host buffers are leased by a micro-batch that was not released")
        self.leased = True

    def view(self, role: str, terms: int, rows: int, width: int, dtype: torch.dtype) -> torch.Tensor:
        if not self.leased:
            raise HiddenStateError("the module-output host buffers are used without a lease")
        return self._get(role, terms * rows * width, dtype, terms * max(rows, self.max_rows) * width).view(
            terms, rows, width)

    def release(self) -> None:
        self.leased = False

    def bytes(self) -> int:
        return int(sum(t.numel() * t.element_size() for t in self._flat.values()))


def _copy(dst: torch.Tensor, src: torch.Tensor) -> None:
    dst.copy_(src, non_blocking=dst.is_pinned() or src.is_pinned())


def _to_device(src: torch.Tensor, device) -> torch.Tensor:
    return src.to(device, non_blocking=src.is_pinned())


class TeacherTargets:
    """The teacher half of one micro-batch: the rows (device), per term the target rows (host views) and their
    inverse energies (device), and the per-term refusal flags read in one device sync by `check`. ``terms`` are the
    built terms, ``diagnosed`` the excluded terms whose error is measured (`Layout.diagnoses`), captured after them in
    the buffer; a diagnosed term's target is not checked (it refuses nothing)."""

    def __init__(self, layout: Layout, rows: torch.Tensor, points: tuple[str, ...], buffers: HostBuffers,
                 record: bool = False):
        self.layout, self.rows, self.points, self.buffers = layout, rows, points, buffers
        self.terms = [(l, p) for l in layout.layers for p in points if layout.supervised(l, p)]
        self.diagnosed = [(l, p) for l in layout.layers for p in points if layout.diagnoses(l, p)]
        #: built terms first: a built term's slot is the one it has without diagnostics
        self.index = {k: i for i, k in enumerate(self.terms + self.diagnosed)}
        self.n = int(rows.shape[0])
        self.targets: dict = {}
        self.inv: dict = {}
        self._flags: dict = {}
        self.record = bool(record)
        #: ``record``: per term the float32 row energies on the host (a diagnostic's, never a training step's)
        self.energies: dict = {}
        self.checked = False
        self._host = None

    def _host_view(self, dtype):
        if self._host is None:
            self._host = self.buffers.view("teacher", len(self.terms) + len(self.diagnosed), self.n,
                                           self.layout.width, dtype)
        return self._host

    def put(self, key, out: torch.Tensor) -> None:
        if key in self.targets:
            raise HiddenStateError(f"teacher block {key[0]} {key[1]} output ran twice in one forward")
        flat = out.detach().reshape(-1, out.shape[-1])
        if flat.shape[-1] != self.layout.width:
            raise HiddenStateError(f"teacher block {key[0]} {key[1]} output width {flat.shape[-1]}, not "
                                   f"{self.layout.width}")
        dst = self._host_view(flat.dtype)[self.index[key]]
        acc = _acc(flat.dtype)
        built = self.layout.supervised(*key)           #: else a diagnosed term: its target refuses nothing
        e = torch.empty(self.n, dtype=acc, device=flat.device)
        ok_t = torch.ones((), dtype=torch.bool, device=flat.device)
        for a in range(0, self.n, ROW_CHUNK):
            t = flat.index_select(0, self.rows[a:a + ROW_CHUNK])
            _copy(dst[a:a + ROW_CHUNK], t)
            if built:
                ok_t = ok_t & torch.isfinite(t).all()
            e[a:a + ROW_CHUNK] = (t.to(acc) ** 2).sum(-1)
        inv = 1.0 / e
        if built:
            self._flags[key] = torch.stack([ok_t, torch.isfinite(e).all(), (e > 0).all(),
                                            torch.isfinite(inv).all()])
        self.targets[key] = dst
        self.inv[key] = inv
        if self.record:
            self.energies[key] = e.float().cpu()

    def check(self) -> None:
        """Every term captured exactly once (the diagnosed ones too); then one device sync for every built term's
        flags (a non-finite target, a non-finite row energy, a zero row energy, an overflowing inverse), refused with
        the offending blocks."""
        missing = [k for k in self.terms + self.diagnosed if k not in self.targets]
        if missing:
            raise HiddenStateError(f"the teacher's forward produced no output for {missing[:4]}")
        flags = torch.stack([self._flags[k] for k in self.terms]).cpu().tolist()
        self._flags = {}
        why = ("a non-finite teacher target", "a target row energy overflows (non-finite)",
               "a target row with zero energy has no relative error",
               "a target row energy so small its inverse overflows")
        for j, msg in enumerate(why):
            bad = [k for k, f in zip(self.terms, flags) if not f[j]]
            if bad:
                raise NonFiniteHiddenState(f"module output {bad[:4]}: {msg}", sorted({k[0] for k in bad}))
        self.checked = True


@contextlib.contextmanager
def capture_teacher(layout: Layout, rows: torch.Tensor, buffers: HostBuffers, points=None, record: bool = False):
    """Forward hooks on the teacher's residual-write modules for one forward without a graph, run by the caller
    inside the block: yields the `TeacherTargets` they fill, removes the hooks, then checks them (`check`). Leases
    the host buffers; an exception in the forward or a refusal releases them."""
    built = layout.built(points)
    buffers.lease()
    tt = TeacherTargets(layout, rows, built, buffers, record=record)
    handles, ok = [], False
    try:
        for l in layout.layers:
            for p in built:
                if not (layout.supervised(l, p) or layout.diagnoses(l, p)):
                    continue                    #: an excluded term captures no target, unless it is diagnosed
                def hook(_m, _args, out, key=(l, p)):
                    if not isinstance(out, torch.Tensor):
                        raise HiddenStateError(f"teacher block {key[0]} {key[1]}: the residual write's output is "
                                               f"a {type(out).__name__}, not a tensor")
                    with torch.no_grad():
                        tt.put(key, out)
                handles.append(layout.teacher[l][p].register_forward_hook(hook))
        yield tt
        ok = True
    finally:
        for h in handles:
            h.remove()
        if not ok:
            buffers.release()
    try:
        tt.check()
    except BaseException:
        buffers.release()
        raise


class _ModuleRowError(torch.autograd.Function):
    """``sum_r ||out[rows[r]] - target[r]||^2 * inv[r]`` differentiable in ``out``; saves nothing through the
    saved-tensor hooks (module docstring, Activation checkpointing): what its backward reads -- the rows, the inverse
    energies, the host targets and the host copy of the student rows -- are attributes of ``ctx``."""

    @staticmethod
    def forward(ctx, out, rows, inv, target, student_host, per_row):
        acc = _acc(out.dtype)
        flat = out.reshape(-1, out.shape[-1])
        n = int(rows.shape[0])
        total = torch.zeros((), dtype=acc, device=out.device)
        for a in range(0, n, ROW_CHUNK):
            r = rows[a:a + ROW_CHUNK]
            s = flat.index_select(0, r)
            _copy(student_host[a:a + ROW_CHUNK], s)
            d = s.to(acc) - _to_device(target[a:a + ROW_CHUNK], out.device).to(acc)
            v = (d * d).sum(-1) * inv[a:a + ROW_CHUNK].to(acc)
            if per_row is not None:
                per_row[a:a + ROW_CHUNK] = v.float().cpu()
            total = total + v.sum()
        ctx.rows, ctx.inv, ctx.target, ctx.student_host = rows, inv, target, student_host
        ctx.shape, ctx.dtype = out.shape, out.dtype
        return total

    @staticmethod
    def backward(ctx, grad_out):
        if ctx.target is None:
            raise HiddenStateError("a module-output term's backward ran twice")
        acc = _acc(ctx.dtype)
        dev = grad_out.device
        n_flat = 1
        for x in ctx.shape[:-1]:
            n_flat *= int(x)
        grad = torch.zeros((n_flat, ctx.shape[-1]), dtype=ctx.dtype, device=dev)
        scale = 2.0 * grad_out.to(acc)
        n = int(ctx.rows.shape[0])
        for a in range(0, n, ROW_CHUNK):
            s = _to_device(ctx.student_host[a:a + ROW_CHUNK], dev).to(acc)
            d = s - _to_device(ctx.target[a:a + ROW_CHUNK], dev).to(acc)
            g = d * (ctx.inv[a:a + ROW_CHUNK].to(acc) * scale)[:, None]
            grad.index_add_(0, ctx.rows[a:a + ROW_CHUNK], g.to(ctx.dtype))
        ctx.target = ctx.student_host = ctx.inv = ctx.rows = None
        return grad.reshape(ctx.shape), None, None, None, None, None


def _value(out: torch.Tensor, rows, inv, target, per_row) -> torch.Tensor:
    """`_ModuleRowError`'s value without a graph (validation, a measurement)."""
    acc = _acc(out.dtype)
    flat = out.detach().reshape(-1, out.shape[-1])
    total = torch.zeros((), dtype=acc, device=out.device)
    for a in range(0, int(rows.shape[0]), ROW_CHUNK):
        d = (flat.index_select(0, rows[a:a + ROW_CHUNK]).to(acc)
             - _to_device(target[a:a + ROW_CHUNK], out.device).to(acc))
        v = (d * d).sum(-1) * inv[a:a + ROW_CHUNK].to(acc)
        if per_row is not None:
            per_row[a:a + ROW_CHUNK] = v.float().cpu()
        total = total + v.sum()
    return total


class ModuleSupervision:
    """The student half of one micro-batch on its teacher half ``targets`` (checked).

    `attach` hooks the student's residual-write modules for one forward call; each hook adds its term. After the
    forward, `finish` requires every term exactly once and a finite sum: ``loss_sum`` is the weighted sum (a
    graph-carrying float32 scalar when the forward built a graph), ``by_term[(block, point)]`` each term's detached
    unweighted sum over the rows. `release` returns the host buffers (after the micro-batch's backward, or at once
    without one); from then on only the autograd graph refers to anything of the micro-batch, and it frees it.
    ``record_rows``: per term the float32 per-row errors on the host (a diagnostic's). ``diagnosed[(layer, point)]``:
    each diagnosed term's unweighted sum over the rows (a host float, `diagnose`), never in ``loss_sum`` or
    ``by_term``; `finish` requires each of them exactly once too, and refuses none of their values."""

    def __init__(self, targets: TeacherTargets, record_rows: bool = False):
        if not targets.checked:
            raise HiddenStateError("the teacher targets were not checked")
        self.t = targets
        self.layout = targets.layout
        self.loss_sum: torch.Tensor | None = None
        self.by_term: dict = {}
        self.diagnosed: dict = {}
        self.record_rows = bool(record_rows)
        self.per_row: dict = {}
        self._student_host = None
        self.finished = self.released = False

    @property
    def rows(self) -> int:
        return self.t.n

    @property
    def points(self) -> tuple[str, ...]:
        return self.t.points

    def add(self, key, out: torch.Tensor) -> None:
        if self.finished:
            raise HiddenStateError(f"student block {key[0]} {key[1]} output handed over after finish()")
        if key in self.by_term:
            raise HiddenStateError(f"student block {key[0]} {key[1]} output handed over twice in one forward")
        if out.shape[-1] != self.layout.width:
            raise HiddenStateError(f"student block {key[0]} {key[1]} output width {out.shape[-1]}, not "
                                   f"{self.layout.width}")
        i = self.t.index[key]
        pr = torch.empty(self.t.n, dtype=torch.float32) if self.record_rows else None
        if torch.is_grad_enabled() and out.requires_grad:
            if self._student_host is None:
                self._student_host = self.t.buffers.view("student", len(self.t.terms), self.t.n, self.layout.width,
                                                         out.dtype)
            term = _ModuleRowError.apply(out, self.t.rows, self.t.inv[key], self.t.targets[key],
                                         self._student_host[i], pr)
        else:
            term = _value(out, self.t.rows, self.t.inv[key], self.t.targets[key], pr)
        w = self.layout.weights[key[1]]
        self.loss_sum = term * w if self.loss_sum is None else self.loss_sum + term * w
        self.by_term[key] = term.detach()
        if pr is not None:
            self.per_row[key] = pr

    def diagnose(self, key, out: torch.Tensor) -> None:
        """A diagnosed term's error: the built terms' reduction (`_value`) on the detached output without a graph,
        moved to the host at once (one device sync); its inverse energies dropped. Never added to ``loss_sum``; a
        non-finite value is kept as it is (it refuses nothing)."""
        if self.finished:
            raise HiddenStateError(f"student block {key[0]} {key[1]} output handed over after finish()")
        if key in self.diagnosed:
            raise HiddenStateError(f"student block {key[0]} {key[1]} output handed over twice in one forward")
        if out.shape[-1] != self.layout.width:
            raise HiddenStateError(f"student block {key[0]} {key[1]} output width {out.shape[-1]}, not "
                                   f"{self.layout.width}")
        pr = torch.empty(self.t.n, dtype=torch.float32) if self.record_rows else None
        with torch.no_grad():
            v = _value(out, self.t.rows, self.t.inv.pop(key), self.t.targets[key], pr)
        self.diagnosed[key] = float(v)
        if pr is not None:
            self.per_row[key] = pr

    @contextlib.contextmanager
    def attach(self, student_modules=None):
        """Hooks on the student's residual-write modules (the layout's) for the forward run inside the block: one per
        distinct module and point, whose ``k``-th call is the ``k``-th logical layer that executes the module (module
        docstring, Activation checkpointing)."""
        mods = student_modules if student_modules is not None else self.layout.student
        handles = []
        try:
            for p in self.points:
                calls: dict[int, tuple] = {}
                for l in self.layout.layers:
                    m = mods[l][p]
                    calls.setdefault(id(m), (m, []))[1].append(l)
                for m, layers in calls.values():
                    handles.append(m.register_forward_hook(self._hook(p, tuple(layers))))
            yield self
        finally:
            for h in handles:
                h.remove()

    def _hook(self, point: str, layers: tuple[int, ...]):
        """The forward hook of one module and point executed at ``layers`` (in order)."""
        seen = [0]

        def hook(_m, _args, out):
            k = seen[0]
            if k >= len(layers):
                raise HiddenStateError(f"the student's {point} output of layer(s) {list(layers)} was handed over "
                                       f"{k + 1} times in one forward; its schedule executes it {len(layers)} time(s) "
                                       "(twice for one call is refused)")
            seen[0] = k + 1
            built = self.layout.supervised(layers[k], point)
            if not (built or self.layout.diagnoses(layers[k], point)):
                return                          #: the call is counted; its excluded term is not built
            if not isinstance(out, torch.Tensor):
                raise HiddenStateError(f"student layer {layers[k]} {point}: the residual write's output is a "
                                       f"{type(out).__name__}, not a tensor")
            if built:
                self.add((layers[k], point), out)
            else:
                self.diagnose((layers[k], point), out)
        return hook

    def finish(self) -> None:
        if self.finished:
            raise HiddenStateError("finish() called twice")
        missing = ([k for k in self.t.terms if k not in self.by_term]
                   + [k for k in self.t.diagnosed if k not in self.diagnosed])
        if missing:
            raise HiddenStateError(f"the student's forward handed over no output for {missing[:4]}")
        self.finished = True
        vals = torch.stack([self.by_term[k] for k in self.t.terms]).cpu().tolist()
        self.by_term = {k: float(v) for k, v in zip(self.t.terms, vals)}
        bad = [k for k, v in self.by_term.items() if not (v == v and abs(v) != float("inf"))]
        if bad:
            raise NonFiniteHiddenState(f"a non-finite module-output loss at {bad[:4]}", sorted({k[0] for k in bad}))

    def release(self) -> None:
        """Return the host buffers (idempotent). The graph, if any, keeps its own references until its backward."""
        if not self.released:
            self.released = True
            self.t.buffers.release()


def summarize(by_term: Mapping, rows: int, layout: Layout) -> dict:
    """For logs: per point the mean over its blocks and the rows, per point and block the mean over the rows, and
    ``L_aux`` (the configured weights over the points summed: `module docstring`).

    ``by_term`` may hold the diagnosed terms beside the built ones (``diagnose_excluded``): ``aux`` and ``by_point``
    are the optimized term's, over the BUILT terms only; ``by_point_layer`` holds every term; ``diagnostic`` (only
    when the layout diagnoses) per point the retained, excluded and full means, ``mos_full`` (every term, each point
    weighted ``1 / (P L_p)`` over all its layers), ``mos_robust`` (= ``aux``), ``mos_robust_weighted`` (the
    configured weight x ``aux``), the term counts and `DIAGNOSTIC_RULE`. Refused: an excluded term the layout does
    not diagnose, and with diagnostics a point whose terms do not cover its layers (no full term)."""
    if not rows:
        return {}
    built = {k: v for k, v in by_term.items() if layout.supervised(*k)}
    diagnosed = {k: v for k, v in by_term.items() if not layout.supervised(*k)}
    stray = sorted(k for k in diagnosed if not layout.diagnoses(*k))
    if stray:
        raise HiddenStateError(f"module-output terms {stray[:4]} are excluded and not diagnosed: no value of theirs "
                               "is a term of this layout")
    by_point: dict = {}
    for (l, p), v in sorted(by_term.items()):
        by_point.setdefault(p, {})[str(l)] = round(float(v) / rows, 6)
    pts = list(dict.fromkeys(p for _, p in sorted(built)))     #: the built terms' points, in today's order
    means = {p: round(sum(float(v) for (l, q), v in built.items() if q == p)
                      / (rows * sum(1 for (l, q) in built if q == p)), 6) for p in pts}
    aux = sum(layout.weights[p] * sum(float(v) for (l, q), v in built.items() if q == p) for p in pts) / rows
    out = {"aux": round(aux, 6), "by_point": means, "by_point_layer": by_point}
    if layout.diagnosed:
        out["diagnostic"] = _diagnostic(built, diagnosed, rows, layout, pts, means, aux)
    return out


def _diagnostic(built: Mapping, diagnosed: Mapping, rows: int, layout: Layout, pts, means, aux: float) -> dict:
    """`summarize`'s ``diagnostic`` block, every number from the layout and the values (none written here)."""
    every = {**built, **diagnosed}
    carries = {p: [l for l in layout.layers if p in layout.student[l]] for p in layout.points}
    for p in pts:
        lack = sorted(set(carries[p]) - {l for l, q in every if q == p})
        if lack:
            raise HiddenStateError(f"the {p} terms of logical layers {lack[:4]} are missing: no full term")

    def mean(vals):
        return round(sum(vals) / (rows * len(vals)), 6) if vals else None

    def of(src, p):
        return [float(src[(l, p)]) for l in carries[p] if (l, p) in src]

    full = sum(sum(of(every, p)) / (len(layout.points) * len(carries[p])) for p in pts) / rows
    w = float(layout.spec["weight"])
    return {"rule": DIAGNOSTIC_RULE,
            "terms": {"built": len(built), "diagnosed": len(diagnosed)},
            "diagnosed_terms": {p: [l for l in carries[p] if (l, p) in diagnosed] for p in pts
                                if any(q == p for _, q in diagnosed)},
            "by_point": {p: {"retained": means[p], "excluded": mean(of(diagnosed, p)), "full": mean(of(every, p))}
                         for p in pts},
            "mos_full": round(full, 6), "mos_robust": round(aux, 6), "weight": w,
            "mos_robust_weighted": round(w * aux, 6)}
