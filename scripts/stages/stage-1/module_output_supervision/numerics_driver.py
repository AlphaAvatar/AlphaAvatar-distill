#!/usr/bin/env python3
"""MOS's minimal GPU check of the joint / split gradient consistency (kind ``mos_numerics``; rule revision r1's open
item ``joint_split_consistency``), registered in ``configs/stages/stage-1/module_output_supervision/numerics.json``.

    numerics_driver.py --run-id <run> --out <out> --work <work> --status <status> --device cuda \\
        [--session-deadline-utc <iso>]                      (setup's custom-kind command; `launch.py` issues it)

One batch (1212, the largest sealed difference), the diagnostic's own four passes (`PLAN`: base, attention, ffn,
aux, through the trainer's `objective_gradient`, no optimizer step), read three ways:

* **M1, same-path repeat** -- the registered computation at full length twice: each pass's repeat difference
  ``||g(1) - g(2)|| / ||g(1)||`` (run-to-run variation) and each repeat's linearity and Gram entries;
* **M2, float32 reference** -- the training sequences cut to their first 4,096 positions (the trainer's own stream
  gives the same step's sequences), the passes with the student in float32 (no autocast, TF32 off) and teacher in
  the registered precision, then the registered computation on the same cut: each precision's linearity, and each
  pass's ``||g_registered - g_fp32|| / ||g_fp32||``;
* **local reference** -- in every module pass of every measurement, at every module output: the rows the term
  received, its value, the gradient its custom backward injected (observed by a hook on its autograd node during
  the real backward: the host buffers, the asynchronous copies, ``index_add_``, the dtype cast, the trainer's
  scale, gradient checkpointing) against native autograd of the formula in float64 on the same device, on the
  student rows gathered from the module output itself, the teacher rows from an independent forward hook and the
  rows from the KD mask, the scale ``lambda w_p / N`` computed independently. Bounds derived from the arithmetic.

The joint pass of every measurement records the attention operators it actually ran (the profiler's operator
events: the kernel the dispatcher chose after autocast's casts; never forced), every pass the precision flags in
effect. Nothing here is a threshold for
training and no reading closes the open item by itself (numerics.json :: m2.scope). It reuses the diagnostic
driver (`driver`: fetch, load, identity, Status) and never changes it, so the term's implementation identity is
the sealed measurement's. The parameters are checked unchanged at the end.

Resources (numerics.json :: resources, `numerics_resources`; revised after mos_numerics_20261226_145104, refused at
its gate by a 62 GB container): before any fetch the gate reads the container's cgroup -- limit, usage, headroom
(page cache counted as used), memory.stat and events; an unreadable or unlimited cgroup refuses, the host's
MemAvailable is recorded and never decides -- against the plan's peak, and the container disk's free bytes against the
fetched inputs and the staged gradients. The gradients are staged on the container disk one parameter at a time
(`measure` with a `numerics_resources.GradStore`, the registered path; ``--grad-store memory`` is the in-memory
reference the tests hold it equal to): no whole gradient set is resident on the host or read back at once. The local
reference's captures are released as they are consumed, a released trainer's pinned host blocks returned. A memory
trace records the cgroup's usage and categories at every stage.

The report follows the diagnostic's two-place convention (`write_report`): ``module_output_supervision_numerics/
report.json`` AND the session level ``report.json``, which the runner's teardown gate reads
(`reasoning_inheritance.launch.report_secured`). Every terminal path writes this attempt's own state there --
``COMPLETE``, ``STOPPED_DEADLINE``, ``REFUSED_HOST_MEMORY``, ``REFUSED_DISK``, ``FAILED_UNCHANGED_CHECK`` or
``FAILED`` (any other exception, with its error: a staged gradient missing, short, different or not written) -- and only ``COMPLETE`` is followed by ``MARKER:ALL_DONE``; every other state ends in
``MARKER:RUN_FAILED``. ``COMPLETE`` means the measurement finished, never that the local reference passed: the
report lists that per measurement (``local_reference_passed``).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import math
import os
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.module_output_supervision import common as C  # noqa: E402
from stages.module_output_supervision import driver as DR  # noqa: E402
from stages.module_output_supervision import numerics_resources as NR  # noqa: E402

OUT_DIR = "module_output_supervision_numerics"
REPORT_SCHEMA = "aadistill.stage1.module_output_supervision.numerics.report/v1"
#: the diagnostic's four passes (`driver.gradient_passes`): the same weights and points, in the same order
PLAN = (("base", (0.25, 1.0, 0.0, 0.0), None), ("attention", (0.0, 0.0, 0.0, 1.0), ("attention",)),
        ("ffn", (0.0, 0.0, 0.0, 1.0), ("ffn",)), ("aux", (0.0, 0.0, 0.0, 1.0), None))
PASSES = tuple(k for k, _w, _p in PLAN)
U32 = 2.0 ** -24
GIB = 2 ** 30
#: time ahead of the deadline kept for the reports and the teardown (the diagnostic driver's)
RESERVE_S = DR.RESERVE_S


class Stop(DR.Stop):
    pass


def check_design() -> dict:
    return C.read_json(C.NUMERICS)


def check_design_sha256() -> str:
    return C.sha256_file(C.NUMERICS)


def identity(inputs: dict) -> dict:
    """The check's identity: its registered design, and the measured term's (`driver.run_identity`: the design, the
    implementation files and inputs the sealed diagnostic was made under)."""
    return {"check_design_sha256": check_design_sha256(), "term": DR.run_identity(inputs)}


def out_dir(out: Path) -> Path:
    return Path(out) / OUT_DIR


def write_report(out: Path, rep: dict) -> None:
    """The report at both places (`driver.write_report`'s convention for this check's directory): the check's own
    ``report.json`` and the session level ``report.json`` the runner's teardown gate reads."""
    DR.write_json(out_dir(out) / "report.json", rep)
    DR.write_json(Path(out) / "report.json", rep)


# ---- what the pod gives ----------------------------------------------------------------------------------------------

def host_memory() -> dict:
    """The container's memory as its cgroup states it (`numerics_resources.container_memory`); the host's
    MemAvailable is recorded beside it and never decides."""
    return NR.container_memory()


def host_memory_problems(m: dict, d: dict) -> list[str]:
    return NR.memory_problems(m, int(d["resources"]["plan"]["host_need_bytes"]))


def environment(device) -> dict:
    import torch
    out = {"torch": torch.__version__, "cuda": torch.version.cuda, "device": str(device)}
    if str(device).startswith("cuda") and torch.cuda.is_available():
        out["gpu"] = torch.cuda.get_device_name(torch.device(device))
        out["capability"] = list(torch.cuda.get_device_capability(torch.device(device)))
    return out


def precision_flags() -> dict:
    import torch
    return {"matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "deterministic_warn_only": bool(torch.is_deterministic_algorithms_warn_only_enabled())}


@contextlib.contextmanager
def exact_float32():
    """TF32 off for matmul and cuDNN, float32 matmul precision 'highest'; restored on exit."""
    import torch
    keep = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
            torch.get_float32_matmul_precision())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = keep[0], keep[1]
        torch.set_float32_matmul_precision(keep[2])


class SdpaRecorder:
    """The attention operators a pass actually ran, read from the profiler's operator events (after autocast's casts
    and the dispatcher's choice, forward, recompute and backward alike): counts per operator whose name names a
    scaled-dot-product kernel. Never forces a backend; on a pass it is not asked to observe, it records nothing."""

    MARKS = ("scaled_dot_product", "flash_attention", "efficient_attention", "cudnn_attention")

    def __init__(self, active: bool = True):
        self.active, self.counts, self.prof = active, {}, None

    def __enter__(self):
        if self.active:
            from torch.profiler import ProfilerActivity, profile
            self.prof = profile(activities=[ProfilerActivity.CPU], record_shapes=False, with_stack=False)
            self.prof.__enter__()
        return self

    def __exit__(self, *exc):
        if self.prof is not None:
            self.prof.__exit__(*exc)
            for e in self.prof.events():
                if any(m in e.name for m in self.MARKS):
                    self.counts[e.name] = self.counts.get(e.name, 0) + 1
            self.prof = None
        return False


# ---- the local reference ---------------------------------------------------------------------------------------------

def _ordered_bf16(x):
    """bfloat16 bit patterns as integers ordered like the values (+0 and -0 both 0)."""
    import torch
    i = x.contiguous().view(torch.int16).to(torch.int32)
    return torch.where(i >= 0, i, -i - 32768)


class LocalReference:
    """One module pass's term, observed at every module output (module docstring): installed for the pass only and
    removed on exit; it changes no value the pass computes."""

    def __init__(self, tr, parts, device, lam: float):
        self.tr, self.parts, self.device, self.lam = tr, parts, device, float(lam)
        self.layout = tr.module_layout
        self.micro = -1
        self.active = False
        self.built: tuple = ()
        self.cur_key = None
        self.teacher: dict = {}
        self.prod_rows: dict = {}
        self.records: list[dict] = []
        self.problems: list[str] = []

    def rows_of(self, m: int):
        """Micro-batch ``m``'s KD rows from its own mask: flat indices ``b * T + t``."""
        import torch
        from aadistill.training.train import prediction_mask
        ids, mask, content = self.parts[m]
        kd = prediction_mask(mask, self.tr.cfg["loss"]["kd_scope"], content, input_ids=ids,
                             think_ids=self.tr.think_ids).bool()
        idx = torch.nonzero(kd, as_tuple=False)
        return idx[:, 0] * (kd.shape[1] + 1) + idx[:, 1]

    def __enter__(self):
        import torch
        from aadistill.training import module_output as MO
        self.MO = MO
        self._real = (MO.capture_teacher, MO.ModuleSupervision.add, MO._ModuleRowError)
        inst, (real_ct, real_add, real_fn) = self, self._real
        width = self.layout.width

        @contextlib.contextmanager
        def capture_teacher(layout, rows, buffers, points=None, record=False):
            inst.micro += 1
            if inst.micro >= len(inst.parts):
                inst.problems.append(f"a teacher half beyond the step's {len(inst.parts)} micro-batches")
            inst.built = layout.built(points)
            inst.cur_rows = inst.rows_of(inst.micro)
            inst.prod_rows[inst.micro] = rows.detach().to("cpu", copy=True)
            inst.active = True
            try:
                with real_ct(layout, rows, buffers, points=points, record=record) as tt:
                    yield tt
            finally:
                inst.active = False

        def add(msup, key, out):
            inst.cur_key = key
            try:
                return real_add(msup, key, out)
            finally:
                inst.cur_key = None

        class Observed:
            @staticmethod
            def apply(out, rows, inv, target, student_host, per_row):
                term = real_fn.apply(out, rows, inv, target, student_host, per_row)
                rec = {"key": inst.cur_key, "m": inst.micro, "rows": rows.detach().to("cpu", copy=True),
                       "s": out.detach().reshape(-1, width).index_select(0, rows).to("cpu", copy=True),
                       "dtype": out.dtype, "value": float(term.detach()), "grad": None, "scale": None,
                       "off_rows_nonzero": None}

                def hook(grad_inputs, grad_outputs):
                    flat = grad_inputs[0].detach().reshape(-1, width)
                    rec["grad"] = flat.index_select(0, rows).to("cpu", copy=True)
                    off = flat.clone()
                    off.index_fill_(0, rows, 0)
                    rec["off_rows_nonzero"] = int((off != 0).sum())
                    rec["scale"] = float(grad_outputs[0])
                    return None
                term.grad_fn.register_hook(hook)
                inst.records.append(rec)
                return term

        def teacher_hook(_m, _args, out, key):
            if inst.active and key[1] in inst.built:
                with torch.no_grad():
                    inst.teacher[(inst.micro, key)] = out.detach().reshape(-1, width).index_select(
                        0, inst.cur_rows).to("cpu", copy=True)
        self.handles = [self.layout.teacher[l][p].register_forward_hook(
            lambda m_, a_, o_, key=(l, p): teacher_hook(m_, a_, o_, key)) for l, p in self.layout.terms]
        MO.capture_teacher, MO.ModuleSupervision.add, MO._ModuleRowError = capture_teacher, add, Observed
        return self

    def __exit__(self, *exc):
        MO = self.MO
        MO.capture_teacher, MO.ModuleSupervision.add, MO._ModuleRowError = self._real
        for h in self.handles:
            h.remove()
        return False

    def result(self, n_rows: int) -> dict:
        """Every observed term against its float64 reference (numerics.json :: local_reference.compares)."""
        import torch
        from aadistill.training.module_output import ROW_CHUNK
        width = self.layout.width
        dev = self.device
        terms, hashes = [], {}
        #: what was observed, read before the captures are released one by one as they are consumed
        seen = {(r["m"], r["key"]) for r in self.records}
        n_records = len(self.records)
        while self.records:
            rec = self.records.pop(0)
            m, key = rec["m"], rec["key"]
            row = {"micro": m, "term": f"{key[0]}:{key[1]}" if key else None}
            t = self.teacher.pop((m, key), None)
            if key is None or t is None or rec["grad"] is None:
                row["problem"] = "not observed whole (no key, no teacher rows or no backward)"
                terms.append(row)
                continue
            mine = self.rows_of(m).to("cpu")
            row["rows_equal"] = bool(torch.equal(rec["rows"], mine) and torch.equal(self.prod_rows[m], mine))
            w = self.layout.weights[key[1]]
            scale = self.lam * w / int(n_rows)
            row["scale_relative_difference"] = abs(rec["scale"] - scale) / scale
            row["scale_ok"] = row["scale_relative_difference"] <= 4 * U32
            s = rec["s"].to(dev)
            t64 = t.to(dev).double()
            x = s.double().requires_grad_()
            with torch.enable_grad():
                total = (((x - t64) ** 2).sum(-1) / (t64 * t64).sum(-1)).sum()
                (total * scale).backward()
            ref = x.grad
            n = int(rec["rows"].shape[0])
            vb = (2 * width + ROW_CHUNK + -(-n // ROW_CHUNK) + 3) * U32
            total = float(total.detach())
            row["value_relative_difference"] = abs(rec["value"] - total) / total
            row["value_ok"] = row["value_relative_difference"] <= vb
            g = rec["grad"].to(dev)
            if rec["dtype"] == torch.bfloat16:
                ulp = (_ordered_bf16(g) - _ordered_bf16(ref.to(torch.bfloat16))).abs()
                row["max_ulp"] = int(ulp.max()) if ulp.numel() else 0
                row["elements_differing"] = int((ulp > 0).sum())
                row["gradient_ok"] = row["max_ulp"] <= 1
            else:
                bound = (width + 8) * U32
                err = (g.double() - ref).abs()
                rel = float((err / ref.abs().clamp_min(torch.finfo(torch.float64).tiny)).max()) if err.numel() else 0.0
                row["max_relative"] = rel
                row["gradient_ok"] = bool((err <= bound * ref.abs()).all())
            row["off_rows_nonzero"] = rec["off_rows_nonzero"]
            row["ok"] = bool(row["rows_equal"] and row["scale_ok"] and row["value_ok"] and row["gradient_ok"]
                             and rec["off_rows_nonzero"] == 0)
            hashes[f"{m}|{row['term']}"] = hashlib.sha256(
                (t.view(torch.int16) if t.dtype == torch.bfloat16 else t).numpy().tobytes()).hexdigest()
            terms.append(row)
            del rec, t, s, t64, x, ref, g
        self.teacher.clear()
        self.prod_rows.clear()
        expected = {(m, k) for m in range(self.micro + 1) for k in self.layout.terms if k[1] in self.built}
        problems = list(self.problems)
        if seen != expected:
            problems.append(f"observed {len(seen)} terms, the pass built {len(expected)}")
        bad = [r for r in terms if not r.get("ok")]
        assert len(terms) == n_records
        return {"terms_observed": len(terms), "terms_expected": len(expected), "micro_batches": self.micro + 1,
                "all_ok": not bad and not problems and bool(terms), "not_ok": len(bad), "problems": problems,
                "max_ulp": max((r.get("max_ulp", 0) for r in terms), default=None),
                "elements_differing": sum(r.get("elements_differing", 0) for r in terms),
                "max_scale_relative_difference": max((r.get("scale_relative_difference", 0.0) for r in terms),
                                                     default=None),
                "max_value_relative_difference": max((r.get("value_relative_difference", 0.0) for r in terms),
                                                     default=None),
                "teacher_rows_sha256": hashes, "terms": terms}


# ---- one measurement -------------------------------------------------------------------------------------------------

def _host_grads(named) -> dict:
    return {n: (None if p.grad is None else p.grad.detach().to("cpu", copy=True)) for n, p in named}


def _dev(x, device):
    return None if x is None else x.to(device).double()


def _sq(x) -> float:
    return 0.0 if x is None else float((x * x).sum())


def _dot(x, y) -> float:
    return 0.0 if x is None or y is None else float((x * y).sum())


def _sub(x, y):
    if x is None and y is None:
        return None
    return (x if x is not None else 0 * y) - (y if y is not None else 0 * x)


def gram(named, host: dict, compare: dict | None = None) -> dict:
    """Per tensor, in float64 on the tensor's device, summed whole, by parameter group and by block: the
    diagnostic's Gram entries (`driver.ENTRIES`) and, against ``compare`` (another measurement's host gradients),
    each pass's ``diff_<pass> = ||g - g_ref||^2`` and ``ref_<pass> = ||g_ref||^2``."""
    keys = list(DR.ENTRIES) + ([f"{a}_{k}" for k in PASSES for a in ("diff", "ref")] if compare else [])
    whole, by_cat, by_block = dict.fromkeys(keys, 0.0), {}, {}
    for n, p in named:
        b, a, f, x = (_dev(host[k][n], p.device) for k in PASSES)
        s = None if a is None and f is None else (a if a is not None else 0 * f) + (f if f is not None else 0 * a)
        e = {"bb": _sq(b), "aa": _sq(a), "ff": _sq(f), "xx": _sq(x), "af": _dot(a, f), "ba": _dot(b, a),
             "bf": _dot(b, f), "bx": _dot(b, x), "x_minus_s": _sq(_sub(x, s))}
        if compare:
            for k in PASSES:
                g, r = _dev(host[k][n], p.device), _dev(compare[k][n], p.device)
                e[f"diff_{k}"], e[f"ref_{k}"] = _sq(_sub(g, r)), _sq(r)
        for tgt in (whole, by_cat.setdefault(DR._cat(n), dict.fromkeys(keys, 0.0)),
                    by_block.setdefault(DR._block(n), dict.fromkeys(keys, 0.0))):
            for k in keys:
                tgt[k] += e[k]
    return {"whole": whole, "by_category": by_cat, "by_block": by_block}


def readings(g: dict, compare: bool) -> dict:
    """Ratios from a Gram (None where a denominator is zero)."""
    def r(num, den):
        return math.sqrt(max(num, 0.0) / den) if den > 0 else None
    out = {"linearity_rel_error": r(g["x_minus_s"], g["xx"]), "rho_aux": r(g["xx"], g["bb"])}
    if compare:
        out["relative_difference"] = {k: r(g[f"diff_{k}"], g[f"ref_{k}"]) for k in PASSES}
    return out


def _keys(compared: bool) -> list[str]:
    return list(DR.ENTRIES) + ([f"{a}_{k}" for k in PASSES for a in ("diff", "ref")] if compared else [])


def _add(acc: dict, n: str, e: dict) -> None:
    """``e``'s entries of parameter ``n`` into the whole, its category and its block, as `gram` adds them."""
    whole, by_cat, by_block, keys = acc["whole"], acc["by_category"], acc["by_block"], acc["keys"]
    for tgt in (whole, by_cat.setdefault(DR._cat(n), dict.fromkeys(keys, 0.0)),
                by_block.setdefault(DR._block(n), dict.fromkeys(keys, 0.0))):
        for k in e:
            tgt[k] += e[k]


def _live(p):
    """A parameter's gradient where it is (the device), in float64: the values `_dev` gives for its host copy."""
    return None if p.grad is None else p.grad.detach().double()


def measure(tr, step: int, device, *, compare: dict | None = None, store=None, tag: str | None = None,
            compare_tag: str | None = None, keep: bool = False) -> tuple[dict, dict | None]:
    """The four passes once (`PLAN`), each observed (SDPA backends, precision flags, the local reference of each
    module pass); then the Gram of the four and each pass's difference against another measurement.

    Without ``store``: every pass's gradients copied to host memory and `gram` read over them, against ``compare``
    (another measurement's host gradients); returns the record and the host gradients (the in-memory reference
    the staged path is tested against). With ``store`` (`numerics_resources.GradStore`, the registered path):
    nothing of a whole gradient set is held on the host. After each pass, against ``compare_tag`` (a staged
    measurement), each parameter's ``diff_<pass>`` and ``ref_<pass>`` from its live gradient and its staged
    reference, the reference's pass then dropped; the pass staged as ``tag`` (the last one only when ``keep``:
    a later measurement compares against it). The Gram then reads the staged base, attention and ffn per parameter
    and the aux gradient on the device; without ``keep`` the staged passes are dropped. The same float64 expressions
    on the same values, added per entry in the same parameter order: the records are the in-memory path's."""
    from aadistill.training.train import objective_gradient
    named = DR.named_trainable(tr)
    _idx, _kd, parts = DR._batch(tr, step)
    host, passes = {}, {}
    staged = store is not None
    acc = None
    if staged:
        keys = _keys(compare_tag is not None)
        acc = {"keys": keys, "whole": dict.fromkeys(keys, 0.0), "by_category": {}, "by_block": {}}
        io0 = dict(store.stats)
    last = PLAN[-1][0]
    for key, w, pts in PLAN:
        sdpa = SdpaRecorder(active=key == "aux")
        local = None if key == "base" else LocalReference(tr, parts, device, lam=w[3])
        DR._sync(device)
        DR._reset_peak(device)
        t0 = time.time()
        with sdpa, (local if local is not None else contextlib.nullcontext()):
            acc_g = objective_gradient(tr, step, w, build_unweighted=False, module_points=pts)
            DR._sync(device)
        dt = time.time() - t0
        passes[key] = {"seconds": dt, "memory": DR._mem(device), "precision": precision_flags(),
                       "sdpa": sdpa.counts if key == "aux" else None, "profiled": key == "aux",
                       "ce_sum": acc_g["ce"], "kd_sum": acc_g["kd"], "module_sum": acc_g["module"],
                       "module_total": acc_g["module_total"], "kd_total": acc_g["kd_total"],
                       "module_points": acc_g["module_points"], "block_indices": acc_g["block_indices"],
                       "module_by_term": {f"{l}:{p}": v for (l, p), v in sorted((acc_g.get("module_by_term")
                                                                                 or {}).items())},
                       "local_reference": None if local is None else local.result(acc_g["module_total"])}
        local = None                                              #: its captures are released with it
        if not staged:
            host[key] = _host_grads(named)
            tr.opt.zero_grad(set_to_none=True)
            continue
        if compare_tag is not None:
            for n, p in named:
                g, r = _live(p), _dev(store.read(compare_tag, key, n), p.device)
                _add(acc, n, {f"diff_{key}": _sq(_sub(g, r)), f"ref_{key}": _sq(r)})
            store.delete(compare_tag, key)
        if key != last or keep:
            store.write(tag, key, named)
        if key != last:
            tr.opt.zero_grad(set_to_none=True)
    t0 = time.time()
    if not staged:
        g = gram(named, host, compare)
    else:
        for n, p in named:
            b, a, f = (_dev(store.read(tag, k, n), p.device) for k in PASSES[:3])
            x = _live(p)
            s = None if a is None and f is None else (a if a is not None else 0 * f) + (f if f is not None else 0 * a)
            _add(acc, n, {"bb": _sq(b), "aa": _sq(a), "ff": _sq(f), "xx": _sq(x), "af": _dot(a, f),
                          "ba": _dot(b, a), "bf": _dot(b, f), "bx": _dot(b, x), "x_minus_s": _sq(_sub(x, s))})
        tr.opt.zero_grad(set_to_none=True)
        if not keep:
            for k in PASSES[:3]:
                store.delete(tag, k)
        g = {"whole": acc["whole"], "by_category": acc["by_category"], "by_block": acc["by_block"]}
    compared = compare is not None or compare_tag is not None
    rec = {"passes": passes, "gram": g, "readings": {"whole": readings(g["whole"], compared),
           "by_category": {k: readings(v, compared) for k, v in g["by_category"].items()},
           "by_block": {k: readings(v, compared) for k, v in g["by_block"].items()}},
           "gram_seconds": time.time() - t0}
    if staged:
        rec["staging"] = {"tag": tag, "compared_with": compare_tag, "kept": keep,
                          **{k: (round(store.stats[k] - io0[k], 3) if isinstance(store.stats[k], float)
                                 else store.stats[k] - io0[k])
                             for k in ("written_bytes", "read_bytes", "reads", "files_written", "write_seconds",
                                       "read_seconds", "hash_seconds")},
                          "live_bytes_after": store.stats["live_bytes"]}
        return rec, None
    return rec, host


# ---- the trainers ----------------------------------------------------------------------------------------------------

def cut_trainer(env, work: Path, device, positions: int, precision: str):
    """A trainer over every training sequence cut to its first ``positions`` (the same student and teacher, the
    unit's config with ``block_len`` the cut): ``registered`` keeps the unit's precision; ``float32`` runs the
    student without autocast and the teacher half under the unit's own autocast (the same teacher arithmetic)."""
    import torch
    w = float(DR.design()["diagnostic"]["engineering"]["weight"])
    cfg = DR.unit_config(w, student_path=str(env.init_dir), out_dir=str(Path(work) / "trainer" / f"m2_{precision}"))
    registered = bool(cfg.get("autocast_bf16"))
    cfg["block_len"] = int(positions)
    if precision == "float32":
        cfg["autocast_bf16"] = False
    train = tuple(x[:, :positions] if torch.is_tensor(x) and x.dim() == 2 else x for x in env.train)
    tr = env.make_trainer(cfg, env.student, train, None, teacher=env.teacher, device=device)
    DR.guard(tr)
    if precision == "float32" and registered:
        real = tr._teacher_rows
        dev_type = "cuda" if str(device).startswith("cuda") else "cpu"

        def teacher_rows(*a, **k):
            with torch.autocast(device_type=dev_type, dtype=torch.bfloat16):
                return real(*a, **k)
        tr._teacher_rows = teacher_rows
    return tr


def batch_check(tr, d: dict, *, cut: bool) -> list[str]:
    """The step's sequences and KD rows on this trainer against the check's registration."""
    from aadistill.training.train import prediction_mask
    b = d["batch"]
    idx, kd, parts = DR._batch(tr, int(b["step"]))
    bad = []
    if idx != list(b["block_indices"]):
        bad.append(f"the step gives sequences {idx}, not the registered {b['block_indices']}")
    want_kd = int(d["m2"]["cut"]["kd_total"] if cut else b["kd_total"])
    if kd != want_kd:
        bad.append(f"the step has {kd} KD rows, not the registered {want_kd}")
    if cut:
        rows = [int(prediction_mask(mm, tr.cfg["loss"]["kd_scope"], mc, input_ids=mi, think_ids=tr.think_ids).sum())
                for mi, mm, mc in parts]
        if rows != list(d["m2"]["cut"]["kd_rows"]):
            bad.append(f"the cut's sequences have {rows} KD rows, not the registered {d['m2']['cut']['kd_rows']}")
    return bad


def design_problems(d: dict | None = None, term: dict | None = None) -> list[str]:
    """The check's registration against the term's design: its kind and its batch the design's registered batch."""
    d, term = d or check_design(), term or DR.design()
    b = d["batch"]
    reg = {x["step"]: x for x in term["diagnostic"]["batches"]["block_indices"]}
    bad = []
    if d.get("kind") != "mos_numerics":
        bad.append(f"the check registers kind {d.get('kind')!r}")
    x = reg.get(int(b["step"]))
    if x is None or x["block_indices"] != b["block_indices"] or x["kd_total"] != b["kd_total"]:
        bad.append(f"batch {b['step']} is not the design's registered batch")
    c = d["m2"]["cut"]
    if sum(c["kd_rows"]) != c["kd_total"] or len(c["kd_rows"]) != len(b["block_indices"]):
        bad.append("the cut's KD rows do not add up to its total")
    return bad


def dev_box_cut_problems(root: Path = REPO) -> list[str]:
    """On the DEV BOX (the issue's check; never on the pod, which checks its fetched pack through its own trainers):
    the registered step's sequences and the cut's KD rows from the repository pack, as the trainer streams them."""
    from aadistill.data.ladder import ladder_blocks
    from aadistill.training.train import _unpack_blocks, prediction_mask, stream_block_indices
    from stages.module_output_supervision import design as D
    d = check_design()
    u = C.source_unit(root)
    cfg = u["config"]
    pack = Path(root) / D.PACK
    want = cfg["lineage"]["data"][0]["files_sha256"]
    if not all((pack / n).is_file() for n in want) or {n: C.sha256_file(pack / n) for n in want} != want:
        return [f"the dev box's pack at {D.PACK} is not the unit's bytes"]
    train, _val, _stats = ladder_blocks(pack, cfg["rung"], n_val=cfg.get("val_blocks", 16))
    ids, mask, content, _pos = _unpack_blocks(train)
    bps = int(cfg["batch"]["blocks_per_step"])
    idx = [int(i) for i in stream_block_indices(ids.shape[0], cfg["seed"], int(d["batch"]["step"]) * bps, bps)]
    if idx != list(d["batch"]["block_indices"]):
        return [f"the step streams sequences {idx}, not the registered {d['batch']['block_indices']}"]
    n = int(d["m2"]["cut"]["positions"][1])
    rows = [int(prediction_mask(mask[i:i + 1, :n], cfg["loss"]["kd_scope"],
                                None if content is None else content[i:i + 1, :n]).sum()) for i in idx]
    return [] if rows == list(d["m2"]["cut"]["kd_rows"]) else [
        f"the cut's KD rows are {rows} on the dev box's pack, not the registered {d['m2']['cut']['kd_rows']}"]


# ---- the run ---------------------------------------------------------------------------------------------------------

def _summary(rec: dict) -> dict:
    lr = {k: (v["local_reference"] or {}) for k, v in rec["passes"].items() if v["local_reference"]}
    return {"readings_whole": rec["readings"]["whole"],
            "local_reference_all_ok": all(v.get("all_ok") for v in lr.values()) and bool(lr),
            "sdpa": rec["passes"]["aux"]["sdpa"],
            "seconds": {k: v["seconds"] for k, v in rec["passes"].items()}}


def _strip_local(rec: dict) -> tuple[dict, dict]:
    """The record without the per-term local-reference rows (they go to local_reference.json)."""
    import copy
    lean, rows = copy.deepcopy(rec), {}
    for k, v in lean["passes"].items():
        if v.get("local_reference"):
            rows[k] = {"terms": v["local_reference"].pop("terms"),
                       "teacher_rows_sha256": v["local_reference"].pop("teacher_rows_sha256")}
    return lean, rows


def run(out: Path, work: Path, device: str, status, run_id: str, deadline: float | None, *, clock=time.time,
        env=None, store_mode: str = "disk") -> dict:
    """The check, its report written at both places on every terminal path (module docstring): an exception leaves
    this attempt's report ``FAILED`` with its error (a state already terminal -- a refusal, a failed unchanged check
    -- kept as it is), then propagates. ``store_mode``: ``disk`` (registered: `numerics_resources.GradStore` under
    ``<work>/grad_store`` on the container disk) or ``memory`` (the in-memory reference, for the equality test);
    the store's files are removed on every terminal path and its statistics recorded."""
    out_dir(out).mkdir(parents=True, exist_ok=True)
    rep = {"schema": REPORT_SCHEMA, "run_id": run_id, "check_design_sha256": None, "started_utc": DR.utc(),
           "status": "RUNNING", "gradient_store": {"mode": store_mode}}
    store = None

    def close_store() -> None:
        if store is not None and not rep["gradient_store"].get("closed"):
            rep["gradient_store"].update(closed=True, **store.close())
    try:
        if store_mode not in ("disk", "memory"):
            raise Stop(f"--grad-store {store_mode!r} is neither disk nor memory")
        rep["check_design_sha256"] = check_design_sha256()
        rep["environment"] = environment(device)
        if store_mode == "disk":
            store = NR.GradStore(Path(work) / "grad_store")
            rep["gradient_store"]["root"] = str(store.root)
        return _run(out, work, device, status, run_id, deadline, rep, clock=clock, env=env, store=store,
                    close_store=close_store)
    except Exception as e:                                           # noqa: BLE001
        close_store()
        if rep.get("status") == "RUNNING":
            rep.update(status="FAILED", error=repr(e)[:2000], failed_utc=DR.utc())
        write_report(out, rep)
        raise


def _run(out: Path, work: Path, device: str, status, run_id: str, deadline: float | None, rep: dict, *, clock,
         env, store, close_store) -> dict:
    d = check_design()
    o = out_dir(out)
    plan = d["resources"]["plan"]
    trace = rep.setdefault("memory_trace", [])

    def mem_mark(label: str) -> None:
        trace.append(NR.snapshot(label, Path(work)))

    def left() -> float:
        return math.inf if deadline is None else deadline - clock()

    def stop(why: str) -> dict:
        close_store()
        rep.update(status="STOPPED_DEADLINE", why=why, stopped_utc=DR.utc())
        write_report(out, rep)
        status.mark("STOPPED_DEADLINE")
        return rep

    def refuse(state: str, why: str):
        close_store()
        rep.update(status=state, why=why, stopped_utc=DR.utc())
        write_report(out, rep)
        raise Stop(why)

    bad = design_problems(d)
    if bad:
        raise Stop("; ".join(bad))
    status.mark("PREFLIGHT_OK")
    mem_mark("gate")
    if env is None:
        #: before any fetch: the container's limit and usage (setup's page cache counted as used) against the plan's
        #: peak, and the container disk's free bytes against the fetched inputs and the staged gradients
        mem, disk = host_memory(), NR.disk_state(Path(work))
        rep.update(host_memory=mem, disk=disk)
        bad = host_memory_problems(mem, d)
        if bad:
            refuse("REFUSED_HOST_MEMORY", bad[0])
        bad = NR.disk_problems(disk, int(plan["disk"]["need_free_bytes"]))
        if bad:
            refuse("REFUSED_DISK", bad[0])
        fetched = DR.fetch(work)
        status.mark("FETCHED")
        mem_mark("fetched")
        env = DR.load(work, device, fetched)
        rep["fetch"] = {k: v for k, v in fetched.items() if k in ("seconds", "bytes", "files_sha256")}
    status.mark("LOADED")
    mem_mark("loaded")
    ident = identity(env.inputs)
    tr = env.trainer
    bad = (DR.inputs_problems(env.inputs) + DR.batch_problems(env.train, DR.design(), tr.cfg)
           + batch_check(tr, d, cut=False))
    trainable = sum(p.numel() * p.element_size() for _n, p in DR.named_trainable(tr))
    want = int(d["resources"]["inputs"]["trainable_fp32_bytes"]["value"])
    if trainable != want:
        bad.append(f"the trainable gradients take {trainable} bytes, not the {want} the resource plan was derived for")
    if bad:
        raise Stop("; ".join(bad))
    rep.update(identity=ident, loaded=env.identity, trainable_gradient_bytes=trainable,
               attention_implementation={"student": getattr(env.student.config, "_attn_implementation", None),
                                         "teacher": getattr(env.teacher.config, "_attn_implementation", None)})
    used = []                                         #: per trainer released: (steps attempted, optimizer state)
    freed = rep.setdefault("host_cache_released", [])

    def release(t) -> None:
        used.append((getattr(t, "_refused_steps", 0), len(t.opt.state)))

    def measure_as(t, tag: str, *, ref: str | None = None, keep: bool = False, compare: dict | None = None):
        if store is None:
            return measure(t, step, device, compare=compare)
        return measure(t, step, device, store=store, tag=tag, compare_tag=ref, keep=keep)
    digest0 = DR.full_digest(env.student)
    init_file = Path(env.init_dir) / "model.safetensors"
    init_sha0 = C.sha256_file(init_file)
    step = int(d["batch"]["step"])
    # -- M1: the registered computation twice, full length
    t0 = clock()
    r1, h1 = measure_as(tr, "m1_r1", keep=True)
    status.mark("M1_DONE:1")
    mem_mark("m1_repeat_1")
    took = clock() - t0
    if left() < RESERVE_S + 3.5 * took:
        return stop(f"no room for the second repeat and the float32 reference ({took:.0f} s per measurement)")
    r2, h2 = measure_as(tr, "m1_r2", ref="m1_r1", compare=h1)
    status.mark("M1_DONE:2")
    mem_mark("m1_repeat_2")
    del h1, h2
    m1 = {"schema": REPORT_SCHEMA.replace(".report/", ".m1/"), "run_id": run_id, "identity": ident,
          "repeats": [r1, r2]}
    lean1, rows1 = zip(*(_strip_local(r) for r in (r1, r2)))
    DR.write_json(o / "m1.json", {**m1, "repeats": list(lean1)})
    release(tr)
    env.trainer = tr = None
    freed.append({"after": "m1", **NR.free_host_cache(device)})
    mem_mark("m1_released")
    # -- M2: the cut, float32 first (its gradients are the reference), then the registered computation
    positions = int(d["m2"]["cut"]["positions"][1])
    if left() < RESERVE_S + 2.5 * took:
        return stop("no room for the float32 reference")
    t32 = cut_trainer(env, work, device, positions, "float32")
    bad = batch_check(t32, d, cut=True)
    if bad:
        raise Stop("; ".join(bad))
    with exact_float32():
        a32, h32 = measure_as(t32, "m2_float32", keep=True)
    status.mark("M2_DONE:float32")
    mem_mark("m2_float32")
    release(t32)
    t32 = None
    freed.append({"after": "m2_float32", **NR.free_host_cache(device)})
    treg = cut_trainer(env, work, device, positions, "registered")
    areg, _hreg = measure_as(treg, "m2_registered", ref="m2_float32", compare=h32)
    status.mark("M2_DONE:registered")
    mem_mark("m2_registered")
    release(treg)
    treg = _hreg = h32 = None
    freed.append({"after": "m2_registered", **NR.free_host_cache(device)})
    lean2, rows2 = zip(*(_strip_local(r) for r in (a32, areg)))
    same_t = {}
    for k in ("attention", "ffn", "aux"):
        x, y = rows2[0].get(k, {}).get("teacher_rows_sha256"), rows2[1].get(k, {}).get("teacher_rows_sha256")
        same_t[k] = bool(x) and x == y
    m2 = {"schema": REPORT_SCHEMA.replace(".report/", ".m2/"), "run_id": run_id, "identity": ident,
          "cut": d["m2"]["cut"], "float32": lean2[0], "registered": lean2[1],
          "teacher_targets_bit_identical_between_precisions": same_t}
    DR.write_json(o / "m2.json", m2)
    DR.write_json(o / "local_reference.json", {
        "schema": REPORT_SCHEMA.replace(".report/", ".local_reference/"), "run_id": run_id, "identity": ident,
        "m1": {"repeat_1": rows1[0], "repeat_2": rows1[1]}, "m2": {"float32": rows2[0], "registered": rows2[1]}})
    digest1 = DR.full_digest(env.student)
    rep["unchanged"] = {"parameters_sha256_before": digest0, "parameters_sha256_after": digest1,
                        "parameters_equal": digest0 == digest1, "init_file_equal": init_sha0 == C.sha256_file(init_file),
                        "trainers": len(used), "optimizer_steps_attempted": sum(a for a, _b in used),
                        "optimizer_state_entries": sum(b for _a, b in used)}
    rep["unchanged"]["no_optimizer_step"] = (rep["unchanged"]["optimizer_steps_attempted"] == 0
                                             and rep["unchanged"]["optimizer_state_entries"] == 0)
    mem_mark("end")
    close_store()
    if not (rep["unchanged"]["parameters_equal"] and rep["unchanged"]["init_file_equal"]
            and rep["unchanged"]["no_optimizer_step"]):
        rep.update(status="FAILED_UNCHANGED_CHECK", finished_utc=DR.utc())
        write_report(out, rep)
        raise Stop(f"the unchanged check failed: {rep['unchanged']}")
    rep["summary"] = {"m1": [_summary(r) for r in (r1, r2)], "m2": {"float32": _summary(a32),
                                                                     "registered": _summary(areg)},
                      "teacher_targets_bit_identical_between_precisions": same_t}
    rep["files_sha256"] = {n: C.sha256_file(o / n) for n in ("m1.json", "m2.json", "local_reference.json")}
    passed = {"m1_repeat_1": rep["summary"]["m1"][0]["local_reference_all_ok"],
              "m1_repeat_2": rep["summary"]["m1"][1]["local_reference_all_ok"],
              "m2_float32": rep["summary"]["m2"]["float32"]["local_reference_all_ok"],
              "m2_registered": rep["summary"]["m2"]["registered"]["local_reference_all_ok"]}
    rep["local_reference_passed"] = {**passed, "all": all(passed.values())}
    rep["complete_means"] = ("the measurement finished and the report binds its files; not a verdict: whether the "
                             "local reference passed is local_reference_passed, and no reading closes the open item "
                             "by itself (numerics.json :: question)")
    rep.update(status="COMPLETE", finished_utc=DR.utc())
    write_report(out, rep)
    status.mark("NUMERICS_COMPLETE")
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", default="check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--session-deadline-utc", default=None)
    ap.add_argument("--grad-store", default="disk", choices=("disk", "memory"),
                    help="disk (registered); memory: the in-memory reference the staged path is tested against")
    a = ap.parse_args(argv)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    out, work, status = Path(a.out), Path(a.work), DR.Status(Path(a.status))
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        if a.resume:
            raise Stop("the check takes over nothing: a retry is a new run that measures again")
        rec = run(out, work, a.device, status, a.run_id, DR._deadline(a.session_deadline_utc), env=_ENV,
                  store_mode=a.grad_store)
        status.mark("ALL_DONE" if rec.get("status") == "COMPLETE" else "RUN_FAILED")
        return 0 if rec.get("status") == "COMPLETE" else 1
    except Exception as e:                                           # noqa: BLE001
        out_dir(out).mkdir(parents=True, exist_ok=True)
        DR.write_json(out_dir(out) / "error.json", {"error": repr(e), "traceback": traceback.format_exc(),
                                                     "utc": DR.utc()})
        #: a failure before `run` wrote this attempt's report (the refused --resume): its own FAILED report, never none
        rp = out_dir(out) / "report.json"
        try:
            mine = rp.is_file() and C.read_json(rp).get("run_id") == a.run_id
        except ValueError:
            mine = False
        if not mine:
            write_report(out, {"schema": REPORT_SCHEMA, "run_id": a.run_id, "status": "FAILED",
                               "error": repr(e)[:2000], "failed_utc": DR.utc()})
        status.mark("DRIVER_FAILED")
        status.mark("RUN_FAILED")
        return 1


#: tests only: an environment (models, trainer) the run uses instead of fetching and loading
_ENV = None

if __name__ == "__main__":
    raise SystemExit(main())
