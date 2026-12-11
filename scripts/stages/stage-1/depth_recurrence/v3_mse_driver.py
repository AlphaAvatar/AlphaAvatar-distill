#!/usr/bin/env python3
"""V3-MSE-R's pre-training gradient diagnostic, on the pod (kind ``v3_mse_diag``; design ``v3_mse_design.json``).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 python scripts/stages/stage-1/depth_recurrence/v3_mse_driver.py \\
        --run-id <id> --out <evidence dir> --work <scratch> --status <status file> [--device cuda] \\
        [--resume <secured out>] [--session-deadline-utc <UTC>]

1. **Inputs, by their bytes.** The design re-derives (`v3_mse.design_problems`); R's untrained init and the A-MIX pack
   are fetched from the relay and re-hashed (`relay.get`); the init directory is R's ``model.safetensors`` (hard
   link) with the recurrent config, its execution digest the design's; the teacher's shard files hash to R's plan's
   lineage.
2. **Models.** The student loads in float32 (R's recipe: bf16 autocast, gradient checkpointing) and every tensor is
   checked against its file; the teacher in bfloat16. Four trainers share them, each R's unit config with only the
   hidden-state term changed (`v3_mse.unit_config`): ``base`` (none), ``raw``, ``layer``, ``token`` (weight 1). Every
   trainer's ``optimizer.step`` is replaced by a refusal before anything runs.
3. **Per batch** (the design's 8 optimizer steps of seed 20260726's stream, the same for every pass):
   * statistics, no graph: per logical layer and KD row ``||s||^2, ||h||^2, ||s-h||^2, <s,h>`` (float64);
   * four gradient passes through `train.objective_gradient` -- the trainer's own accumulation over the step's
     micro-batches, the gradient left pre-clip: base ``(0.25, 1, 0)``, then raw, layer, token ``(0, 0, 1)``; per
     trainable tensor the float64 squared norms and inner products (two fp32 GPU slots: base, and the previous
     candidate);
   * the longest-looped block: the gradient on its parameters of each logical layer's own term, from its first call
     to the last layer, summed over the batch (`torch.autograd.grad` per term on one retained graph), for the plain
     sums (raw and layer differ only by each term's constant) and the relative ones (token);
   * the parameters' fingerprint before and after.
4. **The formal-training estimate.** AdamW-sized state buffers (two fp32 copies of the trainable parameters, never
   an optimizer) beside the model; one combined pass per candidate ``(0.25, 1, 1)`` and one base pass, each with
   the clip: time, peak allocated / reserved, the device's free memory.
5. Every batch's record is written when it completes (a resume restores them and measures only the rest); a deadline
   stop writes the report as ``STOPPED_DEADLINE``. The report is written at ``v3_mse_diag/report.json`` AND at the
   session level ``report.json`` (the runner's teardown gate reads it).

Nothing here trains, saves a model, uploads or selects anything.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_recurrence import v3_mse as V  # noqa: E402

FIRST_RATE_BYTES_PER_S = 20e6        #: a floor for the first fetch's time, before any is measured
RESERVE_S = 600.0                    #: kept for the closeout inside the billed window
STEP_WORK_S = 240.0                  #: one batch's work before one is measured
ESTIMATE_WORK_S = 180.0              #: the formal-training estimate


class NoTraining(RuntimeError):
    """An optimizer step was attempted in the diagnostic."""


class Stop(RuntimeError):
    pass


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Status:
    def __init__(self, path: Path):
        self.path = Path(path)

    def mark(self, m: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(f"{utc()} MARKER:{m}\n")
        print(f"MARKER:{m}", flush=True)


def write_json(p: Path, doc: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name("." + p.name + ".partial")
    tmp.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    tmp.replace(p)


def diag_dir(out: Path) -> Path:
    return Path(out) / "v3_mse_diag"


def write_report(out: Path, rec: dict) -> None:
    """The driver's report AND the session-level ``report.json`` the runner's teardown gate requires."""
    write_json(diag_dir(out) / "report.json", rec)
    write_json(Path(out) / "report.json", rec)


# ---- inputs ---------------------------------------------------------------------------------------------------------

def _plan_unit() -> dict:
    return V.read_json(V.R_PLAN)["units"][0]


def fetch(work: Path, timeout_s: float = 3600) -> dict:
    """R's init and the A-MIX pack from the relay, each re-hashed (`relay.get`)."""
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_modes import token_matched_phase as TM
    unit = _plan_unit()
    t0 = time.time()
    r = unit["initialization"]["relay"]
    init_rec = {"relay": r["relay"], "prefix": r["prefix"], "files_sha256": r["files_sha256"], "verified": r["verified"]}
    got_init = R.run_online("get", {"record": init_rec, "dest": str(Path(work) / "r_init")}, timeout_s=timeout_s)
    if not got_init.get("verified", True) or got_init.get("error"):
        raise Stop(f"R's init did not arrive: {got_init}")
    pack = {}
    for ri in TM.stage3_relay_inputs("train_sr_mix"):
        name = Path(ri.path).name
        rec = {"relay": ri.repo, "prefix": str(Path(ri.path).parent), "files_sha256": {name: ri.sha256},
               "verified": True}
        g = R.run_online("get", {"record": rec, "dest": str(Path(work) / "pack")}, timeout_s=timeout_s)
        if not g.get("verified", True) or g.get("error"):
            raise Stop(f"the pack's {name} did not arrive: {g}")
        pack[name] = ri.sha256
    dt = time.time() - t0
    files = {"init": {k: v for k, v in r["files_sha256"].items()}, "pack": pack}
    nbytes = sum(p.stat().st_size for p in Path(work).rglob("*") if p.is_file())
    return {"init_dir": Path(work) / "r_init" / "init", "pack_dir": Path(work) / "pack", "seconds": dt,
            "bytes": nbytes, "files_sha256": files}


def build_init(work: Path, r_init_dir: Path, d: dict) -> Path:
    """R's weights (a hard link, byte for byte) with the recurrent config: the design's execution identity."""
    dst = Path(work) / "v3_init"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    src = Path(r_init_dir) / "model.safetensors"
    try:
        os.link(src, dst / "model.safetensors")
    except OSError:
        shutil.copyfile(src, dst / "model.safetensors")
    shutil.copyfile(REPO / V.rel(V.RECURRENT_CONFIG), dst / "config.json")
    w, c = V.sha256_file(dst / "model.safetensors"), V.sha256_file(dst / "config.json")
    if w != d["initialization"]["model_safetensors_sha256"] or c != d["initialization"]["config_json_sha256"]:
        raise Stop(f"the recurrent init is not the design's ({w[:12]}, {c[:12]})")
    if V.execution_digest(w, c) != d["initialization"]["execution_digest"]:
        raise Stop("the recurrent init's execution digest is not the design's")
    return dst


def teacher_bytes_problems(unit: dict) -> list[str]:
    """The teacher's shard files against R's plan's lineage (by sha256), where setup cached them."""
    from shared.pod.teacher_cache import local_snapshot
    lin = unit["config"]["lineage"]["teacher"]
    snap = Path(local_snapshot(lin["model_id"], lin["revision"]))
    bad = []
    for n, want in sorted(lin["weights_sha256"].items()):
        p = snap / n
        if not p.is_file() or V.sha256_file(p) != want:
            bad.append(f"{n} is not the lineage's teacher shard")
    return bad


def student_identity(model, init_dir: Path) -> dict:
    """Every tensor of the file equals the loaded parameter upcast (no missing, no extra; the head tied)."""
    import torch
    from safetensors import safe_open
    sd = dict(model.named_parameters())
    names = {n.removeprefix("model."): n for n in sd}
    diff, missing, checked = [], [], 0
    with safe_open(str(Path(init_dir) / "model.safetensors"), framework="pt") as f:
        keys = list(f.keys())
        for k in keys:
            n = names.get(k) or names.get(k.removeprefix("model."))
            if n is None:
                missing.append(k)
                continue
            t = f.get_tensor(k)
            if not torch.equal(sd[n].detach().cpu(), t.to(sd[n].dtype)):
                diff.append(n)
            checked += 1
    extra = sorted(n for n in sd if n.removeprefix("model.") not in set(k.removeprefix("model.") for k in keys)
                   and n != "lm_head.weight")
    tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    if diff or missing or extra or not tied:
        raise Stop(f"the loaded student is not its file: diff {diff[:4]} missing {missing[:4]} extra {extra[:4]} "
                   f"tied {tied}")
    return {"tensors_checked": checked, "equal": checked, "tied_head": tied}


def load(work: Path, device: str, d: dict, fetched: dict) -> SimpleNamespace:
    """The teacher, the student and the four trainers on the pack (module docstring, 2)."""
    import torch
    from transformers import AutoModelForCausalLM
    from aadistill.data.ladder import ladder_blocks
    from aadistill.infrastructure.env import set_determinism
    from aadistill.initialization.adapters.families import register_custom_model_families
    from aadistill.models.teacher import load_teacher
    from aadistill.training.train import Trainer
    unit = _plan_unit()
    bad = teacher_bytes_problems(unit)
    if bad:
        raise Stop("; ".join(bad))
    init_dir = build_init(work, fetched["init_dir"], d)
    register_custom_model_families()
    set_determinism(int(unit["config"]["seed"]))
    student = AutoModelForCausalLM.from_pretrained(str(init_dir), dtype=torch.float32)
    ident = student_identity(student, init_dir)
    t = unit["config"]["teacher"]
    teacher, _tok, t_ident = load_teacher(t["model_id"], t["revision"], dtype=t["dtype"], device="cpu")
    cfg0 = V.unit_config(None, student_path=str(init_dir), out_dir=str(Path(work) / "trainer"))
    train, _val, _stats = ladder_blocks(fetched["pack_dir"], cfg0["rung"], n_val=cfg0.get("val_blocks", 16))
    return SimpleNamespace(student=student, teacher=teacher, train=train, init_dir=init_dir,
                           identity={"student": ident, "teacher": t_ident},
                           trainers=make_trainers(student, teacher, train, device, init_dir, work, Trainer))


def make_trainers(student, teacher, train, device, init_dir, work, Trainer, unit_config=None) -> dict:
    """``base`` (CE + KD) and one trainer per candidate error, sharing the models; every optimizer step refused."""
    unit_config = unit_config or V.unit_config
    trs = {}
    for key, err in (("base", None),) + tuple((V.SHORT[e], e) for e in V.ERRORS):
        cfg = unit_config(err, student_path=str(init_dir), out_dir=str(Path(work) / "trainer" / key))
        tr = Trainer(cfg, student, train, None, teacher=teacher, device=device)
        guard(tr)
        trs[key] = tr
    return trs


def guard(tr) -> None:
    def refuse(*_a, **_k):
        tr._refused_steps = getattr(tr, "_refused_steps", 0) + 1
        raise NoTraining("the V3-MSE diagnostic takes no optimizer step")
    tr.opt.step = refuse


# ---- measurement ---------------------------------------------------------------------------------------------------

def named_trainable(tr) -> list[tuple[str, object]]:
    return [(n, p) for n, p in tr.student.named_parameters() if p.requires_grad]


def fingerprint(model, chunk: int = 1 << 24) -> str:
    """A cheap fingerprint of every parameter's exact bits, chunk by chunk on its device (the int64 sum of its integer
    view and the float64 sum of squares, by name): any optimizer update moves it."""
    import torch
    h = hashlib.sha256()
    with torch.no_grad():
        for n, p in model.named_parameters():
            v = p.detach().reshape(-1)
            iv = v.view(torch.int32) if v.element_size() == 4 else v.view(torch.int16)
            s1, s2 = 0, 0.0
            for i in range(0, iv.numel(), chunk):
                s1 += int(iv[i:i + chunk].to(torch.int64).sum())
                s2 += float((v[i:i + chunk].double() ** 2).sum())
            h.update(f"{n}:{s1}:{s2!r};".encode())
    return h.hexdigest()


def full_digest(model) -> str:
    """sha256 over every parameter's bytes, by name (start and end of the session)."""
    import torch
    h = hashlib.sha256()
    with torch.no_grad():
        for n, p in model.named_parameters():
            h.update(n.encode())
            h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _batch(tr, step: int):
    from aadistill.training.train import prediction_mask, stream_block_indices
    c = tr.cfg
    bps, micro = c["batch"]["blocks_per_step"], c["batch"]["micro_blocks"]
    idxs = stream_block_indices(tr.train_ids.shape[0], c["seed"], step * bps, bps)
    ids, mask = tr.train_ids[idxs], tr.train_mask[idxs]
    content = None if tr.train_content is None else tr.train_content[idxs]
    pos = None if tr.train_pos is None else tr.train_pos[idxs]
    kd_total = int(prediction_mask(mask, c["loss"]["kd_scope"], content, input_ids=ids, think_ids=tr.think_ids).sum())
    out = []
    for i in range(0, bps, micro):
        def part(x):
            return None if x is None else x[i:i + micro].to(tr.device)
        mi, mm, mc, mp = tr._truncated(part(ids), part(mask), part(content), part(pos))
        out.append((mi, mm, mc, {} if mp is None else {"position_ids": mp}))
    return [int(i) for i in idxs], kd_total, out


class RowRecorder:
    """The statistics pass's hand-over target: per logical layer, float64 per-row sums (no graph)."""

    def __init__(self, rows, targets):
        self.rows, self.targets, self.got = rows, targets, {}

    def add(self, layer, hidden):
        import torch
        with torch.no_grad():
            s = hidden.detach().reshape(-1, hidden.shape[-1]).index_select(0, self.rows).double()
            h = self.targets[layer].double()
            self.got[layer] = torch.stack([(s * s).sum(-1), (h * h).sum(-1), ((s - h) ** 2).sum(-1), (s * h).sum(-1)])

    def finish(self):
        pass


def stats_pass(tr, step: int) -> dict:
    """Per KD row and logical layer: ``||s||^2, ||h||^2, ||s-h||^2, <s,h>``; row metadata; the teacher targets'
    size per micro-batch."""
    import numpy as np
    import torch
    _idx, _kd, parts = _batch(tr, step)
    L = len(tr.hidden_pairs)
    cols, meta, target_bytes = [], [], []
    for b, (ids, mask, content, fwd) in enumerate(parts):
        t = tr._teacher_rows(ids, mask, content, fwd)
        if t is None:
            continue
        target_bytes.append(int(sum(x.numel() * x.element_size() for x in t.hidden_targets.values())))
        rec = RowRecorder(t.h_rows, t.hidden_targets)
        with torch.no_grad(), tr._autocast():
            tr.student.get_decoder()(input_ids=ids, use_cache=False, hidden_supervision=_Wanting(rec, L), **fwd)
        arr = torch.stack([rec.got[p] for p in range(L)], dim=-1).cpu().numpy()      #: [4, rows, L]
        cols.append(arr)
        T = ids.shape[1]
        r = t.h_rows.cpu().numpy()
        flat = ids.reshape(-1).cpu().numpy()
        meta.append(np.stack([np.full(r.shape, step), np.full(r.shape, b), r % T, flat[r], flat[r + 1]], -1))
    a = np.concatenate(cols, axis=1)
    m = np.concatenate(meta, axis=0)
    return {"s2": a[0], "h2": a[1], "d2": a[2], "sh": a[3], "step": m[:, 0], "micro": m[:, 1], "position": m[:, 2],
            "token": m[:, 3], "target": m[:, 4], "target_bytes_per_micro": target_bytes}


class _Wanting:
    """Adapts a recorder to the decoder's hand-over (``targets`` names the layers it wants)."""

    def __init__(self, rec, L):
        self.rec, self.targets = rec, {p: None for p in range(L)}

    def add(self, layer, hidden):
        self.rec.add(layer, hidden)


def _sync(device):
    import torch
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _mem(device) -> dict:
    from aadistill.training.train import memory_snapshot
    return memory_snapshot(device)


def _reset_peak(device):
    import torch
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()


def gradient_passes(trs: dict, step: int, device, keep_block: int | None) -> dict:
    """base, raw, layer, token through `objective_gradient`; per tensor the Gram entries (float64)."""
    import torch
    from aadistill.training.train import objective_gradient
    named = named_trainable(trs["base"])
    gram = {n: {} for n, _ in named}
    slots: dict[str, list] = {}
    passes, block_slices, ce_kd = {}, {}, []
    prev = None
    for key in ("base",) + tuple(V.SHORT[e] for e in V.ERRORS):
        w = (0.25, 1.0, 0.0) if key == "base" else (0.0, 0.0, 1.0)
        _sync(device)
        _reset_peak(device)
        t0 = time.time()
        acc = objective_gradient(trs[key], step, w)
        _sync(device)
        dt = time.time() - t0
        mem = _mem(device)
        sq = 0.0
        with torch.no_grad():
            for i, (n, p) in enumerate(named):
                g = None if p.grad is None else p.grad.detach().double()
                kk = 0.0 if g is None else float((g * g).sum())
                gram[n][f"{key}.{key}"] = kk
                sq += kk
                for other in ("base", prev):
                    if other is None or other == key or other not in slots:
                        continue
                    o = slots[other][i]
                    gram[n][f"{other}.{key}"] = (0.0 if g is None or o is None else float((g * o.double()).sum()))
        if keep_block is not None:
            block_slices[key] = [None if p.grad is None else p.grad.detach().clone()
                                 for n, p in named if n.startswith(f"model.layers.{keep_block}.")]
        #: at most two fp32 slots beside .grad: base, and the previous candidate (dropped before the next is kept)
        if prev is not None:
            slots.pop(prev, None)
        last = key == V.SHORT[V.ERRORS[-1]]
        if not last:
            slots[key] = [None if p.grad is None else p.grad.detach().clone() for _, p in named]
        prev = None if key == "base" else key
        value = (acc["hidden"] / acc["hidden_total"] if key != "base"
                 else 0.25 * acc["ce"] / acc["ce_total"] + acc["kd"] / acc["kd_total"])
        passes[key] = {"value": value, "ce_mean": acc["ce"] / acc["ce_total"], "kd_mean": acc["kd"] / acc["kd_total"],
                       "grad_sq_norm": sq, "seconds": dt, "memory": mem,
                       "hidden_by_layer": ({str(k): float(v) for k, v in acc["hidden_by_layer"].items()}
                                           if key != "base" else None),
                       "layer_energy": ({str(k): float(v) for k, v in acc["layer_energy"].items()}
                                        if acc.get("layer_energy") else None)}
        ce_kd.append((acc["ce"], acc["kd"]))
        trs[key].opt.zero_grad(set_to_none=True)
    slots.clear()
    return {"gram": gram, "passes": passes, "block_slices": block_slices,
            "ce_kd_equal_across_passes": all(x == ce_kd[0] for x in ce_kd)}


def keep_terms(rows, targets, error: str):
    """A `HiddenSupervision` whose hand-over keeps each logical layer's own graph-carrying term -- the core's
    `relative_squared_error_sum` with the core's row weights for ``error`` -- instead of their running sum."""
    from aadistill.training import hidden_state as HS

    class KeepTerms(HS.HiddenSupervision):
        def add(self, layer, hidden):
            if layer in self.by_layer:
                raise HS.HiddenStateError(f"logical layer {layer} handed over twice in one forward")
            s = HS.relative_squared_error_sum(hidden, self.rows, self.targets[layer], self.inv_energy[layer])
            self.terms[layer] = s
            self.by_layer[layer] = s.detach()
            self.seen.append(layer)
    sup = KeepTerms(rows, targets, error=error)
    sup.terms = {}
    return sup


def longest_block(trs: dict, step: int, block: int, calls: list[int], base_slice: list, pass_slices: dict,
                  layer_energy: dict) -> dict:
    """Per logical layer l >= the block's first call: the gradient on the block's parameters of l's own term,
    summed over the batch (plain sums for raw and layer, relative for token); its share of the candidate's gradient on
    the block, its cosine with CE + KD's there, and how it adds up to the full pass's."""
    import torch
    from aadistill.training import hidden_state as HS
    out = {}
    first = calls[0]
    for kind, key in (("plain", "raw"), ("relative", "token")):
        tr = trs[key]
        L = len(tr.hidden_pairs)
        named = [(n, p) for n, p in named_trainable(tr) if n.startswith(f"model.layers.{block}.")]
        params = [p for _, p in named]
        layers = list(range(first, L))
        acc = {l: [torch.zeros_like(p) for p in params] for l in layers}
        _idx, kd_total, parts = _batch(tr, step)
        tr.student.train()
        for ids, mask, content, fwd in parts:
            t = tr._teacher_rows(ids, mask, content, fwd)
            if t is None:
                continue
            sup = keep_terms(t.h_rows, t.hidden_targets, HS.RAW if kind == "plain" else HS.TOKEN)
            with tr._autocast():
                tr.student.get_decoder()(input_ids=ids, use_cache=False, hidden_supervision=sup, **fwd)
            for j, l in enumerate(reversed(layers)):
                g = torch.autograd.grad(sup.terms[l], params, retain_graph=j < len(layers) - 1, allow_unused=True)
                for a, x in zip(acc[l], g):
                    if x is not None:
                        a.add_(x)
            del sup, t
        coef = {"raw": {l: 1.0 / (L * kd_total * tr.hidden_width) for l in layers},
                "layer": {l: 1.0 / (L * float(layer_energy[str(l)])) for l in layers},
                "token": {l: 1.0 / (L * kd_total) for l in layers}}
        for k in (("raw", "layer") if kind == "plain" else ("token",)):
            G = [sum(coef[k][l] * acc[l][i].double() for l in layers) for i in range(len(params))]
            gg = sum(float((x * x).sum()) for x in G)
            bb = sum(float((b.double() * b.double()).sum()) for b in base_slice if b is not None)
            full = pass_slices[k]
            err = math.sqrt(sum(float(((x - (f.double() if f is not None else 0)) ** 2).sum())
                                for x, f in zip(G, full))) / math.sqrt(sum(float((f.double() ** 2).sum())
                                                                         for f in full if f is not None))
            terms = []
            for l in layers:
                gl = [coef[k][l] * a.double() for a in acc[l]]
                ll = sum(float((x * x).sum()) for x in gl)
                lg = sum(float((x * y).sum()) for x, y in zip(gl, G))
                lb = sum(float((x * b.double()).sum()) for x, b in zip(gl, base_slice) if b is not None)
                terms.append({"logical_layer": l, "direct_call": l in calls,
                              "share_of_total": lg / gg if gg else None,
                              "cos_with_base": lb / math.sqrt(ll * bb) if ll > 0 and bb > 0 else None,
                              "norm_ratio_to_base": math.sqrt(ll / bb) if bb > 0 else None})
            out[k] = {"terms": terms, "sum_vs_pass_rel_error": err}
        del acc
        tr.opt.zero_grad(set_to_none=True)
    return out


def formal_estimate(trs: dict, steps: list[int], device) -> dict:
    """AdamW-sized fp32 state buffers beside the model (no optimizer), then per batch one base pass (0.25, 1, 0)
    and one combined pass per candidate (0.25, 1, 1), each with the clip: seconds and memory."""
    import torch
    from aadistill.training.train import objective_gradient
    params = [p for _, p in named_trainable(trs["base"])]
    twins = [torch.zeros_like(p) for p in params for _ in range(2)]
    out = {"state_buffers_bytes": int(sum(t.numel() * t.element_size() for t in twins)), "passes": {}}
    try:
        for rep, step in enumerate(steps):
            for key in ("base",) + tuple(V.SHORT[e] for e in V.ERRORS):
                w = (0.25, 1.0, 0.0) if key == "base" else (0.25, 1.0, 1.0)
                _sync(device)
                _reset_peak(device)
                t0 = time.time()
                objective_gradient(trs[key], step, w)
                gn = float(torch.nn.utils.clip_grad_norm_(params, trs[key].cfg["optim"]["grad_clip"]))
                _sync(device)
                out["passes"].setdefault(key, []).append({"step": step, "seconds": time.time() - t0,
                                                         "grad_norm_pre_clip": gn, "memory": _mem(device)})
                trs[key].opt.zero_grad(set_to_none=True)
    finally:
        del twins
    return out


# ---- the run ---------------------------------------------------------------------------------------------------------

def _deadline(s: str | None) -> float | None:
    if not s:
        return None
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def restore(src: Path, out: Path) -> list[str]:
    """The earlier attempt's valid batch records (and their rows) into ``out``; nothing else."""
    d = V.design()
    got = []
    for s in d["diagnostic"]["batches"]["steps"]:
        p = V.records_dir(src) / f"step_{s:05d}.json"
        rows = diag_dir(src) / "rows" / f"step_{s:05d}.npz"
        if p.is_file() and rows.is_file() and not V.step_problems(V.read_json(p), s, d):
            (V.records_dir(out)).mkdir(parents=True, exist_ok=True)
            (diag_dir(out) / "rows").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, V.records_dir(out) / p.name)
            shutil.copyfile(rows, diag_dir(out) / "rows" / rows.name)
            got.append(p.name)
    return got


def run(out: Path, work: Path, device: str, status: Status, run_id: str, deadline: float | None, *,
        clock=time.time, env=None) -> dict:
    import numpy as np
    d = V.design()
    probs = V.design_problems()
    if probs:
        raise Stop("; ".join(probs))
    status.mark("PREFLIGHT_OK")
    steps = list(d["diagnostic"]["batches"]["steps"])
    rep = {"schema": "aadistill.stage1.depth_recurrence.v3_mse_diag.report/v1", "run_id": run_id,
           "design_sha256": V.sha256_file(V.DESIGN), "execution_digest": d["initialization"]["execution_digest"],
           "started_utc": utc(), "steps": {}, "status": "RUNNING"}

    def left() -> float:
        return math.inf if deadline is None else deadline - clock()

    def stop(why: str) -> dict:
        rep.update(status="STOPPED_DEADLINE", why=why, stopped_utc=utc())
        write_report(out, rep)
        status.mark("STOPPED_DEADLINE")
        return rep

    if env is None:
        if left() < RESERVE_S + 4.2e9 / FIRST_RATE_BYTES_PER_S + STEP_WORK_S:
            return stop("no room for the fetch and one batch before the reserve")
        fetched = fetch(work)
        status.mark("FETCHED")
        env = load(work, device, d, fetched)
        rep["fetch"] = {k: v for k, v in fetched.items() if k in ("seconds", "bytes", "files_sha256")}
        init_file = env.init_dir / "model.safetensors"
    else:
        init_file = Path(env.init_dir) / "model.safetensors"
    status.mark("LOADED")
    rep["identity"] = env.identity
    rep["allocator"] = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    trs = env.trainers
    student = env.student
    digest0 = full_digest(student)
    init_sha0 = V.sha256_file(init_file)
    sch = d["schedule"]
    block = sch["longest_block"]["block"]
    calls = sch["longest_block"]["logical_layers"]
    per_step_s, measured = STEP_WORK_S, []
    for s in steps:
        rec_p = V.records_dir(out) / f"step_{s:05d}.json"
        if rec_p.is_file() and not V.step_problems(V.read_json(rec_p), s, d):
            rep["steps"][str(s)] = "RESTORED"
            continue
        if left() < RESERVE_S + per_step_s + ESTIMATE_WORK_S:
            return stop(f"no room for batch {s} ({per_step_s:.0f} s) and the estimate before the reserve")
        t0 = clock()
        fp0 = fingerprint(student)
        st = stats_pass(trs["token"], s)
        g = gradient_passes(trs, s, device, block)
        lb = longest_block(trs, s, block, calls, g["block_slices"]["base"], g["block_slices"],
                           g["passes"]["layer"]["layer_energy"])
        fp1 = fingerprint(student)
        idx, kd_total, _parts = _batch(trs["base"], s)
        rec = {"schema": V.RECORD_SCHEMA, "step": s, "design_sha256": V.sha256_file(V.DESIGN),
               "execution_digest": d["initialization"]["execution_digest"],
               "batch": {"block_indices": idx, "kd_total": kd_total,
                         "ce_total": int(trs["base"].train_mask[idx][:, 1:].sum()),
                         "kd_rows_recorded": int(st["h2"].shape[0]),
                         "teacher_target_bytes_per_micro": st["target_bytes_per_micro"],
                         "ce_kd_equal_across_passes": g["ce_kd_equal_across_passes"]},
               "passes": g["passes"], "gram": g["gram"], "longest_block": lb,
               "unchanged": {"fingerprint_before": fp0, "fingerprint_after": fp1, "parameters_digest_equal": fp0 == fp1},
               "seconds": clock() - t0, "utc": utc()}
        if fp0 != fp1:
            raise Stop(f"the parameters moved during batch {s}")
        (diag_dir(out) / "rows").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(diag_dir(out) / "rows" / f"step_{s:05d}.npz",
                            **{k: v for k, v in st.items() if k != "target_bytes_per_micro"})
        write_json(rec_p, rec)
        measured.append(rec["seconds"])
        per_step_s = max(measured)
        rep["steps"][str(s)] = "MEASURED"
        status.mark(f"STEP_DONE:{s}")
    if left() < RESERVE_S + ESTIMATE_WORK_S:
        return stop("no room for the formal-training estimate before the reserve")
    fe = formal_estimate(trs, steps[:2], device)
    write_json(diag_dir(out) / "formal_estimate.json", fe)
    status.mark("FORMAL_ESTIMATE_DONE")
    # the rows of every batch, one file
    parts = [dict(np.load(diag_dir(out) / "rows" / f"step_{s:05d}.npz")) for s in steps]
    np.savez_compressed(diag_dir(out) / "rows.npz", width=np.int64(trs["base"].hidden_width or
                                                                  int(student.config.hidden_size)),
                        **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    digest1 = full_digest(student)
    init_sha1 = V.sha256_file(init_file)
    refused = sum(getattr(t, "_refused_steps", 0) for t in trs.values())
    states = sum(len(t.opt.state) for t in trs.values())
    rep["unchanged"] = {"parameters_sha256_before": digest0, "parameters_sha256_after": digest1,
                        "parameters_equal": digest0 == digest1, "init_file_sha256_before": init_sha0,
                        "init_file_sha256_after": init_sha1,
                        "init_file_sha256_equal": init_sha0 == init_sha1 == d["initialization"]["model_safetensors_sha256"],
                        "optimizer_steps_attempted": refused, "optimizer_state_entries": states,
                        "no_optimizer_step": refused == 0 and states == 0}
    if not (rep["unchanged"]["parameters_equal"] and rep["unchanged"]["init_file_sha256_equal"]
            and rep["unchanged"]["no_optimizer_step"]):
        rep.update(status="FAILED_UNCHANGED_CHECK", finished_utc=utc())
        write_report(out, rep)
        raise Stop(f"the unchanged check failed: {rep['unchanged']}")
    rep.update(status="COMPLETE", finished_utc=utc())
    write_report(out, rep)
    status.mark("DIAGNOSTIC_COMPLETE")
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
    a = ap.parse_args(argv)
    #: V2-D's measured memory remedy (execution.json: expandable segments), set before CUDA initializes
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    out, work, status = Path(a.out), Path(a.work), Status(Path(a.status))
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        if a.resume:
            got = restore(Path(a.resume), out)
            status.mark(f"RESUMED_{len(got)}")
        rec = run(out, work, a.device, status, a.run_id, _deadline(a.session_deadline_utc), env=_ENV)
        status.mark("ALL_DONE" if rec.get("status") == "COMPLETE" else "RUN_FAILED")
        return 0 if rec.get("status") == "COMPLETE" else 1
    except Exception as e:                                           # noqa: BLE001
        write_json(diag_dir(out) / "error.json", {"error": repr(e), "traceback": traceback.format_exc(), "utc": utc()})
        status.mark("DRIVER_FAILED")
        status.mark("RUN_FAILED")
        return 1


#: tests only: an environment (models, trainers) the run uses instead of fetching and loading
_ENV = None

if __name__ == "__main__":
    raise SystemExit(main())
