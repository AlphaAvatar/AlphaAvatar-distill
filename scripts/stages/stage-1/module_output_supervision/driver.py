#!/usr/bin/env python3
"""MOS's coefficient diagnostic and engineering validation, on the pod (kind ``mos_diag``; design ``design.json ::
diagnostic``). Nothing here is trained on, saved as a model, uploaded or selected by outcome.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 python scripts/stages/stage-1/module_output_supervision/driver.py \\
        --run-id <id> --out <evidence dir> --work <scratch> --status <status file> [--device cuda] \\
        [--resume <secured out>] [--session-deadline-utc <UTC>]

1. **Inputs, by their bytes.** The design's own identity is setup's (its sha256 is bound by the artifact and
   re-derived from the pod's checkout); the host's available memory is read
   and below the design's minimum (``diagnostic.host_memory``) -- or unreadable -- the run refuses before any fetch; FAA's untrained Q24 init and the
   A-MIX pack are fetched from the relay and re-hashed (`relay.get`); the teacher's shard files hash to the source
   unit's lineage; every loaded student tensor equals its file. The measured inputs must be the design's registered
   ones (``diagnostic.inputs``), and the fetched pack must give the design's registered batches and worst-case pair
   under the same rule (`batch_problems`; 2026-12-26: the first attempt re-derived the whole design on the pod, which
   read the pack at its repository path before the fetch and stopped at the preflight). Every record carries this run's identity (`run_identity`: the design's sha256, the
   term's implementation -- the objective id and the sha256 of each source file that computes it -- and the measured
   inputs) and the run id that measured it.
2. **Per registered batch** (8 optimizer steps of seed 20260726's stream, the same for every pass), at the untrained
   init, with every optimizer step refused:
   * statistics without a graph and BEFORE any refusal rule: per (block, point, KD row) the teacher energy ``||t||^2``
     (float64, and separately float32 as the trainer forms it), ``||s - t||^2``, ``||s||^2``, ``<s, t>`` (float64,
     stored as float64); per term the counts of zero, non-finite and inverse-overflowing energies and of non-finite
     targets -- written (``rows/<step>.npz``, ``stats/<step>.json``) BEFORE the gradient passes start, so no later
     failure can lose them;
   * four gradient passes through `train.objective_gradient` (the trainer's own accumulation, pre-clip, only the
     weighted terms built): ``g_b`` (0.25 CE + KD), ``g_A`` (attention only), ``g_F`` (FFN only), ``g_aux`` (both),
     the point passes keeping the configured point weights; per trainable tensor the float64 inner products
     ``bb aa ff af ba bf xx bx`` and ``||g_aux - (g_A + g_F)||^2``, with ``g_b`` and ``g_A`` (then ``g_A + g_F``) staged
     in host memory, one tensor on the device at a time; summed whole, by parameter category and by block;
   * a refusal -- the term's (`hidden_state.NonFiniteHiddenState`) or the trainer's finiteness check's
     (`train.NonFiniteTrainingError`) -- is recorded for the batch with its evidence, never clamped around; a
     non-finite Gram entry is recorded by name (strict JSON: a non-finite number is written as its name); either
     makes the analysis give no coefficient.
3. **Engineering** (real AdamW steps on throwaway copies of the init, out of every record of progress): the base
   objective and the term at the engineering weight, each on the stream's first ``typical_steps`` batches and on the
   worst-case pair (the two sequences with the most KD rows) for ``worst_case_steps``: step seconds, the trainer's
   memory probes, peak allocated / reserved, the device's least free memory and the term's host buffers; an
   out-of-memory error or a non-finite refusal is that case's recorded status.
4. Every batch's record is written when it completes. ``--resume`` takes over an earlier attempt's secured evidence
   (`take_over`: the launcher's archive from `depth_merge.session.stage_resume`, or a directory; its manifest checked):
   a batch whose record, statistics and rows are intact and made under THIS run's identity is reused, any other is
   set aside and measured again; the earlier attempt's report, engineering and error records are never carried. A
   deadline stop writes ``STOPPED_DEADLINE``. The report is written at ``module_output_supervision/report.json`` AND
   at the session level ``report.json`` (the runner's teardown gate reads it).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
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

from stages.module_output_supervision import common as C  # noqa: E402

RECORD_SCHEMA = "aadistill.stage1.module_output_supervision.diag.step/v1"
FIRST_RATE_BYTES_PER_S = 20e6
RESERVE_S = 600.0
STEP_WORK_S = 240.0
ENGINEERING_WORK_S = 900.0
CATEGORIES = (("attention", (".q_proj.", ".k_proj.", ".v_proj.", ".o_proj.")),
              ("attention_norm", (".q_norm.", ".k_norm.")),
              ("ffn", (".gate_proj.", ".up_proj.", ".down_proj.")),
              ("block_norm", ("input_layernorm", "post_attention_layernorm")),
              ("final_norm", ("model.norm.",)))
ENTRIES = ("bb", "aa", "ff", "af", "ba", "bf", "xx", "bx", "x_minus_s")


class NoTraining(RuntimeError):
    """An optimizer step was attempted in a diagnostic pass."""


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
    """Strict JSON, whole or not at all: a non-finite number is written as its name (`train._strict`), so a record
    holding one is never lost to a serialization error."""
    from aadistill.training.train import _strict
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name("." + p.name + ".partial")
    tmp.write_text(json.dumps(_strict(doc), indent=1, default=str, allow_nan=False) + "\n")
    tmp.replace(p)


def diag_dir(out: Path) -> Path:
    return Path(out) / "module_output_supervision"


def records_dir(out: Path) -> Path:
    return diag_dir(out) / "records"


def write_report(out: Path, rec: dict) -> None:
    write_json(diag_dir(out) / "report.json", rec)
    write_json(Path(out) / "report.json", rec)


def design() -> dict:
    return C.read_json(C.DESIGN)


def design_sha256() -> str:
    return C.sha256_file(C.DESIGN)


#: the source files that compute the term and its diagnostic (their sha256 are the implementation's identity)
IMPLEMENTATION_FILES = ("src/aadistill/training/module_output.py", "src/aadistill/training/hidden_state.py",
                        "src/aadistill/training/train.py",
                        "scripts/stages/stage-1/module_output_supervision/driver.py")


def implementation_identity() -> dict:
    from aadistill.training import module_output as MO
    return {"objective": MO.OBJECTIVE_ID, "files_sha256": {f: C.sha256_file(REPO / f) for f in IMPLEMENTATION_FILES}}


def run_identity(inputs: dict) -> dict:
    """What every record of this run was made under: the design, the term's implementation, the measured inputs."""
    return {"design_sha256": design_sha256(), "implementation": implementation_identity(), "inputs": dict(inputs)}


def _sha(p: Path) -> str | None:
    return C.sha256_file(p) if Path(p).is_file() else None


def unit_config(weight: float | None, *, student_path: str, out_dir: str, module: bool = True) -> dict:
    """The expected plan's unit config (FAA's Q24 recipe + the term) with ``weight`` and local paths; ``module``
    False: the source unit's own config (CE + KD alone)."""
    import copy
    from stages.module_output_supervision import plans as P
    u = C.read_json(P.expected_path())["units"][0] if module else C.source_unit()
    cfg = copy.deepcopy(u["config"])
    cfg["student_path"], cfg["out_dir"] = student_path, out_dir
    cfg.pop("lineage", None)                           #: the driver checks the bytes itself (fetch, load)
    if module:
        cfg["loss"]["module_output"]["weight"] = float(weight)
    cfg["checkpoint"] = {**cfg["checkpoint"], "save_every": 0}
    cfg["intervals"] = {**cfg["intervals"], "eval_every": 0}
    return cfg


# ---- inputs ---------------------------------------------------------------------------------------------------------

def fetch(work: Path, timeout_s: float = 3600) -> dict:
    """The untrained Q24 init and the A-MIX pack from the relay, each re-hashed (`relay.get`)."""
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_modes import token_matched_phase as TM
    u = C.source_unit()
    rec = C.read_json(C.source_path("init_record"))["relay"]["init"]
    t0 = time.time()
    init_rec = {"relay": rec["relay"], "prefix": rec["prefix"], "files_sha256": rec["files_sha256"], "verified": True}
    got = R.run_online("get", {"record": init_rec, "dest": str(Path(work) / "q24_init")}, timeout_s=timeout_s)
    if not got.get("verified", True) or got.get("error"):
        raise Stop(f"the Q24 init did not arrive: {got}")
    pack = {}
    for ri in TM.stage3_relay_inputs("train_sr_mix"):
        name = Path(ri.path).name
        r = {"relay": ri.repo, "prefix": str(Path(ri.path).parent), "files_sha256": {name: ri.sha256}, "verified": True}
        g = R.run_online("get", {"record": r, "dest": str(Path(work) / "pack")}, timeout_s=timeout_s)
        if not g.get("verified", True) or g.get("error"):
            raise Stop(f"the pack's {name} did not arrive: {g}")
        pack[name] = ri.sha256
    want = u["config"]["lineage"]["data"][0]["files_sha256"]
    if {k: v for k, v in pack.items() if k in want} != want:
        raise Stop(f"the pack's files are not the source unit's: {pack} vs {want}")
    init_dir = Path(work) / "q24_init" / "init"
    sha = C.sha256_file(init_dir / "model.safetensors")
    if sha != C.source()["init_model_safetensors_sha256"]:
        raise Stop(f"the fetched init is {sha[:12]}, not the untrained Q24")
    nbytes = sum(p.stat().st_size for p in Path(work).rglob("*") if p.is_file())
    pack_got = {n: C.sha256_file(Path(work) / "pack" / n) for n in want}
    return {"init_dir": init_dir, "pack_dir": Path(work) / "pack", "seconds": time.time() - t0, "bytes": nbytes,
            "files_sha256": {"init": dict(rec["files_sha256"]), "pack": pack},
            "inputs": {"init_model_safetensors_sha256": sha, "pack_files_sha256": pack_got}}


def batch_problems(train, d: dict, cfg: dict) -> list[str]:
    """The registered batches and worst-case pair (``diagnostic.batches``, ``engineering.worst_case``) against the
    ones the loaded pack gives under the same rule (`design.registered_batches`): on the pod this replaces the
    design's re-derivation, whose other inputs (FAA's records) setup already checked by the design's sha256."""
    from aadistill.training.train import _unpack_blocks
    from stages.module_output_supervision import design as D
    ids, mask, content, _pos = _unpack_blocks(train)
    got = D.registered_batches(ids, mask, content, cfg, int(d["diagnostic"]["batches"]["n"]),
                               d["diagnostic"]["engineering"]["worst_case_rule"])
    want = d["diagnostic"]["batches"]["block_indices"]
    bad = []
    if [{k: b[k] for k in ("step", "block_indices", "kd_total")} for b in got["batches"]] != \
            [{k: b[k] for k in ("step", "block_indices", "kd_total")} for b in want]:
        bad.append("the loaded pack's batches are not the design's registered batches")
    if got["worst_case"]["block_indices"] != d["diagnostic"]["engineering"]["worst_case"]["block_indices"]:
        bad.append("the loaded pack's worst-case pair is not the design's")
    return bad


def inputs_problems(inputs: dict, d: dict | None = None) -> list[str]:
    """The measured inputs against the design's registered ones (``diagnostic.inputs``), key by key."""
    want = (d or design())["diagnostic"]["inputs"]
    return [f"input {k}: measured {str(inputs.get(k))[:80]}, registered {str(v)[:80]}"
            for k, v in want.items() if inputs.get(k) != v]


def teacher_bytes_problems() -> list[str]:
    from shared.pod.teacher_cache import local_snapshot
    lin = C.source_unit()["config"]["lineage"]["teacher"]
    snap = Path(local_snapshot(lin["model_id"], lin["revision"]))
    return [f"{n} is not the lineage's teacher shard" for n, want in sorted(lin["weights_sha256"].items())
            if not (snap / n).is_file() or C.sha256_file(snap / n) != want]


def student_identity(model, init_dir: Path) -> dict:
    """Every tensor of the file equals the loaded parameter upcast (no missing, no extra; the head tied)."""
    import torch
    from safetensors import safe_open
    sd = dict(model.named_parameters())
    diff, missing, checked = [], [], 0
    with safe_open(str(Path(init_dir) / "model.safetensors"), framework="pt") as f:
        keys = list(f.keys())
        for k in keys:
            n = k if k in sd else (f"model.{k}" if f"model.{k}" in sd else None)
            if n is None:
                missing.append(k)
                continue
            if not torch.equal(sd[n].detach().cpu(), f.get_tensor(k).to(sd[n].dtype)):
                diff.append(n)
            checked += 1
    have = {k.removeprefix("model.") for k in keys}
    extra = sorted(n for n in sd if n.removeprefix("model.") not in have and n != "lm_head.weight")
    tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    if diff or missing or extra or not tied:
        raise Stop(f"the loaded student is not its file: diff {diff[:4]} missing {missing[:4]} extra {extra[:4]} "
                   f"tied {tied}")
    return {"tensors_checked": checked, "equal": checked, "tied_head": tied}


def load_student(init_dir: Path):
    import torch
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(str(init_dir), dtype=torch.float32)


def load(work: Path, device: str, fetched: dict) -> SimpleNamespace:
    from aadistill.data.ladder import ladder_blocks
    from aadistill.infrastructure.env import set_determinism
    from aadistill.models.teacher import load_teacher
    from aadistill.training.train import Trainer
    bad = teacher_bytes_problems()
    if bad:
        raise Stop("; ".join(bad))
    u = C.source_unit()
    inputs = {**fetched["inputs"], "teacher_weights_sha256": dict(u["config"]["lineage"]["teacher"]["weights_sha256"])}
    bad = inputs_problems(inputs)
    if bad:
        raise Stop("; ".join(bad))
    set_determinism(int(u["config"]["seed"]))
    student = load_student(fetched["init_dir"])
    ident = student_identity(student, fetched["init_dir"])
    t = u["config"]["teacher"]
    teacher, _tok, t_ident = load_teacher(t["model_id"], t["revision"], dtype=t["dtype"], device="cpu")
    train, _val, _stats = ladder_blocks(fetched["pack_dir"], u["config"]["rung"], n_val=u["config"].get("val_blocks", 16))
    w = float(design()["diagnostic"]["engineering"]["weight"])
    cfg = unit_config(w, student_path=str(fetched["init_dir"]), out_dir=str(Path(work) / "trainer" / "diag"))
    tr = Trainer(cfg, student, train, None, teacher=teacher, device=device)
    guard(tr)
    return SimpleNamespace(student=student, teacher=teacher, train=train, init_dir=fetched["init_dir"], trainer=tr,
                           identity={"student": ident, "teacher": t_ident}, make_trainer=Trainer, inputs=inputs,
                           init_sha256=fetched["inputs"]["init_model_safetensors_sha256"])


def guard(tr) -> None:
    def refuse(*_a, **_k):
        tr._refused_steps = getattr(tr, "_refused_steps", 0) + 1
        raise NoTraining("the MOS diagnostic passes take no optimizer step")
    tr.opt.step = refuse


# ---- measurement ---------------------------------------------------------------------------------------------------

def named_trainable(tr) -> list[tuple[str, object]]:
    return [(n, p) for n, p in tr.student.named_parameters() if p.requires_grad]


def fingerprint(model, chunk: int = 1 << 24) -> str:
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
    import torch
    h = hashlib.sha256()
    with torch.no_grad():
        for n, p in model.named_parameters():
            h.update(n.encode())
            h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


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


def _empty_cache(device) -> None:
    import torch
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()


def _batch(tr, step: int):
    from aadistill.training.train import prediction_mask, stream_block_indices
    c = tr.cfg
    bps, micro = c["batch"]["blocks_per_step"], c["batch"]["micro_blocks"]
    idxs = stream_block_indices(tr.train_ids.shape[0], c["seed"], step * bps, bps)
    ids, mask = tr.train_ids[idxs], tr.train_mask[idxs]
    content = None if tr.train_content is None else tr.train_content[idxs]
    kd_total = int(prediction_mask(mask, c["loss"]["kd_scope"], content, input_ids=ids, think_ids=tr.think_ids).sum())
    parts = []
    for i in range(0, bps, micro):
        def part(x):
            return None if x is None else x[i:i + micro].to(tr.device)
        mi, mm, mc, _mp = tr._truncated(part(ids), part(mask), part(content), None)
        parts.append((mi, mm, mc))
    return [int(i) for i in idxs], kd_total, parts


def stats_pass(tr, step: int) -> dict:
    """Per (block, point, KD row) of the batch, without a graph and before any refusal rule: the teacher energy
    ``e64`` (float64) and ``e32`` (float32, as the trainer forms it), ``||s - t||^2``, ``||s||^2``, ``<s, t>``
    (float64), each kept in the dtype it is computed in; per term the counts of non-finite targets, zero /
    non-finite energies and overflowing float32 inverses."""
    import numpy as np
    import torch
    from aadistill.training import hidden_state as HS
    from aadistill.training.train import prediction_mask
    lay = tr.module_layout
    terms = lay.terms
    cols = {k: [] for k in ("e64", "e32", "err", "s2", "dot")}
    counts = {f"{l}:{p}": {"nonfinite_target": 0, "zero_energy": 0, "nonfinite_energy": 0, "inverse_overflow": 0}
              for l, p in terms}
    _idx, _kd, parts = _batch(tr, step)
    tr.student.eval()
    with torch.no_grad(), tr._autocast():
        for ids, mask, content in parts:
            kd = prediction_mask(mask, tr.cfg["loss"]["kd_scope"], content, input_ids=ids,
                                 think_ids=tr.think_ids).bool()
            rows = HS.flat_rows(kd)
            got_t, handles = {}, []
            for l in lay.layers:
                for p in lay.points:
                    def hook(_m, _a, out, key=(l, p)):
                        got_t[key] = out.detach().reshape(-1, out.shape[-1]).index_select(0, rows)
                    handles.append(lay.teacher[l][p].register_forward_hook(hook))
            try:
                tr.teacher.get_decoder()(input_ids=ids, use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            per = {k: {} for k in cols}
            handles = []
            for l in lay.layers:
                for p in lay.points:
                    def hook_s(_m, _a, out, key=(l, p)):
                        s = out.detach().reshape(-1, out.shape[-1]).index_select(0, rows).double()
                        t = got_t[key]
                        td = t.double()
                        e32 = (t.float() ** 2).sum(-1)
                        c = counts[f"{key[0]}:{key[1]}"]
                        c["nonfinite_target"] += int((~torch.isfinite(t)).any(-1).sum())
                        c["zero_energy"] += int((e32 == 0).sum())
                        c["nonfinite_energy"] += int((~torch.isfinite(e32)).sum())
                        c["inverse_overflow"] += int(((e32 > 0) & torch.isinf(1.0 / e32)).sum())
                        per["e64"][key] = (td * td).sum(-1)
                        per["e32"][key] = e32
                        per["err"][key] = ((s - td) ** 2).sum(-1)
                        per["s2"][key] = (s * s).sum(-1)
                        per["dot"][key] = (s * td).sum(-1)
                        got_t.pop(key)
                    handles.append(lay.student[l][p].register_forward_hook(hook_s))
            try:
                tr.student.get_decoder()(input_ids=ids, use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            for k in cols:
                cols[k].append(torch.stack([per[k][t] for t in terms]).cpu().numpy())
    tr.student.train()
    out = {k: np.concatenate(v, axis=1) for k, v in cols.items()}
    out["counts"] = counts
    return out


def _cat(name: str) -> str:
    return next((c for c, keys in CATEGORIES if any(k in name for k in keys)), "other")


def _block(name: str) -> str:
    m = re.search(r"\.layers\.(\d+)\.", name)
    return m.group(1) if m else "none"


def gradient_passes(tr, step: int, device) -> dict:
    """g_b, g_A, g_F, g_aux through `objective_gradient` (module docstring, 2); the Gram entries per tensor."""
    import torch
    from aadistill.training.train import objective_gradient
    named = named_trainable(tr)
    gram = {n: dict.fromkeys(ENTRIES, 0.0) for n, _ in named}
    host_b, host_a = {}, {}
    passes = {}
    plan = (("base", (0.25, 1.0, 0.0, 0.0), None), ("attention", (0.0, 0.0, 0.0, 1.0), ("attention",)),
            ("ffn", (0.0, 0.0, 0.0, 1.0), ("ffn",)), ("aux", (0.0, 0.0, 0.0, 1.0), None))
    for key, w, pts in plan:
        _sync(device)
        _reset_peak(device)
        t0 = time.time()
        acc = objective_gradient(tr, step, w, build_unweighted=False, module_points=pts)
        _sync(device)
        dt = time.time() - t0
        with torch.no_grad():
            for n, p in named:
                g = None if p.grad is None else p.grad.detach()
                e = gram[n]
                gd = None if g is None else g.double()
                if key == "base":
                    e["bb"] = 0.0 if gd is None else float((gd * gd).sum())
                    host_b[n] = None if g is None else g.to("cpu", copy=True)
                    continue
                b = None if host_b[n] is None else host_b[n].to(p.device).double()
                if key == "attention":
                    e["aa"] = 0.0 if gd is None else float((gd * gd).sum())
                    e["ba"] = 0.0 if gd is None or b is None else float((gd * b).sum())
                    host_a[n] = None if g is None else g.to("cpu", copy=True)
                elif key == "ffn":
                    a = None if host_a[n] is None else host_a[n].to(p.device).double()
                    e["ff"] = 0.0 if gd is None else float((gd * gd).sum())
                    e["bf"] = 0.0 if gd is None or b is None else float((gd * b).sum())
                    e["af"] = 0.0 if gd is None or a is None else float((gd * a).sum())
                    if g is not None:            #: the host slot now holds g_A + g_F (S), for the linearity check
                        host_a[n] = (g.to("cpu", copy=True) if host_a[n] is None
                                     else host_a[n].add_(g.to("cpu")))
                else:
                    sv = None if host_a[n] is None else host_a[n].to(p.device).double()
                    e["xx"] = 0.0 if gd is None else float((gd * gd).sum())
                    e["bx"] = 0.0 if gd is None or b is None else float((gd * b).sum())
                    diff = (gd if gd is not None else 0.0) - (sv if sv is not None else 0.0)
                    e["x_minus_s"] = float((diff * diff).sum()) if torch.is_tensor(diff) else 0.0
        mod = acc.get("module_by_term") or {}
        passes[key] = {"seconds": dt, "memory": _mem(device), "ce_sum": acc["ce"], "kd_sum": acc["kd"],
                       "ce_total": acc["ce_total"], "kd_total": acc["kd_total"],
                       "module_sum": acc["module"], "module_total": acc["module_total"],
                       "module_points": acc["module_points"],
                       "module_by_term": {f"{l}:{p}": v for (l, p), v in sorted(mod.items())}}
        tr.opt.zero_grad(set_to_none=True)
    host_b.clear()
    host_a.clear()
    whole = dict.fromkeys(ENTRIES, 0.0)
    by_cat, by_block = {}, {}
    for n, e in gram.items():
        for k in ENTRIES:
            whole[k] += e[k]
            by_cat.setdefault(_cat(n), dict.fromkeys(ENTRIES, 0.0))[k] += e[k]
            by_block.setdefault(_block(n), dict.fromkeys(ENTRIES, 0.0))[k] += e[k]
    nonfinite = sorted(n for n, e in gram.items() if not all(math.isfinite(v) for v in e.values()))
    return {"passes": passes, "gram": {"whole": whole, "by_category": by_cat, "by_block": by_block},
            "nonfinite_tensors": nonfinite}


def engineering(env, work: Path, out: Path, device, ident: dict, run_id: str) -> dict:
    """Real AdamW steps on throwaway copies (module docstring, 3): the base objective and the term, typical and
    worst-case batches; an out-of-memory error or a non-finite refusal is the case's recorded status."""
    import torch
    from aadistill.training import hidden_state as HS
    from aadistill.training.train import MEMORY_PROBE_ENV, NonFiniteTrainingError, _unpack_blocks
    d = design()["diagnostic"]["engineering"]
    w = float(d["weight"])
    ids, mask, content, _pos = _unpack_blocks(env.train)
    worst = [int(i) for i in d["worst_case"]["block_indices"]]
    worst_blocks = tuple(x[worst] for x in (ids, mask, content) if x is not None)
    cases = (("base_typical", False, env.train, int(d["typical_steps"])),
             ("module_typical", True, env.train, int(d["typical_steps"])),
             ("base_worst", False, worst_blocks, int(d["worst_case_steps"])),
             ("module_worst", True, worst_blocks, int(d["worst_case_steps"])))
    res = {"schema": "aadistill.stage1.module_output_supervision.diag.engineering/v1", "run_id": run_id,
           "identity": ident, "weight": w, "weight_role": d["weight_role"], "worst_case": d["worst_case"],
           "cases": {}}
    old = os.environ.get(MEMORY_PROBE_ENV)
    for name, module, blocks, n in cases:
        student = env.make_student() if hasattr(env, "make_student") else load_student(env.init_dir)
        odir = Path(work) / "engineering" / name
        if odir.exists():
            shutil.rmtree(odir)
        cfg = unit_config(w, student_path=str(env.init_dir), out_dir=str(odir), module=module)
        os.environ[MEMORY_PROBE_ENV] = str(n)
        _sync(device)
        _reset_peak(device)
        tr = env.make_trainer(cfg, student, blocks, None, teacher=env.teacher, device=device)
        steps = []
        try:
            for _ in range(n):
                t0 = time.time()
                m = tr.step_once()
                _sync(device)
                steps.append({"seconds": time.time() - t0, "kd_positions": m["kd_positions"],
                              "grad_norm": m["grad_norm"], "module": m.get("module"), "loss": m["loss"]})
            mem = _mem(device)
            peak = ({"peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
                     "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2 ** 30, 3)}
                    if str(device).startswith("cuda") else {})
            host = tr.module_buffers.bytes() if tr.module_buffers is not None else 0
            res["cases"][name] = {"steps": steps, "memory_after": mem, **peak, "module_host_buffer_bytes": host,
                                  "status": "OK"}
        except torch.cuda.OutOfMemoryError as exc:
            res["cases"][name] = {"steps": steps, "status": "OUT_OF_MEMORY", "error": str(exc)[:2000]}
        except (NonFiniteTrainingError, HS.NonFiniteHiddenState) as exc:
            res["cases"][name] = {"steps": steps, "status": "NONFINITE_REFUSED", "error": str(exc)[:2000],
                                  "evidence": getattr(exc, "evidence", None)}
        finally:
            log = odir / "train_log.jsonl"
            if log.is_file():
                (diag_dir(out) / "engineering").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(log, diag_dir(out) / "engineering" / f"{name}.jsonl")
            del tr, student
            gc.collect()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    if old is None:
        os.environ.pop(MEMORY_PROBE_ENV, None)
    else:
        os.environ[MEMORY_PROBE_ENV] = old
    return res


# ---- the run ---------------------------------------------------------------------------------------------------------

ATTEMPT_FILES = ("report.json", "module_output_supervision/report.json", "module_output_supervision/engineering.json",
                 "module_output_supervision/error.json", "module_output_supervision/restored.json")
ATTEMPT_DIRS = ("module_output_supervision/engineering/",)


def stats_path(out: Path, step: int) -> Path:
    return diag_dir(out) / "stats" / f"step_{step:05d}.json"


def rows_path(out: Path, step: int) -> Path:
    return diag_dir(out) / "rows" / f"step_{step:05d}.npz"


def step_problems(out: Path, step: int, d: dict, ident: dict) -> list[str]:
    """Why batch ``step``'s secured record cannot be reused by THIS run (empty when it can): the record, its
    statistics and its rows present, their sha256 the ones the record binds, made under this run's identity
    (design, implementation, inputs) on the design's batch."""
    rp = records_dir(out) / f"step_{step:05d}.json"
    if not rp.is_file():
        return ["no record"]
    try:
        rec = C.read_json(rp)
    except ValueError as exc:
        return [f"an unreadable record ({exc})"]
    bad = []
    if rec.get("schema") != RECORD_SCHEMA or rec.get("step") != step:
        bad.append("another record")
    if rec.get("identity") != ident:
        diff = sorted(k for k in set(ident) | set(rec.get("identity") or {})
                      if (rec.get("identity") or {}).get(k) != ident.get(k))
        bad.append(f"made under another identity ({diff})")
    want = next(b["block_indices"] for b in d["diagnostic"]["batches"]["block_indices"] if b["step"] == step)
    if (rec.get("batch") or {}).get("block_indices") != want:
        bad.append("another batch")
    for key, path in (("stats", stats_path(out, step)), ("rows", rows_path(out, step))):
        if (rec.get(key) or {}).get("sha256") != _sha(path):
            bad.append(f"its {key} file is missing or not the bytes it binds")
    return bad


def set_aside(p: Path, why: str) -> None:
    p = Path(p)
    if p.is_file():
        dest = p.with_name(f"{p.name}.superseded_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
        os.replace(p, dest)
        write_json(dest.with_name(dest.name + ".why.json"), {"why": why, "utc": utc()})


def resume_root(resume: Path) -> Path:
    """The earlier attempt's ``out``: the launcher's archive (a gzip tar rooted at the earlier ``store/out``), that
    directory, or the session directory holding it (``<scr>/store/out``)."""
    resume = Path(resume)
    if resume.is_dir() and not (resume / "module_output_supervision").is_dir() and \
            (resume / "store" / "out" / "module_output_supervision").is_dir():
        return resume / "store" / "out"
    return resume


def manifest_problems(out: Path) -> list[str]:
    """The archive's manifest (`depth_merge.session.resume_manifest`), when it has one: the diagnostic's kind, no arm,
    no plan, every file it names (an attempt's own files excepted) taken over and re-hashed to it."""
    from stages.depth_merge import train_driver as TDR
    m = Path(out) / "resume_manifest.json"
    if not m.is_file():
        return []
    doc = json.loads(m.read_text())
    kind = C.kinds()["diag"]
    bad = []
    if doc.get("kind") != kind:
        bad.append(f"the archive is {doc.get('kind')!r}'s evidence, not {kind}'s")
    if doc.get("arm") is not None or doc.get("plan"):
        bad.append("the archive binds an arm or a training plan; the diagnostic's binds neither")
    if bad:
        return bad
    files = {k: v for k, v in (doc.get("files_sha256") or {}).items()
             if k not in ATTEMPT_FILES and not k.startswith(ATTEMPT_DIRS)}
    missing = sorted(k for k in files if not (Path(out) / k).is_file())
    if missing:
        bad.append(f"named by the manifest, not taken over: {missing[:5]}")
    return bad + TDR.resume_manifest_problems(out, "module_output_supervision", Path(os.devnull))


RESTORED_SCHEMA = "aadistill.stage1.module_output_supervision.diag.restored/v1"


def inherited_chain(out: Path, taken: list[str], manifest: dict | None) -> list[str]:
    """The runs an earlier attempt's records may come from, read from that attempt's OWN files before they are left
    behind -- never from the run ids batch records happen to carry:

    * the archive's source run (its manifest, `depth_merge.session.resume_manifest`);
    * the earlier attempt's report, when it wrote one: its run and the runs it took over;
    * the earlier attempt's takeover record (``restored.json``), which it wrote BEFORE measuring anything, so it
      survives an attempt that failed without a report: its run and the runs it took over. It is verified first: its
      schema, a takeover that passed its own checks, a list of run names, and -- in an archive with a manifest -- the
      bytes the manifest names and the run the manifest names as the archive's source. Anything else refuses."""
    chain: list[str] = []
    src = (manifest or {}).get("source_run")
    if src:
        chain.append(src)
    rp = diag_dir(out) / "report.json"
    if "module_output_supervision/report.json" in taken:
        try:
            rep = C.read_json(rp)
        except ValueError as exc:
            raise Stop(f"the earlier attempt's report is unreadable ({exc})") from exc
        chain += [x for x in [rep.get("run_id"), *((rep.get("restored") or {}).get("source_runs") or [])] if x]
    sp = diag_dir(out) / "restored.json"
    if "module_output_supervision/restored.json" in taken:
        try:
            doc = C.read_json(sp)
        except ValueError as exc:
            raise Stop(f"the earlier attempt's takeover record is unreadable ({exc})") from exc
        runs = doc.get("source_runs")
        bad = []
        if doc.get("schema") != RESTORED_SCHEMA:
            bad.append("not a takeover record of this driver")
        if (doc.get("manifest") or {}).get("problems"):
            bad.append("the earlier attempt's own takeover was refused")
        if not doc.get("run_id") or not isinstance(runs, list) or not all(isinstance(x, str) and x for x in runs):
            bad.append("it names no run or no list of runs")
        if manifest is not None:
            want = (manifest.get("files_sha256") or {}).get("module_output_supervision/restored.json")
            if want != C.sha256_file(sp):
                bad.append("its bytes are not the ones the archive's manifest names")
            if src and doc.get("run_id") != src:
                bad.append(f"it is {doc.get('run_id')!r}'s, the archive is {src!r}'s")
        if bad:
            raise Stop(f"the earlier attempt's takeover record does not stand: {bad}")
        chain += [doc["run_id"], *runs]
    return list(dict.fromkeys(chain))


def take_over(resume: Path, out: Path, run_id: str | None = None) -> dict:
    """An earlier attempt's secured evidence into this attempt's ``out`` at the same relative paths
    (`teacher_parent_initialization.train_driver.take_over`: an archive or a directory, never over a file, never a
    live stream); the attempt's own files (`ATTEMPT_FILES`, `ATTEMPT_DIRS`) are left behind once the runs they name
    are inherited (`inherited_chain`); the manifest is checked. A missing source, an unreadable archive, a failed
    manifest or an unverifiable takeover record is refused, never read as nothing to resume. The takeover record
    (``restored.json``, with this attempt's ``run_id``) is written before any measurement. Which batch records are
    reused is `run`'s (`step_problems`)."""
    import tarfile
    from stages.teacher_parent_initialization import train_driver as TD
    resume, out = Path(resume), Path(out)
    if not resume.exists():
        raise Stop(f"--resume {resume}: no such archive or directory")
    if resume.is_file():
        try:
            ok = tarfile.is_tarfile(resume)
            if ok:
                with tarfile.open(resume) as t:
                    t.getmembers()
        except (tarfile.TarError, OSError, EOFError) as exc:
            raise Stop(f"--resume {resume}: an unreadable archive ({exc})") from exc
        if not ok:
            raise Stop(f"--resume {resume}: not an archive")

    def files() -> set[str]:
        return {q.relative_to(out).as_posix() for q in out.rglob("*") if q.is_file()}
    before = files()
    got = TD.take_over(resume_root(resume), out)
    taken = sorted(files() - before)
    m = out / "resume_manifest.json"
    manifest = C.read_json(m) if m.is_file() and "resume_manifest.json" in taken else None
    chain = inherited_chain(out, taken, manifest)
    left = [r for r in taken if r in ATTEMPT_FILES or r.startswith(ATTEMPT_DIRS)]
    for r in left:
        (out / r).unlink()
    taken = [r for r in taken if r not in left]
    bad = manifest_problems(out)
    doc = {"schema": RESTORED_SCHEMA, "run_id": run_id, "from": str(resume),
           "archive_sha256": C.sha256_file(resume) if resume.is_file() else None, "root": got.get("from"),
           "source_run": (manifest or {}).get("source_run") or (chain[0] if chain else None), "source_runs": chain,
           "taken": taken, "left_behind": left, "manifest": {"present": manifest is not None, "problems": bad},
           "utc": utc()}
    write_json(diag_dir(out) / "restored.json", doc)
    if bad:
        raise Stop(f"the resume archive is not this diagnostic's evidence: {bad}")
    return doc


def _deadline(s: str | None) -> float | None:
    if not s:
        return None
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def host_memory_gib() -> float | None:
    """MemAvailable from ``/proc/meminfo`` in GiB; None when it cannot be read (the caller refuses then)."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2 ** 20
    except (OSError, ValueError, IndexError):
        return None
    return None


def host_memory_problems(mem: float | None, d: dict | None = None) -> list[str]:
    """The host gate (``diagnostic.host_memory.min_available_gib``: two staged fp32 gradients, the term's pinned
    buffers and the models' host copies while they load), read on the pod itself: refused below it AND when the
    reading fails (an unread gate is never a passed one)."""
    need = float((d or design())["diagnostic"]["host_memory"]["min_available_gib"])
    if mem is None:
        return [f"the host's available memory could not be read (/proc/meminfo :: MemAvailable): refused, never "
                f"taken as the {need} GiB gate passed"]
    return [] if mem >= need else [f"the host has {mem:.1f} GiB available; the passes need {need} GiB"]


def run(out: Path, work: Path, device: str, status: Status, run_id: str, deadline: float | None, *,
        clock=time.time, env=None, restored: dict | None = None) -> dict:
    import numpy as np
    from aadistill.training import hidden_state as HS
    from aadistill.training.train import NonFiniteTrainingError
    d = design()
    #: the design's identity is setup's to check (its sha256 is bound by the artifact and re-derived on the pod); the
    #: driver checks what only it holds -- the fetched inputs and the batches the fetched pack gives (after the load)
    status.mark("PREFLIGHT_OK")
    steps = list(d["diagnostic"]["batches"]["steps"])
    rep = {"schema": "aadistill.stage1.module_output_supervision.diag.report/v1", "run_id": run_id,
           "design_sha256": design_sha256(), "started_utc": utc(), "steps": {}, "status": "RUNNING",
           "restored": restored}

    def left() -> float:
        return math.inf if deadline is None else deadline - clock()

    def stop(why: str) -> dict:
        rep.update(status="STOPPED_DEADLINE", why=why, stopped_utc=utc())
        write_report(out, rep)
        status.mark("STOPPED_DEADLINE")
        return rep

    if env is None:
        mem = host_memory_gib()
        rep["host_memory_available_gib"] = mem
        bad = host_memory_problems(mem, d)
        if bad:
            rep.update(status="REFUSED_HOST_MEMORY", why=bad[0], stopped_utc=utc())
            write_report(out, rep)
            raise Stop(bad[0])
        if left() < RESERVE_S + 4.4e9 / FIRST_RATE_BYTES_PER_S + STEP_WORK_S:
            return stop("no room for the fetch and one batch before the reserve")
        fetched = fetch(work)
        status.mark("FETCHED")
        env = load(work, device, fetched)
        rep["fetch"] = {k: v for k, v in fetched.items() if k in ("seconds", "bytes", "files_sha256")}
    status.mark("LOADED")
    ident = run_identity(env.inputs)
    bad = inputs_problems(env.inputs, d) + batch_problems(env.train, d, env.trainer.cfg)
    if bad:
        raise Stop("; ".join(bad))
    rep["identity"] = ident
    rep["loaded"] = env.identity
    rep["allocator"] = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    tr = env.trainer
    digest0 = full_digest(env.student)
    init_file = Path(env.init_dir) / "model.safetensors"
    init_sha0 = C.sha256_file(init_file)
    per_step_s, measured = STEP_WORK_S, []
    for s in steps:
        rec_p = records_dir(out) / f"step_{s:05d}.json"
        why = step_problems(out, s, d, ident)
        if not why:
            rep["steps"][str(s)] = "RESTORED"
            continue
        for q in (rec_p, stats_path(out, s), rows_path(out, s)):
            if q.is_file():
                set_aside(q, f"batch {s} not reusable by run {run_id}: {why}")
        if left() < RESERVE_S + per_step_s + ENGINEERING_WORK_S:
            return stop(f"no room for batch {s} ({per_step_s:.0f} s) and the engineering steps before the reserve")
        t0 = clock()
        fp0 = fingerprint(env.student)
        st = stats_pass(tr, s)
        idx, kd_total, _parts = _batch(tr, s)
        #: the statistics leave the process first: nothing the gradient passes do can lose them
        rows_path(out, s).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(rows_path(out, s), **{k: v for k, v in st.items() if k != "counts"})
        stats = {"schema": RECORD_SCHEMA.replace(".step/", ".stats/"), "step": s, "run_id": run_id,
                 "identity": ident, "block_indices": idx, "kd_total": kd_total,
                 "terms": [f"{l}:{p}" for l, p in tr.module_layout.terms], "counts": st["counts"],
                 "rows": {"file": rows_path(out, s).relative_to(diag_dir(out)).as_posix(),
                          "sha256": C.sha256_file(rows_path(out, s)), "recorded": int(st["e64"].shape[1])},
                 "utc": utc()}
        write_json(stats_path(out, s), stats)
        status.mark(f"STATS_DONE:{s}")
        refused = None
        try:
            g = gradient_passes(tr, s, device)
        except (HS.NonFiniteHiddenState, NonFiniteTrainingError) as exc:   #: recorded, never clamped around
            g = None
            refused = {"type": type(exc).__name__, "message": str(exc)[:2000],
                       "layers": getattr(exc, "layers", None), "evidence": getattr(exc, "evidence", None)}
            tr.opt.zero_grad(set_to_none=True)
            tr._release_module()
        fp1 = fingerprint(env.student)
        rec = {"schema": RECORD_SCHEMA, "step": s, "run_id": run_id, "identity": ident,
               "design_sha256": ident["design_sha256"],
               "batch": {"block_indices": idx, "kd_total": kd_total, "rows_recorded": int(st["e64"].shape[1]),
                         "ce_total": int(tr.train_mask[idx][:, 1:].sum())},
               "terms": stats["terms"], "counts": st["counts"],
               "stats": {"file": stats_path(out, s).relative_to(diag_dir(out)).as_posix(),
                         "sha256": C.sha256_file(stats_path(out, s))},
               "rows": stats["rows"], "refused": refused, **(g or {}),
               "unchanged": {"fingerprint_before": fp0, "fingerprint_after": fp1, "equal": fp0 == fp1},
               "seconds": clock() - t0, "utc": utc()}
        if fp0 != fp1:
            raise Stop(f"the parameters moved during batch {s}")
        write_json(rec_p, rec)
        measured.append(rec["seconds"])
        per_step_s = max(measured)
        rep["steps"][str(s)] = ("REFUSED" if refused else
                                "NONFINITE_GRADIENT" if (g or {}).get("nonfinite_tensors") else "MEASURED")
        status.mark(f"STEP_DONE:{s}")
    digest1 = full_digest(env.student)
    refused_steps = getattr(tr, "_refused_steps", 0)
    rep["unchanged"] = {"parameters_sha256_before": digest0, "parameters_sha256_after": digest1,
                        "parameters_equal": digest0 == digest1, "init_file_sha256_before": init_sha0,
                        "init_file_sha256_after": C.sha256_file(init_file),
                        "optimizer_steps_attempted": refused_steps, "optimizer_state_entries": len(tr.opt.state)}
    rep["unchanged"]["no_optimizer_step"] = refused_steps == 0 and not tr.opt.state
    want = getattr(env, "init_sha256", None) or C.source()["init_model_safetensors_sha256"]
    rep["unchanged"]["init_file_equal"] = init_sha0 == rep["unchanged"]["init_file_sha256_after"] == want
    if not (rep["unchanged"]["parameters_equal"] and rep["unchanged"]["no_optimizer_step"]
            and rep["unchanged"]["init_file_equal"]):
        rep.update(status="FAILED_UNCHANGED_CHECK", finished_utc=utc())
        write_report(out, rep)
        raise Stop(f"the unchanged check failed: {rep['unchanged']}")
    status.mark("DIAGNOSTIC_DONE")
    #: the diagnostic's student (and its gradients) leave the device: each engineering case loads its own copy
    env.trainer = env.student = tr = None
    gc.collect()
    _empty_cache(device)
    if left() < RESERVE_S + ENGINEERING_WORK_S:
        return stop("no room for the engineering steps before the reserve")
    eng = engineering(env, work, out, device, ident, run_id)
    write_json(diag_dir(out) / "engineering.json", eng)
    status.mark("ENGINEERING_DONE")
    rep.update(status="COMPLETE", finished_utc=utc(),
               engineering={k: v.get("status") for k, v in eng["cases"].items()},
               engineering_sha256=C.sha256_file(diag_dir(out) / "engineering.json"))
    write_report(out, rep)
    status.mark("MOS_DIAG_COMPLETE")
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
    #: Q24's own setting (execution.json): expandable segments, set before CUDA initializes
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    out, work, status = Path(a.out), Path(a.work), Status(Path(a.status))
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        restored = None
        if a.resume:
            restored = take_over(Path(a.resume), out, a.run_id)
            status.mark(f"TAKEN_OVER_{len(restored['taken'])}")
        rec = run(out, work, a.device, status, a.run_id, _deadline(a.session_deadline_utc), env=_ENV,
                  restored=restored)
        status.mark("ALL_DONE" if rec.get("status") == "COMPLETE" else "RUN_FAILED")
        return 0 if rec.get("status") == "COMPLETE" else 1
    except Exception as e:                                           # noqa: BLE001
        write_json(diag_dir(out) / "error.json", {"error": repr(e), "traceback": traceback.format_exc(), "utc": utc()})
        status.mark("DRIVER_FAILED")
        status.mark("RUN_FAILED")
        return 1


#: tests only: an environment (models, trainer) the run uses instead of fetching and loading
_ENV = None

if __name__ == "__main__":
    raise SystemExit(main())
