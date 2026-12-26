#!/usr/bin/env python3
"""MOS's coefficient diagnostic and engineering validation, on the pod (kind ``mos_diag``; design ``design.json ::
diagnostic``). Nothing here is trained on, saved as a model, uploaded or selected by outcome.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 python scripts/stages/stage-1/module_output_supervision/driver.py \\
        --run-id <id> --out <evidence dir> --work <scratch> --status <status file> [--device cuda] \\
        [--resume <secured out>] [--session-deadline-utc <UTC>]

1. **Inputs, by their bytes.** The design re-derives (`design.design_problems`); FAA's untrained Q24 init and the
   A-MIX pack are fetched from the relay and re-hashed (`relay.get`); the teacher's shard files hash to the source
   unit's lineage; every loaded student tensor equals its file.
2. **Per registered batch** (8 optimizer steps of seed 20260726's stream, the same for every pass), at the untrained
   init, with every optimizer step refused:
   * statistics without a graph and BEFORE any refusal rule: per (block, point, KD row) the teacher energy ``||t||^2``
     (float64, and float32 as the trainer forms it), ``||s - t||^2``, ``||s||^2``, ``<s, t>``; per term the counts of
     zero, non-finite and inverse-overflowing energies and of non-finite targets (``rows/<step>.npz``);
   * four gradient passes through `train.objective_gradient` (the trainer's own accumulation, pre-clip, only the
     weighted terms built): ``g_b`` (0.25 CE + KD), ``g_A`` (attention only), ``g_F`` (FFN only), ``g_aux`` (both),
     the point passes keeping the configured point weights; per trainable tensor the float64 inner products
     ``bb aa ff af ba bf xx bx`` and ``||g_aux - (g_A + g_F)||^2``, with ``g_b`` and ``g_A`` (then ``g_A + g_F``) staged
     in host memory, one tensor on the device at a time; summed whole, by parameter category and by block;
   * a refusal of the term (`hidden_state.NonFiniteHiddenState`) is recorded for the batch, never clamped around.
3. **Engineering** (real AdamW steps on throwaway copies of the init, out of every record of progress): the base
   objective and the term at the engineering weight, each on the stream's first ``typical_steps`` batches and on the
   worst-case pair (the two sequences with the most KD rows) for ``worst_case_steps``: step seconds, the trainer's
   memory probes, peak allocated / reserved, the device's least free memory and the term's host buffers.
4. Every batch's record is written when it completes (a resume restores them and measures only the rest); a deadline
   stop writes ``STOPPED_DEADLINE``. The report is written at ``module_output_supervision/report.json`` AND at the
   session level ``report.json`` (the runner's teardown gate reads it).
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
#: host memory the passes stage (two fp32 gradient copies) and the term's pinned buffers need, with room
HOST_NEED_GIB = 32.0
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
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name("." + p.name + ".partial")
    tmp.write_text(json.dumps(doc, indent=1, default=str, allow_nan=False) + "\n")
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
    return {"init_dir": init_dir, "pack_dir": Path(work) / "pack", "seconds": time.time() - t0, "bytes": nbytes,
            "files_sha256": {"init": dict(rec["files_sha256"]), "pack": pack}}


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
                           identity={"student": ident, "teacher": t_ident}, make_trainer=Trainer)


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
    (float64; float32 as the trainer forms it), ``||s - t||^2``, ``||s||^2``, ``<s, t>`` (float64); per term the
    counts of non-finite targets, zero / non-finite energies and overflowing float32 inverses."""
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
                        per["e32"][key] = e32.double()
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
                cols[k].append(torch.stack([per[k][t] for t in terms]).float().cpu().numpy())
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


def engineering(env, work: Path, out: Path, device) -> dict:
    """Real AdamW steps on throwaway copies (module docstring, 3): the base objective and the term, typical and
    worst-case batches."""
    import torch
    from aadistill.training.train import MEMORY_PROBE_ENV, _unpack_blocks
    d = design()["diagnostic"]["engineering"]
    w = float(d["weight"])
    ids, mask, content, _pos = _unpack_blocks(env.train)
    worst = [int(i) for i in d["worst_case"]["block_indices"]]
    worst_blocks = tuple(x[worst] for x in (ids, mask, content) if x is not None)
    cases = (("base_typical", False, env.train, int(d["typical_steps"])),
             ("module_typical", True, env.train, int(d["typical_steps"])),
             ("base_worst", False, worst_blocks, int(d["worst_case_steps"])),
             ("module_worst", True, worst_blocks, int(d["worst_case_steps"])))
    res = {"weight": w, "weight_role": d["weight_role"], "worst_case": d["worst_case"], "cases": {}}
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

def step_problems(rec: dict | None, step: int, d: dict) -> list[str]:
    if not isinstance(rec, dict):
        return ["no record"]
    bad = []
    if rec.get("schema") != RECORD_SCHEMA or rec.get("step") != step:
        bad.append("another record")
    if rec.get("design_sha256") != C.sha256_file(C.DESIGN):
        bad.append("written under another design")
    want = next(b["block_indices"] for b in d["diagnostic"]["batches"]["block_indices"] if b["step"] == step)
    if (rec.get("batch") or {}).get("block_indices") != want:
        bad.append("another batch")
    return bad


def _deadline(s: str | None) -> float | None:
    if not s:
        return None
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def restore(src: Path, out: Path) -> list[str]:
    d = design()
    got = []
    for s in d["diagnostic"]["batches"]["steps"]:
        p = records_dir(src) / f"step_{s:05d}.json"
        rows = diag_dir(src) / "rows" / f"step_{s:05d}.npz"
        if p.is_file() and rows.is_file() and not step_problems(C.read_json(p), s, d):
            records_dir(out).mkdir(parents=True, exist_ok=True)
            (diag_dir(out) / "rows").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, records_dir(out) / p.name)
            shutil.copyfile(rows, diag_dir(out) / "rows" / rows.name)
            got.append(p.name)
    return got


def host_memory_gib() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2 ** 20
    except OSError:
        return None
    return None


def run(out: Path, work: Path, device: str, status: Status, run_id: str, deadline: float | None, *,
        clock=time.time, env=None) -> dict:
    import numpy as np
    from aadistill.training import hidden_state as HS
    from stages.module_output_supervision import design as D
    d = design()
    probs = D.design_problems()
    if probs:
        raise Stop("; ".join(probs))
    status.mark("PREFLIGHT_OK")
    steps = list(d["diagnostic"]["batches"]["steps"])
    rep = {"schema": "aadistill.stage1.module_output_supervision.diag.report/v1", "run_id": run_id,
           "design_sha256": C.sha256_file(C.DESIGN), "started_utc": utc(), "steps": {}, "status": "RUNNING"}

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
        if mem is not None and mem < HOST_NEED_GIB:
            raise Stop(f"the host has {mem:.1f} GiB available; the passes need {HOST_NEED_GIB} GiB")
        if left() < RESERVE_S + 4.4e9 / FIRST_RATE_BYTES_PER_S + STEP_WORK_S:
            return stop("no room for the fetch and one batch before the reserve")
        fetched = fetch(work)
        status.mark("FETCHED")
        env = load(work, device, fetched)
        rep["fetch"] = {k: v for k, v in fetched.items() if k in ("seconds", "bytes", "files_sha256")}
    status.mark("LOADED")
    rep["identity"] = env.identity
    rep["allocator"] = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    tr = env.trainer
    digest0 = full_digest(env.student)
    init_file = Path(env.init_dir) / "model.safetensors"
    init_sha0 = C.sha256_file(init_file)
    per_step_s, measured = STEP_WORK_S, []
    for s in steps:
        rec_p = records_dir(out) / f"step_{s:05d}.json"
        if rec_p.is_file() and not step_problems(C.read_json(rec_p), s, d):
            rep["steps"][str(s)] = "RESTORED"
            continue
        if left() < RESERVE_S + per_step_s + ENGINEERING_WORK_S:
            return stop(f"no room for batch {s} ({per_step_s:.0f} s) and the engineering steps before the reserve")
        t0 = clock()
        fp0 = fingerprint(env.student)
        st = stats_pass(tr, s)
        idx, kd_total, parts = _batch(tr, s)
        try:
            g = gradient_passes(tr, s, device)
            refused = None
        except HS.NonFiniteHiddenState as exc:              #: recorded for the batch, never clamped around
            g, refused = None, {"message": str(exc)[:2000], "layers": exc.layers}
            tr.opt.zero_grad(set_to_none=True)
            tr._release_module()
        fp1 = fingerprint(env.student)
        rec = {"schema": RECORD_SCHEMA, "step": s, "design_sha256": C.sha256_file(C.DESIGN),
               "batch": {"block_indices": idx, "kd_total": kd_total, "rows_recorded": int(st["e64"].shape[1]),
                         "ce_total": int(tr.train_mask[idx][:, 1:].sum())},
               "terms": [f"{l}:{p}" for l, p in tr.module_layout.terms], "counts": st["counts"],
               "refused": refused, **(g or {}),
               "unchanged": {"fingerprint_before": fp0, "fingerprint_after": fp1, "equal": fp0 == fp1},
               "seconds": clock() - t0, "utc": utc()}
        if fp0 != fp1:
            raise Stop(f"the parameters moved during batch {s}")
        (diag_dir(out) / "rows").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(diag_dir(out) / "rows" / f"step_{s:05d}.npz",
                            **{k: v for k, v in st.items() if k != "counts"})
        write_json(rec_p, rec)
        measured.append(rec["seconds"])
        per_step_s = max(measured)
        rep["steps"][str(s)] = "REFUSED" if refused else "MEASURED"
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
    eng = engineering(env, work, out, device)
    write_json(diag_dir(out) / "engineering.json", eng)
    status.mark("ENGINEERING_DONE")
    rep.update(status="COMPLETE", finished_utc=utc(),
               engineering={k: v.get("status") for k, v in eng["cases"].items()})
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


#: tests only: an environment (models, trainer) the run uses instead of fetching and loading
_ENV = None

if __name__ == "__main__":
    raise SystemExit(main())
