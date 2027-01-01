#!/usr/bin/env python3
"""On-pod driver of MOI round 2's calibration session (kind ``moi_r2_prep``, one L40S): the registered START (FAA's
untrained Q24 init) fetched from the relay and re-hashed; for each candidate in the round's order (W24, W16, D24) its
untrained initialization built by ONE slicing step from the start, gated bit for bit, made durable with its record and
smoke-loaded in vLLM; then, on MOS's eight registered batches, the full-term gradient passes, the candidate's
persistent outliers by the registered rule and -- when it has any -- the robust passes; then the engineering steps
(step time and memory). Nothing is trained, saved as a trained model or selected by outcome.

    cd /workspace/aad && HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/stages/stage-1:scripts/stages/stage-0/calibration_volume \\
        /opt/train/bin/python scripts/stages/stage-1/multi_operator_initialization/r2_prep_driver.py --run-id <run> \\
        --out <evidence> --work <scratch> --status <file> --device cuda --vllm-python /opt/vllm/bin/python \\
        [--arms <a,b>] [--session-deadline-utc <UTC>] [--resume <archive>] [--check-only]

1. **Contract** ($0, also ``--check-only`` on any machine): round 2's structure, selection, configs, designs and expected
   plans are this tree's derivation -- the PORTABLE derivation (`round2_structure.outputs(portable=True)`: the FFN
   selection read back from the committed document against its sha256s, never FAA's score table on the dev box); every
   candidate's selections decode to their recorded lists. The container's memory is recorded at every stage
   (`numerics_resources.snapshot`: its cgroup, never the host's MemAvailable).
2. **Inputs**: the A-MIX pack and the start (``init/model.safetensors``, ``init/config.json``) from the relay, each
   re-hashed against its record (`fetch_start`): another start refuses everything after it.
3. **Build** per candidate (`build`): the start's tensors sliced by the candidate's START-coordinate selection (each
   block's 16 of 24 query heads, its 1,920 / 2,560 of 3,200 neurons, or U-FL's 28 kept blocks, renumbered) and saved
   as one safetensors shard with the structure's child config. **Gates** (`gates`), against the ORIGINAL teacher's own
   tensors (loaded by `full_search.load_root`, its shards verified), each bit for bit: (a) the saved tensors equal a
   direct slice of the teacher at the candidate's TEACHER-coordinate selection (q_proj rows / o_proj columns of its
   heads, K/V projections, q/k norms and block norms, FFN rows and columns of its neurons, the embedding and final norm);
   (b) the start's tensors at the candidate's source blocks equal the teacher sliced at the START's selection (the
   start is what its record says); (c) the saved file equals the start sliced at the start-coordinate selection (the
   bytes are the slicing). Reload under the candidate's config (recurrent or stock): every parameter once, a finite
   forward, the module-output layout resolved against the teacher.
4. **Durable, per candidate before the next is built**: the weights, config and slicing record to the relay through
   the training driver's watched copy (`teacher_parent_initialization.train_driver.secure_copy`: no overwrite of other
   bytes, a stalled verifying download re-run, every file re-downloaded and re-hashed against the build's sha256),
   then ``<arm>/init_record.json`` COMPLETE (`round2.record_problems` finds nothing but the smoke check). A later
   candidate's failure leaves the earlier ones durable; a rebuild of the same candidate is the same bytes at the same
   content-addressed prefix (the relay sends nothing it holds: no second object, no second booking).
5. **vLLM smoke** at the formal context (the recurrent plugin for D24), bound to the weights.
6. **Full-term passes** (``<arm>/calibration/full/step_<n>.json``): the student in fp32 under the candidate's config,
   the teacher in bf16, the trainer with the candidate's EXPECTED unit config (MOS's engineering weight in the config
   only; every term built); per registered batch (its blocks re-derived and refused unless MOS's) MOS's
   `driver.gradient_passes` -- ``bb`` (0.25 CE + KD) and ``xx`` (the whole term), pre-clip, every optimizer step
   refused; the parameters' fingerprint before and after each batch's passes the session's. Each record is checked
   when written (`round2_calibration.batch_problems`, the dev box's check) and refused at once if it is not a valid
   measurement.
7. **Outliers** (``<arm>/calibration/outliers.json``): the registered rule on the checked full records' term errors
   (`round2_calibration.outlier_reading`, the function the dev box adopts and freezes with).
8. **Robust passes** (``<arm>/calibration/robust/step_<n>.json``, only when step 7 finds persistent outliers): the same
   passes with the set's terms not built (a real backward of the robust objective), the trainer's layout refused unless
   it is the derived one; then the coefficient (`round2_calibration.analyze_arm`).
9. **Engineering**: real AdamW steps on throwaway copies (the persisted init is only read, and re-hashed after),
   MOS's typical and worst-case cases, the candidate's OWN objective -- its set and its lambda from step 8, the
   weight its formal training will use: step seconds, loss, gradient norm, device peaks, least free device memory; an
   out-of-memory error is that case's recorded status. Checked by `engineering_problems` (round 1's
   `prep_driver.engineering_problems` plus the candidate's identity, objective and numerics).

``--resume`` takes over an earlier attempt's secured evidence first (`takeover.take_over`, the experiment's one
implementation: the launcher's ``.tgz`` with its manifest, its directory, or the session directory holding it). A
taken-over record is reused only when it passes the check a new one must pass: a legal init record of the verified
chain (its init fetched back from its verified relay copy, `prep_driver.local_init`), a smoke record bound to its
weights, each batch record on its own (`round2_calibration.batch_problems` under THIS attempt's identity, chain and
fingerprint -- an invalid batch is measured again, alone), an engineering record (`engineering_problems`).
``report.json`` is written on every path; COMPLETE only when every candidate's every step is.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import shutil
import statistics
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1", "scripts/stages/stage-0/calibration_volume"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402
from stages.multi_operator_initialization import round2 as R2  # noqa: E402
from stages.multi_operator_initialization import round2_calibration as RC  # noqa: E402
from stages.multi_operator_initialization import round2_structure as R2S  # noqa: E402
from stages.multi_operator_initialization import rounds as R  # noqa: E402

KIND = R2.KINDS["prep"]
#: the custom kind's arm label (`depth_merge.session.CustomKind.arm`): the session serves all three candidates
LABEL = "moi_r2"
REPORT_SCHEMA = "aadistill.stage1.multi_operator_initialization.r2_prep_report/v3"
RESTORED_SCHEMA = "aadistill.stage1.multi_operator_initialization.r2_prep_restored/v1"
STEP_SCHEMA = RC.STEP_SCHEMA                        #: one owner: what the dev box checks is what the pod writes
ENGINEERING_SCHEMA = "aadistill.stage1.multi_operator_initialization.r2_engineering/v2"
SLICING_SCHEMA = "aadistill.stage1.multi_operator_initialization.r2_slicing/v1"
GIB = 2 ** 30
IMPLEMENTATION_FILES = ("src/aadistill/training/module_output.py", "src/aadistill/training/module_outliers.py",
                        "src/aadistill/training/train.py", "src/aadistill/initialization/adapters/recurrent_depth.py",
                        "scripts/stages/stage-1/module_output_supervision/driver.py",
                        "scripts/stages/stage-1/multi_operator_initialization/r2_prep_driver.py",
                        "scripts/stages/stage-1/multi_operator_initialization/round2_calibration.py")
#: tensors a block carries over unchanged (the KV heads, head_dim and residual width are kept)
BLOCK_TENSORS = ("self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.q_norm.weight",
                 "self_attn.k_norm.weight", "input_layernorm.weight", "post_attention_layernorm.weight")
HEAD_TENSORS = (("self_attn.q_proj.weight", 0), ("self_attn.o_proj.weight", 1))
FFN_TENSORS = (("mlp.gate_proj.weight", 0), ("mlp.up_proj.weight", 0), ("mlp.down_proj.weight", 1))
OUTSIDE_TENSORS = ("model.embed_tokens.weight", "model.norm.weight")
_SMOKE_PLACEHOLDER = {"returncode": None}


class DriverError(RuntimeError):
    pass


# ---- 1. contract ---------------------------------------------------------------------------------------------------

def contract(root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> dict:
    """The derivations this run builds from, re-derived in-process (portable); refused when any differs."""
    bad = []
    files = R2S.outputs(root, None, portable=True, rnd=rnd)
    bad += [f"{C.rel(p)} is not the derivation" for p, t in files.items()
            if not (Path(root) / C.rel(p)).is_file() or (Path(root) / C.rel(p)).read_text() != t]
    files = {**R2.outputs(root, rnd), **R2.plan_outputs(root, rnd)}
    bad += [f"{C.rel(p)} is not the derivation" for p, t in files.items()
            if not (Path(root) / C.rel(p)).is_file() or (Path(root) / C.rel(p)).read_text() != t]
    sel = C.read_json(Path(root) / C.rel(R2S.selection_path(rnd)))
    for arm in R2.arm_names(root, rnd):
        try:
            slice_plan(arm, root, sel)
        except C.MOIError as exc:
            bad.append(str(exc))
    if bad:
        raise DriverError(f"the contract does not hold: {bad[:6]}")
    return {**({} if rnd.n == 2 else {"round": rnd.n}), "arms": R2.arm_names(root, rnd),
            "structure_sha256": C.sha256_file(Path(root) / C.rel(R2S.structure_path(rnd))),
            "selection_sha256": C.sha256_file(Path(root) / C.rel(R2S.selection_path(rnd))),
            "start": R2.start_ref(root, rnd),
            "implementation_sha256": {f: C.sha256_file(Path(root) / f) for f in IMPLEMENTATION_FILES}}


# ---- host and disk ------------------------------------------------------------------------------------------------

def resource_plan(root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> dict:
    """Round 1's prep accounting (`prep_driver.resource_inputs`: setup's measured footprint, the teacher's shard bytes,
    the fetched start and pack, MOS's registered host terms) with round 2's sizes: the largest candidate's init, fp32
    student and trainable parameters, and EVERY saved init's page cache counted as held from its save to the session's
    end (three candidates). Host objects alive at once per stage, the peak plus the margin; the container admission is
    setup's footprint plus that need -- one derivation for both. Bytes throughout."""
    from stages.module_output_supervision import numerics_resources as NR
    from stages.multi_operator_initialization import prep_driver as PD
    x = PD.resource_inputs(root)
    v = {k: int(i["value"]) for k, i in x.items()}
    fins = [a["final"] for a in R2.arms(root, rnd).values()]
    init = max(int(f["checkpoint_bytes"]["init_bf16"]) for f in fins)
    inits = sum(int(f["checkpoint_bytes"]["init_bf16"]) for f in fins)
    student = max(int(f["checkpoint_bytes"]["final_fp32"]) for f in fins)
    trainable = 4 * max(int(f["trainable_parameters"]) for f in fins)
    w, rows = v["width"], v["max_rows"]
    attention_pass = [NR._pow2(v["point_terms"] * rows * w * 2)] * 2
    joint = [NR._pow2(v["terms"] * rows * w * 2)] * 2
    pinned = NR._pinned_worst(list(attention_pass), joint)
    fetch, pack = v["fetch_bytes"], v["pack_train_bytes"]
    stages = {
        "fetch": {"fetched_files_page_cache": fetch},
        "build_teacher_load": {"fetched_files_page_cache": fetch, "teacher_bfloat16_on_host": v["teacher_bf16_bytes"]},
        "build_save_and_gates": {"fetched_files_page_cache": fetch, "built_state_dict_on_host": init,
                                 "saved_inits_page_cache": inits},
        #: each candidate made durable right after its gates, before the next is built (the teacher on the device):
        #: its verifying download's page cache in place of the freed state dict (the temporary copy is removed)
        "build_persist": {"fetched_files_page_cache": fetch, "saved_inits_page_cache": inits,
                          "verifying_download_page_cache": init},
        "vllm_smoke": {"fetched_files_page_cache": fetch, "saved_inits_page_cache": inits,
                       "vllm_processes": v["vllm_smoke_host_bytes"]},
        "calibration_load": {"fetched_files_page_cache": fetch, "saved_inits_page_cache": inits,
                             "student_float32_on_host": student, "teacher_bfloat16_on_host": v["teacher_bf16_bytes"],
                             "pack_train_arrays": pack},
        "calibration_passes": {"fetched_files_page_cache": fetch, "saved_inits_page_cache": inits,
                               "pack_train_arrays": pack, "pinned_host_buffers": pinned,
                               "gradient_staging_two_sets": 2 * trainable},
        "engineering_case_load": {"fetched_files_page_cache": fetch, "saved_inits_page_cache": inits,
                                  "pack_train_arrays": pack, "pinned_host_buffers_cached": pinned,
                                  "student_float32_on_host": student}}
    totals = {k: sum(s.values()) for k, s in stages.items()}
    peak = max(totals, key=totals.get)
    need = totals[peak] + v["margin_bytes"]
    #: the fetched start and pack, every saved init, one verifying copy (the relay put's, removed after each candidate)
    disk_peak = fetch + inits + init
    disk_need = disk_peak + v["disk_margin_bytes"]
    return {"inputs": x, "round2_sizes": {"init_bf16_max": init, "inits_bf16_sum": inits, "student_fp32_max": student,
                                          "trainable_fp32_max": trainable},
            "host_stages_bytes": stages, "host_stage_totals_bytes": totals, "host_peak_stage": peak,
            "host_need_bytes": need, "container_min_bytes": v["setup_gate_usage_bytes"] + need,
            "disk": {"peak_bytes": disk_peak, "need_free_bytes": disk_need,
                     "quota_need_bytes": v["setup_disk_bytes"] + disk_need},
            "rule": "the driver's gate demands host_need_bytes of the container's headroom and disk.need_free_bytes "
                    "free; the runner's admission demands container_min_bytes of the drawn container before setup; the "
                    "kind's Container Disk is at least disk.quota_need_bytes"}


def host(work: Path, root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> dict:
    """The container's memory (its cgroup) and the work disk against `resource_plan`, before anything is fetched."""
    from stages.module_output_supervision import numerics_resources as NR
    plan = resource_plan(root, rnd)
    mem = NR.container_memory()
    disk = NR.disk_state(work)
    bad = NR.memory_problems(mem, plan["host_need_bytes"]) + NR.disk_problems(disk, plan["disk"]["need_free_bytes"])
    if bad:
        raise DriverError("; ".join(bad))
    return {"memory": {k: mem[k] for k in ("cgroup", "limit_bytes", "current_bytes", "headroom_bytes")},
            "disk": {k: disk[k] for k in ("total_bytes", "free_bytes")},
            "need": {"host_bytes": plan["host_need_bytes"], "disk_free_bytes": plan["disk"]["need_free_bytes"]}}


# ---- 2. the start --------------------------------------------------------------------------------------------------

def fetch_start(work: Path, root: Path = C.REPO, get=None, timeout_s: float = 3600, rnd: R.Round = R.ROUND2) -> dict:
    """The registered start from its verified relay copy (the start record's ``relay.init``), each file re-hashed
    against the record; ``get`` for a test. Returns its directory and its identity."""
    from stages.teacher_parent_initialization import relay as R
    get = get or (lambda payload, t: R.run_online("get", payload, timeout_s=t))
    s = R2S.round2(root, rnd)["start"]
    rec = C.read_json(Path(root) / s["init_record"])
    r = rec["relay"]["init"]
    want = {"init/model.safetensors": s["model_safetensors_sha256"], "init/config.json": s["config_sha256"]}
    if r["files_sha256"] != want or r.get("verified") is not True:
        raise DriverError(f"the start record's relay copy is not the registered start: {r['files_sha256']}")
    dest = Path(work) / "start"
    t0 = time.time()
    if not all((dest / k).is_file() and C.sha256_file(dest / k) == v for k, v in want.items()):
        g = get({"record": {"relay": r["relay"], "prefix": r["prefix"], "files_sha256": want, "verified": True},
                 "dest": str(dest)}, timeout_s)
        if g.get("error") or not g.get("verified", True):
            raise DriverError(f"the start did not arrive: {str(g)[:400]}")
    got = {k: C.sha256_file(dest / k) for k in want}
    if got != want:
        raise DriverError(f"the fetched start hashes to {got}, not {want}")
    return {"dir": dest / "init", "seconds": round(time.time() - t0, 1),
            "identity": {**R2.start_ref(root, rnd), "verified": True, "relay_prefix": r["prefix"],
                         "files_sha256": got}}


# ---- 3. build ------------------------------------------------------------------------------------------------------

def slice_plan(arm: str, root: Path = C.REPO, sel: dict | None = None) -> dict:
    """``arm``'s slicing: (new block, source block) pairs, and each source block's selection in the START's coordinates
    (what is sliced) and in the TEACHER's (what it is gated against), with the start's own teacher-coordinate selection;
    every list read from the committed selection against its sha256 (`round2_structure`)."""
    rnd = R.of_arm(arm)
    sel = sel or C.read_json(Path(root) / C.rel(R2S.selection_path(rnd)))
    a = R2.arm_entry(arm, root)
    n = int(sel["n_root_blocks"])
    src = list(a["depth"]["kept"]) if "depth" in a else list(range(n))
    plan = {"schema": SLICING_SCHEMA, "arm": arm, "blocks": [[j, r] for j, r in enumerate(src)],
            "head_dim": int(a["geometry"]["head_dim"]),
            "start_heads": {str(b): v for b, v in R2S.start_head_positions(sel, arm).items()},
            "start_ffn": {str(b): v for b, v in enumerate(R2S.start_ffn_positions(sel, arm))},
            "teacher_heads": {str(b): v for b, v in R2S.teacher_heads(sel, arm).items()},
            "teacher_ffn": {str(b): v for b, v in enumerate(R2S.kept_lists(sel, arm))},
            "start_teacher_heads": {str(b): v for b, v in R2S.start_teacher_heads(sel).items()},
            "start_teacher_ffn": {str(b): v for b, v in enumerate(R2S.start_kept_lists(sel))},
            "selection_sha256": C.sha256_file(Path(root) / C.rel(R2S.selection_path(rnd))),
            "start": R2.start_ref(root, rnd)}
    q, f = int(a["geometry"]["num_attention_heads"]), int(a["geometry"]["intermediate_size"])
    for b in map(str, src):
        if len(plan["start_heads"][b]) != q or len(plan["start_ffn"][b]) != f or \
                [plan["start_teacher_heads"][b][i] for i in plan["start_heads"][b]] != plan["teacher_heads"][b] or \
                [plan["start_teacher_ffn"][b][i] for i in plan["start_ffn"][b]] != plan["teacher_ffn"][b]:
            raise C.MOIError(f"{arm} block {b}: the start-coordinate selection does not map onto the teacher-coordinate "
                             "one")
    return plan


def _rows(positions: list[int], hd: int):
    import torch
    return torch.cat([torch.arange(p * hd, (p + 1) * hd) for p in positions]) if positions else torch.empty(0)


def iter_slices(get, plan: dict, coords: str):
    """``(name, tensor)`` of the candidate's tensors, one at a time, from a source ``get(name) -> tensor``: the START
    (``coords="start"``: its compressed coordinates) or the TEACHER (``coords="teacher"``); the new block j from source
    block r, renumbered. CPU tensors, contiguous, in the source's dtype."""
    import torch
    hd = int(plan["head_dim"])

    def take(name, dim, idx):
        t = get(name)
        return t.index_select(dim, idx.to(t.device)).to("cpu").contiguous()
    for j, r in plan["blocks"]:
        src, dst = f"model.layers.{r}.", f"model.layers.{j}."
        rows = _rows(plan[f"{coords}_heads"][str(r)], hd)
        neurons = torch.tensor(plan[f"{coords}_ffn"][str(r)], dtype=torch.long)
        for t, dim in HEAD_TENSORS:
            yield dst + t, take(src + t, dim, rows)
        for t in BLOCK_TENSORS:
            yield dst + t, get(src + t).to("cpu", copy=True).contiguous()    #: a copy: never the source's own object
        for t, dim in FFN_TENSORS:
            yield dst + t, take(src + t, dim, neurons)
    for t in OUTSIDE_TENSORS:
        yield t, get(t).to("cpu", copy=True).contiguous()


def slice_tensors(get, plan: dict, coords: str) -> dict:
    """`iter_slices` as one dict (what the save writes)."""
    return dict(iter_slices(get, plan, coords))


def start_blocks_vs_teacher(get_start, get_teacher, plan: dict) -> dict:
    """Gate (b): the start's tensors at the candidate's source blocks equal the teacher sliced at the START's own
    selection (its 24 heads, its 3,200 neurons), and the outside tensors equal."""
    import torch
    sp = {**plan, "blocks": [[r, r] for _j, r in plan["blocks"]], "teacher_heads": plan["start_teacher_heads"],
          "teacher_ffn": plan["start_teacher_ffn"]}
    bad, n = [], 0
    for k, v in iter_slices(get_teacher, sp, "teacher"):
        n += 1
        if not torch.equal(get_start(k).to("cpu"), v):
            bad.append(k)
    return {"equal": not bad, "tensors": n, "blocks": len(plan["blocks"]), "differing": bad[:8]}


def compare(got: dict, want: dict, keys_rule) -> dict:
    import torch
    names = sorted(want)
    if sorted(got) != names:
        return {"equal": False, "why": f"names differ: {sorted(set(got) ^ set(names))[:6]}"}
    bad = [k for k in names if keys_rule(k) and not torch.equal(got[k], want[k])]
    return {"equal": not bad, "tensors": sum(1 for k in names if keys_rule(k)), "differing": bad[:8]}


def gates(saved_names: set, get_saved, get_start, get_teacher, plan: dict) -> dict:
    """The three gates (module docstring, 3), one tensor at a time: ``get_saved`` reads the saved file back."""
    import torch
    cats = {"attention_equals_teacher_slices": lambda k: ".self_attn." in k or "layernorm" in k,
            "ffn_neurons_equal_teacher_slices": lambda k: ".mlp." in k,
            "outside_blocks_equal_teacher": lambda k: k in OUTSIDE_TENSORS}
    out = {c: {"tensors": 0, "differing": []} for c in cats}
    vs_start = {"tensors": 0, "differing": []}
    seen = []
    for (n_t, t_t), (n_s, t_s) in zip(iter_slices(get_teacher, plan, "teacher"), iter_slices(get_start, plan, "start")):
        if n_t != n_s:
            raise DriverError(f"the teacher and start slicings disagree on the tensor order ({n_t} / {n_s})")
        seen.append(n_t)
        got = get_saved(n_t) if n_t in saved_names else None
        for c, rule in cats.items():
            if rule(n_t):
                out[c]["tensors"] += 1
                if got is None or not torch.equal(got, t_t):
                    out[c]["differing"].append(n_t)
        vs_start["tensors"] += 1
        if got is None or not torch.equal(got, t_s):
            vs_start["differing"].append(n_t)
        del got, t_t, t_s
    extra = sorted(set(saved_names) - set(seen))
    for c in out:
        out[c] = {"equal": not out[c]["differing"] and not extra, "tensors": out[c]["tensors"],
                  "differing": out[c]["differing"][:8], **({"unexpected": extra[:6]} if extra else {})}
    return {**out, "start_equals_teacher_slices": start_blocks_vs_teacher(get_start, get_teacher, plan),
            "built_equals_start_slices": {"equal": not vs_start["differing"] and not extra,
                                          "tensors": vs_start["tensors"], "differing": vs_start["differing"][:8]}}


def _numel(shape) -> int:
    n = 1
    for x in shape:
        n *= int(x)
    return n


def save_child(tensors: dict, ckpt: Path, config_text: str) -> None:
    """One safetensors shard (HF's ``{"format": "pt"}`` metadata) and the structure's child config.json."""
    from safetensors.torch import save_file
    if ckpt.exists():
        shutil.rmtree(ckpt)
    ckpt.mkdir(parents=True)
    tmp = ckpt / ".model.safetensors.partial"
    save_file(tensors, str(tmp), metadata={"format": "pt"})
    os.replace(tmp, ckpt / "model.safetensors")
    (ckpt / "config.json").write_text(config_text)




def model_dir(arm: str, ckpt: Path, dest: Path, root: Path = C.REPO) -> Path:
    """The saved weights (linked, never copied) under the candidate's config: D24's recurrent config, a width
    candidate's stock config (its saved child config)."""
    a = R2.arm_entry(arm, root)
    cfg = Path(root) / a["config"]["path"]
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    os.link(ckpt / "model.safetensors", dest / "model.safetensors")
    (dest / "config.json").write_text(cfg.read_text())
    return dest


def build(arm: str, start: dict, teacher, root_rec: dict, work: Path, out: Path, device: str, run_id: str, status,
          root: Path = C.REPO) -> dict:
    """Step 3 for one candidate (module docstring): returns the build record; the init record follows in `persist`."""
    import torch
    from safetensors import safe_open
    from aadistill.initialization.adapters import QWEN3_ADAPTER as adapter
    from aadistill.initialization.adapters.families import register_custom_model_families
    from aadistill.training import module_output as MO
    from stages.reasoning_inheritance.driver import _gpu_peak, _identify, _ident_record
    from stages.single_operator_budget import phase1_driver as P1
    a = R2.arm_entry(arm, root)
    rec = {"arm": arm, "run_id": run_id, "started_utc": C.utc(), "root_teacher": root_rec, "start": start["identity"]}
    plan = slice_plan(arm, root)
    prod = work / arm / "products"
    (prod / "mapping").mkdir(parents=True, exist_ok=True)
    C.write_json(prod / "mapping" / "slicing.json", plan)
    sha = C.sha256_file(prod / "mapping" / "slicing.json")
    rec["mapping"] = {"sha256": sha, "content_digest": sha, "files_sha256": {"slicing.json": sha},
                      "rule": f"the candidate's slicing of the start (round{R.of_arm(arm).n}_selection.json's start- "
                              "and teacher-coordinate lists, sha256-checked)"}
    child_text = (Path(root) / a["child_config"]["path"]).read_text()
    if C.sha256_text(child_text) != a["child_config"]["sha256"]:
        raise DriverError(f"{arm}: {a['child_config']['path']} is not the structure's child config")
    sd_t = dict(teacher.state_dict())

    def get_teacher(name):
        return sd_t[name]
    with safe_open(str(start["dir"] / "model.safetensors"), framework="pt") as fs, torch.no_grad():
        names = set(fs.keys())

        def get_start(name):
            if name not in names:
                raise DriverError(f"the start holds no tensor {name}")
            return fs.get_tensor(name)
        built = slice_tensors(get_start, plan, "start")
        extra = sorted(names - {f"model.layers.{r}.{t}" for r in range(int(R2S.round2(root, R.of_arm(arm))["start"]["geometry"][
            "num_hidden_layers"])) for t in (*BLOCK_TENSORS, *(x for x, _ in HEAD_TENSORS), *(x for x, _ in FFN_TENSORS))}
            - set(OUTSIDE_TENSORS))
        if extra:
            raise DriverError(f"the start holds tensors the slicing does not know: {extra[:6]}")
        ckpt = prod / "init"
        save_child(built, ckpt, child_text)
        del built
        gc.collect()
        with safe_open(str(ckpt / "model.safetensors"), framework="pt") as fv:
            saved_names = set(fv.keys())
            n = int(sum(_numel(fv.get_slice(k).get_shape()) for k in saved_names))
            rec["gates"] = gates(saved_names, fv.get_tensor, get_start, get_teacher, plan)
    del sd_t
    gc.collect()
    if not all(x["equal"] for x in rec["gates"].values()):
        C.write_json(out / arm / "records" / "build.json", rec)
        raise DriverError(f"{arm}: a gate did not pass: {rec['gates']}")
    status.mark(f"GATES_PASSED:{arm}")
    ident = _identify(adapter, ckpt)
    cfg = json.loads(child_text)
    geo = {k: (bool(cfg[k]) if k == "tie_word_embeddings" else int(cfg[k]))
           for k in ("head_dim", "hidden_size", "intermediate_size", "num_attention_heads", "num_hidden_layers",
                     "num_key_value_heads", "tie_word_embeddings", "vocab_size")}
    rec["checkpoint"] = {**_ident_record(ident), "geometry": geo, "num_parameters": n,
                         "files_sha256": P1.checkpoint_files(ident, ckpt), "root_blocks": [r for _j, r in plan["blocks"]]}
    if geo != R2.checkpoint_geometry(a) or n != a["final"]["num_parameters"] or len(ident.shards) != 1:
        raise DriverError(f"{arm}: the saved blocks are {geo}, {n:,} parameters: not the structure's "
                          f"{R2.checkpoint_geometry(a)}, {a['final']['num_parameters']:,}")
    mdir = model_dir(arm, ckpt, work / arm / "model", root)
    register_custom_model_families()
    from transformers import AutoModelForCausalLM, Qwen3ForCausalLM
    m = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.bfloat16).to(device)
    m.config.use_cache = False
    ids = torch.arange(1, 65, device=device).unsqueeze(0)
    with torch.no_grad():
        fin = bool(torch.isfinite(m(input_ids=ids).logits).all().item())
    params = list(m.parameters())
    key = "recurrent_forward_finite" if "depth" in a else "forward_finite"
    rec["reload"] = {key: fin, "parameters_once": len(params) == len({id(q) for q in params}),
                     "num_parameters": int(sum(q.numel() for q in params)),
                     "logical_layers": int(m.config.num_hidden_layers)}
    with torch.device("meta"):                     #: the layout reads the teacher's modules, never its values
        t2 = Qwen3ForCausalLM(teacher.config)
    d = C.read_json(Path(root) / C.rel(R2.design_path(arm)))
    mo_cfg = {k: v for k, v in d["arms"][arm]["module_output"]["config"].items()
              if k not in ("excluded_terms", "diagnose_excluded")} | {"weight": 1.0}
    lay = MO.resolve(mo_cfg, m, t2)
    rec["reload"]["module_output_layout"] = {"terms": len(lay.terms), "logical_layers": len(lay.layers)}
    del m, t2, lay
    gc.collect()
    if not fin or not rec["reload"]["parameters_once"] or rec["reload"]["num_parameters"] != n:
        raise DriverError(f"{arm}: the reloaded model's forward is not finite, a parameter is held twice or its count "
                          f"{rec['reload']['num_parameters']:,} is not the file's {n:,}")
    rec["gpu_peak"] = _gpu_peak(device)
    rec["finished_utc"] = C.utc()
    C.write_json(out / arm / "records" / "build.json", rec)
    status.mark(f"INIT_BUILT:{arm}")
    return rec


# ---- 4. durable ----------------------------------------------------------------------------------------------------

def relay_prefix(arm: str, b: dict, root: Path = C.REPO) -> str:
    """The candidate's init prefix: content-addressed by its slicing record (a rebuild of the same candidate is the same
    prefix and the same bytes)."""
    return (f"{R2S.round2(root, R.of_arm(arm))['storage']['relay_prefix_root']}/{arm}/init/"
            f"{b['mapping']['content_digest'][:16]}")


def persist(b: dict, out: Path, work: Path, run_id: str, status, root: Path = C.REPO, copy_fn=None,
            deadline: float | None = None) -> dict:
    """Step 4: the candidate's products to the relay, each group through the training driver's watched copy
    (``copy_fn`` for a test: `train_driver.secure_copy`'s signature) and verified by its re-downloaded hashes against
    the build's; then its init record, written only when `round2.record_problems` finds nothing but the smoke check.
    Every group's answer is in ``<arm>/records/relay.json`` whatever happened."""
    from stages.teacher_parent_initialization import train_driver as TD
    copy_fn = copy_fn or TD.secure_copy
    arm = b["arm"]
    a = R2.arm_entry(arm, root)
    prod = work / arm / "products"
    groups = {"init": {f"init/{k}": v for k, v in b["checkpoint"]["files_sha256"].items()},
              "mapping": {f"mapping/{k}": v for k, v in b["mapping"]["files_sha256"].items()}}
    prefix = relay_prefix(arm, b, root)
    relay = {}
    for name, files in groups.items():
        local = {k: prod / k for k in files}
        got = {k: C.sha256_file(v) for k, v in local.items()}
        if got != files:
            raise DriverError(f"{arm}: the local {name} files hash to {got}, not the build's {files}")
        nbytes = sum(q.stat().st_size for q in local.values())
        res = copy_fn(local, prefix, dict(files), nbytes=nbytes, d=TD.DURABILITY, scratch=work,
                      message=f"MOI round {R.of_arm(arm).n} {arm} {run_id}: {name}", end_by=deadline)
        relay[name] = {**{k: res.get(k) for k in ("relay", "prefix", "files_sha256", "bytes", "uploaded", "present",
                                                  "downloaded_sha256", "verify_tries", "upload_seconds",
                                                  "verify_seconds", "outcome", "error", "refused", "foreign")
                          if k in res}, "verified": res.get("verified") is True}
        if not (res.get("verified") is True and res.get("files_sha256") == files and
                (res.get("downloaded_sha256") or files) == files):
            C.write_json(out / arm / "records" / "relay.json", relay)
            raise DriverError(f"{arm}: the relay copy of {name} is not its manifest verified: {str(res)[:600]}")
        status.mark(f"RELAY_OK:{arm}:{name}")
    C.write_json(out / arm / "records" / "relay.json", relay)
    rec = {"schema": R2.INIT_SCHEMA, "status": "COMPLETE", "arm": arm, "run_id": run_id,
           "root_teacher": b["root_teacher"], "start": b["start"], "checkpoint": b["checkpoint"],
           "mapping": b["mapping"], "gates": b["gates"], "reload": b["reload"], "relay": relay,
           f"round{R.of_arm(arm).n}_sha256": C.sha256_file(Path(root) / C.rel(R2S.round2_path(R.of_arm(arm)))),
           "selection_sha256": C.sha256_file(Path(root) / C.rel(R2S.selection_path(R.of_arm(arm)))),
           "structure_sha256": C.sha256_file(Path(root) / C.rel(R2S.structure_path(R.of_arm(arm)))),
           "checks": {"vllm_smoke": f"{arm}/checks/vllm_smoke.json (bound to these weights)"},
           "finished_utc": C.utc()}
    if "depth" in a:
        rec["execution"] = {"config": {"path": a["config"]["path"], "sha256": a["config"]["sha256"]},
                            **{k: a["depth"][k] for k in R2.EXECUTION_KEYS}}
    bad = [x for x in R2.record_problems(arm, rec, root, smoke=_SMOKE_PLACEHOLDER) if "smoke" not in x]
    if bad:
        raise DriverError(f"{arm}: the init record would not be legal: {bad}")
    C.write_json(out / arm / "init_record.json", rec)
    status.mark(f"INIT_RECORD_WRITTEN:{arm}")
    return rec


def local_init(rec: dict, work: Path, root: Path = C.REPO) -> Path:
    """The built init on this pod, re-hashed; fetched from its verified relay copy when an earlier attempt built it
    (round 1's `prep_driver.local_init`)."""
    from stages.multi_operator_initialization import prep_driver as PD
    try:
        return PD.local_init(rec, work, root)
    except PD.DriverError as exc:
        raise DriverError(str(exc)) from exc


# ---- 5. smoke ------------------------------------------------------------------------------------------------------

def smoke(rec: dict, out: Path, work: Path, vllm_python: str, root: Path = C.REPO) -> dict:
    """Step 5: FAA's smoke check at the formal context; D24 with the recurrent plugin on the engine's PYTHONPATH."""
    from shared.rollout.vllm_plugin_path import vllm_plugin_pythonpath
    from stages.ffn_attention_allocation import build_driver as FB
    arm = rec["arm"]
    mdir = model_dir(arm, local_init(rec, work, root), work / arm / "model_smoke", root)
    ctx = int(C.read_json(Path(root) / C.rel(R2.design_path(arm)))["evaluation"]["protocol"]["context"]["tokens"])
    keep = os.environ.get("PYTHONPATH")
    plugin = "execution" in rec
    if plugin:
        os.environ["PYTHONPATH"] = vllm_plugin_pythonpath(REPO, keep)
    try:
        res = FB.vllm_smoke(mdir, work / arm, vllm_python, ctx)
    finally:
        if keep is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = keep
    res.update(weights_sha256=rec["checkpoint"]["files_sha256"]["model.safetensors"], plugin=plugin, utc=C.utc())
    C.write_json(out / arm / "checks" / "vllm_smoke.json", res)
    return res


# ---- 6-9. calibration and engineering ------------------------------------------------------------------------------

def unit_config(arm: str, weight: float, excluded: dict | None, *, student_path: str, out_dir: str,
                root: Path = C.REPO) -> dict:
    """The candidate's EXPECTED unit config with ``weight`` (the config only), ``excluded`` (None or empty: every term
    built) and local paths; no save points, no validation."""
    u = C.read_json(Path(root) / C.rel(R2.expected_plan_path(arm)))["units"][0]
    cfg = copy.deepcopy(u["config"])
    cfg["student_path"], cfg["out_dir"] = student_path, out_dir
    cfg.pop("lineage", None)
    mo = {k: v for k, v in cfg["loss"]["module_output"].items() if k not in ("excluded_terms", "diagnose_excluded")}
    mo["weight"] = float(weight)
    ex = RC.excluded_of(excluded)                    #: ``{point: []}`` excludes nothing: the full term
    if ex:
        mo.update(excluded_terms=ex, diagnose_excluded=True)
    cfg["loss"]["module_output"] = mo
    cfg["checkpoint"] = {**cfg["checkpoint"], "save_every": 0}
    cfg["intervals"] = {**cfg["intervals"], "eval_every": 0}
    return cfg


def load_env(arm: str, rec: dict, fetched: dict, work: Path, device: str, teacher, root: Path = C.REPO):
    import torch
    from aadistill.data.ladder import ladder_blocks
    from aadistill.infrastructure.env import set_determinism
    from aadistill.initialization.adapters.families import register_custom_model_families
    from stages.module_output_supervision import driver as MD
    from transformers import AutoModelForCausalLM
    u = C.read_json(Path(root) / C.rel(R2.expected_plan_path(arm)))["units"][0]
    ckpt = local_init(rec, work, root)
    mdir = model_dir(arm, ckpt, work / arm / "student", root)
    register_custom_model_families()
    set_determinism(int(u["config"]["seed"]))

    def make_student():
        return AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.float32)
    train, _val, _stats = ladder_blocks(fetched["pack_dir"], u["config"]["rung"], n_val=u["config"].get("val_blocks", 16))
    ident = MD.student_identity(make_student(), mdir)
    inputs = {"init_model_safetensors_sha256": rec["checkpoint"]["files_sha256"]["model.safetensors"],
              "config_sha256": R2.arm_entry(arm, root)["config"]["sha256"],
              "pack_files_sha256": dict(fetched["inputs"]["pack_files_sha256"]),
              "teacher_weights_sha256": dict(u["config"]["lineage"]["teacher"]["weights_sha256"])}
    return SimpleNamespace(arm=arm, teacher=teacher, train=train, rdir=mdir, init_ckpt=ckpt, make_student=make_student,
                           inputs=inputs, identity={"student": ident}, student=None, trainer=None, cfg=None)


def trainer_for(env, excluded: dict | None, out_dir: Path, device: str, root: Path = C.REPO):
    from aadistill.training.train import Trainer
    from stages.module_output_supervision import driver as MD
    from stages.multi_operator_initialization import prep_driver as PD
    w = float(PD.mos_diagnostic(root)["engineering"]["weight"])
    env.cfg = unit_config(env.arm, w, excluded, student_path=str(env.rdir), out_dir=str(out_dir), root=root)
    env.student = env.make_student()
    env.trainer = Trainer(env.cfg, env.student, env.train, None, teacher=env.teacher, device=device)
    MD.guard(env.trainer)
    return env.trainer


def step_path(out: Path, arm: str, kind: str, step: int) -> Path:
    return Path(out) / arm / "calibration" / kind / f"step_{step:05d}.json"


def passes(env, kind: str, out: Path, device: str, run_id: str, status, ctx: dict, excluded: dict | None,
           deadline: float | None, root: Path = C.REPO) -> dict:
    """Steps 6 / 8: MOS's gradient passes per registered batch on the current trainer, each record written when it
    completes with the parameters' fingerprint before and after its passes and the layout it was built on, and checked
    at once (`round2_calibration.batch_problems` under ``ctx``: this attempt's identity, chain and fingerprint). A
    record already in ``out`` (taken over, or this attempt's) is reused only when it passes the same check; one that
    does not -- incomplete, another identity or layout, other parameters, non-finite -- is measured again, alone, and
    why it was refused is returned. The trainer must build exactly the derived layout before any batch runs."""
    import math
    from stages.module_output_supervision import driver as MD
    from stages.multi_operator_initialization import recal_driver as RD
    lay = RD.trainer_layout(env.trainer)
    if lay != RC.record_layout(env.arm, excluded, root):
        raise DriverError(f"{env.arm} {kind}: the trainer builds {len(lay['terms'])} terms on layout "
                          f"{ {k: lay[k] for k in ('points', 'logical_layers', 'excluded_terms')} }, not the derived one")
    before = MD.fingerprint(env.student)
    if before != ctx["fingerprint"]:
        raise DriverError(f"{env.arm} {kind}: the student's parameters are not the session's (its fingerprint)")
    named = MD.named_trainable(env.trainer)
    done, refused = {}, {}
    for b in RC.registered_batches(root):
        s = int(b["step"])
        p = step_path(out, env.arm, kind, s)
        if p.is_file():
            try:
                old = C.read_json(p)
                why = RC.batch_problems(old, arm=env.arm, kind=kind, batch=b, excluded=excluded, ctx=ctx, root=root)
            except ValueError as exc:
                why = [f"unreadable ({exc})"]
            if not why:
                done[s] = {"reused": True, "run_id": old.get("run_id")}
                continue
            refused[s] = why[:4]
        if deadline is not None and time.time() > deadline - 900:
            raise DriverError(f"the session's deadline leaves no room for {env.arm} {kind} batch {s}")
        idx, kd_total, _parts = MD._batch(env.trainer, s)
        if idx != list(b["block_indices"]) or kd_total != int(b["kd_total"]):
            raise DriverError(f"{env.arm} batch {s}: {idx} / {kd_total} is not MOS's {b['block_indices']} / "
                              f"{b['kd_total']}")
        t0 = time.time()
        fp0 = MD.fingerprint(env.student)
        g = MD.gradient_passes(env.trainer, s, device)
        fp1 = MD.fingerprint(env.student)
        w = g["gram"]["whole"]
        rho = math.sqrt(w["xx"]) / math.sqrt(w["bb"]) if w["bb"] > 0 and w["xx"] >= 0 else None
        rec = {"schema": STEP_SCHEMA, "run_id": run_id, "arm": env.arm, "kind": kind, "step": s,
               "identity": ctx["identity"], "batch": {"block_indices": idx, "kd_total": kd_total},
               "passes": g["passes"], "gram": g["gram"], "nonfinite_tensors": g["nonfinite_tensors"], "rho": rho,
               "layout": lay,
               "parameters": {"before": fp0, "after": fp1, "unchanged": fp0 == fp1 == before,
                              "fingerprint": "module_output_supervision.driver.fingerprint (integer bit sums and "
                                             "squared sums per tensor)"},
               "unique_trainable_parameters": int(sum(q.numel() for _n, q in named)), "trainable_tensors": len(named),
               "seconds": round(time.time() - t0, 1), "utc": C.utc()}
        C.write_json(p, rec)
        bad = RC.batch_problems(rec, arm=env.arm, kind=kind, batch=b, excluded=excluded, ctx=ctx, root=root)
        if bad:
            raise DriverError(f"{env.arm} {kind} batch {s} is not a valid measurement: {bad[:4]}")
        done[s] = {"reused": False, "rho": rho}
        status.mark(f"{kind.upper()}_BATCH:{env.arm}:{s}")
    if MD.fingerprint(env.student) != before:
        raise DriverError(f"{env.arm} {kind}: the student's parameters changed during the passes")
    return {"batches": done, "reuse_refused": refused, "layout_terms": len(lay["terms"]), "parameters_unchanged": True,
            "refused_optimizer_steps": getattr(env.trainer, "_refused_steps", 0)}


def release(env, device: str) -> None:
    import torch
    env.trainer = None
    env.student = None
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def objective(arm: str, weight: float, excluded: dict | None, root: Path = C.REPO) -> dict:
    """The term config the engineering steps run (`unit_config`'s ``loss.module_output``): the candidate's set and
    weight -- the objective its formal training runs."""
    return unit_config(arm, weight, excluded, student_path="", out_dir="", root=root)["loss"]["module_output"]


def engineering(env, excluded: dict | None, weight: float, work: Path, out: Path, device: str, ctx: dict,
                run_id: str, root: Path = C.REPO) -> dict:
    """Step 9: real AdamW steps on throwaway copies (MOS's typical and worst-case cases), the candidate's own objective
    (``excluded`` and ``weight``: the calibration's set and lambda). Each case's student is loaded from the persisted
    init (only read: re-hashed after the last case) and fingerprinted before its first step; its trainer's built terms
    recorded; its train log copied beside the record."""
    import torch
    from aadistill.training import hidden_state as HS
    from aadistill.training.train import MEMORY_PROBE_ENV, NonFiniteTrainingError, Trainer, _unpack_blocks
    from stages.module_output_supervision import driver as MD
    from stages.multi_operator_initialization import prep_driver as PD
    d = PD.mos_diagnostic(root)["engineering"]
    ids, mask, content, _pos = _unpack_blocks(env.train)
    worst = [int(i) for i in d["worst_case"]["block_indices"]]
    worst_blocks = tuple(x[worst] for x in (ids, mask, content) if x is not None)
    n_of = PD.engineering_cases(root)
    cases = (("module_typical", env.train, n_of["module_typical"]), ("module_worst", worst_blocks, n_of["module_worst"]))
    res = {"schema": ENGINEERING_SCHEMA, "run_id": run_id, "arm": env.arm, "identity": ctx["identity"],
           "weight": float(weight), "weight_role": "the candidate's calibrated robust MOS lambda (its formal objective)",
           "excluded_terms": RC.excluded_of(excluded) or None, "objective": objective(env.arm, weight, excluded, root),
           "worst_case": d["worst_case"], "cases": {}}
    old = os.environ.get(MEMORY_PROBE_ENV)
    release(env, device)
    res["device_before"] = ({"allocated_gib": round(torch.cuda.memory_allocated() / GIB, 3),
                             "device_free_gib": round(torch.cuda.mem_get_info()[0] / GIB, 3)}
                            if str(device).startswith("cuda") else {})
    for name, blocks, n in cases:
        odir = Path(work) / env.arm / "engineering" / name
        shutil.rmtree(odir, ignore_errors=True)
        cfg = unit_config(env.arm, float(weight), excluded, student_path=str(env.rdir), out_dir=str(odir), root=root)
        os.environ[MEMORY_PROBE_ENV] = str(n)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        student = tr = None
        steps, phase, fp, terms = [], "load_student", None, None
        try:
            student = env.make_student()
            phase = "load_trainer"
            tr = Trainer(cfg, student, blocks, None, teacher=env.teacher, device=device)
            fp = MD.fingerprint(student)
            terms = sorted((f"{l}:{p}" for l, p in tr.module_layout.terms), key=lambda x: (int(x.split(":")[0]), x))
            phase = "step"
            for _ in range(n):
                t0 = time.time()
                m = tr.step_once()
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize()
                steps.append({"seconds": time.time() - t0, "kd_positions": m["kd_positions"],
                              "grad_norm": m["grad_norm"], "module": m.get("module"),
                              "module_weight": m.get("module_weight"), "loss": m["loss"]})
            peak = ({"peak_allocated_gib": round(torch.cuda.max_memory_allocated() / GIB, 3),
                     "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GIB, 3),
                     "device_free_gib_after": round(torch.cuda.mem_get_info()[0] / GIB, 3)}
                    if str(device).startswith("cuda") else {})
            res["cases"][name] = {"steps": steps, **peak, "status": "OK", "registered_steps": n,
                                  "init_fingerprint": fp, "layout_terms": terms,
                                  "module_host_buffer_bytes": tr.module_buffers.bytes() if tr.module_buffers else 0,
                                  "memory_probes": getattr(tr, "memory_probes", None)}
        except torch.cuda.OutOfMemoryError as exc:
            res["cases"][name] = {"steps": steps, "status": "OUT_OF_MEMORY", "phase": phase, "registered_steps": n,
                                  "init_fingerprint": fp, "layout_terms": terms, "error": str(exc)[:2000]}
        except (NonFiniteTrainingError, HS.NonFiniteHiddenState) as exc:
            res["cases"][name] = {"steps": steps, "status": "NONFINITE_REFUSED", "phase": phase,
                                  "registered_steps": n, "init_fingerprint": fp, "layout_terms": terms,
                                  "error": str(exc)[:2000]}
        except Exception as exc:                                   # noqa: BLE001
            res["cases"][name] = {"steps": steps, "status": "FAILED", "phase": phase, "registered_steps": n,
                                  "init_fingerprint": fp, "layout_terms": terms, "error": repr(exc)[:2000]}
            C.write_json(out / env.arm / "calibration" / "engineering.json", res)
            raise
        finally:
            log = odir / "train_log.jsonl"
            if log.is_file():
                (out / env.arm / "calibration" / "engineering").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(log, out / env.arm / "calibration" / "engineering" / f"{name}.jsonl")
            student = tr = None
            gc.collect()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    if old is None:
        os.environ.pop(MEMORY_PROBE_ENV, None)
    else:
        os.environ[MEMORY_PROBE_ENV] = old
    got = C.sha256_file(Path(env.init_ckpt) / "model.safetensors")
    res["init_after"] = {"model_safetensors_sha256": got,
                         "rule": "the persisted init re-hashed after the last case: the steps ran on copies"}
    res["init_unchanged"] = got == ctx["identity"]["inputs"]["init_model_safetensors_sha256"]
    res["problems"] = engineering_problems(res, arm=env.arm, ctx=ctx, weight=weight, excluded=excluded, root=root)
    C.write_json(out / env.arm / "calibration" / "engineering.json", res)
    return res


def _finite(x, *, positive: bool = False, nonneg: bool = False) -> bool:
    if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(float(x)):
        return False
    return (float(x) > 0) if positive else (float(x) >= 0) if nonneg else True


def engineering_problems(eng, *, arm: str, ctx: dict, weight, excluded, root: Path = C.REPO) -> list[str]:
    """Why an engineering record does not stand for ``arm`` (empty when it does) -- re-derived from the record, never
    its own ``problems`` or ``status``: round 1's `prep_driver.engineering_problems` (every registered case present and
    OK, exactly its registered number of steps with finite positive times, the registered worst-case batch, the device
    peaks), and the candidate's: its arm, a run of the session's chain, the session's identity; the objective its set
    and its lambda ``weight`` (the steps' own module weight too); each step's loss and gradient norm finite and its KD
    positions positive; the peaks finite with reserved >= allocated; each case's student the session's init (its
    fingerprint) and its trainer the derived terms; the persisted init unchanged after the steps."""
    from stages.multi_operator_initialization import prep_driver as PD
    if not isinstance(eng, dict) or not eng:
        return ["no engineering record"]
    bad = []
    if eng.get("schema") != ENGINEERING_SCHEMA:
        bad.append(f"the engineering record is {eng.get('schema')!r}, not {ENGINEERING_SCHEMA}")
    bad += PD.engineering_problems({**eng, "schema": PD.ENGINEERING_SCHEMA}, root)
    if eng.get("arm") != arm:
        bad.append(f"the engineering record is {eng.get('arm')!r}'s, not {arm}'s")
    if eng.get("run_id") not in set(ctx.get("allowed") or ()):
        bad.append(f"the engineering record was made by run {eng.get('run_id')!r}, not one of the session's chain")
    if eng.get("identity") != ctx.get("identity"):
        bad.append("the engineering record was made under another identity than the session's for this candidate")
    if not _finite(weight, positive=True) or not _finite(eng.get("weight"), positive=True) or \
            float(eng["weight"]) != float(weight):
        bad.append(f"the engineering weight {eng.get('weight')!r} is not the candidate's lambda {weight!r}")
    elif eng.get("objective") != objective(arm, float(weight), excluded, root):
        bad.append("the engineering objective is not the candidate's set and lambda")
    if (eng.get("excluded_terms") or None) != (RC.excluded_of(excluded) or None):
        bad.append(f"the engineering set {eng.get('excluded_terms')} is not the calibration's {RC.excluded_of(excluded)}")
    terms = RC.expected_terms(arm, excluded, root)["aux"]
    for name, c in (eng.get("cases") or {}).items():
        if c.get("status") != "OK":
            continue
        for i, x in enumerate(c.get("steps") or []):
            if not (_finite(x.get("loss"), positive=True) and _finite(x.get("grad_norm"), nonneg=True)
                    and _finite(x.get("module"), nonneg=True) and isinstance(x.get("kd_positions"), int)
                    and not isinstance(x.get("kd_positions"), bool) and x["kd_positions"] > 0):
                bad.append(f"{name}: step {i}'s loss, gradient norm, module term or KD positions are not valid")
            elif not _finite(x.get("module_weight")) or float(x["module_weight"]) != float(eng.get("weight") or 0):
                bad.append(f"{name}: step {i} ran the term at weight {x.get('module_weight')!r}, not the record's")
        a, r = c.get("peak_allocated_gib"), c.get("peak_reserved_gib")
        if not (_finite(a, positive=True) and _finite(r, positive=True) and float(r) >= float(a)) or \
                not _finite(c.get("device_free_gib_after"), nonneg=True):
            bad.append(f"{name}: the device peaks {a!r} / {r!r} (free {c.get('device_free_gib_after')!r}) are not valid")
        if c.get("init_fingerprint") != ctx.get("fingerprint"):
            bad.append(f"{name}: the case's student is not the session's init (its fingerprint)")
        if c.get("layout_terms") != terms:
            bad.append(f"{name}: the case's trainer built other terms than the candidate's set derives")
    if eng.get("init_unchanged") is not True:
        bad.append("the persisted init was not re-hashed unchanged after the engineering steps")
    return bad


def engineering_summary(eng: dict) -> dict:
    """Per case: status, steps, median step seconds, peaks, least free device memory (descriptive)."""
    out = {}
    for k, v in (eng.get("cases") or {}).items():
        secs = [float(x["seconds"]) for x in v.get("steps") or []]          #: in step order
        out[k] = {"status": v.get("status"), "steps": len(secs),
                  "median_step_seconds": statistics.median(secs) if secs else None,
                  "mean_step_seconds_after_first": statistics.fmean(secs[1:]) if len(secs) > 1 else None,
                  "step_seconds": secs,
                  "peak_allocated_gib": v.get("peak_allocated_gib"), "peak_reserved_gib": v.get("peak_reserved_gib"),
                  "device_free_gib_after": v.get("device_free_gib_after")}
    return out


# ---- resume --------------------------------------------------------------------------------------------------------

def takeover_spec(root: Path = C.REPO, rnd: R.Round = R.ROUND2):
    """This driver's takeover (`takeover.Spec`): the round's kind, its label, each candidate's directory as the
    reusable evidence; the earlier attempt's report and takeover record left behind."""
    from stages.multi_operator_initialization import takeover as T
    return T.Spec(kind=rnd.kinds["prep"], arm=rnd.label, restored_schema=RESTORED_SCHEMA, report_schema=REPORT_SCHEMA,
                  evidence=tuple(f"{a}/" for a in R2.arm_names(root, rnd)))


def take_over(resume: Path, out: Path, run_id: str | None = None, root: Path = C.REPO,
              rnd: R.Round = R.ROUND2) -> dict:
    from stages.multi_operator_initialization import takeover as T
    return T.take_over(resume, out, run_id, takeover_spec(root, rnd), error=DriverError)


# ---- the run -------------------------------------------------------------------------------------------------------

def run(out: Path, work: Path, device: str, status, run_id: str, deadline: float | None, vllm_python: str,
        report: dict, arms: list[str], root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> None:
    import torch
    from aadistill.models.teacher import load_teacher
    from stages.ffn_attention_allocation import build_driver as FB
    from stages.module_output_supervision import driver as MD
    from stages.module_output_supervision import numerics_resources as NR
    from stages.multi_operator_initialization import prep_driver as PD
    from stages.multi_operator_initialization import recal_driver as RD
    from stages.teacher_modes import full_search as FS
    trace = report.setdefault("memory_trace", [])
    allowed = {run_id, *(report.get("attempt_chain") or [])}

    def mark(label: str) -> None:
        trace.append(NR.snapshot(label, work))           #: the container's cgroup at each stage: a record, never a gate
        status.mark(label)
    Path(work).mkdir(parents=True, exist_ok=True)
    report["host"] = host(work, root, rnd=rnd)
    mark("HOST_OK")
    fetched = RD.fetch_pack(work)
    report["inputs"] = {"seconds": round(fetched["seconds"], 1), "pack_files_sha256": fetched["inputs"]}
    recs, todo = {}, []
    for arm in arms:
        p = out / arm / "init_record.json"
        rec = C.read_json(p) if p.is_file() else None
        if rec is not None and (rec.get("run_id") not in allowed or [
                x for x in R2.record_problems(arm, rec, root, smoke=_SMOKE_PLACEHOLDER) if "smoke" not in x]):
            report.setdefault("reuse_refused", {})[f"{arm}:init"] = "outside the chain or not legal"
            rec = None
        if rec is None:
            todo.append(arm)
        else:
            recs[arm] = rec
    if todo:
        start = fetch_start(work, root, rnd=rnd)
        report["start"] = {"seconds": start["seconds"], **start["identity"]}
        mark("INPUTS_FETCHED")
        teacher, root_rec = FS.load_root(device)
        if root_rec["root_teacher_sha256"] != R2S.round2(root, rnd)["teacher"]["root_teacher_sha256"]:
            raise DriverError("the loaded teacher is not the registered root")
        mark("TEACHER_LOADED")
        for arm in todo:                                 #: each candidate durable before the next is built
            b = build(arm, start, teacher, root_rec, work, out, device, run_id, status, root)
            mark(f"BUILT:{arm}")
            recs[arm] = persist(b, out, work, run_id, status, root, deadline=deadline)
            report.setdefault("builds", {})[arm] = {"run_id": run_id, "reused": False}
            mark(f"PERSISTED:{arm}")
        del teacher
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        mark("INPUTS_FETCHED")
    report["builds"] = {a: {"run_id": r["run_id"], "reused": a not in todo} for a, r in recs.items()}
    mark("BUILDS_DONE")
    report["gpu_before_smoke"] = FB.release_gpu()
    for arm in arms:
        sp = out / arm / "checks" / "vllm_smoke.json"
        sm = C.read_json(sp) if sp.is_file() else None
        if sm is None or R2.record_problems(arm, recs[arm], root, smoke=sm):
            sm = smoke(recs[arm], out, work, vllm_python, root)
        bad = R2.record_problems(arm, recs[arm], root, smoke=sm)
        report.setdefault("smoke", {})[arm] = {"status": "PASS" if not bad else "FAIL", "problems": bad}
        if bad:
            raise DriverError(f"{arm}: the built init is not legal: {bad}")
        mark(f"SMOKE_PASSED:{arm}")
    bad = MD.teacher_bytes_problems()
    if bad:
        raise DriverError("; ".join(bad))
    u = C.read_json(Path(root) / C.rel(R2.expected_plan_path(arms[0])))["units"][0]["config"]["teacher"]
    teacher, _tok, t_ident = load_teacher(u["model_id"], u["revision"], dtype=u["dtype"], device="cpu")
    report["calibration_teacher"] = t_ident if isinstance(t_ident, dict) else str(t_ident)
    impl = report["contract"]["implementation_sha256"]
    for arm in arms:
        env = load_env(arm, recs[arm], fetched, work, device, teacher, root)
        ident = {"inputs": env.inputs, "contract": impl, "student": env.identity["student"]}
        bad = RC.identity_problems(ident, arm, recs[arm], impl, root)
        if bad:
            raise DriverError(f"{arm}: the calibration identity is not the candidate's: {bad[:4]}")
        trainer_for(env, None, work / arm / "trainer" / "full", device, root)
        bad = PD.batch_problems(env, root)
        if bad:
            raise DriverError(f"{arm}: {'; '.join(bad)}")
        ctx = {"identity": ident, "allowed": allowed, "fingerprint": MD.fingerprint(env.student)}
        a = report.setdefault("calibration", {})[arm] = {"identity": ident, "fingerprint": ctx["fingerprint"]}
        a["full"] = passes(env, "full", out, device, run_id, status, ctx, {}, deadline, root)
        release(env, device)
        mark(f"FULL_PASSES_DONE:{arm}")
        o = RC.outlier_reading(arm, out, root, ctx=ctx)
        o.pop("_full", None)
        C.write_json(out / arm / "calibration" / "outliers.json", o)
        if o["problems"]:
            raise DriverError(f"{arm}: the outlier reading failed: {o['problems'][:4]}")
        excluded = {p: v for p, v in o["persistent"].items() if v}
        if excluded:
            trainer_for(env, excluded, work / arm / "trainer" / "robust", device, root)
            a["robust"] = passes(env, "robust", out, device, run_id, status, ctx, excluded, deadline, root)
            release(env, device)
            mark(f"ROBUST_PASSES_DONE:{arm}")
        o = RC.analyze_arm(arm, out, root, ctx=ctx)
        C.write_json(out / arm / "calibration" / "outliers.json", o)
        if o["problems"]:
            raise DriverError(f"{arm}: the calibration does not give a value: {o['problems'][:4]}")
        lam = float(o["lambda"]["value"])
        a["outliers"] = {"persistent": o["persistent"], "lambda": lam,
                         "lambda_status": "COMPUTED on the pod; frozen on the dev box by round2_calibration.py freeze"}
        ep = out / arm / "calibration" / "engineering.json"
        old = C.read_json(ep) if ep.is_file() else None
        why = engineering_problems(old, arm=arm, ctx=ctx, weight=lam, excluded=excluded, root=root) if old else None
        if old is not None and not why:
            a["engineering"] = {"reused": True, "run_id": old.get("run_id")}
        else:
            if why:
                a["engineering_reuse_refused"] = why[:4]
            eng = engineering(env, excluded or None, lam, work, out, device, ctx, run_id, root)
            a["engineering"] = {k: v["status"] for k, v in eng["cases"].items()}
            if eng["problems"]:
                raise DriverError(f"{arm}: the engineering steps are not complete: {eng['problems'][:4]}")
        mark(f"ENGINEERING_DONE:{arm}")
        release(env, device)
        del env
        gc.collect()


def completion_problems(out: Path, root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> dict:
    """Why the session is not complete on its secured files (empty when it is), every check the dev box's: the report
    COMPLETE; per candidate its init record legal with its smoke record and made by a run of the report's chain; its
    calibration standing under the session context (`round2_calibration.session_context`: the chain issued, the
    implementation issued, the identity the candidate's) -- every full and (for a non-empty set) robust record checked
    (`round2_calibration.analyze_arm`); its engineering record checked against the calibration's set and lambda
    (`engineering_problems`)."""
    out = Path(out)
    bad = {}
    rep = C.read_json(out / "report.json") if (out / "report.json").is_file() else {}
    if rep.get("status") != "COMPLETE":
        bad["report"] = f"the driver's report is {rep.get('status')!r}, not COMPLETE"
    allowed = {rep.get("run_id"), *(rep.get("attempt_chain") or [])} - {None}
    for arm in R2.arm_names(root, rnd):
        rp, sp = out / arm / "init_record.json", out / arm / "checks" / "vllm_smoke.json"
        if not rp.is_file():
            bad[f"{arm}:init"] = "no init record"
            continue
        rec = C.read_json(rp)
        probs = R2.record_problems(arm, rec, root, smoke=C.read_json(sp) if sp.is_file() else None)
        if probs or rec.get("run_id") not in allowed:
            bad[f"{arm}:init"] = probs or [f"made by {rec.get('run_id')}, outside the report's chain"]
            continue
        ctx, cb = RC.session_context(arm, out, rec, root)
        if cb:
            bad[f"{arm}:session"] = cb[:4]
            continue
        o = RC.analyze_arm(arm, out, root, ctx=ctx)
        if o["problems"]:
            bad[f"{arm}:calibration"] = o["problems"][:4]
            continue
        e = out / arm / "calibration" / "engineering.json"
        doc = C.read_json(e) if e.is_file() else None
        ep = engineering_problems(doc, arm=arm, ctx=ctx, weight=o["lambda"]["value"], excluded=o["persistent"],
                                  root=root)
        if ep:
            bad[f"{arm}:engineering"] = ep[:4]
    return bad


def _deadline(s: str | None) -> float | None:
    if not s:
        return None
    import calendar
    return float(calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ")))


def parser() -> argparse.ArgumentParser:
    """The driver's command line: exactly the arguments `depth_merge.session.command` passes a custom kind (``--run-id
    --out --work --status --device``, the kind's ``driver_args``, ``--session-deadline-utc``, ``--resume``)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=None)
    ap.add_argument("--status", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--vllm-python", default="/opt/vllm/bin/python")
    ap.add_argument("--arms", default=None, help="a subset of the round's candidates, comma-separated (default: all)")
    ap.add_argument("--session-deadline-utc", default=None)
    ap.add_argument("--resume", default=None, help="an earlier attempt's secured evidence (the launcher's .tgz)")
    ap.add_argument("--check-only", action="store_true", help="the contract alone ($0, any machine)")
    ap.add_argument("--round", type=int, default=2, help="the numbered round (rounds.py; the kind's driver_args)")
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    rnd = R.get(a.round)
    from aadistill.initialization.adapters import register_builtin_adapters
    #: a fresh process's adapter registry is empty (registration is explicit): the teacher's load (`full_search.
    #: load_root` -> `get_adapter("qwen3")`) and the checkpoint identity resolve through it (round 1's
    #: moi_prep_20261228_094253 died there)
    register_builtin_adapters()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"schema": REPORT_SCHEMA, "run_id": a.run_id, "started_utc": C.utc(), "status": "STARTED",
              "attempt_chain": []}

    class _Status:
        def mark(self, m: str) -> None:
            if a.status:
                with open(a.status, "a") as fh:
                    fh.write(f"{C.utc()} MARKER:{m}\n")
            print(f"MARKER:{m}", flush=True)
    status = _Status()
    ok = True
    try:
        report["contract"] = contract(rnd=rnd)
        status.mark("CONTRACT_OK")
        if a.check_only:
            report["status"] = "CONTRACT_OK"
            C.write_json(out / "report.json", report)
            return 0
        if not a.work:
            raise DriverError("--work is required for a run")
        if a.resume:
            got = take_over(Path(a.resume), out, a.run_id, rnd=rnd)
            report.update(resumed_from={k: got[k] for k in ("from", "archive_sha256", "source_run", "taken",
                                                            "reusable")},
                          attempt_chain=got["source_runs"])
            status.mark("RESUME_TAKEN_OVER")
        arms = [x for x in (a.arms or "").split(",") if x] or report["contract"]["arms"]
        if any(x not in report["contract"]["arms"] for x in arms):
            raise DriverError(f"--arms {arms} names a candidate outside the round {report['contract']['arms']}")
        report["arms"] = arms
        run(out, Path(a.work), a.device, status, a.run_id, _deadline(a.session_deadline_utc), a.vllm_python, report,
            arms, rnd=rnd)
        report["status"] = "COMPLETE"
    except BaseException as exc:  # noqa: BLE001
        ok = False
        report["status"] = "FAILED"
        report["error"] = {"error": repr(exc)[:2000], "traceback": traceback.format_exc()[-6000:]}
    report["finished_utc"] = C.utc()
    C.write_json(out / "report.json", report)
    status.mark("ALL_DONE" if ok else "RUN_FAILED")
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
