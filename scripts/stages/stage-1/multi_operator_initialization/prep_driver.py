#!/usr/bin/env python3
"""On-pod driver of MOI's preparation session (kind ``moi_prep``, one L40S): the hybrid's untrained initialization
built once from the ORIGINAL teacher (width -> depth, no recovery between them), made durable with its record, smoke-
loaded in vLLM, then its MOS coefficient's measurement on MOS's eight registered batches and the engineering steps that
measure its training memory and step time. Nothing is trained, saved as a trained model or selected by outcome.

    cd /workspace/aad && HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/stages/stage-1:scripts/stages/stage-0/calibration_volume \\
        /opt/train/bin/python scripts/stages/stage-1/multi_operator_initialization/prep_driver.py --run-id <run> \\
        --out <evidence> --work <scratch> --status <file> --device cuda --vllm-python /opt/vllm/bin/python \\
        [--resume <secured evidence>] [--session-deadline-utc <UTC>] [--check-only]

1. **Contract** ($0, also ``--check-only`` on the dev box): the structure, selection and recurrent config are this
   tree's derivation (`structure.py --check` in-process), the design is the derivation, the selection's FFN bitmasks
   are their recorded lists. **Host** (on the pod): the container's memory read from its cgroup, never the host's
   MemAvailable (MOS's `numerics_resources.container_memory`), and the container disk, each against `resource_plan`'s
   need -- the same derivation the runner's pre-setup admission reads (`launch.prep_admission`: setup's measured
   footprint plus that need), so a drawn container the admission accepts is one the gate accepts.
2. **Inputs**: FAA's untrained Q24 init and the A-MIX pack from the relay, re-hashed (MOS's `driver.fetch`): the Q24 bytes
   are the width step's reference, never a starting point.
3. **Build** (the teacher on the GPU in bf16, `full_search.load_root`): one `FrozenMapping` on the teacher -- every
   root block, the selection's FFN neurons and Q24's query heads -- materialized (FFN, then heads; both read the
   teacher): the width initialization (``structure.json :: hybrid.intermediate``), counted and never saved; then its
   kept blocks (``selection.json :: depth.kept``) copied verbatim (`frozen_mapping.keep_blocks`, U-FL's copy
   initialization) into a stock Qwen3 of those blocks, saved as one safetensors shard. Gates against the Q24 init's
   bytes: the kept blocks' attention tensors and norms, the FFN rows / columns of Q24's neurons inside the hybrid's kept
   set, the embedding and the final norm -- each bit for bit. The design's recurrent config over the saved weights:
   loaded as `RecurrentDepthForCausalLM` (every tensor its file's, each parameter once), a finite forward, and the
   module-output layout resolved on it against the teacher (one term per logical position and point).
4. **Durable**: the weights, the stock config and the mapping to the relay, re-downloaded and re-hashed, then
   ``<arm>/init_record.json`` COMPLETE (`inits.record_problems` must find nothing but the smoke check still to come).
5. **vLLM smoke**: the recurrent model (the plugin on the engine's PYTHONPATH) at the formal context, two greedy
   continuations, ``<arm>/checks/vllm_smoke.json`` bound to the weights and the recurrent config.
6. **Calibration**: the student in fp32 from the built init under the recurrent config, the teacher in bf16, the
   trainer with the hybrid's expected unit config (the term at the engineering weight 1.0 in the config only: the
   passes weigh the terms themselves); per registered batch (each one's blocks re-derived from the fetched pack under
   MOS's rule and refused unless they are MOS's) MOS's `driver.gradient_passes` through
   `train.objective_gradient` -- the trainer's own two-micro-batch accumulation, pre-clip, every optimizer step
   refused -- giving ``bb`` (0.25 CE + KD) and ``xx`` (the whole term) over the unique trainable parameters (a block
   executed at several logical layers holds ONE tensor per parameter, its gradient the sum over its calls);
   ``calibration/records/step_<n>.json`` per batch, the parameters' fingerprint unchanged.
7. **Engineering**: the calibration's student, trainer and their gradients released from the device first (no
   reference left in the run's environment), then real AdamW steps on a fresh throwaway copy per case, the hybrid with
   the term: MOS's typical steps (the stream's first batches) and its worst-case pair; step seconds, the trainer's
   memory probes, peaks, the device's least free memory and the term's host buffers. An out-of-memory error -- while
   the case's student or trainer loads, or in a step -- is that case's recorded status with its phase; every
   registered case is recorded (`engineering_problems`: the cases, their step counts, finite step times, the
   registered worst-case batch).

``--resume`` takes over an earlier attempt's secured evidence first (`take_over`): the launcher's archive (a gzip tar
with its manifest, `depth_merge.session.stage_resume`), its directory, or the session directory holding it; a missing
source, an unreadable archive, a manifest of another kind or arm, a file that does not re-hash to its manifest, or a
source holding none of this driver's evidence REFUSES -- never read as a fresh run. The earlier attempt's own files
(its report, takeover record and engineering) are left behind once their bytes and runs verify (`source_chain`:
the manifest's hashes, the source run's own records) and the runs they name are inherited; a durable init
record of this tree's identity is not rebuilt (its weights are fetched from their verified relay copy when the
calibration needs them), a passing smoke record is kept, a batch record made under THIS run's identity by a run of the
chain is reused. ``report.json`` is written on every path; COMPLETE only when every step is.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import shutil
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
from stages.multi_operator_initialization import inits as I  # noqa: E402

REPORT_SCHEMA = "aadistill.stage1.multi_operator_initialization.prep_report/v1"
STEP_SCHEMA = "aadistill.stage1.multi_operator_initialization.calibration_step/v1"
ENGINEERING_SCHEMA = "aadistill.stage1.multi_operator_initialization.engineering/v1"
GIB = 2 ** 30
#: the source files that compute the term, the recurrent model, the passes and this driver (the calibration's identity)
IMPLEMENTATION_FILES = ("src/aadistill/training/module_output.py", "src/aadistill/training/hidden_state.py",
                        "src/aadistill/training/train.py", "src/aadistill/initialization/adapters/recurrent_depth.py",
                        "scripts/stages/stage-1/module_output_supervision/driver.py",
                        "scripts/stages/stage-1/multi_operator_initialization/prep_driver.py")
#: the Q24 tensors a kept block j must equal at root block kept[j] (the attention step is Q24's own)
ATTENTION_TENSORS = ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                     "self_attn.o_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                     "input_layernorm.weight", "post_attention_layernorm.weight")


class DriverError(RuntimeError):
    pass


class Stop(RuntimeError):
    pass


def design(root: Path = C.REPO) -> dict:
    return C.read_json(Path(root) / C.rel(C.DESIGN))


def mos_diagnostic(root: Path = C.REPO) -> dict:
    return C.read_json(C.source_path("design", root))["diagnostic"]


def expected_plan(root: Path = C.REPO) -> dict:
    from stages.multi_operator_initialization import plans as P
    return C.read_json(P.hybrid_expected_path())


def implementation_identity(root: Path = C.REPO) -> dict:
    from aadistill.training import module_output as MO
    return {"objective": MO.OBJECTIVE_ID, "files_sha256": {f: C.sha256_file(Path(root) / f) for f in IMPLEMENTATION_FILES}}


def run_identity(inputs: dict, root: Path = C.REPO) -> dict:
    return {"design_sha256": C.sha256_file(Path(root) / C.rel(C.DESIGN)), "implementation": implementation_identity(root),
            "inputs": dict(inputs)}


# ---- 1. contract and host --------------------------------------------------------------------------------------------

def contract(root: Path = C.REPO) -> dict:
    """The records this session builds from are this tree's derivations (module docstring, 1)."""
    from stages.multi_operator_initialization import design as D
    from stages.multi_operator_initialization import structure as ST
    table = C.ffn_scores_path(root).is_file()          #: the dev box holds FAA's score table; a pod does not
    doc, sel, text = ST.build(root, with_selection=table)
    files = [(C.STRUCTURE, ST.render(doc)), (C.RECURRENT_CONFIG, text)] + ([(C.SELECTION, ST.render(sel))] if table else [])
    bad = [C.rel(p) for p, t in files if (Path(root) / C.rel(p)).read_text() != t]
    bad += ST.selection_problems(C.read_json(Path(root) / C.rel(C.SELECTION)))
    bad += package_problems(root)
    for p, fn in D.FILES.values():
        if (Path(root) / C.rel(p)).read_text() != C.dumps(fn(root)):
            bad.append(C.rel(p))
    if bad:
        raise DriverError(f"not this tree's derivation: {bad}")
    kept = ST.kept_lists(C.read_json(Path(root) / C.rel(C.SELECTION)))
    return {"derivations": ("structure, selection, recurrent config and both designs re-derived equal" if table else
                            "structure, recurrent config and both designs re-derived equal; the selection consistent "
                            "(its FFN lists decode to their sha256: no score table on this machine)"),
            "ffn_lists": len(kept), "ffn_width": len(kept[0]), "selection_sha256": C.sha256_file(Path(root) / C.rel(C.SELECTION)),
            "structure_sha256": C.sha256_file(Path(root) / C.rel(C.STRUCTURE))}


#: the MOS numerics registration this plan reuses unchanged: setup's measured footprint at the gate, the host and disk
#: margins, setup's disk bound, the fetched bytes and the pack's arrays
NUMERICS = "configs/stages/stage-1/module_output_supervision/numerics.json"
REUSED_INPUTS = ("setup_gate_usage_bytes", "margin_bytes", "disk_margin_bytes", "fetch_bytes", "pack_train_bytes")
TEACHER_IDENTITY = "configs/stages/stage-2/teacher_modes/teacher_identity.json"
#: sessions whose driver read the container disk right after setup and before any fetch (total less free = what setup
#: left on it, the teacher's weights included): MOS numerics' gate, and every MOI prep session's own gate
SETUP_DISK_RECORDS = ("logs/stages/stage-1/module_output_supervision/runs/mos_numerics_20261226_170807/evidence/"
                      "module_output_supervision_numerics/report.json :: disk",)


def setup_disk_measured(root: Path = C.REPO) -> dict:
    """Setup's footprint on the container disk, MEASURED: the largest total-less-free any recorded session read at its
    gate before fetching (`SETUP_DISK_RECORDS`, then each MOI prep run's ``host.disk``). It holds the teacher's
    weights: never add the teacher beside it."""
    rows = []
    for spec in SETUP_DISK_RECORDS:
        rel, key = spec.split(" :: ")
        d = C.read_json(Path(root) / rel)[key]
        rows.append({"record": rel, "used_bytes": int(d["total_bytes"]) - int(d["free_bytes"])})
    for rp in sorted((Path(root) / C.rel(C.LOGS) / "runs").glob("*/evidence/report.json")):
        d = ((C.read_json(rp).get("host") or {}).get("disk") or {})
        if d.get("total_bytes") and d.get("free_bytes") is not None:
            rows.append({"record": C.rel(rp), "used_bytes": int(d["total_bytes"]) - int(d["free_bytes"])})
    top = max(rows, key=lambda r: r["used_bytes"])
    return {"value": top["used_bytes"], "readings": rows,
            "source": f"MEASURED: {top['record']} (container disk total less free at the driver's gate, before any "
                      "fetch; the largest of the recorded readings; it includes the teacher's weights setup downloads)"}


def resource_inputs(root: Path = C.REPO) -> dict:
    """Every input of `resource_plan`, each with its value and source: the reused MOS registration (measured or
    assumed there, as it says), the teacher's shard bytes from its identity record, the hybrid's sizes from
    ``structure.json`` and its unit config, and the round's own assumption (``round.json :: prep.resources.assumed``)."""
    mos = C.read_json(Path(root) / NUMERICS)["resources"]["inputs"]
    st = C.read_json(Path(root) / C.rel(C.STRUCTURE))["hybrid"]
    fin = st["final"]
    u = expected_plan(root)["units"][0]["config"]
    t = C.read_json(Path(root) / TEACHER_IDENTITY)
    points = design(root)["arms"][C.hybrid_arm(root)]["module_output"]["config"]["points"]
    n_log = int(st["depth"]["n_logical_layers"])
    out = {k: {"value": int(mos[k]["value"]), "source": f"REUSED from {NUMERICS} :: resources.inputs.{k}: "
                                                         + mos[k]["source"]} for k in REUSED_INPUTS}
    sd = setup_disk_measured(root)
    out["setup_disk_bytes"] = {"value": int(sd["value"]), "source": sd["source"]}
    out.update(
        teacher_bf16_bytes={"value": int(sum(int(x["size_bytes"]) for x in t["weight_shards"])),
                            "source": f"MEASURED: {TEACHER_IDENTITY} :: weight_shards size_bytes (the teacher loads "
                                      "on the host in bfloat16 before it moves: the build's and the calibration's)"},
        init_bf16_bytes={"value": int(fin["checkpoint_bytes"]["init_bf16"]),
                         "source": "DERIVED: structure.json :: hybrid.final.checkpoint_bytes.init_bf16 (the built "
                                   "blocks' state dict on the host for the gates, and the saved file's page cache)"},
        student_fp32_bytes={"value": int(fin["checkpoint_bytes"]["final_fp32"]),
                            "source": "DERIVED: 4 x structure.json :: hybrid.final.num_parameters (a student loads in "
                                      "float32 on the host before the trainer moves it)"},
        trainable_fp32_bytes={"value": 4 * int(fin["trainable_parameters"]),
                              "source": "DERIVED: 4 x structure.json :: hybrid.final.trainable_parameters (MOS's "
                                        "gradient passes stage fp32 gradient sets on the host: two at once)"},
        width={"value": int(fin["geometry"]["hidden_size"]), "source": "DERIVED: the residual width"},
        point_terms={"value": n_log, "source": "DERIVED: one point's terms, one per logical position (the "
                                               "calibration's first module pass, attention, sizes the host buffers)"},
        terms={"value": n_log * len(points), "source": f"DERIVED: {n_log} logical positions x {len(points)} points (the "
                                                       "joint term of the aux pass and of every training step)"},
        max_rows={"value": int(u["batch"]["micro_blocks"]) * (int(u["block_len"]) - 1),
                  "source": "DERIVED: the unit's batch.micro_blocks x (block_len - 1): `train.Trainer`'s HostBuffers max_rows"},
        **{k: dict(v) for k, v in C.round_doc(root)["prep"]["resources"]["assumed"].items()})
    return out


def resource_plan(root: Path = C.REPO) -> dict:
    """The host objects alive at once per stage of this driver, ABOVE the process's own usage when the gate reads the
    container (MOS numerics' accounting: page cache counted as used, the pinned allocator's power-of-two blocks, a
    freed pinned block kept cached and reused only by a request of its own size), and the disk objects. The need is
    the peak stage plus the margin; the container the pre-setup admission demands is setup's measured footprint plus
    that need -- one derivation for both. Bytes throughout; pure arithmetic over `resource_inputs`."""
    from stages.module_output_supervision import numerics_resources as NR
    x = resource_inputs(root)
    v = {k: int(i["value"]) for k, i in x.items()}
    w, rows = v["width"], v["max_rows"]
    attention_pass = [NR._pow2(v["point_terms"] * rows * w * 2)] * 2        #: teacher targets, student rows (bf16)
    joint = [NR._pow2(v["terms"] * rows * w * 2)] * 2
    cached = list(attention_pass)
    pinned = NR._pinned_worst(cached, joint)                                 #: the aux pass grows both buffers
    pinned_after = NR._pinned_worst(cached, joint)                           #: an engineering trainer reuses them
    fetch, init, pack = v["fetch_bytes"], v["init_bf16_bytes"], v["pack_train_bytes"]
    stages = {
        "fetch": {"fetched_files_page_cache": fetch},
        "build_teacher_load": {"fetched_files_page_cache": fetch, "teacher_bfloat16_on_host": v["teacher_bf16_bytes"]},
        "build_save_and_gates": {"fetched_files_page_cache": fetch, "blocks_state_dict_on_host": init,
                                 "saved_init_page_cache": init},
        "vllm_smoke": {"fetched_files_page_cache": fetch, "saved_init_page_cache": init,
                       "vllm_processes": v["vllm_smoke_host_bytes"]},
        "calibration_load": {"fetched_files_page_cache": fetch, "saved_init_page_cache": init,
                             "student_float32_on_host": v["student_fp32_bytes"],
                             "teacher_bfloat16_on_host": v["teacher_bf16_bytes"], "pack_train_arrays": pack},
        "calibration_passes": {"fetched_files_page_cache": fetch, "saved_init_page_cache": init,
                               "pack_train_arrays": pack, "pinned_host_buffers": pinned,
                               "gradient_staging_two_sets": 2 * v["trainable_fp32_bytes"]},
        "engineering_case_load": {"fetched_files_page_cache": fetch, "saved_init_page_cache": init,
                                  "pack_train_arrays": pack, "pinned_host_buffers_cached": pinned_after,
                                  "student_float32_on_host": v["student_fp32_bytes"]}}
    totals = {k: sum(s.values()) for k, s in stages.items()}
    peak = max(totals, key=totals.get)
    need = totals[peak] + v["margin_bytes"]
    disk_peak = fetch + 2 * init                     #: the fetched inputs, the saved init, the relay put's verify copy
    disk_need = disk_peak + v["disk_margin_bytes"]
    return {"inputs": x, "host_stages_bytes": stages, "host_stage_totals_bytes": totals, "host_peak_stage": peak,
            "host_need_bytes": need, "container_min_bytes": v["setup_gate_usage_bytes"] + need,
            "disk": {"peak_bytes": disk_peak, "need_free_bytes": disk_need,
                     "quota_need_bytes": v["setup_disk_bytes"] + disk_need,
                     "rule": "the fetched Q24 init and pack, the saved init and the relay put's verification download "
                             "of it (a temporary copy under the work directory), with the reused disk margin; a "
                             "resumed attempt fetches the init instead of building it (the same bytes)"},
            "rule": "the driver's gate demands host_need_bytes of the container's headroom (its cgroup limit less its "
                    "usage, setup's page cache counted as used) and disk.need_free_bytes free; the runner's admission "
                    "demands container_min_bytes of the drawn container (memoryInGb, read as 10^9 bytes) before "
                    "setup; the kind's Container Disk is at least disk.quota_need_bytes"}


def host(work: Path, root: Path = C.REPO) -> dict:
    from stages.module_output_supervision import numerics_resources as NR
    plan = resource_plan(root)
    mem = NR.container_memory()
    disk = NR.disk_state(work)
    bad = NR.memory_problems(mem, plan["host_need_bytes"]) + NR.disk_problems(disk, plan["disk"]["need_free_bytes"])
    if bad:
        raise Stop("; ".join(bad))
    return {"memory": {k: mem[k] for k in ("cgroup", "limit_bytes", "current_bytes", "headroom_bytes")},
            "disk": {k: disk[k] for k in ("total_bytes", "free_bytes")},
            "need": {"host_bytes": plan["host_need_bytes"], "disk_free_bytes": plan["disk"]["need_free_bytes"],
                     "peak_stage": plan["host_peak_stage"]}}


# ---- 3. build -----------------------------------------------------------------------------------------------------

def mapping_of(root_rec: dict, root: Path = C.REPO):
    """The width step's mapping on the teacher: every root block, the selection's FFN neurons and Q24's heads."""
    from aadistill.initialization.planning import frozen_mapping as FM
    from stages.multi_operator_initialization import structure as ST
    sel = C.read_json(Path(root) / C.rel(C.SELECTION))
    n = int(sel["n_root_blocks"])
    kept = ST.kept_lists(sel)
    heads = {int(b): tuple(int(h) for h in v) for b, v in sel["attention"]["query_heads"].items()}
    return FM.FrozenMapping(
        root={"model": design(root)["teacher"]["model"], "revision": design(root)["teacher"]["revision"],
              "root_teacher_sha256": root_rec["root_teacher_sha256"]},
        n_root_blocks=n, kept_blocks=tuple(range(n)), ffn_neurons={b: tuple(kept[b]) for b in range(n)},
        query_heads=heads, width=None,
        provenance={"arm": C.hybrid_arm(root), "selection_sha256": C.sha256_file(Path(root) / C.rel(C.SELECTION)),
                    "rule": "the width step (FFN + attention, each selected on the original teacher); the depth step "
                            "keeps selection.json :: depth.kept of the width model's blocks, copied verbatim"}), kept


def save_mapping(mapping, directory: Path) -> tuple:
    """The width step's mapping saved and loaded back under the content digest save recorded, with its file manifest
    (SOB1's `phase1_driver.save_mapping` WITHOUT its design lookup: that one asks SOB1's bound design whether the arm
    declares a residual-width projection, and an MOI arm is in no SOB1 design -- moi_prep_20261228_103258 failed
    there). MOI declares none: the mapping must hold no width projection and owns ``mapping.json`` only."""
    from aadistill.initialization.planning import frozen_mapping as FM
    saved = FM.save(mapping, directory)
    back = FM.load(directory, expected_content_digest=saved["content_digest"])
    if saved.get("width") is not None or saved.get("tensor_file") is not None:
        raise DriverError("the width step's mapping holds a residual-width projection; MOI declares none")
    p = Path(directory) / FM.MAPPING_FILE
    if not p.is_file():
        raise DriverError(f"the saved mapping lacks {FM.MAPPING_FILE} in {directory}")
    return back, {"content_digest": saved["content_digest"], "width_projection": False, "files": [FM.MAPPING_FILE],
                  "files_sha256": {FM.MAPPING_FILE: C.sha256_file(p)}}


def package_problems(root: Path = C.REPO) -> list[str]:
    """The smoke check packages the init through SOB1's `common.package`, which reads SOB1's design (unbound here):
    its package rule and teacher must be MOI's design's, or the smoke would read another protocol."""
    from stages.single_operator_budget import common as SC
    d, m = SC.design(), design(root)
    bad = []
    if d["evaluation"]["protocol"]["package"] != m["evaluation"]["protocol"]["package"]:
        bad.append("SOB1's package rule is not MOI's design's")
    if {k: d["teacher"][k] for k in ("model", "revision", "identity")} != \
            {k: m["teacher"][k] for k in ("model", "revision", "identity")}:
        bad.append("SOB1's teacher is not MOI's design's")
    return bad


def q24_gates(child_sd: dict, q24_file: Path, kept_layers: list[int], ffn_kept: list[list[int]],
              q24_ffn: list[list[int]]) -> dict:
    """The width step against FAA's untrained Q24 bytes (module docstring, 3), bit for bit."""
    import torch
    from safetensors import safe_open
    att, neur, outside = [], [], []
    with safe_open(str(q24_file), framework="pt") as f:
        names = set(f.keys())

        def q(name):
            return f.get_tensor(name if name in names else name.removeprefix("model."))
        for j, r in enumerate(kept_layers):
            for t in ATTENTION_TENSORS:
                if not torch.equal(child_sd[f"model.layers.{j}.{t}"], q(f"model.layers.{r}.{t}")):
                    att.append(f"{j}<-{r}:{t}")
            pos = {n: i for i, n in enumerate(ffn_kept[r])}
            idx = torch.tensor([pos[n] for n in q24_ffn[r]], dtype=torch.long)
            for t, dim in (("mlp.gate_proj.weight", 0), ("mlp.up_proj.weight", 0), ("mlp.down_proj.weight", 1)):
                got = child_sd[f"model.layers.{j}.{t}"].index_select(dim, idx)
                if not torch.equal(got, q(f"model.layers.{r}.{t}")):
                    neur.append(f"{j}<-{r}:{t}")
        for t in ("model.embed_tokens.weight", "model.norm.weight"):
            if not torch.equal(child_sd[t], q(t)):
                outside.append(t)
    return {"attention_equals_q24": {"equal": not att, "blocks": len(kept_layers), "tensors": len(ATTENTION_TENSORS),
                                     "differing": att[:8]},
            "q24_neurons_equal_q24": {"equal": not neur, "neurons_per_block": len(q24_ffn[0]), "differing": neur[:8]},
            "outside_blocks_equal_q24": {"equal": not outside, "differing": outside}}


def build(out: Path, work: Path, device: str, run_id: str, status, q24_dir: Path, root: Path = C.REPO) -> dict:
    """Steps 3-4 (module docstring). Returns the init record."""
    import torch
    from aadistill.initialization.adapters import QWEN3_ADAPTER as adapter
    from aadistill.initialization.adapters.families import register_custom_model_families
    from aadistill.initialization.planning import frozen_mapping as FM
    from aadistill.training import module_output as MO
    from stages.reasoning_inheritance.driver import _gpu_peak, _ident_record
    from stages.single_operator_budget import phase1_driver as P1
    from stages.teacher_modes import full_search as FS
    from stages.teacher_parent_initialization import init_driver as TI
    from stages.multi_operator_initialization import structure as ST
    arm = C.hybrid_arm(root)
    st = C.read_json(Path(root) / C.rel(C.STRUCTURE))["hybrid"]
    sel = C.read_json(Path(root) / C.rel(C.SELECTION))
    d = design(root)
    a = {"arm": arm, "run_id": run_id, "started_utc": C.utc()}
    t0 = time.time()
    teacher, root_rec = FS.load_root(device)
    a["root_teacher"] = root_rec
    a["seconds_teacher"] = round(time.time() - t0, 1)
    if root_rec["root_teacher_sha256"] != d["teacher"]["root_teacher_sha256"]:
        raise DriverError("the loaded teacher is not the design's root")
    status.mark("TEACHER_LOADED")
    mapping, ffn_kept = mapping_of(root_rec, root)
    bad = FM.problems(mapping, root_spec=adapter.spec_of(teacher))
    if bad:
        raise DriverError(f"the width mapping is malformed: {bad}")
    prod = work / arm / "products"
    mapping, a["mapping"] = save_mapping(mapping, prod / "mapping")
    width, roots = FM.materialize(adapter, teacher, mapping, blocks="all", non_depth=True, seed=0)
    n_mid = int(sum(p.numel() for p in width.parameters()))
    spec = adapter.spec_of(width)
    a["intermediate"] = {"num_parameters": n_mid, "persisted": False,
                         "geometry": {k: int(spec[k]) for k in ("num_hidden_layers", "num_attention_heads",
                                                                "intermediate_size")},
                         "matches_structure": n_mid == st["intermediate"]["num_parameters"]}
    if not a["intermediate"]["matches_structure"]:
        raise DriverError(f"the width step has {n_mid:,} parameters, the structure's intermediate "
                          f"{st['intermediate']['num_parameters']:,}")
    tcfg = teacher.config
    del teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    kept_layers = list(sel["depth"]["kept"])
    child = FM.keep_blocks(adapter, width, kept_layers, seed=0)
    del width
    ckpt = prod / "init"
    ident = TI._save(adapter, child, ckpt)
    cspec = adapter.spec_of(child)
    geo = {k: (bool(cspec[k]) if k == "tie_word_embeddings" else int(cspec[k]))
           for k in ("head_dim", "hidden_size", "intermediate_size", "num_attention_heads", "num_hidden_layers",
                     "num_key_value_heads", "tie_word_embeddings", "vocab_size")}
    n = int(sum(p.numel() for p in child.parameters()))
    a["checkpoint"] = {**_ident_record(ident), "geometry": geo, "num_parameters": n,
                       "files_sha256": P1.checkpoint_files(ident, ckpt), "root_blocks": kept_layers}
    want = {k: v for k, v in st["final"]["geometry"].items() if k != "num_parameter_blocks"} | {
        "num_hidden_layers": st["final"]["geometry"]["num_parameter_blocks"]}
    if geo != want or n != st["final"]["num_parameters"] or len(ident.shards) != 1:
        raise DriverError(f"the hybrid's blocks are {geo}, {n:,} parameters: not the structure's {want}")
    sd = {k: v.detach().to("cpu") for k, v in child.state_dict().items()}
    del child
    q24_ffn = ST.kept_lists(sel, "q24")
    a["gates"] = q24_gates(sd, q24_dir / "model.safetensors", kept_layers, ffn_kept, q24_ffn)
    if not all(g["equal"] for g in a["gates"].values()):
        raise DriverError(f"the width step is not Q24's: {a['gates']}")
    del sd
    status.mark("GATES_PASSED")
    rdir = recurrent_dir(ckpt, work / arm / "recurrent")
    register_custom_model_families()
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(str(rdir), dtype=torch.bfloat16).to(device)
    m.config.use_cache = False
    ids = torch.arange(1, 65, device=device).unsqueeze(0)
    with torch.no_grad():
        fin = bool(torch.isfinite(m(input_ids=ids).logits).all().item())
    params = list(m.parameters())
    a["reload"] = {"recurrent_forward_finite": fin, "parameters_once": len(params) == len({id(p) for p in params}),
                   "num_parameters": int(sum(p.numel() for p in params)),
                   "logical_layers": int(m.config.num_hidden_layers),
                   "parameter_blocks": int(m.config.num_parameter_blocks)}
    from transformers import Qwen3ForCausalLM
    with torch.device("meta"):                     #: the layout reads the teacher's modules, never its values
        t2 = Qwen3ForCausalLM(tcfg)
    lay = MO.resolve(d["arms"][arm]["module_output"]["config"] | {"weight": 1.0}, m, t2)
    a["reload"]["module_output_layout"] = {"terms": len(lay.terms), "logical_layers": len(lay.layers),
                                           "schedule": list(lay.schedule)}
    del m, t2, lay
    gc.collect()
    if not fin:
        raise DriverError("the reloaded recurrent model gives non-finite logits")
    a["gpu_peak"] = _gpu_peak(device)
    a["finished_utc"] = C.utc()
    C.write_json(out / arm / "records" / "build.json", a)
    status.mark("INIT_BUILT")
    return persist(a, out, work, run_id, status, root)


def recurrent_dir(ckpt: Path, dest: Path, root: Path = C.REPO) -> Path:
    """The saved weights (linked, never copied) under the design's recurrent config: the model the plan trains."""
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for f in Path(ckpt).iterdir():
        if f.name != "config.json":
            os.symlink(f.resolve(), dest / f.name)
    (dest / "config.json").write_text((Path(root) / C.rel(C.RECURRENT_CONFIG)).read_text())
    return dest


def persist(a: dict, out: Path, work: Path, run_id: str, status, root: Path = C.REPO, put=None) -> dict:
    """Step 4: the products to the relay (``put`` for a test), each group verified by its re-downloaded hashes; then
    the init record, written only when `inits.record_problems` finds nothing but the smoke check still to run."""
    from stages.teacher_parent_initialization import relay as R
    put = put or (lambda payload, timeout_s: R.run_online("put", payload, timeout_s=timeout_s))
    arm = a["arm"]
    prod = work / arm / "products"
    groups = {"init": {f"init/{k}": v for k, v in a["checkpoint"]["files_sha256"].items()},
              "mapping": {f"mapping/{k}": v for k, v in a["mapping"]["files_sha256"].items()}}
    prefix = f"{C.round_doc(root)['storage']['relay_prefix_root']}/{arm}/init/{a['mapping']['content_digest'][:16]}"
    relay = {}
    for name, files in groups.items():
        local = {k: prod / k for k in files}
        nbytes = sum(p.stat().st_size for p in local.values())
        res = put({"files": {k: str(v) for k, v in local.items()}, "prefix": prefix,
                   "message": f"MOI {arm} {run_id}: {name}", "scratch": str(work)},
                  max(3600.0, nbytes / 2.6e6 * 1.25 + 600))
        relay[name] = res
        if not (res.get("verified") is True and res.get("files_sha256") == files):
            C.write_json(out / arm / "records" / "relay.json", relay)
            raise DriverError(f"the relay copy of {name} is not its manifest verified: {str(res)[:600]}")
        status.mark(f"RELAY_OK:{name}")
    C.write_json(out / arm / "records" / "relay.json", relay)
    dep = C.read_json(Path(root) / C.rel(C.STRUCTURE))["hybrid"]["depth"]
    rec = {"schema": I.SCHEMA, "status": "COMPLETE", "arm": arm, "run_id": run_id,
           "root_teacher": a["root_teacher"], "checkpoint": a["checkpoint"], "intermediate": a["intermediate"],
           "mapping": a["mapping"], "gates": a["gates"], "reload": a["reload"],
           "execution": {"config": {"path": C.rel(C.RECURRENT_CONFIG),
                                    "sha256": C.sha256_file(Path(root) / C.rel(C.RECURRENT_CONFIG))},
                         **{k: dep[k] for k in I.EXECUTION_KEYS}},
           "relay": relay, "round_sha256": C.sha256_file(Path(root) / C.rel(C.ROUND)),
           "selection_sha256": C.sha256_file(Path(root) / C.rel(C.SELECTION)),
           "structure_sha256": C.sha256_file(Path(root) / C.rel(C.STRUCTURE)),
           "checks": {"vllm_smoke": f"{arm}/checks/vllm_smoke.json (bound to these weights and the recurrent config)"},
           "finished_utc": C.utc()}
    bad = [b for b in I.record_problems(arm, rec, root, smoke=_SMOKE_PLACEHOLDER) if "smoke" not in b]
    if bad:
        raise DriverError(f"the init record would not be legal: {bad}")
    C.write_json(out / arm / "init_record.json", rec)
    status.mark("INIT_RECORD_WRITTEN")
    return rec


#: `persist` checks the record before the smoke check exists: every other condition, the smoke's own after step 5
_SMOKE_PLACEHOLDER = {"returncode": None}


# ---- 5. smoke -----------------------------------------------------------------------------------------------------

def smoke(rec: dict, out: Path, work: Path, vllm_python: str, root: Path = C.REPO) -> dict:
    """Step 5: FAA's smoke check on the recurrent model, the plugin on the engine's PYTHONPATH (the evaluation
    runner's rule for a recurrent arm, `depth_merge.train_driver`)."""
    from shared.rollout.vllm_plugin_path import vllm_plugin_pythonpath
    from stages.ffn_attention_allocation import build_driver as FB
    arm = rec["arm"]
    ckpt = local_init(rec, work, root)
    rdir = recurrent_dir(ckpt, work / arm / "recurrent_smoke", root)
    ctx = int(design(root)["evaluation"]["protocol"]["context"]["tokens"])
    keep = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = vllm_plugin_pythonpath(REPO, keep)
    try:
        res = FB.vllm_smoke(rdir, work / arm, vllm_python, ctx)
    finally:
        if keep is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = keep
    res.update(weights_sha256=rec["checkpoint"]["files_sha256"]["model.safetensors"],
               config_sha256=rec["execution"]["config"]["sha256"], plugin=True, utc=C.utc())
    C.write_json(out / arm / "checks" / "vllm_smoke.json", res)
    return res


def local_init(rec: dict, work: Path, root: Path = C.REPO) -> Path:
    """The built init on this pod, re-hashed; fetched from its verified relay copy when another attempt built it."""
    from stages.teacher_parent_initialization import relay as R
    arm = rec["arm"]
    ckpt = work / arm / "products" / "init"
    want = rec["checkpoint"]["files_sha256"]

    def here() -> bool:
        return all((ckpt / k).is_file() and C.sha256_file(ckpt / k) == v for k, v in want.items())
    if not here():
        r = rec["relay"]["init"]
        got = R.run_online("get", {"record": {"relay": r["relay"], "prefix": r["prefix"],
                                              "files_sha256": r["files_sha256"], "verified": True},
                                   "dest": str(work / arm / "fetched")}, timeout_s=3600)
        if got.get("error") or not got.get("verified", True):
            raise DriverError(f"the init's relay copy did not arrive: {str(got)[:400]}")
        ckpt = work / arm / "fetched" / "init"
        if not all(C.sha256_file(ckpt / k) == v for k, v in want.items()):
            raise DriverError("the fetched init is not the record's bytes")
    return ckpt


# ---- 6. calibration -----------------------------------------------------------------------------------------------

def unit_config(weight: float, *, student_path: str, out_dir: str, root: Path = C.REPO) -> dict:
    """The hybrid's expected unit config with ``weight`` (the config only: a valid number the trainer needs) and local
    paths; no save points, no validation."""
    u = expected_plan(root)["units"][0]
    cfg = copy.deepcopy(u["config"])
    cfg["student_path"], cfg["out_dir"] = student_path, out_dir
    cfg.pop("lineage", None)
    cfg["loss"]["module_output"]["weight"] = float(weight)
    cfg["checkpoint"] = {**cfg["checkpoint"], "save_every": 0}
    cfg["intervals"] = {**cfg["intervals"], "eval_every": 0}
    return cfg


def load_calibration(rec: dict, fetched: dict, work: Path, device: str, root: Path = C.REPO) -> SimpleNamespace:
    import torch
    from aadistill.data.ladder import ladder_blocks
    from aadistill.infrastructure.env import set_determinism
    from aadistill.initialization.adapters.families import register_custom_model_families
    from aadistill.models.teacher import load_teacher
    from aadistill.training.train import Trainer
    from stages.module_output_supervision import driver as MD
    from transformers import AutoModelForCausalLM
    bad = MD.teacher_bytes_problems()
    if bad:
        raise Stop("; ".join(bad))
    u = expected_plan(root)["units"][0]
    rdir = recurrent_dir(local_init(rec, work, root), work / rec["arm"] / "recurrent_student", root)
    register_custom_model_families()
    set_determinism(int(u["config"]["seed"]))

    def make_student():
        return AutoModelForCausalLM.from_pretrained(str(rdir), dtype=torch.float32)
    student = make_student()
    ident = MD.student_identity(student, rdir)
    t = u["config"]["teacher"]
    teacher, _tok, t_ident = load_teacher(t["model_id"], t["revision"], dtype=t["dtype"], device="cpu")
    train, _val, _stats = ladder_blocks(fetched["pack_dir"], u["config"]["rung"], n_val=u["config"].get("val_blocks", 16))
    w = float(mos_diagnostic(root)["engineering"]["weight"])
    cfg = unit_config(w, student_path=str(rdir), out_dir=str(work / "trainer" / "calibration"), root=root)
    tr = Trainer(cfg, student, train, None, teacher=teacher, device=device)
    MD.guard(tr)
    inputs = {"init_model_safetensors_sha256": rec["checkpoint"]["files_sha256"]["model.safetensors"],
              "recurrent_config_sha256": rec["execution"]["config"]["sha256"],
              "pack_files_sha256": dict(fetched["inputs"]["pack_files_sha256"]),
              "teacher_weights_sha256": dict(u["config"]["lineage"]["teacher"]["weights_sha256"])}
    return SimpleNamespace(student=student, teacher=teacher, train=train, trainer=tr, rdir=rdir, cfg=cfg,
                           make_student=make_student, make_trainer=Trainer, inputs=inputs,
                           identity={"student": ident, "teacher": t_ident})


def batch_problems(env, root: Path = C.REPO) -> list[str]:
    """MOS's registered batches and worst-case pair against the ones the fetched pack gives under the same rule."""
    from aadistill.training.train import _unpack_blocks
    from stages.module_output_supervision import design as MDES
    diag = mos_diagnostic(root)
    ids, mask, content, _pos = _unpack_blocks(env.train)
    got = MDES.registered_batches(ids, mask, content, env.cfg, int(diag["batches"]["n"]),
                                  diag["engineering"]["worst_case_rule"])
    want = diag["batches"]["block_indices"]
    bad = []
    if [{k: b[k] for k in ("step", "block_indices", "kd_total")} for b in got["batches"]] != \
            [{k: b[k] for k in ("step", "block_indices", "kd_total")} for b in want]:
        bad.append("the fetched pack's batches under the hybrid's unit config are not MOS's registered batches")
    if got["worst_case"]["block_indices"] != diag["engineering"]["worst_case"]["block_indices"]:
        bad.append("the fetched pack's worst-case pair is not MOS's")
    return bad


def step_path(out: Path, step: int) -> Path:
    return Path(out) / "calibration" / "records" / f"step_{step:05d}.json"


def calibrate(env, out: Path, device: str, run_id: str, status, ident: dict, deadline: float | None,
              root: Path = C.REPO, *, allowed: set | None = None) -> dict:
    """Step 6: MOS's gradient passes per registered batch; each record written when it completes. A record already
    here is reused only when it was made under THIS identity by a run of the attempt chain (``allowed``)."""
    allowed = set(allowed or ()) | {run_id}
    from stages.module_output_supervision import driver as MD
    diag = mos_diagnostic(root)
    before = MD.fingerprint(env.student)
    done = {}
    for b in diag["batches"]["block_indices"]:
        s = int(b["step"])
        p = step_path(out, s)
        if p.is_file():
            old = C.read_json(p)
            if old.get("identity") == ident and old.get("schema") == STEP_SCHEMA and old.get("run_id") in allowed:
                done[s] = {"reused": True, "run_id": old.get("run_id")}
                continue
        if deadline is not None and time.time() > deadline - 900:
            raise Stop(f"the session's deadline leaves no room for batch {s}")
        idx, kd_total, _parts = MD._batch(env.trainer, s)
        if idx != list(b["block_indices"]) or kd_total != int(b["kd_total"]):
            raise DriverError(f"batch {s}: {idx} / {kd_total} is not MOS's {b['block_indices']} / {b['kd_total']}")
        t0 = time.time()
        g = MD.gradient_passes(env.trainer, s, device)
        w = g["gram"]["whole"]
        rho = math.sqrt(w["xx"]) / math.sqrt(w["bb"]) if w["bb"] > 0 and w["xx"] >= 0 else None
        rec = {"schema": STEP_SCHEMA, "run_id": run_id, "step": s, "identity": ident,
               "batch": {"block_indices": idx, "kd_total": kd_total}, "passes": g["passes"], "gram": g["gram"],
               "nonfinite_tensors": g["nonfinite_tensors"], "rho": rho,
               "unique_trainable_parameters": int(sum(p.numel() for _n, p in MD.named_trainable(env.trainer))),
               "trainable_tensors": len(MD.named_trainable(env.trainer)), "seconds": round(time.time() - t0, 1),
               "utc": C.utc()}
        C.write_json(p, rec)
        done[s] = {"reused": False, "rho": rho}
        status.mark(f"CALIBRATION_BATCH:{s}")
    after = MD.fingerprint(env.student)
    if after != before:
        raise DriverError("the student's parameters changed during the calibration passes")
    return {"batches": done, "parameters_unchanged": True, "refused_optimizer_steps":
            getattr(env.trainer, "_refused_steps", 0)}


# ---- 7. engineering -----------------------------------------------------------------------------------------------

#: the engineering cases the design registers (MOS's diagnostic: the term's typical and worst-case batches) and the
#: steps each must measure
CASES = (("module_typical", "typical_steps"), ("module_worst", "worst_case_steps"))


def engineering_cases(root: Path = C.REPO) -> dict:
    """``{case: registered step count}`` (`CASES` over MOS's ``diagnostic.engineering``)."""
    d = mos_diagnostic(root)["engineering"]
    return {name: int(d[key]) for name, key in CASES}


def engineering_problems(eng: dict | None, root: Path = C.REPO) -> list[str]:
    """Why an engineering record does not stand for the pair's issue (empty when it does): every registered case
    present and OK, each with exactly its registered number of measured steps whose times are finite and positive, the
    registered worst-case batch, and the peaks read on the device. A case that is absent, failed (out of memory while
    loading or stepping, a non-finite refusal) or short refuses -- an OK status alone is not a measurement."""
    if not eng:
        return ["no engineering record"]
    d = mos_diagnostic(root)["engineering"]
    bad = []
    if eng.get("schema") != ENGINEERING_SCHEMA:
        bad.append(f"the engineering record is not {ENGINEERING_SCHEMA}")
    if (eng.get("worst_case") or {}).get("block_indices") != d["worst_case"]["block_indices"]:
        bad.append("the engineering record's worst case is not the registered batch "
                   f"{d['worst_case']['block_indices']}")
    cases = eng.get("cases") or {}
    for name, n in engineering_cases(root).items():
        c = cases.get(name)
        if c is None:
            bad.append(f"{name}: not measured")
            continue
        if c.get("status") != "OK":
            bad.append(f"{name}: {c.get('status')}{' at ' + str(c['phase']) if c.get('phase') else ''}")
            continue
        steps = c.get("steps") or []
        ok = [x for x in steps if isinstance(x.get("seconds"), (int, float)) and not isinstance(x.get("seconds"), bool)
              and math.isfinite(x["seconds"]) and x["seconds"] > 0]
        if len(steps) != n or len(ok) != n:
            bad.append(f"{name}: {len(ok)} valid measured step(s) of the registered {n}")
        for k in ("peak_allocated_gib", "peak_reserved_gib"):
            if not isinstance(c.get(k), (int, float)) or not c[k] > 0:
                bad.append(f"{name}: no device peak ({k})")
    extra = sorted(set(cases) - set(engineering_cases(root)))
    if extra:
        bad.append(f"unregistered engineering cases {extra}")
    return bad


def release(env, device: str) -> None:
    """Every reference the run's environment holds to the calibration's student and trainer (with its optimizer,
    gradients and host buffers) dropped and the device's cache emptied, so an engineering case's student is the only
    one on the device. The teacher (the trainers share it) stays."""
    import torch
    env.trainer = None
    env.student = None
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def engineering(env, work: Path, out: Path, device: str, ident: dict, run_id: str, root: Path = C.REPO) -> dict:
    """Step 7: real AdamW steps on throwaway copies (MOS's cases with the term: typical, worst-case pair)."""
    import torch
    from aadistill.training import hidden_state as HS
    from aadistill.training.train import MEMORY_PROBE_ENV, NonFiniteTrainingError, _unpack_blocks
    d = mos_diagnostic(root)["engineering"]
    ids, mask, content, _pos = _unpack_blocks(env.train)
    worst = [int(i) for i in d["worst_case"]["block_indices"]]
    worst_blocks = tuple(x[worst] for x in (ids, mask, content) if x is not None)
    n_of = engineering_cases(root)
    cases = (("module_typical", env.train, n_of["module_typical"]),
             ("module_worst", worst_blocks, n_of["module_worst"]))
    res = {"schema": ENGINEERING_SCHEMA, "run_id": run_id, "identity": ident, "weight": float(d["weight"]),
           "weight_role": d["weight_role"], "worst_case": d["worst_case"], "cases": {}}
    old = os.environ.get(MEMORY_PROBE_ENV)
    release(env, device)
    res["device_before"] = ({"allocated_gib": round(torch.cuda.memory_allocated() / GIB, 3),
                             "device_free_gib": round(torch.cuda.mem_get_info()[0] / GIB, 3)}
                            if str(device).startswith("cuda") else {})
    for name, blocks, n in cases:
        odir = Path(work) / "engineering" / name
        shutil.rmtree(odir, ignore_errors=True)
        cfg = unit_config(float(d["weight"]), student_path=str(env.rdir), out_dir=str(odir), root=root)
        os.environ[MEMORY_PROBE_ENV] = str(n)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        student = tr = None
        steps = []
        phase = "load_student"
        try:
            student = env.make_student()
            phase = "load_trainer"
            tr = env.make_trainer(cfg, student, blocks, None, teacher=env.teacher, device=device)
            phase = "step"
            for _ in range(n):
                t0 = time.time()
                m = tr.step_once()
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize()
                steps.append({"seconds": time.time() - t0, "kd_positions": m["kd_positions"],
                              "grad_norm": m["grad_norm"], "module": m.get("module"), "loss": m["loss"]})
            peak = ({"peak_allocated_gib": round(torch.cuda.max_memory_allocated() / GIB, 3),
                     "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GIB, 3),
                     "device_free_gib_after": round(torch.cuda.mem_get_info()[0] / GIB, 3)}
                    if str(device).startswith("cuda") else {})
            res["cases"][name] = {"steps": steps, **peak, "status": "OK", "registered_steps": n,
                                  "module_host_buffer_bytes": tr.module_buffers.bytes() if tr.module_buffers else 0,
                                  "memory_probes": getattr(tr, "memory_probes", None)}
        except torch.cuda.OutOfMemoryError as exc:
            res["cases"][name] = {"steps": steps, "status": "OUT_OF_MEMORY", "phase": phase, "registered_steps": n,
                                  "error": str(exc)[:2000]}
        except (NonFiniteTrainingError, HS.NonFiniteHiddenState) as exc:
            res["cases"][name] = {"steps": steps, "status": "NONFINITE_REFUSED", "phase": phase,
                                  "registered_steps": n, "error": str(exc)[:2000]}
        except Exception as exc:                                   # noqa: BLE001
            #: recorded for this case, then raised: the run fails with the record on disk
            res["cases"][name] = {"steps": steps, "status": "FAILED", "phase": phase, "registered_steps": n,
                                  "error": repr(exc)[:2000]}
            C.write_json(out / "calibration" / "engineering.json", res)
            raise
        finally:
            log = odir / "train_log.jsonl"
            if log.is_file():
                (out / "calibration" / "engineering").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(log, out / "calibration" / "engineering" / f"{name}.jsonl")
            student = tr = None
            gc.collect()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    if old is None:
        os.environ.pop(MEMORY_PROBE_ENV, None)
    else:
        os.environ[MEMORY_PROBE_ENV] = old
    res["problems"] = engineering_problems(res, root)
    C.write_json(out / "calibration" / "engineering.json", res)
    return res


# ---- the run ------------------------------------------------------------------------------------------------------

#: an attempt's own files: never carried into the next attempt (its report and completion state, its takeover record,
#: its engineering measurement)
ATTEMPT_FILES = ("report.json", "restored.json", "calibration/engineering.json")
ATTEMPT_DIRS = ("calibration/engineering/",)
RESTORED_SCHEMA = "aadistill.stage1.multi_operator_initialization.prep_restored/v1"


def evidence_files(arm: str) -> tuple[str, ...]:
    """The relative paths (and the batch records' directory) of this driver's reusable evidence."""
    return (f"{arm}/init_record.json", f"{arm}/records/build.json", f"{arm}/records/relay.json",
            f"{arm}/checks/vllm_smoke.json", "calibration/records/")


def resume_root(resume: Path) -> Path:
    """The earlier attempt's ``out``: the launcher's archive (rooted at the earlier ``store/out``), that directory, or
    the session directory holding it (``<scr>/store/out``)."""
    resume = Path(resume)
    if resume.is_dir() and not (resume / "report.json").is_file() and (resume / "store" / "out").is_dir():
        return resume / "store" / "out"
    return resume


def manifest_problems(manifest: dict, arm: str, kind: str) -> list[str]:
    """The archive's manifest (`depth_merge.session.resume_manifest`) is this kind's: it names a source run, no other
    arm and no plan. Its file hashes are `source_chain`'s."""
    bad = []
    if manifest.get("kind") != kind:
        bad.append(f"the archive is {manifest.get('kind')!r}'s evidence, not {kind}'s")
    if manifest.get("arm") not in (None, arm) or manifest.get("plan"):
        bad.append(f"the archive binds arm {manifest.get('arm')!r} or a training plan; {kind}'s binds neither")
    if not isinstance(manifest.get("source_run"), str) or not manifest.get("source_run"):
        bad.append("the archive's manifest names no source run")
    if not isinstance(manifest.get("files_sha256"), dict):
        bad.append("the archive's manifest names no files")
    return bad


def _runs(x) -> bool:
    return isinstance(x, list) and all(isinstance(r, str) and r for r in x)


def source_chain(out: Path, taken: list[str], manifest: dict | None) -> tuple[list[str], list[str]]:
    """The runs the taken-over records may come from, and why the source does not stand (empty when it does) -- all
    read and verified BEFORE any file is left behind or any run is admitted:

    * with a manifest: every taken file is one the manifest names, at the bytes it names (the earlier attempt's report
      and takeover record included: nothing is exempt), and every file it names arrived;
    * the earlier takeover record (``restored.json``): this driver's schema, a takeover that passed, its run and its
      list of runs; its run IS the archive's source run (with a manifest);
    * the earlier report (``report.json``), when it is there: its run is the archive's source run (with a manifest),
      its chain a list of runs, and -- beside a takeover record -- the same run and the same chain as that record;
    * without a manifest (a directory): the same record checks, the report's and the takeover record's runs agreeing.

    The chain is the source run, then the runs the source's own takeover record (else its report) inherited."""
    out = Path(out)
    bad: list[str] = []
    names = (manifest or {}).get("files_sha256") or {}
    src = (manifest or {}).get("source_run")
    if manifest is not None:
        here = [r for r in taken if r != "resume_manifest.json"]
        extra = sorted(r for r in here if r not in names)
        if extra:
            bad.append(f"taken over but not named by the archive's manifest: {extra[:5]}")
        differ = sorted(r for r in here if r in names and C.sha256_file(out / r) != names[r])
        if differ:
            bad.append(f"not the bytes the archive's manifest names: {differ[:5]}")
        missing = sorted(k for k in names if not (out / k).is_file())
        if missing:
            bad.append(f"named by the manifest, not taken over: {missing[:5]}")

    def read(rel: str):
        if rel not in taken:
            return None
        try:
            return C.read_json(out / rel)
        except ValueError as exc:
            bad.append(f"the earlier attempt's {rel} is unreadable ({exc})")
            return None
    res, rep = read("restored.json"), read("report.json")
    if res is not None:
        if res.get("schema") != RESTORED_SCHEMA:
            bad.append("restored.json is not a takeover record of this driver")
        if res.get("problems"):
            bad.append("the earlier attempt's own takeover was refused")
        if not isinstance(res.get("run_id"), str) or not res.get("run_id") or not _runs(res.get("source_runs")):
            bad.append("restored.json names no run or no list of runs")
        elif src is not None and res["run_id"] != src:
            bad.append(f"restored.json is run {res['run_id']!r}'s, the archive's source run is {src!r}")
    if rep is not None:
        chain_ok = _runs(rep.get("attempt_chain") or [])
        if not isinstance(rep.get("run_id"), str) or not rep.get("run_id") or not chain_ok:
            bad.append("report.json names no run or no list of runs")
        elif src is not None and rep["run_id"] != src:
            bad.append(f"report.json is run {rep['run_id']!r}'s, the archive's source run is {src!r}")
        elif res is not None and isinstance(res.get("run_id"), str) and (
                rep["run_id"] != res["run_id"] or list(rep.get("attempt_chain") or []) != res.get("source_runs")):
            bad.append("report.json and restored.json do not name the same run and chain")
    owner = src or (res or {}).get("run_id") or (rep or {}).get("run_id")
    inherited = (res.get("source_runs") if res is not None and _runs(res.get("source_runs")) else
                 list(rep.get("attempt_chain") or []) if rep is not None and _runs(rep.get("attempt_chain") or [])
                 else [])
    chain = [x for x in [owner, *inherited] if isinstance(x, str) and x]
    return list(dict.fromkeys(chain)), bad


def take_over(resume: Path, out: Path, run_id: str | None = None, root: Path = C.REPO) -> dict:
    """An earlier attempt's secured evidence into this attempt's ``out`` at the same relative paths (module docstring;
    `teacher_parent_initialization.train_driver.take_over` copies, never over a file, never a live stream). Refused --
    never read as nothing to resume -- for a missing source, an unreadable archive or one that is not a tar, a manifest
    of another kind or arm, a source whose files or run do not verify (`source_chain`), or a source with none of this
    driver's evidence. Every check runs BEFORE the earlier attempt's own files are left behind and before its runs
    are admitted; a refused source leaves none of its files here. The takeover record (``restored.json``, with this
    attempt's ``run_id``) is written before anything is measured."""
    import tarfile
    from stages.teacher_parent_initialization import train_driver as TD
    resume, out = Path(resume), Path(out)
    arm, kind = C.hybrid_arm(root), C.kinds(root)["prep"]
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
    manifest, bad = None, []
    if "resume_manifest.json" in taken:
        try:
            manifest = C.read_json(out / "resume_manifest.json")
        except ValueError as exc:
            bad.append(f"the archive's manifest is unreadable ({exc})")
            manifest = {}
        bad += manifest_problems(manifest, arm, kind)
    chain, chain_bad = source_chain(out, taken, manifest)
    bad += chain_bad
    left = [r for r in taken if r in ATTEMPT_FILES or r.startswith(ATTEMPT_DIRS)]
    kept = [r for r in taken if r not in left]
    reusable = [r for r in kept if r in evidence_files(arm) or any(r.startswith(d) for d in evidence_files(arm)
                                                                  if d.endswith("/"))]
    if not bad and not reusable:
        bad.append(f"{resume} holds none of this driver's evidence ({list(evidence_files(arm))}): refused, never read "
                   "as a fresh run")
    for r in (taken if bad else left):              #: a refused source leaves nothing; a verified one its evidence
        (out / r).unlink()
    doc = {"schema": RESTORED_SCHEMA, "run_id": run_id, "from": str(resume),
           "archive_sha256": C.sha256_file(resume) if resume.is_file() else None, "root": got.get("from"),
           "source_run": (manifest or {}).get("source_run") or (chain[0] if chain else None),
           "source_runs": [] if bad else chain, "taken": [] if bad else kept, "reusable": [] if bad else reusable,
           "left_behind": taken if bad else left, "manifest_present": manifest is not None, "problems": bad,
           "utc": C.utc()}
    C.write_json(out / "restored.json", doc)
    if bad:
        raise Stop(f"the resume source is not this driver's evidence: {bad}")
    return doc


def _deadline(s: str | None) -> float | None:
    if not s:
        return None
    from datetime import datetime, timezone
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def run(out: Path, work: Path, device: str, status, run_id: str, deadline: float | None, vllm_python: str,
        report: dict, root: Path = C.REPO) -> None:
    from stages.module_output_supervision import driver as MD
    from stages.module_output_supervision import numerics_resources as NR
    trace = report.setdefault("memory_trace", [])

    def mark(label: str) -> None:
        trace.append(NR.snapshot(label, work))           #: a record of the container at each stage, never a gate
        status.mark(label)
    report["host"] = host(work, root)
    mark("HOST_OK")
    allowed = {run_id, *(report.get("attempt_chain") or [])}
    fetched = MD.fetch(work)
    report["inputs"] = {"seconds": round(fetched["seconds"], 1), "bytes": fetched["bytes"],
                        "files_sha256": fetched["files_sha256"]}
    mark("INPUTS_FETCHED")
    arm = C.hybrid_arm(root)
    rp = out / arm / "init_record.json"
    rec = C.read_json(rp) if rp.is_file() else None
    if rec is not None and ([b for b in I.record_problems(arm, rec, root, smoke=_SMOKE_PLACEHOLDER) if "smoke" not in b]
                            or rec.get("run_id") not in allowed):
        rec = None                                         #: not this tree's, or not a run of the chain: rebuilt
    if rec is None:
        rec = build(out, work, device, run_id, status, fetched["init_dir"], root)
        report["build"] = {"status": "COMPLETE", "built_by": run_id}
    else:
        report["build"] = {"status": "COMPLETE", "built_by": rec["run_id"], "reused": True}
    trace.append(NR.snapshot("BUILD_DONE", work))
    sp = out / arm / "checks" / "vllm_smoke.json"
    sm = C.read_json(sp) if sp.is_file() else None
    if sm is None or I.record_problems(arm, rec, root, smoke=sm):
        from stages.ffn_attention_allocation import build_driver as FB
        report["gpu_before_smoke"] = FB.release_gpu()
        sm = smoke(rec, out, work, vllm_python, root)
        trace.append(NR.snapshot("SMOKE_DONE", work))
    bad = I.record_problems(arm, rec, root, smoke=sm)
    report["smoke"] = {"status": "PASS" if not bad else "FAIL", "problems": bad}
    if bad:
        raise DriverError(f"the built init is not legal: {bad}")
    mark("SMOKE_PASSED")
    env = load_calibration(rec, fetched, work, device, root)
    trace.append(NR.snapshot("CALIBRATION_LOADED", work))
    bad = batch_problems(env, root)
    if bad:
        raise DriverError("; ".join(bad))
    ident = run_identity(env.inputs, root)
    report["identity"] = ident
    report["calibration"] = calibrate(env, out, device, run_id, status, ident, deadline, root, allowed=allowed)
    mark("CALIBRATION_DONE")
    eng = engineering(env, work, out, device, ident, run_id, root)
    report["engineering"] = {k: v["status"] for k, v in eng["cases"].items()}
    report["engineering_problems"] = eng["problems"]
    report["engineering_sha256"] = C.sha256_file(out / "calibration" / "engineering.json")
    mark("ENGINEERING_DONE")
    if eng["problems"]:
        raise DriverError(f"the engineering steps are not complete: {eng['problems']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--vllm-python", default="/opt/vllm/bin/python")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--session-deadline-utc", default=None)
    ap.add_argument("--check-only", action="store_true", help="$0: the contract only (nothing loaded or fetched)")
    a = ap.parse_args(argv)
    from aadistill.initialization.adapters import register_builtin_adapters
    from stages.reasoning_inheritance.driver import Status
    #: the process-default adapter registry starts empty (registration is explicit): the build resolves the teacher's
    #: and the recurrent student's blocks through it (moi_prep_20261228_094253 failed here: "no architecture adapter
    #: registered for family 'qwen3'")
    register_builtin_adapters()
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    status = Status(Path(a.status))
    report = {"schema": REPORT_SCHEMA, "run_id": a.run_id, "started_utc": C.utc(), "status": "RUNNING",
              "attempt_chain": []}

    def save() -> None:
        C.write_json(out / "report.json", report)

    ok = False
    try:
        if a.resume:
            got = take_over(Path(a.resume), out, a.run_id)
            report.update(resumed_from={k: got[k] for k in ("from", "archive_sha256", "source_run", "taken",
                                                             "left_behind")},
                          attempt_chain=got["source_runs"])
        report["contract"] = contract()
        save()
        status.mark("CONTRACT_OK")
        if a.check_only:
            report["status"] = "CHECK_ONLY"
            ok = True
            return 0
        run(out, work, a.device, status, a.run_id, _deadline(a.session_deadline_utc), a.vllm_python, report)
        report["status"] = "COMPLETE"
        ok = True
    except Stop as exc:
        report["status"] = "STOPPED"
        report["error"] = {"error": str(exc)[:2000]}
    except BaseException as exc:  # noqa: BLE001
        report["status"] = "FAILED"
        report["error"] = {"error": repr(exc)[:2000], "traceback": traceback.format_exc()[-6000:]}
    finally:
        report["finished_utc"] = C.utc()
        save()
        status.mark("ALL_DONE" if ok else "RUN_FAILED")
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
