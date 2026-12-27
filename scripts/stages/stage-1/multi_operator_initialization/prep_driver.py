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
   MemAvailable (MOS's `numerics_resources.container_memory`), and the container disk, each against the round's need.
2. **Inputs**: FAA's untrained Q24 init and the A-MIX pack from the relay, re-hashed (MOS's `driver.fetch`): the Q24 bytes
   are the width step's reference, never a starting point.
3. **Build** (the teacher on the GPU in bf16, `full_search.load_root`): one `FrozenMapping` on the teacher -- every
   root block, the selection's FFN neurons and Q24's query heads -- materialized (FFN, then heads; both read the
   teacher): the ~3B width initialization, counted and never saved; then its kept blocks copied verbatim
   (`frozen_mapping.keep_blocks`, U-FL's copy initialization) into a 22-block stock Qwen3, saved as one safetensors
   shard. Gates against the Q24 init's bytes: the kept blocks' attention tensors and norms, the FFN rows / columns of
   Q24's 3,200 neurons inside the kept 6,912, the embedding and the final norm -- each bit for bit. The design's
   recurrent config over the saved weights: loaded as `RecurrentDepthForCausalLM` (every tensor its file's, each
   parameter once), a finite forward, and the module-output layout resolved on it against the teacher (36 logical
   positions, 72 terms).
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
7. **Engineering**: real AdamW steps on throwaway copies, the hybrid with the term: MOS's typical steps (the stream's
   first batches) and its worst-case pair; step seconds, the trainer's memory probes, peaks, the device's least free
   memory and the term's host buffers; an out-of-memory error is that case's recorded status.

``--resume`` takes over an earlier attempt's secured evidence first: a durable init record of this tree's identity
is not rebuilt (its weights are fetched from their verified relay copy when the calibration needs them), a passing
smoke record is kept, a batch record made under THIS run's identity is reused; reports and engineering are never
carried. ``report.json`` is written on every path; COMPLETE only when every step is.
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


def prep_terms(root: Path = C.REPO) -> dict:
    return C.round_doc(root)["prep"]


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


def host(work: Path, terms: dict) -> dict:
    from stages.module_output_supervision import numerics_resources as NR
    mem = NR.container_memory()
    disk = NR.disk_state(work)
    bad = NR.memory_problems(mem, int(terms["host_memory_gib"] * GIB)) + \
        NR.disk_problems(disk, int(terms["container_disk_free_gb"] * 1e9))
    if bad:
        raise Stop("; ".join(bad))
    return {"memory": {k: mem[k] for k in ("cgroup", "limit_bytes", "current_bytes", "headroom_bytes")},
            "disk": {k: disk[k] for k in ("total_bytes", "free_bytes")}}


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
    mapping, a["mapping"] = P1.save_mapping(mapping, prod / "mapping", arm)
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
              root: Path = C.REPO) -> dict:
    """Step 6: MOS's gradient passes per registered batch; each record written when it completes."""
    from stages.module_output_supervision import driver as MD
    diag = mos_diagnostic(root)
    before = MD.fingerprint(env.student)
    done = {}
    for b in diag["batches"]["block_indices"]:
        s = int(b["step"])
        p = step_path(out, s)
        if p.is_file():
            old = C.read_json(p)
            if old.get("identity") == ident and old.get("schema") == STEP_SCHEMA:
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

def engineering(env, work: Path, out: Path, device: str, ident: dict, run_id: str, root: Path = C.REPO) -> dict:
    """Step 7: real AdamW steps on throwaway copies (MOS's cases with the term: typical, worst-case pair)."""
    import torch
    from aadistill.training import hidden_state as HS
    from aadistill.training.train import MEMORY_PROBE_ENV, NonFiniteTrainingError, _unpack_blocks
    d = mos_diagnostic(root)["engineering"]
    ids, mask, content, _pos = _unpack_blocks(env.train)
    worst = [int(i) for i in d["worst_case"]["block_indices"]]
    worst_blocks = tuple(x[worst] for x in (ids, mask, content) if x is not None)
    cases = (("module_typical", env.train, int(d["typical_steps"])),
             ("module_worst", worst_blocks, int(d["worst_case_steps"])))
    res = {"schema": ENGINEERING_SCHEMA, "run_id": run_id, "identity": ident, "weight": float(d["weight"]),
           "weight_role": d["weight_role"], "worst_case": d["worst_case"], "cases": {}}
    old = os.environ.get(MEMORY_PROBE_ENV)
    env.trainer = None
    gc.collect()
    for name, blocks, n in cases:
        student = env.make_student()
        odir = Path(work) / "engineering" / name
        shutil.rmtree(odir, ignore_errors=True)
        cfg = unit_config(float(d["weight"]), student_path=str(env.rdir), out_dir=str(odir), root=root)
        os.environ[MEMORY_PROBE_ENV] = str(n)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        tr = env.make_trainer(cfg, student, blocks, None, teacher=env.teacher, device=device)
        steps = []
        try:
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
            res["cases"][name] = {"steps": steps, **peak, "status": "OK",
                                  "module_host_buffer_bytes": tr.module_buffers.bytes() if tr.module_buffers else 0,
                                  "memory_probes": getattr(tr, "memory_probes", None)}
        except torch.cuda.OutOfMemoryError as exc:
            res["cases"][name] = {"steps": steps, "status": "OUT_OF_MEMORY", "error": str(exc)[:2000]}
        except (NonFiniteTrainingError, HS.NonFiniteHiddenState) as exc:
            res["cases"][name] = {"steps": steps, "status": "NONFINITE_REFUSED", "error": str(exc)[:2000]}
        finally:
            log = odir / "train_log.jsonl"
            if log.is_file():
                (out / "calibration" / "engineering").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(log, out / "calibration" / "engineering" / f"{name}.jsonl")
            del tr, student
            gc.collect()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    if old is None:
        os.environ.pop(MEMORY_PROBE_ENV, None)
    else:
        os.environ[MEMORY_PROBE_ENV] = old
    C.write_json(out / "calibration" / "engineering.json", res)
    return res


# ---- the run ------------------------------------------------------------------------------------------------------

def take_over(resume: Path, out: Path) -> dict:
    """An earlier attempt's secured evidence (module docstring): its init record, build records, smoke record and
    batch records copied in; its report and engineering never."""
    src = Path(resume)
    if (src / "store" / "out").is_dir():
        src = src / "store" / "out"
    arm = C.hybrid_arm()
    taken = []
    for rel in (f"{arm}/init_record.json", f"{arm}/records/build.json", f"{arm}/records/relay.json",
                f"{arm}/checks/vllm_smoke.json"):
        if (src / rel).is_file():
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / rel, out / rel)
            taken.append(rel)
    for f in sorted((src / "calibration" / "records").glob("step_*.json")):
        dest = out / "calibration" / "records" / f.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
        taken.append(str(dest.relative_to(out)))
    rep = C.read_json(src / "report.json") if (src / "report.json").is_file() else {}
    return {"from": str(resume), "taken": taken, "attempt_chain": [*(rep.get("attempt_chain") or []),
                                                                  *([rep["run_id"]] if rep.get("run_id") else [])]}


def _deadline(s: str | None) -> float | None:
    if not s:
        return None
    from datetime import datetime, timezone
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def run(out: Path, work: Path, device: str, status, run_id: str, deadline: float | None, vllm_python: str,
        report: dict, root: Path = C.REPO) -> None:
    from stages.module_output_supervision import driver as MD
    terms = prep_terms(root)
    report["host"] = host(work, terms)
    status.mark("HOST_OK")
    fetched = MD.fetch(work)
    report["inputs"] = {"seconds": round(fetched["seconds"], 1), "bytes": fetched["bytes"],
                        "files_sha256": fetched["files_sha256"]}
    status.mark("INPUTS_FETCHED")
    arm = C.hybrid_arm(root)
    rp = out / arm / "init_record.json"
    rec = C.read_json(rp) if rp.is_file() else None
    if rec is not None and [b for b in I.record_problems(arm, rec, root, smoke=_SMOKE_PLACEHOLDER) if "smoke" not in b]:
        rec = None                                         #: not this tree's: rebuilt
    if rec is None:
        rec = build(out, work, device, run_id, status, fetched["init_dir"], root)
        report["build"] = {"status": "COMPLETE", "built_by": run_id}
    else:
        report["build"] = {"status": "COMPLETE", "built_by": rec["run_id"], "reused": True}
    sp = out / arm / "checks" / "vllm_smoke.json"
    sm = C.read_json(sp) if sp.is_file() else None
    if sm is None or I.record_problems(arm, rec, root, smoke=sm):
        from stages.ffn_attention_allocation import build_driver as FB
        report["gpu_before_smoke"] = FB.release_gpu()
        sm = smoke(rec, out, work, vllm_python, root)
    bad = I.record_problems(arm, rec, root, smoke=sm)
    report["smoke"] = {"status": "PASS" if not bad else "FAIL", "problems": bad}
    if bad:
        raise DriverError(f"the built init is not legal: {bad}")
    status.mark("SMOKE_PASSED")
    env = load_calibration(rec, fetched, work, device, root)
    bad = batch_problems(env, root)
    if bad:
        raise DriverError("; ".join(bad))
    ident = run_identity(env.inputs, root)
    report["identity"] = ident
    report["calibration"] = calibrate(env, out, device, run_id, status, ident, deadline, root)
    status.mark("CALIBRATION_DONE")
    eng = engineering(env, work, out, device, ident, run_id, root)
    report["engineering"] = {k: v["status"] for k, v in eng["cases"].items()}
    report["engineering_sha256"] = C.sha256_file(out / "calibration" / "engineering.json")
    status.mark("ENGINEERING_DONE")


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
    from stages.reasoning_inheritance.driver import Status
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
            got = take_over(Path(a.resume), out)
            report.update(resumed_from=got, attempt_chain=got["attempt_chain"])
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
