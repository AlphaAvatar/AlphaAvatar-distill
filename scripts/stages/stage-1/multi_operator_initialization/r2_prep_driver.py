#!/usr/bin/env python3
"""On-pod driver of MOI round 2's calibration session (kind ``moi_r2_prep``, one L40S): for each arm in the round's
order, its untrained initialization built once from the ORIGINAL teacher (width -> depth, no recovery between them),
made durable with its record and smoke-loaded in vLLM; then, on MOS's eight registered batches, the full-term gradient
passes, the arm's persistent outliers by the registered rule and -- when it has any -- the robust passes; then the
engineering steps (step time and memory). Nothing is trained, saved as a trained model or selected by outcome.

    cd /workspace/aad && HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/stages/stage-1:scripts/stages/stage-0/calibration_volume \\
        /opt/train/bin/python scripts/stages/stage-1/multi_operator_initialization/r2_prep_driver.py --run-id <run> \\
        --out <evidence> --work <scratch> --status <file> --device cuda --vllm-python /opt/vllm/bin/python \\
        [--arms <a,b>] [--session-deadline-utc <UTC>] [--check-only]

1. **Contract** ($0, also ``--check-only`` on the dev box): round 2's structure, selection, configs, designs and
   expected plans are this tree's derivation (`round2_structure`, `round2`), every arm's FFN bitmasks decode to their
   recorded lists. The container's memory is recorded at every stage (`numerics_resources.snapshot`: its cgroup,
   never the host's MemAvailable).
2. **Inputs**: the A-MIX pack from the relay, re-hashed (`recal_driver.fetch_pack`).
3. **Build** per arm (the teacher on the GPU in bf16, `full_search.load_root`): one `FrozenMapping` on the teacher --
   every root block, the arm's FFN neurons and the 8 query heads -- materialized (the width model, counted, never
   saved for a hybrid); a hybrid's kept blocks copied verbatim (`frozen_mapping.keep_blocks`); saved as one safetensors
   shard. **Gates**, independent of the materializer, against the teacher's own tensors (`slice_gates`): every kept
   block's q_proj rows / o_proj columns of its heads, its K/V projections, q/k norms and block norms, its FFN rows
   (gate, up) and columns (down) at its neurons, the embedding and the final norm -- each bit for bit. (FAA's Q8 init,
   the byte reference of the 2:1 width step, is on the dev box only since the option-A relocation; the dev box compares
   the built inits against it at $0 after the session, `round2` ``dev_box_q8_check``.) Reload under the arm's config
   (recurrent or stock): every tensor its file's, each parameter once, a finite forward, the module-output layout
   resolved against the teacher (one term per logical position and point).
4. **Durable**: the weights, config and mapping to the relay, re-downloaded and re-hashed, then
   ``<arm>/init_record.json`` COMPLETE (`round2.record_problems` finds nothing but the smoke check).
5. **vLLM smoke** at the formal context (the recurrent plugin for a hybrid), bound to the weights.
6. **Full-term passes** (``<arm>/calibration/full/step_<n>.json``): the student in fp32 under the arm's config, the
   teacher in bf16, the trainer with the arm's EXPECTED unit config (the term at MOS's engineering weight in the config
   only; every term built); per registered batch (its blocks re-derived and refused unless MOS's) MOS's
   `driver.gradient_passes` -- ``bb`` (0.25 CE + KD) and ``xx`` (the whole term) over the unique trainable parameters,
   pre-clip, every optimizer step refused; the parameters' fingerprint unchanged.
7. **Outliers** (``<arm>/calibration/outliers.json``): the registered rule on the full records' term errors
   (`round2_calibration.analyze_arm`, the same function the dev box freezes with).
8. **Robust passes** (``<arm>/calibration/robust/step_<n>.json``, only when step 7 finds persistent outliers): the same
   passes with the set's terms not built (``loss.module_output.excluded_terms``), each record carrying the layout it
   was built on.
9. **Engineering**: real AdamW steps on throwaway copies, MOS's typical and worst-case cases, the arm's objective
   (its set excluded) at the engineering weight: step seconds, peaks, least free device memory; an out-of-memory error
   is that case's recorded status.

``report.json`` is written on every path; COMPLETE only when every arm's every step is. A record already in ``--out``
from an earlier run of this chain is reused only when its identity is this tree's (resume by the launcher's archive).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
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
from stages.multi_operator_initialization import round2 as R2  # noqa: E402
from stages.multi_operator_initialization import round2_structure as R2S  # noqa: E402

REPORT_SCHEMA = "aadistill.stage1.multi_operator_initialization.r2_prep_report/v1"
STEP_SCHEMA = "aadistill.stage1.multi_operator_initialization.r2_calibration_step/v1"
ENGINEERING_SCHEMA = "aadistill.stage1.multi_operator_initialization.r2_engineering/v1"
GIB = 2 ** 30
IMPLEMENTATION_FILES = ("src/aadistill/training/module_output.py", "src/aadistill/training/module_outliers.py",
                        "src/aadistill/training/train.py", "src/aadistill/initialization/adapters/recurrent_depth.py",
                        "scripts/stages/stage-1/module_output_supervision/driver.py",
                        "scripts/stages/stage-1/multi_operator_initialization/r2_prep_driver.py",
                        "scripts/stages/stage-1/multi_operator_initialization/round2_calibration.py")
BLOCK_TENSORS = ("self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.q_norm.weight",
                 "self_attn.k_norm.weight", "input_layernorm.weight", "post_attention_layernorm.weight")
_SMOKE_PLACEHOLDER = {"returncode": None}


class DriverError(RuntimeError):
    pass


# ---- 1. contract ---------------------------------------------------------------------------------------------------

def contract(root: Path = C.REPO) -> dict:
    """The derivations this run builds from, re-derived in-process; refused when any differs."""
    bad = []
    files = R2S.outputs(root, None)
    bad += [f"{C.rel(p)} is not the derivation" for p, t in files.items()
            if not (Path(root) / C.rel(p)).is_file() or (Path(root) / C.rel(p)).read_text() != t]
    files = {**R2.outputs(root), **R2.plan_outputs(root)}
    bad += [f"{C.rel(p)} is not the derivation" for p, t in files.items()
            if not (Path(root) / C.rel(p)).is_file() or (Path(root) / C.rel(p)).read_text() != t]
    sel = C.read_json(Path(root) / C.rel(R2S.selection_path()))
    for arm in R2.arm_names(root):
        try:
            R2S.kept_lists(sel, arm)
        except C.MOIError as exc:
            bad.append(str(exc))
    if bad:
        raise DriverError(f"the contract does not hold: {bad[:6]}")
    return {"arms": R2.arm_names(root), "structure_sha256": C.sha256_file(Path(root) / C.rel(R2S.structure_path())),
            "selection_sha256": C.sha256_file(Path(root) / C.rel(R2S.selection_path())),
            "implementation_sha256": {f: C.sha256_file(Path(root) / f) for f in IMPLEMENTATION_FILES}}


# ---- 3. build ------------------------------------------------------------------------------------------------------

def mapping_of(arm: str, root_rec: dict, root: Path = C.REPO):
    """The arm's width step on the teacher: every root block, its FFN neurons and the 8 heads."""
    from aadistill.initialization.planning import frozen_mapping as FM
    sel = C.read_json(Path(root) / C.rel(R2S.selection_path()))
    d = C.read_json(Path(root) / C.rel(R2.design_path(arm)))
    n = int(sel["n_root_blocks"])
    kept = R2S.kept_lists(sel, arm)
    heads = {int(b): tuple(int(h) for h in v) for b, v in sel["attention"]["query_heads"].items()}
    return FM.FrozenMapping(
        root={"model": d["teacher"]["model"], "revision": d["teacher"]["revision"],
              "root_teacher_sha256": root_rec["root_teacher_sha256"]},
        n_root_blocks=n, kept_blocks=tuple(range(n)), ffn_neurons={b: tuple(kept[b]) for b in range(n)},
        query_heads=heads, width=None,
        provenance={"arm": arm, "selection_sha256": C.sha256_file(Path(root) / C.rel(R2S.selection_path())),
                    "rule": "MOI round 2's width step (FFN + attention, each selected on the original teacher); a "
                            "hybrid keeps round2_selection.json :: depth of the width model's blocks, copied verbatim"}), kept


def slice_gates(child_sd: dict, teacher_sd, kept_layers: list[int], ffn_kept: list[list[int]],
                heads: dict, head_dim: int) -> dict:
    """The built tensors against direct slices of the teacher's (module docstring, 3), bit for bit. ``teacher_sd``:
    name -> tensor (the teacher's own parameters, never the materializer's output)."""
    import torch
    att, ffn, outside = [], [], []

    def t(name):
        return teacher_sd[name]
    for j, r in enumerate(kept_layers):
        rows = torch.cat([torch.arange(h * head_dim, (h + 1) * head_dim) for h in sorted(heads[r])])
        for name, dim in (("self_attn.q_proj.weight", 0), ("self_attn.o_proj.weight", 1)):
            if not torch.equal(child_sd[f"model.layers.{j}.{name}"], t(f"model.layers.{r}.{name}").index_select(dim, rows)):
                att.append(f"{j}<-{r}:{name}")
        for name in BLOCK_TENSORS:
            if not torch.equal(child_sd[f"model.layers.{j}.{name}"], t(f"model.layers.{r}.{name}")):
                att.append(f"{j}<-{r}:{name}")
        idx = torch.tensor(ffn_kept[r], dtype=torch.long)
        for name, dim in (("mlp.gate_proj.weight", 0), ("mlp.up_proj.weight", 0), ("mlp.down_proj.weight", 1)):
            if not torch.equal(child_sd[f"model.layers.{j}.{name}"], t(f"model.layers.{r}.{name}").index_select(dim, idx)):
                ffn.append(f"{j}<-{r}:{name}")
    for name in ("model.embed_tokens.weight", "model.norm.weight"):
        if not torch.equal(child_sd[name], t(name)):
            outside.append(name)
    return {"attention_equals_teacher_slices": {"equal": not att, "blocks": len(kept_layers), "differing": att[:8]},
            "ffn_neurons_equal_teacher_slices": {"equal": not ffn, "neurons_per_block": len(ffn_kept[0]),
                                                 "differing": ffn[:8]},
            "outside_blocks_equal_teacher": {"equal": not outside, "differing": outside}}


def model_dir(arm: str, ckpt: Path, dest: Path, root: Path = C.REPO) -> Path:
    """The saved weights (linked, never copied) under the arm's config: the recurrent config of a hybrid, the stock
    config of the width-only arm (the saved one, checked equal to the round's)."""
    a = R2.arms(root)[arm]
    cfg = Path(root) / a["config"]["path"]
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for f in Path(ckpt).iterdir():
        if f.name != "config.json":
            os.symlink(f.resolve(), dest / f.name)
    (dest / "config.json").write_text(cfg.read_text())
    return dest


def build(arm: str, teacher, root_rec: dict, work: Path, out: Path, device: str, run_id: str, status,
          root: Path = C.REPO) -> dict:
    """Step 3 for one arm (module docstring): returns the build record; the init record follows in `persist`."""
    import torch
    from aadistill.initialization.adapters import QWEN3_ADAPTER as adapter
    from aadistill.initialization.adapters.families import register_custom_model_families
    from aadistill.initialization.planning import frozen_mapping as FM
    from aadistill.training import module_output as MO
    from stages.reasoning_inheritance.driver import _gpu_peak, _ident_record
    from stages.single_operator_budget import phase1_driver as P1
    from stages.teacher_parent_initialization import init_driver as TI
    a = R2.arms(root)[arm]
    hybrid = "depth" in a
    rec = {"arm": arm, "run_id": run_id, "started_utc": C.utc(), "root_teacher": root_rec}
    mapping, ffn_kept = mapping_of(arm, root_rec, root)
    bad = FM.problems(mapping, root_spec=adapter.spec_of(teacher))
    if bad:
        raise DriverError(f"{arm}: the width mapping is malformed: {bad}")
    prod = work / arm / "products"
    mapping, rec["mapping"] = _save_mapping(mapping, prod / "mapping")
    width, _roots = FM.materialize(adapter, teacher, mapping, blocks="all", non_depth=True, seed=0)
    n_mid = int(sum(q.numel() for q in width.parameters()))
    rec["intermediate"] = {"num_parameters": n_mid, "persisted": not hybrid,
                           "matches_structure": n_mid == a["width_model"]["num_parameters"]}
    if not rec["intermediate"]["matches_structure"]:
        raise DriverError(f"{arm}: the width step has {n_mid:,} parameters, the structure's "
                          f"{a['width_model']['num_parameters']:,}")
    kept_layers = list(a["depth"]["kept"]) if hybrid else list(range(int(a["geometry"]["num_hidden_layers"])))
    child = FM.keep_blocks(adapter, width, kept_layers, seed=0) if hybrid else width
    ckpt = prod / "init"
    ident = TI._save(adapter, child, ckpt)
    cspec = adapter.spec_of(child)
    geo = {k: (bool(cspec[k]) if k == "tie_word_embeddings" else int(cspec[k]))
           for k in ("head_dim", "hidden_size", "intermediate_size", "num_attention_heads", "num_hidden_layers",
                     "num_key_value_heads", "tie_word_embeddings", "vocab_size")}
    n = int(sum(q.numel() for q in child.parameters()))
    rec["checkpoint"] = {**_ident_record(ident), "geometry": geo, "num_parameters": n,
                         "files_sha256": P1.checkpoint_files(ident, ckpt), "root_blocks": kept_layers}
    g = a["geometry"]
    want = {k: v for k, v in g.items() if k not in ("num_parameter_blocks", "query_heads_per_kv_group")} | {
        "num_hidden_layers": g["num_parameter_blocks"]}
    if geo != want or n != a["final"]["num_parameters"] or len(ident.shards) != 1:
        raise DriverError(f"{arm}: the saved blocks are {geo}, {n:,} parameters: not the structure's {want}")
    sel = C.read_json(Path(root) / C.rel(R2S.selection_path()))
    heads = {int(b): [int(h) for h in v] for b, v in sel["attention"]["query_heads"].items()}
    with torch.no_grad():
        rec["gates"] = slice_gates(dict(child.state_dict()), dict(teacher.state_dict()), kept_layers, ffn_kept, heads,
                                   int(geo["head_dim"]))
    if not all(x["equal"] for x in rec["gates"].values()):
        raise DriverError(f"{arm}: the built tensors are not the teacher's slices: {rec['gates']}")
    del child, width
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    status.mark(f"GATES_PASSED:{arm}")
    mdir = model_dir(arm, ckpt, work / arm / "model", root)
    register_custom_model_families()
    from transformers import AutoModelForCausalLM, Qwen3ForCausalLM
    m = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.bfloat16).to(device)
    m.config.use_cache = False
    ids = torch.arange(1, 65, device=device).unsqueeze(0)
    with torch.no_grad():
        fin = bool(torch.isfinite(m(input_ids=ids).logits).all().item())
    params = list(m.parameters())
    key = "recurrent_forward_finite" if hybrid else "forward_finite"
    rec["reload"] = {key: fin, "parameters_once": len(params) == len({id(q) for q in params}),
                     "num_parameters": int(sum(q.numel() for q in params)),
                     "logical_layers": int(m.config.num_hidden_layers)}
    with torch.device("meta"):                     #: the layout reads the teacher's modules, never its values
        t2 = Qwen3ForCausalLM(teacher.config)
    d = C.read_json(Path(root) / C.rel(R2.design_path(arm)))
    cfg = {k: v for k, v in d["arms"][arm]["module_output"]["config"].items()
           if k not in ("excluded_terms", "diagnose_excluded")} | {"weight": 1.0}
    lay = MO.resolve(cfg, m, t2)
    rec["reload"]["module_output_layout"] = {"terms": len(lay.terms), "logical_layers": len(lay.layers)}
    del m, t2, lay
    gc.collect()
    if not fin or not rec["reload"]["parameters_once"]:
        raise DriverError(f"{arm}: the reloaded model's forward is not finite or a parameter is held twice")
    rec["gpu_peak"] = _gpu_peak(device)
    rec["finished_utc"] = C.utc()
    C.write_json(out / arm / "records" / "build.json", rec)
    status.mark(f"INIT_BUILT:{arm}")
    return rec


def _save_mapping(mapping, directory: Path) -> tuple:
    """Round 1's `prep_driver.save_mapping` (no residual-width projection; ``mapping.json`` only)."""
    from stages.multi_operator_initialization import prep_driver as PD
    return PD.save_mapping(mapping, directory)


# ---- 4. durable ----------------------------------------------------------------------------------------------------

def persist(b: dict, out: Path, work: Path, run_id: str, status, root: Path = C.REPO, put=None) -> dict:
    """Step 4: the arm's products to the relay (``put`` for a test), each group verified by its re-downloaded hashes;
    then its init record, written only when `round2.record_problems` finds nothing but the smoke check to come."""
    from stages.teacher_parent_initialization import relay as R
    put = put or (lambda payload, timeout_s: R.run_online("put", payload, timeout_s=timeout_s))
    arm = b["arm"]
    a = R2.arms(root)[arm]
    prod = work / arm / "products"
    groups = {"init": {f"init/{k}": v for k, v in b["checkpoint"]["files_sha256"].items()},
              "mapping": {f"mapping/{k}": v for k, v in b["mapping"]["files_sha256"].items()}}
    prefix = f"{R2S.round2(root)['storage']['relay_prefix_root']}/{arm}/init/{b['mapping']['content_digest'][:16]}"
    relay = {}
    for name, files in groups.items():
        local = {k: prod / k for k in files}
        nbytes = sum(q.stat().st_size for q in local.values())
        res = put({"files": {k: str(v) for k, v in local.items()}, "prefix": prefix,
                   "message": f"MOI round 2 {arm} {run_id}: {name}", "scratch": str(work)},
                  max(3600.0, nbytes / 2.6e6 * 1.25 + 600))
        relay[name] = res
        if not (res.get("verified") is True and res.get("files_sha256") == files):
            C.write_json(out / arm / "records" / "relay.json", relay)
            raise DriverError(f"{arm}: the relay copy of {name} is not its manifest verified: {str(res)[:600]}")
        status.mark(f"RELAY_OK:{arm}:{name}")
    C.write_json(out / arm / "records" / "relay.json", relay)
    rec = {"schema": R2.INIT_SCHEMA, "status": "COMPLETE", "arm": arm, "run_id": run_id,
           "root_teacher": b["root_teacher"], "checkpoint": b["checkpoint"], "intermediate": b["intermediate"],
           "mapping": b["mapping"], "gates": b["gates"], "reload": b["reload"], "relay": relay,
           "round2_sha256": C.sha256_file(Path(root) / C.rel(R2S.round2_path())),
           "selection_sha256": C.sha256_file(Path(root) / C.rel(R2S.selection_path())),
           "structure_sha256": C.sha256_file(Path(root) / C.rel(R2S.structure_path())),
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


# ---- 5. smoke ------------------------------------------------------------------------------------------------------

def smoke(rec: dict, out: Path, work: Path, vllm_python: str, root: Path = C.REPO) -> dict:
    """Step 5: FAA's smoke check at the formal context; a hybrid with the recurrent plugin on the engine's PYTHONPATH."""
    from shared.rollout.vllm_plugin_path import vllm_plugin_pythonpath
    from stages.ffn_attention_allocation import build_driver as FB
    arm = rec["arm"]
    mdir = model_dir(arm, work / arm / "products" / "init", work / arm / "model_smoke", root)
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
    """The arm's EXPECTED unit config with ``weight`` (the config only), ``excluded`` (None or empty: every term built)
    and local paths; no save points, no validation."""
    u = C.read_json(Path(root) / C.rel(R2.expected_plan_path(arm)))["units"][0]
    cfg = copy.deepcopy(u["config"])
    cfg["student_path"], cfg["out_dir"] = student_path, out_dir
    cfg.pop("lineage", None)
    mo = {k: v for k, v in cfg["loss"]["module_output"].items() if k not in ("excluded_terms", "diagnose_excluded")}
    mo["weight"] = float(weight)
    if excluded:
        mo.update(excluded_terms={p: sorted(int(x) for x in v) for p, v in excluded.items() if v},
                  diagnose_excluded=True)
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
    mdir = model_dir(arm, work / arm / "products" / "init", work / arm / "student", root)
    register_custom_model_families()
    set_determinism(int(u["config"]["seed"]))

    def make_student():
        return AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.float32)
    train, _val, _stats = ladder_blocks(fetched["pack_dir"], u["config"]["rung"], n_val=u["config"].get("val_blocks", 16))
    ident = MD.student_identity(make_student(), mdir)
    inputs = {"init_model_safetensors_sha256": rec["checkpoint"]["files_sha256"]["model.safetensors"],
              "config_sha256": R2.arms(root)[arm]["config"]["sha256"],
              "pack_files_sha256": dict(fetched["inputs"]["pack_files_sha256"]),
              "teacher_weights_sha256": dict(u["config"]["lineage"]["teacher"]["weights_sha256"])}
    return SimpleNamespace(arm=arm, teacher=teacher, train=train, rdir=mdir, make_student=make_student,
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


def passes(env, kind: str, out: Path, device: str, run_id: str, status, ident: dict, deadline: float | None,
           root: Path = C.REPO) -> dict:
    """Steps 6 / 8: MOS's gradient passes per registered batch on the current trainer, each record written when it
    completes with the parameters' fingerprint before and after and the layout it was built on."""
    import math
    from stages.module_output_supervision import driver as MD
    from stages.multi_operator_initialization import prep_driver as PD
    from stages.multi_operator_initialization import recal_driver as RD
    diag = PD.mos_diagnostic(root)
    lay = RD.trainer_layout(env.trainer)
    before = MD.fingerprint(env.student)
    done = {}
    for b in diag["batches"]["block_indices"]:
        s = int(b["step"])
        p = step_path(out, env.arm, kind, s)
        if p.is_file():
            old = C.read_json(p)
            if old.get("identity") == ident and old.get("layout") == lay and \
                    (old.get("parameters") or {}).get("before") == before:
                done[s] = {"reused": True, "run_id": old.get("run_id")}
                continue
        if deadline is not None and time.time() > deadline - 900:
            raise DriverError(f"the session's deadline leaves no room for {env.arm} {kind} batch {s}")
        idx, kd_total, _parts = MD._batch(env.trainer, s)
        if idx != list(b["block_indices"]) or kd_total != int(b["kd_total"]):
            raise DriverError(f"{env.arm} batch {s}: {idx} / {kd_total} is not MOS's {b['block_indices']} / "
                              f"{b['kd_total']}")
        t0 = time.time()
        g = MD.gradient_passes(env.trainer, s, device)
        fp1 = MD.fingerprint(env.student)
        w = g["gram"]["whole"]
        rho = math.sqrt(w["xx"]) / math.sqrt(w["bb"]) if w["bb"] > 0 and w["xx"] >= 0 else None
        rec = {"schema": STEP_SCHEMA, "run_id": run_id, "arm": env.arm, "kind": kind, "step": s, "identity": ident,
               "batch": {"block_indices": idx, "kd_total": kd_total}, "passes": g["passes"], "gram": g["gram"],
               "nonfinite_tensors": g["nonfinite_tensors"], "rho": rho, "layout": lay,
               "parameters": {"before": before, "after": fp1, "unchanged": fp1 == before},
               "unique_trainable_parameters": int(sum(q.numel() for _n, q in MD.named_trainable(env.trainer))),
               "seconds": round(time.time() - t0, 1), "utc": C.utc()}
        C.write_json(p, rec)
        if fp1 != before:
            raise DriverError(f"{env.arm} batch {s}: the student's parameters changed during its passes")
        if g["nonfinite_tensors"] or rho is None:
            raise DriverError(f"{env.arm} batch {s}: non-finite gradients or no valid ratio")
        done[s] = {"reused": False, "rho": rho}
        status.mark(f"{kind.upper()}_BATCH:{env.arm}:{s}")
    return {"batches": done, "layout": lay, "parameters_unchanged": True,
            "refused_optimizer_steps": getattr(env.trainer, "_refused_steps", 0)}


def release(env, device: str) -> None:
    import torch
    env.trainer = None
    env.student = None
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def engineering(env, excluded: dict | None, work: Path, out: Path, device: str, ident: dict, run_id: str,
                root: Path = C.REPO) -> dict:
    """Step 9: real AdamW steps on throwaway copies (MOS's typical and worst-case cases), the arm's objective."""
    import torch
    from aadistill.training import hidden_state as HS
    from aadistill.training.train import MEMORY_PROBE_ENV, NonFiniteTrainingError, Trainer, _unpack_blocks
    from stages.multi_operator_initialization import prep_driver as PD
    d = PD.mos_diagnostic(root)["engineering"]
    ids, mask, content, _pos = _unpack_blocks(env.train)
    worst = [int(i) for i in d["worst_case"]["block_indices"]]
    worst_blocks = tuple(x[worst] for x in (ids, mask, content) if x is not None)
    n_of = PD.engineering_cases(root)
    cases = (("module_typical", env.train, n_of["module_typical"]), ("module_worst", worst_blocks, n_of["module_worst"]))
    res = {"schema": ENGINEERING_SCHEMA, "run_id": run_id, "arm": env.arm, "identity": ident,
           "weight": float(d["weight"]), "excluded_terms": excluded or None, "cases": {}}
    old = os.environ.get(MEMORY_PROBE_ENV)
    release(env, device)
    for name, blocks, n in cases:
        odir = Path(work) / env.arm / "engineering" / name
        shutil.rmtree(odir, ignore_errors=True)
        cfg = unit_config(env.arm, float(d["weight"]), excluded, student_path=str(env.rdir), out_dir=str(odir),
                          root=root)
        os.environ[MEMORY_PROBE_ENV] = str(n)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        student = tr = None
        steps, phase = [], "load_student"
        try:
            student = env.make_student()
            phase = "load_trainer"
            tr = Trainer(cfg, student, blocks, None, teacher=env.teacher, device=device)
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
                                  "memory_probes": getattr(tr, "memory_probes", None)}
        except torch.cuda.OutOfMemoryError as exc:
            res["cases"][name] = {"steps": steps, "status": "OUT_OF_MEMORY", "phase": phase, "registered_steps": n,
                                  "error": str(exc)[:2000]}
        except (NonFiniteTrainingError, HS.NonFiniteHiddenState) as exc:
            res["cases"][name] = {"steps": steps, "status": "NONFINITE_REFUSED", "phase": phase,
                                  "registered_steps": n, "error": str(exc)[:2000]}
        except Exception as exc:                                   # noqa: BLE001
            res["cases"][name] = {"steps": steps, "status": "FAILED", "phase": phase, "registered_steps": n,
                                  "error": repr(exc)[:2000]}
            C.write_json(out / env.arm / "calibration" / "engineering.json", res)
            raise
        finally:
            student = tr = None
            gc.collect()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    if old is None:
        os.environ.pop(MEMORY_PROBE_ENV, None)
    else:
        os.environ[MEMORY_PROBE_ENV] = old
    res["problems"] = [f"{k}: {v['status']}" for k, v in res["cases"].items()
                       if v["status"] != "OK" or len(v["steps"]) != v["registered_steps"]]
    C.write_json(out / env.arm / "calibration" / "engineering.json", res)
    return res


# ---- the run -------------------------------------------------------------------------------------------------------

def run(out: Path, work: Path, device: str, status, run_id: str, deadline: float | None, vllm_python: str,
        report: dict, arms: list[str], root: Path = C.REPO) -> None:
    import torch
    from aadistill.models.teacher import load_teacher
    from stages.ffn_attention_allocation import build_driver as FB
    from stages.module_output_supervision import driver as MD
    from stages.module_output_supervision import numerics_resources as NR
    from stages.multi_operator_initialization import prep_driver as PD
    from stages.multi_operator_initialization import recal_driver as RD
    from stages.multi_operator_initialization import round2_calibration as RC
    from stages.teacher_modes import full_search as FS
    trace = report.setdefault("memory_trace", [])

    def mark(label: str) -> None:
        trace.append(NR.snapshot(label, work))           #: the container's cgroup at each stage: a record, never a gate
        status.mark(label)
    fetched = RD.fetch_pack(work)
    report["inputs"] = {"seconds": round(fetched["seconds"], 1), "pack_files_sha256": fetched["inputs"]}
    mark("INPUTS_FETCHED")
    recs = {}
    todo = []
    for arm in arms:
        p = out / arm / "init_record.json"
        rec = C.read_json(p) if p.is_file() else None
        if rec is not None and [x for x in R2.record_problems(arm, rec, root, smoke=_SMOKE_PLACEHOLDER)
                                if "smoke" not in x]:
            rec = None
        if rec is None:
            todo.append(arm)
        else:
            recs[arm] = rec
    if todo:
        teacher, root_rec = FS.load_root(device)
        if root_rec["root_teacher_sha256"] != C.read_json(Path(root) / C.rel(R2.design_path(todo[0])))["teacher"][
                "root_teacher_sha256"]:
            raise DriverError("the loaded teacher is not the design's root")
        mark("TEACHER_LOADED")
        built = {arm: build(arm, teacher, root_rec, work, out, device, run_id, status, root) for arm in todo}
        del teacher
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for arm, b in built.items():
            recs[arm] = persist(b, out, work, run_id, status, root)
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
    for arm in arms:
        env = load_env(arm, recs[arm], fetched, work, device, teacher, root)
        ident = {"inputs": env.inputs, "contract": report["contract"]["implementation_sha256"],
                 "student": env.identity["student"]}
        trainer_for(env, None, work / arm / "trainer" / "full", device, root)
        bad = PD.batch_problems(env, root)
        if bad:
            raise DriverError(f"{arm}: {'; '.join(bad)}")
        a = {"full": passes(env, "full", out, device, run_id, status, ident, deadline, root)}
        release(env, device)
        mark(f"FULL_PASSES_DONE:{arm}")
        o = RC.analyze_arm(arm, out, root)
        C.write_json(out / arm / "calibration" / "outliers.json", o)
        if o["problems"] and not any((o.get("persistent") or {}).values()):
            raise DriverError(f"{arm}: the outlier reading failed: {o['problems'][:4]}")
        excluded = {p: v for p, v in (o.get("persistent") or {}).items() if v}
        if excluded:
            trainer_for(env, excluded, work / arm / "trainer" / "robust", device, root)
            a["robust"] = passes(env, "robust", out, device, run_id, status, ident, deadline, root)
            release(env, device)
            mark(f"ROBUST_PASSES_DONE:{arm}")
        o = RC.analyze_arm(arm, out, root)
        C.write_json(out / arm / "calibration" / "outliers.json", o)
        if o["problems"]:
            raise DriverError(f"{arm}: the calibration does not give a value: {o['problems'][:4]}")
        a["outliers"] = {"persistent": o["persistent"], "lambda": o["lambda"]["value"],
                         "lambda_status": "COMPUTED on the pod; frozen on the dev box by round2_calibration.py freeze"}
        eng = engineering(env, excluded or None, work, out, device, ident, run_id, root)
        a["engineering"] = {k: v["status"] for k, v in eng["cases"].items()}
        report.setdefault("calibration", {})[arm] = a
        mark(f"ENGINEERING_DONE:{arm}")
        if eng["problems"]:
            raise DriverError(f"{arm}: the engineering steps are not complete: {eng['problems']}")
        del env
        gc.collect()


def _deadline(s: str | None) -> float | None:
    if not s:
        return None
    import calendar
    return float(calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ")))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=None)
    ap.add_argument("--status", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--vllm-python", default="/opt/vllm/bin/python")
    ap.add_argument("--arms", default=None, help="a subset of the round's arms, comma-separated (default: all)")
    ap.add_argument("--session-deadline-utc", default=None)
    ap.add_argument("--check-only", action="store_true", help="the contract alone ($0, any machine)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"schema": REPORT_SCHEMA, "run_id": a.run_id, "started_utc": C.utc(), "status": "STARTED"}

    class _Status:
        def mark(self, m: str) -> None:
            if a.status:
                with open(a.status, "a") as fh:
                    fh.write(f"{C.utc()} MARKER:{m}\n")
            print(f"MARKER:{m}", flush=True)
    status = _Status()
    ok = True
    try:
        report["contract"] = contract()
        status.mark("CONTRACT_OK")
        if a.check_only:
            report["status"] = "CONTRACT_OK"
            C.write_json(out / "report.json", report)
            return 0
        if not a.work:
            raise DriverError("--work is required for a run")
        arms = [x for x in (a.arms or "").split(",") if x] or report["contract"]["arms"]
        if any(x not in report["contract"]["arms"] for x in arms):
            raise DriverError(f"--arms {arms} names an arm outside the round {report['contract']['arms']}")
        report["arms"] = arms
        run(out, Path(a.work), a.device, status, a.run_id, _deadline(a.session_deadline_utc), a.vllm_python, report,
            arms)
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
