#!/usr/bin/env python3
"""On-pod driver of FAA's build session (kind ``faa_build``, one L40S): both arms' initializations from the ORIGINAL
teacher with SOB1's FFN + attention operators, each gated, checked and durable on the relay with its record.

    cd /workspace/aad && HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/stages/stage-1:scripts/stages/stage-0/calibration_volume \\
        /opt/train/bin/python scripts/stages/stage-1/ffn_attention_allocation/build_driver.py --run-id <run> \\
        --out <evidence> --work <scratch> --status <file> --device cuda --vllm-python /opt/vllm/bin/python \\
        [--resume <secured evidence>]

Order (the teacher loaded once; SOB1's helpers `single_operator_budget.phase1_driver`, bound to this round's design,
selection and structures):

1. **contract** -- the round's records are the derivation (design, selection, structures), the recorded attention
   table's identity checks hold (`selection.json :: attention.all_ok`);
2. **FFN** -- the operator on the teacher under the journal's config hash, ONE statistics pass
   (`RetainingStatsCache`) shared by four sizes: 3,072 must build the journal's FFN state and 3,840 SOB1's FFN child,
   bit for bit (gates), then each arm's size; the pass's per-neuron scores ``E[|a_j|] x ||down column j||``
   (36 x 9,728, float64) are written to ``records/ffn_scores.safetensors`` for later reuse;
3. **attention** -- the operator at 16 query heads on the teacher under the journal's config hash: its child must equal
   the journal state's digest (gate), and the 24-, 16- and 8-head selections from the table it re-measures must equal
   the ones ``selection.json`` derived from the recorded table (gate: otherwise the recorded scores do not reproduce
   and nothing is built on them);
4. **each arm** -- one `FrozenMapping` (every root block kept; the arm's FFN neurons from step 2; its query heads
   from ``selection.json``), saved and loaded back, materialized onto the teacher (FFN, then heads: both selections
   read the teacher, neither re-scores a pruned model), geometry and parameter count against ``structures.json``,
   reloaded with a finite forward, the state evaluation against the teacher (diagnostic only), then exactly its
   manifest to the relay (re-downloaded and re-hashed) and ``<arm>/init_record.json``, COMPLETE only when every
   product is durable;
5. **release** -- the teacher, the session (its evaluator holds the teacher's reference) and every model dropped,
   collected and the cache emptied; the device's free memory read (`release_gpu`);
6. **the vLLM smoke check** -- per durable arm without a passing record: the engine started only when the card has
   the room it asks for (``gpu_memory_utilization`` 0.85; else refused before it starts), the init re-hashed on this
   pod (fetched from its verified relay copy when an earlier attempt built it), loaded at the formal context, two
   greedy continuations, the trainer's allocator setting not inherited; ``<arm>/checks/vllm_smoke.json`` bound to the
   weights and config, its verdict re-derived from what was measured (`smoke_problems`; never an ``ok`` flag).

A gate that fails stops the session before anything is built on it. ``--resume``: an earlier attempt's secured
evidence (a directory or its staged archive), taken over FIRST: an arm whose init record shows every product durable
is not rebuilt and keeps the run id of the attempt that built it; an arm whose smoke record is missing or does not
pass gets the check again on its existing products (never a rebuild, never an edited flag); the report carries the
attempt chain (``attempt_chain``). ``report.json`` is written on every path (the teardown gate reads it); COMPLETE
only when every arm has a durable init and a passing smoke record.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1", "scripts/stages/stage-0/calibration_volume"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.ffn_attention_allocation import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.ffn_attention_allocation.init_record/v1"
REPORT_SCHEMA = "aadistill.stage1.ffn_attention_allocation.build_report/v1"
FFN_SCORES = "ffn_scores.safetensors"
#: the vLLM smoke check: the evaluation engine's formal context, greedy, a short continuation of two prompts
SMOKE_TOKENS = 32
SMOKE_TIMEOUT_S = 1500


class DriverError(RuntimeError):
    pass


def bind() -> dict:
    """SOB1's chain reads THIS round's design, selection and structures (`single_operator_budget.common.bind`)."""
    from stages.single_operator_budget import common as SC
    return SC.bind(design=C.DESIGN, logs=C.LOGS, structures=C.STRUCTURES, selection=C.SELECTION)


def selection() -> dict:
    return C.read_json(C.SELECTION)


# ---- 2. FFN -----------------------------------------------------------------------------------------------------------

def ffn_sizes() -> dict[str, int]:
    """label -> intermediate size, in the order they run: the two gates, then each arm."""
    f = selection()["ffn"]
    out = {f"gate_{k}": int(k) for k in f["gates"]}
    out.update({arm: int(n) for arm, n in f["targets"].items()})
    return out


def ffn_scores(state: dict, adapter, teacher):
    """The FFN operator's per-neuron score on the teacher, every block (36 x 9,728, float64), on the operator's OWN
    device and numeric path (`ffn.activation_importance_v0.apply`): the host-resident statistics state is moved to the
    teacher's device (`stats_to(state, model_device(model))`, the operator's working copy) and each block's
    ``ffn_neuron_importance(state, block, down_proj.weight)`` is computed there against that block's down projection.
    A host state against device weights is never mixed. Returns the scores where they were computed."""
    import torch
    from aadistill.initialization.device import model_device, stats_to
    from aadistill.initialization.transforms.project import ffn_neuron_importance
    work = stats_to(dict(state), model_device(teacher))
    rows = [ffn_neuron_importance(work, idx, adapter.stream_out_projections(blk)["ffn_out"].weight)
            for idx, blk in enumerate(adapter.blocks(teacher))]
    return torch.stack(rows)


def kept_from_scores(scores, keep: int) -> list[list[int]]:
    """The operator's own selection rule (``torch.topk`` per block, then sorted) on a score table, on the table's
    device (the operator's): what each run kept must come back."""
    import torch
    return [torch.topk(row, keep).indices.sort().values.tolist() for row in scores]


def verify_ffn_scores(scores, kept: dict[str, list], sizes: dict[str, int]) -> dict:
    """The saved table must reproduce what every FFN run kept, block by block; a mismatch is an ERROR (the table is
    not the operator's), never a recorded False the build goes on past."""
    mismatch = {}
    for label, size in sizes.items():
        got = kept_from_scores(scores, size)
        bad = [b for b, (x, y) in enumerate(zip(got, kept[label])) if list(x) != list(y)]
        if bad or len(got) != len(kept[label]):
            mismatch[label] = bad[:8] or ["block count"]
    if mismatch:
        raise DriverError(f"the exported FFN scores do not reproduce the operator's selections: {mismatch}")
    return {"reproduces_every_kept_set": True, "sizes": dict(sizes), "blocks": len(kept[next(iter(kept))]),
            "rule": "torch.topk per block on the operator's device, sorted (the operator's own rule)"}


def select_ffn(rec: dict, s, adapter, teacher, root_sha: str, work: Path, device: str, out: Path) -> dict:
    from aadistill.initialization.planning.frozen_mapping import RetainingStatsCache
    from safetensors.torch import save_file
    from stages.single_operator_budget import phase1_driver as P1
    f = selection()["ffn"]
    base = adapter.spec_of(teacher)
    cache = RetainingStatsCache()
    step = {"impl_id": f["impl_id"], "profile_id": f["profile_id"], "config_hash": f["config_hash"]}
    kept, t0 = {}, time.time()
    rec["ffn"] = {"config_hash": f["config_hash"], "profile_id": f["profile_id"], "children": {}}
    for label, size in ffn_sizes().items():
        want = f["gates"][str(size)]["artifact_digest"] if label.startswith("gate_") else None
        r = P1.run_step(P1.fixed_spec(s, step, base.replace(intermediate_size=size), device, f"ffn_{size}", want),
                        adapter, teacher, root_sha, work / f"ffn_{size}", s, cache)
        if want is not None:
            P1.gate(rec, f"FFN@{size}", r.identity.artifact_digest, want)
        kept[label] = r.selection["kept_neurons"]
        rec["ffn"]["children"][label] = {"intermediate_size": size, "artifact_digest": r.identity.artifact_digest,
                                         "result_spec_hash": r.result_spec_hash,
                                         "trace": {k: v for k, v in r.trace.items() if k != "kept_neurons"}}
        shutil.rmtree(work / f"ffn_{size}", ignore_errors=True)
    rec["ffn"]["seconds"] = round(time.time() - t0, 1)
    rec["ffn"]["statistics_passes"] = len(cache.retained)
    if len(cache.retained) != 1:
        raise DriverError(f"the four FFN sizes read {len(cache.retained)} statistics states, not one shared pass")
    (state,) = cache.retained.values()
    scores = ffn_scores(state, adapter, teacher)
    check = verify_ffn_scores(scores, kept, ffn_sizes())          #: raises before anything is saved or built
    host = scores.detach().to("cpu").contiguous()
    del scores, state
    cache.clear()
    cache.retained.clear()
    path = out / "records" / FFN_SCORES
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"ffn_neuron_scores": host}, str(path),
              metadata={"rule": "E[|a_j|] x ||down_proj column j||, the teacher, ffn.activation_importance_v0",
                        "profile_id": f["profile_id"], "config_hash": f["config_hash"],
                        "computed_on": "the operator's device, then copied to the host"})
    rec["ffn"]["scores"] = {"file": f"records/{FFN_SCORES}", "sha256": C.sha256_file(path),
                            "shape": list(host.shape), "dtype": str(host.dtype), **check}
    order = sorted(ffn_sizes().items(), key=lambda kv: kv[1])
    rec["ffn"]["selections_nested"] = all(set(x) <= set(y) for (la, _), (lb, _) in zip(order, order[1:])
                                          for x, y in zip(kept[la], kept[lb]))   #: one table: a top-k nests
    return {arm: kept[arm] for arm in f["targets"]}


# ---- 3. attention -----------------------------------------------------------------------------------------------------

def attention_gate(rec: dict, s, adapter, teacher, root_sha: str, work: Path, device: str) -> dict:
    """The operator at 16 heads on the teacher: its child equals the journal's ATTENTION state (gate); the selections
    from the table it re-measures equal ``selection.json``'s (gate). Returns arm -> its query heads per block."""
    from aadistill.initialization.operators.attention.gqa import activation_importance as AI
    from aadistill.initialization.operators.attention.gqa._common import select_q_heads_by_score
    from aadistill.initialization.statistics.spec import StatsCache
    from stages.single_operator_budget import phase1_driver as P1
    AI.register()
    a = selection()["attention"]
    src = a["source"]
    base = adapter.spec_of(teacher)
    step = {"impl_id": src["impl_id"], "profile_id": src["profile_id"], "config_hash": src["config_hash"]}
    t0 = time.time()
    r = P1.run_step(P1.fixed_spec(s, step, base.replace(num_attention_heads=16), device, "attention_16",
                                  a["q16_gate"]["artifact_digest"]), adapter, teacher, root_sha, work / "attention_16",
                    s, StatsCache())
    P1.gate(rec, "ATTENTION@16", r.identity.artifact_digest, a["q16_gate"]["artifact_digest"])
    shutil.rmtree(work / "attention_16", ignore_errors=True)
    table = [[float(x) for x in row] for row in r.trace["head_scores_per_layer"]]
    n_q, n_kv = int(src["teacher_query_heads"]), int(src["kv_heads"])
    rec["attention"] = {"seconds": round(time.time() - t0, 1), "re_measured": {}}
    out = {}
    for arm, sel in a["arms"].items():
        q = int(sel["num_attention_heads"])
        got = {str(b): select_q_heads_by_score(table[b], n_q, n_kv, q) for b in range(len(table))}
        rec["attention"]["re_measured"][arm] = {"num_attention_heads": q, "equal": got == sel["query_heads"]}
        out[arm] = {int(b): tuple(sel["query_heads"][b]) for b in sel["query_heads"]}
    rec["attention"]["re_measured"]["q16"] = {
        "equal": [select_q_heads_by_score(t, n_q, n_kv, 16) for t in table] == r.trace["kept_q_heads_per_layer"]}
    rec["attention"]["score_difference"] = score_difference(table, selection_table())
    if not all(v["equal"] for v in rec["attention"]["re_measured"].values()):
        raise DriverError(f"the re-measured attention table does not reproduce the selections: "
                          f"{rec['attention']['re_measured']}; nothing is built on the recorded scores")
    return out


def selection_table() -> list[list[float]] | None:
    """The recorded table, when the journal is on this machine (the pod's checkout carries the repository only)."""
    from stages.ffn_attention_allocation import selection as SEL
    try:
        return SEL.score_table(SEL.journal_state(SEL.ATTENTION_STATE))
    except (C.FAAError, OSError):
        return None


def score_difference(a: list[list[float]], b: list[list[float]] | None) -> dict:
    if b is None:
        return {"compared": False, "why": "the journal is not on this pod; the selections were compared instead"}
    d = [abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb)]
    rel = [abs(x - y) / max(abs(y), 1e-300) for ra, rb in zip(a, b) for x, y in zip(ra, rb)]
    return {"compared": True, "max_abs": max(d), "max_rel": max(rel), "bit_identical": max(d) == 0.0}


# ---- 4. each arm -------------------------------------------------------------------------------------------------------

def build_arm(arm: str, ffn_kept: list[list[int]], heads: dict, rec: dict, s, adapter, teacher, root_sha: str,
              work: Path, device: str) -> dict:
    """One arm's products with the teacher loaded (mapping, checkpoint, reload, state evaluation); the vLLM smoke
    check is NOT here: it runs after the teacher, the session and every model are released (`smoke_phase`)."""
    import torch
    from aadistill.initialization.planning import frozen_mapping as FM
    from stages.reasoning_inheritance.driver import _gpu_peak, _ident_record
    from stages.single_operator_budget import phase1_driver as P1
    from stages.teacher_parent_initialization import init_driver as TI
    d, st = C.read_json(C.DESIGN), C.read_json(C.STRUCTURES)["arms"][arm]
    sel = selection()
    n_root = int(sel["n_root_blocks"])
    a = {"arm": arm, "started_utc": C.utc(), "gates": dict(rec["gates"]),
         "design_sha256": C.sha256_file(C.DESIGN), "selection_sha256": C.sha256_file(C.SELECTION),
         "structures_sha256": C.sha256_file(C.STRUCTURES), "root": rec["root"], "run_id": rec["run_id"]}
    mapping = FM.FrozenMapping(
        root={"model": d["teacher"]["model"], "revision": d["teacher"]["revision"], "root_teacher_sha256": root_sha},
        n_root_blocks=n_root, kept_blocks=tuple(range(n_root)),
        ffn_neurons={b: tuple(ffn_kept[b]) for b in range(n_root)}, query_heads=heads, width=None,
        provenance={"arm": arm, "selection_sha256": a["selection_sha256"], "design_sha256": a["design_sha256"],
                    "rule": "FFN and attention each selected on the original teacher (selection.json); materialized "
                            "onto the teacher"})
    bad = FM.problems(mapping, root_spec=adapter.spec_of(teacher))
    if bad:
        raise DriverError(f"{arm}: the mapping is malformed: {bad}")
    prod = work / arm / "products"
    mapping, a["mapping"] = P1.save_mapping(mapping, prod / "mapping", arm)
    model, roots = FM.materialize(adapter, teacher, mapping, blocks="all", non_depth=True,
                                  seed=int(sel["source"]["seed"]))
    ckpt = prod / "init"
    ident = TI._save(adapter, model, ckpt)
    spec = adapter.spec_of(model)
    geo = {k: (bool(spec[k]) if k == "tie_word_embeddings" else int(spec[k])) for k in st["geometry"]}
    n_params = int(sum(p.numel() for p in model.parameters()))
    a["checkpoint"] = {**_ident_record(ident), "root_blocks": roots, "geometry": geo,
                       "geometry_matches_structures": geo == st["geometry"], "num_parameters_counted": n_params,
                       "num_parameters_match_structures": n_params == int(st["num_parameters"])}
    if not (a["checkpoint"]["geometry_matches_structures"] and a["checkpoint"]["num_parameters_match_structures"]
            and len(ident.shards) == 1):
        raise DriverError(f"{arm} is {geo}, {n_params} parameters: not structures.json's arm")
    a["checkpoint"]["files_sha256"] = P1.checkpoint_files(ident, ckpt)
    a["ffn"] = {"intermediate_size": geo["intermediate_size"], "config_hash": rec["ffn"]["config_hash"],
                "operator_child_artifact_digest": rec["ffn"]["children"][arm]["artifact_digest"]}
    a["attention"] = {"num_attention_heads": geo["num_attention_heads"],
                      "query_heads_sha256": C.sha256_text(json.dumps(sel["attention"]["arms"][arm]["query_heads"],
                                                                     sort_keys=True)),
                      "re_measured_equal": rec["attention"]["re_measured"][arm]["equal"]}
    del model
    torch.cuda.empty_cache()
    m = adapter.load(str(ckpt), device=device)
    m.config.use_cache = False
    ids = torch.arange(1, 65, device=next(m.parameters()).device).unsqueeze(0)
    a["checkpoint"]["reload_forward_finite"] = bool(torch.isfinite(m(input_ids=ids).logits).all().item())
    if not a["checkpoint"]["reload_forward_finite"]:
        raise DriverError(f"the reloaded {arm} gives non-finite logits")
    try:                                     #: diagnostic only: a failure is recorded, never a gate
        t2 = time.time()
        s.evaluator.prime_reference(teacher)
        ev = s.evaluator.evaluate(m, ident.artifact_digest)
        a["state_evaluation"] = {"measurement_protocol_id": s.evaluator.measurement_protocol_id,
                                 "suite": s.suite_manifest.get("suite_id"), "values": dict(getattr(ev, "values", {}) or {}),
                                 "seconds": round(time.time() - t2, 1), "role": "diagnostic only"}
    except Exception as exc:  # noqa: BLE001
        a["state_evaluation"] = {"error": f"{type(exc).__name__}: {str(exc)[:1500]}", "role": "diagnostic only"}
    del m, ident
    a["gpu_peak"] = _gpu_peak(device)
    torch.cuda.empty_cache()
    a["finished_utc"] = C.utc()
    return a


SMOKE_UTILIZATION = 0.85
#: what the smoke subprocess's environment never inherits: the TRAINER's allocator setting (vLLM's own memory pool is
#: not built for PyTorch's expandable segments); the engine keeps its own defaults
SMOKE_ENV_DROP = ("PYTORCH_CUDA_ALLOC_CONF",)


def smoke_path(out: Path, arm: str) -> Path:
    return Path(out) / arm / "checks" / "vllm_smoke.json"


def vllm_smoke(model_dir: Path, work: Path, vllm_python: str, context: int) -> dict:
    """Load the packaged init in the evaluation engine at ``context`` and greedily continue two prompts: the 3- and
    1-head GQA groups through vLLM's Qwen3 entry. A smoke check, not an equivalence test. The subprocess gets the
    engine's own environment (`SMOKE_ENV_DROP`)."""
    import os
    from stages.single_operator_budget import common as SC
    pkg = work / "smoke_package"
    SC.package(model_dir, pkg)
    script = (
        "import json,sys,math\n"
        "from vllm import LLM, SamplingParams\n"
        f"llm = LLM(model={str(pkg)!r}, max_model_len={int(context)}, dtype='bfloat16', "
        f"gpu_memory_utilization={SMOKE_UTILIZATION}, seed=0)\n"
        f"p = SamplingParams(temperature=0.0, max_tokens={SMOKE_TOKENS}, logprobs=1)\n"
        "outs = llm.generate(['The capital of France is', 'def fibonacci(n):'], p)\n"
        "rows = [{'tokens': len(o.outputs[0].token_ids), 'finite': all(math.isfinite(list(lp.values())[0].logprob) "
        "for lp in (o.outputs[0].logprobs or []))} for o in outs]\n"
        "print('SMOKE_RESULT ' + json.dumps(rows))\n")
    env = {k: v for k, v in os.environ.items() if k not in SMOKE_ENV_DROP}
    t0 = time.time()
    try:
        p = subprocess.run([vllm_python, "-c", script], capture_output=True, text=True, timeout=SMOKE_TIMEOUT_S,
                           env=env)
    except subprocess.TimeoutExpired:
        return {"rows": None, "returncode": None, "why": f"timed out after {SMOKE_TIMEOUT_S} s",
                "context": int(context), "seconds": round(time.time() - t0, 1)}
    line = next((x for x in p.stdout.splitlines() if x.startswith("SMOKE_RESULT ")), None)
    rows = json.loads(line.split(" ", 1)[1]) if line else None
    return {"rows": rows, "returncode": p.returncode, "context": int(context), "seconds": round(time.time() - t0, 1),
            "stderr_tail": p.stderr[-3000:]}


def smoke_problems(smoke: dict | None, rec: dict, context: int) -> list[str]:
    """Why ``smoke`` does not pass for the init ``rec`` (empty when it does). The verdict is RE-DERIVED from what was
    measured -- the subprocess exited 0, two prompts each generated tokens with finite log-probabilities, at the
    formal context -- and the record must be bound to these weights and this config; an ``ok`` flag is never read."""
    if not smoke:
        return ["no vLLM smoke record"]
    ck = (rec.get("checkpoint") or {}).get("files_sha256") or {}
    bad = []
    if (smoke.get("weights_sha256"), smoke.get("config_sha256")) != (ck.get("model.safetensors"), ck.get("config.json")):
        bad.append("the smoke record is bound to other weights or another config than the init record's")
    if int(smoke.get("context") or 0) != int(context):
        bad.append(f"the smoke ran at context {smoke.get('context')}, not the formal {context}")
    rows = smoke.get("rows")
    if smoke.get("returncode") != 0 or not isinstance(rows, list) or len(rows) != 2 \
            or not all(int(r.get("tokens") or 0) > 0 and r.get("finite") is True for r in rows):
        bad.append(f"the engine did not load and generate: returncode {smoke.get('returncode')}, rows {rows}")
    return bad


def formal_context() -> int:
    return int(C.read_json(C.DESIGN)["evaluation"]["protocol"]["context"]["tokens"])


def release_gpu() -> dict:
    """After the teacher, the session (its evaluator holds the teacher's reference) and every model are dropped by
    the caller: collect, empty the cache, and read what the device still holds."""
    import gc
    import torch
    gc.collect()
    if not torch.cuda.is_available():
        return {"cuda": False}
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    return {"cuda": True, "allocated_gib": round(torch.cuda.memory_allocated() / 2**30, 3),
            "reserved_gib": round(torch.cuda.memory_reserved() / 2**30, 3), "free_gib": round(free / 2**30, 3),
            "total_gib": round(total / 2**30, 3)}


def gpu_room_problems(mem: dict) -> list[str]:
    """The smoke engine asks for ``SMOKE_UTILIZATION`` of the card: refused before it starts while this process (or
    anything else) still holds more than the rest."""
    if not mem.get("cuda"):
        return []
    need = SMOKE_UTILIZATION * mem["total_gib"]
    return [] if mem["free_gib"] >= need else [
        f"the GPU has {mem['free_gib']} GiB free, the smoke engine needs {need:.2f} GiB "
        f"({SMOKE_UTILIZATION} x {mem['total_gib']}); still allocated here {mem['allocated_gib']} GiB"]


def local_init(arm: str, rec: dict, work: Path) -> Path:
    """The arm's checkpoint on this pod, every file re-hashed against its record; when this attempt did not build
    it (a takeover), fetched from its verified relay copy first."""
    from stages.single_operator_budget import common as SC
    from stages.teacher_parent_initialization import relay as R
    dest = work / arm / "products" / "init"
    man = {k.removeprefix("init/"): v for k, v in SC.products(rec)["init"].items()}

    def here() -> bool:
        return all((dest / n).is_file() and C.sha256_file(dest / n) == h for n, h in man.items())
    if here():
        return dest
    ri = rec["relay"]["init"]
    got = R.run_online("get", {"record": {**ri, "files_sha256": man, "prefix": f"{ri['prefix']}/init"},
                               "dest": str(dest)}, timeout_s=7200)
    if not got.get("verified") or not here():
        raise DriverError(f"{arm}: the init did not restore as its record: {str(got)[:400]}")
    return dest


def smoke_phase(out: Path, work: Path, vllm_python: str, run_id: str, status) -> dict:
    """Every durable arm whose smoke record is missing or does not pass gets the check now (a takeover's arm
    included: its products are reused, never rebuilt); a passing record already in the evidence is kept."""
    ctx = formal_context()
    rows = {}
    for arm in C.arm_names():
        rec = durable_init(out, arm)
        if rec is None:
            continue
        p = smoke_path(out, arm)
        cur = C.read_json(p) if p.is_file() else None
        if not smoke_problems(cur, rec, ctx):
            rows[arm] = {"kept": True, "run_id": cur.get("run_id")}
            continue
        mem = release_gpu()
        bad = gpu_room_problems(mem)
        if bad:
            raise DriverError(f"{arm}: {bad}; the smoke engine is not started")
        dest = local_init(arm, rec, work)
        status.mark(f"SMOKE_START:{arm}")
        got = vllm_smoke(dest, work / arm, vllm_python, ctx)
        ck = rec["checkpoint"]["files_sha256"]
        doc = {"schema": "aadistill.stage1.ffn_attention_allocation.vllm_smoke/v1", "arm": arm, "run_id": run_id,
               "weights_sha256": ck["model.safetensors"], "config_sha256": ck["config.json"],
               "gpu_before": mem, "utilization": SMOKE_UTILIZATION, **got, "utc": C.utc()}
        C.write_json(p, doc)
        shutil.rmtree(work / arm / "smoke_package", ignore_errors=True)
        problems = smoke_problems(doc, rec, ctx)
        status.mark(f"SMOKE_{'PASSED' if not problems else 'FAILED'}:{arm}")
        rows[arm] = {"kept": False, "run_id": run_id, "problems": problems}
    return rows


def init_record(arm: str, a: dict, relay: dict) -> dict:
    ck = a["checkpoint"]
    return {"schema": SCHEMA, "status": "COMPLETE", "arm": arm, "run_id": a["run_id"], "root_teacher": a["root"],
            "commit": {"selected_rows": [{"state_id": f"{arm}/{a['mapping']['content_digest'][:32]}",
                                          "path": "FFN + attention on the original teacher (ffn_attention_allocation)",
                                          "artifact_digest": ck["artifact_digest"],
                                          "single_shard_sha256": ck["shards"][0]["sha256"]}]},
            "checkpoint": ck, "gates": a["gates"], "mapping": a["mapping"], "ffn": a["ffn"],
            "attention": a["attention"], "state_evaluation": a.get("state_evaluation"),
            "checks": {"vllm_smoke": f"{arm}/checks/vllm_smoke.json: a record of its own, bound to these weights "
                                     "(build_driver.smoke_problems); a later attempt runs it again on these products "
                                     "when it is missing or does not pass"},
            "relay": relay, "design_sha256": a["design_sha256"], "selection_sha256": a["selection_sha256"],
            "structures_sha256": a["structures_sha256"], "finished_utc": C.utc()}


def persist(arm: str, out: Path, work: Path, run_id: str, status, put=None) -> dict:
    """The arm's products to the relay (``put`` for a test), exactly the build record's manifest
    (`single_operator_budget.common.products`), each group verified only when the relay's re-downloaded hashes are
    that manifest; then its init record, written COMPLETE only when `common.product_problems` finds nothing."""
    from stages.single_operator_budget import common as SC
    from stages.teacher_parent_initialization import relay as R
    put = put or (lambda payload, timeout_s: R.run_online("put", payload, timeout_s=timeout_s))
    a = C.read_json(out / arm / "records" / "build.json")
    prod = work / arm / "products"
    digest = a["mapping"]["content_digest"][:16]
    relay = {}
    for name, files in SC.products(a).items():
        local = {k: prod / k for k in files}
        nbytes = sum(p.stat().st_size for p in local.values())
        res = put({"files": {k: str(v) for k, v in local.items()}, "prefix": f"{SC.relay_root()}/{arm}/init/{digest}",
                   "message": f"FAA {arm} {run_id}: {name}", "scratch": str(work)},
                  max(3600.0, nbytes / 2.6e6 * 1.25 + 600))
        relay[name] = res
        if not (res.get("verified") is True and res.get("files_sha256") == files and files):
            C.write_json(out / arm / "records" / "relay.json", relay)
            raise DriverError(f"{arm}: the relay copy of {name} is not its manifest {sorted(files)} verified: "
                              f"{str(res)[:600]}")
        status.mark(f"RELAY_OK:{arm}:{name}")
    C.write_json(out / arm / "records" / "relay.json", relay)
    doc = init_record(arm, a, relay)
    bad = SC.product_problems(doc, arm)
    if bad:
        raise DriverError(f"{arm}: the init record would not show its products durable: {bad}")
    C.write_json(out / arm / "init_record.json", doc)
    status.mark(f"INIT_RECORD_WRITTEN:{arm}")
    return doc


def durable_init(out: Path, arm: str) -> dict | None:
    from stages.single_operator_budget import common as SC
    p = Path(out) / arm / "init_record.json"
    doc = C.read_json(p) if p.is_file() else None
    return doc if doc is not None and not SC.product_problems(doc, arm) else None


def arm_done(out: Path, arm: str) -> list[str]:
    """Why ``arm`` is not done in this evidence (empty when it is): a durable init and a passing smoke record."""
    rec = durable_init(out, arm)
    if rec is None:
        return ["no durable init"]
    p = smoke_path(out, arm)
    return smoke_problems(C.read_json(p) if p.is_file() else None, rec, formal_context())


def contract() -> dict:
    """$0, also on the pod: this checkout's design, selection and structures are the derivations, and the recorded
    attention table is reusable."""
    from stages.ffn_attention_allocation import design as DS
    from stages.ffn_attention_allocation import selection as SEL
    from stages.ffn_attention_allocation import structures as STR
    out = {"design_sha256": C.sha256_file(C.DESIGN), "selection_sha256": C.sha256_file(C.SELECTION),
           "structures_sha256": C.sha256_file(C.STRUCTURES),
           "structures_is_derivation": C.STRUCTURES.read_text() == STR.render(STR.build()),
           "design_is_derivation": C.DESIGN.read_text() == C.dumps(DS.design_doc()),
           "attention_reusable": selection()["attention"]["all_ok"]}
    try:
        out["selection_is_derivation"] = C.SELECTION.read_text() == C.dumps(SEL.build_doc())
    except C.FAAError as exc:                 #: the journal is a dev-box file: the pod checks the gates instead
        out["selection_is_derivation"] = None
        out["selection_note"] = str(exc)
    bad = [k for k in ("structures_is_derivation", "design_is_derivation", "attention_reusable") if not out[k]]
    if out["selection_is_derivation"] is False:
        bad.append("selection_is_derivation")
    if bad:
        raise DriverError(f"the round's records are not their derivations: {bad}")
    return out


def take_over(resume: Path, out: Path) -> dict:
    """An earlier attempt's secured evidence (a directory or its staged archive) into ``out`` BEFORE this attempt
    writes anything there (`teacher_parent_initialization.train_driver.take_over` never overwrites), and the attempt
    chain from the earlier report: every earlier attempt's run id, so each taken-over record keeps the run that built
    it and the adoption can check it against that run's own secured copy."""
    from stages.single_operator_budget import phase1_driver as P1
    if (Path(out) / "report.json").exists():
        raise DriverError("the evidence directory already holds this attempt's report: the takeover must come first")
    taken = P1.take_over(Path(resume), Path(out))
    prev = C.read_json(Path(out) / "report.json") if (Path(out) / "report.json").is_file() else {}
    if not prev.get("run_id"):
        raise DriverError(f"{resume} holds no earlier attempt's report with its run id: not a build attempt's evidence")
    return {"taken": taken, "previous_run_id": prev["run_id"],
            "attempt_chain": list(prev.get("attempt_chain") or []) + [prev["run_id"]],
            "previous_status": prev.get("status")}


def build_phase(todo: list[str], out: Path, work: Path, device: str, run_id: str, status, report: dict) -> None:
    """The teacher loaded once: the FFN and attention selections, then every arm in ``todo`` built and made durable;
    on return every GPU object of this phase is out of scope."""
    from aadistill.initialization.specs.arch import get_adapter
    from stages.reasoning_inheritance.driver import _gpu_peak
    from stages.teacher_modes import full_search as FS
    from stages.teacher_parent_initialization import init_driver as TI
    d = C.read_json(C.DESIGN)
    s = TI.session(work / "session", device)
    adapter = get_adapter(s.config.target_spec.family)
    rec = {"run_id": run_id, "gates": {}, "started_utc": C.utc()}
    t0 = time.time()
    teacher, rec["root"] = FS.load_root(device)
    rec["seconds_teacher"] = round(time.time() - t0, 1)
    if rec["root"]["root_teacher_sha256"] != d["teacher"]["root_teacher_sha256"]:
        raise DriverError("the loaded teacher is not the design's root")
    root_sha = rec["root"]["root_teacher_sha256"]
    status.mark("TEACHER_LOADED")
    kept = select_ffn(rec, s, adapter, teacher, root_sha, work, device, out)
    C.write_json(out / "records" / f"selection_run_{run_id}.json", rec)
    status.mark("FFN_GATES_PASSED")
    heads = attention_gate(rec, s, adapter, teacher, root_sha, work, device)
    C.write_json(out / "records" / f"selection_run_{run_id}.json", rec)
    status.mark("ATTENTION_GATES_PASSED")
    for arm in todo:
        built = build_arm(arm, kept[arm], heads[arm], rec, s, adapter, teacher, root_sha, work, device)
        C.write_json(out / arm / "records" / "build.json", built)
        status.mark(f"INIT_BUILT:{arm}")
        persist(arm, out, work, run_id, status)
        report["arms"][arm] = {"init_record": f"{arm}/init_record.json", "built_by": run_id}
    report["gpu_peak"] = _gpu_peak(device)
    del teacher, s, adapter, kept, heads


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
    ap.add_argument("--check-only", action="store_true", help="$0: the contract only (nothing loaded)")
    a = ap.parse_args(argv)
    from stages.reasoning_inheritance.driver import Status
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    status = Status(Path(a.status))
    report = {"schema": REPORT_SCHEMA, "run_id": a.run_id, "started_utc": C.utc(), "status": "RUNNING", "arms": {},
              "attempt_chain": []}

    def save() -> None:
        C.write_json(out / "report.json", report)

    ok = False
    try:
        if a.resume:                          #: first: the takeover never overwrites what this attempt wrote
            got = take_over(Path(a.resume), out)
            report.update(resumed_from=got, attempt_chain=got["attempt_chain"])
            (out / "report.json").unlink()
        bind()
        report["contract"] = contract()
        save()
        status.mark("CONTRACT_OK")
        if a.check_only:
            report["status"] = "CHECK_ONLY"
            ok = True
            return 0
        todo = [arm for arm in C.arm_names() if durable_init(out, arm) is None]
        report["taken_over_durable"] = [arm for arm in C.arm_names() if arm not in todo]
        for arm in report["taken_over_durable"]:
            report["arms"][arm] = {"init_record": f"{arm}/init_record.json",
                                   "built_by": (durable_init(out, arm) or {}).get("run_id"), "reused": True}
        save()
        if todo:
            build_phase(todo, out, work, a.device, a.run_id, status, report)
        report["gpu_after_release"] = release_gpu()
        save()
        report["smoke"] = smoke_phase(out, work, a.vllm_python, a.run_id, status)
        report["arm_problems"] = {arm: arm_done(out, arm) for arm in C.arm_names()}
        report["status"] = "COMPLETE" if not any(report["arm_problems"].values()) else "CHECKS_INCOMPLETE"
        ok = report["status"] == "COMPLETE"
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
