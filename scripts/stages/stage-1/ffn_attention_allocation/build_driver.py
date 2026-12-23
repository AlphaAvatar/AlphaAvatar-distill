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
   reloaded with a finite forward, a vLLM load-and-generate smoke check at the formal context (the 3- and 1-head GQA
   groups through the evaluation engine), the state evaluation against the teacher (diagnostic only), then exactly
   its manifest to the relay (re-downloaded and re-hashed) and ``<arm>/init_record.json``, COMPLETE only when every
   product is durable.

A gate that fails stops the session before anything is built on it. ``--resume``: an earlier attempt's secured
evidence; an arm whose init record shows every product durable is not rebuilt. ``report.json`` is written on every
path (the teardown gate reads it).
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
    """The FFN operator's per-neuron score on the teacher, every block (36 x 9,728, float64)."""
    import torch
    from aadistill.initialization.transforms.project import ffn_neuron_importance
    rows = []
    for idx, blk in enumerate(adapter.blocks(teacher)):
        down = adapter.stream_out_projections(blk)["ffn_out"]
        rows.append(ffn_neuron_importance(state, idx, down.weight).double().cpu())
    return torch.stack(rows)


def kept_from_scores(scores, keep: int) -> list[list[int]]:
    """The operator's own selection rule on a score table (``torch.topk`` per block, sorted): the check that the
    saved table reproduces what each run kept."""
    import torch
    return [torch.topk(row, keep).indices.sort().values.tolist() for row in scores]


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
    path = out / "records" / FFN_SCORES
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"ffn_neuron_scores": scores.contiguous()}, str(path),
              metadata={"rule": "E[|a_j|] x ||down_proj column j||, the teacher, ffn.activation_importance_v0",
                        "profile_id": f["profile_id"], "config_hash": f["config_hash"]})
    rec["ffn"]["scores"] = {"file": f"records/{FFN_SCORES}", "sha256": C.sha256_file(path),
                            "shape": list(scores.shape), "dtype": str(scores.dtype),
                            "reproduces_every_kept_set": all(kept_from_scores(scores, size) == kept[label]
                                                             for label, size in ffn_sizes().items())}
    nested = all(set(a) <= set(b) for a, b in zip(kept["gate_3072"], kept["gate_3840"]))
    rec["ffn"]["gate_selections_nested"] = nested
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

def vllm_smoke(model_dir: Path, work: Path, vllm_python: str, context: int) -> dict:
    """Load the packaged init in the evaluation engine at ``context`` and greedily continue two prompts: the 3- and
    1-head GQA groups through vLLM's Qwen3 entry. A smoke check, not an equivalence test."""
    from stages.single_operator_budget import common as SC
    pkg = work / "smoke_package"
    SC.package(model_dir, pkg)
    script = (
        "import json,sys,math\n"
        "from vllm import LLM, SamplingParams\n"
        f"llm = LLM(model={str(pkg)!r}, max_model_len={int(context)}, dtype='bfloat16', gpu_memory_utilization=0.85, seed=0)\n"
        f"p = SamplingParams(temperature=0.0, max_tokens={SMOKE_TOKENS}, logprobs=1)\n"
        "outs = llm.generate(['The capital of France is', 'def fibonacci(n):'], p)\n"
        "rows = [{'tokens': len(o.outputs[0].token_ids), 'finite': all(math.isfinite(list(lp.values())[0].logprob) "
        "for lp in (o.outputs[0].logprobs or []))} for o in outs]\n"
        "print('SMOKE_RESULT ' + json.dumps(rows))\n")
    t0 = time.time()
    try:
        p = subprocess.run([vllm_python, "-c", script], capture_output=True, text=True, timeout=SMOKE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return {"ok": False, "why": f"timed out after {SMOKE_TIMEOUT_S} s", "seconds": round(time.time() - t0, 1)}
    line = next((x for x in p.stdout.splitlines() if x.startswith("SMOKE_RESULT ")), None)
    rows = json.loads(line.split(" ", 1)[1]) if line else None
    ok = p.returncode == 0 and bool(rows) and all(r["tokens"] > 0 and r["finite"] for r in rows)
    return {"ok": ok, "rows": rows, "returncode": p.returncode, "context": int(context),
            "seconds": round(time.time() - t0, 1), **({} if ok else {"stderr_tail": p.stderr[-3000:]})}


def build_arm(arm: str, ffn_kept: list[list[int]], heads: dict, rec: dict, s, adapter, teacher, root_sha: str,
              work: Path, device: str, vllm_python: str) -> dict:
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
    del m
    torch.cuda.empty_cache()
    ctx = int(d["evaluation"]["protocol"]["context"]["tokens"])
    a["vllm_smoke"] = vllm_smoke(ckpt, work / arm, vllm_python, ctx)
    a["gpu_peak"] = _gpu_peak(device)
    a["finished_utc"] = C.utc()
    return a


def init_record(arm: str, a: dict, relay: dict) -> dict:
    ck = a["checkpoint"]
    return {"schema": SCHEMA, "status": "COMPLETE", "arm": arm, "run_id": a["run_id"], "root_teacher": a["root"],
            "commit": {"selected_rows": [{"state_id": f"{arm}/{a['mapping']['content_digest'][:32]}",
                                          "path": "FFN + attention on the original teacher (ffn_attention_allocation)",
                                          "artifact_digest": ck["artifact_digest"],
                                          "single_shard_sha256": ck["shards"][0]["sha256"]}]},
            "checkpoint": ck, "gates": a["gates"], "mapping": a["mapping"], "ffn": a["ffn"],
            "attention": a["attention"], "vllm_smoke": a["vllm_smoke"], "state_evaluation": a.get("state_evaluation"),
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
    report = {"schema": REPORT_SCHEMA, "run_id": a.run_id, "started_utc": C.utc(), "status": "RUNNING", "arms": {}}

    def save() -> None:
        C.write_json(out / "report.json", report)

    ok = False
    try:
        bind()
        report["contract"] = contract()
        save()
        status.mark("CONTRACT_OK")
        if a.check_only:
            report["status"] = "CHECK_ONLY"
            ok = True
            return 0
        if a.resume:
            from stages.single_operator_budget import phase1_driver as P1
            report["resumed_from"] = P1.take_over(Path(a.resume), out)
        todo = [arm for arm in C.arm_names() if durable_init(out, arm) is None]
        report["already_durable"] = [arm for arm in C.arm_names() if arm not in todo]
        if todo:
            import torch
            from aadistill.initialization.specs.arch import get_adapter
            from stages.reasoning_inheritance.driver import _gpu_peak
            from stages.teacher_modes import full_search as FS
            from stages.teacher_parent_initialization import init_driver as TI
            d = C.read_json(C.DESIGN)
            s = TI.session(work / "session", a.device)
            adapter = get_adapter(s.config.target_spec.family)
            rec = {"run_id": a.run_id, "gates": {}, "started_utc": C.utc()}
            t0 = time.time()
            teacher, rec["root"] = FS.load_root(a.device)
            rec["seconds_teacher"] = round(time.time() - t0, 1)
            if rec["root"]["root_teacher_sha256"] != d["teacher"]["root_teacher_sha256"]:
                raise DriverError("the loaded teacher is not the design's root")
            root_sha = rec["root"]["root_teacher_sha256"]
            status.mark("TEACHER_LOADED")
            kept = select_ffn(rec, s, adapter, teacher, root_sha, work, a.device, out)
            C.write_json(out / "records" / "selection_run.json", rec)
            status.mark("FFN_GATES_PASSED")
            heads = attention_gate(rec, s, adapter, teacher, root_sha, work, a.device)
            C.write_json(out / "records" / "selection_run.json", rec)
            status.mark("ATTENTION_GATES_PASSED")
            for arm in todo:
                built = build_arm(arm, kept[arm], heads[arm], rec, s, adapter, teacher, root_sha, work, a.device,
                                  a.vllm_python)
                C.write_json(out / arm / "records" / "build.json", built)
                status.mark(f"INIT_BUILT:{arm}")
                persist(arm, out, work, a.run_id, status)
                report["arms"][arm] = {"init_record": f"{arm}/init_record.json",
                                       "vllm_smoke_ok": built["vllm_smoke"]["ok"]}
                save()
                shutil.rmtree(work / arm / "smoke_package", ignore_errors=True)
            report["gpu_peak"] = _gpu_peak(a.device)
            del teacher
            torch.cuda.empty_cache()
        missing = [arm for arm in C.arm_names() if durable_init(out, arm) is None]
        if missing:
            raise DriverError(f"no durable initialization for {missing}")
        smoke = {arm: bool((durable_init(out, arm) or {}).get("vllm_smoke", {}).get("ok")) for arm in C.arm_names()}
        report["vllm_smoke_ok"] = smoke
        report["status"] = "COMPLETE" if all(smoke.values()) else "BUILT_SMOKE_FAILED"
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
