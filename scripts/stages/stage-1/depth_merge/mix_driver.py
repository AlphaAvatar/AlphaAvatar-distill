#!/usr/bin/env python3
"""On-pod driver of V1-mix's initialization selection (session kind ``dmr1_mix_select``, arm ``depth_merge_mix``).

    cd /workspace/aad && HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/stages/stage-1:scripts/stages/stage-0/calibration_volume \\
        /opt/train/bin/python scripts/stages/stage-1/depth_merge/mix_driver.py --run-id <run> --out <evidence> \\
        --work <scratch> --status <file> --device cuda [--resume <secured evidence or archive>]

    # $0 on the dev box: the design's pins, the spans, the selection suite's identity (nothing loaded)
    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_merge/mix_driver.py \\
        --check-only --out <s>/out --work <s>/w --status <s>/st

What runs (``configs/stages/stage-1/depth_merge/mix_design.json``; V1's design gives the teacher, D and the spans):

1. the teacher (every shard hashed) and D rebuilt from it, tensor by tensor against D's digests (`build_driver.Gpu`);
2. V1's statistics file from its verified relay copy (sha256 pinned), V1's fold / permutation equivalence checks;
3. for each of the nine spans the three candidate blocks -- Keep (the kept block), Alpha (V1's M-act merge) and Delta
   (theta_a + sum (theta_i - theta_a), `delta_tensors`) -- and the reproduction gate: D with all nine Alpha blocks
   must save to V1's model.safetensors bytes (`alpha_reproduces_v1`);
4. the held-out score of D (state_eval_hybrid@v3, the session's evaluator);
5. the residual-update diagnostics of all 27 candidates (diagnostic only);
6. the selection: span by span, in order, each candidate written into the CURRENT student and the whole student scored
   on the selection set (`selection_evaluator`: calib.hybrid_d4_base@v2 under the forward baseline's state
   evaluation); the rule picks; ``records/steps/<k>.json`` is written the moment span k is decided;
7. the final: saved, reloaded, re-scored on both sets from the reloaded bytes, the structure checked, durable on the
   relay (when it is not D), ``depth_merge_mix/selection_record.json``.

A resume (``--resume``) restores the secured records; every decided span is rebuilt from the teacher and the statistics
and must reproduce its recorded identity; nothing decided is re-scored.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1", "scripts/stages/stage-0/calibration_volume"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_merge import build_driver as BD  # noqa: E402
from stages.depth_merge import merge as M  # noqa: E402
from stages.reasoning_inheritance.driver import Status, _gpu_peak, _ident_record, read_json, sha256_file, utc, write_json  # noqa: E402,E501

MIX_DESIGN = REPO / "configs/stages/stage-1/depth_merge/mix_design.json"
ARM = "depth_merge_mix"
SCHEMA = "aadistill.stage1.depth_merge_mix.selection_record/v1"
CANDIDATES = ("Keep", "Alpha", "Delta")
RELAY_ROOT = "durable/stage1_depth_merge/depth_merge_mix"
SELECTION_METRIC = "state.teacher_kl.equal_domain_mean"
#: V1's all-Alpha init (its init record): what D with the nine Alpha blocks must save to, byte for byte
V1_ALPHA_SHA256 = "99f638218762ee3d2b8a09940e860e3efbb9e181cb759ecfe94ca6bfeadefc63"


class MixError(RuntimeError):
    pass


def design() -> dict:
    return read_json(MIX_DESIGN)


def records(out: Path) -> Path:
    return Path(out) / ARM / "records"


def canonical_sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def spans() -> list[tuple[int, ...]]:
    """V1's merged spans (`merge.merge_spans` on V1's design), which must be the mix design's processed order."""
    with BD.bound("depth_merge"):
        got = M.merge_spans()
    want = [tuple(s) for s in design()["segments"]["processed_in_order"]]
    if got != want:
        raise MixError(f"V1's spans {got} are not the mix design's {want}")
    return got


def statistics_ref() -> dict:
    return design()["candidates"]["alpha_reuse"]["statistics"]


def tolerance() -> float:
    return float(design()["selection"]["rule"]["tolerance_nats"])


# ---- the candidates ------------------------------------------------------------------------------------------------

def delta_tensors(adapter, teacher, span) -> dict:
    """theta_a + sum_{i != a} (theta_i - theta_a) per adapter role, float64 on the host, from the ORIGINAL teacher's
    blocks: every parameter tensor of the block (`layer_merge._params` refuses a block with one it cannot reach)."""
    from aadistill.initialization.planning import layer_merge as LM
    blocks = adapter.blocks(teacher)
    t = [{k: v.cpu() for k, v in LM.block_tensors(adapter, blocks[b]).items()} for b in span]
    return {k: t[0][k] + sum((x[k] - t[0][k] for x in t[1:]), start=0.0 * t[0][k]) for k in t[0]}


def candidate_blocks(g, span, stats, device) -> tuple[dict, dict]:
    """The span's three candidate blocks as modules on ``device`` (deep copies of the teacher's block a holding each
    candidate's tensors, cast once to its dtype) and a record of each one's provenance."""
    from aadistill.initialization.planning import layer_merge as LM
    LMX = M.lmx()
    blocks = g.adapter.blocks(g.teacher)
    a = blocks[span[0]]
    keep = {k: v.cpu() for k, v in LM.block_tensors(g.adapter, a).items()}
    alpha, how = LMX.merged_tensors(g.adapter, g.teacher, span, "M-act", stats)
    delta = delta_tensors(g.adapter, g.teacher, span)
    out = {c: LM.block_like(g.adapter, a, t).to(device).eval()
           for c, t in (("Keep", keep), ("Alpha", alpha), ("Delta", delta))}
    rec = {"Keep": f"the teacher's block {span[0]} (D's)", "Alpha": how,
           "Delta": {"formula": f"theta_{span[0]} + sum over {list(span[1:])} of (theta_i - theta_{span[0]})",
                     "precision": "float64 from the bf16 teacher tensors, cast once to the block's dtype"}}
    if len(span) == 2:
        b = {k: v.cpu() for k, v in LM.block_tensors(g.adapter, blocks[span[1]]).items()}
        same = all(bool((LM._params(g.adapter, out["Delta"])[k].detach().cpu().double() == b[k]).all()) for k in b)
        rec["Delta"]["two_block_span"] = {"equals_theta_b_bit_for_bit": same,
                                          "weight_source": f"teacher block {span[1]}" if same else
                                          f"theta_{span[1]} up to rounding"}
    return out, rec


def block_params(adapter, block) -> dict:
    from aadistill.initialization.planning import layer_merge as LM
    return {k: v for k, v in LM._params(adapter, block).items()}


@contextlib.contextmanager
def _no_grad():
    import torch
    with torch.no_grad():
        yield


def write_into(adapter, student_block, cand_block) -> None:
    from aadistill.initialization.planning import layer_merge as LM
    with _no_grad():
        LM.write_block(adapter, student_block, {k: v.detach() for k, v in block_params(adapter, cand_block).items()})


def tensor_digests(model, prefix: str = "") -> dict[str, str]:
    from aadistill.initialization.planning import frozen_mapping as FM
    return {n: FM.tensor_sha256(t) for n, t in model.state_dict().items() if n.startswith(prefix)}


def identity_of(digests: dict[str, str]) -> str:
    """A student's identity: the sha256 of its per-tensor digests (the tied head is the embedding)."""
    return canonical_sha256({k: v for k, v in sorted(digests.items()) if k != "lm_head.weight"})


# ---- the scores ----------------------------------------------------------------------------------------------------

def selection_suite(work: Path, cal_items) -> tuple:
    """The selection set as a state-evaluation suite: the design's items file, grouped by the held-out suite's domain
    table, written under ``work`` (manifest + items). Refuses unless its items equal ``cal_items`` -- the calibration
    profile's prepared items, the ones V1's statistics read -- id for id and token for token."""
    from shared.evaluation.load_state_eval import load
    d = design()["selection"]["data"]
    src = REPO / d["items_file"]
    held = read_json(REPO / d["domains_from"])
    root = Path(work) / "selection_suite"
    root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, root / "items.jsonl")
    content = sha256_file(root / "items.jsonl")
    write_json(root / "manifest.json", {
        "schema": "aadistill.stage1.depth_merge_mix.selection_suite/v1", "suite_id": "mix_selection_calib_base",
        "version": 2, "domains": held["domains"], "general_domain": None, "critical_tags": [],
        "critical_groups": None, "content_sha256": content,
        "source": {"items": d["items_file"], "domains_from": d["domains_from"]}})
    suite, items, _manifest = load(root)
    cal = {str(i["item_id"]): [int(t) for t in i["ids"]] for i in cal_items}
    sel = {str(i.item_id): [int(t) for t in i.input_ids.reshape(-1).tolist()] for i in items}
    if cal != sel:
        raise MixError(f"the selection items ({len(sel)}) are not the calibration profile's items ({len(cal)}), id for "
                       "id and token for token, that the statistics read")
    return suite, items, content


def calibration_items(s) -> list:
    """The calibration profile's prepared items under session ``s`` (the statistics pass's own call path, without a
    model: `merge.calibration` less the batches)."""
    from aadistill.initialization.calibration.items import prepare_calibration_items
    from aadistill.initialization.calibration.profiles import get_profile, profile_for
    from aadistill.initialization.operators.base import get_implementation
    with BD.bound("depth_merge"):
        st = BD.design()["statistics"]
    impl = get_implementation(st["positions_of_operator"])
    prof = profile_for(impl, get_profile(st["profile_id"]))
    return prepare_calibration_items(prof.resolve(str(REPO)), profile_id=prof.qualified_id)


def selection_evaluator(g, work: Path):
    """The forward baseline's state evaluation over the selection set: the session evaluator's terms (position
    policy, Top-200 + tail support, execution, numerics, packed forward context) on the calibration profile's items,
    grouped by the held-out suite's domain table. Refuses items that are not the calibration the statistics read."""
    from aadistill.initialization.planning.metrics import StateEvaluator
    from aadistill.initialization.specs.metrics import ReferenceStrategy
    from stages.teacher_modes import full_search as FS
    suite, items, content = selection_suite(work, g.items)
    ev0 = g.s.evaluator
    ident = json.loads(FS.TEACHER.read_text())
    ev = StateEvaluator(suite, items, device=g.device, vocab_size=int(ident["architecture"]["vocab_size"]),
                        suite_content_sha256=content, position_policy=ev0.position_policy,
                        distribution_support=ev0.distribution_support, execution=ev0.execution,
                        numerics=ev0.numerics, reference_strategy=ReferenceStrategy.RECOMPUTE,
                        forward_context=ev0.forward_context)
    return ev, {"suite": "calib.hybrid_d4_base@v2 items, the held-out suite's domain table",
                "items_sha256": content, "n_items": len(items), "measurement_protocol_id": ev.measurement_protocol_id,
                "forward_context": ev0.forward_context.as_dict()}


def score(ev, model, label: str) -> dict:
    t0 = time.time()
    r = ev.evaluate(model, label)
    vals = dict(getattr(r, "values", {}) or {})
    return {"kl": float(vals[SELECTION_METRIC]), "seconds": round(time.time() - t0, 1),
            "values": {k: v for k, v in vals.items() if k.startswith(("state.teacher_kl", "state.top1", "state.nll",
                                                                      "state.reverse_kl"))}}


def decide(kl: dict[str, float], tol: float) -> tuple[str, list[str]]:
    """The design's rule: the candidates within ``tol`` of the minimum; Keep among them keeps the current weights,
    else the first of Alpha, Delta."""
    lo = min(kl.values())
    tied = [c for c in CANDIDATES if kl[c] <= lo + tol]
    return ("Keep" if "Keep" in tied else tied[0]), tied


# ---- the run -------------------------------------------------------------------------------------------------------

def fetch_statistics(work: Path) -> Path:
    from stages.teacher_parent_initialization import relay as R
    ref = statistics_ref()
    dest = Path(work) / "statistics"
    p = dest / ref["file"]
    if not (p.is_file() and sha256_file(p) == ref["sha256"]):
        #: V1's own verified relay record (committed with its evidence): the relay refuses a record never verified
        rec = read_json(REPO / ref["relay_record"]["path"])[ref["relay_record"]["key"]]
        if rec.get("files_sha256", {}).get(ref["file"]) != ref["sha256"] or rec.get("prefix") != ref["prefix"]:
            raise MixError("V1's relay record does not name the pinned statistics file")
        got = R.run_online("get", {"record": rec, "dest": str(dest)}, timeout_s=1800)
        if not got.get("verified"):
            raise MixError(f"V1's statistics did not restore from the relay: {str(got)[:400]}")
    if sha256_file(p) != ref["sha256"]:
        raise MixError("V1's statistics file on the pod is not the pinned one")
    return p


def alpha_reproduces_v1(g, cands: dict, work: Path) -> dict:
    """D with all nine Alpha blocks, saved: its model.safetensors must be V1's bytes."""
    from stages.teacher_parent_initialization import init_driver as TI
    m = copy.deepcopy(g.base).to("cpu")
    kept = [int(b) for b in g.sel["kept_blocks"]]
    for s, c in cands.items():
        write_into(g.adapter, g.adapter.blocks(m)[kept.index(s[0])], c["Alpha"])
    ckpt = Path(work) / "alpha_check"
    ident = TI._save(g.adapter, m, ckpt)
    sha = ident.shards[0].sha256
    del m
    shutil.rmtree(ckpt, ignore_errors=True)
    out = {"model_safetensors_sha256": sha, "v1": V1_ALPHA_SHA256, "equal": sha == V1_ALPHA_SHA256}
    if not out["equal"]:
        raise MixError(f"D with V1's nine Alpha blocks saves to {sha[:12]}, not V1's {V1_ALPHA_SHA256[:12]}: the "
                       "statistics or the merge code do not reproduce V1")
    return out


def run(out: Path, work: Path, device: str, status: Status, run_id: str) -> dict:
    import torch
    from safetensors.torch import load_file
    from aadistill.initialization.planning import frozen_mapping as FM
    from stages.teacher_parent_initialization import init_driver as TI
    LMX = M.lmx()
    rp = records(out) / "selection.json"
    rec = read_json(rp) if rp.is_file() else {"schema": SCHEMA, "run_id": run_id, "started_utc": utc(),
                                             "design_sha256": sha256_file(MIX_DESIGN), "attempts": []}
    rec["attempts"].append({"run_id": run_id, "utc": utc()})
    write_json(rp, rec)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    sp = spans()
    with BD.bound("depth_merge"):
        g = BD.open_gpu(Path(work), device, rec)
    status.mark("TEACHER_AND_D_READY")
    kept = [int(b) for b in g.sel["kept_blocks"]]
    idx = {s: kept.index(s[0]) for s in sp}
    stats = load_file(str(fetch_statistics(Path(work))))
    eq = LMX.equivalence_checks(g.adapter, g.teacher, sp, stats, next(iter(g.batches())),
                                float(read_json(BD.REPO / "configs/stages/stage-1/depth_merge/design.json")
                                      ["checks"]["fold_equivalence"]["tolerance"]))
    rec["equivalence"] = eq
    write_json(rp, rec)
    if not eq["passed"]:
        raise MixError(f"V1's folding / permutation does not reproduce the blocks here: worst {eq['worst']}")
    dev = next(g.teacher.parameters()).device
    cands, how = {}, {}
    for s in sp:
        cands[s], how[str(list(s))] = candidate_blocks(g, s, stats, dev)
    rec["candidates"] = how
    rec["alpha_reproduces_v1"] = alpha_reproduces_v1(g, cands, Path(work))
    write_json(rp, rec)
    status.mark("CANDIDATES_BUILT")
    student = g.base.to(dev)
    student.config.use_cache = False
    student.eval()
    d_digests = M.base_digests()
    have = tensor_digests(student)
    bad = [n for n in d_digests if have.get(n) != d_digests[n]]
    if bad:
        raise MixError(f"the student on the device is not D: {bad[:4]}")
    d_identity = identity_of(have)
    #: the held-out score of D (the session's evaluator: state_eval_hybrid@v3); binding the teacher costs nothing
    #: (RECOMPUTE): a resume that skips D's score still binds it for the final's
    g.s.evaluator.prime_reference(g.teacher)
    if "held_out_D" not in rec:
        rec["held_out_D"] = {"measurement_protocol_id": g.s.evaluator.measurement_protocol_id,
                             **score(g.s.evaluator, student, "D")}
        write_json(rp, rec)
    if "diagnostics" not in rec:
        try:
            rec["diagnostics"] = LMX.diagnostics(g.adapter, g.teacher, sp,
                                                 {c: {s[0]: cands[s][c] for s in sp} for c in CANDIDATES},
                                                 g.batches, g.active)
        except Exception as exc:  # noqa: BLE001
            rec["diagnostics"] = {"error": f"{type(exc).__name__}: {str(exc)[:1500]}", "role": "diagnostic only"}
        write_json(rp, rec)
    status.mark("DIAGNOSTICS_RECORDED")
    ev, rec["selection_suite"] = selection_evaluator(g, Path(work))
    ev.prime_reference(g.teacher)
    tol = tolerance()
    current = d_identity
    steps_dir = records(out) / "steps"
    steps_dir.mkdir(parents=True, exist_ok=True)
    accepted_kl = None
    for k, s in enumerate(sp):
        blk = g.adapter.blocks(student)[idx[s]]
        prefix = f"model.layers.{idx[s]}."
        sf = steps_dir / f"{k:02d}.json"
        if sf.is_file():                                     #: decided by an earlier attempt: rebuild, never re-score
            st = read_json(sf)
            if st["current_before"] != current:
                raise MixError(f"span {list(s)}: the rebuilt student before it is not the recorded one")
            write_into(g.adapter, blk, cands[s][st["decision"]])
            got = identity_of({**have, **tensor_digests(student, prefix)})
            if got != st["accepted_identity"]:
                raise MixError(f"span {list(s)}: the rebuilt {st['decision']} student is not the recorded one")
            have.update(tensor_digests(student, prefix))
            current, accepted_kl = got, st["scores"][st["decision"]]["kl"]
            status.mark(f"SPAN_TAKEN_OVER:{k}")
            continue
        sc, blocks_d = {}, {}
        for c in CANDIDATES:
            write_into(g.adapter, blk, cands[s][c])
            blocks_d[c] = tensor_digests(student, prefix)
            ident = identity_of({**have, **blocks_d[c]})
            sc[c] = {"identity": ident, **score(ev, student, f"span{k}:{c}:{ident[:16]}")}
            status.mark(f"SCORED:{k}:{c}")
        if accepted_kl is not None and abs(sc["Keep"]["kl"] - accepted_kl) > tol:
            raise MixError(f"span {list(s)}: the accepted student re-scores {sc['Keep']['kl']} against {accepted_kl}: "
                           "the measurement is not repeatable within the tolerance")
        choice, tied = decide({c: sc[c]["kl"] for c in CANDIDATES}, tol)
        write_into(g.adapter, blk, cands[s][choice])
        have.update(blocks_d[choice])
        step = {"span": list(s), "student_block": idx[s], "order": k, "current_before": current,
                "keep_is_the_previous_acceptance": accepted_kl is not None,
                "keep_rescore_minus_accepted": (None if accepted_kl is None else sc["Keep"]["kl"] - accepted_kl),
                "scores": sc, "within_tolerance": tied, "tolerance_nats": tol, "decision": choice,
                "accepted_identity": identity_of(have), "accepted_kl": sc[choice]["kl"],
                "block_digests": blocks_d, "utc": utc()}
        write_json(sf, step)
        current, accepted_kl = step["accepted_identity"], sc[choice]["kl"]
        status.mark(f"SPAN_DECIDED:{k}:{choice}")
    rec["selection"] = {"decisions": {str(read_json(steps_dir / f"{k:02d}.json")["span"]):
                                      read_json(steps_dir / f"{k:02d}.json")["decision"] for k in range(len(sp))},
                        "D_kl": read_json(steps_dir / "00.json")["scores"]["Keep"]["kl"],
                        "final_kl": accepted_kl, "final_identity": current, "D_identity": d_identity}
    write_json(rp, rec)
    del cands
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    # ---- the final: what is saved is what is scored
    if current == d_identity:
        rec["final"] = {"no_new_initialization": True, "why": "every span kept Keep: the final is D, tensor for tensor"}
    else:
        ckpt = Path(work) / "products" / "init"
        ident = TI._save(g.adapter, student, ckpt)
        files = {"model.safetensors": ident.shards[0].sha256, "config.json": sha256_file(ckpt / "config.json")}
        want = read_json(REPO / "configs/stages/stage-1/depth_merge/design.json")["baseline"]["init_record"]
        n_params = int(sum(p.numel() for p in student.parameters()))
        changed = {f"model.layers.{idx[s]}." for s in sp
                   if read_json(steps_dir / f"{sp.index(s):02d}.json")["decision"] != "Keep"}
        sd_dig = tensor_digests(student)
        outside = [n for n in d_digests if not any(n.startswith(p) for p in changed) and sd_dig.get(n) != d_digests[n]]
        del student
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        m = g.adapter.load(str(ckpt), device=device)
        m.config.use_cache = False
        m.eval()
        reloaded = score(ev, m, f"final:{ident.artifact_digest[:16]}")
        held = score(g.s.evaluator, m, f"final:{ident.artifact_digest[:16]}")
        rec["final"] = {**_ident_record(ident), "files_sha256": files, "num_parameters_counted": n_params,
                        "config_file_is_D_s": files["config.json"] == want["config_json_sha256"],
                        "num_parameters_match_D": n_params == int(want["num_parameters"]),
                        "tensors_outside_changed_spans_equal_D": not outside, "outside_differ": outside[:8],
                        "selection_kl_reloaded": reloaded,
                        "reloaded_equals_accepted": abs(reloaded["kl"] - accepted_kl) <= tol,
                        "held_out": {"measurement_protocol_id": g.s.evaluator.measurement_protocol_id, **held}}
        write_json(rp, rec)
        if not (rec["final"]["config_file_is_D_s"] and rec["final"]["num_parameters_match_D"] and not outside
                and rec["final"]["reloaded_equals_accepted"]):
            raise MixError(f"the saved final is not the selected student: {json.dumps(rec['final'])[:800]}")
        status.mark("FINAL_SAVED_AND_RESCORED")
        from stages.teacher_parent_initialization import relay as R
        prefix = f"{RELAY_ROOT}/init/{ident.artifact_digest[:16]}"
        nbytes = sum((ckpt / f).stat().st_size for f in files)
        res = R.run_online("put", {"files": {f: str(ckpt / f) for f in files}, "prefix": prefix,
                                   "message": f"V1-mix {run_id}: the selected initialization", "scratch": str(work)},
                           timeout_s=max(3600.0, nbytes / 2.6e6 * 1.25 + 600))
        rec["final"]["relay"] = {**res, "prefix": prefix}
        write_json(rp, rec)
        if not (res.get("verified") is True and res.get("files_sha256") == files):
            raise MixError(f"the final did not verify on the relay: {str(res)[:600]}")
        status.mark("FINAL_DURABLE")
    rec["gpu_peak"] = _gpu_peak(device)
    rec["finished_utc"] = utc()
    rec["status"] = "COMPLETE"
    write_json(rp, rec)
    return rec


def restore(src: Path, out: Path) -> None:
    """A previous attempt's secured records (a directory or a .tgz) into ``out`` (never over a newer file)."""
    import tarfile
    src = Path(src)
    if src.is_file():
        tmp = Path(out).parent / "resume_extract"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        with tarfile.open(src) as t:
            t.extractall(tmp, filter="data")
        src = next((p for p in tmp.rglob(f"{ARM}/records") if p.is_dir()), tmp).parent
    for p in sorted(Path(src).rglob("*")):
        if p.is_file() and f"{ARM}/records" in p.as_posix():
            rel = p.as_posix().split(f"{ARM}/records/", 1)[1]
            dest = records(out) / rel
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dest)


def relay_need() -> dict:
    """What the session adds to the relay: the selected initialization (D's structure, so D's model.safetensors bytes
    and its config) and the registered 1 GiB margin; nothing else is uploaded (the records come home on the polls)."""
    base = read_json(REPO / "configs/stages/stage-1/depth_merge/design.json")["baseline"]["init_record"]["relay"]["bytes"]
    init = int(base["init/model.safetensors"]) + int(base["init/config.json"])
    margin = 2 ** 30
    return {"init_bytes": init, "margin_bytes": margin, "need_bytes": init + margin,
            "need_gib": round((init + margin) / 2 ** 30, 2),
            "rule": "the selected initialization at D's size plus 1 GiB; a run that keeps D uploads nothing"}


def completion_problems(out: Path) -> dict:
    """Why the secured evidence is not a complete selection (empty when it is): the record COMPLETE, every span
    decided, and the selected initialization verified on the relay unless the selection kept D."""
    p = records(out) / "selection.json"
    if not p.is_file():
        return {"selection": f"no selection record at {p}"}
    rec = read_json(p)
    bad = {}
    if rec.get("status") != "COMPLETE":
        bad["status"] = rec.get("status") or "not complete"
    n = len(design()["segments"]["processed_in_order"])
    got = len(list((records(out) / "steps").glob("*.json")))
    if got != n:
        bad["steps"] = f"{got} of {n} spans decided"
    fin = rec.get("final") or {}
    if not fin.get("no_new_initialization") and (fin.get("relay") or {}).get("verified") is not True:
        bad["final_relay"] = "the selected initialization is not verified on the relay"
    return bad


def check_only(work: Path) -> dict:
    """$0 on the dev box: the design's pins, the spans, and the selection suite built from the design's items and
    checked against the calibration profile's items under the session (CPU; no teacher, no model)."""
    from stages.teacher_parent_initialization import init_driver as TI
    sp = spans()
    s = TI.session(Path(work) / "session", "cpu")
    suite, items, content = selection_suite(Path(work), calibration_items(s))
    return {"design_sha256": sha256_file(MIX_DESIGN), "spans": [list(x) for x in sp], "statistics": statistics_ref(),
            "tolerance_nats": tolerance(), "candidates": list(CANDIDATES),
            "selection_suite": {"items_sha256": content, "n_items": len(items),
                                "subtypes": sum(len(v) for v in suite.subtypes.values()),
                                "equals_the_calibration_profile_items": True},
            "relay_need": relay_need()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", default="check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    status = Status(Path(a.status))
    out, work = Path(a.out), Path(a.work)
    try:
        if a.check_only:
            print(json.dumps(check_only(work), indent=1))
            return 0
        if a.resume:
            restore(Path(a.resume), out)
        status.mark("MIX_SELECTION_STARTED")
        rec = run(out, work, a.device, status, a.run_id)
        report = {"schema": SCHEMA, "run_id": a.run_id, "status": rec.get("status"),
                  "selection": rec.get("selection"), "final": rec.get("final"), "finished_utc": utc()}
        write_json(out / ARM / "report.json", report)
        write_json(out / "report.json", report)            #: what the launcher's products check reads
        status.mark("ALL_DONE")
        return 0
    except Exception as exc:  # noqa: BLE001
        write_json(out / ARM / "error.json", {"error": f"{type(exc).__name__}: {exc}",
                                              "traceback": traceback.format_exc()[-6000:], "utc": utc()})
        status.mark("RUN_FAILED")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
