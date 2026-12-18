#!/usr/bin/env python3
"""On-pod driver of U-FL-Merge's build (session kind ``ufl_merge_build``): the aligned equal-weight merge of U-FL's
spans, built from the teacher, checked, and durable before it is COMPLETE.

    cd /workspace/aad && HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/stages/stage-1:scripts/stages/stage-0/calibration_volume \\
        /opt/train/bin/python scripts/stages/stage-1/depth_recurrence/ufl_merge_build.py --run-id <run> --out <evidence> \\
        --work <scratch> --status <file> --device cuda [--session-deadline-utc <t>] [--resume <secured evidence>]

    # $0 on the dev box: the pins, the spans, U-FL's digests, the session's operator config hashes and the products'
    # identities (no teacher, no GPU)
    PYTHONPATH=src:scripts:scripts/stages/stage-1:scripts/stages/stage-0/calibration_volume .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/ufl_merge_build.py --check-only --out <s>/out --work <s>/w \\
        --status <s>/st --device cpu

Products, in order, each recorded the moment it exists (``out/ufl_merge/records/build.json``; the pod's evidence is
pulled to the dev box at every poll):

1. **the contract** ($0): every imported U-FL record is the pinned bytes and the spans are U-FL's
   (`ufl_merge.pin_problems`, `ufl_merge.spans`); the packed search's session derives the journal's operator config
   hashes (`teacher_parent_initialization.init_driver.contract`, as DMR1 V1's build); the products' identities
   (`ufl_merge.identity`).
2. **the statistics**: one forward of the unmodified teacher over the calibration at the statistics positions
   (RI-LM1's `collect_statistics`, every layer of the 14 multi-member spans), the counts checked against the design;
   the 20 alignments pair by pair (`depth_merge.merge.pair_alignments`: each persisted with its inputs' identity the
   moment it exists; DMR1 V1's pair 1->2 offered for reuse under the same inputs only); the permutations saved
   (``merge_statistics.safetensors``) and put on the relay.
3. **the weights**: folding and each permutation checked against the unmodified teacher layer (RI-LM1's
   `equivalence_checks`; a failure stops the build); U-FL's init rebuilt from the teacher and proved to be U-FL's,
   then each multi-member block rewritten (`ufl_merge.build_candidate`); the candidate's state against U-FL's digests;
   saved as U-FL's init was (`adapter.save` of the inner model); the file against U-FL's digests and config; reloaded by
   the teacher's class (every tensor the file's, finite logits); with U-FL's recurrent config, the recurrent family
   (16 blocks, U-FL's layer_to_block, 36 logical layers, finite logits). The record is written BUILT before any upload.
4. **durability**: the init's two files put on the relay and verified by a fresh download (ON_RELAY), then handed off
   (COMPLETE); a takeover finds an upload that finished before an attempt was lost by its prefix and content hashes.

**Takeover** (``--resume``: the launcher's resume archive or the earlier ``out`` directory, taken over into ``out`` at
the same relative paths by `take_over`, its manifest checked, the earlier attempt's own report left behind): a COMPLETE
init record under this identity ends the run without the teacher; an ON_RELAY one retries only the handoff; a BUILT
one is put from its local files or recovered from the relay, else rebuilt; statistics under this identity are reused
(local, or fetched from the relay); a persisted pair under the same inputs is reused, the statistics recollected
around it when they were not complete. A record under another identity is set aside, never reused.

Nothing here trains, evaluates or reads eval-set-1. The diagnostics of the merged init (its initial hidden-state error,
norms and gradient ratios) are the training session's step-0 validation, state probe and gradient monitor, as for U-FL.
"""
from __future__ import annotations

import argparse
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

from stages.depth_recurrence import ufl_merge as UM  # noqa: E402

SCHEMA_REPORT = "aadistill.stage1.depth_recurrence.ufl_merge_build_report/v1"


class BuildError(RuntimeError):
    pass


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(p: Path, doc) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.partial")
    tmp.write_text(json.dumps(doc, indent=1, allow_nan=False, default=str) + "\n")
    os.replace(tmp, p)


class Status:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def mark(self, m: str) -> None:
        with open(self.path, "a") as f:
            f.write(f"{utc()} MARKER:{m}\n")


def records(out: Path) -> Path:
    return Path(out) / UM.OUT_DIR / "records"


def stats_path(out: Path) -> Path:
    return records(out) / f"{UM.STATS}.safetensors"


def init_path(out: Path) -> Path:
    return UM.out_record(out)


def read(p: Path) -> dict | None:
    return json.loads(Path(p).read_text()) if Path(p).is_file() else None


# ---- 1. the contract and the identities ($0) -----------------------------------------------------------------------

def contract(work: Path, device: str) -> dict:
    from stages.teacher_parent_initialization import init_driver as TI
    bad = UM.pin_problems()
    if bad:
        raise BuildError("; ".join(bad))
    sp = UM.spans()
    UM.ufl_digests()
    base = TI.contract(work, device)
    s = TI.session(work / "session", device)
    pp = s.config.position_policy
    return {"merge_design_sha256": UM.sha256_file(UM.MERGE_DESIGN), "spans": [list(x) for x in sp],
            "pairs": [list(p) for p in UM.pairs(sp)], "session_contract": base,
            "method_identity": UM.method_identity(), "execution": s.execution.as_fingerprint(),
            "position_policy": {"qualified_id": pp.qualified_id, "policy_hash": pp.policy_hash}}


def stamp(ident: dict, what: str) -> dict:
    keys = ("teacher", "mapping", "calibration", "statistics_code") + (("base", "merge") if what == "checkpoint" else ())
    return {"sha256": ident[what], "parts": {k: ident["parts"][k] for k in keys}}


# ---- the teacher-side context (GPU), opened only when a product has to be made --------------------------------------

class Gpu:
    def __init__(self, work: Path, device: str, rec: dict):
        import torch
        from aadistill.initialization.specs.arch import get_adapter
        from stages.depth_merge import merge as M
        from stages.teacher_modes import full_search as FS
        from stages.teacher_parent_initialization import init_driver as TI
        torch.backends.cuda.matmul.allow_tf32 = False             #: PearsonMoments refuses TF32
        torch.set_float32_matmul_precision("highest")
        d = UM.merge_design()
        self.device = device
        self.s = TI.session(work / "session", device)
        self.adapter = get_adapter(self.s.config.target_spec.family)
        self.teacher, root = FS.load_root(device)
        rec["root"] = root
        if root["root_teacher_sha256"] != d["teacher"]["root_teacher_sha256"]:
            raise BuildError("the loaded teacher is not the design's root")
        self.n_q, self.n_kv, self.hd = self.adapter.head_groups(self.adapter.spec_of(self.teacher))
        self.spans = UM.spans()
        self.merged = UM.merged_spans(self.spans)
        self.digests = UM.ufl_digests()
        self.items, self.active, self.batches = M.calibration(self.s, self.teacher, device, d)


# ---- 2. the statistics ---------------------------------------------------------------------------------------------

def persisted_pairs(out: Path) -> dict:
    """This build's persisted pairs (``records/alignments/<a>-<b>.json``), then the design's reuse candidates for pairs
    not persisted here (DMR1 V1's 1->2), each offered to `pair_alignments`, which reuses one only under the same
    inputs."""
    out_pairs = {}
    d = records(out) / "alignments"
    if d.is_dir():
        for p in sorted(d.glob("*.json")):
            out_pairs[p.stem.replace("-", "->")] = json.loads(p.read_text())
    for tag, v in UM.merge_design()["alignment"]["reuse_candidates"].items():
        if isinstance(v, dict) and tag not in out_pairs:
            p = REPO / v["path"]
            if p.is_file() and UM.sha256_file(p) == v["sha256"]:
                out_pairs[tag] = {**json.loads(p.read_text()), "offered_from": v["path"]}
    return out_pairs


def statistics_step(g: Gpu, rec: dict, out: Path, status: Status, run_id: str) -> dict:
    import torch
    from safetensors.torch import save_file
    from stages.depth_merge import merge as M
    LMX = M.lmx()
    d = UM.merge_design()
    t0 = time.time()
    st = LMX.collect_statistics(g.adapter, g.teacher, g.merged, g.batches, g.active)
    exp = d["statistics"]["expected"]
    srec = {"sequences": st.sequences, "positions": st.positions, "seconds": round(time.time() - t0, 1),
            "position_policy": g.active.report(), "forward_context": g.s.config.forward_context.as_dict()}
    if (st.sequences, st.positions) != (exp["packed_sequences"], exp["statistics_positions"]):
        raise BuildError(f"{st.sequences} sequences / {st.positions} positions, the design expects "
                         f"{exp['packed_sequences']} / {exp['statistics_positions']}")
    rec["statistics"] = srec
    write_json(records(out) / "build.json", rec)
    status.mark("STATISTICS_COLLECTED")

    def on_pair(tag: str, x: dict) -> None:
        write_json(records(out) / "alignments" / f"{tag.replace('->', '-')}.json", {**x, "run_id": run_id, "utc": utc()})
        status.mark(f"PAIR_ALIGNED:{tag}")
    t1 = time.time()
    al, srec["alignment_reuse"] = M.pair_alignments(st, g.n_q, g.n_kv, persisted=persisted_pairs(out), on_pair=on_pair)
    srec["alignment_seconds"] = round(time.time() - t1, 1)
    stats = LMX.statistics_tensors(st, al)
    del st
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    p = stats_path(out)
    tmp = p.with_name(f".{p.name}.partial")
    save_file(stats, str(tmp))
    os.replace(tmp, p)
    srec.update(tensors_sha256=UM.sha256_file(p), bytes=p.stat().st_size, saved_utc=utc(),
                pairs={f"{a}->{b}": x["summary"] for (a, b), x in al.items()},
                permutation_sha256={k: hashlib.sha256(v.numpy().tobytes()).hexdigest()
                                    for k, v in stats.items() if "perm" in k},
                not_read_by_the_merge=sorted(k for k in stats if "perm" not in k))
    return srec


def put_statistics(rec: dict, out: Path, work: Path, run_id: str, status: Status) -> dict:
    from stages.teacher_parent_initialization import relay as R
    d = UM.merge_design()
    sha = rec["statistics"]["tensors_sha256"]
    prefix = f"{d['storage']['relay_prefix_root']}/{UM.ARM}/statistics/{sha[:16]}"
    files = {f"statistics/{UM.STATS}.safetensors": str(stats_path(out))}
    res = R.run_online("put", {"files": files, "prefix": prefix, "message": f"U-FL-Merge {run_id}: statistics",
                               "scratch": str(work)}, timeout_s=1800)
    if not (res.get("verified") is True and res.get("files_sha256") == {f"statistics/{UM.STATS}.safetensors": sha}):
        raise BuildError(f"the statistics' relay copy did not verify: {str(res)[:400]}")
    status.mark("STATISTICS_ON_RELAY")
    return res


def restore_statistics(rec: dict, out: Path, work: Path) -> bool:
    """The statistics file from its verified relay copy (re-hashed), when it is not here; True when it is here after."""
    from stages.teacher_parent_initialization import relay as R
    p = stats_path(out)
    want = rec["statistics"]["tensors_sha256"]
    if p.is_file() and UM.sha256_file(p) == want:
        return True
    r = (rec["statistics"].get("relay") or {})
    if r.get("verified") is not True:
        return False
    dest = Path(work) / "restore_statistics"
    shutil.rmtree(dest, ignore_errors=True)
    got = R.run_online("get", {"record": r, "dest": str(dest)}, timeout_s=1800)
    src = dest / f"statistics/{UM.STATS}.safetensors"
    if got.get("verified") is not True or not src.is_file() or UM.sha256_file(src) != want:
        return False
    p.parent.mkdir(parents=True, exist_ok=True)
    os.replace(src, p)
    return True


# ---- 3. the weights ---------------------------------------------------------------------------------------------------

def reload_check(g: Gpu, ckpt: Path, file_digests: dict) -> dict:
    """The saved init loaded by the teacher's own class: no missing, unexpected or mismatched key; every parameter's
    bytes the file's; the head tied to the embedding; 16 layers; finite logits on a probe."""
    import torch
    from stages.depth_margin_selection.init_check import tensor_sha256
    attn = getattr(g.teacher.config, "_attn_implementation", None) or "sdpa"
    dtype = next(g.teacher.parameters()).dtype
    m, info = type(g.teacher).from_pretrained(str(ckpt), dtype=dtype, attn_implementation=attn, output_loading_info=True)
    m = m.to(g.device).eval()
    info = {k: sorted(str(x) for x in (v or [])) for k, v in dict(info).items()}
    inner = getattr(m, "model", m)
    sd = inner.state_dict()
    not_file = sorted(k for k, t in sd.items() if file_digests.get(k) != tensor_sha256(t))
    tied = bool(m.lm_head.weight.data_ptr() == inner.embed_tokens.weight.data_ptr())
    with torch.no_grad():
        ids = torch.arange(1, 129, device=g.device).unsqueeze(0)
        finite = bool(torch.isfinite(m(input_ids=ids, use_cache=False).logits).all())
    res = {"class": type(g.teacher).__name__, "attention": attn, "loading_info": info, "not_the_file_s_bytes": not_file,
           "head_tied_to_embedding": tied, "layers": int(m.config.num_hidden_layers), "logits_finite": finite,
           "parameters": int(sum(p.numel() for p in m.parameters()))}
    res["ok"] = bool(not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
                     and not not_file and tied and res["layers"] == len(g.spans) and finite)
    del m
    return res


def recurrent_check(g: Gpu, ckpt: Path, work: Path) -> dict:
    """The saved init as the training session stages it: U-FL's recurrent config written over its config
    (`depth_merge.train_driver.write_recurrent_config`'s text, here from U-FL's committed file) and loaded as the
    recurrent family (`engine_check.load_hf`): 16 parameter blocks, U-FL's layer_to_block, 36 logical layers, the
    parameter count, finite logits with and without the cache."""
    import torch
    from stages.depth_recurrence import engine_check as EC
    ufl = UM.imported("ufl_init_record")
    cfg = ufl["execution"]["config"]
    dest = Path(work) / "recurrent_check"
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    os.symlink(Path(ckpt).resolve() / "model.safetensors", dest / "model.safetensors")
    shutil.copyfile(REPO / cfg["path"], dest / "config.json")
    if UM.sha256_file(dest / "config.json") != cfg["sha256"]:
        raise BuildError("U-FL's recurrent config is not the bytes its record names")
    m = EC.load_hf(dest, g.device, dtype=next(g.teacher.parameters()).dtype)
    c = m.config
    l2b = list(getattr(c, "layer_to_block", []) or [])
    n_blocks = len(set(l2b))
    with torch.no_grad():
        ids = torch.arange(1, 129, device=g.device).unsqueeze(0)
        a = m(input_ids=ids, use_cache=False).logits
        b = m(input_ids=ids, use_cache=True).logits
    res = {"family": type(m).__name__, "layer_to_block_is_ufl_s": l2b == ufl["execution"]["layer_to_block"],
           "parameter_blocks": n_blocks, "num_parameter_blocks": int(getattr(c, "num_parameter_blocks", -1)),
           "logical_layers": int(c.num_hidden_layers), "parameters": int(sum(p.numel() for p in m.parameters())),
           "logits_finite_without_and_with_cache": bool(torch.isfinite(a).all() and torch.isfinite(b).all()),
           "config_sha256": cfg["sha256"],
           "note": "a structure and finiteness check; incremental decoding against the uncached forward is the training "
                   "session's engine check (engine_check.hf_cache_check), on these weights"}
    res["ok"] = bool(res["layer_to_block_is_ufl_s"] and n_blocks == int(ufl["execution"]["n_parameter_blocks"])
                     and res["num_parameter_blocks"] == n_blocks
                     and res["logical_layers"] == int(ufl["execution"]["n_logical_layers"])
                     and res["logits_finite_without_and_with_cache"])
    del m
    return res


def weights_step(g: Gpu, rec: dict, out: Path, work: Path, status: Status, ident: dict, run_id: str) -> dict:
    """The checks and the candidate from the saved statistics file; returns the BUILT init record (written before any
    upload)."""
    import torch
    from safetensors.torch import load_file
    from aadistill.initialization.specs.artifact import identify_checkpoint
    from stages.depth_merge import merge as M
    LMX = M.lmx()
    d = UM.merge_design()
    p = stats_path(out)
    if UM.sha256_file(p) != rec["statistics"]["tensors_sha256"]:
        raise BuildError("the statistics file is not the one the build record names")
    stats = load_file(str(p))
    tol = min(float(d["checks"]["fold_equivalence"]["tolerance"]), float(d["checks"]["permutation_equivalence"]["tolerance"]))
    eq = LMX.equivalence_checks(g.adapter, g.teacher, g.merged, stats, next(iter(g.batches())), tol)
    rec.setdefault("checks", {})["equivalence"] = eq
    write_json(records(out) / "build.json", rec)
    if not eq["passed"]:
        raise BuildError(f"folding / permutation does not reproduce the layer: worst {eq['worst']}, non-finite "
                         f"{eq['non_finite']} (tolerance {tol})")
    status.mark("EQUIVALENCE_PASSED")
    perms = {k: v for k, v in stats.items() if "perm" in k}             #: the merge reads permutations only
    child, cand = UM.build_candidate(g.adapter, g.teacher, g.spans, perms, g.digests, seed=int(d["build"]["init_seed"]))
    rec["candidate"] = cand
    rec["checks"]["state"] = UM.state_check(child, g.spans, g.digests)
    if not rec["checks"]["state"]["ok"]:
        raise BuildError(f"the candidate's state: {rec['checks']['state']['problems']}")
    ckpt = Path(work) / "init"
    shutil.rmtree(ckpt, ignore_errors=True)
    ckpt.mkdir(parents=True)
    g.adapter.save(getattr(child, "model", child), str(ckpt))           #: as U-FL's init was (inits.build)
    del child
    status.mark("INIT_SAVED")
    ufl_files = UM.ufl_init_files()
    fc = UM.file_check(ckpt, g.spans, g.digests, ufl_files["config.json"])
    rec["checks"]["file"] = fc
    write_json(records(out) / "build.json", rec)
    if not fc["ok"]:
        raise BuildError(f"the saved init: {fc['problems']}")
    from safetensors import safe_open
    from stages.depth_margin_selection.init_check import tensor_sha256
    with safe_open(str(ckpt / "model.safetensors"), framework="pt") as h:
        file_digests = {k: tensor_sha256(h.get_tensor(k)) for k in h.keys()}
    rec["checks"]["reload"] = reload_check(g, ckpt, file_digests)
    rec["checks"]["recurrent"] = recurrent_check(g, ckpt, work)
    write_json(records(out) / "build.json", rec)
    for k in ("reload", "recurrent"):
        if not rec["checks"][k]["ok"]:
            raise BuildError(f"the {k} check: {rec['checks'][k]}")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    from transformers import AutoConfig
    spec = g.adapter.spec_from_config(AutoConfig.from_pretrained(str(ckpt)))
    ci = identify_checkpoint(ckpt, adapter=g.adapter, spec=spec, num_parameters=g.adapter.param_count(spec))
    files = {n: UM.sha256_file(ckpt / n) for n in UM.INIT_FILES}
    if len(ci.shards) != 1 or ci.shards[0].sha256 != files["model.safetensors"]:
        raise BuildError("the init is not one model.safetensors shard")
    status.mark("INIT_CHECKED")
    return {"schema": UM.SCHEMA_MERGE, "status": "BUILT", "arm": UM.ARM, "run_id": run_id,
            "merge_design_sha256": UM.sha256_file(UM.MERGE_DESIGN), "method": d["method"]["id"],
            "root_teacher": {k: rec["root"][k] for k in ("root_teacher_id", "root_teacher_sha256")},
            "identity": stamp(ident, "checkpoint"),
            "commit": {"selected_rows": [{"state_id": f"{UM.ARM}:{ci.artifact_digest[:16]}",
                                          "single_shard_sha256": files["model.safetensors"]}]},
            "checkpoint": {"files_sha256": files, "bytes": {n: (ckpt / n).stat().st_size for n in UM.INIT_FILES},
                           "artifact_digest": ci.artifact_digest, "config_sha256": ci.config_sha256,
                           "num_parameters": int(ci.num_parameters), "arch_signature": ci.arch_signature,
                           "statistics_sha256": rec["statistics"]["tensors_sha256"]},
            "checks": {k: rec["checks"][k] for k in ("equivalence", "state", "file", "reload", "recurrent")},
            "candidate": cand, "relay": {}, "built_utc": utc(), "authorizes": "nothing"}


# ---- 4. durability -------------------------------------------------------------------------------------------------

def prefix_of(rec: dict) -> tuple[str, str]:
    root = f"{UM.merge_design()['storage']['relay_prefix_root']}/{UM.ARM}/init"
    return root, f"{root}/{rec['checkpoint']['artifact_digest'][:16]}"


def put_init(rec: dict, ckpt: Path, work: Path, run_id: str) -> dict:
    from stages.teacher_parent_initialization import relay as R
    _root, prefix = prefix_of(rec)
    files = {f"init/{n}": str(Path(ckpt) / n) for n in UM.INIT_FILES}
    nbytes = sum(Path(p).stat().st_size for p in files.values())
    res = R.run_online("put", {"files": files, "prefix": prefix, "message": f"U-FL-Merge {run_id}: init",
                               "scratch": str(work)}, timeout_s=max(3600.0, nbytes / 2.6e6 * 1.25 + 600))
    want = {f"init/{n}": x for n, x in rec["checkpoint"]["files_sha256"].items()}
    if res.get("verified") is not True or res.get("files_sha256") != want:
        raise BuildError(f"the init did not verify on the relay: {str(res)[:400]}")
    return res


def relay_holds(rec: dict) -> dict | None:
    """The relay record of a BUILT init whose upload finished before an attempt was lost: every file at its registered
    prefix with the recorded content sha256 (`depth_margin_selection.inits.relay_lfs`); None otherwise."""
    from shared.deployment import MAIN_RELAY
    from stages.depth_margin_selection import inits as I
    _root, prefix = prefix_of(rec)
    want = {f"init/{n}": x for n, x in rec["checkpoint"]["files_sha256"].items()}
    got = I.relay_lfs([f"{prefix}/{k}" for k in want])
    if any(got.get(f"{prefix}/{k}") != x for k, x in want.items()):
        return None
    return {"relay": MAIN_RELAY, "prefix": prefix, "files_sha256": want,
            "bytes": {f"init/{n}": int(b) for n, b in rec["checkpoint"]["bytes"].items()}, "verified": True,
            "verify": "recovered on takeover: every file at its registered prefix carries the recorded content sha256",
            "recovered": True}


def hand_off(rec: dict, work: Path, run_id: str) -> dict:
    from stages.teacher_parent_initialization import train_driver as TD
    root, _prefix = prefix_of(rec)
    return TD.hand_off_with_retries(rec["relay"]["init"], Path(work), root, f"U-FL-Merge {run_id}: init",
                                    newest=False, d=TD.durability())


def local_matches(rec: dict, ckpt: Path) -> bool:
    return all((Path(ckpt) / n).is_file() and UM.sha256_file(Path(ckpt) / n) == x
               for n, x in rec["checkpoint"]["files_sha256"].items())


# ---- the build as a sequence of products, each taken over or made ------------------------------------------------

#: what each attempt writes about itself: never carried into a later attempt's evidence, so that a failed attempt never
#: reads as an earlier attempt's COMPLETE (`ufl_merge.build_completion` reads ``report.json``)
ATTEMPT_FILES = ("report.json", "failure.json", "restored.json", "check_only.json")


def resume_root(resume: Path) -> Path:
    """The earlier attempt's ``out``: the launcher's archive (`depth_merge.session.stage_resume`: a gzip tar rooted at
    the earlier ``store/out``), that directory, or the session directory holding it (``<scr>/store/out``)."""
    resume = Path(resume)
    if resume.is_dir() and not (resume / UM.OUT_DIR).is_dir() and (resume / "store" / "out" / UM.OUT_DIR).is_dir():
        return resume / "store" / "out"
    return resume


def manifest_problems(out: Path) -> list[str]:
    """The archive's manifest (`depth_merge.session.resume_manifest`), when it has one: this build's kind and arm, no
    plan, every file it names here and re-hashed to it (`depth_merge.train_driver.resume_manifest_problems`), an
    attempt's own files excepted. An archive without one (a directory) is checked by the identities `run` reads."""
    from stages.depth_merge import train_driver as TDR
    m = Path(out) / "resume_manifest.json"
    if not m.is_file():
        return []
    doc = json.loads(m.read_text())
    bad = []
    if doc.get("kind") not in (None, UM.BUILD_KIND):
        bad.append(f"the archive is {doc.get('kind')}'s evidence, not {UM.BUILD_KIND}'s")
    if doc.get("arm") not in (None, UM.ARM):
        bad.append(f"the archive is {doc.get('arm')}'s, not {UM.ARM}'s")
    if doc.get("plan"):
        bad.append("the archive binds a training plan; a build's binds none")
    if bad:
        return bad
    files = {k: v for k, v in (doc.get("files_sha256") or {}).items() if k not in ATTEMPT_FILES}
    missing = sorted(k for k in files if not (Path(out) / k).is_file())
    if missing:
        bad.append(f"named by the manifest, not taken over: {missing[:5]}")
    #: no plan is bound (refused above), so the plan path is never read
    return bad + TDR.resume_manifest_problems(out, UM.ARM, Path(os.devnull))


def take_over(resume: Path, out: Path) -> dict:
    """An earlier attempt's secured evidence into this attempt's ``out`` at the SAME relative paths
    (`teacher_parent_initialization.train_driver.take_over`: an archive or a directory, never over a file, never a
    live stream): ``ufl_merge/init_record.json``, ``ufl_merge/records/build.json``, ``ufl_merge/records/alignments/*``
    and ``ufl_merge/records/merge_statistics.safetensors``. The attempt's own files (`ATTEMPT_FILES`) are left behind;
    the manifest is checked (`manifest_problems`). Whether each product is reused is `run`'s, by identity: a record
    made under another identity is set aside there, a pair is reused only under the same inputs."""
    from stages.teacher_parent_initialization import train_driver as TD
    out = Path(out)
    if not Path(resume).exists():
        raise BuildError(f"--resume {resume}: no such archive or directory")

    def files() -> set[str]:
        return {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    before = files()
    got = TD.take_over(resume_root(resume), out)
    taken = sorted(files() - before)
    left = [r for r in taken if r in ATTEMPT_FILES]
    for r in left:
        (out / r).unlink()
    taken = [r for r in taken if r not in ATTEMPT_FILES]
    bad = manifest_problems(out)
    doc = {"from": str(resume), "root": got.get("from"), "taken": taken, "left_behind": left,
           "manifest": {"present": (out / "resume_manifest.json").is_file(), "problems": bad}, "utc": utc()}
    if bad:
        write_json(out / "restored.json", doc)
        raise BuildError(f"the resume archive is not this build's evidence: {bad}")
    return doc


def set_aside(p: Path, why: str) -> None:
    if Path(p).is_file():
        dest = Path(p).with_name(f"{Path(p).stem}.superseded_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json")
        os.replace(p, dest)
        write_json(dest.with_suffix(".why.json"), {"why": why, "utc": utc()})


def run(out: Path, work: Path, device: str, status: Status, run_id: str) -> dict:
    out, work = Path(out), Path(work)
    c = contract(work, device)
    ident = UM.identity(c)
    status.mark("CONTRACT_OK")
    rec = read(records(out) / "build.json") or {}
    if (rec.get("statistics") or {}).get("identity", {}).get("sha256") not in (None, ident["statistics"]):
        set_aside(records(out) / "build.json", "statistics made under another identity")
        rec = {}
    rec.update({"schema": "aadistill.stage1.depth_recurrence.ufl_merge_build/v1", "run_id": run_id,
                "contract": {k: c[k] for k in ("merge_design_sha256", "spans", "pairs", "execution", "position_policy")},
                "identity": ident})
    ip = init_path(out)
    irec = read(ip)
    if irec and (irec.get("identity") or {}).get("sha256") != ident["checkpoint"]:
        set_aside(ip, "an init built under another checkpoint identity")
        irec = None
    actions = []
    ckpt = work / "init"
    g = None
    if irec is None or irec.get("status") not in ("BUILT", "ON_RELAY", "COMPLETE") or (
            irec["status"] == "BUILT" and not local_matches(irec, ckpt) and relay_holds(irec) is None):
        have_stats = (rec.get("statistics") or {}).get("saved_utc") and restore_statistics(rec, out, work)
        g = Gpu(work, device, rec)
        status.mark("TEACHER_LOADED")
        if not have_stats:
            rec["statistics"] = statistics_step(g, rec, out, status, run_id)
            rec["statistics"]["identity"] = stamp(ident, "statistics")
            write_json(records(out) / "build.json", rec)
            actions.append("statistics: computed")
        else:
            actions.append("statistics: reused (this identity)")
        if (rec["statistics"].get("relay") or {}).get("verified") is not True:
            rec["statistics"]["relay"] = put_statistics(rec, out, work, run_id, status)
            write_json(records(out) / "build.json", rec)
        irec = weights_step(g, rec, out, work, status, ident, run_id)
        write_json(ip, irec)                                             #: the descriptor before the risky step
        write_json(records(out) / "build.json", rec)
        status.mark("INIT_BUILT")
        actions.append("weights: built from the statistics file")
    else:
        actions.append(f"weights: taken over ({irec['status']})")
    if irec["status"] == "BUILT":
        if local_matches(irec, ckpt):
            irec["relay"]["init"] = put_init(irec, ckpt, work, run_id)
        else:
            irec["relay"]["init"] = relay_holds(irec)
            if irec["relay"]["init"] is None:
                raise BuildError("a BUILT init that is neither here nor on the relay")
        irec["status"] = "ON_RELAY"
        write_json(ip, irec)
        status.mark("INIT_ON_RELAY")
    if irec["status"] == "ON_RELAY":
        h = hand_off(irec, work, run_id)
        irec["relay"]["init"]["handoff"] = h
        if h.get("verified") is True:
            irec["status"] = "COMPLETE"
            irec["completed_utc"] = utc()
        write_json(ip, irec)
        status.mark("INIT_COMPLETE" if irec["status"] == "COMPLETE" else "INIT_HANDOFF_PENDING")
    if g is not None:
        try:
            from stages.reasoning_inheritance.driver import _gpu_peak
            rec["gpu_peak"] = _gpu_peak(device)
        except Exception as exc:                                         # noqa: BLE001
            rec["gpu_peak"] = {"error": str(exc)}
        write_json(records(out) / "build.json", rec)
    bad = UM.merge_record_problems(irec)
    return {"schema": SCHEMA_REPORT, "run_id": run_id, "status": "COMPLETE" if not bad else "INCOMPLETE",
            "problems": bad, "actions": actions, "identity": {k: ident[k] for k in ("statistics", "checkpoint")},
            "init": {"status": irec["status"], "files_sha256": irec["checkpoint"]["files_sha256"],
                     "relay_prefix": (irec["relay"].get("init") or {}).get("prefix")},
            "finished_utc": utc()}


def check_only(out: Path, work: Path, device: str) -> dict:
    """$0: the contract and both identities, without the teacher (the dev box)."""
    c = contract(Path(work), device)
    ident = UM.identity(c)
    doc = {"contract": {k: c[k] for k in ("merge_design_sha256", "spans", "pairs", "execution", "position_policy")},
           "session": c["session_contract"]["session"], "method_identity": c["method_identity"],
           "identity": ident, "checked_utc": utc()}
    write_json(Path(out) / "check_only.json", doc)
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", default="check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--session-deadline-utc", default=None,
                    help="the billed window's end (recorded; the build has no step it could stop before)")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    #: the relay's put, get and verify make their temporary directories under ``--work`` (``scratch``): it exists
    #: before any step (ufl_merge_build_20261218_094817 lost its statistics' verifying download to a missing one)
    Path(a.work).mkdir(parents=True, exist_ok=True)
    if a.check_only:
        doc = check_only(out, Path(a.work), a.device)
        print(json.dumps({"statistics": doc["identity"]["statistics"], "checkpoint": doc["identity"]["checkpoint"]}))
        return 0
    status = Status(Path(a.status))
    #: this attempt's report only: nothing an earlier attempt concluded stands here (`ATTEMPT_FILES`)
    for n in ATTEMPT_FILES:
        (out / n).unlink(missing_ok=True)
    try:
        if a.resume:
            write_json(out / "restored.json", take_over(Path(a.resume), out))
            status.mark("RESUME_TAKEN_OVER")
        status.mark("DRIVER_START")
        rep = run(out, Path(a.work), a.device, status, a.run_id)
        rep["session_deadline_utc"] = a.session_deadline_utc
        write_json(out / "report.json", rep)
        status.mark("ALL_DONE" if rep["status"] == "COMPLETE" else "RUN_FAILED")
        return 0 if rep["status"] == "COMPLETE" else 1
    except Exception as exc:                                             # noqa: BLE001
        err = f"{type(exc).__name__}: {exc}"
        write_json(out / "failure.json", {"error": err, "traceback": traceback.format_exc()})
        write_json(out / "report.json", {"schema": SCHEMA_REPORT, "run_id": a.run_id, "status": "FAILED",
                                         "problems": [err], "finished_utc": utc()})
        status.mark("RUN_FAILED")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
