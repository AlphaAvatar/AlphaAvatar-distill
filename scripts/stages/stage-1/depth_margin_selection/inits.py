"""A selected initialization: built from the teacher, persisted with its descriptor first, put on the relay, handed
off, and reused on a takeover -- never rebuilt over a valid one, never handed to training before it is durable.

The record (``init_record_<arm>.json``) moves through ``BUILT`` (weights saved and hashed, descriptor written before
any upload) -> ``ON_RELAY`` (the relay put verified by a fresh download) -> ``COMPLETE`` (the handoff pointer
verified in the relay listing). A takeover (`state`) reuses whatever stage the secured record proves: a COMPLETE
record is reused as is; an ON_RELAY one retries only the handoff; a BUILT one is first looked up on the relay
(`relay_holds`: an upload that finished before the attempt was lost is recovered by its registered prefix and LFS
hashes, never sent again), then uploaded from this pod's files, and rebuilt from the teacher only when neither
exists; nothing earlier is trusted. `record_problems` is what the
training plan's derivation asks of a record (`depth_merge.plan.init_problems` for this experiment's arms).
"""
from __future__ import annotations

import json
from pathlib import Path

from stages.depth_margin_selection.common import DMSError, design, sha256_file

SCHEMA = "aadistill.stage1.depth_margin_selection.init/v1"
FILES = ("model.safetensors", "config.json")


def state_id(arm: str, kept: list[int]) -> str:
    return f"{arm}:keep={','.join(str(int(k)) for k in kept)}"


def describe(arm: str, search: dict, ckpt: Path, teacher: dict, adapter) -> dict:
    """The BUILT record of the weights at ``ckpt`` (written before any upload)."""
    from aadistill.initialization.specs.artifact import identify_checkpoint
    from transformers import AutoConfig
    spec = adapter.spec_from_config(AutoConfig.from_pretrained(str(ckpt)))
    ident = identify_checkpoint(ckpt, adapter=adapter, spec=spec, num_parameters=adapter.param_count(spec))
    files = {n: sha256_file(ckpt / n) for n in FILES}
    if len(ident.shards) != 1 or ident.shards[0].sha256 != files["model.safetensors"]:
        raise DMSError(f"{ckpt}: the init is not one model.safetensors shard")
    return {"schema": SCHEMA, "status": "BUILT", "arm": arm, "search": search,
            "root_teacher": {"root_teacher_id": teacher["root_teacher_id"],
                             "root_teacher_sha256": teacher["root_teacher_sha256"]},
            "teacher": teacher,
            "commit": {"selected_rows": [{"state_id": state_id(arm, search["kept"]),
                                          "single_shard_sha256": files["model.safetensors"]}]},
            "checkpoint": {"kept": list(search["kept"]), "files_sha256": files,
                           "bytes": {n: (ckpt / n).stat().st_size for n in FILES},
                           "artifact_digest": ident.artifact_digest, "config_sha256": ident.config_sha256,
                           "num_parameters": ident.num_parameters, "arch_signature": ident.arch_signature},
            "relay": {}, "authorizes": "nothing"}


def build(adapter, teacher_model, kept: list[int], ckpt: Path, seed: int) -> None:
    """The child holding exactly ``kept`` teacher blocks, in order, verbatim (`frozen_mapping.keep_blocks`)."""
    from aadistill.initialization.planning.frozen_mapping import keep_blocks
    ckpt.mkdir(parents=True, exist_ok=True)
    child = keep_blocks(adapter, teacher_model, kept, seed=seed)
    adapter.save(getattr(child, "model", child), str(ckpt))


def local_matches(rec: dict, ckpt: Path) -> bool:
    return all((ckpt / n).is_file() and sha256_file(ckpt / n) == x for n, x in rec["checkpoint"]["files_sha256"].items())


def prefix_of(arm: str, rec: dict) -> tuple[str, str]:
    """(the listing a takeover reads, this init's own prefix)."""
    root = f"{design()['storage']['relay_prefix_root']}/{arm}/init"
    return root, f"{root}/{rec['checkpoint']['artifact_digest'][:16]}"


def put(rec: dict, ckpt: Path, work: Path, run_id: str) -> dict:
    """The files to the relay under ``init/<file>`` (what the trainer fetches), verified by a fresh download."""
    from stages.teacher_parent_initialization import relay as R
    _root, prefix = prefix_of(rec["arm"], rec)
    files = {f"init/{n}": str(ckpt / n) for n in FILES}
    nbytes = sum(Path(p).stat().st_size for p in files.values())
    res = R.run_online("put", {"files": files, "prefix": prefix, "message": f"DMS {run_id}: {rec['arm']} init",
                               "scratch": str(work)}, timeout_s=max(3600.0, nbytes / 2.6e6 * 1.25 + 600))
    want = {f"init/{n}": x for n, x in rec["checkpoint"]["files_sha256"].items()}
    if res.get("verified") is not True or res.get("files_sha256") != want:
        raise DMSError(f"the {rec['arm']} init did not verify on the relay: {str(res)[:300]}")
    return res


def relay_holds(rec: dict, *, lister=None) -> dict | None:
    """The relay record of a BUILT init whose upload finished before the attempt was lost: every file the record
    names, at its registered prefix (`prefix_of`, from the record's own artifact digest), each with the content
    sha256 the record names -- an LFS object by its recorded hash (the weights), a small regular file by the sha256
    of its bytes (``config.json``); None when any is missing or differs. ``lister(paths) -> {path: sha256 or None}``
    reads the relay (`relay_lfs`, online, on the pod); a test passes its own."""
    _root, prefix = prefix_of(rec["arm"], rec)
    want = {f"init/{n}": x for n, x in rec["checkpoint"]["files_sha256"].items()}
    got = (lister or relay_lfs)([f"{prefix}/{k}" for k in want])
    if any(got.get(f"{prefix}/{k}") != x for k, x in want.items()):
        return None                      #: absent, or not the recorded bytes
    from shared.deployment import MAIN_RELAY
    return {"relay": MAIN_RELAY, "prefix": prefix, "files_sha256": want,
            "bytes": {f"init/{n}": int(b) for n, b in rec["checkpoint"]["bytes"].items()}, "verified": True,
            "verify": "recovered on takeover: every file at its registered prefix carries the recorded content sha256 "
                      "(LFS object hash, or the bytes of a small regular file)",
            "recovered": True}


SMALL_FILE = 16 * 2 ** 20


def content_sha256(paths: list[str], infos, download) -> dict:
    """path -> content sha256 from the relay's path infos: an LFS file's recorded sha256; a regular file no larger
    than ``SMALL_FILE`` hashed from its downloaded bytes (``download(path) -> local file``); None otherwise."""
    import hashlib
    out = {}
    for i in infos:
        lfs = getattr(i, "lfs", None)
        if lfs is not None:
            out[i.path] = lfs.sha256
        elif (getattr(i, "size", 0) or 0) <= SMALL_FILE:
            out[i.path] = hashlib.sha256(Path(download(i.path)).read_bytes()).hexdigest()
    return {p: out.get(p) for p in paths}


def relay_lfs(paths: list[str]) -> dict:
    """`content_sha256` against the relay, in a child process that may go online (the pod's driver runs with
    HF_HUB_OFFLINE=1)."""
    import os
    import subprocess
    import sys
    code = ("import json,sys,tempfile\nfrom huggingface_hub import HfApi, hf_hub_download\n"
            "from shared.deployment import MAIN_RELAY\nfrom stages.teacher_parent_initialization import relay as R\n"
            "from stages.depth_margin_selection.inits import content_sha256\n"
            "ps=json.loads(sys.argv[1]); tok=R._token(); api=HfApi(token=tok); d=tempfile.mkdtemp()\n"
            "infos=api.get_paths_info(MAIN_RELAY, ps, repo_type='model')\n"
            "print(json.dumps(content_sha256(ps, infos, lambda p: hf_hub_download(MAIN_RELAY, p, repo_type='model', "
            "token=tok, cache_dir=d))))")
    env = {**os.environ, "HF_HUB_OFFLINE": "0"}
    r = subprocess.run([sys.executable, "-c", code, json.dumps(paths)], capture_output=True, text=True, env=env,
                       timeout=900)
    if r.returncode != 0:
        raise DMSError(f"cannot read the relay: {r.stderr[-400:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def hand_off(rec: dict, work: Path, run_id: str) -> dict:
    from stages.teacher_parent_initialization import train_driver as TD
    root, _prefix = prefix_of(rec["arm"], rec)
    return TD.hand_off_with_retries(rec["relay"]["init"], Path(work), root, f"DMS {run_id}: {rec['arm']} init",
                                    newest=False, d=TD.durability())


def state(rec: dict | None, search: dict) -> str:
    """What a takeover may reuse of a secured record for ``search`` (its identity and kept blocks)."""
    if not rec or rec.get("schema") != SCHEMA:
        return "none"
    s = rec.get("search") or {}
    if s.get("identity_sha256") != search["identity_sha256"] or list(s.get("kept") or []) != list(search["kept"]):
        return "other"
    return {"COMPLETE": "complete", "ON_RELAY": "on_relay", "BUILT": "built"}.get(rec.get("status"), "none")


def record_problems(arm: str, rec: dict) -> list[str]:
    """Why ``rec`` may not be trained from (empty when it may): complete, this arm's, the design's number of kept
    teacher blocks, its weights the selected row, the design's root teacher, durable on the relay with a verified
    handoff."""
    from stages.depth_margin_selection import mix as MX
    if arm == MX.ARM:                       #: v1.1-mix's selected init (its own record: `mix.record_problems`)
        return MX.record_problems(rec)
    d = design()
    bad = []
    if rec.get("schema") != SCHEMA:
        bad.append("not a depth_margin_selection init record")
    if rec.get("status") != "COMPLETE":
        bad.append(f"the init record is {rec.get('status')!r}, not COMPLETE")
    if rec.get("arm") != arm:
        bad.append(f"the init record is {rec.get('arm')!r}'s, not {arm}'s")
    ck = rec.get("checkpoint") or {}
    kept = ck.get("kept") or []
    if len(kept) != int(d["selection"]["keep"]) or sorted(kept) != list(kept) or len(set(kept)) != len(kept):
        bad.append(f"the init keeps {kept}, not {d['selection']['keep']} increasing teacher blocks")
    if list((rec.get("search") or {}).get("kept") or []) != list(kept):
        bad.append("the checkpoint's blocks are not the search's")
    sha = (ck.get("files_sha256") or {}).get("model.safetensors")
    rows = (rec.get("commit") or {}).get("selected_rows") or []
    if not sha or not any(r.get("single_shard_sha256") == sha for r in rows):
        bad.append("the selected row is not the checkpoint")
    rt = rec.get("root_teacher") or {}
    if (rt.get("root_teacher_id"), rt.get("root_teacher_sha256")) != (d["teacher"]["root_teacher_id"],
                                                                      d["teacher"]["root_teacher_sha256"]):
        bad.append("the init names another root teacher")
    r = (rec.get("relay") or {}).get("init") or {}
    want = {f"init/{n}": x for n, x in (ck.get("files_sha256") or {}).items()}
    if r.get("verified") is not True or r.get("files_sha256") != want:
        bad.append("the init's relay copy is not verified with the recorded hashes")
    if (r.get("handoff") or {}).get("verified") is not True:
        bad.append("the init's relay handoff is not verified")
    return bad


def write(path: Path, rec: dict) -> None:
    tmp = Path(path).with_name("." + Path(path).name + ".partial")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(rec, indent=1) + "\n")
    tmp.replace(path)
