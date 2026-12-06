"""The end-residual arm's initialization: built from the teacher, persisted with its descriptor first, put on the
relay, handed off, and reused on a takeover -- never rebuilt over a valid one, never handed to training before it is
durable.

The mechanism is depth_margin_selection's (`depth_margin_selection.inits`: ``BUILT`` -> ``ON_RELAY`` -> ``COMPLETE``,
`relay_holds` recovering an upload that finished before an attempt was lost); the construction is D's
(`frozen_mapping.keep_blocks`: the kept teacher blocks verbatim, each run once; embedding, output head and final norm
as D's). Only what binds the record to THIS experiment is here: its schema, its relay prefix
(``durable/stage1_depth_end_residual_selection/<arm>/init``), its design's number of kept blocks, parameter count and
root teacher (`record_problems`, what the training plan's derivation asks).
"""
from __future__ import annotations

import json
from pathlib import Path

from stages.depth_end_residual_selection.common import ARM, DERSError, design

SCHEMA = "aadistill.stage1.depth_end_residual_selection.init/v1"
FILES = ("model.safetensors", "config.json")


def _dms():
    from stages.depth_margin_selection import inits as DI
    return DI


def describe(arm: str, search: dict, ckpt: Path, teacher: dict, adapter) -> dict:
    rec = _dms().describe(arm, search, ckpt, teacher, adapter)
    rec["schema"] = SCHEMA
    return rec


def build(adapter, teacher_model, kept, ckpt: Path, seed: int) -> None:
    _dms().build(adapter, teacher_model, kept, ckpt, seed)


def local_matches(rec: dict, ckpt: Path) -> bool:
    return _dms().local_matches(rec, ckpt)


def prefix_of(arm: str, rec: dict) -> tuple[str, str]:
    root = f"{design()['storage']['relay_prefix_root']}/{arm}/init"
    return root, f"{root}/{rec['checkpoint']['artifact_digest'][:16]}"


def put(rec: dict, ckpt: Path, work: Path, run_id: str) -> dict:
    from stages.teacher_parent_initialization import relay as R
    _root, prefix = prefix_of(rec["arm"], rec)
    files = {f"init/{n}": str(ckpt / n) for n in FILES}
    nbytes = sum(Path(p).stat().st_size for p in files.values())
    res = R.run_online("put", {"files": files, "prefix": prefix, "message": f"DERS {run_id}: {rec['arm']} init",
                               "scratch": str(work)}, timeout_s=max(3600.0, nbytes / 2.6e6 * 1.25 + 600))
    want = {f"init/{n}": x for n, x in rec["checkpoint"]["files_sha256"].items()}
    if res.get("verified") is not True or res.get("files_sha256") != want:
        raise DERSError(f"the {rec['arm']} init did not verify on the relay: {str(res)[:300]}")
    return res


def relay_holds(rec: dict, *, lister=None) -> dict | None:
    _root, prefix = prefix_of(rec["arm"], rec)
    want = {f"init/{n}": x for n, x in rec["checkpoint"]["files_sha256"].items()}
    got = (lister or _dms().relay_lfs)([f"{prefix}/{k}" for k in want])
    if any(got.get(f"{prefix}/{k}") != x for k, x in want.items()):
        return None
    from shared.deployment import MAIN_RELAY
    return {"relay": MAIN_RELAY, "prefix": prefix, "files_sha256": want,
            "bytes": {f"init/{n}": int(b) for n, b in rec["checkpoint"]["bytes"].items()}, "verified": True,
            "verify": "recovered on takeover: every file at its registered prefix carries the recorded content sha256",
            "recovered": True}


def hand_off(rec: dict, work: Path, run_id: str) -> dict:
    from stages.teacher_parent_initialization import train_driver as TD
    root, _prefix = prefix_of(rec["arm"], rec)
    return TD.hand_off_with_retries(rec["relay"]["init"], Path(work), root, f"DERS {run_id}: {rec['arm']} init",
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
    """Why ``rec`` may not be trained from (empty when it may): depth_margin_selection's rule under THIS design."""
    d = design()
    bad = []
    if rec.get("schema") != SCHEMA:
        bad.append("not a depth_end_residual_selection init record")
    if arm != ARM:
        bad.append(f"{arm!r} is not this experiment's arm ({ARM})")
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
    if int(ck.get("num_parameters") or 0) != int(d["selection"]["num_parameters"]):
        bad.append(f"the init has {ck.get('num_parameters')} parameters, not D's {d['selection']['num_parameters']}")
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
    _dms().write(path, rec)


def read(path: Path) -> dict | None:
    return json.loads(Path(path).read_text()) if Path(path).is_file() else None
