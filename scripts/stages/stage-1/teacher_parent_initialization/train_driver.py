#!/usr/bin/env python3
"""On-pod driver of A_teacher_parent's two Stage-3 units (session 2 of the round): each seed trained from A's
initialization with the A-MIX-6cat-sr recipe, then evaluated on eval-set-1 in both modes, seed 20260726 first.

    cd /workspace/aad && HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/stages/stage-1:scripts/stages/stage-0/calibration_volume \\
        /opt/train/bin/python scripts/stages/stage-1/teacher_parent_initialization/train_driver.py \\
        --authorization <a.json> --out <evidence dir> --status <file> --unit-deadline-hours <h> \\
        --vllm-python /opt/vllm/bin/python [--resume <secured evidence dir or archive>]

The units are `plan.py`'s (`logs/stages/stage-1/teacher_parent_initialization/plans/training_plan.json`): A-MIX's
configs with A's initialization. The state machine is A-MIX's (`teacher_modes.a1_units`: `state`, `train`,
`train_telemetry`, `final_model`; the launch admission `training_plan.admit` before any step; the declared
``cross_context`` attention checked on the pod's bytes and in the trainer's own log), on the container disk, with
three durability duties a network volume used to cover:

* A's initialization is fetched from its verified relay copy and re-hashed before admission;
* every save point the trainer completes (``checkpoints/latest.txt`` names it last) is copied to the relay by a
  watcher thread -- weights, trainer state (AdamW, step, consumed sequences, RNG) and resume identity -- downloaded
  again and re-hashed. The records are ``<out>/<unit>/savepoints.json``, pulled by the poll, so a replacement
  session (``--resume``) restores the latest one and the trainer resumes it (``--resume latest``): never a retrain of
  finished steps. The unit's previous save point is permanently deleted from the relay only after the new one HANDS
  OFF (`handoff`): its record is put beside its files (`relay.POINTER`) and the relay listing a replacement reads is
  confirmed to name it as the latest. A pod lost anywhere in the rotation leaves at least one listed save point, and
  `restore_savepoint` takes the latest one the relay still holds, whether or not the dev box ever saw its record;
* the final weights go to the relay (`final.json`), with the trainer's completion record, before the unit's
  evaluation starts, and hand off the same way before any save point is retired. A replacement pod restores them
  (`restore_final`) only when that completion record -- under either name the trainer writes -- is this unit's
  config finished to its last step, then runs only the evaluations without a formal report.

Evaluation is B's protocol exactly (`design.json :: evaluation`): the package built as A-MIX built it (the hybrid's
tokenizer files), then `reasoning_inheritance.driver.fluid` / `capability` with this design's protocol passed in --
the same runners and flags as `dose_driver.evaluate_all` (their defaults are the system message and check interval
written here), plus the streaming that seals each finished sample. A later attempt generates only the samples with no
sealed record. The formal report is the registered scorer's (`eval_set_scoring.report`), as A-MIX's.

Evidence (small) goes under ``--out``: ``<unit>/train/`` (the trainer's log, config, completion record and stdout
tail), ``<unit>/evaluation_<mode>/`` (sealed parts, generations, rows, formal report), ``<unit>/savepoints.json``,
``<unit>/final.json`` and ``units.json``. Weights stay under `plan.POD_ROOT` and on the relay.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1", "scripts/stages/stage-0/calibration_volume"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

DESIGN = REPO / "configs/stages/stage-1/teacher_parent_initialization/design.json"
PLAN = REPO / "logs/stages/stage-1/teacher_parent_initialization/plans/training_plan.json"
SCHEMA = "aadistill.stage1.teacher_parent_initialization.units/v1"
WATCH_EVERY_S = 60
SMALL_TRAIN_FILES = ("train_log.jsonl", "config.json", "run_completion.json")
#: How the durable copies behave when the hub is slow or a read fails. A plan's ``durability`` block replaces each
#: value (SOB1's design carries its own); these are TPI1's measured rates, its plan having none: uploads 121-161 MB/s
#: and verify downloads 2.6-386 MB/s over its 20 save points and finals (the private-repo download path fell to
#: 2.6-4.6 MB/s for about two hours on 2026-11-17/18).
DURABILITY = {"listing_attempts": 5, "listing_wait_seconds": 60, "listing_timeout_seconds": 600,
              "handoff_attempts": 4, "handoff_wait_seconds": 120,
              "upload_floor_bytes_per_second": 120e6, "download_floor_bytes_per_second": 2.6e6,
              "transfer_margin": 1.25, "closeout_reserve_seconds": 1800, "memory_probe_steps": 0}
_sleep = time.sleep                     #: the waits between retries (a test replaces it)


class DriverError(RuntimeError):
    pass


class ListingUnreadable(DriverError):
    """The relay listing a replacement attempt restores from could not be read: what it holds is UNKNOWN."""


class CheckpointIncomplete(DriverError):
    """The relay publishes a save point it does not hold whole, and no other save point restores: not "nothing to
    resume" -- the unit is never sent back to step 0 over it."""


def durability(plan: dict | None = None) -> dict:
    return {**DURABILITY, **((plan or {}).get("durability") or {})}


def transfer_seconds(nbytes: float, d: dict, *, up: bool = True, down: bool = True) -> float:
    """The longest a copy of ``nbytes`` takes at the floor rates: upload, the verifying download, or both."""
    t = (nbytes / d["upload_floor_bytes_per_second"] if up else 0.0) + \
        (nbytes / d["download_floor_bytes_per_second"] if down else 0.0)
    return t * d["transfer_margin"]


def list_records(prefix: str, d: dict | None = None) -> dict:
    """The relay's records under ``prefix`` (`relay.records`), read up to ``listing_attempts`` times; raises
    `ListingUnreadable` when no attempt reads it. An unreadable listing is never read as an empty one."""
    from stages.teacher_parent_initialization import relay as R
    d = d or DURABILITY
    errors = []
    for k in range(int(d["listing_attempts"])):
        got = R.run_online("records", {"prefix": prefix}, timeout_s=float(d["listing_timeout_seconds"]))
        if got.get("verified"):
            return {**got, "attempts": k + 1}
        errors.append(str(got.get("error"))[:200])
        if k + 1 < int(d["listing_attempts"]):
            _sleep(float(d["listing_wait_seconds"]))
    raise ListingUnreadable(f"the relay listing under {prefix} was unreadable {len(errors)} times: {errors[-1]}")


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_json(p: Path):
    return json.loads(Path(p).read_text())


def write_json(p: Path, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.partial")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    os.replace(tmp, p)


def protocol(plan: dict | None = None) -> dict:
    """The evaluation protocol in the shape `reasoning_inheritance.driver.fluid` / `capability` read: the plan's own
    (``evaluation_protocol``, already in that shape) or TPI1's design's evaluation block."""
    if plan and plan.get("evaluation_protocol"):
        return plan["evaluation_protocol"]
    ev = read_json(DESIGN)["evaluation"]
    return {"eval_set": ev["eval_set"], "decoding": ev["decoding"]["path"], "context": {"tokens": ev["context"]["tokens"]},
            "action_protocol": ev["action_protocol"], "system_message": ev["system_message"],
            "degeneration_check_every": ev["degeneration_check_every"],
            "modes": {m: {"template_kwargs": v["template_kwargs"]} for m, v in ev["modes"].items()}}


def mode_of(evaluation: dict) -> str:
    """The plan row's evaluation ('thinking' / 'non_thinking') as the design's mode key."""
    return {"thinking": "H-T", "non_thinking": "H-N"}[evaluation["mode"]]


# ---- the durable save points ------------------------------------------------------------------------------------------

def savepoint_files(ckpt: Path) -> dict[str, Path]:
    files = {f"model/{p.name}": p for p in sorted((ckpt / "model").iterdir()) if p.is_file()}
    for n in ("trainer_state.pt", "resume_identity.json"):
        if (ckpt / n).is_file():
            files[n] = ckpt / n
    return files


def _pointer_body(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k not in ("handoff", "removed", "downloaded_sha256")}


def handoff(rec: dict, scratch: Path, listing: str, message: str, *, newest: bool, d: dict | None = None) -> dict:
    """Make ``rec`` findable off the pod before anything it supersedes is deleted: ``rec`` itself is put beside its
    files as `relay.POINTER` (uploaded, downloaded again, re-hashed), then the relay listing a replacement attempt
    restores from (``listing``) is read back and must name ``rec`` with its files present -- and, for a save point
    (``newest``), as the latest one. Only a verified handoff lets the caller remove the previous record."""
    from stages.teacher_parent_initialization import relay as R
    scratch.mkdir(parents=True, exist_ok=True)
    tmp = scratch / f".pointer_{os.getpid()}_{time.time_ns()}.json"
    tmp.write_text(json.dumps(_pointer_body(rec), indent=1, sort_keys=True, default=str) + "\n")
    try:
        ptr = R.run_online("put", {"files": {R.POINTER: str(tmp)}, "prefix": rec["prefix"], "scratch": str(scratch),
                                   "message": f"{message}: its record"})
    finally:
        tmp.unlink(missing_ok=True)
    out = {"pointer": {k: ptr.get(k) for k in ("prefix", "files_sha256", "verified", "utc", "error", "refused")}}
    if not ptr.get("verified"):
        return {**out, "verified": False, "why": "the record's own copy on the relay did not verify"}
    try:
        listed = list_records(listing, d)
    except ListingUnreadable as exc:
        return {**out, "listing": listing, "verified": False, "utc": utc(), "why": f"the relay listing: {exc}"}
    present = [r["record"] for r in listed.get("records", []) if r.get("present")]
    mine = [r for r in present if r.get("prefix") == rec["prefix"] and r.get("files_sha256") == rec["files_sha256"]]
    later = [r for r in present if newest and int(r.get("step", -1)) > int(rec.get("step", -1))]
    ok = bool(mine) and not later
    return {**out, "listing": listing, "listed_present": len(present), "verified": ok, "utc": utc(),
            "why": None if ok else ("the listing does not name this record with its files" if not mine else
                                    "the listing names a later save point")}


def hand_off_with_retries(rec: dict, scratch: Path, listing: str, message: str, *, newest: bool,
                          d: dict | None = None) -> dict:
    """`handoff` until it verifies or ``handoff_attempts`` run out. Only the record's own pointer is (re)written and
    the listing read: the weights the record names were uploaded and verified once and are never sent again."""
    d = d or DURABILITY
    tries = []
    for k in range(int(d["handoff_attempts"])):
        h = handoff(rec, scratch, listing, message, newest=newest, d=d)
        tries.append({k2: h.get(k2) for k2 in ("verified", "why", "utc")})
        if h["verified"]:
            return {**h, "attempts": tries}
        if k + 1 < int(d["handoff_attempts"]):
            _sleep(float(d["handoff_wait_seconds"]))
    return {**h, "attempts": tries}


def retired(rec: dict) -> bool:
    """A record is retired only when the relay CONFIRMED its objects absent (`relay.remove`'s ``verified_absent``).
    A removal that failed or timed out (``{"verified": False, ...}``) leaves the record PENDING: still on the relay,
    still counted, retried before the next large upload. Records written before this rule carry the same field."""
    return (rec.get("removed") or {}).get("verified_absent") is True


def relay_incomplete(rec: dict) -> bool:
    """The relay was READ not to hold ``rec`` whole (`published_check`: files missing or other bytes), though the
    evidence called it verified; ``relay_incomplete`` records what was found. Such a record is never a restore point,
    never what supersedes a save point (`superseded`, `last_durable_step`) and never a final the save points are
    retired under (`final_is_published`): an earlier legal checkpoint is never removed on its historical handoff
    (review of 649a0034). It stays in the evidence, and its bytes on the relay, as they are."""
    return bool(rec.get("relay_incomplete"))


def incomplete_note(chk: dict, by: str) -> dict:
    """What `published_check` found, as a record's ``relay_incomplete``."""
    return {"utc": utc(), "by": by, **{k: chk.get(k) for k in ("state", "missing", "mismatched", "extra_paths")}}


def note_relay_incomplete(ev_unit: Path, write, why: str) -> dict | None:
    """``write()`` records ``relay_incomplete`` on an evidence record, and the session's relay ledger (if any) takes
    the files the relay does not hold out of the baseline its records gave (`shared.pod.parallel_units.RelayLedger.
    rebase`) -- both under the relay lock, so no admission ever sees one without the other."""
    from shared.pod.parallel_units import ledger_from_env, relay_lock
    with relay_lock():
        write()
        led = ledger_from_env()
        if led is None:
            return None
        me = Path(os.path.realpath(ev_unit))
        root = next((r for r in led.doc["roots"] if me.is_relative_to(Path(os.path.realpath(r)))), None)
        return None if root is None else led.rebase(root, why=why)


#: How uncertain objects, failed removals and failed final uploads are retried (maintainer review 2026-12-15, P1-1 /
#: P1-2). A plan's ``durability`` block may set any of them; `upkeep_terms` reads them. Kept apart from `DURABILITY`,
#: whose dict other records carry as it was.
UPKEEP = {"uncertain_settle_seconds": 300.0,   #: an upload that ended this recently may still have a commit landing
          "upload_retry_seconds": 120.0,       #: the same object's failed upload is tried again no sooner
          "removal_retry_seconds": 300.0,      #: a failed removal (or an uncertain object's cleanup) no sooner
          "removal_alert_after": 3,            #: failed removals of one object before RELAY_REMOVAL_STUCK
          "removal_attempts_max": 24,          #: then the pod stops trying it: the dev-box reclaim removes it
          "final_put_attempts": 3,             #: a final's upload tries in one session (each resumes the last)
          "final_put_wait_seconds": 300.0,     #: between them
          "keeper_every_seconds": 300.0,       #: the relay upkeep while a trained unit evaluates
          "verify_attempts_max": 24,           #: verifying downloads of one complete object that did not finish:
                                               #: then the pod stops trying it (still kept and counted)
          #: -- how a long copy is watched (`secure_copy`, `relay._run_watched`); basis below
          "stall_seconds": 900.0,
          "stall_poll_seconds": 15.0,
          "stall_retries": 2,
          "lease_stale_seconds": 300.0,
          "evidence_every_seconds": float(WATCH_EVERY_S)}
#: The basis of the watch terms (moi_train_20261228_193605; `relay._run_watched`):
#:
#: * ``stall_seconds`` -- a verifying download is a STALLED client when what it effectively did (bytes written under
#:   its transfer directory, allocated or not; the files it re-hashed; the hash's own progress) has not changed for
#:   this long. A healthy download is slower than the plan's floor (``download_floor_bytes_per_second``, 2.6 MB/s,
#:   TPI1's measured low) only on a host the floor-rate bound would fail anyway; at the floor, plain HTTP writes every
#:   10 MiB (huggingface_hub 1.23's ``DOWNLOAD_CHUNK_SIZE``: 4 s apart), and xet fills ranges of xorbs of at most
#:   64 MiB (hf_xet 1.5's ``MAX_XORB_BYTES``) several at a time, so its first write may come one in-flight window
#:   after its first byte. 900 s at the floor is 2.34 GB in flight before anything lands -- about 35 xorbs of the
#:   largest size, far more than one client holds open -- so a slow download that moves is never cut. The re-hash
#:   reports every 16 MiB chunk (at most once a second): the largest file of a save point (trainer_state.pt, 13.07 GB
#:   at step_001104) hashes in minutes even on a contended disk, each report seconds apart. The stall this catches read
#:   nothing from 05:38:58Z to 07:03:17Z (84 min) and was waited out to its 3.06 h bound; 900 s finds it 69 min sooner.
#:   While the child UPLOADS the clock does not run (what it sends is not observable): the upload keeps the
#:   whole-transfer bound (`transfer_seconds` + 600 s) only.
#: * ``stall_poll_seconds`` -- the watch reads the transfer directory every 15 s (60 reads per stall window); the
#:   lease's heartbeat rides on it.
#: * ``stall_retries`` -- verifying downloads restarted after a stall within one copy (a fresh client, a fresh
#:   directory, only the files not yet re-hashed), inside the copy's whole-transfer bound and the session's remaining
#:   time; each that does not finish counts toward ``verify_attempts_max`` across rounds.
#: * ``lease_stale_seconds`` -- a record in flight whose holder has not beaten for 20 polls is its holder's no more
#:   (`lease_live`; a holder whose process is gone is dead at once).
#: * ``evidence_every_seconds`` -- the small evidence's own cadence (`EvidenceSync`), the mirror's round as before.


def upkeep_terms(d: dict | None) -> dict:
    return {**UPKEEP, **{k: v for k, v in (d or {}).items() if k in UPKEEP}}


# ---- a copy in flight: its lease, and the transfer itself outside the relay lock --------------------------------------

def work_root(scratch: Path) -> Path:
    """Where a unit's watched transfers and leases live: a dedicated directory of ``scratch`` (the pod's out_dir), never
    measured as part of it and never a place the trainer writes."""
    return Path(scratch) / ".relay_work"


def lease_open(scratch: Path, attempt: str | None, what: str) -> dict:
    """A lease on a record whose copy is about to run outside the relay lock: who holds it (pid, host, attempt) and
    the heartbeat file its watch rewrites every poll (`relay._run_watched`). Recorded on the record under the lock,
    before the lock is given up."""
    import socket
    from stages.teacher_parent_initialization import relay as R
    token = f"{os.getpid()}-{threading.get_ident()}-{time.time_ns()}"
    beat = work_root(scratch) / "leases" / f"{token}.json"
    lease = {"token": token, "pid": os.getpid(), "host": socket.gethostname(), "attempt": attempt, "what": what,
             "since_utc": utc(), "since_epoch": time.time(), "beat": str(beat)}
    R._beat({"path": str(beat), "token": token})
    return lease


def lease_live(rec: dict | None, d: dict | None = None) -> bool:
    """Whether ``rec``'s copy is IN FLIGHT: its lease's heartbeat file is there, names the lease, is younger than
    ``lease_stale_seconds``, and -- on the holder's own host -- the holder's process lives. An object in flight is
    never cleaned, reconciled or sent again by anyone else (every path that deletes or settles reads this); a dead
    holder's object is settled as any uncertain one (`reconcile`). No lease, a lease written elsewhere (another pod,
    the dev box), or a closed one: not in flight."""
    import socket
    from stages.teacher_parent_initialization import relay as R
    lease = (rec or {}).get("lease")
    if not isinstance(lease, dict) or not lease.get("beat"):
        return False
    try:
        beat = json.loads(Path(lease["beat"]).read_text())
    except (OSError, ValueError):
        return False
    if beat.get("token") != lease.get("token"):
        return False
    if time.time() - float(beat.get("epoch") or 0) > float(upkeep_terms(d)["lease_stale_seconds"]):
        return False
    if lease.get("host") == socket.gethostname() and (lease.get("pid") is None or not R._alive(lease["pid"])):
        return False
    return True


def lease_close(lease: dict | None) -> None:
    if lease and lease.get("beat"):
        Path(lease["beat"]).unlink(missing_ok=True)


def copies_in_flight(roots, d: dict | None = None, *, but: Path | None = None) -> list[str]:
    """Every copy in flight (`lease_live`) among the records under ``roots`` (the ledger's: each unit's
    ``savepoints.json`` and ``final.json``), but the unit ``but``'s own (its evidence directory): ``<unit>:<tag>``.
    Read without the relay lock -- each file is written whole -- so a unit that waits for room never holds it."""
    mine = None if but is None else os.path.realpath(str(but))
    out = []
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for p in sorted([*root.rglob("savepoints.json"), *root.rglob("final.json")]):
            if mine is not None and os.path.realpath(str(p.parent)) == mine:
                continue
            try:
                doc = read_json(p)
            except (OSError, ValueError):
                continue
            for r in (doc if isinstance(doc, list) else [doc]):
                if isinstance(r, dict) and lease_live(r, d):
                    out.append(f"{p.parent.name}:{r.get('tag') or 'final'}")
    return out


def _find_leased(recs: list[dict], lease: dict) -> int | None:
    return next((i for i, r in enumerate(recs) if (r.get("lease") or {}).get("token") == lease["token"]), None)


def _try_note(by: str, v: dict, files) -> dict:
    """One verifying download of a copy, as its record keeps it (`verify_failures` counts the ``error`` ones)."""
    w = v.get("watch") or {}
    outcome = v.get("outcome") or ("match" if v.get("verified") else
                                   "mismatch" if v.get("downloaded_sha256") else "error")
    return {"utc": utc(), "by": by, "outcome": outcome, "verified": bool(v.get("verified")),
            "error": str(v.get("error"))[:300] if v.get("error") else None, "stalled": bool(w.get("stalled")),
            "timed_out": bool(w.get("timed_out")), "seconds": w.get("seconds") or v.get("verify_seconds"),
            "files": sorted(files)}


def _call(fn) -> dict:
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 -- a copy that raised is a copy that did not verify (never a verdict)
        return {"verified": False, "error": f"{type(exc).__name__}: {str(exc)[:800]}"}


def secure_copy(files: dict[str, Path] | None, prefix: str, want: dict[str, str], *, nbytes: int, d: dict,
                scratch: Path, message: str, relay: str | None = None, lease: dict | None = None,
                end_by: float | None = None, prior_failures: int = 0) -> dict:
    """The long part of a durable copy -- meant to run OUTSIDE the relay lock, once its reservation, identity and
    lease are recorded under it: ``files`` sent to ``prefix`` (`relay.put`, ``no_overwrite``, the identity ``want``)
    and downloaded again and re-hashed, in a watched child (`relay._run_watched`); ``files`` None -- an object every
    byte of which is already on the relay -- verified only (`relay.verify`).

    A verifying download whose client STALLED after every upload had finished is run again (`relay.verify`, a fresh
    client in a fresh directory, only the files no try of THIS copy has downloaded and re-hashed with the recorded
    sha256): never an upload, never a question to the ledger. At most ``stall_retries`` times, only while the copy's
    own bound holds -- its floor-rate time + 600 s from now, the same bound as before (`transfer_seconds`), and
    ``end_by`` (the session's: no copy runs past it) -- and while the object's verifying downloads that did not
    finish (``prior_failures`` + this copy's) are under ``verify_attempts_max``. A hash of other bytes is a definite
    mismatch and is never tried again. Integrity is the put's: every file downloaded and re-hashed against ``want``.

    Returns the put's answer (or, verify-only, the verification's) with ``verified`` and ``downloaded_sha256`` over
    every file, ``upload_complete`` when every upload had finished, and ``verify_tries``: each verifying download that
    did not end in a verdict of its own child, then each retry."""
    from stages.teacher_parent_initialization import relay as R
    t = upkeep_terms(d)
    end = time.time() + transfer_seconds(nbytes, d, up=files is not None) + 600
    if end_by is not None:
        end = min(end, float(end_by))
    watch = {"root": str(work_root(scratch)), "stall_seconds": float(t["stall_seconds"]),
             "poll_seconds": float(t["stall_poll_seconds"]),
             **({"heartbeat": {"path": lease["beat"], "token": lease["token"]}} if lease else {})}
    tries: list[dict] = []
    if files is not None:
        res = _call(lambda: R.run_online("put", {"files": {k: str(v) for k, v in files.items()}, "prefix": prefix,
                                                 "scratch": str(scratch), "message": message, "expected": want,
                                                 "no_overwrite": True, "watch": watch},
                                         timeout_s=max(1.0, end - time.time())))
        if res.get("verified"):
            return res
        w = res.get("watch") or {}
        seen = {**(w.get("hashed") or {}), **(res.get("downloaded_sha256") or {})}
        if res.get("upload_complete") and not res.get("downloaded_sha256"):
            tries.append(_try_note("put", res, want))       #: the put's own verifying download did not finish
        again = bool(w.get("stalled")) and bool(res.get("upload_complete"))
    else:
        res = {"relay": relay, "prefix": prefix, "files_sha256": dict(want), "upload_complete": True, "uploaded": []}
        seen, again = {}, True
    hashed = {k: v for k, v in seen.items() if want.get(k) == v}
    mismatched = sorted(k for k, v in seen.items() if want.get(k) != v)
    retries = 0
    while again and not mismatched:
        first = files is None and not tries
        if not first:
            if retries >= int(t["stall_retries"]):
                break
            retries += 1
        failed = int(prior_failures) + sum(1 for x in tries if x["outcome"] == "error")
        if failed >= int(t["verify_attempts_max"]):
            res["verify_bound"] = f"{failed} verifying downloads of this object did not finish: no more tries here"
            break
        left = end - time.time()
        if left <= float(t["stall_poll_seconds"]):
            res["no_time_left"] = {"utc": utc(), "seconds_left": round(left, 1)}
            break
        need = sorted(k for k in want if k not in hashed)
        v = _call(lambda: R.run_online("verify", {"record": {"relay": relay or res.get("relay"), "prefix": prefix,
                                                             "files_sha256": dict(want)},
                                                  "only": need, "scratch": str(scratch), "watch": watch},
                                       timeout_s=left))
        tries.append(_try_note("put retry" if files is not None else "verify", v, need))
        got = {**((v.get("watch") or {}).get("hashed") or {}), **(v.get("downloaded_sha256") or {})}
        hashed.update({k: x for k, x in got.items() if want.get(k) == x})
        if v.get("verified"):
            #: the child compared what it downloaded with the recorded sha256 itself (`relay.verify`)
            hashed.update({k: want[k] for k in need})
        mismatched = sorted(k for k, x in got.items() if want.get(k) != x)
        if mismatched or v.get("outcome") == "mismatch" or set(hashed) == set(want):
            break
        again = bool((v.get("watch") or {}).get("stalled"))
    out = {**res, "verify_tries": tries}
    if tries or files is None:
        ok = not mismatched and set(hashed) == set(want)
        out.update(verified=ok, downloaded_sha256={**hashed, **{k: seen.get(k) for k in mismatched if k in seen}},
                   outcome="match" if ok else "mismatch" if mismatched else "error", utc=utc())
        if ok:
            out.pop("error", None)
    return out


def can_verify_again(rec: dict | None) -> bool:
    """Whether an uncertain record's object is ON the relay with only its verifying download unfinished: every upload
    of it finished (``upload_complete``, from its watched child) and no download of it hashed to other bytes. Such an
    object is verified again (`secure_copy` without files): nothing sent again, nothing asked of the ledger, which has
    counted it under its key at its planned bytes since its intent."""
    if not rec or not uncertain(rec) or not rec.get("upload_complete") or not rec.get("files_sha256"):
        return False
    want = {k: v for k, v in rec["files_sha256"].items() if k != "record.json"}
    if any(want.get(k) != v for k, v in (rec.get("downloaded_sha256") or {}).items()):
        return False
    return not any(x.get("outcome") == "mismatch" for x in rec.get("verify_tries") or [])


def verify_object(rec: dict, relay: str | None, nbytes: int, *, d: dict, scratch: Path,
                  lease: dict | None = None) -> dict:
    """``rec``'s object downloaded again and re-hashed (`secure_copy` verify-only), as `reconcile` verifies one."""
    want = {k: v for k, v in (rec.get("files_sha256") or {}).items() if k != "record.json"}
    return secure_copy(None, rec["prefix"], want, nbytes=nbytes, d=d, scratch=scratch, message="", relay=relay,
                       lease=lease, prior_failures=verify_failures(rec))


def released_verifier(unlocked, path: Path, recs: list[dict] | None, *, d: dict, scratch: Path,
                      attempt: str | None):
    """A `reconcile` ``verify`` that gives the relay lock up for the download: the record is leased and written under
    the lock, the verification runs with the lock released (``unlocked``: `parallel_units.LockHold.released`), and
    once the lock is taken back the evidence is read again -- ``recs`` (a ``savepoints.json`` list, refreshed in place)
    keeps every other record as its writers left it, the leased one is the caller's -- before the caller records the
    outcome. ``recs`` None: ``path`` holds the one record (a ``final.json``)."""
    def verify(rec: dict, relay: str | None, nbytes: int) -> dict:
        lease = lease_open(scratch, attempt, f"verify {rec.get('tag') or rec.get('prefix')}")
        rec["lease"] = lease
        write_json(path, recs if recs is not None else rec)
        try:
            with unlocked():
                v = verify_object(rec, relay, nbytes, d=d, scratch=scratch, lease=lease)
            if recs is not None:
                fresh = read_json(path) if Path(path).is_file() else []
                i = _find_leased(fresh, lease)
                if i is None:
                    fresh.append(rec)        #: never lost: kept and counted (a record is never rewritten while leased)
                else:
                    fresh[i] = rec
                recs[:] = fresh
            rec.pop("lease", None)
            return v
        finally:
            lease_close(lease)
    return verify


def _epoch(t) -> float | None:
    import calendar
    try:
        return float(calendar.timegm(time.strptime(str(t), "%Y-%m-%dT%H:%M:%SZ"))) if t else None
    except ValueError:
        return None


def uncertain(rec: dict) -> bool:
    """The OBJECT ``rec`` names may hold bytes on the relay and is neither verified nor confirmed absent, over every
    try of it (`shared.pod.parallel_units.merged_state`): a later try that was refused moved nothing and settles
    nothing (review of 08e8f625, P1-B)."""
    from shared.pod.parallel_units import merged_state
    return merged_state(rec) == "uncertain"


def due(rec: dict, field: str, every_s: float, now: float | None = None) -> bool:
    """Whether ``rec``'s last entry in ``field`` (a list of ``{"utc": ...}``) is at least ``every_s`` old (or none)."""
    tries = rec.get(field) or []
    last = _epoch(tries[-1].get("utc")) if tries and isinstance(tries[-1], dict) else None
    return last is None or (time.time() if now is None else now) - last >= float(every_s)


def flat_tries(prior: list[dict]) -> list[dict]:
    """Earlier records of one object, flat (each without its own ``earlier_tries``), oldest first."""
    out = []
    for r in prior:
        out += list(r.get("earlier_tries") or [])
        out.append({k: v for k, v in r.items() if k != "earlier_tries"})
    return out


def local_identity(files: dict[str, Path], rec: dict | None = None, known: dict | None = None) -> tuple[dict, dict]:
    """(rel -> sha256, rel -> [size, mtime_ns]) of the files an upload is about to send: the identity its record
    carries from before any byte moves. A retry of the same files reuses ``rec``'s hashes -- or ``known``'s (the same
    shape: ``local_stat``, ``files_sha256``; hashed outside the relay lock, `SavepointMirror.identity_outside_lock`)
    -- when every file's size and modification time are unchanged."""
    from stages.teacher_parent_initialization import relay as R
    stat = {k: [Path(p).stat().st_size, Path(p).stat().st_mtime_ns] for k, p in files.items()}
    for r in (rec, known):
        if r and r.get("local_stat") == stat and set(r.get("files_sha256") or {}) == set(files):
            return dict(r["files_sha256"]), stat
    return {k: R.sha256_file(Path(p)) for k, p in files.items()}, stat


def adopt(rec: dict, pub: dict, *, why: str) -> None:
    """``rec`` becomes the durable record the relay PUBLISHES for its bytes (``pub``: the record its pointer holds, the
    same files): verified, handed off -- an earlier attempt uploaded it, re-hashed it and published it -- with nothing
    sent again and nothing deleted. Its own fields (its tries, its reconciliation history) stay."""
    keep = {k: rec[k] for k in ("reconciled", "earlier_tries", "upload_tries", "remove_attempts", "attempt",
                                "planned_bytes", "local_stat") if k in rec}
    rec.update({k: v for k, v in pub.items() if v is not None and k in ("relay", "prefix", "tag", "step",
                                                                         "files_sha256", "bytes")})
    rec.update(keep, verified=True, state="verified", published_by=pub.get("attempt"),
               recovered={"utc": utc(), "rule": why},
               handoff={"verified": True, "why": None, "utc": utc(), "found": "its record published at its prefix"})
    rec.pop("refused", None)
    rec.pop("error", None)


def verify_failures(rec: dict) -> int:
    """Verifying downloads of ``rec``'s object that did not finish (``outcome`` ``error``): never a verdict. Counted
    over the reconciliations that recorded one (those before ``verify_tries`` existed) and over ``verify_tries`` of
    every try of the same bytes (`secure_copy`: a stalled put's own download, its retries, a verification again)."""
    from shared.pod.parallel_units import identity
    legacy = sum(1 for x in rec.get("reconciled") or [] if not (x.get("verify") or {}).get("tries_recorded") and (
        (x.get("verify") or {}).get("outcome") == "error"
        or ((x.get("verify") or {}).get("verified") is False and not (x.get("verify") or {}).get("outcome"))))
    me = identity(rec)
    tries = [r for r in flat_tries(rec.get("earlier_tries") or []) if identity(r) == me] + [rec]
    return legacy + sum(1 for r in tries for x in r.get("verify_tries") or [] if x.get("outcome") == "error")


def reconcile(rec: dict, *, d: dict, scratch: Path, message: str, recover: bool, now: float | None = None,
              verify=None) -> dict:
    """One UNCERTAIN object (`uncertain`): what the relay holds at its prefix (`relay.probe`, against the bytes its
    record says it meant to write), then (review of 08e8f625, P1-A):

    * unreadable -- nothing changes: the object stays counted at its planned bytes and nothing is deleted;
    * PUBLISHED (a pointer at its prefix) -- never deleted here, whatever this evidence says: the relay's own record is
      a newer durable fact than an evidence copy pulled before it was written. When the pointer names exactly these
      bytes, a verified record, and every file is there, ``rec`` becomes that record (`adopt`: ``adopted``, verified
      and handed off). A pointer of other bytes, or of these with files missing, is ``kept`` (``protected``): a
      conflict a person decides, the object still counted;
    * ``complete`` and ``recover`` -- downloaded again and re-hashed (`relay.verify`): ``verified`` (``recovered``),
      never uploaded twice. A download that did not finish (``outcome`` ``error``: a timeout, the network, a
      permission, the service, the scratch disk) decides NOTHING: ``kept``, counted, tried again on the caller's
      cadence (``verify_attempts_max``). Only a definite mismatch (every file downloaded, a hash differs) lets the
      cleanup below go on;
    * otherwise (``absent``, ``partial``, ``foreign`` without a pointer, a definite mismatch, or ``recover`` False and
      nothing published) -- cleaned: everything under its own prefix and every LFS object of its intended bytes removed
      (`relay.remove`, ``whole_prefix``, which itself refuses a prefix publishing other files) and confirmed absent;
      only then ``removed`` and no longer counted. A cleanup waits until the upload ended ``uncertain_settle_seconds``
      ago (a commit the relay was still processing has landed by then).

    ``rec`` is updated in place (its ``reconciled`` history); returns this step (``state``, ``outcome``: verified |
    adopted | removed | kept).

    An object IN FLIGHT (`lease_live`: its holder is copying or verifying it outside the relay lock) is not touched at
    all -- not probed, not verified, not deleted, its record not written: ``kept``, ``in_flight``. The verifying
    download is the watched one (`verify_object`); ``verify(rec, relay, nbytes)`` replaces it -- the mirror's and the
    coordinator's give the relay lock up for it (`released_verifier`)."""
    from stages.teacher_parent_initialization import relay as R
    if lease_live(rec, d):
        return {"utc": utc(), "recover": bool(recover), "state": None, "outcome": "kept", "in_flight": True,
                "lease": {k: (rec.get("lease") or {}).get(k) for k in ("attempt", "pid", "what", "since_utc")},
                "why": "its copy is in flight (a live lease): never probed, verified or deleted by anyone else"}
    now = time.time() if now is None else now
    t = upkeep_terms(d)
    step = {"utc": utc(), "recover": bool(recover)}
    nbytes = int(rec.get("planned_bytes") or sum((rec.get("bytes") or {}).values()) or 0)
    got = R.run_online("probe", {"prefix": rec["prefix"], "expected": rec.get("files_sha256") or {},
                                 "sizes": rec.get("bytes"), "relay": rec.get("relay")},
                       timeout_s=float(d.get("listing_timeout_seconds", 600)))
    if not got.get("readable"):
        step.update(state="unreadable", outcome="kept", error=str(got.get("error"))[:300],
                    why="what the relay holds is unknown: the object stays counted and nothing is deleted")
        rec.setdefault("reconciled", []).append(step)
        return step
    step.update(state=got["state"], held_bytes=got.get("held_bytes"))
    relay = rec.get("relay") or got.get("relay")
    pub = got.get("pointer_record")
    if pub is not None or got.get("pointer"):
        step["published"] = {k: (pub or {}).get(k) for k in ("attempt", "tag", "step", "verified")}
        if got.get("pointer_names_these_bytes") and got["state"] == "complete" and (pub or {}).get("verified"):
            adopt(rec, {**pub, "relay": relay}, why="published at its prefix by an earlier attempt (its pointer names "
                                                    "these bytes, every file is there): adopted, nothing sent again, "
                                                    "nothing deleted")
            step["outcome"] = "adopted"
        else:
            step.update(outcome="kept", protected=True,
                        why="the prefix publishes a record of " + ("these bytes with files missing" if
                                                                     got.get("pointer_names_these_bytes") else
                                                                     "other bytes") +
                            ": a published object is never deleted on a reconciliation; kept and counted")
        rec.setdefault("reconciled", []).append(step)
        return step
    if got["state"] == "complete" and recover and rec.get("files_sha256"):
        v = (verify or (lambda r, rl, n: verify_object(r, rl, n, d=d, scratch=scratch)))(rec, relay, nbytes)
        outcome = v.get("outcome") or ("match" if v.get("verified") else "error")
        rec.setdefault("verify_tries", []).extend(v.get("verify_tries") or [])
        step["verify"] = {**{k: v.get(k) for k in ("verified", "verify_seconds", "error", "utc", "mismatched")},
                          "outcome": outcome, "tries_recorded": True,
                          "tries": len(v.get("verify_tries") or [])}
        if v.get("verified"):
            rec.update(relay=relay, verified=True, downloaded_sha256=v.get("downloaded_sha256"), state="verified",
                       recovered={"utc": utc(), "rule": "complete on the relay with the intended bytes; downloaded "
                                                         "again and re-hashed (no byte sent again)"})
            step["outcome"] = "verified"
            rec.setdefault("reconciled", []).append(step)
            return step
        if outcome != "mismatch":
            step.update(outcome="kept", verify_failures=verify_failures(rec),
                        why=f"complete on the relay; its verifying download did not finish ({str(v.get('error'))[:160]})"
                            ": nothing is known about the bytes, so nothing is deleted -- kept, counted, verified "
                            "again later")
            rec.setdefault("reconciled", []).append(step)
            return step
    ended = (rec.get("ended_epoch") or rec.get("intent_epoch") or _epoch(rec.get("ended_utc")) or _epoch(rec.get("utc"))
             or _epoch(rec.get("intent_utc")))
    if ended is not None and now - ended < float(t["uncertain_settle_seconds"]):
        step.update(outcome="kept", settle_left_s=round(float(t["uncertain_settle_seconds"]) - (now - ended), 1),
                    why=f"its upload ended {now - ended:.0f} s ago, under the {t['uncertain_settle_seconds']:.0f} s a "
                        "landing commit may take")
        rec.setdefault("reconciled", []).append(step)
        return step
    rm = R.run_online("remove", {"record": {**rec, "relay": relay, "files_sha256": rec.get("files_sha256") or {}},
                                 "message": message, "whole_prefix": True}, timeout_s=3600)
    rec.setdefault("remove_attempts", []).append({k: rm.get(k) for k in ("verified_absent", "error", "utc", "refused")}
                                                 | {"utc": rm.get("utc") or utc()})
    step["remove"] = {k: rm.get(k) for k in ("verified_absent", "removed_paths", "lfs_objects_deleted",
                                             "freed_bytes", "error", "refused")}
    if rm.get("verified_absent") is True:
        rec["removed"] = rm
        rec["state"] = "removed"
        step["outcome"] = "removed"
    else:
        step["outcome"] = "kept"
        if rm.get("refused"):
            step["protected"] = True
    rec.setdefault("reconciled", []).append(step)
    return step


def remove_now(rec: dict, message: str) -> bool:
    """One removal attempt of ``rec`` (`relay.remove`, permanent): its answer is kept as ``removed`` and appended to
    ``remove_attempts``; True only when the relay confirms the objects absent."""
    from stages.teacher_parent_initialization import relay as R
    got = R.run_online("remove", {"record": with_pointer(rec), "message": message})
    rec.setdefault("remove_attempts", []).append({k: got.get(k) for k in ("verified_absent", "error", "utc")}
                                                 | {"utc": got.get("utc") or utc()})
    rec["removed"] = got
    return retired(rec)


def superseded(rec: dict, recs: list[dict], *, final_handed_off: bool = False) -> bool:
    """Whether ``rec`` may be removed: a LATER save point of the unit has handed off, or the unit's final has. The
    latest resumable checkpoint is never superseded by anything that is not itself published."""
    return final_handed_off or any(o is not rec and int(o.get("step", -1)) > int(rec.get("step", -1))
                                   and o.get("verified") and not retired(o) and not relay_incomplete(o)
                                   and (o.get("handoff") or {}).get("verified") for o in recs)


def final_is_published(ev_unit: Path) -> bool:
    """The unit's final is verified and its record published (`publish`): it supersedes every save point."""
    p = Path(ev_unit) / "final.json"
    f = read_json(p) if p.is_file() else {}
    return bool(f.get("verified")) and bool((f.get("handoff") or {}).get("verified")) and not retired(f) \
        and not relay_incomplete(f)


def retry_pending_removals(ev_unit: Path, name: str, *, final_handed_off: bool | None = None, d: dict | None = None,
                           alert=None, now: float | None = None, force: bool = False) -> dict:
    """Every PENDING removal of the unit (verified, not confirmed absent, superseded by a later handed-off save point
    or by the handed-off final): tried again -- before the next large upload, at a takeover, and on the upkeep's
    cadence while the unit evaluates. With ``d`` the retries are BOUNDED and TRACKED: one object is tried again no
    sooner than ``removal_retry_seconds`` after its last attempt, ``RELAY_REMOVAL_STUCK`` is reported (``alert``) once
    it failed ``removal_alert_after`` times, and after ``removal_attempts_max`` the pod stops trying it (it stays
    counted; the dev-box reclaim before the next launch removes it, `single_operator_budget.launch.
    reclaim_superseded`). ``force`` (a new upload is about to ask for room): the cadence is not waited for, the
    attempts are still counted. Returns what was freed (only confirmed removals count) and what is still pending."""
    p = Path(ev_unit) / "savepoints.json"
    recs = read_json(p) if p.is_file() else []
    fho = final_is_published(ev_unit) if final_handed_off is None else final_handed_off
    t = upkeep_terms(d) if d is not None else None
    freed, pending, waiting, given_up = [], [], [], []
    for r in recs:
        if not r.get("verified") or retired(r) or "removed" not in r:
            continue                         #: never attempted: the rotation removes it when its time comes
        if not superseded(r, recs, final_handed_off=fho):
            continue
        n = len(r.get("remove_attempts") or [])
        if t is not None and n >= int(t["removal_attempts_max"]):
            given_up.append(r["tag"])
            continue
        if t is not None and not force and not due(r, "remove_attempts", t["removal_retry_seconds"], now):
            waiting.append(r["tag"])
            continue
        ok = remove_now(r, f"{name}: {r['tag']} superseded (retry of a pending removal)")
        write_json(p, recs)
        (freed if ok else pending).append(r["tag"])
        n = len(r.get("remove_attempts") or [])
        if not ok and t is not None and alert is not None and n == int(t["removal_alert_after"]):
            alert(f"RELAY_REMOVAL_STUCK:{name}:{r['tag']}", {"attempts": n, "last": r["remove_attempts"][-1]})
    return {"freed": freed, "freed_bytes": sum(sum((r.get("bytes") or {}).values()) for r in recs if r["tag"] in freed),
            "pending": pending, "waiting": waiting, "given_up": given_up, "utc": utc()}


def with_pointer(rec: dict) -> dict:
    """The record whose removal also deletes its pointer (a record written before pointers existed has none)."""
    from stages.teacher_parent_initialization import relay as R
    ptr = ((rec.get("handoff") or {}).get("pointer") or {}).get("files_sha256") or {}
    return {**rec, "files_sha256": {**rec["files_sha256"], **({R.POINTER: ptr[R.POINTER]} if R.POINTER in ptr else {})}}


def last_durable_step(recs: list[dict]) -> int:
    """The step of the unit's latest save point that is verified, handed off and not removed (0: none)."""
    return max((int(r.get("step", 0)) for r in recs if r.get("verified") and not retired(r)
                and not relay_incomplete(r) and (r.get("handoff") or {}).get("verified")), default=0)


def reconcile_save_points(ev_unit: Path, name: str, scratch: Path, d: dict, *, keep_tag: str | None = None,
                          recover: bool = True, alert=None, now: float | None = None, force: bool = False,
                          unlocked=None, attempt: str | None = None) -> list[dict]:
    """Every uncertain save point of the unit but ``keep_tag`` (the one whose local files the mirror is about to send
    again): `reconcile`d on the upkeep's cadence (``removal_retry_seconds`` between tries of one object; ``force``: a
    new upload is about to ask for room). An object newer than the last durable save point is recovered when it is
    complete (it advances what a takeover restores) and ``recover``; any other is cleaned -- unless the relay PUBLISHES
    it, which `reconcile` adopts (these bytes) or protects (other bytes). A complete object whose verifying downloads
    keep failing is tried at most ``verify_attempts_max`` times, then left kept and counted. An object in flight
    (`lease_live`) is left alone. ``unlocked`` (the caller's `parallel_units.LockHold.released`): a recovery's
    verifying download runs with the relay lock given up (`released_verifier`, ``attempt`` names its lease). Returns
    the steps taken."""
    p = Path(ev_unit) / "savepoints.json"
    recs = read_json(p) if p.is_file() else []
    t = upkeep_terms(d)
    done = []
    tags = [r["tag"] for r in sorted((r for r in recs if uncertain(r) and r.get("tag") != keep_tag and r.get("prefix")),
                                     key=lambda r: int(r.get("step", -1)))]
    for tag in tags:
        #: found again each time: a verification with the lock given up reads the evidence again (`released_verifier`)
        r = next((x for x in recs if x.get("tag") == tag and uncertain(x) and x.get("prefix")), None)
        if r is None:
            continue
        if lease_live(r, d):
            done.append({"tag": tag, "state": None, "outcome": "kept", "in_flight": True,
                         "why": "its copy is in flight (a live lease): left alone"})
            continue
        if not force and not due(r, "reconciled", t["removal_retry_seconds"], now):
            continue
        before = verify_failures(r)
        if before >= int(t["verify_attempts_max"]):
            done.append({"tag": r["tag"], "state": None, "outcome": "kept",
                         "why": f"{before} verifying downloads did not finish: no more tries on this pod"})
            continue
        newer = int(r.get("step", -1)) > last_durable_step(recs)
        st = reconcile(r, d=d, scratch=scratch, recover=recover and newer, now=now,
                       message=f"{name}: {r['tag']} an uncertain upload "
                               f"{'cleaned' if not (recover and newer) else 'not complete: cleaned'}",
                       verify=None if unlocked is None else released_verifier(unlocked, p, recs, d=d, scratch=scratch,
                                                                              attempt=attempt))
        write_json(p, recs)
        done.append({"tag": r["tag"], **{k: st.get(k) for k in ("state", "outcome", "why", "protected")}})
        if alert is not None:
            if st["state"] == "unreadable":
                alert(f"RELAY_STATE_UNKNOWN:{name}:{r['tag']}", st)
            elif st["outcome"] in ("verified", "adopted"):
                alert(f"RELAY_UPLOAD_RECOVERED:{name}:{r['tag']}", st)
            elif st.get("protected"):
                alert(f"RELAY_IDENTITY_CONFLICT:{name}:{r['tag']}", st)
            elif (st.get("verify") or {}).get("outcome") == "error" and \
                    before < int(t["removal_alert_after"]) <= verify_failures(r):
                alert(f"RELAY_VERIFY_DEFERRED:{name}:{r['tag']}", st)
    return done


def adoptable(pub: dict | None, *, prefix: str, tag: str, step: int, local_files: dict[str, Path] | None,
              shown: dict) -> str | None:
    """Why the record a prefix PUBLISHES (``pub``) is NOT this unit's save point ``tag`` (None: it is): verified, at
    this prefix, this tag and step, every file it names there with its bytes (``shown``: `relay.probe` against its own
    files), and the same resume identity (``resume_identity.json``'s sha256: the same config, data and initialization)
    as the save point this pod holds for the tag."""
    from stages.teacher_parent_initialization import relay as R
    if not pub or not pub.get("verified"):
        return "the published record is not a verified one"
    if (pub.get("prefix"), pub.get("tag"), int(pub.get("step", -1))) != (prefix, tag, int(step)):
        return f"it is {pub.get('prefix')} / {pub.get('tag')} / step {pub.get('step')}, not {prefix} / {tag} / {step}"
    if shown.get("state") != "complete":
        return f"its own files are {shown.get('state')} on the relay"
    mine = (local_files or {}).get("resume_identity.json")
    theirs = (pub.get("files_sha256") or {}).get("resume_identity.json")
    if mine is None or theirs is None:
        return "no resume identity to compare"
    if R.sha256_file(Path(mine)) != theirs:
        return "its resume identity is not this unit's"
    return None


class SavepointMirror(threading.Thread):
    """Copies each save point the trainer completes to the relay, then removes the unit's previous one there; on every
    round, the trainer's small files into the unit's evidence (`copy_small`). ``attempt`` (the session's run id) names
    the directory this attempt's refusal evidence lands in, so no attempt's evidence overwrites another's; the mirror's
    start time (UTC) when not given.

    Every round first does the unit's relay UPKEEP (`upkeep`): uncertain uploads of earlier save points recovered or
    cleaned (`reconcile_save_points`), unfinished handoffs finished (`finish_rotation`), pending removals retried
    (`retry_pending_removals`, bounded). The latest save point's own failed upload is sent again to the SAME prefix
    with the SAME bytes: the ledger credits what that object already holds (`parallel_units.RelayLedger.admit`'s
    ``key``), files already on the relay are not sent again, and the upload verifies as usual. One whose every byte
    was uploaded and whose verifying download did not finish is only verified again (`verify_again`).

    The relay lock is held for what must be atomic -- the upkeep's decisions and removals, the ledger's admission
    and the intent (planned bytes, identity, a LEASE on the record), the record's state change, the handoff, the
    previous save point's removal -- and given up for the upload and its verifying download (`secure_copy`) and for
    a recovery's verifying download (`released_verifier`): another unit's rotation never waits for this one's
    transfer, and nobody cleans or sends an object whose lease is live (`lease_live`). The small evidence
    (`copy_small`) has a thread of its own (`EvidenceSync`, started with the mirror): it never waits for the lock or
    a transfer."""

    def __init__(self, unit: str, out_dir: Path, ev_unit: Path, total_steps: int, prefix: str, every: float = WATCH_EVERY_S,
                 d: dict | None = None, attempt: str | None = None, formula_bytes: int | None = None, alert=None,
                 stall_after: int = 2, lock_poll_s: float = 1.0):
        """``formula_bytes`` (a save point's formula size), ``alert(marker)`` and ``stall_after``: with a relay ledger,
        a save point larger than the ledger's bound for it (formula + the per-object allowance) is reported, and so is
        a rotation in which ``stall_after`` save points in a row have not become durable -- whatever the cause:
        deferred for room, an upload that failed or is uncertain, a handoff that failed, a relay that cannot be read
        (``RELAY_ROTATION_STALLED``). Each report goes to the driver's marker (`alert`) and ``relay_alerts.jsonl``, so
        a session never trains for hours with no new durable save point unseen."""
        super().__init__(daemon=True)
        self.formula_bytes, self.alert_fn, self.stall_after = formula_bytes, alert, int(stall_after)
        self.deferred_since_durable: list[str] = []
        self.not_durable: list[str] = []
        self.unit, self.out_dir, self.ev_unit, self.total = unit, Path(out_dir), Path(ev_unit), int(total_steps)
        self.prefix, self.every, self.d = prefix, every, d or DURABILITY
        self.lock_poll_s = float(lock_poll_s)
        self.attempt = attempt or time.strftime("mirror_%Y%m%dT%H%M%SZ", time.gmtime())
        if not self.attempt or "/" in self.attempt or self.attempt.startswith("."):
            raise ValueError(f"attempt {self.attempt!r} is not a directory name")
        self.stop = threading.Event()
        self.path = self.ev_unit / "savepoints.json"
        self.evidence = None                    #: the small evidence's own thread (`start`)
        self._known: dict[str, dict] = {}       #: tag -> the identity of its local files, hashed outside the lock

    def start(self) -> None:
        """The rotation's thread, and beside it the small evidence's own (`EvidenceSync`)."""
        self.evidence = EvidenceSync(self.copy_small, float(upkeep_terms(self.d)["evidence_every_seconds"]),
                                     self.ev_unit)
        super().start()
        self.evidence.start()

    def records(self) -> list[dict]:
        return read_json(self.path) if self.path.is_file() else []

    def identity_outside_lock(self) -> None:
        """The trainer's latest save point's identity (every file's sha256), hashed BEFORE the relay lock is taken and
        kept for its tag (``local_stat``: re-hashed only when a file changes), so admitting it under the lock costs no
        hashing -- and a save point deferred for room is not hashed again every round. Nothing when its record already
        carries these files' hashes, when it is verified, or when it is the final step."""
        latest = self.out_dir / "checkpoints" / "latest.txt"
        try:
            tag = latest.read_text().strip()
            if int(tag.removeprefix("step_")) >= self.total:
                return
            ckpt = self.out_dir / "checkpoints" / tag
            if not (ckpt / "model").is_dir():
                return
            rec = next((r for r in self.records() if r.get("tag") == tag), None)
            if rec is not None and rec.get("verified"):
                return
            files = savepoint_files(ckpt)
            stat = {k: [Path(p).stat().st_size, Path(p).stat().st_mtime_ns] for k, p in files.items()}
            for r in (rec, self._known.get(tag)):
                if r and r.get("local_stat") == stat and set(r.get("files_sha256") or {}) == set(files):
                    return
            sha, stat = local_identity(files)
        except (OSError, ValueError):
            return                              #: a checkpoint being rotated away: the round hashes under the lock
        self._known = {tag: {"local_stat": stat, "files_sha256": sha}}

    def alert(self, marker: str, detail: dict) -> None:
        with (self.ev_unit / "relay_alerts.jsonl").open("a") as fh:
            fh.write(json.dumps({"utc": utc(), "marker": marker, **detail}, default=str) + "\n")
        if self.alert_fn is not None:
            try:
                self.alert_fn(marker)
            except Exception:  # noqa: BLE001 -- a report never stops the watcher
                pass

    def mirror_once(self, *, deadline: float | None = None, start_by: float | None = None) -> dict | None:
        """One rotation step under the pod-wide relay lock (`shared.pod.parallel_units.relay_lock`: a no-op unless
        units share the pod): units sharing one relay never interleave their rotations, and with a relay ledger
        (`parallel_units.RelayLedger`) every upload is admitted against the bytes every unit holds. The wait for the
        lock ends at ``deadline`` (an epoch) or when the mirror is told to stop: the round is skipped, never forced.
        ``start_by`` (an epoch): no upload starts after it, the lock free or not -- the time it takes is no longer
        there before the session's hard deadline (`single_operator_budget.train_driver.wait_deadline`), and no copy runs
        past ``start_by`` + its own floor-rate time. The upload and its verifying download run with the lock given up
        (class docstring); once the lock is taken back the round goes on under it.

        A save point that does not fit the ledger while ANOTHER unit's copy is in flight waits for that copy to end
        (`wait_for_copies`, outside the lock: the room it holds is freed by its own rotation) and the round starts
        again from the trainer's latest save point -- as a round used to wait for the lock behind it, but holding
        nothing. Only a shortage no copy in flight explains, or a wait that ended first (the deadline, the latest
        start, or a stop), is asked of the ledger and deferred."""
        from shared.pod.parallel_units import RelayLockTimeout, relay_lock
        wait = True
        while True:
            self.identity_outside_lock()
            try:
                with relay_lock(deadline=deadline, stop=self.stop.is_set if deadline is None else None,
                                poll_s=self.lock_poll_s) as hold:
                    got = self._mirror_once(start_by=start_by, hold=hold, wait_for_room=wait)
            except RelayLockTimeout as exc:
                return {"skipped": str(exc)}
            if not (isinstance(got, dict) and got.get("waiting_for_room")):
                return got
            wait = self.wait_for_copies(got, deadline=deadline, start_by=start_by)

    def wait_for_copies(self, why: dict, *, deadline: float | None = None, start_by: float | None = None) -> bool:
        """Wait, holding no lock, until no other unit's copy is in flight (`copies_in_flight`). True when they ended;
        False when the wait ended first -- told to stop (a round without a deadline), the ``deadline``, or
        ``start_by`` -- so the next round asks the ledger. Each wait is kept in ``relay_room_waits.jsonl``."""
        from shared.pod.parallel_units import ledger_from_env
        led = ledger_from_env()
        t0, ended = time.time(), None
        while ended is None:
            if led is None or not copies_in_flight(led.doc["roots"], self.d, but=self.ev_unit):
                ended = True
            elif (deadline is None and self.stop.is_set()) or (deadline is not None and time.time() >= deadline) \
                    or (start_by is not None and time.time() > start_by):
                ended = False
            elif deadline is None:
                self.stop.wait(self.lock_poll_s)
            else:
                time.sleep(max(0.0, min(self.lock_poll_s, deadline - time.time())))
        with (self.ev_unit / "relay_room_waits.jsonl").open("a") as fh:
            fh.write(json.dumps({"utc": utc(), "tag": why.get("tag"), "in_flight": why.get("in_flight"),
                                 "waited_seconds": round(time.time() - t0, 1), "ended": ended}) + "\n")
        return ended

    def finish_rotation(self, recs: list[dict], keep_tag: str | None = None) -> list[str]:
        """An earlier rotation of this unit left unfinished (a verified save point whose handoff failed): its handoff
        is retried and, once it holds, the save points it supersedes are removed -- before any new upload, so a failed
        handoff never leaves two save points behind while a third is sent. The latest handed-off save point is never
        removed. Returns the tags handed off now."""
        done = []
        for r in sorted((r for r in recs if r.get("verified") and not retired(r)
                         and not (r.get("handoff") or {}).get("verified") and r.get("tag") != keep_tag),
                        key=lambda r: int(r.get("step", -1))):
            if int(r.get("step", -1)) < last_durable_step(recs):
                continue                    #: superseded by a later durable one: removed below, never handed off
            r["handoff"] = handoff(r, self.out_dir, f"{self.prefix}/savepoints", f"{self.unit}: {r['tag']}",
                                   newest=True, d=self.d)
            r["handoff_tries"] = int(r.get("handoff_tries", 0)) + 1
            write_json(self.path, recs)
            if r["handoff"]["verified"]:
                done.append(r["tag"])
        for old in recs:
            #: a verified save point a later durable one supersedes, never tried: removed once here; a failed
            #: removal is retried on the upkeep's cadence (`retry_pending_removals`)
            if old.get("verified") and not retired(old) and "removed" not in old and superseded(old, recs):
                remove_now(old, f"{self.unit}: {old['tag']} superseded (an unfinished rotation completed)")
                write_json(self.path, recs)
        return done

    def upkeep(self, current: str | None, unlocked=None) -> dict:
        """The unit's relay upkeep before anything new is sent (class docstring); under the relay lock. A save point
        the mirror has not tried yet (``current`` with no record) is about to ask for room: every pending object is
        tried once now, whatever the cadence (as each new save point always did). ``unlocked`` (the lock holder's
        `parallel_units.LockHold.released`): a recovery's verifying download runs with the lock given up."""
        new = current is not None and not any(r.get("tag") == current for r in self.records())
        out = {"reconciled": reconcile_save_points(self.ev_unit, self.unit, self.out_dir, self.d, keep_tag=current,
                                                   alert=self.alert, force=new, unlocked=unlocked,
                                                   attempt=self.attempt)}
        out["handed_off"] = self.finish_rotation(self.records(), keep_tag=current)
        out["removals"] = retry_pending_removals(self.ev_unit, self.unit, d=self.d, alert=self.alert, force=new)
        return out

    def watch(self, tag: str, why: str | None = None) -> None:
        """The rotation's progress: ``tag`` (the trainer's latest save point) durable resets it; otherwise ``tag`` is
        one more save point that is not durable, and ``stall_after`` of them in a row is RELAY_ROTATION_STALLED."""
        recs = self.records()
        if any(r.get("tag") == tag and r.get("verified") and not retired(r) and not relay_incomplete(r)
               and (r.get("handoff") or {}).get("verified") for r in recs):
            self.not_durable, self.deferred_since_durable = [], []
            return
        if tag in self.not_durable:
            return
        self.not_durable.append(tag)
        if len(self.not_durable) >= self.stall_after:
            last = last_durable_step(recs)
            self.alert(f"RELAY_ROTATION_STALLED:{self.unit}:{len(self.not_durable)}",
                       {"not_durable": list(self.not_durable), "last_durable_step": last or None, "why": why})

    def _mirror_once(self, start_by: float | None = None, hold=None, wait_for_room: bool = False) -> dict | None:
        from shared.pod.parallel_units import released
        latest = self.out_dir / "checkpoints" / "latest.txt"
        if not latest.is_file():
            return None
        tag = latest.read_text().strip()
        step = int(tag.removeprefix("step_"))
        if step >= self.total:
            return None
        unlocked = released(hold)
        self.upkeep(tag, unlocked=unlocked)
        recs = self.records()
        rec = next((r for r in recs if r["tag"] == tag), None)
        if rec is not None and relay_incomplete(rec):
            #: the restore found this tag's earlier record not whole on the relay (`restore_savepoint`): its prefix
            #: publishes those files, so these bytes are never sent over it and nothing is removed on it; the next save
            #: point goes on (review of 649a0034)
            why = "the relay holds this tag's earlier record incomplete (kept); the next save point goes on"
            self.watch(tag, why)
            return {**rec, "why": why}
        if rec is not None and rec.get("verified") and (rec.get("handoff") or {}).get("verified"):
            self.watch(tag)
            return None
        if rec is None or not rec.get("verified"):
            rec = self.upload(recs, rec, tag, step, start_by=start_by, unlocked=unlocked, wait_for_room=wait_for_room)
            if rec.get("waiting_for_room"):
                return rec                      #: not a failure: `mirror_once` waits for the copies, then goes again
            if not rec.get("verified"):
                self.watch(tag, rec.get("why") or rec.get("error") or rec.get("refused"))
                return rec
            recs = self.records()
            rec = next(r for r in recs if r["tag"] == tag)
        if not (rec.get("handoff") or {}).get("verified"):
            #: uploaded and verified; only its record's publication is (re)tried, never the weights' upload (a record
            #: adopted from its published pointer is handed off already)
            h = handoff(rec, self.out_dir, f"{self.prefix}/savepoints", f"{self.unit}: {tag}", newest=True, d=self.d)
            rec["handoff_tries"] = int(rec.get("handoff_tries", 0)) + 1
            rec["handoff"] = h
            write_json(self.path, recs)
            if not rec["handoff"]["verified"]:
                self.watch(tag, f"handoff: {h.get('why')}")
                return rec                      #: the previous save point stays until one hands off
        self.deferred_since_durable = []        #: a new durable save point: the rotation flows again
        for old in recs:
            if old is not rec and old["step"] < rec["step"] and old.get("verified") and not retired(old):
                remove_now(old, f"{self.unit}: {old['tag']} superseded by {tag}")
                write_json(self.path, recs)     #: a failure stays PENDING (`retired`): retried on the upkeep's cadence
        #: an older upload left uncertain is superseded now: cleaned on the upkeep's cadence (never recovered)
        self.watch(tag)
        return rec

    def upload(self, recs: list[dict], rec: dict | None, tag: str, step: int, start_by: float | None = None,
               unlocked=None, wait_for_room: bool = False) -> dict:
        """The latest save point's upload: admitted by the ledger for what it adds, its identity, intent and lease
        recorded before any byte moves (under the relay lock), then sent and verified with the lock given up
        (``unlocked``: `secure_copy`), then -- the lock taken back -- its record's state changed. An upload of these
        bytes whose every file reached the relay is only verified again (`verify_again`). ``wait_for_room``: when it
        would not fit while another unit's copy is in flight, nothing is asked -- ``waiting_for_room`` (`mirror_once`
        waits). Returns the record (or a deferral)."""
        from shared.pod.parallel_units import identity, ledger_from_env, object_key, object_state
        from stages.teacher_parent_initialization import relay as R
        t = upkeep_terms(self.d)
        prefix = f"{self.prefix}/savepoints/{tag}"
        if rec is not None and lease_live(rec, self.d):
            #: another thread of this unit (a round after `close` gave up waiting) is copying it: never twice at once
            return {**rec, "why": "this save point's copy is in flight (its lease is live): not sent a second time"}
        if rec is not None and not rec.get("verified") and not due(rec, "upload_tries", t["upload_retry_seconds"]):
            return {**rec, "why": "the last upload of this save point failed moments ago: tried again later"}
        if rec is not None and rec.get("conflict"):
            return {**rec, "why": "another attempt's record is published at this tag's prefix (a conflict, "
                                  "recorded): these bytes are never sent over it; the next save point goes on"}
        if start_by is not None and time.time() > start_by:
            return {"tag": tag, "step": step, "too_late": True,
                    "why": "past the latest moment an upload may start before the session's hard deadline"}
        ckpt = self.out_dir / "checkpoints" / tag
        files = savepoint_files(ckpt)
        nbytes = sum(f.stat().st_size for f in files.values())
        sha, stat = local_identity(files, rec, self._known.get(tag))
        ident = identity({"files_sha256": sha})
        if rec is not None and identity(rec) == ident and can_verify_again(rec):
            return self.verify_again(recs, rec, tag, start_by=start_by, unlocked=unlocked)
        if rec is not None and uncertain(rec) and identity(rec) != ident:
            #: other bytes may be at this prefix (an earlier attempt's): confirmed absent before these are sent
            st = reconcile(rec, d=self.d, scratch=self.out_dir, recover=False,
                           message=f"{self.unit}: {tag} an earlier try of other bytes cleaned")
            write_json(self.path, recs)
            if st["outcome"] == "adopted":
                #: that earlier try was published (by an attempt whose evidence never came back): it is this tag's
                #: durable save point; these other bytes are not sent over it
                self.alert(f"RELAY_IDENTITY_CONFLICT:{self.unit}:{tag}", {**st, "kept": "the published save point"})
                return rec
            if st["outcome"] != "removed":
                if st.get("protected"):
                    self.alert(f"RELAY_IDENTITY_CONFLICT:{self.unit}:{tag}", st)
                if st["state"] == "unreadable":
                    self.alert(f"RELAY_STATE_UNKNOWN:{self.unit}:{tag}", st)
                return {"tag": tag, "step": step, "waiting": True, "reconcile": st,
                        "why": "an earlier try of other bytes at this prefix is not confirmed absent"}
        ledger = ledger_from_env()
        if ledger is not None:
            if self.formula_bytes is not None and nbytes > ledger.bound(self.formula_bytes):
                self.alert(f"RELAY_OBJECT_ABOVE_BOUND:{self.unit}:{tag}",
                           {"bytes": nbytes, "bound": ledger.bound(self.formula_bytes),
                            "formula_bytes": self.formula_bytes})
            key = object_key(self.ev_unit, "savepoint", tag, ident)
            if wait_for_room and not ledger.would_fit(nbytes, key=key)["fits"]:
                flying = copies_in_flight(ledger.doc["roots"], self.d, but=self.ev_unit)
                if flying:
                    return {"tag": tag, "step": step, "waiting_for_room": True, "in_flight": flying,
                            "why": "no room while other units' copies are in flight: waited for outside the lock"}
            verdict = ledger.admit(nbytes, who=self.unit, what=f"save point {tag}", key=key)
            if not verdict["fits"]:
                #: deferred, never forced: the unit keeps training and its last durable save point stays; the
                #: next round asks again (after the other units' rotations or this unit's own handoff free bytes)
                with (self.ev_unit / "relay_deferrals.jsonl").open("a") as fh:
                    fh.write(json.dumps({"tag": tag, **{k: verdict[k] for k in (
                        "utc", "bytes", "asked_bytes", "added_bytes", "capacity_bytes")}}) + "\n")
                if tag not in self.deferred_since_durable:
                    self.deferred_since_durable.append(tag)
                    self.alert(f"RELAY_DEFERRED:{self.unit}:{tag}",
                               {"deferred": list(self.deferred_since_durable),
                                "last_durable_step": last_durable_step(recs) or None,
                                **{k: verdict[k] for k in ("added_bytes", "asked_bytes", "capacity_bytes",
                                                           "uncertain_bytes")}})
                return {"tag": tag, "step": step, "deferred": True, "ledger": verdict,
                        "why": "deferred: the ledger does not admit it now"}
        #: the intent before any byte moves, with the identity of the bytes it sends: a process that ends mid-upload
        #: leaves its planned bytes counted (`parallel_units.object_state`: uncertain) until a verification or a
        #: confirmed cleanup settles them (`reconcile`); its LEASE keeps every other path off it while it is in flight
        prior = [r for r in recs if r["tag"] == tag]
        recs = [r for r in recs if r["tag"] != tag]
        lease = lease_open(self.out_dir, self.attempt, f"save point {tag}")
        intent = {"tag": tag, "step": step, "state": "uploading", "planned_bytes": nbytes, "prefix": prefix,
                  "relay": R._repo(None), "files_sha256": sha, "bytes": {k: v[0] for k, v in stat.items()},
                  "local_stat": stat, "attempt": self.attempt, "intent_utc": utc(), "intent_epoch": time.time(),
                  "upload_tries": list((rec or {}).get("upload_tries") or []) + [{"utc": utc(), "attempt": self.attempt}],
                  **({"earlier_tries": flat_tries(prior)} if prior else {}), "lease": lease}
        recs.append(intent)
        write_json(self.path, recs)
        try:
            #: the long part, with the relay lock given up: the time a copy of these bytes can take at the floor
            #: rates, never a fixed hour (a 2B save point is about 22 GB; a verifying download at 2.6 MB/s takes about
            #: 2.4 h), a stalled verifying download restarted without a second upload (`secure_copy`)
            with (unlocked or contextlib.nullcontext)():
                res = secure_copy(files, prefix, sha, nbytes=nbytes, d=self.d, scratch=self.out_dir,
                                  message=f"{self.unit}: save point {tag}", lease=lease,
                                  end_by=self.copy_end(start_by, nbytes))
            #: the lock is held again: the evidence is read back, and only this record changes
            recs = self.records()
            i = _find_leased(recs, lease)
            base = {k: v for k, v in intent.items() if k != "lease"}
            new = {**base, **{k: v for k, v in res.items() if k not in ("files_sha256", "bytes", "outcome")},
                   "latest_txt": tag, "ended_utc": utc(), "ended_epoch": time.time()}
            if res.get("files_sha256") not in (None, sha):
                new["put_files_sha256"] = res["files_sha256"]
            new["state"] = "verified" if new.get("verified") else object_state(new)
            if i is None:
                new["record_missing_at_end"] = True      #: never lost: recorded, so the ledger keeps counting it
                recs.append(new)
            else:
                recs[i] = new
            write_json(self.path, recs)         #: what the poll pulls, before anything on the relay is deleted
        finally:
            lease_close(lease)
        if res.get("foreign"):
            self.foreign_at_prefix(recs, new, tag, step, files)
        elif new["state"] == "uncertain":
            self.alert(f"RELAY_UPLOAD_UNCERTAIN:{self.unit}:{tag}",
                       {"error": str(res.get("error"))[:300], "planned_bytes": nbytes,
                        "stalled": any(x.get("stalled") for x in res.get("verify_tries") or []),
                        "upload_complete": bool(res.get("upload_complete")),
                        "rule": "counted at its planned bytes; verified again when every byte was uploaded, else sent "
                                "again to the same prefix, or recovered or cleaned once a later save point exists"})
        return new

    def copy_end(self, start_by: float | None, nbytes: int) -> float | None:
        """The latest a copy may still run (None: its own bound only): ``start_by`` (the latest an upload may START
        before the session's hard deadline, `single_operator_budget.train_driver.wait_deadline`) plus the copy's own
        floor-rate time -- what still leaves the handoff and the closeout their reserve."""
        return None if start_by is None else float(start_by) + transfer_seconds(nbytes, self.d)

    def verify_again(self, recs: list[dict], rec: dict, tag: str, *, start_by: float | None = None,
                     unlocked=None) -> dict:
        """A save point every byte of which reached the relay and whose verifying download did not finish
        (`can_verify_again`: a stall, a timeout, an error): downloaded again and re-hashed against its record
        (`secure_copy` without files) -- nothing uploaded, nothing asked of the ledger (the object has been counted
        under its key at its planned bytes since its intent), its record leased (state ``verifying``) while the lock
        is given up, its state changed once the lock is held again. At most ``verify_attempts_max`` verifying downloads
        of one object that did not finish; then it stays kept and counted, and the next save point goes on."""
        from shared.pod.parallel_units import object_state
        t = upkeep_terms(self.d)
        n_failed = verify_failures(rec)
        if n_failed >= int(t["verify_attempts_max"]):
            return {**rec, "why": f"{n_failed} verifying downloads of this save point did not finish: no more tries "
                                  "on this pod (kept and counted)"}
        if not due(rec, "verify_tries", t["upload_retry_seconds"]):
            return {**rec, "why": "its last verifying download ended moments ago: tried again later"}
        if start_by is not None and time.time() > start_by:
            return {**rec, "too_late": True,
                    "why": "past the latest moment a copy may start before the session's hard deadline"}
        nbytes = int(rec.get("planned_bytes") or sum((rec.get("bytes") or {}).values()) or 0)
        want = {k: v for k, v in rec["files_sha256"].items() if k != "record.json"}
        lease = lease_open(self.out_dir, self.attempt, f"save point {tag} (verified again)")
        rec["lease"], rec["state"] = lease, "verifying"
        write_json(self.path, recs)
        try:
            with (unlocked or contextlib.nullcontext)():
                res = secure_copy(None, rec["prefix"], want, nbytes=nbytes, d=self.d, scratch=self.out_dir,
                                  message=f"{self.unit}: save point {tag}", relay=rec.get("relay"), lease=lease,
                                  end_by=self.copy_end(start_by, nbytes), prior_failures=n_failed)
            recs = self.records()
            i = _find_leased(recs, lease)
            r = recs[i] if i is not None else rec
            r.pop("lease", None)
            r.setdefault("verify_tries", []).extend(res.get("verify_tries") or [])
            if res.get("verified"):
                r.update(verified=True, downloaded_sha256=res.get("downloaded_sha256"), state="verified", utc=utc(),
                         verified_again={"utc": utc(), "rule": "every byte uploaded before; downloaded again and "
                                                               "re-hashed (nothing sent again, nothing asked of the "
                                                               "ledger)"})
                r.pop("error", None)
            else:
                r["state"] = object_state(r)
            if i is None:
                r["record_missing_at_end"] = True
                recs.append(r)
            write_json(self.path, recs)
        finally:
            lease_close(lease)
        if not r.get("verified"):
            after = verify_failures(r)
            if n_failed < int(t["removal_alert_after"]) <= after:
                self.alert(f"RELAY_VERIFY_DEFERRED:{self.unit}:{tag}", {"verify_failures": after,
                                                                        "last": (r.get("verify_tries") or [{}])[-1]})
        return r

    def foreign_at_prefix(self, recs: list[dict], new: dict, tag: str, step: int, files: dict[str, Path]) -> dict:
        """Other bytes at this save point's prefix, which no record of this evidence names (`relay.put` refused them,
        ``foreign``). Foreign is a CONFLICT, never by itself a licence to delete (review of 08e8f625, P1-A2):

        * the prefix PUBLISHES a record (an attempt whose evidence never came back handed it off): nothing is deleted.
          When it is this unit's save point at this tag (`adoptable`) it becomes the tag's record -- the durable copy
          a takeover restores -- and this pod's other bytes are not sent; otherwise the conflict is recorded on this
          tag's record (its upload is not retried) and reported;
        * nothing published: bytes no takeover can find and no record counts (an upload that never handed off) --
          cleaned (`relay.remove`, ``whole_prefix``, which itself refuses a published prefix) and confirmed absent; this
          save point is sent on the next round. Unreadable: nothing is deleted."""
        from stages.teacher_parent_initialization import relay as R
        prefix = new["prefix"]
        seen = R.run_online("probe", {"prefix": prefix, "expected": new.get("files_sha256") or {},
                                      "sizes": new.get("bytes"), "relay": new.get("relay")},
                            timeout_s=float(self.d.get("listing_timeout_seconds", 600)))
        out = {"utc": utc(), "state": seen.get("state") if seen.get("readable") else "unreadable"}
        pub = seen.get("pointer_record")
        if not seen.get("readable"):
            out.update(outcome="kept", why=f"the prefix could not be read ({str(seen.get('error'))[:160]}): nothing "
                                           "deleted")
            self.alert(f"RELAY_STATE_UNKNOWN:{self.unit}:{tag}", out)
        elif pub is not None or seen.get("pointer"):
            mine = R.run_online("probe", {"prefix": prefix, "expected": (pub or {}).get("files_sha256") or {},
                                          "sizes": (pub or {}).get("bytes"), "relay": new.get("relay")},
                                timeout_s=float(self.d.get("listing_timeout_seconds", 600)))
            why = adoptable(pub, prefix=prefix, tag=tag, step=step, local_files=files, shown=mine)
            out.update(published=R.published(pub), adoptable_problem=why)
            if why is None:
                rec = {k: v for k, v in pub.items() if v is not None}
                rec.update(earlier_tries=flat_tries([new]), found="published at its prefix by an earlier attempt",
                           handoff={"verified": True, "why": None, "utc": utc(),
                                    "found": "its record published at its prefix"})
                recs[recs.index(new)] = rec
                out["outcome"] = "adopted"
            else:
                new["conflict"] = out
                out["outcome"] = "kept"
            self.alert(f"RELAY_IDENTITY_CONFLICT:{self.unit}:{tag}", out)
        else:
            rm = R.run_online("remove", {"record": {"relay": new["relay"], "prefix": prefix, "files_sha256": {}},
                                         "message": f"{self.unit}: {tag} unrecorded, unpublished bytes at the prefix "
                                                    "cleaned", "whole_prefix": True}, timeout_s=3600)
            out.update(outcome="removed" if rm.get("verified_absent") else "kept",
                       remove={k: rm.get(k) for k in ("verified_absent", "removed_paths", "freed_bytes", "error",
                                                      "refused", "utc")})
            new["prefix_cleaned"] = out["remove"]
        if out["outcome"] != "adopted":
            new.setdefault("foreign_at_prefix", []).append(out)
        write_json(self.path, recs)
        return out

    def copy_small(self) -> None:
        """The trainer's small files into the unit's evidence, each PUBLISHED whole (`publish_small`: a temporary name,
        then a rename; an append-only log up to its last complete line; a JSON only once it parses): the launcher's
        poll, reading at any moment, sees the previous copy or the new one, never a part of either. Never takes the
        relay lock and never waits for a transfer (`EvidenceSync` runs it on its own cadence)."""
        dest = self.ev_unit / "train"
        dest.mkdir(parents=True, exist_ok=True)
        for n in SMALL_TRAIN_FILES:
            if (self.out_dir / n).is_file():
                publish_small(self.out_dir / n, dest / n)
        for p in self.out_dir.glob("run_completion_resume_step*.json"):
            publish_small(p, dest / p.name)
        #: the trainer's refusal evidence (`aadistill.training.train`: ``nonfinite/step_<n>.json``,
        #: ``nonfinite/checkpoint_<n>.json``, each written whole by an atomic rename), into this attempt's own
        #: directory: the poll secures it to the dev box, so it outlives the pod, and a later attempt -- which takes
        #: this evidence over -- writes beside it, never over it
        refused = sorted((self.out_dir / "nonfinite").glob("*.json")) if (self.out_dir / "nonfinite").is_dir() else []
        if refused:
            nf = dest / "nonfinite" / self.attempt
            nf.mkdir(parents=True, exist_ok=True)
            for p in refused:
                publish_small(p, nf / p.name)
        log = self.out_dir / "train_stdout.log"
        if log.is_file():
            publish_bytes(log.read_bytes()[-200_000:], dest / "train_stdout.tail.log")

    def run(self):
        while not self.stop.wait(self.every):
            try:
                self.mirror_once()
            except Exception as exc:  # noqa: BLE001 -- the watcher never stops training; the error is recorded
                with (self.ev_unit / "savepoint_errors.log").open("a") as fh:
                    fh.write(f"{utc()} {type(exc).__name__}: {str(exc)[:500]}\n")

    def close(self, wait_s: float = 60.0) -> bool:
        """Stop watching. A copy in progress (the upload, its verifying download, the handoff, the previous save
        point's removal) is waited for up to ``wait_s`` -- the evidence keeps flowing meanwhile -- then the evidence's
        own thread is stopped and the small files copied one last time; True when the watcher has stopped. A round
        still waiting for the relay lock gives up (`mirror_once`)."""
        self.stop.set()
        self.join(timeout=wait_s)
        if self.evidence is not None:
            self.evidence.close()
        self.copy_small()
        return not self.is_alive()


def publish_bytes(data: bytes, dest: Path) -> bool:
    """``data`` as ``dest``, whole or not at all: written under a temporary name of this writer's own (a dot name, as
    every partial file here) and renamed over ``dest``. Unchanged bytes are not written again. True when written."""
    dest = Path(dest)
    try:
        if dest.is_file() and dest.stat().st_size == len(data) and dest.read_bytes() == data:
            return False
    except OSError:
        pass
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{threading.get_ident()}.partial")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    return True


def publish_small(src: Path, dest: Path) -> bool:
    """A small evidence file copied so a reader never sees it incomplete (`publish_bytes`). An append-only stream
    (``.jsonl``) is copied up to its last complete line, and never replaced by a shorter prefix of what is already
    published (two writers racing never move it back); a ``.json`` that does not parse (its writer is mid-write) is
    not copied this round -- the last whole copy stays. True when written."""
    src, dest = Path(src), Path(dest)
    try:
        data = src.read_bytes()
    except OSError:
        return False
    if dest.suffix == ".jsonl":
        data = data[:data.rfind(b"\n") + 1]
        try:
            if dest.is_file() and dest.stat().st_size > len(data) and dest.read_bytes().startswith(data):
                return False
        except OSError:
            pass
    elif dest.suffix == ".json":
        try:
            json.loads(data)
        except ValueError:
            return False
    return publish_bytes(data, dest)


class EvidenceSync(threading.Thread):
    """A unit's small evidence on its own cadence (``copy()``, `SavepointMirror.copy_small`, every ``every``
    seconds): never behind the relay lock and never behind a transfer, so the dev box holds the newest whole evidence
    whatever the relay is doing when the pod is lost. Errors are recorded, never raised."""

    def __init__(self, copy, every: float, ev_unit: Path):
        super().__init__(daemon=True, name="evidence-sync")
        self.copy, self.every, self.ev_unit = copy, float(every), Path(ev_unit)
        self.stop = threading.Event()
        self.rounds = 0

    def run(self):
        while not self.stop.wait(self.every):
            try:
                self.copy()
                self.rounds += 1
            except Exception as exc:  # noqa: BLE001 -- recorded; training and the rotation go on
                with (self.ev_unit / "evidence_sync_errors.log").open("a") as fh:
                    fh.write(f"{utc()} {type(exc).__name__}: {str(exc)[:500]}\n")

    def close(self, wait_s: float = 30.0) -> bool:
        self.stop.set()
        self.join(timeout=wait_s)
        return not self.is_alive()


def settle_unit(name: str, out_dir: Path, ev_unit: Path, total_steps: int, prefix: str, d: dict, *,
                unlocked=None) -> dict:
    """The relay leftovers of a unit whose PROCESS ENDED while units beside it still run (their coordinator calls this,
    under the relay lock, on the upkeep's cadence): what that process can no longer settle itself would otherwise stay
    counted in the shared ledger for the rest of the session and hold the other units' rotations back (review
    2026-12-15, section 5: a process that ends in the middle of an upload). The unit's own upkeep runs for it
    (`SavepointMirror.upkeep`): an uncertain save point newer than its last durable one is recovered and handed off
    when complete, else cleaned; superseded ones are removed; pending removals retried. An uncertain final is
    recovered when complete (it is then the unit's verified final, published by its takeover) or cleaned. Its last
    durable save point is never removed. ``unlocked`` (the coordinator's `parallel_units.LockHold.released`): a
    recovery's verifying download runs with the relay lock given up (`released_verifier`), so the units still running
    are not held back by it. Returns what was done and what is still open."""
    m = SavepointMirror(name, out_dir, ev_unit, total_steps, prefix, d=d, attempt="settle")
    out = {"utc": utc(), "upkeep": m.upkeep(None, unlocked=unlocked)}
    fin = Path(ev_unit) / "final.json"
    rec = read_json(fin) if fin.is_file() else None
    if rec and uncertain(rec) and rec.get("prefix") and due(rec, "reconciled", upkeep_terms(d)["removal_retry_seconds"]) \
            and verify_failures(rec) < int(upkeep_terms(d)["verify_attempts_max"]):
        out["final"] = reconcile(rec, d=d, scratch=Path(out_dir), recover=True,
                                 message=f"{name}: an uncertain final settled after its process ended",
                                 verify=None if unlocked is None else released_verifier(
                                     unlocked, fin, None, d=d, scratch=Path(out_dir), attempt="settle"))
        write_json(fin, rec)
    recs = m.records()
    out["open"] = ([r["tag"] for r in recs if uncertain(r)]
                   + [r["tag"] for r in recs if r.get("verified") and not retired(r) and "removed" in r]
                   + (["final"] if rec and uncertain(rec) else []))
    return out


class RelayKeeper(threading.Thread):
    """A trained unit's relay upkeep while it evaluates (hours): ``step()`` -- the caller's: the final's handoff
    retried, the save points it supersedes removed, uncertain objects settled -- every ``every`` seconds under the
    relay lock, until `close`. Without it, a removal or handoff that failed once at the final waited for the end of
    the evaluations, and the units beside it waited for its bytes (review 2026-12-15, P1-2)."""

    def __init__(self, step, every: float, ev_unit: Path, *, lock_poll_s: float = 1.0):
        super().__init__(daemon=True)
        self.step_fn, self.every, self.ev_unit, self.lock_poll_s = step, float(every), Path(ev_unit), lock_poll_s
        self.stop = threading.Event()
        self.rounds = 0

    def once(self) -> dict | None:
        from shared.pod.parallel_units import RelayLockTimeout, relay_lock
        try:
            with relay_lock(stop=self.stop.is_set, poll_s=self.lock_poll_s):
                self.rounds += 1
                return self.step_fn()
        except RelayLockTimeout:
            return None

    def run(self):
        while not self.stop.wait(self.every):
            try:
                self.once()
            except Exception as exc:  # noqa: BLE001 -- recorded; the evaluation goes on
                with (self.ev_unit / "relay_upkeep_errors.log").open("a") as fh:
                    fh.write(f"{utc()} {type(exc).__name__}: {str(exc)[:500]}\n")

    def close(self, wait_s: float = 600.0) -> bool:
        self.stop.set()
        self.join(timeout=wait_s)
        return not self.is_alive()


def published_check(rec: dict, d: dict | None = None) -> dict:
    """What the relay really holds for a PUBLISHED record (a listed pointer): `relay.probe` against the record's own
    files -- an LFS file by the sha256 the server keeps (no weights downloaded), a small file by the sha256 of its
    content, downloaded. ``ok`` only when the state is ``complete``; ``readable`` False when the relay could not be
    read. A pointer's claims are never taken for the bytes (review of a77acf57, P1: equal sizes are not equal
    content)."""
    from stages.teacher_parent_initialization import relay as R
    want = {k: v for k, v in (rec.get("files_sha256") or {}).items() if k != R.POINTER}
    got = R.run_online("probe", {"prefix": rec.get("prefix"), "expected": want, "sizes": rec.get("bytes"),
                                 "relay": rec.get("relay")},
                       timeout_s=float((d or DURABILITY).get("listing_timeout_seconds", 600)))
    files = got.get("files") or {}
    return {"prefix": rec.get("prefix"), "readable": bool(got.get("readable")), "state": got.get("state"),
            "ok": bool(got.get("readable")) and got.get("state") == "complete" and bool(want),
            "missing": sorted(k for k, v in files.items() if not v.get("present")),
            "mismatched": sorted(k for k, v in files.items() if v.get("present") and not v.get("matches")),
            "extra_paths": got.get("extra_paths") or [], "error": str(got.get("error"))[:200] if got.get("error") else None}


def savepoint_choice(ev_unit: Path, prefix: str | None = None, d: dict | None = None) -> dict:
    """The selection half of `restore_savepoint`: which save point a restore takes, with no download and no write.

    Both the pod's restore and a dev-box check (FL-Next's pre-issue resume basis, maintainer review 2026-12-19) read
    it, so the save point a check accepts is the one the pod restores. Raises as `restore_savepoint` does
    (`ListingUnreadable`, `CheckpointIncomplete`). Returns the chosen record (``rec``, None when there is CONFIRMED
    to be none) and everything the restore needs to finish: every complete candidate, what was passed over, the
    evidence's records and where they are."""
    d = d or DURABILITY
    p = ev_unit / "savepoints.json"
    held = read_json(p) if p.is_file() else []
    local = {r["tag"]: r for r in held if r.get("verified") and not retired(r)}
    known_bad = [{"tag": t, "step": r.get("step"), "source": "evidence", "readable": True, **r["relay_incomplete"]}
                 for t, r in local.items() if relay_incomplete(r)]
    local = {t: r for t, r in local.items() if not relay_incomplete(r)}
    found = "evidence"
    cands, not_restorable, incomplete_here = {}, list(known_bad), {}
    listed_recs = None
    if prefix:
        try:
            listed = list_records(f"{prefix}/savepoints", d)
        except ListingUnreadable as exc:
            if not local:
                raise ListingUnreadable(f"{ev_unit.name}: no save point in the evidence, and whether the relay holds "
                                        f"one is unknown ({exc}); refusing to train from step 0") from exc
            found = f"evidence (the relay listing was unreadable: {str(exc)[:200]})"
        else:
            listed_recs = listed.get("records", [])
            found = f"evidence and relay listing (read in {listed['attempts']} attempt(s))"
    if listed_recs is None:
        cands = dict(local)
    else:
        pool = {}
        for x in listed_recs:
            c = x["record"]
            t = c.get("tag")
            if t in local or any(y["tag"] == t for y in known_bad):
                continue                    #: the evidence's own record of this tag is what is checked
            if not c.get("verified") or not c.get("files_sha256"):
                not_restorable.append({"tag": t, "step": c.get("step"), "source": "relay listing", "readable": True,
                                       "state": "unverified record", "missing": x.get("missing") or []})
            elif not x.get("present"):
                not_restorable.append({"tag": t, "step": c.get("step"), "source": "relay listing", "readable": True,
                                       "state": "partial", "missing": x.get("missing") or [], "mismatched": [],
                                       "extra_paths": []})
            else:
                pool[t] = (c, "relay listing")
        pool.update({t: (r, "evidence") for t, r in local.items()})
        chosen = None
        for t, (c, src) in sorted(pool.items(), key=lambda kv: -int(kv[1][0].get("step", -1))):
            if src == "evidence" and chosen is not None:
                continue                    #: older than the restore point: superseded by it
            chk = published_check(c, d)
            if chk["ok"]:
                cands[t] = c
                chosen = chosen or c
                continue
            not_restorable.append({"tag": t, "step": c.get("step"), "source": src, **chk})
            if src == "evidence" and chk["readable"]:
                incomplete_here[t] = chk
        later_unknown = [x for x in not_restorable if x["source"] == "evidence" and not x.get("readable", True)
                         and chosen is not None and int(x.get("step") or -1) > int(chosen["step"])]
        if later_unknown:
            raise ListingUnreadable(f"{ev_unit.name}: the evidence's later save point(s) could not be read on the relay "
                                    f"({later_unknown}); an earlier one is not restored over what may exist")
        if not cands and any(not x.get("readable", True) for x in not_restorable):
            raise ListingUnreadable(f"{ev_unit.name}: no save point restores, and the listed or recorded one(s) could "
                                    f"not be read ({not_restorable}); refusing to train from step 0")
    if not cands and not_restorable:
        raise CheckpointIncomplete(f"{ev_unit.name}: the relay publishes or the evidence records save point(s) the "
                                   f"relay does not hold whole, and nothing else restores: {not_restorable}; refusing "
                                   "to train from step 0 over them (a person decides)")
    rec = max(cands.values(), key=lambda r: r["step"]) if cands else None
    return {"rec": rec, "cands": cands, "not_restorable": not_restorable, "incomplete_here": incomplete_here,
            "held": held, "local": local, "found": found, "path": p}


def restore_savepoint(ev_unit: Path, out_dir: Path, prefix: str | None = None, d: dict | None = None) -> dict | None:
    """The latest LEGAL save point into ``out_dir/checkpoints``; None only when there is CONFIRMED to be none.
    Candidates are the unit's verified, unremoved records in the evidence and, with ``prefix``, every pointer the relay
    lists under ``<prefix>/savepoints`` -- a rotation whose records the lost pod never handed to the dev box. Each is
    told apart four ways (review of 649a0034): COMPLETE AND RESTORABLE (`published_check`: every file there, LFS by the
    server's sha256, small files by their content); EXISTS BUT INCOMPLETE (a listed pointer whose files are missing,
    an unverified pointer, other bytes at its paths, or an evidence record the relay holds only in part or not at all);
    NOT READABLE; CONFIRMED ABSENT (a listing that was read, naming nothing, and no evidence record).

    * The latest complete one is restored: an incomplete later one is passed over for an earlier legal one, and
      recorded (``listed_not_restorable``). An evidence record checked incomplete is marked ``relay_incomplete``
      (`note_relay_incomplete`): it never again counts as the latest durable save point, so the rotation never
      removes the checkpoint restored here on its historical handoff. Evidence records older than the one restored are
      not checked: it supersedes them.
    * Nothing complete: unreadable -> `ListingUnreadable`; incomplete -> `CheckpointIncomplete`; never None, never a
      unit sent back to step 0 over a checkpoint that exists. An evidence record LATER than the complete one that
      could not be read also stops the restore (`ListingUnreadable`): what it holds is unknown, and the rotation would
      count it as durable over the earlier one.
    * The listing cannot be read: the evidence's own records are used when there are any (a later one the relay might
      hold is then given up, and the steps after it are trained again); with none, the restore REFUSES.

    The chosen save point is downloaded and re-hashed file by file (`relay.get`) BEFORE the evidence changes: only then
    do listed save points enter ``savepoints.json`` as durable (which lets the rotation retire what they supersede) --
    a checkpoint that is not shown restorable never makes the last legal one removable. Nothing is deleted here. The
    result names the checkpoint actually restored: its tag and step, the attempt that wrote it, its identity
    (`parallel_units.identity` of its files) and its resume identity's sha256."""
    from shared.pod.parallel_units import identity
    from stages.teacher_parent_initialization import relay as R
    d = d or DURABILITY
    sel = savepoint_choice(ev_unit, prefix, d)
    if sel["rec"] is None:
        return None
    rec, cands, not_restorable, incomplete_here = sel["rec"], sel["cands"], sel["not_restorable"], sel["incomplete_here"]
    held, local, found, p = sel["held"], sel["local"], sel["found"], sel["path"]
    ckpt = out_dir / "checkpoints" / rec["tag"]
    nbytes = sum((rec.get("bytes") or {}).values())
    got = R.run_online("get", {"record": rec, "dest": str(ckpt)},
                       timeout_s=max(3600.0, transfer_seconds(nbytes, d, up=False) + 600))
    if not got.get("verified"):
        raise DriverError(f"save point {rec['tag']} did not restore: {str(got)[:500]}")
    #: restored and re-hashed: now every listed save point the evidence did not hold (a pod lost before the dev box
    #: pulled its record) enters savepoints.json, so the rotation retires the superseded ones and keeps counting what
    #: the relay holds; one the evidence holds as NOT durable (an upload it last saw in flight) with the same bytes is
    #: replaced by the published record -- the relay's newer fact -- its tries kept (review of 08e8f625, P1-A); one the
    #: evidence holds as durable and the relay does not hold whole is marked so (review of 649a0034)
    known = {r["tag"] for r in held}
    listed_handoff = {"verified": True, "why": None, "utc": utc(), "found": "listed under its prefix, its files checked"}
    extra = [{**c, "found": "relay listing", "handoff": c.get("handoff") or listed_handoff}
             for t, c in sorted(cands.items()) if t not in known]
    changed = bool(extra)
    for i, r in enumerate(held):
        c = cands.get(r.get("tag"))
        if c is not None and c is not r and not (r.get("verified") and not retired(r)) \
                and identity(c) == identity(r):
            held[i] = {**c, "earlier_tries": flat_tries([r]), "found": "relay listing (the evidence saw it in flight)",
                       "handoff": listed_handoff}
            changed = True
    for r in held:
        if r.get("tag") in incomplete_here and r is local.get(r.get("tag")):
            r["relay_incomplete"] = incomplete_note(incomplete_here[r["tag"]], "restore_savepoint")
    if incomplete_here:
        p.parent.mkdir(parents=True, exist_ok=True)
        note_relay_incomplete(ev_unit, lambda: write_json(p, held + extra),
                              f"{ev_unit.name}: save point(s) {sorted(incomplete_here)} not held whole on the relay")
    elif changed:
        p.parent.mkdir(parents=True, exist_ok=True)
        write_json(p, held + extra)
    (out_dir / "checkpoints" / "latest.txt").write_text(rec["tag"] + "\n")
    #: the trainer appends its log across resumes (`resume_loaded`, then the steps after the save point); on a
    #: replacement pod that log is the one the previous attempt secured, or the mirror would overwrite it with the tail
    if (ev_unit / "train" / "train_log.jsonl").is_file() and not (out_dir / "train_log.jsonl").is_file():
        shutil.copyfile(ev_unit / "train" / "train_log.jsonl", out_dir / "train_log.jsonl")
    return {"tag": rec["tag"], "step": rec["step"], "from": got.get("from"), "found": found, "utc": utc(),
            "checkpoint_identity": identity(rec), "source_attempt": rec.get("attempt") or rec.get("published_by"),
            "resume_identity_sha256": (rec.get("files_sha256") or {}).get("resume_identity.json"),
            **({"listed_not_restorable": not_restorable} if not_restorable else {})}


class FinalIncomplete(DriverError):
    """The relay PUBLISHES a final of this unit (a listed pointer) whose files it does not all hold with the recorded
    bytes: not "no final", and not a final to evaluate. ``found``: what was checked, per pointer."""

    def __init__(self, msg: str, found: list[dict]):
        super().__init__(msg)
        self.found = found


def published_finals(prefix: str, d: dict | None = None) -> dict:
    """Every final the relay publishes under ``<prefix>/final``, each checked against the relay's bytes
    (`published_check`): ``complete`` (reusable), ``incomplete`` (a pointer whose files are missing or other bytes, or
    an unverified record) and ``unreadable``. Raises `ListingUnreadable` when the listing itself cannot be read."""
    listed = list_records(f"{prefix}/final", d)
    out = {"complete": [], "incomplete": [], "unreadable": [], "attempts": listed.get("attempts")}
    for x in listed.get("records", []):
        rec = x["record"]
        if not rec.get("verified") or not rec.get("files_sha256"):
            out["incomplete"].append({"record": rec, "state": "unverified record", "missing": [], "mismatched": []})
            continue
        chk = published_check(rec, d)
        if not chk["readable"]:
            out["unreadable"].append({"record": rec, **chk})
        elif chk["ok"]:
            out["complete"].append(rec)
        else:
            out["incomplete"].append({"record": rec, **chk})
    return out


def final_record(ev_unit: Path, prefix: str | None, d: dict | None = None, *,
                 check: bool = True) -> tuple[dict, str] | None:
    """The unit's verified final-weights record: the evidence's ``final.json``, else the final the relay publishes
    under ``<prefix>/final``, told apart five ways (review of a77acf57, P1): CONFIRMED ABSENT (a listing that was read
    and names no final) -> None; COMPLETE AND REUSABLE (exactly one, every file there with its recorded bytes) -> it;
    EXISTS BUT INCOMPLETE (pointers, none complete) -> `FinalIncomplete`; NOT READABLE (the listing or a final's files)
    -> `ListingUnreadable`; CONFLICT (two complete finals) -> `DriverError`. A final whose identity is not this unit's
    is the caller's check (`completion.final_identity_problems`). Never "no final" for a pointer that exists.

    The evidence's own verified final is checked against the relay too (``check``, with ``prefix``: the takeover, before
    anything is retired under it; review of 649a0034): a handoff recorded in an evidence copy is history, and the save
    points it would retire may be the last legal checkpoint. `published_check` reads the relay's listing and small files
    (no weights downloaded): complete -> it; not readable -> `ListingUnreadable`; files missing or other bytes ->
    `FinalIncomplete` (``source`` ``evidence``), which the caller repairs, recovers from a legal checkpoint, or stops
    on. ``check=False``: a caller that downloads and re-hashes every file itself (`restore_final`)."""
    p = ev_unit / "final.json"
    rec = read_json(p) if p.is_file() else None
    if rec and rec.get("verified"):
        if not (check and prefix and rec.get("prefix")):
            return rec, "evidence"
        chk = published_check(rec, d)
        if chk["ok"]:
            return rec, "evidence"
        if not chk["readable"]:
            raise ListingUnreadable(f"{ev_unit.name}: the evidence's verified final at {rec.get('prefix')} could not be "
                                    f"read on the relay ({chk.get('error')}); its state is unknown")
        raise FinalIncomplete(f"{ev_unit.name}: the evidence holds a verified final the relay does not hold whole: "
                              f"{(rec.get('prefix'), chk.get('state'), chk.get('missing'), chk.get('mismatched'))}",
                              [{"record": rec, **chk, "source": "evidence"}])
    if not prefix:
        return None
    try:
        got = published_finals(prefix, d)
    except ListingUnreadable as exc:
        raise ListingUnreadable(f"{ev_unit.name}: no final.json and {exc}") from exc
    if got["unreadable"]:
        raise ListingUnreadable(f"{ev_unit.name}: a published final's files could not be read: "
                                f"{[x['prefix'] for x in got['unreadable']]}")
    if len(got["complete"]) > 1:
        raise DriverError(f"{ev_unit.name}: the relay lists {len(got['complete'])} complete final weights: "
                          f"{[r['prefix'] for r in got['complete']]}")
    if got["complete"]:
        return got["complete"][0], "relay listing"
    if got["incomplete"]:
        raise FinalIncomplete(f"{ev_unit.name}: the relay publishes {len(got['incomplete'])} final(s) it does not hold "
                              f"whole: {[(x['record'].get('prefix'), x.get('state'), x.get('missing'), x.get('mismatched')) for x in got['incomplete']]}",
                              got["incomplete"])
    return None


def restore_final(ev_unit: Path, out_dir: Path, cfg: dict, prefix: str | None = None,
                  d: dict | None = None) -> dict | None:
    """A trained unit's final weights from their verified relay copy; None when the unit has none. The completion
    record is the trainer's own, under either of its names (`a1_units.completion_records`: a resumed run writes
    ``run_completion_resume_step<N>.json``), from the evidence or the final's relay copy, and must be this config's
    finished run (`a1_units.completion`: the config hash, the planned and completed steps); the weights are refused
    unless they hash to the record. A final whose completion does not check out stops the unit: it is never adopted
    and never silently retrained."""
    from stages.teacher_modes import a1_units as AU
    from stages.teacher_parent_initialization import relay as R
    steps = int(cfg["schedule"]["total_steps"])
    d = d or DURABILITY
    hit = final_record(ev_unit, prefix, d, check=False)       #: every file is downloaded and re-hashed below
    if hit is None:
        return None
    rec, found = hit
    if found != "evidence":
        write_json(ev_unit / "final.json", rec)
    train = ev_unit / "train"
    carried = sorted(k for k in rec["files_sha256"] if k.startswith("run_completion"))
    if not AU.completion_records(train) and carried:
        got = R.run_online("get", {"record": rec, "dest": str(train), "only": carried}, timeout_s=600)
        if not got.get("verified"):
            raise DriverError(f"the final's completion record did not restore: {str(got)[:500]}")
    try:
        done, crec = AU.completion(train, config=cfg, steps=steps)
    except AU.CompletionError as exc:
        raise DriverError(f"{ev_unit.name}: final weights are recorded but no completion of this unit's training "
                          f"checks out: {exc}") from exc
    model = out_dir / "checkpoints" / f"step_{steps:06d}" / "model"
    only = [n for n in AU.FINAL_FILES if n in rec["files_sha256"]]
    nbytes = sum(v for k, v in (rec.get("bytes") or {}).items() if k in only)
    got = R.run_online("get", {"record": rec, "dest": str(model), "only": only},
                       timeout_s=max(3600.0, transfer_seconds(nbytes, d, up=False) + 600))
    if not got.get("verified"):
        raise DriverError(f"the final weights did not restore: {str(got)[:500]}")
    shutil.copyfile(done, out_dir / done.name)            #: its own name: `a1_units.state` reads either
    if (train / "train_log.jsonl").is_file() and not (out_dir / "train_log.jsonl").is_file():
        shutil.copyfile(train / "train_log.jsonl", out_dir / "train_log.jsonl")
    return {"from": got.get("from"), "found": found, "completion": done.name, "final_step": crec["final_step"],
            "config_sha256": crec["config_sha256"], "model_safetensors_sha256": rec["files_sha256"]["model.safetensors"],
            "utc": utc()}


def fetch_init(u: dict, d: dict | None = None) -> dict:
    """The unit's initialization at the plan's student path, from its verified relay copy, every file re-hashed."""
    from stages.teacher_parent_initialization import relay as R
    rec = u["initialization"]["relay"]
    dest = Path(u["config"]["student_path"])
    sub = {k: v for k, v in rec["files_sha256"].items() if k.startswith("init/")}
    flat = {**rec, "files_sha256": {k.removeprefix("init/"): v for k, v in sub.items()},
            "prefix": f"{rec['prefix']}/init"}
    nbytes = sum(v for k, v in (rec.get("bytes") or {}).items() if k.startswith("init/"))
    got = R.run_online("get", {"record": flat, "dest": str(dest)},
                       timeout_s=max(3600.0, transfer_seconds(nbytes, d or DURABILITY, up=False) + 600))
    if not got.get("verified"):
        raise DriverError(f"{u['unit']}'s initialization did not restore: {str(got)[:500]}")
    want = u["config"]["lineage"]["initialization"]["model_safetensors_sha256"]
    if R.sha256_file(dest / "model.safetensors") != want:
        raise DriverError(f"{u['unit']}'s initialization on the pod is not the plan's")
    return {"path": str(dest), "from": got.get("from"), "utc": utc()}


def training_reserve_seconds(savepoint_bytes: float, final_bytes: float, d: dict) -> float:
    """What `training_deadline_s` keeps before the session's hard deadline once training stops: the floor-rate copy
    (upload and verifying download) of one save point and of the final, and the closeout reserve. One function, so a
    forecast of the training window (`depth_merge.attempt_budget`) is the driver's own arithmetic."""
    return (transfer_seconds(savepoint_bytes, d) + transfer_seconds(final_bytes, d)
            + float(d["closeout_reserve_seconds"]))


def training_deadline_s(unit_deadline_hours: float, session_deadline_utc: str | None, savepoint_bytes: float,
                        final_bytes: float, d: dict, now: float | None = None) -> dict:
    """How long the trainer may run: the unit's own bound, shortened so that the last save point and the final weights
    can still be copied and verified at the floor rates before the session's hard deadline. ``seconds`` <= 0 means
    the session cannot secure what training would produce, and training must not start."""
    import calendar
    unit_s = float(unit_deadline_hours) * 3600
    if not session_deadline_utc:
        return {"seconds": unit_s, "rule": "the unit's deadline (no session deadline given)"}
    end = calendar.timegm(time.strptime(session_deadline_utc, "%Y-%m-%dT%H:%M:%SZ"))
    reserve = training_reserve_seconds(savepoint_bytes, final_bytes, d)
    left = end - (time.time() if now is None else now) - reserve
    return {"seconds": min(unit_s, left), "session_deadline_utc": session_deadline_utc,
            "reserve_seconds": round(reserve, 1), "session_left_after_reserve_s": round(left, 1),
            "rule": "min(the unit's deadline, the session's hard deadline - now - the floor-rate copy of one save "
                    "point and the final - the closeout reserve)"}


def memory_telemetry(out_dir: Path) -> dict:
    """The trainer's ``memory_probe`` and ``memory_oom`` events (`aadistill.training.train.MEMORY_PROBE_ENV`): per
    probed step the peak allocated / reserved GiB and the device's free GiB after each phase, and, after an
    out-of-memory error, the phase it was raised in."""
    log = Path(out_dir) / "train_log.jsonl"
    probes, ooms = [], []
    if log.is_file():
        for line in log.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("event") == "memory_probe":
                ph = row.get("phases") or []
                probes.append({"step": row.get("step"),
                               "peak_allocated_gib": max((x.get("peak_allocated_gib") or 0 for x in ph), default=None),
                               "peak_reserved_gib": max((x.get("peak_reserved_gib") or 0 for x in ph), default=None),
                               "min_device_free_gib": min((x.get("device_free_gib") for x in ph
                                                           if x.get("device_free_gib") is not None), default=None),
                               "device_total_gib": next((x.get("device_total_gib") for x in ph
                                                         if x.get("device_total_gib")), None),
                               "phases": ph})
            elif row.get("event") == "memory_oom":
                ooms.append({k: v for k, v in row.items() if k not in ("event",)})
    return {"probes": probes, "oom": ooms,
            "oom_phase": ooms[-1].get("phase_in_progress") if ooms else None}


def keep_for_final_room(ev_unit: Path, name: str, d: dict | None = None) -> dict:
    """Room for a unit's final from its OWN save points only, never its last recoverable one. First every uncertain
    upload of a save point is settled (`reconcile`, never recovered: the final supersedes it; one the relay PUBLISHES
    is adopted or protected, never deleted); then every verified save point except the latest handed-off one (or, when
    none handed off, the latest verified one) is removed -- a newer one whose handoff failed is not findable by a
    takeover's listing, an older one is superseded. Returns what was freed, what stays pending and the save point
    kept."""
    p = Path(ev_unit) / "savepoints.json"
    cleaned = reconcile_save_points(ev_unit, name, Path(ev_unit), d or DURABILITY, recover=False, force=True)
    recs = read_json(p) if p.is_file() else []
    live = [r for r in recs if r.get("verified") and not retired(r)]
    whole = [r for r in live if not relay_incomplete(r)]      #: one the relay holds incomplete is never "the latest"
    pub = [r for r in whole if (r.get("handoff") or {}).get("verified")]
    keep = max(pub or whole, key=lambda r: int(r.get("step", -1)), default=None)
    freed, pending = [], []
    for r in live:
        if r is keep:
            continue
        ok = remove_now(r, f"{name}: {r['tag']} removed for the final's room (kept {keep['tag'] if keep else None})")
        write_json(p, recs)
        (freed if ok else pending).append(r["tag"])
    return {"kept": keep["tag"] if keep else None, "freed": freed, "pending": pending, "uncertain": cleaned,
            "utc": utc()}


def retire_save_points(ev_unit: Path, name: str, d: dict | None = None) -> None:
    """Every save point of the unit, permanently removed from the relay: called only once its final weights have
    handed off, so a replacement attempt finds the final instead. Uncertain uploads are settled first (`reconcile`:
    cleaned, or -- published at their prefix with their bytes -- adopted, and then removed with the rest as the final
    supersedes them; a prefix publishing OTHER bytes is protected and left)."""
    sp_path = ev_unit / "savepoints.json"
    reconcile_save_points(ev_unit, name, Path(ev_unit), d or DURABILITY, recover=False)
    recs = read_json(sp_path) if sp_path.is_file() else []
    for sp in recs:
        if sp.get("verified") and not retired(sp):
            remove_now(sp, f"{name}: {sp['tag']} superseded by the verified final weights")
            write_json(sp_path, recs)       #: a failure stays PENDING: `retry_pending_removals` tries it again


# ---- evaluation ---------------------------------------------------------------------------------------------------------

def package(model_dir: Path, dest: Path) -> dict:
    """The evaluation package as A-MIX built it (`dose_driver.evaluate_all`'s dict branch, hybrid tokenizer)."""
    from stages.phase_c1.packaging import build_evaluation_package
    from stages.teacher_modes import training_plan as TP
    ident = read_json(REPO / "configs/stages/stage-2/teacher_modes/teacher_identity.json")
    side = {n: ident["files_sha256"][n] for n in ("tokenizer.json", "tokenizer_config.json")}
    shutil.rmtree(dest, ignore_errors=True)
    build_evaluation_package(model_dir, tokenizer_source=str(REPO / TP.TOKENIZERS["hybrid"]), dest=dest,
                             expected_sidecar_sha256=side, sidecars=tuple(side))
    return {"model_dir": str(model_dir), "tokenizer_source": TP.TOKENIZERS["hybrid"], "sidecar_sha256": side}


def evaluate(model_dir: Path, ev_dir: Path, label: str, mode: str, vllm_py: str, attempt: str, work: Path,
             ev: dict | None = None, package_fn=None) -> dict:
    """Every eval-set-1 unit in ``mode``, resumable by sample, then the formal report (`eval_set_scoring.report`).
    ``ev``: the protocol (`protocol`); TPI1's design's when not given. ``package_fn(model_dir, dest)``: the study's
    evaluation package; A-MIX's (`package`) when not given."""
    from stages.reasoning_inheritance import driver as RID
    import shared.evaluation.eval_set_scoring as S
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}       #: the driver's own (absolute) PYTHONPATH, as RI-LM1's
    ev = ev or protocol()
    pkg = work / "packages" / f"{label}_{mode}"
    rec = {"package": (package_fn or package)(model_dir, pkg)}
    write_json(ev_dir / "package.json", rec["package"])
    rec["fluid"] = RID.fluid(pkg, ev_dir, label, mode, vllm_py, env, attempt, None, ev)
    rec["capability"] = RID.capability(pkg, ev_dir, label, mode, vllm_py, env, attempt, None, ev)
    rep = S.report(ev_dir / "generations", label, {}, ev["eval_set"], rows_out=ev_dir / "rows")
    write_json(ev_dir / "formal_report.json", rep)
    return rec


# ---- the state machine ----------------------------------------------------------------------------------------------------

def is_live(rel: Path) -> bool:
    """A stream still being written: anything under a ``live/`` directory at ANY depth (the evaluation runners write
    theirs beside the units they serve: ``<unit dir>/../../live``, which is ``evaluation/live`` in SOB1's layout)."""
    return "live" in Path(rel).parts[:-1]


def take_over(resume: Path, out: Path) -> dict:
    """A previous attempt's secured evidence into this attempt's ``out``: save-point and final records, the trainer's
    small files, every sealed evaluation file (never a live stream); returns what was taken."""
    import tarfile
    if resume.is_file():
        #: this ``out``'s own directory: units trained beside each other on one pod (each its ``out``) never share one
        unpacked = out.parent / f".resume.{out.name}"
        shutil.rmtree(unpacked, ignore_errors=True)
        with tarfile.open(resume) as t:
            t.extractall(unpacked, filter="data")
        resume = unpacked
    taken = []
    for p in sorted(resume.rglob("*")):
        rel = p.relative_to(resume)
        if not p.is_file() or p.name.startswith(".") or is_live(rel):
            continue
        dest = out / rel
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
        taken.append(str(rel))
    return {"from": str(resume), "files": len(taken), "utc": utc()}


def main(argv=None, *, study_launch=None) -> int:
    """``study_launch``: the module whose ``STUDY``, ``TRAIN_KIND`` and authorization class (``Authorization``, or
    TPI1's ``TPAuthorization``) bind this session; TPI1's launch when not given. The plan (``--plan``), the relay
    prefix root (``--prefix-root``) and each unit's arm (the plan row's ``arm``) come from arguments and the plan."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--authorization", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--unit-deadline-hours", type=float, required=True)
    ap.add_argument("--vllm-python", default="/opt/vllm/bin/python")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--attempt", default=None)
    ap.add_argument("--plan", default=None, help="the training plan (repo-relative or absolute); TPI1's by default")
    ap.add_argument("--prefix-root", default=None, help="the relay prefix every unit's durable copies live under")
    ap.add_argument("--units", default=None, help="a comma-separated subset of the plan's units, in plan order")
    ap.add_argument("--session-deadline-utc", default=None,
                    help="the session's hard deadline: training stops early enough to secure its last save point")
    a = ap.parse_args(argv)
    out, status = Path(a.out), Path(a.status)
    out.mkdir(parents=True, exist_ok=True)
    attempt = a.attempt or time.strftime("a%Y%m%d_%H%M%S", time.gmtime())
    record = {"schema": SCHEMA, "started_utc": utc(), "attempt": attempt, "units": {}}
    evidence = out / "units.json"

    def mark(m: str) -> None:
        with status.open("a") as fh:
            fh.write(f"{utc()} MARKER:{m}\n")
        print(f"MARKER:{m}", flush=True)

    def save() -> None:
        write_json(evidence, record)
        write_json(out / "report.json", record)        #: what the session's closeout and products check read

    ok = True
    try:
        from stages.teacher_modes import a1_units as AU
        from stages.teacher_modes import packed_training_plan as PTP
        from stages.teacher_modes import training_plan as TP
        from stages.teacher_parent_initialization import plan as PL
        from stages.teacher_parent_initialization import relay as R
        from shared import study_engineering as SE
        from shared.pod.teacher_cache import local_snapshot
        if study_launch is None:
            from stages.teacher_parent_initialization import launch as study_launch
        L = study_launch
        auth_cls = getattr(L, "Authorization", None) or L.TPAuthorization
        auth = auth_cls.load(a.authorization)
        record["authorization"] = SE.require_on_pod(auth, L.STUDY, SE.identity_hash(L.STUDY, REPO), str(REPO),
                                                    kind=L.TRAIN_KIND).get("authorization_id")
        if a.resume:
            record["resumed_from"] = take_over(Path(a.resume), out)
        plan_path = PLAN if a.plan is None else (Path(a.plan) if Path(a.plan).is_absolute() else REPO / a.plan)
        plan = read_json(plan_path)
        dur = durability(plan)
        prefix_root = a.prefix_root or plan.get("relay_prefix_root") or R.ROOT_PREFIX
        ev_protocol = protocol(plan)
        record.update(plan=str(plan_path), plan_sha256=R.sha256_file(plan_path), prefix_root=prefix_root,
                      durability=dur)
        if "unit_order" in plan:
            us = [next(u for u in plan["units"] if u["unit"] == n) for n in plan["unit_order"]]
        else:
            us = sorted(plan["units"], key=lambda u: plan["seed_order"].index(u["seed"]))
        if a.units:
            want = [x for x in a.units.split(",") if x]
            unknown = sorted(set(want) - {u["unit"] for u in us})
            if unknown:
                raise DriverError(f"--units names {unknown}, not units of {plan_path}")
            us = [u for u in us if u["unit"] in want]
        t = us[0]["config"]["teacher"]
        snap = Path(local_snapshot(t["model_id"], t["revision"]))
        record["tokenizer"] = TP.stage_tokenizers(snap)
        save()
        mark("CONTRACT_OK")
        for u in us:
            name, cfg = u["unit"], u["config"]
            row = record["units"].setdefault(name, {})
            ev_unit = out / name
            out_dir = Path(cfg["out_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            steps = int(cfg["schedule"]["total_steps"])
            evals = [{**e, "path": ev_unit / e["dir"]} for e in u["evaluations"]]
            st = AU.state(out_dir, [e["path"] for e in evals])
            unit_prefix = f"{prefix_root}/{u.get('arm') or PL.ARM}/{name}"
            if st == "fresh":                   #: a replacement pod: the final weights, else the latest save point
                got = restore_final(ev_unit, out_dir, cfg, unit_prefix, dur)
                if got:
                    row["restored_final"] = got
                else:
                    got = restore_savepoint(ev_unit, out_dir, unit_prefix, dur)
                    if got:
                        row["restored_savepoint"] = got
                st = AU.state(out_dir, [e["path"] for e in evals])
            row["state_at_start"] = st
            save()
            if st == "done":
                continue
            if st in ("fresh", "resume"):
                if not Path(cfg["student_path"], "model.safetensors").is_file():
                    row["init"] = fetch_init(u, dur)
                bad = PTP.attention_problems(cfg, REPO)
                if bad:
                    raise DriverError(f"{name}: the attention is not the declared one: {bad}")
                TP.admit([{"unit": name, "config": cfg}], snapshots={t["model_id"]: snap})
                row["admitted_utc"] = utc()
                cfg_path = out_dir / "config.json"
                cfg_path.write_text(json.dumps(cfg, indent=1) + "\n")
                if st == "resume":
                    row["resume_from"] = (out_dir / "checkpoints" / "latest.txt").read_text().strip()
                save()
                sizes = u.get("bytes") or {}
                row["training_deadline"] = training_deadline_s(
                    a.unit_deadline_hours, a.session_deadline_utc, float(sizes.get("save_point", 0)),
                    float(sizes.get("final", 0)), dur)
                save()
                if row["training_deadline"]["seconds"] <= 0:
                    raise DriverError(f"{name}: the session cannot secure a save point before its hard deadline "
                                      f"({row['training_deadline']}); not starting the trainer")
                mirror = SavepointMirror(name, out_dir, ev_unit, steps, unit_prefix, d=dur, attempt=attempt)
                mirror.start()
                mark(f"TRAIN_START:{name}")
                t0 = time.time()
                #: execution only: the trainer logs each phase's memory for its first steps (`memory_probe`) and the
                #: phase of an out-of-memory error (`memory_oom`), which the driver reads back below
                os.environ["AADISTILL_MEMORY_PROBE_STEPS"] = str(int(dur.get("memory_probe_steps") or 0))
                try:
                    rc = AU.train(cfg_path, resume=st == "resume", deadline_s=row["training_deadline"]["seconds"],
                                  log=out_dir / "train_stdout.log")
                finally:
                    mirror.close()
                row.update(train_rc=rc, train_seconds=round(time.time() - t0, 1), telemetry=AU.train_telemetry(out_dir),
                           memory=memory_telemetry(out_dir))
                save()
                if rc != 0:
                    mirror.mirror_once()        #: the last completed save point is durable before the session stops
                    oom = row["memory"].get("oom_phase")
                    raise DriverError(f"{name}: training exited {rc} ("
                                      f"{'deadline' if rc == 124 else f'out of memory in {oom}' if oom else 'failure'})")
                if row["telemetry"].get("context_strategies") != [PTP.CONTEXT_STRATEGY]:
                    raise DriverError(f"{name}: the trainer logged {row['telemetry'].get('context_strategies')}")
                mark(f"TRAINED:{name}")
            model_dir = AU.final_model(out_dir, steps)
            try:
                done, _ = AU.completion(out_dir, config=cfg, steps=steps)
            except AU.CompletionError as exc:
                raise DriverError(f"{name}: {exc}") from exc
            row["completion_record"] = done.name
            row["final_model_safetensors_sha256"] = R.sha256_file(model_dir / "model.safetensors")
            fin = ev_unit / "final.json"
            prev = read_json(fin) if fin.is_file() else {}
            if not (prev.get("verified") and prev["files_sha256"].get("model.safetensors")
                    == row["final_model_safetensors_sha256"]):
                files = {n: str(model_dir / n) for n in AU.FINAL_FILES if (model_dir / n).is_file()}
                files[done.name] = str(done)    #: the training's completion travels with its weights
                nbytes = sum(Path(f).stat().st_size for f in files.values())
                prev = R.run_online("put", {"files": files, "scratch": str(out_dir),
                                            "prefix": f"{unit_prefix}/final/{row['final_model_safetensors_sha256'][:16]}",
                                            "message": f"{name}: final weights"},
                                    timeout_s=transfer_seconds(nbytes, dur) + 600)
                write_json(fin, prev)
                if not prev.get("verified"):
                    raise DriverError(f"{name}: the final weights' relay copy did not verify: {str(prev)[:500]}")
            if not (prev.get("handoff") or {}).get("verified"):
                #: the weights are on the relay and verified: only their record's publication is retried
                prev["handoff"] = hand_off_with_retries(prev, out_dir, f"{unit_prefix}/final", f"{name}: final weights",
                                                        newest=False, d=dur)
                write_json(fin, prev)
            if prev["handoff"]["verified"]:     #: a replacement attempt finds the final: the save points can go
                retire_save_points(ev_unit, name)
            else:
                row["save_points_kept"] = prev["handoff"].get("why")
            row["final_relay"] = {k: prev.get(k) for k in ("relay", "prefix", "verified")}
            save()
            mark(f"FINAL_DURABLE:{name}")
            for e in evals:
                if (e["path"] / "formal_report.json").is_file():
                    continue                    #: a mode an earlier session scored is never measured again
                mode = mode_of(e)
                mark(f"EVAL_START:{name}:{e['mode']}")
                t0 = time.time()
                row.setdefault("evaluations", {})[e["mode"]] = {
                    **evaluate(model_dir, e["path"], name, mode, a.vllm_python, attempt, out_dir.parent / "work",
                               ev_protocol, getattr(L, "package", None)),
                    "eval_seconds": round(time.time() - t0, 1), "template": e["template"]}
                save()
                mark(f"EVAL_DONE:{name}:{e['mode']}")
            if not prev["handoff"]["verified"]:     #: one more try after the evaluations, before the unit closes
                prev["handoff"] = hand_off_with_retries(prev, out_dir, f"{unit_prefix}/final",
                                                        f"{name}: final weights", newest=False, d=dur)
                write_json(fin, prev)
                if prev["handoff"]["verified"]:
                    retire_save_points(ev_unit, name)
                    row.pop("save_points_kept", None)
                else:
                    row["save_points_kept"] = prev["handoff"].get("why")
                save()
            mark(f"UNIT_DONE:{name}")
    except BaseException as exc:  # noqa: BLE001
        ok = False
        record["error"] = {"error": repr(exc)[:2000], "traceback": traceback.format_exc()[-6000:]}
    record.update(finished_utc=utc(), terminal="ALL_DONE" if ok else "RUN_FAILED")
    save()
    mark("ALL_DONE" if ok else "RUN_FAILED")
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
