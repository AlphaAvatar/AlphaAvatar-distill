#!/usr/bin/env python3
"""The offline fault-injection rehearsal of the FL pair's relay path (maintainer review 2026-12-15, section 5): two
INDEPENDENT unit processes on one "pod", each running the real save-point rotation (`train_driver.SavepointMirror`) and
the real final (`single_operator_budget.train_driver.secure_final`, then the trained unit's relay upkeep), against ONE
real relay ledger (`shared.pod.parallel_units.RelayLedger`, its capacity from the real derivation
`session.training_relay_need` / `pair_relay_need`) and ONE real relay lock file. Doubles: the GPU and the trainer (a
save point is the sealed V3-MSE-R files' exact sizes as sparse files, the trainer keeps the last one as
``keep_last: 1`` does), and the relay (`RelayDouble`: a file-backed store shared by the processes, with the hub's
behaviour -- paths, LFS objects that outlive their paths until permanently deleted, pointers -- and injected faults).

    .venv/bin/python scripts/stages/stage-1/depth_recurrence/fl_relay_rehearsal.py [--code-root <tree>] \\
        [--scenario <name> ...] [--out <json>]
    .venv/bin/python scripts/stages/stage-1/depth_recurrence/fl_relay_rehearsal.py --review-base <worktree of 02f13c2b> \\
        --out logs/stages/stage-1/depth_recurrence/results/fl_relay_rehearsal.json

``--code-root`` runs the SAME scenarios through the code of another tree (the review base 02f13c2b, in a worktree):
the before / after comparison of the two P1 counterexamples. ``--review-base`` writes the record: every scenario on
this tree (``fixed``), the review's counterexamples in both arm orders on the base (``review_base``). Nothing touches
the relay, the network or a real record: every scenario runs under a temporary directory.

Per scenario the result records the ledger's capacity, every admission and refusal, the ledger's and the simulated
relay's peaks (and that the ledger never counted less than the relay held), the uploads the relay received, each
unit's last durable step, its final's outcome, the alerts, and every recovery (`reconcile`) step.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve()
ARMS = ("depth_loop_rfl_mse", "depth_loop_ufl_mse")
SEED = "s20260726"
TOTAL = 9701
SAVES = [1104 * k for k in range(1, 9)]
V3 = "logs/stages/stage-1/depth_recurrence/runs/v3_mse_train_20261212_122313/evidence/depth_loop_real_mse-s20260726"
POINTER = "record.json"
LFS_MIN = 1 << 20                     #: files above this are LFS objects (the hub's rule for weights)


def unit_name(arm: str) -> str:
    return f"{arm}-{SEED}"


def setup(code_root: Path) -> None:
    for p in ("src", "scripts", "scripts/stages/stage-1"):
        sys.path.insert(0, str(code_root / p))


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def standin_sha(p: Path) -> str:
    """A content stand-in for sparse files of tens of GB: the same file (path, size, modification time) hashes the
    same, any other file differently. Every party of one scenario uses it, so identities compare as real ones do."""
    st = Path(p).stat()
    return hashlib.sha256(f"{os.path.realpath(p)}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()


def sparse(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.part")
    with open(tmp, "wb") as f:
        f.truncate(int(size))
    os.replace(tmp, path)


# ---- the relay double ---------------------------------------------------------------------------------------------

class RelayDouble:
    """The hub as the relay code sees it, in files under ``root`` (shared by every process of a scenario, each operation
    under its own flock): ``paths`` (the repository tree: path -> sha256, size, LFS or not, a small file's text) and
    ``lfs`` (stored LFS objects -> size: an object stays after its path is deleted until it is permanently deleted, as
    on the hub). Faults (``faults.json``) fire on the n-th matching call. Every call is logged with the bytes the relay
    holds after it and the ledger's count at that moment."""

    def __init__(self, root: Path, ledger: str | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.ledger = ledger

    def _save(self, st: dict) -> None:
        p = self.root / "state.json"
        tmp = p.with_name(f".state.{os.getpid()}.part")
        tmp.write_text(json.dumps(st))
        os.replace(tmp, p)

    @contextlib.contextmanager
    def tx(self):
        with open(self.root / "lock", "a+") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            p = self.root / "state.json"
            st = json.loads(p.read_text()) if p.is_file() else {"paths": {}, "lfs": {}, "counts": {}, "fired": [],
                                                                  "peak_bytes": 0, "start_bytes": None}
            try:
                yield st
            finally:
                self._save(st)
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def held(st: dict) -> tuple[int, int]:
        """(every byte the repository holds, those of objects other than pointers)."""
        small = sum(int(v["size"]) for v in st["paths"].values() if not v["lfs"])
        ptr = sum(int(v["size"]) for k, v in st["paths"].items() if not v["lfs"] and k.endswith("/" + POINTER))
        allb = sum(int(n) for n in st["lfs"].values()) + small
        return allb, allb - ptr

    def rebase(self) -> dict:
        """A new session starts (a takeover): its additions are counted from what the relay holds now."""
        with self.tx() as st:
            before = {"start_bytes": st["start_bytes"], "peak_bytes": st["peak_bytes"]}
            st["start_bytes"] = self.held(st)[1]
            st["peak_bytes"] = st["start_bytes"]
            st.setdefault("phases", []).append(before)
            return before

    def seed(self, objects: dict[str, dict]) -> None:
        """What the relay held before the session: ``{prefix: {rel: (sha256, size, text|None)}}``."""
        with self.tx() as st:
            for prefix, files in objects.items():
                for rel, (sha, size, text) in files.items():
                    self._write(st, f"{prefix}/{rel}", sha, size, text)
            st["start_bytes"] = self.held(st)[1]
            st["peak_bytes"] = st["start_bytes"]

    def _write(self, st: dict, path: str, sha: str, size: int, text: str | None) -> None:
        lfs = int(size) > LFS_MIN
        st["paths"][path] = {"sha256": sha, "size": int(size), "lfs": lfs, **({"text": text} if text else {})}
        if lfs:
            st["lfs"][sha] = int(size)

    def _fault(self, st: dict, op: str, key: str) -> dict | None:
        """The rule that fires on this call, if any: ``nth`` counts the calls of ``op`` on ``key`` (the n-th upload of
        one object, the n-th probe of it...), every call counted once whatever the rules."""
        f = self.root / "faults.json"
        rules = json.loads(f.read_text()) if f.is_file() else []
        c = st["counts"].get(f"{op}|{key}", 0) + 1
        st["counts"][f"{op}|{key}"] = c
        for i, r in enumerate(rules):
            want = r["match"] if isinstance(r["match"], list) else [r["match"]]
            if r["op"] != op or not all(m in key for m in want):
                continue
            if op == "put" and any(m.endswith(POINTER) for m in want) != key.endswith("/" + POINTER):
                continue                     #: a rule on an object's weights never fires on its pointer, and back
            if r.get("nth") == "all" or c in r.get("nth", [1]):
                st["fired"].append({"rule": i, "op": op, "key": key, "mode": r["mode"], "n": c, "utc": utc(),
                                    "pid": os.getpid()})
                return r
        return None

    def _log(self, st: dict, doc: dict) -> None:
        allb, obj = self.held(st)
        st["peak_bytes"] = max(st["peak_bytes"], obj)
        doc.update(utc=utc(), pid=os.getpid(), relay_bytes=allb, relay_object_bytes=obj,
                   relay_added_bytes=obj - int(st["start_bytes"] or 0))
        if self.ledger:
            try:
                from shared.pod.parallel_units import RelayLedger
                u = RelayLedger(self.ledger).usage()
                doc.update(ledger_added_bytes=u["added_bytes"], capacity_bytes=u["capacity_bytes"])
            except Exception as exc:  # noqa: BLE001
                doc["ledger_error"] = str(exc)[:200]
        with (self.root / "log.jsonl").open("a") as fh:
            fh.write(json.dumps(doc) + "\n")

    @staticmethod
    def pointer_of(st: dict, prefix: str) -> dict | None:
        """The record published at ``prefix`` (its pointer's text), as `relay._read_pointer` reads it."""
        v = st["paths"].get(f"{prefix}/{POINTER}")
        return json.loads(v["text"]) if v and v.get("text") else ({} if v else None)

    @staticmethod
    def weights(files: dict | None) -> dict:
        return {k: v for k, v in (files or {}).items() if k != POINTER}

    def run_online(self, op: str, payload: dict, timeout_s: float = 0, **_kw) -> dict:
        with self.tx() as st:
            return getattr(self, f"_{op}")(st, payload)

    # -- operations, as `relay.py` answers them
    def _put(self, st: dict, pl: dict) -> dict:
        prefix = pl["prefix"]
        files = {k: Path(v) for k, v in pl["files"].items()}
        want = dict(pl.get("expected") or {k: standin_sha(p) for k, p in files.items()})
        sizes = {k: p.stat().st_size for k, p in files.items()}
        out = {"relay": "relay-double", "prefix": prefix, "files_sha256": want, "bytes": sizes}
        there = {k: st["paths"].get(f"{prefix}/{k}") for k in files}
        ptr = self.pointer_of(st, prefix)
        if ptr is not None:
            #: as `relay.put`: a prefix publishing a record of other files is never written over or beside
            mine = (self.weights(json.loads(files[POINTER].read_text()).get("files_sha256")) if POINTER in files
                    else self.weights(want))
            if self.weights(ptr.get("files_sha256")) != mine and (POINTER in files or pl.get("no_overwrite")):
                self._log(st, {"op": "put", "prefix": prefix, "refused": "published", "uploaded": []})
                return {**out, "foreign": [POINTER], "verified": False, "uploaded": [],
                        "published": {"files_sha256": self.weights(ptr.get("files_sha256"))},
                        "refused": "the prefix publishes a record of other files"}
        foreign = [k for k, v in there.items() if v is not None and v["sha256"] != want[k] and k != POINTER]
        todo = [k for k in sorted(files) if there[k] is None or k in foreign
                or (k == POINTER and there[k]["sha256"] != want[k])]
        out["present"] = sorted(set(files) - set(todo))
        if foreign and pl.get("no_overwrite"):
            self._log(st, {"op": "put", "prefix": prefix, "refused": "foreign", "uploaded": []})
            return {**out, "foreign": foreign, "verified": False, "uploaded": [], "refused": "other bytes"}
        rule = self._fault(st, "put", prefix + ("/" + POINTER if set(files) == {POINTER} else ""))
        mode = rule["mode"] if rule else None
        if mode == "timeout_before":
            self._log(st, {"op": "put", "prefix": prefix, "fault": mode, "uploaded": []})
            return {"verified": False, "error": "TimeoutExpired: injected before any byte moved"}
        if mode in ("timeout_partial", "die_mid_put", "lfs_orphan"):
            big = [k for k in todo if sizes[k] > LFS_MIN][:1] or todo[:1]
            for k in big:
                if mode == "lfs_orphan":
                    st["lfs"][want[k]] = sizes[k]          #: the LFS transfer finished, its commit never came
                else:
                    self._write(st, f"{prefix}/{k}", want[k], sizes[k], None)
            self._log(st, {"op": "put", "prefix": prefix, "fault": mode, "uploaded": big,
                           "bytes_written": sum(sizes[k] for k in big)})
            if mode == "die_mid_put":
                self._save(st)               #: what reached the relay stays there; the process ends mid-upload
                os._exit(17)
            return {"verified": False, "error": f"TimeoutExpired: injected after {big} ({mode})"}
        for k in todo:
            text = files[k].read_text() if k == POINTER or k.endswith(POINTER) else None
            self._write(st, f"{prefix}/{k}", want[k], sizes[k], text)
        self._log(st, {"op": "put", "prefix": prefix, "fault": mode, "uploaded": todo,
                       "bytes_written": sum(sizes[k] for k in todo)})
        if mode == "timeout_after":
            return {"verified": False, "error": "TimeoutExpired: injected after every byte was written"}
        got = {k: st["paths"][f"{prefix}/{k}"]["sha256"] for k in files}
        if mode == "verify_fail":
            got = {k: "0" * 64 for k in got}
        return {**out, "uploaded": todo, "downloaded_sha256": got, "verified": got == want, "utc": utc()}

    def _remove(self, st: dict, pl: dict) -> dict:
        rec = pl["record"]
        base = rec["prefix"]
        paths = {f"{base}/{k}" for k in set(rec.get("files_sha256") or {}) | {POINTER}}
        if pl.get("whole_prefix"):
            paths |= {p for p in st["paths"] if p.startswith(base + "/")}
        rule = self._fault(st, "remove", base)
        if rule and rule["mode"] == "fail":
            self._log(st, {"op": "remove", "prefix": base, "fault": "fail"})
            return {"verified_absent": False, "error": "injected: the delete did not confirm", "utc": utc()}
        ptr = self.pointer_of(st, base)
        if ptr is not None and self.weights(ptr.get("files_sha256")) != self.weights(rec.get("files_sha256")):
            self._log(st, {"op": "remove", "prefix": base, "refused": "published"})
            return {"verified_absent": False, "removed_paths": [], "freed_bytes": 0, "utc": utc(),
                    "refused": "the prefix publishes a record of other files: protected"}
        there = sorted(p for p in paths if p in st["paths"])
        oids = set((rec.get("files_sha256") or {}).values())
        if pl.get("whole_prefix"):
            oids |= {st["paths"][p]["sha256"] for p in there if st["paths"][p]["lfs"]}
        for p in there:
            del st["paths"][p]
        kept = {v["sha256"] for v in st["paths"].values() if v["lfs"]}
        gone = [o for o in oids - kept if o in st["lfs"]]
        freed = sum(st["lfs"].pop(o) for o in gone)
        self._log(st, {"op": "remove", "prefix": base, "removed_paths": len(there), "freed_bytes": freed})
        return {"removed_paths": there, "lfs_objects_deleted": len(gone), "freed_bytes": freed, "paths_left": [],
                "lfs_left": [], "verified_absent": True, "utc": utc()}

    def _records(self, st: dict, pl: dict) -> dict:
        prefix = pl["prefix"]
        if self._fault(st, "records", prefix):
            return {"verified": False, "error": "injected: the listing was unreadable"}
        out = []
        for p, v in sorted(st["paths"].items()):
            if p.startswith(prefix + "/") and p.endswith("/" + POINTER) and v.get("text"):
                rec = json.loads(v["text"])
                missing = [k for k in rec.get("files_sha256", {}) if f"{rec.get('prefix')}/{k}" not in st["paths"]]
                out.append({"pointer": p, "record": rec, "present": bool(rec.get("files_sha256")) and not missing,
                            "missing": missing})
        return {"relay": "relay-double", "prefix": prefix, "records": out, "verified": True, "utc": utc()}

    def _probe(self, st: dict, pl: dict) -> dict:
        prefix, exp, sizes = pl["prefix"], dict(pl.get("expected") or {}), pl.get("sizes") or {}
        if self._fault(st, "probe", prefix):
            self._log(st, {"op": "probe", "prefix": prefix, "fault": "unreadable"})
            return {"verified": False, "error": "injected: the relay could not be read"}
        listed = {p: v for p, v in st["paths"].items() if p.startswith(prefix + "/")}
        stored = {o: n for o, n in st["lfs"].items() if o in set(exp.values())}
        files = {}
        for k, sha in exp.items():
            v = listed.get(f"{prefix}/{k}")
            files[k] = {"present": False} if v is None else {"present": True, "size": v["size"],
                                                               "matches": v["sha256"] == sha}
        extra = sorted(p for p in listed if p.removeprefix(prefix + "/") not in exp and not p.endswith("/" + POINTER))
        ptr = self.pointer_of(st, prefix)
        exp = self.weights(exp)
        if any(v["present"] and not v["matches"] for v in files.values()) or extra:
            state = "foreign"
        elif exp and all(v["present"] for v in files.values()):
            state = "complete"
        elif not listed and not stored:
            state = "absent"
        else:
            state = "partial"
        self._log(st, {"op": "probe", "prefix": prefix, "state": state})
        pub = None if ptr is None else {k: ptr.get(k) for k in ("relay", "prefix", "tag", "step", "attempt", "verified",
                                                                  "files_sha256", "bytes", "utc", "intent_utc")}
        return {"relay": "relay-double", "prefix": prefix, "state": state, "files": files, "extra_paths": extra,
                "pointer": ptr is not None, "pointer_record": pub,
                "pointer_names_these_bytes": bool(ptr) and bool(exp) and self.weights(ptr.get("files_sha256")) == exp,
                "stored_lfs_objects": stored, "readable": True, "verified": True, "utc": utc()}

    def _verify(self, st: dict, pl: dict) -> dict:
        rec = pl["record"]
        want = self.weights(rec["files_sha256"])
        if self._fault(st, "verify", rec["prefix"]):
            self._log(st, {"op": "verify", "prefix": rec["prefix"], "fault": "download_error"})
            return {"verified": False, "outcome": "error", "error": "TimeoutError: injected during a download",
                    "utc": utc()}
        got = {k: (st["paths"].get(f"{rec['prefix']}/{k}") or {}).get("sha256") for k in want}
        missing = [k for k in want if f"{rec['prefix']}/{k}" not in st["paths"]]
        self._log(st, {"op": "verify", "prefix": rec["prefix"], "verified": got == want})
        if missing:                          #: a download of a path that is not there raises (`relay.verify`)
            return {"verified": False, "outcome": "error", "error": f"EntryNotFoundError: {missing}", "utc": utc()}
        return {"downloaded_sha256": got, "verified": got == want, "outcome": "match" if got == want else "mismatch",
                "utc": utc()}

    def _get(self, st: dict, pl: dict) -> dict:
        rec, dest = pl["record"], Path(pl["dest"])
        only = pl.get("only")
        for k, sha in rec["files_sha256"].items():
            if only and k not in only:
                continue
            v = st["paths"].get(f"{rec['prefix']}/{k}")
            if v is None or v["sha256"] != sha:
                return {"verified": False, "error": f"{k} is not the record's on the relay"}
            sparse(dest / k, v["size"])
        self._log(st, {"op": "get", "prefix": rec["prefix"]})
        return {"from": f"relay-double:{rec['prefix']}", "verified": True, "utc": utc()}


# ---- one unit's process -------------------------------------------------------------------------------------------

class Clock:
    """Virtual time for the final's waits (a 3,600 s window replayed in moments); real time stays real elsewhere."""

    def __init__(self):
        self.t = time.time()

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += max(0.0, float(s))


def install(tmp: Path, ledger: str | None) -> RelayDouble:
    """This process's relay calls go to the scenario's relay double; hashes are the stand-in's."""
    from stages.teacher_modes import a1_units as AU
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization import train_driver as TD
    rl = RelayDouble(tmp / "relay", ledger=ledger)
    R.run_online = rl.run_online
    R.sha256_file = standin_sha
    if hasattr(R, "_repo"):
        R._repo = lambda relay=None: "relay-double"
    TD._sleep = lambda s: None
    AU.completion = lambda o, config=None, steps=None: (Path(o) / "run_completion.json", None)
    return rl


def unit_main(a) -> int:
    code = Path(a.code_root)
    setup(code)
    from stages.single_operator_budget import train_driver as SD
    from stages.teacher_parent_initialization import train_driver as TD
    sc = json.loads(Path(a.spec).read_text())
    tmp, arm = Path(sc["tmp"]), a.arm
    name = unit_name(arm)
    install(tmp, os.environ.get("AADISTILL_RELAY_LEDGER"))
    pod, ev = tmp / "pod" / f"{arm}{a.pod_suffix}", tmp / "out" / arm / name
    pod.mkdir(parents=True, exist_ok=True)
    ev.mkdir(parents=True, exist_ok=True)
    dur = {**TD.DURABILITY, **sc["durability"]}
    prefix = f"root/{arm}/{name}"
    marks: list[str] = []

    def mark(m: str) -> None:
        marks.append(m)
        with (ev / "markers.log").open("a") as fh:
            fh.write(f"{utc()} MARKER:{m}\n")
    sp_files = sc["sizes"]["save_point_files"]
    mirror = TD.SavepointMirror(name, pod, ev, TOTAL, prefix, d=dur, attempt=a.attempt,
                                formula_bytes=sc["sizes"]["formula"]["save_point"], alert=mark)
    log = {"unit": name, "pid": os.getpid(), "rounds": [], "code_root": str(code)}
    rng = random.Random(f"{sc['name']}:{arm}:{a.attempt}")

    def turn_wait(key: str) -> None:
        """The scenario's order (``order``: arms per step) -- or, in ``free`` order, a random pause (both processes
        then contend for the real relay lock)."""
        if sc["order"] == "free":
            time.sleep(rng.uniform(0, 0.05))
            return
        t = tmp / "turn.json"
        while True:
            cur = json.loads(t.read_text()) if t.is_file() else None
            if cur and cur.get("key") == key and cur.get("arm") == arm:
                return
            time.sleep(0.01)

    def turn_pass(key: str) -> None:
        if sc["order"] == "free":
            return
        seq = json.loads(Path(a.spec).read_text())["turns"]           #: an arm that ended gave up its turns
        i = seq.index([key, arm])
        nxt = seq[i + 1] if i + 1 < len(seq) else ["done", None]
        p = tmp / "turn.json"
        p.with_name(".turn.part").write_text(json.dumps({"key": nxt[0], "arm": nxt[1]}))
        os.replace(p.with_name(".turn.part"), p)

    # the trainer: resume from the restored save point (a takeover) or from step 0
    start = 0
    if a.takeover:
        got = TD.restore_savepoint(ev, pod, prefix, dur)
        log["restored"] = got
        start = int(got["step"]) if got else 0
    for step in [s for s in sc["saves"] if s > start]:
        key = f"save_{step}"
        turn_wait(key)
        ck = pod / "checkpoints" / f"step_{step:06d}"
        for rel, n in sp_files.items():
            sparse(ck / rel, int(n))
        latest = pod / "checkpoints" / "latest.txt"
        latest.with_name(".latest.part").write_text(f"step_{step:06d}\n")
        os.replace(latest.with_name(".latest.part"), latest)
        for old in sorted((pod / "checkpoints").glob("step_*"))[:-1]:     #: keep_last 1
            shutil.rmtree(old)
        for k in range(int(sc["rounds_per_save"])):
            if k:
                time.sleep(float(sc["train_s"]) / max(1, int(sc["rounds_per_save"]) - 1))   #: training goes on
            r = mirror.mirror_once()
            log["rounds"].append({"step": step, "round": k, "result": None if r is None else {
                x: r.get(x) for x in ("tag", "verified", "deferred", "waiting", "why", "error", "refused")}})
        turn_pass(key)
    # the final
    out = {"final": None}
    if sc.get("final", True):
        key = "final"
        turn_wait(key)
        if sc["order"] == "free":
            #: both finals asked at the same moment (an arm that never comes is not waited for past a minute)
            go = tmp / "finals_go"
            (tmp / f"final_ready.{arm}").write_text(utc())
            t_go = time.time()
            while not go.is_file() and time.time() - t_go < 60:
                if all((tmp / f"final_ready.{x}").is_file() for x in sc["arms"]):
                    go.write_text(utc())
                time.sleep(0.005)
        model = pod / "final"
        for rel, n in sc["sizes"]["final_files"].items():
            sparse((pod if rel == "run_completion.json" else model) / rel, int(n))
        row: dict = {}
        c = Clock()
        kw = {"room_wait_s": sc.get("room_wait_s", 3600), "sleep": c.sleep, "clock": c,
              "formula_bytes": sc["sizes"]["formula"]["final_fp32"], "alert": mark}
        c0 = c.t
        try:
            SD.secure_final(name, model, pod, {"schedule": {"total_steps": TOTAL}}, ev, prefix, dur, row, **kw)
            out["final"] = "put"
        except Exception as exc:  # noqa: BLE001
            out["final"] = f"refused: {type(exc).__name__}: {str(exc)[:240]}"
        out["final_virtual_wait_seconds"] = round(c.t - c0, 1)
        out["final_row"] = {k: row.get(k) for k in ("final_ledger", "final_room_waits", "final_timing",
                                                     "final_upload_failures", "final_reconciled", "save_points_kept")}
        turn_pass(key)
        # the trained unit evaluates for a while; its relay upkeep goes on (where the code has one), then one more pass
        if hasattr(SD, "relay_upkeep") and hasattr(TD, "RelayKeeper"):
            kept: dict = {}
            keeper = TD.RelayKeeper(lambda: SD.relay_upkeep(name, pod, ev, prefix, dur, kept, alert=mark),
                                    float(sc["keeper_every_s"]), ev, lock_poll_s=0.01)
            keeper.start()
            time.sleep(float(sc["evaluation_s"]))
            keeper.close()
            SD.locked(lambda: SD.relay_upkeep(name, pod, ev, prefix, dur, row, alert=mark), dur, None)
            out["keeper_rounds"] = keeper.rounds
        else:
            time.sleep(float(sc["evaluation_s"]))
            fin = json.loads((ev / "final.json").read_text()) if (ev / "final.json").is_file() else {}
            if fin.get("verified") and not (fin.get("handoff") or {}).get("verified"):
                SD.publish(name, fin, pod, ev, prefix, dur, row)        #: the review base: one try after evaluations
    log.update(out, markers=marks)
    Path(a.log).write_text(json.dumps(log, indent=1, default=str) + "\n")
    return 0


# ---- the orchestrator ---------------------------------------------------------------------------------------------

SCENARIOS = {
    # name: (description, settings)
    "normal_eight_each": ("both arms' eight save points, then both finals", {}),
    "timeout_before_upload": ("R-FL's put at step 2,208 times out before any byte moved; the network recovers",
                              {"faults": [{"op": "put", "match": "R/savepoints/step_002208", "mode": "timeout_before"}]}),
    "timeout_after_partial": ("R-FL's put at 2,208 times out after the weights file was written (partial)",
                              {"faults": [{"op": "put", "match": "R/savepoints/step_002208", "mode": "timeout_partial"}]}),
    "lfs_object_without_commit": ("R-FL's put at 2,208 ends after an LFS transfer, before its commit",
                                  {"faults": [{"op": "put", "match": "R/savepoints/step_002208", "mode": "lfs_orphan"}]}),
    "response_lost_after_full_upload": ("R-FL's put at 2,208 wrote every byte, then the answer was lost",
                                        {"faults": [{"op": "put", "match": "R/savepoints/step_002208",
                                                     "mode": "timeout_after"}]}),
    "verify_failed_after_full_upload": ("R-FL's put at 2,208 wrote every byte, its verifying download did not match",
                                        {"faults": [{"op": "put", "match": "R/savepoints/step_002208",
                                                     "mode": "verify_fail"}]}),
    "same_save_point_retried": ("R-FL's put at 2,208 fails three times (before, partial, lost answer), then succeeds",
                                {"faults": [{"op": "put", "match": "R/savepoints/step_002208", "mode": "timeout_before",
                                             "nth": [1]},
                                            {"op": "put", "match": "R/savepoints/step_002208", "mode": "timeout_partial",
                                             "nth": [2]},
                                            {"op": "put", "match": "R/savepoints/step_002208", "mode": "timeout_after",
                                             "nth": [3]}], "rounds_per_save": 4}),
    "uncertain_then_newer_save_point_complete": (
        "R-FL's 2,208 left complete with its answer lost and its retry failed: 3,312 arrives while it is uncertain",
        {"faults": [{"op": "put", "match": "R/savepoints/step_002208", "mode": "timeout_after", "nth": [1]},
                    {"op": "put", "match": "R/savepoints/step_002208", "mode": "timeout_before", "nth": [2]}]}),
    "uncertain_then_newer_save_point_partial": (
        "R-FL's 2,208 left partial and its retry failed: 3,312 arrives while it is uncertain",
        {"faults": [{"op": "put", "match": "R/savepoints/step_002208", "mode": "timeout_partial", "nth": [1, 2]}]}),
    "handoff_fails_then_recovers": ("R-FL's handoff of 2,208 fails twice (its pointer), then recovers",
                                    {"faults": [{"op": "put", "match": "R/savepoints/step_002208/record.json",
                                                 "mode": "timeout_before", "nth": [1, 2]}]}),
    "removal_fails_then_recovers": ("R-FL's removal of 1,104 fails twice, then recovers",
                                    {"faults": [{"op": "remove", "match": "R/savepoints/step_001104", "mode": "fail",
                                                 "nth": [1, 2]}]}),
    "fresh_finals_together": ("a first training: both finals asked at the same moment", {"order": "free"}),
    "fresh_first_final_removal_fails": (
        "a first training: R-FL's final hands off, its save point's first removal fails; U-FL still saves",
        {"faults": [{"op": "remove", "match": "FIRST/savepoints/step_008832", "mode": "fail", "nth": [1]}]}),
    "resume_8832_finals_together": ("both arms resume from step 8,832 and ask for their finals at once",
                                    {"resume": [8832], "order": "free"}),
    "resume_8832_first_removal_fails": (
        "both resume from 8,832; the first final hands off, its old save point's first removal fails",
        {"resume": [8832], "faults": [{"op": "remove", "match": "FIRST/savepoints/step_008832", "mode": "fail",
                                       "nth": [1]}]}),
    "resume_8832_first_handoff_fails": (
        "both resume from 8,832; the first final uploads but its handoff fails (every try)",
        {"resume": [8832], "faults": [{"op": "put", "match": ["FIRST/final/", "/record.json"],
                                       "mode": "timeout_before", "nth": "all"}]}),
    "final_upload_times_out": ("R-FL's final put times out after every byte was written; then retried",
                               {"faults": [{"op": "put", "match": "R/final/", "mode": "timeout_after", "nth": [1]}]}),
    "capacity_too_small": ("the ledger is given two save points' room, not three: refused and reported",
                           {"capacity": "two_save_points", "room_wait_s": 600}),
    "state_unreadable": ("R-FL's 2,208 left partial; the relay cannot be read for its next probes and puts",
                         {"faults": [{"op": "put", "match": "R/savepoints/step_002208", "mode": "timeout_partial",
                                      "nth": [1]},
                                     {"op": "put", "match": "R/savepoints/step_002208", "mode": "timeout_before",
                                      "nth": [2, 3]},
                                     {"op": "probe", "match": "R/savepoints/step_002208", "mode": "unreadable",
                                      "nth": [1, 2, 3]},
                                     {"op": "put", "match": "R/savepoints/step_003312", "mode": "timeout_before",
                                      "nth": [1]}],
                          "rounds_per_save": 2}),
    "process_exits_mid_upload": ("R-FL's process ends in the middle of 3,312's upload; U-FL goes on; a later session "
                                 "takes R-FL over from its evidence",
                                 {"faults": [{"op": "put", "match": "R/savepoints/step_003312", "mode": "die_mid_put",
                                              "nth": [1]}], "takeover": "depth_loop_rfl_mse"}),
}

#: the review's two P1 counterexamples, run on the review base and on the fixed tree
COUNTEREXAMPLES = ["timeout_before_upload", "response_lost_after_full_upload", "resume_8832_first_removal_fails",
                   "resume_8832_first_handoff_fails"]
#: run in both arm orders and freely concurrent (every counterexample among them)
SWAPPED = ["timeout_before_upload", "timeout_after_partial", "response_lost_after_full_upload",
           "uncertain_then_newer_save_point_partial", "fresh_first_final_removal_fails",
           "resume_8832_first_removal_fails", "resume_8832_first_handoff_fails", "final_upload_times_out"]


def _alias(rules: list[dict], first: str) -> list[dict]:
    """``R/``, ``U/`` and ``FIRST/`` in a rule name the R-FL, the U-FL or the first-going unit's own prefix."""
    def one(m: str) -> str:
        return m.replace("FIRST/", f"root/{first}/{unit_name(first)}/") \
                .replace("R/", f"root/{ARMS[0]}/{unit_name(ARMS[0])}/") \
                .replace("U/", f"root/{ARMS[1]}/{unit_name(ARMS[1])}/")
    return [{**r, "match": [one(x) for x in r["match"]] if isinstance(r["match"], list) else one(r["match"])}
            for r in rules]


def capacity_for(code: Path, state: dict, sizes: dict) -> dict:
    from stages.depth_merge import session as S
    plans = {a: json.loads((code / f"logs/stages/stage-1/depth_recurrence/plans/training_plan_{a}.json").read_text())
             for a in ARMS}
    needs = {a: S.training_relay_need(a, plans[a], state.get(a, {}), sizes) for a in ARMS}
    pair = S.pair_relay_need(needs, 0)
    return {"capacity_bytes": int(pair["peak_bytes"]), "rule": pair.get("rule"),
            **{k: pair[k] for k in ("rotation_bytes", "finals_bytes") if k in pair}}


def run_scenario(code: Path, name: str, order: str, work: Path) -> dict:
    from shared.pod import parallel_units as PU
    from stages.depth_merge import session as S
    desc, cfg = SCENARIOS[name]
    tmp = work / f"{name}.{order}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    sp = json.loads((code / V3 / "savepoints.json").read_text())[0]["bytes"]
    fin = json.loads((code / V3 / "final.json").read_text())["bytes"]
    formula = S.checkpoint_bytes(arm=ARMS[0])
    sizes = {"save_point_files": sp, "final_files": fin,
             "formula": {k: int(formula[k]) for k in ("save_point", "final_fp32")},
             "save_point": sum(int(v) for v in sp.values()), "final": sum(int(v) for v in fin.values())}
    rl = RelayDouble(tmp / "relay")
    first = ARMS[1] if order == "UR" else ARMS[0]
    faults = _alias(cfg.get("faults", []), first)
    # an earlier attempt's save points (a resume): on the relay, handed off, in each unit's evidence
    state, seeded = {}, {}
    resume = cfg.get("resume") or []
    for arm in ARMS:
        ev = tmp / "out" / arm / unit_name(arm)
        ev.mkdir(parents=True, exist_ok=True)
        recs = []
        for step in resume:
            tag = f"step_{step:06d}"
            prefix = f"root/{arm}/{unit_name(arm)}/savepoints/{tag}"
            shas = {k: hashlib.sha256(f"earlier|{arm}|{tag}|{k}".encode()).hexdigest() for k in sp}
            rec = {"tag": tag, "step": step, "relay": "relay-double", "prefix": prefix, "files_sha256": shas,
                   "bytes": {k: int(v) for k, v in sp.items()}, "verified": True, "utc": utc()}
            ptr = json.dumps({k: v for k, v in rec.items()})
            seeded[prefix] = {**{k: (shas[k], int(sp[k]), None) for k in sp},
                              POINTER: (hashlib.sha256(ptr.encode()).hexdigest(), len(ptr), ptr)}
            rec["handoff"] = {"verified": True, "pointer": {"files_sha256": {POINTER: seeded[prefix][POINTER][0]}}}
            recs.append(rec)
        if recs:
            (ev / "savepoints.json").write_text(json.dumps(recs, indent=1))
            state[arm] = {unit_name(arm): {"save_points": list(resume)}}
    rl.seed(seeded)
    if faults:
        (tmp / "relay" / "faults.json").write_text(json.dumps(faults, indent=1))
    cap = capacity_for(code, state, formula)
    if cfg.get("capacity") == "two_save_points":
        cap = {"capacity_bytes": 2 * (sizes["formula"]["save_point"] + (1 << 20)), "rule": "two save points (too small)"}
    oa = S.training_relay_need(ARMS[0], json.loads((code / "logs/stages/stage-1/depth_recurrence/plans/"
                                                    f"training_plan_{ARMS[0]}.json").read_text()), {}, formula)
    led = PU.RelayLedger.create(tmp / "relay_ledger.json", capacity_bytes=cap["capacity_bytes"],
                                roots=[tmp / "out" / a for a in ARMS], register=True,
                                object_allowance_bytes=int(oa.get("object_allowance_bytes") or 0))
    saves = [s for s in SAVES if s > max(resume, default=0)]
    turns = []
    for step in saves:
        for arm in (ARMS if order != "UR" else ARMS[::-1]):
            turns.append([f"save_{step}", arm])
    for arm in (ARMS if order != "UR" else ARMS[::-1]):
        turns.append(["final", arm])
    if order != "free" and turns:
        (tmp / "turn.json").write_text(json.dumps({"key": turns[0][0], "arm": turns[0][1]}))
    spec = {"name": name, "tmp": str(tmp), "arms": list(ARMS), "saves": saves, "order": "free" if order == "free" else
            "turns", "turns": turns, "sizes": sizes,
            "rounds_per_save": cfg.get("rounds_per_save", 2), "room_wait_s": cfg.get("room_wait_s", 3600),
            "evaluation_s": 1.5, "keeper_every_s": 0.2,
            #: the training between two save points, replayed in 0.4 s: the mirror's rounds see time pass (a cleanup's
            #: settle time elapses, the coordinator's settle comes round) as they do between the hourly save points
            "train_s": 0.4,
            #: the pod's cadences shortened for a replay in seconds (each is the plan's to set); the settle time stays
            #: above one round so a cleanup is seen waiting for it
            "durability": {"handoff_attempts": 2, "handoff_wait_seconds": 0, "listing_attempts": 1,
                           "listing_wait_seconds": 0, "uncertain_settle_seconds": 0.3, "upload_retry_seconds": 0,
                           "removal_retry_seconds": 0.2, "final_put_wait_seconds": 0, "final_room_wait_s": 3600}}
    (tmp / "spec.json").write_text(json.dumps(spec, indent=1))
    env = {**os.environ, PU.LEDGER_ENV: str(led.path), PU.LOCK_ENV: str(tmp / "relay.lock"),
           "PYTHONPATH": os.pathsep.join(str(code / p) for p in ("src", "scripts", "scripts/stages/stage-1"))}

    def spawn(arm: str, attempt: str, takeover: bool = False, suffix: str = "") -> subprocess.Popen:
        return subprocess.Popen([sys.executable, str(HERE), "unit", "--code-root", str(code), "--spec",
                                 str(tmp / "spec.json"), "--arm", arm, "--attempt", attempt, "--log",
                                 str(tmp / f"unit.{arm}.{attempt}.json"), "--pod-suffix", suffix]
                                + (["--takeover"] if takeover else []), env=env, cwd=str(code),
                                stdout=open(tmp / f"unit.{arm}.{attempt}.log", "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    procs = {arm: spawn(arm, "A1") for arm in ARMS}
    died, settles = {}, {}
    deadline = time.time() + 900
    from stages.teacher_parent_initialization import train_driver as TD
    can_settle = hasattr(TD, "settle_unit")
    if can_settle:
        install(tmp, str(led.path))
    while any(p.poll() is None for p in procs.values()):
        if time.time() > deadline:
            for p in procs.values():
                p.kill()
            break
        # the coordinator settles an ended arm's leftovers while the other still runs (`pair_driver.settle_ended`)
        for arm in died:
            if can_settle and any(q.poll() is None for q in procs.values()):
                last = settles.get(arm) or {}
                if (last.get("open", True)) and time.time() - last.get("t", 0) >= 0.2:
                    with PU.relay_lock(tmp / "relay.lock"):
                        got = TD.settle_unit(unit_name(arm), tmp / "pod" / arm, tmp / "out" / arm / unit_name(arm),
                                             TOTAL, f"root/{arm}/{unit_name(arm)}", {**TD.DURABILITY,
                                                                                     **spec["durability"]})
                    settles[arm] = {"t": time.time(), "open": got["open"],
                                    "rounds": int(last.get("rounds", 0)) + 1, "last": {k: got.get(k) for k in (
                                        "open", "final")}}
        # an arm whose process ended gives up its turns (the pair driver never stops the other arm)
        for arm, p in procs.items():
            if p.poll() is not None and p.returncode != 0 and arm not in died:
                died[arm] = p.returncode
                if order != "free":
                    spec["turns"] = [t for t in turns if t[1] not in died]
                    (tmp / ".spec.part").write_text(json.dumps(spec, indent=1))
                    os.replace(tmp / ".spec.part", tmp / "spec.json")
        if died and order != "free" and (tmp / "turn.json").is_file():
            cur = json.loads((tmp / "turn.json").read_text())
            if cur.get("arm") in died:
                i = next((k for k, t in enumerate(turns) if t == [cur["key"], cur["arm"]]), None)
                nxt = next((t for t in turns[i + 1:] if t[1] not in died), ["done", None]) if i is not None \
                    else ["done", None]
                (tmp / ".turn.part").write_text(json.dumps({"key": nxt[0], "arm": nxt[1]}))
                os.replace(tmp / ".turn.part", tmp / "turn.json")
        time.sleep(0.05)
    for arm, p in procs.items():
        if p.returncode not in (0, None) and arm not in died:
            died[arm] = p.returncode
    takeover = None
    if cfg.get("takeover"):
        arm = cfg["takeover"]
        # a later session: the relay's room is the remaining rotation's (the launch's derivation, from the save
        # points the relay lists as handed off) and a new ledger; the relay's additions are counted afresh
        listed = rl.run_online("records", {"prefix": f"root/{arm}/{unit_name(arm)}/savepoints"})
        held = sorted(int(x["record"]["step"]) for x in listed["records"] if x["present"])
        st1 = {arm: {unit_name(arm): {"save_points": held}}}
        plan = json.loads((code / f"logs/stages/stage-1/depth_recurrence/plans/training_plan_{arm}.json").read_text())
        need = S.training_relay_need(arm, plan, st1[arm], formula)
        phase1 = rl.rebase()
        led2 = PU.RelayLedger.create(tmp / "relay_ledger_takeover.json", capacity_bytes=int(need["peak_bytes"]),
                                     roots=[tmp / "out" / arm], register=True,
                                     object_allowance_bytes=int(need.get("object_allowance_bytes") or 0))
        spec2 = {**spec, "order": "free", "arms": [arm]}
        (tmp / "spec.json").write_text(json.dumps(spec2, indent=1))
        env[PU.LEDGER_ENV] = str(led2.path)
        p = spawn(arm, "A2", takeover=True, suffix=".takeover")
        p.wait(timeout=900)
        takeover = {"returncode": p.returncode, "relay_lists_handed_off": held,
                    "capacity_bytes": int(need["peak_bytes"]), "first_session_relay": phase1}
    seconds = round(time.time() - t0, 1)
    return {**collect(tmp, name, desc, order, cap, died, takeover, seconds, sizes), "first_arm": first,
            "coordinator_settles": {a_: {k: v for k, v in x.items() if k != "t"} for a_, x in settles.items()}}


def collect(tmp: Path, name: str, desc: str, order: str, cap: dict, died: dict, takeover, seconds, sizes) -> dict:
    rlog = [json.loads(x) for x in (tmp / "relay" / "log.jsonl").read_text().splitlines()] \
        if (tmp / "relay" / "log.jsonl").is_file() else []
    st = json.loads((tmp / "relay" / "state.json").read_text())
    led = [json.loads(x) for f in sorted(tmp.glob("relay_ledger*.log.jsonl")) for x in f.read_text().splitlines()]
    adm = [x for x in led if "fits" in x]
    weights_put = [x for x in rlog if x["op"] == "put" and x.get("bytes_written", 0) > LFS_MIN]
    under = [x for x in rlog if x.get("ledger_added_bytes") is not None
             and x["relay_added_bytes"] > x["ledger_added_bytes"]]
    units = {}
    for arm in ARMS:
        ev = tmp / "out" / arm / unit_name(arm)
        recs = json.loads((ev / "savepoints.json").read_text()) if (ev / "savepoints.json").is_file() else []
        fin = json.loads((ev / "final.json").read_text()) if (ev / "final.json").is_file() else {}
        logs = {p.name: json.loads(p.read_text()) for p in sorted(tmp.glob(f"unit.{arm}.*.json"))}
        durable = [r["step"] for r in recs if r.get("verified") and (r.get("handoff") or {}).get("verified")]
        alerts = [json.loads(x)["marker"] for x in (ev / "relay_alerts.jsonl").read_text().splitlines()] \
            if (ev / "relay_alerts.jsonl").is_file() else []
        markers = [x.split("MARKER:", 1)[1] for x in (ev / "markers.log").read_text().splitlines()] \
            if (ev / "markers.log").is_file() else []
        recovery = [{"tag": r.get("tag"), **{k: s.get(k) for k in ("state", "outcome", "why")}}
                    for r in recs for s in r.get("reconciled") or []]
        recovery += [{"tag": "final", **{k: s.get(k) for k in ("state", "outcome", "why")}}
                     for s in fin.get("reconciled") or []]
        units[arm] = {
            "process": {"returncode_or_exit": died.get(arm, 0)},
            "last_durable_step": max(durable, default=0),
            "durable_steps_seen": sorted(set(durable)),
            "save_points_on_relay_now": sorted(r["step"] for r in recs if r.get("verified")
                                               and not (r.get("removed") or {}).get("verified_absent")),
            "uncertain_left": [r["tag"] for r in recs if not r.get("verified") and not r.get("refused")
                               and not (r.get("removed") or {}).get("verified_absent")],
            "final": {"verified": bool(fin.get("verified")), "handed_off": bool((fin.get("handoff") or {}).get("verified")),
                      "outcome": {k: v.get("final") for k, v in logs.items()}},
            "final_waits": {k: len(((v.get("final_row") or {}).get("final_room_waits") or [])) for k, v in logs.items()},
            "deferrals": len((ev / "relay_deferrals.jsonl").read_text().splitlines())
            if (ev / "relay_deferrals.jsonl").is_file() else 0,
            "alerts": alerts, "relay_markers": [m for m in markers if m.startswith("RELAY_")],
            "recovery": recovery,
            "restored": next((v.get("restored") for v in logs.values() if v.get("restored")), None)}
    return {"scenario": name, "description": desc, "order": order, "seconds": seconds,
            "capacity": cap, "faults_fired": st.get("fired"),
            "ledger": {"admissions": len(adm), "refusals": sum(1 for x in adm if not x["fits"]),
                       "peak_admitted_after_bytes": max((x["after_bytes"] for x in adm if x["fits"]), default=0),
                       "peak_counted_bytes": max((x.get("ledger_added_bytes", 0) for x in rlog), default=0),
                       #: the review base asked every upload's full bytes (it had no ``asked_bytes``)
                       #: every admission, and the first ten refusals (their count is ``refusals``)
                       "decisions": [{**{k: x.get(k) for k in ("who", "what", "bytes", "added_bytes", "fits")},
                                      "asked_bytes": x.get("asked_bytes", x.get("bytes"))}
                                     for x in [y for y in adm if y["fits"]] + [y for y in adm if not y["fits"]][:10]]},
            "relay": {"peak_added_bytes": int(st["peak_bytes"]) - int(st["start_bytes"] or 0),
                      "weight_uploads": len(weights_put),
                      "weight_bytes_written": sum(x["bytes_written"] for x in weights_put),
                      "removals": sum(1 for x in rlog if x["op"] == "remove" and "fault" not in x),
                      "failed_removals": sum(1 for x in rlog if x["op"] == "remove" and x.get("fault")),
                      "probes": sum(1 for x in rlog if x["op"] == "probe"),
                      "verifies": sum(1 for x in rlog if x["op"] == "verify")},
            "consistency": {"ledger_never_under_relay": not under, "under": under[:3],
                            "relay_peak_within_capacity": int(st["peak_bytes"]) - int(st["start_bytes"] or 0)
                            <= cap["capacity_bytes"]},
            "units": units, "takeover": takeover}


def verdict(r: dict) -> tuple[bool, list[str]]:
    """The scenario's acceptance (section 5's table), from what the processes left."""
    u = r["units"]
    bad = []
    if not r["consistency"]["ledger_never_under_relay"]:
        bad.append("the ledger counted less than the relay held")
    if not r["consistency"]["relay_peak_within_capacity"] and r["scenario"] != "capacity_too_small":
        bad.append("the relay held more than the capacity")
    name = r["scenario"]
    if name == "capacity_too_small":
        if r["ledger"]["refusals"] == 0:
            bad.append("nothing was refused")
        if not any(m.startswith(("RELAY_DEFERRED", "RELAY_ROTATION_STALLED", "RELAY_NO_ROOM")) for x in u.values()
                   for m in x["relay_markers"] + x["alerts"]):
            bad.append("no alert")
        if not r["consistency"]["relay_peak_within_capacity"]:
            bad.append("the relay held more than the capacity")
        return not bad, bad
    for arm, x in u.items():
        if name == "resume_8832_first_handoff_fails" and arm == r["first_arm"]:
            #: its final uploaded and verified, never published in this session: its last save point stays
            if not x["final"]["verified"] or x["final"]["handed_off"] or 8832 not in x["save_points_on_relay_now"]:
                bad.append(f"{arm}: the final whose handoff failed did not keep its last save point")
            continue
        if name == "process_exits_mid_upload" and arm == ARMS[0]:
            if not r["takeover"] or r["takeover"]["returncode"] != 0:
                bad.append("the takeover did not finish")
            if not x["final"]["verified"] or not x["final"]["handed_off"]:
                bad.append(f"{arm}: no durable final after the takeover")
            continue
        if not x["final"]["verified"] or not x["final"]["handed_off"]:
            bad.append(f"{arm}: its final is not durable ({x['final']['outcome']})")
        if x["uncertain_left"]:
            bad.append(f"{arm}: uncertain objects left {x['uncertain_left']}")
    if "resume" not in name and not name.startswith("capacity"):
        for arm, x in u.items():
            if 8832 not in x["durable_steps_seen"] and not (name == "process_exits_mid_upload" and arm == ARMS[0]):
                bad.append(f"{arm}: step 8,832 never became durable (last {x['last_durable_step']})")
    if name in ("same_save_point_retried", "response_lost_after_full_upload", "timeout_after_partial",
                "verify_failed_after_full_upload"):
        asks = [d["asked_bytes"] for d in r["ledger"]["decisions"] if d["who"] == unit_name(ARMS[0])
                and d["what"] == "save point step_002208" and d["fits"]]
        if not asks or asks[0] <= 0 or any(x != 0 for x in asks[1:]):
            bad.append(f"the same save point was priced again on a retry: {asks}")
    return not bad, bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    u = sub.add_parser("unit")
    u.add_argument("--code-root", required=True)
    u.add_argument("--spec", required=True)
    u.add_argument("--arm", required=True)
    u.add_argument("--attempt", required=True)
    u.add_argument("--log", required=True)
    u.add_argument("--pod-suffix", default="")
    u.add_argument("--takeover", action="store_true")
    ap.add_argument("--code-root", default=str(HERE.parents[4]))
    ap.add_argument("--scenario", action="append", default=None)
    ap.add_argument("--orders", default="RU", help="comma list of RU, UR, free (SWAPPED scenarios get all three)")
    ap.add_argument("--counterexamples", action="store_true", help="only the review's P1 counterexamples")
    ap.add_argument("--out", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--review-base", default=None, help="a worktree of the review base: write the combined record")
    a = ap.parse_args(argv)
    if a.cmd == "unit":
        return unit_main(a)
    if a.review_base:
        return combined(a)
    code = Path(a.code_root).resolve()
    setup(code)
    names = a.scenario or (COUNTEREXAMPLES if a.counterexamples else list(SCENARIOS))
    work = Path(a.work) if a.work else Path(tempfile.mkdtemp(prefix="fl_relay_rehearsal_"))
    results = []
    for n in names:
        orders = ["RU", "UR", "free"] if (n in SWAPPED and not a.counterexamples) else a.orders.split(",")
        if SCENARIOS[n][1].get("order") == "free":
            orders = ["free"]
        for o in orders:
            r = run_scenario(code, n, o, work)
            ok, why = verdict(r)
            r["accepted"], r["problems"] = ok, why
            results.append(r)
            print(f"{n:45s} {o:5s} accepted={ok} {why[:2]}", flush=True)
    doc = {"schema": "aadistill.stage1.depth_recurrence.fl_relay_rehearsal/v1", **tree_state(code),
           "generated_utc": utc(), "scenarios": results,
           "summary": {"runs": len(results), "accepted": sum(r["accepted"] for r in results)}}
    if a.out:
        Path(a.out).write_text(json.dumps(doc, indent=1, default=str) + "\n")
    if not a.work:
        shutil.rmtree(work, ignore_errors=True)
    return 0


def tree_state(code: Path) -> dict:
    """The tree a run used: its HEAD and whether its code differed from HEAD (``code_dirty``: changed files under
    ``scripts/`` or ``src/``)."""
    head = subprocess.run(["git", "-C", str(code), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(code), "status", "--porcelain", "--", "scripts", "src"],
                           capture_output=True, text=True).stdout.strip().splitlines()
    return {"code_root": str(code), "code_head": head, "code_dirty": dirty}


def combined(a) -> int:
    """Every scenario on this tree, the review's counterexamples (both arm orders) on the review base, one record."""
    out = Path(a.out) if a.out else None
    work = Path(a.work) if a.work else Path(tempfile.mkdtemp(prefix="fl_relay_rehearsal_"))
    docs = {}
    for label, root, extra in (("review_base", Path(a.review_base).resolve(), ["--counterexamples", "--orders", "RU,UR"]),
                               ("fixed", HERE.parents[4], [])):
        part = work / f"{label}.json"
        subprocess.run([sys.executable, str(HERE), "--code-root", str(root), "--work", str(work / label),
                        "--out", str(part), *extra], check=True)
        docs[label] = json.loads(part.read_text())
    rows = []
    for name in COUNTEREXAMPLES:
        for order in ("RU", "UR"):
            pair = {k: next((r for r in docs[k]["scenarios"] if r["scenario"] == name and r["order"] == order), None)
                    for k in docs}
            rows.append({"scenario": name, "order": order, **{k: None if r is None else {
                "accepted": r["accepted"], "capacity_bytes": r["capacity"]["capacity_bytes"],
                "ledger_peak_bytes": r["ledger"]["peak_counted_bytes"], "relay_peak_added_bytes":
                r["relay"]["peak_added_bytes"], "weight_uploads": r["relay"]["weight_uploads"],
                "refusals": r["ledger"]["refusals"],
                "last_durable_step": {x: u["last_durable_step"] for x, u in r["units"].items()},
                "final": {x: ("durable" if u["final"]["verified"] and u["final"]["handed_off"] else
                              "verified, not published (its last save point kept)" if u["final"]["verified"] else
                              next(iter(u["final"]["outcome"].values()), None)) for x, u in r["units"].items()}}
                for k, r in pair.items()}})
    doc = {"schema": "aadistill.stage1.depth_recurrence.fl_relay_rehearsal/v1", "generated_utc": utc(),
           "what": __doc__.split("\n")[0],
           "real": ["SavepointMirror", "secure_final and the trained unit's relay upkeep", "RelayLedger",
                    "the relay lock file", "the capacity derivation (training_relay_need / pair_relay_need)",
                    "two independent unit processes", "settle_unit (the coordinator)"],
           "doubles": ["the GPU and the trainer (sparse save points and finals of V3-MSE-R's sealed sizes, keep_last 1)",
                       "the relay (RelayDouble: paths, LFS objects, pointers, injected faults)",
                       "content hashes (a stand-in over path, size and modification time)"],
           "before_after": rows, "fixed": docs["fixed"], "review_base": docs["review_base"]}
    if out:
        out.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    if not a.work:
        shutil.rmtree(work, ignore_errors=True)
    print(json.dumps({"fixed": docs["fixed"]["summary"], "review_base": docs["review_base"]["summary"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
