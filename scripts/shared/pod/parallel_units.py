"""Several training units on one pod at once (maintainer brief 2026-12-14): a synchronized start and one relay lock.

Generic: nothing here names an experiment, an arm or a GPU. Both pieces live on the pod's own filesystem, so they
need no network and hold only while the pod does.

* **Barrier** (`Barrier`): a unit ``arrive``\\s when it is READY to take its first optimizer step (its init, plan, data,
  teacher, GPU and engine check done) and waits; the coordinating parent (`coordinate`) RELEASES every unit at once when
  all have arrived, or ABORTS every one when a unit ended before arriving or when the last one has not arrived within
  ``timeout_s`` of the first -- so no unit trains while another one is still being set up, and none waits without
  bound. Every arrival, the release or the abort and its reason are written as files and returned as records.
* **Relay lock** (`relay_lock`): one exclusive ``flock`` on a pod-wide file (``AADISTILL_RELAY_LOCK``) around each
  relay mutation sequence (a save point's upload, verifying download, handoff and the previous one's removal; a
  final's put): units sharing one relay never rotate at the same time, so at most one transient save point exists, and
  never two history rewrites interleave. Without the variable it does nothing (every single-unit session as before).
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import time
from pathlib import Path

LOCK_ENV = "AADISTILL_RELAY_LOCK"
SCHEMA = "aadistill.parallel_units.barrier/v1"


def _utc(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if t is None else t))


def _write(p: Path, doc: dict) -> None:
    tmp = p.with_name("." + p.name + ".partial")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    tmp.replace(p)


class Barrier:
    """One pod-local start barrier in directory ``root`` for ``parties`` (names); ``clock`` / ``sleep`` injectable."""

    def __init__(self, root: Path, parties, *, clock=time.time, sleep=time.sleep):
        self.root, self.parties = Path(root), tuple(parties)
        if len(set(self.parties)) != len(self.parties) or not self.parties:
            raise ValueError(f"the parties {self.parties} are not distinct names")
        self.clock, self.sleep = clock, sleep
        self.root.mkdir(parents=True, exist_ok=True)

    def ready_path(self, party: str) -> Path:
        return self.root / f"ready.{party}.json"

    @property
    def release_path(self) -> Path:
        return self.root / "release.json"

    @property
    def abort_path(self) -> Path:
        return self.root / "abort.json"

    def ready(self) -> dict:
        out = {}
        for p in self.parties:
            f = self.ready_path(p)
            if f.is_file():
                out[p] = json.loads(f.read_text())
        return out

    def arrive(self, party: str, *, timeout_s: float, poll_s: float = 2.0, detail: dict | None = None) -> dict:
        """The unit ``party`` is READY: record it, then wait for the release or the abort (or ``timeout_s``, in case
        the coordinator is gone). Returns the unit's record: ``released`` True only on a release."""
        if party not in self.parties:
            raise ValueError(f"{party!r} is not one of the parties {self.parties}")
        t0 = self.clock()
        _write(self.ready_path(party), {"schema": SCHEMA, "party": party, "ready_utc": _utc(t0), "ready_epoch": t0,
                                         **({"detail": detail} if detail else {})})
        while True:
            if self.abort_path.is_file():
                a = json.loads(self.abort_path.read_text())
                return {"party": party, "ready_utc": _utc(t0), "released": False, "why": a.get("why"),
                        "abort_utc": a.get("utc"), "waited_seconds": round(self.clock() - t0, 1)}
            if self.release_path.is_file():
                r = json.loads(self.release_path.read_text())
                now = self.clock()
                return {"party": party, "ready_utc": _utc(t0), "released": True, "release_utc": r.get("utc"),
                        "released_seen_utc": _utc(now), "waited_seconds": round(now - t0, 1),
                        "ready": r.get("ready")}
            if self.clock() - t0 > timeout_s:
                return {"party": party, "ready_utc": _utc(t0), "released": False,
                        "why": f"no release or abort within {timeout_s:.0f} s of READY (the coordinator is gone)",
                        "waited_seconds": round(self.clock() - t0, 1)}
            self.sleep(poll_s)

    def coordinate(self, alive, *, timeout_s: float, poll_s: float = 2.0, give_up_s: float | None = None) -> dict:
        """The parent: release every party once all are READY; abort them all when one ends before READY
        (``alive(party) -> bool``), when the last has not arrived ``timeout_s`` after the first, or when none has
        arrived within ``give_up_s`` (default: no bound before the first arrival beyond the caller's own)."""
        t0 = self.clock()
        first = None
        while True:
            rd = self.ready()
            if rd and first is None:
                first = min(float(x["ready_epoch"]) for x in rd.values())
            if len(rd) == len(self.parties):
                now = self.clock()
                doc = {"schema": SCHEMA, "utc": _utc(now), "epoch": now, "released": True,
                       "ready": {p: rd[p]["ready_utc"] for p in self.parties},
                       "spread_seconds": round(max(float(x["ready_epoch"]) for x in rd.values()) - first, 1)}
                _write(self.release_path, doc)
                return doc
            dead = [p for p in self.parties if p not in rd and not alive(p)]
            why = None
            if dead:
                why = f"{', '.join(dead)} ended before READY"
            elif first is not None and self.clock() - first > timeout_s:
                why = (f"{', '.join(p for p in self.parties if p not in rd)} not READY within {timeout_s:.0f} s of "
                       f"the first arrival")
            elif give_up_s is not None and first is None and self.clock() - t0 > give_up_s:
                why = f"no party READY within {give_up_s:.0f} s"
            if why:
                now = self.clock()
                doc = {"schema": SCHEMA, "utc": _utc(now), "epoch": now, "released": False, "why": why,
                       "ready": {p: x["ready_utc"] for p, x in rd.items()}}
                _write(self.abort_path, doc)
                return doc
            self.sleep(poll_s)


@contextlib.contextmanager
def relay_lock(path: str | os.PathLike | None = None, *, timing: dict | None = None):
    """Hold the pod-wide relay lock (``path``, else ``$AADISTILL_RELAY_LOCK``); a no-op without either. ``timing``
    (optional) receives the seconds waited and held."""
    p = path or os.environ.get(LOCK_ENV)
    if not p:
        yield
        return
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(p, "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        t1 = time.time()
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            if timing is not None:
                timing.update(waited_seconds=round(t1 - t0, 1), held_seconds=round(time.time() - t1, 1))
