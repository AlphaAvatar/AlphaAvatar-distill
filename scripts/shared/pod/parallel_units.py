"""Several training units on one pod at once (maintainer brief 2026-12-14; review 2026-12-15, P1-B1 / P1-B2): a
synchronized start, one relay lock and one byte ledger of what the units add to the relay.

Generic: nothing here names an experiment, an arm, a model or a GPU. Everything lives on the pod's own filesystem, so
it needs no network and holds only while the pod does.

* **Barrier** (`Barrier`): a unit ``arrive``\\s when it is READY to start its trainer, with the checks it passed
  (identity, engine check, init staged, data and teacher admitted, GPU binding, attempt, the training and budget
  window that is still feasible AFTER the longest wait the barrier allows, storage); the coordinating parent
  (`coordinate`) RELEASES every training unit at once only when, in one evaluation: every party has arrived (or
  declared it has nothing to train, `skip`) in THIS attempt, every READY passed its checks, every READY process is
  still alive, and the READY times lie within ``timeout_s`` of each other (equal to the bound is inside). It ABORTS all
  of them when a unit ends or fails its checks before the release, when the last has not arrived ``timeout_s`` after
  the first (or none arrives within ``first_ready_timeout_s``). A READY of another attempt is ignored and recorded;
  a unit takes only a release that names its own READY; a unit whose coordinator stops beating is never released.
  The coordinator's heartbeat, every arrival, the release or the abort and its reason are files and records.
* **Relay lock** (`relay_lock`): one exclusive ``flock`` on a pod-wide file (``AADISTILL_RELAY_LOCK``) around what
  must be ATOMIC across units: the ledger's admission and the intent it reserves (planned bytes and the object's
  identity, written before any byte moves), every state change of a record (in flight -> verified / uncertain), the
  handoff that publishes it, and every removal. Without the variable it does nothing. A caller with a deadline
  (``deadline``, an epoch) waits for the lock only until then (`RelayLockTimeout`): the lock is polled, never waited
  for in one blocking call, so a wait bound is a bound (maintainer review 2026-12-15, P2). The LONG part of a copy --
  the upload and its read-only verifying download -- runs with the lock given up (`LockHold.released`): one unit's
  hours-long transfer never holds another unit's rotation or evidence back (`logs/experiences/stage-1/pods/
  a-slow-host-starves-the-shared-relay-lock.md`). What protects
  it then is what was recorded under the lock: the reservation the ledger counts (an object in flight is uncertain,
  at its planned bytes), its identity, and a lease on its record that every cleanup honours
  (`teacher_parent_initialization.train_driver.lease_live`).
* **Relay ledger** (`RelayLedger`, ``AADISTILL_RELAY_LEDGER``): what the units of this session may ADD to the relay
  (``capacity_bytes``, the room the launch verified), counted in BYTES from every unit's own durable records -- held
  save points, save points whose removal is not confirmed, uploads in flight or failed (their planned bytes, until a
  removal confirms them absent), finals -- against the holding when the session started. A new upload is admitted
  only under the relay lock and only when it fits (`admit`); space is never allocated twice before a removal is
  confirmed. Because it is derived from the records the poll secures, a takeover recomputes it exactly.

  Every object is counted under its KEY (`object_key`: the unit's evidence directory, the kind, the tag or prefix and
  the IDENTITY of the bytes it was meant to hold, the sha256 of every file). A retry of an uncertain upload -- the same
  object, the same bytes, the same prefix -- is admitted for what it adds beyond what that key already holds, so the
  object is never priced twice (review 2026-12-15, P1-1: a retried save point asked for a second full save point and
  the rotation blocked for good). An earlier try of other bytes at the same tag that is not confirmed absent stays
  counted on its own.

  The tries of ONE object are folded oldest first (`objects_of`): a refused try moved nothing and never lowers what an
  earlier try may hold (review of 08e8f625, P1-B). An uncertain object counts its planned bytes in the usage and 0 in
  a baseline (`RelayLedger.register`): what the ledger counts as added is never less than what the relay gained.
  Bytes are counted as STORED, once per content (`physical`): checkpoints that share a file hold it once, and removing
  one of them frees only what no other record still names (review of a77acf57, P1).
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

LOCK_ENV = "AADISTILL_RELAY_LOCK"
LEDGER_ENV = "AADISTILL_RELAY_LEDGER"
SCHEMA = "aadistill.parallel_units.barrier/v2"
LEDGER_SCHEMA = "aadistill.parallel_units.relay_ledger/v1"


def _utc(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if t is None else t))


def _write(p: Path, doc: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name("." + p.name + f".{os.getpid()}.partial")
    tmp.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    tmp.replace(p)


def _read(p: Path) -> dict | None:
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def checks_ok(checks: dict) -> tuple[bool, list[str]]:
    """``{name: {"ok": bool, ...}}`` -> (all passed, the names that did not)."""
    bad = sorted(k for k, v in (checks or {}).items() if not (isinstance(v, dict) and v.get("ok") is True))
    return (bool(checks) and not bad), bad


class Barrier:
    """One pod-local start barrier in directory ``root`` for ``parties`` (names) of ``attempt``; ``clock`` / ``sleep``
    injectable."""

    def __init__(self, root: Path, parties, *, attempt: str, clock=time.time, sleep=time.sleep):
        self.root, self.parties, self.attempt = Path(root), tuple(parties), str(attempt)
        if len(set(self.parties)) != len(self.parties) or not self.parties:
            raise ValueError(f"the parties {self.parties} are not distinct names")
        if not self.attempt:
            raise ValueError("a barrier belongs to one attempt")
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

    @property
    def heartbeat_path(self) -> Path:
        return self.root / "coordinator.json"

    def _decision(self) -> tuple[str, dict] | None:
        for kind, p in (("abort", self.abort_path), ("release", self.release_path)):
            d = _read(p)
            if d is not None and d.get("attempt") == self.attempt:
                return kind, d
        return None

    def arrive(self, party: str, *, timeout_s: float, checks: dict, poll_s: float = 2.0, pid: int | None = None,
               heartbeat_stale_s: float = 180.0, detail: dict | None = None) -> dict:
        """The unit ``party`` is READY with ``checks``: record it, then wait for the release or the abort. Never
        released when its own checks failed, when the coordinator's heartbeat is older than ``heartbeat_stale_s``, or
        after ``timeout_s``. Returns the unit's record: ``released`` True only on a release naming THIS READY."""
        if party not in self.parties:
            raise ValueError(f"{party!r} is not one of the parties {self.parties}")
        ok, bad = checks_ok(checks)
        t0 = self.clock()
        _write(self.ready_path(party), {"schema": SCHEMA, "attempt": self.attempt, "party": party, "trains": True,
                                         "pid": pid if pid is not None else os.getpid(), "ready_utc": _utc(t0),
                                         "ready_epoch": t0, "checks": checks, "ok": ok, "failed": bad,
                                         **({"detail": detail} if detail else {})})
        base = {"party": party, "attempt": self.attempt, "ready_utc": _utc(t0), "ready_epoch": t0, "checks_ok": ok}
        while True:
            dec = self._decision()
            now = self.clock()
            if dec and dec[0] == "abort":
                return {**base, "released": False, "why": dec[1].get("why"), "abort_utc": dec[1].get("utc"),
                        "waited_seconds": round(now - t0, 1)}
            if dec and dec[0] == "release":
                r = dec[1]
                mine = (r.get("ready_epoch") or {}).get(party)
                if not ok or mine != t0:
                    return {**base, "released": False, "waited_seconds": round(now - t0, 1),
                            "why": "a release that does not name this READY" if ok else f"own checks failed: {bad}"}
                return {**base, "released": True, "release_utc": r.get("utc"), "release_epoch": r.get("epoch"),
                        "released_seen_utc": _utc(now), "waited_seconds": round(now - t0, 1),
                        "ready": r.get("ready"), "spread_seconds": r.get("spread_seconds")}
            hb = _read(self.heartbeat_path)
            if hb is not None and hb.get("attempt") == self.attempt and now - float(hb.get("epoch", 0)) > heartbeat_stale_s:
                return {**base, "released": False, "waited_seconds": round(now - t0, 1),
                        "why": f"the coordinator's heartbeat is {now - float(hb['epoch']):.0f} s old (it is gone)"}
            if now - t0 > timeout_s:
                return {**base, "released": False, "waited_seconds": round(now - t0, 1),
                        "why": f"no release or abort within {timeout_s:.0f} s of READY (the coordinator is gone)"}
            self.sleep(poll_s)

    def skip(self, party: str, *, why: str, pid: int | None = None) -> dict:
        """The unit ``party`` has nothing to train in this attempt (its final exists): the release does not wait for
        it, and it never starts a trainer."""
        doc = {"schema": SCHEMA, "attempt": self.attempt, "party": party, "trains": False, "why": why,
               "pid": pid if pid is not None else os.getpid(), "ready_utc": _utc(self.clock()),
               "ready_epoch": self.clock(), "ok": True}
        _write(self.ready_path(party), doc)
        return doc

    def arrivals(self) -> tuple[dict, list[dict]]:
        """(this attempt's READY records by party, the files of another attempt -- ignored)."""
        out, stale = {}, []
        for p in self.parties:
            d = _read(self.ready_path(p))
            if d is None:
                continue
            if d.get("attempt") != self.attempt or d.get("party") != p:
                stale.append({"party": p, "attempt": d.get("attempt"), "ready_utc": d.get("ready_utc")})
                continue
            out[p] = d
        return out, stale

    def coordinate(self, alive, *, timeout_s: float, first_ready_timeout_s: float, poll_s: float = 2.0) -> dict:
        """The parent: the release or the abort of every party (module docstring), decided on ONE reading of every
        party's READY and liveness (``alive(party) -> bool``); returns the decision record (also its file)."""
        t0 = self.clock()
        stale_seen: list[dict] = []
        while True:
            now = self.clock()
            _write(self.heartbeat_path, {"attempt": self.attempt, "epoch": now, "utc": _utc(now), "pid": os.getpid()})
            rd, stale = self.arrivals()
            for s in stale:
                if s not in stale_seen:
                    stale_seen.append(s)
            trainers = {p: x for p, x in rd.items() if x.get("trains", True)}
            why = None
            failed = {p: x.get("failed") for p, x in trainers.items() if not x.get("ok")}
            dead = [p for p in self.parties if not alive(p) and not (p in rd and not rd[p].get("trains", True))]
            epochs = {p: float(x["ready_epoch"]) for p, x in trainers.items()}
            spread = (max(epochs.values()) - min(epochs.values())) if epochs else 0.0
            first = min((float(x["ready_epoch"]) for x in rd.values()), default=None)
            if failed:
                why = f"READY with failed checks: {failed}"
            elif dead:
                why = f"{', '.join(dead)} ended before the release"
            elif spread > timeout_s:
                why = f"the READY times lie {spread:.1f} s apart, beyond {timeout_s:.0f} s"
            elif len(rd) < len(self.parties) and first is not None and now - first > timeout_s:
                why = (f"{', '.join(p for p in self.parties if p not in rd)} not READY within {timeout_s:.0f} s of "
                       f"the first arrival")
            elif first is None and now - t0 > first_ready_timeout_s:
                why = f"no party READY within {first_ready_timeout_s:.0f} s"
            base = {"schema": SCHEMA, "attempt": self.attempt, "utc": _utc(now), "epoch": now,
                    "ready": {p: x.get("ready_utc") for p, x in rd.items()},
                    "ready_epoch": {p: x.get("ready_epoch") for p, x in rd.items()},
                    "skipped": {p: x.get("why") for p, x in rd.items() if not x.get("trains", True)},
                    "spread_seconds": round(spread, 3), "timeout_s": timeout_s, "stale_ignored": stale_seen}
            if why:
                doc = {**base, "released": False, "why": why}
                _write(self.abort_path, doc)
                return doc
            if len(rd) == len(self.parties):
                doc = {**base, "released": True, "trainers": sorted(trainers)}
                _write(self.release_path, doc)
                return doc
            self.sleep(poll_s)


class RelayLockTimeout(TimeoutError):
    """The relay lock was not acquired before the caller's deadline (another unit's relay sequence held it)."""


def _acquire_bounded(fh, *, deadline: float | None, clock, stop, poll_s: float) -> bool:
    """Take the exclusive flock on ``fh`` as a BLOCKING waiter (woken the moment the holder releases, as a plain
    ``flock`` is: a polling waiter can starve behind a holder that takes the lock again at once), but give up at
    ``deadline`` (an epoch of ``clock``) or when ``stop()``. The blocking call runs in a helper thread; when the wait is
    given up, the helper releases the lock the instant it gets it and closes ``fh`` (it then owns the file). Returns
    True when this caller holds the lock."""
    import threading
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)        #: free now: taken at once, whatever the bound
        return True
    except BlockingIOError:
        pass
    gate, got = threading.Lock(), threading.Event()
    state = {"acquired": False, "cancelled": False}

    def take():
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        with gate:
            if state["cancelled"]:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                fh.close()
                return
            state["acquired"] = True
        got.set()
    threading.Thread(target=take, daemon=True, name="relay-lock-wait").start()
    while True:
        left = None if deadline is None else deadline - clock()
        if got.wait(timeout=poll_s if left is None else max(0.0, min(poll_s, left))):
            return True
        if (left is not None and deadline - clock() <= 0) or (stop is not None and stop()):
            with gate:
                if state["acquired"]:
                    return True
                state["cancelled"] = True
            return False


class LockHold:
    """The relay lock as its holder holds it (what `relay_lock` yields). `released` gives it up around a long
    transfer and takes it back, blocking, before the holder goes on: what follows (the record's state change, the
    handoff, a removal) is again under the lock. ``released_seconds`` / ``reacquire_wait_seconds`` add up. Without a
    lock file (a single unit) it does nothing."""

    def __init__(self, fh=None, timing: dict | None = None):
        self.fh, self.timing = fh, timing
        self.released_seconds = self.reacquire_wait_seconds = 0.0

    @contextlib.contextmanager
    def released(self):
        if self.fh is None:
            yield
            return
        fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
        t0 = time.time()
        try:
            yield
        finally:
            t1 = time.time()
            fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX)
            self.released_seconds += t1 - t0
            self.reacquire_wait_seconds += time.time() - t1
            if self.timing is not None:
                self.timing.update(released_seconds=round(self.released_seconds, 1),
                                   reacquire_wait_seconds=round(self.reacquire_wait_seconds, 1))


def released(hold):
    """``hold.released`` (a `LockHold`), or a no-op for a holder that is not one (None, a test's own lock)."""
    return getattr(hold, "released", None) or contextlib.nullcontext


@contextlib.contextmanager
def relay_lock(path: str | os.PathLike | None = None, *, timing: dict | None = None, deadline: float | None = None,
               poll_s: float = 1.0, clock=time.time, sleep=time.sleep, stop=None):
    """Hold the pod-wide relay lock (``path``, else ``$AADISTILL_RELAY_LOCK``); a no-op without either. ``timing``
    (optional) receives the seconds waited (``waited_seconds``, set once the lock is held) and held. ``deadline`` (an
    epoch of ``clock``): the wait ends there with `RelayLockTimeout` -- never later than one ``poll_s`` past it; ``stop``
    (optional, ``() -> bool``) ends it the same way (a watcher that was told to stop). The waiter is a blocking one
    either way (`_acquire_bounded`), so it is woken the moment the lock is released. Without a deadline and a stop the
    wait is unbounded (each holder bounds its own sequence). ``sleep`` is kept for callers that pass it. Yields a
    `LockHold`: its ``released()`` gives the lock up around a long transfer."""
    p = path or os.environ.get(LOCK_ENV)
    if not p:
        yield LockHold(None, timing)
        return
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fh = open(p, "a+")
    if deadline is None and stop is None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    elif not _acquire_bounded(fh, deadline=deadline, clock=clock, stop=stop, poll_s=poll_s):
        if timing is not None:
            timing.update(waited_seconds=round(time.time() - t0, 1), acquired=False)
        raise RelayLockTimeout(f"the relay lock {p} was not free "
                               f"{'by the deadline' if deadline is not None else 'before the wait was stopped'} "
                               f"({time.time() - t0:.1f} s waited)")
    t1 = time.time()
    if timing is not None:
        timing.update(waited_seconds=round(t1 - t0, 1), acquired=True)
    try:
        yield LockHold(fh, timing)
    finally:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()
        if timing is not None:
            timing.update(held_seconds=round(time.time() - t1, 1))


# ---- the relay ledger ------------------------------------------------------------------------------------------------

def record_bytes(r: dict) -> int:
    """A relay record's bytes: its files' sizes as put, else the bytes planned before the upload began."""
    b = r.get("bytes")
    if isinstance(b, dict) and b:
        return int(sum(int(v) for v in b.values()))
    return int(r.get("planned_bytes") or 0)


def object_state(r: dict) -> str:
    """``removed`` (the relay confirmed it absent) | ``held`` (verified; a removal not confirmed keeps it held) |
    ``refused`` (refused before any byte moved) | ``uncertain`` (an upload in flight when its process ended, or one that
    failed after bytes may have moved: counted at its planned bytes until a removal confirms it absent, or a verifying
    download makes it ``held``)."""
    if (r.get("removed") or {}).get("verified_absent") is True:
        return "removed"
    if r.get("verified") is True:
        return "held"
    if r.get("refused") and not r.get("uploaded"):
        return "refused"
    return "uncertain"


def identity(r: dict) -> str:
    """The identity of the bytes a record holds or meant to hold: the sha256 of its files' sha256s (``files_sha256``,
    which an intent carries from before its upload), or ``unknown`` (a record that never named them)."""
    f = r.get("files_sha256")
    if not isinstance(f, dict) or not f:
        return "unknown"
    return hashlib.sha256(json.dumps(f, sort_keys=True).encode()).hexdigest()[:24]


def object_key(unit_dir, kind: str, tag_or_prefix: str, ident: str) -> str:
    """One relay object of one unit: its evidence directory (resolved), ``savepoint`` / ``final``, its tag (a save
    point) or prefix (a final), and its bytes' `identity`."""
    return f"{os.path.realpath(str(unit_dir))}|{kind}|{tag_or_prefix}|{ident}"


def _flat(r: dict) -> list[dict]:
    """Every try of ``r``'s tag or final, oldest first: its earlier tries (``earlier_tries``, nested ones flattened)
    then ``r`` itself."""
    out = []
    for e in r.get("earlier_tries") or []:
        if isinstance(e, dict):
            out += _flat(e)
    out.append(r)
    return out


def _fold(tries: list[dict]) -> str:
    """The state of ONE object (one identity's bytes at one place) over its tries, oldest first: a try that was
    ``refused`` moved no byte and changes nothing -- it never settles what an earlier try may have left (review of
    08e8f625, P1-B: a partial upload, then a retry the quota refused, was counted 0 while the relay held its bytes);
    ``removed`` confirmed absent; ``held`` verified (a later uncertain try of the same bytes leaves it held);
    ``uncertain`` otherwise. ``refused`` only when every try was."""
    st = None
    for t in tries:
        s = object_state(t)
        if s == "removed":
            st = "removed"
        elif s == "held":
            st = "held"
        elif s == "uncertain":
            st = "held" if st == "held" else "uncertain"
        elif st is None:
            st = "refused"
    return st or "refused"


def objects_of(r: dict) -> list[tuple[dict, str, int]]:
    """One entry per relay object the tries of ``r`` may hold: (its latest try, its state over every try of it
    (`_fold`), the bytes it counts: its size while held or uncertain, else 0). Tries of the same bytes (`identity`)
    are one object; a try of other bytes is another, counted on its own until it is confirmed absent."""
    groups: dict[str, list[dict]] = {}
    for i, t in enumerate(_flat(r)):
        k = identity(t)
        groups.setdefault(k if k != "unknown" else f"unknown#{i}", []).append(t)
    out = []
    for ts in groups.values():
        st = _fold(ts)
        out.append((ts[-1], st, 0 if st in ("refused", "removed") else max(record_bytes(t) for t in ts)))
    return out


def merged_state(r: dict) -> str:
    """The state of the object ``r`` itself names (its identity), over every try of it (`_fold`)."""
    me = identity(r)
    if me == "unknown":
        return object_state(r)
    return _fold([t for t in _flat(r) if identity(t) == me])


def physical(t: dict, key: str, n: int) -> dict[str, int]:
    """The stored objects one counted try stands for: each file by the sha256 of its content (``files_sha256``, with
    its size from ``bytes``) -- the hub keeps one LFS object per sha256, and git one blob per content, whatever paths
    name them -- or, for a record that never named its files, the object itself (``key``) at ``n`` bytes. A file the
    relay was READ not to hold (``relay_incomplete.missing``: `train_driver.published_check` on a record the evidence
    called whole) is not stored and not counted (review of 649a0034)."""
    files, sizes = t.get("files_sha256") or {}, t.get("bytes") or {}
    if not isinstance(sizes, dict) or not sizes:
        return {key: int(n)}
    gone = set((t.get("relay_incomplete") or {}).get("missing") or ())
    return {(f"sha256:{files[k]}" if files.get(k) else f"{key}|{k}"): int(v) for k, v in sizes.items()
            if k not in gone}


def occupancy(roots, *, lower: bool = False) -> dict:
    """Every relay object the units under ``roots`` hold, from their own records (``*/savepoints.json``,
    ``*/final.json``): one entry per object (`object_key`: a re-upload of the same bytes to a tag goes to the same
    objects), its state over every try of it (`objects_of`); an earlier try of other bytes still counted on its own.

    ``bytes`` counts what is STORED, once: the union of every counted object's files by content (`physical`). Two
    checkpoints that share a file (one LFS object, one blob) hold it once on the relay, and deleting one of them frees
    only what no other path still names (`relay.remove` keeps a shared object): the ledger never credits a removal with
    bytes the relay still holds (review of a77acf57, P1). ``items`` stay per object (what each holds, for its key).

    An UNCERTAIN object holds somewhere between nothing and its planned bytes. By default it counts its planned bytes
    (the most it can hold: what a session may still add must never be under-counted); ``lower`` counts it 0 (the least
    it can hold) -- the bound a session's BASELINE takes (`RelayLedger.register`), so that what the ledger counts as
    added since the start is never less than what the relay really gained, whatever the object turns out to hold.

    A final set aside because the relay holds it incomplete (``final_incomplete_*.json``, `single_operator_budget.
    train_driver.settle_incomplete_final`) is still on the relay, never deleted: it is counted like ``final.json``.
    ``by_key``: each counted object's stored files (what `RelayLedger.rebase` compares)."""
    seen: dict[str, dict] = {}

    def count(unit_dir: Path, kind: str, ref: str, what: str, t: dict, st: str, n: int) -> None:
        key = object_key(unit_dir, kind, ref, identity(t))
        if lower and st == "uncertain":
            n = 0
        prev = seen.get(key)
        if prev is not None and prev["state"] == "removed":
            return
        if st == "removed" or prev is None or n > prev["bytes"]:
            seen[key] = {"unit": unit_dir.name, "what": what, "state": st, "bytes": n, "key": key,
                         "_objects": physical(t, key, n) if n > 0 else {}}
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for sp in sorted(root.rglob("savepoints.json")):
            recs = _read(sp) or []
            for r in recs if isinstance(recs, list) else []:
                for t, st, n in objects_of(r):
                    count(sp.parent, "savepoint", str(t.get("tag", r.get("tag"))), f"save point {r.get('tag')}", t,
                          st, n)
        for f in sorted([*root.rglob("final.json"), *root.rglob("final_incomplete_*.json")]):
            r = _read(f) or {}
            for t, st, n in objects_of(r):
                count(f.parent, "final", str(t.get("prefix")), "final" if f.name == "final.json" else f.stem, t, st, n)
    stored: dict[str, int] = {}
    by_key: dict[str, dict[str, int]] = {}
    for x in seen.values():
        objs = x.pop("_objects")
        if x["bytes"] > 0:
            by_key[x["key"]] = dict(objs)
        for k, v in objs.items():
            stored[k] = max(stored.get(k, 0), v)
    items = sorted(seen.values(), key=lambda x: (x["unit"], x["what"], x["key"]))
    return {"bytes": sum(stored.values()), "logical_bytes": sum(x["bytes"] for x in items), "stored": stored,
            "items": [x for x in items if x["bytes"] > 0], "by_key": by_key}


class RelayLedger:
    """The session's relay allowance (module docstring): ``path`` holds ``capacity_bytes``, the evidence ``roots`` of
    every unit and the holding at the start (``baseline_bytes``); ``log`` beside it every admission decision."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        doc = _read(self.path)
        if not doc or doc.get("schema") != LEDGER_SCHEMA:
            raise ValueError(f"{self.path} is not a relay ledger")
        self.doc = doc

    @classmethod
    def create(cls, path, *, capacity_bytes: int, roots, basis: str = "", register: bool = False,
               object_allowance_bytes: int = 0) -> "RelayLedger":
        """The ledger of a session starting now. Each root's baseline -- what its records already hold, objects the
        relay's measured headroom already excludes -- is registered by its unit after its takeover (`register`), or
        here with ``register``; nothing is admitted before every root has one."""
        roots = [str(Path(r)) for r in roots]
        _write(Path(path), {"schema": LEDGER_SCHEMA, "created_utc": _utc(), "capacity_bytes": int(capacity_bytes),
                            "roots": roots, "baselines": {}, "basis": basis,
                            "object_allowance_bytes": int(object_allowance_bytes)})
        led = cls(path)
        if register:
            for r in roots:
                led.register(r)
        return led

    def _reload(self) -> None:
        self.doc = _read(self.path) or self.doc

    def register(self, root) -> dict:
        """``root``'s baseline, from its records now (its unit's takeover done); call under the relay lock. Each object
        at the LEAST it can hold (`occupancy`'s ``lower``: an uncertain one counts 0), while the usage counts the most:
        the measured headroom the capacity came from already excludes what such an object really holds, so the ledger
        never counts less added than the relay gained -- an uncertain object that is cleaned frees nothing in the
        ledger, and one that is sent again counts its whole size (review of 08e8f625, P1-B)."""
        root = str(Path(root))
        if root not in self.doc["roots"]:
            raise ValueError(f"{root} is not one of the ledger's roots")
        self._reload()
        occ = occupancy([root], lower=True)
        upper = occupancy([root])
        self.doc["baselines"][root] = {"bytes": occ["bytes"], "items": occ["items"], "stored": occ["stored"],
                                       "by_key": occ["by_key"], "utc": _utc(),
                                       "uncertain_bytes_counted_from_the_start": upper["bytes"] - occ["bytes"],
                                       "rule": "each object at the least it can hold (uncertain: 0); every stored "
                                               "object once (shared files by content)"}
        _write(self.path, self.doc)
        return self.doc["baselines"][root]

    def rebase(self, root, *, why: str) -> dict | None:
        """``root``'s baseline after the relay was READ not to hold files its records called whole
        (``relay_incomplete``, `physical`): each object the baseline counted keeps only the stored files its record
        still counts (an object no longer counted -- removed since, its freed bytes credited -- keeps its baseline
        as it was); nothing added since the start enters it. So bytes the evidence claimed and the relay never held
        leave the baseline as they leave the usage, and a missing file sent later (a repair) counts as added (review
        of 649a0034). None before ``root`` registered (its baseline then reads the records as they are) or for a
        baseline without per-object files. Call under the relay lock."""
        root = str(Path(root))
        self._reload()
        b = self.doc["baselines"].get(root)
        if b is None or not isinstance(b.get("by_key"), dict):
            return None
        now = occupancy([root], lower=True)["by_key"]
        new = {k: ({c: min(int(v), now[k][c]) for c, v in m.items() if c in now[k]} if k in now else dict(m))
               for k, m in b["by_key"].items()}
        stored: dict[str, int] = {}
        for m in new.values():
            for c, v in m.items():
                stored[c] = max(stored.get(c, 0), int(v))
        before = int(b["bytes"])
        b.update(by_key=new, stored=stored, bytes=sum(stored.values()))
        b.setdefault("rebased", []).append({"utc": _utc(), "why": why, "bytes_before": before,
                                            "bytes_after": b["bytes"]})
        _write(self.path, self.doc)
        self.note("baseline_rebased", root=root, why=why, bytes_before=before, bytes_after=b["bytes"])
        return b["rebased"][-1]

    def bound(self, formula_bytes: int) -> int:
        """The most one object of ``formula_bytes`` may carry: its formula size + the session's per-object allowance
        (what the capacity was priced at); an object above it means the pricing is wrong and is reported."""
        return int(formula_bytes) + int(self.doc.get("object_allowance_bytes") or 0)

    @property
    def log_path(self) -> Path:
        return self.path.with_name(self.path.stem + ".log.jsonl")

    def usage(self) -> dict:
        """What the units hold now (every stored object once, across every root) less what they held at their
        baselines (likewise once): ``added_bytes``. A baseline written before stored objects were recorded counts its
        total as it was."""
        self._reload()
        occ = occupancy(self.doc["roots"])
        base_stored: dict[str, int] = {}
        base_flat, missing = 0, []
        for r in self.doc["roots"]:
            b = self.doc["baselines"].get(r)
            if b is None:
                missing.append(r)
            elif isinstance(b.get("stored"), dict):
                for k, v in b["stored"].items():
                    base_stored[k] = max(base_stored.get(k, 0), int(v))
            else:
                base_flat += int(b["bytes"])
        added = occ["bytes"] - sum(base_stored.values()) - base_flat
        return {"held_bytes": occ["bytes"], "added_bytes": added, "capacity_bytes": int(self.doc["capacity_bytes"]),
                "uncertain_bytes": sum(x["bytes"] for x in occ["items"] if x["state"] == "uncertain"),
                "items": occ["items"], "unregistered": missing}

    def would_fit(self, nbytes: int, *, key: str | None = None) -> dict:
        """What `admit` would answer now -- ``fits``, ``asked_bytes``, ``already_counted_bytes`` and the usage -- with
        nothing logged and nothing reserved: a caller that may WAIT for room (another unit's copy in flight) looks
        first, and asks (`admit`) once it would fit or it stops waiting."""
        u = self.usage()
        counted = sum(int(x["bytes"]) for x in u["items"] if key is not None and x.get("key") == key)
        ask = max(0, int(nbytes) - counted)
        return {"fits": not u["unregistered"] and u["added_bytes"] + ask <= u["capacity_bytes"], "asked_bytes": ask,
                "already_counted_bytes": counted, "usage": u}

    def admit(self, nbytes: int, *, who: str, what: str, key: str | None = None) -> dict:
        """Whether an object of ``nbytes`` fits the allowance now (call under the relay lock); logged either way.
        Refused while a root has no baseline (its unit has not taken over yet). ``key`` (`object_key`): the object
        this upload writes; what that key already holds (an uncertain earlier try of the SAME bytes at the same
        prefix) is credited, so only what the upload can add beyond it is asked (``asked_bytes``)."""
        w = self.would_fit(nbytes, key=key)
        u, counted, ask, fits = w["usage"], w["already_counted_bytes"], w["asked_bytes"], w["fits"]
        doc = {"utc": _utc(), "who": who, "what": what, "bytes": int(nbytes), "already_counted_bytes": counted,
               "asked_bytes": ask, "added_bytes": u["added_bytes"], "after_bytes": u["added_bytes"] + ask,
               "capacity_bytes": u["capacity_bytes"], "fits": fits, "unregistered": u["unregistered"],
               "uncertain_bytes": u["uncertain_bytes"],
               "held": [f"{x['unit']}: {x['what']} ({x['state']}, {x['bytes']})" for x in u["items"]]}
        with self.log_path.open("a") as fh:
            fh.write(json.dumps(doc, default=str) + "\n")
        return doc

    def note(self, event: str, **detail) -> dict:
        """One line in the ledger's log besides the admissions (a reconciliation, a cleanup, a recovery) with the
        usage after it: the log is the session's whole capacity history."""
        u = self.usage()
        doc = {"utc": _utc(), "event": event, **detail, "added_bytes": u["added_bytes"],
               "capacity_bytes": u["capacity_bytes"], "uncertain_bytes": u["uncertain_bytes"]}
        with self.log_path.open("a") as fh:
            fh.write(json.dumps(doc, default=str) + "\n")
        return doc


def ledger_from_env() -> RelayLedger | None:
    p = os.environ.get(LEDGER_ENV)
    return RelayLedger(p) if p else None


# ---- a unit's side of the start ---------------------------------------------------------------------------------------

def gpu_binding(expected: str | None, *, python: str | None = None, run=None) -> dict:
    """The GPU this process is bound to: ``CUDA_VISIBLE_DEVICES`` is exactly ``expected`` and a child process (so this
    one never holds a CUDA context the trainer would lose memory to) sees exactly one device."""
    import subprocess
    import sys
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    out = {"expected": expected, "cuda_visible_devices": vis}
    if expected is None:
        return {**out, "ok": False, "why": "no GPU assigned"}
    code = "import json,torch;n=torch.cuda.device_count();print(json.dumps({'count':n,'name':torch.cuda.get_device_name(0) if n else None}))"
    try:
        r = (run or subprocess.run)([python or sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
        seen = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as exc:  # noqa: BLE001
        return {**out, "ok": False, "why": f"{type(exc).__name__}: {str(exc)[:200]}"}
    return {**out, **seen, "ok": vis == str(expected) and seen.get("count") == 1}


class StartBarrier:
    """A unit's side of `Barrier` (one party, one attempt): `ready` arrives with the unit's checks merged with the
    driver's (``facts() -> {name: {"ok": ...}}``), the GPU binding and the relay ledger; `skip` declares the unit has
    nothing to train. ``allowance_s`` is the longest wait a release can follow READY by (the unit checks its training
    window after it)."""

    def __init__(self, barrier: Barrier, party: str, *, timeout_s: float, facts=None, gpu: str | None = None,
                 gpu_check=gpu_binding, poll_s: float = 2.0, root: str | os.PathLike | None = None):
        self.b, self.party, self.allowance_s = barrier, party, float(timeout_s)
        self.facts, self.gpu, self.gpu_check, self.poll_s = facts, gpu, gpu_check, poll_s
        self.root = None if root is None else str(Path(root))

    def driver_checks(self) -> dict:
        out = dict(self.facts() if self.facts else {})
        out["attempt"] = {"ok": bool(self.b.attempt), "attempt": self.b.attempt}
        out["gpu"] = self.gpu_check(self.gpu)
        try:
            led = ledger_from_env()
        except ValueError as exc:
            out["relay_ledger"] = {"ok": False, "why": str(exc)}
        else:
            if led is None:
                out["relay_ledger"] = {"ok": False, "why": f"no relay ledger (${LEDGER_ENV})"}
            else:
                #: this unit's own baseline registered and the allowance not exceeded; another unit registers its own
                #: after its takeover (nothing is admitted before every unit has)
                u = led.usage()
                mine = self.root is None or self.root not in u["unregistered"]
                out["relay_ledger"] = {"ok": mine and u["added_bytes"] <= u["capacity_bytes"],
                                       **{k: u[k] for k in ("held_bytes", "added_bytes", "capacity_bytes",
                                                            "unregistered")}}
        return out

    def ready(self, unit: str, checks: dict) -> dict:
        allc = {**self.driver_checks(), **checks}
        return {"unit": unit, "checks": allc, **self.b.arrive(self.party, timeout_s=self.allowance_s, checks=allc,
                                                              poll_s=self.poll_s, detail={"unit": unit})}

    def skip(self, unit: str, why: str) -> dict:
        return {"unit": unit, **self.b.skip(self.party, why=f"{unit}: {why}")}
