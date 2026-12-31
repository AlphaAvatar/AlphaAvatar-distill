"""One relay capacity shared by independent single-unit pods: a dev-box allocator, and the control of each pod's own
byte ledger (`shared.pod.parallel_units.RelayLedger`) that enforces it (maintainer brief 2026-12-31, third: three
independent pods train at once; only the limited storage operations are coordinated, never the training).

Generic: nothing here names an experiment, an arm, a model or a GPU.

**The invariant.** The allocator holds a fixed ``capacity_bytes`` (the relay's measured headroom when the round began,
less a margin) and per member (one unit, e.g. one candidate) a ``limit``: the bytes that unit may HOLD on the relay.
A member's limit is its ``base`` (room for ONE recoverable save point) plus, while it holds it, the one floating
``slot`` (room for the largest save point). At every change::

    sum(limit over members) + static_reserved_bytes <= capacity_bytes

and the slot has at most one holder, so ``sum(base) + slot + static <= capacity`` is checked when a member joins.

**Why the relay can never hold more.** Every byte a unit sends -- a save point, a final, the retry of an uncertain
upload (counted at its planned bytes until a removal confirms it absent) -- is admitted by ITS pod's ledger, under the
pod's relay lock, only while ``added <= ledger capacity``; the allocator sets that capacity to ``limit - baseline``
(``baseline``: what the unit held when its session began, the ledger's own registration). So a unit holds at most its
limit, and the relay at most ``capacity``, under ANY interleaving of uploads, stalls, lost pods, retries and coordinator
interruptions: the worst case is the capacity itself, not a sum of typical states. A final beside a save point, a
save point beside the held one, a retry beside an uncertain try -- every second object needs the slot, so two of them
never coexist (the review's case: one unit mid-swap while another puts its final -- the second waits for the slot).

**What changes a limit, and when it is safe.**

* grant (the slot to a member whose ledger refused an admission and is waiting): limits only grow; always safe.
* reclaim (the slot back from its holder): the holder's capacity is shrunk ON ITS POD, under its relay lock, and only
  if what it has added still fits the smaller capacity (`ctl_set` with ``if_added_le``): a unit that admitted an upload
  in the meantime keeps the slot. Only then is the slot free for another member.
* a member's pod unreachable, gone or its session ended: its limit is unchanged (its objects may still be on the
  relay) until a reading -- its pod's ledger, or its secured records -- shows it holds no more than its base.

Nothing is lost by an interrupted coordinator: its decisions are in the allocator file (written atomically under an
exclusive ``flock``) and each pod's ledger; a restarted coordinator reads both. Every decision is logged beside the
file (``<file>.log.jsonl``).
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shlex
import time
from pathlib import Path

SCHEMA = "aadistill.relay_allocator/v1"


class AllocatorError(RuntimeError):
    pass


def _utc(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def _write(p: Path, doc: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.partial")
    tmp.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    tmp.replace(p)


@contextlib.contextmanager
def locked(path: str | os.PathLike):
    """The allocator file's exclusive lock (a sibling ``.lock``) for one read-modify-write."""
    lp = Path(str(path) + ".lock")
    lp.parent.mkdir(parents=True, exist_ok=True)
    with open(lp, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def load(path) -> dict:
    doc = json.loads(Path(path).read_text())
    if doc.get("schema") != SCHEMA:
        raise AllocatorError(f"{path} is not a relay allocator")
    return doc


def limit_of(doc: dict, key: str) -> int:
    m = doc["members"][key]
    return int(m["base_bytes"]) + (int(doc["slot_bytes"]) if doc.get("slot_holder") == key else 0)


def invariant_problems(doc: dict) -> list[str]:
    total = sum(limit_of(doc, k) for k in doc["members"]) + int(doc["static_reserved_bytes"])
    worst = sum(int(m["base_bytes"]) for m in doc["members"].values()) + int(doc["slot_bytes"]) + \
        int(doc["static_reserved_bytes"])
    bad = []
    if total > int(doc["capacity_bytes"]):
        bad.append(f"the limits hold {total} B, the capacity is {doc['capacity_bytes']} B")
    if worst > int(doc["capacity_bytes"]):
        bad.append(f"every base, the slot and the reserve need {worst} B, the capacity is {doc['capacity_bytes']} B")
    if doc.get("slot_holder") not in (None, *doc["members"]):
        bad.append(f"the slot is held by {doc.get('slot_holder')!r}, not a member")
    return bad


def unheld_bytes(doc: dict, held: dict | None = None) -> int:
    """What the members may still add to the relay: each limit less what it holds (its last reading's effective
    holding, or ``held``), plus the slot while no one holds it (a grant adds it)."""
    held = held or {}
    out = sum(max(0, limit_of(doc, k) - int(held.get(k, ((m.get("reading") or {}).get("effective_held_bytes")) or 0)))
              for k, m in doc["members"].items())
    return out + (int(doc["slot_bytes"]) if doc.get("slot_holder") is None else 0)


def log(path, event: str, **detail) -> dict:
    row = {"utc": _utc(), "event": event, **detail}
    with open(str(path) + ".log.jsonl", "a") as fh:
        fh.write(json.dumps(row, default=str) + "\n")
    return row


def create(path, *, capacity_bytes: int, slot_bytes: int, static_reserved_bytes: int, bases: dict[str, int],
           basis: dict) -> dict:
    """A new allocator (refused if one exists, or if every base, the slot and the reserve do not fit)."""
    p = Path(path)
    with locked(p):
        if p.exists():
            raise AllocatorError(f"{p} exists: an allocator is never replaced")
        doc = {"schema": SCHEMA, "created_utc": _utc(), "capacity_bytes": int(capacity_bytes),
               "slot_bytes": int(slot_bytes), "static_reserved_bytes": int(static_reserved_bytes),
               "slot_holder": None, "slot_since": None, "basis": basis,
               "members": {k: {"base_bytes": int(v), "runs": [], "active_run": None, "waiting_since": None,
                               "reading": None} for k, v in bases.items()}}
        bad = invariant_problems(doc)
        if bad:
            raise AllocatorError("; ".join(bad))
        _write(p, doc)
        log(p, "created", capacity_bytes=capacity_bytes, slot_bytes=slot_bytes, bases=bases,
            static_reserved_bytes=static_reserved_bytes)
        return doc


def join(path, key: str, run_id: str, meta: dict | None = None) -> dict:
    """``run_id`` becomes ``key``'s active session (one at a time per member); its pod's ledger capacity at start is
    `pod_capacity` of the returned document."""
    p = Path(path)
    with locked(p):
        doc = load(p)
        m = doc["members"].get(key)
        if m is None:
            raise AllocatorError(f"{key} is not a member of {p}")
        if m["active_run"] not in (None, run_id):
            raise AllocatorError(f"{key} already has an active session {m['active_run']}: one pod per member")
        bad = invariant_problems(doc)
        if bad:
            raise AllocatorError("; ".join(bad))
        m["active_run"] = run_id
        m["active"] = {"run_id": run_id, "joined_utc": _utc(), **(meta or {})}
        if run_id not in m["runs"]:
            m["runs"].append(run_id)
        _write(p, doc)
        log(p, "joined", key=key, run_id=run_id, limit_bytes=limit_of(doc, key))
        return doc


def end(path, key: str, run_id: str, *, held_bytes: int | None) -> dict:
    """``run_id`` ended (closed out). Its member keeps its base; the slot it holds is released only when its secured
    records show it holds no more than its base (``held_bytes``; None: unknown, the slot stays)."""
    p = Path(path)
    with locked(p):
        doc = load(p)
        m = doc["members"][key]
        if m["active_run"] == run_id:
            m["active_run"], m["active"] = None, None
        m["waiting_since"] = None
        released = False
        if doc.get("slot_holder") == key and held_bytes is not None and int(held_bytes) <= int(m["base_bytes"]):
            doc["slot_holder"], doc["slot_since"], released = None, None, True
        m["reading"] = {"utc": _utc(), "source": "secured records at the session's end", "held_bytes": held_bytes}
        _write(p, doc)
        log(p, "ended", key=key, run_id=run_id, held_bytes=held_bytes, slot_released=released)
        return doc


def pod_capacity(doc: dict, key: str, baseline_bytes: int) -> int:
    """The capacity a member's pod ledger must carry: its limit less what its unit held at its session's start."""
    return max(0, limit_of(doc, key) - int(baseline_bytes))


# ---- the pod side: one ledger, read and set under the pod's relay lock (run over ssh by `PodControl`) --------------

def ctl_read(ledger: str, lock: str) -> dict:
    """A pod ledger's usage and whether its unit is waiting for room: the last admission of its log refused after the
    last capacity change."""
    from shared.pod.parallel_units import RelayLedger, relay_lock
    with relay_lock(lock):
        led = RelayLedger(ledger)
        u = led.usage()
    waiting, since, what, admitted = False, None, None, False
    lp = led.log_path
    if lp.is_file():
        for line in lp.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("event") == "capacity_set":
                waiting, since, what, admitted = False, None, None, False
            elif "fits" in row:
                if row["fits"] is False:
                    waiting, since, what = True, since or row.get("utc"), row.get("what")
                else:
                    waiting, since, what, admitted = False, None, None, True
    return {"held_bytes": int(u["held_bytes"]), "added_bytes": int(u["added_bytes"]),
            "capacity_bytes": int(u["capacity_bytes"]), "uncertain_bytes": int(u["uncertain_bytes"]),
            "baseline_bytes": int(u["held_bytes"]) - int(u["added_bytes"]), "waiting": waiting,
            "waiting_since": since, "waiting_what": what, "admitted_since_set": admitted, "unregistered": u["unregistered"], "utc": _utc()}


def ctl_set(ledger: str, lock: str, capacity_bytes: int, *, if_added_le: int | None = None, why: str = "") -> dict:
    """Set a pod ledger's capacity under its relay lock; a shrink only if what the unit has added fits it
    (``if_added_le``), else nothing changes (``applied: false``)."""
    from shared.pod.parallel_units import RelayLedger, _write as pu_write, relay_lock
    with relay_lock(lock):
        led = RelayLedger(ledger)
        u = led.usage()
        if if_added_le is not None and int(u["added_bytes"]) > int(if_added_le):
            return {"applied": False, "added_bytes": int(u["added_bytes"]), "capacity_bytes": int(u["capacity_bytes"]),
                    "why": f"the unit has added {u['added_bytes']} B, more than {if_added_le}"}
        before = int(led.doc["capacity_bytes"])
        led.doc["capacity_bytes"] = int(capacity_bytes)
        pu_write(Path(ledger), led.doc)
        led.note("capacity_set", before_bytes=before, after_bytes=int(capacity_bytes), why=why)
    return {"applied": True, "before_bytes": before, "after_bytes": int(capacity_bytes)}


def ctl_main(argv=None) -> int:
    """``python -m shared.pod.relay_allocator read|set --ledger <p> --lock <p> [--capacity N --if-added-le M]``."""
    import argparse
    ap = argparse.ArgumentParser(prog="relay_allocator")
    ap.add_argument("cmd", choices=("read", "set"))
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--lock", required=True)
    ap.add_argument("--capacity", type=int, default=None)
    ap.add_argument("--if-added-le", type=int, default=None)
    ap.add_argument("--why", default="")
    a = ap.parse_args(argv)
    try:
        out = ctl_read(a.ledger, a.lock) if a.cmd == "read" else ctl_set(
            a.ledger, a.lock, int(a.capacity), if_added_le=a.if_added_le, why=a.why)
        out["ok"] = True
    except Exception as exc:  # noqa: BLE001 -- the coordinator reads the answer, never a traceback
        out = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    print("RELAY_ALLOCATOR " + json.dumps(out, default=str))
    return 0


class PodControl:
    """`ctl_read` / `ctl_set` on one pod over ssh (``target``: `aadistill.infrastructure.remote.SSHTarget`)."""

    def __init__(self, target, *, repo: str, python: str, ledger: str, lock: str, timeout_s: float = 120.0):
        self.target, self.repo, self.python = target, repo, python
        self.ledger, self.lock, self.timeout_s = ledger, lock, timeout_s

    def _call(self, args: str) -> dict:
        cmd = (f"cd {shlex.quote(self.repo)} && PYTHONPATH={shlex.quote(self.repo)}/src:{shlex.quote(self.repo)}/scripts "
               f"{self.python} -c 'import sys; from shared.pod.relay_allocator import ctl_main; "
               f"sys.exit(ctl_main(sys.argv[1:]))' {args} --ledger {shlex.quote(self.ledger)} "
               f"--lock {shlex.quote(self.lock)}")
        got = self.target.run(cmd, timeout=self.timeout_s)
        line = next((x for x in (got.stdout or "").splitlines() if x.startswith("RELAY_ALLOCATOR ")), None)
        if line is None:
            return {"ok": False, "error": f"rc {got.returncode}: {(got.stderr or got.stdout or '')[-300:]}"}
        return json.loads(line.split(" ", 1)[1])

    def read(self) -> dict:
        return self._call("read")

    def set(self, capacity_bytes: int, *, if_added_le: int | None = None, why: str = "") -> dict:
        extra = f" --if-added-le {int(if_added_le)}" if if_added_le is not None else ""
        return self._call(f"set --capacity {int(capacity_bytes)}{extra} --why {shlex.quote(why)}")


# ---- one coordination round ----------------------------------------------------------------------------------------

#: a grant the holder has not used yet is not reclaimed before this: its unit asks again on its own cadence (the
#: save-point mirror every 60 s, a waiting final at most every 120 s), so a reclaim between a grant and the next ask
#: would take the slot back before it is used, round after round
GRANT_GRACE_S = 600.0


def _epoch(utc: str | None) -> float | None:
    if not utc:
        return None
    import calendar
    return float(calendar.timegm(time.strptime(utc, "%Y-%m-%dT%H:%M:%SZ")))


def effective(m: dict, r: dict) -> tuple[int, int]:
    """(baseline, held) of a member's unit for the allocator: the baseline the larger of its pod ledger's (what its
    own records held at the session's start) and what the relay held under its prefix when it joined -- a fresh
    session beside objects a lost pod left keeps them counted -- and held that baseline plus what the ledger added."""
    base = max(int(r["baseline_bytes"]), int((m.get("active") or {}).get("held_at_launch_bytes") or 0))
    return base, base + int(r["added_bytes"])


def round_once(path, controls: dict, *, now: float | None = None) -> dict:
    """One round over the members with a live pod (``controls``: key -> `PodControl`-like). Under the allocator's
    lock: every reachable pod read; the slot reclaimed from a holder whose unit is back within its base and not
    waiting, once it has used the grant or the grant is older than `GRANT_GRACE_S` (the shrink applied on its pod
    first, under its lock, guarded); the free slot granted to a waiting FINAL first, then to the member waiting
    longest; every pod's capacity set to its limit less its baseline (a grow at once; a shrink only guarded).
    A member without a reading this round (no pod yet, unreachable) keeps its limit. Returns what it did."""
    p = Path(path)
    now = time.time() if now is None else float(now)
    acts = []
    with locked(p):
        doc = load(p)
        readings = {}
        for key, ctl in controls.items():
            r = ctl.read()
            readings[key] = r
            m = doc["members"][key]
            if r.get("ok"):
                base, held = effective(m, r)
                m["reading"] = {**{k: r.get(k) for k in ("held_bytes", "added_bytes", "capacity_bytes",
                                                         "baseline_bytes", "uncertain_bytes", "waiting",
                                                         "waiting_since", "waiting_what", "utc")},
                                "effective_baseline_bytes": base, "effective_held_bytes": held}
                m["waiting_since"] = r.get("waiting_since") if r.get("waiting") else None
                m["waiting_what"] = r.get("waiting_what") if r.get("waiting") else None
                if doc.get("slot_holder") == key and (held > int(m["base_bytes"]) or r.get("admitted_since_set")):
                    #: seen beyond its base, or an admission since the grant set its capacity (a use and its
                    #: release between two rounds)
                    doc["slot_used"] = True
            else:
                acts.append({"key": key, "action": "unreadable", "error": r.get("error")})
        h = doc.get("slot_holder")
        if h is not None and h in controls and (readings.get(h) or {}).get("ok"):
            r, m = readings[h], doc["members"][h]
            base, held = effective(m, r)
            since = _epoch(doc.get("slot_since"))
            age = now - (now if since is None else since)
            if held <= int(m["base_bytes"]) and not r.get("waiting") and (doc.get("slot_used") or
                                                                          age >= GRANT_GRACE_S):
                want = max(0, int(m["base_bytes"]) - base)
                got = controls[h].set(want, if_added_le=want, why="the slot reclaimed: the unit is within its base")
                acts.append({"key": h, "action": "reclaim", "result": got, "slot_used": bool(doc.get("slot_used")),
                             "grant_age_s": round(age, 1)})
                if got.get("ok") and got.get("applied"):
                    doc["slot_holder"], doc["slot_since"], doc["slot_used"] = None, None, False
        if doc.get("slot_holder") is None:
            waiting = sorted((0 if str(m.get("waiting_what") or "").startswith("final") else 1, m["waiting_since"], k)
                             for k, m in doc["members"].items()
                             if m.get("waiting_since") and k in controls and (readings.get(k) or {}).get("ok"))
            if waiting:
                k = waiting[0][2]
                doc["slot_holder"], doc["slot_since"], doc["slot_used"] = k, _utc(now), False
                acts.append({"key": k, "action": "grant", "waiting_since": waiting[0][1],
                             "waiting_what": doc["members"][k].get("waiting_what")})
        bad = invariant_problems(doc)
        if bad:
            raise AllocatorError("; ".join(bad))
        for key, ctl in controls.items():
            r = readings.get(key) or {}
            if not r.get("ok"):
                continue
            base, _ = effective(doc["members"][key], r)
            want = max(0, limit_of(doc, key) - base)
            if want > int(r["capacity_bytes"]):
                acts.append({"key": key, "action": "grow", "result": ctl.set(want, why="the member's limit")})
            elif want < int(r["capacity_bytes"]):
                acts.append({"key": key, "action": "shrink",
                             "result": ctl.set(want, if_added_le=want, why="the member's limit")})
        _write(p, doc)
        for a in acts:
            log(p, a.pop("action"), **a)
    return {"actions": acts, "slot_holder": doc.get("slot_holder"),
            "limits": {k: limit_of(doc, k) for k in doc["members"]}}
