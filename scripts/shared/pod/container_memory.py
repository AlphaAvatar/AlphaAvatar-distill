#!/usr/bin/env python3
"""The container's memory as its cgroup states it, read through a session and kept per phase ($0; a record, never a
gate: nothing here refuses, waits for or decides anything, and nothing raises into its caller).

A pod's ``free`` and ``/proc/meminfo`` describe the HOST machine, not the container: the container's memory is its
cgroup's. `read` takes one reading of the memory cgroup this process is charged to:

* **which cgroup** (`locate`): v2 when the unified hierarchy is mounted at the root (``<root>/cgroup.controllers``),
  else v1 (``<root>/memory``). Inside it, the path ``/proc/self/cgroup`` names when that path exists under the mount
  (a host that does not namespace cgroups: the process's own cgroup, never the hierarchy's root), else the mount root
  (a container whose own cgroup is mounted there). The directory read and how it was chosen are recorded;
* **limit** (v2 ``memory.max``, v1 ``memory.limit_in_bytes``), **current usage** (``memory.current`` /
  ``memory.usage_in_bytes``: page cache counts as used), **peak** (``memory.peak``, stated from kernel 5.19 /
  ``memory.max_usage_in_bytes``: the cgroup's high-water mark since it was created or last reset), the main
  ``memory.stat`` categories (anonymous memory, page cache, shmem, ...) and the OOM events (``memory.events`` /
  ``memory.failcnt`` and ``memory.oom_control``);
* **the host's** ``/proc/meminfo`` MemTotal and MemAvailable, under ``host`` and labelled as the host machine's:
  recorded beside the cgroup's values, never used as or in place of one of them.

Every value is ``{"bytes": n, "status": "read", "source": <file>}``. One that cannot be read is
``{"bytes": None, "status": "unavailable", "reason": ...}`` -- never 0, never the host's -- and a limit the cgroup
states as none (v2 ``max``, v1's page-rounded 2^63) is ``{"bytes": None, "status": "unlimited", "raw": ...}``.

`Sampler`: a daemon thread reading every ``interval_s`` seconds, plus a reading at each `Sampler.observe` (a driver
calls it at every marker, with the phase the marker opens, if any). Per phase -- the label the caller sets -- it keeps
the first and last reading's time, the number of readings, the largest usage read (its time and ``memory.stat``
categories), the peak at the phase's first and last reading, the limit and the OOM events at both. The reading at which
the phase changes is the last of the old phase and the first of the new one. The peak is the cgroup's lifetime
high-water mark: a phase whose last peak exceeds its first set that new high inside the phase; otherwise the phase's
own maximum is known only as sampled (``max_current``). The document is written atomically after every reading (a
dot-named temporary file, which the evidence collectors skip, then a rename).
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

SCHEMA = "aadistill.container_memory/v1"
CGROUP_ROOT = Path("/sys/fs/cgroup")
SELF_CGROUP = Path("/proc/self/cgroup")
MEMINFO = Path("/proc/meminfo")
#: v1 states "no limit" as a page-rounded 2^63 - 1: anything this large is no limit
UNLIMITED_AT_LEAST = 2 ** 60
#: the ``memory.stat`` categories kept (bytes), per cgroup version
V2_STAT = ("anon", "file", "kernel", "kernel_stack", "pagetables", "sock", "shmem", "file_mapped", "file_dirty",
           "file_writeback", "slab", "active_anon", "inactive_anon", "active_file", "inactive_file", "unevictable")
V1_STAT = ("rss", "cache", "shmem", "mapped_file", "dirty", "writeback", "active_anon", "inactive_anon", "active_file",
           "inactive_file", "unevictable", "total_rss", "total_cache", "total_shmem")
#: the categories a marker's compact reading keeps (whichever the version states)
MARK_STAT = ("anon", "file", "shmem", "rss", "cache")
HOST_SCOPE = ("the HOST machine's /proc/meminfo, not the container's: recorded beside the cgroup's values, never used "
              "as or in place of one of them")


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---- one reading ----------------------------------------------------------------------------------------------------

def _text(p: Path) -> tuple[str | None, str | None]:
    """``(content, None)`` or ``(None, why)``."""
    try:
        return Path(p).read_text().strip(), None
    except OSError as exc:
        return None, f"{type(exc).__name__} reading {p}: {exc.strerror or exc}"


def _unavailable(reason: str, source: Path | None = None) -> dict:
    out = {"bytes": None, "status": "unavailable", "reason": str(reason)}
    if source is not None:
        out["source"] = str(source)
    return out


def _number(p: Path) -> tuple[int | None, str | None]:
    t, why = _text(p)
    if t is None:
        return None, why
    try:
        return int(t), None
    except ValueError:
        return None, f"{p} is not an integer: {t[:80]!r}"


def _bytes_file(p: Path) -> dict:
    n, why = _number(p)
    return _unavailable(why, p) if n is None else {"bytes": n, "status": "read", "source": str(p)}


def _limit_file(p: Path) -> dict:
    t, why = _text(p)
    if t is None:
        return _unavailable(why, p)
    if t != "max":
        try:
            n = int(t)
        except ValueError:
            return _unavailable(f"{p} is not an integer: {t[:80]!r}", p)
        if n < UNLIMITED_AT_LEAST:
            return {"bytes": n, "status": "read", "source": str(p)}
    return {"bytes": None, "status": "unlimited", "raw": t, "source": str(p)}


def _pairs(p: Path) -> tuple[dict | None, str | None]:
    """A ``key value`` file (``memory.stat``, ``memory.events``, ``memory.oom_control``) as ``{key: int}``."""
    t, why = _text(p)
    if t is None:
        return None, why
    out = {}
    for line in t.splitlines():
        k, _, v = line.partition(" ")
        try:
            out[k] = int(v.strip())
        except ValueError:
            continue
    return out, None


def _stat(p: Path, keys: tuple[str, ...]) -> dict:
    kv, why = _pairs(p)
    if kv is None:
        return {"status": "unavailable", "reason": why, "source": str(p)}
    return {"status": "read", "source": str(p), "bytes": {k: kv[k] for k in keys if k in kv},
            "absent": [k for k in keys if k not in kv]}


def _events_v2(p: Path) -> dict:
    kv, why = _pairs(p)
    if kv is None:
        return {"status": "unavailable", "reason": why, "source": str(p)}
    return {"status": "read", "source": str(p), "counts": kv}


def _events_v1(d: Path) -> dict:
    counts, sources, unread = {}, [], []
    n, why = _number(d / "memory.failcnt")
    if n is None:
        unread.append(why)
    else:
        counts["failcnt"] = n
        sources.append(str(d / "memory.failcnt"))
    kv, why = _pairs(d / "memory.oom_control")
    if kv is None:
        unread.append(why)
    else:
        counts.update(kv)
        sources.append(str(d / "memory.oom_control"))
    if not sources:
        return {"status": "unavailable", "reason": "; ".join(unread)}
    out = {"status": "read", "source": ", ".join(sources), "counts": counts}
    if unread:
        out["unreadable"] = unread
    return out


def _own_path(self_cgroup: Path, version: str) -> tuple[str | None, str | None]:
    """The path ``/proc/self/cgroup`` names for this process's memory cgroup: the ``0::<path>`` line (v2), the line
    whose controllers include ``memory`` (v1)."""
    t, why = _text(self_cgroup)
    if t is None:
        return None, why
    for line in t.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hid, ctrls, path = parts
        if (version == "v2" and hid == "0" and ctrls == "") or (version == "v1" and "memory" in ctrls.split(",")):
            return path, None
    return None, f"{self_cgroup} names no {version} memory cgroup"


def locate(root: Path, self_cgroup: Path) -> dict:
    """The memory cgroup this process is charged to (module docstring): ``{"status": "read", "version", "dir",
    "path_in_hierarchy", "how"}``, or ``status`` unavailable with the reason."""
    root = Path(root)
    if (root / "cgroup.controllers").is_file():
        version, base, probe = "v2", root, "memory.current"
    elif (root / "memory").is_dir():
        version, base, probe = "v1", root / "memory", "memory.usage_in_bytes"
    else:
        return {"status": "unavailable", "version": None, "dir": None,
                "reason": f"no cgroup hierarchy at {root}: neither {root / 'cgroup.controllers'} (v2) nor "
                          f"{root / 'memory'} (v1)"}
    rel, why = _own_path(self_cgroup, version)
    out = {"status": "read", "version": version, "path_in_hierarchy": rel}
    parts = [x for x in (rel or "").split("/") if x]
    own = base.joinpath(*parts) if parts and ".." not in parts else None
    if own is not None and (own / probe).is_file():
        return {**out, "dir": str(own), "how": "the path /proc/self/cgroup names, found under the mount"}
    if (base / probe).is_file():
        if rel is None:
            note = f"/proc/self/cgroup is not read: {why}"
        elif version == "v2":
            note = ("a v2 cgroup stating memory.current is never the hierarchy's root: the process's own cgroup, "
                    "mounted at the root")
        elif not parts:
            note = ("/proc/self/cgroup names the v1 hierarchy's root: a container's own cgroup if one is mounted "
                    "there, else the whole machine's")
        else:
            note = f"the path /proc/self/cgroup names ({rel}) is not under the mount: a container's own cgroup"
        return {**out, "dir": str(base), "how": f"the mount root ({note})"}
    return {**out, "status": "unavailable", "dir": None,
            "reason": f"no {probe} at {base}" if own is None else f"no {probe} under {own} or {base}"}


def _container(root: Path, self_cgroup: Path) -> dict:
    cg = locate(root, self_cgroup)
    if cg["status"] != "read":
        why = f"no memory cgroup is readable: {cg['reason']}"
        return {"cgroup": cg, "limit": _unavailable(why), "current": _unavailable(why), "peak": _unavailable(why),
                "stat": {"status": "unavailable", "reason": why}, "events": {"status": "unavailable", "reason": why}}
    d = Path(cg["dir"])
    if cg["version"] == "v2":
        p = d / "memory.peak"
        peak = (_bytes_file(p) if p.exists() else
                _unavailable("memory.peak is absent (the kernel states it from 5.19)", p))
        return {"cgroup": cg, "limit": _limit_file(d / "memory.max"), "current": _bytes_file(d / "memory.current"),
                "peak": peak, "stat": _stat(d / "memory.stat", V2_STAT), "events": _events_v2(d / "memory.events")}
    return {"cgroup": cg, "limit": _limit_file(d / "memory.limit_in_bytes"),
            "current": _bytes_file(d / "memory.usage_in_bytes"), "peak": _bytes_file(d / "memory.max_usage_in_bytes"),
            "stat": _stat(d / "memory.stat", V1_STAT), "events": _events_v1(d)}


def host_meminfo(meminfo: Path) -> dict:
    """The host machine's MemTotal and MemAvailable (``/proc/meminfo``, kB), labelled as the host's."""
    t, why = _text(meminfo)
    out = {"scope": HOST_SCOPE, "source": str(meminfo)}
    for key, name in (("MemTotal", "mem_total"), ("MemAvailable", "mem_available")):
        if t is None:
            out[name] = _unavailable(why)
            continue
        line = next((x for x in t.splitlines() if x.startswith(f"{key}:")), "")
        f = line.split()
        if len(f) == 3 and f[1].isdigit() and f[2] == "kB":
            out[name] = {"bytes": int(f[1]) * 1024, "status": "read"}
        else:
            out[name] = _unavailable(f"{key} is not stated in kB in {meminfo}")
    return out


def read(root: Path | None = None, self_cgroup: Path | None = None, meminfo: Path | None = None) -> dict:
    """One reading (module docstring). Never raises: a failure is recorded as every value's reason. The paths default
    to the module's (`CGROUP_ROOT`, `SELF_CGROUP`, `MEMINFO`), read at call time."""
    root = Path(CGROUP_ROOT if root is None else root)
    self_cgroup = Path(SELF_CGROUP if self_cgroup is None else self_cgroup)
    meminfo = Path(MEMINFO if meminfo is None else meminfo)
    out = {"utc": _utc()}
    try:
        out.update(_container(root, self_cgroup))
    except Exception as exc:                                       # noqa: BLE001 -- a record never raises
        why = f"reading the cgroup raised {type(exc).__name__}: {str(exc)[:200]}"
        out.update(cgroup={"status": "unavailable", "version": None, "dir": None, "reason": why},
                   limit=_unavailable(why), current=_unavailable(why), peak=_unavailable(why),
                   stat={"status": "unavailable", "reason": why}, events={"status": "unavailable", "reason": why})
    try:
        out["host"] = host_meminfo(meminfo)
    except Exception as exc:                                       # noqa: BLE001
        why = f"reading {meminfo} raised {type(exc).__name__}: {str(exc)[:200]}"
        out["host"] = {"scope": HOST_SCOPE, "mem_total": _unavailable(why), "mem_available": _unavailable(why)}
    return out


# ---- the sampler ----------------------------------------------------------------------------------------------------

def _brief(v) -> dict:
    """A value without its source (a phase's or a summary's copy)."""
    if not isinstance(v, dict):
        return _unavailable("not read")
    return {k: v[k] for k in ("bytes", "status", "reason", "raw") if k in v}


def _brief_events(e) -> dict:
    if not isinstance(e, dict):
        return {"status": "unavailable", "reason": "not read"}
    return {"status": e.get("status"), **({"counts": e["counts"]} if "counts" in e else {"reason": e.get("reason")})}


class Sampler:
    """The container's memory through a session (module docstring), written to ``path``: `start` takes the first
    reading and starts the thread, `observe` reads at a marker (``phase`` opens a phase when it differs from the
    current one), `stop` takes the last reading and ends the thread. No method raises: a failure is recorded in the
    document's ``errors`` (the first `max_errors`). The lock is waited for at most ``lock_timeout_s``, so a caller's
    marker is never held longer by the monitor; an observation that did not get it is counted, not taken."""

    def __init__(self, path: Path, *, interval_s: float = 60.0, phase: str = "start", attempt: str | None = None,
                 root: Path | None = None, self_cgroup: Path | None = None, meminfo: Path | None = None,
                 max_marks: int = 2000, max_errors: int = 50, lock_timeout_s: float = 30.0):
        self.path = Path(path)
        self.interval_s = float(interval_s)
        self.paths = {"root": root, "self_cgroup": self_cgroup, "meminfo": meminfo}
        self.max_marks, self.max_errors, self.lock_timeout_s = int(max_marks), int(max_errors), float(lock_timeout_s)
        self.phase = str(phase)
        self._lock = threading.Lock()
        self._halt = threading.Event()
        self._thread: threading.Thread | None = None
        self._stopped = False
        self.skipped = 0
        self.doc = {"schema": SCHEMA, "attempt": attempt, "interval_seconds": self.interval_s,
                    "started_utc": _utc(), "stopped_utc": None,
                    "note": ("the container's memory as its cgroup states it, per phase of the session; 'host' is the "
                             "host machine's /proc/meminfo, never the container's"),
                    "cgroup": None, "samples": 0, "skipped_observations": 0, "phase_order": [], "phases": {},
                    "marks": [], "marks_dropped": 0, "last": None, "errors": []}

    def start(self) -> "Sampler":
        self.observe()
        try:
            self._thread = threading.Thread(target=self._run, name="container-memory", daemon=True)
            self._thread.start()
        except Exception as exc:                                   # noqa: BLE001
            self._error("start", exc)
        return self

    def _run(self) -> None:
        while not self._halt.wait(self.interval_s):
            self.observe()

    def observe(self, marker: str | None = None, phase: str | None = None) -> dict | None:
        """One reading now, folded into the current phase and -- when ``phase`` differs from it -- into the phase it
        opens; with ``marker``, kept as that marker's compact reading. The document is written. Returns the reading
        (None once stopped, or when the lock was not had in time)."""
        try:
            if not self._lock.acquire(timeout=self.lock_timeout_s):
                self.skipped += 1
                return None
        except Exception as exc:                                   # noqa: BLE001
            self._error("observe", exc)
            return None
        try:
            if self._stopped:
                return None
            r = read(**self.paths)
            self._fold(self.phase, r)
            if phase is not None and str(phase) != self.phase:
                self.phase = str(phase)
                self._fold(self.phase, r, entering=True)
            if marker is not None:
                self._mark(str(marker), r)
            self.doc.update(samples=self.doc["samples"] + 1, last=r, cgroup=r.get("cgroup"),
                            skipped_observations=self.skipped)
            self._write()
            return r
        except Exception as exc:                                   # noqa: BLE001
            self._error("observe", exc, locked=True)
            return None
        finally:
            self._lock.release()

    def stop(self, marker: str | None = None, wait_s: float = 10.0) -> dict:
        """The thread stopped, the last reading taken (with ``marker``) and the document written with its stop time;
        later observations do nothing. Returns `summary`."""
        try:
            self._halt.set()
            if self._thread is not None:
                self._thread.join(timeout=wait_s)
            self.observe(marker=marker)
            if self._lock.acquire(timeout=self.lock_timeout_s):
                try:
                    if not self._stopped:
                        self._stopped = True
                        self.doc["stopped_utc"] = _utc()
                        self._write()
                finally:
                    self._lock.release()
        except Exception as exc:                                   # noqa: BLE001
            self._error("stop", exc)
        return self.summary()

    def summary(self) -> dict:
        """What a driver's record carries: the file, the cgroup read, the number of readings, the limit and peak last
        read, the largest usage read (its time and phase), the OOM events last read, and per phase its largest usage
        and its last peak."""
        try:
            d = self.doc
            last = d.get("last") or {}
            best, phases = None, {}
            for label in list(d["phase_order"]):
                p = d["phases"][label]
                m = p.get("max_current") or {}
                if m.get("bytes") is not None and (best is None or m["bytes"] > best["bytes"]):
                    best = {"bytes": m["bytes"], "utc": m.get("utc"), "phase": label}
                phases[label] = {"max_current_bytes": m.get("bytes"),
                                 "peak_at_end_bytes": (p.get("peak_at_end") or {}).get("bytes")}
            cg = d.get("cgroup") or {}
            return {"file": self.path.name, "stopped_utc": d.get("stopped_utc"), "samples": d["samples"],
                    "cgroup": {k: cg[k] for k in ("status", "version", "dir", "reason") if k in cg},
                    "limit": _brief(last.get("limit")), "peak_last": _brief(last.get("peak")),
                    "max_current": best or _brief(last.get("current")),
                    "events_last": _brief_events(last.get("events")), "phases": phases, "errors": len(d["errors"])}
        except Exception as exc:                                   # noqa: BLE001
            return {"file": self.path.name, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}

    # -- the document --------------------------------------------------------------------------------------------------
    def _fold(self, label: str, r: dict, entering: bool = False) -> None:
        p = self.doc["phases"].get(label)
        if p is None:
            p = self.doc["phases"][label] = {
                "first_utc": r["utc"], "last_utc": r["utc"], "visits": 1, "samples": 0, "max_current": None,
                "peak_at_start": _brief(r.get("peak")), "peak_at_end": None, "limit": None,
                "events_at_start": _brief_events(r.get("events")), "events_at_end": None}
            self.doc["phase_order"].append(label)
        elif entering:
            p["visits"] += 1
        p["samples"] += 1
        p["last_utc"] = r["utc"]
        p.update(peak_at_end=_brief(r.get("peak")), limit=_brief(r.get("limit")),
                 events_at_end=_brief_events(r.get("events")))
        cur, best = (r.get("current") or {}).get("bytes"), p["max_current"]
        if cur is not None and (best is None or best.get("bytes") is None or cur > best["bytes"]):
            p["max_current"] = {"bytes": cur, "utc": r["utc"], "stat_bytes": (r.get("stat") or {}).get("bytes")}
        elif best is None:
            p["max_current"] = _brief(r.get("current"))

    def _mark(self, marker: str, r: dict) -> None:
        if len(self.doc["marks"]) >= self.max_marks:
            self.doc["marks_dropped"] += 1
            return
        stat = (r.get("stat") or {}).get("bytes") or {}
        m = {"marker": marker, "utc": r["utc"], "phase": self.phase,
             "current_bytes": (r.get("current") or {}).get("bytes"), "peak_bytes": (r.get("peak") or {}).get("bytes"),
             "stat_bytes": {k: stat[k] for k in MARK_STAT if k in stat},
             "oom_kill": ((r.get("events") or {}).get("counts") or {}).get("oom_kill")}
        missing = {k: (r.get(k) or {}).get("reason", "not read") for k in ("current", "peak")
                   if (r.get(k) or {}).get("bytes") is None}
        if missing:
            m["not_read"] = missing
        self.doc["marks"].append(m)

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.partial")
        tmp.write_text(json.dumps(self.doc, indent=1, default=str) + "\n")
        os.replace(tmp, self.path)

    def _error(self, where: str, exc: BaseException, locked: bool = False) -> None:
        """Recorded (the first `max_errors`), never raised; written when the document can be."""
        try:
            if not locked and not self._lock.acquire(timeout=self.lock_timeout_s):
                return
            try:
                if len(self.doc["errors"]) < self.max_errors:
                    self.doc["errors"].append({"utc": _utc(), "where": where,
                                               "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
                self._write()
            finally:
                if not locked:
                    self._lock.release()
        except Exception:                                          # noqa: BLE001 -- the monitor never fails its caller
            pass
