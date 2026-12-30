"""The container's memory record (`shared.pod.container_memory`) on fake cgroup trees: v2 with and without
``memory.peak``, v1, an unlimited limit, the process's own cgroup found from ``/proc/self/cgroup``, unreadable or
missing files recorded as unavailable with their reason (never 0, never the host's), and the sampler's per-phase
bookkeeping, atomic write and failure handling."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from shared.pod import container_memory as CM

GIB = 2 ** 30
HOST_TOTAL_KB, HOST_AVAIL_KB = 512 * 2 ** 20, 400 * 2 ** 20       #: a 512 GiB host with 400 GiB available


def write(d: Path, files: dict) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        (d / k).write_text(v)
    return d


def meminfo(tmp: Path) -> Path:
    return write(tmp, {"meminfo": f"MemTotal:       {HOST_TOTAL_KB} kB\nMemFree:        1 kB\n"
                                  f"MemAvailable:   {HOST_AVAIL_KB} kB\n"}) / "meminfo"


def self_cgroup(tmp: Path, text: str) -> Path:
    p = tmp / "self_cgroup"
    p.write_text(text)
    return p


def v2(tmp: Path, *, peak: bool = True, limit: str = str(48 * GIB), current: int = 20 * GIB) -> Path:
    root = tmp / "cg"
    files = {"cgroup.controllers": "cpu memory pids", "memory.max": limit, "memory.current": str(current),
             "memory.stat": f"anon {12 * GIB}\nfile {7 * GIB}\nshmem {GIB}\nkernel 1000\nworkingset_refault_anon 3\n",
             "memory.events": "low 0\nhigh 0\nmax 4\noom 1\noom_kill 1\noom_group_kill 0\n"}
    if peak:
        files["memory.peak"] = str(30 * GIB)
    return write(root, files)


def v1(tmp: Path, *, sub: str | None = None, limit: str = "9223372036854771712") -> Path:
    """A v1 hierarchy; with ``sub``, the process's own cgroup at that path under the mount (the root then states the
    whole machine's usage, which must never be read as the process's)."""
    root = tmp / "cg"
    vals = {"memory.limit_in_bytes": limit, "memory.usage_in_bytes": str(9 * GIB),
            "memory.max_usage_in_bytes": str(11 * GIB),
            "memory.stat": f"cache {3 * GIB}\nrss {5 * GIB}\nshmem 0\nmapped_file 7\ntotal_rss {5 * GIB}\n",
            "memory.failcnt": "2", "memory.oom_control": "oom_kill_disable 0\nunder_oom 0\noom_kill 21\n"}
    m = root / "memory"
    write(m, {**vals, "memory.usage_in_bytes": str(19 * GIB)} if sub else vals)
    if sub:
        write(m.joinpath(*sub.strip("/").split("/")), vals)
    (root / "cpu").mkdir()
    return root


def no_host_value(r: dict) -> None:
    """No container value is the host's: every byte count is the cgroup's or None."""
    host = {HOST_TOTAL_KB * 1024, HOST_AVAIL_KB * 1024}
    for k in ("limit", "current", "peak"):
        assert r[k].get("bytes") not in host, (k, r[k])
    assert not host & set((r["stat"].get("bytes") or {}).values())


def test_v2_with_peak_reads_the_cgroup_and_labels_the_host_apart(tmp_path):
    r = CM.read(v2(tmp_path), self_cgroup(tmp_path, "0::/\n"), meminfo(tmp_path))
    assert r["cgroup"]["version"] == "v2" and r["cgroup"]["status"] == "read"
    assert r["cgroup"]["dir"] == str(tmp_path / "cg") and "mount root" in r["cgroup"]["how"]
    assert r["limit"] == {"bytes": 48 * GIB, "status": "read", "source": str(tmp_path / "cg" / "memory.max")}
    assert r["current"]["bytes"] == 20 * GIB and r["peak"]["bytes"] == 30 * GIB
    assert r["stat"]["bytes"] == {"anon": 12 * GIB, "file": 7 * GIB, "shmem": GIB, "kernel": 1000}
    assert "workingset_refault_anon" not in r["stat"]["bytes"] and "file_dirty" in r["stat"]["absent"]
    assert r["events"]["counts"]["oom_kill"] == 1 and r["events"]["counts"]["max"] == 4
    assert r["host"]["mem_available"] == {"bytes": HOST_AVAIL_KB * 1024, "status": "read"}
    assert r["host"]["mem_total"]["bytes"] == HOST_TOTAL_KB * 1024 and "HOST" in r["host"]["scope"]
    no_host_value(r)


def test_v2_without_memory_peak_records_the_peak_unavailable_with_its_reason(tmp_path):
    r = CM.read(v2(tmp_path, peak=False), self_cgroup(tmp_path, "0::/\n"), meminfo(tmp_path))
    assert r["peak"]["bytes"] is None and r["peak"]["status"] == "unavailable"
    assert "memory.peak" in r["peak"]["reason"]
    assert r["current"]["bytes"] == 20 * GIB                        #: the rest is still read
    no_host_value(r)


def test_an_unlimited_limit_is_unlimited_not_a_number(tmp_path):
    r = CM.read(v2(tmp_path, limit="max"), self_cgroup(tmp_path, "0::/\n"), meminfo(tmp_path))
    assert r["limit"]["status"] == "unlimited" and r["limit"]["bytes"] is None and r["limit"]["raw"] == "max"
    r = CM.read(v1(tmp_path / "b"), self_cgroup(tmp_path, "4:memory:/\n"), meminfo(tmp_path))
    assert r["limit"]["status"] == "unlimited" and r["limit"]["bytes"] is None
    assert r["limit"]["raw"] == "9223372036854771712"
    r = CM.read(v1(tmp_path / "c", limit=str(64 * GIB)), self_cgroup(tmp_path, "4:memory:/\n"), meminfo(tmp_path))
    assert r["limit"] == {"bytes": 64 * GIB, "status": "read",
                          "source": str(tmp_path / "c" / "cg" / "memory" / "memory.limit_in_bytes")}


def test_v1_reads_the_process_own_cgroup_never_the_hierarchy_root(tmp_path):
    """A host that does not namespace cgroups (this dev box): the mount root is the hierarchy's root, the whole
    machine's usage; the process's own cgroup is the path /proc/self/cgroup names."""
    sub = "/user.slice/user-1000.slice/session-1.scope"
    root = v1(tmp_path, sub=sub)
    r = CM.read(root, self_cgroup(tmp_path, f"13:memory:{sub}\n12:devices:/user.slice\n0::/\n"), meminfo(tmp_path))
    assert r["cgroup"]["version"] == "v1" and r["cgroup"]["path_in_hierarchy"] == sub
    assert r["cgroup"]["dir"] == str(root / "memory" / sub.strip("/"))
    assert r["current"]["bytes"] == 9 * GIB                         #: not the root's 19 GiB
    assert r["peak"]["bytes"] == 11 * GIB
    assert r["stat"]["bytes"]["rss"] == 5 * GIB and r["stat"]["bytes"]["cache"] == 3 * GIB
    assert r["events"]["counts"] == {"failcnt": 2, "oom_kill_disable": 0, "under_oom": 0, "oom_kill": 21}
    no_host_value(r)


def test_v1_container_whose_own_cgroup_is_the_mount_root(tmp_path):
    """A container: /proc/self/cgroup names a host path that is not under its mount; the mount root is its own."""
    r = CM.read(v1(tmp_path), self_cgroup(tmp_path, "9:memory:/docker/abc\n"), meminfo(tmp_path))
    assert r["cgroup"]["dir"] == str(tmp_path / "cg" / "memory") and "/docker/abc" in r["cgroup"]["how"]
    assert r["current"]["bytes"] == 9 * GIB


def test_v2_process_cgroup_below_the_mount(tmp_path):
    root = v2(tmp_path)
    write(root / "system.slice" / "pod.scope", {"memory.max": str(8 * GIB), "memory.current": str(GIB)})
    r = CM.read(root, self_cgroup(tmp_path, "0::/system.slice/pod.scope\n"), meminfo(tmp_path))
    assert r["cgroup"]["dir"] == str(root / "system.slice" / "pod.scope")
    assert r["limit"]["bytes"] == 8 * GIB and r["current"]["bytes"] == GIB
    #: a file the cgroup does not state is unavailable with its reason, never 0
    assert r["peak"]["bytes"] is None and r["peak"]["status"] == "unavailable"
    assert r["stat"]["status"] == "unavailable" and "memory.stat" in r["stat"]["reason"]
    assert r["events"]["status"] == "unavailable"


def test_a_missing_cgroup_is_unavailable_everywhere_and_the_host_is_not_substituted(tmp_path):
    r = CM.read(tmp_path / "nothing", tmp_path / "no_self_cgroup", meminfo(tmp_path))
    assert r["cgroup"]["status"] == "unavailable" and r["cgroup"]["version"] is None and r["cgroup"]["reason"]
    for k in ("limit", "current", "peak"):
        assert r[k]["bytes"] is None and r[k]["status"] == "unavailable" and "no memory cgroup" in r[k]["reason"]
    for k in ("stat", "events"):
        assert r[k]["status"] == "unavailable" and "bytes" not in r[k] and "counts" not in r[k]
    assert r["host"]["mem_available"]["bytes"] == HOST_AVAIL_KB * 1024          #: the host's, under host only
    no_host_value(r)


def test_unreadable_and_malformed_values_are_unavailable_with_their_reason(tmp_path):
    root = v2(tmp_path)
    (root / "memory.max").unlink()
    (root / "memory.peak").write_text("lots\n")
    (root / "memory.stat").unlink()
    (root / "memory.stat").mkdir()                                 #: a read fails (IsADirectoryError)
    r = CM.read(root, self_cgroup(tmp_path, "0::/\n"), tmp_path / "no_meminfo")
    assert r["limit"]["status"] == "unavailable" and "memory.max" in r["limit"]["reason"]
    assert r["peak"]["status"] == "unavailable" and "not an integer" in r["peak"]["reason"]
    assert r["stat"]["status"] == "unavailable" and r["stat"]["reason"]
    assert r["current"]["bytes"] == 20 * GIB
    assert r["host"]["mem_available"]["status"] == "unavailable" and r["host"]["mem_available"]["bytes"] is None
    #: a v2 mount whose process cgroup states no memory.current (the hierarchy's root on a host)
    bare = write(tmp_path / "bare", {"cgroup.controllers": "memory"})
    r = CM.read(bare, self_cgroup(tmp_path, "0::/\n"), meminfo(tmp_path))
    assert r["cgroup"]["status"] == "unavailable" and "memory.current" in r["cgroup"]["reason"]
    assert r["current"]["status"] == "unavailable"


def test_a_reading_never_raises(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("the cgroup reader broke")
    monkeypatch.setattr(CM, "_container", boom)
    monkeypatch.setattr(CM, "host_meminfo", boom)
    r = CM.read(tmp_path, tmp_path, tmp_path)
    assert r["current"]["status"] == "unavailable" and "broke" in r["current"]["reason"]
    assert r["host"]["mem_total"]["status"] == "unavailable"


def test_the_default_paths_are_read_at_call_time(tmp_path, monkeypatch):
    monkeypatch.setattr(CM, "CGROUP_ROOT", v2(tmp_path))
    monkeypatch.setattr(CM, "SELF_CGROUP", self_cgroup(tmp_path, "0::/\n"))
    monkeypatch.setattr(CM, "MEMINFO", meminfo(tmp_path))
    assert CM.read()["current"]["bytes"] == 20 * GIB


# ---- the sampler ----------------------------------------------------------------------------------------------------

def sampler(tmp: Path, **kw) -> tuple[CM.Sampler, Path]:
    root = v2(tmp)
    s = CM.Sampler(tmp / "ev" / "container_memory.json", root=root, self_cgroup=self_cgroup(tmp, "0::/\n"),
                   meminfo=meminfo(tmp), **{"interval_s": 3600, **kw})
    return s, root


def test_the_sampler_keeps_each_phase_from_marker_to_marker(tmp_path):
    s, root = sampler(tmp_path, phase="prepare", attempt="a1")
    s.start()
    (root / "memory.current").write_text(str(25 * GIB))
    s.observe(marker="TRAIN_START:u1", phase="train:u1")            #: closes prepare, opens train:u1
    (root / "memory.current").write_text(str(40 * GIB))
    (root / "memory.peak").write_text(str(41 * GIB))
    s.observe(marker="RELAY_DEFERRED:u1:step_000010")               #: inside train:u1
    (root / "memory.current").write_text(str(22 * GIB))
    s.observe(marker="TRAINED:u1", phase="persist_final:u1")
    s.observe(marker="EVAL_START:u1:thinking", phase="eval:u1:thinking")
    s.observe(marker="EVAL_START:u1:non_thinking", phase="eval:u1:non_thinking")
    s.observe(marker="X", phase="prepare")                          #: a phase visited again extends its entry
    got = s.stop(marker="ALL_DONE")
    doc = json.loads((tmp_path / "ev" / "container_memory.json").read_text())
    assert doc["phase_order"] == ["prepare", "train:u1", "persist_final:u1", "eval:u1:thinking",
                                  "eval:u1:non_thinking"]
    ph = doc["phases"]
    assert ph["prepare"]["visits"] == 2 and ph["train:u1"]["visits"] == 1
    #: the reading at a change is the last of the old phase and the first of the new
    assert ph["prepare"]["samples"] == 4 and ph["train:u1"]["samples"] == 3
    assert ph["train:u1"]["max_current"]["bytes"] == 40 * GIB
    assert ph["train:u1"]["max_current"]["stat_bytes"]["anon"] == 12 * GIB
    assert ph["train:u1"]["peak_at_start"]["bytes"] == 30 * GIB and ph["train:u1"]["peak_at_end"]["bytes"] == 41 * GIB
    assert ph["persist_final:u1"]["max_current"]["bytes"] == 22 * GIB
    assert ph["persist_final:u1"]["limit"] == {"bytes": 48 * GIB, "status": "read"}
    assert ph["eval:u1:thinking"]["events_at_end"]["counts"]["oom_kill"] == 1
    assert [m["marker"] for m in doc["marks"]] == ["TRAIN_START:u1", "RELAY_DEFERRED:u1:step_000010", "TRAINED:u1",
                                                  "EVAL_START:u1:thinking", "EVAL_START:u1:non_thinking", "X",
                                                  "ALL_DONE"]
    assert doc["marks"][1]["phase"] == "train:u1" and doc["marks"][1]["current_bytes"] == 40 * GIB
    assert doc["attempt"] == "a1" and doc["stopped_utc"] and doc["errors"] == []
    assert doc["samples"] == 8 and doc["last"]["host"]["scope"] == CM.HOST_SCOPE
    assert got["max_current"] == {"bytes": 40 * GIB, "utc": ph["train:u1"]["max_current"]["utc"], "phase": "train:u1"}
    assert got["phases"]["train:u1"] == {"max_current_bytes": 40 * GIB, "peak_at_end_bytes": 41 * GIB}
    assert got["limit"] == {"bytes": 48 * GIB, "status": "read"} and got["file"] == "container_memory.json"
    #: stopped: later observations change nothing
    before = (tmp_path / "ev" / "container_memory.json").read_text()
    assert s.observe(marker="LATE", phase="late") is None
    assert (tmp_path / "ev" / "container_memory.json").read_text() == before


def test_an_unreadable_cgroup_is_kept_as_unavailable_in_every_phase(tmp_path):
    s = CM.Sampler(tmp_path / "ev" / "m.json", interval_s=3600, phase="prepare", root=tmp_path / "none",
                   self_cgroup=tmp_path / "none", meminfo=meminfo(tmp_path)).start()
    s.observe(marker="TRAIN_START:u", phase="train:u")
    got = s.stop(marker="RUN_FAILED")
    doc = json.loads((tmp_path / "ev" / "m.json").read_text())
    for p in doc["phases"].values():
        assert p["max_current"]["bytes"] is None and p["max_current"]["status"] == "unavailable"
        assert p["peak_at_end"]["status"] == "unavailable" and p["limit"]["status"] == "unavailable"
        assert p["events_at_end"]["status"] == "unavailable"
    assert all(m["current_bytes"] is None and "no memory cgroup" in m["not_read"]["current"] for m in doc["marks"])
    assert got["cgroup"]["status"] == "unavailable" and got["max_current"]["status"] == "unavailable"
    assert doc["last"]["host"]["mem_available"]["bytes"] == HOST_AVAIL_KB * 1024


def test_the_write_is_atomic_and_a_failed_write_leaves_the_last_document_whole(tmp_path, monkeypatch):
    s, root = sampler(tmp_path, phase="a")
    s.start()
    p = tmp_path / "ev" / "container_memory.json"
    whole = p.read_text()
    assert json.loads(whole)["samples"] == 1
    assert not list(p.parent.glob(".*")), "the temporary file is renamed, never left"
    real = CM.os.replace

    def fail(src, dst):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(CM.os, "replace", fail)
    assert s.observe(marker="M", phase="b") is None                #: recorded, not raised
    assert p.read_text() == whole                                  #: the previous document, whole
    monkeypatch.setattr(CM.os, "replace", real)
    s.observe()
    doc = json.loads(p.read_text())
    assert doc["errors"] and "No space left" in doc["errors"][0]["error"]
    s.stop()


def test_the_sampler_never_raises_when_every_reading_fails(tmp_path, monkeypatch):
    def boom(**k):
        raise RuntimeError("no reading")
    monkeypatch.setattr(CM, "read", boom)
    s = CM.Sampler(tmp_path / "m.json", interval_s=3600, max_errors=2).start()
    for i in range(5):
        assert s.observe(marker=f"M{i}", phase=f"p{i}") is None
    got = s.stop(marker="ALL_DONE")
    doc = json.loads((tmp_path / "m.json").read_text())
    assert len(doc["errors"]) == 2 and doc["samples"] == 0          #: bounded; nothing counted as read
    assert got["samples"] == 0 and got["errors"] == 2


def test_the_thread_samples_on_its_interval_and_stop_ends_it(tmp_path):
    s, _ = sampler(tmp_path, interval_s=0.02)
    s.start()
    t0 = time.time()
    while s.doc["samples"] < 4 and time.time() - t0 < 10:
        time.sleep(0.01)
    assert s.doc["samples"] >= 4
    s.stop()
    assert not s._thread.is_alive()
    assert not [t for t in threading.enumerate() if t.name == "container-memory" and t.is_alive()]
    n = s.doc["samples"]
    time.sleep(0.1)
    assert s.doc["samples"] == n


def test_a_held_lock_never_holds_the_caller(tmp_path):
    s, _ = sampler(tmp_path, lock_timeout_s=0.01)
    s.start()
    with s._lock:
        t0 = time.time()
        assert s.observe(marker="M") is None
        assert time.time() - t0 < 5
    assert s.skipped == 1
    s.stop()
    assert json.loads(s.path.read_text())["skipped_observations"] == 1


def test_marks_are_bounded(tmp_path):
    s, _ = sampler(tmp_path, max_marks=3)
    s.start()
    for i in range(5):
        s.observe(marker=f"M{i}")
    s.stop()
    doc = json.loads(s.path.read_text())
    assert [m["marker"] for m in doc["marks"]] == ["M0", "M1", "M2"] and doc["marks_dropped"] == 2


@pytest.mark.skipif(not CM.CGROUP_ROOT.is_dir(), reason="no cgroup filesystem on this machine")
def test_this_machine_reads_without_raising():
    """The real files: whatever this machine states, every value is read or unavailable with its reason."""
    r = CM.read()
    for k in ("limit", "current", "peak"):
        v = r[k]
        assert v["status"] in ("read", "unavailable", "unlimited")
        assert (v["bytes"] is not None) == (v["status"] == "read")
        assert v["status"] == "read" or v.get("reason") or v.get("raw")
