"""Several training units on one pod (`shared.pod.parallel_units`; maintainer brief 2026-12-14): the start barrier
releases every unit at once or aborts them all, never one alone; the relay lock serializes rotations across
processes."""
from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path

import pytest

from shared.pod import parallel_units as PU


class Clock:
    def __init__(self):
        self.t = 1_000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_all_ready_releases_every_party_at_once(tmp_path):
    c = Clock()
    b = PU.Barrier(tmp_path, ("a", "b"), clock=c, sleep=c.sleep)
    PU._write(b.ready_path("a"), {"party": "a", "ready_utc": "x", "ready_epoch": 1_000.0})
    PU._write(b.ready_path("b"), {"party": "b", "ready_utc": "y", "ready_epoch": 1_030.0})
    doc = b.coordinate(lambda p: True, timeout_s=60)
    assert doc["released"] is True and set(doc["ready"]) == {"a", "b"} and doc["spread_seconds"] == 30.0
    got = b.arrive("a", timeout_s=10)
    assert got["released"] is True and got["release_utc"] == doc["utc"]


def test_a_party_that_ends_before_ready_aborts_everyone(tmp_path):
    c = Clock()
    b = PU.Barrier(tmp_path, ("a", "b"), clock=c, sleep=c.sleep)
    PU._write(b.ready_path("a"), {"party": "a", "ready_utc": "x", "ready_epoch": 1_000.0})
    doc = b.coordinate(lambda p: p == "a", timeout_s=600)
    assert doc["released"] is False and "b ended before READY" in doc["why"]
    assert not b.release_path.exists() and b.abort_path.is_file()
    got = b.arrive("a", timeout_s=10)
    assert got["released"] is False and "b ended before READY" in got["why"]       #: a never trains alone


def test_the_last_party_late_beyond_the_timeout_aborts(tmp_path):
    c = Clock()
    b = PU.Barrier(tmp_path, ("a", "b"), clock=c, sleep=c.sleep)
    PU._write(b.ready_path("a"), {"party": "a", "ready_utc": "x", "ready_epoch": 1_000.0})
    doc = b.coordinate(lambda p: True, timeout_s=300, poll_s=60)
    assert doc["released"] is False and "b not READY within 300 s" in doc["why"]


def test_a_party_waits_no_longer_than_its_own_timeout_without_a_coordinator(tmp_path):
    c = Clock()
    b = PU.Barrier(tmp_path, ("a", "b"), clock=c, sleep=c.sleep)
    got = b.arrive("a", timeout_s=100, poll_s=10)
    assert got["released"] is False and "coordinator is gone" in got["why"]


def test_parties_must_be_distinct_and_known(tmp_path):
    with pytest.raises(ValueError):
        PU.Barrier(tmp_path, ("a", "a"))
    with pytest.raises(ValueError):
        PU.Barrier(tmp_path, ("a", "b")).arrive("c", timeout_s=1)


def _hold(lock: str, log: str, name: str, hold: float) -> None:
    with PU.relay_lock(lock):
        with open(log, "a") as fh:
            fh.write(f"{name} in {time.time()}\n")
        time.sleep(hold)
        with open(log, "a") as fh:
            fh.write(f"{name} out {time.time()}\n")


def test_the_relay_lock_serializes_processes(tmp_path):
    lock, log = str(tmp_path / "relay.lock"), str(tmp_path / "log.txt")
    ps = [mp.get_context("fork").Process(target=_hold, args=(lock, log, n, 0.3)) for n in ("a", "b")]
    for p in ps:
        p.start()
    for p in ps:
        p.join(10)
    rows = [x.split() for x in Path(log).read_text().splitlines()]
    #: one holder at a time: in, out, in, out (never in, in)
    assert [r[1] for r in rows] == ["in", "out", "in", "out"] and rows[0][0] == rows[1][0]


def test_the_relay_lock_is_a_no_op_without_a_path(monkeypatch):
    monkeypatch.delenv(PU.LOCK_ENV, raising=False)
    timing = {}
    with PU.relay_lock(timing=timing):
        pass
    assert timing == {}


def test_the_relay_lock_records_its_wait_and_hold(tmp_path):
    timing = {}
    with PU.relay_lock(tmp_path / "l", timing=timing):
        pass
    assert set(timing) == {"waited_seconds", "held_seconds"}
    json.dumps(timing)
