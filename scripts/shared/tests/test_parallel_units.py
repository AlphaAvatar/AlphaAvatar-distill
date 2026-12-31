"""Several training units on one pod (`shared.pod.parallel_units`; maintainer brief 2026-12-14, review 2026-12-15
P1-B1 / P1-B2): the start barrier releases every unit at once only on one consistent reading (every READY of this
attempt, passed, alive, within the spread) and aborts them all otherwise; the relay lock serializes rotations across
processes; the relay ledger admits uploads in BYTES against what every unit holds, so failures never stack save
points past the allowance."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import pytest

from shared.pod import parallel_units as PU

OK = {"engine": {"ok": True}}


class Clock:
    def __init__(self, t=1_000.0):
        self.t = t

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def _ready(root, party, epoch, *, attempt="A1", ok=True, trains=True):
    p = Path(root) / f"ready.{party}.json"
    p.write_text(json.dumps({"attempt": attempt, "party": party, "trains": trains, "ready_epoch": epoch,
                             "ready_utc": PU._utc(epoch), "ok": ok, "failed": [] if ok else ["engine"],
                             "checks": OK if ok else {"engine": {"ok": False}}}))


def _barrier(tmp_path, c, parties=("a", "b"), attempt="A1"):
    return PU.Barrier(tmp_path, parties, attempt=attempt, clock=c, sleep=c.sleep)


# ---- the review's table: release only on one consistent reading ---------------------------------------------------

def test_both_ready_and_alive_releases_both_at_once(tmp_path):
    c = Clock()
    _ready(tmp_path, "a", 1000.0)
    _ready(tmp_path, "b", 1300.0)
    got = _barrier(tmp_path, c).coordinate(lambda p: True, timeout_s=2700, first_ready_timeout_s=5400)
    assert got["released"] and got["trainers"] == ["a", "b"] and got["spread_seconds"] == 300.0
    assert json.loads((tmp_path / "release.json").read_text())["ready_epoch"] == {"a": 1000.0, "b": 1300.0}


@pytest.mark.parametrize("gone", ["a", "b"])
def test_a_party_that_exits_after_ready_aborts_both(tmp_path, gone):
    """Review: the first (or second) party READY, then its process ended: it was RELEASE, now ABORT."""
    c = Clock()
    _ready(tmp_path, "a", 1000.0)
    _ready(tmp_path, "b", 1001.0)
    got = _barrier(tmp_path, c).coordinate(lambda p: p != gone, timeout_s=2700, first_ready_timeout_s=5400)
    assert not got["released"] and f"{gone} ended before the release" in got["why"]
    assert not (tmp_path / "release.json").exists()


def test_ready_times_2701_s_apart_found_in_one_poll_abort(tmp_path):
    """Review: both READY files first seen in the same poll, 2,701 s apart against a 2,700 s bound: ABORT."""
    c = Clock(t=5000.0)
    _ready(tmp_path, "a", 1000.0)
    _ready(tmp_path, "b", 3701.0)
    got = _barrier(tmp_path, c).coordinate(lambda p: True, timeout_s=2700, first_ready_timeout_s=5400)
    assert not got["released"] and "2701.0 s apart" in got["why"]


def test_exactly_at_the_bound_is_inside_and_beyond_it_is_not(tmp_path):
    c = Clock(t=5000.0)
    _ready(tmp_path, "a", 1000.0)
    _ready(tmp_path, "b", 3700.0)
    assert _barrier(tmp_path, c).coordinate(lambda p: True, timeout_s=2700, first_ready_timeout_s=5400)["released"]
    for f in tmp_path.glob("*.json"):
        f.unlink()
    _ready(tmp_path, "a", 1000.0)
    _ready(tmp_path, "b", 3700.001)
    assert not _barrier(tmp_path, c).coordinate(lambda p: True, timeout_s=2700, first_ready_timeout_s=5400)["released"]


def test_the_second_never_ready_aborts_after_the_bound_from_the_first(tmp_path):
    c = Clock()
    _ready(tmp_path, "a", 1000.0)
    got = _barrier(tmp_path, c).coordinate(lambda p: True, timeout_s=60, first_ready_timeout_s=5400, poll_s=10)
    assert not got["released"] and "b not READY within 60 s" in got["why"] and c.t <= 1000.0 + 70


def test_no_party_ever_ready_aborts_after_the_first_ready_bound(tmp_path):
    c = Clock()
    got = _barrier(tmp_path, c).coordinate(lambda p: True, timeout_s=60, first_ready_timeout_s=600, poll_s=30)
    assert not got["released"] and "no party READY within 600 s" in got["why"]


def test_a_ready_of_an_older_attempt_is_ignored_and_recorded(tmp_path):
    c = Clock()
    _ready(tmp_path, "a", 1000.0)
    _ready(tmp_path, "b", 900.0, attempt="A0")                      #: left by the attempt before
    got = _barrier(tmp_path, c).coordinate(lambda p: True, timeout_s=60, first_ready_timeout_s=600, poll_s=10)
    assert not got["released"] and got["stale_ignored"][0]["attempt"] == "A0"
    assert "b not READY" in got["why"]


def test_a_ready_with_a_failed_admission_aborts_both(tmp_path):
    c = Clock()
    _ready(tmp_path, "a", 1000.0)
    _ready(tmp_path, "b", 1001.0, ok=False)
    got = _barrier(tmp_path, c).coordinate(lambda p: True, timeout_s=60, first_ready_timeout_s=600)
    assert not got["released"] and "failed checks" in got["why"] and "engine" in got["why"]


def test_a_party_with_nothing_to_train_is_not_waited_for(tmp_path):
    c = Clock()
    _ready(tmp_path, "a", 1000.0)
    _ready(tmp_path, "b", 1000.0, trains=False)
    got = _barrier(tmp_path, c).coordinate(lambda p: p == "a", timeout_s=60, first_ready_timeout_s=600)
    assert got["released"] and got["trainers"] == ["a"] and "b" in got["skipped"]


# ---- the unit's side ------------------------------------------------------------------------------------------------

def test_a_unit_takes_only_a_release_naming_its_own_ready(tmp_path):
    c = Clock()
    (tmp_path / "release.json").write_text(json.dumps({"attempt": "A1", "released": True, "ready_epoch": {"a": 1000.0},
                                                       "utc": "t", "epoch": 1000.0}))
    assert _barrier(tmp_path, c).arrive("a", timeout_s=60, checks=OK)["released"]
    (tmp_path / "release.json").write_text(json.dumps({"attempt": "A1", "released": True, "ready_epoch": {"a": 999.0}}))
    got = _barrier(tmp_path, Clock()).arrive("a", timeout_s=60, checks=OK)
    assert not got["released"] and "does not name this READY" in got["why"]
    (tmp_path / "release.json").write_text(json.dumps({"attempt": "A0", "released": True, "ready_epoch": {"a": 1000.0}}))
    got = _barrier(tmp_path, Clock()).arrive("a", timeout_s=30, checks=OK, poll_s=10)
    assert not got["released"]                                      #: another attempt's release is not taken


def test_a_unit_whose_coordinator_stopped_beating_is_not_released(tmp_path):
    c = Clock()
    (tmp_path / "coordinator.json").write_text(json.dumps({"attempt": "A1", "epoch": 500.0}))
    got = _barrier(tmp_path, c).arrive("a", timeout_s=3600, checks=OK, heartbeat_stale_s=180, poll_s=5)
    assert not got["released"] and "heartbeat" in got["why"] and c.t < 1000.0 + 60


def test_a_unit_waits_no_longer_than_its_own_timeout(tmp_path):
    c = Clock()
    got = _barrier(tmp_path, c).arrive("a", timeout_s=30, checks=OK, poll_s=10)
    assert not got["released"] and "no release or abort within 30 s" in got["why"]


def test_parties_must_be_distinct_known_and_of_one_attempt(tmp_path):
    with pytest.raises(ValueError):
        PU.Barrier(tmp_path, ("a", "a"), attempt="A1")
    with pytest.raises(ValueError):
        PU.Barrier(tmp_path, ("a", "b"), attempt="")
    with pytest.raises(ValueError):
        PU.Barrier(tmp_path, ("a", "b"), attempt="A1").arrive("c", timeout_s=1, checks=OK)


def _party(root, party, attempt, exit_after_ready, result):
    b = PU.Barrier(Path(root), ("a", "b"), attempt=attempt)
    if exit_after_ready:
        PU._write(b.ready_path(party), {"attempt": attempt, "party": party, "trains": True, "ready_epoch": time.time(),
                                        "ready_utc": PU._utc(), "ok": True, "failed": [], "checks": OK})
        os._exit(0)                                                  #: READY, then the process is gone
    got = b.arrive(party, timeout_s=20, checks=OK, poll_s=0.05)
    Path(result).write_text(json.dumps(got))


@pytest.mark.parametrize("dies", [None, "a"])
def test_real_processes_release_together_or_abort_together(tmp_path, dies):
    procs = {p: mp.get_context("fork").Process(target=_party, args=(tmp_path, p, "A1", p == dies,
                                                                    tmp_path / f"r_{p}.json")) for p in ("a", "b")}
    for p in procs.values():
        p.start()
    if dies:
        procs[dies].join(10)                                         #: gone before the coordinator reads
    got = PU.Barrier(tmp_path, ("a", "b"), attempt="A1").coordinate(lambda p: procs[p].is_alive() or
                                                                    procs[p].exitcode is None,
                                                                    timeout_s=10, first_ready_timeout_s=10, poll_s=0.05)
    for p in procs.values():
        p.join(20)
    assert got["released"] is (dies is None)
    if dies is None:
        rs = [json.loads((tmp_path / f"r_{p}.json").read_text()) for p in ("a", "b")]
        assert all(r["released"] for r in rs)
    else:
        assert not json.loads((tmp_path / "r_b.json").read_text())["released"]


# ---- the relay lock --------------------------------------------------------------------------------------------------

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
    assert set(timing) == {"waited_seconds", "held_seconds", "acquired"} and timing["acquired"] is True
    json.dumps(timing)


# ---- the relay ledger: bytes, from the records ----------------------------------------------------------------------

def test_object_states_count_what_may_be_on_the_relay():
    assert PU.object_state({"verified": True, "bytes": {"a": 5}}) == "held"
    assert PU.object_state({"verified": True, "removed": {"verified_absent": False}}) == "held"   #: removal failed
    assert PU.object_state({"verified": True, "removed": {"verified_absent": True}}) == "removed"
    assert PU.object_state({"state": "uploading", "planned_bytes": 9}) == "uncertain"            #: process ended
    assert PU.object_state({"verified": False, "error": "x", "planned_bytes": 9}) == "uncertain"
    assert PU.object_state({"verified": False, "refused": "quota", "planned_bytes": 9}) == "refused"
    assert PU.record_bytes({"state": "uploading", "planned_bytes": 9}) == 9


def test_the_ledger_counts_from_every_unit_s_records_against_its_baseline(tmp_path):
    a, b = tmp_path / "out/a/u_a", tmp_path / "out/b/u_b"
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    (a / "savepoints.json").write_text(json.dumps([{"tag": "s1", "step": 1, "verified": True, "bytes": {"m": 100}}]))
    led = PU.RelayLedger.create(tmp_path / "ledger.json", capacity_bytes=300, roots=[tmp_path / "out/a",
                                                                                      tmp_path / "out/b"])
    assert not led.admit(1, who="x", what="y")["fits"]                 #: no baseline registered yet: nothing admitted
    led.register(tmp_path / "out/a")
    led.register(tmp_path / "out/b")
    assert led.usage()["added_bytes"] == 0 and led.usage()["held_bytes"] == 100
    (b / "savepoints.json").write_text(json.dumps([{"tag": "s1", "step": 1, "state": "uploading", "planned_bytes": 200}]))
    assert led.usage()["added_bytes"] == 200                            #: an upload in flight is counted
    assert led.admit(100, who="a", what="s2")["fits"] and not led.admit(101, who="a", what="s2")["fits"]
    rows = [json.loads(x) for x in led.log_path.read_text().splitlines()]
    assert [r["fits"] for r in rows] == [False, True, False]


# the real SavepointMirror against a relay double that keeps the objects' bytes ---------------------------------------

SP = 1_000                                                              #: one save point's bytes in this test


class Relay:
    """Objects by prefix with their bytes; scripted failures: ``put_fail`` (bytes moved, verification failed),
    ``remove_fail`` (prefixes whose removal is refused), ``handoff_fail`` (units whose handoff fails)."""

    def __init__(self):
        self.objects, self.peak, self.put_fail, self.remove_fail, self.handoff_fail = {}, 0, set(), set(), set()

    def total(self):
        return sum(self.objects.values())

    def run_online(self, op, payload, timeout_s=0):
        if op == "put":
            prefix = payload["prefix"]
            sizes = {k: Path(v).stat().st_size for k, v in payload["files"].items()}
            self.objects[prefix] = sum(sizes.values())
            self.peak = max(self.peak, self.total())
            rec = {"relay": "r", "prefix": prefix, "files_sha256": {k: "x" for k in sizes}, "bytes": sizes,
                   "uploaded": sorted(sizes)}
            if prefix in self.put_fail:
                return {**rec, "verified": False, "error": "the verifying download failed"}
            return {**rec, "verified": True}
        if op == "remove":
            prefix = payload["record"]["prefix"]
            if prefix in self.remove_fail:
                return {"verified_absent": False, "error": "refused"}
            self.objects.pop(prefix, None)
            return {"verified_absent": True}
        raise AssertionError(op)


@pytest.fixture()
def relay(monkeypatch, tmp_path):
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization import train_driver as TD
    rl = Relay()
    monkeypatch.setattr(R, "run_online", rl.run_online)
    monkeypatch.setattr(TD, "handoff", lambda rec, scratch, listing, msg, newest, d=None: {
        "verified": not any(u in listing for u in rl.handoff_fail)})
    monkeypatch.setenv(PU.LOCK_ENV, str(tmp_path / "relay.lock"))
    return rl


def _unit(tmp_path, arm):
    from stages.teacher_parent_initialization import train_driver as TD
    out_dir, ev = tmp_path / "pod" / arm, tmp_path / "out" / arm / f"u_{arm}"
    out_dir.mkdir(parents=True)
    ev.mkdir(parents=True)
    return TD.SavepointMirror(f"u_{arm}", out_dir, ev, 100, f"root/{arm}/u_{arm}", attempt="A1")


def _save(m, step):
    ck = m.out_dir / "checkpoints" / f"step_{step:06d}" / "model"
    ck.mkdir(parents=True, exist_ok=True)
    #: each save point its own bytes, as real weights are: the ledger counts stored objects once per content
    (ck / "w.bin").write_bytes(f"{m.unit}:{step}:".encode().ljust(SP, b"\0"))
    (m.out_dir / "checkpoints" / "latest.txt").write_text(f"step_{step:06d}")


def _ledger(tmp_path, monkeypatch, capacity):
    led = PU.RelayLedger.create(tmp_path / "ledger.json", capacity_bytes=capacity,
                                roots=[tmp_path / "out/a", tmp_path / "out/b"], register=True)
    monkeypatch.setenv(PU.LEDGER_ENV, str(led.path))
    return led


def test_the_review_s_four_save_points_without_a_ledger(tmp_path, relay, monkeypatch):
    """The review's sequence on the real mirror (lock, no ledger): A1, B1, A2 with A's handoff failing, B2 -> FOUR
    save points on the relay at once."""
    monkeypatch.delenv(PU.LEDGER_ENV, raising=False)
    a, b = _unit(tmp_path, "a"), _unit(tmp_path, "b")
    for m, step in ((a, 10), (b, 10)):
        _save(m, step)
        m.mirror_once()
    relay.handoff_fail.add("u_a")
    _save(a, 20)
    a.mirror_once()
    _save(b, 20)
    b.mirror_once()
    assert relay.peak == 4 * SP


def test_with_the_ledger_the_same_sequence_never_passes_three_save_points(tmp_path, relay, monkeypatch):
    led = _ledger(tmp_path, monkeypatch, 3 * SP)
    a, b = _unit(tmp_path, "a"), _unit(tmp_path, "b")
    for m, step in ((a, 10), (b, 10)):
        _save(m, step)
        m.mirror_once()
    relay.handoff_fail.add("u_a")
    _save(a, 20)
    a.mirror_once()                                   #: A holds 2 (its handoff failed), B holds 1: 3 x SP
    _save(b, 20)
    got = b.mirror_once()                             #: B's next upload does not fit: deferred, never forced
    assert got["deferred"] and relay.total() == 3 * SP and relay.peak == 3 * SP
    assert (b.ev_unit / "relay_deferrals.jsonl").is_file()
    relay.handoff_fail.clear()                        #: A's next round finishes its own rotation first
    _save(a, 30)
    a.mirror_once()
    assert relay.peak <= 3 * SP and relay.total() <= 3 * SP
    b.mirror_once()                                   #: now B fits
    assert relay.peak <= 3 * SP
    assert [r["tag"] for r in b.records() if r.get("verified") and not r.get("removed")] == ["step_000020"]
    assert led.usage()["added_bytes"] == relay.total()                      #: the ledger IS the relay, in bytes


@pytest.mark.parametrize("failure", ["verify", "remove", "interrupted"])
def test_failed_uploads_removals_and_interrupted_rotations_stay_counted(tmp_path, relay, monkeypatch, failure):
    led = _ledger(tmp_path, monkeypatch, 3 * SP)
    a, b = _unit(tmp_path, "a"), _unit(tmp_path, "b")
    _save(a, 10)
    a.mirror_once()
    _save(b, 10)
    b.mirror_once()
    if failure == "verify":
        relay.put_fail.add("root/a/u_a/savepoints/step_000020")    #: bytes moved, the verifying download failed
        _save(a, 20)
        a.mirror_once()
    elif failure == "remove":
        relay.remove_fail.add("root/a/u_a/savepoints/step_000010")
        _save(a, 20)
        a.mirror_once()                                            #: step 10's removal refused: still held
    else:
        real = relay.run_online

        def dies(op, payload, timeout_s=0):                        #: the process ends mid-upload
            if op == "put":
                relay.objects[payload["prefix"]] = SP
                relay.peak = max(relay.peak, relay.total())
                raise KeyboardInterrupt
            return real(op, payload, timeout_s)
        monkeypatch.setattr(__import__("stages.teacher_parent_initialization.relay", fromlist=["x"]), "run_online",
                            dies)
        _save(a, 20)
        with pytest.raises(KeyboardInterrupt):
            a.mirror_once()
        monkeypatch.setattr(__import__("stages.teacher_parent_initialization.relay", fromlist=["x"]), "run_online",
                            real)
        assert a.records()[-1]["state"] == "uploading"             #: the intent outlives the process
    assert led.usage()["added_bytes"] == relay.total() == 3 * SP   #: the ledger counts exactly what is there
    _save(b, 20)
    assert b.mirror_once()["deferred"] and relay.peak == 3 * SP


def test_a_takeover_recomputes_the_holding_from_the_secured_records(tmp_path, relay, monkeypatch):
    led = _ledger(tmp_path, monkeypatch, 3 * SP)
    a, b = _unit(tmp_path, "a"), _unit(tmp_path, "b")
    for m in (a, b):
        _save(m, 10)
        m.mirror_once()
    relay.handoff_fail.add("u_a")
    _save(a, 20)
    a.mirror_once()
    #: a new pod: a fresh ledger over the same (taken-over) records sees the same bytes, none of them "free"
    fresh = PU.RelayLedger.create(tmp_path / "ledger2.json", capacity_bytes=3 * SP,
                                  roots=[tmp_path / "out/a", tmp_path / "out/b"], register=False)
    assert fresh.usage()["held_bytes"] == led.usage()["held_bytes"] == relay.total() == 3 * SP


def test_the_final_beside_another_unit_s_failed_rotation_frees_only_its_own_copies(tmp_path, relay, monkeypatch):
    """A's final while B holds two save points (B's handoff failed) and A one: A removes nothing of B's, keeps its own
    last recoverable save point, and is admitted only when the bytes fit (else it waits, then stops)."""
    from stages.single_operator_budget import train_driver as SD
    _ledger(tmp_path, monkeypatch, 3 * SP)
    a, b = _unit(tmp_path, "a"), _unit(tmp_path, "b")
    for m in (a, b):
        _save(m, 10)
        m.mirror_once()
    relay.handoff_fail.add("u_b")
    _save(b, 20)
    b.mirror_once()                                       #: B: 2 save points; A: 1 -> 3 x SP, the allowance
    row = {}
    with pytest.raises(SD.NoRelayRoom):
        SD.final_room("u_a", a.ev_unit, SP // 2, row)     #: a final of 0.5 SP does not fit, A has nothing to free
    assert row["final_room_made"]["kept"] == "step_000010" and row["final_room_made"]["freed"] == []
    assert relay.total() == 3 * SP                        #: nothing of B's touched
    relay.handoff_fail.clear()
    _save(b, 30)
    b.mirror_once()                                       #: B finishes its rotation: back to one save point
    row = {}
    SD.final_room("u_a", a.ev_unit, SP // 2, row)
    assert row["final_ledger"]["fits"]


def test_the_final_waits_outside_the_lock_then_stops_keeping_its_save_point(tmp_path, relay, monkeypatch):
    from stages.single_operator_budget import train_driver as SD
    calls = []
    monkeypatch.setattr(SD, "_secure_final", lambda *a, **k: (calls.append(1), (_ for _ in ()).throw(
        SD.NoRelayRoom("no room")))[1])
    c = Clock()
    row = {}
    with pytest.raises(SD.DriverError, match="no relay room for the final within its wait bound"):
        SD.secure_final("u_a", Path("m"), Path("o"), {}, Path("e"), "p", {}, row, room_wait_s=300, sleep=c.sleep,
                        clock=c)
    assert len(calls) > 2
    assert row["final_timing"]["terms"]["final_room_wait_s"] == 300 and row["final_timing"]["room_wait_seconds"] <= 300


# ---- review 2026-12-15: the bounded lock wait (P2) and one object priced once (P1-1) -------------------------------

def _hold_for(lock, hold, ready):
    with PU.relay_lock(lock):
        Path(ready).write_text("held")
        time.sleep(hold)


def _holder(tmp_path, hold):
    lock, ready = str(tmp_path / "relay.lock"), tmp_path / "held"
    p = mp.get_context("fork").Process(target=_hold_for, args=(lock, hold, str(ready)))
    p.start()
    t0 = time.time()
    while not ready.is_file() and time.time() - t0 < 10:
        time.sleep(0.005)
    return p, lock


def test_a_waiter_with_a_deadline_gives_up_at_the_deadline_not_at_the_release(tmp_path):
    """The review's measurement: a 0.1 s bound against a ~0.6 s hold. The blocking flock waited the whole hold; the
    bounded wait ends at its deadline (one poll at most past it) and records that it did not get the lock."""
    p, lock = _holder(tmp_path, 0.6)
    timing, t0 = {}, time.time()
    with pytest.raises(PU.RelayLockTimeout):
        with PU.relay_lock(lock, deadline=time.time() + 0.1, poll_s=0.02, timing=timing):
            pass
    waited = time.time() - t0
    assert 0.09 <= waited < 0.3 and timing["acquired"] is False
    p.join(5)
    with PU.relay_lock(lock, deadline=time.time() + 0.5):      #: the given-up wait left the lock free afterwards
        pass


def test_a_bounded_waiter_is_woken_at_the_release_and_a_free_lock_is_taken_at_once(tmp_path):
    p, lock = _holder(tmp_path, 0.3)
    timing, t0 = {}, time.time()
    with PU.relay_lock(lock, deadline=time.time() + 10, poll_s=5.0, timing=timing):
        got = time.time() - t0
    p.join(5)
    assert got < 1.0 and timing["acquired"] is True           #: woken at the release, not at the next 5 s poll
    t0 = time.time()
    with PU.relay_lock(lock, deadline=time.time()):           #: a deadline already reached still takes a free lock
        pass
    assert time.time() - t0 < 0.5


def test_a_stopped_waiter_gives_up(tmp_path):
    p, lock = _holder(tmp_path, 0.5)
    with pytest.raises(PU.RelayLockTimeout, match="stopped"):
        with PU.relay_lock(lock, stop=lambda: True, poll_s=0.01):
            pass
    p.join(5)


def _uncertain(tag, files, planned, *, tries=None):
    return {"tag": tag, "step": int(tag.split("_")[1]), "state": "uploading", "planned_bytes": planned,
            "files_sha256": files, **({"earlier_tries": tries} if tries else {})}


def test_a_retry_of_the_same_object_is_asked_only_what_it_adds(tmp_path):
    """P1-1: an uncertain save point counted at its planned bytes, then sent again to the same prefix with the same
    bytes, is asked 0 more; the same tag with OTHER bytes is a different object and asked in full."""
    u = tmp_path / "out/a/u_a"
    u.mkdir(parents=True)
    led = PU.RelayLedger.create(tmp_path / "ledger.json", capacity_bytes=250, roots=[tmp_path / "out/a"], register=True)
    (u / "savepoints.json").write_text(json.dumps([_uncertain("step_000020", {"w": "aa"}, 200)]))
    same = PU.object_key(u, "savepoint", "step_000020", PU.identity({"files_sha256": {"w": "aa"}}))
    other = PU.object_key(u, "savepoint", "step_000020", PU.identity({"files_sha256": {"w": "bb"}}))
    v = led.admit(200, who="u_a", what="save point step_000020", key=same)
    assert v["fits"] and v["asked_bytes"] == 0 and v["already_counted_bytes"] == 200 and v["after_bytes"] == 200
    v = led.admit(200, who="u_a", what="save point step_000020", key=other)
    assert not v["fits"] and v["asked_bytes"] == 200
    v = led.admit(201, who="u_a", what="save point step_000020 (larger)", key=same)
    assert v["asked_bytes"] == 1                                       #: only what it adds beyond what is counted


def test_an_earlier_try_of_other_bytes_stays_counted_until_confirmed_absent(tmp_path):
    u = tmp_path / "out/a/u_a"
    u.mkdir(parents=True)
    old = _uncertain("step_000020", {"w": "old"}, 200)
    rec = {**_uncertain("step_000020", {"w": "new"}, 200), "earlier_tries": [old]}
    (u / "savepoints.json").write_text(json.dumps([rec]))
    assert PU.occupancy([tmp_path / "out/a"])["bytes"] == 400           #: two objects may be at the prefix
    old["removed"] = {"verified_absent": True}
    (u / "savepoints.json").write_text(json.dumps([{**rec, "earlier_tries": [old]}]))
    assert PU.occupancy([tmp_path / "out/a"])["bytes"] == 200
    same = _uncertain("step_000020", {"w": "new"}, 200)                #: a try of the same bytes is the same object
    (u / "savepoints.json").write_text(json.dumps([{**rec, "earlier_tries": [same]}]))
    assert PU.occupancy([tmp_path / "out/a"])["bytes"] == 200
    led = PU.RelayLedger.create(tmp_path / "ledger.json", capacity_bytes=1, roots=[tmp_path / "out/a"], register=True)
    assert led.usage()["uncertain_bytes"] == 200 and led.note("probe", tag="x")["uncertain_bytes"] == 200


# ---- the cross-pod relay allocator (`relay_allocator`, maintainer brief 2026-12-31, third) --------------------------

class _Pod:
    """A pod's ledger as the allocator sees it: the unit holds ``baseline + added``; it admits an object only while
    ``added + n <= capacity`` (the real ledger's rule); a refused admission leaves it waiting."""

    def __init__(self, baseline=0, capacity=0):
        self.baseline, self.added, self.capacity, self.waiting, self.since = baseline, 0, capacity, False, None
        self.up, self.what, self.admitted = True, None, False

    def try_add(self, n, utc, what="save point"):
        if self.added + n <= self.capacity:
            self.added += n
            self.waiting, self.since, self.what, self.admitted = False, None, None, True
            return True
        self.waiting, self.since, self.what = True, self.since or utc, what
        return False

    def remove(self, n):
        self.added -= n

    def read(self):
        if not self.up:
            return {"ok": False, "error": "unreachable"}
        return {"ok": True, "held_bytes": self.baseline + self.added, "added_bytes": self.added,
                "capacity_bytes": self.capacity, "baseline_bytes": self.baseline, "uncertain_bytes": 0,
                "waiting": self.waiting, "waiting_since": self.since, "waiting_what": self.what,
                "admitted_since_set": self.admitted}

    def set(self, cap, *, if_added_le=None, why=""):
        if if_added_le is not None and self.added > if_added_le:
            return {"ok": True, "applied": False}
        self.capacity, self.waiting, self.since, self.what, self.admitted = cap, False, None, None, False
        return {"ok": True, "applied": True}


def _alloc(tmp_path, bases=None, slot=10, static=1, cap=None):
    from shared.pod import relay_allocator as RA
    bases = bases or {"a": 10, "b": 9, "c": 8}
    cap = cap if cap is not None else sum(bases.values()) + slot + static
    p = tmp_path / "alloc.json"
    RA.create(p, capacity_bytes=cap, slot_bytes=slot, static_reserved_bytes=static, bases=bases, basis={})
    for k in bases:
        RA.join(p, k, f"run_{k}", meta={"scr": str(tmp_path / k), "hard_cap_usd": 10.0})
    return p


def test_the_allocator_refuses_a_capacity_that_cannot_hold_every_base_and_the_slot(tmp_path):
    from shared.pod import relay_allocator as RA
    with pytest.raises(RA.AllocatorError, match="capacity"):
        RA.create(tmp_path / "x.json", capacity_bytes=36, slot_bytes=10, static_reserved_bytes=1,
                  bases={"a": 10, "b": 9, "c": 8}, basis={})
    p = _alloc(tmp_path)
    with pytest.raises(RA.AllocatorError, match="never replaced"):
        RA.create(p, capacity_bytes=99, slot_bytes=1, static_reserved_bytes=0, bases={"a": 1}, basis={})
    with pytest.raises(RA.AllocatorError, match="one pod per member"):
        RA.join(p, "a", "run_a2")


def test_one_slot_goes_to_the_member_waiting_longest_and_comes_back_only_within_its_base(tmp_path):
    from shared.pod import relay_allocator as RA
    p = _alloc(tmp_path)
    pods = {"a": _Pod(), "b": _Pod(), "c": _Pod()}
    RA.round_once(p, pods)
    assert {k: x.capacity for k, x in pods.items()} == {"a": 10, "b": 9, "c": 8}
    for k in pods:                                            #: the first save points fit each base
        assert pods[k].try_add({"a": 10, "b": 9, "c": 8}[k], "t0")
    assert not pods["b"].try_add(9, "t1") and not pods["a"].try_add(10, "t2")    #: both need a second copy
    got = RA.round_once(p, pods, now=0)
    assert got["slot_holder"] == "b" and pods["b"].capacity == 19 and pods["a"].capacity == 10
    assert pods["b"].try_add(9, "t3")                         #: b's new save point beside its old one
    RA.round_once(p, pods)
    assert RA.load(p)["slot_holder"] == "b"                   #: b holds two copies: the slot stays
    pods["b"].remove(9)                                       #: b's old save point removed and confirmed
    got = RA.round_once(p, pods)
    assert pods["b"].capacity == 9 and got["slot_holder"] == "a" and pods["a"].capacity == 20


def test_a_reclaim_never_shrinks_below_what_the_holder_admitted_meanwhile(tmp_path):
    from shared.pod import relay_allocator as RA
    p = _alloc(tmp_path)
    pods = {"a": _Pod(), "b": _Pod(), "c": _Pod()}
    RA.round_once(p, pods, now=0)
    pods["a"].try_add(10, "t0")
    pods["a"].try_add(10, "t1")
    RA.round_once(p, pods, now=0)
    assert RA.load(p)["slot_holder"] == "a"

    class Racing(_Pod):
        """a's final admitted between the allocator's read and its shrink."""
        def set(self, cap, *, if_added_le=None, why=""):
            self.added = 20
            return super().set(cap, if_added_le=if_added_le, why=why)
    r = Racing()
    r.baseline, r.added, r.capacity = 0, 10, 20
    pods["a"] = r
    pods["c"].try_add(8, "t2")
    pods["c"].try_add(8, "t3")                                #: c waits for a second object meanwhile
    got = RA.round_once(p, pods, now=RA.GRANT_GRACE_S + 1)    #: the grant is past its grace: a reclaim is tried
    assert any(x.get("result", {}).get("applied") is False for x in got["actions"])
    assert got["slot_holder"] == "a" and r.capacity == 20 and pods["c"].capacity == 8


def test_an_unused_grant_is_kept_through_its_grace_and_a_final_goes_first(tmp_path):
    """The unit asks again on its own cadence: a reclaim before it does would take the slot back before its use.
    A final waiting is granted before a save point that waited longer."""
    from shared.pod import relay_allocator as RA
    p = _alloc(tmp_path)
    pods = {"a": _Pod(), "b": _Pod(), "c": _Pod()}
    RA.round_once(p, pods, now=0)
    for k, n in (("a", 10), ("b", 9), ("c", 8)):
        pods[k].try_add(n, "t0")
    pods["a"].try_add(10, "2026-12-31T00:00:00Z")             #: a save point, waiting first
    pods["c"].try_add(5, "2026-12-31T00:05:00Z", what="final")
    got = RA.round_once(p, pods, now=0)
    assert got["slot_holder"] == "c" and pods["c"].capacity == 18
    got = RA.round_once(p, pods, now=60)                      #: c has not asked again yet: no reclaim
    assert got["slot_holder"] == "c" and pods["c"].capacity == 18
    assert pods["c"].try_add(5, "t1", what="final")           #: its final admitted beside its save point
    pods["c"].remove(8)                                       #: its save points retired after the final's handoff
    got = RA.round_once(p, pods, now=120)                     #: used and back within its base: reclaimed
    assert pods["c"].capacity == 8 and got["slot_holder"] == "a" and pods["a"].capacity == 20


def test_objects_a_lost_pod_left_stay_counted_for_a_fresh_session(tmp_path):
    """A session that does not take over the earlier one's records (its ledger's baseline 0) still has the relay's
    holding at its join counted: its pod's capacity is its limit less that holding."""
    from shared.pod import relay_allocator as RA
    p = tmp_path / "alloc.json"
    RA.create(p, capacity_bytes=50, slot_bytes=10, static_reserved_bytes=1, bases={"a": 10, "b": 9, "c": 8}, basis={})
    RA.join(p, "a", "run_a", meta={"held_at_launch_bytes": 7})
    pods = {"a": _Pod()}
    RA.round_once(p, pods, now=0)
    assert pods["a"].capacity == 3 and RA.load(p)["members"]["a"]["reading"]["effective_held_bytes"] == 7


def test_an_unreachable_holder_keeps_the_slot_and_an_ended_one_releases_it_only_within_its_base(tmp_path):
    from shared.pod import relay_allocator as RA
    p = _alloc(tmp_path)
    pods = {"a": _Pod(), "b": _Pod(), "c": _Pod()}
    RA.round_once(p, pods)
    pods["a"].try_add(10, "t0")
    pods["a"].try_add(10, "t1")
    RA.round_once(p, pods)
    pods["a"].up = False                                      #: its pod vanished mid-swap
    pods["c"].try_add(8, "t2")
    pods["c"].try_add(8, "t3")
    assert RA.round_once(p, pods)["slot_holder"] == "a" and pods["c"].capacity == 8
    RA.end(p, "a", "run_a", held_bytes=20)                    #: its secured records still show two copies
    assert RA.load(p)["slot_holder"] == "a"
    RA.end(p, "a", "run_a", held_bytes=10)                    #: a later reading: one copy
    doc = RA.load(p)
    assert doc["slot_holder"] is None and doc["members"]["a"]["active_run"] is None
    assert RA.round_once(p, {k: v for k, v in pods.items() if k != "a"})["slot_holder"] == "c"


def test_under_any_interleaving_the_relay_never_holds_more_than_the_capacity(tmp_path):
    """Random rounds of three pods: save points, finals, stalls (a copy held while uploading), removals, pods lost and
    back, rounds in between -- the bytes every pod holds never exceed the capacity less the reserve."""
    import random
    from shared.pod import relay_allocator as RA
    bases = {"a": 10, "b": 9, "c": 8}
    p = _alloc(tmp_path, bases=bases, slot=10, static=1)
    cap = RA.load(p)["capacity_bytes"] - 1
    rng = random.Random(20261231)
    pods = {k: _Pod() for k in bases}
    held = {k: [] for k in bases}                             #: objects each unit holds
    for i in range(4000):
        RA.round_once(p, {k: x for k, x in pods.items()}, now=i * 60.0)
        k = rng.choice(list(bases))
        x = pods[k]
        op = rng.random()
        if op < 0.4:                                          #: a new save point or a final (smaller)
            n = bases[k] if rng.random() < 0.8 else bases[k] // 2
            if x.try_add(n, f"t{i}"):
                held[k].append(n)
        elif op < 0.7 and len(held[k]) > 1:                   #: the older copy removed once the newer verified
            x.remove(held[k].pop(0))
        elif op < 0.8:
            x.up = not x.up
        assert sum(sum(v) for v in held.values()) <= cap, i
        assert not RA.invariant_problems(RA.load(p))


def test_the_pod_side_control_reads_waiting_and_guards_a_shrink(tmp_path):
    from shared.pod import relay_allocator as RA
    root = tmp_path / "out"
    root.mkdir()
    led = PU.RelayLedger.create(tmp_path / "ledger.json", capacity_bytes=5, roots=[root], register=True)
    lock = str(tmp_path / "ledger.json.lock")
    led.admit(9, who="u", what="save point")                  #: refused: logged, the unit waits
    r = RA.ctl_read(str(tmp_path / "ledger.json"), lock)
    assert r["waiting"] and r["waiting_what"] == "save point" and r["capacity_bytes"] == 5 and r["added_bytes"] == 0
    assert RA.ctl_set(str(tmp_path / "ledger.json"), lock, 15, why="grant")["applied"]
    r = RA.ctl_read(str(tmp_path / "ledger.json"), lock)
    assert not r["waiting"] and r["capacity_bytes"] == 15 and not r["admitted_since_set"]
    PU.RelayLedger(tmp_path / "ledger.json").admit(9, who="u", what="save point")
    assert RA.ctl_read(str(tmp_path / "ledger.json"), lock)["admitted_since_set"]
    assert RA.ctl_set(str(tmp_path / "ledger.json"), lock, 3, if_added_le=-1)["applied"] is False


def test_the_driver_sets_the_relay_lock_beside_its_ledger():
    import inspect
    from stages.depth_merge import train_driver as DTD
    src = inspect.getsource(DTD.main)
    assert "os.environ.setdefault(PU_LOCK_ENV, str(led) + \".lock\")" in src and "with relay_lock():" in src
