"""Model safety and capacity counting on the relay path (maintainer review of 08e8f625): a published object is never
deleted on the strength of stale evidence, a failed download or a foreign-bytes refusal (P1-A1, P1-A2); a refused retry
never lowers what an earlier try may hold, and a session's baseline never makes the ledger count less than the relay
gained (P1-B); no copy starts after its latest start, the relay lock free or not (P2).

`relay.py` runs for real over the in-memory stand-in of the hub's API (`fl_model_safety.Hub`, `Wiring`: every call
through `relay._main`, as its child process runs it). The before/after record of the same scenarios on the review base
is ``results/fl_model_safety.json`` (`test_the_record_...`).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pytest

from shared.pod import parallel_units as PU
from stages.depth_recurrence import fl_model_safety as FMS

REPO = Path(__file__).resolve().parents[5]
ARM = FMS.ARMS[0]


@pytest.fixture()
def wired(tmp_path):
    hub = FMS.Hub()
    w = FMS.Wiring(hub, tmp_path)
    yield hub, w
    w.restore()


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


W1, W2 = b"w" * 600, b"v" * 600                     #: two weights files (LFS: ``.safetensors``)


def _publish(hub, prefix: str, files: dict[str, bytes], **extra) -> dict:
    """A published object: its files, its LFS objects, its pointer naming them."""
    rec = {"prefix": prefix, "files_sha256": {k: _sha(v) for k, v in files.items()}, "verified": True, **extra}
    for k, v in files.items():
        hub.tree[f"{prefix}/{k}"] = v
        if k.endswith(FMS.LFS_SUFFIXES):
            hub.lfs[_sha(v)] = v
    hub.tree[f"{prefix}/{FMS.POINTER}"] = json.dumps(rec).encode()
    return rec


# ---- relay.py: what a published prefix means --------------------------------------------------------------------------

def test_probe_reads_the_published_record_and_says_whose_bytes_it_names(wired):
    from stages.teacher_parent_initialization import relay as R
    hub, _ = wired
    _publish(hub, "p/x", {"w.safetensors": W1}, tag="step_000010", step=10, attempt="A1")
    mine = R.probe("p/x", {"w.safetensors": _sha(W1)}, relay="r")
    assert mine["state"] == "complete" and mine["pointer_names_these_bytes"]
    assert mine["pointer_record"]["attempt"] == "A1" and mine["pointer_record"]["step"] == 10
    other = R.probe("p/x", {"w.safetensors": _sha(W2)}, relay="r")
    assert other["state"] == "foreign" and not other["pointer_names_these_bytes"] and other["pointer_record"]
    assert R.probe("p/y", {"w.safetensors": _sha(W1)}, relay="r")["pointer_record"] is None


def test_verify_tells_a_download_that_failed_from_bytes_that_differ(wired):
    from stages.teacher_parent_initialization import relay as R
    hub, _ = wired
    _publish(hub, "p/x", {"w.safetensors": W1})
    rec = {"relay": "r", "prefix": "p/x", "files_sha256": {"w.safetensors": _sha(W1)}}
    assert R.verify(rec)["outcome"] == "match"
    hub.faults.append({"call": "download", "match": "p/x/w.safetensors", "nth": [1], "error": "TimeoutError"})
    got = R.verify(rec)
    assert got["outcome"] == "error" and not got["verified"] and "TimeoutError" in got["error"]
    for err in ("PermissionError", "ConnectionError", "OSError"):
        hub.faults.append({"call": "download", "match": "p/x/w.safetensors", "nth": "all", "error": err})
        assert R.verify(rec)["outcome"] == "error"
        hub.faults.clear()
    hub.tree["p/x/w.safetensors"] = W2
    got = R.verify(rec)
    assert got["outcome"] == "mismatch" and got["mismatched"] == ["w.safetensors"]


def test_remove_refuses_a_prefix_that_publishes_other_files_and_takes_its_own(wired):
    from stages.teacher_parent_initialization import relay as R
    hub, _ = wired
    _publish(hub, "p/x", {"w.safetensors": W1})
    for rec in ({"relay": "r", "prefix": "p/x", "files_sha256": {}},               #: a foreign-bytes cleanup
                {"relay": "r", "prefix": "p/x", "files_sha256": {"w.safetensors": _sha(W2)}}):
        got = R.remove(rec, message="m", whole_prefix=True)
        assert not got["verified_absent"] and got["refused"] and got["published"]["files_sha256"]
    assert "p/x/w.safetensors" in hub.tree and _sha(W1) in hub.lfs
    got = R.remove({"relay": "r", "prefix": "p/x", "files_sha256": {"w.safetensors": _sha(W1)}}, message="m")
    assert got["verified_absent"] and not hub.under("p/x") and _sha(W1) not in hub.lfs


def test_put_never_writes_over_or_beside_a_record_of_other_files(wired, tmp_path):
    from stages.teacher_parent_initialization import relay as R
    hub, _ = wired
    _publish(hub, "p/x", {"w.safetensors": W1})
    f = tmp_path / "w.safetensors"
    f.write_bytes(W2)
    ptr = tmp_path / FMS.POINTER
    ptr.write_text(json.dumps({"files_sha256": {"w.safetensors": _sha(W2)}}))
    for files, flag in (({"w.safetensors": f}, True), ({FMS.POINTER: ptr}, False)):
        got = R.put(files, "p/x", message="m", relay="r", no_overwrite=flag)
        assert not got["verified"] and got["uploaded"] == [] and got["published"]
    assert hub.tree["p/x/w.safetensors"] == W1 and json.loads(hub.tree[f"p/x/{FMS.POINTER}"])["files_sha256"] == \
        {"w.safetensors": _sha(W1)}
    same = tmp_path / "same.json"
    same.write_text(json.dumps({"files_sha256": {"w.safetensors": _sha(W1)}, "handoff_tries": 2}))
    assert R.put({FMS.POINTER: same}, "p/x", message="m", relay="r")["verified"]   #: the same record, rewritten


# ---- the ledger: one object over its tries ----------------------------------------------------------------------------

def _try(state: str, ident: str = "a", n: int = 100) -> dict:
    r = {"files_sha256": {"w": ident}, "bytes": {"w": n}}
    return {"uncertain": {**r, "state": "uncertain"}, "refused": {**r, "refused": "quota", "verified": False},
            "held": {**r, "verified": True}, "removed": {**r, "verified": True, "removed": {"verified_absent": True}}
            }[state]


def _chain(*states: str, ident: str = "a") -> dict:
    tries = [_try(s, ident) for s in states]
    return {**tries[-1], **({"earlier_tries": tries[:-1]} if len(tries) > 1 else {})}


@pytest.mark.parametrize("states,want", [
    (("uncertain", "refused"), "uncertain"),                 #: the review's counterexample
    (("refused", "uncertain"), "uncertain"),
    (("uncertain", "refused", "uncertain", "refused"), "uncertain"),
    (("uncertain", "removed", "refused"), "removed"),
    (("removed", "uncertain"), "uncertain"),
    (("uncertain", "held"), "held"),
    (("held", "uncertain"), "held"),
    (("refused", "refused"), "refused"),
    (("uncertain", "refused", "held", "removed"), "removed"),
])
def test_a_refused_try_never_settles_what_an_earlier_try_may_hold(states, want, tmp_path):
    r = _chain(*states)
    assert PU.merged_state(r) == want
    d = tmp_path / "u"
    d.mkdir()
    (d / "savepoints.json").write_text(json.dumps([{**r, "tag": "step_000010", "prefix": "p/step_000010"}]))
    held = PU.occupancy([tmp_path])["bytes"]
    assert held == (100 if want in ("uncertain", "held") else 0)          #: counted once, never twice


def test_a_try_of_other_bytes_is_another_object_counted_on_its_own(tmp_path):
    r = {**_try("refused", "b"), "earlier_tries": [_try("uncertain", "a")]}
    d = tmp_path / "u"
    d.mkdir()
    (d / "savepoints.json").write_text(json.dumps([{**r, "tag": "t", "prefix": "p/t"}]))
    assert PU.occupancy([tmp_path])["bytes"] == 100 and PU.merged_state(r) == "refused"


def test_a_session_baseline_counts_an_uncertain_object_at_the_least_it_can_hold(tmp_path):
    d = tmp_path / "u"
    d.mkdir()
    (d / "final.json").write_text(json.dumps({**_try("uncertain"), "prefix": "p/final/x"}))
    (d / "savepoints.json").write_text(json.dumps([{**_try("held", "s"), "tag": "t", "prefix": "p/t"}]))
    led = PU.RelayLedger.create(tmp_path / "l.json", capacity_bytes=1000, roots=[tmp_path], register=True)
    base = json.loads(led.path.read_text())["baselines"][str(tmp_path)]
    assert base["bytes"] == 100 and base["uncertain_bytes_counted_from_the_start"] == 100
    assert led.usage()["added_bytes"] == 100            #: counted as this session's until it is settled


# ---- P2: the latest start ---------------------------------------------------------------------------------------------

def test_no_final_upload_starts_after_its_latest_start_with_the_lock_free(wired, tmp_path):
    from stages.single_operator_budget import train_driver as SD
    hub, w = wired
    u = FMS.Unit(tmp_path, ARM)
    model = u.final()
    alerts, row = [], {}
    with pytest.raises(SD.DriverError, match="latest start"):
        SD.secure_final(u.name, model, u.pod, u.cfg, u.ev, u.unit_prefix, u.dur, row, sleep=lambda s: None,
                        deadline=time.time() + 60, alert=alerts.append)
    assert not [c for c in hub.calls if c["call"] == "upload"] and not (u.ev / "final.json").is_file()
    assert alerts == [f"RELAY_NO_TIME_FOR_FINAL:{u.name}"] and row["final_timing"]["too_late"]


def test_a_zero_wait_with_time_enough_sends_the_final_at_once(wired, tmp_path):
    from stages.single_operator_budget import train_driver as SD
    hub, w = wired
    u = FMS.Unit(tmp_path, ARM)
    model = u.final()
    row = {}
    SD.secure_final(u.name, model, u.pod, u.cfg, u.ev, u.unit_prefix, u.dur, row, sleep=lambda s: None,
                    deadline=time.time() + 36_000, room_wait_s=0)
    assert u.final_json()["verified"] and u.final_json()["handoff"]["verified"]
    assert row["final_timing"]["lock_wait_seconds"] == 0 and row["final_timing"]["room_wait_seconds"] == 0


def test_a_retry_that_would_start_after_the_latest_start_is_never_sent(wired, tmp_path):
    from stages.single_operator_budget import train_driver as SD
    from stages.teacher_parent_initialization import train_driver as TD
    hub, w = wired
    u = FMS.Unit(tmp_path, ARM, dur={"final_put_wait_seconds": 0})
    model = u.final()
    t0 = [1_000_000.0]
    clock = lambda: t0[0]                                                       # noqa: E731
    deadline = t0[0] + TD.transfer_seconds(3300, u.dur) + u.dur["listing_timeout_seconds"] \
        + u.dur["closeout_reserve_seconds"] + 100                               #: 100 s to spare at the first try
    hub.faults.append({"call": "upload", "match": "/final/", "nth": [1], "error": "TimeoutError"})

    def sleep(s):
        t0[0] += 500                                                            #: the retry comes 500 s later
    with pytest.raises(SD.DriverError, match="latest start"):
        SD.secure_final(u.name, model, u.pod, u.cfg, u.ev, u.unit_prefix, u.dur, {}, sleep=sleep, clock=clock,
                        deadline=deadline)
    uploads = [c for c in hub.calls if c["call"] == "upload"]
    assert len(uploads) == 1 and uploads[0].get("fault") == "before"           #: the first try only


def test_a_save_point_upload_after_a_failure_respects_its_latest_start(wired, tmp_path):
    hub, w = wired
    u = FMS.Unit(tmp_path, ARM)
    u.save_point(1104)
    got = u.mirror().mirror_once(start_by=time.time() - 1)
    assert got["too_late"] and not [c for c in hub.calls if c["call"] == "upload"]


def test_the_upload_is_checked_again_after_the_room_was_made(wired, tmp_path, monkeypatch):
    """The admission can take time (the unit's own superseded save points removed for room): the latest start is
    checked again right before the put."""
    from stages.single_operator_budget import train_driver as SD
    hub, w = wired
    u = FMS.Unit(tmp_path, ARM)
    model = u.final()
    t0 = [1_000_000.0]
    real = SD.final_room

    def slow_room(*a, **k):
        t0[0] += 10_000                                    #: removals for room took long
        return real(*a, **k)
    monkeypatch.setattr(SD, "final_room", slow_room)
    with pytest.raises(SD.DriverError, match="latest start"):
        SD.secure_final(u.name, model, u.pod, u.cfg, u.ev, u.unit_prefix, u.dur, {}, sleep=lambda s: None,
                        clock=lambda: t0[0], deadline=t0[0] + 8_000)
    assert not [c for c in hub.calls if c["call"] == "upload"]


# ---- the takeover's own decisions ---------------------------------------------------------------------------------------

def test_the_published_final_is_taken_from_the_listing_before_its_prefix_is_read(tmp_path):
    """Listing first: the relay's published final settles a stale evidence copy even when its own prefix cannot be read
    (the reconciliation would keep it and stop the unit)."""
    import shutil
    from stages.single_operator_budget import train_driver as SD
    from stages.teacher_parent_initialization import train_driver as TD
    hub = FMS.Hub()
    w = FMS.Wiring(hub, tmp_path)
    try:
        u = FMS.Unit(tmp_path, ARM)
        u.save_point(8832)
        u.mirror().mirror_once()
        model = u.final()
        snap = tmp_path / "pulled" / u.name
        FMS.snapshot_at(w, lambda op, pl: op == "put" and "/final/" in pl.get("prefix", "")
                        and FMS.POINTER not in (pl.get("files") or {}), u.ev, snap)
        SD.secure_final(u.name, model, u.pod, u.cfg, u.ev, u.unit_prefix, u.dur, {}, sleep=lambda s: None)
        w.before_op = None
        prefix = u.final_json()["prefix"]
        shutil.rmtree(tmp_path / "pod")
        u2 = FMS.Unit(tmp_path, ARM, out="out2")
        shutil.rmtree(u2.ev)
        shutil.copytree(snap, u2.ev)
        FMS.age(u2.ev, 3600)
        hub.faults.append({"call": "tree", "match": prefix, "nth": "all", "error": "ConnectionError"})
        got = FMS.run_unit(u2, w)
        assert got["final_at_takeover"]["outcome"] == "adopted" and got["branch"] == ["evaluation:H-T",
                                                                                     "evaluation:H-N"]
        assert TD.final_is_published(u2.ev)
    finally:
        w.restore()


def test_a_restore_takes_the_published_save_point_over_the_evidence_s_in_flight_one(tmp_path):
    with_restore = FMS.stale_save_point_evidence(tmp_path, ARM, path="restore")
    assert with_restore["restored"] == "step_008832"
    assert with_restore["after_restore"] == {"verified": True, "handoff": True, "probes": 0,
                                             "found": "relay listing (the evidence saw it in flight)"}


def test_an_unreadable_listing_at_a_takeover_deletes_nothing_and_trains_nothing(wired, tmp_path):
    hub, w = wired
    u = FMS.Unit(tmp_path, ARM, dur={"listing_attempts": 1})
    u.final()
    (u.ev / "final.json").write_text(json.dumps({"state": "uploading", "prefix": f"{u.unit_prefix}/final/x",
                                                 "relay": "r", "files_sha256": {"model.safetensors": "0" * 64},
                                                 "bytes": {"model.safetensors": 3000}, "intent_epoch": 1.0}))
    import shutil
    shutil.rmtree(u.pod)
    hub.faults.append({"call": "tree", "match": "/final", "nth": "all", "error": "ConnectionError"})
    got = FMS.run_unit(u, w)
    assert got["result"].startswith("stopped") and "training" not in got["branch"]
    assert not [o for o in w.ops if o["op"] == "remove"]


# ---- every scenario of the review, on this tree -------------------------------------------------------------------------

def test_every_review_scenario_is_accepted_on_this_tree():
    doc = FMS.run(list(FMS.SCENARIOS))
    bad = {r["scenario"]: r["problems"] for r in doc["scenarios"] if not r["accepted"]}
    assert not bad, bad
    by = {r["scenario"]: r["arms"] for r in doc["scenarios"]}
    for arm in FMS.ARMS:
        a = by["published_final_stale_evidence_verify_timeout"][arm]
        assert a["takeover"]["final_at_takeover"]["outcome"] == "adopted" and a["first_session"]["final_problems"] == []
        rows = by["partial_then_quota_refused"][arm]["meter"]
        assert [(x["ledger_added_bytes"], x["relay_added_bytes"]) for x in rows[:2]] == [(2074, 800), (2074, 800)]
        assert by["published_save_point_foreign_bytes"][arm]["a2_record"]["found"]          #: adopted
        assert by["published_save_point_foreign_bytes_other_identity"][arm]["a2_record"]["conflict"]
        assert "RELAY_STATE_UNKNOWN" in by["complete_final_verify_unavailable"][arm]["takeover"]["marks"][0]


def test_the_record_shows_the_base_fails_every_counterexample_and_this_tree_none():
    doc = json.loads((REPO / "logs/stages/stage-1/depth_recurrence/results/fl_model_safety.json").read_text())
    assert doc["review_base"]["code_head"].startswith("08e8f625") and doc["fixed"]["clean"]
    assert {r["scenario"] for r in doc["comparison"]} == set(FMS.SCENARIOS)
    for r in doc["comparison"]:
        assert r["fixed_accepted"], r
        if r["counterexample"]:
            assert r["review_base_accepted"] is False, r
    for arm, p in doc["plans"].items():
        assert hashlib.sha256((REPO / p["path"]).read_bytes()).hexdigest() == p["sha256"]
