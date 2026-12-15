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
    """Listing first: the relay's published (and checked) final settles a stale evidence record of an earlier try of
    OTHER bytes even when that try's own prefix cannot be read (reconciling it first would keep it and stop the
    unit). A published final whose own files cannot be read is never adopted (the next test)."""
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
        SD.secure_final(u.name, model, u.pod, u.cfg, u.ev, u.unit_prefix, u.dur, {}, sleep=lambda s: None)
        other = f"{u.unit_prefix}/final/{'0' * 16}"
        stale = {"state": "uploading", "prefix": other, "relay": "r", "planned_bytes": 3000,
                 "files_sha256": {"model.safetensors": "0" * 64}, "bytes": {"model.safetensors": 3000},
                 "intent_utc": "2026-12-15T00:00:00Z", "intent_epoch": 1.0}
        shutil.rmtree(tmp_path / "pod")
        u2 = FMS.Unit(tmp_path, ARM, out="out2")
        shutil.rmtree(u2.ev)
        shutil.copytree(u.ev, u2.ev)
        (u2.ev / "final.json").write_text(json.dumps(stale))
        hub.faults.append({"call": "tree", "match": other, "nth": "all", "error": "ConnectionError"})
        got = FMS.run_unit(u2, w)
        assert got["final_at_takeover"]["outcome"] == "adopted" and got["branch"] == ["evaluation:H-T",
                                                                                     "evaluation:H-N"]
        assert TD.final_is_published(u2.ev)
    finally:
        w.restore()


def test_a_published_final_whose_files_cannot_be_read_is_neither_adopted_nor_retrained(tmp_path):
    import shutil
    from stages.single_operator_budget import train_driver as SD
    hub = FMS.Hub()
    w = FMS.Wiring(hub, tmp_path)
    try:
        u = FMS.Unit(tmp_path, ARM)
        u.save_point(8832)
        u.mirror().mirror_once()
        model = u.final()
        SD.secure_final(u.name, model, u.pod, u.cfg, u.ev, u.unit_prefix, u.dur, {}, sleep=lambda s: None)
        prefix = u.final_json()["prefix"]
        shutil.rmtree(tmp_path / "pod")
        u2 = FMS.Unit(tmp_path, ARM, out="out2")
        shutil.rmtree(u2.ev)
        u2.ev.mkdir(parents=True)                         #: no evidence of the final at all
        hub.faults.append({"call": "tree", "match": prefix, "nth": "all", "error": "ConnectionError"})
        w.ops.clear()
        got = FMS.run_unit(u2, w)
        assert got["result"].startswith("stopped") and got["branch"] == []
        assert not [o for o in w.ops if o["op"] == "remove"]
    finally:
        w.restore()


def test_a_restore_takes_the_published_save_point_over_the_evidence_s_in_flight_one(tmp_path):
    with_restore = FMS.stale_save_point_evidence(tmp_path, ARM, path="restore")
    assert with_restore["restored"] == "step_008832"
    #: one probe: the listed save point's files checked on the relay (LFS by the server's sha256, small files by their
    #: content) before it counts, then restored and re-hashed; never reconciled as uncertain
    assert with_restore["after_restore"] == {"verified": True, "handoff": True, "probes": 1,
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


# ---- review of 649a0034: an incomplete published checkpoint; an evidence-verified final the relay lacks ---------------

def test_a_restore_never_sends_a_unit_to_step_0_over_an_incomplete_published_checkpoint(tmp_path):
    """No evidence of the latest save point; the relay publishes step 8,832 without its trainer state: the restore
    STOPS (`CheckpointIncomplete`), never "nothing to restore"; with 7,728 still whole it restores 7,728 and records
    8,832 as not restorable. Nothing is deleted either way."""
    alone = FMS.listed_incomplete_checkpoint(tmp_path / "a", ARM, earlier=False)
    assert alone["restore"]["result"].startswith("stopped: CheckpointIncomplete") and not alone["removals"]
    assert alone["8832_left"]
    both = FMS.listed_incomplete_checkpoint(tmp_path / "b", ARM, earlier=True)
    assert both["restore"] == {"result": "restored", "tag": "step_007728", "not_restorable": ["step_008832"]}
    assert both["7728_kept"] and not both["removals"]


def test_a_restore_returns_none_only_for_a_listing_read_empty_and_refuses_one_it_cannot_read(wired, tmp_path):
    from stages.teacher_parent_initialization import train_driver as TD
    hub, _ = wired
    u = FMS.Unit(tmp_path, ARM, dur={"listing_attempts": 1})
    assert TD.restore_savepoint(u.ev, u.pod, u.unit_prefix, u.dur) is None              #: confirmed absent
    hub.faults.append({"call": "tree", "match": "/savepoints", "nth": "all", "error": "ConnectionError"})
    with pytest.raises(TD.ListingUnreadable):
        TD.restore_savepoint(u.ev, u.pod, u.unit_prefix, u.dur)


def test_the_evidence_s_incomplete_latest_checkpoint_never_removes_the_earlier_legal_one(tmp_path):
    """Both save points in the evidence, 7,728's removal pending, 8,832 incomplete on the relay: the takeover defers
    the removal (8,832 checked first), the restore takes 7,728 and marks 8,832 ``relay_incomplete``, and the mirror's
    next round keeps 7,728 -- 8,832 no longer supersedes it."""
    from stages.teacher_parent_initialization import train_driver as TD
    got = FMS.evidence_latest_checkpoint_incomplete(tmp_path, ARM)
    assert got["restore"]["tag"] == "step_007728" and got["8832_marked"]
    assert got["7728_kept"] and not got["removals_7728"]
    recs = json.loads((tmp_path / "out2" / FMS.Unit(tmp_path / "x", ARM).name / "savepoints.json").read_text())
    assert TD.last_durable_step(recs) == 7728
    r7 = next(r for r in recs if r["tag"] == "step_007728")
    assert not TD.superseded(r7, recs)


@pytest.mark.parametrize("lose", ["model.safetensors", "run_completion.json"])
def test_an_evidence_verified_final_the_relay_lacks_retires_nothing_and_is_repaired_or_recovered(tmp_path, lose):
    """The evidence's final verified and handed off; the relay lacks one of its files; 8,832's removal pending. The
    takeover checks the final first: 8,832 is not removed under it; the weights lost -> recovered from 8,832 (the
    final set aside, still counted); the completion record lost -> sent from the evidence's copy, then the final
    evaluates and only then are the save points retired. The ledger, registered before the takeover, never counts
    less than the relay gained."""
    got = FMS.evidence_verified_final_incomplete(tmp_path, ARM, lose=lose)
    assert not FMS.verdict("evidence_verified_final_" + ("weights_lost" if lose == "model.safetensors"
                                                         else "repairable"), got)
    assert not got["8832_removed_before_the_final_was_whole"] and not got["final_removals"]
    if lose == "model.safetensors":
        assert got["8832_kept"] and got["takeover"]["restored_step"] == 8832 and len(got["set_aside"]) == 1
    else:
        assert got["takeover"]["final_incomplete"]["outcome"] == "repaired" and all(got["final_after"]["files"].values())
    assert [(x["ledger_added_bytes"] >= x["relay_added_bytes"]) for x in got["meter"]] == [True, True]


def test_final_record_checks_the_evidence_s_final_on_the_relay_and_restore_final_does_not(wired, tmp_path):
    from stages.single_operator_budget import train_driver as SD
    from stages.teacher_parent_initialization import train_driver as TD
    hub, w = wired
    u = FMS.Unit(tmp_path, ARM)
    model = u.final()
    SD.secure_final(u.name, model, u.pod, u.cfg, u.ev, u.unit_prefix, u.dur, {}, sleep=lambda s: None)
    rec = u.final_json()
    assert TD.final_record(u.ev, u.unit_prefix, u.dur)[1] == "evidence"
    hub.tree.pop(f"{rec['prefix']}/config.json")
    with pytest.raises(TD.FinalIncomplete) as e:
        TD.final_record(u.ev, u.unit_prefix, u.dur)
    assert e.value.found[0]["source"] == "evidence" and e.value.found[0]["missing"] == ["config.json"]
    assert TD.final_record(u.ev, u.unit_prefix, u.dur, check=False)[1] == "evidence"     #: it downloads every file
    hub.faults.append({"call": "tree", "match": rec["prefix"], "nth": "all", "error": "ConnectionError"})
    with pytest.raises(TD.ListingUnreadable):
        TD.final_record(u.ev, u.unit_prefix, u.dur)


def test_a_repair_sends_only_the_still_missing_files_and_never_writes_over_a_path_that_holds_bytes(wired, tmp_path):
    from stages.single_operator_budget import train_driver as SD
    hub, w = wired
    u = FMS.Unit(tmp_path, ARM)
    model = u.final()
    SD.secure_final(u.name, model, u.pod, u.cfg, u.ev, u.unit_prefix, u.dur, {}, sleep=lambda s: None)
    rec = u.final_json()
    path = f"{rec['prefix']}/run_completion.json"
    hub.tree[path] = b"other bytes"                      #: the "missing" path now holds other bytes
    have = {"run_completion.json": str(u.pod / "run_completion.json")}
    w.ops.clear()
    got = SD._repair_final(u.name, rec, have, u.pod, u.ev, u.dur, {})
    assert not got["ok"] and got["check_before"]["mismatched"] == ["run_completion.json"]
    assert hub.tree[path] == b"other bytes" and not [o for o in w.ops if o["op"] == "put"]
    hub.tree.pop(path)
    got = SD._repair_final(u.name, rec, have, u.pod, u.ev, u.dur, {})
    assert got["ok"] and [o["files"] for o in w.ops if o["op"] == "put"] == [["run_completion.json"]]


def test_the_ledger_drops_files_the_relay_does_not_hold_from_baseline_and_usage_alike(tmp_path):
    """A verified final the baseline counted, then read to lack its weights (``relay_incomplete``): `rebase` takes them
    out of the baseline as `physical` takes them out of the usage (nothing added); sending them again (a repair)
    counts them as added; a save point removed since the start keeps the credit of its removal; a set-aside final is
    still counted."""
    d = tmp_path / "u"
    d.mkdir()
    fin = {"prefix": "p/final/x", "verified": True, "files_sha256": {"model.safetensors": "a" * 64, "c.json": "b" * 64},
           "bytes": {"model.safetensors": 1000, "c.json": 10}}
    sp = {"tag": "step_000010", "prefix": "p/s/10", "verified": True, "files_sha256": {"w.pt": "c" * 64},
          "bytes": {"w.pt": 500}}
    (d / "final.json").write_text(json.dumps(fin))
    (d / "savepoints.json").write_text(json.dumps([sp]))
    led = PU.RelayLedger.create(tmp_path / "l.json", capacity_bytes=10 ** 6, roots=[tmp_path], register=True)
    assert led.usage()["added_bytes"] == 0
    (d / "savepoints.json").write_text(json.dumps([{**sp, "removed": {"verified_absent": True}}]))
    assert led.usage()["added_bytes"] == -500                          #: a confirmed removal is credited
    (d / "final.json").write_text(json.dumps({**fin, "relay_incomplete": {"missing": ["model.safetensors"]}}))
    assert led.usage()["added_bytes"] == -1500                         #: before the rebase: the claim is gone
    led.rebase(tmp_path, why="test")
    assert led.usage()["added_bytes"] == -500                          #: the removal keeps its credit
    (d / "final.json").write_text(json.dumps(fin))                    #: repaired: the weights really sent now
    assert led.usage()["added_bytes"] == 500
    (d / "final.json").rename(d / "final_incomplete_20261215T000000Z.json")
    assert led.usage()["added_bytes"] == 500                           #: set aside, still on the relay, still counted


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


RECORDS = {"08e8f625": "logs/stages/stage-1/depth_recurrence/results/fl_model_safety.json",
           "a77acf57": "logs/stages/stage-1/depth_recurrence/results/fl_model_safety_a77acf57.json",
           "649a0034": "logs/stages/stage-1/depth_recurrence/results/fl_model_safety_649a0034.json"}


@pytest.mark.parametrize("base", sorted(RECORDS))
def test_each_review_s_record_shows_its_base_fails_its_counterexamples_and_the_fix_none(base):
    """Each review's before/after record (``--review-base``): its own scenarios all ran on both trees; every one of
    them passes on the fixed tree, and the review base fails each of that review's counterexamples."""
    doc = json.loads((REPO / RECORDS[base]).read_text())
    assert doc["review_base"]["code_head"].startswith(base) and doc["fixed"]["clean"]
    mine = set(FMS.ROUNDS[base])
    assert mine <= {r["scenario"] for r in doc["comparison"]} <= set(FMS.SCENARIOS)
    for r in doc["comparison"]:
        assert r["fixed_accepted"], r
        if r["scenario"] in mine and r["scenario"] in FMS.COUNTEREXAMPLES:
            assert r["review_base_accepted"] is False, r
    for arm, p in doc["plans"].items():
        assert hashlib.sha256((REPO / p["path"]).read_bytes()).hexdigest() == p["sha256"]


# ---- review of a77acf57: the trajectory a resumed final really continues ------------------------------------------------

def _steps(lo: int, hi: int, every: int = 100, **extra) -> list[dict]:
    return [{"event": "train_step", "step": s, "loss": float(s), **extra} for s in range(lo, hi + 1, every)]


def _marker(attempt, step, source=None):
    return {"event": "resume_source", "attempt": attempt, "step": step, "source_attempt": source,
            "checkpoint_identity": f"id-{source}-{step}" if step else None}


def test_the_effective_trajectory_keeps_only_the_steps_the_final_continues():
    from stages.teacher_modes.a1_units import effective_trajectory
    log = ([_marker("A1", 0)] + _steps(100, 1100) + [{"event": "checkpoint_saved", "step": 1104}] + _steps(1200, 1600)
           + [_marker("A2", 1104, "A1"), {"event": "resume_loaded", "step": 1104}] + _steps(1200, 2200)
           + [{"event": "checkpoint_saved", "step": 2208}] + _steps(2300, 2500)
           + [_marker("A3", 2208, "A2"), {"event": "resume_loaded", "step": 2208}] + _steps(2300, 3000))
    t = effective_trajectory(log)
    steps = [r["step"] for r in t["rows"] if r["event"] == "train_step"]
    assert steps == list(range(100, 1101, 100)) + list(range(1200, 2201, 100)) + list(range(2300, 3001, 100))
    assert t["abandoned_step_rows"] == 5 + 3 and not t["gaps"]            #: A1's 1200-1600, A2's 2300-2500
    assert [(g["attempt"], g["counts_up_to_step"]) for g in t["segments"]] == [("A1", 1104), ("A2", 2208), ("A3", None)]


def test_a_checkpoint_of_the_same_step_from_another_attempt_switches_the_trajectory_or_leaves_a_gap():
    from stages.teacher_modes.a1_units import effective_trajectory
    base = ([_marker("A1", 0)] + _steps(100, 1100) + [_marker("A2", 1104, "A1")] + _steps(1200, 2200)
            + [_marker("A3", 1104, "A1")] + _steps(1200, 2200, loss_tag="A3"))
    t = effective_trajectory(base + [_marker("A4", 2208, "A3")] + _steps(2300, 2400))
    used = [r for r in t["rows"] if r["event"] == "train_step" and 1104 < r["step"] <= 2208]
    assert used and all(r.get("loss_tag") == "A3" for r in used)           #: A3's 2,208 resumed: A2's run abandoned
    assert t["abandoned_step_rows"] == 11
    gap = effective_trajectory(base + [_marker("A4", 2208, "A9")] + _steps(2300, 2400))
    assert gap["gaps"] == [{"to_step": 2208, "source_attempt": "A9", "resumed_by": "A4",
                            "why": "the checkpoint's own trajectory is not in this log"}]
    assert [r["step"] for r in gap["rows"] if r["event"] == "train_step"] == [2300, 2400]   #: never another's rows


def test_a_log_without_markers_or_resumes_is_read_unchanged_and_a_bare_resume_drops_the_steps_past_it():
    from stages.teacher_modes.a1_units import effective_trajectory
    plain = _steps(10, 9700, every=10)
    assert effective_trajectory(plain)["rows"] == plain
    legacy = _steps(100, 1600) + [{"event": "resume_loaded", "step": 1104}] + _steps(1200, 2000)
    t = effective_trajectory(legacy)
    assert [r["step"] for r in t["rows"] if r["event"] == "train_step"] == list(range(100, 1101, 100)) + \
        list(range(1200, 2001, 100)) and t["abandoned_step_rows"] == 5


def test_the_resume_marker_names_the_checkpoint_actually_restored(tmp_path):
    from stages.single_operator_budget import train_driver as SD
    row = {"restored_savepoint": {"tag": "step_008832", "step": 8832, "checkpoint_identity": "abc",
                                  "source_attempt": "A1", "resume_identity_sha256": "r" * 64, "found": "relay listing"}}
    m = SD.resume_marker(row, tmp_path / "ev", tmp_path, "A2", 8832)
    got = json.loads((tmp_path / "train_log.jsonl").read_text().splitlines()[-1])
    assert got == m and (m["attempt"], m["step"], m["source_attempt"], m["checkpoint_identity"]) == \
        ("A2", 8832, "A1", "abc") and m["resume_identity_sha256"] == "r" * 64
    assert SD.resume_marker({}, tmp_path / "ev", tmp_path, "A1", 0)["source"] == "initialization"


def test_the_loss_curve_and_the_training_statistics_read_the_effective_trajectory(tmp_path):
    from stages.depth_recurrence import v3_mse_result as V
    from stages.teacher_modes import a1_units as AU
    rows = ([_marker("A1", 0)] + _steps(100, 1100, seconds=1.0, kd_positions=1) + _steps(1200, 1600, seconds=9.0,
                                                                                         kd_positions=1)
            + [_marker("A2", 1104, "A1"), {"event": "resume_loaded", "step": 1104}]
            + _steps(1200, 2000, seconds=1.0, kd_positions=1))
    (tmp_path / "train").mkdir()
    (tmp_path / "train" / "train_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    tr = V.training(tmp_path)
    assert [c["step"] for c in tr["curve"]] == list(range(100, 1101, 100)) + list(range(1200, 2001, 100))
    assert tr["trajectory"]["abandoned_step_rows"] == 5 and tr["step_seconds"]["max"] == 1.0
    tel = AU.train_telemetry(tmp_path / "train")
    assert tel["logged_steps"] == 20 and tel["trajectory"]["abandoned_step_rows"] == 5
