"""The relay path's reliability fixes (maintainer review 2026-12-15): P1-1 (an uncertain upload never blocks the
ledger for good, and is never priced twice), P1-2 (no arm's final waits on another arm's removal or handoff), P2 (a
final's wait for the relay lock is bounded), and the process that ends mid-upload.

Three layers, each with its own double and nothing on the network:

* `relay.py`'s own `put` / `probe` / `verify` / `remove` against a fake hub (`FakeHub`: paths, LFS objects that
  outlive their paths, git blob ids for small files);
* the driver's mirror, reconcile, retries and settle (`train_driver`), the final (`single_operator_budget.
  train_driver`) and the pair's capacity (`session.pair_relay_need`), against the rehearsal's relay double
  (`fl_relay_rehearsal.RelayDouble`, faults by rule);
* the pair coordinator's settle of an ended arm (`pair_driver.run`, fake children).

The two-process, real-lock, real-ledger replay of every scenario is `fl_relay_rehearsal.py` (its record:
``results/fl_relay_rehearsal.json``); `test_the_rehearsal_s_record_accepts_every_scenario` reads it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import pytest

from shared.pod import parallel_units as PU

REPO = Path(__file__).resolve().parents[5]
ARMS = ("depth_loop_rfl_mse", "depth_loop_ufl_mse")


# ---- relay.py against a fake hub ----------------------------------------------------------------------------------

class _Lfs:
    def __init__(self, sha, size):
        self.sha256, self.size = sha, size


class _File:
    def __init__(self, path, data: bytes):
        self.path, self.size = path, len(data)
        if len(data) > 100:
            self.lfs, self.blob_id = _Lfs(hashlib.sha256(data).hexdigest(), len(data)), None
        else:
            self.lfs = None
            self.blob_id = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class _LfsObj:
    def __init__(self, oid, size):
        self.file_oid, self.size = oid, size


class FakeHub:
    """The hub's tree (path -> bytes) and LFS store (sha256 -> bytes): a deleted path's LFS object stays until it is
    permanently deleted; uploads and commits are recorded."""

    def __init__(self, tmp: Path):
        self.tree, self.lfs, self.uploads, self.tmp = {}, {}, [], tmp

    def api(self, token=None):
        hub = self

        class Api:
            def get_paths_info(self, repo, paths, repo_type=None):
                return [_File(p, hub.tree[p]) for p in paths if p in hub.tree]

            def list_repo_tree(self, repo, path_in_repo=None, recursive=True, repo_type=None):
                from huggingface_hub.errors import EntryNotFoundError
                pre = (path_in_repo or "").rstrip("/") + "/" if path_in_repo else ""
                out = [_File(p, d) for p, d in sorted(hub.tree.items()) if p.startswith(pre)]
                if path_in_repo and not out:
                    raise EntryNotFoundError("no such path")
                return out

            def list_lfs_files(self, repo):
                return [_LfsObj(o, len(d)) for o, d in hub.lfs.items()]

            def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type=None, commit_message=None):
                data = Path(path_or_fileobj).read_bytes()
                hub.tree[path_in_repo] = data
                if len(data) > 100:
                    hub.lfs[hashlib.sha256(data).hexdigest()] = data
                hub.uploads.append(path_in_repo)

            def create_commit(self, repo, operations, commit_message=None, repo_type=None):
                for op in operations:
                    hub.tree.pop(op.path_in_repo, None)

            def permanently_delete_lfs_files(self, repo, objs, rewrite_history=True):
                for o in objs:
                    hub.lfs.pop(o.file_oid, None)
        return Api()

    def download(self, repo, path, repo_type=None, token=None, cache_dir=None, force_download=False):
        p = Path(cache_dir) / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.tree[path])
        return str(p)


@pytest.fixture()
def hub(monkeypatch, tmp_path):
    import huggingface_hub
    from aadistill.runtime import hub_capacity
    h = FakeHub(tmp_path)
    monkeypatch.setattr(huggingface_hub, "HfApi", h.api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", h.download)
    monkeypatch.setattr(hub_capacity, "would_accept", lambda repo, sizes, token: argparse.Namespace(accepted=True))
    return h


def _files(tmp: Path, **content) -> dict[str, Path]:
    out = {}
    for k, v in content.items():
        p = tmp / "local" / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(v)
        out[k] = p
    return out


W, S = b"w" * 500, b"{}"                     #: a weights file (LFS) and a small JSON (a git blob)


def test_put_sends_only_what_the_relay_lacks_and_a_retry_after_a_lost_answer_sends_nothing(hub, tmp_path):
    from stages.teacher_parent_initialization import relay as R
    f = _files(tmp_path, **{"w.bin": W, "s.json": S})
    hub.tree["p/x/w.bin"] = W                                   #: a partial earlier try: the weights are there
    got = R.put(f, "p/x", message="m", relay="r")
    assert got["verified"] and got["uploaded"] == ["s.json"] and got["present"] == ["w.bin"]
    again = R.put(f, "p/x", message="m", relay="r", expected={k: R.sha256_file(v) for k, v in f.items()})
    assert again["verified"] and again["uploaded"] == [] and hub.uploads == ["p/x/s.json"]


def test_put_never_writes_over_other_bytes_when_told_not_to(hub, tmp_path):
    from stages.teacher_parent_initialization import relay as R
    f = _files(tmp_path, **{"w.bin": W, "s.json": S})
    hub.tree["p/x/w.bin"] = b"v" * 500                          #: another attempt's weights at this prefix
    hub.tree["p/x/s.json"] = b"[]"                              #: and another small file (no LFS sha: its blob id)
    got = R.put(f, "p/x", message="m", relay="r", no_overwrite=True)
    assert not got["verified"] and got["foreign"] == ["s.json", "w.bin"] and got["uploaded"] == [] and not hub.uploads
    assert R.put(f, "p/x", message="m", relay="r")["verified"]  #: without the flag it overwrites (the old behaviour)


def test_probe_reads_absent_partial_complete_and_foreign(hub, tmp_path):
    from stages.teacher_parent_initialization import relay as R
    want = {"w.bin": hashlib.sha256(W).hexdigest(), "s.json": hashlib.sha256(S).hexdigest()}
    sizes = {"w.bin": len(W), "s.json": len(S)}
    assert R.probe("p/x", want, sizes, relay="r")["state"] == "absent"
    hub.lfs[want["w.bin"]] = W                                   #: an LFS transfer whose commit never came
    got = R.probe("p/x", want, sizes, relay="r")
    assert got["state"] == "partial" and got["held_bytes"] == len(W)
    hub.tree["p/x/w.bin"] = W
    assert R.probe("p/x", want, sizes, relay="r")["state"] == "partial"
    hub.tree["p/x/s.json"] = S
    assert R.probe("p/x", want, sizes, relay="r")["state"] == "complete"
    hub.tree["p/x/record.json"] = b"{}"                          #: its own pointer is not foreign
    assert R.probe("p/x", want, sizes, relay="r")["state"] == "complete"
    hub.tree["p/x/other.bin"] = W
    assert R.probe("p/x", want, sizes, relay="r")["state"] == "foreign"
    del hub.tree["p/x/other.bin"]
    hub.tree["p/x/w.bin"] = b"v" * 500
    assert R.probe("p/x", want, sizes, relay="r")["state"] == "foreign"
    hub.tree["p/x/w.bin"] = W
    hub.tree["p/x/s.json"] = b"[]"                               #: a small file of the same size, other content
    got = R.probe("p/x", want, sizes, relay="r")
    assert got["state"] == "foreign" and got["files"]["s.json"]["matches"] is False             #: content, not size
    assert got["files"]["w.bin"]["checked_by"] == "the server's LFS sha256"                      #: no weights fetched


def test_verify_downloads_and_rehashes_without_uploading(hub, tmp_path):
    from stages.teacher_parent_initialization import relay as R
    hub.tree.update({"p/x/w.bin": W, "p/x/s.json": S})
    rec = {"relay": "r", "prefix": "p/x", "files_sha256": {"w.bin": hashlib.sha256(W).hexdigest(),
                                                           "s.json": hashlib.sha256(S).hexdigest()}}
    assert R.verify(rec)["verified"] and not hub.uploads
    hub.tree["p/x/s.json"] = b"[]"
    assert not R.verify(rec)["verified"]


def test_a_whole_prefix_removal_takes_every_file_and_the_intended_objects_no_path_names(hub, tmp_path):
    from stages.teacher_parent_initialization import relay as R
    w2 = b"q" * 500
    hub.tree.update({"p/x/w.bin": W, "p/x/stray.bin": w2, "p/y/w.bin": b"k" * 500})
    hub.lfs.update({hashlib.sha256(W).hexdigest(): W, hashlib.sha256(w2).hexdigest(): w2,
                    hashlib.sha256(b"z" * 500).hexdigest(): b"z" * 500,     #: an intended object without a path
                    hashlib.sha256(b"k" * 500).hexdigest(): b"k" * 500})
    rec = {"relay": "r", "prefix": "p/x", "files_sha256": {"w.bin": hashlib.sha256(W).hexdigest(),
                                                           "z.bin": hashlib.sha256(b"z" * 500).hexdigest()}}
    plain = R.remove(dict(rec), message="m")                    #: the old call: the record's files only
    assert plain["verified_absent"] and "p/x/stray.bin" in hub.tree
    got = R.remove(dict(rec), message="m", whole_prefix=True)
    assert got["verified_absent"] and not [p for p in hub.tree if p.startswith("p/x/")]
    assert hashlib.sha256(w2).hexdigest() not in hub.lfs and hashlib.sha256(b"z" * 500).hexdigest() not in hub.lfs
    assert "p/y/w.bin" in hub.tree and hashlib.sha256(b"k" * 500).hexdigest() in hub.lfs     #: another object stays


def test_an_upload_child_ends_with_the_process_that_started_it():
    """A put's child process never outlives the driver that recorded its intent (`relay._die_with_parent`): a later
    reading of the relay is never raced by an orphaned uploader."""
    import subprocess
    import sys
    from stages.teacher_parent_initialization import relay as R
    code = (f"import os,sys,subprocess,time;sys.path[:0]={[str(REPO / p) for p in ('src', 'scripts', 'scripts/stages/stage-1')]!r};"
            "from stages.teacher_parent_initialization import relay as R;"
            "c=subprocess.Popen([sys.executable,'-c','import sys,time;sys.path[:0]='+repr(sys.path[:3])+';"
            "from stages.teacher_parent_initialization import relay as R;R._die_with_parent();time.sleep(30)'],"
            "env={**os.environ,R.PARENT_ENV:str(os.getpid())});print(c.pid,flush=True);time.sleep(1.0);os._exit(0)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    child = int(out.stdout.split()[0])
    t0 = time.time()
    while time.time() - t0 < 10:
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        os.kill(child, 9)
        pytest.fail("the upload child outlived its parent")
    assert R.PARENT_ENV == "AADISTILL_RELAY_PARENT_PID"


# ---- the driver against the rehearsal's relay double ----------------------------------------------------------------

@pytest.fixture()
def double(monkeypatch, tmp_path):
    from stages.depth_recurrence import fl_relay_rehearsal as FR
    from stages.teacher_modes import a1_units as AU
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization import train_driver as TD
    rl = FR.RelayDouble(tmp_path / "relay")
    rl.seed({})
    monkeypatch.setattr(R, "run_online", rl.run_online)
    monkeypatch.setattr(R, "sha256_file", FR.standin_sha)
    monkeypatch.setattr(R, "_repo", lambda relay=None: "relay-double")
    monkeypatch.setattr(TD, "_sleep", lambda s: None)
    monkeypatch.setattr(AU, "completion", lambda o, config=None, steps=None: (Path(o) / "run_completion.json", None))
    monkeypatch.setenv(PU.LOCK_ENV, str(tmp_path / "relay.lock"))
    monkeypatch.setenv(PU.LEDGER_ENV, "")
    rl.faults = lambda rules: (tmp_path / "relay" / "faults.json").write_text(json.dumps(rules))
    rl.state = lambda: json.loads((tmp_path / "relay" / "state.json").read_text())
    rl.log = lambda: [json.loads(x) for x in (tmp_path / "relay" / "log.jsonl").read_text().splitlines()] \
        if (tmp_path / "relay" / "log.jsonl").is_file() else []
    return rl


DUR = {"handoff_attempts": 1, "handoff_wait_seconds": 0, "listing_attempts": 1, "listing_wait_seconds": 0,
       "listing_timeout_seconds": 5, "upload_floor_bytes_per_second": 1e9, "download_floor_bytes_per_second": 1e9,
       "transfer_margin": 1.0, "closeout_reserve_seconds": 0, "uncertain_settle_seconds": 0, "upload_retry_seconds": 0,
       "removal_retry_seconds": 0, "final_put_wait_seconds": 0}
SPB = 3 << 20                                     #: a save point's weights here (an LFS object)


class Unit:
    def __init__(self, tmp: Path, name: str, monkeypatch, capacity: int | None = None, **dur):
        from stages.teacher_parent_initialization import train_driver as TD
        self.name, self.pod, self.ev = name, tmp / "pod" / name, tmp / "out" / name / name
        self.pod.mkdir(parents=True, exist_ok=True)
        self.ev.mkdir(parents=True, exist_ok=True)
        self.alerts: list = []
        self.dur = {**TD.DURABILITY, **DUR, **dur}
        self.m = TD.SavepointMirror(name, self.pod, self.ev, 100, f"root/{name}", d=self.dur, attempt="A1",
                                    alert=self.alerts.append)
        if capacity is not None:
            led = PU.RelayLedger.create(tmp / "ledger.json", capacity_bytes=capacity, roots=[tmp / "out" / name],
                                        register=True)
            monkeypatch.setenv(PU.LEDGER_ENV, str(led.path))
            self.ledger = led

    def save(self, step: int, rounds: int = 1):
        ck = self.pod / "checkpoints" / f"step_{step:06d}"
        (ck / "model").mkdir(parents=True, exist_ok=True)
        with open(ck / "model" / "w.safetensors", "wb") as f:
            f.truncate(SPB)
        (ck / "resume_identity.json").write_text("{}")
        (self.pod / "checkpoints" / "latest.txt").write_text(f"step_{step:06d}")
        for old in sorted((self.pod / "checkpoints").glob("step_*"))[:-1]:
            import shutil
            shutil.rmtree(old)
        return [self.m.mirror_once() for _ in range(rounds)]

    def records(self):
        return {r["tag"]: r for r in self.m.records()}


def test_a_failed_upload_is_sent_again_to_the_same_prefix_and_asked_nothing_more(tmp_path, double, monkeypatch):
    """P1-1's counterexample in one unit: the save point's put times out after every byte (its answer lost); the next
    round sends it again -- nothing is uploaded twice, the ledger asks 0, the save point verifies and hands off."""
    u = Unit(tmp_path, "u", monkeypatch, capacity=2 * SPB + 10_000)
    u.save(10)
    double.faults([{"op": "put", "match": "root/u/savepoints/step_000020", "mode": "timeout_after", "nth": [1]}])
    first, second = u.save(20, rounds=2)
    assert first["state"] == "uncertain" and first["files_sha256"] and second["verified"]
    put = [x for x in double.log() if x["op"] == "put" and x["prefix"].endswith("step_000020")
           and x.get("uploaded") != ["record.json"]]
    assert [x["uploaded"] for x in put] == [["model/w.safetensors", "resume_identity.json"], []]
    asks = [json.loads(x) for x in u.ledger.log_path.read_text().splitlines() if "step_000020" in x]
    assert [a["asked_bytes"] for a in asks] == [SPB + 2, 0] and all(a["fits"] for a in asks)
    recs = u.records()
    assert recs["step_000020"]["handoff"]["verified"] and (recs["step_000010"]["removed"] or {})["verified_absent"]
    assert recs["step_000020"]["earlier_tries"][0]["files_sha256"] == recs["step_000020"]["files_sha256"]
    assert any(a.startswith("RELAY_UPLOAD_UNCERTAIN:u:step_000020") for a in u.alerts)


def test_an_uncertain_object_a_newer_save_point_overtakes_is_recovered_when_complete(tmp_path, double, monkeypatch):
    u = Unit(tmp_path, "u", monkeypatch, capacity=2 * SPB + 10_000)
    u.save(10)
    double.faults([{"op": "put", "match": "root/u/savepoints/step_000020", "mode": "timeout_after", "nth": [1]},
                   {"op": "put", "match": "root/u/savepoints/step_000020", "mode": "timeout_before", "nth": [2]}])
    u.save(20, rounds=2)                                           #: complete on the relay, never verified
    assert u.records()["step_000020"]["state"] == "uncertain"
    u.save(30)                                                     #: 20's local files are gone now (keep_last 1)
    recs = u.records()
    assert recs["step_000020"]["recovered"] and recs["step_000020"]["handoff"]["verified"]
    assert recs["step_000020"]["reconciled"][-1]["outcome"] == "verified"
    assert recs["step_000030"]["handoff"]["verified"] and recs["step_000020"]["removed"]["verified_absent"]
    assert sum(1 for x in double.log() if x["op"] == "put" and x["prefix"].endswith("step_000020")
               and x.get("uploaded") and x["uploaded"] != ["record.json"]) == 1      #: its bytes were sent once


def test_an_uncertain_partial_object_is_cleaned_only_once_settled_and_never_while_unreadable(tmp_path, double,
                                                                                             monkeypatch):
    u = Unit(tmp_path, "u", monkeypatch, capacity=3 * SPB, uncertain_settle_seconds=3600)
    u.save(10)
    double.faults([{"op": "put", "match": "root/u/savepoints/step_000020", "mode": "timeout_partial", "nth": [1]},
                   {"op": "put", "match": "root/u/savepoints/step_000020", "mode": "timeout_before", "nth": [2]},
                   {"op": "probe", "match": "root/u/savepoints/step_000020", "mode": "unreadable", "nth": [1]}])
    u.save(20, rounds=2)
    u.save(30)                                                     #: probe unreadable: kept, nothing deleted
    r = u.records()["step_000020"]
    assert r["reconciled"][-1]["state"] == "unreadable" and "removed" not in r
    assert not any(x["op"] == "remove" and x["prefix"].endswith("step_000020") for x in double.log())
    assert any(a.startswith("RELAY_STATE_UNKNOWN:u:step_000020") for a in u.alerts)
    u.m.mirror_once()                                              #: readable, partial, not settled: kept
    r = u.records()["step_000020"]
    assert r["reconciled"][-1]["state"] == "partial" and r["reconciled"][-1]["outcome"] == "kept"
    assert PU.occupancy([tmp_path / "out" / "u"])["bytes"] >= SPB  #: still counted
    from stages.teacher_parent_initialization import train_driver as TD
    recs = u.m.records()
    rec = next(x for x in recs if x["tag"] == "step_000020")
    st = TD.reconcile(rec, d=u.dur, scratch=u.pod, recover=False, message="m", now=time.time() + 7200)
    assert st["outcome"] == "removed" and rec["removed"]["verified_absent"]
    assert not [p for p in double.state()["paths"] if "step_000020" in p]


def test_a_rotation_whose_uploads_keep_failing_is_reported_stalled(tmp_path, double, monkeypatch):
    """The monitor reports two save points in a row that did not become durable, whatever the cause -- here failed
    uploads, not deferrals."""
    u = Unit(tmp_path, "u", monkeypatch, capacity=10 * SPB)
    u.save(10)
    double.faults([{"op": "put", "match": "root/u/savepoints/step_0000", "mode": "timeout_before", "nth": "all"}])
    u.save(20)
    assert not any(a.startswith("RELAY_ROTATION_STALLED") for a in u.alerts)
    u.save(30)
    assert any(a.startswith("RELAY_ROTATION_STALLED:u:2") for a in u.alerts)
    detail = [json.loads(x) for x in (u.ev / "relay_alerts.jsonl").read_text().splitlines()
              if "STALLED" in x][-1]
    assert detail["last_durable_step"] == 10 and detail["not_durable"] == ["step_000020", "step_000030"]


def test_failed_removals_are_retried_on_a_bounded_tracked_cadence(tmp_path, double, monkeypatch):
    from stages.teacher_parent_initialization import train_driver as TD
    u = Unit(tmp_path, "u", monkeypatch, capacity=10 * SPB, removal_retry_seconds=300, removal_alert_after=2,
             removal_attempts_max=3)
    u.save(10)
    double.faults([{"op": "remove", "match": "root/u/savepoints/step_000010", "mode": "fail", "nth": "all"}])
    u.save(20)                                                     #: removal of 10 tried once, failed: pending
    alerts = []
    got = TD.retry_pending_removals(u.ev, "u", d=u.dur, alert=lambda m, d: alerts.append(m))
    assert got["waiting"] == ["step_000010"] and not got["pending"]               #: inside the cadence: not tried
    got = TD.retry_pending_removals(u.ev, "u", d=u.dur, alert=lambda m, d: alerts.append(m), force=True)
    assert got["pending"] == ["step_000010"] and alerts == ["RELAY_REMOVAL_STUCK:u:step_000010"]
    got = TD.retry_pending_removals(u.ev, "u", d=u.dur, now=time.time() + 400)
    assert got["pending"] == ["step_000010"]
    got = TD.retry_pending_removals(u.ev, "u", d=u.dur, now=time.time() + 800)
    assert got["given_up"] == ["step_000010"]                      #: the dev-box reclaim's now; still counted
    assert len(u.records()["step_000010"]["remove_attempts"]) == 3
    assert PU.occupancy([tmp_path / "out" / "u"])["bytes"] >= 2 * SPB


def test_settle_cleans_an_ended_unit_s_uncertain_upload_and_keeps_its_last_durable_one(tmp_path, double, monkeypatch):
    from stages.teacher_parent_initialization import train_driver as TD
    u = Unit(tmp_path, "u", monkeypatch, capacity=10 * SPB)
    u.save(10)
    double.faults([{"op": "put", "match": "root/u/savepoints/step_000020", "mode": "timeout_partial", "nth": [1]}])
    u.save(20)                                                     #: the process ends here (no more rounds)
    got = TD.settle_unit("u", u.pod, u.ev, 100, "root/u", u.dur)
    assert got["open"] == []
    recs = u.records()
    assert recs["step_000020"]["removed"]["verified_absent"] and recs["step_000010"]["handoff"]["verified"]
    assert "removed" not in recs["step_000010"]
    assert not [p for p in double.state()["paths"] if "step_000020" in p]


# ---- the final ----------------------------------------------------------------------------------------------------

def _final(u: Unit, tag: str = "a") -> Path:
    model = u.pod / f"final_{tag}"
    model.mkdir(parents=True, exist_ok=True)
    with open(model / "model.safetensors", "wb") as f:
        f.truncate(2 << 20)
    (model / "config.json").write_text("{}")
    (u.pod / "run_completion.json").write_text("{}")
    return model


def test_a_final_whose_answer_was_lost_is_retried_counted_once_and_publishes(tmp_path, double, monkeypatch):
    from stages.single_operator_budget import train_driver as SD
    u = Unit(tmp_path, "u", monkeypatch, capacity=SPB + (2 << 20) + 10_000)
    u.save(10)
    model = _final(u)
    double.faults([{"op": "put", "match": "root/u/final/", "mode": "timeout_after", "nth": [1]}])
    row = {}
    SD.secure_final("u", model, u.pod, {"schedule": {"total_steps": 100}}, u.ev, "root/u", u.dur, row,
                    sleep=lambda s: None, alert=u.alerts.append)
    fin = json.loads((u.ev / "final.json").read_text())
    assert fin["verified"] and fin["handoff"]["verified"] and row["final_timing"]["upload_tries"] == 1
    asks = [json.loads(x) for x in u.ledger.log_path.read_text().splitlines() if '"final' in x]
    assert [a["asked_bytes"] for a in asks if a.get("fits")][-1] == 0              #: the retry asked nothing
    assert u.records()["step_000010"]["removed"]["verified_absent"]               #: retired only after the handoff
    assert "RELAY_UPLOAD_UNCERTAIN:u:final" in u.alerts


def test_a_final_that_never_verifies_stops_keeping_its_last_save_point(tmp_path, double, monkeypatch):
    from stages.single_operator_budget import train_driver as SD
    u = Unit(tmp_path, "u", monkeypatch, capacity=SPB + (2 << 20) + 10_000, final_put_attempts=2)
    u.save(10)
    model = _final(u)
    double.faults([{"op": "put", "match": "root/u/final/", "mode": "timeout_before", "nth": "all"}])
    with pytest.raises(SD.DriverError, match="did not verify in 2 tries"):
        SD.secure_final("u", model, u.pod, {"schedule": {"total_steps": 100}}, u.ev, "root/u", u.dur, {},
                        sleep=lambda s: None)
    assert json.loads((u.ev / "final.json").read_text())["state"] == "uncertain"
    r = u.records()["step_000010"]
    assert r["handoff"]["verified"] and "removed" not in r                         #: the last valid save point stays


def test_an_earlier_final_of_other_bytes_is_cleaned_before_the_new_one_is_sent(tmp_path, double, monkeypatch):
    from stages.single_operator_budget import train_driver as SD
    u = Unit(tmp_path, "u", monkeypatch, capacity=SPB + 2 * (2 << 20) + 10_000)
    u.save(10)
    double.faults([{"op": "put", "match": "root/u/final/", "mode": "timeout_partial", "nth": [1]}])
    with pytest.raises(SD.DriverError):
        SD.secure_final("u", _final(u, "a"), u.pod, {"schedule": {"total_steps": 100}}, u.ev, "root/u",
                        {**u.dur, "final_put_attempts": 1}, {}, sleep=lambda s: None)
    old = json.loads((u.ev / "final.json").read_text())
    assert old["state"] == "uncertain"
    row = {}
    SD.secure_final("u", _final(u, "b"), u.pod, {"schedule": {"total_steps": 100}}, u.ev, "root/u", u.dur, row,
                    sleep=lambda s: None)
    fin = json.loads((u.ev / "final.json").read_text())
    assert fin["verified"] and fin["prefix"] != old["prefix"] and row["final_reconciled"][0]["outcome"] == "removed"
    assert fin["earlier_tries"][0]["removed"]["verified_absent"]
    assert not [p for p in double.state()["paths"] if p.startswith(old["prefix"] + "/")]


def test_an_uncertain_final_is_recovered_at_a_takeover_without_its_bytes(tmp_path, double, monkeypatch):
    from stages.single_operator_budget import train_driver as SD
    u = Unit(tmp_path, "u", monkeypatch, capacity=SPB + (2 << 20) + 10_000)
    u.save(10)
    double.faults([{"op": "put", "match": "root/u/final/", "mode": "timeout_after", "nth": "all"}])
    with pytest.raises(SD.DriverError):
        SD.secure_final("u", _final(u), u.pod, {"schedule": {"total_steps": 100}}, u.ev, "root/u",
                        {**u.dur, "final_put_attempts": 1}, {}, sleep=lambda s: None)
    st = SD.reconcile_final_at_takeover("u", None, u.pod, u.ev, u.dur)        #: a replacement pod: no local copy
    fin = json.loads((u.ev / "final.json").read_text())
    assert st["outcome"] == "verified" and fin["verified"] and fin["recovered"]


def test_a_final_s_wait_for_the_lock_is_bounded(tmp_path, double, monkeypatch):
    """P2: another process holds the relay lock for 1 s; a final allowed 0.2 s of waiting stops at its bound (the
    blocking wait lasted the whole hold), its final stays on the pod, and the lock wait is recorded apart."""
    from stages.single_operator_budget import train_driver as SD
    lock = tmp_path / "relay.lock"
    ready = tmp_path / "held"

    def hold():
        with PU.relay_lock(str(lock)):
            ready.write_text("1")
            time.sleep(1.0)
    p = mp.get_context("fork").Process(target=hold)
    p.start()
    while not ready.is_file():
        time.sleep(0.005)
    u = Unit(tmp_path, "u", monkeypatch, capacity=10 * SPB)
    row, t0 = {}, time.time()
    with pytest.raises(SD.DriverError, match="relay lock was not free"):
        SD.secure_final("u", _final(u), u.pod, {"schedule": {"total_steps": 100}}, u.ev, "root/u", u.dur, row,
                        room_wait_s=0.2)
    waited = time.time() - t0
    p.join(5)
    assert waited < 0.9 and 0.15 <= row["final_timing"]["lock_wait_seconds"] < 0.9
    assert not (u.ev / "final.json").is_file()


def test_the_wait_ends_early_enough_for_the_copy_the_handoff_read_and_the_closeout():
    from stages.single_operator_budget import train_driver as SD
    from stages.teacher_parent_initialization import train_driver as TD
    dur = {**TD.DURABILITY, "final_room_wait_s": 3600}
    until, latest, terms = SD.wait_deadline(dur, 8e9, 100_000.0, 0.0)
    after = TD.transfer_seconds(8e9, dur) + dur["listing_timeout_seconds"] + dur["closeout_reserve_seconds"]
    assert latest == pytest.approx(100_000.0 - after) and until == 3600.0
    until, latest, _ = SD.wait_deadline(dur, 8e9, 3000.0 + after, 0.0)
    assert until == pytest.approx(3000.0)                          #: the session's deadline binds before the hour
    until, latest, _ = SD.wait_deadline(dur, 8e9, None, 0.0)
    assert until == 3600.0 and latest == float("inf")


# ---- the pair's capacity and the coordinator ------------------------------------------------------------------------

def _needs(state):
    from stages.depth_merge import session as S
    sizes = S.checkpoint_bytes(arm=ARMS[0])
    plans = {a: json.loads((REPO / f"logs/stages/stage-1/depth_recurrence/plans/training_plan_{a}.json").read_text())
             for a in ARMS}
    return S, sizes, {a: S.training_relay_need(a, plans[a], state.get(a, {}), sizes) for a in ARMS}


def test_the_pair_holds_every_final_at_once_without_changing_a_first_run_s_need():
    S, sizes, n = _needs({})
    adm = {k: int(sizes[k]) + (1 << 20) for k in ("save_point", "final_fp32")}
    fresh = S.pair_relay_need(n, 1 << 30)
    assert fresh["peak_bytes"] == 3 * adm["save_point"] == 62_806_861_824 and fresh["need_gib"] == 59.49
    assert fresh["finals_bytes"] == 2 * (adm["save_point"] + adm["final_fp32"]) < fresh["rotation_bytes"]
    S, _, n = _needs({a: {f"{a}-s20260726": {"save_points": [8832]}} for a in ARMS})
    resume = S.pair_relay_need(n, 0)
    assert resume["peak_bytes"] == 2 * adm["final_fp32"] == 16_032_911_360        #: was one final (8,016,455,680)
    S, _, n = _needs({ARMS[0]: {f"{ARMS[0]}-s20260726": {"final": True}},
                      ARMS[1]: {f"{ARMS[1]}-s20260726": {"save_points": [8832]}}})
    assert S.pair_relay_need(n, 0)["finals_bytes"] == adm["final_fp32"]           #: a durable final adds nothing
    S, _, n = _needs({a: {f"{a}-s20260726": {"final": True}} for a in ARMS})
    assert S.pair_relay_need(n, 0)["finals_bytes"] == 0


def test_the_coordinator_settles_an_ended_arm_while_the_other_still_runs(tmp_path):
    from stages.depth_merge import pair_driver as PD
    plans = []
    for arm in ARMS:
        p = tmp_path / f"plan_{arm}.json"
        p.write_text(json.dumps({"arm": arm, "relay_prefix_root": "root", "unit_order": [f"{arm}-s1"],
                                 "units": [{"unit": f"{arm}-s1", "config": {"out_dir": str(tmp_path / "pod" / arm),
                                                                           "schedule": {"total_steps": 10}}}]}))
        plans.append(str(p))

    class Child:
        def __init__(self, ends_after):
            self.n, self.ends_after, self.returncode, self.pid = 0, ends_after, None, 1

        def poll(self):
            self.n += 1
            if self.n > self.ends_after:
                self.returncode = 3 if self.ends_after < 5 else 0
            return self.returncode
    kids = iter([Child(2), Child(40)])
    calls = []

    def settle(name, out_dir, ev_unit, total, prefix, dur):
        calls.append((name, prefix, total))
        return {"open": []}
    a = argparse.Namespace(plans=",".join(plans), unit_deadline_hours="1,1", gpus="0,1", out=str(tmp_path / "out"),
                           status=str(tmp_path / "st"), work=str(tmp_path / "work"), attempt="A1",
                           relay_capacity_bytes=100, relay_object_allowance_bytes=0, python="py",
                           authorization="a", vllm_python="v", session_deadline_utc=None, prefix_root=None,
                           resume=None, barrier_timeout_minutes=1, first_ready_timeout_minutes=1, poll_seconds=0)
    from shared.pod import parallel_units as PU_

    def coordinate(self, alive, **kw):
        return {"released": True, "trainers": list(ARMS)}
    orig = PU_.Barrier.coordinate
    PU_.Barrier.coordinate = coordinate
    try:
        doc = PD.run(a, popen=lambda *x, **k: next(kids), clock=time.time, sleep=lambda s: None, settle=settle)
    finally:
        PU_.Barrier.coordinate = orig
    assert calls and calls[0] == (f"{ARMS[0]}-s1", f"root/{ARMS[0]}/{ARMS[0]}-s1", 10)
    assert doc["arms"][ARMS[0]]["settle"]["open"] == [] and doc["arms"][ARMS[0]]["settle"]["rounds"] == 1
    assert "settle" not in doc["arms"][ARMS[1]]                    #: the last arm to end leaves nobody to block


def test_the_rehearsal_s_record_accepts_every_scenario_and_the_base_fails_the_counterexamples():
    p = REPO / "logs/stages/stage-1/depth_recurrence/results/fl_relay_rehearsal.json"
    doc = json.loads(p.read_text())
    after, before = doc["fixed"], doc["review_base"]
    assert after["summary"]["runs"] == after["summary"]["accepted"] >= 34
    names = {r["scenario"] for r in after["scenarios"]}
    from stages.depth_recurrence import fl_relay_rehearsal as FR
    assert names == set(FR.SCENARIOS)
    assert before["code_head"].startswith("02f13c2b") and before["summary"]["accepted"] == 0
    assert {r["scenario"] for r in before["scenarios"]} == set(FR.COUNTEREXAMPLES)
    for r in after["scenarios"]:
        assert r["consistency"]["ledger_never_under_relay"]
