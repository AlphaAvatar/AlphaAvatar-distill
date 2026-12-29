"""The shared relay durability under a slow or stalled host (moi_train_20261228_193605: one arm's verifying download
read nothing for 84 minutes and was waited out to its 3.06 h bound under the pod-wide relay lock, while the other
arm's rotation and both arms' small evidence waited; `logs/experiences/stage-1/pods/
a-slow-host-starves-the-shared-relay-lock.md`).

Four properties, each against controllable doubles and nothing on the network ($0):

* a STALLED transfer client is told from a SLOW one by its effective byte progress (`relay._run_watched`: real child
  processes standing in for the hub client), killed with everything it started, its directory removed, and its
  verifying download run again without a second upload or a second question to the ledger (`train_driver.
  secure_copy`, `SavepointMirror.verify_again`), inside the copy's bound, the session's end and the retry bounds;
* the small evidence has its own cadence and is published whole (`train_driver.EvidenceSync`, `publish_small`);
* the relay lock covers only what must be atomic: one unit's transfer never holds another's admission, rotation or
  evidence; an in-flight object is counted at its reservation, never cleaned by another path, and a dead holder's is
  settled as before (`lease_live`);
* integrity is the put's: every file downloaded and re-hashed against its recorded sha256.

None of this validates a real large-object transfer on a GPU pod: the children here write, hash and stall on
command.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from shared.pod import parallel_units as PU

REPO = Path(__file__).resolve().parents[3]

# ---- the watched child: a stall is not slowness --------------------------------------------------------------------

#: a stand-in for the hub client, run by `relay._run_watched` in place of `relay.py`: argv = op, payload, mode
FAKE_CHILD = r'''
import json, os, subprocess, sys, time
op, payload, mode = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
work = payload["work"]
data = os.path.join(work, "data")
os.makedirs(data, exist_ok=True)
STEP, N = 0.1, 14

def prog(**kw):
    p = os.path.join(work, "progress.json")
    try:
        doc = json.load(open(p))
    except Exception:
        doc = {}
    doc.update(kw)
    json.dump(doc, open(p + ".t", "w"))
    os.replace(p + ".t", p)

def answer(doc):
    print(json.dumps(doc), flush=True)

if mode == "slow":                  # a slow download that keeps writing
    prog(phase="verify", upload_complete=True)
    with open(os.path.join(data, "blob.incomplete"), "ab") as f:
        for _ in range(N):
            f.write(b"x" * 1024); f.flush(); time.sleep(STEP)
    answer({"verified": True, "downloaded_sha256": {"w": "a"}})
elif mode == "prealloc":            # xet-like: the file's full size first, then filled in place
    prog(phase="verify", upload_complete=True)
    p = os.path.join(data, "blob.incomplete")
    with open(p, "wb") as f:
        f.truncate(64 << 20)
    with open(p, "r+b") as f:
        for i in range(N):
            f.seek(i << 20); f.write(b"y" * (1 << 16)); f.flush(); os.fsync(f.fileno()); time.sleep(STEP)
    answer({"verified": True})
elif mode == "hash_slow":           # nothing new on the disk, the re-hash of a large file advancing
    prog(phase="verify", upload_complete=True, file="w", hashed_bytes=0)
    for i in range(N):
        prog(hashed_bytes=(i + 1) << 24); time.sleep(STEP)
    answer({"verified": True})
elif mode == "upload_quiet":        # an upload sending for longer than the stall window, unseen from here
    prog(phase="upload")
    time.sleep(N * STEP)
    prog(phase="verify", upload_complete=True, uploaded=["w"])
    answer({"verified": True, "uploaded": ["w"]})
elif mode == "stall":               # every upload done, a few bytes read, then nothing; a grandchild lives on
    prog(phase="upload")
    prog(phase="verify", upload_complete=True, uploaded=["w", "s"], hashed={"s": "5" * 64})
    open(os.path.join(data, "blob.incomplete"), "wb").write(b"z" * 4096)
    g = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    open(os.environ["FAKE_PIDS"], "w").write(str(g.pid))
    time.sleep(120)
elif mode == "busy":                # moves forever: only the whole bound ends it
    prog(phase="verify", upload_complete=True)
    with open(os.path.join(data, "blob.incomplete"), "ab") as f:
        while True:
            f.write(b"x"); f.flush(); time.sleep(0.05)
'''

STALL_S, POLL_S = 0.6, 0.05


def _watched(tmp: Path, mode: str, *, timeout: float = 30.0, env: dict | None = None, heartbeat: dict | None = None):
    from stages.teacher_parent_initialization import relay as R

    def popen(cmd, **kw):
        kw["env"] = {**kw["env"], **(env or {})}
        return subprocess.Popen([sys.executable, "-c", FAKE_CHILD, cmd[-2], cmd[-1], mode], **kw)
    payload = {"record": {"relay": "r", "prefix": "p/x", "files_sha256": {"w": "a"}},
               "watch": {"root": str(tmp / "work"), "stall_seconds": STALL_S, "poll_seconds": POLL_S,
                         **({"heartbeat": heartbeat} if heartbeat else {})}}
    t0 = time.monotonic()
    got = R._run_watched("verify", payload, timeout, popen=popen)
    return got, time.monotonic() - t0


def _transfers(tmp: Path) -> list[str]:
    root = tmp / "work"
    return sorted(p.name for p in root.iterdir() if p.name.startswith(("put-", "verify-"))) if root.is_dir() else []


def _gone(pid: int, wait_s: float = 5.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < wait_s:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        try:
            if Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] == "Z":
                return True                          #: a zombie no one reaped yet: it runs nothing
        except OSError:
            return True
        time.sleep(0.05)
    return False


@pytest.mark.parametrize("mode", ["slow", "prealloc", "hash_slow", "upload_quiet"])
def test_a_slow_transfer_that_keeps_moving_is_never_cut(tmp_path, mode):
    """Each child runs ~1.4 s, longer than the 0.6 s stall window, and is never idle for it: bytes appended (HTTP), a
    preallocated file filled in place (xet: its size never changes), a re-hash advancing with nothing new on disk, an
    upload the parent cannot see. None of them is cut; each directory is removed after."""
    got, took = _watched(tmp_path, mode)
    assert got["verified"] is True and not got["watch"]["stalled"] and not got["watch"]["timed_out"], got
    assert took > 2 * STALL_S and _transfers(tmp_path) == []
    assert got["upload_complete"] is True


def test_a_stalled_client_is_killed_with_everything_it_started_and_its_directory_removed(tmp_path):
    """The incident's client: every upload done, a few bytes of the verifying download, then nothing. Killed one stall
    window after its last progress (not at its bound), its grandchild with it, its directory gone; the answer says
    what it had finished (every upload; one file re-hashed) so the caller verifies only the rest, never uploads."""
    pids = tmp_path / "grandchild.pid"
    got, took = _watched(tmp_path, "stall", env={"FAKE_PIDS": str(pids)})
    assert got["verified"] is False and got["outcome"] == "error" and got["watch"]["stalled"] is True
    assert got["error"].startswith("stalled") and not got["watch"]["timed_out"]
    assert STALL_S <= took < 10.0
    assert got["upload_complete"] is True and got["watch"]["uploaded"] == ["w", "s"]
    assert got["watch"]["hashed"] == {"s": "5" * 64}
    assert _gone(int(pids.read_text())), "the client's own child outlived it"
    assert _transfers(tmp_path) == []


def test_a_client_that_moves_forever_ends_at_the_whole_transfer_bound(tmp_path):
    got, took = _watched(tmp_path, "busy", timeout=1.0)
    assert got["watch"]["timed_out"] is True and not got["watch"]["stalled"] and got["verified"] is False
    assert 1.0 <= took < 8.0 and got["error"].startswith("TimeoutExpired") and _transfers(tmp_path) == []


def test_a_dead_parent_s_transfer_directories_are_swept_and_a_live_one_s_kept(tmp_path):
    done = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    dead = int(done.stdout)
    root = tmp_path / "work"
    (root / f"verify-{dead}-1" / "data").mkdir(parents=True)
    (root / f"put-{os.getpid()}-2").mkdir()
    (root / "leases").mkdir()
    got, _ = _watched(tmp_path, "slow")
    assert got["watch"]["swept"] == [f"verify-{dead}-1"]
    assert sorted(p.name for p in root.iterdir()) == ["leases", f"put-{os.getpid()}-2"]


def test_the_holder_s_heartbeat_is_beaten_while_its_child_runs(tmp_path):
    beat = tmp_path / "work" / "leases" / "t.json"
    t0 = time.time()
    _watched(tmp_path, "slow", heartbeat={"path": str(beat), "token": "t"})
    doc = json.loads(beat.read_text())
    assert doc["token"] == "t" and doc["epoch"] >= t0 + STALL_S          #: beaten until the child's end, not once


# ---- the child's own side: progress, its directory, integrity ------------------------------------------------------

class _Info:
    def __init__(self, path, data):
        import hashlib
        self.path, self.size = path, len(data)
        self.lfs = argparse.Namespace(sha256=hashlib.sha256(data).hexdigest(), size=len(data)) if len(data) > 100 \
            else None
        self.blob_id = None if self.lfs else hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


@pytest.fixture()
def hub(monkeypatch):
    """The hub as `relay.put` / `relay.verify` see it: paths and their bytes; every download recorded."""
    import huggingface_hub
    from aadistill.runtime import hub_capacity
    h = argparse.Namespace(tree={}, downloads=[])

    class Api:
        def __init__(self, token=None):
            pass

        def get_paths_info(self, repo, paths, repo_type=None):
            return [_Info(p, h.tree[p]) for p in paths if p in h.tree]

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type=None, commit_message=None):
            h.tree[path_in_repo] = Path(path_or_fileobj).read_bytes()

    def download(repo, path, repo_type=None, token=None, cache_dir=None, force_download=False):
        h.downloads.append(cache_dir)
        p = Path(cache_dir) / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(h.tree[path])
        return str(p)
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(hub_capacity, "would_accept", lambda repo, sizes, token: argparse.Namespace(accepted=True))
    return h


def test_the_child_reports_its_phase_uploads_and_hashes_and_downloads_only_into_its_transfer_directory(tmp_path, hub):
    import hashlib
    from stages.teacher_parent_initialization import relay as R
    w, s = b"w" * 500, b"{}"
    (tmp_path / "w.bin").write_bytes(w)
    (tmp_path / "s.json").write_bytes(s)
    work = tmp_path / "transfer"
    want = {"w.bin": hashlib.sha256(w).hexdigest(), "s.json": hashlib.sha256(s).hexdigest()}
    got = R.put({"w.bin": tmp_path / "w.bin", "s.json": tmp_path / "s.json"}, "p/x", message="m", relay="r",
                scratch=tmp_path / "trainer_out", expected=want, work=work)
    assert got["verified"] and got["downloaded_sha256"] == want
    prog = json.loads((work / R.PROGRESS).read_text())
    assert prog["phase"] == "verify" and prog["upload_complete"] and sorted(prog["uploaded"]) == ["s.json", "w.bin"]
    assert prog["hashed"] == want
    assert hub.downloads and all(Path(c).is_relative_to(work / "data") for c in hub.downloads)
    assert not (tmp_path / "trainer_out").exists()          #: nothing written beside the trainer's files
    #: a retry's verification of the files a stalled try did not finish: those alone, re-hashed against the record
    v = R.verify({"relay": "r", "prefix": "p/x", "files_sha256": want}, work=tmp_path / "t2", only=["w.bin"])
    assert v["verified"] and v["downloaded_sha256"] == {"w.bin": want["w.bin"]} and v["only"] == ["w.bin"]
    hub.tree["p/x/w.bin"] = b"v" * 500                     #: other bytes: a definite mismatch, never a size check
    v = R.verify({"relay": "r", "prefix": "p/x", "files_sha256": want}, only=["w.bin"])
    assert v["outcome"] == "mismatch" and not v["verified"]


def test_a_large_file_s_hash_reports_its_progress_chunk_by_chunk(tmp_path):
    from stages.teacher_parent_initialization import relay as R
    p = tmp_path / "big"
    with open(p, "wb") as f:
        f.truncate(40 << 20)
    seen = []
    import hashlib
    assert R.sha256_file(p, beat=seen.append) == hashlib.sha256(p.read_bytes()).hexdigest() == R.sha256_file(p)
    assert seen == [16 << 20, 32 << 20, 40 << 20]


# ---- the copy: a verification again, never an upload again ---------------------------------------------------------

class Stub:
    """`relay.run_online` scripted per call: ``answers[op]`` is a list of answers (a callable gets the payload);
    every call is kept with its timeout."""

    def __init__(self, **answers):
        self.answers, self.calls = {k: list(v) for k, v in answers.items()}, []

    def __call__(self, op, payload, timeout_s=0):
        self.calls.append({"op": op, "payload": payload, "timeout_s": timeout_s, "at": time.time()})
        a = self.answers[op].pop(0)
        return a(payload) if callable(a) else dict(a)


WANT = {"w.bin": "a" * 64, "s.json": "b" * 64}
STALLED_PUT = {"verified": False, "outcome": "error", "error": "stalled: ...", "upload_complete": True,
               "uploaded": ["s.json", "w.bin"], "relay": "r", "prefix": "p/x",
               "watch": {"stalled": True, "hashed": {"s.json": "b" * 64}}}
STALLED_VERIFY = {"verified": False, "outcome": "error", "error": "stalled: ...", "watch": {"stalled": True}}


def _dur(**kw):
    from stages.teacher_parent_initialization import train_driver as TD
    return {**TD.DURABILITY, "upload_floor_bytes_per_second": 1e6, "download_floor_bytes_per_second": 1e6,
            "transfer_margin": 1.0, **kw}


def test_a_stall_after_the_upload_is_verified_again_for_the_unfinished_files_only(tmp_path, monkeypatch):
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization import train_driver as TD
    stub = Stub(put=[STALLED_PUT], verify=[{"verified": True, "downloaded_sha256": {"w.bin": "a" * 64}}])
    monkeypatch.setattr(R, "run_online", stub)
    got = TD.secure_copy({"w.bin": tmp_path / "w", "s.json": tmp_path / "s"}, "p/x", WANT, nbytes=10, d=_dur(),
                         scratch=tmp_path, message="m")
    assert [c["op"] for c in stub.calls] == ["put", "verify"]             #: one upload, ever
    assert stub.calls[1]["payload"]["only"] == ["w.bin"]                  #: the re-hashed file is not fetched again
    assert stub.calls[1]["payload"]["record"]["files_sha256"] == WANT
    assert got["verified"] and got["downloaded_sha256"] == WANT and got["outcome"] == "match"
    assert [(x["by"], x["outcome"], x["stalled"]) for x in got["verify_tries"]] == [("put", "error", True),
                                                                                  ("put retry", "match", False)]


def test_retries_are_bounded_per_copy_and_by_the_object_s_failures(tmp_path, monkeypatch):
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization import train_driver as TD
    stub = Stub(put=[STALLED_PUT], verify=[STALLED_VERIFY] * 10)
    monkeypatch.setattr(R, "run_online", stub)
    got = TD.secure_copy({"w.bin": tmp_path / "w"}, "p/x", WANT, nbytes=10, d=_dur(stall_retries=2), scratch=tmp_path,
                         message="m")
    assert [c["op"] for c in stub.calls] == ["put", "verify", "verify"] and not got["verified"]
    assert sum(x["outcome"] == "error" for x in got["verify_tries"]) == 3
    #: the object's earlier failures count: 4 of 5 spent, so one verification and no more
    stub = Stub(verify=[STALLED_VERIFY] * 10)
    monkeypatch.setattr(R, "run_online", stub)
    got = TD.secure_copy(None, "p/x", WANT, nbytes=10, d=_dur(stall_retries=5, verify_attempts_max=5),
                         scratch=tmp_path, message="m", relay="r", prior_failures=4)
    assert [c["op"] for c in stub.calls] == ["verify"] and "verify_bound" in got and not got["verified"]


def test_no_child_runs_past_the_copy_s_bound_or_the_session_s_end(tmp_path, monkeypatch):
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization import train_driver as TD
    d = _dur()
    stub = Stub(put=[STALLED_PUT], verify=[STALLED_VERIFY] * 5)
    monkeypatch.setattr(R, "run_online", stub)
    t0 = time.time()
    TD.secure_copy({"w.bin": tmp_path / "w"}, "p/x", WANT, nbytes=int(1e6), d=d, scratch=tmp_path, message="m")
    bound = TD.transfer_seconds(1e6, d) + 600
    for c in stub.calls:                                  #: each child is killed by the copy's own bound
        assert c["at"] + c["timeout_s"] <= t0 + bound + 1.0
    stub = Stub(put=[STALLED_PUT], verify=[STALLED_VERIFY] * 5)
    monkeypatch.setattr(R, "run_online", stub)
    end = time.time() + 120
    TD.secure_copy({"w.bin": tmp_path / "w"}, "p/x", WANT, nbytes=int(1e6), d=d, scratch=tmp_path, message="m",
                   end_by=end)
    assert all(c["at"] + c["timeout_s"] <= end + 0.5 for c in stub.calls)   #: never past the session's end
    stub = Stub(put=[STALLED_PUT], verify=[STALLED_VERIFY])
    monkeypatch.setattr(R, "run_online", stub)
    got = TD.secure_copy({"w.bin": tmp_path / "w"}, "p/x", WANT, nbytes=10, d=d, scratch=tmp_path, message="m",
                         end_by=time.time() + 1)
    assert [c["op"] for c in stub.calls] == ["put"] and got["no_time_left"]   #: no time left: no retry starts


def test_a_hash_of_other_bytes_is_never_tried_again(tmp_path, monkeypatch):
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization import train_driver as TD
    put = {**STALLED_PUT, "watch": {"stalled": True, "hashed": {"s.json": "f" * 64}}}
    stub = Stub(put=[put], verify=[STALLED_VERIFY])
    monkeypatch.setattr(R, "run_online", stub)
    got = TD.secure_copy({"w.bin": tmp_path / "w"}, "p/x", WANT, nbytes=10, d=_dur(), scratch=tmp_path, message="m")
    assert [c["op"] for c in stub.calls] == ["put"] and got["outcome"] == "mismatch" and not got["verified"]
    assert not TD.can_verify_again({"state": "uploading", "files_sha256": WANT, "upload_complete": True,
                                    "downloaded_sha256": got["downloaded_sha256"]})


# ---- the mirror, the lock and the ledger, against the rehearsal's relay double --------------------------------------

DUR = {"handoff_attempts": 1, "handoff_wait_seconds": 0, "listing_attempts": 1, "listing_wait_seconds": 0,
       "listing_timeout_seconds": 5, "upload_floor_bytes_per_second": 1e9, "download_floor_bytes_per_second": 1e9,
       "transfer_margin": 1.0, "closeout_reserve_seconds": 0, "uncertain_settle_seconds": 0, "upload_retry_seconds": 0,
       "removal_retry_seconds": 0, "final_put_wait_seconds": 0}
SPB = 3 << 20                                     #: a save point's weights here (an LFS object on the double)


class Relay:
    """`fl_relay_rehearsal.RelayDouble` (the hub's paths, LFS objects and pointers, file-backed, safe across threads
    and processes) behind hooks: ``hooks`` are ``(op, payload) -> answer | None`` (None: on to the double)."""

    def __init__(self, root: Path):
        from stages.depth_recurrence import fl_relay_rehearsal as FR
        self.rl = FR.RelayDouble(root)
        self.rl.seed({})
        self.root, self.hooks = Path(root), []

    def run_online(self, op, payload, timeout_s=0, **_kw):
        for h in list(self.hooks):
            got = h(op, payload)
            if got is not None:
                return got
        return self.rl.run_online(op, payload, timeout_s)

    def state(self):
        return json.loads((self.root / "state.json").read_text())

    def log(self):
        p = self.root / "log.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.is_file() else []

    def faults(self, rules):
        (self.root / "faults.json").write_text(json.dumps(rules))

    def weight_puts(self, tag):
        return [x for x in self.log() if x["op"] == "put" and x["prefix"].endswith(tag)
                and x.get("uploaded") and x["uploaded"] != ["record.json"]]


def _stalled_after_upload(relay: Relay, tag: str, *, times: int = 1):
    """The put of ``tag``'s weights writes every byte, then its verifying download stalls (as the watched child
    answers it)."""
    left = {"n": times}

    def hook(op, payload):
        if op != "put" or not payload["prefix"].endswith(tag) or "record.json" in payload["files"] or left["n"] <= 0:
            return None
        left["n"] -= 1
        res = relay.rl.run_online(op, payload)
        res.pop("downloaded_sha256", None)
        return {**res, "verified": False, "outcome": "error", "error": "stalled: nothing for 900 s (killed)",
                "upload_complete": True, "watch": {"stalled": True, "hashed": {}}}
    return hook


def _blocking(relay: Relay, op_: str, tag: str, *, before: bool = False):
    """``op_`` on ``tag`` (not its pointer) waits for ``release`` -- ``before`` the double runs it, or after (the bytes
    are on the relay, the verifying download is what takes long); ``entered`` is set when it starts."""
    entered, release = threading.Event(), threading.Event()

    def hook(op, payload):
        prefix = payload.get("prefix") or (payload.get("record") or {}).get("prefix") or ""
        if op != op_ or tag not in prefix or "record.json" in (payload.get("files") or {}):
            return None
        if before:
            entered.set()
            release.wait(20)
            return None
        res = relay.rl.run_online(op, payload)
        entered.set()
        release.wait(20)
        return res
    return hook, entered, release


@pytest.fixture()
def relay(monkeypatch, tmp_path):
    from stages.teacher_modes import a1_units as AU
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization import train_driver as TD
    rl = Relay(tmp_path / "relay")
    monkeypatch.setattr(R, "run_online", rl.run_online)
    monkeypatch.setattr(R, "_repo", lambda relay=None: "relay-double")
    monkeypatch.setattr(TD, "_sleep", lambda s: None)
    monkeypatch.setattr(AU, "completion", lambda o, config=None, steps=None: (Path(o) / "run_completion.json", None))
    monkeypatch.setenv(PU.LOCK_ENV, str(tmp_path / "relay.lock"))
    monkeypatch.setenv(PU.LEDGER_ENV, "")
    return rl


class Arm:
    def __init__(self, tmp: Path, name: str, **dur):
        from stages.teacher_parent_initialization import train_driver as TD
        self.name, self.pod, self.ev = name, tmp / "pod" / name, tmp / "out" / name / name
        self.pod.mkdir(parents=True, exist_ok=True)
        self.ev.mkdir(parents=True, exist_ok=True)
        self.alerts: list = []
        self.dur = {**TD.DURABILITY, **DUR, **dur}
        self.m = TD.SavepointMirror(name, self.pod, self.ev, 100, f"root/{name}", d=self.dur, attempt="A1",
                                    alert=self.alerts.append)

    def checkpoint(self, step: int) -> None:
        import shutil
        ck = self.pod / "checkpoints" / f"step_{step:06d}"
        (ck / "model").mkdir(parents=True, exist_ok=True)
        with open(ck / "model" / "w.safetensors", "wb") as f:
            f.write(f"{self.name}:{step:06d}".encode())     #: each save point its own bytes, as real weights are
            f.truncate(SPB)
        (ck / "resume_identity.json").write_text(json.dumps({"u": self.name, "s": f"{step:06d}"}))
        (self.pod / "checkpoints" / "latest.txt").write_text(f"step_{step:06d}")
        for old in sorted((self.pod / "checkpoints").glob("step_*"))[:-1]:
            shutil.rmtree(old)

    def save(self, step: int):
        self.checkpoint(step)
        return self.m.mirror_once()

    def records(self):
        return {r["tag"]: r for r in self.m.records()}


SP = SPB + len(json.dumps({"u": "a", "s": "000010"}))     #: one save point's bytes (weights + resume identity)


def _ledger(tmp: Path, monkeypatch, capacity: int, names=("a", "b")):
    led = PU.RelayLedger.create(tmp / "ledger.json", capacity_bytes=capacity, roots=[tmp / "out" / n for n in names],
                                register=True)
    monkeypatch.setenv(PU.LEDGER_ENV, str(led.path))
    return led


def _asks(led, tag):
    return [json.loads(x) for x in led.log_path.read_text().splitlines() if f"save point {tag}" in x
            and '"asked_bytes"' in x]


def _in_thread(fn):
    box = {}

    def go():
        try:
            box["got"] = fn()
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc
    th = threading.Thread(target=go, daemon=True)
    th.start()
    return th, box


def test_a_stalled_save_point_verifies_in_the_same_round_with_one_upload_and_one_ledger_charge(tmp_path, relay,
                                                                                                monkeypatch):
    led = _ledger(tmp_path, monkeypatch, 3 * SP, names=("a",))
    a = Arm(tmp_path, "a")
    a.save(10)
    relay.hooks.append(_stalled_after_upload(relay, "step_000020"))
    got = a.save(20)
    assert got["verified"] and got["handoff"]["verified"], got
    assert len(relay.weight_puts("step_000020")) == 1                    #: never uploaded twice
    assert [x["asked_bytes"] for x in _asks(led, "step_000020")] == [SP]  #: the ledger asked once
    assert [(x["by"], x["outcome"]) for x in got["verify_tries"]] == [("put", "error"), ("put retry", "match")]
    assert a.records()["step_000010"]["removed"]["verified_absent"] and "lease" not in a.records()["step_000020"]


def test_a_save_point_whose_bytes_all_reached_the_relay_is_only_verified_again(tmp_path, relay, monkeypatch):
    """Its verifying downloads did not finish this round (a stall, then an error): the next round re-hashes it from
    the relay -- no put, no ledger question -- and it hands off; the previous save point goes only then."""
    led = _ledger(tmp_path, monkeypatch, 3 * SP, names=("a",))
    a = Arm(tmp_path, "a")
    a.save(10)
    relay.hooks.append(_stalled_after_upload(relay, "step_000020"))
    relay.faults([{"op": "verify", "match": "root/a/savepoints/step_000020", "mode": "download_error", "nth": [1]}])
    first = a.save(20)
    assert first["state"] == "uncertain" and first["upload_complete"] and "lease" not in first
    assert any(x.startswith("RELAY_UPLOAD_UNCERTAIN:a:step_000020") for x in a.alerts)
    assert "removed" not in a.records()["step_000010"]                   #: the last durable one stays
    n_log = len(relay.log())
    second = a.m.mirror_once()
    assert second["verified"] and second["handoff"]["verified"] and second["verified_again"]
    assert len(relay.weight_puts("step_000020")) == 1
    assert [x["asked_bytes"] for x in _asks(led, "step_000020")] == [SP]
    assert [x.get("uploaded") for x in relay.log()[n_log:] if x["op"] == "put"] == [["record.json"]]  #: its pointer
    assert a.records()["step_000010"]["removed"]["verified_absent"]
    assert len(second["verify_tries"]) == 3 and second["state"] == "verified"


def test_verifications_again_stop_at_the_object_s_bound(tmp_path, relay, monkeypatch):
    _ledger(tmp_path, monkeypatch, 3 * SP, names=("a",))
    a = Arm(tmp_path, "a", verify_attempts_max=3, stall_retries=0)
    a.save(10)
    relay.hooks.append(_stalled_after_upload(relay, "step_000020"))
    relay.faults([{"op": "verify", "match": "root/a/savepoints/step_000020", "mode": "download_error", "nth": "all"}])
    a.save(20)                                                            #: the put's own download: 1 failure
    a.m.mirror_once()                                                     #: 2
    a.m.mirror_once()                                                     #: 3: the bound
    n = len([x for x in relay.log() if x["op"] == "verify"])
    got = a.m.mirror_once()
    assert len([x for x in relay.log() if x["op"] == "verify"]) == n == 2
    assert "no more tries on this pod" in got["why"] and got["state"] == "uncertain"
    assert PU.occupancy([tmp_path / "out" / "a"])["bytes"] >= 2 * SP     #: still counted, never treated as durable


def test_one_arm_s_long_transfer_holds_neither_the_other_arm_s_rotation_nor_the_lock(tmp_path, relay, monkeypatch):
    _ledger(tmp_path, monkeypatch, 4 * SP)
    a, b = Arm(tmp_path, "a"), Arm(tmp_path, "b")
    a.save(10)
    b.save(10)
    hook, entered, release = _blocking(relay, "put", "a/savepoints/step_000020")
    relay.hooks.append(hook)
    ta, box_a = _in_thread(lambda: a.save(20))
    assert entered.wait(10), "arm a's copy never started"
    tb, box_b = _in_thread(lambda: b.save(20))
    tb.join(10)
    alive = tb.is_alive()
    with PU.relay_lock(deadline=time.time() + 3):                        #: the lock is free while a copies
        pass
    release.set()
    ta.join(20)
    tb.join(20)
    assert not alive, "arm b's rotation waited for arm a's transfer"
    assert box_b["got"]["verified"] and box_b["got"]["handoff"]["verified"]
    assert box_a["got"]["verified"] and box_a["got"]["handoff"]["verified"]
    assert relay.state()["peak_bytes"] <= 4 * SP


def test_an_in_flight_reservation_is_counted_and_concurrent_admissions_never_exceed_capacity(tmp_path, relay,
                                                                                           monkeypatch):
    """Room for each arm's save point and ONE transient (the pair's pricing): of two arms asking at once one is
    admitted and copies, its reservation counted at its planned bytes; the other, finding no room while that copy is
    in flight, asks nothing and waits for it holding no lock. Once the copy hands off and its previous save point is
    removed, the other is admitted. Nothing is refused, and the relay never holds more than the allowance."""
    led = _ledger(tmp_path, monkeypatch, 3 * SP)
    a, b = Arm(tmp_path, "a"), Arm(tmp_path, "b")
    a.save(10)
    b.save(10)
    hooks = {n: _blocking(relay, "put", f"{n}/savepoints/step_000020", before=True) for n in ("a", "b")}
    relay.hooks += [h for h, _e, _r in hooks.values()]
    for arm in (a, b):
        arm.checkpoint(20)
    go = threading.Barrier(2)
    threads = {arm.name: _in_thread(lambda arm=arm: (go.wait(5), arm.m.mirror_once())[1]) for arm in (a, b)}
    t0 = time.time()
    while time.time() - t0 < 10 and not any(h[1].is_set() for h in hooks.values()):
        time.sleep(0.02)
    flying = next(n for n, h in hooks.items() if h[1].is_set())
    waiting = "b" if flying == "a" else "a"
    time.sleep(0.5)                                                        #: time to ask, if it were going to
    assert not hooks[waiting][1].is_set() and threads[waiting][0].is_alive(), "both arms were admitted at once"
    asks = {x["who"] for x in map(json.loads, led.log_path.read_text().splitlines())
            if x.get("what") == "save point step_000020"}
    assert asks == {flying}                                               #: the waiting arm asked nothing
    u = led.usage()
    assert u["uncertain_bytes"] == SP and u["added_bytes"] == 3 * SP     #: the reservation in flight is counted
    hooks[flying][2].set()
    threads[flying][0].join(20)
    assert threads[flying][1]["got"]["verified"]
    assert hooks[waiting][1].wait(10), "the waiting arm never went on once the copy ended"
    hooks[waiting][2].set()
    threads[waiting][0].join(20)
    got = threads[waiting][1]["got"]
    assert got["verified"] and got["handoff"]["verified"]
    assert relay.state()["peak_bytes"] <= 3 * SP
    log = [json.loads(x) for x in led.log_path.read_text().splitlines()]
    assert all(x["fits"] for x in log if "fits" in x)                    #: nothing refused
    waits = [json.loads(x) for x in ({"a": a, "b": b}[waiting].ev / "relay_room_waits.jsonl").read_text().splitlines()]
    assert waits and waits[-1]["ended"] is True and waits[-1]["in_flight"] == [f"{flying}:step_000020"]


def test_a_wait_for_room_is_bounded_then_the_ledger_is_asked(tmp_path, relay, monkeypatch):
    """A round with a deadline (the last one after a failure) waits for another unit's copy only until then; then
    it asks the ledger, which defers it -- never forced, the last durable save point kept."""
    led = _ledger(tmp_path, monkeypatch, 3 * SP)
    a, b = Arm(tmp_path, "a"), Arm(tmp_path, "b")
    a.save(10)
    b.save(10)
    hook, entered, release = _blocking(relay, "put", "a/savepoints/step_000020", before=True)
    relay.hooks.append(hook)
    ta, box = _in_thread(lambda: a.save(20))
    assert entered.wait(10)
    b.checkpoint(20)
    t0 = time.time()
    got = b.m.mirror_once(deadline=time.time() + 0.6)
    took = time.time() - t0
    release.set()
    ta.join(20)
    assert got["deferred"] and 0.5 <= took < 5.0 and "removed" not in b.records()["step_000010"]
    assert [x["fits"] for x in map(json.loads, led.log_path.read_text().splitlines())
            if x.get("who") == "b" and x.get("what") == "save point step_000020"] == [False]
    assert box["got"]["verified"]


def test_an_object_in_flight_is_never_cleaned_by_another_path(tmp_path, relay, monkeypatch):
    from stages.teacher_parent_initialization import train_driver as TD
    _ledger(tmp_path, monkeypatch, 4 * SP, names=("a",))
    a = Arm(tmp_path, "a")
    a.save(10)
    hook, entered, release = _blocking(relay, "put", "a/savepoints/step_000020")   #: the bytes are there
    relay.hooks.append(hook)
    ta, box = _in_thread(lambda: a.save(20))
    assert entered.wait(10)
    rec = a.records()["step_000020"]
    assert rec["state"] == "uploading" and TD.lease_live(rec, a.dur)
    with PU.relay_lock():
        steps = [TD.reconcile_save_points(a.ev, "a", a.pod, a.dur, recover=False, force=True),
                 TD.settle_unit("a", a.pod, a.ev, 100, "root/a", a.dur),
                 TD.keep_for_final_room(a.ev, "a", a.dur),
                 TD.reconcile(dict(rec), d=a.dur, scratch=a.pod, recover=False, message="m")]
    assert steps[0] == [{"tag": "step_000020", "state": None, "outcome": "kept", "in_flight": True,
                         "why": "its copy is in flight (a live lease): left alone"}]
    assert steps[3]["in_flight"] and steps[3]["outcome"] == "kept"
    assert not [x for x in relay.log() if x["op"] in ("remove", "probe") and x["prefix"].endswith("step_000020")]
    assert [p for p in relay.state()["paths"] if "step_000020" in p]     #: its bytes are still there
    again = a.m.mirror_once(deadline=time.time() + 5)                     #: another round of the unit (a stray thread)
    assert "in flight" in again["why"] and len([x for x in relay.log() if x["op"] == "put"
                                                 and x["prefix"].endswith("step_000020")]) == 1
    release.set()
    ta.join(20)
    assert box["got"]["verified"] and box["got"]["handoff"]["verified"]


def _dead_lease(scratch: Path) -> dict:
    """A lease as a holder that then died leaves it: opened in another process, which has ended (its heartbeat is
    fresh, its pid gone)."""
    code = ("import json,sys;sys.path[:0]=" + repr([str(REPO / p) for p in ("src", "scripts", "scripts/stages/stage-1")])
            + ";from stages.teacher_parent_initialization import train_driver as TD;"
            f"print(json.dumps(TD.lease_open({str(scratch)!r}, 'A0', 'save point step_000030')))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_a_dead_holder_s_object_is_settled_as_any_uncertain_one(tmp_path, relay, monkeypatch):
    from stages.teacher_parent_initialization import train_driver as TD
    a = Arm(tmp_path, "a")
    a.save(10)
    lease = _dead_lease(a.pod)
    prefix = "root/a/savepoints/step_000030"
    relay.rl.seed({prefix: {"model/w.safetensors": ("c" * 64, SPB, None)}})   #: a partial upload it left
    recs = a.m.records() + [{"tag": "step_000030", "step": 30, "state": "uploading", "planned_bytes": SP,
                             "prefix": prefix, "relay": "relay-double", "bytes": {"model/w.safetensors": SPB},
                             "files_sha256": {"model/w.safetensors": "c" * 64, "resume_identity.json": "d" * 64},
                             "intent_utc": TD.utc(), "lease": lease}]
    TD.write_json(a.ev / "savepoints.json", recs)
    assert Path(lease["beat"]).is_file() and not TD.lease_live(recs[-1], a.dur)
    got = TD.reconcile_save_points(a.ev, "a", a.pod, a.dur, recover=False, force=True)
    assert got[0]["outcome"] == "removed" and a.records()["step_000030"]["removed"]["verified_absent"]
    assert not [p for p in relay.state()["paths"] if "step_000030" in p]
    stale = {**lease, "pid": os.getpid()}                                 #: alive, but its heartbeat stopped
    beat = json.loads(Path(lease["beat"]).read_text())
    Path(lease["beat"]).write_text(json.dumps({**beat, "epoch": time.time() - 3600}))
    assert not TD.lease_live({"lease": stale}, a.dur)
    Path(lease["beat"]).write_text(json.dumps({**beat, "epoch": time.time()}))
    assert TD.lease_live({"lease": stale}, a.dur)


def _die(code: int):
    def hook(op, payload):
        prefix = payload.get("prefix") or (payload.get("record") or {}).get("prefix") or ""
        if op in ("put", "verify") and prefix.endswith("step_000020") and "record.json" not in (payload.get("files")
                                                                                                or {}):
            if op == "put":
                relay_ = hook.relay
                res = relay_.rl.run_online("put", {**payload, "files": {k: v for k, v in payload["files"].items()
                                                                        if k.startswith("model/")}})
                del res
            os._exit(code)
        return None
    return hook


@pytest.mark.parametrize("where", ["upload", "verify"])
def test_a_process_dying_mid_upload_or_mid_verify_leaves_a_record_the_upkeep_settles(tmp_path, relay, monkeypatch,
                                                                                     where):
    """A process that ends inside the copy -- after the weights reached the relay but not its resume identity, or in
    a verification again -- leaves its intent (planned bytes, identity, a lease whose holder is gone). The
    coordinator's settle takes it as any uncertain object: a partial one cleaned, a complete one re-hashed and
    recovered; never left in flight."""
    from stages.teacher_parent_initialization import train_driver as TD
    led = _ledger(tmp_path, monkeypatch, 4 * SP, names=("a",))
    a = Arm(tmp_path, "a")
    a.save(10)
    if where == "verify":
        relay.hooks.append(_stalled_after_upload(relay, "step_000020"))
        relay.faults([{"op": "verify", "match": "root/a/savepoints/step_000020", "mode": "download_error",
                       "nth": [1]}])
        assert a.save(20)["upload_complete"]                         #: every byte there; its verification left
    else:
        a.checkpoint(20)
    hook = _die(17)
    hook.relay = relay
    relay.hooks.insert(0, hook)
    p = mp.get_context("fork").Process(target=a.m.mirror_once)
    p.start()
    p.join(60)
    assert p.exitcode == 17
    relay.hooks.remove(hook)
    rec = a.records()["step_000020"]
    assert rec["state"] == ("verifying" if where == "verify" else "uploading") and rec.get("lease")
    assert not TD.lease_live(rec, a.dur)
    assert led.usage()["uncertain_bytes"] >= SP                           #: still counted while it is unsettled
    got = TD.settle_unit("a", a.pod, a.ev, 100, "root/a", a.dur)
    rec = a.records()["step_000020"]
    if where == "verify":
        assert rec["verified"] and rec["recovered"] and rec["handoff"]["verified"] and got["open"] == []
        assert a.records()["step_000010"]["removed"]["verified_absent"]
    else:
        assert rec["removed"]["verified_absent"] and not [x for x in relay.state()["paths"] if "step_000020" in x]
        assert "removed" not in a.records()["step_000010"]


def test_what_others_record_while_a_copy_is_in_flight_is_kept(tmp_path, relay, monkeypatch):
    """The record's state change after the copy reads the evidence again under the lock: an update another path made
    meanwhile (here, to the previous save point's record) is not overwritten by the copy's stale view."""
    from stages.teacher_parent_initialization import train_driver as TD
    a = Arm(tmp_path, "a")
    a.save(10)
    hook, entered, release = _blocking(relay, "put", "a/savepoints/step_000020")
    relay.hooks.append(hook)
    ta, box = _in_thread(lambda: a.save(20))
    assert entered.wait(10)
    with PU.relay_lock():
        recs = a.m.records()
        next(r for r in recs if r["tag"] == "step_000010")["noted_while_in_flight"] = True
        TD.write_json(a.ev / "savepoints.json", recs)
    release.set()
    ta.join(20)
    assert box["got"]["verified"] and a.records()["step_000010"].get("noted_while_in_flight") is True


def test_a_recovery_s_verifying_download_gives_the_lock_up(tmp_path, relay, monkeypatch):
    """An older save point complete on the relay but unverified (its answer lost) is recovered by the next round's
    upkeep -- with the relay lock given up for its download, so another unit's step proceeds meanwhile."""
    a = Arm(tmp_path, "a")
    a.save(10)
    relay.faults([{"op": "put", "match": "root/a/savepoints/step_000020", "mode": "timeout_after", "nth": [1]},
                  {"op": "put", "match": "root/a/savepoints/step_000020", "mode": "timeout_before", "nth": [2]}])
    a.save(20)
    a.m.mirror_once()
    assert a.records()["step_000020"]["state"] == "uncertain"
    hook, entered, release = _blocking(relay, "verify", "a/savepoints/step_000020", before=True)
    relay.hooks.append(hook)
    ta, box = _in_thread(lambda: a.save(30))
    assert entered.wait(10)
    try:
        with PU.relay_lock(deadline=time.time() + 3):
            free = True
            recs = a.m.records()                    #: another writer, meanwhile: kept when the recovery records
            next(r for r in recs if r["tag"] == "step_000010")["noted_while_verifying"] = True
            from stages.teacher_parent_initialization import train_driver as TD
            TD.write_json(a.ev / "savepoints.json", recs)
    except PU.RelayLockTimeout:
        free = False
    release.set()
    ta.join(20)
    assert free, "the lock was held through the recovery's download"
    recs = a.records()
    assert recs["step_000020"]["recovered"] and box["got"]["verified"] and box["got"]["handoff"]["verified"]
    assert recs["step_000010"].get("noted_while_verifying") is True and "lease" not in recs["step_000020"]


def test_the_coordinator_s_settle_gives_the_lock_up_for_a_recovery(tmp_path, relay, monkeypatch):
    """An ended unit's complete, unverified save point is recovered by the coordinator (`settle_unit`) with the lock
    given up for its verifying download: the unit still running is not held back."""
    from stages.teacher_parent_initialization import train_driver as TD
    a = Arm(tmp_path, "a")
    a.save(10)
    relay.faults([{"op": "put", "match": "root/a/savepoints/step_000020", "mode": "timeout_after", "nth": [1]}])
    a.save(20)                                                            #: then its process ends
    hook, entered, release = _blocking(relay, "verify", "a/savepoints/step_000020", before=True)
    relay.hooks.append(hook)

    def coordinator():
        with PU.relay_lock() as hold:
            return TD.settle_unit("a", a.pod, a.ev, 100, "root/a", a.dur, unlocked=PU.released(hold))
    th, box = _in_thread(coordinator)
    assert entered.wait(10)
    try:
        with PU.relay_lock(deadline=time.time() + 3):
            free = True
    except PU.RelayLockTimeout:
        free = False
    release.set()
    th.join(20)
    assert free, "the coordinator held the lock through the recovery's download"
    rec = a.records()["step_000020"]
    assert rec["recovered"] and rec["handoff"]["verified"] and box["got"]["open"] == []


def test_a_final_s_copy_runs_with_the_lock_given_up(tmp_path, relay, monkeypatch):
    from stages.single_operator_budget import train_driver as SD
    _ledger(tmp_path, monkeypatch, 4 * SP, names=("a",))
    a = Arm(tmp_path, "a")
    a.save(10)
    model = a.pod / "final"
    model.mkdir()
    with open(model / "model.safetensors", "wb") as f:
        f.write(b"final")
        f.truncate(2 << 20)
    (model / "config.json").write_text("{}")
    (a.pod / "run_completion.json").write_text("{}")
    hook, entered, release = _blocking(relay, "put", "a/final/")
    relay.hooks.append(hook)
    row = {}
    th, box = _in_thread(lambda: SD.secure_final("a", model, a.pod, {"schedule": {"total_steps": 100}}, a.ev,
                                                 "root/a", a.dur, row, sleep=lambda s: None))
    assert entered.wait(10)
    fin = json.loads((a.ev / "final.json").read_text())
    assert fin["state"] == "uploading" and fin["lease"]                   #: reserved, leased, then the lock given up
    with PU.relay_lock(deadline=time.time() + 3):
        pass
    release.set()
    th.join(20)
    fin = json.loads((a.ev / "final.json").read_text())
    assert "error" not in box and fin["verified"] and fin["handoff"]["verified"] and "lease" not in fin
    assert row["final_relay_lock"]["released_seconds"] >= 0
    assert a.records()["step_000010"]["removed"]["verified_absent"]


# ---- the small evidence: its own cadence, whole files only ---------------------------------------------------------

def test_evidence_is_published_whole_complete_lines_and_parsing_json_only(tmp_path):
    from stages.teacher_parent_initialization import train_driver as TD
    src, dest = tmp_path / "train_log.jsonl", tmp_path / "ev" / "train_log.jsonl"
    src.write_text('{"step": 1}\n{"step": 2}\n{"st')
    assert TD.publish_small(src, dest) and dest.read_text() == '{"step": 1}\n{"step": 2}\n'
    src.write_text('{"step": 1}\n{"step": 2}\n{"step": 3}\n')
    assert TD.publish_small(src, dest) and dest.read_text().count("\n") == 3
    src.write_text('{"step": 1}\n')                                       #: an older reading never moves it back
    assert not TD.publish_small(src, dest) and dest.read_text().count("\n") == 3
    j, jd = tmp_path / "run_completion.json", tmp_path / "ev" / "run_completion.json"
    j.write_text('{"final_step": 9}')
    assert TD.publish_small(j, jd)
    j.write_text('{"final_step": 1')                                      #: its writer is mid-write
    assert not TD.publish_small(j, jd) and json.loads(jd.read_text()) == {"final_step": 9}
    assert not [p for p in (tmp_path / "ev").iterdir() if p.name.startswith(".")]


def test_a_concurrent_reader_never_sees_a_partial_evidence_file(tmp_path):
    from stages.teacher_parent_initialization import train_driver as TD
    src, dest = tmp_path / "train_log.jsonl", tmp_path / "ev" / "train_log.jsonl"
    j, jd = tmp_path / "config.json", tmp_path / "ev" / "config.json"
    src.write_text("")
    j.write_text("{}")
    stop, bad = threading.Event(), []

    def trainer():                                   #: writes as a trainer does: lines in pieces, JSON in place
        i = 0
        while not stop.is_set():
            with src.open("a") as f:
                f.write('{"step": %d, ' % i)
                f.flush()
                time.sleep(0.001)
                f.write('"loss": 1.0}\n')
            with j.open("w") as f:
                f.write('{"steps": ')
                f.flush()
                time.sleep(0.001)
                f.write(f"{i}}}")
            i += 1

    def mirror():
        while not stop.is_set():
            TD.publish_small(src, dest)
            TD.publish_small(j, jd)

    def reader():
        while not stop.is_set():
            for p in (dest, jd):
                if not p.is_file():
                    continue
                text = p.read_text()
                try:
                    if p.suffix == ".jsonl":
                        assert text == "" or text.endswith("\n")
                        [json.loads(x) for x in text.splitlines()]
                    else:
                        json.loads(text)
                except (AssertionError, ValueError) as exc:
                    bad.append((p.name, text[-80:], repr(exc)))
    ths = [threading.Thread(target=f, daemon=True) for f in (trainer, mirror, reader, reader)]
    for t in ths:
        t.start()
    time.sleep(1.0)
    stop.set()
    for t in ths:
        t.join(5)
    assert not bad, bad[:3]
    assert dest.read_text().count("\n") > 5


def test_evidence_flows_while_a_transfer_is_in_flight_and_the_lock_is_held(tmp_path, relay, monkeypatch):
    a = Arm(tmp_path, "a", evidence_every_seconds=0.05)
    a.save(10)
    log = a.pod / "train_log.jsonl"
    log.write_text('{"step": 10}\n')
    hook, entered, release = _blocking(relay, "put", "a/savepoints/step_000020")
    relay.hooks.append(hook)
    a.checkpoint(20)
    a.m.every = 0.05
    a.m.start()
    try:
        assert entered.wait(10), "the rotation never started its copy"
        with PU.relay_lock():                         #: held here, and arm a's copy in flight
            with log.open("a") as f:
                f.write('{"step": 11}\n')
            (a.pod / "run_completion.json").write_text('{"final_step": 11}')
            t0, seen = time.time(), ""
            while time.time() - t0 < 5:
                p = a.ev / "train" / "train_log.jsonl"
                seen = p.read_text() if p.is_file() else ""
                if '"step": 11' in seen and (a.ev / "train" / "run_completion.json").is_file():
                    break
                time.sleep(0.02)
        assert '"step": 11' in seen, "the evidence waited for the transfer or the lock"
    finally:
        release.set()
        assert a.m.close(wait_s=20)
    assert a.records()["step_000020"]["verified"]


# ---- the pair's coordinator: an ended arm's settle never holds the loop ------------------------------------------

def test_the_coordinator_keeps_relaying_while_an_ended_arm_settles(tmp_path):
    from stages.depth_merge import pair_driver as PD
    arms = ("arm_x", "arm_y")
    plans = []
    for arm in arms:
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
                self.returncode = 0
            return self.returncode
    kids = [Child(2), Child(40)]
    it = iter(kids)
    seen = {}

    def settle(name, out_dir, ev_unit, total, prefix, dur):
        t0 = time.time()
        while kids[1].returncode is None and time.time() - t0 < 5:   #: a long verify: the other arm goes on meanwhile
            time.sleep(0.01)
        seen["waited_out"] = kids[1].returncode is None
        return {"open": []}
    a = argparse.Namespace(plans=",".join(plans), unit_deadline_hours="1,1", gpus="0,1", out=str(tmp_path / "out"),
                           status=str(tmp_path / "st"), work=str(tmp_path / "work"), attempt="A1",
                           relay_capacity_bytes=100, relay_object_allowance_bytes=0, python="py",
                           authorization="a", vllm_python="v", session_deadline_utc=None, prefix_root=None,
                           resume=None, barrier_timeout_minutes=1, first_ready_timeout_minutes=1, poll_seconds=0)
    orig = PU.Barrier.coordinate
    PU.Barrier.coordinate = lambda self, alive, **kw: {"released": True, "trainers": list(arms)}
    try:
        doc = PD.run(a, popen=lambda *x, **k: next(it), clock=time.time, sleep=lambda s: time.sleep(0.005),
                     settle=settle)
    finally:
        PU.Barrier.coordinate = orig
    assert seen == {"waited_out": False}, "the coordinator's loop waited for the settle"
    assert doc["arms"][arms[0]]["settle"]["open"] == [] and doc["arms"][arms[0]]["settle"]["rounds"] == 1
