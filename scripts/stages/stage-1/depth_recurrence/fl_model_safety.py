#!/usr/bin/env python3
"""The model-safety and capacity counterexamples of the maintainer's review of 08e8f625 (P1-A1, P1-A2, P1-B, P2), run
on the SAME inputs through the code of two trees: the review base and this one ($0, dev box, nothing on the network).

What is real: `relay.py` itself -- `put`, `probe`, `verify`, `remove`, `records`, `get`, run through its own `_main`
in this process, so every answer has the shape and the exception handling a child process gives -- the save-point
rotation (`train_driver.SavepointMirror`), the reconciliation, the takeover (`restore_savepoint`, the final's), the
final (`single_operator_budget.train_driver.secure_final`) and the unit's state machine (`run_unit`) bound to the two
FL training plans (their configs, the trainer's completion record checked as on the pod: `a1_units.completion`,
`completion.final_identity_problems`), and the relay ledger (`parallel_units.RelayLedger`). What is a stand-in: the
hub's HTTP API (`Hub`: its tree, LFS objects that outlive their paths until permanently deleted, git blob ids, the
storage quota, and injected faults: a download that times out, an upload whose answer is lost, a quota refusal), the
weights (a few hundred bytes each; their sizes are the review's), the trainer and the evaluation (`run_unit`'s
branch is recorded: ``training`` when it would start the trainer, ``evaluation`` when it would evaluate).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/fl_model_safety.py [--code-root <tree>] [--scenario <name> ...]
    PYTHONPATH=... .venv/bin/python scripts/stages/stage-1/depth_recurrence/fl_model_safety.py \\
        --review-base <worktree of 08e8f625> --out logs/stages/stage-1/depth_recurrence/results/fl_model_safety.json

``--review-base`` runs every scenario through the base's code and through this tree's, each in its own process, and
writes both with the verdicts. Every scenario runs under a temporary directory; no real record is written.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve()
ARMS = ("depth_loop_rfl_mse", "depth_loop_ufl_mse")
PLANS = "logs/stages/stage-1/depth_recurrence/plans/training_plan_{arm}.json"
POINTER = "record.json"
LFS_SUFFIXES = (".safetensors", ".pt", ".bin")
#: the review's save point: 2,074 bytes planned, of which the model file is 800 (P1-B)
SAVE_POINT = {"model/model.safetensors": 800, "trainer_state.pt": 1200}


def setup(code_root: Path) -> None:
    for p in ("src", "scripts", "scripts/stages/stage-1"):
        sys.path.insert(0, str(code_root / p))


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---- the hub's API, in memory -------------------------------------------------------------------------------------

class _Lfs:
    def __init__(self, sha, size):
        self.sha256, self.size = sha, size


class _File:
    def __init__(self, path, data: bytes):
        self.path, self.size = path, len(data)
        if path.endswith(LFS_SUFFIXES):
            self.lfs, self.blob_id = _Lfs(hashlib.sha256(data).hexdigest(), len(data)), None
        else:
            self.lfs = None
            self.blob_id = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class _LfsObj:
    def __init__(self, oid, size):
        self.file_oid, self.size = oid, size


class Hub:
    """The hub as `relay.py` calls it: ``tree`` (path -> bytes), ``lfs`` (sha256 -> bytes; an object stays after its
    path is deleted until it is permanently deleted), the storage quota (``would_accept``), every call logged.
    ``faults``: ``{"call": download | upload | quota | tree | commit, "match": <substring of the path>, "nth": [n] | "all",
    "error": <exception name>}`` -- the n-th matching call raises (an upload raises AFTER its bytes landed when
    ``"after": true``); a ``quota`` fault refuses."""

    def __init__(self):
        self.tree: dict[str, bytes] = {}
        self.lfs: dict[str, bytes] = {}
        self.calls: list[dict] = []
        self.faults: list[dict] = []
        self.counts: dict[str, int] = {}
        self.fired: list[dict] = []

    def _fault(self, call: str, path: str) -> dict | None:
        for i, f in enumerate(self.faults):
            if f["call"] != call or f.get("match", "") not in path:
                continue
            k = f"{i}|{call}"
            self.counts[k] = self.counts.get(k, 0) + 1
            if f.get("nth") == "all" or self.counts[k] in f.get("nth", [1]):
                self.fired.append({"fault": i, "call": call, "path": path, "n": self.counts[k]})
                return f
        return None

    @staticmethod
    def _raise(f: dict, path: str):
        exc = {"TimeoutError": TimeoutError, "PermissionError": PermissionError,
               "ConnectionError": ConnectionError, "OSError": OSError}.get(f.get("error", "TimeoutError"), TimeoutError)
        raise exc(f"injected {f.get('error', 'TimeoutError')} at {path}")

    def object_bytes(self) -> int:
        """What the repository stores, pointers excluded (the bytes a record counts): every LFS object once, and every
        small file once per content (git keeps one blob per content, whatever paths name it)."""
        small = {hashlib.sha256(v).hexdigest(): len(v) for p, v in self.tree.items()
                 if not p.endswith(LFS_SUFFIXES) and not p.endswith(POINTER)}
        return sum(len(v) for v in self.lfs.values()) + sum(small.values())

    def under(self, prefix: str) -> list[str]:
        return sorted(p for p in self.tree if p.startswith(prefix.rstrip("/") + "/"))

    def api(self, token=None):
        hub = self

        class Api:
            def get_paths_info(self, repo, paths, repo_type=None):
                return [_File(p, hub.tree[p]) for p in paths if p in hub.tree]

            def list_repo_tree(self, repo, path_in_repo=None, recursive=True, repo_type=None):
                from huggingface_hub.errors import EntryNotFoundError
                f = hub._fault("tree", path_in_repo or "")
                if f:
                    hub._raise(f, path_in_repo or "")
                pre = (path_in_repo or "").rstrip("/") + "/" if path_in_repo else ""
                out = [_File(p, d) for p, d in sorted(hub.tree.items()) if p.startswith(pre)]
                if path_in_repo and not out:
                    raise EntryNotFoundError("no such path")
                return out

            def list_lfs_files(self, repo):
                return [_LfsObj(o, len(d)) for o, d in hub.lfs.items()]

            def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type=None, commit_message=None):
                f = hub._fault("upload", path_in_repo)
                if f and not f.get("after"):
                    hub.calls.append({"call": "upload", "path": path_in_repo, "fault": "before"})
                    hub._raise(f, path_in_repo)
                data = Path(path_or_fileobj).read_bytes()
                hub.tree[path_in_repo] = data
                if path_in_repo.endswith(LFS_SUFFIXES):
                    hub.lfs[hashlib.sha256(data).hexdigest()] = data
                hub.calls.append({"call": "upload", "path": path_in_repo, "bytes": len(data)})
                if f:
                    hub._raise(f, path_in_repo)

            def create_commit(self, repo, operations, commit_message=None, repo_type=None):
                where = ",".join(op.path_in_repo for op in operations)
                f = hub._fault("commit", where)
                if f:
                    hub.calls.append({"call": "delete_paths", "fault": f.get("error", "TimeoutError")})
                    hub._raise(f, where)
                for op in operations:
                    hub.tree.pop(op.path_in_repo, None)
                hub.calls.append({"call": "delete_paths", "paths": [op.path_in_repo for op in operations]})

            def permanently_delete_lfs_files(self, repo, objs, rewrite_history=True):
                for o in objs:
                    hub.lfs.pop(o.file_oid, None)
                hub.calls.append({"call": "delete_lfs", "oids": [o.file_oid[:12] for o in objs],
                                  "bytes": sum(int(o.size) for o in objs)})
        return Api()

    def download(self, repo, path, repo_type=None, token=None, cache_dir=None, force_download=False):
        from huggingface_hub.errors import EntryNotFoundError
        f = self._fault("download", path)
        if f:
            self.calls.append({"call": "download", "path": path, "fault": f.get("error", "TimeoutError")})
            self._raise(f, path)
        if path not in self.tree:
            raise EntryNotFoundError(path)
        p = Path(cache_dir) / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.tree[path])
        return str(p)

    def would_accept(self, repo, sizes, token=None):
        f = self._fault("quota", ",".join(str(s) for s in sizes))
        self.calls.append({"call": "quota", "bytes": sum(sizes), "accepted": f is None})
        return argparse.Namespace(accepted=f is None, reason="injected refusal" if f else "fits")


# ---- one process's wiring -----------------------------------------------------------------------------------------

class Wiring:
    """Every relay call of this process goes to ``hub`` through `relay.py`'s own ``_main`` (as its child would run
    it); the trainer and the evaluation are replaced by branch recorders. `restore` puts everything back."""

    def __init__(self, hub: Hub, tmp: Path):
        import huggingface_hub
        from aadistill.runtime import hub_capacity
        from stages.single_operator_budget import completion as CP
        from stages.single_operator_budget import train_driver as SD
        from stages.teacher_parent_initialization import relay as R
        from stages.teacher_parent_initialization import train_driver as TD
        from shared.pod import parallel_units as PU
        self.hub, self.ops, self.branch = hub, [], []
        self.saved = [(huggingface_hub, "HfApi"), (huggingface_hub, "hf_hub_download"), (hub_capacity, "would_accept"),
                      (R, "run_online"), (R, "_token"), (TD, "_sleep"), (SD, "train_unit"), (CP, "complete_set")]
        self.saved = [(m, n, getattr(m, n)) for m, n in self.saved]
        self.env = {k: os.environ.get(k) for k in (PU.LOCK_ENV, PU.LEDGER_ENV, R.PARENT_ENV)}
        huggingface_hub.HfApi = hub.api
        huggingface_hub.hf_hub_download = hub.download
        hub_capacity.would_accept = hub.would_accept
        R._token = lambda token_file=None: None
        TD._sleep = lambda s: None
        main = R._main
        self.before_op = None

        def run_online(op, payload, timeout_s=0, **_kw):
            if self.before_op is not None:
                self.before_op(op, payload)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                main([op, json.dumps(payload, default=str)])
            lines = [x for x in buf.getvalue().splitlines() if x.startswith("{")]
            got = json.loads(lines[-1]) if lines else {"verified": False, "error": "no answer"}
            self.ops.append({"op": op, "prefix": (payload.get("prefix") or (payload.get("record") or {}).get("prefix")),
                             "files": sorted(payload.get("files") or {}), "whole_prefix": payload.get("whole_prefix"),
                             **{k: got.get(k) for k in ("verified", "state", "outcome", "verified_absent", "refused",
                                                        "error", "uploaded", "foreign")}})
            return got
        R.run_online = run_online

        class Branch(Exception):
            pass
        self.Branch = Branch

        def train_unit(u, row, *a, **k):
            self.branch.append("training")
            raise Branch("training")

        def complete_set(d, target, mode, out, **k):
            self.branch.append(f"evaluation:{mode}")
            return {"complete": True, "stand_in": "the evaluation is not run here"}
        SD.train_unit = train_unit
        CP.complete_set = complete_set
        os.environ[PU.LOCK_ENV] = str(tmp / "relay.lock")
        os.environ.pop(PU.LEDGER_ENV, None)
        os.environ.pop(R.PARENT_ENV, None)

    def restore(self) -> None:
        for m, n, v in self.saved:
            setattr(m, n, v)
        for k, v in self.env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class Unit:
    """One FL unit: its formal plan (configs, evaluations, durability) with only the pod's paths moved under ``tmp``,
    its evidence directory (``out/<unit>``) and its pod directory."""

    def __init__(self, tmp: Path, arm: str, *, out: str = "out", pod: str = "pod", dur: dict | None = None):
        from stages.teacher_parent_initialization import train_driver as TD
        root = Path(os.environ.get("AADISTILL_FL_SAFETY_REPO") or HERE.parents[4])
        self.plan = json.loads((root / PLANS.format(arm=arm)).read_text())
        self.plan_sha256 = hashlib.sha256((root / PLANS.format(arm=arm)).read_bytes()).hexdigest()
        self.plan = copy.deepcopy(self.plan)
        self.u = self.plan["units"][0]
        self.name, self.arm = self.u["unit"], arm
        self.u["config"]["out_dir"] = str(tmp / pod / self.name / "train")
        self.u["config"]["student_path"] = str(tmp / pod / self.name / "init")
        self.cfg = self.u["config"]
        self.steps = int(self.cfg["schedule"]["total_steps"])
        self.unit_prefix = f"{self.plan['relay_prefix_root']}/{arm}/{self.name}"
        self.dur = {**TD.durability(self.plan), **(dur or {})}
        self.out = tmp / out
        self.ev = self.out / self.name
        self.pod = Path(self.cfg["out_dir"])
        self.ev.mkdir(parents=True, exist_ok=True)
        self.pod.mkdir(parents=True, exist_ok=True)
        self.alerts: list[str] = []

    def save_point(self, step: int, salt: str = "a", identity: str = "{}", shared_state: bool = False) -> str:
        """A save point on this pod; ``shared_state``: its trainer state byte-identical to every other save point
        written with it (one LFS object on the hub, named by several paths)."""
        tag = f"step_{step:06d}"
        ck = self.pod / "checkpoints" / tag
        for rel, n in SAVE_POINT.items():
            p = ck / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            seed = f"{salt}:shared:{rel}:" if shared_state and rel == "trainer_state.pt" else f"{salt}:{tag}:{rel}:"
            p.write_bytes((seed.encode() * n)[:n])
        (ck / "resume_identity.json").write_text((identity + " " * 74)[:74])
        (self.pod / "checkpoints" / "latest.txt").write_text(tag + "\n")
        return tag

    def mirror(self, attempt: str = "A1"):
        from stages.teacher_parent_initialization import train_driver as TD
        return TD.SavepointMirror(self.name, self.pod, self.ev, self.steps, self.unit_prefix, d=self.dur,
                                  attempt=attempt, alert=self.alerts.append)

    def final(self, salt: str = "f", gen: str = "{}") -> Path:
        """The trained final on this pod: its weights and the trainer's completion record of THIS config."""
        from aadistill.infrastructure.manifest import sha256_json
        model = self.pod / "checkpoints" / f"step_{self.steps:06d}" / "model"
        model.mkdir(parents=True, exist_ok=True)
        (model / "model.safetensors").write_bytes((f"{salt}:weights:".encode() * 400)[:3000])
        (model / "config.json").write_text('{"architectures": ["stand-in"]}')
        (model / "generation_config.json").write_text(gen)
        rec = {"config_sha256": sha256_json(self.cfg), "final_step": self.steps, "planned_total_steps": self.steps,
               "completed_all_steps": True, "stand_in": salt}
        (self.pod / "run_completion.json").write_text(json.dumps(rec, sort_keys=True))
        (self.ev / "train").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.pod / "run_completion.json", self.ev / "train" / "run_completion.json")
        return model

    def records(self) -> dict:
        p = self.ev / "savepoints.json"
        return {r["tag"]: r for r in json.loads(p.read_text())} if p.is_file() else {}

    def final_json(self) -> dict | None:
        p = self.ev / "final.json"
        return json.loads(p.read_text()) if p.is_file() else None


@contextlib.contextmanager
def bound(arm: str):
    """SOB1's chain bound to the FL design, as the FL driver binds it."""
    from stages.depth_merge import common as DC
    from stages.depth_recurrence import launch as L
    from stages.single_operator_budget import common as SC
    before = DC.bind_for(arm, L.VARIANT.kind_designs.get("v3_mse_fl_train"))
    try:
        yield
    finally:
        SC.restore(before)


def age(ev_unit: Path, seconds: float) -> None:
    """The evidence was pulled ``seconds`` ago: every upload it records ended that much earlier (the takeover reads
    it after the settle window)."""
    def shift(r: dict) -> None:
        for k in ("intent_epoch", "ended_epoch"):
            if r.get(k):
                r[k] = float(r[k]) - seconds
        for k in ("intent_utc", "ended_utc", "utc"):
            if r.get(k):
                try:
                    import calendar
                    t = calendar.timegm(time.strptime(r[k], "%Y-%m-%dT%H:%M:%SZ")) - seconds
                    r[k] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))
                except ValueError:
                    pass
        for e in r.get("earlier_tries") or []:
            shift(e)
        for k in ("upload_tries", "reconciled", "remove_attempts"):
            for x in r.get(k) or []:
                if isinstance(x, dict) and x.get("utc"):
                    shift({"utc": x["utc"]})
    for name in ("final.json", "savepoints.json"):
        p = ev_unit / name
        if p.is_file():
            doc = json.loads(p.read_text())
            for r in (doc if isinstance(doc, list) else [doc]):
                shift(r)
            p.write_text(json.dumps(doc, indent=1))


def snapshot_at(w: Wiring, when, src: Path, dest: Path) -> None:
    """Copy the evidence directory ``src`` to ``dest`` (what the dev box pulled) right before the first relay call
    ``when(op, payload)`` selects -- before its bytes move."""
    def hook(op, payload):
        if not dest.exists() and when(op, payload):
            shutil.copytree(src, dest)
    w.before_op = hook


def run_unit(u: Unit, w: Wiring, *, attempt: str = "A2", deadline_utc: str | None = None) -> dict:
    """`single_operator_budget.train_driver.run_unit` on ``u`` (its plan, its evidence): the branch it takes."""
    from stages.single_operator_budget import train_driver as SD
    record = {"units": {}}
    a = argparse.Namespace(session_deadline_utc=deadline_utc, vllm_python="vllm-python", unit_deadline_hours=24.0,
                           attempt=attempt)
    marks = []
    try:
        with bound(u.arm):
            SD.run_unit(u.u, out=u.out, record=record, dur=u.dur, prefix_root=u.plan["relay_prefix_root"],
                        snap=u.pod, a=a, attempt=attempt, mark=marks.append, save=lambda: None, plan=u.plan)
        res = "done"
    except w.Branch:
        res = "training"
    except Exception as exc:  # noqa: BLE001 -- recorded: the unit stopped
        res = f"stopped: {type(exc).__name__}: {str(exc)[:300]}"
    row = record["units"].get(u.name, {})
    fi = row.get("final_incomplete") or {}
    return {"result": res, "branch": list(w.branch), "marks": [m for m in marks if m.startswith("RELAY_")],
            "state_at_start": row.get("state_at_start"), "final_at_takeover": _brief(row.get("final_at_takeover")),
            "final_incomplete": {k: fi.get(k) for k in ("outcome", "missing_held_here", "found")} if fi else None,
            "restored_step": (row.get("restored_savepoint") or {}).get("step")}


def _brief(x):
    if not isinstance(x, dict):
        return x
    return {k: x.get(k) for k in ("state", "outcome", "why", "protected") if k in x}


def same_bytes(hub: Hub, prefix: str, files: dict) -> dict:
    """Per file of a record: on the hub at its path WITH the record's bytes (its sha256)."""
    return {n: f"{prefix}/{n}" in hub.tree and hashlib.sha256(hub.tree[f"{prefix}/{n}"]).hexdigest() == sha
            for n, sha in sorted(files.items())}


def final_present(hub: Hub, rec: dict | None) -> dict:
    """Whether every file of a final record is on the hub with the record's bytes, its pointer names those files, and
    its model's LFS object is stored."""
    if not rec:
        return {"files": None}
    pre, files = rec["prefix"], rec.get("files_sha256") or {}
    ptr = hub.tree.get(f"{pre}/{POINTER}")
    named = ({k: v for k, v in (json.loads(ptr).get("files_sha256") or {}).items() if k != POINTER} == files
             if ptr else False)
    return {"prefix": pre, "files": same_bytes(hub, pre, files), "pointer": bool(ptr), "pointer_names_it": named,
            "model_lfs_object": files.get("model.safetensors") in hub.lfs}


def left_of(hub: Hub, rec: dict | None) -> dict:
    """What one object's record still has on the hub: paths under its prefix and stored LFS objects of its bytes."""
    if not rec:
        return {"paths": [], "lfs_bytes": 0}
    oids = set((rec.get("files_sha256") or {}).values())
    return {"paths": hub.under(rec["prefix"]), "lfs_bytes": sum(len(v) for o, v in hub.lfs.items() if o in oids)}


def removals(w: Wiring, prefix_part: str) -> list[dict]:
    return [o for o in w.ops if o["op"] == "remove" and prefix_part in str(o.get("prefix"))]


# ---- P1-A1: a published final, read from evidence pulled before its handoff -------------------------------------------

def published_final_and_stale_evidence(tmp: Path, arm: str, *, verify_timeout: bool) -> dict:
    """The review's A1: step 8,832 durable; the final's intent recorded and the evidence pulled before its upload
    ended; the session then uploads, verifies and publishes the final and retires the save points (`final_problems`
    empty); the pod is lost. A new session holds only the pulled evidence, an hour later, and runs `run_unit`; with
    ``verify_timeout`` one download of the final's weights times out once (then the network is fine)."""
    from stages.single_operator_budget import completion as CP
    from stages.single_operator_budget import train_driver as SD
    hub = Hub()
    w = Wiring(hub, tmp)
    try:
        u = Unit(tmp, arm)
        m = u.mirror("A1")
        u.save_point(7728)
        m.mirror_once()
        u.save_point(8832)
        m.mirror_once()
        model = u.final()
        snap = tmp / "pulled" / u.name
        snapshot_at(w, lambda op, pl: op == "put" and "/final/" in pl.get("prefix", "")
                    and POINTER not in (pl.get("files") or {}), u.ev, snap)
        row: dict = {}
        SD.secure_final(u.name, model, u.pod, u.cfg, u.ev, u.unit_prefix, u.dur, row, sleep=lambda s: None)
        w.before_op = None
        with bound(arm):
            problems = CP.final_problems(u.out, u.name, plan=u.plan)
        published = u.final_json()
        first = {"final_problems": problems, "final_published": bool((published.get("handoff") or {}).get("verified")),
                 "save_points_left": hub.under(f"{u.unit_prefix}/savepoints"),
                 "pulled_final_state": json.loads((snap / "final.json").read_text()).get("state")}
        # the new session: the pulled evidence only, a fresh pod, an hour later
        shutil.rmtree(tmp / "pod")
        u2 = Unit(tmp, arm, out="out2")
        shutil.rmtree(u2.ev)
        shutil.copytree(snap, u2.ev)
        age(u2.ev, 3600)
        if verify_timeout:
            hub.faults.append({"call": "download", "match": f"{published['prefix']}/model.safetensors", "nth": [1],
                               "error": "TimeoutError"})
        w.ops.clear()
        took = run_unit(u2, w)
        return {"arm": arm, "first_session": first, "takeover": took,
                "final_after": final_present(hub, published),
                "relay_ops_at_takeover": [o for o in w.ops if o["op"] in ("probe", "verify", "remove")],
                "removed_final": bool(removals(w, "/final/")), "faults_fired": hub.fired}
    finally:
        w.restore()


# ---- P1-A2: other weights at a published object's prefix --------------------------------------------------------------

def published_save_point_and_foreign_bytes(tmp: Path, arm: str, *, same_identity: bool = True) -> dict:
    """The review's A2: attempt A1 uploads and publishes step 8,832; attempt A2, whose evidence lacks A1's record,
    tries other weights at the same prefix (the relay refuses them as ``foreign``)."""
    hub = Hub()
    w = Wiring(hub, tmp)
    try:
        u = Unit(tmp, arm)
        m = u.mirror("A1")
        u.save_point(7728)
        m.mirror_once()
        pulled = tmp / "pulled"
        shutil.copytree(u.ev, pulled / u.name)          #: what A2's evidence holds: 7728 only
        u.save_point(8832)
        m.mirror_once()
        a1 = u.records()["step_008832"]
        before = hub.under(f"{a1['prefix']}")
        shutil.rmtree(tmp / "pod")
        u2 = Unit(tmp, arm, out="out2")
        shutil.rmtree(u2.ev)
        shutil.copytree(pulled / u.name, u2.ev)
        u2.save_point(7728, salt="b")
        u2.save_point(8832, salt="b", identity="{}" if same_identity else '{"other": 1}')
        w.ops.clear()
        got = u2.mirror("A2").mirror_once()
        after = hub.under(f"{a1['prefix']}")
        rec = u2.records().get("step_008832") or {}
        return {"arm": arm, "a1_published_files": before, "after": after, "a1_files_kept": after == before,
                "a2_record": {k: rec.get(k) for k in ("state", "verified", "attempt", "published_by", "found")}
                | {"conflict": bool(rec.get("conflict")), "handoff": (rec.get("handoff") or {}).get("verified")},
                "mirror_result": {k: (got or {}).get(k) for k in ("state", "verified", "refused", "why")},
                "removals": removals(w, "savepoints/step_008832"), "alerts": u2.alerts}
    finally:
        w.restore()


def published_final_identity_conflict(tmp: Path, arm: str) -> dict:
    """A published final, and another attempt's final at the same prefix (the same weights, another
    ``generation_config.json``) whose evidence lacks the first one's record: `secure_final` meets other bytes there."""
    from stages.single_operator_budget import train_driver as SD
    hub = Hub()
    w = Wiring(hub, tmp)
    try:
        u = Unit(tmp, arm)
        u.save_point(8832)
        u.mirror("A1").mirror_once()
        model = u.final()
        SD.secure_final(u.name, model, u.pod, u.cfg, u.ev, u.unit_prefix, u.dur, {}, sleep=lambda s: None)
        a1 = u.final_json()
        before = hub.under(a1["prefix"])
        (u.ev / "final.json").unlink()
        model2 = u.final(gen='{"other": true}')
        w.ops.clear()
        try:
            SD.secure_final(u.name, model2, u.pod, u.cfg, u.ev, u.unit_prefix, {**u.dur, "final_put_attempts": 2}, {},
                            sleep=lambda s: None)
            res = "secured"
        except Exception as exc:  # noqa: BLE001
            res = f"stopped: {type(exc).__name__}: {str(exc)[:240]}"
        return {"arm": arm, "result": res, "a1_files": before, "after": hub.under(a1["prefix"]),
                "a1_final_kept": final_present(hub, a1), "removals": removals(w, "/final/")}
    finally:
        w.restore()


# ---- a complete final whose verification cannot finish -------------------------------------------------------------

def complete_final_verify_unavailable(tmp: Path, arm: str) -> dict:
    """Every byte of the final uploaded, its verifying download fails (the answer lost); the pod is lost; on the new
    pod the download service stays unavailable for the whole takeover."""
    from stages.single_operator_budget import train_driver as SD
    from shared.pod import parallel_units as PU
    hub = Hub()
    w = Wiring(hub, tmp)
    try:
        u = Unit(tmp, arm, dur={"final_put_attempts": 1})
        u.save_point(8832)
        u.mirror("A1").mirror_once()
        model = u.final()
        hub.faults.append({"call": "download", "match": "/final/", "nth": "all", "error": "ConnectionError"})
        try:
            SD.secure_final(u.name, model, u.pod, u.cfg, u.ev, u.unit_prefix, u.dur, {}, sleep=lambda s: None)
        except Exception:  # noqa: BLE001
            pass
        rec = u.final_json()
        shutil.rmtree(tmp / "pod")
        u2 = Unit(tmp, arm, out="out2")
        shutil.rmtree(u2.ev)
        shutil.copytree(u.ev, u2.ev)
        age(u2.ev, 3600)
        w.ops.clear()
        took = run_unit(u2, w)
        occ = PU.occupancy([u2.out])
        return {"arm": arm, "uploaded_state": rec.get("state"), "takeover": took, "final_after": final_present(hub, rec),
                "removed_final": bool(removals(w, "/final/")),
                "ledger_counts_final": any(x["what"] == "final" and x["bytes"] > 0 for x in occ["items"])}
    finally:
        w.restore()


# ---- P1-B: a partial upload, then a retry the quota refused -----------------------------------------------------------

class Meter:
    """The ledger's count beside what the relay really gained since the session started, after every step."""

    def __init__(self, hub: Hub, ledger):
        self.hub, self.ledger, self.start, self.rows = hub, ledger, hub.object_bytes(), []

    def __call__(self, step: str, rec: dict | None = None) -> dict:
        from shared.pod import parallel_units as PU
        u = self.ledger.usage()
        row = {"step": step, "ledger_added_bytes": u["added_bytes"],
               "relay_added_bytes": self.hub.object_bytes() - self.start,
               "try_state": (rec or {}).get("state"),
               "object_state": PU.merged_state(rec) if rec and hasattr(PU, "merged_state") else None}
        row["ledger_never_under_relay"] = row["ledger_added_bytes"] >= row["relay_added_bytes"]
        self.rows.append(row)
        return row


def _ledger(u: Unit, capacity: int):
    from shared.pod import parallel_units as PU
    led = PU.RelayLedger.create(u.out.parent / f"ledger_{u.out.name}.json", capacity_bytes=capacity, roots=[u.out],
                                register=True)
    os.environ[PU.LEDGER_ENV] = str(led.path)
    return led


def partial_then_refused(tmp: Path, arm: str, *, pattern: tuple[str, ...] = ("partial", "refused")) -> dict:
    """The review's P1-B through the real `relay.put`: a save point of 2,074 bytes planned; ``partial`` -- its 800-byte
    model file reaches the relay's LFS store, then the upload times out; ``refused`` -- the same object is sent again,
    the relay finds its model file there and asks the quota for the rest, which refuses; ``more`` -- a retry lands
    the next file and times out; ``ok`` -- a retry succeeds. Then a newer save point's upkeep settles it. Each
    step's faults are checked to have fired (``fired``)."""
    hub = Hub()
    w = Wiring(hub, tmp)
    try:
        u = Unit(tmp, arm, dur={"upload_retry_seconds": 0, "uncertain_settle_seconds": 0})
        led = _ledger(u, 10_000_000)
        meter = Meter(hub, led)
        m = u.mirror("A1")
        tag = u.save_point(1104)
        prefix = f"{u.unit_prefix}/savepoints/{tag}"
        for i, kind in enumerate(pattern):
            if kind == "partial":                   #: the model file (sent first) lands, the next one times out
                hub.faults.append({"call": "upload", "match": f"{prefix}/resume_identity.json", "nth": "all",
                                   "error": "TimeoutError"})
            elif kind == "more":                    #: one more file lands, the last one times out
                hub.faults.append({"call": "upload", "match": f"{prefix}/trainer_state.pt", "nth": "all",
                                   "error": "TimeoutError"})
            elif kind == "refused":
                hub.faults.append({"call": "quota", "match": "", "nth": "all"})
            n = len(hub.fired)
            m.mirror_once()
            fired = len(hub.fired) > n or kind == "ok"
            hub.faults.clear()
            meter(kind, u.records().get(tag))["fired"] = fired
        asks = [json.loads(x) for x in led.log_path.read_text().splitlines()] if led.log_path.is_file() else []
        u.save_point(2208)
        m.mirror_once()
        meter("a newer save point's round (the earlier object settled)", u.records().get(tag))
        rec = u.records().get(tag) or {}
        return {"arm": arm, "pattern": list(pattern), "planned_bytes": sum(SAVE_POINT.values()) + 74, "meter": meter.rows,
                "asked_bytes": [a.get("asked_bytes") for a in asks if "save point" in str(a.get("what"))],
                "settled": {"state": rec.get("state"), "removed": (rec.get("removed") or {}).get("verified_absent"),
                            "verified": rec.get("verified")},
                "object_left": left_of(hub, rec)}
    finally:
        w.restore()


def nothing_landed_then_absent(tmp: Path, arm: str) -> dict:
    """An upload that timed out before any byte moved: the relay confirms the object absent, and its count is
    released."""
    hub = Hub()
    w = Wiring(hub, tmp)
    try:
        u = Unit(tmp, arm, dur={"upload_retry_seconds": 3600, "uncertain_settle_seconds": 0})
        led = _ledger(u, 10_000_000)
        meter = Meter(hub, led)
        m = u.mirror("A1")
        tag = u.save_point(1104)
        hub.faults.append({"call": "upload", "match": "savepoints/step_001104/", "nth": [1], "error": "TimeoutError"})
        m.mirror_once()
        meter("timed out before any byte", u.records().get(tag))
        u.save_point(2208)
        m.mirror_once()
        rec = u.records().get(tag) or {}
        meter("settled by the next round", rec)
        return {"arm": arm, "meter": meter.rows, "reconciled": [x.get("state") for x in rec.get("reconciled") or []],
                "settled": {"state": rec.get("state"), "removed": (rec.get("removed") or {}).get("verified_absent"),
                            "verified": rec.get("verified")}, "object_left": left_of(hub, rec)}
    finally:
        w.restore()


def takeover_baseline_with_an_uncertain_final(tmp: Path, arm: str) -> dict:
    """A final's upload left its 3,000-byte weights on the relay and timed out; a new session on the same pod (the
    final still here) registers its ledger baseline after the takeover and sends the rest: the ledger must count at
    least what the relay gains."""
    from stages.single_operator_budget import train_driver as SD
    hub = Hub()
    w = Wiring(hub, tmp)
    try:
        u = Unit(tmp, arm, dur={"final_put_attempts": 1})
        u.save_point(8832)
        u.mirror("A1").mirror_once()
        model = u.final()
        hub.faults.append({"call": "upload", "match": "/model.safetensors", "nth": [1], "after": True,
                           "error": "TimeoutError"})
        try:
            SD.secure_final(u.name, model, u.pod, u.cfg, u.ev, u.unit_prefix, u.dur, {}, sleep=lambda s: None)
        except Exception:  # noqa: BLE001
            pass
        hub.faults.clear()
        first = u.final_json().get("state")
        led = _ledger(u, 10_000_000)                    #: the new session, its baseline after the takeover
        meter = Meter(hub, led)
        meter("session start (baseline registered)", u.final_json())
        SD.secure_final(u.name, model, u.pod, u.cfg, u.ev, u.unit_prefix, u.dur, {}, sleep=lambda s: None)
        meter("the final sent again and published", u.final_json())
        return {"arm": arm, "first_try": first, "meter": meter.rows,
                "baseline": json.loads(led.path.read_text())["baselines"]}
    finally:
        w.restore()


# ---- a new pod from evidence older than the relay -----------------------------------------------------------------------

def stale_save_point_evidence(tmp: Path, arm: str, *, path: str) -> dict:
    """Evidence pulled while step 8,832 was uploading (7,728 durable); the session then published 8,832 and removed
    7,728; the pod is lost. On the new pod: ``restore`` -- the takeover restores and the mirror's next round runs
    with one download of 8,832 timing out; ``final_room`` -- the final asks for room (`keep_for_final_room`) on the
    evidence as pulled."""
    from stages.teacher_parent_initialization import train_driver as TD
    hub = Hub()
    w = Wiring(hub, tmp)
    try:
        u = Unit(tmp, arm)
        m = u.mirror("A1")
        u.save_point(7728)
        m.mirror_once()
        u.save_point(8832)
        snap = tmp / "pulled" / u.name
        snapshot_at(w, lambda op, pl: op == "put" and "step_008832" in pl.get("prefix", "")
                    and POINTER not in (pl.get("files") or {}), u.ev, snap)
        m.mirror_once()
        w.before_op = None
        published = u.records()["step_008832"]
        shutil.rmtree(tmp / "pod")
        u2 = Unit(tmp, arm, out="out2")
        shutil.rmtree(u2.ev)
        shutil.copytree(snap, u2.ev)
        age(u2.ev, 3600)
        w.ops.clear()
        out = {"arm": arm, "path": path,
               "pulled": {t: r.get("state") for t, r in u2.records().items()}}
        if path == "restore":
            got = TD.restore_savepoint(u2.ev, u2.pod, u2.unit_prefix, u2.dur)
            out["restored"] = (got or {}).get("tag")
            r = u2.records().get("step_008832") or {}
            out["after_restore"] = {"verified": r.get("verified"), "handoff": (r.get("handoff") or {}).get("verified"),
                                    "found": r.get("found"), "probes": sum(1 for o in w.ops if o["op"] == "probe")}
            hub.faults.append({"call": "download", "match": "step_008832/model/model.safetensors", "nth": [1]})
            TD.reconcile_save_points(u2.ev, u2.name, u2.pod, u2.dur, recover=False, force=True)
        else:
            out["final_room"] = {k: v for k, v in TD.keep_for_final_room(u2.ev, u2.name, u2.dur).items()
                                 if k in ("kept", "freed", "pending")}
        out["relay_save_points"] = sorted({p.split("/savepoints/")[1].split("/")[0]
                                           for p in hub.under(f"{u.unit_prefix}/savepoints")})
        out["published_8832_kept"] = all(f"{published['prefix']}/{k}" in hub.tree for k in published["files_sha256"])
        out["removals"] = removals(w, "step_008832")
        return out
    finally:
        w.restore()


# ---- review of a77acf57: a small file's content, an incomplete final, a shared LFS object -----------------------------

def same_size_small_file_changed(tmp: Path, arm: str) -> dict:
    """Step 7,728 durable; step 8,832 uploaded and published, its predecessor's removal failed (both on the relay); the
    evidence was pulled while 8,832 was uploading. Then 8,832's ``resume_identity.json`` on the relay holds OTHER bytes
    of the SAME size. On a new pod the final asks for room (`keep_for_final_room`) on the pulled evidence: 8,832 must not
    be adopted from its pointer's claims, and the last legal checkpoint, 7,728, must stay."""
    from stages.teacher_parent_initialization import train_driver as TD
    hub = Hub()
    w = Wiring(hub, tmp)
    try:
        u = Unit(tmp, arm)
        m = u.mirror("A1")
        u.save_point(7728)
        m.mirror_once()
        u.save_point(8832)
        snap = tmp / "pulled" / u.name
        snapshot_at(w, lambda op, pl: op == "put" and "step_008832" in pl.get("prefix", "")
                    and POINTER not in (pl.get("files") or {}), u.ev, snap)
        hub.faults.append({"call": "commit", "match": "savepoints/step_007728", "nth": "all", "error": "ConnectionError"})
        m.mirror_once()                                  #: 8,832 published; 7,728's removal did not go through
        hub.faults.clear()
        w.before_op = None
        sp8 = u.records()["step_008832"]
        path = f"{sp8['prefix']}/resume_identity.json"
        old = hub.tree[path]
        hub.tree[path] = bytes(b ^ 1 for b in old)       #: same size, other content
        shutil.rmtree(tmp / "pod")
        u2 = Unit(tmp, arm, out="out2")
        shutil.rmtree(u2.ev)
        shutil.copytree(snap, u2.ev)
        age(u2.ev, 3600)
        w.ops.clear()
        room = TD.keep_for_final_room(u2.ev, u2.name, u2.dur)
        sp7 = u.records()["step_007728"]
        r8 = u2.records().get("step_008832") or {}
        return {"arm": arm, "tampered": path, "same_size": len(old) == len(hub.tree[path]),
                "final_room": {k: room.get(k) for k in ("kept", "freed", "pending")},
                "adopted_8832": bool(r8.get("verified")),
                "7728_kept": all(same_bytes(hub, sp7["prefix"], sp7["files_sha256"]).values()),
                "removals": removals(w, "savepoints/")}
    finally:
        w.restore()


def incomplete_published_final(tmp: Path, arm: str, *, lose: str, keep_save_point: bool) -> dict:
    """The final published (handoff verified); the evidence the new pod holds was pulled before the final's upload began
    (no ``final.json``). Then the relay loses ``lose`` from the final (``run_completion.json``: the completion record,
    which the evidence holds; ``model.safetensors``: the weights, which only the lost pod held). ``keep_save_point``:
    step 8,832's removal failed, so it is still on the relay."""
    from stages.single_operator_budget import train_driver as SD
    hub = Hub()
    w = Wiring(hub, tmp)
    try:
        u = Unit(tmp, arm)
        u.save_point(8832)
        u.mirror("A1").mirror_once()
        model = u.final()
        snap = tmp / "pulled" / u.name
        shutil.copytree(u.ev, snap)                      #: pulled after training, before the final's upload
        if keep_save_point:
            hub.faults.append({"call": "commit", "match": "savepoints/step_008832", "nth": "all",
                               "error": "ConnectionError"})
        SD.secure_final(u.name, model, u.pod, u.cfg, u.ev, u.unit_prefix, u.dur, {}, sleep=lambda s: None)
        hub.faults.clear()
        fin = u.final_json()
        lost = f"{fin['prefix']}/{lose}"
        data = hub.tree.pop(lost)
        if lose.endswith(LFS_SUFFIXES):
            hub.lfs.pop(hashlib.sha256(data).hexdigest(), None)
        shutil.rmtree(tmp / "pod")
        u2 = Unit(tmp, arm, out="out2")
        shutil.rmtree(u2.ev)
        shutil.copytree(snap, u2.ev)
        w.ops.clear()
        took = run_unit(u2, w)
        return {"arm": arm, "lost": lose, "save_point_on_relay": bool(hub.under(f"{u.unit_prefix}/savepoints")),
                "published_handoff": (fin.get("handoff") or {}).get("verified"), "takeover": took,
                "final_after": final_present(hub, fin), "removals": removals(w, "/final/")}
    finally:
        w.restore()


def shared_lfs_object(tmp: Path, arm: str) -> dict:
    """Two save points whose trainer states are one LFS object (and whose resume identities one blob): 1,104 and
    2,208 both on the relay when a new session registers its baseline (1,104's removal had failed). The session then
    removes 1,104 -- the hub keeps the shared objects, 2,208 still names them -- and uploads 3,312, which shares them
    too. The ledger must never count less added than the relay gained."""
    from stages.teacher_parent_initialization import train_driver as TD
    hub = Hub()
    w = Wiring(hub, tmp)
    try:
        u = Unit(tmp, arm, dur={"removal_retry_seconds": 0})
        m = u.mirror("A1")
        u.save_point(1104, shared_state=True)
        m.mirror_once()
        hub.faults.append({"call": "commit", "match": "savepoints/step_001104", "nth": "all", "error": "ConnectionError"})
        u.save_point(2208, shared_state=True)
        m.mirror_once()
        hub.faults.clear()
        led = _ledger(u, 10_000_000)                    #: the new session, its baseline with both save points
        meter = Meter(hub, led)
        meter("session start (baseline: both save points)")
        TD.retry_pending_removals(u.ev, u.name, d=u.dur, force=True)
        meter("1,104 removed (its shared objects stay)", u.records().get("step_001104"))
        u.save_point(3312, shared_state=True)
        m.mirror_once()
        meter("3,312 uploaded (sharing them)", u.records().get("step_003312"))
        return {"arm": arm, "meter": meter.rows, "lfs_objects": len(hub.lfs),
                "removed_1104": ((u.records().get("step_001104") or {}).get("removed") or {}).get("verified_absent")}
    finally:
        w.restore()


# ---- P2: the latest start ---------------------------------------------------------------------------------------------

def latest_start(tmp: Path, arm: str, *, seconds_left: float, room_wait_s: float = 3600.0) -> dict:
    """`secure_final` with ``seconds_left`` to the session's hard deadline, the relay lock free and room there."""
    from stages.single_operator_budget import train_driver as SD
    hub = Hub()
    w = Wiring(hub, tmp)
    try:
        u = Unit(tmp, arm)
        model = u.final()
        row: dict = {}
        t0 = time.time()
        try:
            SD.secure_final(u.name, model, u.pod, u.cfg, u.ev, u.unit_prefix, u.dur, row, sleep=lambda s: None,
                            deadline=t0 + seconds_left, room_wait_s=room_wait_s)
            res = "secured"
        except Exception as exc:  # noqa: BLE001
            res = f"stopped: {type(exc).__name__}: {str(exc)[:200]}"
        terms = (row.get("final_timing") or {}).get("terms") or {}
        return {"arm": arm, "seconds_left": seconds_left, "room_wait_s": room_wait_s, "result": res,
                "latest_start_in_s": None if terms.get("latest_start_epoch") is None
                else round(terms["latest_start_epoch"] - t0, 1),
                "uploads": [c["path"] for c in hub.calls if c["call"] == "upload"],
                "final_put": any(o["op"] == "put" and "/final/" in str(o.get("prefix")) for o in w.ops)}
    finally:
        w.restore()


# ---- the scenarios ----------------------------------------------------------------------------------------------------

# ---- review of 649a0034: an incomplete published checkpoint, an evidence-verified final the relay lacks ---------------

def _lose(hub: Hub, path: str) -> None:
    """The relay loses one file (and, for a weights file, its LFS object)."""
    data = hub.tree.pop(path)
    if path.endswith(LFS_SUFFIXES):
        hub.lfs.pop(hashlib.sha256(data).hexdigest(), None)


def _restore(u: Unit) -> dict:
    from stages.teacher_parent_initialization import train_driver as TD
    try:
        got = TD.restore_savepoint(u.ev, u.pod, u.unit_prefix, u.dur)
    except Exception as exc:  # noqa: BLE001 -- recorded: the restore stopped
        return {"result": f"stopped: {type(exc).__name__}: {str(exc)[:300]}"}
    if got is None:
        return {"result": "nothing to restore: training from step 0"}
    return {"result": "restored", "tag": got["tag"],
            "not_restorable": sorted(x["tag"] for x in got.get("listed_not_restorable") or [])}


def listed_incomplete_checkpoint(tmp: Path, arm: str, *, earlier: bool) -> dict:
    """The review's A: the new pod holds no evidence of the latest save point (pulled before any), and the relay
    PUBLISHES step 8,832 without one of its files (its trainer state). ``earlier``: step 7,728's removal had failed,
    so a legal earlier checkpoint is still whole on the relay."""
    hub = Hub()
    w = Wiring(hub, tmp)
    try:
        u = Unit(tmp, arm)
        m = u.mirror("A1")
        if earlier:
            u.save_point(7728)
            m.mirror_once()
            hub.faults.append({"call": "commit", "match": "savepoints/step_007728", "nth": "all",
                               "error": "ConnectionError"})
        u.save_point(8832)
        m.mirror_once()
        hub.faults.clear()
        recs = u.records()
        _lose(hub, f"{recs['step_008832']['prefix']}/trainer_state.pt")
        shutil.rmtree(tmp / "pod")
        u2 = Unit(tmp, arm, out="out2")                  #: no evidence at all
        w.ops.clear()
        out = {"arm": arm, "earlier": earlier, "restore": _restore(u2), "removals": removals(w, "savepoints/")}
        if earlier:
            sp7 = recs["step_007728"]
            out["7728_kept"] = all(same_bytes(hub, sp7["prefix"], sp7["files_sha256"]).values())
        out["8832_left"] = hub.under(recs["step_008832"]["prefix"])
        return out
    finally:
        w.restore()


def evidence_latest_checkpoint_incomplete(tmp: Path, arm: str) -> dict:
    """Steps 7,728 and 8,832 durable in the evidence the new pod holds (7,728's removal had failed: pending, still
    whole on the relay); the relay then lost 8,832's trainer state. The takeover runs (`run_unit`: its pending
    removals first), the unit restores (`restore_savepoint`, as `train_unit` calls it) and the mirror's next round
    runs: 7,728, the last legal checkpoint, must be restored and kept."""
    hub = Hub()
    w = Wiring(hub, tmp)
    try:
        u = Unit(tmp, arm)
        m = u.mirror("A1")
        u.save_point(7728)
        m.mirror_once()
        hub.faults.append({"call": "commit", "match": "savepoints/step_007728", "nth": "all", "error": "ConnectionError"})
        u.save_point(8832)
        m.mirror_once()
        hub.faults.clear()
        recs = u.records()
        _lose(hub, f"{recs['step_008832']['prefix']}/trainer_state.pt")
        shutil.rmtree(tmp / "pod")
        u2 = Unit(tmp, arm, out="out2")
        shutil.rmtree(u2.ev)
        shutil.copytree(u.ev, u2.ev)
        age(u2.ev, 3600)
        w.ops.clear()
        took = run_unit(u2, w)
        rest = _restore(u2)
        nxt = None
        if rest["result"] == "restored":
            nxt = u2.mirror("A2").mirror_once()
        sp7 = recs["step_007728"]
        r8 = u2.records().get("step_008832") or {}
        return {"arm": arm, "takeover": took, "restore": rest, "mirror_next": _brief(nxt) if nxt else None,
                "8832_marked": bool(r8.get("relay_incomplete")),
                "7728_kept": all(same_bytes(hub, sp7["prefix"], sp7["files_sha256"]).values()),
                "removals_7728": removals(w, "step_007728")}
    finally:
        w.restore()


def evidence_verified_final_incomplete(tmp: Path, arm: str, *, lose: str) -> dict:
    """The review's B: the final secured, verified and published; step 8,832's removal failed (pending, still whole on
    the relay); the evidence the new pod holds was pulled AFTER the handoff (``final.json`` verified). Then the relay
    loses ``lose`` from the final (``model.safetensors``: only the lost pod held it; ``run_completion.json``: the
    evidence holds it). A new session registers its relay ledger's baseline (as the FL driver does) and runs the
    takeover. The last legal checkpoint must not be removed on the evidence's historical handoff; the final is
    repaired from bytes held here, else recovered from 8,832; the ledger never counts less than the relay gained."""
    from stages.single_operator_budget import train_driver as SD
    hub = Hub()
    w = Wiring(hub, tmp)
    try:
        u = Unit(tmp, arm)
        u.save_point(8832)
        u.mirror("A1").mirror_once()
        model = u.final()
        hub.faults.append({"call": "commit", "match": "savepoints/step_008832", "nth": "all",
                           "error": "ConnectionError"})
        SD.secure_final(u.name, model, u.pod, u.cfg, u.ev, u.unit_prefix, u.dur, {}, sleep=lambda s: None)
        hub.faults.clear()
        fin = u.final_json()
        _lose(hub, f"{fin['prefix']}/{lose}")
        sp8 = u.records()["step_008832"]
        shutil.rmtree(tmp / "pod")
        u2 = Unit(tmp, arm, out="out2")
        shutil.rmtree(u2.ev)
        shutil.copytree(u.ev, u2.ev)                     #: pulled after the handoff: the final verified
        age(u2.ev, 3600)
        led = _ledger(u2, 10 ** 9)
        meter = Meter(hub, led)
        meter("baseline registered")
        w.ops.clear()
        took = run_unit(u2, w)
        meter("after the takeover")
        ops = [(i, o) for i, o in enumerate(w.ops)]
        repair = next((i for i, o in ops if o["op"] == "put" and "/final/" in str(o["prefix"])
                       and lose in o["files"]), None)
        rm8 = [i for i, o in ops if o["op"] == "remove" and "step_008832" in str(o["prefix"])]
        return {"arm": arm, "lost": lose, "evidence_final_verified": bool(fin.get("verified")),
                "published_handoff": (fin.get("handoff") or {}).get("verified"), "takeover": took,
                "final_after": final_present(hub, fin),
                "8832_kept": all(same_bytes(hub, sp8["prefix"], sp8["files_sha256"]).values()),
                "8832_removed_before_the_final_was_whole": any(repair is None or i < repair for i in rm8),
                "final_removals": removals(w, "/final/"), "meter": meter.rows,
                "set_aside": sorted(x.name for x in u2.ev.glob("final_incomplete_*.json"))}
    finally:
        w.restore()


def _arms(fn, **kw):
    return lambda tmp: {arm: fn(Path(tmp) / arm, arm, **kw) for arm in ARMS}


SCENARIOS = {
    "published_final_stale_evidence": ("已交接 final，开发机持有旧 uploading 证据", _arms(
        published_final_and_stale_evidence, verify_timeout=False)),
    "published_final_stale_evidence_verify_timeout": ("上述情况叠加一次验证下载超时", _arms(
        published_final_and_stale_evidence, verify_timeout=True)),
    "published_save_point_foreign_bytes": ("已交接保存点遇到同 prefix 不同权重（同一恢复身份）", _arms(
        published_save_point_and_foreign_bytes, same_identity=True)),
    "published_save_point_foreign_bytes_other_identity": ("已交接保存点遇到同 prefix 不同权重（恢复身份不同）", _arms(
        published_save_point_and_foreign_bytes, same_identity=False)),
    "published_final_identity_conflict": ("已交接 final 遇到身份冲突", _arms(published_final_identity_conflict)),
    "complete_final_verify_unavailable": ("完整上传后验证服务暂时不可用", _arms(complete_final_verify_unavailable)),
    "partial_then_quota_refused": ("部分上传后相同对象重试被配额拒绝", _arms(partial_then_refused)),
    "uncertain_refused_alternating": ("多次 uncertain 和 refused 交替", _arms(
        partial_then_refused, pattern=("partial", "refused", "more", "refused", "ok"))),
    "confirmed_absent_releases": ("远端确认对象不存在", _arms(nothing_landed_then_absent)),
    "takeover_baseline_uncertain_final": ("新会话账本 baseline 下的 uncertain final", _arms(
        takeover_baseline_with_an_uncertain_final)),
    "stale_evidence_restore_then_verify_timeout": ("新 pod 从旧证据接续（恢复保存点，验证下载超时一次）", _arms(
        stale_save_point_evidence, path="restore")),
    "stale_evidence_final_room": ("新 pod 从旧证据接续（final 申请空间）", _arms(stale_save_point_evidence,
                                                                          path="final_room")),
    "latest_start_passed_lock_free": ("最晚上传时间已过且锁空闲", _arms(latest_start, seconds_left=60.0)),
    "zero_wait_time_enough": ("等待时间为零但剩余工作时间充足", _arms(latest_start, seconds_left=36_000.0,
                                                               room_wait_s=0.0)),
    # review of a77acf57
    "same_size_small_file_changed": ("普通文件内容改变但大小相同", _arms(same_size_small_file_changed)),
    "incomplete_final_repairable_here": ("本地没有最新 evidence，远端 final 不完整（缺完成记录，evidence 持有）", _arms(
        incomplete_published_final, lose="run_completion.json", keep_save_point=False)),
    "incomplete_final_weights_lost_checkpoint": ("同上，权重丢失，合法 checkpoint 仍在", _arms(
        incomplete_published_final, lose="model.safetensors", keep_save_point=True)),
    "incomplete_final_weights_lost_nothing": ("同上，权重丢失，没有可恢复的 checkpoint", _arms(
        incomplete_published_final, lose="model.safetensors", keep_save_point=False)),
    "shared_lfs_object_ledger": ("共享 LFS 对象的 baseline、删除和后续上传", _arms(shared_lfs_object)),
    # review of 649a0034
    "listed_incomplete_checkpoint_no_evidence": ("本地没有最新 evidence，远端存在不完整 checkpoint", _arms(
        listed_incomplete_checkpoint, earlier=False)),
    "listed_incomplete_checkpoint_earlier_legal": ("最新 checkpoint 不完整，但存在较早合法 checkpoint（无本地 evidence）",
                                                   _arms(listed_incomplete_checkpoint, earlier=True)),
    "evidence_latest_checkpoint_incomplete": ("最新 checkpoint 不完整，较早合法 checkpoint 仍在（evidence 持有两者）",
                                              _arms(evidence_latest_checkpoint_incomplete)),
    "evidence_verified_final_weights_lost": ("本地 evidence 已 verified，远端 final 缺权重，合法 checkpoint 仍在", _arms(
        evidence_verified_final_incomplete, lose="model.safetensors")),
    "evidence_verified_final_repairable": ("本地 evidence 已 verified，远端 final 缺完成记录（本地持有）", _arms(
        evidence_verified_final_incomplete, lose="run_completion.json")),
}
#: each review's scenarios: the before / after record of one review base (its ``--review-base`` run)
ROUNDS = {"08e8f625": ["published_final_stale_evidence", "published_final_stale_evidence_verify_timeout",
                       "published_save_point_foreign_bytes", "published_save_point_foreign_bytes_other_identity",
                       "published_final_identity_conflict", "complete_final_verify_unavailable",
                       "partial_then_quota_refused", "uncertain_refused_alternating", "confirmed_absent_releases",
                       "takeover_baseline_uncertain_final", "stale_evidence_restore_then_verify_timeout",
                       "stale_evidence_final_room", "latest_start_passed_lock_free", "zero_wait_time_enough"],
          "a77acf57": ["same_size_small_file_changed", "incomplete_final_repairable_here",
                       "incomplete_final_weights_lost_checkpoint", "incomplete_final_weights_lost_nothing",
                       "shared_lfs_object_ledger"],
          "649a0034": ["listed_incomplete_checkpoint_no_evidence", "listed_incomplete_checkpoint_earlier_legal",
                       "evidence_latest_checkpoint_incomplete", "evidence_verified_final_weights_lost",
                       "evidence_verified_final_repairable"]}
#: the counterexamples of a deletion or a lost count, compared on the review base
COUNTEREXAMPLES = ["listed_incomplete_checkpoint_no_evidence", "listed_incomplete_checkpoint_earlier_legal",
                   "evidence_latest_checkpoint_incomplete", "evidence_verified_final_weights_lost",
                   "evidence_verified_final_repairable",
                   "same_size_small_file_changed", "incomplete_final_repairable_here",
                   "incomplete_final_weights_lost_checkpoint", "incomplete_final_weights_lost_nothing",
                   "shared_lfs_object_ledger",
                   "published_final_stale_evidence_verify_timeout", "published_save_point_foreign_bytes",
                   "published_save_point_foreign_bytes_other_identity", "published_final_identity_conflict",
                   "complete_final_verify_unavailable", "partial_then_quota_refused", "uncertain_refused_alternating",
                   "takeover_baseline_uncertain_final", "stale_evidence_restore_then_verify_timeout",
                   "stale_evidence_final_room", "latest_start_passed_lock_free"]


def verdict(name: str, r: dict) -> list[str]:
    """Why one arm's result is NOT what the review requires (empty: accepted)."""
    bad = []
    if name.startswith("published_final_stale_evidence"):
        if r["first_session"]["final_problems"]:
            bad.append(f"the first session's final is not durable: {r['first_session']['final_problems']}")
        if not all((r["final_after"]["files"] or {}).values()) or not r["final_after"]["pointer_names_it"]:
            bad.append("the published final is gone from the relay")
        if r["removed_final"]:
            bad.append("a removal of the final was sent")
        if "training" in r["takeover"]["branch"] or not any(b.startswith("evaluation") for b in r["takeover"]["branch"]):
            bad.append(f"the takeover took {r['takeover']['branch']}, not the evaluation of the published final")
    elif name.startswith("published_save_point_foreign_bytes"):
        if not r["a1_files_kept"]:
            bad.append(f"A1's published files were deleted: {sorted(set(r['a1_published_files']) - set(r['after']))}")
        if r["removals"]:
            bad.append("a removal at the published prefix was sent")
    elif name == "published_final_identity_conflict":
        if not all((r["a1_final_kept"]["files"] or {}).values()) or not r["a1_final_kept"]["pointer_names_it"]:
            bad.append("the published final was deleted or its record replaced")
        if r["removals"]:
            bad.append("a removal at the published final's prefix was sent")
        if r["result"] == "secured":
            bad.append("another final was secured over the published one")
    elif name == "complete_final_verify_unavailable":
        if not all((r["final_after"]["files"] or {}).values()) or r["removed_final"]:
            bad.append("the complete final was deleted on a download error")
        if "training" in r["takeover"]["branch"]:
            bad.append("the unit went to training over a final it could not verify")
        if not r["ledger_counts_final"]:
            bad.append("the final's bytes are no longer counted")
    elif name in ("partial_then_quota_refused", "uncertain_refused_alternating", "confirmed_absent_releases",
                  "takeover_baseline_uncertain_final"):
        for row in r["meter"]:
            if row.get("fired") is False:
                bad.append(f"the fault of step {row['step']!r} never fired: the step did not happen")
            if not row["ledger_never_under_relay"]:
                bad.append(f"after {row['step']!r}: the ledger counts {row['ledger_added_bytes']} B added, the relay "
                           f"gained {row['relay_added_bytes']} B")
        planned = r.get("planned_bytes")
        if planned and any(row["ledger_added_bytes"] > 2 * planned for row in r["meter"]):
            bad.append("one object counted twice")
        st, left = r.get("settled") or {}, r.get("object_left") or {}
        if name != "takeover_baseline_uncertain_final" and not st.get("verified") and \
                (left.get("paths") or left.get("lfs_bytes")):
            bad.append(f"the earlier object is neither verified nor gone: {left}")
    elif name.startswith("stale_evidence"):
        if not r["published_8832_kept"]:
            bad.append("the published step 8,832 (the last durable save point) was deleted")
        if "step_008832" not in r["relay_save_points"]:
            bad.append(f"no recoverable save point on the relay: {r['relay_save_points']}")
    elif name == "same_size_small_file_changed":
        if not r["same_size"]:
            bad.append("the tampered file changed size: not this scenario")
        if r["adopted_8832"]:
            bad.append("step 8,832 was adopted though a small file of it is not the record's bytes")
        if not r["7728_kept"]:
            bad.append("the last legal checkpoint, step 7,728, was deleted")
    elif name.startswith("incomplete_final"):
        t = r["takeover"]
        if r["removals"]:
            bad.append("a removal at a final's prefix was sent")
        if not t["marks"] or not any(x.startswith("RELAY_FINAL_INCOMPLETE") for x in t["marks"]):
            bad.append("the incomplete final was not reported (RELAY_FINAL_INCOMPLETE)")
        if name == "incomplete_final_repairable_here":
            if not all((r["final_after"]["files"] or {}).values()) or "training" in t["branch"] or \
                    not any(b.startswith("evaluation") for b in t["branch"]):
                bad.append(f"the final was not repaired and evaluated: {t['branch']}, {r['final_after']['files']}")
        elif name == "incomplete_final_weights_lost_checkpoint":
            if t["branch"] != ["training"] or t["restored_step"] != 8832:
                bad.append(f"not recovered from the legal checkpoint 8,832: {t['branch']}, {t['restored_step']}")
        elif name == "incomplete_final_weights_lost_nothing":
            if "training" in t["branch"] or not t["result"].startswith("stopped"):
                bad.append(f"trained with nothing to recover from: {t['result'][:120]}")
    elif name == "shared_lfs_object_ledger":
        for row in r["meter"]:
            if not row["ledger_never_under_relay"]:
                bad.append(f"after {row['step']!r}: the ledger counts {row['ledger_added_bytes']} B added, the relay "
                           f"gained {row['relay_added_bytes']} B")
        if not r["removed_1104"]:
            bad.append("1,104 was not removed: the scenario did not run")
    elif name.startswith("listed_incomplete_checkpoint"):
        res = r["restore"]
        if r["removals"]:
            bad.append("a removal of a save point was sent")
        if not r["8832_left"]:
            bad.append("the incomplete published checkpoint 8,832 was deleted")
        if r["earlier"]:
            if res.get("tag") != "step_007728":
                bad.append(f"the earlier legal checkpoint 7,728 was not restored: {res}")
            if "step_008832" not in (res.get("not_restorable") or []):
                bad.append("the incomplete checkpoint 8,832 was passed over without a record")
            if not r["7728_kept"]:
                bad.append("the earlier legal checkpoint 7,728 was deleted")
        elif not res["result"].startswith("stopped"):
            bad.append(f"the restore did not stop on an incomplete published checkpoint: {res['result']}")
    elif name == "evidence_latest_checkpoint_incomplete":
        if not r["7728_kept"] or r["removals_7728"]:
            bad.append("the last legal checkpoint 7,728 was removed")
        if r["restore"].get("tag") != "step_007728":
            bad.append(f"7,728 was not restored: {r['restore']}")
        if not r["8832_marked"]:
            bad.append("8,832 still counts as the latest durable save point in the evidence")
    elif name.startswith("evidence_verified_final"):
        t = r["takeover"]
        for row in r["meter"]:
            if not row["ledger_never_under_relay"]:
                bad.append(f"after {row['step']!r}: the ledger counts {row['ledger_added_bytes']} B added, the relay "
                           f"gained {row['relay_added_bytes']} B")
        if r["final_removals"]:
            bad.append("a removal at a final's prefix was sent")
        if r["8832_removed_before_the_final_was_whole"]:
            bad.append("step 8,832 was removed under a final the relay did not hold whole")
        if not any(x.startswith("RELAY_FINAL_INCOMPLETE") for x in t["marks"]):
            bad.append("the incomplete final was not reported (RELAY_FINAL_INCOMPLETE)")
        if name == "evidence_verified_final_weights_lost":
            if not r["8832_kept"]:
                bad.append("the last legal checkpoint 8,832 was deleted")
            if t["branch"] != ["training"] or t["restored_step"] != 8832:
                bad.append(f"not recovered from the legal checkpoint 8,832: {t['branch']}, {t['restored_step']}")
        else:
            if not all((r["final_after"]["files"] or {}).values()) or "training" in t["branch"] or \
                    not any(b.startswith("evaluation") for b in t["branch"]):
                bad.append(f"the final was not repaired and evaluated: {t['branch']}, {r['final_after']['files']}")
    elif name == "latest_start_passed_lock_free":
        if r["final_put"] or r["uploads"]:
            bad.append("an upload started after the latest start")
    elif name == "zero_wait_time_enough":
        if r["result"] != "secured":
            bad.append(f"the final was not sent at once: {r['result']}")
    return bad


def run(names: list[str]) -> dict:
    out = []
    for name in names:
        desc, fn = SCENARIOS[name]
        with tempfile.TemporaryDirectory() as tmp:
            t0 = time.time()
            try:
                res = fn(tmp)
                err = None
            except Exception as exc:  # noqa: BLE001 -- a scenario that crashes is recorded as such
                import traceback
                res, err = {}, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}"
            bad = {arm: verdict(name, r) for arm, r in res.items()} if err is None else {"error": [err]}
            out.append({"scenario": name, "review_case": desc, "seconds": round(time.time() - t0, 2),
                        "accepted": err is None and not any(bad.values()), "problems": bad, "arms": res})
    return {"scenarios": out, "summary": {"scenarios": len(out), "accepted": sum(r["accepted"] for r in out)}}


def tree_state(code: Path) -> dict:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=code, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=code, capture_output=True,
                           text=True).stdout.strip()
    return {"code_root": str(code), "code_head": head, "clean": not dirty, "dirty": dirty.splitlines()[:20]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--code-root", default=str(HERE.parents[4]))
    ap.add_argument("--scenario", action="append")
    ap.add_argument("--review-base", default=None, help="a worktree of the review base: run both trees, write --out")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.review_base:
        doc = {"schema": "aadistill.stage1.depth_recurrence.fl_model_safety/v1", "utc": utc(),
               "rule": "every scenario on the same inputs through each tree's code, each tree in its own process; "
                       "relay.py real over a stand-in of the hub's API", "plans": {}}
        for arm in ARMS:
            p = HERE.parents[4] / PLANS.format(arm=arm)
            doc["plans"][arm] = {"path": PLANS.format(arm=arm), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for key, code, names in (("fixed", HERE.parents[4], list(SCENARIOS)),
                                 ("review_base", Path(a.review_base), list(SCENARIOS))):
            cmd = [sys.executable, str(HERE), "--code-root", str(code)] + sum((["--scenario", n] for n in names), [])
            env = {**os.environ, "AADISTILL_FL_SAFETY_REPO": str(HERE.parents[4]),
                   "PYTHONPATH": f"{code}/src:{code}/scripts:{code}/scripts/stages/stage-1"}
            res = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(code), timeout=3600)
            got = json.loads(res.stdout[res.stdout.index("{"):]) if "{" in res.stdout else {"error": res.stderr[-3000:]}
            doc[key] = {**tree_state(code), **got}
        doc["comparison"] = [{"scenario": n, "review_case": SCENARIOS[n][0],
                              "review_base_accepted": next((r["accepted"] for r in doc["review_base"].get("scenarios", [])
                                                            if r["scenario"] == n), None),
                              "fixed_accepted": next((r["accepted"] for r in doc["fixed"].get("scenarios", [])
                                                      if r["scenario"] == n), None),
                              "counterexample": n in COUNTEREXAMPLES} for n in SCENARIOS]
        text = json.dumps(doc, indent=1, default=str) + "\n"
        if a.out:
            Path(a.out).write_text(text)
        print(json.dumps(doc["comparison"], indent=1))
        return 0 if all(r["fixed_accepted"] for r in doc["comparison"]) else 1
    setup(Path(a.code_root))
    doc = run(a.scenario or list(SCENARIOS))
    print(json.dumps(doc, indent=1, default=str))
    return 0 if doc["summary"]["accepted"] == doc["summary"]["scenarios"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
