#!/usr/bin/env python3
"""A $0 rehearsal of the pair session's real execution chain on the dev box (maintainer review 2026-12-15, section 6.2):
every piece real except the trainer, the GPU and the relay, which are stand-ins.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_merge/pair_rehearsal.py [--write]

Real: `pair_driver.run` (two child processes, ``CUDA_VISIBLE_DEVICES``, the relay lock and ledger variables, the
coordinator, the marker relay, the terminal); `parallel_units` (`Barrier`, `StartBarrier`, `relay_lock`,
`RelayLedger`); the training driver's `start_barrier` facts; `single_operator_budget.train_driver.ready_and_wait`
(READY checks with the training window and the attempt budget AFTER the barrier's allowance), `secure_final`
(ledger admission, intent, put, handoff, retirement); `teacher_parent_initialization.train_driver.SavepointMirror`
(rotation, deferral, intent records), `take_over`, `restore_savepoint`, `retire_save_points`; the session's
`stage_resume` (one archive per arm with its manifest), `write_resume_record`, `single_arm_problems`,
`pair_release_of`, `attempt_budget.resume_state`; the closeout's `single_operator_budget.launch.retain` on each arm's
own evidence root; `attempt_budget.available_cap`.

Stand-ins: the trainer (writes a save point of ``SP`` bytes every ``save_every`` steps and a final of ``FIN`` bytes,
with its completion record), the GPU (``CUDA_VISIBLE_DEVICES`` is checked, no device), and the relay (`DirRelay`: a
directory, every object its real bytes; its total is logged right after every put -- the only operation that adds
bytes -- so the byte peak is MEASURED exactly; a 5 ms sampler runs beside it).

Scenarios: both arms released and finished; one fails before READY; one READY late beyond the barrier's bound; one
fails after the release (the other finishes), its evidence pulled, staged as its own archive and resumed ALONE on a
"new pod" from its last durable save point to its final; a failed handoff in one arm while the other rotates (the
ledger defers, the byte peak stays inside the allowance); one finishes early. Writes
``logs/stages/stage-1/depth_recurrence/results/pair_rehearsal.json`` with ``--write``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

OUT = REPO / "logs/stages/stage-1/depth_recurrence/results/pair_rehearsal.json"
KIND = "v3_mse_fl_train"
ARMS = ("depth_loop_rfl_mse", "depth_loop_ufl_mse")
SEED = 20260726
SP, FIN = 200_000, 80_000                    #: a save point's and a final's bytes (the relay double's real bytes)
STEPS, EVERY = 40, 10
SCENARIOS = {
    "both_released_both_finish": {ARMS[0]: "ok", ARMS[1]: "ok"},
    "one_fails_before_ready": {ARMS[0]: "ok", ARMS[1]: "fail_before_ready"},
    "one_ready_late": {ARMS[0]: "ok", ARMS[1]: "late"},
    "one_fails_after_release_then_resumes_alone": {ARMS[0]: "ok", ARMS[1]: "fail_after_release"},
    "handoff_fails_while_the_other_rotates": {ARMS[0]: "handoff_fails", ARMS[1]: "ok"},
    "one_finishes_early": {ARMS[0]: "ok", ARMS[1]: "early"},
    "both_fail_then_resume_as_a_pair": {ARMS[0]: "fail_after_1", ARMS[1]: "fail_after_release"},
}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class DirRelay:
    """The relay double: objects are files under ``root/<prefix>/<name>`` (their real bytes); ``control.json`` scripts
    failures (``handoff_fail``: units whose handoffs fail). Usable from any process."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def control(self) -> dict:
        p = self.root.parent / "relay_control.json"
        return json.loads(p.read_text()) if p.is_file() else {}

    def total(self) -> int:
        return sum(f.stat().st_size for f in self.root.rglob("*") if f.is_file())

    def run_online(self, op, payload, timeout_s=0):
        if op == "put":
            prefix, files = payload["prefix"], payload["files"]
            dest = self.root / prefix
            dest.mkdir(parents=True, exist_ok=True)
            got, sizes = {}, {}
            for k, v in files.items():
                (dest / k).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(v, dest / k)
                got[k], sizes[k] = sha(dest / k), (dest / k).stat().st_size
            #: the total right after every put: puts are the only operation that adds bytes (serialized by the relay
            #: lock), so the largest of these is the EXACT peak, which a sampler can miss
            with (self.root.parent / "relay_usage.log").open("a") as fh:
                fh.write(f"{self.total()}\n")
            return {"relay": "rehearsal", "prefix": prefix, "files_sha256": got, "bytes": sizes, "uploaded": sorted(got),
                    "verified": True}
        if op == "get":
            rec, dest = payload["record"], Path(payload["dest"])
            files = {}
            for k, want in rec["files_sha256"].items():
                src = self.root / rec["prefix"] / k
                if not src.is_file():
                    continue
                (dest / k).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest / k)
                if sha(dest / k) != want:
                    return {"verified": False, "error": f"{k} differs"}
                files[k] = "downloaded"
            return {"verified": True, "from": rec["prefix"], "files": files}
        if op == "remove":
            shutil.rmtree(self.root / payload["record"]["prefix"], ignore_errors=True)
            return {"verified_absent": True, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if op == "probe":
            d = self.root / payload["prefix"]
            exp = payload.get("expected") or {}
            there = {k: sha(d / k) for k in exp if (d / k).is_file()}
            state = ("absent" if not d.exists() or not any(d.rglob("*")) else
                     "complete" if exp and there == exp else
                     "foreign" if any(there[k] != exp[k] for k in there) else "partial")
            return {"prefix": payload["prefix"], "state": state, "readable": True, "verified": True}
        if op == "verify":
            rec = payload["record"]
            got = {k: sha(self.root / rec["prefix"] / k) if (self.root / rec["prefix"] / k).is_file() else None
                   for k in rec["files_sha256"]}
            return {"downloaded_sha256": got, "verified": got == rec["files_sha256"]}
        raise ValueError(op)

    def lfs_sha(self, paths):
        return {q: sha(self.root / q) for q in paths if (self.root / q).is_file()}

    def settle(self, *args):
        """`train_driver.settle_unit` in the pair driver's own process (the coordinator settles an ended arm) with this
        process's relay calls going to the double for the call only: the rehearsal's parent is the test process, whose
        modules other tests share."""
        from stages.teacher_parent_initialization import relay as R
        from stages.teacher_parent_initialization import train_driver as TD
        saved = (R.run_online, TD.handoff, TD._sleep)
        try:
            self.install()
            return TD.settle_unit(*args)
        finally:
            R.run_online, TD.handoff, TD._sleep = saved

    def install(self) -> None:
        """This process's relay calls go to the double (the trainer's handoff: findable unless scripted to fail)."""
        from stages.teacher_parent_initialization import relay as R
        from stages.teacher_parent_initialization import train_driver as TD
        R.run_online = self.run_online
        TD._sleep = lambda s: None

        def handoff(rec, scratch, listing, message, *, newest, d=None):
            fail = listing.endswith("/savepoints") and any(u in listing for u in self.control().get("handoff_fail", []))
            return {"verified": not fail, "why": "scripted handoff failure" if fail else None}
        TD.handoff = handoff


def plan_doc(arm: str, init: Path, steps: int = STEPS) -> dict:
    u = f"{arm}-s{SEED}"
    return {"arm": arm, "unit_order": [u], "durability": {"handoff_attempts": 1, "handoff_wait_seconds": 0},
            "units": [{"unit": u, "arm": arm, "seed": SEED, "bytes": {"save_point": SP, "final": FIN},
                       "evaluations": [{"mode": "thinking", "dir": "evaluation_thinking"},
                                       {"mode": "non_thinking", "dir": "evaluation_non_thinking"}],
                       "config": {"schedule": {"total_steps": steps}, "checkpoint": {"save_every": EVERY},
                                  "student_path": str(init)}}]}


# ---- the child: the training driver's real pieces around a stand-in trainer ------------------------------------------

def child(argv) -> int:
    from shared.pod import parallel_units as PU
    from stages.depth_merge import attempt_budget as AB
    from stages.depth_merge import train_driver as TDR
    from stages.single_operator_budget import train_driver as SD
    from stages.teacher_modes import a1_units as AU
    from stages.teacher_parent_initialization import train_driver as TD
    ap = argparse.ArgumentParser()
    for k in ("--authorization", "--out", "--status", "--plan", "--vllm-python", "--attempt", "--barrier-dir",
              "--barrier-parties", "--barrier-gpu", "--session-deadline-utc", "--prefix-root", "--resume", "--units"):
        ap.add_argument(k, default=None)
    for k in ("--barrier-timeout-s", "--unit-deadline-hours"):
        ap.add_argument(k, type=float, default=None)
    ap.add_argument("--relay-capacity-bytes", type=int, default=None)
    a = ap.parse_args(argv)
    relay = DirRelay(Path(os.environ["REHEARSAL_RELAY"]))
    relay.install()
    plan_path = Path(a.plan)
    plan = json.loads(plan_path.read_text())
    arm, u = plan["arm"], plan["units"][0]
    name, cfg = u["unit"], u["config"]
    mode = json.loads(os.environ["REHEARSAL_MODES"]).get(arm, "ok")
    status, out = Path(a.status), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pod = Path(os.environ["REHEARSAL_POD"]) / arm
    record = {"attempt": a.attempt, "units": {}, "authorization": "rehearsal-artifact",
              "authorized_plan": {"problems": []}, "plan_sha256": sha(plan_path),
              "plan_engine_validation": {"required": True}}
    row = record["units"].setdefault(name, {})

    def mark(m):
        with status.open("a") as fh:
            fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} MARKER:{m}\n")

    def save():
        (out / "units.json").write_text(json.dumps(record, indent=1, default=str))

    def done(ok: bool) -> int:
        record["terminal"] = "ALL_DONE" if ok else "RUN_FAILED"
        save()
        mark(record["terminal"])
        return 0 if ok else 3
    try:
        if a.resume:
            record["resumed_from"] = TD.take_over(Path(a.resume), out)
            bad = TDR.resume_manifest_problems(out, arm, plan_path)
            if bad:
                raise TDR.DriverError(f"not this arm's evidence: {bad}")
        mark("CONTRACT_OK")
        mark("ENGINE_CHECK_START")
        if mode == "fail_before_ready":
            mark("ENGINE_CHECK_FAILED")
            return done(False)
        if mode == "late":
            time.sleep(float(os.environ["REHEARSAL_LATE_S"]))
        record["engine_validation"] = {"status": "PASS"}
        mark("ENGINE_CHECK_PASSED")
        if a.relay_capacity_bytes is not None and not os.environ.get(PU.LEDGER_ENV):
            led = pod.parent / f"relay_ledger_{a.attempt}_{arm}.json"
            PU.RelayLedger.create(led, capacity_bytes=a.relay_capacity_bytes, roots=[out], register=True)
            os.environ[PU.LEDGER_ENV] = str(led)
        elif os.environ.get(PU.LEDGER_ENV):
            with PU.relay_lock():
                record["relay_baseline"] = PU.ledger_from_env().register(out)
        if not a.barrier_dir:
            from stages.depth_merge import session as SS
            record["pair_release"] = SS.pair_release_of(out)
            if not (record["pair_release"] or {}).get("released"):
                raise TDR.DriverError("alone without an earlier release by the pair")

        def gpu(expected):                                           #: the GPU stand-in: the binding variable only
            vis = os.environ.get("CUDA_VISIBLE_DEVICES")
            return {"ok": vis == str(expected), "expected": expected, "cuda_visible_devices": vis, "stand_in": True}
        barrier = TDR.start_barrier(a, arm, record, [u], gpu_check=gpu)
        ev_unit, out_dir = out / name, pod / "train"
        ev_unit.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        dur = TD.durability(plan)
        if (ev_unit / "final.json").is_file() and json.loads((ev_unit / "final.json").read_text()).get("verified"):
            if barrier is not None:
                row["start_barrier"] = barrier.skip(name, "its final is durable")
            row["state_at_start"] = "final_durable"
            mark(f"UNIT_DONE:{name}")
            return done(True)
        got = TD.restore_savepoint(ev_unit, out_dir, None, dur)
        if got:
            row["restored_savepoint"] = got
        latest = out_dir / "checkpoints" / "latest.txt"
        from_step = int(latest.read_text().strip().removeprefix("step_")) if latest.is_file() else 0
        Path(cfg["student_path"]).mkdir(parents=True, exist_ok=True)
        (Path(cfg["student_path"]) / "model.safetensors").write_bytes(b"init")
        row["admitted_utc"] = TD.utc()
        rule = {"total_steps": STEPS, "step_seconds_expected": 0.01, "monitor_steps": [0], "monitor_node_seconds": 0.0}

        def gate(f, t, dl):
            return AB.start_check(rule, from_step=f, total_steps=t, deadline_seconds=dl)
        if barrier is not None:                                      #: as `train_unit` does
            row["release"] = SD.ready_and_wait(barrier, u, row, a, dur, u["bytes"], from_step, STEPS, gate, mark, save)
        row["start_timing"] = {**(row.get("start_timing") or {}), "trainer_start_utc": TD.utc()}
        mark(f"TRAIN_START:{name}")
        mirror = TD.SavepointMirror(name, out_dir, ev_unit, STEPS, f"rehearsal/{arm}/{name}", d=dur, attempt=a.attempt)
        last = EVERY if mode == "early" else STEPS
        saves = 0
        for step in range(from_step + EVERY, last + 1, EVERY):
            time.sleep(0.05)
            if step < STEPS:
                ck = out_dir / "checkpoints" / f"step_{step:06d}" / "model"
                ck.mkdir(parents=True, exist_ok=True)
                (ck / "w.bin").write_bytes(os.urandom(SP))
                latest.write_text(f"step_{step:06d}")
                row.setdefault("rotations", []).append(mirror.mirror_once())
                saves += 1
                if (mode == "fail_after_release" and saves == 2) or (mode == "fail_after_1" and saves == 1):
                    mark("TRAINING_FAILED")
                    save()
                    return done(False)
        if mode == "early":
            row["note"] = "ended early by design (one save point, then the stand-in's final)"
        model = out_dir / "final"
        model.mkdir(parents=True, exist_ok=True)
        (model / "model.safetensors").write_bytes(os.urandom(FIN))
        (model / "config.json").write_text("{}")
        done_rec = out_dir / "run_completion.json"
        done_rec.write_text(json.dumps({"steps": STEPS}))
        AU.completion = lambda o, config=None, steps=None: (done_rec, None)  #: the stand-in trainer's completion
        mark(f"TRAINED:{name}")
        SD.secure_final(name, model, out_dir, cfg, ev_unit, f"rehearsal/{arm}/{name}", dur, row, room_wait_s=5,
                        sleep=lambda s: time.sleep(0.05))
        mark(f"FINAL_DURABLE:{name}")
        return done(True)
    except Exception as exc:  # noqa: BLE001
        record["error"] = f"{type(exc).__name__}: {exc}"
        return done(False)


# ---- the parent ----------------------------------------------------------------------------------------------------

class Sampler(threading.Thread):
    """The relay double's total bytes, sampled every 5 ms: the MEASURED peak."""

    def __init__(self, relay: DirRelay):
        super().__init__(daemon=True)
        self.relay, self.peak, self.stop = relay, 0, threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                self.peak = max(self.peak, self.relay.total())
            except OSError:
                pass
            time.sleep(0.005)


def popen_for(modes: dict, relay: Path, pod: Path, late_s: float):
    me = str(Path(__file__).resolve())

    def popen(cmd, **kw):
        kw["env"] = {**kw["env"], "REHEARSAL_MODES": json.dumps(modes), "REHEARSAL_RELAY": str(relay),
                     "REHEARSAL_POD": str(pod), "REHEARSAL_LATE_S": str(late_s),
                     "PYTHONPATH": os.pathsep.join(str(REPO / p) for p in ("src", "scripts", "scripts/stages/stage-1"))}
        return subprocess.Popen([sys.executable, me, "child", *cmd[2:]], **kw)
    return popen


def relay_need(plans: dict) -> dict:
    """The pair's allowance by the session's own arithmetic (`single_operator_budget.launch.rotation_need` per arm,
    `session.pair_relay_need`): what the launch verifies the relay accepts, less its margin, is the ledger's capacity."""
    from stages.depth_merge import session as S
    from stages.single_operator_budget import launch as SL
    needs = {}
    for arm, p in plans.items():
        rot = SL.rotation_need(p, {}, {"save_point": SP, "final_fp32": FIN})
        peak = max(int(rot["peak_bytes"]), int(rot["end_bytes"]))
        needs[arm] = {"trace": rot["trace"], "end_bytes": int(rot["end_bytes"]), "archive_bytes": 0, "peak_bytes": peak,
                      "margin_bytes": 0, "need_bytes": peak}
    return S.pair_relay_need(needs, 0)


def run_pair(name: str, modes: dict, work: Path, *, barrier_s: float | None = None, resume: dict | None = None,
             out: str = "out", pod: str = "pod", attempt: str | None = None) -> dict:
    from stages.depth_merge import pair_driver as PD
    #: the bound matters only where it is the scenario (a late arm: 3 s against a 15 s delay); elsewhere it is wide,
    #: so two children importing at once under a loaded dev box never trip it
    late = "late" in modes.values()
    barrier_s = barrier_s if barrier_s is not None else (3.0 if late else 120.0)
    relay = DirRelay(work / "relay")
    if modes.get(ARMS[0]) == "handoff_fails":
        (work / "relay_control.json").write_text(json.dumps({"handoff_fail": [f"{ARMS[0]}-s{SEED}"]}))
    plans = {arm: plan_doc(arm, work / pod / arm / "init") for arm in ARMS}
    paths = []
    for arm, p in plans.items():
        f = work / f"plan_{arm}.json"
        if not f.is_file():                                          #: a resume runs the same plans
            f.write_text(json.dumps(p))
        paths.append(str(f))
    attempt = attempt or name
    need = relay_need(plans)
    a = argparse.Namespace(authorization="a.json", out=str(work / out), status=str(work / f"{out}.status"),
                           plans=",".join(paths), unit_deadline_hours="1,1", gpus="0,1", attempt=attempt,
                           session_deadline_utc=None, prefix_root=None, vllm_python="v", python=sys.executable,
                           work=str(work / f"parallel_{out}"), barrier_timeout_minutes=barrier_s / 60.0,
                           first_ready_timeout_minutes=3.0, poll_seconds=0.05, resume=resume or {},
                           relay_capacity_bytes=int(need["peak_bytes"]),
                           relay_object_allowance_bytes=int(need.get("object_allowance_bytes") or 0))
    #: what the relay already holds (a resume: the earlier run's save points and the archives) is outside the
    #: allowance, as the launch's headroom reading excludes it; the ledger bounds what is ADDED after the start
    start_bytes = relay.total()
    usage = work / "relay_usage.log"
    usage.write_text("")
    sampler = Sampler(relay)
    sampler.start()
    doc = PD.run(a, popen=popen_for(modes, work / "relay", work / pod, late_s=15.0), settle=relay.settle)
    sampler.stop.set()
    sampler.join(2)
    peak = max([sampler.peak, start_bytes] + [int(x) for x in usage.read_text().split()])
    led = json.loads((work / f"parallel_{out}" / f"relay_ledger_{attempt}.json").read_text())
    log = work / f"parallel_{out}" / f"relay_ledger_{attempt}.log.jsonl"
    adm = [json.loads(x) for x in log.read_text().splitlines()] if log.is_file() else []
    arms = {}
    for arm in ARMS:
        units = json.loads((work / out / arm / "units.json").read_text())
        r = units["units"].get(f"{arm}-s{SEED}", {})
        arms[arm] = {"terminal": doc["arms"][arm]["terminal"], "gpu": doc["arms"][arm]["gpu"],
                     "released": (r.get("release") or {}).get("released"),
                     "ready_checks": sorted(k for k, v in (r.get("ready_checks") or {}).items() if v.get("ok")),
                     "trained": "rotations" in r, "error": units.get("error"),
                     "start_timing": r.get("start_timing"), "deferred_uploads": sum(
                         1 for x in r.get("rotations") or [] if x and x.get("deferred")),
                     "restored_savepoint": (r.get("restored_savepoint") or {}).get("tag"),
                     "ledger_baseline_bytes": (units.get("relay_baseline") or {}).get("bytes")}
    return {"terminal": doc["terminal"], "barrier": {k: doc["barrier"]["result"].get(k) for k in (
                "released", "why", "spread_seconds", "trainers")},
            "arms": arms, "relay": {"capacity_bytes": led["capacity_bytes"], "held_at_start_bytes": start_bytes,
                                    "measured_peak_bytes": peak, "sampled_peak_bytes": sampler.peak,
                                    "measured_added_peak_bytes": peak - start_bytes,
                                    "save_point_bytes": SP, "final_bytes": FIN,
                                    "admissions": len(adm), "refused": sum(1 for x in adm if not x["fits"]),
                                    "never_above_capacity": peak - start_bytes <= led["capacity_bytes"]},
            "need": {k: need[k] for k in ("peak_bytes", "unlocked_need_bytes", "settled_bytes", "largest_step_bytes")},
            "_paths": {"work": str(work), "plans": dict(zip(ARMS, paths))}}


def closeout(work: Path, run_id: str, arm: str, record: Path, relay: DirRelay, *, out: Path | None) -> dict:
    """The closeout's placement check of one arm's final, on the pulled evidence (`SL.retain`)."""
    from stages.depth_merge import common as DC
    from stages.depth_recurrence import launch as L
    from stages.single_operator_budget import launch as SL
    before = DC.bind_for(arm, L.VARIANT.kind_designs.get(KIND))
    try:
        return SL.retain(KIND, run_id, work / "scr", arm=arm, out=out, record=record, lfs_sha=relay.lfs_sha)
    finally:
        from stages.single_operator_budget import common as SC
        SC.restore(before)


def resume_alone(res: dict, work: Path, arm: str) -> dict:
    """Arm ``arm`` failed after the release: its evidence pulled, staged as its own archive (`session.stage_resume`)
    with its resume record, admitted alone (`single_arm_problems`), resumed on a NEW pod from its last durable save
    point to its final; then both arms closed out on their own roots."""
    from stages.depth_merge import attempt_budget as AB
    from stages.depth_merge import session as S
    from stages.depth_recurrence import launch as L
    from stages.teacher_parent_initialization import relay as R
    relay = DirRelay(work / "relay")
    scr = work / "scr"
    shutil.copytree(work / "out", scr / "store" / "out")                 #: the runner's pull of the evidence
    plans = res["_paths"]["plans"]
    saved, R.run_online = R.run_online, relay.run_online
    try:
        spec = S.stage_resume(L.VARIANT, "pair1", scr, kind=KIND, arm=arm, plan_files={arm: Path(plans[arm])})
    finally:
        R.run_online = saved
    logs = work / "logs"
    rec = S.write_resume_record(L.VARIANT, KIND, arm, spec, "pair1", scr, logs=logs,
                                plan=json.loads(Path(plans[arm]).read_text()), root=scr / "store/out" / arm)
    state = json.loads(rec.read_text())["state"]
    gate = {"alone_after_release": S.single_arm_problems(L.VARIANT, KIND, arm, spec, logs=logs),
            "alone_first_attempt": S.single_arm_problems(L.VARIANT, KIND, arm, None, logs=logs)}
    archive = relay.root / spec.partition("@")[0]
    #: the new pod: nothing on it but the archive; one arm, one GPU, no barrier, its own ledger
    pod2 = work / "pod2"
    rot = relay_need({arm: json.loads(Path(plans[arm]).read_text())})
    cmd = ["--authorization", "a.json", "--out", str(work / "out2"), "--status", str(work / "alone.status"),
           "--plan", plans[arm], "--unit-deadline-hours", "1", "--attempt", "alone1", "--resume", str(archive),
           "--relay-capacity-bytes", str(int(rot["peak_bytes"]))]
    env = {**os.environ, "REHEARSAL_MODES": json.dumps({arm: "ok"}), "REHEARSAL_RELAY": str(relay.root),
           "REHEARSAL_POD": str(pod2), "CUDA_VISIBLE_DEVICES": "0",
           "PYTHONPATH": os.pathsep.join(str(REPO / p) for p in ("src", "scripts", "scripts/stages/stage-1"))}
    env.pop("AADISTILL_RELAY_LEDGER", None)
    rc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "child", *cmd], env=env).returncode
    units = json.loads((work / "out2" / "units.json").read_text())
    r = units["units"][f"{arm}-s{SEED}"]
    #: the closeout: the finished arm on the pair run's root, the resumed arm on its own run's
    other = next(x for x in ARMS if x != arm)
    shutil.copytree(work / "out2", work / "scr2" / "store" / "out")
    rec_other = work / f"finals_{other}.json"
    first = closeout(work, "pair1", other, rec_other, relay, out=scr / "store/out" / other)
    sha_before = sha(rec_other)
    again = closeout(work, "pair1", other, rec_other, relay, out=scr / "store/out" / other)
    from stages.depth_merge import common as DC
    from stages.single_operator_budget import launch as SL
    before = DC.bind_for(arm, L.VARIANT.kind_designs.get(KIND))
    try:
        mine = SL.retain(KIND, "alone1", work / "scr2", arm=arm, out=work / "scr2/store/out",
                         record=work / f"finals_{arm}.json", lfs_sha=relay.lfs_sha)
    finally:
        from stages.single_operator_budget import common as SC
        SC.restore(before)
    #: the review's P1-B3 counterexample: the same pair evidence looked up under the session root rebuilt in retain
    wrong = closeout(work, "pair1", other, work / "finals_wrong_root.json", relay, out=None)
    return {"archive": spec, "archive_rooted_at_the_arm": sorted(
                n for n in __import__("tarfile").open(archive).getnames() if n.endswith(("savepoints.json",
                                                                                             "resume_manifest.json"))),
            "resume_state": {"from_step": state["units"][f"{arm}-s{SEED}"]["from_step"],
                             "pair_release": state.get("pair_release")},
            "admission": gate, "alone_rc": rc, "alone_terminal": units.get("terminal"),
            "restored_savepoint": (r.get("restored_savepoint") or {}).get("tag"),
            "alone_error": units.get("error"),
            "closeout": {"finished_arm_on_its_pair_root": first["status"], "finished_arm_again": again["status"],
                         "finished_arm_record_unchanged_by_a_repeat": sha_before == sha(rec_other),
                         "resumed_arm_on_its_own_run": mine["status"],
                         "pair_evidence_under_the_rebuilt_session_root (the review's counterexample)": wrong["status"]},
            "budget_after_a_spent_first_attempt": available_after(50.0)}


def resume_pair(res: dict, work: Path) -> dict:
    """Both arms failed after the release, at different save points: both archives staged from the one session
    (`session.stage_resume` with no arm: ``<arm>=<archive>,...``), a record each, and the PAIR resumed on a new pod --
    each child takes over only its own archive, into its own unpack directory, restores its own save point and
    finishes; released together again."""
    from stages.depth_merge import session as S
    from stages.depth_recurrence import launch as L
    from stages.teacher_parent_initialization import relay as R
    relay = DirRelay(work / "relay")
    scr = work / "scr"
    shutil.copytree(work / "out", scr / "store" / "out")
    plans = {a: Path(p) for a, p in res["_paths"]["plans"].items()}
    saved, R.run_online = R.run_online, relay.run_online
    try:
        spec = S.stage_resume(L.VARIANT, "pair1", scr, kind=KIND, plan_files=plans)
    finally:
        R.run_online = saved
    states = {}
    for arm, one in S.parse_resume(spec).items():
        rec = S.write_resume_record(L.VARIANT, KIND, arm, one, "pair1", scr, logs=work / "logs",
                                    plan=json.loads(plans[arm].read_text()), root=scr / "store/out" / arm)
        states[arm] = json.loads(rec.read_text())["state"]["units"][f"{arm}-s{SEED}"]["from_step"]
    archives = {arm: str(relay.root / one.partition("@")[0]) for arm, one in S.parse_resume(spec).items()}
    again = run_pair("pair_resumed", {a: "ok" for a in ARMS}, work, resume=archives, out="out2", pod="pod2",
                     attempt="pair2")
    unpacked = sorted(p.name for p in (work / "out2").iterdir() if p.name.startswith(".resume"))
    again.pop("_paths")
    return {"spec_arms": sorted(S.parse_resume(spec)), "from_step": states, "unpack_dirs": unpacked,
            "resumed": again}


def available_after(spent: float) -> dict:
    """The next attempt's cap once the pair's first attempt spent ``spent``: the kind's one envelope (the proposal's
    ceiling), the one-arm cap, the reserve, against an ample project and balance (`attempt_budget.available_cap`)."""
    from stages.depth_merge import attempt_budget as AB
    p = REPO / "logs/stages/stage-1/depth_recurrence/plans/proposal_v3_mse_fl_train.json"
    doc = json.loads(p.read_text())
    k = doc["kinds"][KIND]
    one = k["per_arm"][ARMS[1]]["per_session_hard_cap_usd"]
    got = AB.available_cap(per_session_cap_usd=one, teardown_reserve_usd=doc["teardown_reserve_usd"],
                           envelope_remaining_usd=doc["ceiling_usd"] - spent, project_remaining_usd=1e6,
                           balance_usd=1e6)
    return {"ceiling_usd": doc["ceiling_usd"], "first_attempt_spent_usd": spent, "one_arm_cap_usd": one, **got}


def rehearse() -> dict:
    out = {"schema": "aadistill.dmr1.pair_rehearsal/v2", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "what": __doc__.split("\n")[0], "real": "see the module docstring", "scenarios": {}}
    for name, modes in SCENARIOS.items():
        with tempfile.TemporaryDirectory(prefix=f"pair_{name}_") as tmp:
            res = run_pair(name, modes, Path(tmp))
            if name == "one_fails_after_release_then_resumes_alone":
                res["resume"] = resume_alone(res, Path(tmp), ARMS[1])
            if name == "both_fail_then_resume_as_a_pair":
                res["resume"] = resume_pair(res, Path(tmp))
            res.pop("_paths")
            out["scenarios"][name] = {"modes": modes, **res}
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "child":
        return child(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    doc = rehearse()
    print(json.dumps(doc, indent=1, default=str))
    if a.write:
        OUT.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
