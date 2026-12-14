#!/usr/bin/env python3
"""A $0 rehearsal of the pair session on the dev box: the REAL `pair_driver` (its children, GPU pinning variables,
barrier coordination, marker relay and terminal), the REAL barrier and relay lock (`shared.pod.parallel_units`) and the
REAL training driver's barrier hook (`train_driver.start_barrier`), with a stand-in for each child's training work
(no model, no GPU, no relay).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_merge/pair_rehearsal.py [--write]

Scenarios (each child's behaviour set by its arm's mode):

* ``both_ready``: both arrive, are released together, rotate under the lock, finish -- ALL_DONE;
* ``one_fails_before_ready``: one child dies at its engine check -- the barrier aborts, the other never trains;
* ``one_fails_after_release``: both released, one fails mid-training -- the other finishes, RUN_FAILED overall, the
  finished arm's markers intact;
* ``one_finishes_early``: both released, one ends long before the other -- each recorded with its own end time;
* ``late_arrival_times_out``: one child arrives after the barrier's timeout -- both abort, neither trains.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

OUT = REPO / "logs/stages/stage-1/depth_recurrence/results/pair_rehearsal.json"
ARMS = ("arm_a", "arm_b")
SCENARIOS = {
    "both_ready": {"arm_a": "ok", "arm_b": "ok"},
    "one_fails_before_ready": {"arm_a": "ok", "arm_b": "fail_before_ready"},
    "one_fails_after_release": {"arm_a": "ok", "arm_b": "fail_after_release"},
    "one_finishes_early": {"arm_a": "ok", "arm_b": "early"},
    "late_arrival_times_out": {"arm_a": "ok", "arm_b": "late"},
}


def child(argv) -> int:
    """The stand-in child: `train_driver`'s arguments, its markers, its REAL barrier hook; work simulated."""
    from shared.pod.parallel_units import relay_lock
    from stages.depth_merge import train_driver as TDR
    ap = argparse.ArgumentParser()
    for k in ("--authorization", "--out", "--status", "--plan", "--unit-deadline-hours", "--vllm-python", "--attempt",
              "--barrier-dir", "--barrier-parties", "--session-deadline-utc", "--prefix-root", "--resume"):
        ap.add_argument(k, default=None)
    ap.add_argument("--barrier-timeout-s", type=float, default=None)
    a = ap.parse_args(argv)
    arm = json.loads(Path(a.plan).read_text())["arm"]
    mode = json.loads(os.environ["REHEARSAL_MODES"])[arm]
    status, out = Path(a.status), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rec = {"arm": arm, "mode": mode, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "relay_lock": os.environ.get("AADISTILL_RELAY_LOCK"), "rotations": []}

    def mark(m):
        with status.open("a") as fh:
            fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} MARKER:{m}\n")

    def done(ok: bool) -> int:
        (out / "child.json").write_text(json.dumps(rec, indent=1))
        mark("ALL_DONE" if ok else "RUN_FAILED")
        return 0 if ok else 3
    mark("CONTRACT_OK")
    mark("ENGINE_CHECK_START")
    if mode == "fail_before_ready":
        time.sleep(0.3)
        mark("ENGINE_CHECK_FAILED")
        return done(False)
    if mode == "late":
        time.sleep(2.5)                          #: beyond the rehearsal's barrier timeout
    mark("ENGINE_CHECK_PASSED")
    barrier = TDR.start_barrier(a, arm)
    rel = barrier(f"{arm}-s0")
    rec["release"] = rel
    if not rel.get("released"):
        return done(False)
    rec["first_step_epoch"] = time.time()
    mark(f"TRAIN_START:{arm}-s0")
    for k in range(1 if mode == "early" else 3):
        t0 = time.time()
        with relay_lock():
            t1 = time.time()
            time.sleep(0.15)
            t2 = time.time()                     #: stamped while the lock is still held
        rec["rotations"].append({"k": k, "waited": round(t1 - t0, 3), "in": t1, "out": t2})
        if mode == "fail_after_release" and k == 1:
            mark("TRAINING_FAILED")
            return done(False)
        time.sleep(0.05)
    mark(f"TRAINED:{arm}-s0")
    return done(True)


def scenario(name: str, modes: dict, work: Path) -> dict:
    from stages.depth_merge import pair_driver as PD
    plans = []
    for arm in ARMS:
        p = work / f"plan_{arm}.json"
        p.write_text(json.dumps({"arm": arm}))
        plans.append(str(p))
    a = argparse.Namespace(authorization="a.json", out=str(work / "out"), status=str(work / "pair.status"),
                           plans=",".join(plans), unit_deadline_hours="1,1", gpus="0,1", attempt=name,
                           session_deadline_utc=None, prefix_root=None, vllm_python="v", python=sys.executable,
                           work=str(work / "parallel"), barrier_timeout_minutes=2.0 / 60.0, poll_seconds=0.05,
                           resume={})
    env_modes = json.dumps(modes)
    me = str(Path(__file__).resolve())

    def popen(cmd, **kw):
        kw["env"] = {**kw["env"], "REHEARSAL_MODES": env_modes,
                     "PYTHONPATH": os.pathsep.join(str(REPO / p) for p in ("src", "scripts", "scripts/stages/stage-1"))}
        return subprocess.Popen([sys.executable, me, "child", *cmd[2:]], **kw)
    t0 = time.time()
    doc = PD.run(a, popen=popen)
    children = {}
    for arm in ARMS:
        f = work / "out" / arm / "child.json"
        children[arm] = json.loads(f.read_text()) if f.is_file() else None
    starts = [c["first_step_epoch"] for c in children.values() if c and "first_step_epoch" in c]
    rot = sorted((r["in"], r["out"]) for c in children.values() if c for r in c["rotations"])
    overlap = any(b_in < a_out for (_ai, a_out), (b_in, _bo) in zip(rot, rot[1:]))
    status_lines = (work / "pair.status").read_text().splitlines()
    terminals = [x for x in status_lines if "MARKER:ALL_DONE" in x or "MARKER:RUN_FAILED" in x]
    return {"modes": modes, "terminal": doc["terminal"], "barrier": doc["barrier"]["result"],
            "arms": {k: {x: v.get(x) for x in ("terminal", "returncode", "gpu", "ended_utc")} for k, v in doc["arms"].items()},
            "children": {k: (None if c is None else {"cuda_visible_devices": c["cuda_visible_devices"],
                                                     "released": (c.get("release") or {}).get("released"),
                                                     "trained": "first_step_epoch" in c,
                                                     "rotations": len(c["rotations"])}) for k, c in children.items()},
            "first_step_spread_seconds": round(max(starts) - min(starts), 3) if len(starts) == 2 else None,
            "rotations_overlap": overlap, "session_terminal_lines": len(terminals),
            "terminal_is_last_line": bool(terminals) and status_lines[-1] == terminals[-1],
            "seconds": round(time.time() - t0, 2)}


def run() -> dict:
    out = {"schema": "aadistill.dmr1.pair_rehearsal/v1", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "what": "the real pair_driver, barrier, relay lock and train_driver.start_barrier; stand-in training work "
                   "(no model, GPU or relay); barrier timeout 2 s, rotation 0.15 s",
           "scenarios": {}}
    for name, modes in SCENARIOS.items():
        with tempfile.TemporaryDirectory() as tmp:
            out["scenarios"][name] = scenario(name, modes, Path(tmp))
    return out


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["child"]:
        return child(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    doc = run()
    if a.write:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: {x: v[x] for x in ("terminal", "first_step_spread_seconds", "rotations_overlap")} | {
        "released": v["barrier"]["released"]} for k, v in doc["scenarios"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
