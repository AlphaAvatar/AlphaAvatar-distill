#!/usr/bin/env python3
"""On-pod driver of a PAIR training session: several arms of one kind trained at once on one pod, one GPU each, released
together (maintainer brief 2026-12-14: V3-MSE-R-FL and V3-MSE-U-FL in parallel).

    cd /workspace/aad && HF_HUB_OFFLINE=1 PYTHONPATH=... /opt/train/bin/python \\
        scripts/stages/stage-1/depth_merge/pair_driver.py --authorization <a> --out <evidence> --status <status> \\
        --plans <plan_a>,<plan_b> --unit-deadline-hours <h_a>,<h_b> --gpus 0,1 --attempt <run_id> \\
        [--session-deadline-utc <t>] [--barrier-timeout-minutes 45]

Each arm runs `depth_merge.train_driver` UNCHANGED as a child process of its own -- its own GPU
(``CUDA_VISIBLE_DEVICES``), status file, evidence directory, init, units, save points, final and evaluations -- under
the one authorization, which binds every arm's plan (``pair:<arm>:*``, `single_operator_budget.train_driver.
authorized_plan_problems`). What the children share is coordinated here, on the pod's own filesystem
(`shared.pod.parallel_units`):

* **the start**: each child arrives at the barrier once READY (contract, engine check, init staged, data and teacher
  admitted) and waits; this parent RELEASES all of them at once, or ABORTS all of them when one ended before READY or
  the last has not arrived ``--barrier-timeout-minutes`` after the first: no arm trains while another is being set up,
  and no arm trains alone. The release, each arrival and each child's release are recorded;
* **the relay**: one lock file (``AADISTILL_RELAY_LOCK``) around every step that must be atomic across the arms (an
  admission and its intent, a record's state change, a handoff, a removal) and one ledger (``AADISTILL_RELAY_LEDGER``)
  every upload is admitted against: the transfers themselves run with the lock given up, under their reservations and
  leases (`shared.pod.parallel_units`), so the arms' copies together never exceed the allowance and no arm's transfer
  holds another's rotation or evidence back.

After the release the arms are independent: a child that fails is recorded, never stops the other, and keeps its last
verified save point; the session ends when every child has ended. A child that ended while another still runs leaves
nothing to block it: its relay leftovers -- an upload its process could not finish, a removal it could not retry --
are settled here under the relay lock on the upkeep's cadence (`settle_ended`, `train_driver.settle_unit`), so the
shared ledger counts only what the relay may really hold. Each child's markers are relayed as
``MARKER:ARM_<arm>=<marker>`` (never a session terminal); the session's own terminal is written once, at the end:
ALL_DONE when every arm's driver ended ALL_DONE, else RUN_FAILED (``pair.json`` names each arm's outcome).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

SCHEMA = "aadistill.dmr1.pair_session/v1"
TRAIN_DRIVER = "scripts/stages/stage-1/depth_merge/train_driver.py"
TERMINALS = ("ALL_DONE", "RUN_FAILED")
#: a child's own barrier timeout beyond the coordinator's, so it never outwaits a coordinator that is gone
CHILD_BARRIER_MARGIN_S = 300.0


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(p: Path, doc: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name("." + p.name + ".partial")
    tmp.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    tmp.replace(p)


def child_terminal(status: Path) -> str | None:
    if not status.is_file():
        return None
    for line in reversed(status.read_text().splitlines()):
        for t in TERMINALS:
            if f"MARKER:{t}" in line:
                return t
    return None


def child_command(a, arm: str, plan: str, hours: str, status: Path, out: Path, barrier_dir: Path,
                  parties: list[str], gpu: str) -> list[str]:
    cmd = [a.python, str(REPO / TRAIN_DRIVER), "--authorization", a.authorization, "--out", str(out),
           "--status", str(status), "--plan", plan, "--unit-deadline-hours", str(hours),
           "--vllm-python", a.vllm_python, "--attempt", a.attempt,
           "--barrier-dir", str(barrier_dir), "--barrier-parties", ",".join(parties), "--barrier-gpu", str(gpu),
           "--barrier-timeout-s", str(a.barrier_timeout_minutes * 60.0 + CHILD_BARRIER_MARGIN_S)]
    if a.session_deadline_utc:
        cmd += ["--session-deadline-utc", a.session_deadline_utc]
    if a.prefix_root:
        cmd += ["--prefix-root", a.prefix_root]
    resume = (a.resume or {}).get(arm)
    if resume:
        cmd += ["--resume", resume]
    return cmd


def arm_of(plan: str) -> str:
    p = Path(plan) if Path(plan).is_absolute() else REPO / plan
    return json.loads(p.read_text())["arm"]


def start_timing(out: Path) -> dict:
    """Each unit's READY, release, trainer start and first logged optimizer step, from the child's own record."""
    p = Path(out) / "units.json"
    try:
        units = (json.loads(p.read_text()).get("units") or {}) if p.is_file() else {}
    except ValueError:
        return {}
    return {n: {**(r.get("start_timing") or {}), "state_at_start": r.get("state_at_start"),
                **({"skipped": r["start_barrier"].get("why")} if isinstance(r.get("start_barrier"), dict) else {})}
            for n, r in units.items()}


def settle_ended(arm: str, plan_path: str, out: Path, lock: Path, prefix_root: str | None, *, wait_s: float = 600.0,
                 settle=None) -> dict:
    """An ended child's relay leftovers, settled under the relay lock (`train_driver.settle_unit`, each unit of the
    arm's plan); the lock is waited for no longer than ``wait_s`` (the step is then retried on the next round). A
    recovery's verifying download gives the lock up while it runs (`train_driver.released_verifier`): the arms still
    running never wait for it."""
    import functools
    from shared.pod.parallel_units import RelayLockTimeout, relay_lock, released
    from stages.teacher_parent_initialization import train_driver as TD
    try:
        p = Path(plan_path) if Path(plan_path).is_absolute() else REPO / plan_path
        plan = json.loads(p.read_text())
        dur = TD.durability(plan)
        root = prefix_root or plan["relay_prefix_root"]
    except Exception as exc:  # noqa: BLE001 -- recorded; nothing on the relay is touched
        return {"utc": utc(), "skipped": f"the plan {plan_path} is not readable here: {type(exc).__name__}: {exc}"}
    rows = {}
    try:
        with relay_lock(lock, deadline=time.time() + wait_s) as hold:
            fn = settle or functools.partial(TD.settle_unit, unlocked=released(hold))
            for name in plan["unit_order"]:
                u = next(x for x in plan["units"] if x["unit"] == name)
                cfg = u["config"]
                try:
                    rows[name] = fn(name, Path(cfg.get("out_dir") or out / arm / name),
                                                            out / arm / name,
                                                            int(cfg["schedule"]["total_steps"]),
                                                            f"{root}/{arm}/{name}", dur)
                except Exception as exc:  # noqa: BLE001 -- recorded; the session goes on, tried again later
                    rows[name] = {"error": f"{type(exc).__name__}: {str(exc)[:300]}", "open": ["unknown"]}
    except RelayLockTimeout as exc:
        return {"utc": utc(), "skipped": str(exc)}
    return {"utc": utc(), "units": rows, "open": sorted({t for r in rows.values() for t in r.get("open", [])})}


def run(a, *, popen=subprocess.Popen, clock=time.time, sleep=time.sleep, settle=None) -> dict:
    from shared.pod.parallel_units import LEDGER_ENV, LOCK_ENV, Barrier, RelayLedger
    plans = [x for x in a.plans.split(",") if x]
    hours = [x for x in a.unit_deadline_hours.split(",") if x]
    gpus = [x for x in a.gpus.split(",") if x]
    if not (len(plans) == len(hours) == len(gpus)) or len(plans) < 2:
        raise SystemExit(f"--plans {plans}, --unit-deadline-hours {hours} and --gpus {gpus} must name 2+ arms alike")
    arms = [arm_of(p) for p in plans]
    if len(set(arms)) != len(arms) or len(set(gpus)) != len(gpus):
        raise SystemExit(f"the arms {arms} and the GPUs {gpus} must each be distinct")
    out, status = Path(a.out), Path(a.status)
    work = Path(a.work)
    barrier_dir = work / f"barrier_{a.attempt}"
    lock = work / "relay.lock"
    if a.relay_capacity_bytes is None:
        raise SystemExit("a pair session needs its relay allowance (--relay-capacity-bytes): the arms' save points and "
                         "finals are admitted against it in bytes")
    ledger = RelayLedger.create(work / f"relay_ledger_{a.attempt}.json", capacity_bytes=int(a.relay_capacity_bytes),
                                object_allowance_bytes=int(a.relay_object_allowance_bytes or 0),
                                roots=[out / arm for arm in arms],
                                basis="the relay room the launch verified for this pair session (its need less the "
                                      "margin), counted from every arm's own records")
    doc = {"schema": SCHEMA, "attempt": a.attempt, "started_utc": utc(), "arms": {}, "gpus": dict(zip(arms, gpus)),
           "relay_lock": str(lock), "relay_ledger": {"path": str(ledger.path), "capacity_bytes": ledger.doc["capacity_bytes"],
                            "object_allowance_bytes": ledger.doc["object_allowance_bytes"],
                            "baselines": "each arm registers its own after its takeover (RelayLedger.register)"},
           "barrier": {"dir": str(barrier_dir), "timeout_minutes": a.barrier_timeout_minutes,
                       "first_ready_timeout_minutes": a.first_ready_timeout_minutes}}

    def mark(m: str) -> None:
        status.parent.mkdir(parents=True, exist_ok=True)
        with status.open("a") as fh:
            fh.write(f"{utc()} MARKER:{m}\n")
        print(f"MARKER:{m}", flush=True)

    procs, seen, logs = {}, {}, {}
    for arm, plan, h, g in zip(arms, plans, hours, gpus):
        st = status.with_name(f"{status.name}.{arm}")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": g, LOCK_ENV: str(lock), LEDGER_ENV: str(ledger.path)}
        log = work / f"{arm}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        logs[arm] = open(log, "a")
        cmd = child_command(a, arm, plan, h, st, out / arm, barrier_dir, arms, g)
        procs[arm] = popen(cmd, env=env, stdout=logs[arm], stderr=subprocess.STDOUT, cwd=str(REPO))
        doc["arms"][arm] = {"plan": plan, "gpu": g, "status": str(st), "log": str(log), "started_utc": utc(),
                            "pid": getattr(procs[arm], "pid", None)}
        seen[arm] = 0
        mark(f"ARM_{arm}=STARTED_GPU_{g}")
    write_json(out / "pair.json", doc)

    def relay_markers() -> None:
        for arm in arms:
            st = Path(doc["arms"][arm]["status"])
            if not st.is_file():
                continue
            lines = st.read_text().splitlines()
            for line in lines[seen[arm]:]:
                if "MARKER:" in line:
                    mark(f"ARM_{arm}={line.split('MARKER:', 1)[1].strip()}")
            seen[arm] = len(lines)

    b = Barrier(barrier_dir, arms, attempt=a.attempt, clock=clock, sleep=lambda s: (relay_markers(), sleep(s)))
    doc["barrier"]["result"] = b.coordinate(lambda arm: procs[arm].poll() is None,
                                            timeout_s=a.barrier_timeout_minutes * 60.0,
                                            first_ready_timeout_s=a.first_ready_timeout_minutes * 60.0,
                                            poll_s=a.poll_seconds)
    mark("PAIR_RELEASED" if doc["barrier"]["result"]["released"] else "PAIR_ABORTED")
    write_json(out / "pair.json", doc)
    from stages.teacher_parent_initialization import train_driver as TD
    every = {arm: float(TD.upkeep_terms(TD.durability(json.loads(
        (Path(pl) if Path(pl).is_absolute() else REPO / pl).read_text())))["keeper_every_seconds"])
        for arm, pl in zip(arms, plans)}
    #: an ended arm's settle runs in a thread of its own: its lock wait and any verifying download never hold back the
    #: markers this loop relays or ``pair.json`` (what the launcher's poll reads)
    settling: dict[str, tuple] = {}

    def settled(arm: str) -> None:
        th, box = settling.pop(arm)
        got = box.get("got") or {"utc": utc(), "skipped": f"the settle raised: {box.get('error')}"}
        st = doc["arms"][arm].get("settle") or {}
        doc["arms"][arm]["settle"] = {"utc_epoch": clock(), "rounds": int(st.get("rounds", 0)) + 1,
                                      "open": got.get("open", True) if "skipped" not in got else True, "last": got}
        write_json(out / "pair.json", doc)

    def settle_in_thread(arm: str) -> None:
        import threading
        box: dict = {}

        def go():
            try:
                box["got"] = settle_ended(arm, doc["arms"][arm]["plan"], out, lock, a.prefix_root, settle=settle)
            except Exception as exc:  # noqa: BLE001 -- recorded as a skipped round; tried again later
                box["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        th = threading.Thread(target=go, daemon=True, name=f"settle-{arm}")
        settling[arm] = (th, box)
        th.start()

    while any(p.poll() is None for p in procs.values()):
        relay_markers()
        for arm, p in procs.items():
            if p.poll() is not None and "ended_utc" not in doc["arms"][arm]:
                doc["arms"][arm].update(ended_utc=utc(), returncode=p.returncode)
                write_json(out / "pair.json", doc)
            if arm in settling:
                if not settling[arm][0].is_alive():
                    settled(arm)
                continue
            st = doc["arms"][arm].get("settle") or {}
            others = any(q.poll() is None for x, q in procs.items() if x != arm)
            if p.poll() is not None and others and st.get("open", True) and (
                    not st.get("utc_epoch") or clock() - st["utc_epoch"] >= every[arm]) \
                    and int(st.get("rounds", 0)) < int(TD.UPKEEP["removal_attempts_max"]):
                #: an ended child's leftovers must not hold the arms still running back
                settle_in_thread(arm)
        sleep(a.poll_seconds)
    for arm in list(settling):
        settling[arm][0].join()                 #: a settle in progress finishes (its own bounds) and is recorded
        settled(arm)
    relay_markers()
    for arm, p in procs.items():
        doc["arms"][arm].setdefault("ended_utc", utc())
        doc["arms"][arm]["returncode"] = p.returncode
        doc["arms"][arm]["terminal"] = child_terminal(Path(doc["arms"][arm]["status"])) or "RUN_FAILED"
        doc["arms"][arm]["start_timing"] = start_timing(out / arm)
        logs[arm].close()
    doc["terminal"] = "ALL_DONE" if all(doc["arms"][x]["terminal"] == "ALL_DONE" for x in arms) else "RUN_FAILED"
    doc["finished_utc"] = utc()
    write_json(out / "pair.json", doc)
    mark(doc["terminal"])
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--authorization", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--plans", required=True)
    ap.add_argument("--unit-deadline-hours", required=True)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--attempt", required=True)
    ap.add_argument("--session-deadline-utc", default=None)
    ap.add_argument("--prefix-root", default=None)
    ap.add_argument("--vllm-python", default="/opt/vllm/bin/python")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--work", default="/workspace/parallel")
    ap.add_argument("--barrier-timeout-minutes", type=float, default=20.0)
    #: no arm READY this long after the children started: abort (a hang before READY; the setup each arm does
    #: before READY is its own driver's, priced as V3-MSE-R's)
    ap.add_argument("--first-ready-timeout-minutes", type=float, default=90.0)
    ap.add_argument("--relay-capacity-bytes", type=int, default=None)
    #: what the capacity priced each object at beyond its formula size (`session.admission_sizes`)
    ap.add_argument("--relay-object-allowance-bytes", type=int, default=0)
    ap.add_argument("--poll-seconds", type=float, default=5.0)
    ap.add_argument("--resume", default=None, help="arm=archive[,arm=archive]")
    a = ap.parse_args(argv)
    a.resume = dict(x.split("=", 1) for x in (a.resume or "").split(",") if x)
    doc = run(a)
    return 0 if doc["terminal"] == "ALL_DONE" else 3


if __name__ == "__main__":
    raise SystemExit(main())
