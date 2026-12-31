#!/usr/bin/env python3
"""On-pod driver of SOB1's phase 2 (session kind ``sob1_train``): one arm's two seeds trained with A-MIX's recipe from
the arm's initialization (`plan.py`), each seed's final weights made durable, then each evaluated at 8,192 tokens in
both modes, every set bound to that seed's final weights.

    cd /workspace/aad && HF_HUB_OFFLINE=1 PYTHONPATH=src:scripts:scripts/stages/stage-1:scripts/stages/stage-0/calibration_volume \\
        /opt/train/bin/python scripts/stages/stage-1/single_operator_budget/train_driver.py --authorization <a.json> \\
        --out <evidence> --status <file> --plan logs/stages/stage-1/single_operator_budget/plans/training_plan_<arm>.json \\
        --prefix-root durable/stage1_single_operator_budget --unit-deadline-hours <h> [--session-deadline-utc <t>] \\
        --vllm-python /opt/vllm/bin/python --attempt <run id> [--resume <secured evidence>]

Per unit (one arm x one seed), in the plan's ``unit_order`` -- never deciding by the existence of a file:

1. **The final weights.** The unit's verified final record: ``<unit>/final.json`` in the evidence, else the one
   pointer the relay lists under ``<prefix>/final`` (`teacher_parent_initialization.train_driver.final_record`; an
   unreadable listing with no record in the evidence refuses, never reads as "no final").
2. **Done** only when that final is durable and published (`completion.final_problems`) AND both sets are complete
   against ITS ``model.safetensors`` sha256 (`completion.check`: coverage, records, protocol, the formal report
   rescored, every sealed part's generation naming this arm, seed, unit, mode, the registered protocol and these
   weights). A ``{}`` report, a part another seed's generation sealed, or a missing final is never done.
3. **Training** only when no final exists anywhere: the latest save point restored (or none: step 0), the
   initialization fetched and re-hashed, the launch admission, the declared ``cross_context`` attention, the trainer
   with its first ``durability.memory_probe_steps`` optimizer steps memory-probed (they are ordinary training steps:
   a successful step is kept), the save-point rotation on the relay (`SavepointMirror`). A final already on this pod
   (its completion record and weights) is secured without training again.
4. **The final secured**: uploaded with the trainer's completion record, re-hashed, published (handoff), and only then
   the save points retired; a unit never holds two finals.
5. **Evaluation** per mode (`completion.complete_set`): a complete set is taken as it is; a ``{}`` or stale report is
   rescored from the sealed generations with no model loaded; parts whose generation, weights, arm, seed, mode or
   protocol cannot be shown are isolated; only the items no proven part holds are generated, from the final weights
   (on this pod, else restored from their relay copy -- never retrained).

The session ends ``SESSION_COMPLETE`` only when `completion.session` holds on the evidence: both finals durable and the
four sets complete. Evidence (small) goes under ``--out``: ``<unit>/train/``, ``<unit>/savepoints.json``,
``<unit>/final.json``, ``<unit>/evaluation_<mode>/`` and ``units.json`` / ``report.json``. Weights stay under the
plan's pod root and on the relay.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1", "scripts/stages/stage-0/calibration_volume"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.teacher_parent_initialization import train_driver as TD  # noqa: E402

SCHEMA = "aadistill.stage1.single_operator_budget.train_units/v1"
read_json, write_json, utc = TD.read_json, TD.write_json, TD.utc


class DriverError(RuntimeError):
    pass


#: the environment a plan may set for its TRAINER process only (``plan["execution"]["trainer_env"]``, e.g.
#: `depth_merge.plan.execution_of`): the CUDA allocator's setting, AdamW's implementation
#: (`aadistill.training.train.OPTIMIZER_FOREACH_ENV`) and the gradients' host offload between micro-batches
#: (`aadistill.training.train.GRAD_HOST_OFFLOAD_ENV`: the same update rule; bitwise equality checked on CPU only),
#: protocol-neutral memory measures.
#: Execution only: never in a unit's config or its hash. Anything else refuses.
TRAINER_ENV_KEYS = ("PYTORCH_CUDA_ALLOC_CONF", "AADISTILL_OPTIMIZER_FOREACH", "AADISTILL_GRAD_HOST_OFFLOAD")


def trainer_env(plan: dict | None) -> dict[str, str]:
    """The plan's trainer environment (empty without one), refusing a key outside `TRAINER_ENV_KEYS`."""
    env = ((plan or {}).get("execution") or {}).get("trainer_env") or {}
    bad = sorted(set(env) - set(TRAINER_ENV_KEYS))
    if bad:
        raise DriverError(f"the plan's trainer environment names {bad}, outside {list(TRAINER_ENV_KEYS)}")
    return {k: str(v) for k, v in env.items()}


def modes_of(u: dict) -> list[str]:
    """The plan's evaluations of a unit as the design's modes (by directory), refusing any other."""
    from stages.single_operator_budget import common as C
    by_dir = {v: k for k, v in C.mode_dirs().items()}
    got = [by_dir.get(e["dir"]) for e in u["evaluations"]]
    if None in got or sorted(got) != sorted(C.mode_dirs()):
        raise DriverError(f"{u['unit']}: evaluations {[e['dir'] for e in u['evaluations']]} are not the design's "
                          f"{sorted(C.mode_dirs().values())}")
    return got


def authorized_plan_problems(sc: dict, plan: dict, plan_path: Path, kind: str) -> list[str]:
    """The artifact funds ONE arm's plan: its kind, arm, plan sha256 and init record sha256 must be the plan this driver
    loaded (`launch.kind_conditions` wrote them at issue). Checked before anything is fetched or trained. An artifact of
    a PAIR session (several arms in one session, ``pair_arms``) binds each arm's plan under ``pair:<arm>:<key>``: the
    loaded plan's arm must be one of them and its plan and init record that arm's."""
    from stages.teacher_parent_initialization import relay as R
    arm = plan.get("arm")
    got = {"kind": kind, "arm": arm, "plan_sha256": R.sha256_file(plan_path),
           "init_record_sha256": R.sha256_file(REPO / plan["init_record"]["path"])}
    if sc.get("pair_arms"):
        arms = [x for x in str(sc["pair_arms"]).split(",") if x]
        if arm not in arms:
            return [f"arm: the pair authorization binds {arms}, the driver loaded {arm!r}"]
        want = {"kind": sc.get("kind"), "arm": arm, **{k: sc.get(f"pair:{arm}:{k}")
                                                       for k in ("plan_sha256", "init_record_sha256")}}
        return [f"{k}: the authorization binds {want[k]!r}, the driver loaded {v!r}" for k, v in got.items()
                if want[k] != v]
    return [f"{k}: the authorization binds {sc.get(k)!r}, the driver loaded {v!r}" for k, v in got.items()
            if sc.get(k) != v]


def final_here(out_dir: Path, cfg: dict, steps: int) -> Path | None:
    """The final weights on this pod: the trainer's completion record of this config's steps and the model file."""
    from stages.teacher_modes import a1_units as AU
    try:
        AU.completion(out_dir, config=cfg, steps=steps)
        return AU.final_model(out_dir, steps)
    except (AU.CompletionError, RuntimeError):
        return None


def train_unit(u: dict, row: dict, ev_unit: Path, out_dir: Path, unit_prefix: str, dur: dict, a, snap: Path,
               mark, save, stage_init=None, env: dict[str, str] | None = None, start_gate=None, barrier=None) -> Path:
    """Step 3 of the module docstring; returns the final model directory. ``stage_init(u, dur)`` places the unit's
    initialization at its student path when it is not there (`teacher_parent_initialization.train_driver.fetch_init`
    by default; another study binding this chain passes its own, e.g. one that also writes an execution config).
    ``env`` (`trainer_env`) is set for the trainer process only and restored after it, so the evaluation's engines
    run in the environment they always had. ``start_gate(from_step, total_steps, deadline_seconds)`` (optional; a
    session whose authorization binds an attempt's terms, `depth_merge.attempt_budget.start_check`) is asked, with the
    training window this session really has left, before the trainer starts: a remaining training that cannot finish
    in it is refused, and the last save point stays as it is. ``barrier`` (optional; units trained
    in parallel on one pod, `shared.pod.parallel_units.StartBarrier`) is asked once the unit is READY (`ready_and_wait`:
    every check, the training window and attempt budget checked as they will be after the longest wait) and the
    deadline and the gate are computed again after the release: a unit that is not released never starts its
    trainer."""
    from stages.teacher_modes import a1_units as AU
    from stages.teacher_modes import packed_training_plan as PTP
    from stages.teacher_modes import training_plan as TP
    name, cfg = u["unit"], u["config"]
    steps = int(cfg["schedule"]["total_steps"])
    if not (out_dir / "checkpoints" / "latest.txt").is_file():
        got = TD.restore_savepoint(ev_unit, out_dir, unit_prefix, dur)
        if got:
            row["restored_savepoint"] = got
    resume = (out_dir / "checkpoints" / "latest.txt").is_file()
    if not Path(cfg["student_path"], "model.safetensors").is_file():
        row["init"] = (stage_init or TD.fetch_init)(u, dur)
    bad = PTP.attention_problems(cfg, REPO)
    if bad:
        raise DriverError(f"{name}: the attention is not the declared one: {bad}")
    t = cfg["teacher"]
    TP.admit([{"unit": name, "config": cfg}], snapshots={t["model_id"]: snap})
    row["admitted_utc"] = utc()
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg, indent=1) + "\n")
    if resume:
        row["resume_from"] = (out_dir / "checkpoints" / "latest.txt").read_text().strip()
    sizes = u.get("bytes") or {}
    if barrier is not None:
        from_step = int(row["resume_from"].removeprefix("step_")) if resume else 0
        row["release"] = ready_and_wait(barrier, u, row, a, dur, sizes, from_step, steps, start_gate, mark, save)
    row["training_deadline"] = TD.training_deadline_s(a.unit_deadline_hours, a.session_deadline_utc,
                                                      float(sizes.get("save_point", 0)), float(sizes.get("final", 0)),
                                                      dur)
    save()
    if row["training_deadline"]["seconds"] <= 0:
        raise DriverError(f"{name}: the session cannot secure a save point before its hard deadline "
                          f"({row['training_deadline']}); not starting the trainer")
    if start_gate is not None:
        from_step = int(row["resume_from"].removeprefix("step_")) if resume else 0
        row["start_gate"] = start_gate(from_step, steps, row["training_deadline"]["seconds"])
        save()
        if not row["start_gate"]["fits"]:
            raise DriverError(f"{name}: {row['start_gate']['why']}; not starting the trainer (the last save point "
                              "stays as it is)")
    mirror = TD.SavepointMirror(name, out_dir, ev_unit, steps, unit_prefix, d=dur, attempt=getattr(a, "attempt", None),
                                formula_bytes=int(sizes["save_point"]) if sizes.get("save_point") else None,
                                alert=mark)
    mirror.start()
    mark(f"TRAIN_START:{name}")
    t0 = time.time()
    row["resume_source"] = resume_marker(row, ev_unit, out_dir, getattr(a, "attempt", None),
                                         int(row["resume_from"].removeprefix("step_")) if resume else 0)
    row.setdefault("start_timing", {})["trainer_start_utc"] = utc()
    #: execution only: the trainer logs each phase's memory for its first steps (`memory_probe`) and the phase of an
    #: out-of-memory error (`memory_oom`); the probed steps are formal training steps and stay in the run
    os.environ["AADISTILL_MEMORY_PROBE_STEPS"] = str(int(dur.get("memory_probe_steps") or 0))
    env = dict(env or {})
    if env:
        row["trainer_env"] = env
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        rc = AU.train(cfg_path, resume=resume, deadline_s=row["training_deadline"]["seconds"],
                      log=out_dir / "train_stdout.log")
    finally:
        #: the save point being copied when training ends is finished first (verified, handed off, the previous one
        #: removed), so the final is put beside ONE save point, as the rotation's room is counted
        #: (`launch.rotation_need`), never beside two: dms_train_20261204_005858's final was refused by the relay's
        #: quota while step_007728's verifying download was still running, and was lost with the pod. Bounded by that
        #: copy's own timeout and the handoff, inside the reserve the training deadline keeps for one save point.
        t_close = time.time()
        stopped = mirror.close(wait_s=TD.transfer_seconds(float(sizes.get("save_point", 0)), dur) + 1800)
        row["savepoint_mirror_closed"] = {"stopped": stopped, "waited_seconds": round(time.time() - t_close, 1)}
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    row.update(train_rc=rc, train_seconds=round(time.time() - t0, 1), telemetry=AU.train_telemetry(out_dir),
               memory=TD.memory_telemetry(out_dir))
    row["start_timing"]["first_logged_step"] = first_logged_step(out_dir)
    save()
    if rc != 0:
        #: the last completed save point is durable before the session stops; the relay lock is waited for no longer
        #: than the session allows (`wait_deadline`)
        until, latest, _ = wait_deadline(dur, float(sizes.get("save_point", 0)), session_deadline_epoch(a), time.time())
        row["last_mirror_after_failure"] = mirror.mirror_once(deadline=until, start_by=latest)
        oom = row["memory"].get("oom_phase")
        raise DriverError(f"{name}: training exited {rc} ("
                          f"{'deadline' if rc == 124 else f'out of memory in {oom}' if oom else 'failure'})")
    if row["telemetry"].get("context_strategies") != [PTP.CONTEXT_STRATEGY]:
        raise DriverError(f"{name}: the trainer logged {row['telemetry'].get('context_strategies')}")
    mark(f"TRAINED:{name}")
    model = final_here(out_dir, cfg, steps)
    if model is None:
        raise DriverError(f"{name}: training exited 0 without this config's completion record and final weights")
    return model


def resume_marker(row: dict, ev_unit: Path, out_dir: Path, attempt: str | None, from_step: int) -> dict:
    """The trajectory this attempt continues, written into the trainer's own log (``train_log.jsonl``, an event
    ``resume_source`` the trainer never reads) right before the trainer starts: the attempt, the step it resumes
    from, and the checkpoint it resumes -- its tag, the attempt that wrote it, its identity (the sha256 of its files'
    sha256s) and its resume identity's sha256 -- or the initialization at step 0. `a1_units.effective_trajectory`
    reads these markers to keep only the rows of the trajectory that was really continued (review of a77acf57, 4)."""
    from shared.pod.parallel_units import identity
    m = {"event": "resume_source", "utc": utc(), "attempt": attempt, "step": int(from_step)}
    if from_step == 0:
        m["source"] = "initialization"
    else:
        tag = f"step_{int(from_step):06d}"
        got = row.get("restored_savepoint") or {}
        sp = Path(ev_unit) / "savepoints.json"
        rec = next((r for r in (read_json(sp) if sp.is_file() else []) if r.get("tag") == tag and r.get("verified")),
                   None)
        if got.get("tag") == tag:
            m.update(source="restored", tag=tag, checkpoint_identity=got.get("checkpoint_identity"),
                     source_attempt=got.get("source_attempt"), resume_identity_sha256=got.get("resume_identity_sha256"),
                     found=got.get("found"))
        elif rec is not None:
            m.update(source="this pod's checkpoint (its relay copy recorded)", tag=tag,
                     checkpoint_identity=identity(rec), source_attempt=rec.get("attempt") or rec.get("published_by"),
                     resume_identity_sha256=(rec.get("files_sha256") or {}).get("resume_identity.json"))
        else:
            m.update(source="this pod's checkpoint (no relay copy recorded)", tag=tag, source_attempt=None)
    log = Path(out_dir) / "train_log.jsonl"
    with log.open("a") as fh:
        fh.write(json.dumps(m) + "\n")
    return m


def first_logged_step(out_dir: Path) -> dict | None:
    """The trainer's first logged optimizer step of this run (``train_log.jsonl``: its step and time, after the last
    resume) -- when the unit really started to learn."""
    log = Path(out_dir) / "train_log.jsonl"
    if not log.is_file():
        return None
    first = None
    for line in log.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("event") == "resume_loaded":
            first = None
        elif r.get("event") == "train_step" and first is None:
            first = {"step": r.get("step"), "time": r.get("time")}
    return first


def ready_and_wait(barrier, u: dict, row: dict, a, dur: dict, sizes: dict, from_step: int, steps: int, start_gate,
                   mark, save) -> dict:
    """A unit trained beside others (`shared.pod.parallel_units.StartBarrier`): READY with every check it can make
    before its trainer -- the driver's (identity, authorization, plan, engine check, attempt, GPU, relay ledger), its
    init staged, its attention and data admitted, and its training window and attempt budget checked as they will be
    AFTER the longest wait a release can follow READY by (``barrier.allowance_s``) -- then the release. So no unit is
    released that would then refuse for time or money; a unit that is not released never starts its trainer."""
    name, cfg = u["unit"], u["config"]
    allowance = float(barrier.allowance_s)
    d0 = TD.training_deadline_s(a.unit_deadline_hours, a.session_deadline_utc, float(sizes.get("save_point", 0)),
                                float(sizes.get("final", 0)), dur)
    after = float(d0["seconds"]) - allowance
    checks = {"init_staged": {"ok": Path(cfg["student_path"], "model.safetensors").is_file(),
                              "path": str(cfg["student_path"])},
              "attention_and_admission": {"ok": bool(row.get("admitted_utc")), "admitted_utc": row.get("admitted_utc")},
              "training_window_after_wait": {"ok": after > 0, "seconds_now": d0["seconds"],
                                             "allowance_seconds": allowance, "seconds_after_wait": after}}
    if start_gate is not None:
        g = start_gate(from_step, steps, max(0.0, after))
        checks["attempt_budget_after_wait"] = {**g, "ok": bool(g.get("fits"))}
    row["ready_checks"] = checks
    mark(f"READY:{name}")
    save()
    rel = barrier.ready(name, checks)
    row["ready_checks"] = rel.get("checks", checks)
    row.setdefault("start_timing", {}).update({k: rel.get(k) for k in ("ready_utc", "release_utc", "released_seen_utc",
                                                                       "waited_seconds")})
    save()
    if not rel.get("released"):
        raise DriverError(f"{name}: not released ({rel.get('why')}); not starting the trainer")
    mark(f"RELEASED:{name}")
    return rel


class NoRelayRoom(DriverError):
    """The relay ledger does not admit the final now (`shared.pod.parallel_units.RelayLedger`)."""


class FinalUploadFailed(DriverError):
    """The final's upload did not verify (a timeout, a lost answer, other bytes at its prefix): its record stays
    uncertain and counted; the next try sends it again to the same prefix (`_secure_final`)."""


class FinalTooLate(DriverError):
    """The latest moment the final's copy may START (`wait_deadline`'s ``latest``) has passed: what it takes -- the
    upload and its verifying download at the floor rates, the handoff's listing read, the closeout reserve -- no
    longer fits before the session's hard deadline. Nothing is started, the relay lock free or not."""


class FinalConflict(DriverError):
    """Another final of this unit is published on the relay (or its earlier try cannot be shown absent and is
    published): a unit never holds two finals, and a published final is never deleted to make room for another."""


def wait_deadline(dur: dict, final_bytes: float, deadline: float | None, now: float) -> tuple[float, float, dict]:
    """Until when a final may WAIT (for the relay lock and for room) before its upload must start: ``final_room_wait_s``
    after ``now`` (default one hour), and never later than the session's hard deadline (``deadline``, an epoch) less
    what follows the wait -- the final's floor-rate upload and verifying download, one reading of the relay listing
    for its handoff, and the closeout reserve -- so a final that waits still finishes before the watchdog's end and
    the closeout keeps its time. Returns (the wait's end, the LATEST a try may start, its terms).

    Two bounds, two rules (review of 08e8f625, P2): past the wait's end a final waits no longer -- but with the lock
    free and room there it is sent at once while ``now`` is still before the latest start (``room_wait_s`` 0 sends
    at once); past the latest start nothing is started at all, the lock free or not (`FinalTooLate`)."""
    wait = float(dur.get("final_room_wait_s", 3600.0))
    d = {**TD.DURABILITY, **dur}
    after = (TD.transfer_seconds(float(final_bytes), d) + float(d["listing_timeout_seconds"])
             + float(d["closeout_reserve_seconds"]))
    latest = float("inf") if deadline is None else float(deadline) - after
    until = min(now + wait, latest)
    terms = {"final_room_wait_s": wait, "after_the_wait_seconds": round(after, 1),
             "rule": "min(start + final_room_wait_s, the session's hard deadline - the final's floor-rate copy - one "
                     "listing read - the closeout reserve); no copy starts after the latest start"}
    if deadline is not None:
        terms["session_deadline_epoch"] = float(deadline)
        terms["latest_start_epoch"] = round(latest, 1)
    terms["wait_until_epoch"] = round(until, 1)
    return until, latest, terms


def start_problem(clock_now: float, latest: float, what: str) -> str | None:
    """Why ``what`` may not START now (None: it may): past the latest start the work no longer fits."""
    if clock_now > latest:
        return (f"{what} would start {clock_now - latest:.0f} s after the latest start that still fits before the "
                "session's hard deadline")
    return None


def secure_final(name: str, model_dir: Path, out_dir: Path, cfg: dict, ev_unit: Path, unit_prefix: str,
                 dur: dict, row: dict, *, room_wait_s: float | None = None, sleep=time.sleep, clock=time.time,
                 formula_bytes: int | None = None, alert=None, deadline: float | None = None) -> dict:
    """Step 4 under the pod-wide relay lock (`shared.pod.parallel_units.relay_lock`: a no-op unless units share the
    pod), so a final's put and its save points' retirement never interleave with another unit's rotation. With a relay
    ledger the final is admitted against the bytes every unit holds; when it does not fit, the unit first frees its own
    copies that are not its last recoverable save point (`keep_for_final_room`), then waits OUTSIDE the lock (other
    units' rotations free bytes).

    The WAIT -- for the lock and for room together -- ends at `wait_deadline`: ``room_wait_s`` (else
    ``durability.final_room_wait_s``, default one hour) after it began, and never later than the session's hard
    ``deadline`` less the final's floor-rate copy, its handoff and the closeout reserve. The lock is polled against it
    (`relay_lock`'s ``deadline``), so the bound is a bound (review 2026-12-15, P2). Past the wait's end a free lock is
    still taken and the final sent at once -- but never after the LATEST START (`wait_deadline`), checked under the
    lock right before any byte moves, on the first try and on every retry (`FinalTooLate`; review of 08e8f625, P2):
    a free lock does not make time. The upload and its verifying download run with the lock given up, protected by the
    intent the ledger counts and its lease (`_secure_final`); the record's state change and the handoff are under it
    again. The upload, its verification and the handoff that follow have their own bounds
    (their timeouts at the floor rates, the handoff's attempts). A failed
    upload is tried again (``final_put_attempts``, ``final_put_wait_seconds`` apart, inside the same bound): the same
    bytes to the same prefix, counted once. When the bound passes: the final stays on this pod, the last recoverable
    save point on the relay, and nothing is allocated past the allowance. ``row["final_timing"]`` keeps the seconds
    spent waiting for the lock, waiting for room, uploading, verifying and handing off."""
    from shared.pod.parallel_units import RelayLockTimeout, relay_lock, released
    if room_wait_s is not None:
        dur = {**dur, "final_room_wait_s": float(room_wait_s)}
    t = TD.upkeep_terms(dur)
    t0 = clock()
    nbytes = sum(f.stat().st_size for f in Path(model_dir).iterdir() if f.is_file()) if Path(model_dir).is_dir() else 0
    until, latest, terms = wait_deadline(dur, nbytes, deadline, t0)
    #: a final already verified on the relay has only its handoff left: its own latest start (no bytes to copy)
    _, latest_handoff, _ = wait_deadline(dur, 0, deadline, t0)
    terms["latest_handoff_start_epoch"] = None if deadline is None else round(latest_handoff, 1)
    timing = row.setdefault("final_timing", {})
    timing.update(terms=terms, lock_wait_seconds=0.0, room_wait_seconds=0.0, upload_tries=0)
    waits, tries = [], 0
    while True:
        lk: dict = {}
        try:
            with relay_lock(timing=lk, deadline=until, clock=clock) as hold:
                timing["lock_wait_seconds"] = round(timing["lock_wait_seconds"] + float(lk.get("waited_seconds", 0)), 1)
                got = _secure_final(name, model_dir, out_dir, cfg, ev_unit, unit_prefix, dur, row,
                                    formula_bytes=formula_bytes, alert=alert, clock=clock,
                                    start_by=(latest, latest_handoff), unlocked=released(hold))
        except FinalTooLate as exc:
            timing["too_late"] = {"utc": utc(), "why": str(exc)[:300], "clock": round(clock(), 1)}
            if alert is not None:
                alert(f"RELAY_NO_TIME_FOR_FINAL:{name}")
            raise DriverError(f"{name}: {exc} ({terms}); the final stays on this pod and the last recoverable save "
                              "point on the relay") from exc
        except RelayLockTimeout as exc:
            timing["lock_wait_seconds"] = round(timing["lock_wait_seconds"] + float(lk.get("waited_seconds", 0)), 1)
            if alert is not None:
                alert(f"RELAY_NO_ROOM_FOR_FINAL:{name}")
            raise DriverError(f"{name}: the relay lock was not free before the final's wait bound ({terms}): the final "
                              "stays on this pod and the last recoverable save point on the relay") from exc
        except NoRelayRoom as exc:
            waits.append({"utc": utc(), "why": str(exc)[:400]})
            row["final_room_waits"] = waits
            if clock() >= until:
                if alert is not None:
                    alert(f"RELAY_NO_ROOM_FOR_FINAL:{name}")
                raise DriverError(f"{name}: no relay room for the final within its wait bound ({terms}; {exc}); the "
                                  "final stays on this pod and the last recoverable save point on the relay") from exc
            pause = max(0.0, min(120.0, max(1.0, float(dur.get("final_room_wait_s", 3600.0)) / 30), until - clock()))
            t1 = clock()
            sleep(pause)
            timing["room_wait_seconds"] = round(timing["room_wait_seconds"] + (clock() - t1), 1)
            continue
        except FinalUploadFailed as exc:
            tries += 1
            timing["upload_tries"] = tries
            row.setdefault("final_upload_failures", []).append({"utc": utc(), "why": str(exc)[:400]})
            if tries >= int(t["final_put_attempts"]) or clock() + float(t["final_put_wait_seconds"]) >= latest:
                raise DriverError(f"{name}: the final's upload did not verify in {tries} tries ({exc}); its record "
                                  "stays uncertain and counted, the last recoverable save point stays on the relay")
            sleep(float(t["final_put_wait_seconds"]))
            #: the next try's wait for the lock: its own bound, inside the session's
            until = min(clock() + float(dur.get("final_room_wait_s", 3600.0)), latest)
            continue
        if lk:
            row["final_relay_lock"] = lk
        return got


def final_room(name: str, ev_unit: Path, nbytes: int, row: dict, *, formula_bytes: int | None = None,
               alert=None, key: str | None = None, d: dict | None = None) -> None:
    """Under the relay lock, before the final's put: admitted by the relay ledger (when the session has one) for what
    it adds (``key``: an uncertain earlier try of the same final is credited, `RelayLedger.admit`), after this unit's
    own superseded or unpublished save points are removed if needed; else `NoRelayRoom`. A final above the ledger's
    bound for it (``formula_bytes`` + the per-object allowance) is reported (``alert``)."""
    from shared.pod.parallel_units import ledger_from_env
    ledger = ledger_from_env()
    if ledger is None:
        return
    if formula_bytes is not None and nbytes > ledger.bound(formula_bytes):
        row["final_above_bound"] = {"bytes": nbytes, "bound": ledger.bound(formula_bytes)}
        if alert is not None:
            alert(f"RELAY_OBJECT_ABOVE_BOUND:{name}:final")
    v = ledger.admit(nbytes, who=name, what="final", key=key)
    if not v["fits"]:
        row["final_room_made"] = TD.keep_for_final_room(ev_unit, name, d)
        v = ledger.admit(nbytes, who=name, what="final (after its own superseded save points were removed)", key=key)
    row["final_ledger"] = {k: v[k] for k in ("utc", "bytes", "asked_bytes", "added_bytes", "after_bytes",
                                             "capacity_bytes", "fits")}
    if not v["fits"]:
        raise NoRelayRoom(f"{v['added_bytes']} + {v['asked_bytes']} bytes > the allowance {v['capacity_bytes']}")


def _secure_final(name: str, model_dir: Path, out_dir: Path, cfg: dict, ev_unit: Path, unit_prefix: str,
                  dur: dict, row: dict, *, formula_bytes: int | None = None, alert=None, clock=time.time,
                  start_by: tuple[float, float] = (float("inf"), float("inf")), unlocked=None) -> dict:
    """Step 4: the final weights on the relay with the trainer's completion record, re-hashed and published. The
    upload's identity (every file's sha256) is recorded before any byte moves; an earlier try of OTHER bytes (another
    prefix) is confirmed absent before this one is sent, and a try of the same bytes is sent again to the same prefix
    (files already there are not sent again) and counted once -- or, when every byte of it reached the relay and only
    its verifying download did not finish (`TD.can_verify_again`), only verified again: nothing sent, nothing asked of
    the ledger. ``start_by`` = (the latest an upload may start, the latest a handoff alone may start): past it nothing
    starts (`FinalTooLate`), and no copy runs past the first + its floor-rate time. Another final PUBLISHED for this
    unit is never deleted to make room: `FinalConflict`. Called under the relay lock; ``unlocked`` (the holder's
    `parallel_units.LockHold.released`) gives it up for the copy itself, the intent's reservation and lease
    (`TD.lease_open`) recorded first."""
    from shared.pod.parallel_units import identity, object_key, object_state
    from stages.teacher_modes import a1_units as AU
    from stages.teacher_parent_initialization import relay as R
    latest_upload, latest_handoff = start_by
    steps = int(cfg["schedule"]["total_steps"])
    try:
        done, _ = AU.completion(out_dir, config=cfg, steps=steps)
    except AU.CompletionError as exc:
        raise DriverError(f"{name}: {exc}") from exc
    sha = R.sha256_file(model_dir / "model.safetensors")
    row["completion_record"], row["final_model_safetensors_sha256"] = done.name, sha
    fin = ev_unit / "final.json"
    prev = read_json(fin) if fin.is_file() else {}
    if prev.get("verified") and prev["files_sha256"].get("model.safetensors") != sha:
        raise DriverError(f"{name}: a verified final {prev['files_sha256']['model.safetensors'][:12]} exists and this "
                          f"pod holds other final weights {sha[:12]}; a unit never holds two finals")
    if not prev.get("verified"):
        late = start_problem(clock(), latest_upload, "the final's upload")
        if late:
            raise FinalTooLate(late)
        row["removals_before_final"] = TD.retry_pending_removals(ev_unit, name)     #: room first, then the upload
        files = {n: str(model_dir / n) for n in AU.FINAL_FILES if (model_dir / n).is_file()}
        files[done.name] = str(done)        #: the training's completion travels with its weights
        nbytes = sum(Path(f).stat().st_size for f in files.values())
        prefix = f"{unit_prefix}/final/{sha[:16]}"
        want = {k: (sha if k == "model.safetensors" else R.sha256_file(Path(v))) for k, v in files.items()}
        ident = identity({"files_sha256": want})
        if prev and TD.uncertain(prev) and (prev.get("prefix") != prefix or identity(prev) != ident):
            #: an earlier final of other bytes may be on the relay: confirmed absent before these are sent -- unless
            #: the relay PUBLISHES it, which is never deleted for another final
            st = TD.reconcile(prev, d=dur, scratch=out_dir, recover=False,
                              message=f"{name}: an earlier try of other final bytes cleaned")
            write_json(fin, prev)
            row.setdefault("final_reconciled", []).append(st)
            if st["outcome"] == "adopted" or st.get("protected"):
                if alert is not None:
                    alert(f"RELAY_IDENTITY_CONFLICT:{name}:final")
                raise FinalConflict(f"{name}: another final of this unit is published at {prev.get('prefix')} "
                                    f"({st.get('outcome')}); this pod's final {sha[:12]} is not sent and nothing is "
                                    "deleted -- a unit never holds two finals")
            if st["outcome"] != "removed":
                raise NoRelayRoom(f"an earlier final's bytes at {prev.get('prefix')} are not confirmed absent "
                                  f"({st.get('state')}: {st.get('why') or st.get('outcome')})")
        again = bool(prev) and prev.get("prefix") == prefix and identity(prev) == ident and TD.can_verify_again(prev)
        if not again:
            final_room(name, ev_unit, nbytes, row, formula_bytes=formula_bytes, alert=alert, d=dur,
                       key=object_key(ev_unit, "final", prefix, ident))
        late = start_problem(clock(), latest_upload, "the final's upload")
        if late:
            raise FinalTooLate(late)
        end_by = None if latest_upload == float("inf") else latest_upload + TD.transfer_seconds(nbytes, dur)
        lease = TD.lease_open(out_dir, row.get("attempt"), "final")
        if again:
            #: every byte is on the relay, counted under its key since its intent: verified again, in place
            intent = {**{k: v for k, v in prev.items() if k != "lease"}, "state": "verifying", "lease": lease}
        else:
            earlier = TD.flat_tries([prev]) if prev else []
            intent = {"state": "uploading", "planned_bytes": nbytes, "prefix": prefix, "relay": R._repo(None),
                      "files_sha256": want, "bytes": {k: Path(v).stat().st_size for k, v in files.items()},
                      "intent_utc": utc(), "intent_epoch": time.time(), "lease": lease,
                      **({"earlier_tries": earlier} if earlier else {})}
        write_json(fin, intent)              #: an upload that ends with its process stays counted
        try:
            #: the long part with the relay lock given up: the copy's floor-rate bound, a stalled verifying download
            #: restarted without a second upload (`TD.secure_copy`)
            with (unlocked or contextlib.nullcontext)():
                res = TD.secure_copy(None if again else {k: Path(v) for k, v in files.items()}, prefix, want,
                                     nbytes=nbytes, d=dur, scratch=out_dir, message=f"{name}: final weights",
                                     relay=intent.get("relay"), lease=lease, end_by=end_by,
                                     prior_failures=TD.verify_failures(prev) if again else 0)
            now = read_json(fin) if fin.is_file() else {}
            if (now.get("lease") or {}).get("token") != lease["token"]:
                row["final_record_changed_in_flight"] = {"utc": utc(), "found": {k: now.get(k) for k in (
                    "prefix", "state", "verified")}}
            base = {k: v for k, v in intent.items() if k != "lease"}
            if again:
                prev = {**base, "verify_tries": list(base.get("verify_tries") or []) + list(res.get("verify_tries") or [])}
                if res.get("verified"):
                    prev.update(verified=True, downloaded_sha256=res.get("downloaded_sha256"), utc=utc(),
                                verified_again={"utc": utc(), "rule": "every byte uploaded before; downloaded again and "
                                                                      "re-hashed (nothing sent again, nothing asked of "
                                                                      "the ledger)"})
                    prev.pop("error", None)
            else:
                #: a failed put keeps its identity, planned bytes and prefix: what it may have left stays counted
                prev = {**base, **{k: v for k, v in res.items() if k not in ("files_sha256", "bytes", "outcome")},
                        "ended_utc": utc(), "ended_epoch": time.time()}
            prev["state"] = "verified" if prev.get("verified") else object_state(prev)
            write_json(fin, prev)
        finally:
            TD.lease_close(lease)
        timing = row.setdefault("final_timing", {})
        timing["upload_seconds"] = res.get("upload_seconds")
        timing["verify_seconds"] = res.get("verify_seconds")
        if res.get("foreign"):
            try:
                foreign_final(name, prev, prefix, dur, alert=alert)
            finally:
                write_json(fin, prev)
            raise FinalUploadFailed(f"other bytes at {prefix} (cleaned: "
                                    f"{(prev.get('prefix_cleaned') or {}).get('verified_absent')})")
        if prev["state"] == "refused":
            raise NoRelayRoom(f"the relay refused the final's bytes: {prev.get('refused')}")
        if not prev.get("verified"):
            if alert is not None:
                alert(f"RELAY_UPLOAD_UNCERTAIN:{name}:final")
            raise FinalUploadFailed(f"the final weights' relay copy did not verify: {str(res)[:400]}")
    elif not (prev.get("handoff") or {}).get("verified"):
        late = start_problem(clock(), latest_handoff, "the final's handoff")
        if late:
            raise FinalTooLate(late)
    t1 = time.time()
    publish(name, prev, out_dir, ev_unit, unit_prefix, dur, row)
    row.setdefault("final_timing", {})["handoff_seconds"] = round(time.time() - t1, 1)
    return prev


def foreign_final(name: str, rec: dict, prefix: str, dur: dict, *, alert=None) -> dict:
    """Other bytes at the final's prefix that no record of this evidence names (`relay.put` refused them). A CONFLICT,
    never by itself a licence to delete (review of 08e8f625, P1-A2): a prefix that PUBLISHES a record (another
    attempt's final) is never touched -- `FinalConflict` stops the unit, its final stays on this pod; an unreadable
    one is left (`FinalUploadFailed` tries again later); bytes nothing publishes (an upload that never handed off,
    found by no takeover) are cleaned and confirmed absent (`relay.remove` ``whole_prefix``, itself refusing a
    published prefix), then the final is sent again."""
    from stages.teacher_parent_initialization import relay as R
    seen = R.run_online("probe", {"prefix": prefix, "expected": rec.get("files_sha256") or {},
                                  "sizes": rec.get("bytes"), "relay": rec.get("relay")},
                        timeout_s=float(dur.get("listing_timeout_seconds", 600)))
    out = {"utc": utc(), "state": seen.get("state") if seen.get("readable") else "unreadable"}
    rec.setdefault("foreign_at_prefix", []).append(out)
    if not seen.get("readable"):
        out.update(outcome="kept", why="the prefix could not be read: nothing deleted")
        if alert is not None:
            alert(f"RELAY_STATE_UNKNOWN:{name}:final")
        return out
    if seen.get("pointer_record") is not None or seen.get("pointer"):
        out.update(outcome="kept", published=R.published(seen.get("pointer_record")),
                   why="another final is published at this prefix: never deleted, never written over")
        if alert is not None:
            alert(f"RELAY_IDENTITY_CONFLICT:{name}:final")
        raise FinalConflict(f"{name}: another final is published at {prefix} "
                            f"({R.published(seen.get('pointer_record'))}); this pod's final is not sent and nothing "
                            "is deleted")
    rm = R.run_online("remove", {"record": {"relay": rec["relay"], "prefix": prefix, "files_sha256": {}},
                                 "message": f"{name}: unrecorded, unpublished bytes at the final's prefix cleaned",
                                 "whole_prefix": True}, timeout_s=3600)
    rec["prefix_cleaned"] = {k: rm.get(k) for k in ("verified_absent", "removed_paths", "freed_bytes", "error",
                                                    "refused", "utc")}
    out.update(outcome="removed" if rm.get("verified_absent") else "kept", remove=rec["prefix_cleaned"])
    return out


def publish(name: str, rec: dict, scratch: Path, ev_unit: Path, unit_prefix: str, dur: dict, row: dict) -> None:
    """The final's record published where a replacement attempt reads it (only the pointer is retried, the weights
    are never sent again); the save points retired only once it is. Called under the relay lock."""
    if not (rec.get("handoff") or {}).get("verified"):
        rec["handoff"] = TD.hand_off_with_retries(rec, scratch, f"{unit_prefix}/final", f"{name}: final weights",
                                                  newest=False, d=dur)
        write_json(ev_unit / "final.json", rec)
    if rec["handoff"]["verified"]:
        TD.retire_save_points(ev_unit, name, dur)
        row.pop("save_points_kept", None)
    else:
        row["save_points_kept"] = rec["handoff"].get("why")
    row["final_relay"] = {k: rec.get(k) for k in ("relay", "prefix", "verified")}


def relay_upkeep(name: str, out_dir: Path, ev_unit: Path, unit_prefix: str, dur: dict, row: dict, alert=None) -> dict:
    """One pass of a trained unit's relay upkeep (under the relay lock, `TD.RelayKeeper`): the final's handoff
    retried while it is not published, then the save points it supersedes removed on the bounded cadence
    (`TD.retry_pending_removals`) and every uncertain save point cleaned."""
    fin = ev_unit / "final.json"
    rec = read_json(fin) if fin.is_file() else {}
    out = {"utc": utc()}
    if rec.get("verified") and not (rec.get("handoff") or {}).get("verified"):
        publish(name, rec, out_dir, ev_unit, unit_prefix, dur, row)
        out["published"] = bool((rec.get("handoff") or {}).get("verified"))
    out["removals"] = TD.retry_pending_removals(ev_unit, name, d=dur,
                                                alert=None if alert is None else (lambda m, _d: alert(m)))
    if TD.final_is_published(ev_unit):
        out["uncertain"] = TD.reconcile_save_points(ev_unit, name, Path(out_dir), dur, recover=False)
        #: a save point adopted just now (published at its prefix by an earlier attempt) is superseded by the final
        #: like the rest: removed once here, then retried on the bounded cadence like any pending removal
        p = Path(ev_unit) / "savepoints.json"
        recs = read_json(p) if p.is_file() else []
        out["adopted_removed"] = []
        for r in recs:
            if r.get("verified") and not TD.retired(r) and "removed" not in r:
                TD.remove_now(r, f"{name}: {r['tag']} superseded by the published final")
                write_json(p, recs)
                out["adopted_removed"].append(r["tag"])
    return out


def takeover_removals(ev_unit: Path, name: str, dur: dict) -> dict:
    """The pending removals a takeover retries before anything else (review of 649a0034): only of save points a LATER
    save point supersedes, and only once that save point -- the evidence's latest durable one -- is checked whole on
    the relay (`TD.published_check`, read only when a removal is pending). Never under the evidence's final: its
    handoff is history until `TD.final_record` checks it (step 1); the save points it supersedes are retired after
    that (`publish`, `relay_upkeep`). A superseding save point the relay does not hold whole defers every removal: the
    restore marks it and keeps the earlier one (`TD.restore_savepoint`)."""
    p = Path(ev_unit) / "savepoints.json"
    recs = read_json(p) if p.is_file() else []
    pending = [r for r in recs if r.get("verified") and not TD.retired(r) and "removed" in r]
    top = max((r for r in recs if r.get("verified") and not TD.retired(r) and not TD.relay_incomplete(r)
               and (r.get("handoff") or {}).get("verified")), key=lambda r: int(r.get("step", -1)), default=None)
    if pending and top is not None and any(int(r.get("step", -1)) < int(top["step"]) for r in pending):
        chk = TD.published_check(top, dur)
        if not chk["ok"]:
            return {"deferred": f"the latest durable save point {top['tag']} is not held whole on the relay",
                    "check": {k: chk.get(k) for k in ("readable", "state", "missing", "mismatched")}, "utc": utc()}
    return TD.retry_pending_removals(ev_unit, name, final_handed_off=False)


def reconcile_final_at_takeover(name: str, model_dir: Path | None, out_dir: Path, ev_unit: Path, dur: dict,
                                unit_prefix: str | None = None, *, sleep=None) -> dict | None:
    """A takeover finding an UNCERTAIN final record (an upload this evidence last saw in flight). The relay's newer
    durable facts come first (review of 08e8f625, P1-A1): the final the relay PUBLISHES for this unit (its listing
    under ``<unit_prefix>/final``) is this unit's final -- adopted as it is, nothing verified again, nothing deleted --
    whatever this evidence's copy (pulled before the handoff) says; an earlier try of OTHER bytes is then settled on
    its own (cleaned unless published). An unreadable listing decides nothing (``kept``; the unit then stops at
    `TD.final_record`). Only with nothing published:

    * this pod holds those bytes -- nothing here: `secure_final` sends them again to the same prefix;
    * else what the relay holds is settled (`TD.reconcile`, ``recover``): complete -- verified by download and adopted
      (it still hands off: `publish`); published meanwhile -- adopted; not there or partial -- cleaned and confirmed
      absent, and the unit trains or resumes as if no final existed. A verifying download that does not finish, a
      reading that fails, a commit that may still land: KEPT, tried again up to ``final_put_attempts`` times
      (``upload_retry_seconds`` apart, or the rest of the settle window). Still open after that: the caller stops the
      unit -- it never trains over a final whose state is unknown."""
    from shared.pod.parallel_units import identity
    from stages.teacher_parent_initialization import relay as R
    fin = ev_unit / "final.json"
    rec = read_json(fin) if fin.is_file() else None
    if not rec or not TD.uncertain(rec) or not rec.get("prefix"):
        return None
    t = TD.upkeep_terms(dur)
    if unit_prefix:
        try:
            pubs = TD.published_finals(unit_prefix, dur)
        except TD.ListingUnreadable as exc:
            return {"state": "unreadable", "outcome": "kept", "why": f"the relay listing of finals: {exc}"}
        if pubs["unreadable"]:
            return {"state": "unreadable", "outcome": "kept",
                    "why": f"a published final's files could not be read: {[x['prefix'] for x in pubs['unreadable']]}"}
        there = pubs["complete"]                #: every file there with its recorded bytes (`TD.published_check`)
        if len(there) > 1:
            raise DriverError(f"{name}: the relay lists {len(there)} final weights: {[r['prefix'] for r in there]}")
        if not there and pubs["incomplete"]:
            #: a published final the relay does not hold whole: neither adopted nor cleaned here -- `run_unit` repairs it
            #: from bytes this pod holds, or recovers from a legal checkpoint, or stops (`settle_incomplete_final`)
            return {"state": "published_incomplete", "outcome": "deferred",
                    "incomplete": [{k: x.get(k) for k in ("prefix", "state", "missing", "mismatched")}
                                   for x in pubs["incomplete"]]}
        if there:
            pub = there[0]
            other = identity(pub) != identity(rec) or pub.get("prefix") != rec.get("prefix")
            step = None
            if other:
                #: this evidence's try was of other bytes: settled on its own, never by deleting the published one
                step = TD.reconcile(rec, d=dur, scratch=out_dir, recover=False,
                                    message=f"{name}: an uncertain final of other bytes than the published one cleaned")
            new = {**pub, "earlier_tries": TD.flat_tries([rec]), "found": "published (listed under its prefix)",
                   "handoff": {"verified": True, "why": None, "utc": utc(), "found": f"listed under {unit_prefix}/final"}}
            write_json(fin, new)
            return {"state": "published", "outcome": "adopted", "prefix": pub.get("prefix"),
                    "other_bytes_settled": step,
                    "why": "the relay publishes this unit's final: a newer durable fact than this evidence's copy"}
    if model_dir is not None and (Path(model_dir) / "model.safetensors").is_file() and \
            R.sha256_file(Path(model_dir) / "model.safetensors") == (rec.get("files_sha256") or {}).get("model.safetensors"):
        return {"state": "on_this_pod", "outcome": "kept", "why": "secure_final sends the same bytes again"}
    tries = []
    for k in range(max(1, int(t["final_put_attempts"]))):
        st = TD.reconcile(rec, d=dur, scratch=out_dir, recover=True, message=f"{name}: an uncertain final cleaned at "
                                                                             "a takeover")
        write_json(fin, rec)
        tries.append({x: st.get(x) for x in ("utc", "state", "outcome", "why", "protected")})
        if st["outcome"] != "kept" or st.get("protected") or k + 1 >= int(t["final_put_attempts"]):
            break
        (sleep or TD._sleep)(float(st.get("settle_left_s") or t["upload_retry_seconds"]))
    return {**st, "tries": tries}


def local_final_files(out_dir: Path, ev_unit: Path, cfg: dict) -> dict[str, list[Path]]:
    """Every file this pod and its evidence hold that a final carries, by name: the final model directory's files
    (when the trainer finished here) and the trainer's completion records (the pod's and the evidence's copy)."""
    from stages.teacher_modes import a1_units as AU
    out: dict[str, list[Path]] = {}
    steps = int(cfg["schedule"]["total_steps"])
    model = Path(out_dir) / "checkpoints" / f"step_{steps:06d}" / "model"
    for n in AU.FINAL_FILES:
        if (model / n).is_file():
            out.setdefault(n, []).append(model / n)
    for d in (Path(out_dir), Path(ev_unit) / "train"):
        for q in AU.completion_records(d):
            out.setdefault(q.name, []).append(q)
    return out


def _repair_final(name: str, rec: dict, have: dict[str, str], out_dir: Path, ev_unit: Path, dur: dict,
                  row: dict) -> dict:
    """The missing files of a published final sent to its own prefix -- only those, each with the bytes the record
    names (``expected``), never over another file -- admitted by the ledger for what they add, then the whole final
    checked against the relay (`TD.published_check`). Called under the relay lock. Under the lock the final is read
    again first: the files to send must be exactly the ones still missing, with no other bytes at its paths and
    nothing else under its prefix -- so the put writes only absent paths, and a path that holds bytes is never
    written over (review of 649a0034). The ledger is asked for every byte sent, never credited with the record's own
    size: a missing file was never stored, whatever the evidence claimed (`parallel_units.physical`)."""
    from stages.teacher_parent_initialization import relay as R
    pre = TD.published_check(rec, dur)
    if not pre["readable"] or set(pre["missing"]) != set(have) or pre["mismatched"] or pre["extra_paths"]:
        return {"ok": False, "check_before": pre,
                "why": "the final's files are not the ones this repair would send (read again under the lock)"}
    nbytes = sum(Path(v).stat().st_size for v in have.values())
    try:
        final_room(name, ev_unit, nbytes, row, d=dur)
    except NoRelayRoom as exc:
        return {"ok": False, "why": f"no relay room for the missing files: {exc}"}
    res = R.run_online("put", {"files": have, "prefix": rec["prefix"], "scratch": str(out_dir),
                               "message": f"{name}: the published final's missing files restored",
                               "expected": {k: rec["files_sha256"][k] for k in have}},
                       timeout_s=TD.transfer_seconds(nbytes, dur) + 600)
    chk = TD.published_check(rec, dur)
    out = {"put": {k: res.get(k) for k in ("verified", "uploaded", "error", "refused", "foreign", "utc")},
           "check": chk, "ok": bool(res.get("verified")) and not res.get("foreign") and chk["ok"]}
    if out["ok"]:
        fin = ev_unit / "final.json"
        prev = read_json(fin) if fin.is_file() else None
        rec = {k: v for k, v in rec.items() if k != "relay_incomplete"}
        new = {**rec, "repaired": {"utc": utc(), "files": sorted(have), "rule": "the published final's missing files "
                                   "sent from this pod's bytes (each with its recorded sha256), the whole final then "
                                   "checked on the relay"},
               "handoff": {"verified": True, "why": None, "utc": utc(), "found": "published at its prefix, repaired"},
               **({"earlier_tries": TD.flat_tries([prev])} if prev else {})}
        write_json(fin, new)
        out["hit"] = (new, "relay listing (repaired)")
    return out


def settle_incomplete_final(name: str, exc, out_dir: Path, cfg: dict, ev_unit: Path, unit_prefix: str, dur: dict,
                            row: dict, mark, deadline: float | None):
    """A final the relay publishes but does not hold whole (`TD.FinalIncomplete`; review of a77acf57, P1), in order:

    1. REPAIR the existing final -- one published final, only files missing (no other bytes at its paths), each missing
       file held here with its recorded sha256 (the final model directory, the completion record in the pod or the
       evidence): sent, checked, adopted -> the unit evaluates it;
    2. other bytes at a published final's paths: an identity conflict -- the unit stops, nothing deleted;
    3. RECOVER FROM A LEGAL CHECKPOINT -- the latest save point the evidence or the relay holds whole, restored and
       re-hashed (`TD.restore_savepoint`): the unit trains the remaining steps from it, and the record says so
       (``row["final_incomplete"]``, ``RELAY_FINAL_INCOMPLETE``); the incomplete final is left on the relay, never
       deleted, and an evidence ``final.json`` naming it is set aside beside it (``final_incomplete_<utc>.json``, which
       the relay ledger keeps counting: `parallel_units.occupancy`);
    4. nothing restorable or readable: the unit STOPS -- never trained from step 0 over a published final.

    A final the EVIDENCE holds as verified (``source`` ``evidence``: `TD.final_record` checked it at the takeover) is
    first marked ``relay_incomplete`` with what the relay lacks (`TD.note_relay_incomplete`): from then on it retires no
    save point (`TD.final_is_published`), and the ledger no longer counts the files the relay never held -- its
    baseline included (review of 649a0034).

    Returns the final's hit (1) or None (3)."""
    from shared.pod.parallel_units import identity
    from stages.teacher_parent_initialization import relay as R
    found = exc.found
    fin = ev_unit / "final.json"
    for x in found:
        if x.get("source") == "evidence" and x.get("readable") and fin.is_file():
            rec_ev = read_json(fin)
            if identity(rec_ev) == identity(x["record"]):
                rec_ev["relay_incomplete"] = TD.incomplete_note(x, "final_record at the takeover")
                TD.note_relay_incomplete(ev_unit, lambda: write_json(fin, rec_ev),
                                         f"{name}: the evidence's verified final is not held whole on the relay")
                x["record"] = rec_ev
    info = row["final_incomplete"] = {
        "utc": utc(), "found": [{**{k: x.get(k) for k in ("prefix", "state", "missing", "mismatched", "extra_paths")},
                                 "attempt": x["record"].get("attempt"), "source": x.get("source") or "relay listing"}
                                for x in found]}
    mark(f"RELAY_FINAL_INCOMPLETE:{name}")
    one = found[0] if len(found) == 1 else None
    if one is not None and one.get("missing") and not one.get("mismatched") and not one.get("extra_paths") \
            and one["record"].get("verified"):
        rec, local = one["record"], local_final_files(out_dir, ev_unit, cfg)
        have = {}
        for k in one["missing"]:
            want = rec["files_sha256"][k]
            have.update({k: str(q) for q in local.get(k, []) if k not in have and R.sha256_file(q) == want})
        info["missing_held_here"] = sorted(have)
        if set(have) == set(one["missing"]):
            got = locked(lambda: _repair_final(name, rec, have, out_dir, ev_unit, dur, row), dur, deadline)
            info["repair"] = {k: v for k, v in (got or {}).items() if k != "hit"}
            if (got or {}).get("ok"):
                info["outcome"] = "repaired"
                return got["hit"]
    if any(x.get("mismatched") or x.get("extra_paths") for x in found):
        mark(f"RELAY_IDENTITY_CONFLICT:{name}:final")
        info["outcome"] = "stopped: other bytes at a published final's paths"
        raise DriverError(f"{name}: other bytes at a published final's paths ({info['found']}): an identity conflict; "
                          "the unit stops, nothing deleted")
    try:
        got = TD.restore_savepoint(ev_unit, out_dir, unit_prefix, dur)
    except TD.DriverError as e:            #: unreadable, a published checkpoint not held whole, or one that did not restore
        info["outcome"] = f"stopped: no checkpoint restored ({str(e)[:200]})"
        raise DriverError(f"{name}: the published final is incomplete and not repairable here, and no checkpoint "
                          f"restored ({e}); the unit stops, nothing deleted, nothing trained") from e
    if not got:
        info["outcome"] = "stopped: no legal checkpoint"
        raise DriverError(f"{name}: the published final is incomplete and not repairable from this pod's bytes, and no "
                          "legal checkpoint exists to recover from; the unit stops -- never trained from step 0 over a "
                          "published final, nothing deleted")
    if fin.is_file():
        aside = ev_unit / f"final_incomplete_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
        os.replace(fin, aside)
        info["evidence_final_set_aside"] = aside.name
    info.update(outcome="recovered from a legal checkpoint: the remaining steps are trained from it",
                recovered_from_checkpoint=got)
    row["restored_savepoint"] = got
    return None


def final_identity(name: str, out: Path, ev_unit: Path, plan: dict, row: dict) -> None:
    """Step 1's check: the final found is THIS unit's (`completion.final_identity_problems`: arm, seed, relay path,
    the completion record archived with it). A record the evidence lacks is fetched from the final's own relay copy
    and re-hashed first; any remaining problem stops the unit -- a final of another seed is never adopted, and never
    silently replaced by a retrain."""
    from stages.single_operator_budget import completion as CP
    from stages.teacher_parent_initialization import relay as R
    rec = read_json(ev_unit / "final.json")
    bad = CP.final_identity_problems(out, name, plan=plan)
    names = [k for k in rec.get("files_sha256", {}) if k.startswith("run_completion")]
    if bad and len(names) == 1 and not (ev_unit / "train" / names[0]).is_file():
        got = R.run_online("get", {"record": rec, "dest": str(ev_unit / "train"), "only": names}, timeout_s=600)
        row["completion_record_fetched"] = {k: got.get(k) for k in ("verified", "from", "error")}
        bad = CP.final_identity_problems(out, name, plan=plan)
    row["final_identity"] = {"problems": bad, "checked_utc": utc()}
    if bad:
        raise DriverError(f"{name}: the final found is not this unit's: {bad}")


def run_unit(u: dict, *, out: Path, record: dict, dur: dict, prefix_root: str, snap: Path, a, attempt: str,
             mark, save, plan: dict | None = None, stage_init=None, start_gate=None, barrier=None,
             final_check=None) -> None:
    from stages.single_operator_budget import completion as CP
    name, cfg, arm, seed = u["unit"], u["config"], u["arm"], int(u["seed"])
    if CP.unit_name(arm, seed) != name:
        raise DriverError(f"{name} is not the unit of arm {arm} and seed {seed}")
    target, modes = CP.train_target(arm, seed), modes_of(u)
    row = record["units"].setdefault(name, {})
    ev_unit, out_dir = out / name, Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ev_unit.mkdir(parents=True, exist_ok=True)
    steps = int(cfg["schedule"]["total_steps"])
    unit_prefix = f"{prefix_root}/{arm}/{name}"
    deadline = session_deadline_epoch(a)
    #: a removal that failed in an earlier attempt is retried first (only of a save point a LATER SAVE POINT the relay
    #: holds whole supersedes: `takeover_removals`), and an uncertain final settled; under the relay lock, waited for
    #: no longer than a final would wait. Removals under the final wait until it is checked (step 1)
    row["pending_removals_at_takeover"] = locked(lambda: takeover_removals(ev_unit, name, dur), dur, deadline)
    row["final_at_takeover"] = locked(lambda: reconcile_final_at_takeover(name, final_here(out_dir, cfg, steps),
                                                                          out_dir, ev_unit, dur, unit_prefix),
                                      dur, deadline)
    fin_now = read_json(ev_unit / "final.json") if (ev_unit / "final.json").is_file() else None
    deferred = (row.get("final_at_takeover") or {}).get("state") == "published_incomplete"
    if fin_now and TD.uncertain(fin_now) and final_here(out_dir, cfg, steps) is None and not deferred:
        #: a final may be on the relay and its state is not known (unreadable, a verification that never finished, a
        #: published conflict): nothing is trained over it and nothing deleted (review of 08e8f625, P1-A1)
        mark(f"RELAY_STATE_UNKNOWN:{name}:final")
        save()
        raise DriverError(f"{name}: the final this evidence saw in flight is not settled on the relay "
                          f"({row['final_at_takeover']}); the unit stops -- never retrained over a final that may "
                          "exist, nothing deleted")
    # 1. the final weights, wherever they were made durable -- and only if they are THIS unit's; a final the relay
    #    publishes but does not hold whole is repaired from this pod's bytes, else recovered from a legal checkpoint,
    #    else the unit stops (never "no final", never a silent retrain)
    try:
        hit = TD.final_record(ev_unit, unit_prefix, dur)
    except TD.FinalIncomplete as exc:
        hit = settle_incomplete_final(name, exc, out_dir, cfg, ev_unit, unit_prefix, dur, row, mark, deadline)
        save()
    if hit is not None and hit[1] != "evidence":
        rec = {**hit[0], "handoff": {"verified": True, "why": None, "utc": utc(),
                                     "found": f"listed under {unit_prefix}/final"}}
        write_json(ev_unit / "final.json", rec)
    if hit is not None:
        final_identity(name, out, ev_unit, plan, row)
    # 2. done only on the files, against this seed's final
    sets = {m: CP.check(CP.ev_dir(out, target, m), target, m, out, label=CP.label_of(target)) for m in modes}
    row["at_start"] = {"final": None if hit is None else hit[1], "final_problems": CP.final_problems(out, name,
                                                                                                    plan=plan),
                       "sets": {m: {"complete": v["complete"], "problems": v["problems"]} for m, v in sets.items()}}
    save()
    if not row["at_start"]["final_problems"] and all(v["complete"] for v in sets.values()):
        for m, v in sets.items():
            CP.write(CP.ev_dir(out, target, m), v)
        row["state_at_start"] = "done"
        if barrier is not None:
            row["start_barrier"] = barrier.skip(name, "the unit is done (its final and every set)")
        save()
        mark(f"UNIT_DONE:{name}")
        return
    # 3-4. the final weights: secured if they exist, trained only if they exist nowhere
    if hit is None:
        model = final_here(out_dir, cfg, steps)
        row["state_at_start"] = "final_on_pod" if model is not None else "train"
        if model is not None and barrier is not None:
            row["start_barrier"] = barrier.skip(name, "its final weights are on this pod (nothing to train)")
        save()
        if model is None:
            model = train_unit(u, row, ev_unit, out_dir, unit_prefix, dur, a, snap, mark, save, stage_init,
                               env=trainer_env(plan), start_gate=start_gate, barrier=barrier)
        if final_check is not None:
            #: optional (a study's own check of the final's saved config against what the unit was loaded with):
            #: refused before the final is made durable or evaluated
            bad = final_check(u, model)
            row["final_check"] = {"problems": bad}
            if bad:
                save()
                raise DriverError(f"{name}: the final is not the unit's run configuration: {bad}")
        secure_final(name, model, out_dir, cfg, ev_unit, unit_prefix, dur, row,
                     formula_bytes=(u.get("bytes") or {}).get("final"), alert=mark, deadline=deadline)
    else:
        row["state_at_start"] = "final_durable"
        if barrier is not None:
            row["start_barrier"] = barrier.skip(name, "its final is durable (nothing to train)")
        row["publish_at_start"] = locked(lambda: publish(name, read_json(ev_unit / "final.json"), out_dir, ev_unit,
                                                         unit_prefix, dur, row), dur, deadline)
    save()
    mark(f"FINAL_DURABLE:{name}")
    want = read_json(ev_unit / "final.json")["files_sha256"]["model.safetensors"]
    #: while the unit evaluates (hours), its relay upkeep goes on: the final's handoff if it failed, the removal of
    #: the save points it supersedes, uncertain save points cleaned -- bounded and recorded, so the units beside it
    #: never wait for the end of these evaluations to get their bytes back (review 2026-12-15, P1-2)
    kept: dict = {}
    keeper = TD.RelayKeeper(lambda: relay_upkeep(name, out_dir, ev_unit, unit_prefix, dur, kept, alert=mark),
                            TD.upkeep_terms(dur)["keeper_every_seconds"], ev_unit)
    keeper.start()

    def weights() -> Path:
        """The final weights, only when a set must generate: this pod's, else restored (never retrained)."""
        from stages.teacher_parent_initialization import relay as R
        model = final_here(out_dir, cfg, steps)
        if model is None:
            got = TD.restore_final(ev_unit, out_dir, cfg, unit_prefix, dur)
            if not got:
                raise DriverError(f"{name}: the final record names weights the relay does not give back")
            row["restored_final"] = got
            model = final_here(out_dir, cfg, steps)
        if model is None or R.sha256_file(model / "model.safetensors") != want:
            raise DriverError(f"{name}: the weights on this pod are not the final record's {want[:12]}")
        if final_check is not None:
            bad = final_check(u, model)
            if bad:
                raise DriverError(f"{name}: the final to evaluate is not the unit's run configuration: {bad}")
        return model
    # 5. each set to completion against the final
    entry = {"arm": arm, "seed": seed, "unit": name}
    try:
        for m in modes:
            mark(f"EVAL_START:{name}:{m}")
            t0 = time.time()
            try:
                res = CP.complete_set(CP.ev_dir(out, target, m), target, m, out, attempt=attempt, model_fn=weights,
                                      work=out_dir.parent / "work", vllm_py=a.vllm_python, mark=mark, entry=entry,
                                      utc=utc)
            except CP.CompletionError as exc:
                raise DriverError(str(exc)) from exc
            row.setdefault("evaluations", {})[m] = {**res, "eval_seconds": round(time.time() - t0, 1)}
            save()
            mark(f"EVAL_DONE:{name}:{m}")
    finally:
        keeper.close()
        row["relay_upkeep"] = {"rounds": keeper.rounds, **kept}
    #: one more pass after the evaluations (the final's handoff if it is still not published, pending removals)
    row["relay_upkeep_after_evaluations"] = locked(lambda: relay_upkeep(name, out_dir, ev_unit, unit_prefix, dur, row),
                                                   dur, deadline)
    save()
    mark(f"UNIT_DONE:{name}")


def session_deadline_epoch(a) -> float | None:
    """The session's hard deadline (``--session-deadline-utc``) as an epoch, None without one."""
    import calendar
    t = getattr(a, "session_deadline_utc", None)
    return float(calendar.timegm(time.strptime(t, "%Y-%m-%dT%H:%M:%SZ"))) if t else None


def locked(fn, dur: dict, deadline: float | None):
    """``fn()`` under the relay lock, waited for no longer than a final waits (`wait_deadline`, no bytes to copy):
    ``{"skipped": ...}`` when the lock stays held past it (nothing on the relay changes; the step is retried later)."""
    from shared.pod.parallel_units import RelayLockTimeout, relay_lock
    until, _, _ = wait_deadline(dur, 0, deadline, time.time())
    try:
        with relay_lock(deadline=until):
            return fn()
    except RelayLockTimeout as exc:
        return {"skipped": str(exc)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--authorization", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--plan", required=True, help="the arm's training plan (repo-relative or absolute)")
    ap.add_argument("--unit-deadline-hours", type=float, required=True)
    ap.add_argument("--vllm-python", default="/opt/vllm/bin/python")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--attempt", default=None, help="this session's run id (names every generation it seals)")
    ap.add_argument("--prefix-root", default=None, help="the relay prefix every unit's durable copies live under")
    ap.add_argument("--units", default=None, help="a comma-separated subset of the plan's units, in plan order")
    ap.add_argument("--session-deadline-utc", default=None,
                    help="the session's hard deadline: training stops early enough to secure its last save point")
    a = ap.parse_args(argv)
    out, status = Path(a.out), Path(a.status)
    out.mkdir(parents=True, exist_ok=True)
    attempt = a.attempt or time.strftime("a%Y%m%d_%H%M%S", time.gmtime())
    record = {"schema": SCHEMA, "started_utc": utc(), "attempt": attempt, "units": {}}

    def mark(m: str) -> None:
        with status.open("a") as fh:
            fh.write(f"{utc()} MARKER:{m}\n")
        print(f"MARKER:{m}", flush=True)

    def save() -> None:
        write_json(out / "units.json", record)
        write_json(out / "report.json", record)        #: what the session's closeout and products check read

    ok = True
    try:
        from shared import study_engineering as SE
        from shared.pod.teacher_cache import local_snapshot
        from stages.single_operator_budget import completion as CP
        from stages.single_operator_budget import launch as L
        from stages.teacher_modes import training_plan as TP
        from stages.teacher_parent_initialization import relay as R
        auth = L.Authorization.load(a.authorization)
        record["authorization"] = SE.require_on_pod(auth, L.STUDY, SE.identity_hash(L.STUDY, REPO), str(REPO),
                                                    kind=L.TRAIN_KIND).get("authorization_id")
        if a.resume:
            record["resumed_from"] = TD.take_over(Path(a.resume), out)
        plan_path = Path(a.plan) if Path(a.plan).is_absolute() else REPO / a.plan
        plan = read_json(plan_path)
        bad = authorized_plan_problems(getattr(auth, "stage_conditions", None) or {}, plan, plan_path, L.TRAIN_KIND)
        record["authorized_plan"] = {"problems": bad, "plan": str(plan_path), "arm": plan.get("arm")}
        if bad:
            raise DriverError(f"the authorization does not fund the plan this driver loaded: {bad}")
        dur = TD.durability(plan)
        prefix_root = a.prefix_root or plan["relay_prefix_root"]
        record.update(plan=str(plan_path), plan_sha256=R.sha256_file(plan_path), arm=plan["arm"],
                      prefix_root=prefix_root, durability=dur)
        us = [next(u for u in plan["units"] if u["unit"] == n) for n in plan["unit_order"]]
        if any(u["arm"] != plan["arm"] for u in us):
            raise DriverError(f"{plan_path}: a unit of another arm than {plan['arm']}")
        if a.units:
            want = [x for x in a.units.split(",") if x]
            unknown = sorted(set(want) - {u["unit"] for u in us})
            if unknown:
                raise DriverError(f"--units names {unknown}, not units of {plan_path}")
            us = [u for u in us if u["unit"] in want]
        t = us[0]["config"]["teacher"]
        snap = Path(local_snapshot(t["model_id"], t["revision"]))
        record["tokenizer"] = TP.stage_tokenizers(snap)
        save()
        mark("CONTRACT_OK")
        for u in us:
            run_unit(u, out=out, record=record, dur=dur, prefix_root=prefix_root, snap=snap, a=a, attempt=attempt,
                     mark=mark, save=save, plan=plan)
        record["completion"] = CP.session(out, plan["arm"], write_records=True, plan=plan)
        save()
        if not a.units and not record["completion"]["complete"]:
            raise DriverError(f"{plan['arm']}'s session is not complete on its files: "
                              f"{record['completion']['n_complete']} of {record['completion']['n_sets']} sets, "
                              f"finals {record['completion']['finals']}, modes {record['completion']['modes']}")
        mark("SESSION_COMPLETE")
    except BaseException as exc:  # noqa: BLE001
        ok = False
        record["error"] = {"error": repr(exc)[:2000], "traceback": traceback.format_exc()[-6000:]}
    record.update(finished_utc=utc(), terminal="ALL_DONE" if ok else "RUN_FAILED")
    save()
    mark("ALL_DONE" if ok else "RUN_FAILED")
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
