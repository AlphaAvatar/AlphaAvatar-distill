"""Each attempt's minutes, training deadline and caps, recomputed from what is actually left (maintainer, 2026-12-12).

A training kind whose grant gives an arm an ``attempt_rule`` (its proposal's per-arm terms) never reuses the first
attempt's driver minutes or training deadline. Every ``issue`` recomputes them from:

* the attempt's cap: at most the grant's per-session cap, what the grant's envelope leaves after every earlier attempt's
  closeout, the project cap's remainder less the teardown reserve, and the provider balance less the reserve, read
  live (`available_cap`; cents round down);
* the driver's minutes that cap admits under the launcher's own arithmetic (setup, transfer, contingency, reserves,
  container disk, the termination quantum, the price), searched over integer ticks of 0.1 minute
  (`max_driver_minutes`): the largest tick inside the cap is returned with its all-in and the next tick's, and a cap
  that admits no tick is REFUSED -- a float bisection could loop forever (two neighbours 0.1000000000001 apart whose
  midpoint rounds back to the lower one) or fall back to its lower bound;
* what the attempt still has to do, read from the earlier attempt's SECURED evidence (`resume_state`: the latest
  verified, unretired save point, whether the final weights are durable, which evaluation modes are complete): the
  remaining training (steps and monitor nodes after the save point) and the remaining evaluation;
* the rule's measured bounds: the pre-training bound (1.5 x the measured setup-to-training time + the init fetch), the
  remaining evaluation (1.5 x the measured time of each mode still open), two final copies and the closeout. The unit's
  training deadline is the driver's minutes less both bounds (`attempt_terms`); the attempt is refused when the
  remaining training does not fit that deadline, or the remaining evaluation does not fit the minutes.

The chain that carries the result (each step reads the artifact, never the grant's first-attempt numbers):
``issue`` binds ``attempt_terms`` into the one-use artifact; ``launch`` takes its driver minutes as the session's
validation minutes (a different ``--minutes`` is refused); the runner prices that plan, and its hard terminate gives
the billed window's deadline and the watchdog's; the driver gets the artifact's ``--unit-deadline-hours`` and trains
until min(it, the billed window's end - the floor-rate copy of a save point and the final - the closeout reserve)
(`training_deadline_s`); ``stage-resume`` records, beside its archive, the state that archive holds.

Pure functions; `stages.depth_merge.session` wires them to the launcher, the grant and the live position.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Callable

TICKS_PER_MINUTE = 10                      #: the driver's minutes are searched in integer ticks of 0.1 minute
SCHEMA = "aadistill.dmr1.attempt_terms/v1"
RESUME_SCHEMA = "aadistill.dmr1.resume_state/v1"


class NoFeasibleAttempt(ValueError):
    """No attempt fits what is left: the cap admits no driver minute, or the work left does not fit the minutes."""


def largest_tick(fits: Callable[[int], bool], hi: int) -> int | None:
    """The largest integer tick ``t`` in ``[1, hi)`` with ``fits(t)``, ``fits`` non-increasing (true up to a point,
    false after it); None when ``fits(1)`` is false. ``hi`` must not fit (a ValueError otherwise: the bound was too
    small to know the answer). Integer bisection: every round halves ``hi - lo``, so it ends in log2(hi) rounds."""
    if hi < 2 or fits(hi):
        raise ValueError(f"the search's upper bound {hi} fits (or is below 2): it bounds nothing")
    if not fits(1):
        return None
    lo = 1                                 #: invariant: fits(lo), not fits(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid
    return lo


def ticks_to_minutes(t: int) -> float:
    return round(t / TICKS_PER_MINUTE, 1)


def max_driver_minutes(cap_usd: float, price_per_hour: float, all_in_at: Callable[[float], float]) -> dict:
    """The largest driver minutes (integer ticks of 0.1 minute) whose launcher all-in bound ``all_in_at(minutes)`` is
    inside ``cap_usd``, with that all-in and the next tick's (which exceeds the cap). The search's upper bound is the
    tick at which the GPU alone, for the driver's minutes alone, costs more than the cap. A cap that admits no tick
    is refused (`NoFeasibleAttempt`), never answered with a floor."""
    cap, price = float(cap_usd), float(price_per_hour)
    if cap <= 0 or price <= 0:
        raise NoFeasibleAttempt(f"cap ${cap} at ${price}/h admits no driver minute")
    hi = math.floor(cap / price * 60 * TICKS_PER_MINUTE) + 1
    seen: dict[int, float] = {}

    def usd(t: int) -> float:
        if t not in seen:
            seen[t] = float(all_in_at(ticks_to_minutes(t)))
        return seen[t]
    t = largest_tick(lambda k: usd(k) <= cap + 1e-12, hi)
    if t is None:
        raise NoFeasibleAttempt(f"${cap:.4f} admits no driver minute: one tick (0.1 min) already bills "
                                f"${usd(1):.4f} all-in (setup, transfer, reserves, disk and the termination quantum)")
    return {"cap_usd": cap, "price_per_hour": price, "ticks": t, "driver_minutes": ticks_to_minutes(t),
            "all_in_usd": usd(t), "next_tick_minutes": ticks_to_minutes(t + 1), "next_tick_all_in_usd": usd(t + 1),
            "search": {"rule": "integer bisection over ticks of 0.1 minute", "upper_bound_ticks": hi,
                       "evaluations": len(seen)}}


def floor_cents(x: float) -> float:
    return math.floor(round(float(x) * 100, 6)) / 100


def available_cap(*, per_session_cap_usd: float, teardown_reserve_usd: float, envelope_remaining_usd: float,
                  project_remaining_usd: float, balance_usd: float) -> dict:
    """The most one attempt may be issued at NOW: the smallest of the grant's per-session cap, the envelope's remainder
    (every earlier attempt's closeout counted), the project cap's remainder less the teardown reserve and the balance
    less the reserve; cents round down. ``binding`` names the smallest."""
    r = float(teardown_reserve_usd or 0.0)
    parts = {"per_session_cap": float(per_session_cap_usd), "envelope_remaining": float(envelope_remaining_usd),
             "project_remaining_less_reserve": float(project_remaining_usd) - r,
             "balance_less_reserve": float(balance_usd) - r}
    binding = min(parts, key=parts.get)
    return {"cap_usd": max(floor_cents(parts[binding]), 0.0), "binding": binding,
            "parts": {k: round(v, 4) for k, v in parts.items()}, "teardown_reserve_usd": r}


# ---- what is left to do: the earlier attempt's secured evidence ------------------------------------------------------

def resume_state(out: Path | None, plan: dict) -> dict:
    """What a replacement attempt starts from, on the secured evidence ``out`` (``<scr>/store/out``) alone -- no relay
    read: per unit of ``plan``, the latest verified, unretired save point's step, whether the final weights are
    durable (`completion.final_problems` empty) and which evaluation modes are complete against them
    (`completion.check`). ``out`` None or empty: a fresh start. The relay may hold a LATER save point than the evidence
    shows (a rotation the lost pod never handed to the dev box); the driver then resumes later than this state says,
    so a need computed from it is an upper bound."""
    from stages.depth_merge import common as DC
    from stages.single_operator_budget import common as SC
    from stages.single_operator_budget import completion as CP
    from stages.single_operator_budget import train_driver as SD
    from stages.teacher_parent_initialization import train_driver as TD
    units = {}
    before = DC.bind_plan(plan)
    try:
        for name in plan["unit_order"]:
            u = next(x for x in plan["units"] if x["unit"] == name)
            total = int(u["config"]["schedule"]["total_steps"])
            modes = SD.modes_of(u)
            ev = Path(out) / name if out is not None else None
            if ev is None or not ev.is_dir():
                units[name] = {"from_step": 0, "total_steps": total, "final_durable": False, "modes": modes,
                               "modes_complete": [], "evidence": False}
                continue
            sp = TD.read_json(ev / "savepoints.json") if (ev / "savepoints.json").is_file() else []
            #: the candidates `restore_savepoint` takes from the evidence: verified on the relay and not retired
            held = [int(r["step"]) for r in sp if r.get("verified") and not TD.retired(r)]
            final = not CP.final_problems(Path(out), name, plan=plan)
            target = CP.train_target(u["arm"], int(u["seed"]))
            done = sorted(m for m in modes if final and CP.check(CP.ev_dir(Path(out), target, m), target, m, Path(out),
                                                                  label=CP.label_of(target))["complete"])
            units[name] = {"from_step": total if final else max(held, default=0), "total_steps": total,
                           "final_durable": final, "modes": modes, "modes_complete": done, "evidence": True,
                           "save_points_held": sorted(held)}
    finally:
        SC.restore(before)
    return {"schema": RESUME_SCHEMA, "fresh": all(not x["evidence"] for x in units.values()), "units": units}


def resume_record(state: dict, *, archive: str, run_id: str, source: str) -> dict:
    """The record ``stage-resume`` writes beside its archive (``<logs>/resume/resume_<sha16>.json``), read back by
    ``issue --resume-from <archive>``: what the archive's evidence holds, bound to the archive's sha256."""
    path, _, sha = archive.partition("@")
    return {"schema": RESUME_SCHEMA, "archive": archive, "archive_sha256": sha, "archive_path": path,
            "staged_for_run": run_id, "source_evidence": source, "state": state}


def resume_record_path(logs: Path, archive: str) -> Path:
    sha = archive.partition("@")[2]
    if len(sha) != 64:
        raise ValueError(f"{archive!r} carries no sha256")
    return Path(logs) / "resume" / f"resume_{sha[:16]}.json"


# ---- the attempt's terms --------------------------------------------------------------------------------------------

def bounds(rule: dict, modes_open: list[str]) -> dict:
    """The pre- and post-training bounds of the rule for the evaluation modes still open: the same formula and the
    same rounding as the first attempt's quote (`v3_mse_training.terms`, which calls this): pre = 1.5 x the measured
    setup-to-training time + the init fetch; post = 1.5 x the measured evaluation of the open modes + two final
    copies (the final's upload and verification, or its restore for an evaluation) + the closeout."""
    ev = rule["evaluation_minutes_measured"]
    unknown = sorted(set(modes_open) - set(ev))
    if unknown:
        raise ValueError(f"the rule measures no evaluation time for modes {unknown}")
    f = float(rule["bound_factor"])
    pre = round(f * float(rule["setup_to_train_start_minutes_measured"]) + float(rule["init_fetch_minutes"]), 1)
    eval_bound = round(f * sum(float(ev[m]) for m in modes_open), 1)
    copies = 2 * float(rule["final_copy_minutes_measured"])
    post = round(eval_bound + copies + float(rule["closeout_minutes"]), 1)
    return {"pre_training_minutes": pre, "evaluation_minutes": eval_bound, "final_copies_minutes": round(copies, 2),
            "post_training_minutes": post}


def training_need_minutes(rule: dict, from_step: int, total_steps: int) -> float:
    """The remaining training's expected minutes: the steps after ``from_step`` at the rule's expected step time and
    the gradient monitor's nodes still ahead."""
    tr = rule["training"]
    if int(tr["total_steps"]) != int(total_steps):
        raise ValueError(f"the rule prices {tr['total_steps']} steps, the plan's unit has {total_steps}")
    steps = max(int(total_steps) - int(from_step), 0)
    nodes = sum(1 for s in tr["monitor_steps"] if int(s) > int(from_step))
    return round(steps * float(tr["step_seconds_expected"]) / 60 + nodes * float(tr["monitor_node_seconds"]) / 60, 2)


def attempt_terms(rule: dict, *, driver_minutes: float, state: dict) -> dict:
    """One attempt's training deadline and what it must still do, for ``driver_minutes`` (`max_driver_minutes` at the
    attempt's cap) and the resume ``state``. One training unit per plan: the driver gives every unit the same
    ``--unit-deadline-hours``, so a plan of several would need its own split (refused here)."""
    if len(state["units"]) != 1:
        raise NoFeasibleAttempt(f"the attempt rule prices one training unit, the plan has {len(state['units'])}")
    (name, u), = state["units"].items()
    modes_open = [m for m in u["modes"] if m not in u["modes_complete"]]
    train = not u["final_durable"]
    if not train and not modes_open:
        raise NoFeasibleAttempt(f"{name} is complete on its files (final durable, every mode complete): "
                                "nothing to fund")
    b = bounds(rule, modes_open)
    need = training_need_minutes(rule, u["from_step"], u["total_steps"]) if train else 0.0
    left = float(driver_minutes) - b["pre_training_minutes"] - b["post_training_minutes"]
    deadline_h = round(left / 60, 2) if train else 0.0
    out = {"schema": SCHEMA, "unit": name, "driver_minutes": float(driver_minutes), **b,
           "remaining": {"train": train, "from_step": u["from_step"], "total_steps": u["total_steps"],
                         "modes_open": modes_open, "modes_complete": u["modes_complete"]},
           "training_need_minutes_expected": need, "unit_deadline_hours": deadline_h,
           "rule": ("unit deadline = (driver minutes - the pre-training bound - the bound of the evaluation still "
                    "open, "
                    "two final copies and the closeout) / 60, rounded to 0.01 h as the first quote; feasible when the "
                    "remaining training's expected minutes fit it (or, with the final durable, the evaluation's "
                    "bounds fit the driver's minutes)")}
    if train:
        out["training_margin_fraction"] = round(deadline_h * 60 / need - 1, 3) if need > 0 else None
        out["feasible"] = deadline_h > 0 and deadline_h * 60 >= need
        out["why"] = (None if out["feasible"] else
                      f"the remaining training needs {need:.1f} min (from step {u['from_step']}), the attempt's "
                      f"{float(driver_minutes):.1f} driver minutes leave a training deadline of {deadline_h:.2f} h "
                      f"({max(deadline_h * 60, 0):.1f} min) after the pre- and post-training bounds")
    else:
        out["training_margin_fraction"] = None
        out["feasible"] = left >= 0
        out["why"] = (None if out["feasible"] else
                      f"the open evaluation ({modes_open}) needs "
                      f"{b['pre_training_minutes'] + b['post_training_minutes']:.1f} "
                      f"min with its bounds, the attempt admits {float(driver_minutes):.1f}")
    return out


def digest(doc: dict) -> str:
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
