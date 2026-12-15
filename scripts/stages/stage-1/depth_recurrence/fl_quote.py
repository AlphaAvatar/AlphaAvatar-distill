#!/usr/bin/env python3
"""The two phases' quotes for the endpoint-preserving round (maintainer brief 2026-12-14; $0, nothing granted):

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/fl_quote.py [--live] [--write]

* **Phase A** (``dms_select_fl``, one L40S): U-FL-16 built, checked and made durable; R-FL's search from R's
  imported rounds (the fork round's re-score, rounds 14-20) and its init.
* **Phase B** (``v3_mse_fl_train``, ONE pod with two L40S, one per arm, released together): both trainings, their
  engine checks, monitors, finals and both modes of eval-set-1.

Every input is labelled: ``measured`` (read from a committed record here), ``derived`` (arithmetic on measured
values, the rule named) or ``assumed`` (no measurement exists; the number and why). Each session's cap is the
launcher's own arithmetic (`depth_merge.session.launcher_pricing`: the launch's plan and `study_engineering.all_in`
with its container disk) at the bound's driver minutes. ``--live`` reads the provider and the relay now (read-only,
$0); without it the newest recorded readings are used and named. Writes, with ``--write``, the two proposals
(``plans/proposal_<kind>.json`` of each experiment) and ``results/fl_quote.json``. A proposal authorizes nothing.
"""
from __future__ import annotations

import argparse
import calendar
import json
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

GIB = 2 ** 30
DMS = REPO / "logs/stages/stage-1/depth_margin_selection"
REC = REPO / "logs/stages/stage-1/depth_recurrence"
R_JOURNAL = DMS / "runs/dms_select_20261203_183219/evidence/journals/journal_real.json"
R_SELECTION_RUN = DMS / "runs/dms_select_20261203_183219"
R_SELECTION_STATUS = Path.home() / "aad-artifacts/stage1_depth_margin_selection/dms_select_20261203_183219/store/driver.status"
V3_RUN = REC / "runs/v3_mse_train_20261212_122313"
OUT = REC / "results/fl_quote.json"
PROPOSAL_A = DMS / "plans/proposal_dms_select_fl.json"
PROPOSAL_B = REC / "plans/proposal_v3_mse_fl_train.json"
KIND_A, KIND_B = "dms_select_fl", "v3_mse_fl_train"
#: the price bound per L40S the last grants used (`dmr1_v3_mse_train_grant.json :: gpus`); measured price $1.09
GPU = "NVIDIA L40S"
BOUND_FACTOR = 1.5
TEARDOWN_RESERVE_USD = 1.0
#: assumed (no measurement): two trainings on one pod slow each by at most this fraction (shared CPU, container disk
#: and PCIe; the GPUs are separate); the first session measures it, the start check refuses a window it cannot meet
PAIR_TRAINING_SLOWDOWN = 0.05
#: the training's bound over V3-MSE-R's measured training time: the assumed contention and the run-to-run variance
#: (V3-MSE-R's own proposal kept 22.5% over its expected training; this keeps 15% over a MEASURED one)
TRAINING_BOUND = 1.15


def read(p: Path) -> dict:
    return json.loads(Path(p).read_text())


def markers(p: Path) -> list[tuple[float, str]]:
    out = []
    for line in Path(p).read_text().splitlines():
        if "MARKER:" in line:
            t = calendar.timegm(time.strptime(line.split()[0], "%Y-%m-%dT%H:%M:%SZ"))     #: UTC, never local time
            out.append((t, line.split("MARKER:", 1)[1].strip()))
    return out


def at(ms, prefix: str) -> float:
    return next(t for t, m in ms if m.startswith(prefix))


def grant_price() -> float:
    g = read(REC / "budget/approvals/dmr1_v3_mse_train_grant.json")
    return float(g["gpus"][GPU])


# ---- Phase A ------------------------------------------------------------------------------------------------------

def phase_a() -> dict:
    j = read(R_JOURNAL)
    by_n = {int(r["record"]["n_candidates"]): float(r["seconds"]) for r in j["rounds"]}
    imp = read(DMS / "fl/inherited_rounds_real_fl.json")
    n = imp["n_layers"]
    todo = [n - len(imp["protect"]) - r for r in range(len(imp["rounds"]), n - imp["keep"])]   #: 21 .. 15
    fit_pts = sorted((k, v) for k, v in by_n.items() if min(todo) <= k <= max(todo) + 2)
    slope = (fit_pts[-1][1] - fit_pts[0][1]) / (fit_pts[-1][0] - fit_pts[0][0])
    rounds = {}
    for k in todo:
        if k in by_n:
            rounds[k] = {"seconds": by_n[k], "basis": f"measured: R's round of {k} candidates"}
        else:
            lo = min(x for x in by_n if x > k)
            rounds[k] = {"seconds": round(by_n[lo] - slope * (lo - k), 1),
                         "basis": f"derived: R's round of {lo} candidates less {slope:.1f} s per candidate (the "
                                  f"slope of R's rounds of {fit_pts[0][0]}..{fit_pts[-1][0]})"}
    per_candidate = statistics.median(v / k for k, v in by_n.items())
    ms = markers(R_SELECTION_STATUS)
    created = read(R_SELECTION_RUN / "runtime/session.json")["start"]["start_epoch"]
    setup = (at(ms, "SETUP_DONE") - created) / 60
    load = (at(ms, "TEACHER_LOADED") - at(ms, "SETUP_DONE")) / 60
    first_round_end = at(ms, "ROUND_real_0")
    materialize = (first_round_end - by_n[n] - at(ms, "TEACHER_LOADED")) / 60
    last_real = max(t for t, m in ms if m.startswith("ROUND_real_"))
    init_minutes = (at(ms, "INIT_ON_RELAY_depth_margin_real") - last_real) / 60
    parts = {
        "teacher_load": {"minutes": round(load, 2), "basis": "measured: R's selection, SETUP_DONE -> TEACHER_LOADED"},
        "materialization": {"minutes": round(materialize, 2), "basis": "measured: R's selection, TEACHER_LOADED -> its "
                                                                       "first round's start"},
        "ufl_init": {"minutes": round(init_minutes + 4.0, 2), "basis": f"measured {init_minutes:.2f} min (R's last "
                     "round -> its init on the relay: build, describe, put) + assumed 4.0 min (handoff, tensor and "
                     "forward checks)"},
        "fork_anchor": {"minutes": round(2 * per_candidate / 60, 2), "basis": f"derived: the fork round's choice "
                        f"re-scored (one candidate) and J of the current model, 2 x R's median {per_candidate:.1f} s "
                        "per candidate"},
        "rounds_14_to_20": {"minutes": round(sum(r["seconds"] for r in rounds.values()) / 60, 2),
                            "rounds": {str(k): v for k, v in rounds.items()}},
        "rfl_init": {"minutes": round(init_minutes + 4.0, 2), "basis": "as ufl_init"},
        "report": {"minutes": 1.0, "basis": "assumed"}}
    expected = round(sum(p["minutes"] for p in parts.values()), 1)
    #: the alternative when the import is refused on the pod (its execution terms are not R's, or the fork round's
    #: choice does not re-score bit for bit): the whole protected search from the full teacher, rounds of 34 .. 15
    #: candidates at R's measured time for the same count (15 and 16 by the slope above)
    full_counts = [n - len(imp["protect"]) - r for r in range(n - imp["keep"])]
    full = sum(by_n[k] if k in by_n else by_n[min(x for x in by_n if x > k)] - slope * (min(x for x in by_n if x > k) - k)
               for k in full_counts) / 60
    full_expected = round(expected - parts["fork_anchor"]["minutes"] - parts["rounds_14_to_20"]["minutes"] + full, 1)
    return {"kind": KIND_A, "gpus": 1,
            "full_research_alternative": {"evaluations": sum(full_counts), "search_minutes": round(full, 1),
                                          "driver_minutes_expected": full_expected,
                                          "driver_minutes": round(full_expected * BOUND_FACTOR, 1),
                                          "when": "only if the pod refuses the import (execution terms, data or teacher "
                                                  "not R's, or the fork round's re-score not bit for bit)"}, "setup_minutes_measured": round(setup, 2), "parts_minutes": parts,
            "driver_minutes_expected": expected, "driver_minutes": round(expected * BOUND_FACTOR, 1),
            "bound_rule": f"{BOUND_FACTOR} x the expected driver minutes (the per-round times vary with the state; "
                          "R-FL keeps T35, whose bypass recomputes the last block, unlike R's rounds of the same size)",
            "candidates": {"rounds_14_to_20": sum(todo), "per_round": todo}}


# ---- Phase B ------------------------------------------------------------------------------------------------------

#: the pair's start barrier (`shared.pod.parallel_units.Barrier`, `pair_driver`): the coordinator aborts both arms when
#: the second READY comes more than BARRIER_TIMEOUT_MIN after the first; each child waits at most that plus
#: CHILD_MARGIN_MIN for the decision, so the longest wait a release can follow READY by -- priced in each arm's
#: pre-training bound and checked by each arm before READY -- is their sum; no READY at all within
#: FIRST_READY_TIMEOUT_MIN of the start aborts the session (a hang before READY)
BARRIER_TIMEOUT_MIN = 20.0
CHILD_MARGIN_MIN = 5.0
FIRST_READY_TIMEOUT_MIN = 90.0
#: assumed: a save point's handoff and the previous one's removal (not timed in V3-MSE-R's records)
HANDOFF_AND_REMOVAL_MIN = 1.0


def v3_measured() -> dict:
    ms = markers(V3_RUN / "evidence/driver.status")
    created = read(V3_RUN / "runtime/session.json")["start"]["start_epoch"]
    u = "depth_loop_real_mse-s20260726"
    m = {"setup": (at(ms, "SETUP_DONE") - created) / 60,
         "engine_check": (at(ms, "ENGINE_CHECK_PASSED") - at(ms, "ENGINE_CHECK_START")) / 60,
         "setup_to_train_start": (at(ms, f"TRAIN_START:{u}") - at(ms, "SETUP_DONE")) / 60,
         "training": (at(ms, f"TRAINED:{u}") - at(ms, f"TRAIN_START:{u}")) / 60,
         "final_durable": (at(ms, f"FINAL_DURABLE:{u}") - at(ms, f"TRAINED:{u}")) / 60,
         "evaluation_thinking": (at(ms, f"EVAL_DONE:{u}:H-T") - at(ms, f"EVAL_START:{u}:H-T")) / 60,
         "evaluation_non_thinking": (at(ms, f"EVAL_DONE:{u}:H-N") - at(ms, f"EVAL_START:{u}:H-N")) / 60,
         "session_end": (at(ms, "ALL_DONE") - at(ms, f"UNIT_DONE:{u}")) / 60}
    sp = read(V3_RUN / f"evidence/{u}/savepoints.json")
    m["save_point_copy_max"] = max(float(r["upload_seconds"]) + float(r["verify_seconds"]) for r in sp) / 60
    fin = read(V3_RUN / f"evidence/{u}/final.json")
    m["final_copy"] = (float(fin["upload_seconds"]) + float(fin["verify_seconds"])) / 60
    return m


def attempt_rules(m: dict, price: float) -> tuple[dict, dict]:
    """(the pair session's attempt rule, one arm's alone): V3-MSE-R's measured terms (`attempt_budget.bounds`'
    fields); the pair's adds its barrier allowance, the other arm's serialized relay steps and the assumed slowdown
    (`attempt_budget.arm_rule`). The same numbers price the quote, bind the grant and drive the pod (`session.command`
    passes the barrier timeouts)."""
    step = m["training"] * 60 / 9701
    base = {"schema": "aadistill.dmr1.attempt_rule/v1", "bound_factor": BOUND_FACTOR,
            "init_fetch_minutes": 30.0,
            "evaluation_minutes_measured": {"H-T": round(m["evaluation_thinking"], 2),
                                            "H-N": round(m["evaluation_non_thinking"], 2)},
            "final_copy_minutes_measured": round(m["final_copy"], 2), "closeout_minutes": 10.0,
            "training": {"total_steps": 9701, "step_seconds_expected": round(step, 4),
                         "monitor_steps": [0, 100, 1212, 3636, 6060, 8484, 9701], "monitor_node_seconds": 40.0},
            "measured_in": {"v3_mse_r": V3_RUN.name},
            "basis": "measured: V3-MSE-R's setup-to-train-start, step time (training minutes / 9,701 steps, its "
                     "validations, monitor nodes and save points included), both evaluations and the final's copy "
                     "(upload + verifying download); assumed: 40 s per monitor node (V3-MSE-R's 38.5-39.9 s), 30 min "
                     "for the init's fetch, 10 min closeout"}
    one = {**base, "price_usd_per_hour": price, "setup_to_train_start_minutes_measured": round(m["setup_to_train_start"], 2)}
    pair = {**base, "price_usd_per_hour": round(2 * price, 4),
            "setup_to_train_start_minutes_measured": round(m["setup_to_train_start"] * 1.2, 2),
            "pair": {"arms": 2, "barrier_timeout_minutes": BARRIER_TIMEOUT_MIN,
                     "child_margin_minutes": CHILD_MARGIN_MIN,
                     "barrier_allowance_minutes": BARRIER_TIMEOUT_MIN + CHILD_MARGIN_MIN,
                     "first_ready_timeout_minutes": FIRST_READY_TIMEOUT_MIN,
                     "relay_serialization_minutes": round(m["final_copy"] + m["save_point_copy_max"]
                                                          + HANDOFF_AND_REMOVAL_MIN, 2),
                     "step_slowdown_assumed": PAIR_TRAINING_SLOWDOWN,
                     "basis": "barrier: the coordinator's timeout + the children's margin (pair_driver); relay: the "
                              "other arm's final copy and one save-point rotation (V3-MSE-R's slowest: upload + verify, "
                              f"+ {HANDOFF_AND_REMOVAL_MIN} min assumed handoff and removal), serialized by the relay "
                              "lock; setup x 1.2 and the step slowdown ASSUMED (two engine checks and two trainers on "
                              "one pod), measured by the first pair session"}}
    return pair, one


def driver_minutes_for(rule: dict, *, training_bound: float) -> dict:
    """Driver minutes = the pre-training bound + the training window + the post-training bound
    (`attempt_budget.bounds` of the arm's rule, both modes open), the window being ``training_bound`` x the rule's
    remaining training at its (arm) step time; the unit deadline is the window."""
    from stages.depth_merge import attempt_budget as AB
    ar = AB.arm_rule(rule)
    b = AB.bounds(ar, ["H-T", "H-N"])
    need = AB.training_need_minutes(ar, 0, 9701)
    window = round(need * training_bound, 1)
    return {"bounds": b, "training_need_minutes": need, "training_window_minutes": window,
            "driver_minutes": round(b["pre_training_minutes"] + window + b["post_training_minutes"], 1),
            "unit_deadline_hours": round(window / 60, 2)}


def phase_b() -> dict:
    out = read(V3_RUN / "closeout/outcome.json")
    m = v3_measured()
    measured = {k: round(v, 2) for k, v in m.items()}
    step = m["training"] * 60 / 9701
    pair_rule, one_rule = attempt_rules(m, grant_price())
    #: the pair's expected time (no bound factors): V3-MSE-R's measured parts, two finals serialized
    tr = m["training"] * (1 + PAIR_TRAINING_SLOWDOWN) + 40 / 60          #: + the step-0 monitor node
    parts = {
        "setup_to_train_start": {"minutes": round(m["setup_to_train_start"] * 1.2, 2),
                                 "basis": "measured V3-MSE-R x 1.2 (assumed: two engine checks at once on one pod)"},
        "barrier_wait": {"minutes": 2.0, "basis": "assumed: the two arms' READY times apart (both start together); "
                                                  f"bounded by the barrier's {BARRIER_TIMEOUT_MIN:.0f} min"},
        "training": {"minutes": round(tr, 2), "basis": f"measured V3-MSE-R {m['training']:.1f} min ({step:.3f} s per "
                     f"step, validations, monitor nodes and save points included) x (1 + {PAIR_TRAINING_SLOWDOWN}, "
                     "assumed pair contention) + 0.67 min (the step-0 monitor node, derived from V3's 38.5-39.9 s nodes)"},
        "finals": {"minutes": round(2 * m["final_durable"], 2), "basis": "measured V3-MSE-R x 2: the relay lock "
                   "serializes the two finals' puts"},
        "evaluation": {"minutes": round(m["evaluation_thinking"] + m["evaluation_non_thinking"], 2),
                       "basis": "measured V3-MSE-R, both modes; each arm on its own GPU at once"},
        "session_end": {"minutes": round(m["session_end"], 2), "basis": "measured"}}
    expected = round(sum(p["minutes"] for p in parts.values()), 1)
    pair = driver_minutes_for(pair_rule, training_bound=TRAINING_BOUND / (1 + PAIR_TRAINING_SLOWDOWN))
    one = driver_minutes_for(one_rule, training_bound=TRAINING_BOUND)
    return {"kind": KIND_B, "gpus": 2, "measured_v3_mse_r": measured, "v3_mse_r_all_in_usd": out["money"]["all_in_usd"],
            "v3_mse_r_price_per_hour": out["money"]["price_per_hour"], "step_seconds_measured": round(step, 3),
            "parts_minutes": parts, "driver_minutes_expected": expected, "driver_minutes": pair["driver_minutes"],
            "training_bound_minutes": pair["training_window_minutes"],
            "attempt_rule": pair_rule, "arm_attempt_rule": one_rule, "pair_terms": pair, "one_arm_terms": one,
            "driver_rule": "`attempt_budget.bounds` of the pair's arm rule (1.5 x 1.2 x V3-MSE-R's setup-to-train-"
                           f"start + 30 min init fetch + {BARRIER_TIMEOUT_MIN + CHILD_MARGIN_MIN:.0f} min barrier "
                           "allowance; 1.5 x both evaluations + 2 final copies + 10 min closeout + the other arm's "
                           f"serialized relay steps) + {TRAINING_BOUND} x V3-MSE-R's measured training (the window, "
                           "of which the assumed 5% pair slowdown is part)",
            "unit_deadline_hours": pair["unit_deadline_hours"],
            "slowest_step_seconds_inside_the_deadline": round(
                (pair["unit_deadline_hours"] * 3600 - 7 * 40.0) / 9701, 3)}


# ---- prices, positions, storage -----------------------------------------------------------------------------------

def priced(kind: str, minutes: float, price: float, gpus: int, arm: str | None = None) -> dict:
    if kind == KIND_A:
        from stages.depth_margin_selection import launch as L
    else:
        from stages.depth_recurrence import launch as L
    from stages.depth_merge import session as S
    got = S.launcher_pricing(L.VARIANT, L.Authorization, kind, arm, price * gpus)(minutes)
    return {"price_per_hour_pod": round(price * gpus, 4), "disk_gb": got["launch"].disk_gb,
            "hard_terminate_minutes": round(got["plan"].hard_terminate_minutes, 1), **got["all_in"]}


def expected_usd(minutes: float, setup: float, price: float, gpus: int, disk_gb: int) -> float:
    from shared.study_engineering import DISK_USD_PER_GB_MONTH
    h = (minutes + setup) / 60
    return round(h * (price * gpus + disk_gb * DISK_USD_PER_GB_MONTH / (24 * 30.4375)), 2)


def positions(live: bool) -> dict:
    if live:
        from shared import project_position as PP
        snap = PP._mg().provider_snapshot()
        pos = PP.position(snapshot=snap)
        from stages.depth_merge import storage as ST
        relay = ST.live()
        prov = {k: pos.get(k) for k in ("fetched_utc", "provider_billed_usd", "committed_usd", "project_cap_usd",
                                         "project_remaining_usd", "balance_usd", "account_pods", "account_volumes")}
        return {"provider": {**prov, "basis": "live read (read-only)"}, "relay": {**relay, "basis": "live bisection"}}
    prev = read(OUT) if OUT.is_file() else {}
    return {k: {**v, "basis": f"recorded in {OUT.relative_to(REPO)} (not re-read)"} for k, v in
            (prev.get("positions") or {}).items()}


def phase_a_done() -> bool:
    """Both selection inits adopted (`v3_mse_fl.selection_record`): Phase A's bytes are already on the relay."""
    return all((DMS / "inits" / a / "init_record.json").is_file() for a in ("depth_uniform_fl", "depth_margin_real_fl"))


def storage(relay: dict) -> dict:
    """The relay's room for Phase B and the options (maintainer review 2026-12-15, section 5.2). The pair's need is
    the session's own arithmetic (`session.pair_relay_need`), and with the byte ledger (`parallel_units.RelayLedger`)
    it is also the most the pair can ever hold: an upload that does not fit is deferred, never forced."""
    from stages.depth_merge import session as S
    arms = ("depth_loop_rfl_mse", "depth_loop_ufl_mse")
    sizes = read(REPO / "configs/stages/stage-1/depth_recurrence/v3_mse_fl_training_design.json")["arms"][arms[0]][
        "checkpoint_bytes"]
    sz = {"save_point": int(sizes["save_point"]), "final_fp32": int(sizes["final_fp32"])}
    #: the pair's own plans and design (its per-object allowance), exactly as the launch's relay check prices them
    needs = {a: S.training_relay_need(a, read(REC / f"plans/training_plan_{a}.json"), {}, sz) for a in arms}
    one = needs[arms[0]]
    pair = S.pair_relay_need(needs, max(int(n["margin_bytes"]) for n in needs.values()))
    init = int(sizes["init_bf16"]) + (1 << 20)
    phase_a = 2 * init + GIB
    head = int(relay.get("headroom_bytes") or 0)
    done = phase_a_done()
    after_a = head if done else head - 2 * init
    short = max(0, pair["need_bytes"] - after_a)
    sp = sz["save_point"]
    options = {
        "pair_with_20_gib_more": {
            "feasible": after_a + 20 * GIB >= pair["need_bytes"],
            "room_after_gib": round((after_a + 20 * GIB) / GIB, 2), "need_gib": pair["need_gib"],
            "margin_gib": round((after_a + 20 * GIB - pair["need_bytes"]) / GIB, 2),
            "cost": "the relay is the account's private Hugging Face storage (its ~93 GiB limit, measured 2026-08-13 "
                    "and 2026-12-14, is the free 100 GB tier); more is sold with a paid plan that includes 1 TB, or in "
                    "1 TB pay-as-you-go blocks ($18/TB/month in Hugging Face's billing docs, $25 in another copy of "
                    "them): ASSUMED from public docs, not read from the account; the maintainer's purchase",
            "extra_time": "none", "recovery": "as designed: each arm's last recoverable save point stays on the relay; "
                                              "a failed rotation defers the next upload, never exceeds the room"},
        "two_single_arm_sessions_one_after_the_other": {
            "feasible": after_a >= one["need_bytes"], "need_gib": one["need_gib"],
            "slack_gib": round((after_a - one["need_bytes"]) / GIB, 2),
            "cost": "no storage bought; GPU hours about the pair's (one L40S each, V3-MSE-R's measured $26.89 per "
                    "session as the analog), plus one more setup",
            "extra_time": "about one more training's wall time (V3-MSE-R: 22.6 h of training)",
            "recovery": "V3-MSE-R's proven single-arm chain",
            "governance": "not the parallel start the maintainer chose (section 4 of the review): needs their decision; "
                          "the science is unchanged (each arm trains as designed)"},
        "pair_within_the_current_room": {
            #: computed from the live room (it read False as a constant while the room was 42.55 GiB; 2026-12-15)
            "feasible": after_a >= pair["need_bytes"], "need_gib": pair["need_gib"],
            "slack_gib": round((after_a - pair["need_bytes"]) / GIB, 2),
            "why": (f"the pair's need ({pair['need_gib']} GiB: two settled save points and one in rotation, "
                    f"{3 * sp / GIB:.2f} GiB at the formula sizes, each object at its admission size, and the "
                    f"margin) {'fits' if after_a >= pair['need_bytes'] else 'exceeds'} the room "
                    f"({after_a / GIB:.2f} GiB)"
                    + ("" if after_a >= pair["need_bytes"] else ": every rotation would wait for room it never gets, "
                       "and the launch's relay gate refuses it"))},
        "retire_dead_weights_first": {
            "feasible": False,
            "why": "the 2026-12-14 audit found under 14 GiB that AGENTS.md 2.5's standing rule could retire, short of "
                   f"the {short / GIB:.2f} GiB gap; and this round authorizes no deletion"},
        "save_points_to_the_dev_box": {
            "feasible": False,
            "why": "the dev box's uplink (about 0.72 MB/s) makes one save point's restore to a new pod take about "
                   f"{sp / 0.72e6 / 3600:.1f} h: recovery in practice lost"}}
    return {"sizes_bytes": {**sz, "init": init, "source": "the formula sizes of the 16-block architecture "
                                                          "(checkpoint_bytes; V3-MSE-R's)",
                            "object_allowance_bytes": one["object_allowance_bytes"],
                            "admission_sizes": one["admission_sizes"],
                            "measured": (one.get("measured") or {}).get("sizes")},
            "pair_need_bytes": pair["need_bytes"], "pair_peak_bytes": pair["peak_bytes"],
            "pair_measured_replay": pair.get("measured"),
            "phase_a_done": done, "phase_a_need_gib": round(phase_a / GIB, 2),
            "relay_headroom_gib": round(head / GIB, 2), "headroom_after_phase_a_gib": round(after_a / GIB, 2),
            "phase_b_one_arm_need_gib": one["need_gib"], "phase_b_pair_need_gib": pair["need_gib"],
            "phase_b_pair_need_unlocked_gib": pair["unlocked_need_gib"],
            "phase_b_shortfall_gib": round(short / GIB, 2),
            "phase_b_shortfall_unlocked_gib": round(max(0, pair["unlocked_need_bytes"] - after_a) / GIB, 2),
            "pair_rule": pair["rule"], "bound_by": "the relay ledger (parallel_units.RelayLedger): the pair never holds "
                                                   "more than the need less its margin, in bytes, failures included",
            "container_disk_gb_per_pod": 300, "options": options,
            "protected": "kept, never deleted, wherever their retention records place them (maintainer brief "
                         "2026-12-15: a place may change by a verified relocation, the bytes and identity never): R's "
                         "init and both R finals, V3-MSE-R's final, the two FL inits (on the relay for Phase B), the "
                         "permanent controls, the canonical 0.6B init, the pinned wheelhouses, the A-MIX training pack"}


def quote(live: bool = False) -> dict:
    price = grant_price()
    a, b = phase_a(), phase_b()
    a["cap"] = priced(KIND_A, a["driver_minutes"], price, 1)
    alt = a["full_research_alternative"]
    alt["cap"] = priced(KIND_A, alt["driver_minutes"], price, 1)
    b["cap"] = priced(KIND_B, b["driver_minutes"], price, 2)
    meas_price = b["v3_mse_r_price_per_hour"]
    a["expected_usd"] = expected_usd(a["driver_minutes_expected"], a["setup_minutes_measured"] + 2, meas_price, 1, 150)
    alt["expected_usd"] = expected_usd(alt["driver_minutes_expected"], a["setup_minutes_measured"] + 2, meas_price, 1, 150)
    b["expected_usd"] = expected_usd(b["driver_minutes_expected"], b["measured_v3_mse_r"]["setup"] + 2, meas_price, 2, 300)
    b["expected_usd_per_arm"] = round(b["expected_usd"] / 2, 2)
    #: a later attempt of ONE arm (``--arm``: one L40S, 150 GB): its cap at the full driver minutes, the most it can be
    b["one_arm_attempt_cap"] = priced(KIND_B, b["one_arm_terms"]["driver_minutes"], price, 1, arm="depth_loop_ufl_mse")
    pos = positions(live)
    prov = (pos.get("provider") or {})
    caps = {"phase_a_cap_usd": a["cap"]["all_in_usd"], "phase_b_cap_usd": b["cap"]["all_in_usd"],
            "teardown_reserve_usd_each": TEARDOWN_RESERVE_USD}
    need_a = a["cap"]["all_in_usd"] + TEARDOWN_RESERVE_USD
    need_b = b["cap"]["all_in_usd"] + TEARDOWN_RESERVE_USD
    rem, bal = float(prov.get("project_remaining_usd") or 0), float(prov.get("balance_usd") or 0)
    a_left = 0.0 if phase_a_done() else a["expected_usd"]          #: a finished Phase A is in the ledger's committed
    funding = {
        "project_remaining_usd": rem, "balance_usd": bal, "read": prov.get("fetched_utc"),
        "phase_a_fits_now": need_a <= rem and need_a <= bal,
        "phase_a_done": phase_a_done(),
        "after_phase_a_expected": {"project_remaining_usd": round(rem - a_left, 2),
                                   "balance_usd": round(bal - a_left, 2)},
        "phase_b_fits_now": need_b <= rem - a_left and need_b <= bal - a_left,
        "phase_b_cap_raise_usd": round(max(0.0, need_b - (rem - a_left)), 2),
        "phase_b_top_up_usd": round(max(0.0, need_b - (bal - a_left)), 2),
        "rule": "each session's hard cap plus its teardown reserve must fit what the project cap leaves AND the "
                "account balance, live at issue; Phase B's two arms are ONE session, so one cap reserves both "
                "(atomic by construction: no two issues read the same remainder)"}
    peak_rate = round(price * 2 + 300 * 0.1 / (24 * 30.4375), 4)
    return {"schema": "aadistill.stage1.depth_recurrence.fl_quote/v1",
            "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "price_bound_per_gpu_usd_per_hour": price, "measured_price_per_gpu_usd_per_hour": meas_price,
            "phase_a": a, "phase_b": b, "caps": caps, "funding": funding, "positions": pos,
            "storage": storage(pos.get("relay") or {}),
            "peak_rate_usd_per_hour": peak_rate,
            "labels": "measured = read from a committed record; derived = arithmetic on measured values (rule named); "
                      "assumed = no measurement exists (named)"}


def proposals(q: dict) -> tuple[dict, dict]:
    a, b, price = q["phase_a"], q["phase_b"], q["price_bound_per_gpu_usd_per_hour"]
    pa = {"schema": "aadistill.dmr1.proposal/v1", "study": "DMS", "status": "proposed", "granted_by": "nobody",
          "decision": "PENDING: the maintainer's Phase A decision", "kind": KIND_A,
          "project_cumulative_cap_usd": q["positions"].get("provider", {}).get("project_cap_usd"),
          "recorded_utc": q["computed_utc"], "scope": "ONE session: U-FL-16 and R-FL (R's rounds 1-13 imported, rounds "
          "14-20 searched) and both initializations, durable on the relay",
          "ceiling_usd": a["cap"]["all_in_usd"], "per_session_hard_cap_usd": a["cap"]["all_in_usd"],
          "teardown_reserve_usd": TEARDOWN_RESERVE_USD,
          "kinds": {KIND_A: {"driver_minutes": a["driver_minutes"], "expected_usd": a["expected_usd"],
                             "per_session_hard_cap_usd": a["cap"]["all_in_usd"]}},
          "gpus": {GPU: price}, "gpu_count_max": 1,
          "hardware": f"one NVIDIA L40S, secure cloud, at most ${price}/h, any datacenter, 150 GB container disk, no "
                      "network volume", "terms": a, "authorizes": "nothing: a proposal"}
    pb = {"schema": "aadistill.dmr1.proposal/v1", "study": "DMR1-R", "status": "proposed", "granted_by": "nobody",
          "decision": "PENDING: the maintainer's Phase B decision (the cap raise, the top-up and the relay storage it "
                      "needs come first)", "kind": KIND_B,
          "project_cumulative_cap_usd": q["positions"].get("provider", {}).get("project_cap_usd"),
          "recorded_utc": q["computed_utc"], "scope": "ONE pair session: V3-MSE-R-FL and V3-MSE-U-FL on one pod with two "
          "L40S (one per arm), released together; a later attempt of an arm that is not done runs it alone (--arm)",
          "ceiling_usd": b["cap"]["all_in_usd"], "per_session_hard_cap_usd": b["cap"]["all_in_usd"],
          "teardown_reserve_usd": TEARDOWN_RESERVE_USD,
          "kinds": {KIND_B: {"driver_minutes": b["driver_minutes"], "expected_usd": b["expected_usd"],
                             "per_session_hard_cap_usd": b["cap"]["all_in_usd"],
                             #: each arm's own terms: its deadline in the pair, and a later attempt of it alone
                             #: (``--arm``: one L40S, 150 GB), whose cap is also bounded by what the kind's ceiling
                             #: leaves after the earlier attempts (`attempt_budget.available_cap`)
                             "unit_deadline_hours": b["unit_deadline_hours"],
                             #: every attempt's terms are recomputed at issue from what is left (`attempt_budget`):
                             #: the pair's rule here, one arm's alone in ``per_arm``
                             "attempt_rule": b["attempt_rule"],
                             "per_arm": {arm: {"unit_deadline_hours": b["one_arm_terms"]["unit_deadline_hours"],
                                               "driver_minutes": b["one_arm_terms"]["driver_minutes"],
                                               "per_session_hard_cap_usd": b["one_arm_attempt_cap"]["all_in_usd"],
                                               "expected_usd": b["expected_usd_per_arm"],
                                               "attempt_rule": b["arm_attempt_rule"]}
                                         for arm in ("depth_loop_rfl_mse", "depth_loop_ufl_mse")}}},
          "ceiling_rule": "the pair session's cap is the kind's CUMULATIVE ceiling over every attempt: a later attempt "
                          "of an arm that is not done runs it alone, resumed from its last verified save point, at what "
                          "the ceiling leaves",
          "gpus": {GPU: price}, "gpu_count_max": 2,
          "hardware": f"ONE pod with two NVIDIA L40S (one per arm), secure cloud, at most ${price}/h per GPU, any "
                      "datacenter, 300 GB container disk, no network volume; an A100 only after a measured L40S "
                      "out-of-memory", "terms": b, "storage": q["storage"], "authorizes": "nothing: a proposal"}
    return pa, pb


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    q = quote(live=a.live)
    if a.write:
        OUT.write_text(json.dumps(q, indent=1, default=str) + "\n")
        pa, pb = proposals(q)
        #: a proposal the maintainer granted is the grant's bound input (its sha256): never rewritten
        if not (DMS / "budget/approvals" / f"{KIND_A}_grant.json").is_file():
            PROPOSAL_A.write_text(json.dumps(pa, indent=1) + "\n")
        if not (REC / "budget/approvals" / f"dmr1_{KIND_B}_grant.json").is_file():
            PROPOSAL_B.write_text(json.dumps(pb, indent=1) + "\n")
    print(json.dumps({"phase_a": {k: q["phase_a"][k] for k in ("driver_minutes_expected", "driver_minutes",
                                                               "expected_usd")} | {"cap": q["phase_a"]["cap"]["all_in_usd"]},
                      "phase_b": {k: q["phase_b"][k] for k in ("driver_minutes_expected", "driver_minutes", "expected_usd",
                                                               "unit_deadline_hours")} | {"cap": q["phase_b"]["cap"]["all_in_usd"]},
                      "funding": q["funding"], "storage": q["storage"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
