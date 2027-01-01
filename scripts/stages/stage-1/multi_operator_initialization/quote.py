#!/usr/bin/env python3
"""MOI's two requests priced ($0, dev box): the preparation session (``moi_prep``, one L40S) and the pair training
session (``moi_train``, two L40S on one pod), each from MEASURED sessions of the same chain, with the live project
position, the relay's live headroom and the dev box's live free space.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/quote.py [--live] [--write]

**Prep** (`prep_terms`): MOS's coefficient diagnostic (``mos_diag_20261226_102213``: setup, fetch, load, its four
gradient passes per batch and its engineering steps, measured by the driver's markers and records) and FAA's build
(``faa_build_20261223_160231``: the teacher's load, Q24's materialize / save / reload, the relay put + verify, the vLLM
smoke check); the hybrid's passes and steps scaled by its training-FLOPs ratio to Q24 (``structure.json``); x 1.5, then
priced by the launcher's own arithmetic (`depth_merge.session.launcher_pricing`).

**Pair** (`train_terms`): per arm the parts of a measured single-arm session -- Q24 + MOS seed 2 from
``mos_train_20261226_185111`` (the same structure, recipe and term: MEASURED); the hybrid from the same session with
its training scaled by the structure's expected / bound step (DERIVED), its setup-to-train-start (with the engine check)
and both evaluations the larger of Q24 + MOS's and U-FL seed 2's (``v3_mse_ufl_train_s20260801_20261221_060914``, a
recurrent model the evaluation engine ran through the plugin) -- under FL's pair rule (`fl_quote.attempt_rules`:
barrier allowance, relay serialization, setup x 1.2, a 5% step slowdown ASSUMED) and its driver-minute bound. The pod
bills both GPUs until the slower arm's last evaluation and the closeout: the faster arm's idle GPU is in the expected
cost and in the cap.

**Current state** (`prep_state`): the prep request is priced from what the records show is still owed -- an adopted
init and a frozen coefficient owe nothing; a COMPLETE prep session owes only the $0 adoption and freeze; an init made
durable by a session that did not complete (its record legal but for the smoke check, in the local store, not yet
adopted) is never rebuilt or re-uploaded, so only the smoke check, the calibration and the engineering are priced, and
its relay bytes are already in the live usage. A completed session's cost is in the committed total and its evidence
on the dev box already: neither is counted again. Any object under this round's relay root that is not a verified
record's (a partial upload, a foreign file) is listed and counted at its real size (it is in the live usage).

**Money**: what is already spent or built is not counted again (the Q24 init, the pack, the comparator's sets); the
closed ``mos_train`` kind's remainder funds nothing. The live position is read from the provider (fail closed); the
shortfall is the requests' caps and reserves against what the project cap leaves and against the balance.

**Storage** (`storage_plan`): bytes throughout, each size from its object record where one exists (the teacher's
identity record, the Q24 init record, the sealed finals' records), else derived (``structure.json``) or reused from a
registration, each labelled. The relay's freeable room is counted by unique LFS object: an object frees its bytes
only when no path that stays still references it (`relay.remove` keeps shared objects). Every reserve is counted once:
the prep's own margin only until its init is uploaded, the pair's registered margin once (the largest arm's), the dev
box's 2 GiB reserve once beside the evidence bounds.
"""
from __future__ import annotations

import argparse
import calendar
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.multi_operator_initialization.quote/v1"
OUT = C.RESULTS / "moi_quote.json"
GIB = 2 ** 30
CLOSEOUT_MINUTES = 10.0
BOUND_FACTOR = 1.5
TEARDOWN_RESERVE_USD = 1.0
RUNS = {"q24_mos": ("logs/stages/stage-1/module_output_supervision/runs/mos_train_20261226_185111", "mos_q24-s20260726"),
        "ufl_s2": ("logs/stages/stage-1/depth_recurrence/runs/v3_mse_ufl_train_s20260801_20261221_060914",
                   "depth_loop_ufl_mse-s20260801")}
MOS_DIAG = "logs/stages/stage-1/module_output_supervision/runs/mos_diag_20261226_102213"
FAA_BUILD = "logs/stages/stage-1/ffn_attention_allocation/runs/faa_build_20261223_160231"
#: the prep driver's parts with no measured analogue (minutes)
PREP_ASSUMED = {"contract_and_host": 1.0, "q24_gates": 1.0, "recurrent_reload_and_layout": 1.0, "report": 0.5}


def price() -> float:
    return float(C.round_doc()["gpu"]["price_bound_usd_per_hour"])


def _markers(p: Path) -> dict[str, float]:
    out = {}
    for line in Path(p).read_text().splitlines():
        if "MARKER:" in line:
            t = calendar.timegm(time.strptime(line.split()[0], "%Y-%m-%dT%H:%M:%SZ"))
            out.setdefault(line.split("MARKER:", 1)[1].strip(), float(t))
    return out


def _utc(s: str) -> float:
    return float(calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ")))


def session_parts(key: str, root: Path = C.REPO) -> dict:
    """One measured single-arm training session's parts in minutes (FAA's `central_parts` reading)."""
    rel, u = RUNS[key]
    return session_parts_of(rel, u, root)


def session_parts_of(rel: str, u: str, root: Path = C.REPO) -> dict:
    """`session_parts` of the single-arm training session at ``rel`` (its run directory) and its unit ``u``."""
    rd = Path(root) / rel
    scr = Path(C.read_json(rd / "closeout/session_completion.json")["scr"])
    ms = _markers(scr / "store/driver.status")
    created = float(C.read_json(rd / "runtime/session.json")["start"]["start_epoch"])
    sp = C.read_json(rd / f"evidence/{u}/savepoints.json")
    fin = C.read_json(rd / f"evidence/{u}/final.json")
    m = {"setup": (ms["SETUP_DONE"] - created) / 60,
         "setup_to_train_start": (ms[f"TRAIN_START:{u}"] - ms["SETUP_DONE"]) / 60,
         "training": (ms[f"TRAINED:{u}"] - ms[f"TRAIN_START:{u}"]) / 60,
         "final_durable": (ms[f"FINAL_DURABLE:{u}"] - ms[f"TRAINED:{u}"]) / 60,
         "evaluation_thinking": (ms[f"EVAL_DONE:{u}:H-T"] - ms[f"EVAL_START:{u}:H-T"]) / 60,
         "evaluation_non_thinking": (ms[f"EVAL_DONE:{u}:H-N"] - ms[f"EVAL_START:{u}:H-N"]) / 60,
         "session_end": (ms["ALL_DONE"] - ms[f"UNIT_DONE:{u}"]) / 60,
         "save_point_copy_max": max(float(r["upload_seconds"]) + float(r["verify_seconds"]) for r in sp) / 60,
         "final_copy": (float(fin["upload_seconds"]) + float(fin["verify_seconds"])) / 60}
    return {"run": rd.name, "unit": u, "minutes": {k: round(v, 2) for k, v in m.items()},
            "source": f"{rel} (runtime/session.json start, evidence/{u}/{{savepoints,final}}.json) and its "
                      "driver.status on the dev box"}


def measured_step_ratio(root: Path = C.REPO) -> dict | None:
    """The hybrid's step against Q24 + MOS's, MEASURED once the prep session's engineering stands: the median of its
    typical-case steps (``results/moi_calibration.json``, the prep driver's real AdamW steps on one L40S) over the
    median of MOS's own typical-case steps with the term (``mos_diag_20261226_102213``: the same trainer, recipe, term
    weight and batches on one L40S). None before (the structure's derived ratio is used then)."""
    import statistics
    from stages.multi_operator_initialization import calibration as CAL
    p = Path(root) / C.rel(CAL.RESULT)
    if not p.is_file():
        return None
    doc = C.read_json(p)
    if doc.get("engineering_problems") != []:
        return None
    h = (doc.get("engineering") or {}).get("module_typical") or {}
    d = Path(root) / MOS_DIAG
    scr = Path(C.read_json(d / "closeout/session_completion.json")["scr"])
    eng = C.read_json(scr / "store/out/module_output_supervision/engineering.json")["cases"]["module_typical"]
    q = statistics.median(float(x["seconds"]) for x in eng["steps"])
    if not h.get("median_step_seconds") or not q:
        return None
    return {"ratio": float(h["median_step_seconds"]) / q, "hybrid_median_s": float(h["median_step_seconds"]),
            "q24_mos_median_s": q, "source": f"MEASURED: {C.rel(p)} :: engineering.module_typical over "
                                             f"{MOS_DIAG.rsplit('/', 1)[1]} :: engineering.module_typical (medians)"}


def arm_parts(root: Path = C.REPO) -> dict:
    """Each arm's parts: the second seed as Q24 + MOS measured; the hybrid's training scaled by its measured step
    ratio once the prep session measured it (`measured_step_ratio`; bound x the structure's 1.15), else derived."""
    from stages.multi_operator_initialization import structure as STR
    st = C.read_json(Path(root) / C.rel(C.STRUCTURE))["hybrid"]
    q, u = session_parts("q24_mos", root), session_parts("ufl_s2", root)
    qm, um = q["minutes"], u["minutes"]
    est = st["estimates"]["step"]
    meas = C.read_json(Path(root) / C.rel(C.STRUCTURE))["measured"]["q24_mos"]["all_in_seconds_per_step"]
    r_exp, r_bound = est["expected_all_in_seconds"] / meas, est["bound_all_in_seconds"] / meas
    mr = measured_step_ratio(root)
    if mr is not None:
        r_exp, r_bound = mr["ratio"], mr["ratio"] * STR.STEP_BOUND_FACTOR
    mos_plan = C.read_json(C.source_path("training_plan", root))["units"][0]["bytes"]
    fb = st["final"]["checkpoint_bytes"]
    sp, fn = fb["save_point"] / mos_plan["save_point"], fb["final_fp32"] / mos_plan["final"]
    hy = dict(qm)
    hy.update(training=round(qm["training"] * r_exp, 2), save_point_copy_max=round(qm["save_point_copy_max"] * sp, 2),
              final_copy=round(qm["final_copy"] * fn, 2), final_durable=round(qm["final_durable"] * fn, 2),
              setup_to_train_start=max(qm["setup_to_train_start"], um["setup_to_train_start"]),
              evaluation_thinking=max(qm["evaluation_thinking"], um["evaluation_thinking"]),
              evaluation_non_thinking=max(qm["evaluation_non_thinking"], um["evaluation_non_thinking"]))
    basis = (f"MEASURED step ratio {r_exp:.4f} ({mr['source']}; bound x {STR.STEP_BOUND_FACTOR})" if mr else
             f"DERIVED: the structure's expected step ratio {r_exp:.4f} (bound {r_bound:.4f})")
    return {C.hybrid_arm(root): {"minutes": hy, "basis": f"Q24 + MOS's measured session, training x {basis}; "
                                                        "setup-to-train-start (engine check included) and both "
                                                        "evaluations the larger of Q24 + MOS's and U-FL seed 2's; "
                                                        "copies by bytes", "step_ratio": mr,
                                 "training_ratio_expected": round(r_exp, 5), "training_ratio_bound": round(r_bound, 5),
                                 "training_minutes_bound": round(qm["training"] * r_bound, 2)},
            C.seed2(root)["name"]: {"minutes": dict(qm), "basis": f"MEASURED: {q['run']} (the same structure, init, "
                                                                 "recipe and term; another seed)",
                                    "training_ratio_expected": 1.0, "training_ratio_bound": 1.0,
                                    "training_minutes_bound": qm["training"]},
            "_sources": {"q24_mos": q, "ufl_s2": u}}


def _rules(m: dict, p: float, label: str) -> tuple[dict, dict]:
    from stages.depth_recurrence import fl_quote as FQ
    pair, one = FQ.attempt_rules(m, p)
    for r in (pair, one):
        r["training"]["monitor_steps"] = []        #: neither arm logs gradient-monitor nodes
        r["training"]["monitor_node_seconds"] = 0.0
        r["measured_in"] = {"q24_mos_session": RUNS["q24_mos"][0].rsplit("/", 1)[1], "scaled_to": label}
        r["basis"] = ("measured: Q24 + MOS's single-arm L40S session (setup-to-train-start, its step time, both "
                      "evaluations, the final's copy); the hybrid's training scaled by the structure's step ratio, its "
                      "engine check and evaluations bounded by U-FL seed 2's; assumed: 30 min for the init's fetch, 10 "
                      "min closeout")
    return pair, one


def train_terms(p: float, root: Path = C.REPO) -> dict:
    from shared.study_engineering import DISK_USD_PER_GB_MONTH
    from stages.depth_merge import session as S
    from stages.depth_recurrence import fl_quote as FQ
    from stages.multi_operator_initialization import launch as L
    per = arm_parts(root)
    src = per.pop("_sources")
    arms = list(C.pair_arms(root))
    slow = {k: max(per[a]["minutes"][k] for a in arms) for k in per[arms[0]]["minutes"]}
    slow_arm = max(arms, key=lambda a: per[a]["minutes"]["training"])
    pair_rule, _ = _rules(slow, p, f"the slowest arm per part ({slow_arm}'s training)")
    hy = C.hybrid_arm(root)
    bound_ratio = per[hy]["training_ratio_bound"] / per[hy]["training_ratio_expected"]
    pair = FQ.driver_minutes_for(pair_rule, training_bound=max(FQ.TRAINING_BOUND, bound_ratio)
                                 / (1 + FQ.PAIR_TRAINING_SLOWDOWN))
    one_rules = {a: _rules(per[a]["minutes"], p, a)[1] for a in arms}
    one = {a: FQ.driver_minutes_for(one_rules[a], training_bound=max(FQ.TRAINING_BOUND, per[a]["training_ratio_bound"]
                                                                      / per[a]["training_ratio_expected"]))
           for a in arms}
    kind = C.kinds(root)["train"]

    def priced(minutes: float, gpus: int, arm: str | None) -> dict:
        got = S.launcher_pricing(L.VARIANT, L.Authorization, kind, arm, p * gpus)(minutes)
        return {"price_per_hour_pod": round(p * gpus, 4), "disk_gb": got["launch"].disk_gb,
                "hard_terminate_minutes": round(got["plan"].hard_terminate_minutes, 1), **got["all_in"]}
    cap = priced(pair["driver_minutes"], 2, None)
    timeline = {}
    for a in arms:
        m = per[a]["minutes"]
        t = {"setup_to_train_start_x1.2": round(m["setup_to_train_start"] * 1.2, 2), "barrier_wait": 2.0,
             "training_x1.05": round(m["training"] * (1 + FQ.PAIR_TRAINING_SLOWDOWN), 2),
             "final_durable_with_lock": round(m["final_durable"] + m["final_copy"], 2),
             "evaluation_thinking": m["evaluation_thinking"], "evaluation_non_thinking": m["evaluation_non_thinking"]}
        timeline[a] = {"parts": t, "minutes_after_setup": round(sum(t.values()), 1)}
    setup = per[arms[0]]["minutes"]["setup"]
    end = max(x["minutes_after_setup"] for x in timeline.values())
    fast = min(x["minutes_after_setup"] for x in timeline.values())
    pod_minutes = round(setup + end + per[arms[0]]["minutes"]["session_end"] + CLOSEOUT_MINUTES, 1)
    disk = int(C.round_doc(root)["gpu"]["container_disk_gb"]["train_pair"])
    rate = 2 * p + disk * DISK_USD_PER_GB_MONTH / (24 * 30.4375)
    expected = round(pod_minutes / 60 * rate, 2)
    return {"kind": kind, "gpus": 2, "price_per_hour_pod": round(2 * p, 4), "container_disk_gb": disk,
            "measured_sessions": src, "per_arm": per, "slowest_per_part": slow, "attempt_rule": pair_rule,
            "pair_terms": pair, "one_arm_terms": one, "driver_minutes": pair["driver_minutes"],
            "unit_deadline_hours": pair["unit_deadline_hours"], "expected_timeline": timeline,
            "expected_pod_minutes": pod_minutes, "expected_usd": expected,
            "idle_gpu_tail_minutes": round(end - fast, 1), "idle_gpu_tail_usd": round((end - fast) / 60 * p, 2),
            "expected_rule": (f"the pod bills both GPUs from its start until the SLOWER arm's ({slow_arm}) last "
                              f"evaluation and the closeout: setup {setup:.1f} min + {end:.1f} min + the end and a "
                              f"{CLOSEOUT_MINUTES:.0f} min closeout, at ${2 * p:.2f}/h plus {disk} GB of Container "
                              "Disk; the faster arm's GPU idles for the difference and is billed"),
            "cap": cap, "one_arm_attempt_caps": {a: priced(one[a]["driver_minutes"], 1, a) for a in arms},
            "measured_vs_derived": {"measured": [f"{C.seed2(root)['name']}: every part (Q24 + MOS's session)",
                                                 "both arms: setup, the final's durability, the closeout's end"],
                                    "derived": [f"{hy}: its training minutes (the structure's step estimate), its "
                                                "evaluations and setup-to-train-start as the larger of two measured "
                                                "sessions"],
                                    "assumed": ["the pair's 5% step slowdown and setup x 1.2 (FL's rule)",
                                                "30 min for an init's fetch in the bound, 10 min closeout"]}}


# ---- the robust MOS recovery recipe: one unit on one L40S (maintainer brief 2026-12-29, third) -------------------

ROBUST_STEP_RUN = "logs/stages/stage-1/multi_operator_initialization/runs/moi_train_20261228_193605"
ROBUST_OUT = C.RESULTS / "moi_robust_quote.json"


def measured_hybrid_step(root: Path = C.REPO) -> dict:
    """The hybrid's own training pace, MEASURED: its trainer's log in the stopped lambda = 0.019 session (the same model,
    init, data, packing, optimizer and step definition on one L40S of a 2 x L40S pod), from the first to the last
    logged step: wall seconds per optimizer step with the trainer's own local save points included."""
    log = Path(root) / ROBUST_STEP_RUN / "evidence" / f"{C.hybrid_arm(root)}-s20260726" / "train_at_stop" / \
        "train_log.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines() if '"train_step"' in x]
    a, b = rows[0], rows[-1]
    secs = _utc(b["time"][:19] + "Z") - _utc(a["time"][:19] + "Z")
    n = int(b["step"]) - int(a["step"])
    return {"seconds_per_step": secs / n, "from_step": int(a["step"]), "to_step": int(b["step"]), "seconds": secs,
            "source": C.rel(log), "basis": "MEASURED: the hybrid's trainer, lambda 0.019 on the FULL MOS (72 terms in "
                                           "the graph), one L40S each in a pair session, local save points at 1,104 / "
                                           "2,208 / 3,312 inside the span"}


def robust_terms(p: float, root: Path = C.REPO) -> dict:
    """The recipe's one session: the hybrid's parts as the round priced them (`arm_parts`: Q24 + MOS's measured
    single-arm session, the engine check and both evaluations bounded by U-FL seed 2's, copies by bytes) with its
    TRAINING the hybrid's own measured pace x 9,701 steps; FL's one-arm rule and driver-minute bound; the launcher's
    own all-in at that bound on one L40S at the round's price bound."""
    from shared.study_engineering import DISK_USD_PER_GB_MONTH
    from stages.depth_merge import session as S
    from stages.depth_recurrence import fl_quote as FQ
    from stages.multi_operator_initialization import launch as L
    hy = C.hybrid_arm(root)
    per = arm_parts(root)
    m = dict(per[hy]["minutes"])
    step = measured_hybrid_step(root)
    steps = int(C.read_json(Path(root) / C.rel(C.PLANS / f"training_plan_{hy}.json"))["units"][0]["effective_schedule"][
        "optimizer_steps"])
    derived = m["training"]
    m["training"] = round(steps * step["seconds_per_step"] / 60, 2)
    rule = _rules(m, p, hy)[1]
    one = FQ.driver_minutes_for(rule, training_bound=FQ.TRAINING_BOUND)
    got = S.launcher_pricing(L.VARIANT, L.Authorization, L.ROBUST, hy, p)(one["driver_minutes"])
    disk = int(C.robust_train_session(root)["container_disk_gb"])
    rate = p + disk * DISK_USD_PER_GB_MONTH / (24 * 30.4375)
    parts = {"setup": m["setup"], "setup_to_train_start_and_init_fetch": m["setup_to_train_start"],
             "training": m["training"], "final_copy_and_durable": round(m["final_copy"] + m["final_durable"], 2),
             "evaluation_thinking": m["evaluation_thinking"], "evaluation_non_thinking": m["evaluation_non_thinking"],
             "session_end": m["session_end"], "closeout": CLOSEOUT_MINUTES}
    exp_min = round(sum(parts.values()), 1)
    return {"kind": L.ROBUST, "arm": hy, "gpus": 1, "price_per_hour": p, "container_disk_gb": disk, "steps": steps,
            "measured_step": step, "training_minutes_derived_before": derived,
            "parts_minutes_expected": parts, "save_point_copy_minutes_each": m["save_point_copy_max"],
            "attempt_rule": rule, "driver_terms": one, "driver_minutes": one["driver_minutes"],
            "expected_minutes_billed": exp_min, "expected_usd": round(exp_min / 60 * rate, 2),
            "cap": {"hard_terminate_minutes": round(got["plan"].hard_terminate_minutes, 1),
                    "disk_gb": got["launch"].disk_gb, **got["all_in"]},
            "measured_vs_derived": {
                "measured": [f"the hybrid's step pace ({step['seconds_per_step']:.3f} s per step, {step['source']})",
                             "setup, setup-to-train-start, both evaluations' bound, the final's copy (Q24 + MOS's "
                             "single-arm session; U-FL seed 2's evaluations, the larger)"],
                "derived": ["the save point and final copies by bytes (structure.json)",
                            "the driver-minute bound: FL's one-arm rule (x 1.5 on the measured parts, the training "
                            "bound x 1.15)"],
                "assumed": ["the robust objective (68 terms in the graph, the 4 excluded ones computed without gradient "
                            "on the same forwards) runs no slower than the measured full MOS (72 terms in the graph)",
                            "30 min for the init's fetch inside the bound, 10 min closeout"]}}


def robust_storage(root: Path = C.REPO, live: dict | None = None, dev: dict | None = None) -> dict:
    """The recipe's storage: on the relay its own rotation (two save points at once while a new one hands off, then
    the final beside the last) + one margin, from the round's registered per-arm need for this arm; on the dev box the
    evidence bound and its reserve. Every object already on the relay is counted where it is (the live usage); nothing
    is retired or moved here."""
    q = C.read_json(Path(root) / C.rel(OUT))["storage"]["relay"]
    need_gib = float(q["per_arm_need_gib"][C.hybrid_arm(root)])
    out = {"relay": {"need_gib": need_gib, "need_bytes": int(round(need_gib * GIB)),
                     "basis": "round 1's registered per-arm need for this arm (results/moi_quote.json :: storage.relay."
                              "per_arm_need_gib: the two-copy rotation's peak of 2 save points + the margin; the final "
                              "beside one save point is smaller); the recipe's checkpoint is the same model's"}}
    if live is not None:
        out["relay"]["live"] = {k: live[k] for k in ("headroom_gib", "used_gib", "utc")}
        out["relay"]["live"]["fits"] = int(live["headroom_bytes"]) >= out["relay"]["need_bytes"]
        out["relay"]["live"]["shortfall_gib"] = round(max(0.0, need_gib - float(live["headroom_gib"])), 2)
    if dev is not None:
        out["dev_box"] = {k: dev[k] for k in ("path", "free_gib", "utc")}
    return out


def robust_quote(live: bool = False, root: Path = C.REPO) -> dict:
    """The recipe's request: its terms, its storage and (``live``) the provider's position, the relay's headroom and
    the dev box's free space; the need is the cap + the $1.00 teardown reserve, against the project cap's remainder and
    the balance."""
    p = price()
    t = robust_terms(p, root)
    need = round(float(t["cap"]["all_in_usd"]) + TEARDOWN_RESERVE_USD, 4)
    funding = {"need_usd": need, "rule": "the session's cap (the launcher's all-in at its driver-minute bound) + the "
                                         "$1.00 teardown reserve; its own grant, never a closed kind's remainder"}
    live_relay = dev = None
    if live:
        from shared import study_engineering as SE
        from stages.depth_merge import storage as STO
        pos = SE.live_position()
        live_relay, dev = STO.live(), STO.dev_box_live()
        rem, bal = float(pos["project_remaining_usd"]), float(pos.get("balance_usd") or 0.0)
        funding.update(live={k: pos.get(k) for k in ("fetched_utc", "provider_billed_usd", "committed_usd",
                                                     "project_cap_usd", "project_remaining_usd", "balance_usd",
                                                     "account_pods", "account_volumes")},
                       fits_project_cap=need <= rem, fits_balance=need <= bal,
                       shortfall_usd=round(max(0.0, need - min(rem, bal)), 4))
    return {"schema": f"{SCHEMA.rsplit('/', 1)[0]}_robust/v1", "computed_utc": C.utc(), "terms": t,
            "funding": funding, "storage": robust_storage(root, live_relay, dev),
            "hardware": ("one NVIDIA L40S, secure cloud, at most the round's price bound per hour, any datacenter with "
                         f"stock, {t['container_disk_gb']} GB container disk, no network volume; an A100 only after a "
                         "measured L40S out-of-memory and the maintainer's approval"),
            "not_counted": ["the hybrid's untrained init (on the relay already)", "the pack and the teacher",
                            "the comparator Q24 + MOS seed 20260726's sealed scores (reused, never regenerated)",
                            "the closed kinds' remainders (void)"],
            "authorizes": "nothing"}


def robust_proposal(q: dict, root: Path = C.REPO) -> dict:
    t, f = q["terms"], q["funding"]
    cap = float(t["cap"]["all_in_usd"])
    live = f.get("live") or {}
    return {"schema": "aadistill.dmr1.proposal/v1", "study": "MOI", "status": "proposed", "recorded_utc": C.utc(),
            "gpus": {"NVIDIA L40S": t["price_per_hour"]}, "decision": "PENDING", "granted_by": "nobody",
            "teardown_reserve_usd": TEARDOWN_RESERVE_USD,
            "authorizes": "nothing: a proposal; the maintainer's grant decides",
            "kind": t["kind"], "gpu_count_max": 1, "project_cumulative_cap_usd": live.get("project_cap_usd"),
            "scope": ("ONE training session of the robust MOS recovery recipe: the hybrid (moi_ffn4864_q24_u28, seed "
                      "20260726) from its adopted untrained init, 9,701 steps of 0.25 CE + KD + 7.2 x the robust MOS "
                      "(the frozen exclusion), the final durable and evaluated in both modes; a later attempt resumes "
                      "from the recipe's own durable save point (failure recovery only)"),
            "ceiling_usd": cap, "per_session_hard_cap_usd": cap,
            "ceiling_rule": "the session's cap is the kind's CUMULATIVE ceiling over every attempt",
            "kinds": {t["kind"]: {"per_arm": {t["arm"]: {
                "driver_minutes": t["driver_minutes"], "unit_deadline_hours": t["driver_terms"]["unit_deadline_hours"],
                "expected_usd": t["expected_usd"], "per_session_hard_cap_usd": cap,
                "max_price_per_pod_hour": t["price_per_hour"], "attempt_rule": t["attempt_rule"]}}}},
            "hardware": q["hardware"], "terms": t, "funding": f, "storage": q["storage"]}


#: the prep driver's parts a durable, legal init no longer needs (the build, its gates and reload, its relay copy)
BUILD_PARTS = ("teacher_load_materialize_keep_save", "q24_gates", "recurrent_reload_and_layout", "relay_put_verify")


def prep_state(root: Path = C.REPO) -> dict:
    """What the prep request still owes, from the records (module docstring): ``owed`` is ``nothing``, ``analysis``
    (a COMPLETE session: adopt, analyze, freeze at $0), ``measurement`` (a durable legal init not adopted: the smoke
    check, the calibration and the engineering) or ``everything``."""
    from stages.multi_operator_initialization import calibration as CAL
    from stages.multi_operator_initialization import inits as I
    from stages.multi_operator_initialization import prep_driver as PD
    arm, kind = C.hybrid_arm(root), C.kinds(root)["prep"]
    ap = Path(root) / I.adopted_path(arm)
    adopted = ap.is_file()
    adopted_bad = I.record_problems(arm, C.read_json(ap), root) if adopted else None
    frozen = (Path(root) / C.rel(C.COEFFICIENT)).is_file()
    frozen_bad = CAL.coefficient_problems(root) if frozen else None
    runs = []
    rd = Path(root) / C.rel(C.LOGS) / "runs"
    for d in sorted(rd.iterdir()) if rd.is_dir() else []:
        f = d / "closeout" / "session_completion.json"
        if f.is_file() and C.read_json(f).get("kind") == kind:
            runs.append({"run": d.name, "status": C.read_json(f).get("status")})
    persisted = []
    store = C.local_store()
    for rp in sorted(store.glob(f"*/store/out/{arm}/init_record.json")) if store.is_dir() else []:
        rec = C.read_json(rp)
        bad = [b for b in I.record_problems(arm, rec, root, smoke=PD._SMOKE_PLACEHOLDER) if "smoke" not in b]
        persisted.append({"record": str(rp), "run": rec.get("run_id"), "legal_but_for_the_smoke_check": not bad,
                          "problems": bad, "relay_bytes": int(sum(sum(int(b) for b in (r.get("bytes") or {}).values())
                                                                  for r in (rec.get("relay") or {}).values()))})
    if adopted and not adopted_bad and frozen and not frozen_bad:
        owed = "nothing"
    elif any(r["status"] == "COMPLETE" for r in runs):
        owed = "analysis"
    elif any(x["legal_but_for_the_smoke_check"] for x in persisted) or (adopted and not adopted_bad):
        owed = "measurement"
    else:
        owed = "everything"
    return {"owed": owed, "adopted": adopted, "adopted_problems": adopted_bad, "frozen": frozen,
            "frozen_problems": frozen_bad, "sessions": runs, "persisted_inits": persisted,
            "rule": "nothing: no prep request; analysis: $0 on the dev box; measurement: the build, its gates and its "
                    "relay copy are not priced again (the init is durable), its relay bytes already in the live usage; "
                    "everything: the whole session"}


def prep_measured(root: Path = C.REPO) -> dict:
    """This kind's own measured parts and recorded spend, from its committed runs (``runs/<run>/evidence``: the
    driver's report and status markers; ``closeout/outcome.json``): the contract and host gate (report start ->
    HOST_OK) and the fetch (HOST_OK -> INPUTS_FETCHED), the latest attempt that reached each; and every attempt's
    recorded all-in cost, which the kind's cumulative ceiling already carries."""
    parts, spent = {}, []
    rd = Path(root) / C.rel(C.LOGS) / "runs"
    for d in sorted(rd.glob(f"{C.kinds(root)['prep']}_*")) if rd.is_dir() else []:
        o = d / "closeout" / "outcome.json"
        if o.is_file():
            spent.append({"run": d.name, "usd": float((C.read_json(o).get("money") or {}).get("all_in_usd") or 0.0),
                          "status": C.read_json(o).get("status")})
        rp, sp = d / "evidence" / "report.json", d / "evidence" / "driver.status"
        if not (rp.is_file() and sp.is_file()):
            continue
        ms = _markers(sp) if any("MARKER:" in x for x in sp.read_text().splitlines()) else {}
        if not ms:
            ms = {ln.split("MARKER:", 1)[1].strip(): _utc(ln.split()[0]) for ln in sp.read_text().splitlines()
                  if "MARKER:" in ln}
        start = _utc(C.read_json(rp)["started_utc"])
        if "HOST_OK" in ms:
            parts["contract_and_host"] = {"minutes": round((ms["HOST_OK"] - start) / 60, 2), "run": d.name}
        if "HOST_OK" in ms and "INPUTS_FETCHED" in ms:
            parts["fetch_q24_init_and_pack"] = {"minutes": round((ms["INPUTS_FETCHED"] - ms["HOST_OK"]) / 60, 2),
                                                "run": d.name}
    return {"parts": parts, "attempts": spent, "spent_usd": round(sum(x["usd"] for x in spent), 4)}


def prep_terms(p: float, root: Path = C.REPO, state: dict | None = None) -> dict:
    """The prep session on one L40S (module docstring), priced for what `prep_state` says is owed."""
    state = state or prep_state(root)
    from shared.study_engineering import DISK_USD_PER_GB_MONTH
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    d = Path(root) / MOS_DIAG
    scr = Path(C.read_json(d / "closeout/session_completion.json")["scr"])
    ms = _markers(scr / "store/driver.status")
    created = float(C.read_json(d / "runtime/session.json")["start"]["start_epoch"])
    out = scr / "store/out/module_output_supervision"
    recs = [C.read_json(f) for f in sorted((out / "records").glob("step_*.json"))]
    passes_s = [sum(float(v["seconds"]) for v in r["passes"].values()) for r in recs]
    eng = C.read_json(out / "engineering.json")["cases"]
    mod_steps = [s["seconds"] for k in ("module_typical", "module_worst") for s in eng[k]["steps"]]
    st = C.read_json(Path(root) / C.rel(C.STRUCTURE))["hybrid"]
    ratio = st["estimates"]["step"]["training_flops_ratio_to_q24_mos"]
    fb = C.read_json(Path(root) / FAA_BUILD / "evidence/faa_ffn3200_q24/records/build.json") \
        if (Path(root) / FAA_BUILD / "evidence/faa_ffn3200_q24/records/build.json").is_file() else None
    frec = C.read_json(Path(root) / FAA_BUILD / "evidence/faa_ffn3200_q24/init_record.json")
    build_s = (_utc(fb["finished_utc"]) - _utc(fb["started_utc"]) - float((fb.get("state_evaluation") or {})
                                                                          .get("seconds") or 0)) if fb else 120.0
    smoke = C.read_json(Path(root) / FAA_BUILD / "evidence/faa_ffn3200_q24/checks/vllm_smoke.json")
    relay_s = sum(float(v.get("upload_seconds") or 0) + float(v.get("verify_seconds") or 0)
                  for v in frec["relay"].values())
    parts = {**{k: v for k, v in PREP_ASSUMED.items()},
             "fetch_q24_init_and_pack": round((ms["FETCHED"] - ms["PREFLIGHT_OK"]) / 60, 2),
             "teacher_load_materialize_keep_save": round((8.9 + build_s) / 60, 2),
             "relay_put_verify": round(relay_s / 60, 2),
             "vllm_smoke_recurrent": round(float(smoke["seconds"]) * 1.5 / 60, 2),
             "calibration_load": round((ms["LOADED"] - ms["FETCHED"]) / 60, 2),
             "calibration_passes_8_batches": round(sum(passes_s) * ratio / 60, 2),
             "engineering_typical_and_worst": round((sum(mod_steps) * ratio + 2 * 60.0) / 60, 2)}
    own = prep_measured(root)
    for k, x in own["parts"].items():                 #: this kind's own measurement replaces a borrowed or assumed one
        parts[k] = x["minutes"]
    if state["owed"] == "measurement":
        for k in BUILD_PARTS:
            parts.pop(k, None)
        #: the durable init fetched from its verified relay copy: the Q24 init's measured fetch, by bytes
        q24 = C.read_json(C.source_path("q24_init_record", root))["relay"]["init"]["bytes"]
        init_b = int(st["final"]["checkpoint_bytes"]["init_bf16"])
        parts["fetch_durable_init"] = round(parts["fetch_q24_init_and_pack"] * init_b / sum(int(v) for v in q24.values()),
                                            2)
    if state["owed"] in ("nothing", "analysis"):
        return {"kind": C.kinds(root)["prep"], "owed": state["owed"], "state": state, "gpus": 1, "price_per_hour": p,
                "own_measurements": prep_measured(root),
                "parts_minutes_expected": {}, "driver_minutes": 0.0, "expected_usd": 0.0,
                "cap": {"all_in_usd": 0.0, "hard_terminate_minutes": 0.0, "disk_gb": 0},
                "rule": "nothing to measure on a GPU: no prep request (a completed session's cost is in the committed "
                        "total; its evidence is on the dev box)"}
    expected = round(sum(parts.values()), 1)
    driver = round(expected * BOUND_FACTOR, 1)
    at = S.launcher_pricing(L.VARIANT, L.Authorization, C.kinds(root)["prep"], None, p)(driver)
    setup = (ms["SETUP_DONE"] - created) / 60
    disk = int(C.round_doc(root)["gpu"]["container_disk_gb"]["prep"])
    rate = p + disk * DISK_USD_PER_GB_MONTH / (24 * 30.4375)
    exp_min = setup + expected + CLOSEOUT_MINUTES
    return {"kind": C.kinds(root)["prep"], "owed": state["owed"], "state": state, "gpus": 1, "price_per_hour": p,
            "container_disk_gb": disk, "parts_minutes_expected": parts, "own_measurements": own,
            "basis": {"measured": [f"{MOS_DIAG.rsplit('/', 1)[1]}: setup {setup:.1f} min, fetch, load, four gradient "
                                   f"passes per batch ({min(passes_s):.1f}-{max(passes_s):.1f} s), the term's "
                                   f"engineering steps", f"{FAA_BUILD.rsplit('/', 1)[1]}: Q24's build "
                                   f"{build_s:.0f} s without its state evaluation, relay put + verify {relay_s:.1f} s, "
                                   f"vLLM smoke {smoke['seconds']} s"],
                      "derived": f"the passes and steps x the hybrid's training-FLOPs ratio {ratio} to Q24; the smoke "
                                 "x 1.5 (the recurrent plugin)",
                      "assumed": PREP_ASSUMED},
            "driver_minutes_expected": expected, "bound_factor": BOUND_FACTOR, "driver_minutes": driver,
            "expected_minutes_billed": round(exp_min, 1), "expected_usd": round(exp_min / 60 * rate, 2),
            "cap": {"hard_terminate_minutes": round(at["plan"].hard_terminate_minutes, 1),
                    "disk_gb": at["launch"].disk_gb, **at["all_in"]}}


def presence(rec: dict, tree: dict | None) -> dict:
    """A durable record's relay copies against the LIVE listing (`relay_tree`, the relay's own LFS identities): every
    file it binds present at its prefix, a weights file's LFS sha256 the record's, every other file's size the
    record's. ``status`` PRESENT only then; MISSING / MISMATCH name what is absent or other; UNVERIFIED when no listing
    was read (never taken as present)."""
    if tree is None:
        return {"status": "UNVERIFIED", "why": "no live relay listing was read: never counted as present"}
    missing, other, present_bytes = [], [], 0
    for g, r in (rec.get("relay") or {}).items():
        for k, sha in (r.get("files_sha256") or {}).items():
            q = f"{r['prefix']}/{k}"
            x = tree.get(q)
            if x is None:
                missing.append(q)
                continue
            present_bytes += int(x["size"])
            if (k.endswith(".safetensors") and x["oid"] != sha) or (
                    not k.endswith(".safetensors") and int(x["size"]) != int((r.get("bytes") or {}).get(k, -1))):
                other.append(q)
    status = "PRESENT" if not missing and not other and rec.get("relay") else ("MISMATCH" if other else "MISSING")
    return {"status": status, "missing": missing, "other_identity": other, "present_bytes": present_bytes,
            "rule": "the record's files at their prefix in the live listing; weights by LFS sha256, the rest by size"}


def init_bytes(root: Path = C.REPO, state: dict | None = None, tree: dict | None = None) -> dict:
    """The hybrid init's relay bytes and whether they are on the relay NOW: a legal durable record (adopted, or
    persisted by a prep session) counts as already written only when the live listing shows every file it binds at
    its identity (`presence`); a missing, other or unverifiable copy is reported and the init counted as a write still
    to come. With no legal record: derived (``structure.json``: 2P, the config and mapping bounded by 4 MiB)."""
    from stages.multi_operator_initialization import inits as I
    state = state or prep_state(root)
    arm = C.hybrid_arm(root)
    ap = Path(root) / I.adopted_path(arm)
    seen = []
    for rp, src in ([(ap, "the adopted init record")] if ap.is_file() and not state["adopted_problems"] else []) + [
            (Path(x["record"]), "a prep session's durable init record") for x in state["persisted_inits"]
            if x["legal_but_for_the_smoke_check"]]:
        rec = C.read_json(rp)
        b = int(sum(sum(int(v) for v in (r.get("bytes") or {}).values()) for r in (rec.get("relay") or {}).values()))
        pres = presence(rec, tree)
        seen.append({"record": str(rp), "presence": pres})
        if pres["status"] == "PRESENT":
            return {"bytes": b, "on_relay": True, "source": f"MEASURED: {src} ({rp}), its copy verified in the live "
                                                            "listing", "records": seen}
    st = C.read_json(Path(root) / C.rel(C.STRUCTURE))["hybrid"]["final"]
    return {"bytes": int(st["checkpoint_bytes"]["init_bf16"]) + 4 * (1 << 20), "on_relay": False,
            "source": "DERIVED: structure.json :: hybrid.final.checkpoint_bytes.init_bf16 + 4 MiB (config and mapping)",
            "records": seen,
            "note": "a durable record whose copy is not verified present now is reported here, never counted as there"}


def relay_need(root: Path = C.REPO, state: dict | None = None, tree: dict | None = None) -> dict:
    """What each request adds to the relay: the prep session the hybrid's init with its own margin (nothing when the
    init is on the relay already); the pair the two rotations under the relay lock (`depth_merge.session.
    pair_relay_need`, first runs), each object at its admission size, with one registered margin. After the prep the
    pair is read against the headroom less the init's BYTES, never less the prep's margin as well. The Q24 init, the
    pack and every existing final are on the relay already: never counted again."""
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import plans as P
    ib = init_bytes(root, state, tree)
    plans = {C.hybrid_arm(root): C.read_json(P.hybrid_formal_path() if P.hybrid_formal_path().is_file()
                                             else P.hybrid_expected_path()),
             C.seed2(root)["name"]: C.read_json(P.seed2_path())}
    needs = {}
    for a, pl in plans.items():
        u = pl["units"][0]["bytes"]
        needs[a] = S.training_relay_need(a, pl, {}, {"save_point": int(u["save_point"]), "final_fp32": int(u["final"]),
                                                     "init_bf16": int(u["init"])})
    margin = max(int(n["margin_bytes"]) for n in needs.values())
    pair = S.pair_relay_need(needs, margin)
    prep_add = 0 if ib["on_relay"] else ib["bytes"]
    prep_admit = 0 if ib["on_relay"] else L.init_relay_bytes()
    return {"init": ib, "prep_bytes": prep_add, "prep_gib": round(prep_add / GIB, 2),
            "prep_admission_bytes": prep_admit,
            "prep_admission_rule": "the prep kind's relay admission (`launch.init_relay_bytes`: the init, its config and "
                                   "mapping and a 1 GiB margin), applied before the upload only",
            "pair": {k: pair[k] for k in ("rotation_bytes", "finals_bytes", "peak_bytes", "margin_bytes",
                                          "need_bytes", "need_gib", "unlocked_need_gib", "rule")},
            "per_arm_need_gib": {a: n["need_gib"] for a, n in needs.items()},
            "after_the_round": {"kept": "both finals (fp32, ~8.1 GB each) on the relay, as MOS's final; every save point "
                                        "removed; the hybrid's init (4.0 GB) kept as the current experiment's init",
                                "added_bytes": int(sum(int(pl["units"][0]["bytes"]["final"]) for pl in plans.values())
                                                   + prep_add)}}


def disk_inputs(root: Path = C.REPO) -> dict:
    """The container-disk objects in bytes, each from its record where one exists (module docstring)."""
    from stages.multi_operator_initialization import prep_driver as PD
    t = C.read_json(Path(root) / PD.TEACHER_IDENTITY)
    setup = PD.setup_disk_measured(root)
    q24 = C.read_json(C.source_path("q24_init_record", root))["relay"]["init"]["bytes"]
    hy = C.read_json(Path(root) / C.rel(C.STRUCTURE))["hybrid"]["final"]["checkpoint_bytes"]
    q = C.read_json(C.source_path("training_plan", root))["units"][0]["bytes"]
    fin = C.read_json(Path(root) / RUNS["q24_mos"][0] / f"evidence/{RUNS['q24_mos'][1]}/final.json")["bytes"]
    ib = init_bytes(root)
    return {
        "setup": {"bytes": int(setup["value"]), "source": setup["source"]},
        "teacher_inside_setup": {"bytes": int(sum(int(x["size_bytes"]) for x in t["weight_shards"])),
                                 "source": f"MEASURED: {PD.TEACHER_IDENTITY} :: weight_shards -- setup downloads it, so "
                                           "it is INSIDE the setup term and never added beside it"},
        "q24_init": {"bytes": int(sum(int(v) for v in q24.values())),
                     "source": "MEASURED: FAA's Q24 init record :: relay.init.bytes"},
        "hybrid_init": {"bytes": ib["bytes"], "source": ib["source"]},
        "hybrid_save_point": {"bytes": int(hy["save_point"]),
                              "source": "DERIVED: structure.json (4P + 8T, the trainer's save point)"},
        "hybrid_final": {"bytes": int(hy["final_fp32"]), "source": "DERIVED: structure.json (4P)"},
        "q24_save_point": {"bytes": int(q["save_point"]), "source": "MOS's frozen plan :: units.0.bytes.save_point"},
        "q24_final": {"bytes": int(sum(int(v) for v in fin.values())),
                      "source": f"MEASURED: {RUNS['q24_mos'][0]} :: evidence/{RUNS['q24_mos'][1]}/final.json bytes"},
        "evaluation_working_set": {"bytes": 5 * 10 ** 9,
                                   "source": "ASSUMED: 5 GB per arm (the engine's caches and the evaluation's records)"}}


def container_disk(t: dict, root: Path = C.REPO) -> dict:
    """The pair pod's disk peak against its registered Container Disk (bytes throughout): setup's measured footprint
    once (it holds the teacher's weights: one shared, read-only copy, never counted a second time); per arm its init,
    two save points during a handoff, its final twice (the trainer's and the evaluation package) and the evaluation's
    working set. The prep pod's: the prep driver's own disk plan (`prep_driver.resource_plan`)."""
    from stages.multi_operator_initialization import prep_driver as PD
    inp = disk_inputs(root)
    x = {k: v["bytes"] for k, v in inp.items()}
    arm = {C.hybrid_arm(root): x["hybrid_init"] + 2 * x["hybrid_save_point"] + 2 * x["hybrid_final"]
           + x["evaluation_working_set"],
           C.seed2(root)["name"]: x["q24_init"] + 2 * x["q24_save_point"] + 2 * x["q24_final"]
           + x["evaluation_working_set"]}
    pair_peak = x["setup"] + sum(arm.values())
    one = {a: x["setup"] + v for a, v in arm.items()}
    plan = PD.resource_plan(root)["disk"]
    reg = C.round_doc(root)["gpu"]["container_disk_gb"]
    return {"inputs": inp,
            "pair": {"peak_bytes": pair_peak, "peak_gb": round(pair_peak / 1e9, 1), "registered_gb": reg["train_pair"],
                     "per_arm_gb": {a: round(v / 1e9, 1) for a, v in arm.items()},
                     "fits": pair_peak <= int(reg["train_pair"]) * 10 ** 9},
            "one_arm": {a: {"peak_gb": round(v / 1e9, 1), "registered_gb": reg["train_one_arm"],
                            "fits": v <= int(reg["train_one_arm"]) * 10 ** 9} for a, v in one.items()},
            "prep": {"peak_bytes": plan["quota_need_bytes"], "peak_gb": round(plan["quota_need_bytes"] / 1e9, 1),
                     "registered_gb": reg["prep"], "fits": plan["quota_need_bytes"] <= int(reg["prep"]) * 10 ** 9,
                     "from": "prep_driver.resource_plan :: disk.quota_need_bytes"},
            "rule": "bytes throughout (GB = 10^9 bytes only when printed); each object's size from its record where one "
                    "exists, else derived or assumed as labelled in inputs"}


FAA_TRAIN = "logs/stages/stage-1/ffn_attention_allocation/runs/faa_train_20261223_170329/evidence"
#: the relay objects that could make room for the pair (no other object qualifies: the Q24 init is the second seed's
#: input, the wheelhouses are setup's, the permanent controls and the 0.6B initialization are protected by the relay
#: tools, the rest are evidence): what keeps each, the options, and its object for the verified relocation tool
#: (`scripts/maintenance/consolidation/relocate_dms_option_a.py`: its sealed record, retention record and place)
RELAY_CANDIDATES = {
    "faa_q8_final": {
        "prefix": "durable/stage1_ffn_attention_allocation/faa_ffn4480_q8/faa_ffn4480_q8-s20260726",
        "what": "FAA Q8 final (269b8f18...)", "keep": "none: FAA complete; Q8 measured below the central arm and Q24; no "
                                                      "keep decision and no declared consumer found",
        "options": ["relocate to the dev box (place only)",
                    "retire under AGENTS.md 2.5 after the consumer audit, with its tombstone"],
        "object": {"name": "FAA Q8 final (faa_ffn4480_q8-s20260726; fp32)",
                   "sealed": f"{FAA_TRAIN}/faa_ffn4480_q8/faa_ffn4480_q8-s20260726/final.json", "key": None,
                   "retention": "logs/stages/stage-1/ffn_attention_allocation/storage/finals_faa_ffn4480_q8.json",
                   "product": "faa_ffn4480_q8-s20260726/final", "store": "~/aad-artifacts/stage1_ffn_attention_allocation",
                   "weights": "model.safetensors", "config": "config.json", "sha256_prefix": "269b8f18",
                   "producer_run": "faa_train_20261223_170329", "experiment": "ffn_attention_allocation",
                   "results": "logs/stages/stage-1/ffn_attention_allocation/results"}},
    "faa_q8_init": {
        "prefix": "durable/stage1_ffn_attention_allocation/faa_ffn4480_q8/init",
        "what": "FAA Q8 untrained init (b1476de5...)",
        "keep": "none: FAA complete; no Q8 second seed or follow-up registered",
        "options": ["relocate to the dev box", "retire under 2.5"],
        "object": {"name": "FAA Q8 untrained init (faa_ffn4480_q8; bf16)",
                   "sealed": "logs/stages/stage-1/ffn_attention_allocation/inits/faa_ffn4480_q8/init_record.json",
                   "key": "relay.init",
                   "retention": "logs/stages/stage-1/ffn_attention_allocation/storage/init_faa_ffn4480_q8.json",
                   "product": "faa_ffn4480_q8/init", "store": "~/aad-artifacts/stage1_ffn_attention_allocation",
                   "weights": "init/model.safetensors", "config": "init/config.json", "sha256_prefix": "b1476de5",
                   "producer_run": "faa_build_20261223_160231", "experiment": "ffn_attention_allocation",
                   "results": "logs/stages/stage-1/ffn_attention_allocation/inits/faa_ffn4480_q8/init_record.json"}},
    "faa_q24_final": {
        "prefix": "durable/stage1_ffn_attention_allocation/faa_ffn3200_q24/faa_ffn3200_q24-s20260726",
        "what": "FAA Q24 final (8ff9cf7d...)", "keep": "KEPT by the maintainer (MOS closeout 2026-12-27)",
        "options": ["relocate to the dev box (place only, verified)"],
        "object": {"name": "FAA Q24 final (faa_ffn3200_q24-s20260726; fp32)",
                   "sealed": f"{FAA_TRAIN}/faa_ffn3200_q24/faa_ffn3200_q24-s20260726/final.json", "key": None,
                   "retention": "logs/stages/stage-1/ffn_attention_allocation/storage/finals_faa_ffn3200_q24.json",
                   "product": "faa_ffn3200_q24-s20260726/final", "store": "~/aad-artifacts/stage1_ffn_attention_allocation",
                   "weights": "model.safetensors", "config": "config.json", "sha256_prefix": "8ff9cf7d",
                   "producer_run": "faa_train_20261223_170329", "experiment": "ffn_attention_allocation",
                   "results": "logs/stages/stage-1/ffn_attention_allocation/results"}},
    "mos_s1_final": {
        "prefix": "durable/stage1_module_output_supervision/mos_q24/mos_q24-s20260726",
        "what": "Q24 + MOS seed 1 final (e4175b18...)",
        "keep": "KEPT by the maintainer (MOS closeout 2026-12-27); this round reads its sealed sets, not its bytes",
        "options": ["relocate to the dev box (place only, verified)"],
        "object": {"name": "Q24 + MOS seed-20260726 final (mos_q24-s20260726; fp32)",
                   "sealed": "logs/stages/stage-1/module_output_supervision/runs/mos_train_20261226_185111/evidence/"
                             "mos_q24-s20260726/final.json", "key": None,
                   "retention": "logs/stages/stage-1/module_output_supervision/storage/finals_mos_q24.json",
                   "product": "mos_q24-s20260726/final", "store": "~/aad-artifacts/stage1_module_output_supervision",
                   "weights": "model.safetensors", "config": "config.json", "sha256_prefix": "e4175b18",
                   "producer_run": "mos_train_20261226_185111", "experiment": "module_output_supervision",
                   "results": "logs/stages/stage-1/module_output_supervision/results/mos_analysis.json"}}}
OPTIONS = {"option_a": {"relocate": ("faa_q8_final", "faa_q8_init", "faa_q24_final", "mos_s1_final"), "retire": ()},
           "option_b": {"relocate": ("faa_q24_final", "mos_s1_final"), "retire": ("faa_q8_final", "faa_q8_init")}}


def relay_tree() -> dict:
    """The relay's HEAD tree, read once (read-only): every file with its LFS object (sha256) and size."""
    import os
    from huggingface_hub import HfApi
    from shared.deployment import MAIN_RELAY
    tok = Path(os.path.expanduser("~/.cache/huggingface/token")).read_text().strip()
    out = {}
    for f in HfApi(token=tok).list_repo_tree(MAIN_RELAY, recursive=True, repo_type="model"):
        size = getattr(f, "size", None)
        if size is None:
            continue
        lfs = getattr(f, "lfs", None)
        out[f.path] = {"oid": getattr(lfs, "sha256", None) if lfs else None, "size": int(lfs.size if lfs else size)}
    return out


def release_of(tree: dict, prefixes) -> dict:
    """What removing every path under ``prefixes`` frees (`relay.remove`'s rule): each LFS object counted ONCE, and
    only when every path that references it is removed; an object a staying path references frees nothing (listed);
    a non-LFS file is git storage, not the LFS quota (its bytes listed, never counted as freed)."""
    prefixes = tuple(prefixes)
    gone = {q for q in tree if any(q == k or q.startswith(k + "/") for k in prefixes)}
    refs: dict = {}
    for q, v in tree.items():
        if v["oid"]:
            refs.setdefault(v["oid"], set()).add(q)
    freed, shared = {}, {}
    for q in sorted(gone):
        o = tree[q]["oid"]
        if o is None:
            continue
        if refs[o] <= gone:
            freed[o] = tree[q]["size"]
        else:
            shared[o] = sorted(refs[o] - gone)[:3]
    return {"paths": len(gone), "listed_bytes": int(sum(tree[q]["size"] for q in gone)),
            "non_lfs_bytes": int(sum(tree[q]["size"] for q in gone if tree[q]["oid"] is None)),
            "unique_lfs_objects": len(set(freed) | set(shared)), "freed_bytes": int(sum(freed.values())),
            "freed_gib": round(sum(freed.values()) / GIB, 3),
            "shared_objects_kept": {o[:16]: v for o, v in shared.items()}}


def round_objects(tree: dict, root: Path = C.REPO, state: dict | None = None) -> dict:
    """Everything under this round's relay root, against the verified records that own it (the adopted or persisted
    init's prefix): an unowned object (a partial upload, a foreign file) is listed and counted at its real size."""
    base = C.round_doc(root)["storage"]["relay_prefix_root"]
    owned = set()
    state = state or prep_state(root)
    from stages.multi_operator_initialization import inits as I
    recs = [Path(x["record"]) for x in state["persisted_inits"]]
    ap = Path(root) / I.adopted_path(C.hybrid_arm(root))
    if ap.is_file():
        recs.append(ap)
    for rp in recs:
        for r in (C.read_json(rp).get("relay") or {}).values():
            owned |= {f"{r['prefix']}/{k}" for k in (r.get("files_sha256") or {})}
    mine = {q: v for q, v in tree.items() if q.startswith(base + "/")}
    stray = {q: v for q, v in mine.items() if q not in owned and not q.endswith("/_record.json")}
    return {"root": base, "paths": len(mine), "bytes": int(sum(v["size"] for v in mine.values())),
            "owned_by_a_record": len(mine) - len(stray), "unowned": {q: v["size"] for q, v in sorted(stray.items())},
            "unowned_bytes": int(sum(v["size"] for v in stray.values())),
            "rule": "in the live usage at their real size; an unowned object is never assumed freeable"}


def relocation_dry_run(names) -> dict:
    """The verified relocation tool's own plan for these objects (read-only: their sealed manifests, the relay's LFS
    sha256 of every path, the dev box's free space against its reserve); nothing fetched, moved or removed."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "relocate_dms_option_a", C.REPO / "scripts/maintenance/consolidation/relocate_dms_option_a.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    try:
        got = mod.plan({n: RELAY_CANDIDATES[n]["object"] for n in names})
    except SystemExit as exc:
        return {"ok": False, "refused": str(exc)}
    got["ok"] = all(r["relay"]["weights_lfs_sha256_match"] and r["relay"]["present"] == r["relay"]["paths"]
                    for r in got["objects"])
    got["tool"] = "scripts/maintenance/consolidation/relocate_dms_option_a.py :: plan (its dry run)"
    got["not_done"] = "--fetch / --retire never run here; each object's own decision names it before either runs"
    return got


def dev_box_writes(root: Path = C.REPO, state: dict | None = None) -> dict:
    """Per kind, the evidence already written to the dev box (MEASURED: the bytes under the local store of its
    sessions, in the live free space already) and what is still to be written (its bound, `session.evidence_bound_gib`,
    while a session of the kind is still owed; nothing once it is not): a prep that is COMPLETE, adopted or analyzed
    owes no more writes; one not run or not complete owes a session's bound."""
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    state = state or prep_state(root)
    store = C.local_store()
    out = {}
    for role, kind in C.kinds(root).items():
        runs = [d for d in sorted(store.iterdir()) if d.is_dir() and d.name.startswith(kind + "_")] \
            if store.is_dir() else []
        written = int(sum(q.stat().st_size for d in runs for q in d.rglob("*") if q.is_file() and not q.is_symlink()))
        owed = (state["owed"] not in ("nothing", "analysis")) if role == "prep" else True
        out[kind] = {"sessions_on_disk": [d.name for d in runs], "written_bytes": written,
                     "still_to_write_bytes": int(S.evidence_bound_gib(kind, L.VARIANT) * GIB) if owed else 0,
                     "rule": "written: measured, already in the live free space; still to write: the kind's evidence "
                             "bound while a session of it is owed"}
    return out


def storage_plan(relay_live: dict, need: dict, dev: dict, tree: dict, root: Path = C.REPO,
                 state: dict | None = None) -> dict:
    """The relay's and the dev box's space at each stage of the round, the pair's relay shortfall after the prep and
    the options that close it, each freeing what `release_of` counts (module docstring). Nothing moved here."""
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    head0, used0, free0 = int(relay_live["headroom_bytes"]), int(relay_live["used_bytes"]), int(dev["free_bytes"])
    prep_add = int(need["prep_bytes"])
    pair_need = int(need["pair"]["need_bytes"])
    after_prep = head0 - prep_add
    short = pair_need - after_prep
    rows = []
    for k, c in RELAY_CANDIDATES.items():
        r = release_of(tree, [c["prefix"]])
        rows.append({"name": k, "prefix": c["prefix"], "what": c["what"], "keep": c["keep"], "options": c["options"],
                     **{x: r[x] for x in ("paths", "listed_bytes", "unique_lfs_objects", "freed_bytes", "freed_gib",
                                          "shared_objects_kept")}})
    state = state or prep_state(root)
    ev = dev_box_writes(root, state)
    pk, tk = C.kinds(root)["prep"], C.kinds(root)["train"]
    fut = {pk: ev[pk]["still_to_write_bytes"], tk: ev[tk]["still_to_write_bytes"]}
    reserve = int(L.DEV_BOX_RESERVE_BYTES)
    opts = {}
    for name, o in OPTIONS.items():
        rel = release_of(tree, [RELAY_CANDIDATES[k]["prefix"] for k in (*o["relocate"], *o["retire"])])
        dry = relocation_dry_run(o["relocate"])
        to_dev = int(sum(int(r["to_fetch_bytes"]) for r in dry.get("objects") or [])) if dry.get("ok") is not None \
            else None
        if to_dev is None or not dry.get("objects"):
            to_dev = int(sum(next(r["listed_bytes"] for r in rows if r["name"] == k) for k in o["relocate"]))
        dev_after = free0 - to_dev
        stages = {
            "now": {"relay_used_gib": round(used0 / GIB, 2), "relay_headroom_gib": round(head0 / GIB, 2),
                    "dev_box_free_gib": round(free0 / GIB, 2)},
            "after_prep": {"relay_headroom_gib": round(after_prep / GIB, 2),
                           "dev_box_free_gib": round((free0 - fut[pk]) / GIB, 2)},
            "after_storage_option": {"relay_headroom_gib": round((after_prep + rel["freed_bytes"]) / GIB, 2),
                                     "dev_box_free_gib": round((dev_after - fut[pk]) / GIB, 2)},
            "pair_peak": {"relay_headroom_left_gib": round((after_prep + rel["freed_bytes"] - pair_need) / GIB, 2),
                          "dev_box_free_left_gib": round((dev_after - fut[pk] - fut[tk]) / GIB, 2)},
            "after_the_round": {"relay_headroom_gib": round((after_prep + rel["freed_bytes"]
                                                             - int(need["after_the_round"]["added_bytes"])
                                                             + prep_add) / GIB, 2)}}
        opts[name] = {"relocate": list(o["relocate"]), "retire": list(o["retire"]), "release": rel,
                      "slack_gib": round((rel["freed_bytes"] - short) / GIB, 2), "closes_the_gap": rel["freed_bytes"] >= short,
                      "to_dev_box_bytes": to_dev, "dev_box_free_after_gib": round(dev_after / GIB, 2),
                      "dev_box_keeps_reserve": dev_after - fut[pk] - fut[tk] >= reserve,
                      "stages": stages, "relocation_dry_run": dry}
    return {"headroom_now_gib": round(head0 / GIB, 2), "prep_adds_gib": round(prep_add / GIB, 2),
            "headroom_after_prep_gib": round(after_prep / GIB, 2), "pair_need_gib": need["pair"]["need_gib"],
            "shortfall_bytes": max(0, short), "shortfall_gib": round(max(0, short) / GIB, 2), "candidates": rows,
            "options": opts, "preferred": "option_a: the dev-box relocation keeps every weight byte (the maintainer's "
                                          "preference: the existing dev-box migration path first)",
            "round_objects": round_objects(tree, root, state), "dev_box_writes": ev,
            "reserves_counted_once": {
                "relay_pair_margin": "the largest arm's registered storage.relay_margin_gib, once, inside pair_need",
                "relay_prep_margin": "launch.init_relay_bytes' 1 GiB: the prep kind's admission before its upload only; "
                                     "after it the pair is read against the init's bytes, not the margin as well",
                "dev_box": f"the {reserve / GIB:.0f} GiB reserve once, beside each kind's evidence STILL TO BE "
                           "WRITTEN (dev_box_writes): a written session's evidence is in the live free space already "
                           "and is never deducted again",
                "pair_peak": "rotation peak (two save points per arm during a handoff, under the relay lock) and the "
                             "finals, per `depth_merge.session.pair_relay_need`"},
            "not_done": "nothing is moved, retired or bought in this round; the maintainer chooses; the relay's headroom "
                        "is read live again at every issue and launch"}


def funding(t: dict, pos: dict | None, root: Path = C.REPO) -> dict:
    owed = t["prep"].get("owed") not in ("nothing", "analysis")
    prep = (float(t["prep"]["cap"]["all_in_usd"]) + TEARDOWN_RESERVE_USD) if owed else 0.0
    spent = float((t["prep"].get("own_measurements") or {}).get("spent_usd") or 0.0)
    from shared import study_engineering as SE
    from stages.multi_operator_initialization import launch as L
    try:                                       #: the grant as the issuer reads it: its supplement applied
        ceiling = float(SE.grant(L.STUDY, Path(root), kind=C.kinds(root)["prep"])["ceiling_usd"])
    except SE.AuthorizationError:
        ceiling = None
    cum = round(spent + (float(t["prep"]["cap"]["all_in_usd"]) if owed else 0.0), 4)
    train = float(t["train"]["cap"]["all_in_usd"]) + TEARDOWN_RESERVE_USD
    out = {"prep_need_usd": round(prep, 4), "train_need_usd": round(train, 4), "both_usd": round(prep + train, 4),
           "prep_owed": t["prep"].get("owed"),
           "prep_kind": {"spent_usd": spent, "next_attempt_cap_usd": float(t["prep"]["cap"]["all_in_usd"]) if owed
                         else 0.0, "cumulative_need_usd": cum, "granted_ceiling_usd": ceiling,
                         "ceiling_gap_usd": None if ceiling is None else round(max(0.0, cum - ceiling), 4),
                         "rule": "the kind's cumulative ceiling carries every attempt's recorded cost: the next "
                                 "attempt's cap at the registered bound plus what was spent, against the grant"},
           "rule": "each request's cap (the launcher's all-in at its driver-minute bound) + the $1.00 teardown reserve; "
                   "a prep that owes nothing on a GPU needs nothing (a completed session's cost is in committed); the "
                   "closed mos_train kind's remainder funds nothing"}
    if pos:
        left, bal = float(pos["project_remaining_usd"]), float(pos.get("balance_usd") or 0.0)
        out.update(live={k: pos.get(k) for k in ("fetched_utc", "provider_billed_usd", "committed_usd",
                                                 "project_cap_usd", "project_remaining_usd", "balance_usd",
                                                 "account_pods", "account_volumes")},
                   prep_fits_cap=prep <= left, prep_fits_balance=prep <= bal,
                   shortfall_under_cap_usd=round(max(0.0, prep + train - left), 2),
                   shortfall_against_balance_usd=round(max(0.0, prep + train - bal), 2),
                   project_cap_needed_usd=float(math.ceil(float(pos["committed_usd"]) + prep + train)),
                   expected_both_usd=round(t["prep"]["expected_usd"] + t["train"]["expected_usd"], 2))
    return out


def quote(live: bool = False, root: Path = C.REPO) -> dict:
    from stages.multi_operator_initialization import prep_driver as PD
    p = price()
    state = prep_state(root)
    t = {"prep": prep_terms(p, root, state), "train": train_terms(p, root)}
    pos = None
    tree = relay_tree() if live else None
    storage = {"relay": relay_need(root, state, tree), "container_disk": container_disk(t, root),
               "prep_host_memory": {k: v for k, v in PD.resource_plan(root).items() if k != "inputs"}}
    if live:
        from shared import study_engineering as SE
        from stages.depth_merge import storage as STO
        pos = SE.live_position()
        r = STO.live()
        storage["relay"]["live"] = {k: r[k] for k in ("headroom_gib", "used_gib", "utc")}
        storage["relay"]["live"]["prep_fits"] = r["headroom_bytes"] >= storage["relay"]["prep_admission_bytes"]
        storage["relay"]["live"]["pair_fits_after_prep"] = (r["headroom_bytes"] - storage["relay"]["prep_bytes"]
                                                           >= storage["relay"]["pair"]["need_bytes"])
        dev = STO.dev_box_live()
        storage["relay_plan"] = storage_plan(r, storage["relay"], dev, tree, root, state)
        storage["dev_box"] = {k: dev[k] for k in ("path", "free_gib", "utc", "note")}
    return {"schema": SCHEMA, "computed_utc": C.utc(), "price_bound_usd_per_hour": p, **t,
            "funding": funding(t, pos, root), "storage": storage,
            "not_counted": ["the untrained Q24 init, the pack and the teacher (on the relay / the hub already)",
                            "the comparator's sets and final (sealed, reused)",
                            "the closed mos_train kind's unspent allowance (void)"],
            "authorizes": "nothing"}


def proposals(q: dict, root: Path = C.REPO) -> dict:
    """The two requests as proposals (``plans/proposal_<kind>.json``): what a grant would be written from; status
    proposed, decision PENDING, authorizing nothing. The project cap each names is what its request needs on the live
    position (the prep session fits the current cap; the pair needs it raised)."""
    r = C.round_doc(root)
    p = q["price_bound_usd_per_hour"]
    f = q["funding"]
    live = f.get("live") or {}
    base = {"schema": "aadistill.dmr1.proposal/v1", "study": r["study_id"], "status": "proposed",
            "recorded_utc": q["computed_utc"], "gpus": {"NVIDIA L40S": p}, "decision": "PENDING",
            "granted_by": "nobody", "teardown_reserve_usd": TEARDOWN_RESERVE_USD,
            "authorizes": "nothing: a proposal; the maintainer's grant decides"}
    pr, tr = q["prep"], q["train"]
    cap_now = float(live.get("project_cap_usd") or 1585.0)
    out = {}
    if pr.get("owed") in ("nothing", "analysis"):    #: the prep is done: its proposal stays the record it was
        pass
    else:
        out[pr["kind"]] = {**base, "kind": pr["kind"], "gpu_count_max": 1, "project_cumulative_cap_usd": cap_now,
                       "scope": "ONE prep session: the hybrid's untrained init built from the original teacher (width -> "
                                "depth), gated against Q24's bytes, durable on the relay, smoke-loaded in vLLM; its MOS "
                                "coefficient's gradient passes on MOS's 8 registered batches and its engineering steps "
                                "(memory, step time); nothing trained on, evaluated, selected or uploaded but the init",
                       "ceiling_usd": (f.get("prep_kind") or {}).get("cumulative_need_usd") or pr["cap"]["all_in_usd"],
                       "per_session_hard_cap_usd": pr["cap"]["all_in_usd"],
                       "ceiling_rule": "every attempt inside the one ceiling, the attempts already recorded included "
                                       "(funding.prep_kind); a durable init and a recorded batch are never rebuilt or "
                                       "re-measured (the driver's takeover)",
                       "kinds": {pr["kind"]: {"driver_minutes": pr["driver_minutes"], "expected_usd": pr["expected_usd"],
                                              "per_session_hard_cap_usd": pr["cap"]["all_in_usd"],
                                              "max_price_per_pod_hour": p}},
                       "hardware": f"one NVIDIA L40S, secure cloud, at most ${p:.2f}/h, any datacenter, "
                                   f"{pr['container_disk_gb']} GB container disk, no network volume; the drawn "
                                   "container's memory admitted from the create answer before setup",
                       "terms": pr, "funding": {k: f.get(k) for k in ("prep_need_usd", "prep_fits_cap",
                                                                      "prep_fits_balance", "prep_kind", "live")}}
    out[tr["kind"]] = {**base, "kind": tr["kind"], "gpu_count_max": 2,
                       #: the CURRENT project cap (a grant that raises it records this as project_cap_before_usd, the
                       #: link `derive_budget.latest_project_cap` orders a day's caps by); the cap the request needs apart
                       "project_cumulative_cap_usd": cap_now,
                       "project_cap_needed_usd": f.get("project_cap_needed_usd"),
                       "scope": "ONE pair session: the hybrid (GPU 0) and Q24 + MOS seed 20260801 (GPU 1) on one pod, "
                                "one independent single-GPU trainer each, released together; each final durable and "
                                "evaluated in both modes on its own GPU; a later attempt of an arm that is not done runs "
                                "it alone (--arm), failure recovery only",
                       "ceiling_usd": tr["cap"]["all_in_usd"], "per_session_hard_cap_usd": tr["cap"]["all_in_usd"],
                       "ceiling_rule": "the pair session's cap is the kind's CUMULATIVE ceiling over every attempt",
                       "kinds": {tr["kind"]: {"driver_minutes": tr["driver_minutes"], "expected_usd": tr["expected_usd"],
                                              "per_session_hard_cap_usd": tr["cap"]["all_in_usd"],
                                              "max_price_per_pod_hour": tr["price_per_hour_pod"],
                                              "unit_deadline_hours": tr["unit_deadline_hours"],
                                              "attempt_rule": tr["attempt_rule"],
                                              "per_arm": {a: {"single_arm_cap_usd": c["all_in_usd"],
                                                              "driver_minutes": tr["one_arm_terms"][a]["driver_minutes"],
                                                              "unit_deadline_hours":
                                                                  tr["one_arm_terms"][a]["unit_deadline_hours"]}
                                                          for a, c in tr["one_arm_attempt_caps"].items()}}},
                       "hardware": f"ONE pod with two NVIDIA L40S (one per arm), secure cloud, at most ${p:.2f}/h per "
                                   f"GPU, any datacenter with stock, {tr['container_disk_gb']} GB container disk (a "
                                   "single-arm attempt 150 GB), no network volume; an A100 only after a measured L40S "
                                   "out-of-memory and the maintainer's approval",
                       "terms": tr, "storage": q["storage"],
                       "funding": {k: f.get(k) for k in ("train_need_usd", "both_usd", "shortfall_under_cap_usd",
                                                         "shortfall_against_balance_usd", "project_cap_needed_usd",
                                                         "expected_both_usd", "live")}}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--robust", action="store_true", help="the robust recipe's request only (round 1's quote untouched)")
    a = ap.parse_args(argv)
    if a.robust:
        doc = robust_quote(live=a.live)
        if a.write:
            C.write_json(ROBUST_OUT, doc)
            print(f"wrote {C.rel(ROBUST_OUT)}")
            if a.live:
                prop = C.PLANS / f"proposal_{doc['terms']['kind']}.json"
                C.write_json(prop, robust_proposal(doc))
                print(f"wrote {C.rel(prop)}")
        print(C.dumps({"terms": {k: doc["terms"][k] for k in ("driver_minutes", "expected_minutes_billed",
                                                               "expected_usd", "cap")},
                       "funding": doc["funding"], "storage": doc["storage"]}))
        return 0
    doc = quote(live=a.live)
    if a.write:
        C.write_json(OUT, doc)
        print(f"wrote {C.rel(OUT)}")
        if a.live:
            for kind, prop in proposals(doc).items():
                C.write_json(C.PLANS / f"proposal_{kind}.json", prop)
                print(f"wrote {C.rel(C.PLANS / f'proposal_{kind}.json')}")
    t, f = doc, doc["funding"]
    print(C.dumps({"prep": {k: t["prep"][k] for k in ("driver_minutes", "expected_usd")} | {"cap": t["prep"]["cap"]},
                   "train": {k: t["train"][k] for k in ("driver_minutes", "unit_deadline_hours", "expected_usd",
                                                        "idle_gpu_tail_minutes")} | {"cap": t["train"]["cap"]},
                   "funding": f, "storage": doc["storage"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
