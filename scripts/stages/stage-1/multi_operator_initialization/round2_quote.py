#!/usr/bin/env python3
"""MOI round 2's quote ($0, dev box): every session the three ~1.66B candidates need, priced from MEASURED round-1
sessions and the DERIVED round-2 step times, by the launcher's own pricing, with the funding position, the storage
peaks and the schedule options; and the two kinds' proposals in the form the launcher reads.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/round2_quote.py [--live] [--write]

* **Calibration session** (kind ``moi_r2_prep``, one L40S, the three candidates in turn): the fixed parts (contract,
  host gate, inputs incl. the start, teacher load) once; per candidate the slicing build with its gates, the init's
  durable copy (scaled by bytes), the vLLM smoke check, the full-term passes on the eight registered batches, the robust
  passes (counted for EVERY candidate: whether one has persistent outliers is unknown until it is measured) and the
  engineering steps -- each part the measured round-1 one (``moi_prep_20261228_110428``, ``moi_recal_20261229_201109``:
  the ~2B hybrid, the same 4B teacher forward). Driver minutes = 1.5 x the measured driver parts; the cap is the
  launcher's own all-in at those minutes (`depth_merge.session.launcher_pricing`: its setup allowance, contingency and
  the Container Disk).
* **Training sessions** (kind ``moi_r2_train``, one L40S per candidate): setup, setup-to-train-start (D24 with the engine
  check), the copies by bytes, both evaluations and the session end MEASURED on Q24 + MOS's and the robust hybrid's
  single-arm sessions (the larger of the two per part); the training the DERIVED step x 9,701 (``plans/round2/
  structure.json :: estimates``; the rule's step is the largest reference prediction, the expected cost Q24 + MOS's
  reference). FL's one-arm attempt rule and driver-minute bound (`depth_recurrence.fl_quote`, as the robust recipe's);
  the cap the launcher's all-in at those minutes.
* **Funding**: per session its cap + the $1.00 teardown reserve; each kind its own grant, never a closed kind's
  remainder. **Storage**: the relay's live headroom against each schedule's peak (`depth_merge.session.
  training_relay_need` per candidate; the inits and finished finals held).

Labels: MEASURED (a round-1 session's markers or records), DERIVED (scaled by FLOPs or bytes from measured sessions),
ASSUMED (no analogue). Nothing here grants, issues or launches anything.
"""
from __future__ import annotations

import argparse
import calendar
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.multi_operator_initialization.round2_quote/v2"
OUT = C.RESULTS / "moi_round2_quote.json"


def out_path(rnd=None) -> Path:
    """The round's quote (``results/moi_round<n>_quote.json``)."""
    return C.RESULTS / f"moi_round{_r(rnd).n}_quote.json"


def _r(rnd=None):
    from stages.multi_operator_initialization import rounds as RR
    return rnd if rnd is not None else RR.ROUND2


def sources(rnd=None, root: Path = C.REPO) -> dict | None:
    """A later round's MEASURED references (``round<n>.json :: quote_sources``: the earlier round's prep session and
    its single-arm training sessions); None for round 2 (round 1's sessions, module constants)."""
    from stages.multi_operator_initialization import round2_structure as R2S
    return R2S.round2(root, _r(rnd)).get("quote_sources")
GIB = 2 ** 30
BOUND_FACTOR = 1.5
CLOSEOUT_MINUTES = 10.0
TEARDOWN_RESERVE_USD = 1.0
STEPS = 9701
RUNS = "logs/stages/stage-1/multi_operator_initialization/runs"
PREP_RUN, RECAL_RUN, TRAIN_RUN = ("moi_prep_20261228_110428", "moi_recal_20261229_201109",
                                  "moi_robust_train_20261229_232138")
TRAIN_UNIT = "moi_ffn4864_q24_u28-s20260726"
MEASURED_INIT_BYTES = 4044532736       #: the ~2B hybrid's bf16 init the round-1 prep session copied


def _markers(p: Path) -> dict[str, float]:
    out = {}
    for line in Path(p).read_text().splitlines():
        if "MARKER:" in line:
            t = calendar.timegm(time.strptime(line.split()[0], "%Y-%m-%dT%H:%M:%SZ"))
            out.setdefault(line.split("MARKER:", 1)[1].strip(), float(t))
    return out


def _run(run: str, root: Path) -> tuple[dict, float]:
    rd = Path(root) / RUNS / run
    ms = _markers(rd / "evidence/driver.status")
    created = float(C.read_json(rd / "runtime/session.json")["start"]["start_epoch"])
    return ms, created


def _store_markers(run: str, root: Path) -> tuple[dict, float]:
    """A session's markers from its secured store on the dev box (the closeout's ``scr``) and its start."""
    rd = Path(root) / RUNS / run
    scr = Path(C.read_json(rd / "closeout/session_completion.json")["scr"])
    return _markers(scr / "store/driver.status"), float(C.read_json(rd / "runtime/session.json")["start"]["start_epoch"])


def round_prep_parts(src: dict, root: Path = C.REPO) -> dict:
    """MEASURED minutes of an earlier round's COMPLETE prep session (``src.prep_run``, one fresh session that built,
    smoke-checked, calibrated and measured every candidate in turn): the once-per-session parts, and per part the
    LARGEST of its candidates' (each candidate's part runs from the marker before it); the init's durable copy with
    the reference init's bytes (scaled later by bytes)."""
    from stages.multi_operator_initialization import round2 as R2
    from stages.multi_operator_initialization import rounds as RR
    run = src["prep_run"]
    ms, created = _store_markers(run, root)
    rec = C.read_json(Path(root) / RUNS / run / "governance" / "authorization.json")
    prnd = RR.of_kind((rec.get("stage_conditions") or {}).get("kind"))
    arms = R2.arm_names(root, prnd)
    m = lambda a, b: round((ms[b] - ms[a]) / 60, 2)  # noqa: E731
    per = {k: [] for k in ("build_and_gates", "init_durable_measured", "vllm_smoke", "full_term_passes",
                           "robust_passes", "engineering")}
    prev_build, prev_smoke = "TEACHER_LOADED", "BUILDS_DONE"
    prev_cal = f"SMOKE_PASSED:{arms[-1]}"
    inits = {a: int(R2.arm_entry(a, root)["final"]["checkpoint_bytes"]["init_bf16"]) for a in arms}
    for a in arms:
        per["build_and_gates"].append(m(prev_build, f"BUILT:{a}"))
        per["init_durable_measured"].append(round(m(f"BUILT:{a}", f"PERSISTED:{a}") * max(inits.values()) / inits[a], 2))
        per["vllm_smoke"].append(m(prev_smoke, f"SMOKE_PASSED:{a}"))
        per["full_term_passes"].append(m(prev_cal, f"FULL_PASSES_DONE:{a}"))
        after = f"FULL_PASSES_DONE:{a}"
        if f"ROBUST_PASSES_DONE:{a}" in ms:
            per["robust_passes"].append(m(after, f"ROBUST_PASSES_DONE:{a}"))
            after = f"ROBUST_PASSES_DONE:{a}"
        per["engineering"].append(m(after, f"ENGINEERING_DONE:{a}"))
        prev_build, prev_smoke, prev_cal = f"PERSISTED:{a}", f"SMOKE_PASSED:{a}", f"ENGINEERING_DONE:{a}"
    return {"once": {"setup": round((ms["SETUP_DONE"] - created) / 60, 2),
                     "contract_host_inputs": m("SETUP_DONE", "INPUTS_FETCHED"),
                     "teacher_load": m("INPUTS_FETCHED", "TEACHER_LOADED"),
                     "session_end": m(f"ENGINEERING_DONE:{arms[-1]}", "ALL_DONE")},
            "per_arm": {k: max(v) for k, v in per.items()},
            "per_arm_measured": per, "measured_arms": arms, "init_bytes_measured": max(inits.values()),
            "source": {"prep": f"{RUNS}/{run} (runtime/session.json :: start) and its secured driver.status "
                               "(the closeout's scr)",
                       "rule": "per part the largest of the reference session's candidates; the init's durable copy "
                               "normalized to the largest reference init's bytes"}}


def prep_parts(root: Path = C.REPO, rnd=None) -> dict:
    """MEASURED minutes of the reference prep sessions (round 2: round 1's prep and recalibration sessions; a later
    round: `round_prep_parts` of its ``quote_sources``), split into once-per-session and per-arm parts."""
    src = sources(rnd, root)
    if src is not None:
        return round_prep_parts(src, root)
    ms, created = _run(PREP_RUN, root)
    rs, _ = _run(RECAL_RUN, root)
    m = lambda a, b, s=ms: round((s[b] - s[a]) / 60, 2)  # noqa: E731
    return {"once": {"setup": round((ms["SETUP_DONE"] - created) / 60, 2),
                     "contract_host_inputs": m("SETUP_DONE", "INPUTS_FETCHED"),
                     "teacher_load": m("INPUTS_FETCHED", "TEACHER_LOADED"),
                     "session_end": m("ENGINEERING_DONE", "ALL_DONE")},
            "per_arm": {"build_and_gates": m("TEACHER_LOADED", "INIT_BUILT"),
                        "init_durable_measured_2b": m("INIT_BUILT", "INIT_RECORD_WRITTEN"),
                        "vllm_smoke": m("INIT_RECORD_WRITTEN", "SMOKE_PASSED"),
                        "full_term_passes": m("SMOKE_PASSED", "CALIBRATION_DONE"),
                        "robust_passes": m("INPUTS_FETCHED", "RECALIBRATION_DONE", rs),
                        "engineering": m("CALIBRATION_DONE", "ENGINEERING_DONE")},
            "source": {"prep": f"{RUNS}/{PREP_RUN}/evidence/driver.status + runtime/session.json :: start",
                       "robust": f"{RUNS}/{RECAL_RUN}/evidence/driver.status (INPUTS_FETCHED -> RECALIBRATION_DONE: "
                                 "the student's load and the eight robust batches)"}}


def train_parts(root: Path = C.REPO) -> dict:
    """MEASURED minutes of the robust hybrid's single-arm training session (one L40S)."""
    ms, created = _run(TRAIN_RUN, root)
    u = TRAIN_UNIT
    m = lambda a, b: round((ms[b] - ms[a]) / 60, 2)  # noqa: E731
    return {"setup": round((ms["SETUP_DONE"] - created) / 60, 2),
            "setup_to_train_start_with_engine_check": m("SETUP_DONE", f"TRAIN_START:{u}"),
            "setup_to_train_start_without_engine_check": round(m("SETUP_DONE", f"TRAIN_START:{u}")
                                                               - m("ENGINE_CHECK_START", "ENGINE_CHECK_PASSED"), 2),
            "engine_check": m("ENGINE_CHECK_START", "ENGINE_CHECK_PASSED"),
            "training_measured_2b": m(f"TRAIN_START:{u}", f"TRAINED:{u}"),
            "final_durable_measured_2b": m(f"TRAINED:{u}", f"FINAL_DURABLE:{u}"),
            "evaluation_thinking": m(f"EVAL_START:{u}:H-T", f"EVAL_DONE:{u}:H-T"),
            "evaluation_non_thinking": m(f"EVAL_START:{u}:H-N", f"EVAL_DONE:{u}:H-N"),
            "session_end": m(f"UNIT_DONE:{u}", "ALL_DONE"),
            "source": f"{RUNS}/{TRAIN_RUN}/evidence/driver.status + runtime/session.json :: start"}


def price(root: Path = C.REPO, rnd=None) -> float:
    from stages.multi_operator_initialization import round2_structure as R2S
    return float(R2S.round2(root, _r(rnd))["gpu"]["price_bound_usd_per_hour"])


def rate(p: float, disk_gb: int) -> float:
    from shared.study_engineering import DISK_USD_PER_GB_MONTH
    return p + disk_gb * DISK_USD_PER_GB_MONTH / (24 * 30.4375)


def structure(root: Path = C.REPO, rnd=None) -> dict:
    from stages.multi_operator_initialization import round2_structure as R2S
    return C.read_json(Path(root) / C.rel(R2S.structure_path(_r(rnd))))


# ---- the calibration session ---------------------------------------------------------------------------------------

def prep_terms(p: float, root: Path = C.REPO, rnd=None) -> dict:
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import round2 as R2
    from stages.multi_operator_initialization import round2_structure as R2S
    rnd = _r(rnd)
    kind = rnd.kinds["prep"]
    pp = prep_parts(root, rnd)
    arms = R2.arms(root, rnd)
    measured_init = int(pp.get("init_bytes_measured") or MEASURED_INIT_BYTES)
    per = {}
    for arm in R2.arm_names(root, rnd):
        x = dict(pp["per_arm"])
        b = arms[arm]["final"]["checkpoint_bytes"]["init_bf16"]
        x["init_durable"] = round(x.pop("init_durable_measured" if "init_bytes_measured" in pp else
                                        "init_durable_measured_2b") * b / measured_init, 2)
        per[arm] = x
    once_driver = {k: v for k, v in pp["once"].items() if k != "setup"}
    drv_exp = sum(once_driver.values()) + sum(sum(v.values()) for v in per.values())
    driver_minutes = round(BOUND_FACTOR * drv_exp, 1)
    disk = int(R2S.round2(root, rnd)["gpu"]["container_disk_gb"]["prep"])
    got = S.launcher_pricing(L.VARIANT, L.Authorization, kind, None, p)(driver_minutes)
    exp_min = pp["once"]["setup"] + drv_exp + CLOSEOUT_MINUTES
    later = "init_bytes_measured" in pp
    return {"kind": kind, "gpus": 1, "container_disk_gb": disk, "price_per_hour": p,
            "parts_minutes": {"once": pp["once"], "per_arm": per}, "closeout_minutes": CLOSEOUT_MINUTES,
            "driver_minutes_expected": round(drv_exp, 1), "driver_minutes": driver_minutes,
            "expected_minutes_billed": round(exp_min, 1), "expected_usd": round(exp_min / 60 * rate(p, disk), 2),
            "cap": {"hard_terminate_minutes": round(got["plan"].hard_terminate_minutes, 1),
                    "disk_gb": got["launch"].disk_gb, **got["all_in"]},
            "labels": {"measured": ("every part (round 2's COMPLETE prep session, the largest of its three "
                                    "candidates per part)" if later else
                                    "every part (round 1's ~2B prep and recalibration sessions)"),
                       "derived": ["the init's durable copy scaled by its bf16 bytes",
                                   f"driver minutes {BOUND_FACTOR} x the measured driver parts; the cap the launcher's "
                                   "all-in at those minutes (its setup allowance and contingency included)"],
                       "assumed": ["robust passes counted for every candidate (one without persistent outliers skips "
                                   "them)",
                                   ("a ~1.39B candidate's build, smoke check and passes no slower than round 2's "
                                    "largest (the same teacher, batches and gates; smaller students)" if later else
                                    "the slicing build with its three streamed gates no slower than round 1's "
                                    "materialized build with its gates (the same teacher load; no materialization)"),
                                   f"{CLOSEOUT_MINUTES:.0f} min closeout"]},
            "resources": {"container_min_gb": None, "disk_quota_need_gb": None},
            "source": pp["source"]}


# ---- the training sessions -----------------------------------------------------------------------------------------

def measured_single(root: Path = C.REPO, rnd=None) -> dict:
    """The reference single-arm sessions' parts (MEASURED, `quote.session_parts`): round 2's Q24 + MOS and the robust
    hybrid; a later round's ``quote_sources.train_runs`` (key -> [run, unit]: the earlier round's sessions)."""
    from stages.multi_operator_initialization import quote as Q1
    src = sources(rnd, root)
    if src is not None:
        return {k: Q1.session_parts_of(f"{RUNS}/{run}", u, root) for k, (run, u) in src["train_runs"].items()}
    return {"q24_mos": Q1.session_parts("q24_mos", root), "robust_hybrid": train_parts(root)}


def measured_step(arm: str, root: Path = C.REPO) -> dict | None:
    """The candidate's training step from ITS OWN engineering steps (the adopted round-2 calibration's typical case,
    median step seconds, at its own lambda and set), carried to an all-in training step by round 1's MEASURED ratio
    for the same kind of session (the robust hybrid's training minutes per step over its prep engineering median,
    `results/moi_calibration.json`); None before the round-2 session is adopted."""
    from stages.multi_operator_initialization import round2_calibration as RC
    from stages.multi_operator_initialization import rounds as RR
    rnd = RR.of_arm(arm)
    p = Path(root) / C.rel(RC.result_path(rnd))
    if not p.is_file():
        return None
    e = (((C.read_json(p).get("arms") or {}).get(arm) or {}).get("engineering") or {})
    typ, worst = e.get("module_typical") or {}, e.get("module_worst") or {}
    if typ.get("status") != "OK" or not typ.get("median_step_seconds"):
        return None
    src = sources(rnd, root)
    if src is not None:
        #: the earlier round's own MEASURED ratio for the same kind of candidate: its session's all-in training step
        #: over its adopted engineering median
        key = next(a["key"] for a in structure(root, rnd)["arms"].values() if a["arm"] == arm)
        run, u = src["train_runs"][src["same_kind"][key]]
        ref_arm = u.rsplit("-s", 1)[0]
        from stages.multi_operator_initialization import quote as Q1
        r1_train = Q1.session_parts_of(f"{RUNS}/{run}", u, root)["minutes"]["training"] * 60 / STEPS
        adopted = C.read_json(Path(root) / C.rel(RC.result_path(RR.of_arm(ref_arm))))
        r1 = adopted["arms"][ref_arm]["engineering"]["module_typical"]
    else:
        r1 = C.read_json(Path(root) / C.rel(C.RESULTS / "moi_calibration.json"))["engineering"]["module_typical"]
        r1_train = train_parts(root)["training_measured_2b"] * 60 / STEPS
    ratio = r1_train / float(r1["median_step_seconds"])
    return {"engineering_typical_median_seconds": float(typ["median_step_seconds"]),
            "engineering_worst_median_seconds": worst.get("median_step_seconds"),
            "round1_ratio_all_in_to_engineering": round(ratio, 4),
            "round1": {"training_all_in_seconds_per_step": round(r1_train, 4),
                       "engineering_typical_median_seconds": float(r1["median_step_seconds"])},
            "expected_all_in_seconds": round(float(typ["median_step_seconds"]) * ratio, 4),
            "peak_allocated_gib": typ.get("peak_allocated_gib"), "peak_reserved_gib": typ.get("peak_reserved_gib"),
            "source": f"{C.rel(RC.result_path(rnd))} :: arms.{arm}.engineering (MEASURED on the candidate's untrained "
                      "init); the ratio MEASURED in an earlier round (a historical reference, applied, not re-measured)"}


def round_arm_minutes(arm: str, a: dict, ms: dict, src: dict, rule_step: float, root: Path) -> dict:
    """A later round's candidate's session parts from the earlier round's MEASURED single-arm sessions: the setup,
    both evaluations and the session end the LARGEST of them (the same protocol; assumed no longer for a smaller
    model); setup-to-train-start the same kind's (a recurrent candidate's includes the engine check); the copies
    scaled by bytes from the same kind's session; the training the rule step x 9,701."""
    same = ms[src["same_kind"][a["key"]]]
    q = same["minutes"]
    ref = C.read_json(Path(root) / RUNS / same["run"] / "evidence" / same["unit"] / "final.json")
    ref_arm = same["unit"].rsplit("-s", 1)[0]
    from stages.multi_operator_initialization import round2 as R2
    rb = R2.arm_entry(ref_arm, root)["final"]["checkpoint_bytes"]
    fb = a["final"]["checkpoint_bytes"]
    sp, fn = fb["save_point"] / rb["save_point"], fb["final_fp32"] / rb["final_fp32"]
    big = lambda k: max(float(x["minutes"][k]) for x in ms.values())  # noqa: E731
    del ref
    return {"setup": big("setup"), "setup_to_train_start": q["setup_to_train_start"],
            "training": round(rule_step * STEPS / 60, 2),
            "final_durable": round(q["final_durable"] * fn, 2),
            "evaluation_thinking": big("evaluation_thinking"), "evaluation_non_thinking": big("evaluation_non_thinking"),
            "session_end": big("session_end"), "save_point_copy_max": round(q["save_point_copy_max"] * sp, 2),
            "final_copy": round(q["final_copy"] * fn, 2)}


def arm_parts(arm: str, root: Path = C.REPO) -> dict:
    from stages.multi_operator_initialization import quote as Q1
    from stages.multi_operator_initialization import rounds as RR
    rnd = RR.of_arm(arm)
    st = structure(root, rnd)
    a = next(x for x in st["arms"].values() if x["arm"] == arm)
    est = st["estimates"]["arms"][a["key"]]["step"]
    src = sources(rnd, root)
    ms = measured_single(root, rnd)
    if src is not None:
        from stages.multi_operator_initialization import round2_structure as R2S
        rule_step = est["bound_all_in_seconds"] / R2S.BOUND_FACTOR
        meas = measured_step(arm, root)
        expected_step = est["expected_all_in_seconds"]
        if meas is not None:
            rule_step = expected_step = meas["expected_all_in_seconds"]
        m = round_arm_minutes(arm, a, ms, src, rule_step, root)
        same = src["same_kind"][a["key"]]
        return {"minutes": m, "expected_training_minutes": round(expected_step * STEPS / 60, 2),
                "rule_step_seconds": round(rule_step, 4), "expected_step_seconds": expected_step,
                "bound_step_seconds": est["bound_all_in_seconds"], "recurrent": "depth" in a, "measured_step": meas,
                "reference_sessions": {k: v["run"] for k, v in ms.items()}, "same_kind_session": ms[same]["run"],
                "step_basis": ("MEASURED: the candidate's own engineering step x the earlier round's measured all-in "
                               "ratio" if meas else "DERIVED: the structure's FLOPs-scaled prediction of round 2's "
                               "measured sessions (no round-3 measurement yet): the rule step the largest prediction, "
                               "the expected the largest of the candidate's listed references"),
                "basis": ("MEASURED (round 2's three single-arm L40S sessions): setup, both evaluations and the "
                          "session end the largest of them; setup-to-train-start the same kind's "
                          f"({ms[same]['run']}"
                          + (", with the engine check" if "depth" in a else "") + "); DERIVED: the copies by bytes from "
                          "the same kind's session; the training the rule step x 9,701")}
    ms = measured_single(root)
    q, r = ms["q24_mos"]["minutes"], ms["robust_hybrid"]
    mos_plan = C.read_json(C.source_path("training_plan", root))["units"][0]["bytes"]
    fb = a["final"]["checkpoint_bytes"]
    sp, fn = fb["save_point"] / mos_plan["save_point"], fb["final_fp32"] / mos_plan["final"]
    recurrent = "depth" in a
    from stages.multi_operator_initialization import round2_structure as R2S
    rule_step = est["bound_all_in_seconds"] / R2S.BOUND_FACTOR       #: the largest reference prediction
    meas = measured_step(arm, root)
    expected_step = est["expected_all_in_seconds"]
    if meas is not None:                     #: the candidate's own measurement replaces the FLOPs-scaled prediction
        rule_step = expected_step = meas["expected_all_in_seconds"]
    m = {"setup": max(q["setup"], r["setup"]),
         "setup_to_train_start": (r["setup_to_train_start_with_engine_check"] if recurrent else
                                  max(q["setup_to_train_start"], r["setup_to_train_start_without_engine_check"])),
         "training": round(rule_step * STEPS / 60, 2),
         "final_durable": round(max(q["final_durable"], r["final_durable_measured_2b"]) * fn, 2),
         "evaluation_thinking": max(q["evaluation_thinking"], r["evaluation_thinking"]),
         "evaluation_non_thinking": max(q["evaluation_non_thinking"], r["evaluation_non_thinking"]),
         "session_end": max(q["session_end"], r["session_end"]),
         "save_point_copy_max": round(q["save_point_copy_max"] * sp, 2), "final_copy": round(q["final_copy"] * fn, 2)}
    return {"minutes": m, "expected_training_minutes": round(expected_step * STEPS / 60, 2),
            "rule_step_seconds": round(rule_step, 4), "expected_step_seconds": expected_step,
            "bound_step_seconds": est["bound_all_in_seconds"], "recurrent": recurrent, "measured_step": meas,
            "step_basis": ("MEASURED: the candidate's own engineering step x round 1's measured all-in ratio" if meas
                           else "DERIVED: the structure's FLOPs-scaled prediction (no round-2 measurement yet)"),
            "basis": ("MEASURED: setup, setup-to-train-start" + (" with the engine check (the robust hybrid's)" if
                                                                  recurrent else " without an engine check")
                      + ", both evaluations and the session end, the larger of Q24 + MOS's and the robust hybrid's "
                        "single-arm sessions; "
                      + ("MEASURED: the training step, the candidate's own engineering step (its untrained init, its "
                         "lambda and set) x round 1's measured all-in / engineering ratio (a historical reference); "
                         "DERIVED: the copies by bytes" if meas else
                         "DERIVED: the training (the structure's step: the rule's the largest reference prediction, "
                         "the expected Q24 + MOS's reference) and the copies by bytes"))}


def train_terms(arm: str, p: float, root: Path = C.REPO) -> dict:
    from stages.depth_merge import session as S
    from stages.depth_recurrence import fl_quote as FQ
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import rounds as RR
    rnd = RR.of_arm(arm)
    kind = rnd.kinds["train"]
    ap = arm_parts(arm, root)
    m = ap["minutes"]
    rule = FQ.attempt_rules(m, p)[1]
    rule["training"]["monitor_steps"] = []
    rule["training"]["monitor_node_seconds"] = 0.0
    rule["measured_in"] = ({"reference_sessions": ap["reference_sessions"], "same_kind_session": ap["same_kind_session"],
                            "scaled_to": arm} if "reference_sessions" in ap else
                           {"q24_mos_session": "mos_train_20261226_185111", "robust_hybrid_session": TRAIN_RUN,
                            "scaled_to": arm})
    rule["basis"] = (("measured: round 2's three single-arm L40S sessions (the setup, both evaluations and the session end "
                      "the largest; setup-to-train-start and the copies the same kind's); the training "
                      if "reference_sessions" in ap else
                      "measured: Q24 + MOS's and the robust hybrid's single-arm L40S sessions (setup-to-train-start, "
                      "both evaluations, the final's copy, the larger per part); the training ")
                     + ("the candidate's measured engineering step x round 1's measured all-in ratio"
                        if ap.get("measured_step") else "the structure's derived step (the largest reference prediction)")
                     + "; assumed: 30 min for the init's fetch, 10 min closeout")
    one = FQ.driver_minutes_for(rule, training_bound=FQ.TRAINING_BOUND)
    got = S.launcher_pricing(L.VARIANT, L.Authorization, kind, arm, p)(one["driver_minutes"])
    disk = int(got["launch"].disk_gb)
    parts = {"setup": m["setup"], "setup_to_train_start": m["setup_to_train_start"],
             "init_fetch_assumed": 5.0, "training_expected": ap["expected_training_minutes"],
             "final_copy_and_durable": round(m["final_copy"] + m["final_durable"], 2),
             "evaluation_thinking": m["evaluation_thinking"], "evaluation_non_thinking": m["evaluation_non_thinking"],
             "session_end": m["session_end"], "closeout": CLOSEOUT_MINUTES}
    exp_min = round(sum(parts.values()), 1)
    return {"kind": kind, "arm": arm, "gpus": 1, "price_per_hour": p, "container_disk_gb": disk, "steps": STEPS,
            "parts": ap, "parts_minutes_expected": parts, "attempt_rule": rule, "driver_terms": one,
            "driver_minutes": one["driver_minutes"], "expected_minutes_billed": exp_min,
            "expected_hours": round(exp_min / 60, 2), "expected_usd": round(exp_min / 60 * rate(p, disk), 2),
            "cap": {"hard_terminate_minutes": round(got["plan"].hard_terminate_minutes, 1), "disk_gb": disk,
                    **got["all_in"]},
            "bound_hours": round(got["plan"].hard_terminate_minutes / 60, 2),
            "labels": {"measured": ap["basis"],
                       "assumed": ["5 min for the init's fetch in the expected time (30 min inside the rule's bound)",
                                   ("a ~1.39B candidate's evaluations take no longer than the longest measured round-2 "
                                    "one's (the same protocol; degeneration stops and context-limit hits may differ)"
                                    if "reference_sessions" in ap else
                                    "a ~1.66B candidate's evaluations take no longer than the larger measured ~2B one's "
                                    "(the same protocol; degeneration stops may differ)"),
                                   f"{CLOSEOUT_MINUTES:.0f} min closeout"]}}


# ---- storage -------------------------------------------------------------------------------------------------------

def arm_relay_need(arm: str, root: Path = C.REPO) -> dict:
    """One candidate's training session's relay need (`depth_merge.session.training_relay_need`: the rotation's peak or
    its end + the closeout archive, + the design's margin; every object at its admission size), from its formal plan
    when it exists, else its expected plan; a first run (nothing of it on the relay yet)."""
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import round2 as R2
    fp = Path(root) / C.rel(R2.formal_plan_path(arm))
    plan = C.read_json(fp if fp.is_file() else Path(root) / C.rel(R2.expected_plan_path(arm)))
    need = S.training_relay_need(arm, plan, {}, S.checkpoint_bytes(arm=arm))
    return {k: v for k, v in need.items() if k != "trace"} | {"plan": "formal" if fp.is_file() else "expected"}


#: the dev-box evidence bound per session (`depth_merge.session` evidence_bound_gib: prep 0.8, a training's under 1.5)
EVIDENCE_BOUND_GIB = {"prep": 0.8, "train": 1.5}


def storage(root: Path = C.REPO, relay_live: dict | None = None, dev: dict | None = None, rnd=None) -> dict:
    """Storage of the decided schedule (maintainer brief 2026-12-31, section 6: one L40S, W24 -> W16 -> D24, each
    candidate's final relocated to the dev box after its session evaluated it, before the next session; no pair kind,
    no paid storage). Relay: the three inits held from the prep session on (each training reads its own) beside ONE
    running session's own need (`arm_relay_need`); a finished final leaves for the dev box (`round2_relocate`).
    Dev box: every relocated final (fp32) and every session's evidence bound, against its live free space and the
    relocation tool's reserve. Also, for comparison only, the relay peak if the finals stayed on the relay."""
    from stages.multi_operator_initialization import round2 as R2
    rnd = _r(rnd)
    arms = R2.arms(root, rnd)
    names = R2.arm_names(root, rnd)
    init = sum(int(arms[a]["final"]["checkpoint_bytes"]["init_bf16"]) for a in names)
    need = {a: int(arm_relay_need(a, root)["need_bytes"]) for a in names}
    fin = {a: int(arms[a]["final"]["checkpoint_bytes"]["final_fp32"]) for a in names}
    from stages.multi_operator_initialization import round2_parallel as P
    prep_need = int(P.prep_relay_need(root, rnd))                     #: round 2: init + 4 MiB + 1 GiB, as registered
    relocated = {a: init + need[a] for a in names}                    #: each session with the earlier finals moved
    seq = max(relocated.values())
    kept_on_relay = init + sum(fin.values())
    #: the prep session's evidence, once adopted, is on the dev box already (in its live free space)
    prep_written = all((Path(root) / C.rel(R2.adopted_path(a))).is_file() for a in names)
    evid = int(((0.0 if prep_written else EVIDENCE_BOUND_GIB["prep"]) + EVIDENCE_BOUND_GIB["train"] * len(names)) * GIB)
    #: a relocation downloads the final beside nothing else: its partial copy is the final's size until the rename
    migration_temp = max(fin.values())
    dev_need = sum(fin.values()) + evid + migration_temp
    dev_after = {a: sum(fin[b] for b in names[:i + 1]) for i, a in enumerate(names)}
    out = {"bytes": {"inits_bf16": init, "prep_need": prep_need, "per_arm_need": need, "finals_fp32": fin,
                     "relay_peak_per_session": relocated, "relay_peak": seq, "relay_after_round": init,
                     "relay_peak_if_finals_stayed": init + max(need[a] + sum(fin[b] for b in names[:i])
                                                               for i, a in enumerate(names)),
                     "dev_box_finals_after_each": dev_after, "dev_box_need": dev_need,
                     "dev_box_evidence_bound": evid, "dev_box_migration_temp": migration_temp,
                     "kept_on_relay_if_never_moved": kept_on_relay},
           "gib": {"prep_need": round(prep_need / GIB, 2), "per_arm_need": {a: round(v / GIB, 2) for a, v in need.items()},
                   "relay_peak": round(seq / GIB, 2), "relay_after_round": round(init / GIB, 2),
                   "relay_peak_if_finals_stayed": round((init + max(need[a] + sum(fin[b] for b in names[:i])
                                                                    for i, a in enumerate(names))) / GIB, 2),
                   "dev_box_need": round(dev_need / GIB, 2),
                   "dev_box_finals": round(sum(fin.values()) / GIB, 2)},
           "schedule": {"order": names, "relocation": "after each candidate's COMPLETE closeout (trained and evaluated in "
                                                      "both modes): its final fetched to the dev box, re-hashed and "
                                                      "read back, registered, then the relay copy retired "
                                                      "(round2_relocate.py); before the next candidate's session"},
           "rule": "relay bytes at their admission sizes (formula + the design's object allowance) with each session's "
                   "margin; the inits kept (each candidate's training reads its own); no network volume, no storage "
                   "purchase"}
    held = all((Path(root) / C.rel(R2.adopted_path(a))).is_file() for a in names)
    #: the inits once adopted are durable on the relay: in the live used bytes, never deducted from the headroom again
    pending = max(need.values()) + (0 if held else prep_need)
    out["bytes"]["relay_pending_peak"] = pending
    out["gib"]["relay_pending_peak"] = round(pending / GIB, 2)
    out["inits_on_relay"] = held
    if relay_live is not None:
        h = int(relay_live["headroom_bytes"])
        out["relay_live"] = {k: relay_live[k] for k in ("headroom_gib", "used_gib", "utc")}
        out["fits"] = {"prep": held or prep_need <= h, "sequential_relocated": pending <= h}
        out["relay_spare_gib"] = round((h - pending) / GIB, 2)
        out["shortfall_gib"] = {"sequential_relocated": round(max(0, pending - h) / GIB, 2)}
    if dev is not None:
        tool = None
        try:
            from stages.multi_operator_initialization import round2_relocate as RL
            tool = RL.tool().reserve_bytes()
        except Exception:                                   # noqa: BLE001 -- a reserve that cannot be read is unknown
            tool = None
        out["dev_box_live"] = {k: dev[k] for k in ("path", "free_gib", "utc")}
        if tool is not None:
            free = int(dev.get("free_bytes") or dev["free_gib"] * GIB)
            out["dev_box_live"].update(reserve_gib=round(tool / GIB, 2),
                                       spare_after_round_gib=round((free - dev_need - tool) / GIB, 2),
                                       fits=free - dev_need >= tool)
    return out


def parallel_terms(train: dict[str, dict], root: Path = C.REPO, rnd=None) -> dict:
    """The three candidates at once on three single-L40S pods (maintainer brief 2026-12-31, third), per candidate:
    the storage wait it may add (its final waiting for the allocator's one slot, at most `launch.r2_final_room_wait_s`;
    a deferred save point never stops the GPU) and whether its expected billed time plus that wait stays inside its hard
    window (the cap is that window: the watchdog ends the session there, so no wait costs more than the cap); the
    recovery bound (the training a lost pod costs: one save-point interval at the bound step, a new setup, and the
    final's evaluations) against what the cap leaves after the expected session. The relay's worst case is the
    allocator's capacity (`round2_parallel.allocator_terms`)."""
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import round2 as R2
    from stages.multi_operator_initialization import round2_parallel as P
    rnd = _r(rnd)
    wait_s = float(L.r2_final_room_wait_s(root, rnd))
    t = P.allocator_terms(root, rnd)
    arms = {}
    for a, x in train.items():
        fp = Path(root) / C.rel(R2.formal_plan_path(a))
        #: before the freeze the formal plan does not exist: its save interval is the expected plan's (the same recipe)
        plan = C.read_json(fp if fp.is_file() else Path(root) / C.rel(R2.expected_plan_path(a)))
        every = int(plan["units"][0]["config"]["checkpoint"]["save_every"])
        price = float(x["price_per_hour"])
        exp_min = float(x["expected_minutes_billed"])
        hard_min = float(x["cap"]["hard_terminate_minutes"])
        bound_step = float(x["parts"]["bound_step_seconds"])
        lost_min = every * bound_step / 60
        retry_min = (lost_min + float(x["parts"]["minutes"]["setup"]) + float(x["attempt_rule"]["init_fetch_minutes"])
                     + sum(float(v) for v in x["attempt_rule"]["evaluation_minutes_measured"].values())
                     + float(x["attempt_rule"]["closeout_minutes"]))
        arms[a] = {"expected_minutes_billed": exp_min, "final_slot_wait_minutes_max": round(wait_s / 60, 1),
                   "expected_plus_wait_minutes": round(exp_min + wait_s / 60, 1), "hard_terminate_minutes": hard_min,
                   "wait_fits_the_window": exp_min + wait_s / 60 <= hard_min,
                   "wait_usd_max": round(wait_s / 3600 * price, 4), "cap_usd": x["cap"]["all_in_usd"],
                   "expected_usd": x["expected_usd"],
                   "recovery": {"save_every_steps": every, "staleness_minutes_max_without_waits": round(lost_min, 1),
                                "retry_minutes_bound": round(retry_min, 1),
                                "retry_usd_bound": round(retry_min / 60 * price, 4),
                                "cap_left_after_expected_usd": round(float(x["cap"]["all_in_usd"]) -
                                                                     float(x["expected_usd"]), 4),
                                "rule": "a retry is a new attempt inside the candidate's cumulative cap (= its "
                                        "session cap): funded only by what its earlier sessions leave; one that does "
                                        "not fit stops at review"}}
    return {"order": list(train), "pods": len(train), "gpus_per_pod": 1,
            "wall_clock_hours_expected": round(max(float(x["expected_hours"]) for x in train.values()), 1),
            "relay_peak_gib": round(t["need_bytes"] / GIB, 3), "allocator": {
                "bases_gib": {a: round(v / GIB, 3) for a, v in t["bases"].items()},
                "slot_gib": round(t["slot_bytes"] / GIB, 3),
                "static_reserved_gib": round(t["static_reserved_bytes"] / GIB, 3),
                "margin_gib": round(t["margin_bytes"] / GIB, 3)},
            "final_room_wait_s": wait_s, "arms": arms,
            "transfer_contention": ("the three pods' setup reads (teacher snapshot, pack, init) come from the hub at "
                                    "once: each pod's own download path, inside the attempt rule's pre-training bound "
                                    "(the init fetch assumed 30 min, 5 min measured); the relay uploads are each pod's "
                                    "own, and the allocator orders only the second copies (the slot)"),
            "registered": True,
            "reading": (f"three single-arm sessions of {rnd.kinds['train']} at once, each on its own L40S pod with its own "
                        "artifact, cap, watchdog and closeout; one relay allocator (each candidate one save point, "
                        "one slot for any second copy: a save point beside the held one, a final beside the last save "
                        "point, a retry beside an uncertain try); each final left on the relay at its session's end "
                        "and moved to the dev box after every pod ended")}


def schedules(prep: dict, train: dict[str, dict], stg: dict, root: Path = C.REPO, rnd=None) -> dict:
    rnd = _r(rnd)
    tr = list(train.values())
    seq_h = sum(t["expected_hours"] for t in tr)
    prep_h = 0.0 if prep.get("done") else prep["expected_minutes_billed"] / 60     #: a finished prep owes no time
    return {"sequential_one_gpu": {"order": [t["arm"] for t in tr],
                                   "wall_clock_hours_expected": round(prep_h + seq_h, 1),
                                   "sessions": 1 + len(tr), "idle_gpu_hours": 0.0, "extra_usd": 0.0,
                                   "relay_peak_gib": stg["gib"]["relay_peak"], "registered": False,
                                   "reading": f"one billing resource at a time ({rnd.kinds['train']}'s single-arm path, one "
                                              "L40S), each candidate's final relocated to the dev box before the "
                                              "next session; superseded by the third brief's decision"},
            "parallel_three_pods": parallel_terms(train, root, rnd),
            "recommended": "parallel_three_pods",
            "decided": ({"schedule": "parallel_three_pods", "order": [t["arm"] for t in tr],
                         "by": "the maintainer's brief of 2027-01-01 (UTC), section 8: 三个独立单卡 L40S Pod 并行，由同一主控"
                               "会话调度和监控，复用第二轮的通用并发治理与跨 Pod 全局存储分配器；第二轮的并发例外不自动授权第三轮",
                         "status": "REGISTERED (Variant.concurrent), NOT AUTHORIZED: the round's grant decides",
                         "not_registered": ["a two-GPU pair kind", "DDP", "paid storage", "a network volume",
                                            "more than three pods"]} if rnd.n != 2 else
                        {"schedule": "parallel_three_pods", "order": [t["arm"] for t in tr],
                        "by": "maintainer brief 2026-12-31 (UTC), third: 继续采用三个独立 Pod 并行：不购买额外付费存储，"
                              "不擅自扩大训练授权，不改为单卡顺序训练；仅 W24/W16/D24 允许最多 3 个单卡 Pod 的范围化例外",
                        "superseded": "the second brief's sequential_one_gpu decision",
                        "not_registered": ["a two-GPU pair kind", "DDP", "paid storage", "more than three pods"]})}


def prep_done(root: Path = C.REPO, rnd=None) -> dict | None:
    """The prep kind's COMPLETE session once its evidence is adopted (`round2_calibration.result_path`), with every
    attempt of the kind and its recorded cost (in the live position already); None before."""
    from stages.multi_operator_initialization import round2_calibration as RC
    rnd = _r(rnd)
    p = Path(root) / C.rel(RC.result_path(rnd))
    if not p.is_file():
        return None
    run = C.read_json(p)["run_id"]
    runs = {}
    for rd in sorted((Path(root) / RUNS).glob(f"{rnd.kinds['prep']}_*")):
        sess = rd / "runtime" / "session.json"
        if sess.is_file():
            c = C.read_json(sess).get("cost") or {}
            runs[rd.name] = {"terminal": C.read_json(sess).get("terminal"), "gpu_usd": c.get("actual_usd")}
    return {"run_id": run, "attempts": runs, "rule": "the prep kind's sessions are spent: their recorded cost is in "
                                                     "the live position's committed figure; nothing more is owed"}


def prep_memory_basis(rp: dict, root: Path = C.REPO, rnd=None) -> dict | None:
    """The prep admission beside the reference prep session's MEASURED container memory (a later round's
    ``quote_sources.prep_run``: its driver's memory trace, cgroup v1 ``memory.stat`` at every marker), each reading split
    into what reclaim cannot free -- anonymous memory (v1 ``rss``, v2 ``anon``) + ``shmem`` (tmpfs and the pinned host
    buffers) +
    ``unevictable`` -- and the file page cache (``active_file`` + ``inactive_file``) the kernel reclaims under the limit.
    The derived admission (`r2_prep_driver.resource_plan`: setup's usage and the stages' page cache counted as USED)
    must hold the largest non-reclaimable reading with the plan's margin to spare; page cache is never read as
    non-reclaimable memory, nor the reverse. None for round 2 or when the reference's secured report is not on this
    machine."""
    src = sources(rnd, root)
    if src is None:
        return None
    rd = Path(root) / RUNS / src["prep_run"]
    try:
        scr = Path(C.read_json(rd / "closeout/session_completion.json")["scr"])
        rows = C.read_json(scr / "store/out/report.json")["memory_trace"]
    except (OSError, KeyError, ValueError):
        return None
    #: cgroup v1 names anonymous memory ``rss``, v2 ``anon`` (shmem apart in both; v2's ``file`` includes shmem, its
    #: active/inactive_file do not)
    anon = lambda r: int(r["stat"]["rss"] if "rss" in r["stat"] else r["stat"]["anon"])  # noqa: E731
    nonrec = lambda r: anon(r) + int(r["stat"]["shmem"]) + int(r["stat"].get("unevictable", 0))  # noqa: E731
    files = lambda r: int(r["stat"]["active_file"]) + int(r["stat"]["inactive_file"])  # noqa: E731
    top = max(rows, key=nonrec)
    big = max(rows, key=lambda r: int(r["peak_bytes"]))
    margin = int(rp["inputs"]["margin_bytes"]["value"])
    need = nonrec(top) + margin
    return {"reference_run": src["prep_run"], "source": f"{C.rel(rd)} :: closeout scr store/out/report.json :: "
                                                        "memory_trace (cgroup v1 memory.stat per marker)",
            "container_limit_gb": round(int(top["limit_bytes"]) / 1e9, 2),
            "non_reclaimable_peak_gb": round(nonrec(top) / 1e9, 2), "non_reclaimable_peak_at": top["label"],
            "non_reclaimable_parts_gb": {"anonymous": round(anon(top) / 1e9, 2),
                                         "shmem": round(int(top["stat"]["shmem"]) / 1e9, 2)},
            "usage_peak_gb": round(int(big["peak_bytes"]) / 1e9, 2), "usage_peak_at": big["label"],
            "file_cache_at_usage_peak_gb": round(files(big) / 1e9, 2),
            "admission_container_min_gb": round(int(rp["container_min_bytes"]) / 1e9, 2),
            "admission_holds_the_measured_non_reclaimable_peak": int(rp["container_min_bytes"]) >= need,
            "room_for_page_cache_at_admission_gb": round((int(rp["container_min_bytes"]) - nonrec(top)) / 1e9, 2),
            "reading": ("the reference session's candidates are larger than this round's (the same teacher, pack and "
                        "pinned buffers): its non-reclaimable peak bounds this round's; the usage peak beyond it was "
                        "file page cache the kernel reclaims at the limit, not memory the driver holds")}


def quote(live: bool = False, root: Path = C.REPO, rnd=None) -> dict:
    from stages.multi_operator_initialization import r2_prep_driver as D
    from stages.multi_operator_initialization import round2 as R2
    rnd = _r(rnd)
    p = price(root, rnd)
    prep = prep_terms(p, root, rnd)
    rp = D.resource_plan(root, rnd)
    prep["resources"] = {"container_min_gb": round(rp["container_min_bytes"] / 1e9, 2),
                         "host_need_gb": round(rp["host_need_bytes"] / 1e9, 2), "host_peak_stage": rp["host_peak_stage"],
                         "disk_quota_need_gb": round(rp["disk"]["quota_need_bytes"] / 1e9, 2),
                         "source": "r2_prep_driver.resource_plan (DERIVED from round 1's measured setup footprint and "
                                   f"MOS's registered host terms, with round {rnd.n}'s sizes)"}
    basis = prep_memory_basis(rp, root, rnd)
    if basis is not None:
        prep["resources"]["measured_basis"] = basis
    train = {a: train_terms(a, p, root) for a in R2.arm_names(root, rnd)}
    done = prep_done(root, rnd)
    if done is not None:
        prep["done"] = done                 #: spent and in the live position already: owed nothing, never re-deducted
    need_prep = 0.0 if done is not None else round(float(prep["cap"]["all_in_usd"]) + TEARDOWN_RESERVE_USD, 4)
    need_train = round(sum(float(t["cap"]["all_in_usd"]) + TEARDOWN_RESERVE_USD for t in train.values()), 4)
    exp_total = round((0.0 if done is not None else prep["expected_usd"]) + sum(t["expected_usd"]
                                                                                for t in train.values()), 2)
    funding = {"expected_usd": exp_total, "need_prep_usd": need_prep, "need_train_usd": need_train,
               "need_total_usd": round(need_prep + need_train, 4),
               "kind_ceilings_usd": {rnd.kinds["prep"]: prep["cap"]["all_in_usd"],
                                     rnd.kinds["train"]: round(sum(float(t["cap"]["all_in_usd"]) for t in train.values()),
                                                               4)},
               "rule": "per session its cap (the launcher's all-in at its driver-minute bound) + the $1.00 teardown "
                       "reserve; each kind its own grant, never a closed kind's remainder; a retry is a new attempt "
                       "inside the same kind's ceiling"}
    relay_live = dev = None
    if live:
        from shared import study_engineering as SE
        from stages.depth_merge import storage as STO
        pos = SE.live_position()
        relay_live, dev = STO.live(), STO.dev_box_live()
        rem, bal = float(pos["project_remaining_usd"]), float(pos.get("balance_usd") or 0.0)
        avail = min(rem, bal)
        funding["live"] = {k: pos.get(k) for k in ("fetched_utc", "provider_billed_usd", "committed_usd",
                                                   "project_cap_usd", "project_remaining_usd", "balance_usd",
                                                   "account_pods", "account_volumes")}
        funding.update(prep_fits=need_prep <= avail, total_fits=funding["need_total_usd"] <= avail,
                       shortfall_total_usd=round(max(0.0, funding["need_total_usd"] - avail), 4),
                       shortfall_after_prep_usd=round(max(0.0, need_train - max(0.0, avail - need_prep)), 4),
                       project_cap_needed_usd=round(float(pos["committed_usd"]) + funding["need_total_usd"], 4),
                       balance_needed_usd=round(funding["need_total_usd"], 4),
                       balance_topup_needed_usd=round(max(0.0, funding["need_total_usd"] - bal), 4))
    stg = storage(root, relay_live, dev, rnd)
    return {"schema": SCHEMA, **({} if rnd.n == 2 else {"round": rnd.n}), "computed_utc": C.utc(),
            "price_bound_usd_per_hour": p,
            "prep": prep, "train": train, "funding": funding, "storage": stg,
            "schedules": schedules(prep, train, stg, root, rnd),
            "hardware": ("NVIDIA L40S, secure cloud, at most the round's price bound per hour, any datacenter with "
                         "stock, no network volume; an A100 only after a measured L40S out-of-memory (AGENTS.md P8.2)"),
            "not_counted": (["the teacher, the A-MIX pack, the evaluation set and the start (on the relay already)",
                             "round 1's closed kinds' remainders (void)", "the superseded ~1B proposal (void)"]
                            if rnd.n == 2 else
                            ["the teacher, the A-MIX pack, the evaluation set and the start (round 2's untrained W24 "
                             "init, on the relay already)", "every closed kind's remainder (void), round 2's included"]),
            "authorizes": "nothing"}


def proposals(q: dict, rnd=None) -> dict:
    rnd = _r(rnd)
    kp, kt = rnd.kinds["prep"], rnd.kinds["train"]
    live = q["funding"].get("live") or {}
    prep, train = q["prep"], q["train"]
    start = "the sealed untrained Q24 init" if rnd.n == 2 else "round 2's sealed untrained W24 init"
    names = "W24, W16, D24" if rnd.n == 2 else "R3-W24, R3-W16, R3-D24"
    common = {"schema": "aadistill.dmr1.proposal/v1", "study": "MOI", "round": rnd.n, "status": "proposed",
              "recorded_utc": C.utc(), "decision": "PENDING", "granted_by": "nobody",
              "teardown_reserve_usd": TEARDOWN_RESERVE_USD,
              "authorizes": "nothing: a proposal; the maintainer's grant decides",
              "gpus": {"NVIDIA L40S": q["price_bound_usd_per_hour"]}, "gpu_count_max": 1,
              "project_cumulative_cap_usd": live.get("project_cap_usd"), "hardware": q["hardware"],
              "quote": {"path": C.rel(out_path(rnd))}}
    pcap = float(prep["cap"]["all_in_usd"])
    caps = {a: float(t["cap"]["all_in_usd"]) for a, t in train.items()}
    return {kp: {**common, "kind": kp,
                            "scope": f"ONE session on one L40S: {start} fetched and re-hashed; each "
                                     f"round-{rnd.n} candidate ({names}) built by one slicing step, gated bit for bit, "
                                     "durable and smoke-checked; on its eight registered batches the full-term passes, "
                                     "its persistent outliers by the registered rule and (when it has any) the robust "
                                     "passes; the engineering steps (step time, memory); nothing trained. The exclusion "
                                     "sets and coefficients are frozen afterwards on the dev box by the rule ($0)",
                            "ceiling_usd": pcap, "per_session_hard_cap_usd": pcap,
                            "ceiling_rule": "every attempt inside the one ceiling; a durable init and a recorded batch "
                                            "are never rebuilt or re-measured (the driver's takeover)",
                            "kinds": {kp: {"driver_minutes": prep["driver_minutes"],
                                                      "expected_usd": prep["expected_usd"],
                                                      "per_session_hard_cap_usd": pcap,
                                                      "max_price_per_pod_hour": prep["price_per_hour"]}},
                            "need_usd": q["funding"]["need_prep_usd"], "terms": prep},
            kt: {**common, "kind": kt,
                             "scope": "the three candidates' formal trainings, one single-GPU session each (--arm), "
                                      "9,701 steps of 0.25 CE + KD + its frozen lambda x its robust MOS from its "
                                      "adopted init, its final durable and evaluated in both modes; issued per "
                                      "candidate only after its formal plan exists (adopted init, frozen exclusion and "
                                      "coefficient)",
                             "ceiling_usd": round(sum(caps.values()), 4),
                             "per_session_hard_cap_usd": round(max(caps.values()), 4),
                             "ceiling_rule": "the kind's ceiling is the sum of the three sessions' caps; each "
                                             "candidate's attempts inside its own per-arm cap",
                             "kinds": {kt: {"per_arm": {a: {
                                 "driver_minutes": t["driver_minutes"],
                                 "unit_deadline_hours": t["driver_terms"]["unit_deadline_hours"],
                                 "expected_usd": t["expected_usd"], "per_session_hard_cap_usd": caps[a],
                                 "max_price_per_pod_hour": t["price_per_hour"], "attempt_rule": t["attempt_rule"]}
                                 for a, t in train.items()}}},
                             "need_usd": q["funding"]["need_train_usd"], "schedule": q["schedules"]["recommended"]}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--round", type=int, default=2)
    a = ap.parse_args(argv)
    from stages.multi_operator_initialization import rounds as RR
    rnd = RR.get(a.round)
    q = quote(a.live, rnd=rnd)
    if a.write:
        from stages.multi_operator_initialization import round2 as R2
        C.write_json(out_path(rnd), q)
        kept = []
        for k, doc in proposals(q, rnd).items():
            #: a proposal is rewritten only while no grant of its kind exists: a grant names its proposal by sha256
            if (C.LOGS / "budget" / "approvals" / f"{k}_grant.json").is_file():
                kept.append(k)
                continue
            C.write_json(R2.proposal_path(k), doc)
        print(f"wrote {C.rel(out_path(rnd))} and the proposals" + (f" (kept as granted: {kept})" if kept else ""))
    print(json.dumps({"funding": q["funding"],
                      "prep": {k: q["prep"][k] for k in ("driver_minutes", "expected_minutes_billed", "expected_usd")}
                      | {"cap": q["prep"]["cap"]["all_in_usd"], "resources": q["prep"]["resources"]},
                      "train": {k: {x: v[x] for x in ("driver_minutes", "expected_hours", "bound_hours", "expected_usd")}
                                | {"cap": v["cap"]["all_in_usd"]} for k, v in q["train"].items()},
                      "storage": q["storage"]["gib"], "fits": q["storage"].get("fits"),
                      "shortfall_gib": q["storage"].get("shortfall_gib"),
                      "schedules": {k: {x: v.get(x) for x in ("wall_clock_hours_expected", "extra_usd",
                                                              "relay_peak_gib")} for k, v in q["schedules"].items()
                                    if isinstance(v, dict)}}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
