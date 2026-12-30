#!/usr/bin/env python3
"""MOI round 2's quote ($0, dev box): every session the round needs, priced from MEASURED round-1 sessions and the
DERIVED round-2 step times, with the funding position, the storage peaks and the schedule options.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/round2_quote.py [--live] [--write]

* **Calibration session** (kind ``moi_r2_prep``, one L40S, the three arms in turn): the fixed parts (setup, contract,
  inputs, teacher load) once; per arm the build, the init's durable copy (scaled by bytes), the vLLM smoke check, the
  full-term passes on the eight registered batches, the robust passes (counted for every arm in the bound: whether an
  arm has persistent outliers is unknown until it is measured) and the engineering steps -- each part the measured
  round-1 one (``moi_prep_20261228_110428`` and ``moi_recal_20261229_201109``, the 2B hybrid: a 1B arm's passes run the
  same teacher and are no slower).
* **Training sessions** (kind ``moi_r2_train``, one L40S per arm): setup, setup-to-train-start (with the engine check
  for a recurrent arm), the final's copy scaled by bytes, both evaluations and the session end measured on the robust
  hybrid's session (``moi_robust_train_20261229_232138``); the training the derived all-in step x 9,701
  (``plans/round2/structure.json :: estimates``; expected and bound).
* **Bound and cap** (round 1's rules, `quote.py`): every measured part x 1.5, the training at its derived bound (the
  largest reference prediction x 1.15), a 10-minute closeout; the cap the bound minutes at the round's price bound plus
  the container disk; a $1.00 teardown reserve per session.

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

SCHEMA = "aadistill.stage1.multi_operator_initialization.round2_quote/v1"
OUT = C.RESULTS / "moi_round2_quote.json"
GIB = 2 ** 30
BOUND_FACTOR = 1.5
CLOSEOUT_MINUTES = 10.0
TEARDOWN_RESERVE_USD = 1.0
STEPS = 9701
RUNS = "logs/stages/stage-1/multi_operator_initialization/runs"
PREP_RUN, RECAL_RUN, TRAIN_RUN = ("moi_prep_20261228_110428", "moi_recal_20261229_201109",
                                  "moi_robust_train_20261229_232138")
TRAIN_UNIT = "moi_ffn4864_q24_u28-s20260726"
DISK_GB = {"prep": 100, "train": 150}
MEASURED_INIT_BYTES = 4044532736       #: the 2B hybrid's bf16 init the prep session copied (structure.json)
MEASURED_FINAL_BYTES = 8089065472      #: its fp32 final the training session copied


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


def prep_parts(root: Path = C.REPO) -> dict:
    """MEASURED minutes of round 1's prep and recalibration sessions, split into once-per-session and per-arm parts."""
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
    """MEASURED minutes of the robust hybrid's training session (one L40S), the training itself apart."""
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


def rate(p: float, disk_gb: int) -> float:
    from shared.study_engineering import DISK_USD_PER_GB_MONTH
    return p + disk_gb * DISK_USD_PER_GB_MONTH / (24 * 30.4375)


def price(root: Path = C.REPO) -> float:
    return float(C.round_doc(root)["gpu"]["price_bound_usd_per_hour"])


def prep_session(st: dict, p: float, root: Path = C.REPO) -> dict:
    pp = prep_parts(root)
    per = {}
    for key, a in st["arms"].items():
        x = dict(pp["per_arm"])
        b = a["final"]["checkpoint_bytes"]["init_bf16"]
        x["init_durable"] = round(x.pop("init_durable_measured_2b") * b / MEASURED_INIT_BYTES, 2)
        per[a["arm"]] = x
    once = sum(pp["once"].values())
    exp_min = once + sum(sum(v.values()) for v in per.values()) + CLOSEOUT_MINUTES
    bound_min = BOUND_FACTOR * (once + sum(sum(v.values()) for v in per.values())) + CLOSEOUT_MINUTES
    r = rate(p, DISK_GB["prep"])
    return {"kind": "moi_r2_prep", "gpus": 1, "container_disk_gb": DISK_GB["prep"], "price_per_hour": p,
            "parts_minutes": {"once": pp["once"], "per_arm": per}, "closeout_minutes": CLOSEOUT_MINUTES,
            "expected_minutes": round(exp_min, 1), "bound_minutes": round(bound_min, 1),
            "expected_usd": round(exp_min / 60 * r, 4), "cap_usd": round(bound_min / 60 * r, 4),
            "teardown_reserve_usd": TEARDOWN_RESERVE_USD,
            "labels": {"measured": "every part (round 1's 2B prep and recalibration sessions)",
                       "derived": "the init's durable copy scaled by its bf16 bytes",
                       "assumed": ["robust passes counted for every arm (an arm without persistent outliers skips them)",
                                   "a 1B arm's passes no slower than the 2B hybrid's (the same 4B teacher forward)",
                                   f"{CLOSEOUT_MINUTES:.0f} min closeout"]},
            "source": pp["source"]}


def train_session(a: dict, est: dict, p: float, root: Path = C.REPO) -> dict:
    tp = train_parts(root)
    hybrid = "depth" in a
    parts = {"setup": tp["setup"],
             "setup_to_train_start": tp["setup_to_train_start_with_engine_check" if hybrid else
                                        "setup_to_train_start_without_engine_check"],
             "final_durable": round(tp["final_durable_measured_2b"] * a["final"]["checkpoint_bytes"]["final_fp32"]
                                    / MEASURED_FINAL_BYTES, 2),
             "evaluation_thinking": tp["evaluation_thinking"], "evaluation_non_thinking": tp["evaluation_non_thinking"],
             "session_end": tp["session_end"]}
    s = est["step"]
    tr_e, tr_b = s["expected_all_in_seconds"] * STEPS / 60, s["bound_all_in_seconds"] * STEPS / 60
    other = sum(parts.values())
    exp_min = other + tr_e + CLOSEOUT_MINUTES
    bound_min = BOUND_FACTOR * other + tr_b + CLOSEOUT_MINUTES
    r = rate(p, DISK_GB["train"])
    return {"kind": "moi_r2_train", "arm": a["arm"], "gpus": 1, "container_disk_gb": DISK_GB["train"],
            "price_per_hour": p, "parts_minutes": parts,
            "training_minutes": {"expected": round(tr_e, 1), "bound": round(tr_b, 1),
                                 "expected_seconds_per_step": s["expected_all_in_seconds"],
                                 "bound_seconds_per_step": s["bound_all_in_seconds"]},
            "expected_minutes": round(exp_min, 1), "bound_minutes": round(bound_min, 1),
            "expected_hours": round(exp_min / 60, 2), "bound_hours": round(bound_min / 60, 2),
            "expected_usd": round(exp_min / 60 * r, 4), "cap_usd": round(bound_min / 60 * r, 4),
            "teardown_reserve_usd": TEARDOWN_RESERVE_USD,
            "labels": {"measured": "setup, setup-to-train-start" + (" with the engine check" if hybrid else
                                                                    " (the engine check's minutes taken out: a stock "
                                                                    "arm runs none)")
                                   + ", both evaluations, the session end (the robust 2B hybrid's session)",
                       "derived": "the training (structure estimates: FLOPs-scaled from measured sessions) and the "
                                  "final's copy (by bytes)",
                       "assumed": ["a 1B arm's evaluations take no longer than the 2B hybrid's (the protocol caps each "
                                   "generation at 8,192 tokens; degeneration stops may differ)",
                                   f"{CLOSEOUT_MINUTES:.0f} min closeout"]},
            "source": tp["source"]}


def storage(st: dict, relay_live: dict | None = None, dev: dict | None = None) -> dict:
    """Relay peaks of the schedules: every init kept (training reads it; it is the arm's evidence), each training arm's
    two-copy rotation (two save points while a new one hands off; the final beside one), the finished arms' finals."""
    arms = list(st["arms"].values())
    init = sum(a["final"]["checkpoint_bytes"]["init_bf16"] for a in arms)
    rot = {a["arm"]: max(2 * a["final"]["checkpoint_bytes"]["save_point"],
                         a["final"]["checkpoint_bytes"]["save_point"] + a["final"]["checkpoint_bytes"]["final_fp32"])
           for a in arms}
    fin = {a["arm"]: a["final"]["checkpoint_bytes"]["final_fp32"] for a in arms}
    seq = init + max(rot[x] + sum(fin[y] for y in fin if y != x) for x in rot)
    big2 = sorted(rot, key=lambda x: rot[x])[-2:]
    two = init + sum(rot[x] for x in big2) + sum(fin[y] for y in fin if y not in big2)
    three = init + sum(rot.values())
    kept = init + sum(fin.values())
    out = {"bytes": {"inits_bf16": init, "rotation_peak_per_arm": rot, "finals_fp32": fin,
                     "sequential_peak": seq, "two_parallel_peak": two, "three_parallel_peak": three,
                     "kept_after_round": kept},
           "gib": {"sequential_peak": round(seq / GIB, 2), "two_parallel_peak": round(two / GIB, 2),
                   "three_parallel_peak": round(three / GIB, 2), "kept_after_round": round(kept / GIB, 2)},
           "rule": "relay bytes at their formula sizes (2P / 4P / 4P + 8T); the dev box receives evidence only "
                   "(tens of MB per arm); no network volume, no storage purchase"}
    if relay_live is not None:
        h = float(relay_live["headroom_gib"])
        out["relay_live"] = {k: relay_live[k] for k in ("headroom_gib", "used_gib", "utc")}
        out["fits"] = {k: out["gib"][k] + 1.0 <= h for k in ("sequential_peak", "two_parallel_peak",
                                                              "three_parallel_peak")}
        out["fits_rule"] = "peak + the round's 1.0 GiB relay margin within the live headroom"
    if dev is not None:
        out["dev_box_live"] = {k: dev[k] for k in ("path", "free_gib", "utc")}
    return out


def schedules(prep: dict, train: dict[str, dict], stg: dict) -> dict:
    tr = list(train.values())
    seq_h = sum(t["expected_hours"] for t in tr)
    by = sorted(tr, key=lambda t: t["expected_hours"])
    # two GPUs on one pod for the two longest arms (the pair session), the shortest alone afterwards
    pair = by[-2:]
    pair_h = max(t["expected_hours"] for t in pair)
    idle_h = pair_h - min(t["expected_hours"] for t in pair)
    p = tr[0]["price_per_hour"]
    return {"sequential_one_gpu": {"wall_clock_hours_expected": round(seq_h + prep["expected_minutes"] / 60, 1),
                                   "idle_gpu_hours": 0.0, "extra_usd": 0.0,
                                   "relay_peak_gib": stg["gib"]["sequential_peak"],
                                   "reading": "one billing resource at a time; each arm its own session (the robust "
                                              "recipe's single-arm path, unchanged); the lowest cost and storage peak"},
            "pair_then_one": {"wall_clock_hours_expected": round(pair_h + by[0]["expected_hours"]
                                                                 + prep["expected_minutes"] / 60, 1),
                              "pair": [t["arm"] for t in pair], "idle_gpu_hours": round(idle_h, 2),
                              "extra_usd": round(idle_h * p, 2),
                              "relay_peak_gib": stg["gib"]["two_parallel_peak"],
                              "reading": "the two longest arms on one 2 x L40S pod (the pair driver, two independent "
                                         "single-GPU processes, no DDP), the third alone afterwards: shorter wall "
                                         "clock, the faster arm's GPU idles until the slower finishes"},
            "three_parallel": {"relay_peak_gib": stg["gib"]["three_parallel_peak"],
                               "reading": "three arms at once: the relay peak exceeds the live headroom (three "
                                          "rotations); the pair driver runs two arms; not proposed"},
            "recommended": "sequential_one_gpu"}


def quote(live: bool = False, root: Path = C.REPO) -> dict:
    from stages.multi_operator_initialization import round2_structure as R2S
    st = C.read_json(Path(root) / C.rel(R2S.structure_path()))
    p = price(root)
    prep = prep_session(st, p, root)
    train = {a["arm"]: train_session(a, st["estimates"]["arms"][k], p, root) for k, a in st["arms"].items()}
    need_prep = round(prep["cap_usd"] + TEARDOWN_RESERVE_USD, 4)
    need_train = round(sum(t["cap_usd"] + TEARDOWN_RESERVE_USD for t in train.values()), 4)
    exp_total = round(prep["expected_usd"] + sum(t["expected_usd"] for t in train.values()), 4)
    funding = {"expected_usd": exp_total, "need_prep_usd": need_prep, "need_train_usd": need_train,
               "need_total_usd": round(need_prep + need_train, 4),
               "rule": "per session its cap (the bound minutes at the price bound, disk included) + the $1.00 teardown "
                       "reserve; each kind its own grant, never a closed kind's remainder"}
    relay_live = dev = None
    if live:
        from shared import study_engineering as SE
        from stages.depth_merge import storage as STO
        pos = SE.live_position()
        relay_live, dev = STO.live(), STO.dev_box_live()
        rem, bal = float(pos["project_remaining_usd"]), float(pos.get("balance_usd") or 0.0)
        funding["live"] = {k: pos.get(k) for k in ("fetched_utc", "provider_billed_usd", "committed_usd",
                                                   "project_cap_usd", "project_remaining_usd", "balance_usd",
                                                   "account_pods", "account_volumes")}
        funding["prep_fits"] = need_prep <= min(rem, bal)
        funding["total_fits"] = funding["need_total_usd"] <= min(rem, bal)
        funding["shortfall_total_usd"] = round(max(0.0, funding["need_total_usd"] - min(rem, bal)), 4)
        funding["shortfall_after_prep_usd"] = round(max(0.0, need_train - (min(rem, bal) - need_prep)), 4)
        funding["project_cap_needed_usd"] = round(float(pos["committed_usd"]) + funding["need_total_usd"], 4)
    stg = storage(st, relay_live, dev)
    return {"schema": SCHEMA, "computed_utc": C.utc(), "price_bound_usd_per_hour": p,
            "prep": prep, "train": train, "funding": funding, "storage": stg,
            "schedules": schedules(prep, train, stg),
            "hardware": ("NVIDIA L40S, secure cloud, at most the round's price bound per hour, any datacenter with "
                         "stock, no network volume; an A100 only after a measured L40S out-of-memory (AGENTS.md P8.2)"),
            "not_counted": ["the teacher, the A-MIX pack and the evaluation set (already on the relay / in the image)",
                            "round 1's closed kinds' remainders (void)", "any retry: a failed attempt is a new run "
                                                                         "inside the same kind's cap"],
            "authorizes": "nothing"}


def proposals(q: dict) -> dict:
    live = q["funding"].get("live") or {}
    prep, train = q["prep"], q["train"]
    common = {"schema": "aadistill.dmr1.proposal/v1", "study": "MOI", "round": 2, "status": "proposed",
              "recorded_utc": C.utc(), "decision": "PENDING", "granted_by": "nobody",
              "teardown_reserve_usd": TEARDOWN_RESERVE_USD, "authorizes": "nothing: a proposal; the maintainer's grant "
                                                                          "decides", "gpus": {"NVIDIA L40S": q["price_bound_usd_per_hour"]},
              "project_cumulative_cap_usd": live.get("project_cap_usd"), "hardware": q["hardware"]}
    return {"moi_r2_prep": {**common, "kind": "moi_r2_prep", "gpu_count_max": 1,
                            "scope": "ONE session on one L40S: each round-2 arm's untrained init built from the original "
                                     "teacher (width -> depth), made durable and smoke-checked; on its eight registered "
                                     "batches the full-term passes, its persistent outliers by the registered rule and "
                                     "(when it has any) the robust passes; the engineering steps (step time, memory); "
                                     "nothing trained. The exclusion sets and coefficients are frozen afterwards on the "
                                     "dev box by the rule ($0)",
                            "ceiling_usd": prep["cap_usd"], "per_session_hard_cap_usd": prep["cap_usd"],
                            "need_usd": q["funding"]["need_prep_usd"], "terms": prep},
            "moi_r2_train": {**common, "kind": "moi_r2_train", "gpu_count_max": 1,
                             "scope": "the three arms' formal trainings, one single-GPU session each (9,701 steps of "
                                      "0.25 CE + KD + lambda_arm x robust MOS from the adopted init), each final "
                                      "durable and evaluated in both modes; issued only after every arm's formal plan "
                                      "exists (adopted init, frozen exclusion and coefficient)",
                             "per_arm": {a: {"expected_usd": t["expected_usd"], "per_session_hard_cap_usd": t["cap_usd"],
                                             "bound_hours": t["bound_hours"]} for a, t in train.items()},
                             "ceiling_usd": round(sum(t["cap_usd"] for t in train.values()), 4),
                             "need_usd": q["funding"]["need_train_usd"], "schedule": q["schedules"]["recommended"]}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    q = quote(a.live)
    if a.write:
        C.write_json(OUT, q)
        for k, doc in proposals(q).items():
            C.write_json(C.PLANS / "round2" / f"proposal_{k}.json", doc)
        print(f"wrote {C.rel(OUT)} and the two proposals")
    print(json.dumps({"funding": q["funding"], "prep": {k: q["prep"][k] for k in ("expected_minutes", "bound_minutes",
                                                                                  "expected_usd", "cap_usd")},
                      "train": {k: {x: v[x] for x in ("expected_hours", "bound_hours", "expected_usd", "cap_usd")}
                                for k, v in q["train"].items()},
                      "storage": q["storage"]["gib"], "fits": q["storage"].get("fits"),
                      "schedules": {k: {x: v.get(x) for x in ("wall_clock_hours_expected", "extra_usd",
                                                              "relay_peak_gib")} for k, v in q["schedules"].items()
                                    if isinstance(v, dict)}}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
