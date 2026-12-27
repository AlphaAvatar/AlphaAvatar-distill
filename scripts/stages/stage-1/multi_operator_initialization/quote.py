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

**Money**: what is already spent or built is not counted again (the Q24 init, the pack, the comparator's sets); the
closed ``mos_train`` kind's remainder funds nothing. The live position is read from the provider (fail closed); the
shortfall is the requests' caps and reserves against what the project cap leaves and against the balance.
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


def arm_parts(root: Path = C.REPO) -> dict:
    """Each arm's parts: the second seed as Q24 + MOS measured; the hybrid derived (module docstring)."""
    st = C.read_json(Path(root) / C.rel(C.STRUCTURE))["hybrid"]
    q, u = session_parts("q24_mos", root), session_parts("ufl_s2", root)
    qm, um = q["minutes"], u["minutes"]
    est = st["estimates"]["step"]
    meas = C.read_json(Path(root) / C.rel(C.STRUCTURE))["measured"]["q24_mos"]["all_in_seconds_per_step"]
    r_exp, r_bound = est["expected_all_in_seconds"] / meas, est["bound_all_in_seconds"] / meas
    mos_plan = C.read_json(C.source_path("training_plan", root))["units"][0]["bytes"]
    fb = st["final"]["checkpoint_bytes"]
    sp, fn = fb["save_point"] / mos_plan["save_point"], fb["final_fp32"] / mos_plan["final"]
    hy = dict(qm)
    hy.update(training=round(qm["training"] * r_exp, 2), save_point_copy_max=round(qm["save_point_copy_max"] * sp, 2),
              final_copy=round(qm["final_copy"] * fn, 2), final_durable=round(qm["final_durable"] * fn, 2),
              setup_to_train_start=max(qm["setup_to_train_start"], um["setup_to_train_start"]),
              evaluation_thinking=max(qm["evaluation_thinking"], um["evaluation_thinking"]),
              evaluation_non_thinking=max(qm["evaluation_non_thinking"], um["evaluation_non_thinking"]))
    return {C.hybrid_arm(root): {"minutes": hy, "basis": "DERIVED: Q24 + MOS's measured session, training x the "
                                                        f"structure's expected step ratio {r_exp:.4f} (bound "
                                                        f"{r_bound:.4f}); setup-to-train-start (engine check "
                                                        "included) and both evaluations the larger of Q24 + MOS's and "
                                                        "U-FL seed 2's; copies by bytes",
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


def prep_terms(p: float, root: Path = C.REPO) -> dict:
    """The prep session on one L40S (module docstring)."""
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
    parts = {**PREP_ASSUMED,
             "fetch_q24_init_and_pack": round((ms["FETCHED"] - ms["PREFLIGHT_OK"]) / 60, 2),
             "teacher_load_materialize_keep_save": round((8.9 + build_s) / 60, 2),
             "relay_put_verify": round(relay_s / 60, 2),
             "vllm_smoke_recurrent": round(float(smoke["seconds"]) * 1.5 / 60, 2),
             "calibration_load": round((ms["LOADED"] - ms["FETCHED"]) / 60, 2),
             "calibration_passes_8_batches": round(sum(passes_s) * ratio / 60, 2),
             "engineering_typical_and_worst": round((sum(mod_steps) * ratio + 2 * 60.0) / 60, 2)}
    expected = round(sum(parts.values()), 1)
    driver = round(expected * BOUND_FACTOR, 1)
    at = S.launcher_pricing(L.VARIANT, L.Authorization, C.kinds(root)["prep"], None, p)(driver)
    setup = (ms["SETUP_DONE"] - created) / 60
    disk = int(C.round_doc(root)["gpu"]["container_disk_gb"]["prep"])
    rate = p + disk * DISK_USD_PER_GB_MONTH / (24 * 30.4375)
    exp_min = setup + expected + CLOSEOUT_MINUTES
    return {"kind": C.kinds(root)["prep"], "gpus": 1, "price_per_hour": p, "container_disk_gb": disk,
            "parts_minutes_expected": parts,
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


def relay_need(root: Path = C.REPO) -> dict:
    """What each request adds to the relay: the prep session the hybrid's init (+ mapping, margin); the pair the two
    rotations under the relay lock (`depth_merge.session.pair_relay_need`, first runs), each object at its admission
    size. The Q24 init, the pack and every existing final are on the relay already: never counted again."""
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import plans as P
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
    return {"prep_bytes": L.init_relay_bytes(), "prep_gib": round(L.init_relay_bytes() / GIB, 2),
            "pair": {k: pair[k] for k in ("rotation_bytes", "finals_bytes", "peak_bytes", "margin_bytes",
                                          "need_bytes", "need_gib", "unlocked_need_gib", "rule")},
            "per_arm_need_gib": {a: n["need_gib"] for a, n in needs.items()},
            "after_the_round": {"kept": "both finals (fp32, ~8.1 GB each) on the relay, as MOS's final; every save point "
                                        "removed; the hybrid's init (4.0 GB) kept as the current experiment's init",
                                "added_bytes": int(sum(int(pl["units"][0]["bytes"]["final"]) for pl in plans.values())
                                                   + L.init_relay_bytes())}}


def container_disk(t: dict, root: Path = C.REPO) -> dict:
    """The pair pod's derived disk peak against its registered Container Disk: the teacher once (shared, read-only),
    per arm its init, two save points during a handoff, its final, the vLLM package of its final and the evaluation's
    working set, plus the environment; the prep pod's likewise."""
    gb = 1e9
    hy = C.read_json(Path(root) / C.rel(C.STRUCTURE))["hybrid"]["final"]["checkpoint_bytes"]
    q = C.read_json(C.source_path("training_plan", root))["units"][0]["bytes"]
    env, teacher, evals = 30.0, 8.05, 5.0
    arm = {C.hybrid_arm(root): (hy["init_bf16"] + 2 * hy["save_point"] + 2 * hy["final_fp32"]) / gb + evals,
           C.seed2(root)["name"]: (q["init"] + 2 * q["save_point"] + 2 * q["final"]) / gb + evals}
    pair_peak = env + teacher + sum(arm.values())
    prep_peak = env + teacher + (4.06 + 2 * hy["init_bf16"] + hy["final_fp32"]) / gb + 2.0
    return {"pair": {"peak_gb": round(pair_peak, 1), "registered_gb": t["train"]["container_disk_gb"],
                     "per_arm_gb": {a: round(v, 1) for a, v in arm.items()}, "fits": pair_peak <= t["train"]["container_disk_gb"]},
            "prep": {"peak_gb": round(prep_peak, 1), "registered_gb": t["prep"]["container_disk_gb"],
                     "fits": prep_peak <= t["prep"]["container_disk_gb"]},
            "rule": "DERIVED: environment 30 GB, the bf16 teacher 8.05 GB once; per arm its bf16 init, two save points "
                    "(a handoff holds both) and its fp32 final twice (the trainer's and the evaluation package), 5 GB "
                    "evaluation working set; prep: the Q24 init, the hybrid's products and a recurrent package, the "
                    "fp32 student's engineering copy in memory only"}


#: the relay objects that could make room for the pair, each with what keeps it (no other object qualifies: the Q24
#: init is the second seed's input, the wheelhouses are setup's, the permanent controls and the 0.6B initialization
#: are protected by the relay tools, the rest are evidence)
RELAY_CANDIDATES = (
    ("durable/stage1_ffn_attention_allocation/faa_ffn4480_q8/faa_ffn4480_q8-s20260726", "FAA Q8 final (269b8f18...)",
     "FAA complete; Q8 measured below the central arm and Q24; no keep decision and no declared consumer found",
     ["relocate to the dev box (place only)", "retire under AGENTS.md 2.5 after the consumer audit, with its tombstone"]),
    ("durable/stage1_ffn_attention_allocation/faa_ffn4480_q8/init", "FAA Q8 untrained init",
     "FAA complete; no Q8 second seed or follow-up registered", ["relocate to the dev box", "retire under 2.5"]),
    ("durable/stage1_ffn_attention_allocation/faa_ffn3200_q24/faa_ffn3200_q24-s20260726", "FAA Q24 final (8ff9cf7d...)",
     "KEPT by the maintainer (MOS closeout 2026-12-27)", ["relocate to the dev box (place only, verified)"]),
    ("durable/stage1_module_output_supervision/mos_q24/mos_q24-s20260726", "Q24 + MOS seed 1 final (e4175b18...)",
     "KEPT by the maintainer (MOS closeout 2026-12-27); this round reads its sealed sets, not its bytes",
     ["relocate to the dev box (place only, verified)"]))


def relay_objects() -> dict:
    """The relay's objects by prefix (read-only listing)."""
    from huggingface_hub import HfApi
    import os
    from shared.deployment import MAIN_RELAY
    tok = Path(os.path.expanduser("~/.cache/huggingface/token")).read_text().strip()
    out = {}
    for f in HfApi(token=tok).list_repo_tree(MAIN_RELAY, recursive=True, repo_type="model"):
        size = getattr(f, "size", None)
        if size is None:
            continue
        lfs = getattr(f, "lfs", None)
        for k, *_ in RELAY_CANDIDATES:
            if f.path.startswith(k + "/"):
                out[k] = out.get(k, 0) + int(lfs.size if lfs else size)
    return out


def storage_plan(relay_live: dict, need: dict, dev: dict) -> dict:
    """The pair's relay shortfall after the prep session, and the objects that could close it (none moved here)."""
    objs = relay_objects()
    head = int(relay_live["headroom_bytes"]) - int(need["prep_bytes"])
    short = int(need["pair"]["need_bytes"]) - head
    rows = [{"prefix": k, "what": w, "bytes": objs.get(k, 0), "gib": round(objs.get(k, 0) / GIB, 2), "status": s,
             "options": o} for k, w, s, o in RELAY_CANDIDATES]
    freed = sum(r["bytes"] for r in rows)
    q8 = sum(r["bytes"] for r in rows[:2])
    return {"headroom_after_prep_gib": round(head / GIB, 2), "pair_need_gib": need["pair"]["need_gib"],
            "shortfall_gib": round(max(0, short) / GIB, 2), "candidates": rows,
            "option_a": {"what": "relocate all four to the dev box (download to a separate directory, re-hash every "
                                 "file against its record, load-check, register the place, tombstone the relay copy; "
                                 "scripts/shared/artifact_location.py), no identity changes",
                         "frees_gib": round(freed / GIB, 2), "slack_gib": round((freed - short) / GIB, 2),
                         "dev_box_free_after_gib": round((int(dev["free_bytes"]) - freed) / GIB, 2)},
            "option_b": {"what": "retire the Q8 final and init under AGENTS.md 2.5 (consumer audit, tombstone; FAA's "
                                 "sets and records stay) and relocate the two kept finals",
                         "frees_gib": round(freed / GIB, 2), "slack_gib": round((freed - short) / GIB, 2),
                         "dev_box_free_after_gib": round((int(dev["free_bytes"]) - (freed - q8)) / GIB, 2)},
            "not_done": "nothing is moved, retired or bought in this round; the maintainer chooses; the relay's headroom "
                        "is read live again at every issue and launch"}


def funding(t: dict, pos: dict | None, root: Path = C.REPO) -> dict:
    prep = float(t["prep"]["cap"]["all_in_usd"]) + TEARDOWN_RESERVE_USD
    train = float(t["train"]["cap"]["all_in_usd"]) + TEARDOWN_RESERVE_USD
    out = {"prep_need_usd": round(prep, 4), "train_need_usd": round(train, 4), "both_usd": round(prep + train, 4),
           "rule": "each request's cap (the launcher's all-in at its driver-minute bound) + the $1.00 teardown reserve; "
                   "the closed mos_train kind's remainder funds nothing"}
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
    p = price()
    t = {"prep": prep_terms(p, root), "train": train_terms(p, root)}
    pos = None
    storage = {"relay": relay_need(root), "container_disk": container_disk(t, root)}
    if live:
        from shared import study_engineering as SE
        from stages.depth_merge import storage as STO
        pos = SE.live_position()
        r = STO.live()
        storage["relay"]["live"] = {k: r[k] for k in ("headroom_gib", "used_gib", "utc")}
        storage["relay"]["live"]["prep_fits"] = r["headroom_bytes"] >= storage["relay"]["prep_bytes"]
        storage["relay"]["live"]["pair_fits_after_prep"] = (r["headroom_bytes"] - storage["relay"]["prep_bytes"]
                                                           >= storage["relay"]["pair"]["need_bytes"])
        dev = STO.dev_box_live()
        storage["relay_plan"] = storage_plan(r, storage["relay"], dev)
        storage["dev_box"] = {k: dev[k] for k in ("path", "free_gib", "utc", "note")}
        storage["dev_box"]["need_gib"] = {"prep_evidence": 0.5, "pair_evidence": 1.5, "reserve": 2.0}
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
    out[pr["kind"]] = {**base, "kind": pr["kind"], "gpu_count_max": 1, "project_cumulative_cap_usd": cap_now,
                       "scope": "ONE prep session: the hybrid's untrained init built from the original teacher (width -> "
                                "depth), gated against Q24's bytes, durable on the relay, smoke-loaded in vLLM; its MOS "
                                "coefficient's gradient passes on MOS's 8 registered batches and its engineering steps "
                                "(memory, step time); nothing trained on, evaluated, selected or uploaded but the init",
                       "ceiling_usd": pr["cap"]["all_in_usd"], "per_session_hard_cap_usd": pr["cap"]["all_in_usd"],
                       "ceiling_rule": "every attempt inside the one ceiling; a durable init and a recorded batch are "
                                       "never rebuilt or re-measured (the driver's takeover)",
                       "kinds": {pr["kind"]: {"driver_minutes": pr["driver_minutes"], "expected_usd": pr["expected_usd"],
                                              "per_session_hard_cap_usd": pr["cap"]["all_in_usd"],
                                              "max_price_per_pod_hour": p}},
                       "hardware": f"one NVIDIA L40S, secure cloud, at most ${p:.2f}/h, any datacenter, "
                                   f"{pr['container_disk_gb']} GB container disk, no network volume; the drawn "
                                   "container's memory admitted from the create answer before setup",
                       "terms": pr, "funding": {k: f.get(k) for k in ("prep_need_usd", "prep_fits_cap",
                                                                      "prep_fits_balance", "live")}}
    out[tr["kind"]] = {**base, "kind": tr["kind"], "gpu_count_max": 2,
                       "project_cumulative_cap_usd": f.get("project_cap_needed_usd") or cap_now,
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
    a = ap.parse_args(argv)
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
