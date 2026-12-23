#!/usr/bin/env python3
"""FAA's money and storage ($0): per-arm memory and time, the build session's and the pair session's terms and caps,
the storage plan (dev box, relay, container disk) at every stage, the funding position, and the two proposals.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/ffn_attention_allocation/quote.py --live --write     # read the provider, relay and disk
    ... quote.py --write                                                             # re-derive from the last reading

Live readings are read-only and free: the provider's billing and balance (`shared.project_position`), the relay's
quota by LFS-batch bisection (`depth_merge.storage.live`, nothing stored), the dev box's ``df``, the GPU listing
(`runpodctl gpu list`). Nothing is created, issued or granted.

Time and memory come from the CENTRAL arm's MEASURED L40S session (the same 36 blocks, recipe and chain), scaled per
arm by its structure (`structures.py`): training by the training-FLOPs ratio, copies by their bytes. The pair's
execution rules (start barrier, relay lock, setup x 1.2, an assumed 5% step slowdown -- FL's pair measured 0.3-0.7%)
are the FL round's mechanism (`depth_recurrence.fl_quote.attempt_rules`), never its memory, disk, speed or cost
constants. The pair pod bills both GPUs until the SLOWER arm ends: the faster arm's idle tail is priced.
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

from stages.ffn_attention_allocation import common as C  # noqa: E402

GIB = 2 ** 30
TEARDOWN_RESERVE_USD = 1.0
DEV_BOX_RESERVE_BYTES = 2 * GIB
QUOTE = "faa_quote.json"
STORAGE = "faa_storage.json"
#: the build's parts beyond the measured ones (assumed, each labelled): the session's inputs and contract, the vLLM
#: smoke check (engine load at 8,192 measured 56-118 s in the engine checks, plus two short continuations), the report
BUILD_ASSUMED = {"session_inputs_and_contract": 2.0, "vllm_smoke_per_arm": 5.0, "report": 0.5}
BUILD_BOUND_FACTOR = 1.5
#: the closeout after the driver ends (teardown, collection, provider confirmation), FL's rule
CLOSEOUT_MINUTES = 10.0


def price() -> float:
    return float(C.round_doc()["gpu"]["price_bound_usd_per_hour"])


def _markers(p: Path) -> dict[str, float]:
    out = {}
    for line in Path(p).read_text().splitlines():
        if "MARKER:" in line:
            t = calendar.timegm(time.strptime(line.split()[0], "%Y-%m-%dT%H:%M:%SZ"))
            out.setdefault(line.split("MARKER:", 1)[1].strip(), float(t))
    return out


def central_parts(root: Path = REPO) -> dict:
    """The central arm's measured session, its seed-20260726 unit, in minutes (one L40S, one arm)."""
    from stages.ffn_attention_allocation import baseline as B
    rd = B.run_dir(root)
    scr = Path(C.read_json(rd / "closeout/phase2_completion.json")["scr"])
    ms = _markers(scr / "store/driver.status")
    created = float(C.read_json(rd / "runtime/session.json")["start"]["start_epoch"])
    u = C.central(root)["unit"]
    sp = C.read_json(rd / f"evidence/{u}/savepoints.json")
    fin = C.read_json(rd / f"evidence/{u}/final.json")
    last = [k for k in ms if k.startswith("UNIT_DONE:")][-1]
    out = {"setup": (ms["SETUP_DONE"] - created) / 60,
           "setup_to_train_start": (ms[f"TRAIN_START:{u}"] - ms["SETUP_DONE"]) / 60,
           "training": (ms[f"TRAINED:{u}"] - ms[f"TRAIN_START:{u}"]) / 60,
           "final_durable": (ms[f"FINAL_DURABLE:{u}"] - ms[f"TRAINED:{u}"]) / 60,
           "evaluation_thinking": (ms[f"EVAL_DONE:{u}:H-T"] - ms[f"EVAL_START:{u}:H-T"]) / 60,
           "evaluation_non_thinking": (ms[f"EVAL_DONE:{u}:H-N"] - ms[f"EVAL_START:{u}:H-N"]) / 60,
           "session_end": (ms["ALL_DONE"] - ms[last]) / 60,
           "save_point_copy_max": max(float(r["upload_seconds"]) + float(r["verify_seconds"]) for r in sp) / 60,
           "final_copy": (float(fin["upload_seconds"]) + float(fin["verify_seconds"])) / 60}
    return {"run": rd.name, "unit": u, "minutes": {k: round(v, 2) for k, v in out.items()},
            "source": f"{C.rel(rd)} (runtime/session.json start, evidence/{u}/{{savepoints,final}}.json) and the "
                      "session's driver.status on the dev box"}


def arm_parts(arm: str, root: Path = REPO) -> dict:
    """The central parts scaled to ``arm``: training by its expected training-FLOPs ratio, the copies by their bytes;
    setup and evaluation as measured (the evaluation's generated lengths are the arm's own and unknown: its bound is
    the attempt rule's 1.5)."""
    st = C.read_json(Path(root) / C.rel(C.STRUCTURES))
    c = central_parts(root)["minutes"]
    a, cen = st["arms"][arm], st["central"]
    r = a["step"]["ratio_to_central"]["with_attention"]
    rb = a["step"]["bound_seconds"] / st["central"]["measured"]["all_in_seconds_per_step"]
    sp = a["checkpoint_bytes"]["save_point"] / cen["checkpoint_bytes"]["save_point"]
    fn = a["checkpoint_bytes"]["final_fp32"] / cen["checkpoint_bytes"]["final_fp32"]
    out = dict(c)
    out.update(training=round(c["training"] * r, 2), save_point_copy_max=round(c["save_point_copy_max"] * sp, 2),
               final_copy=round(c["final_copy"] * fn, 2), final_durable=round(c["final_durable"] * fn, 2))
    return {"minutes": out, "training_ratio_expected": r, "training_ratio_bound": round(rb, 5),
            "training_minutes_bound": round(c["training"] * rb, 2),
            "step_seconds": {"expected": a["step"]["expected_seconds"], "bound": a["step"]["bound_seconds"]},
            "memory": {k: a["memory"][k] for k in ("expected_peak_reserved_gib", "conservative_peak_reserved_gib",
                                                   "expected_margin_reserved_gib", "conservative_margin_reserved_gib",
                                                   "device_total_gib", "central_least_device_free_gib")}}


def _rules(m: dict, p: float, arm_name: str) -> tuple[dict, dict]:
    """FL's pair and one-arm rule shape (`fl_quote.attempt_rules`) on THIS round's measured terms: no gradient-monitor
    nodes (stock arms log none); the basis is the central arm's session."""
    from stages.depth_recurrence import fl_quote as FQ
    pair, one = FQ.attempt_rules(m, p)
    run = central_parts()["run"]
    for r in (pair, one):
        r["training"]["monitor_steps"] = []
        r["training"]["monitor_node_seconds"] = 0.0
        r["measured_in"] = {"central_arm_session": run, "scaled_to": arm_name}
        r["basis"] = (f"measured: the central arm's L40S session ({run}): setup-to-train-start, its step time scaled by "
                      "the arm's training-FLOPs ratio (structures.json), both evaluations and the final's copy scaled "
                      "by bytes; assumed: 30 min for the init's fetch, 10 min closeout")
    pair["pair"]["basis"] = ("barrier: the coordinator's timeout + the children's margin (pair_driver); relay: the other "
                             "arm's final copy and one save-point rotation (the central's slowest upload + verify, + 1.0 "
                             "min assumed handoff and removal), serialized by the relay lock; setup x 1.2 and a 5% step "
                             "slowdown ASSUMED (the FL pair measured 0.3-0.7% for two trainers on one pod)")
    return pair, one


def build_terms(p: float, root: Path = REPO) -> dict:
    """The build session on one L40S: parts from SOB1's measured FFN + attention build (its FFN step 211.2 s for two
    sizes sharing one pass, the journal's pass 185.3 s, the attention operator 85.0 s, the state evaluation 212.3 s,
    the relay put 55.7 s) and the assumed ones, x 1.5; priced by the launcher's own arithmetic."""
    from stages.depth_merge import session as S
    from stages.ffn_attention_allocation import launch as L
    from stages.single_operator_budget import phase1_driver  # noqa: F401  (the helpers the driver runs)
    b = C.read_json(Path(root) / "logs/stages/stage-1/single_operator_budget/runs" / C.central(root)["init_run"]
                    / "evidence/ffn_attention/records/build.json")
    rel = C.read_json(Path(root) / "logs/stages/stage-1/single_operator_budget/runs" / C.central(root)["init_run"]
                      / "evidence/ffn_attention/records/relay.json")
    pass_s, two_s = 185.27, float(b["ffn_seconds"])
    per_size = two_s - pass_s
    sizes = 2 + len(C.arm_names(root))
    total_build_s = (calendar.timegm(time.strptime(b["finished_utc"], "%Y-%m-%dT%H:%M:%SZ"))
                     - calendar.timegm(time.strptime(b["started_utc"], "%Y-%m-%dT%H:%M:%SZ")))
    state_s = float(b["state_evaluation"]["seconds"])
    rest_s = total_build_s - float(b["seconds_teacher"]) - two_s - state_s     #: gate child, mapping, materialize, save
    relay_s = sum(float(v.get("upload_seconds") or 0) + float(v.get("verify_seconds") or 0) for v in rel.values())
    n = len(C.arm_names(root))
    parts = {"session_inputs_and_contract": BUILD_ASSUMED["session_inputs_and_contract"],
             "teacher_load": round(float(b["seconds_teacher"]) / 60, 2),
             "ffn_one_pass_four_sizes": round((pass_s + sizes * per_size) / 60, 2),
             "attention_gate_and_child": round((84.97 + per_size) / 60, 2),
             "per_arm_materialize_save_reload": round(n * rest_s / 60, 2),
             "per_arm_state_evaluation": round(n * state_s / 60, 2),
             "per_arm_vllm_smoke": n * BUILD_ASSUMED["vllm_smoke_per_arm"],
             "per_arm_relay_put_verify": round(n * relay_s / 60, 2),
             "report": BUILD_ASSUMED["report"]}
    expected = round(sum(parts.values()), 1)
    driver = round(expected * BUILD_BOUND_FACTOR, 1)
    at = S.launcher_pricing(L.VARIANT, L.Authorization, C.kinds(root)["build"], None, p)(driver)
    setup = central_parts(root)["minutes"]["setup"]
    from shared.study_engineering import DISK_USD_PER_GB_MONTH
    disk = int(C.round_doc(root)["gpu"]["container_disk_gb"]["build"])
    rate = p + disk * DISK_USD_PER_GB_MONTH / (24 * 30.4375)
    exp_min = setup + expected + CLOSEOUT_MINUTES
    return {"gpus": 1, "price_per_hour": p, "container_disk_gb": disk, "parts_minutes_expected": parts,
            "basis": {"measured": f"SOB1's FFN + attention build ({C.central(root)['init_run']}): FFN {two_s} s for two "
                                  f"sizes, the journal's FFN pass {pass_s} s, state evaluation {state_s} s, the rest "
                                  f"{rest_s:.0f} s, the relay put + verify {relay_s:.1f} s; the journal's attention "
                                  "operator 85.0 s", "assumed": BUILD_ASSUMED},
            "driver_minutes_expected": expected, "bound_factor": BUILD_BOUND_FACTOR, "driver_minutes": driver,
            "expected_minutes_billed": round(exp_min, 1),
            "expected_usd": round(exp_min / 60 * rate, 2),
            "cap": {"hard_terminate_minutes": round(at["plan"].hard_terminate_minutes, 1),
                    "disk_gb": at["launch"].disk_gb, **at["all_in"]}}


def train_terms(p: float, root: Path = REPO) -> dict:
    from stages.depth_merge import session as S
    from stages.depth_recurrence import fl_quote as FQ
    from stages.ffn_attention_allocation import launch as L
    from shared.study_engineering import DISK_USD_PER_GB_MONTH
    arms = C.arm_names(root)
    per = {a: arm_parts(a, root) for a in arms}
    slow = {k: max(per[a]["minutes"][k] for a in arms) for k in per[arms[0]]["minutes"]}
    slow_arm = max(arms, key=lambda a: per[a]["minutes"]["training"])
    pair_rule, _ = _rules(slow, p, f"the slowest arm per part ({slow_arm}'s training)")
    one_rules = {a: _rules(per[a]["minutes"], p, a)[1] for a in arms}
    pair = FQ.driver_minutes_for(pair_rule, training_bound=FQ.TRAINING_BOUND / (1 + FQ.PAIR_TRAINING_SLOWDOWN))
    one = {a: FQ.driver_minutes_for(one_rules[a], training_bound=FQ.TRAINING_BOUND) for a in arms}
    kind = C.kinds(root)["train"]

    def priced(minutes: float, gpus: int, arm: str | None) -> dict:
        got = S.launcher_pricing(L.VARIANT, L.Authorization, kind, arm, p * gpus)(minutes)
        return {"price_per_hour_pod": round(p * gpus, 4), "disk_gb": got["launch"].disk_gb,
                "hard_terminate_minutes": round(got["plan"].hard_terminate_minutes, 1), **got["all_in"]}
    cap = priced(pair["driver_minutes"], 2, None)
    one_caps = {a: priced(one[a]["driver_minutes"], 1, a) for a in arms}
    #: the expected timeline (no bound factors): per arm from SETUP_DONE, and the pod until the slower arm ends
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
            "central_measured": central_parts(root), "per_arm": per, "slowest_per_part": slow,
            "attempt_rule": pair_rule, "arm_attempt_rules": one_rules, "pair_terms": pair, "one_arm_terms": one,
            "driver_minutes": pair["driver_minutes"], "unit_deadline_hours": pair["unit_deadline_hours"],
            "expected_timeline": timeline, "expected_pod_minutes": pod_minutes, "expected_usd": expected,
            "expected_usd_per_arm_share": round(expected / 2, 2),
            "idle_gpu_tail_minutes": round(end - fast, 1),
            "idle_gpu_tail_usd": round((end - fast) / 60 * p, 2),
            "expected_rule": ("the pod bills both GPUs from its start until the SLOWER arm's last evaluation and the "
                              f"closeout: setup {setup:.1f} min + the slower arm's {end:.1f} min + the end and a "
                              f"{CLOSEOUT_MINUTES:.0f} min closeout, at ${2 * p:.2f}/h plus {disk} GB of Container "
                              "Disk; the faster arm's GPU idles for the difference and is billed"),
            "cap": cap, "one_arm_attempt_caps": one_caps,
            "one_arm_attempt_expected_usd": {
                a: round((per[a]["minutes"]["setup"] + 30.0 + per[a]["minutes"]["training"]
                          + per[a]["minutes"]["final_durable"] + per[a]["minutes"]["evaluation_thinking"]
                          + per[a]["minutes"]["evaluation_non_thinking"] + CLOSEOUT_MINUTES) / 60
                         * (p + int(C.round_doc(root)["gpu"]["container_disk_gb"]["train_one_arm"])
                            * DISK_USD_PER_GB_MONTH / (24 * 30.4375)), 2) for a in arms},
            "failure_resume": resume_terms(p, one_rules, per, cap, expected, root)}


def resume_terms(p: float, one_rules: dict, per: dict, pair_cap: dict, pair_expected_usd: float,
                 root: Path = REPO) -> dict:
    """What a later attempt of ONE arm alone needs and when it may be issued (failure recovery). Each figure is the
    attempt machinery's own: the one-arm rule's bounds for the work still left from a save point
    (`attempt_budget.bounds` + `training_need_minutes` x the training bound), priced as the one-arm launch prices it
    (one L40S, its 150 GB Container Disk included, setup and contingency: `session.launcher_pricing`). An example is not
    a promise: an attempt is issued only when the cap it needs fits what the kind's CUMULATIVE ceiling leaves after
    every earlier attempt's ACTUAL spend (`attempt_budget.available_cap`), and the project cap's remainder and the
    balance less the reserve, as the issuer reads them then."""
    from shared.study_engineering import DISK_USD_PER_GB_MONTH
    from stages.depth_merge import attempt_budget as AB
    from stages.depth_merge import session as S
    from stages.depth_recurrence import fl_quote as FQ
    from stages.ffn_attention_allocation import launch as L
    kind = C.kinds(root)["train"]
    disk = int(C.round_doc(root)["gpu"]["container_disk_gb"]["train_one_arm"])
    ceiling = float(pair_cap["all_in_usd"])
    rows = {}
    for arm, rule in one_rules.items():
        b = AB.bounds(rule, ["H-T", "H-N"])
        for from_step in (4416, 8832):
            need = AB.training_need_minutes(rule, from_step, 9701)
            driver = round(b["pre_training_minutes"] + need * FQ.TRAINING_BOUND + b["post_training_minutes"], 1)
            at = S.launcher_pricing(L.VARIANT, L.Authorization, kind, arm, p)(driver)
            m = per[arm]["minutes"]
            exp_min = (m["setup"] + 30.0 + need + m["final_durable"] + m["evaluation_thinking"]
                       + m["evaluation_non_thinking"] + CLOSEOUT_MINUTES)
            exp = round(exp_min / 60 * (p + disk * DISK_USD_PER_GB_MONTH / (24 * 30.4375)), 2)
            cap_needed = float(at["all_in"]["all_in_usd"])
            rows[f"{arm}@{from_step}"] = {
                "arm": arm, "from_step": from_step, "training_need_minutes": need, "driver_minutes": driver,
                "cap_needed_usd": cap_needed, "cap_needed_includes": {"gpu_usd": at["all_in"]["gpu_usd"],
                                                                      "disk_usd": at["all_in"]["disk_usd"],
                                                                      "container_disk_gb": disk},
                "expected_usd_incl_disk": exp}
    return {"rule": "failure recovery only, never the first training: a later attempt of one arm alone, from that "
                    "arm's own last verified save point (never the other arm's or the central arm's)",
            "ceiling_usd": ceiling, "attempts": rows,
            "issuable_when": "cap_needed_usd <= min(the ceiling less every earlier attempt's actual spend, the project "
                             "cap's remainder less the $1.00 reserve, the balance less the reserve) at issue "
                             "(attempt_budget.available_cap); otherwise no attempt is issued and the maintainer decides",
            "examples": {name: {"pair_spent_usd": spent, "ceiling_left_usd": AB.floor_cents(ceiling - spent),
                                "fits_the_ceiling": {k: r["cap_needed_usd"] <= AB.floor_cents(ceiling - spent) + 1e-9
                                                     for k, r in rows.items()},
                                "note": "the ceiling alone; the project cap's and the balance's remainders at issue "
                                        "bind as well"}
                         for name, spent in (("pair_spent_its_expected", float(pair_expected_usd)),
                                             ("pair_spent_its_cap", ceiling))}}


# ---- storage ---------------------------------------------------------------------------------------------------------

def container_disk(root: Path = REPO) -> dict:
    """The pair pod's peak by FL's method (results/phase_b_storage_2026-12-15.json): shared (image and environments --
    the one estimate --, one teacher snapshot, one A-MIX pack, the battery) + per arm (its init + two save points while
    the next is written + the largest file of a verifying download), with THIS round's sizes."""
    st = C.read_json(Path(root) / C.rel(C.STRUCTURES))
    fl = C.read_json(Path(root) / "logs/stages/stage-1/depth_recurrence/results/phase_b_storage_2026-12-15.json")
    sz = fl["phase_b_container_disk"]["sizes_bytes"]
    teacher = int(sz["teacher_qwen3_4b_weights"])
    pack = sum(p.stat().st_size for p in (Path(root) / "artifacts/stages/stage-2/teacher_modes/packs_6cat/A-MIX-6cat-sr").rglob("*")
               if p.is_file()) or int(sz["a_mix_pack"])
    battery = sum(p.stat().st_size for p in (Path(root) / "artifacts/stages/stage-3/eval/battery_v2").rglob("*")
                  if p.is_file()) or int(sz["eval_battery"])
    shared = int(sz["image_and_environments_estimate"]) + teacher + pack + battery
    per = {}
    for a in C.arm_names(root):
        cb = st["arms"][a]["checkpoint_bytes"]
        trainer_state = int(cb["save_point"]) - int(cb["final_fp32"])           #: 8T: AdamW's two fp32 moments
        per[a] = int(cb["init_bf16"]) + 2 * int(cb["save_point"]) + trainer_state
    peak = shared + sum(per.values())
    reg = C.round_doc(root)["gpu"]["container_disk_gb"]
    one = shared + max(per.values())
    return {"registered_gb": {"pair": reg["train_pair"], "one_arm": reg["train_one_arm"], "build": reg["build"]},
            "proposed_gb": reg["train_pair"],
            "shared_bytes": shared, "per_arm_peak_bytes": per, "derived_peak_bytes": peak,
            "derived_peak_gb": round(peak / 1e9, 1), "margin_gb": round(reg["train_pair"] - peak / 1e9, 1),
            "one_arm_peak_gb": round(one / 1e9, 1), "one_arm_margin_gb": round(reg["train_one_arm"] - one / 1e9, 1),
            "fits": peak / 1e9 < reg["train_pair"] and one / 1e9 < reg["train_one_arm"],
            "basis": "FL's method with this round's sizes: shared = image and environments (20 GB, the one estimate, "
                     "never measured on a pod) + the teacher's weights + the A-MIX pack + the battery (measured here); "
                     "per arm = init + two save points + the largest file of a verifying download (the AdamW state, "
                     "8T); evaluation packages are hard links; both arms' peaks assumed at once (the synchronized "
                     "start puts their save points at the same steps)"}


def pair_relay_need(root: Path = REPO) -> dict:
    """The pair's relay need for a first run (`session.pair_relay_need` over each arm's `training_relay_need`, every
    object at its admission size, the shared lock, one margin), on the EXPECTED plans (the same rotation and sizes
    the formal plans will carry)."""
    from stages.depth_merge import session as S
    from stages.ffn_attention_allocation import plans as PLN
    st = C.read_json(Path(root) / C.rel(C.STRUCTURES))["arms"]
    needs = {}
    for a in C.arm_names(root):
        plan = C.read_json(PLN.expected_path(a))
        needs[a] = S.training_relay_need(a, plan, {}, st[a]["checkpoint_bytes"])
    margin = max(int(n["margin_bytes"]) for n in needs.values())
    return {**S.pair_relay_need(needs, margin),
            "per_arm": {a: {k: n[k] for k in ("rotation_peak_bytes", "end_bytes", "archive_bytes", "need_bytes")}
                        for a, n in needs.items()}}


#: relay objects this round could ask the maintainer to move to the dev box (each KEPT, never deleted: a verified
#: relocation changes its place, never its bytes or identity), by prefix, with the decision that keeps it
#: what may still leave the relay for the pair's room (maintainer brief 2026-12-23, item 2): the U-FL baseline's
#: untrained init, by a verified relocation to the dev box, ONLY if the relay is still short after the retirements
#: (logs/maintenance/storage/depth_retirement_20261223.json) and the evidenced cache cleanup
RELOCATION_CANDIDATES = {
    "durable/stage1_depth_margin_selection/depth_uniform_fl/": "U-FL's untrained init (the baseline's, KEPT: it may "
                                                               "change place by a verified relocation, never be "
                                                               "deleted; relocate_dms_option_a.py --ufl-init)"}


# ---- what the round has already persisted (maintainer 2026-12-23: the live state + what is still to happen) --------

def store_dir(root: Path = REPO) -> Path:
    return Path(C.round_doc(root)["storage"]["local_store"]).expanduser()


def init_record_sources(arm: str, root: Path = REPO, store: Path | None = None) -> list[tuple[str, Path]]:
    """Every record of ``arm``'s initialization on the dev box: the adopted one, each build attempt's committed
    evidence and each attempt's secured store (``<store>/<run>/store/out``)."""
    from stages.ffn_attention_allocation import inits as I
    store = store_dir(root) if store is None else Path(store)
    out = []
    p = Path(root) / I.adopted_path(arm)
    if p.is_file():
        out.append(("adopted", p))
    out += [("committed evidence", q) for q in sorted((Path(root) / C.rel(C.LOGS) / "runs").glob(
        f"*/evidence/{arm}/init_record.json"))]
    out += [("secured store", q) for q in sorted(store.glob(f"*/store/out/{arm}/init_record.json"))]
    return out


def init_increment_bytes(arm: str, root: Path = REPO) -> int:
    """What one arm's build adds to the relay: its bf16 init (weights and config) and its mapping
    (`launch.init_relay_bytes`' per-arm term; the margin apart)."""
    st = C.read_json(Path(root) / C.rel(C.STRUCTURES))["arms"][arm]
    return int(st["checkpoint_bytes"]["init_bf16"]) + 4 * (1 << 20)


def relay_inits_live(lfs_paths: dict, root: Path = REPO, *, present=None, store: Path | None = None) -> dict:
    """Per arm, read now ($0, read-only): each record of its init on the dev box, whether that record is a COMPLETE
    record of the arm whose products are all durable (`single_operator_budget.common.product_problems`), whether the
    relay holds its manifest (``present``: `session.relay_present`, the relay's path listing: every LFS file's SHA256
    is the recorded one, a small non-LFS file is checked for presence only -- this probe is a space account, not a
    content check; the build and the training run their own integrity checks), and the arm's LFS objects under its
    relay prefix that no such record covers. ``state``:
    ``durable`` (a legal product on the relay: nothing more is written for it), ``unverified_objects`` (objects
    there that no legal record verifies: they stay in the live use, are never assumed released or reusable, and the
    arm's whole increment is still to come) or ``absent``."""
    from stages.ffn_attention_allocation import inits as I
    from stages.single_operator_budget import common as SC
    if present is None:
        import os
        from stages.depth_merge import session as S
        present = S.relay_present(Path(os.path.expanduser("~/.cache/huggingface/token")).read_text().strip())
    out = {}
    for arm in C.arm_names(root):
        rows, covered = [], set()
        for src, p in init_record_sources(arm, root, store):
            try:
                rec = C.read_json(p)
            except ValueError as exc:
                rows.append({"source": src, "path": str(p), "legal_record": False, "on_relay": False,
                             "why": f"does not parse: {exc}"})
                continue
            with I.bound(root):
                prod = SC.product_problems(rec, arm)
            legal = (rec.get("schema") == I.SCHEMA and rec.get("status") == "COMPLETE" and rec.get("arm") == arm
                     and not prod)
            groups = rec.get("relay") or {}
            on_relay = bool(legal and groups and set(SC.products(rec)) <= set(groups)
                            and all(present(g) for g in groups.values()))
            if on_relay:
                covered |= {f"{g['prefix']}/{k}" for g in groups.values() for k in g["files_sha256"]}
            rows.append({"source": src, "path": str(p), "sha256": C.sha256_file(p), "run_id": rec.get("run_id"),
                         "legal_record": legal, "on_relay": on_relay,
                         "model_safetensors_sha256": ((rec.get("checkpoint") or {}).get("files_sha256") or {}).get(
                             "model.safetensors"),
                         **({"why": prod} if prod else {})})
        prefix = f"{C.read_json(Path(root) / C.rel(C.DESIGN))['storage']['relay_prefix_root']}/{arm}/"
        held = {q: [v[0], int(v[1])] for q, v in (lfs_paths or {}).items() if q.startswith(prefix)}
        loose = {q: v for q, v in held.items() if q not in covered}
        state = "durable" if any(r["on_relay"] for r in rows) else ("unverified_objects" if held else "absent")
        out[arm] = {"state": state, "records": rows, "relay_prefix": prefix,
                    "lfs_held_bytes": sum(v[1] for v in held.values()), "unverified_lfs": loose,
                    "unverified_lfs_bytes": sum(v[1] for v in loose.values())}
    return out


def init_states(live: dict, root: Path = REPO) -> dict:
    """The per-arm states the relay reading carries (`relay_inits_live`, read with it); a reading taken before this
    was recorded counts every arm as still to be written (``unread``), never as already there."""
    got = live.get("faa_inits")
    if got:
        return got
    return {a: {"state": "unread", "records": [], "unverified_lfs": {}, "unverified_lfs_bytes": 0}
            for a in C.arm_names(root)}


def build_state(root: Path = REPO, store: Path | None = None) -> dict:
    """The build's evidence already on the dev box: every attempt's secured report (``<store>/<run>/store/out``), and
    whether one of them is a complete build (`launch.build_completion` finds nothing: the report COMPLETE, each arm's
    record legal with its passing smoke record)."""
    from stages.ffn_attention_allocation import launch as L
    store = store_dir(root) if store is None else Path(store)
    kb = C.kinds(root)["build"]
    rows = []
    for rep in sorted(store.glob(f"{kb}_*/store/out/report.json")):
        out = rep.parent
        try:
            doc = C.read_json(rep)
        except ValueError:
            doc = {}
        bad = L.build_completion(out)
        rows.append({"run_id": out.parent.parent.name, "status": doc.get("status"), "complete": not bad,
                     **({"problems": bad} if bad else {})})
    return {"attempts": rows, "complete": any(r["complete"] for r in rows),
            "complete_run": next((r["run_id"] for r in rows if r["complete"]), None)}


def relay_plan(live: dict, root: Path = REPO) -> dict:
    """The relay at each stage: the reading now plus what is STILL to be written -- each arm's init only when no legal
    product of it is on the relay (`init_states`); what the reading already holds is never subtracted again."""
    used, head = int(live["used_bytes"]), int(live["headroom_bytes"])
    capacity = used + head
    st = C.read_json(Path(root) / C.rel(C.STRUCTURES))["arms"]
    states = init_states(live, root)
    pending_by = {a: (0 if states[a]["state"] == "durable" else init_increment_bytes(a, root))
                  for a in C.arm_names(root)}
    inits = sum(pending_by.values())                        #: what the build still writes (the margin apart)
    margin = GIB if inits else 0
    need = pair_relay_need(root)
    nb = int(need["need_bytes"])
    after_build_head = head - inits
    finals = sum(int(st[a]["checkpoint_bytes"]["final_fp32"]) for a in C.arm_names(root))
    lp = live.get("lfs_paths") or {}
    cands = {}
    for pre, why in RELOCATION_CANDIDATES.items():
        objs = {s: int(b) for p, (s, b, _n) in lp.items() if p.startswith(pre)}
        cands[pre] = {"bytes": sum(objs.values()), "gib": round(sum(objs.values()) / GIB, 3), "objects": len(objs),
                      "kept_by": why}
    short = nb - after_build_head
    return {"read_utc": live.get("utc"), "capacity_bytes": capacity, "capacity_gib": round(capacity / GIB, 3),
            "now": {"used_gib": round(used / GIB, 3), "headroom_gib": round(head / GIB, 3)},
            "inits": {a: {"state": states[a]["state"], "still_to_write_bytes": pending_by[a],
                          "unverified_lfs_bytes": int(states[a].get("unverified_lfs_bytes") or 0)}
                      for a in C.arm_names(root)},
            "stages": [
                {"stage": "1. the build session (what it still writes)", "adds_bytes": inits + margin,
                 "rule": "each arm's bf16 init and mapping unless a legal product of it is already on the relay (then "
                         "it is inside the reading); the 1 GiB margin while anything is still to be written",
                 "headroom_after_gib": round(after_build_head / GIB, 3)},
                {"stage": "2. the pair session's peak", "need_bytes": nb, "need_gib": need["need_gib"],
                 "headroom_at_start_gib": round(after_build_head / GIB, 3),
                 "slack_gib": round((after_build_head - nb) / GIB, 3), "fits": after_build_head >= nb},
                {"stage": "3. after the pair's closeout", "holds": "both inits and both fp32 finals (placement: relay), "
                 "the closeout archives; the save points removed by the rotation",
                 "used_gib": round((used + inits + finals) / GIB, 3)}],
            "pair_need": need,
            "shortfall_gib": round(max(0, short) / GIB, 3),
            "relocation_candidates": cands,
            "relocation_candidates_total_gib": round(sum(c["bytes"] for c in cands.values()) / GIB, 3),
            "not_considered": "buying HF storage or a network volume (not authorized); deleting a protected or kept "
                              "weight; a save point on the dev box (its uplink makes a restore take hours)",
            "rule": "used = the sum of list_lfs_files (the billing basis); capacity = used + the bisected headroom; each "
                    "object counted once by its sha256; an arm's init is still to be written unless a COMPLETE record of "
                    "it is on the relay (every LFS file at its recorded SHA256, each small non-LFS file present; objects "
                    "no such record verifies stay in the use and "
                    "the whole increment is still counted); the pair's need from session.pair_relay_need (re-derived "
                    "at the launch's relay_room gate on the formal plans)"}


def dev_box_plan(dev: dict, relay: dict, root: Path = REPO, build: dict | None = None) -> dict:
    """The dev box at each stage: the free bytes now, less what each stage STILL writes (its evidence bound; the
    build's none once a complete build's evidence is secured here, `build_state`) and any relocation the relay plan
    needs, against the 2 GiB reserve kept free at every stage."""
    from stages.depth_merge import session as S
    from stages.ffn_attention_allocation import launch as L
    free = int(dev["free_bytes"])
    build = build_state(root) if build is None else build
    ev_b = 0 if build["complete"] else int(float(L.VARIANT.custom[C.kinds(root)["build"]].evidence_bound_gib) * GIB)
    ev_t = int(S.evidence_bound_gib(C.kinds(root)["train"], L.VARIANT) * GIB)
    rows, cum = [], 0
    for stage, add in ((f"1. build closeout (evidence, the FFN score table){': secured (' + build['complete_run'] + ')' if build['complete'] else ''}", ev_b),
                       ("2. pair closeout (both arms' evidence and sets)", ev_t)):
        cum += add
        rows.append({"stage": stage, "adds_bytes": add, "free_after_gib": round((free - cum) / GIB, 3),
                     "reserve_kept": free - cum >= DEV_BOX_RESERVE_BYTES})
    reloc = int(relay["shortfall_gib"] * GIB) if relay["shortfall_gib"] > 0 else 0
    return {"read_utc": dev.get("utc") or dev.get("read_utc"), "free_gib_now": round(free / GIB, 3),
            "reserve_gib": DEV_BOX_RESERVE_BYTES / GIB, "stages": rows,
            "with_relocations_for_the_relay_shortfall": {
                "relocated_gib_at_least": round(reloc / GIB, 3),
                "free_after_gib": round((free - cum - reloc) / GIB, 3),
                "reserve_kept": free - cum - reloc >= DEV_BOX_RESERVE_BYTES},
            "cleanup_checked": [
                {"path": "the depth branches' weights (relay and dev box)",
                 "finding": "retired 2026-12-23 by the maintainer's decision (logs/maintenance/storage/"
                            "depth_retirement_20261223.json); R's init and finals and the U-FL baseline's kept"},
                {"path": "the relay's session code bundles",
                 "finding": "seven retired 2026-12-23 (their commits on the remote; relay_bundle_tombstones_20261223)"},
                {"path": "~/AlphaAvatar-distill/.scratch/research_a and ~/aad-artifacts/research_a/scratch_evidence_20261110",
                 "finding": "hard links (link count 2): one physical copy, nothing to reclaim"},
                {"path": "the HF cache, the teacher, the A-MIX pack, calibration inputs, the wheelhouses",
                 "finding": "FAA's inputs and environment (or offline readers'): kept"}],
            "cleanup_rule": "only temporaries or duplicates proven rebuildable, unreferenced and held elsewhere; no "
                            "protected or only copy; the shared home directory's caches (uv, editors) are not this "
                            "project's to delete",
            "build": build,
            "rule": "free = df of the filesystem the local store is on (what is already written is inside it); each "
                    "stage still to come at its registered evidence bound; the build's none once a complete build's "
                    "evidence is secured on the dev box"}


def storage_decision(relay: dict, dev: dict, root: Path = REPO) -> dict:
    """The maintainer's storage decision of 2026-12-23 applied to the readings: the retirements are done (their record
    owns them); what is left is whether the pair is still short of relay room and, if so, the U-FL init's relocation,
    with the relay's slack at the pair's peak and the dev box's free space after this round's writes. The relay's and
    the dev box's figures are separate quantities and are never added."""
    need = relay["shortfall_gib"] * GIB
    slack = float(relay["stages"][1]["slack_gib"])               #: the pair's peak, read now (negative when short)
    c = relay["relocation_candidates"]
    ufl = sum(v["bytes"] for v in c.values())
    free = int(dev["free_bytes"]) - sum(int(x["adds_bytes"]) for x in dev_box_plan(dev, relay, root)["stages"])
    rows = {"no_relocation": {"moves": "nothing", "relay_slack_at_pair_peak_gib": round(slack, 3),
                              "dev_box_free_after_gib": round(free / GIB, 3), "fits": need <= 0}}
    if ufl:
        rows["relocate_ufl_init"] = {
            "moves": "the U-FL baseline's untrained init: relay -> dev box (verified file by file and structurally, "
                     "registered, then the relay copy removed with its tombstone)",
            "relay_slack_at_pair_peak_gib": round(slack + ufl / GIB, 3),
            "dev_box_free_after_gib": round((free - ufl) / GIB, 3),
            "fits": ufl >= need and free - ufl >= DEV_BOX_RESERVE_BYTES}
    take = "nothing more" if need <= 0 else ("relocate_ufl_init" if ufl and rows["relocate_ufl_init"]["fits"]
                                             else None)
    done = {}
    for name, rel in (("depth_branch_retirements", "logs/maintenance/storage/depth_retirement_20261223.json"),
                      ("session_bundle_retirement", "logs/maintenance/inventories/relay_bundle_tombstones_20261223.json"),
                      ("ufl_init_relocation", "logs/maintenance/storage/relocation_ufl_init_20261223.json")):
        if (Path(root) / rel).is_file():
            done[name] = {"record": rel, "sha256": C.sha256_file(Path(root) / rel)}
    ret = Path(root) / "logs/stages/stage-1/depth_margin_selection/storage/init_depth_uniform_fl.json"
    if ret.is_file():
        prod = C.read_json(ret)["products"].get("depth_uniform_fl/init") or {}
        done.setdefault("ufl_init_relocation", {}).update(
            kept_on=prod.get("kept_on"), path=prod.get("path"),
            relay_copy_retired=((prod.get("relocated") or {}).get("relay_copy") or {}).get("retired") is True)
    return {"decision": "maintainer brief 2026-12-23, items 1-2 (logs/maintenance/decisions.md 2026-12-23)",
            "done": done, "shortfall_gib": relay["shortfall_gib"],
            "dev_box_free_after_this_round_gib": round(free / GIB, 3), "rows": rows, "takes": take,
            "rule": "the U-FL init moves only when the relay is still short; it is never deleted; no storage is bought "
                    "and no network volume is created; a dev-box release frees no relay room"}


def storage(live: dict, root: Path = REPO, build: dict | None = None) -> dict:
    relay = relay_plan(live["relay"], root)
    build = build_state(root) if build is None else build
    return {"schema": "aadistill.stage1.ffn_attention_allocation.storage/v1", "recorded_utc": C.utc(),
            "container_disk": container_disk(root), "relay": relay,
            "dev_box": dev_box_plan(live["dev_box"], relay, root, build=build),
            "decision": storage_decision(relay, live["dev_box"], root),
            "physical_objects": "every relay and dev-box object counted once by its sha256"}


# ---- funding and proposals -------------------------------------------------------------------------------------------

def _up5(x: float) -> int:
    import math
    return 0 if x <= 0 else int(5 * math.ceil(x / 5.0))


def kind_money(root: Path = REPO) -> dict:
    """Each kind's ceiling (its grant's, else its proposal's) and what its sessions already spent (every run's
    closeout cost, `study_engineering.spent`; a run with a provider resource and no closeout cost is an unknown)."""
    from shared import study_engineering as SE
    from stages.ffn_attention_allocation import launch as L
    out = {}
    for role, kind in C.kinds(root).items():
        g = Path(root) / L.VARIANT.grant_path(kind)
        pr = Path(root) / L.VARIANT.proposal_path(kind)
        src = g if g.is_file() else (pr if pr.is_file() else None)
        doc = C.read_json(src) if src else {}
        sp = SE.spent(L.STUDY, Path(root), kind)
        out[role] = {"kind": kind, "ceiling_usd": doc.get("ceiling_usd"), "ceiling_from": C.rel(src) if src else None,
                     "spent_usd": sp["sessions_usd"], "runs": sp["runs"], "unknown_runs": sp["unknown"]}
    return out


def funding(pos: dict | None, build: dict, train: dict, *, build_done: dict | None = None,
            money: dict | None = None) -> dict:
    """The round's ORIGINAL whole budget (both caps + the reserve, unchanged), and beside it what is STILL needed now:
    the live position (whose committed spend already holds every closed session) against what is still to be spent
    -- the build's nothing once a complete build is secured, else what its ceiling leaves after its sessions' spend;
    the pair's ceiling less its sessions' spend; one $1.00 reserve. Shortfalls and proposals are on what is still
    needed."""
    whole = round(float(build["cap"]["all_in_usd"]) + float(train["cap"]["all_in_usd"]) + TEARDOWN_RESERVE_USD, 4)
    exp = round(float(build["expected_usd"]) + float(train["expected_usd"]), 2)
    money = money or {}
    done = bool((build_done or {}).get("complete"))
    if money.get("build", {}).get("unknown_runs") or money.get("train", {}).get("unknown_runs"):
        raise C.FAAError(f"runs with a provider resource and no closeout cost: {money}; reconcile them first")

    def left(role: str, cap: float) -> float:
        m = money.get(role) or {}
        ceiling = float(m.get("ceiling_usd") or cap)
        return round(max(0.0, ceiling - float(m.get("spent_usd") or 0.0)), 4)
    b_left = 0.0 if done else left("build", float(build["cap"]["all_in_usd"]))
    t_left = left("train", float(train["cap"]["all_in_usd"]))
    need = round(b_left + t_left + TEARDOWN_RESERVE_USD, 4)
    rem = None if pos is None else float(pos["project_remaining_usd"])
    bal = None if pos is None else float(pos.get("balance_usd") or 0.0)
    cap = None if pos is None else float(pos["project_cap_usd"])
    s_cap = None if rem is None else round(max(0.0, need - rem), 4)
    s_bal = None if bal is None else round(max(0.0, need - bal), 4)
    return {"whole_round": {"need_usd": whole, "expected_usd": exp,
                            "rule": "the round's original budget: the build's cap + the pair's cap + one $1.00 "
                                    "closeout reserve; kept as proposed, never re-derived from what was spent"},
            "need_usd": need,
            "need_rule": "what is STILL to be spent from now: the build's remaining ceiling (nothing once a complete "
                         "build is secured on the dev box) + the pair's remaining ceiling + one $1.00 closeout reserve; "
                         "the live position's committed spend already holds every closed session, so nothing spent is "
                         "counted again",
            "still_to_spend": {"build_usd": b_left, "build_complete": done,
                               "build_complete_run": (build_done or {}).get("complete_run"),
                               "train_usd": t_left, "reserve_usd": TEARDOWN_RESERVE_USD},
            "kinds_spent": {r: {k: m.get(k) for k in ("kind", "ceiling_usd", "ceiling_from", "spent_usd", "runs")}
                            for r, m in money.items()},
            "expected_usd": exp, "project_cap_usd": cap, "project_remaining_usd": rem, "balance_usd": bal,
            "committed_usd": None if pos is None else pos.get("committed_usd"),
            "shortfall_project_cap_usd": s_cap, "shortfall_balance_usd": s_bal,
            "proposed": {"project_cap_raise_usd": None if s_cap is None else _up5(s_cap),
                         "project_cap_to_usd": None if s_cap is None else round(cap + _up5(s_cap), 2),
                         "top_up_usd": None if s_bal is None else _up5(s_bal),
                         "rule": "each shortfall of what is still needed rounded UP to the next $5; nothing raised or "
                                 "topped up here: the maintainer decides"},
            "no_transfer": "no earlier kind's remainder funds this round (each kind is funded by its own grant)"}


def proposals(q: dict, root: Path = REPO) -> dict:
    pos = q.get("position") or {}
    b, t = q["build"], q["train"]
    common = {"schema": "aadistill.dmr1.proposal/v1", "study": "FAA", "status": "proposed",
              "recorded_utc": (pos.get("fetched_utc") or C.utc())[:19], "gpus": {"NVIDIA L40S": price()},
              "project_cumulative_cap_usd": pos.get("project_cap_usd"), "decision": "PENDING", "granted_by": "nobody",
              "teardown_reserve_usd": TEARDOWN_RESERVE_USD,
              "authorizes": "nothing: a proposal; the maintainer's grant decides"}
    kb, kt = C.kinds(root)["build"], C.kinds(root)["train"]
    pb = {**common, "kind": kb, "gpu_count_max": 1,
          "scope": "both arms' initializations from the original teacher (FFN + attention, teacher-parent), gated, "
                   "checked, smoke-loaded in vLLM and put on the relay with their records; no training, no eval-set-1",
          "ceiling_usd": b["cap"]["all_in_usd"], "per_session_hard_cap_usd": b["cap"]["all_in_usd"],
          "kinds": {kb: {"driver_minutes": b["driver_minutes"], "expected_usd": b["expected_usd"],
                         "per_session_hard_cap_usd": b["cap"]["all_in_usd"],
                         "max_price_per_pod_hour": round(price(), 2)}},
          "hardware": f"one NVIDIA L40S, secure cloud, at most ${price():.2f}/h, any datacenter, "
                      f"{b['container_disk_gb']} GB container disk, no network volume",
          "terms": b, "ceiling_rule": "every attempt inside the one ceiling; an arm already durable is not rebuilt"}
    per_arm = {a: {"attempt_rule": t["arm_attempt_rules"][a], "driver_minutes": t["one_arm_terms"][a]["driver_minutes"],
                   "unit_deadline_hours": t["one_arm_terms"][a]["unit_deadline_hours"],
                   "per_session_hard_cap_usd": t["one_arm_attempt_caps"][a]["all_in_usd"],
                   "max_price_per_pod_hour": round(price(), 2),
                   "expected_usd": t["one_arm_attempt_expected_usd"][a],
                   "expected_rule": "a single-arm attempt from step 0, one L40S and its 150 GB Container Disk "
                                    "included; an attempt from a save point: terms.failure_resume"}
               for a in C.arm_names(root)}
    pt = {**common, "kind": kt, "gpu_count_max": 2,
          "scope": "ONE pair session: both new arms on one pod with two L40S, one independent single-GPU trainer each, "
                   "released together; each final durable and evaluated in both modes on its own GPU; a later attempt "
                   "of an arm that is not done runs it alone (--arm), failure recovery only",
          "ceiling_usd": t["cap"]["all_in_usd"], "per_session_hard_cap_usd": t["cap"]["all_in_usd"],
          "ceiling_rule": "the pair session's cap is the kind's CUMULATIVE ceiling over every attempt: a later attempt "
                          "of an arm that is not done runs it alone, resumed from its own last verified save point, "
                          "at what the ceiling leaves",
          "kinds": {kt: {"driver_minutes": t["driver_minutes"], "expected_usd": t["expected_usd"],
                         "per_session_hard_cap_usd": t["cap"]["all_in_usd"],
                         "max_price_per_pod_hour": round(price() * 2, 2),
                         "unit_deadline_hours": t["unit_deadline_hours"], "attempt_rule": t["attempt_rule"],
                         "per_arm": per_arm}},
          "hardware": f"ONE pod with two NVIDIA L40S (one per arm), secure cloud, at most ${price():.2f}/h per GPU, any "
                      f"datacenter with stock, {t['container_disk_gb']} GB container disk (a single-arm attempt "
                      f"{C.round_doc(root)['gpu']['container_disk_gb']['train_one_arm']} GB), no network volume; an "
                      "A100 only after a measured L40S out-of-memory and the maintainer's approval",
          "terms": {k: v for k, v in t.items() if k not in ("arm_attempt_rules",)},
          "storage": {"relay": q["storage"]["relay"]["stages"], "relay_shortfall_gib": q["storage"]["relay"]["shortfall_gib"],
                      "container_disk": q["storage"]["container_disk"]},
          "funding": q["funding"]}
    return {kb: pb, kt: pt}


def live_readings() -> dict:
    from shared import project_position as PP
    from stages.depth_merge import storage as ST
    from stages.depth_recurrence import fl_next as FN
    from stages.depth_recurrence import ufl_merge as UM
    snap = PP._mg().provider_snapshot()
    p = PP.position(snapshot=snap)
    pos = {k: p.get(k) for k in ("fetched_utc", "provider_billed_usd", "committed_usd", "project_cap_usd",
                                 "project_remaining_usd", "balance_usd", "account_pods", "account_volumes",
                                 "spend_per_hour")}
    relay = FN.relay_live(extra_prefixes=(f"{C.read_json(C.DESIGN)['storage']['relay_prefix_root']}/",))
    relay["faa_inits"] = relay_inits_live(relay["lfs_paths"])
    return {"position": pos, "relay": relay, "dev_box": ST.dev_box_live(), "l40s": UM.live_l40s()}


def quote(live: bool = False, root: Path = REPO) -> dict:
    prev_p = C.RESULTS / QUOTE
    if live:
        r = live_readings()
    elif prev_p.is_file():
        prev = C.read_json(prev_p)
        r = prev["readings"]
    else:
        raise C.FAAError("no earlier reading: run with --live")
    p = price()
    b, t = build_terms(p, root), train_terms(p, root)
    done = build_state(root)
    stor = storage(r, root, build=done)
    q = {"schema": "aadistill.stage1.ffn_attention_allocation.quote/v1", "recorded_utc": C.utc(),
         "readings": r, "position": r["position"], "l40s_live": r["l40s"],
         "price_bound_per_gpu_hour": p,
         "build": b, "train": t, "storage": stor,
         "funding": funding(r["position"], b, t, build_done=done, money=kind_money(root)),
         "authorizes": "nothing"}
    return q


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    q = quote(live=a.live)
    if a.write:
        (C.RESULTS / QUOTE).write_text(C.dumps(q))
        (C.RESULTS / STORAGE).write_text(C.dumps(q["storage"]))
        for kind, doc in proposals(q).items():
            from stages.ffn_attention_allocation import launch as L
            p = REPO / L.VARIANT.proposal_path(kind)
            if (REPO / L.VARIANT.grant_path(kind)).is_file():
                print(f"{kind}: granted; its proposal is never rewritten")
                continue
            p.write_text(C.dumps(doc))
    f = q["funding"]
    print(json.dumps({"build_expected_usd": q["build"]["expected_usd"], "build_cap_usd": q["build"]["cap"]["all_in_usd"],
                      "train_expected_usd": q["train"]["expected_usd"], "train_cap_usd": q["train"]["cap"]["all_in_usd"],
                      "need_usd": f["need_usd"], "shortfall_project_cap_usd": f["shortfall_project_cap_usd"],
                      "shortfall_balance_usd": f["shortfall_balance_usd"],
                      "relay_shortfall_gib": q["storage"]["relay"]["shortfall_gib"],
                      "container_disk": [q["storage"]["container_disk"]["derived_peak_gb"],
                                         q["storage"]["container_disk"]["proposed_gb"]]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
