#!/usr/bin/env python3
"""MOS's money, memory and storage ($0): the diagnostic's and the training's terms and caps, the memory estimate of
the term, the storage plan, the funding position and the two proposals.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/module_output_supervision/quote.py --live --write   # read provider, relay, disk, stock
    ... quote.py --write                                                          # re-derive from the last reading

Live readings are read-only and free: the provider's billing and balance (`shared.project_position`), the relay's
quota by LFS-batch bisection (`depth_recurrence.fl_next.relay_live`, nothing stored), the dev box's ``df``, the L40S
listing. Nothing is created, issued or granted, and no earlier kind's remainder funds anything here.

Time comes from FAA's Q24 unit as MEASURED in its session (faa_train_20261223_170329: its setup, training, final copy
and both evaluations), the training scaled by the term's step-time ratio: ASSUMED (expected 1.10, bound 1.30, from the
host-transfer arithmetic of `memory`) until the diagnostic's engineering steps measure it, then the measured ratio
(``results/mos_diagnostic.json :: engineering``) -- the same command re-derives the quote. The attempt rule is the FL
rounds' one-arm rule (`depth_recurrence.fl_quote.attempt_rules`) without monitor nodes; prices are the launcher's own
arithmetic (`depth_merge.session.launcher_pricing`).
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

from stages.module_output_supervision import common as C  # noqa: E402

GIB = 2 ** 30
TEARDOWN_RESERVE_USD = 1.0
QUOTE = "mos_quote.json"
MEMORY = "mos_memory.json"
FAA_RUNS = REPO / "logs/stages/stage-1/ffn_attention_allocation/runs"
#: the term's step-time ratio before it is measured (module docstring)
ASSUMED_RATIO = {"expected": 1.10, "bound": 1.30}
#: the diagnostic's parts (minutes, ASSUMED until measured; each labelled), and its bound factor
DIAG_ASSUMED = {"fetch_init_and_pack": 3.0, "load_and_identity_checks": 4.0, "per_batch": 1.5,
                "engineering_per_case_load": 1.5, "engineering_step_seconds": 9.0, "report": 0.5}
DIAG_BOUND_FACTOR = 1.5
CLOSEOUT_MINUTES = 10.0
#: the minimal GPU check of the joint / split consistency (kind mos_numerics, `numerics_driver`): its measured parts
#: come from mos_diag's completed attempt (`check_terms`), the rest is ASSUMED, each with its basis
CHECK_RUN = "mos_diag_20261226_102213"
CHECK_STEP = 1212
CHECK_ASSUMED = {"local_reference_minutes_per_measurement": 0.25, "float32_pass_time_factor": 4.0,
                 "cut_trainers_minutes": 0.2, "report_minutes": 0.5}
CHECK_ASSUMED_BASIS = {
    "local_reference_minutes_per_measurement": "three module passes x (2 micro-batches x 72 terms): the student rows, "
                                               "teacher rows and injected gradient at the rows to the host (about 3.9 "
                                               "GB a pass at the full length) and a float64 reference per term",
    "float32_pass_time_factor": "the L40S's float32 rate without tensor cores (91.6 TFLOPS) against its bfloat16 "
                                "tensor-core rate (362 TFLOPS dense): about 4x for the GEMMs, attention included",
    "cut_trainers_minutes": "two trainers over the cut sequences, the same student and teacher",
    "report_minutes": "the four records written"}
#: the gradient store's rates (numerics.json :: resources: the plan's I/O bounds are the volumes)
CHECK_STAGING_ASSUMED = {"disk_write_gb_per_s": 0.5, "disk_read_gb_per_s": 1.0}
CHECK_STAGING_BASIS = {
    "disk_write_gb_per_s": "ASSUMED, set low: no record measures a pod's container-disk rate; the store syncs every "
                           "256 MiB, so the rate is the disk's, not the page cache's",
    "disk_read_gb_per_s": "ASSUMED, set low: as for writes; each range is dropped from the cache after it is read",
    "sha256_gb_per_s": "MEASURED on the dev box (Intel Xeon 6982P-C, hashlib on 32.8 MB buffers), not on a pod: each "
                       "staged tensor hashed when written and when read"}
SHA256_GB_PER_S = 1.69
#: the failed first session's pod (its create, ssh and image identity: the admission's point), for a refused draw
CHECK_ADMISSION_RUN = "mos_numerics_20261226_145104"
H, POINTS_PER_BLOCK, BLOCKS = 2560, 2, 36


def price() -> float:
    return float(C.round_doc()["gpu"]["price_bound_usd_per_hour"])


def _markers(p: Path) -> dict[str, float]:
    out = {}
    for line in Path(p).read_text().splitlines():
        if "MARKER:" in line:
            t = calendar.timegm(time.strptime(line.split()[0], "%Y-%m-%dT%H:%M:%SZ"))
            out.setdefault(line.split("MARKER:", 1)[1].strip(), float(t))
    return out


def q24_measured(root: Path = REPO) -> dict:
    """FAA's Q24 unit in its session, in minutes (one L40S of the pair pod, one arm)."""
    s = C.source(root)
    rd = Path(root) / C.rel(FAA_RUNS / s["training_run"])
    ms = _markers(rd / "evidence/driver.status")
    created = float(C.read_json(rd / "runtime/session.json")["start"]["start_epoch"])
    a, u = s["arm"], s["unit"]
    pre = f"ARM_{a}="
    sp = C.read_json(rd / f"evidence/{a}/{u}/savepoints.json")
    fin = C.read_json(rd / f"evidence/{a}/{u}/final.json")
    out = {"setup": (ms["SETUP_DONE"] - created) / 60,
           "setup_to_train_start": (ms[f"{pre}TRAIN_START:{u}"] - ms["SETUP_DONE"]) / 60,
           "training": (ms[f"{pre}TRAINED:{u}"] - ms[f"{pre}TRAIN_START:{u}"]) / 60,
           "final_durable": (ms[f"{pre}FINAL_DURABLE:{u}"] - ms[f"{pre}TRAINED:{u}"]) / 60,
           "evaluation_thinking": (ms[f"{pre}EVAL_DONE:{u}:H-T"] - ms[f"{pre}EVAL_START:{u}:H-T"]) / 60,
           "evaluation_non_thinking": (ms[f"{pre}EVAL_DONE:{u}:H-N"] - ms[f"{pre}EVAL_START:{u}:H-N"]) / 60,
           "session_end": (ms[f"{pre}SESSION_COMPLETE"] - ms[f"{pre}UNIT_DONE:{u}"]) / 60,
           "save_point_copy_max": max(float(r["upload_seconds"]) + float(r["verify_seconds"]) for r in sp) / 60,
           "final_copy": (float(fin["upload_seconds"]) + float(fin["verify_seconds"])) / 60}
    return {"run": s["training_run"], "unit": u, "minutes": {k: round(v, 2) for k, v in out.items()},
            "step_seconds": round(out["training"] * 60 / 9701, 4),
            "source": f"{C.rel(rd)} (runtime/session.json start, evidence/driver.status, evidence/{a}/{u}/"
                      "{savepoints,final}.json); measured on one GPU of the pair pod (the FL pair measured 0.3-0.7% "
                      "step slowdown for two trainers on one pod)"}


def memory(root: Path = REPO) -> dict:
    """The term's memory objects, their lifetimes and the estimate against Q24's MEASURED probes (an ESTIMATE: the
    real peaks are the diagnostic's engineering steps)."""
    d = C.read_json(Path(root) / C.rel(C.DESIGN))
    from aadistill.training import module_output as MO
    rows = d["diagnostic"]["pack_kd_rows_per_sequence"]
    t = BLOCKS * POINTS_PER_BLOCK
    row_bytes = H * 2                                     #: one bf16 row of a module output
    chunk = MO.ROW_CHUNK
    u = C.source_unit(root)["config"]
    cap_rows = int(u["batch"]["micro_blocks"]) * (int(u["block_len"]) - 1)    #: what the buffers are sized for once
    host_max = 2 * t * cap_rows * row_bytes
    per_micro = {k: round(5 * t * rows[k] * row_bytes / 1e9, 3) for k in ("mean", "max")}
    probes = {"peak_allocated_gib": 39.714, "peak_reserved_gib": 42.254, "least_device_free_gib": 1.203,
              "device_total_gib": 44.394, "source": "FAA Q24's train_log.jsonl memory_probe events, steps 1-4 "
                                                    "(faa_train_20261223_170329)"}
    fwd = chunk * H * (2 + 4 + 2 + 4 + 4 + 4)            #: gather bf16, its fp32, target bf16 + fp32, diff, square
    bwd = 8192 * H * 2 * 2 + chunk * H * (2 + 4 + 2 + 4 + 4 + 2)   #: the output's gradient (+ its sum) and a chunk
    est_peak_increase = (bwd + t * rows["max"] * (8 + 4 + 4)) / GIB
    return {"schema": "aadistill.stage1.module_output_supervision.memory/v1", "status": "ESTIMATE, not measured",
            "objects": [
                {"object": "teacher targets at the KD rows", "where": "host, pinned (HostBuffers 'teacher')",
                 "size": "terms x rows x width x 2 B", "lifetime": "the teacher's forward of a micro-batch -> that "
                 "micro-batch's backward; reused by the next micro-batch (one lease at a time)",
                 "bytes_allocated": t * cap_rows * row_bytes},
                {"object": "student module outputs at the KD rows", "where": "host, pinned (HostBuffers 'student')",
                 "size": "terms x rows x width x 2 B", "lifetime": "the student's forward -> its backward",
                 "bytes_allocated": t * cap_rows * row_bytes},
                {"object": "inverse target energies, KD row indices", "where": "device",
                 "size": "terms x rows x 4 B + rows x 8 B", "lifetime": "teacher forward -> backward",
                 "bytes_at_max_rows": t * rows["max"] * 4 + rows["max"] * 8},
                {"object": "per-module forward transient", "where": "device", "size": f"{chunk} rows x width x "
                 "(bf16 gather + fp32 copy + bf16 / fp32 target + fp32 difference + fp32 square)",
                 "lifetime": "one row chunk of one module", "bytes": fwd},
                {"object": "per-module backward transient", "where": "device",
                 "size": "the module output's gradient [B x T x width] in its dtype (and autograd's sum with the "
                         f"residual path's), plus one {chunk}-row chunk", "lifetime": "one module's backward",
                 "bytes": bwd},
                {"object": "saved for the backward through autograd's saved-tensor hooks", "where": "-",
                 "size": "nothing (the term's function keeps host views and device indices as attributes)",
                 "lifetime": "-", "bytes": 0},
                {"object": "the term's parameters, buffers, optimizer state", "where": "-",
                 "size": "nothing: the term adds no module to the model", "lifetime": "-", "bytes": 0}],
            "kd_rows_per_sequence": rows,
            "host_pinned_bytes_at_max_rows": host_max,
            "host_pinned_rule": f"two buffers of terms x {cap_rows} rows (micro-batch x (sequence length - 1), the "
                                "trainer's HostBuffers.max_rows) x width x 2 B, allocated once",
            "host_transfer_gb_per_micro_batch": {**per_micro, "rule": "5 transfers of terms x rows x width x 2 B: "
                                                 "teacher D2H, the forward's target H2D and student D2H, the "
                                                 "backward's two H2D"},
            "step_time_ratio_assumed": {**ASSUMED_RATIO, "basis": "the transfers above at 12-25 GB/s over two "
                                        "micro-batches of a 6.33 s step, plus the hooks' launches: +5-10% at the mean "
                                        "rows; replaced by the diagnostic's measured ratio"},
            "q24_measured": probes,
            "estimated_device_peak_increase_gib": round(est_peak_increase, 3),
            "estimated_least_device_free_gib": round(probes["least_device_free_gib"] - est_peak_increase, 3),
            "estimate_rule": "the per-module backward transient and the kept indices / inverses at the most KD rows on "
                             "top of Q24's measured peak; the allocator's fragmentation is not modelled -- measured by "
                             "the engineering steps (worst case: the two sequences with the most KD rows)",
            "a100": "never from this estimate (AGENTS.md P8.2): only after a measured L40S out-of-memory error that "
                    "survives the design's training.memory.on_oom steps"}


def _ratio(root: Path = REPO) -> dict:
    p = Path(root) / C.rel(C.RESULTS / "mos_diagnostic.json")
    eng = C.read_json(p).get("engineering") if p.is_file() else None
    if eng and eng.get("step_time_ratio_typical"):
        r = float(eng["step_time_ratio_typical"])
        w = float(eng.get("step_time_ratio_worst") or r)
        return {"expected": round(r, 4), "bound": round(max(r, w) * 1.05, 4),
                "source": "expected MEASURED: the term's step-time ratio on the diagnostic's typical engineering batches "
                          "(6 AdamW steps per case on one-use copies of the untrained init); bound DERIVED: the worse of "
                          "the measured typical and worst-case ratios x 1.05, not measured; the 9,701-step training's "
                          "own step time is not measured"}
    return {**ASSUMED_RATIO, "source": "ASSUMED (memory :: step_time_ratio_assumed) until the diagnostic measures it"}


def diag_terms(p: float, root: Path = REPO) -> dict:
    from stages.depth_merge import session as S
    from stages.module_output_supervision import launch as L
    from shared.study_engineering import DISK_USD_PER_GB_MONTH
    d = C.read_json(Path(root) / C.rel(C.DESIGN))["diagnostic"]
    e = d["engineering"]
    n = int(d["batches"]["n"])
    eng = 4 * DIAG_ASSUMED["engineering_per_case_load"] + (
        2 * int(e["typical_steps"]) + 2 * int(e["worst_case_steps"])) * DIAG_ASSUMED["engineering_step_seconds"] / 60
    parts = {"fetch_init_and_pack": DIAG_ASSUMED["fetch_init_and_pack"],
             "load_and_identity_checks": DIAG_ASSUMED["load_and_identity_checks"],
             "batches": round(n * DIAG_ASSUMED["per_batch"], 2), "engineering": round(eng, 2),
             "report": DIAG_ASSUMED["report"]}
    expected = round(sum(parts.values()), 1)
    driver = round(expected * DIAG_BOUND_FACTOR, 1)
    at = S.launcher_pricing(L.VARIANT, L.Authorization, L.DIAG, None, p)(driver)
    setup = q24_measured(root)["minutes"]["setup"]
    disk = int(C.round_doc(root)["gpu"]["container_disk_gb"]["diag"])
    rate = p + disk * DISK_USD_PER_GB_MONTH / (24 * 30.4375)
    exp_min = setup + expected + CLOSEOUT_MINUTES
    return {"kind": L.DIAG, "gpus": 1, "price_per_hour": p, "container_disk_gb": disk, "parts_minutes_expected": parts,
            "basis": {"assumed": DIAG_ASSUMED, "setup_measured": f"{setup:.2f} min (Q24's session)",
                      "rule": "per batch: one statistics forward pair and four gradient passes of two micro-batches "
                              "(V3-MSE's diagnostic measured comparable passes at 8.5 s per step) and the per-tensor "
                              "Gram with two host-staged fp32 gradients"},
            "driver_minutes_expected": expected, "bound_factor": DIAG_BOUND_FACTOR, "driver_minutes": driver,
            "expected_minutes_billed": round(exp_min, 1), "expected_usd": round(exp_min / 60 * rate, 2),
            "cap": {"hard_terminate_minutes": round(at["plan"].hard_terminate_minutes, 1),
                    "disk_gb": at["launch"].disk_gb, **at["all_in"]}}


def check_terms(p: float, root: Path = REPO) -> dict:
    """The minimal GPU check's terms (kind mos_numerics; numerics.json): one L40S, the kind's container disk and the
    launcher's own pricing of the kind at its driver minutes. MEASURED (mos_diag's completed attempt, its committed
    evidence): the setup (pod createdAt to SETUP_DONE), the fetch, the load, batch 1212's four passes and its whole
    measurement (passes, statistics, host-staged Gram). Per check measurement: the whole measurement's time (it
    included a statistics pass the check does not run, and staged two gradients where the check stages four) plus
    the local reference. The float32 measurement scales the passes by the float32 factor and the cut's fraction of
    the positions (derived from the registration). ASSUMED parts are labelled with their basis
    (`CHECK_ASSUMED_BASIS`). The billed estimate adds the diagnostic's closeout allowance."""
    from stages.depth_merge import session as S
    from stages.module_output_supervision import launch as L
    from shared.study_engineering import DISK_USD_PER_GB_MONTH
    run = Path(root) / C.rel(C.LOGS / "runs" / CHECK_RUN)
    ms = _markers(run / "evidence/driver.status")
    created = calendar.timegm(time.strptime(
        C.read_json(run / "runtime/session.json")["pod_record"]["createdAt"][:19], "%Y-%m-%dT%H:%M:%S"))
    rec = C.read_json(run / f"evidence/module_output_supervision/records/step_{CHECK_STEP:05d}.json")
    nd = C.read_json(Path(root) / C.rel(C.NUMERICS))
    passes_s = sum(float(v["seconds"]) for v in rec["passes"].values())
    whole_s = float(rec["seconds"])
    frac = float(nd["m2"]["cut"]["positions"][1]) / float(C.source_unit(root)["config"]["block_len"])
    a = CHECK_ASSUMED
    lr = a["local_reference_minutes_per_measurement"]
    measured = {"setup": (ms["SETUP_DONE"] - created) / 60, "fetch": (ms["FETCHED"] - ms["PREFLIGHT_OK"]) / 60,
                "load": (ms["LOADED"] - ms["FETCHED"]) / 60, "batch_1212_four_passes": passes_s / 60,
                "batch_1212_whole_measurement": whole_s / 60}
    parts = {"fetch": measured["fetch"], "load": measured["load"],
             "m1_two_full_measurements": 2 * (whole_s / 60 + lr),
             "m2_float32_cut": (a["float32_pass_time_factor"] * frac * passes_s + (whole_s - passes_s)) / 60 + lr,
             "m2_registered_cut": (frac * passes_s + (whole_s - passes_s)) / 60 + lr,
             "cut_trainers": a["cut_trainers_minutes"], "report": a["report_minutes"]}
    #: the gradient store (numerics.json :: resources): the plan's I/O bounds at the store's rates
    io = nd["resources"]["plan"]["io"]
    a2 = CHECK_STAGING_ASSUMED
    staging = {"write": io["written_bytes_at_most"] / 1e9 / a2["disk_write_gb_per_s"] / 60,
               "read": io["read_bytes_at_most"] / 1e9 / a2["disk_read_gb_per_s"] / 60,
               "sha256": io["hashed_bytes_at_most"] / 1e9 / SHA256_GB_PER_S / 60}
    parts["gradient_staging"] = sum(staging.values())
    parts = {k: round(v, 2) for k, v in parts.items()}
    expected = round(sum(parts.values()), 1)
    driver = round(expected * DIAG_BOUND_FACTOR, 1)
    at = S.launcher_pricing(L.VARIANT, L.Authorization, L.NUMERICS, None, p)(driver)
    disk = int(L.VARIANT.custom[L.NUMERICS].disk_gb)
    rate = p + disk * DISK_USD_PER_GB_MONTH / (24 * 30.4375)
    #: a draw the admission refuses bills from its create to its release (MEASURED on the first session's pod: its
    #: create to its image identity, the admission's point; the release ASSUMED at 0.25 min); each draw is refused
    #: with the census's share below the minimum (numerics.json :: resources.admission.observed_draws)
    rs = C.read_json(Path(root) / C.rel(C.LOGS / "runs" / CHECK_ADMISSION_RUN / "runtime/session.json"))
    t_create = calendar.timegm(time.strptime(rs["pod_record"]["createdAt"][:19], "%Y-%m-%dT%H:%M:%S"))
    seen = [e["utc"] for e in rs["timeline"] if "image identity" in e["msg"]]
    if not seen:
        raise C.MOSError(f"{CHECK_ADMISSION_RUN}'s timeline records no image identity")
    t_image = calendar.timegm(time.strptime(seen[0][:19], "%Y-%m-%dT%H:%M:%S"))
    refused_min = (t_image - t_create) / 60 + 0.25
    census = nd["resources"]["admission"]["observed_draws"]
    q = 1 - census["admitted_at_min"] / census["of"]
    draws = 3
    exp_refused = sum(q ** k for k in range(1, draws))           #: refused draws before an admitted one, at most 2
    exp_min = measured["setup"] + expected + CLOSEOUT_MINUTES + exp_refused * refused_min
    spent = kind_money(root)["numerics"]["spent_usd"]
    return {"kind": L.NUMERICS, "gpus": 1, "price_per_hour": p, "container_disk_gb": disk,
            "measured_from": {"run": CHECK_RUN, "batch": CHECK_STEP,
                              "minutes": {k: round(v, 2) for k, v in measured.items()}},
            "derived": {"cut_fraction_of_positions": frac,
                        "gradient_io_bytes_at_most": {k: io[k] for k in ("written_bytes_at_most",
                                                                         "read_bytes_at_most",
                                                                         "hashed_bytes_at_most")}},
            "assumed": {**CHECK_ASSUMED, **CHECK_STAGING_ASSUMED}, "measured_on_the_dev_box":
                {"sha256_gb_per_s": SHA256_GB_PER_S},
            "assumed_basis": {**CHECK_ASSUMED_BASIS, **CHECK_STAGING_BASIS},
            "gradient_staging_minutes": {k: round(v, 2) for k, v in staging.items()},
            "parts_minutes_expected": parts,
            "driver_minutes_expected": expected, "bound_factor": DIAG_BOUND_FACTOR, "driver_minutes": driver,
            "redraws": {"refused_share": round(q, 4), "draws": draws, "expected_refused_draws": round(exp_refused, 4),
                        "minutes_per_refused_draw": round(refused_min, 2),
                        "basis": "a refused draw bills from its create to its release (MEASURED on "
                                 f"{CHECK_ADMISSION_RUN}: create to image identity; release ASSUMED 0.25 min); "
                                 "refused with the census's share below the minimum; the cap needs no addition: "
                                 "refused draws spend setup's 25-minute allowance inside the same hard window"},
            "expected_minutes_billed": round(exp_min, 1), "expected_usd": round(exp_min / 60 * rate, 2),
            "cap": {"hard_terminate_minutes": round(at["plan"].hard_terminate_minutes, 1),
                    "disk_gb": at["launch"].disk_gb, **at["all_in"]},
            "next_attempt": {"expected_usd": round(exp_min / 60 * rate, 2),
                             "per_session_cap_usd": at["all_in"]["all_in_usd"],
                             "kind_spent_usd": spent,
                             "kind_cumulative_ceiling_usd": round(spent + at["all_in"]["all_in_usd"], 4),
                             "rule": "the kind's ceiling counts the first session's spend: what it has spent plus "
                                     "the next session's cap"}}


def train_terms(p: float, root: Path = REPO) -> dict:
    from stages.depth_merge import session as S
    from stages.depth_recurrence import fl_quote as FQ
    from stages.module_output_supervision import launch as L
    from shared.study_engineering import DISK_USD_PER_GB_MONTH
    q = q24_measured(root)
    m = dict(q["minutes"])
    ratio = _ratio(root)
    bound = dict(m, training=m["training"] * float(ratio["bound"]))
    _pair, one = FQ.attempt_rules(bound, p)
    one["training"]["monitor_steps"] = []
    one["training"]["monitor_node_seconds"] = 0.0
    one["measured_in"] = {"faa_q24_unit": q["run"], "step_time_ratio": ratio}
    one["basis"] = (f"measured: FAA's Q24 unit in {q['run']} (setup-to-train-start, step time, both evaluations, the "
                    f"final's copy), its training x the term's step-time ratio bound {ratio['bound']} "
                    f"({ratio['source']}); assumed: 30 min for the init's fetch, 10 min closeout; no gradient monitor")
    terms = FQ.driver_minutes_for(one, training_bound=FQ.TRAINING_BOUND)
    got = S.launcher_pricing(L.VARIANT, L.Authorization, L.TRAIN, L.ARM, p)(terms["driver_minutes"])
    disk = int(C.round_doc(root)["gpu"]["container_disk_gb"]["train"])
    rate = p + disk * DISK_USD_PER_GB_MONTH / (24 * 30.4375)
    tl = {"setup": m["setup"], "setup_to_train_start": m["setup_to_train_start"],
          "init_fetch_assumed": 5.0,
          "training": round(m["training"] * float(ratio["expected"]), 2), "final_durable": m["final_durable"],
          "evaluation_thinking": m["evaluation_thinking"], "evaluation_non_thinking": m["evaluation_non_thinking"],
          "session_end": m["session_end"], "closeout": CLOSEOUT_MINUTES}
    pod_min = round(sum(tl.values()), 1)
    return {"kind": L.TRAIN, "arm": L.ARM, "gpus": 1, "price_per_hour": p, "container_disk_gb": disk,
            "q24_measured": q, "step_time_ratio": ratio, "attempt_rule": one, "terms": terms,
            "driver_minutes": terms["driver_minutes"], "unit_deadline_hours": terms["unit_deadline_hours"],
            "expected_timeline_minutes": tl, "expected_pod_minutes": pod_min,
            "expected_usd": round(pod_min / 60 * rate, 2),
            "expected_rule": "Q24's measured parts, its training x the expected step-time ratio, the init's fetch "
                             "assumed 5 min (FAA's relay copy, 4.06 GB), a 10 min closeout; one L40S and its Container "
                             "Disk; the evaluations' generated lengths are the new arm's own and unknown (the bound's "
                             "1.5 covers them)",
            "cap": {"hard_terminate_minutes": round(got["plan"].hard_terminate_minutes, 1),
                    "disk_gb": got["launch"].disk_gb, **got["all_in"]}}


def storage(r: dict, root: Path = REPO) -> dict:
    """The relay and the dev box at every step: the training's relay need (the save-point rotation, the final, the
    archive and the margin; `session.training_relay_need` on the expected plan), the diagnostic's none; the dev box
    after each session's evidence (`session.evidence_bound_gib`)."""
    from stages.depth_merge import session as S
    from stages.module_output_supervision import launch as L
    from stages.module_output_supervision import plans as P
    plan = C.read_json(P.expected_path())
    need = S.training_relay_need(L.ARM, plan, {})
    relay = r.get("relay") or {}
    head = relay.get("headroom_bytes")
    dev = r.get("dev_box") or {}
    ev = {k: int(S.evidence_bound_gib(k, L.VARIANT) * GIB) for k in (L.DIAG, L.TRAIN)}
    free = dev.get("free_bytes")
    return {"relay": {"live": {k: relay.get(k) for k in ("used_bytes", "quota_bytes", "headroom_bytes", "fetched_utc",
                                                         "basis") if k in relay},
                      "diag_need_bytes": 0, "train_need": need,
                      "train_fits": None if head is None else int(head) >= int(need["need_bytes"]),
                      "shortfall_gib": None if head is None else round(max(0, int(need["need_bytes"]) - int(head)) / GIB,
                                                                       2),
                      "rule": "the training session's need against the relay's live headroom; FAA's Q24 init is "
                              "read from FAA's prefix (no new copy); nothing moved, retired or bought here"},
            "dev_box": {"free_bytes": free, "free_gib": dev.get("free_gib"), "evidence_bound_bytes": ev,
                        "reserve_bytes": 2 * GIB,
                        "fits_both": None if free is None else int(free) >= sum(ev.values()) + 2 * GIB},
            "container_disk_gb": dict(C.round_doc(root)["gpu"]["container_disk_gb"])}


def completed(kind: str, root: Path = REPO) -> str | None:
    """The run that COMPLETED ``kind`` (its closeout's status COMPLETE and its study completion COMPLETE with nothing
    unfinished), None otherwise: a completed kind's unspent ceiling is released from the plan, never planned twice
    (every attempt's cost stays known: `funding` refuses an unknown one)."""
    for p in sorted((Path(root) / C.rel(C.LOGS / "runs")).glob(f"{kind}_*/closeout/outcome.json")):
        o = C.read_json(p)
        sc = o.get("study_completion") or {}
        if o.get("status") == "COMPLETE" and sc.get("status") == "COMPLETE" and not sc.get("unfinished"):
            return p.parts[-3]
    return None


def funding(pos: dict | None, diag: dict, train: dict, money: dict, diag_done: str | None = None) -> dict:
    """What the two requests need from now against the live position: each kind's cap less what its sessions spent
    (a completed kind's remainder released: `completed`), one $1.00 reserve; no earlier kind's remainder (FAA's)
    funds them."""
    if any(v.get("unknown_runs") for v in money.values()):
        raise C.MOSError(f"runs with a provider resource and no closeout cost: {money}; reconcile them first")

    def left(role, cap):
        m = money.get(role) or {}
        return round(max(0.0, float(m.get("ceiling_usd") or cap) - float(m.get("spent_usd") or 0.0)), 4)
    d_left, t_left = left("diag", float(diag["cap"]["all_in_usd"])), left("train", float(train["cap"]["all_in_usd"]))
    d_released = d_left if diag_done else 0.0
    d_left = 0.0 if diag_done else d_left
    rem = None if pos is None else float(pos["project_remaining_usd"])
    bal = None if pos is None else float(pos.get("balance_usd") or 0.0)
    cap = None if pos is None else float(pos["project_cap_usd"])

    def short(need, have):
        return None if have is None else round(max(0.0, need - have), 4)

    def up5(x):
        import math
        return None if x is None else (0 if x <= 0 else int(5 * math.ceil(x / 5.0)))
    need_d = round(d_left + TEARDOWN_RESERVE_USD, 4)
    need_both = round(d_left + t_left + TEARDOWN_RESERVE_USD, 4)
    return {"diag_need_usd": need_d, "both_need_usd": need_both,
            "still_to_spend": {"diag_usd": d_left, "train_usd": t_left, "reserve_usd": TEARDOWN_RESERVE_USD},
            "released": ({"diag_usd": round(d_released, 4), "by_run": diag_done,
                          "rule": "the diagnostic completed: its unspent ceiling funds nothing and is not planned"}
                         if diag_done else None),
            "project_cap_usd": cap, "project_remaining_usd": rem, "balance_usd": bal,
            "committed_usd": None if pos is None else pos.get("committed_usd"),
            "diag_shortfall": {"project_cap_usd": short(need_d, rem), "balance_usd": short(need_d, bal)},
            "both_shortfall": {"project_cap_usd": short(need_both, rem), "balance_usd": short(need_both, bal)},
            "proposed_for_training": {"project_cap_raise_usd": up5(short(need_both, rem)),
                                      "top_up_usd": up5(short(need_both, bal)),
                                      "rule": "each shortfall rounded UP to the next $5; nothing raised or topped up "
                                              "here: the maintainer decides"},
            "no_transfer": "FAA's kind remainders ($1.34 build, $13.84 train) fund nothing: each kind here is funded "
                           "by its own grant"}


def kind_money(root: Path = REPO) -> dict:
    from shared import study_engineering as SE
    from stages.module_output_supervision import launch as L
    out = {}
    for role, kind in {**C.kinds(root), "numerics": L.NUMERICS}.items():
        g = Path(root) / L.VARIANT.grant_path(kind)
        #: the grant as it funds now (`study_engineering.grant`: its named supplement, when one restates it)
        doc = SE.grant(L.STUDY, Path(root), kind=kind) if g.is_file() else {}
        sp = SE.spent(L.STUDY, Path(root), kind)
        out[role] = {"kind": kind, "ceiling_usd": doc.get("ceiling_usd") if g.is_file() else None,
                     "per_session_hard_cap_usd": doc.get("per_session_hard_cap_usd") if g.is_file() else None,
                     "source": doc.get("_source"),
                     "spent_usd": sp["sessions_usd"], "runs": sp["runs"], "unknown_runs": sp["unknown"]}
    return out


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
    relay = FN.relay_live(extra_prefixes=(f"{C.round_doc()['storage']['relay_prefix_root']}/",))
    relay.pop("lfs_paths", None)
    return {"position": pos, "relay": relay, "dev_box": ST.dev_box_live(), "l40s": UM.live_l40s()}


def quote(live: bool = False, root: Path = REPO) -> dict:
    prev_p = Path(root) / C.rel(C.RESULTS / QUOTE)
    if live:
        r = live_readings()
    elif prev_p.is_file():
        r = C.read_json(prev_p)["readings"]
    else:
        raise C.MOSError("no earlier reading: run with --live")
    p = price()
    dg, tr, ck = diag_terms(p, root), train_terms(p, root), check_terms(p, root)
    from stages.module_output_supervision import launch as L
    fund = funding(r.get("position"), dg, tr, kind_money(root), completed(L.DIAG, root))
    rem, bal = fund["project_remaining_usd"], fund["balance_usd"]
    done_n = completed(L.NUMERICS, root)
    if done_n:
        #: the check completed: nothing of it is planned any more; its unspent ceiling is released, funds nothing and
        #: moves to no other kind (a later need is a new decision)
        mn = kind_money(root)["numerics"]
        ck = {**ck, "completed_by": done_n}
        fund["check"] = {
            "completed_by": done_n, "need_usd": 0.0, "spent_usd": mn["spent_usd"], "ceiling_usd": mn["ceiling_usd"],
            "released_usd": round(max(0.0, float(mn["ceiling_usd"] or 0.0) - float(mn["spent_usd"])), 4),
            "runs": mn["runs"],
            "training_and_reserve_need_usd": fund["both_need_usd"],
            "training_and_reserve_shortfall_usd": fund["both_shortfall"]["project_cap_usd"],
            "rule": "mos_numerics completed: its cap is no longer planned; its unspent ceiling is released from the "
                    "plan, funds nothing and is transferred to no other kind or study"}
    else:
        fund["check"] = _check_funding(ck, tr, fund, rem, bal)
    return {"schema": "aadistill.stage1.module_output_supervision.quote/v1", "recorded_utc": C.utc(),
            "readings": r, "price_bound_per_gpu_hour": p, "diag": dg, "train": tr, "numerics_check": ck,
            "storage": storage(r, root), "funding": fund,
            "coefficient": "NOT FROZEN" if C.frozen_coefficient(root) is None else "FROZEN",
            "authorizes": "nothing"}


def _check_funding(ck: dict, tr: dict, fund: dict, rem, bal) -> dict:
    """The check's need while it is not complete: its cap and the reserve, alone and before the training."""
    need = round(float(ck["cap"]["all_in_usd"]) + TEARDOWN_RESERVE_USD, 4)
    return {"need_usd": need, "shortfall_usd": None if rem is None else round(max(0.0, need - rem), 4),
                     "balance_shortfall_usd": None if bal is None else round(max(0.0, need - bal), 4),
                     "check_then_train_need_usd": round(need + float(tr["cap"]["all_in_usd"]), 4),
                     "check_then_train_shortfall_usd": None if rem is None else round(
                         max(0.0, need + float(tr["cap"]["all_in_usd"]) - rem), 4),
                     "training_alone_shortfall_usd": fund["both_shortfall"]["project_cap_usd"],
                     "rule": "the check's cap and the $1.00 reserve against what the project cap leaves; mos_diag's "
                             "remainder funds nothing outside its granted scope"}


def proposals(q: dict, root: Path = REPO) -> dict:
    from stages.module_output_supervision import launch as L
    pos = q["readings"].get("position") or {}
    common = {"schema": "aadistill.dmr1.proposal/v1", "study": "MOS", "status": "proposed",
              "recorded_utc": (pos.get("fetched_utc") or C.utc())[:19], "gpus": {"NVIDIA L40S": price()},
              "project_cumulative_cap_usd": pos.get("project_cap_usd"), "decision": "PENDING", "granted_by": "nobody",
              "teardown_reserve_usd": TEARDOWN_RESERVE_USD,
              "authorizes": "nothing: a proposal; the maintainer's grant decides"}
    d, t = q["diag"], q["train"]
    pd = {**common, "kind": L.DIAG, "gpu_count_max": 1,
          "scope": "the coefficient diagnostic at the untrained Q24 init on the 8 registered training batches (no "
                   "evaluation set) and the engineering steps (memory and step time of the term on typical and "
                   "worst-case batches, throwaway copies); nothing trained on, saved, uploaded or selected",
          "ceiling_usd": d["cap"]["all_in_usd"], "per_session_hard_cap_usd": d["cap"]["all_in_usd"],
          "kinds": {L.DIAG: {"driver_minutes": d["driver_minutes"], "expected_usd": d["expected_usd"],
                             "per_session_hard_cap_usd": d["cap"]["all_in_usd"],
                             "max_price_per_pod_hour": round(price(), 2)}},
          "hardware": f"one NVIDIA L40S, secure cloud, at most ${price():.2f}/h, any datacenter, "
                      f"{d['container_disk_gb']} GB container disk, no network volume",
          "terms": d, "ceiling_rule": "every attempt inside the one ceiling; a batch already recorded is not re-measured",
          "funding": {k: q["funding"][k] for k in ("diag_need_usd", "project_remaining_usd", "balance_usd",
                                                   "diag_shortfall", "no_transfer")}}
    ck = q["numerics_check"]
    pn = {**common, "kind": L.NUMERICS, "gpu_count_max": 1,
          "scope": "the minimal numerics check of rule revision r1's open item (configs/.../numerics.json): batch 1212 "
                   "only; M1 the diagnostic's four passes twice at full length, M2 a float32 student reference and the "
                   "registered computation on the 4,096-position cut, the local reference of every module pass; no "
                   "evaluation, no training, nothing saved, uploaded or selected; no reading closes the item by itself",
          "ceiling_usd": ck["cap"]["all_in_usd"], "per_session_hard_cap_usd": ck["cap"]["all_in_usd"],
          "kinds": {L.NUMERICS: {"driver_minutes": ck["driver_minutes"], "expected_usd": ck["expected_usd"],
                                 "per_session_hard_cap_usd": ck["cap"]["all_in_usd"],
                                 "max_price_per_pod_hour": round(price(), 2)}},
          "hardware": f"one NVIDIA L40S, secure cloud, at most ${price():.2f}/h, any datacenter, "
                      f"{ck['container_disk_gb']} GB container disk, no network volume",
          "terms": ck,
          "ceiling_rule": "one session; the per-session hard cap and the kind's cumulative ceiling are the same amount: a "
                          "retry after an engineering failure is a new run inside what the ceiling leaves, never a "
                          "second ceiling; mos_diag's remainder funds nothing here",
          "funding": {**q["funding"]["check"], "project_remaining_usd": q["funding"]["project_remaining_usd"],
                      "balance_usd": q["funding"]["balance_usd"]}}
    from stages.module_output_supervision import plans as P
    frozen = C.frozen_coefficient(root)
    pt = {**common, "kind": L.TRAIN, "gpu_count_max": 1,
          "issue_condition": (
              "EXPECTED: priced on the expected plan with the ASSUMED step-time ratio; issued only once the coefficient "
              "is frozen, the formal plan derived and the engineering steps measured (launch.train_ready), and "
              "re-priced then on the measured ratio (quote.py --live --write)" if frozen is None else
              f"FORMAL: the coefficient frozen at {frozen['weight']} ({C.rel(C.COEFFICIENT)}), the formal plan its "
              f"derivation ({C.rel(P.formal_path())}, sha256 {C.sha256_file(P.formal_path())[:12]}...; its difference "
              f"from FAA's Q24 in results/{P.FORMAL_DIFF}); priced on the MEASURED typical step-time ratio "
              f"{t['step_time_ratio']['expected']} (bound {t['step_time_ratio']['bound']}, DERIVED); issued only on "
              "the maintainer's grant (launch.train_ready re-checks the coefficient, the plan and the engineering "
              "steps at the issue)"),
          "scope": "the one arm mos_q24 from FAA's untrained Q24 init with the frozen coefficient, 9,701 steps, its "
                   "final durable on the relay and evaluated in both modes; a later attempt resumes from its own save "
                   "points only",
          "ceiling_usd": t["cap"]["all_in_usd"], "per_session_hard_cap_usd": t["cap"]["all_in_usd"],
          "kinds": {L.TRAIN: {"per_arm": {L.ARM: {"attempt_rule": t["attempt_rule"],
                                                  "driver_minutes": t["driver_minutes"],
                                                  "unit_deadline_hours": t["unit_deadline_hours"],
                                                  "per_session_hard_cap_usd": t["cap"]["all_in_usd"],
                                                  "max_price_per_pod_hour": round(price(), 2),
                                                  "expected_usd": t["expected_usd"]}}}},
          "hardware": f"one NVIDIA L40S, secure cloud, at most ${price():.2f}/h, any datacenter with stock, "
                      f"{t['container_disk_gb']} GB container disk, no network volume; an A100 only after a measured "
                      "L40S out-of-memory and the maintainer's approval",
          "terms": t, "storage": q["storage"], "funding": q["funding"]}
    return {L.DIAG: pd, L.NUMERICS: pn, L.TRAIN: pt}


def main(argv=None) -> int:
    from stages.module_output_supervision import launch as L
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    q = quote(live=a.live)
    mem = memory()
    if a.write:
        C.write_json(C.RESULTS / QUOTE, q)
        C.write_json(C.RESULTS / MEMORY, mem)
        for kind, doc in proposals(q).items():
            if (REPO / L.VARIANT.grant_path(kind)).is_file():
                print(f"{kind}: granted; its proposal is never rewritten")
                continue
            C.write_json(REPO / L.VARIANT.proposal_path(kind), doc)
    f = q["funding"]
    print(json.dumps({"diag": {"expected_usd": q["diag"]["expected_usd"], "cap_usd": q["diag"]["cap"]["all_in_usd"],
                               "driver_minutes": q["diag"]["driver_minutes"]},
                      "numerics_check": {"expected_usd": q["numerics_check"]["expected_usd"],
                                         "cap_usd": q["numerics_check"]["cap"]["all_in_usd"],
                                         "driver_minutes": q["numerics_check"]["driver_minutes"]},
                      "train": {"expected_usd": q["train"]["expected_usd"], "cap_usd": q["train"]["cap"]["all_in_usd"],
                                "driver_minutes": q["train"]["driver_minutes"],
                                "ratio": q["train"]["step_time_ratio"]},
                      "funding": {k: f[k] for k in ("diag_need_usd", "both_need_usd", "project_remaining_usd",
                                                    "balance_usd", "diag_shortfall", "both_shortfall")},
                      "relay": {k: q["storage"]["relay"][k] for k in ("train_fits", "shortfall_gib")},
                      "memory_estimate": {k: mem[k] for k in ("estimated_device_peak_increase_gib",
                                                              "estimated_least_device_free_gib",
                                                              "host_pinned_bytes_at_max_rows")}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
