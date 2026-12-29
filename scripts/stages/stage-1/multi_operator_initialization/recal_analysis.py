#!/usr/bin/env python3
"""Robust MOS Calibration's GPU measurement on the dev box ($0): its quote before any grant, and the coefficient from a
completed ``moi_recal`` session's secured records afterwards.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/recal_analysis.py \\
        {quote [--live] [--write] | lambda --run-id <moi_recal run> [--write]}

* ``quote``: the one session priced from MEASURED parts -- ``moi_prep_20261228_110428``'s own markers: setup, the
  contract and host gate, the inputs' fetch (the pack and a 2.0B bf16 init, the bytes this session fetches),
  the calibration's load and its eight batches of MOS's four gradient passes -- times the round's bound factor 1.5,
  plus the init's relay fetch at the plan's download floor (``durability.download_floor_bytes_per_second``: a slow
  host, as ``moi_train_20261228_193605`` drew, never shortens the window); the cap is the launcher's own all-in at
  that driver bound (`depth_merge.session.launcher_pricing`) on one L40S at the round's price bound. ``--live``
  adds the provider's position (balance, billed, committed, the project cap's remainder). ``--write`` writes
  ``results/moi_recal_quote.json`` and the kind's proposal ``plans/proposal_moi_recal.json`` (a proposal authorizes
  nothing; the maintainer's grant decides).
* ``lambda``: the session's records re-read beside the SEALED calibration's (re-hashed). Refused unless the measurement
  is complete and valid (`readout`, with `recal_driver.step_problems`): the registered batches exactly once; each
  pass's supervision terms EQUAL to the set the unit config's points, the recurrent config's logical layers and the
  frozen exclusion derive (`recal_driver.expected_terms`: none for the base pass, the retained terms of each point for
  the split passes, both for the whole term); the batch's KD rows in every pass; finite non-negative sums and a module
  sum that is the configured weights over its terms; every Gram entry finite, recomputed rather than read from
  ``nonfinite_tensors``; the base and each built pass's squared norm positive; the parameters' fingerprint the same
  before and after every batch; the frozen objective; and the sealed full readings reusable (the same inputs, the
  implementation equal but for the term's compatible source, `calibration.identity_matches`). Then, per batch, the
  base, attention, FFN (full and robust) and joint (full and robust) norms, the full and robust ratios, the base and
  attention reproduction against the sealed session, ``lambda_robust = round_2sf(0.25 / median_b rho_b^robust)`` and
  lambda_robust times each ratio, with medians and ranges. These checks are the measurement's integrity, never a
  threshold on a ratio. Descriptive beside the rule; COMPUTED, never frozen here (a training coefficient is a later
  decision).
"""
from __future__ import annotations

import argparse
import calendar
import math
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.multi_operator_initialization.robust_lambda/v1"
QUOTE_SCHEMA = "aadistill.stage1.multi_operator_initialization.recal_quote/v1"
LAMBDA_RESULT = C.RESULTS / "moi_robust_lambda.json"
QUOTE = C.RESULTS / "moi_recal_quote.json"
PROPOSAL = C.PLANS / "proposal_moi_recal.json"
MEASURED_RUN = "moi_prep_20261228_110428"
BOUND_FACTOR = 1.5
TEARDOWN_RESERVE_USD = 1.0
TARGET_RATIO = 0.25


def _utc(s: str) -> float:
    return float(calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ")))


def _markers(p: Path) -> dict:
    out = {}
    for line in Path(p).read_text().splitlines():
        if "MARKER:" in line:
            out.setdefault(line.split("MARKER:", 1)[1].strip(), _utc(line.split()[0]))
    return out


def measured_parts(root: Path = C.REPO) -> dict:
    """The parts this session repeats, in minutes, from the prep session's own markers and session record."""
    rd = Path(root) / C.rel(C.LOGS) / "runs" / MEASURED_RUN
    ms = _markers(rd / "evidence" / "driver.status")
    created = float(C.read_json(rd / "runtime" / "session.json")["start"]["start_epoch"])
    batches = sorted(t for k, t in ms.items() if k.startswith("CALIBRATION_BATCH:"))
    parts = {"setup": (ms["SETUP_DONE"] - created) / 60,
             "contract_and_host": (ms["HOST_OK"] - ms["SETUP_DONE"]) / 60,
             "fetch_pack_and_init": (ms["INPUTS_FETCHED"] - ms["HOST_OK"]) / 60,
             "calibration_load_and_first_batch": (batches[0] - ms["SMOKE_PASSED"]) / 60,
             "calibration_remaining_batches": (ms["CALIBRATION_DONE"] - batches[0]) / 60}
    return {"run": MEASURED_RUN, "minutes": {k: round(v, 2) for k, v in parts.items()},
            "source": f"logs/stages/stage-1/multi_operator_initialization/runs/{MEASURED_RUN}/evidence/driver.status "
                      "and runtime/session.json (provider createdAt)"}


def init_fetch_bound_minutes(root: Path = C.REPO) -> dict:
    """The adopted init's relay fetch at the hybrid plan's download floor (bytes from the adopted record)."""
    from stages.multi_operator_initialization import inits as I
    from stages.multi_operator_initialization import prep_driver as PD
    rec = C.read_json(Path(root) / I.adopted_path(C.hybrid_arm(root)))
    nbytes = int(sum(int(v) for v in rec["relay"]["init"].get("bytes", {}).values())) or \
        int(C.read_json(Path(root) / C.rel(C.STRUCTURE))["hybrid"]["final"]["checkpoint_bytes"]["init_bf16"])
    floor = float(PD.expected_plan(root)["durability"]["download_floor_bytes_per_second"])
    return {"bytes": nbytes, "floor_bytes_per_second": floor, "minutes": round(nbytes / floor / 60, 1)}


def terms(root: Path = C.REPO) -> dict:
    from shared.study_engineering import DISK_USD_PER_GB_MONTH
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    p = float(C.round_doc(root)["gpu"]["price_bound_usd_per_hour"])
    m = measured_parts(root)
    fetch = init_fetch_bound_minutes(root)
    driver_parts = {k: v for k, v in m["minutes"].items() if k != "setup"}
    expected = round(sum(driver_parts.values()), 1)
    driver = round(BOUND_FACTOR * expected + fetch["minutes"], 1)
    at = S.launcher_pricing(L.VARIANT, L.Authorization, L.RECAL, None, p)(driver)
    disk = int(C.recal_session(root)["container_disk_gb"])
    rate = p + disk * DISK_USD_PER_GB_MONTH / (24 * 30.4375)
    closeout = 10.0
    exp_min = m["minutes"]["setup"] + expected + closeout
    return {"kind": L.RECAL, "gpus": 1, "price_per_hour": p, "container_disk_gb": disk,
            "parts_minutes_measured": m, "init_fetch_bound": fetch,
            "driver_minutes_expected": expected, "bound_factor": BOUND_FACTOR,
            "driver_minutes": driver,
            "driver_rule": "1.5 x the measured driver parts + the init's relay fetch at the plan's download floor",
            "expected_minutes_billed": round(exp_min, 1), "expected_usd": round(exp_min / 60 * rate, 2),
            "expected_rule": "the measured setup + the measured driver parts + a 10-minute closeout, at the price bound",
            "cap": {"hard_terminate_minutes": round(at["plan"].hard_terminate_minutes, 1),
                    "disk_gb": at["launch"].disk_gb, **at["all_in"]}}


def quote(live: bool = False, root: Path = C.REPO) -> dict:
    t = terms(root)
    need = round(float(t["cap"]["all_in_usd"]) + TEARDOWN_RESERVE_USD, 4)
    funding = {"need_usd": need, "rule": "the session's cap (the launcher's all-in at its driver-minute bound) + the "
                                         "$1.00 teardown reserve; funded by its own grant, never by moi_train's or "
                                         "moi_prep's remainder (both void)"}
    if live:
        from shared import study_engineering as SE
        pos = SE.live_position()
        funding.update(live={k: pos.get(k) for k in ("fetched_utc", "provider_billed_usd", "committed_usd",
                                                     "project_cap_usd", "project_remaining_usd", "balance_usd",
                                                     "account_pods", "account_volumes")},
                       fits_project_cap=need <= float(pos["project_remaining_usd"]),
                       fits_balance=need <= float(pos.get("balance_usd") or 0.0))
    return {"schema": QUOTE_SCHEMA, "computed_utc": C.utc(), "terms": t, "funding": funding,
            "hardware": "one NVIDIA L40S, secure cloud, at most the round's price bound per hour, any datacenter with "
                        f"stock, {t['container_disk_gb']} GB container disk, no network volume",
            "storage": "the init and the pack are on the relay already; the session adds nothing to the relay (its "
                       "evidence, a few MB of records, lands on the dev box)",
            "not_counted": ["Q24 + MOS: its robust objective is its original one; no GPU work",
                            "the full-MOS readings: the sealed calibration's, reused"],
            "authorizes": "nothing"}


def proposal(q: dict, root: Path = C.REPO) -> dict:
    t, f = q["terms"], q["funding"]
    cap = float(t["cap"]["all_in_usd"])
    live = f.get("live") or {}
    return {"schema": "aadistill.dmr1.proposal/v1", "study": "MOI", "status": "proposed", "recorded_utc": C.utc(),
            "gpus": {"NVIDIA L40S": t["price_per_hour"]}, "decision": "PENDING", "granted_by": "nobody",
            "teardown_reserve_usd": TEARDOWN_RESERVE_USD,
            "authorizes": "nothing: a proposal; the maintainer's grant decides",
            "kind": t["kind"], "gpu_count_max": 1,
            "project_cumulative_cap_usd": live.get("project_cap_usd"),
            "scope": ("ONE robust recalibration session (Robust MOS Calibration): the hybrid's four MOS gradient passes "
                      "per registered batch at its adopted untrained init, the frozen persistent-outlier set excluded "
                      "from the term; nothing built, trained, smoke-tested or engineered; lambda computed on the dev "
                      "box afterwards"),
            "ceiling_usd": cap, "per_session_hard_cap_usd": cap,
            "ceiling_rule": "every attempt inside the one ceiling, the attempts already recorded included",
            "kinds": {t["kind"]: {"driver_minutes": t["driver_minutes"], "expected_usd": t["expected_usd"],
                                  "per_session_hard_cap_usd": cap, "max_price_per_pod_hour": t["price_per_hour"]}},
            "hardware": q["hardware"], "terms": t, "funding": f}


# ---- lambda from a completed session -----------------------------------------------------------------------------

def _norms(rec: dict) -> dict:
    w = rec["gram"]["whole"]
    return {"base": math.sqrt(w["bb"]), "attention": math.sqrt(w["aa"]), "ffn": math.sqrt(w["ff"]),
            "joint": math.sqrt(w["xx"])}


def readout(robust: list[dict], sealed: list[dict], frozen_doc: dict, report: dict, *, batches: list[dict],
            lay: dict, sealed_identity: dict, root: Path = C.REPO) -> dict:
    """The robust session's records (``robust``) beside the sealed full-MOS records (``sealed``), both in step order.
    Problems refuse the coefficient -- they are the measurement's integrity and numerics (`recal_driver.step_problems`:
    each pass's terms EQUAL to the set the config and layout derive, rows, finite sums and Gram entries, positive
    norms), the registered batches exactly once, the frozen objective, unchanged parameters, and the reuse identity of
    the sealed full readings -- never a threshold on a ratio. Everything else is descriptive."""
    from stages.module_output_supervision import diagnostic as MD
    from stages.multi_operator_initialization import calibration as CAL
    from stages.multi_operator_initialization import prep_driver as PD
    from stages.multi_operator_initialization import recal_driver as RD
    bad = []
    want_ex = frozen_doc["sets"]["hybrid"]["excluded_terms"]
    terms_r, terms_s = RD.expected_terms(lay, want_ex), RD.expected_terms(lay, {})
    steps = [int(b["step"]) for b in batches]
    by = {int(b["step"]): b for b in batches}
    for name, recs in (("robust", robust), ("sealed", sealed)):
        got = [r.get("step") for r in recs]
        if sorted(got, key=str) != sorted(steps, key=str) or len(set(got)) != len(got):
            bad.append(f"the {name} records are batches {got}, not the registered {steps} once each")
    if bad:
        return {"problems": bad}
    cal = report.get("calibration") or {}
    fp = cal.get("fingerprint_before")
    for r in robust:
        s = r["step"]
        bad += RD.step_problems(r, batch=by[s], terms=terms_r, points=lay["points"], schema=RD.STEP_SCHEMA)
        if r.get("identity") != report.get("identity"):
            bad.append(f"step {s}: made under another identity than the report's")
        rb = (r.get("identity") or {}).get("robust") or {}
        if rb.get("excluded_terms") != want_ex or rb.get("rule_sha256") != frozen_doc["rule_sha256"]:
            bad.append(f"step {s}: excludes {rb.get('excluded_terms')}, not the frozen set under its rule")
        if r.get("run_id") not in {report.get("run_id"), *(report.get("attempt_chain") or [])}:
            bad.append(f"step {s}: made by run {r.get('run_id')!r}, not one of the report's chain")
        lr = r.get("layout") or {}
        if lr.get("excluded_terms") != want_ex or set(lr.get("terms") or []) != set(terms_r["aux"]) or \
                lr.get("logical_layers") != lay["logical_layers"] or lr.get("schedule") != lay["schedule"]:
            bad.append(f"step {s}: built on another layout than the config and recurrent config derive")
        pr = r.get("parameters") or {}
        if not (isinstance(fp, str) and fp and pr.get("before") == pr.get("after") == fp):
            bad.append(f"step {s}: the parameters' fingerprint before / after its passes is not the session's")
    for r in sealed:
        s = r["step"]
        bad += [f"sealed {x}" for x in RD.step_problems(r, batch=by[s], terms=terms_s, points=lay["points"],
                                                         schema=PD.STEP_SCHEMA)]
        if r.get("identity") != sealed_identity:
            bad.append(f"sealed step {s}: not made under the sealed calibration's identity")
    if not (cal.get("parameters_unchanged") is True and cal.get("fingerprint_after") == fp):
        bad.append("the report does not show the parameters unchanged across the passes")
    if cal.get("refused_optimizer_steps") not in (0, None):
        bad.append(f"{cal.get('refused_optimizer_steps')} optimizer steps were attempted (and refused)")
    #: the full readings are reused only when the session computed what the sealed calibration computed apart from the
    #: robust objective: the same inputs, and the implementation equal but for the term's compatible source
    ident = report.get("identity") or {}
    if ident.get("inputs") != sealed_identity.get("inputs"):
        bad.append("the session's inputs (init, recurrent config, pack, teacher) are not the sealed calibration's")
    elif not CAL.identity_matches(sealed_identity, RD.strip_robust(ident), root):
        bad.append("the session's implementation is not the sealed calibration's beyond the compatible term source: "
                   "its full-MOS readings are not reusable")
    out = {"problems": bad}
    if bad:
        return out
    rows = []
    for r, s in zip(robust, sealed):
        nr, ns = _norms(r), _norms(s)
        rows.append({"step": r["step"],
                     "norm_base": nr["base"], "norm_attention": nr["attention"],
                     "norm_ffn_full": ns["ffn"], "norm_ffn_robust": nr["ffn"],
                     "norm_joint_full": ns["joint"], "norm_joint_robust": nr["joint"],
                     "rho_full": ns["joint"] / ns["base"], "rho_robust": nr["joint"] / nr["base"],
                     "rho_attention": nr["attention"] / nr["base"], "rho_ffn_robust": nr["ffn"] / nr["base"],
                     "rho_ffn_full": ns["ffn"] / ns["base"],
                     "reproduction": {"sealed_norm_base": ns["base"], "sealed_norm_attention": ns["attention"],
                                      "base_relative_difference": nr["base"] / ns["base"] - 1,
                                      "attention_relative_difference": nr["attention"] / ns["attention"] - 1},
                     "retained_terms": {k: len(v) for k, v in terms_r.items()},
                     "excluded_terms": want_ex,
                     "parameters": {k: (r.get("parameters") or {}).get(k) for k in ("before", "after", "unchanged")}})
    med = statistics.median(x["rho_robust"] for x in rows)
    if not (math.isfinite(med) and med > 0):
        return {"problems": [f"the median robust ratio {med} is not finite and positive"]}
    raw = TARGET_RATIO / med
    lam = MD.round_sig(raw)
    for x in rows:
        x["weighted"] = {"lambda_robust_x_rho_full": lam * x["rho_full"],
                         "lambda_robust_x_rho_robust": lam * x["rho_robust"]}

    def spread(key, sub=None):
        xs = [x[key] if sub is None else x[key][sub] for x in rows]
        return {"median": statistics.median(xs), "min": min(xs), "max": max(xs)}
    out.update(per_batch=rows,
               norms={k: spread(k) for k in ("norm_base", "norm_attention", "norm_ffn_full", "norm_ffn_robust",
                                             "norm_joint_full", "norm_joint_robust")},
               rho_robust=spread("rho_robust"), rho_full=spread("rho_full"),
               rho_attention=spread("rho_attention"), rho_ffn_robust=spread("rho_ffn_robust"),
               rho_ffn_full=spread("rho_ffn_full"),
               reproduction={k: spread("reproduction", k) for k in ("base_relative_difference",
                                                                    "attention_relative_difference")},
               weighted={"lambda_robust_x_rho_full": spread("weighted", "lambda_robust_x_rho_full"),
                         "lambda_robust_x_rho_robust": spread("weighted", "lambda_robust_x_rho_robust")},
               supervision={"expected_terms_robust": {k: len(v) for k, v in terms_r.items()},
                            "expected_terms_full": {k: len(v) for k, v in terms_s.items()},
                            "derived_from": "the unit config's points, the recurrent config's logical layers and the "
                                            "frozen exclusion (recal_driver.expected_terms)"},
               coefficient={"status": "COMPUTED", "raw": raw, "value": lam, "rule": "round_2sf(0.25 / median_b "
                            "rho_b^robust), half up", "frozen": False,
                            "role": "the robust calibration's reading; freezing a training coefficient, a warmup, "
                                    "dynamic weights or a training-time exclusion is a later maintainer decision"})
    return out


def lambda_from_run(run_id: str, root: Path = C.REPO) -> dict:
    from stages.multi_operator_initialization import prep_driver as PD
    from stages.multi_operator_initialization import recal_driver as RD
    from stages.multi_operator_initialization import robust_calibration as RC
    root = Path(root)
    rd = root / C.rel(C.LOGS) / "runs" / run_id
    scr = Path(C.read_json(rd / "closeout" / "session_completion.json")["scr"])
    out = scr / "store" / "out"
    report = C.read_json(out / "report.json")
    robust = [C.read_json(p) for p in sorted((out / RD.RECORDS).glob("step_*.json"))]
    src = RC.sources(root)["hybrid"]
    recs, bad = RC.read_records(src)
    frozen_doc = C.read_json(root / C.rel(RC.FROZEN))
    doc = readout(sorted(robust, key=lambda r: int(r["step"])), [x["doc"] for x in recs], frozen_doc, report,
                  batches=PD.mos_diagnostic(root)["batches"]["block_indices"], lay=RD.layout(root),
                  sealed_identity=RD.sealed_calibration(root)["identity"], root=root)
    doc["problems"] = bad + doc["problems"] + ([] if report.get("status") == "COMPLETE"
                                               else [f"the session's report is {report.get('status')!r}"])
    return {"schema": SCHEMA, "computed_utc": C.utc(), "run_id": run_id, "report_status": report.get("status"),
            "attempt_chain": report.get("attempt_chain"),
            "reused_batches": {str(k): v for k, v in ((report.get("calibration") or {}).get("batches") or {}).items()},
            "frozen_exclusion_sha256": C.sha256_file(root / C.rel(RC.FROZEN)),
            "sealed_calibration": {"run_id": src["run_id"], "records": {x["path"]: x["sha256"] for x in recs}},
            "session_records": {p.name: C.sha256_file(p) for p in sorted((out / RD.RECORDS).glob("step_*.json"))},
            **doc}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("quote")
    q.add_argument("--live", action="store_true")
    q.add_argument("--write", action="store_true")
    lm = sub.add_parser("lambda")
    lm.add_argument("--run-id", required=True)
    lm.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "quote":
        doc = quote(live=a.live)
        if a.write:
            C.write_json(C.REPO / C.rel(QUOTE), doc)
            C.write_json(C.REPO / C.rel(PROPOSAL), proposal(doc))
        print(C.dumps(doc))
        return 0
    doc = lambda_from_run(a.run_id)
    if a.write and not doc["problems"]:
        C.write_json(C.REPO / C.rel(LAMBDA_RESULT), doc)
    print(C.dumps({k: doc.get(k) for k in ("problems", "rho_robust", "rho_full", "weighted", "reproduction",
                                            "coefficient")}))
    return 0 if not doc["problems"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
