"""The end-residual arm's budget, memory and per-kind proposals for review ($0; estimates; authorizes nothing).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_end_residual_selection/proposal.py \\
        [--write] [--expect-pod <id>]

The selection is priced from what it actually computes. Per packed sequence and round with ``k`` surviving blocks:
ONE forward of the current student (``k`` block forwards, recording every block's input and the end of the stack),
then, for each candidate, the surviving blocks AFTER it re-run to the end of the stack (``k - 1 - j`` blocks for the
candidate at position ``j``): ``k + k (k - 1) / 2`` block forwards and ``k`` candidate set-ups per sequence. Over the
20 rounds (``k`` = 36 .. 17) that is 7,620 block forwards per sequence -- 7.3x the local window search's 1,040 -- so
the window search's measured minutes are NOT reused as this search's.

Rates, each named with where it comes from:

* **Block forward** -- 16.45 ms per decoder block per 8,192-token packed sequence (no grad, bf16, L40S), MEASURED: the
  fit to D's eleven KL rounds (depth_margin_selection.proposal.BLOCK_MS), which ran the same capture-and-suffix
  structure.
* **Candidate set-up and statistics** -- 8.44 ms per (candidate, sequence) MEASURED in depth_residual_selection's
  selection (drs_select_20261205_122840: its 20 rounds' sums seconds less its block forwards at 16.45 ms; range 7.78 to
  8.68 ms), times 1.25 ASSUMED for this metric's larger statistics (eight float64 sums and the final norm): 10.55 ms.
* **Session parts** -- MEASURED in depth_margin_selection's selection session (dms_select_20261203_183219): create to
  teacher loaded 6.2 min, one init built 1.0 min, put and verified 0.7 min, the response preference margin over every
  row and branch 1.3 min per pass; setup, transfer and closeout as depth_residual_selection's proposal.
* **One abandoned draw** -- a session's expected cost carries one setup that is abandoned at its bound (Stage-1
  experience record "Pod setup time is a property of the draw"), priced at the setup minutes.
* **Training + evaluation** -- DMR1's training-session model (`depth_merge.proposal.train_session`, D's measured
  session, 4.83 s/step), exactly depth_residual_selection's ders_train pricing (the same geometry, recipe and chain);
  checked against depth_residual_selection's completed training (drs_train_20261205_131358: 4.86 s/step, $15.6089).
* **Memory** -- training: D's MEASURED L40S peaks (the training design); selection: ESTIMATED (the teacher in bf16,
  every surviving block's input on one sequence, one block's activations, the ends and the float64 statistics).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.depth_end_residual_selection.common import LOGS, REPO, rel, sha256_file  # noqa: E402

N_LAYERS, KEEP, ROWS = 36, 16, 79
BLOCK_MS = 16.45                    #: MEASURED (D's KL rounds; depth_margin_selection.proposal.BLOCK_MS)
DRS_SETUP_STATS_MS = 8.44           #: MEASURED (drs_select_20261205_122840's rounds, per candidate and sequence)
STATS_FACTOR = 1.25                 #: ASSUMED (eight float64 sums and the final norm instead of four sums)
DRS_JOURNAL = "~/aad-artifacts/stage1_depth_residual_selection/drs_select_20261205_122840/store/out/journals/journal_residual.json"
MEASURED_MIN = {"create_to_teacher_loaded": 6.2, "init_build": 1.0, "init_put_verified": 0.7,
                "margin_pass": 1.3, "source": "logs/stages/stage-1/depth_margin_selection/runs/"
                                              "dms_select_20261203_183219 (orchestrator markers)"}
SETUP_MIN, TRANSFER_MIN, CLOSE_MIN = 25.0, 5.0, 10.5
TEARDOWN_RESERVE = 1.00
CEILING_FACTOR = {"ders_select": 1.5, "ders_train": 1.35}     #: depth_margin_selection's and depth_residual_selection's
GIB = 2 ** 30


def ceiling(cap: float, kind: str) -> float:
    """Every attempt's ceiling: the per-session cap times the kind's factor, rounded UP to the cent."""
    return math.ceil(round(cap * CEILING_FACTOR[kind] * 100, 6)) / 100


def block_forwards(k: int) -> int:
    """Block forwards per packed sequence in a round with ``k`` surviving blocks: the capture (k) and every
    candidate's re-run of the surviving blocks after it (k (k - 1) / 2)."""
    return k + k * (k - 1) // 2


def search_minutes() -> dict:
    rounds = list(range(N_LAYERS, KEEP, -1))
    blocks = sum(block_forwards(k) for k in rounds)
    cands = sum(rounds)
    per = DRS_SETUP_STATS_MS * STATS_FACTOR
    fwd = blocks * ROWS * BLOCK_MS / 1000 / 60
    over = cands * ROWS * per / 1000 / 60
    window = sum(2 * k - 1 for k in rounds)
    return {"block_forwards_per_sequence": blocks, "candidates_scored": cands,
            "window_search_block_forwards_per_sequence": window, "ratio_to_window_search": round(blocks / window, 2),
            "first_round_minutes": round(ROWS * (block_forwards(N_LAYERS) * BLOCK_MS + N_LAYERS * per) / 6e4, 1),
            "last_round_minutes": round(ROWS * (block_forwards(KEEP + 1) * BLOCK_MS + (KEEP + 1) * per) / 6e4, 1),
            "forward_minutes": round(fwd, 1), "setup_and_statistics_minutes": round(over, 1),
            "setup_and_statistics_ms_per_candidate_sequence": round(per, 2),
            "expected_minutes": round(fwd + over, 1), "bound_minutes": round(1.5 * (fwd + over), 1),
            "window_search_measured_minutes": 28.4,
            "rule": "per sequence and round: k + k(k-1)/2 block forwards at 16.45 ms (measured) and k candidate set-ups "
                    "at 8.44 ms x 1.25 (measured x assumed); bound 1.5x"}


def select_terms() -> dict:
    from stages.depth_merge import proposal as DP
    SP, cm = DP.sob1_proposal(), DP.cost_model()
    s = search_minutes()
    parts_e = {"data_and_preflight": 2.0, "search": s["expected_minutes"], "init_build": MEASURED_MIN["init_build"],
               "init_put_and_handoff": MEASURED_MIN["init_put_verified"] + 0.5,
               "margin_diagnostic_two_passes": 2 * MEASURED_MIN["margin_pass"]}
    e = sum(parts_e.values())
    init_put_b = 4.0e9 / 2.6e6 / 60 * 1.25            #: the relay floor (2.6 MB/s) x 1.25, as depth_margin_selection
    b = 8 + 1.15 * s["bound_minutes"] + init_put_b + 2 * 2 * MEASURED_MIN["margin_pass"] + 10
    cap = SP.hard_cap(b, cm)
    rate = SP.rate(cm)
    one_session = (e + SETUP_MIN + TRANSFER_MIN + CLOSE_MIN) / 60 * rate
    abandoned = 60.0 / 60 * rate                       #: one setup abandoned at its one-hour bound
    return {"what": "the end-residual search 36 -> 16 and its init on the relay (with the preflight and the margin "
                    "diagnostic)", "search": s, "minutes_expected": {k: round(v, 1) for k, v in parts_e.items()},
            "driver_minutes_expected": round(e, 1), "driver_minutes": round(b, 1),
            "expected_usd": round(one_session + abandoned, 2),
            "expected_usd_parts": {"one_session": round(one_session, 2), "one_abandoned_draw": round(abandoned, 2)},
            "hard_cap": cap, "per_session_hard_cap_usd": cap["usd"],
            "bound_rule": "8 min load + 1.15 x 1.5 x the search + one init put at the 2.6 MB/s floor x 1.25 + twice "
                          "the margin passes + 10 min (depth_residual_selection's rule)",
            "takeover": "a takeover resumes from the last committed round (at most one round lost: about "
                        f"{s['first_round_minutes']} min at round 1, {s['last_round_minutes']} min at the last)"}


def train_terms() -> dict:
    from stages.depth_merge import proposal as DP
    from stages.depth_merge import session as SES
    t = DP.train_session(1.0, 1.0, seeds=1, sizes=SES.checkpoint_bytes(arm="depth_end_residual"))
    return {"what": "one arm: D's recipe, seed 20260726, 9,701 steps, eval-set-1 in both modes", **t,
            "check": "depth_residual_selection's completed training of the same geometry and recipe: 9,701 steps at "
                     "4.86 s/step, 843.3 min session, $15.6089 (drs_train_20261205_131358, one attempt)"}


def memory() -> dict:
    td = json.loads((REPO / "configs/stages/stage-1/depth_end_residual_selection/training_design.json").read_text())
    teacher = 4022468096 * 2 / GIB
    acts = N_LAYERS * 8192 * 2560 * 2 / GIB
    ends = 4 * 8192 * 2560 * 2 / GIB
    stats = 6 * 8192 * 2560 * 8 / GIB
    block = (8192 * 9728 * 2 * 3 + 8192 * 2560 * 2 * 6) / GIB
    return {"selection": {"basis": "ESTIMATED: the bf16 teacher, every surviving block's input on one packed sequence, "
                                   "the two ends and their final-normed values, one block's activations, six float64 "
                                   "[8192, 2560] temporaries of the statistics (a whole row's positions in one turn, "
                                   "the worst case)",
                          "teacher_gib": round(teacher, 2), "block_inputs_gib": round(acts, 2),
                          "ends_gib": round(ends, 2), "statistics_gib": round(stats, 2), "one_block_gib": round(block, 2),
                          "estimate_gib": round(teacher + acts + ends + stats + block, 1), "device_gib": 44.39,
                          "risk": "LOW: about a third of the card; no key/value cache, no gradient"},
            "training": td["training"]["memory"]["expected"]}


def proposal_doc(kind: str, terms: dict, position: dict) -> dict:
    from stages.depth_merge import proposal as DP
    cap = float(terms["per_session_hard_cap_usd"])
    block = {k: terms[k] for k in ("driver_minutes", "expected_usd", "per_session_hard_cap_usd")}
    if "unit_deadline_hours" in terms:
        block["unit_deadline_hours"] = terms["unit_deadline_hours"]
    arms = ("depth_end_residual",) if kind == "ders_train" else ()
    ceil_usd = ceiling(cap, kind)
    return {"schema": "aadistill.dmr1.proposal/v1", "study": "DERS", "status": "proposed", "kind": kind,
            "recorded_utc": position["fetched_utc"][:10],
            "design_sha256": sha256_file(REPO / "configs/stages/stage-1/depth_end_residual_selection/design.json"),
            "scope": f"depth_end_residual_selection, session kind {kind} only" + (f" ({', '.join(arms)})" if arms else ""),
            "ceiling_usd": ceil_usd, "per_session_hard_cap_usd": cap, "teardown_reserve_usd": TEARDOWN_RESERVE,
            "kinds": {kind: ({"per_arm": {a: dict(block) for a in arms}} if arms else block)},
            "gpus": {"NVIDIA L40S": 1.11}, "gpu_count_max": 1,
            "hardware": "one NVIDIA L40S, secure cloud, at most $1.11/h, container disk, no network volume",
            "usd_per_hour_all_in": round(DP.sob1_proposal().rate(DP.cost_model()), 4),
            "project_cumulative_cap_usd": position["project_cap_usd"], "position_at_proposal": position,
            "terms": terms,
            "money_rules": {"own_envelope": "its own grant; no closed grant's remainder funds anything here",
                            "cumulative": f"every attempt of the kind inside the one ceiling (x{CEILING_FACTOR[kind]} "
                                          "the per-session cap): a takeover resumes from secured work",
                            "balance": "the provider balance covers the hard cap plus the reserve at issue and launch",
                            "teardown_reserve": "$1.00 per kind, held outside the ceiling, never issued"},
            "authorizes": "nothing: a proposal; the grant is the maintainer's", "decision": "PENDING",
            "granted_by": "nobody"}


def funding_view(led: dict, need: dict, expected: float) -> dict:
    """The arm's funding from one ledger reading: what the cap leaves free of every open grant, against the authorized
    capacity with reserves and against the expected spending."""
    rem = float(led["position"]["project_remaining_usd"])
    held = float(led["held_by_open_grants_usd"])
    free = round(rem - held, 4)
    total = round(sum(v["ceiling_usd"] + v["reserve_usd"] for v in need.values()), 2)
    by_kind = {k: {"ceiling_and_reserve_usd": round(v["ceiling_usd"] + v["reserve_usd"], 2)} for k, v in need.items()}
    train_need = by_kind["ders_train"]["ceiling_and_reserve_usd"]
    room = round(free - train_need, 2)
    sel = need["ders_select"]
    sequential = {"order": "issue ders_select alone; close it (remainder void); re-read the ledger; then issue ders_train",
                  "select_fits_now": by_kind["ders_select"]["ceiling_and_reserve_usd"] <= free,
                  "train_fits_if_the_selection_spends_at_most_usd": room,
                  "selection_expected_usd": sel["expected_usd"],
                  "selection_per_session_hard_cap_usd": sel["per_session_hard_cap_usd"],
                  "selection_ceiling_usd": sel["ceiling_usd"],
                  "reading": (f"the training grant fits after the selection if the selection bills at most ${room:.2f}: "
                              f"its expected ${sel['expected_usd']:.2f} and one session at its hard cap "
                              f"${sel['per_session_hard_cap_usd']:.2f} do; a second selection attempt past "
                              f"${room:.2f} would not")}
    return {"project_remaining_usd": rem, "held_by_open_grants_usd": held, "free_usd": free,
            "authorized_capacity_and_reserves_usd": total, "gap_usd": round(max(0.0, total - free), 2),
            "fits": total <= free, "expected_actual_usd": expected,
            "expected_fits": expected <= free, "by_kind": by_kind, "both_at_once": {
                "fits": total <= free, "gap_usd": round(max(0.0, total - free), 2)},
            "sequential": sequential,
            "rule": "free = project remaining - every open grant's unspent ceiling and reserve; no cap raise, top-up or "
                    "closed grant's remainder; a gap is reported and waits for the maintainer's decision"}


def main(argv=None) -> int:
    import argparse
    from shared import study_engineering as SE
    from stages.depth_residual_selection import funding as F
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--expect-pod", action="append", default=[])
    a = ap.parse_args(argv)
    snap = SE.provider_snapshot()
    led = F.ledger(snap, running={}, recorded={}, expect_pods=tuple(a.expect_pod))
    pos = {"fetched_utc": led["read_utc"], **led["position"], "expected_pods": a.expect_pod}
    sel, tr = select_terms(), train_terms()
    need = {k: {"expected_usd": t["expected_usd"], "per_session_hard_cap_usd": t["per_session_hard_cap_usd"],
                "ceiling_usd": ceiling(t["per_session_hard_cap_usd"], k), "reserve_usd": TEARDOWN_RESERVE}
            for k, t in (("ders_select", sel), ("ders_train", tr))}
    expected = round(sel["expected_usd"] + tr["expected_usd"], 2)
    money = {"expected_actual_usd": expected,
             "expected_actual": "what the two sessions are expected to bill (one attempt each, the selection with one "
                                "abandoned draw): the spending estimate",
             "authorized_capacity_usd": round(sum(v["ceiling_usd"] for v in need.values()), 2),
             "reserves_usd": 2 * TEARDOWN_RESERVE,
             "authorized_capacity_and_reserves_usd": round(sum(v["ceiling_usd"] + v["reserve_usd"] for v in need.values()), 2),
             "authorized_capacity": "the ceilings over every attempt plus the closeout reserves: what the grants would "
                                    "hold against the project cap, never an estimate of spending",
             "per_kind": need}
    doc = {"schema": "aadistill.stage1.depth_end_residual_selection.proposal_formal/v1", "status": "PROPOSED at $0",
           "position": pos, "kinds": {"ders_select": sel, "ders_train": tr}, "memory": memory(), "money": money,
           "funding": funding_view(led, need, expected), "ledger": "plans/funding_ledger.json",
           "authorizes": "nothing"}
    print(json.dumps({"money": {k: money[k] for k in ("expected_actual_usd", "authorized_capacity_and_reserves_usd")},
                      "per_kind": need, "funding": doc["funding"]}, indent=1, default=str))
    if a.write:
        plans = LOGS / "plans"
        plans.mkdir(parents=True, exist_ok=True)
        (plans / "funding_ledger.json").write_text(json.dumps({**led, "authorizes": "nothing"}, indent=1, default=str) + "\n")
        (plans / "proposal_formal.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
        for k, t in (("ders_select", sel), ("ders_train", tr)):
            (plans / f"proposal_{k}.json").write_text(json.dumps(proposal_doc(k, t, pos), indent=1, default=str) + "\n")
        print(f"wrote {rel(plans)}/funding_ledger.json, proposal_formal.json and the two kinds' proposals")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
