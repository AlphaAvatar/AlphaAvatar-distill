"""The residual arm's budget, memory and per-kind proposals for review ($0; estimates; authorizes nothing).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_residual_selection/proposal.py \\
        [--write] [--expect-pod <id>]

Rates, each named with where it comes from:

* **Block forward** -- 16.45 ms per decoder block per 8,192-token packed sequence (no grad, bf16, L40S), MEASURED: the
  fit to D's eleven KL rounds (depth_margin_selection.proposal.BLOCK_MS). A residual round over ``n`` surviving blocks
  runs, per packed sequence, one forward of the current student (``n`` blocks) and one replayed block per candidate
  whose window has a block after it (``n - 1``): ``2n - 1`` block forwards.
* **Replay overhead and statistics** -- 2 ms per replay (the forward's embedding, mask and rotary set-up, the hooks)
  and 3 ms per candidate and sequence for the float64 statistics: ASSUMED, not measured (the first session measures
  them: the journal records every round's seconds).
* **Session parts** -- MEASURED in depth_margin_selection's selection session (dms_select_20261203_183219): create to
  teacher loaded 6.2 min, one init built 1.0 min, put and verified 0.7 min, the response preference margin over every
  row and branch 1.3 min per pass.
* **Training + evaluation** -- DMR1's training-session model (`depth_merge.proposal.train_session`, D's measured
  session, 4.83 s/step), exactly depth_margin_selection's dms_train pricing (the same geometry, recipe and chain);
  checked against the gradient arm's live session (4.80 s/step over its first 7,000 steps).
* **Memory** -- training: D's MEASURED L40S peaks (the training design); selection: ESTIMATED (the teacher in bf16, every
  surviving block's input on one sequence, one block's activations, the float64 statistics).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.depth_residual_selection.common import LOGS, REPO, rel, sha256_file  # noqa: E402

N_LAYERS, KEEP, ROWS = 36, 16, 79
BLOCK_MS = 16.45                    #: MEASURED (D's KL rounds; depth_margin_selection.proposal.BLOCK_MS)
REPLAY_OVERHEAD_MS = 2.0            #: ASSUMED
STATS_MS = 3.0                      #: ASSUMED
MEASURED_MIN = {"create_to_teacher_loaded": 6.2, "init_build": 1.0, "init_put_verified": 0.7,
                "margin_pass": 1.3, "source": "logs/stages/stage-1/depth_margin_selection/runs/"
                                              "dms_select_20261203_183219 (orchestrator markers)"}
SETUP_MIN, TRANSFER_MIN, CLOSE_MIN = 25.0, 5.0, 10.5
TEARDOWN_RESERVE = 1.00
CEILING_FACTOR = {"drs_select": 1.5, "drs_train": 1.35}       #: depth_margin_selection's factors
GIB = 2 ** 30


def search_minutes() -> dict:
    blocks = sum(2 * n - 1 for n in range(N_LAYERS, KEEP, -1))
    replays = sum(n for n in range(N_LAYERS, KEEP, -1))
    fwd = blocks * ROWS * BLOCK_MS / 1000 / 60
    over = replays * ROWS * (REPLAY_OVERHEAD_MS + STATS_MS) / 1000 / 60
    return {"block_forwards_per_sequence": blocks, "candidates_scored": replays,
            "forward_minutes": round(fwd, 1), "overhead_minutes_assumed": round(over, 1),
            "expected_minutes": round(fwd + over, 1), "bound_minutes": round(1.5 * (fwd + over), 1)}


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
    return {"what": "the residual search 36 -> 16 and its init on the relay (with the preflight and the margin "
                    "diagnostic)", "search": s, "minutes_expected": {k: round(v, 1) for k, v in parts_e.items()},
            "driver_minutes_expected": round(e, 1), "driver_minutes": round(b, 1),
            "expected_usd": round((e + SETUP_MIN + TRANSFER_MIN + CLOSE_MIN) / 60 * SP.rate(cm), 2),
            "hard_cap": cap, "per_session_hard_cap_usd": cap["usd"],
            "bound_rule": "8 min load + 1.15 x 1.5 x the search + one init put at the 2.6 MB/s floor x 1.25 + twice "
                          "the margin passes + 10 min"}


def train_terms() -> dict:
    from stages.depth_merge import proposal as DP
    from stages.depth_merge import session as SES
    t = DP.train_session(1.0, 1.0, seeds=1, sizes=SES.checkpoint_bytes(arm="depth_residual"))
    return {"what": "one arm: D's recipe, seed 20260726, 9,701 steps, eval-set-1 in both modes", **t}


def memory() -> dict:
    td = json.loads((REPO / "configs/stages/stage-1/depth_residual_selection/training_design.json").read_text())
    teacher = 4022468096 * 2 / GIB
    acts = N_LAYERS * 8192 * 2560 * 2 / GIB
    stats = 8 * 8192 * 2560 * 8 / GIB
    block = (8192 * 9728 * 2 * 3 + 8192 * 2560 * 2 * 6) / GIB
    return {"selection": {"basis": "ESTIMATED: the bf16 teacher, every surviving block's input on one packed sequence, "
                                   "one block's activations, eight float64 [8192, 2560] temporaries of the statistics",
                          "teacher_gib": round(teacher, 2), "block_inputs_gib": round(acts, 2),
                          "statistics_gib": round(stats, 2), "one_block_gib": round(block, 2),
                          "estimate_gib": round(teacher + acts + stats + block, 1), "device_gib": 44.39,
                          "risk": "LOW: a third of the card; the margin diagnostic is depth_margin_selection's scorer, "
                                  "which ran on this card"},
            "training": td["training"]["memory"]["expected"]}


def proposal_doc(kind: str, terms: dict, position: dict) -> dict:
    from stages.depth_merge import proposal as DP
    cap = float(terms["per_session_hard_cap_usd"])
    block = {k: terms[k] for k in ("driver_minutes", "expected_usd", "per_session_hard_cap_usd")}
    if "unit_deadline_hours" in terms:
        block["unit_deadline_hours"] = terms["unit_deadline_hours"]
    arms = ("depth_residual",) if kind == "drs_train" else ()
    ceiling = round(cap * CEILING_FACTOR[kind], 2)
    return {"schema": "aadistill.dmr1.proposal/v1", "study": "DRS", "status": "proposed", "kind": kind,
            "recorded_utc": position["fetched_utc"][:10],
            "design_sha256": sha256_file(REPO / "configs/stages/stage-1/depth_residual_selection/design.json"),
            "scope": f"depth_residual_selection, session kind {kind} only" + (f" ({', '.join(arms)})" if arms else ""),
            "ceiling_usd": ceiling, "per_session_hard_cap_usd": cap, "teardown_reserve_usd": TEARDOWN_RESERVE,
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


def _closed(o) -> bool:
    """A closure anywhere in a grant document: its own or a kind's ``closed`` / ``closure``, or a closed status."""
    if isinstance(o, dict):
        for k, v in o.items():
            if k in ("closed", "closure", "closed_utc") and v:
                return True
            if k == "status" and isinstance(v, str) and v.lower() in ("closed", "superseded", "void", "retired"):
                return True
            if _closed(v):
                return True
    elif isinstance(o, list):
        return any(_closed(x) for x in o)
    return False


def open_grants(root: Path = REPO) -> list[dict]:
    """Every granted kind of the project's experiments whose grant records no closure, with its ceiling."""
    out = []
    for p in sorted((root / "logs/stages").glob("stage-*/*/budget/approvals/*_grant.json")):
        g = json.loads(p.read_text())
        if g.get("status") != "granted" or _closed(g):
            continue
        out.append({"grant": str(p.relative_to(root)), "kind": g.get("kind") or p.stem.replace("_grant", ""),
                    "ceiling_usd": float(g.get("ceiling_usd") or sum(
                        float(v.get("ceiling_usd") or 0) for v in (g.get("kinds") or {}).values())),
                    "teardown_reserve_usd": float(g.get("teardown_reserve_usd") or 0.0)})
    return out


def funding(position: dict, sel: dict, tr: dict, spent: dict, active: tuple[str, ...], dms_to_go: float) -> dict:
    """What the residual arm needs against what the project cap leaves NOW (every open grant's unspent ceiling and
    reserve held) and after depth_margin_selection's sessions end and its grants close (their remainders void)."""
    need = {"drs_select": round(sel["per_session_hard_cap_usd"] * CEILING_FACTOR["drs_select"], 2),
            "drs_train": round(tr["per_session_hard_cap_usd"] * CEILING_FACTOR["drs_train"], 2)}
    total = round(sum(need.values()) + 2 * TEARDOWN_RESERVE, 2)
    rows = []
    for g in open_grants():
        s = float(spent.get(g["kind"], 0.0))
        rows.append({**g, "spent_usd": s, "unspent_ceiling_usd": round(g["ceiling_usd"] - s, 2),
                     "state": "in use (depth_margin_selection)" if g["kind"] in active else
                              "no closure recorded (its experiment's sessions are over): a bookkeeping closure owed"})
    held = lambda rs: round(sum(r["unspent_ceiling_usd"] + r["teardown_reserve_usd"] for r in rs), 2)  # noqa: E731
    rem = float(position["project_remaining_usd"])
    act = [r for r in rows if r["kind"] in active]
    stale = [r for r in rows if r["kind"] not in active]
    after = round(rem - dms_to_go, 2)
    view = lambda free: {"free_usd": free, "fits": total <= free, "gap_usd": round(max(0.0, total - free), 2)}  # noqa: E731
    return {"need": {**need, "teardown_reserves": 2 * TEARDOWN_RESERVE, "total_ceilings_and_reserves": total,
                     "hard_caps": {"drs_select": sel["per_session_hard_cap_usd"],
                                   "drs_train": tr["per_session_hard_cap_usd"]},
                     "expected": {"drs_select": sel["expected_usd"], "drs_train": tr["expected_usd"]}},
            "open_grants": rows,
            "now": {"project_remaining_usd": rem, "held_by_depth_margin_selection_usd": held(act),
                    "held_by_grants_without_closure_usd": held(stale),
                    "counting_every_open_grant": view(round(rem - held(rows), 2)),
                    "counting_depth_margin_selection_only": view(round(rem - held(act), 2))},
            "after_depth_margin_selection": {
                "assumes": f"its remaining sessions bill their expected ${dms_to_go:.2f} and its grants close "
                           "(remainders void); a projection, not a ledger reading",
                "project_remaining_usd": after,
                "counting_grants_without_closure": view(round(after - held(stale), 2)),
                "not_counting_them": view(after)},
            "balance": {"balance_usd": position["balance_usd"],
                        "covers_largest_cap_plus_reserve": float(position["balance_usd"]) >=
                        tr["per_session_hard_cap_usd"] + TEARDOWN_RESERVE},
            "rule": "a new grant is funded only by what the project cap leaves after every open grant's unspent "
                    "ceiling and reserve; a closed grant's remainder is void and funds nothing; no top-up is assumed"}


def main(argv=None) -> int:
    import argparse
    from pathlib import Path as P
    from shared import project_position as PP
    from shared import study_engineering as SE
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--expect-pod", action="append", default=[])
    ap.add_argument("--spent", action="append", default=[], help="kind=usd already billed against an open grant")
    ap.add_argument("--active", action="append", default=["dms_select", "dms_train"])
    ap.add_argument("--dms-to-go", type=float, default=0.0, help="what depth_margin_selection's sessions still bill")
    a = ap.parse_args(argv)
    snap = SE.provider_snapshot()
    full = PP.position(P(REPO), snapshot=snap, expect_pods=tuple(a.expect_pod))
    keep = ("fetched_utc", "provider_billed_usd", "committed_usd", "project_cap_usd", "project_remaining_usd",
            "balance_usd", "spend_per_hour")
    pos = {k: full.get(k) for k in keep} | {"expected_pods": a.expect_pod}
    sel, tr = select_terms(), train_terms()
    spent = {x.split("=")[0]: float(x.split("=")[1]) for x in a.spent}
    doc = {"schema": "aadistill.stage1.depth_residual_selection.proposal_formal/v1", "status": "PROPOSED at $0",
           "position": pos, "kinds": {"drs_select": sel, "drs_train": tr}, "memory": memory(),
           "funding": funding(pos, sel, tr, spent, tuple(a.active), a.dms_to_go), "authorizes": "nothing"}
    print(json.dumps({"select": {k: sel[k] for k in ("driver_minutes_expected", "driver_minutes", "expected_usd",
                                                     "per_session_hard_cap_usd")},
                      "train": {k: tr[k] for k in ("driver_hours_expected", "driver_hours_bound", "expected_usd",
                                                   "per_session_hard_cap_usd")},
                      "funding": {k: doc["funding"][k] for k in ("need", "now", "after_depth_margin_selection")}},
                     indent=1, default=str))
    if a.write:
        plans = LOGS / "plans"
        plans.mkdir(parents=True, exist_ok=True)
        (plans / "proposal_formal.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
        for k, t in (("drs_select", sel), ("drs_train", tr)):
            (plans / f"proposal_{k}.json").write_text(json.dumps(proposal_doc(k, t, pos), indent=1, default=str) + "\n")
        print(f"wrote {rel(plans)}/proposal_formal.json and the two kinds' proposals")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
