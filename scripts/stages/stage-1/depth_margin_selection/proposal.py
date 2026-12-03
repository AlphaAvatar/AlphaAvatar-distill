"""The formal phase's budget, memory and storage proposal (estimates for review, $0; authorizes nothing).

    PYTHONPATH=src:scripts .venv/bin/python scripts/stages/stage-1/depth_margin_selection/proposal.py [--write]

Every rate is a measurement of this teacher on the L40S or of D's own sessions, named beside it:

* DEPTH forward: 16.45 ms per decoder block per 8,192-token packed sequence (no grad) and 44.6 ms per (candidate,
  sequence) for the head on D's scored rows plus the Top-200 KL -- fitted to D's eleven measured rounds (residual
  <= 2 s per round; ``sob1_phase1_20261119_194259`` depth_rounds.json). Margin scoring is priced by the same model
  scaled by this data's own sizes (`rows.materialize` and the continuation requests), with an unmeasured
  ``tree_mask_penalty`` for the dense tree mask (SDPA cannot take its flash path) and a 1.15 bound.
* Training + evaluation: D's unit (``sob1_train_depth_only_20261122_223829``): median 4.83 s/step, p95 5.31 s/step,
  9,701 steps, thinking evaluation 2,067 s, non-thinking 439 s; peak 39.39 GiB allocated, same 16-block geometry.
* Price: L40S at the grants' $1.11/h ceiling (measured actual $1.09/h) plus the 150 GB container disk.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.depth_margin_selection.common import LOGS  # noqa: E402

GPU_USD_H = 1.11
DISK_USD_H = 150 * 0.10 / 730
USD_H = GPU_USD_H + DISK_USD_H
SETUP_H = 25 / 60
BLOCK_MS = 16.45
HEAD_MS = 44.6
KL_ROWS_PER_SEQ = 231217 / 79
N_LAYERS, KEEP, SEQS = 36, 16, 79
BOUND = 1.15
TEARDOWN_RESERVE = 1.00


def round_cost_s(k: int, f_block: float, head_ms: float, objective: str) -> float:
    b = BLOCK_MS * f_block / 1000
    h = head_ms / 1000
    if objective == "real":       #: one capture forward, then each candidate's suffix and head
        per_seq = k * b + k * h + b * k * (k - 1) / 2 + h
    else:                         #: forward with checkpointed blocks, recompute, backward (~4 forwards), head fwd+bwd
        per_seq = 4 * k * b + 3 * h
    return per_seq * SEQS


def search_hours(f_block: float, head_ms: float, objective: str) -> float:
    return sum(round_cost_s(k, f_block, head_ms, objective) for k in range(N_LAYERS, KEEP, -1)) / 3600


def proposal(extended_tokens: int, non_padding: int, unique_head_rows: int, gen_new_tokens: int,
             tree_mask_penalty: float = 1.3) -> dict:
    f_block = extended_tokens / non_padding * tree_mask_penalty
    head_ms = HEAD_MS * unique_head_rows / (KL_ROWS_PER_SEQ * SEQS)
    kl_check = search_hours(1.0, HEAD_MS, "real")
    real_h, grad_h = search_hours(f_block, head_ms, "real"), search_hours(f_block, head_ms, "grad")
    gen_h = SETUP_H + 10 / 60 + gen_new_tokens / 1500 / 3600              #: vLLM load + ~1,500 tok/s aggregate
    sel_h = SETUP_H + 0.25 + real_h + grad_h + 2 * 5 / 60                  #: teacher fetch + both inits
    train_h = SETUP_H + 9701 * 4.83 / 3600 + (2067 + 439) / 3600 + 0.25
    train_bound_h = SETUP_H + 9701 * 5.31 / 3600 + 1.25 * (2067 + 439) / 3600 + 0.5

    def row(name, exp_h, bound_h, n=1, what=""):
        return {"session": name, "count": n, "expected_hours": round(exp_h, 2), "expected_usd": round(n * exp_h * USD_H, 2),
                "hard_cap_hours": round(bound_h, 2), "hard_cap_usd": round(n * bound_h * USD_H, 2),
                "teardown_reserve_usd": TEARDOWN_RESERVE * n, "what": what}
    sessions = [
        row("dms_generate", gen_h, max(2.0, BOUND * gen_h), what="the injection continuations (vLLM, nucleus_v1)"),
        row("dms_select", sel_h, BOUND * sel_h, what="both greedy searches 36 -> 16 and both initializations"),
        row("dms_train", train_h, train_bound_h, n=2, what="D's recipe, 9,701 steps, seed 20260726, then eval-set-1 "
                                                          "in both modes; one session per arm"),
    ]
    tot_exp = round(sum(s["expected_usd"] for s in sessions), 2)
    tot_cap = round(sum(s["hard_cap_usd"] + s["teardown_reserve_usd"] for s in sessions), 2)
    return {"schema": "aadistill.stage1.depth_margin_selection.proposal/v1", "status": "ESTIMATE for review",
            "price": {"gpu_usd_per_hour": GPU_USD_H, "disk_usd_per_hour": round(DISK_USD_H, 4)},
            "inputs": {"extended_tokens": extended_tokens, "non_padding_tokens": non_padding,
                       "unique_head_rows": unique_head_rows, "generated_new_tokens_expected": gen_new_tokens,
                       "block_factor": round(f_block, 3), "head_ms_per_candidate_sequence": round(head_ms, 1),
                       "tree_mask_penalty": tree_mask_penalty, "tree_mask_penalty_status": "assumed, unmeasured"},
            "model_check": {"kl_search_36_to_16_hours_by_this_model": round(kl_check, 2),
                            "recorded_kl_search_note": "the fit predicts D's 36->28 journal at 6,930 s against "
                                                       "7,032 s recorded"},
            "searches_hours": {"real": round(real_h, 2), "grad": round(grad_h, 2)},
            "sessions": sessions, "total_expected_usd": tot_exp, "total_hard_caps_with_reserves_usd": tot_cap,
            "memory_gib_estimate": {
                "select_real": "teacher 7.5 + captured block inputs (<= 36 x tokens x 2,560 x 2 B, 1.8-2.6) + head "
                               "chunk 0.6 + mask 0.2: about 11-12",
                "select_grad": "teacher 7.5 + checkpointed block inputs 1.8-2.6 + one block's activations 1.2-1.7 + "
                               "head chunks 1.2: about 13-15 (P1's sweep peaked at 14.8)",
                "train": "D's measured peak 39.39 allocated / 40.91 reserved of 44.39 (same geometry)"},
            "authorizes": "nothing"}


def main(argv=None) -> int:
    from stages.depth_margin_selection import rows as R
    a = argv if argv is not None else sys.argv[1:]
    items, specs, coef, w, summ = R.materialize(accept_adjudication=False)
    req = json.loads((LOGS / "plans/continuation_requests_summary.json").read_text())
    #: once generated, every planned turn adds about its expected continuation to the branches and head rows
    ext = summ["extended_tokens"] + req["expected_continuation_tokens"]
    head = 231217 + summ["branch_tokens"] + req["expected_continuation_tokens"]
    doc = proposal(ext, summ["packing"]["non_padding_tokens"], head, 4 * req["expected_continuation_tokens"])
    doc["materialized_now"] = summ
    print(json.dumps(doc, indent=1))
    if "--write" in a:
        (LOGS / "plans/proposal_formal.json").write_text(json.dumps(doc, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
