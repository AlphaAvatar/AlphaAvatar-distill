"""The formal phase's budget, memory and per-kind proposals for review ($0; estimates; authorizes nothing).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_margin_selection/proposal.py [--write]

Rates, each a measurement named beside it:

* **DEPTH forward** -- 16.45 ms per decoder block per 8,192-token packed sequence (no grad), fitted to D's eleven
  measured KL rounds (``sob1_phase1_20261119_194259``). It is split by FLOPs into a linear part (202 MFLOP per token
  per block: q/k/v/o and the MLP of Qwen3-4B) and an attention part (16,384 FLOP per query-key pair), so a branch
  (its own tokens, attending over its prefix) is priced by its own tokens and query-key pairs -- with a 2x penalty on
  its attention (an explicit offset-causal mask leaves SDPA's flash path) and a 128-token floor per branch per block
  (a short matrix product is not proportionally faster). None of the three is measured: the first session measures
  them.
* **Output head** -- 44.6 ms per (candidate, sequence) on D's 2,926 scored positions per sequence (same fit), scaled by
  the head positions this data scores.
* **Generation** -- 1,500 generated tokens/s aggregate for vLLM on one L40S (not measured for this teacher at this
  batch; the bound doubles it).
* **Training + evaluation** -- DMR1's training-session model (`depth_merge.proposal.train_session`, D's measured
  session: 4.83 s/step, bound 7.24 s/step, eval 1.22 h / 3.0 h bound, the relay copies), one seed, D's geometry.

The selection's branch layout depends on the generated responses: until they exist it is ESTIMATED (`estimated_layout`:
each pending response at its original response's length, diverging at its candidate point). The generation-first
order re-prices the selection from the frozen set before its grant.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stages.depth_margin_selection.common import ARM_REAL, LOGS, REPO, design, rel, sha256_file  # noqa: E402

BLOCK_MS = 16.45
HEAD_MS = 44.6
KL_HEAD_ROWS_PER_SEQ = 231217 / 79
LINEAR_FLOP_PER_TOKEN = 2 * (2560 * 4096 + 2 * 2560 * 1024 + 4096 * 2560 + 3 * 2560 * 9728)
ATTN_FLOP_PER_PAIR = 4 * 32 * 128
ROW = 8192
MASK_PENALTY = 2.0
BRANCH_FLOOR = 128
GEN_TOK_S = 1500.0
N_LAYERS, KEEP = 36, 16
SETUP_MIN, TRANSFER_MIN, CLOSE_MIN, RECOVER_MIN = 25.0, 5.0, 10.5, 10.0
TEARDOWN_RESERVE = 1.00
#: cumulative ceiling per kind over its attempts (a takeover resumes; it never repeats sealed work)
CEILING_FACTOR = {"dms_generate": 1.5, "dms_select": 1.5, "dms_train": 1.35, "dms_resample": 1.5,
                  "dms_train_real_s20260801": 1.0, "dms_mix_select": 1.5, "dms_train_mix": 1.35,
                  "dms_margin_diag": 5.00 / 3.00}
#: v1.1-mix's selection (maintainer 2026-12-08): its own kind and grant
MIX_KIND = "dms_mix_select"
#: measured, for v1.1-mix's price: the real search's last round (17 blocks, 17 candidates, prefix reuse) and V1's
#: statistics pass and alignments over the same 29 blocks (20 pairs)
MEASURED_REAL_ROUND = {"round": 19, "blocks": 17, "candidates": 17, "seconds": 396.7,
                       "source": "logs/stages/stage-1/depth_margin_selection/runs/dms_select_20261203_183219/evidence/"
                                 "journals/journal_real.json :: rounds[19].seconds"}
MEASURED_V1_BUILD = {"statistics_seconds": 211.2, "alignment_seconds": 3306.9, "pairs": 20, "blocks": 29,
                     "init_upload_seconds": 22.5, "init_verify_seconds": 12.5,
                     "source": "logs/stages/stage-1/depth_merge/runs/dmr1_merge_build_20261127_083526/evidence/"
                               "depth_merge/records/build.json :: statistics; the real-margin init's relay record "
                               "(inits/depth_margin_real/init_record.json :: relay.init) for the upload"}
#: the real-margin arm's second training seed (maintainer 2026-12-07): its own kind and grant
SEED2_KIND = "dms_train_real_s20260801"
#: v1.1-mix's single-seed recovery (maintainer 2026-12-09): its own kind and grant
MIX_TRAIN_KIND = "dms_train_mix"
MIX_TRAIN_ARM = "depth_margin_mix"
#: the margin-retention diagnostic (maintainer 2026-12-11): its own kind and grant
DIAG_KIND = "dms_margin_diag"
#: measured, for the diagnostic's price: the standalone J of a 16-layer student on an L40S (the v1.1-mix selection's
#: R-init reading, 35.8 s; its final's, 35.6 s) and the pod-side relay downloads of >1 GB of every Stage-1 session's
#: put verifications (174 distinct: median 386 MB/s; 5 below 11 MB/s, all on three pods)
MEASURED_STANDALONE_J_S = 35.8
MEASURED_RELAY_DOWNLOAD = {"median_bytes_per_s": 386e6, "n": 174, "below_11MB_s": 5, "slowest_bytes_per_s": 2.2e6,
                           "source": "logs/stages/stage-1/**/*.json :: every relay put's verify_seconds over its "
                                     "bytes (>1 GB), deduplicated by (bytes, seconds, utc); 2026-12-10"}
#: measured by rounds 1-2 of dms_generate (their reports): the worker's steady rate after vLLM's load, and that load
MEASURED_TOK_S = 1110.0            #: round 1: 1,305,416 tokens in 1,301.1 s, less the 125 s load
MEASURED_LOAD_S = 125.0            #: round 2: 12 requests (1,042 tokens) in 125.0 s -- the load itself
#: what the maintainer authorized (brief of 2026-12-03, third round): dms_generate only -- $2.06 per attempt, $3.09
#: for every attempt and both rounds together, $1.00 reserve for closeout only
AUTHORIZED = {"dms_resample": {"per_session_hard_cap_usd": 1.56, "ceiling_usd": 2.34, "teardown_reserve_usd": 1.00,
                               "decision": "maintainer brief 2026-12-03 (sixth round, review of 9a911a62): authorize "
                                           "dms_resample for the registered A+B list only (784 requests, requests "
                                           "sha256 a3382d58...); single attempt hard cap $1.56; every attempt "
                                           "together $2.34; $1.00 closeout reserve, never for generation; $3.34 in all; "
                                           "one L40S, 120 GB container disk, no network volume; project cap unchanged, "
                                           "no top-up; dms_generate stays closed, its remainder void"},
              SEED2_KIND: {"per_session_hard_cap_usd": 33.05, "ceiling_usd": 33.05, "teardown_reserve_usd": 1.00,
                           "decision": "maintainer 2026-12-07: the real-margin arm's second training seed 20260801 "
                                       "(training and both evaluation modes): single attempt hard cap $33.05; every "
                                       "attempt together $33.05; $1.00 closeout reserve; $34.05 in all; no top-up, no "
                                       "cap raise, no closed grant's remainder; nothing shortened to fit"},
              MIX_TRAIN_KIND: {"per_session_hard_cap_usd": 33.05, "ceiling_usd": 44.62, "teardown_reserve_usd": 1.00,
                               "project_cap_usd": 1350.0,
                               "decision": "maintainer 2026-12-09: v1.1-mix's single-seed recovery (seed 20260726, the "
                                           "full 9,701 steps, eval-set-1 in both modes, compared with R's seed-20260726 "
                                           "unit): single session hard cap $33.05; every attempt together $44.62 (not a "
                                           "target: about $16-18 expected); $1.00 closeout reserve; project cap $1,310 "
                                           "-> $1,350; no top-up, no further raise, no closed grant's remainder; nothing "
                                           "shortened, no evaluation dropped, the checkpoint recovery kept"},
              DIAG_KIND: {"per_session_hard_cap_usd": 3.00, "ceiling_usd": 5.00, "teardown_reserve_usd": 1.00,
                          "project_cap_usd": 1350.0,
                          "decision": "maintainer 2026-12-11: the margin-retention diagnostic (R seeds 20260726 and "
                                      "20260801 and v1.1-mix seed 20260726, recovered; the selection's frozen pairs, "
                                      "scorer and protocol): one L40S; single session hard cap $3.00; every attempt "
                                      "together $5.00; $1.00 closeout reserve; project cap stays $1,350; no top-up, no "
                                      "raise, no closed grant's remainder; no data cut, model skipped or check "
                                      "shortened to fit"},
              "dms_generate": {"per_session_hard_cap_usd": 2.06, "ceiling_usd": 3.09, "teardown_reserve_usd": 1.00,
                               "decision": "maintainer brief 2026-12-03 (third round): authorize dms_generate only; "
                                           "single attempt hard cap $2.06; cumulative cap over every attempt, round 1 "
                                           "and a necessary round 2: $3.09; $1.00 closeout reserve; total $4.09"}}


def _ms_per_flop() -> float:
    """D's 16.45 ms per block per 8,192-token causal row, over that row's linear + attention FLOPs."""
    flops = ROW * LINEAR_FLOP_PER_TOKEN + (ROW * (ROW + 1) // 2) * ATTN_FLOP_PER_PAIR
    return BLOCK_MS / flops


def block_ms(row_tokens: int, row_pairs: int, branches: list[tuple[int, int]]) -> float:
    """One block over one row and its branches ((start, n) each), in ms."""
    k = _ms_per_flop()
    t = k * (row_tokens * LINEAR_FLOP_PER_TOKEN + row_pairs * ATTN_FLOP_PER_PAIR)
    for start, n in branches:
        t += k * (max(n, BRANCH_FLOOR) * LINEAR_FLOP_PER_TOKEN
                  + MASK_PENALTY * (n * start + n * (n + 1) // 2) * ATTN_FLOP_PER_PAIR)
    return t


def estimated_layout(pairs_path: Path | None = None) -> tuple[list, dict]:
    """The rows as the formal selection would read them, every turn's pending response at an estimated length:
    a derived positive the original's length diverging at its first token, a continuation the original's tail after
    the first candidate point, a negative that waits for a derived positive like a one-token answer edit."""
    from stages.depth_margin_selection import rows as R
    from stages.depth_margin_selection.pairs import load as load_pairs
    from stages.depth_margin_selection.pairs import load_items
    raw = load_items()
    items = R.calibration_items(raw)
    rows, _pack = R.packed_rows(items)
    pairs = load_pairs(pairs_path)
    X = 0                                              #: a token that never continues the original (`!`)
    est = {}
    for it in items:
        p = json.loads(json.dumps(pairs[it["item_id"]]))
        a = p["response"]["start"]
        orig = list(it["ids"][a:])
        #: a derived response that exists (verified, or preferred by a dms_pref reading) is read as it is
        if p["positive"]["source"] == "derived" and p["positive"]["status"] not in ("verified", "preferred"):
            p["positive"] = {"source": "derived", "status": "verified", "tokens": [X] * len(orig),
                             "verdict": {"class": "correct"}}
        n = p["negative"]
        if n["status"] != "built":
            k = n["candidates"][0]["prefix_tokens"] if n.get("candidates") else max(0, len(orig) - 8)
            p["negative"] = {"status": "built", "mechanism": "estimate", "contrast": "estimate",
                             "tokens": orig[:k] + [X if (orig[k:k + 1] or [None])[0] != X else 1] + orig[k + 1:],
                             "verdict": {"class": "wrong"}}
        est[it["item_id"]] = p
    w = {i: 1.0 for i in range(len(items))}
    specs, _coef, _count = R.row_specs(items, rows, est, w)
    return specs, R.layout_stats(specs)


def search_hours(specs) -> dict:
    """Both searches' hours from the layout (module docstring's rates)."""
    per_row = []
    for sp in specs:
        L = len(sp.ids)
        br = [(b.start, len(b.tokens)) for b in sp.branches]
        head_pos = len({p for r in sp.responses for p in r.row_targets}) + sum(n for _s, n in br)
        per_row.append((block_ms(L, L * (L + 1) // 2, br), HEAD_MS * head_pos / KL_HEAD_ROWS_PER_SEQ))
    real = grad = 0.0
    for k in range(N_LAYERS, KEEP, -1):
        for b, h in per_row:
            real += (k + k * (k - 1) / 2) * b + (k + 1) * h       #: capture + every candidate's suffix; k+1 heads
            grad += 4 * k * b + 3 * h                             #: forward, recompute, backward ~ 4 forwards
    return {"real_hours": round(real / 3.6e6, 2), "grad_hours": round(grad / 3.6e6, 2),
            "kl_check_hours": round(sum((k + k * (k - 1) / 2) * BLOCK_MS + (k + 1) * HEAD_MS
                                        for k in range(N_LAYERS, KEEP, -1)) * 79 / 3.6e6, 2)}


def generation_tokens() -> dict:
    """Expected generated tokens of round 1: a resample its original response's length, a continuation its original
    tail after the candidate point (the bound: every request at its allowance)."""
    from stages.depth_margin_selection import generation as G
    from stages.depth_margin_selection.pairs import load as load_pairs
    pairs = load_pairs()
    man = json.loads(G.MANIFEST.read_text())
    rnd = man["rounds"]["1"]
    reqs = G.read(REPO / rnd["path"], rnd["sha256"])
    exp = 0
    for r in reqs:
        n = pairs[r["item_id"]]["response"]["n_tokens"]
        exp += n if r["kind"] == "positive_resample" else max(1, n - len(r["fixed_response"]) + 8)
    return {"requests": len(reqs), "expected_new_tokens": exp, "max_new_tokens": sum(r["max_tokens"] for r in reqs),
            "prompt_tokens": sum(len(r["prompt_ids"]) for r in reqs)}


def memory(stats: dict) -> dict:
    """Peak GPU memory of each session, GiB (estimates; the first session records torch's peak per round)."""
    G = 2 ** 30
    teacher = 4022468096 * 2 / G
    blk_in = ROW * 2560 * 2 * N_LAYERS / G
    kv = 2 * 8 * 128 * ROW * 2 * N_LAYERS / G
    br_in = stats["max_branch_tokens_in_a_row"] * 2560 * 2 * N_LAYERS / G
    head = 1024 * 151669 * 4 * 2 / G
    one_block = ROW * (3 * 9728 + 4 * 2560) * 2 / G * 2
    real = teacher + blk_in + br_in + 2 * kv + head + one_block / 2 + 1.0
    grad = teacher + blk_in + br_in + kv + head + one_block + 1.0
    return {"select_real_gib": round(real, 1), "select_grad_gib": round(grad, 1),
            "parts_gib": {"teacher_bf16": round(teacher, 2), "row_block_inputs_36": round(blk_in, 2),
                          "branch_block_inputs_36_worst_row": round(br_in, 2), "row_keys_values_36": round(kv, 2),
                          "head_chunk_logits_fp32_x2": round(head, 2), "one_block_activations": round(one_block, 2),
                          "workspace": 1.0},
            "rule": "per row, nothing of another row resident (no dense mask, no stacked layouts); real: the capture's "
                    "block inputs of the row and its branches + its keys/values + one candidate's suffix keys/values; "
                    "grad: checkpointed block inputs + the row's keys/values held through the backward + one block's "
                    "recompute and gradient",
            "train_gib": "D's measured peak 39.39 allocated / 40.91 reserved of 44.39 (the same geometry and chain)",
            "generate": "vLLM's own pool (gpu_memory_utilization 0.9 of 44.4 GiB), the 4B teacher in bf16"}


def kind_terms(stats: dict, hours: dict, gen: dict) -> dict:
    from stages.depth_merge import proposal as DP
    from stages.depth_merge import session as SES
    SP, cm = DP.sob1_proposal(), DP.cost_model()
    rate = SP.rate(cm)
    gen_min_e = 10 + gen["expected_new_tokens"] / GEN_TOK_S / 60
    gen_min_b = 2 * gen_min_e + 10
    sel_min_e = 8 + 60 * (hours["real_hours"] + hours["grad_hours"]) + 2 * 6
    init_put_b = 2 * 4.0e9 / 2.6e6 / 60 * 1.25
    sel_min_b = 8 + 1.15 * 60 * (hours["real_hours"] + hours["grad_hours"]) * 1.5 + init_put_b + 10
    out = {}
    for kind, e, b, what in (("dms_generate", gen_min_e, gen_min_b, "round 1: the derived positives and continuations"),
                             ("dms_select", sel_min_e, sel_min_b, "both searches 36 -> 16, both inits on the relay")):
        cap = SP.hard_cap(b, cm)
        out[kind] = {"what": what, "driver_minutes_expected": round(e, 1), "driver_minutes": round(b, 1),
                     "expected_usd": round((e + SETUP_MIN + TRANSFER_MIN + CLOSE_MIN) / 60 * rate, 2),
                     "hard_cap": cap, "per_session_hard_cap_usd": cap["usd"]}
    sizes = SES.checkpoint_bytes()
    t = DP.train_session(1.0, 1.0, seeds=1, sizes=sizes)
    out["dms_train"] = {"what": "one arm: D's recipe, seed 20260726, 9,701 steps, eval-set-1 in both modes", **t}
    return out


def SP_hard_cap(driver_minutes: float) -> dict:
    from stages.depth_merge import proposal as DP
    return DP.sob1_proposal().hard_cap(driver_minutes, DP.cost_model())


def DP_rate() -> float:
    from stages.depth_merge import proposal as DP
    return DP.sob1_proposal().rate(DP.cost_model())


def resample_terms() -> dict:
    """dms_resample's driver minutes from round 3's frozen requests (`generation.MANIFEST_V5`) and the measured rates:
    each tier-B request expected at the mean length of its turn's 16 round-1 outputs (measured), each tier-A request at
    its turn's original response length; expected = the load + tokens at the measured rate; the bound = 2 x expected
    + 10 min (round 1's rule, which held: 21.7 min against 52.7)."""
    from stages.depth_margin_selection import assemble as A
    from stages.depth_margin_selection import generation as G
    from stages.depth_margin_selection.pairs import load as load_pairs
    man = json.loads(G.MANIFEST_V5.read_text())
    rnd = man["rounds"][str(man["current_round"])]
    reqs = G.read(REPO / rnd["path"], rnd["sha256"])
    m3 = json.loads(G.MANIFEST.read_text())
    r1 = G.read(REPO / m3["rounds"]["1"]["path"], m3["rounds"]["1"]["sha256"])
    out1 = A._outs(A.R1_SHARDS, m3["rounds"]["1"]["sha256"])
    lens: dict[str, list[int]] = {}
    for q in r1:
        if q["kind"] == "positive_resample":
            lens.setdefault(q["item_id"], []).append(len(out1[q["request_id"]]))
    rows = load_pairs()
    exp = sum((sum(lens[q["item_id"]]) / len(lens[q["item_id"]])) if q["tier"] == "B"
              else rows[q["item_id"]]["response"]["n_tokens"] for q in reqs)
    e = (MEASURED_LOAD_S + exp / MEASURED_TOK_S) / 60 + 2.0       #: + the driver's teacher check and sealing
    b = 2 * e + 10
    return {"requests": len(reqs), "requests_sha256": rnd["sha256"], "expected_new_tokens": round(exp),
            "max_new_tokens": sum(q["max_tokens"] for q in reqs),
            "prompt_tokens": sum(len(q["prompt_ids"]) for q in reqs),
            "rate": {"tokens_per_second": MEASURED_TOK_S, "load_seconds": MEASURED_LOAD_S,
                     "source": "dms_generate rounds 1-2 (store/out/report.json: generated_tokens, worker_seconds)"},
            "driver_minutes_expected": round(e, 1), "driver_minutes": round(b, 1)}


def launcher_check(kind: str, driver_minutes: float, cap_usd: float, price: float | None = None) -> dict:
    """The launch's own pricing, at $0: the kind's real `launch_spec` and `session_spec`, its plan at the granted
    price, and the precheck's all-in bound (`study_engineering.all_in`) against ``cap_usd`` -- the numbers the
    session's watchdog and hard deadline will use."""
    from types import SimpleNamespace
    from shared import study_engineering as SE
    from stages.depth_margin_selection import launch as L
    from stages.single_operator_budget.proposal import MAX_PRICE
    price = float(price or MAX_PRICE)
    lspec = L.launch_spec(kind, minutes=driver_minutes)
    spec = SE.session_spec(L.STUDY, lspec, SimpleNamespace(run_id="price_check", dry_run=True), REPO)
    plan = spec.budget.plan(price_per_hour=price, authorized_usd=10 ** 6)
    b = SE.all_in(plan, price, lspec.disk_gb, cap_usd)
    return {"driver_minutes": driver_minutes, "setup_minutes": lspec.setup_minutes, "transfer_minutes": 5.0,
            "contingency_fraction": lspec.contingency_fraction, "expected_minutes": round(plan.expected_minutes, 2),
            "soft_stop_minutes": round(plan.soft_stop_minutes, 2),
            "hard_terminate_minutes": round(plan.hard_terminate_minutes, 2), "all_in": b,
            "within_cap": b["all_in_usd"] <= cap_usd,
            "note": "the watchdog kills the pod at the hard deadline: create + hard_terminate_minutes (+ its own "
                    "termination minutes); the precheck refuses a launch whose all-in bound exceeds the granted cap"}


#: the measured training sessions of the same 16-layer geometry, recipe and chain (closeout/outcome.json :: money,
#: evidence/report.json :: units.*.train_seconds): the check on the session model's price
MEASURED_TRAIN_SESSIONS = {
    "dms_train_20261204_214016": {"what": "the real-margin arm, seed 20260726 (this arm's first seed)",
                                  "datacenter": "US-TX-4", "elapsed_minutes": 848.21, "all_in_usd": 15.6994,
                                  "train_seconds": 47737.8},
    "ders_train_20261206_151957": {"what": "the end-residual arm, seed 20260726", "datacenter": "US-MO-1",
                                   "elapsed_minutes": 944.98, "all_in_usd": 17.4906, "train_seconds": 53754.1}}


def seed2_terms() -> dict:
    """The second seed's one session priced as every 16-layer training session of this chain
    (`depth_merge.proposal.train_session`: D's measured session, one seed), plus one abandoned draw (the Stage-1
    experience record "Pod setup time is a property of the draw"), checked against the measured sessions and against
    the launcher's own all-in bound at the cap (`launcher_check`)."""
    from stages.depth_merge import proposal as DP
    from stages.depth_merge import session as SES
    t = DP.train_session(1.0, 1.0, seeds=1, sizes=SES.checkpoint_bytes(arm=ARM_REAL))
    abandoned = round(60.0 / 60 * DP_rate(), 2)
    measured = {k: {**v, "seconds_per_step": round(v["train_seconds"] / 9701, 2)}
                for k, v in MEASURED_TRAIN_SESSIONS.items()}
    return {"what": "the real-margin arm, seed 20260801: D's recipe from the same untrained init, 9,701 steps, "
                    "eval-set-1 in both modes", **t,
            "expected_usd_one_session": t["expected_usd"], "one_abandoned_draw_usd": abandoned,
            "expected_usd": round(t["expected_usd"] + abandoned, 2),
            "measured_sessions": measured,
            "measured_reading": "the first seed of this arm took 848.2 min ($15.70) and the end-residual arm 945.0 min "
                                "($17.49) on other hosts: both inside the expected one session plus one abandoned "
                                "draw, far inside the hard cap",
            "launcher": launcher_check(SEED2_KIND, t["driver_minutes"], float(t["per_session_hard_cap_usd"]))}


def mix_train_terms() -> dict:
    """v1.1-mix's one recovery session priced as R's second seed (`seed2_terms`): every 16-layer training session of
    this chain (`depth_merge.proposal.train_session`, one seed) plus one abandoned draw, against the measured
    sessions and the launcher's own all-in bound at the granted cap (`launcher_check`)."""
    from stages.depth_merge import proposal as DP
    from stages.depth_merge import session as SES
    t = DP.train_session(1.0, 1.0, seeds=1, sizes=SES.checkpoint_bytes(arm=MIX_TRAIN_ARM))
    abandoned = round(60.0 / 60 * DP_rate(), 2)
    measured = {k: {**v, "seconds_per_step": round(v["train_seconds"] / 9701, 2)}
                for k, v in {**MEASURED_TRAIN_SESSIONS,
                             "dms_train_real_s20260801_20261207_095731": {
                                 "what": "the real-margin arm, seed 20260801", "datacenter": "US-MO-1",
                                 "elapsed_minutes": None, "all_in_usd": 16.6257,
                                 "train_seconds": 5.23 * 9701}}.items()}
    return {"what": "v1.1-mix, seed 20260726: R's recipe from v1.1-mix's selected untrained init, 9,701 steps, "
                    "eval-set-1 in both modes", **t,
            "expected_usd_one_session": t["expected_usd"], "one_abandoned_draw_usd": abandoned,
            "expected_usd": round(t["expected_usd"] + abandoned, 2),
            "measured_sessions": measured,
            "measured_reading": "R's two seeds took $15.70 and $16.63, the end-residual arm $17.49, each in one session "
                                "on another host: inside the expected one session plus one abandoned draw, far inside "
                                "the hard cap",
            "launcher": launcher_check(MIX_TRAIN_KIND, t["driver_minutes"], float(t["per_session_hard_cap_usd"]))}


def mix_terms() -> dict:
    """v1.1-mix's one session: J of a 16- or 17-block student from the frozen layout (`block_ms` and the head per
    row, as `search_hours`), scaled so that the same model reproduces the real search's measured round 19; every J of
    the protocol priced at 17 blocks; the statistics pass and the 19 alignments at V1's measured rates over the same 29
    blocks; R's init fetched and the new init put at the durability floor rates (the bound) or as measured (expected)."""
    from stages.depth_margin_selection import mix as MX
    from stages.depth_margin_selection import rows as R
    from stages.depth_margin_selection.driver import frozen_path
    from stages.teacher_parent_initialization import train_driver as TD
    _i, specs, _c, _w, _s = R.materialize(frozen_path(), formal=True)
    per_row = []
    for sp in specs:
        L = len(sp.ids)
        br = [(b.start, len(b.tokens)) for b in sp.branches]
        head_pos = len({p for r in sp.responses for p in r.row_targets}) + sum(n for _s2, n in br)
        per_row.append((block_ms(L, L * (L + 1) // 2, br), HEAD_MS * head_pos / KL_HEAD_ROWS_PER_SEQ))
    k = MEASURED_REAL_ROUND["blocks"]
    model_round = sum((k + k * (k - 1) / 2) * b + (k + 1) * h for b, h in per_row) / 1000
    scale = MEASURED_REAL_ROUND["seconds"] / model_round
    j17 = sum(17 * b + h for b, h in per_row) / 1000 * scale
    segs = MX.segments(MX.base()["kept_layers"])
    pairs = sum(len(s["group"]) - 1 for s in segs)
    n_j = 2 + 1 + len(segs) * 3 + 1          #: J(R) twice, the standalone R, Keep / Alpha / Delta per segment, final
    stats_s = MEASURED_V1_BUILD["statistics_seconds"] * sum(len(s["group"]) for s in segs) / MEASURED_V1_BUILD["blocks"]
    align_s = MEASURED_V1_BUILD["alignment_seconds"] / MEASURED_V1_BUILD["pairs"] * pairs
    d = TD.durability()
    init_b = 4.2e9
    fetch_bound = TD.transfer_seconds(4.01e9, d, up=False) / 60
    put_bound = TD.transfer_seconds(init_b, d) / 60
    parts_e = {"teacher_load_and_checks": 6.0, "r_init_fetch_and_base_gate": 3.0, "materialization": 1.0,
               "j_evaluations": round(n_j * j17 / 60, 1), "statistics_pass": round(stats_s / 60, 1),
               "alignments": round(align_s / 60, 1), "candidates": 8.0, "final_save_reload": 3.0,
               "init_put_and_handoff": round((MEASURED_V1_BUILD["init_upload_seconds"] + MEASURED_V1_BUILD[
                   "init_verify_seconds"]) * init_b / 4.0e9 / 60 + 3, 1)}
    e = sum(parts_e.values())
    compute = sum(v for k2, v in parts_e.items() if k2 not in ("r_init_fetch_and_base_gate", "init_put_and_handoff"))
    b = 1.5 * compute + fetch_bound + put_bound + 10
    cap = SP_hard_cap(b)
    rate = DP_rate()
    return {"what": "v1.1-mix: the J gates, the statistics and 19 alignments for R's 10 groups, Keep / Alpha / Delta "
                    "scored per segment, the final standalone check, the new init on the relay when a merge is chosen",
            "j_seconds_17_blocks": round(j17, 1), "j_evaluations": n_j, "pairs": pairs,
            "calibration": {"model_round_19_seconds": round(model_round, 1), "measured": MEASURED_REAL_ROUND,
                            "scale": round(scale, 3)},
            "measured_v1_build": MEASURED_V1_BUILD, "parts_minutes_expected": parts_e,
            "driver_minutes_expected": round(e, 1),
            "bound_rule": "1.5 x every compute part + R's init fetch and the new init's put at the durability floor "
                          "rates + 10 min",
            "transfer_bound_minutes": {"fetch": round(fetch_bound, 1), "put_and_verify": round(put_bound, 1)},
            "driver_minutes": round(b, 1),
            "expected_usd": round((e + SETUP_MIN + TRANSFER_MIN + CLOSE_MIN) / 60 * rate, 2),
            "hard_cap": cap, "per_session_hard_cap_usd": cap["usd"],
            "launcher": launcher_check(MIX_KIND, round(b, 1), float(cap["usd"]))}


def diag_terms(cap_usd: float = 3.00) -> dict:
    """The diagnostic's one session: five models fetched from the relay one after another (the design's bytes), each
    loaded, checked tensor for tensor and read twice. Expected: the median measured relay download and the measured
    standalone J. Bound: 1.5 x every compute part + every byte at 10 MB/s (below all but 5 of 174 measured downloads)
    + 10 min, and never above what the granted cap's all-in bound admits -- the driver itself stops before a model it
    cannot finish inside the billed window (``margin_diag_driver``: STOPPED_DEADLINE, the measured models secured)."""
    from stages.depth_margin_selection import margin_diag as MDG
    d = MDG.design()
    sizes = {m["key"]: sum(int(v) for v in (m["source"].get("bytes") or {}).values()) or 8_015_430_000
             for m in d["models"]}
    j_min = 2 * MEASURED_STANDALONE_J_S / 60
    parts = {"materialization": 1.0}
    for m in d["models"]:
        gib = sizes[m["key"]] / 2 ** 30
        parts[m["key"]] = {"fetch": round(sizes[m["key"]] / MEASURED_RELAY_DOWNLOAD["median_bytes_per_s"] / 60, 2),
                           "load": round(0.2 * gib, 2), "identity_check": round(0.12 * gib, 2),
                           "two_readings": round(j_min, 2)}
    e = parts["materialization"] + sum(sum(v.values()) for k, v in parts.items() if k != "materialization")
    compute = parts["materialization"] + sum(v["load"] + v["identity_check"] + v["two_readings"]
                                             for k, v in parts.items() if k != "materialization")
    floor = 10e6
    transfer = sum(sizes.values()) / floor / 60
    rule = 1.5 * compute + transfer + 10
    b = round(rule, 1)
    lc = launcher_check(DIAG_KIND, b, cap_usd)
    while not lc["within_cap"]:
        b = round(b - 1.0, 1)
        lc = launcher_check(DIAG_KIND, b, cap_usd)
    rate = DP_rate()
    return {"what": "the margin-retention diagnostic: R's init and v1.1-mix's init (reproduction gates), then R's two "
                    "recovered seeds and v1.1-mix's recovered seed, each fetched, loaded, checked and read twice",
            "bytes": sizes, "bytes_total": sum(sizes.values()),
            "measured": {"standalone_j_seconds": MEASURED_STANDALONE_J_S, "relay_download": MEASURED_RELAY_DOWNLOAD},
            "parts_minutes_expected": parts, "driver_minutes_expected": round(e, 1),
            "bound_rule": "1.5 x every compute part + every byte at 10 MB/s + 10 min, capped by the granted "
                          "session cap's all-in bound",
            "rule_minutes": round(rule, 1), "driver_minutes": b,
            "floor_covered_bytes_per_s": round(sum(sizes.values()) / max(1.0, (b - 1.5 * compute - 10) * 60)),
            "expected_usd": round((e + SETUP_MIN + TRANSFER_MIN + CLOSE_MIN) / 60 * rate, 2),
            "per_session_hard_cap_usd": cap_usd, "launcher": lc}


def proposal_doc(kind: str, terms: dict, position: dict, *, arms: tuple[str, ...] = ()) -> dict:
    from stages.depth_merge import proposal as DP
    cap = float(terms["per_session_hard_cap_usd"])
    block = {k: terms[k] for k in ("driver_minutes", "expected_usd", "per_session_hard_cap_usd")}
    if "unit_deadline_hours" in terms:
        block["unit_deadline_hours"] = terms["unit_deadline_hours"]
    n = max(1, len(arms))
    ceiling = round(cap * CEILING_FACTOR[kind] * n, 2)
    auth = AUTHORIZED.get(kind)
    if auth:
        if cap > auth["per_session_hard_cap_usd"] + 1e-9:
            raise SystemExit(f"{kind}: the priced cap ${cap} exceeds the authorized ${auth['per_session_hard_cap_usd']}")
        cap, ceiling = auth["per_session_hard_cap_usd"], auth["ceiling_usd"]
        block["per_session_hard_cap_usd"] = cap
    return {"schema": "aadistill.dmr1.proposal/v1", "study": "DMS", "status": "proposed", "kind": kind,
            "recorded_utc": position["read_utc"][:10],
            "design_sha256": sha256_file(REPO / "configs/stages/stage-1/depth_margin_selection/design.json"),
            "scope": f"depth_margin_selection, session kind {kind} only" + (f" ({', '.join(arms)})" if arms else ""),
            "ceiling_usd": ceiling, "per_session_hard_cap_usd": cap, "teardown_reserve_usd": TEARDOWN_RESERVE,
            **({"sessions": {"count": n, "per_session_hard_cap_usd": cap,
                             "hard_caps_all_sessions_usd": round(cap * n, 2),
                             "rule": f"one session per arm: ${cap:.2f} hard cap per session, ${cap * n:.2f} for the "
                                     f"{n} sessions together; ${ceiling:.2f} for every attempt of every arm "
                                     "(retries included)"}} if arms else {}),
            "kinds": {kind: ({"per_arm": {a: dict(block) for a in arms}} if arms else block)},
            "gpus": {"NVIDIA L40S": 1.11}, "gpu_count_max": 1,
            "hardware": "one NVIDIA L40S, secure cloud, at most $1.11/h, container disk, no network volume",
            "usd_per_hour_all_in": round(DP.sob1_proposal().rate(DP.cost_model()), 4),
            "project_cumulative_cap_usd": position["project_cap_usd"], "position_at_proposal": position,
            "terms": terms,
            "money_rules": {"own_envelope": "its own grant; the envelope counts only this kind's runs; no closed grant's "
                                            "remainder funds anything here",
                            "cumulative": f"every attempt of the kind inside the one ceiling (x{CEILING_FACTOR[kind]} "
                                          "the per-session cap" + (" per arm" if arms else "") + "): a takeover "
                                          "resumes from secured work, so a later attempt's cap is what earlier ones leave",
                            "balance": "the provider balance covers the hard cap plus the reserve at issue and at launch",
                            "teardown_reserve": "$1.00 per kind, held outside the ceiling, never issued"},
            **({"authorized_terms": auth} if auth else {}),
            "authorizes": "nothing: a proposal; the grant is the maintainer's", "decision": "PENDING",
            "granted_by": "nobody"}


def closed_kinds() -> dict:
    """kind -> its closure as its grant records it: ACTUAL spend, per run, and the void remainder. A closed kind is
    history, never a future estimate."""
    out = {}
    for f in sorted((LOGS / "budget/approvals").glob("*_grant.json")):
        for k, v in (json.loads(f.read_text()).get("kinds") or {}).items():
            c = v.get("closed") if isinstance(v, dict) else None
            if c:
                out[k] = {"status": "CLOSED", "actual_usd": c["spent_usd"], "by_run_usd": c["by_run_usd"],
                          "remainder": c["remainder"], "closed_utc": c["utc"], "grant": rel(f)}
    return out


def build(position: dict, pairs_path: Path | None = None) -> dict:
    specs, stats = estimated_layout(pairs_path)
    hours = search_hours(specs)
    gen = generation_tokens()
    terms = kind_terms(stats, hours, gen)
    from stages.depth_margin_selection.common import ARMS
    docs = {"dms_generate": proposal_doc("dms_generate", terms["dms_generate"], position),
            "dms_select": proposal_doc("dms_select", terms["dms_select"], position),
            "dms_train": proposal_doc("dms_train", terms["dms_train"], position, arms=ARMS)}
    from stages.depth_margin_selection import generation as G
    if G.MANIFEST_V5.is_file():
        rt = resample_terms()
        cap = SP_hard_cap(rt["driver_minutes"])
        lc = launcher_check("dms_resample", rt["driver_minutes"], cap["usd"])
        if not lc["within_cap"]:
            raise SystemExit(f"dms_resample: the launcher's all-in bound {lc['all_in']['all_in_usd']} exceeds {cap['usd']}")
        #: expected at the MEASURED session overhead (rounds 1-2: 8.0 and 7.3 min outside the worker), not the plan's
        #: 25-min setup allowance; the cap is the plan's hard deadline at the highest admitted price
        overhead = 8.0
        terms["dms_resample"] = {
            "what": "round 3: derived-positive resamples (tier A 0-15, tier B 16-47)", **rt,
            "expected_usd": round((rt["driver_minutes_expected"] + overhead) / 60 * DP_rate(), 2),
            "expected_basis": f"driver {rt['driver_minutes_expected']} min + {overhead} min measured session overhead "
                              "(rounds 1-2: create to provider-confirmed deletion, less the worker)",
            "hard_cap": cap, "per_session_hard_cap_usd": cap["usd"], "launcher_check": lc}
        docs["dms_resample"] = proposal_doc("dms_resample", terms["dms_resample"], position)
    closed = closed_kinds()
    rows = []
    for k, doc in docs.items():
        if k in closed:
            continue                     #: its actual spend is in `closed_kinds`, apart from every estimate
        n = 2 if k == "dms_train" else 1
        rows.append({"kind": k, "sessions": n, "expected_usd": round(n * terms[k]["expected_usd"], 2),
                     "hard_caps_usd": round(n * terms[k]["per_session_hard_cap_usd"], 2),
                     "ceiling_usd": doc["ceiling_usd"], "teardown_reserve_usd": TEARDOWN_RESERVE})
    tot = {"expected_usd": round(sum(r["expected_usd"] for r in rows), 2),
           "hard_caps_usd": round(sum(r["hard_caps_usd"] for r in rows), 2),
           "hard_caps_plus_reserves_usd": round(sum(r["hard_caps_usd"] + r["teardown_reserve_usd"] for r in rows), 2),
           "ceilings_plus_reserves_usd": round(sum(r["ceiling_usd"] + r["teardown_reserve_usd"] for r in rows), 2)}
    rem = position["project_remaining_usd"]
    gen_open = "dms_generate" not in closed
    summary = {"schema": "aadistill.stage1.depth_margin_selection.proposal/v3",
               "status": "ESTIMATE for review: the future sessions only; closed kinds' ACTUAL spend is listed apart",
               "position": position, "layout_estimate": stats, "search_hours_estimate": hours,
               **({"generation_estimate": gen} if gen_open else {}),
               "memory_estimate": memory(stats),
               "closed_actuals": closed,
               "future_sessions_estimate": rows, "future_totals_estimate": tot,
               "project_cap": {"remaining_usd": rem,
                               "raise_for_future_ceilings_plus_reserves_usd": round(
                                   max(0.0, tot["ceilings_plus_reserves_usd"] - rem), 2),
                               "raise_for_future_hard_caps_plus_reserves_usd": round(
                                   max(0.0, tot["hard_caps_plus_reserves_usd"] - rem), 2),
                               **({"resample_alone": {"ceiling_plus_reserve_usd": round(
                                   docs["dms_resample"]["ceiling_usd"] + TEARDOWN_RESERVE, 2),
                                   "fits_remaining": docs["dms_resample"]["ceiling_usd"] + TEARDOWN_RESERVE <= rem}}
                                  if "dms_resample" in docs and "dms_resample" not in closed else {}),
                               **({"generation_alone": {"ceiling_plus_reserve_usd": round(
                                   docs["dms_generate"]["ceiling_usd"] + TEARDOWN_RESERVE, 2),
                                   "fits_remaining": docs["dms_generate"]["ceiling_usd"] + TEARDOWN_RESERVE <= rem}}
                                  if gen_open else {}),
                               "balance_usd": position["balance_usd"]},
               "notes": {"expected_vs_caps": "expected is the running cost alone; a hard cap is the session's bound; "
                                             "reserves ($1 per kind) sit outside the ceilings",
                         "estimates": "every *_estimate field is a model (layout, search hours, memory, session "
                                      "costs), re-priced from the frozen set before any grant; closed_actuals are the "
                                      "sessions' recorded costs",
                         "not_a_request": "the future sessions need their own grants and a project-cap raise; this "
                                          "record grants and requests nothing"},
               "authorizes": "nothing"}
    return {"summary": summary, "docs": docs}


def main(argv=None) -> int:
    from shared import study_engineering as SE
    a = argv if argv is not None else sys.argv[1:]
    pos = SE.live_position(REPO)
    position = {"read_utc": pos.get("fetched_utc"), "committed_usd": pos["committed_usd"],
                "project_cap_usd": pos["project_cap_usd"], "project_remaining_usd": pos["project_remaining_usd"],
                "balance_usd": pos.get("balance_usd"), "pods": pos.get("account_pods"), "volumes": pos.get("account_volumes"),
                "spend_per_hour": pos.get("spend_per_hour"),
                "note": "one live reading of the ledger (SE.live_position) for the cap and the balance"}
    if "--write-mix" in a or "--mix" in a:
        #: v1.1-mix's selection kind alone: every other kind's proposal stays as written
        doc = proposal_doc(MIX_KIND, mix_terms(), position)
        doc["design_sha256"] = sha256_file(REPO / "configs/stages/stage-1/depth_margin_selection/mix_design.json")
        doc["scope"] = "v1.1-mix's selection only (dms_mix_select): no recovery training, no eval-set-1"
        need = round(doc["ceiling_usd"] + doc["teardown_reserve_usd"], 2)
        rem = float(position["project_remaining_usd"])
        doc["funding_at_proposal"] = {"capacity_and_reserve_usd": need, "project_remaining_usd": rem,
                                      "fits": need <= rem + 1e-9, "gap_usd": round(max(0.0, need - rem), 4),
                                      "balance_usd": position["balance_usd"],
                                      "balance_fits": need <= float(position["balance_usd"] or 0) + 1e-9}
        print(json.dumps({k: doc[k] for k in ("kind", "ceiling_usd", "per_session_hard_cap_usd",
                                               "teardown_reserve_usd", "funding_at_proposal")}
                         | {k: doc["terms"][k] for k in ("expected_usd", "driver_minutes_expected", "driver_minutes",
                                                          "parts_minutes_expected", "j_seconds_17_blocks",
                                                          "calibration", "launcher")}, indent=1, default=str))
        if "--write-mix" in a:
            (LOGS / "plans" / f"proposal_{MIX_KIND}.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
        return 0
    if "--write-diag" in a or "--diag" in a:
        #: the margin-retention diagnostic alone: every other kind's proposal stays as written
        doc = proposal_doc(DIAG_KIND, diag_terms(), position)
        doc["design_sha256"] = sha256_file(REPO / "configs/stages/stage-1/depth_margin_selection/"
                                                  "margin_diag_design.json")
        doc["scope"] = ("the margin-retention diagnostic only (dms_margin_diag): five models scored on the frozen "
                        "pairs; nothing trained, selected or uploaded, no eval-set-1 generation")
        need = round(doc["ceiling_usd"] + doc["teardown_reserve_usd"], 2)
        rem = float(position["project_remaining_usd"])
        doc["funding_at_proposal"] = {"capacity_and_reserve_usd": need, "project_remaining_usd": rem,
                                      "fits": need <= rem + 1e-9, "gap_usd": round(max(0.0, need - rem), 4),
                                      "balance_usd": position["balance_usd"],
                                      "balance_fits": need <= float(position["balance_usd"] or 0) + 1e-9}
        print(json.dumps({k: doc[k] for k in ("kind", "ceiling_usd", "per_session_hard_cap_usd",
                                               "teardown_reserve_usd", "funding_at_proposal")}
                         | {k: doc["terms"][k] for k in ("expected_usd", "driver_minutes_expected", "rule_minutes",
                                                          "driver_minutes", "floor_covered_bytes_per_s",
                                                          "launcher")}, indent=1, default=str))
        if "--write-diag" in a:
            (LOGS / "plans" / f"proposal_{DIAG_KIND}.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
        return 0
    if "--write-mix-train" in a or "--mix-train" in a:
        #: v1.1-mix's recovery kind alone: every other kind's proposal stays as written
        doc = proposal_doc(MIX_TRAIN_KIND, mix_train_terms(), position, arms=(MIX_TRAIN_ARM,))
        doc["design_sha256"] = sha256_file(REPO / "configs/stages/stage-1/depth_margin_selection/"
                                                  "training_design_mix.json")
        doc["scope"] = ("v1.1-mix's single-seed recovery only (dms_train_mix, depth_margin_mix, seed 20260726): "
                        "training and eval-set-1 in both modes")
        new_cap = float(AUTHORIZED[MIX_TRAIN_KIND]["project_cap_usd"])
        need = round(doc["ceiling_usd"] + doc["teardown_reserve_usd"], 2)
        rem = round(new_cap - float(position["committed_usd"]), 4)
        doc["funding_at_proposal"] = {"capacity_and_reserve_usd": need, "project_cap_usd": new_cap,
                                      "project_cap_before_usd": position["project_cap_usd"],
                                      "project_remaining_usd_at_new_cap": rem,
                                      "fits": need <= rem + 1e-9, "gap_usd": round(max(0.0, need - rem), 4),
                                      "balance_usd": position["balance_usd"],
                                      "balance_fits": need <= float(position["balance_usd"] or 0) + 1e-9}
        print(json.dumps({k: doc[k] for k in ("kind", "ceiling_usd", "per_session_hard_cap_usd",
                                               "teardown_reserve_usd", "funding_at_proposal")}
                         | {"expected_usd": doc["terms"]["expected_usd"],
                            "launcher": doc["terms"]["launcher"]}, indent=1, default=str))
        if "--write-mix-train" in a:
            (LOGS / "plans" / f"proposal_{MIX_TRAIN_KIND}.json").write_text(json.dumps(doc, indent=1, default=str)
                                                                            + "\n")
        return 0
    if "--write-seed2" in a or "--seed2" in a:
        #: the second seed's kind alone: every other kind's proposal stays as written
        doc = proposal_doc(SEED2_KIND, seed2_terms(), position, arms=(ARM_REAL,))
        need = round(doc["ceiling_usd"] + doc["teardown_reserve_usd"], 2)
        rem = float(position["project_remaining_usd"])
        doc["funding_at_proposal"] = {"capacity_and_reserve_usd": need, "project_remaining_usd": rem,
                                      "fits": need <= rem + 1e-9, "gap_usd": round(max(0.0, need - rem), 4),
                                      "balance_usd": position["balance_usd"],
                                      "balance_fits": need <= float(position["balance_usd"] or 0) + 1e-9}
        print(json.dumps({k: doc[k] for k in ("kind", "ceiling_usd", "per_session_hard_cap_usd",
                                               "teardown_reserve_usd", "funding_at_proposal")}
                         | {"expected_usd": doc["terms"]["expected_usd"],
                            "launcher": doc["terms"]["launcher"]}, indent=1, default=str))
        if "--write-seed2" in a:
            (LOGS / "plans" / f"proposal_{SEED2_KIND}.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
        return 0
    pp = next((Path(x.split("=", 1)[1]) for x in a if x.startswith("--pairs=")), None)
    out = build(position, pp)
    out["summary"]["layout_source"] = str(pp) if pp else "pairs_v3 (every pending response estimated)"
    print(json.dumps(out["summary"], indent=1, default=str))
    if "--write-resample" in a and "dms_resample" in out["docs"]:
        #: the round-3 proposal alone: a request for review, never a grant; every other kind's file stays as written
        (LOGS / "plans/proposal_dms_resample.json").write_text(json.dumps(out["docs"]["dms_resample"], indent=1,
                                                                          default=str) + "\n")
    if "--write-future" in a and pp is not None:
        #: the sessions still ahead (selection, training) re-priced from this pair set's actual layout; the granted
        #: and closed kinds' proposals stay as written
        for k in ("dms_select", "dms_train"):
            (LOGS / "plans" / f"proposal_{k}.json").write_text(json.dumps(out["docs"][k], indent=1, default=str) + "\n")
    if "--write" in a and pp is not None:
        #: a re-pricing from generated data: its own record; the kind proposals (one of them granted) stay as written
        (LOGS / "plans/proposal_after_generation.json").write_text(json.dumps(out["summary"], indent=1, default=str)
                                                                    + "\n")
    elif "--write" in a:
        (LOGS / "plans").mkdir(parents=True, exist_ok=True)
        (LOGS / "plans/proposal_formal.json").write_text(json.dumps(out["summary"], indent=1, default=str) + "\n")
        for k, doc in out["docs"].items():
            (LOGS / "plans" / f"proposal_{k}.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
