#!/usr/bin/env python3
"""DMR1's money and time ($0, CPU): variant 1's two proposals for the maintainer, variants 2 and 3's estimates.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_merge/proposal.py \\
        --write | --check

* ``logs/stages/stage-1/depth_merge/plans/proposal_dmr1_merge_build.json`` and ``..._dmr1_merge_train.json``:
  variant 1's build session and its training session, each a proposal its own grant would bind (status
  ``proposed``); nothing is granted or issued.
* ``logs/stages/stage-1/depth_recurrence/plans/proposal_dmr1_loop_train.json`` (2026-11-29, variant 2 with the new
  V2-M): the kind ``dmr1_loop_train``, one session per arm (depth_loop_kept, then depth_loop_split), one unit each,
  EACH with its own engine validation; status ``proposed``, nothing granted. Priced on v1-new's MEASURED session
  (`V1NEW`: the same execution settings, one L40S) rather than SOB1's; the 2026-11-28 proposal (the superseded
  16-block V2-M) is in git history (design ``superseded_2026_11_29``).
* ``logs/stages/stage-1/depth_recurrence/plans/programme_budget.json`` (2026-11-29): the two V2 sessions in order
  against the live position: before each, the project cap's remainder and the balance on the expected and the worst
  path, and the gap each issue would meet.

Every hour figure is an estimate with its basis; ``bound`` is what a hard cap covers. The bases are measured, not
assumed: SOB1's depth session (`sob1_train_depth_only_20261122_223829`: 4.83 s / optimizer step, 805-806 min per
seed, 34.5-35.5 / 6.9-7.2 min of evaluation per seed and mode, $31.6179 all-in), RI-LM1's statistics pass and
assignments (117 s for 14 blocks; 178 s per 9,728 x 9,728 assignment on the pod's CPU) and SOB1's proposal bounds
(7.241 s / step, 3.0 h of evaluation per unit). A session's hard cap is SOB1's `proposal.hard_cap` (the runner's
pricing: setup, transfer, driver, contingency, closeout, artifact recovery, the watchdog, at the highest admitted price
plus the container disk).

**The recurrent arms' step time** is scaled on the work a step does, not assumed equal to the depth arm's: per token
the teacher runs 36 layer forwards and the student, under gradient checkpointing, about 4 forward-equivalents per
LOGICAL layer (forward, recomputation, backward 2x): 36 + 4 x 16 = 100 for the depth arm, 36 + 4 x 36 = 180 for the
loop (1.8x), applied to both the measured time and the bound; the hidden-state term adds its teacher hooks, one
relative-error pass per logical layer and its backward, estimated at 5%. Evaluation scales with the logical layers'
decode work (2.25x). Not measured on a GPU: the first four steps of the first unit measure the time and memory.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_merge import common as DC  # noqa: E402

SCHEMA = "aadistill.dmr1.proposal/v1"
GIB = 2 ** 30
#: the 2026-11-26 position this round was priced against (read live at 11:48Z; read again at issue and launch)
POSITION = {"read_utc": "2026-11-26T11:48:05Z", "committed_usd": 1086.2713, "project_cap_usd": 1161.06,
            "project_remaining_usd": 74.7887, "balance_usd": 123.7283, "pods": 0, "volumes": 0,
            "spend_per_hour": 0.0, "relay_headroom_gib": [35.24, 35.28], "dev_box_free_gib": 23}
#: the 2026-11-28 position the revised variant 2 is priced against (read live at 10:25Z; read again at issue and launch)
POSITION_V2 = {"read_utc": "2026-11-28T12:36:08Z", "committed_usd": 1114.6477, "project_cap_usd": 1161.06,
               "project_remaining_usd": 46.4123, "balance_usd": 95.3518, "pods": 0, "volumes": 0,
               "spend_per_hour": 0.0, "relay_headroom_gib": 54.219, "relay_used_gib": 33.359, "dev_box_free_gib": 6.85,
               "note": "one reading of the ledger (SE.live_position) for the cap and the balance; committed rose "
                       "$1.1346 since 10:25Z as V1 attempt 2's last billing rows posted (no resource existed)"}
#: the 2026-11-29 position variant 2 with the new V2-M is priced against (SE.live_position at 10:31:49Z, after
#: v1-new's last billing rows posted; read again at every issue and launch)
POSITION_V2B = {"read_utc": "2026-11-29T10:31:49Z", "committed_usd": 1131.7369, "project_cap_usd": 1161.06,
                "project_remaining_usd": 29.3231, "balance_usd": 78.2626, "pods": 0, "volumes": 0,
                "spend_per_hour": 0.0, "relay_headroom_gib": 41.719, "relay_used_gib": 45.854,
                "dev_box_free_gib": 4.8,
                "note": "one reading of the ledger (SE.live_position); the four DMR1-M kinds are closed (their "
                        "remainders fund nothing); no pod, no volume"}
#: the engine validation's hours (`depth_recurrence.engine_check`: two vLLM engines and two HF loads on a 2B model)
ENGINE_CHECK_HOURS = {"expected": 0.4, "bound": 1.0}
TEARDOWN_RESERVE = 1.00
#: measured bases (module docstring)
DEPTH = {"s_per_step": 4.83, "s_per_step_bound": 7.241, "steps": 9701, "eval_h_per_unit": 1.22,
         "eval_h_per_unit_bound": 3.0, "session_minutes_measured": 1708.3, "session_usd_measured": 31.6179}
LOOP_WORK = (36 + 4 * 36) / (36 + 4 * 16)          #: 1.8
LOOP_DECODE = 36 / 16                              #: 2.25
#: v1-new's MEASURED session (dmr1_split_train_20261128_184258, one L40S, expandable segments + single-tensor AdamW --
#: the settings both loop arms run under): 9,701 steps in 49,789 s of training wall time (5.13 s / step with its
#: validations and save points; 5.03 s per logged step), 31.3 + 6.7 min of evaluation (thinking, non-thinking). The
#: bound keeps SOB1's bound / measured ratio (7.241 / 4.83) and SOB1's evaluation bound at v1-new's 18 layers
V1NEW = {"s_per_step": round(49788.9 / 9701, 3), "s_per_step_bound": round(49788.9 / 9701 * 7.241 / 4.83, 3),
         "steps": 9701, "eval_h_per_unit": round((31.3 + 6.7) / 60, 3), "eval_h_per_unit_bound": round(3.0 * 18 / 16, 3),
         "run": "dmr1_split_train_20261128_184258"}
#: a recurrent arm's work and decode against v1-new's: 36 + 4 x 36 against 36 + 4 x 18; 36 against 18 logical layers
LOOP_WORK_V1NEW = (36 + 4 * 36) / (36 + 4 * 18)    #: 1.667
LOOP_DECODE_V1NEW = 36 / 18                        #: 2.0
HIDDEN_OVERHEAD = 1.05
#: V2-D's MEASURED session (dmr1_loop_train_20261129_142639, attempt 3: one L40S, the execution settings and the 36
#: logical layers V2-M runs as well), from its records:
#: * driver.status: the engine validation 14:34:23Z -> 14:39:46Z (323 s); training 14:39:55Z -> 13:08:46Z, 80,931 s
#:   for 9,701 steps (8.343 s / step with its validations and its eight save points, each save point's relay copy
#:   inside that time); evaluation 76.95 + 12.32 min (thinking, non-thinking);
#: * savepoints.json and final.json (nine relay copies): uploads at 176.2-185.4 MB/s (median 182.2), verifying
#:   downloads at 146.3-558.3 MB/s (median 520.8).
#: The bounds keep SOB1's bound / measured ratios (7.241 / 4.83 per step, 3.0 / 1.22 h of evaluation); the copies'
#: bound is the slowest measured rate x 1.25; the engine validation's bound stays the registered hour
V2D = {"run": "dmr1_loop_train_20261129_142639", "steps": 9701, "train_seconds": 80931.0,
       "s_per_step": round(80931.0 / 9701, 3), "s_per_step_bound": round(80931.0 / 9701 * 7.241 / 4.83, 3),
       "eval_minutes": {"thinking": 76.95, "non_thinking": 12.32},
       "eval_h_per_unit": round((76.95 + 12.32) / 60, 3),
       "eval_h_per_unit_bound": round((76.95 + 12.32) / 60 * 3.0 / 1.22, 3),
       "engine_validation_hours": {"expected": round(323 / 3600, 2), "bound": ENGINE_CHECK_HOURS["bound"]},
       "rates": {"up": 176.2e6, "down": 146.3e6, "up_expected": 182.2e6, "down_expected": 520.8e6, "margin": 1.25}}
#: V2-M against V2-D: the same teacher (36 layer forwards) and the same 36 logical student layers per token, so the same
#: forward-equivalents (36 + 4 x 36 each) and the same decode work; V2-M's two more blocks (2,205,713,408 against
#: 2,003,851,776 parameters) add optimizer and gradient-clip work per step that this rule does not count -- the bound's
#: margin covers it, and the first four steps measure it
LOOP_WORK_V2D = (36 + 4 * 36) / (36 + 4 * 36)      #: 1.0
LOOP_DECODE_V2D = 36 / 36                          #: 1.0
#: the position V2-M is re-priced against (SE.live_position at 18:36:26Z on 2026-11-30, after V2-D's billing rows posted;
#: read again at every issue and launch)
POSITION_V2M = {"read_utc": "2026-11-30T18:36:26Z", "committed_usd": 1159.6428, "provider_billed_usd": 1159.6268,
                "project_cap_usd": 1189.3, "project_remaining_usd": 29.6572, "balance_usd": 50.3727, "pods": 0,
                "volumes": 0, "spend_per_hour": 0.0,
                "note": "one reading of the ledger (SE.live_position) before the maintainer's 2026-11-30 decision "
                        "raised the project cap to $1,210.00; V2-D's grant arm is closed (its remainder void)"}


def sob1_proposal():
    from stages.single_operator_budget import proposal as SP
    return SP


def cost_model() -> dict:
    return json.loads((REPO / "configs/stages/stage-1/single_operator_budget/design.json").read_text())["cost_model"]


def transfers(sizes: dict, up: float = 120e6, down: float = 2.6e6, margin: float = 1.25,
              up_expected: float = 120e6, down_expected: float = 120e6) -> dict:
    """The copies a training session owes (SOB1's): the init fetch, each final's verify, the last save point's verify;
    hours bound (at ``up`` / ``down`` x ``margin``: SOB1's floors unless given), and expected (at the measured medians,
    ~120 MB/s each way unless given)."""
    h = lambda n, r: n / r / 3600 * margin  # noqa: E731
    e = lambda n: n / up_expected / 3600 + n / down_expected / 3600  # noqa: E731
    return {"init_fetch": {"bytes": sizes["init_bf16"], "hours_bound": round(h(sizes["init_bf16"], down), 3),
                           "hours_expected": round(sizes["init_bf16"] / down_expected / 3600, 3)},
            "final_copy_per_seed": {"bytes": sizes["final_fp32"],
                                    "hours_bound": round(h(sizes["final_fp32"], up) + h(sizes["final_fp32"], down), 3),
                                    "hours_expected": round(e(sizes["final_fp32"]), 3)},
            "last_save_point_copy": {"bytes": sizes["save_point"],
                                     "hours_bound": round(h(sizes["save_point"], up) + h(sizes["save_point"], down), 3),
                                     "hours_expected": round(e(sizes["save_point"]), 3)}}


def train_session(work: float, decode: float, overhead: float = 1.0, seeds: int = 2,
                  extra_hours: dict | None = None, sizes: dict | None = None, basis: dict | None = None) -> dict:
    """One arm's ``seeds`` units: training, evaluation and copies (plus ``extra_hours`` -- an engine validation --
    before them), expected and bound (driver hours), its cost and cap. ``basis``: the measured session the step and
    evaluation times scale from (SOB1's depth session, `DEPTH`, unless given); its ``rates``, when it has them, are the
    copies' measured rates (SOB1's floors otherwise)."""
    from stages.depth_merge import session as S
    SP = sob1_proposal()
    cm = cost_model()
    B = basis or DEPTH
    sizes = sizes or S.checkpoint_bytes()
    tr = transfers(sizes, **(B.get("rates") or {}))
    sps = B["s_per_step"] * work * overhead
    spb = B["s_per_step_bound"] * work * overhead
    per_seed = {"seconds_per_step_expected": round(sps, 3), "seconds_per_step_bound": round(spb, 3),
                "hours_expected": round(sps * B["steps"] / 3600, 2),
                "hours_bound": round(spb * B["steps"] / 3600, 2)}
    ev = {"expected": round(B["eval_h_per_unit"] * decode, 2), "bound": round(B["eval_h_per_unit_bound"] * decode, 2)}
    copies_e = tr["init_fetch"]["hours_expected"] + seeds * (tr["final_copy_per_seed"]["hours_expected"]
                                                             + tr["last_save_point_copy"]["hours_expected"])
    copies_b = tr["init_fetch"]["hours_bound"] + seeds * (tr["final_copy_per_seed"]["hours_bound"]
                                                          + tr["last_save_point_copy"]["hours_bound"])
    x = extra_hours or {"expected": 0.0, "bound": 0.0}
    drv_e = seeds * (per_seed["hours_expected"] + ev["expected"]) + copies_e + x["expected"]
    drv_b = seeds * (per_seed["hours_bound"] + ev["bound"]) + copies_b + x["bound"]
    rate = SP.rate(cm)
    expected = round((drv_e + (25 + 5 + 10) / 60) * rate, 2)
    cap = SP.hard_cap(drv_b * 60, cm)
    return {"units": seeds, "training_per_seed": per_seed, "post_recovery_evaluation_hours_per_unit": ev,
            "copies": tr, **({"engine_validation_hours": x} if extra_hours else {}),
            "driver_hours_expected": round(drv_e, 2), "driver_hours_bound": round(drv_b, 2),
            "driver_minutes": round(drv_b * 60, 1), "unit_deadline_hours": round(per_seed["hours_bound"], 1),
            "expected_usd": expected, "hard_cap": cap, "per_session_hard_cap_usd": cap["usd"]}


def build_session() -> dict:
    """Variant 1's build: the session, the teacher, the base check, the statistics (29 blocks, 20 pairs), 20
    assignments, the merge, the checks, save / reload, the state evaluation, diagnostics, the relay copies."""
    SP = sob1_proposal()
    cm = cost_model()
    minutes = {"session_and_contract": 3, "teacher_load_and_base_check": 3,
               "statistics_pass": round(117 / 60 * 29 / 14, 1),
               "assignments_20_x_178s": round(20 * 178 / 60, 1), "merge_9_spans_cpu_float64": 8,
               "equivalence_checks": 1, "save_reload": 2, "state_evaluation": 10, "diagnostics": 3,
               "relay_init_and_statistics_expected": 2}
    expected = sum(minutes.values())
    bound = 2 * (expected - minutes["relay_init_and_statistics_expected"]) + 4.0e9 / 2.6e6 / 60 * 1.25 + 5
    return {"minutes_expected": minutes, "driver_minutes_expected": round(expected, 1),
            "driver_minutes": round(bound, 1), "expected_usd": round((expected + 25 + 5 + 10) / 60 * SP.rate(cm), 2),
            "hard_cap": SP.hard_cap(bound, cm),
            "per_session_hard_cap_usd": SP.hard_cap(bound, cm)["usd"],
            "basis": "RI-LM1's measured statistics pass (117 s for 14 blocks) and assignments (1,420 s for 8 on the "
                     "pod's CPU), scaled to 29 blocks and 20 pairs; the bound doubles every compute step and takes the "
                     "init's verify download at the 2.6 MB/s floor x 1.25"}


def proposal(kind: str, terms: dict, *, per_arm: str | None = None, design: Path | None = None,
             recorded: str = "2026-11-26", scope: str | None = None, position: dict | None = None) -> dict:
    cap = float(terms["per_session_hard_cap_usd"])
    block = {k: terms[k] for k in ("driver_minutes", "expected_usd", "per_session_hard_cap_usd")}
    if "unit_deadline_hours" in terms:
        block["unit_deadline_hours"] = terms["unit_deadline_hours"]
    return {"schema": SCHEMA, "study": "DMR1-M", "status": "proposed", "kind": kind,
            "recorded_utc": recorded,
            "design_sha256": __import__("hashlib").sha256((design or DC.DESIGN).read_bytes()).hexdigest(),
            "scope": scope or f"DMR1 variant 1, session kind {kind} only",
            "ceiling_usd": cap, "per_session_hard_cap_usd": cap, "teardown_reserve_usd": TEARDOWN_RESERVE,
            "kinds": {kind: ({"per_arm": {per_arm: block}} if per_arm else block)},
            "gpus": {"NVIDIA L40S": 1.11}, "gpu_count_max": 1,
            "hardware": "one NVIDIA L40S, secure cloud, at most $1.11/h, 150 GB container disk, no network volume",
            "usd_per_hour_all_in": round(sob1_proposal().rate(cost_model()), 4),
            "project_cumulative_cap_usd": (position or POSITION)["project_cap_usd"],
            "position_at_proposal": position or POSITION,
            "terms": terms, "money_rules": {
                "own_envelope": "its own grant; the envelope counts only this kind's runs; SOB1's closed grants' "
                                "remainders are void and fund nothing here",
                "balance": "the provider balance must cover the hard cap plus the reserve at issue and at launch; a "
                           "top-up is not a grant", "teardown_reserve": "$1.00 held outside the ceiling, never issued"},
            "authorizes": "nothing: a proposal; the grant is the maintainer's", "decision": "PENDING", "granted_by": "nobody"}


#: v1-new's step time and decode scale on its work (module docstring's rule): 36 + 4 x 18 against 36 + 4 x 16
SPLIT_WORK = (36 + 4 * 18) / (36 + 4 * 16)          #: 1.08
SPLIT_DECODE = 18 / 16                              #: 1.125


def split_build_session() -> dict:
    """v1-new's build (`build_driver --arm depth_merge_split`): the teacher and the base check, the statistics pass
    over the separate runs' 9 blocks, 7 assignments, 2 merges, the checks, V1's init fetched from the relay, save /
    reload, the state evaluation, diagnostics, the relay copies. Scaled from RI-LM1's and V1's measured bases; the
    bound doubles every compute step and takes both relay copies (V1's init in, the new init's verify) at the floor."""
    from stages.depth_merge import session as S
    SP = sob1_proposal()
    cm = cost_model()
    sz = S.checkpoint_bytes(arm="depth_merge_split")
    v1_init = int(S.checkpoint_bytes()["init_bf16"])
    minutes = {"session_and_contract": 3, "teacher_load_and_base_check": 3,
               "statistics_pass_9_blocks": round(117 / 60 * 9 / 14, 1),
               "assignments_7_x_178s": round(7 * 178 / 60, 1), "merge_2_spans_cpu_float64": round(8 * 9 / 29, 1),
               "equivalence_checks": 1, "save_reload": 2, "state_evaluation": 10, "diagnostics": 3,
               "v1_init_fetch_expected": round(v1_init / 120e6 / 60, 1),
               "relay_init_and_statistics_expected": round(2 * int(sz["init_bf16"]) / 120e6 / 60, 1)}
    expected = sum(minutes.values())
    compute = expected - minutes["v1_init_fetch_expected"] - minutes["relay_init_and_statistics_expected"]
    bound = (2 * compute + v1_init / 2.6e6 / 60 * 1.25 + int(sz["init_bf16"]) / 2.6e6 / 60 * 1.25
             + int(sz["init_bf16"]) / 120e6 / 60 * 1.25 + 5)
    return {"minutes_expected": minutes, "driver_minutes_expected": round(expected, 1),
            "driver_minutes": round(bound, 1), "expected_usd": round((expected + 25 + 5 + 10) / 60 * SP.rate(cm), 2),
            "hard_cap": SP.hard_cap(bound, cm), "per_session_hard_cap_usd": SP.hard_cap(bound, cm)["usd"],
            "basis": "RI-LM1's statistics pass (117 s for 14 blocks) and assignments (178 s each on the pod's CPU), "
                     "V1's merge (8 min for 29 blocks); the bound doubles each compute step and takes V1's init (in) "
                     "and the new init's verify (out) at the 2.6 MB/s floor x 1.25",
            "measured_v1_build": {"usd": 1.4043, "run": "dmr1_merge_build_20261127_083526"}}


def documents() -> dict[Path, dict]:
    b = build_session()
    t = train_session(1.0, 1.0)
    sob1 = json.loads((REPO / "logs/stages/stage-1/single_operator_budget/plans/proposal_phase2.json").read_text())
    depth_terms = sob1["kinds"]["sob1_train"]["per_arm"]["depth_only"]
    t["sob1_depth_proposal_terms"] = depth_terms
    t["measured_sob1_depth_session"] = {"minutes": DEPTH["session_minutes_measured"], "usd": DEPTH["session_usd_measured"]}
    total_v1 = b["per_session_hard_cap_usd"] + t["per_session_hard_cap_usd"] + 2 * TEARDOWN_RESERVE
    return {DC.LOGS / "plans/proposal_dmr1_merge_build.json": proposal("dmr1_merge_build", b),
            DC.LOGS / "plans/proposal_dmr1_merge_train.json": {**proposal("dmr1_merge_train", t, per_arm="depth_merge"),
                                                               "variant_1_total_with_reserves_usd": round(total_v1, 2)},
            DC.RECURRENCE_LOGS / "plans/proposal_dmr1_loop_train.json": proposal_v2(),
            V2M_PROPOSAL: proposal_v2m(),
            **split_documents(),
            DC.RECURRENCE_LOGS / "plans/programme_budget.json": v2_programme_budget()}
#: depth_merge/plans/programme_budget.json (2026-11-28: v1-new's two sessions and the 16-block V2-M) is a record of
#: that day, no longer derived: v1-new is done and its V2-M superseded (its generator is in git at 7898158f)


def split_documents() -> dict[Path, dict]:
    """v1-new's two kinds: its build and its one-seed training session, each its own proposal (V1's grants are not
    reused), priced against the same 2026-11-28 position as variant 2's."""
    from stages.depth_merge import session as S
    sb = split_build_session()
    st = train_session(SPLIT_WORK, SPLIT_DECODE, seeds=1, sizes=S.checkpoint_bytes(arm="depth_merge_split"))
    st["basis"] = {"step_time": f"V1's measured 4.87 s / step (SOB1's 4.83) and the 7.241 s bound x {SPLIT_WORK:.2f} "
                                "(36 + 4 x 18 against 36 + 4 x 16 forward-equivalents): NOT measured",
                   "evaluation": f"SOB1's 1.22 h / 3.0 h per unit x {SPLIT_DECODE:.3f} (18 / 16 layers of decode)",
                   "sizes": "split.checkpoint_bytes (the 18-layer config, SOB1's 2P / 4P / 4P + 8T rule)"}
    kw = dict(design=DC.SPLIT_DESIGN, recorded="2026-11-28", position=POSITION_V2)
    return {DC.LOGS / "plans/proposal_dmr1_split_build.json":
            proposal("dmr1_split_build", sb, scope="DMR1 v1-new (depth_merge_split), its build session only", **kw),
            DC.LOGS / "plans/proposal_dmr1_split_train.json":
            proposal("dmr1_split_train", st, per_arm="depth_merge_split",
                     scope="DMR1 v1-new (depth_merge_split), its one-seed training session only", **kw)}


def v2_arm_sessions() -> dict:
    """The two V2 sessions on v1-new's measured basis (`V1NEW`), each with its own engine validation: V2-D at the
    depth arm's sizes, V2-M at v1-new's (its arm's registered checkpoint_bytes)."""
    from stages.depth_merge import session as S
    kw = dict(seeds=1, extra_hours=ENGINE_CHECK_HOURS, basis=V1NEW)
    return {"depth_loop_kept": train_session(LOOP_WORK_V1NEW, LOOP_DECODE_V1NEW, sizes=S.checkpoint_bytes(), **kw),
            "depth_loop_split": train_session(LOOP_WORK_V1NEW, LOOP_DECODE_V1NEW,
                                              sizes=S.checkpoint_bytes(arm="depth_loop_split"), **kw)}


def proposal_v2() -> dict:
    """Variant 2's kind with the new V2-M (module docstring): one session per arm, one unit each, each with its own
    engine validation; the money it needs against the 2026-11-29 position, and what that position does not cover."""
    import hashlib
    arms = v2_arm_sessions()
    kept, split = arms["depth_loop_kept"], arms["depth_loop_split"]
    blocks = {a: {k: v[k] for k in ("driver_minutes", "expected_usd", "per_session_hard_cap_usd", "unit_deadline_hours")}
              for a, v in arms.items()}
    caps = sum(v["per_session_hard_cap_usd"] for v in arms.values())
    ceiling = round(caps, 2)
    need = round(ceiling + 2 * TEARDOWN_RESERVE, 2)
    expected = round(sum(v["expected_usd"] for v in arms.values()), 2)
    pos = POSITION_V2B
    return {"schema": SCHEMA, "study": "DMR1-R", "status": "proposed", "kind": "dmr1_loop_train",
            "recorded_utc": "2026-11-29",
            "design_sha256": hashlib.sha256(DC.RECURRENCE_DESIGN.read_bytes()).hexdigest(),
            "scope": "DMR1 variant 2 as revised 2026-11-29: depth_loop_kept (V2-D, SOB1's 16 blocks) and "
                     "depth_loop_split (V2-M, v1-new's 18 blocks), seed 20260726 each, one session per arm, each "
                     "running its own engine validation before training",
            "ceiling_usd": ceiling, "teardown_reserve_usd": TEARDOWN_RESERVE,
            "per_session_hard_cap_usd": max(v["per_session_hard_cap_usd"] for v in arms.values()),
            "per_session_rule": "each session's own cap is its arm's (kinds.dmr1_loop_train.per_arm); this field is "
                                "the larger, which no single session may exceed; the ceiling is both sessions'",
            "kinds": {"dmr1_loop_train": {"per_arm": blocks}},
            "gpus": {"NVIDIA L40S": 1.11}, "gpu_count_max": 1,
            "hardware": "one NVIDIA L40S, secure cloud, at most $1.11/h, 150 GB container disk, no network volume",
            "usd_per_hour_all_in": round(sob1_proposal().rate(cost_model()), 4),
            "terms": arms, "expected_usd_total": expected, "hard_caps_total_usd": ceiling,
            "needed_with_reserves_usd": need,
            "project_cumulative_cap_usd": pos["project_cap_usd"], "position_at_proposal": pos,
            "fits_position": {
                "read_utc": pos["read_utc"],
                "both_sessions_at_their_caps_with_reserves_usd": need,
                "project_cap": {"remaining_usd": pos["project_remaining_usd"], "needed_usd": need,
                                "fits": need <= pos["project_remaining_usd"],
                                "raise_needed_usd": round(max(0.0, need - pos["project_remaining_usd"]), 2),
                                "raise_needed_per_session_alone_usd": {
                                    a: round(max(0.0, v["per_session_hard_cap_usd"] + TEARDOWN_RESERVE
                                                 - pos["project_remaining_usd"]), 2) for a, v in arms.items()}},
                "balance": {"balance_usd": pos["balance_usd"], "needed_usd": need,
                            "fits": need <= pos["balance_usd"],
                            "top_up_needed_usd": round(max(0.0, need - pos["balance_usd"]), 2),
                            "per_session_needs_usd": {a: round(v["per_session_hard_cap_usd"] + TEARDOWN_RESERVE, 2)
                                                      for a, v in arms.items()},
                            "rule": "the worst case of both sessions at their caps; each issue and launch also checks "
                                    "its own session's cap plus the reserve against the live balance"},
                "not_authorized": "no cap raise, top-up or grant is implied; the closed DMR1-M kinds' remainders "
                                  "(V1's and v1-new's) fund nothing here"},
            "basis": {"step_time": f"v1-new's MEASURED {V1NEW['s_per_step']} s / step (training wall time with its "
                                   "validations and save points, under the same execution settings) x "
                                   f"{LOOP_WORK_V1NEW:.3f} (teacher 36 + 4 x 36 student logical-layer forward-"
                                   "equivalents vs 36 + 4 x 18); the bound keeps SOB1's bound / measured ratio. NOT "
                                   "measured for a recurrent model -- the first four steps measure it",
                      "evaluation": f"v1-new's MEASURED {V1NEW['eval_h_per_unit']} h (both modes) x "
                                    f"{LOOP_DECODE_V1NEW:.1f} (36 / 18 logical layers of decode work); the bound "
                                    f"SOB1's 3.0 h at 18 layers ({V1NEW['eval_h_per_unit_bound']} h) x "
                                    f"{LOOP_DECODE_V1NEW:.1f}",
                      "engine_validation": {**ENGINE_CHECK_HOURS, "sessions": "each of the two"},
                      "sizes": "V2-D: the depth arm's (16 blocks); V2-M: arms.depth_loop_split.checkpoint_bytes "
                               "(v1-new's 18 blocks)",
                      "not_the_same_compute": "same data and optimizer steps as the single-execution controls, about "
                                              f"{LOOP_WORK_V1NEW:.2f}x v1-new's training work per token "
                                              f"({LOOP_WORK:.1f}x D's) and {LOOP_DECODE_V1NEW:.0f}x its decode work: "
                                              "reported as measured GPU time, never as matched compute"},
            "memory_gib": memory_estimates(),
            "money_rules": {
                "own_envelope": "its own grant; variant 1's and v1-new's grants (dmr1_merge_*, dmr1_split_*) are "
                                "closed and fund nothing here; SOB1's closed grants' remainders are void",
                "cumulative": "every attempt of a granted arm -- training and each retry -- is bounded cumulatively by "
                              "the kind's ceiling (the granted arms' caps); a retry's cap is at most what that ceiling "
                              "leaves after every earlier attempt's closeout. The teardown reserve is NOT taken from "
                              "the ceiling (SE.funding_problems holds the cap to it alone)",
                "teardown_reserve": "$1.00 per session, held OUTSIDE the ceiling and never issued: the project cap's "
                                    "remainder and the provider balance must each cover the session's cap PLUS the "
                                    "reserve (layer_merge_launch.reserve_problems); it is never deducted twice"},
            "superseded": {"what": "the 2026-11-28 proposal at this path (V2-D and the 16-block V2-M, "
                                   "depth_loop_merged)",
                           "record": "configs/stages/stage-1/depth_recurrence/design.json :: superseded_2026_11_29."
                                     "records.proposal (its sha256 and commit)"},
            "authorizes": "nothing: a proposal; the grant is the maintainer's", "decision": "PENDING",
            "granted_by": "nobody"}


#: V2-M's own proposal (2026-11-30), beside the two-arm one of 2026-11-29 (a record now: V2-D's grant binds its sha256)
V2M_PROPOSAL = DC.RECURRENCE_LOGS / "plans/proposal_dmr1_loop_train_depth_loop_split.json"


def v2m_session() -> dict:
    """V2-M's one session re-priced on V2-D's MEASURED one (`V2D`): the same 36 logical layers and execution settings,
    V2-M's sizes (v1-new's 18 blocks), its own engine validation; the full 9,701 steps and both evaluation modes."""
    from stages.depth_merge import session as S
    return train_session(LOOP_WORK_V2D, LOOP_DECODE_V2D, seeds=1, extra_hours=V2D["engine_validation_hours"],
                         sizes=S.checkpoint_bytes(arm="depth_loop_split"), basis=V2D)


def memory_v2m() -> dict:
    """V2-M's L40S memory, the 2026-11-29 estimate corrected by V2-D's measurement: the same rule (v1-new's measured
    peak plus the added tensors) estimated V2-D at 39.79 GiB allocated and V2-D's first four steps measured 39.48 GiB
    (step 2, forward + KD of the second micro-batch; reserved 41.71 GiB, the device's free memory down to 2.17 GiB).
    V2-M is V2-D plus the resident state (fp32 weights, gradients, AdamW's two moments) of its 201,861,632 more
    parameters, all trainable: 39.48 + 3.01 GiB. Not measured: V2-M's first four steps measure it."""
    est = memory_estimates()
    measured_d, more = 39.48, round(201861632 * (4 + 4 + 8) / GIB, 2)
    m = round(measured_d + more, 2)
    pool = est["pytorch_pool_gib"]
    return {"device_gib": est["device_gib"], "pytorch_pool_gib": pool,
            "rule": "V2-D's measured peak allocated plus V2-M's added resident state (not measured)",
            "measured_basis": {"run": V2D["run"], "peak_allocated_gib": measured_d, "peak_reserved_gib": 41.707,
                               "device_free_min_gib": 2.171, "at": "step 2, forward + KD loss of micro-batch 1",
                               "estimate_2026_11_29_gib": est["per_arm"]["depth_loop_kept"]["peak_allocated_gib"]},
            "estimate_2026_11_29": est["per_arm"]["depth_loop_split"],
            "depth_loop_split": {"peak_allocated_gib": m, "slack_to_pool_gib": round(pool - m, 2),
                                 "added_resident_gib": more},
            "risk": (f"about {m} GiB allocated at peak against about {pool} GiB PyTorch can hold: about "
                     f"{round(pool - m, 1)} GiB, where v1-new ran with 0.26 GiB of the device free at 41.39 GiB "
                     "allocated -- a HIGH out-of-memory risk. An out-of-memory error is answered by the design's "
                     "remaining protocol-neutral step (training.memory.on_oom: a smaller loss.kd_chunk in the forward "
                     "/ KD phase, recorded as a deviation); a card change only after a measured OOM survives it, as a "
                     "proposal to the maintainer")}


def proposal_v2m() -> dict:
    """V2-M's session (the 2026-11-30 decision's arm): its time and cost re-derived from V2-D's measured session with
    this module's pricing (`train_session`, SOB1's `hard_cap`), the 9,701 steps and both evaluation modes unchanged;
    replaces the 2026-11-29 proposal's depth_loop_split terms (v1-new's basis x 1.667, 47.29 h of driver bound)."""
    import hashlib
    s = v2m_session()
    old = json.loads((DC.RECURRENCE_LOGS / "plans/proposal_dmr1_loop_train.json").read_text())
    block = {k: s[k] for k in ("driver_minutes", "expected_usd", "per_session_hard_cap_usd", "unit_deadline_hours")}
    cap, pos = s["per_session_hard_cap_usd"], POSITION_V2M
    need = round(cap + TEARDOWN_RESERVE, 2)
    return {"schema": SCHEMA, "study": "DMR1-R", "status": "proposed", "kind": "dmr1_loop_train",
            "recorded_utc": "2026-11-30",
            "design_sha256": hashlib.sha256(DC.RECURRENCE_DESIGN.read_bytes()).hexdigest(),
            "scope": "DMR1 variant 2's new V2-M alone: depth_loop_split (v1-new's untrained init, 18 blocks, 36 logical "
                     "layers), seed 20260726, the full 9,701 steps and both evaluation modes, its own engine validation "
                     "first; every attempt of the arm inside one cumulative ceiling",
            "ceiling_usd": cap, "per_session_hard_cap_usd": cap, "teardown_reserve_usd": TEARDOWN_RESERVE,
            "kinds": {"dmr1_loop_train": {"per_arm": {"depth_loop_split": block}}},
            "gpus": {"NVIDIA L40S": 1.11}, "gpu_count_max": 1,
            "hardware": "one NVIDIA L40S, secure cloud, at most $1.11/h, 150 GB container disk, no network volume",
            "usd_per_hour_all_in": round(sob1_proposal().rate(cost_model()), 4),
            "terms": {"depth_loop_split": s},
            "project_cumulative_cap_usd": pos["project_cap_usd"], "position_at_proposal": pos,
            "needs_usd": {"cap_plus_reserve": need, "project_remaining_usd": pos["project_remaining_usd"],
                          "balance_usd": pos["balance_usd"],
                          "project_raise_needed_usd": round(max(0.0, need - pos["project_remaining_usd"]), 2),
                          "top_up_needed_usd": round(max(0.0, need - pos["balance_usd"]), 2)},
            "replaces": {"what": "proposal_dmr1_loop_train.json's depth_loop_split terms (2026-11-29)",
                         "terms": old["kinds"]["dmr1_loop_train"]["per_arm"]["depth_loop_split"],
                         "driver_hours_bound": old["terms"]["depth_loop_split"]["driver_hours_bound"],
                         "why": "V2-D measured the recurrent step (8.343 s against the 8.553 s v1-new's basis gave), "
                                "its evaluation (1.55 h against 1.27 h expected and 6.75 h bound) and nine relay copies "
                                "(146-558 MB/s against SOB1's 2.6 MB/s floor); that proposal stays as V2-D's grant "
                                "bound it"},
            "basis": {"step_time": f"V2-D's MEASURED {V2D['s_per_step']} s / step (80,931 s of training wall time for "
                                   "9,701 steps, validations and save points with their relay copies included) x "
                                   f"{LOOP_WORK_V2D:.1f} (teacher 36 + 4 x 36 student logical-layer forward-equivalents "
                                   "in both); the bound x 7.241 / 4.83 (SOB1's bound / measured)",
                      "evaluation": f"V2-D's MEASURED {V2D['eval_h_per_unit']} h (76.95 + 12.32 min) x "
                                    f"{LOOP_DECODE_V2D:.1f} (36 logical layers of decode work in both); the bound x "
                                    "3.0 / 1.22 (SOB1's bound / expected)",
                      "copies": "V2-M's sizes at V2-D's measured relay rates: expected at the medians (182.2 MB/s up, "
                                "520.8 MB/s down), bound at the slowest (176.2 / 146.3 MB/s) x 1.25",
                      "engine_validation": "V2-D's measured 323 s expected; the registered 1.0 h bound",
                      "training_stop": "the driver stops training at min(unit_deadline_hours, the session's hard "
                                       "deadline less a floor-rate (2.6 MB/s) copy of one save point and the final and "
                                       "the closeout reserve) (teacher_parent_initialization.train_driver."
                                       "training_deadline_s); every 1,104 steps a save point is durable on the relay "
                                       "with the two-copy rotation, so a stop leaves a resumable checkpoint",
                      "not_the_same_compute": "V2-M and V2-D both run 36 logical layers per token (2x v1-new's 18, "
                                              "2.25x D's 16): reported as measured GPU time, never as matched compute"},
            "memory_gib": memory_v2m(),
            "money_rules": {
                "own_envelope": "the arm's own grant (arm_grants.depth_loop_split in the kind's grant file): its "
                                "envelope counts depth_loop_split's runs only; V2-D's spend, its closure and its void "
                                "remainder stay V2-D's and fund nothing here",
                "cumulative": "every attempt of the arm is bounded by its ceiling: a retry's cap is at most what that "
                              "ceiling leaves after every earlier attempt's closeout",
                "teardown_reserve": "$1.00 held OUTSIDE the ceiling and never issued: the project cap's remainder and "
                                    "the provider balance must each cover the session's cap PLUS the reserve "
                                    "(layer_merge_launch.reserve_problems)"},
            "authorizes": "nothing: a proposal; the grant is the maintainer's", "decision": "PENDING",
            "granted_by": "nobody"}


def v2_programme_budget(order: tuple[str, ...] = ("depth_loop_kept", "depth_loop_split")) -> dict:
    """The two V2 sessions in ``order`` against the 2026-11-29 position: before each, the project cap's remainder and
    the balance on the expected path (every earlier session at its expected cost) and on the worst path (at its cap),
    against that session's cap plus its reserve -- the gap its issue and its launch would meet. The balance, the
    project cap and the grants stay separate; nothing is raised, topped up or granted here."""
    sess = v2_arm_sessions()
    pos = POSITION_V2B
    rows, exp_spent, cap_spent = [], 0.0, 0.0
    for name in order:
        s = sess[name]
        need = round(float(s["per_session_hard_cap_usd"]) + TEARDOWN_RESERVE, 2)
        row = {"session": name, "expected_usd": s["expected_usd"], "cap_usd": s["per_session_hard_cap_usd"],
               "reserve_usd": TEARDOWN_RESERVE, "needs_usd": need}
        for path, spent in (("expected_path", exp_spent), ("worst_path", cap_spent)):
            rem = round(float(pos["project_remaining_usd"]) - spent, 2)
            bal = round(float(pos["balance_usd"]) - spent, 2)
            row[path] = {"project_remaining_usd": rem, "project_cap_fits": need <= rem,
                         "project_raise_needed_usd": round(max(0.0, need - rem), 2),
                         "balance_usd": bal, "balance_fits": need <= bal,
                         "top_up_needed_usd": round(max(0.0, need - bal), 2)}
        rows.append(row)
        exp_spent += float(s["expected_usd"])
        cap_spent += float(s["per_session_hard_cap_usd"])
    total_caps = round(sum(float(sess[n]["per_session_hard_cap_usd"]) for n in order) + TEARDOWN_RESERVE * len(order), 2)
    return {"schema": "aadistill.dmr1.v2_programme_budget/v1", "recorded_utc": "2026-11-29", "order": list(order),
            "position": pos, "sessions": rows,
            "totals": {"expected_usd": round(sum(float(sess[n]["expected_usd"]) for n in order), 2),
                       "caps_with_reserves_usd": total_caps,
                       "project_raise_to_fund_both_at_caps_usd": round(max(0.0, total_caps
                                                                           - float(pos["project_remaining_usd"])), 2),
                       "top_up_to_fund_both_at_caps_usd": round(max(0.0, total_caps - float(pos["balance_usd"])), 2)},
            "rule": "each session is checked alone at its issue and its launch against the live position; the rows "
                    "are the two bounding paths of what the earlier session would have spent",
            "authorizes": "nothing: no cap raise, top-up or grant is implied"}


def S_bytes(k: str) -> int:
    from stages.depth_merge import session as S
    return int(S.checkpoint_bytes()[k])


def memory_estimates() -> dict:
    """L40S memory of the two loop arms from v1-new's MEASURED run under the same execution settings (expandable
    segments, single-tensor AdamW): 41.39 GiB peak allocated at 18 blocks / 18 logical layers, the device's free
    memory down to 0.257 GiB, 0.58 GiB of it outside PyTorch's pool (CUDA context, workspaces: 44.39 - 43.56 reserved
    - 0.257 free); plus what each arm changes: 18 more checkpointed block inputs ([8,192, 2,560] fp32 each) for 36
    logical layers, and for V2-D the 16 blocks' smaller resident state (fp32 weights, gradients and AdamW's two
    moments of 201,861,632 fewer parameters, all trainable). Not measured: each unit's first four steps measure it."""
    inputs = 18 * 8192 * 2560 * 4 / GIB
    base_a, outside = 41.388, round(44.394 - 43.562 - 0.257, 3)
    pool = round(44.394 - outside, 2)
    fewer = 201861632 * (4 + 4 + 8) / GIB
    arms = {"depth_loop_split": round(base_a + inputs, 2), "depth_loop_kept": round(base_a + inputs - fewer, 2)}
    return {"device_gib": 44.39, "pytorch_pool_gib": pool,
            "rule": "v1-new's measured peak allocated plus the added tensors (not measured)",
            "measured_basis": {"run": "dmr1_split_train_20261128_184258", "peak_allocated_gib": base_a,
                               "peak_reserved_gib": [43.56, 43.86], "device_free_min_gib": 0.257,
                               "outside_pytorch_gib": outside},
            "per_arm": {a: {"peak_allocated_gib": v, "slack_to_pool_gib": round(pool - v, 2)} for a, v in arms.items()},
            "added": {"checkpointed_inputs_gib": round(inputs, 2), "v2d_smaller_resident_gib": round(fewer, 2)},
            "state_probe_at_validation": round(36 * 2 * 3600 / 8 * 2560 * 2 / GIB, 3),
            "risk": ("V2-M: about 42.8 GiB allocated at peak against about 43.8 GiB PyTorch can hold -- about 1 GiB "
                     "for fragmentation, a HIGH out-of-memory risk; V2-D about 39.8 GiB, about 4 GiB. Reserved memory "
                     "is the allocator's cache, not a floor: v1-new held 2.2-2.5 GiB of it above its allocated peak. "
                     "The first four steps' memory_probe measures each arm; an out-of-memory error is answered first "
                     "by the design's remaining protocol-neutral step (a smaller kd_chunk, in the forward / KD phase), "
                     "then -- only after a measured OOM and under a decision of its own -- an 80 GB card")}


def render(doc: dict) -> str:
    return json.dumps(doc, indent=1, default=str) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    docs = documents()
    if a.check:
        bad = [str(p.relative_to(REPO)) for p, d in docs.items() if not p.is_file() or p.read_text() != render(d)]
        print("the proposals and estimates are the derivation" if not bad else f"REFUSED: {bad}")
        return 0 if not bad else 1
    for p, d in docs.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render(d))
        print(p.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
