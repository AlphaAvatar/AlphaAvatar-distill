#!/usr/bin/env python3
"""MOI round 2's chain records ($0, dev box): each candidate's training design, its init record's legality, its
coefficient's standing and its expected training plan -- read by the same chain round 1 used (`depth_merge.plan`,
`depth_merge.common.ARMS`, `inits`, `coefficients`), never a second framework.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/round2.py {write | check}

* **Designs** (``configs/.../round2/design_<arm>.json``): the robust MOS recipe's design (``robust_recipe_design.json``,
  pinned by sha256) with ONLY the round's keys replaced: the arm (its structure, its start and init record, its
  execution, its module-output config), the coefficient record (the candidate's own, UNDETERMINED until frozen), the
  finals / relay roots, run names, kind, engine validation (D24 only), the baseline (none) and the analysis (round 2's
  three pairs). The teacher, lineage, data, packing, KD mask, optimizer, schedule, precision and evaluation protocol
  are verbatim.
* **Expected plans** (``logs/.../plans/round2/expected/training_plan_<arm>.json``): `depth_merge.plan.derive(...,
  expected=True)`: the initialization's identity, ``loss.module_output.weight`` and ``excluded_terms`` null (the
  trainer refuses a null weight). The FORMAL plan is the one the launcher reads (``plans/training_plan_<arm>.json``,
  `depth_merge.plan.out_path`), derived only after the init is adopted and the candidate's exclusion and coefficient
  are frozen (`coefficient_problems`).
* **Init records** (`record_problems`): built from the registered START (FAA's untrained Q24 init, re-hashed on the pod)
  by one slicing step; the gates compare the built tensors with direct slices of the ORIGINAL teacher at the final
  teacher-coordinate selection, the start's tensors with the teacher at the start's selection, and the built tensors
  with the start at the start-coordinate selection -- each bit for bit (`r2_prep_driver.gates`).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402
from stages.multi_operator_initialization import round2_structure as R2S  # noqa: E402
from stages.multi_operator_initialization import rounds as R  # noqa: E402

SCHEMA = "aadistill.stage1.multi_operator_initialization.design/v1"
COEFFICIENT_SCHEMA = "aadistill.stage1.multi_operator_initialization.round2_coefficient/v1"
#: the experiment's init-record schema (round 1's: `shared.training.initialization_provenance.INIT_RECORD_SCHEMAS`
#: accepts it as a record that binds its checkpoint itself); round 2's content is checked by arm (`record_problems`)
INIT_SCHEMA = "aadistill.stage1.multi_operator_initialization.init_record/v1"
GATES = ("attention_equals_teacher_slices", "ffn_neurons_equal_teacher_slices", "outside_blocks_equal_teacher",
         "start_equals_teacher_slices", "built_equals_start_slices")
EXECUTION_KEYS = ("layer_to_block", "root_layer_of_layer", "n_logical_layers", "n_parameter_blocks")
DECISION = ("maintainer briefs of 2026-12-30 (UTC), the sixth MOI brief and its supplement: round 2 = three ~1.66B "
            "candidates (W24, W16, D24) from the sealed untrained Q24 init, one seed 20260726, prepared at $0 and "
            "stopped at READY_FOR_REVIEW; the ~1B proposal of d679bcef superseded")
KINDS = R.ROUND2.kinds
#: round 2's wording of its designs (kept byte for byte: its designs are committed records); a later round registers
#: its own in ``round<n>.json :: design_texts``
TEXTS_ROUND2 = {
    "start_short": "the untrained Q24 init",
    "start_desc": "FAA's untrained Q24 init",
    "prepared_status": "MOI round 2: PREPARED at $0 (READY_FOR_REVIEW), nothing granted, issued, built, calibrated or "
                       "trained",
    "frozen_status": "MOI round 2: the candidate's init adopted and its exclusion and coefficient frozen at $0 after the "
                     "moi_r2_prep session; the formal training READY_FOR_REVIEW, nothing of it granted or trained",
    "baseline_rule": "round 2 compares its own three candidates (round2.json :: comparisons); the ~2B models are "
                     "descriptive references only, never a comparator or a starting point",
    "independence": "its own unit run name, relay prefix root, finals record, evidence and closeouts; no round-1 "
                    "checkpoint is a resume source",
    "registered_before": "any round-2 initialization is built, calibrated, trained or evaluated (2026-12-30 UTC)",
    "decision": DECISION}


def texts(rnd: R.Round, root: Path = C.REPO) -> dict:
    """The round's design wording: round 2's `TEXTS_ROUND2`, a later round's ``design_texts`` (every key required)."""
    if rnd.n == 2:
        return TEXTS_ROUND2
    t = R2S.round2(root, rnd).get("design_texts") or {}
    miss = sorted(set(TEXTS_ROUND2) - set(t))
    if miss:
        raise C.MOIError(f"round{rnd.n}.json :: design_texts lacks {miss}")
    return t


def cli(rnd: R.Round) -> str:
    """How the round's chain is invoked (round 2: the bare script, a later round with ``--round``)."""
    return "round2.py" if rnd.n == 2 else f"round2.py --round {rnd.n}"


# ---- paths ---------------------------------------------------------------------------------------------------------

def structure(root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> dict:
    return C.read_json(Path(root) / C.rel(R2S.structure_path(rnd)))


def arms(root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> dict[str, dict]:
    """arm name -> its structure record entry (with its key)."""
    return {a["arm"]: a for a in structure(root, rnd)["arms"].values()}


def arm_entry(arm: str, root: Path = C.REPO) -> dict:
    """``arm``'s structure record entry, in the structure of the round its name names."""
    return arms(root, R.of_arm(arm))[arm]


def arm_names(root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> list[str]:
    """The candidates' arm names in the round's registered order (W24, W16, D24)."""
    st = structure(root, rnd)
    return [st["arms"][k]["arm"] for k in R2S.keys(root, rnd)]


def key_of(root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> dict[str, str]:
    """registered key (w24 / w16 / d24) -> arm name."""
    st = structure(root, rnd)
    return {k: st["arms"][k]["arm"] for k in R2S.keys(root, rnd)}


def is_arm(arm: str, root: Path = C.REPO) -> bool:
    """``arm`` is a candidate of a numbered round whose structure record exists (round 2's or a later one's)."""
    try:
        rnd = R.of_arm(arm)
    except C.MOIError:
        return False
    p = Path(root) / C.rel(R2S.structure_path(rnd))
    return p.is_file() and arm in arms(root, rnd)


def design_path(arm: str) -> Path:
    return R.of_arm(arm).configs_dir / f"design_{arm}.json"


def coefficient_path(arm: str) -> Path:
    return R.of_arm(arm).configs_dir / f"coefficient_{arm}.json"


def expected_plan_path(arm: str) -> Path:
    return R.of_arm(arm).plans_dir / "expected" / f"training_plan_{arm}.json"


def formal_plan_path(arm: str) -> Path:
    """The formal plan where the launcher reads it (`depth_merge.plan.out_path(arm)`: the arm's own design)."""
    return C.PLANS / f"training_plan_{arm}.json"


def finals_path(arm: str) -> Path:
    return C.LOGS / "storage" / f"finals_{arm}.json"


def adopted_path(arm: str) -> Path:
    return C.INITS / arm / "init_record.json"


def proposal_path(kind: str) -> Path:
    """Where the launcher reads a kind's proposal (`depth_merge.session.Variant.proposal_path`)."""
    return C.PLANS / f"proposal_{kind}.json"


# ---- the designs ---------------------------------------------------------------------------------------------------

def module_output_config(src_cfg: dict, arm: str, root: Path = C.REPO) -> dict:
    """The candidate's term config: the robust recipe's with the weight null (the coefficient record gives it); its
    exclusion UNDETERMINED (both keys null) until the candidate's record is frozen, then the frozen set with its
    no-gradient diagnostic -- or, for an empty set, neither key (the core refuses a diagnostic of nothing)."""
    cfg = {k: v for k, v in src_cfg.items() if k not in ("excluded_terms", "diagnose_excluded")}
    cfg["weight"] = None
    p = Path(root) / C.rel(coefficient_path(arm))
    if not p.is_file():
        return {**cfg, "excluded_terms": None, "diagnose_excluded": None}
    ex = C.read_json(p).get("excluded_terms")
    return {**cfg, "excluded_terms": ex, "diagnose_excluded": True} if ex else cfg


def analysis_block(src: dict, st: dict, root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> dict:
    """The round's registered reading: SOB1's three-pair rule (`single_operator_budget.analysis.decide`) at one seed,
    on the verbatim items, groups, statistic, test and interval of the robust design."""
    r2 = R2S.round2(root, rnd)
    keys = key_of(root, rnd)
    pairs = [[keys[a], keys[b]] for a, b in r2["comparisons"]["pairs"]]
    roles = {}
    for (a, b), q in zip(r2["comparisons"]["pairs"], r2["comparisons"]["questions"]):
        x, y = st["arms"][a], st["arms"][b]
        roles[f"{keys[a]} - {keys[b]}"] = (
            f"{q} {x['arm']} ({x['stages']['final']:,} parameters, {x['deletions']['from_start']:,} deleted from the "
            f"start) against {y['arm']} ({y['stages']['final']:,}, {y['deletions']['from_start']:,}); training FLOPs "
            f"per token {x['flops_per_token']['training_ratio_to_start']:.3f} x / "
            f"{y['flops_per_token']['training_ratio_to_start']:.3f} x the start's")
    keep = {k: copy.deepcopy(src["analysis"][k]) for k in ("primary_items", "units_of_independence", "exposure",
                                                            "statistic", "test", "effect_interval")}
    return {**keep, "registered_before": texts(rnd, root)["registered_before"],
            "comparisons": pairs, "comparison_roles": roles,
            "all_three_required": r2["comparisons"]["all_three_required"],
            "primary": "thinking mode (H-T), the static fluid formal core (570 items), after the full recovery: the "
                       "three registered pairs at seed 20260726, each record paired with the other candidate's record "
                       "of the same item",
            "key_secondary": "non-thinking mode (H-N), the same three pairs",
            "multiplicity": "SOB1's three-pair rule (single_operator_budget/analysis.py :: decide): Family 1 "
                            "(primary) the three thinking-mode pairs, Holm with m = 3 always (a pair that cannot be "
                            "tested still counts); Family 2 (key secondary) the three non-thinking pairs, Holm m = 3, "
                            "tested only if family 1 rejects all three (serial gatekeeping: family-wise error 0.05 "
                            "over the six hypotheses); otherwise descriptive (delta and interval, no test)",
            "decision": "a mode is formal only when all three candidates' records cover all 570 items; then "
                        "<X>_BETTER / <Y>_BETTER where Holm rejects, NOT_DISTINGUISHED otherwise -- never equivalence; "
                        "no ranking or pooled score beyond the pairwise verdicts",
            "reporting": r2["comparisons"]["reporting"],
            "descriptive_references": r2["comparisons"]["descriptive_references"],
            "no_elimination": "no candidate is dropped or stopped on its initial or validation figures: all three "
                              "train 9,701 steps and are evaluated in both modes",
            "supplements": "interactive episodes, axes and terminations per candidate (registered, descriptive)",
            "scope": list(r2["comparisons"]["scope"]),
            "question": r2["decided"]["question"]}


def start_ref(root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> dict:
    s = R2S.round2(root, rnd)["start"]
    return {"arm": s["arm"], "init_record": s["init_record"],
            "init_record_sha256": C.sha256_file(Path(root) / s["init_record"]),
            "model_safetensors_sha256": s["model_safetensors_sha256"], "config_sha256": s["config_sha256"],
            "num_parameters": int(s["num_parameters"])}


def design(arm: str, root: Path = C.REPO) -> dict:
    """``arm``'s design (module docstring)."""
    src_p = Path(root) / C.rel(C.ROBUST_RECIPE)
    src = C.read_json(src_p)
    rnd = R.of_arm(arm)
    T = texts(rnd, root)
    st = structure(root, rnd)
    a = arms(root, rnd)[arm]
    key = a["key"]
    r2 = R2S.round2(root, rnd)
    cand = r2["candidates"][key]
    recurrent = "depth" in a
    src_arm = copy.deepcopy(next(iter(src["arms"].values())))
    mo = src_arm["module_output"]
    cfg = module_output_config(mo["config"], arm, root)
    g = a["geometry"]
    #: the statuses are the records' (derived, never typed): the adopted init record and the frozen coefficient record
    ip, cp = Path(root) / C.rel(adopted_path(arm)), Path(root) / C.rel(coefficient_path(arm))
    adopted, frozen = ip.is_file(), cp.is_file()
    coef = C.read_json(cp) if frozen else None
    label = (f"{key.upper()}: {g['num_attention_heads']} query heads + FFN {g['intermediate_size']:,} on "
             f"{g['num_parameter_blocks']} parameter blocks / 36 logical positions ({a['stages']['final']:,}), one "
             f"slicing step from {T['start_short']} + CE / KD + robust MOS per logical call")
    entry = {"label": label, "label_zh": cand["label_zh"], "key": key,
             "structure": (f"{cand['operation']}: {a['stages']['start']:,} -> {a['stages']['final']:,} "
                           f"({a['deletions']['from_start']:,} deleted: attention "
                           f"{a['deletions']['from_start_by_module']['attention']:,}, FFN "
                           f"{a['deletions']['from_start_by_module']['ffn']:,})"),
             "initialization": {"record": C.rel(adopted_path(arm)), "status": "ADOPTED" if adopted else "NOT BUILT",
                                **({"record_sha256": C.sha256_file(ip)} if adopted else {}),
                                "start": start_ref(root, rnd),
                                "rule": f"built once from the registered start ({T['start_desc']}, re-hashed) by "
                                        f"one slicing step in the round-{rnd.n} calibration session, adopted at $0; "
                                        "never a trained weight"},
             "module_output": {"config": cfg, "objective_id": mo.get("objective_id"),
                               "status": (f"FROZEN by the rule in {C.rel(coefficient_path(arm))}: excluded "
                                          f"{coef.get('excluded_terms')}, weight {coef.get('weight')}" if frozen else
                                          "UNDETERMINED: the exclusion set and the coefficient do not exist until the "
                                          "candidate's untrained init is built and measured; both are frozen by the "
                                          f"rule in {C.rel(coefficient_path(arm))} before any formal plan"),
                               "rule": f"round{rnd.n}.json :: objective (the robust MOS outlier rule and lambda "
                                       "rule)"},
             "num_parameters": a["final"]["num_parameters"], "seeds": [int(r2["training"]["seed"])],
             "checkpoint_bytes": a["final"]["checkpoint_bytes"]}
    if recurrent:
        entry["execution"] = {"layer_to_block": a["depth"]["layer_to_block"],
                              "recurrent_config": {"path": a["config"]["path"], "sha256": a["config"]["sha256"]}}
    else:
        entry["stock_config"] = {"path": a["config"]["path"], "sha256": a["config"]["sha256"]}
    d = copy.deepcopy(src)
    d.update(status=T["frozen_status"] if adopted and frozen else T["prepared_status"],
             decided={**copy.deepcopy(src["decided"]),
                      f"round_{rnd.n}": {"by": T["decision"], "round": C.rel(R2S.round2_path(rnd))}},
             question=r2["decided"]["question"],
             round={"path": C.rel(R2S.round2_path(rnd)),
                    "sha256": C.sha256_file(Path(root) / C.rel(R2S.round2_path(rnd)))},
             derived_from={"path": C.rel(C.ROBUST_RECIPE), "sha256": C.sha256_file(src_p),
                           "rule": "the robust MOS recipe's design with ONLY the arm, coefficient record, finals / "
                                   "relay roots, run names, kind, engine validation, baseline and analysis replaced"},
             structure={"path": C.rel(R2S.structure_path(rnd)),
                        "sha256": C.sha256_file(Path(root) / C.rel(R2S.structure_path(rnd)))},
             selection={"path": C.rel(R2S.selection_path(rnd)),
                        "sha256": C.sha256_file(Path(root) / C.rel(R2S.selection_path(rnd)))},
             arms={arm: entry}, analysis=analysis_block(src, st, root, rnd))
    d.pop("design_history", None)
    d["baseline"] = {"comparator": None, "rule": T["baseline_rule"]}
    tr = d["training"]
    tr.update(run_name_prefix="stage1_", seeds=[int(r2["training"]["seed"])],
              unit_order={"arms": [arm], "seeds": [int(r2["training"]["seed"])]},
              plan=C.rel(formal_plan_path(arm)),
              plans=f"{C.rel(expected_plan_path(arm))} (EXPECTED, {cli(rnd)} write); the formal plan at "
                    f"{C.rel(formal_plan_path(arm))} only from the adopted init and the frozen coefficient",
              kind=rnd.kinds["train"],
              independence=T["independence"])
    tr["coefficient"] = {"record": C.rel(coefficient_path(arm)), "status": "FROZEN" if frozen else "UNDETERMINED",
                         "record_sha256": C.sha256_file(cp) if frozen else None,
                         "rule": f"round{rnd.n}.json :: objective: the candidate's persistent outliers by the robust "
                                 "rule on its eight registered calibration batches, then lambda = round_2sf(0.25 / "
                                 "median_b rho_b^robust); frozen once by the rule before any formal plan",
                         "binding": "the candidate's frozen record by sha256; its standing is "
                                    "round2.coefficient_problems"}
    d["storage"] = {**d["storage"], "relay_prefix_root": r2["storage"]["relay_prefix_root"],
                    "local_store": r2["storage"]["local_store"], "finals_record": C.rel(finals_path(arm)),
                    "phase_2_finals": {**d["storage"]["phase_2_finals"], "placement": {arm: "relay"}}}
    d["evaluation"] = {**d["evaluation"], "models": {"post_recovery": f"{arm} after the full recovery, both modes"}}
    if recurrent:
        ev = copy.deepcopy(src["engine_validation"])
        ev["where"] = ("the candidate's own training session, on the pod, after setup and before training: a result "
                       "that does not stand trains nothing")
        d["engine_validation"] = ev
    else:
        d.pop("engine_validation", None)
        d.pop("engine_validation_rule", None)
    d["budget"] = {"proposals": {k: C.rel(proposal_path(k)) for k in rnd.kinds.values()}, "grants": None}
    return d


# ---- init records --------------------------------------------------------------------------------------------------

def design_execution(d: dict, arm: str, root: Path = C.REPO) -> tuple[dict, dict]:
    """D24's recurrent config (path, sha256) and execution, each checked against the files and the structure record
    (round 1's `inits.design_execution` for this round)."""
    ex = (d["arms"].get(arm) or {}).get("execution") or {}
    ref = ex.get("recurrent_config") or {}
    p = Path(root) / str(ref.get("path"))
    if not p.is_file() or C.sha256_file(p) != ref.get("sha256"):
        raise C.MOIError(f"{arm}: {ref.get('path')} is not the recurrent config the design binds")
    rnd = R.of_arm(arm)
    dep = arms(root, rnd)[arm]["depth"]
    if list(ex.get("layer_to_block") or []) != list(dep["layer_to_block"]):
        raise C.MOIError(f"{arm}: the design's schedule is not the round-{rnd.n} structure's")
    return {"path": ref["path"], "sha256": ref["sha256"]}, {k: dep[k] for k in EXECUTION_KEYS}


def checkpoint_geometry(a: dict) -> dict:
    """The saved child's geometry (a stock Qwen3 of the candidate's parameter blocks)."""
    g = a["geometry"]
    return {k: v for k, v in g.items() if k not in ("num_parameter_blocks", "query_heads_per_kv_group")} | {
        "num_hidden_layers": g["num_parameter_blocks"]}


def record_problems(arm: str, rec: dict, root: Path = C.REPO, *, smoke: dict | None = None) -> list[str]:
    """Why ``rec`` is not a legal adopted round-2 init of ``arm`` (module docstring); empty when it is."""
    if rec.get("schema") != INIT_SCHEMA or rec.get("status") != "COMPLETE" or rec.get("arm") != arm:
        return [f"not a COMPLETE {INIT_SCHEMA} record of {arm}"]
    bad = []
    rnd = R.of_arm(arm)
    d = C.read_json(Path(root) / C.rel(design_path(arm)))
    a = arms(root, rnd)[arm]
    t = d["teacher"]
    if (rec.get("root_teacher") or {}).get("root_teacher_id") != t["root_teacher_id"] or \
            (rec.get("root_teacher") or {}).get("root_teacher_sha256") != t["root_teacher_sha256"]:
        bad.append("another root teacher")
    want_start = start_ref(root, rnd)
    got_start = {k: (rec.get("start") or {}).get(k) for k in want_start}
    if got_start != want_start or (rec.get("start") or {}).get("verified") is not True:
        bad.append(f"not built from the registered start (its record, weights and config re-hashed on the pod): "
                   f"{got_start}")
    for k, path in (("selection_sha256", R2S.selection_path(rnd)), ("structure_sha256", R2S.structure_path(rnd)),
                    (f"round{rnd.n}_sha256", R2S.round2_path(rnd))):
        if rec.get(k) != C.sha256_file(Path(root) / C.rel(path)):
            bad.append(f"built under another {C.rel(path)}")
    ck = rec.get("checkpoint") or {}
    files = ck.get("files_sha256") or {}
    if set(files) != {"model.safetensors", "config.json"} or len(ck.get("shards") or []) != 1:
        bad.append("the checkpoint is not one safetensors shard and its config")
    elif files.get("config.json") != a["child_config"]["sha256"]:
        bad.append("the saved config.json is not the structure's child config")
    if ck.get("geometry") != checkpoint_geometry(a):
        bad.append(f"the checkpoint's geometry {ck.get('geometry')} is not the structure's blocks {checkpoint_geometry(a)}")
    if ck.get("num_parameters") != a["final"]["num_parameters"]:
        bad.append(f"{ck.get('num_parameters')} parameters, the structure's final is {a['final']['num_parameters']}")
    if "depth" in a:
        try:
            ref, ex = design_execution(d, arm, root)
        except C.MOIError as exc:
            return bad + [str(exc)]
        got = rec.get("execution") or {}
        if got.get("config") != ref or {k: got.get(k) for k in EXECUTION_KEYS} != ex:
            bad.append("the execution is not the design's recurrent config and schedule")
        if (rec.get("reload") or {}).get("recurrent_forward_finite") is not True:
            bad.append("the reloaded recurrent model's forward is not finite")
    elif (rec.get("reload") or {}).get("forward_finite") is not True:
        bad.append("the reloaded model's forward is not finite")
    gates = rec.get("gates") or {}
    for k in GATES:
        if (gates.get(k) or {}).get("equal") is not True:
            bad.append(f"gate {k} did not pass")
    if (rec.get("mapping") or {}).get("sha256") is None:
        bad.append("no slicing record")
    relay = rec.get("relay") or {}
    if not relay or not all((v or {}).get("verified") is True for v in relay.values()):
        bad.append("the relay copies are not all verified")
    elif (relay.get("init") or {}).get("files_sha256") != {f"init/{k}": v for k, v in files.items()}:
        bad.append("the relay's init copy is not the checkpoint's files")
    sm = smoke if smoke is not None else rec.get("vllm_smoke")
    if not sm or sm.get("returncode") != 0 or not isinstance(sm.get("rows"), list) or len(sm["rows"]) != 2 or \
            not all(int(r.get("tokens") or 0) > 0 and r.get("finite") is True for r in sm["rows"]):
        bad.append("the vLLM smoke check did not load and generate")
    elif int(sm.get("context") or 0) != int(d["evaluation"]["protocol"]["context"]["tokens"]) or \
            sm.get("weights_sha256") != files.get("model.safetensors"):
        bad.append("the smoke check ran on other weights or another context")
    return bad


# ---- the coefficient -----------------------------------------------------------------------------------------------

def coefficient_problems(d: dict, arm: str, root: Path = C.REPO) -> list[str]:
    """The standing of a round-2 candidate's frozen exclusion and coefficient (empty when it stands): the record exists,
    is FROZEN for this arm, its exclusion is the design's config, its weight positive, and it is re-derived now from the
    sealed calibration records it binds (`round2_calibration.analyze_arm`)."""
    rel = ((d.get("training") or {}).get("coefficient") or {}).get("record")
    if rel != C.rel(coefficient_path(arm)):
        return [f"{arm}: the design names {rel}, not the candidate's own record {C.rel(coefficient_path(arm))}"]
    p = Path(root) / rel
    if not p.is_file():
        return [f"{rel} does not exist: the exclusion and the coefficient are UNDETERMINED"]
    rec = C.read_json(p)
    w = rec.get("weight")
    bad = []
    if rec.get("schema") != COEFFICIENT_SCHEMA or rec.get("status") != "FROZEN" or rec.get("arm") != arm:
        bad.append(f"{rel} is not a FROZEN {COEFFICIENT_SCHEMA} record of {arm}")
    if not isinstance(w, (int, float)) or isinstance(w, bool) or not w > 0:
        bad.append(f"{rel}: weight {w!r} is not positive")
    ex = (d["arms"][arm]["module_output"]["config"] or {}).get("excluded_terms")
    if ex != rec.get("excluded_terms"):
        bad.append(f"the design's excluded terms {ex} are not the frozen record's {rec.get('excluded_terms')}")
    if bad:
        return bad
    from stages.multi_operator_initialization import round2_calibration as RC
    return RC.standing_problems(rec, root)


def formal_problems(arm: str, root: Path = C.REPO) -> list[str]:
    """The formal plan the launcher reads stands: it exists, it is the derivation from the adopted record now, and it
    differs from the expected plan only in the initialization's identity and the frozen term (weight, exclusion)."""
    from stages.depth_merge import plan as PL
    from stages.teacher_parent_initialization.plan import differences
    fp, ep = Path(root) / C.rel(formal_plan_path(arm)), Path(root) / C.rel(expected_plan_path(arm))
    if not fp.is_file():
        return [f"no formal plan {C.rel(formal_plan_path(arm))} ({cli(R.of_arm(arm))} formal --arm {arm}, after the "
                "adoption and the freeze)"]
    try:
        again = PL.render(PL.derive(arm, Path(root) / C.rel(adopted_path(arm)), root))
    except Exception as exc:                                       # noqa: BLE001
        return [f"the formal plan does not derive: {exc}"]
    if again != fp.read_text():
        return [f"{C.rel(formal_plan_path(arm))} is not the derivation"]
    f, e = C.read_json(fp), C.read_json(ep)
    #: the init's identity, the frozen term, and what follows from them alone: the design's sha256 (re-derived with the
    #: frozen exclusion) and the derivation's own record of the unit's differences
    allowed = ("init_record.", "units[0].initialization.", "units[0].config.lineage.initialization.",
               "units[0].config.loss.module_output.weight", "units[0].config.loss.module_output.excluded_terms",
               "units[0].config.loss.module_output.diagnose_excluded", "coefficient.", "status", "design_sha256",
               "derivation_checks.")
    diff = differences(e, f)
    out = [x for x in diff if not x.startswith(allowed)]
    bad = [f"the formal plan differs from the expected one outside the init and the frozen term: {out[:6]}"] if out else []
    return bad + run_config_problems(arm, f, root)


def run_config_problems(arm: str, plan: dict, root: Path = C.REPO) -> list[str]:
    """The config every unit of the formal plan is LOADED with (`depth_merge.plan`: a recurrent arm's
    ``recurrent_config``, a stock arm's ``run_config``) is the candidate's registered config -- the structure's, and
    the one its adopted calibration measured with (the session's identity, ``inputs.config_sha256``)."""
    from stages.multi_operator_initialization import round2_calibration as RC
    want = arms(root, R.of_arm(arm))[arm]["config"]
    bad = []
    for u in plan.get("units") or []:
        ini = u.get("initialization") or {}
        got = [ini[k] for k in ("recurrent_config", "run_config") if k in ini]
        if len(got) != 1:
            bad.append(f"{u.get('unit')}: binds {len(got)} run configs, not the candidate's one")
            continue
        if got[0].get("path") != want["path"] or got[0].get("sha256") != want["sha256"] or \
                C.sha256_text(got[0].get("text") or "") != want["sha256"]:
            bad.append(f"{u.get('unit')}: its run config is not the candidate's registered {want['path']}")
    _res, _rec, ev, ctx, cb = RC.adopted(arm, root)
    if cb:
        return bad + [f"the calibration's configuration cannot be read: {cb[:2]}"]
    if (ctx.get("identity") or {}).get("inputs", {}).get("config_sha256") != want["sha256"]:
        bad.append("the adopted calibration measured another configuration than the formal plan runs")
    return bad


# ---- outputs -------------------------------------------------------------------------------------------------------

def outputs(root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> dict[Path, str]:
    return {design_path(arm): json.dumps(design(arm, root), indent=1, ensure_ascii=False) + "\n"
            for arm in arm_names(root, rnd)}


def plan_outputs(root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> dict[Path, str]:
    """The expected plans (after the designs are written: the chain reads the design files). Once a candidate's
    coefficient is frozen its expected plan is a record (kept as written) and its formal plan derives instead."""
    from stages.depth_merge import plan as PL
    out = {}
    for arm in arm_names(root, rnd):
        if (Path(root) / C.rel(coefficient_path(arm))).is_file():
            out[expected_plan_path(arm)] = (Path(root) / C.rel(expected_plan_path(arm))).read_text()
        else:
            out[expected_plan_path(arm)] = PL.render(PL.derive(arm, None, root, expected=True))
    return out


def formal_output(arm: str, root: Path = C.REPO) -> tuple[Path, str]:
    """The formal plan from the adopted record and the frozen coefficient (refused before both stand)."""
    from stages.depth_merge import plan as PL
    ap = Path(root) / C.rel(adopted_path(arm))
    if not ap.is_file():
        raise C.MOIError(f"{arm}: no adopted init record ({C.rel(adopted_path(arm))})")
    bad = record_problems(arm, C.read_json(ap), root)
    dp = Path(root) / C.rel(design_path(arm))
    if dp.read_text() != json.dumps(design(arm, root), indent=1, ensure_ascii=False) + "\n":
        bad.append(f"{C.rel(design_path(arm))} is not the derivation: after the freeze, `{cli(R.of_arm(arm))} write` "
                   "re-derives the design with the frozen exclusion before the formal plan")
    bad += coefficient_problems(C.read_json(dp), arm, root)
    if bad:
        raise C.MOIError(f"{arm}: no formal plan: {bad[:4]}")
    return formal_plan_path(arm), PL.render(PL.derive(arm, ap, root))


def formal_record(root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> dict:
    """The round's formal plans as the launcher reads them, each with what it binds (the adopted init record, the
    weights, the loading config, the frozen coefficient and the design, by sha256), its loss term, every field in
    which it differs from the expected plan, and the checks that make it standing (`record_problems`,
    `formal_problems`, `run_config_problems`). Derived from the records; it authorizes nothing."""
    from stages.teacher_parent_initialization.plan import differences
    out = {}
    for arm in arm_names(root, rnd):
        fp, ep, ip = (Path(root) / C.rel(x) for x in (formal_plan_path(arm), expected_plan_path(arm), adopted_path(arm)))
        f, e, rec = C.read_json(fp), C.read_json(ep), C.read_json(ip)
        u = f["units"][0]
        ini = u["initialization"]
        key = "recurrent_config" if "recurrent_config" in ini else "run_config"
        cfg = json.loads(ini[key]["text"])
        mo = u["config"]["loss"]["module_output"]
        out[arm] = {"formal_plan": {"path": C.rel(formal_plan_path(arm)), "sha256": C.sha256_file(fp)},
                    "init_record": {"path": C.rel(adopted_path(arm)), "sha256": C.sha256_file(ip)},
                    "weights_sha256": rec["checkpoint"]["files_sha256"]["model.safetensors"],
                    "num_parameters": rec["checkpoint"]["num_parameters"],
                    "loading_config": {"key": key, "sha256": ini[key]["sha256"], "architectures": cfg["architectures"],
                                       "intermediate_size": cfg.get("intermediate_size"),
                                       "num_attention_heads": cfg.get("num_attention_heads"),
                                       "num_hidden_layers": cfg.get("num_hidden_layers")},
                    "coefficient": {"path": C.rel(coefficient_path(arm)),
                                    "sha256": C.sha256_file(Path(root) / C.rel(coefficient_path(arm)))},
                    "design_sha256": f.get("design_sha256"),
                    "module_output": {"weight": mo["weight"], "excluded_terms": mo.get("excluded_terms"),
                                      "diagnose_excluded": mo.get("diagnose_excluded")},
                    "seed": u["config"]["seed"],
                    "differs_from_expected_in": differences(e, f),
                    "checks": {"record": record_problems(arm, rec, root), "formal": formal_problems(arm, root),
                               "run_config": run_config_problems(arm, f, root)}}
    return {"schema": "aadistill.stage1.multi_operator_initialization.formal_plans/v1", "round": rnd.n,
            "computed_utc": C.utc(), "arms": out, "standing": all(not any(v["checks"].values()) for v in out.values()),
            "authorizes": "nothing"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("write", "check", "formal", "formal-record"))
    ap.add_argument("--arm", default=None)
    ap.add_argument("--round", type=int, default=2, help="the numbered round (rounds.py; default 2)")
    a = ap.parse_args(argv)
    rnd = R.get(a.round)
    if a.cmd == "formal":
        if not a.arm:
            ap.error("formal needs --arm")
        p, t = formal_output(a.arm)
        p.write_text(t)
        print(f"wrote {C.rel(p)}")
        return 0
    if a.cmd == "formal-record":
        doc = formal_record(rnd=rnd)
        dest = C.RESULTS / f"moi_round{rnd.n}_formal_plans.json"
        C.write_json(dest, doc)
        print(f"wrote {C.rel(dest)}: standing {doc['standing']}")
        return 0 if doc["standing"] else 1
    if a.cmd == "check":
        files = {**outputs(rnd=rnd), **plan_outputs(rnd=rnd)}
        bad = [C.rel(p) for p, t in files.items() if not p.is_file() or p.read_text() != t]
        print("REFUSED: not the derivation: " + ", ".join(bad) if bad else f"round {rnd.n}'s designs and expected plans "
              "are the derivation")
        return 1 if bad else 0
    for p, t in outputs(rnd=rnd).items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(t)
        print(f"wrote {C.rel(p)}")
    for p, t in plan_outputs(rnd=rnd).items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(t)
        print(f"wrote {C.rel(p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
