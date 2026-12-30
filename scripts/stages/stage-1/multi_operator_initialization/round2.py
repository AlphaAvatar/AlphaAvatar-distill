#!/usr/bin/env python3
"""MOI round 2's chain records ($0, dev box): each arm's training design, its init record's legality, its coefficient's
standing and its expected training plan -- read by the same chain round 1 used (`depth_merge.plan`,
`depth_merge.common.ARMS`, `inits`, `coefficients`), never a second framework.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/round2.py {write | check}

* **Designs** (``configs/.../round2/design_<arm>.json``): the robust MOS recipe's design (``robust_recipe_design.json``,
  pinned by sha256) with ONLY the round's keys replaced: the arm (its structure, init record, execution, module-output
  config), the coefficient record (the arm's own, UNDETERMINED until its calibration is frozen), the plan / finals /
  relay roots, run names, kind, engine validation (a recurrent arm only) and the analysis (round 2's three pairs). The
  teacher, lineage, data, packing, KD mask, optimizer, schedule, precision and evaluation protocol are verbatim.
* **Expected plans** (``logs/.../plans/round2/expected/training_plan_<arm>.json``): `depth_merge.plan.derive(...,
  expected=True)`: the initialization's identity, ``loss.module_output.weight`` and ``excluded_terms`` null (the
  trainer refuses a null weight); a formal plan exists only after the init is adopted and the arm's exclusion and
  coefficient are frozen (`coefficient_problems`).
* **Init records** (`record_problems`): as round 1's (`inits.record_problems`) with round 2's structure and selection;
  the gates compare the built tensors with direct slices of the teacher's own (`r2_prep_driver.slice_gates`): the kept
  blocks' attention tensors and norms, the arm's neurons' FFN rows / columns, the embedding and final norm, each bit for
  bit. FAA's untrained Q8 init (the same 8 heads; every arm's neurons inside its 4,480) is the byte reference of the
  width step on the dev box (`dev_box_q8_check`, $0 after the session).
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

SCHEMA = "aadistill.stage1.multi_operator_initialization.design/v1"
COEFFICIENT_SCHEMA = "aadistill.stage1.multi_operator_initialization.round2_coefficient/v1"
INIT_SCHEMA = "aadistill.stage1.multi_operator_initialization.init_record/v1"
GATES = ("attention_equals_teacher_slices", "ffn_neurons_equal_teacher_slices", "outside_blocks_equal_teacher")
EXECUTION_KEYS = ("layer_to_block", "root_layer_of_layer", "n_logical_layers", "n_parameter_blocks")
DECISION = ("maintainer brief of 2026-12-30 (UTC), the fifth MOI brief: round 1 closed on e0d2249a; round 2 (~1B, "
            "three arms, one seed 20260726) prepared at $0 and stopped at READY_FOR_REVIEW")
KINDS = {"prep": "moi_r2_prep", "train": "moi_r2_train"}


# ---- paths ---------------------------------------------------------------------------------------------------------

def structure(root: Path = C.REPO) -> dict:
    return C.read_json(Path(root) / C.rel(R2S.structure_path()))


def arms(root: Path = C.REPO) -> dict[str, dict]:
    """arm name -> its structure record entry (with its key)."""
    return {a["arm"]: a for a in structure(root)["arms"].values()}


def arm_names(root: Path = C.REPO) -> list[str]:
    st = structure(root)
    return [st["arms"][k]["arm"] for k in R2S.KEYS]


def is_arm(arm: str, root: Path = C.REPO) -> bool:
    p = Path(root) / C.rel(R2S.structure_path())
    return p.is_file() and arm in arms(root)


def design_path(arm: str) -> Path:
    return C.CONFIGS / "round2" / f"design_{arm}.json"


def coefficient_path(arm: str) -> Path:
    return C.CONFIGS / "round2" / f"coefficient_{arm}.json"


def expected_plan_path(arm: str) -> Path:
    return C.PLANS / "round2" / "expected" / f"training_plan_{arm}.json"


def formal_plan_path(arm: str) -> Path:
    return C.PLANS / "round2" / f"training_plan_{arm}.json"


def finals_path(arm: str) -> Path:
    return C.LOGS / "storage" / f"finals_{arm}.json"


# ---- the designs ---------------------------------------------------------------------------------------------------

def module_output_config(src_cfg: dict, arm: str, root: Path = C.REPO) -> dict:
    """The arm's term config: the robust recipe's with the weight null (the coefficient record gives it); its exclusion
    UNDETERMINED (both keys null) until the arm's record is frozen, then the frozen set with its no-gradient
    diagnostic -- or, for an empty set, neither key (the core refuses a diagnostic of nothing)."""
    cfg = {k: v for k, v in src_cfg.items() if k not in ("excluded_terms", "diagnose_excluded")}
    cfg["weight"] = None
    p = Path(root) / C.rel(coefficient_path(arm))
    if not p.is_file():
        return {**cfg, "excluded_terms": None, "diagnose_excluded": None}
    ex = C.read_json(p).get("excluded_terms")
    return {**cfg, "excluded_terms": ex, "diagnose_excluded": True} if ex else cfg


def analysis_block(src: dict, st: dict) -> dict:
    """Round 2's registered reading: SOB1's three-pair rule (`single_operator_budget.analysis.decide`) at one seed, on
    the verbatim items, groups, statistic, test and interval of the robust design."""
    keys = {k: st["arms"][k]["arm"] for k in R2S.KEYS}
    r2 = R2S.round2()
    pairs = [[keys[a], keys[b]] for a, b in r2["comparisons"]["pairs"]]
    roles = {}
    for (a, b), q in zip(r2["comparisons"]["pairs"], r2["comparisons"]["questions"]):
        x, y = st["arms"][a], st["arms"][b]
        roles[f"{keys[a]} - {keys[b]}"] = (
            f"{q} {x['arm']} ({x['stages']['after_depth']:,} parameters, width {x['deletions']['width']:,} + depth "
            f"{x['deletions']['depth']:,} deleted) against {y['arm']} ({y['stages']['after_depth']:,}); training FLOPs "
            f"per token {x['flops_per_token']['training_ratio_to_width_only']:.3f} x / "
            f"{y['flops_per_token']['training_ratio_to_width_only']:.3f} x the width-only arm's")
    keep = {k: copy.deepcopy(src["analysis"][k]) for k in ("primary_items", "units_of_independence", "exposure",
                                                            "statistic", "test", "effect_interval")}
    return {**keep, "registered_before": "any round-2 initialization is built, calibrated, trained or evaluated "
                                         "(2026-12-30 UTC)",
            "comparisons": pairs, "comparison_roles": roles,
            "primary": "thinking mode (H-T), the static fluid formal core (570 items), after the full recovery: the "
                       "three registered pairs at seed 20260726, each record paired with the other arm's record of "
                       "the same item",
            "key_secondary": "non-thinking mode (H-N), the same three pairs",
            "multiplicity": "SOB1's three-pair rule (single_operator_budget/analysis.py :: decide): Family 1 "
                            "(primary) the three thinking-mode pairs, Holm with m = 3 always (a pair that cannot be "
                            "tested still counts); Family 2 (key secondary) the three non-thinking pairs, Holm m = 3, "
                            "tested only if family 1 rejects all three (serial gatekeeping: family-wise error 0.05 "
                            "over the six hypotheses); otherwise descriptive (delta and interval, no test)",
            "decision": "a mode is formal only when all three arms' records cover all 570 items; then <X>_BETTER / "
                        "<Y>_BETTER where Holm rejects, NOT_DISTINGUISHED otherwise -- never equivalence; no ranking "
                        "or pooled score beyond the pairwise verdicts",
            "no_elimination": "no arm is dropped or stopped on its initial or validation figures: all three train "
                              "9,701 steps and are evaluated in both modes",
            "supplements": "interactive episodes, axes and terminations per arm (registered, descriptive)",
            "scope": ["eval-set-1 is development-exposed: not a blind result",
                      "the intervals resample item groups at FIXED checkpoints: they do not contain training "
                      "randomness", "one seed per arm: exploratory evidence (AGENTS.md 4.1)",
                      "step- and data-matched, not FLOPs-matched: the hybrids execute 36 logical positions of a wider "
                      "width model (training FLOPs per token in comparison_roles)",
                      "one rule generates each arm's recipe (its own exclusion set and coefficient): not the same "
                      "coefficient or supervision set"],
            "question": r2["decided"]["question"]}


def design(arm: str, root: Path = C.REPO) -> dict:
    """``arm``'s design (module docstring)."""
    src_p = Path(root) / C.rel(C.ROBUST_RECIPE)
    src = C.read_json(src_p)
    st = structure(root)
    a = arms(root)[arm]
    key = a["key"]
    r2 = R2S.round2(root)
    cand = r2["candidates"][key]
    hybrid = "depth" in a
    src_arm = copy.deepcopy(next(iter(src["arms"].values())))
    mo = src_arm["module_output"]
    cfg = module_output_config(mo["config"], arm, root)
    g = a["geometry"]
    label = (f"{g['num_attention_heads']} query heads + FFN {g['intermediate_size']:,} on 36 blocks (width, "
             f"{a['stages']['after_width']:,})" + (f" -> U-FL {g['num_parameter_blocks']} blocks on 36 logical positions "
                                                  f"(depth, {a['stages']['after_depth']:,})" if hybrid else "")
             + " + CE / KD + robust MOS per logical call")
    entry = {"label": label, "label_zh": cand["label_zh"], "key": key,
             "structure": (f"FAA's 8-head attention (8 of 32 query heads, every KV head) and FFN "
                           f"{g['intermediate_size']:,} on the teacher's 36 blocks: {a['stages']['after_width']:,}"
                           + (f"; then U-FL's {g['num_parameter_blocks']} kept blocks on 36 logical positions "
                              f"(previous-kept fill, recurrent sharing): {a['stages']['after_depth']:,}" if hybrid
                              else " (36 independent blocks, no depth step)")),
             "initialization": {"record": C.rel(C.INITS / arm / "init_record.json"), "status": "NOT BUILT",
                                "rule": "built once from the original teacher (width -> depth, no recovery between "
                                        "them) by the round-2 calibration session, adopted at $0; never a trained "
                                        "weight"},
             "module_output": {"config": cfg, "objective_id": mo.get("objective_id"),
                               "status": "UNDETERMINED: the exclusion set and the coefficient do not exist until the "
                                         "arm's untrained init is built and measured; both are frozen by the rule in "
                                         f"{C.rel(coefficient_path(arm))} before any formal plan",
                               "rule": "round2.json :: objective (the robust MOS outlier rule and lambda rule)"},
             "num_parameters": a["final"]["num_parameters"], "seeds": [int(r2["training"]["seed"])],
             "checkpoint_bytes": a["final"]["checkpoint_bytes"]}
    if hybrid:
        entry["execution"] = {"layer_to_block": a["depth"]["layer_to_block"],
                              "recurrent_config": {"path": a["config"]["path"], "sha256": a["config"]["sha256"]}}
    else:
        entry["stock_config"] = {"path": a["config"]["path"], "sha256": a["config"]["sha256"]}
    d = copy.deepcopy(src)
    d.update(status="MOI round 2: PREPARED at $0 (READY_FOR_REVIEW), nothing granted, issued, built, calibrated or "
                    "trained",
             decided={**copy.deepcopy(src["decided"]), "round_2": {"by": DECISION, "round": C.rel(R2S.round2_path())}},
             question=r2["decided"]["question"],
             round={"path": C.rel(R2S.round2_path()), "sha256": C.sha256_file(Path(root) / C.rel(R2S.round2_path()))},
             derived_from={"path": C.rel(C.ROBUST_RECIPE), "sha256": C.sha256_file(src_p),
                           "rule": "the robust MOS recipe's design with ONLY the arm, coefficient record, plan / "
                                   "finals / relay roots, run names, kind, engine validation and analysis replaced"},
             structure={"path": C.rel(R2S.structure_path()),
                        "sha256": C.sha256_file(Path(root) / C.rel(R2S.structure_path()))},
             selection={"path": C.rel(R2S.selection_path()),
                        "sha256": C.sha256_file(Path(root) / C.rel(R2S.selection_path()))},
             arms={arm: entry}, analysis=analysis_block(src, st))
    d.pop("design_history", None)
    d["baseline"] = {"comparator": None, "rule": "round 2 compares its own three arms (round2.json :: comparisons); no "
                                                 "round-1 model is a comparator or a starting point"}
    tr = d["training"]
    tr.update(run_name_prefix="stage1_", seeds=[int(r2["training"]["seed"])],
              unit_order={"arms": [arm], "seeds": [int(r2["training"]["seed"])]},
              plan=C.rel(formal_plan_path(arm)),
              plans=f"{C.rel(expected_plan_path(arm))} (EXPECTED, round2.py write); the formal plan at "
                    f"{C.rel(formal_plan_path(arm))} only from the adopted init and the frozen coefficient",
              kind=KINDS["train"],
              independence="its own unit run name, relay prefix root, finals record, evidence and closeouts; no "
                           "round-1 checkpoint is a resume source")
    tr["coefficient"] = {"record": C.rel(coefficient_path(arm)), "status": "UNDETERMINED", "record_sha256": None,
                         "rule": "round2.json :: objective: the arm's persistent outliers by the robust rule on its "
                                 "eight registered calibration batches, then lambda = round_2sf(0.25 / median_b "
                                 "rho_b^robust); frozen once by the rule before any formal plan",
                         "binding": "the arm's frozen record by sha256; its standing is round2.coefficient_problems"}
    d["storage"] = {**d["storage"], "relay_prefix_root": r2["storage"]["relay_prefix_root"],
                    "local_store": r2["storage"]["local_store"], "finals_record": C.rel(finals_path(arm)),
                    "phase_2_finals": {**d["storage"]["phase_2_finals"], "placement": {arm: "relay"}}}
    d["evaluation"] = {**d["evaluation"], "models": {"post_recovery": f"{arm} after the full recovery, both modes"}}
    if hybrid:
        ev = copy.deepcopy(src["engine_validation"])
        ev["where"] = ("the arm's own training session, on the pod, after setup and before training: a result that "
                       "does not stand trains nothing")
        d["engine_validation"] = ev
    else:
        d.pop("engine_validation", None)
        d.pop("engine_validation_rule", None)
    d["budget"] = {"proposals": {k: C.rel(C.PLANS / "round2" / f"proposal_{k}.json") for k in KINDS.values()},
                   "grants": None}
    return d


# ---- init records --------------------------------------------------------------------------------------------------

def design_execution(d: dict, arm: str, root: Path = C.REPO) -> tuple[dict, dict]:
    """A round-2 hybrid's recurrent config (path, sha256) and execution, each checked against the files and the
    structure record (round 1's `inits.design_execution` for this round)."""
    ex = (d["arms"].get(arm) or {}).get("execution") or {}
    ref = ex.get("recurrent_config") or {}
    p = Path(root) / str(ref.get("path"))
    if not p.is_file() or C.sha256_file(p) != ref.get("sha256"):
        raise C.MOIError(f"{arm}: {ref.get('path')} is not the recurrent config the design binds")
    dep = arms(root)[arm]["depth"]
    if list(ex.get("layer_to_block") or []) != list(dep["layer_to_block"]):
        raise C.MOIError(f"{arm}: the design's schedule is not the round-2 structure's")
    return {"path": ref["path"], "sha256": ref["sha256"]}, {k: dep[k] for k in EXECUTION_KEYS}


def record_problems(arm: str, rec: dict, root: Path = C.REPO, *, smoke: dict | None = None) -> list[str]:
    """Why ``rec`` is not a legal adopted round-2 init of ``arm`` (module docstring); empty when it is."""
    if rec.get("schema") != INIT_SCHEMA or rec.get("status") != "COMPLETE" or rec.get("arm") != arm:
        return [f"not a COMPLETE {INIT_SCHEMA} record of {arm}"]
    bad = []
    d = C.read_json(Path(root) / C.rel(design_path(arm)))
    a = arms(root)[arm]
    t = d["teacher"]
    if (rec.get("root_teacher") or {}).get("root_teacher_id") != t["root_teacher_id"] or \
            (rec.get("root_teacher") or {}).get("root_teacher_sha256") != t["root_teacher_sha256"]:
        bad.append("another root teacher")
    for k, path in (("selection_sha256", R2S.selection_path()), ("structure_sha256", R2S.structure_path()),
                    ("round2_sha256", R2S.round2_path())):
        if rec.get(k) != C.sha256_file(Path(root) / C.rel(path)):
            bad.append(f"built under another {C.rel(path)}")
    ck = rec.get("checkpoint") or {}
    files = ck.get("files_sha256") or {}
    if set(files) != {"model.safetensors", "config.json"} or len(ck.get("shards") or []) != 1:
        bad.append("the checkpoint is not one safetensors shard and its config")
    g = a["geometry"]
    want_geo = {k: v for k, v in g.items() if k not in ("num_parameter_blocks", "query_heads_per_kv_group")} | {
        "num_hidden_layers": g["num_parameter_blocks"]}
    if ck.get("geometry") != want_geo:
        bad.append(f"the checkpoint's geometry {ck.get('geometry')} is not the structure's blocks {want_geo}")
    if ck.get("num_parameters") != a["final"]["num_parameters"]:
        bad.append(f"{ck.get('num_parameters')} parameters, the structure's final is {a['final']['num_parameters']}")
    if (rec.get("intermediate") or {}).get("num_parameters") != a["width_model"]["num_parameters"]:
        bad.append("the width step's counted model is not the structure's")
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
    if (rec.get("mapping") or {}).get("files_sha256") is None:
        bad.append("no mapping")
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


def dev_box_q8_check(arm: str, init_file: Path, q8_file: Path, root: Path = C.REPO) -> dict:
    """$0 on the dev box after the calibration session: an arm's built init against FAA's untrained Q8 init (the same
    teacher, heads and FFN rule; every arm's neurons inside Q8's 4,480): each kept block's attention tensors and norms
    equal Q8's at its root block, its FFN rows / columns equal Q8's at the same neurons, the embedding and final norm
    equal -- bit for bit. Both files read lazily (safetensors), one tensor at a time."""
    import torch
    from safetensors import safe_open
    from stages.multi_operator_initialization import prep_driver as PD
    sel = C.read_json(Path(root) / C.rel(R2S.selection_path()))
    a = arms(root)[arm]
    kept_layers = list(a["depth"]["kept"]) if "depth" in a else list(range(int(sel["n_root_blocks"])))
    mine = R2S.kept_lists(sel, arm)
    from stages.multi_operator_initialization import structure as ST
    q8 = ST.kept_neurons(ST.ffn_scores(root), int(C.read_json(Path(root) / R2S.FAA_Q8_INIT_RECORD)["ffn"][
        "intermediate_size"]))           #: FAA Q8's kept lists (the table reproduces them: selection reuse_identity)
    att, neur, outside = [], [], []
    with safe_open(str(init_file), framework="pt") as fa, safe_open(str(q8_file), framework="pt") as fq:
        na, nq = set(fa.keys()), set(fq.keys())

        def get(f, names, n):
            return f.get_tensor(n if n in names else n.removeprefix("model."))
        for j, r in enumerate(kept_layers):
            for t in PD.ATTENTION_TENSORS:
                if not torch.equal(get(fa, na, f"model.layers.{j}.{t}"), get(fq, nq, f"model.layers.{r}.{t}")):
                    att.append(f"{j}<-{r}:{t}")
            pos = {n: i for i, n in enumerate(q8[r])}
            if not set(mine[r]) <= set(pos):
                neur.append(f"{j}<-{r}: neurons outside Q8's kept set")
                continue
            idx = torch.tensor([pos[n] for n in mine[r]], dtype=torch.long)
            for t, dim in (("mlp.gate_proj.weight", 0), ("mlp.up_proj.weight", 0), ("mlp.down_proj.weight", 1)):
                if not torch.equal(get(fa, na, f"model.layers.{j}.{t}"),
                                   get(fq, nq, f"model.layers.{r}.{t}").index_select(dim, idx)):
                    neur.append(f"{j}<-{r}:{t}")
        for t in ("model.embed_tokens.weight", "model.norm.weight"):
            if not torch.equal(get(fa, na, t), get(fq, nq, t)):
                outside.append(t)
    return {"arm": arm, "init_sha256": C.sha256_file(Path(init_file)), "q8_sha256": C.sha256_file(Path(q8_file)),
            "attention_equals_faa_q8": {"equal": not att, "differing": att[:8]},
            "ffn_neurons_equal_faa_q8": {"equal": not neur, "differing": neur[:8]},
            "outside_blocks_equal_faa_q8": {"equal": not outside, "differing": outside}, "utc": C.utc()}


# ---- the coefficient -----------------------------------------------------------------------------------------------

def coefficient_problems(d: dict, arm: str, root: Path = C.REPO) -> list[str]:
    """The standing of a round-2 arm's frozen exclusion and coefficient (empty when it stands): the record exists, is
    FROZEN for this arm, its exclusion is the design's config, its weight positive, and it is re-derived now from the
    sealed calibration records it binds (`round2_calibration.analyze_arm`)."""
    rel = ((d.get("training") or {}).get("coefficient") or {}).get("record")
    if rel != C.rel(coefficient_path(arm)):
        return [f"{arm}: the design names {rel}, not the arm's own record {C.rel(coefficient_path(arm))}"]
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


# ---- outputs -------------------------------------------------------------------------------------------------------

def outputs(root: Path = C.REPO) -> dict[Path, str]:
    from stages.depth_merge import plan as PL
    out = {}
    for arm in arm_names(root):
        out[design_path(arm)] = json.dumps(design(arm, root), indent=1, ensure_ascii=False) + "\n"
    return out


def plan_outputs(root: Path = C.REPO) -> dict[Path, str]:
    """The expected plans (after the designs are written: the chain reads the design files)."""
    from stages.depth_merge import plan as PL
    out = {}
    for arm in arm_names(root):
        if (Path(root) / C.rel(coefficient_path(arm))).is_file():
            out[expected_plan_path(arm)] = (Path(root) / C.rel(expected_plan_path(arm))).read_text()
        else:
            out[expected_plan_path(arm)] = PL.render(PL.derive(arm, None, root, expected=True))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("write", "check"))
    a = ap.parse_args(argv)
    if a.cmd == "check":
        files = {**outputs(), **plan_outputs()}
        bad = [C.rel(p) for p, t in files.items() if not p.is_file() or p.read_text() != t]
        print("REFUSED: not the derivation: " + ", ".join(bad) if bad else "round 2's designs and expected plans are "
              "the derivation")
        return 1 if bad else 0
    for p, t in outputs().items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(t)
        print(f"wrote {C.rel(p)}")
    for p, t in plan_outputs().items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(t)
        print(f"wrote {C.rel(p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
