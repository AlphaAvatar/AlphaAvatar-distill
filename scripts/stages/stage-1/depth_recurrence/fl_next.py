#!/usr/bin/env python3
"""FL-Next: the R-FL and U-FL structures with each deleted logical position filled by the NEXT kept layer
(maintainer brief 2026-12-18; prepared at $0, NOT granted, issued or run).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/fl_next.py \\
        {mapping|configs|execution|design|diff|init-records|plans|quote|proposal|check} [--write] [--live]

Two arms of variant DMR1-R (`depth_merge.common.ARMS`), one pair kind ``v3_mse_fl_next_train``
(`depth_recurrence.launch`), the round registered in ``configs/stages/stage-1/depth_recurrence/fl_next_design.json``:

* ``depth_loop_rfl_next_mse`` (V3-MSE-R-FL-Next): base ``RFLN``, R-FL's 16 kept teacher layers and untrained weights;
* ``depth_loop_ufl_next_mse`` (V3-MSE-U-FL-Next): base ``UFLN``, U-FL's.

**The one change.** Layers are 0-based. With K an arm's kept teacher layers (its original FL arm's, unchanged), the
original arms execute at logical position p the block of ``a_prev(p) = max{k in K: k <= p}``
(`layer_merge.spans_from_kept_blocks`); these arms execute the block of ``a_next(p) = min{k in K: k >= p}``
(`layer_merge.spans_to_next_kept_block`), ``layer_to_block[p]`` = the index of ``a_next(p)`` in K: the block that holds
teacher layer ``a_next(p)``'s untrained weights in the ORIGINAL kept set. 16 blocks, 36 logical layers.

**Source and positions are two facts.** A block's source teacher layer is ``K[j]`` (unchanged); the logical positions it
runs at are its span (changed). Under this rule the source is the span's LAST member: every reader here takes it from
K (``block_source_teacher_layer``), never from ``spans[j][0]``. The existing span-start readers
(`v3_mse.schedule`'s table and longest block, `v3_mse_fl.schedule` / `longest`, `fl_result.mapping`) are correct for
the previous-kept rule only and are not used for these arms (`SPAN_START_READERS`).

Everything else is the FL arms' (their training design leaf for leaf, read by sha256 from the round design's
``imports``): the recipe, the hidden-state term (logical position p against teacher layer p), the monitor, the save
points, the evaluation, the execution settings, the pair session. The original arms' sealed results are the
comparators. Nothing here touches U-FL-Merge's design, plan, evidence or run directory.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

ROUND = "FL-Next"
KIND = "v3_mse_fl_next_train"
SEED = 20260726
LOGS = REPO / "logs/stages/stage-1/depth_recurrence"
ROUND_DESIGN = REPO / "configs/stages/stage-1/depth_recurrence/fl_next_design.json"
DESIGN = REPO / "configs/stages/stage-1/depth_recurrence/fl_next_training_design.json"
EXECUTION = REPO / "configs/stages/stage-1/depth_recurrence/execution_fl_next.json"
MAPPING = LOGS / "results/fl_next_mapping.json"
DESIGN_DIFF = LOGS / "results/fl_next_design_diff.json"
PLAN_DIFF = LOGS / "results/fl_next_plan_diff.json"
QUOTE = LOGS / "results/fl_next_quote.json"
PROPOSAL = LOGS / "plans" / f"proposal_{KIND}.json"
#: arm -> its base, its original FL arm and base, its selection arm, its label (the round design's ``arms``, read by
#: `arms()` and checked equal to this table)
ARMS = {"depth_loop_rfl_next_mse": {"base": "RFLN", "original_arm": "depth_loop_rfl_mse", "original_base": "RFL",
                                    "selection_arm": "depth_margin_real_fl", "label": "V3-MSE-R-FL-Next",
                                    "original_label": "V3-MSE-R-FL"},
        "depth_loop_ufl_next_mse": {"base": "UFLN", "original_arm": "depth_loop_ufl_mse", "original_base": "UFL",
                                    "selection_arm": "depth_uniform_fl", "label": "V3-MSE-U-FL-Next",
                                    "original_label": "V3-MSE-U-FL"}}
ORDER = tuple(ARMS)
BASES = {v["base"]: a for a, v in ARMS.items()}
#: the imports of each arm, by the round design's names
PIN = {"depth_loop_rfl_next_mse": {"selection": "rfl_selection_init_record", "checks": "rfl_init_checks",
                                   "init": "rfl_init_record", "config": "rfl_recurrent_config",
                                   "plan": "rfl_training_plan", "finals": "rfl_finals"},
       "depth_loop_ufl_next_mse": {"selection": "ufl_selection_init_record", "checks": "ufl_init_checks",
                                   "init": "ufl_init_record", "config": "ufl_recurrent_config",
                                   "plan": "ufl_training_plan", "finals": "ufl_finals"}}
#: readers that take a span's FIRST member as its block's teacher layer: right for the previous-kept rule (the kept
#: layer starts its span), wrong for this one (it ends it). None of them is called for these arms; the test suite
#: shows what each would report wrongly
SPAN_START_READERS = (
    "scripts/stages/stage-1/depth_recurrence/v3_mse.py :: schedule (table_1based teacher_layer, longest_block) and the "
    "gradient report's teacher_layer_1based (sch['spans'][b][0])",
    "scripts/stages/stage-1/depth_recurrence/v3_mse_fl.py :: schedule (table_1based, endpoints), longest",
    "scripts/stages/stage-1/depth_recurrence/fl_result.py :: the mapping's blocks / teacher_layer_executed_at / "
    "endpoints",
    "scripts/stages/stage-1/depth_merge/build_driver.py :: the merge build's anchor (s[0]; DMR1-M only)")


class NextError(RuntimeError):
    pass


def read_json(p: Path):
    return json.loads(Path(p).read_text())


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(REPO.resolve())) if Path(p).is_absolute() else str(p)


def dumps(doc) -> str:
    return json.dumps(doc, indent=1, ensure_ascii=False) + "\n"


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---- the round design and what it imports ----------------------------------------------------------------------

def round_design(root: Path = REPO) -> dict:
    return read_json(Path(root) / rel(ROUND_DESIGN))


def pin_problems(root: Path = REPO) -> list[str]:
    """Every record the round imports hashes to the sha256 it pins; the arms table is the module's."""
    d = round_design(root)
    bad = []
    for name, v in d["imports"].items():
        if not isinstance(v, dict):
            continue
        p = Path(root) / v["path"]
        if not p.is_file():
            bad.append(f"{name}: {v['path']} is not here")
        elif sha256_file(p) != v["sha256"]:
            bad.append(f"{name}: {v['path']} is not the bytes the round design pins ({v['sha256'][:12]})")
    for arm, v in ARMS.items():
        got = d["arms"].get(arm) or {}
        diff = sorted(k for k in v if got.get(k) != v[k])
        if diff:
            bad.append(f"{arm}: the round design's arm differs from the module's in {diff}")
    if sorted(d["arms"]) != sorted(ARMS) or d["kind"] != KIND or int(d["seed"]) != SEED:
        bad.append("the round design names other arms, kind or seed than the module")
    return bad


def imported(name: str, root: Path = REPO) -> dict:
    v = round_design(root)["imports"][name]
    p = Path(root) / v["path"]
    if not p.is_file() or sha256_file(p) != v["sha256"]:
        raise NextError(f"{v['path']} is not the bytes the round design pins ({name})")
    return read_json(p)


def imported_pin(name: str, root: Path = REPO) -> dict:
    v = round_design(root)["imports"][name]
    return {"path": v["path"], "sha256": v["sha256"]}


# ---- the mapping --------------------------------------------------------------------------------------------------

def teacher_depth(root: Path = REPO) -> tuple[int, int]:
    """(the teacher's blocks, the student's), from the selection design (never retyped)."""
    d = imported("selection_design", root)
    return int(d["selection"]["n_layers"]), int(d["selection"]["keep"])


def kept_layers(arm: str, root: Path = REPO) -> list[int]:
    """The arm's kept teacher layers: its selection init record's (the weights' own record), checked against the
    original FL arm's executed mapping (each original span STARTS with its kept layer) and the FL training design."""
    sel = imported(PIN[arm]["selection"], root)
    kept = [int(x) for x in sel["checkpoint"]["kept"]]
    orig = imported(PIN[arm]["init"], root)["execution"]
    if [s[0] for s in orig["spans"]] != kept:
        raise NextError(f"{arm}: the original arm's spans do not start at the selection's kept layers")
    fl = imported("fl_training_design", root)["schedules"][ARMS[arm]["original_base"]]
    if [int(x) for x in fl["kept_layers"]] != kept:
        raise NextError(f"{arm}: the FL design's kept layers are not the selection's")
    n, k = teacher_depth(root)
    if len(kept) != k or kept[0] != 0 or kept[-1] != n - 1:
        raise NextError(f"{arm}: {kept} is not {k} kept layers with both endpoints of {n}")
    return kept


def original_schedule(arm: str, root: Path = REPO) -> dict:
    """The original FL arm's executed mapping, from its sealed recurrent init record."""
    return imported(PIN[arm]["init"], root)["execution"]


def a_next(p: int, kept: list[int]) -> int:
    return min(k for k in kept if k >= p)


def a_prev(p: int, kept: list[int]) -> int:
    return max(k for k in kept if k <= p)


def mapping_problems(sch: dict, kept: list[int], n: int) -> list[str]:
    """Why ``sch`` is not the next-kept mapping over ``kept`` (empty when it is): every logical position covered once,
    16 blocks and 36 positions, each position's block holding a_next(p), each kept position on its own block, each
    span ending at its block's source, the hidden-state targets the logical positions."""
    l2b, spans, src = sch["layer_to_block"], sch["spans"], sch["block_source_teacher_layer"]
    bad = []
    if len(l2b) != n or sch["n_logical_layers"] != n:
        bad.append(f"{len(l2b)} logical positions, not {n}")
    if sorted(set(l2b)) != list(range(len(kept))) or sch["n_parameter_blocks"] != len(kept):
        bad.append(f"blocks {sorted(set(l2b))} are not 0 .. {len(kept) - 1}, each executed")
    if [p for s in spans for p in s] != list(range(n)):
        bad.append("the spans do not cover 0 .. n-1 once, in order")
    if src != kept:
        bad.append("a block's source teacher layer is not the kept layer of the same index")
    bad += [f"position {p}: block {b} holds teacher layer {kept[b]}, a_next is {a_next(p, kept)}"
            for p, b in enumerate(l2b) if kept[b] != a_next(p, kept)]
    bad += [f"kept layer {k} does not run its own block" for j, k in enumerate(kept) if l2b[k] != j]
    bad += [f"block {j}'s span {s} does not end at its source {kept[j]}" for j, s in enumerate(spans) if s[-1] != kept[j]]
    if sch["root_layer_of_layer"] != list(range(n)):
        bad.append("a logical position does not stand where the teacher layer of its index stood")
    if sum(sch["executions_per_block"]) != n:
        bad.append("the executions do not sum to the logical depth")
    return bad


def schedule(arm: str, root: Path = REPO) -> dict:
    """The arm's executed mapping under the next-kept rule, beside the original arm's: each block's source teacher
    layer, its logical positions and executions before and after, every position's executed teacher layer before and
    after, the longest blocks and the endpoints, all from K (never from a span's first member)."""
    from aadistill.initialization.adapters.recurrent_depth import block_calls, schedule_from_spans
    from aadistill.initialization.planning.layer_merge import spans_to_next_kept_block
    n, _k = teacher_depth(root)
    kept = kept_layers(arm, root)
    spans = [list(s) for s in spans_to_next_kept_block(n, kept)]
    got = schedule_from_spans([tuple(s) for s in spans])
    l2b = got["layer_to_block"]
    calls = block_calls(l2b)
    orig = original_schedule(arm, root)
    ocalls = block_calls(orig["layer_to_block"])
    sch = {"fill": "next", "rule": round_design(root)["mapping"]["rule"], "kept_layers": kept, "spans": spans,
           "layer_to_block": l2b, "root_layer_of_layer": got["root_layer_of_layer"],
           "n_logical_layers": len(l2b), "n_parameter_blocks": len(spans),
           "executions_per_block": [len(s) for s in spans], "block_source_teacher_layer": list(kept)}
    bad = mapping_problems(sch, kept, n)
    if bad:
        raise NextError(f"{arm}: {bad}")
    if [kept[b] for b in orig["layer_to_block"]] != [a_prev(p, kept) for p in range(n)]:
        raise NextError(f"{arm}: the original mapping is not the previous-kept rule over the same kept layers")
    sch["executed_teacher_layer"] = {"before": [kept[b] for b in orig["layer_to_block"]], "after": [kept[b] for b in l2b]}
    sch["blocks"] = [{"block": j, "source_teacher_layer": k, "source_teacher_layer_1based": k + 1,
                      "logical_positions_before": list(ocalls[j]), "logical_positions_after": list(calls[j]),
                      "executions_before": len(ocalls[j]), "executions_after": len(calls[j])}
                     for j, k in enumerate(kept)]
    sch["changed_positions"] = [{"position": p, "before": kept[ob], "after": kept[nb]}
                                for p, (ob, nb) in enumerate(zip(orig["layer_to_block"], l2b)) if ob != nb]
    m = max(sch["executions_per_block"])
    sch["longest"] = {"executions": m, "blocks": [j for j, s in enumerate(spans) if len(s) == m],
                      "source_teacher_layers": [kept[j] for j, s in enumerate(spans) if len(s) == m],
                      "logical_positions": {str(j): list(calls[j]) for j, s in enumerate(spans) if len(s) == m}}
    sch["endpoints"] = {"first": {"logical_position": 0, "block": l2b[0], "source_teacher_layer": kept[l2b[0]],
                                  "executions": len(calls[l2b[0]])},
                        "last": {"logical_position": n - 1, "block": l2b[-1], "source_teacher_layer": kept[l2b[-1]],
                                 "executions": len(calls[l2b[-1]])},
                        "both_kept": kept[0] == 0 and kept[-1] == n - 1}
    sch["hidden_state_pairs"] = [[p, p] for p in range(n)]
    return sch


def boundary_checks(root: Path = REPO) -> dict:
    """The brief's four execution counts (``mapping.expected``), each against the derivation: checked, never used to
    build it."""
    exp = round_design(root)["mapping"]["expected"]
    out, ok = {}, True
    for arm in ORDER:
        sch = schedule(arm, root)
        for t, want in exp[arm]["teacher_layer_executions"].items():
            j = sch["kept_layers"].index(int(t))
            got = {"before": sch["blocks"][j]["executions_before"], "after": sch["blocks"][j]["executions_after"]}
            out[f"{arm}:T{t}"] = {"teacher_layer": int(t), "block": j, "expected": want, "derived": got,
                                  "holds": got == want}
            ok &= got == want
    return {"checks": out, "all_hold": ok}


def mapping_doc(root: Path = REPO) -> dict:
    """``results/fl_next_mapping.json``: both arms' exact mappings, old and new, block by block and position by
    position, with the boundary checks."""
    return {"schema": "aadistill.stage1.depth_recurrence.fl_next_mapping/v1", "round": ROUND,
            "round_design": {"path": rel(ROUND_DESIGN), "sha256": sha256_file(Path(root) / rel(ROUND_DESIGN))},
            "index_base": 0, "rule": round_design(root)["mapping"]["rule"],
            "arms": {arm: {"label": ARMS[arm]["label"], "original_arm": ARMS[arm]["original_arm"],
                           **schedule(arm, root)} for arm in ORDER},
            "boundary_checks": boundary_checks(root),
            "span_start_readers_not_used": list(SPAN_START_READERS),
            "authorizes": "nothing"}


# ---- the recurrent configs ---------------------------------------------------------------------------------------

def recurrent_config_path(arm: str) -> Path:
    return REPO / f"configs/stages/stage-1/depth_recurrence/recurrent_config_{ARMS[arm]['original_base'].lower()}_next.json"


def config_text(arm: str, root: Path = REPO) -> str:
    """The arm's recurrent config: the selection init's own 16-block config (``base_config_real.json``, byte for byte
    the relay copy's) through `recurrent_config_from` with the next-kept ``layer_to_block``; the original arm's format
    (two-space JSON, sorted keys, newline). It differs from the original arm's config in ``layer_to_block`` alone."""
    from aadistill.initialization.adapters.recurrent_depth import recurrent_config_from
    base_pin = imported_pin("base_config", root)
    sel = imported(PIN[arm]["selection"], root)
    if sel["checkpoint"]["files_sha256"]["config.json"] != base_pin["sha256"]:
        raise NextError(f"{arm}: the selection init's config is not {base_pin['path']}")
    cfg = recurrent_config_from(imported("base_config", root), schedule(arm, root)["layer_to_block"])
    text = json.dumps(cfg, indent=2, sort_keys=True) + "\n"
    old = imported(PIN[arm]["config"], root)
    new = json.loads(text)
    diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
    if diff != ["layer_to_block"]:
        raise NextError(f"{arm}: the config differs from the original arm's in {diff}, not layer_to_block alone")
    return text


def config_problems(arm: str, root: Path = REPO) -> list[str]:
    p = Path(root) / rel(recurrent_config_path(arm))
    return [] if p.is_file() and p.read_text() == config_text(arm, root) else [f"{rel(recurrent_config_path(arm))} is "
                                                                              "not the derivation"]


def write_configs(root: Path = REPO) -> list[str]:
    for arm in ORDER:
        (Path(root) / rel(recurrent_config_path(arm))).write_text(config_text(arm, root))
    return [rel(recurrent_config_path(a)) for a in ORDER]


# ---- the execution settings (the FL arms' entries, under these arms) ---------------------------------------------

def execution_doc(root: Path = REPO) -> dict:
    """``execution_fl_next.json``: each original arm's entry of the FL execution file, unchanged, under its new arm (a
    file of its own: the FL plans bind theirs by sha256)."""
    src = imported("fl_execution", root)
    pin = imported_pin("fl_execution", root)
    return {"schema": src["schema"],
            "rule": (f"execution-only options of {ROUND} ({rel(DESIGN)} :: training.memory): each original arm's entry "
                     f"of {pin['path']} (sha256 {pin['sha256'][:12]}) unchanged, under its new arm. plan.py carries "
                     "the arm's entry into its training plan (execution, with this file's sha256), so a session's "
                     "one-use authorization binds it; single_operator_budget.train_driver.train_unit sets it for the "
                     "trainer process only and restores it after; never in the unit's config or its hash."),
            "arms": {arm: copy.deepcopy(src["arms"][ARMS[arm]["original_arm"]]) for arm in ORDER}}


def execution_problems(root: Path = REPO) -> list[str]:
    p = Path(root) / rel(EXECUTION)
    return [] if p.is_file() and p.read_text() == dumps(execution_doc(root)) else [f"{rel(EXECUTION)} is not the "
                                                                                    "derivation"]


# ---- the recurrent init records (the original weights, the new mapping) -----------------------------------------

def init_record_path(arm: str) -> Path:
    return LOGS / "inits" / ARMS[arm]["base"] / "init_record.json"


def selection_check_problems(arm: str, root: Path = REPO) -> list[str]:
    """The selection init stays trainable with its passed check bound to its artifact (`v3_mse_fl.selection_record`:
    `inits.record_problems` + `init_check.record_check_problems`)."""
    from stages.depth_recurrence import v3_mse_fl as FL
    try:
        rec = FL.selection_record(ARMS[arm]["original_arm"], root)
    except Exception as exc:  # noqa: BLE001
        return [f"{arm}: the selection init is not trainable: {exc}"]
    if rec is None:
        return [f"{arm}: no selection init record"]
    return [] if rec == imported(PIN[arm]["selection"], root) else [f"{arm}: the selection record read is not the pin"]


def init_record(arm: str, root: Path = REPO) -> dict:
    """``inits/<RFLN|UFLN>/init_record.json`` in `depth_recurrence.schedule`'s schema, the original arm's record with
    ONLY the arm, base, mapping, config and identity replaced: the SAME untrained weights and the same verified relay
    copy (one physical object with the original arm), the next-kept mapping, its own recurrent config, hence its own
    execution digest (`schedule.execution_digest`: weights + config)."""
    from stages.depth_recurrence import schedule as SCH
    bad = selection_check_problems(arm, root) + config_problems(arm, root)
    if bad:
        raise NextError("; ".join(bad))
    orig = imported(PIN[arm]["init"], root)
    sel = imported(PIN[arm]["selection"], root)
    w = sel["checkpoint"]["files_sha256"]["model.safetensors"]
    if orig["checkpoint"]["files_sha256"]["model.safetensors"] != w or orig["relay"]["init"] != sel["relay"]["init"]:
        raise NextError(f"{arm}: the original arm's init record does not hold the selection's weights and relay copy")
    cfg = Path(root) / rel(recurrent_config_path(arm))
    csha = sha256_file(cfg)
    digest = SCH.execution_digest(w, csha)
    sch = schedule(arm, root)
    base = ARMS[arm]["base"]
    rec = copy.deepcopy(orig)
    rec.update({
        "arms": [arm], "path": base,
        "commit": {"selected_rows": [{"state_id": f"recurrent_{base.lower()}/{digest[:32]}",
                                      "path": f"the {base} base executed on its 36-logical-layer next-kept schedule",
                                      "artifact_digest": digest, "single_shard_sha256": w}]},
        "fixed_by": f"{rel(DESIGN)} :: arms.{arm}.base = {base}"})
    rec["checkpoint"]["artifact_digest"] = digest
    rec["checkpoint"]["files_sha256"] = {"model.safetensors": w, "config.json": csha}
    rec["execution"] = {**{k: sch[k] for k in ("layer_to_block", "root_layer_of_layer", "n_logical_layers",
                                               "n_parameter_blocks", "spans", "executions_per_block")},
                        "config": {"path": rel(recurrent_config_path(arm)), "sha256": csha},
                        "fill": "next", "block_source_teacher_layer": sch["block_source_teacher_layer"],
                        "block_logical_positions": {str(b["block"]): b["logical_positions_after"] for b in sch["blocks"]},
                        "rule": round_design(root)["mapping"]["rule"]}
    rec["same_weights_as"] = {"arm": ARMS[arm]["original_arm"], "init_record": imported_pin(PIN[arm]["init"], root),
                              "artifact_digest": orig["checkpoint"]["artifact_digest"], "model_safetensors_sha256": w,
                              "relay_prefix": sel["relay"]["init"]["prefix"],
                              "rule": "the original arm's untrained selection init byte for byte (no new weights, no "
                                      "upload); only the recurrent config differs, so the execution digest differs"}
    return rec


def init_record_problems(rec: dict, arm: str, root: Path = REPO) -> list[str]:
    try:
        want = init_record(arm, root)
    except Exception as exc:  # noqa: BLE001
        return [f"the {ARMS[arm]['base']} init record does not derive: {exc}"]
    bad = [k for k in sorted(set(want) | set(rec)) if rec.get(k) != want.get(k)]
    return [f"the record differs from the derivation in {bad}"] if bad else []


def write_init_records(root: Path = REPO) -> list[str]:
    out = []
    for arm in ORDER:
        p = Path(root) / rel(init_record_path(arm))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(init_record(arm, root), indent=1) + "\n")
        out.append(rel(p))
    return out


# ---- the training design (the FL design, the arms and their mappings replaced) ----------------------------------

def schedule_entry(arm: str, root: Path = REPO) -> dict:
    sch = schedule(arm, root)
    p = Path(root) / rel(recurrent_config_path(arm))
    base = ARMS[arm]["base"]
    return {"of": f"the {base} base ({ARMS[arm]['label']}): the {ARMS[arm]['selection_arm']} init's 16 kept blocks "
                  "on the next-kept fill",
            "rule": "recurrent_depth.schedule_from_spans(layer_merge.spans_to_next_kept_block(36, the kept layers)): "
                    "a_next(p) = min{k in K : k >= p}; block j (teacher layer K[j]'s weights) runs |S_j| times in a "
                    "row; logical position p stands where teacher layer p stood",
            "base_config": imported_pin("base_config", root), "status": "DERIVED",
            **{k: sch[k] for k in ("kept_layers", "spans", "layer_to_block", "root_layer_of_layer", "n_parameter_blocks",
                                   "n_logical_layers", "executions_per_block", "block_source_teacher_layer", "blocks",
                                   "longest", "endpoints")},
            "original": {"base": ARMS[arm]["original_base"], "layer_to_block": original_schedule(arm, root)["layer_to_block"]},
            "config": {"path": rel(recurrent_config_path(arm)), "sha256": sha256_file(p) if p.is_file() else None}}


def arm_entry(arm: str, src_arm: dict, root: Path = REPO) -> dict:
    a = copy.deepcopy(src_arm)
    sel = imported(PIN[arm]["selection"], root)
    a.update({
        "label": (f"{ARMS[arm]['label']}: {ARMS[arm]['original_label']}'s 16 kept blocks and untrained weights on 36 "
                  "logical layers, each deleted position filled by the NEXT kept layer's block; V3-MSE-R's per-token "
                  "normalized hidden-state term at weight 2.5 on every logical layer"),
        "base": ARMS[arm]["base"]})
    a["init"] = {**src_arm["init"], "init_record": rel(init_record_path(arm)),
                 "original_init_record": imported_pin(PIN[arm]["init"], root),
                 "rule": "the original arm's untrained selection init, teacher blocks verbatim (the same bytes and relay "
                         "copy): never a trained final, never merged, averaged or rebuilt"}
    if (a["init"]["model_safetensors_sha256"], a["init"]["artifact_digest"]) != (
            sel["checkpoint"]["files_sha256"]["model.safetensors"], sel["checkpoint"]["artifact_digest"]):
        raise NextError(f"{arm}: the original arm's design names other init weights than its selection record")
    return a


def design_doc(root: Path = REPO) -> dict:
    """The FL training design (`imports.fl_training_design`) with ONLY: schema, status, derived_from_fl, round, arms,
    the training keys naming the arms (unit_order, plans, seed_decision), schedules (the two next-kept mappings),
    storage.phase_2_finals (the arm names), comparator, analysis, not_authorized and authorizes. The recipe, the
    hidden-state term, the monitor, the save points, the evaluation and the pair execution are the FL design's."""
    rd = round_design(root)
    src = imported("fl_training_design", root)
    out = copy.deepcopy(src)
    out["schema"] = "aadistill.stage1.depth_recurrence.fl_next_training_design/v1"
    out["status"] = rd["status"]
    out["derived_from_fl"] = {**imported_pin("fl_training_design", root),
                              "rule": "every key not replaced here is the FL design's (design_diff lists each replaced "
                                      "key and why)"}
    out["round"] = {"design": {"path": rel(ROUND_DESIGN), "sha256": sha256_file(Path(root) / rel(ROUND_DESIGN))},
                    "name": ROUND, "kind": KIND, "question": rd["question"]}
    out["arms"] = {arm: arm_entry(arm, src["arms"][ARMS[arm]["original_arm"]], root) for arm in ORDER}
    tr = out["training"]
    tr["unit_order"] = {"arms": list(ORDER), "seeds": [SEED]}
    tr["plans"] = {arm: f"{rel(LOGS)}/plans/training_plan_{arm}.json (depth_merge/plan.py --arm {arm} --init-record "
                        f"{rel(init_record_path(arm))})" for arm in ORDER}
    tr["seed_decision"] = {**tr["seed_decision"], "arm": list(ORDER), "kind": KIND,
                           "decision": "maintainer brief 2026-12-18: one seed (20260726) per arm, both arms trained in "
                                       "parallel after U-FL-Merge; no second seed started automatically"}
    out["schedules"] = {"rule": src["schedules"]["rule"], **{ARMS[a]["base"]: schedule_entry(a, root) for a in ORDER}}
    st = out["storage"]
    st["phase_2_finals"] = {"placement": {a: "relay" for a in ORDER},
                            "_placement": "each final kept on the relay until its dev-box copy verifies and a closed-"
                                          "out session shows it evaluated in both modes (the storage plan of "
                                          "results/fl_next_quote.json); every protected weight is KEPT (never "
                                          "deleted): its bytes and identity never change, its place may, by a "
                                          "verified relocation record"}
    pin = imported_pin("fl_result", root)
    out["comparator"] = {a: {"unit": f"{ARMS[a]['original_arm']}-s{SEED}", "role": f"the direct comparator of {a}",
                             "result": pin["path"], "run": "logs/stages/stage-1/depth_recurrence/runs/"
                                                           "v3_mse_fl_train_20261215_153450",
                             "final": imported_pin(PIN[a]["finals"], root)["path"],
                             "plan": imported_pin(PIN[a]["plan"], root)["path"],
                             "reuse": "sealed training and evaluation, never retrained or re-evaluated"}
                         for a in ORDER}
    out["comparator"]["references"] = {k: src["comparator"][k] for k in ("v3_mse_r", "r")}
    out["analysis"] = {"comparisons": rd["comparisons"], **rd["analysis"]}
    out["not_authorized"] = list(rd["not_authorized"])
    out["authorizes"] = f"nothing: a {KIND} grant would fund the one parallel session"
    return out


def write_design(root: Path = REPO) -> dict:
    d = design_doc(root)
    (Path(root) / rel(DESIGN)).write_text(dumps(d))
    return d


def design_problems(root: Path = REPO) -> list[str]:
    p = Path(root) / rel(DESIGN)
    if not p.is_file():
        return [f"{rel(DESIGN)} is not written"]
    return [] if p.read_text() == dumps(design_doc(root)) else [f"{rel(DESIGN)} is not the generated design"]


#: every key of the FL design this design may change, with why (design_diff refuses any other)
ALLOWED = {
    "schema": "this design's own schema",
    "status": "this design's own status",
    "derived_from_fl": "names the design it is derived from",
    "round": "names the round design, the kind and the frozen question",
    "arms": "the two new arms replace the FL arms (label, base, init; everything else of each arm is its original's)",
    "training.unit_order": "the two new arms",
    "training.plans": "the two new arms' plan paths",
    "training.seed_decision": "the arms and the kind of this round (seed 20260726 unchanged)",
    "schedules": "each arm's next-kept mapping over its original kept layers",
    "storage.phase_2_finals": "the placement names the new arms",
    "comparator": "each new arm's original FL arm (direct comparator), V3-MSE-R and R (references), all reused",
    "analysis": "the two paired comparisons of the brief (new minus original, both modes)",
    "not_authorized": "this round's exclusions",
    "authorizes": "the kind of this round",
}
#: the arm entry's leaves that may differ from its original FL arm's
ARM_ALLOWED = ("label", "base", "init")


def _flat(o, prefix: str = "") -> dict:
    from stages.depth_recurrence import v3_mse_fl as FL
    return FL._flat(o, prefix)


def design_diff(root: Path = REPO) -> dict:
    """Field by field: this design against the FL design (every changed leaf under an ALLOWED key with its reason), and
    each arm's entry against its original arm's (every changed leaf named, each under ARM_ALLOWED)."""
    src = imported("fl_training_design", root)
    new = design_doc(root)
    a, b = _flat(src), _flat(new)
    changed = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))

    def key_of(path: str) -> str | None:
        return next((k for k in sorted(ALLOWED, key=len, reverse=True) if path == k or path.startswith(k + ".")), None)
    rows = [{"field": f, "fl": a.get(f, "<absent>"), "this": b.get(f, "<absent>"), "allowed_by": key_of(f),
             "why": ALLOWED.get(key_of(f) or "")} for f in changed if not f.startswith("arms.")]
    arm_rows, arm_outside = {}, {}
    for arm in ORDER:
        sa, na = _flat(src["arms"][ARMS[arm]["original_arm"]]), _flat(new["arms"][arm])
        arm_rows[arm] = [{"field": f, "original": sa.get(f, "<absent>"), "this": na.get(f, "<absent>")}
                         for f in sorted(set(sa) | set(na)) if sa.get(f, "<absent>") != na.get(f, "<absent>")]
        arm_outside[arm] = [r["field"] for r in arm_rows[arm]
                            if not any(r["field"] == k or r["field"].startswith(k + ".") for k in ARM_ALLOWED)]
    return {"schema": "aadistill.stage1.depth_recurrence.fl_next_design_diff/v1",
            "fl_design": imported_pin("fl_training_design", root), "design": rel(DESIGN),
            "changed": rows, "outside_allowed": [r["field"] for r in rows if r["allowed_by"] is None],
            "arms": arm_rows, "arm_fields_allowed": list(ARM_ALLOWED), "arm_outside_allowed": arm_outside,
            "allowed": ALLOWED,
            "rule": "the science may change only by the mapping (which kept layer fills each deleted position) and the "
                    "run identities, placement and comparator; the kept layers, weights, recipe, data, steps, loss, "
                    "monitor, evaluation and execution settings are the original arms' leaf for leaf"}


# ---- the plans ----------------------------------------------------------------------------------------------------

#: why each plan leaf may differ from the original arm's committed plan; every other leaf is compared and must be equal
PLAN_REASONS = {
    "arm": "the arm's own name",
    "unit_order": "the arm's unit name",
    "design_sha256": "this round's training design (the FL design, the arms and their mappings replaced)",
    "init_record.path": "the arm's own recurrent init record",
    "init_record.sha256": "the arm's own recurrent init record",
    "init_record.artifact_digest": "the execution digest of the same weights under the next-kept config",
    "derivation_checks": "the derivation's checks name the arm's own unit",
    "engine_validation.record": "the engine check is run for this arm's own mapping (the original arm's PASS does not "
                                "cover it)",
    "engine_validation.engine_context": "the engine check's context names this arm's init",
    "execution.source": "the arm's own execution file (the original arm's entry unchanged)",
    "units.0.unit": "the arm's unit name",
    "units.0.arm": "the arm's own name",
    "units.0.initialization.artifact_digest": "the execution digest of the same weights under the next-kept config",
    "units.0.initialization.init_record": "the arm's own recurrent init record",
    "units.0.initialization.recurrent_config": "the next-kept recurrent config (layer_to_block alone differs)",
    "units.0.initialization.execution.layer_to_block": "the next-kept mapping",
    "units.0.config.run_name": "the arm's run name",
    "units.0.config.student_path": "where the arm's init is staged on the pod",
    "units.0.config.out_dir": "where the arm's training writes on the pod",
    "units.0.config.lineage.initialization.provenance": "the arm's own init record (path and sha256)",
    "seed_decision.decision": "this round's seed decision (the seed value itself is compared and equal)",
    "seed_decision.arm": "the two arms this decision covers",
    "seed_decision.kind": "the pair kind that trains them"}
PLAN_ALLOWED = tuple(PLAN_REASONS)
#: leaves that MUST be equal to the original plan's (named so a regression in a reason above cannot widen them):
#: the same weights, the same relay copy, the same hidden-state pairs, the same recipe
PLAN_EQUAL = ("units.0.config.lineage.initialization.model_safetensors_sha256", "units.0.initialization.relay",
              "init_record.model_safetensors_sha256", "units.0.config.loss", "units.0.config.optimizer",
              "units.0.config.schedule", "units.0.config.data", "units.0.config.batch", "units.0.config.seed",
              "units.0.seed", "units.0.config.gradient_monitor", "units.0.config.state_probe",
              "units.0.initialization.execution.root_layer_of_layer",
              "units.0.initialization.execution.n_logical_layers",
              "units.0.initialization.execution.n_parameter_blocks", "evaluation_protocol", "checkpoint_policy",
              "execution.trainer_env", "execution.deviation", "execution.evidence")


def plan(arm: str, root: Path = REPO) -> dict:
    """The arm's training plan (`depth_merge.plan.derive`) from its recurrent init record."""
    from stages.depth_merge import plan as PL
    p = Path(root) / rel(init_record_path(arm))
    if not p.is_file():
        raise NextError(f"{arm}: no {rel(init_record_path(arm))} (fl_next.py init-records --write)")
    return PL.derive(arm, p, root)


def plan_diff(arm: str, doc: dict, root: Path = REPO) -> dict:
    """The arm's derived plan against its original arm's committed plan, leaf by leaf: every changed leaf under
    PLAN_ALLOWED with its reason, and every PLAN_EQUAL subtree equal."""
    src = imported(PIN[arm]["plan"], root)
    a, b = _flat(src), _flat(doc)
    changed = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))

    def key(f):
        return next((k for k in PLAN_ALLOWED if f == k or f.startswith(k + ".")), None)
    rows = [{"leaf": f, "original": a.get(f, "<absent>"), "this_arm": b.get(f, "<absent>"), "allowed_by": key(f),
             "reason": PLAN_REASONS.get(key(f)) if key(f) else "NOT ALLOWED"} for f in changed]
    equal_broken = [f for f in changed if any(f == k or f.startswith(k + ".") for k in PLAN_EQUAL)]
    return {"arm": arm, "against": imported_pin(PIN[arm]["plan"], root), "leaves_compared": len(set(a) | set(b)),
            "changed": changed, "outside_allowed": [f for f in changed if key(f) is None],
            "must_be_equal": list(PLAN_EQUAL), "equal_broken": equal_broken, "rows": rows}


def plan_problems(root: Path = REPO) -> list[str]:
    from stages.depth_merge import plan as PL
    bad = []
    for arm in ORDER:
        p = PL.out_path(arm)
        try:
            doc = plan(arm, root)
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{arm}: the plan does not derive: {exc}")
            continue
        if not p.is_file() or p.read_text() != PL.render(doc):
            bad.append(f"{rel(p)} is not the derivation")
        d = plan_diff(arm, doc, root)
        bad += [f"{arm}: plan leaf {f} differs outside the declared fields" for f in d["outside_allowed"]]
        bad += [f"{arm}: plan leaf {f} must equal the original's" for f in d["equal_broken"]]
    return bad


def write_plans(root: Path = REPO) -> dict:
    from stages.depth_merge import plan as PL
    out = {"schema": "aadistill.stage1.depth_recurrence.fl_next_plan_diff/v1", "arms": {}}
    for arm in ORDER:
        doc = plan(arm, root)
        d = plan_diff(arm, doc, root)
        if d["outside_allowed"] or d["equal_broken"]:
            raise NextError(f"{arm}: {d['outside_allowed']} {d['equal_broken']}")
        PL.out_path(arm).write_text(PL.render(doc))
        out["arms"][arm] = {"plan": {"path": rel(PL.out_path(arm)), "sha256": sha256_file(PL.out_path(arm))}, **d}
    out["rule"] = ("each plan against its ORIGINAL arm's committed plan (the comparison base), leaf by leaf, a leaf "
                   "absent on one side compared as '<absent>' (never as null): every changed leaf is under a declared "
                   "key with its reason, and the weights, relay copy, recipe, loss (the hidden-state pairs), monitor, "
                   "data, schedule, evaluation and execution settings are equal")
    (Path(root) / rel(PLAN_DIFF)).write_text(dumps(out))
    return out


# ---- the quote: the FL pair session's measured terms ------------------------------------------------------------

GPU = "NVIDIA L40S"
#: the price bound per L40S the grants use (`dmr1_v3_mse_fl_train_grant.json :: gpus`)
PRICE_BOUND = 1.11
TEARDOWN_RESERVE_USD = 1.0
FL_RUN = "logs/stages/stage-1/depth_recurrence/runs/v3_mse_fl_train_20261215_153450"
#: U-FL-Merge's training session as recorded at its issue (session commit f40ef087), the round it waits for
MERGE_RUN = "logs/stages/stage-1/depth_recurrence/runs/ufl_merge_train_20261218_114503"
MERGE_COMMITTED_BEFORE_USD = 1394.8584           #: the project's committed spend read live before that issue
MERGE_EXPECTED_USD = 27.34                       #: results/ufl_merge_quote.json :: train expected
MERGE_CAP_USD = 38.0
MERGE_RESERVE_USD = 1.0
MERGE_PRICE_PER_HOUR = 1.09                      #: its pod's price (runtime/session.json :: actual_price_per_hour)
PROJECT_CAP_USD = 1465.0                         #: dmr1_ufl_merge_build_grant.json :: project_cumulative_cap_usd
GIB = 2 ** 30
#: the pod's Container Disk (AGENTS.md P8.5): the FL pair's derived peak, results/phase_b_storage_2026-12-15.json ::
#: phase_b_container_disk (shared 28.64 GB + 2 x 58.80 GB per arm = 146.2 GB, the ~20 GB image the one estimate), plus
#: a margin of about a third; the launcher registers it (`launch.VARIANT.pair_disk_gb`)
CONTAINER_DISK_GB = 200


def _markers(p: Path) -> dict[str, float]:
    import calendar
    out = {}
    for line in Path(p).read_text().splitlines():
        if "MARKER:" in line:
            t = calendar.timegm(time.strptime(line.split()[0], "%Y-%m-%dT%H:%M:%SZ"))
            out.setdefault(line.split("MARKER:", 1)[1].strip(), float(t))
    return out


def fl_pair_measured(root: Path = REPO) -> dict:
    """The FL pair session's measured parts (the same workload: two 16-block, 36-logical-layer arms, the same recipe,
    pod, flow and evaluation), per arm and the slowest arm's; minutes."""
    run = Path(root) / FL_RUN
    ms = _markers(run / "evidence/driver.status")
    ses = read_json(run / "runtime/session.json")
    created = float(ses["start"]["start_epoch"])
    per = {}
    for a in ("depth_loop_rfl_mse", "depth_loop_ufl_mse"):
        u, p = f"{a}-s{SEED}", f"ARM_{a}="
        sp = read_json(run / f"evidence/{a}/{u}/savepoints.json")
        fin = read_json(run / f"evidence/{a}/{u}/final.json")
        per[a] = {"setup": (ms["SETUP_DONE"] - created) / 60,
                  "engine_check": (ms[p + "ENGINE_CHECK_PASSED"] - ms[p + "ENGINE_CHECK_START"]) / 60,
                  "setup_to_train_start": (ms[f"{p}TRAIN_START:{u}"] - ms["SETUP_DONE"]) / 60,
                  "training": (ms[f"{p}TRAINED:{u}"] - ms[f"{p}TRAIN_START:{u}"]) / 60,
                  "final_durable": (ms[f"{p}FINAL_DURABLE:{u}"] - ms[f"{p}TRAINED:{u}"]) / 60,
                  "evaluation_thinking": (ms[f"{p}EVAL_DONE:{u}:H-T"] - ms[f"{p}EVAL_START:{u}:H-T"]) / 60,
                  "evaluation_non_thinking": (ms[f"{p}EVAL_DONE:{u}:H-N"] - ms[f"{p}EVAL_START:{u}:H-N"]) / 60,
                  "session_end": (ms["ALL_DONE"] - ms[f"{p}UNIT_DONE:{u}"]) / 60,
                  "save_point_copy_max": max(float(r["upload_seconds"]) + float(r["verify_seconds"]) for r in sp) / 60,
                  "final_copy": (float(fin["upload_seconds"]) + float(fin["verify_seconds"])) / 60}
    slow = {k: max(v[k] for v in per.values()) for k in next(iter(per.values()))}
    out = read_json(run / "closeout/outcome.json")["money"]
    return {"run": Path(FL_RUN).name, "per_arm": {a: {k: round(x, 2) for k, x in v.items()} for a, v in per.items()},
            "slowest_arm": {k: round(x, 2) for k, x in slow.items()},
            "step_seconds_slowest": round(slow["training"] * 60 / 9701, 4),
            "created_to_all_done_minutes": round((ms["ALL_DONE"] - created) / 60, 2),
            "elapsed_minutes": float(out["elapsed_minutes"]), "price_per_hour": float(out["price_per_hour"]),
            "all_in_usd": float(out["all_in_usd"]), "gpu_usd": float(out["gpu_usd"]), "disk_usd": float(out["disk_usd"]),
            "container_disk_gb": 300}


def terms(price: float = PRICE_BOUND, root: Path = REPO) -> dict:
    """The pair session's attempt rule, driver minutes and caps: the FL round's rule (`fl_quote.attempt_rules`,
    `driver_minutes_for`: the same bound factors, barrier, relay serialization and assumed slowdown) on the FL PAIR's
    measured terms (its slowest arm), priced by the launcher's own arithmetic for this kind (its Container Disk
    included); a later attempt of one arm alone gets the one-arm rule."""
    from stages.depth_merge import session as S
    from stages.depth_recurrence import fl_quote as FQ
    from stages.depth_recurrence import launch as L
    m = fl_pair_measured(root)
    pair_rule, one_rule = FQ.attempt_rules(m["slowest_arm"], price)
    basis = ("measured: the FL pair session's slowest arm (" + m["run"] + "): setup-to-train-start, step time "
             "(training minutes / 9,701 steps, validations, monitor nodes and save points included, two trainers on "
             "one pod), both evaluations and the final's copy (upload + verifying download); assumed: 40 s per "
             "monitor node, 30 min for the init's fetch, 10 min closeout")
    for r in (pair_rule, one_rule):
        r["measured_in"] = {"fl_pair": m["run"]}
        r["basis"] = basis
    pair = FQ.driver_minutes_for(pair_rule, training_bound=FQ.TRAINING_BOUND / (1 + FQ.PAIR_TRAINING_SLOWDOWN))
    one = FQ.driver_minutes_for(one_rule, training_bound=FQ.TRAINING_BOUND)

    def priced(minutes: float, gpus: int, arm: str | None) -> dict:
        got = S.launcher_pricing(L.VARIANT, L.Authorization, KIND, arm, price * gpus)(minutes)
        return {"price_per_hour_pod": round(price * gpus, 4), "disk_gb": got["launch"].disk_gb,
                "hard_terminate_minutes": round(got["plan"].hard_terminate_minutes, 1), **got["all_in"]}
    cap = priced(pair["driver_minutes"], 2, None)
    one_cap = priced(one["driver_minutes"], 1, ORDER[0])
    from shared.study_engineering import DISK_USD_PER_GB_MONTH
    rate = 2 * price + CONTAINER_DISK_GB * DISK_USD_PER_GB_MONTH / (24 * 30.4375)
    expected = round(m["elapsed_minutes"] / 60 * rate, 2)
    return {"kind": KIND, "gpus": 2, "fl_pair_measured": m, "attempt_rule": pair_rule, "arm_attempt_rule": one_rule,
            "pair_terms": pair, "one_arm_terms": one, "driver_minutes": pair["driver_minutes"],
            "unit_deadline_hours": pair["unit_deadline_hours"],
            "slowest_step_seconds_inside_the_deadline": round((pair["unit_deadline_hours"] * 3600 - 7 * 40.0) / 9701, 3),
            "expected_usd": expected,
            "expected_rule": (f"the FL pair's measured {m['elapsed_minutes']:.1f} billed minutes (the same work: two "
                              "16-block, 36-logical-layer trainings, two engine checks, two finals, four evaluations) at "
                              f"the price bound ${2 * price:.2f}/h plus {CONTAINER_DISK_GB} GB of Container Disk"),
            "expected_usd_at_fl_price": round(m["elapsed_minutes"] / 60 * (m["price_per_hour"] + CONTAINER_DISK_GB
                                                                         * DISK_USD_PER_GB_MONTH / (24 * 30.4375)), 2),
            "expected_usd_per_arm": round(expected / 2, 2),
            "cap": cap, "one_arm_attempt_cap": one_cap,
            "fl_grant_for_comparison": {"driver_minutes": 1768.1, "per_session_hard_cap_usd": 71.9681,
                                        "container_disk_gb": 300, "actual_usd": m["all_in_usd"],
                                        "actual_minutes": m["elapsed_minutes"]}}


def container_disk(root: Path = REPO) -> dict:
    rec = read_json(Path(root) / "logs/stages/stage-1/depth_recurrence/results/phase_b_storage_2026-12-15.json")
    cd = rec["phase_b_container_disk"]
    shared, per_arm = int(cd["shared_by_the_two_arms"]["bytes"]), int(cd["per_arm_peak"]["bytes"])
    peak = shared + 2 * per_arm
    return {"proposed_gb": CONTAINER_DISK_GB, "derived_peak_bytes": peak, "derived_peak_gb": round(peak / 1e9, 1),
            "margin_gb": round(CONTAINER_DISK_GB - peak / 1e9, 1),
            "source": "logs/stages/stage-1/depth_recurrence/results/phase_b_storage_2026-12-15.json :: "
                      "phase_b_container_disk (shared: image and environments, one teacher snapshot, one A-MIX pack, "
                      "the evaluation battery; per arm: its init, two save points while the next is written, the largest "
                      "file of a verifying download, its final and evaluations)",
            "measured": "no pod-side disk reading exists (the FL pair ran on 300 GB without a disk error); the image "
                        "and environments (~20 GB) are the one estimate",
            "fl_pair_configured_gb": 300, "single_arm_attempt_gb": 150,
            "rule": "the launcher registers it for this kind (launch.VARIANT.pair_disk_gb) and refuses a larger "
                    "--disk-gb without the maintainer's approval (study_engineering.the_storage_is_the_kinds); a later "
                    "attempt of one arm alone keeps 150 GB"}


# ---- storage: the relay and the dev box, before and after U-FL-Merge's closeout ---------------------------------

MERGE_PREFIX = "durable/stage1_depth_recurrence/depth_loop_ufl_merge_mse/"
FL_FINAL_PREFIXES = {"depth_loop_rfl_mse": "durable/stage1_depth_recurrence/depth_loop_rfl_mse/",
                     "depth_loop_ufl_mse": "durable/stage1_depth_recurrence/depth_loop_ufl_mse/"}


def relay_listing() -> dict:
    """The relay's LFS objects by path ($0, read-only): every object's size (the billing basis)."""
    import os
    from huggingface_hub import HfApi
    from shared.deployment import MAIN_RELAY
    tok = Path(os.path.expanduser("~/.cache/huggingface/token")).read_text().strip()
    return {o.filename: int(o.size) for o in HfApi(token=tok).list_lfs_files(MAIN_RELAY)}


#: objects recorded by path in a relay reading: this size and above (the weights and save points); the reading's
#: ``used_bytes`` is the whole listing's sum
RECORDED_OBJECT_MIN = 64 * 2 ** 20


def relay_live() -> dict:
    from stages.depth_merge import storage as ST
    objs = relay_listing()
    big = {p: b for p, b in objs.items() if b >= RECORDED_OBJECT_MIN or p.startswith(MERGE_PREFIX)}
    return {**ST.live(), "objects": big, "objects_rule": f"every object of at least {RECORDED_OBJECT_MIN} B, and every "
            f"object of U-FL-Merge's prefix; {len(objs) - len(big)} smaller objects ({sum(objs.values()) - sum(big.values())} B) "
            "are in used_bytes only"}


def pair_need(root: Path = REPO) -> dict:
    """The pair session's relay need for a first run (`session.pair_relay_need` over each arm's
    `training_relay_need`: every object at its admission size, the shared lock, one margin)."""
    from stages.depth_merge import plan as PL
    from stages.depth_merge import session as S
    needs = {a: S.training_relay_need(a, read_json(PL.out_path(a)), {}) for a in ORDER}
    margin = max(int(n["margin_bytes"]) for n in needs.values())
    return {"arms": {a: {k: n[k] for k in ("rotation_peak_bytes", "end_bytes", "archive_bytes", "need_bytes")}
                     for a, n in needs.items()}, **S.pair_relay_need(needs, margin)}


def relay_terms(live: dict, root: Path = REPO) -> dict:
    """The relay now, after U-FL-Merge's closeout (its existing gates), and at the pair's peak, with the options."""
    objs = live["objects"]
    used, head = int(live["used_bytes"]), int(live["headroom_bytes"])
    capacity = used + head
    merge = {p: b for p, b in objs.items() if p.startswith(MERGE_PREFIX)}
    merge_stays = {p: b for p, b in merge.items() if p.startswith(MERGE_PREFIX + "statistics")}
    merge_released = {p: b for p, b in merge.items() if p not in merge_stays}
    archive = int(round_design_storage_archive(root))
    after = used - sum(merge_released.values()) + archive
    final_bytes = 8015444943            #: U-FL-Merge's final, the 16-block fp32 final's measured size (V3-MSE-R's)
    need = pair_need(root)
    fl_finals = {a: sum(b for p, b in objs.items() if p.startswith(pre)) for a, pre in FL_FINAL_PREFIXES.items()}
    head_after = capacity - after
    short = int(need["need_bytes"]) - head_after
    reloc = sum(fl_finals.values())
    return {"read_utc": live.get("utc"), "used_bytes": used, "headroom_bytes": head, "capacity_bytes": capacity,
            "capacity_gib": round(capacity / GIB, 3),
            "merge_now": {"objects": merge, "bytes": sum(merge.values()), "gib": round(sum(merge.values()) / GIB, 3),
                          "note": "U-FL-Merge's live relay objects (its init, its rotating save point, its statistics; "
                                  "its final later): none is touched by this preparation"},
            "after_merge_closeout": {
                "released_by_the_existing_gates": {
                    "objects": merge_released, "bytes": sum(merge_released.values()),
                    "gates": {"save point": "the rotation removes it once the final is durable (end of training)",
                              "init": "relocate_dms_option_a.py --ufl-merge init --retire, after training_closed_out "
                                      "(the dev-box copy is already verified)",
                              "final": f"{final_bytes} B, on the relay from the end of training: removed by "
                                       "relocate_dms_option_a.py --ufl-merge final RUN --retire once its dev-box copy "
                                       "verifies and a COMPLETE closeout shows it evaluated in both modes"}},
                "kept": {"objects": merge_stays, "plus_closeout_archive_bytes": archive,
                         "rule": "the statistics file (its evidence copy is on the dev box too, but no gate removes it) "
                                 "and the closeout archive"},
                "used_bytes": after, "used_gib": round(after / GIB, 3), "headroom_gib": round(head_after / GIB, 3)},
            "pair_need": need, "pair_need_gib": need["need_gib"],
            "shortfall_after_merge_gib": round(max(short, 0) / GIB, 3),
            "slack_after_merge_gib": round(-short / GIB, 3) if short <= 0 else None,
            "options": {
                "relocate_the_fl_finals_to_the_dev_box": {
                    "bytes": reloc, "gib": round(reloc / GIB, 3), "objects": fl_finals,
                    "slack_after_gib": round((head_after + reloc - int(need["need_bytes"])) / GIB, 3),
                    "feasible": head_after + reloc >= int(need["need_bytes"]),
                    "how": "the existing verified relocation (fetch, re-hash, structure check, retention record, then "
                           "the relay copy removed): protected models change place, never bytes or identity "
                           "(AGENTS.md 2.5); no pod of this round reads them (their sealed results are the "
                           "comparators)",
                    "needs": "the maintainer's approval (a relocation of protected weights is outside this brief)"},
                "the_new_finals": "each new final stays on the relay after the session (the FL finals' former room), "
                                  "or comes to the dev box in the FL finals' place: the dev box cannot hold the FL "
                                  "finals AND the new finals beside U-FL-Merge's final (dev_box.after)",
                "not_considered": "buying HF storage or a network volume (not authorized); deleting protected or "
                                  "historical weights (not this brief); a save point on the dev box (its uplink makes "
                                  "a restore take hours)"},
            "rule": "used = the sum of list_lfs_files (the billing basis); capacity = used + the bisected headroom; "
                    "after U-FL-Merge's closeout = used less its objects its gates release plus its closeout archive; "
                    "the pair's need from session.pair_relay_need (re-derived at the launch's relay_room gate)"}


def round_design_storage_archive(root: Path = REPO) -> int:
    from stages.depth_merge import common as DC
    return int(DC.design_of(ORDER[0])["storage"]["closeout_archive_bytes_bound"])


def dev_box_live() -> dict:
    import shutil
    store = Path.home() / "aad-artifacts"
    free = shutil.disk_usage(store if store.exists() else Path.home()).free
    return {"path": str(store), "free_bytes": free, "free_gib": round(free / GIB, 3), "utc": utc(),
            "note": "the filesystem is shared with another project; its use moves without this project"}


def _du(p: Path) -> int:
    import os
    total = 0
    for dp, _dn, fn in os.walk(p):
        for f in fn:
            try:
                total += os.lstat(os.path.join(dp, f)).st_size
            except OSError:
                pass
    return total


def cleanup_candidates(root: Path = REPO) -> dict:
    """This project's temporary files on the dev box, folder by folder with its size and every tracked file that
    names it (`git grep`): candidates only, nothing deleted. The agent's own scratch is temporary and not listed."""
    import subprocess
    scratch = Path.home() / "aad-scratch"
    rows = []
    for q in sorted(scratch.iterdir()) if scratch.exists() else ():
        named = subprocess.run(["git", "grep", "-l", "-F", q.name], cwd=root, capture_output=True,
                               text=True).stdout.split()
        rows.append({"path": str(q), "bytes": _du(q) if q.is_dir() else q.stat().st_size, "named_by": named[:5],
                     "named_by_count": len(named)})
    free = [r for r in rows if not r["named_by_count"]]
    big = [r for r in rows if r["bytes"] >= 2 ** 20]
    return {"root": str(scratch), "entries": len(rows), "rows_of_a_mib_or_more": big, "bytes": sum(r["bytes"] for r in rows),
            "gib": round(sum(r["bytes"] for r in rows) / GIB, 3),
            "unnamed_bytes": sum(r["bytes"] for r in free), "unnamed_gib": round(sum(r["bytes"] for r in free) / GIB, 3),
            "rule": "candidates only: nothing is deleted by this preparation; a folder a tracked file names is checked "
                    "against that file first; weights, evidence and retention-recorded copies are never candidates; "
                    "the preparation's git worktree is removed once its commits are in the main tree"}


def dev_box_terms(dev: dict, root: Path = REPO) -> dict:
    """The dev box after U-FL-Merge's closeout, during the pair and after it, by stage: the round's weights stay here
    for the long term where they fit."""
    from stages.depth_merge import session as S
    from stages.depth_recurrence import launch as L
    final = 8015444943
    free = int(dev["free_bytes"])
    merge_ev = int(S.evidence_bound_gib("ufl_merge_train", L.VARIANT) * GIB)
    pair_ev = int(S.evidence_bound_gib(KIND, L.VARIANT) * GIB)
    reserve = 2 * GIB
    merge_final_here = free - final - merge_ev
    stages = {"now": free,
              "after_merge_final_archived": merge_final_here,
              "a_fl_finals_relocated_here_before_the_pair": merge_final_here - 2 * final,
              "a_during_the_pair": merge_final_here - 2 * final - pair_ev,
              "b_new_finals_archived_here_after_the_pair": merge_final_here - pair_ev - 2 * final}
    return {"live": dev, "final_bytes_each": final, "evidence_bound_bytes": {"ufl_merge_train": merge_ev, KIND: pair_ev},
            "reserve_bytes": reserve,
            "stages_free_bytes": stages, "stages_free_gib": {k: round(v / GIB, 3) for k, v in stages.items()},
            "after": {"merge_final_and_two_more_finals_free_gib": round((merge_final_here - pair_ev - 2 * final) / GIB, 3),
                      "fits_with_reserve": merge_final_here - pair_ev - 2 * final >= reserve,
                      "rule": "the dev box holds U-FL-Merge's final and ONE further pair of finals (the FL finals OR "
                              "the new finals), not both: the other pair stays on the relay"},
            "kept_here_already": "R's init and both R finals, V3-MSE-R's final, U-FL-Merge's init (retention records); "
                                 "never deleted",
            "cleanup": cleanup_candidates(root),
            "rule": "free bytes now (shutil.disk_usage), less U-FL-Merge's final (its archive plan) and both sessions' "
                    "evidence bounds; the figures move with the other project on the same filesystem and are re-read "
                    "before every download"}


# ---- funding ------------------------------------------------------------------------------------------------------

def merge_spend_now(root: Path = REPO) -> dict:
    """U-FL-Merge's session as it stands: incurred (from the provider's start to now at its price, plus its Container
    Disk), not yet incurred to its expected and to its cap, and its reserve: three separate figures, never summed twice."""
    from shared.study_engineering import DISK_USD_PER_GB_MONTH
    rec = Path(root) / MERGE_RUN / "runtime/session.json"
    scr = Path.home() / "aad-artifacts/stage1_depth_recurrence" / Path(MERGE_RUN).name / "pod_start_epoch"
    if rec.is_file():
        s = read_json(rec)
        start, price = float(s["start"]["start_epoch"]), float(s.get("actual_price_per_hour") or 0) or None
    else:                                   #: the launcher's own record of the provider's start, beside its evidence
        start, price = (float(scr.read_text().split()[0]) if scr.is_file() else None), None
    price = price or MERGE_PRICE_PER_HOUR
    hours = (time.time() - start) / 3600 if start else None
    incurred = round(hours * (price + 150 * DISK_USD_PER_GB_MONTH / (24 * 30.4375)), 2) if hours else None
    return {"run": Path(MERGE_RUN).name, "price_per_hour": price, "container_disk_gb": 150,
            "hours_so_far": round(hours, 2) if hours else None, "incurred_usd_so_far": incurred,
            "expected_usd": MERGE_EXPECTED_USD, "cap_usd": MERGE_CAP_USD, "reserve_usd": MERGE_RESERVE_USD,
            "not_yet_incurred_to_expected_usd": round(max(MERGE_EXPECTED_USD - (incurred or 0), 0), 2),
            "not_yet_incurred_to_cap_usd": round(max(MERGE_CAP_USD - (incurred or 0), 0), 2),
            "committed_before_its_issue_usd": MERGE_COMMITTED_BEFORE_USD,
            "basis": "runtime/session.json :: start (the provider's createdAt) and actual_price_per_hour, or the "
                     "launcher's pod_start_epoch beside its evidence; the provider's billing posts later and is the "
                     "closeout's figure"}


def funding(q_terms: dict, merge: dict, prov: dict | None = None) -> dict:
    need = round(float(q_terms["cap"]["all_in_usd"]) + TEARDOWN_RESERVE_USD, 4)
    after = {}
    for case, spent in (("merge_at_expected", MERGE_EXPECTED_USD), ("merge_at_its_cap", MERGE_CAP_USD)):
        rem = round(PROJECT_CAP_USD - MERGE_COMMITTED_BEFORE_USD - spent, 4)
        after[case] = {"merge_usd": spent, "project_remaining_usd": rem, "shortfall_usd": round(max(need - rem, 0), 2)}
    worst = after["merge_at_its_cap"]["shortfall_usd"]
    rec = float(-(-worst // 5) * 5)                   #: rounded UP to whole $5
    return {"project_cap_usd": PROJECT_CAP_USD, "committed_before_merge_usd": MERGE_COMMITTED_BEFORE_USD,
            "merge": merge, "this_round_need_usd": need,
            "this_round_need_rule": "the pair session's hard cap (the kind's cumulative ceiling over every attempt) plus "
                                    "its $1.00 closeout reserve, against the project cap's remainder AND the balance",
            "after_merge": after, "live_provider": prov,
            "recommended": {"top_up_usd": rec, "cap_raise_usd": rec, "project_cap_after_usd": PROJECT_CAP_USD + rec,
                            "rule": "the shortfall with U-FL-Merge at its full cap, rounded up to $5, both as a top-up "
                                    "and as a cap raise (the balance and the cap remainder are within $0.01 of each "
                                    "other); re-read after U-FL-Merge's closeout: its actual cost replaces the case"},
            "rule": "U-FL-Merge's incurred, not-yet-incurred and reserve figures are separate; the after-Merge remainder "
                    "counts its spend once (expected or cap), its reserve not at all (released at its closeout)"}


def live_provider() -> dict:
    """The project position now (read-only). U-FL-Merge's pod, if it still runs, is the one billing pod expected (its
    launcher's record names it); any other is refused, as every position read refuses it."""
    from shared import project_position as PP
    pid = Path.home() / "aad-artifacts/stage1_depth_recurrence" / Path(MERGE_RUN).name / "pod_id"
    expect = tuple(pid.read_text().split()[:1]) if pid.is_file() else ()
    snap = PP._mg().provider_snapshot()
    pos = PP.position(snapshot=snap, expect_pods=expect)
    return {k: pos.get(k) for k in ("fetched_utc", "provider_billed_usd", "committed_usd", "project_cap_usd",
                                    "project_remaining_usd", "balance_usd", "account_pods", "account_volumes",
                                    "spend_per_hour")}


def quote(live: bool = False, root: Path = REPO) -> dict:
    """``results/fl_next_quote.json``: the pair's terms, caps, funding and storage plan. ``--live`` reads the provider,
    the relay and the dev box now (read-only, $0); without it the recorded quote's readings are reused and named."""
    t = terms(PRICE_BOUND, root)
    if live:
        prov, rl, dev = live_provider(), relay_live(), dev_box_live()
    else:
        prev = read_json(Path(root) / rel(QUOTE))
        prov, rl, dev = prev["funding"]["live_provider"], prev["storage"]["relay_reading"], prev["storage"]["dev_box"]["live"]
    return {"schema": "aadistill.stage1.depth_recurrence.fl_next_quote/v1", "computed_utc": utc(), "round": ROUND,
            "price_bound_per_gpu_usd_per_hour": PRICE_BOUND, "terms": t,
            "container_disk": container_disk(root),
            "funding": funding(t, merge_spend_now(root), prov),
            "storage": {"relay_reading": rl, "relay": relay_terms(rl, root), "dev_box": dev_box_terms(dev, root),
                        "shared_objects": {
                            "inits": "both arms read their original arm's selection init from the relay (the same "
                                     "verified copy, one physical object each): nothing uploaded",
                            "teacher": "the pod's own snapshot of the pinned revision (one for both arms)",
                            "data": "the A-MIX pack from the relay's transfer prefix (one for both arms)",
                            "environments": "the relay's wheelhouses and the image (one pod)",
                            "evaluation": "the battery as a local asset (one copy)"}},
            "labels": "measured = read from a committed record; derived = arithmetic on measured values (rule named); "
                      "assumed = no measurement exists (named)",
            "authorizes": "nothing"}


def proposal(q: dict) -> dict:
    t = q["terms"]
    return {"schema": "aadistill.dmr1.proposal/v1", "study": "DMR1-R", "status": "proposed", "granted_by": "nobody",
            "decision": "PENDING: after U-FL-Merge's training, both-mode evaluation and closeout, the maintainer's "
                        "review of this preparation, the top-up and a new budget grant (and the relay room: "
                        "storage.relay.options)",
            "kind": KIND, "project_cumulative_cap_usd": PROJECT_CAP_USD, "recorded_utc": q["computed_utc"],
            "scope": "ONE pair session: V3-MSE-R-FL-Next and V3-MSE-U-FL-Next on one pod with two L40S (one per arm), "
                     "released together, each with its own engine check; a later attempt of an arm that is not done "
                     "runs it alone (--arm)",
            "ceiling_usd": t["cap"]["all_in_usd"], "per_session_hard_cap_usd": t["cap"]["all_in_usd"],
            "teardown_reserve_usd": TEARDOWN_RESERVE_USD,
            "kinds": {KIND: {"driver_minutes": t["driver_minutes"], "expected_usd": t["expected_usd"],
                             "per_session_hard_cap_usd": t["cap"]["all_in_usd"],
                             "unit_deadline_hours": t["unit_deadline_hours"], "attempt_rule": t["attempt_rule"],
                             "per_arm": {arm: {"unit_deadline_hours": t["one_arm_terms"]["unit_deadline_hours"],
                                               "driver_minutes": t["one_arm_terms"]["driver_minutes"],
                                               "per_session_hard_cap_usd": t["one_arm_attempt_cap"]["all_in_usd"],
                                               "expected_usd": t["expected_usd_per_arm"],
                                               "attempt_rule": t["arm_attempt_rule"]} for arm in ORDER}}},
            "ceiling_rule": "the pair session's cap is the kind's CUMULATIVE ceiling over every attempt: a later attempt "
                            "of an arm that is not done runs it alone, resumed from its last verified save point, at "
                            "what the ceiling leaves",
            "gpus": {GPU: PRICE_BOUND}, "gpu_count_max": 2,
            "hardware": f"ONE pod with two NVIDIA L40S (one per arm), secure cloud, at most ${PRICE_BOUND}/h per GPU, "
                        f"any datacenter with stock, {CONTAINER_DISK_GB} GB container disk (a single-arm attempt 150 "
                        "GB), no network volume; an A100 only after a measured L40S out-of-memory",
            "terms": t, "container_disk": q["container_disk"], "funding": q["funding"], "storage": q["storage"],
            "authorizes": "nothing: a proposal"}


# ---- the whole preparation's check --------------------------------------------------------------------------------

def check(root: Path = REPO) -> dict:
    bad = pin_problems(root)
    if not bad:
        bc = boundary_checks(root)
        bad += [] if bc["all_hold"] else [f"boundary checks: {bc['checks']}"]
        bad += [p for a in ORDER for p in config_problems(a, root)] + execution_problems(root)
        for a in ORDER:
            p = Path(root) / rel(init_record_path(a))
            bad += init_record_problems(read_json(p), a, root) if p.is_file() else [f"{rel(p)} is not written"]
        bad += design_problems(root)
        d = design_diff(root)
        bad += [f"design leaf {f} outside the allowed keys" for f in d["outside_allowed"]]
        bad += [f"{a}: arm leaf {f} outside the allowed keys" for a, fs in d["arm_outside_allowed"].items() for f in fs]
        bad += plan_problems(root)
    return {"ok": not bad, "problems": bad}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("mapping", "configs", "execution", "design", "diff", "init-records", "plans",
                                    "quote", "proposal", "check"))
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args(argv)
    w = a.write
    if a.cmd == "mapping":
        doc = mapping_doc()
        if w:
            (REPO / rel(MAPPING)).write_text(dumps(doc))
        print(json.dumps(doc["boundary_checks"], indent=1))
    elif a.cmd == "configs":
        print(write_configs() if w else {x: config_problems(x) for x in ORDER})
    elif a.cmd == "execution":
        if w:
            (REPO / rel(EXECUTION)).write_text(dumps(execution_doc()))
        print(execution_problems())
    elif a.cmd == "design":
        if w:
            write_design()
        print(design_problems())
    elif a.cmd == "diff":
        doc = design_diff()
        if w:
            (REPO / rel(DESIGN_DIFF)).write_text(dumps(doc))
        print(json.dumps({"changed": len(doc["changed"]), "outside_allowed": doc["outside_allowed"],
                          "arm_outside_allowed": doc["arm_outside_allowed"]}, indent=1))
    elif a.cmd == "init-records":
        print(write_init_records() if w else {x: init_record_problems(read_json(REPO / rel(init_record_path(x))), x)
                                              for x in ORDER})
    elif a.cmd == "plans":
        print(json.dumps({x: v["changed"] for x, v in write_plans()["arms"].items()}, indent=1) if w else plan_problems())
    elif a.cmd in ("quote", "proposal"):
        q = quote(live=a.live)
        if w:
            (REPO / rel(QUOTE)).write_text(dumps(q))
            from stages.depth_recurrence import launch as L
            if not (REPO / L.VARIANT.grant_path(KIND)).is_file():      #: a granted proposal is never rewritten
                (REPO / rel(PROPOSAL)).write_text(dumps(proposal(q)))
        print(json.dumps({"expected_usd": q["terms"]["expected_usd"], "cap": q["terms"]["cap"]["all_in_usd"],
                          "driver_minutes": q["terms"]["driver_minutes"], "funding": q["funding"]["after_merge"],
                          "recommended": q["funding"]["recommended"],
                          "relay": {k: q["storage"]["relay"][k] for k in ("pair_need_gib", "shortfall_after_merge_gib",
                                                                          "slack_after_merge_gib")},
                          "dev_box": q["storage"]["dev_box"]["stages_free_gib"]}, indent=1, default=str))
    elif a.cmd == "check":
        r = check()
        print(json.dumps(r, indent=1))
        return 0 if r["ok"] else 1
    return 0


if __name__ == "__main__":
    #: run as the package's module, so every identity a reader computes names the module as the pod's driver does
    from stages.depth_recurrence import fl_next as _package
    raise SystemExit(_package.main())
