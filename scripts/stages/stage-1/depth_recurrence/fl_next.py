#!/usr/bin/env python3
"""FL-Next: the R-FL and U-FL structures with each deleted logical position filled by the NEXT kept layer
(maintainer brief 2026-12-18; prepared at $0, NOT granted, issued or run).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/depth_recurrence/fl_next.py \\
        {mapping|configs|execution|design|diff|init-records|plans|quote|proposal|ready|commands|check} [--write] [--live]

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


#: the imports that are RETENTION records (where an FL final is kept). A verified relocation rewrites them: the
#: place changes, never the identity (AGENTS.md 2.5; maintainer brief 2026-12-19). Each holds through
#: `artifact_location.pinned_record_holds` against two sealed sources: the FL session's committed ``final.json``
#: and the pinned result's final sha256.
RETENTION_IMPORTS = {"rfl_finals": "depth_loop_rfl_mse", "ufl_finals": "depth_loop_ufl_mse"}


def sealed_final(orig_arm: str, root: Path = REPO) -> dict:
    """The FL session's sealed record of ``orig_arm``'s final (committed evidence: prefix, files, bytes)."""
    return read_json(Path(root) / FL_RUN / "evidence" / orig_arm / f"{orig_arm}-s{SEED}" / "final.json")


def import_problem(name: str, v: dict, root: Path = REPO) -> str | None:
    """Why the import ``name`` (its pin ``v``) does not hold, or None.

    Every import must be its pinned bytes. The one exception is a retention import: it may have moved on from those
    bytes, but only by verified relocation steps of the same final. That final is the FL session's sealed final and
    the pinned result's."""
    p = Path(root) / v["path"]
    if not p.is_file():
        return f"{name}: {v['path']} is not here"
    if sha256_file(p) == v["sha256"]:
        return None
    if name not in RETENTION_IMPORTS:
        return f"{name}: {v['path']} is not the bytes the round design pins ({v['sha256'][:12]})"
    from shared import artifact_location as AL
    arm = RETENTION_IMPORTS[name]
    fin = sealed_final(arm, root)
    res = imported("fl_result", root)["units"][next(x["original_base"] for x in ARMS.values()
                                                     if x["original_arm"] == arm)]
    if fin["files_sha256"].get("model.safetensors") != res.get("final_sha256"):
        return f"{name}: the sealed final of {arm} is not the pinned result's final"
    got = AL.pinned_record_holds(root, v["path"], v["sha256"], f"{arm}-s{SEED}/final", fin["files_sha256"],
                                 fin["prefix"])
    return None if got["holds"] else (f"{name}: {v['path']} is not the bytes the round design pins "
                                      f"({v['sha256'][:12]}) and no verified relocation of the same final leads to "
                                      f"it: {got['why']}")


def pin_problems(root: Path = REPO) -> list[str]:
    """Every record the round imports hashes to the sha256 it pins. A retention import may instead hold through a
    verified relocation (`import_problem`). The arms table is the module's."""
    d = round_design(root)
    bad = []
    for name, v in d["imports"].items():
        if not isinstance(v, dict):
            continue
        why = import_problem(name, v, root)
        if why:
            bad.append(why)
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
    why = import_problem(name, v, root)
    if why:
        raise NextError(why)
    return read_json(Path(root) / v["path"])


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
#: U-FL-Merge's training session (session commit f40ef087), the round this one waits for, and its grant: the
#: planning figures (committed before its issue, expected, cap, reserve) are read from the grant, never retyped
MERGE_RUN = "logs/stages/stage-1/depth_recurrence/runs/ufl_merge_train_20261218_114503"
MERGE_GRANT = LOGS / "budget/approvals/dmr1_ufl_merge_train_grant.json"
GIB = 2 ** 30
#: the dev box keeps this free through every remaining stage (AGENTS.md P8.5; maintainer brief 2026-12-19: the 2 GiB
#: margin is not lowered and a session's registered evidence bound is not replaced by a measured one)
DEV_BOX_RESERVE_BYTES = 2 * GIB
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


# ---- the state now: what has already happened, read from the records ---------------------------------------------
#
# A quote counts only what has NOT happened yet (maintainer brief 2026-12-19, item 4). Everything that has happened
# is either in the live readings already (bytes on the relay or the dev box, the provider's bill, the ledger) or is
# recorded in a closeout, a retention record or a relocation record. Re-reading the same state gives the same figures
# whatever the stage: U-FL-Merge running, closed out, archived, or the FL finals relocated.

MERGE_PREFIX = "durable/stage1_depth_recurrence/depth_loop_ufl_merge_mse/"
FL_FINAL_PREFIXES = {"depth_loop_rfl_mse": "durable/stage1_depth_recurrence/depth_loop_rfl_mse/",
                     "depth_loop_ufl_mse": "durable/stage1_depth_recurrence/depth_loop_ufl_mse/"}
FL_FINAL_ARMS = tuple(FL_FINAL_PREFIXES)
#: where a training session's closeout archive lands on the relay (the transfer prefix, per run)
TRANSFER = "transfer/stage1_depth_recurrence/"


def _product(retention: str, product: str, root: Path) -> dict:
    p = Path(root) / retention
    return ((read_json(p).get("products") or {}).get(product) or {}) if p.is_file() else {}


def _on_dev_box(prod: dict) -> bool:
    """A retention entry whose copy is on the dev box and read back (`relocate_dms_option_a.fetch`)."""
    return prod.get("kept_on") == "dev_box" and bool((prod.get("readable") or {}).get("ok"))


def _relay_retired(prod: dict) -> bool:
    rc = (prod.get("relocated") or {}).get("relay_copy")
    return isinstance(rc, dict) and bool(rc.get("retired"))


def merge_grant(root: Path = REPO) -> dict:
    """U-FL-Merge's planning figures, from its grant: the committed spend read before its issue, its expected cost, its
    cap and its reserve."""
    g = read_json(Path(root) / rel(MERGE_GRANT))
    return {"committed_before_its_issue_usd": float(g["position_at_proposal"]["committed_usd"]),
            "expected_usd": float(g["terms"]["expected_usd"]), "cap_usd": float(g["ceiling_usd"]),
            "reserve_usd": float(g["teardown_reserve_usd"]), "source": rel(MERGE_GRANT)}


def merge_state(root: Path = REPO) -> dict:
    """U-FL-Merge as its committed records show it now.

    Its phase is one of three:
    - ``running``: no closeout yet;
    - ``closed_out``: a closeout exists, but the final is not yet archived on the dev box;
    - ``archived``: the final is verified on the dev box.

    Read beside the phase, from the same records:
    - whether the closeout is COMPLETE with THIS final evaluated in both modes under its plan
      (`ufl_merge.retire_problems`);
    - the actual cost, the closeout's ledger figure;
    - the state of each relay copy."""
    from stages.depth_recurrence import ufl_merge as UM
    run = Path(MERGE_RUN).name
    out_p = Path(root) / MERGE_RUN / "closeout/outcome.json"
    outcome = read_json(out_p) if out_p.is_file() else None
    objs = {}
    for which in ("init", "final"):
        try:
            o = UM.archive_object(which, run if which == "final" else None, root)
        except (UM.MergeError, OSError, KeyError):
            o = None
        objs[which] = (o, _product(o["retention"], o["product"], root) if o else {})
    fo, fp = objs["final"]
    sealed = read_json(Path(root) / fo["sealed"]) if fo else None
    eval_bad = UM.retire_problems("final", run, root) if fo else [f"no sealed final of {run} is committed yet"]
    return {"run": run,
            "phase": "running" if outcome is None else ("archived" if _on_dev_box(fp) else "closed_out"),
            "closeout_status": (outcome or {}).get("status"), "closeout_complete": UM.training_closed_out(root) == run,
            "final_evaluated_both_modes": not eval_bad, "final_evaluated_problems": eval_bad[:3],
            "final_sha256": fo["final_sha256"] if fo else None,
            "final_bytes": sum(int(sealed["bytes"][k]) for k in sealed["files_sha256"]) if sealed else None,
            "final_on_dev_box": _on_dev_box(fp), "final_relay_copy_retired": _relay_retired(fp),
            "init_on_dev_box": _on_dev_box(objs["init"][1]), "init_relay_copy_retired": _relay_retired(objs["init"][1]),
            "actual_usd": float(outcome["money"]["all_in_usd"]) if outcome else None,
            "actual_basis": (f"{MERGE_RUN}/closeout/outcome.json :: money.all_in_usd (the ledger's figure)"
                             if outcome else None)}


def arms_done(root: Path = REPO) -> dict:
    """Each arm of the pair kind: the run id of a closeout that found ITS unit COMPLETE, or None.

    Sources:
    - a pair session's ``arms.<arm>.status``;
    - a single-arm attempt's ``arm`` and ``status``.

    One arm done never stands for the other. An arm that is not done still has a session to come, and that session
    brings its own evidence (maintainer review 2026-12-19)."""
    out = {a: None for a in ORDER}
    for p in sorted((Path(root) / rel(LOGS) / "runs").glob(f"{KIND}_*/closeout/session_completion.json")):
        doc = read_json(p)
        if doc.get("kind") != KIND:
            continue
        run = p.parent.parent.name
        if doc.get("arm") in out and doc.get("status") == "COMPLETE":
            out[doc["arm"]] = out[doc["arm"]] or run
        for a, row in (doc.get("arms") or {}).items():
            if a in out and (row or {}).get("status") == "COMPLETE":
                out[a] = out[a] or run
    return out


# ---- the FL finals' relocation to the dev box (maintainer brief 2026-12-19, item 2) -------------------------------

RELOCATION_DECISION = (
    "maintainer brief 2026-12-19 (FL-Next revision): 「我接受“把原 R-FL、U-FL final 保留在开发机，为新双路保存点腾出 "
    "relay 空间”的方案方向。」「真实 relay 副本删除仍须等本轮修订审核通过、Merge 完整收尾且账户无 pod，并在本地完整核验和"
    "保留登记完成后执行。当前不动 Merge 所需的任何 relay 对象。」")
RELOCATION_RECORD = LOGS / "storage/relocation_fl_next.json"


def final_structure(orig_arm: str, root: Path = REPO) -> dict:
    """What the relocated final must load as (`relocate_dms_option_a.structure`), all derived from sealed records:
    - the parameter count, from the arm's recurrent init record (``checkpoint.num_parameters``);
    - the depth, from its recurrent config (``num_hidden_layers``: the logical layers);
    - the dtype, from the sealed weights' bytes per parameter (4: F32)."""
    base = next(v["original_base"] for v in ARMS.values() if v["original_arm"] == orig_arm)
    n = int(read_json(Path(root) / rel(LOGS / "inits" / base / "init_record.json"))["checkpoint"]["num_parameters"])
    cfg = read_json(Path(root) / "configs/stages/stage-1/depth_recurrence" / f"recurrent_config_{base.lower()}.json")
    per = int(sealed_final(orig_arm, root)["bytes"]["model.safetensors"]) / n
    dtype = {4: "F32", 2: "BF16"}.get(round(per))
    if dtype is None or abs(per - round(per)) > 0.01:
        raise NextError(f"{orig_arm}'s sealed final holds {per:.4f} bytes per parameter: no dtype")
    return {"n_parameters": n, "dtype": dtype, "num_hidden_layers": int(cfg["num_hidden_layers"])}


def relocation_object(orig_arm: str, root: Path = REPO) -> dict:
    """One FL final as a relocation object of `relocate_dms_option_a.py --fl-next-final`.

    Every fact comes from a record:
    - the sealed final (prefix, files, sizes);
    - its retention record, which the round design pins;
    - its producer run and the pinned result.

    The object's full manifest is the sealed ``files_sha256``: the weights, the config, the generation config and the
    run's completion record."""
    if orig_arm not in FL_FINAL_ARMS:
        raise NextError(f"{orig_arm!r} is not one of the FL finals {FL_FINAL_ARMS}")
    a = next(v for v in ARMS.values() if v["original_arm"] == orig_arm)
    name = next(n for n, x in RETENTION_IMPORTS.items() if x == orig_arm)
    fin = sealed_final(orig_arm, root)
    unit = f"{orig_arm}-s{SEED}"
    return {"name": f"{a['original_label']}'s seed-{SEED} final ({orig_arm}; 16 blocks on 36 logical layers; "
                    f"{a['label']}'s comparator)",
            "sealed": f"{FL_RUN}/evidence/{orig_arm}/{unit}/final.json", "key": None,
            "retention": round_design(root)["imports"][name]["path"], "product": f"{unit}/final",
            "store": "~/aad-artifacts/stage1_depth_recurrence", "weights": "model.safetensors", "config": "config.json",
            "sha256_prefix": fin["files_sha256"]["model.safetensors"][:8], "producer_run": Path(FL_RUN).name,
            "experiment": f"depth_recurrence ({a['original_label']})", "results": imported_pin("fl_result", root)["path"],
            "expected": final_structure(orig_arm, root), "decision": RELOCATION_DECISION,
            "record": rel(RELOCATION_RECORD), "tombstone_prefix": f"relay_fl_next_{orig_arm}_final",
            "reason": ("relocation to the dev box (FL-Next's relay room, maintainer brief 2026-12-19): the protected "
                       "final is kept on the dev box, verified file by file, structurally and registered; the relay "
                       "copy is redundant and its room is the FL-Next pair's save-point rotation"),
            "final_sha256": fin["files_sha256"]["model.safetensors"],
            "bytes": sum(int(fin["bytes"][k]) for k in fin["files_sha256"]), "files": sorted(fin["files_sha256"])}


def fl_finals_state(root: Path = REPO) -> dict:
    out = {}
    for arm in FL_FINAL_ARMS:
        o = relocation_object(arm, root)
        prod = _product(o["retention"], o["product"], root)
        here, gone = _on_dev_box(prod), _relay_retired(prod)
        out[arm] = {"final_sha256": o["final_sha256"], "bytes": o["bytes"], "on_dev_box": here,
                    "relay_copy_retired": gone,
                    "place": "relay" if not here else ("dev box (relay copy retired)" if gone else
                                                       "dev box (relay copy kept)")}
    return out


def relocation_fetch_problems(orig_arm: str, root: Path = REPO, dev: dict | None = None) -> list[str]:
    """Why the final may not be fetched to the dev box now; empty when it may.

    A fetch is a download: nothing on the relay is touched. It may not take the room that U-FL-Merge's own closeout
    and archive still need, nor any later step's: after this fetch, every remaining stage of the dev-box plan
    (`dev_box_terms`) must keep the 2 GiB reserve. The plan is read live."""
    t = dev_box_terms(dev or dev_box_live(root), root)
    bad = []
    if not t["fits_with_reserve"]:
        bad.append(f"the dev-box plan's lowest stage leaves {t['lowest_free_gib']} GiB, below the "
                   f"{DEV_BOX_RESERVE_BYTES / GIB:.0f} GiB reserve (short {t['shortfall_gib']} GiB): nothing is fetched")
    return bad


def relocation_retire_problems(orig_arm: str, root: Path = REPO) -> list[str]:
    """Why the relay copy must stay; empty when it may go.

    It may go only when both of these hold:
    - this revision's review has passed, recorded as the maintainer's grant of the pair kind;
    - U-FL-Merge's closeout is COMPLETE, with its final evaluated in both modes under its plan.

    Three further conditions are not checked here: the relocation tool checks them itself.
    - No pod exists on the account.
    - The dev-box copy re-hashes to the sealed files and has read back (its retention entry).
    - The tombstone is written first."""
    from stages.depth_recurrence import launch as L
    bad = []
    g = Path(root) / L.VARIANT.grant_path(KIND)
    if not g.is_file() or read_json(g).get("status") != "granted":
        bad.append(f"no maintainer grant of {KIND} ({L.VARIANT.grant_path(KIND)}): the revision's review has not "
                   "passed")
    ms = merge_state(root)
    if not (ms["closeout_complete"] and ms["final_evaluated_both_modes"]):
        bad.append(f"U-FL-Merge ({ms['run']}) is {ms['phase']}: its closeout is not COMPLETE with its final evaluated "
                   f"in both modes ({'; '.join(ms['final_evaluated_problems'][:1])})")
    return bad


# ---- the relay: the reading, what the existing gates still release, the pair's need -------------------------------

def relay_tree() -> dict:
    """Every LFS file of the relay's tree: path -> (its object's sha256, its size). Read-only, $0."""
    import os
    from huggingface_hub import HfApi
    from shared.deployment import MAIN_RELAY
    tok = Path(os.path.expanduser("~/.cache/huggingface/token")).read_text().strip()
    return {f.path: (f.lfs.sha256, int(f.size)) for f in HfApi(token=tok).list_repo_tree(MAIN_RELAY, recursive=True)
            if getattr(f, "lfs", None)}


#: objects recorded by path in a relay reading: this size and above (the weights and save points), and every path
#: under the prefixes this plan releases or adds; the reading's ``used_bytes`` is the whole listing's sum
RECORDED_OBJECT_MIN = 64 * 2 ** 20


def interest_prefixes() -> tuple[str, ...]:
    return (MERGE_PREFIX, *FL_FINAL_PREFIXES.values(), f"{TRANSFER}{Path(MERGE_RUN).name}/")


def relay_live(extra_prefixes: tuple[str, ...] = ()) -> dict:
    """The relay now ($0, read-only). ``extra_prefixes``: a caller's own prefixes, every path under them recorded too.

    Three readings:
    - the headroom, by bisection (`depth_merge.storage.live`);
    - the billed use, the sum of ``list_lfs_files``;
    - every recorded LFS path with its object's sha256, its size, and how many paths of the WHOLE tree reference that
      object. A removal frees an object only when no other path still references it."""
    from collections import Counter
    from stages.depth_merge import storage as ST
    tree = relay_tree()
    refs = Counter(s for s, _ in tree.values())
    pre = interest_prefixes() + tuple(extra_prefixes)
    keep = {p: [s, b, refs[s]] for p, (s, b) in sorted(tree.items()) if b >= RECORDED_OBJECT_MIN or p.startswith(pre)}
    return {**ST.live(), "lfs_paths": keep,
            "lfs_paths_rule": (f"[sha256, bytes, paths of the whole tree referencing it] for every LFS path of at least "
                               f"{RECORDED_OBJECT_MIN} B or under {list(pre)}; {len(tree) - len(keep)} smaller paths "
                               "are in used_bytes only")}


def releasable(paths: list[str], lfs_paths: dict) -> dict:
    """What removing ``paths`` frees: each object once, and only when every path that references it is among them."""
    by: dict[str, list[int]] = {}
    for p in paths:
        s, b, n = lfs_paths[p]
        by.setdefault(s, [int(b), int(n), 0])[2] += 1
    freed = sum(b for b, n, k in by.values() if k >= n)
    kept = sorted(s[:16] for s, (b, n, k) in by.items() if k < n)
    return {"paths": len(paths), "objects": len(by), "bytes": freed, "gib": round(freed / GIB, 3),
            "shared_objects_kept": kept}


def pair_need(root: Path = REPO) -> dict:
    """The pair session's relay need for a first run (`session.pair_relay_need` over each arm's
    `training_relay_need`: every object at its admission size, the shared lock, one margin)."""
    from stages.depth_merge import plan as PL
    from stages.depth_merge import session as S
    needs = {a: S.training_relay_need(a, read_json(PL.out_path(a)), {}) for a in ORDER}
    margin = max(int(n["margin_bytes"]) for n in needs.values())
    return {"arms": {a: {k: n[k] for k in ("rotation_peak_bytes", "end_bytes", "archive_bytes", "need_bytes")}
                     for a, n in needs.items()}, **S.pair_relay_need(needs, margin)}


def round_design_storage_archive(root: Path = REPO) -> int:
    from stages.depth_merge import common as DC
    return int(DC.design_of(ORDER[0])["storage"]["closeout_archive_bytes_bound"])


def relay_terms(live: dict, root: Path = REPO) -> dict:
    """The relay at the pair's start: the reading now, less what the existing gates still release, plus what is still
    to be written.

    Rules for what counts:
    - an object already removed is not in the reading, so it is not released again;
    - an archive already on the relay is in the reading, so it is not added again;
    - a release frees an object only when no other path references it (`releasable`).

    The FL finals' release is the relocation of item 2."""
    lp = live["lfs_paths"]
    ms, fs = merge_state(root), fl_finals_state(root)
    used, head = int(live["used_bytes"]), int(live["headroom_bytes"])
    capacity = used + head
    run = Path(MERGE_RUN).name
    merge_paths = sorted(p for p in lp if p.startswith(MERGE_PREFIX) and not p.startswith(MERGE_PREFIX + "statistics/"))
    merge_free = releasable(merge_paths, lp)
    archive_here = any(p.startswith(f"{TRANSFER}{run}/") for p in lp)
    archive_pending = round_design_storage_archive(root) if (ms["phase"] == "running" and not archive_here) else 0
    fl_free = {a: releasable(sorted(p for p in lp if p.startswith(FL_FINAL_PREFIXES[a])), lp) for a in FL_FINAL_ARMS}
    fl_bytes = sum(v["bytes"] for v in fl_free.values())
    need = pair_need(root)
    nb = int(need["need_bytes"])
    after = used - merge_free["bytes"] + archive_pending
    head_after = capacity - after
    return {"read_utc": live.get("utc"), "capacity_bytes": capacity, "capacity_gib": round(capacity / GIB, 3),
            "now": {"used_bytes": used, "headroom_bytes": head, "headroom_gib": round(head / GIB, 3),
                    "pair_fits_now": head >= nb},
            "merge_phase": ms["phase"],
            "still_to_happen": {
                "merge_releases": {**merge_free, "gates": {
                    "save points": "the rotation removes the last one once the final is durable (end of training)",
                    "init": "relocate_dms_option_a.py --ufl-merge init --retire, after training_closed_out",
                    "final": "relocate_dms_option_a.py --ufl-merge final RUN --retire, once its dev-box copy verifies "
                             "and a COMPLETE closeout shows it evaluated in both modes (written at the end of training, "
                             "removed at the archive: zero at the pair's start)"},
                    "kept": "its statistics file (no gate removes it)"},
                "merge_closeout_archive_bytes": archive_pending,
                "merge_closeout_archive_rule": ("its bound while U-FL-Merge runs and none is on the relay; afterwards "
                                                "it is in the reading (or was never put): nothing added"),
                "fl_final_releases": fl_free, "fl_final_places": {a: s["place"] for a, s in fs.items()}},
            "after_merge": {"used_bytes": after, "headroom_bytes": head_after, "headroom_gib": round(head_after / GIB, 3)},
            "pair_need": need, "pair_need_gib": need["need_gib"],
            "without_relocation": {"slack_gib": round((head_after - nb) / GIB, 3), "fits": head_after >= nb},
            "with_relocation": {"releases_gib": round(fl_bytes / GIB, 3),
                                "slack_gib": round((head_after + fl_bytes - nb) / GIB, 3),
                                "fits": head_after + fl_bytes >= nb},
            "the_new_finals": "stay on the relay after the pair (the FL finals' former room): no dev-box write",
            "not_considered": "buying HF storage or a network volume (not authorized); deleting protected or historical "
                              "weights; a save point on the dev box (its uplink makes a restore take hours)",
            "rule": "used = the sum of list_lfs_files (the billing basis); capacity = used + the bisected headroom; "
                    "the pair's need from session.pair_relay_need (re-derived at the launch's relay_room gate)"}


# ---- the dev box: the reading, the writes still to come, the 2 GiB reserve at every stage -------------------------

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


def merge_scr() -> Path:
    return Path.home() / "aad-artifacts/stage1_depth_recurrence" / Path(MERGE_RUN).name


def dev_box_live(root: Path = REPO) -> dict:
    import shutil
    store = Path.home() / "aad-artifacts"
    free = shutil.disk_usage(store if store.exists() else Path.home()).free
    scr = merge_scr()
    return {"path": str(store), "free_bytes": free, "free_gib": round(free / GIB, 3), "utc": utc(),
            "merge_scr_bytes": _du(scr) if scr.exists() else 0,
            "note": "the filesystem is shared with another project; its use moves without this project"}


def dev_box_terms(dev: dict, root: Path = REPO) -> dict:
    """The dev box from its free space now through every write still to come, in order.

    The writes:
    - U-FL-Merge's evidence: its registered bound less what its scratch already holds, until it closes out;
    - U-FL-Merge's final: until the final is archived here. Before its sealed record exists, U-FL's sealed final
      stands in (the same 16-block structure);
    - each FL final: until it is relocated here;
    - the next session's evidence: its registered bound, while either arm is not done (`arms_done`). One arm done is
      not both, and evidence a past session already wrote is in the reading; neither stands in for the evidence of
      the session still to come.

    A write that has happened is in the reading and counts 0, so nothing is deducted twice. Every stage keeps the
    2 GiB reserve."""
    from stages.depth_merge import session as S
    from stages.depth_recurrence import launch as L
    ms, fs = merge_state(root), fl_finals_state(root)
    free = int(dev["free_bytes"])
    merge_bound = int(S.evidence_bound_gib("ufl_merge_train", L.VARIANT) * GIB)
    pair_bound = int(S.evidence_bound_gib(KIND, L.VARIANT) * GIB)
    stand_in = sum(int(sealed_final("depth_loop_ufl_mse", root)["bytes"][k])
                   for k in sealed_final("depth_loop_ufl_mse", root)["files_sha256"])
    steps = [("merge_evidence", "U-FL-Merge's evidence still to come (its registered bound less its scratch now)",
              0 if ms["phase"] != "running" else max(merge_bound - int(dev.get("merge_scr_bytes") or 0), 0)),
             ("merge_final_archived", "U-FL-Merge's final fetched here (its archive plan)",
              0 if ms["final_on_dev_box"] else int(ms["final_bytes"] or stand_in))]
    steps += [(f"{a}_final_relocated", f"{next(v['original_label'] for v in ARMS.values() if v['original_arm'] == a)}'s "
               "final fetched here (the relocation)", 0 if s["on_dev_box"] else int(s["bytes"])) for a, s in fs.items()]
    open_arms = [a for a, run in arms_done(root).items() if run is None]
    steps.append(("pair_evidence", f"the next session's evidence (its registered bound) while an arm is not done "
                                   f"({', '.join(open_arms) or 'none'})", pair_bound if open_arms else 0))
    rows, at = [], free
    for key, what, b in steps:
        at -= b
        rows.append({"step": key, "what": what, "writes_bytes": b, "writes_gib": round(b / GIB, 3), "done": b == 0,
                     "free_after_bytes": at, "free_after_gib": round(at / GIB, 3)})
    low = min([free] + [r["free_after_bytes"] for r in rows])
    return {"live": dev, "merge_phase": ms["phase"],
            "evidence_bound_bytes": {"ufl_merge_train": merge_bound, KIND: pair_bound},
            "merge_final_bytes": int(ms["final_bytes"] or stand_in),
            "merge_final_bytes_basis": "its sealed record" if ms["final_bytes"] else
                                       "U-FL's sealed final (the same 16-block fp32 structure) until its own exists",
            "reserve_bytes": DEV_BOX_RESERVE_BYTES, "stages": rows,
            "lowest_free_bytes": low, "lowest_free_gib": round(low / GIB, 3),
            "fits_with_reserve": low >= DEV_BOX_RESERVE_BYTES,
            "shortfall_gib": round(max(DEV_BOX_RESERVE_BYTES - low, 0) / GIB, 3),
            "kept_here_already": "R's init and both R finals, V3-MSE-R's final, U-FL-Merge's init (retention records); "
                                 "never deleted",
            "rule": "free bytes now (shutil.disk_usage) less every write still to come, in order; a done write is in "
                    "the reading and counts 0; the evidence bounds are the registered ones (session.evidence_bound_gib), "
                    "never a measured size; the figures move with the other project on the same filesystem and are "
                    "re-read before every download"}


# ---- funding ------------------------------------------------------------------------------------------------------

def merge_money(ms: dict, root: Path = REPO) -> dict:
    """U-FL-Merge's money, by phase.

    While it runs: its grant's planning figures (expected, cap, reserve), and what its launcher's watchdog has
    accrued so far.

    Once closed out: the closeout's actual all-in cost, the ledger's figure. The planning figures are then kept for
    reference only; they are never the quote."""
    g = merge_grant(root)
    if ms["phase"] == "running":
        acc = None
        for wd in sorted(merge_scr().glob("watchdog_*.jsonl")):
            for line in wd.read_text().splitlines()[::-1]:
                if '"accrued_usd"' in line:
                    acc = float(json.loads(line)["accrued_usd"])
                    break
        return {"phase": "running", **g, "incurred_usd_so_far": acc,
                "incurred_basis": "its launcher's watchdog journal (accrued at the pod's price on the launcher's clock), "
                                  "not the provider's bill"}
    return {"phase": ms["phase"], "actual_usd": ms["actual_usd"], "actual_basis": ms["actual_basis"],
            "closeout_status": ms["closeout_status"],
            "planning_figures_for_reference": {k: g[k] for k in ("expected_usd", "cap_usd", "reserve_usd")}}


def _up5(x: float) -> float:
    return float(-(-round(x, 4) // 5) * 5) if x > 0 else 0.0


def funding(q_terms: dict, ms: dict, money: dict, prov: dict) -> dict:
    """What this round needs against the project now. The need is the pair's cumulative cap plus its $1.00 closeout
    reserve; it is held against two figures, the project cap's remainder and the provider balance.

    The project cap is the live position's (the newest grant's, `derive_budget.latest_project_cap`) and the committed
    spend is the position's (the ledger and the provider's bill). A top-up or a recorded cap raise therefore shows
    here on the next read.

    The remainder depends on U-FL-Merge's phase:
    - while it runs, it is a planning figure under two cases (U-FL-Merge at its expected cost, and at its cap),
      labelled as planning;
    - once it closes out, it is the position as it stands: its actual cost is in the committed spend."""
    need = round(float(q_terms["cap"]["all_in_usd"]) + TEARDOWN_RESERVE_USD, 4)
    cap_now, committed, bal = (float(prov["project_cap_usd"]), float(prov["committed_usd"]),
                               float(prov.get("balance_usd") or 0.0))
    if ms["phase"] == "running":
        cases = {}
        for case, spent in (("merge_at_expected", money["expected_usd"]), ("merge_at_its_cap", money["cap_usd"])):
            rem = round(cap_now - money["committed_before_its_issue_usd"] - spent, 4)
            b = round(bal - max(spent - float(money["incurred_usd_so_far"] or 0.0), 0.0), 4)
            cases[case] = {"merge_usd": spent, "project_remaining_usd": rem, "balance_usd": b,
                           "shortfall_cap_usd": round(max(need - rem, 0), 2),
                           "shortfall_balance_usd": round(max(need - b, 0), 2)}
        worst = cases["merge_at_its_cap"]
        basis = ("PLANNING (U-FL-Merge not closed out): the project cap now less the committed spend before its issue "
                 "(its grant) less its expected cost or its cap; the balance now less what it has not been billed yet "
                 "(its case less its watchdog's accrual). Replaced by the position once it closes out")
    else:
        rem = round(cap_now - committed, 4)
        cases = {"actual": {"merge_usd": money["actual_usd"], "project_remaining_usd": rem, "balance_usd": bal,
                            "shortfall_cap_usd": round(max(need - rem, 0), 2),
                            "shortfall_balance_usd": round(max(need - bal, 0), 2)}}
        worst = cases["actual"]
        basis = ("ACTUAL: U-FL-Merge closed out at its ledger figure, which the position's committed spend includes; "
                 "the project cap and the balance as read now")
    raise_cap, top_up = _up5(worst["shortfall_cap_usd"]), _up5(worst["shortfall_balance_usd"])
    return {"this_round_need_usd": need,
            "this_round_need_rule": "the pair session's hard cap (the kind's cumulative ceiling over every attempt) plus "
                                    "its $1.00 closeout reserve, against the project cap's remainder AND the balance",
            "project_cap_usd": cap_now, "committed_usd": committed, "balance_usd": bal, "merge": money,
            "basis": basis, "cases": cases,
            "shortfall_usd": {"project_cap": worst["shortfall_cap_usd"], "balance": worst["shortfall_balance_usd"]},
            "recommended": {"top_up_usd": top_up, "cap_raise_usd": raise_cap,
                            "project_cap_after_usd": round(cap_now + raise_cap, 2),
                            "rule": "each shortfall rounded UP to whole $5 (U-FL-Merge at its full cap while it runs); "
                                    "zero once the balance and the recorded cap cover the need"},
            "live_provider": prov}


def live_provider(root: Path = REPO) -> dict:
    """The project position now (read-only). U-FL-Merge's pod, while it runs, is the one billing pod expected (its
    launcher's record names it); any other is refused, as every position read refuses it."""
    from shared import project_position as PP
    pid = merge_scr() / "pod_id"
    expect = tuple(pid.read_text().split()[:1]) if (pid.is_file() and merge_state(root)["phase"] == "running") else ()
    snap = PP._mg().provider_snapshot()
    pos = PP.position(Path(root), snapshot=snap, expect_pods=expect)
    out = {k: pos.get(k) for k in ("fetched_utc", "provider_billed_usd", "committed_usd", "project_cap_usd",
                                   "project_remaining_usd", "balance_usd", "account_pods", "account_volumes",
                                   "spend_per_hour")}
    #: the position leaves out the pods it was told to expect: every pod the snapshot lists is kept apart, so that "no
    #: pod" is never read from a filtered list
    out["every_pod_on_the_account"] = sorted(x.get("id") for x in (snap.get("account") or {}).get("pods") or [])
    out["expected_pods"] = list(expect)
    return out


def quote(live: bool = False, root: Path = REPO) -> dict:
    """``results/fl_next_quote.json``: the pair's terms, caps, funding and storage plan from the state now.

    With ``--live``, the provider, the relay and the dev box are read now (read-only, $0). Without it, the recorded
    quote's readings are reused and named as such."""
    t = terms(PRICE_BOUND, root)
    if live:
        prov, rl, dev = live_provider(root), relay_live(), dev_box_live(root)
    else:
        prev = read_json(Path(root) / rel(QUOTE))
        prov, rl, dev = prev["funding"]["live_provider"], prev["storage"]["relay_reading"], prev["storage"]["dev_box"]["live"]
    ms = merge_state(root)
    return {"schema": "aadistill.stage1.depth_recurrence.fl_next_quote/v2", "computed_utc": utc(), "round": ROUND,
            "readings": "read now" if live else "the recorded quote's readings, reused",
            "state": {"merge": ms, "fl_finals": fl_finals_state(root), "arms_done": arms_done(root)},
            "price_bound_per_gpu_usd_per_hour": PRICE_BOUND, "terms": t,
            "container_disk": container_disk(root),
            "funding": funding(t, ms, merge_money(ms, root), prov),
            "storage": {"relay_reading": rl, "relay": relay_terms(rl, root), "dev_box": dev_box_terms(dev, root),
                        "dev_box_cleanup": rel(CLEANUP),
                        "shared_objects": {
                            "inits": "both arms read their original arm's selection init from the relay (the same "
                                     "verified copy, one physical object each): nothing uploaded",
                            "teacher": "the pod's own snapshot of the pinned revision (one for both arms)",
                            "data": "the A-MIX pack from the relay's transfer prefix (one for both arms)",
                            "environments": "the relay's wheelhouses and the image (one pod)",
                            "evaluation": "the battery as a local asset (one copy)"}},
            "labels": "measured = read from a committed record or a live reading; derived = arithmetic on measured "
                      "values (rule named); planning = a figure that a later record replaces (named)",
            "authorizes": "nothing"}


def proposal(q: dict) -> dict:
    t, f = q["terms"], q["funding"]
    return {"schema": "aadistill.dmr1.proposal/v1", "study": "DMR1-R", "status": "proposed", "granted_by": "nobody",
            "decision": "PENDING: after U-FL-Merge's training, both-mode evaluation and closeout, the maintainer's "
                        "review of this preparation, the top-up and a new budget grant (and the relay room: "
                        "storage.relay.with_relocation)",
            "kind": KIND, "project_cumulative_cap_usd": f["project_cap_usd"], "recorded_utc": q["computed_utc"],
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
            "terms": t, "container_disk": q["container_disk"], "state": q["state"], "funding": f,
            "storage": {k: v for k, v in q["storage"].items() if k != "relay_reading"},
            "commands": commands(),
            "authorizes": "nothing: a proposal"}


# ---- before an issue: every check, none standing in for another (maintainer brief 2026-12-19, item 5) -------------

READINESS = LOGS / "results/fl_next_readiness.json"
CLEANUP = LOGS / "storage/fl_next_dev_box_cleanup.json"


def arm_binding(arm: str, root: Path = REPO) -> list[str]:
    """Why ``arm``'s plan, init and engine check are not bound as this round requires; empty when they are.

    The checks:
    - the plan is the one this tree derives from the arm's OWN init record;
    - the plan's unit carries that record's execution digest;
    - the record's weights are the original arm's;
    - the plan runs its own engine check in the session; an earlier PASS is never reused, because the original arm's
      PASS does not cover this mapping."""
    from stages.depth_merge import plan as PL
    from stages.depth_merge import session as S
    bad = []
    p = read_json(PL.out_path(arm))
    rec_p = rel(init_record_path(arm))
    rec = read_json(Path(root) / rec_p)
    ir = p.get("init_record") or {}
    if ir.get("path") != rec_p or ir.get("sha256") != sha256_file(Path(root) / rec_p):
        bad.append(f"{arm}: its plan names init record {ir.get('path')} ({str(ir.get('sha256'))[:12]}), not the bytes "
                   f"of {rec_p}")
    digest = rec["checkpoint"]["artifact_digest"]
    if ir.get("artifact_digest") != digest or p["units"][0]["initialization"].get("artifact_digest") != digest:
        bad.append(f"{arm}: its plan's execution digest is not its init record's")
    want = imported(PIN[arm]["init"], root)["checkpoint"]["files_sha256"]["model.safetensors"]
    if rec["checkpoint"]["files_sha256"]["model.safetensors"] != want or ir.get("model_safetensors_sha256") != want:
        bad.append(f"{arm}: its init record's weights are not the original arm's")
    ev = p.get("engine_validation") or {}
    if not ev.get("required") or ev.get("mode") == "reuse":
        bad.append(f"{arm}: its plan does not run its own engine check in the session")
    bad += [f"{arm}: {b}" for b in S.engine_validation_problems(arm, Path(root))]
    return bad


def readiness(q: dict, arm: str | None = None, root: Path = REPO, request: dict | None = None) -> dict:
    """The checks before an issue of ``KIND``, each reported apart, for the ATTEMPT that issue would fund. A pair
    session has no ``arm``; a later attempt names its one arm and resumes from an archive.

    ``request`` carries the issuer's own context (`session.main`'s issue). With no ``request`` the readiness CLI
    stands in for it: the grant (the proposal before one), the envelope, the live position and the largest cap the
    grant allows.
    - ``hard_cap_usd``: the cap asked for.
    - ``resume``: ``--resume-from``.
    - ``grant``: the grant read.
    - ``envelope``: the kind's cumulative ceiling, spent and remaining (`study_engineering.envelope`).
    - ``position``: the live position.
    - ``logs``: where the resume records are (tests).

    The checks:
    - **merge_complete**: U-FL-Merge trained, evaluated in both modes and closed out COMPLETE, bound to THIS final.
    - **no_pod**: the account holds no pod at all, read from the snapshot's unfiltered listing (a position read
      leaves out the pods it expects). This does not stand in for merge_complete.
    - **arms_bound**: each arm the attempt trains: its plan, init and engine check (`arm_binding`), and the whole
      preparation's check.
    - **resume_basis**: a first pair attempt resumes nothing. A later attempt resumes an arm the pair released, from
      its own record. The relay must hold the save point the pod's restore would take, at the evidence's step or a
      later one: complete and legal, with the evidence's files at the same step or its resume identity at a later
      one. A final in the evidence needs a verified final on the relay (`relay_basis`, `_resume_basis_problems`).
    - **relay_room**: the live headroom NOW covers what THIS attempt still adds (`relay_basis`: the remaining
      rotation from what the relay holds of each arm). An object already there is in the live use; nothing is removed
      to pass.
    - **dev_box**: the dev-box plan keeps the 2 GiB reserve after every write still to come, the next session's
      evidence included while any arm is not done. The launcher's evidence-room gate does not stand in for it.
    - **funding**: the requested cap against this attempt's terms (`attempt_funding`): the kind's per-session cap
      for this arm, the envelope's remainder, the reserve, the project cap's remainder, the balance and the attempt's
      feasibility. These are the issuer's own checks."""
    ms, prov = q["state"]["merge"], q["funding"]["live_provider"]
    req = dict(request or {})
    arms = (arm,) if arm else ORDER
    c = {}
    ok = ms["closeout_complete"] and ms["final_evaluated_both_modes"] and ms["closeout_status"] == "COMPLETE"
    c["merge_complete"] = {"ok": ok, "why": (f"{ms['run']} closed out COMPLETE; its final {str(ms['final_sha256'])[:16]} "
                                             "evaluated in both modes under its plan") if ok else
                           f"{ms['run']} is {ms['phase']} ({ms['closeout_status']}): "
                           f"{'; '.join(ms['final_evaluated_problems'][:1]) or 'closeout not COMPLETE'}"}
    if "every_pod_on_the_account" not in prov:
        pods = ["(no unfiltered pod listing in this reading)"]
    else:
        pods = sorted(set(prov["every_pod_on_the_account"]) | set(prov.get("account_pods") or []))
    c["no_pod"] = {"ok": not pods, "why": f"the account holds pods {pods}" if pods else
                   f"no pod on the account at {prov.get('fetched_utc')}"}
    bad = [b for a in arms for b in arm_binding(a, root)] + check(root)["problems"]
    c["arms_bound"] = {"ok": not bad, "why": "; ".join(bad[:4]) or
                       f"{', '.join(arms)}: plan from its own init record, execution digest bound, weights the original "
                       "arm's, its own engine check in the session; the whole preparation checks"}
    rb = relay_basis(arm, req.get("resume"), logs=req.get("logs"))
    c["resume_basis"] = {"ok": not rb["problems"], "why": "; ".join(rb["problems"][:3]) or rb["basis"]}
    head, nb = int(q["storage"]["relay"]["now"]["headroom_bytes"]), int(rb["need_bytes"])
    c["relay_room"] = {"ok": head >= nb, "why": f"headroom {head / GIB:.2f} GiB now for what this attempt still adds, "
                                                f"{nb / GIB:.2f} GiB ({rb['need_rule']})"}
    dv = q["storage"]["dev_box"]
    c["dev_box"] = {"ok": bool(dv["fits_with_reserve"]),
                    "why": f"the lowest remaining stage keeps {dv['lowest_free_gib']} GiB (reserve "
                           f"{DEV_BOX_RESERVE_BYTES / GIB:.0f} GiB)"}
    fbad, fund = attempt_funding(arm, req, prov)
    c["funding"] = {"ok": not fbad, "why": "; ".join(fbad[:3]) or
                    (f"${fund.get('hard_cap_usd')} + the ${fund.get('reserve_usd')} reserve: inside the kind's "
                     f"per-session cap ${fund.get('per_session_cap_usd')}, the envelope's "
                     f"${fund.get('envelope_remaining_usd')}, the project cap's ${fund.get('project_remaining_usd')} and "
                     f"the balance ${fund.get('balance_usd')}; the attempt is feasible")}
    return {"schema": "aadistill.stage1.depth_recurrence.fl_next_readiness/v2", "kind": KIND, "arm": arm,
            "attempt": {"resume": req.get("resume"), **fund, "relay": {k: rb[k] for k in ("need_bytes", "need_rule",
                                                                                          "held")}},
            "computed_utc": utc(), "quote_computed_utc": q["computed_utc"], "readings": q.get("readings"),
            "ok": all(v["ok"] for v in c.values()), "checks": c,
            "problems": [f"{k}: {v['why']}" for k, v in c.items() if not v["ok"]], "authorizes": "nothing"}


def attempt_funding(arm: str | None, request: dict, prov: dict) -> tuple[list[str], dict]:
    """The money of the attempt an issue would fund, checked with the issuer's OWN code (maintainer review
    2026-12-19: never the first attempt's full need again).

    Inputs:
    - the requested cap: ``hard_cap_usd``, or else the largest the grant allows now, i.e. the kind's per-session cap
      for this arm, bounded by the envelope's remainder and rounded down to the cent;
    - the kind's per-session cap for this arm (`session.session_terms`);
    - the envelope (`study_engineering.envelope`: every earlier attempt of the kind spent from one ceiling).

    Checks:
    - the cap does not exceed that per-session cap;
    - the cap plus the reserve fits the envelope, the project cap and the balance
      (`layer_merge_launch.reserve_problems`, `study_engineering.funding_problems`);
    - the attempt itself (`session.attempt`) is feasible: the arm alone only as a resume the pair released, the cap
      inside what is available now, and the work left inside the minutes the cap buys."""
    from shared import study_engineering as SE
    from stages.depth_merge import attempt_budget as AB
    from stages.depth_merge import session as S
    from stages.depth_recurrence import launch as L
    from stages.reasoning_inheritance.layer_merge_launch import reserve_problems
    v = L.VARIANT
    g = request.get("grant") or S.kind_grant(v, KIND, dry_run=True, arm=arm)
    env = request.get("envelope") or SE.envelope(v.study(), g, REPO, KIND)
    pos = request.get("position") or prov
    per = float(S.session_terms(v, KIND, arm, g)["per_session_hard_cap_usd"])
    cap = request.get("hard_cap_usd")
    cap = float(cap) if cap is not None else AB.floor_cents(min(per, float(env["remaining_usd"])))
    bad = []
    if cap > per + 1e-9:
        bad.append(f"${cap} exceeds the kind's per-session cap ${per} for {arm or 'the pair'}")
    for b in reserve_problems(cap, g, env, pos) + SE.funding_problems(cap, g, env, pos):
        if b not in bad:
            bad.append(b)
    terms = None
    try:
        terms = S.attempt(v, L.Authorization, KIND, arm, hard_cap_usd=cap, resume=request.get("resume"), g=g, env=env,
                          pos=pos, logs=request.get("logs"))
    except (AB.NoFeasibleAttempt, SE.AuthorizationError, ValueError) as exc:
        bad.append(f"the attempt: {exc}")
    r = float(g.get("teardown_reserve_usd") or 0.0)
    return bad, {"hard_cap_usd": cap, "reserve_usd": r, "need_usd": round(cap + r, 4), "per_session_cap_usd": per,
                 "envelope_remaining_usd": float(env["remaining_usd"]), "envelope_spent_usd": env.get("spent_usd"),
                 "project_remaining_usd": float(pos["project_remaining_usd"]),
                 "balance_usd": float(pos.get("balance_usd") or 0.0), "grant": g.get("_source"),
                 "driver_minutes": (terms or {}).get("driver_minutes")}


def relay_basis(arm: str | None, resume: str | None, *, logs: Path | None = None, list_records=None,
                lfs_sha=None) -> dict:
    """What THIS attempt still adds to the relay, and whether its resume stands on the relay.

    Read-only, $0: nothing is removed, and the last valid save point is never touched.

    For each arm the attempt trains:
    - **What the relay holds now.** The verified save points and final, each LFS object the record's
      (`single_operator_budget.launch.relay_state`, as the launch gate reads it).
    - **What it still adds.** The remaining rotation from that state (`session.training_relay_need`; a pair is
      `pair_relay_need` over its arms). Bytes already held are in the live use and are not asked again.
    - **The resume basis.** The archive's record (`session.single_arm_problems`, `resume_state_for`) names the step
      (or the final) its evidence resumes from. The relay must hold what the pod's restore would take for it, at that
      step or a LATER one of the same resume identity (`_resume_basis_problems`)."""
    from shared import study_engineering as SE
    from stages.depth_merge import common as DC
    from stages.depth_merge import session as S
    from stages.depth_recurrence import launch as L
    from stages.single_operator_budget import common as SC
    from stages.single_operator_budget import launch as SL
    from stages.teacher_parent_initialization import train_driver as TD
    v = L.VARIANT
    arms = (arm,) if arm else ORDER
    try:
        specs = S.parse_resume(resume)
    except SE.AuthorizationError as exc:
        return {"need_bytes": 0, "need_rule": "-", "held": {}, "problems": [str(exc)], "basis": ""}
    problems, needs, held = [], {}, {}
    if arm:
        problems += S.single_arm_problems(v, KIND, arm, resume, logs=logs)
    elif specs and set(specs) != set(ORDER):
        problems.append(f"a pair resume names one archive per arm {list(ORDER)}, not {sorted(map(str, specs))}")
    for x in arms:
        plan = read_json(REPO / S.kind_plan(v, KIND, x))
        seen: dict = {}

        def lr(prefix, _plan=plan, _seen=seen):
            got = (list_records or (lambda p: TD.list_records(p, TD.durability(_plan))))(prefix)
            _seen[prefix] = got
            return got
        before = DC.bind_for(x, v.kind_designs.get(KIND))
        try:
            #: what a restore can really take (content probed, `session.restorable_content`): an object that fails it
            #: stays in the live use and advances nothing, exactly as the launch gate reads it
            state = SL.relay_state(x, list_records=lr, lfs_sha=lfs_sha, plan=plan, content=S.restorable_content(plan))
        finally:
            SC.restore(before)
        held[x] = {u: {"save_points": s["save_points"], "final": s["final"], "not_reusable": len(s["not_reusable"])}
                   for u, s in state.items()}
        needs[x] = S.training_relay_need(x, plan, state, S.checkpoint_bytes(arm=x))
        one = specs.get(None) if arm else specs.get(x)
        if one:
            try:
                rstate, rec = S.resume_state_for(v, KIND, x, one, logs=logs, plan=plan)
            except (SE.AuthorizationError, ValueError) as exc:
                problems.append(f"{x}: {exc}")
                continue
            root_ev = Path(read_json(REPO / rec["path"]).get("evidence_root") or "")  #: an absolute path stays itself
            problems += _resume_basis_problems(x, plan, rstate, state, seen, root_ev, lfs_sha=lfs_sha)
        elif arm is None and specs:
            problems.append(f"{x}: no archive named for this arm")
    if arm:
        need, rule = needs[arm], "the arm's remaining rotation from what the relay holds of it"
    else:
        need = S.pair_relay_need(needs, max(int(n["margin_bytes"]) for n in needs.values()))
        rule = "the pair's remaining rotations with the relay lock, from what the relay holds of each arm"
    basis = (f"{arm}: resumes from {resume}" if arm else
             ("a pair resume from one archive per arm" if specs else "a first pair attempt: nothing to resume"))
    return {"need_bytes": int(need["need_bytes"]), "need_rule": rule, "held": held, "problems": problems,
            "basis": basis}


def _resume_basis_problems(arm: str, plan: dict, rstate: dict, state: dict, seen: dict, evidence_root: Path, *,
                           lfs_sha=None) -> list[str]:
    """Each unit the archive's evidence resumes, against what the pod's restore will REALLY take.

    - **A durable final in the evidence.** The relay must hold a verified final whose content is the record's.
    - **A save point at step N in the evidence.** The save point is read with the restore's own selection
      (`train_driver.savepoint_choice`, the half of `restore_savepoint` that chooses, run on the archived evidence
      and the relay's listing): the latest listed or recorded save point whose files the relay holds whole. The
      check passes only when THAT save point is:
      - at step N or later: an earlier one would train steps this attempt was not priced for;
      - legal for this arm and unit (`single_operator_budget.launch._listed_problem`): its planned step and path,
        verified, its LFS objects the record's, its content probed;
      - the same run: at N, the evidence's files; at a later step, the evidence's resume identity
        (``resume_identity.json``: the same data and initialization, `reclaim_superseded`'s rule).

      A complete but illegal candidate the restore would take (an unplanned step, for one) refuses. The check never
      assumes a fallback the pod would not make (maintainer review 2026-12-19). A restore that would stop
      (`ListingUnreadable`, `CheckpointIncomplete`) refuses too.

      Nothing is written to the evidence (the pod restores, downloads and re-hashes before it adopts), and nothing
      is removed.
    - **Step 0 with no final.** Nothing is needed on the relay."""
    from stages.single_operator_budget import launch as SL
    from stages.teacher_parent_initialization import train_driver as TD
    lfs = lfs_sha or SL._lfs_sha
    dur = TD.durability(plan)
    units = {u["unit"]: u for u in plan["units"]}
    bad = []
    for name, u in (rstate.get("units") or {}).items():
        rel_state = state.get(name) or {}
        up = f"{plan['relay_prefix_root']}/{arm}/{name}"
        if u.get("final_durable"):
            if not rel_state.get("final"):
                bad.append(f"{arm}/{name}: the evidence holds a durable final the relay does not hold whole and verified")
            continue
        n = int(u.get("from_step") or 0)
        if n <= 0:
            continue
        ev_unit = evidence_root / name
        ev = ev_unit / "savepoints.json"
        want = next((r.get("files_sha256") for r in (read_json(ev) if ev.is_file() else [])
                     if int(r.get("step", -1)) == n), None)
        if not want:
            bad.append(f"{arm}/{name}: the evidence ({ev}) records no files for step {n}")
            continue
        try:
            rec = TD.savepoint_choice(ev_unit, up, dur)["rec"]
        except (TD.ListingUnreadable, TD.CheckpointIncomplete) as exc:
            bad.append(f"{arm}/{name}: the pod's restore would stop ({type(exc).__name__}: {str(exc)[:300]}): no legal "
                       "resume basis")
            continue
        if rec is None:
            bad.append(f"{arm}/{name}: the pod's restore finds no save point the relay holds whole: no legal resume "
                       f"basis for step {n}")
            continue
        m = int(rec.get("step", -1))
        if m < n:
            bad.append(f"{arm}/{name}: the pod's restore would take step {m}, before the evidence's step {n} (no "
                       f"complete, legal save point at step {n} or later on the relay): no legal resume basis")
            continue
        cfg = units[name]["config"]
        why = SL._listed_problem({"record": rec, "present": True}, up=up, kind="savepoints",
                                 every=int(cfg["checkpoint"]["save_every"]),
                                 total=int(cfg["schedule"]["total_steps"]), lfs_sha=lfs,
                                 content=lambda r: TD.published_check(r, dur))
        if why:
            bad.append(f"{arm}/{name}: the pod's restore would take step {m}, which is {why}: refused, never assumed "
                       "to fall back")
            continue
        got = rec.get("files_sha256") or {}
        if m == n and got != want:
            bad.append(f"{arm}/{name}: the relay's save point at step {n} holds other files than the evidence recorded "
                       f"(resume identity not the same)")
        elif m > n and (got.get("resume_identity.json") is None
                        or got.get("resume_identity.json") != want.get("resume_identity.json")):
            bad.append(f"{arm}/{name}: the relay's later save point at step {m} carries another resume identity than "
                       f"the evidence's at step {n} (not the same data and initialization)")
    return bad


def ready_for_issue(arm: str | None = None, request: dict | None = None, root: Path = REPO) -> dict:
    """The issuer's hook (`launch.VARIANT.issue_checks`): the readiness of THIS attempt from live readings now."""
    return readiness(quote(live=True, root=root), arm, root, request)


# ---- the commands, one source for the report, the proposal and the tests -----------------------------------------

#: the shell layer: PYTHONPATH is exported, then the interpreter is called (a variable holding "VAR=value cmd" does not
#: set VAR when it is expanded: the shell takes "VAR=value" as the command's name)
ENV = {"PYTHONPATH": "src:scripts:scripts/stages/stage-1"}
PY = ".venv/bin/python"
LAUNCHER = "scripts/stages/stage-1/depth_recurrence/launch.py"
RELOCATE = "scripts/maintenance/consolidation/relocate_dms_option_a.py"
CREATE_ATTEMPTS = 144                 #: 12 h of capacity retries at 300 s, U-FL-Merge's acquisition window
CREATE_RETRY_SECONDS = 300


def commands(run_id: str = f"{KIND}_<UTC>", session_commit: str = "<SESSION_COMMIT>", *,
             expected_usd: float | str = "<EXPECTED>", hard_cap_usd: float | str = "<CAP>",
             project_cap_usd: float | str = "<PROJECT_CAP>", scr: str | None = None, arm: str = "<ARM>",
             archive: str = "<ARCHIVE@SHA256>", prev_scr: str = "<PREVIOUS_SCR>") -> dict:
    """Each step's argv, in order; the placeholders are filled at the step from the grant and the live quote.

    ``resume_one_arm`` is a later attempt of one arm the pair released and did not finish. It takes over that arm's
    evidence (``stage-resume``), checks THIS attempt (``ready --arm --resume-from --hard-cap-usd``) and issues it at
    what the kind has left."""
    scr = scr or f"~/aad-artifacts/stage1_depth_recurrence/{run_id}"
    c8 = session_commit[:8] if not session_commit.startswith("<") else "<C8>"
    launch = ["launch", "--kind", KIND, "--run-id", run_id, "--session-commit", session_commit,
              "--bundle", f"aad_autoinit_{c8}.bundle", "--scr", scr, "--max-price", f"{2 * PRICE_BOUND:.2f}",
              "--gpu-count", "2", "--disk-gb", str(CONTAINER_DISK_GB), "--create-attempts", str(CREATE_ATTEMPTS),
              "--create-retry-seconds", str(CREATE_RETRY_SECONDS)]
    issue = ["issue", "--kind", KIND, "--run-id", run_id, "--expected-usd", str(expected_usd),
             "--hard-cap-usd", str(hard_cap_usd)]
    return {
        "1_quote_after_merge_closeout": {"script": "scripts/stages/stage-1/depth_recurrence/fl_next.py",
                                         "argv": ["quote", "--live", "--write"]},
        "2_fl_finals_dry_run": {"script": RELOCATE, "argv": [[f"--fl-next-final", a] for a in FL_FINAL_ARMS]},
        "3_fl_finals_fetch": {"script": RELOCATE, "argv": [["--fl-next-final", a, "--fetch"] for a in FL_FINAL_ARMS],
                              "gate": "relocation_fetch_problems (the dev-box plan keeps 2 GiB after every later write)"},
        "4_grant": {"script": LAUNCHER,
                    "argv": ["grant", "--kind", KIND, "--decision", "<the maintainer's decision, quoted>",
                             "--granted-by", "maintainer", "--project-cap-usd", str(project_cap_usd)],
                    "note": "a pair kind is granted without --arms; --project-cap-usd only when the decision sets one"},
        "5_fl_finals_retire": {"script": RELOCATE,
                               "argv": [["--fl-next-final", a, "--retire"] for a in FL_FINAL_ARMS],
                               "gate": "relocation_retire_problems (the grant, U-FL-Merge COMPLETE and evaluated) and "
                                       "the tool's own: no pod, the dev-box copy re-hashed, the tombstone first"},
        "6_readiness": {"script": "scripts/stages/stage-1/depth_recurrence/fl_next.py",
                        "argv": ["ready", "--live", "--write"]},
        "7_issue": {"script": LAUNCHER, "argv": issue,
                    "note": "the issuer runs the readiness again (issue_checks) and writes governance/readiness.json"},
        "8_session_commit": {"shell": f"git add -A logs/stages/stage-1/depth_recurrence/runs/{run_id} && git commit "
                                      f"&& git push origin HEAD:research/reasoning-inheritance"},
        "9_bundle": {"python": "from stages.phase_c1 import bundle as B; B.stage_bundle(Path('.'), SESSION_COMMIT, "
                               f"workdir=Path('{scr}/bundle_stage'))"},
        "10_dry_runs": {"script": LAUNCHER,
                        "argv": [issue + ["--dry-run", "--out", "<SCRATCH>/auth.json"],
                                 [x if x != scr else "<SCRATCH>/scr" for x in launch]
                                 + ["--dry-run", "--authorization", "<SCRATCH>/auth.json"]]},
        "11_launch": {"script": LAUNCHER, "argv": launch, "stdin": "/dev/null"},
        "12_closeout": {"script": LAUNCHER, "argv": ["closeout", "--kind", KIND, "--run-id", run_id, "--scr", scr]},
        "resume_one_arm": {
            "script": LAUNCHER,
            "argv": [["stage-resume", "--kind", KIND, "--arm", arm, "--run-id", run_id, "--from", prev_scr],
                     ["issue", "--kind", KIND, "--arm", arm, "--resume-from", archive, "--run-id", run_id,
                      "--expected-usd", str(expected_usd), "--hard-cap-usd", str(hard_cap_usd)]],
            "readiness": {"script": "scripts/stages/stage-1/depth_recurrence/fl_next.py",
                          "argv": ["ready", "--live", "--write", "--arm", arm, "--resume-from", archive,
                                   "--hard-cap-usd", str(hard_cap_usd)]},
            "note": "the cap is at most the arm's own per-session cap and what the kind's ceiling leaves; the launch "
                    "then takes --arm and --resume-from with the same archive, on one GPU and 150 GB"},
        "shell": {"export": ENV, "python": PY,
                  "preamble": [f"export PYTHONPATH={ENV['PYTHONPATH']}", f"PY={PY}"]}}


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
                                    "quote", "proposal", "ready", "commands", "check"))
    ap.add_argument("--arm", default=None, help="ready: a later attempt's one arm (default: the pair session)")
    ap.add_argument("--hard-cap-usd", type=float, default=None,
                    help="ready: the cap the issue would ask for (default: the largest the grant allows now)")
    ap.add_argument("--resume-from", default=None, help="ready: the archive the attempt resumes from")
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
        rl, dv = q["storage"]["relay"], q["storage"]["dev_box"]
        print(json.dumps({"merge_phase": q["state"]["merge"]["phase"],
                          "fl_finals": {a: v["place"] for a, v in q["state"]["fl_finals"].items()},
                          "expected_usd": q["terms"]["expected_usd"], "cap": q["terms"]["cap"]["all_in_usd"],
                          "driver_minutes": q["terms"]["driver_minutes"], "funding_basis": q["funding"]["basis"],
                          "funding_cases": q["funding"]["cases"], "recommended": q["funding"]["recommended"],
                          "relay": {"now_headroom_gib": rl["now"]["headroom_gib"], "pair_need_gib": rl["pair_need_gib"],
                                    "after_merge_headroom_gib": rl["after_merge"]["headroom_gib"],
                                    "without_relocation": rl["without_relocation"],
                                    "with_relocation": rl["with_relocation"]},
                          "dev_box": {r["step"]: r["free_after_gib"] for r in dv["stages"]},
                          "dev_box_lowest_gib": dv["lowest_free_gib"], "dev_box_fits": dv["fits_with_reserve"]},
                         indent=1, default=str))
    elif a.cmd == "ready":
        req = {k: x for k, x in (("hard_cap_usd", a.hard_cap_usd), ("resume", a.resume_from)) if x is not None}
        r = ready_for_issue(a.arm, req) if a.live else readiness(quote(live=False), a.arm, request=req)
        if w:
            (REPO / rel(READINESS)).write_text(dumps(r))
        print(json.dumps({k: r[k] for k in ("ok", "problems", "readings")}, indent=1, ensure_ascii=False))
        return 0 if r["ok"] else 1
    elif a.cmd == "commands":
        print(json.dumps(commands(), indent=1))
    elif a.cmd == "check":
        r = check()
        print(json.dumps(r, indent=1))
        return 0 if r["ok"] else 1
    return 0


if __name__ == "__main__":
    #: run as the package's module, so every identity a reader computes names the module as the pod's driver does
    from stages.depth_recurrence import fl_next as _package
    raise SystemExit(_package.main())
