#!/usr/bin/env python3
"""MOI round 2 (~1.66B, three candidates from the sealed untrained Q24 init): every count, deletion, selection and
derived resource figure, from the real model implementation ($0, CPU, meta device).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/round2_structure.py \\
        --write [--start-mapping <the start's mapping.json>] | --check [--portable]

**The candidates** (``round2.json :: candidates``, the maintainer's fixed structures of 2026-12-30): W24 (Q24, FFN 1,920,
36 blocks), W16 (Q16, FFN 2,560, 36 blocks) and D24 (Q24, FFN 3,200, U-FL's 28 blocks on 36 logical positions), each
ONE slicing step from the start (FAA's untrained Q24 + FFN 3,200 init). Never searched or adjusted: the record reports
the real counts beside the maintainer's figures and refuses a structure the operators do not build.

**Counts.** Every count is `transformers.Qwen3ForCausalLM` on the meta device from the teacher's pinned config.json
(SOB1's `structures.instantiate`); D24's final is `aadistill...recurrent_depth.RecurrentDepthForCausalLM` from the
recurrent config written here, unique parameters (the tied head once, a shared block once). Deletions are counted
module by module against the start (attention, FFN, block norms).

**Selections** (``configs/.../round2_selection.json``), each in the ORIGINAL teacher's coordinates and in the START's
compressed coordinates (position i of a start block = its i-th kept teacher index, ascending): the 24 heads are FAA's
recorded Q24 lists (sha256 = the start record's), the 16 heads the same operator's 16-head selection (SOB1's recorded
lists), nested in the 24 in every block with 2 per KV group; the FFN the operator's rule on FAA's full score table at
1,920 / 2,560 / 3,200, each nested in the start's 3,200 (the table's 3,200 reproduces the start's mapping.json:
`reuse_identity`); D24's depth U-FL's uniform selection, checked equal to round 1's 28-block hybrid.

**Portable** (``--check --portable``, what the pod's contract runs): the FFN selection is read from the committed
document (each block's bitmask against its recorded sha256), never from FAA's score table on the dev box; every
other figure is re-derived. The output must still be byte-identical.

**Derived, never measured here** (labelled): FLOPs per token as EXECUTED (D24 runs all 36 logical positions), KV
cache, checkpoint bytes (2P / 4P / 4P + 8T), and one L40S's step seconds and peak memory scaled from the measured
single-arm sessions of the same recipe family.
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

from stages.multi_operator_initialization import common as C  # noqa: E402
from stages.multi_operator_initialization import rounds as R  # noqa: E402
from stages.multi_operator_initialization import structure as S  # noqa: E402

SCHEMA = "aadistill.stage1.multi_operator_initialization.round2_structure/v2"
SELECTION_SCHEMA = "aadistill.stage1.multi_operator_initialization.round2_selection/v2"
GIB = 2 ** 30
#: the measured single-GPU L40S training sessions the derived step time and memory read (their figures only)
MEASURED = {
    "q24_mos": {"units": "logs/stages/stage-1/module_output_supervision/runs/mos_train_20261226_185111/evidence/units.json",
                "geometry": {"num_attention_heads": 24, "intermediate_size": 3200}, "blocks": 36, "mos": True},
    "robust_hybrid": {"units": ("logs/stages/stage-1/multi_operator_initialization/runs/moi_robust_train_20261229_232138/"
                                "evidence/units.json"),
                      "geometry": {"num_attention_heads": 24, "intermediate_size": 4864}, "blocks": 28, "mos": True},
    "faa_q8": {"units": ("logs/stages/stage-1/ffn_attention_allocation/runs/faa_train_20261223_170329/evidence/"
                         "faa_ffn4480_q8/units.json"),
               "geometry": {"num_attention_heads": 8, "intermediate_size": 4480}, "blocks": 36, "mos": False},
    "faa_q24": {"units": ("logs/stages/stage-1/ffn_attention_allocation/runs/faa_train_20261223_170329/evidence/"
                          "faa_ffn3200_q24/units.json"),
                "geometry": {"num_attention_heads": 24, "intermediate_size": 3200}, "blocks": 36, "mos": False},
}
STEPS = 9701
BOUND_FACTOR = 1.15
FAA_SELECTION = "configs/stages/stage-1/ffn_attention_allocation/selection.json"
#: the 16-head selection of the same operator on the original teacher (FAA recorded it equal to the journal's)
SOB1_SELECTION = "configs/stages/stage-1/single_operator_budget/selection.json"


def round2_path(rnd: R.Round = R.ROUND2) -> Path:
    return rnd.config_path


def structure_path(rnd: R.Round = R.ROUND2) -> Path:
    return rnd.structure_path


def selection_path(rnd: R.Round = R.ROUND2) -> Path:
    return rnd.selection_path


def config_path(arm: str) -> Path:
    """The candidate's model config as it trains and is evaluated: D24's recurrent config, a width candidate's stock
    config."""
    return R.of_arm(arm).configs_dir / f"config_{arm}.json"


def child_config_path(arm: str, recurrent: bool) -> Path:
    """The config.json saved beside the built weights (a stock Qwen3 of the candidate's parameter blocks, as built):
    every candidate's own file. It is never the config a candidate is loaded with (`config_path`): D24's recurrent
    config replaces it at load (as in round 1), a width candidate's loading config declares the generative class
    (`config_texts`)."""
    return R.of_arm(arm).configs_dir / f"child_config_{arm}.json"


def round2(root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> dict:
    """The round's registered science (``round<n>.json``; round 2 by default)."""
    return rnd.doc(root)


def keys(root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> list[str]:
    return list(round2(root, rnd)["order"])


def alignment(root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> int:
    """The FFN width granularity the round registered (``round<n>.json :: structure_rules.ffn_alignment``; the
    operators' 128 when absent)."""
    return int((round2(root, rnd).get("structure_rules") or {}).get("ffn_alignment") or S.ALIGN)


def parent(rnd: R.Round, root: Path = C.REPO) -> dict | None:
    """A start that is an earlier round's candidate (``round<n>.json :: start.parent``): its round, arm and selection
    record, the record checked against the sha256 the start's init record bound at its build; None for a start built
    outside the numbered rounds (round 2's: FAA's Q24 init)."""
    s = round2(root, rnd)["start"]
    par = s.get("parent")
    if not par:
        return None
    pr = R.get(int(par["round"]))
    rec = C.read_json(Path(root) / s["init_record"])
    sp = Path(root) / C.rel(selection_path(pr))
    got = C.sha256_file(sp)
    if got != rec.get("selection_sha256") or got != par["selection_sha256"]:
        raise C.MOIError(f"{C.rel(sp)} is {got[:12]}: not the selection the start ({s['arm']}) was built from "
                         f"({str(rec.get('selection_sha256'))[:12]}) nor the registered {par['selection_sha256'][:12]}")
    return {"round": pr, "arm": par["arm"], "selection": C.read_json(sp), "selection_path": C.rel(sp),
            "selection_sha256": got}


# ---- counts --------------------------------------------------------------------------------------------------------

def stock_count(base: dict, q: int, f: int, layers: int) -> int:
    return S.stock(base, {"num_attention_heads": q, "intermediate_size": f, "num_hidden_layers": layers})["num_parameters"]


#: the mutually exclusive parameter categories, each a set of the real model's module names (`structure`'s
#: enumeration): attention with its q/k norms, the FFN, the tied embedding (counted once), and the other norms (the
#: blocks' input / post-attention RMSNorms and the final RMSNorm). Every module is in exactly one; the categories sum
#: to the model's parameter count (`_by_kind` refuses otherwise).
CATEGORIES = {"attention": lambda k: k.startswith("attention."),
              "ffn": lambda k: k.startswith("ffn."),
              "embedding_tied": lambda k: k == "embedding (tied head)",
              "other_norms": lambda k: k in ("block RMSNorms", "final RMSNorm")}


def _by_kind(mods: dict) -> dict:
    """``mods`` (module name -> parameters) in the exclusive `CATEGORIES`, with their total."""
    owners = {k: [c for c, rule in CATEGORIES.items() if rule(k)] for k in mods}
    stray = {k: v for k, v in owners.items() if len(v) != 1}
    if stray:
        raise C.MOIError(f"modules not in exactly one parameter category: {stray}")
    out = {c: sum(int(v) for k, v in mods.items() if owners[k] == [c]) for c in CATEGORIES}
    if sum(out.values()) != sum(int(v) for v in mods.values()):
        raise C.MOIError("the parameter categories do not sum to the model's parameters")
    return {**out, "total": sum(out.values())}


# ---- the start -----------------------------------------------------------------------------------------------------

def start(base: dict, root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> dict:
    """The registered start (``round<n>.json :: start``) against its sealed init record and the real model: COMPLETE,
    the same arm, weights, config and mapping, the same root teacher and geometry, and the stock count of that geometry
    equal to the record's and the registration's parameter count. A start built by an earlier round (``start.parent``)
    names its mapping file (``start.mapping_file``: that round's ``slicing.json``) and takes its head lists' sha256
    from that round's selection record (`parent`)."""
    r2 = round2(root, rnd)
    s = r2["start"]
    p = Path(root) / s["init_record"]
    rec = C.read_json(p)
    ck = rec["checkpoint"]
    bad = []
    if rec.get("status") != "COMPLETE" or rec.get("arm") != s["arm"]:
        bad.append(f"{s['init_record']} is not a COMPLETE record of {s['arm']}")
    if ck["files_sha256"].get("model.safetensors") != s["model_safetensors_sha256"] or \
            ck["files_sha256"].get("config.json") != s["config_sha256"]:
        bad.append("the record's weights or config are not the registered start's")
    if rec["mapping"]["files_sha256"].get(s.get("mapping_file", "mapping.json")) != s["mapping_sha256"]:
        bad.append("the record's mapping is not the registered start's")
    if (rec.get("root_teacher") or {}).get("root_teacher_sha256") != r2["teacher"]["root_teacher_sha256"]:
        bad.append("the start was built from another root teacher")
    g, want = ck["geometry"], s["geometry"]
    if any(int(g[k]) != int(want[k]) for k in ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim",
                                               "intermediate_size", "num_hidden_layers")):
        bad.append(f"the record's geometry {g} is not the registered {want}")
    mid = S.stock(base, {"num_attention_heads": int(want["num_attention_heads"]),
                         "intermediate_size": int(want["intermediate_size"]),
                         "num_hidden_layers": int(want["num_hidden_layers"])})
    n = int(mid["num_parameters"])
    if n != int(ck["num_parameters"]) or n != int(s["num_parameters"]):
        bad.append(f"the real model counts {n:,}, the record {ck['num_parameters']:,}, the registration "
                   f"{s['num_parameters']:,}")
    if bad:
        raise C.MOIError(f"the round-{rnd.n} start does not stand: {bad}")
    par = parent(rnd, root)
    heads_sha = (par["selection"]["attention"]["arms"][par["arm"]]["query_heads_sha256"] if par
                 else rec["attention"]["query_heads_sha256"])
    return {"arm": s["arm"], "init_record": s["init_record"], "init_record_sha256": C.sha256_file(p),
            "model_safetensors_sha256": s["model_safetensors_sha256"], "config_sha256": s["config_sha256"],
            "mapping_sha256": s["mapping_sha256"], "query_heads_sha256": heads_sha,
            "relay": {k: rec["relay"][k]["prefix"] for k in ("init", "mapping")},
            "num_parameters": n, "geometry": mid["geometry"], "modules": mid["modules"],
            "trainable_parameters": mid["trainable_parameters"]}


# ---- one candidate -------------------------------------------------------------------------------------------------

def depth_schedule(n: int, blocks: int) -> dict:
    from aadistill.initialization.adapters.recurrent_depth import block_calls, schedule_from_spans
    from aadistill.initialization.planning.depth_selection import uniform_endpoint_kept
    from aadistill.initialization.planning.layer_merge import spans_from_kept_blocks
    kept = uniform_endpoint_kept(n, blocks)
    spans = spans_from_kept_blocks(n, kept)
    sch = schedule_from_spans(spans)
    calls = block_calls(sch["layer_to_block"])
    return {"kept": kept, "kept_1based": [k + 1 for k in kept], "deleted": [x for x in range(n) if x not in kept],
            "deleted_1based": [x + 1 for x in range(n) if x not in kept], "spans": [list(s) for s in spans],
            "layer_to_block": sch["layer_to_block"], "root_layer_of_layer": sch["root_layer_of_layer"],
            "executions_per_block": [len(calls[b]) for b in range(blocks)],
            "logical_positions_of_block": {str(b): calls[b] for b in range(blocks)},
            "repeated_blocks": [b for b in range(blocks) if len(calls[b]) > 1],
            "block_source_teacher_layer": list(kept), "n_logical_layers": n, "n_parameter_blocks": blocks,
            "supervision": "per logical call: logical position p against teacher layer p (never the layer a block's "
                           "weights came from)"}


def round1_depth(root: Path = C.REPO) -> dict:
    """Round 1's 28-block hybrid's kept blocks and schedule (``plans/structure.json :: hybrid.depth``)."""
    d = C.read_json(Path(root) / C.rel(C.STRUCTURE))["hybrid"]["depth"]
    return {"kept": list(d["kept"]), "layer_to_block": list(d["layer_to_block"]),
            "source": C.rel(C.STRUCTURE) + " :: hybrid.depth"}


def kv_cache(base: dict, logical: int) -> dict:
    per = 2 * int(base["num_key_value_heads"]) * int(base["head_dim"]) * 2 * logical
    return {"bytes_per_token_bf16": per, "at_8192_tokens_gib": round(per * 8192 / GIB, 3),
            "at_40960_tokens_gib": round(per * 40960 / GIB, 3),
            "rule": "2 (K and V) x KV heads x head_dim x 2 bytes (bf16) x logical positions: a recurrent model caches "
                    "every logical call (U-FL's engine check), so D24's cache is the 36-position one"}


def checkpoint_bytes(p: int, t: int) -> dict:
    return {"init_bf16": 2 * p, "final_fp32": 4 * p, "save_point": 4 * p + 8 * t,
            "rule": "derived: 2P / 4P / 4P + 8T (SOB1's structures.py)"}


def config_texts(base: dict, q: int, f: int, blocks: int, layer_to_block: list[int] | None,
                 root: Path) -> tuple[str, str]:
    """(the training / evaluation config, the saved child's config) as text (HF's saved form: two-space, sorted)."""
    geo = {"num_attention_heads": q, "intermediate_size": f, "blocks": blocks}
    saved = S.base_config(base, geo, root)
    child = json.dumps(saved, indent=2, sort_keys=True) + "\n"
    if layer_to_block is None:
        #: the config a stock candidate is LOADED with (training, smoke, evaluation) declares the teacher's generative
        #: class: the saved child's fields come from R's init as saved (`structure.SAVED_CHILD`), whose architectures
        #: is the base class ``Qwen3Model`` -- vLLM serves that as a pooling model and refuses ``generate``
        #: (moi_r2_prep_20261231_074559's smoke check). The saved child (the init's own config.json) is kept as
        #: built; every load composes the candidate's config with the weights (`r2_prep_driver.model_dir`).
        gen = list(base["architectures"])
        if len(gen) != 1 or not str(gen[0]).endswith("ForCausalLM"):
            raise C.MOIError(f"the teacher declares {gen}, not one generative class")
        return json.dumps({**saved, "architectures": gen}, indent=2, sort_keys=True) + "\n", child
    return S.recurrent_config_text(base, geo, layer_to_block, root), child


def arm(base: dict, key: str, cand: dict, st: dict, teacher: dict, t_fl: dict, ctx: float,
        root: Path, rnd: R.Round = R.ROUND2) -> tuple[dict, str, str]:
    """One candidate's record, its config text and its saved child's config text."""
    ST = S._st()
    n = int(base["num_hidden_layers"])
    q, f, blocks = int(cand["num_attention_heads"]), int(cand["intermediate_size"]), int(cand["parameter_blocks"])
    sg = st["geometry"]
    align = alignment(root, rnd)
    if q % int(base["num_key_value_heads"]) or not 0 < q <= int(sg["num_attention_heads"]) or f % align or \
            not 0 < f <= int(sg["intermediate_size"]) or not 0 < blocks <= n or int(cand["logical_positions"]) != n:
        raise C.MOIError(f"{key}: ({q} heads, FFN {f}, {blocks} blocks) is not a sub-structure of the start the "
                         "operators build")
    mid = S.stock(base, {"num_attention_heads": q, "intermediate_size": f})
    bad = ST.legality(mid["geometry"], teacher["geometry"], ["FFN", "ATTENTION"], align=align)
    if bad:
        raise C.MOIError(f"{key}: the width model is not a structure the operators build: {bad}")
    recurrent = blocks < n
    sch = depth_schedule(n, blocks) if recurrent else None
    text, child = config_texts(base, q, f, blocks, sch["layer_to_block"] if recurrent else None, root)
    if recurrent:
        fm = S.instantiate_recurrent(json.loads(text))
        mods = ST.modules(fm)
        fn = int(sum(mods.values()))
        if fn != stock_count(base, q, f, blocks):
            raise C.MOIError(f"{key}: the recurrent model counts {fn:,}, its blocks as a stock model differ")
    else:
        mods, fn = mid["modules"], mid["num_parameters"]
    t = int(ST.trainable(mods))
    name = rnd.arm_name(q, f, blocks, n)
    fl = S.flops(mid["geometry"], mid["modules"], t_fl, ctx)
    s_kind, f_kind = _by_kind(st["modules"]), _by_kind(mods)
    deleted = {k: s_kind[k] - f_kind[k] for k in s_kind}
    total = st["num_parameters"] - fn
    if deleted["total"] != total or s_kind["total"] != st["num_parameters"] or f_kind["total"] != fn:
        raise C.MOIError(f"{key}: the parameter categories do not sum to the start's, the final's or the deletion")
    mf = cand.get("maintainer_figures") or {}
    agree = {"final": int(mf["final"]) == fn if "final" in mf else None,
             "deleted": int(mf["deleted"]) == total if "deleted" in mf else None,
             "deleted_attention": int(mf["deleted_attention"]) == deleted["attention"] if "deleted_attention" in mf
             else None,
             "deleted_ffn": int(mf["deleted_ffn"]) == deleted["ffn"] if "deleted_ffn" in mf else None}
    doc = {"key": key, "arm": name, "label_zh": cand["label_zh"], "operation": cand["operation"],
           "geometry": {**mid["geometry"], "num_hidden_layers": n, "num_parameter_blocks": blocks,
                        "query_heads_per_kv_group": q // int(base["num_key_value_heads"])},
           "gqa": (f"{q} query heads on {base['num_key_value_heads']} KV heads: {q // int(base['num_key_value_heads'])} "
                   "per group (legal: a multiple of the KV heads; KV heads, head_dim and the residual width kept)"),
           "stages": {"teacher": teacher["num_parameters"], "start": st["num_parameters"], "final": fn},
           "deletions": {"from_start": total, "from_start_by_module": deleted,
                         "categories": "exclusive (round2_structure.CATEGORIES): attention incl. q/k norms, FFN, tied "
                                       "embedding once, other norms (block and final RMSNorms); they sum to the total",
                         "from_start_fraction": round(total / st["num_parameters"], 5),
                         "attention_share": round(deleted["attention"] / total, 4),
                         "ffn_share": round(deleted["ffn"] / total, 4),
                         "from_teacher": teacher["num_parameters"] - fn,
                         "compression_vs_teacher": round(teacher["num_parameters"] / fn, 4),
                         "maintainer_figures": mf,
                         "equal_to_maintainer_figures": {k: v for k, v in agree.items() if v is not None}},
           "final": {"num_parameters": fn, "trainable_parameters": t, "modules": mods, "allocation": f_kind,
                     "attention_share_of_blocks": round(f_kind["attention"] / (f_kind["attention"] + f_kind["ffn"]), 4),
                     "checkpoint_bytes": checkpoint_bytes(fn, t)},
           "flops_per_token": {**fl, "executed": f"{n} logical positions of the {q}-head, FFN {f} block"},
           "kv_cache": kv_cache(base, n),
           "config": {"path": C.rel(config_path(name)), "sha256": C.sha256_text(text),
                      "kind": "recurrent (RecurrentDepthForCausalLM)" if recurrent else "stock Qwen3"},
           "child_config": {"path": C.rel(child_config_path(name, recurrent)), "sha256": C.sha256_text(child),
                            "rule": "the config.json saved beside the built weights"}}
    if recurrent:
        r1 = round1_depth(root)
        eq = {"kept": sch["kept"] == r1["kept"], "layer_to_block": sch["layer_to_block"] == r1["layer_to_block"]}
        if not all(eq.values()):
            raise C.MOIError(f"{key}: U-FL's 36 -> {blocks} selection is not round 1's 28-block hybrid's: {eq}")
        doc["depth"] = {**sch, "equals_round1_hybrid": {**eq, "source": r1["source"]}}
        for pn in range(2, rnd.n):
            #: every earlier numbered round's depth candidate at the same block count: the same U-FL map
            pst = C.read_json(Path(root) / C.rel(structure_path(R.get(pn))))
            same = [a for a in pst["arms"].values() if (a.get("depth") or {}).get("n_parameter_blocks") == blocks]
            if len(same) != 1:
                raise C.MOIError(f"{key}: round {pn} has {len(same)} depth candidates at {blocks} blocks")
            pe = {"kept": sch["kept"] == same[0]["depth"]["kept"],
                  "layer_to_block": sch["layer_to_block"] == same[0]["depth"]["layer_to_block"]}
            if not all(pe.values()):
                raise C.MOIError(f"{key}: U-FL's 36 -> {blocks} selection is not round {pn}'s {same[0]['arm']}: {pe}")
            doc["depth"][f"equals_round{pn}_{same[0]['key']}"] = {**pe, "arm": same[0]["arm"],
                                                                 "source": C.rel(structure_path(R.get(pn)))}
    return doc, text, child


# ---- derived step time and memory -----------------------------------------------------------------------------------

def references(root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> dict:
    """The measured sessions a round scales its step time and memory from: ``round<n>.json ::
    estimates.measured_references`` when registered, else round 2's `MEASURED`."""
    return (round2(root, rnd).get("estimates") or {}).get("measured_references") or MEASURED


def measured(root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> dict:
    out = {}
    for k, m in references(root, rnd).items():
        units = C.read_json(Path(root) / m["units"])["units"]
        (name, u), = units.items()
        tel, probes = u["telemetry"], (u.get("memory") or {}).get("probes") or []
        out[k] = {"unit": name, "source": m["units"], "mos": m["mos"], "blocks": m["blocks"], **m["geometry"],
                  "all_in_seconds_per_step": round(float(u["train_seconds"]) / STEPS, 4),
                  "median_seconds_per_step": tel["median_seconds_per_step"],
                  "peak_allocated_gib": max([float(tel["peak_gpu_mem_gb"])] + [float(p["peak_allocated_gib"]) for p in probes]),
                  "peak_reserved_gib": max([float(tel["peak_gpu_mem_reserved_gb"])] + [float(p["peak_reserved_gib"]) for p in probes]),
                  "least_device_free_gib": min([float(p["min_device_free_gib"]) for p in probes] or [float("nan")]),
                  "device_total_gib": max([float(p["device_total_gib"]) for p in probes] or [float("nan")])}
    return out


def estimates(arms: dict, base: dict, teacher: dict, t_fl: dict, ctx: float, seq: int, root: Path,
              rnd: R.Round = R.ROUND2) -> dict:
    """Per candidate: step seconds = each measured session's all-in step x the candidate / that session training-FLOPs
    ratio (a session without MOS also x Q24's measured MOS factor); expected from Q24 + MOS, bound = the largest of
    them x 1.15. Peak memory = 4P + 12T + the bf16 teacher + the fp32 inputs checkpointed at the 36 logical calls + the
    measured rest of a session (its peak less those terms): expected Q24 + MOS's rest, conservative the largest."""
    meas = measured(root, rnd)
    #: the reference each candidate's EXPECTED step comes from (``estimates.expected_reference``: key -> reference;
    #: round 2: Q24 + MOS for all); the bound is always the largest prediction x BOUND_FACTOR
    exp_ref = (round2(root, rnd).get("estimates") or {}).get("expected_reference") or {}
    n, d = int(base["num_hidden_layers"]), int(base["hidden_size"])
    ref_fl, ref_static = {}, {}
    for k, m in meas.items():
        g = S.stock(base, {"num_attention_heads": m["num_attention_heads"], "intermediate_size": m["intermediate_size"]})
        ref_fl[k] = S.flops(g["geometry"], g["modules"], t_fl, ctx)["training_flops_per_token"]["with_attention"]
        blocks = S.stock(base, {"num_attention_heads": m["num_attention_heads"],
                                "intermediate_size": m["intermediate_size"], "num_hidden_layers": m["blocks"]})
        ref_static[k] = (4 * blocks["num_parameters"] + 12 * blocks["trainable_parameters"]) / GIB
    fixed = (2 * teacher["num_parameters"] + 4 * n * d * seq) / GIB
    mos_factor = meas["q24_mos"]["all_in_seconds_per_step"] / meas["faa_q24"]["all_in_seconds_per_step"]
    rest = {k: round(m["peak_allocated_gib"] - ref_static[k] - fixed, 3) for k, m in meas.items()}
    total = meas["q24_mos"]["device_total_gib"]
    over = max(m["peak_reserved_gib"] - m["peak_allocated_gib"] for m in meas.values())
    out = {}
    for key, a in arms.items():
        tf = a["flops_per_token"]["training_flops_per_token"]["with_attention"]
        pred = {k: round(m["all_in_seconds_per_step"] * tf / ref_fl[k] * (1.0 if m["mos"] else mos_factor), 4)
                for k, m in meas.items()}
        refs = exp_ref.get(key, "q24_mos")
        refs = [refs] if isinstance(refs, str) else list(refs)
        #: a list of references: the EXPECTED step is the largest of their predictions (a smaller model is never
        #: assumed faster than every measured session that resembles it)
        exp_s, bound_s = max(pred[r] for r in refs), max(pred.values()) * BOUND_FACTOR
        static = (4 * a["final"]["num_parameters"] + 12 * a["final"]["trainable_parameters"]) / GIB
        e_alloc, c_alloc = static + fixed + max(rest[r] for r in refs), static + fixed + max(rest.values())
        out[key] = {"step": {"predicted_all_in_seconds_by_reference": pred,
                             **({"expected_reference": exp_ref[key]} if key in exp_ref else {}),
                             "expected_all_in_seconds": exp_s, "bound_all_in_seconds": round(bound_s, 4),
                             "expected_train_hours": round(exp_s * STEPS / 3600, 2),
                             "bound_train_hours": round(bound_s * STEPS / 3600, 2),
                             "training_flops_ratio_to_q24_mos": round(tf / ref_fl["q24_mos"], 5)},
                    "memory": {"static_gib": round(static, 3), "teacher_and_checkpointed_inputs_gib": round(fixed, 3),
                               "expected_peak_allocated_gib": round(e_alloc, 2),
                               "conservative_peak_allocated_gib": round(c_alloc, 2),
                               "conservative_margin_reserved_gib": round(total - c_alloc - over, 2),
                               "device_total_gib": total}}
    return {"rule": ("DERIVED, not measured at these structures: step = a measured session's all-in seconds x the "
                     "training-FLOPs ratio (sessions without MOS also x Q24's measured MOS factor "
                     f"{mos_factor:.4f}); expected from Q24 + MOS, bound = the largest prediction x {BOUND_FACTOR}. "
                     "Memory: 4P + 12T + 2 P_teacher + 4 x 36 x d x sequence + the measured rest (expected Q24 + MOS's, "
                     "conservative the largest). The calibration session's engineering steps measure both on each "
                     "built init"),
            "measured": meas, "reference_training_flops": ref_fl, "measured_rest_gib": rest,
            "reserved_overhead_gib": round(over, 3), "mos_factor": round(mos_factor, 5), "arms": out}


# ---- the selection -------------------------------------------------------------------------------------------------

def head_lists(root: Path = C.REPO, rnd: R.Round = R.ROUND2) -> dict[int, dict]:
    """The recorded head lists on the original teacher: 24 (FAA's Q24, sha256 = the start's: its init record's, or for
    a start built by an earlier round, that round's recorded lists of the start arm) and 16 (the same operator's
    16-head selection, SOB1's record), each block's list ascending and unique."""
    faa = C.read_json(Path(root) / FAA_SELECTION)["attention"]["arms"]["faa_ffn3200_q24"]
    sob = C.read_json(Path(root) / SOB1_SELECTION)["ffn_attention"]["attention"]
    par = parent(rnd, root)
    want = (par["selection"]["attention"]["arms"][par["arm"]]["query_heads_sha256"] if par else
            C.read_json(Path(root) / round2(root, rnd)["start"]["init_record"])["attention"]["query_heads_sha256"])
    got = C.sha256_text(json.dumps(faa["query_heads"], sort_keys=True))
    if got != want:
        raise C.MOIError(f"FAA's 24-head lists hash to {got[:12]}, the start record's {want[:12]}")
    if int(sob["num_attention_heads"]) != 16:
        raise C.MOIError(f"{SOB1_SELECTION}'s selection is {sob['num_attention_heads']} heads, not 16")
    out = {}
    for q, lists, src, sha in ((24, faa["query_heads"], FAA_SELECTION + " :: attention.arms.faa_ffn3200_q24.query_heads",
                                got),
                               (16, sob["query_heads"], SOB1_SELECTION + " :: ffn_attention.attention.query_heads",
                                C.sha256_text(json.dumps(sob["query_heads"], sort_keys=True)))):
        ls = {str(b): [int(h) for h in v] for b, v in lists.items()}
        if any(v != sorted(set(v)) for v in ls.values()):
            raise C.MOIError(f"a recorded {q}-head list is not ascending and unique")
        out[q] = {"lists": ls, "source": src, "source_sha256": C.sha256_file(Path(root) / src.split(" :: ")[0]),
                  "sha256": sha}
    return out


def positions(child: list[int], parent: list[int]) -> list[int]:
    """``child``'s positions in ``parent`` (both ascending teacher indices); refused unless ``child`` is a subset."""
    at = {x: i for i, x in enumerate(parent)}
    miss = [x for x in child if x not in at]
    if miss:
        raise C.MOIError(f"{miss[:4]} are not in the start's kept set: not a subset")
    return [at[x] for x in child]


def heads_doc(q: int, lists: dict, start24: dict, kv: int, teacher_heads_n: int) -> dict:
    """A candidate's heads: ``q // kv`` in every KV group (the teacher's group of head h is h // (teacher heads / kv)),
    their teacher indices and their positions among the start's 24."""
    per, group = q // kv, teacher_heads_n // kv
    pos = {}
    for b, v in lists.items():
        if len(v) != q or any(sum(1 for h in v if h // group == g) != per for g in range(kv)):
            raise C.MOIError(f"block {b}: {v} is not {per} query heads in every one of the {kv} KV groups")
        pos[b] = positions(v, start24[b])
    return {"num_attention_heads": q, "per_kv_group": per, "query_heads": lists,
            "query_heads_sha256": C.sha256_text(json.dumps(lists, sort_keys=True)),
            "start_positions": pos, "start_positions_sha256": C.sha256_text(json.dumps(pos, sort_keys=True)),
            "nested_in_start": True}


def reuse_identity(mapping: Path | None, kept3200: list[list[int]], root: Path = C.REPO,
                   recorded: dict | None = None, rnd: R.Round = R.ROUND2) -> dict:
    """The score table against the start's recorded kept lists: topk(start's F) per block equals its mapping.json's FFN
    neurons and FAA's 24-head lists equal its heads (in order). Without a mapping file the recorded result stands only
    if it named the start's mapping sha256. A start built by an earlier round is checked against that round's
    committed selection record (`parent`: its teacher-coordinate FFN and head lists of the start arm), no file needed."""
    s = round2(root, rnd)["start"]
    par = parent(rnd, root)
    if par is not None:
        q24 = head_lists(root, rnd)[24]["lists"]
        ffn_bad = [b for b in range(len(kept3200)) if kept3200[b] != kept_lists(par["selection"], par["arm"])[b]]
        head_bad = [b for b, v in teacher_heads(par["selection"], par["arm"]).items() if q24[str(b)] != v]
        if ffn_bad or head_bad:
            raise C.MOIError(f"the score table does not reproduce the start's recorded lists (FFN blocks {ffn_bad}, "
                             f"heads {head_bad})")
        return {"parent_selection": par["selection_path"], "parent_selection_sha256": par["selection_sha256"],
                "parent_arm": par["arm"], "intermediate_size": len(kept3200[0]), "blocks_equal": len(kept3200),
                "ffn_equal": True, "heads_equal": True,
                "rule": "topk(score, the start's F).indices.sort() on the pinned table equals the start arm's recorded "
                        "teacher-coordinate FFN lists in every block, and FAA's 24-head lists equal its recorded heads: "
                        "the start's position i is its i-th kept teacher index, ascending"}
    want = s["mapping_sha256"]
    if mapping is None:
        if not recorded or recorded.get("mapping_sha256") != want:
            raise C.MOIError("no start mapping given and no recorded reuse check of it: pass --start-mapping")
        return recorded
    if C.sha256_file(Path(mapping)) != want:
        raise C.MOIError(f"{mapping} is not the start's mapping.json {want[:12]}")
    m = C.read_json(Path(mapping))
    q24 = head_lists(root)[24]["lists"]
    ffn_bad = [b for b in range(len(kept3200)) if kept3200[b] != [int(x) for x in m["ffn_neurons"][str(b)]]]
    head_bad = [b for b in range(len(kept3200)) if q24[str(b)] != [int(x) for x in m["query_heads"][str(b)]]]
    if ffn_bad or head_bad:
        raise C.MOIError(f"the score table does not reproduce the start's kept lists (FFN blocks {ffn_bad}, heads "
                         f"{head_bad})")
    prefix = C.read_json(Path(root) / s["init_record"])["relay"]["mapping"]["prefix"]
    return {"mapping_sha256": want, "mapping_source": prefix + "/mapping/mapping.json",
            "intermediate_size": 3200, "blocks_equal": len(kept3200), "ffn_equal": True, "heads_equal": True,
            "rule": "topk(score, 3,200).indices.sort() on the pinned table equals the start's recorded FFN neurons in "
                    "every block, and FAA's 24-head lists equal its recorded heads (in order): the start's position i "
                    "is its i-th kept teacher index, ascending"}


def _ffn_arm(kept: list[list[int]], kept_start: list[list[int]], n: int, scores) -> dict:
    pos = [positions(k, s) for k, s in zip(kept, kept_start)]
    m = len(kept_start[0])
    return {"intermediate_size": len(kept[0]),
            "kept_bitmask_hex": {str(b): S.bitmask_hex(k, n) for b, k in enumerate(kept)},
            "kept_sha256": {str(b): C.sha256_text(json.dumps(k)) for b, k in enumerate(kept)},
            "kept_sha256_all": C.sha256_text(json.dumps(kept)),
            "start_positions_bitmask_hex": {str(b): S.bitmask_hex(p, m) for b, p in enumerate(pos)},
            "start_positions_sha256_all": C.sha256_text(json.dumps(pos)),
            "nested_in_start": True, "boundary": S.boundary(scores, len(kept[0]))}


def selection_doc(arms: dict, root: Path, mapping: Path | None, recorded: dict | None, *,
                  portable_from: dict | None = None, rnd: R.Round = R.ROUND2) -> dict:
    """The selection (module docstring). ``portable_from``: the committed document, whose FFN entries are read back
    (each block against its recorded sha256) instead of the dev box's score table."""
    r2 = round2(root, rnd)
    kv = int(r2["start"]["geometry"]["num_key_value_heads"])
    f_start = int(r2["start"]["geometry"]["intermediate_size"])
    t_heads = int(C.read_json(Path(root) / FAA_SELECTION)["attention"]["source"]["teacher_query_heads"])
    hl = head_lists(root, rnd)
    start24 = hl[24]["lists"]
    att = {}
    for a in arms.values():
        q = int(a["geometry"]["num_attention_heads"])
        att[a["arm"]] = {**heads_doc(q, hl[q]["lists"], start24, kv, t_heads), "source": hl[q]["source"],
                         "source_sha256": hl[q]["source_sha256"]}
    src = C.source(root)
    if portable_from is None:
        scores = S.ffn_scores(root)
        n = int(scores.shape[1])
        k3200 = S.kept_neurons(scores, f_start)
        ffn = {a["arm"]: _ffn_arm(S.kept_neurons(scores, int(a["geometry"]["intermediate_size"])), k3200, n, scores)
               for a in arms.values()}
        ffn_start = {"intermediate_size": f_start,
                     "kept_bitmask_hex": {str(b): S.bitmask_hex(k, n) for b, k in enumerate(k3200)},
                     "kept_sha256_all": C.sha256_text(json.dumps(k3200)),
                     "reuse_identity": reuse_identity(mapping, k3200, root, recorded, rnd)}
        shape = list(scores.shape)
    else:
        old = portable_from["ffn"]
        n = int(old["teacher_intermediate_size"])
        for a in arms.values():
            kept_lists(portable_from, a["arm"])
            start_ffn_positions(portable_from, a["arm"])
        start_kept_lists(portable_from)
        ffn, ffn_start, shape = old["arms"], old["start"], old["scores"]["shape"]
    return {"schema": SELECTION_SCHEMA, f"round{rnd.n}_sha256": C.sha256_file(Path(root) / C.rel(round2_path(rnd))),
            "n_root_blocks": len(start24),
            "rule": r2.get("selection_rule") or (
                "every selection on the original teacher, in the teacher's coordinates and the start's: the start "
                "is FAA's untrained Q24 init (24 heads, FFN 3,200, 36 blocks); each candidate keeps a subset of "
                "its heads and neurons (or U-FL's kept blocks, copied verbatim); one slicing step, no training"),
            "start": {"init_record": r2["start"]["init_record"],
                      "init_record_sha256": C.sha256_file(Path(root) / r2["start"]["init_record"]),
                      "model_safetensors_sha256": r2["start"]["model_safetensors_sha256"],
                      "query_heads_sha256": hl[24]["sha256"]},
            "attention": {"impl_id": "attention.activation_importance_v1", "teacher_query_heads": t_heads,
                          "start": {"num_attention_heads": 24, "query_heads": start24,
                                    "query_heads_sha256": C.sha256_text(json.dumps(start24, sort_keys=True)),
                                    "source": hl[24]["source"]},
                          "rule": "the recorded selections of the same operator on the original teacher (24: FAA's "
                                  "Q24, 16: SOB1's / FAA's recorded 16-head), each block ascending; a candidate's "
                                  "heads a subset of the start's, an equal number per KV group",
                          "arms": att},
            "ffn": {"impl_id": "ffn.activation_importance_v0",
                    "scores": {"path": src["ffn_scores"]["path"], "sha256": src["ffn_scores"]["sha256"],
                               "shape": shape, "dtype": "float64"},
                    "rule": "per block topk(score, intermediate_size).indices.sort() (the operator's own)",
                    "teacher_intermediate_size": n, "start": ffn_start, "arms": ffn},
            "depth": {a["arm"]: {k: a["depth"][k] for k in ("kept", "kept_1based", "layer_to_block")}
                      for a in arms.values() if "depth" in a},
            "authorizes": "nothing"}


def kept_lists(doc: dict, arm: str) -> list[list[int]]:
    """A candidate's FFN kept lists in the TEACHER's coordinates, checked against their recorded sha256."""
    f = doc["ffn"]["arms"][arm]
    n = int(doc["ffn"]["teacher_intermediate_size"])
    out = []
    for b in range(int(doc["n_root_blocks"])):
        k = S.from_bitmask(f["kept_bitmask_hex"][str(b)], n)
        if len(k) != int(f["intermediate_size"]) or C.sha256_text(json.dumps(k)) != f["kept_sha256"][str(b)]:
            raise C.MOIError(f"{arm} block {b}: the FFN bitmask is not its recorded list")
        out.append(k)
    if C.sha256_text(json.dumps(out)) != f["kept_sha256_all"]:
        raise C.MOIError(f"{arm}: the FFN lists are not the recorded ones")
    return out


def start_ffn_positions(doc: dict, arm: str) -> list[list[int]]:
    """A candidate's FFN neurons in the START's coordinates (positions among its 3,200), checked against their sha256."""
    f = doc["ffn"]["arms"][arm]
    m = int(doc["ffn"]["start"]["intermediate_size"])
    out = [S.from_bitmask(f["start_positions_bitmask_hex"][str(b)], m) for b in range(int(doc["n_root_blocks"]))]
    if any(len(p) != int(f["intermediate_size"]) for p in out) or \
            C.sha256_text(json.dumps(out)) != f["start_positions_sha256_all"]:
        raise C.MOIError(f"{arm}: the FFN start positions are not the recorded ones")
    return out


def start_kept_lists(doc: dict) -> list[list[int]]:
    """The START's FFN neurons in the teacher's coordinates (its 3,200 per block), checked against their sha256."""
    f = doc["ffn"]["start"]
    n = int(doc["ffn"]["teacher_intermediate_size"])
    out = [S.from_bitmask(f["kept_bitmask_hex"][str(b)], n) for b in range(int(doc["n_root_blocks"]))]
    if any(len(k) != int(f["intermediate_size"]) for k in out) or C.sha256_text(json.dumps(out)) != f["kept_sha256_all"]:
        raise C.MOIError("the start's FFN lists are not the recorded ones")
    return out


def start_teacher_heads(doc: dict) -> dict[int, list[int]]:
    """The START's 24 heads in the teacher's coordinates, checked against their sha256 (the start record's)."""
    a = doc["attention"]["start"]
    if C.sha256_text(json.dumps(a["query_heads"], sort_keys=True)) != a["query_heads_sha256"] or \
            a["query_heads_sha256"] != doc["start"]["query_heads_sha256"]:
        raise C.MOIError("the start's head lists are not the recorded ones")
    return {int(b): list(v) for b, v in a["query_heads"].items()}


def start_head_positions(doc: dict, arm: str) -> dict[int, list[int]]:
    """A candidate's heads in the START's coordinates (positions among its 24), checked against their sha256."""
    a = doc["attention"]["arms"][arm]
    if C.sha256_text(json.dumps(a["start_positions"], sort_keys=True)) != a["start_positions_sha256"]:
        raise C.MOIError(f"{arm}: the head start positions are not the recorded ones")
    return {int(b): list(v) for b, v in a["start_positions"].items()}


def teacher_heads(doc: dict, arm: str) -> dict[int, list[int]]:
    """A candidate's heads in the TEACHER's coordinates, checked against their sha256."""
    a = doc["attention"]["arms"][arm]
    if C.sha256_text(json.dumps(a["query_heads"], sort_keys=True)) != a["query_heads_sha256"]:
        raise C.MOIError(f"{arm}: the head lists are not the recorded ones")
    return {int(b): list(v) for b, v in a["query_heads"].items()}


# ---- the document --------------------------------------------------------------------------------------------------

def build(root: Path = C.REPO, mapping: Path | None = None, *, portable: bool = False,
          rnd: R.Round = R.ROUND2) -> tuple[dict, dict, dict]:
    ST = S._st()
    r2 = round2(root, rnd)
    md = S.mos_design(root)
    base = S.teacher_base(root)
    teacher = S.stock(base, {})
    if teacher["num_parameters"] != int(md["teacher"]["num_parameters"]):
        raise C.MOIError("the teacher does not instantiate to the design's pinned count")
    st = start(base, root, rnd)
    seq = int(md["evaluation"]["protocol"]["context"]["tokens"])
    ctx = (seq + 1) / 2
    t_fl = ST.flops_per_token(teacher["geometry"], teacher["modules"], ctx)
    arms, texts = {}, {}
    for key in r2["order"]:
        a, text, child = arm(base, key, r2["candidates"][key], st, teacher, t_fl, ctx, root, rnd)
        arms[key] = a
        texts[C.rel(config_path(a["arm"]))] = text
        texts[a["child_config"]["path"]] = child
    s_fl = S.flops(st["geometry"], st["modules"], t_fl, ctx)
    st_tf = s_fl["training_flops_per_token"]["with_attention"]
    st_ff = sum(s_fl["forward_flops_per_token"].values())
    for a in arms.values():
        fl = a["flops_per_token"]
        fl["training_ratio_to_start"] = round(fl["training_flops_per_token"]["with_attention"] / st_tf, 5)
        fl["forward_ratio_to_start"] = round(sum(fl["forward_flops_per_token"].values()) / st_ff, 5)
        fl["forward_ratio_to_teacher"] = round(sum(fl["forward_flops_per_token"].values()) / sum(t_fl.values()), 5)
    est = estimates(arms, base, teacher, t_fl, ctx, seq, root, rnd)
    sp = Path(root) / C.rel(selection_path(rnd))
    old = C.read_json(sp) if sp.is_file() else None
    sel = selection_doc(arms, root, mapping, (((old or {}).get("ffn") or {}).get("start") or {}).get("reuse_identity"),
                        portable_from=old if portable else None, rnd=rnd)
    finals = [a["final"]["num_parameters"] for a in arms.values()]
    doc = {"schema": SCHEMA, f"round{rnd.n}_sha256": C.sha256_file(Path(root) / C.rel(round2_path(rnd))),
           "implementation": "transformers.Qwen3ForCausalLM (teacher, start, width models) and aadistill "
                             "RecurrentDepthForCausalLM (D24's final) on the meta device from the teacher's pinned "
                             "config.json; unique parameters (the tied head once, a shared block once)",
           "teacher": {"num_parameters": teacher["num_parameters"], "geometry": teacher["geometry"],
                       "modules": teacher["modules"], "config_sha256": md["teacher"]["config_sha256"]},
           "start": {**st, "allocation": _by_kind(st["modules"]), "flops_per_token": s_fl,
                     "checkpoint_bytes": checkpoint_bytes(st["num_parameters"], st["trainable_parameters"])},
           "budget": {"controlled": r2["configuration_rule"]["controlled"],
                      "finals": {a["arm"]: a["final"]["num_parameters"] for a in arms.values()},
                      "finals_spread": max(finals) - min(finals),
                      "finals_spread_relative_to_smallest": round((max(finals) - min(finals)) / min(finals), 5),
                      "deleted_from_start": {a["arm"]: a["deletions"]["from_start"] for a in arms.values()}},
           "arms": arms, "estimates": est, "mean_attention_context": ctx, "sequence_length": seq,
           "authorizes": "nothing"}
    return doc, sel, texts


def outputs(root: Path = C.REPO, mapping: Path | None = None, *, portable: bool = False,
            rnd: R.Round = R.ROUND2) -> dict[Path, str]:
    doc, sel, texts = build(root, mapping, portable=portable, rnd=rnd)
    out = {structure_path(rnd): S.render(doc), selection_path(rnd): S.render(sel)}
    for rel, t in texts.items():
        out[C.REPO / rel] = t
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    ap.add_argument("--start-mapping", default=None, help="the start's mapping.json (sha256 pinned in round2.json)")
    ap.add_argument("--portable", action="store_true", help="--check without FAA's score table (the pod's contract)")
    ap.add_argument("--round", type=int, default=2, help="the numbered round (rounds.py; default 2)")
    a = ap.parse_args(argv)
    rnd = R.get(a.round)
    files = outputs(C.REPO, Path(a.start_mapping) if a.start_mapping else None, portable=a.portable, rnd=rnd)
    if a.check:
        bad = [C.rel(p) for p, t in files.items() if not p.is_file() or p.read_text() != t]
        print("REFUSED: not the derivation: " + ", ".join(bad) if bad else f"round {rnd.n}'s structure, selection and "
              "configs are the derivation")
        return 1 if bad else 0
    for p, t in files.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(t)
        print(f"wrote {C.rel(p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
