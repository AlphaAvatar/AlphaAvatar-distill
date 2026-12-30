#!/usr/bin/env python3
"""MOI round 2 (~1B, three arms): the legal structures near the budget, the configuration rule's three arms and every
count, selection and derived resource figure, from the real model implementation ($0, CPU, meta device).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/round2_structure.py \\
        --write [--q8-mapping <FAA Q8 init mapping.json>] | --check

**Counts.** Every count is `transformers.Qwen3ForCausalLM` on the meta device from the teacher's pinned config.json
(SOB1's `structures.instantiate`, as round 1's `structure.py`); a hybrid's final is
`aadistill...recurrent_depth.RecurrentDepthForCausalLM` from the recurrent config written here, unique parameters (the
tied head once, a shared block once). The enumeration counts every row it lists on the real model too.

**The rule** (``round2.json :: configuration_rule``): one query-head count for all arms, by proportional width rounded to
the nearest legal count (the record refuses if the arms' readings differ); width-only on 36 blocks at the FFN nearest
P_teacher / 4; the common final budget P_ref is the width-only arm's real count; each hybrid's block count the nearest
integer to the continuous count at its nominal ratio, its FFN the one whose real final is nearest P_ref. The real
ratio is reported, never adjusted.

**Selections** (``configs/.../round2_selection.json``): FAA's recorded 8-head lists (sha256 = the FAA Q8 init record's);
the FFN by the operator's rule on FAA's full score table, one bitmask per block per arm; the depth U-FL's uniform
selection on the width model's 36 blocks. ``reuse_identity`` checks the table against FAA Q8's recorded kept lists (its
init's mapping.json): the 2:1 width step IS FAA's Q8 width model, so its build can be gated on those bytes.

**Derived, never measured here** (labelled): FLOPs per token as EXECUTED (a recurrent model runs all 36 logical
positions), KV cache, checkpoint bytes (2P / 4P / 4P + 8T), and one L40S's step seconds and peak memory scaled from the
measured single-arm sessions of the same recipe family.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402
from stages.multi_operator_initialization import structure as S  # noqa: E402

SCHEMA = "aadistill.stage1.multi_operator_initialization.round2_structure/v1"
SELECTION_SCHEMA = "aadistill.stage1.multi_operator_initialization.round2_selection/v1"
KEYS = ("width_only_1b", "hybrid_2to1", "hybrid_3to1")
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
FAA_Q8_INIT_RECORD = "logs/stages/stage-1/ffn_attention_allocation/inits/faa_ffn4480_q8/init_record.json"
FAA_SELECTION = "configs/stages/stage-1/ffn_attention_allocation/selection.json"


def round2_path() -> Path:
    return C.CONFIGS / "round2.json"


def structure_path() -> Path:
    return C.PLANS / "round2" / "structure.json"


def selection_path() -> Path:
    return C.CONFIGS / "round2_selection.json"


def config_path(arm: str) -> Path:
    """The arm's model config: the recurrent config of a hybrid, the stock config of the width-only arm."""
    return C.CONFIGS / "round2" / f"config_{arm}.json"


def round2(root: Path = C.REPO) -> dict:
    return C.read_json(Path(root) / C.rel(round2_path()))


# ---- counts --------------------------------------------------------------------------------------------------------

def legal_heads(base: dict) -> list[int]:
    kv, q = int(base["num_key_value_heads"]), int(base["num_attention_heads"])
    return list(range(kv, q + 1, kv))


def block_parts(base: dict) -> dict:
    """One block's parameters split from the real model: ``attention(q) = a0 + a1 q`` (a0: K / V projections, the
    q/k norms and both block norms; a1: one query head's q_proj rows and o_proj columns) and ``ffn(F) = f1 F``; checked
    affine at every legal head count."""
    d = int(base["hidden_size"])
    f1 = 3 * d
    att = {q: S.per_block(base, q, S.ALIGN) - f1 * S.ALIGN for q in legal_heads(base)}
    qs = sorted(att)
    a1 = (att[qs[1]] - att[qs[0]]) // (qs[1] - qs[0])
    a0 = att[qs[0]] - a1 * qs[0]
    if any(att[q] != a0 + a1 * q for q in qs) or S.per_block(base, qs[0], 2 * S.ALIGN) - att[qs[0]] != 2 * f1 * S.ALIGN:
        raise C.MOIError("a block's parameters are not affine in the query heads and the FFN width")
    return {"attention_intercept": a0, "per_query_head": a1, "per_ffn_neuron": f1,
            "attention": {str(q): att[q] for q in qs},
            "teacher_block": S.per_block(base, int(base["num_attention_heads"]), int(base["intermediate_size"]))}


def stock_count(base: dict, q: int, f: int, layers: int) -> int:
    return S.stock(base, {"num_attention_heads": q, "intermediate_size": f, "num_hidden_layers": layers})["num_parameters"]


def ffn_near(target_block: float, att: int, f1: int, teacher_f: int) -> list[int]:
    """The multiples of the alignment next to the continuous FFN width that fills ``target_block``, within 1..F_teacher."""
    f = (target_block - att) / f1
    lo = int(math.floor(f / S.ALIGN)) * S.ALIGN
    return [x for x in (lo, lo + S.ALIGN) if S.ALIGN <= x <= teacher_f]


def width_rows(base: dict, parts: dict, outside: int, target: int) -> list[dict]:
    n, tf = int(base["num_hidden_layers"]), int(base["intermediate_size"])
    rows = []
    for q in legal_heads(base):
        att = parts["attention"][str(q)]
        f_star = ((target - outside) / n - att) / parts["per_ffn_neuron"]
        cands = ffn_near((target - outside) / n, att, parts["per_ffn_neuron"], tf)
        for f in cands:
            p = stock_count(base, q, f, n)
            rows.append({"num_attention_heads": q, "intermediate_size": f, "ffn_continuous": round(f_star, 1),
                         "num_parameters": p, "relative_to_target": round((p - target) / target, 5),
                         "ffn_retained_fraction": round(f / tf, 4),
                         "attention_retained_fraction": round(att / int(parts["attention"][str(base["num_attention_heads"])]), 4),
                         "attention_share_of_block": round(att / (att + parts["per_ffn_neuron"] * f), 4)})
        if not cands:
            rows.append({"num_attention_heads": q, "intermediate_size": None, "ffn_continuous": round(f_star, 1),
                         "feasible": False, "why": f"a block's attention alone ({att:,}) exceeds what the target "
                                                    f"leaves per block ({(target - outside) / n:,.0f})"})
    return rows


def hybrid_rows(base: dict, parts: dict, outside: int, teacher_n: int, p_ref: int, r: float) -> list[dict]:
    """Per legal head count: the continuous block count at the nominal ratio and, at its two neighbouring integers, the
    FFN whose real final is nearest ``p_ref``, with the real ratio."""
    n, tf = int(base["num_hidden_layers"]), int(base["intermediate_size"])
    p_w = (teacher_n + r * p_ref) / (1 + r)
    rows = []
    for q in legal_heads(base):
        att = parts["attention"][str(q)]
        b_star = (p_ref - outside) / ((p_w - outside) / n)
        for b in sorted({math.floor(b_star), math.ceil(b_star)}):
            if not 1 <= b < n:
                continue
            best = None
            for f in ffn_near((p_ref - outside) / b, att, parts["per_ffn_neuron"], tf):
                pf = stock_count(base, q, f, b)
                if best is None or abs(pf - p_ref) < abs(best[1] - p_ref):
                    best = (f, pf)
            if best is None:
                rows.append({"num_attention_heads": q, "blocks": b, "feasible": False})
                continue
            f, pf = best
            pw = stock_count(base, q, f, n)
            rows.append({"num_attention_heads": q, "blocks": b, "blocks_continuous": round(b_star, 3),
                         "intermediate_size": f, "after_width": pw, "after_depth": pf,
                         "final_relative_to_reference": round((pf - p_ref) / p_ref, 5),
                         "ratio": round((teacher_n - pw) / (pw - pf), 4),
                         "attention_share_of_block": round(att / (att + parts["per_ffn_neuron"] * f), 4)})
    return rows


def proportional_heads(base: dict, parts: dict, outside: int, p_width: float) -> dict:
    """Proportional width: the block keeps the fraction rho of its teacher parameters in attention and in FFN alike;
    the continuous head count giving rho of the teacher's attention, then the nearest legal count (ties to fewer)."""
    n = int(base["num_hidden_layers"])
    rho = ((p_width - outside) / n) / parts["teacher_block"]
    att_t = parts["attention"][str(base["num_attention_heads"])]
    q_cont = (rho * att_t - parts["attention_intercept"]) / parts["per_query_head"]
    legal = legal_heads(base)
    q = min(legal, key=lambda x: (abs(x - q_cont), x))
    return {"block_retained_fraction": round(rho, 4), "attention_target": round(rho * att_t),
            "query_heads_continuous": round(q_cont, 3), "query_heads_nearest_legal": q,
            "below_minimum_legal": q_cont < legal[0]}


# ---- one arm -------------------------------------------------------------------------------------------------------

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


def config_text(base: dict, q: int, f: int, layer_to_block: list[int] | None, blocks: int, root: Path) -> str:
    geo = {"num_attention_heads": q, "intermediate_size": f, "blocks": blocks}
    if layer_to_block is None:
        return json.dumps(S.base_config(base, geo, root), indent=2, sort_keys=True) + "\n"
    return S.recurrent_config_text(base, geo, layer_to_block, root)


def kv_cache(base: dict, logical: int) -> dict:
    per = 2 * int(base["num_key_value_heads"]) * int(base["head_dim"]) * 2 * logical
    return {"bytes_per_token_bf16": per, "at_8192_tokens_gib": round(per * 8192 / GIB, 3),
            "at_40960_tokens_gib": round(per * 40960 / GIB, 3),
            "rule": "2 (K and V) x KV heads x head_dim x 2 bytes (bf16) x logical positions: a recurrent model caches "
                    "every logical call (U-FL's engine check), so the cache is the 36-position one"}


def checkpoint_bytes(p: int, t: int) -> dict:
    return {"init_bf16": 2 * p, "final_fp32": 4 * p, "save_point": 4 * p + 8 * t,
            "rule": "derived: 2P / 4P / 4P + 8T (SOB1's structures.py)"}


def arm(base: dict, key: str, q: int, f: int, blocks: int, teacher: dict, p_ref: int, target: int, t_fl: dict,
        ctx: float, root: Path) -> tuple[dict, str]:
    ST = S._st()
    n = int(base["num_hidden_layers"])
    mid = S.stock(base, {"num_attention_heads": q, "intermediate_size": f})
    bad = ST.legality(mid["geometry"], teacher["geometry"], ["FFN", "ATTENTION"])
    if bad:
        raise C.MOIError(f"{key}: the width step is not a structure the operators build: {bad}")
    hybrid = blocks < n
    sch = depth_schedule(n, blocks) if hybrid else None
    text = config_text(base, q, f, sch["layer_to_block"] if hybrid else None, blocks, root)
    if hybrid:
        fm = S.instantiate_recurrent(json.loads(text))
        mods = ST.modules(fm)
        fn = int(sum(mods.values()))
        if fn != stock_count(base, q, f, blocks):
            raise C.MOIError(f"{key}: the recurrent model counts {fn:,}, its blocks as a stock model differ")
    else:
        mods, fn = mid["modules"], mid["num_parameters"]
    t = int(ST.trainable(mods))
    name = f"moi_r2_ffn{f}_q{q}" + (f"_u{blocks}" if hybrid else "")
    fl = S.flops(mid["geometry"], mid["modules"], t_fl, ctx)
    width_del = teacher["num_parameters"] - mid["num_parameters"]
    depth_del = mid["num_parameters"] - fn
    att = sum(v for k, v in mods.items() if k.startswith("attention."))
    ffn = sum(v for k, v in mods.items() if k.startswith("ffn."))
    doc = {"key": key, "arm": name,
           "geometry": {**mid["geometry"], "num_hidden_layers": n, "num_parameter_blocks": blocks,
                        "query_heads_per_kv_group": q // int(base["num_key_value_heads"])},
           "gqa": (f"{q} query heads on {base['num_key_value_heads']} KV heads: {q // int(base['num_key_value_heads'])} "
                   f"per group (legal: a multiple of the KV heads; KV heads and head_dim kept)"),
           "stages": {"teacher": teacher["num_parameters"], "after_width": mid["num_parameters"], "after_depth": fn},
           "deletions": {"width": width_del, "depth": depth_del, "total": width_del + depth_del,
                         "deleted_fraction": round((width_del + depth_del) / teacher["num_parameters"], 5),
                         "width_share": round(width_del / (width_del + depth_del), 4),
                         "ratio_width_to_depth": round(width_del / depth_del, 4) if depth_del else None},
           "final": {"num_parameters": fn, "trainable_parameters": t, "modules": mods,
                     "allocation": {"attention": att, "ffn": ffn, "embedding_tied": mods.get("embedding (tied head)", 0),
                                    "norms": sum(v for k, v in mods.items() if "RMSNorm" in k or k.endswith("_norm")),
                                    "attention_share_of_blocks": round(att / (att + ffn), 4)},
                     "relative_to_reference": round((fn - p_ref) / p_ref, 5),
                     "relative_to_target": round((fn - target) / target, 5),
                     "checkpoint_bytes": checkpoint_bytes(fn, t)},
           "width_model": {"num_parameters": mid["num_parameters"], "modules": mid["modules"],
                           "persisted": not hybrid,
                           "role": ("the arm itself" if not hybrid else
                                    "the untrained width initialization in the build's memory only, never saved")},
           "flops_per_token": {**fl, "executed": f"{n} logical positions of the width model (q {q}, FFN {f})",
                               "inference_forward_per_token": fl["forward_flops_per_token"],
                               "mean_attention_context": ctx},
           "kv_cache": kv_cache(base, n),
           "config": {"path": C.rel(config_path(name)), "sha256": C.sha256_text(text),
                      "kind": "recurrent (RecurrentDepthForCausalLM)" if hybrid else "stock Qwen3"}}
    if hybrid:
        doc["depth"] = sch
    return doc, text


# ---- derived step time and memory -----------------------------------------------------------------------------------

def measured(root: Path = C.REPO) -> dict:
    out = {}
    for k, m in MEASURED.items():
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


def estimates(arms: dict, base: dict, teacher: dict, t_fl: dict, ctx: float, seq: int, root: Path) -> dict:
    """Per arm: step seconds = each measured session's all-in step x the arm / that session training-FLOPs ratio (a
    session without MOS also x Q24's measured MOS factor); expected from Q24 + MOS, bound = the largest of them x 1.15.
    Peak memory = 4P + 12T + the bf16 teacher + the fp32 inputs checkpointed at the 36 logical calls + the measured
    rest of a session (its peak less those terms): expected Q24 + MOS's rest, conservative the largest rest."""
    meas = measured(root)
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
        exp_s, bound_s = pred["q24_mos"], max(pred.values()) * BOUND_FACTOR
        static = (4 * a["final"]["num_parameters"] + 12 * a["final"]["trainable_parameters"]) / GIB
        e_alloc, c_alloc = static + fixed + rest["q24_mos"], static + fixed + max(rest.values())
        out[key] = {"step": {"predicted_all_in_seconds_by_reference": pred,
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

def heads(root: Path = C.REPO) -> tuple[dict, str]:
    sel = C.read_json(Path(root) / FAA_SELECTION)
    q8 = sel["attention"]["arms"]["faa_ffn4480_q8"]
    h = q8["query_heads"]
    got = C.sha256_text(json.dumps(h, sort_keys=True))
    want = C.read_json(Path(root) / FAA_Q8_INIT_RECORD)["attention"]["query_heads_sha256"]
    if got != want:
        raise C.MOIError(f"FAA's 8-head lists hash to {got[:12]}, the FAA Q8 init record's {want[:12]}")
    return q8, got


def reuse_identity(mapping: Path | None, scores, root: Path = C.REPO, recorded: dict | None = None) -> dict:
    """The score table against FAA Q8's recorded kept lists: topk(4,480) per block equals the mapping's FFN neurons and
    its heads equal the selection's. Without a mapping file the recorded result stands only if it named the init
    record's mapping sha256."""
    rec = C.read_json(Path(root) / FAA_Q8_INIT_RECORD)
    want = rec["mapping"]["files_sha256"]["mapping.json"]
    if mapping is None:
        if not recorded or recorded.get("mapping_sha256") != want:
            raise C.MOIError("no FAA Q8 mapping given and no recorded reuse check of it: pass --q8-mapping")
        return recorded
    if C.sha256_file(Path(mapping)) != want:
        raise C.MOIError(f"{mapping} is not FAA Q8's mapping.json {want[:12]}")
    m = C.read_json(Path(mapping))
    f = int(rec["ffn"]["intermediate_size"])
    kept = S.kept_neurons(scores, f)
    q8, _ = heads(root)
    ffn_ok = [b for b in range(len(kept)) if kept[b] != list(m["ffn_neurons"][str(b)])]
    head_ok = [b for b in range(len(kept)) if sorted(q8["query_heads"][str(b)]) != sorted(m["query_heads"][str(b)])]
    if ffn_ok or head_ok:
        raise C.MOIError(f"the score table does not reproduce FAA Q8's kept lists (FFN blocks {ffn_ok}, heads {head_ok})")
    return {"mapping_sha256": want, "mapping_source": rec["relay"]["mapping"]["prefix"] + "/mapping/mapping.json",
            "intermediate_size": f, "blocks_equal": len(kept), "ffn_equal": True, "heads_equal": True,
            "rule": "topk(score, 4,480).indices.sort() on the pinned table equals FAA Q8's recorded FFN neurons in every "
                    "block, and the 8-head lists equal its recorded heads: the table is the one that built FAA Q8, so its "
                    "reuse at 896, 3,712 and 4,480 is the operator's own selection on the same teacher"}


def selection_doc(arms: dict, root: Path, mapping: Path | None, recorded: dict | None) -> dict:
    q8, hsha = heads(root)
    scores = S.ffn_scores(root)
    n = int(scores.shape[1])
    ffn, kept_by = {}, {}
    for key, a in arms.items():
        f = int(a["geometry"]["intermediate_size"])
        kept = S.kept_neurons(scores, f)
        kept_by[key] = kept
        ffn[a["arm"]] = {"intermediate_size": f,
                         "kept_bitmask_hex": {str(b): S.bitmask_hex(k, n) for b, k in enumerate(kept)},
                         "kept_sha256": {str(b): C.sha256_text(json.dumps(k)) for b, k in enumerate(kept)},
                         "kept_sha256_all": C.sha256_text(json.dumps(kept)), "boundary": S.boundary(scores, f)}
    order = sorted(arms, key=lambda k: arms[k]["geometry"]["intermediate_size"])
    nested = all(set(x) <= set(y) for i in range(len(order) - 1)
                 for x, y in zip(kept_by[order[i]], kept_by[order[i + 1]]))
    src = C.source(root)
    return {"schema": SELECTION_SCHEMA, "round2_sha256": C.sha256_file(Path(root) / C.rel(round2_path())),
            "n_root_blocks": int(scores.shape[0]),
            "rule": "every selection on the original teacher; attention FAA's recorded 8-head lists, the FFN the "
                    "operator's rule on FAA's recorded full table, the depth U-FL's uniform selection on the width "
                    "model's 36 blocks; width first, then the kept blocks copied verbatim",
            "attention": {"source": FAA_SELECTION, "source_sha256": C.sha256_file(Path(root) / FAA_SELECTION),
                          "arm": "faa_ffn4480_q8", "num_attention_heads": int(q8["num_attention_heads"]),
                          "per_kv_group": int(q8["per_kv_group"]), "query_heads": q8["query_heads"],
                          "query_heads_sha256": hsha, "equals_faa_q8_init_record": True,
                          "nested_with_the_16_head_selection": bool(q8.get("nested_with_the_16_head_selection")),
                          "same_in_every_arm": True},
            "ffn": {"impl_id": "ffn.activation_importance_v0",
                    "scores": {"path": src["ffn_scores"]["path"], "sha256": src["ffn_scores"]["sha256"],
                               "shape": list(scores.shape), "dtype": "float64"},
                    "rule": "per block topk(score, intermediate_size).indices.sort() (the operator's own)",
                    "teacher_intermediate_size": n, "arms": ffn, "nested_across_arms": nested,
                    "reuse_identity": reuse_identity(mapping, scores, root, recorded)},
            "depth": {a["arm"]: {k: a["depth"][k] for k in ("kept", "kept_1based", "layer_to_block")}
                      for a in arms.values() if "depth" in a},
            "authorizes": "nothing"}


def kept_lists(doc: dict, arm: str) -> list[list[int]]:
    """An arm's FFN kept lists from a selection document, checked against their recorded sha256 (readable on a pod)."""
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


# ---- the document --------------------------------------------------------------------------------------------------

def choose(base: dict, parts: dict, outside: int, teacher_n: int, target: int, r2: dict) -> dict:
    """The configuration rule (module docstring; ``round2.json :: configuration_rule``)."""
    n, tf = int(base["num_hidden_layers"]), int(base["intermediate_size"])
    ratios = r2["budget"]["nominal_ratios"]
    # 1. the common head count: proportional width (each arm's reading, checked equal below) unless the rule fixes one
    fixed = (r2["configuration_rule"].get("query_heads") or {}).get("fixed")
    if fixed is not None and int(fixed) not in legal_heads(base):
        raise C.MOIError(f"configuration_rule.query_heads.fixed {fixed} is not a legal head count {legal_heads(base)}")
    readings = {"width_only_1b": proportional_heads(base, parts, outside, target)}
    q = int(fixed) if fixed is not None else readings["width_only_1b"]["query_heads_nearest_legal"]
    att = parts["attention"][str(q)]
    cands = ffn_near((target - outside) / n, att, parts["per_ffn_neuron"], tf)
    f_w = min(cands, key=lambda f: (abs(stock_count(base, q, f, n) - target), f))
    p_ref = stock_count(base, q, f_w, n)
    out = {"width_only_1b": {"num_attention_heads": q, "intermediate_size": f_w, "blocks": n}}
    for key in ("hybrid_2to1", "hybrid_3to1"):
        r = float(ratios[key])
        p_w = (teacher_n + r * p_ref) / (1 + r)
        readings[key] = proportional_heads(base, parts, outside, p_w)
        qh = q
        b = int(round((p_ref - outside) / ((p_w - outside) / n)))
        fs = ffn_near((p_ref - outside) / b, parts["attention"][str(qh)], parts["per_ffn_neuron"], tf)
        f = min(fs, key=lambda x: (abs(stock_count(base, qh, x, b) - p_ref), x))
        out[key] = {"num_attention_heads": qh, "intermediate_size": f, "blocks": b,
                    "nominal_width_target": round(p_w), "blocks_continuous": round((p_ref - outside) / ((p_w - outside) / n), 3)}
    if fixed is None and len({v["query_heads_nearest_legal"] for v in readings.values()}) != 1:
        raise C.MOIError(f"proportional width gives different head counts per arm ({readings}): the rule's step 1 "
                         "refuses; the maintainer decides")
    return {"p_ref": p_ref, "arms": out, "proportional_heads": readings,
            "query_heads": {"mode": "fixed" if fixed is not None else "proportional", "value": q}}


def build(root: Path = C.REPO, mapping: Path | None = None) -> tuple[dict, dict, dict]:
    ST = S._st()
    r2 = round2(root)
    md = S.mos_design(root)
    base = S.teacher_base(root)
    teacher = S.stock(base, {})
    if teacher["num_parameters"] != int(md["teacher"]["num_parameters"]):
        raise C.MOIError("the teacher does not instantiate to the design's pinned count")
    tn = teacher["num_parameters"]
    target = tn // 4
    if target * 4 != tn:
        raise C.MOIError("the teacher's count is not divisible by 4: the rule's target needs a rounding rule")
    outside = S.outside_blocks(base)
    parts = block_parts(base)
    ch = choose(base, parts, outside, tn, target, r2)
    p_ref = ch["p_ref"]
    seq = int(md["evaluation"]["protocol"]["context"]["tokens"])
    ctx = (seq + 1) / 2
    t_fl = ST.flops_per_token(teacher["geometry"], teacher["modules"], ctx)
    arms, texts = {}, {}
    for key in KEYS:
        c = ch["arms"][key]
        a, text = arm(base, key, c["num_attention_heads"], c["intermediate_size"], c["blocks"], teacher, p_ref, target,
                      t_fl, ctx, root)
        arms[key], texts[a["arm"]] = a, text
    base_fl = arms["width_only_1b"]["flops_per_token"]["training_flops_per_token"]["with_attention"]
    for a in arms.values():
        tf = a["flops_per_token"]["training_flops_per_token"]["with_attention"]
        a["flops_per_token"]["training_ratio_to_width_only"] = round(tf / base_fl, 5)
        a["flops_per_token"]["forward_ratio_to_teacher"] = round(
            sum(a["flops_per_token"]["forward_flops_per_token"].values()) / sum(t_fl.values()), 5)
    est = estimates(arms, base, teacher, t_fl, ctx, seq, root)
    old = C.read_json(Path(root) / C.rel(structure_path())) if (Path(root) / C.rel(structure_path())).is_file() else {}
    sel = selection_doc(arms, root, mapping, (((C.read_json(Path(root) / C.rel(selection_path())) if (
        Path(root) / C.rel(selection_path())).is_file() else {}).get("ffn") or {}).get("reuse_identity")))
    del old
    finals = [a["final"]["num_parameters"] for a in arms.values()]
    doc = {"schema": SCHEMA, "round2_sha256": C.sha256_file(Path(root) / C.rel(round2_path())),
           "implementation": "transformers.Qwen3ForCausalLM (teacher, width models, every enumerated row) and aadistill "
                             "RecurrentDepthForCausalLM (hybrid finals) on the meta device from the teacher's pinned "
                             "config.json; unique parameters (the tied head once, a shared block once)",
           "teacher": {"num_parameters": tn, "geometry": teacher["geometry"], "modules": teacher["modules"],
                       "config_sha256": md["teacher"]["config_sha256"]},
           "budget": {"target": target, "target_rule": r2["budget"]["target_rule"], "reference": p_ref,
                      "reference_rule": "the width-only arm's real count (configuration_rule step 3)",
                      "reference_relative_to_target": round((p_ref - target) / target, 5),
                      "outside_blocks": outside, "block_parts": parts,
                      "finals_spread": max(finals) - min(finals),
                      "finals_spread_relative": round((max(finals) - min(finals)) / p_ref, 5)},
           "rule": {"id": r2["configuration_rule"]["id"], "chosen": ch["arms"], "query_heads": ch["query_heads"],
                    "proportional_heads": ch["proportional_heads"]},
           "enumeration": {"width_only": width_rows(base, parts, outside, target),
                           "hybrid_2to1": hybrid_rows(base, parts, outside, tn, p_ref, 2.0),
                           "hybrid_3to1": hybrid_rows(base, parts, outside, tn, p_ref, 3.0),
                           "reading": "every legal head count near the budget, counted on the real model: width-only "
                                      "reaches ~1B only at 8 or 16 query heads (16 heads leave an FFN of 128-256 of "
                                      "9,728 neurons); a hybrid's row is its nearest-integer block counts at that head "
                                      "count with the FFN whose final is nearest P_ref"},
           "arms": arms, "estimates": est, "mean_attention_context": ctx, "sequence_length": seq,
           "authorizes": "nothing"}
    return doc, sel, texts


def outputs(root: Path = C.REPO, mapping: Path | None = None) -> dict[Path, str]:
    doc, sel, texts = build(root, mapping)
    out = {structure_path(): S.render(doc), selection_path(): S.render(sel)}
    for name, t in texts.items():
        out[config_path(name)] = t
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    ap.add_argument("--q8-mapping", default=None, help="FAA Q8 init's mapping.json (sha256 pinned in its init record)")
    a = ap.parse_args(argv)
    files = outputs(C.REPO, Path(a.q8_mapping) if a.q8_mapping else None)
    if a.check:
        bad = [C.rel(p) for p, t in files.items() if not p.is_file() or p.read_text() != t]
        print("REFUSED: not the derivation: " + ", ".join(bad) if bad else "round 2's structure, selection and configs "
              "are the derivation")
        return 1 if bad else 0
    for p, t in files.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(t)
        print(f"wrote {C.rel(p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
