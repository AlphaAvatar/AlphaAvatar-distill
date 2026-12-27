#!/usr/bin/env python3
"""MOI's structures from the real model implementation ($0, CPU): the hybrid by the round's one rule, the comparator,
the three stages' parameter counts and each step's deletion, the depth schedule, the width selection, the recurrent
config, the derived compute / memory estimates and round 2's structural feasibility.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/multi_operator_initialization/structure.py --write | --check

**Counts.** The teacher, the comparator (FAA's Q24) and the hybrid's ~3B intermediate are `transformers.
Qwen3ForCausalLM` on the meta device from the teacher's pinned config.json (SOB1's `structures.instantiate`); the
hybrid's final is `aadistill...recurrent_depth.RecurrentDepthForCausalLM` on the meta device from the recurrent config
written here. ``parameters()`` yields each tensor once: the tied head once, a shared block once however many logical
layers execute it.

**The rule** (``round.json :: structure_rule``): attention is the comparator's own 24-head selection; the block count
B = round(B*) splits the comparator's total deletion equally between the two steps; the FFN width is the multiple of
128 whose real final count is closest to the comparator's at that B. One configuration, derived, not searched.

**The selection** (``configs/.../selection.json``): the attention heads are FAA's recorded Q24 lists byte for byte
(their sha256 is the Q24 init record's); the FFN neurons are the operator's own rule (`ffn.activation_importance_v0`:
per block ``topk(score, F).indices.sort()``) on FAA's full score table of the original teacher (sha256 pinned in
``round.json``), stored as one bitmask per block over the teacher's 9,728 neurons with the sha256 of each sorted list;
the depth selection is U-FL's (`depth_selection.uniform_endpoint_kept`), the schedule the previous-kept fill
(`layer_merge.spans_from_kept_blocks` -> `recurrent_depth.schedule_from_spans`).

**Derived, never measured here** (labelled in the output): checkpoint bytes (SOB1's 2P / 4P / 4P + 8T); FLOPs per
token as EXECUTED (a recurrent model executes all 36 logical layers, so its compute is the 36-layer width model's);
one L40S's step seconds and peak memory, scaled from two MEASURED single-arm sessions of the same recipe -- Q24 + MOS
(``mos_train_20261226_185111``) and U-FL seed 2 (``v3_mse_ufl_train_s20260801_20261221_060914``, the full-width
36-logical recurrent model). The prep session's engineering steps measure them on the real init.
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

SCHEMA = "aadistill.stage1.multi_operator_initialization.structure/v1"
SELECTION_SCHEMA = "aadistill.stage1.multi_operator_initialization.selection/v1"
GIB = 2 ** 30
ALIGN = 128
STEP_BOUND_FACTOR = 1.15
#: the measured single-arm sessions the estimates scale from (only their figures are read)
MEASURED = {"q24_mos": "logs/stages/stage-1/module_output_supervision/runs/mos_train_20261226_185111/evidence/units.json",
            "ufl_s2": ("logs/stages/stage-1/depth_recurrence/runs/v3_mse_ufl_train_s20260801_20261221_060914/evidence/"
                       "units.json")}


def _st():
    from stages.single_operator_budget import structures as ST
    return ST


def mos_design(root: Path = C.REPO) -> dict:
    return C.read_json(C.source_path("design", root))


def teacher_base(root: Path = C.REPO) -> dict:
    """The teacher's config.json from its pinned local snapshot (refused unless its sha256 is the design's pin)."""
    return _st().teacher_config(mos_design(root))


def instantiate_recurrent(cfg: dict):
    import torch
    from aadistill.initialization.adapters import recurrent_depth as RD
    with torch.device("meta"):
        return RD.RecurrentDepthForCausalLM(RD.RecurrentDepthConfig(**{k: v for k, v in cfg.items()
                                                                        if k != "model_type"}))


def stock(base: dict, over: dict) -> dict:
    """A stock Qwen3 structure's counts on the meta device."""
    ST = _st()
    m = ST.instantiate(base, over)
    mods = ST.modules(m)
    return {"geometry": ST.geometry({**base, **over}), "num_parameters": int(sum(mods.values())), "modules": mods,
            "trainable_parameters": int(ST.trainable(mods))}


def per_block(base: dict, heads: int, ffn: int) -> int:
    """One decoder block's parameters at ``heads`` query heads and FFN width ``ffn`` (the real model: two stock models
    one block apart)."""
    a = stock(base, {"num_hidden_layers": 2, "num_attention_heads": heads, "intermediate_size": ffn})
    b = stock(base, {"num_hidden_layers": 1, "num_attention_heads": heads, "intermediate_size": ffn})
    return a["num_parameters"] - b["num_parameters"]


def outside_blocks(base: dict) -> int:
    """Everything not in a decoder block (the tied embedding / head and the final norm), from the real model."""
    one = stock(base, {"num_hidden_layers": 1})
    return one["num_parameters"] - per_block(base, int(base["num_attention_heads"]), int(base["intermediate_size"]))


# ---- the rule -----------------------------------------------------------------------------------------------------

def derive_geometry(base: dict, comparator: int, heads: int, n_layers: int) -> dict:
    """The round's rule (module docstring): B from the equal split of the comparator's total deletion, then the FFN
    width whose real final count at B is closest to the comparator's. Returns every intermediate quantity."""
    teacher_n = stock(base, {})["num_parameters"]
    l_teacher = per_block(base, int(base["num_attention_heads"]), int(base["intermediate_size"]))
    d_total = teacher_n - comparator
    l_star = l_teacher - d_total / (2 * n_layers)
    b_star = n_layers - (d_total / 2) / l_star
    blocks = int(round(b_star))
    outside = outside_blocks(base)
    l_attn = per_block(base, heads, ALIGN) - ALIGN * 3 * int(base["hidden_size"])   #: the block without its FFN
    f_star = ((comparator - outside) / blocks - l_attn) / (3 * int(base["hidden_size"]))
    lo, hi = int(f_star // ALIGN) * ALIGN, int(f_star // ALIGN + 1) * ALIGN
    cands = []
    for f in (lo, hi):
        if 0 < f <= int(base["intermediate_size"]):
            n = outside + blocks * per_block(base, heads, f)
            cands.append({"intermediate_size": f, "final_parameters": n, "difference_from_comparator": n - comparator})
    best = min(cands, key=lambda c: (abs(c["difference_from_comparator"]), c["intermediate_size"]))
    return {"teacher_parameters": teacher_n, "teacher_block_parameters": l_teacher,
            "comparator_parameters": comparator, "total_deletion": d_total,
            "equal_split_block_parameters": round(l_star, 3), "equal_split_blocks": round(b_star, 4),
            "blocks": blocks, "ffn_continuous": round(f_star, 3), "ffn_candidates": cands,
            "intermediate_size": best["intermediate_size"], "num_attention_heads": heads}


# ---- the selection ------------------------------------------------------------------------------------------------

def ffn_scores(root: Path = C.REPO):
    import torch
    from safetensors.torch import load_file
    p = C.ffn_scores_path(root)
    want = C.source(root)["ffn_scores"]["sha256"]
    if not p.is_file() or C.sha256_file(p) != want:
        raise C.MOIError(f"{p} is not FAA's FFN score table {want[:12]} (round.json :: source.ffn_scores)")
    t = load_file(str(p))["ffn_neuron_scores"]
    if t.dtype != torch.float64:
        raise C.MOIError(f"the score table is {t.dtype}, not float64")
    return t


def kept_neurons(scores, keep: int) -> list[list[int]]:
    """The operator's rule on the table: per block ``topk(score, keep).indices.sort()`` (`ffn.activation_importance_v0`,
    `build_driver.kept_from_scores` in FAA)."""
    import torch
    return [torch.topk(scores[b], int(keep)).indices.sort().values.tolist() for b in range(scores.shape[0])]


def bitmask_hex(kept: list[int], n: int) -> str:
    bits = bytearray((n + 7) // 8)
    for i in kept:
        bits[i // 8] |= 1 << (i % 8)
    return bits.hex()


def from_bitmask(h: str, n: int) -> list[int]:
    b = bytes.fromhex(h)
    return [i for i in range(n) if b[i // 8] >> (i % 8) & 1]


def boundary(scores, keep: int) -> dict:
    """Per block the relative gap between the last kept and the first dropped score, and exact ties at the boundary."""
    import torch
    srt = torch.sort(scores, dim=1, descending=True).values
    gap = (srt[:, keep - 1] - srt[:, keep]) / srt[:, keep - 1]
    ties = int((srt[:, keep - 1] == srt[:, keep]).sum())
    i = int(gap.argmin())
    return {"smallest_relative_gap": float(gap.min()), "at_block": i, "exact_ties": ties,
            "rule": "the table is float64 and the selection is read from it, never re-measured: a gap this small "
                    "cannot flip without new statistics (none are taken)"}


def selection_doc(root: Path, geo: dict, kept_layers: list[int]) -> dict:
    sel = C.read_json(C.source_path("faa_selection", root))
    q24 = sel["attention"]["arms"]["faa_ffn3200_q24"]
    heads = q24["query_heads"]
    want = C.read_json(C.source_path("q24_init_record", root))["attention"]["query_heads_sha256"]
    got = C.sha256_text(json.dumps(heads, sort_keys=True))
    if got != want or int(q24["num_attention_heads"]) != int(geo["num_attention_heads"]):
        raise C.MOIError(f"FAA's Q24 head lists hash to {got[:12]}, the Q24 init record's {want[:12]}")
    scores = ffn_scores(root)
    n = int(scores.shape[1])
    f = int(geo["intermediate_size"])
    kept = kept_neurons(scores, f)
    q24_kept = kept_neurons(scores, int(sel["ffn"]["targets"]["faa_ffn3200_q24"]))
    nested = all(set(a) <= set(b) for a, b in zip(q24_kept, kept))
    if not nested:
        raise C.MOIError("Q24's 3,200 neurons are not inside the hybrid's kept set in every block")
    return {"schema": SELECTION_SCHEMA, "round_sha256": C.sha256_file(Path(root) / C.rel(C.ROUND)),
            "n_root_blocks": int(scores.shape[0]),
            "rule": "every selection on the original teacher (teacher-parent semantics), never on a depth-compressed "
                    "model; attention is Q24's recorded lists, the FFN the operator's rule on FAA's recorded table, "
                    "the depth U-FL's uniform selection; materialized width first (FFN + heads on all 36 blocks: the "
                    "~3B intermediate), then the kept blocks copied verbatim",
            "attention": {"source": C.source(root)["faa_selection"],
                          "source_sha256": C.sha256_file(C.source_path("faa_selection", root)),
                          "arm": "faa_ffn3200_q24", "num_attention_heads": int(q24["num_attention_heads"]),
                          "per_kv_group": int(q24["per_kv_group"]), "query_heads": heads,
                          "query_heads_sha256": got, "equals_q24_init_record": True},
            "ffn": {"impl_id": sel["ffn"]["impl_id"], "profile_id": sel["ffn"]["profile_id"],
                    "config_hash": sel["ffn"]["config_hash"], "impl_signature_hash": sel["ffn"]["impl_signature_hash"],
                    "scores": {"path": C.source(root)["ffn_scores"]["path"],
                               "sha256": C.source(root)["ffn_scores"]["sha256"],
                               "shape": list(scores.shape), "dtype": "float64"},
                    "rule": "per block topk(score, intermediate_size).indices.sort() (the operator's own)",
                    "intermediate_size": f, "teacher_intermediate_size": n,
                    "kept_bitmask_hex": {str(b): bitmask_hex(k, n) for b, k in enumerate(kept)},
                    "kept_sha256": {str(b): C.sha256_text(json.dumps(k)) for b, k in enumerate(kept)},
                    "kept_sha256_all": C.sha256_text(json.dumps(kept)),
                    "contains_q24_3200": nested, "boundary": boundary(scores, f),
                    "q24": {"intermediate_size": len(q24_kept[0]),
                            "rule": "Q24's own kept neurons by the same rule on the same table (FAA's build record: the "
                                    "table reproduces every kept set of that build); the build's gate compares the "
                                    "hybrid's FFN at these neurons with the Q24 init's bytes",
                            "kept_bitmask_hex": {str(b): bitmask_hex(k, n) for b, k in enumerate(q24_kept)},
                            "kept_sha256_all": C.sha256_text(json.dumps(q24_kept))},
                    "reused_not_measured": "FAA's build measured the table once on the teacher "
                                           "(faa_build_20261223_160231); the same teacher, operator, profile and config "
                                           "hash, so it is reused and no statistics pass runs"},
            "depth": {"impl": "aadistill.initialization.planning.depth_selection.uniform_endpoint_kept",
                      "n_layers": 36, "keep": len(kept_layers), "kept": kept_layers,
                      "kept_1based": [k + 1 for k in kept_layers],
                      "fill": "previous kept block (layer_merge.spans_from_kept_blocks)"},
            "authorizes": "nothing"}


def kept_lists(doc: dict, which: str = "hybrid") -> list[list[int]]:
    """The FFN kept lists of a selection document (the hybrid's, or ``q24``: Q24's own), checked against their
    recorded sha256."""
    f = doc["ffn"]
    n = int(f["teacher_intermediate_size"])
    src = f if which == "hybrid" else f["q24"]
    out = []
    for b in range(int(doc["n_root_blocks"])):
        k = from_bitmask(src["kept_bitmask_hex"][str(b)], n)
        if len(k) != int(src["intermediate_size"]) or (
                which == "hybrid" and C.sha256_text(json.dumps(k)) != f["kept_sha256"][str(b)]):
            raise C.MOIError(f"block {b}: the selection's {which} FFN bitmask is not its recorded list")
        out.append(k)
    if C.sha256_text(json.dumps(out)) != src["kept_sha256_all"]:
        raise C.MOIError(f"the selection's {which} FFN lists are not the recorded ones")
    return out


# ---- the recurrent config ------------------------------------------------------------------------------------------

#: a child of this teacher as the training environment SAVES it (transformers 5.13.1): R's 16-block init config, the
#: base U-FL's recurrent config was derived from; its field set and every non-geometry value are the hybrid's
SAVED_CHILD = "configs/stages/stage-1/depth_recurrence/base_config_real.json"
GEOMETRY_FIELDS = ("num_attention_heads", "intermediate_size", "num_hidden_layers", "layer_types")
#: what a saved child sets apart from the teacher's own config (the builds save with the cache off)
SAVE_FIELDS = ("use_cache", "architectures", "transformers_version")


def base_config(base: dict, geo: dict, root: Path = C.REPO) -> dict:
    """The ~2B blocks as a stock Qwen3 config in the saved form (`SAVED_CHILD`'s fields): the teacher's normalized
    config (`Qwen3Config`) with the hybrid's heads, FFN width, block count and layer types; refused unless every
    other field equals the saved child's (the same teacher, the same environment)."""
    from transformers import Qwen3Config
    ref = C.read_json(Path(root) / SAVED_CHILD)
    norm = Qwen3Config(**{k: v for k, v in base.items()
                          if k not in ("architectures", "model_type", "transformers_version")}).to_dict()
    n = int(geo["blocks"])
    cfg = {k: (ref[k] if k in SAVE_FIELDS else norm.get(k)) for k in ref}
    bad = [k for k in ref if k not in GEOMETRY_FIELDS + SAVE_FIELDS and cfg[k] != ref[k]]
    if bad:
        raise C.MOIError(f"the teacher's normalized config differs from the saved child {SAVED_CHILD} in {bad}")
    cfg.update(num_attention_heads=int(geo["num_attention_heads"]), intermediate_size=int(geo["intermediate_size"]),
               num_hidden_layers=n, layer_types=list(norm["layer_types"])[:n])
    return cfg


def recurrent_config_text(base: dict, geo: dict, layer_to_block: list[int], root: Path = C.REPO) -> str:
    """Two-space JSON + newline (V3-MSE-R's and the FL arms' format) of `recurrent_config_from` over `base_config`."""
    from aadistill.initialization.adapters.recurrent_depth import recurrent_config_from
    return json.dumps(recurrent_config_from(base_config(base, geo, root), layer_to_block), indent=2,
                      sort_keys=True) + "\n"


# ---- derived compute and memory ----------------------------------------------------------------------------------

def measured(root: Path = C.REPO) -> dict:
    out = {}
    for k, rel in MEASURED.items():
        units = C.read_json(Path(root) / rel)["units"]
        (name, u), = units.items()
        probes = (u.get("memory") or {}).get("probes") or []
        tel = u["telemetry"]
        out[k] = {"unit": name, "source": rel, "all_in_seconds_per_step": round(float(u["train_seconds"]) / 9701, 4),
                  "median_seconds_per_step": tel["median_seconds_per_step"],
                  "peak_allocated_gib": max(float(tel["peak_gpu_mem_gb"]),
                                            *(float(p["peak_allocated_gib"]) for p in probes)),
                  "peak_reserved_gib": max(float(tel["peak_gpu_mem_reserved_gb"]),
                                           *(float(p["peak_reserved_gib"]) for p in probes)),
                  "least_device_free_gib": min(float(p["min_device_free_gib"]) for p in probes),
                  "device_total_gib": max(float(p["device_total_gib"]) for p in probes)}
    return out


def flops(geo_exec: dict, mods_exec: dict, teacher: dict, ctx: float) -> dict:
    ST = _st()
    fl = ST.flops_per_token(geo_exec, mods_exec, ctx)
    return {"forward_flops_per_token": fl, "training_flops_per_token": ST.training_flops_per_token(fl, teacher)}


def estimates(h: dict, q: dict, u: dict, meas: dict, teacher_n: int, seq: int) -> dict:
    """One L40S's step seconds and peak memory for the hybrid, derived from the two measured sessions (module
    docstring). Step: Q24 + MOS's all-in seconds x the hybrid / Q24 training-FLOPs ratio (expected); cross-checked on
    U-FL; bound = the larger of that and U-FL's measured all-in step x the hybrid / U-FL FLOPs ratio, x 1.15. Memory:
    fp32 parameters 4P, gradients and AdamW moments 12T, the bf16 teacher 2 P_teacher, the fp32 inputs checkpointed at
    each of the 36 logical calls (4 x 36 x d x sequence length), and the measured rest interpolated by FFN width
    between Q24 + MOS (3,200) and U-FL (9,728); conservative = the larger of Q24's rest x the FFN ratio and U-FL's."""
    tf = lambda x: x["training_flops_per_token"]["with_attention"]  # noqa: E731
    r_q, r_u = tf(h) / tf(q), tf(h) / tf(u)
    mq, mu = meas["q24_mos"], meas["ufl_s2"]
    exp_s = mq["all_in_seconds_per_step"] * r_q
    ufl_pred = mq["all_in_seconds_per_step"] * tf(u) / tf(q)
    bound_s = max(exp_s, mu["all_in_seconds_per_step"] * r_u) * STEP_BOUND_FACTOR

    def static(x):
        return (4 * x["num_parameters"] + 12 * x["trainable_parameters"]) / GIB
    fixed = (2 * teacher_n + 4 * 36 * h["geometry"]["hidden_size"] * seq) / GIB
    rest_q = mq["peak_allocated_gib"] - static(q) - fixed
    rest_u = mu["peak_allocated_gib"] - static(u) - fixed
    fq, fu, fh = 3200, 9728, int(h["geometry"]["intermediate_size"])
    rest_h = rest_q + (rest_u - rest_q) * (fh - fq) / (fu - fq)
    rest_c = max(rest_q * fh / fq, rest_u)
    over = max(mq["peak_reserved_gib"] - mq["peak_allocated_gib"], mu["peak_reserved_gib"] - mu["peak_allocated_gib"])
    total = mq["device_total_gib"]
    e_alloc, c_alloc = static(h) + fixed + rest_h, static(h) + fixed + rest_c
    return {"step": {"training_flops_ratio_to_q24_mos": round(r_q, 5), "training_flops_ratio_to_ufl": round(r_u, 5),
                     "expected_all_in_seconds": round(exp_s, 4), "bound_all_in_seconds": round(bound_s, 4),
                     "cross_check_ufl": {"predicted_from_q24_by_flops": round(ufl_pred, 4),
                                         "measured": mu["all_in_seconds_per_step"],
                                         "reading": "the FLOPs scaling over-predicts the measured recurrent model"
                                                    if ufl_pred > mu["all_in_seconds_per_step"] else
                                                    "the FLOPs scaling under-predicts the measured recurrent model"},
                     "rule": "DERIVED: Q24 + MOS measured all-in x the training-FLOPs ratio (expected); bound = the "
                             f"larger of that and U-FL's measured all-in x its ratio, x {STEP_BOUND_FACTOR}; measured on "
                             "the real init by the prep session's engineering steps"},
            "memory": {"static_gib": round(static(h), 3), "teacher_and_checkpointed_inputs_gib": round(fixed, 3),
                       "rest_q24_mos_gib": round(rest_q, 3), "rest_ufl_gib": round(rest_u, 3),
                       "rest_expected_gib": round(rest_h, 3), "rest_conservative_gib": round(rest_c, 3),
                       "expected_peak_allocated_gib": round(e_alloc, 2),
                       "conservative_peak_allocated_gib": round(c_alloc, 2),
                       "reserved_overhead_gib": round(over, 3),
                       "expected_margin_reserved_gib": round(total - e_alloc - over, 2),
                       "conservative_margin_reserved_gib": round(total - c_alloc - over, 2),
                       "device_total_gib": total,
                       "rule": "DERIVED from two measured single-arm L40S sessions, not measured at this structure; the "
                               "prep session's engineering steps measure it on the built init (typical and worst-case "
                               "KD rows); an out-of-memory error follows the design's training.memory.on_oom"}}


# ---- round 2 ------------------------------------------------------------------------------------------------------

def round_2(base: dict, min_heads: int, target: int = 1_000_000_000) -> dict:
    """The legal sizes near ~1B for both registered routes (no configuration chosen), at query-head counts of at least
    ``min_heads`` (multiples of the 8 KV heads): the width-only route on the teacher's 36 blocks with the FFN multiples
    of 128 around the target (and, where none reaches it, the smallest legal count), and the hybrid route from a ~2B
    width structure with those heads through U-FL at the block counts around the target."""
    outside = outside_blocks(base)
    n_layers = int(base["num_hidden_layers"])
    n_kv, n_q = int(base["num_key_value_heads"]), int(base["num_attention_heads"])
    heads = [q for q in range(n_kv, n_q + 1, n_kv) if q >= int(min_heads)]
    per = (target - outside) / n_layers
    teacher_n = stock(base, {})["num_parameters"]
    width = {}
    for q in heads:
        attn = per_block(base, q, ALIGN) - ALIGN * 3 * int(base["hidden_size"])
        f_star = (per - attn) / (3 * int(base["hidden_size"]))
        rows = []
        if f_star >= ALIGN:
            for f in sorted({int(f_star // ALIGN) * ALIGN, int(f_star // ALIGN + 1) * ALIGN}):
                rows.append({"intermediate_size": f,
                             "num_parameters": stock(base, {"num_attention_heads": q, "intermediate_size": f})[
                                 "num_parameters"]})
        smallest = stock(base, {"num_attention_heads": q, "intermediate_size": ALIGN})["num_parameters"]
        width[str(q)] = {"block_without_ffn": attn, "per_block_at_target": round(per, 1),
                         "ffn_continuous": round(f_star, 1), "reaches_target": bool(rows), "near_target": rows,
                         "smallest_legal": {"intermediate_size": ALIGN, "num_parameters": smallest},
                         "why_not": None if rows else
                         (f"at {q} query heads a block's attention and norms alone are {attn:,} parameters, above the "
                          f"{per:,.0f} per block that ~1B leaves after the embedding; the smallest legal width-only "
                          f"structure (FFN {ALIGN}) is {smallest:,}")}
    hybrid = {}
    for q in heads:
        attn = per_block(base, q, ALIGN) - ALIGN * 3 * int(base["hidden_size"])
        f2 = ((2_000_000_000 - outside) / n_layers - attn) / (3 * int(base["hidden_size"]))
        fs = [f for f in sorted({int(f2 // ALIGN) * ALIGN, int(f2 // ALIGN + 1) * ALIGN}) if 0 < f <= int(
            base["intermediate_size"])]
        for f in fs:
            mid = stock(base, {"num_attention_heads": q, "intermediate_size": f})["num_parameters"]
            blk = per_block(base, q, f)
            b_star = (target - outside) / blk
            hybrid[f"q{q}_ffn{f}"] = {
                "intermediate_parameters": mid, "block_parameters": blk, "blocks_continuous": round(b_star, 3),
                "existing_init": "faa_ffn3200_q24 (its untrained init 1d37d5f9... exists)" if (q, f) == (24, 3200)
                else None,
                "near_target": [{"blocks": b, "final_parameters": outside + b * blk, "width_deletion": teacher_n - mid,
                                 "depth_deletion": (n_layers - b) * blk} for b in (int(b_star), int(b_star) + 1)]}
    return {"target_parameters": target, "outside_blocks": outside, "query_heads_considered": heads,
            "width_only": width, "hybrid": hybrid,
            "reading": "structural feasibility only, at the maintainer's minimum of 24 query heads: which sizes exist "
                       "near ~1B under the existing operators (KV heads and head_dim preserved, the residual width "
                       "the teacher's). The round-2 configurations -- and, where the width-only route cannot reach "
                       "~1B at 36 blocks, how its budget or operators are to be read -- are decided in round 2's own "
                       "preparation after round 1's review, not here"}


# ---- the document -------------------------------------------------------------------------------------------------

def selection_problems(sel: dict) -> list[str]:
    """A selection document's own consistency, readable without the score table (a pod has none): both FFN list sets
    decode to their recorded sha256, the hybrid's width is the structure's, Q24's neurons lie inside the hybrid's in
    every block, and the heads hash to the Q24 init record's."""
    bad = []
    try:
        hy, q = kept_lists(sel), kept_lists(sel, "q24")
    except C.MOIError as exc:
        return [str(exc)]
    if not all(set(b) <= set(a) for a, b in zip(hy, q)):
        bad.append("Q24's neurons are not inside the hybrid's kept set in every block")
    if C.sha256_text(json.dumps(sel["attention"]["query_heads"], sort_keys=True)) != sel["attention"]["query_heads_sha256"]:
        bad.append("the query heads are not their recorded sha256")
    return bad


def build(root: Path = C.REPO, *, with_selection: bool = True) -> tuple[dict, dict | None, str]:
    from aadistill.initialization.adapters.recurrent_depth import block_calls, schedule_from_spans
    from aadistill.initialization.planning.depth_selection import uniform_endpoint_kept
    from aadistill.initialization.planning.layer_merge import spans_from_kept_blocks
    ST = _st()
    r = C.round_doc(root)
    md = mos_design(root)
    base = teacher_base(root)
    teacher = stock(base, {})
    if teacher["num_parameters"] != int(md["teacher"]["num_parameters"]):
        raise C.MOIError(f"the teacher instantiates to {teacher['num_parameters']:,}, the design pins "
                         f"{md['teacher']['num_parameters']:,}")
    q_geo = {"num_attention_heads": 24, "intermediate_size": 3200}
    if int(q_geo["num_attention_heads"]) < int(r["query_heads"]["minimum"]):
        raise C.MOIError("the hybrid's attention keeps fewer query heads than round.json :: query_heads.minimum")
    q24 = stock(base, q_geo)
    faa = C.read_json(Path(root) / "logs/stages/stage-1/ffn_attention_allocation/plans/structures.json")
    if q24["num_parameters"] != faa["arms"]["faa_ffn3200_q24"]["num_parameters"]:
        raise C.MOIError("Q24 does not instantiate to FAA's recorded structure")
    n_layers = int(base["num_hidden_layers"])
    geo = derive_geometry(base, q24["num_parameters"], int(q_geo["num_attention_heads"]), n_layers)
    name = f"moi_ffn{geo['intermediate_size']}_q{geo['num_attention_heads']}_u{geo['blocks']}"
    if name != r["arms"]["hybrid"]["name"]:
        raise C.MOIError(f"the rule gives {name}, round.json names {r['arms']['hybrid']['name']}")
    mid = stock(base, {"num_attention_heads": geo["num_attention_heads"], "intermediate_size": geo["intermediate_size"]})
    bad = ST.legality(mid["geometry"], teacher["geometry"], ["FFN", "ATTENTION"])
    if bad:
        raise C.MOIError(f"the width step is not a structure the operators build: {bad}")
    kept = uniform_endpoint_kept(n_layers, geo["blocks"])
    spans = spans_from_kept_blocks(n_layers, kept)
    sch = schedule_from_spans(spans)
    text = recurrent_config_text(base, geo, sch["layer_to_block"], root)
    final_m = instantiate_recurrent(json.loads(text))
    final_mods = ST.modules(final_m)
    final_n = int(sum(final_mods.values()))
    stock_blocks = stock(base, {"num_attention_heads": geo["num_attention_heads"],
                                "intermediate_size": geo["intermediate_size"], "num_hidden_layers": geo["blocks"]})
    if final_n != stock_blocks["num_parameters"]:
        raise C.MOIError(f"the recurrent model counts {final_n:,}, its blocks as a stock model {stock_blocks['num_parameters']:,}")
    final = {"geometry": {**mid["geometry"], "num_hidden_layers": n_layers, "num_parameter_blocks": geo["blocks"]},
             "num_parameters": final_n, "modules": final_mods, "trainable_parameters": int(ST.trainable(final_mods))}
    seq = int(md["evaluation"]["protocol"]["context"]["tokens"])
    ctx = (seq + 1) / 2
    t_fl = ST.flops_per_token(teacher["geometry"], teacher["modules"], ctx)
    for x, g, mods in ((q24, q24["geometry"], q24["modules"]), (mid, mid["geometry"], mid["modules"])):
        x.update(flops(g, mods, t_fl, ctx))
    final.update(flops(mid["geometry"], mid["modules"], t_fl, ctx))
    final["flops_note"] = ("EXECUTED compute: the recurrent model runs all 36 logical layers, so its FLOPs per token are "
                           "the 36-layer width model's (the ~3B intermediate's), not its 22 blocks'")
    ufl = stock(base, {"num_hidden_layers": 16})
    ufl_exec = flops(teacher["geometry"], teacher["modules"], t_fl, ctx)
    ufl.update(ufl_exec)
    meas = measured(root)
    calls = block_calls(sch["layer_to_block"])
    width_del = teacher["num_parameters"] - mid["num_parameters"]
    depth_del = mid["num_parameters"] - final_n
    doc = {"schema": SCHEMA, "round_sha256": C.sha256_file(Path(root) / C.rel(C.ROUND)),
           "implementation": "transformers.Qwen3ForCausalLM (teacher, comparator, intermediate) and aadistill "
                             "RecurrentDepthForCausalLM (final) on the meta device from the teacher's pinned config.json; "
                             "unique parameters (the tied head once, a shared block once)",
           "teacher": {"num_parameters": teacher["num_parameters"], "geometry": teacher["geometry"],
                       "modules": teacher["modules"], "config_sha256": md["teacher"]["config_sha256"]},
           "rule": {**geo, "id": r["structure_rule"]["id"]},
           "hybrid": {"arm": name,
                      "stages": {"teacher": teacher["num_parameters"], "after_width": mid["num_parameters"],
                                 "after_depth": final_n},
                      "deletions": {"width": width_del, "depth": depth_del, "total": width_del + depth_del,
                                    "width_share": round(width_del / (width_del + depth_del), 4)},
                      "versus_comparator": {"comparator": "faa_ffn3200_q24 (Q24 + MOS seed 20260726's structure)",
                                            "comparator_parameters": q24["num_parameters"],
                                            "difference": final_n - q24["num_parameters"],
                                            "relative": round((final_n - q24["num_parameters"]) / q24["num_parameters"],
                                                              6),
                                            "by_module": {k: v - q24["modules"].get(k, 0) for k, v in final_mods.items()
                                                          if v != q24["modules"].get(k, 0)},
                                            "trainable_difference": final["trainable_parameters"]
                                            - q24["trainable_parameters"]},
                      "intermediate": {**mid, "persisted": False,
                                       "role": "the untrained width initialization in the build's memory only: recorded "
                                               "by structure, mapping and count, never saved as weights"},
                      "final": {**final, "checkpoint_bytes": {"init_bf16": 2 * final_n, "final_fp32": 4 * final_n,
                                                              "save_point": 4 * final_n + 8 * final["trainable_parameters"],
                                                              "rule": "derived: 2P / 4P / 4P + 8T (SOB1's structures.py)"}},
                      "depth": {"kept": kept, "kept_1based": [k + 1 for k in kept],
                                "spans": [list(s) for s in spans], "layer_to_block": sch["layer_to_block"],
                                "root_layer_of_layer": sch["root_layer_of_layer"],
                                "executions_per_block": [len(calls[b]) for b in range(geo["blocks"])],
                                "block_source_teacher_layer": list(kept),
                                "logical_position_teacher_layer": list(range(n_layers)),
                                "n_logical_layers": n_layers, "n_parameter_blocks": geo["blocks"]},
                      "recurrent_config": {"path": C.rel(C.RECURRENT_CONFIG), "sha256": C.sha256_text(text)},
                      "estimates": estimates(final, q24, ufl, meas, teacher["num_parameters"], seq)},
           "comparator": {"arm": "faa_ffn3200_q24", **q24},
           "u_fl_reference": {"structure": "U-FL (36 logical layers on 16 full-width blocks), the measured recurrent "
                                           "session the bound reads", "num_parameters": ufl["num_parameters"],
                              "training_flops_per_token": ufl["training_flops_per_token"]},
           "measured": meas, "mean_attention_context": ctx,
           "round_2": round_2(base, int(r["query_heads"]["minimum"])),
           "authorizes": "nothing"}
    return doc, (selection_doc(root, geo, kept) if with_selection else None), text


def render(doc: dict) -> str:
    return json.dumps(doc, indent=1, sort_keys=True) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    doc, sel, text = build()
    files = {C.STRUCTURE: render(doc), C.SELECTION: render(sel), C.RECURRENT_CONFIG: text}
    if a.check:
        bad = [C.rel(p) for p, t in files.items() if not p.is_file() or p.read_text() != t]
        print("REFUSED: not the derivation: " + ", ".join(bad) if bad else "the structure, selection and recurrent "
              "config are the derivation")
        return 1 if bad else 0
    for p, t in files.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(t)
        print(f"wrote {C.rel(p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
