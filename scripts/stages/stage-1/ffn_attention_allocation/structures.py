#!/usr/bin/env python3
"""FAA's two structures and the central comparator's, from the real model implementation ($0, CPU).

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/ffn_attention_allocation/structures.py --write | --check

Counts are `transformers.Qwen3ForCausalLM` on the meta device from the teacher's pinned config.json (SOB1's
`structures.instantiate`), with each arm's FFN width and query heads from ``round.json``; ``parameters()`` yields the
tied embedding once. The legality rules are SOB1's (`structures.legality`): KV heads and head_dim preserved, query
heads a multiple of the 8 KV heads (24 = 3 per group, 8 = 1 per group), sizes within the teacher's, multiples of 128.

Derived here, never measured (labelled so in the output):

* checkpoint bytes: SOB1's rule, init bf16 = 2P, final fp32 = 4P, a save point = 4P + 8T;
* FLOPs per token: SOB1's accounting (2 per linear-map parameter, the tied head's matmul, causal attention at the
  packed sequences' mean context), and the training FLOPs with and without attention;
* per arm, ONE GPU's training memory and seconds per optimizer step, scaled from the CENTRAL arm's MEASURED L40S
  session (``sob1_train_ffn_attention_20261124_033254``: the same 36 blocks, hidden width, recipe, chain and card) --
  not from TPI1's 596M and not from the FL pair's 16-block recurrent arms (maintainer brief 2026-12-23: the FL
  pair's memory, disk, speed and cost constants are not copied).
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

from stages.ffn_attention_allocation import common as C  # noqa: E402

SCHEMA = "aadistill.stage1.ffn_attention_allocation.structures/v1"
GIB = 2 ** 30
#: the bound on the step time: the larger FLOPs ratio x this (SOB1's cost model: "the larger of the two ratios x 1.15")
STEP_BOUND_FACTOR = 1.15


def central_measured(root: Path = REPO) -> dict:
    """The central arm's measured L40S training (both seeds of its session; only figures, no model): all-in seconds
    per optimizer step (train_seconds / 9,701, validation, save points and logging included), the median logged step,
    and the memory probes' peaks and the device total."""
    run = Path(root) / "logs/stages/stage-1/single_operator_budget/runs" / C.central(root)["training_run"]
    units = C.read_json(run / "evidence/units.json")["units"]
    steps = int(C.central_unit(root)["config"]["schedule"]["total_steps"])
    probes = [p for u in units.values() for p in ((u.get("memory") or {}).get("probes") or [])]
    tel = [u["telemetry"] for u in units.values()]
    own = units[C.central(root)["unit"]]
    return {"run": run.name, "unit": C.central(root)["unit"],
            "all_in_seconds_per_step": round(float(own["train_seconds"]) / steps, 4),
            "all_in_seconds_per_step_both_seeds": [round(float(u["train_seconds"]) / steps, 4) for u in units.values()],
            "median_seconds_per_step": [t["median_seconds_per_step"] for t in tel],
            "peak_allocated_gib": max(float(p["peak_allocated_gib"]) for p in probes),
            "peak_reserved_gib": max(float(p["peak_reserved_gib"]) for p in probes),
            "least_device_free_gib": min(float(p["min_device_free_gib"]) for p in probes),
            "device_total_gib": max(float(p["device_total_gib"]) for p in probes),
            "telemetry_peak_gpu_mem_gb": max(float(t["peak_gpu_mem_gb"]) for t in tel),
            "telemetry_peak_gpu_mem_reserved_gb": max(float(t["peak_gpu_mem_reserved_gb"]) for t in tel),
            "probes": len(probes),
            "source": C.rel(run / "evidence/units.json") + " :: units.*.{train_seconds, telemetry, memory.probes}"}


def memory(p: int, t: int, g: dict, ref: dict, ref_g: dict, ref_p: int, ref_t: int, seq: int,
           teacher_p: int) -> dict:
    """One GPU's peak allocated training memory, GiB, decomposed from the CENTRAL arm's measured peak:

    * static (fp32 parameters 4P, fp32 gradients and AdamW moments of the trainable ones 12T): moves with the counts;
    * the bf16 online teacher (2 P_teacher) and the fp32 block inputs checkpointed at every block (4 x L x d x
      sequence length): the same for every arm (L, d and the teacher unchanged);
    * the working rest of the measured peak (logit chunks, one block's recompute): kept (expected) or scaled by the
      larger of the arm's per-block working-set ratios, FFN width and query width (conservative, an upper estimate:
      the logit chunks inside it do not grow with either)."""
    static = (4 * p + 12 * t) / GIB
    ref_static = (4 * ref_p + 12 * ref_t) / GIB
    fixed = (2 * teacher_p + 4 * g["num_hidden_layers"] * g["hidden_size"] * seq) / GIB
    rest = ref["peak_allocated_gib"] - ref_static - fixed
    scale = max(1.0, g["intermediate_size"] / ref_g["intermediate_size"],
                g["num_attention_heads"] / ref_g["num_attention_heads"])
    exp, cons = static + fixed + rest, static + fixed + rest * scale
    overhead = ref["peak_reserved_gib"] - ref["peak_allocated_gib"]
    total = ref["device_total_gib"]
    return {"static_gib": round(static, 3), "static_delta_vs_central_gib": round(static - ref_static, 3),
            "teacher_and_checkpointed_inputs_gib": round(fixed, 3),
            "working_rest_from_central_gib": round(rest, 3), "rest_scale_conservative": round(scale, 4),
            "expected_peak_allocated_gib": round(exp, 2), "conservative_peak_allocated_gib": round(cons, 2),
            "expected_peak_reserved_gib": round(exp + overhead, 2),
            "conservative_peak_reserved_gib": round(cons + overhead, 2),
            "device_total_gib": total,
            "expected_margin_reserved_gib": round(total - exp - overhead, 2),
            "conservative_margin_reserved_gib": round(total - cons - overhead, 2),
            "sequence_length": seq,
            "central_least_device_free_gib": ref["least_device_free_gib"],
            "rule": "derived from the central arm's MEASURED L40S peak (memory probes of both its units), not measured "
                    "at this size. The first four optimizer steps of each unit measure it (durability.memory_probe_steps); "
                    "an out-of-memory error follows the design's training.memory.on_oom (never a shorter sequence, "
                    "another attention or another batch)"}


def step_seconds(tf: dict, ref_tf: dict, ref_seconds: float) -> dict:
    """Seconds per optimizer step on one L40S from the central arm's measured all-in step and the arm's training-FLOPs
    ratio: expected = the ratio with attention FLOPs; bound = the larger of the two ratios x 1.15 (SOB1's cost model)."""
    r = {k: tf[k] / ref_tf[k] for k in tf}
    return {"ratio_to_central": {k: round(v, 5) for k, v in r.items()},
            "expected_seconds": round(ref_seconds * r["with_attention"], 4),
            "bound_seconds": round(ref_seconds * max(r.values()) * STEP_BOUND_FACTOR, 4),
            "rule": f"central measured all-in {ref_seconds} s/step x the training-FLOPs ratio (expected: with attention; "
                    f"bound: the larger ratio x {STEP_BOUND_FACTOR})"}


def build(root: Path = REPO) -> dict:
    from stages.single_operator_budget import structures as ST
    cd = C.central_design(root)
    base = ST.teacher_config(cd)
    teacher_model = ST.instantiate(base, {})
    tp = sum(x.numel() for x in teacher_model.parameters())
    if tp != cd["teacher"]["num_parameters"]:
        raise C.FAAError(f"the teacher instantiates to {tp:,}, SOB1's design pins {cd['teacher']['num_parameters']:,}")
    sob1 = C.read_json(Path(root) / C.central(root)["structures"])
    seq = int(C.central_unit(root)["config"]["block_len"])
    mean_ctx = (seq + 1) / 2                       #: continuous positions over the packed sequence (cross_context)
    t_mods = ST.modules(teacher_model)
    teacher_flops = ST.flops_per_token(ST.geometry(base), t_mods, mean_ctx)
    ref_meas = central_measured(root)

    def one(over: dict, build_ops: list[str]) -> dict:
        m = ST.instantiate(base, over)
        mods = ST.modules(m)
        p = sum(mods.values())
        g = ST.geometry({**base, **over})
        bad = ST.legality(g, ST.geometry(base), build_ops)
        if bad:
            raise C.FAAError(f"{over}: {bad}")
        tr = ST.trainable(mods)
        fl = ST.flops_per_token(g, mods, mean_ctx)
        return {"geometry": g, "num_parameters": p, "modules": mods, "trainable_parameters": tr,
                "query_heads_per_kv_group": g["num_attention_heads"] // g["num_key_value_heads"],
                "changed_from_teacher": {k: [t_mods.get(k, 0), v] for k, v in mods.items() if t_mods.get(k) != v},
                "checkpoint_bytes": {"init_bf16": 2 * p, "final_fp32": 4 * p, "save_point": 4 * p + 8 * tr,
                                     "rule": "derived: 2P / 4P / 4P + 8T (SOB1's structures.py)"},
                "forward_flops_per_token": fl, "training_flops_per_token": ST.training_flops_per_token(fl, teacher_flops)}

    cg = C.central(root)["geometry"]
    cen = one({"intermediate_size": cg["intermediate_size"], "num_attention_heads": cg["num_attention_heads"]},
              ["FFN", "ATTENTION"])
    sob1_c = sob1["arms"][C.central(root)["arm"]]
    if cen["num_parameters"] != sob1_c["num_parameters"] or cen["geometry"] != sob1_c["geometry"]:
        raise C.FAAError("the central arm does not instantiate to SOB1's recorded structure")
    arms = {}
    for name, a in C.arms(root).items():
        x = one(dict(a["geometry"]), ["FFN", "ATTENTION"])
        if x["num_parameters"] != int(a["expected_num_parameters"]):
            raise C.FAAError(f"{name} instantiates to {x['num_parameters']:,}, the brief's {a['expected_num_parameters']:,}")
        d = x["num_parameters"] - cen["num_parameters"]
        x.update(label=a["label"], build=["FFN", "ATTENTION"],
                 n=round(tp / x["num_parameters"], 5),
                 difference_from_central={"parameters": d, "relative": round(d / cen["num_parameters"], 6),
                                          "by_module": {k: v - cen["modules"].get(k, 0) for k, v in x["modules"].items()
                                                        if v != cen["modules"].get(k, 0)}},
                 memory=memory(x["num_parameters"], x["trainable_parameters"], x["geometry"], ref_meas,
                               cen["geometry"], cen["num_parameters"], cen["trainable_parameters"], seq, tp),
                 step=step_seconds(x["training_flops_per_token"], cen["training_flops_per_token"],
                                   ref_meas["all_in_seconds_per_step"]))
        arms[name] = x
    counts = {k: v["num_parameters"] for k, v in arms.items()}
    return {"schema": SCHEMA, "round_sha256": C.sha256_file(Path(root) / C.rel(C.ROUND)),
            "implementation": "transformers.Qwen3ForCausalLM on the meta device, from the teacher's pinned config.json "
                              "(SOB1's structures.instantiate)",
            "teacher": {"num_parameters": tp, "geometry": ST.geometry(base), "modules": t_mods,
                        "config_sha256": cd["teacher"]["config_sha256"]},
            "central": {"study": "SOB1", "arm": C.central(root)["arm"], **cen,
                        "recorded_in": C.central(root)["structures"], "measured": ref_meas},
            "arms": arms,
            "spread": {"max_minus_min": max(counts.values()) - min(counts.values()),
                       "relative_to_central": round((max(counts.values()) - min(counts.values()))
                                                    / cen["num_parameters"], 6),
                       "wording": "near the same parameter scale, not strictly equal: each side differs from the "
                                  "central arm by the reported count (about +/-0.585%)"},
            "mean_attention_context": mean_ctx,
            "authorizes": "nothing"}


def render(doc: dict) -> str:
    return json.dumps(doc, indent=1, sort_keys=True) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    doc = render(build())
    if a.check:
        same = C.STRUCTURES.is_file() and C.STRUCTURES.read_text() == doc
        print("structures.json is the derivation" if same else "REFUSED: structures.json is not the derivation")
        return 0 if same else 1
    C.STRUCTURES.parent.mkdir(parents=True, exist_ok=True)
    C.STRUCTURES.write_text(doc)
    print(f"wrote {C.rel(C.STRUCTURES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
