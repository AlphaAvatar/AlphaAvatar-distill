#!/usr/bin/env python3
"""MOS's joint / split gradient consistency on toy models ($0, CPU): the whole module-output term's gradient against
the sum of its two points' gradients, through the trainer's own path (`objective_gradient`, gradient checkpointing,
two micro-batches, the term's custom backward), in float32 and under bfloat16 autocast, each against the float32
pass as the reference.

    PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python \\
        scripts/stages/stage-1/module_output_supervision/numerics.py [--write]

Writes ``results/mos_numerics_cpu.json`` with ``--write``. What it shows and what it does not: whether the code path
is linear to float32 rounding (the float32 reading) and how a joint / split difference produced by bfloat16 alone is
distributed over the blocks (the bfloat16 reading) -- on random toy models of 36 blocks, on CPU kernels. It is never
a reading of the real Q24 model or of CUDA kernels: their magnitudes are the GPU's to measure.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.module_output_supervision import common as C  # noqa: E402

RESULT = "mos_numerics_cpu.json"
VOCAB, BLOCKS, HEAD_DIM = 64, 36, 16
#: (residual width, sequence length): three toy scales, every one with the real model's 36 blocks
SCALES = ((64, 64), (128, 256), (256, 512))
MODULE = {"weight": 1.0, "points": ["attention", "ffn"], "layers": "same_index", "rows": "kd",
          "error": "relative_squared_error_v1", "combine": "point_mean_of_layer_means"}


def _model(seed: int, width: int, inter: int, heads: int):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=VOCAB, hidden_size=width, num_hidden_layers=BLOCKS,
                                        head_dim=HEAD_DIM, intermediate_size=inter, num_attention_heads=heads,
                                        num_key_value_heads=2, tie_word_embeddings=True,
                                        max_position_embeddings=1024)).float()


def _config(tmp: Path, length: int, bf16: bool) -> dict:
    from aadistill.training.train import validate_train_config
    cfg = {"stage": "stage3_recovery", "run_name": "mos_numerics", "student_path": "unused", "teacher": None,
           "data_dir": "unused", "groups": None, "block_len": length, "dtype": "float32", "device": "cpu", "seed": 11,
           "trainable_patterns": "all", "autocast_bf16": bf16, "gradient_checkpointing": True,
           "loss": {"ce_weight": 0.25, "kd_weight": 1.0, "kd_temperature": 1.0, "kd_scope": "assistant",
                    "kd_support": {"support_id": "reference_topk_tail_v1", "top_k": 8}, "module_output": MODULE},
           "optim": {"lr": 5e-3, "weight_decay": 0.0, "betas": [0.9, 0.95], "eps": 1e-8, "grad_clip": 1.0},
           "schedule": {"total_steps": 6, "warmup_steps": 1, "min_lr_frac": 0.1},
           "batch": {"blocks_per_step": 2, "micro_blocks": 1},
           "checkpoint": {"save_every": 0, "keep_last": 3},
           "intervals": {"log_every": 1, "eval_every": 0, "eval_blocks": 0}, "out_dir": str(tmp / "run")}
    validate_train_config(cfg)
    return cfg


def _grads(width: int, length: int, blocks, bf16: bool, points, tmp: Path) -> dict:
    from aadistill.training.train import Trainer, objective_gradient
    s, t = _model(1, width, 2 * width, 6), _model(2, width, 3 * width, 4)
    tr = Trainer(_config(tmp, length, bf16), s, blocks, teacher=t, device="cpu")
    objective_gradient(tr, 0, (0.0, 0.0, 0.0, 1.0), build_unweighted=False, module_points=points)
    return {n: p.grad.detach().double().clone() for n, p in tr.student.named_parameters() if p.grad is not None}


def _block(name: str) -> str:
    parts = name.split(".")
    return parts[2] if len(parts) > 2 and parts[1] == "layers" else "other"


def scale(width: int, length: int) -> dict:
    import torch
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(0, VOCAB, (2, length), generator=g)
    mask = torch.randint(0, 2, (2, length), generator=g).bool()
    mask[:, 0] = False
    G = {}
    with tempfile.TemporaryDirectory() as d:
        for mode in ("float32", "bfloat16"):
            G[mode] = {k: _grads(width, length, (ids, mask), mode == "bfloat16", pts, Path(d) / f"{mode}_{k}")
                       for k, pts in (("aux", None), ("attention", ("attention",)), ("ffn", ("ffn",)))}
    out = {}
    for mode in ("float32", "bfloat16"):
        x, a, f = G[mode]["aux"], G[mode]["attention"], G[mode]["ffn"]
        num, den = {}, {}
        for n in x:
            b = _block(n)
            diff = x[n] - (a.get(n, 0 * x[n]) + f.get(n, 0 * x[n]))
            num[b] = num.get(b, 0.0) + float((diff ** 2).sum())
            den[b] = den.get(b, 0.0) + float((x[n] ** 2).sum())
        ref = G["float32"]
        err = {k: math.sqrt(sum(float(((G[mode][k][n] - ref[k][n]) ** 2).sum()) for n in ref[k])
                            / sum(float((ref[k][n] ** 2).sum()) for n in ref[k])) for k in ref}
        blocks = sorted((k for k in num if k != "other"), key=int)
        tot = sum(num.values())
        out[mode] = {"linearity_rel_error": math.sqrt(tot / sum(den.values())),
                     "error_vs_float32": err,
                     "linearity_by_block": {k: math.sqrt(num[k] / den[k]) if den[k] > 0 else None for k in blocks},
                     "first_two_blocks_difference_share": (sum(num[k] for k in blocks[:2]) / tot) if tot > 0 else None}
    return {"width": width, "sequence_length": length, "blocks": BLOCKS, **out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    rows = [scale(w, n) for w, n in SCALES]
    doc = {"schema": "aadistill.stage1.module_output_supervision.numerics_cpu/v1", "recorded_utc": C.utc(),
           "seconds": round(time.time() - t0, 1), "device": "cpu",
           "path": "aadistill.training.train.objective_gradient: gradient checkpointing, 2 micro-batches, the "
                   "term's custom backward; weights (0, 0, 0, 1); passes: the whole term, attention only, FFN only",
           "role": "toy models on CPU kernels: whether the code path is linear in float32 and how bfloat16 alone "
                   "spreads a joint / split difference over the blocks; never a reading of the real model or CUDA",
           "scales": rows}
    if a.write:
        C.write_json(C.RESULTS / RESULT, doc)
    for r in rows:
        print(f"W={r['width']} T={r['sequence_length']}: fp32 linearity {r['float32']['linearity_rel_error']:.2e}; "
              f"bf16 linearity {r['bfloat16']['linearity_rel_error']:.2e}, error vs fp32 "
              f"{ {k: round(v, 4) for k, v in r['bfloat16']['error_vs_float32'].items()} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
