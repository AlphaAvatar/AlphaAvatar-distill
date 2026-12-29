"""Stage 3 recovery trainer: offline KD/SFT over packed Stage 2 blocks.

One trainer covers the recovery sub-stages (AGENTS.md 4.5) through config:
`trainable_patterns` selects which parameters train (sub-stage 1 freezes
attention/embeddings and recovers FFN + norms; sub-stage 4 trains "all"),
and `loss` mixes masked next-token CE with on-the-fly teacher KD (forward KL
on the teacher's full-vocab distribution, computed by running the teacher on
the same packed blocks — no cached logits, per the 2026-07-21 mixture
decision). `kd_scope` chooses whether KD applies at every prediction
position ("all", dense signal including context tokens) or only where the
CE mask is on ("assistant").

An optional `lora` config adds low-rank adapters to selected linear modules
(Experiment 3 arm A2: attention q/k/v/o) while their base matrices stay frozen.
The saved `model/` directory is always the *merged*, adapter-free Hugging Face
checkpoint, so every arm is evaluated through the same inference architecture;
see `lora.py` for the design and the exact-resume argument.

Reproducibility contract:
- Block order is an infinite deterministic stream: epoch e's permutation is
  derived from (seed, e) alone, and a run's position in the stream is just
  `step * blocks_per_step`, so resume needs no dataloader state.
- The LR schedule is a pure function of the step counter, so there is no
  separate scheduler state to save either.
- Checkpoints hold the student (save_pretrained, runtime-loadable) plus
  optimizer state, step counter, consumed-block position, RNG state, the
  config hash and — for a LoRA run — the adapter config and the unmerged base
  and LoRA tensors; `restore` refuses a checkpoint written under a different
  config, freeze set or adapter spec.
- The training log is append-only jsonl (AGENTS.md 3.7); resumed runs keep
  appending to the same file.

Numerics: master weights in the configured dtype (float32 for real runs per
the Stage 3 decision record), optional bf16 autocast for compute; CE and KD
are always reduced in float32. KD softmaxes are chunked over positions to
bound the float32 peak at large vocab.

Non-finite values refuse the update (2026-12-11). Each micro-batch's CE, KD,
hidden-state term and weighted total are checked before its backward; the
step's gradient norm (the clip's own pre-clip norm, `get_total_norm`, the
same computation `clip_grad_norm_` makes) is checked before the clip, and
nothing runs between the clip and `opt.step()` but the step's learning rate,
written into the optimizer's `param_groups` only once every check has passed.
A finite norm means every
gradient element is finite, so this check costs no extra pass and no device
copy. A checkpoint is written only when every parameter and optimizer-state
tensor is finite. A refusal never clamps, skips or rescales: it writes its
evidence (`nonfinite/step_<n>.json`, written whole by an atomic rename, and
a `nonfinite_refused` log event), drops the gradients, leaves the step
counter, the parameters and the whole optimizer state (`state_dict()`, its
`param_groups` included) as they were, and raises `NonFiniteTrainingError`.
The last valid checkpoint stays the last one written. The finiteness checks
read detached scalars: no graph outlives its micro-batch's backward.

`loss.module_output` (optional; 2026-12-26): every block's attention and FFN
outputs against the teacher's at the same block, a per-row relative squared
error at the KD rows (`module_output`); its point modules come from the
family adapter, its targets wait in host memory, and it saves nothing that
activation checkpointing packs, so a recompute adds and registers nothing.

`gradient_monitor` (optional, read-only; 2026-12-11): at fixed optimizer
steps, after the step's update, the gradients of the base objective and of
the hidden-state term on fixed batches, compared tensor by tensor with the
base gradient staged in host memory -- see `Trainer.gradient_monitor`.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from ..data.dataset import best_fit_blocks, encode_sample, load_split, pack_blocks
from ..data.token_documents import CONTEXT_STRATEGIES
from ..infrastructure.manifest import sha256_json
from . import hidden_state as HS
from . import module_output as MO
from . import topk_kd
from .lora import (
    LoRAConfig,
    apply_lora,
    lora_and_base_tensors,
    lora_report,
    load_lora_and_base_,
    merged_state_dict,
)

KD_SCOPES = ("all", "assistant", "all_no_think")
PACKINGS = ("concat", "best_fit", "ladder")
LORA_SUFFIXES = (".lora_A", ".lora_B")


def validate_train_config(cfg: dict) -> None:
    """Fail loudly on a missing or mistyped config field (AGENTS.md 2.3)."""

    def need(d, key, types, ctx=""):
        if key not in d:
            raise ValueError(f"config missing {ctx}{key!r}")
        if types is not None and not isinstance(d[key], types):
            raise ValueError(f"config field {ctx}{key!r} has wrong type")
        return d[key]

    for key in ("stage", "run_name", "student_path", "data_dir", "out_dir"):
        need(cfg, key, str)
    need(cfg, "block_len", int)
    need(cfg, "seed", int)
    # Optional so the four logged runs' configs stay valid; absent means the
    # concat path they actually ran.
    if cfg.get("packing", "concat") not in PACKINGS:
        raise ValueError(f"config field 'packing' must be one of {PACKINGS}")
    # `"ladder"` trains on a pre-packed token ladder: `data_dir` is the pack and
    # `rung` selects the prefix. Nothing is re-encoded or re-packed, so the rung
    # trained is the rung the gate measured.
    if cfg.get("packing") == "ladder":
        need(cfg, "rung", int)
        if cfg.get("groups") is not None:
            raise ValueError("packing 'ladder' cannot subset groups; the pack "
                             "already fixes the mixture")
        if cfg.get("extra_val") is not None:
            raise ValueError("packing 'ladder' does not support extra_val")
        val_blocks = cfg.get("val_blocks", 16)
        if not isinstance(val_blocks, int) or val_blocks < 1:
            raise ValueError("config field 'val_blocks' must be a positive int")
    if need(cfg, "dtype", str) not in ("float32", "bfloat16"):
        raise ValueError(f"unsupported dtype {cfg['dtype']!r}")
    need(cfg, "device", str)
    need(cfg, "groups", (list, type(None)))
    teacher = need(cfg, "teacher", (dict, type(None)))
    if teacher is not None:
        for key in ("model_id", "dtype"):
            need(teacher, key, str, "teacher.")
        # A hub teacher is always pinned; only a local directory has no revision.
        if not (teacher.get("revision") is None and "revision" in teacher and Path(teacher["model_id"]).is_dir()):
            need(teacher, "revision", str, "teacher.")
    patterns = need(cfg, "trainable_patterns", (list, str))
    if isinstance(patterns, str) and patterns != "all":
        raise ValueError("trainable_patterns must be 'all' or a list of regexes")
    loss = need(cfg, "loss", dict)
    for key in ("ce_weight", "kd_weight", "kd_temperature"):
        need(loss, key, (int, float), "loss.")
    if need(loss, "kd_scope", str, "loss.") not in KD_SCOPES:
        raise ValueError(f"loss.kd_scope must be one of {KD_SCOPES}")
    # Optional. Absent means kd_forward_kl's own default (512), so every config
    # written before this key existed keeps its exact behaviour. It is a
    # memory/time knob: the objective is identical for any chunk, but the float32
    # accumulation order is not, so it must be set per *regime* and never for one
    # arm of a compared pair (see logs/e8b_backend_audit.md).
    if "kd_chunk" in loss:
        if not isinstance(loss["kd_chunk"], int) or loss["kd_chunk"] < 1:
            raise ValueError("loss.kd_chunk must be a positive int")
    # Optional. Absent means the historical full-vocabulary KD over full logits,
    # byte-identical for every config written before this key existed. Present,
    # it names the KD support (topk_kd.TRAINING_SUPPORTS) and switches both models
    # to head-row selection: only the loss's prediction positions reach the
    # output head. It is part of the config, so of the hash.
    # Optional. `loss.exclude_template_prefill`: {generation_prompt, prefill} token
    # ids; every target the chat template prefilled stops being a target for CE
    # AND KD (aadistill.data.target_policy). Absent: the pack's mask as built.
    if "exclude_template_prefill" in loss:
        ex = loss["exclude_template_prefill"]
        if not isinstance(ex, dict) or set(ex) != {"generation_prompt", "prefill"} or not all(
                isinstance(v, list) and v and all(isinstance(t, int) for t in v) for v in ex.values()):
            raise ValueError("loss.exclude_template_prefill must be {generation_prompt: [ids], prefill: [ids]}")
        if cfg.get("extra_val") is not None:
            raise ValueError("loss.exclude_template_prefill is not applied to extra_val sets")
    if "kd_support" in loss:
        topk_kd.training_support(loss["kd_support"])
        if not loss["kd_weight"] > 0:
            raise ValueError("loss.kd_support names a KD support but kd_weight is 0")
        if cfg.get("extra_stream") is not None:
            raise ValueError("loss.kd_support is not implemented for the extra stream")
        if cfg.get("lora") is not None:
            raise ValueError("loss.kd_support is not implemented together with lora")
    # Optional. `loss.hidden_state`: per-layer hidden-state distillation (`hidden_state`): {weight, pairs
    # [[student_layer, teacher_layer], ...], rows "kd", error}. It runs only on the head-row path (`kd_support`),
    # at the KD rows, against the online teacher. Absent: the trainer's objective and its code path are unchanged.
    if "hidden_state" in loss:
        try:
            HS.validate_config(loss["hidden_state"])
        except HS.HiddenStateError as exc:
            raise ValueError(str(exc)) from exc
        if "kd_support" not in loss:
            raise ValueError("loss.hidden_state runs on the head-row path: it needs loss.kd_support")
    # Optional. `loss.module_output`: module-output distillation (`module_output`): {weight, points, layers, rows,
    # error, combine}. Head-row path only, at the KD rows, against the online teacher; not combined with
    # loss.hidden_state. Absent: the trainer's objective and its code path are unchanged.
    if "module_output" in loss:
        try:
            MO.validate_config(loss["module_output"])
        except HS.HiddenStateError as exc:
            raise ValueError(str(exc)) from exc
        if "kd_support" not in loss:
            raise ValueError("loss.module_output runs on the head-row path: it needs loss.kd_support")
        if "hidden_state" in loss:
            raise ValueError("loss.module_output and loss.hidden_state together are not implemented")
    # Optional. `state_probe`: an eval-only state diagnostic (`hidden_state.StateProbe`): {pairs, blocks, row_stride}.
    # At each validation it compares the student's logical-layer outputs with the teacher's layer outputs at fixed KD
    # rows of the first `blocks` validation sequences. It adds nothing to any loss and never runs in a training step.
    if "state_probe" in cfg:
        try:
            HS.validate_probe_config(cfg["state_probe"])
        except HS.HiddenStateError as exc:
            raise ValueError(str(exc)) from exc
        if "kd_support" not in loss:
            raise ValueError("state_probe reads the KD rows of the head-row path: it needs loss.kd_support")
    optim = need(cfg, "optim", dict)
    for key in ("lr", "weight_decay", "eps", "grad_clip"):
        need(optim, key, (int, float), "optim.")
    if len(need(optim, "betas", list, "optim.")) != 2:
        raise ValueError("optim.betas must have two entries")
    # LoRA tensors are optimized by the *same* single AdamW group, learning rate,
    # schedule and weight-decay semantics as every other trainable parameter.
    # There is deliberately no separate LoRA learning rate or parameter group:
    # A2 isolates low-rank attention parameterization, not adapter tuning, and a
    # second optimizer setting would be a second variable.
    if cfg.get("lora") is not None:
        if not isinstance(cfg["lora"], dict):
            raise ValueError("config field 'lora' must be a dict")
        LoRAConfig.from_dict(cfg["lora"])          # raises on a bad adapter spec
    for field in ("lora_lr", "lora_weight_decay", "no_decay_patterns"):
        if field in optim:
            raise ValueError(
                f"optim.{field} is not supported: LoRA and full-rank parameters "
                "share one optimizer group with identical settings")
    sched = need(cfg, "schedule", dict)
    for key in ("total_steps", "warmup_steps"):
        need(sched, key, int, "schedule.")
    need(sched, "min_lr_frac", (int, float), "schedule.")
    batch = need(cfg, "batch", dict)
    for key in ("blocks_per_step", "micro_blocks"):
        if need(batch, key, int, "batch.") < 1:
            raise ValueError(f"batch.{key} must be >= 1")
    if "truncate_padding" in batch and not isinstance(batch["truncate_padding"], bool):
        raise ValueError("batch.truncate_padding must be a bool")
    if batch.get("context_strategy", "cross_context") not in CONTEXT_STRATEGIES:
        raise ValueError(f"batch.context_strategy must be one of {CONTEXT_STRATEGIES}")
    ck = need(cfg, "checkpoint", dict)
    for key in ("save_every", "keep_last"):
        need(ck, key, int, "checkpoint.")
    if "bind_identity" in ck and not isinstance(ck["bind_identity"], bool):
        raise ValueError("checkpoint.bind_identity must be a bool")
    iv = need(cfg, "intervals", dict)
    for key in ("log_every", "eval_every", "eval_blocks"):
        need(iv, key, int, "intervals.")
    extra = cfg.get("extra_val")
    if extra is not None:
        if not isinstance(extra, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in extra.items()
        ):
            raise ValueError("extra_val must map val-set names to data dirs")
        if "val" in extra:
            raise ValueError("extra_val name 'val' collides with the primary val")
    if cfg.get("extra_stream") is not None:
        validate_extra_stream_config(cfg["extra_stream"])
    # Optional. `monitor`: {"every": N, "groups": {name: regex}} logs a
    # `param_stats` event every N optimizer steps -- each group's parameter
    # count, mean, mean |x|, max |x| and its gradient norm before clipping.
    # Observation only: it reads tensors and changes nothing.
    mon = cfg.get("monitor")
    if mon is not None:
        if (not isinstance(mon, dict) or not isinstance(mon.get("every"), int) or mon["every"] < 1
                or not isinstance(mon.get("groups"), dict) or not mon["groups"]
                or not all(isinstance(k, str) and isinstance(v, str) for k, v in mon["groups"].items())):
            raise ValueError("monitor must be {every: positive int, groups: {name: regex}}")
    if cfg.get("gradient_monitor") is not None:
        validate_gradient_monitor(cfg["gradient_monitor"], cfg)


def validate_gradient_monitor(gm, cfg: dict) -> dict:
    """``gradient_monitor``: ``{steps: [ascending ints in 0..total_steps], batches: [{name, block_indices: [one
    optimizer step's packed-sequence indices]}], block_pattern: regex whose group 1 is a parameter's block,
    categories: {name: regex}}``. It needs ``loss.hidden_state`` (its second gradient is that term's) and reads the
    head-row path. Observation only: it never changes the objective, the update or the data order."""
    if not isinstance(gm, dict):
        raise ValueError("gradient_monitor must be an object")
    extra = sorted(set(gm) - {"steps", "batches", "block_pattern", "categories"})
    if extra:
        raise ValueError(f"gradient_monitor has unknown keys {extra}")
    if "hidden_state" not in (cfg.get("loss") or {}):
        raise ValueError("gradient_monitor compares the base gradient with loss.hidden_state's: it needs that term")
    total = int(cfg["schedule"]["total_steps"])
    steps = gm.get("steps")
    if (not isinstance(steps, list) or not steps or not all(isinstance(x, int) and not isinstance(x, bool)
                                                                for x in steps)
            or steps != sorted(set(steps)) or steps[0] < 0 or steps[-1] > total):
        #: step 0 is the initial weights, read once before the first update of a fresh run (never on a resume)
        raise ValueError(f"gradient_monitor.steps must be ascending distinct ints in 0..{total}")
    bps = int(cfg["batch"]["blocks_per_step"])
    b = gm.get("batches")
    if not isinstance(b, list) or not b:
        raise ValueError("gradient_monitor.batches must be a non-empty list")
    names = []
    for x in b:
        if (not isinstance(x, dict) or set(x) != {"name", "block_indices"} or not isinstance(x["name"], str)
                or not isinstance(x["block_indices"], list) or len(x["block_indices"]) != bps
                or not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in x["block_indices"])):
            raise ValueError(f"gradient_monitor.batches: each is {{name, block_indices: {bps} sequence indices}}")
        names.append(x["name"])
    if len(set(names)) != len(names):
        raise ValueError("gradient_monitor.batches names a batch twice")
    pat = gm.get("block_pattern")
    if not isinstance(pat, str) or re.compile(pat).groups != 1:
        raise ValueError("gradient_monitor.block_pattern must be a regex with exactly one group (the block)")
    cats = gm.get("categories")
    if (not isinstance(cats, dict) or not cats
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in cats.items())):
        raise ValueError("gradient_monitor.categories must be {name: regex}")
    for v in cats.values():
        re.compile(v)
    return gm


EXTRA_STREAM_KINDS = ("general_text_kd", "in_domain_kd_control")


def validate_extra_stream_config(extra: dict) -> None:
    """The second stream's contract, checked before anything loads.

    Every field here is part of the treatment's identity and therefore of the
    config hash. `kind` in particular is not decoration: a comparison may be
    "general-text KD" against "the same number of KD positions from in-domain
    text", and a config that cannot say which one it is cannot be the arm it
    claims to be.
    """
    if not isinstance(extra, dict):
        raise ValueError("config field 'extra_stream' must be an object")
    for key in ("data_dir", "kind"):
        if key not in extra or not isinstance(extra[key], str):
            raise ValueError(f"extra_stream.{key} must be a string")
    if extra["kind"] not in EXTRA_STREAM_KINDS:
        raise ValueError(f"extra_stream.kind must be one of {EXTRA_STREAM_KINDS}")
    lam = extra.get("lambda_extra")
    if not isinstance(lam, (int, float)) or isinstance(lam, bool) or lam <= 0:
        raise ValueError("extra_stream.lambda_extra must be a positive number")
    for key in ("blocks_per_step", "every_n_steps", "seed", "micro_blocks"):
        v = extra.get(key, 1)
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise ValueError(f"extra_stream.{key} must be a positive int")
    if "seed" not in extra:
        raise ValueError("extra_stream.seed is required; the extra cursor's "
                         "order must be pinned by the config, not by a default")
    # A stream with a CE weight would not be a KD-only stream, and E7's whole
    # claim is that the supervised trajectory is untouched.
    if extra.get("ce_weight", 0) != 0:
        raise ValueError(
            "extra_stream carries no CE by construction; a nonzero ce_weight "
            "would add supervised tokens the rollout budget does not account for")


def build_blocks(
    tokenizer, data_dir, split, block_len, groups=None, packing="concat", seed=0
):
    """Encode one split of the Stage 2 mixture into packed training blocks.

    Packs per group (a block never straddles groups, keeping attribution)
    and returns (input_ids [N, L], loss_mask [N, L], block_groups, stats).

    `packing` selects the block-building strategy:

    * `"concat"` — concatenate-then-cut (`pack_blocks`). Samples straddle block
      boundaries. This is the data path of the four logged Stage 3 runs, so it
      stays the default: changing it would silently make those runs
      irreproducible from their configs.
    * `"best_fit"` — length-aware bin packing (`best_fit_blocks`). No sample is
      split across a boundary; residual capacity is padded and masked out.

    `seed` only affects `"best_fit"`, whose placement order is seeded so block
    contents are a pure function of (seed, block_len).
    """
    if packing not in PACKINGS:
        raise ValueError(f"packing must be one of {PACKINGS}, got {packing!r}")
    loaded = load_split(data_dir, split)
    if groups is not None:
        missing = [g for g in groups if g not in loaded]
        if missing:
            raise ValueError(f"groups {missing} not present in {split} split")
        loaded = {g: loaded[g] for g in groups}
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if packing == "best_fit" and pad_id is None:
        raise ValueError("best_fit packing needs a pad or eos token id")
    ids_parts, mask_parts, content_parts, block_groups = [], [], [], []
    stats = {}
    for group in sorted(loaded):
        encoded = [encode_sample(tokenizer, s) for s in loaded[group]]
        if packing == "best_fit":
            ids, mask, content, group_stats = best_fit_blocks(
                encoded, block_len, pad_id=pad_id, seed=seed,
                return_content_mask=True,
            )
            content_parts.append(content)
        else:
            ids, mask, dropped = pack_blocks(encoded, block_len)
            group_stats = {
                "samples": len(encoded),
                "blocks": int(ids.shape[0]),
                "dropped_tail_tokens": dropped,
            }
        stats[group] = group_stats
        ids_parts.append(ids)
        mask_parts.append(mask)
        block_groups += [group] * int(ids.shape[0])
    input_ids = torch.cat(ids_parts)
    loss_mask = torch.cat(mask_parts)
    # None under concat packing, which has no padding to exclude.
    content_mask = torch.cat(content_parts) if content_parts else None
    if input_ids.shape[0] == 0:
        raise ValueError(f"{split} split produced no blocks at block_len={block_len}")
    return input_ids, loss_mask, block_groups, stats, content_mask


def think_span_mask(
    input_ids: torch.Tensor, open_id: int, close_id: int
) -> torch.Tensor:
    """Boolean [B, T], True on tokens inside a think span, `</think>` included.

    Marks the region `<think> … </think>`. Under the empty-think rendering that
    is only 3-4 tokens per sample, but they are the tokens the teacher and the
    CE target disagree about most sharply (experiment log 2026-07-28).

    Computed from ids rather than tracked through packing so it is correct
    regardless of how blocks were built, and so a block holding several packed
    samples gets every one of its spans marked.
    """
    opens = (input_ids == open_id).int()
    closes = (input_ids == close_id).int()
    # Open contributes from its own position; close ends the run *after* itself,
    # so the closing tag is added back explicitly.
    inside = (opens.cumsum(1) - closes.cumsum(1)) > 0
    return inside | closes.bool()


def prediction_mask(
    loss_mask: torch.Tensor,
    scope: str,
    content_mask: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    think_ids: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Boolean [B, T-1] mask of prediction positions for KD.

    `content_mask` marks real (non-padding) tokens. Scope `"all"` means every
    *real* position: under padded packing the pad run is not a prediction the
    student should be matched to, and counting it would also inflate the KD
    normalizer. Absent a content mask (concat packing never pads), `"all"` is
    every position, which is what the four logged runs trained on.

    `"all_no_think"` is `"all"` minus the template-inserted think span. The
    reason it exists: with empty-think targets the teacher is forced through a
    protocol it would never produce, and at `</think>` it puts p≈0 on the very
    token CE demands — so KD there transmits a contradiction rather than
    knowledge, at 2× CE's per-position weight
    (`logs/EXPERIMENTS.md`). This scope
    removes the contested positions and leaves the rest of KD untouched.
    """
    if scope == "assistant":
        return loss_mask[:, 1:].clone()
    if scope not in ("all", "all_no_think"):
        raise ValueError(f"unknown kd scope {scope!r}")

    if content_mask is None:
        keep = torch.ones_like(loss_mask, dtype=torch.bool)
    else:
        keep = content_mask.clone()
    if scope == "all_no_think":
        if input_ids is None or think_ids is None:
            raise ValueError(
                "kd_scope 'all_no_think' needs input_ids and think_ids; "
                "the caller must resolve <think>/</think> from the tokenizer"
            )
        keep = keep & ~think_span_mask(input_ids, *think_ids)
    return keep[:, 1:]


def nonpad_extent(content_mask: torch.Tensor) -> int:
    """Positions that must be forwarded for a microbatch: 1 + the last real one.

    Padding is a contiguous *suffix* of every packed block (`pack_sessions`
    appends the pad run after the last real token), and attention is causal, so
    no real token's hidden state depends on a position at or beyond this extent.
    Everything past it therefore contributes nothing to CE, KD or the gradient
    and does not need to be forwarded.

    The contiguity that licenses this is **checked, not assumed** — a future
    packer that interleaved padding would silently invalidate the optimization,
    so a violating block raises instead of being quietly mis-trained.
    """
    if content_mask.dtype != torch.bool:
        content_mask = content_mask.bool()
    counts = content_mask.sum(dim=1)
    positions = torch.arange(content_mask.shape[1], device=content_mask.device)
    if not torch.equal(content_mask, positions[None, :] < counts[:, None]):
        raise ValueError(
            "padding is not a contiguous suffix of every block: real tokens must "
            "form a prefix for suffix truncation to be sound. Set "
            "batch.truncate_padding=false, or fix the packer.")
    return int(counts.max())


def _unpack_blocks(blocks):
    """Accept (ids, loss_mask), (ids, loss_mask, content_mask) or
    (ids, loss_mask, content_mask, position_ids); returns all four."""
    if len(blocks) == 2:
        return blocks[0], blocks[1], None, None
    if len(blocks) == 3:
        return (*blocks, None)
    if len(blocks) == 4:
        if blocks[2] is None:
            raise ValueError("position ids need a content mask: isolated documents are padded")
        return tuple(blocks)
    raise ValueError("block tuples must be (ids, mask), (ids, mask, content) or "
                     "(ids, mask, content, position_ids)")


def masked_ce(logits: torch.Tensor, input_ids: torch.Tensor, loss_mask: torch.Tensor):
    """Summed next-token CE over positions whose target token is trainable.

    Returns (sum_loss, n_targets); sum_loss keeps the graph and is reduced
    in float32.
    """
    pos = loss_mask[:, 1:]
    count = int(pos.sum())
    if count == 0:
        return logits.sum() * 0.0, 0
    sel = logits[:, :-1][pos]
    targets = input_ids[:, 1:][pos]
    return F.cross_entropy(sel.float(), targets, reduction="sum"), count


def kd_forward_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    pos_mask: torch.Tensor,
    temperature: float = 1.0,
    chunk: int = 512,
):
    """Summed tau^2 * KL(teacher_tau || student_tau) over prediction positions.

    Chunked over positions so the float32 softmax peak stays bounded at
    large vocab. Returns (sum_loss, n_positions).
    """
    sp = student_logits[:, :-1][pos_mask]
    tp = teacher_logits[:, :-1][pos_mask]
    count = int(sp.shape[0])
    if count == 0:
        return student_logits.sum() * 0.0, 0
    total = None
    for i in range(0, count, chunk):
        s = torch.log_softmax(sp[i : i + chunk].float() / temperature, dim=-1)
        t = torch.log_softmax(tp[i : i + chunk].float() / temperature, dim=-1)
        kl = (t.exp() * (t - s)).sum()
        total = kl if total is None else total + kl
    return total * (temperature * temperature), count


def select_trainable(model, patterns, lora_modules=None) -> dict:
    """Set requires_grad per parameter name; 'all' or a list of regexes.

    LoRA parameters are **not** governed by `trainable_patterns`: an adapter
    exists only to be trained, and making it depend on a regex written for the
    base model invites a silent no-op arm. They are excluded from the regex
    sweep, forced trainable, and counted separately so a run can always state
    how much of its capacity was full-rank and how much was low-rank.
    """
    lora_modules = lora_modules or {}
    is_lora = {f"{m}{suffix}" for m in lora_modules for suffix in LORA_SUFFIXES}
    full_names, lora_names = [], []
    for name, param in model.named_parameters():
        if name in is_lora:
            param.requires_grad_(True)
            lora_names.append(name)
            continue
        keep = patterns == "all" or any(
            re.search(p, name) for p in patterns)
        param.requires_grad_(keep)
        if keep:
            full_names.append(name)
    if not full_names and patterns != "all":
        raise ValueError(f"no parameters match trainable_patterns {patterns}")
    full = sum(p.numel() for n, p in model.named_parameters()
               if p.requires_grad and n not in is_lora)
    lora = sum(p.numel() for n, p in model.named_parameters() if n in is_lora)
    return {
        "trainable_names": full_names + lora_names,
        "full_rank_trainable_names": full_names,
        "lora_trainable_names": lora_names,
        "trainable_params": full + lora,
        "full_rank_trainable_params": full,
        "lora_trainable_params": lora,
        # The base model's parameter count, i.e. what the merged deployable
        # checkpoint holds. LoRA tensors are excluded because they do not
        # survive the merge.
        "total_params": sum(p.numel() for n, p in model.named_parameters()
                            if n not in is_lora),
    }


#: Identity strings for the recovery protocol fingerprint, defined beside the
#: code they describe rather than in the reader that reconstructs a run.
#:
#: A protocol field whose value is a literal in the *verifier* proves nothing: it
#: is the same string on both sides however the trainer behaves. These are
#: emitted into every run manifest by `Trainer.execution_record`, and the strict
#: reconstruction reads them from there — so a description that stops matching
#: the implementation is a code change in this file, visible in
#: `trainer_source_digest`, not a silent divergence.
#:
#: `BLOCK_ORDERING_ID` was `"ladder order, sequential, no shuffle"` until
#: 2026-08-13. That was **wrong**: `stream_block_indices` walks a per-epoch
#: `torch.randperm` seeded from the run seed, so blocks are shuffled within every
#: epoch and the order is seed-dependent. The description is corrected here; no
#: behaviour changed, and both sides of every comparison read this constant.
OPTIMIZER_CLASS = torch.optim.AdamW
OPTIMIZER_ID = OPTIMIZER_CLASS.__name__
LR_SCHEDULE_ID = "cosine to min_lr_frac"
BLOCK_ORDERING_ID = (
    "per-epoch torch.randperm(n_blocks, seed*1000003 + epoch) over the rung's "
    "blocks, walked by the global consumed-block counter")
RESUME_SEMANTICS_ID = ("step counter + RNG state + consumed-block position, "
                       "asserted on restore")
#: The KD chunk the loss uses when a config does not set one. Read through this
#: name everywhere so the manifest cannot record a different default than the
#: loss applied.
KD_CHUNK_DEFAULT = 512
#: EXECUTION-ONLY MEMORY PROBE: the number of optimizer steps, counted from the
#: start of THIS process (a resumed run probes its first steps again), whose
#: per-phase GPU memory is logged as ``memory_probe`` events. Never in the
#: config or its hash: it reads the allocator, it changes no tensor. An
#: out-of-memory error is logged as ``memory_oom`` with the phase it was raised
#: in whether or not the probe is on, so a failed first step says whether the
#: KD computation or the optimizer update exhausted the device.
MEMORY_PROBE_ENV = "AADISTILL_MEMORY_PROBE_STEPS"
#: EXECUTION-ONLY OPTIMIZER IMPLEMENTATION: ``0`` builds AdamW with ``foreach=False``, PyTorch's single-tensor
#: implementation of the same update rule (the same hyperparameters, one group): it holds the temporaries of one
#: parameter at a time, where the multi-tensor (foreach) path allocates, for instance, one copy of every second
#: moment at once in its ``_foreach_sqrt``. ``1`` forces ``foreach=True``. Unset (the default) passes nothing, so
#: PyTorch chooses as before. Never in the config or its hash; when set, the resolved value is logged
#: (``execution_options``) and in `Trainer.execution_record`. No bitwise equality with the other path is claimed on
#: CUDA; on CPU the two are compared in tests/training/test_train.py.
OPTIMIZER_FOREACH_ENV = "AADISTILL_OPTIMIZER_FOREACH"
#: The CUDA caching allocator's own setting, recorded beside it when the process runs with one.
CUDA_ALLOC_CONF_ENV = "PYTORCH_CUDA_ALLOC_CONF"
#: EXECUTION-ONLY GRADIENT HOST OFFLOAD: ``1`` moves the gradients a step's earlier micro-batches accumulated to host
#: memory while each later micro-batch runs its forward and backward, and adds them back right after that backward
#: (`GradHostOffload`). The gradient is then ``g_i + G`` where the in-place accumulation computes ``G + g_i``: one
#: IEEE-754 addition either way, and addition is commutative, so the update rule, the loss, the data order and the
#: training protocol are unchanged. What has been CHECKED is narrower: on CPU, tests/training/test_train.py compares
#: the two paths for a few steps of a small model and finds losses, gradient norms and weights equal bit for bit.
#: No bitwise equality is claimed on CUDA: this trainer does not enable deterministic algorithms, and no controlled
#: GPU comparison of the two paths has been run. What changes by construction is only where the accumulated
#: gradients sit while a later micro-batch's activations are alive: the device no longer holds both, so that
#: forward's peak falls by one copy of the trainable gradients, for one device-to-host and one host-to-device copy of
#: them per step (pinned host memory on CUDA). ``0`` or unset: as before. Never in the config or its hash; logged
#: (``execution_options``) and in `Trainer.execution_record` when set.
GRAD_HOST_OFFLOAD_ENV = "AADISTILL_GRAD_HOST_OFFLOAD"


def optimizer_foreach() -> bool | None:
    """`OPTIMIZER_FOREACH_ENV` as AdamW's ``foreach`` argument: None when unset (nothing passed)."""
    v = os.environ.get(OPTIMIZER_FOREACH_ENV, "").strip()
    if not v:
        return None
    if v in ("0", "1"):
        return v == "1"
    raise ValueError(f"{OPTIMIZER_FOREACH_ENV}={v!r}: expected 0 or 1")


def grad_host_offload() -> bool:
    """`GRAD_HOST_OFFLOAD_ENV` as a flag: False when unset or ``0``."""
    v = os.environ.get(GRAD_HOST_OFFLOAD_ENV, "").strip()
    if v in ("", "0"):
        return False
    if v == "1":
        return True
    raise ValueError(f"{GRAD_HOST_OFFLOAD_ENV}={v!r}: expected 0 or 1")


def execution_options(opt=None) -> dict:
    """The execution-only options this process runs with (`OPTIMIZER_FOREACH_ENV`, `CUDA_ALLOC_CONF_ENV`,
    `GRAD_HOST_OFFLOAD_ENV`), as resolved -- ``foreach`` read off the constructed optimizer; empty when none is set."""
    out: dict = {}
    if optimizer_foreach() is not None:
        out["optimizer_foreach"] = (opt.defaults.get("foreach") if opt is not None else optimizer_foreach())
        out["optimizer_foreach_source"] = OPTIMIZER_FOREACH_ENV
    if os.environ.get(CUDA_ALLOC_CONF_ENV):
        out["cuda_alloc_conf"] = os.environ[CUDA_ALLOC_CONF_ENV]
    if grad_host_offload():
        out["grad_host_offload"] = True
    return out


class GradHostOffload:
    """`GRAD_HOST_OFFLOAD_ENV`: the accumulated gradients of ``params`` held in host memory during a later micro-batch.

    ``stash()`` copies every existing ``.grad`` into a host buffer (one flat buffer per dtype, pinned on CUDA,
    allocated at the first stash and reused), waits for the copies, and sets ``.grad`` to None so the device frees
    it. ``restore()`` brings each stashed gradient back and adds it to the gradient the micro-batch's backward left
    (``g_i + G``; the stashed one itself where the backward left none), so ``.grad`` holds the same values as the
    in-place accumulation ``G + g_i``. Nothing else reads ``.grad`` between the two."""

    def __init__(self, params: list, device) -> None:
        self.params = list(params)
        self.pin = torch.cuda.is_available() and str(device).startswith("cuda")
        self.device = device
        self.views: dict[int, torch.Tensor] = {}
        self.held: list[int] = []

    def _layout(self) -> None:
        by_dtype: dict[torch.dtype, list[int]] = {}
        for k, p in enumerate(self.params):
            by_dtype.setdefault(p.dtype, []).append(k)
        for dtype, ks in by_dtype.items():
            flat = torch.empty(sum(self.params[k].numel() for k in ks), dtype=dtype, device="cpu",
                               pin_memory=self.pin)
            at = 0
            for k in ks:
                n = self.params[k].numel()
                self.views[k] = flat[at : at + n].view(self.params[k].shape)
                at += n

    def stash(self) -> None:
        if self.held:
            raise RuntimeError("GradHostOffload.stash: the previous stash was never restored")
        if not self.views:
            self._layout()
        for k, p in enumerate(self.params):
            if p.grad is not None:
                self.views[k].copy_(p.grad, non_blocking=self.pin)
                self.held.append(k)
        if self.pin and self.held:
            torch.cuda.current_stream(self.device).synchronize()
        for k in self.held:
            self.params[k].grad = None

    def restore(self) -> None:
        for k in self.held:
            p = self.params[k]
            g = self.views[k].to(p.device, non_blocking=self.pin)
            if p.grad is None:
                p.grad = g
            else:
                p.grad.add_(g)
        self.held = []
#: The phases a step runs, in order: each micro-batch's forwards and losses
#: (student, teacher and the KD/CE reduction), its backward; then, only on a
#: step the extra stream joins, that stream's forwards and backwards
#: (`extra_stream`); then the gradient clip (with the parameter monitor before
#: it, when due) and the optimizer update (AdamW allocates its state at the
#: first one).
MEMORY_PHASES = ("forward_loss", "backward", "extra_stream", "clip", "optimizer_step")


def memory_snapshot(device) -> dict:
    """The allocator's current and peak bytes and the driver's free / total, in GiB (``{}`` off CUDA)."""
    if not (torch.cuda.is_available() and str(device).startswith("cuda")):
        return {}
    gib = 2 ** 30
    free, total = torch.cuda.mem_get_info(device)
    return {"allocated_gib": round(torch.cuda.memory_allocated(device) / gib, 3),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / gib, 3),
            "reserved_gib": round(torch.cuda.memory_reserved(device) / gib, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / gib, 3),
            "device_free_gib": round(free / gib, 3), "device_total_gib": round(total / gib, 3)}


def lr_factor(step: int, total_steps: int, warmup_steps: int, min_lr_frac: float) -> float:
    """Linear warmup to 1.0, then cosine decay to min_lr_frac at total_steps."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    if total_steps <= warmup_steps:
        return 1.0
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr_frac + (1.0 - min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * progress))


def epoch_permutation(n_blocks: int, seed: int, epoch: int) -> torch.Tensor:
    g = torch.Generator()
    g.manual_seed(seed * 1_000_003 + epoch)
    return torch.randperm(n_blocks, generator=g)


def stream_block_indices(n_blocks: int, seed: int, start: int, count: int) -> list[int]:
    """Slice [start, start+count) of the infinite deterministic block stream.

    The stream is epoch 0's permutation, then epoch 1's, ... — a pure
    function of (n_blocks, seed), so any position can be re-derived exactly
    from the global consumed-block counter alone (exact resume).
    """
    epoch, pos = divmod(start, n_blocks)
    perm = epoch_permutation(n_blocks, seed, epoch)
    out = []
    for _ in range(count):
        out.append(int(perm[pos]))
        pos += 1
        if pos == n_blocks:
            epoch, pos = epoch + 1, 0
            perm = epoch_permutation(n_blocks, seed, epoch)
    return out


def gradient_share(trainer, n_steps: int = 4) -> dict:
    """Measure the extra stream's share of the gradient, without training.

    A preregistered experiment fixes one `lambda_extra` and runs no sweep.
    That is only safe if
    an obviously mis-scaled weight is caught *before* the run rather than
    inferred from its results — the two are not the same thing, and the second
    is a sweep wearing a disguise.

    So: for a few steps, compute the rollout gradient and the weighted extra
    gradient **separately**, and report the ratio of their norms. No optimizer
    step is taken and the trainer's step counter does not move, so calling this
    leaves the run bit-identical to one that never called it.

    The number to read is `ratio_mean` = ‖∇(λ·KD_extra)‖ / ‖∇(rollout loss)‖.
    A value near zero means the treatment cannot do anything; a value far above
    one means the rollout objective has become the side term and the arm is a
    different experiment from the one preregistered.
    """
    if trainer.extra_cfg is None:
        raise ValueError("no extra stream configured; nothing to compare")
    cfg = trainer.cfg
    bps = cfg["batch"]["blocks_per_step"]
    loss_cfg = cfg["loss"]
    lam = float(trainer.extra_cfg["lambda_extra"])
    rows = []

    def _norm() -> float:
        total = 0.0
        for p in trainer.params:
            if p.grad is not None:
                total += float(p.grad.detach().double().pow(2).sum())
        return total ** 0.5

    was_training = trainer.student.training
    trainer.student.train()
    start_step = trainer.step
    for k in range(n_steps):
        step = start_step + k
        idxs = stream_block_indices(
            trainer.train_ids.shape[0], cfg["seed"], step * bps, bps)
        ids, mask = trainer.train_ids[idxs], trainer.train_mask[idxs]
        content = (None if trainer.train_content is None
                   else trainer.train_content[idxs])
        pos = None if trainer.train_pos is None else trainer.train_pos[idxs]
        ce_total = int(mask[:, 1:].sum()) if loss_cfg["ce_weight"] > 0 else 0
        kd_total = (
            int(prediction_mask(mask, loss_cfg["kd_scope"], content,
                                input_ids=ids, think_ids=trainer.think_ids).sum())
            if trainer.teacher is not None and loss_cfg["kd_weight"] > 0 else 0)

        trainer.opt.zero_grad(set_to_none=True)
        ce_sum, _, kd_sum, _ = trainer._micro_losses(
            ids.to(trainer.device), mask.to(trainer.device),
            None if content is None else content.to(trainer.device),
            None if pos is None else pos.to(trainer.device))
        loss = torch.zeros((), device=trainer.device)
        if ce_total:
            loss = loss + loss_cfg["ce_weight"] * ce_sum / ce_total
        if kd_total:
            loss = loss + loss_cfg["kd_weight"] * kd_sum / kd_total
        if loss.requires_grad:
            loss.backward()
        rollout_norm = _norm()

        trainer.opt.zero_grad(set_to_none=True)
        e_idxs = stream_block_indices(
            trainer.extra_ids.shape[0], int(trainer.extra_cfg["seed"]),
            trainer.extra_cursor(step), int(trainer.extra_cfg["blocks_per_step"]))
        e_ids = trainer.extra_ids[e_idxs].to(trainer.device)
        e_total = int(e_ids.shape[0] * (e_ids.shape[1] - 1))
        e_kd_sum, _ = trainer._extra_micro_kd(e_ids)
        e_loss = lam * e_kd_sum / e_total
        if e_loss.requires_grad:
            e_loss.backward()
        extra_norm = _norm()

        rows.append({
            "step": step,
            "rollout_grad_norm": round(rollout_norm, 6),
            "extra_grad_norm": round(extra_norm, 6),
            "ratio": round(extra_norm / rollout_norm, 6) if rollout_norm else None,
            "rollout_loss": round(float(loss.detach()), 6),
            "extra_kd_mean": round(float(e_kd_sum.detach()) / e_total, 6),
        })

    trainer.opt.zero_grad(set_to_none=True)
    if not was_training:
        trainer.student.eval()
    ratios = [r["ratio"] for r in rows if r["ratio"] is not None]
    return {
        "lambda_extra": lam,
        "n_steps": n_steps,
        "per_step": rows,
        "ratio_mean": round(sum(ratios) / len(ratios), 6) if ratios else None,
        "ratio_min": round(min(ratios), 6) if ratios else None,
        "ratio_max": round(max(ratios), 6) if ratios else None,
    }


def objective_gradient(trainer, step: int, weights: tuple, *, build_unweighted: bool = True,
                       module_points=None) -> dict:
    """The gradient of one optimizer step's objective, measured without training.

    The batch optimizer step ``step`` (0-based) draws (`stream_block_indices`, as `Trainer.step_once`), every
    micro-batch through `Trainer._accumulate` -- the code a training step runs -- with ``weights = (ce_w, kd_w,
    hidden_w)`` instead of the config's: the summed gradient is left in each parameter's ``.grad`` BEFORE any
    clipping. No optimizer step is taken and the step counter, the learning rate and the RNG are not touched; only
    the execution counters advance. ``(0.25, 1, 0)`` is CE + KD alone, ``(0, 0, 1)`` the hidden-state term alone
    (``loss.hidden_state``'s error, weight 1). A fourth weight is ``loss.module_output``'s, over ``module_points``
    (all configured points by default); ``build_unweighted=False`` builds only the weighted terms (`_accumulate`).
    Returns the summed values, the normalizers and the batch's indices."""
    cfg = trainer.cfg
    bps, micro = cfg["batch"]["blocks_per_step"], cfg["batch"]["micro_blocks"]
    loss_cfg = cfg["loss"]
    idxs = stream_block_indices(trainer.train_ids.shape[0], cfg["seed"], step * bps, bps)
    ids, mask = trainer.train_ids[idxs], trainer.train_mask[idxs]
    content = None if trainer.train_content is None else trainer.train_content[idxs]
    pos = None if trainer.train_pos is None else trainer.train_pos[idxs]
    ce_total = int(mask[:, 1:].sum()) if loss_cfg["ce_weight"] > 0 else 0
    kd_total = (
        int(prediction_mask(mask, loss_cfg["kd_scope"], content,
                            input_ids=ids, think_ids=trainer.think_ids).sum())
        if trainer.teacher is not None and loss_cfg["kd_weight"] > 0 else 0)
    trainer.student.train()
    trainer.opt.zero_grad(set_to_none=True)
    acc = trainer._accumulate(bps, micro, ids, mask, content, pos, ce_total, kd_total, tuple(weights),
                              lambda *_a, **_k: None, build_unweighted=build_unweighted, module_points=module_points)
    return {**acc, "ce_total": ce_total, "kd_total": kd_total, "block_indices": [int(i) for i in idxs]}


class NonFiniteTrainingError(RuntimeError):
    """A training step or a checkpoint refused for a non-finite value (module docstring); ``evidence`` is what was
    written to ``nonfinite/step_<n>.json``."""

    def __init__(self, message: str, evidence: dict | None = None):
        super().__init__(message)
        self.evidence = evidence or {}


def write_evidence(path: Path, doc: dict) -> Path:
    """``doc`` as strict JSON at ``path``, whole or not at all (a temporary file, then an atomic rename): a watcher
    copying the directory meanwhile (the save-point mirror's small files) never reads half a record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    os.replace(tmp, path)
    return path


def json_number(x):
    """A float for strict JSON: itself when finite, else its name (``"nan"``, ``"inf"``, ``"-inf"``) -- never a bare
    NaN / Infinity token."""
    x = float(x)
    if math.isfinite(x):
        return x
    return "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf")


def _strict(o):
    """``o`` with every non-finite float replaced by its name (`json_number`): serializable with
    ``allow_nan=False``."""
    if isinstance(o, dict):
        return {str(k): _strict(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_strict(v) for v in o]
    if isinstance(o, float):
        return json_number(o)
    return o


def gradient_geometry(bb: float, mm: float, bm: float, weight: float) -> dict:
    """The comparison of a base gradient g_b and a term's gradient g_m from their float64 Gram entries
    (``bb = ||g_b||^2``, ``mm = ||g_m||^2``, ``bm = <g_b, g_m>``) and the term's weight w: the norms; ``rho =
    ||w g_m|| / ||g_b||``; ``cos = cos(g_b, g_m)``; ``cos_total = cos(g_b, g_b + w g_m)``. A statistic with a zero
    norm in its denominator is ``None`` with its reason (``zero_base_gradient``, ``zero_auxiliary_gradient``,
    ``zero_total_gradient``), a non-finite entry makes every statistic ``None`` with ``nonfinite_gradient``: undefined
    is never written as NaN."""
    w = float(weight)
    out: dict = {"base_norm": None, "aux_norm": None, "rho": None, "cos": None, "cos_total": None, "reasons": {}}
    if not all(math.isfinite(float(v)) for v in (bb, mm, bm)):
        out["reasons"] = {k: "nonfinite_gradient" for k in ("base_norm", "aux_norm", "rho", "cos", "cos_total")}
        return out
    nb, nm = math.sqrt(max(bb, 0.0)), math.sqrt(max(mm, 0.0))
    out["base_norm"], out["aux_norm"] = nb, nm
    if nb > 0:
        out["rho"] = w * nm / nb
    else:
        out["reasons"]["rho"] = "zero_base_gradient"
    if nb > 0 and nm > 0:
        out["cos"] = bm / (nb * nm)
    else:
        out["reasons"]["cos"] = "zero_base_gradient" if nb == 0 else "zero_auxiliary_gradient"
    tot2 = bb + 2.0 * w * bm + w * w * mm
    if nb > 0 and tot2 > 0:
        out["cos_total"] = (bb + w * bm) / (nb * math.sqrt(tot2))
    else:
        out["reasons"]["cos_total"] = "zero_base_gradient" if nb == 0 else "zero_total_gradient"
    if not out["reasons"]:
        out.pop("reasons")
    return out


class JsonlLogger:
    """Append-only jsonl event log (AGENTS.md 3.7). Never overwrites."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **fields) -> dict:
        record = {
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "event": event,
            **{k: v for k, v in fields.items() if v is not None},
        }
        with open(self.path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


class Trainer:
    """Config-driven recovery trainer with exact resume.

    `train_blocks` / `val_blocks` are (input_ids, loss_mask) CPU tensor
    pairs from `build_blocks` (or synthetic ones in tests); batches move to
    `device` per microbatch.
    """

    def __init__(
        self,
        cfg: dict,
        student,
        train_blocks,
        val_blocks=None,
        teacher=None,
        device: str = "cpu",
        out_dir: str | Path | None = None,
        logger: JsonlLogger | None = None,
        extra_val_blocks: dict | None = None,
        think_ids: tuple[int, int] | None = None,
        extra_stream_blocks: tuple | None = None,
        resume_identity: dict | None = None,
    ):
        validate_train_config(cfg)
        loss_cfg = cfg["loss"]
        # What a checkpoint must have been written against besides the config:
        # the caller's identities of the bytes the config only names (the data,
        # the initialization, the trainer code). Saved with every checkpoint and
        # compared exactly on restore, so optimizer state is never resumed onto a
        # different dataset or starting point that kept its path.
        self.resume_identity = dict(resume_identity or {})
        self.kd_support = (topk_kd.training_support(loss_cfg["kd_support"])
                           if "kd_support" in loss_cfg else None)
        if loss_cfg["kd_weight"] > 0 and teacher is None:
            raise ValueError("loss.kd_weight > 0 requires a teacher model")
        # Fail here rather than at the first backward: a run that silently fell
        # back to plain "all" would look like the treatment arm and quietly
        # invalidate the comparison it exists to make.
        if loss_cfg["kd_scope"] == "all_no_think" and think_ids is None:
            raise ValueError(
                "loss.kd_scope 'all_no_think' requires think_ids=(open, close); "
                "resolve them from the tokenizer and pass them to Trainer"
            )
        self.think_ids = think_ids
        if loss_cfg["ce_weight"] <= 0 and loss_cfg["kd_weight"] <= 0:
            raise ValueError("at least one of ce_weight / kd_weight must be > 0")
        self.cfg = cfg
        self.config_sha = sha256_json(cfg)
        # Skip the padding suffix in every forward. It changes no normalizer, no
        # logical block length and no supervised-token count — only the positions
        # actually pushed through the models.
        #
        # Default **off**, deliberately. The two paths agree mathematically but
        # not bitwise: a shorter sequence reorders float32 reductions, and Adam
        # amplifies the resulting ~1e-8 gradient differences on near-zero-gradient
        # components. Defaulting on would silently change what a previously
        # logged config computes, which reproducibility forbids. Opting in per
        # config also changes that config's hash, so the manifest records which
        # path a run took instead of leaving it to the code version.
        self.truncate_padding = bool(cfg["batch"].get("truncate_padding", False))
        # Context strategy, a training-distribution choice; both are supported.
        # "cross_context" (the default, and every logged run's): one causal
        # context per packed sequence, positions continuous, so a later document
        # is conditioned on the earlier ones; teacher and student run on the same
        # composed sequence, so KD compares them on one context. "document_isolated":
        # blocks carry per-document position ids restarting at 0, and both models
        # run with them and no 2-D mask, which makes transformers build a
        # block-diagonal causal mask -- each document is conditioned only on
        # itself, the context its teacher generation had. Declared in the config
        # so its hash records which distribution a run trained on.
        self.context_strategy = cfg["batch"].get("context_strategy", "cross_context")
        self.document_isolation = self.context_strategy == "document_isolated"
        # Token accounting, kept as three distinct quantities so a saving is
        # never confused with a change in how much supervision the run saw.
        self._exec_logical = 0         # cumulative: blocks x logical block length
        self._exec_positions = 0       # cumulative: positions actually forwarded
        self._exec_nonpad = 0          # cumulative: real (non-pad) tokens forwarded
        self._step_positions = 0       # same two, for the current step only
        self._step_nonpad = 0
        self.device = device
        self.out_dir = Path(out_dir) if out_dir is not None else Path(cfg["out_dir"])
        self.logger = logger or JsonlLogger(self.out_dir / "train_log.jsonl")

        self.student = student.to(device)
        self.student.config.use_cache = False
        if cfg.get("gradient_checkpointing"):
            self.student.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.teacher = None
        if teacher is not None:
            self.teacher = teacher.to(device).eval()
            self.teacher.config.use_cache = False
            for p in self.teacher.parameters():
                p.requires_grad_(False)
        if self.kd_support is not None:
            self.student_head = topk_kd.output_head(self.student)
            self.teacher_head = topk_kd.output_head(self.teacher)
        # Hidden-state distillation (`loss.hidden_state`): the student's decoder must hand its logical-layer outputs
        # over from its own loop (`supports_hidden_supervision`), and every pair must name layers both models have.
        self.hidden_cfg = loss_cfg.get("hidden_state")
        self.hidden_pairs = HS.pairs_of(self.hidden_cfg) if self.hidden_cfg else []
        self.hidden_error = self.hidden_cfg["error"] if self.hidden_cfg else None
        self.hidden_width = int(getattr(self.student.config, "hidden_size", 0) or 0)
        self._micro_hidden = None
        if self.hidden_cfg:
            if self.teacher is None:
                raise ValueError("loss.hidden_state needs the online teacher")
            if not getattr(self.student.get_decoder(), "supports_hidden_supervision", False):
                raise ValueError(f"{type(self.student).__name__}'s decoder does not hand over its logical-layer "
                                 "outputs (supports_hidden_supervision); loss.hidden_state cannot be computed")
            n_s = int(self.student.config.num_hidden_layers)
            n_t = len(self.teacher.get_decoder().layers)
            bad = [p for p in self.hidden_pairs if not (p[0] < n_s and p[1] < n_t)]
            if bad:
                raise ValueError(f"loss.hidden_state pairs {bad} name layers outside the student's {n_s} logical "
                                 f"layers or the teacher's {n_t}")
        # The eval-only state probe (`state_probe`): the same hand-over and the same pair rule, no loss.
        self.probe_cfg = self.cfg.get("state_probe")
        self.probe_pairs = HS.pairs_of(self.probe_cfg) if self.probe_cfg else []
        if self.probe_cfg:
            if self.teacher is None:
                raise ValueError("state_probe needs the online teacher")
            if not getattr(self.student.get_decoder(), "supports_hidden_supervision", False):
                raise ValueError(f"{type(self.student).__name__}'s decoder does not hand over its logical-layer "
                                 "outputs (supports_hidden_supervision); state_probe cannot be computed")
            n_s = int(self.student.config.num_hidden_layers)
            n_t = len(self.teacher.get_decoder().layers)
            bad = [p for p in self.probe_pairs if not (p[0] < n_s and p[1] < n_t)]
            if bad:
                raise ValueError(f"state_probe pairs {bad} name layers outside the student's {n_s} logical "
                                 f"layers or the teacher's {n_t}")
        # Module-output distillation (`loss.module_output`): the points' modules come from each model's family
        # adapter (`module_output.resolve`), the targets wait in host buffers leased per micro-batch.
        self.module_cfg = loss_cfg.get("module_output")
        self.module_layout = self.module_buffers = self._micro_module = None
        self._record_module = False
        if self.module_cfg:
            if self.teacher is None:
                raise ValueError("loss.module_output needs the online teacher")
            try:
                self.module_layout = MO.resolve(self.module_cfg, self.student, self.teacher)
            except HS.HiddenStateError as exc:
                raise ValueError(str(exc)) from exc
            #: sized once for the most KD rows a micro-batch can hold (its sequences x their prediction positions)
            self.module_buffers = MO.HostBuffers(
                device, max_rows=int(cfg["batch"]["micro_blocks"]) * (int(cfg["block_len"]) - 1))
            #: the term's implementation identity joins what every checkpoint is bound to: a resume under another
            #: implementation of the term (another objective id, reduction or source) is refused like other data
            self.resume_identity["module_output"] = MO.implementation_identity(self.module_cfg, self.module_layout)
        # Per-step sums of the head-row KD diagnostics (see _row_micro_losses).
        self._step_kd_diag = {"rows": 0, "teacher_tail_mass": 0.0, "target_in_support": 0}

        # LoRA is applied *before* the freeze sweep and the optimizer is built,
        # so the adapter is part of the trainable set from step 0 and never
        # bolted onto a running optimizer.
        self.lora_cfg = (
            LoRAConfig.from_dict(cfg["lora"]) if cfg.get("lora") else None)
        self.lora_modules = (
            apply_lora(self.student, self.lora_cfg) if self.lora_cfg else {})

        self.freeze_report = select_trainable(
            self.student, cfg["trainable_patterns"], self.lora_modules)
        if self.lora_cfg:
            self.freeze_report.update(lora_report(self.lora_modules, self.lora_cfg))
        # One group, one learning rate, one weight decay — for full-rank and
        # LoRA parameters alike. Identical in shape and settings to every run
        # before Experiment 3, so A2 differs from A1 only by the adapter itself.
        self.params = [p for _, p in self.student.named_parameters() if p.requires_grad]
        opt_cfg = cfg["optim"]
        foreach = optimizer_foreach()           #: execution only; unset passes nothing (OPTIMIZER_FOREACH_ENV)
        self.opt = OPTIMIZER_CLASS(
            self.params,
            lr=opt_cfg["lr"],
            betas=tuple(opt_cfg["betas"]),
            eps=opt_cfg["eps"],
            weight_decay=opt_cfg["weight_decay"],
            **({} if foreach is None else {"foreach": foreach}),
        )
        #: execution only (GRAD_HOST_OFFLOAD_ENV): the same gradients, held off the device during later micro-batches
        self.grad_offload = GradHostOffload(self.params, self.device) if grad_host_offload() else None

        # Block tuples are (ids, loss_mask), (ids, loss_mask, content_mask) or,
        # for isolated documents, (ids, loss_mask, content_mask, position_ids);
        # the content mask is present only under padded packing.
        self.train_ids, self.train_mask, self.train_content, self.train_pos = _unpack_blocks(
            train_blocks
        )
        if (self.train_pos is not None) != self.document_isolation:
            raise ValueError(
                "batch.context_strategy must be 'document_isolated' exactly when the blocks "
                "carry position ids: isolated blocks run without them would be conditioned on "
                "their neighbours, and a config that did not say so would not record the "
                "distribution it trained on")
        if self.train_ids.shape[0] == 0:
            raise ValueError("no training blocks")
        self.target_policy = None
        if "exclude_template_prefill" in loss_cfg:
            from ..data.target_policy import drop_template_prefill

            ex = loss_cfg["exclude_template_prefill"]
            self.train_mask, stats = drop_template_prefill(self.train_ids, self.train_mask, **ex)
            if stats["unmatched_runs_after_generation_prompt"]:
                raise ValueError(f"{stats['unmatched_runs_after_generation_prompt']} supervised runs follow the "
                                 "generation prompt without the declared prefill: the template is not the one "
                                 "the policy describes")
            self.target_policy = {"train": stats}
        if val_blocks is not None:
            val_ids, val_mask, val_content, val_pos = _unpack_blocks(val_blocks)
            if (val_pos is not None) != self.document_isolation:
                raise ValueError("validation blocks must match batch.context_strategy")
            # Fixed shuffle so a truncated eval (eval_blocks < all) still
            # samples across groups instead of the first groups alphabetically.
            if self.target_policy is not None:
                from ..data.target_policy import drop_template_prefill

                val_mask, self.target_policy["val"] = drop_template_prefill(
                    val_ids, val_mask, **loss_cfg["exclude_template_prefill"])
            perm = epoch_permutation(val_ids.shape[0], cfg["seed"] + 777, 0)
            self.val_ids, self.val_mask = val_ids[perm], val_mask[perm]
            self.val_content = None if val_content is None else val_content[perm]
            self.val_pos = None if val_pos is None else val_pos[perm]
        else:
            self.val_ids = self.val_mask = self.val_content = self.val_pos = None
        # Named secondary val sets (e.g. the frozen val_v0 alongside a v1
        # mixture's own val split); evaluated and logged next to the primary.
        self.extra_vals: dict[str, tuple] = {}
        for name, blocks in (extra_val_blocks or {}).items():
            ids, mask, content, pos = _unpack_blocks(blocks)
            if (pos is not None) != self.document_isolation:
                raise ValueError(f"extra validation set {name} must match batch.context_strategy")
            perm = epoch_permutation(ids.shape[0], cfg["seed"] + 777, 0)
            self.extra_vals[name] = (
                ids[perm], mask[perm], None if content is None else content[perm],
                None if pos is None else pos[perm],
            )
        if self.extra_vals and self.val_ids is None:
            raise ValueError("extra_val_blocks given but no primary val_blocks")

        # The second stream. Its cursor is a pure function of `step`, exactly
        # like the rollout stream's, so resume restores both from the step
        # counter alone and no dataloader state is ever written.
        self.extra_cfg = cfg.get("extra_stream")
        self.extra_ids = self.extra_content = None
        if self.extra_cfg is not None:
            if extra_stream_blocks is None:
                raise ValueError(
                    "config declares extra_stream but no blocks were passed; "
                    "refusing to run the treatment arm as if it were the "
                    "baseline")
            if self.teacher is None:
                raise ValueError("extra_stream is KD-only and needs a teacher")
            self.extra_ids, self.extra_content = (
                extra_stream_blocks[0], extra_stream_blocks[1])
            if bool((~self.extra_content).any()):
                raise ValueError(
                    "extra stream contains padding; KD position counts would "
                    "stop being exactly (n_blocks x (block_len - 1)) and the "
                    "arms would no longer be budget-matched")
        elif extra_stream_blocks is not None:
            raise ValueError(
                "extra stream blocks passed but the config declares none; the "
                "config hash would not record the treatment")
        self._extra_kd_positions = 0     # cumulative, for the run manifest
        self._extra_forward_tokens = 0
        self.step = 0

    def _autocast(self):
        if self.cfg.get("autocast_bf16"):
            dev_type = "cuda" if str(self.device).startswith("cuda") else "cpu"
            return torch.autocast(device_type=dev_type, dtype=torch.bfloat16)
        return nullcontext()

    def _truncated(self, ids, mask, content, positions):
        """`batch.truncate_padding`: the micro-batch sliced to its non-pad extent (every sequence-aligned tensor
        together); unchanged otherwise."""
        if self.truncate_padding and content is not None:
            extent = nonpad_extent(content)
            if extent < ids.shape[1]:
                ids = ids[:, :extent]
                mask = mask[:, :extent]
                content = content[:, :extent]
                if positions is not None:
                    positions = positions[:, :extent]
        return ids, mask, content, positions

    def micro_teacher(self, ids, mask, content=None, positions=None):
        """The teacher half of one micro-batch of `_micro_losses` under ``loss.kd_support`` (`_teacher_rows`), on the
        same truncated inputs and without the execution accounting: a step whose hidden-state error needs the whole
        step's layer energies (``layer_relative_squared_error_v1``) runs every micro-batch's teacher half first."""
        ids, mask, content, positions = self._truncated(ids, mask, content, positions)
        return self._teacher_rows(ids, mask, content, {} if positions is None else {"position_ids": positions})

    def _micro_losses(
        self, ids: torch.Tensor, mask: torch.Tensor, content: torch.Tensor | None = None,
        positions: torch.Tensor | None = None, teacher_rows=None, layer_energy=None, *,
        head: bool = True, hidden: bool = True, module_points=None,
    ):
        """Forward one microbatch; returns (ce_sum, ce_n, kd_sum, kd_n).

        ``module_points`` (head-row path, ``loss.module_output``): the configured points this forward builds the
        module-output term for -- all of them (None), none (``()``) or a subset (the coefficient diagnostic's
        passes); the term is left in ``self._micro_module`` (`module_output.ModuleSupervision`).

        ``head`` / ``hidden`` False (head-row path only; `_accumulate`'s ``build_unweighted=False``): the CE / KD sums
        (returned as graph-free zeros) or the hidden-state term are not built at all, so no graph of a term weighted 0
        exists; the student's forward is the same either way.

        With `batch.truncate_padding` the microbatch is sliced to its non-pad
        extent before either model runs. Every sequence-aligned tensor is sliced
        together — `input_ids`, the CE mask and the content mask — so positions
        stay aligned; there is no separate attention mask or label tensor in this
        trainer (targets are `input_ids` shifted, and padding is excluded by the
        masks rather than by an attention mask).

        The logical block length is unchanged: `mask`/`content` past the extent
        are all False, so the CE and KD normalizers computed by the caller from
        the *full* masks are the same numbers this path produces. Only the work
        disappears.
        """
        loss_cfg = self.cfg["loss"]
        n_blocks, logical_len = ids.shape[0], ids.shape[1]
        nonpad = int(content.sum()) if content is not None else n_blocks * logical_len
        ids, mask, content, positions = self._truncated(ids, mask, content, positions)
        fwd = {} if positions is None else {"position_ids": positions}
        # Accounted in both paths so the two are directly comparable.
        executed = int(ids.shape[0] * ids.shape[1])
        self._exec_logical += n_blocks * logical_len
        self._exec_positions += executed
        self._exec_nonpad += nonpad
        self._step_positions += executed
        self._step_nonpad += nonpad
        if self.kd_support is not None:
            return self._row_micro_losses(ids, mask, content, fwd, teacher_rows, layer_energy, head=head,
                                          hidden=hidden, module_points=module_points)
        if teacher_rows is not None or layer_energy is not None:
            raise ValueError("a precomputed teacher half exists only on the head-row path (loss.kd_support)")
        if not (head and hidden):
            raise ValueError("a term is left unbuilt only on the head-row path (loss.kd_support)")
        with self._autocast():
            logits = self.student(ids, **fwd).logits
        ce_sum, ce_n = masked_ce(logits, ids, mask)
        kd_sum, kd_n = torch.zeros((), device=ids.device), 0
        if self.teacher is not None and loss_cfg["kd_weight"] > 0:
            with torch.no_grad(), self._autocast():
                t_logits = self.teacher(ids, **fwd).logits
            kd_sum, kd_n = kd_forward_kl(
                logits,
                t_logits,
                prediction_mask(mask, loss_cfg["kd_scope"], content,
                                input_ids=ids, think_ids=self.think_ids),
                loss_cfg["kd_temperature"],
                chunk=loss_cfg.get("kd_chunk", KD_CHUNK_DEFAULT),
            )
        return ce_sum, ce_n, kd_sum, kd_n

    def _row_micro_losses(self, ids, mask, content, fwd, teacher_rows=None, layer_energy=None, *, head=True,
                          hidden=True, module_points=None):
        """`_micro_losses` under `loss.kd_support`: only the loss's rows reach either head.

        Both backbones run the whole sequence; the CE rows (the loss mask) and the
        KD rows (`prediction_mask` under `kd_scope`) are selected from the final
        hidden states, their union is projected through each model's own output
        head in blocks, and the teacher keeps only its Top-K sketch. The CE and KD
        sums, and the counts the caller normalizes by, are those of the full-logit
        path for the same rows; KD is the reference-Top-K + tail KL, not the
        full-vocabulary one (`topk_kd`).

        The teacher half (`_teacher_rows`) runs here unless the caller ran it already (``teacher_rows``, the same
        micro-batch's, from `micro_teacher`); ``layer_energy`` is the step's per-layer target energy a
        ``layer_relative_squared_error_v1`` term is divided by (`hidden_state.layer_energy`).
        """
        self._micro_hidden = self._micro_module = None
        t = (self._teacher_rows(ids, mask, content, fwd, hidden=hidden, module_points=module_points)
             if teacher_rows is None else teacher_rows)
        if t is None:
            zero = torch.zeros((), device=ids.device)
            return zero, 0, zero, 0
        return self._student_rows(ids, fwd, t, layer_energy, head=head, hidden=hidden)

    def _teacher_rows(self, ids, mask, content, fwd, *, hidden: bool = True, module_points=None):
        """The teacher half of `_row_micro_losses`: the rows, the teacher's Top-K sketch and, under
        ``loss.hidden_state`` (unless ``hidden`` is False), its layer outputs at the KD rows (no graph). None when the
        micro-batch has no row."""
        loss_cfg = self.cfg["loss"]
        ce_pos = (mask[:, 1:].bool() if loss_cfg["ce_weight"] > 0
                  else torch.zeros_like(mask[:, 1:], dtype=torch.bool))
        kd_pos = prediction_mask(mask, loss_cfg["kd_scope"], content,
                                 input_ids=ids, think_ids=self.think_ids).bool()
        rows = ce_pos | kd_pos
        if not bool(rows.any()):
            return None
        chunk = loss_cfg.get("kd_chunk", KD_CHUNK_DEFAULT)
        temperature = float(loss_cfg["kd_temperature"])
        h_rows = hidden_targets = module_targets = None
        module_built = self.module_layout.built(module_points) if self.module_cfg else ()
        with torch.no_grad(), self._autocast():
            if module_built:
                #: the teacher's module outputs at the KD rows, taken in the same forward its head rows come from;
                #: they wait in the host buffers this micro-batch now leases (released by `_release_module`)
                with MO.capture_teacher(self.module_layout, HS.flat_rows(kd_pos), self.module_buffers,
                                        points=module_built, record=self._record_module) as module_targets:
                    t_hidden = topk_kd.head_rows(self.teacher, ids, rows, **fwd)
            elif self.hidden_cfg and hidden:
                #: the teacher's layer outputs at the KD rows, taken in the same forward its head rows come from
                h_rows = HS.flat_rows(kd_pos)
                with HS.capture_layer_outputs(self.teacher, HS.teacher_layers(self.hidden_pairs), h_rows) as got:
                    t_hidden = topk_kd.head_rows(self.teacher, ids, rows, **fwd)
                hidden_targets = {s: got[t] for s, t in self.hidden_pairs}
            else:
                t_hidden = topk_kd.head_rows(self.teacher, ids, rows, **fwd)
            sketch = topk_kd.teacher_sketch(self.teacher_head, t_hidden,
                                            top_k=int(self.kd_support.top_k),
                                            temperature=temperature, chunk=chunk)
        del t_hidden
        return SimpleNamespace(ce_pos=ce_pos, kd_pos=kd_pos, rows=rows, targets=ids[:, 1:][rows], sketch=sketch,
                               h_rows=h_rows, hidden_targets=hidden_targets, module_targets=module_targets)

    def _student_rows(self, ids, fwd, t, layer_energy=None, *, head: bool = True, hidden: bool = True):
        """The student half of `_row_micro_losses` on the teacher half ``t``: (ce_sum, ce_n, kd_sum, kd_n). ``head``
        False: the CE / KD sums are not built (graph-free zeros); ``hidden`` False: the hidden-state term is not
        built."""
        loss_cfg = self.cfg["loss"]
        chunk = loss_cfg.get("kd_chunk", KD_CHUNK_DEFAULT)
        temperature = float(loss_cfg["kd_temperature"])
        ce_pos, kd_pos, rows, targets, sketch = t.ce_pos, t.kd_pos, t.rows, t.targets, t.sketch
        supervision, student_kw = None, {}
        t.hidden_targets = t.hidden_targets if hidden else None
        if self.hidden_cfg and hidden:
            if self.hidden_error == HS.LAYER and layer_energy is None:
                if torch.is_grad_enabled():
                    raise ValueError(f"{HS.LAYER} needs the step's layer energies before any backward "
                                     "(hidden_state.layer_energy over every micro-batch's teacher half)")
                layer_energy = HS.layer_energy([t.hidden_targets])     #: validation: this forward's own rows
            supervision = HS.HiddenSupervision(t.h_rows, t.hidden_targets, error=self.hidden_error,
                                               layer_energy=layer_energy,
                                               record_states=getattr(self, "_record_states", False))
            t.hidden_targets = None                  #: from here the supervision (then the graph) holds them
            student_kw = {"hidden_supervision": supervision}
        kd_rows = kd_pos[rows]
        msup = None
        if getattr(t, "module_targets", None) is not None:
            msup = MO.ModuleSupervision(t.module_targets, record_rows=self._record_module)
            t.module_targets = None                  #: from here the supervision (then the graph) holds them
            self._micro_module = msup                #: released by the caller (`_release_module`), even on failure
        with self._autocast(), (msup.attach() if msup is not None else nullcontext()):
            s_hidden = topk_kd.head_rows(self.student, ids, rows, **fwd, **student_kw)
        if supervision is not None:
            supervision.finish()
            self._micro_hidden = supervision
        if msup is not None:
            msup.finish()
        if not head:
            #: CE and KD weighted 0 (the monitor's auxiliary pass): not built, so no graph of them outlives anything;
            #: the rows' final states (``s_hidden``) are dropped with this frame, before the backward
            zero = torch.zeros((), device=ids.device)
            return zero, int(ce_pos.sum()), zero, int(kd_pos.sum())
        with self._autocast():
            ce_sum, kd_sum = topk_kd.topk_tail_losses(
                self.student_head, s_hidden, sketch, targets, ce_pos[rows], kd_rows,
                temperature=temperature, chunk=chunk)
        with torch.no_grad():
            n_kd = int(kd_rows.sum())
            if n_kd:
                d = self._step_kd_diag
                d["rows"] += n_kd
                d["teacher_tail_mass"] += float(sketch.tail_log_prob[kd_rows].exp().sum())
                d["target_in_support"] += int(
                    (sketch.support_indices[kd_rows] == targets[kd_rows, None]).any(-1).sum())
        return ce_sum, int(ce_pos.sum()), kd_sum, int(kd_pos.sum())

    def _monitor_due(self, step: int) -> bool:
        mon = self.cfg.get("monitor")
        return mon is not None and step % int(mon["every"]) == 0

    # ---- the read-only gradient monitor (`gradient_monitor`) ------------------------------------------------------

    def _gradient_monitor_due(self, step: int) -> bool:
        gm = self.cfg.get("gradient_monitor")
        return gm is not None and int(step) in set(int(x) for x in gm["steps"])

    def _monitor_snapshot(self) -> dict:
        """What a read-only measurement must hand back exactly: the RNG streams and every counter `_micro_losses`
        and `_accumulate` advance (the step counter, the data position, the learning rate and the optimizer state
        are not touched by the measurement at all)."""
        snap = {"rng": torch.get_rng_state(),
                "counters": {k: getattr(self, k) for k in ("_exec_logical", "_exec_positions", "_exec_nonpad",
                                                           "_step_positions", "_step_nonpad") if hasattr(self, k)},
                "kd_diag": dict(self._step_kd_diag), "training": self.student.training,
                "memory_phase": getattr(self, "_memory_phase", None)}
        if str(self.device).startswith("cuda") and torch.cuda.is_available():
            snap["cuda_rng"] = torch.cuda.get_rng_state_all()
        return snap

    def _monitor_restore(self, snap: dict) -> None:
        self.opt.zero_grad(set_to_none=True)
        self._micro_hidden = None
        self._release_module()
        self._record_states = False
        torch.set_rng_state(snap["rng"])
        if "cuda_rng" in snap:
            torch.cuda.set_rng_state_all(snap["cuda_rng"])
        for k, v in snap["counters"].items():
            setattr(self, k, v)
        self._step_kd_diag = snap["kd_diag"]
        self._memory_phase = snap["memory_phase"]
        self.student.train(snap["training"])

    def _monitor_pass(self, ids, mask, content, pos, ce_total, kd_total, weights) -> dict:
        bps, micro = self.cfg["batch"]["blocks_per_step"], self.cfg["batch"]["micro_blocks"]
        self.opt.zero_grad(set_to_none=True)
        #: neither pass builds the term it weighs 0 (`_accumulate`): no graph of it is held through the backward
        return self._accumulate(bps, micro, ids, mask, content, pos, ce_total, kd_total, weights,
                                lambda *_a, **_k: None, build_unweighted=False)

    def gradient_monitor_batch(self, block_indices: list[int]) -> dict:
        """One fixed batch's measurement (read-only; `gradient_monitor`). Two passes of the training step's own
        accumulation (`_accumulate`) at the current weights, each building only the terms it weighs: the base
        objective's gradient g_b (``ce_weight x CE + kd_weight x KD``), staged tensor by tensor in host memory and
        dropped from the device; then the hidden-state term's g_m (weight 1, its per-layer states recorded). Each
        trainable tensor -- a shared block's parameter once, as `named_parameters` lists it -- gives its float64 Gram
        entries against the staged copy (one tensor on the device at a time). No optimizer step; the caller restores
        the RNG and the counters."""
        loss_cfg, gm = self.cfg["loss"], self.cfg["gradient_monitor"]
        n = int(self.train_ids.shape[0])
        if any(not 0 <= int(i) < n for i in block_indices):
            raise ValueError(f"gradient_monitor block indices {block_indices} outside the {n} training sequences")
        idxs = [int(i) for i in block_indices]
        ids, mask = self.train_ids[idxs], self.train_mask[idxs]
        content = None if self.train_content is None else self.train_content[idxs]
        pos = None if self.train_pos is None else self.train_pos[idxs]
        ce_total = int(mask[:, 1:].sum()) if loss_cfg["ce_weight"] > 0 else 0
        kd_total = int(prediction_mask(mask, loss_cfg["kd_scope"], content, input_ids=ids,
                                       think_ids=self.think_ids).sum())
        lam = float(self.hidden_cfg["weight"])
        named = [(nm, q) for nm, q in self.student.named_parameters() if q.requires_grad]
        self.student.train()
        base = self._monitor_pass(ids, mask, content, pos, ce_total, kd_total,
                                  (loss_cfg["ce_weight"], loss_cfg["kd_weight"], 0.0))
        staged = {nm: (None if q.grad is None else q.grad.detach().to("cpu", copy=True)) for nm, q in named}
        self.opt.zero_grad(set_to_none=True)
        self._record_states = True
        aux = self._monitor_pass(ids, mask, content, pos, ce_total, kd_total, (0.0, 0.0, 1.0))
        self._record_states = False
        block_re = re.compile(gm["block_pattern"])
        cats = {k: re.compile(v) for k, v in gm["categories"].items()}
        whole = [0.0, 0.0, 0.0]
        by_block: dict[str, list[float]] = {}
        by_cat: dict[str, list[float]] = {}
        nonfinite = []
        for nm, q in named:
            gb, gmv = staged.pop(nm), q.grad
            if gb is None and gmv is None:
                continue
            with torch.no_grad():
                #: one tensor's float64 copies at a time (at most 2 x 8 bytes per element of the largest tensor)
                a = (gb.to(q.device) if gb is not None else torch.zeros_like(q)).reshape(-1).double()
                b = (gmv.detach() if gmv is not None else torch.zeros_like(q)).reshape(-1).double()
                e = torch.stack([torch.dot(a, a), torch.dot(b, b), torch.dot(a, b)]).tolist()
                del a, b
            q.grad = None
            if not all(math.isfinite(x) for x in e):
                nonfinite.append(nm)
            mb = block_re.search(nm)
            blk = mb.group(1) if mb else "none"
            cat = next((k for k, r in cats.items() if r.search(nm)), "other")
            for acc_, key in ((whole, None), (by_block, blk), (by_cat, cat)):
                tgt = acc_ if key is None else acc_.setdefault(key, [0.0, 0.0, 0.0])
                for j in range(3):
                    tgt[j] += e[j]
        del staged
        self.opt.zero_grad(set_to_none=True)

        def geo(v):
            return gradient_geometry(v[0], v[1], v[2], lam)

        def shares(parts):
            return {k: {"base_sq_share": (v[0] / whole[0]) if whole[0] > 0 else None,
                        "aux_sq_share": (v[1] / whole[1]) if whole[1] > 0 else None, **geo(v)}
                    for k, v in sorted(parts.items(), key=lambda kv: (len(kv[0]), kv[0]))}

        h_total = aux["hidden_total"] or 0
        layers = {}
        rows = int(aux["hidden_rows"] or 0)
        sums = {int(k): float(v) for k, v in aux["hidden_by_layer"].items()}
        tot = sum(sums.values())
        for k, v in sorted(aux["hidden_states_by_layer"].items()):
            layers[str(k)] = {**{f: (v[j] / rows if rows else None) for j, f in enumerate(HS.STATE_FIELDS)},
                              "direct_aux_share": (sums.get(int(k), 0.0) / tot) if tot > 0 else None}
        #: CE and KD from the base pass, the hidden-state term from the auxiliary pass (each pass builds only its own)
        mse = aux["hidden"] / h_total if h_total else None
        ce = base["ce"] / ce_total if ce_total else None
        kd = base["kd"] / kd_total if kd_total else None
        return {"block_indices": idxs, "ce_targets": ce_total, "kd_positions": kd_total,
                "losses": {"ce": ce, "kd": kd, "mse": mse,
                           "weighted": {"ce": None if ce is None else float(loss_cfg["ce_weight"]) * ce,
                                        "kd": None if kd is None else float(loss_cfg["kd_weight"]) * kd,
                                        "mse": None if mse is None else lam * mse}},
                "whole": geo(whole), "blocks": shares(by_block), "categories": shares(by_cat),
                "logical_layers": layers, "rows": rows, "nonfinite_tensors": nonfinite}

    def gradient_monitor(self) -> dict:
        """The read-only measurement at this optimizer step (`gradient_monitor`, after the step's update and before
        anything else reads the gradients): every configured batch through `gradient_monitor_batch`, then the RNG
        streams and the counters handed back exactly, the gradients dropped. The step counter, the data position, the
        learning rate, the parameters and the optimizer state are never written. Logged as one ``gradient_monitor``
        event in strict JSON (an undefined statistic is null with its reason, never NaN)."""
        gm = self.cfg["gradient_monitor"]
        snap = self._monitor_snapshot()
        t0 = time.time()
        cuda = str(self.device).startswith("cuda") and torch.cuda.is_available()
        peak_before = torch.cuda.max_memory_allocated() if cuda else None
        out = {"step": int(self.step), "weight": float(self.hidden_cfg["weight"]), "batches": {}}
        try:
            for b in gm["batches"]:
                try:
                    out["batches"][b["name"]] = self.gradient_monitor_batch(b["block_indices"])
                except (NonFiniteTrainingError, HS.NonFiniteHiddenState) as exc:
                    #: a read-only measurement's numeric failure is recorded, never a training decision
                    out["batches"][b["name"]] = {"block_indices": b["block_indices"], "failed": str(exc)[:2000],
                                                 "evidence": getattr(exc, "evidence", None)}
                finally:
                    self.opt.zero_grad(set_to_none=True)
        finally:
            self._monitor_restore(snap)
        out["seconds"] = round(time.time() - t0, 2)
        if cuda:
            peak_after = torch.cuda.max_memory_allocated()
            out["memory"] = {"peak_allocated_gib_before": round(peak_before / 2**30, 3),
                             "peak_allocated_gib_after": round(peak_after / 2**30, 3),
                             "raised_the_peak": bool(peak_after > peak_before),
                             "allocated_gib_after": round(torch.cuda.memory_allocated() / 2**30, 3)}
        clean = _strict(out)
        json.dumps(clean, allow_nan=False)
        self.logger.log("gradient_monitor", **clean)
        return clean

    @torch.no_grad()
    def _param_stats(self) -> dict:
        """Per monitored group: parameters, mean, mean |x|, max |x|, gradient norm before clipping."""
        out = {}
        for name, pattern in self.cfg["monitor"]["groups"].items():
            ps = [p for n, p in self.student.named_parameters() if re.search(pattern, n)]
            if not ps:
                raise ValueError(f"monitor group {name!r} ({pattern}) matches no parameter")
            flat = torch.cat([p.detach().double().flatten() for p in ps])
            grads = [p.grad.detach().double().pow(2).sum() for p in ps if p.grad is not None]
            out[name] = {"parameters": int(flat.numel()), "mean": float(flat.mean()),
                         "mean_abs": float(flat.abs().mean()), "max_abs": float(flat.abs().max()),
                         "grad_norm": float(torch.stack(grads).sum().sqrt()) if grads else None}
        return out

    def _extra_micro_kd(self, ids: torch.Tensor):
        """Forward one extra-stream microbatch; returns (kd_sum, kd_n).

        CE is not computed at all — not masked to zero, not weighted to zero,
        not present. A zero-weight CE term would still build a graph, still cost
        a softmax over a 150k vocabulary, and still leave a reader wondering
        whether the supervised budget moved. It did not: this stream contributes
        KD and nothing else.

        The stream is dense, so `kd_n` is exactly `blocks * (block_len - 1)` and
        needs no mask machinery.
        """
        with self._autocast():
            s_logits = self.student(ids).logits
        with torch.no_grad(), self._autocast():
            t_logits = self.teacher(ids).logits
        pos = torch.ones(ids.shape[0], ids.shape[1] - 1, dtype=torch.bool,
                         device=ids.device)
        kd_sum, kd_n = kd_forward_kl(
            s_logits, t_logits, pos, self.cfg["loss"]["kd_temperature"],
            chunk=self.cfg["loss"].get("kd_chunk", KD_CHUNK_DEFAULT))
        self._extra_forward_tokens += int(ids.numel())
        return kd_sum, kd_n

    def extra_active(self, step: int) -> bool:
        """Is the extra stream present on this optimizer step?

        A pure function of the step index, so the cadence is auditable from the
        config and reproduces exactly on resume.
        """
        if self.extra_cfg is None:
            return False
        return step % int(self.extra_cfg["every_n_steps"]) == 0

    def extra_cursor(self, step: int) -> int:
        """Position in the extra stream at the start of `step`.

        Counts only the steps on which the stream was active, so a cadence
        greater than one still consumes a contiguous prefix of the stream
        rather than skipping through it.
        """
        extra = self.extra_cfg
        return (step // int(extra["every_n_steps"])) * int(extra["blocks_per_step"])

    def planned_extra_kd_positions(self) -> int:
        """The exact extra-KD budget this config will consume, known at step 0.

        Preregistration states this number; the run's `run_end` reports what it
        actually consumed. They must agree, and a test asserts they do — a
        budget that is only knowable afterwards is not a preregistered budget.
        """
        if self.extra_cfg is None:
            return 0
        extra = self.extra_cfg
        total = int(self.cfg["schedule"]["total_steps"])
        every = int(extra["every_n_steps"])
        active = (total + every - 1) // every
        return (active * int(extra["blocks_per_step"])
                * (int(self.extra_ids.shape[1]) - 1))

    def _extra_pass(self) -> dict:
        """Accumulate the extra-KD gradient into the current step.

        Called after the rollout microbatches and before `clip_grad_norm_`, so
        the two contributions land in one update. **The normalizer is the extra
        stream's own token count**, never a pooled one: a single global mean
        over both streams would make each stream's effective weight depend on
        the other's packing efficiency, and the rollout pack is 72% padding at
        this rung. Two streams, two means, two declared weights.
        """
        extra = self.extra_cfg
        bps = int(extra["blocks_per_step"])
        micro = int(extra.get("micro_blocks", 1))
        idxs = stream_block_indices(
            self.extra_ids.shape[0], int(extra["seed"]),
            self.extra_cursor(self.step), bps)
        ids = self.extra_ids[idxs]
        total = int(ids.shape[0] * (ids.shape[1] - 1))
        acc = 0.0
        for i in range(0, bps, micro):
            mids = ids[i : i + micro].to(self.device)
            kd_sum, _ = self._extra_micro_kd(mids)
            loss = float(extra["lambda_extra"]) * kd_sum / total
            if loss.requires_grad:
                loss.backward()
            acc += float(kd_sum.detach())
        self._extra_kd_positions += total
        return {
            "extra_kd": round(acc / total, 6) if total else None,
            "extra_kd_positions": total,
            "extra_blocks": bps,
            "extra_forward_tokens": int(ids.numel()),
            "extra_block_indices": idxs,
        }

    def step_once(self) -> dict:
        """One optimizer step over blocks_per_step blocks (grad accumulation)."""
        cfg = self.cfg
        bps = cfg["batch"]["blocks_per_step"]
        micro = cfg["batch"]["micro_blocks"]
        loss_cfg, sched = cfg["loss"], cfg["schedule"]
        idxs = stream_block_indices(
            self.train_ids.shape[0], cfg["seed"], self.step * bps, bps
        )
        ids, mask = self.train_ids[idxs], self.train_mask[idxs]
        content = None if self.train_content is None else self.train_content[idxs]
        pos = None if self.train_pos is None else self.train_pos[idxs]
        # Normalizers are known from the masks alone, so microbatch losses can
        # be scaled exactly before backward (sum over micro = true step mean).
        ce_total = int(mask[:, 1:].sum()) if loss_cfg["ce_weight"] > 0 else 0
        kd_total = (
            int(prediction_mask(mask, loss_cfg["kd_scope"], content,
                                input_ids=ids, think_ids=self.think_ids).sum())
            if self.teacher is not None and loss_cfg["kd_weight"] > 0
            else 0
        )
        # A pure function of `step`, which is why the checkpoint needs no
        # separate scheduler state. It reaches the optimizer's `param_groups`
        # only in `_step_body`, after every finiteness check.
        lr = cfg["optim"]["lr"] * lr_factor(
            self.step, sched["total_steps"], sched["warmup_steps"], sched["min_lr_frac"]
        )

        probe = self._memory_probe_due()
        phases: list[dict] = []

        def mark(phase: str, micro: int | None = None) -> None:
            self._memory_phase = (phase, micro)
            if probe:
                phases.append({"after": phase, "micro": micro, **memory_snapshot(self.device)})

        step_no = self.step + 1
        extra = self.extra_active(self.step)
        try:
            out = self._step_body(cfg, bps, micro, loss_cfg, ids, mask, content, pos,
                                  ce_total, kd_total, lr, mark)
        except torch.cuda.OutOfMemoryError:
            phase, at = getattr(self, "_memory_phase", (None, None))
            running = self._next_phase(phase, at, n_micro=len(range(0, bps, micro)), extra=extra)
            self.logger.log("memory_oom", step=step_no, phase_in_progress=running,
                            last_completed_phase=phase, micro=at, **memory_snapshot(self.device))
            raise
        if probe:
            self._memory_probes_done += 1
            self.logger.log("memory_probe", step=self.step, phases=phases)
        return out

    def _memory_probe_due(self) -> bool:
        if not hasattr(self, "_memory_probes_done"):
            import os
            self._memory_probes_done = 0
            self._memory_probe_steps = int(os.environ.get(MEMORY_PROBE_ENV, "0") or 0)
        return self._memory_probes_done < self._memory_probe_steps

    @staticmethod
    def _next_phase(done: str | None, micro: int | None, *, n_micro: int, extra: bool) -> str:
        """The phase that was running when an error came after ``done`` in micro-batch ``micro`` of ``n_micro``:
        a backward is followed by the next micro-batch's forward, after the last one by the extra stream on a step it
        joins, else by the clip."""
        if done is None:
            return MEMORY_PHASES[0]
        if done == "backward":
            if micro is not None and micro + 1 < n_micro:
                return "forward_loss"
            return "extra_stream" if extra else "clip"
        return {"forward_loss": "backward", "extra_stream": "clip", "clip": "optimizer_step",
                "optimizer_step": "after the optimizer step"}[done]

    def _release_module(self) -> None:
        """The micro-batch's module-output supervision dropped and the host buffers returned (idempotent; also after
        a failure, so the next micro-batch's lease is never refused for an earlier one's)."""
        if self._micro_module is not None:
            self._micro_module.release()
        self._micro_module = None
        if self.module_buffers is not None:
            self.module_buffers.release()

    def _accumulate(self, bps, micro, ids, mask, content, pos, ce_total, kd_total, weights, mark, *,
                    build_unweighted: bool = True, module_points=None) -> dict:
        """Every micro-batch's forward and backward of one optimizer step's batch, the gradients summed in ``.grad``:
        ``ce_w x CE / ce_total + kd_w x KD / kd_total + hidden_w x L_hidden`` for ``weights = (ce_w, kd_w,
        hidden_w)``; a term whose weight is 0 is not added (its graph never reaches the backward). `step_once` calls
        it with the config's weights; `objective_gradient` with others, and then takes no step. Returns the summed
        CE / KD / hidden values and the hidden term's normalizer (`hidden_state.step_normalizer`).

        ``layer_relative_squared_error_v1`` divides by the WHOLE step's layer energies: every micro-batch's teacher
        half (`micro_teacher`: its Top-K sketch and layer targets, no graph) runs first, the energies are summed, and
        each micro-batch's student half then runs on its own teacher half; nothing of a micro-batch's graph waits for
        another's, and its teacher half is released after its backward.

        ``build_unweighted=False`` (the gradient monitor's passes, head-row path): a term weighted 0 is not built at
        all -- the CE / KD sums when both weigh 0, the hidden-state term when it weighs 0 -- so no graph exists that
        the backward would leave alive (the weighted terms' gradient is the same: the student's forward is). Training
        (`step_once`) builds every term, as `objective_gradient` does.

        A fourth weight (``loss.module_output``'s) adds ``module_w x L_aux`` over ``module_points`` (all configured
        points by default; the point weights stay the configured ones, so a pass over one point measures that point's
        share of ``L_aux``); each micro-batch's host buffers are returned after its backward, or on any failure.

        With ``loss.module_output.diagnose_excluded`` the excluded terms' errors (measured without a graph) come back
        in ``module_diagnosed_by_term``, summed over the micro-batches like the built terms, and only there:
        ``module_by_term``, ``module`` and a micro-batch's non-finite evidence stay the optimized term's (as without
        the key), and the key is absent without diagnostics -- also under an implementation of the term that has none
        (an earlier `module_output` run through this trainer to compare it: no ``diagnosed`` to read)."""
        ce_w, kd_w, hidden_w = weights[:3]
        module_w = float(weights[3]) if len(weights) > 3 else 0.0
        head, hidden = (True, True) if build_unweighted else (bool(ce_w or kd_w), bool(hidden_w))
        mpoints = (() if not self.module_cfg else self.module_layout.built(module_points)
                   if (build_unweighted or module_w) else ())
        module_total = MO.step_normalizer(kd_total) if mpoints and kd_total else 0
        module_acc, module_by_term, module_rows, module_records = 0.0, {}, 0, []
        module_diagnosed = {}
        self._step_positions = self._step_nonpad = 0
        self._step_kd_diag = {"rows": 0, "teacher_tail_mass": 0.0, "target_in_support": 0}
        ce_acc = kd_acc = 0.0
        #: the hidden-state term's step normalizer, known before any forward (`hidden_state.step_normalizer`)
        hidden_total = (HS.step_normalizer(self.hidden_error, len(self.hidden_pairs), kd_total, self.hidden_width)
                        if self.hidden_cfg and kd_total else 0)
        hidden_acc, hidden_by_layer, hidden_sq, hidden_energy = 0.0, {}, {}, {}
        hidden_states, hidden_rows = {}, 0
        starts = list(range(0, bps, micro))

        def part(x, i):
            return None if x is None else x[i : i + micro].to(self.device)

        teachers, layer_energy = [None] * len(starts), None
        if self.hidden_cfg and self.hidden_error == HS.LAYER and hidden:
            teachers = [self.micro_teacher(part(ids, i), part(mask, i), part(content, i), part(pos, i))
                        for i in starts]
            layer_energy = HS.layer_energy([t.hidden_targets for t in teachers if t is not None])
        for k, i in enumerate(starts):
            #: GRAD_HOST_OFFLOAD_ENV: the earlier micro-batches' gradients wait in host memory until this backward ends
            stashed = self.grad_offload is not None and i > 0
            if stashed:
                self.grad_offload.stash()
            mids = ids[i : i + micro].to(self.device)
            mmask = mask[i : i + micro].to(self.device)
            mcontent = (
                None if content is None else content[i : i + micro].to(self.device)
            )
            mpos = None if pos is None else pos[i : i + micro].to(self.device)
            try:
                self._micro_step(k, i, micro, mids, mmask, mcontent, mpos, teachers, layer_energy, head, hidden,
                                 mpoints, stashed, ce_total, kd_total, hidden_total, module_total, weights, mark)
                ce_sum, kd_sum, sup, msup = self._micro_out
                self._micro_out = None
                ce_acc += float(ce_sum.detach())
                kd_acc += float(kd_sum.detach())
                if msup is not None:
                    module_rows += msup.rows
                    for k2, v in msup.by_term.items():
                        module_by_term[k2] = module_by_term.get(k2, 0.0) + v
                        module_acc += self.module_layout.weights[k2[1]] * v
                    for k2, v in getattr(msup, "diagnosed", {}).items():
                        module_diagnosed[k2] = module_diagnosed.get(k2, 0.0) + v
                    if msup.record_rows:
                        module_records.append({"rows": msup.rows, "per_row": msup.per_row,
                                               "energies": msup.t.energies})
                if sup is not None and sup.loss_sum is not None:
                    hidden_acc += float(sup.loss_sum.detach())
                    for k2, v in sup.by_layer.items():
                        hidden_by_layer[k2] = hidden_by_layer.get(k2, 0.0) + float(v)
                    for k2, v in sup.sq_by_layer.items():
                        hidden_sq[k2] = hidden_sq.get(k2, 0.0) + v
                    for k2, v in sup.energy_by_layer.items():
                        hidden_energy[k2] = hidden_energy.get(k2, 0.0) + v
                    if sup.record_states:
                        for k2, v in sup.states_by_layer.items():
                            hidden_states[k2] = [a + b for a, b in zip(hidden_states.get(k2, [0.0] * len(v)), v)]
                        hidden_rows += sup.count // max(len(sup.by_layer), 1)
                #: nothing of this micro-batch outlives its backward: not its hidden supervision (the local ``sup``
                #: as well as the attribute), not the graph of a term the backward did not reach (``ce_sum`` /
                #: ``kd_sum`` in the monitor's auxiliary pass, the hidden-state sum in its base pass) -- the next
                #: micro-batch's forward and the optimizer step run after this line
                self._micro_hidden = sup = msup = None
                del ce_sum, kd_sum
            finally:
                self._micro_out = None
                self._release_module()
        return {"ce": ce_acc, "kd": kd_acc, "hidden": hidden_acc, "hidden_total": hidden_total,
                "hidden_by_layer": hidden_by_layer, "hidden_sq_by_layer": hidden_sq,
                "hidden_energy_by_layer": hidden_energy, "layer_energy": layer_energy,
                "hidden_states_by_layer": hidden_states, "hidden_rows": hidden_rows,
                "module": module_acc, "module_total": module_total, "module_by_term": module_by_term,
                "module_rows": module_rows, "module_points": list(mpoints), "module_records": module_records,
                **({"module_diagnosed_by_term": module_diagnosed}
                   if self.module_cfg and getattr(self.module_layout, "diagnosed", None) else {})}

    def _micro_step(self, k, i, micro, mids, mmask, mcontent, mpos, teachers, layer_energy, head, hidden, mpoints,
                    stashed, ce_total, kd_total, hidden_total, module_total, weights, mark) -> None:
        """One micro-batch of `_accumulate`: its forward, the finiteness check of its terms and its backward; leaves
        ``(ce_sum, kd_sum, hidden supervision, module supervision)`` in ``self._micro_out``."""
        ce_w, kd_w, hidden_w = weights[:3]
        module_w = float(weights[3]) if len(weights) > 3 else 0.0
        if layer_energy is not None:
            ce_sum, _, kd_sum, _ = self._micro_losses(mids, mmask, mcontent, mpos, teacher_rows=teachers[k],
                                                      layer_energy=layer_energy, head=head, hidden=hidden)
            teachers[k] = None                   #: this micro-batch's teacher half now lives in its graph only
        elif head and hidden and not self.module_cfg:
            ce_sum, _, kd_sum, _ = self._micro_losses(mids, mmask, mcontent, mpos)
        else:
            ce_sum, _, kd_sum, _ = self._micro_losses(mids, mmask, mcontent, mpos, head=head, hidden=hidden,
                                                      module_points=mpoints)
        loss = torch.zeros((), device=self.device)
        if ce_total > 0 and ce_w:
            loss = loss + ce_w * ce_sum / ce_total
        if kd_total > 0 and kd_w:
            loss = loss + kd_w * kd_sum / kd_total
        sup = self._micro_hidden if self.hidden_cfg else None
        if sup is not None and hidden_total > 0 and sup.loss_sum is not None and hidden_w:
            loss = loss + float(hidden_w) * sup.loss_sum / hidden_total
        msup = self._micro_module if self.module_cfg else None
        if msup is not None and module_total > 0 and msup.loss_sum is not None and module_w:
            loss = loss + module_w * msup.loss_sum / module_total
        #: before the backward, one device sync: CE, KD, the hidden-state sum and the weighted total all finite.
        #: Only DETACHED scalars are kept for it. The terms themselves would hold, until the next micro-batch's
        #: forward, the graph of every branch this backward does not reach -- a term weighted 0, as in the
        #: gradient monitor's passes (`gradient_monitor_batch`), keeps its saved tensors alive -- so the two
        #: micro-batches' memory would overlap. (The module-output sum was checked per term at its `finish`.)
        checked = {"ce_sum": ce_sum.detach(), "kd_sum": kd_sum.detach(), "loss": loss.detach()}
        if sup is not None and sup.loss_sum is not None:
            checked["hidden_sum"] = sup.loss_sum.detach()
        if msup is not None and msup.loss_sum is not None:
            checked["module_sum"] = msup.loss_sum.detach()
        ok = torch.stack([torch.isfinite(v).all() for v in checked.values()]).tolist()
        if not all(ok):
            evidence = {"source": "micro_batch_loss", "micro": i // micro,
                        "values": {k2: json_number(v) for k2, v in checked.items()},
                        "weights": {"ce": float(ce_w), "kd": float(kd_w), "hidden": float(hidden_w),
                                    **({"module": module_w} if self.module_cfg else {})},
                        "normalizers": {"ce_total": ce_total, "kd_total": kd_total, "hidden_total": hidden_total,
                                        **({"module_total": module_total} if self.module_cfg else {})},
                        **({"hidden_by_layer": {str(k2): json_number(v) for k2, v in sorted(sup.by_layer.items())}}
                           if sup is not None else {}),
                        **({"module_by_term": {f"{l}:{p}": json_number(v) for (l, p), v in
                                               sorted(msup.by_term.items())}} if msup is not None else {})}
            bad = [k2 for k2, f in zip(checked, ok) if not f]
            #: the error's traceback holds this frame: none of the micro-batch's graph travels with it
            self._micro_hidden = sup = msup = None
            del loss, ce_sum, kd_sum, checked
            raise NonFiniteTrainingError(f"micro-batch {i // micro}: non-finite {bad}", evidence)
        mark("forward_loss", i // micro)
        if loss.requires_grad:
            loss.backward()
        if stashed:
            self.grad_offload.restore()
        mark("backward", i // micro)
        del loss, checked
        self._micro_out = (ce_sum, kd_sum, sup, msup)

    def _step_body(self, cfg, bps, micro, loss_cfg, ids, mask, content, pos, ce_total, kd_total, lr, mark) -> dict:
        self._memory_phase = (None, None)
        self.student.train()
        self.opt.zero_grad(set_to_none=True)
        hidden_w = float(self.hidden_cfg["weight"]) if self.hidden_cfg else 0.0
        module_w = float(self.module_cfg["weight"]) if self.module_cfg else 0.0
        weights = (loss_cfg["ce_weight"], loss_cfg["kd_weight"], hidden_w) + ((module_w,) if self.module_cfg else ())
        try:
            acc = self._accumulate(bps, micro, ids, mask, content, pos, ce_total, kd_total, weights, mark)
        except NonFiniteTrainingError as exc:
            raise self._refuse(exc.evidence, str(exc), lr) from exc
        except HS.NonFiniteHiddenState as exc:
            raise self._refuse({"source": "module_output" if self.module_cfg else "hidden_state",
                                "layers": exc.layers}, str(exc), lr) from exc
        ce_acc, kd_acc = acc["ce"], acc["kd"]
        hidden_total, hidden_acc, hidden_by_layer = acc["hidden_total"], acc["hidden"], acc["hidden_by_layer"]
        # The extra stream joins the *same* update. It is deliberately after the
        # rollout microbatches and before the clip: the rollout stream's block
        # selection, its normalizers and its position against the LR schedule
        # are all already fixed by this point and cannot be functions of whether
        # this branch runs.
        extra_on = self.extra_active(self.step)
        extra_metrics = self._extra_pass() if extra_on else {}
        if extra_on:
            mark("extra_stream")
        monitored = self._param_stats() if self._monitor_due(self.step + 1) else None
        # `clip_grad_norm_` is exactly these two calls (its pre-clip total norm, then the clip with it); split, the norm
        # is checked between them at no extra cost: finite iff every gradient element is finite (module docstring).
        grad_norm = torch.nn.utils.get_total_norm([p.grad for p in self.params if p.grad is not None], 2.0, False, None)
        if not bool(torch.isfinite(grad_norm)):
            bad = [n for n, q in self.student.named_parameters()
                   if q.requires_grad and q.grad is not None and not bool(torch.isfinite(q.grad).all())]
            raise self._refuse({"source": "gradient", "grad_norm": json_number(grad_norm),
                                "nonfinite_parameters": bad, "losses": {"ce_sum": json_number(ce_acc),
                                                                        "kd_sum": json_number(kd_acc)}},
                               f"non-finite gradient norm before the clip ({len(bad)} tensors)", lr)
        torch.nn.utils.clip_grads_with_norm_(self.params, cfg["optim"]["grad_clip"], grad_norm, None)
        mark("clip")
        #: nothing between the clip and the update but the step's learning rate, written into `param_groups` only now
        #: that every check has passed: a refused update leaves the WHOLE optimizer state as it was (`state_dict()`,
        #: `param_groups` included). A finite norm gives a finite clip coefficient <= 1.
        for group in self.opt.param_groups:
            group["lr"] = lr
        self.opt.step()
        mark("optimizer_step")
        self.step += 1
        if monitored is not None:
            self.logger.log("param_stats", step=self.step, groups=monitored)

        ce_mean = ce_acc / ce_total if ce_total else None
        kd_mean = kd_acc / kd_total if kd_total else None
        hidden_mean = hidden_acc / hidden_total if hidden_total else None
        module_mean = acc["module"] / acc["module_total"] if acc["module_total"] else None
        total = sum(
            w * m
            for w, m in (
                (loss_cfg["ce_weight"], ce_mean),
                (loss_cfg["kd_weight"], kd_mean),
                ((self.hidden_cfg or {}).get("weight", 0.0), hidden_mean),
                ((self.module_cfg or {}).get("weight", 0.0), module_mean),
            )
            if m is not None
        )
        if self.module_cfg:
            #: the module-output term beside CE and KD (`loss` includes it with its weight): L_aux, per point its mean
            #: relative squared error over its blocks and the step's KD rows, and per point and block
            summ = MO.summarize({**acc["module_by_term"], **acc.get("module_diagnosed_by_term", {})}, kd_total,
                                self.module_layout)
            extra_metrics["module"] = round(module_mean, 6) if module_mean is not None else None
            extra_metrics["module_weight"] = module_w
            extra_metrics["module_by_point"] = summ.get("by_point")
            extra_metrics["module_by_point_layer"] = summ.get("by_point_layer")
            if "diagnostic" in summ:
                #: `diagnose_excluded`: the excluded terms per logical layer and the diagnostics beside the optimized
                #: term (`module` stays it); a non-finite diagnostic is named (`json_number`), never dropped
                extra_metrics["module_by_point_layer"] = _strict(summ["by_point_layer"])
                extra_metrics["module_diagnostic"] = _strict(summ["diagnostic"])
        if self.hidden_cfg:
            #: the hidden-state term beside CE and KD (`loss` includes it with its weight); per student layer its
            #: mean relative squared error over the step's KD rows
            extra_metrics["hidden"] = round(hidden_mean, 6) if hidden_mean is not None else None
            extra_metrics["hidden_weight"] = float(self.hidden_cfg["weight"])
            extra_metrics["hidden_by_layer"] = HS.layer_summary(self.hidden_error, hidden_by_layer, kd_total,
                                                                self.hidden_width)
            if self.hidden_error != HS.TOKEN:
                extra_metrics["hidden_error"] = self.hidden_error
        # The reported `loss` is the rollout objective, unchanged in definition
        # from every single-stream run, so the curve stays comparable across
        # experiments. The extra term is reported beside it, never folded in.
        if extra_metrics.get("extra_kd") is not None:
            extra_metrics["extra_weighted"] = round(
                float(self.extra_cfg["lambda_extra"]) * extra_metrics["extra_kd"], 6)
            extra_metrics["lambda_extra"] = float(self.extra_cfg["lambda_extra"])
        extra_metrics.pop("extra_block_indices", None)
        diag = self._step_kd_diag
        if self.kd_support is not None and diag["rows"]:
            # Evidence beside the loss, never folded into it: how much teacher
            # mass the tail bucket carries and how often the target is in S.
            extra_metrics["kd_teacher_tail_mass"] = round(diag["teacher_tail_mass"] / diag["rows"], 6)
            extra_metrics["kd_target_in_support"] = round(diag["target_in_support"] / diag["rows"], 6)
        return {
            "step": self.step,
            "loss": round(total, 6),
            "ce": round(ce_mean, 6) if ce_mean is not None else None,
            "kd": round(kd_mean, 6) if kd_mean is not None else None,
            **extra_metrics,
            "lr": lr,
            "grad_norm": round(float(grad_norm), 4),
            "ce_targets": ce_total,
            "kd_positions": kd_total,
            # Three deliberately distinct quantities. `logical_block_tokens` is
            # the block capacity the run is defined in and never changes;
            # `executed_nonpad_tokens` is the real tokens the models saw;
            # `supervised_tokens` is what CE trained on. Truncation moves only
            # the positions actually forwarded, which is reported separately as
            # `executed_positions` — it equals `executed_nonpad_tokens` when
            # micro_blocks == 1 and exceeds it when a microbatch mixes lengths.
            "logical_block_tokens": bps * self.train_ids.shape[1],
            "executed_positions": self._step_positions,
            "executed_nonpad_tokens": self._step_nonpad,
            "supervised_tokens": ce_total,
            "truncate_padding": self.truncate_padding,
            "context_strategy": self.context_strategy,
        }

    @torch.no_grad()
    def _eval_blocks(
        self, val_ids, val_mask, max_blocks: int | None, val_content=None, val_pos=None
    ) -> dict:
        """CE (assistant targets) and KD metrics over a fixed block order."""
        n = val_ids.shape[0]
        if max_blocks:
            n = min(n, max_blocks)
        micro = self.cfg["batch"]["micro_blocks"]
        was_training = self.student.training
        self.student.eval()
        ce_s = kd_s = 0.0
        ce_n = kd_n = 0
        h_s, h_n, h_layers, h_sq, h_en = 0.0, 0, {}, {}, {}
        m_terms, m_rows = {}, 0
        for i in range(0, n, micro):
            ids = val_ids[i : i + micro].to(self.device)
            mask = val_mask[i : i + micro].to(self.device)
            content = (
                None if val_content is None
                else val_content[i : i + micro].to(self.device)
            )
            pos = None if val_pos is None else val_pos[i : i + micro].to(self.device)
            try:
                ce_sum, cn, kd_sum, kn = self._micro_losses(ids, mask, content, pos)
                msup = self._micro_module if self.module_cfg else None
                if msup is not None:
                    m_rows += msup.rows
                    for k, v in msup.by_term.items():
                        m_terms[k] = m_terms.get(k, 0.0) + v
                    for k, v in getattr(msup, "diagnosed", {}).items():     #: as in `_accumulate`
                        m_terms[k] = m_terms.get(k, 0.0) + v
            finally:
                self._release_module()          #: no backward follows: the host buffers are returned at once
            ce_s += float(ce_sum)
            ce_n += cn
            kd_s += float(kd_sum)
            kd_n += kn
            sup = self._micro_hidden if self.hidden_cfg else None
            if sup is not None and sup.loss_sum is not None:
                h_s += float(sup.loss_sum)
                h_n += sup.count
                for k, v in sup.by_layer.items():
                    h_layers[k] = h_layers.get(k, 0.0) + float(v)
                for k, v in sup.sq_by_layer.items():
                    h_sq[k] = h_sq.get(k, 0.0) + v
                for k, v in sup.energy_by_layer.items():
                    h_en[k] = h_en.get(k, 0.0) + v
            self._micro_hidden = sup = None        #: released before the next micro-batch's forward
        if was_training:
            self.student.train()
        out = {"val_blocks": n}
        if ce_n:
            out["val_ce"] = round(ce_s / ce_n, 6)
            out["val_ppl"] = round(math.exp(min(ce_s / ce_n, 30.0)), 4)
        if kd_n:
            out["val_kd"] = round(kd_s / kd_n, 6)
        if self.module_cfg and m_rows:
            summ = MO.summarize(m_terms, m_rows, self.module_layout)
            out["val_module"] = summ["aux"]
            out["val_module_by_point"] = summ["by_point"]
            out["val_module_by_point_layer"] = summ["by_point_layer"]
            if "diagnostic" in summ:
                out["val_module_by_point_layer"] = _strict(summ["by_point_layer"])
                out["val_module_diagnostic"] = _strict(summ["diagnostic"])
        if self.hidden_cfg and h_n and self.hidden_error == HS.TOKEN:
            out["val_hidden"] = round(h_s / h_n, 6)
            out["val_hidden_by_layer"] = HS.summarize_by_layer(h_layers, h_n // len(self.hidden_pairs))
        elif self.hidden_cfg and h_n:
            #: over the whole validation set: RAW the mean squared error per element, LAYER the mean over layers of the
            #: set's summed squared error over its summed target energy (the training term's definition on this set)
            rows = h_n // len(self.hidden_pairs)
            per = HS.layer_summary(self.hidden_error, h_sq, rows, self.hidden_width, sq=h_sq, energy=h_en)
            out["val_hidden"] = round(
                sum(h_sq.values()) / (h_n * self.hidden_width) if self.hidden_error == HS.RAW
                else sum(h_sq[k] / h_en[k] for k in h_sq) / len(h_sq), 6)
            out["val_hidden_by_layer"] = per
        return out

    def evaluate(self, max_blocks: int | None = None) -> dict:
        """Metrics over the primary val set (see _eval_blocks)."""
        if self.val_ids is None:
            raise ValueError("trainer has no validation blocks")
        out = self._eval_blocks(
            self.val_ids, self.val_mask, max_blocks, self.val_content, self.val_pos
        )
        if self.probe_cfg:
            out["state_probe"] = self._state_probe(self.val_ids, self.val_mask, self.val_content, self.val_pos)
        return out

    @torch.no_grad()
    def _state_probe(self, val_ids, val_mask, val_content=None, val_pos=None) -> dict:
        """The eval-only state diagnostic (`state_probe`, `hidden_state.STATE_PROBE_MEASURES`): the first ``blocks``
        validation sequences, every ``row_stride``-th KD row (fixed: the validation order never changes), the
        teacher's layer outputs taken by hooks and the student's handed over by its own loop, both decoders without
        their heads."""
        spec = self.probe_cfg
        n = min(int(spec["blocks"]), int(val_ids.shape[0]))
        micro = self.cfg["batch"]["micro_blocks"]
        stride = int(spec["row_stride"])
        loss_cfg = self.cfg["loss"]
        was_training = self.student.training
        self.student.eval()
        sums: dict[int, list[float]] = {}
        rows_total = 0
        for i in range(0, n, micro):
            ids = val_ids[i : min(i + micro, n)].to(self.device)
            mask = val_mask[i : min(i + micro, n)].to(self.device)
            content = None if val_content is None else val_content[i : min(i + micro, n)].to(self.device)
            pos = None if val_pos is None else val_pos[i : min(i + micro, n)].to(self.device)
            if self.truncate_padding and content is not None:
                extent = nonpad_extent(content)
                ids, mask, content = ids[:, :extent], mask[:, :extent], content[:, :extent]
                pos = None if pos is None else pos[:, :extent]
            fwd = {} if pos is None else {"position_ids": pos}
            kd_pos = prediction_mask(mask, loss_cfg["kd_scope"], content, input_ids=ids,
                                     think_ids=self.think_ids).bool()
            rows = HS.flat_rows(kd_pos)[::stride]
            if rows.numel() == 0:
                continue
            with self._autocast():
                with HS.capture_layer_outputs(self.teacher, HS.teacher_layers(self.probe_pairs), rows) as got:
                    self.teacher.get_decoder()(input_ids=ids, use_cache=False, **fwd)
                probe = HS.StateProbe(rows, {s: got[t] for s, t in self.probe_pairs})
                self.student.get_decoder()(input_ids=ids, use_cache=False, hidden_supervision=probe, **fwd)
            probe.finish()
            for k, v in probe.sums.items():
                acc = sums.setdefault(k, [0.0] * len(v))
                for j, x in enumerate(v):
                    acc[j] += x
            rows_total += probe.n_rows
            del got, probe
        if was_training:
            self.student.train()
        return {"probe": HS.STATE_PROBE_MEASURES, "blocks": n, "row_stride": stride, "rows": rows_total,
                "by_layer": HS.StateProbe.summary(sums, rows_total)}

    def _eval_and_log(self, eval_blocks, suffix: str = "") -> dict:
        """Evaluate primary + named extra val sets, log one event each."""
        ev = self.evaluate(eval_blocks)
        self.logger.log("eval_result", step=self.step, val_set="val", **ev)
        print(f"eval step {self.step}{suffix}: {ev}", flush=True)
        for name, (ids, mask, content, pos) in self.extra_vals.items():
            ex = self._eval_blocks(ids, mask, eval_blocks, content, pos)
            self.logger.log("eval_result", step=self.step, val_set=name, **ex)
            print(f"eval step {self.step}{suffix} [{name}]: {ex}", flush=True)
        return ev

    def consumed_blocks(self) -> int:
        """Position in the infinite block stream. Resume needs no loader state."""
        return self.step * self.cfg["batch"]["blocks_per_step"]

    def execution_record(self) -> dict:
        """What this trainer actually resolved. Metadata only; changes nothing.

        Every value here is read from the objects that execute — the optimizer's
        own ``defaults``, the resolved KD chunk expression the loss uses, the
        applied gradient-checkpointing flag, the loaded student's attention
        implementation — rather than restated from the config. That is the whole
        point: the strict reconstruction in
        ``RecoveryProtocolFingerprint.from_run_artifacts`` must be able to say
        what ran, and a field it fills from a default or a literal of its own
        would make its comparison a tautology.

        Fields the config also carries are recorded again here **as resolved**,
        so the two can be compared and a divergence is visible rather than
        assumed away.
        """
        defaults = dict(self.opt.defaults)
        loss_cfg, sched, batch = (self.cfg["loss"], self.cfg["schedule"],
                                  self.cfg["batch"])
        return {
            "record_version": 1,
            # optimizer, read off the constructed object
            "optimizer": type(self.opt).__name__,
            "optimizer_defaults": {
                "lr": float(defaults["lr"]),
                "betas": [float(b) for b in defaults["betas"]],
                "eps": float(defaults["eps"]),
                "weight_decay": float(defaults["weight_decay"]),
            },
            "optimizer_param_groups": len(self.opt.param_groups),
            "grad_clip": float(self.cfg["optim"]["grad_clip"]),
            # schedule and ordering: the rules this module implements
            "lr_schedule": LR_SCHEDULE_ID,
            "total_steps": int(sched["total_steps"]),
            "warmup_steps": int(sched["warmup_steps"]),
            "min_lr_frac": float(sched["min_lr_frac"]),
            "block_ordering": BLOCK_ORDERING_ID,
            "resume_semantics": RESUME_SEMANTICS_ID,
            # objective, with the KD chunk resolved through the same expression
            # the loss evaluates
            "ce_weight": float(loss_cfg["ce_weight"]),
            "kd_weight": float(loss_cfg["kd_weight"]),
            "kd_temperature": float(loss_cfg["kd_temperature"]),
            "kd_scope": loss_cfg["kd_scope"],
            "kd_chunk": int(loss_cfg.get("kd_chunk", KD_CHUNK_DEFAULT)),
            "kd_chunk_source": ("config" if "kd_chunk" in loss_cfg
                                else "trainer default KD_CHUNK_DEFAULT"),
            **({"kd_objective": topk_kd.objective_identity(
                    self.kd_support, loss_cfg["kd_scope"], loss_cfg["kd_temperature"])}
               if self.kd_support is not None else {}),
            **({"hidden_state_objective": HS.objective_identity(self.hidden_cfg)} if self.hidden_cfg else {}),
            **({"module_output_objective": MO.objective_identity(self.module_cfg, self.module_layout)}
               if self.module_cfg else {}),
            **({"state_probe": {"probe": HS.STATE_PROBE_MEASURES, **self.probe_cfg}} if self.probe_cfg else {}),
            **({"resume_identity": self.resume_identity} if self.resume_identity else {}),
            **({"target_policy": self.target_policy} if self.target_policy else {}),
            # batch semantics as executed
            "blocks_per_step": int(batch["blocks_per_step"]),
            "micro_blocks": int(batch["micro_blocks"]),
            "train_blocks_available": int(self.train_ids.shape[0]),
            "block_len": int(self.train_ids.shape[1]),
            # numerics as applied
            "dtype": self.cfg["dtype"],
            "autocast_bf16": bool(self.cfg.get("autocast_bf16")),
            "gradient_checkpointing": bool(self.cfg.get("gradient_checkpointing")),
            "gradient_checkpointing_applied": bool(
                getattr(self.student, "is_gradient_checkpointing", None)
                if hasattr(self.student, "is_gradient_checkpointing")
                else self.cfg.get("gradient_checkpointing")),
            "device": str(self.device),
            "student_attn_implementation": getattr(
                self.student.config, "_attn_implementation", None),
            "teacher_attn_implementation": (
                None if self.teacher is None else
                getattr(self.teacher.config, "_attn_implementation", None)),
            "seed": int(self.cfg["seed"]),
            "step_at_record": int(self.step),
            "consumed_blocks_at_record": int(self.consumed_blocks()),
            "trainable_params": int(self.freeze_report["trainable_params"]),
            # execution-only options, only when set (OPTIMIZER_FOREACH_ENV, CUDA_ALLOC_CONF_ENV)
            **execution_options(self.opt),
        }

    def state_problems(self) -> list[str]:
        """The trainable parameters and optimizer-state tensors that are not finite (one device sync; a bool per
        tensor, no copy of the model)."""
        names = {id(q): n for n, q in self.student.named_parameters()}
        tensors = [(names.get(id(q), "?"), q.detach()) for q in self.params]
        for q in self.params:
            for k, v in self.opt.state.get(q, {}).items():
                if torch.is_tensor(v) and v.is_floating_point():
                    tensors.append((f"{names.get(id(q), '?')}::{k}", v))
        if not tensors:
            return []
        ok = torch.stack([torch.isfinite(t).all().to(self.device) for _, t in tensors]).tolist()
        return [n for (n, _), f in zip(tensors, ok) if not f]

    def _refuse(self, evidence: dict, message: str, lr: float | None = None) -> NonFiniteTrainingError:
        """Refuse the update of optimizer step ``self.step + 1`` (module docstring): its evidence written, its
        gradients dropped; the parameters, the optimizer state and the step counter are untouched. Returns the error
        to raise."""
        self.opt.zero_grad(set_to_none=True)
        self._micro_hidden = None
        self._release_module()
        step = self.step + 1
        doc = {"schema": "aadistill.training.nonfinite_refusal/v1", "step": step, "message": message,
               "lr": None if lr is None else json_number(lr), "config_sha256": self.config_sha,
               "consumed_blocks": self.consumed_blocks(), "refused": "the optimizer update of this step; no "
               "parameter, optimizer state, step counter or checkpoint changed", **evidence}
        path = self.out_dir / "nonfinite" / f"step_{step:06d}.json"
        write_evidence(path, doc)
        self.logger.log("nonfinite_refused", **{k: v for k, v in doc.items() if k != "schema"}, evidence=str(path))
        return NonFiniteTrainingError(f"step {step}: {message} (evidence {path})", doc)

    def save_checkpoint(self) -> Path:
        tag = f"step_{self.step:06d}"
        ckpt_dir = self.out_dir / "checkpoints" / tag
        bad = self.state_problems()
        if bad:
            #: the last valid checkpoint stays the last one written: nothing is saved over or rotated out
            doc = {"schema": "aadistill.training.nonfinite_refusal/v1", "step": self.step,
                   "message": "a checkpoint of non-finite state refused", "nonfinite_state": bad,
                   "config_sha256": self.config_sha}
            path = self.out_dir / "nonfinite" / f"checkpoint_{self.step:06d}.json"
            write_evidence(path, doc)
            self.logger.log("nonfinite_refused", step=self.step, message=doc["message"], nonfinite_state=bad[:50],
                            evidence=str(path))
            raise NonFiniteTrainingError(f"checkpoint at step {self.step}: non-finite state {bad[:5]}", doc)
        if self.lora_modules:
            # `model/` is ALWAYS the deployable artifact: a plain Hugging Face
            # checkpoint with the delta folded into q/k/v/o and no LoRA keys.
            # Every arm of the experiment is then evaluated through the same
            # inference architecture, and no evaluation path can accidentally
            # score the un-adapted base model.
            self.student.save_pretrained(
                ckpt_dir / "model",
                state_dict=merged_state_dict(self.student, self.lora_modules),
            )
            from safetensors.torch import save_file

            save_file(lora_and_base_tensors(self.lora_modules),
                      str(ckpt_dir / "lora_state.safetensors"))
            (ckpt_dir / "checkpoint_meta.json").write_text(json.dumps({
                "step": self.step,
                "consumed_blocks": self.consumed_blocks(),
                "model_dir_is_merged": True,
                "config_sha256": self.config_sha,
                **lora_report(self.lora_modules, self.lora_cfg),
            }, indent=1))
        else:
            self.student.save_pretrained(ckpt_dir / "model")
        torch.save(
            {
                "step": self.step,
                "consumed_blocks": self.consumed_blocks(),
                "optimizer": self.opt.state_dict(),
                "torch_rng_state": torch.get_rng_state(),
                **({"cuda_rng_states": torch.cuda.get_rng_state_all()}
                   if str(self.device).startswith("cuda") and torch.cuda.is_available() else {}),
                **({"resume_identity": self.resume_identity} if self.resume_identity else {}),
                "config_sha256": self.config_sha,
                "trainable_names": self.freeze_report["trainable_names"],
                "lora_config": self.lora_cfg.to_dict() if self.lora_cfg else None,
            },
            ckpt_dir / "trainer_state.pt",
        )
        if self.resume_identity:
            # Readable without loading the optimizer state: a resume on another
            # resource compares against it before anything heavy loads.
            (ckpt_dir / "resume_identity.json").write_text(json.dumps(self.resume_identity, indent=1) + "\n")
        (self.out_dir / "checkpoints" / "latest.txt").write_text(tag + "\n")
        keep = self.cfg["checkpoint"]["keep_last"]
        if keep > 0:
            stale = sorted((self.out_dir / "checkpoints").glob("step_*"))[:-keep]
            for d in stale:
                shutil.rmtree(d)
        self.logger.log("checkpoint_saved", step=self.step, path=str(ckpt_dir))
        return ckpt_dir

    def restore(self, ckpt_dir: str | Path) -> None:
        """Resume optimizer/counters from a checkpoint written by this config.

        The caller loads the student weights from ``<ckpt_dir>/model`` before
        constructing the Trainer; this restores everything else.

        For a LoRA run ``model/`` holds the *merged* weights, so the frozen base
        attention matrices and the LoRA tensors are read back from
        ``lora_state.safetensors`` and written over them. They are stored, not
        recovered by subtracting the delta: ``(w + d) - d`` is not exactly ``w``.
        """
        ckpt_dir = Path(ckpt_dir)
        state = torch.load(ckpt_dir / "trainer_state.pt", weights_only=True)
        if state["config_sha256"] != self.config_sha:
            raise ValueError(
                "checkpoint was written under a different config "
                f"({state['config_sha256'][:12]} != {self.config_sha[:12]}); "
                "refusing to resume"
            )
        if list(state["trainable_names"]) != self.freeze_report["trainable_names"]:
            raise ValueError("checkpoint freeze set differs from current config")
        if dict(state.get("resume_identity") or {}) != self.resume_identity:
            raise ValueError(
                "checkpoint was written against different data, initialization or code "
                f"identities ({state.get('resume_identity')} != {self.resume_identity}); "
                "refusing to resume its optimizer state")
        saved_lora = state.get("lora_config")
        current_lora = self.lora_cfg.to_dict() if self.lora_cfg else None
        if saved_lora != current_lora:
            raise ValueError("checkpoint LoRA config differs from current config")
        if self.lora_modules:
            from safetensors.torch import load_file

            path = ckpt_dir / "lora_state.safetensors"
            if not path.is_file():
                raise FileNotFoundError(
                    f"{path} missing; a LoRA run cannot resume from merged weights")
            load_lora_and_base_(self.lora_modules, load_file(str(path)))
        self.opt.load_state_dict(state["optimizer"])
        self.step = int(state["step"])
        expected = state.get("consumed_blocks")
        if expected is not None and expected != self.consumed_blocks():
            raise ValueError(
                f"consumed-block position {self.consumed_blocks()} does not match "
                f"the checkpoint's {expected}; batch config changed")
        torch.set_rng_state(state["torch_rng_state"])
        if state.get("cuda_rng_states") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng_states"])
        self.logger.log("resume_loaded", step=self.step, checkpoint=str(ckpt_dir),
                        consumed_blocks=self.consumed_blocks())

    def run(self) -> dict:
        """Train to total_steps with periodic logging/eval/checkpointing."""
        cfg = self.cfg
        total = cfg["schedule"]["total_steps"]
        iv, ck = cfg["intervals"], cfg["checkpoint"]
        bps = cfg["batch"]["blocks_per_step"]
        block_len = int(self.train_ids.shape[1])
        eval_blocks = iv["eval_blocks"] or None
        t_start = time.time()
        opts = execution_options(self.opt)
        if opts:                                  #: every start, a resumed one too
            self.logger.log("execution_options", step=int(self.step), **opts)

        if self.step == 0:
            self.logger.log(
                "run_start",
                run_name=cfg["run_name"],
                config_sha256=self.config_sha,
                total_steps=total,
                train_blocks=int(self.train_ids.shape[0]),
                val_blocks=int(self.val_ids.shape[0]) if self.val_ids is not None else 0,
                extra_val_blocks={
                    name: int(blocks[0].shape[0])
                    for name, blocks in self.extra_vals.items()
                },
                **{
                    k: self.freeze_report[k]
                    for k in ("trainable_params", "full_rank_trainable_params",
                              "lora_trainable_params", "total_params")
                },
                lora_config=self.lora_cfg.to_dict() if self.lora_cfg else None,
                target_policy=self.target_policy,
                extra_stream=(
                    {**self.extra_cfg,
                     "stream_blocks": int(self.extra_ids.shape[0]),
                     "stream_block_len": int(self.extra_ids.shape[1]),
                     "planned_kd_positions": self.planned_extra_kd_positions()}
                    if self.extra_cfg else None),
            )
            if self.val_ids is not None:
                self._eval_and_log(eval_blocks)
            if self._gradient_monitor_due(0):
                #: step 0: the untrained weights before any update (read-only like every node; a resumed run never
                #: repeats it: its step is past 0)
                self.gradient_monitor()

        while self.step < total:
            t0 = time.time()
            m = self.step_once()
            m["seconds"] = round(time.time() - t0, 2)
            m["tokens_seen"] = self.step * bps * block_len
            if torch.cuda.is_available() and str(self.device).startswith("cuda"):
                m["gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                # the allocator's pool: what an out-of-memory error actually exhausts
                m["gpu_mem_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
            if self._gradient_monitor_due(self.step):
                self.gradient_monitor()
            if iv["log_every"] and self.step % iv["log_every"] == 0:
                self.logger.log("train_step", **m)
                parts = [f"step {self.step}/{total}", f"loss {m['loss']:.4f}"]
                if m["ce"] is not None:
                    parts.append(f"ce {m['ce']:.4f}")
                if m["kd"] is not None:
                    parts.append(f"kd {m['kd']:.4f}")
                parts += [f"lr {m['lr']:.2e}", f"{m['seconds']}s"]
                print("  ".join(parts), flush=True)
            at_end = self.step >= total
            if (
                iv["eval_every"]
                and self.val_ids is not None
                and self.step % iv["eval_every"] == 0
                and not at_end
            ):
                self._eval_and_log(eval_blocks)
            if ck["save_every"] and self.step % ck["save_every"] == 0 and not at_end:
                self.save_checkpoint()

        final_eval = None
        if self.val_ids is not None:
            final_eval = self._eval_and_log(eval_blocks, suffix=" (final)")
        ckpt_dir = self.save_checkpoint()
        self.logger.log(
            "run_end", steps=self.step, seconds=round(time.time() - t_start, 1),
            extra_kd_positions=self._extra_kd_positions or None,
            extra_forward_tokens=self._extra_forward_tokens or None,
        )
        return {
            "steps": self.step,
            "final_eval": final_eval,
            "checkpoint": str(ckpt_dir),
        }
