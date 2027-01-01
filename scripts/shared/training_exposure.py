"""The exact training exposure of a run on a frozen pack ($0, CPU): what the run consumed, re-derived.

The trainer logs every ``log_every``-th step, so the last ``train_step`` row is a sample, not the run's end. This
module replaces that reading with an exact reconstruction:

- The terminal state comes from ``run_completion.json`` and the ``run_end`` row, and the two must agree:
  ``final_step``, ``consumed_blocks`` and ``completed_all_steps``.
- The consumption order is the trainer's own deterministic block stream,
  `aadistill.training.train.stream_block_indices` (a per-epoch ``randperm`` keyed by the seed), walked for the
  consumed-block count.
- The per-sequence counts come from the frozen pack's masks (``blocks.npz``), verified against the plan's sha256.
  Each micro-batch is counted as the trainer counts it:
  - CE supervised positions: ``ce_mask[:, 1:]``;
  - KD target positions under ``kd_scope: assistant``: the same mask;
  - non-padding tokens: ``content_mask``;
  - executed positions: the micro-batch's non-padding extent × its sequences under ``truncate_padding``, else the
    sequence length;
  - logical capacity: sequences × sequence length.

Every logged step is then re-derived from the same stream and compared field by field. A mismatch refuses the
reconstruction, so the cumulative totals are reported only when every logged step agrees.

What the pack states once is kept apart from what the run consumed:
- unique supervised tokens (before packing) and supervised positions (after packing, fragments' repeated prefixes
  included), from the pack's ``ladder.json``;
- the cumulative CE / KD exposure over the epochs actually run;
- the compute actually executed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = "aadistill.training_exposure/v1"
#: the logged step fields each reconstructed step must equal
CHECKED = ("ce_targets", "kd_positions", "supervised_tokens", "executed_nonpad_tokens", "executed_positions",
           "logical_block_tokens")


class ExposureError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def terminal(train_dir: Path) -> dict:
    """The run's end state: ``run_completion.json`` and the log's ``run_end`` row, which must agree."""
    train_dir = Path(train_dir)
    rc = json.loads((train_dir / "run_completion.json").read_text())
    end = None
    for line in (train_dir / "train_log.jsonl").read_text(errors="replace").splitlines():
        if '"run_end"' in line:
            end = json.loads(line)
    if end is None:
        raise ExposureError(f"{train_dir}: no run_end row")
    if not rc.get("completed_all_steps") or int(rc["final_step"]) != int(rc["planned_total_steps"]) \
            or int(end["steps"]) != int(rc["final_step"]):
        raise ExposureError(f"{train_dir}: run_completion {rc.get('final_step')}/{rc.get('planned_total_steps')} "
                            f"(all: {rc.get('completed_all_steps')}) and run_end {end.get('steps')} disagree")
    return {"optimizer_steps": int(rc["final_step"]), "planned_total_steps": int(rc["planned_total_steps"]),
            "completed_all_steps": True, "consumed_sequences": int(rc["consumed_blocks"]),
            "run_seconds": float(end["seconds"]),
            "source": "run_completion.json :: final_step / consumed_blocks, equal to the log's run_end"}


def _per_sequence(pack: Path, n_train: int) -> dict:
    z = np.load(pack / "blocks.npz")
    ce, content = z["ce_mask"][:n_train], z["content_mask"][:n_train]
    nonpad = content.sum(1).astype(np.int64)
    #: padding must be a contiguous suffix: the trainer's `nonpad_extent` refuses otherwise, and so does this
    cols = np.arange(content.shape[1])[None, :]
    if not np.array_equal(content, cols < nonpad[:, None]):
        raise ExposureError(f"{pack}: padding is not a contiguous suffix of every packed sequence")
    return {"ce": ce[:, 1:].sum(1).astype(np.int64), "nonpad": nonpad, "length": int(content.shape[1]),
            "n_rows": int(z["input_ids"].shape[0])}


def _steps(stream: list[int], per: dict, bps: int, micro: int, truncate: bool) -> list[dict]:
    if bps % micro:
        raise ExposureError(f"blocks_per_step {bps} is not a multiple of micro_blocks {micro}")
    L = per["length"]
    out = []
    for s in range(len(stream) // bps):
        idx = stream[s * bps:(s + 1) * bps]
        executed = 0
        for m in range(0, bps, micro):
            part = idx[m:m + micro]
            executed += len(part) * (int(max(per["nonpad"][part])) if truncate else L)
        ce = int(per["ce"][idx].sum())
        out.append({"ce_targets": ce, "kd_positions": ce, "supervised_tokens": ce,
                    "executed_nonpad_tokens": int(per["nonpad"][idx].sum()), "executed_positions": executed,
                    "logical_block_tokens": bps * L})
    return out


def exposure(train_dir: Path, pack: Path, *, n_train: int, seed: int, blocks_per_step: int, micro_blocks: int,
             truncate_padding: bool, kd_scope: str, pack_sha256: str) -> dict:
    """The exact exposure of the run whose ``train/`` directory is ``train_dir`` on the frozen ``pack``."""
    from aadistill.training.train import stream_block_indices
    if kd_scope != "assistant":
        raise ExposureError(f"kd_scope {kd_scope!r}: only 'assistant' (KD on the CE mask) is reconstructed here")
    pack = Path(pack)
    got = sha256(pack / "blocks.npz")
    if got != pack_sha256:
        raise ExposureError(f"{pack}/blocks.npz is {got}, the plan binds {pack_sha256}")
    end = terminal(train_dir)
    per = _per_sequence(pack, n_train)
    consumed = end["consumed_sequences"]
    if consumed != end["optimizer_steps"] * blocks_per_step:
        raise ExposureError(f"consumed {consumed} != steps {end['optimizer_steps']} x {blocks_per_step}")
    stream = stream_block_indices(n_train, seed, 0, consumed)
    steps = _steps(stream, per, blocks_per_step, micro_blocks, truncate_padding)
    logged = [json.loads(x) for x in (Path(train_dir) / "train_log.jsonl").read_text(errors="replace").splitlines()
              if '"train_step"' in x]
    bad = [{"step": r["step"], **{k: (r.get(k), steps[r["step"] - 1][k]) for k in CHECKED
                                  if r.get(k) != steps[r["step"] - 1][k]}}
           for r in logged if any(r.get(k) != steps[r["step"] - 1][k] for k in CHECKED)]
    if bad or not logged:
        raise ExposureError(f"{train_dir}: {len(bad)} of {len(logged)} logged steps differ from the "
                            f"reconstruction, first {bad[:2]}")
    full, extra = divmod(consumed, n_train)
    counts = np.bincount(np.asarray(stream), minlength=n_train)
    ladder = json.loads((pack / "ladder.json").read_text())["train"]
    total = {k: sum(x[k] for x in steps) for k in ("ce_targets", "kd_positions", "executed_nonpad_tokens",
                                                    "executed_positions", "logical_block_tokens")}
    return {
        "schema": SCHEMA,
        "terminal": end,
        "pack": {"path": str(pack), "blocks_npz_sha256": got, "packed_sequences": n_train,
                 "sequence_length": per["length"],
                 "unique_supervised_tokens": int(ladder["unique_supervised_tokens"]),
                 "supervised_positions_after_packing": int(ladder["supervised_tokens"]),
                 "ce_positions_after_packing": int(per["ce"].sum()),
                 "non_padding_tokens": int(ladder["non_padding_tokens"]),
                 "note": "what the pack holds once: unique supervised tokens count each supervised token once "
                         "(before packing); supervised positions after packing add the prefixes a fragment "
                         "re-reads in its next sequence (P19 prefix_restart_v1); CE positions after packing are "
                         "the CE mask's prediction positions (ce_mask[:, 1:])"},
        "consumption": {"consumed_sequences": consumed, "blocks_per_step": blocks_per_step,
                        "micro_blocks": micro_blocks, "full_epochs": full, "extra_sequences": extra,
                        "extra_sequence_indices": stream[full * n_train:],
                        "times_each_sequence_was_read": {str(k): int(v) for k, v in
                                                         zip(*np.unique(counts, return_counts=True))},
                        "order": "aadistill.training.train.stream_block_indices(n, seed, 0, consumed)", "seed": seed},
        "cumulative": {"optimizer_steps": end["optimizer_steps"],
                       "logical_token_capacity": total["logical_block_tokens"],
                       "executed_positions": total["executed_positions"],
                       "non_padding_tokens": total["executed_nonpad_tokens"],
                       "ce_supervised_positions": total["ce_targets"],
                       "kd_target_positions": total["kd_positions"]},
        "check": {"logged_steps_compared": len(logged), "fields": list(CHECKED), "mismatches": 0,
                  "truncate_padding": truncate_padding},
        "kind": "exact: derived from the frozen pack's masks and the trainer's deterministic order for the terminal "
                "record's consumed count, and equal to every logged step's counts",
        "terms": {"logical_token_capacity": "sequences x sequence length: the capacity the run is defined in, "
                                            "padding included; not a count of supervised tokens",
                  "executed_positions": "positions forwarded (the non-padding extent under truncate_padding)",
                  "non_padding_tokens": "context plus supervised tokens in the sequences read",
                  "ce_supervised_positions": "cumulative CE supervised-token exposure over the epochs run",
                  "kd_target_positions": "cumulative KD target positions (kd_scope assistant: the CE positions)"},
    }


def from_train_dir(train_dir: Path, root: Path) -> dict:
    """`exposure` for the run whose ``train/`` directory holds the trainer's own ``config.json`` (its identity: the
    trainer's ``sha256_json`` of it equals ``run_completion.json :: config_sha256``): the pack, the rung, the seed, the
    batch and the KD scope from that config, the pack's sha256 from its lineage, ``truncate_padding`` the trainer's
    reading of the config (default False)."""
    from aadistill.infrastructure.manifest import sha256_json
    train_dir = Path(train_dir)
    cfg = json.loads((train_dir / "config.json").read_text())
    rc = json.loads((train_dir / "run_completion.json").read_text())
    if sha256_json(cfg) != rc.get("config_sha256"):
        raise ExposureError(f"{train_dir}/config.json is not the config the run completed with")
    shas = {(d.get("files_sha256") or {}).get("blocks.npz") for d in (cfg.get("lineage") or {}).get("data", [])}
    shas.discard(None)
    if len(shas) != 1:
        raise ExposureError(f"{train_dir}: the config's lineage binds {len(shas)} pack hashes")
    pack = Path(root) / cfg["data_dir"]
    ladder = json.loads((pack / "ladder.json").read_text())
    rung = [int(x["n_blocks"]) for x in ladder["rungs"] if int(x["target_supervised_tokens"]) == int(cfg["rung"])]
    if len(rung) != 1:
        raise ExposureError(f"{pack}: no single rung of {cfg['rung']} supervised tokens")
    b = cfg["batch"]
    ex = exposure(train_dir, pack, n_train=rung[0], seed=int(cfg["seed"]), blocks_per_step=int(b["blocks_per_step"]),
                  micro_blocks=int(b["micro_blocks"]), truncate_padding=bool(b.get("truncate_padding", False)),
                  kd_scope=cfg["loss"]["kd_scope"], pack_sha256=shas.pop())
    ex["pack"]["path"] = cfg["data_dir"]               #: the config's repository-relative path, never this machine's
    return ex
