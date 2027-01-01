"""`shared.training_exposure`: a run's exact exposure from its terminal record, the frozen pack and the trainer's own
block order -- never the last periodic log row (MOI round 2, 2027-01-01: the last row is step 9,700 of 9,701)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
for _p in ("src", "scripts"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from shared import training_exposure as TX  # noqa: E402

L, N_TRAIN, N_VAL, SEED, BPS = 8, 5, 2, 7, 2


def build(tmp: Path, *, steps: int, log_every: int = 2, truncate: bool = False, corrupt: int | None = None) -> dict:
    """A pack of N_TRAIN + N_VAL sequences (each a real prefix, a CE mask inside it), a run of ``steps`` optimizer
    steps whose log rows every ``log_every`` steps are the trainer's accounting of its blocks, and its terminal
    record; ``corrupt`` makes that logged step's CE count wrong."""
    from aadistill.infrastructure.manifest import sha256_json
    from aadistill.training.train import stream_block_indices
    pack, train = tmp / "pack", tmp / "train"
    pack.mkdir()
    train.mkdir()
    n = N_TRAIN + N_VAL
    nonpad = np.array([8, 6, 8, 5, 7, 8, 4])[:n]
    content = np.arange(L)[None, :] < nonpad[:, None]
    ce = content.copy()
    ce[:, :3] = False                                          #: the prompt is never supervised
    ce[1, 0] = True                                            #: position 0 is never a prediction position
    np.savez(pack / "blocks.npz", input_ids=np.ones((n, L), np.int32), ce_mask=ce, content_mask=content)
    sup = int(ce[:N_TRAIN, 1:].sum())
    (pack / "ladder.json").write_text(json.dumps({
        "rungs": [{"target_supervised_tokens": 20, "n_blocks": N_TRAIN, "reachable": True}],
        "train": {"unique_supervised_tokens": sup - 3, "supervised_tokens": sup,
                  "non_padding_tokens": int(content[:N_TRAIN].sum())}}))
    cfg = {"data_dir": "pack", "rung": 20, "seed": SEED, "loss": {"kd_scope": "assistant"},
           "batch": {"blocks_per_step": BPS, "micro_blocks": 1, **({"truncate_padding": True} if truncate else {})},
           "lineage": {"data": [{"files_sha256": {"blocks.npz": TX.sha256(pack / "blocks.npz")}}]}}
    (train / "config.json").write_text(json.dumps(cfg))
    stream = stream_block_indices(N_TRAIN, SEED, 0, steps * BPS)
    rows = []
    for s in range(log_every, steps + 1, log_every):
        idx = stream[(s - 1) * BPS:s * BPS]
        c = int(ce[idx, 1:].sum()) + (1 if s == corrupt else 0)
        nz = int(content[idx].sum())
        rows.append({"event": "train_step", "step": s, "ce_targets": c, "kd_positions": c, "supervised_tokens": c,
                     "executed_nonpad_tokens": nz,
                     "executed_positions": sum(int(nonpad[i]) for i in idx) if truncate else BPS * L,
                     "logical_block_tokens": BPS * L, "tokens_seen": s * BPS * L, "seconds": 1.0})
    rows.append({"event": "run_end", "steps": steps, "seconds": 12.5})
    (train / "train_log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (train / "run_completion.json").write_text(json.dumps({
        "config_sha256": sha256_json(cfg), "final_step": steps, "planned_total_steps": steps,
        "completed_all_steps": True, "consumed_blocks": steps * BPS}))
    return {"train": train, "stream": stream, "ce": ce, "content": content, "nonpad": nonpad}


def test_the_totals_are_the_terminal_record_s_not_the_last_logged_row_s(tmp_path):
    #: 7 steps, rows every 2nd: the last row is step 6 -- its counters stop one step short
    f = build(tmp_path, steps=7)
    ex = TX.from_train_dir(f["train"], tmp_path)
    c = ex["cumulative"]
    stream = f["stream"]
    assert ex["terminal"]["optimizer_steps"] == 7 and ex["consumption"]["consumed_sequences"] == 14
    assert c["logical_token_capacity"] == 14 * L and c["executed_positions"] == 14 * L
    assert c["ce_supervised_positions"] == c["kd_target_positions"] == int(f["ce"][stream, 1:].sum())
    assert c["non_padding_tokens"] == int(f["content"][stream].sum())
    assert ex["consumption"]["full_epochs"] == 2 and ex["consumption"]["extra_sequences"] == 4
    assert ex["consumption"]["extra_sequence_indices"] == stream[10:]
    assert ex["check"] == {"logged_steps_compared": 3, "fields": list(TX.CHECKED), "mismatches": 0,
                           "truncate_padding": False}
    assert ex["pack"]["ce_positions_after_packing"] == ex["pack"]["supervised_positions_after_packing"]
    assert c["logical_token_capacity"] > 6 * BPS * L                     #: more than the last row's tokens_seen


def test_truncated_padding_executes_each_micro_batch_s_extent(tmp_path):
    f = build(tmp_path, steps=5, truncate=True)
    ex = TX.from_train_dir(f["train"], tmp_path)
    assert ex["cumulative"]["executed_positions"] == int(f["nonpad"][f["stream"]].sum()) < 10 * L


def test_a_logged_step_the_reconstruction_does_not_reproduce_refuses(tmp_path):
    f = build(tmp_path, steps=7, corrupt=4)
    with pytest.raises(TX.ExposureError, match="1 of 3 logged steps differ"):
        TX.from_train_dir(f["train"], tmp_path)


def test_a_terminal_record_the_log_contradicts_refuses(tmp_path):
    f = build(tmp_path, steps=7)
    p = f["train"] / "run_completion.json"
    p.write_text(json.dumps({**json.loads(p.read_text()), "final_step": 6}))
    with pytest.raises(TX.ExposureError, match="disagree"):
        TX.from_train_dir(f["train"], tmp_path)


def test_a_pack_that_is_not_the_bound_one_refuses(tmp_path):
    f = build(tmp_path, steps=7)
    z = dict(np.load(tmp_path / "pack" / "blocks.npz"))
    z["ce_mask"][0, 5] = not z["ce_mask"][0, 5]
    np.savez(tmp_path / "pack" / "blocks.npz", **z)
    with pytest.raises(TX.ExposureError, match="the plan binds"):
        TX.from_train_dir(f["train"], tmp_path)


def test_a_config_that_is_not_the_completed_run_s_refuses(tmp_path):
    f = build(tmp_path, steps=7)
    p = f["train"] / "config.json"
    p.write_text(json.dumps({**json.loads(p.read_text()), "seed": SEED + 1}))
    with pytest.raises(TX.ExposureError, match="not the config the run completed with"):
        TX.from_train_dir(f["train"], tmp_path)
