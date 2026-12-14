"""The read-only gradient monitor (`Trainer.gradient_monitor`, `gradient_monitor` config; 2026-12-11).

* its float64 Gram entries equal an independent computation that keeps both gradients in memory;
* a shared block's parameter is counted once (the unique tensors `named_parameters` lists), with its summed
  gradient over its calls;
* it is read-only: the weights, the optimizer state, the step, the data position, the learning rate, the RNG streams
  and the execution counters are the same after it, and the gradients are dropped;
* a run with the monitor trains bit for bit as the same run without it (CPU), and its events are strict JSON (an
  undefined cosine -- the final norm gets no hidden-state gradient -- is null with its reason);
* a checkpoint binds the monitor's configuration (a resume under another one is refused), and a resume under the
  same one continues it;
* a numeric failure inside the monitor is recorded, never a training decision;
* `gradient_geometry` on closed-form cases; the config's refusals.
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_hidden_state import SCHED, cfg, student, teacher  # noqa: E402
from test_train import toy_blocks  # noqa: E402

from aadistill.training import hidden_state as HS  # noqa: E402
from aadistill.training import train as T  # noqa: E402

GM = {"steps": [2, 4], "batches": [{"name": "a", "block_indices": [0, 3]}, {"name": "b", "block_indices": [5, 1]}],
      "block_pattern": r"^model\.layers\.(\d+)\.",
      "categories": {"attention": r"\.self_attn\.", "ffn": r"\.mlp\.", "block_norm": r"layernorm",
                     "final_norm": r"^model\.norm\.", "embedding": r"embed_tokens"}}
LAM = 2.5


def hcfg(weight=LAM):
    return {"weight": weight, "pairs": [[p, p] for p in range(len(SCHED))], "rows": "kd", "error": HS.TOKEN}


def trainer(tmp_path, monitor=True, **over):
    extra = {"gradient_monitor": copy.deepcopy(GM)} if monitor else {}
    return T.Trainer(cfg(tmp_path, hidden=hcfg(), **extra, **over), student(), toy_blocks(), teacher=teacher(),
                     device="cpu")


def strict_lines(path: Path) -> list[dict]:
    def no_constant(x):
        raise ValueError(f"bare {x}")
    return [json.loads(x, parse_constant=no_constant) for x in path.read_text().splitlines()]


def reference_gram(tr, idxs) -> dict:
    """g_b and g_m by the trainer's own accumulation, both kept in memory, per unique tensor (float64)."""
    lc = tr.cfg["loss"]
    ids, mask = tr.train_ids[idxs], tr.train_mask[idxs]
    content = None if tr.train_content is None else tr.train_content[idxs]
    ce_t = int(mask[:, 1:].sum())
    kd_t = int(T.prediction_mask(mask, lc["kd_scope"], content, input_ids=ids, think_ids=tr.think_ids).sum())
    out = []
    for w in ((lc["ce_weight"], lc["kd_weight"], 0.0), (0.0, 0.0, 1.0)):
        tr.opt.zero_grad(set_to_none=True)
        tr._accumulate(2, 1, ids, mask, content, None, ce_t, kd_t, w, lambda *a, **k: None)
        out.append({n: (torch.zeros_like(p) if p.grad is None else p.grad.detach().clone()).double()
                    for n, p in tr.student.named_parameters() if p.requires_grad})
    tr.opt.zero_grad(set_to_none=True)
    gb, gm = out
    return {n: (float((gb[n] * gb[n]).sum()), float((gm[n] * gm[n]).sum()), float((gb[n] * gm[n]).sum())) for n in gb}


def test_the_gram_entries_equal_an_independent_computation_and_shared_blocks_count_once(tmp_path):
    tr = trainer(tmp_path)
    tr.step_once()
    ref = reference_gram(tr, [0, 3])
    got = tr.gradient_monitor_batch([0, 3])
    names = [n for n, p in tr.student.named_parameters() if p.requires_grad]
    assert len(names) == len(set(names)) == len(ref)              #: a block used twice is one set of tensors
    assert len(SCHED) > len(set(SCHED))
    whole = [sum(v[j] for v in ref.values()) for j in range(3)]
    want = T.gradient_geometry(*whole, LAM)
    for k in ("base_norm", "aux_norm", "rho", "cos", "cos_total"):
        assert got["whole"][k] == pytest.approx(want[k], rel=1e-9), k
    blk1 = [sum(v[j] for n, v in ref.items() if n.startswith("model.layers.1.")) for j in range(3)]
    assert got["blocks"]["1"]["base_norm"] == pytest.approx(math.sqrt(blk1[0]), rel=1e-9)
    assert got["blocks"]["1"]["base_sq_share"] == pytest.approx(blk1[0] / whole[0], rel=1e-9)
    assert sum(b["aux_sq_share"] for b in got["blocks"].values()) == pytest.approx(1.0, rel=1e-9)
    assert set(got["logical_layers"]) == {str(p) for p in range(len(SCHED))}
    assert sum(v["direct_aux_share"] for v in got["logical_layers"].values()) == pytest.approx(1.0, rel=1e-9)
    #: the losses against the trainer's own accumulation building EVERY term (the monitor's passes build only the
    #: terms they weigh: CE / KD in the base pass, the hidden-state term in the auxiliary one)
    lc = tr.cfg["loss"]
    ids, mask = tr.train_ids[[0, 3]], tr.train_mask[[0, 3]]
    content = None if tr.train_content is None else tr.train_content[[0, 3]]
    ce_t = int(mask[:, 1:].sum())
    kd_t = int(T.prediction_mask(mask, lc["kd_scope"], content, input_ids=ids, think_ids=tr.think_ids).sum())
    acc = tr._accumulate(2, 1, ids, mask, content, None, ce_t, kd_t, (0.0, 0.0, 1.0), lambda *a, **k: None)
    tr.opt.zero_grad(set_to_none=True)
    assert got["losses"]["mse"] == pytest.approx(acc["hidden"] / acc["hidden_total"], rel=1e-12)
    assert got["losses"]["ce"] == pytest.approx(acc["ce"] / ce_t, rel=1e-12)
    assert got["losses"]["kd"] == pytest.approx(acc["kd"] / kd_t, rel=1e-12)
    assert got["losses"]["weighted"]["mse"] == pytest.approx(LAM * got["losses"]["mse"], rel=1e-12)


def test_the_final_norm_gets_no_hidden_state_gradient_and_its_cosine_is_null_with_a_reason(tmp_path):
    """The hidden-state term reads every logical layer BEFORE the final norm: the final norm's own gradient from it is
    exactly zero, so its cosine with the base gradient is undefined -- null with its reason, never NaN."""
    tr = trainer(tmp_path)
    got = tr.gradient_monitor_batch([0, 3])
    fn = got["categories"]["final_norm"]
    assert fn["aux_norm"] == 0.0 and fn["base_norm"] > 0
    assert fn["cos"] is None and fn["reasons"]["cos"] == "zero_auxiliary_gradient"
    assert fn["aux_sq_share"] == 0.0 and got["categories"]["block_norm"]["aux_norm"] > 0
    json.dumps(got, allow_nan=False)


def _readable(tr) -> dict:
    return {"params": {n: p.detach().clone() for n, p in tr.student.named_parameters()},
            "opt": {id(p): {k: v.clone() for k, v in s.items() if torch.is_tensor(v)} for p, s in tr.opt.state.items()},
            "lr": [g["lr"] for g in tr.opt.param_groups], "step": tr.step, "consumed": tr.consumed_blocks(),
            "rng": torch.get_rng_state().clone(),
            "counters": (tr._exec_logical, tr._exec_positions, tr._exec_nonpad),
            "training": tr.student.training}


def test_the_monitor_is_read_only(tmp_path):
    tr = trainer(tmp_path)
    tr.step_once()
    tr.step_once()
    before = _readable(tr)
    tr.gradient_monitor()
    after = _readable(tr)
    assert after["step"] == before["step"] and after["consumed"] == before["consumed"]
    assert after["lr"] == before["lr"] and after["counters"] == before["counters"]
    assert after["training"] == before["training"] and torch.equal(after["rng"], before["rng"])
    for n, p in before["params"].items():
        assert torch.equal(p, after["params"][n]), n
    for k, s in before["opt"].items():
        for kk, v in s.items():
            assert torch.equal(v, after["opt"][k][kk])
    assert all(p.grad is None for p in tr.student.parameters())


def test_a_run_with_the_monitor_trains_bit_for_bit_as_without_it(tmp_path):
    on, off = trainer(tmp_path / "on"), trainer(tmp_path / "off", monitor=False)
    torch.manual_seed(123)
    on.run()
    rng_on = torch.get_rng_state().clone()
    torch.manual_seed(123)
    off.run()
    assert torch.equal(rng_on, torch.get_rng_state())                 #: the RNG stream is the one without it
    for (n, a), (_, b) in zip(on.student.named_parameters(), off.student.named_parameters()):
        assert torch.equal(a, b), n
    for (pa, sa), (pb, sb) in zip(on.opt.state.items(), off.opt.state.items()):
        assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)   #: AdamW state bit for bit
    ca = torch.load(Path(on.out_dir) / "checkpoints" / f"step_{on.step:06d}" / "trainer_state.pt", weights_only=True)
    cb = torch.load(Path(off.out_dir) / "checkpoints" / f"step_{off.step:06d}" / "trainer_state.pt", weights_only=True)
    assert (ca["step"], ca["consumed_blocks"]) == (cb["step"], cb["consumed_blocks"])
    assert torch.equal(ca["torch_rng_state"], cb["torch_rng_state"])          #: the checkpoint's RNG too
    lo = [r for r in strict_lines(Path(on.out_dir) / "train_log.jsonl") if r["event"] == "train_step"]
    lf = [r for r in strict_lines(Path(off.out_dir) / "train_log.jsonl") if r["event"] == "train_step"]
    keys = ("step", "loss", "ce", "kd", "hidden", "grad_norm", "lr", "kd_positions")
    assert [{k: r.get(k) for k in keys} for r in lo] == [{k: r.get(k) for k in keys} for r in lf]
    ev = [r for r in strict_lines(Path(on.out_dir) / "train_log.jsonl") if r["event"] == "gradient_monitor"]
    assert [r["step"] for r in ev] == GM["steps"] and all(set(r["batches"]) == {"a", "b"} for r in ev)
    assert all(r["weight"] == LAM and "rho" in r["batches"]["a"]["whole"] for r in ev)


def test_step_0_reads_the_untrained_weights_before_the_first_update_and_changes_nothing(tmp_path):
    """2026-12-14 (V3-MSE-R-FL / V3-MSE-U-FL: new inits, so step 0 is measured in the run): a 0 in ``steps`` reads
    the initial weights once, before the first optimizer step; the run trains bit for bit as without the monitor."""
    gm0 = {**copy.deepcopy(GM), "steps": [0, 2]}
    on = T.Trainer(cfg(tmp_path / "on", hidden=hcfg(), gradient_monitor=gm0), student(), toy_blocks(),
                   teacher=teacher(), device="cpu")
    off = trainer(tmp_path / "off", monitor=False)
    torch.manual_seed(7)
    on.run()
    torch.manual_seed(7)
    off.run()
    for (n, a), (_, b) in zip(on.student.named_parameters(), off.student.named_parameters()):
        assert torch.equal(a, b), n
    rows = strict_lines(Path(on.out_dir) / "train_log.jsonl")
    ev = [i for i, r in enumerate(rows) if r["event"] == "gradient_monitor"]
    first_step = next(i for i, r in enumerate(rows) if r["event"] == "train_step")
    assert [rows[i]["step"] for i in ev] == [0, 2] and ev[0] < first_step     #: before the first update
    assert set(rows[ev[0]]["batches"]) == {"a", "b"}


def test_a_resumed_run_never_repeats_step_0(tmp_path):
    gm0 = {**copy.deepcopy(GM), "steps": [0, 4]}
    kw = dict(schedule={"total_steps": 4}, checkpoint={"save_every": 2, "keep_last": 3})
    tr = T.Trainer(cfg(tmp_path / "a", hidden=hcfg(), gradient_monitor=gm0, **kw), student(), toy_blocks(),
                   teacher=teacher(), device="cpu")
    for _ in range(2):
        tr.step_once()
    ck = tr.save_checkpoint()
    again = T.Trainer(cfg(tmp_path / "a", hidden=hcfg(), gradient_monitor=gm0, **kw), student(), toy_blocks(),
                      teacher=teacher(), device="cpu")
    again.restore(ck)
    again.run()
    ev = [r for r in strict_lines(Path(again.out_dir) / "train_log.jsonl") if r["event"] == "gradient_monitor"]
    assert [r["step"] for r in ev] == [4]


def test_a_checkpoint_binds_the_monitor_and_a_resume_under_it_continues_it(tmp_path):
    tr = trainer(tmp_path / "a", schedule={"total_steps": 4}, checkpoint={"save_every": 2, "keep_last": 3})
    for _ in range(2):
        tr.step_once()
    ck = tr.save_checkpoint()
    other = copy.deepcopy(GM)
    other["steps"] = [3]
    moved = T.Trainer(cfg(tmp_path / "a", hidden=hcfg(), gradient_monitor=other, schedule={"total_steps": 4},
                          checkpoint={"save_every": 2, "keep_last": 3}), student(), toy_blocks(), teacher=teacher(),
                      device="cpu")
    with pytest.raises(ValueError, match="different config"):
        moved.restore(ck)
    same = trainer(tmp_path / "a", schedule={"total_steps": 4}, checkpoint={"save_every": 2, "keep_last": 3})
    same.restore(ck)
    same.run()
    ev = [r for r in strict_lines(Path(same.out_dir) / "train_log.jsonl") if r["event"] == "gradient_monitor"]
    assert [r["step"] for r in ev] == [4]


def test_a_numeric_failure_inside_the_monitor_is_recorded_not_a_training_decision(tmp_path, monkeypatch):
    tr = trainer(tmp_path)
    tr.step_once()
    before = _readable(tr)

    def boom(_idx):
        raise T.NonFiniteTrainingError("synthetic", {"source": "test"})
    monkeypatch.setattr(tr, "gradient_monitor_batch", boom)
    out = tr.gradient_monitor()
    assert all(b["failed"] == "synthetic" for b in out["batches"].values())
    assert tr.step == before["step"] and torch.equal(torch.get_rng_state(), before["rng"])
    tr.step_once()                                                 #: training goes on


def test_gradient_geometry_closed_forms():
    g = T.gradient_geometry(4.0, 1.0, 1.0, 2.0)          #: ||b|| = 2, ||m|| = 1, <b, m> = 1, w = 2
    assert g["rho"] == pytest.approx(1.0) and g["cos"] == pytest.approx(0.5)
    assert g["cos_total"] == pytest.approx((4 + 2) / (2 * math.sqrt(4 + 4 + 4)))
    z = T.gradient_geometry(0.0, 1.0, 0.0, 2.0)
    assert z["rho"] is None and z["reasons"]["rho"] == "zero_base_gradient"
    n = T.gradient_geometry(float("nan"), 1.0, 0.0, 2.0)
    assert n["cos"] is None and n["reasons"]["cos"] == "nonfinite_gradient"
    json.dumps(n, allow_nan=False)


@pytest.mark.parametrize("bad", [
    {"steps": [-1]}, {"steps": [4, 2]}, {"steps": [99]}, {"batches": [{"name": "a", "block_indices": [0]}]},
    {"batches": [{"name": "a", "block_indices": [0, 1]}, {"name": "a", "block_indices": [2, 3]}]},
    {"block_pattern": r"layers\.\d+"}, {"categories": {}}, {"extra": 1}])
def test_the_config_refuses(tmp_path, bad):
    gm = {**copy.deepcopy(GM), **bad}
    with pytest.raises(ValueError):
        cfg(tmp_path, hidden=hcfg(), gradient_monitor=gm)
    with pytest.raises(ValueError, match="needs that term"):
        cfg(tmp_path, gradient_monitor=copy.deepcopy(GM))
