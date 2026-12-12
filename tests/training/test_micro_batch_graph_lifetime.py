"""No micro-batch's autograd graph outlives its backward (2026-12-12, after the maintainer's review of 6792129f).

`Trainer._accumulate` checked CE, KD, the hidden-state sum and the weighted total for finiteness through a dict of the
terms themselves, alive until the next micro-batch's forward reassigned it. A term weighted 0 never reaches the
backward, so its graph -- its saved tensors -- stayed alive through the next micro-batch's forward: in the gradient
monitor's base pass the hidden-state branch, in its auxiliary pass the CE and KD head rows. Two micro-batches' memory
overlapped. On 6792129f the toy model below holds 16 (base pass) and 14 (auxiliary pass) saved tensors of micro-batch
0 when micro-batch 1's forward starts; the fix keeps only detached scalars.

Real PyTorch autograd throughout: `torch.autograd.graph.saved_tensors_hooks` tags every tensor a graph saves with the
forward that saved it, and each forward's start counts the earlier ones a graph still holds. Covered: a training step
(`step_once`), the monitor's base and auxiliary passes (`gradient_monitor_batch`), and `_accumulate` directly under
the three weightings, each with two micro-batches. The probe itself changes no number (a run with it equals a run
without it, bit for bit: gradients, the Gram statistics, parameters, the optimizer's `state_dict`, the RNG, the
checkpoint), and a checkpoint written mid-run continues bit for bit like the uninterrupted run.
"""
from __future__ import annotations

import copy
import sys
import weakref
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_gradient_monitor import GM, LAM, hcfg, reference_gram, strict_lines, trainer  # noqa: E402
from test_hidden_state import cfg, student, teacher  # noqa: E402
from test_train import toy_blocks  # noqa: E402

from aadistill.training import train as T  # noqa: E402


class _Box:
    __slots__ = ("t", "__weakref__")

    def __init__(self, t):
        self.t = t


class SavedTensors:
    """Every tensor autograd saves, tagged with the forward (one `_micro_losses` call: a micro-batch) that saved it.
    ``at_start[k]`` is how many tensors saved by forwards before the k-th were still held by a graph when the k-th
    began. The pack hook keeps a DETACHED view: a saved output kept with its own ``grad_fn`` would sit in a reference
    cycle with its node and stay alive by itself."""

    def __init__(self, tr):
        self.live: list[tuple[int, weakref.ref]] = []
        self.forward = -1
        self.at_start: list[int] = []
        orig = tr._micro_losses

        def wrapped(*a, **k):
            self.at_start.append(self.alive(before=self.forward + 1))
            self.forward += 1
            return orig(*a, **k)
        tr._micro_losses = wrapped                     #: `_accumulate` calls ``self._micro_losses``

    def alive(self, before: int | None = None) -> int:
        return sum(1 for f, r in self.live if r() is not None and (before is None or f < before))

    def _pack(self, t):
        b = _Box(t.detach())
        self.live.append((self.forward, weakref.ref(b)))
        return b

    @staticmethod
    def _unpack(b):
        return b.t

    def hooks(self):
        return torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack)


def _batch(tr, idxs):
    lc = tr.cfg["loss"]
    ids, mask = tr.train_ids[idxs], tr.train_mask[idxs]
    content = None if tr.train_content is None else tr.train_content[idxs]
    ce_t = int(mask[:, 1:].sum())
    kd_t = int(T.prediction_mask(mask, lc["kd_scope"], content, input_ids=ids, think_ids=tr.think_ids).sum())
    return ids, mask, content, ce_t, kd_t


@pytest.mark.parametrize("weights", [(0.25, 1.0, LAM), (0.25, 1.0, 0.0), (0.0, 0.0, 1.0)],
                         ids=["training", "monitor_base_pass", "monitor_auxiliary_pass"])
def test_accumulate_frees_each_micro_batchs_graph_before_the_next_forward(tmp_path, weights):
    tr = trainer(tmp_path)
    assert tr.cfg["batch"]["blocks_per_step"] // tr.cfg["batch"]["micro_blocks"] == 2
    ids, mask, content, ce_t, kd_t = _batch(tr, [0, 3])
    probe = SavedTensors(tr)
    with probe.hooks():
        tr._accumulate(2, 1, ids, mask, content, None, ce_t, kd_t, weights, lambda *a, **k: None)
    assert probe.forward == 1 and len(probe.live) > 0          #: two forwards, and autograd saved tensors in them
    assert probe.at_start == [0, 0]
    assert probe.alive() == 0                                  #: and nothing after the last backward
    assert tr._micro_hidden is None


def test_a_training_step_frees_each_micro_batchs_graph_before_the_next_forward(tmp_path):
    tr = trainer(tmp_path)
    probe = SavedTensors(tr)
    with probe.hooks():
        tr.step_once()
        tr.step_once()
    assert probe.at_start == [0, 0, 0, 0] and probe.alive() == 0


def test_the_monitors_base_and_auxiliary_passes_free_each_micro_batchs_graph(tmp_path):
    """`gradient_monitor_batch`: the base pass (the hidden-state term weighted 0: its branch is never backpropagated)
    then the auxiliary pass (CE and KD weighted 0), two micro-batches each: no forward starts while an earlier one's
    saved tensors are held, the base pass's last included."""
    tr = trainer(tmp_path)
    tr.step_once()
    probe = SavedTensors(tr)
    with probe.hooks():
        got = tr.gradient_monitor_batch([0, 3])
    assert probe.forward == 3 and probe.at_start == [0, 0, 0, 0] and probe.alive() == 0
    assert got["whole"]["rho"] is not None


def test_the_probe_changes_no_number_and_the_gram_is_the_independent_one(tmp_path):
    """The same monitored run with and without the probe: the gradients' Gram statistics, every parameter, the
    optimizer's whole `state_dict` (``param_groups`` included), the RNG stream and the checkpoint are bit for bit
    equal; the monitor's Gram equals the independent computation that keeps both gradients in memory."""
    torch.manual_seed(7)
    plain = trainer(tmp_path / "plain")
    plain.run()
    rng_plain = torch.get_rng_state().clone()
    torch.manual_seed(7)
    probed = trainer(tmp_path / "probed")
    probe = SavedTensors(probed)
    with probe.hooks():
        probed.run()
    assert torch.equal(rng_plain, torch.get_rng_state())
    assert probe.at_start and set(probe.at_start) == {0}
    for (n, a), (_, b) in zip(plain.student.named_parameters(), probed.student.named_parameters()):
        assert torch.equal(a, b), n
    sa, sb = plain.opt.state_dict(), probed.opt.state_dict()
    assert sa["param_groups"] == sb["param_groups"]
    for k in sa["state"]:
        assert all(torch.equal(sa["state"][k][x], sb["state"][k][x]) for x in sa["state"][k])
    ca = torch.load(Path(plain.out_dir) / "checkpoints" / f"step_{plain.step:06d}" / "trainer_state.pt",
                    weights_only=True)
    cb = torch.load(Path(probed.out_dir) / "checkpoints" / f"step_{probed.step:06d}" / "trainer_state.pt",
                    weights_only=True)
    assert torch.equal(ca["torch_rng_state"], cb["torch_rng_state"])   #: (config_sha256 differs: it hashes out_dir)
    assert (ca["step"], ca["consumed_blocks"]) == (cb["step"], cb["consumed_blocks"])
    assert ca["optimizer"]["param_groups"] == cb["optimizer"]["param_groups"]
    ev = [[r for r in strict_lines(Path(t.out_dir) / "train_log.jsonl") if r["event"] == "gradient_monitor"]
          for t in (plain, probed)]
    assert [r["step"] for r in ev[0]] == GM["steps"]
    strip = ("seconds", "time")                                       #: wall-clock fields: everything else equal
    assert [{k: v for k, v in r.items() if k not in strip} for r in ev[0]] == \
           [{k: v for k, v in r.items() if k not in strip} for r in ev[1]]
    #: the Gram of the probed trainer's last state against the independent computation
    ref = reference_gram(probed, [0, 3])
    with probe.hooks():
        got = probed.gradient_monitor_batch([0, 3])
    whole = [sum(v[j] for v in ref.values()) for j in range(3)]
    want = T.gradient_geometry(*whole, LAM)
    for k in ("base_norm", "aux_norm", "rho", "cos", "cos_total"):
        assert got["whole"][k] == pytest.approx(want[k], rel=1e-9), k


def test_a_checkpoint_written_mid_run_continues_bit_for_bit_like_the_uninterrupted_run(tmp_path):
    over = {"schedule": {"total_steps": 4}, "checkpoint": {"save_every": 2, "keep_last": 3}}
    torch.manual_seed(5)
    whole = trainer(tmp_path / "whole", **copy.deepcopy(over))
    whole.run()
    torch.manual_seed(5)
    first = trainer(tmp_path / "split", **copy.deepcopy(over))
    for _ in range(2):
        first.step_once()
        if first._gradient_monitor_due(first.step):
            first.gradient_monitor()
    ck = first.save_checkpoint()
    second = T.Trainer(cfg(tmp_path / "split", hidden=hcfg(), gradient_monitor=copy.deepcopy(GM),
                           **copy.deepcopy(over)), student(), toy_blocks(), teacher=teacher(), device="cpu")
    second.student.load_state_dict(first.student.state_dict())
    second.restore(ck)
    probe = SavedTensors(second)
    with probe.hooks():
        second.run()
    assert set(probe.at_start) == {0}
    for (n, a), (_, b) in zip(whole.student.named_parameters(), second.student.named_parameters()):
        assert torch.equal(a, b), n
    sa, sb = whole.opt.state_dict(), second.opt.state_dict()
    assert sa["param_groups"] == sb["param_groups"]
    for k in sa["state"]:
        assert all(torch.equal(sa["state"][k][x], sb["state"][k][x]) for x in sa["state"][k])


@pytest.mark.parametrize("weights", [(0.25, 1.0, LAM), (0.25, 1.0, 0.0), (0.0, 0.0, 1.0)],
                         ids=["training", "monitor_base_pass", "monitor_auxiliary_pass"])
def test_after_each_backward_no_saved_tensor_is_held_and_the_gradient_is_the_same(tmp_path, weights):
    """Within a micro-batch too. The monitor's passes build only the terms they weigh (`_accumulate(...,
    build_unweighted=False)`): after each micro-batch's backward no saved tensor of it is held. Built anyway (as the
    monitor did on 6792129f), the term weighted 0 holds its graph through the backward -- in the base pass the
    hidden-state term keeps every logical layer's output, which a training step's backward releases layer by layer.
    The weighted terms' gradient is the same bit for bit either way (the student's forward is)."""
    grads, held = {}, {}
    for build in (True, False):
        tr = trainer(tmp_path / str(build))
        ids, mask, content, ce_t, kd_t = _batch(tr, [0, 3])
        probe = SavedTensors(tr)
        after_backward = []

        def mark(phase, micro=None):
            if phase == "backward":
                after_backward.append(probe.alive())
        with probe.hooks():
            tr._accumulate(2, 1, ids, mask, content, None, ce_t, kd_t, weights, mark, build_unweighted=build)
        grads[build] = {n: p.grad.clone() for n, p in tr.student.named_parameters() if p.grad is not None}
        held[build] = after_backward
    assert held[False] == [0, 0]
    if weights[2] == LAM:
        assert held[True] == [0, 0]                                   #: training builds and backpropagates every term
    else:
        assert all(x > 0 for x in held[True]), held[True]             #: the weight-0 term's graph, held to the end
    assert grads[True].keys() == grads[False].keys() and grads[True]
    for n in grads[True]:
        assert torch.equal(grads[True][n], grads[False][n]), n
