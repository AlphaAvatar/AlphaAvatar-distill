"""The three hidden-state errors (`aadistill.training.hidden_state`, 2026-12-11) through the real trainer.

* each error's step value equals its formula computed independently (float64) from states recorded apart;
* per-layer and per-token normalization differ on a constructed case, with the closed-form values;
* a step split into micro-batches gives the gradient of the whole batch in one micro-batch, for every error (and the
  per-layer error is NOT the mean of per-micro-batch ratios);
* a shared block's gradient is the sum of the gradients of its calls, unrolled into separate layers with the same
  weights;
* gradient checkpointing gives the same values and gradients (a recomputation registers nothing twice);
* the teacher gets no gradient; the gradient of the LAST logical layer's term alone reaches the first block (no
  detach between iterations);
* the supervised rows are the KD prediction rows;
* weight 0 is the path without the key, parameter for parameter, after two steps.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_hidden_state import GEOM, SCHED, cfg, student, teacher  # noqa: E402
from test_train import toy_blocks  # noqa: E402

from aadistill.training import hidden_state as HS  # noqa: E402
from aadistill.training.train import Trainer, objective_gradient, prediction_mask, stream_block_indices  # noqa: E402

ERRS = (HS.TOKEN, HS.RAW, HS.LAYER)
H = GEOM["hidden_size"]


def hcfg(error, weight=1.0, pairs=None):
    return {"weight": weight, "pairs": pairs or [[p, p] for p in range(len(SCHED))], "rows": "kd", "error": error}


def trainer(tmp_path, error, weight=1.0, pairs=None, **over):
    return Trainer(cfg(tmp_path, hidden=hcfg(error, weight, pairs), **over), student(), toy_blocks(),
                   teacher=teacher(), device="cpu")


def grads(tr):
    return {n: p.grad.detach().clone() for n, p in tr.student.named_parameters() if p.grad is not None}


class Recorder:
    """An independent hand-over target: records every logical layer's output at the rows (no loss)."""

    def __init__(self, rows, layers):
        self.rows, self.targets, self.got = rows, {p: None for p in layers}, {}

    def add(self, layer, hidden):
        self.got[layer] = hidden.detach().reshape(-1, hidden.shape[-1]).index_select(0, self.rows).double()


def reference(tr, step, error):
    """The step's error from its formula, float64, from states recorded apart from `HiddenSupervision`."""
    c = tr.cfg
    bps, micro = c["batch"]["blocks_per_step"], c["batch"]["micro_blocks"]
    idxs = stream_block_indices(tr.train_ids.shape[0], c["seed"], step * bps, bps)
    ids, mask = tr.train_ids[idxs], tr.train_mask[idxs]
    content = None if tr.train_content is None else tr.train_content[idxs]
    pairs = tr.hidden_pairs
    sq = {p: [] for p, _ in pairs}
    en = {p: [] for p, _ in pairs}
    for i in range(0, bps, micro):
        mi, mm = ids[i:i + micro], mask[i:i + micro]
        mc = None if content is None else content[i:i + micro]
        kd = prediction_mask(mm, c["loss"]["kd_scope"], mc, input_ids=mi, think_ids=tr.think_ids).bool()
        rows = HS.flat_rows(kd)
        with torch.no_grad(), HS.capture_layer_outputs(tr.teacher, HS.teacher_layers(pairs), rows) as got:
            tr.teacher(mi, use_cache=False)
        rec = Recorder(rows, [p for p, _ in pairs])
        with torch.no_grad():
            tr.student.get_decoder()(input_ids=mi, use_cache=False, hidden_supervision=rec)
        for p, t in pairs:
            h = got[t].double()
            d = rec.got[p] - h
            sq[p].append((d * d).sum(-1))
            en[p].append((h * h).sum(-1))
    L = len(pairs)
    sq = {p: torch.cat(v) for p, v in sq.items()}
    en = {p: torch.cat(v) for p, v in en.items()}
    m = next(iter(sq.values())).numel()
    if error == HS.TOKEN:
        return float(sum((sq[p] / en[p]).sum() for p in sq) / (L * m))
    if error == HS.RAW:
        return float(sum(sq[p].sum() for p in sq) / (L * m * H))
    return float(sum(sq[p].sum() / en[p].sum() for p in sq) / L)


@pytest.mark.parametrize("error", ERRS)
def test_each_errors_step_value_is_its_formula(tmp_path, error):
    tr = trainer(tmp_path, error)
    for step in (0, 1):
        got = objective_gradient(tr, step, (0.0, 0.0, 1.0))
        value = got["hidden"] / got["hidden_total"]
        assert value == pytest.approx(reference(tr, step, error), rel=2e-5)
        assert got["hidden_total"] == HS.step_normalizer(error, len(SCHED), got["kd_total"], H)


def test_per_layer_and_per_token_normalization_differ_on_a_constructed_case():
    """One layer, two rows: target energies 1 and 100, squared errors 1 and 1 (s = h + e, ||e|| = 1).
    per token: (1/1 + 1/100) / 2 = 0.505; per layer: (1 + 1) / (1 + 100) = 2/101; plain: 2 / (2 x 4) = 0.25."""
    h = torch.tensor([[1.0, 0, 0, 0], [10.0, 0, 0, 0]], dtype=torch.float64)
    s = (h + torch.tensor([[0, 1.0, 0, 0], [0, 0, 1.0, 0]], dtype=torch.float64)).reshape(1, 2, 4)
    rows = torch.tensor([0, 1])
    vals = {}
    for e in ERRS:
        sup = HS.HiddenSupervision(rows, {0: h}, error=e, layer_energy=HS.layer_energy([{0: h}]))
        sup.add(0, s)
        sup.finish()
        vals[e] = float(sup.loss_sum) / HS.step_normalizer(e, 1, 2, 4)
    assert vals[HS.TOKEN] == pytest.approx(0.505, rel=1e-12)
    assert vals[HS.LAYER] == pytest.approx(2 / 101, rel=1e-12)
    assert vals[HS.RAW] == pytest.approx(0.25, rel=1e-12)


@pytest.mark.parametrize("error", ERRS)
def test_micro_batches_accumulate_to_the_whole_batchs_gradient(tmp_path, error):
    split = trainer(tmp_path / "a", error, batch={"blocks_per_step": 2, "micro_blocks": 1})
    whole = trainer(tmp_path / "b", error, batch={"blocks_per_step": 2, "micro_blocks": 2})
    a = objective_gradient(split, 0, (0.0, 0.0, 1.0))
    b = objective_gradient(whole, 0, (0.0, 0.0, 1.0))
    assert a["block_indices"] == b["block_indices"]
    assert a["hidden"] / a["hidden_total"] == pytest.approx(b["hidden"] / b["hidden_total"], rel=1e-5)
    ga, gb = grads(split), grads(whole)
    assert set(ga) == set(gb)
    for n in ga:
        assert torch.allclose(ga[n], gb[n], rtol=1e-4, atol=1e-7), n
    if error == HS.LAYER:
        assert a["layer_energy"] == pytest.approx(b["layer_energy"], rel=1e-9) and len(a["layer_energy"]) == len(SCHED)


def _unrolled(tr):
    """The recurrent student's weights unrolled into a Qwen3 with one layer (its own parameters) per logical layer,
    whose decoder hands each layer's output over by a forward hook (no checkpointing here)."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    un = Qwen3ForCausalLM(Qwen3Config(num_hidden_layers=len(SCHED), **GEOM)).float()
    sd = {}
    for n, v in tr.student.state_dict().items():
        if n.startswith("model.layers."):
            b, rest = n[len("model.layers."):].split(".", 1)
            for p, bb in enumerate(SCHED):
                if bb == int(b):
                    sd[f"model.layers.{p}.{rest}"] = v.clone()
        else:
            sd[n] = v.clone()
    missing, unexpected = un.load_state_dict(sd, strict=False)
    assert not unexpected and all(k == "lm_head.weight" for k in missing)
    dec = un.get_decoder()
    real = dec.forward

    def forward(*a, hidden_supervision=None, **k):
        hooks = []
        if hidden_supervision is not None:
            for p in sorted(hidden_supervision.targets):
                hooks.append(dec.layers[p].register_forward_hook(
                    lambda _m, _i, out, p=p: hidden_supervision.add(p, out[0] if isinstance(out, tuple) else out)))
        try:
            return real(*a, **k)
        finally:
            for h in hooks:
                h.remove()
    dec.forward = forward
    dec.supports_hidden_supervision = True
    return un


@pytest.mark.parametrize("error", ERRS)
def test_a_shared_blocks_gradient_is_the_sum_of_its_calls_unrolled(tmp_path, error):
    """The recurrent student against the same weights unrolled into one Qwen3 layer per logical layer (separate
    parameters): the same loss, and each shared parameter's gradient is the sum of its calls' gradients."""
    tr = trainer(tmp_path / "r", error)
    a = objective_gradient(tr, 0, (0.0, 0.0, 1.0))
    g_shared = grads(tr)
    tr2 = Trainer(cfg(tmp_path / "u", hidden=hcfg(error)), _unrolled(tr), toy_blocks(), teacher=teacher(),
                  device="cpu")
    b = objective_gradient(tr2, 0, (0.0, 0.0, 1.0))
    assert a["hidden"] == pytest.approx(b["hidden"], rel=1e-5)
    g_un = grads(tr2)
    n_checked = 0
    for n, g in g_shared.items():
        if not n.startswith("model.layers."):
            continue
        blk, rest = n[len("model.layers."):].split(".", 1)
        want = sum(g_un[f"model.layers.{p}.{rest}"] for p, bb in enumerate(SCHED) if bb == int(blk))
        assert torch.allclose(g, want, rtol=1e-4, atol=1e-7), n
        n_checked += 1
    assert n_checked >= 3 * 9


@pytest.mark.parametrize("error", ERRS)
def test_checkpointing_gives_the_same_values_and_gradients(tmp_path, error):
    a = trainer(tmp_path / "a", error, gradient_checkpointing=False)
    b = trainer(tmp_path / "b", error, gradient_checkpointing=True)
    ra, rb = objective_gradient(a, 0, (0.0, 0.0, 1.0)), objective_gradient(b, 0, (0.0, 0.0, 1.0))
    assert ra["hidden"] == pytest.approx(rb["hidden"], rel=1e-6)
    ga, gb = grads(a), grads(b)
    for n in ga:
        assert torch.allclose(ga[n], gb[n], rtol=1e-4, atol=1e-7), n


@pytest.mark.parametrize("error", ERRS)
def test_the_teacher_gets_no_gradient_and_the_last_layers_term_reaches_the_first_block(tmp_path, error):
    last = len(SCHED) - 1
    tr = trainer(tmp_path, error, pairs=[[last, last]], gradient_checkpointing=True)
    objective_gradient(tr, 0, (0.0, 0.0, 1.0))
    assert all(p.grad is None for p in tr.teacher.parameters())
    g = grads(tr)
    for b in range(max(SCHED) + 1):
        assert any(n.startswith(f"model.layers.{b}.") and float(v.abs().sum()) > 0 for n, v in g.items()), b


def test_the_supervised_rows_are_the_kd_rows(tmp_path, monkeypatch):
    seen = []

    class Watched(HS.HiddenSupervision):
        def __init__(self, rows, targets, **kw):
            seen.append(rows.clone())
            super().__init__(rows, targets, **kw)
    monkeypatch.setattr(HS, "HiddenSupervision", Watched)
    for error in ERRS:
        seen.clear()
        tr = trainer(tmp_path / error, error)
        got = objective_gradient(tr, 0, (0.0, 0.0, 1.0))
        c = tr.cfg
        ids = tr.train_ids[got["block_indices"]]
        mask = tr.train_mask[got["block_indices"]]
        content = None if tr.train_content is None else tr.train_content[got["block_indices"]]
        want = []
        for i in range(ids.shape[0]):
            kd = prediction_mask(mask[i:i + 1], c["loss"]["kd_scope"], None if content is None else content[i:i + 1],
                                 input_ids=ids[i:i + 1], think_ids=tr.think_ids).bool()
            want.append(HS.flat_rows(kd))
        assert len(seen) == len(want)
        assert all(torch.equal(a, b) for a, b in zip(seen, want))
        assert sum(int(r.numel()) for r in seen) == got["kd_total"]


@pytest.mark.parametrize("error", ERRS)
def test_weight_zero_is_the_path_without_the_key(tmp_path, error):
    base = Trainer(cfg(tmp_path / "0"), student(), toy_blocks(), teacher=teacher(), device="cpu")
    zero = Trainer(cfg(tmp_path / "z", hidden=hcfg(error, weight=0.0)), student(), toy_blocks(), teacher=teacher(),
                   device="cpu")
    for _ in range(2):
        o0, oz = base.step_once(), zero.step_once()
        assert o0["ce"] == oz["ce"] and o0["kd"] == oz["kd"] and o0["grad_norm"] == oz["grad_norm"]
        assert oz["hidden"] is not None and oz["hidden_weight"] == 0.0 and oz["loss"] == o0["loss"]
    for (n, a), (_, b) in zip(base.student.named_parameters(), zero.student.named_parameters()):
        assert torch.equal(a, b), n


def test_layer_energy_and_supervision_refuse_what_they_cannot_compute():
    rows = torch.tensor([0])
    with pytest.raises(HS.HiddenStateError):
        HS.layer_energy([{0: torch.zeros(1, 4)}])
    with pytest.raises(HS.HiddenStateError):
        HS.layer_energy([{0: torch.tensor([[float("nan"), 1.0]])}])
    with pytest.raises(HS.HiddenStateError):
        HS.HiddenSupervision(rows, {0: torch.ones(1, 4)}, error=HS.LAYER)          #: no step energies
    with pytest.raises(HS.HiddenStateError):
        HS.HiddenSupervision(rows, {0: torch.tensor([[float("inf"), 1.0]])}, error=HS.RAW)
    sup = HS.HiddenSupervision(rows, {0: torch.ones(1, 4)}, error=HS.RAW)
    sup.add(0, torch.full((1, 1, 4), float("nan")))
    with pytest.raises(HS.HiddenStateError):
        sup.finish()
    with pytest.raises(HS.HiddenStateError):
        HS.step_normalizer("cosine_v1", 1, 1, 1)


def test_the_new_errors_have_their_own_identity_and_the_old_one_is_unchanged():
    old = HS.objective_identity(hcfg(HS.TOKEN))
    assert old["objective"] == "hidden_state_relative_squared_error/v1" and old["reduction"] == HS.REDUCTION_ID
    ids = {HS.objective_identity(hcfg(e))["objective"] for e in ERRS}
    assert len(ids) == 3
    _ = copy.deepcopy(old)
