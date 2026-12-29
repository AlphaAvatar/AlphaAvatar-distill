"""``loss.module_output.excluded_terms`` (`aadistill.training.module_output`, 2026-12-29) through the real trainer, on
the tiny Qwen3 and recurrent-depth models of `test_module_output`.

* without the key, or with every list empty, the term, its gradient and its identities are the ones before, bit for
  bit;
* an excluded (logical layer, point) term is not built: the step's term is the formula over the RETAINED terms, each
  point re-averaged over its own retained layers (``1 / (P |S_p|)``), and its gradient is autograd's of that
  reference -- an explicit float64 sum over the retained terms only;
* attention and FFN are excluded and re-reduced independently;
* the calls of one shared block are excluded independently: excluding one call's FFN keeps the block's other call's
  FFN term and every attention term, and the block's FFN parameters still get the kept call's gradient;
* no parameter is frozen and no gradient path is cut: an excluded position's module still gets the gradient of the
  terms downstream of it;
* under activation checkpointing (every block recomputed) the term and gradient are the same and each retained term
  is collected once;
* refused: a point that is not configured, a layer out of range or not an int, a repeated layer, a point left with
  no supervised layer.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_module_output import (LAYERS, SCHED, capture_all, capture_calls, cfg, logical_cfg, module_cfg,  # noqa: E402
                                recurrent_student, student, teacher, uneven_blocks)

from aadistill.training import hidden_state as HS  # noqa: E402
from aadistill.training import module_output as MO  # noqa: E402
from aadistill.training.train import Trainer, objective_gradient  # noqa: E402

POINTS = ("attention", "ffn")


def reference_retained(s_model, t_model, ids, mask, excluded, sched=None):
    """``sum_p 1/P * 1/(|S_p| |M|) sum_{l in S_p} sum_rows ||s - t||^2 / ||t||^2`` in float64 over the RETAINED
    terms only (``excluded``: {point: set of logical layers}); logical layer l against teacher block l."""
    tg, th = capture_all(t_model)
    with torch.no_grad():
        t_model.model(input_ids=ids, use_cache=False)
    for h in th:
        h.remove()
    sg, sh = (capture_calls(s_model, sched) if sched is not None else capture_all(s_model))
    s_model.model(input_ids=ids, use_cache=False)
    for h in sh:
        h.remove()
    rows = HS.flat_rows(mask[:, 1:])
    kept = {p: [l for l in range(LAYERS) if l not in excluded.get(p, ())] for p in POINTS}
    total = torch.zeros((), dtype=torch.float64)
    for (l, p), s in sg.items():
        if l in excluded.get(p, ()):
            continue
        s_r = s.reshape(-1, 32)[rows].double()
        t_r = tg[(l, p)].reshape(-1, 32)[rows].double()
        total = total + (((s_r - t_r) ** 2).sum(-1) / (t_r ** 2).sum(-1)).sum() / (len(POINTS) * len(kept[p]))
    return total / rows.numel(), rows.numel()


def grad_of(tmp_path, module, model_fn, gc=False, blocks=None):
    tr = Trainer(cfg(tmp_path, module=module, gradient_checkpointing=gc), model_fn(), blocks or uneven_blocks(),
                 teacher=teacher(), device="cpu")
    acc = objective_gradient(tr, 0, (0.0, 0.0, 0.0, 1.0), build_unweighted=False)
    grads = {n: p.grad.clone() for n, p in tr.student.named_parameters() if p.grad is not None}
    return tr, acc, grads


def test_no_key_and_empty_lists_are_the_term_before_bit_for_bit(tmp_path):
    _, a, ga = grad_of(tmp_path / "none", module_cfg(1.0), student)
    _, b, gb = grad_of(tmp_path / "empty", {**module_cfg(1.0), "excluded_terms": {"attention": [], "ffn": []}},
                       student)
    assert a["module"] == b["module"] and a["module_by_term"] == b["module_by_term"]
    assert ga.keys() == gb.keys() and all(torch.equal(ga[n], gb[n]) for n in ga)
    s, t = student(), teacher()
    lay_a, lay_b = MO.resolve(module_cfg(), s, t), MO.resolve({**module_cfg(), "excluded_terms": {}}, s, t)
    assert lay_a.weights == lay_b.weights and lay_a.terms == lay_b.terms
    assert MO.objective_identity(module_cfg(), lay_a) == MO.objective_identity({**module_cfg(), "excluded_terms": {}},
                                                                               lay_b)
    assert MO.implementation_identity(module_cfg(), lay_a) == MO.implementation_identity(
        {**module_cfg(), "excluded_terms": {"ffn": []}}, lay_b)


def test_an_excluded_term_is_not_built_and_each_point_is_re_averaged_over_its_retained_layers(tmp_path):
    ex = {"ffn": [1]}
    module = {**module_cfg(1.0), "excluded_terms": ex}
    lay = MO.resolve(module, student(), teacher())
    assert (1, "ffn") not in lay.terms and len(lay.terms) == 2 * LAYERS - 1
    #: attention and FFN re-reduced independently: attention keeps 1 / (P L), FFN gets 1 / (P (L - 1))
    assert lay.weights == {"attention": pytest.approx(1 / (2 * LAYERS)), "ffn": pytest.approx(1 / (2 * (LAYERS - 1)))}
    blocks = uneven_blocks()
    tr, acc, g = grad_of(tmp_path, module, student, blocks=blocks)
    assert sorted(acc["module_by_term"]) == sorted(k for k in ((l, p) for l in range(LAYERS) for p in POINTS)
                                                   if k != (1, "ffn"))
    idx = acc["block_indices"]
    ref_s = student()
    want, n_rows = reference_retained(ref_s, teacher(), blocks[0][idx], blocks[1][idx], {"ffn": {1}})
    assert acc["module_total"] == n_rows
    assert float(acc["module"]) / acc["module_total"] == pytest.approx(float(want), rel=1e-5)
    want.backward()
    for n, p in ref_s.named_parameters():                  #: autograd of the explicit retained-terms reference
        if p.grad is not None and float(p.grad.abs().sum()) > 0:
            assert torch.allclose(g[n], p.grad.float(), rtol=1e-4, atol=1e-7), n
    #: nothing frozen, no path cut: block 1's FFN still learns from the terms downstream of it (block 2's), and the
    #: excluded term's own module is a parameter like any other
    assert float(g["model.layers.1.mlp.down_proj.weight"].abs().sum()) > 0
    assert all(p.requires_grad for p in tr.student.parameters())
    ident = MO.objective_identity(module, lay)
    assert ident["excluded_terms"] == {"ffn": [1]} and ident["terms"] == 2 * LAYERS - 1
    assert MO.implementation_identity(module, lay)["excluded_terms"] == {"ffn": [1]}


def test_one_call_of_a_shared_block_is_excluded_independently_of_its_other_call(tmp_path):
    #: SCHED = (0, 0, 1): block 0 executes logical layers 0 and 1; exclude only logical layer 1's FFN
    module = {**logical_cfg(1.0), "excluded_terms": {"ffn": [1]}}
    blocks = uneven_blocks()
    tr, acc, g = grad_of(tmp_path, module, recurrent_student, blocks=blocks)
    assert (0, "ffn") in acc["module_by_term"] and (1, "ffn") not in acc["module_by_term"]
    assert (0, "attention") in acc["module_by_term"] and (1, "attention") in acc["module_by_term"]
    idx = acc["block_indices"]
    ref_s = recurrent_student()
    want, _ = reference_retained(ref_s, teacher(), blocks[0][idx], blocks[1][idx], {"ffn": {1}}, sched=SCHED)
    assert float(acc["module"]) / acc["module_total"] == pytest.approx(float(want), rel=1e-5)
    want.backward()
    for n, p in ref_s.named_parameters():
        if p.grad is not None and float(p.grad.abs().sum()) > 0:
            assert torch.allclose(g[n], p.grad.float(), rtol=1e-4, atol=1e-7), n
    assert float(g["model.layers.0.mlp.down_proj.weight"].abs().sum()) > 0     #: the kept call's FFN gradient
    assert len(list(tr.student.parameters())) == len({id(x) for x in tr.student.parameters()})   #: registered once


def test_checkpointing_with_excluded_terms_collects_each_retained_term_once(tmp_path):
    module = {**logical_cfg(1.0), "excluded_terms": {"ffn": [1], "attention": [2]}}
    blocks = uneven_blocks()
    _, a, ga = grad_of(tmp_path / "off", module, recurrent_student, gc=False, blocks=blocks)
    tr, b, gb = grad_of(tmp_path / "on", module, recurrent_student, gc=True, blocks=blocks)
    assert a["module"] == pytest.approx(b["module"], rel=1e-6)
    assert sorted(b["module_by_term"]) == sorted(a["module_by_term"])
    assert len(b["module_by_term"]) == 2 * LAYERS - 2
    for n in ga:
        assert torch.allclose(ga[n], gb[n], rtol=1e-5, atol=1e-8), n
    assert not any(m._forward_hooks for blk in tr.student.model.layers for m in (blk.self_attn.o_proj,
                                                                                  blk.mlp.down_proj))
    assert not tr.module_buffers.leased
    out = tr.step_once()                                   #: a whole training step: the logs carry the kept terms
    assert sorted(out["module_by_point_layer"]["ffn"], key=int) == ["0", "2"]
    assert sorted(out["module_by_point_layer"]["attention"], key=int) == ["0", "1"]


@pytest.mark.parametrize("ex,match", [({"ffn": [0, 1, 2]}, "no supervised layer"),
                                      ({"ffn": [3]}, "logical layers"),
                                      ({"gate": [0]}, "not configured"),
                                      ({"ffn": [1, 1]}, "distinct"),
                                      ({"ffn": ["1"]}, "distinct"),
                                      ({"ffn": [True]}, "distinct"),
                                      ([1], "must be an object")])
def test_exclusions_that_cannot_be_computed_are_refused(ex, match):
    module = {**module_cfg(1.0), "excluded_terms": ex}
    with pytest.raises(HS.HiddenStateError, match=match):
        MO.validate_config(module)
        MO.resolve(module, student(), teacher())


def test_an_excluded_point_must_be_configured_even_when_only_one_point_is():
    module = {**module_cfg(1.0, points=("ffn",)), "excluded_terms": {"attention": [0]}}
    with pytest.raises(HS.HiddenStateError, match="not configured"):
        MO.validate_config(module)
