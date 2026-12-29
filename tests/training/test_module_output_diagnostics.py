"""``loss.module_output.diagnose_excluded`` (`aadistill.training.module_output`, 2026-12-29) through the real trainer,
on the tiny Qwen3 and recurrent-depth models of `test_module_output`.

* absent or false: every number, log and identity is the one without the key, bit for bit;
* true: the loss, every parameter's gradient and the update are bit-identical to the same config without the key,
  with and without gradient checkpointing, over micro-batches with different KD row counts -- the diagnostic never
  changes a gradient, and ``module_by_term`` (what the micro-batch evidence and the coefficient diagnostic's passes
  read) stays the optimized term's;
* each diagnosed value is the excluded term's error: an explicit float64 reference, and bit for bit the value the
  same term has when it is built (the same reduction on the same forward);
* ``mos_full`` is the term before exclusion (the float64 reference with nothing excluded, and the run that excludes
  nothing); ``mos_robust`` is ``aux``, ``mos_robust_weighted`` the weight times it; ``module`` stays the optimized term;
* a shared block's calls: one call diagnosed, the others supervised, each its own;
* a checkpoint recompute collects no diagnosed term twice;
* a non-finite diagnostic is logged as it is (named, strict JSON) and refuses nothing, while a non-finite built term
  (a zero target energy, a non-finite student term) still refuses as before;
* the host buffers grow by exactly the diagnosed terms' targets; validation reports the diagnostic too;
* refused: diagnostics with nothing excluded, a value that is not a bool, a summary of a term nobody diagnosed.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_module_output import (LAYERS, SCHED, _Count, capture_all, capture_calls, cfg, logical_cfg,  # noqa: E402
                                module_cfg, recurrent_student, reference_aux, student, teacher, uneven_blocks)
from test_module_output_excluded import reference_retained  # noqa: E402

from aadistill.training import hidden_state as HS  # noqa: E402
from aadistill.training import module_output as MO  # noqa: E402
from aadistill.training.train import (NonFiniteTrainingError, Trainer, objective_gradient,  # noqa: E402
                                      validate_train_config)

POINTS = ("attention", "ffn")
EX = {"ffn": [1], "attention": [2]}
FULL = (0.25, 1.0, 0.0, 1.0)                     #: CE + KD + the module-output term: the training objective


def excl(ex=EX, base=module_cfg, weight=1.0):
    return {**base(weight), "excluded_terms": ex}


def diag(ex=EX, base=module_cfg, weight=1.0):
    return {**excl(ex, base, weight), "diagnose_excluded": True}


def trainer(tmp_path, module, model_fn=student, gc=False, blocks=None, t_model=None, **kw):
    return Trainer(cfg(tmp_path, module=module, gradient_checkpointing=gc, **kw), model_fn(), blocks or uneven_blocks(),
                   teacher=t_model or teacher(), device="cpu")


def gradient(tmp_path, module, model_fn=student, gc=False, weights=FULL, **kw):
    tr = trainer(tmp_path, module, model_fn, gc, **kw)
    acc = objective_gradient(tr, 0, weights)
    grads = {n: p.grad.clone() for n, p in tr.student.named_parameters() if p.grad is not None}
    return tr, acc, grads


def stepped(tmp_path, module, model_fn=student, gc=False, **kw):
    tr = trainer(tmp_path, module, model_fn, gc, **kw)
    out = tr.step_once()
    return tr, out, {n: p.detach().clone() for n, p in tr.student.named_parameters()}


def reference_terms(s_model, t_model, ids, mask, sched=None):
    """Every (logical layer, point) term's float64 sum over the KD rows of ``||s - t||^2 / ||t||^2`` -- nothing
    excluded, from the reference's own hooks (`capture_all` / `capture_calls`), independent of the code under test."""
    tg, th = capture_all(t_model)
    with torch.no_grad():
        t_model.model(input_ids=ids, use_cache=False)
    for h in th:
        h.remove()
    sg, sh = capture_calls(s_model, sched) if sched is not None else capture_all(s_model)
    with torch.no_grad():
        s_model.model(input_ids=ids, use_cache=False)
    for h in sh:
        h.remove()
    rows = HS.flat_rows(mask[:, 1:])
    out = {}
    for (l, p), s in sg.items():
        s_r = s.reshape(-1, 32)[rows].double()
        t_r = tg[(l, p)].reshape(-1, 32)[rows].double()
        out[(l, p)] = float((((s_r - t_r) ** 2).sum(-1) / (t_r ** 2).sum(-1)).sum())
    return out, rows.numel()


def batch_of(acc, blocks=None):
    blocks = blocks or uneven_blocks()
    idx = acc["block_indices"]
    return blocks[0][idx], blocks[1][idx]


def same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[n], b[n]) for n in a)


# ---- (a) absent or false: the term before, bit for bit --------------------------------------------------------------

@pytest.mark.parametrize("ex", [EX, None])
def test_absent_or_false_is_the_term_before_bit_for_bit(tmp_path, ex):
    base = excl(ex) if ex else module_cfg(1.0)
    off = {**base, "diagnose_excluded": False}
    _, a, ga = gradient(tmp_path / "a", base)
    _, b, gb = gradient(tmp_path / "b", off)
    assert a.keys() == b.keys() and "module_diagnosed_by_term" not in b
    assert (a["ce"], a["kd"], a["module"], a["module_by_term"]) == (b["ce"], b["kd"], b["module"], b["module_by_term"])
    assert same(ga, gb)
    _, sa, pa = stepped(tmp_path / "sa", base)
    _, sb, pb = stepped(tmp_path / "sb", off)
    assert sa == sb and "module_diagnostic" not in sb and same(pa, pb)
    s, t = student(), teacher()
    la, lb = MO.resolve(base, s, t), MO.resolve(off, s, t)
    assert (la.terms, la.weights, la.diagnosed, lb.diagnosed) == (lb.terms, lb.weights, [], [])
    assert MO.objective_identity(base, la) == MO.objective_identity(off, lb)
    assert MO.implementation_identity(base, la) == MO.implementation_identity(off, lb)
    assert "diagnosed_terms" not in MO.implementation_identity(off, lb)


# ---- (b) the diagnostic never changes the loss, a gradient or the update -------------------------------------------

@pytest.mark.parametrize("gc", [False, True], ids=["no_checkpointing", "checkpointing"])
@pytest.mark.parametrize("layers", ["same_index", "logical_position"])
def test_diagnostics_never_change_the_loss_a_gradient_or_the_update(tmp_path, gc, layers):
    base, model_fn = ((module_cfg, student) if layers == "same_index" else (logical_cfg, recurrent_student))
    tr, a, ga = gradient(tmp_path / "off", excl(base=base), model_fn, gc)
    _, b, gb = gradient(tmp_path / "on", diag(base=base), model_fn, gc)
    _, mask = batch_of(a)
    kd_rows = [int(r) for r in mask[:, 1:].sum(1)]
    assert len(kd_rows) == 2 and kd_rows[0] != kd_rows[1] and tr.cfg["batch"]["micro_blocks"] == 1
    #: the loss's parts, the optimized term and its per-term values, every gradient: bit for bit
    for k in ("ce", "kd", "module", "module_total", "module_rows", "module_by_term", "module_points"):
        assert a[k] == b[k], k
    assert same(ga, gb)
    assert sorted(b["module_diagnosed_by_term"]) == sorted((l, p) for p, ls in EX.items() for l in ls)
    assert not set(b["module_diagnosed_by_term"]) & set(b["module_by_term"])
    #: a whole training step: the loss, the gradient norm and the updated parameters
    _, sa, pa = stepped(tmp_path / "s_off", excl(base=base), model_fn, gc)
    _, sb, pb = stepped(tmp_path / "s_on", diag(base=base), model_fn, gc)
    for k in ("loss", "ce", "kd", "module", "module_weight", "module_by_point", "grad_norm"):
        assert sa[k] == sb[k], k
    assert same(pa, pb)


# ---- (c) the diagnosed values are the excluded terms' errors -------------------------------------------------------

def test_the_diagnosed_values_are_the_excluded_terms_errors(tmp_path):
    _, b, _ = gradient(tmp_path / "on", diag())
    ids, mask = batch_of(b)
    want, n_rows = reference_terms(student(), teacher(), ids, mask)
    assert b["module_total"] == n_rows
    for k, v in b["module_diagnosed_by_term"].items():
        assert v == pytest.approx(want[k], rel=1e-5), k
    for k, v in b["module_by_term"].items():
        assert v == pytest.approx(want[k], rel=1e-5), k
    #: the built terms' reduction exactly: the value the same term has when it is built, on the same forward
    _, whole, _ = gradient(tmp_path / "whole", module_cfg(1.0))
    assert all(v == whole["module_by_term"][k] for k, v in b["module_diagnosed_by_term"].items())
    assert all(v == whole["module_by_term"][k] for k, v in b["module_by_term"].items())
    #: the optimized term is still the retained one
    robust, _ = reference_retained(student(), teacher(), ids, mask, {p: set(ls) for p, ls in EX.items()})
    assert b["module"] / b["module_total"] == pytest.approx(float(robust.detach()), rel=1e-5)


# ---- (d) the full term, the robust term, the weighted term ---------------------------------------------------------

def test_the_full_term_is_the_term_before_exclusion_and_the_robust_one_is_optimized(tmp_path):
    w = 0.5
    tr, out, _ = stepped(tmp_path / "on", diag(weight=w))
    _, whole, _ = stepped(tmp_path / "whole", module_cfg(w))
    d = out["module_diagnostic"]
    _, acc, _ = gradient(tmp_path / "acc", diag(weight=w))
    ids, mask = batch_of(acc)
    full_ref, _ = reference_aux(student(), teacher(), ids, mask)
    robust_ref, _ = reference_retained(student(), teacher(), ids, mask, {p: set(ls) for p, ls in EX.items()})
    #: mos_full: every term at the ORIGINAL weights 1 / (P L_p) -- recomputed from the per-layer log, the float64
    #: reference with nothing excluded, and the run that excludes nothing
    bpl = out["module_by_point_layer"]
    assert {p: sorted(bpl[p], key=int) for p in POINTS} == {p: ["0", "1", "2"] for p in POINTS}
    again = sum(v / (len(POINTS) * LAYERS) for p in POINTS for v in bpl[p].values())
    assert d["mos_full"] == pytest.approx(again, abs=1e-5)
    assert d["mos_full"] == pytest.approx(float(full_ref.detach()), rel=1e-5)
    assert d["mos_full"] == pytest.approx(whole["module"], abs=2e-6)
    #: the robust term is the one optimized: `module`, the loss, `aux`
    assert out["module"] == pytest.approx(float(robust_ref.detach()), rel=1e-5)
    assert abs(out["module"] - d["mos_full"]) > 1e-3 * d["mos_full"]
    assert out["loss"] == pytest.approx(0.25 * out["ce"] + out["kd"] + w * out["module"], rel=1e-5)
    summ = MO.summarize({**acc["module_by_term"], **acc["module_diagnosed_by_term"]}, acc["kd_total"],
                        tr.module_layout)
    sd = summ["diagnostic"]
    assert sd == d                                             #: the step log carries the summary as it is
    assert sd["mos_robust"] == summ["aux"] and summ["aux"] == pytest.approx(out["module"], abs=1e-6)
    assert sd["weight"] == w and sd["mos_robust_weighted"] == pytest.approx(w * summ["aux"], abs=1e-6)
    assert sd["terms"] == {"built": 2 * LAYERS - 2, "diagnosed": 2}
    assert sd["diagnosed_terms"] == {p: sorted(ls) for p, ls in EX.items()}
    for p in POINTS:
        mine = sd["by_point"][p]
        assert mine["retained"] == summ["by_point"][p] == out["module_by_point"][p]
        assert mine["excluded"] == pytest.approx(bpl[p][str(EX[p][0])], abs=1e-6)
        assert mine["full"] == pytest.approx(sum(bpl[p].values()) / LAYERS, abs=1e-6)
    #: by_point is over the built terms only (as without diagnostics)
    for p in POINTS:
        kept = [v for l, v in bpl[p].items() if int(l) not in EX[p]]
        assert summ["by_point"][p] == pytest.approx(sum(kept) / len(kept), abs=1e-6)
    assert "backward" in sd["rule"] and "diagnostics only" in sd["rule"]


# ---- (e) a shared block: one call diagnosed, the others supervised -------------------------------------------------

def test_a_shared_block_has_one_call_diagnosed_and_the_others_supervised(tmp_path):
    #: SCHED = (0, 0, 1): block 0 runs logical layers 0 and 1. Its attention is diagnosed at call 0 and supervised at
    #: call 1; its FFN supervised at call 0 and diagnosed at call 1; block 1 (logical layer 2) supervised
    ex = {"attention": [0], "ffn": [1]}
    _, a, ga = gradient(tmp_path / "off", excl(ex, logical_cfg), recurrent_student)
    _, b, gb = gradient(tmp_path / "on", diag(ex, logical_cfg), recurrent_student)
    assert sorted(b["module_diagnosed_by_term"]) == [(0, "attention"), (1, "ffn")]
    assert sorted(b["module_by_term"]) == [(0, "ffn"), (1, "attention"), (2, "attention"), (2, "ffn")]
    assert b["module_by_term"] == a["module_by_term"] and same(ga, gb)
    ids, mask = batch_of(b)
    want, _ = reference_terms(recurrent_student(), teacher(), ids, mask, sched=SCHED)
    for k, v in {**b["module_by_term"], **b["module_diagnosed_by_term"]}.items():
        assert v == pytest.approx(want[k], rel=1e-5), k
    _, whole, _ = gradient(tmp_path / "whole", logical_cfg(1.0), recurrent_student)
    assert all(v == whole["module_by_term"][k] for k, v in b["module_diagnosed_by_term"].items())
    #: the shared block's FFN still learns from its supervised call (and the downstream terms)
    assert float(gb["model.layers.0.mlp.down_proj.weight"].abs().sum()) > 0


# ---- (f) checkpoint recompute -------------------------------------------------------------------------------------

def test_checkpoint_recompute_collects_no_diagnosed_term_twice(tmp_path, monkeypatch):
    calls = []
    real = MO.ModuleSupervision.diagnose
    monkeypatch.setattr(MO.ModuleSupervision, "diagnose", lambda self, key, out: (calls.append(key),
                                                                                  real(self, key, out))[1])
    _, off, _ = gradient(tmp_path / "off", diag(base=logical_cfg), recurrent_student, gc=False)
    n_off = list(calls)
    calls.clear()
    tr = trainer(tmp_path / "on", diag(base=logical_cfg), recurrent_student, gc=True)
    counts = [_Count(blk.self_attn.o_proj) for blk in tr.student.model.layers]
    on = objective_gradient(tr, 0, FULL)
    #: every call ran twice (its forward and its recompute) -- 2 micro-batches; block 0 at 2 logical layers. (The
    #: recompute stops once the last saved tensor is repacked, inside the block's last projection, so it is counted
    #: on the attention projection, as in `test_module_output`.)
    assert [c.n for c in counts] == [2 * 2 * 2, 2 * 2 * 1]
    for c in counts:
        c.h.remove()
    #: yet each diagnosed term was measured once per micro-batch, as without checkpointing
    assert sorted(calls) == sorted(n_off) == sorted([(1, "ffn"), (2, "attention")] * 2)
    assert on["module_diagnosed_by_term"].keys() == off["module_diagnosed_by_term"].keys()
    for k, v in off["module_diagnosed_by_term"].items():
        assert on["module_diagnosed_by_term"][k] == pytest.approx(v, rel=1e-6), k
    assert not any(m._forward_hooks for blk in tr.student.model.layers for m in (blk.self_attn.o_proj,
                                                                                  blk.mlp.down_proj))
    assert not tr.module_buffers.leased and tr._micro_module is None


def test_a_diagnosed_term_handed_over_twice_or_never_is_refused():
    s, t = student(), teacher().eval()
    lay = MO.resolve(diag(), s, t)
    ids = uneven_blocks()[0][:1]
    rows = torch.tensor([0, 5, 17, 30])
    buf = MO.HostBuffers("cpu")
    with torch.no_grad(), MO.capture_teacher(lay, rows, buf) as tt:
        t.model(input_ids=ids, use_cache=False)
    assert tt.diagnosed == [(1, "ffn"), (2, "attention")] and set(tt.targets) == set(tt.terms) | set(tt.diagnosed)
    got, hs = capture_all(s)
    with torch.no_grad():
        s.model(input_ids=ids, use_cache=False)
    for h in hs:
        h.remove()
    sup = MO.ModuleSupervision(tt)
    for k in tt.terms:
        sup.add(k, got[k])
    sup.diagnose((1, "ffn"), got[(1, "ffn")])
    with pytest.raises(HS.HiddenStateError, match="twice"):
        sup.diagnose((1, "ffn"), got[(1, "ffn")])
    with pytest.raises(HS.HiddenStateError, match=r"no output for \[\(2, 'attention'\)\]"):
        sup.finish()
    sup.release()
    assert not buf.leased


# ---- (g) a non-finite diagnostic refuses nothing; a non-finite built term still refuses -----------------------------

def _zero_attention(layer):
    t = teacher()
    with torch.no_grad():
        t.model.layers[layer].self_attn.o_proj.weight.zero_()       #: that layer's attention target has zero energy
    return t


def test_a_non_finite_diagnostic_is_logged_as_it_is_and_refuses_nothing(tmp_path):
    ex = {"attention": [1]}
    _, acc, g_on = gradient(tmp_path / "acc", diag(ex), t_model=_zero_attention(1))
    _, acc_off, g_off = gradient(tmp_path / "acc_off", excl(ex), t_model=_zero_attention(1))
    v = acc["module_diagnosed_by_term"][(1, "attention")]
    assert not math.isfinite(v)                                   #: recorded as it is: never zeroed, never dropped
    assert same(g_on, g_off) and acc["module_by_term"] == acc_off["module_by_term"]
    tr, out, p_on = stepped(tmp_path / "on", diag(ex), t_model=_zero_attention(1))
    _, out_off, p_off = stepped(tmp_path / "off", excl(ex), t_model=_zero_attention(1))
    assert tr.step == 1 and same(p_on, p_off) and out["loss"] == out_off["loss"]
    named = json_name(v)
    assert out["module_by_point_layer"]["attention"]["1"] == named
    assert out["module_diagnostic"]["by_point"]["attention"]["excluded"] == named
    assert out["module_diagnostic"]["mos_full"] in ("inf", "-inf", "nan")
    assert math.isfinite(out["module"]) and out["module"] == out_off["module"]
    json.dumps(out, allow_nan=False)                              #: the step record stays strict JSON
    assert not (tr.out_dir / "nonfinite").exists()


def json_name(v: float) -> str:
    return "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf")


@pytest.mark.parametrize("module", [excl({"ffn": [2]}), diag({"ffn": [2]})], ids=["without", "with_diagnostics"])
def test_a_zero_energy_built_target_still_refuses_the_update(tmp_path, module):
    tr = trainer(tmp_path, module, t_model=_zero_attention(1))     #: attention 1 is BUILT here
    before = {n: p.detach().clone() for n, p in tr.student.named_parameters()}
    with pytest.raises(NonFiniteTrainingError, match="zero energy"):
        tr.step_once()
    assert tr.step == 0 and same(before, {n: p.detach() for n, p in tr.student.named_parameters()})
    assert (tr.out_dir / "nonfinite" / "step_000001.json").is_file()
    assert not tr.module_buffers.leased


def _inf_student_ffn():
    s = student()
    with torch.no_grad():
        s.model.layers[2].mlp.down_proj.weight[0, 0] = float("inf")
    return s


@pytest.mark.parametrize("module", [excl({"attention": [1]}), diag({"attention": [1]})],
                         ids=["without", "with_diagnostics"])
def test_a_non_finite_built_student_term_still_refuses_the_update(tmp_path, module):
    tr = trainer(tmp_path, module, model_fn=_inf_student_ffn)
    before = {n: p.detach().clone() for n, p in tr.student.named_parameters()}
    with pytest.raises(NonFiniteTrainingError, match=r"non-finite module-output loss at \[\(2, 'ffn'\)\]"):
        tr.step_once()
    assert tr.step == 0 and same(before, {n: p.detach() for n, p in tr.student.named_parameters()})
    ev = json.loads((tr.out_dir / "nonfinite" / "step_000001.json").read_text())
    assert ev["source"] == "module_output" and ev["layers"] == [2]
    assert not tr.module_buffers.leased


# ---- buffers, validation, identities ------------------------------------------------------------------------------

def test_the_host_buffers_grow_by_exactly_the_diagnosed_targets(tmp_path):
    tr_off, _, _ = stepped(tmp_path / "off", excl())
    tr_on, _, _ = stepped(tmp_path / "on", diag())
    rows = tr_on.module_buffers.max_rows
    n_diag = sum(len(ls) for ls in EX.values())
    assert tr_on.module_buffers.bytes() - tr_off.module_buffers.bytes() == n_diag * rows * 32 * 4
    #: the student rows' buffer is the built terms' alone
    assert (tr_on.module_buffers._flat["student"].numel() == tr_off.module_buffers._flat["student"].numel()
            == (2 * LAYERS - n_diag) * rows * 32)


def test_validation_reports_the_diagnostic_beside_the_optimized_term(tmp_path):
    blocks = uneven_blocks()
    ev = {}
    for name, module in (("off", excl()), ("on", diag())):
        tr = Trainer(cfg(tmp_path / name, module=module), student(), blocks, val_blocks=blocks, teacher=teacher(),
                     device="cpu")
        ev[name] = tr.evaluate(2)
        assert not tr.module_buffers.leased
    on, off = ev["on"], ev["off"]
    assert "val_module_diagnostic" not in off
    assert on["val_module"] == off["val_module"] and on["val_module_by_point"] == off["val_module_by_point"]
    for p in POINTS:
        assert sorted(on["val_module_by_point_layer"][p], key=int) == ["0", "1", "2"]
        assert {l: v for l, v in on["val_module_by_point_layer"][p].items() if int(l) not in EX[p]} == \
            off["val_module_by_point_layer"][p]
    assert on["val_module_diagnostic"]["mos_robust"] == on["val_module"]


def test_the_objective_identity_does_not_change_and_the_implementation_names_the_diagnosed_terms(tmp_path):
    s, t = student(), teacher()
    la, lb = MO.resolve(excl(), s, t), MO.resolve(diag(), s, t)
    assert la.terms == lb.terms and la.weights == lb.weights
    assert lb.diagnosed == [(1, "ffn"), (2, "attention")] and lb.diagnoses(1, "ffn") and not lb.diagnoses(1, "attention")
    assert MO.objective_identity(excl(), la) == MO.objective_identity(diag(), lb)
    ia, ib = MO.implementation_identity(excl(), la), MO.implementation_identity(diag(), lb)
    assert {k: v for k, v in ib.items() if k != "diagnosed_terms"} == ia
    assert ib["diagnosed_terms"] == {"ffn": [1], "attention": [2]}
    ta, tb = trainer(tmp_path / "a", excl()), trainer(tmp_path / "b", diag())
    assert (ta.execution_record()["module_output_objective"]
            == tb.execution_record()["module_output_objective"])


# ---- (h) refusals --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("module,match", [
    ({**module_cfg(1.0), "diagnose_excluded": True}, "nothing to diagnose"),
    ({**excl({}), "diagnose_excluded": True}, "nothing to diagnose"),
    ({**excl({"attention": [], "ffn": []}), "diagnose_excluded": True}, "nothing to diagnose"),
    ({**excl(), "diagnose_excluded": 1}, "true or false"),
    ({**excl(), "diagnose_excluded": 0}, "true or false"),
    ({**excl(), "diagnose_excluded": "true"}, "true or false"),
    ({**excl(), "diagnose_excluded": None}, "true or false"),
], ids=["no_exclusions", "empty_object", "empty_lists", "one", "zero", "string", "null"])
def test_diagnostics_that_cannot_be_computed_are_refused(tmp_path, module, match):
    with pytest.raises(HS.HiddenStateError, match=match):
        MO.validate_config(module)
    with pytest.raises(HS.HiddenStateError, match=match):          #: the layout gate, without validate_config
        MO.resolve(module, student(), teacher())
    with pytest.raises(ValueError, match=match):                   #: the trainer's config validation
        validate_train_config({**cfg(tmp_path), "loss": {**cfg(tmp_path)["loss"], "module_output": module}})


def test_a_summary_of_an_excluded_term_nobody_diagnosed_or_of_an_incomplete_point_is_refused():
    s, t = student(), teacher()
    off, on = MO.resolve(excl(), s, t), MO.resolve(diag(), s, t)
    terms = {(l, p): 1.0 for l in range(LAYERS) for p in POINTS}
    with pytest.raises(HS.HiddenStateError, match="not diagnosed"):
        MO.summarize(terms, 4, off)
    with pytest.raises(HS.HiddenStateError, match="missing"):
        MO.summarize({k: v for k, v in terms.items() if k != (1, "ffn")}, 4, on)
    summ = MO.summarize(terms, 4, on)
    assert summ["aux"] == pytest.approx(0.25) and summ["diagnostic"]["mos_full"] == pytest.approx(0.25)
