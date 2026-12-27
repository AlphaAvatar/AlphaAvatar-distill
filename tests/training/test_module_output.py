"""Module-output distillation (`aadistill.training.module_output`) through the real trainer, on tiny Qwen3 models.

* the points are the family adapter's residual writes (Qwen3: ``o_proj`` and ``down_proj`` outputs), block ``l`` of
  the student against block ``l`` of the teacher; the teacher's are taken once, at the KD rows, without a graph;
* the term equals a float64 reference of the formula (per row, per module, then means), over the step's KD rows with
  the next-token alignment, and micro-batches with different row counts reduce as one batch (never a mean of means);
* the teacher gets no gradient; the student's attention and FFN parameters of every block, and those upstream, do;
  its gradient is autograd's of the reference, and the two points' passes add up to the whole term's; in bfloat16
  (the GPU's autocast dtype) its backward is native autograd's of the same arithmetic bit for bit;
* weight 0 leaves the CE / KD objective and its gradient exactly as without the term;
* gradient checkpointing (non-reentrant, recomputing every block) gives the same term and gradient, and registers
  every term exactly once (no hook survives the forward);
* a zero, non-finite or inverse-overflowing target energy is refused, the update refused with it;
* a checkpoint of the base objective and one of this objective never resume each other;
* configurations that cannot be computed are refused; the host buffers are returned after every micro-batch.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_train import VOCAB, toy_blocks, toy_cfg  # noqa: E402

from aadistill.training import hidden_state as HS  # noqa: E402
from aadistill.training import module_output as MO  # noqa: E402
from aadistill.training.train import (NonFiniteTrainingError, Trainer, objective_gradient,  # noqa: E402
                                      stream_block_indices)

LAYERS = 3
COMMON = dict(vocab_size=VOCAB, hidden_size=32, num_hidden_layers=LAYERS, head_dim=8, tie_word_embeddings=True,
              max_position_embeddings=128)


def teacher(seed=2):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    return Qwen3ForCausalLM(Qwen3Config(intermediate_size=48, num_attention_heads=4, num_key_value_heads=2,
                                        **COMMON)).float()


def student(seed=1):
    """Another FFN width and query-head count than the teacher's: the residual writes are still 32 wide."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    return Qwen3ForCausalLM(Qwen3Config(intermediate_size=40, num_attention_heads=6, num_key_value_heads=2,
                                        **COMMON)).float()


def module_cfg(weight=1.0, points=("attention", "ffn")):
    return {"weight": weight, "points": list(points), "layers": "same_index", "rows": "kd",
            "error": "relative_squared_error_v1", "combine": "point_mean_of_layer_means"}


def cfg(tmp_path, module=None, **over):
    loss = {"ce_weight": 0.25, "kd_weight": 1.0, "kd_scope": "assistant",
            "kd_support": {"support_id": "reference_topk_tail_v1", "top_k": 8}}
    if module is not None:
        loss["module_output"] = module
    return toy_cfg(tmp_path, loss=loss, **over)


def uneven_blocks():
    """Two sequences with very different KD row counts (2 and 25), then the toy blocks."""
    ids, mask = toy_blocks()
    mask = mask.clone()
    mask[0] = False
    mask[0, 5] = mask[0, 9] = True
    mask[1] = True
    mask[1, :6] = False
    return ids, mask


def capture_all(model, points=("attention", "ffn")):
    """The residual writes' full outputs of one forward (the reference's own hooks, independent of the code under
    test)."""
    got, handles = {}, []
    for l, blk in enumerate(model.model.layers):
        for p, mod in (("attention", blk.self_attn.o_proj), ("ffn", blk.mlp.down_proj)):
            if p in points:
                handles.append(mod.register_forward_hook(lambda m, a, o, k=(l, p): got.__setitem__(k, o)))
    return got, handles


def reference_aux(s_model, t_model, ids, mask, points=("attention", "ffn")):
    """``sum_p 1/P * 1/(L |M|) sum_l sum_rows ||s - t||^2 / ||t||^2`` in float64, from full outputs and the KD mask
    (kd_scope assistant: position t is a row when token t + 1 is supervised)."""
    tg, th = capture_all(t_model, points)
    with torch.no_grad():
        t_model.model(input_ids=ids, use_cache=False)
    for h in th:
        h.remove()
    sg, sh = capture_all(s_model, points)
    s_model.model(input_ids=ids, use_cache=False)
    for h in sh:
        h.remove()
    kd = mask[:, 1:]
    rows = HS.flat_rows(kd)
    total = torch.zeros((), dtype=torch.float64)
    for (l, p), s in sg.items():
        s_r = s.reshape(-1, 32)[rows].double()
        t_r = tg[(l, p)].reshape(-1, 32)[rows].double()
        total = total + (((s_r - t_r) ** 2).sum(-1) / (t_r ** 2).sum(-1)).sum() / (len(points) * LAYERS)
    return total / rows.numel(), rows.numel()


# ---- the points and the targets ------------------------------------------------------------------------------------

def test_the_points_are_the_adapters_residual_writes_at_the_same_block():
    s, t = student(), teacher()
    lay = MO.resolve(module_cfg(), s, t)
    assert lay.layers == (0, 1, 2) and lay.points == ("attention", "ffn") and lay.width == 32
    for l in range(LAYERS):
        assert lay.student[l]["attention"] is s.model.layers[l].self_attn.o_proj
        assert lay.student[l]["ffn"] is s.model.layers[l].mlp.down_proj
        assert lay.teacher[l]["attention"] is t.model.layers[l].self_attn.o_proj
        assert lay.teacher[l]["ffn"] is t.model.layers[l].mlp.down_proj
    assert lay.weights == {"attention": pytest.approx(1 / 6), "ffn": pytest.approx(1 / 6)}
    assert len(lay.terms) == 2 * LAYERS


def test_the_teacher_targets_are_its_module_outputs_at_the_rows_once_and_without_a_graph():
    s, t = student(), teacher().eval()
    lay = MO.resolve(module_cfg(), s, t)
    ids = toy_blocks()[0][:1]
    rows = torch.tensor([0, 5, 17, 30])
    got, hs = capture_all(t)
    buf = MO.HostBuffers("cpu")
    with torch.no_grad(), MO.capture_teacher(lay, rows, buf) as tt:
        t.model(input_ids=ids, use_cache=False)
    for h in hs:
        h.remove()
    assert tt.checked and buf.leased
    for (l, p), full in got.items():
        want = full.reshape(-1, 32)[rows]
        assert torch.equal(tt.targets[(l, p)], want) and not tt.targets[(l, p)].requires_grad
        assert torch.allclose(tt.inv[(l, p)], 1.0 / (want.double() ** 2).sum(-1).float())
    assert not any(m._forward_hooks for blk in t.model.layers for m in (blk.self_attn.o_proj, blk.mlp.down_proj))
    buf.release()
    with pytest.raises(HS.HiddenStateError, match="twice"):           #: a module run twice in one forward
        with torch.no_grad(), MO.capture_teacher(lay, rows, buf) as tt:
            t.model(input_ids=ids, use_cache=False)
            t.model.layers[0].self_attn.o_proj(torch.zeros(1, 32, 32))
    assert not buf.leased                                              #: the refusal returned the lease


# ---- through the trainer ------------------------------------------------------------------------------------------

def one_step(tmp_path, module=None, gc=False, blocks=None, s_seed=1):
    c = cfg(tmp_path, module=module, gradient_checkpointing=gc)
    tr = Trainer(c, student(s_seed), blocks or toy_blocks(), teacher=teacher(), device="cpu")
    out = tr.step_once()
    grads = {n: p.grad.clone() for n, p in tr.student.named_parameters() if p.grad is not None}
    return tr, out, grads


def aux_gradient(tmp_path, gc=False, blocks=None, points=None):
    tr = Trainer(cfg(tmp_path, module=module_cfg(1.0), gradient_checkpointing=gc), student(),
                 blocks or uneven_blocks(), teacher=teacher(), device="cpu")
    acc = objective_gradient(tr, 0, (0.0, 0.0, 0.0, 1.0), build_unweighted=False, module_points=points)
    grads = {n: p.grad.clone() for n, p in tr.student.named_parameters() if p.grad is not None}
    return tr, acc, grads


def test_the_step_term_is_the_formula_over_the_steps_kd_rows_not_a_mean_of_micro_batch_means(tmp_path):
    blocks = uneven_blocks()
    tr, out, _ = one_step(tmp_path, module=module_cfg(0.5), blocks=blocks)
    idx = stream_block_indices(blocks[0].shape[0], tr.cfg["seed"], 0, 2)
    ids, mask = blocks[0][idx], blocks[1][idx]
    want, n_rows = reference_aux(student(), teacher(), ids, mask)
    want = want.detach()
    assert out["kd_positions"] == n_rows
    assert out["module"] == pytest.approx(float(want), rel=1e-5)
    assert out["module_weight"] == 0.5
    assert out["loss"] == pytest.approx(0.25 * out["ce"] + out["kd"] + 0.5 * out["module"], rel=1e-5)
    per = [reference_aux(student(), teacher(), ids[i:i + 1], mask[i:i + 1]) for i in range(2)]
    per = [(v.detach(), n) for v, n in per]
    naive = sum(float(v) for v, n in per if n) / sum(1 for _, n in per if n)
    assert abs(naive - float(want)) > 1e-3 * float(want)      #: the uneven rows make the two estimators differ
    assert set(out["module_by_point"]) == {"attention", "ffn"}
    assert sorted(out["module_by_point_layer"]["ffn"], key=int) == ["0", "1", "2"]
    assert out["module"] == pytest.approx(0.5 * (out["module_by_point"]["attention"]
                                                 + out["module_by_point"]["ffn"]), rel=1e-4)


def test_the_teacher_gets_no_gradient_and_the_students_blocks_and_upstream_do(tmp_path):
    tr, acc, g = aux_gradient(tmp_path)
    assert all(p.grad is None and not p.requires_grad for p in tr.teacher.parameters())
    for l in range(LAYERS):
        for name in ("self_attn.o_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                     "mlp.down_proj", "mlp.gate_proj", "mlp.up_proj", "input_layernorm",
                     "post_attention_layernorm"):
            k = f"model.layers.{l}.{name}.weight"
            assert k in g and float(g[k].abs().sum()) > 0, k
    assert float(g["model.embed_tokens.weight"].abs().sum()) > 0       #: upstream of every block: not detached
    assert "model.norm.weight" not in g or float(g["model.norm.weight"].abs().sum()) == 0   #: after the last write
    assert acc["module_rows"] == acc["kd_total"] and acc["module_total"] == acc["kd_total"]


def test_the_gradient_is_autograds_of_the_reference_and_the_points_add_up(tmp_path):
    blocks = uneven_blocks()
    tr, acc, g = aux_gradient(tmp_path / "all", blocks=blocks)
    idx = acc["block_indices"]
    ref_s = student()
    want, _ = reference_aux(ref_s, teacher(), blocks[0][idx], blocks[1][idx])
    want.backward()
    for n, p in ref_s.named_parameters():
        if p.grad is not None and float(p.grad.abs().sum()) > 0:
            assert torch.allclose(g[n], p.grad.float(), rtol=1e-4, atol=1e-7), n
    _, _, ga = aux_gradient(tmp_path / "a", blocks=blocks, points=("attention",))
    _, _, gf = aux_gradient(tmp_path / "f", blocks=blocks, points=("ffn",))
    for n in g:
        assert torch.allclose(g[n], ga.get(n, 0 * g[n]) + gf.get(n, 0 * g[n]), rtol=1e-5, atol=1e-6), n


def test_the_terms_backward_in_bfloat16_is_autograds_of_the_formula_on_the_same_values():
    """The trainer's GPU path runs the residual writes in bfloat16 under autocast, where the tests above run float32:
    the term's gradient at a bfloat16 module output is native autograd's of the same float32 arithmetic on the same
    values, cast once to bfloat16 -- bit for bit at the rows, exactly zero elsewhere, in the output's dtype."""
    torch.manual_seed(0)
    out = (3 * torch.randn(2, 9, 32)).bfloat16().requires_grad_()
    rows = torch.tensor([0, 3, 4, 10, 17])
    target = torch.randn(5, 32).bfloat16()
    inv = 1.0 / (target.float() ** 2).sum(-1)
    MO._ModuleRowError.apply(out, rows, inv, target, torch.empty(5, 32, dtype=torch.bfloat16), None).backward()
    ref = out.detach().clone().requires_grad_()
    d = ref.reshape(-1, 32).index_select(0, rows).float() - target.float()
    ((d * d).sum(-1) * inv).sum().backward()
    assert out.grad.dtype == torch.bfloat16 and torch.equal(out.grad, ref.grad)
    off = torch.ones(18, dtype=torch.bool)
    off[rows] = False
    assert not out.grad.reshape(-1, 32)[off].any() and out.grad.reshape(-1, 32)[rows].abs().sum() > 0


def test_weight_zero_leaves_the_base_objective_and_its_gradient_exactly(tmp_path):
    _, base, g0 = one_step(tmp_path / "0")
    _, zero, gz = one_step(tmp_path / "z", module=module_cfg(0.0))
    _, on, g1 = one_step(tmp_path / "1", module=module_cfg(1.0))
    assert "module" not in base and zero["module"] > 0 and zero["module_weight"] == 0.0
    assert (zero["ce"], zero["kd"], zero["grad_norm"]) == (base["ce"], base["kd"], base["grad_norm"])
    assert set(g0) == set(gz) and all(torch.equal(g0[n], gz[n]) for n in g0)
    assert any(not torch.allclose(g0[n], g1[n]) for n in g0)


class _Count:
    def __init__(self, mod):
        self.n = 0
        self.h = mod.register_forward_hook(self)

    def __call__(self, *_):
        self.n += 1


def test_checkpointing_recomputes_every_block_yet_adds_and_registers_each_term_once(tmp_path):
    blocks = uneven_blocks()
    _, a, ga = aux_gradient(tmp_path / "off", gc=False, blocks=blocks)
    tr = Trainer(cfg(tmp_path / "on", module=module_cfg(1.0), gradient_checkpointing=True), student(), blocks,
                 teacher=teacher(), device="cpu")
    counts = [_Count(b.self_attn.o_proj) for b in tr.student.model.layers]
    b = objective_gradient(tr, 0, (0.0, 0.0, 0.0, 1.0), build_unweighted=False)
    gb = {n: p.grad.clone() for n, p in tr.student.named_parameters() if p.grad is not None}
    assert all(c.n == 4 for c in counts)          #: 2 micro-batches x (forward + the backward's recompute)
    assert a["module"] == pytest.approx(b["module"], rel=1e-6)
    assert a["module_by_term"].keys() == b["module_by_term"].keys() and len(b["module_by_term"]) == 2 * LAYERS
    for n in ga:
        assert torch.allclose(ga[n], gb[n], rtol=1e-5, atol=1e-8), n
    for c in counts:
        c.h.remove()
    #: no hook of the term survives a forward; the buffers are returned after each micro-batch
    assert not any(m._forward_hooks for blk in tr.student.model.layers for m in (blk.self_attn.o_proj,
                                                                                  blk.mlp.down_proj))
    assert not tr.module_buffers.leased and tr._micro_module is None
    out = tr.step_once()                              #: a whole training step under checkpointing
    assert out["module"] > 0 and not tr.module_buffers.leased


def test_validation_reports_the_term_per_point_and_block_and_returns_the_buffers(tmp_path):
    blocks = toy_blocks()
    tr = Trainer(cfg(tmp_path, module=module_cfg(1.0)), student(), blocks, val_blocks=blocks, teacher=teacher(),
                 device="cpu")
    ev = tr.evaluate(2)
    assert ev["val_module"] > 0 and set(ev["val_module_by_point"]) == {"attention", "ffn"}
    assert sorted(ev["val_module_by_point_layer"]["attention"], key=int) == ["0", "1", "2"]
    assert not tr.module_buffers.leased
    rec = tr.execution_record()["module_output_objective"]
    assert rec["objective"] == MO.OBJECTIVE_ID and rec["terms"] == 2 * LAYERS and rec["weight"] == 1.0


# ---- refusals ------------------------------------------------------------------------------------------------------

def _broken_teacher(kind):
    t = teacher()
    with torch.no_grad():
        if kind == "zero":
            t.model.layers[1].self_attn.o_proj.weight.zero_()
        else:
            t.model.layers[0].mlp.down_proj.weight[0, 0] = float("nan")
    return t


@pytest.mark.parametrize("kind,match", [("zero", "zero energy"), ("nan", "non-finite")])
def test_a_zero_or_non_finite_target_refuses_the_update(tmp_path, kind, match):
    tr = Trainer(cfg(tmp_path, module=module_cfg(1.0)), student(), toy_blocks(), teacher=_broken_teacher(kind),
                 device="cpu")
    before = {n: p.detach().clone() for n, p in tr.student.named_parameters()}
    with pytest.raises(NonFiniteTrainingError, match=match):
        tr.step_once()
    assert tr.step == 0 and all(torch.equal(before[n], p) for n, p in tr.student.named_parameters())
    assert (tr.out_dir / "nonfinite" / "step_000001.json").is_file()
    assert not tr.module_buffers.leased                     #: the refusal returned the host buffers
    assert not any(m._forward_hooks for blk in tr.teacher.model.layers for m in (blk.self_attn.o_proj,
                                                                                  blk.mlp.down_proj))


def test_an_energy_whose_inverse_overflows_is_refused_never_clamped():
    s, t = student(), teacher()
    lay = MO.resolve(module_cfg(points=("ffn",)), s, t)
    buf = MO.HostBuffers("cpu")
    tt = MO.TeacherTargets(lay, torch.tensor([0, 1]), ("ffn",), buf)
    buf.lease()
    for l in range(LAYERS):
        out = torch.ones(1, 2, 32) * (5e-21 if l == 2 else 1.0)       #: ||t||^2 = 8e-40 > 0, 1 / 8e-40 = inf
        tt.put((l, "ffn"), out)
    with pytest.raises(HS.NonFiniteHiddenState, match="inverse overflows") as e:
        tt.check()
    assert e.value.layers == [2]


def test_configs_that_cannot_be_computed_are_refused(tmp_path):
    from aadistill.training.train import validate_train_config
    for w in (None, -1.0, float("inf"), float("nan"), True):
        with pytest.raises(ValueError, match="weight"):
            validate_train_config(cfg(tmp_path, module=module_cfg(weight=w)))
    for bad in ({"points": []}, {"points": ["attention", "attention"]}, {"points": ["mlp"]},
                {"layers": "spans"}, {"rows": "all"}, {"error": "squared_error_v1"}, {"combine": "mean"},
                {"extra": 1}):
        with pytest.raises(ValueError):
            validate_train_config(cfg(tmp_path, module={**module_cfg(), **bad}))
    with pytest.raises(ValueError, match="kd_support"):
        validate_train_config(toy_cfg(tmp_path, loss={"ce_weight": 0.25, "kd_weight": 1.0, "kd_scope": "assistant",
                                                     "module_output": module_cfg()}))
    with pytest.raises(ValueError, match="together"):
        c = cfg(tmp_path)
        c["loss"]["hidden_state"] = {"weight": 1.0, "pairs": [[0, 0]], "rows": "kd",
                                     "error": "relative_squared_error_v1"}
        c["loss"]["module_output"] = module_cfg()
        validate_train_config(c)
    from transformers import Qwen3Config, Qwen3ForCausalLM
    deeper = Qwen3ForCausalLM(Qwen3Config(intermediate_size=48, num_attention_heads=4, num_key_value_heads=2,
                                          **{**COMMON, "num_hidden_layers": LAYERS + 1}))
    with pytest.raises(ValueError, match="same_index"):
        Trainer(cfg(tmp_path, module=module_cfg()), student(), toy_blocks(), teacher=deeper, device="cpu")
    wider = Qwen3ForCausalLM(Qwen3Config(intermediate_size=48, num_attention_heads=4, num_key_value_heads=2,
                                         **{**COMMON, "hidden_size": 40}))
    with pytest.raises(ValueError, match="width"):
        Trainer(cfg(tmp_path, module=module_cfg()), student(), toy_blocks(), teacher=wider, device="cpu")


def test_the_host_buffers_refuse_a_second_lease_and_unleased_use():
    buf = MO.HostBuffers("cpu")
    with pytest.raises(HS.HiddenStateError, match="without a lease"):
        buf.view("teacher", 1, 1, 4, torch.float32)
    buf.lease()
    with pytest.raises(HS.HiddenStateError, match="not released"):
        buf.lease()
    buf.release()
    buf.lease()


# ---- identity ------------------------------------------------------------------------------------------------------

def test_a_checkpoint_of_one_objective_never_resumes_under_the_other(tmp_path):
    base = Trainer(cfg(tmp_path / "b"), student(), toy_blocks(), teacher=teacher(), device="cpu")
    base.step_once()
    ck_base = base.save_checkpoint()
    mod = Trainer(cfg(tmp_path / "m", module=module_cfg(1.0)), student(), toy_blocks(), teacher=teacher(),
                  device="cpu")
    with pytest.raises(ValueError, match="different config"):
        mod.restore(ck_base)
    mod.step_once()
    ck_mod = mod.save_checkpoint()
    other = Trainer(cfg(tmp_path / "w", module=module_cfg(2.0)), student(), toy_blocks(), teacher=teacher(),
                    device="cpu")
    with pytest.raises(ValueError, match="different config"):        #: another coefficient: another objective
        other.restore(ck_mod)
    again = Trainer(cfg(tmp_path / "m", module=module_cfg(1.0)), student(), toy_blocks(), teacher=teacher(),
                    device="cpu")
    again.restore(ck_mod)
    assert again.step == 1
    assert again.resume_identity["module_output"]["objective"] == MO.OBJECTIVE_ID
    #: another implementation of the term (its source hash moved): the same config, refused
    later = Trainer(cfg(tmp_path / "m", module=module_cfg(1.0)), student(), toy_blocks(), teacher=teacher(),
                    device="cpu")
    later.resume_identity["module_output"] = {**later.resume_identity["module_output"], "source_sha256": "0" * 64}
    with pytest.raises(ValueError, match="identities"):
        later.restore(ck_mod)
    assert "module_output" not in base.resume_identity            #: without the term nothing is added


# ---- a recurrent student: supervision per logical call (layers "logical_position", 2026-12-27) --------------------

#: 2 parameter blocks on 3 logical layers: block 0 executes logical layers 0 and 1, block 1 logical layer 2; the
#: teacher has 3 blocks, so logical layer p is compared with teacher block p
SCHED = (0, 0, 1)


def recurrent_student(seed=1, sched=SCHED):
    from aadistill.initialization.adapters import recurrent_depth as RD
    torch.manual_seed(seed)
    cfg = RD.RecurrentDepthConfig(num_hidden_layers=len(sched), layer_to_block=list(sched),
                                  num_parameter_blocks=max(sched) + 1, intermediate_size=40, num_attention_heads=6,
                                  num_key_value_heads=2, **{k: v for k, v in COMMON.items()
                                                            if k != "num_hidden_layers"})
    return RD.RecurrentDepthForCausalLM(cfg).float()


def logical_cfg(weight=1.0, points=("attention", "ffn")):
    return {**module_cfg(weight, points), "layers": "logical_position"}


def capture_calls(model, sched, points=("attention", "ffn")):
    """Every call's full output of one forward keyed by its logical layer: call k of block b is the k-th logical
    layer the schedule runs b at (the reference's own bookkeeping, independent of the code under test)."""
    from aadistill.initialization.adapters.recurrent_depth import block_calls
    calls = block_calls(sched)
    got, handles = {}, []
    for b, blk in enumerate(model.model.layers):
        for p, mod in (("attention", blk.self_attn.o_proj), ("ffn", blk.mlp.down_proj)):
            if p not in points:
                continue
            def hook(_m, _a, o, b=b, p=p, seen=[]):
                got[(calls[b][len(seen)], p)] = o
                seen.append(1)
            handles.append(mod.register_forward_hook(hook))
    return got, handles


def reference_logical(s_model, t_model, ids, mask, sched=SCHED, teacher_of=None, points=("attention", "ffn")):
    """The formula over logical layers in float64: logical layer p against teacher block ``teacher_of(p)`` (the
    registered map: p itself)."""
    teacher_of = teacher_of or (lambda p: p)
    tg, th = capture_all(t_model, points)
    with torch.no_grad():
        t_model.model(input_ids=ids, use_cache=False)
    for h in th:
        h.remove()
    sg, sh = capture_calls(s_model, sched, points)
    s_model.model(input_ids=ids, use_cache=False)
    for h in sh:
        h.remove()
    rows = HS.flat_rows(mask[:, 1:])
    total = torch.zeros((), dtype=torch.float64)
    for (p, pt), s in sg.items():
        s_r = s.reshape(-1, 32)[rows].double()
        t_r = tg[(teacher_of(p), pt)].reshape(-1, 32)[rows].double()
        total = total + (((s_r - t_r) ** 2).sum(-1) / (t_r ** 2).sum(-1)).sum() / (len(points) * len(sched))
    return total / rows.numel(), rows.numel()


def recurrent_aux(tmp_path, gc=False, blocks=None, module=None):
    tr = Trainer(cfg(tmp_path, module=module or logical_cfg(1.0), gradient_checkpointing=gc), recurrent_student(),
                 blocks or uneven_blocks(), teacher=teacher(), device="cpu")
    acc = objective_gradient(tr, 0, (0.0, 0.0, 0.0, 1.0), build_unweighted=False)
    grads = {n: p.grad.clone() for n, p in tr.student.named_parameters() if p.grad is not None}
    return tr, acc, grads


def test_a_recurrent_student_is_supervised_at_each_logical_layer_against_that_positions_teacher_block():
    s, t = recurrent_student(), teacher()
    lay = MO.resolve(logical_cfg(), s, t)
    assert lay.layers == (0, 1, 2) and lay.schedule == SCHED and len(lay.terms) == 2 * LAYERS
    for p, b in enumerate(SCHED):
        assert lay.student[p]["attention"] is s.model.layers[b].self_attn.o_proj
        assert lay.student[p]["ffn"] is s.model.layers[b].mlp.down_proj
        assert lay.teacher[p]["attention"] is t.model.layers[p].self_attn.o_proj      #: position p, not b's source
    assert lay.weights == {"attention": pytest.approx(1 / 6), "ffn": pytest.approx(1 / 6)}   #: 1 / (P x logical)
    assert len(list(s.parameters())) == len({id(x) for x in s.parameters()})                  #: registered once
    ident = MO.implementation_identity(logical_cfg(), lay)
    assert ident["layers"] == "logical_position" and ident["schedule"] == list(SCHED)
    #: same_index keeps its own shape: no map or schedule key enters a non-recurrent run's identity
    assert set(MO.implementation_identity(module_cfg(), MO.resolve(module_cfg(), student(), t))) == {
        "objective", "reduction", "row_chunk", "terms", "families", "source_sha256"}
    with pytest.raises(HS.HiddenStateError, match="logical_position"):     #: a schedule is never read by block index
        MO.resolve(module_cfg(), recurrent_student(sched=(0, 1, 1)), t)
    with pytest.raises(HS.HiddenStateError, match="logical layers as teacher blocks"):
        MO.resolve(logical_cfg(), recurrent_student(sched=(0, 1, 1, 1)), t)


def test_the_recurrent_term_is_the_formula_per_call_and_its_gradient_sums_every_calls(tmp_path):
    blocks = uneven_blocks()
    tr, acc, g = recurrent_aux(tmp_path, blocks=blocks)
    idx = acc["block_indices"]
    ids, mask = blocks[0][idx], blocks[1][idx]
    ref_s = recurrent_student()
    want, n_rows = reference_logical(ref_s, teacher(), ids, mask)
    assert acc["module_total"] == n_rows and len(acc["module_by_term"]) == 2 * LAYERS
    assert float(acc["module"]) / acc["module_total"] == pytest.approx(float(want), rel=1e-5)
    want.backward()
    shared = [n for n, _ in ref_s.named_parameters() if n.startswith("model.layers.0.")]
    assert shared and all(n in g and float(g[n].abs().sum()) > 0 for n in shared)
    for n, p in ref_s.named_parameters():
        if p.grad is not None and float(p.grad.abs().sum()) > 0:
            assert torch.allclose(g[n], p.grad.float(), rtol=1e-4, atol=1e-7), n
    #: the source-layer alignment (every call of block 0 against teacher block 0) is another objective
    src, _ = reference_logical(recurrent_student(), teacher(), ids, mask, teacher_of=lambda p: {0: 0, 1: 0, 2: 2}[p])
    assert abs(float(src) - float(want)) > 1e-3 * float(want)


def test_checkpointing_a_recurrent_student_collects_and_counts_each_call_once(tmp_path):
    blocks = uneven_blocks()
    _, a, ga = recurrent_aux(tmp_path / "off", gc=False, blocks=blocks)
    tr = Trainer(cfg(tmp_path / "on", module=logical_cfg(1.0), gradient_checkpointing=True), recurrent_student(),
                 blocks, teacher=teacher(), device="cpu")
    counts = [_Count(b.self_attn.o_proj) for b in tr.student.model.layers]
    b = objective_gradient(tr, 0, (0.0, 0.0, 0.0, 1.0), build_unweighted=False)
    gb = {n: p.grad.clone() for n, p in tr.student.named_parameters() if p.grad is not None}
    #: 2 micro-batches x (each call's forward + its recompute): block 0 runs at 2 logical layers, block 1 at 1
    assert [c.n for c in counts] == [2 * 2 * 2, 2 * 2 * 1]
    assert a["module"] == pytest.approx(b["module"], rel=1e-6)
    assert sorted(b["module_by_term"]) == sorted((p, q) for p in range(LAYERS) for q in ("attention", "ffn"))
    for n in ga:
        assert torch.allclose(ga[n], gb[n], rtol=1e-5, atol=1e-8), n
    for c in counts:
        c.h.remove()
    assert not any(m._forward_hooks for blk in tr.student.model.layers for m in (blk.self_attn.o_proj,
                                                                                  blk.mlp.down_proj))
    assert not tr.module_buffers.leased
    out = tr.step_once()
    assert out["module"] > 0 and sorted(out["module_by_point_layer"]["attention"], key=int) == ["0", "1", "2"]


def test_a_module_run_more_often_than_its_schedule_says_is_refused():
    s, t = recurrent_student(), teacher().eval()
    lay = MO.resolve(logical_cfg(), s, t)
    ids = toy_blocks()[0][:1]
    rows = torch.tensor([0, 5, 17])
    buf = MO.HostBuffers("cpu")
    with torch.no_grad(), MO.capture_teacher(lay, rows, buf) as tt:
        t.model(input_ids=ids, use_cache=False)
    sup = MO.ModuleSupervision(tt)
    with pytest.raises(HS.HiddenStateError, match="twice"):
        with sup.attach():
            s.model(input_ids=ids, use_cache=False)
            s.model.layers[1].self_attn.o_proj(torch.zeros(1, 32, 6 * 8))
    sup.release()
    assert not buf.leased


def test_an_identity_schedule_by_logical_position_is_same_indexs_computation_bit_for_bit(tmp_path):
    _, a, ga = aux_gradient(tmp_path / "same", blocks=uneven_blocks())
    tr = Trainer(cfg(tmp_path / "logical", module=logical_cfg(1.0)), student(), uneven_blocks(), teacher=teacher(),
                 device="cpu")
    b = objective_gradient(tr, 0, (0.0, 0.0, 0.0, 1.0), build_unweighted=False)
    gb = {n: p.grad.clone() for n, p in tr.student.named_parameters() if p.grad is not None}
    assert a["module"] == b["module"] and a["module_by_term"] == b["module_by_term"]
    assert set(ga) == set(gb) and all(torch.equal(ga[n], gb[n]) for n in ga)
