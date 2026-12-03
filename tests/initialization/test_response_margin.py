"""`response_margin`: the branched forward equals separate causal forwards, the margin is the length-normalised
log-probability difference, the gates leave the forward untouched and their gradient is the total derivative at
each block's output dotted with its update (CPU, tiny random Qwen3, float64 unless stated).

The gate gradient is checked EXACTLY against `layer_importance.traced_residual_stream` (autograd at the recorded
block outputs), and only for sign and size against a finite difference of the scaled update: HF's RMSNorm computes
in float32 even in a float64 model, so a finite difference of ``J`` is noisy below ``eps ~ 1e-2`` (measured:
0.000634, 0.000638, 0.000622, 0.0010 at eps 1e-2 ... 1e-5 for a gradient of 0.000634).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import aadistill.initialization  # noqa: F401,E402
from aadistill.initialization.specs.arch import get_adapter  # noqa: E402
from aadistill.initialization.statistics import layer_importance as LI  # noqa: E402
from aadistill.initialization.statistics import response_margin as RM  # noqa: E402
from aadistill.initialization.statistics.contribution import bypassed_blocks  # noqa: E402

ADAPTER = get_adapter("qwen3")


def _qwen(n_layers=4, dtype=torch.float64, attn="sdpa"):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=48, hidden_size=32, intermediate_size=48, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, num_hidden_layers=n_layers, tie_word_embeddings=False,
                      max_position_embeddings=128, use_cache=False, attn_implementation=attn)
    m = Qwen3ForCausalLM(cfg).to(dtype).eval()
    with torch.no_grad():
        for b in m.model.layers:
            for nrm in (b.input_layernorm, b.post_attention_layernorm):
                nrm.weight.uniform_(0.5, 1.5)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


#: a packed row of two items: item A = context [0, 4) + response [4, 9); item B = context [9, 12) + response [12, 16)
ROW = [5, 9, 2, 33, 17, 8, 40, 3, 12, 25, 6, 19, 31, 2, 44, 10]
#: A's negative differs from its positive from response token 2 on (row position 6); B's from its first token
BR = (RM.Branch(start=6, tokens=(21, 22, 23)), RM.Branch(start=12, tokens=(30, 1, 2, 7, 4)))
PAIRS = (
    RM.Pair(positive=RM.ScoredResponse(row_targets=(4, 5, 6, 7, 8)),
            negative=RM.ScoredResponse(row_targets=(4, 5), branch=0, branch_targets=(0, 1, 2)), weight=0.75),
    RM.Pair(positive=RM.ScoredResponse(row_targets=(12, 13, 14, 15)),
            negative=RM.ScoredResponse(branch=1, branch_targets=(0, 1, 2, 3, 4)), weight=0.25),
)


def _logprobs_separate(m, ids, targets):
    """log p(ids[t]) for each target position t, from a plain causal forward of ``ids`` alone."""
    with torch.no_grad():
        logits = m(torch.tensor([ids])).logits[0].to(torch.float64)
    lp = torch.log_softmax(logits, dim=-1)
    return torch.stack([lp[t - 1, ids[t]] for t in targets])


def test_the_row_and_every_branch_equal_separate_causal_forwards():
    m = _qwen()
    lay = RM.branched_row(ROW, BR)
    with torch.no_grad():
        h = ADAPTER.final_hidden_states(m, lay.input_ids, RM.model_mask(m, lay.attention_mask),
                                        position_ids=lay.position_ids)[0]
        plain = ADAPTER.final_hidden_states(m, torch.tensor([ROW]))[0]
    assert torch.allclose(h[:len(ROW)], plain, atol=1e-12, rtol=0)
    for b, o in zip(BR, lay.offsets):
        seq = ROW[:b.start] + list(b.tokens)
        with torch.no_grad():
            sep = ADAPTER.final_hidden_states(m, torch.tensor([seq]))[0]
        assert torch.allclose(h[o:o + len(b.tokens)], sep[b.start:], atol=1e-12, rtol=0)


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_the_margin_is_the_length_normalised_logprob_difference(attn):
    m = _qwen(attn=attn)
    got = RM.row_margins(ADAPTER, m, RM.branched_row(ROW, BR), PAIRS)
    pos_a = _logprobs_separate(m, ROW, [4, 5, 6, 7, 8]).mean()
    neg_a = _logprobs_separate(m, ROW[:6] + [21, 22, 23], [4, 5, 6, 7, 8]).mean()
    pos_b = _logprobs_separate(m, ROW, [12, 13, 14, 15]).mean()
    neg_b = _logprobs_separate(m, ROW[:12] + [30, 1, 2, 7, 4], [12, 13, 14, 15, 16]).mean()
    want = torch.stack([pos_a - neg_a, pos_b - neg_b])
    #: the eager path's softmax runs in float32 over a longer (masked) key list, so it agrees to float32 rounding
    tol = 1e-10 if attn == "sdpa" else 1e-6
    assert torch.allclose(got.margins, want, atol=tol, rtol=0)
    assert torch.allclose(got.objective, 0.75 * want[0] + 0.25 * want[1], atol=tol, rtol=0)


def test_a_branch_is_invisible_to_the_row_and_to_other_branches():
    m = _qwen()
    a = RM.row_margins(ADAPTER, m, RM.branched_row(ROW, BR), PAIRS)
    other = (BR[0], RM.Branch(start=12, tokens=(30, 1, 2, 7, 4)))
    #: changing branch 0's tokens moves only pair 0's negative
    changed = (RM.Branch(start=6, tokens=(3, 3, 3)), BR[1])
    b = RM.row_margins(ADAPTER, m, RM.branched_row(ROW, changed), PAIRS)
    assert torch.equal(a.positive, b.positive) and torch.equal(a.negative[1], b.negative[1])
    assert not torch.equal(a.negative[0], b.negative[0])
    assert other == BR


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_the_gates_leave_the_forward_bit_for_bit(dtype):
    m = _qwen(dtype=dtype)
    lay = RM.branched_row(ROW, BR)
    plain = RM.row_margins(ADAPTER, m, lay, PAIRS)
    with torch.enable_grad(), RM.residual_gates(ADAPTER, m) as g:
        gated = RM.row_margins(ADAPTER, m, lay, PAIRS)
    assert torch.equal(plain.margins, gated.margins.detach())
    assert g.shape == (4,)
    assert "forward" not in vars(m.model.layers[0])                      #: restored


def _objective_scaled(m, layer, alpha, lay):
    with LI.scaled_block_update(ADAPTER, m, layer, alpha):
        return float(RM.row_margins(ADAPTER, m, lay, PAIRS).objective)


def _traced(m, lay, pairs=PAIRS):
    """Σ_t <∂J/∂h_{l+1}(t), Δh_l(t)> per block, by autograd at the traced block outputs."""
    with torch.enable_grad(), LI.traced_residual_stream(ADAPTER, m, requires_grad=True) as tr:
        j = RM.row_margins(ADAPTER, m, lay, pairs).objective
        outs = [tr.outputs[i] for i in range(tr.n_blocks)]
        grads = torch.autograd.grad(j, outs)
    return torch.stack([(g * tr.update(i)).sum() for i, g in enumerate(grads)])


@pytest.mark.parametrize("checkpoint", [False, True])
def test_the_gate_gradient_is_the_output_derivative_dotted_with_the_update(checkpoint):
    m = _qwen()
    lay = RM.branched_row(ROW, BR)
    with torch.enable_grad(), RM.residual_gates(ADAPTER, m, checkpoint=checkpoint) as g:
        RM.row_margins(ADAPTER, m, lay, PAIRS, checkpoint=checkpoint).objective.backward()
    grad = g.grad.double()
    assert torch.allclose(grad, _traced(m, lay), atol=1e-12, rtol=1e-6)
    eps = 1e-2                                             #: sign and size against the scaled update
    for layer in range(4):
        fd = (_objective_scaled(m, layer, 1 + eps, lay) - _objective_scaled(m, layer, 1 - eps, lay)) / (2 * eps)
        assert grad[layer].item() == pytest.approx(fd, rel=2e-2, abs=1e-6)
    assert not any(p.grad is not None for p in m.parameters())


def test_both_responses_enter_the_gradient():
    m = _qwen()
    lay = RM.branched_row(ROW, BR)

    def grad_of(select):
        with torch.enable_grad(), RM.residual_gates(ADAPTER, m) as g:
            r = RM.row_margins(ADAPTER, m, lay, PAIRS)
            w = torch.tensor([p.weight for p in PAIRS], dtype=r.positive.dtype)
            select(r, w).backward()
        return g.grad.clone()

    total = grad_of(lambda r, w: r.objective)
    pos = grad_of(lambda r, w: (w * r.positive).sum())
    neg = grad_of(lambda r, w: (w * r.negative).sum())
    assert torch.allclose(total, pos - neg, atol=1e-7, rtol=0)           #: gates accumulate in float32
    assert neg.abs().max() > 0 and pos.abs().max() > 0


def test_gates_follow_the_current_block_list_inside_a_bypass():
    m = _qwen()
    m.config.use_cache = False
    lay = RM.branched_row(ROW, BR)
    with bypassed_blocks(m, [1]):
        plain = RM.row_margins(ADAPTER, m, lay, PAIRS).objective
        with torch.enable_grad(), RM.residual_gates(ADAPTER, m) as g:
            RM.row_margins(ADAPTER, m, lay, PAIRS).objective.backward()
        assert g.shape == (3,)
        #: aligned with the kept list (root blocks 0, 2, 3), and equal to the traced derivative of the bypassed model
        assert torch.allclose(g.grad.double(), _traced(m, lay), atol=1e-12, rtol=1e-6)
    assert float(plain) != float(RM.row_margins(ADAPTER, m, lay, PAIRS).objective)


def test_refusals():
    with pytest.raises(ValueError, match="outside"):
        RM.branched_row(ROW, [RM.Branch(start=0, tokens=(1,))])
    with pytest.raises(ValueError, match="empty"):
        RM.branched_row(ROW, [RM.Branch(start=3, tokens=())])
    lay = RM.branched_row(ROW, BR)
    with pytest.raises(ValueError, match="row target"):
        RM.targets(lay, RM.ScoredResponse(row_targets=(0,)))
    with pytest.raises(ValueError, match="branch target"):
        RM.targets(lay, RM.ScoredResponse(branch=0, branch_targets=(3,)))
    m = _qwen()
    with pytest.raises(ValueError, match="no scored token"):
        RM.row_margins(ADAPTER, m, lay, [RM.Pair(RM.ScoredResponse(), PAIRS[0].negative, 1.0)])
    with RM.residual_gates(ADAPTER, m):
        with pytest.raises(RuntimeError, match="refusing to stack"):
            with RM.residual_gates(ADAPTER, m):
                pass
    m.config._attn_implementation = "flash_attention_2"
    with pytest.raises(ValueError, match="takes no prepared tree mask"):
        RM.model_mask(m, lay.attention_mask)
