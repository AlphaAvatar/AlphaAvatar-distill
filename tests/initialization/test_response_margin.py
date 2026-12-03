"""`response_margin`: every branch is the ordinary causal forward of ``row[:start] + branch`` (values AND gradients,
with and without activation checkpointing, inside a bypass), the margin is the length-normalised log-probability
difference with each response's own token count, the gates leave the forward untouched and their gradient is the
total derivative at each block's output dotted with its update (CPU, tiny random Qwen3, float64 unless stated).

The references are separate plain forwards of each sequence (`_plain`): nothing shares a prefix there. The gate
gradient is also checked EXACTLY against `layer_importance.traced_residual_stream` and only for sign and size against
a finite difference of the scaled update (HF's RMSNorm computes in float32 even in a float64 model, so a finite
difference of ``J`` is noisy below ``eps ~ 1e-2``).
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
#: A's negative differs from its positive from response token 2 on (row position 6) and is SHORTER (3 tokens after
#: the shared 2 vs the positive's 3 more; then it ends); B's negative is LONGER than B's positive (6 vs 4 tokens) and
#: differs from its first token; B also has a corrected positive read as a branch from its response start
BR = (RM.Branch(start=6, tokens=(21, 22)),
      RM.Branch(start=12, tokens=(30, 1, 2, 7, 4, 11)),
      RM.Branch(start=12, tokens=(31, 2, 47)))
PAIRS = (
    RM.Pair(positive=RM.ScoredResponse(row_targets=(4, 5, 6, 7, 8)),
            negative=RM.ScoredResponse(row_targets=(4, 5), branch=0, branch_targets=(0, 1)), weight=0.75),
    #: B's positive is the corrected branch 2; its negative branch 1; B's own row tokens are context only
    RM.Pair(positive=RM.ScoredResponse(branch=2, branch_targets=(0, 1, 2)),
            negative=RM.ScoredResponse(branch=1, branch_targets=(0, 1, 2, 3, 4, 5)), weight=0.25),
)
#: the eager path runs its softmax in float32 (over a longer key list for a branch), so it agrees to float32 rounding
TOL = {"sdpa": 1e-12, "eager": 1e-6}
SEQS = {"A+": (ROW, range(4, 9)), "A-": (ROW[:6] + [21, 22], range(4, 8)),
        "B+": (ROW[:12] + [31, 2, 47], range(12, 15)), "B-": (ROW[:12] + [30, 1, 2, 7, 4, 11], range(12, 18))}


def _plain_logprobs(m, ids, targets, *, grad=False):
    """log p(ids[t]) for each target position t, from a plain causal forward of ``ids`` alone."""
    with torch.set_grad_enabled(grad):
        logits = m(torch.tensor([ids])).logits[0].to(torch.float64)
    lp = torch.log_softmax(logits, dim=-1)
    return torch.stack([lp[t - 1, ids[t]] for t in targets])


def _plain_objective(m, *, grad=False):
    s = {k: _plain_logprobs(m, ids, t, grad=grad).mean() for k, (ids, t) in SEQS.items()}
    return 0.75 * (s["A+"] - s["A-"]) + 0.25 * (s["B+"] - s["B-"]), s


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_each_branch_is_the_causal_forward_of_its_own_sequence(attn):
    m = _qwen(attn=attn)
    ids = torch.tensor([ROW])
    tol = TOL[attn]
    with torch.no_grad():
        h_row, kv = RM.row_forward(ADAPTER, m, ids)
        plain = ADAPTER.final_hidden_states(m, ids)[0]
        assert torch.allclose(h_row[0], plain, atol=tol, rtol=0)
        for b in BR:
            h = RM.branch_forward(ADAPTER, m, b, kv, "cpu")[0]
            sep = ADAPTER.final_hidden_states(m, torch.tensor([ROW[:b.start] + list(b.tokens)]))[0]
            assert torch.allclose(h, sep[b.start:], atol=tol, rtol=0)


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_the_margin_is_the_length_normalised_logprob_difference(attn):
    m = _qwen(attn=attn)
    got = RM.row_margins(ADAPTER, m, ROW, BR, PAIRS)
    want, s = _plain_objective(m)
    tol = TOL[attn]
    assert torch.allclose(got.positive, torch.stack([s["A+"], s["B+"]]), atol=tol, rtol=0)
    assert torch.allclose(got.negative, torch.stack([s["A-"], s["B-"]]), atol=tol, rtol=0)
    assert torch.allclose(got.objective, want, atol=tol, rtol=0)


def test_each_response_is_normalised_by_its_own_scored_count():
    m = _qwen()
    r = RM.response_logprob_sums(ADAPTER, m, ROW, BR, [x for p in PAIRS for x in (p.positive, p.negative)])
    #: the short negative scores 4 tokens (2 shared + 2 of its own), the long one 6, the corrected positive 3
    assert r.counts == [5, 4, 3, 6]
    for (k, (ids, t)), total in zip(SEQS.items(), r.sums):
        assert total.item() == pytest.approx(_plain_logprobs(m, ids, t).sum().item(), abs=1e-12)


def test_a_branch_is_invisible_to_the_row_and_to_other_branches():
    m = _qwen()
    a = RM.row_margins(ADAPTER, m, ROW, BR, PAIRS)
    changed = (RM.Branch(start=6, tokens=(3, 3)), BR[1], BR[2])
    b = RM.row_margins(ADAPTER, m, ROW, changed, PAIRS)
    assert torch.equal(a.positive, b.positive) and torch.equal(a.negative[1], b.negative[1])
    assert not torch.equal(a.negative[0], b.negative[0])


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_the_gates_leave_the_forward_bit_for_bit(dtype):
    m = _qwen(dtype=dtype)
    plain = RM.row_margins(ADAPTER, m, ROW, BR, PAIRS)
    with torch.enable_grad(), RM.residual_gates(ADAPTER, m) as g:
        gated = RM.row_margins(ADAPTER, m, ROW, BR, PAIRS)
    assert torch.equal(plain.margins, gated.margins.detach())
    assert g.shape == (4,)
    assert "forward" not in vars(m.model.layers[0])                      #: restored


def _gate_grad_plain(m):
    """dJ/dg from SEPARATE plain forwards of every sequence (no recorded prefix, no checkpointing)."""
    with torch.enable_grad(), RM.residual_gates(ADAPTER, m) as g:
        j, _ = _plain_objective(m, grad=True)
        j.backward()
    return g.grad.double().clone()


@pytest.mark.parametrize("checkpoint", [False, True])
def test_the_gate_gradient_equals_separate_forwards_through_the_prefix(checkpoint):
    """The branch's gradient reaches the row's blocks through the recorded prefix keys and values, with and without
    activation checkpointing (a recomputed block does not re-record): equal to separate plain forwards."""
    m = _qwen()
    with torch.enable_grad(), RM.residual_gates(ADAPTER, m, checkpoint=checkpoint) as g:
        RM.row_margins(ADAPTER, m, ROW, BR, PAIRS, checkpoint=checkpoint).objective.backward()
    assert torch.allclose(g.grad.double(), _gate_grad_plain(m), atol=1e-12, rtol=1e-6)  #: the gates are float32
    assert not any(p.grad is not None for p in m.parameters())


def _objective_scaled(m, layer, alpha):
    with LI.scaled_block_update(ADAPTER, m, layer, alpha):
        return float(RM.row_margins(ADAPTER, m, ROW, BR, PAIRS).objective)


def test_the_gate_gradient_has_the_sign_and_size_of_the_scaled_update():
    """Sign and size against a finite difference of ``J`` in each block's update scale (the exact identity
    gate gradient = output derivative x update is `layer_importance`'s, tested there)."""
    m = _qwen()
    with torch.enable_grad(), RM.residual_gates(ADAPTER, m) as g:
        RM.row_margins(ADAPTER, m, ROW, BR, PAIRS).objective.backward()
    grad = g.grad.double()
    eps = 1e-2
    for layer in range(4):
        fd = (_objective_scaled(m, layer, 1 + eps) - _objective_scaled(m, layer, 1 - eps)) / (2 * eps)
        assert grad[layer].item() == pytest.approx(fd, rel=2e-2, abs=1e-6)


def test_both_responses_enter_the_gradient():
    m = _qwen()

    def grad_of(select):
        with torch.enable_grad(), RM.residual_gates(ADAPTER, m, checkpoint=True) as g:
            r = RM.row_margins(ADAPTER, m, ROW, BR, PAIRS, checkpoint=True)
            w = torch.tensor([p.weight for p in PAIRS], dtype=r.positive.dtype)
            select(r, w).backward()
        return g.grad.clone()

    total = grad_of(lambda r, w: r.objective)
    pos = grad_of(lambda r, w: (w * r.positive).sum())
    neg = grad_of(lambda r, w: (w * r.negative).sum())
    assert torch.allclose(total, pos - neg, atol=1e-7, rtol=0)           #: gates accumulate in float32
    assert neg.abs().max() > 0 and pos.abs().max() > 0


def test_gates_and_branches_follow_the_current_block_list_inside_a_bypass():
    m = _qwen()
    with bypassed_blocks(m, [1]):
        got = RM.row_margins(ADAPTER, m, ROW, BR, PAIRS).objective
        want, _ = _plain_objective(m)
        assert torch.allclose(got, want, atol=1e-12, rtol=0)              #: branches read the bypassed model's prefix
        with torch.enable_grad(), RM.residual_gates(ADAPTER, m, checkpoint=True) as g:
            RM.row_margins(ADAPTER, m, ROW, BR, PAIRS, checkpoint=True).objective.backward()
        assert g.shape == (3,)
        assert torch.allclose(g.grad.double(), _gate_grad_plain(m), atol=1e-12, rtol=1e-6)  #: the gates are float32
    assert float(got) != float(RM.row_margins(ADAPTER, m, ROW, BR, PAIRS).objective)


def test_refusals():
    m = _qwen()
    with pytest.raises(ValueError, match="outside"):
        RM.check_layout(len(ROW), [RM.Branch(start=0, tokens=(1,))], [RM.ScoredResponse(row_targets=(4,))])
    with pytest.raises(ValueError, match="empty"):
        RM.check_layout(len(ROW), [RM.Branch(start=3, tokens=())], [RM.ScoredResponse(row_targets=(4,))])
    with pytest.raises(ValueError, match="row target"):
        RM.check_layout(len(ROW), [], [RM.ScoredResponse(row_targets=(0,))])
    #: a short negative may not score positions its branch does not hold
    with pytest.raises(ValueError, match="branch target outside"):
        RM.check_layout(len(ROW), BR[:1], [RM.ScoredResponse(branch=0, branch_targets=(0, 1, 2))])
    #: a long negative may not run past the caller's sequence length
    with pytest.raises(ValueError, match="over the limit"):
        RM.check_layout(len(ROW), BR, [PAIRS[1].negative], max_length=17)
    RM.check_layout(len(ROW), BR, [PAIRS[1].negative], max_length=18)
    with pytest.raises(ValueError, match="counted twice"):
        RM.check_layout(len(ROW), BR, [RM.ScoredResponse(branch=0, branch_targets=(0, 0))])
    with pytest.raises(ValueError, match="scores no token"):
        RM.row_margins(ADAPTER, m, ROW, BR, [RM.Pair(RM.ScoredResponse(), PAIRS[0].negative, 1.0)])
    with pytest.raises(RuntimeError, match="recorded no keys"):
        RM.BranchKV(RM.RowKV(), 3).update(torch.zeros(1, 2, 1, 8), torch.zeros(1, 2, 1, 8), 0)
    with RM.residual_gates(ADAPTER, m):
        with pytest.raises(RuntimeError, match="refusing to stack"):
            with RM.residual_gates(ADAPTER, m):
                pass
    m.config._attn_implementation = "flash_attention_2"
    with pytest.raises(ValueError, match="only sdpa and eager"):
        RM.causal_mask(m, 3, 2, "cpu")
