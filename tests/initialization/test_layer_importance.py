"""`layer_importance`: the first-order estimate of a block's removal, checked where it must be exact and against
finite differences where it is an approximation (CPU, float64).

1. A LINEAR residual network with causal mixing across positions: removing a block changes a linear readout by
   exactly ``-I_l``, so the estimate must equal the bypass to rounding -- sign, tensor placement (the block OUTPUT
   residual state) and the sum over earlier positions are all tested by that one equality.
2. A tiny random Qwen3: ``I_l`` equals the finite difference ``(m(1) - m(1 - eps)) / eps`` of the scaled update;
   ``alpha = 0`` is the bypass of `contribution.bypassed_blocks`; the traced forward does not move a margin; one
   decision's importance does not depend on the others read in the same row; nothing after the decision position
   enters it.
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
from aadistill.initialization.statistics.contribution import bypassed_blocks  # noqa: E402


# ---- 1. a linear residual network: the estimate is exact ------------------------------------------------------

class _LinearBlock(torch.nn.Module):
    """h_t -> h_t + W h_t + U mean_{s <= t} h_s: linear, residual, causal across positions."""

    def __init__(self, d, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.W = torch.nn.Parameter(0.3 * torch.randn(d, d, generator=g, dtype=torch.float64), requires_grad=False)
        self.U = torch.nn.Parameter(0.3 * torch.randn(d, d, generator=g, dtype=torch.float64), requires_grad=False)

    def forward(self, hidden_states, **kw):
        t = hidden_states.shape[1]
        cum = hidden_states.cumsum(dim=1) / torch.arange(1, t + 1, dtype=hidden_states.dtype).view(1, t, 1)
        return hidden_states + hidden_states @ self.W.T + cum @ self.U.T


class _LinearNet(torch.nn.Module):
    def __init__(self, d=6, vocab=7, n=5):
        super().__init__()
        g = torch.Generator().manual_seed(11)
        self.emb = torch.nn.Parameter(torch.randn(vocab, d, generator=g, dtype=torch.float64), requires_grad=False)
        self.layers = torch.nn.ModuleList(_LinearBlock(d, 100 + i) for i in range(n))
        self.head = torch.nn.Parameter(torch.randn(vocab, d, generator=g, dtype=torch.float64), requires_grad=False)


class _LinearAdapter:
    def blocks(self, model):
        return list(model.layers)

    def final_hidden_states(self, model, input_ids, attention_mask=None):
        h = model.emb[input_ids]
        for b in model.layers:
            h = b(h)
        return h

    def output_logits(self, model, hidden):
        return hidden @ model.head.T


def test_on_a_linear_residual_network_the_estimate_is_the_removal_exactly():
    net, ad = _LinearNet(), _LinearAdapter()
    ids = torch.tensor([[1, 4, 2, 6, 0, 3, 5, 2, 1]])
    rows, cols, pos, neg = [0, 0], [4, 8], [2, 5], [3, 1]
    gi = LI.gradient_importance(ad, net, ids, rows, cols, pos, neg)
    base = LI.margins(LI.decision_logits(ad, net, ids, rows, cols), pos, neg)
    for layer in range(len(net.layers)):
        with LI.scaled_block_update(ad, net, layer, 0.0):
            gone = LI.margins(LI.decision_logits(ad, net, ids, rows, cols), pos, neg)
        torch.testing.assert_close((base - gone).double(), gi.importance[:, layer], rtol=1e-9, atol=1e-9)
    assert gi.importance.abs().min() > 1e-6             #: a non-degenerate case: every block matters


def test_on_the_linear_network_the_removal_without_the_block_is_the_bypass():
    net, ad = _LinearNet(), _LinearAdapter()
    ids = torch.tensor([[3, 1, 4, 1, 5]])
    with LI.scaled_block_update(ad, net, 2, 0.0):
        a = ad.final_hidden_states(net, ids)
    kept = net.layers
    net.layers = torch.nn.ModuleList([m for i, m in enumerate(kept) if i != 2])
    b = ad.final_hidden_states(net, ids)
    net.layers = kept
    assert torch.equal(a, b)


# ---- 2. a tiny Qwen3 --------------------------------------------------------------------------------------------

def _qwen(n_layers=4, dtype=torch.float64):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=48, hidden_size=32, intermediate_size=48, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, num_hidden_layers=n_layers, tie_word_embeddings=False,
                      max_position_embeddings=128, use_cache=False)
    m = Qwen3ForCausalLM(cfg).to(dtype).eval()
    with torch.no_grad():
        for b in m.model.layers:                         #: norm gains away from 1 so they are exercised
            for nrm in (b.input_layernorm, b.post_attention_layernorm):
                nrm.weight.uniform_(0.5, 1.5)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


ADAPTER = get_adapter("qwen3")
IDS = torch.tensor([[5, 9, 2, 33, 17, 8, 40, 3, 12, 25, 6, 19, 31, 2, 44, 10]])
ROWS, COLS, POS, NEG = [0, 0, 0], [5, 10, 15], [3, 7, 11], [4, 8, 12]


def test_the_traced_forward_does_not_move_a_margin():
    m = _qwen()
    plain = LI.margins(LI.decision_logits(ADAPTER, m, IDS, ROWS, COLS), POS, NEG)
    gi = LI.gradient_importance(ADAPTER, m, IDS, ROWS, COLS, POS, NEG)
    assert torch.equal(plain, gi.margins)
    assert not any(p.grad is not None for p in m.parameters())       #: no parameter gradient was produced


@pytest.mark.parametrize("layer", [0, 1, 2, 3])
def test_the_estimate_is_the_derivative_of_the_scaled_update(layer):
    m = _qwen()
    gi = LI.gradient_importance(ADAPTER, m, IDS, ROWS, COLS, POS, NEG)
    #: a CENTRAL difference: HF's RMSNorm computes in float32 even in a float64 model, so a one-sided step small
    #: enough to make the truncation error negligible drowns in that rounding
    eps = 1e-3
    with LI.scaled_block_update(ADAPTER, m, layer, 1.0 + eps):
        up = LI.margins(LI.decision_logits(ADAPTER, m, IDS, ROWS, COLS), POS, NEG)
    with LI.scaled_block_update(ADAPTER, m, layer, 1.0 - eps):
        down = LI.margins(LI.decision_logits(ADAPTER, m, IDS, ROWS, COLS), POS, NEG)
    fd = ((up - down) / (2 * eps)).double()
    torch.testing.assert_close(fd, gi.importance[:, layer], rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("layer", [0, 2, 3])
def test_alpha_zero_is_the_bypass(layer):
    m = _qwen()
    with LI.scaled_block_update(ADAPTER, m, layer, 0.0):
        a = LI.decision_logits(ADAPTER, m, IDS, ROWS, COLS)
    with bypassed_blocks(m, {layer}):
        b = LI.decision_logits(ADAPTER, m, IDS, ROWS, COLS)
    assert torch.equal(a, b)


def test_alpha_one_is_the_model_itself():
    m = _qwen()
    a = LI.decision_logits(ADAPTER, m, IDS, ROWS, COLS)
    with LI.scaled_block_update(ADAPTER, m, 1, 1.0):
        b = LI.decision_logits(ADAPTER, m, IDS, ROWS, COLS)
    assert torch.equal(a, b)


def test_a_decision_does_not_depend_on_the_others_in_its_row_and_later_tokens_do_not_enter():
    m = _qwen()
    together = LI.gradient_importance(ADAPTER, m, IDS, ROWS, COLS, POS, NEG).importance
    alone = LI.gradient_importance(ADAPTER, m, IDS, [0], [10], [7], [8]).importance
    torch.testing.assert_close(alone[0], together[1], rtol=0, atol=1e-12)
    #: the same decision with every later token changed: nothing after position 10 can move it
    other = IDS.clone()
    other[0, 11:] = torch.tensor([1, 1, 1, 1, 1])
    again = LI.gradient_importance(ADAPTER, m, other, [0], [10], [7], [8]).importance
    torch.testing.assert_close(again, alone, rtol=0, atol=1e-12)


def test_earlier_items_in_the_row_contribute():
    """Packed context: the decision at position 15 reads positions 0..15, so changing the update at an earlier
    position (here: a different token 2 earlier in the row) changes the estimate."""
    m = _qwen()
    a = LI.gradient_importance(ADAPTER, m, IDS, [0], [15], [11], [12]).importance
    other = IDS.clone()
    other[0, 2] = 47
    b = LI.gradient_importance(ADAPTER, m, other, [0], [15], [11], [12]).importance
    assert not torch.allclose(a, b)


def test_the_trace_holds_the_block_output_residual_state():
    """The traced output of block l is the input of block l+1 (the same tensor), and the last block's output is
    what the final norm reads -- not an attention or MLP output, not a normalized tensor."""
    m = _qwen()
    with torch.no_grad(), LI.traced_residual_stream(ADAPTER, m) as tr:
        out = m.model(input_ids=IDS, use_cache=False, output_hidden_states=True)
    for i in range(3):
        assert tr.outputs[i] is tr.inputs[i + 1]
    torch.testing.assert_close(m.model.norm(tr.outputs[3]), out.last_hidden_state, rtol=0, atol=0)
    for i in range(4):
        torch.testing.assert_close(tr.inputs[i], out.hidden_states[i], rtol=0, atol=0)


def test_block_geometry_counts_and_bounds():
    m = _qwen()
    mask = torch.ones_like(IDS, dtype=torch.bool)
    mask[0, :3] = False
    with torch.no_grad(), LI.traced_residual_stream(ADAPTER, m) as tr:
        ADAPTER.final_hidden_states(m, IDS)
    g = LI.block_geometry(tr, mask)
    assert g["positions"] == [13] * 4
    assert all(-13 <= c <= 13 for c in g["cos_sum"]) and all(x > 0 for x in g["update_norm_sum"])


def test_refusals():
    m = _qwen()
    with pytest.raises(ValueError):
        with LI.scaled_block_update(ADAPTER, m, 4, 0.0):
            pass
    with pytest.raises(ValueError):
        LI.gradient_importance(ADAPTER, m, IDS, [0], [1, 2], [3], [4])


# ---- the reverse sweep is the same quantity ------------------------------------------------------------------------

def test_the_sweep_equals_the_whole_graph_on_the_linear_network():
    net, ad = _LinearNet(), _LinearAdapter()
    ids = torch.tensor([[1, 4, 2, 6, 0, 3, 5, 2, 1]])
    a = LI.gradient_importance(ad, net, ids, [0, 0], [4, 8], [2, 5], [3, 1])
    b = LI.gradient_importance_sweep(ad, net, ids, [0, 0], [4, 8], [2, 5], [3, 1])
    torch.testing.assert_close(b.importance, a.importance, rtol=1e-12, atol=1e-12)
    assert torch.equal(a.margins, b.margins)


def test_the_sweep_equals_the_whole_graph_on_qwen3():
    m = _qwen()
    a = LI.gradient_importance(ADAPTER, m, IDS, ROWS, COLS, POS, NEG)
    b = LI.gradient_importance_sweep(ADAPTER, m, IDS, ROWS, COLS, POS, NEG)
    torch.testing.assert_close(b.importance, a.importance, rtol=1e-9, atol=1e-11)
    assert torch.equal(a.margins, b.margins)
    assert b.recompute_equal and all(b.recompute_equal.values())
    assert all(p.requires_grad is False for p in m.parameters())


def test_the_sweep_restores_parameter_flags_and_leaves_no_gradient():
    m = _qwen()
    for p in m.parameters():
        p.requires_grad_(True)
    LI.gradient_importance_sweep(ADAPTER, m, IDS, [0], [10], [7], [8])
    assert all(p.requires_grad for p in m.parameters())
    assert all(p.grad is None for p in m.parameters())
