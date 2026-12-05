"""`window_residual`: the cached window output equals a full bypass forward bit for bit, the replay runs only the
window's later blocks and stops, no hook outlives a call, windows must be runs of consecutive surviving blocks, and the
masked sums are the float64 sums over the given positions only (CPU, a tiny random Qwen3 in float64)."""
from __future__ import annotations

import math

import pytest
import torch

from aadistill.initialization.specs.arch import get_adapter
from aadistill.initialization.statistics import window_residual as WR

N = 5


@pytest.fixture
def model():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=40, hidden_size=16, intermediate_size=24, num_attention_heads=2,
                      num_key_value_heads=1, head_dim=8, num_hidden_layers=N, max_position_embeddings=64,
                      use_cache=False, attn_implementation="sdpa")
    m = Qwen3ForCausalLM(cfg).to(torch.float64).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _fwd(model, ids):
    ad = get_adapter("qwen3")
    return lambda: ad.final_hidden_states(model, ids)


def test_cached_equals_bypass_and_the_replay_stops(model):
    ids = torch.randint(0, 40, (1, 12), generator=torch.Generator().manual_seed(1))
    skip = {1}
    surv = [0, 2, 3, 4]
    with WR.captured_block_io(model, skip) as store:
        _fwd(model, ids)()
    ran = []
    hs = [blk.register_forward_pre_hook(lambda m, a, i=i: ran.append(i)) for i, blk in enumerate(model.model.layers)]
    w = WR.Window(candidate=2, path=(0, 2, 3))
    cached = WR.window_output_without(_fwd(model, ids), model, skip, w, store)
    assert ran == [3]                                   #: only the window's block after the candidate ran
    for h in hs:
        h.remove()
    assert torch.equal(cached, WR.bypassed_window_output(_fwd(model, ids), model, skip, w))
    x, y = WR.window_reference(store, w, surv)
    assert torch.equal(x, store["in"][0]) and torch.equal(y, store["in"][4])
    for blk in model.model.layers:
        assert not blk._forward_hooks and not blk._forward_pre_hooks
    assert len(model.model.layers) == N                 #: the block list is restored


def test_windows_are_runs_of_consecutive_surviving_blocks():
    WR.Window(candidate=3, path=(2, 3, 4)).check([0, 2, 3, 4])
    for path, surv in (((2, 3, 4), [1, 2, 3, 5]), ((1, 3), [0, 1, 2, 3]), ((3,), [3, 4])):
        with pytest.raises(ValueError):
            WR.Window(candidate=3, path=path).check(surv)


def test_masked_sums_use_only_the_given_positions():
    g = torch.Generator().manual_seed(2)
    x, y, a = (torch.randn(7, 3, generator=g, dtype=torch.bfloat16) for _ in range(3))
    got = WR.masked_sums(x, y, a, {"k": torch.tensor([2, 5])})["k"]
    X, Y, A = (t[[2, 5]].double() for t in (x, y, a))
    want = [float((A - Y).pow(2).sum()), float((Y - X).pow(2).sum()), float((A - X).pow(2).sum()),
            float(((A - X) * (Y - X)).sum())]
    assert all(math.isclose(u, v, rel_tol=1e-12, abs_tol=1e-15) for u, v in zip(got, want))
