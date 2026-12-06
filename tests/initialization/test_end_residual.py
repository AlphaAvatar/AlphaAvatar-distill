"""`end_residual`: the end of the stack is the final norm's input; the prefix-reuse end of a candidate-bypassed model
equals a full bypass forward bit for bit (both before and after the final norm); every later surviving block re-runs on
the changed input and nothing before the candidate runs; the last surviving block's bypass reads the new end; no hook
outlives a call; the masked sums are float64 sums over the given positions only (CPU, a tiny random Qwen3 in
float64)."""
from __future__ import annotations

import copy
import math

import pytest
import torch

from aadistill.initialization.specs.arch import get_adapter
from aadistill.initialization.statistics import end_residual as ER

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


def _ad():
    return get_adapter("qwen3")


def _fwd(model, ids):
    return lambda: _ad().final_hidden_states(model, ids)


def _ids(seed=1, n=12):
    return torch.randint(0, 40, (1, n), generator=torch.Generator().manual_seed(seed))


def _pruned_end(model, kept, ids):
    """The end of the stack (the last kept block's output) and the model's own output, from an INDEPENDENT copy whose
    module list physically holds only ``kept``."""
    m = copy.deepcopy(model)
    layers = list(m.model.layers)
    got = {}
    h = layers[kept[-1]].register_forward_hook(lambda mod, a, kw, o: got.__setitem__("o", o[0] if isinstance(o, tuple)
                                                                                     else o), with_kwargs=True)
    _ad().set_blocks(m, [layers[i] for i in kept], update_config=False)
    with torch.no_grad():
        out = _ad().final_hidden_states(m, ids)
    h.remove()
    return got["o"], out


@pytest.mark.parametrize("skip", [set(), {1}, {0, 3}, {4}, {1, 2}])
def test_the_prefix_reuse_equals_a_full_bypass_forward(model, skip):
    ids = _ids()
    norm = _ad().final_norm(model)
    surv = [i for i in range(N) if i not in skip]
    with ER.captured_end(model, norm, skip) as store:
        _fwd(model, ids)()
    for c in surv:
        cached, cached_n = ER.end_without(_fwd(model, ids), model, norm, skip, c, store)
        full, full_n = ER.bypassed_end(_fwd(model, ids), model, norm, skip, c)
        assert torch.equal(cached, full) and torch.equal(cached_n, full_n), (skip, c)
        #: and both are the end of a model that physically lacks the candidate
        end, out = _pruned_end(model, [i for i in surv if i != c], ids)
        assert torch.equal(cached, end) and torch.equal(cached_n, out)
    for blk in model.model.layers:
        assert not blk._forward_hooks and not blk._forward_pre_hooks
    assert not norm._forward_hooks and len(model.model.layers) == N


def test_the_end_is_the_final_norm_input(model):
    ids = _ids(2)
    norm = _ad().final_norm(model)
    for skip in (set(), {N - 1}, {2, N - 1}):
        surv = [i for i in range(N) if i not in skip]
        with ER.captured_end(model, norm, skip) as store:
            own = _fwd(model, ids)()
        end, out = _pruned_end(model, surv, ids)
        assert torch.equal(store["end"], end)               #: the last SURVIVING block's output, before the norm
        assert torch.equal(store["end_normed"], own) and torch.equal(norm(store["end"]), own)
        assert not torch.equal(store["end"], own)           #: the final norm changes it: the readout is before it


def test_every_later_block_reruns_and_nothing_before_the_candidate(model):
    ids = _ids(3)
    norm = _ad().final_norm(model)
    skip = {3}
    with ER.captured_end(model, norm, skip) as store:
        _fwd(model, ids)()
    ran = []
    hs = [blk.register_forward_pre_hook(lambda m, a, i=i: ran.append(i)) for i, blk in enumerate(model.model.layers)]
    ER.end_without(_fwd(model, ids), model, norm, skip, 1, store)
    assert ran == [2, 4]                                    #: every surviving block after 1, the removed 3 never
    ran.clear()
    ER.end_without(_fwd(model, ids), model, norm, skip, 4, store)
    assert ran == []                                        #: the last surviving block: nothing re-runs
    for h in hs:
        h.remove()
    assert ER.surviving_after(N, skip, 1) == [2, 4] and ER.surviving_after(N, skip, 4) == []


def test_the_rerun_recomputes_attention_on_the_changed_input(model):
    """A later block's output at position 5 depends on its input at position 0 (its keys and values are recomputed
    from the changed input, no cache): perturbing the candidate's recorded input changes the end downstream."""
    ids = _ids(4)
    norm = _ad().final_norm(model)
    with ER.captured_end(model, norm, set()) as store:
        _fwd(model, ids)()
    base, _ = ER.end_without(_fwd(model, ids), model, norm, set(), 1, store)
    store["in"][1] = store["in"][1].clone()
    store["in"][1][0, 0] += 1.0
    moved, _ = ER.end_without(_fwd(model, ids), model, norm, set(), 1, store)
    assert not torch.equal(base[0, 5], moved[0, 5])


def test_the_last_block_s_bypass_reads_the_new_end(model):
    ids = _ids(5)
    norm = _ad().final_norm(model)
    skip = {N - 1}
    with ER.captured_end(model, norm, skip) as store:
        _fwd(model, ids)()
    a, an = ER.end_without(_fwd(model, ids), model, norm, skip, N - 2, store)
    end, out = _pruned_end(model, list(range(N - 2)), ids)
    assert torch.equal(a, store["in"][N - 2]) and torch.equal(a, end) and torch.equal(an, out)


def test_masked_end_sums_are_float64_sums_over_the_positions_only():
    g = torch.Generator().manual_seed(6)
    y, a, yn, an = (torch.randn(1, 9, 4, generator=g, dtype=torch.bfloat16) for _ in range(4))
    groups = {"k": torch.tensor([1, 4, 7]), "z": torch.tensor([], dtype=torch.long)}
    got = ER.masked_end_sums(y, a, yn, an, groups)
    assert got["z"] == tuple(0.0 for _ in ER.SUMS)
    Y, A, YN, AN = (t[0, [1, 4, 7]].double() for t in (y, a, yn, an))
    cos = (A * Y).sum(-1) / (A.norm(dim=-1) * Y.norm(dim=-1))
    want = [(A - Y).pow(2).sum(), Y.pow(2).sum(), A.pow(2).sum(), (A * Y).sum(), (AN - YN).pow(2).sum(),
            (1 - cos).sum(), Y.norm(dim=-1).sum(), A.norm(dim=-1).sum(), 0.0]
    assert all(math.isclose(u, float(v), rel_tol=1e-12, abs_tol=1e-15) for u, v in zip(got["k"], want))
    s = dict(zip(ER.SUMS, got["k"]))
    assert math.isclose(s["num"], s["alt"] + s["ref"] - 2 * s["dot"], rel_tol=1e-9, abs_tol=1e-12)
    #: the upcast happens BEFORE the subtraction and the squares: in bf16, 1 - 2^-9 and (255/256)^2 would round
    y2 = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.bfloat16)
    a2 = torch.tensor([[2.0 ** -9, 255 / 256, 255 / 256]], dtype=torch.bfloat16)
    num = ER.masked_end_sums(y2, a2, y2, a2, {0: torch.tensor([0])})[0][0]
    assert num == (1 - 2.0 ** -9) ** 2 + 2 * (255 / 256) ** 2
    assert num != float((a2 - y2).pow(2).sum())             #: what bf16 arithmetic would have given
    #: a zero-norm end leaves that position's cosine undefined: counted, never given a value
    y3 = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    a3 = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    s3 = dict(zip(ER.SUMS, ER.masked_end_sums(y3, a3, y3, a3, {0: torch.tensor([0, 1])})[0]))
    assert s3["cos_undefined"] == 1.0 and s3["cosd"] == 1.0 and s3["num"] == 3.0


def test_a_candidate_that_does_not_survive_is_refused(model):
    ids = _ids()
    norm = _ad().final_norm(model)
    with ER.captured_end(model, norm, {2}) as store:
        _fwd(model, ids)()
    with pytest.raises(ValueError):
        ER.end_without(_fwd(model, ids), model, norm, {2}, 2, store)
    with pytest.raises(ValueError):
        ER.row_end_sums(_fwd(model, ids), model, norm, {2}, [2], {0: torch.tensor([1])})
