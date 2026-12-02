"""V1-mix's selection (`mix_driver`, `configs/stages/stage-1/depth_merge/mix_design.json`): the Delta formula on every
parameter tensor, the registered decision rule and tolerance, the student identity, the spans, the relay need and the
completion check. The GPU path (teacher, D, the whole-model scores) is the paid session itself."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

import aadistill.initialization  # noqa: F401,E402
from aadistill.initialization.planning import layer_merge as LM  # noqa: E402
from aadistill.initialization.specs.arch import get_adapter  # noqa: E402
from stages.depth_merge import mix_driver as MX  # noqa: E402

ADAPTER = get_adapter("qwen3")


def _teacher(n_layers=4):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    m = Qwen3ForCausalLM(Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=48, num_attention_heads=4,
                                     num_key_value_heads=2, head_dim=8, num_hidden_layers=n_layers,
                                     tie_word_embeddings=True, max_position_embeddings=64)).float()
    with torch.no_grad():                                      #: norm gains away from 1, so they are tested too
        for b in m.model.layers:
            for n in (b.input_layernorm, b.post_attention_layernorm, b.self_attn.q_norm, b.self_attn.k_norm):
                n.weight.uniform_(0.5, 1.5)
    return m


def test_delta_is_the_unit_difference_sum_on_every_parameter_and_a_two_block_span_is_the_later_block():
    t = _teacher()
    blocks = ADAPTER.blocks(t)
    tb = [LM.block_tensors(ADAPTER, blocks[i]) for i in range(4)]
    d3 = MX.delta_tensors(ADAPTER, t, (0, 1, 2))
    assert set(d3) == set(tb[0]) and {"attn_norm", "ffn_norm"} <= set(d3)      #: the norm gains included
    for k in tb[0]:
        zero = 0.0 * tb[0][k]
        assert torch.equal(d3[k], tb[0][k] + ((zero + (tb[1][k] - tb[0][k])) + (tb[2][k] - tb[0][k])))
        assert torch.allclose(d3[k], tb[1][k] + tb[2][k] - tb[0][k], rtol=0, atol=1e-12)
    d2 = MX.delta_tensors(ADAPTER, t, (1, 2))
    assert all(torch.equal(d2[k], tb[2][k]) for k in tb[2])                     #: theta_a + (theta_b - theta_a)
    assert set(LM._params(ADAPTER, blocks[0])) == set(d3)                       #: every reachable parameter


@pytest.mark.parametrize("kl, want", [
    ({"Keep": 3.0, "Alpha": 3.00005, "Delta": 3.1}, "Keep"),          #: within the tolerance of the minimum: kept
    ({"Keep": 3.00005, "Alpha": 3.0, "Delta": 3.1}, "Keep"),          #: Keep tied with the best: the weights stay
    ({"Keep": 3.0, "Alpha": 2.9, "Delta": 2.95}, "Alpha"),
    ({"Keep": 3.0, "Alpha": 2.9, "Delta": 2.90005}, "Alpha"),         #: Alpha and Delta tied, Keep worse: Alpha first
    ({"Keep": 3.0, "Alpha": 3.2, "Delta": 2.5}, "Delta"),
])
def test_the_rule_is_the_registered_one(kl, want):
    tol = MX.tolerance()
    assert tol == 1e-4
    assert MX.decide(kl, tol)[0] == want


def test_a_students_identity_is_its_tensors_not_their_order_or_the_tied_head():
    a = {"x": "1", "y": "2", "lm_head.weight": "e"}
    assert MX.identity_of(a) == MX.identity_of({"y": "2", "x": "1"})
    assert MX.identity_of(a) != MX.identity_of({"x": "1", "y": "3"})


def test_the_spans_are_v1s_in_teacher_layer_order():
    sp = MX.spans()
    assert sp == [(1, 2, 3), (7, 8, 9), (10, 11), (12, 13, 14, 15, 16, 17), (19, 20, 21), (24, 25, 26, 27, 28),
                  (29, 30), (31, 32, 33), (34, 35)]
    assert MX.statistics_ref()["sha256"].startswith("d3e9cd16")


def test_the_relay_need_is_ds_size_and_the_margin():
    n = MX.relay_need()
    assert n["need_bytes"] == 4007724000 + 1154 + 2 ** 30


def test_completion_needs_every_span_and_a_durable_init_unless_d_is_kept(tmp_path):
    out = tmp_path / "out"
    assert "selection" in MX.completion_problems(out)
    r = MX.records(out)
    (r / "steps").mkdir(parents=True)
    for k in range(9):
        (r / "steps" / f"{k:02d}.json").write_text("{}")
    (r / "selection.json").write_text(json.dumps({"status": "COMPLETE", "final": {"no_new_initialization": True}}))
    assert MX.completion_problems(out) == {}
    (r / "selection.json").write_text(json.dumps({"status": "COMPLETE", "final": {"relay": {"verified": False}}}))
    assert "final_relay" in MX.completion_problems(out)
    (r / "steps" / "08.json").unlink()
    assert "steps" in MX.completion_problems(out)
