"""The two depth searches on a tiny random Qwen3 (CPU, float64): the real search's prefix reuse equals a full
bypass, the gradient search's scores are the gate derivatives of the same objective, both follow the greedy rule,
and a search interrupted after a committed round resumes to the same result."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts"):
    sys.path.insert(0, str(REPO / _p))

from aadistill.initialization.adapters import register_builtin_adapters  # noqa: E402
from aadistill.initialization.specs.arch import get_adapter  # noqa: E402
from aadistill.initialization.statistics import layer_importance as LI  # noqa: E402
from aadistill.initialization.statistics.contribution import bypassed_blocks  # noqa: E402
from aadistill.initialization.statistics.response_margin import Branch, ScoredResponse  # noqa: E402
from stages.depth_margin_selection import search as S  # noqa: E402
from stages.depth_margin_selection.common import DMSError  # noqa: E402
from stages.depth_margin_selection.rows import RowSpec  # noqa: E402

register_builtin_adapters()
ADAPTER = get_adapter("qwen3")
N = 6


def _qwen():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(1)
    cfg = Qwen3Config(vocab_size=48, hidden_size=32, intermediate_size=48, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, num_hidden_layers=N, tie_word_embeddings=False,
                      max_position_embeddings=128, use_cache=False, attn_implementation="sdpa")
    m = Qwen3ForCausalLM(cfg).to(torch.float64).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _specs():
    g = torch.Generator().manual_seed(3)
    specs, coef = [], {}
    item = 0
    for _row in range(2):
        ids = torch.randint(0, 48, (20,), generator=g).tolist()
        br, resp, own = [], [], []
        for start in (4, 13):                       #: two items per row, responses [start, start+5)
            neg = torch.randint(0, 48, (4,), generator=g).tolist()
            br.append(Branch(start=start + 1, tokens=tuple(neg)))
            resp += [ScoredResponse(row_targets=tuple(range(start, start + 5))),
                     ScoredResponse(row_targets=(start,), branch=len(br) - 1, branch_targets=(0, 1, 2, 3))]
            own += [(item, +1), (item, -1)]
            coef[(item, +1)], coef[(item, -1)] = 0.25 / 5, -0.25 / 5
            item += 1
        specs.append(RowSpec(ids=ids, branches=br, responses=resp, owners=own))
    return specs, coef


def _scorer():
    m = _qwen()
    specs, coef = _specs()
    return m, S.MarginScorer(ADAPTER, m, specs, coef)


def test_real_round_prefix_reuse_equals_a_full_bypass():
    m, sc = _scorer()
    skipped = {2}
    cands = [c for c in range(N) if c not in skipped]
    got = sc.real_round(skipped, cands)
    j = sc.objective(frozenset(skipped))
    want = [j - sc.objective(frozenset(skipped | {c})) for c in cands]
    assert got == pytest.approx(want, abs=1e-12)
    assert sc.last["J_current"] == pytest.approx(j, abs=1e-12)


def test_grad_round_is_the_gate_derivative_of_the_same_objective():
    m, sc = _scorer()
    skipped = {4}
    cands = [c for c in range(N) if c not in skipped]
    got = sc.grad_round(skipped, cands, checkpoint=True)
    #: against the traced total derivative at each surviving block's output, on the bypassed model
    kept = [i for i in range(N) if i not in skipped]
    want = torch.zeros(len(kept), dtype=torch.float64)
    with bypassed_blocks(m, skipped):
        for r in sc.rows:
            with torch.enable_grad(), LI.traced_residual_stream(ADAPTER, m, requires_grad=True) as tr:
                jr = sc._row_j(r)
                grads = torch.autograd.grad(jr, [tr.outputs[i] for i in range(tr.n_blocks)])
            want += torch.stack([(gr * tr.update(i)).sum() for i, gr in enumerate(grads)])
    assert got == pytest.approx([float(x) for x in want], rel=1e-6, abs=1e-12)
    assert sc.last["J_current"] == pytest.approx(sc.objective(frozenset(skipped)), abs=1e-12)


@pytest.mark.parametrize("objective", ["real", "grad"])
def test_the_search_follows_the_greedy_rule_and_resumes(tmp_path, objective):
    m, sc = _scorer()
    ident = S.identity(objective, {"test": True})
    j1 = tmp_path / "journal.json"
    full = S.run(sc, objective, j1, ident, keep=3)
    doc = json.loads(j1.read_text())
    assert len(doc["rounds"]) == 3 and len(full["kept"]) == 3
    for x in doc["rounds"]:
        rec = x["record"]
        best = min(rec["table"], key=lambda t: (t["score"], t["candidate"]))
        assert rec["chosen"] == best["candidate"]
        assert [t["candidate"] for t in rec["table"]] == [c for c in range(N) if c not in rec["removed_before"]]
    #: interrupted after the first committed round: the restart replays it and ends where the whole search did
    j2 = tmp_path / "journal2.json"
    S.write_journal(j2, ident, doc["rounds"][:1])
    again = S.run(sc, objective, j2, ident, keep=3)
    assert again["kept"] == full["kept"] and again["rounds_resumed"] == 1
    assert again["resume_anchor"]["gate"] is (objective == "real")
    if objective == "real":
        assert again["resume_anchor"]["abs_diff"] == 0.0


def test_a_journal_of_another_identity_is_refused(tmp_path):
    m, sc = _scorer()
    j = tmp_path / "journal.json"
    S.write_journal(j, S.identity("real", {"pairs": "a"}), [])
    with pytest.raises(DMSError, match="another search identity"):
        S.run(sc, "real", j, S.identity("real", {"pairs": "b"}), keep=4)


def test_a_journal_that_breaks_the_greedy_rule_is_refused(tmp_path):
    m, sc = _scorer()
    ident = S.identity("real", {"t": 1})
    j = tmp_path / "journal.json"
    S.run(sc, "real", j, ident, keep=4)
    doc = json.loads(j.read_text())
    rec = doc["rounds"][0]["record"]
    rec["chosen"] = max(t["candidate"] for t in rec["table"] if t["candidate"] != rec["chosen"])
    j.write_text(json.dumps(doc))
    with pytest.raises(DMSError, match="not greedy rounds"):
        S.run(sc, "real", j, ident, keep=4)
