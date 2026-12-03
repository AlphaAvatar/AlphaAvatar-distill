"""The two depth searches on a tiny random Qwen3 (CPU, float64): the objective equals separate plain causal forwards
of every sequence, the real search's prefix reuse (row AND branches resumed after the candidate) equals a full
bypass, the gradient search's scores are the gate derivatives of that same objective, both follow the greedy rule,
and a search interrupted after a committed round resumes to the same result. Responses differ in length (a short
negative, a long negative, a derived positive branched from the response start)."""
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
        #: item A: response [4, 9), a SHORT negative (shares 1 token, 2 of its own); item B: response [13, 18), a
        #: derived positive (3 tokens from the response start) and a LONG negative (6 tokens)
        br.append(Branch(start=5, tokens=tuple(torch.randint(0, 48, (2,), generator=g).tolist())))
        resp += [ScoredResponse(row_targets=tuple(range(4, 9))),
                 ScoredResponse(row_targets=(4,), branch=0, branch_targets=(0, 1))]
        own += [(item, +1), (item, -1)]
        coef[(item, +1)], coef[(item, -1)] = 0.25 / 5, -0.25 / 3
        item += 1
        br.append(Branch(start=13, tokens=tuple(torch.randint(0, 48, (3,), generator=g).tolist())))
        br.append(Branch(start=13, tokens=tuple(torch.randint(0, 48, (6,), generator=g).tolist())))
        resp += [ScoredResponse(branch=1, branch_targets=(0, 1, 2)),
                 ScoredResponse(branch=2, branch_targets=tuple(range(6)))]
        own += [(item, +1), (item, -1)]
        coef[(item, +1)], coef[(item, -1)] = 0.25 / 3, -0.25 / 6
        item += 1
        specs.append(RowSpec(ids=ids, branches=br, responses=resp, owners=own))
    return specs, coef


def _plain_j(m, specs, coef):
    """J from SEPARATE plain causal forwards: the row alone for row targets, ``row[:start] + branch`` for each
    branch's targets (no recorded prefix, no checkpointing)."""
    total = torch.zeros((), dtype=torch.float64)
    for sp in specs:
        lp_row = torch.log_softmax(m(torch.tensor([sp.ids])).logits[0].double(), -1)
        for (i, s), r in zip(sp.owners, sp.responses):
            acc = sum((lp_row[p - 1, sp.ids[p]] for p in r.row_targets), torch.zeros((), dtype=torch.float64))
            if r.branch_targets:
                b = sp.branches[r.branch]
                seq = sp.ids[:b.start] + list(b.tokens)
                lp = torch.log_softmax(m(torch.tensor([seq])).logits[0].double(), -1)
                acc = acc + sum(lp[b.start + k - 1, seq[b.start + k]] for k in r.branch_targets)
            total = total + coef[(i, s)] * acc
    return total


def _scorer():
    m = _qwen()
    specs, coef = _specs()
    return m, S.MarginScorer(ADAPTER, m, specs, coef)


def test_the_objective_is_separate_plain_forwards():
    m, sc = _scorer()
    with torch.no_grad():
        want = float(_plain_j(m, *_specs()))
    assert sc.objective() == pytest.approx(want, abs=1e-12)
    with bypassed_blocks(m, {1, 3}), torch.no_grad():
        want_b = float(_plain_j(m, *_specs()))
    assert sc.objective(frozenset({1, 3})) == pytest.approx(want_b, abs=1e-12)


def test_the_margin_by_pair_type_adds_up_to_the_objective():
    """Round 7: the response preference margin reported by pair type -- each group equals J over its items alone (plain
    forwards), the groups add up to J, with and without bypassed blocks; an item in no group is refused."""
    m, sc = _scorer()
    specs, coef = _specs()
    groups = {"correct_vs_wrong": {0, 2}, "wrong_vs_wrong": {1, 3}}
    for skip in (frozenset(), frozenset({1, 3})):
        got = sc.objective_by(groups, skip)
        assert got["all"] == pytest.approx(sc.objective(skip), abs=1e-12)
        assert got["correct_vs_wrong"] + got["wrong_vs_wrong"] == pytest.approx(got["all"], abs=1e-12)
        for g, members in groups.items():
            sub = {k: (v if k[0] in members else 0.0) for k, v in coef.items()}
            with bypassed_blocks(m, set(skip)), torch.no_grad():
                assert got[g] == pytest.approx(float(_plain_j(m, specs, sub)), abs=1e-12)
    with pytest.raises(DMSError, match="in no reported group"):
        sc.objective_by({"correct_vs_wrong": {0, 1, 2}})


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
    from aadistill.initialization.statistics.response_margin import residual_gates
    m, sc = _scorer()
    skipped = {4}
    cands = [c for c in range(N) if c not in skipped]
    got = sc.grad_round(skipped, cands, checkpoint=True)
    with bypassed_blocks(m, skipped):
        with torch.enable_grad(), residual_gates(ADAPTER, m) as g:
            _plain_j(m, *_specs()).backward()
        want = g.grad.double()
    assert got == pytest.approx([float(x) for x in want], rel=1e-6, abs=1e-12)     #: float32 gates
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
