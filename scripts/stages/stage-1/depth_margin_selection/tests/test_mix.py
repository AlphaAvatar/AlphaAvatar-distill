"""v1.1-mix (maintainer 2026-12-08) at $0: the registered segments of R's mapping, the candidates' arithmetic, the rule,
and the pod's selection end to end on a tiny random 36-block Qwen3 at R's mapping (CPU, float64): the real statistics
pass and alignments, Alpha (M-act) and Delta, J and its preferred / dispreferred split from one forward, the J_Keep
re-reading, the per-segment records and a resume from them, and the student rebuilt as a standalone model whose J is
the bypass J. CUDA numerics, the real model's memory and the relay are the pod's to show."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    sys.path.insert(0, str(REPO / _p))

from aadistill.initialization.adapters import register_builtin_adapters  # noqa: E402
from aadistill.initialization.planning import layer_merge as LM  # noqa: E402
from aadistill.initialization.planning.frozen_mapping import keep_blocks  # noqa: E402
from aadistill.initialization.specs.arch import get_adapter  # noqa: E402
from aadistill.initialization.statistics.response_margin import Branch, ScoredResponse  # noqa: E402
from stages.depth_margin_selection import mix as M  # noqa: E402
from stages.depth_margin_selection import mix_driver as MD  # noqa: E402
from stages.depth_margin_selection.driver import Status  # noqa: E402
from stages.depth_margin_selection.rows import RowSpec  # noqa: E402

register_builtin_adapters()
ADAPTER = get_adapter("qwen3")
KEPT = [0, 2, 3, 5, 6, 7, 9, 10, 11, 14, 15, 17, 19, 22, 24, 33]
V = 48


# ---- the registered segments ---------------------------------------------------------------------------------------

def test_r_s_mapping_gives_the_registered_ten_segments():
    ini = M.base()
    assert ini["kept_layers"] == KEPT
    segs = M.segments(KEPT)
    assert M.segment_problems(segs) == []
    assert [s["length"] for s in segs].count(1) == 6 and [s["length"] for s in segs].count(2) == 3
    assert [s["length"] for s in segs].count(8) == 1 and len(segs) == 10
    last, run = segs[-1], segs[8]
    assert [x + 1 for x in last["group"]] == [34, 35, 36] and last["slot"] + 1 == 34        #: one block at 34's place
    assert run["kind"] == "separate" and run["removed_1_based"] == list(range(26, 34))
    keep = M.mapping(segs, {}, KEPT)
    merged = M.mapping(segs, {8: "Alpha"}, KEPT)
    assert [r["teacher_layers_1_based"] for r in keep[14:16]] == [[25], [34]]                 #: Keep: [25, 34]
    assert [r["teacher_layers_1_based"] for r in merged[14:17]] == [[25], list(range(26, 34)), [34]]
    assert 24 not in run["group"]                                                             #: 25 is not in M
    assert len(M.slots(segs, {}, KEPT)) == 16 and len(M.slots(segs, {8: "Delta"}, KEPT)) == 17
    assert M.skip_set(segs, {}, KEPT) == frozenset(set(range(36)) - set(KEPT))
    assert 25 not in M.skip_set(segs, {8: "Alpha"}, KEPT) and 24 not in M.skip_set(segs, {8: "Alpha"}, KEPT)


def test_another_mapping_is_refused_against_the_registration():
    segs = M.segments([0, 1, 4, 5, 6, 7, 10, 12, 18, 19, 22, 23, 24, 29, 31, 34])              #: D's mapping
    assert M.segment_problems(segs)


def test_the_rule_takes_the_highest_j_and_breaks_ties_keep_alpha_delta():
    assert M.decide({"Keep": 0.1, "Alpha": 0.2, "Delta": 0.15}) == "Alpha"
    assert M.decide({"Keep": 0.1, "Alpha": 0.1, "Delta": 0.1}) == "Keep"
    assert M.decide({"Keep": 0.0, "Alpha": 0.3, "Delta": 0.3}) == "Alpha"
    assert M.decide({"Keep": 0.1, "Alpha": 0.1 - 1e-15, "Delta": 0.1 + 1e-15}) == "Delta"      #: tolerance 0: strict
    assert M.tolerance() == 0.0


def test_delta_of_a_single_removed_block_is_that_block():
    g = torch.Generator().manual_seed(0)
    a = {"w": torch.randn(4, 4, generator=g).to(torch.bfloat16)}
    b = {"w": torch.randn(4, 4, generator=g).to(torch.bfloat16)}
    c = {"w": torch.randn(4, 4, generator=g).to(torch.bfloat16)}
    assert torch.equal(M.delta_tensors([a, b])["w"].to(torch.bfloat16), b["w"])               #: theta_a + (b - a) = b
    want = b["w"].double() + c["w"].double() - a["w"].double()
    assert torch.equal(M.delta_tensors([a, b, c])["w"], want)


# ---- the pod's selection on the tiny teacher -------------------------------------------------------------------------

def _teacher():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(7)
    cfg = Qwen3Config(vocab_size=V, hidden_size=32, intermediate_size=48, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, num_hidden_layers=36, tie_word_embeddings=True,
                      max_position_embeddings=128, use_cache=False, attn_implementation="sdpa")
    m = Qwen3ForCausalLM(cfg).to(torch.float64).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _specs():
    g = torch.Generator().manual_seed(3)
    specs, coef, item = [], {}, 0
    for _row in range(3):
        ids = torch.randint(0, V, (24,), generator=g).tolist()
        br = [Branch(start=5, tokens=tuple(torch.randint(0, V, (2,), generator=g).tolist())),
              Branch(start=13, tokens=tuple(torch.randint(0, V, (3,), generator=g).tolist())),
              Branch(start=13, tokens=tuple(torch.randint(0, V, (6,), generator=g).tolist()))]
        resp = [ScoredResponse(row_targets=tuple(range(4, 9))),
                ScoredResponse(row_targets=(4,), branch=0, branch_targets=(0, 1)),
                ScoredResponse(branch=1, branch_targets=(0, 1, 2)),
                ScoredResponse(branch=2, branch_targets=tuple(range(6)))]
        own = [(item, +1), (item, -1), (item + 1, +1), (item + 1, -1)]
        coef[(item, +1)], coef[(item, -1)] = 0.2 / 5, -0.2 / 3
        coef[(item + 1, +1)], coef[(item + 1, -1)] = 0.15 / 3, -0.15 / 6
        item += 2
        specs.append(RowSpec(ids=ids, branches=br, responses=resp, owners=own))
    return specs, coef


def _batches(n=3, t=40):
    g = torch.Generator().manual_seed(5)
    seqs = [torch.randint(0, V, (1, t), generator=g) for _ in range(n)]

    def make():
        for s in seqs:
            yield SimpleNamespace(batch=SimpleNamespace(input_ids=s, attention_mask=torch.ones_like(s)),
                                  original_indices=(0,))
    return make


def _stats(teacher, segs):
    from stages.depth_merge import merge as DM
    from stages.reasoning_inheritance import layer_merge as LMX
    st = LMX.collect_statistics(ADAPTER, teacher, [s["group"] for s in segs], _batches(), None, chunk=16)
    n_q, n_kv, _ = ADAPTER.head_groups(ADAPTER.spec_of(teacher))
    al, _rep = DM.pair_alignments(st, n_q, n_kv)
    assert len(al) == 19                                         #: 12 absorbed pairs + 7 in the separate run
    return LMX.statistics_tensors(st, al)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    teacher = _teacher()
    segs = M.segments(KEPT)
    specs, coef = _specs()
    stats = _stats(teacher, segs)
    orig, cand, crec = MD.candidates(ADAPTER, teacher, segs, stats)
    scorer = MD.MixScorer(ADAPTER, teacher, specs, coef)
    out = tmp_path_factory.mktemp("mix") / "out"
    j_r = scorer.measure(M.skip_set(segs, {}, KEPT))
    choices, steps = MD.select(scorer, ADAPTER, teacher, segs, KEPT, cand, orig, out, Status(out / "st"), 0.0, {},
                               j_r["J"])
    return SimpleNamespace(teacher=teacher, segs=segs, specs=specs, coef=coef, stats=stats, orig=orig, cand=cand,
                           crec=crec, scorer=scorer, out=out, j_r=j_r, choices=choices, steps=steps)


def test_j_and_its_preferred_and_dispreferred_parts_come_from_one_forward(run):
    from stages.depth_margin_selection import search as S
    fresh = _teacher()
    skip = M.skip_set(run.segs, {}, KEPT)
    m = MD.MixScorer(ADAPTER, fresh, run.specs, run.coef).measure(skip)
    assert m["J"] == pytest.approx(S.MarginScorer(ADAPTER, fresh, run.specs, run.coef).objective(skip), abs=1e-14)
    assert m["P"] - m["Q"] == pytest.approx(m["J"], abs=1e-14)
    assert m["J"] == run.j_r["J"]


def test_delta_records_the_teacher_block_it_reduces_to(run):
    for s in run.segs:
        r = run.crec[s["k"]]["Delta"]
        if s["kind"] == "absorbed" and len(s["group"]) == 2:
            assert r["single_removed_block"]["equals_teacher_block_bit_for_bit"] is True
        else:
            assert "single_removed_block" not in r


def test_every_segment_is_decided_by_the_rule_from_the_previous_choice(run):
    assert [s["segment"] for s in run.steps] == list(range(10))
    prev = run.j_r["J"]
    for st in run.steps:
        assert st["J"]["Keep"] == prev                            #: the re-read Keep is the previous choice, exactly
        assert st["choice"] == M.decide(st["J"])
        assert st["J"]["Alpha"] != st["J"]["Keep"] and st["J"]["Delta"] != st["J"]["Keep"]
        assert st["P"][st["choice"]] - st["Q"][st["choice"]] == pytest.approx(st["J"][st["choice"]], abs=1e-14)
        if st["choice"] != "Keep":
            ch = st["chosen_change"]
            assert ch["dP"] - ch["dQ"] == pytest.approx(ch["dJ"], abs=1e-14)
        assert json.loads((MD.records(run.out) / "steps" / f"{st['segment']}.json").read_text())["choice"] == \
            st["choice"]
        prev = st["J"][st["choice"]]
    inc = M.increments(run.j_r["J"], run.steps)
    assert inc["sum"] == pytest.approx(inc["last_minus_J_R"], abs=1e-14)
    assert all(abs(x) == 0.0 for x in inc["keep_rereads_minus_previous_choice"])


def test_the_standalone_student_is_the_scored_one(run, tmp_path):
    slots = M.slots(run.segs, run.choices, KEPT)
    child = keep_blocks(ADAPTER, run.teacher, slots, seed=0).eval()
    assert len(ADAPTER.blocks(child)) == (17 if run.choices[8] != "Keep" else 16)
    sa = MD.MixScorer(ADAPTER, child, run.specs, run.coef).measure()
    assert sa["J"] == pytest.approx(run.steps[-1]["J"][run.steps[-1]["choice"]], abs=1e-12)
    #: a chosen merge sits at its segment's place in the standalone model, the candidate's tensors exactly
    for s in run.segs:
        c = run.choices[s["k"]]
        if c == "Keep":
            continue
        got = LM.block_tensors(ADAPTER, ADAPTER.blocks(child)[slots.index(s["slot"])])
        assert all(torch.equal(got[k], run.cand[s["k"]][c][k].to(torch.float64)) for k in got)


def test_a_resume_rebuilds_the_decided_segments_and_reproduces_the_rest(run):
    teacher = _teacher()
    orig, cand, _ = MD.candidates(ADAPTER, teacher, run.segs, run.stats)
    restored = {st["segment"]: st for st in run.steps[:4]}
    scorer = MD.MixScorer(ADAPTER, teacher, run.specs, run.coef)
    choices, steps = MD.select(scorer, ADAPTER, teacher, run.segs, KEPT, cand, orig, run.out.parent / "resumed",
                               Status(run.out.parent / "st2"), 0.0, restored, run.j_r["J"])
    assert choices == run.choices
    assert [s["accepted_identity"] for s in steps] == [s["accepted_identity"] for s in run.steps]
    #: a restored segment whose recorded identity does not match is refused
    bad = {0: {**run.steps[0], "accepted_identity": "0" * 64}}
    with pytest.raises(M.MixError):
        MD.select(MD.MixScorer(ADAPTER, _teacher(), run.specs, run.coef), ADAPTER, _teacher(), run.segs, KEPT, cand,
                  orig, run.out.parent / "bad", Status(run.out.parent / "st3"), 0.0, bad, run.j_r["J"])


def test_a_keep_reread_that_differs_stops_the_selection(run, tmp_path):
    teacher = _teacher()
    orig, cand, _ = MD.candidates(ADAPTER, teacher, run.segs, run.stats)
    scorer = MD.MixScorer(ADAPTER, teacher, run.specs, run.coef)
    with pytest.raises(M.MixError, match="not reproducible"):
        MD.select(scorer, ADAPTER, teacher, run.segs, KEPT, cand, orig, tmp_path / "o", Status(tmp_path / "s"), 0.0,
                  {}, run.j_r["J"] + 1e-9)


def test_the_completion_check_reads_the_selection_record(tmp_path):
    out = tmp_path / "out"
    assert MD.completion_problems(out) == {"selection_record": "absent"}
    p = out / M.ARM / "selection_record.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"status": "COMPLETE", "segments": [1] * 10, "steps": [1] * 10,
                             "final": {"all_keep": True}}))
    assert MD.completion_problems(out) == {}
    p.write_text(json.dumps({"status": "COMPLETE", "segments": [1] * 10, "steps": [1] * 10,
                             "final": {"all_keep": False}}))
    assert "init" in MD.completion_problems(out)


@pytest.mark.parametrize("c", ["Alpha", "Delta"])
def test_a_merged_separate_run_is_a_17th_layer_right_after_its_kept_block(run, c):
    """Whatever the toy chose: with the 26-33 run (1-based) merged, the student runs 17 layers -- teacher 25, then M,
    then 34 -- and the standalone 17-layer model scores what the bypass scored."""
    teacher = _teacher()
    orig, cand, _ = MD.candidates(ADAPTER, teacher, run.segs, run.stats)
    sc = MD.MixScorer(ADAPTER, teacher, run.specs, run.coef)
    MD.write_slot(ADAPTER, teacher, 25, cand[8][c])
    choices = {8: c}
    by = sc.measure(M.skip_set(run.segs, choices, KEPT))
    slots = M.slots(run.segs, choices, KEPT)
    assert slots[14:17] == [24, 25, 33] and len(slots) == 17
    child = keep_blocks(ADAPTER, teacher, slots, seed=0).eval()
    assert len(ADAPTER.blocks(child)) == 17
    sa = MD.MixScorer(ADAPTER, child, run.specs, run.coef).measure()
    assert sa["J"] == pytest.approx(by["J"], abs=1e-12)
    MD.write_slot(ADAPTER, teacher, 25, orig[25])
    assert sc.measure(M.skip_set(run.segs, {}, KEPT))["J"] == run.j_r["J"]          #: restored exactly
