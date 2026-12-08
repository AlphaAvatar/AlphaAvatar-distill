"""v1.1-mix (maintainer 2026-12-08) at $0: the registered segments of R's mapping, the candidates' arithmetic, the rule,
and the pod's selection end to end on a tiny random 36-block Qwen3 at R's mapping (CPU, float64): the real statistics
pass and alignments, Alpha (M-act) and Delta, J and its preferred / dispreferred split from one forward, the J_Keep
re-reading, the per-segment records and a resume from them, and the student rebuilt as a standalone model whose J is
the bypass J; and the consistency bounds registered 2026-12-08 refusing what they must (an invalid reading, a
disagreeing execution, a record whose verdicts do not re-derive). CUDA numerics, the real model's memory and the relay
are the pod's to show."""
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


def _complete_record(run, out: Path) -> dict:
    """A COMPLETE selection record built from the toy run's real readings (every verdict re-derivable)."""
    j_r = run.j_r
    last = run.steps[-1]
    fin = {k: last[k][last["choice"]] for k in M.READING_KEYS}
    inc = M.increments(j_r["J"], run.steps)
    tol = M.consistency()["cross_execution_abs"]
    all_keep = all(c == "Keep" for c in run.choices.values())
    rec = {"status": "COMPLETE", "segments": run.segs, "steps": run.steps,
           "gates": {"repeatability": {"first": j_r, "second": j_r}, "reproduction": {"standalone_R": j_r},
                     "cross_execution": MD.r_gate(j_r["J"], j_r["J"], j_r["J"], tol)},
           "final": {"all_keep": all_keep, "is_R": {"tensor_for_tensor": True}, "J_standalone": fin,
                     "increments": inc, "cross_execution": MD.final_gate(j_r["J"], inc, fin["J"], tol)}}
    p = out / M.ARM / "selection_record.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec))
    if not all_keep:
        (out / M.ARM / "init_record.json").write_text(json.dumps({"status": "COMPLETE"}))
    return rec


def _write(out: Path, rec: dict) -> None:
    (out / M.ARM / "selection_record.json").write_text(json.dumps(rec))


def test_the_completion_check_derives_every_verdict_again(run, tmp_path, monkeypatch):
    out = tmp_path / "out"
    assert MD.completion_problems(out) == {"selection_record": "absent"}
    monkeypatch.setattr(MD, "DMS_J_OF_R", run.j_r["J"])          #: the toy's J(R) stands for the recorded one
    rec = _complete_record(run, out)
    assert MD.completion_problems(out) == {}
    #: a final whose standalone J is off by more than the registered bound, though the record says COMPLETE
    bad = json.loads(json.dumps(rec))
    bad["final"]["J_standalone"]["J"] += 2 * M.consistency()["cross_execution_abs"]
    bad["final"]["J_standalone"]["P"] += 2 * M.consistency()["cross_execution_abs"]
    _write(out, bad)
    probs = MD.completion_problems(out)
    assert any(k.startswith("cross_execution:J(v1.1-mix)") for k in probs) and len(probs) == 2
    #: a standalone R init that disagrees with the bypass
    bad = json.loads(json.dumps(rec))
    bad["gates"]["reproduction"]["standalone_R"] = {**rec["gates"]["reproduction"]["standalone_R"],
                                                    "J": run.j_r["J"] + 1e-4, "P": run.j_r["P"] + 1e-4}
    _write(out, bad)
    assert list(MD.completion_problems(out)) == ["cross_execution:J(R): standalone R init (relay) vs bypass on the teacher"]
    #: a non-finite candidate reading in a decided step, and an absent one
    bad = json.loads(json.dumps(rec))
    bad["steps"][3]["J"]["Delta"] = float("nan")
    del bad["steps"][5]["A"]
    _write(out, bad)
    probs = MD.completion_problems(out)
    assert "reading:segment 3 Delta" in probs and "reading:segment 5 Keep" in probs
    #: the comparisons missing altogether
    bad = json.loads(json.dumps(rec))
    bad["final"]["cross_execution"] = []
    _write(out, bad)
    assert "cross_execution" in MD.completion_problems(out)
    #: not COMPLETE, or the init missing when a merge was chosen, or not R when all kept Keep
    _write(out, {**rec, "status": "REFUSED_CROSS_EXECUTION"})
    assert MD.completion_problems(out) == {"selection_record": "status REFUSED_CROSS_EXECUTION"}
    _write(out, {**rec, "final": {**rec["final"], "all_keep": True, "is_R": {"tensor_for_tensor": False}}})
    assert "is_R" in MD.completion_problems(out)
    (out / M.ARM / "init_record.json").unlink(missing_ok=True)
    _write(out, {**rec, "final": {**rec["final"], "all_keep": False}})
    assert "init" in MD.completion_problems(out)


def test_the_base_gate_and_the_standalone_load_read_the_file_inits_build_writes(tmp_path):
    """Attempt 1 (dms_mix_select_20261208_202744) stopped at the base gate: R's file holds the INNER model's names
    (`inits.build`), the gate compared the causal LM's. The real writer here, then the gate and the standalone load."""
    from safetensors.torch import load_file, save_file
    from stages.depth_margin_selection import inits as I
    teacher = _teacher().to(torch.bfloat16)
    r = tmp_path / "r"
    I.build(ADAPTER, teacher, KEPT, r, seed=0)
    assert not any(k.startswith("model.") or k.startswith("lm_head") for k in load_file(str(r / "model.safetensors")))
    got = MD.base_gate(ADAPTER, teacher, r, KEPT, 0)
    assert got["tensors"] == got["equal_to_teacher_at_mapping"] > 0 and got["tied_head"] is True
    #: one changed tensor, or the other mapping, is refused
    w = load_file(str(r / "model.safetensors"))
    w["layers.3.mlp.down_proj.weight"] = w["layers.3.mlp.down_proj.weight"] + 1
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "config.json").write_text((r / "config.json").read_text())
    save_file(w, str(bad / "model.safetensors"))
    with pytest.raises(M.MixError, match="not the teacher"):
        MD.base_gate(ADAPTER, teacher, bad, KEPT, 0)
    with pytest.raises(M.MixError, match="not the teacher"):
        MD.base_gate(ADAPTER, teacher, r, [k + 1 if k == 33 else k for k in KEPT], 0)
    #: the standalone load of that file is the teacher at R's mapping, with the tied head
    m = MD.load_standalone(ADAPTER, r, "cpu")
    child = keep_blocks(ADAPTER, teacher, KEPT, seed=0)
    sd, want = m.state_dict(), child.state_dict()
    assert set(sd) == set(want) and all(torch.equal(sd[k], want[k]) for k in want)
    assert torch.equal(m.lm_head.weight, m.model.embed_tokens.weight)


@pytest.mark.parametrize("status,marker,rc", [("COMPLETE", "ALL_DONE", 0), ("STOPPED_CROSS_EXECUTION", "RUN_FAILED", 1)])
def test_the_driver_writes_the_wrappers_terminal_marker(tmp_path, monkeypatch, status, marker, rc):
    """The session wrapper (`depth_merge.session`) reads MARKER:ALL_DONE or MARKER:RUN_FAILED and appends RUN_FAILED
    when neither is there: attempt 2 completed and was marked RUN_FAILED for want of ALL_DONE."""
    monkeypatch.setattr(MD, "run", lambda out, work, device, st, run_id: {"status": status})
    st = tmp_path / "status"
    assert MD.main(["--run-id", "t", "--out", str(tmp_path / "o"), "--work", str(tmp_path / "w"), "--status",
                    str(st), "--device", "cpu"]) == rc
    marks = [x.split("MARKER:")[-1] for x in st.read_text().splitlines() if "MARKER:" in x]
    assert marks[-1] == marker and ("ALL_DONE" in marks) == (status == "COMPLETE")


# ---- the consistency bounds (registered 2026-12-08): refusals -----------------------------------------------------

def test_the_bounds_are_registered_and_stay_out_of_the_rule():
    assert M.consistency() == {"cross_execution_abs": 5e-05, "decomposition_rel": 1e-12}
    assert M.tolerance() == 0.0                                   #: the choice is still strict
    d = M.design()
    d["consistency"]["registered_before_any_formal_measurement"] = False
    with pytest.raises(M.MixError, match="not registered"):
        M.consistency(d)


def test_a_reading_must_be_finite_and_split_into_p_minus_q():
    ok = {"J": 0.1, "P": -0.4, "Q": -0.5, "A": 0.9}
    assert M.reading_problems(ok, 1e-12) == []
    for k, v in (("J", float("nan")), ("Q", float("-inf")), ("P", float("inf")), ("A", None), ("J", True)):
        assert M.reading_problems({**ok, k: v}, 1e-12), (k, v)
    assert M.reading_problems({**ok, "J": 0.1 + 1e-9}, 1e-12)       #: a split off by far more than rounding
    assert M.reading_problems({**ok, "J": 0.1 + 1e-17}, 1e-12) == []
    #: +inf J from Q = -inf would win a plain max: the rule refuses it, and a NaN
    for j in ({"Keep": 0.1, "Alpha": float("inf"), "Delta": 0.2}, {"Keep": 0.1, "Alpha": 0.2, "Delta": float("nan")}):
        with pytest.raises(M.MixError, match="not finite"):
            M.decide(j)


class _Faulty(MD.MixScorer):
    """The real scorer, except that its ``at``-th reading is replaced by ``bad`` (applied to the real one)."""

    def __init__(self, *a, at: int, bad, **k):
        super().__init__(*a, **k)
        self.n, self.at, self.bad = 0, at, bad

    def measure(self, skip=frozenset()):
        r = super().measure(skip)
        self.n += 1
        return self.bad(r) if self.n == self.at else r


@pytest.mark.parametrize("what,bad", [
    ("non-finite", lambda r: {**r, "Q": float("-inf"), "J": float("inf")}),       #: would otherwise be the winner
    ("nan", lambda r: {**r, "J": float("nan")}),
    ("split", lambda r: {**r, "J": r["J"] + 1e-9})])
def test_an_invalid_candidate_reading_stops_before_the_segment_is_decided(run, tmp_path, what, bad):
    teacher = _teacher()
    orig, cand, _ = MD.candidates(ADAPTER, teacher, run.segs, run.stats)
    sc = _Faulty(ADAPTER, teacher, run.specs, run.coef, at=2, bad=bad)            #: segment 0's Alpha
    with pytest.raises(MD.Stop) as e:
        MD.select(sc, ADAPTER, teacher, run.segs, KEPT, cand, orig, tmp_path / "o", Status(tmp_path / "s"), 0.0, {},
                  run.j_r["J"])
    assert e.value.status == "STOPPED_INVALID_READING" and e.value.evidence["where"] == "segment 0 Alpha"
    assert not (MD.records(tmp_path / "o") / "steps" / "0.json").exists()           #: nothing decided on it
    assert MD.MixScorer(ADAPTER, teacher, run.specs, run.coef).measure(
        M.skip_set(run.segs, {}, KEPT))["J"] == run.j_r["J"]                         #: the slot was restored first


def test_the_gates_compare_one_student_across_executions():
    tol = M.consistency()["cross_execution_abs"]
    assert all(x["within"] for x in MD.r_gate(0.0943, 0.0943, 0.0943, tol))
    over = MD.r_gate(0.0943, 0.0943 + 2 * tol, 0.0943, tol)
    assert [x["within"] for x in over] == [False, True] and over[0]["abs_diff"] > tol
    assert not MD.r_gate(0.0943, float("nan"), 0.0943, tol)[0]["within"]
    inc = {"last_chosen_J": 0.12, "sum": 0.12 - 0.0943}
    assert all(x["within"] for x in MD.final_gate(0.0943, inc, 0.12 + tol / 2, tol))
    assert [x["within"] for x in MD.final_gate(0.0943, inc, 0.12 + 2 * tol, tol)] == [False, False]


def test_a_final_that_disagrees_is_refused_and_nothing_is_uploaded(run, tmp_path):
    cons = M.consistency()
    inc = M.increments(run.j_r["J"], run.steps)
    last = run.steps[-1]
    fin = {k: last[k][last["choice"]] for k in M.READING_KEYS}
    calls = []

    def upload():
        calls.append(1)
        return {"status": "COMPLETE"}
    rec = {"final": {"all_keep": False}}
    off = {**fin, "J": fin["J"] + 2 * cons["cross_execution_abs"], "P": fin["P"] + 2 * cons["cross_execution_abs"]}
    with pytest.raises(MD.Stop) as e:
        MD.finish(rec, off, run.j_r["J"], inc, cons, tmp_path, Status(tmp_path / "s"), lambda: None, upload)
    assert e.value.status == "REFUSED_CROSS_EXECUTION" and calls == []
    #: run() turns the stop into its record: the evidence kept, never COMPLETE
    got = MD.stopped(rec, e.value, tmp_path, Status(tmp_path / "s"))
    assert got["status"] == "REFUSED_CROSS_EXECUTION" and (MD.records(tmp_path) / "stop.json").is_file()
    assert MD.completion_problems(tmp_path) == {"selection_record": "status REFUSED_CROSS_EXECUTION"}
    with pytest.raises(MD.Stop, match="not finite"):
        MD.finish({"final": {"all_keep": False}}, {**fin, "Q": float("nan")}, run.j_r["J"], inc, cons, tmp_path,
                  Status(tmp_path / "s"), lambda: None, upload)
    assert calls == []
    done = MD.finish({"final": {"all_keep": False}}, fin, run.j_r["J"], inc, cons, tmp_path / "ok",
                     Status(tmp_path / "s"), lambda: None, upload)
    assert done["status"] == "COMPLETE" and calls == [1]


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
