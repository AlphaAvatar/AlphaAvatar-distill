"""The residual search on a tiny random Qwen3 (CPU, float64): the cached window computation equals a full bypass
forward, the windows and their inputs come from the CURRENT student after each removal, the boundary windows, the
scoring mask and the aggregation rule (numerator and denominator summed apart, over every placement), the numerical
refusals, and a search interrupted after a committed round resumes to the same result."""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts"):
    sys.path.insert(0, str(REPO / _p))

from aadistill.initialization.adapters import register_builtin_adapters  # noqa: E402
from aadistill.initialization.specs.arch import get_adapter  # noqa: E402
from aadistill.initialization.statistics import window_residual as WR  # noqa: E402
from aadistill.initialization.statistics.contribution import bypassed_blocks  # noqa: E402
from stages.depth_residual_selection import metric as M  # noqa: E402
from stages.depth_residual_selection import search as S  # noqa: E402
from stages.depth_residual_selection import windows as W  # noqa: E402
from stages.depth_residual_selection.common import DRSError  # noqa: E402
from stages.depth_residual_selection.data import Row  # noqa: E402

register_builtin_adapters()
ADAPTER = get_adapter("qwen3")
#: the commit the preparation branched from: the gradient arm's session commit (depth_margin_selection's code)
BASE = "8d727da9"
N = 6


def _qwen(dtype=torch.float64, tie=False):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(1)
    cfg = Qwen3Config(vocab_size=48, hidden_size=32, intermediate_size=48, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, num_hidden_layers=N, tie_word_embeddings=tie,
                      max_position_embeddings=128, use_cache=False, attn_implementation="sdpa")
    m = Qwen3ForCausalLM(cfg).to(dtype).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _fwd(model, ids):
    return lambda: ADAPTER.final_hidden_states(model, ids)


def _ids(seed=3, n=20):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 48, (1, n), generator=g)


def _block_io(model, kept, ids):
    """Every kept block's input and the last one's output from an INDEPENDENT forward: a copy of the model whose
    module list physically holds only ``kept`` (no hooks of the mechanism under test)."""
    m = copy.deepcopy(model)
    layers = list(m.model.layers)
    ins = {}
    hs = [layers[i].register_forward_pre_hook(
        lambda mod, a, kw, _i=i: ins.__setitem__(_i, a[0] if a else kw["hidden_states"]), with_kwargs=True)
        for i in kept]
    out = {}
    hs.append(layers[kept[-1]].register_forward_hook(lambda mod, a, kw, o: out.__setitem__("o", o), with_kwargs=True))
    ADAPTER.set_blocks(m, [layers[i] for i in kept], update_config=False)
    with torch.no_grad():
        ADAPTER.final_hidden_states(m, ids)
    for h in hs:
        h.remove()
    return ins, out["o"]


# ---- the window rule --------------------------------------------------------------------------------------------

def test_the_window_holds_the_current_neighbours_never_a_removed_block():
    assert W.window_for([1, 4, 7], 4).path == (1, 4, 7)
    assert W.window_for([0, 1, 2, 3], 0).path == (0, 1) and W.kind_of([0, 1, 2, 3], 0) == "first"
    assert W.window_for([0, 1, 2, 3], 3).path == (2, 3) and W.kind_of([0, 1, 2, 3], 3) == "last"
    assert W.window_for([0, 2, 5, 9], 5).after == (9,)
    assert W.window_for([0, 2, 5, 9], 9).after == ()
    with pytest.raises(ValueError):
        WR.Window(candidate=4, path=(1, 4, 7)).check([1, 4, 6, 7])      #: 6 survives between 4 and 7
    with pytest.raises(ValueError):
        WR.Window(candidate=4, path=(1, 4, 7)).check([1, 4])            #: 7 does not survive


# ---- the cached computation equals the real bypass ------------------------------------------------------------

@pytest.mark.parametrize("skip", [set(), {2}, {0, 3}, {5}, {1, 2, 4}])
def test_the_cached_window_equals_a_full_bypass_forward(skip):
    model, ids = _qwen(), _ids()
    surv = [i for i in range(N) if i not in skip]
    with WR.captured_block_io(model, skip) as store:
        _fwd(model, ids)()
    for b in surv:
        w = W.window_for(surv, b)
        cached = WR.window_output_without(_fwd(model, ids), model, skip, w, store)
        full = WR.bypassed_window_output(_fwd(model, ids), model, skip, w)
        assert torch.equal(cached, full), (skip, b)
        #: the reference y is what the window's last block returns in a full forward of the current student
        x, y = WR.window_reference(store, w, surv)
        ins, last = _block_io(model, surv, ids)
        assert torch.equal(x, ins[w.path[0]])
        assert torch.equal(y, ins[surv[surv.index(w.path[-1]) + 1]] if w.path[-1] != surv[-1] else last)
    for blk in model.model.layers:                     #: no hook of a capture or replay outlives it
        assert not blk._forward_hooks and not blk._forward_pre_hooks


def test_the_replay_recomputes_the_successor_s_attention_on_the_changed_input():
    """The successor's output depends on its INPUT at every earlier position (its keys and values are recomputed):
    perturbing the candidate's input at position 0 changes the replayed output at a later position."""
    model, ids = _qwen(), _ids()
    with WR.captured_block_io(model, set()) as store:
        _fwd(model, ids)()
    w = W.window_for(list(range(N)), 2)
    base = WR.replayed_blocks(_fwd(model, ids), model, set(), w.after, store["in"][2])
    h = store["in"][2].clone()
    h[0, 0] += 1.0
    moved = WR.replayed_blocks(_fwd(model, ids), model, set(), w.after, h)
    assert not torch.equal(base[0, 5], moved[0, 5])


def test_boundary_windows_compare_two_blocks():
    model, ids = _qwen(), _ids()
    surv = list(range(N))
    ins, last = _block_io(model, surv, ids)
    with WR.captured_block_io(model, set()) as store:
        _fwd(model, ids)()
    #: first: x = the embedding output, y = C(B(x)) = block 1's output, y_-B = C(x)
    w = W.window_for(surv, 0)
    x, y = WR.window_reference(store, w, surv)
    assert torch.equal(x, ins[0]) and torch.equal(y, ins[2])
    alone = _block_io(model, [1], ids)                 #: block 1 run directly on the embedding output
    assert torch.equal(WR.window_output_without(_fwd(model, ids), model, set(), w, store), alone[1])
    #: last: x = A's input, y = B(A(x)) = the last block's output, y_-B = A(x) = B's input
    w = W.window_for(surv, N - 1)
    x, y = WR.window_reference(store, w, surv)
    assert torch.equal(x, ins[N - 2]) and torch.equal(y, last)
    assert torch.equal(WR.window_output_without(_fwd(model, ids), model, set(), w, store), ins[N - 1])


# ---- the mask and the aggregation ------------------------------------------------------------------------------

def test_masked_sums_are_float64_sums_over_the_positions_only():
    g = torch.Generator().manual_seed(5)
    x, y, a = (torch.randn(1, 10, 6, generator=g, dtype=torch.float32) for _ in range(3))
    groups = {7: torch.tensor([1, 4, 5]), 9: torch.tensor([0])}
    got = WR.masked_sums(x, y, a, groups)
    for key, idx in groups.items():
        X, Y, A = (t[0, idx].double() for t in (x, y, a))
        want = ((A - Y).pow(2).sum(), (Y - X).pow(2).sum(), (A - X).pow(2).sum(), ((A - X) * (Y - X)).sum())
        assert all(math.isclose(gv, float(wv), rel_tol=1e-12) for gv, wv in zip(got[key], want))
        num, den, alt, dot = got[key]
        assert math.isclose(num, alt + den - 2 * dot, rel_tol=1e-9)


def _rows():
    """Two rows; turn 0 appears in BOTH (a fragment and its restart), turns 1 and 2 once each."""
    r0 = Row(ids=_ids(3, 20)[0].tolist(), positions={1: [2, 3, 4], 0: [12, 13, 18]})
    r1 = Row(ids=_ids(4, 16)[0].tolist(), positions={0: [3, 4, 5, 9, 10], 2: [14]})
    return [r0, r1]


def _scorer(model, rows=None):
    rows = rows or _rows()
    m = {}
    for r in rows:
        for i, p in r.positions.items():
            m[i] = m.get(i, 0) + len(p)
    w = {0: 0.5, 1: 0.3, 2: 0.2}
    return M.ResidualScorer(ADAPTER, model, rows, w, m, device="cpu", domains={0: "a", 1: "b", 2: "a"},
                            teacher_sha256="t")


def _brute_E(model, rows, skip, b, w):
    """E(b) from full forwards only: x and y from a physically pruned copy, y_-B from a bypass forward."""
    surv = [i for i in range(N) if i not in skip]
    win = W.window_for(surv, b)
    num, den = {}, {}
    for r in rows:
        ids = torch.tensor([r.ids])
        ins, last = _block_io(model, surv, ids)
        x = ins[win.path[0]][0].double()
        k = surv.index(win.path[-1])
        y = (ins[surv[k + 1]] if k + 1 < len(surv) else last)[0].double()
        ya = WR.bypassed_window_output(_fwd(model, ids), model, skip, win)[0].double()
        for i, pos in r.positions.items():
            for p in pos:
                num[i] = num.get(i, 0.0) + float((ya[p] - y[p]).pow(2).sum())
                den[i] = den.get(i, 0.0) + float((y[p] - x[p]).pow(2).sum())
    return sum(w[i] * num[i] / (den[i] + M.EPS) for i in num)


@pytest.mark.parametrize("skip", [set(), {3}, {0, 5}])
def test_the_score_is_the_weighted_ratio_of_sums_over_every_placement(skip):
    model = _qwen()
    sc = _scorer(model)
    surv = [i for i in range(N) if i not in skip]
    got = sc.round_scores(skip, surv)
    for k, b in enumerate(surv):
        assert math.isclose(got[k], _brute_E(model, sc.rows, skip, b, {0: 0.5, 1: 0.3, 2: 0.2}), rel_tol=1e-10)
    rec = sc.last
    assert rec["student"]["kept"] == surv
    assert [c["candidate"] for c in rec["candidates"]] == surv
    assert rec["candidates"][0]["window"]["kind"] == "first" and rec["candidates"][-1]["window"]["kind"] == "last"
    #: NOT a mean of per-token ratios, NOT the hidden-state energy
    s = sc.last_sums
    per_turn = s[..., 0] / (s[..., 1] + M.EPS)
    assert torch.allclose(torch.tensor(got, dtype=torch.float64), (sc.w * per_turn).sum(-1), rtol=0, atol=0)


def test_the_mask_restricts_statistics_but_not_the_context():
    """Removing a scored position from the mask changes the sums; changing a token OUTSIDE the mask (earlier in the
    row) changes them too -- the forward runs over the whole row."""
    model = _qwen()
    rows = _rows()
    base = _scorer(model, rows).round_scores(set(), [2])[0]
    r = copy.deepcopy(rows)
    r[0].ids[0] = (r[0].ids[0] + 1) % 48                #: position 0 is in no turn's mask
    assert _scorer(model, r).round_scores(set(), [2])[0] != base
    r = copy.deepcopy(rows)
    r[0].positions[0] = [12, 13]
    assert _scorer(model, r).round_scores(set(), [2])[0] != base


def test_the_numerical_rules_refuse_instead_of_guessing():
    sc = _scorer(_qwen())
    good = torch.ones(2, 3, 4, dtype=torch.float64)
    good[..., 3] = 0.5                                  #: num = alt + den - 2 dot
    bad = good.clone()
    bad[1, 2, 0] = float("nan")
    with pytest.raises(DRSError, match="non_finite"):
        sc.scores_from(bad, set(), [0, 1])
    low = good.clone()
    low[0, 1, 1] = 1e-9                                 #: below 1e-6 per scored position
    with pytest.raises(DRSError, match="zero_reference_energy"):
        sc.scores_from(low, set(), [0, 1])
    scores, rec = sc.scores_from(good, set(), [0, 1])
    assert scores[0] == scores[1] and rec["tied_at_minimum"] == [0, 1]


# ---- the search and its resume -----------------------------------------------------------------------------------

def _search(tmp, stop_after=None):
    model = _qwen()
    sc = _scorer(model)
    ident = S.identity({"test": 1})

    def stop(rec):
        if stop_after is not None and rec["round"] == stop_after:
            raise KeyboardInterrupt
    try:
        return S.run(sc, tmp / "journal.json", ident, keep=3, on_round=stop)
    except KeyboardInterrupt:
        return None


def _strip(doc):
    return [{k: v for k, v in r.items() if k not in ("utc", "seconds")} | {"extra": {
        k: v for k, v in r["extra"].items() if k != "sums_seconds"}} for r in doc["rounds"]]


def test_each_round_scores_the_student_it_holds(tmp_path):
    res = _search(tmp_path)
    doc = json.loads((tmp_path / "journal.json").read_text())
    assert len(doc["rounds"]) == N - 3 and res["kept"] == sorted(set(range(N)) - set(res["removal_order"]))
    for r in doc["rounds"]:
        rec, ex = r["record"], r["extra"]
        surv = [i for i in range(N) if i not in rec["removed_before"]]
        assert ex["student"]["kept"] == surv and [t["candidate"] for t in rec["table"]] == surv
        assert [c["window"]["path"] for c in ex["candidates"]] == [list(W.window_for(surv, b).path) for b in surv]
        assert [t["score"] for t in rec["table"]] == [c["E"] for c in ex["candidates"]]
        assert ex["kept_after"] == [i for i in surv if i != rec["chosen"]]
        #: the recorded sums are this round's: re-scoring the round from scratch gives the same table
    model = _qwen()
    sc = _scorer(model)
    last = doc["rounds"][-1]["record"]
    again = sc.round_scores(frozenset(last["removed_before"]), [t["candidate"] for t in last["table"]])
    assert again == [t["score"] for t in last["table"]]


def test_an_interrupted_search_resumes_to_the_uninterrupted_result(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    full = _search(a)
    assert _search(b, stop_after=1) is None
    assert len(json.loads((b / "journal.json").read_text())["rounds"]) == 2
    resumed = _search(b)
    assert resumed["removal_order"] == full["removal_order"] and resumed["kept"] == full["kept"]
    assert resumed["rounds_resumed"] == 2 and resumed["resume_anchor"]["abs_diff"] == 0.0
    ja, jb = (json.loads((d / "journal.json").read_text()) for d in (a, b))
    assert _strip(ja) == _strip(jb)
    for r in ja["rounds"]:
        assert (a / r["sums"]["path"]).read_bytes() == (b / r["sums"]["path"]).read_bytes() or torch.equal(
            torch.load(a / r["sums"]["path"])["sums"], torch.load(b / r["sums"]["path"])["sums"])


def test_a_journal_of_another_identity_or_with_altered_sums_is_refused(tmp_path):
    _search(tmp_path, stop_after=0)
    with pytest.raises(DRSError, match="another search identity"):
        S.run(_scorer(_qwen()), tmp_path / "journal.json", S.identity({"test": 2}), keep=3)
    p = tmp_path / "sums" / "round_00.pt"
    p.write_bytes(p.read_bytes() + b"x")
    with pytest.raises(DRSError, match="sums file"):
        _search(tmp_path)


# ---- the session driver (CPU rehearsal: a tiny teacher, the relay stubbed at its boundary) ------------------------

@pytest.fixture
def rehearsal(tmp_path, monkeypatch):
    """The driver's `run` on a tiny model: the calibration stream, the teacher loader and the relay calls are replaced
    at their boundaries; the search, the preflight, the journal, the init build and its record are the real code."""
    from stages.depth_residual_selection import data as DA
    from stages.depth_residual_selection import driver as DR
    from stages.depth_residual_selection import inits as I
    from stages.depth_residual_selection import teacher as T
    import stages.depth_residual_selection.common as C
    d = json.loads(C.DESIGN.read_text())
    d["selection"]["keep"] = 3
    monkeypatch.setattr(DR, "design", lambda: d)
    monkeypatch.setattr(I, "design", lambda: d)
    rows = _rows()
    m = {0: 8, 1: 3, 2: 1}
    monkeypatch.setattr(DA, "load", lambda **k: ([{"item_id": f"t{i}", "domain": "a"} for i in range(3)], rows,
                                                  {0: 0.5, 1: 0.3, 2: 0.2}, m,
                                                  {"packing": {"packing_identity": "p"}, "weights_sha256": "w",
                                                   "scored_positions": 12, "positions_rule": "r"}))
    model = _qwen(torch.float32, tie=True)              #: tied like the teacher (Qwen3-4B)
    trec = {"root_teacher_id": d["teacher"]["root_teacher_id"], "root_teacher_sha256": d["teacher"]["root_teacher_sha256"],
            "files_sha256": {}, "loaded": {"attention": "sdpa"}}
    monkeypatch.setattr(T, "load", lambda device, path=None: (model, trec))
    calls = {"put": 0, "hand_off": 0}

    def put(rec, ckpt, work, run_id):
        calls["put"] += 1
        return {"verified": True, "files_sha256": {f"init/{n}": x for n, x in rec["checkpoint"]["files_sha256"].items()}}

    def hand_off(rec, work, run_id):
        calls["hand_off"] += 1
        return {"verified": True}
    monkeypatch.setattr(I, "put", put)
    monkeypatch.setattr(I, "hand_off", hand_off)
    monkeypatch.setattr(DR, "margin_diagnostic", lambda *a, **k: {"skipped": "rehearsal"})
    return DR, I, calls, tmp_path


def test_the_driver_selects_builds_and_resumes(rehearsal):
    DR, I, calls, tmp = rehearsal
    out, work = tmp / "out", tmp / "work"
    st = DR.Status(tmp / "status.txt")
    rep = DR.run(out, work, "cpu", st, "rehearsal")
    assert rep["status"] == "COMPLETE" and len(rep["search"]["kept"]) == 3
    pf = json.loads((out / "preflight.json").read_text())
    assert pf["ok"] and all(c["bitwise_equal"] for c in pf["cases"])
    rec = json.loads((out / "inits" / "init_record_depth_residual.json").read_text())
    assert rec["status"] == "COMPLETE" and rec["checkpoint"]["kept"] == rep["search"]["kept"]
    assert rec["checkpoint"]["tensor_sha256"] and calls == {"put": 1, "hand_off": 1}
    marks = (tmp / "status.txt").read_text()
    assert "PREFLIGHT_OK" in marks and "INIT_BUILT_depth_residual" in marks
    #: a takeover with everything secured: the journal replays, the COMPLETE init is reused, nothing is rebuilt
    again = DR.run(out, work, "cpu", st, "rehearsal2")
    assert again["search"]["removal_order"] == rep["search"]["removal_order"]
    assert again["search"]["rounds_resumed"] == 3 and again["init"]["reused"] and calls["put"] == 1


def test_a_takeover_after_the_build_reuses_the_descriptor(rehearsal, monkeypatch):
    DR, I, calls, tmp = rehearsal
    out, work = tmp / "out", tmp / "work"

    def lost(*a, **k):
        raise RuntimeError("pod lost during the upload")
    monkeypatch.setattr(I, "put", lost)
    with pytest.raises(RuntimeError):
        DR.run(out, work, "cpu", DR.Status(tmp / "s.txt"), "a1")
    rec = json.loads((out / "inits" / "init_record_depth_residual.json").read_text())
    assert rec["status"] == "BUILT"
    #: the next attempt on a NEW pod (no local weights): the relay already holds the upload -> recovered, not resent
    import shutil
    shutil.rmtree(work)
    monkeypatch.setattr(I, "relay_holds", lambda rec, **k: {"verified": True, "files_sha256": {
        f"init/{n}": x for n, x in rec["checkpoint"]["files_sha256"].items()}, "recovered": True})
    rep = DR.run(out, work, "cpu", DR.Status(tmp / "s.txt"), "a2")
    assert rep["status"] == "COMPLETE" and calls["put"] == 0
    assert "INIT_RECOVERED_ON_RELAY_depth_residual" in (tmp / "s.txt").read_text()


def test_restore_copies_the_journal_its_sums_and_the_init_record(tmp_path):
    from stages.depth_residual_selection import driver as DR
    src = tmp_path / "secured" / "out"
    for p in ("journals/journal_residual.json", "journals/sums/round_00.pt", "inits/init_record_depth_residual.json",
              "report.json"):
        (src / p).parent.mkdir(parents=True, exist_ok=True)
        (src / p).write_text(p)
    out = tmp_path / "out"
    got = DR.restore(src, out)
    assert sorted(got) == ["inits/init_record_depth_residual.json", "journals/journal_residual.json",
                           "journals/sums/round_00.pt"]
    (out / "journals/journal_residual.json").write_text("newer")
    DR.restore(src, out)                                 #: never over a file
    assert (out / "journals/journal_residual.json").read_text() == "newer"


# ---- the registration leaves the existing experiments as they were ------------------------------------------------

def test_registering_the_arm_changes_no_existing_arm():
    import subprocess
    from stages.depth_merge import common as DC
    from stages.depth_merge import train_driver as TD
    base = subprocess.run(["git", "show", f"{BASE}:scripts/stages/stage-1/depth_merge/common.py"], cwd=REPO,
                          capture_output=True, text=True)
    if base.returncode != 0:
        pytest.skip("no git history to compare against")
    ns: dict = {}
    exec(compile(base.stdout.replace("REPO = Path(__file__).resolve().parents[4]", f"REPO = Path({str(REPO)!r})"),
                 "base_common", "exec"), ns)
    #: the base's arms are unchanged (a later experiment may register further arms beside them)
    assert {a: DC.ARMS.get(a) for a in ns["ARMS"]} == ns["ARMS"] and "depth_residual" not in ns["ARMS"]
    assert DC.ARMS["depth_residual"][0] == "DRS"
    for arm in ns["ARMS"]:
        assert not DC.is_residual_selection(arm)
    L, kind = TD.launcher_of("depth_margin_grad")
    assert L.__name__ == "stages.depth_margin_selection.launch" and kind == "dms_train"
    L, kind = TD.launcher_of("depth_residual")
    assert L.__name__ == "stages.depth_residual_selection.launch" and kind == "drs_train"


def test_the_margin_experiment_s_identity_and_plans_are_unchanged():
    import subprocess
    from stages.depth_margin_selection import launch as DL
    for p in ("configs/stages/stage-1/depth_margin_selection/design.json",
              "configs/stages/stage-1/depth_margin_selection/training_design.json",
              "logs/stages/stage-1/depth_margin_selection/plans/training_plan_depth_margin_grad.json",
              "logs/stages/stage-1/depth_margin_selection/plans/training_plan_depth_margin_real.json"):
        r = subprocess.run(["git", "diff", "--quiet", BASE, "--", p], cwd=REPO)
        assert r.returncode == 0, f"{p} changed"
    assert DL.STUDY.identity_files == ("configs/stages/stage-1/depth_margin_selection/design.json",
                                       "configs/stages/stage-1/depth_margin_selection/training_design.json")
    from stages.depth_margin_selection import plan as DP
    for arm in ("depth_margin_grad", "depth_margin_real"):
        doc = DP.derive(arm, REPO / f"logs/stages/stage-1/depth_margin_selection/inits/{arm}/init_record.json")
        from stages.depth_merge import plan as PL
        assert PL.render(doc) == (REPO / f"logs/stages/stage-1/depth_margin_selection/plans/training_plan_{arm}.json"
                                  ).read_text()


def test_the_training_design_and_the_template_are_the_generated_ones():
    from stages.depth_residual_selection import plan as P
    from stages.depth_residual_selection import training_design as TDS
    assert TDS.OUT.read_text() == TDS.render()
    assert P.TEMPLATE.read_text() == json.dumps(P.template(), indent=1) + "\n"
    t = json.loads(P.TEMPLATE.read_text())
    assert t["units"][0]["config"]["lineage"]["initialization"]["model_safetensors_sha256"] == P.PENDING
    assert t["units"][0]["template_check"]["outside_declared"] == []


def test_reuse_only_a_tensor_identical_init():
    from stages.depth_residual_selection import reuse as RU
    d = json.loads((REPO / "configs/stages/stage-1/depth_residual_selection/design.json").read_text())
    dig = json.loads(RU.D_DIGESTS.read_text())["tensors"]
    rec = {"checkpoint": {"kept": d["arms"]["D"]["kept"], "tensor_sha256": dict(dig),
                          "files_sha256": {"model.safetensors": "x"}}}
    assert RU.match(rec)["reuse"] == "D"
    rec["checkpoint"]["tensor_sha256"]["model.norm.weight"] = "0" * 64
    m = RU.match(rec)
    assert m["reuse"] is None and m["kept_equal_identity_unproven"] == ["D"]
    g = json.loads((REPO / d["arms"]["depth_margin_grad"]["init_record"]).read_text())
    rec = {"checkpoint": {"kept": g["checkpoint"]["kept"], "files_sha256": g["checkpoint"]["files_sha256"]}}
    assert RU.match(rec)["reuse"] == "depth_margin_grad"
    rec = {"checkpoint": {"kept": list(range(16)), "files_sha256": {"model.safetensors": "y"}}}
    assert RU.match(rec)["reuse"] is None and RU.match(rec)["kept_equal_identity_unproven"] == []


# ---- this round's repairs: the aggregation order, the refusal record, the preflight record, no stale state --------

def test_the_order_is_per_turn_ratio_then_weights_never_pooled():
    model = _qwen()
    sc = _scorer(model)
    E = sc.round_scores(set(), [2])[0]
    s = sc.last_sums[0]
    num, den = s[:, 0], s[:, 1]
    assert E == float((sc.w * (num / (den + M.EPS))).sum())          #: implemented order, exactly
    assert not math.isclose(E, float((sc.w * num).sum() / (sc.w * den).sum()), rel_tol=1e-6)
    assert not math.isclose(E, float(num.sum() / den.sum()), rel_tol=1e-6)
    #: turn 0 appears in two rows: its N and D are the sums over both placements, one ratio for the turn
    parts = []
    for r in _rows():
        ids = torch.tensor([r.ids])
        got = WR.row_window_sums(_fwd(model, ids), model, set(), [W.window_for(list(range(N)), 2)],
                                 {i: torch.tensor(p) for i, p in r.positions.items()})[2]
        parts.append(torch.tensor(got[0], dtype=torch.float64))
    assert torch.allclose(parts[0] + parts[1], sc.last_sums[0, sc.col[0]], rtol=1e-12, atol=0)


def test_a_refusal_keeps_what_the_reviewer_needs():
    sc = _scorer(_qwen())
    sc.item_ids = {0: "t0", 1: "t1", 2: "t2"}
    s = torch.ones(2, 3, 4, dtype=torch.float64)
    s[..., 3] = 0.5
    s[1, 2, 1] = 1e-9
    with pytest.raises(M.NumericalRefusal) as e:
        sc.scores_from(s, {4}, [0, 1])
    r = e.value.record
    assert (r["rule"], r["candidate"], r["turn_id"], r["scored_positions"]) == ("zero_reference_energy", 1, "t2", 1)
    assert r["denominator"] == 1e-9 and r["numerator"] == 1.0 and r["forward_dtype"] == "float64"
    assert r["student"]["removed"] == [4] and "no skip" in r["action"]


def test_the_driver_saves_a_refusal_and_stops(rehearsal, monkeypatch):
    DR, I, calls, tmp = rehearsal
    from stages.depth_residual_selection import metric as MM
    monkeypatch.setattr(MM, "ZERO_REF_PER_POSITION", 1e30)          #: every turn falls below: the first round refuses
    with pytest.raises(MM.NumericalRefusal):
        DR.run(tmp / "out", tmp / "work", "cpu", DR.Status(tmp / "s.txt"), "r1")
    ref = json.loads((tmp / "out" / "refusal.json").read_text())
    assert ref["rule"] == "zero_reference_energy" and ref["rounds_committed"] == 0
    assert ref["execution"]["forward_dtype"] == "float32" and ref["window"]["path"]
    assert "NUMERICAL_REFUSAL" in (tmp / "s.txt").read_text()
    assert not (tmp / "out" / "inits").exists() and calls["put"] == 0


@pytest.mark.parametrize("delta,reading", [(1.0, "implementation_suspect"), ("eps", "floating_point_rounding_scale")])
def test_a_preflight_mismatch_is_recorded_read_and_refused(rehearsal, monkeypatch, delta, reading):
    DR, I, calls, tmp = rehearsal
    from aadistill.initialization.statistics import window_residual as WRm
    real = WRm.window_output_without

    def shifted(*a, **k):
        out = real(*a, **k).clone()
        out[0, 3, 0] = out[0, 3, 0] + (out[0, 3, 0].abs() * torch.finfo(out.dtype).eps if delta == "eps" else delta)
        return out
    monkeypatch.setattr(WRm, "window_output_without", shifted)
    with pytest.raises(DRSError, match="not bitwise"):
        DR.run(tmp / "out", tmp / "work", "cpu", DR.Status(tmp / "s.txt"), "p1")
    pf = json.loads((tmp / "out" / "preflight.json").read_text())
    assert pf["ok"] is False and pf["standard"].startswith("bitwise") and pf["execution"]["forward_dtype"] == "float32"
    diff = pf["cases"][0]["difference"]
    assert diff["reading"] == reading and diff["elements_differing"] == 1
    assert "PREFLIGHT_MISMATCH" in (tmp / "s.txt").read_text() and not (tmp / "out" / "journals").exists()


def test_no_state_of_an_earlier_student_is_reused():
    """Scoring a round after another round on the same scorer equals scoring it on a fresh scorer: every round
    captures its own student's activations; the replay keeps no keys or values (use_cache is False)."""
    model = _qwen()
    sc = _scorer(model)
    assert model.config.use_cache is False
    sc.round_scores(set(), [1, 2, 3])
    after = sc.round_scores({2}, [1, 3, 4])
    fresh = _scorer(_qwen()).round_scores({2}, [1, 3, 4])
    assert after == fresh
    #: and differs from what the teacher's (stale) activations would give for the same windows
    stale = _scorer(model).round_scores(set(), [1, 3, 4])
    assert after != stale


def test_a_change_of_one_compute_condition_refuses_the_old_journal(tmp_path):
    """The search identity binds the execution conditions that can change the numbers: a journal written under one
    value of a single condition (here TF32 for cuDNN, then cuDNN's deterministic flag) is refused under another;
    nothing else in the identity differs."""
    from stages.depth_residual_selection import driver as DR
    d = json.loads((REPO / "configs/stages/stage-1/depth_residual_selection/design.json").read_text())
    summary = {"packing": {"packing_identity": "p"}, "weights_sha256": "w", "scored_positions": 1, "positions_rule": "r"}
    teacher = {"root_teacher_id": "t", "root_teacher_sha256": "s", "files_sha256": {}, "loaded": {"attention": "sdpa"}}
    ident = S.identity(DR.identity_terms(summary, teacher, "cpu", d))
    assert {"tf32_cudnn", "float32_matmul_precision", "sdpa", "cuda", "cudnn", "deterministic_algorithms",
            "cudnn_deterministic", "gpu"} <= set(ident["execution"])
    assert not {"pod", "pod_id", "utc", "device"} & set(ident["execution"])
    sc = _scorer(_qwen())
    with pytest.raises(KeyboardInterrupt):
        S.run(sc, tmp_path / "journal.json", ident, keep=3,
              on_round=lambda r: (_ for _ in ()).throw(KeyboardInterrupt()))
    import torch.backends.cudnn as cudnn
    saved_tf32, saved_det = cudnn.allow_tf32, cudnn.deterministic
    try:
        cudnn.allow_tf32 = not saved_tf32
        other = S.identity(DR.identity_terms(summary, teacher, "cpu", d))
        assert {k for k in ident["execution"] if ident["execution"][k] != other["execution"][k]} == {"tf32_cudnn"}
        with pytest.raises(DRSError, match="another search identity"):
            S.run(sc, tmp_path / "journal.json", other, keep=3)
        cudnn.allow_tf32 = saved_tf32
        cudnn.deterministic = not saved_det
        other = S.identity(DR.identity_terms(summary, teacher, "cpu", d))
        assert {k for k in ident["execution"] if ident["execution"][k] != other["execution"][k]} == \
            {"cudnn_deterministic"}
        with pytest.raises(DRSError, match="another search identity"):
            S.run(sc, tmp_path / "journal.json", other, keep=3)
    finally:
        cudnn.allow_tf32, cudnn.deterministic = saved_tf32, saved_det
    #: the unchanged identity resumes
    assert S.run(sc, tmp_path / "journal.json", ident, keep=3)["rounds_resumed"] == 1


# ---- reuse of a tensor-identical initialization's completed training and evaluation ------------------------------

def _d_identical_record(tmp_path):
    from stages.depth_residual_selection import reuse as RU
    d = json.loads((REPO / "configs/stages/stage-1/depth_residual_selection/design.json").read_text())
    rec = {"checkpoint": {"kept": d["arms"]["D"]["kept"], "tensor_sha256": json.loads(RU.D_DIGESTS.read_text())["tensors"],
                          "files_sha256": {"model.safetensors": d["arms"]["D"]["init_sha256"]}}}
    p = tmp_path / "init_record.json"
    p.write_text(json.dumps(rec))
    return p


def test_a_reuse_record_binds_the_source_s_training_and_evaluation(tmp_path):
    from stages.depth_residual_selection import reuse as RU
    doc = RU.record(_d_identical_record(tmp_path))
    assert doc["reuses"] == "D" and doc["statement"].startswith("E reuses D") and doc["seed"] == 20260726
    assert doc["checkpoint"]["final_sha256"].startswith("5635c33e")
    assert set(doc["evidence"]) == {"final.json", "evaluation_thinking/formal_report.json",
                                    "evaluation_non_thinking/formal_report.json"}
    assert doc["training_protocol"]["plan"].endswith("training_plan_depth_only.json")
    assert RU.record_problems(doc) == []
    bad = json.loads(json.dumps(doc))
    bad["evidence"]["final.json"]["sha256"] = "0" * 64
    assert any("final.json" in b for b in RU.record_problems(bad))
    #: an init that is not identical has no reuse record
    rec = json.loads((tmp_path / "init_record.json").read_text())
    rec["checkpoint"]["tensor_sha256"]["model.norm.weight"] = "1" * 64
    (tmp_path / "other.json").write_text(json.dumps(rec))
    assert RU.record(tmp_path / "other.json") is None


def test_the_analysis_reads_a_reused_condition_as_e_and_never_as_an_independent_run(tmp_path, monkeypatch):
    """No depth_residual unit exists: with a verified reuse record, E's sets are D's (read from D's evidence), the
    E - D comparison is reported as identical by reuse, and the other two are computed; a record that does not hold
    refuses."""
    from stages.depth_merge import analysis as DA
    from stages.depth_residual_selection import analysis as AN
    from stages.depth_residual_selection import reuse as RU
    from stages.teacher_parent_initialization import analysis as TA
    items = [f"i{k}" for k in range(8)]
    monkeypatch.setattr(TA, "registered_items", lambda d: items)
    monkeypatch.setattr(TA, "independence_groups", lambda p, d: {i: [i] for i in items})
    monkeypatch.setattr(DA, "unit_sets_complete", lambda out, arm, seed: {})
    monkeypatch.setattr(DA, "control_problems", lambda c, u: [])
    reads = []
    sets = {"depth_only": [1, 1, 0, 0, 1, 0, 1, 0], "depth_margin_grad": [0, 1, 0, 0, 1, 0, 0, 0],
            "depth_margin_real": [1, 1, 1, 0, 1, 0, 1, 1]}

    def read_arm(out, arm, seeds, primary, tmp):
        reads.append((str(out), arm))
        y = {i: v for i, v in zip(items, sets[arm])}
        return {"H-T": {20260726: y}, "H-N": {20260726: y}}, {f"{arm}": "dig"}, {}
    monkeypatch.setattr(DA, "read_arm", read_arm)
    outs = {"D": tmp_path / "d", "G": tmp_path / "g", "R": tmp_path / "r"}
    doc = RU.record(_d_identical_record(tmp_path))
    res = AN.run(outs, reuse=doc)
    assert ("%s" % (tmp_path / "d"), "depth_only") in reads and not any(a == "depth_residual" for _, a in reads)
    m = res["modes"]["H-T"]
    assert m["accuracy_pct"]["E"] == m["accuracy_pct"]["D"] and m["E-D"]["status"] == "identical_by_reuse"
    assert "estimate_pp" in m["E-G"] and "estimate_pp" in m["E-R"] and res["reuse"]["E_reuses"] == "D"
    bad = json.loads(json.dumps(doc))
    bad["seed"] = 1
    with pytest.raises(DRSError, match="reuse record does not hold"):
        AN.run(outs, reuse=bad)
