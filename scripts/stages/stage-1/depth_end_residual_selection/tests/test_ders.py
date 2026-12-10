"""The end-residual search on a tiny random Qwen3 (CPU, float64): the score equals a brute force from physically
pruned models (the end of the stack before the final norm, every later block re-run, every placement of a turn, the
frozen weights, nothing normalised); every round's reference is the CURRENT student; the numerical and input refusals;
a search interrupted after a committed round resumes to the same state; the session driver end to end on a tiny model;
reuse only of a tensor-identical init under the same protocol; the analysis of five conditions; and the registration
leaves every existing experiment's design, identity and records as they were."""
from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from aadistill.initialization.adapters import register_builtin_adapters  # noqa: E402
from aadistill.initialization.specs.arch import get_adapter  # noqa: E402
from aadistill.initialization.statistics import end_residual as ER  # noqa: E402
from stages.depth_end_residual_selection import metric as M  # noqa: E402
from stages.depth_end_residual_selection import search as S  # noqa: E402
from stages.depth_end_residual_selection.common import DERSError  # noqa: E402
from stages.depth_residual_selection.data import Row  # noqa: E402

register_builtin_adapters()
ADAPTER = get_adapter("qwen3")
#: the commit this preparation starts from: depth_residual_selection's completion (every earlier experiment closed)
BASE = "f8fee05e"
N = 6
W = {0: 0.5, 1: 0.3, 2: 0.2}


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


def _ids(seed=3, n=20):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 48, (1, n), generator=g)


def _end(model, kept, ids):
    """The end of the stack BEFORE the final norm of a copy whose module list physically holds only ``kept`` (an
    independent forward: no hook or replay of the mechanism under test)."""
    m = copy.deepcopy(model)
    layers = list(m.model.layers)
    got = {}
    h = layers[kept[-1]].register_forward_hook(
        lambda mod, a, kw, o: got.__setitem__("o", o[0] if isinstance(o, tuple) else o), with_kwargs=True)
    ADAPTER.set_blocks(m, [layers[i] for i in kept], update_config=False)
    with torch.no_grad():
        ADAPTER.final_hidden_states(m, ids)
    h.remove()
    return got["o"][0].double()


def _rows():
    """Two rows; turn 0 appears in BOTH (a fragment and its restart), turns 1 and 2 once each."""
    r0 = Row(ids=_ids(3, 20)[0].tolist(), positions={1: [2, 3, 4], 0: [12, 13, 18]})
    r1 = Row(ids=_ids(4, 16)[0].tolist(), positions={0: [3, 4, 5, 9, 10], 2: [14]})
    return [r0, r1]


def _m(rows):
    m = {}
    for r in rows:
        for i, p in r.positions.items():
            m[i] = m.get(i, 0) + len(p)
    return m


def _scorer(model, rows=None):
    rows = rows or _rows()
    return M.EndResidualScorer(ADAPTER, model, rows, dict(W), _m(rows), device="cpu",
                               domains={0: "a", 1: "b", 2: "a"}, teacher_sha256="t")


def _brute_E(model, rows, skip, b, w):
    """E(b) from independent forwards only: H_end of the current student S and of S without b, each from a physically
    pruned copy; every placement of a turn summed; then the weights."""
    surv = [i for i in range(N) if i not in skip]
    num = {}
    for r in rows:
        ids = torch.tensor([r.ids])
        y = _end(model, surv, ids)
        a = _end(model, [i for i in surv if i != b], ids)
        for i, pos in r.positions.items():
            for p in pos:
                num[i] = num.get(i, 0.0) + float((a[p] - y[p]).pow(2).sum())
    return sum(w[i] * num[i] for i in num)


# ---- the score ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("skip", [set(), {3}, {0, 5}, {5}])
def test_the_score_is_the_weighted_sum_of_end_errors_over_every_placement(skip):
    model = _qwen()
    sc = _scorer(model)
    surv = [i for i in range(N) if i not in skip]
    got = sc.round_scores(skip, surv)
    for k, b in enumerate(surv):
        assert math.isclose(got[k], _brute_E(model, sc.rows, skip, b, W), rel_tol=1e-10), (skip, b)
    rec = sc.last
    assert rec["student"]["kept"] == surv and [c["candidate"] for c in rec["candidates"]] == surv
    assert rec["candidates"][0]["readout"]["kind"] == "first" and rec["candidates"][-1]["readout"]["kind"] == "last"
    assert rec["candidates"][0]["readout"]["rerun"] == surv[1:] and rec["candidates"][-1]["readout"]["rerun"] == []


def test_the_order_is_per_turn_sums_then_weights_and_nothing_is_normalised():
    model = _qwen()
    sc = _scorer(model)
    E = sc.round_scores(set(), [2])[0]
    s = sc.last_sums[0]
    num, ref = s[:, M.J["num"]], s[:, M.J["ref"]]
    assert E == float((sc.w * num).sum())                          #: implemented order, exactly
    assert not math.isclose(E, float((sc.w * num / ref).sum()), rel_tol=1e-6)        #: no energy normalisation
    assert not math.isclose(E, float((sc.w * num / sc.m).sum()), rel_tol=1e-6)       #: no token mean
    #: turn 0 appears in two rows: its N is the sum over both placements
    parts = []
    for r in _rows():
        ids = torch.tensor([r.ids])
        got = ER.row_end_sums(lambda ids=ids: ADAPTER.final_hidden_states(model, ids), model,
                              ADAPTER.final_norm(model), set(), [2],
                              {i: torch.tensor(p) for i, p in r.positions.items()})[2]
        parts.append(torch.tensor(got[0], dtype=torch.float64))
    assert torch.allclose(parts[0] + parts[1], sc.last_sums[0, sc.col[0]], rtol=1e-12, atol=0)


def test_the_mask_restricts_statistics_but_not_the_context():
    model = _qwen()
    rows = _rows()
    base = _scorer(model, rows).round_scores(set(), [2])[0]
    r = copy.deepcopy(rows)
    r[0].ids[0] = (r[0].ids[0] + 1) % 48                #: position 0 is in no turn's mask
    assert _scorer(model, r).round_scores(set(), [2])[0] != base
    r = copy.deepcopy(rows)
    r[0].positions[0] = [12, 13]
    assert _scorer(model, r).round_scores(set(), [2])[0] != base


def test_each_round_s_reference_is_the_current_student():
    """A round after a removal is scored against THAT student's end: it equals the brute force on the pruned student and
    differs from scoring the same candidates against the full teacher's end."""
    model = _qwen()
    sc = _scorer(model)
    after = sc.round_scores({2}, [1, 3, 4])
    for k, b in enumerate([1, 3, 4]):
        assert math.isclose(after[k], _brute_E(model, sc.rows, {2}, b, W), rel_tol=1e-10)
    teacher_ref = 0.0
    for r in sc.rows:                                     #: candidate 1 removed, but the TEACHER as the reference
        ids = torch.tensor([r.ids])
        y = _end(model, list(range(N)), ids)
        a = _end(model, [i for i in range(N) if i not in (1, 2)], ids)
        for i, pos in r.positions.items():
            teacher_ref += W[i] * sum(float((a[p] - y[p]).pow(2).sum()) for p in pos)
    assert not math.isclose(after[0], teacher_ref, rel_tol=1e-6)


def test_no_state_of_an_earlier_student_is_reused():
    model = _qwen()
    sc = _scorer(model)
    assert model.config.use_cache is False
    sc.round_scores(set(), [1, 2, 3])
    after = sc.round_scores({2}, [1, 3, 4])
    assert after == _scorer(_qwen()).round_scores({2}, [1, 3, 4])
    assert after != _scorer(model).round_scores(set(), [1, 3, 4])


def test_the_last_block_s_bypass_reads_the_new_end():
    model = _qwen()
    sc = _scorer(model)
    got = sc.round_scores({N - 1}, [N - 2])[0]
    assert math.isclose(got, _brute_E(model, sc.rows, {N - 1}, N - 2, W), rel_tol=1e-10)
    rd = sc.last["candidates"][0]["readout"]
    assert rd["kind"] == "last" and rd["rerun"] == [] and "new last block" in rd["end_without"]


# ---- the numerical and input rules ------------------------------------------------------------------------------

def _sums(c=2, t=3, value=1.0):
    s = torch.full((c, t, len(ER.SUMS)), value, dtype=torch.float64)
    s[..., M.J["dot"]] = 0.5 * value                     #: num = alt + ref - 2 dot
    s[..., M.J["cos_undefined"]] = 0.0                   #: every cosine defined
    return s


def test_zero_is_legal_and_ties_go_to_the_lower_index():
    sc = _scorer(_qwen())
    zero = torch.zeros(2, 3, len(ER.SUMS), dtype=torch.float64)
    scores, rec = sc.scores_from(zero, set(), [0, 1])
    assert scores == [0.0, 0.0] and rec["tied_at_minimum"] == [0, 1]
    assert rec["candidates"][0]["turns_with_zero_error"] == 3


def test_non_finite_values_refuse_with_the_reviewer_s_record():
    sc = _scorer(_qwen())
    sc.item_ids = {0: "t0", 1: "t1", 2: "t2"}
    bad = _sums()
    bad[1, 2, M.J["num"]] = float("nan")
    with pytest.raises(M.NumericalRefusal) as e:
        sc.scores_from(bad, {4}, [0, 1])
    r = e.value.record
    assert (r["rule"], r["candidate"], r["turn_id"]) == ("non_finite", 1, "t2")
    assert r["student"]["removed"] == [4] and r["forward_dtype"] == "float64" and "no skip" in r["action"]


def test_incomplete_input_refuses():
    model = _qwen()
    rows = _rows()
    m = _m(rows)
    m[0] -= 1                                            #: a count that does not match the rows
    with pytest.raises(M.InputRefusal, match="incomplete_input"):
        M.EndResidualScorer(ADAPTER, model, rows, dict(W), m, device="cpu")
    with pytest.raises(M.InputRefusal):                  #: a weighted turn with no scored position
        M.EndResidualScorer(ADAPTER, model, rows, {**W, 3: 0.1}, _m(rows), device="cpu")


# ---- the search and its resume -----------------------------------------------------------------------------------

def _search(tmp, stop_after=None):
    sc = _scorer(_qwen())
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
        assert [c["readout"]["rerun"] for c in ex["candidates"]] == [surv[k + 1:] for k in range(len(surv))]
        assert [t["score"] for t in rec["table"]] == [c["E"] for c in ex["candidates"]]
        assert ex["kept_after"] == [i for i in surv if i != rec["chosen"]]
        assert rec["chosen"] == min(rec["table"], key=lambda t: (t["score"], t["candidate"]))["candidate"]
    last = doc["rounds"][-1]["record"]
    again = _scorer(_qwen()).round_scores(frozenset(last["removed_before"]), [t["candidate"] for t in last["table"]])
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
        assert torch.equal(torch.load(a / r["sums"]["path"])["sums"], torch.load(b / r["sums"]["path"])["sums"])


def test_a_journal_of_another_identity_or_with_altered_sums_is_refused(tmp_path):
    _search(tmp_path, stop_after=0)
    with pytest.raises(DERSError, match="another search identity"):
        S.run(_scorer(_qwen()), tmp_path / "journal.json", S.identity({"test": 2}), keep=3)
    p = tmp_path / "sums" / "round_00.pt"
    p.write_bytes(p.read_bytes() + b"x")
    with pytest.raises(DERSError, match="sums file"):
        _search(tmp_path)


# ---- the session driver (CPU rehearsal: a tiny teacher, the relay stubbed at its boundary) ------------------------

@pytest.fixture
def rehearsal(tmp_path, monkeypatch):
    """The driver's `run` on a tiny model: the calibration stream, the teacher loader and the relay calls are replaced
    at their boundaries; the preflight, the search, the journal, the init build and its record are the real code."""
    from stages.depth_end_residual_selection import data as DA
    from stages.depth_end_residual_selection import driver as DR
    from stages.depth_end_residual_selection import inits as I
    from stages.depth_end_residual_selection import teacher as T
    import stages.depth_end_residual_selection.common as C
    d = json.loads(C.DESIGN.read_text())
    d["selection"]["keep"] = 3
    monkeypatch.setattr(DR, "design", lambda: d)
    monkeypatch.setattr(I, "design", lambda: d)
    rows = _rows()
    monkeypatch.setattr(DA, "load", lambda **k: ([{"item_id": f"t{i}", "domain": "a"} for i in range(3)], rows,
                                                  dict(W), _m(rows),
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
    assert pf["ok"] and pf["readout"]["ok"] and all(c["bitwise_equal"] for c in pf["cases"])
    assert [c["candidate"] for c in pf["cases"]] == [0, N // 2, N - 1, N // 2 + 1, N - 2]
    assert pf["cases"][-1]["removed"] == [N - 1] and pf["cases"][-1]["rerun"] == []
    rec = json.loads((out / "inits" / "init_record_depth_end_residual.json").read_text())
    assert rec["status"] == "COMPLETE" and rec["checkpoint"]["kept"] == rep["search"]["kept"]
    assert rec["schema"] == I.SCHEMA and rec["checkpoint"]["tensor_sha256"] and calls == {"put": 1, "hand_off": 1}
    marks = (tmp / "status.txt").read_text()
    assert "PREFLIGHT_OK" in marks and "INIT_BUILT_depth_end_residual" in marks and "ROUND_end_residual_2" in marks
    prog = json.loads((out / "progress.json").read_text())
    assert prog["rows_done"] == prog["rows"] == 2
    j = json.loads((out / "journals" / "journal_end_residual.json").read_text())
    assert j["identity"]["metric"]["metric"] == "end_residual_abs_v1" and j["identity"]["objective"] == S.OBJECTIVE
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
    assert json.loads((out / "inits" / "init_record_depth_end_residual.json").read_text())["status"] == "BUILT"
    import shutil
    shutil.rmtree(work)
    monkeypatch.setattr(I, "relay_holds", lambda rec, **k: {"verified": True, "files_sha256": {
        f"init/{n}": x for n, x in rec["checkpoint"]["files_sha256"].items()}, "recovered": True})
    rep = DR.run(out, work, "cpu", DR.Status(tmp / "s.txt"), "a2")
    assert rep["status"] == "COMPLETE" and calls["put"] == 0
    assert "INIT_RECOVERED_ON_RELAY_depth_end_residual" in (tmp / "s.txt").read_text()


def test_restore_copies_the_journal_its_sums_and_the_init_record(tmp_path):
    from stages.depth_end_residual_selection import driver as DR
    src = tmp_path / "secured" / "out"
    for p in ("journals/journal_end_residual.json", "journals/sums/round_00.pt",
              "inits/init_record_depth_end_residual.json", "report.json"):
        (src / p).parent.mkdir(parents=True, exist_ok=True)
        (src / p).write_text(p)
    out = tmp_path / "out"
    assert sorted(DR.restore(src, out)) == ["inits/init_record_depth_end_residual.json",
                                            "journals/journal_end_residual.json", "journals/sums/round_00.pt"]
    (out / "journals/journal_end_residual.json").write_text("newer")
    DR.restore(src, out)                                 #: never over a file
    assert (out / "journals/journal_end_residual.json").read_text() == "newer"


def test_the_driver_saves_a_refusal_and_stops(rehearsal, monkeypatch):
    DR, I, calls, tmp = rehearsal
    from stages.depth_end_residual_selection import metric as MM
    real = MM.row_end_sums

    def nan(*a, **k):
        got = real(*a, **k)
        c = next(iter(got))
        g = next(iter(got[c]))
        got[c][g] = (float("nan"),) + tuple(got[c][g][1:])
        return got
    monkeypatch.setattr(MM, "row_end_sums", nan)
    with pytest.raises(MM.NumericalRefusal):
        DR.run(tmp / "out", tmp / "work", "cpu", DR.Status(tmp / "s.txt"), "r1")
    ref = json.loads((tmp / "out" / "refusal.json").read_text())
    assert ref["rule"] == "non_finite" and ref["rounds_committed"] == 0 and ref["readout"]["kind"]
    assert ref["execution"]["forward_dtype"] == "float32"
    assert "NUMERICAL_REFUSAL" in (tmp / "s.txt").read_text()
    assert not (tmp / "out" / "inits").exists() and calls["put"] == 0


@pytest.mark.parametrize("delta,reading", [(1.0, "implementation_suspect"), ("eps", "floating_point_rounding_scale")])
def test_a_preflight_mismatch_is_recorded_read_and_refused(rehearsal, monkeypatch, delta, reading):
    DR, I, calls, tmp = rehearsal
    real = ER.end_without

    def shifted(*a, **k):
        out, normed = real(*a, **k)
        out = out.clone()
        out[0, 3, 0] = out[0, 3, 0] + (out[0, 3, 0].abs() * torch.finfo(out.dtype).eps if delta == "eps" else delta)
        return out, normed
    monkeypatch.setattr(ER, "end_without", shifted)
    with pytest.raises(DERSError, match="not bitwise"):
        DR.run(tmp / "out", tmp / "work", "cpu", DR.Status(tmp / "s.txt"), "p1")
    pf = json.loads((tmp / "out" / "preflight.json").read_text())
    assert pf["ok"] is False and pf["readout"]["ok"] and pf["execution"]["forward_dtype"] == "float32"
    diff = pf["cases"][0]["difference"]
    assert diff["reading"] == reading and diff["elements_differing"] == 1
    assert "PREFLIGHT_MISMATCH" in (tmp / "s.txt").read_text() and not (tmp / "out" / "journals").exists()


def test_a_change_of_one_compute_condition_refuses_the_old_journal(tmp_path):
    from stages.depth_end_residual_selection import driver as DR
    d = json.loads((REPO / "configs/stages/stage-1/depth_end_residual_selection/design.json").read_text())
    summary = {"packing": {"packing_identity": "p"}, "weights_sha256": "w", "scored_positions": 1, "positions_rule": "r"}
    teacher = {"root_teacher_id": "t", "root_teacher_sha256": "s", "files_sha256": {}, "loaded": {"attention": "sdpa"}}
    ident = S.identity(DR.identity_terms(summary, teacher, "cpu", d))
    assert set(ident["code"]) == set(DR.CODE) and ident["metric"] == M.RULES
    sc = _scorer(_qwen())
    with pytest.raises(KeyboardInterrupt):
        S.run(sc, tmp_path / "journal.json", ident, keep=3,
              on_round=lambda r: (_ for _ in ()).throw(KeyboardInterrupt()))
    import torch.backends.cudnn as cudnn
    saved = cudnn.allow_tf32
    try:
        cudnn.allow_tf32 = not saved
        other = S.identity(DR.identity_terms(summary, teacher, "cpu", d))
        assert {k for k in ident["execution"] if ident["execution"][k] != other["execution"][k]} == {"tf32_cudnn"}
        with pytest.raises(DERSError, match="another search identity"):
            S.run(sc, tmp_path / "journal.json", other, keep=3)
    finally:
        cudnn.allow_tf32 = saved
    assert S.run(sc, tmp_path / "journal.json", ident, keep=3)["rounds_resumed"] == 1


# ---- the calibration stream (the real data, CPU) -----------------------------------------------------------------

def test_the_calibration_stream_is_d_s():
    from stages.depth_end_residual_selection import data as DA
    items, rows, w, m, summary = DA.load()
    d = json.loads((REPO / "configs/stages/stage-1/depth_end_residual_selection/design.json").read_text())["calibration"]
    assert len(items) == d["turns"] == 558 and len(rows) == d["packing_counts"]["sequences"] == 79
    assert sum(m.values()) == d["packing_counts"]["scored_positions"] == 231217
    assert summary["packing"]["packing_identity"] == d["packing_identity"]
    assert summary["weights_sha256"] == d["weights_sha256"] and math.isclose(sum(w.values()), 1.0, rel_tol=1e-12)
    placed = {}
    for r in rows:
        for i in r.positions:
            placed[i] = placed.get(i, 0) + 1
    assert sum(1 for v in placed.values() if v > 1) == d["packing_counts"]["fragments"]
    assert min(m.values()) >= 1 and set(m) == set(w) == set(range(558))


# ---- training plan, reuse, analysis -------------------------------------------------------------------------------

def test_the_training_design_and_the_template_are_the_generated_ones():
    from stages.depth_end_residual_selection import plan as P
    from stages.depth_end_residual_selection import training_design as TDS
    assert TDS.OUT.read_text() == TDS.render()
    assert P.TEMPLATE.read_text() == json.dumps(P.template(), indent=1) + "\n"
    t = json.loads(P.TEMPLATE.read_text())
    u = t["units"][0]
    assert u["config"]["lineage"]["initialization"]["model_safetensors_sha256"] == P.PENDING
    assert u["template_check"]["outside_declared"] == [] and u["seed"] == 20260726 and len(t["units"]) == 1


def test_reuse_needs_a_tensor_identical_init_and_the_same_protocol():
    from stages.depth_end_residual_selection import reuse as RU
    d = json.loads((REPO / "configs/stages/stage-1/depth_end_residual_selection/design.json").read_text())
    dig = json.loads(RU.D_DIGESTS.read_text())["tensors"]
    rec = {"checkpoint": {"kept": d["arms"]["D"]["kept"], "tensor_sha256": dict(dig),
                          "files_sha256": {"model.safetensors": "x"}}}
    assert RU.match(rec)["reuse"] == "D"
    rec["checkpoint"]["tensor_sha256"]["model.norm.weight"] = "0" * 64
    m = RU.match(rec)
    assert m["reuse"] is None and m["kept_equal_identity_unproven"] == ["D"]
    e = json.loads((REPO / d["arms"]["depth_residual"]["init_record"]).read_text())
    rec = {"checkpoint": {"kept": e["checkpoint"]["kept"], "files_sha256": e["checkpoint"]["files_sha256"],
                          "tensor_sha256": e["checkpoint"]["tensor_sha256"]}}
    assert RU.match(rec)["reuse"] == "depth_residual"
    rec["checkpoint"]["tensor_sha256"] = {**e["checkpoint"]["tensor_sha256"], "model.norm.weight": "1" * 64}
    assert RU.match(rec)["reuse"] is None
    g = json.loads((REPO / d["arms"]["depth_margin_grad"]["init_record"]).read_text())
    assert RU.match({"checkpoint": {"kept": g["checkpoint"]["kept"],
                                    "files_sha256": g["checkpoint"]["files_sha256"]}})["reuse"] == "depth_margin_grad"
    for cond in ("D", "depth_margin_grad", "depth_margin_real", "depth_residual"):
        assert RU.protocol_problems(cond) == [], cond
    #: a condition trained under another recipe, seed or evaluation is not reused even with identical weights
    from stages.depth_end_residual_selection import plan as P
    theirs = json.loads((REPO / "logs/stages/stage-1/depth_residual_selection/plans/training_plan_depth_residual.json")
                        .read_text())
    mine = json.loads(P.TEMPLATE.read_text())
    ep = theirs["evaluation_protocol"]
    assert RU.protocol_differences("depth_residual", theirs, mine, ep) == []
    for edit, word in ((lambda t: t["units"][0]["config"]["optim"].__setitem__("lr", 1.0), "optim"),
                       (lambda t: t["units"][0].__setitem__("seed", 1), "units of seed"),
                       (lambda t: t["evaluation_protocol"].__setitem__("decoding", "x"), "evaluation protocol"),
                       (lambda t: t["units"][0]["config"]["batch"].__setitem__("x", 1), "batch")):
        t = copy.deepcopy(theirs)
        edit(t)
        assert any(word in p for p in RU.protocol_differences("depth_residual", t, mine, ep)), word


BOUND_SOURCE = {"selection_run": "ders_select_test", "journal": "j.json", "journal_sha256": "0" * 64,
                "search_identity_sha256": "own", "objective": "end_residual_abs", "removal_order": [],
                "init_record_in_run": {"path": "r.json", "sha256": "1" * 64}}


def _bind_any_candidate(monkeypatch):
    """The tests of the tensor match and the reuse record use synthetic candidates: their search source is taken as
    bound (`search_source` itself is tested on the committed records below)."""
    from stages.depth_end_residual_selection import reuse as RU
    monkeypatch.setattr(RU, "search_source", lambda rec_path, root=REPO: (dict(BOUND_SOURCE), []))


def _d_identical_record(tmp_path):
    from stages.depth_end_residual_selection import reuse as RU
    d = json.loads((REPO / "configs/stages/stage-1/depth_end_residual_selection/design.json").read_text())
    rec = {"checkpoint": {"kept": d["arms"]["D"]["kept"], "tensor_sha256": json.loads(RU.D_DIGESTS.read_text())["tensors"],
                          "files_sha256": {"model.safetensors": d["arms"]["D"]["init_sha256"]}},
           "search": {"identity_sha256": "own"}}
    p = tmp_path / "init_record.json"
    p.write_text(json.dumps(rec))
    return p


def test_a_reuse_record_binds_the_source_and_keeps_this_method_s_identity(tmp_path, monkeypatch):
    from stages.depth_end_residual_selection import reuse as RU
    _bind_any_candidate(monkeypatch)
    doc = RU.record(_d_identical_record(tmp_path))
    assert doc["search_source"] == BOUND_SOURCE
    assert doc["reuses"] == "D" and doc["statement"].startswith("F reuses D") and doc["seed"] == 20260726
    assert doc["checkpoint"]["final_sha256"].startswith("5635c33e") and doc["protocol_problems"] == []
    assert doc["end_residual_init"]["search_identity_sha256"] == "own"
    assert set(doc["evidence"]) == set(RU.EVIDENCE_FILES)
    assert RU.record_problems(doc) == []


def test_a_reuse_record_that_is_empty_incomplete_renamed_or_rebound_is_refused(tmp_path, monkeypatch):
    """Nothing in a reuse record is trusted: the evidence must be complete and the condition's own, the final, plan
    and source init its registered ones, the init match and protocol re-checked."""
    from stages.depth_end_residual_selection import reuse as RU
    _bind_any_candidate(monkeypatch)
    doc = RU.record(_d_identical_record(tmp_path))

    def bad(edit):
        x = json.loads(json.dumps(doc))
        edit(x)
        return RU.record_problems(x)
    assert bad(lambda x: x.__setitem__("evidence", {}))                                       #: empty evidence
    assert bad(lambda x: x["evidence"].pop("evaluation_non_thinking/completion.json"))      #: a required file missing
    assert any("not D's" in p or "not depth_margin_real's" in p or "matches 'D'" in p
               for p in bad(lambda x: x.__setitem__("reuses", "depth_margin_real")))         #: only the name changed
    r = RU.registered("depth_margin_real")
    other = {f: {"path": RU._rel(r["evidence_dir"] / f), "sha256": RU.sha256_file(r["evidence_dir"] / f)}
             for f in RU.EVIDENCE_FILES}
    assert any("not D's own" in p for p in bad(lambda x: x.__setitem__("evidence", other)))  #: another source's files
    assert any("registered final" in p for p in bad(lambda x: x["checkpoint"].__setitem__("final_sha256", "0" * 64)))
    assert any("training plan" in p for p in bad(lambda x: x["training_protocol"].__setitem__(
        "plan", "logs/stages/stage-1/depth_margin_selection/plans/training_plan_depth_margin_real.json")))
    assert any("source init" in p for p in bad(lambda x: x["source_init"].__setitem__("model_safetensors_sha256", "1")))
    assert any("seed" in p for p in bad(lambda x: x.__setitem__("seed", 1)))
    assert any("search source" in p for p in bad(lambda x: x.__setitem__("search_source", {})))
    #: the init record behind the record no longer matches D, tensor for tensor
    rp = Path(doc["end_residual_init"]["record"])
    rec = json.loads(rp.read_text())
    rec["checkpoint"]["tensor_sha256"]["model.norm.weight"] = "2" * 64
    rp.write_text(json.dumps(rec))
    assert any("init record" in p for p in RU.record_problems(json.loads(json.dumps(doc))))


def test_a_reused_condition_with_incomplete_evidence_is_refused(tmp_path, monkeypatch):
    from stages.depth_end_residual_selection import reuse as RU
    real = RU.registered

    def without_final(cond, root=REPO):
        r = real(cond, root)
        return {**r, "evidence_dir": tmp_path / "nowhere"}
    monkeypatch.setattr(RU, "registered", without_final)
    _bind_any_candidate(monkeypatch)
    assert any("missing" in p for p in RU.evidence_problems("D"))
    d = RU.decision(_d_identical_record(tmp_path))
    assert d["train"] and d["reuse"] is None and "not complete" in d["why"]


def _complete_like_d_record(tmp_path):
    """An end-residual init record that passes `inits.record_problems` and is D's init tensor for tensor."""
    from stages.depth_end_residual_selection import inits as I
    from stages.depth_end_residual_selection import reuse as RU
    d = json.loads((REPO / "configs/stages/stage-1/depth_end_residual_selection/design.json").read_text())
    files = {"model.safetensors": d["arms"]["D"]["init_sha256"], "config.json": "c" * 64}
    rec = {"schema": I.SCHEMA, "status": "COMPLETE", "arm": "depth_end_residual",
           "search": {"kept": d["arms"]["D"]["kept"], "identity_sha256": "own"},
           "root_teacher": {"root_teacher_id": d["teacher"]["root_teacher_id"],
                            "root_teacher_sha256": d["teacher"]["root_teacher_sha256"]},
           "commit": {"selected_rows": [{"single_shard_sha256": files["model.safetensors"]}]},
           "checkpoint": {"kept": d["arms"]["D"]["kept"], "num_parameters": d["selection"]["num_parameters"],
                          "files_sha256": files, "tensor_sha256": json.loads(RU.D_DIGESTS.read_text())["tensors"]},
           "relay": {"init": {"verified": True, "files_sha256": {f"init/{k}": v for k, v in files.items()},
                              "handoff": {"verified": True}}}}
    p = tmp_path / "init_record.json"
    p.write_text(json.dumps(rec))
    return p


def test_one_reuse_decision_for_the_plan_derivation_and_every_session_entry(tmp_path, monkeypatch):
    """The derivation (`depth_merge.plan.init_problems`) and the issue/launch/setup path (`session.kind_conditions`)
    ask the same `reuse.decision`: a full reuse refuses both; an identical init under another protocol trains."""
    from stages.depth_end_residual_selection import reuse as RU
    from stages.depth_merge import plan as PL
    p = _complete_like_d_record(tmp_path)
    rec = json.loads(p.read_text())
    _bind_any_candidate(monkeypatch)
    d = RU.decision(p)
    assert d["reuse"] == "D" and not d["train"]
    assert any("reuse" in b for b in PL.init_problems("depth_end_residual", rec, str(p), REPO))
    assert PL.reuse_problems("depth_end_residual", p) and PL.reuse_problems("depth_residual", p) == []
    #: identical weights, another protocol: no refusal for the identity alone -- a plan is derived
    monkeypatch.setattr(RU, "protocol_problems", lambda cond, root=REPO: ["optim.lr differs"])
    d2 = RU.decision(p)
    assert d2["train"] and d2["identical_to"] == "D" and "protocol differs" in d2["why"]
    assert PL.init_problems("depth_end_residual", rec, str(p), REPO) == []
    #: the session entry: kind_conditions raises for a full reuse, whatever wrapper calls it
    monkeypatch.undo()
    _bind_any_candidate(monkeypatch)
    from shared import study_engineering as SE
    from stages.depth_end_residual_selection import launch as L
    from stages.depth_merge import session as S
    import shutil
    for f in L.VARIANT.identity_files:                    #: the identity files kind_conditions hashes first
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / f, tmp_path / f)
    plans = tmp_path / S.plan_path("depth_end_residual")
    plans.parent.mkdir(parents=True, exist_ok=True)
    plans.write_text(json.dumps({"init_record": {"path": str(p)}}))
    monkeypatch.setattr(PL, "reuse_problems", lambda arm, rec_path, root=REPO: RU.decision(Path(rec_path)) and
                        ([] if RU.decision(Path(rec_path))["train"] else ["reuse D"]))
    with pytest.raises(SE.AuthorizationError, match="reuse"):
        S.kind_conditions(L.VARIANT, "ders_train", tmp_path, "depth_end_residual")


def test_the_reuse_entry_binds_the_candidate_to_this_experiment_s_search_first(tmp_path):
    """Review 2026-12-07: the candidate must be this experiment's own init record, bound to the selection run, journal
    and search identity that produced it, before any tensor is compared; another experiment's record, or this one's
    with any link of the binding broken, is refused -- neither reused nor trained."""
    import shutil
    from stages.depth_end_residual_selection import reuse as RU
    from stages.depth_merge import plan as PL
    own = REPO / "logs/stages/stage-1/depth_end_residual_selection/inits/depth_end_residual/init_record.json"
    src, bad = RU.search_source(own)
    assert bad == [] and src["selection_run"] == "ders_select_20261206_120129"
    assert src["removal_order"] == json.loads(own.read_text())["search"]["removal_order"]
    d = RU.decision(own)
    assert d["train"] and d["search_source"] == src and "refused" not in d
    for other in ("logs/stages/stage-1/depth_residual_selection/inits/depth_residual/init_record.json",
                  "logs/stages/stage-1/depth_margin_selection/inits/depth_margin_real/init_record.json"):
        d = RU.decision(REPO / other)
        assert not d["train"] and d["reuse"] is None and any("not this experiment's" in b for b in d["refused"])
        assert PL.reuse_problems("depth_end_residual", REPO / other)
    #: this experiment's record, each link of its search source broken in a copy of the tree
    run = "logs/stages/stage-1/depth_end_residual_selection/runs/ders_select_20261206_120129"
    for f in ("evidence/journals/journal_end_residual.json", "evidence/inits/init_record_depth_end_residual.json",
              "closeout/session_completion.json"):
        (tmp_path / run / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / run / f, tmp_path / run / f)
    rec = json.loads(own.read_text())
    cand = tmp_path / "candidate.json"
    cand.write_bytes(own.read_bytes())
    assert RU.search_source(cand, tmp_path)[1] == []

    def broken(edit_rec=None, edit_tree=None):
        cand.write_bytes(own.read_bytes())
        for f in ("evidence/journals/journal_end_residual.json", "evidence/inits/init_record_depth_end_residual.json"):
            shutil.copy(REPO / run / f, tmp_path / run / f)
        if edit_rec:
            r = json.loads(own.read_text())
            edit_rec(r)
            cand.write_text(json.dumps(r))
        if edit_tree:
            edit_tree(tmp_path / run)
        return RU.search_source(cand, tmp_path)
    b, bad = broken(edit_rec=lambda r: r["search"].__setitem__("journal_sha256", "0" * 64))
    assert b is None and any("journal the record names" in x for x in bad)
    _, bad = broken(edit_rec=lambda r: r["search"].__setitem__("identity_sha256", "1" * 64))
    assert any("search identity" in x for x in bad)
    _, bad = broken(edit_rec=lambda r: r["search"]["removal_order"].reverse())
    assert any("removal order" in x or "its order" in x for x in bad)
    _, bad = broken(edit_rec=lambda r: r["search"].__setitem__("journal", "artifacts/audit/x/journal_end_residual.json"))
    assert any("no ders_select_" in x for x in bad)

    def other_journal(d):
        j = d / "evidence/journals/journal_end_residual.json"
        doc = json.loads(j.read_text())
        doc["rounds"] = doc["rounds"][:-1]
        j.write_text(json.dumps(doc))
    _, bad = broken(edit_tree=other_journal)
    assert any("journal the record names" in x for x in bad)
    _, bad = broken(edit_tree=lambda d: (d / "evidence/inits/init_record_depth_end_residual.json").write_text("{}"))
    assert any("byte for byte" in x for x in bad)
    assert rec["search"]["kept"] == rec["checkpoint"]["kept"]


def test_a_non_finite_diagnostic_is_null_and_never_touches_the_score():
    sc = _scorer(_qwen())
    s = _sums()
    base, _ = sc.scores_from(s, set(), [0, 1])
    s2 = s.clone()
    s2[1, 0, M.J["post"]] = float("inf")
    s2[0, 2, M.J["ref"]] = float("nan")
    scores, rec = sc.scores_from(s2, set(), [0, 1])                 #: no refusal
    assert scores == base and rec["tied_at_minimum"] == [0, 1]
    c0, c1 = rec["candidates"]
    assert c1["post_norm_error_weighted"] is None and "post" in c1["unavailable"]["post_norm_error_weighted"]
    assert c0["end_energy_current_weighted"] is None and c0["post_norm_error_weighted"] is not None
    assert rec["sum_consistency_max_rel"] is None
    s3 = s.clone()
    s3[0, 1, M.J["cos_undefined"]] = 2.0                             #: a zero-norm end: the cosine is undefined
    _, rec3 = sc.scores_from(s3, set(), [0, 1])
    assert rec3["candidates"][0]["cosine_distance_weighted"] is None
    assert "zero-norm" in rec3["candidates"][0]["unavailable"]["cosine_distance_weighted"]
    assert rec3["candidates"][1]["cosine_distance_weighted"] is not None
    s4 = s.clone()
    s4[0, 1, M.J["num"]] = float("nan")                              #: the score's own term still refuses
    with pytest.raises(M.NumericalRefusal):
        sc.scores_from(s4, set(), [0, 1])


# ---- the analysis reads exactly the registered results ------------------------------------------------------------

H = Path.home() / "aad-artifacts"
OUTS = {"D": H / "stage1_single_operator_budget/sob1_train_depth_only_20261122_223829/store/out",
        "G": H / "stage1_depth_margin_selection/dms_train_20261204_175158/store/out",
        "R": H / "stage1_depth_margin_selection/dms_train_20261204_214016/store/out",
        "E": H / "stage1_depth_residual_selection/drs_train_20261205_131358/store/out"}
needs_store = pytest.mark.skipif(not all(p.is_dir() for p in OUTS.values()),
                                 reason="the conditions' secured evidence lives on the dev box only")


@needs_store
@pytest.mark.parametrize("c", ["D", "G", "R", "E"])
def test_each_existing_condition_is_its_registered_result(c):
    from stages.depth_end_residual_selection import analysis as AN
    r = AN.registered_condition(c)
    rec = AN.condition_check(c, OUTS[c], r["arm"], 20260726, r["final_sha256"], r["evidence_dir"])
    assert rec["problems"] == [] and AN.generations_problems(c, rec) == []
    assert all(v["complete"] and v["weights_sha256"] == r["final_sha256"] and len(v["generations_sha256"]) == 10
               for v in rec["modes"].values())


def _impostor(tmp_path, src_cond="E", as_cond="D"):
    """A directory named as ``as_cond``'s unit (right name, seed and item coverage) whose files are ``src_cond``'s:
    another set of weights."""
    from stages.depth_end_residual_selection import analysis as AN
    src = AN.registered_condition(src_cond)
    tgt = AN.registered_condition(as_cond)
    out = tmp_path / "out"
    unit_src = OUTS[src_cond] / f"{src['arm']}-s20260726"
    dst = out / f"{tgt['arm']}-s20260726"
    dst.parent.mkdir(parents=True)
    import shutil
    shutil.copytree(unit_src, dst, symlinks=True)
    return out, tgt


@needs_store
def test_a_directory_with_the_right_name_seed_and_items_but_other_weights_is_refused(tmp_path):
    from stages.depth_end_residual_selection import analysis as AN
    out, tgt = _impostor(tmp_path)
    rec = AN.condition_check("D", out, tgt["arm"], 20260726, tgt["final_sha256"], tgt["evidence_dir"])
    p = " ".join(rec["problems"])
    assert "is not the registered" in p and "bound to" in p and "committed evidence" in p


@needs_store
def test_a_scored_file_that_changed_after_the_check_is_refused(tmp_path):
    from stages.depth_end_residual_selection import analysis as AN
    import shutil
    r = AN.registered_condition("E")
    out = tmp_path / "out"
    shutil.copytree(OUTS["E"] / "depth_residual-s20260726", out / "depth_residual-s20260726")
    rec = AN.condition_check("E", out, r["arm"], 20260726, r["final_sha256"], r["evidence_dir"])
    assert rec["problems"] == []
    g = Path(rec["modes"]["H-T"]["dir"]) / "generations"
    f = sorted(g.glob("*.jsonl"))[0]
    f.write_text(f.read_text() + "\n")
    assert AN.generations_problems("E", rec)


def test_the_analysis_refuses_any_condition_that_is_not_its_registered_result(tmp_path, monkeypatch):
    """With every read stubbed at its boundary: a condition whose check reports a problem refuses the whole analysis,
    and a reuse reads F from the reused condition's own directory, never a fifth independent run."""
    from stages.depth_end_residual_selection import analysis as AN
    from stages.depth_end_residual_selection import reuse as RU
    from stages.depth_merge import analysis as DA
    from stages.teacher_parent_initialization import analysis as TA
    items = [f"i{k}" for k in range(8)]
    monkeypatch.setattr(TA, "registered_items", lambda d: items)
    monkeypatch.setattr(TA, "independence_groups", lambda p, d: {i: [i] for i in items})
    monkeypatch.setattr(DA, "unit_sets_complete", lambda out, arm, seed: {})
    monkeypatch.setattr(DA, "control_problems", lambda c, u: [])
    regs = {c: {"arm": a, "final_sha256": f"{c}" * 64, "evidence_dir": tmp_path / c, "training_run": c}
            for c, a in AN.CONDITIONS.items()}
    monkeypatch.setattr(AN, "registered_condition", lambda c: regs[c])
    checked = []

    def check(c, out, arm, seed, want, ev):
        checked.append((c, str(out), arm, want))
        return {"problems": [] if c != "G" or "bad" not in str(out) else ["G: the final read is not the registered"],
                "modes": {}, "final_sha256": want}
    monkeypatch.setattr(AN, "condition_check", check)
    monkeypatch.setattr(AN, "generations_problems", lambda c, rec: [])
    sets = {"depth_only": [1, 1, 0, 0, 1, 0, 1, 0], "depth_margin_grad": [0, 1, 0, 0, 1, 0, 0, 0],
            "depth_margin_real": [1, 1, 1, 0, 1, 0, 1, 1], "depth_residual": [1, 0, 1, 0, 1, 0, 1, 0],
            "depth_end_residual": [1, 1, 1, 1, 1, 0, 1, 0]}
    reads = []

    def read_arm(out, arm, seeds, primary, tmp):
        reads.append((str(out), arm))
        y = {i: v for i, v in zip(items, sets[arm])}
        return {"H-T": {20260726: y}, "H-N": {20260726: y}}, {arm: "dig"}, {}
    monkeypatch.setattr(DA, "read_arm", read_arm)
    outs = {c: tmp_path / c for c in ("F", "D", "G", "R", "E")}
    res = AN.run(outs)
    m = res["modes"]["H-T"]
    assert set(res["comparisons"]) == {"F-D", "F-G", "F-R", "F-E"} and m["accuracy_pct"]["F"] == 75.0
    assert m["F-E"]["estimate_pp"] == 25.0 and "not attributable" in m["F-E"]["note"]
    assert "derived preference responses" in m["F-G"]["note"] and "no_decision_rule" in res
    assert {c for c, *_ in checked} == set(AN.CONDITIONS)
    with pytest.raises(DERSError, match="not its registered result"):
        AN.run({**outs, "G": tmp_path / "bad"})
    #: a verified reuse: F is read from D's directory, checked against D's registered final
    monkeypatch.setattr(RU, "record_problems", lambda doc, root=REPO: [])
    doc = {"reuses": "D", "statement": "F reuses D", "evidence": {}, "checkpoint": {"final_sha256": regs["D"]["final_sha256"]}}
    reads.clear()
    checked.clear()
    res = AN.run(outs, reuse=doc)
    assert not any(a == "depth_end_residual" for _, a in reads)
    assert ("F", str(outs["D"]), "depth_only", regs["D"]["final_sha256"]) in checked
    m = res["modes"]["H-T"]
    assert m["F-D"]["status"] == "identical_by_reuse" and m["accuracy_pct"]["F"] == m["accuracy_pct"]["D"]
    with pytest.raises(DERSError, match="registered final"):
        AN.run(outs, reuse={**doc, "checkpoint": {"final_sha256": "x"}})


def test_the_storage_plan_keeps_the_dev_box_peak_apart_from_what_stays():
    from stages.depth_end_residual_selection import storage_plan as SP
    assert SP.evidence_peak("ders_train") == int(1.5 * SP.GIB) and SP.evidence_peak("ders_select") == int(0.5 * SP.GIB)
    doc = SP.plan(20 * SP.GIB)
    dev = doc["final_on_the_relay"]["dev_box"]
    assert dev["peak_gib"] == {"ders_select": 0.5, "ders_train": 1.5}
    assert dev["lowest_free_during_the_sessions_gib"] == round((20 * SP.GIB - SP.EVIDENCE_RETAINED["ders_select"]
                                                               - int(1.5 * SP.GIB)) / SP.GIB, 3)
    assert dev["free_after_both_sessions_gib"] > dev["lowest_free_during_the_sessions_gib"]


# ---- the registration leaves the existing experiments as they were -----------------------------------------------

def _git(*a):
    return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True)


def test_registering_the_arm_changes_no_existing_arm():
    from stages.depth_merge import common as DC
    from stages.depth_merge import train_driver as TD
    base = _git("show", f"{BASE}:scripts/stages/stage-1/depth_merge/common.py")
    if base.returncode != 0:
        pytest.skip("no git history to compare against")
    ns: dict = {}
    exec(compile(base.stdout.replace("REPO = Path(__file__).resolve().parents[4]", f"REPO = Path({str(REPO)!r})"),
                 "base_common", "exec"), ns)
    #: the base's arms are unchanged (a later experiment may register further arms beside them)
    assert {a: DC.ARMS.get(a) for a in ns["ARMS"]} == ns["ARMS"] and "depth_end_residual" not in ns["ARMS"]
    assert DC.ARMS["depth_end_residual"][0] == "DERS"
    for arm in ns["ARMS"]:
        assert not DC.is_end_residual_selection(arm)
    assert DC.is_residual_selection("depth_residual") and not DC.is_residual_selection("depth_end_residual")
    for arm, (mod, kind) in {"depth_margin_grad": ("depth_margin_selection", "dms_train"),
                             "depth_residual": ("depth_residual_selection", "drs_train"),
                             "depth_end_residual": ("depth_end_residual_selection", "ders_train")}.items():
        L, k = TD.launcher_of(arm)
        assert L.__name__ == f"stages.{mod}.launch" and k == kind


def test_the_earlier_experiments_designs_identities_and_records_are_unchanged():
    """depth_residual_selection's and depth_margin_selection's designs, code (every harness script; depth_residual_
    selection's own registry test was generalised to the base's arms), plans, init records, run records and results are
    byte-identical to the commit this preparation starts from; their plans still re-derive to their committed bytes."""
    if _git("cat-file", "-e", BASE).returncode != 0:
        pytest.skip("no git history to compare against")
    drs = [f"scripts/stages/stage-1/depth_residual_selection/{f.name}"
           for f in (REPO / "scripts/stages/stage-1/depth_residual_selection").glob("*.py")]
    #: depth_margin_selection's real-margin arm got a maintainer-approved second training seed on 2026-12-07: its new
    #: design, plan, proposal, grant, runs and results, the seed-2 kind in its launcher and pricing, the seed-2 design's
    #: generator and its analysis and test are that decision's (tests/test_seed2.py); everything of the first seed
    #: stays byte-identical
    seed2 = [":(exclude)configs/stages/stage-1/depth_margin_selection/training_design_s20260801.json",
             ":(exclude)logs/stages/stage-1/depth_margin_selection/plans/*_s20260801.json",
             ":(exclude)logs/stages/stage-1/depth_margin_selection/runs/dms_train_real_s20260801_*",
             *(f":(exclude)scripts/stages/stage-1/depth_margin_selection/{f}" for f in
               ("launch.py", "proposal.py", "training_design.py", "seed2_analysis.py", "tests/test_seed2.py",
                "tests/test_dms.py")),
             #: 2026-12-08 (maintainer): R became the Stage 1 depth baseline (its resolver and test), the post-hoc
             #: per-item diagnostic, and the cleanup that retired depth_residual_selection's weights (its report's
             #: retention section says so); designs, plans, init records, runs and results stay byte-identical
             *(f":(exclude)scripts/stages/stage-1/depth_margin_selection/{f}" for f in
               ("baseline.py", "item_diagnostic.py", "tests/test_baseline.py")),
             ":(exclude)docs/stages/stage-1/depth_residual_selection/REPORT.md",
             #: 2026-12-08 (maintainer): v1.1-mix, a selection kind of its own from R's init (its design, logic, driver,
             #: test and proposal); the selection's designs, plans and records above stay byte-identical
             ":(exclude)configs/stages/stage-1/depth_margin_selection/mix_design.json",
             ":(exclude)logs/stages/stage-1/depth_margin_selection/plans/proposal_dms_mix_select.json",
             *(f":(exclude)scripts/stages/stage-1/depth_margin_selection/{f}" for f in
               ("mix.py", "mix_driver.py", "tests/test_mix.py")),
             #: its granted selection (maintainer 2026-12-08): the two dms_mix_select runs and the new init's record
             ":(exclude)logs/stages/stage-1/depth_margin_selection/runs/dms_mix_select_*",
             ":(exclude)logs/stages/stage-1/depth_margin_selection/inits/depth_margin_mix",
             #: 2026-12-09 (maintainer): v1.1-mix's single-seed recovery, a training kind and arm of their own (the arm's
             #: generated design, plan, proposal, preflight/analysis and test, its runs; `inits.record_problems` routes
             #: the new arm's record to `mix.record_problems` and is unchanged for the margin arms, whose plans re-derive
             #: below)
             ":(exclude)configs/stages/stage-1/depth_margin_selection/training_design_mix.json",
             ":(exclude)logs/stages/stage-1/depth_margin_selection/plans/training_plan_depth_margin_mix.json",
             ":(exclude)logs/stages/stage-1/depth_margin_selection/plans/proposal_dms_train_mix.json",
             ":(exclude)logs/stages/stage-1/depth_margin_selection/runs/dms_train_mix_*",
             *(f":(exclude)scripts/stages/stage-1/depth_margin_selection/{f}" for f in
               ("inits.py", "mix_training.py", "tests/test_mix_training.py")),
             #: 2026-12-11 (maintainer): the margin-retention diagnostic, a measurement kind of its own (its design,
             #: logic, driver, test and proposal, its runs); nothing selected or trained, every record above unchanged
             ":(exclude)configs/stages/stage-1/depth_margin_selection/margin_diag_design.json",
             ":(exclude)logs/stages/stage-1/depth_margin_selection/plans/proposal_dms_margin_diag.json",
             ":(exclude)logs/stages/stage-1/depth_margin_selection/runs/dms_margin_diag_*",
             *(f":(exclude)scripts/stages/stage-1/depth_margin_selection/{f}" for f in
               ("margin_diag.py", "margin_diag_driver.py", "tests/test_margin_diag.py"))]
    for p in ("configs/stages/stage-1/depth_residual_selection", *drs,
              "logs/stages/stage-1/depth_residual_selection/inits", "logs/stages/stage-1/depth_residual_selection/plans",
              "logs/stages/stage-1/depth_residual_selection/runs", "logs/stages/stage-1/depth_residual_selection/results",
              "configs/stages/stage-1/depth_margin_selection", "scripts/stages/stage-1/depth_margin_selection",
              "logs/stages/stage-1/depth_margin_selection/inits", "logs/stages/stage-1/depth_margin_selection/plans",
              "logs/stages/stage-1/depth_margin_selection/runs", "src/aadistill/initialization/statistics/window_residual.py",
              "docs/stages/stage-1/depth_residual_selection"):
        assert _git("diff", "--quiet", BASE, "--", p, *seed2).returncode == 0, f"{p} changed"
    from stages.depth_merge import plan as PL
    for arm, logs in (("depth_residual", "depth_residual_selection"), ("depth_margin_grad", "depth_margin_selection"),
                      ("depth_margin_real", "depth_margin_selection")):
        doc = PL.derive(arm, REPO / f"logs/stages/stage-1/{logs}/inits/{arm}/init_record.json")
        assert PL.render(doc) == (REPO / f"logs/stages/stage-1/{logs}/plans/training_plan_{arm}.json").read_text(), arm
