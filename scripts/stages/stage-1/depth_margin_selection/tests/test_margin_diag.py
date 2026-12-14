"""The margin-retention diagnostic (maintainer 2026-12-11) at $0: the per-item scorer reads exactly what the
selection's scorer reads, the per-item split adds up to J, the loaded model is checked tensor for tensor against its
file, a record's verdicts are derived again (and refuse what they must), the deadline stop keeps every measured model
and a resume measures only the rest, the analysis' arithmetic, the design re-derives from its records, and the session
passes the billed window's deadline only to a kind that takes it. CUDA numerics, the real models and the relay are the
pod's to show."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    sys.path.insert(0, str(REPO / _p))

from aadistill.initialization.adapters import register_builtin_adapters  # noqa: E402
from aadistill.initialization.specs.arch import get_adapter  # noqa: E402
from aadistill.initialization.statistics.response_margin import Branch, ScoredResponse  # noqa: E402
from stages.depth_margin_selection import margin_diag as MD  # noqa: E402
from stages.depth_margin_selection import margin_diag_driver as DD  # noqa: E402
from stages.depth_margin_selection import mix_driver as MXD  # noqa: E402
from stages.depth_margin_selection.driver import Status  # noqa: E402
from stages.depth_margin_selection.rows import RowSpec  # noqa: E402

register_builtin_adapters()
ADAPTER = get_adapter("qwen3")
V = 48
CONS = {"cross_execution_abs": 5e-05, "decomposition_rel": 1e-12}


def _model(layers=4, dtype=torch.float64):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(11)
    cfg = Qwen3Config(vocab_size=V, hidden_size=32, intermediate_size=48, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, num_hidden_layers=layers, tie_word_embeddings=True,
                      max_position_embeddings=128, use_cache=False, attn_implementation="sdpa")
    m = Qwen3ForCausalLM(cfg).to(dtype).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _specs():
    """Three rows, two items per row; the second item's responses both branches (a derived positive), the first's
    positive the row's own continuation; the last row repeats item 0 as a fragment (two placements of one item)."""
    g = torch.Generator().manual_seed(3)
    specs, n = [], {}
    for row in range(3):
        ids = torch.randint(0, V, (24,), generator=g).tolist()
        br = [Branch(start=5, tokens=tuple(torch.randint(0, V, (2,), generator=g).tolist())),
              Branch(start=13, tokens=tuple(torch.randint(0, V, (3,), generator=g).tolist())),
              Branch(start=13, tokens=tuple(torch.randint(0, V, (6,), generator=g).tolist()))]
        resp = [ScoredResponse(row_targets=tuple(range(4, 9))),
                ScoredResponse(row_targets=(4,), branch=0, branch_targets=(0, 1)),
                ScoredResponse(branch=1, branch_targets=(0, 1, 2)),
                ScoredResponse(branch=2, branch_targets=tuple(range(6)))]
        a, b = (0, 4) if row == 2 else (2 * row, 2 * row + 1)          #: items 0..4, item 0 placed twice
        own = [(a, +1), (a, -1), (b, +1), (b, -1)]
        for o, r in zip(own, resp):
            n[o] = n.get(o, 0) + r.n
        specs.append(RowSpec(ids=ids, branches=br, responses=resp, owners=own))
    items = sorted({i for sp in specs for i, _s in sp.owners})
    w = {i: 1.0 / len(items) for i in items}
    coef = {(i, s): s * w[i] / c for (i, s), c in n.items()}
    return specs, coef, w, n, [{"item_id": f"it{i}"} for i in items]


def test_the_per_item_scorer_reads_exactly_what_the_selection_scorer_reads():
    specs, coef, w, n, items = _specs()
    m = _model()
    ref = MXD.MixScorer(ADAPTER, m, specs, coef).measure()
    sc = DD.DiagScorer(ADAPTER, m, specs, coef)
    r1, one = sc.measure_items()
    r2, two = sc.measure_items()
    assert all(r1[k] == ref[k] for k in ("J", "P", "Q", "A"))              #: the same sums in the same order
    assert all(r1[k] == r2[k] for k in ("J", "P", "Q", "A")) and one["sums"] == two["sums"]
    assert dict(sc.n) == n                                                  #: placements pooled per (item, sign)
    rows = DD.per_item(items, w, sc.n, one, two)
    assert math.fsum(x["t_pos"] + x["t_neg"] for x in rows) == pytest.approx(r1["J"], abs=1e-12 * r1["A"])
    assert math.fsum(x["w"] * x["s_pos"] for x in rows) == pytest.approx(r1["P"], abs=1e-12)
    assert math.fsum(x["w"] * x["s_neg"] for x in rows) == pytest.approx(r1["Q"], abs=1e-12)
    #: item 0 has two placements: its score is the pooled sum over the pooled count, not a mean of means
    x0 = rows[0]
    assert x0["n_pos"] == 10 and x0["s_pos"] == x0["sum_pos"] / 10 and all(x["repeat_equal"] for x in rows)


def test_the_identity_check_reads_the_file_cast_to_bf16(tmp_path):
    """A float32 final as training saves it (the CausalLM's names, the head tied and not stored): the standalone
    load casts it to bf16 and every tensor equals its file's cast. What the check exists for -- a load that does not
    read the file faithfully (the file's identity is its sha256, checked at the fetch) -- is caught: a tensor the
    file lacks (left at its random initialization by the loader) and a loaded tensor that differs from the file."""
    from safetensors.torch import load_file, save_file
    m = _model(dtype=torch.float32)
    d = tmp_path / "final"
    m.save_pretrained(str(d), safe_serialization=True)
    got = MXD.load_standalone(ADAPTER, d, "cpu")
    ident = DD.identity({"stage": "init"}, d, got)
    assert ident["tensors_equal_file_bf16"] and ident["tied_head"] and ident["loaded_dtype"] == "torch.bfloat16"
    assert ident["file_dtypes"] == ["torch.float32"] and ident["n_layers"] == 4 and ident["tensors"] == 46
    k = next(x for x in got.state_dict() if "mlp.down_proj" in x)
    with torch.no_grad():
        got.get_parameter(k).add_(1)
    assert not DD.identity({"stage": "init"}, d, got)["tensors_equal_file_bf16"]
    t = load_file(str(d / "model.safetensors"))
    t.pop(k)
    save_file(t, str(d / "model.safetensors"), metadata={"format": "pt"})
    got = MXD.load_standalone(ADAPTER, d, "cpu")
    bad = DD.identity({"stage": "init"}, d, got)
    assert not bad["tensors_equal_file_bf16"] and bad["missing"] == [k]


def test_the_identity_check_reads_an_init_as_inits_build_writes_it(tmp_path):
    """An untrained init holds the INNER model's names (no ``model.`` prefix, no head: `inits.build`), in bf16."""
    from safetensors.torch import load_file
    from stages.depth_margin_selection import inits as I
    teacher = _model(layers=6, dtype=torch.bfloat16)
    I.build(ADAPTER, teacher, [0, 2, 3, 5], tmp_path / "init", seed=0)
    assert not any(x.startswith("model.") for x in load_file(str(tmp_path / "init" / "model.safetensors")))
    got = MXD.load_standalone(ADAPTER, tmp_path / "init", "cpu")
    ident = DD.identity({"stage": "init"}, tmp_path / "init", got)
    assert ident["tensors_equal_file_bf16"] and ident["file_dtypes"] == ["torch.bfloat16"] and ident["n_layers"] == 4


# ---- a record's verdicts --------------------------------------------------------------------------------------------

def _record(m: dict, w: dict[int, float], p_ref: float, q_ref: float, n_items: int) -> dict:
    """A record whose per-item terms sum to the reading exactly as the driver writes them."""
    rows = []
    for i in range(n_items):
        sp, sn = p_ref, q_ref
        rows.append({"i": i, "item_id": f"it{i}", "w": w[i], "n_pos": 3, "n_neg": 4, "sum_pos": 3 * sp,
                     "sum_neg": 4 * sn, "s_pos": sp, "s_neg": sn, "t_pos": w[i] * sp, "t_neg": -w[i] * sn,
                     "repeat_equal": True})
    P = math.fsum(x["t_pos"] for x in rows)
    Q = -math.fsum(x["t_neg"] for x in rows)
    J = math.fsum(x["t_pos"] + x["t_neg"] for x in rows)
    A = math.fsum(abs(x["t_pos"]) + abs(x["t_neg"]) for x in rows)
    r = {"J": J, "P": P, "Q": Q, "A": A, "seconds": 1.0}
    ident = {"n_layers": 16, "num_parameters": 2003851776, "tensors_equal_file_bf16": True}
    if m["stage"] == "final":
        ident["run_completion"] = {"completed_all_steps": True}
    return {"key": m["key"], "files_sha256": m["source"]["files_sha256"], "identity": ident, "readings": [r, dict(r)],
            "items": rows}


def _m(key="R_init", stage="init", ref=None):
    return {"key": key, "stage": stage, "source": {"files_sha256": {"model.safetensors": "ab" * 32}},
            "reference_reading": ref}


def test_a_record_is_valid_only_when_every_verdict_re_derives():
    n = 6
    w = {i: 1 / n for i in range(n)}
    m = _m(ref={"J": 0.5, "P": -1.0, "Q": -1.5})
    rec = _record(m, w, -1.0, -1.5, n)
    assert MD.model_problems(rec, m, CONS, n) == []
    bad = json.loads(json.dumps(rec))
    bad["readings"][1]["J"] += 1e-15
    assert "the two readings differ" in MD.model_problems(bad, m, CONS, n)
    bad = json.loads(json.dumps(rec))
    bad["items"].pop()
    assert MD.model_problems(bad, m, CONS, n)
    bad = json.loads(json.dumps(rec))
    bad["items"][2]["repeat_equal"] = False
    assert MD.model_problems(bad, m, CONS, n)
    bad = json.loads(json.dumps(rec))
    bad["identity"]["tensors_equal_file_bf16"] = False
    assert MD.model_problems(bad, m, CONS, n)
    far = _m(ref={"J": 0.5, "P": -1.0 + 6e-5, "Q": -1.5})                   #: P outside the cross-execution bound
    assert any("is not the recorded" in b for b in MD.model_problems(rec, far, CONS, n))
    fin = _m("R_s20260726", "final")
    rf = _record(fin, w, -0.5, -0.9, n)
    assert MD.model_problems(rf, fin, CONS, n) == []
    rf["identity"]["run_completion"]["completed_all_steps"] = False
    assert MD.model_problems(rf, fin, CONS, n)
    bad = json.loads(json.dumps(rec))
    bad["readings"][0]["J"] = float("nan")
    assert MD.model_problems(bad, m, CONS, n)


# ---- the deadline and the resume ------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def materialized():
    from stages.depth_margin_selection import rows as R
    from stages.depth_margin_selection.driver import frozen_path
    return R.materialize(frozen_path(), formal=True)


def test_a_deadline_stop_keeps_the_measured_models_and_a_resume_measures_only_the_rest(tmp_path, monkeypatch,
                                                                                       materialized):
    items, _specs2, _coef, w, _summary = materialized
    d = MD.design()
    fetched, measured = [], []
    clock = {"t": 1_000_000.0}

    def fake_fetch(m, work, timeout_s):
        fetched.append(m["key"])
        clock["t"] += 60.0
        return {"dir": Path(work) / m["key"], "seconds": 60.0, "bytes": 4.0e9, "files": {}}

    def fake_measure(m, adapter, specs, coef, its, ww, dd, device, sel, ctx, cons):
        measured.append(m["key"])
        ref = m.get("reference_reading") or {"P": -0.8, "Q": -0.9}
        rec = _record(m, ww, ref["P"], ref["Q"], len(its))
        for x, it in zip(rec["items"], its):
            x["item_id"] = it["item_id"]
        clock["t"] += 240.0
        return rec
    monkeypatch.setattr(DD, "fetch", fake_fetch)
    monkeypatch.setattr(DD, "measure", fake_measure)
    out, work = tmp_path / "out", tmp_path / "w"
    #: room for two models at the measured 4e9 B / 60 s: the third is refused before its fetch
    deadline = clock["t"] + DD.RESERVE_S + 2 * (60 + 240) + 10 + 4.0e9 / DD.FIRST_RATE_BYTES_PER_S - 60
    rec = DD.run(out, work, "cpu", Status(tmp_path / "st"), "t1", deadline, clock=lambda: clock["t"])
    assert rec["status"] == "STOPPED_DEADLINE" and fetched == measured == ["R_init", "mix_init"]
    #: the runner's teardown gate reads the session-level report (`reasoning_inheritance.launch.products_secured`)
    assert json.loads((out / "report.json").read_text())["status"] == "STOPPED_DEADLINE"
    assert sorted(p.name for p in MD.records_dir(out).glob("*.json")) == ["R_init.json", "mix_init.json", "stop.json"]
    #: the restored records are reused (never re-measured); only the rest is fetched
    out2 = tmp_path / "out2"
    assert DD.restore(out, out2) == ["R_init.json", "mix_init.json"]
    fetched.clear(), measured.clear()
    rec = DD.run(out2, work, "cpu", Status(tmp_path / "st2"), "t2", None, clock=lambda: clock["t"])
    assert rec["status"] == "COMPLETE" and fetched == [m["key"] for m in d["models"][2:]]
    assert (out2 / "report.json").read_bytes() == (MD.records_dir(out2).parent / "report.json").read_bytes()
    assert [rec["models"][m["key"]]["status"] for m in d["models"]] == ["RESTORED"] * 2 + ["MEASURED"] * 3
    assert MD.completion_problems(out2) == {}
    assert set(MD.completion_problems(out)) == {"report", "model:R_s20260726", "model:R_s20260801",
                                                "model:mix_s20260726"}


# ---- the analysis ---------------------------------------------------------------------------------------------------

def _meta():
    return [{"i": 0, "item_id": "a", "pair_type": "correct_vs_wrong", "domain": "d1", "mode": "H-T", "subtype": "s1",
             "contrast": "c1", "positive_source": "original", "task": "t0"},
            {"i": 1, "item_id": "b", "pair_type": "correct_vs_wrong", "domain": "d1", "mode": "H-N", "subtype": "s1",
             "contrast": "c1", "positive_source": "original", "task": "t0"},
            {"i": 2, "item_id": "c", "pair_type": "wrong_vs_wrong", "domain": "d2", "mode": "H-N", "subtype": "s2",
             "contrast": "c2", "positive_source": "derived", "task": "t1"},
            {"i": 3, "item_id": "d", "pair_type": "correct_vs_wrong", "domain": "d2", "mode": "H-N", "subtype": "s2",
             "contrast": "c2", "positive_source": "original", "task": "t2"}]


def _rec(s):
    return {"readings": [{"J": 0.0}], "items": [{"i": i, "s_pos": a, "s_neg": b} for i, (a, b) in enumerate(s)]}


def test_the_analysis_arithmetic():
    meta, w = _meta(), {0: 0.1, 1: 0.2, 2: 0.3, 3: 0.4}
    a = _rec([(-1.0, -2.0), (-1.0, -0.5), (-3.0, -3.0), (-0.5, -1.5)])          #: margins +1, -0.5, 0, +1
    b = _rec([(-2.0, -1.0), (-1.0, -2.0), (-3.0, -3.5), (-0.6, -1.5)])          #: margins -1, +1, +0.5, +0.9
    s = MD.model_summary(a, meta, w)
    assert s["P"] == pytest.approx(0.1 * -1 + 0.2 * -1 + 0.3 * -3 + 0.4 * -0.5)
    assert s["J"] == pytest.approx(0.1 * 1 + 0.2 * -0.5 + 0 + 0.4 * 1)
    assert (s["wins"], s["ties"], s["losses"]) == (2, 1, 1) and s["A_pref"] == pytest.approx(0.5)
    assert s["A_pref_unweighted"] == 0.5 and s["margin_quantiles"]["q50"] == pytest.approx(0.5)
    assert s["by"]["pair_class"]["other_strict_preference"]["n"] == 1
    assert math.fsum(g["J_share"] for g in s["by"]["domain"].values()) == pytest.approx(s["J_share"])
    c = MD.contrast(a, b, meta, w, boot=True)
    assert c["J"]["estimate"] == pytest.approx(s["J"] - MD.model_summary(b, meta, w)["J"])
    assert c["J"]["estimate"] == pytest.approx(c["P"]["estimate"] - c["Q"]["estimate"])
    assert c["flips"]["pos_to_neg"] == 1 and c["flips"]["neg_to_pos"] == 1      #: items 1 and 0
    assert c["flips"]["all"]["+1->+0"] == 1                                    #: item 2 became a tie
    assert math.fsum(v["dJ_share"] for v in c["by"]["pair_type"].values()) == pytest.approx(c["J"]["estimate"])
    lo, hi = c["J"]["ci95"]
    assert lo <= c["J"]["estimate"] <= hi
    top = c["concentration"]["top10"]                       #: w dm: +0.2, -0.3, -0.15, +0.04 -> item 1 first
    assert [x["i"] for x in top] == [1, 0, 2, 3] and c["concentration"]["dJ_without_top"]["1"] == pytest.approx(
        c["J"]["estimate"] - top[0]["contribution"])


# ---- registration ---------------------------------------------------------------------------------------------------

def test_the_design_re_derives_from_its_records():
    """Re-derived from the records it names. A finals record a verified relocation rewrote after the design (maintainer
    brief 2026-12-15: R's seed-20260801 final moved to the dev box) differs only in its own sha256 and where the final
    is kept now, and holds only through those recorded relocation steps (`shared.artifact_location`)."""
    from shared import artifact_location as AL
    d = MD.design()
    again = MD.design_doc()
    for m, n in zip(d["models"], again["models"]):
        src, now = m["source"], n["source"]
        if src.get("record_sha256") != now.get("record_sha256"):
            assert AL.follows(MD.REPO, src["record"], src["record_sha256"])["holds"], m["key"]
            assert (now["kept_on"], src["kept_on"]) == ("dev_box", "relay"), m["key"]
            n["source"] = {**now, "record_sha256": src["record_sha256"], "kept_on": src["kept_on"]}
    assert again == d
    assert [m["key"] for m in d["models"]] == [k for k, *_ in MD.MODELS]
    assert [m["stage"] for m in d["models"]] == ["init", "init", "final", "final", "final"]
    assert all(m["reference_reading"] for m in d["models"][:2]) and not any(m["reference_reading"]
                                                                            for m in d["models"][2:])
    #: the inits' references are the selection's standalone readings
    assert d["models"][0]["reference_reading"]["J"] == 0.09427410996121227
    assert d["models"][1]["reference_reading"]["J"] == 0.10824472996808909
    assert d["consistency"] == {"cross_execution_abs": 5e-05, "decomposition_rel": 1e-12}
    want = {"R_s20260726": "e8b05426", "R_s20260801": "c3e85848", "mix_s20260726": "e43e1229",
            "R_init": "a16c81ad", "mix_init": "71a5930d"}
    assert {m["key"]: m["source"]["files_sha256"]["model.safetensors"][:8] for m in d["models"]} == want


def test_the_real_driver_output_passes_the_teardown_gate(tmp_path, monkeypatch, materialized):
    """Attempt 1 (dms_margin_diag_20261210_182726): the gate held the pod because ``store/out/report.json`` -- a file
    `products_secured` requires -- was not written. Here the driver runs (its GPU reads stubbed) into the paths the
    session gives it on the pod, and the runner's real gate is called on that output: it must pass on a COMPLETE run
    and refuse once the session-level report is gone (the mutation of attempt 1)."""
    from stages.depth_margin_selection import launch as L
    from stages.depth_merge.tests.gate_harness import LocalPod, pod_path, teardown_gate
    from shared import study_engineering as SE
    items, _specs2, _coef, w, _summary = materialized

    def fake_fetch(m, work, timeout_s):
        return {"dir": Path(work) / m["key"], "seconds": 1.0, "bytes": 1.0, "files": {}}

    def fake_measure(m, adapter, specs, coef, its, ww, dd, device, sel, ctx, cons):
        ref = m.get("reference_reading") or {"P": -0.8, "Q": -0.9}
        rec = _record(m, ww, ref["P"], ref["Q"], len(its))
        for x, it in zip(rec["items"], its):
            x["item_id"] = it["item_id"]
        return rec
    monkeypatch.setattr(DD, "fetch", fake_fetch)
    monkeypatch.setattr(DD, "measure", fake_measure)
    launch, run_id = L.launch_spec(L.DIAG, minutes=30), "dms_margin_diag_test"
    pod = LocalPod(tmp_path / "pod")
    out = pod_path(pod, SE.evidence_dir(launch, run_id))
    status = pod_path(pod, launch.status())
    #: the driver's entry point, with the arguments the session gives it (`depth_merge.session.command`)
    rc = DD.main(["--run-id", run_id, "--out", str(out), "--work", str(tmp_path / "w"), "--status", str(status),
                  "--device", "cpu"])
    assert rc == 0 and "MARKER:ALL_DONE" in status.read_text()
    ok, why, ctx = teardown_gate(monkeypatch, launch, run_id, pod, tmp_path / "scr")
    assert ok, why
    assert MD.completion_problems(tmp_path / "scr" / "store" / "out") == {}
    #: the mutation: without the session-level report the gate refuses, whatever else is secured
    (out / "report.json").unlink()
    ok2, why2, _ = teardown_gate(monkeypatch, launch, run_id, pod, tmp_path / "scr2")
    assert not ok2 and "not all finished work is secured" in why2


def test_the_session_passes_the_deadline_only_to_a_kind_that_takes_it():
    from stages.depth_margin_selection import launch as L
    from stages.depth_merge import session as S
    ctx = SimpleNamespace(args=SimpleNamespace(run_id="x", dry_run=True),
                          evidence={"billed_window_deadline_utc": "2026-12-11T05:00:00Z"})
    diag = S.command(L.VARIANT, L.launch_spec(L.DIAG, minutes=30), L.DIAG, None, ctx, None)
    mix = S.command(L.VARIANT, L.launch_spec(L.MIX, minutes=30), L.MIX, None, ctx, None)
    assert "margin_diag_driver.py" in diag and "--session-deadline-utc 2026-12-11T05:00:00Z" in diag
    assert "mix_driver.py" in mix and "--session-deadline-utc" not in mix
    ck = L.VARIANT.custom[L.DIAG]
    assert ck.takes_deadline and ck.relay_need_bytes == 0 and L.DIAG_DESIGN in L.VARIANT.kind_files[L.DIAG]
    assert {"scripts/stages/stage-1/depth_margin_selection/margin_diag.py",
            "scripts/stages/stage-1/depth_margin_selection/margin_diag_driver.py"} <= set(L.SCRIPTS)
    from datetime import datetime, timezone
    assert DD._deadline("2026-12-11T05:00:00Z") == datetime(2026, 12, 11, 5, tzinfo=timezone.utc).timestamp()
    assert DD._deadline(None) is None
