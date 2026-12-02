"""P1 (depth reasoning importance): the probes and their verifiers, the frozen data, the analysis statistics, and the
driver end to end on a tiny CPU model (orchestration, persistence and resume; the numerics are the core's tests
and the GPU session's own checks)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_reasoning_importance import analysis as AN  # noqa: E402
from stages.depth_reasoning_importance import build_data as BDATA  # noqa: E402
from stages.depth_reasoning_importance import driver as DRV  # noqa: E402
from stages.depth_reasoning_importance import probes as P  # noqa: E402


# ---- the probes -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("fam", sorted(P.FAMILIES))
def test_every_family_is_deterministic_verified_and_its_verifier_rejects_swapped_candidates(fam):
    a = P.generate_family(fam, 12, 7)
    b = P.generate_family(fam, 12, 7)
    assert a == b and len({p["problem_id"] for p in a}) == 12
    f = P.FAMILIES[fam]
    for p in a:
        assert p["verifier"]["ok"] and p["correct"] != p["incorrect"]
        swapped = {**p, "correct": p["incorrect"], "incorrect": p["correct"]}
        assert not f.verify(swapped)["ok"], f"{fam}: the verifier accepted the swapped candidates"


@pytest.mark.parametrize("fam", sorted(P.FAMILIES))
def test_the_two_orders_differ_only_by_the_option_positions(fam):
    p = P.generate_family(fam, 1, 3)[0]
    a, b = P.render(p, "A").split("\n"), P.render(p, "B").split("\n")
    ia, ib = a.index(f"A. {p['correct']}"), b.index(f"A. {p['incorrect']}")
    assert ia == ib and a[ia + 1] == f"B. {p['incorrect']}" and b[ib + 1] == f"B. {p['correct']}"
    assert a[:ia] + a[ia + 2:] == b[:ib] + b[ib + 2:] and a[-1] == P.INSTRUCTION


def test_an_under_determined_problem_is_refused():
    """ind_affine: two examples that two rules of the declared space fit are not a valid problem."""
    p = P.generate_family("ind_affine@v1", 1, 3)[0]
    st = p["state"]
    weak = {**p, "state": {**st, "examples": st["examples"][:1]}}
    assert not P.verify_affine(weak)["ok"]


def test_measurement_and_validation_use_different_families_per_type():
    for dim in P.DIMENSIONS:
        fams = {f.split: f.family_id for f in P.FAMILIES.values() if f.dimension == dim}
        assert set(fams) == {"measurement", "validation"} and fams["measurement"] != fams["validation"]


# ---- the frozen data ----------------------------------------------------------------------------------------------

def _frozen():
    dd = REPO / json.loads(BDATA.DESIGN.read_text())["data"]["dir"]
    m = json.loads((dd / "manifest.json").read_text())
    items = [json.loads(x) for x in (dd / "items.jsonl").open()]
    return m, items


def test_the_frozen_data_is_pinned_by_the_design_and_balanced():
    d = json.loads(BDATA.DESIGN.read_text())
    dd = REPO / d["data"]["dir"]
    for n in ("manifest.json", "items.jsonl", "problems.jsonl"):
        assert hashlib.sha256((dd / n).read_bytes()).hexdigest() == d["data_identity"][n]
    m, items = _frozen()
    assert m["counts"]["problems"] == 512 and m["counts"]["items"] == 1024 and m["verifier"]["all_ok"]
    for key, v in m["counts"]["correct_label_by_split_pass"].items():
        assert v == {"A": 128, "B": 128}, key
    passes = {}
    for it in items:
        passes.setdefault(it["problem_id"], set()).add(it["pass"])
    assert all(v == {0, 1} for v in passes.values())          #: a problem's two orders are never in one pass
    assert m["isolation"]["problems_with_any_shared_8gram"] == 0
    assert all(x["overlap"] == {"content": 0, "prompt": 0} for x in m["isolation"]["eval_set_1_held_out_prompt_keys"])


def test_every_decision_precedes_its_own_label_in_its_packed_row():
    m, items = _frozen()
    by_id = {i["item_id"]: i for i in items}
    lab = m["prompt_protocol"]["label_token_ids"]
    assert lab == {"A": 362, "B": 425}                          #: ' A', ' B'
    for key, ps in m["materialization"]["passes"].items():
        for r, seq in enumerate(ps["rows"]):
            row = [t for iid, n, _ in seq for t in by_id[iid]["input_ids"][:n]]
            assert len(row) <= 8192
            for iid, n, final in seq:
                if final:
                    rr, c = ps["decisions"][iid]
                    it = by_id[iid]
                    assert rr == r and row[c] == 374                 #: ' is' of 'The correct option is'
                    assert row[c + 1] == it["positive_token_id"] == lab[it["correct_label"]]
            #: a problem's two orders are never in one row
            probs = [iid.split("|")[0] for iid, _, _ in seq]
            assert len(probs) == len(set(probs))


@pytest.mark.skipif(not (REPO / "artifacts/stages/stage-2/teacher_modes/state_eval_hybrid_v3/items.jsonl").is_file(),
                    reason="the isolation references are dev-box artifacts")
def test_the_committed_data_is_the_build():
    assert BDATA.main(["check"]) == 0


# ---- the statistics -----------------------------------------------------------------------------------------------

def test_rank_statistics():
    a = np.arange(10.0)
    assert AN.spearman(a, a) == pytest.approx(1) and AN.spearman(a, -a) == pytest.approx(-1)
    assert AN.kendall_tau_b(a, a) == pytest.approx(1) and AN.kendall_tau_b(a, -a) == pytest.approx(-1)
    x, y = [1, 2, 2, 3], [1, 3, 2, 4]
    assert AN.kendall_tau_b(x, y) == pytest.approx(5 / np.sqrt(5 * 6))       #: 5 concordant, 0 discordant, a tie
    assert list(AN.ranks([3, 1, 1, 2])) == [4, 1.5, 1.5, 3]


def test_top_k_and_regret():
    actual = np.array([5.0, 0.1, 3.0, 0.2, 9.0])
    grad = np.array([0.0, 4.0, 1.0, 0.5, 2.0])                  #: the gradient puts block 1 (truly best) 5th
    t = AN.top_k(grad, actual, 2)
    assert t["candidates"] == [0, 3] and not t["holds_least_damaging"]
    assert t["regret"] == pytest.approx(0.1) and t["gradient_rank_of_least_damaging"] == 5
    assert AN.order_ascending([1.0, 1.0, 0.0]) == [2, 0, 1]      #: ties to the lower block


# ---- the driver end to end (tiny CPU model) -------------------------------------------------------------------------

LAB = {"A": 50, "B": 51}


def _fake_ids(text: str, label: str) -> list[int]:
    """prompt tokens, the answer prefix (41..44), the label, the end (45, 46)"""
    h = hashlib.sha256(text.encode()).digest()
    return [1 + b % 40 for b in h[:10]] + [41, 42, 43, 44, LAB[label], 45, 46]


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=48, num_attention_heads=4,
                                         num_key_value_heads=2, head_dim=8, num_hidden_layers=3,
                                         max_position_embeddings=256, use_cache=False)).float().eval()
    problems = []
    for fam in P.FAMILIES:
        problems += P.generate_family(fam, 2, 5)
    passes = BDATA.assign_passes(problems)
    items = []
    for p in problems:
        for lab in ("A", "B"):
            ids = _fake_ids(P.render(p, lab), lab)
            items.append({"item_id": f"{p['problem_id']}|{lab}", "problem_id": p["problem_id"],
                          "group_id": p["group_id"], "family_id": p["family_id"], "dimension": p["dimension"],
                          "split": p["split"], "correct_label": lab, "pass": passes[p["problem_id"]][lab],
                          "prompt_text": P.render(p, lab), "n_tokens": len(ids), "decision_position": len(ids) - 4,
                          "positive_token_id": LAB[lab], "negative_token_id": LAB["B" if lab == "A" else "A"],
                          "input_ids": ids})
    d = json.loads(BDATA.DESIGN.read_text())
    d["teacher"].update(n_blocks=3, dtype="float32", attention="sdpa")
    d["forward_context"]["sequence_length"] = 40                #: fragments and several rows per pass
    d["taylor_check"]["eps"] = [0.5]
    d["metric"]["candidate_sets"]["K"] = [1, 2]
    d["metric"]["bootstrap_B"] = 20
    mat = BDATA.materialize(items, d)
    dd = tmp_path / "data"
    dd.mkdir()
    (dd / "problems.jsonl").write_text("".join(json.dumps(p) + "\n" for p in problems))
    (dd / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    (dd / "manifest.json").write_text(json.dumps({"materialization": mat,
                                                  "prompt_protocol": {"label_token_ids": LAB}}))
    d["data"]["dir"] = str(dd)
    d["data_identity"] = {n: hashlib.sha256((dd / n).read_bytes()).hexdigest()
                          for n in ("manifest.json", "items.jsonl", "problems.jsonl")}
    design = tmp_path / "design.json"
    design.write_text(json.dumps(d))
    monkeypatch.setattr(DRV, "DESIGN", design)
    monkeypatch.setattr(AN, "DESIGN", design)
    monkeypatch.setattr(BDATA, "render_ids", lambda tok, text, label: _fake_ids(text, label))
    #: the tiny random model answers nothing: the readout gate is exercised by its own test, here it is open
    d["readout_gate"] = {"p_labels_mean_min": 0.0, "top1_label_rate_min": 0.0}
    design.write_text(json.dumps(d))
    import aadistill.models.teacher as T
    monkeypatch.setattr(T, "load_teacher", lambda *a, **k: (model, object(), {"tiny": True}))
    #: the pod's process starts with an EMPTY adapter registry (the repository conftest fills it for tests): the
    #: driver must register what it resolves itself -- attempt 1 died on exactly this
    from aadistill.initialization.specs.arch import DEFAULT_REGISTRY
    monkeypatch.setattr(DEFAULT_REGISTRY, "_adapters", {})
    return tmp_path


def test_the_driver_runs_every_unit_persists_them_and_resumes_without_remeasuring(tiny):
    out, status = tiny / "out", tiny / "status"
    assert DRV.main(["--out", str(out), "--work", str(tiny / "w"), "--status", str(status), "--device", "cpu",
                     "--run-id", "t1"]) == 0
    rep = json.loads((out / "report.json").read_text())
    assert rep["status"] == "COMPLETE" and not rep["missing"]
    units = sorted(p.stem for p in (out / "records/units").glob("*.json"))
    assert len(units) == 1 + 2 + 3 + 3
    g = json.loads((out / "records/units/grad__measurement.json").read_text())
    assert all(g["checks"]["recompute_equal_by_row"].values())
    assert g["checks"]["margins_vs_teacher_max_abs"] < 1e-5
    d0 = json.loads((out / "records/units/delete__00.json").read_text())
    assert d0["checks"]["bypass_equals_scaled_alpha_zero"]
    assert "MARKER:ALL_DONE" in status.read_text()
    #: a later attempt from the secured records: only the missing unit runs, the rest are kept
    out2 = tiny / "out2"
    import shutil
    shutil.copytree(out / "records", tiny / "secured/records")
    (tiny / "secured/records/units/delete__02.json").unlink()
    assert DRV.main(["--out", str(out2), "--work", str(tiny / "w2"), "--status", str(tiny / "s2"), "--device", "cpu",
                     "--run-id", "t2", "--resume", str(tiny / "secured")]) == 0
    rep2 = json.loads((out2 / "report.json").read_text())
    measured = sorted(u for u, x in rep2["units"].items() if not x.get("resumed"))
    assert measured == ["delete__02"] and rep2["status"] == "COMPLETE"
    assert rep2["units"]["teacher"]["max_abs_margin_diff_vs_recorded"] == 0.0     #: the teacher reproduced
    assert json.loads((out2 / "records/units/grad__validation.json").read_text())["run_id"] == "t1"
    #: and the analysis reads them
    res = AN.analyse(out2 / "records/units")
    m = res["sets"]["measurement"]
    assert set(m["agreement"]["top_k"]) == {"1", "2"} and len(m["per_block"]["gradient"]) == 3
    assert m["taylor"]["0.5"]["spearman_vs_gradient"] is not None


def test_the_driver_stops_at_the_readout_gate_before_any_gradient(tiny):
    d = json.loads(DRV.DESIGN.read_text())
    d["readout_gate"] = {"p_labels_mean_min": 0.99, "top1_label_rate_min": 0.99}
    DRV.DESIGN.write_text(json.dumps(d))
    out = tiny / "out"
    assert DRV.main(["--out", str(out), "--work", str(tiny / "w"), "--status", str(tiny / "s"), "--device",
                     "cpu"]) == 1
    assert "READOUT_INVALID" in json.loads((out / "error.json").read_text())["error"]
    assert (out / "records/units/teacher.json").is_file() and (out / "records/readout_gate.json").is_file()
    assert not list((out / "records/units").glob("grad__*.json"))
    assert "MARKER:READOUT_INVALID" in (tiny / "s").read_text()


def test_the_driver_refuses_other_data_bytes(tiny):
    d = json.loads(DRV.DESIGN.read_text())
    d["data_identity"]["items.jsonl"] = "0" * 64
    DRV.DESIGN.write_text(json.dumps(d))
    out = tiny / "out"
    assert DRV.main(["--out", str(out), "--work", str(tiny / "w"), "--status", str(tiny / "s"), "--device",
                     "cpu"]) == 1
    assert "not the design's" in json.loads((out / "error.json").read_text())["error"]
