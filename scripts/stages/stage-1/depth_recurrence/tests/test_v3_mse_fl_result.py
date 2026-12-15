"""Phase B's result script (`fl_b_result`): its comparison engine is V3-MSE-R's, generalized to four units and the
design's pairs; the blocks it reads are the longest-executed one and the endpoints of each schedule."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from stages.depth_recurrence import fl_b_result as F

REPO = Path(__file__).resolve().parents[5]


def test_the_pairs_are_the_design_s_three_comparisons_then_each_fl_arm_against_r():
    want = [tuple(x["pair"]) for x in F.design()["analysis"]["comparisons"]]
    label = {"depth_loop_rfl_mse-s20260726": "RFL", "depth_loop_ufl_mse-s20260726": "UFL",
             "depth_loop_real_mse-s20260726": "V3"}
    assert [(label[a], label[b]) for a, b in want] == list(F.PAIRS[:3])
    assert F.PAIRS[3:] == (("RFL", "R"), ("UFL", "R"))


def test_an_fl_arm_without_a_committed_final_is_refused(tmp_path):
    (tmp_path / "logs/stages/stage-1/depth_recurrence/runs").mkdir(parents=True)
    with pytest.raises(F.ResultError, match="exactly one completed final"):
        F.fl_unit("depth_loop_rfl_mse", tmp_path)


def test_an_fl_arm_is_read_from_the_run_that_holds_its_evaluations(tmp_path):
    runs = tmp_path / "logs/stages/stage-1/depth_recurrence/runs"
    unit = "depth_loop_ufl_mse-s20260726"
    fin = {"verified": True, "files_sha256": {"model.safetensors": "a" * 64}}
    for run, evals in (("v3_mse_fl_train_20261215_000001", False), ("v3_mse_fl_train_20261216_000002", True)):
        d = runs / run / "evidence/depth_loop_ufl_mse" / unit
        d.mkdir(parents=True)
        (d / "final.json").write_text(json.dumps(fin))
        if evals:
            for sub in F.DIRS.values():
                (d / sub).mkdir()
    got = F.fl_unit("depth_loop_ufl_mse", tmp_path)
    assert got["training_run"] == "v3_mse_fl_train_20261216_000002" and got["final_sha256"] == "a" * 64
    assert str(got["store"]).endswith("v3_mse_fl_train_20261216_000002/store/out/depth_loop_ufl_mse")
    assert got["runs_holding_the_final"] == ["v3_mse_fl_train_20261215_000001", "v3_mse_fl_train_20261216_000002"]
    other = runs / "v3_mse_fl_train_20261215_000001/evidence/depth_loop_ufl_mse" / unit / "final.json"
    other.write_text(json.dumps({**fin, "files_sha256": {"model.safetensors": "b" * 64}}))
    with pytest.raises(F.ResultError, match="found 2"):
        F.fl_unit("depth_loop_ufl_mse", tmp_path)


def test_the_blocks_read_are_the_longest_and_the_endpoints():
    sched = [0, 0, 1, 2, 2, 2, 3]
    train = {"validation": [{"step": 0, "state_probe": {str(p): {"rel_sq_err": 1.0 + p, "cosine": 0.5,
                                                                 "student_norm": 1.0, "teacher_norm": 1.0}
                                                        for p in range(7)}}]}
    got = F.blocks_of_interest(train, {"nodes": []}, sched)
    assert set(got) == {"0", "2", "3"}
    assert got["2"]["role"] == "longest" and got["2"]["executions"] == 3
    assert got["2"]["probe"][0]["error_trend"]["monotone_increasing"]
    assert got["0"]["role"].strip() == "endpoint" and got["3"] == {"logical_layers": [6], "executions": 1,
                                                                   "role": "endpoint"}


def test_each_fl_schedule_is_its_init_record_s():
    from stages.depth_recurrence import v3_mse_fl as FL
    us = {k: {"arm": a} for a, k in F.KEYS.items()}
    st = F.structure(us)
    for a, k in F.KEYS.items():
        rec = FL.read_json(FL.init_record_path(a))
        assert st[k]["layer_to_block"] == rec["execution"]["layer_to_block"] and st[k]["logical_layers"] == 36
        assert st[k]["parameter_blocks"] == 16
    assert st["R"]["logical_block_executions_per_token"] == 16
