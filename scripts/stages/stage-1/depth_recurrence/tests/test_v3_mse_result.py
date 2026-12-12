"""V3-MSE-R's result script (`v3_mse_result`), on its fast parts: R's committed training log, the gradient monitor's
nodes with the reused step 0, block 14's per-execution trends, the decoding and KV-cache readers on both generation
record layouts, and the registration's refusal before a final exists. The eval-set-1 comparison is
`mix_training.run`'s, exercised there and on the real sets."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from stages.depth_recurrence import v3_mse_result as V
from stages.depth_recurrence import v3_mse_training as VT


def test_rs_training_log_reads_whole():
    c = VT.read_json(VT.DESIGN)["comparator"]
    t = V.training(V.REPO / c["evidence_dir"])
    assert t["logged_steps"] == 970 and t["steps"] == 9701 and len(t["validation"]) == 10
    assert t["validation"][0]["step"] == 0 and t["validation"][-1]["step"] == 9701
    assert 4 < t["step_seconds"]["median"] < 6 and len(t["windows"]) == 10


def _monitor_log(tmp: Path, steps: list[int]) -> Path:
    s0 = VT.read_json(V.REPO / V.rel(V.STEP0))
    ev = tmp / "unit"
    (ev / "train").mkdir(parents=True)
    rows = [{"event": "gradient_monitor", "step": s, "seconds": 39.0, "weight": 2.5,
             "memory": {"raised_the_peak": False}, "batches": s0["batches"]} for s in steps]
    (ev / "train/train_log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return ev


def test_the_monitor_puts_step_0_beside_the_training_nodes_and_block_14_has_nine_executions(tmp_path):
    ev = _monitor_log(tmp_path, [100, 1212])
    m = V.monitor(ev)
    assert [n["step"] for n in m["nodes"]] == [0, 100, 1212]
    assert m["nodes"][0]["source"].endswith("v3_mse_monitor_step0.json") and m["overhead"]["seconds"] == [39.0, 39.0]
    assert {s["batch"] for s in m["summary"]} == {"diag_step_00000", "diag_step_04850"}
    sched = VT.read_json(VT.INIT_RECORD)["execution"]["layer_to_block"]
    probe = {str(p): {"rel_sq_err": 1.0 + p, "cosine": 1.0 / (1 + p), "student_norm": 2.0, "teacher_norm": 1.0}
             for p in range(36)}
    b = V.block14({"validation": [{"step": 0, "state_probe": probe}]}, m, sched)
    assert b["logical_layers"] == list(range(24, 33)) and b["executions"] == 9
    assert b["probe"][0]["error_trend"]["monotone_increasing"] and b["probe"][0]["error_trend"]["of"] == 8
    #: at R's untrained init (the diagnostic's records), block 14's error grows over its executions
    assert all(n["error_trend"]["increasing_steps"] >= 6 for n in b["monitor"] if n["step"] == 0)


def test_decoding_and_kv_cache_read_both_record_layouts(tmp_path):
    st = tmp_path / "store"
    for sub in V.DIRS.values():
        g = st / f"x-s{V.SEED}" / sub / "generations"
        g.mkdir(parents=True)
        (g / "fluid_reasoning_720__dev_v1.jsonl").write_text(json.dumps({"turns": [
            {"generated_tokens": 100, "seconds": 11.0, "ttft_seconds": 1.0},
            {"generated_tokens": 300, "seconds": 31.0, "ttft_seconds": 1.0}]}) + "\n")
        (g / "fluid_reasoning_720__dev_v1.summary.json").write_text(json.dumps({"runs": [{"seconds": 20.0}]}))
        (g / "stage3_capability_846__gsm8k.jsonl").write_text(
            json.dumps({"generated_tokens": 50, "seconds": 6.0, "ttft_seconds": 1.0}) + "\n")
        (st / f"x-s{V.SEED}" / sub / "capability_run.a.json").write_text(json.dumps({"seconds": 5.0}))
        (st / f"x-s{V.SEED}" / sub / "logs").mkdir()
        (st / f"x-s{V.SEED}" / sub / "logs" / "eval_fluid.a.log").write_text(
            "INFO Available KV cache memory: 35.12 GiB\nINFO GPU KV cache size: 255,728 tokens\n"
            "INFO Maximum concurrency for 8,192 tokens per request: 31.22x\n")
    d = V.decoding(st, "x")
    f = d["H-T"]["static_fluid"]
    assert (f["turns"], f["generated_tokens"], f["aggregate_tokens_per_second"]) == (2, 400, 20.0)
    assert f["per_turn_decode_tokens_per_second_median"] in (10.0, 10.0)
    assert d["H-N"]["capability_units"]["generated_tokens"] == 50 and d["H-N"]["capability_units"]["turns"] == 1
    k = V.kv_cache(st, "x")
    assert k["H-T"]["eval_fluid"] == {"kv_cache_memory_gib": 35.12, "kv_cache_tokens": 255728.0,
                                      "max_concurrency_at_8192": 31.22}


def test_the_registration_needs_exactly_one_completed_final(tmp_path):
    with pytest.raises(V.ResultError):
        V.registration(tmp_path)
