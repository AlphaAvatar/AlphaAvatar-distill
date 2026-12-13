"""V3-MSE-R's result script (`v3_mse_result`), on its fast parts: R's and V3's committed training logs (the validation
MSE per layer, the rises, the save points), the gradient monitor's nodes with the reused step 0, block 14's
per-execution trends, the layers that did not improve, the decoding scopes (720 / 714 / 570) and the KV-cache reader,
V2-D's schedule against V3's, and the registration's refusal before a final exists. The eval-set-1 comparison is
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


def _store(tmp: Path, *, summary_tokens: int = 1000) -> Path:
    """One unit's two modes: a fluid run over five tasks (two static core items, one excluded static item, two
    interactive episodes of two turns) and two capability units."""
    st = tmp / "store"
    recs = [{"task_id": "s1", "turns": [{"generated_tokens": 100, "seconds": 11.0, "ttft_seconds": 1.0}]},
            {"task_id": "s2", "turns": [{"generated_tokens": 300, "seconds": 31.0, "ttft_seconds": 1.0}]},
            {"task_id": "x1", "turns": [{"generated_tokens": 200, "seconds": 3.0, "ttft_seconds": 1.0}]},
            {"task_id": "i1", "turns": [{"generated_tokens": 100, "seconds": 2.0, "ttft_seconds": 1.0},
                                        {"generated_tokens": 100, "seconds": 2.0, "ttft_seconds": 1.0}]},
            {"task_id": "i2", "turns": [{"generated_tokens": 100, "seconds": 2.0, "ttft_seconds": 1.0},
                                        {"generated_tokens": 100, "seconds": 2.0, "ttft_seconds": 1.0}]}]
    for sub in V.DIRS.values():
        ed = st / f"x-s{V.SEED}" / sub
        g = ed / "generations"
        g.mkdir(parents=True)
        (g / f"{V.FLUID}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        (g / f"{V.FLUID}.summary.json").write_text(json.dumps({"runs": [{"seconds": 20.0, "summary": {
            "turns": 7, "output_tokens": summary_tokens, "generation_seconds": 10.0}}]}))
        for unit, tok in (("stage3_capability_846__gsm8k", 50), ("stage3_legacy_150__items", 150)):
            (g / f"{unit}.jsonl").write_text(json.dumps({"id": "a", "generated_tokens": tok, "seconds": 6.0,
                                                         "ttft_seconds": 1.0}) + "\n")
            (g / f"{unit}.summary.json").write_text(json.dumps({"throughput": {"output_tokens": tok,
                                                                               "generation_wall_seconds": 5.0}}))
        (ed / "capability_run.a.json").write_text(json.dumps(
            {"seconds": 20.0, "units": ["stage3_capability_846__gsm8k", "stage3_legacy_150__items"]}))
        (ed / "logs").mkdir()
        (ed / "logs" / "eval_fluid.a.log").write_text(
            "INFO Available KV cache memory: 35.12 GiB\nINFO GPU KV cache size: 255,728 tokens\n"
            "INFO Maximum concurrency for 8,192 tokens per request: 31.22x\n")
    return st


SCOPES = {"full_720": frozenset({"s1", "s2", "x1", "i1", "i2"}), "formal_core_714": frozenset({"s1", "s2", "i1", "i2"}),
          "static_core_570": frozenset({"s1", "s2"})}


def test_decoding_keeps_each_scope_s_numerator_and_denominator_apart(tmp_path):
    """The 2026-12-13 review: the 'static fluid' throughput had divided the whole 720-task run's tokens by its wall
    time. The whole run carries its wall and generation-phase throughput; the formal and static cores carry only
    their own turns, tokens and per-turn rates, never a time borrowed from the whole run."""
    d = V.decoding(_store(tmp_path), "x", SCOPES)["H-T"]
    f = d["fluid_reasoning_720"]
    full, core, static = f["full_720"], f["formal_core_714"], f["static_core_570"]
    assert (full["turns"], full["generated_tokens"], full["wall_tokens_per_second"],
            full["generation_tokens_per_second"]) == (7, 1000, 50.0, 100.0)
    assert (core["turns"], core["generated_tokens"]) == (6, 800)
    assert (static["turns"], static["generated_tokens"]) == (2, 400)
    for s in (core, static):
        assert s["wall_tokens_per_second"] is None and s["generation_tokens_per_second"] is None
        assert s["timing"].startswith("not available")
    assert static["per_turn_decode_tokens_per_second"]["median"] == 10.0
    cap = d["capability_units"]
    assert cap["per_unit"]["stage3_capability_846__gsm8k"]["generation_tokens_per_second"] == 10.0
    assert (cap["pooled"]["generated_tokens"], cap["pooled"]["generation_seconds"],
            cap["pooled"]["wall_tokens_per_second"]) == (200, 10.0, 10.0)


def _edit(path: Path, change) -> None:
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc))


def _modes(st: Path):
    return [st / f"x-s{V.SEED}" / sub for sub in V.DIRS.values()]


def test_pooled_generation_throughput_is_20_and_unavailable_when_a_unit_s_time_is_missing(tmp_path):
    """The second 2026-12-13 review's counterexample: 50 tokens / 5 s and 150 tokens / 5 s pool to 20 tokens/s; with the
    second unit's time deleted, the old sum took it as 0 s and kept its 150 tokens: 40 tokens/s. It is now refused."""
    st = _store(tmp_path)
    pooled = V.decoding(st, "x", SCOPES)["H-T"]["capability_units"]["pooled"]
    assert (pooled["generated_tokens"], pooled["generation_seconds"], pooled["generation_tokens_per_second"]) == \
        (200, 10.0, 20.0)
    assert "timing" not in pooled
    for ed in _modes(st):
        _edit(ed / "generations" / "stage3_legacy_150__items.summary.json",
              lambda d: d["throughput"].pop("generation_wall_seconds"))
    d = V.decoding(st, "x", SCOPES)["H-T"]["capability_units"]
    pooled, legacy = d["pooled"], d["per_unit"]["stage3_legacy_150__items"]
    assert pooled["generation_seconds"] is None and pooled["generation_tokens_per_second"] is None
    assert pooled["generated_tokens"] == 200 and "stage3_legacy_150__items" in pooled["timing"]
    assert legacy["generation_tokens_per_second"] is None and legacy["timing"].startswith("not available")
    assert d["per_unit"]["stage3_capability_846__gsm8k"]["generation_tokens_per_second"] == 10.0
    assert pooled["wall_tokens_per_second"] == 10.0                 # the run's own wall time is complete


@pytest.mark.parametrize("bad", [0, 0.0, -5.0, float("nan"), float("inf"), "5.0", True, None],
                         ids=["zero", "zero-float", "negative", "nan", "inf", "string", "bool", "null"])
def test_a_zero_or_invalid_time_is_no_time_in_every_aggregate(tmp_path, bad):
    """Zero, negative, non-finite and non-numeric times are no time: the unit's own rate, the pooled generation
    throughput, the capability run's wall throughput and the fluid run's two throughputs are each unavailable."""
    st = _store(tmp_path)
    for ed in _modes(st):
        _edit(ed / "generations" / "stage3_legacy_150__items.summary.json",
              lambda d: d["throughput"].__setitem__("generation_wall_seconds", bad))
        (ed / "capability_run.a.json").write_text(json.dumps({"seconds": 20.0,
                                                              "units": ["stage3_capability_846__gsm8k"]}))
        (ed / "capability_run.b.json").write_text(json.dumps({"seconds": bad, "units": ["stage3_legacy_150__items"]}))
        _edit(ed / "generations" / f"{V.FLUID}.summary.json", lambda d: d["runs"].append(
            {"seconds": bad, "summary": {"turns": 0, "output_tokens": 0, "generation_seconds": bad}}))
    d = V.decoding(st, "x", SCOPES)["H-N"]
    cap, full = d["capability_units"], d["fluid_reasoning_720"]["full_720"]
    assert cap["per_unit"]["stage3_legacy_150__items"]["generation_seconds"] is None
    assert cap["per_unit"]["stage3_legacy_150__items"]["generation_tokens_per_second"] is None
    for agg, keys in ((cap["pooled"], ("generation", "wall")), (full, ("generation", "wall"))):
        assert all(agg[f"{k}_tokens_per_second"] is None for k in keys), agg
        assert agg["run_wall_seconds"] is None and agg["generation_seconds"] is None
        assert agg["timing"].startswith("not available")
    assert "capability_run.b.json" in cap["pooled"]["timing"] and "engine run 1" in full["timing"]
    json.dumps(d, allow_nan=False)                                    # nothing non-finite reaches the result


def test_the_fluid_run_s_throughput_needs_every_engine_run_s_time(tmp_path):
    """Two engine runs: both timed, the throughput is over both; one without its generation time, the generation
    throughput is unavailable while the wall throughput (both runs timed) stays."""
    st = _store(tmp_path)
    for ed in _modes(st):
        _edit(ed / "generations" / f"{V.FLUID}.summary.json", lambda d: d["runs"].append(
            {"seconds": 5.0, "summary": {"turns": 0, "output_tokens": 0, "generation_seconds": 10.0}}))
    full = V.decoding(st, "x", SCOPES)["H-T"]["fluid_reasoning_720"]["full_720"]
    assert (full["run_wall_seconds"], full["wall_tokens_per_second"], full["generation_seconds"],
            full["generation_tokens_per_second"]) == (25.0, 40.0, 20.0, 50.0)
    for ed in _modes(st):
        _edit(ed / "generations" / f"{V.FLUID}.summary.json",
              lambda d: d["runs"][1]["summary"].pop("generation_seconds"))
    full = V.decoding(st, "x", SCOPES)["H-T"]["fluid_reasoning_720"]["full_720"]
    assert full["generation_seconds"] is None and full["generation_tokens_per_second"] is None
    assert full["wall_tokens_per_second"] == 40.0
    assert full["timing"] == "not available: no valid time for generation_seconds of engine run 1"


def test_decoding_refuses_records_that_do_not_add_up_to_the_run_summary(tmp_path):
    with pytest.raises(V.ResultError, match="run summaries"):
        V.decoding(_store(tmp_path, summary_tokens=999), "x", SCOPES)


def test_kv_cache_reads_the_engine_lines(tmp_path):
    k = V.kv_cache(_store(tmp_path), "x")
    assert k["H-T"]["eval_fluid"] == {"kv_cache_memory_gib": 35.12, "kv_cache_tokens": 255728.0,
                                      "max_concurrency_at_8192": 31.22}


def test_the_fluid_scopes_nest_720_714_570():
    s = V.fluid_scopes()
    assert {k: len(v) for k, v in s.items()} == {"full_720": 720, "formal_core_714": 714, "static_core_570": 570}


def test_v3_s_validation_exports_the_64_sequence_mse_per_layer_and_its_rises():
    t = V.training(V.registration()["evidence_dir"])
    last = t["validation"][-1]
    assert last["step"] == 9701 and last["val_sequences"] == 64 and len(last["val_hidden_by_layer"]) == 36
    assert last["val_hidden"] is not None and last["state_probe_rows"]["rows"] == 613
    assert [(r["from_step"], r["to_step"]) for r in t["validation_rises"]["val_kd"]] == [(9696, 9701)]
    assert t["local_checkpoint_saves"] == 9 and len(t["durable_copies"]["savepoints"]) == 8
    assert all(x["verified"] for x in t["durable_copies"]["savepoints"]) and t["durable_copies"]["final"]["verified"]
    assert t["step_seconds"]["n"] == 970


def test_layers_report_a_layer_that_did_not_improve_on_both_readings():
    def v(step, errs):
        return {"step": step, "val_sequences": 64, "val_hidden": sum(errs) / len(errs),
                "val_hidden_by_layer": {str(i): e for i, e in enumerate(errs)}, "state_probe_rows": {"rows": 613},
                "state_probe": {str(i): {"rel_sq_err": e, "cosine": 0.9, "student_norm": 1.0, "teacher_norm": 1.0}
                                for i, e in enumerate(errs)}}
    lay = V.layers({"validation": [v(0, [0.00002, 2.0, 3.0]), v(9701, [0.018, 0.2, 0.3])]})
    assert lay["probe"]["improved"] == 2 and lay["probe"]["not_improved"] == [0]
    assert lay["validation"]["improved"] == 2 and lay["validation"]["not_improved"] == [0]


def test_v2d_and_v3_execute_different_schedules():
    s = V.structure()
    assert s["V3_vs_V2D"]["positions_with_a_different_block"] == 25 and s["V3_vs_V2D"]["of"] == 36
    assert s["V3"]["longest_consecutive_execution"] == {"executions": 9, "block": 14}
    assert s["V2-D (background)"]["longest_consecutive_execution"]["executions"] == 6
    assert s["logical_block_executions_per_token"] == {"V3": 36, "R": 16, "ratio": 2.25}


def test_the_registration_needs_exactly_one_completed_final(tmp_path):
    with pytest.raises(V.ResultError):
        V.registration(tmp_path)
