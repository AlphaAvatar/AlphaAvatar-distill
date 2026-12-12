"""V3-MSE-R's design and its gradient diagnostic (`v3_mse`, `v3_mse_driver`), on CPU.

* the design re-derives from its records: R's schedule is the maintainer's expected table, the recurrent config is
  R's own config through the family's derivation, the unit configs differ from R's unit only in the hidden term;
* an inner-model file (R's init format) loads into the recurrent class tensor for tensor;
* the real driver runs end to end on a tiny teacher, student and pack (checkpointing on): every record valid, the
  completion check empty, the analysis readable;
* the per-tensor Gram equals an independent computation of the same gradients;
* the parameters and the init file are unchanged, every optimizer step is refused, no optimizer state exists, and a
  parameter that moves during a batch stops the run;
* the longest block's per-term decomposition adds up to the full pass's gradient on that block;
* the real driver's output passes the runner's teardown gate (`depth_merge/tests/gate_harness.py`), and fails it
  without the session-level report;
* the kind is a measurement kind of its own: no training arm, its own grant, its own driver.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from aadistill.initialization.adapters import recurrent_depth as RD  # noqa: E402
from aadistill.training import hidden_state as HS  # noqa: E402
from aadistill.training.train import Trainer, objective_gradient  # noqa: E402
from stages.depth_recurrence import v3_mse as V  # noqa: E402
from stages.depth_recurrence import v3_mse_driver as D  # noqa: E402

VOCAB, WIDTH = 64, 32
GEOM = dict(vocab_size=VOCAB, hidden_size=WIDTH, intermediate_size=48, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, tie_word_embeddings=True, max_position_embeddings=128)
KEPT = [0, 2, 3]                      #: a 6-layer teacher's kept blocks -> spans [0,1], [2], [3,4,5]
N_T = 6


# ---- the design ---------------------------------------------------------------------------------------------------

def test_the_design_re_derives_and_rs_schedule_is_the_expected_table():
    assert V.design_problems() == []
    s = V.schedule()
    assert [(r["teacher_layer"], r["calls"]) for r in s["table_1based"]] == V.EXPECTED
    assert s["n_logical_layers"] == 36 and s["n_parameter_blocks"] == 16 and sum(s["calls"].values()) == 36
    assert s["longest_block"] == {"block": 14, "teacher_layer_1based": 25, "calls": 9,
                                  "logical_layers": list(range(24, 33))}
    cfg = json.loads(V.RECURRENT_CONFIG.read_text())
    assert cfg["num_hidden_layers"] == 36 and cfg["num_parameter_blocks"] == 16
    assert cfg["layer_to_block"] == s["layer_to_block"]
    d = V.design()
    assert d["initialization"]["model_safetensors_sha256"] == V.baseline()["model_safetensors_sha256"]
    assert d["diagnostic"]["batches"]["steps"] == [0, 1212, 2425, 3637, 4850, 6063, 7275, 8488]


def test_the_unit_configs_are_rs_unit_with_only_the_hidden_term_and_paths_changed():
    r = V.read_json(V.R_PLAN)["units"][0]["config"]
    for e in (None,) + V.ERRORS:
        c = V.unit_config(e, student_path="/s", out_dir="/o")
        diff = sorted(k for k in set(r) | set(c) if r.get(k) != c.get(k))
        assert diff == ["lineage", "loss", "out_dir", "run_name", "student_path"] if e else \
            diff == ["lineage", "out_dir", "run_name", "student_path"], diff
        if e:
            hs = c["loss"].pop("hidden_state")
            assert c["loss"] == r["loss"] and hs == {"weight": 1.0, "pairs": [[p, p] for p in range(36)],
                                                     "rows": "kd", "error": e}


def test_an_inner_model_file_loads_into_the_recurrent_class_tensor_for_tensor(tmp_path):
    """R's init is saved as the inner model (``Qwen3Model``: ``embed_tokens.weight``, no head)."""
    from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3Model
    from aadistill.initialization.adapters.families import register_custom_model_families
    torch.manual_seed(0)
    base = Qwen3Model(Qwen3Config(num_hidden_layers=3, **GEOM)).to(torch.bfloat16)
    base.save_pretrained(tmp_path / "base")
    sched = RD.schedule_from_spans([(0, 1), (2,), (3, 4, 5)])["layer_to_block"]
    cfg = RD.recurrent_config_from(json.loads((tmp_path / "base" / "config.json").read_text()), sched)
    (tmp_path / "base" / "config.json").write_text(json.dumps(cfg))
    register_custom_model_families()
    m = AutoModelForCausalLM.from_pretrained(str(tmp_path / "base"), dtype=torch.float32)
    assert D.student_identity(m, tmp_path / "base")["tied_head"]
    with torch.no_grad():
        m.model.layers[1].mlp.up_proj.weight[0, 0] += 1.0
    with pytest.raises(D.Stop):
        D.student_identity(m, tmp_path / "base")


# ---- a tiny run of the real driver ----------------------------------------------------------------------------------

def _tiny_design():
    d = copy.deepcopy(V.design())
    spans = [[0, 1], [2], [3, 4, 5]]
    sch = RD.schedule_from_spans(spans)
    calls = RD.block_calls(sch["layer_to_block"])
    d["schedule"].update(kept_layers=KEPT, spans=spans, layer_to_block=sch["layer_to_block"],
                         root_layer_of_layer=sch["root_layer_of_layer"], n_logical_layers=N_T, n_parameter_blocks=3,
                         calls={str(b): len(v) for b, v in calls.items()},
                         longest_block={"block": 2, "teacher_layer_1based": 4, "calls": 3, "logical_layers": [3, 4, 5]})
    d["diagnostic"]["batches"]["steps"] = [0, 1]
    return d


def _blocks(n=8, length=32, seed=3):
    g = torch.Generator().manual_seed(seed)
    ids = (torch.arange(length).unsqueeze(0) * 3 + torch.arange(n).unsqueeze(1)) % VOCAB
    mask = torch.randint(0, 2, (n, length), generator=g).bool()
    mask[:, 0] = False
    return ids.long(), mask


def _tiny_unit_config(error, *, student_path, out_dir):
    loss = {"ce_weight": 0.25, "kd_weight": 1.0, "kd_temperature": 1.0, "kd_scope": "assistant",
            "kd_support": {"support_id": "reference_topk_tail_v1", "top_k": 8}}
    if error:
        loss["hidden_state"] = {"weight": 1.0, "pairs": [[p, p] for p in range(N_T)], "rows": "kd", "error": error}
    return {"stage": "stage3_recovery", "run_name": "tiny", "student_path": student_path, "teacher": None,
            "data_dir": "unused", "groups": None, "block_len": 32, "dtype": "float32", "device": "cpu", "seed": 11,
            "trainable_patterns": ["\\.self_attn\\.", "\\.mlp\\.", "input_layernorm", "post_attention_layernorm",
                                   "model\\.norm\\."],
            "gradient_checkpointing": True, "loss": loss,
            "optim": {"lr": 1e-3, "weight_decay": 0.0, "betas": [0.9, 0.95], "eps": 1e-8, "grad_clip": 1.0},
            "schedule": {"total_steps": 4, "warmup_steps": 0, "min_lr_frac": 0.1},
            "batch": {"blocks_per_step": 2, "micro_blocks": 1, "context_strategy": "cross_context"},
            "checkpoint": {"save_every": 0, "keep_last": 1}, "intervals": {"log_every": 1, "eval_every": 0,
                                                                              "eval_blocks": 0},
            "out_dir": out_dir}


def _tiny_env(tmp_path):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(2)
    teacher = Qwen3ForCausalLM(Qwen3Config(num_hidden_layers=N_T, **GEOM)).float().eval()
    sched = RD.schedule_from_spans([(0, 1), (2,), (3, 4, 5)])["layer_to_block"]
    cfg = RD.RecurrentDepthConfig(num_hidden_layers=N_T, layer_to_block=sched, num_parameter_blocks=3, **GEOM)
    student = RD.RecurrentDepthForCausalLM(cfg).float()
    with torch.no_grad():                         #: the kept blocks of the teacher, as R's init is
        for b, k in enumerate(KEPT):
            student.model.layers[b].load_state_dict(teacher.model.layers[k].state_dict())
        student.model.embed_tokens.weight.copy_(teacher.model.embed_tokens.weight)
        student.model.norm.weight.copy_(teacher.model.norm.weight)
    init = tmp_path / "init"
    init.mkdir()
    (init / "model.safetensors").write_bytes(b"tiny init bytes")
    train = _blocks()
    trs = D.make_trainers(student, teacher, train, "cpu", init, tmp_path / "w", Trainer, unit_config=_tiny_unit_config)
    return SimpleNamespace(student=student, teacher=teacher, train=train, init_dir=init, trainers=trs,
                           identity={"student": "tiny", "teacher": "tiny"})


@pytest.fixture()
def tiny(tmp_path, monkeypatch):
    #: the driver sets PYTORCH_CUDA_ALLOC_CONF for its whole process (`v3_mse_driver.main`); run in-process here it
    #: would outlive the test and reach every later trainer in the same pytest process (which then logs
    #: `execution_options`: tests/training/test_train.py::test_the_gradient_host_offload_changes_no_number failed
    #: after this file). Set through monkeypatch to the value the driver sets, it is undone after each test.
    import os
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or "expandable_segments:True")
    d = _tiny_design()
    env = _tiny_env(tmp_path)
    d["initialization"]["model_safetensors_sha256"] = V.sha256_file(env.init_dir / "model.safetensors")
    monkeypatch.setattr(V, "design", lambda root=None: d)
    monkeypatch.setattr(V, "design_problems", lambda root=None: [])
    return SimpleNamespace(design=d, env=env)


def test_the_real_driver_runs_end_to_end_and_its_records_are_complete(tmp_path, tiny):
    out = tmp_path / "out"
    rec = D.run(out, tmp_path / "w", "cpu", D.Status(tmp_path / "st"), "t", None, env=tiny.env)
    assert rec["status"] == "COMPLETE"
    assert V.completion_problems(out) == {}
    u = rec["unchanged"]
    assert u["parameters_equal"] and u["init_file_sha256_equal"] and u["no_optimizer_step"]
    assert u["optimizer_steps_attempted"] == 0 and u["optimizer_state_entries"] == 0
    assert all(t.step == 0 for t in tiny.env.trainers.values())
    r0 = V.read_json(V.records_dir(out) / "step_00000.json")
    assert r0["batch"]["ce_kd_equal_across_passes"]
    #: the longest block's terms add up to the pass's gradient on that block
    for k in ("raw", "layer", "token"):
        assert r0["longest_block"][k]["sum_vs_pass_rel_error"] < 1e-5, k
        assert [t["logical_layer"] for t in r0["longest_block"][k]["terms"]] == [3, 4, 5]
        assert sum(t["share_of_total"] for t in r0["longest_block"][k]["terms"]) == pytest.approx(1.0, rel=1e-6)
    res = V.analyze(out)
    assert set(res["gradients"]["whole"]) == {"raw", "layer", "token"}
    assert res["states"]["rows_vs_trainer_rel_error"]["layer"]["max"] < 1e-5
    assert len(res["states"]["layers"]) == N_T


def test_the_gram_is_the_gradients_computed_apart(tmp_path, tiny):
    out = tmp_path / "out"
    D.run(out, tmp_path / "w", "cpu", D.Status(tmp_path / "st"), "t", None, env=tiny.env)
    rec = V.read_json(V.records_dir(out) / "step_00001.json")
    trs = tiny.env.trainers
    named = D.named_trainable(trs["base"])
    g = {}
    for key, w in (("base", (0.25, 1.0, 0.0)), ("raw", (0, 0, 1.0)), ("layer", (0, 0, 1.0)), ("token", (0, 0, 1.0))):
        objective_gradient(trs[key], 1, w)
        g[key] = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).double().reshape(-1)
                            for _, p in named])
        trs[key].opt.zero_grad(set_to_none=True)
    whole = V.gram_group(rec["gram"], list(rec["gram"]))
    for a, b in (("base", "base"), ("raw", "raw"), ("base", "raw"), ("base", "layer"), ("raw", "layer"),
                 ("base", "token"), ("layer", "token"), ("token", "token")):
        assert whole[f"{a}.{b}"] == pytest.approx(float(g[a] @ g[b]), rel=1e-9, abs=1e-30), (a, b)
    rc = V.rho_cos(whole, "layer")
    assert rc["cos"] == pytest.approx(float(g["base"] @ g["layer"] / (g["base"].norm() * g["layer"].norm())),
                                      rel=1e-9)
    e = V.lam_effect(rc["rho"], rc["cos"], 0.1)
    mix = g["base"] + 0.1 * g["layer"]
    assert e["cos_with_base"] == pytest.approx(float(g["base"] @ mix / (g["base"].norm() * mix.norm())), rel=1e-9)
    assert e["ratio"] == pytest.approx(float(0.1 * g["layer"].norm() / g["base"].norm()), rel=1e-9)


def test_every_optimizer_step_is_refused_and_a_moving_parameter_stops_the_run(tmp_path, tiny, monkeypatch):
    for tr in tiny.env.trainers.values():
        with pytest.raises(D.NoTraining):
            tr.opt.step()
        tr._refused_steps = 0
    real = D.gradient_passes

    def moving(trs, step, device, keep_block):
        got = real(trs, step, device, keep_block)
        with torch.no_grad():
            trs["base"].student.model.layers[0].mlp.up_proj.weight[0, 0] += 1e-3
        return got
    monkeypatch.setattr(D, "gradient_passes", moving)
    with pytest.raises(D.Stop, match="parameters moved"):
        D.run(tmp_path / "out", tmp_path / "w", "cpu", D.Status(tmp_path / "st"), "t", None, env=tiny.env)


def test_a_deadline_stop_writes_both_reports_and_a_resume_measures_only_the_rest(tmp_path, tiny):
    out = tmp_path / "out"
    clock = {"t": 1_000_000.0}
    deadline = clock["t"] + D.RESERVE_S + D.STEP_WORK_S + D.ESTIMATE_WORK_S + 1
    real = D.stats_pass

    def tick(tr, s):
        clock["t"] += D.STEP_WORK_S + 2                 #: one batch takes the whole margin
        return real(tr, s)
    D.stats_pass = tick
    try:
        rec = D.run(out, tmp_path / "w", "cpu", D.Status(tmp_path / "st"), "t", deadline, env=tiny.env,
                    clock=lambda: clock["t"])
    finally:
        D.stats_pass = real
    assert rec["status"] == "STOPPED_DEADLINE" and rec["steps"] == {"0": "MEASURED"}
    assert V.read_json(out / "report.json")["status"] == "STOPPED_DEADLINE"
    out2 = tmp_path / "out2"
    assert D.restore(out, out2) == ["step_00000.json"]
    rec2 = D.run(out2, tmp_path / "w", "cpu", D.Status(tmp_path / "st2"), "t2", None, env=tiny.env)
    assert rec2["status"] == "COMPLETE" and rec2["steps"] == {"0": "RESTORED", "1": "MEASURED"}
    assert V.completion_problems(out2) == {}


def test_the_real_driver_output_passes_the_teardown_gate(tmp_path, tiny, monkeypatch):
    from shared import study_engineering as SE
    from stages.depth_merge.tests.gate_harness import LocalPod, pod_path, teardown_gate
    from stages.depth_recurrence import launch as L
    monkeypatch.setattr(D, "_ENV", tiny.env)
    launch, run_id = L.launch_spec(L.V3_KIND, minutes=30), "v3_mse_diag_test"
    pod = LocalPod(tmp_path / "pod")
    out = pod_path(pod, SE.evidence_dir(launch, run_id))
    status = pod_path(pod, launch.status())
    rc = D.main(["--run-id", run_id, "--out", str(out), "--work", str(tmp_path / "w"), "--status", str(status),
                 "--device", "cpu"])
    assert rc == 0 and "MARKER:ALL_DONE" in status.read_text()
    ok, why, _ctx = teardown_gate(monkeypatch, launch, run_id, pod, tmp_path / "scr")
    assert ok, why
    assert V.completion_problems(tmp_path / "scr" / "store" / "out") == {}
    (out / "report.json").unlink()
    ok2, _why2, _ = teardown_gate(monkeypatch, launch, run_id, pod, tmp_path / "scr2")
    assert not ok2


def test_the_kind_is_a_measurement_of_its_own_with_its_own_grant_and_no_training_arm():
    from stages.depth_merge import session as S
    from stages.depth_recurrence import launch as L
    v = L.VARIANT
    assert L.V3_KIND in v.custom and L.V3_KIND not in v.train_kinds
    ck = v.custom[L.V3_KIND]
    assert ck.driver == "scripts/stages/stage-1/depth_recurrence/v3_mse_driver.py"
    assert ck.relay_need_bytes == 0 and ck.takes_deadline
    assert v.grant_path(L.V3_KIND).name == "dmr1_v3_mse_diag_grant.json"
    assert v.grant_path(L.V3_KIND) != v.grant_path(L.LOOP_KIND)
    assert str(V.DESIGN.relative_to(REPO)) in v.kind_files[L.V3_KIND]
    ctx = SimpleNamespace(args=SimpleNamespace(run_id="x", dry_run=True),
                          evidence={"billed_window_deadline_utc": "2026-12-12T05:00:00Z"})
    cmd = S.command(v, L.launch_spec(L.V3_KIND, minutes=30), L.V3_KIND, None, ctx, None)
    assert "v3_mse_driver.py" in cmd and "--session-deadline-utc 2026-12-12T05:00:00Z" in cmd
    assert "train_driver" not in cmd
    assert "V3-MSE-R recovery training" in V.design()["not_authorized"]


def test_the_conditions_hold_without_the_untracked_artifacts(tmp_path):
    """Attempt 1 (v3_mse_diag_20261211_100514) was refused at setup: the pod recomputes the conditions, and the
    baseline record also binds an untracked ``artifacts/`` calibration file the session does not ship. Only such
    bindings are left out where they are absent; every other binding is still checked, and the result is the full
    resolver's."""
    from stages.depth_margin_selection import baseline as B
    doc = B.load()
    paths = [b["path"] for _w, b in B._bindings(doc)]
    assert any(p.startswith("artifacts/") for p in paths)
    kept = V._shipped_only(doc, tmp_path)                    #: nothing is present under tmp_path
    left = [b["path"] for _w, b in B._bindings(kept)]
    assert left == [p for p in paths if not p.startswith("artifacts/")] and left
    assert V._shipped_only(doc, REPO) == doc                 #: on the dev box every binding stays
    assert V.baseline() == {**B.initialization(), "record": V.baseline()["record"]}
    #: a missing TRACKED binding is still a refusal
    bad = copy.deepcopy(doc)
    bad["initialization"]["init_record"]["path"] = "logs/nowhere.json"
    assert B.problems(V._shipped_only(bad, REPO), REPO)
