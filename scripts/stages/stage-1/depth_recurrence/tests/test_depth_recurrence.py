"""DMR1 variant 2 as revised 2026-11-29 (recurrent depth: V2-D over SOB1's 16 kept blocks, V2-M over v1-new's 18
blocks, seed 20260726 each), at $0.

* each base's schedule is its committed mapping's (KEPT 16 blocks, SPLIT 18, both 36 logical layers) and its
  recurrent config is its base config through `recurrent_config_from`, byte for byte;
* each loop arm's recurrent init record is over the base the design FIXES for it (V2-D: SOB1's depth init; V2-M:
  v1-new's COMPLETE build record), with that base's weights and relay copy and the base's committed config; a record
  over the other base, another arm, config or digest is refused; variant 3 has no base; the 16-block V2-M is no arm;
* the two loop arms' plans are SOB1's depth unit outside the declared fields, seed 20260726 only, the eval-only state
  probe and the execution settings alike, and differ from each other in the initialization, the structure and the
  arm's names; each binds its OWN engine validation (its control config, its record);
* both real schedules on a tiny recurrent model on the CPU: the parameters registered once per block, each gradient
  the sum over the block's calls, one cache entry per logical layer, cached decoding equal to the no-cache forward;
* the real training driver's entry for depth_merge and both loop arms, with SOB1's stand-in trainer and engine: the
  loop arms' student path holds the arm's recurrent config when the trainer starts, the units end durable and their
  sets complete against their finals, the closeout's completion is COMPLETE, and a takeover trains and generates
  nothing; each loop arm's engine check runs before any training, a FAIL trains nothing and a PASS is not repeated by
  a takeover; V2-D's PASS presented for V2-M trains nothing;
* the engine check's gate and its HF cache check on a tiny recurrent model on the CPU: the real cache passes against
  the control, the shared-cache fault fails;
* R1-R4: the interaction is (V2-M - v1-new) - (V2-D - D) item by item with all four records of an item resampled
  together; a condition that misses items computes nothing that needs it;
* the real trainer on a tiny recurrent student and teacher with the hidden-state term: a resumed run continues
  exactly as the uninterrupted one, and every save point reloads as the recurrent model on its schedule.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
import torch

from stages.depth_merge import common as DC
from stages.depth_merge.tests.test_depth_merge import link_into, merge_init_record
from stages.depth_recurrence import schedule as SCH

REPO = Path(__file__).resolve().parents[5]


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


ENV = {"train": {"torch": "t", "transformers": "x", "cuda": "c", "gpu": "NVIDIA L40S"},
       "vllm": {"vllm": "0.27.1", "torch": "t2"}}


def good_record(plan: dict, env: dict = ENV, **edit) -> dict:
    """An engine-check record as `engine_check.run` writes it for ``plan``: complete, PASS, bound to the plan."""
    from stages.depth_recurrence import engine_check as EC
    n = EC.INPUTS["n_prompts"] * EC.INPUTS["new_tokens"]
    ex = plan["units"][0]["initialization"]["execution"]
    ok = {"positions": n, "top1_agreement": 0.99, "mean_abs_dlogp": 0.01, "max_abs_dlogp": 0.2}
    m = {"hf_cache": {"recurrent": {**ok, "cache_entries": ex["n_logical_layers"], "logical_layers": ex["n_logical_layers"]},
                      "control": {**ok, "cache_entries": ex["n_logical_layers"],         #: the unrolled control
                                  "logical_layers": ex["n_logical_layers"]},
                      "shared_cache_fault": {**ok, "top1_agreement": 0.31, "mean_abs_dlogp": 2.4,
                                             "cache_entries": ex["n_logical_layers"],
                                             "logical_layers": ex["n_logical_layers"]}},
         "vllm_generation": {"recurrent": dict(ok), "control": dict(ok)}}
    ctx = EC.engine_context(plan)["max_model_len"]
    outs = {k: {"n_outputs": EC.INPUTS["n_prompts"], "lengths": [EC.INPUTS["new_tokens"]] * EC.INPUTS["n_prompts"],
                "max_model_len": ctx, "engine_max_model_len": ctx,
                "logprob_lengths": [EC.INPUTS["new_tokens"]] * EC.INPUTS["n_prompts"],
                "finish_reasons": ["length"] * EC.INPUTS["n_prompts"], "all_logprobs_finite": True,
                "prompt_lengths": [EC.INPUTS["prompt_tokens"]] * EC.INPUTS["n_prompts"]} for k in ("recurrent", "control")}
    for path, v in edit.items():                      #: "a.b.c" -> value, applied before the verdict
        node, keys = {"metrics": m, "vllm_outputs": outs}, path.split(".")
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]] = v
    ll = {"recurrent": ex["n_logical_layers"], "control": ex["n_logical_layers"]}
    src = EC.registered_source(plan)
    return {"schema": EC.SCHEMA, "arm": src["arm"], "source": src,
            "binding": {**EC.expected_binding(plan), "environment": env, "prompts_sha256": "p" * 64},
            "validated_weights_sha256": {"model.safetensors": src["registered_weights_sha256"]},
            "metrics": m, "vllm_outputs": outs, **EC.verdict(m, outs, EC.GATE, EC.INPUTS, ll)}


# ---- schedule, config ---------------------------------------------------------------------------------------------

def test_the_schedule_is_the_mappings_and_the_config_is_the_derivation():
    s = SCH.schedule()
    assert s["n_logical_layers"] == 36 and s["n_parameter_blocks"] == 16
    assert s["root_layer_of_layer"] == list(range(36))
    assert SCH.config_problems() == [] and SCH.config_problems("SPLIT") == []
    #: v1-new's 18 blocks: a kept layer whose long run split off runs once, the run's own block once per removed layer
    v = SCH.schedule(base="SPLIT")
    assert v["n_logical_layers"] == 36 and v["n_parameter_blocks"] == 18 and v["root_layer_of_layer"] == list(range(36))
    assert [len(x) for x in v["spans"]] == [1, 3, 1, 1, 1, 3, 2, 1, 5, 1, 3, 1, 1, 1, 4, 2, 3, 2]
    assert v["spans"][7] == [12] and v["spans"][8] == [13, 14, 15, 16, 17]       #: 1-based 13 once, M(14-18) x5
    assert v["spans"][13] == [24] and v["spans"][14] == [25, 26, 27, 28]         #: 1-based 25 once, M(26-29) x4
    assert [len(x) for x in s["spans"]][7] == 6 and [len(x) for x in s["spans"]][12] == 5     #: V2-D: 13 x6, 25 x5
    vc = json.loads(SCH.recurrent_config_of("SPLIT").read_text())
    vb = json.loads((REPO / "configs/stages/stage-1/depth_merge/split_config.json").read_text())
    assert vc["layer_to_block"] == v["layer_to_block"] and vc["num_parameter_blocks"] == vb["num_hidden_layers"] == 18
    assert sha(REPO / "configs/stages/stage-1/depth_merge/split_config.json") == \
        DC.recurrence_design()["base"]["split_init"]["config_json_sha256"]
    cfg = json.loads(SCH.RECURRENT_CONFIG.read_text())
    base = json.loads(SCH.BASE_CONFIG.read_text())
    assert sha(SCH.BASE_CONFIG) == DC.recurrence_design()["base"]["kept_init"]["config_json_sha256"]
    assert cfg["layer_to_block"] == s["layer_to_block"] and cfg["num_parameter_blocks"] == base["num_hidden_layers"] == 16
    for k in ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim",
              "vocab_size", "rope_parameters", "max_position_embeddings", "tie_word_embeddings", "rms_norm_eps"):
        assert cfg[k] == base[k], k
    d = DC.recurrence_design()
    assert d["hidden_state"]["config"]["pairs"] == [[p, p] for p in range(36)]
    assert d["hidden_state"]["config"]["weight"] == d["hidden_state"]["lambda_hidden"] == 1.0


# ---- each arm's fixed base --------------------------------------------------------------------------------------------

def _kept_root(tmp: Path) -> tuple[Path, dict]:
    k = DC.recurrence_design()["base"]["kept_init"]
    link_into(tmp, k["path"])
    link_into(tmp, DC.design()["baseline"]["training_plan"]["path"])
    link_into(tmp, "configs/stages/stage-1/depth_recurrence/recurrent_config.json")
    rec = SCH.init_record("depth_loop_kept", root=tmp)
    p = tmp / "logs/stages/stage-1/depth_recurrence/inits/KEPT/init_record.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1))
    return p, rec


def _split_root(tmp: Path) -> tuple[Path, dict]:
    """The SPLIT base: v1-new's real COMPLETE init record (the design pins it, v1-new's committed plan binds it)."""
    s = DC.recurrence_design()["base"]["split_init"]
    link_into(tmp, s["path"])
    link_into(tmp, DC.design()["baseline"]["training_plan"]["path"])
    link_into(tmp, "configs/stages/stage-1/depth_recurrence/recurrent_config_split.json")
    rec = SCH.init_record("depth_loop_split", root=tmp)
    p = tmp / "logs/stages/stage-1/depth_recurrence/inits/SPLIT/init_record.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1))
    return p, rec


def test_each_loop_arm_has_a_fixed_base_and_variant_3_has_none():
    d = DC.recurrence_design()
    assert SCH.loop_arms(d) == ("depth_loop_kept", "depth_loop_split")
    assert SCH.base_of("depth_loop_kept") == "KEPT" and SCH.base_of("depth_loop_split") == "SPLIT"
    for arm in ("depth_loop_hidden", "depth_loop_merged"):          #: variant 3 has no base; the old V2-M is no arm
        with pytest.raises(SCH.ScheduleError):
            SCH.base_of(arm)
    assert "initialization_selection" not in d and "initialization_selection" in d["superseded_2026_11_28"]
    assert d["arms"]["depth_loop_kept"]["seeds"] == d["arms"]["depth_loop_split"]["seeds"] == [20260726]
    #: the earlier V2-M is kept as a record, not relabelled: its arm, its plan and its init record, by sha256
    sup = d["superseded_2026_11_29"]
    assert sup["arm_before"]["depth_loop_merged"]["base"] == "MERGED" and "depth_loop_merged" not in DC.ARMS
    for k in ("plan", "init_record"):
        assert sha(REPO / sup["records"][k]["path"]) == sup["records"][k]["sha256"]
    assert d["training"]["unit_order"]["arms"] == ["depth_loop_kept", "depth_loop_split"]
    assert d["arms"]["depth_loop_split"]["geometry"] == {"num_hidden_layers": 36, "num_parameter_blocks": 18}
    assert d["stage"] == 1 and d["training_execution_stage"] == "stage3_recovery"


def test_the_kept_arms_recurrent_init_is_sob1s_weights_on_the_36_layer_schedule(tmp_path):
    p, rec = _kept_root(tmp_path)
    base = json.loads((REPO / DC.recurrence_design()["base"]["kept_init"]["path"]).read_text())
    assert rec["arms"] == ["depth_loop_kept"] and rec["path"] == "KEPT"
    assert rec["checkpoint"]["files_sha256"]["model.safetensors"] == base["checkpoint"]["shards"][0]["sha256"]
    assert rec["checkpoint"]["files_sha256"]["config.json"] == sha(SCH.RECURRENT_CONFIG)
    assert rec["checkpoint"]["artifact_digest"] == SCH.execution_digest(
        base["checkpoint"]["shards"][0]["sha256"], sha(SCH.RECURRENT_CONFIG))
    assert rec["checkpoint"]["artifact_digest"] != base["checkpoint"]["artifact_digest"]     #: weights alone are not it
    assert rec["relay"]["init"] == base["relay"]["init"] and rec["execution"]["n_logical_layers"] == 36
    assert SCH.init_record_problems(rec, arm="depth_loop_kept", root=tmp_path) == []
    #: refusals: another base, another config, another arm, another digest, a KEPT record named for the merged arm
    bad = json.loads(p.read_text())
    bad["base"]["init_record"] = {"path": "logs/x.json", "sha256": "0" * 64}
    assert SCH.init_record_problems(bad, arm="depth_loop_kept", root=tmp_path)
    bad = json.loads(p.read_text())
    bad["checkpoint"]["files_sha256"]["config.json"] = "0" * 64
    assert SCH.init_record_problems(bad, arm="depth_loop_kept", root=tmp_path)
    assert SCH.init_record_problems(rec, arm="depth_merge", root=tmp_path)
    bad = json.loads(p.read_text())
    bad["checkpoint"]["artifact_digest"] = bad["base"]["artifact_digest"]
    assert SCH.init_record_problems(bad, arm="depth_loop_kept", root=tmp_path)
    bad = {**json.loads(p.read_text()), "arms": ["depth_loop_split"]}
    assert SCH.init_record_problems(bad, arm="depth_loop_split", root=tmp_path)
    assert SCH.init_record_problems(rec, arm="depth_loop_hidden", root=tmp_path)


def test_the_split_arms_recurrent_init_is_v1news_untrained_weights_and_its_relay_copy(tmp_path):
    p, rec = _split_root(tmp_path)
    pin = DC.recurrence_design()["base"]["split_init"]
    assert rec["path"] == "SPLIT" and rec["arms"] == ["depth_loop_split"]
    assert rec["checkpoint"]["files_sha256"]["model.safetensors"] == pin["model_safetensors_sha256"]
    assert pin["model_safetensors_sha256"].startswith("1d556a8d") and pin["artifact_digest"].startswith("75428050")
    assert rec["checkpoint"]["files_sha256"]["config.json"] == sha(SCH.recurrent_config_of("SPLIT"))
    assert rec["relay"]["init"]["prefix"].startswith("durable/stage1_depth_merge/depth_merge_split/init/")
    assert rec["execution"]["n_parameter_blocks"] == 18 and rec["execution"]["n_logical_layers"] == 36
    assert SCH.init_record_problems(rec, arm="depth_loop_split", root=tmp_path) == []
    #: never v1-new's trained final: the base is its training-pre init
    final = DC.recurrence_design()["base"]["split_control"]["session"]["final_sha256"]["depth_merge_split-s20260726"]
    assert rec["checkpoint"]["files_sha256"]["model.safetensors"] != final
    relabeled = {**rec, "arms": ["depth_loop_kept"]}             #: a SPLIT record presented for the kept arm
    assert SCH.init_record_problems(relabeled, arm="depth_loop_kept", root=tmp_path)
    bad = json.loads(p.read_text())
    bad["checkpoint"]["files_sha256"]["config.json"] = sha(SCH.RECURRENT_CONFIG)       #: the KEPT schedule's config
    assert SCH.init_record_problems(bad, arm="depth_loop_split", root=tmp_path)


def test_the_committed_init_records_and_plans_are_the_derivations():
    from stages.depth_merge import plan as PL
    for arm, path in (("depth_loop_kept", "KEPT"), ("depth_loop_split", "SPLIT")):
        p = SCH.init_record_path(path)
        assert json.loads(p.read_text()) == SCH.init_record(arm)
        assert SCH.init_record_problems(json.loads(p.read_text()), arm=arm) == []
        cur = PL.out_path(arm)
        assert cur.read_text() == PL.render(PL.derive(arm, REPO / json.loads(cur.read_text())["init_record"]["path"]))


# ---- the loop arms' plans -------------------------------------------------------------------------------------------

def test_the_loop_arms_plans_differ_from_sob1s_depth_unit_only_where_declared_and_from_each_other_in_init_and_structure(
        tmp_path):
    from stages.depth_merge import plan as PL
    from stages.teacher_parent_initialization.plan import differences
    ik, _ = _kept_root(tmp_path)
    isp, _ = _split_root(tmp_path)
    d = DC.recurrence_design()
    docs = {"depth_loop_kept": PL.derive("depth_loop_kept", ik, root=tmp_path),
            "depth_loop_split": PL.derive("depth_loop_split", isp, root=tmp_path)}
    base = {"depth_loop_kept": "KEPT", "depth_loop_split": "SPLIT"}
    for arm, doc in docs.items():
        assert [u["unit"] for u in doc["units"]] == [f"{arm}-s20260726"] and doc["unit_order"] == [f"{arm}-s20260726"]
        for u in doc["units"]:
            c = u["config"]
            assert c["stage"] == "stage3_recovery" and "hidden_state" not in c["loss"]
            assert c["state_probe"] == d["diagnostics"]["state_probe"]["config"]
            assert u["initialization"]["recurrent_config"]["text"] == SCH.recurrent_config_of(base[arm]).read_text()
            assert c["schedule"]["total_steps"] == 9701 and c["batch"]["blocks_per_step"] == 2
            assert c["batch"]["micro_blocks"] == 1 and c["block_len"] == 8192 and c["seed"] == 20260726
            assert c["loss"]["ce_weight"] == 0.25 and c["loss"]["kd_weight"] == 1.0
            assert doc["derivation_checks"][u["unit"]]["outside_declared"] == []
        assert doc["relay_prefix_root"] == "durable/stage1_depth_recurrence"
        assert "savepoint_copies" not in doc["durability"]
        #: v1-new's measured memory remedy, from the first step, for both (execution only, bound by the plan); V2-M
        #: from its attempt 3 also the gradients' host offload (attempt 2's OOM at step 7,486; the same numbers)
        assert doc["execution"]["trainer_env"] == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                                                   "AADISTILL_OPTIMIZER_FOREACH": "0",
                                                   **({"AADISTILL_GRAD_HOST_OFFLOAD": "1"}
                                                      if arm == "depth_loop_split" else {})}
        assert doc["execution"]["source"]["path"] == {
            "depth_loop_kept": "configs/stages/stage-1/depth_recurrence/execution.json",
            #: V2-M's own file from its attempt 2 (the same environment + loss.kd_chunk 256, after its measured OOM)
            "depth_loop_split": "configs/stages/stage-1/depth_recurrence/execution_depth_loop_split.json"}[arm]
        assert "PYTORCH_CUDA_ALLOC_CONF" not in json.dumps(doc["units"][0]["config"])      #: never in the config
    ek, em = docs["depth_loop_kept"]["engine_validation"], docs["depth_loop_split"]["engine_validation"]
    #: two schedules: each session runs its own check against its own stock control; D's PASS never stands for M
    assert ek["required"] is em["required"] is True and ek["mode"] == em["mode"] == "run"
    assert ek["record"] != em["record"] and "from_arm" not in em
    assert ek["control"] == em["control"] and ek["control"].startswith("unrolled")
    from stages.depth_recurrence import engine_check as EC
    #: both unroll to a stock Qwen3 of 36 layers of the same geometry (the same config); their weights differ
    assert EC.unrolled_config_text(docs["depth_loop_kept"]) == EC.unrolled_config_text(docs["depth_loop_split"])
    assert json.loads(EC.unrolled_config_text(docs["depth_loop_kept"]))["num_hidden_layers"] == 36
    #: the two conditions differ in the initialization, the structure and the arm's names; the recipe is the same
    k, m = docs["depth_loop_kept"]["units"][0], docs["depth_loop_split"]["units"][0]
    assert set(differences(k["config"], m["config"])) <= {
        "run_name", "student_path", "out_dir", "lineage.initialization.model_safetensors_sha256",
        "lineage.initialization.provenance.record", "lineage.initialization.provenance.record_sha256",
        "loss.kd_chunk"}                         #: V2-M's on_oom step (512 -> 256, the same sums in smaller blocks)
    assert k["initialization"]["recurrent_config"]["sha256"] != m["initialization"]["recurrent_config"]["sha256"]
    assert (k["initialization"]["execution"]["n_parameter_blocks"], m["initialization"]["execution"]["n_parameter_blocks"]) \
        == (16, 18)
    assert k["initialization"]["execution"]["n_logical_layers"] == m["initialization"]["execution"]["n_logical_layers"] == 36
    assert m["bytes"] == {"save_point": 23356911616, "final": 8822853632, "init": 4411426816}
    assert k["initialization"]["artifact_digest"] != m["initialization"]["artifact_digest"]
    with pytest.raises(Exception):
        PL.derive("depth_loop_hidden", ik, root=tmp_path)


# ---- the real driver entry, end to end, for the three arms ----------------------------------------------------------

def _eval_set_or_skip():
    from stages.single_operator_budget.tests.test_single_operator_budget import _eval_set_or_skip as f
    f()


def _plan_for(tmp: Path, arm: str, monkeypatch) -> tuple[Path, dict]:
    from stages.depth_merge import plan as PL
    root = tmp / "root"
    if arm == "depth_merge":
        link_into(root, DC.design()["baseline"]["training_plan"]["path"])
        ip = merge_init_record(root)
    elif arm == "depth_loop_split":
        ip, _ = _split_root(root)
    elif arm == "depth_loop_real_mse":
        #: V3-MSE-R (2026-12-11): its committed REAL init record over R's weights, derived from this tree
        from stages.depth_recurrence import v3_mse_training as VT
        ip, root = VT.INIT_RECORD, REPO
    else:
        ip, _ = _kept_root(root)
    plan = PL.derive(arm, ip, root=root)
    for u in plan["units"]:
        u["config"]["out_dir"] = str(tmp / "pod" / u["unit"] / "train")
        u["config"]["student_path"] = str(tmp / "pod" / "init" / arm)
    p = tmp / f"plan_{arm}.json"
    p.write_text(json.dumps(plan))
    return p, plan


def _run(tmp: Path, monkeypatch, arm: str, out: Path, resume: Path | None = None, engine_status=("PASS",),
         conditions: dict | None = None, extra_argv: tuple = ()) -> dict:
    """One `depth_merge.train_driver.main` attempt; the trainer, the engine, the package, the pod's environment
    and the relay's transport stood in for (SOB1's harness), everything else the real chain. ``conditions``: more of
    the artifact's stage conditions (e.g. an attempt's terms); ``extra_argv``: more driver arguments (a later flag
    overrides an earlier one)."""
    from shared import study_engineering as SE
    import shared.pod.teacher_cache as TC
    from stages.depth_merge import train_driver as DTD
    from stages.reasoning_inheritance import driver as RID
    from stages.single_operator_budget import common as C
    from stages.single_operator_budget import train_driver as SD
    from stages.single_operator_budget.tests import test_single_operator_budget as T
    from stages.teacher_modes import a1_units as AU
    from stages.teacher_modes import packed_training_plan as PTP
    from stages.teacher_modes import training_plan as TP
    from stages.teacher_parent_initialization import train_driver as TD
    import os
    monkeypatch.setenv("PYTHONPATH", os.environ.get("PYTHONPATH", ""))     #: the driver sets it for a loop arm
    #: `train_unit` sets the memory-probe steps for its trainer process in os.environ: undone after the test
    monkeypatch.setenv("AADISTILL_MEMORY_PROBE_STEPS", os.environ.get("AADISTILL_MEMORY_PROBE_STEPS", "0"))
    L, kind = DTD.launcher_of(arm)
    plan_p = tmp / f"plan_{arm}.json"
    plan = json.loads(plan_p.read_text())
    trained, asked, seen = [], {}, []
    monkeypatch.setattr(L.Authorization, "load", classmethod(lambda cls, p: type("A", (), {
        "stage_conditions": {"kind": kind, "arm": arm, **(conditions or {})}})()))
    monkeypatch.setattr(SE, "require_on_pod", lambda *a, **k: {"authorization_id": "test"})
    monkeypatch.setattr(SE, "identity_hash", lambda *a, **k: "h")
    monkeypatch.setattr(SD, "authorized_plan_problems", lambda *a, **k: [])     #: the binding is the launcher's test
    monkeypatch.setattr(TC, "local_snapshot", lambda *a, **k: str(tmp))
    monkeypatch.setattr(TP, "stage_tokenizers", lambda snap: {})
    monkeypatch.setattr(TP, "admit", lambda *a, **k: None)
    monkeypatch.setattr(PTP, "attention_problems", lambda cfg, repo: [])
    monkeypatch.setattr(AU, "train_telemetry", lambda d: {"context_strategies": [PTP.CONTEXT_STRATEGY]})

    def fetch(u, d=None):
        sp = Path(u["config"]["student_path"])
        sp.mkdir(parents=True, exist_ok=True)
        (sp / "model.safetensors").write_bytes(b"base weights")
        shutil.copyfile(SCH.base_config_of(SCH.base_of(arm))[0] if DC.is_recurrent(arm) else SCH.BASE_CONFIG,
                        sp / "config.json")
        return {"stub": True}
    monkeypatch.setattr(TD, "fetch_init", fetch)
    monkeypatch.setattr(TD, "_sleep", lambda s: None)
    inner = T._trainer(trained)

    def train(cfg_path, *, resume, deadline_s, log):
        cfg = json.loads(Path(cfg_path).read_text())
        latest = Path(cfg["out_dir"]) / "checkpoints" / "latest.txt"
        seen.append({"config_json": json.loads((Path(cfg["student_path"]) / "config.json").read_text()),
                     "hidden": cfg["loss"].get("hidden_state"), "stage": cfg["stage"], "resume": resume,
                     "resumed_from": latest.read_text().strip() if latest.is_file() else None})
        rc = inner(cfg_path, resume=resume, deadline_s=deadline_s, log=log)
        #: a real trainer saves the config of the model it loaded beside the final weights (the driver checks it:
        #: `depth_merge.train_driver.final_config_problems`)
        final = Path(cfg["out_dir"]) / "checkpoints" / f"step_{int(cfg['schedule']['total_steps']):06d}" / "model"
        if final.is_dir():                         #: a trainer stopped before its last step saved no final
            shutil.copyfile(Path(cfg["student_path"]) / "config.json", final / "config.json")
        return rc
    monkeypatch.setattr(AU, "train", train)
    from stages.depth_recurrence import engine_check as EC

    def engine(plan, student, work, vllm_python, **k):
        seen.append({"engine_check": str(student), "student_has_weights": (Path(student) / "model.safetensors").is_file()})
        doc = (good_record(plan) if engine_status[0] == "PASS" else
               good_record(plan, **{"metrics.vllm_generation.recurrent.positions": 0}))
        Path(work).mkdir(parents=True, exist_ok=True)
        (Path(work) / "engine_check.json").write_text(json.dumps(doc))
        return doc
    monkeypatch.setattr(EC, "run", engine)
    monkeypatch.setattr(EC, "environment", lambda vllm_python=None: ENV)
    #: the pod's input re-derivation (the pack re-hashed, the prompts rebuilt) is tested on its own below
    monkeypatch.setattr(EC, "input_problems", lambda rec, plan, root=None: [])
    monkeypatch.setattr(RID, "_run_bounded", T._mode_engine(asked))
    monkeypatch.setattr(C, "package", lambda model_dir, dest: {
        "weights_sha256": {"model.safetensors": sha(Path(model_dir) / "model.safetensors")},
        "linked": ["model.safetensors"]})
    before = {k: getattr(C, k) for k in ("DESIGN", "SELECTION", "STRUCTURES", "LOGS")}
    try:
        argv = ["--authorization", "a.json", "--out", str(out), "--status", str(tmp / f"status_{arm}.log"), "--plan",
                str(plan_p), "--unit-deadline-hours", "1", "--attempt", f"dmr1_{arm}_t1"]
        rc = DTD.main(argv + (["--resume", str(resume)] if resume else []) + list(extra_argv))
    finally:
        C.restore(before)
    return {"rc": rc, "units": json.loads((out / "units.json").read_text()), "trained": trained, "seen": seen,
            "plan": plan}


@pytest.mark.parametrize("arm", ["depth_merge", "depth_loop_kept", "depth_loop_split", "depth_loop_real_mse"])
def test_each_arm_runs_through_the_real_driver_to_a_complete_session_and_a_takeover_does_nothing(tmp_path, monkeypatch,
                                                                                               arm):
    _eval_set_or_skip()
    from stages.depth_merge import session as S
    from stages.single_operator_budget import common as C
    from stages.single_operator_budget import completion as CP
    from stages.single_operator_budget import launch as SL
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization.tests.test_takeover import FakeRelay
    relay = FakeRelay()
    monkeypatch.setattr(R, "run_online", relay)
    _plan_for(tmp_path, arm, monkeypatch)
    out = tmp_path / "attempt1/store/out"
    got = _run(tmp_path, monkeypatch, arm, out)
    assert got["rc"] == 0 and got["units"]["terminal"] == "ALL_DONE", got["units"].get("error")
    assert got["trained"] == ([20260726, 20260801] if arm == "depth_merge" else [20260726])
    checks = [s for s in got["seen"] if "engine_check" in s]
    assert len(checks) == (1 if DC.is_recurrent(arm) else 0)              #: each loop arm runs its own
    if checks:                         #: before any training, on the staged init
        assert "engine_check" in got["seen"][0] and checks[0]["student_has_weights"]
    assert got["units"]["vllm_plugin_on_pythonpath"] is DC.is_recurrent(arm)   #: a stock Qwen3 arm keeps SOB1's env
    for s in (x for x in got["seen"] if "engine_check" not in x):
        if DC.is_recurrent(arm):
            assert s["config_json"] == json.loads(SCH.recurrent_config_of(SCH.base_of(arm)).read_text())
            assert s["config_json"]["architectures"] == ["RecurrentDepthForCausalLM"]
            assert s["stage"] == "stage3_recovery"
        else:
            assert s["config_json"]["architectures"] == ["Qwen3ForCausalLM"] and s["stage"] == "stage3_recovery"
        if arm == "depth_loop_real_mse":          #: the frozen term reaches the trainer's config, nothing else's
            from stages.depth_recurrence import v3_mse_training as VT
            assert s["hidden"] == VT.hidden_config()
        else:
            assert s["hidden"] is None
    before = DC.bind_for(arm)
    try:
        ses = CP.session(out, arm, plan=got["plan"])
        assert ses["complete"] and ses["n_complete"] == (4 if arm == "depth_merge" else 2)
        for k, v in ses["sets"].items():
            assert v["binding"]["arm"] == arm
    finally:
        C.restore(before)
    #: the closeout's completion on the secured copy: both finals at their placement (the relay), four sets
    L, kind = __import__("stages.depth_merge.train_driver", fromlist=["x"]).launcher_of(arm)
    root = tmp_path / "root"
    pp = root / S.plan_path(arm)
    pp.parent.mkdir(parents=True, exist_ok=True)
    pp.write_text(json.dumps(got["plan"]))
    monkeypatch.setattr(SL, "_lfs_sha", lambda paths: {q: sha(relay.files[q]) if isinstance(relay.files[q], Path)
                                                       else hashlib.sha256(relay.files[q]).hexdigest()
                                                       for q in paths if q in relay.files})
    res = S.completion(L.VARIANT, kind, arm, f"dmr1_{arm}_t1", tmp_path / "attempt1", root=root,
                       lfs_sha=lambda paths: {q: (hashlib.sha256(relay.files[q]).hexdigest()
                                                  if isinstance(relay.files[q], (bytes, bytearray)) else sha(relay.files[q]))
                                              for q in paths if q in relay.files})
    assert res["status"] == "COMPLETE", res
    #: a takeover of the secured evidence: nothing trained, nothing generated
    again = _run(tmp_path, monkeypatch, arm, tmp_path / "attempt2/store/out", resume=out)
    assert again["rc"] == 0 and again["trained"] == []
    assert all(r["state_at_start"] == "done" for r in again["units"]["units"].values())
    assert not [s for s in again["seen"] if "engine_check" in s]         #: a PASS taken over is not repeated


# ---- the save-point rotation, interrupted, through the real takeover entry ------------------------------------------

def _cut(relay, when: str, tag: str = "step_002208"):
    """Attempt 1's pod lost at one point of the rotation that publishes ``tag`` (the second save point) over the first:
    the new save point uploading, being verified (`relay.put` re-downloads and re-hashes: it answers unverified), its
    handoff unfinished (pointer written, the listing never confirmed), or the old one's removal refused."""
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization.tests.test_takeover import PodLost
    real_put, real_remove = relay.put, relay.remove
    if when == "uploading the new save point":
        relay.crash = lambda op, p, ph: op == "put" and tag in (p.get("prefix") or "") and ph == "before"
    elif when == "verifying the new save point":
        def put(p):
            if tag in p["prefix"] and set(p["files"]) != {R.POINTER}:
                real_put(p)                                     #: the bytes arrived; the verifying download failed
                return {"verified": False, "error": "the verifying download did not re-hash"}
            return real_put(p)
        relay.put = put
        relay.crash = lambda op, p, ph: op == "records" and ph == "before"      #: then the pod goes
    elif when == "handoff not finished":
        relay.crash = lambda op, p, ph: op == "put" and set(p.get("files") or {}) == {R.POINTER} and ph == "after"
    elif when == "the old save point's removal failed":
        def remove(p):
            return {"verified_absent": False, "error": "refused"}
        relay.remove = remove
        relay.crash = lambda op, p, ph: op == "remove" and ph == "after"
    else:
        raise AssertionError(when)
    return PodLost, (real_put, real_remove)


@pytest.mark.parametrize("when", ["uploading the new save point", "verifying the new save point",
                                  "handoff not finished", "the old save point's removal failed"])
def test_an_interrupted_rotation_is_taken_over_from_a_durable_save_point_never_from_step_0(tmp_path, monkeypatch,
                                                                                         when):
    """The registered two-copy rotation (the review of 2026-11-28): from the first durable save point on, a valid and
    discoverable copy exists at every interruption. Attempt 1's mirror publishes step 1104, then is cut while publishing
    step 2208; the dev box holds only what its last poll pulled (step 1104's record). Attempt 2 enters through the real
    driver (`train_driver.main --resume`): it restores the latest save point the relay lists and verifies, and the
    trainer resumes from it -- never from the initialization."""
    _eval_set_or_skip()
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization import train_driver as TD
    from stages.teacher_parent_initialization.tests.test_takeover import FakeRelay, save_point
    relay = FakeRelay()
    monkeypatch.setattr(R, "run_online", relay)
    arm = "depth_loop_kept"
    _, plan = _plan_for(tmp_path, arm, monkeypatch)
    u = plan["units"][0]
    out1 = tmp_path / "attempt1/store/out"
    out_dir, ev_unit = Path(u["config"]["out_dir"]), out1 / u["unit"]
    prefix = f"{plan['relay_prefix_root']}/{arm}/{u['unit']}"
    m = TD.SavepointMirror(u["unit"], out_dir, ev_unit, int(u["config"]["schedule"]["total_steps"]), prefix,
                           d=TD.durability(plan))
    save_point(out_dir, 1104)
    assert m.mirror_once()["handoff"]["verified"]
    devbox = tmp_path / "devbox/store/out"
    shutil.copytree(out1, devbox)                                  #: the poll's last copy: step 1104 only
    save_point(out_dir, 2208)
    PodLost, _ = _cut(relay, when)
    try:
        m.mirror_once()
        m.mirror_once()                                            #: a second round: removal / listing / handoff
    except PodLost:
        pass
    relay.crash = lambda op, p, ph: False
    shutil.rmtree(tmp_path / "pod")                                #: the pod and its local checkpoints are gone
    listed = {t for t in ("step_001104", "step_002208")
              if f"{prefix}/savepoints/{t}/{R.POINTER}" in relay.files
              and f"{prefix}/savepoints/{t}/model/model.safetensors" in relay.files}
    assert "step_001104" in listed or "step_002208" in listed      #: never zero durable copies
    got = _run(tmp_path, monkeypatch, arm, tmp_path / "attempt2/store/out", resume=devbox)
    assert got["rc"] == 0, got["units"].get("error")
    train = [s for s in got["seen"] if "engine_check" not in s]
    assert len(train) == 1 and train[0]["resume"] is True, train
    assert train[0]["resumed_from"] in listed
    row = got["units"]["units"][u["unit"]]
    assert row["restored_savepoint"]["tag"] == train[0]["resumed_from"]


def test_the_rotation_never_leaves_the_relay_without_a_durable_save_point():
    """The relay arithmetic the launch gate asks for is the two-copy rotation's: each new save point beside the
    previous one, the final beside the last; no single-copy branch exists."""
    from stages.depth_merge import plan as PL
    from stages.single_operator_budget import launch as SL
    from stages.teacher_parent_initialization import train_driver as TD
    assert not hasattr(TD, "savepoint_copies") and not hasattr(TD, "remove_before_upload")
    sizes = __import__("stages.depth_merge.session", fromlist=["x"]).checkpoint_bytes()
    plan = json.loads(PL.out_path("depth_loop_kept").read_text())
    assert "savepoint_copies" not in plan["durability"]
    need = SL.rotation_need(plan, {}, sizes)
    assert need["peak_bytes"] == 2 * sizes["save_point"]
    trace = need["trace"]
    for i, row in enumerate(trace):
        if "removed" in row["step"]:
            assert "uploaded" in trace[i - 1]["step"] or "removed" in trace[i - 1]["step"]


@pytest.mark.parametrize("arm,first_gib", [("depth_loop_kept", 39.99), ("depth_loop_split", 44.51)])
def test_the_launch_gate_asks_the_relay_for_the_storage_plans_need_margin_included(monkeypatch, arm, first_gib):
    """The launch gate (`session.relay_room`) and the storage plan share `session.training_relay_need`: a first run
    needs two overlapping save points + the registered 1 GiB margin, at the ARM's own sizes (V2-D 39.99 GiB, V2-M
    44.51 GiB with v1-new's 18 blocks), so half a GiB less headroom is REFUSED and half a GiB more accepted; a takeover
    holding a valid save point needs its remaining rotation + the same margin."""
    from types import SimpleNamespace
    import aadistill.runtime.hub_capacity as HC
    from stages.depth_merge import plan as PL
    from stages.depth_merge import session as S
    from stages.depth_merge import storage as ST
    from stages.depth_recurrence import launch as L
    from stages.single_operator_budget import launch as SL
    G = 2 ** 30
    if not Path("~/.cache/huggingface/token").expanduser().is_file():
        pytest.skip("no hub token file to read (the gate reads it before asking)")
    plan = json.loads(PL.out_path(arm).read_text())
    unit = plan["unit_order"][0]
    state = {"now": {}}
    monkeypatch.setattr(SL, "reclaim_superseded", lambda arm_, plan=None, record=None: {"stub": True})
    #: the whole relay state is the stand-in here; the gate's content check (`session.restorable_content`) is part of it
    monkeypatch.setattr(SL, "relay_state", lambda arm_, plan=None, content=None: state["now"])
    room = {"bytes": 0}
    asked = []
    monkeypatch.setattr(HC, "would_accept", lambda repo, sizes, tok: asked.append(sum(sizes)) or SimpleNamespace(
        accepted=sum(sizes) <= room["bytes"], __str__=lambda self: "answer"))
    first = S.training_relay_need(arm, plan, {})
    assert first["need_gib"] == first_gib and first["margin_bytes"] == G
    assert first["need_bytes"] == ST.v2_sequence()["sessions"][arm]["need_bytes"]       #: the plan's own figure
    for gib, ok in ((first_gib - 0.5, False), (first_gib + 0.5, True)):
        room["bytes"] = int(gib * G)
        got, msg = S.relay_room(L.VARIANT, L.LOOP_KIND, arm, {})
        assert got is ok, (gib, msg)
        assert asked[-1] == first["need_bytes"]                    #: margin included, never the bare peak
    #: a takeover that holds a valid save point: the rest of the rotation + the margin
    state["now"] = {unit: {"save_points": [1104]}}
    take = S.training_relay_need(arm, plan, state["now"])
    sp = S.checkpoint_bytes(arm=arm)["save_point"]
    assert take["need_bytes"] == sp + G                            #: the next save point beside the held one
    room["bytes"] = take["need_bytes"] - 1
    assert S.relay_room(L.VARIANT, L.LOOP_KIND, arm, {})[0] is False
    room["bytes"] = take["need_bytes"]
    assert S.relay_room(L.VARIANT, L.LOOP_KIND, arm, {})[0] is True


def test_a_grant_of_v2d_alone_funds_v2d_with_its_bound_plan_and_nothing_else(tmp_path):
    """The maintainer's 2026-11-29 grant: part of the two-arm proposal. `SE.write_grant(arms=...)` keeps only the
    granted arm's terms (ceiling = its cap), states the raised project cap and binds the arm's plan, plan sha256 and
    init record; `grant_scope_problems` (issue, launch, budget) refuses another arm and a plan that moved."""
    from stages.depth_merge import session as S
    from stages.depth_recurrence import launch as L
    st = L.VARIANT.study()
    for f in (*L.VARIANT.identity_files, str(L.VARIANT.proposal_path(L.LOOP_KIND))):
        link_into(tmp_path, f)
    b = S.grant_bindings(L.VARIANT, L.LOOP_KIND, ("depth_loop_kept",))
    gp = S.SE.write_grant(st, decision="test", granted_by="test", root=tmp_path, kind=L.LOOP_KIND,
                          arms=("depth_loop_kept",), project_cap_usd=1189.30, bindings=b)
    g = {**json.loads(Path(gp).read_text()), "_source": "g"}
    prop = json.loads((REPO / L.VARIANT.proposal_path(L.LOOP_KIND)).read_text())
    assert list(g["kinds"][L.LOOP_KIND]["per_arm"]) == ["depth_loop_kept"] and list(g["terms"]) == ["depth_loop_kept"]
    assert g["ceiling_usd"] == g["per_session_hard_cap_usd"] == \
        prop["kinds"][L.LOOP_KIND]["per_arm"]["depth_loop_kept"]["per_session_hard_cap_usd"]
    assert g["proposal_totals"]["ceiling_usd"] == prop["ceiling_usd"] and g["arms_granted"] == ["depth_loop_kept"]
    assert g["project_cumulative_cap_usd"] == 1189.30 and g["project_cap_before_usd"] == prop["project_cumulative_cap_usd"]
    assert g["bound"]["depth_loop_kept"]["plan_sha256"] == sha(REPO / S.plan_path("depth_loop_kept"))
    assert S.grant_scope_problems(L.VARIANT, L.LOOP_KIND, "depth_loop_kept", g) == []
    assert S.grant_scope_problems(L.VARIANT, L.LOOP_KIND, "depth_loop_split", g)      #: not granted
    assert S.session_terms(L.VARIANT, L.LOOP_KIND, "depth_loop_split", g) == {}          #: and no cap to issue at
    #: V2-D's terminal state closes V2-D alone: its remainder void, V2-M still a matter for a later grant
    shut = {**g, "arms_closed": {"depth_loop_kept": {"utc": "t", "why": "complete", "void_usd": 1.0}}}
    assert any("void" in x for x in S.grant_scope_problems(L.VARIANT, L.LOOP_KIND, "depth_loop_kept", shut))
    later = {**shut, "arms_granted": ["depth_loop_kept", "depth_loop_split"], "bound": {}}
    assert S.grant_scope_problems(L.VARIANT, L.LOOP_KIND, "depth_loop_split", later) == []
    moved = {**g, "bound": {"depth_loop_kept": {**b["depth_loop_kept"], "plan_sha256": "0" * 64}}}
    assert any("plan_sha256" in x for x in S.grant_scope_problems(L.VARIANT, L.LOOP_KIND, "depth_loop_kept", moved))
    link_into(tmp_path / "other", str(L.VARIANT.proposal_path(L.LOOP_KIND)))
    with pytest.raises(S.SE.AuthorizationError, match="proposes arms"):              #: an arm it never proposed
        S.SE.write_grant(st, decision="t", granted_by="t", root=tmp_path / "other", kind=L.LOOP_KIND,
                         arms=("depth_loop_hidden",))


def test_a_later_grant_of_v2m_funds_v2m_alone_inside_its_own_cumulative_ceiling(tmp_path):
    """The maintainer's 2026-11-30 decision: V2-M's own grant in the kind's EXISTING file (`SE.write_arm_grant`,
    ``arm_grants.depth_loop_split``). V2-D's grant -- its terms, spend, closure and void remainder -- is unchanged and
    still refuses V2-D; V2-M's envelope counts V2-M's runs only, so V2-D's spend is not deducted from V2-M's ceiling
    and V2-D's void remainder funds nothing; V2-M's attempts accumulate and a cap past what its ceiling leaves is
    refused; the arm's grant binds V2-M's plan and states the raised project cap (`derive_budget.latest_project_cap`)."""
    from maintenance.consolidation import derive_budget as DB
    from stages.depth_merge import proposal as PR
    from stages.depth_merge import session as S
    from stages.depth_recurrence import launch as L
    from stages.reasoning_inheritance.layer_merge_launch import reserve_problems
    st, K = L.VARIANT.study(), L.LOOP_KIND
    m_prop = str(PR.V2M_PROPOSAL.relative_to(REPO))
    for f in (*L.VARIANT.identity_files, str(L.VARIANT.proposal_path(K)), m_prop):
        link_into(tmp_path, f)
    gp = S.SE.write_grant(st, decision="d", granted_by="m", root=tmp_path, kind=K, arms=("depth_loop_kept",),
                          project_cap_usd=1189.30, bindings=S.grant_bindings(L.VARIANT, K, ("depth_loop_kept",)))
    d = json.loads(gp.read_text())
    d["arms_closed"] = {"depth_loop_kept": {"utc": "t", "why": "complete", "spent_usd": 27.8947, "void_usd": 28.6653}}
    d["granted_utc"] = "2026-11-29"                                                       #: V2-D's grant, a day earlier
    gp.write_text(json.dumps(d, indent=1) + "\n")
    before = json.loads(gp.read_text())
    with pytest.raises(S.SE.AuthorizationError, match="closed depth_loop_kept"):           #: a closed arm stays closed
        S.SE.write_arm_grant(st, kind=K, arm="depth_loop_kept", proposal=m_prop, decision="x", granted_by="m",
                             root=tmp_path)
    S.SE.write_arm_grant(st, kind=K, arm="depth_loop_split", proposal=m_prop, decision="M", granted_by="m",
                         root=tmp_path, ceiling_usd=49.0, project_cap_usd=1210.0,
                         bindings=S.grant_bindings(L.VARIANT, K, ("depth_loop_split",)))
    after = json.loads(gp.read_text())
    assert {k: x for k, x in after.items() if k != "arm_grants"} == before             #: V2-D's grant untouched
    with pytest.raises(S.SE.AuthorizationError, match="written once"):
        S.SE.write_arm_grant(st, kind=K, arm="depth_loop_split", proposal=m_prop, decision="M", granted_by="m",
                             root=tmp_path, ceiling_usd=49.0)
    gd = S.SE.grant(st, tmp_path, kind=K, arm="depth_loop_kept")
    assert gd["ceiling_usd"] == before["ceiling_usd"] and "_arm" not in gd
    assert any("void" in x for x in S.grant_scope_problems(L.VARIANT, K, "depth_loop_kept", gd))
    gm = S.SE.grant(st, tmp_path, kind=K, arm="depth_loop_split")
    prop = json.loads(PR.V2M_PROPOSAL.read_text())
    cap = prop["kinds"][K]["per_arm"]["depth_loop_split"]["per_session_hard_cap_usd"]
    assert gm["ceiling_usd"] == 49.0 and gm["per_session_hard_cap_usd"] == cap <= 49.0
    assert gm["project_cumulative_cap_usd"] == 1210.0 and gm["project_cap_before_usd"] == 1189.3
    assert gm["arms_granted"] == ["depth_loop_split"] and gm["arms_closed"] == before["arms_closed"]
    assert S.grant_scope_problems(L.VARIANT, K, "depth_loop_split", gm) == []
    assert S.session_terms(L.VARIANT, K, "depth_loop_split", gm)["driver_minutes"] == \
        prop["terms"]["depth_loop_split"]["driver_minutes"]
    #: the arm's envelope counts its own runs: V2-D's three attempts are V2-D's
    runs = tmp_path / st.logs / "runs"

    def run(name, arm, usd):
        (runs / name / "governance").mkdir(parents=True)
        (runs / name / "closeout").mkdir(parents=True)
        (runs / name / "governance/authorization.json").write_text(json.dumps(
            {"plan_id": st.plan_id, "stage_conditions": {"kind": K, "arm": arm}}))
        (runs / name / "closeout/outcome.json").write_text(json.dumps({"money": {"all_in_usd": usd}}))
    for i, usd in enumerate((0.269, 0.7012, 26.9245)):
        run(f"d{i}", "depth_loop_kept", usd)
    env = S.SE.envelope(st, gm, tmp_path, K)
    assert env == {"ceiling_usd": 49.0, "spent_usd": 0.0, "remaining_usd": 49.0, "runs": []}
    assert S.SE.envelope(st, gd, tmp_path, K)["spent_usd"] == 27.8947                     #: V2-D's own account
    pos = {"project_cap_usd": 1210.0, "project_remaining_usd": 50.36, "balance_usd": 50.37}
    assert S.SE.funding_problems(cap, gm, env, pos) == [] and reserve_problems(cap, gm, env, pos) == []
    run("m1", "depth_loop_split", 30.0)                                                    #: V2-M's first attempt
    env = S.SE.envelope(st, gm, tmp_path, K)
    assert env["spent_usd"] == 30.0 and env["remaining_usd"] == 19.0
    assert S.SE.funding_problems(cap, gm, env, pos)                                        #: the full cap no longer fits
    assert reserve_problems(19.01, gm, env, pos) and not reserve_problems(19.0, gm, env, pos)
    run("m2", "depth_loop_split", 19.0)
    assert S.SE.envelope(st, gm, tmp_path, K)["remaining_usd"] == 0.0
    #: and V2-M's spend is not V2-D's: the top-level grant leaves out the arms with a grant of their own
    assert S.SE.envelope(st, gd, tmp_path, K)["spent_usd"] == 27.8947
    #: the raised project cap is the newest grant's, read from the arm's grant
    got = DB.latest_project_cap(tmp_path, None)
    assert got["cap_usd"] == 1210.0 and got["owner"].endswith(":: arm_grants.depth_loop_split")


def test_v2ms_own_execution_entry_sets_its_kd_chunk_and_leaves_v2ds_plan_its_derivation(tmp_path, monkeypatch):
    """After V2-M's measured out-of-memory error (attempt 1, step 257, forward_loss), the design's next on_oom step --
    loss.kd_chunk 512 -> 256 -- lives in V2-M's own execution file: the unit's config carries it (a declared
    deviation, nothing else of SOB1's unit moves), the trainer environment is the variant's, and V2-D's completed plan,
    which binds the variant's execution.json, still derives byte for byte. Any other loss key is refused."""
    from stages.depth_merge import plan as PL
    m = json.loads((REPO / PL.out_path("depth_loop_split").relative_to(REPO)).read_text())
    cfg = m["units"][0]["config"]
    assert cfg["loss"]["kd_chunk"] == 256 and m["execution"]["loss"] == {"kd_chunk": 256}
    assert m["execution"]["source"]["path"] == str(PL.EXECUTION_BY_ARM["depth_loop_split"].relative_to(REPO))
    base = json.loads(PL.EXECUTION_RECURRENT.read_text())["arms"]
    assert base["depth_loop_split"]["trainer_env"] == base["depth_loop_kept"]["trainer_env"]
    #: from attempt 3 (attempt 2's out-of-memory error at step 7,486): the variant's environment plus the gradients'
    #: host offload, which changes no number (tests/training/test_train.py) and is outside the config and its hash
    assert m["execution"]["trainer_env"] == {**base["depth_loop_split"]["trainer_env"], "AADISTILL_GRAD_HOST_OFFLOAD": "1"}
    assert m["derivation_checks"]["depth_loop_split-s20260726"]["outside_declared"] == []
    assert "loss.kd_chunk" in m["derivation_checks"]["depth_loop_split-s20260726"]["differs_from_sob1_depth_unit"]
    k = json.loads((REPO / PL.out_path("depth_loop_kept").relative_to(REPO)).read_text())
    assert "kd_chunk" not in k["units"][0]["config"]["loss"] and k["execution"]["source"]["sha256"] == sha(
        PL.EXECUTION_RECURRENT)
    assert PL.render(PL.derive("depth_loop_kept", REPO / k["init_record"]["path"])) == \
        PL.out_path("depth_loop_kept").read_text()
    bad = json.loads(PL.EXECUTION_BY_ARM["depth_loop_split"].read_text())
    bad["arms"]["depth_loop_split"]["loss"] = {"kd_chunk": 256, "kd_temperature": 2}
    f = tmp_path / "x.json"
    f.write_text(json.dumps(bad))
    monkeypatch.setitem(PL.EXECUTION_BY_ARM, "depth_loop_split", f)
    monkeypatch.setattr(PL, "REPO", tmp_path)
    with pytest.raises(PL.PlanError, match="kd_temperature"):
        PL.execution_of("depth_loop_split")


def test_a_failed_engine_check_trains_nothing(tmp_path, monkeypatch):
    _eval_set_or_skip()
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization.tests.test_takeover import FakeRelay
    monkeypatch.setattr(R, "run_online", FakeRelay())
    _plan_for(tmp_path, "depth_loop_kept", monkeypatch)
    got = _run(tmp_path, monkeypatch, "depth_loop_kept", tmp_path / "a/store/out", engine_status=("FAIL",))
    assert got["rc"] != 0 and got["units"]["terminal"] == "RUN_FAILED" and got["trained"] == []
    assert "engine validation failed" in got["units"]["error"]["error"]
    status = (tmp_path / "status_depth_loop_kept.log").read_text()
    assert "ENGINE_CHECK_FAILED" in status and "TRAIN_START" not in status


# ---- the engine check's gate and its HF part on the CPU ---------------------------------------------------------------

def _plans():
    from stages.depth_merge import plan as PL
    return {a: json.loads(PL.out_path(a).read_text()) for a in ("depth_loop_kept", "depth_loop_split")}


def test_the_engine_gate_reads_each_check_against_the_control_and_needs_the_fault_to_fail():
    from stages.depth_recurrence import engine_check as EC
    kept = _plans()["depth_loop_kept"]
    assert good_record(kept)["status"] == "PASS"
    worse = good_record(kept, **{"metrics.vllm_generation.recurrent.top1_agreement": 0.9})
    assert worse["status"] == "FAIL" and not worse["checks"]["vllm_generation"]
    blind = good_record(kept, **{"metrics.hf_cache.shared_cache_fault.top1_agreement": 0.99,
                                 "metrics.hf_cache.shared_cache_fault.mean_abs_dlogp": 0.01})
    assert blind["status"] == "FAIL" and not blind["checks"]["sensitivity_fault_fails"]
    short = good_record(kept, **{"metrics.hf_cache.recurrent.cache_entries": 16})
    assert short["status"] == "FAIL"
    assert EC.record_problems(good_record(kept), kept, env=ENV) == []


@pytest.mark.parametrize("why,edit", [
    ("vLLM scored no position", {"metrics.vllm_generation.recurrent.positions": 0,
                                 "metrics.vllm_generation.recurrent.top1_agreement": None,
                                 "metrics.vllm_generation.recurrent.mean_abs_dlogp": None,
                                 "metrics.vllm_generation.recurrent.max_abs_dlogp": None}),
    ("both paths zero, which a relative gate would pass", {
        "metrics.vllm_generation.recurrent.positions": 0, "metrics.vllm_generation.control.positions": 0,
        "metrics.vllm_generation.recurrent.mean_abs_dlogp": 0.0, "metrics.vllm_generation.control.mean_abs_dlogp": 0.0}),
    ("a short vLLM output", {"vllm_outputs.recurrent.lengths": [64, 64, 64, 12]}),
    ("a missing output", {"vllm_outputs.control.n_outputs": 3}),
    ("a stop that is not the length rule", {"vllm_outputs.recurrent.finish_reasons": ["length", "stop", "length",
                                                                                      "length"]}),
    ("log-probabilities that do not match the tokens", {"vllm_outputs.recurrent.logprob_lengths": [64, 64, 63, 64]}),
    ("a non-finite log-probability", {"vllm_outputs.control.all_logprobs_finite": False}),
    ("a non-finite metric", {"metrics.hf_cache.control.mean_abs_dlogp": float("nan")}),
    ("a missing check", {"metrics.hf_cache.shared_cache_fault": None}),
])
def test_an_incomplete_or_empty_engine_result_is_never_a_pass(why, edit):
    from stages.depth_recurrence import engine_check as EC
    kept = _plans()["depth_loop_kept"]
    rec = good_record(kept, **edit)
    assert rec["status"] == "FAIL" and rec["checks"] == {"complete": False}, why
    forged = {**rec, "status": "PASS"}                          #: a PASS string over incomplete metrics
    assert EC.record_problems(forged, kept, env=ENV), why


@pytest.mark.parametrize("what", ["recurrent_config_sha256", "execution", "control_config_sha256", "inputs", "pack",
                                  "gate", "implementation", "check_code"])
def test_a_pass_bound_to_another_model_config_input_threshold_or_code_is_refused(what):
    from stages.depth_recurrence import engine_check as EC
    kept = _plans()["depth_loop_kept"]
    rec = good_record(kept)
    rec["binding"][what] = "another"
    assert any(what in x for x in EC.record_problems(rec, kept, env=ENV))
    #: the thresholds in force are the registered ones: a record whose gate differs is not this protocol's
    assert EC.record_problems(good_record(kept), kept, env={**ENV, "vllm": {"vllm": "0.28.0", "torch": "t2"}})


def test_the_control_is_the_recurrent_model_unrolled_and_computes_the_same_logits(tmp_path):
    """The control (2026-11-29, after V2-D's first session): the staged weights unrolled into a stock Qwen3 of the
    logical layers. In float32 on the CPU it gives the recurrent model's logits, with its own cache entry per layer;
    its config is the plan's recurrent config as a stock Qwen3."""
    import sys
    sys.path.insert(0, str(REPO / "tests/models"))
    from test_recurrent_depth import SCHED, ids, recurrent
    from transformers import Qwen3ForCausalLM
    from stages.depth_recurrence import engine_check as EC
    m = recurrent(sched=SCHED, dtype=torch.float32)
    src = tmp_path / "student"
    m.save_pretrained(src)
    plan = {"units": [{"initialization": {"recurrent_config": {"text": (src / "config.json").read_text()},
                                          "execution": {"layer_to_block": SCHED}}}]}
    d = EC.unrolled_dir(src, tmp_path / "work", plan)
    cfg = json.loads((d / "config.json").read_text())
    assert cfg["model_type"] == "qwen3" and cfg["architectures"] == ["Qwen3ForCausalLM"]
    assert cfg["num_hidden_layers"] == len(SCHED) and "layer_to_block" not in cfg
    u = Qwen3ForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
    x = ids(t=9)
    with torch.no_grad():
        a, b = m(x, use_cache=False).logits, u(x, use_cache=False).logits
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)
        assert len(u(x, use_cache=True).past_key_values.layers) == len(SCHED)
    #: the weights are built beside the staged init, outside the evidence directory a poll copies (attempt 2)
    assert EC.control_root(Path("/workspace/depth_recurrence/init/depth_loop_kept")) == \
        Path("/workspace/depth_recurrence/init/.depth_loop_kept.engine_check_control")
    #: the layers are independent copies, not one module: the unrolled model has a parameter set per logical layer
    assert len([n for n, _ in u.named_parameters() if n.startswith("model.layers.")]) == \
        len(SCHED) / (max(SCHED) + 1) * len([n for n, _ in m.named_parameters() if n.startswith("model.layers.")])


def test_the_control_is_built_from_an_inner_model_file_as_from_a_causal_lm_file(tmp_path):
    """R's untrained init (the V3-MSE-R arm's) is an inner-model file: ``embed_tokens.*``, ``layers.*``, ``norm.*``,
    no ``model.`` prefix. The control unrolls it exactly as it unrolls a causal-LM file -- every logical layer its
    block's copy, written in the causal-LM names a stock Qwen3 loads -- and gives the recurrent model's logits (formal
    attempt 1 of 2026-12-12 stopped at the engine check on these names)."""
    import sys
    sys.path.insert(0, str(REPO / "tests/models"))
    from test_recurrent_depth import SCHED, ids, recurrent
    from safetensors.torch import save_file
    from transformers import Qwen3ForCausalLM
    from stages.depth_recurrence import engine_check as EC
    m = recurrent(sched=SCHED, dtype=torch.float32)
    full, inner = tmp_path / "full", tmp_path / "inner"
    m.save_pretrained(full)
    inner.mkdir()
    save_file({k: v.detach().clone().contiguous() for k, v in m.model.state_dict().items()},
              str(inner / "model.safetensors"), metadata={"format": "pt"})
    (inner / "config.json").write_text((full / "config.json").read_text())
    plan = {"units": [{"initialization": {"recurrent_config": {"text": (full / "config.json").read_text()},
                                          "execution": {"layer_to_block": SCHED}}}]}
    from safetensors import safe_open
    got = {}
    for name, src in (("full", full), ("inner", inner)):
        d = EC.unrolled_dir(src, tmp_path / f"work_{name}", plan)
        with safe_open(str(d / "model.safetensors"), framework="pt") as f:
            got[name] = {k: f.get_tensor(k) for k in f.keys()}
        u = Qwen3ForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
        x = ids(t=9)
        with torch.no_grad():
            assert torch.allclose(m(x, use_cache=False).logits, u(x, use_cache=False).logits, atol=1e-5, rtol=1e-5)
    assert set(got["inner"]) == set(got["full"]) and all(k.startswith("model.") for k in got["inner"])
    assert all(torch.equal(got["inner"][k], got["full"][k]) for k in got["full"])
    assert len({k.split(".")[2] for k in got["inner"] if k.startswith("model.layers.")}) == len(SCHED)


def test_the_engine_check_loads_at_the_formal_evaluations_context_and_refuses_another():
    """The maintainer's 2026-11-29 fix: the vLLM probes load at the plan's formal evaluation context (8,192 through the
    runners' resolve_context), not a fixed 1,024; the plan states it, the record binds it, and an engine that ran at
    another length -- or reports none -- is refused. The inputs stay short (448 positions)."""
    from stages.depth_recurrence import engine_check as EC
    for arm, plan in _plans().items():
        ctx = EC.engine_context(plan)
        assert ctx["max_model_len"] == 8192 == plan["evaluation_protocol"]["context"]["tokens"]
        assert ctx["inputs_positions"] == 448 and plan["engine_validation"]["engine_context"] == ctx
        assert EC.expected_binding(plan)["engine_context"] == ctx
        assert EC.record_problems(good_record(plan), plan, env=ENV) == []
        short = good_record(plan, **{"vllm_outputs.recurrent.engine_max_model_len": 1024})
        assert any("max_model_len 1024" in x for x in EC.record_problems(short, plan, env=ENV))
        unknown = good_record(plan, **{"vllm_outputs.control.engine_max_model_len": None})
        assert EC.record_problems(unknown, plan, env=ENV)
        rebound = good_record(plan)
        rebound["binding"]["engine_context"] = {**ctx, "max_model_len": 1024}
        assert any("engine_context" in x for x in EC.record_problems(rebound, plan, env=ENV))


def test_a_pass_stands_only_for_its_own_schedule_and_d_s_never_for_m(tmp_path):
    """Each arm's record stands for its own plan; V2-D's PASS (16 blocks) is refused for V2-M's plan (18 blocks: another
    recurrent config, execution, source and validated weights) -- the mapping changed, so the reuse premise is gone."""
    from stages.depth_recurrence import engine_check as EC
    plans = _plans()
    for arm, plan in plans.items():
        rec = good_record(plan)
        assert rec["validated_weights_sha256"]["model.safetensors"] == plan["init_record"]["model_safetensors_sha256"]
        assert EC.record_problems(rec, plan, env=ENV) == []
    d_rec = good_record(plans["depth_loop_kept"])
    bad = EC.record_problems(d_rec, plans["depth_loop_split"], env=ENV)
    for what in ("source.arm", "binding.recurrent_config_sha256", "binding.execution", "validated"):
        assert any(what in x for x in bad), (what, bad)
    other = json.loads(json.dumps(plans["depth_loop_kept"]))
    other["units"][0]["initialization"]["recurrent_config"]["sha256"] = "1" * 64
    other["units"][0]["initialization"]["execution"]["layer_to_block"] = list(range(36))
    assert EC.record_problems(d_rec, other, env=ENV)
    #: a docstring edit leaves the implementation's identity alone; a statement edit does not
    src = REPO / EC.IMPLEMENTATION[0]
    root = tmp_path / "root"
    for rel in EC.IMPLEMENTATION:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, root / rel)
    base = EC.source_identity(root=root)[EC.IMPLEMENTATION[0]]
    text = src.read_text()
    (root / EC.IMPLEMENTATION[0]).write_text(text.replace('"""', '"""Reworded. ', 1))
    assert EC.source_identity(root=root)[EC.IMPLEMENTATION[0]] == base
    (root / EC.IMPLEMENTATION[0]).write_text(text + "\nX_CHANGED = 1\n")
    assert EC.source_identity(root=root)[EC.IMPLEMENTATION[0]] != base


@pytest.mark.parametrize("why,edit", [
    ("a missing source", lambda r, P, a: r.pop("source")),
    ("another arm's session", lambda r, P, a: r["source"].update(
        arm="depth_loop_split" if a == "depth_loop_kept" else "depth_loop_kept")),
    ("another unit", lambda r, P, a: r["source"].update(unit=f"{a}-s20260801")),
    ("another init record", lambda r, P, a: r["source"].update(init_record_sha256="0" * 64)),
    ("another execution", lambda r, P, a: r["source"].update(execution_digest="0" * 64)),
    ("the other arm's weights validated", lambda r, P, a: r.update(validated_weights_sha256={
        "model.safetensors": P["depth_loop_split" if a == "depth_loop_kept" else "depth_loop_kept"]["init_record"]
        ["model_safetensors_sha256"]})),
    ("no weights recorded", lambda r, P, a: r.pop("validated_weights_sha256")),
])
def test_a_record_not_made_in_the_arms_own_session_on_its_init_is_refused(why, edit):
    from stages.depth_recurrence import engine_check as EC
    plans = _plans()
    for arm in plans:
        rec = good_record(plans[arm])
        assert EC.source_problems(rec, plans[arm]) == []
        edit(rec, plans, arm)
        assert EC.source_problems(rec, plans[arm]) and EC.record_problems(rec, plans[arm], env=ENV), (why, arm)


def test_the_inputs_are_the_packs_content_and_the_prompts_are_rebuilt_from_it(tmp_path, monkeypatch):
    """The same data_dir with other content is another input; the prompts are not merely recorded: re-derived."""
    from stages.depth_recurrence import engine_check as EC
    plans = _plans()
    rec = good_record(plans["depth_loop_kept"])
    other = json.loads(json.dumps(plans["depth_loop_kept"]))
    other["units"][0]["data"]["files_sha256"]["blocks.npz"] = "1" * 64          #: same path, other bytes
    assert any("binding.pack" in x for x in EC.record_problems(rec, other, env=ENV))
    #: the pack on disk is re-hashed: a directory with the plan's file names but other bytes is refused
    fake = tmp_path / "pack"
    fake.mkdir()
    for n in plans["depth_loop_kept"]["units"][0]["data"]["files_sha256"]:
        (fake / n).write_bytes(b"other bytes")
    moved = json.loads(json.dumps(plans["depth_loop_kept"]))
    moved["units"][0]["config"]["data_dir"] = str(fake)
    assert len(EC.pack_problems(moved)) == 3
    #: the prompts: rebuilt and compared (the pack check stubbed here; the real one just above)
    seqs = [[1, 2, 3], [4, 5, 6]]
    monkeypatch.setattr(EC, "pack_problems", lambda plan, root=None: [])
    monkeypatch.setattr(EC, "pack_prompts", lambda u: seqs)
    rec = good_record(plans["depth_loop_kept"])        #: made under the patched probe (its code identity included)
    rec["binding"]["prompts_sha256"] = EC.prompts_digest(seqs)
    assert EC.input_problems(rec, plans["depth_loop_kept"]) == []
    assert EC.record_problems(rec, plans["depth_loop_kept"], env=ENV, verify_inputs=True) == []
    rec["binding"]["prompts_sha256"] = EC.prompts_digest([[1, 2, 3], [4, 5, 7]])
    assert EC.input_problems(rec, plans["depth_loop_kept"])
    assert EC.record_problems(rec, plans["depth_loop_kept"], env=ENV, verify_inputs=True)


def test_the_real_pack_rehashes_to_the_plan_and_gives_the_registered_prompts():
    from stages.depth_recurrence import engine_check as EC
    kept = _plans()["depth_loop_kept"]
    if EC.pack_problems(kept):
        pytest.skip("the training pack is not on this machine")
    seqs = EC.pack_prompts(kept["units"][0])
    assert len(seqs) == EC.INPUTS["n_prompts"] and all(len(s) == EC.INPUTS["prompt_tokens"] + EC.INPUTS["new_tokens"]
                                                       for s in seqs)
    rec = good_record(kept)
    rec["binding"]["prompts_sha256"] = EC.prompts_digest(seqs)
    assert EC.input_problems(rec, kept) == []


def test_adopt_takes_only_an_arms_own_record(tmp_path, monkeypatch):
    from stages.depth_recurrence import engine_check as EC
    plans = _plans()
    assert EC.record_path("depth_loop_kept") != EC.record_path("depth_loop_split")
    bad = good_record(plans["depth_loop_kept"])
    bad.pop("source")
    p = tmp_path / "rec.json"
    p.write_text(json.dumps(bad))
    out = tmp_path / "adopted.json"
    with pytest.raises(EC.EngineCheckError, match="no source"):
        EC.adopt(p, "depth_loop_kept", dest=out)
    d_rec = tmp_path / "d.json"
    d_rec.write_text(json.dumps(good_record(plans["depth_loop_kept"])))
    with pytest.raises(EC.EngineCheckError, match="cannot be adopted for depth_loop_split"):
        EC.adopt(d_rec, "depth_loop_split", dest=out)                     #: D's record is not M's
    assert not out.exists()
    monkeypatch.setattr(EC, "input_problems", lambda rec, plan, root=None: [])     #: the pack check has its own test
    got = EC.adopt(d_rec, "depth_loop_kept", dest=out)
    assert out.read_bytes() == d_rec.read_bytes() and got["arm"] == "depth_loop_kept"


def test_v2m_never_trains_on_v2ds_pass(tmp_path, monkeypatch):
    """Neither committed plan reuses: the dev box binds no reused record for either arm. A V2-M plan altered to reuse
    V2-D's adopted PASS -- the old premise -- trains nothing on the pod: the record is bound to another schedule."""
    _eval_set_or_skip()
    from stages.depth_merge import plan as PL
    from stages.depth_merge import session as S
    from stages.depth_recurrence import engine_check as EC
    from stages.depth_recurrence import launch as L
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization.tests.test_takeover import FakeRelay
    for arm in ("depth_loop_kept", "depth_loop_split"):
        assert json.loads(PL.out_path(arm).read_text())["engine_validation"]["mode"] == "run"
        assert S.engine_validation_problems(arm) == []
        assert "engine_record_sha256" not in L.kind_conditions(L.LOOP_KIND, arm=arm)
    monkeypatch.setattr(R, "run_online", FakeRelay())
    _, plan = _plan_for(tmp_path, "depth_loop_split", monkeypatch)
    rec = tmp_path / "v2d_engine_check.json"
    rec.write_text(json.dumps(good_record(json.loads(PL.out_path("depth_loop_kept").read_text()))))
    plan["engine_validation"] = {**plan["engine_validation"], "mode": "reuse", "from_arm": "depth_loop_kept",
                                 "record": str(rec)}
    (tmp_path / "plan_depth_loop_split.json").write_text(json.dumps(plan))
    assert EC.record_problems(json.loads(rec.read_text()), plan, env=ENV)
    got = _run(tmp_path, monkeypatch, "depth_loop_split", tmp_path / "a/store/out")
    assert got["rc"] != 0 and got["trained"] == [] and "no engine validation stands" in got["units"]["error"]["error"]
    assert "TRAIN_START" not in (tmp_path / "status_depth_loop_split.log").read_text()


@pytest.mark.parametrize("base,blocks", [("KEPT", 16), ("SPLIT", 18)])
def test_each_real_schedule_shares_parameters_sums_gradients_and_caches_each_logical_layer(base, blocks):
    """The two mappings on a tiny recurrent model (the HF implementation, CPU, float64): the parameters are registered
    once per block, each block's gradient is the sum of its calls' gradients (against independent unrolled copies),
    the cache holds one entry per LOGICAL layer, and cached decoding equals the no-cache forward."""
    import sys
    sys.path.insert(0, str(REPO / "tests/models"))
    from test_recurrent_depth import ids, recurrent, unrolled_copies
    sched = SCH.schedule(base=base)["layer_to_block"]
    m = recurrent(sched=sched)
    names = [n for n, _ in m.named_parameters()]
    assert len(names) == len(set(names))
    assert sorted({int(n.split(".")[2]) for n in names if n.startswith("model.layers.")}) == list(range(blocks))
    copies = unrolled_copies(m)
    x = ids(t=7)
    m.train()
    copies.train()
    m(x, labels=x, use_cache=False).loss.backward()
    copies(x, labels=x, use_cache=False).loss.backward()
    cp = dict(copies.named_parameters())
    for n, prm in m.named_parameters():
        if n.startswith("model.layers."):
            b = int(n.split(".")[2])
            want = sum(cp[n.replace(f"layers.{b}.", f"layers.{q}.", 1)].grad for q, bb in enumerate(sched) if bb == b)
            assert torch.allclose(prm.grad, want, atol=1e-12, rtol=1e-9), n
    m.eval()
    with torch.no_grad():
        y = ids(n=1, t=5)
        out = m(y, use_cache=True)
        assert len(out.past_key_values.layers) == 36
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        step = m(nxt, past_key_values=out.past_key_values, use_cache=True).logits[:, -1]
        full = m(torch.cat([y, nxt], 1), use_cache=False).logits[:, -1]
        assert torch.allclose(step, full, atol=1e-10, rtol=1e-9)


def test_the_hf_cache_check_passes_the_real_cache_and_fails_the_shared_one_on_a_tiny_model():
    import sys
    sys.path.insert(0, str(REPO / "tests/training"))
    from test_hidden_state import student
    from stages.depth_recurrence import engine_check as EC
    torch.manual_seed(3)
    m = student(sched=[0, 1, 1, 1, 2]).eval()
    seqs = [torch.randint(0, m.config.vocab_size, (40,)).tolist() for _ in range(2)]
    good = EC.hf_cache_check(m, seqs, 24)
    bad = EC.hf_cache_check(m, seqs, 24, fault=True)
    assert good["positions"] == bad["positions"] == 2 * 16
    assert good["top1_agreement"] == 1.0 and good["max_abs_dlogp"] < 1e-4
    assert good["cache_entries"] == good["logical_layers"] == 5
    assert bad["top1_agreement"] < 1.0 or bad["max_abs_dlogp"] > 1e-2    #: another iteration's keys read
    assert not EC.passes(bad, good)                                   #: the gate sees it against a clean control
    from aadistill.initialization.adapters import recurrent_depth as RD
    assert RD.LogicalLayerCache.__name__ == "LogicalLayerCache"       #: the fault is undone


# ---- R1-R4 ----------------------------------------------------------------------------------------------------------------

def test_the_interaction_is_formed_item_by_item_and_resampled_with_all_four_records():
    from stages.depth_merge import analysis as A
    import random
    rnd = random.Random(7)
    items = [f"i{j}" for j in range(60)]
    groups = {f"g{j}": items[3 * j:3 * j + 3] for j in range(20)}
    y = {c: {i: rnd.random() < p for i in items} for c, p in (("V2-D", .3), ("V2-M", .4), ("D", .2), ("v1-new", .1))}
    row = A.recurrence_modes({"H-T": y}, groups, 1)["H-T"]
    e = lambda a, b: 100 * sum(int(y[a][i]) - int(y[b][i]) for i in items) / len(items)  # noqa: E731
    assert row["R1"]["estimate_pp"] == round(e("V2-D", "D"), 2)
    assert row["R2"]["estimate_pp"] == round(e("V2-M", "v1-new"), 2)
    assert row["R3"]["estimate_pp"] == round(e("V2-M", "V2-D"), 2)
    assert row["R4"]["estimate_pp"] == round(e("V2-M", "v1-new") - e("V2-D", "D"), 2)
    assert row["R4"]["estimate_pp"] == round(e("V2-M", "V2-D") - e("v1-new", "D"), 2)        #: the same, item for item
    lo, hi = row["R4"]["ci95_pp"]
    assert lo <= row["R4"]["estimate_pp"] <= hi
    #: recurrence changes nothing in either condition: the interaction is 0 in every resample
    same = {"V2-D": y["D"], "V2-M": y["v1-new"], "D": y["D"], "v1-new": y["v1-new"]}
    r0 = A.recurrence_modes({"H-T": same}, groups, 1)["H-T"]["R4"]
    assert r0["estimate_pp"] == 0 and r0["ci95_pp"] == [0.0, 0.0]
    #: a condition missing an item: nothing that needs it is computed
    part = {**y, "V2-M": {i: v for i, v in y["V2-M"].items() if i != "i0"}}
    rp = A.recurrence_modes({"H-T": part}, groups, 1)["H-T"]
    assert rp["R2"]["status"] == rp["R3"]["status"] == rp["R4"]["status"] == "not_computed"
    assert "estimate_pp" in rp["R1"] and rp["accuracy_pct"]["V2-M"] is None
    #: V2-M not executed (the 2026-11-29 round): R1 alone, and R2-R4 say why
    alone = {c: v for c, v in y.items() if c != "V2-M"}
    ra = A.recurrence_modes({"H-T": alone}, groups, 1, not_executed=("V2-M",))["H-T"]
    assert ra["R1"]["estimate_pp"] == row["R1"]["estimate_pp"] and ra["R1"]["ci95_pp"] == row["R1"]["ci95_pp"]
    assert all(ra[r]["status"] == "not_computed" and "V2-M not executed" in ra[r]["why"] for r in ("R2", "R3", "R4"))


def test_the_d_and_v1new_controls_are_the_registered_weights_whatever_path_they_are_read_from(monkeypatch):
    """The real D and v1-new evidence passes (and M's, which v1-new's own comparison reads); a replacement that is
    complete and self-consistent but bound to other weights -- through the default path or an explicit d_out -- is
    refused before anything is computed."""
    _eval_set_or_skip()
    from stages.depth_merge import analysis as A
    reg = A.registered_controls()
    assert reg["D"]["final_sha256"].startswith("5635c33e") and reg["M"]["final_sha256"].startswith("ed0ee3e1")
    assert reg["v1-new"]["final_sha256"].startswith("2ffba057")
    assert A.CONDITIONS == {"V2-D": "depth_loop_kept", "V2-M": "depth_loop_split", "D": "depth_only",
                            "v1-new": "depth_merge_split"}
    srcs = (("D", DC.sob1_depth_evidence()), ("M", DC.merged_control_evidence()), ("v1-new", DC.split_control_evidence()))
    if not all(Path(o).is_dir() for _, o in srcs):
        pytest.skip("the controls' secured evidence is not on this machine")
    real = {c: A.unit_sets_complete(o, reg[c]["arm"], 20260726) for c, o in srcs}
    assert all(A.control_problems(c, real[c]) == [] for c in real)
    other = {**real["D"], "final_sha256": "e4159f1f" + "0" * 56,               #: SOB1 depth's seed-2 final, say
             "set_weights_sha256": {m: "e4159f1f" + "0" * 56 for m in A.MODES}}
    assert len(A.control_problems("D", other)) == 3
    half = {**real["v1-new"], "set_weights_sha256": {**real["v1-new"]["set_weights_sha256"], "H-N": "1" * 64}}
    assert A.control_problems("v1-new", half) and "H-N" in A.control_problems("v1-new", half)[0]
    real_usc = A.unit_sets_complete
    monkeypatch.setattr(A, "unit_sets_complete", lambda out, arm, seed: (
        other if arm == DC.SOB1_DEPTH else real_usc(out, arm, seed)))
    with pytest.raises(SystemExit, match="the D control"):
        A.recurrence(Path("/nonexistent/kept"), Path("/nonexistent/split"), d_out=Path("/elsewhere/depth_only_copy"))
    with pytest.raises(SystemExit, match="the D control"):
        A.recurrence(Path("/nonexistent/kept"), Path("/nonexistent/split"))


def test_a_recurrent_config_that_does_not_hash_to_the_plans_is_refused(tmp_path):
    from stages.depth_merge import train_driver as DTD
    u = {"unit": "depth_loop_kept-s1", "initialization": {"recurrent_config": {"text": "{}\n", "sha256": "0" * 64,
                                                                         "path": "x"}}}
    with pytest.raises(DTD.DriverError):
        DTD.write_recurrent_config(u, tmp_path)


# ---- the real trainer on a tiny recurrent student: resume and save points ------------------------------------------

def test_a_resumed_recurrent_hidden_run_continues_exactly_and_saves_reload_on_the_schedule(tmp_path):
    import sys
    sys.path.insert(0, str(REPO / "tests/training"))
    from test_hidden_state import cfg as hcfg, hidden_cfg, student, teacher
    from test_train import toy_blocks
    from transformers import AutoModelForCausalLM
    from aadistill.initialization.adapters.families import register_custom_model_families
    from aadistill.training.train import Trainer
    register_custom_model_families()
    blocks = toy_blocks()

    def make(out):
        c = hcfg(out, hidden=hidden_cfg(1.0), gradient_checkpointing=True)
        c["checkpoint"] = {"save_every": 2, "keep_last": 3}
        c["schedule"]["total_steps"] = 4
        return c
    whole = Trainer(make(tmp_path / "w"), student(), blocks, teacher=teacher(), device="cpu")
    log_w = [whole.step_once() for _ in range(4)]
    part = Trainer(make(tmp_path / "p"), student(), blocks, teacher=teacher(), device="cpu")
    for _ in range(2):
        part.step_once()
    ck = part.save_checkpoint()
    back = AutoModelForCausalLM.from_pretrained(ck / "model", dtype=torch.float32)
    assert type(back).__name__ == "RecurrentDepthForCausalLM" and back.config.layer_to_block == [0, 1, 1, 2]
    resumed = Trainer(make(tmp_path / "p"), back, blocks, teacher=teacher(), device="cpu")
    resumed.restore(ck)
    log_r = [resumed.step_once() for _ in range(2)]
    for a, b in zip(log_w[2:], log_r):
        assert a["loss"] == pytest.approx(b["loss"], rel=1e-6) and a["hidden"] == pytest.approx(b["hidden"], rel=1e-6)
    for (n, p), (_, q) in zip(whole.student.named_parameters(), resumed.student.named_parameters()):
        assert torch.allclose(p, q, atol=1e-6), n
