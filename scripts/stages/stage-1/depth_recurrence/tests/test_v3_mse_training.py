"""V3-MSE-R's formal recovery as prepared at $0 (`v3_mse_training`, maintainer 2026-12-11).

* the design, the REAL init record, the plan and the monitor's step-0 record re-derive; the plan differs from R's
  seed-20260726 unit only in the declared fields (the preflight's own comparison, which must PASS);
* the 16 blocks run as the 36 logical layers of the expected table, block 14 (teacher layer 25) nine times; a model of
  this schedule shares its blocks' parameters and keeps one KV-cache entry per logical layer;
* with ``kd_scope = assistant`` the CE, KD and MSE rows are one set; the term in the unit is the frozen one;
* the gradient the optimizer receives is ``clip(0.25 grad CE + grad KD + 2.5 grad L_MSE)`` exactly;
* the monitor's two batches are the diagnostic's, re-derived from the stream; its config matches the real model's
  parameter names (every trainable tensor in one block or the final norm, one category each);
* the CLOSED diagnostic grant funds nothing here: the training kind has no grant, and nothing can be issued;
* the kind's conditions, as the pod recomputes them, need no untracked file; the closeout reads the arm's design;
* the training driver's real output (V2-D's COMPLETE session, the same driver) passes the runner's teardown gate under
  this kind's launch spec;
* the corrected diagnostic result is strict JSON and differs from the original only where the original held NaN.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from aadistill.initialization.adapters import recurrent_depth as RD  # noqa: E402
from aadistill.training import train as T  # noqa: E402
from stages.depth_recurrence import v3_mse as V  # noqa: E402
from stages.depth_recurrence import v3_mse_training as VT  # noqa: E402


def strict(text: str):
    def no_constant(x):
        raise ValueError(f"bare {x}")
    return json.loads(text, parse_constant=no_constant)


def plan() -> dict:
    from stages.depth_merge import plan as PL
    return json.loads(PL.out_path(VT.ARM).read_text())


# ---- the records re-derive -----------------------------------------------------------------------------------------

def test_the_design_init_record_and_plan_re_derive_and_differ_from_r_only_where_declared():
    from stages.depth_merge import plan as PL
    assert VT.design_problems() == []
    assert VT.init_record_problems(json.loads(VT.INIT_RECORD.read_text())) == []
    assert PL.render(PL.derive(VT.ARM, VT.INIT_RECORD)) == PL.out_path(VT.ARM).read_text()
    diff = VT.plan_against_r()
    assert diff["problems"] == [], diff["problems"]
    assert set(diff["config_differences"]) == {
        "gradient_monitor", "loss.hidden_state", "state_probe", "out_dir", "run_name", "student_path",
        "lineage.initialization.provenance.record", "lineage.initialization.provenance.record_sha256"}
    for k in ("PLAN_KEYS", "UNIT_KEYS"):
        assert getattr(VT, k)                                          #: the allowance is explicit and finite
    pre = strict(VT.PREFLIGHT.read_text())
    assert pre["status"] == "PASSED" and pre["design"]["sha256"] == VT.sha256_file(VT.DESIGN)
    assert pre["control"]["static_fluid_core"] == {
        "H-T": {"correct": 120, "n": 570, "accuracy_pct": 21.05, "registered": 120},
        "H-N": {"correct": 97, "n": 570, "accuracy_pct": 17.02, "registered": 97}}


def test_the_design_keeps_r_s_recipe_keys_and_r_s_weights():
    d = json.loads(VT.DESIGN.read_text())
    src = json.loads(VT.R_DESIGN.read_text())
    for k in ("teacher", "lineage", "evaluation", "cost_model", "stage"):
        assert d[k] == src[k], k
    for k in ("derived_from", "recipe", "data", "durability", "single_seed"):
        assert d["training"][k] == src["training"][k], k
    arm = d["arms"][VT.ARM]
    assert arm["checkpoint_bytes"] == src["arms"]["depth_margin_real"]["checkpoint_bytes"]
    assert arm["init"]["model_safetensors_sha256"] == "a16c81adb7f88059009cd8511940455024d87e47ccc3daae463e4061df8413c5"
    assert arm["init"]["artifact_digest"] == "f7bff85acd6ddbd73309abfcd9dec52273d5bc726d587093eb96819c8ec59355"
    assert arm["num_parameters"] == 2003851776 and arm["seeds"] == [VT.SEED]
    rec = json.loads(VT.INIT_RECORD.read_text())
    assert rec["checkpoint"]["artifact_digest"] == V.design()["initialization"]["execution_digest"]


# ---- the structure ---------------------------------------------------------------------------------------------------

def test_sixteen_blocks_run_as_the_expected_thirty_six_logical_layers():
    u = plan()["units"][0]
    ex = u["initialization"]["execution"]
    assert (ex["n_parameter_blocks"], ex["n_logical_layers"]) == (16, 36)
    l2b = ex["layer_to_block"]
    calls = [l2b.count(j) for j in range(16)]
    spans = json.loads(VT.INIT_RECORD.read_text())["execution"]["spans"]
    assert [(s[0] + 1, n) for s, n in zip(spans, calls)] == V.EXPECTED
    assert [len(s) for s in spans] == calls and sum(calls) == 36
    assert calls[14] == 9 and [p for p, b in enumerate(l2b) if b == 14] == list(range(24, 33))
    assert l2b == sorted(l2b)                                          #: each block's calls are consecutive
    cfg = json.loads(u["initialization"]["recurrent_config"]["text"])
    assert cfg["layer_to_block"] == l2b and cfg["num_hidden_layers"] == 36 and cfg["num_parameter_blocks"] == 16


def test_a_model_of_this_schedule_shares_its_blocks_and_caches_each_logical_layer():
    l2b = plan()["units"][0]["initialization"]["execution"]["layer_to_block"]
    geom = dict(vocab_size=64, hidden_size=16, intermediate_size=24, num_attention_heads=2, num_key_value_heads=1,
                head_dim=8, tie_word_embeddings=True, max_position_embeddings=64)
    torch.manual_seed(0)
    m = RD.RecurrentDepthForCausalLM(RD.RecurrentDepthConfig(num_hidden_layers=36, layer_to_block=l2b,
                                                             num_parameter_blocks=16, **geom)).float().eval()
    blocks = {int(n.split(".")[2]) for n, _ in m.named_parameters() if n.startswith("model.layers.")}
    assert blocks == set(range(16))                                   #: 16 sets of block parameters, not 36
    per_block = sum(p.numel() for n, p in m.named_parameters() if n.startswith("model.layers.0."))
    assert sum(p.numel() for n, p in m.named_parameters() if n.startswith("model.layers.")) == 16 * per_block
    out = m(torch.randint(0, 64, (1, 5)), use_cache=True)
    cache = out.past_key_values
    n = len(cache.layers) if hasattr(cache, "layers") else len(cache)
    assert n == 36                                                    #: one KV entry per logical layer


# ---- the objective -------------------------------------------------------------------------------------------------

def test_the_rows_and_the_term_are_the_frozen_ones():
    c = plan()["units"][0]["config"]
    assert VT.rows_problems() == []
    assert c["loss"]["hidden_state"] == {"weight": 2.5, "pairs": [[p, p] for p in range(36)], "rows": "kd",
                                         "error": "relative_squared_error_v1"}
    assert (c["loss"]["ce_weight"], c["loss"]["kd_weight"], c["loss"]["kd_scope"]) == (0.25, 1.0, "assistant")
    mask = torch.tensor([[0, 0, 1, 1, 0, 1, 1, 1]], dtype=torch.bool)
    ce = mask[:, 1:].bool()
    kd = T.prediction_mask(mask, "assistant", None, input_ids=torch.zeros(1, 8, dtype=torch.long)).bool()
    assert torch.equal(ce, kd)                                        #: assistant scope: the CE rows ARE the KD rows


def test_the_optimizer_receives_the_clipped_frozen_objective(tmp_path, monkeypatch):
    """g_opt = clip(0.25 g_CE + g_KD + 2.5 g_MSE): the three gradients measured apart, combined, clipped as the
    trainer clips, against what `opt.step` sees."""
    sys.path.insert(0, str(REPO / "tests/training"))
    from test_hidden_state import SCHED, cfg, student, teacher
    from test_train import toy_blocks
    hs = {"weight": 2.5, "pairs": [[p, p] for p in range(len(SCHED))], "rows": "kd", "error": "relative_squared_error_v1"}
    tr = T.Trainer(cfg(tmp_path, hidden=hs), student(), toy_blocks(), teacher=teacher(), device="cpu")
    parts = {}
    for name, w in (("ce", (0.25, 0.0, 0.0)), ("kd", (0.0, 1.0, 0.0)), ("mse", (0.0, 0.0, 2.5))):
        T.objective_gradient(tr, 0, w)
        parts[name] = {n: p.grad.detach().clone() for n, p in tr.student.named_parameters() if p.grad is not None}
    names = sorted(set().union(*parts.values()))
    want = {n: sum(parts[k].get(n, 0) for k in parts) for n in names}
    norm = math.sqrt(sum(float((g.double() ** 2).sum()) for g in want.values()))
    coef = min(1.0, tr.cfg["optim"]["grad_clip"] / (norm + 1e-6))
    seen = {}
    real = tr.opt.step

    def spy(*a, **k):
        seen.update({n: p.grad.detach().clone() for n, p in tr.student.named_parameters() if p.grad is not None})
        return real(*a, **k)
    monkeypatch.setattr(tr.opt, "step", spy)
    tr.step_once()
    assert set(seen) == set(names)
    for n in names:
        torch.testing.assert_close(seen[n], want[n] * coef, rtol=2e-5, atol=1e-7, msg=n)


# ---- the monitor ---------------------------------------------------------------------------------------------------

def test_the_monitor_batches_are_the_diagnostics_and_its_patterns_cover_the_real_parameters():
    mc = plan()["units"][0]["config"]["gradient_monitor"]
    assert mc == VT.monitor_config()
    assert mc["steps"] == [100, 1212, 3636, 6060, 8484, 9701]
    res = strict(V.RESULT.read_text())
    by_step = {b["step"]: b["block_indices"] for b in res["batches"]}
    assert [b["block_indices"] for b in mc["batches"]] == [by_step[0], by_step[4850]]
    #: the real model's trainable names: R's 16 blocks (the recurrent model registers blocks as model.layers.<j>)
    pats = [re.compile(p) for p in plan()["units"][0]["config"]["trainable_patterns"]]
    names = [f"model.layers.{j}.{s}.weight" for j in range(16) for s in (
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "self_attn.q_norm",
        "self_attn.k_norm", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm",
        "post_attention_layernorm")] + ["model.norm.weight"]
    assert all(any(p.search(n) for p in pats) for n in names)
    blk = re.compile(mc["block_pattern"])
    cats = {k: re.compile(v) for k, v in mc["categories"].items()}
    for n in names:
        hits = [k for k, r in cats.items() if r.search(n)]
        assert len(hits) == 1, (n, hits)
        assert (blk.search(n) is None) == (n == "model.norm.weight")
    T.validate_gradient_monitor(mc, plan()["units"][0]["config"])


def test_the_step0_record_is_the_diagnostics_reading_of_the_two_batches():
    doc = strict(VT.STEP0.read_text())
    assert set(doc["batches"]) == {b["name"] for b in VT.monitor_batches()}
    for b in doc["batches"].values():
        w = b["whole"]
        assert 0 < w["rho"] < 1 and 0 < w["cos"] < 1 and w["cos_total"] > 0.95
        assert len(b["blocks"]) == 17 and len(b["logical_layers"]) == 36          #: 16 blocks + "none" (final norm)
        assert b["categories"]["final_norm"]["cos"] is None
        assert b["categories"]["final_norm"]["reasons"]["cos"] == "zero_auxiliary_gradient"
        assert sum(x["direct_aux_share"] for x in b["logical_layers"].values()) == pytest.approx(1.0, rel=1e-9)


# ---- money and authorization -----------------------------------------------------------------------------------------

def test_the_closed_diagnostic_grant_funds_nothing_here():
    from shared import study_engineering as SE
    from stages.depth_merge import session as S
    from stages.depth_recurrence import launch as L
    assert VT.closed_grant_problems() == []
    assert L.V3_TRAIN_KIND in L.VARIANT.train_kinds and L.VARIANT.train_kinds[L.V3_TRAIN_KIND] == (VT.ARM,)
    assert L.VARIANT.grant_path(L.V3_TRAIN_KIND) != L.VARIANT.grant_path(L.V3_KIND)
    with pytest.raises(SE.AuthorizationError):
        S.kind_grant(L.VARIANT, L.V3_KIND)                             #: the diagnostic kind is CLOSED
    #: the training kind: its own grant only (the maintainer's of 2026-12-12, this arm alone, $38 / $38 / $1), CLOSED
    #: since its single unit completed (2026-12-13): nothing is issued or launched under it any more
    g = json.loads((REPO / L.VARIANT.grant_path(L.V3_TRAIN_KIND)).read_text())
    assert g["status"] == "granted" and g["arms_granted"] == [VT.ARM]
    assert (g["ceiling_usd"], g["per_session_hard_cap_usd"], g["teardown_reserve_usd"]) == (38.0, 38.0, 1.0)
    closed = g["kinds"][L.V3_TRAIN_KIND]["closed"]
    assert closed["status"] == "CLOSED" and closed["remainder_usd"] == 0.0 and closed["spent_usd"] == 27.0435
    with pytest.raises(SE.AuthorizationError, match="CLOSED|closed"):
        S.kind_grant(L.VARIANT, L.V3_TRAIN_KIND, arm=VT.ARM)
    assert S.grant_scope_problems(L.VARIANT, L.V3_TRAIN_KIND, "depth_loop_kept", {**g, "_source": "x"})  #: no other arm
    prop = strict(VT.PROPOSAL.read_text())
    assert prop["status"] == "proposed" and prop["authorizes"].startswith("nothing")
    assert all(prop["fits"].values()), prop["fits"]
    t = prop["kinds"][L.V3_TRAIN_KIND]["per_arm"][VT.ARM]
    #: the maintainer's 2026-12-12 selection: $38 per session, $38 over every attempt, $1 reserve outside it
    assert t["per_session_hard_cap_usd"] == 38.0 and prop["ceiling_usd"] == 38.0 and prop["teardown_reserve_usd"] == 1.0
    assert (t["driver_minutes"], t["unit_deadline_hours"]) == (1869.9, 28.07)
    assert prop["terms"]["launcher"]["all_in"]["all_in_usd"] == 37.9981 <= 38.0
    assert prop["terms"]["driver_search"]["next_tick_all_in_usd"] > 38.0
    #: every later attempt is priced by the rule the proposal carries (`depth_merge.attempt_budget`)
    assert t["attempt_rule"] == VT.attempt_rule() and prop["terms"]["first_attempt"]["feasible"]
    assert prop["gpus"] == {"NVIDIA L40S": 1.11} and prop["storage"]["container_disk_gb"] == 150


def test_the_conditions_the_pod_recomputes_need_no_untracked_file(tmp_path):
    """The pod recomputes the kind's conditions from its checkout (attempt 1 of the diagnostic was refused because
    they read an unshipped file): from a copy of the TRACKED files only, they equal the dev box's."""
    from stages.depth_recurrence import launch as L
    files = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True).stdout.split()
    keep = [f for f in files if f.startswith(("configs/", "logs/stages/stage-1/depth_recurrence/",
                                               "logs/stages/stage-1/depth_margin_selection/",
                                               "logs/stages/stage-1/single_operator_budget/plans/",
                                               "logs/stages/stage-2/teacher_modes/plans/"))]
    for f in keep:
        d = tmp_path / f
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / f, d)
    want = L.kind_conditions(L.V3_TRAIN_KIND, REPO, VT.ARM)
    got = L.kind_conditions(L.V3_TRAIN_KIND, tmp_path, VT.ARM)
    assert got == want and not (tmp_path / "artifacts").exists()
    assert want["arm"] == VT.ARM and want["plan_sha256"] == VT.sha256_file(REPO / want["plan"])


def test_the_closeout_reads_the_arm_s_own_design_and_reports_an_empty_store_incomplete(tmp_path):
    """The closeout writes its run's completion and the arm's finals record: under a root of its own (a copy of the
    plan), so the real ones are never written. 2026-12-13: this test ran on the repository's root, overwrote the real
    finals record's COMPLETE retention with its own INCOMPLETE one, and the polluted record was committed."""
    from stages.depth_merge import session as S
    from stages.depth_recurrence import launch as L
    run_id = "v3_mse_train_closeout_test"
    finals = S.finals_record(L.VARIANT, L.V3_TRAIN_KIND, VT.ARM)
    real = finals.read_bytes() if finals.is_file() else None
    root = tmp_path / "root"
    plan = S.kind_plan(L.VARIANT, L.V3_TRAIN_KIND, VT.ARM)
    (root / plan).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO / plan, root / plan)
    got = S.completion(L.VARIANT, L.V3_TRAIN_KIND, VT.ARM, run_id, tmp_path / "scr", root=root,
                       lfs_sha=lambda *_a, **_k: None)
    assert got["status"] == "INCOMPLETE" and "evidence" in got["unfinished"]
    assert finals.name == f"finals_{VT.ARM}.json" and finals.parent.name == "storage"
    assert (root / finals.relative_to(REPO)).is_file()
    assert (finals.read_bytes() if finals.is_file() else None) == real, "the closeout test wrote the real finals record"
    assert not (REPO / L.STUDY.run_dir(run_id)).exists()


def test_the_training_driver_s_real_output_passes_the_teardown_gate_under_this_kind(tmp_path, monkeypatch):
    """The training driver is DMR1's, unchanged: its real output from V2-D's COMPLETE session (the same driver, the
    same structure) is secured by the runner's own gate under THIS kind's launch spec; without its report it is not."""
    from shared import study_engineering as SE
    from stages.depth_merge.tests.gate_harness import LocalPod, pod_path, teardown_gate
    from stages.depth_recurrence import launch as L
    src = REPO / "logs/stages/stage-1/depth_recurrence/runs" / VT.V2D_RUN / "evidence"
    launch, run_id = L.launch_spec(L.V3_TRAIN_KIND, minutes=60, arm=VT.ARM), "v3_mse_train_gate_test"
    pod = LocalPod(tmp_path / "pod")
    out = pod_path(pod, SE.evidence_dir(launch, run_id))
    shutil.copytree(src, out, ignore=shutil.ignore_patterns("driver.status"))
    status = pod_path(pod, launch.status())
    status.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "driver.status", status)
    ok, why, _ = teardown_gate(monkeypatch, launch, run_id, pod, tmp_path / "scr")
    assert ok, why
    (out / "report.json").unlink()
    ok2, _w, _ = teardown_gate(monkeypatch, launch, run_id, pod, tmp_path / "scr2")
    assert not ok2


# ---- the corrected diagnostic result ---------------------------------------------------------------------------------

def test_the_corrected_result_is_strict_json_and_differs_only_where_the_original_held_nan():
    new = strict(V.RESULT.read_text())
    blob = subprocess.run(["git", "show", f"{V.RESULT_CORRECTION['original']['commit']}:"
                                          f"{V.RESULT_CORRECTION['original']['path']}"], cwd=REPO,
                          capture_output=True, text=True)
    if blob.returncode != 0:
        pytest.fail("the original result is not in this checkout's history")
    import hashlib
    assert hashlib.sha256(blob.stdout.encode()).hexdigest() == V.RESULT_CORRECTION["original"]["sha256"]
    with pytest.raises(ValueError):
        strict(blob.stdout)                                             #: the original is not JSON
    old = json.loads(blob.stdout)
    diffs = []

    def walk(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in set(a) | set(b):
                if k not in a or k not in b:
                    diffs.append(path + "/" + k)
                else:
                    walk(a[k], b[k], path + "/" + k)
        elif isinstance(a, list) and isinstance(b, list):
            assert len(a) == len(b), path
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}[{i}]")
        elif isinstance(a, float) and math.isnan(a):
            assert b is None, path
            diffs.append(path)
        elif a != b:
            diffs.append(path)
    walk(old, new, "")
    assert diffs and all(d == "/correction" or "/final_norm/" in d for d in diffs), diffs[:5]
    n_null = sum(1 for d in diffs if d.endswith("/cos") and "per_batch" in d)
    assert n_null == 24
    assert new["correction"]["corrected_utc"] == "2026-12-11"


def test_an_undefined_statistic_is_null_with_its_reason_and_a_non_finite_one_is_refused():
    g = {"base.base": 4.0, "token.token": 0.0, "base.token": 0.0}
    r = V.rho_cos(g, "token")
    assert r["cos"] is None and r["reason"] == "zero_auxiliary_gradient" and r["rho"] == 0.0
    s = V._summ_stat([r, V.rho_cos({"base.base": 4.0, "token.token": 1.0, "base.token": 1.0}, "token")], "cos")
    assert s["n"] == 1 and s["undefined"] == 1 and s["reason"] == "zero_auxiliary_gradient"
    with pytest.raises(V.NonFiniteStatistic):
        V.rho_cos({"base.base": float("nan"), "token.token": 1.0, "base.token": 1.0}, "token")
    with pytest.raises(V.NonFiniteStatistic):
        V._summ([1.0, float("inf")])
    assert V._ratio(0.0, 0.0) is None
    json.dumps(s, allow_nan=False)


def test_a_kd_chunk_fallback_is_a_new_identity_and_never_resumes_a_512_checkpoint(tmp_path):
    """The report's out-of-memory step for the forward / KD phase (loss.kd_chunk 512 -> 256) changes the unit's
    config, so under the current protocol it is a NEW identity: the trainer refuses to restore a save point written
    under 512 (its config sha256), and the artifact's plan binding refuses the re-derived plan (its sha256). Nothing
    rewrites the identity or drops the save point; the protocol has no kd_chunk change WITHIN an identity. An
    execution-only setting (the plan's ``execution``: the trainer's environment) stays outside the config and its
    hash, so the unit's save points stay resumable under it."""
    from aadistill.infrastructure.manifest import sha256_json
    from stages.depth_merge import plan as PL
    from stages.depth_recurrence import launch as L
    from stages.single_operator_budget import train_driver as SD
    p = plan()
    cfg = p["units"][0]["config"]
    assert "kd_chunk" not in cfg["loss"] and T.KD_CHUNK_DEFAULT == 512              #: the plan runs 512
    small = json.loads(json.dumps(cfg))
    small["loss"]["kd_chunk"] = 256
    assert sha256_json(small) != sha256_json(cfg)
    assert "PYTORCH_CUDA_ALLOC_CONF" not in json.dumps(cfg) and p["execution"]["trainer_env"]
    #: the artifact binds the committed plan; a plan re-derived with kd_chunk 256 is another file and refused
    sc = {**L.kind_conditions(L.V3_TRAIN_KIND, arm=VT.ARM), "kind": L.V3_TRAIN_KIND}
    q = json.loads(json.dumps(p))
    q["units"][0]["config"] = small
    other = tmp_path / "plan_kd256.json"
    other.write_text(PL.render(q))
    assert SD.authorized_plan_problems(sc, p, PL.out_path(VT.ARM), L.V3_TRAIN_KIND) == []
    bad = SD.authorized_plan_problems(sc, q, other, L.V3_TRAIN_KIND)
    assert bad and bad[0].startswith("plan_sha256")
    #: the trainer itself: a save point of the 512 config does not restore under 256 (a toy student, the same check)
    sys.path.insert(0, str(REPO / "tests/training"))
    from test_hidden_state import cfg as toy_cfg, student, teacher               # noqa: E402
    from test_train import toy_blocks                                               # noqa: E402
    def toy(kd_chunk: int):
        c = toy_cfg(tmp_path / "a")
        c["loss"]["kd_chunk"] = kd_chunk
        T.validate_train_config(c)
        return T.Trainer(c, student(), toy_blocks(), teacher=teacher(), device="cpu")
    a = toy(512)
    a.step_once()
    ck = a.save_checkpoint()
    with pytest.raises(ValueError, match="different config"):
        toy(256).restore(ck)
    same = toy(512)
    same.restore(ck)
    assert same.step == 1
