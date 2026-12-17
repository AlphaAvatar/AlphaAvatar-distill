"""U-FL-Merge's preparation (`ufl_merge`, `ufl_merge_build`; maintainer brief 2026-12-17): U-FL's mapping imported
from its sealed records and checked, the design and the plan differing from U-FL's only in declared leaves, and the
candidate built on a tiny real Qwen3 (CPU): U-FL's starting point proved, each multi-member block the one mean of its
folded, aligned members, the singletons and every other tensor U-FL's bit for bit, saved and reloaded as itself, and
executed by the recurrent family on its schedule. Nothing here writes a record of the repository."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from stages.depth_recurrence import ufl_merge as UM

TABLE_ANCHORS = [0, 1, 3, 6, 8, 11, 13, 16, 18, 20, 23, 25, 28, 30, 33, 35]
TABLE_SPANS = [[0], [1, 2], [3, 4, 5], [6, 7], [8, 9, 10], [11, 12], [13, 14, 15], [16, 17], [18, 19], [20, 21, 22],
               [23, 24], [25, 26, 27], [28, 29], [30, 31, 32], [33, 34], [35]]


# ---- the mapping and the pins ------------------------------------------------------------------------------------------

def test_the_spans_are_u_fl_s_sealed_ones_and_match_the_brief_s_table():
    assert UM.pin_problems() == []
    sp = UM.spans()
    assert [list(s) for s in sp] == TABLE_SPANS and [s[0] for s in sp] == TABLE_ANCHORS
    assert len(UM.merged_spans(sp)) == 14 and len(UM.pairs(sp)) == 20
    assert [list(s) for s in sp if len(s) == 1] == [[0], [35]]
    assert len(UM.ufl_digests()) == 178


def test_a_record_that_is_not_u_fl_s_is_refused(monkeypatch):
    real = UM.imported

    def tampered(name, root=UM.REPO, d=None):
        doc = real(name, root, d)
        if name == "ufl_init_record":
            doc = json.loads(json.dumps(doc))
            doc["execution"]["spans"][1] = [1]
            doc["execution"]["spans"][2] = [2, 3, 4, 5]
        return doc
    monkeypatch.setattr(UM, "imported", tampered)
    with pytest.raises(UM.MergeError):
        UM.spans()


# ---- the design and the plan against U-FL's ------------------------------------------------------------------------

def test_the_design_is_the_fl_design_with_only_the_arm_and_its_init_replaced():
    assert UM.design_problems() == [] and UM.execution_problems() == []
    dd = UM.design_diff()
    assert dd["outside_allowed"] == [] and dd["arm_outside_allowed"] == []
    d = UM.design_doc()
    fl = UM.imported("fl_training_design")
    a, u = d["arms"][UM.ARM], fl["arms"][UM.UFL_ARM]
    for k in ("hidden_state", "checkpoint_bytes", "seeds", "geometry", "num_parameters", "execution", "variant"):
        assert a[k] == u[k], k
    for k in ("recipe", "data", "seeds", "durability", "memory", "changed_fields", "single_seed"):
        assert d["training"][k] == fl["training"][k], k
    for k in ("evaluation", "diagnostics", "engine_validation", "teacher", "lineage", "cost_model"):
        assert d[k] == fl[k], k
    assert d["schedules"]["UFL"] == fl["schedules"]["UFL"]


def test_the_projected_plan_differs_from_u_fl_s_plan_only_in_declared_leaves():
    plan = UM.projected_plan()
    pd = UM.plan_diff(plan)
    assert pd["outside_allowed"] == []
    ufl = UM.ufl_plan()
    a, b = ufl["units"][0], plan["units"][0]
    for k in ("loss", "batch", "optim", "schedule", "data", "gradient_monitor", "state_probe", "seed", "steps",
              "precision", "stage"):
        assert a["config"].get(k) == b["config"].get(k), k
    assert a["config"]["loss"]["hidden_state"]["pairs"] == [[p, p] for p in range(36)]
    for k in ("recurrent_config", "execution"):
        assert a["initialization"][k] == b["initialization"][k], k
    assert plan["execution"]["trainer_env"] == ufl["execution"]["trainer_env"]
    assert plan["seed_order"] == ufl["seed_order"] and plan["evaluation_protocol"] == ufl["evaluation_protocol"]
    assert plan["units"][0]["initialization"]["relay"]["files_sha256"]["init/model.safetensors"] == UM.PENDING_SHA


def test_a_changed_recipe_leaf_is_refused_by_the_plan_diff():
    plan = UM.projected_plan()
    plan["units"][0]["config"]["loss"]["hidden_state"]["weight"] = 3.0
    plan["units"][0]["initialization"]["execution"]["layer_to_block"][1] = 2
    out = UM.plan_diff(plan)["outside_allowed"]
    assert "units.0.config.loss.hidden_state.weight" in out
    assert any(x.startswith("units.0.initialization.execution.layer_to_block") for x in out)


# ---- the candidate on a tiny real Qwen3 --------------------------------------------------------------------------------

SPANS = [(0,), (1, 2), (3, 4, 5)]


def _adapter():
    from aadistill.initialization.specs.arch import get_adapter
    return get_adapter("qwen3")


def _stats(adapter, teacher, seed=5):
    n_q, n_kv, _hd = adapter.head_groups(adapter.spec_of(teacher))
    n_ffn = adapter.stream_out_projections(adapter.blocks(teacher)[0])["ffn_out"].weight.shape[1]
    g = torch.Generator().manual_seed(seed)
    out = {}
    for s in SPANS:
        for b in s[1:]:
            k = f"pair{s[0]}_{b}"
            out[f"{k}.ffn_perm"] = torch.randperm(n_ffn, generator=g)
            out[f"{k}.kv_perm"] = torch.randperm(n_kv, generator=g)
            out[f"{k}.q_perm_within"] = torch.stack([torch.randperm(n_q // n_kv, generator=g) for _ in range(n_kv)])
    #: an M-act importance statistic beside the permutations: the merge must not read it
    out["block1.ffn_mean_abs"] = torch.rand(n_ffn, generator=g, dtype=torch.float64)
    return out


def _base_digests(adapter, teacher):
    from aadistill.initialization.planning import frozen_mapping as FM
    return UM.state_digests(FM.keep_blocks(adapter, teacher, [s[0] for s in SPANS], seed=0))


@torch.no_grad()
def test_the_candidate_is_u_fl_s_init_with_each_multi_member_block_the_mean_of_its_aligned_members(teacher, tmp_path):
    from aadistill.initialization.planning import layer_merge as LM
    adapter = _adapter()
    teacher = teacher.double()
    n_q, n_kv, hd = adapter.head_groups(adapter.spec_of(teacher))
    stats = _stats(adapter, teacher)
    dig = _base_digests(adapter, teacher)
    child, rec = UM.build_candidate(adapter, teacher, SPANS, stats, dig, seed=0)
    assert rec["base"]["equal_to_ufl_init"] == len(dig)
    chk = UM.state_check(child, SPANS, dig)
    assert chk["ok"] and chk["outside_merged_different"] == []
    assert set(chk["merged_blocks"]) == {"1", "2"} and all(v["different"] > 0 for v in chk["merged_blocks"].values())
    tb, cb = adapter.blocks(teacher), adapter.blocks(child)
    for j, s in enumerate(SPANS):
        got = LM.block_tensors(adapter, cb[j])
        if len(s) == 1:
            want = LM.block_tensors(adapter, tb[s[0]])
            assert all(torch.equal(got[r], want[r]) for r in want)
            continue
        each = [LM.fold_norm_gains(adapter, LM.block_tensors(adapter, tb[s[0]]))]
        for b in s[1:]:
            k = f"pair{s[0]}_{b}"
            each.append(LM.permute_block(LM.fold_norm_gains(adapter, LM.block_tensors(adapter, tb[b])),
                                         ffn_perm=stats[f"{k}.ffn_perm"].tolist(), kv_perm=stats[f"{k}.kv_perm"].tolist(),
                                         q_perm_within=stats[f"{k}.q_perm_within"].tolist(), n_q=n_q, n_kv=n_kv,
                                         head_dim=hd))
        for r in got:
            assert torch.allclose(got[r], sum(e[r] for e in each) / len(s), atol=1e-12, rtol=0), (j, r)
        assert (got["attn_norm"] == 1).all() and (got["ffn_norm"] == 1).all()
        assert rec["spans"][str(list(s))]["weight_per_member"] == pytest.approx(1 / len(s))
    #: the embedding and the final norm are the teacher's (U-FL's) bit for bit
    assert torch.equal(child.model.embed_tokens.weight, teacher.model.embed_tokens.weight)
    assert torch.equal(child.model.norm.weight, teacher.model.norm.weight)


@torch.no_grad()
def test_the_merge_reads_the_permutations_and_nothing_else(teacher):
    adapter = _adapter()
    teacher = teacher.double()
    stats = _stats(adapter, teacher)
    dig = _base_digests(adapter, teacher)
    a, _ = UM.build_candidate(adapter, teacher, SPANS, stats, dig, seed=0)
    stats2 = {**stats, "block1.ffn_mean_abs": stats["block1.ffn_mean_abs"] * 1000}
    b, _ = UM.build_candidate(adapter, teacher, SPANS, stats2, dig, seed=0)
    assert UM.state_digests(a) == UM.state_digests(b)
    with pytest.raises(UM.MergeError):
        UM.build_candidate(adapter, teacher, SPANS, {k: v for k, v in stats.items() if "pair3_5" not in k}, dig, seed=0)
    bad = dict(dig)
    bad[next(iter(bad))] = "0" * 64                         #: a starting point that is not U-FL's init is refused
    with pytest.raises(UM.MergeError):
        UM.build_candidate(adapter, teacher, SPANS, stats, bad, seed=0)


@torch.no_grad()
def test_the_saved_candidate_reloads_as_itself_and_runs_on_its_recurrent_schedule(teacher, tmp_path):
    from transformers import Qwen3ForCausalLM
    from aadistill.initialization.adapters.recurrent_depth import recurrent_config_from, schedule_from_spans
    from stages.depth_margin_selection.init_check import tensor_sha256
    from stages.depth_recurrence import engine_check as EC
    adapter = _adapter()
    stats = _stats(adapter, teacher)
    dig = _base_digests(adapter, teacher)
    child, _ = UM.build_candidate(adapter, teacher, SPANS, stats, dig, seed=0)
    ckpt = tmp_path / "init"
    ckpt.mkdir()
    adapter.save(child.model, str(ckpt))
    fc = UM.file_check(ckpt, SPANS, dig, UM.sha256_file(ckpt / "config.json"))
    assert fc["ok"], fc["problems"]
    assert not UM.file_check(ckpt, SPANS, dig, "0" * 64)["ok"]          #: another config file is refused
    want = UM.state_digests(child)
    m = Qwen3ForCausalLM.from_pretrained(str(ckpt), dtype=torch.float32)
    assert {k: tensor_sha256(t) for k, t in m.model.state_dict().items()} == want
    for k in ("num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads",
              "head_dim", "rms_norm_eps", "vocab_size", "tie_word_embeddings", "rope_theta"):
        assert getattr(m.config, k, None) == getattr(child.config, k, None), k
    assert m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr()
    #: the recurrent family over the same file: 3 blocks executed on 6 logical layers, block j once per span layer
    sch = schedule_from_spans(SPANS)
    assert sch["layer_to_block"] == [0, 1, 1, 2, 2, 2] and sch["root_layer_of_layer"] == list(range(6))
    cfg = recurrent_config_from(json.loads((ckpt / "config.json").read_text()), sch["layer_to_block"])
    rdir = tmp_path / "recurrent"
    rdir.mkdir()
    (rdir / "model.safetensors").symlink_to(ckpt / "model.safetensors")
    (rdir / "config.json").write_text(json.dumps(cfg))
    r = EC.load_hf(rdir, "cpu", dtype=torch.float32)
    assert r.config.layer_to_block == [0, 1, 1, 2, 2, 2] and r.config.num_parameter_blocks == 3
    assert r.config.num_hidden_layers == 6
    assert sum(p.numel() for p in r.parameters()) == sum(p.numel() for p in m.parameters())
    ids = torch.randint(0, 128, (1, 10))
    assert torch.isfinite(r(input_ids=ids, use_cache=False).logits).all()
    assert torch.isfinite(r(input_ids=ids, use_cache=True).logits).all()


@torch.no_grad()
def test_folding_and_each_permutation_pass_ri_lm1_s_equivalence_check_on_the_tiny_teacher(teacher):
    from stages.depth_merge import merge as M
    adapter = _adapter()
    stats = _stats(adapter, teacher)
    ids = torch.randint(0, 128, (1, 16))
    packed = SimpleNamespace(batch=SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids)))
    eq = M.lmx().equivalence_checks(adapter, teacher, [s for s in SPANS if len(s) > 1], stats, packed, 1e-4)
    assert eq["passed"] and eq["non_finite"] == []
    assert set(eq["blocks"]) == {"1", "2", "3", "4", "5"} and "permutation" in eq["blocks"]["5"]


# ---- the records and the launcher -------------------------------------------------------------------------------------

def _complete_record():
    rec = UM.projected_merge_record()
    rec.pop("projected")
    return rec


def test_a_merge_record_is_trainable_only_complete_checked_verified_and_handed_off():
    assert UM.merge_record_problems(_complete_record()) == []
    for mutate in (lambda r: r.update(status="ON_RELAY"), lambda r: r["relay"]["init"]["handoff"].update(verified=False),
                   lambda r: r["checks"]["file"].update(ok=False),
                   lambda r: r["identity"]["parts"]["merge"].update(method="M-act"),
                   lambda r: r["relay"]["init"]["files_sha256"].update({"init/model.safetensors": "x"})):
        r = _complete_record()
        mutate(r)
        assert UM.merge_record_problems(r)
    assert UM.merge_record_problems(None) == ["no init record"]


def test_the_build_completion_reads_the_report_and_the_init_record(tmp_path):
    assert set(UM.build_completion(tmp_path)) == {"report", "init"}
    (tmp_path / "report.json").write_text(json.dumps({"status": "COMPLETE"}))
    p = UM.out_record(tmp_path)
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(_complete_record()))
    assert UM.build_completion(tmp_path) == {}


def test_the_init_record_before_the_build_is_refused_and_the_projection_names_u_fl_s_schedule():
    with pytest.raises(UM.MergeError):
        UM.init_record()
    rec = UM.init_record(merge_rec=_complete_record())
    ufl = UM.imported("ufl_init_record")
    assert rec["execution"]["config"] == ufl["execution"]["config"]
    for k in ("layer_to_block", "root_layer_of_layer", "spans", "executions_per_block", "n_parameter_blocks",
              "n_logical_layers"):
        assert rec["execution"][k] == ufl["execution"][k], k
    assert rec["checkpoint"]["files_sha256"]["config.json"] == ufl["checkpoint"]["files_sha256"]["config.json"]


def test_the_launcher_registers_the_build_and_the_training_kind():
    from stages.depth_merge import common as DC
    from stages.depth_recurrence import launch as L
    from stages.depth_recurrence import schedule as SCH
    v = L.VARIANT
    assert UM.BUILD_KIND in v.custom and v.build_kinds[UM.BUILD_KIND] == UM.ARM
    assert v.train_kinds[UM.TRAIN_KIND] == (UM.ARM,) and UM.TRAIN_KIND not in v.pair_kinds
    assert v.arm_of(UM.TRAIN_KIND, None) == UM.ARM
    assert (UM.REPO / v.custom[UM.BUILD_KIND].driver).is_file()
    assert DC.is_recurrent(UM.ARM) and SCH.base_of(UM.ARM) == UM.BASE and SCH.SCHEDULE_OF[UM.BASE] == "UFL"
    c = L.kind_conditions(UM.BUILD_KIND)
    assert c["build_arm"] == UM.ARM and c["merge_design_sha256"] == UM.sha256_file(UM.MERGE_DESIGN)
    assert v.custom[UM.BUILD_KIND].relay_need_bytes > 4_000_000_000


def test_the_result_reads_only_a_completed_training_of_its_own_kind():
    from stages.depth_recurrence import fl_b_result as FB
    from stages.depth_recurrence import ufl_merge_result as UR
    assert UR.PAIRS[0] == ("UFLM", "UFL")
    with pytest.raises(FB.ResultError):                  #: no ufl_merge_train run holds a final yet
        FB.fl_unit(UM.ARM, kind=UM.TRAIN_KIND)
    assert FB.fl_unit(UM.UFL_ARM)["training_run"] == "v3_mse_fl_train_20261215_153450"   #: U-FL's, as before
