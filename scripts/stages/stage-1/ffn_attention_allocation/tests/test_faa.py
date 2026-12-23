"""FFN / attention allocation (study FAA, maintainer brief 2026-12-23): the structures, the selections, the design, the
expected plans and their differences from the central unit, the central comparator's reuse, the build driver's logic,
the GQA configurations through build / reload / a training step, the pair session's launch and isolation, the quote
and the readiness -- all at $0 on the dev box. Nothing here writes a real record: every write goes to a temporary
directory; the network, the provider and the relay are stand-ins. CPU and stand-in results never stand for a GPU
check (the build session's gates and vLLM smoke check are the GPU validation)."""
from __future__ import annotations

import copy
import json
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_merge import session as S  # noqa: E402
from stages.ffn_attention_allocation import common as C  # noqa: E402
from stages.ffn_attention_allocation import launch as L  # noqa: E402

V = L.VARIANT
A24, A8 = "faa_ffn3200_q24", "faa_ffn4480_q8"


def _j(p):
    return json.loads(Path(p).read_text())


# ---- the structures --------------------------------------------------------------------------------------------------

def test_the_structures_are_the_real_counts_and_the_brief_s():
    st = _j(C.STRUCTURES)
    assert st["arms"][A24]["num_parameters"] == 2028862976
    assert st["central"]["num_parameters"] == 2017066496
    assert st["arms"][A8]["num_parameters"] == 2005270016
    for a, sign in ((A24, 1), (A8, -1)):
        d = st["arms"][a]["difference_from_central"]
        assert d["parameters"] == sign * 11796480 and abs(abs(d["relative"]) - 0.005848) < 1e-6
    g24, g8 = st["arms"][A24]["geometry"], st["arms"][A8]["geometry"]
    for g in (g24, g8):
        assert (g["num_hidden_layers"], g["hidden_size"], g["head_dim"], g["num_key_value_heads"]) == (36, 2560, 128, 8)
        assert g["tie_word_embeddings"] is True and g["vocab_size"] == 151936
    assert (g24["intermediate_size"], g24["num_attention_heads"]) == (3200, 24)
    assert (g8["intermediate_size"], g8["num_attention_heads"]) == (4480, 8)
    assert st["arms"][A24]["query_heads_per_kv_group"] == 3 and st["arms"][A8]["query_heads_per_kv_group"] == 1
    assert "not strictly equal" in st["spread"]["wording"]


def test_the_structures_record_is_the_derivation():
    from stages.ffn_attention_allocation import structures as STR
    assert C.STRUCTURES.read_text() == STR.render(STR.build())


# ---- the selections ---------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def journal_here():
    from stages.ffn_attention_allocation import selection as SEL
    p, _ = SEL.journal_path()
    if not p.is_file():
        pytest.skip("the packed search's journal is not on this machine")
    return SEL


def test_the_recorded_table_reproduces_the_16_head_selection_and_every_identity_holds(journal_here):
    SEL = journal_here
    doc = SEL.build_doc()
    assert C.SELECTION.read_text() == C.dumps(doc)
    a = doc["attention"]
    assert a["all_ok"] and all(c["ok"] for c in a["identity_checks"].values())
    for arm, q, per in ((A24, 24, 3), (A8, 8, 1)):
        x = a["arms"][arm]
        assert x["num_attention_heads"] == q and x["per_kv_group"] == per
        for b, heads in x["query_heads"].items():
            assert len(heads) == q and heads == sorted(heads)
            assert all(sum(1 for h in heads if h // 4 == g) == per for g in range(8))   #: 32 heads, 4 per KV group
        assert x["nested_with_the_16_head_selection"]


def test_a_16_head_list_alone_cannot_give_24_or_8_heads_and_the_table_does(journal_here):
    """The kept list is index-sorted, not a ranking: two tables with the same 16-head selection can disagree on 24."""
    SEL = journal_here
    from aadistill.initialization.operators.attention.gqa._common import select_q_heads_by_score
    row = SEL.journal_state(SEL.ATTENTION_STATE)
    t = SEL.score_table(row)[0]
    q16 = select_q_heads_by_score(t, 32, 8, 16)
    bent = list(t)
    dropped = [h for h in range(4) if h not in q16]                    #: group 0's two dropped heads
    bent[dropped[0]], bent[dropped[1]] = t[dropped[1]], t[dropped[0]]  #: swap the order of what was dropped
    assert select_q_heads_by_score(bent, 32, 8, 16) == q16
    if t[dropped[0]] != t[dropped[1]]:
        assert select_q_heads_by_score(bent, 32, 8, 24) != select_q_heads_by_score(t, 32, 8, 24)


def test_a_broken_identity_refuses_the_recorded_scores(journal_here, monkeypatch):
    SEL = journal_here
    from aadistill.initialization.operators.attention.gqa import activation_importance as AI
    monkeypatch.setattr(type(AI.ATTENTION_ACTIVATION_IMPORTANCE_V1), "version", 99)
    with pytest.raises(C.FAAError, match="may not be reused"):
        SEL.attention()


def test_the_ffn_is_computed_on_the_pod_with_both_gates():
    f = _j(C.SELECTION)["ffn"]
    assert set(f["gates"]) == {"3072", "3840"} and f["targets"] == {A24: 3200, A8: 4480}
    assert f["profile_id"] == "calib.hybrid_d4_base@v2" and "rh@v2" in f["why_on_the_pod"]


# ---- the design ------------------------------------------------------------------------------------------------------

def test_the_design_keeps_sob1_s_protocol_verbatim_and_registers_the_three_comparisons():
    from stages.ffn_attention_allocation import design as DS
    assert C.DESIGN.read_text() == C.dumps(DS.design_doc())
    diff = DS.design_diff()
    assert diff["ok"]
    d = _j(C.DESIGN)
    an = d["analysis"]
    assert an["comparisons"] == [[A24, "central"], [A8, "central"], [A24, A8]]
    assert "Holm" in an["multiplicity"] and "m = 3" in an["multiplicity"]
    assert any("not strictly equal" in s for s in an["scope"]) and "never equivalence" in an["decision"]
    assert "process diagnostic" in an["main_judgement"]
    assert d["engine_validation"] is None and d["training"]["unit_order"]["arms"] == [A24, A8]
    assert d["training"]["source_plan"]["unit"] == "ffn_attention-s20260726"
    assert "measured" not in d["storage"]["object_allowance"]        #: never the central's sizes as an arm's


# ---- the plans --------------------------------------------------------------------------------------------------------

def test_the_expected_plans_are_the_derivation_and_differ_from_the_central_unit_only_where_declared():
    from stages.ffn_attention_allocation import plans as PLN
    assert PLN.check_expected() == []
    for arm in (A24, A8):
        doc = _j(PLN.expected_path(arm))
        assert doc["status"].startswith("EXPECTED")
        assert doc["init_record"]["sha256"] is None and doc["units"][0]["initialization"]["relay"] is None
        d = PLN.plan_diff(arm, doc)
        assert d["ok"] and d["not_allowed"] == []
        assert d["same_recovery_budget"] == {"total_steps": [9701, 9701], "effective_schedule_equal": True,
                                             "data_equal": True, "evaluations_equal": True, "kind_equal": True}
        u, cu = doc["units"][0]["config"], C.central_unit()["config"]
        assert (u["loss"], u["optim"], u["schedule"], u["batch"], u["seed"]) == \
            (cu["loss"], cu["optim"], cu["schedule"], cu["batch"], cu["seed"]) and u["loss"]["ce_weight"] == 0.25


def test_a_recipe_change_in_a_plan_is_refused():
    from stages.ffn_attention_allocation import plans as PLN
    doc = copy.deepcopy(_j(PLN.expected_path(A24)))
    doc["units"][0]["config"]["optim"]["lr"] = 1e-4
    d = PLN.plan_diff(A24, doc)
    assert not d["ok"] and any("optim" in x for x in d["not_allowed"])
    doc = copy.deepcopy(_j(PLN.expected_path(A8)))
    doc["checkpoint_policy"] = {"changed": True}
    assert "checkpoint_policy" in PLN.plan_diff(A8, doc)["not_allowed"]


def test_a_formal_plan_may_differ_from_the_expected_plan_in_the_identity_alone(tmp_path, monkeypatch):
    from stages.depth_merge import plan as PL
    from stages.ffn_attention_allocation import plans as PLN
    exp = _j(PLN.expected_path(A24))
    formal = copy.deepcopy(exp)
    formal.pop("status")
    formal["init_record"].update(sha256="a" * 64, artifact_digest="b" * 64, model_safetensors_sha256="c" * 64)
    u = formal["units"][0]
    u["config"]["lineage"]["initialization"]["model_safetensors_sha256"] = "c" * 64
    u["config"]["lineage"]["initialization"]["provenance"]["record_sha256"] = "a" * 64
    u["initialization"].update(artifact_digest="b" * 64, relay={"verified": True, "files_sha256": {}})
    f = tmp_path / "training_plan.json"
    monkeypatch.setattr(PLN, "formal_path", lambda arm: f)
    monkeypatch.setattr(PL, "derive", lambda *a, **k: json.loads(f.read_text()))
    f.write_text(PL.render(formal))
    assert PLN.formal_problems(A24) == []
    bent = copy.deepcopy(formal)
    bent["units"][0]["config"]["schedule"]["total_steps"] = 9000
    f.write_text(PL.render(bent))
    assert any("outside the initialization's identity" in b for b in PLN.formal_problems(A24))
    unbound = copy.deepcopy(formal)
    unbound["init_record"]["sha256"] = None
    f.write_text(PL.render(unbound))
    assert any("binds no initialization identity" in b for b in PLN.formal_problems(A24))
    f.unlink()
    assert "does not exist" in PLN.formal_problems(A24)[0]


# ---- the central comparator -------------------------------------------------------------------------------------------

def test_the_central_unit_is_reused_never_retrained():
    from stages.ffn_attention_allocation import baseline as B
    try:
        ev = B.sets_root()
    except Exception:  # noqa: BLE001
        pytest.skip("the central session's records are not readable here")
    if not ev.is_dir():
        pytest.skip("the central sets are not on this machine")
    doc = B.check()
    assert doc["material_incompatibilities"] == [] and doc["verdict"].startswith("REUSABLE")
    for mode in ("H-T", "H-N"):
        s = doc["sets"][mode]
        assert s["complete"] and s["bound_to_the_final"] and s["protocol_equal_to_faa"]
    assert doc["model"]["model_safetensors_sha256"].startswith("589acf28")
    assert doc["environment"]["central_vllm_versions"] == ["0.27.1"]


# ---- the GQA configurations through build, reload and a training step (CPU, a tiny teacher) ------------------------

def _tiny_teacher():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=8, num_key_value_heads=2, head_dim=16, max_position_embeddings=128,
                      tie_word_embeddings=True, rope_theta=1e6)
    return Qwen3ForCausalLM(cfg).eval()


@pytest.mark.parametrize("keep_q,per_group,ffn", [(6, 3, 96), (2, 1, 64)])
def test_three_and_one_query_heads_per_group_build_reload_and_train(tmp_path, keep_q, per_group, ffn):
    """The teacher's 4-per-group GQA (8 / 2 here, 32 / 8 in the round) reduced to 3 and 1 per group by SOB1's mapping
    path: the kept q rows and o columns are the teacher's, k / v / norms / embeddings untouched; the checkpoint reloads
    through the trainer's loader (`AutoModelForCausalLM`, float32) and one optimizer step on the recipe's trainable
    patterns is finite. The vLLM entry is checked on the GPU (the build's smoke check), never here."""
    import re
    import torch
    from aadistill.initialization.planning import frozen_mapping as FM
    from aadistill.initialization.specs.arch import get_adapter
    from aadistill.initialization.operators.attention.gqa._common import select_q_heads_by_score
    from transformers import AutoModelForCausalLM
    teacher = _tiny_teacher()
    ad = get_adapter("qwen3")
    gen = torch.Generator().manual_seed(1)
    heads = {b: tuple(select_q_heads_by_score(torch.rand(8, generator=gen).tolist(), 8, 2, keep_q)) for b in range(2)}
    neurons = {b: tuple(sorted(torch.randperm(128, generator=gen)[:ffn].tolist())) for b in range(2)}
    m = FM.FrozenMapping(root={"model": "tiny", "revision": "x", "root_teacher_sha256": "0" * 64}, n_root_blocks=2,
                         kept_blocks=(0, 1), ffn_neurons=neurons, query_heads=heads)
    assert FM.problems(m, root_spec=ad.spec_of(teacher)) == []
    child, roots = FM.materialize(ad, teacher, m, blocks="all", non_depth=True)
    spec = ad.spec_of(child)
    assert (spec["num_attention_heads"], spec["num_key_value_heads"], spec["intermediate_size"]) == (keep_q, 2, ffn)
    for b in range(2):
        t, c = teacher.model.layers[b], child.model.layers[b]
        rows = torch.tensor([h * 16 + i for h in heads[b] for i in range(16)])
        n = torch.tensor(neurons[b])
        assert torch.equal(c.self_attn.q_proj.weight, t.self_attn.q_proj.weight[rows])
        assert torch.equal(c.self_attn.o_proj.weight, t.self_attn.o_proj.weight[:, rows])
        assert torch.equal(c.self_attn.k_proj.weight, t.self_attn.k_proj.weight)
        assert torch.equal(c.self_attn.v_proj.weight, t.self_attn.v_proj.weight)
        assert torch.equal(c.mlp.gate_proj.weight, t.mlp.gate_proj.weight[n])
        assert torch.equal(c.mlp.up_proj.weight, t.mlp.up_proj.weight[n])
        assert torch.equal(c.mlp.down_proj.weight, t.mlp.down_proj.weight[:, n])
        assert torch.equal(c.input_layernorm.weight, t.input_layernorm.weight)
    assert torch.equal(child.model.embed_tokens.weight, teacher.model.embed_tokens.weight)
    ad.save(child, str(tmp_path / "init"))
    cfg = _j(tmp_path / "init/config.json")
    assert (cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]) == (keep_q, 2, 16)
    assert cfg["num_attention_heads"] // cfg["num_key_value_heads"] == per_group
    student = AutoModelForCausalLM.from_pretrained(str(tmp_path / "init"), dtype=torch.float32)
    student.gradient_checkpointing_enable()
    student.train()
    pats = C.central_unit()["config"]["trainable_patterns"]
    for name, p in student.named_parameters():
        p.requires_grad = any(re.search(x, name) for x in pats)
    assert not student.model.embed_tokens.weight.requires_grad
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=5e-5)
    ids = torch.randint(0, 96, (1, 32))
    loss = student(input_ids=ids, labels=ids).loss
    loss.backward()
    opt.step()
    assert torch.isfinite(loss) and all(torch.isfinite(p).all() for p in student.parameters())


# ---- the build driver's logic (stand-ins) ------------------------------------------------------------------------------

def _build_record(arm: str, run_id: str = "faa_build_x") -> dict:
    """What `build_driver.build_arm` returns for ``arm`` (stand-in hashes; every field the record and the checks read)."""
    st = _j(C.STRUCTURES)["arms"][arm]
    sel = _j(C.SELECTION)
    d = _j(C.DESIGN)
    h = C.sha256_text(f"{arm}:{run_id}")
    shard, cfg, mp_sha = h, C.sha256_text(h + ":config"), C.sha256_text(h + ":mapping")
    ck = {"artifact_digest": C.sha256_text(h + ":artifact"), "config_sha256": cfg, "num_parameters": st["num_parameters"],
          "arch_signature": "a" * 64,
          "shards": [{"filename": "model.safetensors", "sha256": shard, "size_bytes": 1}],
          "geometry": st["geometry"], "geometry_matches_structures": True, "num_parameters_counted": st["num_parameters"],
          "num_parameters_match_structures": True, "reload_forward_finite": True,
          "files_sha256": {"model.safetensors": shard, "config.json": cfg}}
    return {"arm": arm, "run_id": run_id, "started_utc": "t",
            "gates": {g: {"equal": True} for g in ("FFN@3072", "FFN@3840", "ATTENTION@16")},
            "design_sha256": C.sha256_file(C.DESIGN), "selection_sha256": C.sha256_file(C.SELECTION),
            "structures_sha256": C.sha256_file(C.STRUCTURES),
            "root": {"verified": [], "root_teacher_id": d["teacher"]["root_teacher_id"],
                     "root_teacher_sha256": d["teacher"]["root_teacher_sha256"]},
            "mapping": {"content_digest": C.sha256_text(h + ":content"), "width_projection": False,
                        "files": ["mapping.json"], "files_sha256": {"mapping.json": mp_sha}},
            "checkpoint": ck, "ffn": {"intermediate_size": st["geometry"]["intermediate_size"]},
            "attention": {"num_attention_heads": st["geometry"]["num_attention_heads"],
                          "query_heads_sha256": C.sha256_text(json.dumps(sel["attention"]["arms"][arm]["query_heads"],
                                                                         sort_keys=True)), "re_measured_equal": True},
            "state_evaluation": {"role": "diagnostic only"}}


def _relay_of(a: dict) -> dict:
    from stages.single_operator_budget import common as SC
    return {g: {"verified": True, "files_sha256": files, "prefix": f"durable/x/{g}", "relay": "r"}
            for g, files in SC.products(a).items()}


def _record(arm: str, run_id: str = "faa_build_x") -> dict:
    """A COMPLETE init record exactly as `build_driver.init_record` writes it."""
    from stages.ffn_attention_allocation import build_driver as BD
    a = _build_record(arm, run_id)
    return BD.init_record(arm, a, _relay_of(a))


def _smoke(rec: dict, **over) -> dict:
    ck = rec["checkpoint"]["files_sha256"]
    return {"arm": rec["arm"], "run_id": rec["run_id"], "weights_sha256": ck["model.safetensors"],
            "config_sha256": ck["config.json"], "context": 8192, "returncode": 0,
            "rows": [{"tokens": 32, "finite": True}, {"tokens": 32, "finite": True}], **over}


@pytest.mark.parametrize("arm", [A24, A8])
def test_an_init_record_stands_only_with_every_gate_its_heads_and_its_smoke_check(arm):
    from stages.ffn_attention_allocation import inits as I
    rec = _record(arm)
    assert I.record_problems(arm, rec, smoke=_smoke(rec)) == []
    for bend, msg in ((lambda r: r["gates"]["FFN@3840"].update(equal=False), "FFN@3840"),
                      (lambda r: r["gates"]["ATTENTION@16"].update(equal=False), "ATTENTION@16"),
                      (lambda r: r["attention"].update(re_measured_equal=False), "re-measured"),
                      (lambda r: r["checkpoint"].update(num_parameters_counted=1), "parameters"),
                      (lambda r: r["relay"]["init"].update(verified=False), "verified"),
                      (lambda r: r.update(selection_sha256="0" * 64), "another selection")):
        r = _record(arm)
        bend(r)
        assert any(msg in b for b in I.record_problems(arm, r, smoke=_smoke(_record(arm)))), msg
    other = A8 if arm == A24 else A24
    r = _record(arm)
    r["attention"]["query_heads_sha256"] = _record(other)["attention"]["query_heads_sha256"]
    assert I.record_problems(arm, r, smoke=_smoke(r))


@pytest.mark.parametrize("bend,msg", [
    (lambda s: s.update(rows=None, returncode=1), "did not load"),
    (lambda s: s.update(ok=True, rows=[{"tokens": 0, "finite": True}] * 2), "did not load"),    #: a flag is not read
    (lambda s: s["rows"][1].update(finite=False), "did not load"),
    (lambda s: s.update(weights_sha256="0" * 64), "other weights"),
    (lambda s: s.update(context=4096), "context 4096"),
    (lambda s: s.clear(), "no vLLM smoke record")])
def test_the_smoke_verdict_is_re_derived_from_what_was_measured_and_bound_to_the_weights(bend, msg):
    from stages.ffn_attention_allocation import build_driver as BD
    rec = _record(A24)
    sm = _smoke(rec)
    bend(sm)
    assert any(msg in b for b in BD.smoke_problems(sm, rec, 8192))
    assert BD.smoke_problems(_smoke(rec), rec, 8192) == []


def test_the_attention_gate_stops_when_the_re_measured_table_does_not_reproduce(monkeypatch, journal_here):
    SEL = journal_here
    from stages.ffn_attention_allocation import build_driver as BD
    from stages.single_operator_budget import phase1_driver as P1
    table = SEL.score_table(SEL.journal_state(SEL.ATTENTION_STATE))
    q16 = _j(C.SELECTION)["attention"]["q16_gate"]["artifact_digest"]

    def run(scores, digest=q16):
        from aadistill.initialization.operators.attention.gqa._common import select_q_heads_by_score
        res = types.SimpleNamespace(identity=types.SimpleNamespace(artifact_digest=digest),
                                    trace={"head_scores_per_layer": scores,
                                           "kept_q_heads_per_layer": [select_q_heads_by_score(t, 32, 8, 16)
                                                                      for t in scores]})
        monkeypatch.setattr(P1, "run_step", lambda *a, **k: res)
        monkeypatch.setattr(P1, "fixed_spec", lambda *a, **k: None)
        rec = {"gates": {}}
        ad = types.SimpleNamespace(spec_of=lambda t: types.SimpleNamespace(replace=lambda **k: None))
        return rec, BD.attention_gate(rec, None, ad, None, "r", Path("/nonexistent"), "cpu")
    rec, heads = run(table)
    assert rec["gates"]["ATTENTION@16"]["equal"] and all(v["equal"] for v in rec["attention"]["re_measured"].values())
    assert rec["attention"]["score_difference"]["bit_identical"]
    assert {b: list(h) for b, h in heads[A24].items()} == {int(b): v for b, v in
                                                           _j(C.SELECTION)["attention"]["arms"][A24]["query_heads"].items()}
    b, g = _j(C.SELECTION)["attention"]["arms"][A24]["smallest_margin_at"][0]
    bent = [list(t) for t in table]
    grp = range(g * 4, g * 4 + 4)
    ranked = sorted(grp, key=lambda h: (-bent[b][h], h))
    bent[b][ranked[2]], bent[b][ranked[3]] = bent[b][ranked[3]], bent[b][ranked[2]]   #: flip the 24-head near-tie
    with pytest.raises(BD.DriverError, match="does not reproduce"):
        run(bent)
    with pytest.raises(P1.DriverError):
        run(table, digest="0" * 64)


def test_the_ffn_score_export_runs_the_operator_s_own_chain_and_reproduces_its_selections(tmp_path, monkeypatch):
    """`select_ffn` with the REAL FFN operator (`ffn.activation_importance_v0.apply`, its own `ctx.cached_stats`
    collection into the run's `RetainingStatsCache`) on a tiny teacher: cache.retained -> ffn_scores (the statistics
    moved to the teacher's device by the operator's own `stats_to`) -> ffn_neuron_importance -> the verification ->
    the saved table. Only the session plumbing (`fixed_spec` / `run_step`'s fixed path) is stood in for."""
    import torch
    from aadistill.initialization import device as DEV
    from aadistill.initialization.operators.base import OperatorContext
    from aadistill.initialization.operators.ffn.dense.activation_importance import FFN_ACTIVATION_IMPORTANCE_V0 as F
    from aadistill.initialization.specs.arch import get_adapter
    from safetensors.torch import load_file
    from stages.ffn_attention_allocation import build_driver as BD
    from stages.single_operator_budget import phase1_driver as P1
    teacher, ad = _tiny_teacher(), get_adapter("qwen3")
    torch.manual_seed(5)
    items = [{"input_ids": torch.randint(0, 96, (1, 24))} for _ in range(4)]
    sizes = {"gate_64": 64, "gate_96": 96, A24: 48, A8: 112}
    sel = {"ffn": {"impl_id": F.impl_id, "profile_id": "p", "config_hash": "h",
                   "gates": {"64": {"artifact_digest": "g64"}, "96": {"artifact_digest": "g96"}},
                   "targets": {A24: 48, A8: 112}}}
    monkeypatch.setattr(BD, "selection", lambda: sel)
    monkeypatch.setattr(BD, "ffn_sizes", lambda: dict(sizes))
    monkeypatch.setattr(P1, "fixed_spec", lambda s, step, target, device, label, want=None: (target, want))
    moved = []
    real_to = DEV.stats_to
    monkeypatch.setattr(DEV, "stats_to", lambda st, dev: (moved.append(str(dev)), real_to(st, dev))[1])

    def run_step(spec, adapter, model, root_sha, work, s, cache):
        target, want = spec
        ctx = OperatorContext(adapter=adapter, model=model, parent_spec=adapter.spec_of(model), target_spec=target,
                              profile=None, calibration_items=items, seed=0, stats_cache=cache,
                              stats_cache_key="ffn|teacher|profile")
        out = F.apply(ctx)
        return types.SimpleNamespace(identity=types.SimpleNamespace(artifact_digest=want or "child"),
                                     selection={"kept_neurons": out.artifacts["kept_neurons"]},
                                     result_spec_hash="r", trace=out.trace)
    monkeypatch.setattr(P1, "run_step", run_step)
    rec = {"gates": {}}
    kept = BD.select_ffn(rec, None, ad, teacher, "root", tmp_path / "w", "cpu", tmp_path / "out")
    assert rec["ffn"]["statistics_passes"] == 1 and rec["ffn"]["scores"]["reproduces_every_kept_set"]
    assert str(DEV.model_device(teacher)) in moved                      #: the operator's own device path
    saved = load_file(str(tmp_path / "out" / "records" / BD.FFN_SCORES))["ffn_neuron_scores"]
    assert saved.dtype == torch.float64 and tuple(saved.shape) == (2, 128) and saved.device.type == "cpu"
    for arm in (A24, A8):
        assert BD.kept_from_scores(saved, sizes[arm]) == kept[arm]
    with pytest.raises(BD.DriverError, match="do not reproduce"):
        bent = {k: [list(r) for r in v] for k, v in {"gate_64": BD.kept_from_scores(saved, 64)}.items()}
        bent["gate_64"][0][0] = 127 if bent["gate_64"][0][0] != 127 else 126
        BD.verify_ffn_scores(saved, bent, {"gate_64": 64})


def test_the_build_contract_and_its_completion(tmp_path):
    from stages.ffn_attention_allocation import build_driver as BD
    assert BD.contract()["attention_reusable"]
    out = tmp_path / "out"
    assert set(L.build_completion(out)) == {"report", f"init:{A24}", f"init:{A8}"}
    for arm in (A24, A8):
        rec = _record(arm)
        C.write_json(out / arm / "init_record.json", rec)
        C.write_json(BD.smoke_path(out, arm), _smoke(rec))
    C.write_json(out / "report.json", {"status": "COMPLETE"})
    assert L.build_completion(out) == {}
    C.write_json(BD.smoke_path(out, A8), _smoke(_record(A8), returncode=1))
    assert set(L.build_completion(out)) == {f"init:{A8}"}


def _fake_put(a: dict):
    from stages.single_operator_budget import common as SC

    def put(payload, timeout_s):
        return {"verified": True, "prefix": payload["prefix"], "relay": "r",
                "files_sha256": {k: v for g in SC.products(a).values() for k, v in g.items() if k in payload["files"]}}
    return put


def _products(work: Path, arm: str) -> None:
    for rel_ in ("init/model.safetensors", "init/config.json", "mapping/mapping.json"):
        (work / arm / "products" / rel_).parent.mkdir(parents=True, exist_ok=True)
        (work / arm / "products" / rel_).write_bytes(b"x")


def test_persist_writes_the_record_only_with_a_verified_manifest(tmp_path):
    from stages.ffn_attention_allocation import build_driver as BD
    from stages.single_operator_budget import common as SC
    before = BD.bind()
    try:
        out, work = tmp_path / "out", tmp_path / "work"
        a = _build_record(A24)
        C.write_json(out / A24 / "records" / "build.json", a)
        _products(work, A24)
        marks, prefixes = [], []
        status = types.SimpleNamespace(mark=marks.append)
        put = _fake_put(a)
        doc = BD.persist(A24, out, work, "faa_build_x", status,
                         put=lambda p, t: (prefixes.append(p["prefix"]), put(p, t))[1])
        assert doc["status"] == "COMPLETE" and (out / A24 / "init_record.json").is_file()
        assert prefixes == [f"durable/stage1_ffn_attention_allocation/{A24}/init/{a['mapping']['content_digest'][:16]}"] * 2
        assert marks[-1] == f"INIT_RECORD_WRITTEN:{A24}"
        (out / A24 / "init_record.json").unlink()
        with pytest.raises(BD.DriverError, match="not its manifest"):
            BD.persist(A24, out, work, "faa_build_x", status, put=lambda p, t: {"verified": False})
        assert not (out / A24 / "init_record.json").exists()
    finally:
        SC.restore(before)


def test_the_smoke_starts_only_after_release_with_room_and_without_the_trainer_s_allocator(tmp_path, monkeypatch):
    from stages.ffn_attention_allocation import build_driver as BD
    mem = {"cuda": True, "total_gib": 44.39, "free_gib": 30.0, "allocated_gib": 9.1}
    assert BD.gpu_room_problems(mem) and BD.gpu_room_problems({**mem, "free_gib": 43.5}) == []
    seen = {}
    from stages.single_operator_budget import common as SC
    monkeypatch.setattr(SC, "package", lambda src, dest: Path(dest).mkdir(parents=True, exist_ok=True))

    def run(cmd, **k):
        seen["env"] = k.get("env")
        return types.SimpleNamespace(returncode=0, stdout='SMOKE_RESULT [{"tokens": 3, "finite": true}, '
                                                          '{"tokens": 3, "finite": true}]', stderr="")
    monkeypatch.setattr(BD.subprocess, "run", run)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    got = BD.vllm_smoke(tmp_path / "m", tmp_path, "/opt/vllm/bin/python", 8192)
    assert got["returncode"] == 0 and "PYTORCH_CUDA_ALLOC_CONF" not in seen["env"]


def _attempt_world(monkeypatch, tmp_path, fail_after: str | None):
    """`build_driver.main` with its heavy phases stood in: build_phase writes each todo arm's build record and persists
    it through the real `persist` (a verified stand-in put), and raises after ``fail_after``; the smoke engine and
    the init's fetch are stand-ins; the release, the takeover, the smoke records and the report are real."""
    from stages.ffn_attention_allocation import build_driver as BD
    calls = []

    def build_phase(todo, out, work, device, run_id, status, report):
        calls.append(("build", list(todo)))
        for arm in todo:
            a = _build_record(arm, run_id)
            C.write_json(out / arm / "records" / "build.json", a)
            _products(work, arm)
            BD.persist(arm, out, work, run_id, status, put=_fake_put(a))
            report["arms"][arm] = {"built_by": run_id}
            if arm == fail_after:
                raise BD.DriverError(f"stand-in failure after {arm}")
    monkeypatch.setattr(BD, "build_phase", build_phase)
    monkeypatch.setattr(BD, "release_gpu", lambda: (calls.append(("release",)), {"cuda": False})[1])
    monkeypatch.setattr(BD, "local_init", lambda arm, rec, work: tmp_path / "pkg")
    monkeypatch.setattr(BD, "vllm_smoke", lambda d, w, py, ctx: (calls.append(("smoke",)), {
        "rows": [{"tokens": 4, "finite": True}] * 2, "returncode": 0, "context": ctx, "seconds": 1.0})[1])
    return calls


def _run(BD, out, work, run_id, resume=None) -> int:
    argv = ["--run-id", run_id, "--out", str(out), "--work", str(work), "--status", str(work / "status"),
            "--device", "cpu"]
    return BD.main(argv + (["--resume", str(resume)] if resume else []))


def _tree(tmp_path: Path) -> Path:
    """A copy of what the adoption and the formal derivation read (configs, the central plan, structures)."""
    root = tmp_path / "root"
    for rel_ in (L.ROUND, L.DESIGN, L.SELECTION, L.STRUCTURES, C.central()["training_plan"]):
        (root / rel_).parent.mkdir(parents=True, exist_ok=True)
        (root / rel_).write_bytes((REPO / rel_).read_bytes())
    return root


@pytest.mark.parametrize("via", ["directory", "archive"])
def test_a_partial_build_is_taken_over_completed_adopted_and_derived_into_formal_plans(tmp_path, monkeypatch, via):
    """Attempt 1 makes A durable and fails before B; attempt 2 takes attempt 1's evidence over (a directory, or the
    staged archive of it), reuses A (its run id kept), builds only B, runs both smoke checks; both arms pass, are
    adopted with A's provenance checked against attempt 1's own secured copy, and the REAL derivation gives formal
    plans that pass formal-check."""
    import tarfile
    from stages.depth_merge import plan as PL
    from stages.ffn_attention_allocation import build_driver as BD
    from stages.ffn_attention_allocation import inits as I
    from stages.ffn_attention_allocation import plans as PLN
    r1, r2 = "faa_build_20270101_000001", "faa_build_20270102_000002"
    out1, out2 = tmp_path / "a1" / "out", tmp_path / "a2" / "out"
    calls = _attempt_world(monkeypatch, tmp_path, fail_after=A24)
    assert _run(BD, out1, tmp_path / "a1" / "w", r1) == 3
    rep1 = _j(out1 / "report.json")
    assert rep1["status"] == "FAILED" and BD.durable_init(out1, A24) and not BD.durable_init(out1, A8)
    src = out1
    if via == "archive":
        src = tmp_path / "resume_a1.tgz"
        with tarfile.open(src, "w:gz") as t:
            t.add(out1, arcname=".")
    calls = _attempt_world(monkeypatch, tmp_path, fail_after=None)
    assert _run(BD, out2, tmp_path / "a2" / "w", r2, resume=src) == 0
    rep2 = _j(out2 / "report.json")
    assert rep2["status"] == "COMPLETE" and rep2["attempt_chain"] == [r1]
    assert ("build", [A8]) in calls and ("build", [A24]) not in calls          #: A is reused, never rebuilt
    assert calls.index(("release",)) < calls.index(("smoke",))                  #: the GPU released before the engine
    assert _j(out2 / A24 / "init_record.json")["run_id"] == r1 and _j(out2 / A8 / "init_record.json")["run_id"] == r2
    root = _tree(tmp_path)
    secured = root / C.rel(C.LOGS) / "runs" / r1 / "evidence" / A24 / "init_record.json"
    secured.parent.mkdir(parents=True, exist_ok=True)
    secured.write_bytes((out1 / A24 / "init_record.json").read_bytes())        #: attempt 1's closeout copy
    ev = out2
    if via == "archive":
        ev = tmp_path / "a2.tgz"
        with tarfile.open(ev, "w:gz") as t:
            t.add(out2, arcname=".")
    got = I.adopt(r2, ev, root)
    assert {a: got[a]["built_by"] for a in got} == {A24: r1, A8: r2}
    for arm in (A24, A8):
        f = tmp_path / f"formal_{arm}.json"
        doc = PL.derive(arm, root / I.adopted_path(arm), root)
        f.write_text(PL.render(doc))
        monkeypatch.setattr(PLN, "formal_path", lambda a, f=f: f)
        assert PLN.formal_problems(arm, root) == [], arm
        assert doc["units"][0]["config"]["lineage"]["initialization"]["model_safetensors_sha256"] == \
            _j(root / I.adopted_path(arm))["checkpoint"]["files_sha256"]["model.safetensors"]


def test_adoption_is_all_or_nothing_and_checks_the_takeover_s_source(tmp_path, monkeypatch):
    from stages.ffn_attention_allocation import build_driver as BD
    from stages.ffn_attention_allocation import inits as I
    r1, r2 = "faa_build_20270101_000001", "faa_build_20270102_000002"
    out1, out2 = tmp_path / "a1" / "out", tmp_path / "a2" / "out"
    _attempt_world(monkeypatch, tmp_path, fail_after=A24)
    _run(BD, out1, tmp_path / "a1" / "w", r1)
    _attempt_world(monkeypatch, tmp_path, fail_after=None)
    assert _run(BD, out2, tmp_path / "a2" / "w", r2, resume=out1) == 0
    root = _tree(tmp_path)
    #: no secured copy of attempt 1's record on the dev box: the takeover cannot be checked, nothing is adopted
    with pytest.raises(C.FAAError, match="no secured copy"):
        I.adopt(r2, out2, root)
    assert not (root / I.adopted_path(A8)).exists() and not (root / I.adopted_path(A24)).exists()
    secured = root / C.rel(C.LOGS) / "runs" / r1 / "evidence" / A24 / "init_record.json"
    secured.parent.mkdir(parents=True, exist_ok=True)
    secured.write_bytes(b"{}")                                                  #: another record under that run
    with pytest.raises(C.FAAError, match="differs from"):
        I.adopt(r2, out2, root)
    secured.write_bytes((out1 / A24 / "init_record.json").read_bytes())
    #: the second arm fails its check: the first is NOT left adopted
    sm = _j(BD.smoke_path(out2, A8))
    C.write_json(BD.smoke_path(out2, A8), {**sm, "rows": [{"tokens": 0, "finite": True}] * 2, "ok": True})
    with pytest.raises(C.FAAError, match="nothing adopted"):
        I.adopt(r2, out2, root)
    assert not (root / I.adopted_path(A24)).exists()
    C.write_json(BD.smoke_path(out2, A8), sm)
    assert set(I.adopt(r2, out2, root)) == {A24, A8}
    assert set(I.adopt(r2, out2, root)) == {A24, A8}                            #: the same bytes again: idempotent
    other = _j(root / I.adopted_path(A8))
    (root / I.adopted_path(A8)).write_text(json.dumps({**other, "run_id": "x"}))
    with pytest.raises(C.FAAError, match="never replaced"):
        I.adopt(r2, out2, root)


def test_a_failed_smoke_is_run_again_on_the_existing_products_never_rebuilt(tmp_path, monkeypatch):
    from stages.ffn_attention_allocation import build_driver as BD
    r1, r2 = "faa_build_20270101_000001", "faa_build_20270102_000002"
    out1, out2 = tmp_path / "a1" / "out", tmp_path / "a2" / "out"
    _attempt_world(monkeypatch, tmp_path, fail_after=None)
    monkeypatch.setattr(BD, "vllm_smoke", lambda d, w, py, ctx: {"rows": None, "returncode": 1, "context": ctx})
    assert _run(BD, out1, tmp_path / "a1" / "w", r1) == 3
    assert _j(out1 / "report.json")["status"] == "CHECKS_INCOMPLETE"
    calls = _attempt_world(monkeypatch, tmp_path, fail_after=None)
    assert _run(BD, out2, tmp_path / "a2" / "w", r2, resume=out1) == 0
    assert not any(c[0] == "build" for c in calls) and calls.count(("smoke",)) == 2
    assert all(_j(BD.smoke_path(out2, a))["run_id"] == r2 for a in (A24, A8))


# ---- the launcher: kinds, the pair, issue refusals --------------------------------------------------------------------

def test_the_variant_registers_one_build_kind_and_one_pair_kind_of_both_arms():
    assert V.kinds == ("faa_build", "faa_train")
    assert V.pair_kinds == {"faa_train": (A24, A8)} and V.train_kinds == {"faa_train": (A24, A8)}
    assert V.pair_disk_gb == {"faa_train": 200}
    assert S.pair_arms(V, "faa_train", None) == (A24, A8) and S.pair_arms(V, "faa_train", A24) == ()
    from stages.depth_merge import common as DC
    from stages.depth_merge import train_driver as TDR
    for a in (A24, A8):
        assert DC.is_ffn_attention_allocation(a) and not DC.is_recurrent(a)
        assert TDR.launcher_of(a)[1] == "faa_train"
    sp_b = L.launch_spec("faa_build", minutes=10.0)
    assert sp_b.disk_gb == 100 and sp_b.driver.endswith("ffn_attention_allocation/build_driver.py")
    sp_t = L.launch_spec("faa_train", minutes=10.0)
    assert sp_t.disk_gb == 200 and sp_t.driver.endswith("depth_merge/pair_driver.py")
    assert L.launch_spec("faa_train", minutes=10.0, arm=A8).disk_gb == 150


def test_the_pair_command_runs_two_independent_trainers_on_two_gpus():
    ctx = types.SimpleNamespace(args=types.SimpleNamespace(run_id="faa_train_20270101_000000", dry_run=True),
                                auth=types.SimpleNamespace(stage_conditions={}),
                                evidence={"relay_need": {"peak_bytes": 10, "object_allowance_bytes": 2097152},
                                          "billed_window_deadline_utc": "2027-01-02T00:00:00Z"})
    launch = L.launch_spec("faa_train", minutes=10.0)
    cmd = S.command(V, launch, "faa_train", None, ctx, None)
    assert "depth_merge/pair_driver.py" in cmd and "--gpus 0,1" in cmd
    assert f"training_plan_{A24}.json,logs/stages/stage-1/ffn_attention_allocation/plans/training_plan_{A8}.json" in cmd
    assert "--relay-capacity-bytes 10" in cmd and "--barrier-timeout-minutes 20.0" in cmd
    assert "DDP" not in cmd and "torchrun" not in cmd


def test_the_launch_parser_carries_two_gpus_and_the_pair_gate(monkeypatch):
    from shared import study_engineering as SE
    from stages.depth_recurrence.tests.test_ufl_seed2 import _runner_argv
    from stages.ffn_attention_allocation import readiness as R
    c = R.commands()
    a = SE.build_parser("x", gpu=S.GPU).parse_args(_runner_argv(c["11_launch_train"]["argv"][2:]))
    assert (a.gpu_count, a.disk_gb) == (2, 200)
    gate = {g.__name__: g for g in S.gates(V, None)}["the_pair_has_one_gpu_per_arm"]
    ctx = types.SimpleNamespace(args=a, auth=types.SimpleNamespace(
        stage_conditions={"kind": "faa_train", "gpus": json.dumps({S.GPU: 1.11}), "gpu_count_max": "2"},
        hard_cap_usd=54.0), evidence={})
    assert gate(ctx)[0]
    one = list(c["11_launch_train"]["argv"][2:])
    one[one.index("--gpu-count") + 1] = "1"
    ctx.args = SE.build_parser("x", gpu=S.GPU).parse_args(_runner_argv(one))
    assert not gate(ctx)[0]


@pytest.mark.parametrize("which,kind,arm,gpus,price", [("4_launch_build", "faa_build", None, 1, 1.11),
                                                        ("11_launch_train", "faa_train", None, 2, 2.22),
                                                        ("resume_one_arm", "faa_train", A24, 1, 1.11)])
def test_each_launch_command_prices_the_whole_pod(which, kind, arm, gpus, price):
    """--max-price is the POD's hourly price: the generated command goes through the real parser and the grant's price
    check, and the launcher's all-in at THAT price and disk over the proposal's driver minutes is the proposal's cap
    (a pair priced at one GPU's price would be half of it)."""
    from shared import study_engineering as SE
    from stages.depth_recurrence.tests.test_ufl_seed2 import _runner_argv
    from stages.ffn_attention_allocation import readiness as R
    c = R.commands()
    argv = (c[which]["launch"] if which == "resume_one_arm" else c[which])["argv"][2:]
    a = SE.build_parser("x", gpu=S.GPU).parse_args(_runner_argv(argv))
    assert (a.gpu_count, a.max_price) == (gpus, price)
    prop = _j(REPO / V.proposal_path(kind))
    ctx = types.SimpleNamespace(args=a, auth=types.SimpleNamespace(stage_conditions={
        "kind": kind, "gpus": json.dumps(prop["gpus"]), "gpu_count_max": str(prop["gpu_count_max"])},
        hard_cap_usd=prop["per_session_hard_cap_usd"]), evidence={})
    pre = {g.__name__: g for g in SE.prechecks(V.study(), L.launch_spec(kind, minutes=10.0, arm=arm))}
    assert pre["the_gpu_and_price_are_the_grants"](ctx)[0]
    k = prop["kinds"][kind]
    terms = k["per_arm"][arm] if arm else k
    got = S.launcher_pricing(V, L.Authorization, kind, arm, a.max_price)(terms["driver_minutes"])
    assert got["launch"].disk_gb == a.disk_gb
    assert abs(got["all_in"]["all_in_usd"] - terms["per_session_hard_cap_usd"]) < 1e-6
    assert terms["max_price_per_pod_hour"] == a.max_price                        #: the proposal names the same price
    if gpus == 2:
        half = S.launcher_pricing(V, L.Authorization, kind, arm, price / 2)(terms["driver_minutes"])
        assert half["all_in"]["all_in_usd"] < 0.6 * terms["per_session_hard_cap_usd"]


def test_the_allocator_setting_is_the_trainers_alone_and_alike_for_both_arms():
    from stages.ffn_attention_allocation import plans as PLN
    from stages.single_operator_budget import train_driver as SD
    envs = {}
    for arm in (A24, A8):
        plan = _j(PLN.expected_path(arm))
        envs[arm] = SD.trainer_env(plan)
        assert "PYTORCH_CUDA_ALLOC_CONF" not in json.dumps(plan["units"][0]["config"])   #: not in the hashed config
        assert plan["execution"]["source"]["sha256"] == C.sha256_file(C.CONFIGS / "execution.json")
        d = PLN.plan_diff(arm, plan)
        assert d["ok"] and any(r["key"] == "execution" for r in d["plan_keys_differing"])
    assert envs[A24] == envs[A8] == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    from stages.ffn_attention_allocation import build_driver as BD
    assert "PYTORCH_CUDA_ALLOC_CONF" in BD.SMOKE_ENV_DROP                      #: the engine keeps its own setting


def test_a_resume_example_is_priced_with_its_disk_and_issued_only_inside_what_is_left():
    q = _j(C.RESULTS / "faa_quote.json")
    fr = q["train"]["failure_resume"]
    for k, r in fr["attempts"].items():
        assert r["cap_needed_includes"]["disk_usd"] > 0 and r["cap_needed_includes"]["container_disk_gb"] == 150
        assert r["cap_needed_usd"] > r["expected_usd_incl_disk"] > 0
    ex = fr["examples"]
    assert ex["pair_spent_its_cap"]["ceiling_left_usd"] == 0.0 and not any(ex["pair_spent_its_cap"]["fits_the_ceiling"].values())
    left = ex["pair_spent_its_expected"]["ceiling_left_usd"]
    for k, ok in ex["pair_spent_its_expected"]["fits_the_ceiling"].items():
        assert ok == (fr["attempts"][k]["cap_needed_usd"] <= left)


def _prepared(monkeypatch, tmp_path: Path) -> Path:
    """The round as prepared, before the build, whatever the repository holds now: a copy of the records the checks
    read (`_tree`) with no adopted init record and no formal plan; the issuer's pre-issue checks read that copy."""
    from stages.ffn_attention_allocation import plans as PLN
    from stages.ffn_attention_allocation import readiness as R
    root = _tree(tmp_path)
    monkeypatch.setattr(PLN, "formal_path", lambda arm: root / C.rel(C.LOGS) / "plans" / f"training_plan_{arm}.json")
    monkeypatch.setitem(V.issue_checks, "faa_build", lambda arm, req: R.build_ready(arm, req, root))
    monkeypatch.setitem(V.issue_checks, "faa_train", lambda arm, req: R.train_ready(
        arm, req, root, central={"material_incompatibilities": []}))
    return root


def _issue_world(monkeypatch, kind: str):
    from shared import study_engineering as SE
    from stages.depth_merge import storage as ST
    g = {**_j(REPO / V.proposal_path(kind)), "status": "granted", "granted_by": "maintainer",
         "_source": str(V.grant_path(kind))}
    pos = {"project_cap_usd": g["project_cumulative_cap_usd"], "project_remaining_usd": 500.0, "balance_usd": 500.0,
           "account_pods": [], "account_volumes": [], "fetched_utc": "t"}
    monkeypatch.setattr(S, "kind_grant", lambda v, kind, dry_run=False, arm=None: dict(g))
    monkeypatch.setattr(SE, "envelope", lambda *a, **k: {"ceiling_usd": g["ceiling_usd"], "spent_usd": 0.0,
                                                         "remaining_usd": g["ceiling_usd"], "runs": []})
    monkeypatch.setattr(SE, "live_position", lambda *a, **k: dict(pos))
    monkeypatch.setattr(ST, "dev_box_live", lambda: {"free_bytes": 40 * 2 ** 30, "free_gib": 40.0})
    seen = {}

    def issue(st, run_id, **k):
        seen.update(k, run_id=run_id)
        Path(k["out"]).write_text("{}")
        return Path(k["out"])
    monkeypatch.setattr(SE, "issue", issue)
    return g, seen


def test_the_real_build_issue_entry_binds_the_round_s_records(tmp_path, monkeypatch, capsys):
    from stages.ffn_attention_allocation import inits as I
    root = _prepared(monkeypatch, tmp_path)
    g, seen = _issue_world(monkeypatch, "faa_build")
    cap = f"{int(g['per_session_hard_cap_usd'] * 100) / 100:.2f}"
    rc = L.main(["issue", "--kind", "faa_build", "--run-id", "faa_build_20270101_000000", "--expected-usd", "0.88",
                 "--hard-cap-usd", cap, "--dry-run", "--out", str(tmp_path / "auth.json")])
    out = capsys.readouterr().out
    assert rc == 0, out
    c = seen["conditions"]
    assert c["build_arm"] == "ffn_attention_allocation"
    for k, p in (("design_sha256", C.DESIGN), ("selection_sha256", C.SELECTION), ("structures_sha256", C.STRUCTURES),
                 ("round_sha256", C.ROUND)):
        assert c[k] == C.sha256_file(p)
    assert _j(tmp_path / "readiness.json")["ok"]
    # once an arm is built and adopted, the build is never issued again
    (root / I.adopted_path(A8)).parent.mkdir(parents=True)
    (root / I.adopted_path(A8)).write_text(json.dumps(_record(A8)))
    rc = L.main(["issue", "--kind", "faa_build", "--run-id", "faa_build_20270101_000001", "--expected-usd", "0.88",
                 "--hard-cap-usd", cap, "--dry-run", "--out", str(tmp_path / "auth2.json")])
    out = capsys.readouterr().out
    assert rc == 11 and "never rebuilt" in out and not (tmp_path / "auth2.json").exists(), out


@pytest.mark.parametrize("formal", ["missing", "the expected plan"])
def test_the_pair_issue_refuses_an_expected_plan(tmp_path, monkeypatch, capsys, formal):
    from stages.ffn_attention_allocation import inits as I
    from stages.ffn_attention_allocation import plans as PLN
    root = _prepared(monkeypatch, tmp_path)
    if formal == "the expected plan":                   #: adopted (stand-in) records, the expected plans as formal
        for arm in (A24, A8):
            (root / I.adopted_path(arm)).parent.mkdir(parents=True, exist_ok=True)
            (root / I.adopted_path(arm)).write_text(json.dumps(_record(arm)))
            (root / I.adopted_smoke_path(arm)).write_text(json.dumps(_smoke(_record(arm))))
            PLN.formal_path(arm).parent.mkdir(parents=True, exist_ok=True)
            PLN.formal_path(arm).write_bytes(PLN.expected_path(arm).read_bytes())
        assert all("is not the derivation" in " ".join(PLN.formal_problems(a, root)) for a in (A24, A8))
    _issue_world(monkeypatch, "faa_train")
    rc = L.main(["issue", "--kind", "faa_train", "--run-id", "faa_train_20270101_000000", "--expected-usd", "43.0",
                 "--hard-cap-usd", "54.0", "--dry-run", "--out", str(tmp_path / "auth.json")])
    out = capsys.readouterr().out
    assert rc == 11 and "REFUSED at $0" in out and "formal_plans" in out and not (tmp_path / "auth.json").exists(), out


def test_the_pair_artifact_binds_each_arm_s_own_plan_and_init(tmp_path):
    """With formal plans and adopted records in a copy (stand-ins), the pair's conditions bind every arm's plan and
    init record by sha256, each arm its own; a single-arm session binds only its arm."""
    from stages.depth_merge import plan as PL
    from stages.ffn_attention_allocation import inits as I
    from stages.ffn_attention_allocation import plans as PLN
    root = tmp_path / "r"
    for rel_ in (L.ROUND, L.DESIGN, L.SELECTION, L.STRUCTURES):
        (root / rel_).parent.mkdir(parents=True, exist_ok=True)
        (root / rel_).write_bytes((REPO / rel_).read_bytes())
    for arm in (A24, A8):
        rec = root / I.adopted_path(arm)
        rec.parent.mkdir(parents=True, exist_ok=True)
        rec.write_text(json.dumps(_record(arm)))
        doc = _j(PLN.expected_path(arm))
        doc.pop("status")
        doc["init_record"]["sha256"] = C.sha256_file(rec)
        p = root / S.plan_path(arm)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(PL.render(doc))
    c = S.kind_conditions(V, "faa_train", root)
    assert c["pair_arms"] == f"{A24},{A8}"
    for arm in (A24, A8):
        assert c[f"pair:{arm}:plan"] == S.plan_path(arm)
        assert c[f"pair:{arm}:init_record_sha256"] == C.sha256_file(root / I.adopted_path(arm))
    assert c[f"pair:{A24}:plan_sha256"] != c[f"pair:{A8}:plan_sha256"]
    one = S.kind_conditions(V, "faa_train", root, arm=A8)
    assert one["arm"] == A8 and one["plan"] == S.plan_path(A8) and "pair_arms" not in one


def test_each_arm_s_unit_paths_and_resume_are_its_own():
    from stages.ffn_attention_allocation import plans as PLN
    from stages.depth_merge import train_driver as TDR
    a, b = _j(PLN.expected_path(A24)), _j(PLN.expected_path(A8))
    ua, ub = a["units"][0], b["units"][0]
    assert ua["unit"] != ub["unit"] and ua["config"]["out_dir"] != ub["config"]["out_dir"]
    assert ua["config"]["student_path"] != ub["config"]["student_path"]
    assert ua["config"]["run_name"] != ub["config"]["run_name"]
    assert a["relay_prefix_root"] == b["relay_prefix_root"] == "durable/stage1_ffn_attention_allocation"
    assert C.central_unit()["config"]["out_dir"] not in (ua["config"]["out_dir"], ub["config"]["out_dir"])


def test_a_resume_archive_of_the_other_arm_or_the_central_plan_is_refused_on_the_pod(tmp_path):
    from stages.depth_merge import train_driver as TDR
    from stages.ffn_attention_allocation import plans as PLN
    out = tmp_path / "out"
    out.mkdir()
    plan = PLN.expected_path(A24)
    (out / "resume_manifest.json").write_text(json.dumps({"arm": A8, "plan": {"sha256": C.sha256_file(plan)},
                                                          "files_sha256": {}}))
    assert any("not faa_ffn3200_q24's" in x for x in TDR.resume_manifest_problems(out, A24, plan))
    (out / "resume_manifest.json").write_text(json.dumps({"arm": A24, "plan": {
        "sha256": C.sha256_file(REPO / C.central()["training_plan"])}, "files_sha256": {}}))
    assert any("another plan" in x for x in TDR.resume_manifest_problems(out, A24, plan))
    (out / "resume_manifest.json").write_text(json.dumps({"arm": A24, "plan": {"sha256": C.sha256_file(plan)},
                                                          "files_sha256": {}}))
    assert TDR.resume_manifest_problems(out, A24, plan) == []


# ---- the quote and the storage ----------------------------------------------------------------------------------------

def test_the_quote_prices_the_pair_pod_until_the_slower_arm_ends():
    q = _j(C.RESULTS / "faa_quote.json")
    t = q["train"]
    tl = t["expected_timeline"]
    slow = max(x["minutes_after_setup"] for x in tl.values())
    fast = min(x["minutes_after_setup"] for x in tl.values())
    assert t["idle_gpu_tail_minutes"] == round(slow - fast, 1) > 0
    assert t["expected_pod_minutes"] > slow and t["cap"]["all_in_usd"] > t["expected_usd"] > 0
    assert t["gpus"] == 2 and t["price_per_hour_pod"] == 2 * q["price_bound_per_gpu_hour"]
    assert t["attempt_rule"]["pair"]["arms"] == 2 and t["attempt_rule"]["training"]["monitor_steps"] == []
    per = t["per_arm"]
    assert per[A24]["minutes"]["training"] > per[A8]["minutes"]["training"]   #: more attention FLOPs, slower
    assert t["central_measured"]["run"] == "sob1_train_ffn_attention_20261124_033254"
    assert "v3_mse" not in json.dumps(t["attempt_rule"]["measured_in"])          #: not the FL constants
    st = q["storage"]
    assert st["container_disk"]["fits"] and st["container_disk"]["proposed_gb"] == 200
    f = q["funding"]
    assert f["whole_round"]["need_usd"] == round(q["build"]["cap"]["all_in_usd"] + t["cap"]["all_in_usd"] + 1.0, 4)


def test_the_relay_plan_finds_the_pair_s_shortfall_from_a_reading():
    from stages.ffn_attention_allocation import quote as Q
    need = Q.pair_relay_need()
    gib = 2 ** 30
    live = {"used_bytes": 40 * gib, "headroom_bytes": 100 * gib, "utc": "t", "lfs_paths": {}}
    assert Q.relay_plan(live)["shortfall_gib"] == 0 and Q.relay_plan(live)["stages"][1]["fits"]
    tight = {**live, "headroom_bytes": int(need["need_bytes"])}
    r = Q.relay_plan(tight)
    assert r["shortfall_gib"] > 0 and not r["stages"][1]["fits"]                #: the inits come first
    assert set(need["arms"]) == {A24, A8} and need["need_bytes"] > max(n["need_bytes"] for n in need["per_arm"].values())
    assert need["need_bytes"] < need["unlocked_need_bytes"]                    #: the relay lock: one transient


# ---- the quote after part or all of the build: the live state + what is still to happen (maintainer 2026-12-23) ------

GIB = 2 ** 30


def _persisted(store: Path, run: str, arm: str, *, status: str = "COMPLETE") -> dict:
    """A build attempt's secured evidence of ``arm`` in a stand-in store (``<store>/<run>/store/out``): its init
    record at the round's real relay prefix, its passing smoke record and the attempt's report."""
    rec = _record(arm, run)
    pre = f"durable/stage1_ffn_attention_allocation/{arm}/init/{rec['mapping']['content_digest'][:16]}"
    for g in rec["relay"].values():
        g["prefix"] = pre
    out = store / run / "store" / "out"
    C.write_json(out / arm / "init_record.json", rec)
    C.write_json(out / arm / "checks" / "vllm_smoke.json", _smoke(rec))
    C.write_json(out / "report.json", {"run_id": run, "status": status})
    return rec


def _on_relay(*recs) -> tuple[dict, set]:
    """The relay as a reading lists it (LFS paths: sha256, bytes, references) and as `relay_present` answers it."""
    lfs, there = {}, set()
    for rec in recs:
        for g in rec["relay"].values():
            for k, sha in g["files_sha256"].items():
                lfs[f"{g['prefix']}/{k}"] = [sha, 4 * GIB if k.endswith(".safetensors") else 2048, 1]
                there.add((f"{g['prefix']}/{k}", sha))
    return lfs, there


def _present(there: set):
    return lambda g: all((f"{g['prefix']}/{k}", sha) in there for k, sha in g["files_sha256"].items())


def _states(tmp_path, store, lfs, there, root: Path | None = None) -> dict:
    from stages.ffn_attention_allocation import quote as Q
    return Q.relay_inits_live(lfs, root or _tree(tmp_path), present=_present(there), store=store)


def _reading(states: dict, used: int = 20 * GIB, head: int = 70 * GIB) -> dict:
    return {"used_bytes": used, "headroom_bytes": head, "utc": "t", "lfs_paths": {}, "faa_inits": states}


def test_the_quote_counts_only_what_the_build_still_writes_from_the_persisted_objects(tmp_path):
    """Before the build both increments are still to come; with ONE legal product on the relay only the other; with
    both nothing (the reading already holds them); objects no legal record verifies stay in the use and the arm's whole
    increment is still counted. Judged from the relay's objects and the records, never from adoption alone."""
    from stages.ffn_attention_allocation import quote as Q
    inc = {a: Q.init_increment_bytes(a) for a in (A24, A8)}
    store = tmp_path / "store"
    st0 = _states(tmp_path, store, {}, set())
    assert {a: v["state"] for a, v in st0.items()} == {A24: "absent", A8: "absent"}
    r0 = Q.relay_plan(_reading(st0))
    assert r0["stages"][0]["adds_bytes"] == inc[A24] + inc[A8] + GIB
    assert r0["stages"][0]["headroom_after_gib"] == round((70 * GIB - inc[A24] - inc[A8]) / GIB, 3)
    # part of the build: A24 durable on the relay (the attempt failed before A8)
    a24 = _persisted(store, "faa_build_20270101_000001", A24, status="FAILED")
    lfs, there = _on_relay(a24)
    st1 = _states(tmp_path, store, lfs, there)
    assert st1[A24]["state"] == "durable" and st1[A8]["state"] == "absent" and not st1[A24]["unverified_lfs"]
    r1 = Q.relay_plan(_reading(st1, used=24 * GIB, head=66 * GIB))
    assert r1["inits"][A24]["still_to_write_bytes"] == 0 and r1["stages"][0]["adds_bytes"] == inc[A8] + GIB
    assert r1["stages"][0]["headroom_after_gib"] == round((66 * GIB - inc[A8]) / GIB, 3)
    # the whole build: both durable -> nothing subtracted from the reading again, no margin
    a8 = _persisted(store, "faa_build_20270102_000002", A8)
    lfs, there = _on_relay(a24, a8)
    st2 = _states(tmp_path, store, lfs, there)
    r2 = Q.relay_plan(_reading(st2, used=28 * GIB, head=62 * GIB))
    assert r2["stages"][0]["adds_bytes"] == 0 and r2["stages"][1]["headroom_at_start_gib"] == 62.0
    assert r2["stages"][2]["used_gib"] == round((28 * GIB + sum(int(_j(C.STRUCTURES)["arms"][a]["checkpoint_bytes"][
        "final_fp32"]) for a in (A24, A8))) / GIB, 3)
    # an abnormal object: A8's weights on the relay at another hash than its record (or with no record at all)
    bad = dict(lfs)
    k8 = next(k for k in bad if k.startswith(f"durable/stage1_ffn_attention_allocation/{A8}/") and "model" in k)
    bad[k8] = ["f" * 64, 4 * GIB, 1]
    st3 = _states(tmp_path, store, bad, {x for x in there if x[0] != k8} | {(k8, "f" * 64)})
    assert st3[A8]["state"] == "unverified_objects" and k8 in st3[A8]["unverified_lfs"]
    assert st3[A24]["state"] == "durable"
    r3 = Q.relay_plan(_reading(st3, used=28 * GIB, head=62 * GIB))
    held8 = sum(v[1] for k, v in bad.items() if k.startswith(f"durable/stage1_ffn_attention_allocation/{A8}/"))
    assert r3["inits"][A8]["still_to_write_bytes"] == inc[A8] and r3["inits"][A8]["unverified_lfs_bytes"] == held8
    assert r3["stages"][0]["headroom_after_gib"] == round((62 * GIB - inc[A8]) / GIB, 3)   #: never assumed released
    # adoption alone proves nothing: an adopted record whose relay copy is gone is still to be written
    from stages.ffn_attention_allocation import inits as I
    root = _tree(tmp_path)
    (root / I.adopted_path(A24)).parent.mkdir(parents=True, exist_ok=True)
    (root / I.adopted_path(A24)).write_text(json.dumps(a24))
    st4 = _states(tmp_path, tmp_path / "empty_store", {}, set(), root=root)
    assert st4[A24]["state"] == "absent" and st4[A24]["records"][0]["source"] == "adopted"
    assert st4[A24]["records"][0]["legal_record"] and not st4[A24]["records"][0]["on_relay"]
    # a reading taken before the states were recorded counts every arm as still to come
    assert Q.relay_plan({"used_bytes": 1, "headroom_bytes": 100 * GIB, "lfs_paths": {}})["stages"][0]["adds_bytes"] == \
        inc[A24] + inc[A8] + GIB


def test_the_dev_box_and_the_funding_count_only_what_is_still_to_come(tmp_path):
    """The build's evidence bound and its cap leave the remaining need once a complete build is secured on the dev
    box; a partial build leaves its ceiling less what its sessions spent; the original whole-round budget is kept."""
    from stages.ffn_attention_allocation import quote as Q
    q = _j(C.RESULTS / "faa_quote.json")
    b, t = q["build"], q["train"]
    bcap, tcap = b["cap"]["all_in_usd"], t["cap"]["all_in_usd"]
    store = tmp_path / "store"
    dev = {"free_bytes": 50 * GIB}
    relay = {"shortfall_gib": 0}
    ev_b = int(0.5 * GIB)
    none = Q.build_state(store=store)
    assert none == {"attempts": [], "complete": False, "complete_run": None}
    assert Q.dev_box_plan(dev, relay, build=none)["stages"][0]["adds_bytes"] == ev_b
    pos = {"project_remaining_usd": 61.2, "balance_usd": 61.2, "project_cap_usd": 1565.0}
    f0 = Q.funding(pos, b, t, build_done=none, money={})
    assert f0["need_usd"] == f0["whole_round"]["need_usd"] == round(bcap + tcap + 1.0, 4)
    # a failed first attempt that spent $0.40: the build's ceiling less its spend is still to come
    _persisted(store, "faa_build_20270101_000001", A24, status="FAILED")
    part = Q.build_state(store=store)
    assert not part["complete"] and part["attempts"][0]["status"] == "FAILED"
    assert Q.dev_box_plan(dev, relay, build=part)["stages"][0]["adds_bytes"] == ev_b
    money = {"build": {"kind": "faa_build", "ceiling_usd": bcap, "spent_usd": 0.4, "runs": [], "unknown_runs": []},
             "train": {"kind": "faa_train", "ceiling_usd": tcap, "spent_usd": 0.0, "runs": [], "unknown_runs": []}}
    f1 = Q.funding(pos, b, t, build_done=part, money=money)
    assert f1["still_to_spend"]["build_usd"] == round(bcap - 0.4, 4)
    assert f1["need_usd"] == round(bcap - 0.4 + tcap + 1.0, 4) and f1["whole_round"]["need_usd"] == round(bcap + tcap + 1.0, 4)
    # the complete build secured: no build evidence and no build cap in what is still needed
    _persisted(store, "faa_build_20270102_000002", A24)
    _persisted(store, "faa_build_20270102_000002", A8)
    done = Q.build_state(store=store)
    assert done["complete"] and done["complete_run"] == "faa_build_20270102_000002"
    dv = Q.dev_box_plan(dev, relay, build=done)
    assert dv["stages"][0]["adds_bytes"] == 0 and dv["stages"][1]["free_after_gib"] == round(
        (50 * GIB - dv["stages"][1]["adds_bytes"]) / GIB, 3)
    f2 = Q.funding({**pos, "project_remaining_usd": 60.0}, b, t, build_done=done,
                   money={**money, "build": {**money["build"], "spent_usd": 1.2}})
    assert f2["need_usd"] == round(tcap + 1.0, 4) and f2["still_to_spend"]["build_usd"] == 0.0
    assert f2["shortfall_project_cap_usd"] == 0.0 and f2["proposed"]["project_cap_raise_usd"] == 0
    with pytest.raises(C.FAAError, match="reconcile"):
        Q.funding(pos, b, t, build_done=done, money={**money, "build": {**money["build"], "unknown_runs": ["r"]}})


def test_readiness_refuses_the_pair_before_the_build_and_passes_the_build(tmp_path, monkeypatch):
    from stages.ffn_attention_allocation import readiness as R
    root = _prepared(monkeypatch, tmp_path)
    pos = {"account_pods": [], "account_volumes": []}
    dev = {"free_bytes": 40 * 2 ** 30, "free_gib": 40.0}
    assert R.build_ready(None, {"position": pos}, root, dev=dev)["ok"]
    t = R.train_ready(None, {"position": pos}, root, dev=dev, central={"material_incompatibilities": []})
    assert not t["ok"] and any(p.startswith("formal_plans:") for p in t["problems"])
    assert not R.build_ready(None, {"position": {**pos, "account_pods": ["p"]}}, root, dev=dev)["ok"]
    assert not R.build_ready(None, {"position": pos}, root, dev={"free_bytes": 1, "free_gib": 0.0})["ok"]


# ---- the registered analysis (written before any result of the round) ------------------------------------------------

def test_the_analysis_reads_the_registered_pairs_and_one_sealed_set_per_unit_and_mode(tmp_path):
    from stages.ffn_attention_allocation import analysis as AN
    assert AN.pairs() == [(A24, "central"), (A8, "central"), (A24, A8)]
    assert AN.mode_dirs() == {"H-T": "evaluation_thinking", "H-N": "evaluation_non_thinking"}
    unit = C.unit_of(A24)
    gd = tmp_path / "out" / A24 / unit / "evaluation_thinking" / "generations"
    gd.mkdir(parents=True)
    assert AN.find_set(tmp_path / "out", unit, "evaluation_thinking") == gd
    with pytest.raises(AN.AnalysisError, match="one is required"):
        AN.find_set(tmp_path / "out", unit, "evaluation_non_thinking")
    (tmp_path / "copy" / unit / "evaluation_thinking" / "generations").mkdir(parents=True)
    with pytest.raises(AN.AnalysisError, match="2 sets"):
        AN.find_set(tmp_path, unit, "evaluation_thinking")
    (gd / "a.jsonl").write_text(json.dumps({"label": "x_s20260726"}) + "\n")
    assert AN.label_of(gd) == "x_s20260726"
    (gd / "b.jsonl").write_text(json.dumps({"label": "y_s20260726"}) + "\n")
    with pytest.raises(AN.AnalysisError, match="not one"):
        AN.label_of(gd)
    with pytest.raises(AN.AnalysisError, match="evidence for"):
        AN.run({A24: tmp_path}, central={})
