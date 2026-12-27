"""MOI round 1's preparation ($0): the structure from the real model implementation, the recurrent supervision
layout, the plans and their differences, the coefficients' standing, the prep driver's gates on tiny models, the
session wiring per arm, and the refusals that keep an unbuilt init or an unmeasured coefficient out of any formal
training. Nothing here writes a real record: every write goes to ``tmp_path``.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402
from stages.multi_operator_initialization import structure as ST  # noqa: E402

HYBRID = "moi_ffn6912_q24_u22"


@pytest.fixture(scope="module")
def structure():
    return C.read_json(C.STRUCTURE)


@pytest.fixture(scope="module")
def selection():
    return C.read_json(C.SELECTION)


# ---- the structure ------------------------------------------------------------------------------------------------

def test_the_committed_structure_selection_and_config_are_the_derivation():
    """structure.json, selection.json (when the score table is on this machine) and the recurrent config are what the
    rule derives now from the real model classes; the selection is consistent on its own either way."""
    table = C.ffn_scores_path().is_file()
    doc, sel, text = ST.build(with_selection=table)
    assert C.STRUCTURE.read_text() == ST.render(doc)
    assert C.RECURRENT_CONFIG.read_text() == text
    if table:
        assert C.SELECTION.read_text() == ST.render(sel)
    assert ST.selection_problems(C.read_json(C.SELECTION)) == []


def test_three_stage_counts_and_each_steps_deletion_from_the_real_models(structure):
    h = structure["hybrid"]
    s = h["stages"]
    assert (s["teacher"], s["after_width"], s["after_depth"]) == (4_022_468_096, 3_055_156_736, 2_018_301_952)
    assert h["deletions"]["width"] == s["teacher"] - s["after_width"] == 967_311_360
    assert h["deletions"]["depth"] == s["after_width"] - s["after_depth"] == 1_036_854_784
    assert h["versus_comparator"]["comparator_parameters"] == 2_028_862_976
    assert h["versus_comparator"]["difference"] == -10_561_024
    #: each step deletes about 1B (an approximate split, maintainer 2026-12-27), never an exact 1:1
    assert 0.9e9 < h["deletions"]["width"] < 1.1e9 and 0.9e9 < h["deletions"]["depth"] < 1.1e9
    #: the recurrent final counted on the meta device: a shared block once, the tied head once
    cfg = json.loads(C.RECURRENT_CONFIG.read_text())
    m = ST.instantiate_recurrent(cfg)
    assert sum(p.numel() for p in m.parameters()) == s["after_depth"]
    assert cfg["num_hidden_layers"] == 36 and cfg["num_parameter_blocks"] == 22


def test_the_rule_gives_one_configuration_with_at_least_24_query_heads(structure):
    r = structure["rule"]
    assert r["blocks"] == round(r["equal_split_blocks"]) == 22
    assert r["intermediate_size"] % 128 == 0 and r["intermediate_size"] == 6912
    best = min(r["ffn_candidates"], key=lambda c: abs(c["difference_from_comparator"]))
    assert best["intermediate_size"] == r["intermediate_size"]
    assert r["num_attention_heads"] >= C.round_doc()["query_heads"]["minimum"] == 24
    assert f"moi_ffn{r['intermediate_size']}_q{r['num_attention_heads']}_u{r['blocks']}" == HYBRID


def test_the_depth_is_u_fls_uniform_selection_with_the_previous_kept_fill(structure):
    from aadistill.initialization.planning.depth_selection import uniform_endpoint_kept
    from aadistill.initialization.planning.layer_merge import spans_from_kept_blocks
    d = structure["hybrid"]["depth"]
    assert d["kept"] == uniform_endpoint_kept(36, 22)
    assert d["spans"] == [list(s) for s in spans_from_kept_blocks(36, d["kept"])]
    #: logical position p runs the block holding the last kept layer at or before p
    for p, b in enumerate(d["layer_to_block"]):
        assert d["kept"][b] == max(k for k in d["kept"] if k <= p)
    assert d["logical_position_teacher_layer"] == list(range(36))
    #: 16 blocks reproduce U-FL's registered schedule (the same rule, another budget)
    ufl = json.loads((REPO / "configs/stages/stage-1/depth_recurrence/recurrent_config_ufl.json").read_text())
    from aadistill.initialization.adapters.recurrent_depth import schedule_from_spans
    assert schedule_from_spans(spans_from_kept_blocks(36, uniform_endpoint_kept(36, 16)))["layer_to_block"] == \
        ufl["layer_to_block"]


def test_the_width_selection_is_q24s_heads_and_the_operators_rule_on_the_recorded_table(selection):
    a = selection["attention"]
    faa = C.read_json(REPO / C.source()["faa_selection"])["attention"]["arms"]["faa_ffn3200_q24"]["query_heads"]
    assert a["query_heads"] == faa and a["num_attention_heads"] == 24
    hy, q = ST.kept_lists(selection), ST.kept_lists(selection, "q24")
    assert len(hy) == 36 and all(len(k) == 6912 for k in hy) and all(len(k) == 3200 for k in q)
    assert all(set(b) <= set(a_) for a_, b in zip(hy, q))
    if C.ffn_scores_path().is_file():
        t = ST.ffn_scores()
        assert hy == ST.kept_neurons(t, 6912) and q == ST.kept_neurons(t, 3200)
    #: a flipped bit is caught
    bad = copy.deepcopy(selection)
    h = bytearray.fromhex(bad["ffn"]["kept_bitmask_hex"]["5"])
    h[0] ^= 1
    bad["ffn"]["kept_bitmask_hex"]["5"] = h.hex()
    assert ST.selection_problems(bad)


def test_round_2_registers_feasibility_only_at_24_query_heads_or_more(structure):
    r2 = structure["round_2"]
    assert r2["query_heads_considered"] == [24, 32]
    #: width-only at ~1B is not reachable at 36 blocks with >= 24 heads under the existing operators
    assert not r2["width_only"]["24"]["reaches_target"] and not r2["width_only"]["32"]["reaches_target"]
    assert r2["width_only"]["24"]["smallest_legal"]["num_parameters"] == 1_179_516_416
    q = r2["hybrid"]["q24_ffn3200"]
    assert q["intermediate_parameters"] == 2_028_862_976
    assert [x["final_parameters"] for x in q["near_target"]] == [981_146_368, 1_026_699_264]
    assert C.round_doc()["round_2"]["status"].startswith("REGISTERED, NOT PREPARED")


# ---- the recurrent supervision layout ----------------------------------------------------------------------------

def test_the_hybrid_is_supervised_at_36_logical_positions_against_the_teachers_layer_of_each():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from aadistill.training import module_output as MO
    s = ST.instantiate_recurrent(json.loads(C.RECURRENT_CONFIG.read_text()))
    with torch.device("meta"):
        t = Qwen3ForCausalLM(Qwen3Config(**{k: v for k, v in ST.teacher_base().items()
                                            if k not in ("architectures", "model_type", "transformers_version")}))
    cfg = C.read_json(C.DESIGN)["arms"][HYBRID]["module_output"]["config"] | {"weight": 1.0}
    lay = MO.resolve(cfg, s, t)
    sched = json.loads(C.RECURRENT_CONFIG.read_text())["layer_to_block"]
    assert len(lay.terms) == 72 and lay.schedule == tuple(sched)
    assert lay.weights == {"attention": pytest.approx(1 / 72), "ffn": pytest.approx(1 / 72)}
    for p, b in enumerate(sched):
        assert lay.student[p]["attention"] is s.model.layers[b].self_attn.o_proj
        assert lay.teacher[p]["ffn"] is t.model.layers[p].mlp.down_proj


# ---- the plans ----------------------------------------------------------------------------------------------------

def test_every_plan_and_diff_is_the_derivation():
    from stages.multi_operator_initialization import plans as P
    files = P.outputs(formal_hybrid=P.hybrid_formal_path().is_file())
    assert all(p.read_text() == t for p, t in files.items())


def test_the_second_seed_differs_from_seed_1_only_in_the_seed_and_this_rounds_names():
    from stages.multi_operator_initialization import plans as P
    d = C.read_json(C.RESULTS / "moi_plan_diff_seed2.json")
    assert d["ok"] and d["not_allowed"] == [] and set(d["by_category"]) <= {"seed", "run_identity", "design_binding"}
    s2 = C.read_json(P.seed2_path())
    u = s2["units"][0]
    s1 = C.read_json(C.source_path("training_plan"))["units"][0]
    assert u["seed"] == 20260801 and u["config"]["seed"] == 20260801 and u["unit"] == "mos_q24-s20260801"
    assert u["config"]["lineage"]["initialization"] == s1["config"]["lineage"]["initialization"]
    assert u["config"]["lineage"]["initialization"]["model_safetensors_sha256"].startswith("1d37d5f9")
    assert u["config"]["loss"] == s1["config"]["loss"] and u["config"]["loss"]["module_output"]["weight"] == 3.8
    assert s2["coefficient"]["sha256"] == C.read_json(C.SEED2_DESIGN)["training"]["coefficient"]["record_sha256"]
    for k in ("schedule", "batch", "data_dir", "rung", "teacher", "block_len", "trainable_patterns"):
        assert u["config"][k] == s1["config"][k], k
    assert s2["evaluation_protocol"] == C.read_json(C.source_path("training_plan"))["evaluation_protocol"]
    #: its own unit, relay prefix and finals record: nothing of seed 1 is a resume source
    assert s2["relay_prefix_root"] == "durable/stage1_multi_operator_initialization"
    assert d["implementation_difference"]["differing_files"] == ["src/aadistill/training/module_output.py"]


def test_the_hybrids_expected_plan_leaves_the_init_and_the_coefficient_unknown():
    from stages.multi_operator_initialization import plans as P
    e = C.read_json(P.hybrid_expected_path())
    u = e["units"][0]
    assert e["status"].startswith("EXPECTED")
    assert u["config"]["loss"]["module_output"]["weight"] is None
    assert u["config"]["loss"]["module_output"]["layers"] == "logical_position"
    assert u["config"]["lineage"]["initialization"]["model_safetensors_sha256"] is None
    assert u["initialization"]["artifact_digest"] is None and u["initialization"]["relay"] is None
    assert u["initialization"]["execution"]["n_parameter_blocks"] == 22
    assert e["engine_validation"]["mode"] == "run" and e["coefficient"]["status"] == "NOT FROZEN"
    assert "hidden_state" not in u["config"]["loss"]                 #: U-FL's 2.5 hidden MSE is not carried over
    d = C.read_json(C.RESULTS / "moi_plan_diff_hybrid.json")
    assert d["ok"] and d["not_allowed"] == []


def test_no_formal_hybrid_plan_derives_before_the_init_is_built_and_the_coefficient_frozen():
    from stages.depth_merge.plan import PlanError
    from stages.multi_operator_initialization import plans as P
    from stages.multi_operator_initialization import inits as I
    assert not (REPO / I.adopted_path(HYBRID)).is_file() and not C.COEFFICIENT.is_file()
    with pytest.raises((PlanError, FileNotFoundError)):
        P.hybrid_formal()


def test_a_formal_hybrid_plan_may_differ_from_the_expected_one_only_in_the_init_and_the_coefficient():
    from stages.multi_operator_initialization import plans as P
    e = C.read_json(P.hybrid_expected_path())
    f = copy.deepcopy(e)
    f.pop("status")
    f["units"][0]["config"]["loss"]["module_output"]["weight"] = 1.7
    f["units"][0]["config"]["lineage"]["initialization"]["model_safetensors_sha256"] = "ab" * 32
    assert P.formal_problems(f, e) == []
    f["units"][0]["config"]["seed"] = 1
    assert P.formal_problems(f, e)


# ---- the coefficients ---------------------------------------------------------------------------------------------

def test_mos_frozen_3_8_stands_for_the_second_seed_only_through_the_compatibility_record(monkeypatch, tmp_path):
    from stages.multi_operator_initialization import coefficients as K
    from stages.multi_operator_initialization import compat as CO
    assert K.seed2_problems() == []
    #: MOS's own check refuses this tree (the sealed rho applies only to the computation that measured it)
    from stages.module_output_supervision import diagnostic as MG
    assert any("identity" in x for x in MG.coefficient_problems())
    real = C.read_json(C.REPO / C.rel(CO.OUT))
    for mutate in (lambda d: d.update(status="DIFFERENT"),
                   lambda d: d.update(differing_files=[]),
                   lambda d: d["current"]["files_sha256"].update({CO.MODULE: "0" * 64})):
        doc = copy.deepcopy(real)
        mutate(doc)
        fake = tmp_path / "compat.json"
        fake.write_text(json.dumps(doc))
        monkeypatch.setattr(CO, "OUT", fake)
        assert K.seed2_problems(), mutate
    monkeypatch.undo()


def test_the_new_implementation_computes_the_sealed_term_bit_for_bit_on_the_ordinary_path(tmp_path):
    from stages.multi_operator_initialization import compat as CO
    doc = CO.compare(tmp=tmp_path)
    assert doc["status"] == "EQUAL" and doc["differing_files"] == [CO.MODULE]
    assert all(r["outputs_equal"] and r["gradients_equal"] for r in doc["cases"])
    assert {r["case"]["gc"] for r in doc["cases"]} == {True, False}
    assert C.read_json(C.REPO / C.rel(CO.OUT))["cases"] == doc["cases"]


def test_the_hybrids_coefficient_is_not_measured_and_3_8_is_never_its_placeholder():
    from stages.multi_operator_initialization import coefficients as K
    bad = K.problems(C.read_json(C.DESIGN), HYBRID)
    assert bad and "NOT MEASURED" in bad[0]
    assert C.read_json(C.DESIGN)["arms"][HYBRID]["module_output"]["config"]["weight"] is None


def test_the_calibration_rule_is_round_2sig_of_a_quarter_over_the_median_rho(monkeypatch):
    from stages.multi_operator_initialization import calibration as CAL
    rhos = [0.08, 0.05, 0.06, 0.07, 0.09, 0.04, 0.10, 0.065]

    def rows():
        return [{"step": s, "gram": {"whole": {"bb": 1.0, "xx": r * r, "aa": 0.5 * r * r, "ff": 0.5 * r * r,
                                               "bx": 0.1 * r, "x_minus_s": 0.0}}, "seconds": 30.0,
                 "unique_trainable_parameters": 1}
                for s, r in zip((0, 1212, 2425, 3637, 4850, 6063, 7275, 8488), rhos)]
    monkeypatch.setattr(CAL, "verify", lambda store, root=C.REPO: {"ok": True, "problems": [], "files": {},
                                                                    "run_id": "x", "identity": {}, "rows": rows(),
                                                                    "engineering": {"cases": {}}})
    a = CAL.analyze(Path("/nonexistent"))
    med = sorted(rhos)[3] / 2 + sorted(rhos)[4] / 2
    assert a["rule_inputs"]["rho_median"] == pytest.approx(med)
    assert a["coefficient"] == {"status": "COMPUTED", "value": round(0.25 / med, 1 if 0.25 / med >= 1 else 2)}
    monkeypatch.setattr(CAL, "verify", lambda store, root=C.REPO: {"ok": False, "problems": ["no"], "files": {},
                                                                    "run_id": None, "identity": None, "rows": []})
    assert CAL.analyze(Path("/nonexistent"))["coefficient"]["status"] == "NO COEFFICIENT"


# ---- the prep driver's build pieces on tiny models ---------------------------------------------------------------

def _tiny_teacher():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=64, hidden_size=32, num_hidden_layers=6, head_dim=8,
                                        num_attention_heads=8, num_key_value_heads=2, intermediate_size=24,
                                        tie_word_embeddings=True, max_position_embeddings=64)).float()


def test_width_then_depth_keeps_q24s_attention_and_q24s_neurons_bit_for_bit(tmp_path):
    """The build's composition on a tiny teacher: the width mapping (FFN superset, Q24's heads) on every block, then
    the kept blocks verbatim; the gates against a Q24-like child built by the same operators pass, and a changed
    tensor is caught."""
    from safetensors.torch import save_file
    from aadistill.initialization.adapters import QWEN3_ADAPTER as A
    from aadistill.initialization.planning import frozen_mapping as FM
    from stages.multi_operator_initialization import prep_driver as PD
    t = _tiny_teacher()
    heads = {b: (0, 1, 2, 4, 5, 6) for b in range(6)}                 #: 3 of 4 per KV group
    q_ffn = [sorted((b + j) % 24 for j in range(6)) for b in range(6)]
    h_ffn = [sorted(set(q) | {(q[-1] + j) % 24 for j in range(1, 7)}) for q in q_ffn]
    assert all(len(h) == 12 for h in h_ffn)
    root = {"model": "tiny", "revision": "0", "root_teacher_sha256": "0"}
    q24 = FM.materialize(A, t, FM.FrozenMapping(root=root, n_root_blocks=6, kept_blocks=tuple(range(6)),
                                                ffn_neurons={b: tuple(q_ffn[b]) for b in range(6)},
                                                query_heads=heads), blocks="all")[0]
    save_file({k: v.contiguous() for k, v in q24.state_dict().items() if k != "lm_head.weight"},
              str(tmp_path / "model.safetensors"))
    width = FM.materialize(A, t, FM.FrozenMapping(root=root, n_root_blocks=6, kept_blocks=tuple(range(6)),
                                                  ffn_neurons={b: tuple(h_ffn[b]) for b in range(6)},
                                                  query_heads=heads), blocks="all")[0]
    kept = [0, 1, 3, 5]
    child = FM.keep_blocks(A, width, kept)
    sd = {k: v.detach() for k, v in child.state_dict().items()}
    g = PD.q24_gates(sd, tmp_path / "model.safetensors", kept, h_ffn, q_ffn)
    assert all(x["equal"] for x in g.values()), g
    sd["model.layers.2.self_attn.o_proj.weight"] = sd["model.layers.2.self_attn.o_proj.weight"] + 1e-3
    assert not PD.q24_gates(sd, tmp_path / "model.safetensors", kept, h_ffn, q_ffn)["attention_equals_q24"]["equal"]


def test_the_recurrent_package_links_the_weights_under_the_designs_config(tmp_path):
    from stages.multi_operator_initialization import prep_driver as PD
    ck = tmp_path / "init"
    ck.mkdir()
    (ck / "model.safetensors").write_bytes(b"w")
    (ck / "config.json").write_text("{}")
    d = PD.recurrent_dir(ck, tmp_path / "r")
    assert (d / "model.safetensors").is_symlink() and (d / "config.json").read_text() == C.RECURRENT_CONFIG.read_text()


def test_the_prep_contract_runs_at_zero_dollars(tmp_path):
    from stages.multi_operator_initialization import prep_driver as PD
    rc = PD.main(["--run-id", "test", "--out", str(tmp_path / "out"), "--work", str(tmp_path / "w"),
                  "--status", str(tmp_path / "s"), "--check-only"])
    rep = C.read_json(tmp_path / "out/report.json")
    assert rc == 0 and rep["status"] == "CHECK_ONLY" and rep["contract"]["ffn_width"] == 6912


def test_an_init_record_without_its_gates_smoke_or_relay_is_refused():
    from stages.multi_operator_initialization import inits as I
    from stages.multi_operator_initialization import prep_driver as PD
    assert I.record_problems(HYBRID, {"schema": I.SCHEMA, "status": "RUNNING", "arm": HYBRID})
    rec = {"schema": I.SCHEMA, "status": "COMPLETE", "arm": HYBRID, "gates": {}, "relay": {}}
    bad = I.record_problems(HYBRID, rec, smoke=PD._SMOKE_PLACEHOLDER)
    assert any("gate" in b for b in bad) and any("relay" in b for b in bad) and any("smoke" in b for b in bad)


# ---- the session wiring -------------------------------------------------------------------------------------------

def test_each_arm_of_the_pair_trains_under_its_own_design():
    from stages.depth_merge import common as DC
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    v = L.VARIANT
    assert v.pair_kinds["moi_train"] == (HYBRID, "mos_q24")
    assert v.design_for("moi_train", "mos_q24") == C.rel(C.SEED2_DESIGN)
    assert v.design_for("moi_train", HYBRID) is None
    assert S.kind_plan(v, "moi_train", "mos_q24").endswith("training_plan_mos_q24_s20260801.json")
    assert DC.is_recurrent(HYBRID) and DC.is_multi_operator(HYBRID) and not DC.is_multi_operator("mos_q24")
    #: a variant whose kind_designs holds one design keeps binding it for every arm (U-FL seed 2)
    from stages.depth_recurrence import launch as DL
    assert DL.VARIANT.design_for("v3_mse_ufl_train_s20260801", "depth_loop_ufl_mse").endswith(
        "ufl_training_design_s20260801.json")


def test_the_train_driver_takes_the_launcher_from_the_sessions_kind():
    from stages.depth_merge import train_driver as TD
    assert TD.launcher_of("mos_q24", "moi_train")[0].VARIANT.key == "MOI"
    assert TD.launcher_of("mos_q24")[0].VARIANT.key == "MOS"
    assert TD.launcher_of(HYBRID, "moi_train")[0].VARIANT.key == "MOI"


def test_the_hybrids_engine_check_record_lives_with_its_experiment():
    from stages.depth_recurrence import engine_check as EC
    assert EC.record_path(HYBRID) == f"logs/stages/stage-1/multi_operator_initialization/engine_check_{HYBRID}.json"
    assert EC.record_path("depth_loop_ufl_mse") == "logs/stages/stage-1/depth_recurrence/engine_check_depth_loop_ufl_mse.json"


def test_the_pair_is_refused_until_the_init_is_built_the_coefficient_frozen_and_the_formal_plan_derived():
    from stages.multi_operator_initialization import launch as L
    pos = {"account_pods": [], "account_volumes": []}
    dev = {"free_bytes": 100 * 2 ** 30, "free_gib": 100.0}
    r = L.train_ready(None, {"position": pos}, dev=dev)
    assert not r["ok"]
    assert r["checks"]["hybrid_init"] and r["checks"]["hybrid_coefficient"] and r["checks"]["hybrid_formal_plan"]
    assert r["checks"]["seed2_coefficient"] == [] and r["checks"]["derivations"] == []
    p = L.prep_ready(None, {"position": pos}, dev=dev)
    assert p["ok"], p["problems"]


def test_the_prep_proposal_prices_at_the_launchers_own_arithmetic():
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    prop = C.read_json(C.PLANS / "proposal_moi_prep.json")
    k = prop["kinds"]["moi_prep"]
    got = S.launcher_pricing(L.VARIANT, L.Authorization, "moi_prep", None, k["max_price_per_pod_hour"])(
        k["driver_minutes"])
    assert got["all_in"]["all_in_usd"] == k["per_session_hard_cap_usd"] and prop["status"] == "proposed"
    t = C.read_json(C.PLANS / "proposal_moi_train.json")
    assert t["gpu_count_max"] == 2 and t["kinds"]["moi_train"]["max_price_per_pod_hour"] == 2.22
    assert t["project_cumulative_cap_usd"] > C.read_json(
        REPO / "logs/stages/stage-1/module_output_supervision/budget/approvals/mos_train_grant.json")[
        "project_cumulative_cap_usd"]


def test_the_registered_analysis_reads_the_completed_seed_1_sets():
    from stages.multi_operator_initialization import analysis as AN
    d = AN.check()
    assert d["ok"] and d["pairs"] == [[HYBRID, "mos_q24"]]
    rep = C.read_json(C.DESIGN)["analysis"]["repeatability"]
    assert any("pooled" in x for x in rep["never"]) and any("lower" in x for x in rep["never"])
