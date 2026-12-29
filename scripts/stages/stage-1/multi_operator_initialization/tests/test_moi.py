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

HYBRID = "moi_ffn4864_q24_u28"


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
    """The maintainer's 2026-12-28 figures, re-counted on the real model classes."""
    h = structure["hybrid"]
    s = h["stages"]
    assert (s["teacher"], s["after_width"], s["after_depth"]) == (4_022_468_096, 2_488_925_696, 2_022_266_368)
    assert h["deletions"]["width"] == s["teacher"] - s["after_width"] == 1_533_542_400
    assert h["deletions"]["depth"] == s["after_width"] - s["after_depth"] == 466_659_328
    #: the ratio of the two DELETED counts (not layers, not compression factors): about 3.29, never forced to 3
    assert h["deletions"]["ratio_width_to_depth"] == round(1_533_542_400 / 466_659_328, 4) == 3.2862
    assert h["versus_comparator"]["comparator_parameters"] == 2_028_862_976
    assert h["versus_comparator"]["difference"] == -6_596_608
    assert h["versus_comparator"]["relative"] == pytest.approx(-0.00325, abs=1e-5)
    #: the recurrent final counted on the meta device: a shared block once, the tied head once
    cfg = json.loads(C.RECURRENT_CONFIG.read_text())
    m = ST.instantiate_recurrent(cfg)
    assert sum(p.numel() for p in m.parameters()) == s["after_depth"]
    assert cfg["num_hidden_layers"] == 36 and cfg["num_parameter_blocks"] == 28
    assert cfg["intermediate_size"] == 4864 and cfg["num_attention_heads"] == 24


def test_the_configuration_is_the_registered_one_and_is_not_adjusted(structure):
    g = structure["configuration"]
    r = C.round_doc()["configuration"]
    assert (g["num_attention_heads"], g["intermediate_size"], g["blocks"]) == (24, 4864, 28) == (
        r["num_attention_heads"], r["intermediate_size"], r["parameter_blocks"])
    assert g["num_attention_heads"] >= C.round_doc()["query_heads"]["minimum"] == 24
    assert f"moi_ffn{g['intermediate_size']}_q{g['num_attention_heads']}_u{g['blocks']}" == HYBRID
    #: the old 22-block candidate is history, never this round's arm or a control
    sup = C.round_doc()["superseded"]
    assert [x["candidate"] for x in sup] == ["moi_ffn6912_q24_u22"]
    assert C.read_json(C.DESIGN)["design_history"]["superseded"] == sup
    assert "moi_ffn6912_q24_u22" not in C.read_json(C.DESIGN)["arms"]
    #: a structure the operators cannot build is refused
    base = ST.teacher_base()
    for bad in ({"intermediate_size": 4800}, {"num_attention_heads": 20}, {"parameter_blocks": 36},
                {"logical_layers": 28}):
        with pytest.raises(C.MOIError):
            ST.configured_geometry(base, 2_028_862_976, {**r, **bad})


def test_the_depth_is_u_fls_uniform_selection_with_the_previous_kept_fill(structure):
    from aadistill.initialization.planning.depth_selection import uniform_endpoint_kept
    from aadistill.initialization.planning.layer_merge import spans_from_kept_blocks
    d = structure["hybrid"]["depth"]
    assert d["kept"] == uniform_endpoint_kept(36, 28)
    assert d["kept_1based"] == [1, 2, 3, 5, 6, 7, 9, 10, 11, 12, 14, 15, 16, 18, 19, 20, 22, 23, 24, 26, 27, 28, 29, 31,
                                32, 33, 35, 36]
    assert d["deleted_1based"] == [4, 8, 13, 17, 21, 25, 30, 34]
    assert d["spans"] == [list(s) for s in spans_from_kept_blocks(36, d["kept"])]
    #: logical position p runs the block holding the last kept layer at or before p; 28 blocks cover all 36
    for p, b in enumerate(d["layer_to_block"]):
        assert d["kept"][b] == max(k for k in d["kept"] if k <= p)
    assert sorted(set(d["layer_to_block"])) == list(range(28)) and len(d["layer_to_block"]) == 36
    assert d["executions_per_block"].count(2) == 8 and d["executions_per_block"].count(1) == 20
    assert sorted(x for v in d["logical_positions_of_block"].values() for x in v) == list(range(36))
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
    assert len(hy) == 36 and all(len(k) == 4864 for k in hy) and all(len(k) == 3200 for k in q)
    assert all(set(b) <= set(a_) for a_, b in zip(hy, q))
    assert selection["ffn"]["scores"]["sha256"] == C.source()["ffn_scores"]["sha256"]
    assert selection["ffn"]["boundary"]["exact_ties"] == 0
    if C.ffn_scores_path().is_file():
        t = ST.ffn_scores()
        assert hy == ST.kept_neurons(t, 4864) and q == ST.kept_neurons(t, 3200)
    #: a flipped bit is caught
    bad = copy.deepcopy(selection)
    h = bytearray.fromhex(bad["ffn"]["kept_bitmask_hex"]["5"])
    h[0] ^= 1
    bad["ffn"]["kept_bitmask_hex"]["5"] = h.hex()
    assert ST.selection_problems(bad)


def test_round_2_registers_three_candidates_and_three_questions_without_a_head_minimum(structure):
    r2 = C.round_doc()["round_2"]
    assert r2["status"].startswith("REGISTERED, NOT PREPARED")
    assert set(r2["candidates"]) == {"width_only_1b", "hybrid_2to1", "hybrid_3to1"} and len(r2["questions"]) == 3
    assert "round 1" in C.round_doc()["query_heads"]["applies_to"]
    #: the earlier "width-only ~1B is infeasible" read only >= 24 heads: at 8 or 16 heads it is reachable
    w = structure["round_2"]["width_only"]
    assert set(w) == {"8", "16", "24", "32"}
    assert w["8"]["reaches_target"] and w["16"]["reaches_target"]
    assert not w["24"]["reaches_target"] and not w["32"]["reaches_target"]
    assert "hybrid" not in structure["round_2"]                          #: nothing chosen for round 2 here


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
    #: the term and (2026-12-29: the excluded terms' diagnostic logs) the trainer; each certified by its EQUAL record
    assert d["implementation_difference"]["differing_files"] == ["src/aadistill/training/module_output.py",
                                                                 "src/aadistill/training/train.py"]


def test_the_hybrids_expected_plan_leaves_the_init_and_the_coefficient_unknown():
    from stages.multi_operator_initialization import plans as P
    e = C.read_json(P.hybrid_expected_path())
    u = e["units"][0]
    assert e["status"].startswith("EXPECTED")
    assert u["config"]["loss"]["module_output"]["weight"] is None
    assert u["config"]["loss"]["module_output"]["layers"] == "logical_position"
    assert u["config"]["lineage"]["initialization"]["model_safetensors_sha256"] is None
    assert u["initialization"]["artifact_digest"] is None and u["initialization"]["relay"] is None
    assert u["initialization"]["execution"]["n_parameter_blocks"] == 28
    assert e["engine_validation"]["mode"] == "run" and e["coefficient"]["status"] == "NOT FROZEN"
    assert "hidden_state" not in u["config"]["loss"]                 #: U-FL's 2.5 hidden MSE is not carried over
    d = C.read_json(C.RESULTS / "moi_plan_diff_hybrid.json")
    assert d["ok"] and d["not_allowed"] == []


def test_the_formal_plan_derives_only_from_the_adopted_init_and_the_frozen_coefficient():
    """moi_prep_20261228_110428 built the init and measured the coefficient: the formal plan derives from the adopted
    record and the frozen coefficient, differs from the expected plan (kept as committed: an expected derivation is
    refused once the coefficient is frozen) only in the init and the coefficient, and carries the frozen weight."""
    from stages.depth_merge import plan as PL
    from stages.multi_operator_initialization import inits as I
    from stages.multi_operator_initialization import plans as P
    assert (REPO / I.adopted_path(HYBRID)).is_file() and C.COEFFICIENT.is_file()
    with pytest.raises(PL.PlanError, match="derive the formal plan"):
        PL.derive(HYBRID, None, REPO, expected=True)
    f, e = P.hybrid_formal(), C.read_json(P.hybrid_expected_path())
    assert P.formal_problems(f, e) == []
    assert f["units"][0]["config"]["loss"]["module_output"]["weight"] == C.read_json(C.COEFFICIENT)["weight"]
    assert C.read_json(P.hybrid_formal_path()) == f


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
    from stages.multi_operator_initialization import compat_tree as CT
    #: the term swapped into this trainer (this record) and the trainer itself (the cross-tree record): EQUAL only when
    #: every differing file is certified at exactly its bytes
    assert doc["status"] == "EQUAL" and doc["differing_files"] == sorted([CO.MODULE, "src/aadistill/training/train.py"])
    assert doc["certified"]["src/aadistill/training/train.py"].startswith(C.rel(CT.OUT))
    assert all(r["outputs_equal"] and r["gradients_equal"] for r in doc["cases"])
    assert {r["case"]["gc"] for r in doc["cases"]} == {True, False}
    assert C.read_json(C.REPO / C.rel(CO.OUT))["cases"] == doc["cases"]


def test_the_hybrids_coefficient_is_its_own_measurement_by_the_rule_never_3_8():
    """Frozen once from the prep session's eight batches by the registered rule; the design (registered before the
    measurement) still holds no weight; MOS's 3.8 is never the hybrid's."""
    from stages.module_output_supervision import diagnostic as MG
    from stages.multi_operator_initialization import calibration as CAL
    from stages.multi_operator_initialization import coefficients as K
    assert K.problems(C.read_json(C.DESIGN), HYBRID) == [] and CAL.coefficient_problems() == []
    rec = C.read_json(C.COEFFICIENT)
    rho = rec["rule_inputs"]["rho_per_batch"]
    import statistics
    assert len(rho) == 8 and rec["weight"] == MG.round_sig(0.25 / statistics.median(rho))
    assert rec["weight"] != 3.8 and rec["status"] == "FROZEN"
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
    assert rc == 0 and rep["status"] == "CHECK_ONLY" and rep["contract"]["ffn_width"] == 4864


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


def test_the_train_driver_reads_its_artifact_under_the_kinds_study(tmp_path, monkeypatch):
    """moi_train attempt 1 (2026-12-28): the Q24 + MOS arm's driver picked the loader by the ARM (MOS), and MOS's
    loader refused ``moi_train``, so the pair aborted 5 s in. The driver's own `read_authorization` (main's one
    caller) must read a moi_train artifact under MOI for both arms, and an arm's own kind under its own study; only
    the study's loader is stubbed, to record which study read the file."""
    from shared import study_engineering as SE
    from stages.depth_merge import train_driver as TD

    class Read(Exception):
        pass

    seen = []

    def loader(study, path, **kw):
        seen.append(study.key)
        raise Read(study.key)

    monkeypatch.setattr(SE, "load_authorization", loader)
    for kind, arm, want in (("moi_train", "mos_q24", "MOI"), ("moi_train", HYBRID, "MOI"),
                            ("mos_train", "mos_q24", "MOS")):
        p = tmp_path / f"{kind}_{arm}.json"
        p.write_text(json.dumps({"stage_conditions": {"kind": kind}}))
        with pytest.raises(Read, match=want):
            TD.read_authorization(p, arm)
    assert seen == ["MOI", "MOI", "MOS"]
    #: a kind that trains no such arm is refused before any loader reads the file
    p = tmp_path / "wrong.json"
    p.write_text(json.dumps({"stage_conditions": {"kind": "faa_train"}}))
    with pytest.raises(TD.DriverError):
        TD.read_authorization(p, "mos_q24")
    assert seen == ["MOI", "MOI", "MOS"]


def test_the_hybrids_engine_check_record_lives_with_its_experiment():
    from stages.depth_recurrence import engine_check as EC
    assert EC.record_path(HYBRID) == f"logs/stages/stage-1/multi_operator_initialization/engine_check_{HYBRID}.json"
    assert EC.record_path("depth_loop_ufl_mse") == "logs/stages/stage-1/depth_recurrence/engine_check_depth_loop_ufl_mse.json"


def test_the_pairs_checks_stand_once_the_init_coefficient_plan_and_engineering_exist():
    """After the prep: every pre-issue check of the pair stands on the records (an issue still needs the maintainer's
    grant, the cap and the money, which `budget` reads); the prep refuses: nothing is owed."""
    from stages.multi_operator_initialization import launch as L
    pos = {"account_pods": [], "account_volumes": []}
    dev = {"free_bytes": 100 * 2 ** 30, "free_gib": 100.0}
    r = L.train_ready(None, {"position": pos}, dev=dev)
    assert r["ok"], r["problems"]
    p = L.prep_ready(None, {"position": pos}, dev=dev)
    assert not p["ok"] and p["checks"]["owed"] and "nothing is owed" in p["checks"]["owed"][0]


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
    #: the CURRENT project cap (what a raising grant records as the cap it replaces) and the cap the request needs,
    #: apart: the first moi_train grant took the needed cap as the replaced one, and `derive_budget.latest_project_cap`
    #: could not order the day's caps (2026-12-28); whatever grants exist, the newest cap resolves
    mos_cap = C.read_json(REPO / "logs/stages/stage-1/module_output_supervision/budget/approvals/mos_train_grant.json")[
        "project_cumulative_cap_usd"]
    assert t["project_cumulative_cap_usd"] >= mos_cap and t["project_cap_needed_usd"] > mos_cap
    from maintenance.consolidation import derive_budget as DB
    assert DB.latest_project_cap(REPO, None)["cap_usd"] >= t["project_cumulative_cap_usd"]


def test_the_registered_analysis_reads_the_completed_seed_1_sets():
    from stages.multi_operator_initialization import analysis as AN
    d = AN.check()
    assert d["ok"] and d["pairs"] == [[HYBRID, "mos_q24"]]
    rep = C.read_json(C.DESIGN)["analysis"]["repeatability"]
    assert any("pooled" in x for x in rep["never"]) and any("lower" in x for x in rep["never"])


# ---- repairs of the preparation chain (maintainer brief 2026-12-28) ----------------------------------------------

def _engineering_env(tmp_path, fail_at: int | None = None, phase: str = "student"):
    """A run environment shaped like `prep_driver.load_calibration`'s, with fake models: what each case's load sees."""
    from types import SimpleNamespace
    import time
    ids = torch.zeros((1500, 4), dtype=torch.long)
    mask = torch.zeros((1500, 4), dtype=torch.bool)
    seen, n = [], {"s": 0}

    class Tr:
        module_buffers = None

        def __init__(self, cfg, student, blocks, val, teacher=None, device=None):
            seen.append(("trainer", env.student, env.trainer))
            if phase == "trainer" and n["s"] == fail_at:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory (test, trainer)")

        def step_once(self):
            time.sleep(0.002)
            return {"kd_positions": 1, "grad_norm": 1.0, "loss": 1.0}

    def make_student():
        n["s"] += 1
        seen.append(("student", env.student, env.trainer))
        if phase == "student" and n["s"] == fail_at:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (test, student)")
        return object()
    env = SimpleNamespace(train=(ids, mask, mask), student=object(), trainer=object(), teacher=None, rdir=tmp_path,
                          make_student=make_student, make_trainer=Tr)
    return env, seen


def test_the_engineering_steps_release_the_calibration_model_and_record_a_load_failure(tmp_path):
    """Repair 1: no reference to the calibration's student or trainer survives into a case's load (a second student
    beside the first would pollute the peak or fake an out-of-memory error), and a failure while a case loads is that
    case's recorded status with its phase."""
    from stages.multi_operator_initialization import prep_driver as PD
    for phase in ("student", "trainer"):
        env, seen = _engineering_env(tmp_path, fail_at=2, phase=phase)
        res = PD.engineering(env, tmp_path / "w", tmp_path / phase, "cpu", {"i": 1}, "run")
        assert env.student is None and env.trainer is None
        assert seen and all(s is None and t is None for _, s, t in seen)
        assert res["cases"]["module_typical"]["status"] == "OK" and len(res["cases"]["module_typical"]["steps"]) == 6
        w = res["cases"]["module_worst"]
        assert w["status"] == "OUT_OF_MEMORY" and w["phase"] == f"load_{phase}" and w["steps"] == []
        assert any(x.startswith(f"module_worst: OUT_OF_MEMORY at load_{phase}") for x in res["problems"])
        assert C.read_json(tmp_path / phase / "calibration/engineering.json")["cases"]["module_worst"]["phase"] == \
            f"load_{phase}"


def _complete_engineering() -> dict:
    from stages.multi_operator_initialization import prep_driver as PD
    d = PD.mos_diagnostic()["engineering"]
    cases = {n: {"status": "OK", "steps": [{"seconds": 7.5} for _ in range(k)], "peak_allocated_gib": 40.0,
                 "peak_reserved_gib": 42.0} for n, k in PD.engineering_cases().items()}
    return {"schema": PD.ENGINEERING_SCHEMA, "worst_case": copy.deepcopy(d["worst_case"]), "cases": cases}


def test_the_engineering_record_must_hold_every_registered_case_and_its_measured_steps():
    """Repair 4: an OK status alone is not a measurement."""
    from stages.multi_operator_initialization import prep_driver as PD
    assert PD.engineering_cases() == {"module_typical": 6, "module_worst": 3}
    assert PD.engineering_problems(_complete_engineering()) == []
    mutations = {
        "a case missing": lambda e: e["cases"].pop("module_worst"),
        "a short case": lambda e: e["cases"]["module_typical"]["steps"].pop(),
        "a non-finite step": lambda e: e["cases"]["module_worst"]["steps"][0].update(seconds=float("nan")),
        "a zero-time step": lambda e: e["cases"]["module_worst"]["steps"][0].update(seconds=0.0),
        "an OK case with no steps": lambda e: e["cases"]["module_worst"].update(steps=[]),
        "another worst case": lambda e: e["worst_case"].update(block_indices=[0, 1]),
        "no device peak": lambda e: e["cases"]["module_typical"].pop("peak_allocated_gib"),
        "an out-of-memory case": lambda e: e["cases"]["module_worst"].update(status="OUT_OF_MEMORY", phase="step"),
        "an unregistered case": lambda e: e["cases"].update(base_typical={"status": "OK"})}
    for what, m in mutations.items():
        e = _complete_engineering()
        m(e)
        assert PD.engineering_problems(e), what
    assert PD.engineering_problems(None) == ["no engineering record"]


def _prior_attempt(out: Path, run: str) -> None:
    """An earlier prep attempt's secured files at the driver's layout (fakes; the takeover copies, never trusts)."""
    for rel, doc in ((f"{HYBRID}/init_record.json", {"run_id": run, "status": "COMPLETE"}),
                     (f"{HYBRID}/checks/vllm_smoke.json", {"returncode": 0}),
                     ("calibration/records/step_00000.json", {"run_id": run, "step": 0}),
                     ("report.json", {"run_id": run, "status": "COMPLETE", "attempt_chain": []}),
                     ("calibration/engineering.json", {"run_id": run, "cases": {}})):
        C.write_json(out / rel, doc)
    (out / "calibration/engineering").mkdir(parents=True, exist_ok=True)
    (out / "calibration/engineering/module_typical.jsonl").write_text("{}\n")


def _archive(tmp_path, run: str = "moi_prep_A", *, kind: str = "moi_prep", tamper: bool = False,
             evidence: bool = True) -> Path:
    """The launcher's own resume archive (`depth_merge.session.resume_manifest` + TPI1's `resume_archive`, what
    `stage_resume` uploads) of an earlier attempt's ``store/out``."""
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    from stages.teacher_parent_initialization import launch as TL
    scr = tmp_path / f"scr_{run}_{kind}_{tamper}_{evidence}"
    out = scr / "store" / "out"
    out.mkdir(parents=True)
    if evidence:
        _prior_attempt(out, run)
    else:
        C.write_json(out / "unrelated.json", {"x": 1})
    man = S.resume_manifest(L.VARIANT, kind, None, out, run)
    if tamper:
        C.write_json(out / f"{HYBRID}/init_record.json", {"run_id": run, "status": "TAMPERED"})
    return TL.resume_archive(scr, tmp_path / f"resume_{run}_{kind}_{tamper}_{evidence}.tgz", out=out, manifest=man)


def test_the_driver_takes_over_the_launchers_real_archive_without_the_old_attempts_completion(tmp_path):
    """Repair 2: the launcher's .tgz (with its manifest) is taken over through the real entry point; the evidence
    arrives at its paths, the earlier attempt's report, takeover record and engineering are left behind, its run is
    inherited, and the new report never carries the old COMPLETE."""
    from stages.multi_operator_initialization import prep_driver as PD
    tgz = _archive(tmp_path)
    out = tmp_path / "out"
    rc = PD.main(["--run-id", "moi_prep_B", "--out", str(out), "--work", str(tmp_path / "w"),
                  "--status", str(tmp_path / "s"), "--resume", str(tgz), "--check-only"])
    rep = C.read_json(out / "report.json")
    assert rc == 0 and rep["status"] == "CHECK_ONLY" and rep["run_id"] == "moi_prep_B"
    assert rep["attempt_chain"] == ["moi_prep_A"] and rep["resumed_from"]["archive_sha256"] == C.sha256_file(tgz)
    assert (out / HYBRID / "init_record.json").is_file() and (out / "calibration/records/step_00000.json").is_file()
    assert not (out / "calibration/engineering.json").exists()
    assert not (out / "calibration/engineering/module_typical.jsonl").exists()
    r = C.read_json(out / "restored.json")
    assert r["run_id"] == "moi_prep_B" and r["source_runs"] == ["moi_prep_A"] and r["problems"] == []
    assert set(r["left_behind"]) == {"report.json", "calibration/engineering.json",
                                     "calibration/engineering/module_typical.jsonl"}
    #: a directory source (the earlier session's directory) is taken over the same way
    scr = next(tmp_path.glob("scr_moi_prep_A_*"))
    got = PD.take_over(scr, tmp_path / "out_dir", "moi_prep_C")
    assert got["source_runs"] == ["moi_prep_A"] and got["reusable"]
    #: a second takeover of the attempt that took over inherits the whole chain from its takeover record
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    from stages.teacher_parent_initialization import launch as TL
    scr2 = tmp_path / "scr_b"
    (scr2 / "store").mkdir(parents=True)
    import shutil
    shutil.copytree(out, scr2 / "store" / "out")
    tgz2 = TL.resume_archive(scr2, tmp_path / "resume_B.tgz", out=scr2 / "store" / "out",
                             manifest=S.resume_manifest(L.VARIANT, "moi_prep", None, scr2 / "store" / "out",
                                                        "moi_prep_B"))
    got2 = PD.take_over(tgz2, tmp_path / "out_c", "moi_prep_C")
    assert got2["source_runs"] == ["moi_prep_B", "moi_prep_A"]


def test_a_missing_corrupt_foreign_tampered_or_empty_resume_source_is_refused(tmp_path):
    """Repair 2: never a silent fresh run."""
    from stages.multi_operator_initialization import prep_driver as PD
    bad_gz = tmp_path / "corrupt.tgz"
    bad_gz.write_bytes(b"not a tar at all")
    good = _archive(tmp_path, "moi_prep_T")
    trunc = tmp_path / "truncated.tgz"
    trunc.write_bytes(good.read_bytes()[: len(good.read_bytes()) // 2])
    cases = {"missing": tmp_path / "nowhere.tgz", "not an archive": bad_gz, "truncated": trunc,
             "another kind's archive": _archive(tmp_path, "mos_x", kind="mos_diag"),
             "a file that is not its manifest's": _archive(tmp_path, "moi_prep_X", tamper=True),
             "no evidence of this driver": _archive(tmp_path, "moi_prep_E", evidence=False)}
    for what, src in cases.items():
        out = tmp_path / f"o_{abs(hash(what))}"
        rc = PD.main(["--run-id", "moi_prep_N", "--out", str(out), "--work", str(tmp_path / "w"),
                      "--status", str(tmp_path / "s"), "--resume", str(src), "--check-only"])
        rep = C.read_json(out / "report.json")
        assert rc == 3 and rep["status"] == "STOPPED" and "contract" not in rep, what


def test_the_admission_and_the_driver_gate_read_one_host_plan(monkeypatch, tmp_path):
    """Repair 3: the container the runner admits before setup is setup's measured footprint plus the gate's own need;
    a container exactly at that threshold passes the gate after setup, one byte less does not; the cgroup decides,
    never the host's MemAvailable."""
    from stages.module_output_supervision import numerics_resources as NR
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import prep_driver as PD
    plan = PD.resource_plan()
    v = {k: x["value"] for k, x in plan["inputs"].items()}
    assert plan["host_need_bytes"] == max(plan["host_stage_totals_bytes"].values()) + v["margin_bytes"]
    assert plan["container_min_bytes"] == v["setup_gate_usage_bytes"] + plan["host_need_bytes"]
    assert plan["host_peak_stage"] == "calibration_passes"
    assert all(x["source"].split(":")[0].split()[0] in ("MEASURED", "DERIVED", "ASSUMED", "REUSED")
               for x in plan["inputs"].values())
    assert not {"host_memory_gib", "admission_min_memory_gb", "container_disk_free_gb"} & set(C.round_doc()["prep"])
    got = {}
    monkeypatch.setattr(NR, "container_admission",
                        lambda d, *, scr, min_bytes, provider=None: (got.update(min=min_bytes), (True, "ok"))[1])
    assert L.prep_admission("sha256:x", scr=tmp_path)[0] and got["min"] == plan["container_min_bytes"]
    used = v["setup_gate_usage_bytes"]
    for limit, ok in ((plan["container_min_bytes"], True), (plan["container_min_bytes"] - 1, False)):
        monkeypatch.setattr(NR, "container_memory", lambda limit=limit: {
            "problems": [], "cgroup": "v2", "limit_bytes": limit, "current_bytes": used, "headroom_bytes": limit - used,
            "host_mem_available_bytes": 10 ** 15})
        monkeypatch.setattr(NR, "disk_state", lambda w: {"problems": [], "total_bytes": 10 ** 11,
                                                         "free_bytes": plan["disk"]["need_free_bytes"]})
        if ok:
            assert PD.host(tmp_path)["need"]["host_bytes"] == plan["host_need_bytes"]
        else:
            with pytest.raises(PD.Stop):
                PD.host(tmp_path)
    assert L.resources_problems() == []


def test_container_disk_is_counted_in_bytes_from_the_object_records():
    """Repair 6: one unit throughout; the Q24 init is its record's 4,057,773,410 bytes (it once entered as 4.06
    bytes); setup is the MEASURED footprint after setup (55,778,963,456: total less free at MOS numerics' gate), which
    holds the teacher's weights -- the teacher is never added beside it."""
    from stages.multi_operator_initialization import prep_driver as PD
    from stages.multi_operator_initialization import quote as Q
    x = Q.disk_inputs()
    assert x["q24_init"]["bytes"] == 4_057_773_410 and x["teacher_inside_setup"]["bytes"] == 8_044_982_000
    sd = PD.setup_disk_measured()
    assert {"record": PD.SETUP_DISK_RECORDS[0].split(" :: ")[0], "used_bytes": 107_374_182_400 - 51_595_218_944} in \
        sd["readings"]
    assert x["setup"]["bytes"] == sd["value"] == max(r["used_bytes"] for r in sd["readings"])
    assert x["setup"]["source"].startswith("MEASURED")
    assert "teacher" not in x
    v = {k: y["bytes"] for k, y in x.items()}
    cd = Q.container_disk({})
    assert cd["pair"]["peak_bytes"] == v["setup"] + sum(
        v[f"{a}_init"] + 2 * v[f"{a}_save_point"] + 2 * v[f"{a}_final"] + v["evaluation_working_set"]
        for a in ("hybrid", "q24"))
    plan = PD.resource_plan()["disk"]
    assert cd["prep"]["peak_bytes"] == plan["quota_need_bytes"] and plan["peak_bytes"] > v["hybrid_init"] * 2
    assert PD.resource_plan()["inputs"]["setup_disk_bytes"]["value"] == v["setup"]
    assert all(c["fits"] for c in (cd["pair"], cd["prep"], *cd["one_arm"].values()))


def test_the_prep_is_priced_for_what_is_still_owed(tmp_path):
    """Repair 5: an adopted or completed prep owes no GPU time; a durable init a session persisted but nobody adopted
    is never rebuilt or re-uploaded and its bytes are already in the live usage."""
    from stages.multi_operator_initialization import quote as Q
    base = Q.prep_state()
    assert base["owed"] == "nothing" and base["adopted"] and base["frozen"]     #: after moi_prep_20261228_110428
    assert any(x["status"] == "COMPLETE" for x in base["sessions"])
    full = Q.prep_terms(1.11, state={**base, "owed": "everything"})
    meas = Q.prep_terms(1.11, state={**base, "owed": "measurement"})
    assert set(Q.BUILD_PARTS) <= set(full["parts_minutes_expected"])
    assert not set(Q.BUILD_PARTS) & set(meas["parts_minutes_expected"])
    assert "fetch_durable_init" in meas["parts_minutes_expected"]
    assert meas["cap"]["all_in_usd"] < full["cap"]["all_in_usd"]
    for owed in ("analysis", "nothing"):
        done = Q.prep_terms(1.11, state={**base, "owed": owed})
        assert done["cap"]["all_in_usd"] == 0.0
        assert Q.funding({"prep": done, "train": {"cap": {"all_in_usd": 10.0}, "expected_usd": 1.0}}, None)[
            "prep_need_usd"] == 0.0
    rec = {"relay": {"init": {"bytes": {"init/model.safetensors": 4_044_000_000, "init/config.json": 1_500}},
                     "mapping": {"bytes": {"mapping/mapping.json": 1_000_000}}}}
    rp = tmp_path / "init_record.json"
    rp.write_text(json.dumps(rec))
    st = {**base, "owed": "measurement", "persisted_inits": [{"record": str(rp), "legal_but_for_the_smoke_check": True}]}
    #: on the relay only when the LIVE listing shows every file at its identity; never from the record alone
    assert not Q.init_bytes(state=st)["on_relay"]
    assert Q.init_bytes(state=st)["records"][0]["presence"]["status"] == "UNVERIFIED"
    fresh = Q.relay_need(state={**base, "persisted_inits": [], "adopted_problems": ["none here"]}, tree={})
    assert fresh["prep_bytes"] == Q.init_bytes(state={**base, "persisted_inits": [], "adopted_problems": ["none here"]})["bytes"] > 0
    assert fresh["prep_admission_bytes"] > fresh["prep_bytes"]          #: the prep's margin, before its upload only


def test_relay_room_is_counted_by_unique_lfs_object_and_stray_objects_at_their_size():
    """Repair 5 / storage: an object a staying path still references frees nothing; one object at two removed paths
    frees once; a non-LFS file is not LFS quota; an unowned object under the round's root is listed at its size."""
    from stages.multi_operator_initialization import quote as Q
    tree = {"a/x/model.safetensors": {"oid": "o1", "size": 100}, "a/x/config.json": {"oid": None, "size": 2},
            "a/y/model.safetensors": {"oid": "o2", "size": 50}, "b/z/model.safetensors": {"oid": "o2", "size": 50},
            "a/w/model.safetensors": {"oid": "o3", "size": 30}, "a/v/model.safetensors": {"oid": "o3", "size": 30},
            "durable/stage1_multi_operator_initialization/x/partial.bin": {"oid": "o9", "size": 7}}
    r = Q.release_of(tree, ["a"])
    assert r["freed_bytes"] == 130 and r["listed_bytes"] == 212 and r["non_lfs_bytes"] == 2
    assert r["shared_objects_kept"] == {"o2": ["b/z/model.safetensors"]}
    assert Q.release_of(tree, ["a", "b"])["freed_bytes"] == 180
    ro = Q.round_objects(tree, state={"persisted_inits": []})
    assert ro["unowned"] == {"durable/stage1_multi_operator_initialization/x/partial.bin": 7} and ro["unowned_bytes"] == 7


def test_the_issue_and_closeout_checks_refuse_at_their_own_gates(tmp_path):
    """Repair 7: the real issue checks and the session's real closeout entry on the current state: the prep kind is
    issuable; the pair refuses exactly at the init, the coefficient, the formal plan and the engineering; a prep
    closeout on evidence that lacks its parts is INCOMPLETE, never COMPLETE."""
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    pos = {"account_pods": [], "account_volumes": []}
    dev = {"free_bytes": 100 * 2 ** 30, "free_gib": 100.0}
    assert {k for k, v in L.prep_ready(None, {"position": pos}, dev=dev)["checks"].items() if v} == {"owed"}
    assert L.train_ready(None, {"position": pos}, dev=dev)["ok"]
    busy = L.train_ready(None, {"position": {"account_pods": ["p"], "account_volumes": []}}, dev=dev)
    assert {k for k, v in busy["checks"].items() if v} == {"account"}
    scr = tmp_path / "scr"
    out = scr / "store" / "out"
    out.mkdir(parents=True)
    C.write_json(out / "report.json", {"run_id": "moi_prep_Z", "status": "COMPLETE", "identity": {"x": 1}})
    C.write_json(out / "calibration/engineering.json", {"identity": {"x": 1}, "cases": {
        "module_typical": {"status": "OK", "steps": []}}})
    got = S.completion(L.VARIANT, "moi_prep", None, "moi_prep_Z", scr, root=tmp_path)
    assert got["status"] == "INCOMPLETE"
    assert {"init", "engineering"} <= set(got["unfinished"]) and any(k.startswith("batch:") for k in got["unfinished"])
    doc = C.read_json(tmp_path / got["record"])
    assert doc["kind"] == "moi_prep" and doc["status"] == "INCOMPLETE"


def _archive_of(tmp_path, out: Path, run: str, name: str, *, after=None) -> Path:
    """``out`` archived the launcher's way under source run ``run``; ``after(out)`` runs between the manifest and the
    archive (a change the manifest does not know)."""
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    from stages.teacher_parent_initialization import launch as TL
    man = S.resume_manifest(L.VARIANT, "moi_prep", None, out, run)
    if after is not None:
        after(out)
    return TL.resume_archive(out.parent.parent, tmp_path / f"{name}.tgz", out=out, manifest=man)


def _secured(tmp_path, name: str) -> Path:
    out = tmp_path / name / "store" / "out"
    out.mkdir(parents=True)
    return out


def test_a_takeover_record_of_another_run_than_the_manifests_source_is_refused(tmp_path):
    """The manifest names B, the takeover record (its bytes the manifest's) is run C's: refused before any run is
    admitted, and none of the source's files stays."""
    from stages.multi_operator_initialization import prep_driver as PD
    out = _secured(tmp_path, "b")
    _prior_attempt(out, "moi_prep_A")
    (out / "report.json").unlink()
    C.write_json(out / "restored.json", {"schema": PD.RESTORED_SCHEMA, "run_id": "moi_prep_C",
                                         "source_runs": ["moi_prep_A"], "problems": []})
    tgz = _archive_of(tmp_path, out, "moi_prep_B", "b_with_c_record")
    dest = tmp_path / "taken"
    with pytest.raises(PD.Stop, match="restored.json is run 'moi_prep_C''s"):
        PD.take_over(tgz, dest, "moi_prep_D")
    rec = C.read_json(dest / "restored.json")
    assert rec["problems"] and rec["source_runs"] == [] and rec["run_id"] == "moi_prep_D"
    assert sorted(q.name for q in dest.rglob("*") if q.is_file()) == ["restored.json"]


def test_a_report_changed_after_the_manifest_is_refused(tmp_path):
    """report.json's attempt_chain extended after the manifest (its sha256 not updated): refused -- the chain is never
    widened from bytes the manifest does not vouch for."""
    from stages.multi_operator_initialization import prep_driver as PD
    out = _secured(tmp_path, "a")
    _prior_attempt(out, "moi_prep_A")

    def widen(o):
        r = C.read_json(o / "report.json")
        r["attempt_chain"] = ["moi_prep_FOREIGN"]
        C.write_json(o / "report.json", r)
    tgz = _archive_of(tmp_path, out, "moi_prep_A", "a_widened", after=widen)
    with pytest.raises(PD.Stop, match="report.json"):
        PD.take_over(tgz, tmp_path / "taken", "moi_prep_B")
    #: the same report widened BEFORE the manifest (its bytes vouched for) still names another run's chain than the
    #: source's own takeover record would: a report alone is the source's, so it stands only as the source run's
    out2 = _secured(tmp_path, "a2")
    _prior_attempt(out2, "moi_prep_X")
    tgz2 = _archive_of(tmp_path, out2, "moi_prep_A", "a_other_run")
    with pytest.raises(PD.Stop, match="report.json is run 'moi_prep_X''s"):
        PD.take_over(tgz2, tmp_path / "taken2", "moi_prep_B")


def test_a_lawful_a_b_c_chain_passes_also_without_the_middle_attempts_report(tmp_path):
    """A -> B -> C through the real entry point: B took A over (its takeover record) and either wrote its report or
    died before it; C inherits [B, A] both ways, and neither the old reports nor the old engineering arrive as C's
    completion evidence."""
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import prep_driver as PD
    a = _secured(tmp_path, "a")
    _prior_attempt(a, "moi_prep_A")
    tgz_a = _archive_of(tmp_path, a, "moi_prep_A", "a")
    for with_report in (True, False):
        b = _secured(tmp_path, f"b_{with_report}")
        rc = PD.main(["--run-id", "moi_prep_B", "--out", str(b), "--work", str(tmp_path / "w"),
                      "--status", str(tmp_path / "s"), "--resume", str(tgz_a), "--check-only"])
        assert rc == 0 and C.read_json(b / "restored.json")["source_runs"] == ["moi_prep_A"]
        C.write_json(b / "calibration/engineering.json", {"run_id": "moi_prep_B", "cases": {}})
        if not with_report:
            (b / "report.json").unlink()
        tgz_b = _archive_of(tmp_path, b, "moi_prep_B", f"b_{with_report}")
        c = tmp_path / f"c_{with_report}"
        rc = PD.main(["--run-id", "moi_prep_C", "--out", str(c), "--work", str(tmp_path / "w"),
                      "--status", str(tmp_path / "s"), "--resume", str(tgz_b), "--check-only"])
        rep = C.read_json(c / "report.json")
        assert rc == 0 and rep["attempt_chain"] == ["moi_prep_B", "moi_prep_A"], with_report
        assert rep["status"] == "CHECK_ONLY" and rep["run_id"] == "moi_prep_C"
        assert not (c / "calibration/engineering.json").exists()
        assert (c / HYBRID / "init_record.json").is_file()
        assert L.prep_completion(c)["report"].startswith("the driver's report is 'CHECK_ONLY'")


def test_an_init_counts_as_on_the_relay_only_when_the_live_listing_shows_it(tmp_path):
    """Quote correction 3: a legal durable record counts as written only when every file it binds is in the live
    listing at its identity (weights by LFS sha256, the rest by size); missing, other or unread -> reported, counted
    as a write still to come."""
    from stages.multi_operator_initialization import quote as Q
    w = "ab" * 32
    rec = {"relay": {"init": {"prefix": "p/init", "files_sha256": {"init/model.safetensors": w, "init/config.json": "c"},
                              "bytes": {"init/model.safetensors": 4_044_000_000, "init/config.json": 1_500}},
                     "mapping": {"prefix": "p/init", "files_sha256": {"mapping/mapping.json": "m"},
                                 "bytes": {"mapping/mapping.json": 1_000_000}}}}
    rp = tmp_path / "init_record.json"
    rp.write_text(json.dumps(rec))
    good = {"p/init/init/model.safetensors": {"oid": w, "size": 4_044_000_000},
            "p/init/init/config.json": {"oid": None, "size": 1_500},
            "p/init/mapping/mapping.json": {"oid": None, "size": 1_000_000}}
    assert Q.presence(rec, good)["status"] == "PRESENT"
    assert Q.presence(rec, {k: v for k, v in good.items() if "mapping" not in k})["status"] == "MISSING"
    assert Q.presence(rec, {**good, "p/init/init/model.safetensors": {"oid": "cd" * 32, "size": 1}})["status"] == \
        "MISMATCH"
    assert Q.presence(rec, None)["status"] == "UNVERIFIED"
    st = {**Q.prep_state(), "owed": "measurement",
          "persisted_inits": [{"record": str(rp), "legal_but_for_the_smoke_check": True}]}
    on = Q.relay_need(state=st, tree=good)
    assert on["init"]["on_relay"] and on["init"]["bytes"] == 4_045_001_500 and on["prep_bytes"] == 0
    for tree in (None, {k: v for k, v in good.items() if "mapping" not in k}):
        off = Q.relay_need(state=st, tree=tree)
        assert not off["init"]["on_relay"] and off["prep_bytes"] > 0 and off["init"]["records"]


def test_written_evidence_is_never_deducted_from_the_dev_box_again():
    """Quote correction 1: a prep that is complete or analyzed owes no further dev-box write (its evidence is in the
    live free space); one not run or not complete owes a session's bound; the pair owes its bound."""
    from stages.multi_operator_initialization import quote as Q
    base = Q.prep_state()
    for owed, prep_left in (("everything", 0.5), ("measurement", 0.5), ("analysis", 0.0), ("nothing", 0.0)):
        w = Q.dev_box_writes(state={**base, "owed": owed})
        assert w["moi_prep"]["still_to_write_bytes"] == int(prep_left * 2 ** 30), owed
        assert w["moi_train"]["still_to_write_bytes"] == int(1.5 * 2 ** 30)
        assert w["moi_prep"]["written_bytes"] >= 0


def test_the_driver_registers_the_adapters_in_a_fresh_process(tmp_path):
    """moi_prep_20261228_094253 died at the teacher's load: a fresh process's adapter registry is empty and the driver
    never filled it (the suite's own imports had, which hid it). In a new interpreter: empty before, resolvable when the
    run starts."""
    import subprocess
    code = f"""
import sys
for p in ("src", "scripts", "scripts/stages/stage-1", "scripts/stages/stage-0/calibration_volume"):
    sys.path.insert(0, p)
from aadistill.initialization.specs.arch import get_adapter
from stages.multi_operator_initialization import prep_driver as PD
try:
    get_adapter("qwen3"); print("PRE-REGISTERED")
except KeyError:
    print("EMPTY")
seen = {{}}
def fake_run(*a, **k):
    seen["family"] = get_adapter("qwen3").family
PD.contract = lambda root=PD.C.REPO: {{"stub": True}}
PD.run = fake_run
rc = PD.main(["--run-id", "t", "--out", "{tmp_path}/o", "--work", "{tmp_path}/w", "--status", "{tmp_path}/s"])
print("RC", rc, seen.get("family"))
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=600)
    lines = [x for x in r.stdout.splitlines() if not x.startswith("MARKER:")]
    assert " ".join(lines).split() == ["EMPTY", "RC", "0", "qwen3"], r.stdout + r.stderr[-2000:]


def test_the_build_runs_end_to_end_as_the_session_runs_it_on_a_tiny_world(tmp_path, monkeypatch):
    """`prep_driver.build` -> `persist`, the driver's own code end to end (both paid failures were glue: an empty
    registry, a lookup in another study's design), on a tiny world in the records' own formats: a 6-layer teacher,
    3 of 4 heads per KV group, FFN 12 of 24 (Q24's 6 inside), blocks [0, 1, 3, 5] on 6 logical positions. Only the
    teacher's source and the relay are stand-ins; the Q24 file is built from the same teacher by Q24's selection."""
    import hashlib
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from aadistill.initialization.adapters import QWEN3_ADAPTER as A, register_builtin_adapters
    from aadistill.initialization.adapters.recurrent_depth import recurrent_config_from, schedule_from_spans
    from aadistill.initialization.planning import frozen_mapping as FM
    from aadistill.initialization.planning.layer_merge import spans_from_kept_blocks
    from stages.multi_operator_initialization import inits as I
    from stages.multi_operator_initialization import prep_driver as PD
    from stages.teacher_modes import full_search as FS
    from stages.teacher_parent_initialization import init_driver as TI
    from stages.teacher_parent_initialization import relay as R
    register_builtin_adapters()
    tcfg = dict(vocab_size=128, hidden_size=32, num_hidden_layers=6, head_dim=8, num_attention_heads=8,
                num_key_value_heads=2, intermediate_size=24, tie_word_embeddings=True, max_position_embeddings=128)
    torch.manual_seed(0)
    teacher = Qwen3ForCausalLM(Qwen3Config(**tcfg)).to(torch.bfloat16).eval()
    heads = {b: (0, 1, 2, 4, 5, 6) for b in range(6)}
    q24 = [sorted((b + j) % 24 for j in range(6)) for b in range(6)]
    hy = [sorted(set(q) | {(q[-1] + j) % 24 for j in range(1, 7)}) for q in q24]
    kept = [0, 1, 3, 5]
    sch = schedule_from_spans(spans_from_kept_blocks(6, kept))
    d = PD.design()
    root = {"model": d["teacher"]["model"], "revision": d["teacher"]["revision"],
            "root_teacher_sha256": d["teacher"]["root_teacher_sha256"]}

    def count(**over):
        return sum(p.numel() for p in Qwen3ForCausalLM(Qwen3Config(**{**tcfg, **over})).parameters())
    mid = count(num_attention_heads=6, intermediate_size=12)
    fin = count(num_attention_heads=6, intermediate_size=12, num_hidden_layers=4)
    w = tmp_path / "world"
    w.mkdir()
    sha = lambda x: hashlib.sha256(x.encode()).hexdigest()                     # noqa: E731
    sel = {"n_root_blocks": 6,
           "attention": {"query_heads": {str(b): list(v) for b, v in heads.items()}},
           "ffn": {"teacher_intermediate_size": 24, "intermediate_size": 12,
                   "kept_bitmask_hex": {str(b): ST.bitmask_hex(k, 24) for b, k in enumerate(hy)},
                   "kept_sha256": {str(b): sha(json.dumps(k)) for b, k in enumerate(hy)},
                   "kept_sha256_all": sha(json.dumps(hy)),
                   "q24": {"intermediate_size": 6, "kept_bitmask_hex": {str(b): ST.bitmask_hex(k, 24)
                                                                         for b, k in enumerate(q24)},
                           "kept_sha256_all": sha(json.dumps(q24))}},
           "depth": {"kept": kept}}
    sel["attention"]["query_heads_sha256"] = sha(json.dumps(sel["attention"]["query_heads"], sort_keys=True))
    base_child = {**Qwen3Config(**{**tcfg, "num_attention_heads": 6, "intermediate_size": 12,
                                   "num_hidden_layers": 4}).to_dict()}
    rc = json.dumps(recurrent_config_from(base_child, sch["layer_to_block"]), indent=2, sort_keys=True) + "\n"
    (w / "recurrent.json").write_text(rc)
    geo = {"head_dim": 8, "hidden_size": 32, "intermediate_size": 12, "num_attention_heads": 6, "num_hidden_layers": 6,
           "num_key_value_heads": 2, "num_parameter_blocks": 4, "tie_word_embeddings": True, "vocab_size": 128}
    structure = {"hybrid": {"intermediate": {"num_parameters": mid}, "final": {"geometry": geo, "num_parameters": fin},
                            "depth": {"kept": kept, "layer_to_block": sch["layer_to_block"],
                                      "root_layer_of_layer": sch["root_layer_of_layer"], "n_logical_layers": 6,
                                      "n_parameter_blocks": 4}}}
    arm = C.hybrid_arm()
    design = {**{k: d[k] for k in ("teacher", "evaluation")},
              "arms": {arm: {"module_output": d["arms"][arm]["module_output"],
                             "execution": {"layer_to_block": sch["layer_to_block"],
                                           "recurrent_config": {"path": str(w / "recurrent.json"),
                                                                "sha256": C.sha256_file(w / "recurrent.json")}}}}}
    for name, doc in (("selection.json", sel), ("structure.json", structure), ("design.json", design)):
        (w / name).write_text(json.dumps(doc))
    for attr, name in (("SELECTION", "selection.json"), ("STRUCTURE", "structure.json"), ("DESIGN", "design.json"),
                       ("RECURRENT_CONFIG", "recurrent.json")):
        monkeypatch.setattr(C, attr, w / name)
    qm = FM.FrozenMapping(root=root, n_root_blocks=6, kept_blocks=tuple(range(6)),
                          ffn_neurons={b: tuple(q24[b]) for b in range(6)}, query_heads=heads)
    TI._save(A, FM.materialize(A, teacher, qm, blocks="all", non_depth=True, seed=0)[0], tmp_path / "q24")
    rid = {"verified": [], "root_teacher_id": d["teacher"]["root_teacher_id"],
           "root_teacher_sha256": d["teacher"]["root_teacher_sha256"]}
    monkeypatch.setattr(FS, "load_root", lambda device: (teacher, rid))

    def put(op, payload, timeout_s=None):
        assert op == "put"
        return {"relay": "stand-in", "prefix": payload["prefix"], "verified": True,
                "files_sha256": {k: C.sha256_file(Path(v)) for k, v in payload["files"].items()},
                "bytes": {k: Path(v).stat().st_size for k, v in payload["files"].items()}}
    monkeypatch.setattr(R, "run_online", put)
    marks = []
    rec = PD.build(tmp_path / "out", tmp_path / "work", "cpu", "tiny_run", type("S", (), {
        "mark": lambda self, x: marks.append(x)})(), tmp_path / "q24")
    assert marks[:3] == ["TEACHER_LOADED", "GATES_PASSED", "INIT_BUILT"] and "INIT_RECORD_WRITTEN" in marks
    assert all(g["equal"] for g in rec["gates"].values()), rec["gates"]
    assert rec["reload"]["recurrent_forward_finite"] and rec["reload"]["parameters_once"]
    assert rec["reload"]["module_output_layout"]["terms"] == 12 and rec["reload"]["logical_layers"] == 6
    assert rec["checkpoint"]["num_parameters"] == fin and rec["intermediate"]["num_parameters"] == mid
    assert rec["mapping"]["files"] == ["mapping.json"] and rec["mapping"]["width_projection"] is False
    assert [b for b in I.record_problems(arm, rec, smoke=PD._SMOKE_PLACEHOLDER) if "smoke" not in b] == []
    assert C.read_json(tmp_path / "out" / arm / "init_record.json") == rec


def test_adoption_carries_the_smoke_record_and_refuses_without_it(tmp_path):
    """The driver writes the init record before the smoke check and the smoke record beside it; adoption reads both
    from the evidence and the adopted record carries the smoke (later readers -- the formal plan, the pair's issue --
    check it there). Without the smoke record nothing is adopted. Runs in a copy of the records the check reads."""
    import shutil
    from stages.multi_operator_initialization import inits as I
    root = tmp_path / "repo"
    for rel in (C.rel(C.DESIGN), C.rel(C.STRUCTURE), C.rel(C.SELECTION), C.rel(C.ROUND), C.rel(C.RECURRENT_CONFIG)):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, root / rel)
    run = "moi_prep_20261228_110428"
    src = REPO / "logs/stages/stage-1/multi_operator_initialization/runs" / run / "evidence"
    if not (src / HYBRID / "init_record.json").is_file():
        pytest.skip("the successful prep session's evidence is not in this tree")
    ev = tmp_path / "ev"
    shutil.copytree(src, ev)
    got = I.adopt(run, ev, root)
    doc = C.read_json(root / I.adopted_path(HYBRID))
    assert got["model_safetensors_sha256"] == doc["checkpoint"]["files_sha256"]["model.safetensors"]
    assert doc["vllm_smoke"]["returncode"] == 0 and I.record_problems(HYBRID, doc, root) == []
    assert doc["adopted"]["vllm_smoke_sha256"] == C.sha256_file(ev / HYBRID / "checks/vllm_smoke.json")
    assert I.adopt(run, ev, root)["adopted"] == I.adopted_path(HYBRID)            #: the same record again: unchanged
    (root / I.adopted_path(HYBRID)).unlink()
    (ev / HYBRID / "checks/vllm_smoke.json").unlink()
    with pytest.raises(C.MOIError, match="smoke"):
        I.adopt(run, ev, root)


def test_the_calibration_readout_is_the_derivation_of_the_sealed_records():
    """The descriptive readout (maintainer 2026-12-28) re-derives from the sealed records it names (their sha256 as
    recorded), changes none of them, keeps each half's own 1/2 weight, and states batch 2425 against Q24's same batch."""
    from stages.multi_operator_initialization import calibration as CAL
    doc = C.read_json(CAL.READOUT)
    assert doc["problems"] == [] and all(C.sha256_file(REPO / s["path"]) == s["sha256"] for s in doc["sources"])
    again = CAL.readout()
    if any(r["teacher_side"]["status"] != "READ" for r in again["per_batch"]):
        pytest.skip("the MOS diagnostic's row arrays are not on this machine")
    assert CAL.readout_normalized(again) == CAL.readout_normalized(doc)
    b = next(r for r in doc["per_batch"] if r["step"] == 2425)
    assert b["hybrid"]["block_indices"] == b["q24_mos"]["block_indices"] == [4168, 4042]
    assert b["hybrid"]["kd_rows"] == b["q24_mos"]["kd_rows"] == 5028
    assert round(b["hybrid"]["position_ffn_mean_relative_error"], 3) == 3909.289
    assert round(b["q24_mos"]["position_ffn_mean_relative_error"], 3) == 1.133
    assert round(b["hybrid"]["norm_ffn_aux_gradient"], 2) == 34651.74 and round(b["q24_mos"]["norm_ffn_aux_gradient"], 2) == 44.67
    assert round(b["hybrid"]["norm_base_gradient"], 2) == 357.42 and round(b["q24_mos"]["norm_base_gradient"], 2) == 2155.02
    #: the halves as the objective weights them: their sum is the joint pass's mean loss, never re-normalized
    h = C.read_json(REPO / next(s["path"] for s in doc["sources"] if s["path"].endswith("records/step_02425.json")
                                and "multi_operator" in s["path"]))
    assert b["hybrid"]["attention_half_mean_loss"] + b["hybrid"]["ffn_half_mean_loss"] == pytest.approx(
        h["passes"]["aux"]["module_sum"] / h["passes"]["aux"]["module_total"], rel=1e-9)
    s = doc["summary"]
    assert round(s["rho_weighted_median"], 3) == 0.249 and round(s["rho_weighted_min"], 3) == 0.142
    assert round(s["rho_weighted_max"], 3) == 1.842 and sorted(s["batches_weighted_above_1"]) == ["1212", "2425"]
    assert doc["position"] == {**doc["position"], "parameter_block": 5, "block_source_teacher_layer": 6,
                               "aligned_teacher_layer": 7}
    #: the frozen records are the bytes the readout read, unchanged
    assert C.read_json(C.COEFFICIENT)["weight"] == doc["lambda"] == 0.019
