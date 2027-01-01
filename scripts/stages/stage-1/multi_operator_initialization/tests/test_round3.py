"""MOI round 3 (three ~1.39B candidates from round 2's UNTRAINED W24 init) at $0: the structures against the
maintainer's figures, the start's identity and lineage, the nested selections, the round's own records and paths,
the width rule, the designs and expected plans against round 2's, the launcher's round-3 kinds, the formal chain on a
synthetic adoption, the registered pairs, the real-bytes check and the quote from round 2's measured sessions.
Round 3 runs round 2's chain (`rounds.Round`); round 2's own records are checked unchanged in `test_round2.py`."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1", "scripts/stages/stage-0/calibration_volume"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402
from stages.multi_operator_initialization import round2 as R2  # noqa: E402
from stages.multi_operator_initialization import round2_calibration as RC  # noqa: E402
from stages.multi_operator_initialization import round2_structure as R2S  # noqa: E402
from stages.multi_operator_initialization import rounds as RR  # noqa: E402
from stages.multi_operator_initialization.tests import test_round2 as T2  # noqa: E402

R3 = RR.ROUND3
W24, W16, D24 = "moi_r3_ffn896_q24", "moi_r3_ffn1568_q16", "moi_r3_ffn1920_q24_u28"
START = "moi_r2_ffn1920_q24"


def _st() -> dict:
    return C.read_json(C.REPO / C.rel(R2S.structure_path(R3)))


def _sel() -> dict:
    return C.read_json(C.REPO / C.rel(R2S.selection_path(R3)))


# ---- 1. the round's identity and records --------------------------------------------------------------------------

def test_the_round_names_its_own_records_kinds_and_arms():
    assert RR.of_arm(W24) is R3 and RR.of_arm(START) is RR.ROUND2 and RR.of_kind("moi_r3_train") is R3
    assert R3.kinds == {"prep": "moi_r3_prep", "train": "moi_r3_train"}
    assert R2.arm_names(rnd=R3) == [W24, W16, D24]
    paths = {C.rel(R2.design_path(W24)), C.rel(R2.coefficient_path(W24)), C.rel(R2.expected_plan_path(W24)),
             C.rel(R2S.structure_path(R3)), C.rel(R2S.selection_path(R3)), C.rel(R2S.round2_path(R3))}
    assert all("round3" in p for p in paths) and not any("round2" in p for p in paths)
    d = C.read_json(C.REPO / C.rel(R2.design_path(W24)))
    assert d["storage"]["relay_prefix_root"].endswith("_r3") and d["storage"]["local_store"].endswith("_r3")
    assert d["training"]["kind"] == "moi_r3_train" and d["training"]["plan"].endswith("training_plan_moi_r3_ffn896_q24.json")
    with pytest.raises(C.MOIError):
        RR.of_arm("faa_ffn3200_q24")


def test_the_structure_selection_and_configs_are_the_derivation_in_both_modes():
    for portable in (False, True):
        files = R2S.outputs(C.REPO, None, portable=portable, rnd=R3)
        assert [C.rel(p) for p, t in files.items() if not p.is_file() or p.read_text() != t] == []


def test_the_three_candidates_are_the_maintainer_s_structures_counted_on_the_real_model():
    st = _st()
    want = {"w24": (1391853056, 283115520), "w16": (1388903936, 286064640), "d24": (1389188608, 285779968)}
    for k, (final, deleted) in want.items():
        a = st["arms"][k]
        assert a["final"]["num_parameters"] == final and a["deletions"]["from_start"] == deleted
        assert all(a["deletions"]["equal_to_maintainer_figures"].values())
        alloc = a["final"]["allocation"]
        assert alloc["attention"] + alloc["ffn"] + alloc["embedding_tied"] + alloc["other_norms"] == final
        assert a["final"]["trainable_parameters"] == final - alloc["embedding_tied"]      #: the embedding frozen
        g = a["geometry"]
        assert (g["hidden_size"], g["num_key_value_heads"], g["head_dim"], g["vocab_size"], g["tie_word_embeddings"]) \
            == (2560, 8, 128, 151936, True)
    w16 = st["arms"]["w16"]["deletions"]["from_start_by_module"]
    assert (w16["attention"], w16["ffn"]) == (188743680, 97320960)
    assert st["budget"]["finals_spread"] == 2949120 and st["budget"]["finals_spread_relative_to_smallest"] == 0.00212
    assert st["start"]["arm"] == START and st["start"]["num_parameters"] == 1674968576
    geo = {k: (a["geometry"]["num_attention_heads"], a["geometry"]["intermediate_size"],
               a["geometry"]["num_parameter_blocks"]) for k, a in st["arms"].items()}
    assert geo == {"w24": (24, 896, 36), "w16": (16, 1568, 36), "d24": (24, 1920, 28)}


def test_d24_keeps_the_depth_map_of_rounds_1_and_2_and_executes_36_positions():
    d = _st()["arms"]["d24"]["depth"]
    assert d["equals_round1_hybrid"]["kept"] and d["equals_round1_hybrid"]["layer_to_block"]
    assert d["equals_round2_d24"]["kept"] and d["equals_round2_d24"]["layer_to_block"]
    assert d["n_logical_layers"] == 36 and d["n_parameter_blocks"] == 28 and len(d["layer_to_block"]) == 36
    assert d["repeated_blocks"] == [2, 5, 9, 12, 15, 18, 22, 25]


# ---- 2. the start and the selection --------------------------------------------------------------------------------

def test_the_start_is_round_2_s_untrained_w24_init_never_a_trained_checkpoint():
    s = R2S.round2(rnd=R3)["start"]
    rec = C.read_json(C.REPO / s["init_record"])
    assert s["arm"] == START and rec["status"] == "COMPLETE" and rec["arm"] == START
    assert s["model_safetensors_sha256"] == rec["checkpoint"]["files_sha256"]["model.safetensors"] == \
        "396d070b0cb86417562daad623827ab920db3182c5c35a8e746cc3da29966165"
    fin = C.read_json(C.REPO / C.rel(C.LOGS / "storage" / "finals_moi_r2_ffn1920_q24.json"))
    assert s["model_safetensors_sha256"] not in json.dumps(fin)                          #: not its trained final
    assert rec["start"]["model_safetensors_sha256"] == R2S.round2()["start"]["model_safetensors_sha256"]  #: FAA's Q24
    par = R2S.parent(R3)
    assert par["round"] is RR.ROUND2 and par["selection_sha256"] == rec["selection_sha256"]


def test_a_parent_selection_that_is_not_the_one_the_start_was_built_from_is_refused(tmp_path):
    root = tmp_path / "root"
    for rel in (C.rel(R2S.round2_path(R3)), C.rel(R2S.selection_path(RR.ROUND2)),
                R2S.round2(rnd=R3)["start"]["init_record"]):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(C.REPO / rel, root / rel)
    assert R2S.parent(R3, root)["arm"] == START
    p = root / C.rel(R2S.selection_path(RR.ROUND2))
    doc = json.loads(p.read_text())
    doc["rule"] += " "
    p.write_text(json.dumps(doc))
    with pytest.raises(C.MOIError, match="not the selection the start"):
        R2S.parent(R3, root)


def test_every_selection_nests_in_the_start_and_maps_back_to_the_teacher():
    sel, r2sel = _sel(), C.read_json(C.REPO / C.rel(R2S.selection_path(RR.ROUND2)))
    start_ffn, start_heads = R2S.start_kept_lists(sel), R2S.start_teacher_heads(sel)
    assert start_ffn == R2S.kept_lists(r2sel, START)                  #: the start's lists are round 2's W24 lists
    assert start_heads == R2S.teacher_heads(r2sel, START)
    for arm, f, q in ((W24, 896, 24), (W16, 1568, 16), (D24, 1920, 24)):
        kept, pos = R2S.kept_lists(sel, arm), R2S.start_ffn_positions(sel, arm)
        heads, hpos = R2S.teacher_heads(sel, arm), R2S.start_head_positions(sel, arm)
        for b in range(36):
            assert len(kept[b]) == f and set(kept[b]) <= set(start_ffn[b])
            assert [start_ffn[b][i] for i in pos[b]] == kept[b]
            assert len(heads[b]) == q and [start_heads[b][i] for i in hpos[b]] == heads[b]
            assert all(sum(1 for h in heads[b] if h // 4 == g) == q // 8 for g in range(8))   #: 2 or 3 per KV group
    assert R2S.teacher_heads(sel, W16) == R2S.teacher_heads(r2sel, "moi_r2_ffn2560_q16")    #: the recorded Q16
    assert sel["ffn"]["start"]["reuse_identity"]["ffn_equal"] and sel["ffn"]["start"]["reuse_identity"]["heads_equal"]


def test_a_width_the_round_does_not_register_is_refused(tmp_path):
    """FFN 1,568 = 49 x 32 stands under round 3's registered 32 and is refused under the operators' 128."""
    assert R2S.alignment(rnd=R3) == 32 and R2S.alignment() == 128
    root = tmp_path / "root"
    rel = C.rel(R2S.round2_path(R3))
    (root / rel).parent.mkdir(parents=True)
    d = json.loads((C.REPO / rel).read_text())
    d.pop("structure_rules")
    (root / rel).write_text(json.dumps(d))
    base = R2S.S.teacher_base(C.REPO)
    st = R2S.start(base, C.REPO, R3)
    teacher = R2S.S.stock(base, {})
    t_fl = R2S.S._st().flops_per_token(teacher["geometry"], teacher["modules"], 4096.5)
    with pytest.raises(C.MOIError, match="not a sub-structure"):
        R2S.arm(base, "w16", d["candidates"]["w16"], st, teacher, t_fl, 4096.5, root, R3)


# ---- 3. designs and plans ------------------------------------------------------------------------------------------

def test_the_designs_and_expected_plans_are_the_derivation():
    files = {**R2.outputs(rnd=R3), **R2.plan_outputs(rnd=R3)}
    assert [C.rel(p) for p, t in files.items() if not p.is_file() or p.read_text() != t] == []


def test_the_training_config_is_round_2_s_but_for_the_structure_and_the_names():
    from stages.teacher_parent_initialization.plan import differences
    for r2, r3 in (("moi_r2_ffn1920_q24", W24), ("moi_r2_ffn2560_q16", W16), ("moi_r2_ffn3200_q24_u28", D24)):
        e2 = C.read_json(C.REPO / C.rel(R2.expected_plan_path(r2)))
        e3 = C.read_json(C.REPO / C.rel(R2.expected_plan_path(r3)))
        cfg = [x for x in differences(e2, e3) if x.startswith("units[0].config.") and not any(
            k in x for k in ("lineage.initialization", "module_output.weight", "module_output.excluded",
                             "module_output.diagnose"))]
        assert cfg == ["units[0].config.out_dir", "units[0].config.run_name", "units[0].config.student_path"], cfg
        u = e3["units"][0]["config"]
        assert u["seed"] == 20260726 and u["batch"]["blocks_per_step"] == 2 and u["batch"]["micro_blocks"] == 1
        assert u["loss"]["ce_weight"] == 0.25 and u["loss"]["kd_weight"] == 1.0


def test_no_exclusion_or_coefficient_exists_before_the_candidates_are_built():
    for arm in (W24, W16, D24):
        assert not (C.REPO / C.rel(R2.coefficient_path(arm))).exists()
        assert not (C.REPO / C.rel(R2.adopted_path(arm))).exists()
        assert not (C.REPO / C.rel(R2.formal_plan_path(arm))).exists()
        d = C.read_json(C.REPO / C.rel(R2.design_path(arm)))
        mo = d["arms"][arm]["module_output"]
        assert mo["status"].startswith("UNDETERMINED") and mo["config"]["weight"] is None
        assert mo["config"]["excluded_terms"] is None
        assert d["training"]["coefficient"]["status"] == "UNDETERMINED"
    assert all(v == {"excluded_terms": "UNDETERMINED (no init exists)", "lambda": "UNDETERMINED (no gradient measured)"}
               for v in R2S.round2(rnd=R3)["objective"]["per_candidate"].values())


@pytest.mark.parametrize("arm", [W24, D24])
def test_the_formal_plan_derives_from_an_adopted_init_and_a_frozen_coefficient_only(tmp_path, arm, monkeypatch):
    from stages.depth_merge import common as DC
    from stages.depth_merge import plan as PL
    w = T2._world(tmp_path, monkeypatch, outliers={x: False for x in R2.arm_names(rnd=R3)}, rnd=R3)
    RC.adopt(T2.run_of(R3), w.root, R3)
    RC.freeze(arm, w.root)
    ip = w.root / C.rel(R2.adopted_path(arm))
    assert R2.record_problems(arm, C.read_json(ip), w.root) == []
    with pytest.raises(C.MOIError, match="round2.py --round 3 write"):
        R2.formal_output(arm, w.root)
    dp = w.root / C.rel(R2.design_path(arm))
    dp.write_text(json.dumps(R2.design(arm, w.root), indent=1, ensure_ascii=False) + "\n")
    monkeypatch.setitem(DC.ARMS, arm, (DC.ARMS[arm][0], dp, DC.ARMS[arm][2]))
    p, text = R2.formal_output(arm, w.root)
    plan = json.loads(text)
    u = plan["units"][0]["config"]
    assert u["loss"]["module_output"]["weight"] == C.read_json(w.root / C.rel(R2.coefficient_path(arm)))["weight"] > 0
    assert plan["relay_prefix_root"].endswith("_r3") and plan["init_record"]["path"] == C.rel(R2.adopted_path(arm))
    assert C.read_json(w.root / C.rel(RC.result_path(R3)))["run_id"] == T2.run_of(R3)
    (w.root / C.rel(p)).write_text(text)
    assert R2.formal_problems(arm, w.root) == []
    bad = json.loads(text)
    bad["units"][0]["config"]["seed"] = 1
    (w.root / C.rel(p)).write_text(PL.render(bad))
    assert R2.formal_problems(arm, w.root)


def test_a_round_2_session_is_never_adopted_as_round_3_s(tmp_path, monkeypatch):
    w = T2._world(tmp_path, monkeypatch, outliers={x: False for x in R2.arm_names()})      #: a round-2 session
    with pytest.raises(C.MOIError, match="not a COMPLETE moi_r3_prep"):
        RC.adopt(T2.RUN, w.root, R3)


# ---- 4. the launcher ------------------------------------------------------------------------------------------------

def test_the_launcher_registers_round_3_s_kinds_on_round_3_s_records_only():
    from stages.multi_operator_initialization import launch as L
    v = L.VARIANT
    assert v.build_kinds[L.R3PREP] == "moi_r3" and v.train_kinds[L.R3TRAIN] == (W24, W16, D24)
    assert "--round 3" in v.custom[L.R3PREP].driver_args and "--round" not in v.custom[L.R2PREP].driver_args
    assert v.concurrent[L.R3TRAIN].max_pods == 3
    assert str(v.concurrent[L.R3TRAIN].allocator()).endswith("stage1_multi_operator_initialization_r3/relay_allocator.json")
    assert v.concurrent[L.R3TRAIN].relay_prefix(W24).startswith("durable/stage1_multi_operator_initialization_r3/")
    files = v.kind_files[L.R3PREP]
    assert files == v.kind_files[L.R3TRAIN] and not any("round2" in f or "moi_r2" in f for f in files)
    assert v.kind_files[L.R2PREP] == L.r2_files()                                          #: round 2's unchanged


def test_the_round_3_prep_command_is_the_driver_s_command_line_for_round_3():
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import r2_prep_driver as D
    a = D.parser().parse_args(T2._driver_args(T2._command(L.R3PREP), "r2_prep_driver.py"))
    assert a.round == 3 and a.vllm_python == "/opt/vllm/bin/python" and a.session_deadline_utc
    assert D.takeover_spec(rnd=R3).kind == "moi_r3_prep" and D.takeover_spec(rnd=R3).arm == "moi_r3"


def test_every_round_3_training_session_is_refused_before_its_init_coefficient_and_plan_exist():
    from stages.multi_operator_initialization import launch as L
    for arm in (W24, W16, D24):
        r = L.VARIANT.issue_checks[L.R3TRAIN](arm, {}, C.REPO, dev={"free_bytes": 10 ** 13, "free_gib": 9999})
        assert not r["ok"] and r["kind"] == "moi_r3_train"
        assert r["checks"]["init"] and r["checks"]["coefficient"] and r["checks"]["formal_plan"]
    r = L.VARIANT.issue_checks[L.R3TRAIN]("moi_r2_ffn1920_q24", {}, C.REPO)
    assert not r["ok"] and "not one of the round's candidates" in r["problems"][0]


def test_the_round_3_prep_session_is_ready_on_this_tree_but_for_the_live_reads(monkeypatch):
    from stages.multi_operator_initialization import launch as L
    monkeypatch.setattr(L, "r2_start_on_relay", lambda root=None, rnd=None: [])
    r = L.VARIANT.issue_checks[L.R3PREP](None, {"position": {"account_pods": [], "account_volumes": []}}, C.REPO,
                                         dev={"free_bytes": 10 ** 13, "free_gib": 9999})
    assert r["ok"] and r["kind"] == "moi_r3_prep", r["problems"]


def test_the_driver_s_contract_holds_for_round_3(tmp_path):
    from stages.multi_operator_initialization import r2_prep_driver as D
    c = D.contract(rnd=R3)
    assert c["round"] == 3 and c["arms"] == [W24, W16, D24] and c["start"]["arm"] == START
    plan = D.resource_plan(rnd=R3)
    disk = int(R2S.round2(rnd=R3)["gpu"]["container_disk_gb"]["prep"])
    assert plan["disk"]["quota_need_bytes"] <= disk * 10 ** 9


# ---- 5. evidence, analysis and the quote ---------------------------------------------------------------------------

def test_the_recorded_real_bytes_check_passed_for_every_round_3_candidate():
    from stages.multi_operator_initialization import round2_bytes as RB
    doc = C.read_json(C.REPO / C.rel(RB.result_path(R3)))
    assert doc["all_equal"] is True and sorted(doc["arms"]) == sorted([W24, W16, D24])
    assert doc["objects"]["start"]["registered"] == R2S.round2(rnd=R3)["start"]["model_safetensors_sha256"]
    assert doc["objects"]["start"]["equal"] and doc["objects"]["teacher"]["equal"]


def test_round_3_registers_the_three_pairs_under_the_serial_gate():
    from stages.multi_operator_initialization import round2_analysis as A
    reg = A.registered(rnd=R3)
    assert reg["pairs"] == [(W24, W16), (D24, W24), (D24, W16)] and reg["seed"] == 20260726
    a = reg["design"]["analysis"]
    assert "m = 3" in a["multiplicity"] and "serial gatekeeping" in a["multiplicity"]
    assert "2027-01-01" in a["registered_before"]


def test_the_quote_prices_round_3_from_round_2_s_measured_sessions():
    from stages.multi_operator_initialization import round2_quote as Q
    q = Q.quote(rnd=R3)
    assert q["round"] == 3 and q["prep"]["kind"] == "moi_r3_prep"
    assert "round 2's COMPLETE prep session" in q["prep"]["labels"]["measured"]
    r2 = {"moi_r2_train_20261231_135150", "moi_r2_train_20261231_135239", "moi_r2_train_20261231_135338"}
    st = _st()
    for arm, t in q["train"].items():
        assert t["kind"] == "moi_r3_train" and set(t["attempt_rule"]["measured_in"]["reference_sessions"].values()) == r2
        key = next(a["key"] for a in st["arms"].values() if a["arm"] == arm)
        same = Q.sources(R3)["train_runs"][Q.sources(R3)["same_kind"][key]]
        measured = Q.measured_single(rnd=R3)["r2_" + key]["minutes"]["training"] * 60 / 9701
        #: never priced as proportionally faster than the same-kind round-2 session it scales from
        assert t["parts"]["bound_step_seconds"] > measured, (arm, same)
        assert t["cap"]["all_in_usd"] > t["expected_usd"] > 0
    assert set(Q.proposals(q, R3)) == {"moi_r3_prep", "moi_r3_train"}
