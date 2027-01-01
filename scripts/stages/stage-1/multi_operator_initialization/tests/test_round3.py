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


def test_each_candidate_s_exclusion_and_lambda_are_frozen_from_its_own_calibration_only():
    """After round 3's prep session (moi_r3_prep_20270101_192835): each candidate's coefficient is its adopted
    calibration's -- the persistent set and the lambda the rule computed -- frozen once and standing; no earlier
    candidate's lambda is reused; the expected plans stay the registered ones."""
    from stages.multi_operator_initialization import coefficients as K
    res = C.read_json(C.REPO / C.rel(RC.result_path(R3)))
    assert res["run_id"] == "moi_r3_prep_20270101_192835"
    historic = {3.8, 7.2, 0.019, 1.4, 2.4, 5.0}
    for arm in (W24, W16, D24):
        coef = C.read_json(C.REPO / C.rel(R2.coefficient_path(arm)))
        a = res["arms"][arm]
        assert coef["weight"] == a["lambda"]["value"] > 0 and coef["weight"] not in historic
        assert coef["excluded_terms"] == {p: v for p, v in a["persistent"].items() if v}
        assert RC.adopted(arm)[4] == []
        d = C.read_json(C.REPO / C.rel(R2.design_path(arm)))
        assert K.problems(d, arm, C.REPO) == [] and d["training"]["coefficient"]["status"] == "FROZEN"
        e = C.read_json(C.REPO / C.rel(R2.expected_plan_path(arm)))
        assert e["units"][0]["config"]["loss"]["module_output"]["weight"] is None
    assert [R2S.round2(rnd=R3)["objective"]["per_candidate"][k]["lambda"].startswith("UNDETERMINED")
            for k in ("w24", "w16", "d24")] == [True] * 3       #: the registered design is unchanged; the freeze records it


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


def test_r3_w16_s_ffn_1568_runs_the_whole_chain_from_the_adoption_to_the_training_readiness(tmp_path, monkeypatch):
    """R3-W16, the round's only width that is not a multiple of 128 (1,568 = 49 x 32): adopt -> freeze -> write ->
    formal -> readiness on a synthetic COMPLETE session whose W16 has a persistent outlier (the robust path, an
    excluded term). FFN 1,568 and 16 heads hold from the structure through the adopted init, the loading config the
    formal plan binds (by sha256) and the calibration's identity; the formal plan differs from the expected one only in
    the allowed fields; the training readiness refuses nothing for the width (its refusals are the missing allocator
    and the live reads this synthetic root does not hold)."""
    from stages.depth_merge import common as DC
    from stages.multi_operator_initialization import launch as L
    from stages.teacher_parent_initialization.plan import differences
    w = T2._world(tmp_path, monkeypatch, outliers={W24: False, W16: True, D24: False}, rnd=R3)
    RC.adopt(T2.run_of(R3), w.root, R3)
    RC.freeze(W16, w.root)
    ent = R2.arm_entry(W16, w.root)
    g = ent["geometry"]
    assert (g["intermediate_size"], g["num_attention_heads"], g["num_parameter_blocks"]) == (1568, 16, 36)
    assert 1568 % 128 and not 1568 % R2S.alignment(w.root, R3)
    ip = w.root / C.rel(R2.adopted_path(W16))
    rec = C.read_json(ip)
    assert R2.record_problems(W16, rec, w.root) == []
    assert rec["checkpoint"]["geometry"] == R2.checkpoint_geometry(ent)
    assert rec["checkpoint"]["num_parameters"] == ent["final"]["num_parameters"] == 1388903936
    coef = C.read_json(w.root / C.rel(R2.coefficient_path(W16)))
    assert coef["weight"] > 0 and coef["excluded_terms"] == {"ffn": [7]}
    dp = w.root / C.rel(R2.design_path(W16))
    dp.write_text(json.dumps(R2.design(W16, w.root), indent=1, ensure_ascii=False) + "\n")
    monkeypatch.setitem(DC.ARMS, W16, (DC.ARMS[W16][0], dp, DC.ARMS[W16][2]))
    p, text = R2.formal_output(W16, w.root)
    (w.root / C.rel(p)).write_text(text)
    plan = json.loads(text)
    u = plan["units"][0]
    #: the width from the structure to the config the trainer loads, bound by sha256
    run = u["initialization"]["run_config"]
    cfg = json.loads(run["text"])
    assert (cfg["intermediate_size"], cfg["num_attention_heads"], cfg["num_hidden_layers"]) == (1568, 16, 36)
    assert cfg["architectures"] == ["Qwen3ForCausalLM"]
    assert run["sha256"] == ent["config"]["sha256"] == C.sha256_text(run["text"])
    assert R2.run_config_problems(W16, plan, w.root) == []
    #: the init, the calibration's evidence and the frozen term: one identity
    assert plan["init_record"]["path"] == C.rel(R2.adopted_path(W16)) and plan["init_record"]["sha256"] == \
        C.sha256_file(ip)
    assert u["config"]["lineage"]["initialization"]["model_safetensors_sha256"] == \
        rec["checkpoint"]["files_sha256"]["model.safetensors"]
    mo = u["config"]["loss"]["module_output"]
    assert mo["weight"] == coef["weight"] and mo["excluded_terms"] == coef["excluded_terms"]
    assert plan["coefficient"]["status"] == "FROZEN"
    assert C.read_json(w.root / C.rel(RC.result_path(R3)))["run_id"] == T2.run_of(R3)
    assert RC.adopted(W16, w.root)[3]["identity"]["inputs"]["config_sha256"] == ent["config"]["sha256"]
    #: the formal plan is the expected plan but for the allowed fields
    e = C.read_json(w.root / C.rel(R2.expected_plan_path(W16)))
    allowed = ("init_record.", "units[0].initialization.", "units[0].config.lineage.initialization.",
               "units[0].config.loss.module_output.weight", "units[0].config.loss.module_output.excluded_terms",
               "units[0].config.loss.module_output.diagnose_excluded", "coefficient.", "status", "design_sha256",
               "derivation_checks.")
    assert [x for x in differences(e, plan) if not x.startswith(allowed)] == []
    assert R2.formal_problems(W16, w.root) == []
    #: the readiness: nothing refused for the width
    r = L.r2_train_ready(W16, {"position": {"account_pods": [], "account_volumes": []}}, w.root,
                         dev={"free_bytes": 10 ** 13, "free_gib": 9999}, relay={"headroom_bytes": 70 * 2 ** 30},
                         rnd=R3)
    for k in ("init", "coefficient", "formal_plan", "engineering", "account", "dev_box"):
        assert r["checks"][k] == [], (k, r["checks"][k])
    assert not any(x in p.lower() for p in r["problems"] for x in ("128", "align", "sub-structure", "multiple of"))
    #: what may still refuse is the allocator (the dev box's live file) and the money, never the structure
    assert all("allocator" in x or "live less" in x for x in r["checks"]["relay_and_concurrency"])


def test_every_other_study_keeps_the_128_alignment():
    """Round 3's registered 32 is ITS rule: SOB1's legality defaults to 128 and every other caller (SOB1, FAA, MOI
    round 1) passes none; round 2's rule is 128."""
    import ast
    import inspect
    from stages.single_operator_budget import structures as ST
    assert inspect.signature(ST.legality).parameters["align"].default == 128
    assert R2S.alignment() == 128 and R2S.alignment(rnd=R3) == 32
    base = R2S.S.teacher_base(C.REPO)
    teacher = R2S.S.stock(base, {})["geometry"]
    g = {**teacher, "intermediate_size": 1568, "num_attention_heads": 16}
    assert any("not a multiple of 128" in x for x in ST.legality(g, teacher, ["FFN", "ATTENTION"]))
    assert ST.legality(g, teacher, ["FFN", "ATTENTION"], align=32) == []
    for rel in ("scripts/stages/stage-1/single_operator_budget/structures.py",
                "scripts/stages/stage-1/ffn_attention_allocation/structures.py",
                "scripts/stages/stage-1/multi_operator_initialization/structure.py"):
        calls = [n for n in ast.walk(ast.parse((C.REPO / rel).read_text())) if isinstance(n, ast.Call) and
                 getattr(n.func, "attr", getattr(n.func, "id", None)) == "legality"]
        assert calls and all(not n.keywords and len(n.args) == 3 for n in calls), rel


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


def test_every_round_3_training_session_stands_on_its_init_coefficient_plan_and_engineering():
    """After the prep session and the $0 chain: each candidate's adopted init, frozen coefficient, formal plan and
    engineering steps stand in the training issue's checks; a round-2 candidate is not one of round 3's."""
    from stages.multi_operator_initialization import launch as L
    for arm in (W24, W16, D24):
        r = L.VARIANT.issue_checks[L.R3TRAIN](arm, {}, C.REPO, dev={"free_bytes": 10 ** 13, "free_gib": 9999})
        assert r["kind"] == "moi_r3_train"
        assert {k: r["checks"][k] for k in ("derivations", "init", "coefficient", "formal_plan", "engineering")} == {
            k: [] for k in ("derivations", "init", "coefficient", "formal_plan", "engineering")}, r["problems"]
    r = L.VARIANT.issue_checks[L.R3TRAIN]("moi_r2_ffn1920_q24", {}, C.REPO)
    assert not r["ok"] and "not one of the round's candidates" in r["problems"][0]


def test_the_round_3_prep_session_owes_nothing_once_its_candidates_are_adopted_and_frozen(monkeypatch):
    from stages.multi_operator_initialization import launch as L
    monkeypatch.setattr(L, "r2_start_on_relay", lambda root=None, rnd=None: [])
    r = L.VARIANT.issue_checks[L.R3PREP](None, {"position": {"account_pods": [], "account_volumes": []}}, C.REPO,
                                         dev={"free_bytes": 10 ** 13, "free_gib": 9999})
    done = all((C.REPO / C.rel(R2.coefficient_path(a))).is_file() for a in (W24, W16, D24))
    assert r["kind"] == "moi_r3_prep" and {k: v for k, v in r["checks"].items() if k != "owed" and v} == {}
    assert bool(r["checks"]["owed"]) == done and r["ok"] == (not done)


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


# ---- 6. storage: the round as one byte count; the finals' relocation by the candidate's own round ------------------

def _listing(done: set) -> dict:
    """A relay listing holding the prep products of the candidates in ``done`` (their real sizes)."""
    base = R2S.round2(rnd=R3)["storage"]["relay_prefix_root"]
    tree = {"other/x/model.safetensors": {"oid": "x", "size": 5}}
    for arm in done:
        pre = f"{base}/{arm}/init/abcd"
        b = R2.arm_entry(arm)["final"]["checkpoint_bytes"]["init_bf16"]
        tree.update({f"{pre}/init/model.safetensors": {"oid": arm, "size": b},
                     f"{pre}/init/config.json": {"oid": None, "size": 1500},
                     f"{pre}/mapping/slicing.json": {"oid": arm + "m", "size": 2_500_000}})
    return tree


def test_the_round_s_peak_counts_the_unbuilt_inits_once_and_never_the_listed_ones_again():
    """Before the prep session the round's peak is its pending products + the prep attempts' bundles + the allocator's
    need; once every product is listed (in the used bytes) it is the allocator's need alone: the difference is exactly
    what the prep session adds, never deducted twice."""
    from stages.multi_operator_initialization import round2_parallel as P
    G = 2 ** 30
    arms = R2.arm_names(rnd=R3)
    ro = P.round_objects(rnd=R3)
    t = P.allocator_terms(rnd=R3)
    before = P.round_accounting(rnd=R3, tree=_listing(set()), headroom=70 * G, finals_on_relay=0)
    inits = sum(R2.arm_entry(a)["final"]["checkpoint_bytes"]["init_bf16"] for a in arms)
    side = ro["mapping_and_config_bound_bytes"] * len(arms)
    b = before["bytes"]
    assert before["phase"] == "before_prep" and b["pending_prep_products"] == inits + side
    assert b["prep_session_bundles"] == ro["sessions_bound"]["prep"] * ro["session_bundle_bound_bytes"]
    assert b["round_peak"] == b["training_phase_peak"] == inits + side + b["prep_session_bundles"] + t["need_bytes"]
    after = P.round_accounting(rnd=R3, tree=_listing(set(arms)), headroom=70 * G - inits, finals_on_relay=0)
    a = after["bytes"]
    assert after["phase"] == "after_prep" and a["pending_prep_products"] == a["prep_session_bundles"] == 0
    assert a["round_peak"] == t["need_bytes"]
    half = P.round_accounting(rnd=R3, tree=_listing({arms[0]}), headroom=70 * G, finals_on_relay=0)["bytes"]
    assert half["pending_prep_products"] == inits + side - R2.arm_entry(arms[0])["final"]["checkpoint_bytes"][
        "init_bf16"] - ro["mapping_and_config_bound_bytes"]
    #: the training sessions' bundles are in the allocator's static reserve, each counted once
    assert t["bundles_bytes"] == len(arms) * ro["sessions_bound"]["train_per_candidate"] * ro["session_bundle_bound_bytes"]
    assert t["static_reserved_bytes"] == t["bundles_bytes"] + sum(v["archive"] for v in P.needs(rnd=R3).values())
    #: after the round: the finals kept on the relay beside the bundles and archives, nothing of the listed inits
    fin = P.round_accounting(rnd=R3, tree=_listing(set(arms)), headroom=60 * G, finals_on_relay=3 * G)["bytes"]
    assert fin["after_round"] == t["static_reserved_bytes"] + 3 * G
    #: the audit's ways add what the prep session still adds; the placement counts the same besides the finals
    doc = P.audit(live=False, rnd=R3, tree=_listing(set()), relay_live={"headroom_bytes": 70 * G, "headroom_gib": 70.0},
                  dev={"free_bytes": 10 * G, "free_gib": 10.0}, transport={"lfs_bytes": 0})
    assert doc["basis"]["phase"] == "before_prep" and doc["round_accounting"]["fits"]
    assert doc["ways"]["allocated"]["peak_with_prep_gib"] == round((t["need_bytes"] + b["pending_prep_products"]
                                                                   + b["prep_session_bundles"]) / G, 2)
    assert doc["finals_placement"]["counted_besides_finals_bytes"] == doc["round_accounting"]["bytes"]["after_round"] - \
        doc["round_accounting"]["bytes"]["finals_on_relay_after_round"]


def test_round_2_s_storage_terms_are_unchanged():
    from stages.multi_operator_initialization import round2_parallel as P
    assert P.round_objects() is None and P.train_bundles() == P.RETRY_BUNDLES_BYTES
    rec = C.read_json(C.REPO / C.rel(C.LOGS / "runs" / "moi_r2_prep_20261231_081716" / "runtime" / "session.json"))
    assert P.prep_relay_need() == rec["relay_need"]["need_bytes"]             #: the need round 2's prep was admitted at


def test_the_allocator_is_created_only_after_every_prep_product_is_listed(monkeypatch, tmp_path):
    from shared.pod import relay_allocator as RA
    from stages.depth_merge import concurrent_sessions as CC
    from stages.multi_operator_initialization import round2_parallel as P
    from shared import study_engineering as SE
    arms = R2.arm_names(rnd=R3)
    monkeypatch.setattr(SE, "live_position", lambda root: {"account_pods": []})
    made = []
    monkeypatch.setattr(CC, "create_allocator", lambda ck, **k: made.append(k) or {"members": {}})
    monkeypatch.setattr(P, "allocator_record", lambda root=None, rnd=None: None)
    live = {"headroom_bytes": 60 * 2 ** 30, "used_gib": 30.0, "utc": "2027-01-02T00:00:00Z"}
    with pytest.raises(RA.AllocatorError, match="not all on the relay"):
        P.allocator_create(relay_live=live, rnd=R3, tree=_listing(set(arms[:2])))
    assert made == []
    P.allocator_create(relay_live=live, rnd=R3, tree=_listing(set(arms)))
    assert made[0]["relay_live"] is live and made[0]["basis"]["headroom_read_at_creation"]["headroom_bytes"] == \
        live["headroom_bytes"]


def test_a_round_3_final_is_relocated_under_round_3_s_records_only(tmp_path):
    from stages.multi_operator_initialization import round2_relocate as RL
    root = T2._root(tmp_path, R3)
    run = "moi_r3_train_20990101_000000"
    rd = root / C.rel(C.LOGS / "runs" / run)
    (rd / "closeout").mkdir(parents=True)
    (rd / "closeout" / "session_completion.json").write_text(json.dumps(
        {"kind": "moi_r2_train", "arm": W16, "status": "COMPLETE"}))
    assert any("not a COMPLETE moi_r3_train" in x for x in RL.session_problems(W16, run, root))
    (rd / "closeout" / "session_completion.json").write_text(json.dumps(
        {"kind": "moi_r3_train", "arm": W16, "status": "COMPLETE"}))
    assert RL.unit(W16, root) == f"{W16}-s20260726"
    fin = rd / "evidence" / RL.unit(W16, root) / "final.json"
    fin.parent.mkdir(parents=True)
    fin.write_text(json.dumps({"prefix": f"durable/stage1_multi_operator_initialization_r2/{W16}/x/final/ab",
                               "files_sha256": {"model.safetensors": "ab" * 32}}))
    assert any("not under its round" in x for x in RL.session_problems(W16, run, root))   #: another round's prefix
    prefix = f"durable/stage1_multi_operator_initialization_r3/{W16}/{RL.unit(W16, root)}/final/abcd"
    fin.write_text(json.dumps({"prefix": prefix, "files_sha256": {"model.safetensors": "ab" * 32}}))
    assert RL.session_problems(W16, run, root) == []
    o = RL.obj(W16, run, root)
    r2 = RL.obj("moi_r2_ffn2560_q16", "moi_r2_train_20261231_135239")                 #: round 2's, from its records
    assert o["record"].endswith("relocation_round3_finals.json") and o["record"] != r2["record"] == RL.RECORD
    assert o["tombstone_prefix"] == "relay_moi_r3_final_w16" != r2["tombstone_prefix"] == "relay_moi_r2_final_w16"
    assert o["store"].endswith("_r3") and r2["store"].endswith("_r2")
    assert o["decision"] == R2S.round2(rnd=R3)["storage"]["finals_relocation"]["decision"] != r2["decision"] == RL.DECISION
    assert r2["reason"] == RL.REASON and o["retention"] == C.rel(R2.finals_path(W16))
    assert o["expected"] == {"n_parameters": 1388903936, "dtype": "F32", "num_hidden_layers": 36}
    assert o["name"].startswith("MOI round 3 W16") and o["experiment"].endswith("(round 3)")
    tree = {f"{prefix}/model.safetensors": {"oid": "o1", "size": 10}, f"{prefix}/config.json": {"oid": None, "size": 1}}
    assert RL.release_problems(W16, run, tree, root) == []
    #: a round that registers no relocation terms moves nothing under another round's decision
    p = root / C.rel(R2S.round2_path(R3))
    d = json.loads(p.read_text())
    d["storage"].pop("finals_relocation")
    p.write_text(json.dumps(d))
    with pytest.raises(C.MOIError, match="registers no finals relocation"):
        RL.obj(W16, run, root)


# ---- 7. the prep session's readings ---------------------------------------------------------------------------------

def test_the_init_error_reading_is_the_adopted_calibration_s_and_reads_d24_s_map():
    from stages.multi_operator_initialization import round2_analysis as A
    doc = A.init_errors(rnd=R3)
    res = C.read_json(C.REPO / C.rel(RC.result_path(R3)))
    assert doc["run_id"] == res["run_id"] and set(doc["arms"]) == {W24, W16, D24}
    for arm, r in doc["arms"].items():
        assert {p: v["persistent"] for p, v in r["points"].items()} == res["arms"][arm]["persistent"]
        assert r["lambda"] == C.read_json(C.REPO / C.rel(R2.coefficient_path(arm)))["weight"]
        assert ("shared_blocks" in r) == (arm == D24)
    d = doc["arms"][D24]
    assert sorted(int(b) for b in d["shared_blocks"]) == [2, 5, 9, 12, 15, 18, 22, 25]
    assert d["position_7"]["ffn"]["block"] == 5 and d["position_7"]["ffn"]["role"] == "second"
    assert A.layer_map(W16) == list(range(36))                       #: a non-sharing arm of round 3, its own structure


def test_the_memory_basis_reads_cgroup_v1_and_v2_reports(monkeypatch):
    """Round 2's prep pod reported cgroup v1 (``rss``), round 3's v2 (``anon``): both split into non-reclaimable
    memory and file page cache."""
    from stages.multi_operator_initialization import r2_prep_driver as D
    from stages.multi_operator_initialization import round2_quote as Q
    rp = D.resource_plan(rnd=R3)
    runs = {"moi_r2_prep_20261231_081716": "v1", "moi_r3_prep_20270101_192835": "v2"}
    for run, v in runs.items():
        sc = C.REPO / C.rel(C.LOGS / "runs" / run / "closeout" / "session_completion.json")
        if not (Path(C.read_json(sc)["scr"]) / "store/out/report.json").is_file():
            pytest.skip("the secured prep reports are on the dev box only")
        monkeypatch.setattr(Q, "sources", lambda rnd=None, root=None, r=run: {"prep_run": r})
        b = Q.prep_memory_basis(rp, rnd=R3)
        assert b["reference_run"] == run and b["admission_holds_the_measured_non_reclaimable_peak"]
        assert b["non_reclaimable_peak_gb"] < b["usage_peak_gb"] and b["file_cache_at_usage_peak_gb"] > 0
