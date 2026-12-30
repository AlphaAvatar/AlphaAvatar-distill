"""MOI round 2 (~1B, three arms) at $0: the structures and their rule, the selections and their reuse check, the
designs and expected plans on round 1's chain, the per-arm calibration rule and its freeze, the on-pod gates, the
registered three-pair analysis and the quote."""
from __future__ import annotations

import json
import math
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


def _st() -> dict:
    return C.read_json(C.REPO / C.rel(R2S.structure_path()))


def _table_here() -> bool:
    p = C.ffn_scores_path()
    return p.is_file()


# ---- 1. structures -------------------------------------------------------------------------------------------------

@pytest.mark.skipif(not _table_here(), reason="FAA's FFN score table is a local artifact of the dev box")
def test_the_structure_selection_and_configs_are_the_derivation():
    files = R2S.outputs(C.REPO, None)
    bad = [C.rel(p) for p, t in files.items() if not p.is_file() or p.read_text() != t]
    assert not bad


def test_the_rule_gives_one_head_count_and_a_near_equal_final_budget():
    st = _st()
    arms = st["arms"]
    heads = {a["geometry"]["num_attention_heads"] for a in arms.values()}
    assert heads == {8}                                         #: no head-count difference between arms
    assert {r["query_heads_nearest_legal"] for r in st["rule"]["proportional_heads"].values()} == heads
    p_ref = st["budget"]["reference"]
    assert st["budget"]["target"] * 4 == st["teacher"]["num_parameters"]
    assert arms["width_only_1b"]["final"]["num_parameters"] == p_ref
    for a in arms.values():
        assert abs(a["final"]["num_parameters"] - p_ref) / p_ref < 0.005
        assert a["geometry"]["intermediate_size"] % 128 == 0
        assert a["kv_cache"]["bytes_per_token_bf16"] == arms["width_only_1b"]["kv_cache"]["bytes_per_token_bf16"]
    assert arms["width_only_1b"]["deletions"]["depth"] == 0
    assert 1.9 < arms["hybrid_2to1"]["deletions"]["ratio_width_to_depth"] < 2.1
    assert 2.7 < arms["hybrid_3to1"]["deletions"]["ratio_width_to_depth"] < 3.3


def test_the_width_only_route_is_feasible_at_8_or_16_heads_only():
    rows = _st()["enumeration"]["width_only"]
    feasible = {r["num_attention_heads"] for r in rows if r.get("intermediate_size")}
    assert feasible == {8, 16}
    assert max(r["intermediate_size"] for r in rows if r["num_attention_heads"] == 16) <= 256


def test_every_hybrid_schedule_executes_36_positions_on_its_kept_blocks():
    for key in ("hybrid_2to1", "hybrid_3to1"):
        a = _st()["arms"][key]
        dep = a["depth"]
        assert len(dep["layer_to_block"]) == 36 and sorted(set(dep["layer_to_block"])) == list(range(len(dep["kept"])))
        assert dep["kept"][0] == 0 and dep["kept"][-1] == 35
        assert sum(dep["executions_per_block"]) == 36
        assert all(dep["root_layer_of_layer"][p] == p for p in range(36))
        cfg = C.read_json(C.REPO / a["config"]["path"])
        assert cfg["layer_to_block"] == dep["layer_to_block"] and cfg["num_parameter_blocks"] == len(dep["kept"])


def test_the_selection_reuses_faa_s_recorded_lists_and_nests():
    sel = C.read_json(C.REPO / C.rel(R2S.selection_path()))
    assert sel["attention"]["equals_faa_q8_init_record"] and sel["attention"]["num_attention_heads"] == 8
    assert sel["ffn"]["nested_across_arms"] is True
    ri = sel["ffn"]["reuse_identity"]
    assert ri["ffn_equal"] and ri["heads_equal"] and ri["blocks_equal"] == 36
    want = C.read_json(C.REPO / R2S.FAA_Q8_INIT_RECORD)["mapping"]["files_sha256"]["mapping.json"]
    assert ri["mapping_sha256"] == want
    lists = {a: R2S.kept_lists(sel, a) for a in R2.arm_names()}
    assert all(len(v) == 36 for v in lists.values())


# ---- 2. designs and plans ------------------------------------------------------------------------------------------

def test_the_designs_and_expected_plans_are_the_derivation():
    files = {**R2.outputs(), **R2.plan_outputs()}
    bad = [C.rel(p) for p, t in files.items() if not p.is_file() or p.read_text() != t]
    assert not bad


def test_an_expected_plan_carries_no_value_it_does_not_have():
    for arm in R2.arm_names():
        plan = C.read_json(C.REPO / C.rel(R2.expected_plan_path(arm)))
        mo = plan["units"][0]["config"]["loss"]["module_output"]
        assert plan["status"].startswith("EXPECTED")
        assert mo["weight"] is None and mo["excluded_terms"] is None and mo["diagnose_excluded"] is None
        assert plan["init_record"]["model_safetensors_sha256"] is None
        assert plan["units"][0]["seed"] == 20260726
        assert plan["execution"]["trainer_env"] == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        assert ("engine_validation" in plan) == ("_u" in arm)    #: a recurrent arm's session runs the engine check


def test_no_formal_plan_derives_before_the_init_and_the_coefficient():
    from stages.depth_merge import plan as PL
    for arm in R2.arm_names():
        with pytest.raises(Exception):
            PL.derive(arm, C.REPO / C.rel(C.INITS / arm / "init_record.json"))
        d = C.read_json(C.REPO / C.rel(R2.design_path(arm)))
        assert any("UNDETERMINED" in b for b in R2.coefficient_problems(d, arm))


def test_the_designs_register_the_same_three_pair_analysis():
    from stages.multi_operator_initialization import round2_analysis as RA
    reg = RA.registered()
    assert len(reg["pairs"]) == 3 and reg["seed"] == 20260726
    assert "Holm with m = 3" in reg["design"]["analysis"]["multiplicity"]


# ---- 3. the calibration rule ---------------------------------------------------------------------------------------

def _record(step: int, errs: dict, xx: float, bb: float, excluded: dict | None = None) -> dict:
    n = 1000
    by = {f"{l}:{p}": v * n for p, d in errs.items() for l, v in d.items()}
    joint = sum(sum(d.values()) / (2 * len(d)) for d in errs.values())
    split = {p: {"module_by_term": {f"{l}:{p}": v * n for l, v in d.items()}} for p, d in errs.items()}
    return {"step": step, "passes": {"aux": {"module_total": n, "module_by_term": by, "module_sum": joint * n}, **split},
            "gram": {"whole": {"xx": xx, "bb": bb}}, "layout": {"excluded_terms": excluded or {}}}


def _evidence(tmp: Path, arm: str, outlier: bool, robust_declared: dict | None = None) -> Path:
    steps = [0, 1212, 2425, 3637, 4850, 6063, 7275, 8488]
    for i, s in enumerate(steps):
        errs = {p: {l: 0.30 + 0.01 * ((l * 7 + i) % 5) for l in range(36)} for p in ("attention", "ffn")}
        if outlier:
            errs["ffn"][7] = 40.0
        for kind, ex, xx in (("full", None, 100.0), ("robust", robust_declared, 4.0)):
            if kind == "robust" and not outlier:
                continue
            d = tmp / arm / "calibration" / kind
            d.mkdir(parents=True, exist_ok=True)
            (d / f"step_{s:05d}.json").write_text(json.dumps(_record(s, errs, xx * (1 + 0.01 * i), 1.0, ex)))
    return tmp


def test_a_persistent_outlier_needs_the_robust_passes_and_gives_their_lambda(tmp_path):
    arm = R2.arm_names()[1]
    ev = _evidence(tmp_path, arm, outlier=True, robust_declared={"ffn": [7]})
    a = RC.analyze_arm(arm, ev)
    assert a["problems"] == [] and a["persistent"] == {"attention": [], "ffn": [7]}
    assert a["rho"]["source"] == "robust"
    assert a["lambda"]["value"] == RC.RCAL.round_sig(0.25 / a["rho"]["median"])


def test_robust_records_measured_on_another_set_refuse(tmp_path):
    arm = R2.arm_names()[1]
    ev = _evidence(tmp_path, arm, outlier=True, robust_declared={"ffn": [8]})
    assert any("rule derives" in b for b in RC.analyze_arm(arm, ev)["problems"])


def test_no_outlier_reads_the_full_gradients_once(tmp_path):
    arm = R2.arm_names()[0]
    a = RC.analyze_arm(arm, _evidence(tmp_path, arm, outlier=False))
    assert a["problems"] == [] and a["robust_equals_full"] and a["rho"]["source"] == "full"
    assert a["lambda"]["value"] == RC.RCAL.round_sig(0.25 / statistics_median(a["rho"]["per_batch"]))


def statistics_median(xs):
    import statistics
    return statistics.median(xs)


def _mirror(root: Path, arm: str) -> None:
    for rel in (C.rel(R2.design_path(arm)), C.rel(R2S.structure_path()), C.rel(RC.RCAL.DESIGN)):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(C.REPO / rel, root / rel)


def test_the_freeze_writes_once_and_stands_only_on_its_records(tmp_path):
    arm = R2.arm_names()[2]
    root = tmp_path / "root"
    _mirror(root, arm)
    ev = _evidence(tmp_path / "ev", arm, outlier=True, robust_declared={"ffn": [7]})
    rec = RC.freeze(arm, ev, "test_run", root)
    assert rec["status"] == "FROZEN" and rec["excluded_terms"] == {"ffn": [7]}
    assert RC.standing_problems(rec, root) == []
    with pytest.raises(C.MOIError, match="never replaced"):
        RC.freeze(arm, ev, "test_run", root)
    p = ev / arm / "calibration" / "robust" / "step_00000.json"
    doc = json.loads(p.read_text())
    doc["gram"]["whole"]["xx"] *= 9
    p.write_text(json.dumps(doc))
    assert RC.standing_problems(rec, root)


def test_a_frozen_set_enters_the_design_with_its_diagnostic_and_an_empty_one_without(tmp_path):
    arm = R2.arm_names()[0]
    src = {"weight": None, "points": ["attention", "ffn"], "excluded_terms": {"ffn": [1]}, "diagnose_excluded": True}
    assert R2.module_output_config(src, arm, tmp_path) == {"weight": None, "points": ["attention", "ffn"],
                                                          "excluded_terms": None, "diagnose_excluded": None}
    p = tmp_path / C.rel(R2.coefficient_path(arm))
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"excluded_terms": None}))
    assert "diagnose_excluded" not in R2.module_output_config(src, arm, tmp_path)
    p.write_text(json.dumps({"excluded_terms": {"ffn": [3]}}))
    got = R2.module_output_config(src, arm, tmp_path)
    assert got["excluded_terms"] == {"ffn": [3]} and got["diagnose_excluded"] is True


# ---- 4. the on-pod gates -------------------------------------------------------------------------------------------

def test_the_slice_gates_compare_the_teacher_s_own_tensors_bit_for_bit():
    import torch
    from stages.multi_operator_initialization import r2_prep_driver as D
    g = torch.Generator().manual_seed(0)
    hid, hd, nq, ff, layers = 8, 2, 4, 6, 3
    t = {}
    for r in range(layers):
        b = f"model.layers.{r}."
        t[b + "self_attn.q_proj.weight"] = torch.randn(nq * hd, hid, generator=g)
        t[b + "self_attn.o_proj.weight"] = torch.randn(hid, nq * hd, generator=g)
        for n in D.BLOCK_TENSORS:
            t[b + n] = torch.randn(hd if "norm" in n and "self_attn" in n else hid, generator=g) if "norm" in n \
                else torch.randn(2 * hd, hid, generator=g)
        t[b + "mlp.gate_proj.weight"] = torch.randn(ff, hid, generator=g)
        t[b + "mlp.up_proj.weight"] = torch.randn(ff, hid, generator=g)
        t[b + "mlp.down_proj.weight"] = torch.randn(hid, ff, generator=g)
    t["model.embed_tokens.weight"], t["model.norm.weight"] = torch.randn(5, hid, generator=g), torch.randn(hid, generator=g)
    kept, heads, ffn = [0, 2], {0: [1, 3], 1: [0, 2], 2: [2, 3]}, [[0, 4], [1, 2], [3, 5]]
    child = {"model.embed_tokens.weight": t["model.embed_tokens.weight"].clone(), "model.norm.weight": t["model.norm.weight"].clone()}
    for j, r in enumerate(kept):
        rows = torch.cat([torch.arange(h * hd, (h + 1) * hd) for h in heads[r]])
        src, dst = f"model.layers.{r}.", f"model.layers.{j}."
        child[dst + "self_attn.q_proj.weight"] = t[src + "self_attn.q_proj.weight"][rows].clone()
        child[dst + "self_attn.o_proj.weight"] = t[src + "self_attn.o_proj.weight"][:, rows].clone()
        for n in D.BLOCK_TENSORS:
            child[dst + n] = t[src + n].clone()
        idx = torch.tensor(ffn[r])
        child[dst + "mlp.gate_proj.weight"] = t[src + "mlp.gate_proj.weight"][idx].clone()
        child[dst + "mlp.up_proj.weight"] = t[src + "mlp.up_proj.weight"][idx].clone()
        child[dst + "mlp.down_proj.weight"] = t[src + "mlp.down_proj.weight"][:, idx].clone()
    ok = D.slice_gates(child, t, kept, ffn, heads, hd)
    assert all(v["equal"] for v in ok.values()) and set(ok) == set(R2.GATES)
    child["model.layers.1.mlp.down_proj.weight"][0, 0] += 1e-3
    child["model.layers.0.self_attn.o_proj.weight"][0, 0] += 1e-3
    bad = D.slice_gates(child, t, kept, ffn, heads, hd)
    assert not bad["ffn_neurons_equal_teacher_slices"]["equal"] and not bad["attention_equals_teacher_slices"]["equal"]


def test_the_driver_s_contract_holds_on_this_tree(tmp_path):
    if not _table_here():
        pytest.skip("FAA's FFN score table is a local artifact of the dev box")
    from stages.multi_operator_initialization import r2_prep_driver as D
    c = D.contract()
    assert c["arms"] == R2.arm_names()


def test_the_unit_config_is_a_valid_trainer_config_with_and_without_an_exclusion():
    from aadistill.training import module_output as MO
    from stages.multi_operator_initialization import r2_prep_driver as D
    arm = R2.arm_names()[1]
    full = D.unit_config(arm, 1.0, None, student_path="/x", out_dir="/y")["loss"]["module_output"]
    rob = D.unit_config(arm, 1.0, {"ffn": [3]}, student_path="/x", out_dir="/y")["loss"]["module_output"]
    assert "excluded_terms" not in full and "diagnose_excluded" not in full
    assert rob["excluded_terms"] == {"ffn": [3]} and rob["diagnose_excluded"] is True
    for cfg in (full, rob):
        MO.validate_config(cfg)


# ---- 5. analysis and quote -----------------------------------------------------------------------------------------

def test_the_three_pair_rule_counts_m_3_and_gates_the_second_mode():
    from stages.multi_operator_initialization import round2_analysis as RA
    reg = RA.registered()
    a, b, c = reg["arms"]
    groups = {f"g{i}": [f"i{i}"] for i in range(200)}
    seed = reg["seed"]
    y = {}
    for arm, acc in ((a, 0.30), (b, 0.80), (c, 0.31)):
        for mode in ("H-T", "H-N"):
            y.setdefault(arm, {})[mode] = {seed: {f"i{i}": int((i * 37 % 100) < acc * 100) for i in range(200)}}
    d = RA.decide_from(y, reg, groups)
    ht = [v for k, v in d["H-T"].items() if not k.startswith("_")]
    assert all(v["holm_m"] == 3 for v in ht)
    assert not all(v["rejected"] for v in ht)                 #: the near-equal pair is not distinguished
    assert all(v["status"] == "descriptive_only" or "serial gatekeeping" in v.get("why", "")
               for k, v in d["H-N"].items() if not k.startswith("_"))


def test_the_quote_prices_every_session_from_its_parts():
    from stages.multi_operator_initialization import round2_quote as Q
    q = Q.quote(live=False)
    assert set(q["train"]) == set(R2.arm_names())
    for t in [q["prep"], *q["train"].values()]:
        assert t["cap_usd"] >= t["expected_usd"] > 0 and t["bound_minutes"] >= t["expected_minutes"]
    assert math.isclose(q["funding"]["need_total_usd"],
                        q["prep"]["cap_usd"] + sum(t["cap_usd"] for t in q["train"].values()) + 4 * 1.0, abs_tol=1e-3)
    g = q["storage"]["gib"]
    assert g["sequential_peak"] < g["two_parallel_peak"] < g["three_parallel_peak"]
    assert q["schedules"]["recommended"] == "sequential_one_gpu"


@pytest.mark.skipif(not _table_here(), reason="FAA's FFN score table is a local artifact of the dev box")
def test_the_dev_box_q8_check_reads_the_arm_s_neurons_inside_q8_s(tmp_path):
    """A width-only-shaped init cut from a synthetic Q8 file (its tensors at the arm's neuron positions) passes; one
    changed element fails. Shapes are the real ones for two blocks only, so the check reads the real kept lists."""
    import torch
    from safetensors.torch import save_file
    from stages.multi_operator_initialization import structure as ST
    arm = R2.arm_names()[0]                               #: width-only: block j is root block j
    sel = C.read_json(C.REPO / C.rel(R2S.selection_path()))
    mine = R2S.kept_lists(sel, arm)
    q8 = ST.kept_neurons(ST.ffn_scores(), 4480)
    g = torch.Generator().manual_seed(1)
    q8t, init = {}, {}
    hid = 4
    for r in range(36):
        b = f"model.layers.{r}."
        for t in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                  "self_attn.o_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                  "input_layernorm.weight", "post_attention_layernorm.weight"):
            q8t[b + t] = torch.randn(3, generator=g)
            init[b + t] = q8t[b + t].clone()
        pos = {n: i for i, n in enumerate(q8[r])}
        idx = torch.tensor([pos[n] for n in mine[r]])
        q8t[b + "mlp.gate_proj.weight"] = torch.randn(4480, hid, generator=g)
        q8t[b + "mlp.up_proj.weight"] = torch.randn(4480, hid, generator=g)
        q8t[b + "mlp.down_proj.weight"] = torch.randn(hid, 4480, generator=g)
        init[b + "mlp.gate_proj.weight"] = q8t[b + "mlp.gate_proj.weight"][idx].clone()
        init[b + "mlp.up_proj.weight"] = q8t[b + "mlp.up_proj.weight"][idx].clone()
        init[b + "mlp.down_proj.weight"] = q8t[b + "mlp.down_proj.weight"][:, idx].clone()
    for t in ("model.embed_tokens.weight", "model.norm.weight"):
        q8t[t] = torch.randn(5, generator=g)
        init[t] = q8t[t].clone()
    save_file(q8t, str(tmp_path / "q8.safetensors"))
    save_file(init, str(tmp_path / "init.safetensors"))
    ok = R2.dev_box_q8_check(arm, tmp_path / "init.safetensors", tmp_path / "q8.safetensors")
    assert all(ok[k]["equal"] for k in ("attention_equals_faa_q8", "ffn_neurons_equal_faa_q8",
                                        "outside_blocks_equal_faa_q8"))
    init["model.layers.5.mlp.up_proj.weight"][0, 0] += 1.0
    save_file(init, str(tmp_path / "init.safetensors"))
    bad = R2.dev_box_q8_check(arm, tmp_path / "init.safetensors", tmp_path / "q8.safetensors")
    assert not bad["ffn_neurons_equal_faa_q8"]["equal"] and bad["attention_equals_faa_q8"]["equal"]
