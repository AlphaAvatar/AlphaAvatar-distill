"""Module-output supervision (study MOS, maintainer brief 2026-12-26): the design and the evidence it binds, the
expected plan and its classified difference from FAA's Q24 plan, the coefficient's rule, the freeze and the plans'
refusal while it is not frozen, the issue checks, the diagnostic driver end to end on tiny CPU models with its
analysis, and the registered analysis on the sealed Q24 sets -- all at $0 on the dev box. Nothing here writes a real
record: every write goes to a temporary directory. CPU results never stand for the GPU diagnostic (memory, step time,
real-model numerics are its to measure)."""
from __future__ import annotations

import copy
import json
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1", "tests/training"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.depth_merge import plan as PL  # noqa: E402
from stages.module_output_supervision import common as C  # noqa: E402
from stages.module_output_supervision import diagnostic as G  # noqa: E402
from stages.module_output_supervision import plans as P  # noqa: E402


def _j(p):
    return json.loads(Path(p).read_text())


# ---- the design and its evidence -------------------------------------------------------------------------------------

def test_the_design_is_its_derivation_and_states_the_scope():
    from stages.module_output_supervision import design as D
    assert D.design_problems() == []
    d = _j(C.DESIGN)
    a = d["arms"][C.arm()]
    assert a["module_output"]["config"]["weight"] is None and "NOT FROZEN" in a["module_output"]["status"]
    assert a["initialization"]["model_safetensors_sha256"].startswith("1d37d5f9")
    assert d["training"]["coefficient"]["status"] == "NOT FROZEN"
    assert d["analysis"]["comparisons"] == [[C.arm(), "faa_ffn3200_q24"]]
    assert "pre_recovery" not in d["evaluation"]["models"] and "not_planned" in d["evaluation"]
    assert "per_arm_report" not in d["evaluation"]
    assert d["evaluation"]["protocol"] == _j(C.source_path("design"))["evaluation"]["protocol"]
    assert d["diagnostic"]["batches"]["same_as_v3_mse"] is True
    assert [b["kd_total"] for b in d["diagnostic"]["batches"]["block_indices"]] == [4584, 3481, 5028, 2764, 6106,
                                                                                    900, 4016, 6381]
    assert d["diagnostic"]["engineering"]["worst_case"]["kd_rows"] == [7971, 7971]


def test_the_committed_evidence_binds_the_init_final_and_sealed_sets():
    e = _j(C.RESULTS / "mos_evidence.json")
    assert e["ok"] and not e["problems"]
    assert e["initialization"]["equal"] and e["final"]["equal"] and e["training_run"]["equal"]
    sets = e["comparator"]["sets"]
    assert (sets["H-T"]["rescored_static_correct"], sets["H-N"]["rescored_static_correct"]) == (225, 208)
    assert sets["H-T"]["protocol_digest"].startswith("030ba2ac") and sets["H-N"]["protocol_digest"].startswith("fa184668")


# ---- the plans -------------------------------------------------------------------------------------------------------

def test_the_expected_plan_is_the_derivation_and_every_change_is_classified():
    assert P.check_expected() == []
    doc = _j(P.expected_path())
    assert doc["status"].startswith("EXPECTED") and doc["coefficient"]["status"] == "NOT FROZEN"
    u = doc["units"][0]
    assert u["config"]["loss"]["module_output"]["weight"] is None
    src = C.source_unit()
    assert u["config"]["lineage"] == src["config"]["lineage"] and u["initialization"] == src["initialization"]
    d = P.plan_diff(doc)
    assert d["ok"] and d["by_category"]["diagnostic"] == []
    assert all(l.startswith(("units.0.config.loss.module_output", "coefficient", "status"))
               for l in d["by_category"]["auxiliary_objective"])
    for k in ("schedule", "batch", "optim", "seed", "packing", "rung", "data_dir", "block_len", "trainable_patterns",
              "dtype", "autocast_bf16", "gradient_checkpointing", "teacher", "intervals", "checkpoint"):
        assert d["same_as_faa_q24"]["config_outside_declared"][k] is True, k
    assert all(d["same_as_faa_q24"]["loss_outside_module_output"].values())


def test_no_formal_plan_while_the_coefficient_is_not_frozen():
    assert C.frozen_coefficient() is None
    with pytest.raises(PL.PlanError, match="not frozen"):
        P.formal()
    assert any("not frozen" in x for x in P.formal_problems())


def _frozen_design(tmp_path, weight=1.7):
    rec = tmp_path / "coefficient.json"
    rec.write_text(json.dumps({"schema": G.COEFFICIENT_SCHEMA, "status": "FROZEN", "weight": weight}))
    d = copy.deepcopy(_j(C.DESIGN))
    d["training"]["coefficient"]["record"] = str(rec)        #: absolute: `root / abs` is abs
    return d, rec


def test_a_frozen_coefficient_derives_the_formal_plan_differing_in_the_coefficient_alone(tmp_path, monkeypatch):
    from stages.depth_merge import common as DC
    d, rec = _frozen_design(tmp_path)
    real = DC.design_of
    monkeypatch.setattr(DC, "design_of", lambda arm, design=None: d if arm == C.arm() else real(arm, design))
    doc = P.formal()
    assert doc["units"][0]["config"]["loss"]["module_output"]["weight"] == 1.7
    assert doc["coefficient"] == {"record": str(rec), "sha256": C.sha256_file(rec), "weight": 1.7, "status": "FROZEN"}
    assert "status" not in doc
    exp = _j(P.expected_path())
    a, b = P._flat(exp), P._flat(doc)
    moved = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))
    assert moved and all(any(k == x or k.startswith(x + ".") for x in P.FROZEN + ("design_sha256",)) for k in moved)
    with pytest.raises(PL.PlanError, match="frozen"):                #: an expected plan no longer derives
        P.expected()
    rec.write_text(json.dumps({"status": "FROZEN", "weight": None}))
    with pytest.raises(PL.PlanError, match="frozen positive"):
        P.formal()


def test_the_init_record_must_be_faas_q24_record():
    rec = _j(C.source_path("init_record"))
    assert P.init_problems(rec, C.source()["init_record"]) == []
    bad = copy.deepcopy(rec)
    bad["checkpoint"]["files_sha256"]["model.safetensors"] = "8ff9cf7d" + "0" * 56   #: the trained final
    assert any("untrained" in x for x in P.init_problems(bad, C.source()["init_record"]))
    assert P.init_problems(rec, "logs/elsewhere/init_record.json")


# ---- the coefficient's rule ------------------------------------------------------------------------------------------

def test_round_sig_rounds_half_up_to_two_digits():
    assert G.round_sig(2.8037) == 2.8 and G.round_sig(0.125) == 0.13 and G.round_sig(2.45) == 2.5
    assert G.round_sig(13.49) == 13.0 and G.round_sig(0.004449) == 0.0044
    for x in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(C.MOSError):
            G.round_sig(x)


def _gram(bb=100.0, aa=4.0, ff=9.0, af=1.0, ba=2.0, bf=3.0, x_minus_s=1e-8):
    xx = aa + ff + 2 * af
    return {"bb": bb, "aa": aa, "ff": ff, "af": af, "ba": ba, "bf": bf, "xx": xx, "bx": ba + bf,
            "x_minus_s": x_minus_s}


def _rows(**over):
    base = {"counts_total": {"nonfinite_target": 0, "zero_energy": 0, "nonfinite_energy": 0, "inverse_overflow": 0},
            "low_energy_error_share": {"attention": 0.02, "ffn": 0.03}, "single_unit_share_max": 0.001,
            "low_energy_gradient_share": {"attention": 0.05, "ffn": 0.04}}
    base.update(over)
    return base


def _batches(n=8, scale=None):
    out = []
    for k in range(n):
        g = _gram(bb=100.0 * (scale[k] if scale else 1.0))
        out.append({"step": k, "refused": None, "gram_whole": g, "geometry": G.geometry(g)})
    return out


def test_the_rule_gives_the_target_ratio_coefficient_when_every_criterion_passes():
    crit = C.round_doc()["diagnostic"]["suitability"]["criteria"]
    rule = C.round_doc()["diagnostic"]["coefficient_rule"]
    b = _batches()
    geo = b[0]["geometry"]
    assert geo["rho_aux"] == pytest.approx(15 ** 0.5 / 10) and geo["cancellation_ratio"] == pytest.approx(15 / 13)
    assert geo["cos_attention_ffn"] == pytest.approx(1 / 6)
    s = G.suitability(b, _rows(), crit)
    assert s["passed"], s["failed"]
    c = G.coefficient(b, rule, s)
    assert c["value"] == G.round_sig(0.25 / (15 ** 0.5 / 10)) == 0.65
    assert c["rho_at_value"]["median"] == pytest.approx(0.65 * 15 ** 0.5 / 10)


@pytest.mark.parametrize("over,fails", [
    ({"rows": {"low_energy_error_share": {"attention": 0.2, "ffn": 0.01}}}, "low_energy_error_share"),
    ({"rows": {"single_unit_share_max": 0.05}}, "single_unit_share"),
    ({"rows": {"low_energy_gradient_share": {"attention": 0.3, "ffn": 0.0}}}, "low_energy_gradient_share"),
    ({"rows": {"counts_total": {"zero_energy": 1}}}, "computable"),
    ({"scale": [1, 1, 1, 1, 1, 1, 1, 100]}, "batch_spread"),
    ({"af": -6.0}, "point_cancellation"),
    ({"x_minus_s": 1.0}, "linearity"),
    ({"refused": True}, "computable"),
])
def test_a_failed_criterion_gives_no_coefficient(over, fails):
    crit = C.round_doc()["diagnostic"]["suitability"]["criteria"]
    rule = C.round_doc()["diagnostic"]["coefficient_rule"]
    b = _batches(scale=over.get("scale"))
    if "af" in over or "x_minus_s" in over:
        for x in b:
            x["gram_whole"] = _gram(af=over.get("af", 1.0), x_minus_s=over.get("x_minus_s", 1e-8))
            x["geometry"] = G.geometry(x["gram_whole"])
    if over.get("refused"):
        b[3]["refused"] = {"message": "zero energy"}
    s = G.suitability(b, _rows(**over.get("rows", {})), crit)
    assert fails in s["failed"]
    c = G.coefficient(b, rule, s)
    assert c["value"] is None and "revision" in c["status"]


# ---- the issue checks ------------------------------------------------------------------------------------------------

def test_the_training_issue_refuses_while_lambda_is_not_frozen_and_the_diagnostic_is_ready():
    from stages.module_output_supervision import launch as L
    dev = {"free_bytes": 10 ** 12, "free_gib": 931}
    pos = {"account_pods": [], "account_volumes": []}
    t = L.train_ready(None, {"position": pos}, dev=dev)
    assert not t["ok"] and any("NOT FROZEN" in p for p in t["problems"])
    assert t["checks"]["formal_plan"] and t["checks"]["engineering"]
    dg = L.diag_ready(None, {"position": pos}, dev=dev)
    assert dg["ok"], dg["problems"]
    assert L.VARIANT.kinds == ("mos_diag", "mos_train") and L.VARIANT.train_kinds == {"mos_train": ("mos_q24",)}


def test_the_freeze_refuses_without_a_coefficient_and_never_rewrites(tmp_path, monkeypatch):
    root = tmp_path
    (root / C.rel(C.RESULTS)).mkdir(parents=True)
    with pytest.raises(C.MOSError, match="analyze"):
        G.freeze("maintainer 2026-12-27: freeze", root)
    (root / C.rel(C.RESULTS / G.RESULT)).write_text(json.dumps(
        {"coefficient": {"value": None, "status": "NO COEFFICIENT: ..."}, "report_status": "COMPLETE"}))
    with pytest.raises(C.MOSError, match="no coefficient"):
        G.freeze("maintainer 2026-12-27: freeze", root)


# ---- the driver end to end on tiny models (CPU) ----------------------------------------------------------------------

def _tiny(tmp_path):
    import torch
    from test_module_output import student, teacher
    from test_train import toy_blocks
    s = student()
    init_dir = tmp_path / "init"
    s.save_pretrained(init_dir, safe_serialization=True)
    ids, mask = toy_blocks(n=6, length=32)
    content = torch.ones_like(mask)
    return s, teacher(), (ids, mask, content), init_dir


def _tiny_design(blocks):
    from aadistill.training.train import prediction_mask, stream_block_indices
    d = copy.deepcopy(_j(C.DESIGN))
    ids, mask, content = blocks
    kd = prediction_mask(mask, "assistant", content).sum(1)
    steps = [0, 1]
    d["diagnostic"]["batches"]["steps"] = steps
    d["diagnostic"]["batches"]["block_indices"] = [
        {"step": s, "block_indices": [int(i) for i in stream_block_indices(6, 20260726, 2 * s, 2)]} for s in steps]
    d["diagnostic"]["engineering"].update(typical_steps=2, worst_case_steps=1,
                                          worst_case={"block_indices": [int(i) for i in kd.argsort(descending=True)[:2]]})
    return d


def _tiny_cfg(tmp_path):
    from test_module_output import cfg as mcfg, module_cfg

    def unit_config(weight, *, student_path, out_dir, module=True):
        c = mcfg(tmp_path / "cfg", module=module_cfg(weight if weight is not None else 1.0) if module else None,
                 gradient_checkpointing=True)
        c["seed"], c["out_dir"], c["student_path"] = 20260726, out_dir, student_path
        return c
    return unit_config


def test_the_driver_measures_every_registered_quantity_and_the_analysis_reads_it(tmp_path, monkeypatch):
    import torch
    from aadistill.training.train import Trainer
    from stages.module_output_supervision import design as D
    from stages.module_output_supervision import driver as DR
    from transformers import Qwen3ForCausalLM
    s, t, blocks, init_dir = _tiny(tmp_path)
    d = _tiny_design(blocks)
    monkeypatch.setattr(DR, "design", lambda: d)
    monkeypatch.setattr(D, "design_problems", lambda root=None: [])
    monkeypatch.setattr(DR, "unit_config", _tiny_cfg(tmp_path))
    monkeypatch.setattr(DR, "step_problems", lambda rec, step, dd: [] if rec else ["no record"])
    cfg = DR.unit_config(1.0, student_path=str(init_dir), out_dir=str(tmp_path / "diag"))
    tr = Trainer(cfg, s, blocks, None, teacher=t, device="cpu")
    DR.guard(tr)
    env = types.SimpleNamespace(student=s, teacher=t, train=blocks, init_dir=init_dir, trainer=tr,
                                identity={"student": "tiny"}, make_trainer=Trainer,
                                make_student=lambda: Qwen3ForCausalLM.from_pretrained(init_dir, dtype=torch.float32),
                                init_sha256=C.sha256_file(init_dir / "model.safetensors"))
    out, work = tmp_path / "out", tmp_path / "work"
    rep = DR.run(out, work, "cpu", DR.Status(tmp_path / "status"), "t", None, env=env)
    assert rep["status"] == "COMPLETE", rep
    assert rep["unchanged"]["parameters_equal"] and rep["unchanged"]["no_optimizer_step"]
    rec = _j(out / "module_output_supervision/records/step_00000.json")
    g = rec["gram"]["whole"]
    assert g["bb"] > 0 and g["xx"] > 0
    assert g["xx"] == pytest.approx(g["aa"] + g["ff"] + 2 * g["af"], rel=1e-5)     #: g_aux = g_A + g_F
    assert g["x_minus_s"] <= 1e-10 * g["xx"]
    assert rec["passes"]["base"]["module_points"] == [] and rec["passes"]["attention"]["module_points"] == ["attention"]
    assert all(v == 0 for c in rec["counts"].values() for v in c.values())
    eng = _j(out / "module_output_supervision/engineering.json")
    assert {k: v["status"] for k, v in eng["cases"].items()} == {
        "base_typical": "OK", "module_typical": "OK", "base_worst": "OK", "module_worst": "OK"}
    assert eng["cases"]["module_typical"]["steps"][0]["module"] > 0
    assert eng["cases"]["base_typical"]["module_host_buffer_bytes"] == 0
    root = tmp_path / "root"
    (root / C.rel(C.DESIGN)).parent.mkdir(parents=True)
    (root / C.rel(C.DESIGN)).write_text(json.dumps(d))
    (root / C.rel(C.ROUND)).write_text(C.ROUND.read_text())
    a = G.analyze(out, root)
    assert a["report_status"] == "COMPLETE" and len(a["batches"]) == 2
    geo = a["batches"][0]["geometry"]
    assert geo["rho_aux"] > 0 and geo["linearity_rel_error"] < 1e-4
    assert set(a["rows"]["by_point_layer"]) == {"attention", "ffn"} and a["rows"]["counts_total"]["zero_energy"] == 0
    assert "computable" not in a["suitability"]["failed"] and "linearity" not in a["suitability"]["failed"]
    assert set(a["engineering"]["cases"]) == {"base_typical", "module_typical", "base_worst", "module_worst"}


# ---- the registered analysis on the sealed Q24 sets ($0, dev box) ----------------------------------------------------

def test_the_registered_analysis_reads_one_pair_with_serial_gatekeeping(tmp_path):
    """The analysis end to end on real sealed sets: Q24's own sets standing in for the new arm (a same-set pair),
    so the pair is NOT_DISTINGUISHED with delta 0 and the non-thinking pair is descriptive only."""
    from stages.module_output_supervision import analysis as A
    cset = A.comparator_sets()
    if not all(p.is_dir() for p in cset.values()):
        pytest.skip("the sealed Q24 sets are not on this machine")
    ev = tmp_path / "evidence" / C.unit()
    for mode, sub in A.mode_dirs().items():
        (ev / sub).mkdir(parents=True)
        (ev / sub / "generations").symlink_to(cset[mode])
        (ev / sub / "completion.json").symlink_to(cset[mode].parent / "completion.json")
    doc = A.run(tmp_path / "evidence", tmp=tmp_path / "t")
    ht = doc["decision"]["H-T"][f"{C.arm()} - faa_ffn3200_q24"]
    hn = doc["decision"]["H-N"][f"{C.arm()} - faa_ffn3200_q24"]
    assert ht["status"] == "formal" and ht["delta"] == 0 and ht["verdict"] == "NOT_DISTINGUISHED"
    assert ht["holm_m"] == 1 and doc["decision"]["_rule"]["m"] == 1
    assert hn["status"] == "descriptive_only" and "serial gatekeeping" in hn["why"]
    assert doc["descriptive"]["H-T"][C.arm()]["static_core"]["correct"] == 225
