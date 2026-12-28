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

def _unfrozen(tmp_path, monkeypatch):
    """The world before the freeze (2026-12-26: the real tree is frozen): the design's coefficient record read as
    absent -- its path, which the plans carry, unchanged -- and no frozen coefficient. Nothing real is moved."""
    real = PL.arm_module_output
    absent = str(tmp_path / "absent" / "coefficient.json")

    def arm_module_output(d, arm, root=PL.REPO, *, expected=False):
        rel = d["training"]["coefficient"]["record"]
        d2 = copy.deepcopy(d)
        d2["training"]["coefficient"]["record"] = absent
        try:
            out = real(d2, arm, root, expected=expected)
        except PL.PlanError as exc:
            raise PL.PlanError(str(exc).replace(absent, rel)) from None
        if out is not None:
            out[1]["record"] = rel
        return out
    monkeypatch.setattr(PL, "arm_module_output", arm_module_output)
    monkeypatch.setattr(C, "frozen_coefficient", lambda root=None: None)


def test_the_expected_plan_is_the_derivation_and_every_change_is_classified(tmp_path, monkeypatch):
    #: frozen now: the expected plan no longer derives (refused, never a crash); the committed one is the plan the
    #: formal plan's difference is taken against
    assert any("derive the formal plan" in x for x in P.check_expected())
    assert _j(C.RESULTS / P.FORMAL_DIFF)["expected_plan"]["sha256"] == C.sha256_file(P.expected_path())
    _unfrozen(tmp_path, monkeypatch)
    assert P.check_expected() == []                                   #: before the freeze, its derivation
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


def test_no_formal_plan_while_the_coefficient_is_not_frozen(tmp_path, monkeypatch):
    _unfrozen(tmp_path, monkeypatch)
    with pytest.raises(PL.PlanError, match="not frozen"):
        P.formal()
    assert any("not frozen" in x for x in P.formal_problems())


def test_the_frozen_coefficient_stands_and_the_formal_plan_is_its_derivation():
    """2026-12-26 (maintainer, review of mos_numerics_20261226_170807): lambda frozen at 3.8 under rule revision r1
    from the eight-batch diagnostic; the formal plan its derivation, differing from FAA's Q24 unit in the declared
    leaves only; the sealed measurement and its NO COEFFICIENT unchanged."""
    rec = C.frozen_coefficient()
    assert rec["status"] == "FROZEN" and rec["weight"] == 3.8
    #: 2026-12-27 (MOI, maintainer brief): module_output.py gained the logical-position layer map, so MOS's own check
    #: refuses THIS tree -- for the implementation's identity alone (a sealed rho is applied only to the computation
    #: that measured it; MOS's kind is closed) -- while the record still stands for its sealed measurement under its
    #: own identity, the ordinary path bit for bit equal (multi_operator_initialization: coefficients.seed2_problems,
    #: compat.py). Nothing of MOS's records is re-stamped.
    bad = G.coefficient_problems()
    assert bad and all("identity" in x or "not the derivation of the sealed records" in x for x in bad)
    from stages.multi_operator_initialization import coefficients as MOIK
    assert MOIK.seed2_problems() == []
    assert rec["diagnostic"]["sha256"] == _j(C.REVISION)["sealed"]["analysis_sha256"]
    assert len(rec["rule_inputs"]["rho_per_batch"]) == 8 and rec["rule_inputs"]["target_ratio"] == 0.25
    assert "NO COEFFICIENT" in _j(C.RESULTS / G.RESULT)["coefficient"]["status"]
    assert all("does not stand on its diagnostic" in x for x in P.formal_problems())
    f = _j(P.formal_path())
    u = f["units"][0]
    assert u["config"]["loss"]["module_output"]["weight"] == 3.8 and u["seed"] == 20260726
    assert u["config"]["schedule"]["total_steps"] == 9701 and u["initialization"] == C.source_unit()["initialization"]
    d = _j(C.RESULTS / P.FORMAL_DIFF)
    assert d["versus_faa_q24"]["ok"] and d["versus_expected"]["only_frozen_leaves"]
    assert all(d["versus_faa_q24"]["same_as_faa_q24"]["loss_outside_module_output"].values())


def _refusal(check) -> list:
    """What a check says: its problems, or the refusal it raises."""
    try:
        return check()
    except PL.PlanError as exc:
        return [str(exc)]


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
    #: a frozen record whose diagnostic no longer stands funds no plan (`diagnostic.coefficient_problems`)
    monkeypatch.setattr(G, "coefficient_problems", lambda root=None: ["the diagnostic no longer derives: x"])
    with pytest.raises(PL.PlanError, match="does not stand"):
        P.formal()
    monkeypatch.setattr(G, "coefficient_problems", lambda root=None: [])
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

def test_the_training_issue_refuses_while_lambda_is_not_frozen_and_the_diagnostic_is_ready(tmp_path, monkeypatch):
    from stages.module_output_supervision import launch as L
    dev = {"free_bytes": 10 ** 12, "free_gib": 931}
    pos = {"account_pods": [], "account_volumes": []}
    #: frozen (the real tree): since 2026-12-27 (MOI) the training's checks refuse for the implementation's identity
    #: alone (module_output.py changed; MOS's kind is closed); the diagnostic refuses (a freeze ends it), never crashes
    t = L.train_ready(None, {"position": pos}, dev=dev)
    assert not t["ok"] and all("identity" in p or "not the derivation of the sealed records" in p
                               or "does not stand on its diagnostic" in p for p in t["problems"])
    assert set(k for k, v in t["checks"].items() if v) == {"coefficient", "formal_plan", "engineering"}
    #: the engineering steps are re-derived from the secured records wherever they are read (never a stamp)
    assert t["checks"]["engineering"] == L.engineering_problems()
    dg = L.diag_ready(None, {"position": pos}, dev=dev)
    assert not dg["ok"] and dg["checks"]["coefficient"] and dg["checks"]["expected_plan"]
    _unfrozen(tmp_path, monkeypatch)
    t = L.train_ready(None, {"position": pos}, dev=dev)
    assert not t["ok"] and any("NOT FROZEN" in p for p in t["problems"])
    assert t["checks"]["formal_plan"]
    dg = L.diag_ready(None, {"position": pos}, dev=dev)
    assert dg["ok"], dg["problems"]
    assert L.VARIANT.kinds == ("mos_diag", "mos_numerics", "mos_train")
    assert L.VARIANT.train_kinds == {"mos_train": ("mos_q24",)}


def test_the_freeze_refuses_without_a_coefficient_and_never_rewrites(tmp_path, monkeypatch):
    root = tmp_path
    (root / C.rel(C.RESULTS)).mkdir(parents=True)
    with pytest.raises(C.MOSError, match="analyze"):
        G.freeze("maintainer 2026-12-27: freeze", root)
    (root / C.rel(C.RESULTS / G.RESULT)).write_text(json.dumps(
        {"coefficient": {"value": 1.0, "status": "RULE VALUE"}, "report_status": "COMPLETE"}))
    with pytest.raises(C.MOSError, match="no longer derives"):        #: the stamps alone are never enough
        G.freeze("maintainer 2026-12-27: freeze", root)


# ---- the driver end to end on tiny models (CPU) ----------------------------------------------------------------------

def _tiny_blocks():
    import torch
    from test_train import toy_blocks
    ids, mask = toy_blocks(n=6, length=32)
    return ids, mask, torch.ones_like(mask)


def _tiny_design(blocks, inputs):
    from stages.module_output_supervision import design as D
    from test_module_output import cfg as mcfg, module_cfg
    d = copy.deepcopy(_j(C.DESIGN))
    ids, mask, content = blocks
    c = mcfg(Path("/tmp/unused"), module=module_cfg(1.0))
    c["seed"] = 20260726
    c["schedule"] = {**c["schedule"], "total_steps": 2}
    rb = D.registered_batches(ids, mask, content, c, 2, d["diagnostic"]["engineering"]["worst_case_rule"])
    d["diagnostic"]["batches"]["steps"] = [b["step"] for b in rb["batches"]]
    d["diagnostic"]["batches"]["n"] = 2
    d["diagnostic"]["batches"]["block_indices"] = rb["batches"]
    d["diagnostic"]["engineering"].update(typical_steps=2, worst_case_steps=1, worst_case=rb["worst_case"])
    d["diagnostic"]["inputs"] = inputs
    return d


#: the registered criteria relaxed for tiny models (a few rows per batch): only so that the rule gives a value the
#: counterexamples can try to freeze; never the registered thresholds
PERMISSIVE = {"low_energy_error_share_max": 1.0, "single_unit_share_max": 1.0, "low_energy_gradient_share_max": 1.0,
              "batch_spread_max": 1e9, "point_cancellation_min": 0.0, "linearity_max": 1e-3}


class Tiny:
    """A tiny CPU stand-in of the diagnostic's world: an init directory, a root holding the design and the round the
    driver and the analysis read, and a fresh environment per run (models, trainer, measured inputs)."""

    def __init__(self, tmp_path, monkeypatch, *, broken_teacher=None, broken_student=None, permissive=True):
        from stages.module_output_supervision import design as D
        from stages.module_output_supervision import driver as DR
        from test_module_output import student
        self.tmp, self.mp, self.DR = tmp_path, monkeypatch, DR
        self.broken_teacher, self.broken_student = broken_teacher, broken_student
        self.init_dir = tmp_path / "init"
        student().save_pretrained(self.init_dir, safe_serialization=True)
        self.blocks = _tiny_blocks()
        self.inputs = {"init_model_safetensors_sha256": C.sha256_file(self.init_dir / "model.safetensors"),
                       "pack_files_sha256": {"blocks.npz": "a" * 64}, "teacher_weights_sha256": {"t.safetensors": "b" * 64}}
        self.root = tmp_path / "root"
        (self.root / C.rel(C.DESIGN)).parent.mkdir(parents=True)
        self.write_design(_tiny_design(self.blocks, self.inputs))
        r = _j(C.ROUND)
        if permissive:
            r["diagnostic"]["suitability"]["criteria"].update(PERMISSIVE)
        (self.root / C.rel(C.ROUND)).write_text(json.dumps(r))
        monkeypatch.setattr(DR, "design", lambda: _j(self.root / C.rel(C.DESIGN)))
        monkeypatch.setattr(DR, "design_sha256", lambda: C.sha256_file(self.root / C.rel(C.DESIGN)))
        #: the pod has no pack at its repository path before the fetch: the driver must never read it there
        monkeypatch.setattr(D, "pack_rows", lambda root=None: (_ for _ in ()).throw(
            AssertionError("the driver read the pack at its repository path")))
        monkeypatch.setattr(D, "design_problems", lambda root=None: (_ for _ in ()).throw(
            AssertionError("the driver re-derived the design on the pod")))
        monkeypatch.setattr(DR, "unit_config", _tiny_cfg(tmp_path))

    def write_design(self, d):
        (self.root / C.rel(C.DESIGN)).write_text(json.dumps(d))

    def env(self):
        import torch
        from aadistill.training.train import Trainer
        from test_module_output import teacher
        from transformers import Qwen3ForCausalLM
        DR = self.DR

        def fresh():
            m = Qwen3ForCausalLM.from_pretrained(self.init_dir, dtype=torch.float32)
            if self.broken_student:
                self.broken_student(m)
            return m
        t = teacher()
        if self.broken_teacher:
            self.broken_teacher(t)
        s = fresh()
        cfg = DR.unit_config(1.0, student_path=str(self.init_dir), out_dir=str(self.tmp / "diag"))
        tr = Trainer(cfg, s, self.blocks, None, teacher=t, device="cpu")
        DR.guard(tr)
        return types.SimpleNamespace(student=s, teacher=t, train=self.blocks, init_dir=self.init_dir, trainer=tr,
                                     identity={"student": "tiny", "teacher": {"hidden_size": 32}},
                                     make_trainer=Trainer, make_student=fresh,
                                     inputs=dict(self.inputs), init_sha256=self.inputs["init_model_safetensors_sha256"])

    def run(self, run_id: str, *, resume=None, scr=None):
        """One attempt through the driver's real entry (``main``), its evidence at ``<scr>/store/out``."""
        scr = scr or self.tmp / run_id
        out = scr / "store" / "out"
        self.mp.setattr(self.DR, "_ENV", self.env())
        argv = ["--run-id", run_id, "--out", str(out), "--work", str(scr / "work"), "--status", str(scr / "status"),
                "--device", "cpu"] + (["--resume", str(resume)] if resume else [])
        code = self.DR.main(argv)
        return code, out


def _tiny_cfg(tmp_path):
    from test_module_output import cfg as mcfg, module_cfg

    def unit_config(weight, *, student_path, out_dir, module=True):
        c = mcfg(tmp_path / "cfg", module=module_cfg(weight if weight is not None else 1.0) if module else None,
                 gradient_checkpointing=True)
        c["seed"], c["out_dir"], c["student_path"] = 20260726, out_dir, student_path
        c["schedule"] = {**c["schedule"], "total_steps": 2}
        return c
    return unit_config


def test_the_driver_checks_the_fetched_packs_batches_and_never_the_repository_pack(tmp_path, monkeypatch):
    """The first real attempt (mos_diag_20261226_100626) stopped at its preflight: the driver re-derived the whole
    design on the pod, which read the pack at its repository path before the fetch. The driver now checks the
    batches the loaded pack gives (`Tiny` makes any read of the repository pack or any design re-derivation fail), and
    a pack whose batches are not the registered ones is refused."""
    w = Tiny(tmp_path, monkeypatch)
    code, out = w.run("mos_diag_pack")
    assert code == 0 and _report(out)["status"] == "COMPLETE"
    d = _j(w.root / C.rel(C.DESIGN))
    d["diagnostic"]["batches"]["block_indices"][1]["block_indices"] = [5, 4]
    w.write_design(d)
    code, out = w.run("mos_diag_pack2")
    err = _j(out / "module_output_supervision/error.json")["error"]
    assert code == 1 and "not the design's registered batches" in err


def _report(out):
    return _j(out / "module_output_supervision/report.json")


def test_the_driver_measures_every_registered_quantity_and_the_analysis_verifies_and_reads_it(tmp_path, monkeypatch):
    import numpy as np
    w = Tiny(tmp_path, monkeypatch)
    code, out = w.run("mos_diag_t1")
    rep = _report(out)
    assert code == 0 and rep["status"] == "COMPLETE", rep
    assert rep["unchanged"]["parameters_equal"] and rep["unchanged"]["no_optimizer_step"]
    assert rep["identity"] == G.expected_identity(w.root)
    rec = _j(out / "module_output_supervision/records/step_00000.json")
    assert rec["run_id"] == "mos_diag_t1" and rec["identity"] == rep["identity"]
    g = rec["gram"]["whole"]
    assert g["bb"] > 0 and g["xx"] == pytest.approx(g["aa"] + g["ff"] + 2 * g["af"], rel=1e-5)
    assert g["x_minus_s"] <= 1e-10 * g["xx"]
    assert rec["passes"]["base"]["module_points"] == [] and rec["passes"]["attention"]["module_points"] == ["attention"]
    z = np.load(out / "module_output_supervision" / rec["rows"]["file"])
    assert {k: z[k].dtype.name for k in ("e64", "err", "s2", "dot", "e32")} == {
        "e64": "float64", "err": "float64", "s2": "float64", "dot": "float64", "e32": "float32"}
    eng = _j(out / "module_output_supervision/engineering.json")
    assert {k: v["status"] for k, v in eng["cases"].items()} == dict.fromkeys(
        ("base_typical", "module_typical", "base_worst", "module_worst"), "OK")
    a = G.analyze(out, w.root)
    assert a["verification"]["ok"] and len(a["verification"]["files_sha256"]) == 2 * 3 + 2
    assert set(a["rows"]["by_point_layer"]) == {"attention", "ffn"} and a["coefficient"]["value"] is not None
    assert G.normalized(G.analyze(out, w.root)) == G.normalized(a)


def test_counterexample_records_of_another_design_or_implementation_are_never_analyzed(tmp_path, monkeypatch):
    w = Tiny(tmp_path, monkeypatch)
    _code, out = w.run("mos_diag_t1")
    G.analyze(out, w.root)                                           #: verifies under the design it was made under
    d = _j(w.root / C.rel(C.DESIGN))
    d["diagnostic"]["suitability"]["criteria"]["single_unit_share_max"] = 0.5      #: a later design
    w.write_design(d)
    with pytest.raises(C.MOSError, match="another identity"):
        G.analyze(out, w.root)
    d["diagnostic"]["suitability"]["criteria"]["single_unit_share_max"] = 1.0
    w.write_design(_tiny_design(w.blocks, w.inputs))                  #: back to the record's design
    G.analyze(out, w.root)
    p = out / "module_output_supervision/records/step_00001.json"
    rec = _j(p)
    rec["identity"]["implementation"]["files_sha256"]["src/aadistill/training/module_output.py"] = "0" * 64
    p.write_text(json.dumps(rec))                                     #: a record of another implementation
    with pytest.raises(C.MOSError, match="batch 1: made under another identity"):
        G.analyze(out, w.root)


def _freeze_in(root, out):
    a = G.analyze(out, root)
    G.write_analysis(a, root)
    return a


def test_counterexample_a_corrected_engineering_record_or_a_failed_report_freezes_and_issues_nothing(tmp_path,
                                                                                                      monkeypatch):
    w = Tiny(tmp_path, monkeypatch)
    _code, out = w.run("mos_diag_t1")
    _freeze_in(w.root, out)
    doc = G.freeze("maintainer 2026-12-27: freeze lambda", w.root)
    C.write_json(w.root / C.rel(C.COEFFICIENT), doc)
    assert G.coefficient_problems(w.root) == [] and doc["weight"] > 0
    ep, rp = out / "module_output_supervision/engineering.json", out / "module_output_supervision/report.json"
    eng_bytes, rep_bytes = ep.read_bytes(), rp.read_bytes()
    eng = json.loads(eng_bytes)
    eng["cases"]["module_worst"]["status"] = "OUT_OF_MEMORY"                       #: the record corrected to OOM
    ep.write_text(json.dumps(eng))
    rep = json.loads(rep_bytes)
    rep["engineering_sha256"] = C.sha256_file(ep)                                  #: and the report re-bound to it
    rp.write_text(json.dumps(rep))
    bad = G.coefficient_problems(w.root)
    assert any("not the four OK" in x for x in bad) and any("not the derivation" in x for x in bad)
    (w.root / C.rel(C.COEFFICIENT)).unlink()
    with pytest.raises(C.MOSError, match="not the four OK"):
        G.freeze("maintainer 2026-12-27: freeze lambda", w.root)
    ep.write_bytes(eng_bytes)
    rep = json.loads(rep_bytes)
    rep["status"] = "RUN_FAILED"                                                   #: the report turned failed
    rp.write_text(json.dumps(rep))
    with pytest.raises(C.MOSError, match="not COMPLETE"):
        G.freeze("maintainer 2026-12-27: freeze lambda", w.root)
    C.write_json(w.root / C.rel(C.COEFFICIENT), doc)
    assert any("not COMPLETE" in x for x in G.coefficient_problems(w.root))
    rp.write_bytes(rep_bytes)
    assert G.coefficient_problems(w.root) == []


def _revision_in(root, sealed: dict, proposal: float, resolved: bool = False) -> dict:
    """The real rule revision, bound to the tiny world's sealed analysis and its rule value (an absolute path is not
    needed: the revision binds by sha256)."""
    rv = _j(C.REVISION)
    rv["sealed"].update(analysis_sha256=C.sha256_file(root / C.rel(C.RESULTS / G.RESULT)),
                        design_sha256=sealed["design_sha256"])
    rv["coefficient"]["proposal"] = proposal
    #: the item as it stood before the real closure (2026-12-26): OPEN, no resolution; the tiny world closes its own
    item = rv["open_items"]["joint_split_consistency"]
    for k in ("resolution", "resolved_utc"):
        item.pop(k, None)
    item["status"] = "OPEN"
    if resolved:
        item.update(status="RESOLVED", resolution=DECISION)
    (root / C.rel(C.REVISION)).write_text(json.dumps(rv))
    return rv


DECISION = {"kind": "maintainer_decision", "decision": "test: closed on the recorded evidence",
            "decided_by": "maintainer (test)", "decided_utc": "2026-12-27"}


def _write_revised(root):
    from aadistill.training.train import _strict
    doc = G.revise(root)
    C.write_json(root / C.rel(C.RESULTS / G.R1_RESULT), _strict(doc))
    return doc


def test_the_rule_revision_reads_the_sealed_records_under_their_own_identity_and_gates_only_correctness(
        tmp_path, monkeypatch):
    import statistics
    w = Tiny(tmp_path, monkeypatch, permissive=False)              #: the registered thresholds: they may fail here
    _code, out = w.run("mos_diag_t1")
    sealed = _freeze_in(w.root, out)
    lam = G.round_sig(0.25 / statistics.median(b["geometry"]["rho_aux"] for b in sealed["batches"]))
    _revision_in(w.root, sealed, lam)
    doc = _write_revised(w.root)
    assert {k: v["passed"] for k, v in doc["hard_checks"].items()} == {
        "identity_and_evidence": True, "finite": True, "loss_definition": True, "reduction_weights_points_rows": True,
        "backward": None}
    assert set(doc["descriptive"]) == set(G.DESCRIPTIVE) and doc["sealed"]["conclusion"] == sealed["coefficient"]["status"]
    assert doc["coefficient"]["value"] == lam and doc["coefficient"]["agrees_with_proposal"]
    assert doc["joint_split"]["summary"]["forward_terms_bit_identical_every_batch"]
    assert doc["open_items"] == ["joint_split_consistency"] and doc["tree_identity"]["equal"]
    with pytest.raises(C.MOSError, match="open items not resolved"):  #: an open item refuses the freeze
        G.freeze("maintainer 2026-12-27: freeze lambda", w.root)
    _revision_in(w.root, sealed, lam, resolved=True)
    _write_revised(w.root)
    rec = G.freeze("maintainer 2026-12-27: freeze lambda", w.root)
    assert rec["weight"] == lam and rec["rule_revision"]["id"] == "r1" and rec["identity"] == sealed["identity"]
    C.write_json(w.root / C.rel(C.COEFFICIENT), rec)
    assert G.coefficient_problems(w.root) == []
    #: counterexample: this tree's implementation is no longer the measured one -- the sealed records still verify
    #: under their own identity, but their rho is never applied to the other computation
    real = w.DR.implementation_identity()
    other = copy.deepcopy(real)
    other["files_sha256"]["src/aadistill/training/module_output.py"] = "0" * 64
    monkeypatch.setattr(w.DR, "implementation_identity", lambda: other)
    again = G.revise(w.root)
    assert again["hard_checks"]["identity_and_evidence"]["passed"] and not again["tree_identity"]["equal"]
    assert any("never applied to another computation" in x for x in G.coefficient_problems(w.root))
    monkeypatch.setattr(w.DR, "implementation_identity", lambda: real)
    #: counterexample: a later design never re-stamps the sealed records as its own
    d = _j(w.root / C.rel(C.DESIGN))
    d["diagnostic"]["suitability"]["criteria"]["single_unit_share_max"] = 0.5
    w.write_design(d)
    with pytest.raises(C.MOSError, match="not the sealed measurement's"):
        G.revise(w.root)
    w.write_design(_tiny_design(w.blocks, w.inputs))
    #: counterexample: the sealed analysis rewritten is not the one the revision binds
    sp = w.root / C.rel(C.RESULTS / G.RESULT)
    kept = sp.read_bytes()
    sp.write_text(json.dumps({**json.loads(kept), "computed_utc": "2026-12-27T00:00:00Z"}))
    with pytest.raises(C.MOSError, match="not the sealed analysis the revision binds"):
        G.revise(w.root)
    sp.write_bytes(kept)
    assert G.coefficient_problems(w.root) == []


def test_an_open_item_closes_only_with_a_recorded_basis_never_by_deletion_or_a_bare_status(tmp_path, monkeypatch):
    import statistics
    w = Tiny(tmp_path, monkeypatch)
    _code, out = w.run("mos_diag_t1")
    sealed = _freeze_in(w.root, out)
    lam = G.round_sig(0.25 / statistics.median(b["geometry"]["rho_aux"] for b in sealed["batches"]))
    rv = _revision_in(w.root, sealed, lam)
    rec = w.root / "logs/numerics_report.json"
    rec.parent.mkdir(parents=True, exist_ok=True)
    m1 = w.root / "logs/m1.json"
    m1.write_text(json.dumps({"run_id": "mos_numerics_t", "repeats": []}))
    rec.write_text(json.dumps({"run_id": "mos_numerics_t", "status": "COMPLETE",
                               "files_sha256": {"m1.json": C.sha256_file(m1)}}))
    good = {"kind": "measurement", "run_id": "mos_numerics_t", "record": "logs/numerics_report.json",
            "sha256": C.sha256_file(rec), "reading": "test: the reading that resolves it"}
    bound = {**good, "files": {"logs/m1.json": C.sha256_file(m1)}}

    def freeze_with(items):
        doc = copy.deepcopy(rv)
        doc["open_items"] = items
        (w.root / C.rel(C.REVISION)).write_text(json.dumps(doc))
        _write_revised(w.root)
        try:
            G.freeze("maintainer 2026-12-27: freeze lambda", w.root)
            return None
        except C.MOSError as exc:
            return str(exc)
    item = rv["open_items"]["joint_split_consistency"]
    for items, why in (({}, "is missing"),
                       ({"joint_split_consistency": {}}, "empty or non-object"),
                       ({"joint_split_consistency": {**item, "status": "DONE"}}, "neither OPEN nor RESOLVED"),
                       ({"joint_split_consistency": {**item, "status": "RESOLVED"}}, "without a resolution"),
                       ({"joint_split_consistency": {**item, "status": "RESOLVED", "resolution": "ok"}},
                        "without a resolution"),
                       ({"joint_split_consistency": {**item, "status": "RESOLVED",
                                                     "resolution": {**DECISION, "decision": " "}}}, "text is empty"),
                       ({"joint_split_consistency": {**item, "status": "RESOLVED",
                                                     "resolution": {**DECISION, "decided_utc": "soon"}}}, "UTC date"),
                       ({"joint_split_consistency": {**item, "status": "RESOLVED",
                                                     "resolution": {**good, "sha256": "0" * 64}}}, "not the bytes"),
                       ({"joint_split_consistency": {**item, "status": "RESOLVED",
                                                     "resolution": {**good, "run_id": "another"}}}, "names run"),
                       ({"joint_split_consistency": {**item, "status": "RESOLVED",
                                                     "resolution": {**good, "record": "logs/none.json"}}},
                        "not in the tree"),
                       ({"joint_split_consistency": {**item, "status": "RESOLVED",
                                                     "resolution": {"kind": "vote"}}}, "neither a maintainer"),
                       #: the files a measurement binds: their bytes, and exactly the ones its record binds
                       ({"joint_split_consistency": {**item, "status": "RESOLVED", "resolution": {
                           **bound, "files": {"logs/m1.json": "0" * 64}}}}, "with the bytes the resolution binds"),
                       ({"joint_split_consistency": {**item, "status": "RESOLVED", "resolution": {
                           **bound, "files": {"logs/numerics_report.json": C.sha256_file(rec)}}}},
                        "not the ones the measurement record binds"),
                       ({"joint_split_consistency": {**item, "status": "RESOLVED", "resolution": {**bound, "files": {}}}},
                        "non-empty map")):
        got = freeze_with(items)
        assert got is not None and why in got, (why, got)
    for res in (DECISION, good, bound):                              #: either basis closes it; no threshold added
        assert freeze_with({"joint_split_consistency": {**item, "status": "RESOLVED", "resolution": res}}) is None
    #: the revised analysis states what resolved the GPU half of the backward check
    assert G.revise(w.root)["hard_checks"]["backward"]["gpu"].startswith("RESOLVED by measurement mos_numerics_t")


def test_the_revisions_hard_checks_fail_on_a_wrong_value_weight_point_or_row_set(tmp_path, monkeypatch):
    import numpy as np
    w = Tiny(tmp_path, monkeypatch)
    _code, out = w.run("mos_diag_t1")
    recs, npz, _rep = G._sealed_records(out, _j(w.root / C.rel(C.DESIGN)))
    assert G.loss_definition(recs, npz, 32)["passed"] and G.reduction_checks(recs)["passed"]

    def broken(f):
        r = copy.deepcopy(recs)
        f(r[0]["passes"])
        return r
    t0 = recs[0]["terms"][0]
    bad_value = broken(lambda P: P["aux"]["module_by_term"].__setitem__(t0, P["aux"]["module_by_term"][t0] * 1.001))
    assert not G.loss_definition(bad_value, npz, 32)["passed"]       #: a value off the formula by 1e-3
    for f, why in ((lambda P: P["attention"].__setitem__("module_sum", 2 * P["attention"]["module_sum"]),
                    "weights 1 / (P L_p)"),                          #: one point weighted as if alone (1 / L)
                   (lambda P: P["ffn"].__setitem__("module_points", ["attention", "ffn"]), "built"),
                   (lambda P: P["aux"].__setitem__("module_total", P["aux"]["module_total"] - 1), "KD rows"),
                   (lambda P: P["attention"].__setitem__("ce_sum", 1.0), "CE / KD"),
                   (lambda P: P["ffn"]["module_by_term"].__setitem__(
                       next(iter(P["ffn"]["module_by_term"])), 0.5), "not the whole term's")):
        got = G.reduction_checks(broken(f))
        assert not got["passed"] and any(why in x for x in got["problems"]), (why, got)
    z = [dict(x) for x in npz]
    z[0]["e64"] = np.where(np.arange(z[0]["e64"].shape[1]) == 0, 0.0, z[0]["e64"])
    assert not G.loss_definition(recs, z, 32)["passed"]                 #: a zero energy is never a pass


def test_the_committed_revised_analysis_binds_this_revision_and_the_sealed_analysis():
    a, rv = _j(C.RESULTS / G.R1_RESULT), _j(C.REVISION)
    assert a["revision"] == {"path": C.rel(C.REVISION), "sha256": C.sha256_file(C.REVISION), "id": rv["id"]}
    assert a["sealed"]["sha256"] == rv["sealed"]["analysis_sha256"] == C.sha256_file(C.RESULTS / G.RESULT)
    assert a["sealed"]["identity"]["design_sha256"] == rv["sealed"]["design_sha256"] == C.sha256_file(C.DESIGN)
    assert a["coefficient"]["value"] == rv["coefficient"]["proposal"] == 3.8
    assert "NO COEFFICIENT" in _j(C.RESULTS / G.RESULT)["coefficient"]["status"]   #: the sealed conclusion stands
    assert all(a["hard_checks"][k]["passed"] for k in ("identity_and_evidence", "finite", "loss_definition",
                                                        "reduction_weights_points_rows"))
    assert a["open_items"] == sorted(k for k, v in rv["open_items"].items() if v["status"] != "RESOLVED") == []
    #: the item resolved by the measurement (its report, run and files bound); frozen on this analysis
    res = rv["open_items"]["joint_split_consistency"]["resolution"]
    assert res["kind"] == "measurement" and res["run_id"] == "mos_numerics_20261226_170807" and len(res["files"]) == 3
    assert G.closure_problems(res) == [] and a["hard_checks"]["backward"]["gpu"].startswith("RESOLVED by measurement")
    assert C.frozen_coefficient()["diagnostic_r1"]["sha256"] == C.sha256_file(C.RESULTS / G.R1_RESULT)


def test_the_review_plan_is_the_expected_plan_with_the_proposal_in_the_coefficient_leaves_and_issues_nothing(
        tmp_path, monkeypatch):
    from stages.depth_merge import common as DC
    from stages.module_output_supervision import launch as L
    #: frozen now: the review plan no longer derives (the formal plan does); the test reads it in the world before
    assert any("derive the formal plan" in str(x) for x in _refusal(P.check_review))
    _unfrozen(tmp_path, monkeypatch)
    assert P.check_review() == []
    doc = _j(P.review_path())
    assert doc["units"][0]["config"]["loss"]["module_output"]["weight"] == 3.8 and doc["status"].startswith("REVIEW")
    moved = P._moved(_j(P.expected_path()), doc)
    assert moved and all(m["in_frozen_leaves"] for m in moved)
    assert P.plan_diff(doc)["ok"]
    assert P.review_path() != P.formal_path()
    with pytest.raises(PL.PlanError, match="not frozen"):
        P.formal()
    t = L.train_ready(None, {"position": {"account_pods": [], "account_volumes": []}},
                      dev={"free_bytes": 10 ** 12, "free_gib": 931})
    assert not t["ok"] and any("NOT FROZEN" in p for p in t["problems"])
    #: what the freeze at the proposal changed: the committed formal plan (frozen 2026-12-26) against the review
    #: plan and the expected plan -- the coefficient's leaves only
    formal = _j(P.formal_path())
    assert {m["leaf"] for m in P._moved(doc, formal)} == {"status", "coefficient.status", "coefficient.sha256",
                                                           "coefficient.proposal.path", "coefficient.proposal.sha256"}
    assert {m["leaf"] for m in P._moved(_j(P.expected_path()), formal)} == {
        "status", "coefficient.status", "coefficient.sha256", "coefficient.weight",
        "units.0.config.loss.module_output.weight"}
    del DC


# ---- the numerics check's driver end to end on tiny models (CPU) ----------------------------------------------------

def _tiny_numerics(w, monkeypatch, *, bf16: bool):
    """The check registered for the tiny world (its second batch, a 16-position cut), and the registered precision
    bfloat16 autocast on CPU when ``bf16`` (the real unit's); the driver's real entry (`main`) runs it."""
    from aadistill.training.train import prediction_mask
    from stages.module_output_supervision import numerics_driver as ND
    d = copy.deepcopy(_j(C.NUMERICS))
    b = _j(w.root / C.rel(C.DESIGN))["diagnostic"]["batches"]["block_indices"][1]
    n = 16
    ids, mask, content = w.blocks
    rows = [int(prediction_mask(mask[i:i + 1, :n], "assistant", content[i:i + 1, :n]).sum()) for i in b["block_indices"]]
    assert all(rows)
    d["batch"] = {"step": b["step"], "block_indices": b["block_indices"], "kd_total": b["kd_total"]}
    d["m2"]["cut"].update(positions=[0, n], kd_rows=rows, kd_total=sum(rows))
    #: the tiny model's own trainable set (the driver refuses one the resource plan was not derived for)
    d["resources"]["inputs"]["trainable_fp32_bytes"]["value"] = sum(
        q.numel() * q.element_size() for _n, q in w.DR.named_trainable(w.env().trainer))
    p = w.tmp / "numerics.json"
    p.write_text(json.dumps(d))
    monkeypatch.setattr(C, "NUMERICS", p)
    if bf16:
        real = w.DR.unit_config
        monkeypatch.setattr(w.DR, "unit_config", lambda *a, **k: {**real(*a, **k), "autocast_bf16": True})

    def run(run_id, *extra, store="disk"):
        """The driver's real entry with the arguments the session gives it on the pod (`depth_merge.session.command`):
        ``--out`` the launch's evidence directory and ``--status`` its status file, inside a local pod
        (`depth_merge.tests.gate_harness`), so the runner's teardown gate can be run on what it wrote."""
        from shared import study_engineering as SE
        from stages.depth_merge.tests.gate_harness import LocalPod, pod_path
        from stages.module_output_supervision import launch as L
        launch = L.launch_spec(L.NUMERICS, minutes=10)
        pod = LocalPod(w.tmp / run_id / "pod")
        out, status = pod_path(pod, SE.evidence_dir(launch, run_id)), pod_path(pod, launch.status())
        monkeypatch.setattr(ND, "_ENV", w.env())
        code = ND.main(["--run-id", run_id, "--out", str(out), "--work", str(w.tmp / run_id / "work"),
                        "--status", str(status), "--device", "cpu", "--grad-store", store, *extra])
        run.last = types.SimpleNamespace(launch=launch, pod=pod, status=status)
        return code, out
    return ND, run


def _teardown(monkeypatch, run, run_id, scr):
    """The runner's teardown decision on the run's real output: the gate (`reasoning_inheritance.launch.
    products_secured`: the listing, the pull, the final sha256 check, `report_secured`; only the pod's shell and the
    copy are local, `gate_harness`) and then `artifact_gate.evaluate_teardown` on the state the runner builds from it
    (`session_runner.collect_and_teardown`: the collector's archive and manifest checks, which this test does not
    exercise, set as passed). Returns (gate ok, why, the decision, the terminal marker the secured status holds)."""
    from aadistill.infrastructure.artifact_gate import evaluate_teardown
    from stages.depth_merge.tests.gate_harness import teardown_gate
    ok, why, _ctx = teardown_gate(monkeypatch, run.last.launch, run_id, run.last.pod, scr)
    secured = (scr / "store" / "driver.status").read_text() if (scr / "store" / "driver.status").is_file() else ""
    terminal = "ALL_DONE" if "MARKER:ALL_DONE" in secured else "RUN_FAILED" if "MARKER:RUN_FAILED" in secured else None
    done = terminal == "ALL_DONE"                                 #: the runner's `terminal == success`
    state = {"training_complete": done, "evaluation_complete": done, "artifact_manifest_created": True,
             "required_files_present": True, "final_streams_quiescent": True, "archive_created": True,
             "archive_contents_verified": True, "transfer_complete": True, "local_hashes_verified": True,
             "checkpoint_hashes_matched": True, "required_products_secured": bool(ok), "report_inputs_verified": True}
    decision = evaluate_teardown(state, emergency_budget=not done,
                                 emergency_reason="" if done else f"a blocking stage failed ({terminal})",
                                 incomplete_event_streams=(), streams_at_risk=())
    return ok, why, decision, terminal


def _module_passes(rec):
    return {k: v["local_reference"] for k, v in rec["passes"].items() if k != "base"}


def test_the_numerics_check_runs_its_three_readings_through_the_real_entry(tmp_path, monkeypatch):
    """The driver's real entry into the pod paths the session gives it, then the runner's real teardown gate on its
    output. Before the fix the check wrote its report only at ``module_output_supervision_numerics/report.json``; the
    gate (`report_secured`) reads the session level ``report.json``, so a COMPLETE run would have been held at
    ``required_products_secured`` -- no emergency path for a run that succeeded -- until the watchdog's hard cap.
    The mutation at the end restores that layout and must be refused exactly so."""
    from stages.module_output_supervision import launch as L
    w = Tiny(tmp_path, monkeypatch)
    ND, run = _tiny_numerics(w, monkeypatch, bf16=True)
    code, out = run("mos_numerics_t1")
    o = ND.out_dir(out)
    rep = _j(o / "report.json")
    assert code == 0 and rep["status"] == "COMPLETE", (rep, (o / "error.json").read_text() if (o / "error.json").exists()
                                                       else "")
    #: the two-place report (`driver.write_report`'s convention), the same bytes
    assert (out / "report.json").read_bytes() == (o / "report.json").read_bytes()
    assert "MARKER:ALL_DONE" in run.last.status.read_text()
    ok, why, decision, terminal = _teardown(monkeypatch, run, "mos_numerics_t1", tmp_path / "scr")
    assert ok and terminal == "ALL_DONE", why
    assert decision.allowed and not decision.emergency and decision.failed_check is None
    assert L.numerics_completion(tmp_path / "scr" / "store" / "out") == {}          #: the secured copy
    assert L.numerics_completion(out) == {}
    #: COMPLETE is the measurement's completion; the local reference's outcome is listed beside it, never folded in
    assert rep["local_reference_passed"] == {"m1_repeat_1": True, "m1_repeat_2": True, "m2_float32": True,
                                             "m2_registered": True, "all": True}
    #: the mutation: the layout before the fix (no session level report) -- refused, and the decision holds the pod
    (out / "report.json").unlink()
    ok2, why2, decision2, terminal2 = _teardown(monkeypatch, run, "mos_numerics_t1", tmp_path / "scr2")
    assert not ok2 and "not all finished work is secured" in why2 and terminal2 == "ALL_DONE"
    assert not decision2.allowed and not decision2.emergency and decision2.failed_check == "required_products_secured"
    assert L.numerics_completion(tmp_path / "scr2" / "store" / "out") == {
        "session_report": "the session level report.json is missing or not the check's report"}
    m1, m2 = _j(o / "m1.json"), _j(o / "m2.json")
    #: M1: the registered computation twice -- deterministic on CPU, so the repeats agree exactly
    assert all(v == 0.0 for v in m1["repeats"][1]["readings"]["whole"]["relative_difference"].values())
    #: the local reference: every term of every module pass of every measurement within its derived bound
    for rec in (*m1["repeats"], m2["float32"], m2["registered"]):
        for k, lr in _module_passes(rec).items():
            assert lr["all_ok"] and lr["terms_observed"] == lr["terms_expected"] > 0, (k, lr)
    assert m2["registered"]["passes"]["aux"]["local_reference"]["max_ulp"] <= 1      #: the bfloat16 path
    assert all(m2["teacher_targets_bit_identical_between_precisions"].values())
    f32 = m2["float32"]["passes"]["aux"]["precision"]
    assert not f32["matmul_allow_tf32"] and f32["float32_matmul_precision"] == "highest"
    assert m2["float32"]["readings"]["whole"]["linearity_rel_error"] < 1e-5
    assert m2["registered"]["readings"]["whole"]["relative_difference"]["base"] > 0      #: bf16 against fp32
    if rep["attention_implementation"]["student"] == "sdpa":            #: the kernels the joint pass ran
        for rec in (*m1["repeats"], m2["float32"], m2["registered"]):
            assert rec["passes"]["aux"]["sdpa"] and any("scaled_dot_product" in k for k in rec["passes"]["aux"]["sdpa"])
    assert rep["unchanged"]["parameters_equal"] and rep["unchanged"]["no_optimizer_step"]
    assert rep["unchanged"]["trainers"] == 3
    lr = _j(o / "local_reference.json")
    assert set(lr["m1"]) == {"repeat_1", "repeat_2"} and set(lr["m2"]) == {"float32", "registered"}


@pytest.mark.parametrize("how", ["stopped", "failed", "refused_resume"])
def test_a_stopped_or_failed_check_keeps_its_own_terminal_state_through_the_teardown(tmp_path, monkeypatch, how):
    """Every terminal path writes this attempt's real state at both places and ends in RUN_FAILED, never ALL_DONE:
    a deadline stop after M1's first repeat (STOPPED_DEADLINE), an exception after M1 (FAILED, its error, M1's
    record kept and secured), a refused ``--resume`` before any measurement (FAILED). The runner's gate refuses
    ``required_products_secured`` for each (the driver is not done) and the decision is the emergency teardown that
    records the loss -- the pod is deleted, never held, and the closeout reads RUN_FAILED and an unfinished report."""
    from stages.module_output_supervision import launch as L
    w = Tiny(tmp_path, monkeypatch)
    ND, run = _tiny_numerics(w, monkeypatch, bf16=False)
    extra, want = (), {"stopped": "STOPPED_DEADLINE", "failed": "FAILED", "refused_resume": "FAILED"}[how]
    if how == "stopped":
        extra = ("--session-deadline-utc", "2020-01-01T00:00:00Z")      #: past: no room after the first repeat
    elif how == "failed":
        monkeypatch.setattr(ND, "cut_trainer", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("cut failed")))
    else:
        extra = ("--resume", str(tmp_path / "earlier"))
    code, out = run(f"mos_numerics_{how}", *extra)
    o = ND.out_dir(out)
    rep = _j(o / "report.json")
    assert code == 1 and rep["status"] == want and rep["run_id"] == f"mos_numerics_{how}"
    assert (out / "report.json").read_bytes() == (o / "report.json").read_bytes()
    marks = run.last.status.read_text()
    assert "MARKER:RUN_FAILED" in marks and "MARKER:ALL_DONE" not in marks and "NUMERICS_COMPLETE" not in marks
    if how == "stopped":
        assert "MARKER:STOPPED_DEADLINE" in marks and "no room" in rep["why"] and not (o / "m1.json").exists()
    elif how == "failed":
        assert "cut failed" in rep["error"] and (o / "m1.json").is_file() and (o / "error.json").is_file()
        assert rep["identity"] and rep["environment"]                    #: the partial report, not a blank one
    else:
        assert "takes over nothing" in rep["error"]
    scr = tmp_path / "scr"
    ok, why, decision, terminal = _teardown(monkeypatch, run, f"mos_numerics_{how}", scr)
    assert not ok and "driver done: False" in why and terminal == "RUN_FAILED"
    assert decision.allowed and decision.emergency and decision.failed_check == "training_complete"
    got = L.numerics_completion(scr / "store" / "out")
    assert got["report"] == f"the report is {want!r}, not COMPLETE"
    if how == "failed":
        assert (scr / "store" / "out" / ND.OUT_DIR / "m1.json").is_file()      #: the finished part secured


def test_a_defect_applied_in_every_pass_keeps_fp32_linearity_and_only_the_local_reference_sees_it(tmp_path,
                                                                                                    monkeypatch):
    """The revised scope (numerics.json :: m2.scope): a small float32 linearity never shows the implementation
    correct -- a wrong scale in the term's backward, the same in every pass, keeps the passes additive."""
    from aadistill.training import module_output as MO
    w = Tiny(tmp_path, monkeypatch)
    ND, run = _tiny_numerics(w, monkeypatch, bf16=False)
    real = MO._ModuleRowError.backward

    def scaled(ctx, grad_out):
        g = real(ctx, grad_out)
        return (g[0] * 1.01,) + tuple(g[1:])
    monkeypatch.setattr(MO._ModuleRowError, "backward", staticmethod(scaled))
    code, out = run("mos_numerics_t2")
    o = ND.out_dir(out)
    assert code == 0
    m2 = _j(o / "m2.json")
    assert m2["float32"]["readings"]["whole"]["linearity_rel_error"] < 1e-5
    for k, lr in _module_passes(m2["float32"]).items():
        assert not lr["all_ok"] and all(t["rows_equal"] and t["scale_ok"] and not t["gradient_ok"]
                                        for t in _j(o / "local_reference.json")["m2"]["float32"][k]["terms"])


def test_the_numerics_check_refuses_an_unread_or_short_host_and_a_registration_off_the_design(tmp_path,
                                                                                               monkeypatch):
    from stages.module_output_supervision import numerics_driver as ND
    d = _j(C.NUMERICS)
    need = int(d["resources"]["plan"]["host_need_bytes"])
    ok = {"problems": [], "limit_bytes": 2 * need, "current_bytes": need, "headroom_bytes": need}
    assert ND.host_memory_problems({**ok, "headroom_bytes": None}, d)
    assert ND.host_memory_problems({**ok, "headroom_bytes": need - 1, "current_bytes": need + 1}, d)
    assert ND.host_memory_problems(ok, d) == []
    assert ND.design_problems() == [] and ND.dev_box_cut_problems() == []
    bad = copy.deepcopy(d)
    bad["batch"]["block_indices"] = [1, 2]
    assert any("not the design's registered batch" in x for x in ND.design_problems(bad))
    bad = copy.deepcopy(d)
    bad["m2"]["cut"]["kd_total"] += 1
    assert any("do not add up" in x for x in ND.design_problems(bad))


#: what differs between two runs of the same computation: their names, clocks, device probes and the store's own I/O
VOLATILE = {"run_id", "seconds", "gram_seconds", "staging", "memory"}


def _computed(x):
    """A record without what `VOLATILE` names, recursively: what the measurement computed."""
    if isinstance(x, dict):
        return {k: _computed(v) for k, v in x.items() if k not in VOLATILE}
    if isinstance(x, list):
        return [_computed(v) for v in x]
    return x


@pytest.mark.parametrize("bf16", [True, False])
def test_the_disk_staged_check_computes_the_in_memory_check_to_the_bit(tmp_path, monkeypatch, bf16):
    """The repair after mos_numerics_20261226_145104 (numerics.json :: resources): the gradients staged on disk one
    parameter at a time instead of eight host copies. Through the driver's real entry, the staged run's M1, M2 and
    local-reference records equal the in-memory run's exactly (the same float64 expressions on the same bytes, the
    same parameter order), in the registered bfloat16 computation and in float32. The store's traffic is the
    plan's: 14 sets written, 20 read, at most 4 on disk, and nothing left behind."""
    w = Tiny(tmp_path, monkeypatch)
    ND, run = _tiny_numerics(w, monkeypatch, bf16=bf16)
    g = _j(C.NUMERICS)["resources"]["inputs"]["trainable_fp32_bytes"]["value"]
    code_m, out_m = run("mos_numerics_mem", store="memory")
    code_d, out_d = run("mos_numerics_disk")
    om, od = ND.out_dir(out_m), ND.out_dir(out_d)
    rep_m, rep_d = _j(om / "report.json"), _j(od / "report.json")
    assert code_m == code_d == 0 and rep_m["status"] == rep_d["status"] == "COMPLETE", (rep_m, rep_d)
    for name in ("m1.json", "m2.json", "local_reference.json"):
        assert _computed(_j(om / name)) == _computed(_j(od / name)), name
    m2 = _j(od / "m2.json")
    #: not a comparison of zeros: the float32 reference and the registered computation differ where bf16 is on
    diff = m2["registered"]["readings"]["whole"]["relative_difference"]["base"]
    assert (diff > 0) if bf16 else (diff == 0.0)
    assert m2["registered"]["gram"]["whole"]["xx"] > 0 and m2["float32"]["gram"]["whole"]["bx"] != 0
    st = rep_d["gradient_store"]
    assert st["mode"] == "disk" and st["closed"] and st["live_bytes"] == 0
    #: the plan's bounds (numerics.json :: resources.plan.io, disk) at this model's size: a parameter without a
    #: gradient in a pass writes nothing, so the traffic is at most the bound
    assert 0 < st["written_bytes"] <= 14 * g and 0 < st["read_bytes"] <= 20 * g and st["files_written"] == 14
    assert st["peak_live_files"] == 4 and 3 * g < st["peak_live_bytes"] <= 4 * g
    assert not Path(st["root"]).exists() and not str(st["root"]).startswith(str(out_d))
    assert rep_m["gradient_store"] == {"mode": "memory"}
    assert [x["label"] for x in rep_d["memory_trace"]] == ["gate", "loaded", "m1_repeat_1", "m1_repeat_2",
                                                         "m1_released", "m2_float32", "m2_registered", "end"]
    from stages.module_output_supervision import launch as L
    assert L.numerics_completion(out_d) == {}
    assert L.numerics_completion(out_m) == {"gradient_store": "the gradients were not kept the registered way (disk)"}


def _cgroup(root: Path, files: dict) -> Path:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def test_the_container_gate_reads_the_cgroup_and_never_the_hosts_memavailable(tmp_path):
    """The first session's gate took MemAvailable (the host's) whenever the cgroup did not read. Now an unreadable,
    unlimited or short container refuses whatever the host has; a readable one is recorded with its limit, usage,
    headroom (page cache counted as used), memory.stat and events."""
    from stages.module_output_supervision import numerics_resources as NR
    need = int(_j(C.NUMERICS)["resources"]["plan"]["host_need_bytes"])
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 2113929216 kB\nMemAvailable: 1393997824 kB\n")          #: 1.3 TiB on the host
    G = 2 ** 30
    cases = {
        "none": {},
        "v2_unlimited": {"memory.max": "max\n", "memory.current": str(40 * G)},
        "v1_unlimited": {"memory/memory.limit_in_bytes": "9223372036854771712", "memory/memory.usage_in_bytes": "1"},
        "v2_no_usage": {"memory.max": str(100 * G)},
        "v2_short": {"memory.max": str(62 * G), "memory.current": "47599771648",
                     "memory.stat": "anon 3000000000\nfile 44000000000\nshmem 0\n", "memory.events": "oom_kill 0\n"},
    }
    for name, files in cases.items():
        m = NR.container_memory(_cgroup(tmp_path / name, files), meminfo)
        assert m["host_mem_available_bytes"] == 1393997824 * 1024
        assert NR.memory_problems(m, need), name
    short = NR.container_memory(tmp_path / "v2_short", meminfo)
    assert short["headroom_bytes"] == 18972221440 and short["stat"]["file"] == 44000000000
    assert "page cache counted as used" in NR.memory_problems(short, need)[0]
    ok = NR.container_memory(_cgroup(tmp_path / "v2_ok", {
        "memory.max": str(94 * G), "memory.current": "47599771648", "memory.peak": "48000000000",
        "memory.stat": "anon 3000000000\nfile 44000000000\n", "memory.events": "max 0\noom 0\noom_kill 0\n"}), meminfo)
    assert NR.memory_problems(ok, need) == [] and ok["cgroup"] == "v2" and ok["peak_bytes"] == 48000000000
    assert ok["limit_bytes"] == 94 * G and ok["events"] == {"max": 0, "oom": 0, "oom_kill": 0}
    v1 = NR.container_memory(_cgroup(tmp_path / "v1_ok", {
        "memory/memory.limit_in_bytes": str(125 * G), "memory/memory.usage_in_bytes": str(44 * G),
        "memory/memory.stat": "rss 1\ncache 2\n"}), meminfo)
    assert v1["cgroup"] == "v1" and v1["headroom_bytes"] == 81 * G and NR.memory_problems(v1, need) == []
    assert NR.disk_problems(NR.disk_state(tmp_path / "absent"), 1)
    assert NR.disk_problems({"free_bytes": 10, "problems": []}, 11) and NR.disk_problems(
        {"free_bytes": 11, "problems": []}, 11) == []


@pytest.mark.parametrize("short", ["memory", "unread", "disk"])
def test_a_short_or_unread_container_refuses_before_any_fetch(tmp_path, monkeypatch, short):
    """On the pod's path (no test environment) the gate runs before the fetch: a short or unread container or a
    short disk refuses at once, its report at both places, the store's directory removed, RUN_FAILED."""
    from stages.module_output_supervision import numerics_resources as NR
    w = Tiny(tmp_path, monkeypatch)
    ND, run = _tiny_numerics(w, monkeypatch, bf16=False)
    G = 2 ** 30
    mem = {"memory": {"problems": [], "limit_bytes": 62 * G, "current_bytes": 47599771648,
                      "headroom_bytes": 62 * G - 47599771648},
           "unread": {"problems": ["no cgroup memory controller is readable"], "headroom_bytes": None,
                      "host_mem_available_bytes": 10 ** 15},
           "disk": {"problems": [], "limit_bytes": 188 * G, "current_bytes": 44 * G, "headroom_bytes": 144 * G}}[short]
    monkeypatch.setattr(NR, "container_memory", lambda *a, **k: dict(mem))
    monkeypatch.setattr(NR, "disk_state", lambda path: {"path": str(path), "total_bytes": 100 * 10 ** 9,
                                                        "free_bytes": (20 if short == "disk" else 60) * 10 ** 9,
                                                        "problems": []})
    monkeypatch.setattr(w.DR, "fetch", lambda *a, **k: (_ for _ in ()).throw(AssertionError("fetched")))
    monkeypatch.setattr(ND, "_ENV", None)
    from shared import study_engineering as SE
    from stages.depth_merge.tests.gate_harness import LocalPod, pod_path
    from stages.module_output_supervision import launch as L
    launch = L.launch_spec(L.NUMERICS, minutes=10)
    pod = LocalPod(tmp_path / "pod")
    out, status = pod_path(pod, SE.evidence_dir(launch, "r")), pod_path(pod, launch.status())
    code = ND.main(["--run-id", "r", "--out", str(out), "--work", str(tmp_path / "work"), "--status", str(status),
                    "--device", "cpu"])
    rep = _j(ND.out_dir(out) / "report.json")
    assert code == 1 and rep["status"] == ("REFUSED_DISK" if short == "disk" else "REFUSED_HOST_MEMORY")
    assert (out / "report.json").read_bytes() == (ND.out_dir(out) / "report.json").read_bytes()
    assert "MARKER:RUN_FAILED" in status.read_text() and "MARKER:FETCHED" not in status.read_text()
    assert rep["gradient_store"]["closed"] and not (tmp_path / "work" / "grad_store").exists()


@pytest.mark.parametrize("fault", ["missing", "corrupt", "write", "read"])
def test_a_missing_corrupt_or_failing_staged_gradient_stops_the_check_failed(tmp_path, monkeypatch, fault):
    """A staged gradient that is gone, not the bytes written, or cannot be written or read stops the check FAILED
    with its error -- never a reading made around it: the report at both places, RUN_FAILED, the store's files
    removed; the runner's gate refuses (the driver is not done) and the teardown takes its recorded emergency path;
    the closeout reads the report FAILED."""
    import errno
    from stages.module_output_supervision import launch as L
    from stages.module_output_supervision import numerics_resources as NR
    w = Tiny(tmp_path, monkeypatch)
    ND, run = _tiny_numerics(w, monkeypatch, bf16=False)
    real_read, real_write = NR.GradStore.read, NR.GradStore.write
    hit = {"n": 0}

    def read(self, tag, k, name):
        hit["n"] += 1
        if hit["n"] == 1:
            p = self.path(tag, k)
            if fault == "missing":
                p.unlink()
            elif fault == "corrupt":
                b = bytearray(p.read_bytes())
                b[0] ^= 0xFF
                p.write_bytes(bytes(b))
        return real_read(self, tag, k, name)
    monkeypatch.setattr(NR.GradStore, "read", read)
    if fault == "write":
        calls = {"n": 0}
        real = NR.os.write

        def write(fd, b):
            calls["n"] += 1
            if calls["n"] == 3:
                raise OSError(errno.ENOSPC, "No space left on device")
            return real(fd, b)
        monkeypatch.setattr(NR.os, "write", write)
    if fault == "read":
        monkeypatch.setattr(NR.os, "preadv", lambda *a: (_ for _ in ()).throw(OSError(errno.EIO, "Input/output error")))
    code, out = run(f"mos_numerics_{fault}")
    o = ND.out_dir(out)
    rep = _j(o / "report.json")
    want = {"missing": "No such file", "corrupt": "sha256 differs", "write": "No space left",
            "read": "Input/output error"}[fault]
    assert code == 1 and rep["status"] == "FAILED" and "ResourceError" in rep["error"] and want in rep["error"], rep
    assert (out / "report.json").read_bytes() == (o / "report.json").read_bytes()
    marks = run.last.status.read_text()
    assert "MARKER:RUN_FAILED" in marks and "MARKER:ALL_DONE" not in marks
    st = rep["gradient_store"]
    assert st["closed"] and st["live_bytes"] == 0 and not Path(st["root"]).exists()
    assert not (o / "m2.json").exists()
    scr = tmp_path / "scr"
    ok, why, decision, terminal = _teardown(monkeypatch, run, f"mos_numerics_{fault}", scr)
    assert not ok and terminal == "RUN_FAILED" and decision.allowed and decision.emergency
    assert L.numerics_completion(scr / "store" / "out")["report"] == "the report is 'FAILED', not COMPLETE"
    del real_write


def test_the_drawn_containers_memory_is_admitted_before_setup_from_the_providers_record(tmp_path):
    """Container memory is a property of the draw (62 to 251 GB on the recorded 1 x L40S draws) and the create takes
    no memory request: the runner's host admission (after the image identity, before setup; a refusal redraws)
    reads the provider's answer to the create that made the drawn pod (the REST v2 record states no memory).
    Below the plan's minimum, unstated or without a pod id: not admitted. The launch carries it to the runner with
    the session's own directory."""
    from functools import partial
    from types import SimpleNamespace
    from shared import study_engineering as SE
    from stages.module_output_supervision import launch as L

    class Provider:
        def __init__(self, rec):
            self.rec = rec

        def pod_record(self, pid):
            if isinstance(self.rec, Exception):
                raise self.rec
            return self.rec
    scr = tmp_path / "scr"
    scr.mkdir()
    assert not L.numerics_admission("img", scr=scr, provider=Provider({"memoryInGb": 188}))[0]   #: no pod id
    (scr / "pod_id").write_text("pod1\n")
    #: the REST v2 record as the provider gives it: no memoryInGb (mos_numerics_20261226_165432, three draws refused
    #: on it while the create answers said 94, 94 and 188 GB). Without a create answer nothing is admitted.
    v2 = {"id": "pod1", "dataCenterId": "US-TX-4", "createdAt": "2026-12-26T17:01:00Z", "cost": 1.09}
    assert not L.numerics_admission("img", scr=scr, provider=Provider(v2))[0]

    def answer(name: str, pid: str, mem) -> None:
        #: the shape the runner writes (`session_runner.create`: runpodctl's create stdout and stderr)
        doc = {"containerDiskInGb": 100, "costPerHr": 1.09, "desiredStatus": "RUNNING", "gpuCount": 1, "id": pid,
               "imageName": "runpod/pytorch", "memoryInGb": mem, "vcpuCount": 16}
        (scr / name).write_text(json.dumps(doc, indent=2) + "\n")
    cases = {62: False, 72: False, 94: True, 188: True, None: False, "62": False, 0: False}
    for mem, want in cases.items():
        answer("create_raw_d1_a1.txt", "pod1", mem)
        ok, why = L.numerics_admission("img", scr=scr, provider=Provider(v2))
        assert ok is want, (mem, why)
    answer("create_raw_d1_a1.txt", "pod1", 62)
    ok, why = L.numerics_admission("img", scr=scr, provider=Provider(v2))
    assert "62 GB (the create answer), below the check's 73.0 GB" in why
    #: another draw's answer is not this pod's: a later draw is read from its own answer
    answer("create_raw_d2_a1.txt", "pod2", 188)
    assert not L.numerics_admission("img", scr=scr, provider=Provider(v2))[0]
    (scr / "pod_id").write_text("pod2\n")
    assert L.numerics_admission("img", scr=scr, provider=Provider(v2))[0]
    (scr / "pod_id").write_text("pod3\n")                       #: no answer for it: the v2 record decides, if it can
    assert L.numerics_admission("img", scr=scr, provider=Provider({"id": "pod3", "memoryInGb": 94}))[0]
    assert not L.numerics_admission("img", scr=scr, provider=Provider(None))[0]
    assert not L.numerics_admission("img", scr=scr, provider=Provider(OSError("timeout")))[0]
    launch = L.launch_spec(L.NUMERICS, minutes=10)
    assert launch.host_admission is L.numerics_admission
    assert L.launch_spec(L.DIAG, minutes=10).host_admission is None
    spec = SE.session_spec(L.STUDY, launch, SimpleNamespace(run_id="r", scr=str(scr), dry_run=True))
    assert isinstance(spec.host_admission, partial) and spec.host_admission.keywords == {"scr": scr}


def test_the_resource_plan_is_its_derivation_from_sourced_inputs(tmp_path):
    """numerics.json :: resources: the plan is `resource_plan` of its inputs; the derived inputs are what the
    registered structure gives (a meta-device Q24 with the unit's trainable patterns), the measured ones what their
    records hold; the plan refuses the first session's 62 GB container and admits 94 GB; its disk need fits the
    kind's 100 GB with setup's bound, an 80 GB disk would not."""
    import re
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from stages.module_output_supervision import launch as L
    from stages.module_output_supervision import numerics_resources as NR
    d = _j(C.NUMERICS)
    r = d["resources"]
    v = {k: x["value"] for k, x in r["inputs"].items()}
    assert r["plan"] == NR.resource_plan(r["inputs"]) and NR.plan_problems(d, 100) == []
    assert any("Container Disk" in x for x in NR.plan_problems(d, 80))
    geo = _j(REPO / "logs/stages/stage-1/ffn_attention_allocation/runs/faa_build_20261223_160231/evidence/"
                    "faa_ffn3200_q24/init_record.json")["checkpoint"]["geometry"]
    with torch.device("meta"):
        m = Qwen3ForCausalLM(Qwen3Config(**geo))
    pats = [re.compile(q) for q in C.source_unit()["config"]["trainable_patterns"]]
    named = list(m.named_parameters())
    trainable = [q for n, q in named if any(x.search(n) for x in pats)]
    assert v["trainable_fp32_bytes"] == 4 * sum(q.numel() for q in trainable)
    assert v["student_fp32_bytes"] == 4 * sum(q.numel() for _n, q in named)
    assert v["embedding_fp32_bytes"] == 4 * geo["vocab_size"] * geo["hidden_size"]
    assert 4 * max(q.numel() for q in trainable) * 4 + NR.SYNC_BYTES == v["staging_host_bytes"]
    assert (v["width"], v["terms"], v["point_terms"]) == (geo["hidden_size"], 2 * geo["num_hidden_layers"],
                                                           geo["num_hidden_layers"])
    assert v["full_kd_rows"] == d["batch"]["kd_total"] and v["cut_kd_rows"] == d["m2"]["cut"]["kd_total"]
    assert v["cut_max_rows"] == d["m2"]["cut"]["positions"][1] - 1
    diag = _j(REPO / "logs/stages/stage-1/module_output_supervision/runs/mos_diag_20261226_102213/evidence/report.json")
    assert v["teacher_bf16_bytes"] == 2 * diag["loaded"]["teacher"]["num_parameters"]
    assert v["fetch_bytes"] == diag["fetch"]["bytes"]
    run145 = REPO / "logs/stages/stage-1/module_output_supervision/runs/mos_numerics_20261226_145104"
    hm = _j(run145 / "evidence/module_output_supervision_numerics/report.json")["host_memory"]
    assert v["setup_gate_usage_bytes"] == _j(run145 / "closeout/pod_resources.json")["memoryInGb"] * 2 ** 30 \
        - hm["cgroup_headroom_bytes"]
    plan = r["plan"]
    assert plan["host_peak_stage"] == "load" and plan["host_need_bytes"] > hm["cgroup_headroom_bytes"]
    assert 62 * 10 ** 9 < plan["container_min_bytes"] <= 94 * 10 ** 9
    assert L.VARIANT.custom[L.NUMERICS].disk_gb * 10 ** 9 >= plan["disk"]["quota_need_bytes"]


def _grant_world(tmp_path) -> Path:
    """A root holding copies of the numerics kind's grant and its first attempt's records (the kind's spend)."""
    import shutil
    from stages.module_output_supervision import launch as L
    root = tmp_path / "root"
    g = L.VARIANT.grant_path(L.NUMERICS)
    (root / g).parent.mkdir(parents=True)
    shutil.copyfile(REPO / g, root / g)
    run = C.rel(C.LOGS / "runs" / "mos_numerics_20261226_145104")
    for rel in ("governance/authorization.json", "closeout/outcome.json", "runtime/session.json"):
        (root / run / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / run / rel, root / run / rel)
    return root


def test_a_named_supplement_restates_the_kinds_grant_and_keeps_its_spend(tmp_path):
    """The maintainer's supplement to mos_numerics (2026-12-26): the base grant kept as written and bound by path and
    sha256; the same study and kind (no new kind or arm resets the spend); the per-session cap ($1.4083) and the
    cumulative ceiling ($1.5552, the first attempt's $0.1469 included) set separately. The kind's envelope keeps the
    first attempt's spend; a session over the per-session cap or over what the ceiling leaves is refused; a base
    that is not the bytes bound, a second supplement, another kind or an unfundable ceiling refuse."""
    import json
    from shared import study_engineering as SE
    from stages.module_output_supervision import launch as L
    root = _grant_world(tmp_path)
    K = L.NUMERICS
    terms = {"kinds": {K: {"driver_minutes": 20.9, "expected_usd": 0.56, "per_session_hard_cap_usd": 1.4083,
                           "max_price_per_pod_hour": 1.11}}, "teardown_reserve_usd": 1.0}
    pos = {"project_cap_usd": 1565.0, "project_remaining_usd": 19.0362, "balance_usd": 39.0501}
    base = SE.grant(L.STUDY, root, kind=K)
    assert base["ceiling_usd"] == base["per_session_hard_cap_usd"] == 1.1861        #: the old proposal's rule
    with pytest.raises(SE.AuthorizationError, match="cannot fund one session"):
        SE.write_grant_supplement(L.STUDY, kind=K, name="x", decision="d", granted_by="m",
                                  per_session_hard_cap_usd=1.4083, ceiling_usd=1.5, terms=terms, root=root)
    with pytest.raises(SE.AuthorizationError, match="restates only"):
        SE.write_grant_supplement(L.STUDY, kind=K, name="x", decision="d", granted_by="m",
                                  per_session_hard_cap_usd=1.4083, ceiling_usd=1.5552, terms={"arm": "a"}, root=root)
    sp = SE.write_grant_supplement(L.STUDY, kind=K, name="attempt2", decision="the maintainer's decision",
                                   granted_by="maintainer", per_session_hard_cap_usd=1.4083, ceiling_usd=1.5552,
                                   terms=terms, root=root, bindings={"configs/x.json": "a" * 64})
    gpath = L.VARIANT.grant_path(K)
    assert sp.name == f"{Path(gpath).stem}.supplement_attempt2.json"
    doc = json.loads(sp.read_text())
    assert doc["base_grant"] == {"path": Path(gpath).as_posix(), "sha256": SE.sha256_file(root / gpath)}
    assert doc["spent_at_supplement"]["usd"] == 0.1469 and doc["spent_at_supplement"]["runs"]
    g = SE.grant(L.STUDY, root, kind=K)
    assert (g["per_session_hard_cap_usd"], g["ceiling_usd"]) == (1.4083, 1.5552)
    assert g["_source"] == sp.relative_to(root).as_posix() and g["supplement"]["decided_on"] == {"configs/x.json":
                                                                                                    "a" * 64}
    env = SE.envelope(L.STUDY, g, root, K)
    assert env["spent_usd"] == 0.1469 and env["remaining_usd"] == 1.4083
    assert SE.funding_problems(1.4083, g, env, pos) == []
    over = SE.funding_problems(1.4084, g, env, pos)
    assert any("per-session hard cap $1.4083" in x for x in over) and any("envelope leaves" in x for x in over)
    #: the cumulative ceiling binds on its own: a ceiling leaving less than a session is refused at the envelope
    low = {**g, "ceiling_usd": 1.5}
    env_low = SE.envelope(L.STUDY, low, root, K)
    bad = SE.funding_problems(1.4083, low, env_low, pos)
    assert bad == [f"$1.4083 exceeds the ${env_low['remaining_usd']} the grant's envelope leaves"]
    #: the base grant is the bytes the supplement binds; a second supplement or another kind refuses
    (root / gpath).write_text((root / gpath).read_text().replace('"granted_by": "maintainer"',
                                                                 '"granted_by": "someone"'))
    with pytest.raises(SE.AuthorizationError, match="does not stand"):
        SE.grant(L.STUDY, root, kind=K)
    root2 = _grant_world(tmp_path / "b")
    SE.write_grant_supplement(L.STUDY, kind=K, name="a", decision="d", granted_by="m", per_session_hard_cap_usd=1.4,
                              ceiling_usd=1.6, terms=terms, root=root2)
    with pytest.raises(SE.AuthorizationError, match="written once"):
        SE.write_grant_supplement(L.STUDY, kind=K, name="a", decision="d", granted_by="m",
                                  per_session_hard_cap_usd=1.4, ceiling_usd=1.7, terms=terms, root=root2)
    #: a later decision is a second supplement CHAINED to the first (MOI moi_prep, 2026-12-28): it binds the first by
    #: path and sha256, the latest applies, the spend is never reset
    sb = SE.write_grant_supplement(L.STUDY, kind=K, name="b", decision="d2", granted_by="m",
                                   per_session_hard_cap_usd=1.4, ceiling_usd=1.7, terms=terms, root=root2)
    sa = root2 / Path(gpath).parent / f"{Path(gpath).stem}.supplement_a.json"
    assert json.loads(sb.read_text())["previous_supplement"] == {"path": sa.relative_to(root2).as_posix(),
                                                                  "sha256": SE.sha256_file(sa)}
    g2 = SE.grant(L.STUDY, root2, kind=K)
    assert g2["ceiling_usd"] == 1.7 and g2["supplement"]["chain"] == ["a", "b"] and g2["decision"] == "d2"
    assert SE.envelope(L.STUDY, g2, root2, K)["spent_usd"] == 0.1469
    #: a copy that binds nothing before it (two roots) refuses; so does a first supplement changed under the second
    extra = root2 / Path(gpath).parent / f"{Path(gpath).stem}.supplement_c.json"
    extra.write_text(sa.read_text())
    with pytest.raises(SE.AuthorizationError, match="3 supplements that do not form one chain"):
        SE.grant(L.STUDY, root2, kind=K)
    extra.unlink()
    sa.write_text(sa.read_text().replace('"decision": "d"', '"decision": "d-edited"'))
    with pytest.raises(SE.AuthorizationError, match="not a supplement of this grant as it is"):
        SE.grant(L.STUDY, root2, kind=K)
    sb.unlink()
    a = root2 / Path(gpath).parent / f"{Path(gpath).stem}.supplement_a.json"
    a.write_text(a.read_text().replace(f'"kind": "{K}"', '"kind": "mos_train"'))
    with pytest.raises(SE.AuthorizationError, match="not 'MOS' / 'mos_numerics'"):
        SE.grant(L.STUDY, root2, kind=K)


def _archive(w, run_id, scr, monkeypatch):
    """The launcher's real archive of an attempt's evidence (`depth_merge.session.stage_resume`), the relay put
    stood in for (the archive and its manifest are the real ones)."""
    from stages.depth_merge import session as S
    from stages.module_output_supervision import launch as L
    from stages.teacher_parent_initialization import relay as R
    monkeypatch.setattr(R, "run_online", lambda op, args, timeout_s=None: {"verified": True})
    spec = S.stage_resume(L.VARIANT, run_id, scr, kind=L.DIAG)
    tgz = scr / f"resume_{run_id}.tgz"
    assert tgz.is_file() and spec.endswith("@" + C.sha256_file(tgz))
    return tgz


def test_a_real_resume_archive_reuses_the_identical_batches_and_measures_only_the_rest(tmp_path, monkeypatch):
    w = Tiny(tmp_path, monkeypatch)
    scr_a = tmp_path / "mos_diag_a"
    _code, out_a = w.run("mos_diag_a", scr=scr_a)
    for q in ("records/step_00001.json", "stats/step_00001.json", "rows/step_00001.npz"):   #: stopped after batch 0
        (out_a / "module_output_supervision" / q).unlink()
    tgz = _archive(w, "mos_diag_a", scr_a, monkeypatch)
    code, out_b = w.run("mos_diag_b", resume=tgz)
    rep = _report(out_b)
    assert code == 0 and rep["status"] == "COMPLETE"
    assert rep["steps"] == {"0": "RESTORED", "1": "MEASURED"}
    assert rep["restored"]["source_runs"] == ["mos_diag_a"] and rep["restored"]["archive_sha256"] == C.sha256_file(tgz)
    assert "report.json" in rep["restored"]["left_behind"]                         #: never the old completion
    assert "module_output_supervision/engineering.json" in rep["restored"]["left_behind"]
    assert _j(out_b / "module_output_supervision/records/step_00000.json")["run_id"] == "mos_diag_a"
    assert _j(out_b / "module_output_supervision/records/step_00001.json")["run_id"] == "mos_diag_b"
    assert _j(out_b / "module_output_supervision/engineering.json")["run_id"] == "mos_diag_b"
    a = G.analyze(out_b, w.root)
    assert a["verification"]["runs_taken_over"] == ["mos_diag_a"]
    #: a record made under another identity in the archive is set aside and measured again, never reused
    rec = out_b / "module_output_supervision/records/step_00000.json"
    doc = _j(rec)
    doc["identity"]["design_sha256"] = "0" * 64
    rec.write_text(json.dumps(doc))
    tgz_b = _archive(w, "mos_diag_b", tmp_path / "mos_diag_b", monkeypatch)
    _code, out_c = w.run("mos_diag_c", resume=tgz_b)
    assert _report(out_c)["steps"] == {"0": "MEASURED", "1": "RESTORED"}
    assert sorted(p.name for p in (out_c / "module_output_supervision/records").glob("*superseded*"))
    G.analyze(out_c, w.root)


def test_a_chain_of_takeovers_survives_an_attempt_that_failed_without_a_report(tmp_path, monkeypatch):
    """A finishes batch 0 only; B takes over A's real archive, measures batch 1 and fails before its report; C takes
    over B's real archive: A's and B's batches are reused, C's verify / analyze pass (A and B are named by B's own
    takeover record, verified against the archive's manifest), and a run no takeover names is still refused."""
    w = Tiny(tmp_path, monkeypatch)
    scr_a, scr_b = tmp_path / "mos_diag_a", tmp_path / "mos_diag_b"
    _code, out_a = w.run("mos_diag_a", scr=scr_a)
    for q in ("records/step_00001.json", "stats/step_00001.json", "rows/step_00001.npz"):
        (out_a / "module_output_supervision" / q).unlink()
    tgz_a = _archive(w, "mos_diag_a", scr_a, monkeypatch)
    real = w.DR.engineering
    monkeypatch.setattr(w.DR, "engineering", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("B failed")))
    code, out_b = w.run("mos_diag_b", resume=tgz_a, scr=scr_b)
    assert code == 1 and not (out_b / "module_output_supervision/report.json").exists()
    assert _j(out_b / "module_output_supervision/restored.json")["source_runs"] == ["mos_diag_a"]
    monkeypatch.setattr(w.DR, "engineering", real)
    tgz_b = _archive(w, "mos_diag_b", scr_b, monkeypatch)
    code, out_c = w.run("mos_diag_c", resume=tgz_b)
    rep = _report(out_c)
    assert code == 0 and rep["status"] == "COMPLETE" and rep["steps"] == {"0": "RESTORED", "1": "RESTORED"}
    assert rep["restored"]["source_runs"] == ["mos_diag_b", "mos_diag_a"]
    assert [_j(out_c / f"module_output_supervision/records/step_{s:05d}.json")["run_id"] for s in (0, 1)] == [
        "mos_diag_a", "mos_diag_b"]
    v = G.verify(out_c, w.root)
    assert v["ok"], v["problems"]
    assert G.analyze(out_c, w.root)["verification"]["runs_taken_over"] == ["mos_diag_a", "mos_diag_b"]
    #: a run no takeover names is refused, whatever a record says
    rp = out_c / "module_output_supervision/records/step_00000.json"
    rec = _j(rp)
    rec["run_id"] = "mos_diag_unrelated"
    rp.write_text(json.dumps(rec))
    with pytest.raises(C.MOSError, match="mos_diag_unrelated"):
        G.analyze(out_c, w.root)
    #: a takeover record naming another run than the archive's manifest is refused at the takeover
    sp = out_b / "module_output_supervision/restored.json"
    doc = _j(sp)
    doc["run_id"] = "mos_diag_someone_else"
    sp.write_text(json.dumps(doc))
    tgz_b2 = _archive(w, "mos_diag_b", scr_b, monkeypatch)
    code, out_d = w.run("mos_diag_d", resume=tgz_b2)
    err = _j(out_d / "module_output_supervision/error.json")["error"]
    assert code == 1 and "mos_diag_someone_else" in err and "does not stand" in err


def test_a_missing_or_corrupt_resume_source_is_refused_never_read_as_nothing(tmp_path, monkeypatch):
    w = Tiny(tmp_path, monkeypatch)
    for name, src in (("missing", tmp_path / "nope.tgz"), ("corrupt", tmp_path / "bad.tgz")):
        if name == "corrupt":
            src.write_bytes(b"not a gzip tar" * 100)
        code, out = w.run(f"mos_diag_{name}", resume=src)
        err = _j(out / "module_output_supervision/error.json")
        assert code == 1 and ("no such archive" in err["error"] or "archive" in err["error"]), err
        assert not (out / "module_output_supervision/report.json").exists()


def _zero_o_proj(t):
    import torch
    with torch.no_grad():
        t.model.layers[1].self_attn.o_proj.weight.zero_()


def _nan_final_norm(s):
    import torch
    with torch.no_grad():
        s.model.norm.weight[0] = float("nan")


@pytest.mark.parametrize("kind", ["zero_energy", "nonfinite_loss", "nonfinite_gram"])
def test_a_numeric_anomaly_keeps_its_statistics_and_gives_no_coefficient(tmp_path, monkeypatch, kind):
    w = Tiny(tmp_path, monkeypatch, broken_teacher=_zero_o_proj if kind == "zero_energy" else None,
             broken_student=_nan_final_norm if kind == "nonfinite_loss" else None)
    if kind == "nonfinite_gram":
        real = w.DR.gradient_passes

        def inf_gram(tr, step, device):
            g = real(tr, step, device)
            g["gram"]["whole"]["bx"] = float("inf")
            g["nonfinite_tensors"] = ["model.layers.0.mlp.down_proj.weight"]
            return g
        monkeypatch.setattr(w.DR, "gradient_passes", inf_gram)
    code, out = w.run(f"mos_diag_{kind}")
    rep = _report(out)
    assert code == 0 and rep["status"] == "COMPLETE"                  #: the run finishes and records the anomaly
    for s in (0, 1):
        st = _j(out / f"module_output_supervision/stats/step_{s:05d}.json")
        rec = _j(out / f"module_output_supervision/records/step_{s:05d}.json")
        assert rec["stats"]["sha256"] == C.sha256_file(out / f"module_output_supervision/stats/step_{s:05d}.json")
        if kind == "zero_energy":
            assert sum(c["zero_energy"] for c in st["counts"].values()) > 0
            assert rec["refused"]["type"] == "NonFiniteHiddenState" and "zero energy" in rec["refused"]["message"]
        elif kind == "nonfinite_loss":
            assert rec["refused"]["type"] == "NonFiniteTrainingError"
        else:
            assert rec["gram"]["whole"]["bx"] == "inf" and rec["nonfinite_tensors"]
    a = G.analyze(out, w.root)
    assert a["coefficient"]["value"] is None and "computable" in a["suitability"]["failed"]
    assert "NO COEFFICIENT" in a["coefficient"]["status"]
    written = _j(G.write_analysis(a, w.root))                        #: the analysis is written, anomaly and all
    assert written["coefficient"]["value"] is None and G.normalized(written) == G.normalized(a)
    with pytest.raises(C.MOSError, match="no coefficient"):
        G.freeze("maintainer 2026-12-27: freeze lambda", w.root)


def test_an_unreadable_or_low_host_memory_refuses_before_any_fetch(tmp_path, monkeypatch):
    from stages.module_output_supervision import driver as DR
    w = Tiny(tmp_path, monkeypatch)
    monkeypatch.setattr(DR, "fetch", lambda *a, **k: (_ for _ in ()).throw(AssertionError("fetched")))
    for mem, match in ((None, "could not be read"), (12.0, "need 32.0 GiB")):
        monkeypatch.setattr(DR, "host_memory_gib", lambda m=mem: m)
        out = tmp_path / f"host_{mem}"
        with pytest.raises(DR.Stop, match=match):
            DR.run(out, tmp_path / "w", "cpu", DR.Status(tmp_path / "st"), "mos_diag_h", None, env=None)
        assert _report(out)["status"] == "REFUSED_HOST_MEMORY"
    assert DR.host_memory_problems(40.0, _j(w.root / C.rel(C.DESIGN))) == []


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
