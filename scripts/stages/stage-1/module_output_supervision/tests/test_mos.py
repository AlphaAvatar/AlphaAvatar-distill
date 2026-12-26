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

def test_the_training_issue_refuses_while_lambda_is_not_frozen_and_the_diagnostic_is_ready():
    from stages.module_output_supervision import launch as L
    dev = {"free_bytes": 10 ** 12, "free_gib": 931}
    pos = {"account_pods": [], "account_volumes": []}
    t = L.train_ready(None, {"position": pos}, dev=dev)
    assert not t["ok"] and any("NOT FROZEN" in p for p in t["problems"])
    assert t["checks"]["formal_plan"]
    #: the engineering steps are re-derived from the secured records wherever they are read (never a stamp)
    assert t["checks"]["engineering"] == L.engineering_problems()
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
    if resolved:
        rv["open_items"]["joint_split_consistency"].update(status="RESOLVED", resolution=DECISION)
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
    rec.write_text(json.dumps({"run_id": "mos_numerics_t", "status": "COMPLETE"}))
    good = {"kind": "measurement", "run_id": "mos_numerics_t", "record": "logs/numerics_report.json",
            "sha256": C.sha256_file(rec), "reading": "test: the reading that resolves it"}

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
                                                     "resolution": {"kind": "vote"}}}, "neither a maintainer")):
        got = freeze_with(items)
        assert got is not None and why in got, (why, got)
    for res in (DECISION, good):                                     #: either basis closes it; no threshold added
        assert freeze_with({"joint_split_consistency": {**item, "status": "RESOLVED", "resolution": res}}) is None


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
    assert a["open_items"] == sorted(k for k, v in rv["open_items"].items() if v["status"] != "RESOLVED")
    assert C.frozen_coefficient() is None                               #: proposed, never frozen here


def test_the_review_plan_is_the_expected_plan_with_the_proposal_in_the_coefficient_leaves_and_issues_nothing(
        tmp_path, monkeypatch):
    from stages.depth_merge import common as DC
    from stages.module_output_supervision import launch as L
    assert P.check_review() == []
    doc = _j(P.review_path())
    assert doc["units"][0]["config"]["loss"]["module_output"]["weight"] == 3.8 and doc["status"].startswith("REVIEW")
    moved = P._moved(_j(P.expected_path()), doc)
    assert moved and all(m["in_frozen_leaves"] for m in moved)
    assert P.plan_diff(doc)["ok"]
    assert P.review_path() != P.formal_path() and not P.formal_path().exists()
    with pytest.raises(PL.PlanError, match="not frozen"):
        P.formal()
    t = L.train_ready(None, {"position": {"account_pods": [], "account_volumes": []}},
                      dev={"free_bytes": 10 ** 12, "free_gib": 931})
    assert not t["ok"] and any("NOT FROZEN" in p for p in t["problems"])
    #: what a freeze at the proposal would change: the formal plan derived in a temporary world (the record's own
    #: path is the only leaf the temporary place adds)
    d, rec = _frozen_design(tmp_path, weight=doc["units"][0]["config"]["loss"]["module_output"]["weight"])
    real = DC.design_of
    monkeypatch.setattr(DC, "design_of", lambda arm, design=None: d if arm == C.arm() else real(arm, design))
    monkeypatch.setattr(G, "coefficient_problems", lambda root=None: [])
    formal = P.formal()
    moved = {m["leaf"] for m in P._moved(doc, formal)} - {"coefficient.record"}
    assert moved == {"status", "coefficient.status", "coefficient.sha256", "coefficient.proposal.path",
                     "coefficient.proposal.sha256"}
    assert {m["leaf"] for m in P._moved(_j(P.expected_path()), formal)} - {"coefficient.record"} == {
        "status", "coefficient.status", "coefficient.sha256", "coefficient.weight",
        "units.0.config.loss.module_output.weight"}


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
    p = w.tmp / "numerics.json"
    p.write_text(json.dumps(d))
    monkeypatch.setattr(C, "NUMERICS", p)
    if bf16:
        real = w.DR.unit_config
        monkeypatch.setattr(w.DR, "unit_config", lambda *a, **k: {**real(*a, **k), "autocast_bf16": True})

    def run(run_id, *extra):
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
                        "--status", str(status), "--device", "cpu", *extra])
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
    assert ND.host_memory_problems({"usable_bytes": None}, d)
    assert ND.host_memory_problems({"usable_bytes": int(d["host_memory"]["need_bytes"]) - 1}, d)
    assert ND.host_memory_problems({"usable_bytes": int(d["host_memory"]["need_bytes"])}, d) == []
    assert ND.design_problems() == [] and ND.dev_box_cut_problems() == []
    bad = copy.deepcopy(d)
    bad["batch"]["block_indices"] = [1, 2]
    assert any("not the design's registered batch" in x for x in ND.design_problems(bad))
    bad = copy.deepcopy(d)
    bad["m2"]["cut"]["kd_total"] += 1
    assert any("do not add up" in x for x in ND.design_problems(bad))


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
