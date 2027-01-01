"""MOI round 2 (three ~1.66B candidates from the sealed untrained Q24 init) at $0: the structures against the
maintainer's figures, the selections' nesting and coordinates, the designs and expected plans on round 1's chain, the
per-candidate calibration rule and its freeze, the slicing and its gates, the launcher's kinds (their commands, the
driver's command line, the archive takeover, the readiness refusals), the registered three-pair analysis and the
quote."""
from __future__ import annotations

import json
import math
import shlex
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1", "scripts/stages/stage-0/calibration_volume"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from stages.multi_operator_initialization import common as C  # noqa: E402
from stages.multi_operator_initialization import round2 as R2  # noqa: E402
from stages.multi_operator_initialization import round2_calibration as RC  # noqa: E402
from stages.multi_operator_initialization import round2_structure as R2S  # noqa: E402

W24, W16, D24 = "moi_r2_ffn1920_q24", "moi_r2_ffn2560_q16", "moi_r2_ffn3200_q24_u28"


def _st() -> dict:
    return C.read_json(C.REPO / C.rel(R2S.structure_path()))


def _sel() -> dict:
    return C.read_json(C.REPO / C.rel(R2S.selection_path()))


def _table_here() -> bool:
    return C.ffn_scores_path().is_file()


# ---- 1. structures -------------------------------------------------------------------------------------------------

@pytest.mark.skipif(not _table_here(), reason="FAA's FFN score table is a local artifact of the dev box")
def test_the_structure_selection_and_configs_are_the_derivation():
    files = R2S.outputs(C.REPO, None)
    assert not [C.rel(p) for p, t in files.items() if not p.is_file() or p.read_text() != t]


def test_the_portable_derivation_never_reads_the_score_table(monkeypatch):
    from stages.multi_operator_initialization import structure as S

    def refuse(*a, **k):
        raise AssertionError("the portable derivation read the dev box's score table")
    monkeypatch.setattr(S, "ffn_scores", refuse)
    files = R2S.outputs(C.REPO, None, portable=True)
    assert not [C.rel(p) for p, t in files.items() if not p.is_file() or p.read_text() != t]


def test_the_three_candidates_are_the_maintainer_s_structures_counted_on_the_real_model():
    st = _st()
    a = {x["arm"]: x for x in st["arms"].values()}
    assert R2.arm_names() == [W24, W16, D24]                        #: the registered order
    assert st["start"]["num_parameters"] == 2028862976
    want = {W24: (1674968576, 353894400), W16: (1663172096, 365690880), D24: (1664439808, 364423168)}
    for arm, (final, deleted) in want.items():
        assert a[arm]["final"]["num_parameters"] == final and a[arm]["deletions"]["from_start"] == deleted
        assert all(a[arm]["deletions"]["equal_to_maintainer_figures"].values())
        assert a[arm]["geometry"]["num_hidden_layers"] == 36 and a[arm]["kv_cache"]["bytes_per_token_bf16"] == 147456
    assert a[W16]["deletions"]["from_start_by_module"]["attention"] == 188743680
    assert a[W16]["deletions"]["from_start_by_module"]["ffn"] == 176947200
    assert a[W24]["deletions"]["from_start_by_module"]["attention"] == 0
    assert a[D24]["geometry"]["num_parameter_blocks"] == 28 and "depth" in a[D24] and "depth" not in a[W24]
    assert st["budget"]["finals_spread"] == 11796480


def test_every_candidate_loads_as_a_generative_model_and_keeps_its_saved_child(tmp_path):
    """moi_r2_prep_20261231_074559's smoke check: W24's config declared ``Qwen3Model`` (inherited from R's saved init
    config), vLLM served it as a pooling model and refused ``generate``. Every candidate's LOADING config declares a
    generative class (the teacher's for a stock candidate, the recurrent one for D24) and is what `model_dir` writes;
    the saved child (the built init's own config.json) differs from a stock loading config in that field only."""
    from stages.multi_operator_initialization import r2_prep_driver as D
    teacher = R2S.S.teacher_base()                    #: the teacher's own config.json (the local cache)
    for arm, a in R2.arms().items():
        cfg = json.loads((C.REPO / a["config"]["path"]).read_text())
        child = json.loads((C.REPO / a["child_config"]["path"]).read_text())
        assert a["config"]["path"] != a["child_config"]["path"]
        assert cfg["architectures"] == (["RecurrentDepthForCausalLM"] if "depth" in a else ["Qwen3ForCausalLM"]), arm
        if "depth" not in a:
            assert {k: v for k, v in cfg.items() if k != "architectures"} == {
                k: v for k, v in child.items() if k != "architectures"}
        ck = tmp_path / arm / "ckpt"
        ck.mkdir(parents=True)
        (ck / "model.safetensors").write_bytes(b"x")
        md = D.model_dir(arm, ck, tmp_path / arm / "model")
        assert json.loads((md / "config.json").read_text())["architectures"] == cfg["architectures"]
    assert teacher["architectures"] == ["Qwen3ForCausalLM"]


def test_d24_keeps_round_1_s_uniform_blocks_and_executes_36_positions():
    d = next(x for x in _st()["arms"].values() if x["arm"] == D24)["depth"]
    assert d["equals_round1_hybrid"]["kept"] and d["equals_round1_hybrid"]["layer_to_block"]
    assert len(d["layer_to_block"]) == 36 and sorted(set(d["layer_to_block"])) == list(range(28))
    assert d["deleted_1based"] == [4, 8, 13, 17, 21, 25, 30, 34]
    assert all(d["layer_to_block"][p] in (d["layer_to_block"][p - 1], d["layer_to_block"][p - 1] + 1)
               for p in range(1, 36))                              #: previous-kept fill


def test_every_selection_nests_in_the_start_and_maps_back_to_the_teacher():
    sel = _sel()
    start_h, start_f = R2S.start_teacher_heads(sel), R2S.start_kept_lists(sel)
    for arm in R2.arm_names():
        th, sh = R2S.teacher_heads(sel, arm), R2S.start_head_positions(sel, arm)
        tf, sf = R2S.kept_lists(sel, arm), R2S.start_ffn_positions(sel, arm)
        q = sel["attention"]["arms"][arm]["num_attention_heads"]
        for b in range(36):
            assert [start_h[b][i] for i in sh[b]] == th[b] and set(th[b]) <= set(start_h[b])
            assert [start_f[b][i] for i in sf[b]] == tf[b] and set(tf[b]) <= set(start_f[b])
            assert all(sum(1 for h in th[b] if h // 4 == g) == q // 8 for g in range(8))
    ri = sel["ffn"]["start"]["reuse_identity"]
    assert ri["ffn_equal"] and ri["heads_equal"] and ri["mapping_sha256"] == R2S.round2()["start"]["mapping_sha256"]


def test_a_flipped_selection_bit_is_refused():
    import copy
    sel = copy.deepcopy(_sel())
    h = bytearray.fromhex(sel["ffn"]["arms"][W24]["start_positions_bitmask_hex"]["3"])
    h[0] ^= 1
    sel["ffn"]["arms"][W24]["start_positions_bitmask_hex"]["3"] = h.hex()
    with pytest.raises(C.MOIError):
        R2S.start_ffn_positions(sel, W24)


# ---- 2. designs and plans ------------------------------------------------------------------------------------------

def test_the_designs_and_expected_plans_are_the_derivation():
    files = {**R2.outputs(), **R2.plan_outputs()}
    assert not [C.rel(p) for p, t in files.items() if not p.is_file() or p.read_text() != t]


def test_an_expected_plan_carries_no_value_it_does_not_have():
    for arm in R2.arm_names():
        p = C.read_json(C.REPO / C.rel(R2.expected_plan_path(arm)))
        u = p["units"][0]
        assert p["status"].startswith("EXPECTED") and p["init_record"]["sha256"] is None
        assert u["config"]["loss"]["module_output"]["weight"] is None
        assert u["config"]["loss"]["module_output"]["excluded_terms"] is None
        assert u["config"]["lineage"]["initialization"]["model_safetensors_sha256"] is None
        assert u["config"]["seed"] == 20260726 and u["effective_schedule"]["optimizer_steps"] == 9701
        assert ("engine_validation" in p) == (arm == D24)


def test_no_formal_plan_derives_before_the_init_and_the_coefficient(tmp_path):
    root = _root(tmp_path)                       #: the prepared state: the records, no adoption, freeze or formal plan
    for arm in R2.arm_names(root):
        with pytest.raises(C.MOIError, match="no adopted init record"):
            R2.formal_output(arm, root)
        assert "no formal plan" in R2.formal_problems(arm, root)[0]


def test_the_formal_plan_is_where_the_launcher_reads_it():
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    for arm in R2.arm_names():
        assert S.kind_plan(L.VARIANT, L.R2TRAIN, arm) == C.rel(R2.formal_plan_path(arm))


def test_the_designs_register_the_three_pairs_and_the_serial_gate():
    names = {"w24": W24, "w16": W16, "d24": D24}
    for arm in R2.arm_names():
        d = C.read_json(C.REPO / C.rel(R2.design_path(arm)))
        an = d["analysis"]
        assert an["comparisons"] == [[names["w24"], names["w16"]], [names["d24"], names["w24"]],
                                     [names["d24"], names["w16"]]]
        assert "m = 3" in an["multiplicity"] and "serial gatekeeping" in an["multiplicity"]
        assert d["arms"][arm]["initialization"]["start"]["model_safetensors_sha256"].startswith("1d37d5f9")
        assert d["baseline"]["comparator"] is None and d["training"]["kind"] == "moi_r2_train"


# ---- 3. calibration: records as the driver writes them, every check, every counterexample ------------------------

RUN = "moi_r2_prep_20990101_000000"
FP = "f0" * 32


def _rnd(arm_or_round=None):
    """The round of an arm (or a `rounds.Round` itself; round 2 by default)."""
    from stages.multi_operator_initialization import rounds as RR
    if arm_or_round is None:
        return RR.ROUND2
    return arm_or_round if isinstance(arm_or_round, RR.Round) else RR.of_arm(arm_or_round)


def run_of(rnd) -> str:
    """The synthetic prep session's run id of the round (round 2's is `RUN`)."""
    return RUN if rnd.n == 2 else f"{rnd.kinds['prep']}_20990101_000000"


def _impl() -> dict:
    from stages.multi_operator_initialization import r2_prep_driver as D
    return {f: "11" * 32 for f in D.IMPLEMENTATION_FILES}


def _init_record(root: Path, arm: str) -> dict:
    """A legal-shaped COMPLETE init record of ``arm`` (its gates, relay copies and smoke check as a completed session
    writes them; the weights' sha256 made up, one per candidate)."""
    import hashlib
    rnd = _rnd(arm)
    a = R2.arm_entry(arm, root)
    files = {"model.safetensors": hashlib.sha256(arm.encode()).hexdigest(), "config.json": a["child_config"]["sha256"]}
    d = C.read_json(Path(root) / C.rel(R2.design_path(arm)))
    ok = {"equal": True}
    rec = {"schema": R2.INIT_SCHEMA, "status": "COMPLETE", "arm": arm, "run_id": run_of(rnd),
           "root_teacher": {"root_teacher_id": d["teacher"]["root_teacher_id"],
                            "root_teacher_sha256": d["teacher"]["root_teacher_sha256"]},
           "start": {**R2.start_ref(root, rnd), "verified": True},
           "checkpoint": {"artifact_digest": "cd" * 32, "files_sha256": files,
                          "shards": [{"filename": "model.safetensors", "sha256": files["model.safetensors"],
                                      "size_bytes": a["final"]["checkpoint_bytes"]["init_bf16"]}],
                          "geometry": R2.checkpoint_geometry(a), "num_parameters": a["final"]["num_parameters"]},
           "mapping": {"sha256": "ef" * 32, "files_sha256": {"slicing.json": "ef" * 32}},
           "gates": {g: ok for g in R2.GATES},
           "reload": {("recurrent_forward_finite" if "depth" in a else "forward_finite"): True},
           "relay": {"init": {"verified": True, "relay": "AlphaAvatar/aadistill-artifacts",
                              "prefix": f"durable/stage1_multi_operator_initialization_r{rnd.n}/{arm}/init/test",
                              "files_sha256": {f"init/{k}": v for k, v in files.items()}},
                     "mapping": {"verified": True}},
           f"round{rnd.n}_sha256": C.sha256_file(Path(root) / C.rel(R2S.round2_path(rnd))),
           "selection_sha256": C.sha256_file(Path(root) / C.rel(R2S.selection_path(rnd))),
           "structure_sha256": C.sha256_file(Path(root) / C.rel(R2S.structure_path(rnd))),
           "vllm_smoke": {"returncode": 0, "rows": [{"tokens": 8, "finite": True}] * 2,
                          "context": d["evaluation"]["protocol"]["context"]["tokens"],
                          "weights_sha256": files["model.safetensors"]}}
    if "depth" in a:
        rec["execution"] = {"config": {"path": a["config"]["path"], "sha256": a["config"]["sha256"]},
                            **{k: a["depth"][k] for k in R2.EXECUTION_KEYS}}
    return rec


def _ctx(arm: str, rec: dict, root: Path = C.REPO) -> dict:
    n = RC.init_tensor_count(arm, root)
    ident = {"inputs": RC.expected_inputs(arm, rec, root), "contract": _impl(),
             "student": {"tensors_checked": n, "equal": n, "tied_head": True}}
    return {"identity": ident, "allowed": {run_of(_rnd(arm))}, "fingerprint": FP}


def _errs(i: int, outlier: bool) -> dict:
    errs = {p: {l: 0.30 + 0.01 * ((l * 7 + i) % 5) for l in range(36)} for p in ("attention", "ffn")}
    if outlier:
        errs["ffn"][7] = 40.0
    return errs


def _batch_record(arm: str, b: dict, i: int, kind: str, excluded: dict, ctx: dict, outlier: bool,
                  root: Path = C.REPO) -> dict:
    """One batch record as `r2_prep_driver.passes` writes it: MOS's four passes over exactly the derived terms."""
    errs = _errs(i, outlier)
    terms = RC.expected_terms(arm, excluded, root)
    kd = int(b["kd_total"])
    n_point = {p: sum(1 for t in terms["aux"] if t.endswith(f":{p}")) for p in ("attention", "ffn")}
    passes = {}
    for key, ts in terms.items():
        by = {t: errs[t.split(":")[1]][int(t.split(":")[0])] * kd for t in ts}
        passes[key] = {"ce_sum": 2.0 * kd, "kd_sum": 1.5 * kd, "ce_total": kd, "kd_total": kd,
                       "module_total": kd if ts else 0,
                       "module_sum": sum(v / (2 * n_point[t.split(":")[1]]) for t, v in by.items()),
                       "module_by_term": by}
    xx = (100.0 if kind == "full" else 4.0) * (1 + 0.01 * i)
    g = {"bb": 1.0, "aa": 2.0, "ff": 3.0, "af": 0.1, "ba": 0.1, "bf": 0.1, "xx": xx, "bx": 0.1, "x_minus_s": 0.0}
    tr = RC.trainable(arm, root)
    return {"schema": RC.STEP_SCHEMA, "run_id": run_of(_rnd(arm)), "arm": arm, "kind": kind, "step": int(b["step"]),
            "identity": ctx["identity"], "batch": {"block_indices": list(b["block_indices"]), "kd_total": kd},
            "passes": passes, "gram": {"whole": g, "by_category": {}, "by_block": {}}, "nonfinite_tensors": [],
            "rho": math.sqrt(xx), "layout": RC.record_layout(arm, excluded, root),
            "parameters": {"before": FP, "after": FP, "unchanged": True},
            "unique_trainable_parameters": tr["parameters"], "trainable_tensors": tr["tensors"]}


def _engineering(arm: str, ctx: dict, lam: float, excluded: dict, root: Path = C.REPO) -> dict:
    """An engineering record as `r2_prep_driver.engineering` writes a complete one, at the candidate's lambda."""
    from stages.multi_operator_initialization import prep_driver as PD
    from stages.multi_operator_initialization import r2_prep_driver as D
    terms = RC.expected_terms(arm, excluded, root)["aux"]
    cases = {name: {"steps": [{"seconds": 6.5, "kd_positions": 900, "grad_norm": 1.2, "module": 0.31,
                               "module_weight": lam, "loss": 2.1} for _ in range(n)],
                    "peak_allocated_gib": 34.3, "peak_reserved_gib": 36.0, "device_free_gib_after": 5.0,
                    "status": "OK", "registered_steps": n, "init_fingerprint": FP, "layout_terms": terms}
             for name, n in PD.engineering_cases(root).items()}
    return {"schema": D.ENGINEERING_SCHEMA, "run_id": run_of(_rnd(arm)), "arm": arm, "identity": ctx["identity"],
            "weight": lam,
            "excluded_terms": RC.excluded_of(excluded) or None, "objective": D.objective(arm, lam, excluded, root),
            "worst_case": PD.mos_diagnostic(root)["engineering"]["worst_case"], "cases": cases,
            "init_unchanged": True}


OUTLIERS = {W24: False, W16: True, D24: True}


def _arm_evidence(out: Path, arm: str, root: Path, outlier: bool) -> dict:
    rec = _init_record(root, arm)
    smoke = rec.pop("vllm_smoke")
    (out / arm / "checks").mkdir(parents=True, exist_ok=True)
    (out / arm / "init_record.json").write_text(json.dumps(rec, indent=1) + "\n")
    (out / arm / "checks" / "vllm_smoke.json").write_text(json.dumps(smoke, indent=1) + "\n")
    ctx = _ctx(arm, rec, root)
    ex = {"ffn": [7]} if outlier else {}
    for kind, excluded in (("full", {}), ("robust", ex)):
        if kind == "robust" and not outlier:
            continue
        d = out / arm / "calibration" / kind
        d.mkdir(parents=True, exist_ok=True)
        for i, b in enumerate(RC.registered_batches(root)):
            (d / f"step_{int(b['step']):05d}.json").write_text(
                json.dumps(_batch_record(arm, b, i, kind, excluded, ctx, outlier, root)))
    lam = RC.analyze_arm(arm, out, root, ctx=ctx)["lambda"]["value"]
    (out / arm / "calibration" / "engineering.json").write_text(json.dumps(_engineering(arm, ctx, lam, ex, root)))
    return ctx


def _root(tmp: Path, rnd=None) -> Path:
    """A temporary root holding the records the chain reads (copied from this tree)."""
    from stages.multi_operator_initialization import robust_calibration as RCAL
    rnd = _rnd(rnd)
    root = tmp / "root"
    rels = [C.rel(R2S.round2_path(rnd)), C.rel(R2S.selection_path(rnd)), C.rel(R2S.structure_path(rnd)),
            C.rel(RCAL.DESIGN), R2S.round2(rnd=rnd)["start"]["init_record"], C.rel(C.ROBUST_RECIPE), C.rel(C.ROUND),
            C.round_doc()["source"]["design"], C.rel(rnd.configs_dir / "execution.json"),
            "logs/stages/stage-1/module_output_supervision/plans/training_plan_mos_q24.json"]
    par = (R2S.round2(rnd=rnd)["start"].get("parent") or {})
    if par:
        rels.append(par["selection"])                  #: a start built by an earlier round: that round's selection
    for arm in R2.arm_names(rnd=rnd):
        a = R2.arm_entry(arm)
        rels += [C.rel(R2.design_path(arm)), C.rel(R2.expected_plan_path(arm)), a["config"]["path"],
                 a["child_config"]["path"]]
    for rel in dict.fromkeys(rels):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(C.REPO / rel, root / rel)
    return root


def _world(tmp: Path, monkeypatch, outliers: dict | None = None, rnd=None) -> SimpleNamespace:
    """A COMPLETE moi_r2_prep session on a temporary root: its issued authorization, its secured evidence (every
    candidate's init record, smoke check, full and -- with an outlier -- robust records, engineering record, the
    report) and its closeout. The issued implementation (git at the authorization's commit) is the report's."""
    from stages.multi_operator_initialization import r2_prep_driver as D
    rnd = _rnd(rnd)
    run = run_of(rnd)
    root = _root(tmp, rnd)
    scr = tmp / "scr"
    out = scr / "store" / "out"
    rep = {"schema": D.REPORT_SCHEMA, "run_id": run, "status": "COMPLETE", "attempt_chain": [],
           "contract": {"implementation_sha256": _impl()}, "calibration": {}}
    ctxs = {}
    for arm in R2.arm_names(root, rnd):
        ctxs[arm] = _arm_evidence(out, arm, root, (outliers or OUTLIERS)[arm])
        rep["calibration"][arm] = {"identity": ctxs[arm]["identity"], "fingerprint": FP}
    (out / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    rd = root / C.rel(C.LOGS / "runs" / run)
    (rd / "governance").mkdir(parents=True)
    (rd / "governance" / "authorization.json").write_text(json.dumps(
        {"stage_conditions": {"kind": rnd.kinds["prep"]}, "provenance_commit": "c0ffee" * 6 + "c0ff"}))
    (rd / "closeout").mkdir()
    (rd / "closeout" / "session_completion.json").write_text(json.dumps(
        {"kind": rnd.kinds["prep"], "status": "COMPLETE", "run_id": run, "scr": str(scr)}))
    monkeypatch.setattr(RC, "issued_implementation", lambda run_id, root=None: _impl())
    return SimpleNamespace(root=root, out=out, ctx=ctxs, report=rep)


def _rewrite(p: Path, fn) -> None:
    doc = json.loads(p.read_text())
    fn(doc)
    p.write_text(json.dumps(doc))


def test_a_persistent_outlier_needs_the_robust_passes_and_gives_their_lambda(tmp_path):
    rec = _init_record(C.REPO, W16)
    ctx = _arm_evidence(tmp_path, W16, C.REPO, True)
    a = RC.analyze_arm(W16, tmp_path, ctx=ctx)
    assert a["problems"] == [] and a["persistent"] == {"attention": [], "ffn": [7]} and a["rho"]["source"] == "robust"
    assert a["lambda"]["value"] == RC.RCAL.round_sig(0.25 / a["rho"]["median"])
    assert a["excluded_blocks"] == {"ffn": [{"logical_position": 7, "parameter_block": 7}]}
    assert a["retained_counts"] == {"attention": 36, "ffn": 35} and len(a["rho_full"]) == len(a["rho_robust"]) == 8
    assert rec["arm"] == W16
    #: robust records built on another set than the rule derives refuse (their layout, terms and module sums)
    for p in (tmp_path / W16 / "calibration" / "robust").glob("step_*.json"):
        b = next(x for x in RC.registered_batches() if f"step_{int(x['step']):05d}.json" == p.name)
        i = RC.registered_batches().index(b)
        p.write_text(json.dumps(_batch_record(W16, b, i, "robust", {"ffn": [8]}, ctx, True)))
    assert any("layout" in x for x in RC.analyze_arm(W16, tmp_path, ctx=ctx)["problems"])


def test_d24_s_excluded_terms_name_their_shared_parameter_blocks(tmp_path):
    ctx = _arm_evidence(tmp_path, D24, C.REPO, True)
    a = RC.analyze_arm(D24, tmp_path, ctx=ctx)
    sched = R2.arms()[D24]["depth"]["layer_to_block"]
    assert a["problems"] == [] and a["excluded_blocks"]["ffn"] == [{"logical_position": 7, "parameter_block": sched[7]}]


def test_no_outlier_reads_the_full_gradients_once(tmp_path):
    import statistics
    ctx = _arm_evidence(tmp_path, W24, C.REPO, False)
    a = RC.analyze_arm(W24, tmp_path, ctx=ctx)
    assert a["problems"] == [] and a["robust_equals_full"] and a["rho"]["source"] == "full"
    assert a["lambda"]["value"] == RC.RCAL.round_sig(0.25 / statistics.median(a["rho"]["per_batch"]))


def _batch_file(ev: Path, arm: str, kind: str, k: int = 0) -> Path:
    return sorted((ev / arm / "calibration" / kind).glob("step_*.json"))[k]


#: every way a record can be wrong, each refused by the one check the pod and the dev box share (P1 of the
#: 2026-12-31 review): the brief's own example (parameters.after / nonfinite_tensors edited, the same lambda before)
COUNTEREXAMPLES = {
    "another_init": lambda d: d["identity"]["inputs"].__setitem__("init_model_safetensors_sha256", "00" * 32),
    "another_candidate_s_record": lambda d: d.__setitem__("arm", W24),
    "another_config": lambda d: d["identity"]["inputs"].__setitem__("config_sha256", "00" * 32),
    "another_implementation": lambda d: d["identity"]["contract"].__setitem__(
        "scripts/stages/stage-1/multi_operator_initialization/r2_prep_driver.py", "00" * 32),
    "another_batch": lambda d: d["batch"]["block_indices"].__setitem__(0, 1),
    "another_kd_rows": lambda d: d["passes"]["aux"].__setitem__("kd_total", 1),
    "a_term_missing": lambda d: d["passes"]["aux"]["module_by_term"].pop("3:ffn"),
    "an_extra_term": lambda d: d["passes"]["attention"]["module_by_term"].__setitem__("3:ffn", 1.0),
    "another_schedule": lambda d: d["layout"]["schedule"].__setitem__(3, 0),
    "another_logical_count": lambda d: d["layout"].__setitem__("logical_layers", 28),
    "a_gradient_pass_missing": lambda d: d["passes"].pop("ffn"),
    "parameters_changed": lambda d: d["parameters"].__setitem__("after", "0f" * 32),
    "another_starting_point": lambda d: d["parameters"].update(before="0f" * 32, after="0f" * 32),
    "nonfinite_gradient_named": lambda d: d.__setitem__("nonfinite_tensors", ["model.layers.3.mlp.up_proj.weight"]),
    "nonfinite_gram": lambda d: d["gram"]["whole"].__setitem__("xx", float("nan")),
    "infinite_sum": lambda d: d["passes"]["aux"].__setitem__("module_sum", float("inf")),
    "zero_gradient_ratio": lambda d: d["gram"]["whole"].__setitem__("xx", 0.0),
    "zero_base_norm": lambda d: d["gram"]["whole"].__setitem__("bb", 0.0),
    "a_bool_for_a_number": lambda d: d["gram"]["whole"].__setitem__("aa", True),
    "a_string_for_a_number": lambda d: d["passes"]["base"].__setitem__("ce_sum", "1.0"),
    "a_ratio_not_the_gram_s": lambda d: d.__setitem__("rho", d["rho"] * 2),
    "no_ratio": lambda d: d.pop("rho"),
    "another_trainable_count": lambda d: d.__setitem__("unique_trainable_parameters", 1),
    "another_run": lambda d: d.__setitem__("run_id", "moi_prep_20261228_110428"),
    "another_schema": lambda d: d.__setitem__("schema", "aadistill.stage1.multi_operator_initialization.robust_calibration_step/v1"),
}


@pytest.mark.parametrize("kind", ["full", "robust"])
@pytest.mark.parametrize("name", sorted(COUNTEREXAMPLES))
def test_every_illegal_batch_record_is_refused_in_both_measurements(tmp_path, name, kind):
    ctx = _arm_evidence(tmp_path, D24, C.REPO, True)
    assert RC.analyze_arm(D24, tmp_path, ctx=ctx)["problems"] == []
    _rewrite(_batch_file(tmp_path, D24, kind, 3), COUNTEREXAMPLES[name])
    a = RC.analyze_arm(D24, tmp_path, ctx=ctx)
    assert a["problems"] and "lambda" not in a, name


def test_a_missing_or_unregistered_record_refuses(tmp_path):
    ctx = _arm_evidence(tmp_path, W24, C.REPO, False)
    p = _batch_file(tmp_path, W24, "full", 2)
    shutil.copyfile(p, p.parent / "step_00001.json")
    assert any("not a registered batch" in x for x in RC.analyze_arm(W24, tmp_path, ctx=ctx)["problems"])
    (p.parent / "step_00001.json").unlink()
    p.unlink()
    assert any("no record" in x for x in RC.analyze_arm(W24, tmp_path, ctx=ctx)["problems"])


def test_the_session_context_refuses_another_identity_chain_or_implementation(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch)
    rec = C.read_json(w.out / W24 / "init_record.json")
    ctx, bad = RC.session_context(W24, w.out, rec, w.root)
    assert bad == [] and ctx["allowed"] == {RUN} and ctx["fingerprint"] == FP
    other = {**rec, "checkpoint": {**rec["checkpoint"], "files_sha256": {**rec["checkpoint"]["files_sha256"],
                                                                         "model.safetensors": "00" * 32}}}
    assert any("init_model_safetensors_sha256" in x for x in RC.session_context(W24, w.out, other, w.root)[1])
    monkeypatch.setattr(RC, "issued_implementation", lambda run_id, root=None: {**_impl(), "x": "y"})
    assert any("issued" in x for x in RC.session_context(W24, w.out, rec, w.root)[1])
    monkeypatch.setattr(RC, "issued_implementation", lambda run_id, root=None: _impl())
    _rewrite(w.out / "report.json", lambda d: d.__setitem__("attempt_chain", ["moi_recal_20261229_201109"]))
    assert any("authorization" in x or "issued for" in x for x in RC.session_context(W24, w.out, rec, w.root)[1])


def test_a_complete_session_is_adopted_frozen_and_stands(tmp_path, monkeypatch):
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import r2_prep_driver as D
    w = _world(tmp_path, monkeypatch)
    assert D.completion_problems(w.out, w.root) == {}
    doc = RC.adopt(RUN, w.root)
    assert all(v["engineering_problems"] == [] for v in doc["arms"].values())
    for arm in R2.arm_names(w.root):
        rec = RC.freeze(arm, w.root)
        assert rec["status"] == "FROZEN" and RC.standing_problems(rec, w.root) == []
        assert rec["excluded_terms"] == ({"ffn": [7]} if OUTLIERS[arm] else None)
        assert L.r2_engineering_problems(arm, w.root) == []
    with pytest.raises(C.MOIError, match="never replaced"):
        RC.freeze(W24, w.root)


def test_a_freeze_is_bound_to_the_adoption_never_to_a_path_or_run_it_is_handed(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch)
    RC.adopt(RUN, w.root)
    ip = w.root / C.rel(R2.adopted_path(W16))
    good = ip.read_text()
    #: the adopted init record edited after the adoption
    _rewrite(ip, lambda d: d["checkpoint"]["files_sha256"].__setitem__("model.safetensors", "00" * 32))
    with pytest.raises(C.MOIError, match="not freezable"):
        RC.freeze(W16, w.root)
    ip.write_text(good)
    #: the adoption pointed at another evidence directory (a self-consistent copy elsewhere)
    res = w.root / C.rel(RC.RESULT)
    keep = res.read_text()
    _rewrite(res, lambda d: d.__setitem__("evidence", str(tmp_path / "elsewhere")))
    with pytest.raises(C.MOIError, match="not freezable"):
        RC.freeze(W16, w.root)
    res.write_text(keep)
    #: a record replaced after the adoption, even by another valid one
    p = _batch_file(w.out, W16, "robust", 0)
    _rewrite(p, lambda d: d.__setitem__("seconds", 9.9))
    with pytest.raises(C.MOIError, match="other records"):
        RC.freeze(W16, w.root)


def test_a_frozen_record_stops_standing_when_its_evidence_changes(tmp_path, monkeypatch):
    w = _world(tmp_path, monkeypatch)
    RC.adopt(RUN, w.root)
    rec = RC.freeze(D24, w.root)
    assert RC.standing_problems(rec, w.root) == []
    _rewrite(_batch_file(w.out, D24, "robust", 0), lambda d: d["gram"]["whole"].__setitem__("xx", 36.0))
    assert RC.standing_problems(rec, w.root)


def test_an_incomplete_session_is_not_complete_and_not_adopted(tmp_path, monkeypatch):
    from stages.multi_operator_initialization import r2_prep_driver as D
    w = _world(tmp_path, monkeypatch)
    _rewrite(_batch_file(w.out, W16, "full", 5), COUNTEREXAMPLES["parameters_changed"])
    bad = D.completion_problems(w.out, w.root)
    assert list(bad) == [f"{W16}:calibration"]
    with pytest.raises(C.MOIError, match="not complete"):
        RC.adopt(RUN, w.root)


ENGINEERING_COUNTEREXAMPLES = {
    "a_case_missing": lambda d: d["cases"].pop("module_worst"),
    "a_step_short": lambda d: d["cases"]["module_worst"]["steps"].pop(),
    "status_ok_no_peak": lambda d: d["cases"]["module_typical"].pop("peak_reserved_gib"),
    "reserved_below_allocated": lambda d: d["cases"]["module_typical"].__setitem__("peak_reserved_gib", 1.0),
    "an_out_of_memory_case": lambda d: d["cases"]["module_worst"].__setitem__("status", "OUT_OF_MEMORY"),
    "a_nonfinite_loss": lambda d: d["cases"]["module_typical"]["steps"][2].__setitem__("loss", float("nan")),
    "a_nonfinite_grad_norm": lambda d: d["cases"]["module_typical"]["steps"][0].__setitem__("grad_norm", float("inf")),
    "a_zero_second_step": lambda d: d["cases"]["module_typical"]["steps"][1].__setitem__("seconds", 0.0),
    "another_worst_case": lambda d: d["worst_case"].__setitem__("block_indices", [1, 2]),
    "round_1_s_engineering_weight": lambda d: d.__setitem__("weight", 0.019),
    "steps_at_another_weight": lambda d: d["cases"]["module_worst"]["steps"][0].__setitem__("module_weight", 0.019),
    "round_1_s_weight_throughout": lambda d: (d.__setitem__("weight", 0.019), [x.__setitem__("module_weight", 0.019)
                                              for c in d["cases"].values() for x in c["steps"]]),
    "another_set": lambda d: d.__setitem__("excluded_terms", {"ffn": [3]}),
    "another_objective": lambda d: d["objective"].__setitem__("points", ["ffn"]),
    "another_init_fingerprint": lambda d: d["cases"]["module_worst"].__setitem__("init_fingerprint", "0f" * 32),
    "other_terms_built": lambda d: d["cases"]["module_worst"]["layout_terms"].pop(),
    "the_init_changed": lambda d: d.__setitem__("init_unchanged", False),
    "another_identity": lambda d: d["identity"]["inputs"].__setitem__("config_sha256", "00" * 32),
    "another_run": lambda d: d.__setitem__("run_id", "moi_prep_20261228_110428"),
    "self_declared_success": lambda d: (d.__setitem__("problems", []),
                                        d["cases"]["module_worst"]["steps"].pop()),
}


@pytest.mark.parametrize("name", sorted(ENGINEERING_COUNTEREXAMPLES))
def test_every_incomplete_or_foreign_engineering_record_is_refused(tmp_path, name):
    from stages.multi_operator_initialization import r2_prep_driver as D
    ctx = _arm_evidence(tmp_path, D24, C.REPO, True)
    a = RC.analyze_arm(D24, tmp_path, ctx=ctx)
    eng = json.loads((tmp_path / D24 / "calibration" / "engineering.json").read_text())
    kw = dict(arm=D24, ctx=ctx, weight=a["lambda"]["value"], excluded=a["persistent"])
    assert D.engineering_problems(eng, **kw) == []
    ENGINEERING_COUNTEREXAMPLES[name](eng)
    assert D.engineering_problems(eng, **kw), name


def test_the_engineering_runs_the_candidate_s_own_lambda_and_set():
    from stages.multi_operator_initialization import r2_prep_driver as D
    obj = D.objective(D24, 3.1, {"attention": [], "ffn": [7]})
    assert obj["weight"] == 3.1 and obj["excluded_terms"] == {"ffn": [7]} and obj["diagnose_excluded"] is True
    assert "excluded_terms" not in D.objective(W24, 2.0, {"attention": [], "ffn": []})


# ---- 3b. resuming the passes: a valid batch is reused, an invalid one alone measured again -------------------------

class _FakeTrainer:
    def __init__(self, arm, excluded):
        self.arm, self.excluded, self._refused_steps = arm, excluded, 0


def _fake_measurement(monkeypatch, arm: str, outlier: bool, calls: list):
    """MOS's measurement functions replaced by the synthetic world's: each batch's passes and Gram are
    `_batch_record`'s, the fingerprint the session's."""
    from stages.module_output_supervision import driver as MD
    from stages.multi_operator_initialization import recal_driver as RD
    batches = RC.registered_batches()
    by_step = {int(b["step"]): (i, b) for i, b in enumerate(batches)}

    def gp(tr, step, device):
        calls.append((tr.excluded and "robust") or "full")
        i, b = by_step[step]
        kind = "robust" if tr.excluded else "full"
        r = _batch_record(arm, b, i, kind, tr.excluded, {"identity": {}}, outlier)
        return {"passes": r["passes"], "gram": r["gram"], "nonfinite_tensors": []}
    tr_count = RC.trainable(arm)

    class _P:
        def __init__(self, n):
            self.n = n

        def numel(self):
            return self.n
    named = [("w", _P(tr_count["parameters"] - (tr_count["tensors"] - 1)))] + \
        [(f"t{k}", _P(1)) for k in range(tr_count["tensors"] - 1)]
    monkeypatch.setattr(MD, "gradient_passes", gp)
    monkeypatch.setattr(MD, "_batch", lambda tr, s: (list(by_step[s][1]["block_indices"]), int(by_step[s][1]["kd_total"]), None))
    monkeypatch.setattr(MD, "fingerprint", lambda m: FP)
    monkeypatch.setattr(MD, "named_trainable", lambda tr: named)
    monkeypatch.setattr(RD, "trainer_layout", lambda tr: RC.record_layout(arm, tr.excluded))


def _passes(out: Path, arm: str, ctx: dict, excluded: dict, kind: str):
    from stages.multi_operator_initialization import r2_prep_driver as D
    env = SimpleNamespace(arm=arm, trainer=_FakeTrainer(arm, excluded), student=object())
    return D.passes(env, kind, out, "cpu", RUN, SimpleNamespace(mark=lambda m: None), ctx, excluded, None)


def test_a_resumed_session_measures_only_the_invalid_batches_and_reads_what_one_run_reads(tmp_path, monkeypatch):
    calls = []
    _fake_measurement(monkeypatch, D24, True, calls)
    rec = _init_record(C.REPO, D24)
    ctx = _ctx(D24, rec)
    once = tmp_path / "once"
    _passes(once, D24, ctx, {}, "full")
    _passes(once, D24, ctx, {"ffn": [7]}, "robust")
    ref = RC.analyze_arm(D24, once, ctx=ctx)
    assert ref["problems"] == [] and len(calls) == 16
    #: an earlier attempt's records, three of them made invalid (the brief's examples) and one lost
    resumed = tmp_path / "resumed"
    shutil.copytree(once, resumed)
    _rewrite(_batch_file(resumed, D24, "full", 1), COUNTEREXAMPLES["parameters_changed"])
    _rewrite(_batch_file(resumed, D24, "full", 4), COUNTEREXAMPLES["a_gradient_pass_missing"])
    _rewrite(_batch_file(resumed, D24, "robust", 6), COUNTEREXAMPLES["nonfinite_gram"])
    _batch_file(resumed, D24, "robust", 2).unlink()
    calls.clear()
    f = _passes(resumed, D24, ctx, {}, "full")
    r = _passes(resumed, D24, ctx, {"ffn": [7]}, "robust")
    assert calls == ["full", "full", "robust", "robust"]
    assert sorted(f["reuse_refused"]) == sorted(int(RC.registered_batches()[k]["step"]) for k in (1, 4))
    assert sum(v["reused"] for v in f["batches"].values()) == 6 and sum(v["reused"] for v in r["batches"].values()) == 6
    got = RC.analyze_arm(D24, resumed, ctx=ctx)
    assert got["problems"] == []
    for k in ("persistent", "counts", "rho_full", "rho_robust", "rho", "lambda", "retained_counts"):
        assert got[k] == ref[k], k
    #: records of another identity (another attempt's tree) are measured again, every one
    calls.clear()
    _passes(resumed, D24, {**ctx, "identity": {**ctx["identity"], "contract": {**_impl(), "x": "y"}}}, {}, "full")
    assert calls == ["full"] * 8


def test_the_passes_refuse_a_trainer_that_builds_another_layout_or_starts_elsewhere(tmp_path, monkeypatch):
    from stages.multi_operator_initialization import r2_prep_driver as D
    from stages.multi_operator_initialization import recal_driver as RD
    calls = []
    _fake_measurement(monkeypatch, D24, True, calls)
    ctx = _ctx(D24, _init_record(C.REPO, D24))
    monkeypatch.setattr(RD, "trainer_layout", lambda tr: RC.record_layout(D24, {"ffn": [8]}))
    with pytest.raises(D.DriverError, match="layout"):
        _passes(tmp_path, D24, ctx, {"ffn": [7]}, "robust")
    monkeypatch.setattr(RD, "trainer_layout", lambda tr: RC.record_layout(D24, tr.excluded))
    with pytest.raises(D.DriverError, match="fingerprint"):
        _passes(tmp_path, D24, {**ctx, "fingerprint": "0f" * 32}, {}, "full")
    assert calls == []


def test_the_unit_config_is_a_valid_trainer_config_with_and_without_an_exclusion():
    from aadistill.training import module_output as MO
    from stages.multi_operator_initialization import r2_prep_driver as D
    full = D.unit_config(W16, 1.0, None, student_path="/x", out_dir="/y")["loss"]["module_output"]
    rob = D.unit_config(W16, 1.0, {"ffn": [3]}, student_path="/x", out_dir="/y")["loss"]["module_output"]
    assert "excluded_terms" not in full and rob["excluded_terms"] == {"ffn": [3]} and rob["diagnose_excluded"] is True
    for cfg in (full, rob):
        MO.validate_config(cfg)


# ---- 4. slicing and gates ------------------------------------------------------------------------------------------

def _tiny(tmp_path: Path):
    """A synthetic teacher (8 query heads in 2 KV groups, FFN 8, 3 blocks), its 'start' (6 heads, FFN 6 per block: the
    teacher sliced at the start's selection) and a candidate's plan (4 of the start's heads, 4 of its neurons; blocks
    0 and 2 kept, renumbered)."""
    import torch
    from stages.multi_operator_initialization import r2_prep_driver as D
    g = torch.Generator().manual_seed(0)
    hid, hd, nq, ff, layers = 8, 2, 8, 8, 3
    t = {}
    for r in range(layers):
        b = f"model.layers.{r}."
        t[b + "self_attn.q_proj.weight"] = torch.randn(nq * hd, hid, generator=g).bfloat16()
        t[b + "self_attn.o_proj.weight"] = torch.randn(hid, nq * hd, generator=g).bfloat16()
        for n in D.BLOCK_TENSORS:
            shape = (hd,) if "self_attn" in n and "norm" in n else (hid,) if "norm" in n else (2 * hd, hid)
            t[b + n] = torch.randn(*shape, generator=g).bfloat16()
        t[b + "mlp.gate_proj.weight"] = torch.randn(ff, hid, generator=g).bfloat16()
        t[b + "mlp.up_proj.weight"] = torch.randn(ff, hid, generator=g).bfloat16()
        t[b + "mlp.down_proj.weight"] = torch.randn(hid, ff, generator=g).bfloat16()
    t["model.embed_tokens.weight"] = torch.randn(5, hid, generator=g).bfloat16()
    t["model.norm.weight"] = torch.randn(hid, generator=g).bfloat16()
    start_h = {str(b): [0, 1, 3, 4, 6, 7] for b in range(layers)}            #: 3 per group of 4
    start_f = {str(b): [0, 2, 3, 5, 6, 7] for b in range(layers)}
    sp = {"blocks": [[r, r] for r in range(layers)], "head_dim": hd, "teacher_heads": start_h, "teacher_ffn": start_f}
    start = D.slice_tensors(t.__getitem__, sp, "teacher")
    cand_t_h = {str(b): [1, 3, 4, 6] for b in range(layers)}               #: 2 per group, inside the start's
    cand_t_f = {str(b): [2, 3, 6, 7] for b in range(layers)}
    plan = {"blocks": [[0, 0], [1, 2]], "head_dim": hd,
            "start_heads": {b: [start_h[b].index(h) for h in v] for b, v in cand_t_h.items()},
            "start_ffn": {b: [start_f[b].index(n) for n in v] for b, v in cand_t_f.items()},
            "teacher_heads": cand_t_h, "teacher_ffn": cand_t_f,
            "start_teacher_heads": start_h, "start_teacher_ffn": start_f}
    return t, start, plan


def test_slicing_the_start_equals_slicing_the_teacher_and_the_gates_catch_one_element(tmp_path):
    import torch
    from safetensors import safe_open
    from stages.multi_operator_initialization import r2_prep_driver as D
    t, start, plan = _tiny(tmp_path)
    built = D.slice_tensors(start.__getitem__, plan, "start")
    want = D.slice_tensors(t.__getitem__, plan, "teacher")
    assert sorted(built) == sorted(want) and all(torch.equal(built[k], want[k]) for k in want)
    assert "model.layers.1.mlp.down_proj.weight" in built and "model.layers.2.mlp.down_proj.weight" not in built
    D.save_child(built, tmp_path / "init", "{}\n")
    assert sorted(p.name for p in (tmp_path / "init").iterdir()) == ["config.json", "model.safetensors"]
    with safe_open(str(tmp_path / "init" / "model.safetensors"), framework="pt") as f:
        ok = D.gates(set(f.keys()), f.get_tensor, start.__getitem__, t.__getitem__, plan)
    assert set(ok) == set(R2.GATES) and all(v["equal"] for v in ok.values())
    built["model.layers.1.mlp.down_proj.weight"][0, 0] += 1
    D.save_child(built, tmp_path / "bad", "{}\n")
    with safe_open(str(tmp_path / "bad" / "model.safetensors"), framework="pt") as f:
        bad = D.gates(set(f.keys()), f.get_tensor, start.__getitem__, t.__getitem__, plan)
    assert not bad["ffn_neurons_equal_teacher_slices"]["equal"] and not bad["built_equals_start_slices"]["equal"]
    assert bad["attention_equals_teacher_slices"]["equal"]
    start["model.layers.2.self_attn.k_proj.weight"][0, 0] += 1             #: a start that is not its record's
    assert not D.start_blocks_vs_teacher(start.__getitem__, t.__getitem__, plan)["equal"]


def test_the_slice_plan_reads_every_list_from_the_committed_selection():
    from stages.multi_operator_initialization import r2_prep_driver as D
    for arm, q, f, n in ((W24, 24, 1920, 36), (W16, 16, 2560, 36), (D24, 24, 3200, 28)):
        p = D.slice_plan(arm)
        assert len(p["blocks"]) == n and p["start"]["model_safetensors_sha256"].startswith("1d37d5f9")
        assert all(len(p["start_heads"][str(r)]) == q and len(p["start_ffn"][str(r)]) == f for _j, r in p["blocks"])
    d = D.slice_plan(D24)
    assert d["blocks"][13] == [13, 17] and d["blocks"][-1] == [27, 35]
    assert D.slice_plan(W24)["start_heads"]["0"] == list(range(24))


def test_the_recorded_real_bytes_check_passed_for_every_candidate():
    from stages.multi_operator_initialization import round2_bytes as RB
    doc = C.read_json(C.REPO / C.rel(RB.RESULT))
    assert doc["all_equal"] and sorted(doc["arms"]) == sorted(R2.arm_names())
    assert doc["objects"]["start"]["equal"] and doc["objects"]["teacher"]["equal"]
    assert doc["arms"][D24]["blocks_checked"] == [[0, 0], [13, 17], [27, 35]]


def test_the_driver_s_contract_holds_on_this_tree(tmp_path):
    from stages.multi_operator_initialization import r2_prep_driver as D
    c = D.contract()
    assert c["arms"] == R2.arm_names() and c["start"]["model_safetensors_sha256"].startswith("1d37d5f9")


def _build_record(tmp: Path, arm: str) -> dict:
    """A build record (`r2_prep_driver.build`'s) of ``arm`` with its products on disk at the bytes it names."""
    import hashlib
    rec = _init_record(C.REPO, arm)
    for k in ("relay", "vllm_smoke", "schema", "status"):
        rec.pop(k, None)
    prod = tmp / arm / "products"
    (prod / "init").mkdir(parents=True)
    (prod / "mapping").mkdir(parents=True)
    (prod / "init" / "model.safetensors").write_bytes(arm.encode() * 1000)
    (prod / "init" / "config.json").write_text((C.REPO / R2.arms()[arm]["child_config"]["path"]).read_text())
    (prod / "mapping" / "slicing.json").write_text('{"arm": "%s"}\n' % arm)
    w = hashlib.sha256((prod / "init" / "model.safetensors").read_bytes()).hexdigest()
    m = C.sha256_file(prod / "mapping" / "slicing.json")
    rec["checkpoint"]["files_sha256"]["model.safetensors"] = w
    rec["checkpoint"]["shards"][0]["sha256"] = w
    rec["mapping"] = {"sha256": m, "content_digest": m, "files_sha256": {"slicing.json": m}}
    return rec


def _copy_ok(calls):
    def copy(files, prefix, want, *, nbytes, d, scratch, message, end_by=None):
        calls.append((prefix, sorted(files), nbytes))
        return {"relay": "AlphaAvatar/aadistill-artifacts", "prefix": prefix, "files_sha256": dict(want),
                "downloaded_sha256": dict(want), "verified": True, "uploaded": sorted(want)}
    return copy


def test_a_persisted_candidate_is_verified_group_by_group_before_its_record_is_written(tmp_path):
    from stages.multi_operator_initialization import r2_prep_driver as D
    st = SimpleNamespace(mark=lambda m: None)
    b = _build_record(tmp_path / "work", D24)
    calls = []
    rec = D.persist(b, tmp_path / "out", tmp_path / "work", RUN, st, copy_fn=_copy_ok(calls))
    assert [c[1] for c in calls] == [["init/config.json", "init/model.safetensors"], ["mapping/slicing.json"]]
    assert calls[0][0] == calls[1][0] == D.relay_prefix(D24, b) and calls[0][0].startswith(
        "durable/stage1_multi_operator_initialization_r2/")
    assert (tmp_path / "out" / D24 / "init_record.json").is_file() and rec["relay"]["init"]["verified"] is True
    assert [x for x in R2.record_problems(D24, rec, smoke=D._SMOKE_PLACEHOLDER) if "smoke" not in x] == []
    #: a verifying download of other bytes refuses: no init record, the relay answers kept
    b2 = _build_record(tmp_path / "work2", W16)

    def mismatch(files, prefix, want, **k):
        return {"prefix": prefix, "files_sha256": dict(want), "verified": False, "outcome": "mismatch",
                "downloaded_sha256": {x: "00" * 32 for x in want}}
    with pytest.raises(D.DriverError, match="not its manifest verified"):
        D.persist(b2, tmp_path / "out2", tmp_path / "work2", RUN, st, copy_fn=mismatch)
    assert not (tmp_path / "out2" / W16 / "init_record.json").exists()
    assert (tmp_path / "out2" / W16 / "records" / "relay.json").is_file()
    #: local products that are not the build's bytes are never sent
    (tmp_path / "work2" / W16 / "products" / "init" / "model.safetensors").write_bytes(b"x")
    with pytest.raises(D.DriverError, match="not the build's"):
        D.persist(b2, tmp_path / "out3", tmp_path / "work2", RUN, st, copy_fn=_copy_ok([]))


def test_each_candidate_is_durable_before_the_next_is_built(tmp_path, monkeypatch):
    """A third candidate's failed build leaves the first two durable with their init records (2026-12-31 review)."""
    from stages.multi_operator_initialization import r2_prep_driver as D
    from stages.multi_operator_initialization import recal_driver as RD
    from stages.teacher_modes import full_search as FS
    order = []
    monkeypatch.setattr(D, "host", lambda work, root=None, **k: {})
    monkeypatch.setattr(RD, "fetch_pack", lambda work: {"seconds": 0.0, "inputs": {}, "pack_dir": work})
    monkeypatch.setattr(D, "fetch_start", lambda work, root=None, **k: {"seconds": 0.0, "identity": {}})
    monkeypatch.setattr(FS, "load_root", lambda device: (object(), {"root_teacher_sha256": R2S.round2()["teacher"][
        "root_teacher_sha256"]}))

    def build(arm, *a, **k):
        order.append(("build", arm))
        if arm == D24:
            raise D.DriverError("the third build fails")
        return _build_record(tmp_path / "work", arm)

    def persist(b, out, work, run_id, status, root=C.REPO, copy_fn=None, deadline=None):
        order.append(("persist", b["arm"]))
        return D.persist.__wrapped__(b, out, work, run_id, status, root, copy_fn=_copy_ok([]), deadline=deadline)
    persist.__wrapped__ = D.persist
    monkeypatch.setattr(D, "build", build)
    monkeypatch.setattr(D, "persist", persist)
    report = {"contract": {"implementation_sha256": _impl()}}
    with pytest.raises(D.DriverError, match="third build"):
        D.run(tmp_path / "out", tmp_path / "work", "cpu", SimpleNamespace(mark=lambda m: None), RUN, None, "/x",
              report, R2.arm_names())
    assert order == [("build", W24), ("persist", W24), ("build", W16), ("persist", W16), ("build", D24)]
    assert all((tmp_path / "out" / a / "init_record.json").is_file() for a in (W24, W16))
    assert report["builds"] == {W24: {"run_id": RUN, "reused": False}, W16: {"run_id": RUN, "reused": False}}


def test_the_host_plan_counts_every_saved_init_and_fits_the_registered_disk():
    from stages.multi_operator_initialization import r2_prep_driver as D
    p = D.resource_plan()
    st = _st()
    inits = sum(a["final"]["checkpoint_bytes"]["init_bf16"] for a in st["arms"].values())
    assert p["round2_sizes"]["inits_bf16_sum"] == inits
    assert p["container_min_bytes"] > p["host_need_bytes"] > inits
    assert p["disk"]["quota_need_bytes"] <= R2S.round2()["gpu"]["container_disk_gb"]["prep"] * 10 ** 9


# ---- 5. the launcher's kinds ---------------------------------------------------------------------------------------

def _command(kind: str, arm: str | None = None, resume: str | None = None) -> str:
    """The launch command as an issued artifact builds it: a training artifact binds its attempt's terms (its unit
    deadline), so the command reads no grant -- a closed kind's grant refuses every new issue, never a command."""
    from stages.multi_operator_initialization import launch as L
    spec = L.launch_spec(kind, minutes=30.0, resume_from=resume, arm=arm)
    sc = ({"attempt_terms": json.dumps({"unit_deadline_hours": 20.0, "driver_minutes": 1400.0})}
          if kind == L.R2TRAIN else {})
    ctx = SimpleNamespace(args=SimpleNamespace(run_id="moi_r2_prep_20270101_000000", dry_run=True),
                          evidence={"billed_window_deadline_utc": "2027-01-01T06:00:00Z",
                                    "relay_need": {"peak_bytes": 1, "object_allowance_bytes": 0, "allocated": True}},
                          auth=SimpleNamespace(stage_conditions=sc))
    return spec.command(ctx, None)


def _driver_args(cmd: str, driver: str) -> list[str]:
    toks = shlex.split(cmd.split(";")[0])
    i = next(k for k, x in enumerate(toks) if x.endswith(driver))
    return toks[i + 1:]


def test_the_prep_kind_s_command_is_the_driver_s_command_line_with_and_without_a_resume():
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import r2_prep_driver as D
    assert L.VARIANT.custom[L.R2PREP].driver.endswith("r2_prep_driver.py")
    a = D.parser().parse_args(_driver_args(_command(L.R2PREP), "r2_prep_driver.py"))
    assert a.run_id and a.out and a.work and a.status and a.device == "cuda" and a.resume is None
    assert a.vllm_python == "/opt/vllm/bin/python" and a.session_deadline_utc == "2027-01-01T06:00:00Z"
    spec = "transfer/stage1_multi_operator_initialization/moi_r2_prep_x/resume_moi_r2_prep_x.tgz@" + "0" * 64
    b = D.parser().parse_args(_driver_args(_command(L.R2PREP, resume=spec), "r2_prep_driver.py"))
    assert b.resume.endswith("/resume_moi_r2_prep_x.tgz") and b.resume.startswith("/")


def test_the_train_kind_runs_one_candidate_s_formal_plan_on_one_gpu(monkeypatch):
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    assert L.VARIANT.train_kinds[L.R2TRAIN] == (W24, W16, D24) and L.R2TRAIN not in L.VARIANT.pair_kinds
    #: no formal plan exists before the freeze: its relay root is read from the expected plan (the same root)
    monkeypatch.setattr(S, "kind_relay_root", lambda v, kind, arms: C.read_json(
        C.REPO / C.rel(R2.expected_plan_path(arms[0])))["relay_prefix_root"])
    for arm in R2.arm_names():
        args = _driver_args(_command(L.R2TRAIN, arm=arm), "train_driver.py")
        assert args[args.index("--plan") + 1] == C.rel(R2.formal_plan_path(arm))
        assert args[args.index("--prefix-root") + 1] == R2S.round2()["storage"]["relay_prefix_root"]
    with pytest.raises(Exception):
        L.VARIANT.arm_of(L.R2TRAIN, None)                          #: --arm is required


def test_the_driver_registers_the_adapters_in_a_fresh_process(tmp_path):
    """Round 1's first prep session died at the teacher's load: a fresh interpreter's adapter registry is empty and the
    driver never filled it (a test suite's imports hide it). In a new interpreter: empty before, resolvable when the run
    starts, with the launcher's arguments."""
    import subprocess
    code = f"""
import sys
for p in ("src", "scripts", "scripts/stages/stage-1", "scripts/stages/stage-0/calibration_volume"):
    sys.path.insert(0, p)
from aadistill.initialization.specs.arch import get_adapter
from stages.multi_operator_initialization import r2_prep_driver as D
try:
    get_adapter("qwen3"); print("PRE-REGISTERED")
except KeyError:
    print("EMPTY")
seen = {{}}
def fake_run(*a, **k):
    seen["family"] = get_adapter("qwen3").family
D.contract = lambda root=D.C.REPO, **k: {{"arms": D.R2.arm_names()}}
D.run = fake_run
rc = D.main(["--run-id", "t", "--out", "{tmp_path}/o", "--work", "{tmp_path}/w", "--status", "{tmp_path}/s",
             "--device", "cuda", "--vllm-python", "/opt/vllm/bin/python"])
print("RC", rc, seen.get("family"))
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=600)
    lines = [x for x in r.stdout.splitlines() if not x.startswith("MARKER:")]
    assert " ".join(lines).split() == ["EMPTY", "RC", "0", "qwen3"], r.stdout + r.stderr[-2000:]


def test_a_launcher_archive_of_this_kind_is_taken_over_and_a_foreign_one_refused(tmp_path):
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import r2_prep_driver as D
    from stages.teacher_parent_initialization import launch as TL
    src = tmp_path / "scr" / "store" / "out"
    (src / W24 / "calibration" / "full").mkdir(parents=True)
    (src / W24 / "calibration" / "full" / "step_00000.json").write_text('{"run_id": "r0"}\n')
    (src / "report.json").write_text(json.dumps({"schema": D.REPORT_SCHEMA, "run_id": "r0", "attempt_chain": []}))
    tgz = tmp_path / "scr" / "resume_r0.tgz"
    TL.resume_archive(tmp_path / "scr", tgz, out=src, manifest=S.resume_manifest(L.VARIANT, L.R2PREP, None, src, "r0"))
    out = tmp_path / "new"
    got = D.take_over(tgz, out, "r1")
    assert got["source_runs"] == ["r0"] and f"{W24}/calibration/full/step_00000.json" in got["reusable"]
    assert not (out / "report.json").exists()                     #: the earlier report is never this attempt's
    bad = tmp_path / "scr2" / "store" / "out"
    (bad / "x").mkdir(parents=True)
    (bad / "x" / "a.json").write_text("{}\n")
    tgz2 = tmp_path / "scr2" / "r.tgz"
    TL.resume_archive(tmp_path / "scr2", tgz2, out=bad, manifest=S.resume_manifest(L.VARIANT, L.ROBUST, None, bad, "r9"))
    with pytest.raises(D.DriverError):
        D.take_over(tgz2, tmp_path / "new2", "r1")


def test_every_training_session_is_refused_before_its_init_coefficient_and_plan_exist(tmp_path):
    from stages.multi_operator_initialization import launch as L
    root = _root(tmp_path)                       #: the prepared state: the records, no adoption, freeze or formal plan
    for arm in R2.arm_names(root):
        r = L.r2_train_ready(arm, {}, root, dev={"free_bytes": 10 ** 13, "free_gib": 9999})
        assert not r["ok"]
        assert r["checks"]["init"] and "NOT BUILT" in r["checks"]["init"][0]
        assert any("UNDETERMINED" in x for x in r["checks"]["coefficient"])
        assert r["checks"]["formal_plan"] and r["checks"]["engineering"]
    assert not L.r2_train_ready("moi_r2_ffn896_q8", {})["ok"]       #: the superseded ~1B arms are no candidate


@pytest.mark.skipif(not _table_here(), reason="FAA's FFN score table is a local artifact of the dev box")
def test_the_prep_session_is_ready_on_this_tree_but_for_the_live_reads(monkeypatch):
    from stages.multi_operator_initialization import launch as L
    assert not L.r2_prep_ready(None, {}, dev={"free_bytes": 10 ** 13, "free_gib": 9999})["ok"]   #: no live position
    monkeypatch.setattr(L, "r2_start_on_relay", lambda root=None, rnd=None: [])
    r = L.r2_prep_ready(None, {"position": {"account_pods": [], "account_volumes": []}},
                        dev={"free_bytes": 10 ** 13, "free_gib": 9999})
    #: every check but "owed" stands on this tree; "owed" refuses exactly when every init is adopted and every
    #: coefficient frozen (a session after both decides nothing)
    done = all((C.REPO / C.rel(R2.adopted_path(a))).is_file() and (C.REPO / C.rel(R2.coefficient_path(a))).is_file()
               for a in R2.arm_names())
    assert {k: v for k, v in r["checks"].items() if k != "owed" and v} == {}, r["problems"]
    assert bool(r["checks"]["owed"]) == done and r["ok"] == (not done)
    r = L.r2_prep_ready(None, {"position": {"account_pods": ["p1"], "account_volumes": []}},
                        dev={"free_bytes": 10 ** 13, "free_gib": 9999})
    assert not r["ok"] and r["checks"]["account"]


def test_a_final_moves_to_the_dev_box_only_after_its_session_evaluated_it(tmp_path):
    """The decided schedule (2026-12-31, section 6): a candidate's final is relocated (the verified tool) only after its
    moi_r2_train session closed out COMPLETE for THAT arm, and its relay copy retired only when no staying path shares
    its LFS objects; the relay peak is then one rotation beside the inits."""
    from stages.multi_operator_initialization import round2_quote as Q
    from stages.multi_operator_initialization import round2_relocate as RL
    root = _root(tmp_path)
    run = "moi_r2_train_20990101_000000"
    assert any("no closeout" in x for x in RL.session_problems(W24, run, root))
    rd = root / C.rel(C.LOGS / "runs" / run)
    (rd / "closeout").mkdir(parents=True)
    done = {"kind": "moi_r2_train", "arm": W24, "status": "COMPLETE", "run_id": run}
    (rd / "closeout" / "session_completion.json").write_text(json.dumps({**done, "status": "INCOMPLETE"}))
    assert any("not a COMPLETE" in x for x in RL.session_problems(W24, run, root))
    (rd / "closeout" / "session_completion.json").write_text(json.dumps(done))
    assert any("no sealed final" in x for x in RL.session_problems(W24, run, root))
    prefix = f"durable/stage1_multi_operator_initialization_r2/{W24}/{W24}-s20260726/final/abcd"
    fin = rd / "evidence" / f"{W24}-s20260726" / "final.json"
    fin.parent.mkdir(parents=True)
    fin.write_text(json.dumps({"prefix": prefix, "files_sha256": {"model.safetensors": "ab" * 32}}))
    assert RL.session_problems(W24, run, root) == []
    assert any("not a COMPLETE" in x for x in RL.session_problems(W16, run, root))     #: another arm's session
    o = RL.obj(W24, run, root)
    assert o["retention"] == C.rel(R2.finals_path(W24)) and o["expected"] == {
        "n_parameters": 1674968576, "dtype": "F32", "num_hidden_layers": 36} and o["tombstone_prefix"].endswith("w24")
    tree = {f"{prefix}/model.safetensors": {"oid": "o1", "size": 10}, f"{prefix}/config.json": {"oid": None, "size": 1}}
    assert RL.release_problems(W24, run, tree, root) == []
    tree["other/kept/model.safetensors"] = {"oid": "o1", "size": 10}
    assert any("shared" in x for x in RL.release_problems(W24, run, tree, root))
    st = Q.storage()
    b = st["bytes"]
    assert b["relay_peak"] == b["inits_bf16"] + max(b["per_arm_need"].values()) < b["relay_peak_if_finals_stayed"]
    assert st["schedule"]["order"] == R2.arm_names() == [W24, W16, D24]


def test_the_superseded_proposal_is_a_record_not_a_task():
    rec = C.read_json(C.REPO / "logs/stages/stage-1/multi_operator_initialization/plans/round2/"
                               "superseded_1b_three_arms.json")
    assert rec["status"] == "SUPERSEDED" and rec["proposal"]["commit"].startswith("d679bcef")
    for p in rec["void"]["proposals"]:
        assert not (C.REPO / p).exists()
    from stages.depth_merge import common as DC
    assert not [a for a in DC.ARMS if a in rec["proposal"]["arms"]]


# ---- 6. analysis and quote -----------------------------------------------------------------------------------------

def test_the_three_pair_rule_counts_m_3_and_gates_the_second_mode():
    from stages.multi_operator_initialization import round2_analysis as RA
    reg = RA.registered()
    assert reg["pairs"] == [(W24, W16), (D24, W24), (D24, W16)]
    groups = {f"g{i}": [f"i{i}"] for i in range(200)}
    seed = reg["seed"]
    y = {}
    for arm, acc in ((W24, 0.80), (W16, 0.30), (D24, 0.31)):
        for mode in ("H-T", "H-N"):
            y.setdefault(arm, {})[mode] = {seed: {f"i{i}": int((i * 37 % 100) < acc * 100) for i in range(200)}}
    d = RA.decide_from(y, reg, groups)
    ht = [v for k, v in d["H-T"].items() if not k.startswith("_")]
    assert all(v["holm_m"] == 3 for v in ht) and not all(v["rejected"] for v in ht)
    assert all(v["status"] == "descriptive_only" or "serial gatekeeping" in v.get("why", "")
               for k, v in d["H-N"].items() if not k.startswith("_"))


def test_the_quote_prices_every_session_by_the_launcher_and_the_proposals_are_the_launcher_s():
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import round2_quote as Q
    q = C.read_json(C.REPO / C.rel(Q.OUT))
    assert set(q["train"]) == set(R2.arm_names())
    for t in [q["prep"], *q["train"].values()]:
        assert float(t["cap"]["all_in_usd"]) >= t["expected_usd"] > 0
    #: a COMPLETE prep (adopted) is spent and in the live position: it owes nothing more and is never re-deducted
    prep_need = 0.0 if q["prep"].get("done") else float(q["prep"]["cap"]["all_in_usd"]) + 1.0
    assert math.isclose(q["funding"]["need_prep_usd"], prep_need, abs_tol=1e-3)
    assert math.isclose(q["funding"]["need_total_usd"], prep_need + sum(
        float(t["cap"]["all_in_usd"]) for t in q["train"].values()) + 3 * 1.0, abs_tol=1e-3)
    #: the third review (2026-12-31) decided the three candidates at once; each final's longest wait for the
    #: allocator's slot lies inside its hard window, so no storage wait costs more than its cap
    assert q["schedules"]["recommended"] == q["schedules"]["decided"]["schedule"] == "parallel_three_pods"
    par = q["schedules"]["parallel_three_pods"]
    assert set(par["arms"]) == set(R2.arm_names()) and all(a["wait_fits_the_window"] for a in par["arms"].values())
    assert par["final_room_wait_s"] == L.r2_final_room_wait_s()
    prep = C.read_json(C.REPO / C.rel(R2.proposal_path(L.R2PREP)))
    train = C.read_json(C.REPO / C.rel(R2.proposal_path(L.R2TRAIN)))
    assert prep["decision"] == train["decision"] == "PENDING"
    assert S.driver_minutes(L.VARIANT, L.R2PREP, None) == q["prep"]["driver_minutes"]
    for arm in R2.arm_names():
        k = S.session_terms(L.VARIANT, L.R2TRAIN, arm, train)
        assert k["attempt_rule"]["training"]["total_steps"] == 9701
        assert k["per_session_hard_cap_usd"] == q["train"][arm]["cap"]["all_in_usd"]


# ---- 7. the formal chain on a synthetic adopted init (a temporary root; nothing real is written) -------------------

def _synthetic_root(tmp: Path, arm: str, monkeypatch) -> tuple[Path, Path]:
    """A temporary root holding a COMPLETE prep session with no persistent outlier (`_world`), adopted and ``arm``'s
    coefficient frozen by the chain (`round2_calibration.adopt`, `freeze`)."""
    w = _world(tmp, monkeypatch, outliers={x: False for x in R2.arm_names()})
    RC.adopt(RUN, w.root)
    RC.freeze(arm, w.root)
    return w.root, w.root / C.rel(R2.adopted_path(arm))


@pytest.mark.parametrize("arm", [W24, D24])
def test_the_formal_plan_derives_from_an_adopted_init_and_a_frozen_coefficient_only(tmp_path, arm, monkeypatch):
    from stages.depth_merge import common as DC
    from stages.depth_merge import plan as PL
    root, ip = _synthetic_root(tmp_path, arm, monkeypatch)
    assert R2.record_problems(arm, C.read_json(ip), root) == []
    with pytest.raises(C.MOIError, match="round2.py write"):      #: the design still names an UNDETERMINED term
        R2.formal_output(arm, root)
    dp = root / C.rel(R2.design_path(arm))
    dp.write_text(json.dumps(R2.design(arm, root), indent=1, ensure_ascii=False) + "\n")
    monkeypatch.setitem(DC.ARMS, arm, (DC.ARMS[arm][0], dp, DC.ARMS[arm][2]))
    p, text = R2.formal_output(arm, root)
    plan = json.loads(text)
    u = plan["units"][0]["config"]
    w = C.read_json(root / C.rel(R2.coefficient_path(arm)))["weight"]
    assert plan["init_record"]["path"] == C.rel(R2.adopted_path(arm)) and plan["init_record"]["sha256"]
    assert u["loss"]["module_output"]["weight"] == w > 0 and "excluded_terms" not in u["loss"]["module_output"]
    assert u["lineage"]["initialization"]["model_safetensors_sha256"] == C.read_json(ip)["checkpoint"]["files_sha256"][
        "model.safetensors"]
    assert plan["coefficient"]["status"] == "FROZEN" and plan["relay_prefix_root"].endswith("_r2")
    (root / C.rel(p)).write_text(text)
    assert R2.formal_problems(arm, root) == []
    #: a formal plan edited outside the init and the frozen term refuses
    bad = json.loads(text)
    bad["units"][0]["config"]["seed"] = 1
    (root / C.rel(p)).write_text(PL.render(bad))
    assert R2.formal_problems(arm, root)


# ---- 8. the run configuration bound end to end; the relocation resumable; the parallel storage audit -------------

def test_the_formal_plans_bind_the_configuration_each_candidate_is_loaded_with():
    """A stock candidate's plan binds its loading config (`run_config`, Qwen3ForCausalLM) beside the init's saved
    child; D24 its recurrent config; each the structure's and the calibration's configuration."""
    for arm in R2.arm_names():
        f = C.read_json(C.REPO / C.rel(R2.formal_plan_path(arm)))
        ini = f["units"][0]["initialization"]
        key = "recurrent_config" if "depth" in R2.arms()[arm] else "run_config"
        assert set(ini) & {"recurrent_config", "run_config"} == {key}
        assert ini[key]["sha256"] == R2.arms()[arm]["config"]["sha256"] == C.sha256_text(ini[key]["text"])
        assert json.loads(ini[key]["text"])["architectures"] == (["RecurrentDepthForCausalLM"] if key ==
                                                                 "recurrent_config" else ["Qwen3ForCausalLM"])
    if (C.REPO / C.rel(RC.RESULT)).is_file() and RC.adopted(W24)[4] == []:
        assert all(R2.run_config_problems(a, C.read_json(C.REPO / C.rel(R2.formal_plan_path(a)))) == []
                   for a in R2.arm_names())
        bad = json.loads((C.REPO / C.rel(R2.formal_plan_path(W24))).read_text())
        bad["units"][0]["initialization"]["run_config"]["sha256"] = "00" * 32
        assert R2.run_config_problems(W24, bad)


def test_the_pod_writes_the_run_config_and_refuses_a_final_saved_as_another_class(tmp_path):
    from stages.depth_merge import train_driver as DTD
    from stages.teacher_parent_initialization import relay as R
    text = (C.REPO / R2.arms()[W24]["config"]["path"]).read_text()
    sp = tmp_path / "init"
    sp.mkdir()
    (sp / "model.safetensors").write_bytes(b"w")
    (sp / "config.json").write_text((C.REPO / R2.arms()[W24]["child_config"]["path"]).read_text())
    u = {"unit": "u", "config": {"student_path": str(sp),
                                 "lineage": {"initialization": {"model_safetensors_sha256": R.sha256_file(
                                     sp / "model.safetensors")}}},
         "initialization": {"run_config": {"path": "x", "sha256": C.sha256_text(text), "text": text}}}
    got = DTD.stage_init(u, {})
    assert got["run_config"]["sha256"] == C.sha256_text(text) and (sp / "config.json").read_text() == text
    fin = tmp_path / "final"
    fin.mkdir()
    (fin / "config.json").write_text(text)
    assert DTD.final_config_problems(u, fin) == []
    saved = json.loads(text)
    (fin / "config.json").write_text(json.dumps({**saved, "architectures": ["Qwen3Model"]}))
    assert any("architectures" in x for x in DTD.final_config_problems(u, fin))
    (fin / "config.json").write_text(text)
    (sp / "config.json").write_text("{}")                  #: a student loaded with another config
    assert any("not loaded" in x for x in DTD.final_config_problems(u, fin))
    (sp / "config.json").unlink()                          #: a final restored onto a fresh pod: only its own config
    assert DTD.final_config_problems(u, fin) == []
    assert DTD.final_config_problems({"unit": "v", "config": {}, "initialization": {}}, fin) == []
    two = {**u, "initialization": {"run_config": {}, "recurrent_config": {}}}
    with pytest.raises(DTD.DriverError, match="two run configs"):
        DTD.run_config_of(two)


def test_the_shared_runner_checks_the_final_before_it_is_secured_and_before_every_evaluation():
    import inspect
    from stages.depth_merge import train_driver as DTD
    from stages.single_operator_budget import train_driver as SD
    src = inspect.getsource(SD.run_unit)
    assert "final_check=None" in src and src.index("final_check(u, model)") < src.index("secure_final(")
    assert "final_check=final_config_problems" in inspect.getsource(DTD.main)


class _FakeTool:
    """`relocate_dms_option_a`'s interface, over a temporary tree."""

    def __init__(self, tmp: Path, files: dict, prefix: str):
        self.TOMBSTONES = tmp / "tombstones.json"
        self.TOMBSTONES.write_text(json.dumps({"tombstones": []}))
        self.rec, self.files, self.ret = {"prefix": prefix, "files_sha256": files, "verified": True}, files, {
            "products": {}}

    def manifest(self, o):
        return self.rec, dict(self.files)

    def _retention(self, o):
        return json.loads(json.dumps(self.ret))

    def relay_check(self, rec, files):
        return {"present": 0, "paths": len(files)}


def test_a_relocation_whose_relay_removal_outran_its_records_settles_and_settles_once(tmp_path):
    from stages.multi_operator_initialization import round2_relocate as RL
    root = _root(tmp_path)
    run = "moi_r2_train_20990101_000000"
    rd = root / C.rel(C.LOGS / "runs" / run)
    (rd / "evidence" / f"{W24}-s20260726").mkdir(parents=True)
    local = tmp_path / "dev" / "final"
    local.mkdir(parents=True)
    (local / "model.safetensors").write_bytes(b"weights")
    (local / "config.json").write_text("{}")
    files = {k: C.sha256_file(local / k) for k in ("model.safetensors", "config.json")}
    prefix = f"durable/stage1_multi_operator_initialization_r2/{W24}/{W24}-s20260726/final/abcd"
    (rd / "evidence" / f"{W24}-s20260726" / "final.json").write_text(json.dumps({"prefix": prefix,
                                                                                 "files_sha256": files}))
    t = _FakeTool(tmp_path, files, prefix)
    o = RL.obj(W24, run, root)
    assert RL.settle(W24, run, root, t=t)["state"] == "NOT_FETCHED"
    t.ret = {"products": {o["product"]: {"kept_on": "dev_box", "path": str(local), "readable": {"ok": True},
                                         "relocated": {"from": "relay"}}}}
    assert RL.settle(W24, run, root, t=t, relay_state={"present": 2})["state"] == "RELAY_COPY_PRESENT"
    with pytest.raises(C.MOIError, match="no tombstone"):        #: gone from the relay with no record: never guessed
        RL.settle(W24, run, root, t=t)
    tid = RL.tombstone_id(o, files)
    t.TOMBSTONES.write_text(json.dumps({"tombstones": [{"canonical_id": tid, "members": [
        {"path": f"{prefix}/{k}", "sha256": v} for k, v in sorted(files.items())], "deletion": {"status": "PENDING"}}]}))
    got = RL.settle(W24, run, root, t=t)
    assert got["state"] == "SETTLED" and got["tombstone"] == tid
    assert C.read_json(t.TOMBSTONES)["tombstones"][0]["deletion"]["status"] == "DELETED"
    fin = C.read_json(root / C.rel(R2.finals_path(W24)))
    assert fin["products"][o["product"]]["relocated"]["relay_copy"]["retired"] is True
    t.ret = fin
    assert RL.settle(W24, run, root, t=t)["state"] == "RETIRED"   #: idempotent
    (local / "model.safetensors").write_bytes(b"other")
    t.ret = {"products": {o["product"]: {"kept_on": "dev_box", "path": str(local), "readable": {"ok": True}}}}
    with pytest.raises(C.MOIError, match="re-hash"):
        RL.settle(W24, run, root, t=t)


def test_the_parallel_audit_counts_each_way_at_its_worst_case():
    from stages.multi_operator_initialization import round2_parallel as P
    n = P.needs()
    w = P.ways(n)
    sp = [v["save_point"] for v in n.values()]
    assert w["independent"]["peak_bytes"] == sum(v["session_need"] for v in n.values())
    assert w["serialized_swaps"]["peak_bytes"] == sum(sp) + max(sp) + max(v["margin"] for v in n.values()) + sum(
        v["archive"] for v in n.values())
    assert w["first_save_point_only"]["full_recovery"] is False
    G = 2 ** 30
    tree = {"durable/stage1_multi_operator_initialization_rmos/x/model.safetensors": {"oid": "a", "size": 8 * G},
            "durable/stage1_multi_operator_initialization_r2/w/init/model.safetensors": {"oid": "b", "size": 3 * G},
            "permanent_controls/c/model.safetensors": {"oid": "c", "size": 2 * G},
            "durable/stage1_multi_operator_initialization/h/init/model.safetensors": {"oid": "d", "size": 4 * G},
            "copy/of/h": {"oid": "d", "size": 4 * G}}             #: a kept object another path also names
    doc = P.audit(live=False, tree=tree, relay_live={"headroom_bytes": 45 * G, "headroom_gib": 45.0},
                  dev={"free_bytes": 30 * G, "free_gib": 30.0}, transport={"lfs_bytes": 0})
    assert doc["relay_holdings_gib"] == {"moi_kept": 8.0, "training_input": 3.0, "other": 6.0}
    assert doc["capacity_gib"]["after_relocating_moi_kept"] == 53.0
    assert not doc["ways"]["independent"]["fits_now"] and doc["ways"]["independent"]["full_recovery"]


# ---- 9. three candidates at once: the relay allocator, the bounds and the budget of the concurrent sessions ---------

def _allocator(tmp_path, monkeypatch, *, held=None):
    from shared.pod import relay_allocator as RA
    from stages.multi_operator_initialization import launch as L
    p = tmp_path / "relay_allocator.json"
    monkeypatch.setattr(L, "r2_allocator_path", lambda: p)
    RA.create(p, capacity_bytes=100, slot_bytes=20, static_reserved_bytes=2, bases={W24: 20, W16: 19, D24: 18},
              basis={})
    return p


def test_the_concurrent_sessions_check_before_the_allocator_joins_and_only_for_their_kind():
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    names = [f.__name__ for f in S.gates(L.VARIANT, W24)]
    i = names.index("the_relay_has_room")
    assert names[i - 2:i] == ["the_concurrent_sessions_are_bounded", "the_concurrent_budget_holds"]
    #: round 2's kind and (registered 2027-01-01, not authorized) round 3's: no other kind of the study
    assert set(L.VARIANT.concurrent) == {L.R2TRAIN, L.R3TRAIN}
    assert all(L.VARIANT.concurrent[k].max_pods == 3 for k in (L.R2TRAIN, L.R3TRAIN))


def test_one_session_per_candidate_each_its_own_directory_and_the_budget_net_of_the_others(tmp_path, monkeypatch):
    from shared.pod import relay_allocator as RA
    from stages.depth_merge import concurrent_sessions as CC
    from stages.multi_operator_initialization import launch as L
    p = _allocator(tmp_path, monkeypatch)
    ck = CC.ConcurrentKind(max_pods=3, allocator=lambda: p, relay_prefix=L.r2_unit_prefix)
    RA.join(p, W24, "run_w24", meta={"scr": str(tmp_path / "w24"), "hard_cap_usd": 28.7668})
    assert CC.sessions_problems(ck, W24, "run_w24_b")                      #: a second session of the candidate
    assert CC.sessions_problems(ck, W16, "run_w16", str(tmp_path / "w24"))  #: the same session directory
    assert not CC.sessions_problems(ck, W16, "run_w16", str(tmp_path / "w16"))
    pos = {"project_remaining_usd": 91.86, "balance_usd": 101.91}
    assert not CC.budget_problems(ck, W16, 25.8723, pos)
    assert CC.budget_problems(ck, W16, 25.8723, {**pos, "project_remaining_usd": 29.7668 + 26.8723 - 0.01})
    (tmp_path / "w24").mkdir()
    (tmp_path / "w24" / "pod_id").write_text("podw24\n")
    assert CC.accounted_pods(ck, W16) == ("podw24",) and CC.accounted_pods(ck, W24) == ()


def test_a_session_joins_with_its_limit_less_what_the_relay_holds_and_a_dry_run_joins_nothing(tmp_path, monkeypatch):
    from shared.pod import relay_allocator as RA
    from stages.depth_merge import concurrent_sessions as CC
    from stages.multi_operator_initialization import launch as L
    p = _allocator(tmp_path, monkeypatch)
    ck = CC.ConcurrentKind(max_pods=3, allocator=lambda: p, relay_prefix=L.r2_unit_prefix)
    asked = []
    probe = (lambda n: asked.append(n) or SimpleNamespace(accepted=True))
    ev = {}
    ok, why = CC.relay_room(ck, W24, "run_w24", str(tmp_path / "w24"), 28.7668, ev, held_bytes=5, probe=probe,
                            dry_run=True)
    assert ok and RA.load(p)["members"][W24]["active_run"] is None            #: read, not joined
    ok, why = CC.relay_room(ck, W24, "run_w24", str(tmp_path / "w24"), 28.7668, ev, held_bytes=5, probe=probe)
    assert ok and ev["relay_need"]["peak_bytes"] == 15 and ev["relay_need"]["allocated"]
    assert RA.load(p)["members"][W24]["active"]["held_at_launch_bytes"] == 5
    assert asked[-1] == 15 + 19 + 18 + 20                                     #: every unheld limit, the free slot
    ok, why = CC.relay_room(ck, W16, "run_w16", str(tmp_path / "w16"), 25.87, {}, held_bytes=0,
                            probe=lambda n: SimpleNamespace(accepted=False))
    assert not ok                                                             #: the live relay lost room outside it


def test_the_training_command_carries_the_allocated_ledger_and_the_final_s_slot_wait(monkeypatch):
    from shared import study_engineering as SE
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    monkeypatch.setattr(S, "kind_relay_root", lambda v, kind, arms: C.read_json(
        C.REPO / C.rel(R2.expected_plan_path(arms[0])))["relay_prefix_root"])
    args = _driver_args(_command(L.R2TRAIN, arm=W24), "train_driver.py")
    assert args[args.index("--relay-capacity-bytes") + 1] == "1"
    wait = int(args[args.index("--final-room-wait-seconds") + 1])
    assert wait == int(L.r2_final_room_wait_s()) and 2 * 3600 < wait < 3 * 3600
    spec = L.launch_spec(L.R2TRAIN, minutes=30.0, arm=W24)
    ctx = SimpleNamespace(args=SimpleNamespace(run_id="moi_r2_train_20270101_000000", dry_run=True),
                          evidence={"billed_window_deadline_utc": "2027-01-01T06:00:00Z",
                                    "relay_need": {"peak_bytes": 1, "object_allowance_bytes": 0}},
                          auth=SimpleNamespace(stage_conditions={"attempt_terms": json.dumps(
                              {"unit_deadline_hours": 20.0, "driver_minutes": 1400.0})}))
    with pytest.raises(SE.AuthorizationError, match="allocator"):
        spec.command(ctx, None)                                               #: no ledger, no concurrent session
    from stages.depth_merge import train_driver as DTD
    import inspect
    assert 'dur = {**dur, "final_room_wait_s": float(a.final_room_wait_seconds)}' in inspect.getsource(DTD.main)


def test_the_issue_allows_only_the_other_candidates_active_pods_and_one_open_artifact_each(tmp_path, monkeypatch):
    from shared.pod import relay_allocator as RA
    from stages.multi_operator_initialization import launch as L
    assert L._account({"account_pods": ["podw24"], "account_volumes": []}, allowed=("podw24",)) == []
    assert L._account({"account_pods": ["podw24", "stray"], "account_volumes": []}, allowed=("podw24",))
    assert L._account({"account_pods": ["podw24"], "account_volumes": []})
    monkeypatch.setattr(L, "r2_allocator_path", lambda: tmp_path / "none.json")
    assert any("no relay allocator" in x for x in L.r2_concurrency_problems(W24, {}, tmp_path))
    p = _allocator(tmp_path, monkeypatch)
    root = tmp_path / "root"
    run = root / C.rel(C.LOGS) / "runs" / "moi_r2_train_20270101_000000" / "governance"
    run.mkdir(parents=True)
    (run / "authorization.json").write_text(json.dumps({"hard_cap_usd": 28.7668, "stage_conditions": {
        "kind": L.R2TRAIN, "arm": W24}}))
    req = {"hard_cap_usd": 25.8723, "position": {"project_remaining_usd": 91.86, "balance_usd": 101.91}}
    assert L.r2_concurrency_problems(W16, req, root) == []
    assert any("one session per candidate" in x for x in L.r2_concurrency_problems(W24, req, root))
    tight = {**req, "position": {"project_remaining_usd": 29.7668 + 26.8723 - 0.01, "balance_usd": 101.91}}
    assert any("leaves less" in x for x in L.r2_concurrency_problems(W16, tight, root))
    assert any("outside the allocator" in x for x in L.r2_concurrency_problems(
        W16, req, root, relay={"headroom_bytes": 2 + 20 + 19 + 18 + 20 - 1}))
    assert not RA.invariant_problems(RA.load(p))


def test_the_runner_accounts_the_other_sessions_pods_through_the_launch_hook():
    import inspect
    from shared import study_engineering as SE
    src = inspect.getsource(SE.session_spec)
    assert "launch.accounted_resources()" in src and "owned_volumes(root)" in src


def test_the_allocated_way_peaks_at_its_capacity_and_fits_the_measured_relay():
    from stages.multi_operator_initialization import round2_parallel as P
    n = P.needs()
    t = P.allocator_terms()
    sp = [v["save_point"] for v in n.values()]
    assert t["bases"] == {a: v["save_point"] for a, v in n.items()} and t["slot_bytes"] == max(sp)
    assert P.ways(n)["allocated"]["peak_bytes"] == sum(sp) + max(sp) + max(v["margin"] for v in n.values()) + sum(
        v["archive"] for v in n.values()) + P.RETRY_BUNDLES_BYTES
    assert max(v["final"] for v in n.values()) <= t["slot_bytes"]            #: a final fits the one slot


def test_a_run_leaves_the_allocator_at_its_closeout_and_releases_the_slot_only_with_its_pod_gone(tmp_path, monkeypatch):
    """Every launch writes a closeout (a pod or not): a run that created nothing, or whose pod the provider confirms
    deleted, ends and may release the slot; an unconfirmed teardown ends the run but keeps the slot and its artifact
    open (its pod may still upload)."""
    from shared.pod import relay_allocator as RA
    from stages.depth_merge import concurrent_sessions as CC
    from stages.multi_operator_initialization import launch as L
    p = _allocator(tmp_path, monkeypatch)
    ck = CC.ConcurrentKind(max_pods=3, allocator=lambda: p, relay_prefix=L.r2_unit_prefix)
    monkeypatch.setattr(CC, "arm_held_bytes", lambda prefix, **k: 10)
    root = tmp_path / "root"
    runs = root / C.rel(C.LOGS) / "runs"
    for run, arm, outcome in (("moi_r2_train_20270101_000001", W24, {"provider_resource_created": True,
                                                                       "provider_confirms_gone": False}),
                              ("moi_r2_train_20270101_000002", W16, {"provider_resource_created": False})):
        (runs / run / "governance").mkdir(parents=True)
        (runs / run / "governance" / "authorization.json").write_text(json.dumps(
            {"hard_cap_usd": 20.0, "stage_conditions": {"kind": L.R2TRAIN, "arm": arm}}))
        (runs / run / "closeout").mkdir()
        (runs / run / "closeout" / "outcome.json").write_text(json.dumps(outcome))
        RA.join(p, arm, run, meta={"scr": str(tmp_path / arm)})
    doc = RA.load(p)
    doc["slot_holder"] = W24
    p.write_text(json.dumps(doc))
    assert CC.ended(runs / "moi_r2_train_20270101_000001") == (True, False)
    assert CC.ended(runs / "moi_r2_train_20270101_000002") == (True, True)
    assert CC.ended(runs / "nothing") == (False, False)
    out = CC.leave(ck, W24, "moi_r2_train_20270101_000001", runs / "moi_r2_train_20270101_000001")
    assert out["pod_gone"] is False and RA.load(p)["slot_holder"] == W24          #: kept: the pod may still upload
    assert RA.load(p)["members"][W24]["active_run"] is None
    assert (runs / "moi_r2_train_20270101_000001" / "closeout" / "allocator_end.json").is_file()
    assert set(L.r2_open_artifacts(root)) == {"moi_r2_train_20270101_000001"}    #: unconfirmed: still open
    doc = RA.load(p)
    doc["slot_holder"] = W16
    p.write_text(json.dumps(doc))
    CC.leave(ck, W16, "moi_r2_train_20270101_000002", runs / "moi_r2_train_20270101_000002")
    assert RA.load(p)["slot_holder"] is None                                     #: nothing created, within base
    monkeypatch.setattr(CC, "end", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("relay unreadable")))
    assert "error" in CC.leave(ck, D24, "x", runs / "x")                         #: recorded, never raised


def test_the_closeout_leaves_the_allocator_even_when_the_completion_raises(monkeypatch, tmp_path):
    from stages.depth_merge import concurrent_sessions as CC
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    left = []
    monkeypatch.setattr(S, "_completion", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("no evidence")))
    monkeypatch.setattr(CC, "leave", lambda ck, arm, run, d: left.append((arm, run)))
    with pytest.raises(FileNotFoundError):
        S.completion(L.VARIANT, L.R2TRAIN, W24, "moi_r2_train_20270101_000003", tmp_path)
    assert left == [(W24, "moi_r2_train_20270101_000003")]


def test_the_live_position_expects_only_the_other_active_sessions_pods(tmp_path, monkeypatch):
    """D24's first launch (2026-12-31) stopped at $0: the position refused W16's live, unposted pod. A concurrent
    kind's reads now expect the other active sessions' pods (their caps held by the kind's own gate); any other pod
    still refuses, and every other kind expects none."""
    from shared import project_position as PP
    from shared import study_engineering as SE
    from stages.depth_merge import concurrent_sessions as CC
    from stages.depth_merge import session as S
    from stages.multi_operator_initialization import launch as L
    seen = []
    monkeypatch.setattr(PP, "position", lambda root, *, snapshot, expect_pods=(): seen.append(expect_pods) or {
        "unposted_sessions": [], "campaign_subruns": {"unposted": []}})
    SE.live_position(tmp_path, snapshot={}, expect_pods=("podw16",))
    assert seen[-1] == ("podw16",)
    monkeypatch.setattr(CC, "accounted_pods", lambda ck, arm: ("podw16",) if arm != W16 else ())
    assert S.expected_pods(L.VARIANT, L.R2TRAIN, D24) == ("podw16",)
    assert S.expected_pods(L.VARIANT, L.R2PREP, None) == () and S.expected_pods(L.VARIANT, L.R2TRAIN, None) == ()
    import inspect
    assert "expect_pods=expected_pods(v, kind, a_)" in inspect.getsource(S.main)
    assert "launch.accounted_resources()" in inspect.getsource(SE.session_spec)


def test_the_coordinator_reads_a_launch_log_holding_raw_pod_bytes(tmp_path, monkeypatch):
    """2026-12-31: every round failed (UnicodeDecodeError) once the runner's log held the pod's raw output."""
    from shared.pod import relay_allocator as RA
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import round2_parallel as P
    p = _allocator(tmp_path, monkeypatch)
    scr = tmp_path / "w24"
    scr.mkdir()
    (scr / "launch.log").write_bytes(b"[13:58:01] TCP 22 at 10.0.0.7:12345 after 2 min\n\x80\xff raw pod bytes\n")
    RA.join(p, W24, "moi_r2_train_20270101_000009", meta={"scr": str(scr)})
    got = {}
    monkeypatch.setattr(RA, "round_once", lambda path, controls: got.update(controls) or {"actions": [], "limits": {}})
    out = P.coordinate_round(tmp_path / "root")
    assert set(got) == {W24} and got[W24].target.host == "10.0.0.7" and got[W24].target.port == "12345"
    assert out["ended"] == []


def test_the_question_readings_come_from_each_arm_s_log_closeouts_and_structure(tmp_path, monkeypatch):
    from stages.multi_operator_initialization import launch as L
    from stages.multi_operator_initialization import round2_analysis as A
    reg = A.registered()
    seen = []
    #: the training scale's own reader (`shared.training_exposure`) has its tests; here only that questions() takes it
    monkeypatch.setattr(A, "training", lambda unit, arm, steps, root=None: seen.append(arm) or {
        "steps": 9701, "exposure": {"cumulative": {"executed_positions": 1000}}})
    second = {3, 7, 12, 16, 20, 24, 29, 33}                     #: D24's second executions (its init record's map)
    ev = {}
    for i, arm in enumerate(reg["arms"]):
        unit = tmp_path / arm / f"{arm}-s{reg['seed']}" / "train"
        unit.mkdir(parents=True)
        rows = [{"event": "train_step", "step": 10, "seconds": 6.0,
                 "module_by_point_layer": {"ffn": {"3": 9.0}, "attention": {}}},
                {"event": "train_step", "step": 9700, "seconds": 7.0,
                 "module_by_point_layer": {"ffn": {"3": 0.5}, "attention": {}}}]
        for step, ce, v in ((0, 9.0 + i, 50.0), (9701, 0.48, 0.3)):
            layer = {pt: {str(p): (0.4 if arm == D24 and p in second and step else 0.2) for p in range(36)}
                     for pt in ("attention", "ffn")}
            layer["ffn"]["3"] = v
            rows.append({"event": "eval_result", "step": step, "val_ce": ce, "val_kd": ce - 0.1,
                         "val_module_by_point_layer": layer,
                         "val_module_diagnostic": {"mos_full": 1.0, "mos_robust": 0.5, "diagnosed_terms": {"ffn": [3]},
                                                   "by_point": {"ffn": {"excluded": v}}}})
        (unit / "train_log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        (unit / "run_completion.json").write_text(json.dumps(
            {"execution": {"module_output_objective": {"excluded_terms": {"ffn": [3]}}}}))
        ev[arm] = tmp_path / arm
    root = tmp_path / "root"
    shutil.copytree(C.REPO / "configs", root / "configs")
    shutil.copytree(C.REPO / C.rel(C.LOGS) / "plans", root / C.rel(C.LOGS) / "plans")
    for arm in reg["arms"]:
        ip = C.REPO / C.rel(R2.adopted_path(arm))
        (root / C.rel(R2.adopted_path(arm))).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ip, root / C.rel(R2.adopted_path(arm)))
    st = C.REPO / C.rel(__import__("stages.multi_operator_initialization.round2_structure",
                                   fromlist=["x"]).structure_path())
    (root / st.relative_to(C.REPO)).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(st, root / st.relative_to(C.REPO))
    arm = reg["arms"][0]
    for run, status, usd in (("moi_r2_train_20270101_000001", "INCOMPLETE", 0.42),
                             ("moi_r2_train_20270101_000002", "COMPLETE", 20.0)):
        d = root / C.rel(C.LOGS) / "runs" / run
        (d / "governance").mkdir(parents=True)
        (d / "closeout").mkdir()
        (d / "governance" / "authorization.json").write_text(json.dumps({"stage_conditions": {"kind": L.R2TRAIN,
                                                                                               "arm": arm}}))
        (d / "closeout" / "outcome.json").write_text(json.dumps({"status": status, "money": {"all_in_usd": usd,
                                                                                            "elapsed_minutes": 1.0}}))
    doc = A.questions(ev, root)
    q = doc["arms"]
    assert seen == reg["arms"] and q[arm]["training"]["steps"] == 9701
    assert q[arm]["money"]["all_in_usd"] == 20.42 and q[arm]["training"]["formal_session"]["all_in_usd"] == 20.0
    assert q[arm]["initialization"]["val_ce"] == 9.0 and q[arm]["after_recovery"]["val_ce"] == 0.48
    assert q[arm]["excluded_ffn_terms"]["by_validation_step"] == {"3": {"0": 50.0, "9701": 0.3}}
    #: the training batches' no-graph diagnostic, beside the validation's (the last tenth of the two rows: step 9,700)
    assert q[arm]["excluded_ffn_terms"]["training_batches_last_tenth"]["3"] == {"mean": 0.5, "rows": 1,
                                                                                "steps": [9700, 9700]}
    assert q[arm]["compute"]["parameters"] > 1_600_000_000
    fl = q[arm]["training"]["training_flops_estimate"]["flops"]
    assert fl == 1000 * q[arm]["compute"]["forward_flops_per_token"]["training_flops_per_token"]["with_attention"]
    #: D24's roles come from its init record's layer_to_block: position 3 is block 2's second execution, 13 block 10's
    #: only one (right after block 9's second execution at 12)
    assert q[D24]["excluded_ffn_terms"]["roles"]["3"] == {"position": 3, "block": 2, "execution": 2,
                                                         "executions_of_block": 2, "kind": "second",
                                                         "after_repeat": False}
    sb = doc["shared_blocks"]["arms"]
    assert set(sb) == {D24}
    roles = {r["position"]: r for r in sb[D24]["roles"]}
    assert roles[13]["kind"] == "independent" and roles[13]["block"] == 10 and roles[13]["after_repeat"]
    assert [(b["block"], b["first_position"], b["second_position"]) for b in sb[D24]["blocks"]] == [
        (2, 2, 3), (5, 6, 7), (9, 11, 12), (12, 15, 16), (15, 19, 20), (18, 23, 24), (22, 28, 29), (25, 32, 33)]
    assert sb[D24]["second_excluded_blocks"] == [2] and len(sb[D24]["second_supervised_blocks"]) == 7
    att = sb[D24]["summary"]["all"]["attention"]["after_recovery"]
    assert att["ratio_of_means"] == 2.0 and att["second_higher"] == 8 and att["blocks"] == 8
    assert sb[D24]["summary"]["second_supervised"]["ffn"]["after_recovery"]["mean_of_ratios"] == 2.0
    assert sb[D24]["blocks"][0]["ffn"]["supervised"] == {"first": True, "second": False}
    ref = sb[D24]["reference_same_positions_unshared"]
    assert set(ref) == {W24, W16} and ref[W24]["attention"]["ratio_of_means"] == 1.0


def test_position_roles_derive_every_execution_from_the_map_alone():
    from stages.multi_operator_initialization import round2_analysis as A
    r = A.position_roles([0, 1, 1, 2, 3, 3, 3])
    assert [(x["kind"], x["after_repeat"]) for x in r] == [
        ("independent", False), ("first", False), ("second", False), ("independent", True), ("first", False),
        ("second", False), ("execution_3", False)]
