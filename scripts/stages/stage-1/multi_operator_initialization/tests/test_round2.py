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


def test_no_formal_plan_derives_before_the_init_and_the_coefficient():
    for arm in R2.arm_names():
        with pytest.raises(C.MOIError, match="no adopted init record"):
            R2.formal_output(arm)
        assert "no formal plan" in R2.formal_problems(arm)[0]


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


# ---- 3. calibration ------------------------------------------------------------------------------------------------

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
    ev = _evidence(tmp_path, W16, outlier=True, robust_declared={"ffn": [7]})
    a = RC.analyze_arm(W16, ev)
    assert a["problems"] == [] and a["persistent"] == {"attention": [], "ffn": [7]} and a["rho"]["source"] == "robust"
    assert a["lambda"]["value"] == RC.RCAL.round_sig(0.25 / a["rho"]["median"])
    assert any("rule derives" in b for b in RC.analyze_arm(W16, _evidence(tmp_path / "x", W16, True, {"ffn": [8]}))[
        "problems"])


def test_no_outlier_reads_the_full_gradients_once(tmp_path):
    import statistics
    a = RC.analyze_arm(W24, _evidence(tmp_path, W24, outlier=False))
    assert a["problems"] == [] and a["robust_equals_full"] and a["rho"]["source"] == "full"
    assert a["lambda"]["value"] == RC.RCAL.round_sig(0.25 / statistics.median(a["rho"]["per_batch"]))


def test_the_freeze_writes_once_and_stands_only_on_its_records(tmp_path):
    root = tmp_path / "root"
    for rel in (C.rel(R2.design_path(D24)), C.rel(R2S.structure_path()), C.rel(RC.RCAL.DESIGN)):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(C.REPO / rel, root / rel)
    ev = _evidence(tmp_path / "ev", D24, outlier=True, robust_declared={"ffn": [7]})
    rec = RC.freeze(D24, ev, "test_run", root)
    assert rec["status"] == "FROZEN" and rec["excluded_terms"] == {"ffn": [7]} and RC.standing_problems(rec, root) == []
    with pytest.raises(C.MOIError, match="never replaced"):
        RC.freeze(D24, ev, "test_run", root)
    p = ev / D24 / "calibration" / "robust" / "step_00000.json"
    doc = json.loads(p.read_text())
    doc["gram"]["whole"]["xx"] *= 9
    p.write_text(json.dumps(doc))
    assert RC.standing_problems(rec, root)


def test_a_frozen_set_enters_the_design_with_its_diagnostic_and_an_empty_one_without(tmp_path):
    src = {"weight": None, "points": ["attention", "ffn"], "excluded_terms": {"ffn": [1]}, "diagnose_excluded": True}
    assert R2.module_output_config(src, W24, tmp_path) == {"weight": None, "points": ["attention", "ffn"],
                                                          "excluded_terms": None, "diagnose_excluded": None}
    p = tmp_path / C.rel(R2.coefficient_path(W24))
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"excluded_terms": None}))
    assert "diagnose_excluded" not in R2.module_output_config(src, W24, tmp_path)
    p.write_text(json.dumps({"excluded_terms": {"ffn": [3]}}))
    got = R2.module_output_config(src, W24, tmp_path)
    assert got["excluded_terms"] == {"ffn": [3]} and got["diagnose_excluded"] is True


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
    from stages.multi_operator_initialization import launch as L
    spec = L.launch_spec(kind, minutes=30.0, resume_from=resume, arm=arm)
    ctx = SimpleNamespace(args=SimpleNamespace(run_id="moi_r2_prep_20270101_000000", dry_run=True),
                          evidence={"billed_window_deadline_utc": "2027-01-01T06:00:00Z",
                                    "relay_need": {"peak_bytes": 1, "object_allowance_bytes": 0}},
                          auth=SimpleNamespace(stage_conditions={}))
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
D.contract = lambda root=D.C.REPO: {{"arms": D.R2.arm_names()}}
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


def test_every_training_session_is_refused_before_its_init_coefficient_and_plan_exist():
    from stages.multi_operator_initialization import launch as L
    for arm in R2.arm_names():
        r = L.r2_train_ready(arm, {}, dev={"free_bytes": 10 ** 13, "free_gib": 9999})
        assert not r["ok"]
        assert r["checks"]["init"] and "NOT BUILT" in r["checks"]["init"][0]
        assert any("UNDETERMINED" in x for x in r["checks"]["coefficient"])
        assert r["checks"]["formal_plan"] and r["checks"]["engineering"]
    assert not L.r2_train_ready("moi_r2_ffn896_q8", {})["ok"]       #: the superseded ~1B arms are no candidate


@pytest.mark.skipif(not _table_here(), reason="FAA's FFN score table is a local artifact of the dev box")
def test_the_prep_session_is_ready_on_this_tree_but_for_the_live_reads(monkeypatch):
    from stages.multi_operator_initialization import launch as L
    assert not L.r2_prep_ready(None, {}, dev={"free_bytes": 10 ** 13, "free_gib": 9999})["ok"]   #: no live position
    monkeypatch.setattr(L, "r2_start_on_relay", lambda root=None: [])
    r = L.r2_prep_ready(None, {"position": {"account_pods": [], "account_volumes": []}},
                        dev={"free_bytes": 10 ** 13, "free_gib": 9999})
    assert r["ok"], r["problems"]
    r = L.r2_prep_ready(None, {"position": {"account_pods": ["p1"], "account_volumes": []}},
                        dev={"free_bytes": 10 ** 13, "free_gib": 9999})
    assert not r["ok"] and r["checks"]["account"]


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
    assert math.isclose(q["funding"]["need_total_usd"], float(q["prep"]["cap"]["all_in_usd"]) + sum(
        float(t["cap"]["all_in_usd"]) for t in q["train"].values()) + 4 * 1.0, abs_tol=1e-3)
    assert q["schedules"]["recommended"] == "sequential_one_gpu"
    prep = C.read_json(C.REPO / C.rel(R2.proposal_path(L.R2PREP)))
    train = C.read_json(C.REPO / C.rel(R2.proposal_path(L.R2TRAIN)))
    assert prep["decision"] == train["decision"] == "PENDING"
    assert S.driver_minutes(L.VARIANT, L.R2PREP, None) == q["prep"]["driver_minutes"]
    for arm in R2.arm_names():
        k = S.session_terms(L.VARIANT, L.R2TRAIN, arm, train)
        assert k["attempt_rule"]["training"]["total_steps"] == 9701
        assert k["per_session_hard_cap_usd"] == q["train"][arm]["cap"]["all_in_usd"]


# ---- 7. the formal chain on a synthetic adopted init (a temporary root; nothing real is written) -------------------

def _synthetic_root(tmp: Path, arm: str) -> tuple[Path, Path]:
    """A temporary root holding the records the formal chain reads, a legal-shaped COMPLETE init record of ``arm`` (its
    gates, relay copies and smoke check as a completed session writes them, the weights' sha256 made up) and the
    candidate's calibration evidence with no persistent outlier, frozen by the rule."""
    root = tmp / "root"
    a = R2.arms()[arm]
    rels = [C.rel(R2S.round2_path()), C.rel(R2S.selection_path()), C.rel(R2S.structure_path()), C.rel(RC.RCAL.DESIGN),
            C.rel(R2.design_path(arm)), C.rel(R2.expected_plan_path(arm)), a["config"]["path"], a["child_config"]["path"],
            R2S.round2()["start"]["init_record"], C.rel(C.ROBUST_RECIPE),
            "logs/stages/stage-1/module_output_supervision/plans/training_plan_mos_q24.json"]
    for rel in dict.fromkeys(rels):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(C.REPO / rel, root / rel)
    files = {"model.safetensors": "ab" * 32, "config.json": a["child_config"]["sha256"]}
    d = C.read_json(C.REPO / C.rel(R2.design_path(arm)))
    ok = {"equal": True}
    rec = {"schema": R2.INIT_SCHEMA, "status": "COMPLETE", "arm": arm, "run_id": "moi_r2_prep_test",
           "root_teacher": {"root_teacher_id": d["teacher"]["root_teacher_id"],
                            "root_teacher_sha256": d["teacher"]["root_teacher_sha256"]},
           "start": {**R2.start_ref(root), "verified": True},
           "checkpoint": {"artifact_digest": "cd" * 32, "files_sha256": files,
                          "shards": [{"filename": "model.safetensors", "sha256": files["model.safetensors"],
                                      "size_bytes": a["final"]["checkpoint_bytes"]["init_bf16"]}],
                          "geometry": R2.checkpoint_geometry(a), "num_parameters": a["final"]["num_parameters"]},
           "mapping": {"sha256": "ef" * 32, "files_sha256": {"slicing.json": "ef" * 32}},
           "gates": {g: ok for g in R2.GATES},
           "reload": {("recurrent_forward_finite" if "depth" in a else "forward_finite"): True},
           "relay": {"init": {"verified": True, "relay": "AlphaAvatar/aadistill-artifacts",
                              "prefix": f"durable/stage1_multi_operator_initialization_r2/{arm}/init/test",
                              "files_sha256": {f"init/{k}": v for k, v in files.items()}},
                     "mapping": {"verified": True}},
           "round2_sha256": C.sha256_file(root / C.rel(R2S.round2_path())),
           "selection_sha256": C.sha256_file(root / C.rel(R2S.selection_path())),
           "structure_sha256": C.sha256_file(root / C.rel(R2S.structure_path())),
           "vllm_smoke": {"returncode": 0, "rows": [{"tokens": 8, "finite": True}] * 2,
                          "context": d["evaluation"]["protocol"]["context"]["tokens"],
                          "weights_sha256": files["model.safetensors"]}}
    if "depth" in a:
        rec["execution"] = {"config": {"path": a["config"]["path"], "sha256": a["config"]["sha256"]},
                            **{k: a["depth"][k] for k in R2.EXECUTION_KEYS}}
    ip = root / C.rel(R2.adopted_path(arm))
    ip.parent.mkdir(parents=True, exist_ok=True)
    ip.write_text(json.dumps(rec, indent=1) + "\n")
    ev = _evidence(tmp / "ev", arm, outlier=False)
    RC.freeze(arm, ev, "moi_r2_prep_test", root)
    return root, ip


@pytest.mark.parametrize("arm", [W24, D24])
def test_the_formal_plan_derives_from_an_adopted_init_and_a_frozen_coefficient_only(tmp_path, arm, monkeypatch):
    from stages.depth_merge import common as DC
    from stages.depth_merge import plan as PL
    root, ip = _synthetic_root(tmp_path, arm)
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
    assert u["lineage"]["initialization"]["model_safetensors_sha256"] == "ab" * 32
    assert plan["coefficient"]["status"] == "FROZEN" and plan["relay_prefix_root"].endswith("_r2")
    (root / C.rel(p)).write_text(text)
    assert R2.formal_problems(arm, root) == []
    #: a formal plan edited outside the init and the frozen term refuses
    bad = json.loads(text)
    bad["units"][0]["config"]["seed"] = 1
    (root / C.rel(p)).write_text(PL.render(bad))
    assert R2.formal_problems(arm, root)
