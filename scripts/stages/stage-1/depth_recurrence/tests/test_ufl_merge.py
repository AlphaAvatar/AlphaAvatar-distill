"""U-FL-Merge's preparation (`ufl_merge`, `ufl_merge_build`; maintainer brief 2026-12-17): U-FL's mapping imported
from its sealed records and checked, the design and the plan differing from U-FL's only in declared leaves, and the
candidate built on a tiny real Qwen3 (CPU): U-FL's starting point proved, each multi-member block the one mean of its
folded, aligned members, the singletons and every other tensor U-FL's bit for bit, saved and reloaded as itself, and
executed by the recurrent family on its schedule. Nothing here writes a record of the repository."""
from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from stages.depth_recurrence import ufl_merge as UM

TABLE_ANCHORS = [0, 1, 3, 6, 8, 11, 13, 16, 18, 20, 23, 25, 28, 30, 33, 35]
TABLE_SPANS = [[0], [1, 2], [3, 4, 5], [6, 7], [8, 9, 10], [11, 12], [13, 14, 15], [16, 17], [18, 19], [20, 21, 22],
               [23, 24], [25, 26, 27], [28, 29], [30, 31, 32], [33, 34], [35]]


# ---- the mapping and the pins ------------------------------------------------------------------------------------------

def test_the_spans_are_u_fl_s_sealed_ones_and_match_the_brief_s_table():
    assert UM.pin_problems() == []
    sp = UM.spans()
    assert [list(s) for s in sp] == TABLE_SPANS and [s[0] for s in sp] == TABLE_ANCHORS
    assert len(UM.merged_spans(sp)) == 14 and len(UM.pairs(sp)) == 20
    assert [list(s) for s in sp if len(s) == 1] == [[0], [35]]
    assert len(UM.ufl_digests()) == 178


def test_a_record_that_is_not_u_fl_s_is_refused(monkeypatch):
    real = UM.imported

    def tampered(name, root=UM.REPO, d=None):
        doc = real(name, root, d)
        if name == "ufl_init_record":
            doc = json.loads(json.dumps(doc))
            doc["execution"]["spans"][1] = [1]
            doc["execution"]["spans"][2] = [2, 3, 4, 5]
        return doc
    monkeypatch.setattr(UM, "imported", tampered)
    with pytest.raises(UM.MergeError):
        UM.spans()


# ---- the design and the plan against U-FL's ------------------------------------------------------------------------

def test_the_script_runs_the_package_module_so_its_code_identity_is_the_pod_s(monkeypatch):
    """2026-12-18: ``ufl_merge.py adopt`` run as a script refused the real build ("built under other statistics or
    candidate code"): as ``__main__`` the candidate's code identity digests ``__main__.<name>`` where the pod's driver
    digested ``stages.depth_recurrence.ufl_merge.<name>``. The script now runs the package module's ``main``."""
    import runpy
    import sys
    called = []
    monkeypatch.setattr(UM, "main", lambda argv=None: called.append(sys.argv[1:]) or 0)
    monkeypatch.setattr(sys, "argv", ["ufl_merge.py", "spans"])
    with pytest.raises(SystemExit) as ex:
        runpy.run_path(str(UM.REPO / "scripts/stages/stage-1/depth_recurrence/ufl_merge.py"), run_name="__main__")
    assert ex.value.code == 0 and called == [["spans"]]
    names = sorted(UM.method_identity()["candidate"]["objects"])
    assert names and not any(n.startswith("__main__") for n in names)


def test_the_design_is_the_fl_design_with_only_the_arm_and_its_init_replaced():
    assert UM.design_problems() == [] and UM.execution_problems() == []
    dd = UM.design_diff()
    assert dd["outside_allowed"] == [] and dd["arm_outside_allowed"] == []
    d = UM.design_doc()
    fl = UM.imported("fl_training_design")
    a, u = d["arms"][UM.ARM], fl["arms"][UM.UFL_ARM]
    for k in ("hidden_state", "checkpoint_bytes", "seeds", "geometry", "num_parameters", "execution", "variant"):
        assert a[k] == u[k], k
    for k in ("recipe", "data", "seeds", "durability", "memory", "changed_fields", "single_seed"):
        assert d["training"][k] == fl["training"][k], k
    for k in ("evaluation", "diagnostics", "engine_validation", "teacher", "lineage", "cost_model"):
        assert d[k] == fl[k], k
    assert d["schedules"]["UFL"] == fl["schedules"]["UFL"]


def test_the_projected_plan_differs_from_u_fl_s_plan_only_in_declared_leaves():
    plan = UM.projected_plan()
    pd = UM.plan_diff(plan)
    assert pd["outside_allowed"] == []
    ufl = UM.ufl_plan()
    a, b = ufl["units"][0], plan["units"][0]
    for k in ("loss", "batch", "optim", "schedule", "data", "gradient_monitor", "state_probe", "seed", "steps",
              "precision", "stage"):
        assert a["config"].get(k) == b["config"].get(k), k
    assert a["config"]["loss"]["hidden_state"]["pairs"] == [[p, p] for p in range(36)]
    for k in ("recurrent_config", "execution"):
        assert a["initialization"][k] == b["initialization"][k], k
    assert plan["execution"]["trainer_env"] == ufl["execution"]["trainer_env"]
    assert plan["seed_order"] == ufl["seed_order"] and plan["evaluation_protocol"] == ufl["evaluation_protocol"]
    assert plan["units"][0]["initialization"]["relay"]["files_sha256"]["init/model.safetensors"] == UM.PENDING_SHA


def test_a_changed_recipe_leaf_is_refused_by_the_plan_diff():
    plan = UM.projected_plan()
    plan["units"][0]["config"]["loss"]["hidden_state"]["weight"] = 3.0
    plan["units"][0]["initialization"]["execution"]["layer_to_block"][1] = 2
    out = UM.plan_diff(plan)["outside_allowed"]
    assert "units.0.config.loss.hidden_state.weight" in out
    assert any(x.startswith("units.0.initialization.execution.layer_to_block") for x in out)


# ---- the candidate on a tiny real Qwen3 --------------------------------------------------------------------------------

SPANS = [(0,), (1, 2), (3, 4, 5)]


def _adapter():
    from aadistill.initialization.specs.arch import get_adapter
    return get_adapter("qwen3")


def _stats(adapter, teacher, seed=5):
    n_q, n_kv, _hd = adapter.head_groups(adapter.spec_of(teacher))
    n_ffn = adapter.stream_out_projections(adapter.blocks(teacher)[0])["ffn_out"].weight.shape[1]
    g = torch.Generator().manual_seed(seed)
    out = {}
    for s in SPANS:
        for b in s[1:]:
            k = f"pair{s[0]}_{b}"
            out[f"{k}.ffn_perm"] = torch.randperm(n_ffn, generator=g)
            out[f"{k}.kv_perm"] = torch.randperm(n_kv, generator=g)
            out[f"{k}.q_perm_within"] = torch.stack([torch.randperm(n_q // n_kv, generator=g) for _ in range(n_kv)])
    #: an M-act importance statistic beside the permutations: the merge must not read it
    out["block1.ffn_mean_abs"] = torch.rand(n_ffn, generator=g, dtype=torch.float64)
    return out


def _base_digests(adapter, teacher):
    from aadistill.initialization.planning import frozen_mapping as FM
    return UM.state_digests(FM.keep_blocks(adapter, teacher, [s[0] for s in SPANS], seed=0))


@torch.no_grad()
def test_the_candidate_is_u_fl_s_init_with_each_multi_member_block_the_mean_of_its_aligned_members(teacher, tmp_path):
    from aadistill.initialization.planning import layer_merge as LM
    adapter = _adapter()
    teacher = teacher.double()
    n_q, n_kv, hd = adapter.head_groups(adapter.spec_of(teacher))
    stats = _stats(adapter, teacher)
    dig = _base_digests(adapter, teacher)
    child, rec = UM.build_candidate(adapter, teacher, SPANS, stats, dig, seed=0)
    assert rec["base"]["equal_to_ufl_init"] == len(dig)
    chk = UM.state_check(child, SPANS, dig)
    assert chk["ok"] and chk["outside_merged_different"] == []
    assert set(chk["merged_blocks"]) == {"1", "2"} and all(v["different"] > 0 for v in chk["merged_blocks"].values())
    tb, cb = adapter.blocks(teacher), adapter.blocks(child)
    for j, s in enumerate(SPANS):
        got = LM.block_tensors(adapter, cb[j])
        if len(s) == 1:
            want = LM.block_tensors(adapter, tb[s[0]])
            assert all(torch.equal(got[r], want[r]) for r in want)
            continue
        each = [LM.fold_norm_gains(adapter, LM.block_tensors(adapter, tb[s[0]]))]
        for b in s[1:]:
            k = f"pair{s[0]}_{b}"
            each.append(LM.permute_block(LM.fold_norm_gains(adapter, LM.block_tensors(adapter, tb[b])),
                                         ffn_perm=stats[f"{k}.ffn_perm"].tolist(), kv_perm=stats[f"{k}.kv_perm"].tolist(),
                                         q_perm_within=stats[f"{k}.q_perm_within"].tolist(), n_q=n_q, n_kv=n_kv,
                                         head_dim=hd))
        for r in got:
            assert torch.allclose(got[r], sum(e[r] for e in each) / len(s), atol=1e-12, rtol=0), (j, r)
        assert (got["attn_norm"] == 1).all() and (got["ffn_norm"] == 1).all()
        assert rec["spans"][str(list(s))]["weight_per_member"] == pytest.approx(1 / len(s))
    #: the embedding and the final norm are the teacher's (U-FL's) bit for bit
    assert torch.equal(child.model.embed_tokens.weight, teacher.model.embed_tokens.weight)
    assert torch.equal(child.model.norm.weight, teacher.model.norm.weight)


@torch.no_grad()
def test_the_merge_reads_the_permutations_and_nothing_else(teacher):
    adapter = _adapter()
    teacher = teacher.double()
    stats = _stats(adapter, teacher)
    dig = _base_digests(adapter, teacher)
    a, _ = UM.build_candidate(adapter, teacher, SPANS, stats, dig, seed=0)
    stats2 = {**stats, "block1.ffn_mean_abs": stats["block1.ffn_mean_abs"] * 1000}
    b, _ = UM.build_candidate(adapter, teacher, SPANS, stats2, dig, seed=0)
    assert UM.state_digests(a) == UM.state_digests(b)
    with pytest.raises(UM.MergeError):
        UM.build_candidate(adapter, teacher, SPANS, {k: v for k, v in stats.items() if "pair3_5" not in k}, dig, seed=0)
    bad = dict(dig)
    bad[next(iter(bad))] = "0" * 64                         #: a starting point that is not U-FL's init is refused
    with pytest.raises(UM.MergeError):
        UM.build_candidate(adapter, teacher, SPANS, stats, bad, seed=0)


@torch.no_grad()
def test_the_saved_candidate_reloads_as_itself_and_runs_on_its_recurrent_schedule(teacher, tmp_path):
    from transformers import Qwen3ForCausalLM
    from aadistill.initialization.adapters.recurrent_depth import recurrent_config_from, schedule_from_spans
    from stages.depth_margin_selection.init_check import tensor_sha256
    from stages.depth_recurrence import engine_check as EC
    adapter = _adapter()
    stats = _stats(adapter, teacher)
    dig = _base_digests(adapter, teacher)
    child, _ = UM.build_candidate(adapter, teacher, SPANS, stats, dig, seed=0)
    ckpt = tmp_path / "init"
    ckpt.mkdir()
    adapter.save(child.model, str(ckpt))
    fc = UM.file_check(ckpt, SPANS, dig, UM.sha256_file(ckpt / "config.json"))
    assert fc["ok"], fc["problems"]
    assert not UM.file_check(ckpt, SPANS, dig, "0" * 64)["ok"]          #: another config file is refused
    want = UM.state_digests(child)
    m = Qwen3ForCausalLM.from_pretrained(str(ckpt), dtype=torch.float32)
    assert {k: tensor_sha256(t) for k, t in m.model.state_dict().items()} == want
    for k in ("num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads",
              "head_dim", "rms_norm_eps", "vocab_size", "tie_word_embeddings", "rope_theta"):
        assert getattr(m.config, k, None) == getattr(child.config, k, None), k
    assert m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr()
    #: the recurrent family over the same file: 3 blocks executed on 6 logical layers, block j once per span layer
    sch = schedule_from_spans(SPANS)
    assert sch["layer_to_block"] == [0, 1, 1, 2, 2, 2] and sch["root_layer_of_layer"] == list(range(6))
    cfg = recurrent_config_from(json.loads((ckpt / "config.json").read_text()), sch["layer_to_block"])
    rdir = tmp_path / "recurrent"
    rdir.mkdir()
    (rdir / "model.safetensors").symlink_to(ckpt / "model.safetensors")
    (rdir / "config.json").write_text(json.dumps(cfg))
    r = EC.load_hf(rdir, "cpu", dtype=torch.float32)
    assert r.config.layer_to_block == [0, 1, 1, 2, 2, 2] and r.config.num_parameter_blocks == 3
    assert r.config.num_hidden_layers == 6
    assert sum(p.numel() for p in r.parameters()) == sum(p.numel() for p in m.parameters())
    ids = torch.randint(0, 128, (1, 10))
    assert torch.isfinite(r(input_ids=ids, use_cache=False).logits).all()
    assert torch.isfinite(r(input_ids=ids, use_cache=True).logits).all()


@torch.no_grad()
def test_folding_and_each_permutation_pass_ri_lm1_s_equivalence_check_on_the_tiny_teacher(teacher):
    from stages.depth_merge import merge as M
    adapter = _adapter()
    stats = _stats(adapter, teacher)
    ids = torch.randint(0, 128, (1, 16))
    packed = SimpleNamespace(batch=SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids)))
    eq = M.lmx().equivalence_checks(adapter, teacher, [s for s in SPANS if len(s) > 1], stats, packed, 1e-4)
    assert eq["passed"] and eq["non_finite"] == []
    assert set(eq["blocks"]) == {"1", "2", "3", "4", "5"} and "permutation" in eq["blocks"]["5"]


# ---- the records and the launcher -------------------------------------------------------------------------------------

def _complete_record():
    rec = UM.projected_merge_record()
    rec.pop("projected")
    return rec


def test_a_merge_record_is_trainable_only_complete_checked_verified_and_handed_off():
    assert UM.merge_record_problems(_complete_record()) == []
    for mutate in (lambda r: r.update(status="ON_RELAY"), lambda r: r["relay"]["init"]["handoff"].update(verified=False),
                   lambda r: r["checks"]["file"].update(ok=False),
                   lambda r: r["identity"]["parts"]["merge"].update(method="M-act"),
                   lambda r: r["relay"]["init"]["files_sha256"].update({"init/model.safetensors": "x"})):
        r = _complete_record()
        mutate(r)
        assert UM.merge_record_problems(r)
    assert UM.merge_record_problems(None) == ["no init record"]


def test_the_build_completion_reads_the_report_and_the_init_record(tmp_path):
    assert set(UM.build_completion(tmp_path)) == {"report", "init"}
    (tmp_path / "report.json").write_text(json.dumps({"status": "COMPLETE"}))
    p = UM.out_record(tmp_path)
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(_complete_record()))
    assert UM.build_completion(tmp_path) == {}


def test_the_init_record_before_the_build_is_refused_and_the_projection_names_u_fl_s_schedule(monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(UM, "MERGE_RECORD", UM.LOGS / "inits" / "absent" / "merge_record.json")
        with pytest.raises(UM.MergeError):
            UM.init_record()
    #: the real build is adopted (ufl_merge_build_20261218_105258): the committed init record is its derivation
    committed = json.loads((UM.REPO / UM.rel(UM.INITS / "init_record.json")).read_text())
    assert UM.init_record_problems(committed) == []
    rec = UM.init_record(merge_rec=_complete_record())
    ufl = UM.imported("ufl_init_record")
    assert rec["execution"]["config"] == ufl["execution"]["config"]
    for k in ("layer_to_block", "root_layer_of_layer", "spans", "executions_per_block", "n_parameter_blocks",
              "n_logical_layers"):
        assert rec["execution"][k] == ufl["execution"][k], k
    assert rec["checkpoint"]["files_sha256"]["config.json"] == ufl["checkpoint"]["files_sha256"]["config.json"]


def test_the_launcher_registers_the_build_and_the_training_kind():
    from stages.depth_merge import common as DC
    from stages.depth_recurrence import launch as L
    from stages.depth_recurrence import schedule as SCH
    v = L.VARIANT
    assert UM.BUILD_KIND in v.custom and v.build_kinds[UM.BUILD_KIND] == UM.ARM
    assert v.train_kinds[UM.TRAIN_KIND] == (UM.ARM,) and UM.TRAIN_KIND not in v.pair_kinds
    assert v.arm_of(UM.TRAIN_KIND, None) == UM.ARM
    assert (UM.REPO / v.custom[UM.BUILD_KIND].driver).is_file()
    assert DC.is_recurrent(UM.ARM) and SCH.base_of(UM.ARM) == UM.BASE and SCH.SCHEDULE_OF[UM.BASE] == "UFL"
    c = L.kind_conditions(UM.BUILD_KIND)
    assert c["build_arm"] == UM.ARM and c["merge_design_sha256"] == UM.sha256_file(UM.MERGE_DESIGN)
    assert v.custom[UM.BUILD_KIND].relay_need_bytes > 4_000_000_000


def test_the_result_reads_only_a_completed_training_of_its_own_kind():
    from stages.depth_recurrence import fl_b_result as FB
    from stages.depth_recurrence import ufl_merge_result as UR
    assert UR.PAIRS[0] == ("UFLM", "UFL")
    run = UM.training_closed_out()                      #: the arm's completed training, read from its closeout
    if run is None:
        with pytest.raises(FB.ResultError):              #: no ufl_merge_train run holds a final yet
            FB.fl_unit(UM.ARM, kind=UM.TRAIN_KIND)
    else:                                                #: after it (2026-12-19): exactly that run, of this kind
        assert FB.fl_unit(UM.ARM, kind=UM.TRAIN_KIND)["training_run"] == run
    assert FB.fl_unit(UM.UFL_ARM)["training_run"] == "v3_mse_fl_train_20261215_153450"   #: U-FL's, as before


# ---- the build's takeover (`ufl_merge_build.take_over`, `run`): CPU, stand-ins for the teacher and the relay ---------

def _ub():
    from stages.depth_recurrence import ufl_merge_build as UB
    return UB


IDENT = {"statistics": "5" * 64, "checkpoint": "c" * 64,
         "parts": {**{k: {"part": k} for k in ("teacher", "mapping", "calibration", "base")},
                   "statistics_code": "s" * 64, "merge": {"method": UM.METHOD}}}
WANT = {"ufl_merge/init_record.json", "ufl_merge/records/build.json", "ufl_merge/records/alignments/1-2.json",
        "ufl_merge/records/merge_statistics.safetensors"}


def _irec(status):
    rec = _complete_record()
    rec.update(status=status, identity={"sha256": IDENT["checkpoint"], "parts": {"merge": {"method": UM.METHOD}}})
    if status == "ON_RELAY":
        rec["relay"]["init"].pop("handoff")
    if status == "BUILT":
        rec["relay"] = {}
    return rec


def _earlier(tmp, irec=None, *, build=None, pairs=None, stats=None):
    """An earlier attempt's secured evidence as the poll leaves it (``<scr>/store/out``), with its COMPLETE report and
    a live stream."""
    UB = _ub()
    scr = tmp / "earlier"
    out = scr / "store" / "out"
    if irec is not None:
        UB.write_json(UM.out_record(out), irec)
    UB.write_json(UB.records(out) / "build.json", build or {"run_id": "earlier"})
    for tag, x in (pairs or {}).items():
        UB.write_json(UB.records(out) / "alignments" / f"{tag}.json", x)
    if stats is not None:
        UB.stats_path(out).write_bytes(stats)
    UB.write_json(out / "report.json", {"status": "COMPLETE", "run_id": "earlier"})
    (out / "live").mkdir()
    (out / "live" / "stream.jsonl").write_text("{}\n")
    return scr, out


def _archive(scr, out):
    """The launcher's own resume archive of that evidence (`depth_merge.session.stage_resume`'s, without the upload)."""
    from stages.depth_merge import session as S
    from stages.depth_recurrence import launch as L
    from stages.teacher_parent_initialization import launch as TL
    return TL.resume_archive(scr, scr / "resume_earlier.tgz", out=out,
                             manifest=S.resume_manifest(L.VARIANT, UM.BUILD_KIND, None, out, "earlier"))


def _stub(monkeypatch, gpu=None):
    """The contract and the identities stood in ($0: no session, no teacher); the teacher refused unless ``gpu``; the
    handoff counted, a second put refused."""
    UB = _ub()
    calls = {"hand_off": 0, "put_init": 0}
    monkeypatch.setattr(UB, "contract", lambda work, device: {
        "merge_design_sha256": "m", "spans": [], "pairs": [], "execution": {}, "position_policy": {}})
    monkeypatch.setattr(UM, "identity", lambda c, *a, **k: IDENT)

    def no_teacher(*a, **k):
        raise AssertionError("the teacher was loaded")
    monkeypatch.setattr(UB, "Gpu", gpu or no_teacher)

    def hand_off(rec, work, run_id):
        calls["hand_off"] += 1
        return {"verified": True}

    def put_init(*a, **k):
        calls["put_init"] += 1
        raise AssertionError("the init was put again")
    monkeypatch.setattr(UB, "hand_off", hand_off)
    monkeypatch.setattr(UB, "put_init", put_init)
    return calls


def _main(tmp, resume):
    UB = _ub()
    new = tmp / "new"
    rc = UB.main(["--run-id", "new", "--out", str(new), "--work", str(tmp / "work"), "--status", str(tmp / "status"),
                  "--device", "cpu", "--resume", str(resume)])
    return rc, new, json.loads((new / "report.json").read_text())


def test_the_build_takes_over_an_earlier_attempt_s_tree_from_its_archive_or_its_directory(tmp_path):
    UB = _ub()
    pair = {"inputs": {"code_sha256": "a" * 64}, "ffn_perm": [1, 0], "kv_perm": [0], "q_perm_within": [[0]],
            "summary": {}}
    scr, out = _earlier(tmp_path, _irec("COMPLETE"), pairs={"1-2": pair}, stats=b"\x00statistics")
    for name, src in (("archive", _archive(scr, out)), ("out", out), ("session", scr)):
        dest = tmp_path / name
        dest.mkdir()
        doc = UB.take_over(src, dest)
        assert set(doc["taken"]) - {"resume_manifest.json"} == WANT and doc["left_behind"] == ["report.json"], name
        assert doc["manifest"] == {"present": name == "archive", "problems": []}
        for r in WANT:
            assert (dest / r).read_bytes() == (out / r).read_bytes(), (name, r)
        assert not (dest / "report.json").exists() and not (dest / "live").exists()
        assert UB.persisted_pairs(dest)["1->2"] == pair
    #: a file that is not the manifest's, and another kind's archive, are refused
    for mutate in (lambda m: m["files_sha256"].update({"ufl_merge/records/build.json": "0" * 64}),
                   lambda m: m.update(kind="v3_mse_fl_train")):
        src = tmp_path / f"m{id(mutate)}"
        shutil.copytree(tmp_path / "archive", src)
        m = json.loads((src / "resume_manifest.json").read_text())
        mutate(m)
        (src / "resume_manifest.json").write_text(json.dumps(m))
        dest = tmp_path / f"d{id(mutate)}"
        dest.mkdir()
        with pytest.raises(UB.BuildError):
            UB.take_over(src, dest)
    with pytest.raises(UB.BuildError, match="no such archive"):
        UB.take_over(tmp_path / "absent.tgz", tmp_path / "archive")


def test_the_work_directory_exists_before_the_statistics_relay_put(tmp_path, monkeypatch):
    """ufl_merge_build_20261218_094817 (attempt 1): every pair aligned and the statistics saved, then the statistics'
    relay put failed its verifying download, because the relay makes its temporary directory under ``scratch`` (the
    driver's ``--work``) and nothing had created it. Taken over from that state, the driver's ``main`` creates
    ``--work`` before the put (a stand-in relay that uses ``scratch`` as `relay._download_hashes` does), records the
    statistics' verified relay copy and reaches the weights step without collecting the statistics again."""
    from stages.teacher_parent_initialization import relay as R
    UB = _ub()
    _stub(monkeypatch, gpu=lambda work, device, rec: SimpleNamespace())
    stats = b"\x00statistics"
    sha = hashlib.sha256(stats).hexdigest()
    build = {"run_id": "earlier", "statistics": {"saved_utc": "t", "tensors_sha256": sha,
                                                 "identity": {"sha256": IDENT["statistics"]}}}
    scr, out = _earlier(tmp_path, build=build, stats=stats)
    puts = []

    def run_online(op, payload, timeout_s=None):
        assert op == "put"
        with tempfile.TemporaryDirectory(dir=payload["scratch"]):
            pass
        puts.append(payload)
        return {"verified": True, "files_sha256": {f"statistics/{UM.STATS}.safetensors": sha}}

    def weights_step(*a, **k):
        raise UB.BuildError("stop: the weights step was reached")

    def no_statistics(*a, **k):
        raise AssertionError("the statistics were collected again")
    monkeypatch.setattr(R, "run_online", run_online)
    monkeypatch.setattr(UB, "weights_step", weights_step)
    monkeypatch.setattr(UB, "statistics_step", no_statistics)
    assert not (tmp_path / "work").exists()
    rc, new, rep = _main(tmp_path, _archive(scr, out))
    assert rc == 1 and rep["problems"] == ["BuildError: stop: the weights step was reached"]
    assert len(puts) == 1 and (tmp_path / "work").is_dir()
    assert UB.read(UB.records(new) / "build.json")["statistics"]["relay"]["verified"] is True


def _batches(n=3, t=40, vocab=128):
    g = torch.Generator().manual_seed(5)
    seqs = [torch.randint(0, vocab, (1, t), generator=g) for _ in range(n)]

    def make():
        for s in seqs:
            yield SimpleNamespace(batch=SimpleNamespace(input_ids=s, attention_mask=torch.ones_like(s)),
                                  original_indices=(0,))
    return make


@torch.no_grad()
def test_a_takeover_reuses_the_finished_pairs_and_recollects_unfinished_statistics(teacher, tmp_path, monkeypatch):
    """The real statistics step on the tiny teacher: an attempt lost after two of its three pairs (its statistics file
    never saved) is taken over; the statistics are collected again, the two pairs reused under the same inputs, the
    third computed, and the permutations are the uninterrupted attempt's."""
    UB = _ub()
    adapter = _adapter()
    n_q, n_kv, _hd = adapter.head_groups(adapter.spec_of(teacher))
    d = json.loads(json.dumps(UM.merge_design()))
    d["statistics"]["expected"].update(packed_sequences=3, statistics_positions=120)
    d["alignment"]["reuse_candidates"] = {}
    monkeypatch.setattr(UM, "merge_design", lambda *a, **k: d)

    class AllPositions:
        def token_mask_for(self, batch, idx):
            return None

        def report(self):
            return {"policy": "every position (test)"}
    g = SimpleNamespace(adapter=adapter, teacher=teacher, merged=[(1, 2), (3, 4, 5)], batches=_batches(),
                        active=AllPositions(), n_q=n_q, n_kv=n_kv,
                        s=SimpleNamespace(config=SimpleNamespace(forward_context=SimpleNamespace(as_dict=dict))))
    first = tmp_path / "earlier" / "store" / "out"
    whole = UB.statistics_step(g, {}, first, UB.Status(tmp_path / "s1"), "earlier")
    assert set(whole["alignment_reuse"].values()) == {"computed"} and len(whole["alignment_reuse"]) == 3
    (UB.records(first) / "alignments" / "3-5.json").unlink()
    UB.stats_path(first).unlink()
    new = tmp_path / "new"
    new.mkdir()
    UB.take_over(first, new)
    rec = UB.read(UB.records(new) / "build.json")
    assert rec["statistics"].get("saved_utc") is None                  #: the build record as the lost attempt left it
    again = UB.statistics_step(g, rec, new, UB.Status(tmp_path / "s2"), "new")
    assert again["alignment_reuse"] == {"1->2": "reused (same inputs)", "3->4": "reused (same inputs)",
                                        "3->5": "computed"}
    assert again["permutation_sha256"] == whole["permutation_sha256"]


def test_complete_statistics_under_this_identity_are_reused_not_recollected(tmp_path, monkeypatch):
    UB = _ub()
    built = []
    _stub(monkeypatch, gpu=lambda work, device, rec: built.append(1) or SimpleNamespace())
    monkeypatch.setattr(UB, "statistics_step", lambda *a, **k: pytest.fail("the statistics were collected again"))
    monkeypatch.setattr(UB, "put_statistics", lambda *a, **k: pytest.fail("the statistics were put again"))
    out, work = tmp_path / "out", tmp_path / "work"
    sp = UB.stats_path(out)
    sp.parent.mkdir(parents=True)
    sp.write_bytes(b"\x00statistics")
    UB.write_json(UB.records(out) / "build.json", {"statistics": {
        "saved_utc": "t", "tensors_sha256": UM.sha256_file(sp), "identity": {"sha256": IDENT["statistics"]},
        "relay": {"verified": True}}})

    def weights(g, rec, out, work, status, ident, run_id):
        ck = work / "init"
        ck.mkdir(parents=True)
        for n in UM.INIT_FILES:
            (ck / n).write_bytes(n.encode())
        r = _irec("BUILT")
        r["checkpoint"]["files_sha256"] = {n: UM.sha256_file(ck / n) for n in UM.INIT_FILES}
        r["commit"]["selected_rows"][0]["single_shard_sha256"] = r["checkpoint"]["files_sha256"]["model.safetensors"]
        return r
    monkeypatch.setattr(UB, "weights_step", weights)
    monkeypatch.setattr(UB, "put_init", lambda rec, ckpt, work, run_id: {
        "verified": True, "prefix": "p", "files_sha256": {f"init/{n}": x for n, x in rec["checkpoint"]["files_sha256"].items()}})
    rep = UB.run(out, work, "cpu", UB.Status(tmp_path / "st"), "new")
    assert rep["status"] == "COMPLETE" and rep["actions"][0] == "statistics: reused (this identity)" and built == [1]


@pytest.mark.parametrize("status", ["BUILT", "ON_RELAY", "COMPLETE"])
def test_a_taken_over_init_is_never_rebuilt_and_only_its_missing_durability_runs(status, tmp_path, monkeypatch):
    """BUILT with a legal relay copy (every file at its prefix with the recorded content sha256): handed off, not
    rebuilt or put again; ON_RELAY: the handoff only; COMPLETE: nothing at all. The teacher is never loaded."""
    UB = _ub()
    calls = _stub(monkeypatch)
    irec = _irec(status)
    if status == "BUILT":
        from stages.depth_margin_selection import inits as I
        _root, prefix = UB.prefix_of(irec)
        monkeypatch.setattr(I, "relay_lfs", lambda paths: {
            f"{prefix}/init/{n}": x for n, x in irec["checkpoint"]["files_sha256"].items()})
    scr, out = _earlier(tmp_path, irec)
    rc, new, rep = _main(tmp_path, _archive(scr, out))
    assert rc == 0 and rep["status"] == "COMPLETE" and rep["run_id"] == "new"
    assert rep["actions"] == [f"weights: taken over ({status})"]
    assert calls == {"hand_off": 0 if status == "COMPLETE" else 1, "put_init": 0}
    assert UM.build_completion(new) == {}


def test_a_failed_attempt_reports_its_own_failure_never_the_earlier_complete(tmp_path, monkeypatch):
    def gpu(*a, **k):
        raise RuntimeError("no GPU in this attempt")
    _stub(monkeypatch, gpu=gpu)
    from stages.depth_margin_selection import inits as I
    monkeypatch.setattr(I, "relay_lfs", lambda paths: {})               #: the BUILT init is neither here nor there
    scr, out = _earlier(tmp_path, _irec("BUILT"))
    rc, new, rep = _main(tmp_path, _archive(scr, out))
    assert rc == 1 and rep["status"] == "FAILED" and rep["run_id"] == "new" and "no GPU" in rep["problems"][0]
    assert "report" in UM.build_completion(new)
    assert json.loads((new / "restored.json").read_text())["left_behind"] == ["report.json"]


def test_a_taken_over_build_s_output_passes_the_runner_s_teardown_gate_and_a_failed_one_does_not(tmp_path, monkeypatch):
    """The driver's `main` writes where the session puts it (`gate_harness`): the runner's real teardown gate pulls a
    COMPLETE takeover's evidence and the build's completion reads it complete; a failed attempt is not secured."""
    from shared import study_engineering as SE
    from stages.depth_merge.tests.gate_harness import LocalPod, pod_path, teardown_gate
    from stages.depth_recurrence import launch as L
    UB = _ub()
    _stub(monkeypatch)
    scr, out = _earlier(tmp_path, _irec("COMPLETE"))
    tgz = _archive(scr, out)
    launch = L.launch_spec(UM.BUILD_KIND, minutes=30)
    for run_id, resume, want in (("ufl_merge_build_ok", tgz, True), ("ufl_merge_build_failed", tmp_path / "none", False)):
        pod = LocalPod(tmp_path / f"pod_{run_id}")
        ev = pod_path(pod, SE.evidence_dir(launch, run_id))
        status = pod_path(pod, launch.status())
        rc = UB.main(["--run-id", run_id, "--out", str(ev), "--work", str(tmp_path / f"w_{run_id}"), "--status",
                      str(status), "--device", "cpu", "--resume", str(resume)])
        assert (rc == 0) is want
        ok, why, _ctx = teardown_gate(monkeypatch, launch, run_id, pod, tmp_path / f"scr_{run_id}")
        assert ok is want, why
        if want:
            assert UM.build_completion(tmp_path / f"scr_{run_id}" / "store" / "out") == {}


# ---- the dev-box archive plan (`ufl_merge.archive_object`, `storage_terms`; `relocate_dms_option_a.py --ufl-merge`) ----

def test_the_archive_objects_come_from_the_sealed_records_and_the_init_s_relay_copy_waits_for_the_training(
        tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / UM.rel(UM.MERGE_DESIGN)).parent.mkdir(parents=True)
    shutil.copyfile(UM.MERGE_DESIGN, root / UM.rel(UM.MERGE_DESIGN))
    with pytest.raises(UM.MergeError, match="does not exist yet"):
        UM.archive_object("init", root=root)                             #: nothing is archived before the build
    with pytest.raises(UM.MergeError, match="run id"):
        UM.archive_object("final", root=root)
    rec = _complete_record()
    rec.update(run_id="ufl_merge_build_x")
    rec["relay"]["init"]["files_sha256"]["init/model.safetensors"] = "ab" * 32
    p = root / UM.rel(UM.MERGE_RECORD)
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(rec))
    o = UM.archive_object("init", root=root)
    assert (o["sha256_prefix"], o["producer_run"], o["key"], o["weights"]) == ("abababab", "ufl_merge_build_x",
                                                                                "relay.init", "init/model.safetensors")
    assert o["expected"] == {"n_parameters": 2003851776, "dtype": "BF16", "num_hidden_layers": 16} and o["retire_gate"]
    #: the relocation tool refuses the init's relay copy until a training session closed the unit out
    monkeypatch.syspath_prepend(str(UM.REPO / "scripts/maintenance/consolidation"))
    RL = importlib.import_module("relocate_dms_option_a")
    monkeypatch.setattr(UM, "archive_object", lambda which, run_id=None, root=UM.REPO: dict(o))
    assert UM.training_closed_out(root) is None
    monkeypatch.setattr(UM, "training_closed_out", lambda root=UM.REPO: None)
    assert RL.ufl_merge("init")["retire_problems"]()
    monkeypatch.setattr(UM, "training_closed_out", lambda root=UM.REPO: "ufl_merge_train_x")
    assert RL.ufl_merge("init")["retire_problems"]() == []
    done = root / UM.rel(UM.LOGS) / "runs" / "ufl_merge_train_x" / "closeout" / "session_completion.json"
    done.parent.mkdir(parents=True)
    done.write_text(json.dumps({"kind": UM.TRAIN_KIND, "arm": UM.ARM, "status": "COMPLETE", "unfinished": {},
                                "run_id": "ufl_merge_train_x"}))
    monkeypatch.undo()
    assert UM.training_closed_out(root) == "ufl_merge_train_x"


def test_the_real_plan_differs_from_the_sealed_projection_only_by_what_the_build_filled():
    """Maintainer review of 0094f9d7: the real plan against the projection sealed at 63b86106, strict (absent is not
    null), rebuilt from that commit's records alone: every differing leaf a filled placeholder, a leaf the build
    derived (the training design, the execution digest, the init record's hash) or a relay record field the projection
    did not have; none the other way round."""
    doc = UM.projection_vs_real()
    assert doc["outside_the_build"] == [] and doc["base"]["commit"] == UM.PROJECTION_BASE
    assert doc["summary"] == {"placeholder_filled": 4, "derived_from_the_build": 5, "absent_in_projection": 23}
    assert all(r["leaf"].startswith("units.0.initialization.relay.") for r in doc["rows"]
               if r["class"] == "absent_in_projection")
    committed = json.loads((UM.REPO / UM.rel(UM.PROJECTION_VS_REAL)).read_text())
    assert committed == json.loads(UM.dumps(doc))


@pytest.mark.parametrize("adopted", [False, True])
def test_the_storage_terms_place_every_byte_stage_by_stage(monkeypatch, adopted):
    """Before the build, its init and statistics are subtracted from the live headroom; once it is adopted they are
    on the relay and inside the live reading, and are not subtracted again (the first quote after the real build,
    2026-12-18, read a negative rotation slack from that double count)."""
    gib = 2 ** 30
    if adopted:
        assert (UM.REPO / UM.rel(UM.MERGE_RECORD)).is_file()
    else:
        monkeypatch.setattr(UM, "MERGE_RECORD", UM.LOGS / "inits" / "absent" / "merge_record.json")
    plan = UM.projected_plan()
    t = UM.storage_terms(plan, {"headroom_bytes": 50 * gib, "used_bytes": 40 * gib}, {"free_bytes": 30 * gib})
    r, d = t["relay"], t["dev_box"]
    init, stats = r["build_adds"]["init"], r["build_adds"]["statistics_bound"]
    need = r["training_need"]
    final, archive = need["admission_sizes"]["final_fp32"], need["archive_bytes"]
    pending = 0 if adopted else init + stats
    assert r["build_on_relay"] is adopted and r["build_pending_bytes"] == pending
    assert r["headroom_after_build_bytes"] == 50 * gib - pending
    assert r["rotation_peak_slack_gib"] == round((50 * gib - pending - need["need_bytes"]) / gib, 3)
    #: after the closeout: the init (inside the live reading once built) leaves, the closeout archive stays
    after = 40 * gib - init + archive if adopted else 40 * gib + stats + archive
    assert r["used_after_closeout_gib"] == round(after / gib, 3)
    assert r["round_holds_bytes"]["after_closeout_archived"] == stats + archive
    assert r["round_holds_bytes"]["after_closeout_if_not_archived"] == init + stats + final + archive
    assert [x["stage"] for x in d["stages"]] == ["download / build", "build closeout", "training rotation",
                                                 "training closeout"]
    assert d["peak_bytes"] == init + final + int(0.5 * gib) + int(1.5 * gib)
    #: the stages done are in the live free reading: the build's evidence once adopted, the init once archived here
    def kept_here(which):
        o = UM.merge_design()["storage"]["archive"]["objects"][which]
        rp = UM.REPO / o["retention"]
        e = (json.loads(rp.read_text())["products"].get(o["product"]) or {}) if rp.is_file() else {}
        return e.get("kept_on") == "dev_box" and bool((e.get("readable") or {}).get("ok"))
    #: the training's stages from its own records (done once its session closed out, 2026-12-19)
    trained = UM.training_closed_out() is not None
    assert [x["done"] for x in d["stages"]] == [adopted, kept_here("init"), trained, kept_here("final")]
    assert d["remaining_bytes"] == sum(x["adds_bytes"] for x in d["stages"] if not x["done"])
    assert d["fits"] is (30 * gib - d["remaining_bytes"] >= d["reserve_bytes"])
    assert t["protected"].startswith("U-FL's init and final")


# ---- the final's relay copy: removed only after a closed-out session evaluated THAT final (`ufl_merge.retire_problems`,
# `relocate_dms_option_a.py --ufl-merge final RUN --retire`, its real fetch and retire with the relay stood in) --------

PRODUCER = "ufl_merge_train_20270101_000000"
LATER = "ufl_merge_train_20270102_000000"
PLAN = {"plan": f"{UM.rel(UM.LOGS)}/plans/training_plan_{UM.ARM}.json", "plan_sha256": "cd" * 32}
#: a closeout record the real writer (`depth_merge.session.completion`, a single-arm training kind) produced
WRITTEN = UM.LOGS / "runs/v3_mse_train_20261212_122313/closeout/session_completion.json"
WRITTEN_ARM, WRITTEN_SHA = "depth_loop_real_mse", "8eef0301ee26eac81906cfce6d8e3416038ee20cc61edd131f02a55730de6911"


def _closeout(root, run_id, sha, *, unfinished_modes=(), unit_arm=UM.ARM, plan=PLAN):
    """``run_id``'s closeout record: the real writer's record re-keyed to this arm (or ``unit_arm``'s unit), its final
    ``sha``, the modes in ``unfinished_modes`` interrupted (their sets incomplete, the session INCOMPLETE); its grant
    ``plan``."""
    text = WRITTEN.read_text().replace(WRITTEN_SHA, sha).replace("v3_mse_train_20261212_122313", run_id)
    doc = json.loads(text.replace(f'"{WRITTEN_ARM}', f'"{unit_arm}').replace('"kind": "v3_mse_train"',
                                                                                f'"kind": "{UM.TRAIN_KIND}"'))
    doc["arm"] = doc["session"]["arm"] = UM.ARM
    for m in unfinished_modes:
        st = doc["session"]["sets"][f"{unit_arm}_s{UM.SEED}/{m}"]
        st.update(complete=False, problems={"generations": "the evaluation was interrupted"})
    if unfinished_modes:
        doc["session"]["complete"] = False
        doc.update(status="INCOMPLETE", unfinished={"sets": {f"{unit_arm}_s{UM.SEED}/{m}": {} for m in unfinished_modes}})
    d = root / UM.rel(UM.LOGS) / "runs" / run_id
    (d / "closeout").mkdir(parents=True, exist_ok=True)
    (d / "closeout" / "session_completion.json").write_text(json.dumps(doc))
    _grant(root, run_id, plan)
    return doc


def _grant(root, run_id, plan):
    g = root / UM.rel(UM.LOGS) / "runs" / run_id / "governance" / "authorization.json"
    g.parent.mkdir(parents=True, exist_ok=True)
    g.write_text(json.dumps({"stage_conditions": {"arm": UM.ARM, **plan}}))


@pytest.fixture
def final_world(tmp_path, monkeypatch):
    """The producer's sealed final and grant in a repository root, the relocation tool bound to it (its records, the
    tombstones, the store all under ``tmp_path``), the relay and the provider stood in; the final already backed up
    on the dev box by the tool's real ``--fetch`` (before any evaluation finished)."""
    root = tmp_path / "repo"
    md = json.loads(UM.MERGE_DESIGN.read_text())
    md["storage"]["archive"]["store"] = str(tmp_path / "store")
    (root / UM.rel(UM.MERGE_DESIGN)).parent.mkdir(parents=True)
    (root / UM.rel(UM.MERGE_DESIGN)).write_text(json.dumps(md))
    shutil.copyfile(UM.DESIGN, root / UM.rel(UM.DESIGN))
    blobs = {"model.safetensors": b"the fp32 final", "config.json": b"{}", "generation_config.json": b"{}"}
    files = {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()}
    sha = files["model.safetensors"]
    prefix = f"durable/stage1_depth_recurrence/{UM.ARM}/{UM.UNIT}/final/{sha[:16]}"
    sealed = root / UM.rel(UM.LOGS) / "runs" / PRODUCER / "evidence" / UM.UNIT / "final.json"
    sealed.parent.mkdir(parents=True)
    sealed.write_text(json.dumps({"relay": "relay/repo", "prefix": prefix, "files_sha256": files, "verified": True,
                                  "bytes": {k: len(v) for k, v in blobs.items()}}))
    _grant(root, PRODUCER, PLAN)
    (root / UM.rel(UM.LOGS) / "storage").mkdir()                          #: the experiment's (it exists in the tree)
    tombs = tmp_path / "tombstones.json"
    tombs.write_text(json.dumps({"fields": [], "tombstones": []}))
    monkeypatch.syspath_prepend(str(UM.REPO / "scripts/maintenance/consolidation"))
    RL = importlib.import_module("relocate_dms_option_a")
    from shared import study_engineering as SE
    from stages.teacher_parent_initialization import relay as R
    monkeypatch.setattr(RL, "REPO", root)
    monkeypatch.setattr(RL, "TOMBSTONES", tombs)
    ao, rp = UM.archive_object, UM.retire_problems
    monkeypatch.setattr(UM, "archive_object", lambda which, run_id=None, root=root: ao(which, run_id, root))
    monkeypatch.setattr(UM, "retire_problems", lambda which, run_id=None, root=root: rp(which, run_id, root))
    removes = []

    def relay_check(rec, fs):
        n = 0 if removes else len(fs)
        return {"paths": len(fs), "present": n, "weights_lfs_sha256_match": bool(n), "problems": [], "utc": "t"}

    def get(rec, dest):
        for k in rec["files_sha256"]:
            (Path(dest) / k).write_bytes(blobs[k])
        return {"files": sorted(rec["files_sha256"])}

    def readable(dest, fs, o):
        here = {k: hashlib.sha256((dest / k).read_bytes()).hexdigest() for k in fs}
        return {"files_on_disk_sha256": here, "sha256_match": here == fs, "ok": here == fs}

    def run_online(op, payload, timeout_s=None):
        assert op == "remove"
        assert json.loads(tombs.read_text())["tombstones"], "the tombstone is written before any relay removal"
        removes.append(payload)
        return {"verified_absent": True, "removed_paths": sorted(payload["record"]["files_sha256"]), "freed_bytes": 1}

    monkeypatch.setattr(RL, "relay_check", relay_check)
    monkeypatch.setattr(RL, "readable", readable)
    monkeypatch.setattr(RL, "reserve_bytes", lambda: 0)
    monkeypatch.setattr(R, "get", get)
    monkeypatch.setattr(R, "run_online", run_online)
    monkeypatch.setattr(SE, "live_position", lambda repo, **k: {"account_pods": []})
    objects = {"ufl_merge_final": RL.ufl_merge("final", PRODUCER)}
    assert set(RL.fetch(objects)) == {"ufl_merge_final"}                  #: the backup needs no evaluation
    ret = json.loads((root / objects["ufl_merge_final"]["retention"]).read_text())
    entry = ret["products"][f"{UM.UNIT}/final"]
    assert entry["kept_on"] == "dev_box" and entry["readable"]["ok"] and entry["relocated"]["relay_copy"] == "kept until --retire"
    return SimpleNamespace(root=root, RL=RL, objects=objects, sha=sha, removes=removes, tombs=tombs,
                           retention=root / objects["ufl_merge_final"]["retention"])


def _refused(w):
    with pytest.raises(SystemExit, match="its relay copy stays"):
        w.RL.retire({k: dict(v) for k, v in w.objects.items()})
    assert w.removes == [] and json.loads(w.tombs.read_text())["tombstones"] == []
    entry = json.loads(w.retention.read_text())["products"][f"{UM.UNIT}/final"]
    assert entry["kept_on"] == "dev_box" and entry["relocated"]["relay_copy"] == "kept until --retire"


@pytest.mark.parametrize("interrupted", [None, ("H-N",), ("H-T",), ("H-T", "H-N")])
def test_a_verified_local_final_keeps_its_relay_copy_while_its_evaluation_is_unfinished(final_world, interrupted):
    w = final_world
    if interrupted is not None:                       #: trained and persisted, the evaluation interrupted, pod gone
        _closeout(w.root, PRODUCER, w.sha, unfinished_modes=interrupted)
    assert UM.final_evaluated(PRODUCER, w.sha, w.root)[0] is None
    _refused(w)


@pytest.mark.parametrize("other", ["final", "unit", "plan", "arm"])
def test_a_complete_closeout_of_another_final_unit_or_plan_never_licenses_the_removal(final_world, other):
    w = final_world
    _closeout(w.root, PRODUCER, w.sha, unfinished_modes=("H-N",))
    doc = _closeout(w.root, LATER, "ef" * 32 if other == "final" else w.sha,
                    unit_arm=f"{UM.ARM}_other" if other == "unit" else UM.ARM,
                    plan={**PLAN, "plan_sha256": "ab" * 32} if other == "plan" else PLAN)
    assert doc["status"] == "COMPLETE" and doc["unfinished"] == {}
    if other == "arm":
        doc["arm"] = UM.UFL_ARM
        (w.root / UM.rel(UM.LOGS) / "runs" / LATER / "closeout/session_completion.json").write_text(json.dumps(doc))
    done, why = UM.final_evaluated(PRODUCER, w.sha, w.root)
    assert done is None and why[LATER]
    _refused(w)


def test_a_later_attempt_that_evaluated_the_same_final_licenses_the_removal_after_the_tool_s_own_checks(final_world):
    w = final_world
    _closeout(w.root, PRODUCER, w.sha, unfinished_modes=("H-T", "H-N"))   #: the producing attempt never finished
    _closeout(w.root, LATER, w.sha)                                         #: a resume took the final over, evaluated
    assert UM.final_evaluated(PRODUCER, w.sha, w.root) == (LATER, {})
    out = w.RL.retire({k: dict(v) for k, v in w.objects.items()})
    assert out["ufl_merge_final"]["local_sha256_match"] is True
    assert len(w.removes) == 1 and w.removes[0]["record"]["prefix"].endswith(w.sha[:16])
    t = json.loads(w.tombs.read_text())["tombstones"]
    assert len(t) == 1 and t[0]["weights_sha256"] == w.sha and t[0]["deletion"]["status"] == "DELETED"
    entry = json.loads(w.retention.read_text())["products"][f"{UM.UNIT}/final"]
    assert entry["kept_on"] == "dev_box" and entry["relocated"]["relay_copy"]["retired"] is True
