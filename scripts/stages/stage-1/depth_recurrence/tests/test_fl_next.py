"""FL-Next (maintainer brief 2026-12-18): the next-kept fill of R-FL's and U-FL's structures, checked on the dev box with
CPU, tiny models and stand-ins only. Nothing here writes a real record: every write goes to a temporary directory."""
from __future__ import annotations

import copy
import hashlib
import json
import runpy
import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts", "scripts/stages/stage-1"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from aadistill.initialization.adapters import recurrent_depth as RD  # noqa: E402
from aadistill.initialization.adapters.families import register_custom_model_families  # noqa: E402
from aadistill.initialization.planning import layer_merge as LM  # noqa: E402
from aadistill.training import hidden_state as HS  # noqa: E402
from stages.depth_merge import plan as PL  # noqa: E402
from stages.depth_merge import session as S  # noqa: E402
from stages.depth_recurrence import fl_next as FN  # noqa: E402
from stages.depth_recurrence import launch as L  # noqa: E402
from stages.depth_recurrence import schedule as SCH  # noqa: E402

GEOM = dict(vocab_size=67, hidden_size=32, intermediate_size=40, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, tie_word_embeddings=True, max_position_embeddings=256, rope_theta=10000.0)


def _ids(seed=1, n=2, t=9):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, GEOM["vocab_size"], (n, t), generator=g)


def _teacher(n_layers: int, seed: int = 0) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    m = Qwen3ForCausalLM(Qwen3Config(num_hidden_layers=n_layers, **GEOM)).double().eval()
    with torch.no_grad():                           #: non-unit norms so a norm mix-up cannot hide
        for mod in m.modules():
            if hasattr(mod, "variance_epsilon"):
                mod.weight.uniform_(0.5, 1.5)
    return m


def _student_of(teacher: Qwen3ForCausalLM, kept: list[int], l2b: list[int]) -> RD.RecurrentDepthForCausalLM:
    """The recurrent model whose block j holds teacher layer kept[j]'s weights, run on ``l2b``."""
    cfg = RD.RecurrentDepthConfig(num_hidden_layers=len(l2b), layer_to_block=l2b, num_parameter_blocks=len(kept), **GEOM)
    m = RD.RecurrentDepthForCausalLM(cfg).double().eval()
    sd = {}
    for n, t in teacher.state_dict().items():
        if n.startswith("model.layers."):
            i = int(n.split(".")[2])
            if i in kept:
                sd[n.replace(f"model.layers.{i}.", f"model.layers.{kept.index(i)}.", 1)] = t.clone()
        else:
            sd[n] = t.clone()
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}
    m.tie_weights()
    return m


def _next_l2b(n: int, kept: list[int]) -> list[int]:
    return RD.schedule_from_spans(LM.spans_to_next_kept_block(n, kept))["layer_to_block"]


# ---- the mapping ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("arm", FN.ORDER)
def test_every_logical_position_runs_the_block_of_the_next_kept_layer(arm):
    sch = FN.schedule(arm)
    kept, l2b = sch["kept_layers"], sch["layer_to_block"]
    assert (sch["n_parameter_blocks"], sch["n_logical_layers"], len(l2b)) == (16, 36, 36)
    assert sorted(set(l2b)) == list(range(16)) and sum(sch["executions_per_block"]) == 36
    assert [kept[b] for b in l2b] == [min(k for k in kept if k >= p) for p in range(36)]
    assert all(l2b[k] == j for j, k in enumerate(kept))                  #: a kept position runs its own block
    assert sch["block_source_teacher_layer"] == kept == [s[-1] for s in sch["spans"]]
    assert kept == FN.imported(FN.PIN[arm]["selection"])["checkpoint"]["kept"]   #: the original kept set
    assert sch["root_layer_of_layer"] == list(range(36))
    assert len(sch["changed_positions"]) == 20                            #: every deleted position, no kept one
    assert not FN.mapping_problems(sch, kept, 36)


def test_the_brief_s_four_execution_counts_hold():
    bc = FN.boundary_checks()
    assert bc["all_hold"]
    got = {k: (v["derived"]["before"], v["derived"]["after"]) for k, v in bc["checks"].items()}
    assert got == {"depth_loop_rfl_next_mse:T0": (2, 1), "depth_loop_rfl_next_mse:T6": (4, 1),
                   "depth_loop_ufl_next_mse:T6": (2, 3), "depth_loop_ufl_next_mse:T35": (1, 2)}


@pytest.mark.parametrize("arm", FN.ORDER)
def test_a_wrong_mapping_is_seen(arm):
    """The previous-kept mapping, and the old spans with each block's init 'moved' to the span's last layer, are both
    refused by the same check (the brief: never implement the round as fixed old spans with a moved init)."""
    sch = FN.schedule(arm)
    kept = sch["kept_layers"]
    old = FN.original_schedule(arm)
    prev = {**sch, "layer_to_block": old["layer_to_block"], "spans": old["spans"]}
    assert FN.mapping_problems(prev, kept, 36)
    moved = {**prev, "block_source_teacher_layer": [s[-1] for s in old["spans"]]}
    assert FN.mapping_problems(moved, kept, 36)


@pytest.mark.parametrize("arm", FN.ORDER)
def test_the_span_start_readers_would_misreport_these_spans(arm):
    """`v3_mse_fl.longest` names a block's teacher layer by its span's FIRST member: right for the original arms,
    wrong here, which is why FL-Next never calls it and records the source from the kept set."""
    from stages.depth_recurrence import v3_mse_fl as FL
    sch = FN.schedule(arm)
    old = FL.longest(sch["spans"])
    assert old["blocks"] == sch["longest"]["blocks"]
    assert old["teacher_layers"] != sch["longest"]["source_teacher_layers"]
    assert sch["longest"]["source_teacher_layers"] == [sch["kept_layers"][j] for j in sch["longest"]["blocks"]]
    orig = FL.longest(FN.original_schedule(arm)["spans"])
    assert orig["teacher_layers"] == [sch["kept_layers"][j] for j in orig["blocks"]]   #: right for the old rule


# ---- the weights, the configs, the identities -----------------------------------------------------------------------

@pytest.mark.parametrize("arm", FN.ORDER)
def test_the_untrained_weights_and_their_relay_copy_are_the_original_arm_s(arm):
    rec = json.loads((REPO / FN.rel(FN.init_record_path(arm))).read_text())
    orig = FN.imported(FN.PIN[arm]["init"])
    sel = FN.imported(FN.PIN[arm]["selection"])
    w = sel["checkpoint"]["files_sha256"]["model.safetensors"]
    assert rec["checkpoint"]["files_sha256"]["model.safetensors"] == orig["checkpoint"]["files_sha256"][
        "model.safetensors"] == w
    assert rec["relay"]["init"] == orig["relay"]["init"] == sel["relay"]["init"]      #: one physical object
    assert rec["checkpoint"]["artifact_digest"] != orig["checkpoint"]["artifact_digest"]
    assert rec["checkpoint"]["artifact_digest"] == SCH.execution_digest(w, rec["checkpoint"]["files_sha256"]["config.json"])
    old_cfg, new_cfg = FN.imported(FN.PIN[arm]["config"]), json.loads((REPO / FN.rel(FN.recurrent_config_path(arm))).read_text())
    assert sorted(k for k in old_cfg if old_cfg[k] != new_cfg.get(k)) == ["layer_to_block"]
    assert not FN.init_record_problems(rec, arm)
    assert not SCH.init_record_problems(rec, arm=arm)                                 #: the chain's dispatch


def test_the_round_imports_are_the_sealed_bytes_and_the_whole_preparation_derives():
    assert not FN.pin_problems()
    r = FN.check()
    assert r["ok"], r["problems"]


@pytest.mark.parametrize("arm", FN.ORDER)
def test_the_plan_differs_from_the_original_arm_s_only_where_declared(arm):
    doc = json.loads(PL.out_path(arm).read_text())
    d = FN.plan_diff(arm, doc)
    assert not d["outside_allowed"] and not d["equal_broken"] and d["leaves_compared"] > 500
    orig = FN.imported(FN.PIN[arm]["plan"])
    u, o = doc["units"][0], orig["units"][0]
    assert u["config"]["loss"] == o["config"]["loss"]
    assert u["config"]["loss"]["hidden_state"]["pairs"] == [[p, p] for p in range(36)]
    assert u["config"]["lineage"]["initialization"]["model_safetensors_sha256"] == \
        o["config"]["lineage"]["initialization"]["model_safetensors_sha256"]
    assert u["initialization"]["execution"]["layer_to_block"] == FN.schedule(arm)["layer_to_block"]
    #: a recipe leaf changed by mistake is caught, not explained away
    bad = copy.deepcopy(doc)
    bad["units"][0]["config"]["loss"]["hidden_state"]["weight"] = 2.0
    assert FN.plan_diff(arm, bad)["equal_broken"]
    sch = FN.schedule(arm)
    src = [sch["kept_layers"][b] for b in sch["layer_to_block"]]
    p = next(p for p in range(36) if src[p] != p)              #: a deleted position: its block's source is another layer
    bad = copy.deepcopy(doc)
    bad["units"][0]["config"]["loss"]["hidden_state"]["pairs"][p] = [p, src[p]]
    assert FN.plan_diff(arm, bad)["equal_broken"]


# ---- the hidden-state targets, the shared weights, the caches -----------------------------------------------------

def test_each_logical_execution_is_supervised_by_the_teacher_layer_of_its_position():
    """The trainer's own path (`capture_layer_outputs`, ``{s: got[t] for s, t in pairs}``, `HiddenSupervision`) with
    the plans' pairs [p, p] on the brief's example (kept T0, T3, T6 of 7): logical position p is compared with teacher
    layer p's output, never with the output of the layer whose weights its block holds."""
    teacher = _teacher(7)
    kept = [0, 3, 6]
    l2b = _next_l2b(7, kept)
    assert [kept[b] for b in l2b] == [0, 3, 3, 3, 6, 6, 6]
    student = _student_of(teacher, kept, l2b)
    x = _ids()
    rows = HS.flat_rows(torch.ones(x.shape[0], x.shape[1] - 1, dtype=torch.bool))
    pairs = [(p, p) for p in range(7)]
    with torch.no_grad():
        with HS.capture_layer_outputs(teacher, HS.teacher_layers(pairs), rows) as got:
            teacher(x, use_cache=False)
        targets = {s: got[t] for s, t in pairs}
        sup = HS.HiddenSupervision(rows, targets, record_states=True)
        student.model(x, hidden_supervision=sup, use_cache=False)
    assert sup.seen == list(range(7))
    err = {p: v[0] for p, v in sup.states_by_layer.items()}
    assert err[0] == 0.0                                 #: T0's weights on T0's input: the same state exactly
    assert all(err[p] > 0 for p in (1, 2, 4, 5))         #: a deleted position: another layer's weights, its own target
    #: the same states against each block's SOURCE layer would be other targets at every deleted position
    src = [kept[b] for b in l2b]
    with torch.no_grad(), HS.capture_layer_outputs(teacher, sorted(set(src)), rows) as got2:
        teacher(x, use_cache=False)
    assert all(not torch.equal(targets[p], got2[src[p]]) for p in (1, 2, 4, 5))


def _unrolled_copies(m):
    cfg = Qwen3Config(num_hidden_layers=m.config.num_hidden_layers, **GEOM)
    ref = Qwen3ForCausalLM(cfg).to(m.dtype).eval()
    sd = {}
    for n, t in m.state_dict().items():
        if n.startswith("model.layers."):
            b = int(n.split(".")[2])
            for p, bb in enumerate(m.config.layer_to_block):
                if bb == b:
                    sd[n.replace(f"model.layers.{b}.", f"model.layers.{p}.", 1)] = t.clone()
        else:
            sd[n] = t.clone()
    missing, unexpected = ref.load_state_dict(sd, strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}
    ref.tie_weights()
    return ref


def test_shared_blocks_are_registered_once_and_every_logical_layer_keeps_its_own_cache():
    teacher = _teacher(10, seed=2)
    kept = [0, 1, 4, 6, 9]
    l2b = _next_l2b(10, kept)
    assert l2b == [0, 1, 2, 2, 2, 3, 3, 4, 4, 4]
    m = _student_of(teacher, kept, l2b)
    #: one registration per block: 5 decoder blocks' parameters, never 10
    blocks = {n.split(".")[2] for n, _ in m.named_parameters() if n.startswith("model.layers.")}
    assert blocks == {"0", "1", "2", "3", "4"}
    x = _ids(n=1, t=6)
    with torch.no_grad():
        out = m(x, use_cache=True)
        cache = out.past_key_values
        assert len(cache.layers) == 10
        assert not torch.allclose(cache.layers[2].keys, cache.layers[3].keys)     #: block 2 at two positions
        seq, step_logits = x, out.logits[:, -1]
        for _ in range(3):
            nxt = step_logits.argmax(-1, keepdim=True)
            seq = torch.cat([seq, nxt], 1)
            step_logits = m(nxt, past_key_values=cache, use_cache=True).logits[:, -1]
            assert torch.allclose(step_logits, m(seq, use_cache=False).logits[:, -1], atol=1e-10, rtol=1e-9)
        ref = _unrolled_copies(m)                         #: the engine check's control: independent copies
        assert torch.equal(m(x, use_cache=False).logits, ref(x, use_cache=False).logits)
        assert torch.equal(m.generate(x, max_new_tokens=4, do_sample=False),
                           ref.generate(x, max_new_tokens=4, do_sample=False))
    #: no detach between iterations: a shared block's gradient sums every call
    m.train()
    m.zero_grad()
    m(x, use_cache=False).logits.square().sum().backward()
    g2 = m.model.layers[2].mlp.down_proj.weight.grad.clone()
    r = _unrolled_copies(m)
    r.train()
    r.zero_grad()
    r(x, use_cache=False).logits.square().sum().backward()
    want = sum(r.model.layers[p].mlp.down_proj.weight.grad for p in (2, 3, 4))
    assert torch.allclose(g2, want, atol=1e-10, rtol=1e-8)


def test_the_pod_s_staging_and_reload_execute_the_plan_s_config_on_unchanged_weights(tmp_path):
    """The pod's own entry (`train_driver.stage_init`, "already staged" path: the init's weights present and re-hashed)
    writes the plan's recurrent config text over a stand-in 16-block base; the reload runs that mapping on the base's
    weights unchanged, and the identity is the weights' and the written config's."""
    from stages.depth_merge import train_driver as TDR
    register_custom_model_families()
    arm = FN.ORDER[1]
    plan = json.loads(PL.out_path(arm).read_text())
    u = copy.deepcopy(plan["units"][0])
    kept = FN.schedule(arm)["kept_layers"]
    base = _teacher(16, seed=5)
    base.save_pretrained(tmp_path)
    w_sha = hashlib.sha256((tmp_path / "model.safetensors").read_bytes()).hexdigest()
    cfg = RD.recurrent_config_from(json.loads((tmp_path / "config.json").read_text()), FN.schedule(arm)["layer_to_block"])
    text = json.dumps(cfg, indent=2, sort_keys=True) + "\n"
    u["config"]["student_path"] = str(tmp_path)
    u["config"]["lineage"]["initialization"]["model_safetensors_sha256"] = w_sha
    u["initialization"]["recurrent_config"] = {**u["initialization"]["recurrent_config"], "text": text,
                                               "sha256": hashlib.sha256(text.encode()).hexdigest()}
    got = TDR.stage_init(u, {})
    assert got["from"].startswith("already staged")
    assert hashlib.sha256((tmp_path / "model.safetensors").read_bytes()).hexdigest() == w_sha
    m = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float64).eval()
    assert type(m).__name__ == "RecurrentDepthForCausalLM"
    assert m.config.layer_to_block == plan["units"][0]["initialization"]["execution"]["layer_to_block"]
    for j in range(16):
        assert torch.equal(m.model.layers[j].mlp.up_proj.weight, base.model.layers[j].mlp.up_proj.weight)
    #: the real plan's config text is the committed file, and the record's identity is weights + that file
    rc = plan["units"][0]["initialization"]["recurrent_config"]
    assert rc["text"] == (REPO / FN.rel(FN.recurrent_config_path(arm))).read_text()
    assert hashlib.sha256(rc["text"].encode()).hexdigest() == rc["sha256"]
    assert plan["init_record"]["artifact_digest"] == SCH.execution_digest(
        plan["init_record"]["model_safetensors_sha256"], rc["sha256"])
    with torch.no_grad():
        x = _ids(t=7)
        assert torch.equal(m(x, use_cache=False).logits, _unrolled_copies(m)(x, use_cache=False).logits)


# ---- the two arms and the original arms are never crossed ---------------------------------------------------------

def test_the_two_arms_identities_resumes_and_evaluations_are_their_own():
    c = L.kind_conditions(FN.KIND)
    assert c["pair_arms"] == ",".join(FN.ORDER)
    plans = {a: c[f"pair:{a}:plan"] for a in FN.ORDER}
    inits = {a: c[f"pair:{a}:init_record_sha256"] for a in FN.ORDER}
    assert len(set(plans.values())) == 2 and len(set(inits.values())) == 2
    docs = {a: json.loads((REPO / plans[a]).read_text()) for a in FN.ORDER}
    units = {a: docs[a]["units"][0]["unit"] for a in FN.ORDER}
    assert units == {a: f"{a}-s20260726" for a in FN.ORDER}
    digests = {docs[a]["init_record"]["artifact_digest"] for a in FN.ORDER} | {
        FN.imported(FN.PIN[a]["init"])["checkpoint"]["artifact_digest"] for a in FN.ORDER}
    assert len(digests) == 4                                    #: two new identities, two original ones
    assert len({docs[a]["engine_validation"]["record"] for a in FN.ORDER}) == 2
    assert all(docs[a]["engine_validation"]["mode"] == "run" for a in FN.ORDER)
    assert len({S.finals_record(L.VARIANT, FN.KIND, a) for a in FN.ORDER}) == 2
    assert {docs[a]["units"][0]["config"]["out_dir"] for a in FN.ORDER} == {
        f"/workspace/depth_recurrence/units/{units[a]}/train" for a in FN.ORDER}
    #: the original arms keep their own plans, finals and units
    for a in FN.ORDER:
        o = FN.ARMS[a]["original_arm"]
        assert S.finals_record(L.VARIANT, "v3_mse_fl_train", o) != S.finals_record(L.VARIANT, FN.KIND, a)
        assert PL.out_path(o) != PL.out_path(a)


@pytest.mark.parametrize("arm", FN.ORDER)
def test_the_original_arm_s_engine_pass_does_not_cover_the_new_mapping(arm):
    """The FL session's sealed PASS stands for its own plan and is refused for this arm's, even when its arm, unit and
    init-record fields are rewritten to this arm's: the executed schedule's identity is another."""
    from stages.depth_recurrence import engine_check as EC
    o = FN.ARMS[arm]["original_arm"]
    rec = json.loads((REPO / FN.FL_RUN / f"evidence/{o}/engine_check/engine_check.json").read_text())
    assert not EC.record_problems(rec, json.loads(PL.out_path(o).read_text()))
    new = json.loads(PL.out_path(arm).read_text())
    assert EC.record_problems(rec, new)
    forged = copy.deepcopy(rec)
    forged["source"].update(arm=arm, unit=new["unit_order"][0], init_record_sha256=FN.sha256_file(
        REPO / new["init_record"]["path"]))
    bad = EC.record_problems(forged, new)
    assert bad and any("execution_digest" in b or "layer_to_block" in b or "config" in b for b in bad)


# ---- storage and funding: see the revision's tests at the end of this file ---------------------------------------

def test_the_pair_kind_registers_its_container_disk_and_prices_at_it():
    spec = L.launch_spec(FN.KIND)
    assert spec.disk_gb == FN.CONTAINER_DISK_GB == 200
    assert L.launch_spec(FN.KIND, arm=FN.ORDER[0]).disk_gb == 150             #: one arm alone
    assert L.launch_spec("v3_mse_fl_train").disk_gb == 300                     #: the FL pair as it was
    cd = FN.container_disk()
    assert cd["derived_peak_gb"] < cd["proposed_gb"]


def test_the_cli_runs_as_the_package_module():
    """The script delegates to the package module (an identity computed by a reader names the module as the pod's
    driver does) and its check passes as the session would run it."""
    old = sys.argv
    sys.argv = ["fl_next.py", "check"]
    try:
        with pytest.raises(SystemExit) as e:
            runpy.run_path(str(REPO / "scripts/stages/stage-1/depth_recurrence/fl_next.py"), run_name="__main__")
    finally:
        sys.argv = old
    assert e.value.code == 0


# =================================================================================================================
# The revision (maintainer brief 2026-12-19): the FL finals' relocation, pins that hold through it, the quote by
# phase, funding after the closeout and a top-up, the pre-issue checks and the command templates. Every write goes
# to a temporary copy of the records.
# =================================================================================================================

import shutil  # noqa: E402
import types  # noqa: E402

GI = 2 ** 30
#: the records the round's checks read, copied once per module (no weight, nothing outside the repository)
COPY = ("configs", "logs/stages/stage-1/depth_recurrence", "logs/stages/stage-1/depth_margin_selection",
        "logs/maintenance/storage", "logs/maintenance/inventories/checkpoint_tombstones.json",
        "logs/stages/stage-1/single_operator_budget/plans/training_plan_depth_only.json",
        "logs/stages/stage-1/depth_merge/runs/dmr1_merge_build_20261127_083526/evidence/depth_merge/records/alignments/"
        "1-2.json")


@pytest.fixture(scope="module")
def tree_src(tmp_path_factory):
    base = tmp_path_factory.mktemp("records")
    for c in COPY:
        src, dst = REPO / c, base / c
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst) if src.is_dir() else shutil.copy2(src, dst)
    return base


@pytest.fixture
def tree(tree_src, tmp_path):
    t = tmp_path / "t"
    shutil.copytree(tree_src, t)
    return t


def _pinned_bytes(rel_path: str, sha: str) -> bytes:
    """The bytes a round design pinned, from the repository's history (the record moves on once the real relocation
    runs; its pinned bytes stay in git)."""
    import subprocess
    commits = subprocess.run(["git", "log", "--format=%H", "--", rel_path], cwd=REPO, capture_output=True,
                             text=True).stdout.split()
    for c in commits:
        blob = subprocess.run(["git", "show", f"{c}:{rel_path}"], cwd=REPO, capture_output=True).stdout
        if hashlib.sha256(blob).hexdigest() == sha:
            return blob
    raise AssertionError(f"no commit holds the pinned bytes of {rel_path}")


def _as_before_the_relocation(tree: Path) -> None:
    """The copy as it stood before the FL finals were relocated: every retention record the round pins at its pinned
    bytes, and no relocation record of this round. The real one, run 2026-12-19, is in the copy otherwise, and it
    holds both finals' steps."""
    for name in FN.RETENTION_IMPORTS:
        pin = FN.round_design(tree)["imports"][name]
        (tree / pin["path"]).write_bytes(_pinned_bytes(pin["path"], pin["sha256"]))
    (tree / FN.rel(FN.RELOCATION_RECORD)).unlink(missing_ok=True)


def _relocate(tree: Path, arm: str, monkeypatch, *, retire: bool = True) -> dict:
    """The real relocation tool's --fetch and --retire on ``tree``: only the network, the bytes and the account are
    stand-ins (the relay read, the download, the read-back, the local re-hash, the relay removal, no pod)."""
    from maintenance.consolidation import relocate_dms_option_a as RL
    from shared import study_engineering as SE
    from stages.teacher_parent_initialization import relay as R
    _as_before_the_relocation(tree)
    monkeypatch.setattr(RL, "REPO", tree)
    monkeypatch.setattr(RL, "TOMBSTONES", tree / "logs/maintenance/inventories/checkpoint_tombstones.json")
    o = FN.relocation_object(arm, tree)
    o.update(store=str(tree / "store"), fetch_problems=lambda: [], retire_problems=lambda: [])
    files = FN.sealed_final(arm, tree)["files_sha256"]
    gone = {"v": False}
    monkeypatch.setattr(RL, "relay_check", lambda rec, fs: {"paths": len(fs), "present": 0 if gone["v"] else len(fs),
                                                            "weights_lfs_sha256_match": True, "problems": [], "utc": "t"})
    monkeypatch.setattr(R, "get", lambda rec, dest: {"stand_in": True})
    monkeypatch.setattr(RL, "readable", lambda dest, fs, o: {"files_on_disk_sha256": dict(fs), "sha256_match": True,
                                                             "probe_finite": True, "ok": True, "utc": "t"})
    monkeypatch.setattr(RL.shutil, "disk_usage", lambda p: types.SimpleNamespace(free=2 ** 50, total=2 ** 51, used=0))
    name = f"fl_next_{arm}_final"
    RL.fetch({name: o})
    if retire:
        monkeypatch.setattr(SE, "live_position", lambda *a, **k: {"account_pods": []})
        monkeypatch.setattr(SE, "sha256_file", lambda p: files[Path(p).name])

        def remove(op, payload, timeout_s=0):
            gone["v"] = True
            return {"verified_absent": True, "freed_bytes": 1, "removed_paths": [], "error": None}
        monkeypatch.setattr(R, "run_online", remove)
        RL.retire({name: o})
    return {"name": name, "object": o, "files": files,
            "record": tree / o["record"], "retention": tree / o["retention"]}


@pytest.mark.parametrize("arm", FN.FL_FINAL_ARMS)
def test_a_verified_relocation_keeps_every_pin_the_comparators_and_the_whole_check(tree, arm, monkeypatch):
    """Through the real tool: the retention record moves on (fetch, then retire) and the round's pins, the merge
    design's pin, the comparators' identity and the whole preparation check still hold; nothing else changed."""
    frozen = [str(PL.out_path(a).relative_to(REPO)) for a in FN.ORDER] + [
        "configs/stages/stage-1/depth_recurrence/fl_next_design.json",
        "configs/stages/stage-1/depth_recurrence/fl_next_training_design.json",
        "configs/stages/stage-1/depth_recurrence/ufl_merge_design.json"]
    before = FN.sha256_file(tree / FN.relocation_object(arm, tree)["retention"])
    r = _relocate(tree, arm, monkeypatch)
    assert FN.sha256_file(r["retention"]) != before                    #: the record did move on, twice
    steps = json.loads(r["record"].read_text())["objects"][r["name"]]["retention_transitions"]
    assert [s["step"] for s in steps] == ["fetch", "retire"]
    assert FN.pin_problems(tree) == []
    doc = FN.imported(next(n for n, a in FN.RETENTION_IMPORTS.items() if a == arm), tree)
    prod = doc["products"][f"{arm}-s{FN.SEED}/final"]
    assert prod["kept_on"] == "dev_box" and prod["files_sha256"] == r["files"]
    assert FN.check(tree)["ok"], FN.check(tree)["problems"]
    from stages.depth_recurrence import ufl_merge as UM
    assert UM.pin_problems(tree) == []                                 #: U-FL-Merge's design pins U-FL's record too
    assert FN.fl_finals_state(tree)[arm]["place"] == "dev box (relay copy retired)"
    for f in frozen:                                                   #: no design or plan was rewritten
        assert (tree / f).read_bytes() == (REPO / f).read_bytes(), f


def test_a_changed_identity_a_missing_chain_or_an_unverified_step_is_refused(tree, monkeypatch):
    arm = "depth_loop_ufl_mse"
    r = _relocate(tree, arm, monkeypatch, retire=False)
    name = next(n for n, a in FN.RETENTION_IMPORTS.items() if a == arm)
    from stages.depth_recurrence import ufl_merge as UM
    assert FN.pin_problems(tree) == [] and UM.pin_problems(tree) == []
    rec0, ret0 = r["record"].read_bytes(), r["retention"].read_bytes()

    # (1) the record names other weights, and a "verified" step is even recorded for that rewrite
    doc = json.loads(ret0)
    doc["products"][f"{arm}-s{FN.SEED}/final"]["files_sha256"]["model.safetensors"] = "0" * 64
    r["retention"].write_text(json.dumps(doc, indent=1) + "\n")
    log = json.loads(rec0)
    log["objects"][r["name"]]["retention_transitions"].append(
        {"step": "fetch", "path": r["object"]["retention"], "before_sha256": hashlib.sha256(ret0).hexdigest(),
         "after_sha256": FN.sha256_file(r["retention"])})
    r["record"].write_text(json.dumps(log))
    assert any(name in b and "other files" in b for b in FN.pin_problems(tree)), FN.pin_problems(tree)
    assert any("ufl_finals" in b for b in UM.pin_problems(tree))
    with pytest.raises(FN.NextError):
        FN.imported(name, tree)

    # (2) the legal rewrite, but no relocation record: no chain
    r["retention"].write_bytes(ret0)
    r["record"].unlink()
    assert any(name in b and "no verified relocation" in b for b in FN.pin_problems(tree))

    # (3) the step recorded, its read-back not verified
    log = json.loads(rec0)
    log["objects"][r["name"]]["fetched"]["readable"]["ok"] = False
    r["record"].write_text(json.dumps(log))
    assert any(name in b for b in FN.pin_problems(tree))

    # (4) an import that is not a retention record never moves on: a rewritten plan import refuses whatever is recorded
    r["record"].write_bytes(rec0)
    assert FN.pin_problems(tree) == []
    plan = tree / FN.round_design(tree)["imports"]["ufl_training_plan"]["path"]
    plan.write_text(plan.read_text() + " ")
    assert any(b.startswith("ufl_training_plan:") for b in FN.pin_problems(tree))


def test_an_unverified_removal_step_is_refused(tree, monkeypatch):
    arm = "depth_loop_rfl_mse"
    r = _relocate(tree, arm, monkeypatch)
    assert FN.pin_problems(tree) == []
    log = json.loads(r["record"].read_text())
    log["objects"][r["name"]]["removal"]["recheck"]["local_sha256_match"] = False
    r["record"].write_text(json.dumps(log))
    assert any(b.startswith("rfl_finals:") for b in FN.pin_problems(tree))


def test_the_relocation_object_is_the_sealed_manifest_and_its_gates_hold_the_merge_and_the_grant():
    from maintenance.consolidation import relocate_dms_option_a as RL
    for arm in FN.FL_FINAL_ARMS:
        o = RL.fl_next_final(arm)
        fin = FN.sealed_final(arm)
        assert o["files"] == sorted(fin["files_sha256"]) == sorted(
            ["model.safetensors", "config.json", "generation_config.json", "run_completion.json"])
        assert o["final_sha256"] == fin["files_sha256"]["model.safetensors"]
        res = FN.imported("fl_result")["units"]
        assert o["final_sha256"] in {res["RFL"]["final_sha256"], res["UFL"]["final_sha256"]}
        assert o["expected"] == {"n_parameters": 2003851776, "dtype": "F32", "num_hidden_layers": 36}
        assert o["record"] == "logs/stages/stage-1/depth_recurrence/storage/relocation_fl_next.json"
        rec, files = RL.manifest(o)                                  #: the tool's own manifest check passes
        assert files == fin["files_sha256"] and rec["prefix"] == fin["prefix"]
        bad = o["retire_problems"]()                                 #: each gate read from the records now
        from stages.depth_recurrence import launch as LL
        granted = (REPO / LL.VARIANT.grant_path(FN.KIND)).is_file()
        ms = FN.merge_state()
        merge_done = ms["closeout_complete"] and ms["final_evaluated_both_modes"]
        assert any("no maintainer grant" in b for b in bad) is (not granted)
        assert any("U-FL-Merge" in b for b in bad) is (not merge_done)
    with pytest.raises(SystemExit):
        RL.fl_next_final("depth_loop_ufl_merge_mse")


def test_a_fetch_that_would_take_the_merge_s_room_is_refused(monkeypatch):
    """The fetch gate reads the whole dev-box plan: the reserve after every LATER write, U-FL-Merge's included."""
    plan = {"fits_with_reserve": False, "lowest_free_gib": 1.2, "shortfall_gib": 0.8}
    monkeypatch.setattr(FN, "dev_box_terms", lambda dev, root=FN.REPO: plan)
    assert FN.relocation_fetch_problems("depth_loop_rfl_mse", dev={"free_bytes": 0})
    plan["fits_with_reserve"] = True
    assert FN.relocation_fetch_problems("depth_loop_rfl_mse", dev={"free_bytes": 0}) == []


# ---- the quote by phase: a write or a release that happened is in the reading, never counted again ----------------

#: U-FL's sealed final: the stand-in size of U-FL-Merge's final until its own sealed record exists
STAND = sum(int(b) for b in FN.sealed_final("depth_loop_ufl_mse")["bytes"].values())


def _ms(phase: str, *, final_on: bool = False, actual: float | None = None) -> dict:
    done = phase != "running"
    return {"run": "ufl_merge_train_x", "phase": phase, "closeout_status": "COMPLETE" if done else None,
            "closeout_complete": done, "final_evaluated_both_modes": done, "final_evaluated_problems": [],
            "final_sha256": "f" * 64 if done else None, "final_bytes": STAND if done else None,
            "final_on_dev_box": final_on, "final_relay_copy_retired": final_on, "init_on_dev_box": True,
            "init_relay_copy_retired": done, "actual_usd": actual, "actual_basis": "outcome" if done else None}


def _fs(*, rfl: bool = False, ufl: bool = False) -> dict:
    return {a: {"final_sha256": a, "bytes": 7 * GI, "on_dev_box": here, "relay_copy_retired": here,
                "place": "dev box (relay copy retired)" if here else "relay"}
            for a, here in (("depth_loop_rfl_mse", rfl), ("depth_loop_ufl_mse", ufl))}


def test_the_dev_box_plan_reads_the_same_whatever_has_already_happened(monkeypatch):
    """The same physical sequence read at each phase: the lowest free stage is the same every time (no write deducted
    twice), and every stage keeps the reserve or none does."""
    st = {"ms": _ms("running"), "fs": _fs(), "pair": None}
    monkeypatch.setattr(FN, "merge_state", lambda root=FN.REPO: st["ms"])
    monkeypatch.setattr(FN, "fl_finals_state", lambda root=FN.REPO: st["fs"])
    monkeypatch.setattr(FN, "arms_done", lambda root=FN.REPO: {a: st["pair"] for a in FN.ORDER})
    bound = int(S.evidence_bound_gib("ufl_merge_train", L.VARIANT) * GI)
    free, scr = 30 * GI, int(0.1 * GI)
    lows = [FN.dev_box_terms({"free_bytes": free, "merge_scr_bytes": scr})["lowest_free_bytes"]]
    free -= bound - scr                                             #: the evidence reached its bound at the closeout
    st["ms"] = _ms("closed_out", actual=30.0)
    lows.append(FN.dev_box_terms({"free_bytes": free, "merge_scr_bytes": bound})["lowest_free_bytes"])
    free -= STAND                                                   #: its final archived here
    st["ms"] = _ms("archived", final_on=True, actual=30.0)
    lows.append(FN.dev_box_terms({"free_bytes": free})["lowest_free_bytes"])
    for k in ("rfl", "ufl"):                                        #: each FL final relocated here
        free -= 7 * GI
        st["fs"] = _fs(rfl=True, ufl=k == "ufl")
        t = FN.dev_box_terms({"free_bytes": free})
        lows.append(t["lowest_free_bytes"])
    assert len(set(lows)) == 1, lows
    assert lows[0] == 30 * GI - (bound - scr) - STAND - 14 * GI - int(S.evidence_bound_gib(FN.KIND, L.VARIANT) * GI)
    assert [r["done"] for r in t["stages"]] == [True, True, True, True, False]
    assert t["fits_with_reserve"] == (lows[0] >= 2 * GI)


def _lp(merge: bool = True, fl: bool = True, archive: int = 0) -> dict:
    """A relay reading's recorded paths: [sha256, bytes, paths of the whole tree referencing it]."""
    lp = {}
    if merge:
        lp.update({FN.MERGE_PREFIX + "u/savepoints/step_1/trainer_state.pt": ["a", 12 * GI, 1],
                   FN.MERGE_PREFIX + "u/savepoints/step_1/model/model.safetensors": ["b", 7 * GI, 1],
                   FN.MERGE_PREFIX + "init/x/init/model.safetensors": ["c", 4 * GI, 1]})
    lp[FN.MERGE_PREFIX + "statistics/y/statistics/s.safetensors"] = ["d", 4 * 2 ** 20, 1]
    if fl:
        lp.update({FN.FL_FINAL_PREFIXES["depth_loop_rfl_mse"] + "u/final/r/model.safetensors": ["e", 7 * GI, 1],
                   FN.FL_FINAL_PREFIXES["depth_loop_ufl_mse"] + "u/final/u/model.safetensors": ["f", 7 * GI, 1],
                   #: an object another path still references: removing this path frees nothing
                   FN.FL_FINAL_PREFIXES["depth_loop_ufl_mse"] + "u/final/u/run_completion.json": ["g", 1 * GI, 2]})
    if archive:
        lp[f"{FN.TRANSFER}ufl_merge_train_20261218_114503/closeout.tgz"] = ["h", archive, 1]
    return lp


def test_the_relay_plan_reads_the_same_whatever_has_already_happened(monkeypatch):
    st = {"ms": _ms("running"), "fs": _fs()}
    monkeypatch.setattr(FN, "merge_state", lambda root=FN.REPO: st["ms"])
    monkeypatch.setattr(FN, "fl_finals_state", lambda root=FN.REPO: st["fs"])
    cap, other = 100 * GI, 30 * GI
    arch = FN.round_design_storage_archive()

    def read(lp):
        used = other + sum(b for s, b, n in {v[0]: v for v in lp.values()}.values())
        return FN.relay_terms({"used_bytes": used, "headroom_bytes": cap - used, "lfs_paths": lp, "utc": "t"})
    r0 = read(_lp())
    assert r0["still_to_happen"]["merge_releases"]["bytes"] == 23 * GI
    assert r0["still_to_happen"]["merge_closeout_archive_bytes"] == arch
    assert r0["still_to_happen"]["fl_final_releases"]["depth_loop_ufl_mse"]["bytes"] == 7 * GI   #: the shared one kept
    st["ms"] = _ms("closed_out", actual=30.0)                       #: its releases done, its archive put
    r1 = read(_lp(merge=False, archive=arch))
    assert r1["still_to_happen"]["merge_releases"]["bytes"] == 0
    assert r1["still_to_happen"]["merge_closeout_archive_bytes"] == 0
    st["fs"] = _fs(rfl=True, ufl=True)                              #: the FL finals relocated, relay copies removed
    lp2 = {p: v for p, v in _lp(merge=False, archive=arch).items() if not p.endswith("model.safetensors")
           or "depth_loop_ufl_merge" in p}
    r2 = read(lp2)
    for r in (r0, r1):
        assert r["after_merge"]["headroom_bytes"] == r0["after_merge"]["headroom_bytes"]
    assert r0["with_relocation"]["slack_gib"] == r1["with_relocation"]["slack_gib"] == r2["with_relocation"]["slack_gib"]
    assert r2["without_relocation"] == {k: r2["with_relocation"][k] for k in ("slack_gib", "fits")}
    assert r2["now"]["headroom_bytes"] - r0["now"]["headroom_bytes"] == 23 * GI - arch + 14 * GI


def test_funding_after_the_closeout_reads_the_actual_and_a_top_up_or_cap_raise_shows(monkeypatch, tmp_path):
    t = {"cap": {"all_in_usd": 72.8696}}
    g = FN.merge_grant()
    prov = {"project_cap_usd": 1465.0, "committed_usd": 1430.0, "balance_usd": 33.0, "account_pods": []}
    wd = tmp_path / "scr"
    wd.mkdir()
    (wd / "watchdog_p.jsonl").write_text(json.dumps({"accrued_usd": 8.0}) + "\n")
    monkeypatch.setattr(FN, "merge_scr", lambda: wd)
    run = FN.funding(t, _ms("running"), FN.merge_money(_ms("running")), prov)
    assert run["basis"].startswith("PLANNING")
    c = run["cases"]["merge_at_its_cap"]
    assert c["project_remaining_usd"] == round(1465.0 - g["committed_before_its_issue_usd"] - g["cap_usd"], 4)
    assert c["balance_usd"] == round(33.0 - (g["cap_usd"] - 8.0), 4)

    ms = _ms("closed_out", actual=29.5)
    m = FN.merge_money(ms)                                          #: the closeout's figure, no clock, no accrual
    assert m["actual_usd"] == 29.5 and "expected_usd" not in m and "incurred_usd_so_far" not in m
    f = FN.funding(t, ms, m, prov)
    assert f["basis"].startswith("ACTUAL") and list(f["cases"]) == ["actual"]
    assert f["cases"]["actual"]["project_remaining_usd"] == 35.0       #: the committed spend holds the actual once
    assert f["shortfall_usd"] == {"project_cap": round(73.8696 - 35.0, 2), "balance": round(73.8696 - 33.0, 2)}
    assert f["recommended"]["top_up_usd"] == 45.0 and f["recommended"]["cap_raise_usd"] == 40.0
    after = FN.funding(t, ms, m, {**prov, "balance_usd": 78.0, "project_cap_usd": 1510.0})
    assert after["shortfall_usd"] == {"project_cap": 0, "balance": 0}
    assert after["recommended"]["top_up_usd"] == after["recommended"]["cap_raise_usd"] == 0
    q = {"terms": FN.terms(), "computed_utc": "t", "container_disk": {}, "state": {}, "funding": after,
         "storage": {"relay_reading": {}}}
    assert FN.proposal(q)["project_cumulative_cap_usd"] == 1510.0      #: the proposal carries the cap as read


def test_the_merge_state_follows_its_closeout_and_archive_records(tree):
    from stages.depth_recurrence import ufl_merge as UM
    run = Path(FN.MERGE_RUN).name
    rd = tree / FN.MERGE_RUN
    #: the copy as a running session leaves it: no closeout, no sealed final, no final retention entry
    for q in (rd / "closeout", rd / "evidence"):
        shutil.rmtree(q, ignore_errors=True)
    fr = tree / UM.merge_design(tree)["storage"]["archive"]["objects"]["final"]["retention"]
    fr.unlink(missing_ok=True)
    assert FN.merge_state(tree)["phase"] == "running"
    unit = f"{UM.ARM}-s{FN.SEED}"
    fin = dict(FN.sealed_final("depth_loop_ufl_mse", tree), prefix=f"{FN.MERGE_PREFIX}{unit}/final/x")
    (rd / "evidence" / unit).mkdir(parents=True)
    (rd / "evidence" / unit / "final.json").write_text(json.dumps(fin))
    (rd / "closeout").mkdir(parents=True)
    (rd / "closeout/outcome.json").write_text(json.dumps({"status": "COMPLETE", "money": {"all_in_usd": 29.5}}))
    ms = FN.merge_state(tree)
    assert ms["phase"] == "closed_out" and ms["actual_usd"] == 29.5 and ms["final_bytes"] == sum(fin["bytes"].values())
    assert not ms["final_evaluated_both_modes"]                         #: no COMPLETE session record with evaluations
    o = UM.archive_object("final", run, tree)
    ret = tree / o["retention"]
    doc = json.loads(ret.read_text()) if ret.is_file() else {"products": {}}
    doc["products"][o["product"]] = {"kept_on": "dev_box", "readable": {"ok": True}, "files_sha256": fin["files_sha256"]}
    ret.parent.mkdir(parents=True, exist_ok=True)
    ret.write_text(json.dumps(doc))
    assert FN.merge_state(tree)["phase"] == "archived"


# ---- before an issue: each check stands alone ---------------------------------------------------------------------

def _q(ms: dict, *, pods=(), head=60 * GI, dev_fits=True) -> dict:
    """A quote as readiness reads it (the readings stand-ins): U-FL-Merge's state, the provider position with its
    unfiltered pod list, the relay's live headroom and the dev-box plan."""
    return {"computed_utc": "t", "readings": "read now", "state": {"merge": ms},
            "funding": {"live_provider": {"account_pods": [], "every_pod_on_the_account": list(pods),
                                         "expected_pods": list(pods), "fetched_utc": "t", "project_cap_usd": 1510.0,
                                         "project_remaining_usd": 120.0, "balance_usd": 120.0,
                                         "committed_usd": 1390.0}},
            "storage": {"relay": {"now": {"headroom_bytes": head}},
                        "dev_box": {"fits_with_reserve": dev_fits, "lowest_free_gib": 2.5 if dev_fits else 1.6}}}


def test_no_pod_does_not_stand_in_for_a_complete_merge_nor_a_launcher_gate_for_the_dev_box_plan(monkeypatch):
    """Each check alone (the relay basis and the attempt's money stand in here; their own tests follow)."""
    st = {"need": 59 * GI, "money": []}
    monkeypatch.setattr(FN, "relay_basis", lambda arm, resume, logs=None: {
        "need_bytes": st["need"], "need_rule": "stand-in", "held": {}, "problems": [], "basis": "stand-in"})
    monkeypatch.setattr(FN, "attempt_funding", lambda arm, req, prov: (list(st["money"]), {"hard_cap_usd": 1.0}))
    r = FN.readiness(_q(_ms("running")))
    assert not r["ok"] and r["checks"]["no_pod"]["ok"] and not r["checks"]["merge_complete"]["ok"]
    assert r["checks"]["arms_bound"]["ok"], r["checks"]["arms_bound"]
    done = _ms("archived", final_on=True, actual=29.5)
    assert FN.readiness(_q(done))["ok"]
    #: an expected pod (U-FL-Merge's, filtered out of the position's own list) still counts as a pod
    assert not FN.readiness(_q(done, pods=["p"]))["checks"]["no_pod"]["ok"]
    q = _q(done)
    del q["funding"]["live_provider"]["every_pod_on_the_account"]       #: a reading without the unfiltered list
    assert not FN.readiness(q)["checks"]["no_pod"]["ok"]
    r = FN.readiness(_q(done, head=50 * GI))                       #: a release still to happen is not room now
    assert not r["ok"] and [p.split(":")[0] for p in r["problems"]] == ["relay_room"]
    r = FN.readiness(_q(done, dev_fits=False))                     #: free now covers an evidence bound; the plan not
    assert not r["ok"] and [p.split(":")[0] for p in r["problems"]] == ["dev_box"]
    st["money"] = ["short"]
    assert [p.split(":")[0] for p in FN.readiness(_q(done))["problems"]] == ["funding"]


def test_an_arm_that_would_reuse_an_engine_pass_or_another_init_is_not_bound(monkeypatch, tmp_path):
    arm = FN.ORDER[0]
    assert FN.arm_binding(arm) == []
    p = json.loads(PL.out_path(arm).read_text())
    p["engine_validation"] = {**p["engine_validation"], "mode": "reuse"}
    p["init_record"] = {**p["init_record"], "path": "logs/stages/stage-1/depth_recurrence/inits/RFL/init_record.json"}
    alt = tmp_path / "plan.json"
    alt.write_text(json.dumps(p))
    monkeypatch.setattr(PL, "out_path", lambda a, design=None: alt)
    monkeypatch.setattr(S, "engine_validation_problems", lambda a, root=None: [])
    bad = FN.arm_binding(arm)
    assert any("engine check" in b for b in bad) and any("names init record" in b for b in bad)


def test_the_issuer_refuses_before_any_artifact_unless_ready_and_records_what_it_issued_on(monkeypatch, tmp_path,
                                                                                            capsys):
    from shared import study_engineering as SE
    argv = FN.commands(f"{FN.KIND}_20270101_000000", expected_usd=55.43, hard_cap_usd=72.86)["7_issue"]["argv"]
    argv = argv + ["--dry-run", "--out", str(tmp_path / "auth.json")]
    monkeypatch.setattr(SE, "issue", lambda *a, **k: (_ for _ in ()).throw(AssertionError("issued")))
    prop = json.loads((REPO / L.VARIANT.proposal_path(FN.KIND)).read_text())
    monkeypatch.setattr(SE, "live_position", lambda *a, **k: {
        "project_cap_usd": prop["project_cumulative_cap_usd"], "project_remaining_usd": 500.0, "balance_usd": 500.0,
        "committed_usd": 0.0, "account_pods": []})
    #: the grant as it stood before its first attempt: the real session (2026-12-19, $53.6149) now leaves $19.2547,
    #: which the issuer rightly refuses a $72.86 attempt on; this test is about the readiness hook, not the funding
    monkeypatch.setattr(SE, "envelope", lambda st, g, root=None, kind=None: {
        "ceiling_usd": float(g["ceiling_usd"]), "spent_usd": 0.0, "remaining_usd": float(g["ceiling_usd"]), "runs": []})
    monkeypatch.setitem(L.VARIANT.issue_checks, FN.KIND,
                        lambda arm, request=None: {"ok": False, "problems": ["merge_complete: running"]})
    assert L.main(argv) == 11
    assert "pre-issue checks refuse" in capsys.readouterr().out

    seen = {}
    monkeypatch.setitem(L.VARIANT.issue_checks, FN.KIND,
                        lambda arm, request=None: {"ok": True, "problems": [], "arm": arm})

    def issue(st, run_id, **k):
        seen.update(k, run_id=run_id)
        out = Path(k["out"])
        out.write_text("{}")
        return out
    monkeypatch.setattr(SE, "issue", issue)
    assert L.main(argv) == 0, capsys.readouterr().out
    assert seen["kind"] == FN.KIND and seen["hard_cap_usd"] == 72.86 and seen["dry_run"]
    assert json.loads((tmp_path / "readiness.json").read_text()) == {"ok": True, "problems": [], "arm": None}


def _runner_argv(argv: list[str]) -> list[str]:
    """What `session.main` hands the runner's parser: the launcher's own flags popped first, as it pops them."""
    rest = list(argv[1:])
    for flag in ("--kind", "--minutes", "--resume-from", "--arm"):
        rest, _ = S._pop(rest, flag)
    return rest


def test_the_launch_and_grant_templates_parse_through_the_real_entry_points(monkeypatch):
    from shared import study_engineering as SE
    c = FN.commands(f"{FN.KIND}_20270101_000000", "a" * 40, expected_usd=55.43, hard_cap_usd=72.86,
                    project_cap_usd=1510.0)
    a = SE.build_parser("x", gpu=S.GPU).parse_args(_runner_argv(c["11_launch"]["argv"]))
    assert (a.gpu_count, a.disk_gb, a.max_price, a.bundle, a.session_commit) == (
        2, 200, 2.22, "aad_autoinit_aaaaaaaa.bundle", "a" * 40)
    ctx = types.SimpleNamespace(args=a, auth=types.SimpleNamespace(
        stage_conditions={"kind": FN.KIND, "gpus": json.dumps({S.GPU: FN.PRICE_BOUND}), "gpu_count_max": "2"},
        hard_cap_usd=72.86), evidence={})
    gate = {g.__name__: g for g in S.gates(L.VARIANT, None)}["the_pair_has_one_gpu_per_arm"]
    assert gate(ctx)[0]
    spec = L.launch_spec(FN.KIND)
    pre = {g.__name__: g for g in SE.prechecks(L.VARIANT.study(), spec)}
    assert pre["the_gpu_and_price_are_the_grants"](ctx)[0], pre["the_gpu_and_price_are_the_grants"](ctx)
    assert pre["the_storage_is_the_kinds"](ctx)[0]
    one = SE.build_parser("x", gpu=S.GPU).parse_args(_runner_argv(c["11_launch"]["argv"]) + ["--gpu-count", "1"])
    assert not gate(types.SimpleNamespace(args=one, auth=ctx.auth))[0]       #: without --gpu-count 2, refused
    dry = SE.build_parser("x", gpu=S.GPU).parse_args(_runner_argv(c["10_dry_runs"]["argv"][1]))
    assert dry.dry_run and dry.authorization == "<SCRATCH>/auth.json" and dry.gpu_count == 2

    got = {}
    monkeypatch.setattr(SE, "write_grant", lambda st, **k: got.update(k) or Path("g"))
    assert L.main(c["4_grant"]["argv"]) == 0
    assert got["kind"] == FN.KIND and got["arms"] is None and got["project_cap_usd"] == 1510.0

    from maintenance.consolidation import relocate_dms_option_a as RL
    took = {}
    monkeypatch.setattr(RL, "plan", lambda objects: took.update(objects) or {})
    monkeypatch.setattr(RL, "fetch", lambda objects: (_ for _ in ()).throw(AssertionError("fetched")))
    for argv in c["2_fl_finals_dry_run"]["argv"]:
        assert RL.main(argv) == 0
    assert sorted(took) == [f"fl_next_{a}_final" for a in FN.FL_FINAL_ARMS]


# =================================================================================================================
# The resumed attempt (maintainer review 2026-12-19, second): readiness checks the attempt the issue would fund --
# its arm, cap, resume, what the kind has left and what the relay already holds -- never the first attempt again.
# =================================================================================================================

ARM_A, ARM_B = FN.ORDER
#: the review's counterexample: cap $1,510, U-FL-Merge at its expected $27.34, FL-Next's first attempt $30
CEILING = 72.8696
SPENT = 30.0
REMAINING_PROJECT = round(1510.0 - 1394.8584 - 27.34 - SPENT, 4)            #: 57.8016
POS = {"project_cap_usd": 1510.0, "project_remaining_usd": REMAINING_PROJECT, "balance_usd": REMAINING_PROJECT,
       "committed_usd": round(1510.0 - REMAINING_PROJECT, 4), "account_pods": [], "fetched_utc": "t"}
ENV = {"ceiling_usd": CEILING, "spent_usd": SPENT, "remaining_usd": round(CEILING - SPENT, 4)}
SP_FILES = {"model/model.safetensors": "1" * 64, "trainer_state.pt": "2" * 64, "resume_identity.json": "3" * 64,
            "model/config.json": "4" * 64}


def _grant() -> dict:
    """The kind's grant as the maintainer's decision would write it from the proposal (a pair kind: no --arms), the
    project cap the decision sets $1,510."""
    g = json.loads((REPO / L.VARIANT.proposal_path(FN.KIND)).read_text())
    return {**g, "status": "granted", "granted_by": "maintainer", "project_cumulative_cap_usd": 1510.0,
            "_source": "logs/stages/stage-1/depth_recurrence/budget/approvals/dmr1_v3_mse_fl_next_train_grant.json"}


def _plan(arm: str) -> dict:
    return json.loads((REPO / S.kind_plan(L.VARIANT, FN.KIND, arm)).read_text())


def _resume(tmp: Path, monkeypatch, *, arm: str = ARM_A, step: int = 4416, released: bool = True,
            record_arm: str | None = None, relay_files: dict | None = SP_FILES, relay_step: int | None = None,
            relay: list | None = None) -> str:
    """One arm's resume as `stage-resume` leaves it, and the relay as it holds that arm.

    - The archive's record goes under ``tmp`` (`attempt_budget.resume_record_path` redirected).
    - The arm's evidence has save points through ``step``.
    - The relay holds ``relay``: ``[{"step", "files", "probe"}]``, where ``probe`` is ``complete``, ``partial`` or
      ``unreadable``. By default it holds one save point at ``relay_step`` (``step`` unless given) with
      ``relay_files``; with ``relay_files`` None it holds nothing of the arm.

    Only the relay listing, its LFS hashes and its content probe are stand-ins. Any other relay operation (get, put,
    remove) fails the test unless the test allows it."""
    from stages.depth_merge import attempt_budget as AB
    from stages.single_operator_budget import launch as SL
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization import train_driver as TD
    archive = f"transfer/stage1_depth_recurrence/{FN.KIND}_20270101_000000/resume_{arm}.tgz@{'ab' * 32}"
    monkeypatch.setattr(AB, "resume_record_path", lambda logs, a: tmp / "resume" / f"resume_{a.partition('@')[2][:16]}.json")
    plan = _plan(arm)
    unit = plan["unit_order"][0]
    state = AB.resume_state(None, plan)
    state["units"][unit].update(from_step=step, evidence=True, save_points_held=[step - 1104, step])
    state.update(fresh=False, pair_release={"released": True, "unit": unit} if released else None)
    ev = tmp / "evidence" / arm
    (ev / unit).mkdir(parents=True, exist_ok=True)
    up = f"{plan['relay_prefix_root']}/{arm}/{unit}"
    #: the evidence's record as the rotation writes it (`savepoints.json`: tag, step, prefix, files, verified)
    (ev / unit / "savepoints.json").write_text(json.dumps([{
        "step": step, "tag": f"step_{step:06d}", "prefix": f"{up}/savepoints/step_{step:06d}", "verified": True,
        "files_sha256": SP_FILES}]))
    rec = AB.resume_record(state, archive=archive, run_id="r", source=str(tmp / "scr"))
    p = AB.resume_record_path(None, archive)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({**rec, "arm": record_arm or arm, "evidence_root": str(ev)}))
    up = f"{plan['relay_prefix_root']}/{arm}/{unit}"
    if relay is None:
        relay = [] if relay_files is None else [{"step": relay_step if relay_step is not None else step,
                                                 "files": relay_files, "probe": "complete"}]
    held = {f"{up}/savepoints": {"records": [
        {"present": True, "record": {"prefix": f"{up}/savepoints/step_{r['step']:06d}", "files_sha256": r["files"],
                                     "verified": True, "step": r["step"], "tag": f"step_{r['step']:06d}"}}
        for r in relay], "verified": True, "attempts": 1}}                  #: `list_records`' own shape
    monkeypatch.setattr(TD, "list_records", lambda prefix, durability=None: held.get(
        prefix, {"records": [], "verified": True, "attempts": 1}))
    lfs = {f"{up}/savepoints/step_{r['step']:06d}/{k}": v for r in relay for k, v in r["files"].items()}
    monkeypatch.setattr(SL, "_lfs_sha", lambda paths: {q: lfs.get(q) for q in paths})
    #: what the relay really holds at each prefix: the record's files unless ``actual`` says otherwise (a small file
    #: whose content differs, for one); ``probe`` partial: the files are not all there; unreadable: no answer
    on_relay = {f"{up}/savepoints/step_{r['step']:06d}": r for r in relay}

    def run_online(op, payload, timeout_s=0):
        if op != "probe":
            raise AssertionError(f"relay {op!r} called by a check")
        r = on_relay.get(payload.get("prefix"))
        if r is not None and r.get("probe") == "unreadable":
            return {"readable": False, "state": None, "files": {}, "error": "stand-in: unreadable"}
        actual = {} if r is None or r.get("probe") == "partial" else (r.get("actual") or r["files"])
        files = {k: {"present": k in actual, "matches": actual.get(k) == v} for k, v in payload["expected"].items()}
        whole = all(f["present"] and f["matches"] for f in files.values())
        return {"readable": True, "files": files,
                "state": "complete" if whole else ("absent" if not actual else "incomplete")}
    monkeypatch.setattr(R, "run_online", run_online)
    return archive


def _never_remove(monkeypatch):
    """Readiness reads; it never removes a relay object (the last valid save point least of all). Any relay operation
    but the content probe fails the test."""
    from stages.single_operator_budget import launch as SL
    from stages.teacher_parent_initialization import relay as R

    def boom(*a, **k):
        raise AssertionError("a readiness check removed a relay object")
    monkeypatch.setattr(SL, "reclaim_superseded", boom)
    inner = R.run_online

    def only_probe(op, payload, timeout_s=0):
        if op != "probe":
            raise AssertionError(f"a readiness check called relay {op!r}")
        return inner(op, payload, timeout_s=timeout_s)
    monkeypatch.setattr(R, "run_online", only_probe)


def test_the_review_s_counterexample_a_resumed_arm_is_funded_by_what_the_kind_has_left(tmp_path, monkeypatch):
    """$1,510 cap, U-FL-Merge at its expected cost, a first attempt that spent $30: the kind has $42.8696 left and the
    project $57.8016. One arm's resume at its own cap ($36.01) plus the $1 reserve fits. The old rule asked
    $73.8696 and refused; the pair at its full cap is still refused."""
    archive = _resume(tmp_path, monkeypatch)
    req = {"hard_cap_usd": 36.01, "resume": archive, "grant": _grant(), "envelope": ENV, "position": POS}
    bad, f = FN.attempt_funding(ARM_A, req, POS)
    assert bad == [], bad
    assert (f["per_session_cap_usd"], f["need_usd"], f["envelope_remaining_usd"]) == (36.0138, 37.01, 42.8696)
    assert f["driver_minutes"] > 0
    old_need = 72.8696 + 1.0                                         #: the first quote's need, as the old rule read it
    assert old_need > REMAINING_PROJECT and f["need_usd"] <= REMAINING_PROJECT
    # the pair at its full cap is not what is left
    bad, _ = FN.attempt_funding(None, {**req, "hard_cap_usd": 72.86, "resume": None}, POS)
    assert any("exceeds" in b for b in bad)
    # the ceiling is never bypassed: a cap above what the kind has left, or above the arm's own cap, refuses
    bad, _ = FN.attempt_funding(ARM_A, {**req, "envelope": {**ENV, "spent_usd": 40.0, "remaining_usd": 32.8696}}, POS)
    assert any("ceiling leaves" in b for b in bad)
    bad, _ = FN.attempt_funding(ARM_A, {**req, "hard_cap_usd": 40.0}, POS)
    assert any("per-session cap" in b for b in bad)
    # too little money: the project's remainder or the balance below cap + reserve
    poor = {**POS, "project_remaining_usd": 30.0, "balance_usd": 30.0}
    bad, _ = FN.attempt_funding(ARM_A, {**req, "position": poor}, poor)
    assert any("project cap leaves" in b for b in bad) and any("balance" in b for b in bad)


def test_a_resumed_arm_asks_the_relay_only_for_its_remaining_rotation(tmp_path, monkeypatch):
    _never_remove(monkeypatch)
    archive = _resume(tmp_path, monkeypatch, step=4416)
    rb = FN.relay_basis(ARM_A, archive)
    assert rb["problems"] == [] and rb["held"][ARM_A][_plan(ARM_A)["unit_order"][0]]["save_points"] == [4416]
    fresh = S.training_relay_need(ARM_A, _plan(ARM_A), {}, S.checkpoint_bytes(arm=ARM_A))
    assert rb["need_bytes"] < int(fresh["need_bytes"])                 #: the held save point is not asked again
    want = S.training_relay_need(ARM_A, _plan(ARM_A), {_plan(ARM_A)["unit_order"][0]: {
        "save_points": [4416], "final": False, "not_reusable": []}}, S.checkpoint_bytes(arm=ARM_A))
    assert rb["need_bytes"] == int(want["need_bytes"])                   #: the launch gate's own computation


def test_a_resume_without_a_legal_basis_or_with_another_identity_is_refused(tmp_path, monkeypatch):
    _never_remove(monkeypatch)
    a = _resume(tmp_path / "none", monkeypatch, relay_files=None)       #: the relay holds nothing of the arm
    assert any("no legal resume basis" in b for b in FN.relay_basis(ARM_A, a)["problems"])
    a = _resume(tmp_path / "other", monkeypatch, relay_files={**SP_FILES, "resume_identity.json": "9" * 64})
    #: the evidence's record does not match what the relay holds: the restore stops, so does the check
    assert any("restore would stop" in b for b in FN.relay_basis(ARM_A, a)["problems"])
    a = _resume(tmp_path / "older", monkeypatch, relay_step=3312)       #: only an older save point is held
    assert any("would take step 3312, before the evidence's step 4416" in b
               for b in FN.relay_basis(ARM_A, a)["problems"])
    a = _resume(tmp_path / "unreleased", monkeypatch, released=False)   #: the pair never released the arm
    assert any("no release" in b for b in FN.relay_basis(ARM_A, a)["problems"])
    a = _resume(tmp_path / "theirs", monkeypatch, record_arm=ARM_B)     #: the other arm's evidence
    assert any(f"{ARM_B}'s evidence" in b for b in FN.relay_basis(ARM_A, a)["problems"])
    missing = a.rsplit("@", 1)[0] + "@" + "cd" * 32                        #: an archive no stage-resume recorded
    assert any("no resume record" in b for b in FN.relay_basis(ARM_A, missing)["problems"])
    assert FN.relay_basis(ARM_A, None)["problems"]                       #: an arm alone never starts fresh


def test_one_arm_done_does_not_close_the_pair_and_the_next_session_keeps_its_evidence_room(tree, monkeypatch):
    """First attempt: both arms unfinished. A resume finishes arm A. Arm B's resume is still to come: its evidence
    is reserved, and the dev box keeps 2 GiB after it."""
    def closeout(run, doc):
        d = tree / FN.rel(FN.LOGS) / "runs" / run / "closeout"
        d.mkdir(parents=True)
        (d / "session_completion.json").write_text(json.dumps({"kind": FN.KIND, **doc}))
    for run in (tree / FN.rel(FN.LOGS) / "runs").glob(f"{FN.KIND}_*"):   #: the real pair session (2026-12-19)
        shutil.rmtree(run)                                                #: finished both arms; start before it
    closeout(f"{FN.KIND}_20270101_000000", {"arm": None, "status": "INCOMPLETE", "unfinished": {ARM_A: 1, ARM_B: 1},
                                             "arms": {ARM_A: {"status": "INCOMPLETE"}, ARM_B: {"status": "INCOMPLETE"}}})
    assert FN.arms_done(tree) == {ARM_A: None, ARM_B: None}
    closeout(f"{FN.KIND}_20270102_000000", {"arm": ARM_A, "status": "COMPLETE", "unfinished": {}})
    assert FN.arms_done(tree) == {ARM_A: f"{FN.KIND}_20270102_000000", ARM_B: None}
    monkeypatch.setattr(FN, "merge_state", lambda root=FN.REPO: _ms("archived", final_on=True, actual=27.34))
    monkeypatch.setattr(FN, "fl_finals_state", lambda root=FN.REPO: _fs(rfl=True, ufl=True))
    bound = int(S.evidence_bound_gib(FN.KIND, L.VARIANT) * GI)
    free = bound + 2 * GI + GI // 4
    t = FN.dev_box_terms({"free_bytes": free}, tree)
    row = t["stages"][-1]
    assert row["writes_bytes"] == bound and ARM_B in row["what"]       #: B's session: its evidence still to come
    assert t["lowest_free_bytes"] == free - bound >= 2 * GI and t["fits_with_reserve"]
    assert not FN.dev_box_terms({"free_bytes": bound + 2 * GI - 1}, tree)["fits_with_reserve"]
    closeout(f"{FN.KIND}_20270103_000000", {"arm": ARM_B, "status": "COMPLETE", "unfinished": {}})
    assert FN.dev_box_terms({"free_bytes": free}, tree)["stages"][-1]["writes_bytes"] == 0


def _issue_world(tmp: Path, monkeypatch, *, head: float = 45.0, pos: dict = POS, env: dict = ENV, **kw) -> str:
    """The real `issue` entry with stand-ins only for what reads the network or the account: the grant (the
    maintainer's, $1,510), the envelope, the position, the live quote's readings, the relay listing, the artifact's
    write. Returns the resume archive (arm A)."""
    from shared import study_engineering as SE
    archive = _resume(tmp, monkeypatch, **kw)
    g = _grant()
    monkeypatch.setattr(S, "kind_grant", lambda v, kind, dry_run=False, arm=None: dict(g))
    monkeypatch.setattr(SE, "envelope", lambda *a, **k: dict(env))
    monkeypatch.setattr(SE, "live_position", lambda *a, **k: dict(pos))
    q = _q(_ms("archived", final_on=True, actual=27.34), head=int(head * GI))
    monkeypatch.setattr(FN, "quote", lambda live=False, root=FN.REPO: q)
    _never_remove(monkeypatch)
    return archive


def _issue(argv: list[str], tmp: Path, monkeypatch) -> tuple[int, dict]:
    from shared import study_engineering as SE
    seen = {}

    def issue(st, run_id, **k):
        seen.update(k, run_id=run_id)
        out = Path(k["out"])
        out.write_text("{}")
        return out
    monkeypatch.setattr(SE, "issue", issue)
    rc = L.main(argv + ["--dry-run", "--out", str(tmp / "auth.json")])
    return rc, seen


def test_the_real_issue_entry_funds_a_legal_resume_and_records_its_readiness(tmp_path, monkeypatch, capsys):
    archive = _issue_world(tmp_path, monkeypatch)
    c = FN.commands(f"{FN.KIND}_20270102_000000", expected_usd="20.00", hard_cap_usd="36.01", arm=ARM_A,
                    archive=archive)["resume_one_arm"]
    argv = c["argv"][1]                                               #: the template, through the real entry
    rc, seen = _issue(argv, tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert rc == 0, out
    ready = json.loads((tmp_path / "readiness.json").read_text())
    assert ready["ok"] and ready["arm"] == ARM_A, ready["problems"]
    assert ready["attempt"]["hard_cap_usd"] == 36.01 and ready["attempt"]["need_usd"] == 37.01
    assert ready["attempt"]["resume"] == archive and ready["checks"]["resume_basis"]["ok"]
    assert seen["hard_cap_usd"] == 36.01 and seen["conditions"]["resume_from"] == archive
    assert seen["conditions"].get("arm") == ARM_A


@pytest.mark.parametrize("case", ["budget", "resume", "relay"])
def test_the_real_issue_entry_refuses_short_money_a_bad_resume_or_no_room(tmp_path, monkeypatch, capsys, case):
    poor = {**POS, "project_remaining_usd": 30.0, "balance_usd": 30.0}
    archive = _issue_world(tmp_path, monkeypatch, pos=poor if case == "budget" else POS,
                           head=1.0 if case == "relay" else 45.0,
                           relay_files={**SP_FILES, "resume_identity.json": "9" * 64} if case == "resume" else SP_FILES)
    argv = ["issue", "--kind", FN.KIND, "--arm", ARM_A, "--resume-from", archive, "--run-id",
            f"{FN.KIND}_20270102_000000", "--expected-usd", "20.00", "--hard-cap-usd", "36.01"]
    rc, seen = _issue(argv, tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert rc == 11 and not seen and "pre-issue checks refuse" in out, out
    assert {"budget": "funding:", "resume": "resume_basis:", "relay": "relay_room:"}[case] in out


def test_the_real_issue_entry_keeps_every_check_of_the_first_pair_attempt(tmp_path, monkeypatch, capsys):
    """The first attempt: both arms, nothing on the relay, nothing spent. It passes at the pair's cap with enough
    room and money, and refuses with too little of either."""
    fresh_env = {"ceiling_usd": CEILING, "spent_usd": 0.0, "remaining_usd": CEILING}
    rich = {**POS, "project_remaining_usd": 90.0, "balance_usd": 90.0}
    _issue_world(tmp_path, monkeypatch, pos=rich, env=fresh_env, head=62.0, relay_files=None)
    argv = ["issue", "--kind", FN.KIND, "--run-id", f"{FN.KIND}_20270101_000000", "--expected-usd", "55.43",
            "--hard-cap-usd", "72.86"]
    rc, seen = _issue(argv, tmp_path, monkeypatch)
    assert rc == 0, capsys.readouterr().out
    ready = json.loads((tmp_path / "readiness.json").read_text())
    assert ready["ok"] and ready["arm"] is None and ready["attempt"]["need_usd"] == 73.86
    assert ready["attempt"]["relay"]["need_bytes"] == int(FN.pair_need()["need_bytes"])
    for pos, head, why in ((rich, 50.0, "relay_room:"), ({**rich, "project_remaining_usd": 60.0}, 62.0, "funding:")):
        monkeypatch.setattr(FN, "quote", lambda live=False, root=FN.REPO, h=head: _q(
            _ms("archived", final_on=True, actual=27.34), head=int(h * GI)))
        from shared import study_engineering as SE
        monkeypatch.setattr(SE, "live_position", lambda *a, p=pos, **k: dict(p))
        (tmp_path / "readiness.json").unlink(missing_ok=True)
        rc, seen = _issue(argv, tmp_path, monkeypatch)
        out = capsys.readouterr().out
        assert rc == 11 and why in out, out


def test_the_readiness_cli_takes_the_attempt_s_arm_resume_and_cap(tmp_path, monkeypatch, capsys):
    archive = _issue_world(tmp_path, monkeypatch)
    from shared import study_engineering as SE
    monkeypatch.setattr(FN, "quote", lambda live=False, root=FN.REPO: {
        **_q(_ms("archived", final_on=True, actual=27.34), head=45 * GI),
        "funding": {"live_provider": {**POS, "every_pod_on_the_account": [], "expected_pods": []}}})
    monkeypatch.setattr(SE, "envelope", lambda *a, **k: dict(ENV))
    argv = FN.commands(hard_cap_usd="36.01", arm=ARM_A, archive=archive)["resume_one_arm"]["readiness"]["argv"]
    argv = [x for x in argv if x not in ("--live", "--write")]        #: the recorded readings; nothing written
    assert FN.main(argv) == 0, capsys.readouterr().out
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert FN.main([x if x != "36.01" else "40.00" for x in argv]) == 1    #: above the arm's own cap


# ---- a relay newer than the archived evidence (maintainer review 2026-12-19, third): the rotation the lost pod never
# ---- handed to the dev box; the pod's restore takes the newer legal save point, and so must the check -------------

SP_5520 = {**SP_FILES, "model/model.safetensors": "5" * 64, "trainer_state.pt": "6" * 64}   #: same resume identity


def _restore_as_the_pod_would(tmp: Path, monkeypatch, arm: str = ARM_A) -> dict:
    """The pod's own restore (`train_driver.restore_savepoint`) on the same relay stand-ins, its download stood in
    (verified), into ``tmp``: the save point a takeover really resumes from."""
    from stages.teacher_parent_initialization import relay as R
    from stages.teacher_parent_initialization import train_driver as TD
    plan = _plan(arm)
    unit = plan["unit_order"][0]
    probe = R.run_online

    def get_or_probe(op, payload, timeout_s=0):
        if op != "get":
            return probe(op, payload, timeout_s=timeout_s)
        Path(payload["dest"]).mkdir(parents=True, exist_ok=True)      #: the download stood in: verified, its place made
        return {"verified": True, "from": "relay"}
    monkeypatch.setattr(R, "run_online", get_or_probe)
    ev_unit = tmp / "pod_evidence" / unit
    ev_unit.mkdir(parents=True)
    shutil.copyfile(tmp / "evidence" / arm / unit / "savepoints.json", ev_unit / "savepoints.json")
    try:
        return TD.restore_savepoint(ev_unit, tmp / "pod_out", prefix=f"{plan['relay_prefix_root']}/{arm}/{unit}",
                                    d=TD.durability(plan))
    finally:
        monkeypatch.setattr(R, "run_online", probe)


def test_a_newer_legal_save_point_on_the_relay_is_the_resume_basis_the_pod_restores(tmp_path, monkeypatch):
    """The review's case: the archive's evidence ends at 4,416; the relay holds a complete, legal 5,520 of the same
    resume identity, and 4,416 is gone by the normal rotation. The check accepts it, asks the relay only for the
    rotation after 5,520, removes nothing and adopts nothing; the pod's restore takes the same 5,520."""
    _never_remove(monkeypatch)
    a = _resume(tmp_path, monkeypatch, relay=[{"step": 5520, "files": SP_5520, "probe": "complete"}])
    rb = FN.relay_basis(ARM_A, a)
    unit = _plan(ARM_A)["unit_order"][0]
    assert rb["problems"] == [] and rb["held"][ARM_A][unit]["save_points"] == [5520]
    want = S.training_relay_need(ARM_A, _plan(ARM_A), {unit: {"save_points": [5520], "final": False,
                                                              "not_reusable": []}}, S.checkpoint_bytes(arm=ARM_A))
    assert rb["need_bytes"] == int(want["need_bytes"])
    ev = json.loads((tmp_path / "evidence" / ARM_A / unit / "savepoints.json").read_text())
    assert [r["step"] for r in ev] == [4416]                          #: nothing adopted into the evidence by a check
    got = _restore_as_the_pod_would(tmp_path, monkeypatch)
    assert got["step"] == 5520 and got["resume_identity_sha256"] == SP_FILES["resume_identity.json"]
    # an incomplete later save point is passed over for the evidence's own complete one, as the restore does
    a = _resume(tmp_path / "b", monkeypatch, relay=[{"step": 4416, "files": SP_FILES, "probe": "complete"},
                                                    {"step": 5520, "files": SP_5520, "probe": "partial"}])
    assert FN.relay_basis(ARM_A, a)["problems"] == []
    assert _restore_as_the_pod_would(tmp_path / "b", monkeypatch)["step"] == 4416


@pytest.mark.parametrize("case", ["identity", "partial", "unreadable", "unplanned", "lfs"])
def test_a_newer_save_point_that_is_not_the_same_run_or_not_whole_is_refused(tmp_path, monkeypatch, case):
    _never_remove(monkeypatch)
    relay = {"identity": [{"step": 5520, "files": {**SP_5520, "resume_identity.json": "9" * 64}}],
             "partial": [{"step": 5520, "files": SP_5520, "probe": "partial"}],
             "unreadable": [{"step": 5520, "files": SP_5520, "probe": "unreadable"}],
             "unplanned": [{"step": 5000, "files": SP_5520}],
             "lfs": [{"step": 5520, "files": SP_5520}]}[case]
    a = _resume(tmp_path, monkeypatch, relay=relay)
    if case == "lfs":                                                 #: the relay's object is not the record's bytes
        from stages.single_operator_budget import launch as SL
        monkeypatch.setattr(SL, "_lfs_sha", lambda paths: {q: "0" * 64 for q in paths})
    bad = FN.relay_basis(ARM_A, a)["problems"]
    why = {"identity": "another resume identity", "partial": "restore would stop (CheckpointIncomplete",
           "unreadable": "restore would stop (ListingUnreadable", "unplanned": "not one of this unit's planned save "
           "points", "lfs": "LFS sha256 differs"}[case]
    assert any(why in b for b in bad), bad


def test_the_real_issue_entry_issues_a_resume_from_a_newer_legal_save_point(tmp_path, monkeypatch, capsys):
    archive = _issue_world(tmp_path, monkeypatch, relay=[{"step": 5520, "files": SP_5520, "probe": "complete"}])
    argv = FN.commands(f"{FN.KIND}_20270102_000000", expected_usd="20.00", hard_cap_usd="36.01", arm=ARM_A,
                       archive=archive)["resume_one_arm"]["argv"][1]
    rc, seen = _issue(argv, tmp_path, monkeypatch)
    assert rc == 0, capsys.readouterr().out
    ready = json.loads((tmp_path / "readiness.json").read_text())
    assert ready["ok"] and ready["checks"]["resume_basis"]["ok"] and ready["attempt"]["hard_cap_usd"] == 36.01
    unit = _plan(ARM_A)["unit_order"][0]
    assert ready["attempt"]["relay"]["held"][ARM_A][unit]["save_points"] == [5520]
    # the same entry refuses the newer save point of another resume identity
    (tmp_path / "readiness.json").unlink()
    archive = _issue_world(tmp_path / "x", monkeypatch, relay=[
        {"step": 5520, "files": {**SP_5520, "resume_identity.json": "9" * 64}, "probe": "complete"}])
    argv = FN.commands(f"{FN.KIND}_20270102_000000", expected_usd="20.00", hard_cap_usd="36.01", arm=ARM_A,
                       archive=archive)["resume_one_arm"]["argv"][1]
    rc, seen = _issue(argv, tmp_path, monkeypatch)
    out = capsys.readouterr().out
    assert rc == 11 and not seen and "resume_basis:" in out and "another resume identity" in out, out


# ---- the check and the restore agree (maintainer review 2026-12-19, fourth): capacity from what a restore can really
# ---- take, and never a check that passes while the pod would restore something else -------------------------------

SP_8832 = {**SP_FILES, "model/model.safetensors": "7" * 64, "trainer_state.pt": "8" * 64}


def _launcher_need(monkeypatch, arm: str) -> int:
    """The launch gate's own capacity check (`session.relay_room`) on the same relay stand-ins: the need it asks of
    the relay. Its dev-box reclaim and the relay's answer are stood in; nothing is removed."""
    from aadistill.runtime import hub_capacity as HC
    from stages.single_operator_budget import launch as SL
    asked = {}
    monkeypatch.setattr(SL, "reclaim_superseded", lambda *a, **k: {"stand_in": "nothing removed"})

    def accept(repo, chunks, tok):
        asked["chunks"] = chunks
        return types.SimpleNamespace(accepted=True, __str__=lambda self: "accepted")
    monkeypatch.setattr(HC, "would_accept", accept)
    ev = {}
    ok, why = S.relay_room(L.VARIANT, FN.KIND, arm, ev)
    assert ok, why
    return int(ev["relay_need"]["need_bytes"])


def test_a_save_point_whose_small_file_is_wrong_advances_nothing_in_the_check_or_the_launch_gate(tmp_path, monkeypatch):
    """The review's first case: the evidence through 7,728; the relay holds a legal 7,728 and an 8,832 whose weights
    and optimizer LFS objects are right and every path present, but one small file's content differs. The restore
    takes 7,728, and both the pre-issue check and the launch gate ask the relay for the rotation from 7,728, not the
    8.47 GiB the 8,832 state would give."""
    _never_remove(monkeypatch)
    a = _resume(tmp_path, monkeypatch, step=7728, relay=[
        {"step": 7728, "files": SP_FILES},
        {"step": 8832, "files": SP_8832, "actual": {**SP_8832, "model/config.json": "f" * 64}}])
    unit = _plan(ARM_A)["unit_order"][0]
    rb = FN.relay_basis(ARM_A, a)
    assert rb["problems"] == [] and rb["held"][ARM_A][unit]["save_points"] == [7728]
    assert rb["held"][ARM_A][unit]["not_reusable"] == 1                    #: 8,832 stays in the live use, uncounted
    sizes = S.checkpoint_bytes(arm=ARM_A)

    def need(held):
        return int(S.training_relay_need(ARM_A, _plan(ARM_A), {unit: {"save_points": held, "final": False,
                                                                     "not_reusable": []}}, sizes)["need_bytes"])
    assert rb["need_bytes"] == need([7728]) and round(need([7728]) / GI, 2) == 20.5
    assert round(need([7728, 8832]) / GI, 2) == 8.47                     #: what counting the bad 8,832 would ask
    assert _launcher_need(monkeypatch, ARM_A) == need([7728])              #: the launch gate reads it the same way
    assert _restore_as_the_pod_would(tmp_path, monkeypatch)["step"] == 7728
    ev = json.loads((tmp_path / "evidence" / ARM_A / unit / "savepoints.json").read_text())
    assert [r["step"] for r in ev] == [7728]                               #: the check adopted nothing


def test_a_check_never_passes_while_the_restore_would_take_an_illegal_newer_save_point(tmp_path, monkeypatch):
    """The review's second case: the evidence through 4,416; the relay holds a legal 4,416 and a complete 5,000 that is
    not a planned step. The restore would take 5,000, so the check refuses: it never assumes the pod falls back."""
    _never_remove(monkeypatch)
    a = _resume(tmp_path, monkeypatch, relay=[{"step": 4416, "files": SP_FILES}, {"step": 5000, "files": SP_5520}])
    bad = FN.relay_basis(ARM_A, a)["problems"]
    assert any("would take step 5000" in b and "not one of this unit's planned save points" in b for b in bad), bad
    assert _restore_as_the_pod_would(tmp_path, monkeypatch)["step"] == 5000      #: what the pod really would do
    # and the case that stays legal: the evidence's 4,416 and a legal 5,520 of the same run
    a = _resume(tmp_path / "ok", monkeypatch, relay=[{"step": 4416, "files": SP_FILES}, {"step": 5520, "files": SP_5520}])
    assert FN.relay_basis(ARM_A, a)["problems"] == []
    assert _restore_as_the_pod_would(tmp_path / "ok", monkeypatch)["step"] == 5520


@pytest.mark.parametrize("relay,expect_ok", [
    ([{"step": 7728, "files": SP_FILES}, {"step": 8832, "files": SP_8832, "actual": {**SP_8832, "model/config.json":
                                                                                         "f" * 64}}], True),
    ([{"step": 4416, "files": SP_FILES}, {"step": 5000, "files": SP_5520}], False),
    ([{"step": 5520, "files": SP_5520}], True)])
def test_whenever_the_check_passes_it_accepted_the_save_point_the_pod_restores(tmp_path, monkeypatch, relay, expect_ok):
    """The invariant itself, on each case: a pass means the restore's choice is legal, at or after the evidence's step
    and of the same run."""
    _never_remove(monkeypatch)
    step = relay[0]["step"] if relay[0]["step"] != 5520 else 4416
    a = _resume(tmp_path, monkeypatch, step=step, relay=relay)
    ok = FN.relay_basis(ARM_A, a)["problems"] == []
    assert ok is expect_ok
    got = _restore_as_the_pod_would(tmp_path, monkeypatch)
    if ok:
        chosen = next(r for r in relay if r["step"] == got["step"])
        assert got["step"] >= step and got["step"] % 1104 == 0
        assert chosen["files"]["resume_identity.json"] == SP_FILES["resume_identity.json"]


# ---- the formal result's readers (`fl_next_result`): the committed records, no evaluation ---------------------------

def test_the_result_reads_each_arm_beside_its_own_original():
    from stages.depth_recurrence import fl_b_result as FB
    from stages.depth_recurrence import fl_next_result as NR
    from stages.depth_recurrence import v3_mse_result as VR
    assert NR.PAIRS[:2] == (("RFLN", "RFL"), ("UFLN", "UFL"))          #: the design's two comparisons come first
    assert [c["pair"] for c in FN.read_json(FN.DESIGN)["analysis"]["comparisons"]] == [
        [f"{NR.NEW[n]}-s{FN.SEED}", f"{NR.ORIG[o]}-s{FN.SEED}"] for n, o in NR.PAIRS[:2]]
    done = FN.arms_done()
    for k, arm in NR.NEW.items():
        if done[arm] is None:                            #: before the pair's closeout no run of the kind holds a final
            with pytest.raises(FB.ResultError):
                FB.fl_unit(arm, kind=FN.KIND)
            continue
        assert FB.fl_unit(arm, kind=FN.KIND)["training_run"] == done[arm]     #: exactly the arm's completed training
    for arm in NR.ORIG.values():                         #: the originals stay their sealed FL pair session's
        assert FB.fl_unit(arm)["training_run"] == "v3_mse_fl_train_20261215_153450"
    st = NR.structure()
    for k, arm in NR.NEW.items():                        #: the same weights, another block at 20 logical layers
        assert st[k]["fill"] == "next" and len(st[k]["logical_layers_on_another_block"]) == 20
        assert st[k]["same_weights_sha256"] == FN.imported(FN.PIN[arm]["init"])["checkpoint"]["files_sha256"][
            "model.safetensors"]
    orig = VR.training(FB.fl_unit(NR.ORIG["RFL"])["evidence_dir"])
    a = NR.against_original(orig, orig)                  #: an arm against itself differs by nothing, at every node
    assert a["validation"] and all(v[x][2] == 0 for v in a["validation"] for x in NR.VAL_KEYS)
    assert a["step0"]["val_ce"][0] == a["step0"]["val_ce"][1]
