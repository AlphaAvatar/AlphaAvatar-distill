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


# ---- storage and funding arithmetic (stand-in readings) -----------------------------------------------------------

def test_the_relay_plan_counts_each_byte_once():
    G = 2 ** 30
    merge = {FN.MERGE_PREFIX + "x-s1/savepoints/step_1/trainer_state.pt": 12 * G,
             FN.MERGE_PREFIX + "x-s1/savepoints/step_1/model/model.safetensors": 7 * G,
             FN.MERGE_PREFIX + "init/a/init/model.safetensors": 4 * G,
             FN.MERGE_PREFIX + "statistics/b/statistics/s.safetensors": 4 * 2 ** 20}
    fl = {FN.FL_FINAL_PREFIXES["depth_loop_rfl_mse"] + "f/model.safetensors": 7 * G,
          FN.FL_FINAL_PREFIXES["depth_loop_ufl_mse"] + "f/model.safetensors": 7 * G}
    other = 30 * G
    used = sum(merge.values()) + sum(fl.values()) + other
    live = {"used_bytes": used, "headroom_bytes": 90 * G - used, "objects": {**merge, **fl}, "utc": "t"}
    r = FN.relay_terms(live)
    archive = FN.round_design_storage_archive()
    after = r["after_merge_closeout"]
    assert after["released_by_the_existing_gates"]["bytes"] == 23 * G
    assert after["used_bytes"] == used - 23 * G + archive
    need = int(r["pair_need"]["need_bytes"])
    head = 90 * G - after["used_bytes"]
    assert r["shortfall_after_merge_gib"] == round(max(need - head, 0) / G, 3)
    opt = r["options"]["relocate_the_fl_finals_to_the_dev_box"]
    assert opt["bytes"] == 14 * G and opt["feasible"] == (head + 14 * G >= need)


def test_funding_counts_the_merge_once_and_rounds_the_recommendation_up():
    t = {"cap": {"all_in_usd": 72.8696}}
    f = FN.funding(t, {"incurred_usd_so_far": 8.0}, None)
    assert f["this_round_need_usd"] == 73.8696
    exp, cap = f["after_merge"]["merge_at_expected"], f["after_merge"]["merge_at_its_cap"]
    assert exp["project_remaining_usd"] == round(1465.0 - 1394.8584 - 27.34, 4)
    assert cap["project_remaining_usd"] == round(1465.0 - 1394.8584 - 38.0, 4)
    assert cap["shortfall_usd"] == round(73.8696 - cap["project_remaining_usd"], 2)
    assert f["recommended"]["top_up_usd"] % 5 == 0 and f["recommended"]["top_up_usd"] >= cap["shortfall_usd"]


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
