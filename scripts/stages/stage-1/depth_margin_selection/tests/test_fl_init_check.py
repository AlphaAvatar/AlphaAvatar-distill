"""The init check of the endpoint-preserving selection (maintainer review 2026-12-15, P1-A1 / P1-A2 / P1-A3): the
expected file derived from the teacher and compared both ways (the review's counterexamples: a block's partial weights,
a whole block, the embedding, the final norm all missing used to PASS), the reload and the frozen forward rule, the
check before any upload / handoff / COMPLETE, and a takeover's check bound to its artifact."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from stages.depth_margin_selection import fl_driver as FD
from stages.depth_margin_selection import init_check as IC
from stages.depth_margin_selection import inits as I
from stages.depth_margin_selection.common import DMSError

KEPT = [0, 2, 5]          #: of a 6-block tiny teacher: both endpoints kept


@pytest.fixture(scope="module")
def adapter():
    from aadistill.initialization.adapters import register_builtin_adapters
    from aadistill.initialization.specs.arch import get_adapter
    register_builtin_adapters()
    return get_adapter("qwen3")


@pytest.fixture(scope="module")
def teacher(tmp_path_factory):
    """A tiny Qwen3 loaded as `teacher.load` loads the real one (from_pretrained, bf16, SDPA)."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    tmp = tmp_path_factory.mktemp("teacher")
    torch.manual_seed(5)
    cfg = Qwen3Config(vocab_size=128, hidden_size=32, num_hidden_layers=6, intermediate_size=48, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, tie_word_embeddings=True, max_position_embeddings=128)
    Qwen3ForCausalLM(cfg).save_pretrained(str(tmp))
    m = Qwen3ForCausalLM.from_pretrained(str(tmp), dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    m.config.use_cache = False
    return m


def _init(adapter, teacher, tmp: Path, kept=KEPT) -> Path:
    ck = tmp / "ck"
    I.build(adapter, teacher, kept, ck, seed=1)
    return ck


def _edit(ck: Path, fn) -> None:
    from safetensors.torch import load_file, save_file
    sd = load_file(str(ck / "model.safetensors"))
    fn(sd)
    save_file(sd, str(ck / "model.safetensors"), metadata={"format": "pt"})


def test_a_verbatim_init_passes_every_part_and_names_the_endpoints(adapter, teacher, tmp_path):
    ck = _init(adapter, teacher, tmp_path)
    got = IC.tensor_check(adapter, teacher, ck, KEPT)
    assert got["ok"], {k: got[k] for k in ("missing", "unexpected", "content_mismatch", "mapping_found_by_content")}
    assert got["missing"] == got["unexpected"] == got["content_mismatch"] == []
    assert got["tensors_expected"] == got["tensors_in_file"] == got["equal"] == 2 + 3 * 11
    assert got["mapping_found_by_content"] == [[0], [2], [5]] and got["mapping_ok"]
    e = got["endpoints"]
    assert e["first"]["verbatim"] and e["first"]["is_teacher_first"] and e["last"]["is_teacher_last"]
    p = got["parameters"]
    assert p["agree"] and p["counted_in_file"] == p["expected_from_teacher"] == p["config_formula"]
    assert got["head"]["tied_outside_file"] == {"lm_head.weight": "embed_tokens.weight"} and got["head_ok"]


@pytest.mark.parametrize("what,edit,flag", [
    ("a block's down_proj", lambda sd: sd.pop("layers.1.mlp.down_proj.weight"), "missing"),
    ("a whole block", lambda sd: [sd.pop(k) for k in [k for k in sd if k.startswith("layers.1.")]], "missing"),
    ("the embedding", lambda sd: sd.pop("embed_tokens.weight"), "missing"),
    ("the final norm", lambda sd: sd.pop("norm.weight"), "missing"),
    ("an extra tensor", lambda sd: sd.__setitem__("layers.1.mlp.extra.weight", torch.zeros(2, dtype=torch.bfloat16)),
     "unexpected"),
    ("a saved head", lambda sd: sd.__setitem__("lm_head.weight", sd["embed_tokens.weight"].clone()), "unexpected"),
    ("a wrong shape", lambda sd: sd.__setitem__("layers.2.mlp.up_proj.weight",
                                                sd["layers.2.mlp.up_proj.weight"][:-1].clone()), "shape_mismatch"),
    ("a wrong dtype", lambda sd: sd.__setitem__("norm.weight", sd["norm.weight"].float()), "dtype_mismatch"),
    ("a changed byte", lambda sd: sd.__setitem__("layers.0.self_attn.q_norm.weight",
                                                 sd["layers.0.self_attn.q_norm.weight"] + 1), "content_mismatch"),
])
def test_every_counterexample_of_the_review_is_refused(adapter, teacher, tmp_path, what, edit, flag):
    ck = _init(adapter, teacher, tmp_path)
    _edit(ck, edit)
    got = IC.tensor_check(adapter, teacher, ck, KEPT)
    assert not got["ok"], what
    assert got[flag], (what, flag)


def test_the_review_s_cumulative_case_no_longer_passes(adapter, teacher, tmp_path):
    """down_proj of a block, then the final norm, then the embedding removed: each step refused (it was PASS)."""
    ck = _init(adapter, teacher, tmp_path)
    for k in ("layers.1.mlp.down_proj.weight", "norm.weight", "embed_tokens.weight"):
        _edit(ck, lambda sd, k=k: sd.pop(k))
        got = IC.tensor_check(adapter, teacher, ck, KEPT)
        assert not got["ok"] and k in got["missing"]


def test_a_wrong_source_and_wrong_endpoints_are_found_by_content(adapter, teacher, tmp_path):
    ck = _init(adapter, teacher, tmp_path, kept=[0, 3, 5])       #: block 1 holds T3, the check expects T2
    got = IC.tensor_check(adapter, teacher, ck, KEPT)
    assert not got["ok"] and not got["mapping_ok"] and got["mapping_found_by_content"] == [[0], [3], [5]]
    ck2 = _init(adapter, teacher, tmp_path / "b", kept=[1, 2, 5])  #: a consistent init whose first block is T1
    got = IC.tensor_check(adapter, teacher, ck2, [1, 2, 5])
    assert got["mapping_ok"] and not got["endpoints_ok"] and not got["ok"]
    assert not got["endpoints"]["first"]["is_teacher_first"]
    assert IC.tensor_check(adapter, teacher, ck2, [1, 2, 5], require_endpoints=False)["ok"]
    ck3 = _init(adapter, teacher, tmp_path / "c", kept=[0, 2, 4])  #: the last block is not the teacher's last
    assert not IC.tensor_check(adapter, teacher, ck3, [0, 2, 4])["endpoints"]["last"]["is_teacher_last"]


def test_the_config_must_be_the_reference(adapter, teacher, tmp_path):
    ck = _init(adapter, teacher, tmp_path)
    assert not IC.tensor_check(adapter, teacher, ck, KEPT, reference_config_sha256="0" * 64)["ok"]
    ref = IC.sha256_file(ck / "config.json")
    assert IC.tensor_check(adapter, teacher, ck, KEPT, reference_config_sha256=ref)["config_is_reference"]


def test_the_reload_finds_a_weight_filled_at_random_and_the_forward_rule_is_bitwise(adapter, teacher, tmp_path):
    ck = _init(adapter, teacher, tmp_path)
    res, child = IC.reload_check(adapter, teacher, ck, KEPT)
    assert res["ok"] and res["head_not_tied"] == [] and res["not_teacher_bytes"] == []
    fwd = IC.forward_check(adapter, teacher, child, KEPT, list(range(1, 40)), "cpu")
    assert fwd["ok"] and fwd["bitwise_equal"] and fwd["max_abs_diff"] == 0.0 and fwd["finite_init"]
    _edit(ck, lambda sd: sd.pop("layers.1.mlp.down_proj.weight"))
    res, child = IC.reload_check(adapter, teacher, ck, KEPT)
    assert not res["ok"] and "model.layers.1.mlp.down_proj.weight" in res["loading_info"]["missing_keys"]
    assert "model.layers.1.mlp.down_proj.weight" in res["not_teacher_bytes"]   #: filled at random, found by bytes
    fwd = IC.forward_check(adapter, teacher, child, KEPT, list(range(1, 40)), "cpu")
    assert not fwd["ok"] and not fwd["bitwise_equal"] and fwd["max_abs_diff"] > 0


def test_a_non_finite_output_fails_the_forward_rule(adapter, teacher, tmp_path):
    ck = _init(adapter, teacher, tmp_path)
    _res, child = IC.reload_check(adapter, teacher, ck, KEPT)
    with torch.no_grad():
        child.model.norm.weight.fill_(float("nan"))
    fwd = IC.forward_check(adapter, teacher, child, KEPT, list(range(1, 20)), "cpu")
    assert not fwd["ok"] and not fwd["finite_init"]


# ---- the order: checked before any upload, handoff or COMPLETE; a takeover's check bound to its artifact ----------

class Status:
    def __init__(self):
        self.marks = []

    def mark(self, m):
        self.marks.append(m)


TREC = {"root_teacher_id": "tiny@0", "root_teacher_sha256": "t" * 64}


def _search(kept=KEPT):
    return {"kept": list(kept), "identity_sha256": "s" * 64, "journal_sha256": "j" * 64}


@pytest.fixture()
def relay(monkeypatch):
    calls = []

    def put(rec, ckpt, work, run_id):
        calls.append("put")
        return {"relay": "r", "prefix": "p", "verified": True,
                "files_sha256": {f"init/{n}": x for n, x in rec["checkpoint"]["files_sha256"].items()}}

    def hand_off(rec, work, run_id):
        calls.append("handoff")
        return {"verified": True}
    monkeypatch.setattr(I, "put", put)
    monkeypatch.setattr(I, "hand_off", hand_off)
    monkeypatch.setattr(I, "relay_holds", lambda rec, lister=None: None)
    return calls


def _secure(adapter, teacher, tmp, status, ids=tuple(range(1, 30)), kept=KEPT, ref=None):
    out, work = tmp / "out", tmp / "work"
    return FD.secure_init("depth_uniform_fl", _search(kept), out, work, teacher, adapter, TREC, "t", status,
                          ref_cfg=ref, ids=list(ids), device="cpu"), out, work


def test_a_passed_check_comes_before_the_upload_the_handoff_and_complete(adapter, teacher, tmp_path, relay):
    st = Status()
    got, out, _w = _secure(adapter, teacher, tmp_path, st)
    assert got["status"] == "COMPLETE" and relay == ["put", "handoff"]
    assert st.marks.index("INIT_CHECKED_depth_uniform_fl") < st.marks.index("INIT_ON_RELAY_depth_uniform_fl")
    rec = json.loads((out / "inits" / "init_record_depth_uniform_fl.json").read_text())
    assert IC.record_check_problems(rec) == []
    doc = json.loads((out / "inits" / "checks_depth_uniform_fl.json").read_text())
    assert IC.document_problems(doc, rec) == [] and doc["forward"]["bitwise_equal"]


def test_a_failed_check_stops_before_anything_leaves_the_pod(adapter, teacher, tmp_path, relay, monkeypatch):
    real = I.build

    def bad_build(adapter_, model, kept, ckpt, seed):
        real(adapter_, model, kept, ckpt, seed)
        _edit(ckpt, lambda sd: sd.pop("norm.weight"))
    monkeypatch.setattr(I, "build", bad_build)
    st = Status()
    with pytest.raises(DMSError, match="did not pass"):
        _secure(adapter, teacher, tmp_path, st)
    assert relay == [] and "INIT_CHECK_FAILED_depth_uniform_fl" in st.marks
    rec = json.loads((tmp_path / "out/inits/init_record_depth_uniform_fl.json").read_text())
    assert rec["status"] == "BUILT" and "checks" not in rec                  #: never COMPLETE, never handed off
    doc = json.loads((tmp_path / "out/inits/checks_depth_uniform_fl.json").read_text())
    assert not doc["ok"] and "norm.weight" in doc["tensors"]["missing"]       #: the failure evidence is kept


def test_a_takeover_reuses_only_a_check_bound_to_its_artifact(adapter, teacher, tmp_path, relay, monkeypatch):
    st = Status()
    _secure(adapter, teacher, tmp_path, st)
    st2 = Status()
    got, _o, _w = _secure(adapter, teacher, tmp_path, st2)                   #: COMPLETE, bound: reused, no rework
    assert got["check_reused"] and relay == ["put", "handoff"]
    cp = tmp_path / "out/inits/checks_depth_uniform_fl.json"
    doc = json.loads(cp.read_text())
    doc["binding"]["check_code_sha256"] = {"other": "0" * 64}               #: a check by other code
    cp.write_text(json.dumps(doc))
    st3 = Status()
    got, _o, _w = _secure(adapter, teacher, tmp_path, st3)
    assert not got["check_reused"] and "INIT_CHECKED_depth_uniform_fl" in st3.marks


def test_a_takeover_without_the_files_checks_the_relay_copy_again(adapter, teacher, tmp_path, relay, monkeypatch):
    import shutil
    st = Status()
    _secure(adapter, teacher, tmp_path, st)
    keep = tmp_path / "relay_copy"
    shutil.copytree(tmp_path / "work/init/depth_uniform_fl", keep)
    shutil.rmtree(tmp_path / "work")                                         #: a new pod
    (tmp_path / "out/inits/checks_depth_uniform_fl.json").unlink()           #: the check was not secured
    fetched = []

    def fetch(rec, src, ckpt, work):
        fetched.append(src["prefix"])
        shutil.copytree(keep, ckpt)
        return {"from": "relay"}
    monkeypatch.setattr(FD, "fetch_init", fetch)
    st2 = Status()
    got, out, _w = _secure(adapter, teacher, tmp_path, st2)
    assert fetched == ["p"] and got["status"] == "COMPLETE" and "INIT_FETCHED_depth_uniform_fl" in st2.marks
    assert relay == ["put", "handoff"]                                       #: nothing uploaded or handed off again
    rec = json.loads((out / "inits/init_record_depth_uniform_fl.json").read_text())
    doc = json.loads((out / "inits/checks_depth_uniform_fl.json").read_text())
    assert doc["checked_from"]["relay_copy"] == {"from": "relay"} and IC.document_problems(doc, rec) == []
    assert IC.record_check_problems(rec) == [] and rec["checks"]["sha256"] == IC.sha256_file(
        out / "inits/checks_depth_uniform_fl.json")


def test_the_closeout_re_derives_the_binding_and_refuses_a_swapped_check(adapter, teacher, tmp_path, relay,
                                                                          monkeypatch):
    st = Status()
    _secure(adapter, teacher, tmp_path, st)
    out = tmp_path / "out"
    for a in ("depth_margin_real_fl",):                                     #: the second arm as the first's copy
        rec = json.loads((out / "inits/init_record_depth_uniform_fl.json").read_text())
        monkeypatch.setattr(I, "record_problems", lambda arm, r: [] if r.get("status") == "COMPLETE" else ["x"])
        rec["arm"] = a
        rec["checks"]["binding"]["arm"] = a
        rec["checks"]["binding_sha256"] = IC.binding_sha256(rec["checks"]["binding"])
        doc = json.loads((out / "inits/checks_depth_uniform_fl.json").read_text())
        doc["binding"], doc["binding_sha256"] = rec["checks"]["binding"], rec["checks"]["binding_sha256"]
        IC.write_doc(out / f"inits/checks_{a}.json", doc)
        rec["checks"]["sha256"] = IC.sha256_file(out / f"inits/checks_{a}.json")
        I.write(out / f"inits/init_record_{a}.json", rec)
    assert FD.completion_problems(out, require_report=False) == {}
    rec = json.loads((out / "inits/init_record_depth_margin_real_fl.json").read_text())
    rec["checkpoint"]["files_sha256"]["model.safetensors"] = "f" * 64          #: the record names other weights
    I.write(out / "inits/init_record_depth_margin_real_fl.json", rec)
    bad = FD.completion_problems(out, require_report=False)
    assert any("another artifact" in x for x in bad["init:depth_margin_real_fl"])
    doc = json.loads((out / "inits/checks_depth_uniform_fl.json").read_text())
    doc["forward"]["ok"] = False
    (out / "inits/checks_depth_uniform_fl.json").write_text(json.dumps(doc))
    bad = FD.completion_problems(out, require_report=False)
    assert any("forward check did not pass" in x or "not the check the record names" in x
               for x in bad["init:depth_uniform_fl"])


def test_the_reload_compares_bytes_not_only_the_loading_report(adapter, teacher, tmp_path):
    """A complete file with one changed byte loads cleanly (no missing, unexpected or mismatched key): only the bytes
    of the loaded parameters against the teacher's find it."""
    ck = _init(adapter, teacher, tmp_path)
    _edit(ck, lambda sd: sd.__setitem__("layers.2.mlp.gate_proj.weight", sd["layers.2.mlp.gate_proj.weight"] * 2))
    res, _child = IC.reload_check(adapter, teacher, ck, KEPT)
    assert not any(res["loading_info"].get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys"))
    assert not res["ok"] and res["not_teacher_bytes"] == ["model.layers.2.mlp.gate_proj.weight"]
