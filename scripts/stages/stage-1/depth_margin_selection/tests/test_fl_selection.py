"""The endpoint-preserving selection (maintainer brief 2026-12-14): R-FL's import of R's rounds (`inherit`), the
protected search resumed from it (`search.run(protect=...)`), U-FL-16 and the tensor check of an init
(`fl_driver`)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from stages.depth_margin_selection import fl_driver as FD
from stages.depth_margin_selection import inherit as INH
from stages.depth_margin_selection import search as S
from stages.depth_margin_selection.common import REPO, DMSError


@pytest.fixture(scope="module")
def source():
    return INH.source(REPO)


def test_r_s_journal_is_the_one_its_init_record_names_and_its_identity_recomputes(source):
    assert source["sha256"] == json.loads(INH.R_INIT_RECORD.read_text())["search"]["journal_sha256"]
    assert source["commit"] == "f012e176bbab91968dd97720726754e0cd0a492b"


def test_the_protected_rounds_are_r_s_rounds_1_to_12_and_the_fork_at_13_deletes_t11(source):
    rounds = source["journal"]["rounds"]
    got = INH.derive(rounds, 36, (0, 35))
    assert got["fork_round"] == 12 and len(got["rounds"]) == 13
    assert got["removed"] == [1, 4, 31, 26, 8, 30, 28, 21, 18, 27, 32, 12, 11]
    assert [r["record"]["chosen"] for r in rounds[:12]] == got["removed"][:12]
    fork = got["rounds"][12]
    assert fork["extra"]["imported"]["source_chosen"] == 35 and fork["record"]["chosen_score"] == 0.007958317386919107
    assert all(0 not in [t["candidate"] for t in x["record"]["table"]] and
               35 not in [t["candidate"] for t in x["record"]["table"]] for x in got["rounds"])
    assert got["evaluations_reused"] == 364                  #: 34 + 33 + ... + 22
    assert sum(36 - 2 - r for r in range(20)) - 364 == 126


def test_an_unprotected_derivation_reuses_every_round_of_r(source):
    got = INH.derive(source["journal"]["rounds"], 36, ())
    assert got["fork_round"] is None and len(got["rounds"]) == 20


def test_a_tampered_score_or_state_is_refused(source):
    rounds = copy.deepcopy(source["journal"]["rounds"])
    rounds[3]["record"]["table"][5]["score"] += 1e-9
    with pytest.raises(DMSError):
        INH.derive(rounds, 36, (0, 35))
    rounds = copy.deepcopy(source["journal"]["rounds"])
    rounds[2]["record"]["removed_before"] = [1, 5]
    with pytest.raises(DMSError):
        INH.derive(rounds, 36, (0, 35))


def test_the_committed_import_record_is_this_tree_s_derivation():
    assert INH.problems(REPO) == []
    doc = json.loads(INH.IMPORT.read_text())
    assert doc["evaluations"] == {"full_protected_search": 490, "reused": 364, "remaining": 126}
    assert doc["code_equivalence"]["problems"] == []


def test_the_pod_may_import_only_under_r_s_execution_data_and_teacher():
    imp = json.loads(INH.IMPORT.read_text())
    src = imp["source_identity"]
    terms = {k: copy.deepcopy(src[k]) for k in ("data", "teacher", "code", "execution")}
    assert INH.seed_problems(terms, imp) == []
    t2 = copy.deepcopy(terms)
    t2["execution"]["torch"] = "2.13.0+cu130"
    assert any("execution.torch" in b for b in INH.seed_problems(t2, imp))
    t3 = copy.deepcopy(terms)
    t3["data"]["frozen_sha256"] = "0" * 64
    assert any("data" in b for b in INH.seed_problems(t3, imp))


class FakeScorer:
    """`MarginScorer`'s interface with R's recorded scores where R stood, a fixed objective elsewhere."""

    def __init__(self, rounds, n=36, drift=0.0):
        self.n_layers, self.last, self.drift = n, {}, drift
        self.known = {frozenset(r["record"]["removed_before"]): {int(t["candidate"]): float(t["score"])
                                                                 for t in r["record"]["table"]} for r in rounds}

    def real_round(self, skipped, candidates):
        k = self.known.get(frozenset(skipped))
        out = [(k[c] + self.drift) if k and c in k else 0.01 + 0.001 * c + 0.0001 * len(skipped) for c in candidates]
        self.last = {"J_current": 0.0, "J_after": {str(c): -v for c, v in zip(candidates, out)}}
        return out


def _ident(imp, protect=(0, 35)):
    terms = {k: copy.deepcopy(imp["source_identity"][k]) for k in ("data", "teacher", "code", "execution")}
    return S.identity("real", INH.identity_terms(terms, {**imp, "protect": list(protect)}, "f" * 64))


def test_the_protected_search_resumes_the_import_reproduces_the_fork_and_keeps_both_endpoints(tmp_path, source):
    imp = json.loads(INH.IMPORT.read_text())
    ident = _ident(imp)
    j = tmp_path / "journal_real_fl.json"
    assert INH.seed_journal(j, ident, imp) == "seeded"
    assert INH.seed_journal(j, ident, imp) == "kept"                         #: a takeover keeps its rounds
    res = S.run(FakeScorer(source["journal"]["rounds"]), "real", j, ident, keep=16, protect=(0, 35))
    assert res["rounds_resumed"] == 13 and res["resume_anchor"]["abs_diff"] == 0.0
    assert res["removal_order"][:13] == [1, 4, 31, 26, 8, 30, 28, 21, 18, 27, 32, 12, 11]
    assert len(res["kept"]) == 16 and res["kept"][0] == 0 and res["kept"][-1] == 35
    assert res["protect"] == [0, 35]


def test_a_scorer_that_does_not_reproduce_the_fork_round_stops_before_round_14(tmp_path, source):
    imp = json.loads(INH.IMPORT.read_text())
    ident = _ident(imp)
    j = tmp_path / "journal_real_fl.json"
    INH.seed_journal(j, ident, imp)
    with pytest.raises(DMSError, match="re-scores"):
        S.run(FakeScorer(source["journal"]["rounds"], drift=1e-12), "real", j, ident, keep=16, protect=(0, 35))


def test_an_identity_that_does_not_name_the_protection_is_refused(tmp_path, source):
    imp = json.loads(INH.IMPORT.read_text())
    ident = _ident(imp, protect=())
    with pytest.raises(DMSError, match="protects"):
        S.run(FakeScorer(source["journal"]["rounds"]), "real", tmp_path / "j.json", ident, keep=16, protect=(0, 35))


def test_the_fl_design_binds_this_tree_and_u_fl_16_is_its_registered_table():
    assert FD.fl_design_problems(REPO) == []
    sel = FD.uniform_selection(36, 16)
    assert sel["kept"] == [0, 1, 3, 6, 8, 11, 13, 16, 18, 20, 23, 25, 28, 30, 33, 35] and len(sel["identity_sha256"]) == 64


def _tiny(tmp: Path, n=6):
    """A tiny Qwen3 loaded as `teacher.load` loads the real one (from_pretrained, bf16, SDPA): a model cast with
    ``.to(bfloat16)`` also casts its rotary buffer, which from_pretrained keeps in fp32."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(5)
    cfg = Qwen3Config(vocab_size=128, hidden_size=32, num_hidden_layers=n, intermediate_size=48, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, tie_word_embeddings=True, max_position_embeddings=128)
    Qwen3ForCausalLM(cfg).save_pretrained(str(tmp / "teacher"))
    m = Qwen3ForCausalLM.from_pretrained(str(tmp / "teacher"), dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    m.config.use_cache = False
    return m


def test_the_tensor_check_passes_a_verbatim_init_and_names_the_endpoints(tmp_path):
    from aadistill.initialization.adapters import register_builtin_adapters
    from aadistill.initialization.specs.arch import get_adapter
    from stages.depth_margin_selection import inits as I
    register_builtin_adapters()
    adapter, teacher = get_adapter("qwen3"), _tiny(tmp_path)
    kept = [0, 2, 5]
    I.build(adapter, teacher, kept, tmp_path / "ck", seed=1)
    got = FD.tensor_check(adapter, teacher, tmp_path / "ck", kept)
    assert got["ok"] and got["mismatched"] == [] and got["blocks_verbatim"] == [0, 1, 2]
    assert got["endpoints"]["first"]["teacher_block"] == 0 and got["endpoints"]["last"]["is_teacher_last"]
    fwd = FD.forward_check(adapter, teacher, tmp_path / "ck", kept, list(range(1, 20)), "cpu")
    assert fwd["max_abs_diff"] == 0.0                     #: the init IS the teacher with the other blocks bypassed
    from safetensors.torch import load_file, save_file
    sd = load_file(str(tmp_path / "ck" / "model.safetensors"))
    k = next(x for x in sd if x.startswith("layers.1."))
    sd[k] = sd[k] + 1
    save_file(sd, str(tmp_path / "ck" / "model.safetensors"), metadata={"format": "pt"})
    bad = FD.tensor_check(adapter, teacher, tmp_path / "ck", kept)
    assert not bad["ok"] and bad["mismatched"] == [k]
    assert not FD.tensor_check(adapter, teacher, tmp_path / "ck", kept, reference_config_sha256="0" * 64)["ok"]


@pytest.mark.skipif(not __import__("stages.depth_margin_selection.pairs", fromlist=["ITEMS"]).ITEMS.is_file(),
                    reason="the calibration items are local to the dev box; on a pod they are a staged local asset")
def test_the_selection_kind_binds_the_fl_records():
    from stages.depth_margin_selection import launch as L
    c = L.kind_conditions("dms_select_fl")
    from stages.depth_margin_selection.common import sha256_file
    assert c["fl_design_sha256"] == sha256_file(REPO / L.FL_DESIGN)
    assert c["import_record_sha256"] == sha256_file(REPO / L.FL_IMPORT)
    assert c["r_init_record_sha256"] == sha256_file(INH.R_INIT_RECORD)
