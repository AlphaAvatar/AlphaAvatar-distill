"""The endpoint-preserving selection (maintainer brief 2026-12-14): R-FL's import of R's rounds (`inherit`), the
protected search resumed from it (`search.run(protect=...)`) and U-FL-16 (`fl_driver`); the init check is
`test_fl_init_check`."""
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


@pytest.mark.skipif(not __import__("stages.depth_margin_selection.pairs", fromlist=["ITEMS"]).ITEMS.is_file(),
                    reason="the calibration items are local to the dev box; on a pod they are a staged local asset")
def test_the_selection_kind_binds_the_fl_records():
    from stages.depth_margin_selection import launch as L
    c = L.kind_conditions("dms_select_fl")
    from stages.depth_margin_selection.common import sha256_file
    assert c["fl_design_sha256"] == sha256_file(REPO / L.FL_DESIGN)
    assert c["import_record_sha256"] == sha256_file(REPO / L.FL_IMPORT)
    assert c["r_init_record_sha256"] == sha256_file(INH.R_INIT_RECORD)
