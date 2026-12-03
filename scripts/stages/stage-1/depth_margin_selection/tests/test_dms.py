"""depth_margin_selection on the dev box ($0): the original calibration data and D's packing are the ones D read, the
derived pairs rebuild exactly and keep every turn, each negative is branched from its own positive's context, the
weights are the KL's aggregation, the plan refuses without a real init and differs from D's unit only where
declared, D is the registered control, and the comparisons pair items."""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[5]
for _p in ("src", "scripts"):
    sys.path.insert(0, str(REPO / _p))

from stages.depth_margin_selection import analysis as A  # noqa: E402
from stages.depth_margin_selection import continuations as C  # noqa: E402
from stages.depth_margin_selection import pairs as P  # noqa: E402
from stages.depth_margin_selection import plan as PL  # noqa: E402
from stages.depth_margin_selection import rows as R  # noqa: E402
from stages.depth_margin_selection.common import DMSError, design  # noqa: E402

LOCAL = P.ITEMS.is_file() and P.TOKENIZER_DIR.is_dir()
needs_local = pytest.mark.skipif(not LOCAL, reason="the calibration file and tokenizer are local to the dev box")


@pytest.fixture(scope="module")
def mat():
    return R.materialize(accept_adjudication=False)


@needs_local
def test_the_calibration_file_and_packing_are_ds(mat):
    items, specs, coef, w, summ = mat
    assert P.sha256_file(P.ITEMS) == design()["calibration"]["items_sha256"]
    assert summ["packing"]["packing_identity"] == design()["calibration"]["packing_identity"]
    assert {k: summ["packing"][k] for k in R.PACKING_COUNTS} == design()["calibration"]["packing_counts"]
    assert len(items) == 558


@needs_local
def test_the_committed_pairs_rebuild_and_keep_every_turn():
    assert P.check() == []
    rows = [json.loads(x) for x in P.OUT.joinpath("pairs.jsonl").open()]
    assert len(rows) == 558 and len({r["item_id"] for r in rows}) == 558
    for r in rows:
        n = r["negative"]
        assert n["status"] in ("built", "needs_generation", "unresolved")
        if n["status"] == "built":
            assert n["tokens"][-1] == C.IM_END_ID and n["verification"]["ok"] is False
        if n["status"] == "unresolved":
            assert n["reason"]
    man = json.loads(P.OUT.joinpath("manifest.json").read_text())
    assert man["uses_eval_set_1"] is False


@needs_local
def test_each_negative_branches_from_its_own_positive_context(mat):
    items, specs, coef, w, summ = mat
    pairs = R.load_pairs()
    for s in specs:
        for b in s.branches:
            assert 1 <= b.start <= len(s.ids)
        for (i, sign), resp in zip(s.owners, s.responses):
            if sign < 0 and resp.branch is not None:
                b = s.branches[resp.branch]
                pr = pairs[items[i]["item_id"]]
                neg, d = R.negative_tokens(pr)
                #: the row before the branch is the positive's own context and shared response prefix
                start_item = b.start - pr["response"]["start"] - d
                assert list(s.ids[start_item:b.start]) == list(items[i]["ids"][:pr["response"]["start"] + d])
                assert list(b.tokens) == neg[d:d + len(b.tokens)]


@needs_local
def test_the_weights_are_the_kl_aggregation_over_eligible_items(mat):
    items, specs, coef, w, summ = mat
    assert abs(sum(w.values()) - 1.0) < 1e-12
    by_sub = collections.defaultdict(set)
    for i, v in w.items():
        by_sub[items[i]["subtype"]].add(round(v, 15))
    assert all(len(v) == 1 for v in by_sub.values())          #: equal within a sub-type
    n = collections.Counter()
    for s in specs:
        for (i, sign), resp in zip(s.owners, s.responses):
            n[(i, sign)] += resp.n
    for (i, sign), c in coef.items():                         #: Σ over an item's tokens of its coefficient = ±w_i
        assert abs(c * n[(i, sign)] - sign * w[i]) < 1e-12


def test_adjudication_is_off_until_the_review_accepts_it():
    assert design()["selection"]["accept_adjudication"] is False
    pair = {"item_id": "x", "positive": {"ok": False, "adjudication": {"verdict": "equivalent"}},
            "negative": {"status": "built"}}
    assert R.eligible(pair, accept_adjudication=False)[0] is False
    assert R.eligible(pair, accept_adjudication=True)[0] is True
    gen = {"item_id": "y", "positive": {"ok": True}, "negative": {"status": "needs_generation"}}
    assert R.eligible(gen, accept_adjudication=False) == (False, "negative not generated")


def test_continuation_seeds_and_choice_order_are_fixed():
    assert C.seed_of("a", 0, 0) == C.seed_of("a", 0, 0) != C.seed_of("a", 0, 1)


def test_the_plan_refuses_without_a_real_init(tmp_path):
    rec = tmp_path / "init.json"
    rec.write_text(json.dumps({"status": "PENDING", "arm": "depth_margin_real"}))
    with pytest.raises(DMSError, match="not COMPLETE"):
        PL.derive("depth_margin_real", rec)
    with pytest.raises(DMSError, match="not an arm"):
        PL.derive("depth_only", rec)


def test_a_complete_init_gives_ds_unit_with_only_declared_changes(tmp_path):
    rec = tmp_path / "init.json"
    rec.write_text(json.dumps({"status": "COMPLETE", "arm": "depth_margin_grad",
                               "checkpoint": {"kept": list(range(16)), "files_sha256": {"model.safetensors": "ab" * 32}},
                               "relay": {"init": {"verified": True}}}))
    doc = PL.derive("depth_margin_grad", rec)
    u = doc["units"][0]
    assert u["seed"] == 20260726 and u["config"]["lineage"]["initialization"]["model_safetensors_sha256"] == "ab" * 32
    assert u["config"]["run_name"] == "dms_depth_margin_grad-s20260726"
    assert all(x.split(".")[0] in ("run_name", "student_path", "out_dir", "lineage") for x in doc["differences"])


def test_d_is_the_registered_control():
    from stages.depth_merge import analysis as DA
    reg = DA.registered_controls()["D"]
    assert reg["final_sha256"] == design()["arms"]["D"]["final_sha256"]
    assert reg["unit"] == "depth_only-s20260726"


def test_the_three_comparisons_pair_items():
    groups = {f"g{k}": [f"i{2 * k}", f"i{2 * k + 1}"] for k in range(10)}
    items = [i for v in groups.values() for i in v]
    y = {"H-T": {"G": {i: 1 for i in items}, "R": {i: int(n % 2 == 0) for n, i in enumerate(items)},
                 "D": {i: 0 for i in items}}}
    out = A.compare(y, groups, 20260726)
    assert out["H-T"]["G-D"]["estimate_pp"] == 100.0 and out["H-T"]["R-D"]["estimate_pp"] == 50.0
    assert out["H-T"]["G-R"]["estimate_pp"] == 50.0
    assert out["H-N"]["G-D"]["status"] == "not_computed"
