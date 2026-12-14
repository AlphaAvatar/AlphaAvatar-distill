"""Place is not identity (maintainer brief 2026-12-15): a frozen record that bound a retention record's older bytes
holds only through recorded, VERIFIED relocation steps (`shared.artifact_location`)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from shared import artifact_location as AL

REL = "logs/stages/stage-1/x/storage/finals_x.json"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _setup(root: Path, *, fetched_ok=True, recheck_ok=True, extra_rewrite=False):
    p = root / REL
    p.parent.mkdir(parents=True)
    v0 = json.dumps({"products": {"u/final": {"kept_on": "relay", "prefix": "durable/x"}}}).encode()
    v1 = json.dumps({"products": {"u/final": {"kept_on": "dev_box", "path": "/d", "relocated": {"from": "relay"}}}}).encode()
    v2 = json.dumps({"products": {"u/final": {"kept_on": "dev_box", "path": "/d", "relocated": {"from": "relay",
                                                                                                "relay_copy": "retired"}}}}).encode()
    p.write_bytes(v2 + (b" " if extra_rewrite else b""))
    rec = root / "logs/maintenance/storage/relocation_test.json"
    rec.parent.mkdir(parents=True)
    rec.write_text(json.dumps({"objects": {"o": {
        "fetched": {"readable": {"ok": fetched_ok}}, "removal": {"recheck": {"local_sha256_match": recheck_ok}},
        "retention_transitions": [{"step": "fetch", "path": REL, "before_sha256": _sha(v0), "after_sha256": _sha(v1)},
                                  {"step": "retire", "path": REL, "before_sha256": _sha(v1),
                                   "after_sha256": _sha(v2)}]}}}))
    return _sha(v0)


def test_a_binding_follows_a_verified_relocation_to_the_current_bytes(tmp_path):
    bound = _setup(tmp_path)
    got = AL.follows(tmp_path, REL, bound)
    assert got["holds"] and [s["step"] for s in got["chain"]] == ["fetch", "retire"]


def test_an_unrecorded_rewrite_or_an_unverified_step_does_not_hold(tmp_path):
    assert not AL.follows(tmp_path / "a", REL, _setup(tmp_path / "a", extra_rewrite=True))["holds"]
    assert not AL.follows(tmp_path / "b", REL, _setup(tmp_path / "b", fetched_ok=False))["holds"]
    assert not AL.follows(tmp_path / "c", REL, _setup(tmp_path / "c", recheck_ok=False))["holds"]


def test_the_current_bytes_hold_without_a_chain_and_a_place_names_its_kind(tmp_path):
    p = tmp_path / REL
    p.parent.mkdir(parents=True)
    p.write_text("{}")
    assert AL.follows(tmp_path, REL, _sha(b"{}")) == {"holds": True, "current_sha256": _sha(b"{}"), "chain": []}
    assert AL.location({"kept_on": "relay", "prefix": "durable/x", "relay": "r"})["prefix"] == "durable/x"
    loc = AL.location({"kept_on": "dev_box", "path": "/d", "relocated": {"from": "relay"}})
    assert loc["path"] == "/d" and "prefix" not in loc and "re-upload" in loc["to_a_pod"]


def test_the_real_baseline_holds_through_its_relocations():
    from stages.depth_margin_selection import baseline as B
    assert B.problems(B.load()) == []
    for seed in ("20260726", "20260801"):
        c = B.comparator(seed)
        assert c["location"]["files_sha256"]["model.safetensors"] == c["final_sha256"]


def test_without_its_relocation_evidence_the_real_baseline_is_refused(monkeypatch):
    """The relocated finals' records moved on from the bound bytes: with no verified step to follow they are refused,
    and the stale place is not excused."""
    from stages.depth_margin_selection import baseline as B
    monkeypatch.setattr(AL, "verified_steps", lambda root, path: [])
    bad = B.problems(B.load())
    assert any("finals_depth_margin_real_s20260801.json is not the bound bytes" in b for b in bad), bad
    assert any("seed 20260801: the finals record keeps the final on dev_box, not relay" in b for b in bad), bad
