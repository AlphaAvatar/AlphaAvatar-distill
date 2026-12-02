"""A relay-only checkpoint (its only copy is the relay object) is retired only on a recorded maintainer decision, with
its identity and its surviving evidence re-derived (scripts/maintenance/consolidation/retire_eligible_checkpoints.py,
2026-11-29): the decision quoted in the row, the relay object's LFS sha256 equal to the registry's weights, every
evidence record present, and every code or config file naming the hash classified as an identity-only reference.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/maintenance/consolidation"))

import retire_eligible_checkpoints as R  # noqa: E402

W = "a" * 64
EV = "logs/maintenance/decisions.md"


def row(**kw):
    base = {"canonical_name": W[:16], "location": "relay_only", "relay_path": "durable/x/model.safetensors",
            "weights_sha256": W, "evidence_records": [EV], "identity_only_references": [],
            "maintainer_decision": {"by": "the maintainer", "utc": "2026-11-29", "quote": "retire it"}}
    return {**base, **kw}


def lfs(oid=W):
    return {"durable/x/model.safetensors": SimpleNamespace(file_oid=oid, size=1)}


def test_a_relay_only_row_with_a_decision_identity_and_evidence_is_eligible(monkeypatch):
    monkeypatch.setattr(R, "code_references", lambda needle: [])
    assert R.relay_only_problems(row(), lfs()) == []
    assert R.plan([row()], declared=set(), lfs=lfs())[0]["eligible"]


def test_each_condition_refuses(monkeypatch):
    monkeypatch.setattr(R, "code_references", lambda needle: [])
    assert R.relay_only_problems(row(maintainer_decision={}), lfs())                       #: no decision
    assert R.relay_only_problems(row(), lfs(oid="b" * 64))                                  #: another object
    assert R.relay_only_problems(row(), {})                                                 #: no object
    assert R.relay_only_problems(row(evidence_records=["logs/not/there.json"]), lfs())      #: evidence missing
    assert R.relay_only_problems(row(evidence_records=[]), lfs())                           #: none listed
    assert not R.plan([row()], declared={"durable/x/model.safetensors"}, lfs=lfs())[0]["eligible"]
    assert not R.plan([row(protected=True)], declared=set(), lfs=lfs())[0]["eligible"]


def test_a_reference_is_allowed_only_when_classified_as_identity_only(monkeypatch):
    monkeypatch.setattr(R, "code_references", lambda needle: ["configs/x/design.json"])
    assert not R.plan([row()], declared=set(), lfs=lfs())[0]["eligible"]
    ok = row(identity_only_references=[{"path": "configs/x/design.json", "why": "an identity pin"}])
    assert R.plan([ok], declared=set(), lfs=lfs())[0]["eligible"]


def test_a_local_row_still_needs_its_local_weights(monkeypatch):
    monkeypatch.setattr(R, "code_references", lambda needle: [])
    local = {"canonical_name": W[:16], "weights_sha256": W, "weight_files": ["/nonexistent/model.safetensors"]}
    got = R.plan([local], declared=set(), lfs=lfs())[0]
    assert not got["eligible"] and "local weights" in got["why"][0]
