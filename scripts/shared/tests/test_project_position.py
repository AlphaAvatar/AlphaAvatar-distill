"""The project position counts engineering-campaign subruns (accounting audit 2026-10-27, finding 3).

A campaign subrun the provider has not billed, inside the posting window, is a
liability at its booked cost; past the window it was never charged. Whatever
its age or posting, a subrun whose teardown is not confirmed -- by its record or
by a reconciliation that still holds against the snapshot it cites -- refuses
the position (maintainer, 2026-10-28). The position on the repository's own
records as they stood at a committed snapshot (`_state_at`) is the issuers'
rule plus the campaign subruns, against the newest grant's cap.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from aadistill.governance.authorization import AuthorizationError
from shared import budget_records as BR
from shared import project_position as PP
from shared import run_layout as RL

REPO = Path(__file__).resolve().parents[3]
SNAPSHOT = REPO / "logs/stages/stage-0/calibration_volume/budget/provider/runpod_billing_2026-10-27T1011Z.json"
NOW = datetime(2026, 10, 28, 12, 0, tzinfo=timezone.utc)


def _campaign(root: Path, subruns: list[dict], where="logs/stages/stage-x/exp/validations/v/v1") -> Path:
    d = root / where
    d.mkdir(parents=True)
    p = d / "campaign.json"
    p.write_text(json.dumps({"schema": PP.CAMPAIGN_SCHEMA, "campaign_id": "t", "subruns": subruns}))
    return p


def _sub(pod, hours_ago, usd=0.5, confirmed=True, **kw):
    return {"subrun_id": f"s_{pod}", "pod_id": pod, "cost_usd": usd, "teardown_confirmed": confirmed,
            "ended_utc": (NOW - timedelta(hours=hours_ago)).isoformat(), **kw}


def test_an_unposted_subrun_inside_the_window_is_counted_and_an_old_one_is_not(tmp_path):
    _campaign(tmp_path, [_sub("billed", 2), _sub("fresh", 5, usd=1.25), _sub("old", 200), {"subrun_id": "x"}])
    out = PP.campaign_subruns(tmp_path, posted={"billed": 0.5}, now=NOW)
    assert out["campaigns_scanned"] == 1 and out["subruns_with_a_pod"] == 3
    assert [r["pod_id"] for r in out["unposted"]] == ["fresh"] and out["unposted"][0]["usd"] == 1.25
    assert [r["pod_id"] for r in out["never_posted_not_counted"]] == ["old"]
    assert out["unposted"][0]["ended_basis"] == "subrun ended_utc"


def test_an_unposted_subrun_without_a_confirmed_teardown_refuses(tmp_path):
    _campaign(tmp_path, [_sub("live?", 1, confirmed=False)])
    with pytest.raises(AuthorizationError, match="teardown is not confirmed"):
        PP.campaign_subruns(tmp_path, posted={}, now=NOW)
    # the pod the caller is about to own is not a stray
    assert PP.campaign_subruns(tmp_path, posted={}, now=NOW, expect_pods=("live?",))["unposted"] == []


@pytest.mark.parametrize("posted, hours_ago", [(False, 200), (True, 2), (True, 200)])
def test_an_unconfirmed_teardown_refuses_whatever_the_bill_and_the_age(tmp_path, posted, hours_ago):
    """Past the posting window or billed, a pod whose teardown nothing confirms may still exist."""
    _campaign(tmp_path, [_sub("p", hours_ago, confirmed=None)])
    with pytest.raises(AuthorizationError, match="teardown is not confirmed"):
        PP.campaign_subruns(tmp_path, posted={"p": 0.5} if posted else {}, now=NOW)


def _snapshot(root: Path, pods=(), billed=(("p", 0.5),), known=True) -> Path:
    d = root / "logs/stages/stage-9/x/budget/provider"
    d.mkdir(parents=True, exist_ok=True)
    f = d / "snap.json"
    f.write_text(json.dumps({"fetched_utc": NOW.isoformat(), "account": {
        "resources_known": known, "pods": [{"id": x} for x in pods], "network_volumes": []},
        "pods": [{"podId": i, "amount": a} for i, a in billed], "networkvolumes": []}))
    return f


def test_a_reconciliation_confirms_a_teardown_and_is_rechecked_at_every_read(tmp_path):
    _campaign(tmp_path, [_sub("p", 200, confirmed=None), _sub("q", 1, usd=0.25)])
    snap = _snapshot(tmp_path)
    doc = PP.write_reconciliation(tmp_path, snap, tmp_path / "logs/stages/stage-9/x/budget/reconciliations/r.json")
    assert [r["pod_id"] for r in doc["teardowns"]] == ["p"] and doc["teardowns"][0]["provider_billed_usd"] == 0.5
    out = PP.campaign_subruns(tmp_path, posted={"p": 0.5}, now=NOW)
    assert out["teardown_confirmed_by"] == {"subrun record": 1, "reconciliation": 1}
    # the cited snapshot changed after the reconciliation was written: it confirms nothing
    snap.write_text(snap.read_text().replace('"pods": []', '"pods": [{"id": "p"}]', 1))
    with pytest.raises(AuthorizationError, match="no longer the cited bytes"):
        PP.campaign_subruns(tmp_path, posted={"p": 0.5}, now=NOW)


def test_a_reconciliation_refuses_a_pod_still_listed_or_an_unread_listing(tmp_path):
    _campaign(tmp_path, [_sub("p", 200, confirmed=None)])
    with pytest.raises(AuthorizationError, match="still in the provider's inventory"):
        PP.write_reconciliation(tmp_path, _snapshot(tmp_path, pods=("p",)), tmp_path / "r.json")
    with pytest.raises(AuthorizationError, match="resource listing was not read"):
        PP.write_reconciliation(tmp_path, _snapshot(tmp_path, known=False), tmp_path / "r.json")


def test_an_unposted_subrun_without_a_cost_refuses(tmp_path):
    _campaign(tmp_path, [_sub("p", 1, usd=None)])
    with pytest.raises(AuthorizationError, match="records no cost"):
        PP.campaign_subruns(tmp_path, posted={}, now=NOW)


def test_a_subrun_without_ended_utc_is_dated_by_its_record(tmp_path):
    p = _campaign(tmp_path, [{"subrun_id": "s", "pod_id": "p", "cost_usd": 0.1, "teardown_confirmed": True}])
    out = PP.campaign_subruns(tmp_path, posted={}, now=datetime.now(timezone.utc))
    assert out["unposted"][0]["ended_basis"] == "the record's modification time"     # no git here
    assert p.is_file()


def test_other_schemas_are_not_campaigns(tmp_path):
    d = tmp_path / "logs/a"
    d.mkdir(parents=True)
    (d / "campaign.json").write_text(json.dumps({"schema": "something/v1", "subruns": [_sub("p", 1)]}))
    assert PP.campaign_subruns(tmp_path, posted={}, now=NOW)["campaigns_scanned"] == 0


def _copy(path: Path, root: Path) -> None:
    dest = root / path.relative_to(REPO)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest)                       #: with its mtime: it dates a run that has no closeout time


def _state_at(snap: dict, root: Path) -> Path:
    """The repository's records as they stood when ``snap`` was fetched, copied byte for byte into ``root``.

    The position reads every run and grant record in the tree it is given. Beside an old snapshot, the live tree
    holds attempts that snapshot can neither bill nor list -- each reads as unposted and owed, or, when its record
    confirms no teardown, refuses (the pod of moi_train_20261228_193605, deleted by hand on 2026-12-29) -- and
    grants that move the cap. So the copy keeps every run whose session had begun by the fetch (the first timeline
    entry; a volume run's ``created_utc``) and every grant dated by it. The storage records go as they are (the
    position reads each volume's lifetime against the snapshot's time itself), and so do what this test asserts:
    the campaign records, and the teardown reconciliation with the snapshot and the path index it cites."""
    fetched = PP._utc(snap["fetched_utc"])
    for p in REPO.glob("logs/stages/*/*/runs/*/runtime/session.json"):
        s = json.loads(p.read_text())
        if PP._utc((s.get("timeline") or [{}])[0].get("utc") or s["created_utc"]) <= fetched:
            for q in (p, p.parents[1] / "closeout/outcome.json", p.parents[1] / "closeout/tombstone.json"):
                if q.is_file():
                    _copy(q, root)
    for p in BR.approvals(REPO):
        d = json.loads(p.read_text())
        dated = [PP._utc(b["granted_utc"]) for b in (d, *(d.get("arm_grants") or {}).values()) if b.get("granted_utc")]
        if dated and min(dated) <= fetched:
            if max(dated) > fetched:
                raise ValueError(f"{p}: holds a grant from before the snapshot and one from after it")
            _copy(p, root)
    for p in [*REPO.glob("logs/stages/*/*/storage/*.json"), *(REPO / "logs").rglob("campaign.json")]:
        _copy(p, root)
    for p in BR.reconciliations(REPO):
        _copy(p, root)
        _copy(REPO / BR.resolve(json.loads(p.read_text())["snapshot"]["path"], REPO), root)
    _copy(REPO / RL.HISTORICAL_PATHS_INDEX, root)
    return root


@pytest.fixture
def at_snapshot(tmp_path, monkeypatch):
    """(root, snapshot): the records at SNAPSHOT (`_state_at`). A campaign subrun without ``ended_utc`` is dated by
    the commit that first recorded its pod; the copy has no history, so its records (the same bytes) are dated in
    the repository's."""
    snap = json.loads(SNAPSHOT.read_text())
    ended = PP._ended
    monkeypatch.setattr(PP, "_ended", lambda root, path, sub: ended(REPO, REPO / path.relative_to(root), sub))
    return _state_at(snap, tmp_path / "repo"), snap


def test_the_position_on_the_repository_is_the_issuers_rule_plus_campaign_subruns(at_snapshot):
    from stages.calibration_volume import mixed_governance as MG

    root, snap = at_snapshot
    base = MG.position(root, snapshot=snap)
    pos = PP.position(root, snapshot=snap)
    camp = pos["campaign_subruns"]
    assert camp["campaigns_scanned"] >= 18 and camp["subruns_with_a_pod"] >= 55
    assert sum(camp["teardown_confirmed_by"].values()) == camp["subruns_with_a_pod"]
    assert pos["committed_usd"] == round(base["committed_usd"] + sum(u["usd"] for u in camp["unposted"]), 4)
    from maintenance.consolidation import derive_budget as DB
    assert pos["project_cap_usd"] == float(DB.latest_project_cap(root, None)["cap_usd"])   # the newest grant's
    r = PP.readiness(pos, {"A-E": 3.5, "B-E": 3.0})
    assert r["together"]["hard_caps_usd"] == 6.5
    assert r["together"]["committed_after_usd"] == round(pos["committed_usd"] + 6.5, 4)
    # a request larger than the headroom does not fit, whatever the balance says
    big = PP.readiness(pos, {"X": pos["project_remaining_usd"] + 0.01})
    assert not big["requests"]["X"]["fits_project_cap"] and big["requests"]["X"]["fits_account_balance"]


def test_position_adds_what_the_campaign_scan_counts(monkeypatch, at_snapshot):
    """The composition line itself: an unposted campaign subrun raises committed by its cost."""
    root, snap = at_snapshot
    before = PP.position(root, snapshot=snap)
    row = {"campaign": "c", "subrun_id": "s", "pod_id": "p", "usd": 1.2345}
    monkeypatch.setattr(PP, "campaign_subruns", lambda *a, **k: {"campaigns_scanned": 1, "subruns_with_a_pod": 1,
                                                                   "teardown_confirmed_by": {"subrun record": 1},
                                                                   "unposted": [row], "never_posted_not_counted": []})
    after = PP.position(root, snapshot=snap)
    assert after["committed_usd"] == round(before["committed_usd"] + 1.2345, 4)
    assert after["project_remaining_usd"] == round(before["project_remaining_usd"] - 1.2345, 4)
