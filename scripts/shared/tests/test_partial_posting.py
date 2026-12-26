"""A partly posted session still owes its unposted tail (2026-11-29).

The provider posts by the hour. Until 2026-11-29 `mixed_governance.position` -- the rule every issuer reads through
`shared.project_position.position` / `study_engineering.live_position` -- treated a pod with ANY posted row as fully
posted, so right after a long session committed understated by the hours not yet posted (dmr1_split_train_20261128_
184258: $15.2205 of $16.2468 posted three minutes after deletion, committed short by $1.0263 until 10:31Z). Now each
pod owes max(0, recorded - posted) inside the posting window, on top of the bill: never counted twice, never
negative when the bill is above the record. Campaign subruns follow the same rule, one pod owed once.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from aadistill.governance.authorization import AuthorizationError
from shared import project_position as PP
from shared import study_engineering as SE
from stages.calibration_volume import mixed_governance as MG

REPO = Path(__file__).resolve().parents[3]
NOW = datetime(2026, 11, 29, 9, 25, 41, tzinfo=timezone.utc)
RECORDED = 16.2468                                   #: dmr1_split_train_20261128_184258's all-in
CAP = 1161.06


def _repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / MG.GRANT).parent.mkdir(parents=True)
    shutil.copy(REPO / MG.GRANT, root / MG.GRANT)
    #: the newest grant states the project cap the shared position reads (derive_budget.latest_project_cap)
    (root / "logs/stages/stage-x/t/budget/approvals").mkdir(parents=True)
    (root / "logs/stages/stage-x/t/budget/approvals/t_grant.json").write_text(json.dumps({
        "study": "T", "status": "granted", "ceiling_usd": 50.0, "per_session_hard_cap_usd": 50.0,
        "project_cumulative_cap_usd": CAP, "gpu": "NVIDIA L40S", "max_price_usd_per_hour": 1.11,
        "granted_by": "test", "decision": "test", "granted_utc": "2099-01-01T00:00:00Z"}))
    run = root / "logs/stages/stage-y/other/runs/r1"
    (run / "runtime").mkdir(parents=True)
    (run / "closeout").mkdir()
    (run / "runtime/session.json").write_text(json.dumps({"pod_id": "podP", "provider_resource_created": True,
                                                          "provider_confirms_gone": True}))
    (run / "closeout/outcome.json").write_text(json.dumps({"recorded_utc": (NOW - timedelta(minutes=3)).isoformat(),
                                                           "money": {"all_in_usd": RECORDED}}))
    return root


def _snap(rows, *, now=NOW, other=1114.6477):
    """The bill: an unrelated pod's history plus ``rows`` for podP (one per UTC day, as REST v2 posts them)."""
    return {"fetched_utc": now.isoformat(), "networkvolumes": [],
            "pods": [{"podId": "older", "amount": other}] + [{"podId": "podP", "amount": a} for a in rows],
            "account": {"balance_known": True, "resources_known": True, "under_balance": False, "pods": [],
                        "network_volumes": [], "client_balance_usd": 95.0, "current_spend_per_hr": 0.0}}


def test_the_owed_rule_is_per_pod_and_never_negative():
    assert MG.posted_by_pod(_snap([5.7772, 9.4433])) == {"older": 1114.6477, "podP": 15.2205}
    assert MG.still_owed(RECORDED, 15.2205) == 1.0263
    assert MG.still_owed(RECORDED, 0.0) == RECORDED
    assert MG.still_owed(RECORDED, RECORDED) == 0.0
    assert MG.still_owed(RECORDED, 16.50) == 0.0                         #: a bill above the record owes nothing more


@pytest.mark.parametrize("rows, committed_pod, owed, state", [
    ([], RECORDED, RECORDED, "unposted"),                                #: nothing posted yet
    ([5.7772, 9.4433], RECORDED, 1.0263, "partially posted"),           #: the 09:25Z reading
    ([5.7772, 10.4696], RECORDED, None, None),                           #: posted in full
    ([5.7772, 10.7228], 16.50, None, None),                              #: the bill above the record
])
def test_the_position_counts_each_pod_at_the_larger_of_its_bill_and_its_record(tmp_path, rows, committed_pod, owed,
                                                                             state):
    root = _repo(tmp_path)
    for pos in (MG.position(root, snapshot=_snap(rows)), PP.position(root, snapshot=_snap(rows))):
        assert pos["committed_usd"] == pytest.approx(1114.6477 + committed_pod, abs=1e-4)
        rows_owed = [u for u in pos["unposted_sessions"] if u["pod_id"] == "podP"]
        if owed is None:
            assert rows_owed == []
        else:
            assert len(rows_owed) == 1 and rows_owed[0]["usd"] == pytest.approx(owed, abs=1e-4)
            assert rows_owed[0]["state"] == state and rows_owed[0]["recorded_usd"] == RECORDED
            assert rows_owed[0]["posted_usd"] == pytest.approx(sum(rows), abs=1e-4)
    assert SE.live_position(root, snapshot=_snap(rows))["committed_usd"] == pytest.approx(1114.6477 + committed_pod,
                                                                                       abs=1e-4)


def test_past_the_window_the_bill_is_the_charge(tmp_path):
    root = _repo(tmp_path)
    later = NOW + timedelta(hours=MG.POSTING_WINDOW_HOURS + 1)
    pos = MG.position(root, snapshot=_snap([5.7772, 9.4433], now=later), now=later)
    assert pos["committed_usd"] == pytest.approx(1114.6477 + 15.2205, abs=1e-4) and pos["unposted_sessions"] == []
    assert [(u["pod_id"], u["state"]) for u in pos["never_posted_sessions_not_counted"]] == [("podP", "partially posted")]


def test_a_partly_posted_session_makes_the_next_issue_refuse_when_the_cap_is_short(tmp_path):
    """The real shared issuer (`SE.issue`, the funding checks every study's issue runs): a request that fits only if
    the unposted tail is forgotten is refused, and no artifact is written."""
    root = _repo(tmp_path)
    snap = _snap([5.7772, 9.4433])
    old_rule_remaining = round(CAP - (1114.6477 + 15.2205), 4)          #: what the pre-fix position left
    remaining = round(CAP - (1114.6477 + RECORDED), 4)
    request = round(remaining + 0.5, 2)                                  #: between the two
    assert remaining < request <= old_rule_remaining
    study = SE.Study(key="T", plan_id="t", logs=Path("logs/stages/stage-x/t"), grant=Path("logs/stages/stage-x/t/budget/approvals/t_grant.json"),
                     proposal=Path("logs/stages/stage-x/t/plans/proposal.json"), identity_files=(), scripts=(),
                     wire_schema="aadistill.t.authorization/v1")
    with pytest.raises(AuthorizationError, match="does not fit") as e:
        SE.issue(study, "r_next", expected_usd=1.0, hard_cap_usd=request, root=root, snapshot=snap)
    assert f"${remaining} the ${CAP}" in str(e.value)
    assert not (root / study.authorization_path("r_next")).exists()
    assert not SE.funding_problems(remaining - 0.5, SE.grant(study, root), {"remaining_usd": 50.0},
                                   SE.live_position(root, snapshot=snap))


def test_campaign_subruns_owe_the_unposted_tail_once_per_pod(tmp_path):
    d = tmp_path / "logs/stages/stage-x/exp/validations/v/v1"
    d.mkdir(parents=True)
    end = (NOW - timedelta(hours=1)).isoformat()
    subs = [{"subrun_id": "a", "pod_id": "p", "cost_usd": 1.0, "teardown_confirmed": True, "ended_utc": end},
            {"subrun_id": "b", "pod_id": "p", "cost_usd": 0.8, "teardown_confirmed": True, "ended_utc": end},
            {"subrun_id": "c", "pod_id": "q", "cost_usd": 0.5, "teardown_confirmed": True, "ended_utc": end},
            {"subrun_id": "d", "pod_id": "r", "cost_usd": 0.5, "teardown_confirmed": True, "ended_utc": end}]
    (d / "campaign.json").write_text(json.dumps({"schema": PP.CAMPAIGN_SCHEMA, "campaign_id": "t", "subruns": subs}))
    out = PP.campaign_subruns(tmp_path, posted={"p": 0.4, "q": 0.5, "r": 0.9}, now=NOW)
    assert [(r["pod_id"], r["usd"], r["state"]) for r in out["unposted"]] == [("p", 0.6, "partially posted")]
    out = PP.campaign_subruns(tmp_path, posted={}, now=NOW)
    assert sorted((r["pod_id"], r["usd"]) for r in out["unposted"]) == [("p", 1.0), ("q", 0.5), ("r", 0.5)]


#: mos_numerics_20261226_165432: three draws, each released with confirmation before the next; one recorded cost
#: (from the first create to the last teardown) covers all three
DRAWS = {"podA": 0.0367, "podB": 0.0073, "podC": 0.0684}
REC3 = 0.123


def _multi(tmp_path: Path) -> Path:
    root = _repo(tmp_path)
    run = root / "logs/stages/stage-y/other/runs/r1"
    (run / "runtime/session.json").write_text(json.dumps({
        "pod_id": "podC", "provider_resource_created": True, "provider_confirms_gone": True,
        "draws": [{"draw": 1, "pod_id": "podA", "release": {"pod_id": "podA", "confirmed_not_billing": True}},
                  {"draw": 2, "pod_id": "podB", "release": {"pod_id": "podB", "confirmed_not_billing": True}}]}))
    (run / "closeout/outcome.json").write_text(json.dumps({"recorded_utc": (NOW - timedelta(minutes=3)).isoformat(),
                                                           "money": {"all_in_usd": REC3}}))
    return root


def _snap_pods(posted: dict, *, now=NOW, other=1114.6477):
    return {"fetched_utc": now.isoformat(), "networkvolumes": [],
            "pods": [{"podId": "older", "amount": other}] + [{"podId": k, "amount": v} for k, v in posted.items()],
            "account": {"balance_known": True, "resources_known": True, "under_balance": False, "pods": [],
                        "network_volumes": [], "client_balance_usd": 95.0, "current_spend_per_hr": 0.0}}


def test_an_attempts_pods_are_every_pod_its_record_attributes_once():
    sess = {"pod_id": "podC", "draws": [{"pod_id": "podA", "release": {"pod_id": "podA"}},
                                        {"pod_id": "podB", "release": {"pod_id": "podB"}}],
            "extra_resources": [{"pod_id": "podX"}, {"pod_id": "podA"}]}
    assert MG.attempt_pods(sess) == ["podC", "podA", "podB", "podX"]
    assert MG.attempt_pods({"pod_id": "podP"}) == ["podP"]


@pytest.mark.parametrize("posted, committed_attempt, owed", [
    (DRAWS, REC3, round(REC3 - sum(DRAWS.values()), 4)),          #: every draw posted, the record a little above
    ({"podA": 0.0367, "podB": 0.0073}, REC3, round(REC3 - 0.044, 4)),  #: the last draw not posted yet
    ({"podA": 0.0367, "podB": 0.0073, "podC": 0.0155}, REC3, round(REC3 - 0.0595, 4)),  #: the last one partly
    ({"podA": 0.05, "podB": 0.02, "podC": 0.08}, 0.15, None),      #: the bills above the record: the bills
])
def test_a_multi_draw_attempt_is_counted_once_at_the_larger_of_its_bills_and_its_record(tmp_path, posted,
                                                                                       committed_attempt, owed):
    """2026-12-26: the position offset a session's record against its LAST pod's bill alone, while the earlier draws'
    bills were in the total too -- $0.0440 counted twice for mos_numerics_20261226_165432. Every pod the record
    attributes offsets it now, each once; the provider's rows and the session's record are unchanged."""
    root = _multi(tmp_path)
    for pos in (MG.position(root, snapshot=_snap_pods(posted)), PP.position(root, snapshot=_snap_pods(posted))):
        assert pos["committed_usd"] == pytest.approx(1114.6477 + committed_attempt, abs=1e-4)
        assert pos["provider_billed_pods_usd"] == pytest.approx(1114.6477 + sum(posted.values()), abs=1e-4)
        rows = pos["unposted_sessions"]
        if owed is None:
            assert rows == []
        else:
            assert len(rows) == 1 and rows[0]["usd"] == pytest.approx(owed, abs=1e-4)
            assert set(rows[0]["attempt_pods"]) == {"podC", "podA", "podB"}
            assert rows[0]["state"] == "partially posted"


def test_a_pod_outside_the_attempt_never_offsets_it_and_an_expected_pod_skips_it(tmp_path):
    root = _multi(tmp_path)
    #: another run's pod posted: it is that run's (here: none), never this attempt's offset
    pos = MG.position(root, snapshot=_snap_pods({"podA": 0.0367, "podZ": 0.5}))
    row = [u for u in pos["unposted_sessions"] if u["pod_id"] == "podC"][0]
    assert row["usd"] == pytest.approx(REC3 - 0.0367, abs=1e-4)
    #: a caller that owns one of the attempt's pods as live skips the attempt, as for its own pod
    pos = MG.position(root, snapshot=_snap_pods({"podA": 0.0367}), expect_pods=("podA",))
    assert [u for u in pos["unposted_sessions"] if u["pod_id"] == "podC"] == []
