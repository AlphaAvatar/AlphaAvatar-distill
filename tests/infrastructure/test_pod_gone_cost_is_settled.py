"""A created resource's cost is recorded on EVERY path out of a session, once (maintainer brief 2026-12-29).

`moi_train_20261228_193605`'s pod was deleted by the operator; the runner read POD_GONE and left through
`finish_emergency`, which -- unlike `teardown_now` -- wrote no ``cost``. The closeout then booked the run at an
unknown cost and $18.61 had to be reconstructed by hand. `SessionRunner.settle_cost` is now the one settlement:
an orderly teardown, a resource gone without one, a launcher error; a repeated closeout changes nothing; a runtime
that cannot be known is booked at the authorization's hard cap, never at zero; and the provider's later posting is
reconciled by the existing per-pod rule (`mixed_governance.position`). The incident's own record is not rewritten.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/stages/stage-0/calibration_volume"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

from aadistill.infrastructure import session_runner as SR  # noqa: E402
from aadistill.infrastructure.provider import PodState, SimulatedProvider  # noqa: E402

PRICE = 2.18
HARD_CAP = 63.53


class _Provider(SimulatedProvider):
    """`SimulatedProvider` whose answers are scripted per call: a PodState or an error string."""

    def __init__(self, pod_id: str, answers):
        super().__init__(pod_id)
        self.answers = list(answers)

    def get(self, pod_id: str) -> PodState:
        self.calls.append("get")
        a = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(a, str):
            return PodState(pod_id=pod_id, exists=True, error=a)
        return a


def _runner(tmp_path, *, provider=None, start_minutes_ago: float | None = 120.0, price: float | None = PRICE):
    r = SR.SessionRunner.__new__(SR.SessionRunner)
    r.ev = {"timeline": []}
    r.said = []
    r.say = r.said.append
    r.saves = 0

    def save():
        r.saves += 1
    r.save = save
    r.scr = tmp_path
    r.pod_id = "pod_x"
    r.start_epoch = 0.0 if start_minutes_ago is None else time.time() - start_minutes_ago * 60
    r.price = price
    r.a = SimpleNamespace(max_price=2.40)
    r.auth = SimpleNamespace(hard_cap_usd=HARD_CAP)
    r.plan = SimpleNamespace(hard_terminate_minutes=1500.0, hard_terminate_usd=54.5)
    r.spec = SimpleNamespace(artifacts=SimpleNamespace(event_streams=lambda ctx: ()))
    r.context = lambda **kw: None
    r.provider = provider or _Provider("pod_x", [PodState(pod_id="pod_x", exists=False)])
    r.released = []

    def release(pod_id, why):
        r.released.append((pod_id, why))
        return {"pod_id": pod_id, "why": why, "remove_returncode": 0, "exists": False, "desired_status": None,
                "billing": False, "confirmed_not_billing": True, "confirmation_required": True}
    r.release_and_confirm = release
    return r


def _gone(r, minutes_ago: float, *, exists: bool = False, last_billing_minutes_ago: float | None = None):
    """What the poll loop records when it reads the pod not billing ``minutes_ago``."""
    now = time.time()
    r.ev["pod_gone_observed"] = {"utc": "x", "epoch": now - minutes_ago * 60, "exists": exists,
                                 "desired_status": "TERMINATED",
                                 "last_billing_seen_epoch": (None if last_billing_minutes_ago is None
                                                             else now - last_billing_minutes_ago * 60)}


def test_an_orderly_teardown_settles_the_cost(tmp_path):
    r = _runner(tmp_path)
    r.teardown_now("gate passed")
    c = r.ev["cost"]
    assert c["basis"] == "teardown" and c["settled"] is True and c["status"] == "PROVISIONAL_UNTIL_POSTED"
    assert c["elapsed_minutes"] == pytest.approx(120.0, abs=0.1)
    assert c["actual_usd"] == pytest.approx(120.0 / 60 * PRICE, abs=0.01)
    assert c["within_authorization"] is True and r.ev["provider_confirms_gone"] is True


def test_an_external_deletion_enters_the_money_at_the_moment_it_was_seen(tmp_path):
    """THE DEFECT: POD_GONE left with no ``cost``. Now the closeout books it, from the start to the first poll that
    saw it not billing (the upper bound of its end) -- not to whenever the closeout happens to run."""
    r = _runner(tmp_path)
    _gone(r, minutes_ago=20.0, last_billing_minutes_ago=21.0)
    SR.SessionRunner.finish_emergency(r)
    c = r.ev["cost"]
    assert c["basis"] == "pod_gone_observed" and c["settled"] is True
    assert c["elapsed_minutes"] == pytest.approx(100.0, abs=0.1)           #: 120 min ago to 20 min ago
    assert c["actual_usd"] == pytest.approx(100.0 / 60 * PRICE, abs=0.01)
    assert c["end_bounds"]["lower_utc"] < c["end_bounds"]["upper_utc"]
    assert r.ev["provider_confirms_gone"] is True and r.released == []      #: nothing left to delete
    assert r.ev["teardown_gate"]["allowed"] is True


def test_the_old_emergency_path_recorded_no_cost(tmp_path):
    """Non-vacuity: without the settlement call (the shape before 2026-12-29) the record has no cost."""
    r = _runner(tmp_path)
    _gone(r, minutes_ago=20.0)
    r.close_gone_resource = lambda: None
    SR.SessionRunner.finish_emergency(r)
    assert "cost" not in r.ev


def test_a_pod_that_stopped_but_is_still_listed_is_released_then_settled(tmp_path):
    """A stopped pod can still hold billable resources: it is deleted and confirmed like any teardown."""
    r = _runner(tmp_path)
    _gone(r, minutes_ago=5.0, exists=True)
    SR.SessionRunner.finish_emergency(r)
    assert r.released and r.ev["cost"]["basis"] == "teardown"


def test_a_failed_confirmation_read_is_unknown_never_gone(tmp_path, monkeypatch):
    """The provider's reads fail while confirming: the cost is still settled (from the observation), and the record
    does not claim the provider confirmed the pod gone."""
    monkeypatch.setattr(SR.time, "sleep", lambda s: None)
    r = _runner(tmp_path, provider=_Provider("pod_x", ["SimulatedError: control plane unreachable"]))
    _gone(r, minutes_ago=10.0)
    SR.SessionRunner.finish_emergency(r)
    assert r.ev["provider_confirms_gone"] is False
    assert r.ev["final_pod_state"]["read_error"].startswith("SimulatedError")
    assert r.ev["cost"]["elapsed_minutes"] == pytest.approx(110.0, abs=0.1)
    assert r.provider.calls.count("get") == 3                              #: bounded retries, then recorded


def test_a_transient_read_error_then_gone_confirms(tmp_path, monkeypatch):
    monkeypatch.setattr(SR.time, "sleep", lambda s: None)
    r = _runner(tmp_path, provider=_Provider("pod_x", ["SimulatedError: timeout",
                                                        PodState(pod_id="pod_x", exists=False)]))
    _gone(r, minutes_ago=10.0)
    SR.SessionRunner.finish_emergency(r)
    assert r.ev["provider_confirms_gone"] is True


def test_a_poll_error_is_never_read_as_pod_gone():
    """The poll loop's own guard (unchanged): an unreadable answer counts as billing."""
    assert PodState(pod_id="p", exists=True, error="timeout").billing is True
    assert PodState(pod_id="p", exists=False).billing is False


def test_a_repeated_closeout_never_counts_twice(tmp_path):
    """POD_GONE settled, then a launcher-error teardown and another closeout: the first settlement stands."""
    r = _runner(tmp_path)
    _gone(r, minutes_ago=20.0)
    SR.SessionRunner.finish_emergency(r)
    first = dict(r.ev["cost"])
    r.teardown_now("launcher error")
    r.settle_cost("teardown")
    c = r.ev["cost"]
    assert c["actual_usd"] == first["actual_usd"] and c["basis"] == "pod_gone_observed"
    assert [x["basis"] for x in c["repeated_settlements"]] == ["teardown", "teardown"]


def test_an_unknown_runtime_is_booked_at_the_hard_cap_never_zero(tmp_path):
    """A created resource with no recorded start: its runtime cannot be known, so the record carries the
    authorization's hard cap, which only the provider's bill can replace."""
    r = _runner(tmp_path, start_minutes_ago=None)
    _gone(r, minutes_ago=1.0)
    SR.SessionRunner.finish_emergency(r)
    c = r.ev["cost"]
    assert c["status"] == "UNKNOWN_RUNTIME_BOUNDED_BY_CAP" and c["actual_usd"] == HARD_CAP
    assert c["elapsed_minutes"] == 1500.0


def test_no_price_read_books_the_priced_ceiling(tmp_path):
    r = _runner(tmp_path, price=None)
    r.teardown_now("gate passed")
    assert r.ev["cost"]["actual_usd"] == pytest.approx(120.0 / 60 * 2.40, abs=0.01)
    assert r.ev["cost"]["price_basis"].startswith("the priced ceiling")


# ---- the provider's posting reconciles the record (the existing rule) -------------------------------------------

def _repo(tmp_path, cost: dict, *, ended_hours_ago: float = 1.0) -> Path:
    from mixed_governance import GRANT
    root = tmp_path / "repo"
    (root / GRANT).parent.mkdir(parents=True)
    (root / GRANT).write_text(json.dumps({"project_cumulative_cap_usd": 100.0}))
    run = root / "logs/stages/stage-9/x/runs/r1"
    (run / "runtime").mkdir(parents=True)
    (run / "runtime/session.json").write_text(json.dumps({
        "pod_id": "pod_x", "provider_resource_created": True, "provider_confirms_gone": True, "cost": cost}))
    return root


def _snapshot(posted: float | None) -> dict:
    rows = [] if posted is None else [{"podId": "pod_x", "amount": posted, "time": "2026-12-29 00:00:00"}]
    return {"fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pods": rows, "networkvolumes": [],
            "account": {"balance_known": True, "resources_known": True, "under_balance": False, "pods": [],
                        "network_volumes": [], "client_balance_usd": 50.0}}


@pytest.mark.parametrize("posted,want", [(None, 3.6333), (1.20, 3.6333), (4.10, 4.10)])
def test_a_late_posting_is_reconciled_per_pod_by_the_larger(tmp_path, posted, want):
    """Unposted: the record counts; partly posted: the bill plus the record's tail (the record in all); posted above
    the record: the bill. Committed never falls below either."""
    import mixed_governance as MG
    r = _runner(tmp_path)
    _gone(r, minutes_ago=20.0)
    SR.SessionRunner.finish_emergency(r)
    root = _repo(tmp_path, r.ev["cost"])
    pos = MG.position(root, snapshot=_snapshot(posted))
    assert pos["committed_usd"] == pytest.approx(want, abs=0.01)


def test_an_unknown_cost_keeps_the_budget_closed(tmp_path):
    """Before the bill posts, an unknown runtime holds the hard cap against the project cap: the remainder shrinks
    by the cap, never by zero."""
    import mixed_governance as MG
    r = _runner(tmp_path, start_minutes_ago=None)
    _gone(r, minutes_ago=1.0)
    SR.SessionRunner.finish_emergency(r)
    pos = MG.position(_repo(tmp_path, r.ev["cost"]), snapshot=_snapshot(None))
    assert pos["committed_usd"] == pytest.approx(HARD_CAP) and pos["project_remaining_usd"] == pytest.approx(
        100.0 - HARD_CAP)


def test_a_record_with_no_cost_still_refuses_the_position(tmp_path):
    """The guard the settlement makes unnecessary is kept: an unposted pod whose session records no cost refuses."""
    import mixed_governance as MG
    from aadistill.governance.authorization import AuthorizationError
    root = _repo(tmp_path, {})
    sess = root / "logs/stages/stage-9/x/runs/r1/runtime/session.json"
    d = json.loads(sess.read_text())
    d.pop("cost")
    sess.write_text(json.dumps(d))
    with pytest.raises(AuthorizationError, match="records no cost"):
        MG.position(root, snapshot=_snapshot(None))
