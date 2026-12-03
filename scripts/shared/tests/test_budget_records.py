"""`shared.budget_records`: where budget records live since 2026-12-02, and what refuses.

Each experiment keeps its budget records in its own ``budget/``; the old ``logs/budget/`` is gone. These pin the
discovery (every grant, reconciliation and snapshot across owners), the resolution of a pre-move path through
``logs/index.json :: historical_paths`` (refusing an unmoved or missing one -- never read as absent or zero), the
writers' guard, and the two shared readers that moved with it: the project cap (`derive_budget.latest_project_cap`)
and the teardown reconciliations (`project_position.reconciled_teardowns`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
for _p in ("src", "scripts"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

from shared import budget_records as BR  # noqa: E402


def _tree(root: Path) -> Path:
    for owner in ("logs/stages/stage-1/a", "logs/stages/stage-2/b", "logs/shared/validations/c"):
        (root / owner / "budget/approvals").mkdir(parents=True)
    (root / "logs/stages/stage-1/a/budget/approvals/a_grant.json").write_text(json.dumps(
        {"status": "granted", "project_cumulative_cap_usd": 10.0, "granted_utc": "2026-01-01T00:00:00Z"}))
    (root / "logs/stages/stage-2/b/budget/approvals/b_grant.json").write_text(json.dumps(
        {"status": "granted", "project_cumulative_cap_usd": 12.0, "granted_utc": "2026-02-01T00:00:00Z"}))
    (root / "logs/shared/validations/c/budget/approvals/c_auth.json").write_text("{}")
    (root / "logs/stages/stage-1/a/budget/provider").mkdir()
    (root / "logs/stages/stage-1/a/budget/provider/snap.json").write_text("{}")
    (root / "logs/stages/stage-1/nobudget").mkdir(parents=True)
    (root / "logs/index.json").write_text(json.dumps({"historical_paths": {"map": {
        "logs/budget/provider/snap.json": "logs/stages/stage-1/a/budget/provider/snap.json",
        "logs/budget/provider/gone.json": "logs/stages/stage-1/a/budget/provider/gone.json"}}}))
    return root


def test_every_owner_s_records_are_found_and_nothing_else(tmp_path):
    root = _tree(tmp_path)
    assert [p.relative_to(root).as_posix() for p in BR.owners(root)] == [
        "logs/shared/validations/c", "logs/stages/stage-1/a", "logs/stages/stage-2/b"]
    assert [p.name for p in BR.approvals(root)] == ["c_auth.json", "a_grant.json", "b_grant.json"]
    assert [p.name for p in BR.provider_snapshots(root)] == ["snap.json"]
    assert BR.reconciliations(root) == []
    with pytest.raises(BR.BudgetRecordError):
        BR.files("ledgers", root)


def test_a_pre_move_path_resolves_forward_or_refuses(tmp_path):
    root = _tree(tmp_path)
    assert BR.resolve("logs/stages/stage-1/a/budget/provider/snap.json", root) == \
        "logs/stages/stage-1/a/budget/provider/snap.json"
    assert BR.resolve("logs/budget/provider/snap.json", root) == "logs/stages/stage-1/a/budget/provider/snap.json"
    with pytest.raises(BR.BudgetRecordError, match="missing"):
        BR.resolve("logs/budget/provider/gone.json", root)              #: moved, but the bytes are not there
    with pytest.raises(BR.BudgetRecordError, match="not moved"):
        BR.resolve("logs/budget/approvals/never_mapped.json", root)      #: unmapped: refused, never read as absent


def test_nothing_is_written_under_the_dissolved_directory(tmp_path):
    with pytest.raises(BR.BudgetRecordError, match="dissolved"):
        BR.refuse_legacy(tmp_path / "logs/budget/approvals/x_grant.json", tmp_path)
    with pytest.raises(BR.BudgetRecordError):
        BR.refuse_legacy("logs/budget", tmp_path)
    ok = tmp_path / "logs/stages/stage-1/a/budget/approvals/x_grant.json"
    assert BR.refuse_legacy(ok, tmp_path) == ok


def test_a_decision_is_found_wherever_its_entry_lives(tmp_path):
    (tmp_path / "logs/stages/stage-1/a/budget").mkdir(parents=True)
    (tmp_path / "logs/stages/stage-1/a/budget/decisions.md").write_text("# a\n\n## 2026-01-01 — Something decided\n")
    (tmp_path / "logs/maintenance").mkdir(parents=True)
    (tmp_path / "logs/maintenance/decisions.md").write_text("## 2026-01-02 — Cleanup\n")
    assert BR.has_decision("2026-01-01 — Something decided", tmp_path)
    assert BR.has_decision("2026-01-02 — Cleanup", tmp_path)
    assert not BR.has_decision("2026-01-03 — Nothing", tmp_path)


def test_the_project_cap_is_the_newest_grant_s_across_owners_and_a_broken_grant_refuses(tmp_path):
    from maintenance.consolidation import derive_budget as DB
    root = _tree(tmp_path)
    got = DB.latest_project_cap(root, None)
    assert got["cap_usd"] == 12.0 and got["owner"] == "logs/stages/stage-2/b/budget/approvals/b_grant.json"
    (root / "logs/stages/stage-1/a/budget/approvals/broken_grant.json").write_text("{not json")
    with pytest.raises(SystemExit, match="does not parse"):
        DB.latest_project_cap(root, None)


def test_a_same_day_raise_is_ordered_by_the_cap_it_replaces(tmp_path):
    """Two decisions on one UTC day: the earlier grant states $12, a later one raises it to $15 and records the $12 it
    replaces -- the reader takes $15. Same-day caps that no recorded replacement orders still refuse."""
    from maintenance.consolidation import derive_budget as DB
    root = _tree(tmp_path)
    d = root / "logs/stages/stage-2/b/budget/approvals"
    (d / "b2_grant.json").write_text(json.dumps({"status": "granted", "project_cumulative_cap_usd": 15.0,
                                                 "project_cap_before_usd": 12.0, "granted_utc": "2026-02-01"}))
    got = DB.latest_project_cap(root, None)
    assert got["cap_usd"] == 15.0 and got["owner"].endswith("b2_grant.json")
    (d / "b3_grant.json").write_text(json.dumps({"status": "granted", "project_cumulative_cap_usd": 13.0,
                                                 "granted_utc": "2026-02-01"}))       #: a third cap, unordered
    with pytest.raises(SystemExit, match="different project caps"):
        DB.latest_project_cap(root, None)


def test_a_reconciliation_follows_its_pre_move_snapshot_path_and_refuses_an_unmapped_one(tmp_path):
    from shared import project_position as PP
    root = _tree(tmp_path)
    snap = root / "logs/stages/stage-1/a/budget/provider/snap.json"
    snap.write_text(json.dumps({"fetched_utc": "2026-01-01T00:00:00+00:00",
                                "account": {"resources_known": True, "pods": []}, "pods": [], "networkvolumes": []}))
    d = root / "logs/stages/stage-2/b/budget/reconciliations"
    d.mkdir(parents=True)
    doc = {"schema": PP.RECONCILIATION_SCHEMA, "teardowns": [{"pod_id": "p1"}],
           "snapshot": {"path": "logs/budget/provider/snap.json", "sha256": PP._sha256(snap)}}
    (d / "r.json").write_text(json.dumps(doc))
    assert set(PP.reconciled_teardowns(root)) == {"p1"}
    doc["snapshot"]["path"] = "logs/budget/provider/unmapped.json"
    (d / "r.json").write_text(json.dumps(doc))
    with pytest.raises(PP.AuthorizationError, match="not moved"):
        PP.reconciled_teardowns(root)


def test_the_repository_has_no_logs_budget_and_its_index_is_current():
    """The dissolved directory stays gone (no directory, no link); every pre-move path the map names exists; the
    root index and every owner's README are what the renderer would write now."""
    assert not (REPO / "logs/budget").exists() and not (REPO / "logs/budget").is_symlink()
    table = json.loads((REPO / "logs/index.json").read_text())["historical_paths"]["map"]
    moved = {k: v for k, v in table.items() if BR.is_legacy(k)}
    assert moved and all((REPO / v).exists() for v in moved.values()), [k for k, v in moved.items()
                                                                       if not (REPO / v).exists()]
    from maintenance.consolidation import render_budget_index as RBI
    stale = [rel for rel, body in RBI.pages(REPO).items()
             if not (REPO / rel).is_file() or (REPO / rel).read_text() != body]
    assert not stale, f"re-render: render_budget_index.py --write ({stale[:4]})"
