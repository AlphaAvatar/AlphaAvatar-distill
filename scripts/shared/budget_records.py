"""Where budget records live, and the one way to find them.

Since 2026-12-02 an experiment's money records live in its own directory (the maintainer's brief of that day):

    logs/stages/stage-<n>/<experiment>/budget/      (a family member: logs/stages/stage-<n>/families/<x>/budget/;
                                                     a stage-neutral validation: logs/shared/validations/<v>/budget/)
        approvals/        grants and issued authorizations (consumed artifacts: never edited, never re-issued)
        applications/     requests and forecasts (not grants)
        provider/         provider billing snapshots this experiment fetched or settled (account-wide by nature)
        reconciliations/  teardown reconciliations it wrote
        audits/           accounting audits it ran
        decisions.md      its decision records
        ledger.md         historical hand-kept cost entries (no new ones: a run's cost is its closeout)
        README.md         what is here (rendered: scripts/maintenance/consolidation/render_budget_index.py)

`logs/budget.md` is the root index: rules, where each experiment's records are, and a project position RENDERED
from `shared.project_position`. It is not a source: no issuer reads a figure from it.

`logs/budget/` no longer exists. A record written before the move names the path it had then; `resolve` follows
`logs/index.json :: historical_paths` from such a name to the file now, and REFUSES a name under the dissolved
directory that the map does not move or whose target is missing -- an unresolved budget record is never read as
absent, zero or open. Writers call `refuse_legacy` so nothing is written back under the old directory.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LEGACY = "logs/budget"
#: the directories that own budget records: every experiment of every stage, and each stage-neutral validation
OWNER_GLOBS = ("logs/stages/stage-*/*", "logs/stages/stage-*/families/*", "logs/shared/validations/*")
SUBDIRS = ("approvals", "applications", "provider", "reconciliations", "audits")


class BudgetRecordError(RuntimeError):
    """A budget record that cannot be located: refused, never read as absent."""


def owners(root: Path = REPO) -> list[Path]:
    """Every owner directory holding a ``budget/`` directory, sorted."""
    root = Path(root)
    return sorted(p for g in OWNER_GLOBS for p in root.glob(g) if (p / "budget").is_dir())


def budget_dir(owner: Path | str, root: Path = REPO) -> Path:
    """``<owner>/budget``; ``owner`` is a logs directory (repo-relative or absolute)."""
    p = Path(owner)
    return (p if p.is_absolute() else Path(root) / p) / "budget"


def files(sub: str, root: Path = REPO, pattern: str = "*.json") -> list[Path]:
    """Every ``<owner>/budget/<sub>/<pattern>`` across owners, sorted by path."""
    if sub not in SUBDIRS:
        raise BudgetRecordError(f"{sub!r} is not one of {SUBDIRS}")
    root = Path(root)
    return sorted(q for o in owners(root) for q in (o / "budget" / sub).glob(pattern) if q.is_file())


def approvals(root: Path = REPO) -> list[Path]:
    return files("approvals", root)


def reconciliations(root: Path = REPO) -> list[Path]:
    return files("reconciliations", root)


def provider_snapshots(root: Path = REPO) -> list[Path]:
    return files("provider", root)


#: every decision-record file: an owner's ``budget/decisions.md``, a stage's ``history/decisions.md`` (no single
#: experiment of the stage owns the entry), the project-wide and the maintenance logs (owned by no stage)
DECISION_GLOBS = ("logs/stages/stage-*/*/budget/decisions.md", "logs/stages/stage-*/families/*/budget/decisions.md",
                  "logs/shared/validations/*/budget/decisions.md",
                  "logs/stages/stage-*/history/decisions.md", "logs/shared/decisions.md", "logs/maintenance/decisions.md")


def decision_records(root: Path = REPO) -> list[Path]:
    root = Path(root)
    return sorted(q for g in DECISION_GLOBS for q in root.glob(g) if q.is_file())


def has_decision(heading: str, root: Path = REPO) -> bool:
    """Whether some decision record carries ``## <heading>`` (a record cited by its date and title, wherever the
    entry lives now)."""
    want = f"## {heading}"
    return any(want in q.read_text().splitlines() for q in decision_records(root))


def is_legacy(rel: str) -> bool:
    r = str(rel).replace("\\", "/").lstrip("./")
    return r == LEGACY or r.startswith(LEGACY + "/")


def resolve(rel: str, root: Path = REPO) -> str:
    """``rel`` as it is addressed now. A path outside the dissolved ``logs/budget/`` is returned unchanged; one
    inside it must be moved by ``historical_paths`` to a file that exists, or this refuses."""
    from shared.run_layout import resolve_historical
    if not is_legacy(rel):
        return rel
    new = resolve_historical(rel, Path(root))
    if is_legacy(new):
        raise BudgetRecordError(f"{rel}: under the dissolved logs/budget/ and not moved by logs/index.json :: "
                                "historical_paths")
    if not (Path(root) / new).exists():
        raise BudgetRecordError(f"{rel} -> {new}: the moved budget record is missing")
    return new


def refuse_legacy(path: Path | str, root: Path = REPO) -> Path:
    """A writer's guard: ``path`` unless it lies under the dissolved ``logs/budget/``."""
    p = Path(path)
    try:
        rel = (p.resolve() if p.is_absolute() else (Path(root) / p).resolve()).relative_to(Path(root).resolve())
    except ValueError:
        return p
    if is_legacy(rel.as_posix()):
        raise BudgetRecordError(f"{rel}: logs/budget/ was dissolved on 2026-12-02; write the record into its "
                                "experiment's budget/ directory")
    return p


__all__ = ["BudgetRecordError", "DECISION_GLOBS", "LEGACY", "OWNER_GLOBS", "SUBDIRS", "approvals", "budget_dir",
           "decision_records", "files", "has_decision", "is_legacy", "owners", "provider_snapshots", "reconciliations",
           "refuse_legacy", "resolve"]
