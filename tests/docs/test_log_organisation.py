"""The cleanup's behaviours, exercised rather than asserted about.

Each test here runs the thing it checks: the budget deriver against the real
records, the relocator's planner against the real tree, the index builder over
both layouts, the link resolver over every document. A test that asserted "the
file exists" or "the string is in the README" would have passed on every defect
this cleanup fixed — the index counted the wrong set, the deriver divided the
wrong balance, and the README named the wrong directory, all while existing.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))


def load(rel: str) -> dict:
    return json.loads((REPO / rel).read_text())


#: The one tracked `logs/` file the SWEEP ITSELF removes while it runs.
#:
#: `record_pod_environment.py` stashes the readiness record it is about to
#: replace, because the suite it runs contains the two tests that verify that
#: record and they would otherwise assert a stale artifact against the tree being
#: swept. That is deliberate, documented, and exactly one file.
#:
#: Counting it as a partial tree is what made 23 tests below SKIP in the
#: launch-bound sweep and RUN on the pod. They passed there, so it cost nothing
#: this time — but a sweep that certifies a skip set the pod does not reproduce
#: has not certified the pod, and attempt 5 lost a grant to that exact shape.
STASHED_BY_THE_SWEEP = "/governance/readiness.json"


def _missing_tracked_logs() -> list[str]:
    """Tracked `logs/` files that are not on disk right now, EXCLUDING that one.

    A pod receives a STAGED subset of the repository, and the pod-environment
    simulator models that by moving the rest aside. Anything here that reads the
    `logs/` tree as a whole -- the catalog renderer, the relocation record --
    describes a different tree there, and three of these tests failed inside the
    sweep for exactly that reason. On a paid pod that is a CPU-gate failure.

    The condition is OBSERVED, not flagged: git says what should be present and
    the filesystem says what is. A `skipif` keyed on a simulator variable would
    be inverted on the pod, which does not set it -- this repository has already
    lost a session to that.
    """
    out = subprocess.run(["git", "ls-files", "logs"], cwd=REPO,
                         capture_output=True, text=True, check=True).stdout.split()
    return [f for f in out
            if not (REPO / f).exists() and not f.endswith(STASHED_BY_THE_SWEEP)]


#: Applied to the tests that read the tree as a whole. The rest run everywhere.
#:
#: The reason NAMES the files. A fixed string told the attempt-14 sweep record
#: that 23 tests skipped because the tree was partial, and nothing anywhere said
#: which file was missing — the diagnosis took a JUnit from a deleted pod and a
#: read of the sweep driver.
_MISSING_NOW = _missing_tracked_logs()
needs_whole_tree = pytest.mark.skipif(
    bool(_MISSING_NOW),
    reason=("the logs/ tree is partially staged, so a check that reads it as a "
            f"whole would describe a different tree: {len(_MISSING_NOW)} tracked "
            f"file(s) absent, e.g. {_MISSING_NOW[:3]}"))


# --- the four balances -----------------------------------------------------

class TestTheBudgetIsDerivedNotRestated:
    @pytest.fixture(scope="class")
    def derived(self):
        from maintenance.consolidation.derive_budget import derive
        return derive(REPO)

    def test_the_fundable_count_divides_the_formal_allowance(self, derived):
        """Not the package balance. The engineering allowance cannot pay for a
        formal probe, and dividing the package total by the ceiling is what
        produced a count one too high in four documents at once.

        The count is CLAMPED at zero. This test asserted the bare
        `int(formal // ceiling)` and went red when the formal allowance first
        went negative, which made `floor(-0.9492 / 30)` = -1: not a smaller
        number of fundable sessions but a category error that reads like one.
        The clamp hides nothing -- the overspend is asserted below, from the
        field that names it -- and the property this test exists for, that the
        NUMERATOR is the formal remaining and never the package balance, is
        checked against a positive numerator too.
        """
        formal = derived["formal"]["remaining_usd"]
        ceiling = derived["per_session_ceiling_usd"]
        assert derived["full_ceiling_sessions_fundable"] == max(
            0, int(formal // ceiling))

        #: A negative balance must be REPORTED, not merely clamped away.
        over = derived["formal_allowance_exceeded_by_usd"]
        if formal < 0:
            assert over == round(-formal, 4), (
                "the formal allowance is exceeded and the deriver does not say "
                f"by how much: remaining {formal}, exceeded_by {over}")
            assert derived["full_ceiling_sessions_fundable"] == 0
        else:
            assert over == 0.0

        #: AND THE NUMERATOR IS THE FORMAL BALANCE, NOT THE PACKAGE ONE.
        #: This was `if the two counts differ: assert fundable < package_count`,
        #: which only bites while the package balance is at least one ceiling
        #: larger. Both balances are now near zero, so that comparison became
        #: `0 < 0` and failed for a reason unrelated to the substitution it
        #: guards. Asserted directly instead: whatever the balances happen to
        #: be, the count must be the FORMAL one.
        package = derived["package"]["remaining_usd"]
        assert derived["full_ceiling_sessions_fundable"] == max(
            0, int(formal // ceiling)), "the count is not the formal quotient"
        if int(package // ceiling) > max(0, int(formal // ceiling)):
            assert derived["full_ceiling_sessions_fundable"] < int(
                package // ceiling), (
                    "the fundable count matches what the PACKAGE balance would "
                    "give; that substitution is the defect this test exists for")
        else:
            #: STRUCTURAL, and only because the numeric check provably cannot
            #: discriminate here. Both balances now floor to the same count --
            #: formal -0.9492 and package 0.9903 both give 0 -- so substituting
            #: one for the other produces an identical output and every
            #: value-level assertion passes. Verified by mutation: swapping the
            #: numerator in the deriver left the checks above green. When two
            #: numbers cannot be driven apart, the only honest guard is to ask
            #: which one the code reads.
            import ast as _ast

            src = (REPO / "scripts/maintenance/consolidation/derive_budget.py").read_text()
            tree = _ast.parse(src)
            expr = None
            for node in _ast.walk(tree):
                if (isinstance(node, _ast.keyword)
                        or not isinstance(node, _ast.Dict)):
                    continue
                for key, value in zip(node.keys, node.values):
                    if (isinstance(key, _ast.Constant)
                            and key.value == "full_ceiling_sessions_fundable"):
                        expr = _ast.unparse(value)
            assert expr is not None, (
                "no `full_ceiling_sessions_fundable` entry found in the "
                "deriver; this guard can no longer see what it checks")
            assert "formal_left" in expr, (
                "the fundable count is not computed from `formal_left`: "
                f"{expr!r}. The engineering allowance cannot pay for a formal "
                "probe, and dividing the PACKAGE balance is what produced a "
                "count one too high in four documents at once.")

    def test_the_limits_do_not_add_up_to_each_other_by_accident(self, derived):
        assert (derived["formal"]["allowance_usd"]
                + derived["engineering"]["allowance_usd"]
                == pytest.approx(derived["package"]["allowance_usd"]))

    def test_the_package_book_agrees_with_the_sessions(self, derived):
        """Each allowance balances against ITS OWN sources, and they sum.

        This asserted `sum(sessions) == package.spent`, which held only while
        the engineering allowance had never been touched. The first engineering
        campaign charged to this package — the C3 batching-refactor CUDA
        validation, `$0.0822` — made it fail, and the arithmetic it was failing
        about was correct: sessions spend the FORMAL allowance and campaigns
        spend the ENGINEERING one, and `package` is their sum. So the check is
        now the three equalities that are actually true, which is strictly more
        than the one it replaced.
        """
        priced = [s for s in derived["sessions"] if s["cost_usd"] is not None]
        assert priced, "no session cost was read at all"
        assert sum(s["cost_usd"] for s in priced) == pytest.approx(
            derived["formal"]["spent_usd"], abs=1e-4)

        charged = [c for c in derived["engineering_campaigns"]
                   if c["attribution"] == "this_package"]
        assert sum(c["cost_usd"] for c in charged) == pytest.approx(
            derived["engineering"]["spent_usd"], abs=1e-4)

        #: The four limits bind SEPARATELY and do not transfer, but the package
        #: is definitionally the two of them together.
        assert (derived["formal"]["spent_usd"]
                + derived["engineering"]["spent_usd"]) == pytest.approx(
                    derived["package"]["spent_usd"], abs=1e-4)

    def test_the_snapshot_carries_what_the_deriver_computes(self, derived):
        """The snapshot may hold the numbers; it may not hold DIFFERENT ones."""
        b = load("logs/state/current.json")["budget"]
        assert b["formal_remaining_usd"] == derived["formal"]["remaining_usd"]
        assert b["engineering_remaining_usd"] == derived["engineering"]["remaining_usd"]
        assert b["full_ceiling_sessions_fundable"] == \
            derived["full_ceiling_sessions_fundable"]
        assert b["package_remaining_usd"] == derived["package"]["remaining_usd"]

        #: `_derived_by` must name a writer that ACTUALLY writes it. It named
        #: `derive_budget.py` while nothing regenerated the block at all, so the
        #: snapshot went on stating a formal remainder `$0.40` too generous
        #: after attempt 14 booked its cost. Pinning the string alone is what
        #: let a claim of derivation stand in for the derivation.
        assert "derive_budget.py" in b["_derived_by"]
        writer = b["_derived_by"].split(",")[0].strip()
        assert (REPO / writer).is_file(), writer
        src = (REPO / writer).read_text()
        assert "full_ceiling_sessions_fundable" in src and "derive_budget" in src, (
            f"{writer} is named as the writer of this block and does not "
            "compute it")

    def test_an_unreadable_session_is_not_read_as_free(self):
        """The deriver reported `$0.0000 spent` against a package that had
        booked `$0.3960`, because the index entry shape it expected was not the
        one on disk. Silence about spend is the dangerous direction."""
        from maintenance.consolidation import derive_budget as m
        entry = {"experiment_id": "phase_c1", "run_id": "attempt10",
                 "components": {"root": "logs/stages/stage-1/phase_c1/runs/attempt10"}}
        assert m._outcome_paths(REPO, entry), (
            "a legacy entry's closeout is unreachable, so its cost would read "
            "as unknown and the package would look unspent")


# --- the index sees every run, in both layouts ------------------------------

class TestTheIndexAccountsForBothLayouts:
    @pytest.fixture(scope="class")
    def index(self):
        return load("logs/index.json")

    def test_by_experiment_totals_reconcile_with_the_entries(self, index):
        """It counted `legacy` while `runs` held legacy + modern, so every
        experiment that had migrated under-reported itself."""
        counted = sum(v["total"] for v in index["counts"]["by_experiment"].values())
        assert counted == len(index["runs"]) + len(index["unrecorded"])

    def test_each_experiment_count_matches_its_own_entries(self, index):
        for exp, c in index["counts"]["by_experiment"].items():
            recorded = sum(1 for r in index["runs"] if r["experiment_id"] == exp)
            unrec = sum(1 for r in index["unrecorded"] if r["experiment_id"] == exp)
            assert (c["recorded"], c["unrecorded"]) == (recorded, unrec), exp

    def test_a_run_in_each_layout_is_found(self, index):
        roots = [r.get("root") or (r.get("components") or {}).get("root") or ""
                 for r in [*index["runs"], *index["unrecorded"]]]
        assert any("/logs/stages/stage-" in r or r.startswith("logs/stages/stage-")
                   for r in roots), "no stage-grouped run found"
        #: There is no `cross-stage/` DIRECTORY: every historical experiment
        #: resolved to exactly one stage. The layout module can still compose
        #: that path (it is a frozen C1 harness member and is not edited to
        #: tidy a directory), so what is asserted is the tree, which is what a
        #: reader navigates -- and that nothing has quietly started writing
        #: there.
        assert not (REPO / "logs/cross-stage").exists()
        assert not any(r.startswith("logs/cross-stage/") for r in roots)


    def test_the_kinds_are_declared_so_an_entry_need_not_be_inferred(self, index):
        for k in ("recorded_run", "prepared_not_executed",
                  "historical_evidence_no_manifest", "legacy_aggregate",
                  "description_only"):
            assert k in index["kinds"], k

    def test_a_prepared_run_is_not_reported_as_a_dead_launcher(self, index):
        """The index's OWN prepared reason, not any `why` containing the word.

        This matched the substring `PREPARED`, which was unambiguous only
        because the index read `classification` alone. Once it read the status
        families too, `phase_c3/attempt70` arrived with
        `PREPARED_NEVER_AUTHORIZED_RETIRED_AT_ZERO` — a closeout stating that a
        chain was prepared and then retired, which is a run that HAS a closeout
        and legitimately holds one. Matching the word made a correct record
        look like a contradiction.

        The reason the index emits for a genuinely prepared-and-unexecuted run
        is a fixed sentence, so that is what this keys on.
        """
        prepared = [r for r in index["unrecorded"]
                    if "only governance inputs are present" in r.get("why", "")]
        assert prepared, (
            "no run is reported as prepared-but-not-executed; if the index "
            "stopped emitting that reason, this test is checking nothing")
        for r in prepared:
            root = REPO / r["root"]
            areas = {p.relative_to(root).parts[0] for p in root.rglob("*")
                     if p.is_file() and len(p.relative_to(root).parts) > 1}
            assert areas == {"governance"}, (
                f"{r['root']} is called prepared but holds {areas}")


# --- entry points point at owners ------------------------------------------

class TestTheEntryPointsResolve:
    def test_every_owner_the_readme_names_exists(self):
        import re
        text = (REPO / "logs/README.md").read_text()
        for target in re.findall(r"\]\(([^)#\s]+)\)", text):
            if target.startswith(("http", "mailto:")):
                continue
            assert (REPO / "logs" / target).exists(), f"logs/README.md -> {target}"

    def test_state_md_names_an_owner_for_every_figure_it_states(self):
        """STATE.md may state a number only beside the thing that owns it.

        The owners are checked as PATHS THAT RESOLVE, not as remembered
        filenames. Pinning the strings `BUDGET_LEDGER.md` and `runs/index.json`
        kept two labels alive for files that had been renamed and moved: the
        test passed while the document named owners that did not exist.
        """
        import re
        p = REPO / "logs/state/current.md"
        text = p.read_text()
        assert "derive_budget.py" in text, (
            "the budget table states figures without naming the deriver")
        for owner in ("../budget.md", "../index.json"):        #: logs/budget/ dissolved 2026-12-02: budget.md indexes the owners
            assert f"]({owner})" in text, f"no owner links to {owner}"
        #: Every label that looks like a path must BE the path it links to.
        for label, target in re.findall(r"\[`([^`]+)`\]\(([^)#\s]+)\)", text):
            if "/" not in label and "." not in label:
                continue
            assert (p.parent / target).resolve().exists(), f"dead link: {target}"
            assert target.endswith(label.rstrip("/")) or label in target, (
                f"label `{label}` does not name its target {target}")


    def test_no_parallel_run_layout_survives(self):
        """`logs/runs/` holds the index, README, stage-scoped runs and
        `unscoped/` — no second `<experiment>/<run>` tree beside them."""
        #: The parallel axes are gone entirely: runs live inside the
        #: experiment that owns them, which lives inside its stage.
        for gone in ("logs/runs", "logs/experiments", "logs/validations"):
            assert not (REPO / gone).exists(), (
                f"{gone} still exists; it was a parallel top-level axis")
        for p in (REPO / "logs/stages").iterdir():
            #: `index.json` is the stage index: which stage each experiment
            #: belongs to, and what each stage is. It sits beside the stages it
            #: describes, the way `logs/index.json` sits beside every run.
            assert p.name in ("README.md", "index.json") or (
                p.is_dir() and p.name.startswith("stage-")), p

    def test_the_readme_is_not_counted_as_a_run_product(self):
        """A directory holding only its own README has not executed."""
        from shared.run_layout import present_roles, layout_for
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            lay = layout_for(Path(t), "exp", "r1", "1")
            lay.create({"evidence": "evidence/e.json"})
            (lay.root / "evidence").mkdir(parents=True, exist_ok=True)
            (lay.root / "evidence" / "README.md").write_text("# describes\n")
            assert present_roles(lay, {"evidence": "evidence/"}) == {}


# --- protected history ------------------------------------------------------

class TestRegisteredEvidenceIsProtected:
    def test_the_relocator_refuses_a_registered_component(self):
        """24 were moved before this guard existed."""
        from maintenance.consolidation.relocate_logs import plan
        p = plan(REPO)
        reasons = {e["path"]: e["reason"] for e in p["exceptions"]}
        index = load("logs/index.json")
        registered = [rel for e in index["runs"]
                      for rel in (e.get("components") or {}).values()]
        #: After log-layout-v1 nothing at all sits loose at `logs/` root, so
        #: the old fixture ("find a registered component there") can no longer
        #: be built. The property is unchanged and is asserted over every
        #: registered component wherever it now lives.
        loose = [r for r in registered if (REPO / r).exists()]
        assert loose, "no registered component exists to check"
        moving = {m["from"] for m in p["moves"]}
        for r in loose:
            #: What matters is that it does not MOVE. Which guard stops it is
            #: an ordering detail -- several apply to the same file, and
            #: demanding one particular reason would fail on a file that is
            #: also read by an executable.
            assert r not in moving, (
                f"{r} is a registered component and the planner would move it")
            #: An object the planner does not even consider is safe by
            #: construction: it is not at `logs/` root, which is all it scans.

    def test_the_link_fixer_will_not_edit_inside_a_registered_directory(self):
        """It edited 15 READMEs there; the digest covers the directory."""
        from maintenance.consolidation.fix_doc_links import protected_dirs, repair
        dirs = protected_dirs(REPO)
        assert dirs, "no registered directories found, so the guard is vacuous"
        r = repair(REPO, write=False)
        assert r["skipped_registered_evidence"], (
            "nothing was skipped, so the guard did not engage")
        for doc in r["fixed"]:
            assert not any(doc["doc"].startswith(d + "/") for d in dirs), doc

    def test_every_registered_component_still_hashes_to_its_record(self):
        from maintenance.architecture.record_run_index import digest_of
        index = load("logs/index.json")
        drift = []
        for e in index["runs"]:
            for role, rel in (e.get("components") or {}).items():
                want = (e.get("component_digests") or {}).get(role)
                if not want:
                    continue
                if digest_of(REPO / rel)["digest"] != want:
                    drift.append(f"{e['experiment_id']}/{e['run_id']}::{role} {rel}")
        assert not drift, "registered evidence changed:\n  " + "\n  ".join(drift)


# --- an old path still resolves, and nothing else is kept to make it --------

#: This replaces four migration manifests. They held the same old -> new pairs
#: plus a per-file digest, a source commit and a paragraph of justification for
#: every move -- a second, editable copy of trees git already has, and a
#: permanent top-level `logs/migrations/` category for what was a one-off. What
#: a consumer needs is the pairing, so the pairing is what survives: a flat
#: table in `logs/index.json`. These tests hold it to being complete and
#: correct, because a wrong forward pointer is worse than none.
@needs_whole_tree
class TestAnOldPathStillResolves:
    @pytest.fixture(scope="class")
    def table(self):
        return load("logs/index.json")["historical_paths"]["map"]

    @pytest.fixture(scope="class")
    def resolve(self):
        from maintenance.architecture.record_run_index import resolve_historical
        return lambda rel: resolve_historical(rel, REPO)

    def test_every_old_path_points_at_something_that_is_there(self, table):
        """A forward pointer at nothing is worse than no pointer: it reads as
        an answer. Anything whose object was deleted is absent from the table
        instead."""
        dangling = [f"{o} -> {n}" for o, n in table.items()
                    if not (REPO / n).exists()]
        assert not dangling, "historical paths resolving to nothing:\n  " + \
            "\n  ".join(dangling[:10])

    def test_no_old_path_is_also_a_live_path(self, table):
        """The origin is gone. If both exist, the object was COPIED, and two
        editable records of one fact is what this layout ends."""
        both = [o for o in table if (REPO / o).exists()]
        assert not both, f"old paths that still exist: {both[:5]}"

    def test_a_descendant_of_a_moved_directory_resolves(self, table, resolve):
        """The table is collapsed to directory pairs where a whole directory
        landed in one place, so resolution has to be longest-prefix rather than
        exact-match. An exact-only lookup would silently return the query."""
        moved_dirs = [o for o, n in table.items() if (REPO / n).is_dir()]
        assert moved_dirs, "no directory pair to exercise the prefix rule"
        checked = 0
        for old in moved_dirs:
            for child in sorted((REPO / table[old]).rglob("*")):
                if not child.is_file():
                    continue
                rel = child.relative_to(REPO / table[old]).as_posix()
                assert resolve(f"{old}/{rel}") == f"{table[old]}/{rel}"
                checked += 1
                break
        assert checked, "no file under any moved directory"

    def test_an_unmapped_path_comes_back_unchanged(self, resolve):
        """No match means "this is current, or names something gone" -- never
        a guess. Returning a near-miss is how a resolver invents evidence."""
        assert resolve("logs/README.md") == "logs/README.md"
        assert resolve("logs/nothing/here.json") == "logs/nothing/here.json"

    def test_the_paths_frozen_payloads_actually_name_resolve(self, resolve):
        """The reason the table exists. Each of these is named by a record that
        is not rewritten -- a checkpoint tombstone naming where a deleted
        checkpoint's result is frozen, a pricing record naming the reuse
        evidence it was priced against, a builder naming its preregistration."""
        for old in ("logs/EXPERIMENTS.md",
                    "logs/EXPERIMENT_INDEX.md",
                    "logs/PROPOSAL.md",
                    "logs/autoinit_attempt4_probe_reuse.json",
                    "logs/autoinit_phase_a_attempt7"):
            now = resolve(old)
            assert now != old, f"{old} did not resolve"
            assert (REPO / now).exists(), f"{old} -> {now}, which is not there"


# --- the generated navigation is regenerable --------------------------------

class TestTheNavigationIsDerivedFromTheTree:
    """It went stale thirty times in one afternoon while being hand-edited."""

    @needs_whole_tree
    def test_rendering_again_changes_nothing(self):
        """Run the renderer against the live tree; its output must already be
        what is committed. A drift means a file moved and the navigation was
        not regenerated — which is the state this replaced."""
        from maintenance.consolidation.render_log_navigation import (
            CATALOG, MARK_END, MARK_START, render_catalog,
            render_experiment_readme, runs_by_experiment)
        text = (REPO / CATALOG).read_text()
        i, j = text.index(MARK_START), text.index(MARK_END)
        assert text[i:j] == render_catalog(REPO) + "\n", (
            "CATALOG.md's classification is stale; re-run "
            "scripts/maintenance/consolidation/render_log_navigation.py --write")

        runs = runs_by_experiment(REPO)
        #: Experiment directories only -- `stages/<stage>/<experiment>` -- not
        #: their areas. `rglob("*/*")` also matched `phase_c1/analyses`, which
        #: has no README and is not meant to.
        from maintenance.consolidation.render_log_navigation import experiment_dirs
        for d in sorted(q for st in (REPO / "logs/stages").glob("stage-*")
                        for q in experiment_dirs(st)):
            assert (d / "README.md").read_text() == render_experiment_readme(
                d, REPO, runs), f"{d.name}/README.md is stale"

    @needs_whole_tree
    def test_the_catalog_classifies_every_entry(self):
        import re
        named = set(re.findall(r"`([^`]+)`", (REPO / CATALOG_REL).read_text()))
        missing = [p.name for p in sorted((REPO / "logs").iterdir())
                   if p.name not in named and f"{p.name}/" not in named]
        assert not missing, f"unclassified: {missing}"

    @needs_whole_tree
    def test_the_stage_navigation_is_regenerable_too(self):
        """The stage READMEs, the stages index, `shared/` and the block inside
        `logs/README.md` are all derived from the attribution mapping.

        Without this they are generated once and hand-edited afterwards, which
        is exactly how `logs/README.md` came to say "only phase_c1 declares a
        stage, everything else is cross-stage" long after neither was true.
        """
        from maintenance.consolidation.render_log_navigation import (
            LOGS_README, S_BEGIN, S_END, render_shared_readme,
            render_stage_readme, render_stages_index)
        for st in sorted((REPO / "logs/stages").glob("stage-*")):
            assert (st / "README.md").read_text() == render_stage_readme(st, REPO), (
                f"{st.name}/README.md is stale; re-run "
                "scripts/maintenance/consolidation/render_log_navigation.py --write")
        assert render_stages_index(REPO) in (REPO / "logs/stages/README.md").read_text()
        assert (REPO / "logs/shared/README.md").read_text() == render_shared_readme(REPO)
        text = (REPO / LOGS_README).read_text()
        i, j = text.index(S_BEGIN) + len(S_BEGIN), text.index(S_END)
        assert text[i:j].strip() == render_stages_index(
            REPO, base="stages/").strip(), "logs/README.md's stage table is stale"

    @needs_whole_tree
    def test_every_closeout_in_the_tree_yields_a_verdict_and_its_money(self):
        """The snapshot's `latest_run` block reads the newest run's own
        closeout. Twice now a new family of closeouts appeared with its
        classification and its cost under different keys, and the reader
        DEGRADED rather than refused: eight `phase_c2_behavioural` records
        rendered as "no classification stated" with no dollars, and then A3's
        finished run rendered as the raw driver exit string `DRIVER_EXITED:0`
        with `$1.43` dropped.

        Both went unnoticed because the newest run of that family happened not
        to be the one being rendered at the time. So this asks the readers
        about EVERY closeout in the tree, not just whichever is current: a
        record that states a classification and a cost must have both read
        back. A closeout that genuinely records no cost — a chain consumed at
        `$0` before any resource existed — still states `0.0`, so there is no
        legitimate `None` here to exempt.
        """
        from maintenance.consolidation.render_log_navigation import (
            _closeout_cost, _closeout_verdict)
        blind = []
        for p in sorted((REPO / "logs").rglob("closeout/outcome.json")):
            doc = json.loads(p.read_text())
            rel = p.relative_to(REPO)
            got = _closeout_verdict(doc)
            if got is None:
                blind.append(f"{rel}: no key of VERDICT_KEYS")
            #: PRECEDENCE, which absence alone does not cover. `terminal` is a
            #: driver exit descriptor; falling back to it while the record also
            #: states a classification is how `a3_attempt38` rendered as
            #: `DRIVER_EXITED:0`. Reaching it is correct only when nothing else
            #: classifies the run.
            elif got == doc.get("terminal") and any(
                    isinstance(doc.get(k), str) and doc[k].strip()
                    for k in ("classification", "status", "verdict")):
                blind.append(f"{rel}: fell back to `terminal` past a stated "
                             "classification")
            #: Its own `_null_means` says an unreadable cost is NOT zero, so a
            #: stated null is a fact about that run and not a reader defect.
            stated = (doc.get("cost") or {}).get("actual_usd", "absent")
            if _closeout_cost(doc) is None and stated != None:  # noqa: E711
                blind.append(f"{rel}: no path of COST_PATHS")
        assert not blind, (
            "the closeout readers are blind to a family of closeouts and will "
            "silently render an incomplete `latest_run`:\n  "
            + "\n  ".join(blind))

    def test_a_generated_readme_states_no_cost_or_status(self):
        """A generated document restating an owned fact is the duplication the
        cleanup removes; it would also go stale silently."""
        import re
        #: Experiment directories only -- `stages/<stage>/<experiment>` -- not
        #: their areas, and not the STAGE's own areas either: `history/` is
        #: stage-level material, has no experiment README and is not meant to.
        from maintenance.consolidation.render_log_navigation import experiment_dirs
        for d in sorted(q for st in (REPO / "logs/stages").glob("stage-*")
                        for q in experiment_dirs(st)):
            body = (d / "README.md").read_text()
            assert not re.search(r"\$\d", body), f"{d.name}: states a cost"
            assert not re.search(r"\b[0-9a-f]{8,}\b", body), f"{d.name}: states a SHA"


CATALOG_REL = "logs/state/ownership.md"


# --- every experiment has a stage, and every stage directory an experiment ---

class TestTheStageMappingIsComplete:
    """v2 filed six experiments under `cross-stage/` because no `stage_id`
    field was found. That is not what cross-stage means, and a mapping that
    can express "I did not look hard enough" as a category will."""

    @pytest.fixture(scope="class")
    def attribution(self):
        from maintenance.consolidation import stage_attribution
        return stage_attribution

    def test_every_cited_path_including_untracked_really_exists(self, attribution):
        """`verify()` is strict about TRACKED paths only, so that its answer is
        the same in a staged pod view as on the dev box. This is the other
        half: on a checkout that actually holds the out-of-tree material, a
        cited artifact or dataset that has gone missing is drift and must say
        so. Skipped where that material is absent — which is a fact about the
        checkout, observed, not a flag a simulator sets.
        """
        cited = {e["path"] for r in attribution.INVENTORY for e in r["evidence"]}
        cited |= {i["path"] for s in attribution.STAGES
                  for k in ("data", "outputs", "configs", "code")
                  for i in (s.get(k) or []) if isinstance(i, dict)}
        external = sorted(p for p in cited if not p.startswith("logs/"))
        assert external, "no external material is cited, so this proves nothing"
        #: A concrete cited path the skip-predicate audit can read out of this
        #: source, and one C1's manifest does NOT stage — the Stage-0
        #: statistics cache. `artifacts/stages/stage-1/qwen3_0p6b_init_v0` would have
        #: been the wrong choice twice over: no separator-free name resolves,
        #: and that one IS staged, so the guard would not fire on a pod and the
        #: test would run against material that is not there.
        if not (REPO / "artifacts/stages/stage-0/qwen3_4b_thinking_v1").is_dir():
            pytest.skip("this checkout has no artifacts/stages/stage-0/; the "
                        "out-of-tree material these citations name is not "
                        "here to check")
        missing = [p for p in external if not (REPO / p).exists()]
        assert not missing, (
            "the stage index cites material this checkout should have and does "
            "not:\n  " + "\n  ".join(missing))

    def test_the_stage_descriptions_cite_only_real_paths(self, attribution):
        """Each stage says what it is for, what it consumes and produces, and
        where its canonical configs and manifests live. That is navigation, and
        navigation that has quietly stopped describing the tree is worse than
        none, because it is still read."""
        assert attribution.STAGES, "no stage is described at all"
        described = {s["stage_id"] for s in attribution.STAGES}
        filed = {r["stage_id"] for r in attribution.INVENTORY if r["stage_id"]}
        assert filed <= described, f"stages with rows and no description: {filed - described}"
        #: Existence is asserted of TRACKED citations only, for the same
        #: reason `verify()` is: `artifacts/` and the large datasets are
        #: deliberately outside git, so whether they are on disk is a fact
        #: about the checkout. The untracked half is
        #: `test_every_cited_path_including_untracked_really_exists`.
        tracked = attribution._tracked(str(REPO))
        assert tracked, "git listed nothing; this check would be vacuous"
        for s in attribution.STAGES:
            assert s["purpose"] and s["status"], s["stage_id"]
            for key in ("data", "outputs", "configs", "code"):
                for item in s.get(key) or []:
                    if isinstance(item, dict) and item["path"] in tracked:
                        assert (REPO / item["path"]).exists(), (
                            f"stage-{s['stage_id']}.{key}: {item['path']}")

    def test_a_stage_with_no_experiments_still_reports_its_work(self, attribution):
        """"experiments: 0" reads as an empty stage. Stage 0 produced the
        statistics cache Stage 1 initializes from and Stage 2 produced the
        mixtures Stage 3 trains on, so a stage's own work is counted and shown
        beside the count of studies about it."""
        rows = {s["stage_id"]: s for s in attribution.stage_rows(REPO)}
        for sid in ("0", "2"):
            a = rows[sid]["activity"]
            # counted from the inventory: stage 0 gained its first study on 2026-10-18
            assert a["experiments"] == sum(
                1 for r in attribution.INVENTORY
                if r["classification"] == "experiment" and r["stage_id"] == sid)
            assert a["pipeline_activity"] >= 1, (
                f"stage-{sid} reports no work of its own")
            assert a["canonical_configs"] or a["canonical_data_manifests"], (
                f"stage-{sid} names no canonical material")
            body = (REPO / f"logs/stages/stage-{sid}/README.md").read_text()
            for section in ("## Purpose", "## Inputs", "## Data", "## Outputs",
                            "## Canonical configs", "## Current status"):
                assert section in body, f"stage-{sid} README lacks {section}"

    def test_every_experiment_says_what_it_asked(self, attribution):
        """A stage README that lists identifiers and statuses says how much was
        done and nothing about what was being found out."""
        missing = [r["experiment_id"] for r in attribution.INVENTORY
                   if r["classification"] == "experiment" and not r["question"]]
        assert not missing, f"experiments with no stated question: {missing}"

    def test_every_cited_piece_of_evidence_still_exists(self, attribution):
        """The inventory is a set of claims about the repository, and a claim
        that has quietly stopped being true is worse than none. This already
        caught a row citing `src/aadistill/autoinit/operators/depth.py` after
        the initialization-core migration moved that module."""
        assert attribution.verify(REPO) == []

    def test_the_totals_are_derived_from_the_rows(self, attribution):
        """Stated totals may not disagree with the rows they summarize —
        the previous report said 14 experiments over a table listing 15."""
        t = attribution.totals()
        rows = attribution.INVENTORY
        exps = [r for r in rows if r["classification"] == "experiment"]
        assert t["experiment_total"] == len(exps)
        assert t["experiment_total"] == t["single_stage"] + t["true_cross_stage"]
        assert t["unresolved"] == 0 and t["unresolved_ids"] == []
        assert t["holds"]
        #: Every row is counted exactly once, as an experiment or otherwise.
        assert sum(t["non_experiment_rows"].values()) + len(exps) == len(rows)

    def test_nothing_is_filed_cross_stage_for_want_of_a_stage(self, attribution):
        """An experiment whose stage is unknown is UNRESOLVED, which is a
        finding. `cross-stage` requires several stages as the subject."""
        for r in attribution.INVENTORY:
            if r["stage_id"] is None:
                assert r["classification"] == "stage-neutral", (
                    f"{r['experiment_id']} has no stage and is not stage-neutral; it is "
                    "unresolved, and must not be filed as cross-stage")

    def test_every_stage_directory_is_named_by_the_index(self, attribution):
        """A directory under a stage with no row is exactly the drift the
        index exists to prevent.

        The stage's OWN areas are the one exception, and they are exempt by
        being declared -- `STAGE_AREAS` in the renderer -- not by being skipped
        here. A new area therefore has to be written down before it can appear,
        which is the same bargain every experiment row makes.
        """
        from maintenance.consolidation.render_log_navigation import STAGE_AREAS
        known = {r["experiment_id"] for r in attribution.INVENTORY}
        for st in sorted((REPO / "logs/stages").glob("stage-*")):
            for d in st.iterdir():
                if not d.is_dir():
                    continue
                assert d.name in known or d.name in STAGE_AREAS, (
                    f"{st.name}/{d.name} is neither an experiment named by "
                    "the stage index nor a declared stage area")

    def test_every_stage_present_has_repository_evidence(self, attribution):
        """A stage exists because something happened, not because AGENTS.md
        numbers stages 0-6. Pre-building stage-4 through stage-6 is the thing
        this forbids."""
        on_disk = {p.name for p in (REPO / "logs/stages").glob("stage-*")}
        assert on_disk == set(attribution.stages_present())

    def test_the_committed_mapping_is_what_the_generator_produces(self,
                                                                  attribution):
        committed = load(attribution.STAGE_INDEX)
        assert committed == attribution.document(REPO), (
            "logs/stages/index.json is stale; re-run "
            "scripts/maintenance/consolidation/stage_attribution.py --write")

    def test_an_experiment_without_runs_is_still_reported(self, attribution):
        """Absent material is not absent work.

        E2 ran, wrote no run logs, and was missing from the stage map
        entirely. It now has a directory holding the one document it did leave
        -- its phases 2-3 proposal -- and still has no runs, because it
        recorded none. The two facts are separate and both have to hold: the
        experiment is reported, and nothing is invented to fill it out.
        """
        e2 = next(r for r in attribution.INVENTORY
                  if r["experiment_id"] == "e2")
        assert e2["classification"] == "experiment" and e2["stage_id"] == "3"
        assert "`e2`" in (REPO / "logs/stages/stage-3/README.md").read_text()
        d = REPO / "logs/stages/stage-3/e2"
        assert (d / "plans/PROPOSAL.md").is_file(), (
            "E2's proposal is not under the experiment that owns it")
        assert not (d / "runs").exists(), (
            "E2 recorded no runs; a runs/ directory would assert otherwise")


# --- consecutive sweeps do not overwrite each other's evidence --------------

@needs_whole_tree
class TestSweepOutputsAreIsolated:
    """Two executions of ONE commit must not overwrite each other.

    The first fix keyed the path on the commit and this suite asserted that the
    same tree "is the same claim and may share" it. That contract was wrong. A
    sweep that fails and a sweep that then passes are two observations of one
    tree, and the simulator redirects with `>`, so the second truncated the
    first -- including raw output a committed record cites.
    """

    def _mod(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "rpe", REPO / "scripts/shared/pod/record_pod_environment.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    def test_two_trees_get_two_locations(self, tmp_path):
        m = self._mod()
        a = m.allocate_execution("a" * 40, root=str(tmp_path))
        b = m.allocate_execution("b" * 40, root=str(tmp_path))
        assert set(a[1:]).isdisjoint(set(b[1:])), (a, b)

    def test_two_executions_of_one_commit_get_two_locations(self, tmp_path):
        """The contract this replaces asserted the opposite."""
        m = self._mod()
        first = m.allocate_execution("c" * 40, root=str(tmp_path))
        second = m.allocate_execution("c" * 40, root=str(tmp_path))
        assert first[0] != second[0], "two executions share one identity"
        assert set(first[1:]).isdisjoint(set(second[1:])), (first, second)

    def test_a_retry_after_failure_does_not_truncate_the_failed_evidence(
            self, tmp_path):
        """The exact sequence that lost evidence: run, fail, fix, run again."""
        import hashlib

        m = self._mod()
        head = "d" * 40
        eid1, junit1, log1 = m.allocate_execution(head, root=str(tmp_path))
        Path(junit1).write_text("<testsuite failures='3'/>")
        Path(log1).write_text("first run, 3 failed\n")
        before = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                  for p in (junit1, log1)}

        eid2, junit2, log2 = m.allocate_execution(head, root=str(tmp_path))
        Path(junit2).write_text("<testsuite failures='0'/>")
        Path(log2).write_text("second run, 0 failed\n")

        for p, h in before.items():
            assert Path(p).is_file(), f"{p} disappeared"
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == h, (
                f"{p} was rewritten by the retry")
        assert Path(junit1).read_text() != Path(junit2).read_text()

    def test_an_interrupted_second_execution_leaves_the_first_intact(
            self, tmp_path):
        """An execution that claims a directory and writes nothing still must
        not consume or damage the previous one."""
        import hashlib

        m = self._mod()
        head = "e" * 40
        _, junit1, log1 = m.allocate_execution(head, root=str(tmp_path))
        Path(junit1).write_text("<testsuite/>")
        Path(log1).write_text("complete\n")
        h = hashlib.sha256(Path(junit1).read_bytes()).hexdigest()

        eid2, junit2, _ = m.allocate_execution(head, root=str(tmp_path))
        # interrupted: the directory exists, the output never arrives
        assert not Path(junit2).exists()
        assert Path(junit1).is_file()
        assert hashlib.sha256(Path(junit1).read_bytes()).hexdigest() == h

        # and a THIRD execution does not reuse the abandoned directory
        eid3, junit3, _ = m.allocate_execution(head, root=str(tmp_path))
        assert eid3 not in (eid2,)
        assert Path(junit3).parent != Path(junit2).parent

    def test_an_explicit_path_that_already_exists_is_refused(self, tmp_path):
        """Naming your own output is allowed; writing over evidence is not."""
        import subprocess as sp

        taken = tmp_path / "junit.xml"
        taken.write_text("<testsuite/>")
        r = sp.run([sys.executable,
                    str(REPO / "scripts/shared/pod/record_pod_environment.py"),
                    "--junit", str(taken)],
                   capture_output=True, text=True,
                   env={"PYTHONPATH": f"{REPO}/src", "PATH": "/usr/bin:/bin",
                        "HOME": str(tmp_path)})
        assert r.returncode != 0, "an existing output path was accepted"
        assert "already exists" in (r.stdout + r.stderr)
        assert taken.read_text() == "<testsuite/>", "the refusal still wrote"

    def test_reading_an_existing_sweep_is_a_separate_path(self, tmp_path):
        """`--from-existing` must name what it reads, allocate nothing and run
        nothing. It shared a branch with execution and so still resolved a
        default output path it had just created."""
        import subprocess as sp

        r = sp.run([sys.executable,
                    str(REPO / "scripts/shared/pod/record_pod_environment.py"),
                    "--from-existing"],
                   capture_output=True, text=True,
                   env={"PYTHONPATH": f"{REPO}/src", "PATH": "/usr/bin:/bin",
                        "HOME": str(tmp_path)})
        assert r.returncode != 0
        assert "cannot guess which one" in (r.stdout + r.stderr)

    def test_no_shared_default_remains(self):
        src = (REPO / "scripts/shared/pod/record_pod_environment.py").read_text()
        assert "podsim_junit.xml" not in src, "the shared JUnit default is back"
        assert "podsim_pytest.log" not in src, "the shared log default is back"
        assert "def sweep_outputs" not in src, (
            "the commit-only path helper is back; it cannot distinguish two "
            "executions of one tree")



# --- engineering spend is attributed, not assumed ---------------------------

class TestEngineeringSpendIsAttributedByPackage:
    """It read ONE hardcoded campaign and returned zero for anything CLOSED, so
    a second campaign was invisible and a campaign that spent inside this
    package stopped counting the moment it closed."""

    def _mod(self):
        from maintenance.consolidation import derive_budget as m
        return m

    def _campaign(self, root: Path, name: str, *, cost, granted=None,
                  package_id=None, status="OPEN", where="logs/validations"):
        d = root / where / name / "v1"
        d.mkdir(parents=True, exist_ok=True)
        camp = {"campaign_id": name, "booked_usd": cost, "status": status,
                "authorization": f"{where}/{name}/v1/authorization.json"}
        if package_id:
            camp["package_id"] = package_id
        (d / "campaign.json").write_text(json.dumps(camp))
        (d / "authorization.json").write_text(json.dumps(
            {"granted_utc": granted} if granted else {}))
        return d

    def test_a_closed_campaign_inside_the_package_still_counts(self, tmp_path):
        """Closure says no MORE may be spent, not that nothing was."""
        m = self._mod()
        self._campaign(tmp_path, "inside", cost=1.25,
                       granted="2026-09-12T00:00:00Z", status="CLOSED")
        got = [m._attribute(c, "pkg", "2026-09-11")
               for c in m.engineering_campaigns(tmp_path)]
        assert [c["attribution"] for c in got] == ["this_package"]
        assert got[0]["cost_usd"] == 1.25

    def test_a_campaign_before_the_package_is_not_charged_twice(self, tmp_path):
        m = self._mod()
        self._campaign(tmp_path, "earlier", cost=0.04,
                       granted="2026-09-10T00:00:00Z")
        got = [m._attribute(c, "pkg", "2026-09-11")
               for c in m.engineering_campaigns(tmp_path)]
        assert got[0]["attribution"] == "before_this_package"

    def test_several_campaigns_are_all_found(self, tmp_path):
        """A second engineering run was invisible to the hardcoded path."""
        m = self._mod()
        self._campaign(tmp_path, "one", cost=0.5, granted="2026-09-12T00:00:00Z")
        self._campaign(tmp_path, "two", cost=0.25, granted="2026-09-13T00:00:00Z")
        got = [m._attribute(c, "pkg", "2026-09-11")
               for c in m.engineering_campaigns(tmp_path)]
        assert len(got) == 2
        assert sum(c["cost_usd"] for c in got
                   if c["attribution"] == "this_package") == 0.75

    def test_a_campaign_outside_validations_is_found(self, tmp_path):
        """Discovery must not depend on which word the log layout used.

        The glob was fixed once already, from `logs/validations/*/*/` to a
        search by name — and the search by name kept requiring a `validations`
        path component, which is the same mistake in a smaller font. The C3
        batch-invariance root-cause campaign lives under `investigations/`,
        because it is a diagnostic and not a validation, and its `$3.00`
        ceiling would have been invisible to the project book.
        """
        m = self._mod()
        self._campaign(tmp_path, "a-validation", cost=0.5,
                       granted="2026-09-12T00:00:00Z")
        self._campaign(tmp_path, "an-investigation", cost=0.25,
                       granted="2026-09-13T00:00:00Z",
                       where="logs/stages/stage-1/phase_c3/investigations")
        got = [m._attribute(c, "pkg", "2026-09-11")
               for c in m.engineering_campaigns(tmp_path)]
        assert len(got) == 2, [c["campaign"] for c in got]
        assert any("investigations" in c["campaign"] for c in got)
        assert sum(c["cost_usd"] for c in got
                   if c["attribution"] == "this_package") == 0.75

    def test_a_record_that_forgot_its_schema_is_still_counted(self, tmp_path):
        """Under-counting must be hard to cause.

        Keying discovery on `schema == "aadistill.engineering_campaign/v1"` was
        the obvious filter and is wrong in the same direction as the glob: a
        record that simply omitted the line would vanish from the book. Only a
        record declaring itself something ELSE is excluded.
        """
        m = self._mod()
        d = self._campaign(tmp_path, "no-schema", cost=0.75,
                           granted="2026-09-12T00:00:00Z")
        assert "schema" not in json.loads((d / "campaign.json").read_text())
        got = m.engineering_campaigns(tmp_path)
        assert [c["cost_usd"] for c in got] == [0.75]

    def test_a_document_declaring_another_schema_is_not_a_campaign(self, tmp_path):
        m = self._mod()
        d = tmp_path / "logs/other/thing"
        d.mkdir(parents=True)
        (d / "campaign.json").write_text(json.dumps(
            {"schema": "something.else/v1", "booked_usd": 999.0}))
        assert m.engineering_campaigns(tmp_path) == []

    def test_an_explicit_package_id_beats_the_date(self, tmp_path):
        m = self._mod()
        self._campaign(tmp_path, "stated", cost=2.0,
                       granted="2026-09-12T00:00:00Z", package_id="other")
        got = [m._attribute(c, "pkg", "2026-09-11")
               for c in m.engineering_campaigns(tmp_path)]
        assert got[0]["attribution"] == "other_package"

    def test_an_unknown_cost_is_flagged_not_zeroed(self, tmp_path):
        m = self._mod()
        d = tmp_path / "logs/validations/nocost/v1"
        d.mkdir(parents=True)
        (d / "campaign.json").write_text(json.dumps({"campaign_id": "nocost"}))
        got = [m._attribute(c, "pkg", "2026-09-11")
               for c in m.engineering_campaigns(tmp_path)]
        assert got[0]["attribution"] == "unknown"
        assert got[0]["cost_usd"] is None

    def test_an_unknown_attribution_is_flagged_not_dated_away(self, tmp_path):
        m = self._mod()
        self._campaign(tmp_path, "undated", cost=1.0, granted=None)
        got = [m._attribute(c, "pkg", "2026-09-11")
               for c in m.engineering_campaigns(tmp_path)]
        assert got[0]["attribution"] == "unknown"

    def test_one_resource_is_not_counted_twice(self, tmp_path):
        """Cost comes from the campaign's own book when it states one, not from
        re-summing subruns on top of it."""
        m = self._mod()
        d = tmp_path / "logs/validations/dup/v1"
        d.mkdir(parents=True)
        (d / "campaign.json").write_text(json.dumps(
            {"campaign_id": "dup", "booked_usd": 0.04,
             "subruns": [{"cost_usd": 0.0073}, {"cost_usd": 0.0145},
                         {"cost_usd": 0.0182}]}))
        got = m.engineering_campaigns(tmp_path)
        assert got[0]["cost_usd"] == 0.04, "the subruns were added on top"

    def test_the_live_deriver_reports_no_pending_reconciliation(self):
        d = self._mod().derive(REPO)
        assert d["pending_reconciliation"] == [], d["pending_reconciliation"]
        assert d["full_ceiling_sessions_fundable"] is not None

    def test_an_unreconciled_balance_yields_no_fundable_count(self, monkeypatch):
        """An arithmetic summary over an unknown is not a number a launch may
        be planned against."""
        m = self._mod()
        real = m.engineering_campaigns
        monkeypatch.setattr(m, "engineering_campaigns", lambda root: [
            *real(root),
            {"campaign": "logs/validations/x/v1/campaign.json", "cost_usd": None,
             "package_id": None, "granted_utc": None, "attribution": None}])
        d = m.derive(REPO)
        assert d["full_ceiling_sessions_fundable"] is None
        assert d["pending_reconciliation"] == [
            "logs/validations/x/v1/campaign.json"]


# --- the project total does not depend on the navigation index --------------

class TestTheProjectTotalDoesNotDependOnTheIndex:
    """On 2026-10-21 the project total missed `$107.9227`: 28 closed Stage-0
    runs had closeouts and were absent from `logs/index.json`, the only place
    `project_sessions` looked. The project showed `$126` left; `$18.08` was."""

    RUNS = "logs/stages/stage-0/exp/runs"

    def _mod(self):
        from maintenance.consolidation import derive_budget as m
        return m

    def _tree(self, root: Path, indexed: list[str]) -> Path:
        (root / "logs").mkdir(parents=True, exist_ok=True)
        (root / "logs/index.json").write_text(json.dumps({"runs": [
            {"experiment_id": "exp", "run_id": r, "root": f"{self.RUNS}/{r}"}
            for r in indexed]}))
        return root

    def _closeout(self, root: Path, run: str, usd: float) -> None:
        d = root / self.RUNS / run / "closeout"
        d.mkdir(parents=True)
        (d / "outcome.json").write_text(json.dumps(
            {"experiment_id": "exp", "run_id": run, "money": {"all_in_usd": usd}}))

    def _open(self, root: Path, run: str, hard_cap: float | None) -> None:
        d = root / self.RUNS / run
        (d / "runtime").mkdir(parents=True)
        (d / "runtime/session.json").write_text(json.dumps(
            {"run_id": run, "provider_resource_created": True}))
        if hard_cap is not None:
            (d / "governance").mkdir()
            (d / "governance/authorization.json").write_text(json.dumps(
                {"hard_cap_usd": hard_cap}))

    def test_a_closeout_the_index_misses_is_counted_and_named(self, tmp_path):
        m = self._mod()
        root = self._tree(tmp_path, ["a"])
        self._closeout(root, "a", 1.25)
        self._closeout(root, "b", 2.5)
        got = m.project_balance(root, {"cumulative_spend_at_approval_usd": 10.0},
                                20.0)
        assert got["cumulative_spend_usd"] == 13.75
        assert got["remaining_usd"] == 6.25
        assert got["sessions_not_in_the_run_index"] == ["exp/b"]

    def test_an_indexed_run_found_again_on_disk_is_counted_once(self, tmp_path):
        m = self._mod()
        root = self._tree(tmp_path, ["a", "b"])
        self._closeout(root, "a", 1.25)
        self._closeout(root, "b", 2.5)
        got = m.project_balance(root, {"cumulative_spend_at_approval_usd": 0.0},
                                20.0)
        assert got["cumulative_spend_usd"] == 3.75
        assert got["sessions_not_in_the_run_index"] == []

    def test_an_open_session_is_booked_at_its_hard_cap(self, tmp_path):
        m = self._mod()
        root = self._tree(tmp_path, [])
        self._open(root, "live", 9.0)
        got = m.project_balance(root, {"cumulative_spend_at_approval_usd": 0.0},
                                20.0)
        assert got["cumulative_spend_usd"] == 9.0
        assert got["remaining_usd"] == 11.0

    def test_an_open_session_with_no_bound_leaves_no_remainder(self, tmp_path):
        """A resource that bills with no recorded bound has no remainder to
        net against; a number here is the over-statement that was the defect."""
        m = self._mod()
        root = self._tree(tmp_path, [])
        self._open(root, "orphan", None)
        got = m.project_balance(root, {"cumulative_spend_at_approval_usd": 0.0},
                                20.0)
        assert got["remaining_usd"] is None
        assert got["open_sessions_without_a_bound"] == ["exp/orphan"]

    def test_the_live_tree_has_no_run_the_index_misses(self):
        got = self._mod().derive(REPO)["project"]
        assert got["sessions_not_in_the_run_index"] == []
        assert got["open_sessions_without_a_bound"] == []


# --- the current view cannot go stale against its own owner -----------------

@needs_whole_tree
class TestTheWholeTreePredicateModelsThePod:
    """The sweep and the pod must agree about which tests skip.

    They did not. The launch-bound sweeps for attempts 13 and 14 each recorded
    25 skips in this module; the pod ran 23 of them. The cause was not the
    simulator and not the pod: `record_pod_environment.py` moves the readiness
    record aside for the duration of the sweep, that made one tracked `logs/`
    file absent, and the predicate above read one deliberate absence as a
    partially staged tree.
    """


    def test_a_real_partial_tree_is_still_detected(self, monkeypatch, tmp_path):
        """Both directions. An exemption that swallows everything protects nothing.

        Driven against a synthetic checkout rather than by deleting from this
        one: the whole point of the predicate is what it says about a tree, and
        making the real tree partial to test it is how a sweep loses artifacts.
        """
        import subprocess as sp

        root = tmp_path / "repo"
        (root / "logs/stages/stage-1/e/runs/r/governance").mkdir(parents=True)
        (root / "logs/keep.md").write_text("kept")
        (root / "logs/gone.md").write_text("about to vanish")
        (root / "logs/stages/stage-1/e/runs/r/governance/readiness.json").write_text("{}")
        sp.run(["git", "init", "-q"], cwd=root, check=True)
        sp.run(["git", "add", "-A"], cwd=root, check=True)
        sp.run(["git", "-c", "user.email=t@t", "-c", "user.name=t",
                "commit", "-qm", "x"], cwd=root, check=True)

        #: this module itself, not a re-import by the name ``tests.docs...``: an experiment driver that puts its stage
        #: directory on sys.path (a1_units: scripts/stages/stage-0/calibration_volume) exposes that suite's regular
        #: ``tests`` package under the same top-level name, and the re-import then fails in a shared process
        mod = sys.modules[__name__]
        monkeypatch.setattr(mod, "REPO", root)

        assert mod._missing_tracked_logs() == []

        # The record alone: deliberate, and not a partial tree.
        (root / "logs/stages/stage-1/e/runs/r/governance/readiness.json").unlink()
        assert mod._missing_tracked_logs() == []

        # Any other tracked file: a partial tree, and it must say which.
        (root / "logs/gone.md").unlink()
        assert mod._missing_tracked_logs() == ["logs/gone.md"]


class TestTheCurrentViewReadsItsOwner:
    """STATE.md said the readiness record was a launch-bound FAILURE while the
    file it linked to was a diagnostic PASS. Three facts had been collapsed into
    one prose line, so the line was wrong about all three at once."""

    def _view(self):
        from maintenance.consolidation.render_log_navigation import readiness_view
        return readiness_view(REPO)


    def test_the_three_facts_are_stated_separately(self):
        v = self._view()
        assert set(v) >= {"latest", "launch_bound_ready",
                          "launch_bound_failures"}
        #: Independent by CONSTRUCTION, not by today's values: this asserted
        #: `verdict == "PASS"`, which pinned a moment and went red the next time
        #: a sweep failed -- the very coupling the split exists to remove.
        assert v["latest"]["verdict"] in ("PASS", "FAIL")
        #: A diagnostic record can never make a launch-bound ready, whatever it
        #: found. That is the conjunction one combined line could not express.
        if v["latest"]["kind"] == "diagnostic":
            assert v["launch_bound_ready"] is False
        assert v["launch_bound_failures"], "the failed launch-bound is not kept"

    def test_the_snapshot_carries_the_same_derivation(self):
        lv = load("logs/state/current.json")["latest_verification"]
        v = self._view()
        assert lv["latest_sweep"]["verdict"] == v["latest"]["verdict"]
        assert lv["latest_sweep"]["kind"] == v["latest"]["kind"]
        assert lv["launch_bound_ready"] == v["launch_bound_ready"]

    def test_a_launch_bound_claim_requires_the_current_tree(self, tmp_path,
                                                            monkeypatch):
        """A PASS swept at another commit is not a prepared launch-bound."""
        from maintenance.consolidation import render_log_navigation as m
        v = self._view()
        #: The conjunction, asserted directly rather than through whichever
        #: combination happens to be live: readiness requires kind AND verdict
        #: AND the tree, so failing any one of them denies it.
        ready = (v["latest"]["kind"] == "launch_bound"
                 and v["latest"]["verdict"] == "PASS"
                 and v["latest"]["describes_head"])
        assert v["launch_bound_ready"] == ready
        assert not (v["latest"]["kind"] == "diagnostic"
                    and v["launch_bound_ready"]), (
            "a diagnostic record is being read as launch-bound readiness")



class TestTheStateNamesEachPositionAndTheNewestRun:
    """The 2026-12-13 closeout review: the state snapshot printed the RECORDS' remainder ($63.7209) as
    `budget.remaining_usd` while the newest committed provider snapshot left $11.8425 and the newest live read
    $12.2850; `latest_run` still named `a3_attempt38` (the experiment it already named, by attempt digits) and
    `running.run` the 12-11 diagnostic. Each position is now named by its basis with its time and source, and the
    newest run is chosen across experiments by its own records."""

    CLOSURE = ("live read 2026-12-13T12:39:07+00:00: committed $1337.715, $12.285 under the $1350 cap, balance "
               "$22.3149, pods [], volumes []; recorded costs are the sessions' own")

    def test_a_closure_text_is_a_live_read_only_when_it_states_one_in_full(self):
        from maintenance.consolidation import derive_budget as m
        assert m.parse_live_text(self.CLOSURE) == {
            "utc": "2026-12-13T12:39:07+00:00", "committed_usd": 1337.715, "remaining_under_cap_usd": 12.285,
            "cap_usd": 1350.0, "balance_usd": 22.3149}
        assert m.parse_live_text("live read 2026-12-06 (project_position --live): billed $1,256.8651, committed "
                                 "$1,258.1974, $51.8026 under the $1,310 cap") is None      # no time of day
        assert m.parse_live_text("live read 2026-12-07T07:13:37Z: $34.3442 under the $1,310 cap") is None
        assert m.parse_live_text({"utc": "x"}) is None
        got = m.parse_live_text("live read 2026-12-07T07:13:37Z: billed $1,274.2943, committed $1,275.6558 with "
                                "the unposted tails, $34.3442 under the $1,310 cap, balance $84.6348")
        assert (got["committed_usd"], got["remaining_under_cap_usd"], got["cap_usd"]) == (1275.6558, 34.3442, 1310.0)

    def _grant(self, root: Path, name: str, doc: dict) -> None:
        d = root / "logs/stages/stage-1/x/budget/approvals"
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(json.dumps(doc))

    def _session(self, root: Path, run: str, live: dict) -> None:
        d = root / f"logs/stages/stage-1/x/runs/{run}/runtime"
        d.mkdir(parents=True, exist_ok=True)
        (d / "session.json").write_text(json.dumps({"live_position": live}))

    def test_the_newest_live_read_is_chosen_by_its_own_time_whatever_its_form(self, tmp_path):
        from maintenance.consolidation import derive_budget as m
        pos = lambda t, left: {"fetched_utc": t, "committed_usd": 1350 - left, "project_remaining_usd": left,  # noqa
                               "project_cap_usd": 1350.0, "balance_usd": 49.0}
        self._session(tmp_path, "a", pos("2026-12-12T12:24:22+00:00", 39.1755))
        self._grant(tmp_path, "g.json", {"position_at_proposal": pos("2026-12-12T11:43:28+00:00", 39.3285),
                                         "kinds": {"k": {"closed": {"provider_settlement": self.CLOSURE}}}})
        got = m.latest_live_read(tmp_path)
        assert (got["utc"], got["remaining_under_cap_usd"], got["form"]) == ("2026-12-13T12:39:07+00:00", 12.285, "text")
        assert got["record"] == "logs/stages/stage-1/x/budget/approvals/g.json :: kinds/k/closed/provider_settlement"
        self._session(tmp_path, "b", pos("2026-12-14T09:00:00Z", 10.0))
        got = m.latest_live_read(tmp_path)
        assert (got["remaining_under_cap_usd"], got["form"]) == (10.0, "structured")
        assert got["record"].endswith("runs/b/runtime/session.json :: live_position")
        assert m.latest_live_read(tmp_path / "empty") is None

    def test_the_snapshot_names_each_budget_position_by_its_basis(self):
        from maintenance.consolidation import derive_budget as m
        b = load("logs/state/current.json")["budget"]
        assert "remaining_usd" not in b and "cumulative_spend_usd" not in b, (
            "an unqualified remainder reads as the headroom")
        assert b["records_remaining_under_cap_usd"] == round(
            b["authorized_cap_usd"] - b["records_cumulative_spend_usd"], 4)
        ps, lv = m.snapshot_position(REPO), m.latest_live_read(REPO)
        assert b["provider_snapshot"] == {k: ps[k] for k in b["provider_snapshot"]}
        assert set(b["provider_snapshot"]) >= {"file", "fetched_utc", "remaining_under_cap_usd"}
        assert b["latest_live_read"] == {k: lv[k] for k in b["latest_live_read"]}
        assert set(b["latest_live_read"]) >= {"utc", "record", "remaining_under_cap_usd"}
        assert "NOT headroom" in b["_three_positions"] and "LIVE at issue" in b["_three_positions"]
        assert b["remaining_is_not_permission"] is True

    def _run(self, root: Path, exp: str, run: str, **times: str) -> dict:
        r = root / f"logs/stages/stage-1/{exp}/runs/{run}"
        for rel, key in (("closeout/outcome.json", "recorded_utc"), ("runtime/session.json", "finished_utc"),
                         ("governance/authorization.json", "granted_utc")):
            if key in times:
                (r / rel).parent.mkdir(parents=True, exist_ok=True)
                (r / rel).write_text(json.dumps({key: times[key]}))
        r.mkdir(parents=True, exist_ok=True)
        return {"experiment_id": exp, "run_id": run, "root": r.relative_to(root).as_posix(), "why": "no manifest"}

    def test_the_newest_run_is_chosen_across_experiments_by_its_own_records(self, tmp_path):
        from maintenance.consolidation import render_log_navigation as m
        old = self._run(tmp_path, "phase_a3", "a3_attempt38", recorded_utc="2026-10-03T10:00:00Z")
        new = self._run(tmp_path, "depth_recurrence", "v3_mse_train_20261212_122313",
                        recorded_utc="2026-12-13T12:37:23+00:00", granted_utc="2026-12-12T12:23:18+00:00")
        bare = self._run(tmp_path, "phase_c1", "attempt99")                     # states no time
        idx = {"runs": [], "unrecorded": [old, bare, new]}
        got, when, untimed = m.newest_run(idx, tmp_path)
        assert (got["run_id"], when, untimed) == ("v3_mse_train_20261212_122313", "2026-12-13T12:37:23+00:00", 1)
        prepared = self._run(tmp_path, "depth_recurrence", "next_20261214", granted_utc="2026-12-14T08:00:00Z")
        idx["unrecorded"].append(prepared)
        assert m.newest_run(idx, tmp_path)[0]["run_id"] == "next_20261214"   # a granted, unlaunched run is newest
        assert "no closeout recorded" in m.running_line(tmp_path, prepared["root"], "next_20261214")

    def test_the_snapshot_s_latest_run_and_running_line_are_the_newest_run(self):
        from maintenance.consolidation import render_log_navigation as m
        snap = load("logs/state/current.json")
        newest, when, _ = m.newest_run(load("logs/index.json"), REPO)
        lr = snap["latest_run"]
        assert (lr["experiment_id"], lr["run_id"], lr["recorded_utc"]) == (
            newest["experiment_id"], newest["run_id"], when)
        assert newest["run_id"] in snap["running"]["run"]
        assert snap["running"]["run"].startswith("as recorded, not read live")


# --- a run owns its own governance evidence ---------------------------------

class TestRunOwnedGovernanceEvidence:
    """Both the readiness record and the issued authorization were single
    repository-root files that each run overwrote in turn, with the closeout
    copying them into the run afterwards. The evidence a session launched under
    therefore lived where the next session would replace it."""

    def _L(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "L", REPO / "scripts/stages/stage-1/phase_c1/autoinit_c1_launch.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m





    def test_neither_artifact_is_copied_in_by_the_closeout(self):
        """Copying was the workaround for living at an overwritten path."""
        L = self._L()
        collected = [role for _src, role in L._RUN_GOVERNANCE]
        assert "authorization" not in collected
        assert "readiness_record" not in collected
        #: and both are still declared roles of the run
        assert "authorization" in L.C1_RUN_ROLES
        assert "readiness_record" in L.C1_RUN_ROLES

    def test_the_prepared_roles_are_exempt_from_occupancy_by_name(self):
        """The four artifacts the pre-launch sequence writes into the run, and
        no fifth. Was pinned at two, which encoded the architecture of
        2026-09-12 rather than the invariant: the authorization and the bundle
        record are written into `governance/` by their own commands and read
        back from those paths by the launcher's gates."""
        L = self._L()
        assert set(L._RUN_PREPARED) == {
            "grant", "readiness_record", "authorization", "bundle_record"}
        assert all(r in L.C1_RUN_ROLES for r in L._RUN_PREPARED)
        assert "governance" not in L._RUN_PREPARED

    def test_the_issuer_refuses_to_overwrite_an_authorization(self, tmp_path):
        """One-use means one artifact. Replacing one in place is how a consumed
        authorization becomes indistinguishable from a fresh one."""
        src = (REPO / "scripts/stages/stage-1/phase_c1/issue_c1_authorization.py").read_text()
        assert "already exists. An authorization is one-use" in src
        assert "--run-id" in src



# --- a relocation never edits what it does not own --------------------------

@needs_whole_tree
class TestARelocationRewritesOnlyWhatItOwns:
    """A bulk path rewrite edited `code_state.untracked_files` inside the frozen
    battery manifest under `artifacts/`. That list is covered by the manifest's
    own `manifest_sha256`, so the scorer refused it and 34 tests plus the pod
    CPU gate failed. Restored byte-identical from the canonical store.

    A path string inside an artifact may be part of what a hash covers."""

    def test_the_protected_trees_are_declared(self):
        from maintenance.consolidation.relocate_logs import NEVER_REWRITE, rewritable
        assert "artifacts/" in NEVER_REWRITE
        assert not rewritable("artifacts/stages/stage-1/phase_c1/batteries/c1_confirmation_v1/manifest.json")
        assert "logs/stages/" in NEVER_REWRITE
        assert not rewritable("logs/stages/stage-1/phase_c1/runs/attempt10/manifest.json")
        assert rewritable("logs/README.md")

    def test_the_frozen_battery_manifest_verifies(self):
        """The check the scorer makes, made here at $0."""
        from aadistill.infrastructure.manifest import sha256_json
        p = REPO / "artifacts/stages/stage-1/phase_c1/batteries/c1_confirmation_v1/manifest.json"
        if not p.is_file():
            pytest.skip("the battery working copy is not present")
        m = json.loads(p.read_text())
        calc = sha256_json({k: v for k, v in m.items() if k != "manifest_sha256"})
        assert calc == m.get("manifest_sha256"), (
            "the battery manifest does not match its own manifest_sha256; "
            "something edited a frozen artifact")

    def test_it_matches_the_canonical_store(self):
        from aadistill.infrastructure.manifest import sha256_file
        a = REPO / "artifacts/stages/stage-1/phase_c1/batteries/c1_confirmation_v1/manifest.json"
        b = Path("/home/ecs-user/aad-artifacts/autoinit/c1_confirmation_v1/"
                 "manifest.json")
        if not (a.is_file() and b.is_file()):
            pytest.skip("one of the copies is not present on this machine")
        assert sha256_file(a) == sha256_file(b), (
            "the working copy has drifted from the canonical artifact")


# --- a closeout's cost is read in ITS OWN shape ------------------------------

class TestProjectSessionCostShapes:
    """Three shapes exist because three generations of closeout exist.

    The behavioural closeout states `money.all_in_usd` and neither older key,
    so `$2.5425` of settled spend sat outside the project cumulative entirely
    while every individual record was correct. Adding the shape is half the
    fix; the other half is that a cost which is genuinely unknown must stay
    UNKNOWN rather than becoming a silent `$0`.
    """

    def _mod(self):
        from maintenance.consolidation import derive_budget as m
        return m

    def _run(self, root: Path, name: str, doc: dict):
        rel = f"logs/stages/stage-1/{name}/runs/attempt1"
        d = root / rel / "closeout"
        d.mkdir(parents=True, exist_ok=True)
        (d / "outcome.json").write_text(json.dumps(doc))
        idx = root / "logs/index.json"
        cur = json.loads(idx.read_text()) if idx.is_file() else {"runs": []}
        cur.setdefault("runs", []).append(
            {"experiment_id": name, "run_id": "attempt1", "root": rel})
        idx.parent.mkdir(parents=True, exist_ok=True)
        idx.write_text(json.dumps(cur))

    def _one(self, root: Path, name: str):
        rows = [r for r in self._mod().project_sessions(root)
                if r["experiment_id"] == name]
        assert len(rows) == 1, rows
        return rows[0]

    @pytest.mark.parametrize("doc,cost,shape", [
        ({"budget": {"this_attempt": 1.5}}, 1.5, "budget.this_attempt"),
        ({"cost": {"actual_usd": 2.0}}, 2.0, "cost.actual_usd"),
        ({"money": {"all_in_usd": 2.5425}}, 2.5425, "money.all_in_usd"),
        #: Affirmatively nothing: no resource ever existed to bill.
        ({"provider_resource_created": False, "money": {"spent_usd": 0.0}},
         0.0, "no_provider_resource"),
    ])
    def test_each_shape_is_read_and_names_itself(self, tmp_path, doc, cost,
                                                 shape):
        self._run(tmp_path, "exp", doc)
        got = self._one(tmp_path, "exp")
        assert got["cost_usd"] == pytest.approx(cost)
        assert got["shape"] == shape

    @pytest.mark.parametrize("doc", [
        {},
        {"money": {"gpu_actual_usd": 3.0}},          # not the all-in key
        {"provider_resource_created": True},          # a resource DID exist
        {"provider_resource_created": None},          # says nothing
        {"cost": {}, "budget": {}, "money": {}},
    ])
    def test_an_unreadable_cost_stays_unknown_and_never_becomes_zero(
            self, tmp_path, doc):
        self._run(tmp_path, "exp", doc)
        got = self._one(tmp_path, "exp")
        assert got["cost_usd"] is None, got
        assert got["shape"] is None

    def test_an_unknown_cost_is_named_rather_than_summed(self, tmp_path):
        """`project_balance` must show it, not quietly drop it from the total."""
        m = self._mod()
        self._run(tmp_path, "priced", {"money": {"all_in_usd": 4.0}})
        self._run(tmp_path, "silent", {"provider_resource_created": True})
        bal = m.project_balance(
            tmp_path, {"cumulative_spend_usd_at_approval": None,
                       "cumulative_spend_at_approval_usd": 100.0}, 200.0)
        assert bal["spent_since_anchor_usd"] == pytest.approx(4.0)
        assert "silent/attempt1" in bal["sessions_without_recorded_cost"]
        assert "priced/attempt1" not in bal["sessions_without_recorded_cost"]

    def test_the_real_behavioural_attempt_is_priced_from_its_own_closeout(self):
        """The regression itself, against the committed tree.

        Pinned the attempt SET at first, which decayed the moment attempt4's
        chain was opened — the same consumer-narrower-than-its-producer shape
        the launch guards were corrected for. What must hold is per-attempt:
        each CLOSED attempt is priced from its own closeout in its own shape,
        and an attempt with no closeout yet is UNKNOWN rather than $0.
        """
        rows = {r["run_id"]: r for r in self._mod().project_sessions(REPO)
                if r["experiment_id"] == "phase_c2_behavioural"}
        assert {"attempt1", "attempt2", "attempt3"} <= set(rows), sorted(rows)
        #: The paid attempt, from the closeout's own all-in field.
        assert rows["attempt3"]["cost_usd"] == pytest.approx(2.5425)
        assert rows["attempt3"]["shape"] == "money.all_in_usd"
        #: Both retired chains created no provider resource, and say so.
        for a in ("attempt1", "attempt2"):
            assert rows[a]["cost_usd"] == 0.0
            assert rows[a]["shape"] == "no_provider_resource"
        #: An attempt whose chain is still being built has no closeout, so its
        #: cost is not yet knowable. It must read UNKNOWN: a prepared-but-
        #: unexecuted attempt priced at $0 would understate the campaign the
        #: moment it started billing.
        for run_id, row in rows.items():
            closed = (REPO / "logs/stages/stage-1/phase_c2_behavioural/runs"
                      / run_id / "closeout/outcome.json").is_file()
            if not closed:
                assert row["cost_usd"] is None, (run_id, row)
                assert row["shape"] is None, (run_id, row)
