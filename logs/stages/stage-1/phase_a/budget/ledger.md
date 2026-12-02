# phase_a: budget ledger (historical entries)

Moved here on 2026-12-02 from the project-wide `logs/budget/ledger.md` (sha256 `3148310ff089ae28bcd510e1a5d4a2a67a2b6d07537b495a03ebac35e47f7e6a` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
Costs are no longer kept here by hand: a run's cost is its own `closeout/outcome.json`; a grant's envelope and the project position are derived (`logs/budget.md`).

<!-- logs/budget/ledger.md lines 1418-1435 -->
## Provenance note on the $213.00 cap (recorded post-run, 2026-08-15)

The Phase-A authorization's `granted_by` field says the cap was raised on "the
maintainer's own words 'Raise it further, e.g. $213-214'". **That attribution is
imprecise and is corrected here rather than in the artifact.**

What actually happened: the assistant presented four budget options; that
sentence was the *option label the assistant authored*, and the maintainer
**selected** it. The approval is explicit and substantively valid — the
maintainer chose to raise the cap into $213–214 over three alternatives, and
$213.00 is the conservative end of that range. What the maintainer did not do is
type that sentence.

The artifact is **not** edited: `granted_by` is inside `authorization_sha256`,
and `phase_a.py` is inside the harness digest, so correcting the wording would
move both and force a rebuild and reissue for an attribution nuance that is not
an authorization defect. Recorded in prose, at the maintainer's direction.

