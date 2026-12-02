# d_series: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 129-208 -->
## 2026-10-03 — The family identity binds its bytes, and the provenance is clean

The three closure items from review, in the required order. `$0`. No GPU, no
search, no probes, no funding or envelope change.

- **`family_content_id` binds the 42 output files' BYTES.** It previously hashed
  `item id : problem_content_id` per role, which identifies which *source rows*
  the ids refer to and nothing about the behavioural item — `prompt_text`,
  `messages`, `gold`, aliases, tool schemas and every scorer field could change
  without moving it. This round had already found `battery_v2`'s RAG prompts
  drifting from the current renderer with every id intact, so the failure was
  demonstrated rather than imagined.

  ```text
  family_content_id  1e3445f1b6769169287f6d091e50086e3cf9b66398d1138af8f137b31e74cd58
  supersedes         c773fad0c658da76d6193e876c6a80e60b9a9b4f568f95a0813203080dfc196a
  ```

  The manifest records path, size, SHA256 and item count for each of the 42
  realized files. `serialize()` is the single function used for both the digest
  and the write, so a dry run's digest is the digest of what a write produces.
  `family.json` is excluded from its own hash. The per-role id/content digest
  stays as a readable secondary identity, and a test asserts that zeroing every
  one of them leaves the family id unchanged — which is what makes it secondary
  rather than load-bearing.

- **Every item is now checked on all four coordinates, independently.** The
  verifier previously rebuilt the committed pools and FINAL_PROMOTION, plus
  problem content for the three strata that declare a payload. That left the
  native/source-id protection for `rag`, `multihop`, `knowledge` and `tool`
  resting on the builder's word — and those are precisely the strata where the id
  coordinate is the only one with teeth, as the ten-row defect last round showed.

  It now takes the frozen exclusion **set** as a contract input — the set
  definition, never the builder's selection or admission result — and asserts
  `historical_render_id`, `source_key`, the rendered-prompt hash and
  `problem_content_id` against the complete baseline: recovery training, operator
  calibration, state evaluation, recovery search, final promotion and the
  D-series pools.

  `check_manifest` recomputes the family id from the bytes on disk rather than
  from the manifest's claim about them. Recomputing from the document would pass
  for a corruption that edits only the items, because then nothing in the
  document moved at all.

  Both mutations required by the review pass: a changed `gold` with `id` and
  `problem_content_id` intact fails the artifact digest alone, and a `rag` item
  given a real reserved recovery-training `source_id` fails the contract check on
  a stratum with no problem payload.

- **The design record points at reality.** It said `DESIGNED / NOT MATERIALIZED`
  with `family_content_id: null` while the manifest and the snapshot said six
  batteries existed. `_realization()` now derives status, the family id and the
  realization owner from whether the manifest exists, so building or removing the
  family moves it without an edit. Ownership is explicit: this record owns the
  **allocation and design**, the manifest owns the **realized family**. Stale
  current-state claims — "None is built", "unverified licences" — became
  historical explanation. The attribution pins `_authorizes` instead of a status
  string that is now derived.

  `current.json` reconciled: the top-level blocker, `next_starting_point` and
  `test_suites.next_work`. **The evidence blocker's source/capacity half closed at
  `main@bc31175f`; its realized-family half is under review on
  `prep/d-series-batteries`.** Neither record claims the whole blocker is closed.

- **Clean construction provenance, in the required order.** Code committed first
  (`29f99b9a`), worktree clean, then rebuilt. The manifest records
  `git_commit 29f99b9a, dirty: false` rather than the earlier dirty tree, and
  `P12.2` keeps that commit reachable after any squash because the source branch
  is preserved.

  **The membership is byte-for-byte identical.** All 42 role/stratum files, all
  5,700 items, every id in every position unchanged — only the stronger family
  identity moved, which is exactly the expected outcome. Had any membership
  changed, this round would have stopped and reported instead.

Validation: D-series 136 passed, `tests/docs` 158, both regenerators at a fixed
point, independent family verifier 8/8. No `src/` change, so no core suite and the
CUDA ledger is untouched.

<!-- logs/budget/decisions.md lines 209-282 -->
## 2026-10-03 — The six-role D-series family is built, hash-bound and verified

All six behavioural batteries exist, **before any D1 outcome**. `$0` data work.
No GPU, no recovery probes, no D1 search, no funding or envelope change.

```text
family_content_id  c773fad0c658da76d6193e876c6a80e60b9a9b4f568f95a0813203080dfc196a
allocation rule    v3  f6047343c1c1ad2172f500e979c704c1
roles              d1_screening d1_confirmation d2_screening
                   d2_confirmation d3_screening d3_confirmation
each role          950 prompts, 850 scorable, the frozen 7-stratum mixture
items              artifacts/stage3/d_series_behavioural_v1 (22 MB, gitignored)
record             logs/shared/analyses/autoinit_d_series_family_manifest.json
```

- **Allocation rule v3**, because v2 was incomplete and the builder proved it. v2
  enumerated the split-aware id scheme for the **three** strata the source
  decision touched; all **seven** are ranked, so all seven schemes decide which
  candidate wins. v3 derives the enumeration from `identity.ID_SCHEME` so it
  cannot fall behind the code again. Caught **before any row was drawn**, which is
  the only time it is cheap.

  v1 and v2 are both preserved and both recompute to their committed ids.
  **v2 is preserved as a JSON snapshot, not as a function** — reconstructing v1 in
  code had already nearly moved its hash, and a snapshot cannot acquire a stray
  trailing comma.

- **Selection is `rank_take`, the historical function**, with each role's frozen
  rank domain. The D-series adds exactly two things on top: the split-aware item
  identity, and the problem-content coordinate filtering the pool before ranking.
  Every item's **content** — prompt, gold, every scorer field — is the historical
  renderer's output verbatim, which the verifier checks field by field.

- **The independent verifier found a real isolation defect, and it was mine.** Ten
  rows across `rag` and `multihop` were already consumed by FINAL_PROMOTION and
  passed every coordinate:

  * the **id** coordinate missed them because the historical exclusion set holds
    `squad-val-<key>` while a D-series row's id is
    `squad-squad_v2-validation-<key>` — changing the id scheme moved the rows out
    of the namespace the exclusion set is written in, and `battery_v2` stores no
    `source_key` to fall back on;
  * the **rendered-prompt** coordinate missed them because `battery_v2` was built
    before `RAG_INSTRUCTION` was reworded — "say you cannot answer from the
    context" became "say you cannot answer", so its prompt hashes no longer match
    what the current renderer produces;
  * the **problem-content** coordinate does not apply: `rag` and `multihop` have
    no declared problem payload.

  So the id coordinate had been carrying the load for these strata, and changing
  the id scheme silently removed it. The build now also excludes on each
  candidate's `historical_render_id`, which applies the historical coordinate in
  the historical namespace. **This is why the verifier re-derives instead of
  checking the builder's own claims** — a verifier that imported the selection
  would have agreed with the bug.

- **Six checks, all passing, all able to fail.** Counts and the 950/850
  denominators; renderer/scorer parity field by field; pairwise disjointness
  across all six roles on all three coordinates; isolation from every historical
  reserved population; no role containing a recovery-training problem; and the
  manifest describing the items on disk. Each has a mutation test that corrupts a
  loaded copy and asserts the check reports it.

- **The build is deterministic**: `family_content_id` and every per-role item
  digest are identical across rebuilds. Only `code_state` differs, and
  `family_content_id` does not hash it.

- **What is NOT authorized by this**: GPU qualification, D1 search, recovery
  probes, formal D1 funding, a per-session envelope change. The evidence blocker
  is now a maintainer judgement rather than a measurement.

Validation: D-series 127 passed, D1 43, `tests/docs` 158, both regenerators at a
fixed point. No `src/` change, so no core suite and the CUDA ledger is untouched.

<!-- logs/budget/decisions.md lines 283-361 -->
## 2026-10-03 — Allocation rule v2, and one authoritative eligible count

The two cleanup steps the review required before materialization. `$0`, no
battery built, nothing admitted.

- **One authoritative eligible count per stratum.** The record carried two
  machine-readable values called eligible: `eligible_rows.count` (463 / 5,433 /
  4,670) and `against_the_family_shortfall.eligible_rows` (464 / 7,043 / 4,670),
  the second with prose saying the problem-content key was still owed. The
  duplicate is **removed**, not updated — that block now carries
  `eligible_ref: "eligible_rows.count"` and derives `headroom` from the
  authoritative count.

  The regression is **path-based, not name-based**: a numeric eligible-ish field
  is permitted at exactly `eligible_rows.count` and nowhere else. A whitelist of
  the key *name* would have accepted the copy that caused this, since it was
  called `eligible_rows` too. Mutation-verified by reintroducing a duplicate
  under a different name.

- **The record describes current state.** `proposed_source_decision` →
  `source_decision`, marked DECIDED and IMPLEMENTED with the proposal reasoning
  left in this file where it belongs. Removed from the owed list: the source
  decision, the MATH pin, the problem-content key, the GSM training-content
  repair, the download decision. What remains owed is the GSM8K renderer and the
  materialization decision — and a `_what_is_no_longer_owed` field says which
  items were closed, because a list that silently shrinks is hard to audit.

  Also retired: the module docstring's claim that no candidate is called eligible
  and the third source is not downloaded, and the trap saying the eligible chain
  has not run.

- **ALLOCATION RULE v2.** v1 bound two isolation coordinates and ranked on the
  historical stable id. Both are now wrong: there are three coordinates, and new
  D-series rows use a split-aware item identity — which is what the ranking
  hashes, so it decides *which* rows are selected. Neither can be deferred to
  `family_content_id`, because by materialization the selection has happened.

  v2 binds: every role's rank domain and the base digest; the **ranking
  stable-id semantics** (split-aware for new rows, unchanged for historical);
  **three** isolation coordinates with the reserved populations including the
  training corpus *by first user problem* and every prior D-series role; the
  **frozen review** (602 excluded, 43 retained, pre-outcome); and the **source
  policy** for all three strata with the excluded populations named.

  ```text
  v1  ced017a1f3f155ba5aaf383e61156c12   superseded, still recomputable
  v2  <see battery_family.allocation_rule_id()>   live
  ```

  **v1 is not mutated.** Its shape is preserved by `allocation_rule_v1()` so a
  reader holding the old id can recompute it. That nearly failed: factoring v1's
  `distribution_identity` into a shared helper left a trailing comma, so the
  helper returned a one-element **tuple** and v1's id moved to `8d266c70`. It was
  caught only because `V1_RULE_ID_AS_COMMITTED` existed to compare against — a
  function preserved for reproducibility with nothing pinning it is not
  preserved. There is now a regression, plus a parametrized check that every
  bound section moves the v2 hash when mutated.

  What stays out of the rule: per-file **digests** and realized item lists, which
  describe what was drawn rather than how. The line moved from v1 for a stated
  reason — a source *policy* decides the candidate pool, so it belongs in the
  rule; a file digest does not.

- **The family record no longer calls the sources an open decision.** Its
  `blocker` said "THREE strata cannot fund six roles". It now says capacity is
  CLOSED, names the evidence record that owns the figures rather than copying
  them, and states the two remaining non-capacity blockers. The per-stratum
  shortfalls move to `shortfall_against_the_original_pins` — what they are now is
  the history of a closed problem.

- **GSM8K's 5,433 is conservative capacity evidence, not rendered membership.**
  It was derived with the historical positional renderer participating, and the
  D-series renderer will use the split-aware identity, so the false collisions
  disappear and the realized pool may differ. Recorded as a trap in the evidence
  record. A change there needs no new source decision.

Validation: D-series 105 passed, D1 43, `tests/docs` 158, both regenerators at a
fixed point. No `src/` change. No core full suite, no historical suites, no GPU.

<!-- logs/budget/decisions.md lines 362-447 -->
## 2026-10-03 — The source decision implemented: all three strata have final capacity

Maintainer source decision of 2026-10-03, implemented. **No battery
materialized, nothing admitted, no GPU, no funding or envelope change.**

- **`eligible` now means one thing.** The record had said "no row is called
  eligible" beside `eligible_rows = 464`, and the CLI printed both "ELIGIBLE" and
  "NO ROW CALLED ELIGIBLE". Survivors of the contract as it exists are
  `current_exact_chain_survivors`; **eligible** is reserved for the output of the
  **strengthened** chain. The guard enforcing it is now **structural** — no
  count-bearing field may be named `eligible` outside the strengthened output —
  because the previous prose-keyword version needed a new exemption every time
  the record legitimately explained its own terminology, and a guard that gets
  widened on every run stops guarding.

- **One new concept, in the D-series application layer**:
  `identity.py :: problem_content_id` — `sha256(norm(<problem>))`, payload
  declared per source (MBPP `text`, GSM8K `question`, MATH `problem`). It
  **supplements** native provenance, the split-aware item id and the historical
  rendered-prompt exclusion. Three coordinates, kept separate: conflating the last
  two is what made `gsm8k-test-00000` name a different problem in two files.

  **The historical chain is NOT modified** — a test reads
  `excluded_identities`' source and fails if a problem-content key appears in it,
  because frozen C1/C2/C3 membership is reproducible only from the original.

- **Final strengthened-chain capacity. All three clear their shortfalls.**

  | stratum | upstream | current contract | **eligible** | 6-role short | headroom |
  | --- | --- | --- | --- | --- | --- |
  | `code` | 474 | 464 | **463** | 321 | +142 |
  | `gsm8k` | 7,473 | 7,043 | **5,433** | 11 | +5,422 |
  | `math_verified` | 5,000 | 4,670 | **4,670** | 830 | +3,840 |

  `code` is 464 → 463 exactly as the review predicted. **`gsm8k` loses 1,610 to
  problem content, and 0 recovery-training rows survive** — asserted directly by
  recomputing the survivor set, not inferred from the subtraction.

- **A hole in my own first implementation, found and closed.** It recovered
  reserved problem content only through a native key, so for GSM8K — which has
  none — it reported **430 reserved problems as unrecoverable** while their text
  sat in the pools' `prompt_text` all along. An unrecoverable reserved problem is
  a gap in the isolation, so over-reporting one is not a safe error.
  `RENDERED_PROMPT_IS_THE_PROBLEM` now declares, per source, whether the rendering
  *is* the problem — and a test renders real rows and checks the declaration
  against the renderers. Both strata now report **0 unrecoverable**.

- **The frozen duplicate review is DATA, not a threshold.** The maintainer's
  ruling on all 44 pairs is recorded in `identity.py`: task 602 **excluded**
  (exact same problem text as consumed 217), the other **43 retained** (min vs
  max, even vs odd, area vs perimeter, first vs last, sum vs product). Frozen
  before any D1 outcome exists. Worth noting what carries the weight: the exact
  content key catches 602 by itself, so the review's load-bearing contribution is
  the **43 retentions** — a Jaccard cutoff would have discarded all of them.

- **`math_verified` is pinned, fetched and measured.**
  `EleutherAI/hendrycks_math` at the immutable revision
  `21a5633873b6a120296cce3e2df9d5550074f4a3`, licence **mit**, **test splits
  only** — seven files, 1.879 MB, SHA256 recorded per file, no train file
  fetched. **5,000 test rows**; MATH-500 is a measured **exact subset** (500/500
  found), so the new capacity is **4,500** rather than the "~4,500" previously
  quoted from a card.

  Adapter: `problem→problem`, `type→subject`, `solution→gold` via
  `boxed_answer`, and **`level` needed a mapping the contract did not name** —
  upstream emits `"Level 3"` where the frozen stratum stores `3`. Passing it
  through would have put a string where consumers expect an integer and turned a
  level stratification into one bucket per string. Parity holds: the rule
  reproduces the frozen gold on **500/500** pinned rows and agrees on **500/500**
  shared problems. A row with no boxed answer, or a config whose `type` disagrees
  with the mapping, is refused rather than admitted.

  Recorded as a **NEW behavioural population**: historical C1/C2/C3/A3 scores are
  not imported or compared.

- **`gsm8k` remains BLOCKED on its renderer.** 5,433 is its content-contract
  capacity, not permission: the positional renderer still collides with the
  consumed test split on every id it emits. The split-aware scheme
  (`gsm8k-main-train-00000`) exists in `identity.py`; building the rows is not
  authorized and was not done.

Validation: D-series 94 passed (new layer, two guards mutation-verified), D1 43,
`tests/docs` 158, both regenerators at a fixed point. **No `src/` change**, so the
CUDA ledger is untouched. No core full suite, no historical suites, no GPU. The
only network use was the authorized MATH fetch.

<!-- logs/budget/decisions.md lines 448-535 -->
## 2026-10-03 — Chain parity, and the gap it found that a wrong measurement hid

A `$0` evidence-parity correction on review. Still **nothing pinned, nothing
materialized**. The previous round's capacity figures were not measured under the
live contract, so they were not capacity figures.

- **The chain is now IMPORTED, not reproduced.** `source_evidence.py` calls
  `build_c1_confirmation_battery.excluded_identities` and applies it with the
  same `rank_take` the builder uses, so what is excluded and how — FINAL_PROMOTION
  by id and prompt hash, recovery search by id *and* `source_key`, the whole
  training corpus by `source_id` plus a hash of every session's non-assistant
  messages **joined**, and the two Stage-1 assets by `source_id` — is the
  builder's definition. The first version omitted FINAL_PROMOTION entirely and
  hashed only each session's **first user turn**.

  **Parity is demonstrated, not asserted.** Re-deriving the frozen
  `c1_confirmation_v1` from the pinned sources with the imported chain reproduces
  its committed membership **exactly** — 150/150 gsm8k and 100/100 code.
  Membership, not order: the committed file is id-sorted while `rank_take`
  returns rank order, and asserting order would have pinned a serialization
  detail. Mutation-verified: pointing the battery input at a missing path breaks
  the re-derivation.

- **The four levels are now separate**, because collapsing them is how a
  baseline-only remainder became "capacity":

  | stratum | upstream | baseline survivors | + D-series isolation | eligible (exact identity) | 6-role short |
  | --- | --- | --- | --- | --- | --- |
  | `code` | 474 | 464 | 464 | **464** | 321 |
  | `gsm8k` | 7,473 | 7,343 | 7,043 | **7,043** | 11 |
  | `math_verified` | — | — | — | not measurable | 830 |

  Only the last column is called eligible, and only under the chain **as it is**.

- **A SECOND, larger gap, found only by getting parity right.** The chain hashes
  each training session's non-assistant messages **joined**, and every one of the
  11,174 sessions carries a system message — so that hash can never equal a bare
  rendered question. Measured: the joined-hash set and the first-user-turn-hash
  set are **disjoint**. For a new upstream source there are no corpus
  `source_id`s either, so the training-corpus protection is **INERT**: it catches
  **0 of the 1,708** gsm8k train rows that are literally in the recovery-training
  corpus.

  **No historical battery is contaminated** — measured, not assumed: 0 of 1,319
  gsm8k test rows and 0 items in any committed pool appear as a corpus first
  turn. The corpus drew gsm8k from `main/train` and every battery from
  `main/test`, so **split separation** did the protecting and the inert hash was
  never load-bearing. The proposed gsm8k extension *is* that train split, which
  makes this the first case that would have relied on it.

  **The wrong measurement had hidden this.** Comparing first user turns reported
  1,708 exclusions the chain would never make — a remainder of 5,765 against the
  chain's actual 7,043. A non-parity measurement that is accidentally *stricter*
  than the contract it claims to describe conceals the contract's hole instead of
  finding it.

- **The source-decision PROPOSAL is recorded**, per the review, as a proposal:
  MBPP's other splits at the same pin for `code`; `openai/gsm8k` `main/train` for
  `gsm8k` but **blocked twice** — the positional renderer cannot be reused and
  the training-corpus gap must be closed first; and the canonical Hendrycks MATH
  **test** split as a candidate to pin and measure. Provenance and
  problem-content are required to stay **separate coordinates** in every new id
  scheme.

- **The duplicate review list is reviewable, not a threshold.** 44 bare-problem
  pairs at Jaccard ≥ 0.8, each with both problems and both native `task_id`s so a
  human can read the pair — one of them identical text (602 vs 217). It is 44 and
  not 43 because the screen's Jaccard bands exclude exact matches, counting them
  separately; the review list includes them, since an identical problem is the
  first thing a reviewer must see. The threshold selects what is looked at and
  **excludes nothing**.

- **MATH readiness was established without a download.** Upstream carries
  `solution` and no `answer`, so the adapter must derive the gold — and the rule
  `boxed_answer(solution)` reproduces the existing stratum's own `answer` field
  on **500/500** pinned rows. So the adapter is the *same* correctness semantics
  rather than a new one arriving with a new source, verified at `$0` before any
  bytes move. The subject/level distribution baseline is recorded now so the owed
  shift measurement cannot choose its own baseline afterwards.

- **Two residual state strings cleaned:** `test_suites.next_work` named the
  superseded `909d1c8b` tree, and `core` called `b0ca0fec` "this branch" when it
  belongs to the retained D1 source lineage.

Validation: D-series 71 passed, D1 43, `tests/docs` 158, both regenerators at a
fixed point. No `src/` change, so the CUDA ledger is untouched. No core full
suite, no historical suites, `$0`, no network.

<!-- logs/budget/decisions.md lines 536-609 -->
## 2026-10-03 — D-series source evidence: measured, `$0`, offline, nothing pinned

Step 1 of the recorded sequence. **AUTHORIZES NOTHING and MATERIALIZES NOTHING.**
No source pinned, no battery built, no row called eligible. Owner:
`logs/shared/analyses/autoinit_d_series_source_evidence.json`, generated by
`scripts/experiments/stage-1/phase_d_series/source_evidence.py`.

**It cost `$0` and needed no network.** Two of the three candidates live in
repositories already pinned at a frozen revision, and the candidate files are
already in the local hub cache — so licence, redistribution and the revision pin
are **inherited**, and the counts were measurable offline. GSM8K is **MIT** and
MBPP is **CC-BY-4.0**, read from the pinned snapshots' own READMEs.

| stratum | candidate | upstream rows | overlap: consumed / training | remaining, exact-match only | 6-role shortfall |
| --- | --- | --- | --- | --- | --- |
| `code` | MBPP `full/train`+`validation`+`prompt`, same pin | 474 | 0 / 0 | 474 | 321 |
| `gsm8k` | `openai/gsm8k` `main/train`, same pin | 7,473 | 0 / **1,708** | 5,765 | 11 |
| `math_verified` | upstream Hendrycks MATH | **not measured** | — | — | 830 |

**Three findings that change which option is cheapest.**

1. **GSM8K is a RENDERER BLOCKER, and it looked like the easy one.** `make_gsm8k`
   builds its id from the row's **position in the file** —
   `gsm8k-test-{_index:05d}`. Rendering `main/train` produces **1,319 ids that
   collide with the consumed test split, and zero of them are the same
   question**. Every colliding id would name a different problem than the
   already-consumed row holding it, and ids are what the exclusion chain, the
   frozen batteries and every score record key on. A split-aware id scheme is
   required first, and changing an id scheme is a data decision, not a refactor.
   The stratum that is 11 items short carries the highest identity risk.

2. **The exclusion chain has no near-duplicate stage, and that is not
   hypothetical.** It isolates on a stable id AND a normalized rendered prompt,
   compared **exactly**. MBPP `full/train` task **602** is the same problem as
   the already-consumed `full/test` task **217** — different `task_id`,
   different test asserts, so both keys differ and **the duplicate passes the
   chain**. On bare problem text, 1 exact duplicate, 3 at Jaccard ≥ 0.9, 43 at
   ≥ 0.8. Cross-split expansion needs a problem-text key added, or an explicit
   review at a threshold — and the threshold is a maintainer decision, because
   one invented here would be a guess wearing a number.

3. **The exclusion set is smaller than it looks.** All 51 Stage-1
   calibration/state-eval items in these strata trace into `corpus_v2`, so
   excluding the training corpus already excludes them. They carry token ids
   rather than text and cannot be compared by content at all — a test asserts the
   provenance holds, because if it stops holding the remainder is overstated.

**`math_verified` is reported as not measurable, which is the finding.** It is a
different repository, absent from the cache, so no count or overlap can be
derived offline. Pinning it is a maintainer data decision and downloading a new
dataset needs approval (AGENTS.md P15, §4.4). What is owed after pinning is
listed in the record, including renderer parity: `make_math_verified` reads
`unique_id`/`subject`/`level`/`problem`/`answer`, and an upstream release with
different field names needs a renderer — which is a new id scheme again.

**Two traps are named** so the obvious-looking answers are not taken: GSM8K's
`socratic` config is the same problems with different answer renderings, and
MBPP's `sanitized` config is a verified **subset** of `full`. Neither adds
capacity, and treating either as capacity would put one problem into two roles of
a family whose point is disjointness.

**What is still owed before anything is materialized:** the maintainer source
decision per stratum; a revision pin and digest for anything newly pinned; the
live exclusion chain run against the pinned candidate (its output is the first
eligible count); a ruling on near-duplicate handling and its threshold; a
split-aware id scheme wherever a renderer blocker stands; and renderer parity
re-checked after any id or field change.

Validation: D-series 55 passed (12 new, two guards mutation-verified), D1 43
passed, `tests/docs` 158 passed, both record regenerators at a fixed point. The
record is declared in `stage_attribution.py` rather than hand-written into
`logs/shared/README.md`, which is generated — the first attempt edited the
generated file and was reverted.

<!-- logs/budget/decisions.md lines 1270-1354 -->
## 2026-10-03 — The D-series behavioural battery family, frozen before any outcome

- **Context:** the D-series needs six behavioural batteries — D1/D2/D3 x
  screening/confirmation — and **zero** can be drawn. `c1_confirmation_v1` must
  stay held out (B was promoted on it; C2's, C3's and A3's results were measured
  on it) and the pool under the frozen C1 mixture is exhausted at
  `math_verified`. The alternative to deciding this now is a one-off workaround
  per experiment, each chosen after the previous result is known — which is how
  a held-out battery stops being held out.

- **Decision:** define a **family**, `d_series_behavioural_v1`, and freeze its
  allocation rule **today, before any D1 outcome exists**. Owner:
  [`scripts/experiments/stage-1/phase_d_series/battery_family.py`](../../../../../../scripts/stages/stage-1/families/d_series/battery_family.py);
  record:
  [`logs/shared/analyses/autoinit_d_series_battery_family.json`](../analyses/autoinit_d_series_battery_family.json).

  * **Six roles in a fixed build order**, each with its own frozen `rank_domain`
    string. Distinct domains give *independent* samples, not disjoint ones, so
    disjointness comes from the build order: each role excludes the five
    baseline isolation roles, both drawn behavioural batteries, and every
    D-role built before it — by stable id **and** by normalized prompt content,
    because either kind alone misses a real collision.
  * **No new selection code.** `battery_render.rank_take` already orders a pool
    by `SHA256(base_digest : rank_domain : stratum : stable_id)`; it is how
    `c2_screening_v1` was drawn beside `c1_confirmation_v1`. There is no seed
    and no date in the rule, so there is nothing an agent could choose after
    seeing a result.
  * **Two identities, frozen at different times.** `allocation_rule_id`
    (`ced017a1f3f155ba5aaf383e61156c12`) covers the roles, order, domains,
    mixture and exclusion chain and is computable with no pool and no source
    decision — which is what makes "frozen prospectively" checkable rather than
    asserted. `family_content_id` binds the source pins and realized item
    digests and is **null**: a value there today would be invented provenance.
  * **A new behavioural distribution, declared as such.** Stratum names,
    domains and counts are inherited unchanged from the C1 mixture (imported,
    never restated), so the balance and the 950/850 denominators are preserved.
    The *population* changes, so the family is not the C1 confirmation
    distribution: B's historical C1 number is not imported, and C0's SESOI is
    carried forward as a **recorded assumption** about this population rather
    than an inherited measurement. This is acceptable because every D-series
    comparison re-measures challenger and incoming incumbent together, on the
    same fresh battery, under one protocol — no D-series decision reads a
    historical score.

- **What the derivation found, and it corrects the D1 record above.** Six roles
  need `6 x` the mixture *at once*, and at that scale **three** strata are
  short, not one:

  ```text
  stratum         per role   x6    eligible   short   roles fundable
  math_verified        150   900         70     830                0
  code                 100   600        279     321                2
  gsm8k                150   900        889      11                5
  knowledge/multihop/rag/tool                      0            36+
  ```

  The capacity record's "zero batteries remaining, binding on `math_verified`"
  is the correct answer to a different question, and the resolution it records
  — extend the math source — unblocks **D1's two batteries and not the family**.

- **Alternatives considered:** a per-experiment battery decided when each
  experiment needs one — rejected, that is the workaround the directive
  forbids and its selection risk is cumulative across rounds; deal all six from
  ONE content-derived ordering instead of six chained domains — workable and
  rejected as a second mechanism beside `rank_take`, which already does this and
  is already verified; reduce `math_verified` to 70 per battery — rejected,
  `correct_overall` and its SESOI are defined **on** the mixture, so this is a
  C0-level redesign; round-robin dealing instead of per-role draws — no
  validity difference, and chained draws are what the existing builder does.

- **Risks:** the three short strata need source decisions this round does not
  take. `gsm8k` (short 11) and `code` (short 321) are answerable from files of
  repositories **already pinned at frozen revisions**, which inherits licence
  and renderer; MBPP's remaining splits may not cover 321, and if they do not,
  either a second code source or a smaller behaviour-only code component is a
  maintainer decision — and the second moves the 950 denominator of
  `usable_rollout_rate`. `math_verified` needs the full Hendrycks MATH release:
  a new dataset, so licence, revision, digests, renderer parity and
  contamination all have to be recorded before it is pinned. No source is
  pinned here and nothing was fetched.

- **Revisit when:** the maintainer rules on the three source extensions. Until
  then the family is DESIGNED / NOT MATERIALIZED / BLOCKED ON SOURCES, zero of
  six roles are fundable, and D1 cannot execute.

<!-- logs/budget/decisions.md lines 10283-10315 -->
## 2026-10-05 — Integration: the D-series Top-K protocol lands on `main`

- **Context:** the Top-K round is complete and reviewed. P12.2 requires one commit
  on `main` per integration and requires the range it collapses to be named, so a
  reader holding a commit hash from an experiment log can find which integration
  carried it.
- **The range:** source branch `prep/d-series-topk-tail`, merge base
  `df41bee031f1fc2b46f4c9f7fe7a8bf00c998c3e`. The exact tip and commit count
  are named by the squash commit on `main`, not here: a record cannot pin the
  commit that contains it without being false by one commit, and then two.
- **The source branch is NOT deleted.** 637 distinct commit hashes are cited by
  1,074 record files and resolve only through this branch's history;
  `cited_commits_are_reachable()` resolved all 637 in 0.28 s before the merge. The
  host's offer to delete the branch after a squash would silently invalidate every
  one of them.
- **What lands:** `reference_topk_tail_v1` at `K = 200` as the D-series KL
  protocol, wired from `SearchConfig.distribution_support` through `_expand_one`
  into every operator invocation and checked per measurement against the partition
  the state evaluator actually reduced over. Historical full-vocabulary identity is
  preserved by the field being absent at its default. Zero lower-bound violations,
  zero of eight DEPTH decisions moved, reference state 16.91 GiB → 137.5 MiB, the
  production DEPTH invocation measured at 19.9044 min, a `$21.4897` search session
  inside the `$30.00` envelope and a derived `$51.0829` D1 chain.
- **What it authorizes:** nothing. `phase_d1` remains outside
  `funds_formal_sessions_of`; no allowance, package cap, project cap or
  per-session envelope moved in this integration; formal D1 has not started.
- **Operational consequence:** a squash commit does not have the branch's commits
  as ancestors, so a fresh working branch is cut from `main` afterwards. Continuing
  on the old branch would re-apply the whole range at the next integration.
- **Revisit when:** preserving a cited branch becomes impractical — at which point
  how commit-bound evidence is re-anchored is a maintainer decision with its own
  record, taken BEFORE any branch a record cites is deleted.

<!-- logs/budget/decisions.md lines 10316-10364 -->
## 2026-10-05 — A DEPTH cost cell is one MEASURED operator invocation

- **Context:** three successive attempts to price the Top-K DEPTH cell were
  rejected on review, each for a different reason, and the third is the one that
  changes a rule rather than a number. a5 substituted an operator-only figure for
  a whole end-to-end cell and promoted a 12-candidate **mean** into `root_max`.
  a6 inserted two `cuda synchronize()` calls per group to split forward from
  reduction and measured its own instrument, 53% high. a7 removed the extra syncs
  but timed a **shadow** of the production scorer: the driver had reimplemented
  the candidate inner loop, so it never paid `active.prediction_weights_for`, the
  weighted reduction, the `values.tolist()` host transfer that IS production's
  synchronization, the per-subtype collection, `domain_balanced_score`, or the
  reference-sketch cache fill — and it synchronized once per candidate where
  production synchronizes once per group.
- **Decision:** a DEPTH cost cell's operator term is measured by timing **one real
  `impl.execute(ctx)` invocation** per calibration profile, at the max over
  profiles, and never by multiplying a per-candidate figure by a candidate count.
  The timing context is built by the same helpers `BeamSearch._expand_one` uses,
  and a test reads core's own keyword set by AST so a field added to the
  production path cannot be missed in the timing path.
- **Why this is a rule and not a repair:** `_expand_one` records
  `operator_seconds` around `impl.execute(ctx)`. That number already contains the
  packing, the reference-cache fill, every candidate of every round, the greedy
  bookkeeping and the child construction. `candidates × per-candidate` is a
  different quantity from the one the committed cost table holds, so it cannot be
  compared against it however carefully it is measured.
- **A diagnostic split may never price.** `AADISTILL_DEPTH_SYNC_TELEMETRY=1` and
  the driver's own split remain available for attribution and are refused as a
  pricing basis by `_topk_production_basis`, which also requires
  `measurement_path == "operator_execute_v1"` — so a5's, a6's and a7's records
  all yield no basis and the envelope reads `UNRESOLVED` by mechanism.
- **Alternatives considered:** interpolating between a6 and a7 (rejected: a6 has
  more synchronizations than production and a7 fewer, so the true value is not
  between them by construction); extracting the operator's scoring closure into a
  shared callable (rejected for now: it edits a frozen operator's hot path to
  obtain a measurement that timing the whole invocation already gives); measuring
  round 0 and adding a separately measured fixed term (rejected: two measurements
  and an addition where one measurement is available).
- **Consequence for an accepted derivation:** `round_zero_is_the_compute_ceiling`
  shrank to `a_deeper_parent_is_a_smaller_model`. Two of its three premises were
  load-bearing only while the operator term was extrapolated from round 0; they
  remain true and remain tested, and they no longer price anything.
- **Risks:** one invocation per profile is a single observation per cell rather
  than a distribution. The per-candidate spans are still recorded, from a
  timestamp in the execution-only observer rather than a synchronization, so the
  dispersion remains visible — as description, not as the ceiling.
- **Revisit when:** a DEPTH operator changes its fixed setup materially, or a cell
  is needed for a parent that is not bounded by the root.

<!-- logs/budget/decisions.md lines 10365-10422 -->
## 2026-10-04 — Replace the D-series full-vocabulary KL with reference-Top-K + tail

- **Context:** the D-series scoring contract reduced KL over the full 151,936-token
  vocabulary. The persistent reference state scales `O(T·V)`, which the completed
  full-vocab GPU qualification confirmed is the dominant DEPTH scaling problem:
  its reference cache, its KL reduction work and its state-eval reference storage
  all carry the vocabulary dimension.
- **Decision:** before any formal D1/D2/D3 experiment, adopt
  `reference_topk_tail_v1` with **`top_k = 200`**. Support is the Top-K tokens of
  the **REFERENCE** distribution at each prediction position; every token outside
  that support is aggregated into one `K+1` tail bucket. D1, D2 and D3 all use
  this one protocol. The full-vocabulary reducer is retained as an oracle, not
  deleted.
- **This is a scientific protocol amendment, not an execution optimization.**
  Top-K + tail is not mathematically identical to full-vocabulary KL, so it moves
  scientific identity: the DEPTH operator's config/state identity, the
  `StateEvaluator`'s `measurement_protocol_id`, the search protocol that inherits
  it, and the D-series design hash.
- **K is not an outcome-selected parameter.** `K = 200` is maintainer-selected for
  the D-series. There is NO K sweep and K must not be tuned against D1/D2/D3
  results.
- **Alternatives considered:** keeping full-vocab and buying more memory (does not
  scale to D2/D3 and leaves the `O(T·V)` reference cache); candidate-defined
  Top-K as in the SDPO reference (incompatible with our forward-KL semantics,
  which require reference-defined support); a K sweep (rejected — it would make K
  an outcome-selected parameter).
- **Expected upside:** persistent reference state goes from `O(T·V)` to `O(T·K)`,
  with reductions in reference cache size, KL reduction work, cached-reference
  recomputation pressure and state-eval reference storage.
- **Risks:** it is a different measurement, so a discrete decision may move
  relative to the historical full-vocab path. That is an expected consequence of
  an authorized protocol change, not a failure. It does **not** yet remove the
  output head's `O(V)` compute or the instantaneous candidate `[B,T,V]` block, and
  no claim of `O(K)` output-head memory may be made until a vocab-streaming or
  chunked output path exists.
- **Reference examined:** `lasgroup/SDPO @ 7c457fc1b1f636ae794eb0362ba37d4743b06fbc`
  — used for normalized top-k log probabilities, the optional aggregate tail
  bucket, the numerically stable complement probability, and gathering the
  compared distribution on one fixed support. Its local student-top-k support
  policy is deliberately **not** adopted.
- **Budget:** GPU adoption validation authorized from the existing **engineering**
  allowance, campaign ceiling up to **$8.0000**, inside the already-authorized
  engineering and project headroom. No formal allowance is touched.
- **Consequence for D1's claim boundary:** the full-vocab qualification showed
  `all_v1@bsz=1` vs `all_v1@bsz=3` moves 3 of 4 fixed-path selections while
  `all_v1@bsz=3` vs `supervised_target_v1@bsz=3` moved none of that path's
  selected digests. D1 therefore may **not** claim the position policy is its only
  changed axis. D1 becomes an optimization/challenger experiment against incumbent
  B over the combined protocol, not a clean causal attribution to position
  weighting.
- **Formal D1 remains NOT AUTHORIZED.** `phase_d1` is not added to
  `funds_formal_sessions_of`; the formal allowance and the per-session envelope
  are unchanged. The per-session envelope stays UNRESOLVED until Top-K is
  measured, so the full-vocab repricing is explicitly not the final price.
- **Revisit when:** the Top-K adoption qualification is complete and reviewed. The
  next maintainer decision after that is the final formal D1 funding/envelope
  authorization.

<!-- logs/budget/decisions.md lines 10469-10516 -->
## 2026-10-13 — R0 → D2 → D3 on a shared behavioural evaluation; reuse D1's B/q2 evidence

- **Context:** after D1's NO-GO, the maintainer accepted the `scored_v1`
  direction and decided that D2 and D3 must not retrain the B and q2 controls
  D1 already trained, evaluated and scored. D1 left ten B/q2 units (2 screening
  + 3 confirmation seeds each), with checkpoints retired but per-sample rows,
  raw generations, training identities and hashes preserved.
- **Decision (maintainer):**
  1. Order: R0 (pre-vocabulary row-selection GPU validation) → D2 (teacher
     reference confidence) → D3 (student confidence) → Stage-0
     teacher-native. R1's $0 corpus work may run in parallel; its profile
     never enters D2/D3.
  2. D2/D3 each run a full search under their own objective. q2 is not
     recompressed. B stays the standing incumbent and the anchor.
  3. A new, versioned **shared behavioural evaluation protocol** reuses
     `d1_screening` / `d1_confirmation`, D1's seeds, recipe and evaluation
     protocol, and imports B's and q2's measured units. The frozen family
     roles, D1's records and NO-GO, and the reserved d2/d3 batteries are not
     changed.
  4. New GPU spend, R0 included, needs its own explicit grant.
- **Implemented under it (engineering, $0):** the protocol
  `d_series_shared_eval@v1`, `protocol_hash` `5ed198ae…`, with its audit and
  design (`logs/stages/stage-1/families/d_series/plans/`):
  - 10/10 units verified, re-scored byte-exactly from the raw generations;
  - D1's verdict and ranking re-derived identically through the shared path;
  - D2/D3 controlled jointly at a one-sided α of 0.025 each;
  - a pass on the shared rows nominates for fresh confirmation and never
    promotes.

  The R0 plan, an ungranted campaign and launch repairs are under
  `logs/stages/stage-1/families/d_series/validations/prediction-rows-r0/v1/`.
- **Alternatives considered:**
  - **Retrain B and q2 per experiment:** about $31 more across D2 and D3, and
    the retrain would be a new draw, not the artifact D1 measured.
  - **Rename the old batteries and keep their GO rule:** rejected. It hides
    the adaptive reuse and the cross-session boundary.
- **Expected upside:** D2/D3 GPU money goes to their own candidates: 2K + 3
  probes per experiment instead of 2K + 8.
- **Risks:**
  - Both shared rungs have been observed.
  - The candidate and its controls are trained and generated in different
    sessions; this is pinned by identity, not measured.
  - D2 and D3 share B's rows, so their tests are dependent.

  Each is bounded in the protocol's statistics and claim boundary.
- **Revisit when:** R0 is granted, a D2 preregistration is put forward, or a
  `SHARED_GO` makes the fresh-confirmation control question concrete.

<!-- logs/budget/decisions.md lines 12038-12146 -->
## 2026-10-17 — Maintainer final decision: D-series CLOSED; D1 + scored_v1 adopted as the forward baseline

- **Decision (maintainer, final).** CLOSE D1, D2 and D3, and ADOPT D1's
  initialization methodology together with `prediction_rows="scored_v1"` as
  the official forward baseline.
  - It is a baseline **selection**, not a verdict. D1's confirmation stays
    **NO-GO**: q2 scored 102/2550 correct against B's 103/2550 on the three
    confirmation seeds.
  - The maintainer's stated grounds:
    - equivalent measured correctness;
    - materially higher usable rollout (about 68.91% vs 59.40%);
    - target-aware scoring, so no structural decision is optimized on
      irrelevant positions;
    - Top-200 + tail cuts reference storage and reference-side KL work;
    - `scored_v1` removes output-head work at unscored positions;
    - D2 established no improvement worth adopting;
    - D3 established no behavioural advantage.
  - `scored_v1` is **mandatory** in the forward profile. R0's GPU evidence is
    sufficient, and no further validation is owed.
- **The baseline.** Defined in one versioned record,
  `configs/shared/baselines/initialization_forward_baseline_v1.json`
  (`stage1_init.d1_target_aware.scored_v1@v1`), selected by its sha256 in
  `configs/shared/baselines/selection.json`.
  - **Operators.** `ffn.activation_importance_v0`,
    `depth.causal_kl_greedy_v1`, `width.global_pca_v0`,
    `attention.activation_importance_v1`. Each is bound by its signature
    hash.
  - **Scoring.** `positions.supervised_target_v1@v1`, with
    `reference_topk_tail_v1` at K=200.
  - **KL references.** DEPTH uses the intact current parent; state
    evaluation uses the lineage root (the original teacher).
  - **Search.** `beam.delayed_prune@v1` (width 6, warm-up 1) with
    `beam.pareto_multi_objective@v2`.
  - **Execution.** Micro-batch 3, `length_sorted_v1`, `scored_v1`. The
    fingerprint is `e627f461…` under cuda/bf16/fp32.
  - **Resolution.** `aadistill.initialization.baseline` is the generic
    resolver: it names no experiment and checks every term against what the
    core ships. `shared.forward_baseline` is this project's single entry
    point.
  - **Derived views.** The checkpoint registry's q2 row and
    `current.json :: forward_baseline`.
  - **Core defaults unchanged.** `ExecutionConfig` still defaults to
    `all_v1`, so every historical identity stays byte-identical. Forward work
    takes its profile from the record.
- **Identities kept apart.**
  - **Historical reference initialization:** D1-q2, state `afd50c9f…`,
    digest `3a4b4ede…`.
    - It was materialized under `all_v1`, fingerprint `956a6951…`.
    - Its identity is unchanged.
    - The finalist-rematerialization campaign reproduced it exactly.
  - **Forward profile:** **NOT MATERIALIZED.**
    - The resolver's `reference_artifact_for` returns q2 only for q2's own
      fingerprint.
    - For the forward profile it returns nothing, so q2's digest can never
      become a `scored_v1` expectation.
  - **B:** stays the archived historical comparator. `standing_incumbent()`
    and every D1/D2/D3 comparator are untouched.
- **Programme closeout.** Recorded in
  `logs/stages/stage-1/families/d_series/closeout/programme_closeout.json`
  (`programme_closeout.py`).
  - Each phase's outcome is read from its terminal closeouts and bound by
    sha256. D1 NO-GO, D2 NO_GO, D3 STRUCTURAL_CHANGE with INCONCLUSIVE
    probes, and the student-confidence D3 cancelled and never executed. None
    of these is rewritten.
- **Authorities.** All 11 D-series grants and authorizations are CLOSED.
  - Each is bound by the sha256 of its file at closure. The grant files are
    not edited.
  - Every D-series issuer (D1 search, behavioural and replay; D2 search and
    screening/confirmation; D3) now runs `refuse_closed_authority` first.
    The check matches by path and by content.
  - D3 structural ($6.4429 of $7.00) and D3 probes ($6.9605 of $12.00) are
    closed unspent: not spent, transferred or repurposed.
  - `phase_d1/d2/d3` stay in `funds_formal_sessions_of`, because they
    attribute money already spent. No cap or allowance changed.
- **Money.** Re-derived from the ledgers.
  - D-series total $102.2459:
    - run closeouts $88.4127;
    - D-series engineering campaigns $13.8332.
  - Limits after:
    - project $94.8528;
    - formal $98.8304;
    - package $102.0108;
    - engineering $3.1804.
- **Provider at closure (17:47 UTC).** 0 pods, 0 network volumes, $0/h, and
  no D-series watcher alive.
  - A late $0.0481 container-disk settlement takes the probes run to $5.0364
    on the provider side, inside its booked $5.0395.
  - Nothing was created.
- **Checkpoint registry.**
  - q2 is **canonical**: the baseline's historical reference initialization.
    Its record is derived from the baseline.
  - B: archived comparator, no open consumer.
  - D1 q1/q3/q4, the D2 Top-4, the D3 initialization and the D1 out-of-band
    duplicates have no open consumer. They are unprotected and
    retirement-eligible under AGENTS.md 2.5.
    - In total, 14 units and 16.69 GB.
    - None was deleted in this closure.
  - The registration's carry-forward to a capability-aligned evaluation is
    not an authorized consumer.
- **Not authorized.**
  - No further D-series stage, probe, seed, rerun, confirmation or
    rematerialization.
  - No GPU validation.
  - No Stage-0 experiment, dataset construction, download or generation.
  - No new grant.
  - The next programme, Stage-0 calibration data-volume and mixture
    experiments with this baseline, is designed and authorized separately.
    Handoff: `docs/shared/STAGE0_HANDOFF.md`.

<!-- logs/budget/decisions.md lines 12147-12170 -->
## 2026-10-17 — Maintainer: squash-merge the D-series branch into `main`

- **Decision.** The maintainer instructed squash-and-merge of
  `exec/d1-behavioural-readiness` into `main` (AGENTS.md P12.2).
- **The range.** Everything on top of `c8f714af` (`main` before; the merge
  base): the 149 commits up to the tested tree `27c279b6`, plus the
  pre-integration record commits after it. All collapse into one
  single-parent commit on `main`.
  - They carry D1's behavioural rungs, D2, D3, the D-series closure, the
    forward baseline D1 + `scored_v1`, and the Stage-0 handoff.
  - The squash commit names the branch tip. A record on the branch cannot
    carry its own hash.
- **Tested tree.** `27c279b6`: core 3680 passed / 32 skipped / 0 failed, and
  every touched experiment suite green. The tip adds only pre-integration
  state records.
- **Reachability.** Every commit hash cited by the records was checked before
  the squash: zero unreachable.
- **The source branch is NOT deleted.** It is where this round's commit
  hashes live.
- **Where work continues.** `stage0/calibration-volume-mixture`, cut fresh
  from the squash commit.
- **What a merge is not.** It records work. It is not a release, a promotion,
  a grant or a public claim, and no scientific result moved.

