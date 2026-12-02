# phase_d1: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 3-66 -->
## 2026-10-03 — GPU AUTHORIZED: the D1 engineering qualification, and evidence closed in the design

**MAINTAINER DECISION.** GPU authorized for the **D1 engineering qualification
only**. This is NOT formal D1 authorization.

```text
gpu_engineering_allowance_usd   10.0000 -> 20.0000
package_total_usd               86.6523 -> 96.6523   (= formal + engineering)
formal_allowance_usd            UNCHANGED   76.6523
project cumulative cap          UNCHANGED  410.0000
per-session envelope            UNCHANGED   30.0000
funds_formal_sessions_of        UNCHANGED   phase_d1 NOT added
```

Derived balances after the amendment, from `derive_budget.py`:

```text
engineering remaining   11.9395   of 20.0000
project remaining       13.1777   of 410.0000
formal remaining         7.2431   of 76.6523   (untouched by this)
package remaining       19.1826   of 96.6523
```

**ENGINEERING ONLY, and the books do not transfer.** No formal headroom is added
and no D1 science is authorized. The qualification performs no recovery training,
no behavioural screening, no confirmation, no formal search, no promotion and no
GO/NO-GO. It is a phase-level engineering envelope rather than another
micro-budget, because the same decision requires ordinary setup, provider,
environment, device, dtype and OOM failures to be repaired and retried
autonomously — which an allowance sized to one flawless run cannot execute. Every
cost still counts and the four limits still bind separately.

- **The D1 design's evidence blocker now derives from the realized family.** The
  design still reported `THREE INDEPENDENT BLOCKERS: evidence, funding,
  per-session ceiling` while `main` said the evidence blocker was closed, and its
  `contamination_protection` still described the pre-D-series state where no
  batteries exist. Fixed at the producer: `d_series_evidence()` reads the realized
  manifest and reports CLOSED when both roles D1 consumes are present, carrying
  the allocation rule id `f6047343…`, the family id `1e3445f1…` and the
  construction commit `29f99b9a`.

  The old capacity analysis is **kept as historical reasoning** — it is what
  prompted the source decision, and its figures survive — but it no longer drives
  `open_blockers()`. A blocker still driven by it would reopen a closed problem on
  every regeneration.

  The live design now reports exactly:

  ```text
  EVIDENCE               CLOSED
  FUNDING AUTHORIZATION  OPEN / CATEGORICAL
  PER-SESSION ENVELOPE   OPEN / UNRESOLVED
  ```

  Two tests that pinned the blocker list by value were retargeted: the list has
  now been wrong in **both** directions — two before the ceiling appeared, three
  after the family closed the evidence one — so what is pinned is the enduring
  claim, that the design authorizes nothing either way.

Validation, scoped to records and one producer: D1 suite and `tests/docs`, 202
passed, regenerators at a fixed point. No core suite, no historical suite, no GPU
spend yet.


<!-- logs/budget/decisions.md lines 67-128 -->
## 2026-10-03 — MAINTAINER DECISION: the D1 evidence blocker is CLOSED

Closed on independent review of the realized six-role family. **Records-only
round; closing it authorizes no paid execution.**

```text
evidence blocker        CLOSED
construction commit     29f99b9abc4c0cabce6066dc8ef306e2fc61b7f6  (clean tree)
allocation rule v3      f6047343c1c1ad2172f500e979c704c1
family_content_id       1e3445f1b6769169287f6d091e50086e3cf9b66398d1138af8f137b31e74cd58
superseded identity     c773fad0c658da76d6193e876c6a80e60b9a9b4f568f95a0813203080dfc196a
```

The maintainer verified independently: the 42 realized files byte-hashed; the
family identity binding the rule, the output-file SHA256s and the source
identities; a changed `gold` or `prompt_text` with ids intact detected; the
verifier recomputing from disk rather than trusting the manifest; the frozen
950/850 mixture in all six roles; all 5,700 items rebuilding with identical
membership on clean provenance; pairwise disjointness; every item checked against
the complete historical exclusion contract on all four coordinates, now including
recovery-training, calibration and state-evaluation source ids; the RAG
no-payload mutation demonstrating the native-id verifier detects its failure mode;
and renderer/scorer parity intact.

**No allocation-rule v4** for `historical_render_id` — it implements the
historical native/source identity v3 already binds and introduces no new
selection criterion.

- **D1's blocker state is now exactly three lines**, and the record says so in
  one place:

  ```text
  EVIDENCE               CLOSED
  FUNDING AUTHORIZATION  OPEN / CATEGORICAL   phase_d1 absent from
                                              funds_formal_sessions_of
  PER-SESSION ENVELOPE   OPEN / UNRESOLVED    needs the GPU qualification
                                              and repricing
  ```

- **The design record's `blocker` is now derived, after three stale versions.** It
  said "THREE strata cannot fund six roles" after capacity closed, then "the GSM8K
  split-aware RENDERER does not exist" and "No row is drawn" after all 5,700 rows
  had been drawn with that renderer. A hand-written blocker goes stale at exactly
  the moment the thing it names is fixed, which is when a reader is most likely to
  trust it. `_blocker()` derives it from whether the realized manifest exists, and
  a test asserts the three retired phrases cannot come back.

- **Closing a blocker is not a grant**, and the record says so where a reader
  meets the closure rather than only in a global field. The short engineering GPU
  qualification is **owed, not approved**: it still needs explicit maintainer
  authorization. Its scope when authorized is narrow — verify the incumbent path
  still rebuilds the frozen incumbent artifact on real CUDA; verify the
  target-aware bsz=3 path executes correctly under CUDA/bf16; measure state-eval
  peak memory against the derived budget; measure representative batched D1
  expansion timing; reprice the chain. Only that measurement can inform formal
  funding scope, cap changes and the envelope.

Validation, scoped to a records change: the battery-family test and `tests/docs`,
215 passed, both regenerators at a fixed point. The 42 battery files were **not**
rebuilt, the full D-series suite was not rerun for prose, and no core or
historical suite ran.

<!-- logs/budget/decisions.md lines 610-665 -->
## 2026-10-03 — Three provenance corrections, and what a GPU measurement cannot settle

Records-only, `$0`, opening the source-preparation round. The D1 identity/design
integration is GO and CLOSED — `main = aac482d5`, retained source tip
`ccf1c1c4`, same tree `bbd19a76`, squash base `06cab9c8`. D1 architecture is not
reopened.

- **The range was eight commits, and the state record said seven.** The squash
  commit itself recorded `commits: 8` correctly, so the prose in
  `logs/state/current.md` disagreed with the commit message beside it. Corrected
  in both places it appeared.

- **The record named `909d1c8b` as the "measured tree" and claimed the branch tip
  equalled it. Neither was true.** `ccf1c1c4` sits on top of `909d1c8b` and is
  the tip. What actually happened, now recorded as three separate statements
  rather than one conflated one:

  ```text
  core executable validation : b0ca0fec   3019 passed / 14 skipped / 0 failed
  records/docs validation    : ccf1c1c4   tests/docs 158 passed, at that exact
                                          tree hash on a clean tree
  pre-integration state tip  : ccf1c1c4
  squash tree                : bbd19a76   == ccf1c1c4's tree
  ```

  The records-validation line was **re-verified** rather than recalled: `main`'s
  tree is `ccf1c1c4`'s tree, the working tree was clean at it, and `tests/docs`
  was re-run there — 158 passed. So `ccf1c1c4` is the records-validation tree,
  and no rerun was needed to make the record truthful.

  **This is the third time a record on a branch has tried to pin its own
  branch's tip.** The first two were caught before merging; this one was not. The
  earlier variant was a record naming the tip it would itself become. This
  variant is subtler and worse: the hash written was the *then-current* HEAD,
  correct at the moment of writing, and made false one commit later. The rule is
  not "name the tip more carefully" — a validated-tree hash written inside a
  commit that will be followed by more commits is wrong by construction. Either
  re-derive it at the end or leave it to the squash commit, which is created
  after the range is closed.

- **"The owed GPU qualification settles the last two" was too broad.** It
  conflated a price with an authorization scope. The qualification settles the
  real batched timing/cost, the cost-dependent project funding requirement and
  the per-session envelope compatibility. It CANNOT settle `phase_d1` being
  absent from `funds_formal_sessions_of`: no measurement puts an experiment
  inside a package's funded list, and that blocker stands until a maintainer
  explicitly funds the phase. Corrected at the producer
  (`write_d1_design.py` — `open_blockers()`'s docstring and the per-session
  blocker text) as well as in the snapshot, so the generated record carries it.
  The three-blocker structure is unchanged; the funding blocker is now labelled
  CATEGORICAL to mark that it is not a cost question.

- **Validation:** `tests/docs` 158 passed, D1 design 43 passed, both record
  regenerators at a fixed point. No core full suite and no historical suites —
  the only code change is the D1 producer's prose, and its own suite covers it.

<!-- logs/budget/decisions.md lines 666-818 -->
## 2026-10-03 — Empty supervision fails closed, and the blocker count is derived

A `$0` consistency round on maintainer review, closing the D1 design. Nothing
scientific moved and nothing was authorized.

- **The blocker count is now DERIVED, not typed.** The design read "two
  blockers", "either blocker" and `BLOCKED ON EVIDENCE AND FUNDING` for a round
  after the per-session ceiling became the third — because the count was prose in
  four places while the facts lived in `budget` and `contamination_protection`.
  `write_d1_design.py` gained `open_blockers()`, which tests the derived figures
  (`batteries_available < batteries_D1_requires`, `shortfall_usd > 0 or not
  d1_is_in_the_funded_list`, `not fits_per_session_envelope`) and returns the
  open list. `status`, `_contract`, the may-not-claim line and the console
  summary all read from it, and the new `open_blockers` field is what
  `stage_attribution.py` pins instead of the sentence — an `equals` on prose goes
  stale the next time a blocker opens or closes, which is the failure being
  fixed. A fourth blocker now adds one entry to `BLOCKER_SPECS`.

  Hoisting `budget()` to derive the list exposed a second defect: the operator
  registration was a side effect of `search_stage()` appearing earlier in
  `build()`'s dict literal, and `budget()` silently depended on the call order.
  Both now call `_ensure_the_frozen_operators_are_registered()`, which is
  idempotent and declared.

- **"Unbatched telemetry bounds the batched implementation" is removed, because
  it is false.** Unbatched timing does not upper-bound the batched path in either
  direction: A3 measured the ATTENTION scorer 8.2–10.0% SLOWER at batch 3 while
  causal-KL's length-sorted packing won 1.1884x, and the net across four
  operators is unmeasured. `execution_protocol._decision` and
  `gpu_validation_owed.what_only_a_GPU_can_answer` now say **provisional
  planning basis / estimate, direction unknown**; `price_status` drops
  `CONSERVATIVE`, which asserted the one thing nobody knows. **`$31.1577` and
  `$60.7509` remain current planning figures and are NOT authorization ceilings
  proven to bound the batched implementation.** Only the owed GPU qualification
  can turn them into prices.

- **`SupervisedTargetV1` fails closed on empty supervision.**
  `content.py::_position_component` binds `assistant=absent` and
  `assistant=0:<digest>` to different identities, on the stated grounds that the
  policy treats them differently. It did not — one `or` collapsed both into the
  all-positions fallback — so an asset whose `assistant` tag named nothing scored
  FULL-SEQUENCE under a target-aware policy id, which is the failure
  `normalized_prediction_tags` warns about in its own docstring. Now: **absent →
  untemplated raw-LM fallback** (the general-language domain, a DATA property
  that must not change); **present but empty → refused as malformed supervision
  metadata**.

  **Measured safe before changing it, not argued safe.** `tag_positions` filters
  empty tags, but the artifacts were written by whatever the builder was then, so
  the assets were counted: 203 rows across `e8_calibration_v1` and
  `state_eval_v1` are **56 absent, 26 empty-dict, 121 non-empty, ZERO
  present-but-empty**. The refusal refuses nothing that exists and no committed
  state id moves. That count is now a test rather than a paragraph.

  Declared in the CUDA-surface ledger as its own round over `f8ccdd11`.
  `positions.py` is NOT on the historical CUDA-validated surface, so **no new GPU
  validation is owed**.

- **One source-capacity claim corrected.** The full MATH test set holds **~4,500
  additional upstream candidate rows BEFORE exclusions**, not "about 4,500
  further eligible items": the source is not pinned and the
  exclusion/contamination chain has not been run against it, so the eligible
  count is unknown and now carries an explicit `owed_measurement`. Wording and
  claim boundary only — no data study was run. The battery-family record already
  stated this correctly and was left alone.

- **The D1 execution-wiring contract is recorded before a driver exists**, as
  `execution_wiring_required`, CONTRACT ONLY: the frozen state-eval manifest's
  `content_sha256` must reach `StateEvaluator`; the evaluator must carry D1's
  position policy and declared `NumericalEnvironment`; and
  `SearchConfig.measurement_protocol_id` must be SET before the first expensive
  expansion rather than learned after the first measurement. **A frozen D1 run
  must not execute with `suite_content_identity = "unbound"`.** Each is something
  the core permits a caller to omit. The owed test is a small D1
  experiment-suite contract test, written when the driver is — it checks this
  experiment's wiring, not a reusable mechanism, so it does not belong in core.

- **Two reported pre-existing issues were deliberately NOT repaired**, per the
  review: `continuation_b::test_the_preregistration_binds_the_live_executable_digest`
  (a frozen declaration is allowed to say the current implementation is no longer
  its executable — that is historical verification) and the 19 stale
  skip-predicate declarations (`unaccounted = 0`, REVIEW-only, no launch gate
  consumes it). Revisit the latter only if it enters a live launch-bound chain.

- **GO on review, with three record corrections before the merge.**

  **The date was a day in the future.** This entry and two state records were
  stamped `2026-10-04`. The host clock is `+08:00`, so a commit made at
  `01:56+08:00` is `2026-10-03T17:56Z` — the repository dates in UTC
  (`generated_utc`), and the local offset put four records a day ahead of the
  decision they describe. Corrected to `2026-10-03`. A future-dated maintainer
  decision in a provenance chain is worse than a wrong one, because it cannot be
  ordered against the evidence it authorizes.

  **The snapshot's current validation was two rounds stale.**
  `test_suites.core` still read `2959 collected, 2945 passed, 3m18s on a2dab91c`
  while this branch had been measured at `3019 passed / 14 skipped / 0 failed,
  4m06s`. No rerun was needed to fix a record. `current.md` also still restated
  the retracted "a squash preserves the tree byte for byte, so it stands for
  `main` without a second run" — in the same section as the correction
  retracting it. It now points at `test_suites.core` instead of contradicting
  the paragraph above it.

  **The blockers now separate DEFINITE from PROVISIONAL**, because three
  statements read as settled facts and only one was:

  * **evidence — definite.** 0 of 2 batteries exist.
  * **funding — definite, for a reason needing no cost estimate.** `phase_d1` is
    outside the package's `funds_formal_sessions_of`, so no allowance covers it
    at any price. The `$47.5732` is a **provisional planning shortfall**, NOT
    the amount by which the cap must increase; that figure does not exist until
    the GPU qualification reprices the chain.
  * **per-session envelope — UNRESOLVED, and blocking because unresolved.** It
    is NOT established that the measured batched search exceeds `$30.00`. The
    provisional basis says it would by `$1.1577`, from unbatched telemetry whose
    direction is unknown, so the measured session could land either side. The
    owed GPU qualification is exactly what resolves it.

  The provisional nature is in the **field names**, not only in prose, because a
  name is what a later reader trusts: `shortfall_usd` →
  `provisional_shortfall_usd`, `per_session_envelope_excess_usd` →
  `provisional_per_session_excess_usd`, `fits_per_session_envelope` →
  `provisional_basis_fits_per_session_envelope`, plus a new
  `per_session_envelope_compatibility: "UNRESOLVED"` carrying the actual state.
  Consumers were enumerated before renaming (the producer, `open_blockers()`,
  one D1 test — `e5_driver.py`'s `shortfall_usd` is a different record's field
  and was not touched). A guard refuses the retired names, mutation-verified,
  and `open_blockers()`'s per-session test is now "not proven to fit" rather
  than "proven not to".

  The D1 test that asserted TWO blockers now reads the count from the document.

- **MAINTAINER ORDER 2026-10-03 — the next phase, and what must NOT be frozen
  before it.** No further D1 architecture round. The sequence is:

  ```text
  1. maintainer decision on D-series source extensions
  2. pin/verify the selected sources
  3. run the exclusion + contamination chain, derive REAL eligible capacity
  4. materialize/freeze the D-series batteries once capacity suffices
  5. authorize the short engineering GPU qualification
  6. measure real batched CUDA correctness, memory, representative timing
  7. reprice D1 from that measurement
  8. ONLY THEN finalize formal D1 funding and the per-session envelope
  9. build/authorize the formal D1 execution chain
  ```

  **The formal funding and envelope must not be frozen before steps 6–7.** This
  round established that the present timing basis has unknown direction relative
  to the batched implementation, so a figure frozen now would be frozen against
  a number nobody has measured. The two deferred historical issues stay
  untouched and non-blocking.

<!-- logs/budget/decisions.md lines 1355-1492 -->
## 2026-10-03 — The D-series is ordered started, and D1 is designed, priced and BLOCKED

- **Context:** the maintainer's order of 2026-10-01 stopped the autonomous
  sequence at A3 and forbade starting the FFN experiment or D1/D2/D3. A3 is now
  terminal. On **2026-10-03** the maintainer superseded that order: skip the
  FFN-specific F1 experiment, carry `ffn.activation_importance_v0` forward as the
  current best FFN, and proceed to D1 — design, implement, validate, price and
  prepare for independent review, without stopping at each milestone and without
  launching.

- **Decision:** implement the D1 prerequisites and the D1 protocol, and report.
  Nothing was launched, no provider resource was created, and `$0` was spent.
  What was built:

  * the generic materialization identity the A3 closeout names as a
    precondition — `semantic_state_id`, `numerical_execution_fingerprint`,
    `materialization_id`, `artifact_digest` — with resume, deduplication, the
    statistics cache and the measurer check all keyed on the right one;
  * a generic, hash-bound `ScoringPositionPolicy`, consumed by all four
    operators, by the global state evaluator and therefore by the beam;
  * uniform batched execution across every batchable path, at
    `batch_size=3` / `length_sorted_v1` as experiment policy carried by
    configuration rather than as a core constant;
  * the derived D1 protocol and its price.

- **A within-round correction, recorded because the first answer was wrong in
  a way that mattered.** Review asked for the state-eval loader to pass the
  manifest's `content_sha256` into `StateEvalSuite`, since `suite_hash` accepts
  it. Doing that moved the frozen asset's `suite_hash` from `6421fa4c…` to
  `a39df3c0…` — and `suite_hash` is the **structural** identity by this
  project's own design: `autoinit_phase_a_driver` pins it as
  "suite_id/version/domains/subtypes/critical_tags" with
  `STATE_EVAL_CONTENT_SHA256` pinned beside it as a separate field, **45
  committed records bind the structural value**, and the C2 baseline driver
  refuses a measurement whose staged suite hash differs from the one its frozen
  candidates were measured under. It refused, in five tests. Folding content
  into that hash would have silently reinterpreted every one of those records.

  The repair: the loader still **requires** the manifest to carry a content
  hash, so no caller can bind `None`; the suite's content is bound in the new
  `measurement_protocol_id`, which pins nothing historical, beside the
  structural hash as a separate term. The hole review named — a measurement
  identity that did not bind the suite's content — is closed; the identity 45
  records pinned did not move. The third movement of `planning/metrics.py` is
  recorded in the C2 evaluator lineage with its cause, as the previous two are.

- **The two blockers, both derived at `$0`, either one alone preventing
  execution:**

  ```text
  EVIDENCE   0 of 2 fresh disjoint batteries can be drawn under the frozen
             C1 mixture. math_verified holds 70 eligible items of the 150 a
             battery needs.
  FUNDING    chain hard ceiling $60.7509 against $13.1777 of project
             headroom; short by $47.5732, and D1 is not in the package's
             funds_formal_sessions_of list.
  CEILING    the SEARCH session alone prices at $31.1577 against the
             package's $30.00 per_attempt_hard_ceiling_usd -- over by
             $1.1577. This binds SEPARATELY from the cumulative cap: a
             grant that moved only the cap could still not authorize the
             search session.
  ```

  **The $60.7509 is a PROVISIONAL conservative planning ceiling, not a price.**
  The per-expansion minutes were measured on an unbatched state evaluation and a
  one-item-per-forward statistics pass, and D1 runs both batched -- in an
  unmeasured direction (see the correction below). It is refreshed by the owed
  short GPU qualification: real CUDA/bf16 execution, real state-eval memory
  peak, target-aware batched path correctness, and the actual timing of a
  representative expansion. It sizes a grant request; it does not price one.

  Owners: `logs/stages/stage-1/phase_d1/analyses/d1_evidence_capacity.json` and
  `logs/stages/stage-1/phase_d1/plans/d1_design.json :: budget`.

- **What the design changed rather than copied.** C2's behavioural stage
  screened five candidates on one seed; D1 screens **two** candidates on **two**
  seeds and confirms on **three**, at the same twelve probes, on a fresh
  disjoint battery.

  **CORRECTED 2026-10-03, on maintainer review, before anything ran.** The
  first version of this entry justified those numbers by comparing a screening
  "selection bias" to the SESOI — `0.005149` (0.52x) for D1 against `0.015009`
  (1.5x) for C2 — and said "the arithmetic says narrow and replicate". **That
  was the wrong argument.** The max-of-K inflation is the winner's curse **on
  the screening estimate**. It does not bias a confirmation estimate taken on
  genuinely fresh, disjoint prompts and fresh seeds: under the global null that
  fresh estimate is unbiased however inflated the screening number was. So
  `screening bias < SESOI` is **not** a validity condition for confirmation, and
  no design may be admitted or rejected by it.

  What actually governs whether D1 can find something is

  ```text
  P(a behaviourally good candidate is in the Top-K)
    x  P(screening advances it | it is in the Top-K)
  ```

  The second factor is `0.7808` at the point estimate — but the per-seed spread
  behind it comes from **three** A3 deltas, whose own 95% sampling interval
  spans `0.006719`–`0.081108` (a factor of 12), across which that probability
  runs `0.549`–`0.932`. It is planning and sensitivity analysis, not a power
  calculation. **The first factor is UNKNOWN**, and C2's negative behavioural
  result is a reason not to assume the state-eval beam ranking is a strong
  behavioural predictor; the pipeline probability is therefore reported across
  assumed values (`0.25 -> 0.1952` ... `1.0 -> 0.7808`) and never as one number.

  **K=2 / 2 screening seeds / 3 confirmation seeds are retained**, justified as
  a pragmatic balance of behavioural breadth over the search's own ranking,
  two-seed screening stability (C2's specific weakness was a single-draw
  ordering), fresh independent confirmation, and the chain's cost — **not** as a
  formally demonstrated optimum. The arithmetic and its claim boundary are in
  `scripts/experiments/stage-1/phase_d1/selection_noise.py`, with a quadrature
  self-check against two closed forms. This remains a prospective design
  derivation: it re-analyses no C2 figure and changes nothing about C2's
  closure.

- **Alternatives considered:** copying C2's `K=5` at one seed — refused, for
  its single-draw screening ordering rather than for any bias-versus-SESOI
  comparison; dropping the screening rung to fit the evidence capacity (`K=1`, six
  probes, one battery) — possible and cheaper at `$45.9543`, but it hands the
  promotion decision to a cheap metric C2's own result shows predicts behaviour
  poorly; reducing the `math_verified` count per battery — refused as an
  autonomous act, because `correct_overall` and its SESOI are *defined on* the
  mixture and changing it makes every C1/C2/C3/A3 number incomparable.

- **Risks:** the D-series as specified needs six fresh batteries and the pool
  supports none, so resolving the evidence blocker is a prerequisite for the
  whole series rather than for D1 alone. Extending the verified-math source is
  the only resolution that unblocks all three, and it needs a licence and
  contamination check plus an explicit argument for the SESOI's transfer to a
  different math population. The resolution is designed as the **D-series
  behavioural battery family v1** (same date, below): a new explicit
  behavioural-distribution identity rather than a continuation of C1's.

- **Revisit when:** the maintainer rules on the evidence resolution and on a D1
  phase grant. Until both, D1 stays DESIGNED / NOT AUTHORIZED and nothing may
  launch.

<!-- logs/budget/decisions.md lines 10233-10282 -->
## 2026-10-05 — APPROVED: a PHASE envelope for the complete D1 experiment

- **Context:** the Top-K round is integrated, the production cost is measured and
  the per-session envelope resolves at `$21.4897` against `$30.00`. The only
  remaining blocker was categorical: `phase_d1` was outside the C1 package's
  `funds_formal_sessions_of`, so no allowance covered it at any price.
- **Decision, PROSPECTIVE AND CURRENT-ONLY:**

  ```text
  formal allowance         76.6523 -> 131.6523   (+55.0000)
  package total            96.6523 -> 151.6523   (+55.0000)
  project cumulative cap  410.0000 -> 465.0000   (+55.0000)
  GPU engineering           20.0000 -> 20.0000    UNCHANGED
  per-session envelope      30.0000 -> 30.0000    UNCHANGED
  ```

  and `phase_d1` joins `funds_formal_sessions_of.experiment_ids`, so D1's formal
  sessions spend THIS package's formal allowance and are gated on it.
- **What it funds:** the complete currently-derived D1 chain — `$21.4897` search,
  `$14.7966` screening, `$14.7966` confirmation, **`$51.0829`** — three separately
  authorized sessions, priced by `chain_cost` through `search_cost_model.bound`.
  Derived after the amendment: formal `$62.2431`, package `$67.2690`, project
  `$61.2641`; after reserving the chain, `$11.1602` / `$16.1861` / `$10.1812`.
- **The headroom is intentional.** This is a PHASE envelope: D1 is not sized to one
  flawless path and then sent back for a micro-budget approval after an ordinary
  setup or provider failure.
- **It does NOT authorize scientific repetition.** Re-running a valid GO, NO-GO or
  INCONCLUSIVE, splicing probes, substituting a seed, selectively retaining
  outputs, or changing arms, seeds, recipe, battery, statistics or decision rules
  remains forbidden. D2 and D3 are not authorized. No K sweep, extra seed, wider
  candidate field, new operator, changed beam breadth, changed recovery recipe,
  changed battery or changed decision rule is authorized.
- **Frozen scope:** `reference_topk_tail_v1` at K=200; `micro_batch_size=3`;
  `length_sorted_v1`; beam width 6; 1 warmup level; the four frozen operators; both
  calibration profiles; recovery `E1_KD_HEAVY_0860K`; Top-2 candidates with 2
  screening and 3 confirmation seeds over 12 probes. The incumbent remains B.
- **Not retrospective:** no historical grant, authorization, closeout or recorded
  spend is rewritten. Each earlier amendment keeps its figures, which is how a
  reader checks what each session ran under.
- **Alternatives considered:** funding the search session alone (rejected — it
  returns for approval twice more and the behavioural rungs are already priced);
  raising the per-session envelope (rejected and unnecessary: the measured session
  fits inside `$30.00`).
- **Risks:** three of four cost cells are still unbatched planning figures. They
  OVERSTATE, which is the safe direction for a ceiling, so the chain total is a
  bound whose SIZE is provisional rather than a figure of unknown direction.
- **Revisit when:** a valid GO, NO-GO or INCONCLUSIVE ends D1 — any of the three is
  terminal — or a session reprice exceeds `$30.00`, or the remaining chain stops
  fitting the formal, package or project limits.

<!-- logs/budget/decisions.md lines 10423-10468 -->
## 2026-10-12 — MAINTAINER DECISION: keep the D1 route; q2 is the working initialization baseline, B stays the anchor

- **Context:** D1's confirmation (`d1_behavioural_20261012_064341`) returned
  **NO-GO** for q2 against B under the frozen rule. The delta was -0.000392,
  with a one-sided 95% upper bound of +0.007451, below the SESOI of 0.010.
  q2's usable-rollout gain (+0.0951 pooled, positive on every seed) is a
  guardrail observation, not the endpoint.
- **Decision:**
  1. The NO-GO stands as D1's scientific conclusion and is not rewritten.
  2. The D1 technical route is **kept**, and becomes the basis for later
     technical work:
     - the `positions.supervised_target_v1` policy;
     - the `reference_topk_tail_v1` support at K=200;
     - the verified batch execution (micro-batch 3, `length_sorted_v1`).
  3. **B** (`53e30566…`) remains the standing incumbent and the anchor of every
     formal comparison.
  4. **q2** (state `afd50c9f…`, artifact `3a4b4ede…`) is the **working
     initialization baseline** for method work. It is not promoted and not an
     incumbent.
  5. D2, D3 and the Stage-0 teacher-native data experiments reuse D1's search,
     operators, protocol, identities and valid initializations. They change one
     factor at a time.
  6. A new formal paid experiment needs its own auditable design and
     authorization. Engineering inside an existing authorization proceeds
     autonomously.
- **Alternatives considered:**
  - **Abandon the D1 route after one confirmation miss.** Rejected: the miss is
    evidence about q2 against B on the endpoint. It is not evidence against the
    target-aware objective's generic capabilities.
  - **Promote q2.** Rejected: it contradicts the frozen decision rule.
- **Expected upside:** future rounds start from implemented, verified machinery
  rather than from the pre-D1 algorithms. Two efficiency directions are now
  measurable:
  - pre-vocabulary position selection, implemented opt-in as
    `ExecutionConfig.prediction_rows="scored_v1"`;
  - teacher-native calibration coverage.
- **Risks:**
  - A working baseline can drift into being treated as an incumbent. The
    mitigation is structural: B is a required arm of every formal comparison.
  - The pre-vocabulary saving on D1-shaped data is modest, about 8% of DEPTH
    wall time by derivation, and is still unmeasured on a GPU.
- **Owner of the technical review and the next-round design:**
  `logs/stages/stage-1/phase_d1/analyses/d1_followup_technical_review_and_next_round.md`.
- **Revisit when:** the R0 GPU equivalence validation of `scored_v1` has run,
  or a D2/D3/Stage-0 design is put forward for authorization.

