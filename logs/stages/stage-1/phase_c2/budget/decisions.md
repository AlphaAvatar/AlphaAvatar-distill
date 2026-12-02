# phase_c2: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 1682-1753 -->
## 2026-09-19 — Launch stays NO-GO for one narrow reason, and three things review settled

- **Maintainer decision**, on review of `245cf17`. The performance direction is
  **accepted**: candidates 1 and 2 are kept, 3 stays refused, 4 stays
  instrumentation only. Do not revert candidate 1, do not re-measure B, and
  change nothing about the 578/576 space, beam width 6, the calibration sets,
  the 260-evaluation DEPTH rule, the state-eval suite, the ranking policy, the
  C2c protocol or any frozen C1/Search-1 evidence.
- **Why launch is still NO-GO.** Candidate 1's GPU evidence does not certify
  the actual full `state_eval_v1` decision path. The four-item benchmark used
  2032 positions and the reduction's own pooled KL; it exercised none of the
  aggregation the beam ranks on — the unweighted two-level domain mean, the
  worst-domain maximum, the unweighted mean over critical-token classes — and
  contained no rare tag. `think_close` and `eos` cover 70 positions each and
  `tool_close` covers 28, out of 74,022: those classes decide termination and
  have the least averaging to hide a per-position drift behind.
- **Two interpretation corrections, both mine to own.**
  1. `0.007782` is C2's **pre-B numerical-sensitivity disclosure trigger** —
     the tightest gap between the frozen C candidates on `worst_domain` — not
     the Pareto decision epsilon, which is **`1e-4` absolute** per objective.
     Worse, I divided it by a *relative* drift and called the quotient a
     decision-safety factor; that ratio has no units. The document I was
     citing states in terms that the threshold is "NOT an estimated noise
     bound, NOT a measurement of cross-session variance, and NOT evidence of
     numerical determinism", so the refutation was inside the source.
  2. `sqrt(V)·ε` may be used as an **error-scale heuristic** and must not be
     described as a hard float32 floor below which agreement is impossible. It
     is fine for setting a tolerance and proves nothing about achievability.
- **The certification.** One bounded L40S engineering-only run over the
  **complete** frozen suite: 80 items, 74,022 prediction positions, 5 domains,
  7 sub-types, 4 critical-token classes. Old host reduction against new
  device-resident reduction on **provably identical** logits, the full
  `StateEvaluation` reconstructed under both, and the `PARETO_V1` decisions
  checked directly. Predeclared before execution: ranked-objective **absolute**
  drift `< 1e-5` (≥10× below epsilon); identical objective ordering; identical
  Pareto-front membership; identical selected ids, including deliberately close
  cases straddling epsilon. An exceeded target **stops** the run; the tolerance
  is not adjusted afterwards. Candidate 2 needs no further GPU run.
  Governance: `logs/stages/stage-1/phase_c2/validations/state-eval-certification/v1/`.
- **Pricing: the conservative window stands.** The optimized executable is
  kept, and the `1445.54` min / `$27.5992` result is **recorded as an
  engineering planning estimate** rather than used as the authorization
  ceiling. The first optimized formal search retains the `1826.57`-minute GPU
  window plus the 400-GB Container Disk bound — `$33.1829 + $1.6913 =
  $34.8742`, mechanically re-derived at issuance. A hard ceiling derived by
  component-level extrapolation can under-authorize a run; an optimized
  implementation that finishes early simply spends less than its ceiling. Chain
  total `$66.2759`, headroom `$5.8446`, and there is no scientific reason to
  spend safety margin the envelope does not require.
- **The frozen baseline-completion contract is NOT amended.** It refuses a
  future measurement joining the historical B↔C series under a different
  evaluator implementation, and that is correct. Recorded prospectively in
  `plans/phase_c2_evaluator_lineage.json`: baseline completion is
  COMPLETE/CLOSED; its B and frozen C measurements remain valid because both
  sides used the historical evaluator; the optimized evaluator is the current
  Full Search implementation and is **not** eligible to append a future B
  measurement to that series; reopening it needs a new explicit scientific
  decision. The six tests now assert that the current tree causes the contract
  to **refuse**, rather than requiring the tree to remain able to recreate a
  closed series.
- **The other 14 historical digest failures** stay red as fail-closed guards
  and are not a blocker to the C2 full search. Phase B and C1 records are not
  re-frozen for this launch.
- **Risks.** The certification's candidates are perturbations, not compressed
  students: it certifies the reduction and its aggregation, not what a real
  state's metrics look like. The complete-suite wall clock it measures is
  informational — review explicitly forbids deriving a new formal ceiling from
  it, and nothing does.
- **Revisit when** the first optimized formal search produces per-expansion
  telemetry, which replaces both the planning estimate and the conservative
  basis with one measurement.

<!-- logs/budget/decisions.md lines 1754-1868 -->
## 2026-09-18 — The search got 76× faster where it was slowest, and the price followed the measurement

- **Context.** The maintainer authorized a narrowly scoped performance round on
  the Phase-C2 full-search hot path, with the science frozen: the 578/576
  space, beam 6 / warmup 1, every operator alternative and exclusion, both
  calibration profiles, all calibration items, the 260-evaluation causal-KL
  greedy rule, the frozen `state_eval` suite, the Pareto/ranking policy, Top-5
  semantics, the C2c behavioural protocol and all C1/Search-1 evidence. Four
  candidates were named. The standing beam-6 ceiling was `$33.1827` GPU on
  `1826.57` bounding minutes.
- **Decision.** Two optimizations **adopted**, one **refused**, one
  **instrumented only** — and the cost model refreshed from the resulting
  measurement rather than from the speedup.

  | candidate | decision | why |
  | --- | --- | --- |
  | keep the `state_eval` reduction on the card | **ADOPTED** | `76.0×` measured on real kernels; decisions unchanged |
  | DEPTH forward-KL-only hot path | **ADOPTED** | `1.10×`; five of six quantities were computed and discarded |
  | reuse reference-side normalization | **REFUSED** | `33.83 GiB` against a `16.91 GiB` constraint |
  | diagnose reference-cache variability | **instrumented, no behaviour change** | the hypothesis was refuted; no saving claimed |

- **Alternatives considered.** Caching the whole frozen teacher-logit suite
  (refused: the maintainer excluded it and the memory arithmetic agrees);
  reducing the 260 candidate-subset evaluations (excluded by the round's
  terms); unconditional `empty_cache()` before cache sizing (**refused on
  evidence** — `reserved − allocated` is `0.013 GiB`, so there is nothing to
  reclaim, and adding a flush would have looked like a fix while changing
  nothing).
- **What the equivalence claim is — as corrected by review.** Worst
  **relative** drift `3.03e-05` on pooled per-item KL over four calibration
  items, item ordering identical, top-1 exact, DEPTH's removal order
  `[17, 18]` in three independent measurements. That is **kernel-level**
  evidence. It was reported as decision-level, and two things were wrong with
  that: `0.007782` is C2's pre-B numerical-**sensitivity disclosure** trigger,
  not the decision threshold (the Pareto epsilon is `1e-4` **absolute**), and
  dividing an absolute gap by a relative drift gives a ratio in no units. The
  claim that "a tighter bound was not achievable by any implementation" also
  overstated `sqrt(V)·ε`, which is an error-**scale** heuristic and not a hard
  floor. The decision-level claim comes from the full-suite state-eval
  certification instead.
- **Expected upside, and what review did with it.** The measured component
  speedups imply bounding minutes `1826.57 → 1445.54`, GPU `$33.1829 →
  `$26.2607`, session total `$34.8742 → $27.5992`. **Review kept the
  conservative window as the authorization basis** for the first optimized
  formal search: a hard ceiling derived by component-level extrapolation can
  under-authorize a run, and an optimized implementation that finishes early
  simply spends less than its ceiling. So the chain ceiling stays `$66.2759`
  with `$5.8446` of headroom, and the optimized figure is recorded as an
  engineering **planning estimate** in the pricing record. After the first
  optimized search completes, its own per-expansion telemetry becomes the
  measured basis and the adjustment retires. **Beam width 6 was not touched
  and is not a cost lever.**
- **Risks.** The refresh is an *adjustment* of pooled per-expansion minutes by
  measured component savings, not a new pooled observation from a real search —
  each cell is reduced only by the saving its own phases contain, capped at the
  observed phase, and the arithmetic is one formula with every input named. The
  largest known saving in the search, the reference-cache recompute waste
  (`36.1%` of DEPTH's forward passes), is **deliberately not priced in**
  because it was diagnosed and not fixed. If the real search comes in above the
  refreshed cells, it is bounded by the ceiling either way.
- **One structural consequence worth a maintainer's attention.** The protocol
  document embeds its own cost model, so re-pricing moved its hash from
  `26de0bb6` to `d7678d7d`. Exactly two top-level keys differ — `cost_model`
  and the document's own `protocol_sha256` — which is `29` changed leaves plus
  the self-hash, and the science subtree hashes identically at
  `4897d470eed2b5a365e55ad4b94e070bc802a49b0a6365af80c5a612a677f5cc` (the
  document with those two keys removed, canonicalized with sorted keys, so
  `git show HEAD:<protocol>` against the working tree reproduces it). A
  document declared frozen as science probably should not move when a price
  does. **Nothing was restructured here on that account** — raising it is the
  action taken.
- **Cost.** `$0.2252` of a `$1.50` ceiling, three L40S subruns, every teardown
  provider-confirmed, the `$0.90` soft stop never reached. No subrun exited 0,
  and each failure was in the instrumentation rather than in the optimizations:
  a benchmark whose old side kept the new setup and so never measured the
  transfer; a tolerance below float32's own noise floor; and a stage judged by
  the wrong one of two bounds. The campaign is recorded **COMPLETE**, not
  **PASS**.
- **A SECOND DECISION this created, which is the maintainer's.** Adopting
  candidate 1 changed
  `src/aadistill/initialization/planning/metrics.py` (`a6dd5d56…` →
  `d193cc90…`), and that file is one of four bound **by content** in the frozen
  `phase_c2_baseline_completion_protocol.json ::
  cross_session_comparability_contract`. The other three did not move. So
  `bind_identities` in the baseline-completion driver now refuses with the
  message it was written to give — *"the frozen C measurements and a new B
  measurement would not be the same measurement series, and that is not
  something to compensate for"* — and **that is the gate working**.

  What is *not* affected: no completed result, because both sides of every
  finished comparison were measured by one implementation; and not this
  search, because the full-search protocol does not bind the evaluator by hash
  and rescores all 578 leaves with one implementation. What *is* refused is a
  **future** B re-measurement joining the old series — already barred without a
  new decision. The measured disagreement between the two implementations is
  `3.03e-05` relative, on four calibration items; the decision-level figure is
  the certification's absolute drift against the `1e-4` Pareto epsilon.

  Three ways forward, all of them decisions: amend the frozen contract to name
  both hashes with the measured equivalence as justification; re-measure B with
  the new evaluator (a GPU session, currently barred); or revert candidate 1,
  forfeiting the `76.0×` and the `$7.2748` the ceiling fell by. **Nothing was
  done in any of those directions.** Six tests in
  `scripts/experiments/stage-1/phase_c2/tests/test_phase_c2_baseline_completion.py` are left red and named in
  `logs/state/current.md`, because loosening the guard to green a suite is the
  move the guard exists to prevent.
- **Revisit when.** A real search produces per-expansion telemetry on the
  optimized executable — then the cells become pooled observations and the
  adjustment is retired. Or when the reference-cache recompute waste is
  actually fixed, which requires measuring allocator state *inside* a running
  search rather than on a clean card. Or when the frozen-contract decision
  above is taken, whichever way. The certification review asked for is
  recorded separately, under
  `logs/stages/stage-1/phase_c2/validations/state-eval-certification/v1/`.

<!-- logs/budget/decisions.md lines 1869-1948 -->
## 2026-09-17 — Phase-C2 preparation CLOSED; project cap raised to `$370.0000`

- **Maintainer decision.** The Phase-C2 preparation round is **accepted and
  closed**: the derived 578-leaf space at standing beam width 6, the Top-5 +
  B screening on one fresh seed and the prompt-disjoint screening battery, the
  frozen paired single-seed Δ`correct_overall`(candidate − B) screening rule, the
  selected-C-vs-incumbent-B confirmation on three fresh paired seeds and the
  frozen C1 confirmation battery, the exactly-12-probe schedule, and the
  full-search execution core that stops at a committed Top-5. The planning
  figures are accepted as stated.
- **The cumulative project cap rises from `$320.0000` to `$370.0000`** (+`$50.00`).

  ```text
  cumulative spend                     297.5090
  cap                     320.0000  ->  370.0000
  remaining                22.4910  ->   72.4910
  complete C2 chain ceiling                63.0615
  headroom after the chain                  9.4295
  ```

- **It is an ACCOUNTING ENVELOPE, not a spend authorization.** It is not
  permission to launch either C2 session, and its headroom is **not
  transferable** to C3, C4 or any unrelated experiment. C1's formal
  (`$22.8249`), engineering (`$6.0000`) and package (`$28.8249`) remainders did
  **not** move; the four limits still bind separately.
- **Where the cap lives, and why that is awkward.** `derive_budget.py` reads it
  from `configs/experiments/phase_c1/authorization.json :: accepted_pricing`, so
  one value was amended. That is a PROJECT fact living in one experiment's
  config — poor ownership, recorded as such in the config itself, and left in
  place because repointing every consumer during a governance round would be a
  larger change than the one being made, and a cap with two owners is worse than
  a cap with an awkward one. The closed C2 configs keep `320.0` deliberately:
  they describe what their consumed one-use authorizations ran under, and
  raising them would imply those closed experiments could be re-authorized.
- **The funding verdict is now DERIVED, which the cap raise proved necessary.**
  The pricing record's block said `INSUFFICIENT PROJECT HEADROOM` while printing
  a **negative** shortfall beside it the instant the cap moved — a prose
  conclusion contradicting its own arithmetic, the exact failure this project
  has paid for before. It is now a `funding` block whose status is computed from
  the sign of the shortfall, reporting
  **`FITS THE ACCOUNTING ENVELOPE — NOT AUTHORIZED`**, and five mutations confirm the guard fires: an
  insufficient status against a negative shortfall, a width that claims to fit
  while carrying a refusal, a weakened fitting-is-not-permission clause, a
  dropped re-quote requirement, and prose permitting the beam to be narrowed for
  a price change.
- **Two expired tests, inverted rather than deleted.** One asserted
  `plan_session` REFUSES the search, with a docstring saying that if headroom
  ever rose enough for it to pass, the records were stale. The cap rose and it
  did. It now checks the **invariant** — the record's derived verdict and the
  budget module's behaviour cannot disagree — instead of one side of it. The
  other required at least one refused width, which was right at `$320` and wrong
  at `$370`; it now requires each width's fit flag and refusal text to agree
  with each other. A test that assumes a shortfall is a test that expires.
- **The price basis is planning evidence only.** `$33.1827` rests on a quoted
  `$1.09/h` L40S securePrice. It must be re-quoted live immediately before
  authorization and the ceiling re-derived if the rate has moved. **Beam width 6
  is not narrowed to absorb a price change** — that would buy a cheaper number
  by running a different experiment.
- **Documentation cleanup, non-blocking and taken.** The protocol's final
  `interpretation_discipline` sentence still described the decision boundary as a
  "feasibility floor and equivalence interval" with an "unresolved_equivalence"
  terminal state — Phase-A/B vocabulary for the design C0 retired. The
  semantics were Phase-C's throughout; only that sentence lagged, which is why
  aligning it to the `+0.010` SESOI and GO / NO-GO / INCONCLUSIVE did not reopen
  the protocol. The phrase now survives in exactly one place: the field that
  names Phase B's interval in order to refuse it.
- **The execution sequence, as instructed:** build the full-search
  launcher/grant/readiness/authorization/closure/bundle chain; then one bounded
  real-GPU engineering validation of the CUDA/device/BF16/materialization
  integration the CPU toy run cannot reach; repair ordinary engineering failures
  inside it autonomously; return with the GPU evidence and the completed chain
  for final launch review; do not launch the formal search before that review;
  after a successful search commits its Top-5, **stop**; bind the behavioural
  session against the actual frozen Top-5 afterwards, under its own
  authorization.
- **Not built, deliberately:** multi-session resume machinery. It remains a
  possible future design option and no plan assumes it.
- **Revisit when:** the governance chain and the bounded GPU validation are
  complete and returned for launch review.

<!-- logs/budget/decisions.md lines 1949-2017 -->
## 2026-09-17 — `rank_take` dropped its domain, so the screening battery's provenance was wrong

- **Reviewer finding, and it was exactly right.** `battery_render.rank_take()`
  accepted a `domain` parameter and `build_c2_screening_battery.py` passed
  `domain="phase-c2-screening-battery"`, but the call *inside* `rank_take` was
  still `rank_key(base_digest, stratum, stable_id)` — so it silently fell back to
  `DEFAULT_RANK_DOMAIN = "phase-c1-battery"`. The asset was disjoint,
  deterministic and exclusion-correct; what was wrong was its **provenance**. It
  had been drawn under C1's ordering with C1's prompts excluded, while its
  manifest and the protocol claimed a distinct C2 domain.
- **How it happened, because the mechanism matters.** I applied three
  `str.replace` edits to that file and asserted `old in t` for two of them. The
  third pattern's indentation did not match the file, and `str.replace` with no
  match is a **silent no-op**. So the parameter was threaded through the
  signature, through the caller and into the docstring, and never into the one
  line that used it.
- **The bug was load-bearing, not cosmetic.** Rebuilding under the real domain
  moved the content hash from `c04d9d64…` to `0ad76fc7…` and
  **every per-set hash changed**: the repaired sample differs from the first in
  every stratum. That is why the asset was rebuilt rather than re-documented.
- **Repair, in order:** forward `domain=domain`; add the regressions; rebuild;
  remeasure; regenerate.
- **Three regressions, each confirmed to FAIL with the bug reinstated:**
  `test_rank_take_FORWARDS_its_domain_to_the_key` pins the contract between the
  two functions under three domains, so it catches a dropped argument rather
  than only a changed output; `test_a_different_rank_domain_would_select_a_different_sample`
  is the direct catch, the sibling of the `base_digest` test that already
  existed and should have had a `domain` twin from the start; and
  `test_the_screening_sample_was_drawn_under_the_domain_it_claims` re-derives one
  stratum from the real sources and real exclusions and requires the frozen
  sample to be the declared domain's *and not* the default domain's — the
  provenance claim itself, which no disjointness check can see.
  `test_the_default_domain_still_reproduces_the_frozen_c1_identity` rebuilds
  `c1_confirmation_v1` and compares `content_sha256`, because asserting the
  default's spelling would only prove a constant is typed correctly.
- **Remeasured disjointness, after the rebuild.** All four required zeros hold:
  `c1_confirmation_v1` 0 shared ids / 0 shared prompt hashes; final promotion
  0/0; recovery search 0/0; recovery-training corpus 0. Measured independently
  of the builder's own guard, which also refuses on any collision.
- **The battery is otherwise unchanged**: 950 prompts / 850 scorable, C1's
  mixture imported rather than restated, rebuild deterministic, bytes
  canonicalized beside C1's and both copies verified against the manifest before
  the identity was frozen.
- **Regenerated, not hand-preserved.** Protocol `b883870d…`,
  pricing `65d77a7f…`. The schedule is still 12 probes and the
  battery still 950/850 with the same mixture, so the chain figures are
  unchanged — selection expected `$20.6926`
  ceiling `$29.8788`, standing beam-6
  chain ceiling `$63.0615`, shortfall
  `$40.5705`, minimum cap
  `$360.5705`. The generator derived all of
  them; none was carried over by hand.
- **The stale `_rounding_note` is gone.** It cited the superseded
  `$61.0708 / $358.5798` chain and was framed as an anecdote about one review
  message. It is now a `rounding` block that **derives** the comparison — the
  4-dp chain against the same chain summed from 2-dp display figures, with the
  understatement computed — so it cannot go stale when the components move,
  which they now have twice.
- **Untouched, deliberately:** Search-1, the accepted 578-leaf full-search space,
  C1 evidence, B's measurement, the C3/C4 roadmap, and `src/aadistill`. The
  launcher/grant/authorization/readiness/bundle chain remains unimplemented and
  the driver still does not consume `--authorization-path`; both are recorded as
  owed at authorization time and were not expanded into by this repair.
- **Risks:** none introduced. The repair narrows an identity claim to what the
  bytes actually are. The residual risk is unchanged and already recorded: the
  CPU toy execution leaves CUDA and device placement unverified, so a bounded
  real-GPU engineering validation is owed before any formal launch.
- **Revisit when:** a funding decision is made.

<!-- logs/budget/decisions.md lines 2226-2373 -->
## 2026-09-17 — Search-2 withdrawn; C2 becomes a full joint re-search, and it does not fit the budget

- **Maintainer decision.** The Attempt-8 B→C result is accepted as valid
  **search-stage** evidence. All Attempt-4/8 evidence stays frozen: no Search-1
  rerun, no remeasurement of B or any frozen C candidate, no rewriting of the
  selection or comparison records. The previously preregistered **local
  Search-2 refinement is NOT to be executed.**
- **Context, and why the direction changed.** Search-1 was a restricted search:
  ATTENTION's mixture free, DEPTH / FFN / RESIDUAL_WIDTH pinned at the Phase-B
  incumbent's. It produced a real signal — four of five committed candidates in
  a better ε-Pareto front than B, two dominating it on all three ranked
  objectives, at margins ~50× the disclosure threshold. Read correctly that is
  evidence **about the search procedure**, not about a winner. Polishing
  locally around the winners of a restricted search would inherit the
  restriction; the informative move is to widen it.
- **Decision:** the C2 chain is now

  ```text
  Search-1 restricted search [DONE / FROZEN]
    → full joint re-search
    → Top-K / Top-5 candidate selection
    → bounded 0.86M behavioural recovery selection
    → C2 incumbent
  ```

  The full search exposes implementations, applicable calibration profiles and
  operator order **jointly**, with the accepted ATTENTION library updated to
  the promoted `attention.activation_importance_v1`. The incumbent DEPTH / FFN /
  WIDTH calibration assignments are explicitly **not** assumed to survive the
  ATTENTION change: they were chosen by a search in which ATTENTION declared
  `CalibrationNeed.NONE` and was therefore offered once, however many mixtures
  were active.
- **The space is derived, and `576` is not the space.** Enumerating the live
  registry gives **578** reachable leaves: **576** four-operator leaves plus
  **2** single-step `COMPOSITE_STAGE1` leaves that reach the target directly.
  The decomposed subspace and the total are different claims and both are
  reported. Phase B's comparable space was **290**; the growth is exactly one
  extra branching factor, because the promoted operator consumes calibration
  where the one it replaced did not. Owner:
  `scripts/experiments/stage-1/phase_c2/full_search_space.py`, checked by a test that
  refuses these integers as literals.
- **One exclusion, and it is scientific.** `attention.weight_proxy_v0` is out
  because **C1 is** the isolation experiment between it and the promoted
  operator and it has a completed `GO` verdict. Promotion is what an isolation
  verdict is for; re-entering the loser would cost ~50% more search
  (866 leaves) to re-decide a closed question. Cheap alternatives
  (`depth.positional_v0`, `composite.stage1_sandwich_v0`) are **in** — cost is
  not a reason to exclude.
- **Cost is now better measured than it was.** The table pools both committed
  searches and takes the per-cell maximum. Two consequences:
  `attention.activation_importance_v1` is **no longer unmeasured** — Search-1
  priced it at `1.5 x width.global_pca_v0` and C2 attempt 4 then ran it 14
  times *below* that proxy, so the margin was conservative in the safe
  direction and is retired; and `depth.causal_kl_greedy_v1` deeper went the
  other way, `31.10 → 36.07` min, which is the single figure the price turns on.
- **THE BLOCKER: the STANDING design does not fit the remaining `$22.4910`.**
  Beam width 6 is what `SCHEDULE_V1` declares and what the protocol proposes, so
  it is the width the funding requirement is priced at.

  > **Superseded 2026-09-17.** The behavioural half of this chain was repaired
  > to Phase-C semantics and re-priced; the search figures below are unchanged
  > but the CHAIN figures are not. See the entry above for the live numbers.

  ```text
  full joint re-search   beam 6 (STANDING)  expected $16.0998  ceiling $33.1827  REFUSED
  behavioural selection  11 probes + 4 conditional             ceiling $27.8908
  complete standing chain                   expected $35.2120  ceiling $61.0735
  remaining headroom                                           $22.4910
  shortfall on ceilings                                        $38.5825
  minimum cumulative cap containing both                      $358.5825
  ```

  Stating that minimum is not requesting it.

  **Narrower beams are scientific alternatives, not cost options.**

  ```text
  beam 4   expected $15.4139  ceiling $27.4521  REFUSED   alternative
  beam 3   expected $15.0709  ceiling $24.5867  REFUSED   alternative
  beam 2   expected $14.7277  ceiling $21.7215  fits      alternative
  ```

  A narrower beam leaves the space intact but carries fewer partial paths
  forward, so it explores less of it and can return a different front: adopting
  one is a CHANGED experiment with reduced breadth, registered as the width
  before launch. **Narrowing the beam merely to fit the existing cap is not
  permitted**, and the `$49.6123` beam-2 chain is not this protocol's
  requirement. Beam 2 fits the search *alone* and leaves `$0.77` — not enough
  for any behavioural stage, so funding only the search would fund a chain that
  cannot reach a verdict either way.

  `plan_session` **refuses** the search at the standing width against real
  headroom, and each refusal is recorded per width.

  Every figure is computed from the 4-dp stored ceilings. Adding the
  *display-rounded* search ceiling (`$33.18`) gives `$61.0708` and a minimum cap
  of `$358.5798`, `$0.0027` **below** the derived values; a ceiling rounds up, so
  the derived figures are the ones to fund.
- **Not resolved by shrinking.** The budget module exists to prevent exactly
  that, and the scope was not quietly narrowed to fit. The options — fund the
  standing design by raising the cumulative cap to at least the minimum above;
  deliberately adopt a narrower beam as a *changed* design with reduced breadth,
  registered as the width before launch; or decline for now and leave C2 at the
  accepted Search-1 evidence, which selects no incumbent — are a scientific
  trade, and the trade is the maintainer's.
- **Roadmap restructured** to C1–C4: C1 ATTENTION isolation (COMPLETE, `GO`);
  C2 restricted evidence + full joint re-search + behavioural selection; C3
  causal-KL isolation on the C2 incumbent; C4 conditional re-search if C3
  promotes. The repeated shape is documented family-neutrally in
  `docs/OPERATOR_PROMOTION_CYCLE.md` so a future family reuses the machinery
  rather than a Qwen3-shaped copy.
- **Implementation delta** was one extraction and two instances, not a new
  subsystem: the branching/bound/trajectory/price arithmetic moved to
  `scripts/experiments/search_cost_model.py` with every number injected —
  justified by a real second consumer, and behaviour-preserving, proven by the
  Search-1 back-test still predicting Phase-B attempt 5's levels exactly.
  Nothing was added to `src/aadistill`.
- **Alternatives considered:** keeping Search-2 — rejected by this decision, it
  inherits the restriction; searching the full space at beam 6 on a cheaper card
  — rejected for now, the frozen candidate measurements were taken on L40S and
  changing the card would break comparability with them, which is a separate
  scientific decision; pinning one calibration to save budget — rejected, it
  recreates the restriction the experiment exists to remove.
- **Risks:** the search may still not finish inside any funded envelope; Phase B
  ran 9.08 h on a *smaller* space without finishing. The bound is over beam
  compositions rather than averages precisely because that happened.
- **Multi-session continuation is NOT a current capability, and an earlier draft
  of this record wrongly implied it was.** Content-derived state ids give a
  state an *identity*; they do not preserve the bytes. The frozen Search-1 plan
  records the actual constraint — "the search workdir holds multi-gigabyte
  intermediates that cannot be relayed for resume" — so a fresh provider
  resource would have to **re-derive** any lost state, which is the expensive
  part. Resuming across sessions would need durable large-artifact staging,
  cross-session workdir transport and resume semantics that **this round did not
  implement and did not validate**. It is recorded here as a possible FUTURE
  DESIGN OPTION only, and no persistence subsystem was built for it: the same
  reasoning the maintainer applied to probe retention on 2026-09-05 applies
  here — disproportionate to the present blocker, and it would enlarge the
  change surface of the next paid attempt.
- **Where it lives:**
  `logs/stages/stage-1/phase_c2/plans/phase_c2_full_search_protocol.json`
  (`19d293a6…`), `phase_c2_full_search_pricing.json` (`e5441f49…`) — both DETERMINISTIC, so regenerating
  them is a verification rather than a new document,
  the roadmap, and `docs/OPERATOR_PROMOTION_CYCLE.md`. Nothing in
  `src/aadistill`.
- **Revisit when:** a funding decision is made, or the promoted ATTENTION
  operator's promotion is withdrawn — which would withdraw the exclusion with it.

