# phase_c2_behavioural: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 2018-2132 -->
## 2026-09-17 — C2's behavioural question, stated simply: C against B

- **Maintainer clarification, and it simplifies the science.** C1 already
  established the behavioural incumbent B: after the frozen `0.86M` recovery,
  pooled `correct_overall` was `105/2550 = 4.12%` against the old incumbent's
  `70/2550 = 2.75%`, a paired `+0.01372549` with a `GO` verdict. Neither
  Search-1 nor the full joint search performs any recovery training, so the only
  behavioural question after the search is **does the selected C, after the same
  frozen `0.86M` recovery, outperform B?**
- **The original control is removed from confirmation.** It answers no
  additional C2 question: a candidate that beats the old control but loses to B
  must not promote, and one that beats B gains no promotion information from it.
  Confirmation is now **C vs B** on three fresh paired seeds, and the
  behavioural guardrails use the incumbent-relative semantics C1 already used,
  with B as the comparator operand — C1's own binding, reused rather than
  re-pointed. A third recovery arm would have cost three probes and bought
  nothing. It also keeps the cycle scalable: C4 and beyond challenge the CURRENT
  incumbent instead of repeatedly retraining the original initialization.
- **Screening is now prompt-disjoint, which is the part seed-disjointness could
  not fix.** C0's inferential unit is the **prompt** and it measured substantial
  same-prompt cross-seed dependence — ICC `0.25 ± 0.095`, and
  `P(correct | correct on another seed) = 0.257` against a `0.022` marginal, an
  `11.7x` lift. Selecting and confirming on the same prompts leaks the selection
  into the confirmation however fresh the seeds are. So a second battery was
  built and frozen:

  ```text
  c2_screening_v1   950 prompts / 850 scorable   content c04d9d648b2a9e4e…
                  SUPERSEDED 2026-09-17: drawn under the WRONG rank domain;
                  rebuilt as 0ad76fc79f5e7ebf…  (see the entry above)
  mixture           IDENTICAL to c1_confirmation_v1 (imported, not restated)
  disjoint from     c1_confirmation_v1: 0 shared ids, 0 shared prompt hashes
                    final_promotion, recovery_search, recovery_training: 0 / 0
  rank domain       phase-c2-screening-battery  (independent ordering, not C1's tail)
  ```

  The mixture is preserved exactly because `correct_overall` and its `+0.010`
  SESOI are defined **on** the mixture: a screening delta only informs a
  confirmation delta if both measure the same distribution. Disjointness was
  measured independently of the builder's own guard.
- **`battery_render.rank_key` gained an optional `domain`**, defaulting to C1's,
  so an independent sample is possible without touching the frozen builder. That
  it is behaviour-preserving is **proven, not asserted**: `c1_confirmation_v1`
  was rebuilt and reproduced `a285d61f…` exactly.
- **The schedule, re-derived prospectively:**

  ```text
  screening      1 seed  x (Top-5 + B)  on c2_screening_v1     =  6 probes   ranks only
  confirmation   3 seeds x (C + B)      on c1_confirmation_v1  =  6 probes   decides
  total                                                          12 probes   exact
  ```

  No conditional rung, no fourth seed. The screening ranking rule is frozen:
  maximize the paired single-seed Δ`correct_overall`(candidate − B); B is the
  anchor and never advances; `usable_rollout` is never positive ranking credit;
  an exact tie breaks on the already-frozen full-search ordering and then the
  deterministic state id.
- **Re-priced.** Selection expected `$20.6926`, ceiling
  `$29.8788` over 12 probes (was `$25.4344` / `$36.7378` over
  15 with a control arm). Standing beam-6 chain expected
  `$36.7924`, ceiling `$63.0615`;
  shortfall `$40.5705`; minimum cumulative cap
  `$360.5705`. The corrected rule holds: the ceiling
  rests on observed per-probe maxima plus named reserves, never on a mean. **No
  project-cap increase is requested** and these are not yet funding-decision
  numbers.
- **Execution wiring, and what is deliberately not built.** The full joint search
  now has its own driver —
  `scripts/pod/autoinit_phase_c2_full_search_driver.py`: `bind_identities` →
  `full_joint_search` → `commit_top_k`, and it **stops**. It is a caller of
  `run_phase_a_search` rather than a copy of Search-1's driver, which is coupled
  to a conditional baseline rebuild it does not need. It trains nothing, measures
  no behaviour, and a test parses its AST to refuse any call or import naming
  recovery, probes, `correct_overall`, screening, confirmation or
  `usable_rollout` — so one authorization cannot buy both a search and a
  promotion decision. The behavioural session is **not** implemented, because its
  candidate set does not exist until the search commits one; the launcher and
  governance chain are **owed at authorization time** and would be process
  protecting nothing today.
- **The toy execution earned its keep.** Driving the real driver end to end at
  toy scale — real operators, real checkpoints, real reloads, real measurement —
  found a real defect: `str(selection.relative_to(REPO))` raises whenever the
  search workdir sits outside the repository. It would not have fired on a pod,
  where the workdir is under the repo, but it is exactly the crash the C1 battery
  builder documents as open debt elsewhere, and it was in the LAST stage, where a
  crash converts a completed search into a failed session.
- **Two consumers I had not enumerated, both caught by their own tests.** A new
  `scripts/pod` script must be classified in `docs/POD_SCRIPTS.md`; and my first
  toy fixture registered substitute profiles under the REAL qualified ids, which
  poisons the process-global profile registry for every sibling test in the
  session. Both fixed — the fixture now uses the real materialized mixtures and
  scales only the items handed to the search.
- **Alternatives considered:** keeping the canonical control "for the
  guardrails" — rejected, the guardrail operand is bindable to the incumbent and
  C1 already did exactly that; making the screening battery smaller to save
  money — rejected, the mixture and size are what make a screening delta
  informative, and the saving would be one probe-equivalent; screening on a
  subset of the confirmation prompts — rejected, that is the leak this repair
  exists to close.
- **Risks:** one screening seed on 850 held-out prompts is thin evidence on
  which to eliminate four candidates, and a genuinely better candidate can be
  dropped there. That is a power cost of the bounded design, not a validity cost
  — the confirmation interval stays valid for whatever advances — and the
  alternative is 5 × 3 + 3 = 18 probes. Recorded so the trade is deliberate.
- **Where it lives:**
  `logs/stages/stage-1/phase_c2/plans/phase_c2_full_search_protocol.json`
  (`bc7aa6fa…`), `phase_c2_full_search_pricing.json`
  (`2a8c02ec…`), `c2_screening_battery.json`
  (`5b471d1b…`), the roadmap's C2c section, and
  `docs/OPERATOR_PROMOTION_CYCLE.md`, which gained two rules: challenge the
  current incumbent and only it, and screen on held-out prompts rather than only
  held-out seeds. Nothing in `src/aadistill`.
- **Revisit when:** a funding decision is made, or C0's behavioural design is
  superseded.

<!-- logs/budget/decisions.md lines 2133-2225 -->
## 2026-09-17 — C2's behavioural stage had reverted to the design C0 retired

- **Reviewer finding, and it was correct.** The accepted full joint SEARCH was
  fine; its behavioural selection stage was not. The protocol reused **Phase-B's**
  `sa/sb/sc`, its `0.011695296982299022` equivalence interval and its
  successive-selection semantics — a design **C0 explicitly retired** as
  scientifically weak (~1.2 SE interval, ~1.23 SE Phase-B resolving margin),
  which is precisely why C1 stopped using `SuccessiveHalvingPlan` and
  `EquivalenceRule`. C0 also excluded `sa/sb/sc` from confirmation because the
  incumbent was selected under them. And the frozen Search-1 plan independently
  says a later behavioural B→C test belongs on the Phase-C battery and
  semantics. Reverting to Phase B contradicted three frozen records at once.
- **How it happened:** I reached for the most recent *behavioural selection over
  a Top-5 candidate set* in the repository, which is Phase B's, and reused its
  contract wholesale because the shape matched. Shape matched; the science did
  not. The newest accepted **design** and the newest accepted **shape** were
  different documents, and I took the wrong one.
- **Repair — C2c only.** Search-1 is untouched and the accepted full joint search
  is unchanged. C2c now uses C1's discipline, read from C0 and C1's execution
  preregistration rather than restated: the frozen `c1_confirmation_v1` battery
  (950 prompts / 850 scorable), `c1_confirmation_scoring@v1`, the frozen
  `0.86M` recipe **kept**, the stratified prompt-cluster bootstrap with seeds as
  fixed blocks, SESOI `+0.010`, design alternative `+0.015`, and **GO / NO-GO /
  INCONCLUSIVE with no forced winner**. Phase B's interval and successive
  selection are named in the record as **not used**, so a future reader sees the
  refusal rather than an absence.
- **Fresh C2 seeds, derived rather than chosen.** Four seeds by C1's own rule
  under a `:phase-c2:` domain from C0's frozen base digest, skipping the
  Phase-A/B selection seeds **and C1's three** — the latter because the anchor
  this stage tests against was *promoted* under them, the same winner's-curse
  channel one step along. Materialized and hash-bound in the protocol before any
  candidate behavioural result exists, as C0 required of C1.
- **Bounded without becoming uninterpretable.** A select-then-confirm split on
  **disjoint** seeds: screening (1 seed, Top-5 + B, 6 probes) ranks and cannot
  promote; confirmation (3 seeds, advanced + B + control, 9 probes) decides.
  **15 probes, exact** — no conditional rung, because C0 fixed three seeds and
  `fourth_seed: never`. Exactly one candidate advances, so one hypothesis is
  confirmed and no multiplicity correction is needed; the claim boundary states
  that the candidate was selected on disjoint data and the interval is not a
  simultaneous statement about all five. Advancing two would need Holm and three
  more probes — recorded as the trade it is.
- **Anchors.** B is unconditional in both rungs, because Search-1's `state_eval`
  evidence cannot substitute for a behavioural comparison against it. The
  canonical control is unconditional in confirmation and **binds the
  catastrophic-capability veto's control operand** — C0 requires that operand to
  be named and not silently re-pointed; C1 bound it to the incumbent for want of
  a control arm, and C2 probes one, which also supplies the absolute floor an
  anchor-relative veto cannot.
- **Pricing correction: a mean was doing a bound's job.** `selection_pricing.py`
  said its per-probe runtime was a MEAN over six C1 probes and then scaled it
  into a field labelled a hard ceiling. Per-probe timings do exist — C1 attempt
  18 emitted `PROBE_TRAINED` and `PROBE_SCORED` markers — so the ceiling now
  rests on the observed **maxima**, with two named reserves above it. The
  evidence is asymmetric and the record says so: training spread `1.003×` across
  six probes (fixed 860,000-token budget, so its max is a sound bound), scoring
  spread `1.241×` (generation length depends on the checkpoint and under P18 is
  bounded only by the effective context), so a `generation_length_risk` reserve
  funds a doubling of scoring's observed maximum for unseen initializations.
  That multiple is an isolated, stated judgement, not a measurement.
- **Re-priced.** *(Superseded 2026-09-17: the control arm was removed and
  screening moved to its own battery, so the schedule is 12 probes and the chain
  figures changed. See the entry above for the live numbers; the reasoning below
  still stands.)* Selection: expected `$25.4344`,
  ceiling `$36.7378` over 15 probes
  (was `$19.1122` / `$27.8908` over 11 on a mean basis). Standing beam-6 chain:
  expected `$41.5342`, ceiling
  `$69.9205`; shortfall
  `$47.4295`; minimum cumulative cap
  `$367.4295`. **No budget increase is
  requested**, and these are not yet funding-decision numbers: the repaired
  protocol awaits review.
- **Alternatives considered:** keeping Phase-B semantics and arguing the
  interval is adequate — rejected, C0 already measured that it is not; running
  all five candidates on all three seeds (30 probes) — rejected as unnecessary
  once screening and confirmation are seed-disjoint, and the reviewer explicitly
  allowed a valid prospective elimination scheme; screening on a *subset of the
  confirmation seeds* — rejected, that is the winner's-curse channel C0 named.
- **Risks:** one screening seed is thin evidence on which to eliminate four
  candidates, and a genuinely better candidate can be dropped there. That is a
  power cost of the bounded design, not a validity cost — the confirmation
  interval remains valid for whatever advances — and the alternative is 30
  probes. Recorded so a reviewer can trade it deliberately.
- **Where it lives:**
  `logs/stages/stage-1/phase_c2/plans/phase_c2_full_search_protocol.json`
  (`37d417a4…`), `phase_c2_full_search_pricing.json`
  (`ba930a69…`), the roadmap's C2c section, and
  `docs/OPERATOR_PROMOTION_CYCLE.md`, which gained two rules: selecting among K
  candidates is not the two-arm case, and a mean is not a bound. Nothing in
  `src/aadistill`.
- **Revisit when:** a funding decision is made, or C0's behavioural design is
  itself superseded — in which case this stage follows the newest accepted
  design rather than the newest matching shape.

<!-- logs/budget/decisions.md lines 10136-10178 -->
## 2026-09-20 — The C2 behavioural CAMPAIGN ceiling rises to `$35.7600`, and a session ceiling is not the same number

- **Context:** the campaign was authorized at a cumulative all-in ceiling of
  `$33.2099`, a figure that at the time coincided *exactly* with what one fresh
  full-length session may cost at `$1.09/h` on an L40S with 120 GB. The two
  roles — "how much may this campaign spend in total" and "how much may this
  one attempt spend" — were therefore the same number, and the code could not
  tell them apart. attempt3 then spent `$2.5425` and stopped in stage P on
  ENOSPC with no verdict, at which point `campaign_continuation_gate` correctly
  refused a successor: settled `$2.5425` plus a remaining-work bound of
  `$33.2098` does not fit under `$33.2099`.
- **Decision:** the maintainer raised the **cumulative campaign** ceiling to
  `$35.7600`, an increase of `$2.5501`, and held attempt4 at NO-GO until three
  `$0` repairs were made and reviewed. The **session** ceiling did not move and
  must not: `1800.53` min, `$32.7097` GPU, `$0.5002` disk, `$33.2099` all-in,
  120 GB, at a re-quoted `$1.09/h`.
- **What the separation is in code:** `campaign_all_in_hard_usd` is a sixth
  authorization amount, deliberately outside `AUTHORIZATION_AMOUNT_FIELDS`. The
  five session amounts are reconciled against each other and against the frozen
  record; the campaign figure is reconciled against nothing but the session
  all-in it must be able to fund. `window_minutes` takes no campaign argument,
  so there is no path from it into the deadline, and `session_decomposition`
  reads the frozen record, so there is none into the work. The maintainer's
  number lives in the reviewed tree as
  `behavioural_governance.CAMPAIGN_ALL_IN_CEILING_USD`, and issuance refuses a
  grant that disagrees with it — a grant is hand-written, and that is where a
  ceiling typo would enter unreviewed.
- **Alternatives considered:** raising `all_in_hard_usd` to `$35.7600` — refused
  by the maintainer and by the loader, which reconciles all-in against
  `gpu + disk`; a `$35.7600` all-in would fail that identity, and had it somehow
  passed, every consumer deriving a window would have read the larger number as
  permission for a longer, dearer session. Shortening the experiment to fit the
  original ceiling — refused: the protocol is frozen at twelve probes and the
  funding question is the maintainer's, not the gate's.
- **Risks:** the campaign ceiling now funds `$35.7600` of a `$370.0000` project
  cap against a corrected cumulative of `$311.7468`, leaving `$58.2532`. One
  full attempt4 plus the settled `$2.5425` consumes `$35.7524` of it. A second
  full attempt after that would need another maintainer decision, and the gate
  is where that need becomes visible rather than an overrun.
- **Revisit when:** attempt4 reaches a terminal behavioural result — GO, NO_GO
  or INCONCLUSIVE, all complete — or when a further attempt would exceed
  `$35.7600`.

