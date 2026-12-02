# phase_d2: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 10517-10568 -->
## 2026-10-13 — D2/D3 objectives corrected: the candidate student's own Top-200 confidence

- **Context:** the roadmap's D2 weighted KL by reference-distribution
  confidence, and its D3 used full-vocabulary student entropy. The maintainer
  replaced both before any D2/D3 work ran.
- **Decision (maintainer):**
  1. D1, D2 and D3 keep the same positions, profiles, Top-200 + tail KL,
     geometry, operators, beam, recipe and behavioural endpoint.
  2. D2 and D3 both read the candidate student's own Top-200 conditional
     entropy:
     - `H_s = −Σ_{S_t} q̃ log q̃` over its own Top-K, renormalized;
     - `c_s = 1 − H_s / log 200`.
  3. **D2:** `L = (1/T_x) Σ (1 − c_s) KL`. The denominator is fixed and never
     `Σ w`. The aggregation is per item first, then D1's sub-type/domain rule.
  4. **D3:** `L = (1/T_x) Σ [KL − λ c_s]`, with confidence as a separate reward
     and never a weight. `λ > 0` is frozen before D3 from an independent
     reference.
  5. D2 and D3 have distinct identities. D1's frozen protocol and NO-GO, the
     shared evaluation protocol and R0 are unchanged.
  6. No paid resource is authorized.
- **Implemented (engineering, $0):**
  - generic core `scoring/objective.py`, bound into identity on
    `distribution_support`'s route and absent when undeclared;
  - DEPTH consumes it from the same candidate forward;
  - the state evaluator adds `state.objective.*` with D1's metrics unchanged;
  - the search refuses an objective/measurer/ranking mismatch;
  - FFN/WIDTH/ATTENTION keep D1's local statistic, because no candidate
    student exists at their selection. Their children receive the objective
    through state evaluation and the beam, and the parent-confidence proxy is
    not adopted;
  - the λ rule is registered: the IQR ratio of per-item KL to confidence on
    teacher vs. B, over 209 items. Its GPU measurement (about $0.55) is owed
    before D3;
  - records: `logs/stages/stage-1/families/d_series/plans/d2_d3_objective_contract_v1.json`
    and `d2_d3_objective_design.md`. The roadmap's old D2/D3 sections are
    marked superseded and kept verbatim.
- **Alternatives considered:**
  - **A weight-sum denominator:** rejected by the maintainer, because it
    cancels a uniform confidence rise.
  - **Parent confidence as a proxy in the activation statistics:** not
    adopted. It is not the candidate's confidence, and D3's reward has no
    weight analogue.
- **Risks:**
  - D2 can be lowered by a candidate becoming confident at high-KL positions,
    so raw KL is recorded beside every objective and a low D2 score is never
    read as fidelity.
  - D2/D3 state evaluation averages per item where D1 pooled tokens within a
    sub-type, so `state.objective.raw_kl.*` separates the two effects.
- **Revisit when:** the D2 driver and preregistration are put forward
  (including the behavioural K, decided on screening ability and winner's
  curse, not cost alone), or the λ session runs.

<!-- logs/budget/decisions.md lines 10569-10599 -->
## 2026-10-13 — D2/D3 motivation: capacity-aware student reasoning (contract revision 2)

- **Context:** the maintainer stated why student confidence enters D2/D3.
  A ~0.6B student may solve tasks by trajectories unlike the 4B teacher's, so
  a large teacher KL need not mean worse reasoning, and KL-based selection
  may over-reward imitation.
- **Decision (maintainer):**
  - the motivation, the D2/D3 hypotheses, the separation of four quantities
    and the behavioural diagnostics are part of the formal contract;
  - calibration stays teacher-native, with no student-prefix calibration in
    D2/D3;
  - the goal is neither maximal confidence nor minimal KL. It is structures
    that help the student keep and recover its own effective reasoning,
    validated only by behavioural evidence;
  - nothing may be claimed from observations the evidence does not contain.
- **Implemented ($0):**
  - `d2_d3_objective_contract_v1.json` revision 2. Objective identities are
    unchanged (D2 `999f002b…`);
  - `rollout_profile.py`: a text-level instrument for every unit, with the
    B/q2 baseline in `analyses/d1_rollout_profile.json`;
  - `rollout_rescoring.py`: a per-position own-rollout instrument for new
    candidates, run on the pod before checkpoint release. Estimated 3–5
    GPU-minutes per probe.
- **Recorded limits:**
  - B/q2 have no ids, log-probabilities or checkpoints, so their confidence
    is not available and is not estimated;
  - their correct rates are 2–4%, with 29 shared correct prompt-seeds on
    confirmation, so mechanism analyses are exploratory and low-powered.
- **Revisit when:** a D2 preregistration registers the quadrant thresholds and
  wires the rescoring into its behavioural driver.

<!-- logs/budget/decisions.md lines 10600-10640 -->
## 2026-10-13 — D2/D3 independent review: attribution, λ order, scope, flags, budget

- **Context:** an independent review of `5fc5150d` accepted the D2/D3
  objectives and the D1 evidence reuse, and required six corrections before
  D2's formal search.
- **Decision (maintainer, via the review):**
  1. Remove the state-evaluation aggregation confound, or control for it.
  2. Freeze λ before D2's search, and report independence honestly
     (147 unique items, not 209).
  3. Do not overstate where confidence acts.
  4. High raw KL is a registered flag, never a selection rule.
  5. Wire the rescoring with exact ids, isolation and a measured cost.
  6. The 0.10 family bound is nominal, the budget has one authority, and K = 4
     is prepared.
- **Implemented ($0):**
  - **Aggregation:** the state evaluator aggregates the objective with D1's
    KL-path weighting (`T_x`-weighted per sub-type, critical classes pooled).
    `state.objective.raw_kl.*` equals D1's KL metrics (tested; a mutation is
    caught). The objectives were re-versioned to v2 (D2 `063bafd4…`) in
    contract revision 3.
  - **Reference calibration:** `reference_calibration.py` measures λ (rule
    v2, unique items), the diagnostic thresholds and the rescoring's real GPU
    cost in one pass. It runs before D2's search and needs its own grant.
  - **Flags:** `objective_scope` and `diagnostic_threshold_rule` registered,
    with joint histograms and conservative offline `flag_counts`.
  - **Rescoring:** `rollout_rescoring` gains alignment evidence, exact-id
    refusal and per-sample failure isolation.
  - **Shared protocol:** an erratum on the nominal union bound sits outside
    its hash, so `protocol_hash` 5ed198ae… is unchanged.
  - **Budget:** `current.json` loses the stale `project_cap_usd` 465. The
    deriver's 590 is the one cap.
  - **D2 budget:** `d2_budget_v1.json` gives $36.35 expected and $56.91 hard
    at K = 4, every session under $30, with the rescoring excluded until
    measured.
- **Owed decision:** recording exact engine ids changes the generation
  source set, and therefore the shared protocol's evaluation identity. That
  needs a versioned `d_series_shared_eval` v2 with a record-only equivalence
  check. Until then the rescoring runs on labelled re-tokenized ids.
- **No paid resource authorized.** R0 ($4.00), the reference calibration
  ($1.52) and the D2 search and behaviour each need explicit grants.

<!-- logs/budget/decisions.md lines 10641-10709 -->
## 2026-10-13 — Post-revision-3 review: contract, R0 → calibration, D2 price, token ids, D2 chain

- **Context:** the independent review of `88fdcddc` approved revision 3 in
  principle and required six items. It is not a paid authorization.
- **Implemented ($0):**
  1. **Contract (revision 4, hash `0ebccd15…`).** `aggregation_difference_from_d1`
     no longer contradicts the revision-3 aggregation. The generator test
     refuses any state-evaluation text that claims item-equal weighting. D1
     identities and the objective hashes are unchanged (D2 `063bafd4…`).
  2. **R0, then the reference calibration.** Both have a plan, a campaign
     (AWAITING_GRANT) and a proposed authorization with the exact command:
     - R0: $4.00 grant / $3.60 cap.
     - Reference calibration: $1.52 grant / $1.18 cap.

     The calibration is stage `L` of `topk_adoption_driver.py`. It rebuilds
     B, writes λ and the thresholds **first**, then runs two objective-overhead
     timing pairs, each gated on its whole bound against the deadline. The
     remote script's deadline now counts setup.
  3. **D2 price from D1's own records.**
     - D1's search telemetry (92 rows) is committed, verified against D1's
       evidence manifest.
     - D2's search is priced by D1's `search_cost` with DEPTH at D1's
       measured end-to-end maxima. 15 of 16 DEPTH expansions recomputed the
       reference cache, at up to 2,486 s.
     - The objective's overhead now applies only to the DEPTH loop and the
       state evaluation, as added seconds. Stage L replaces it
       (`--calibration-session`).
     - Result: expected $11.00, planning bound **$33.30 — above the $30
       per-session ceiling**.
  4. **The recompute cause, fixed in core (GPU validation owed).** The cache
     probe read `mem_get_info` with 36 GiB held unused by the allocator; it
     now calls `empty_cache()` first. Stage L's DEPTH pair runs under a
     deliberately hoarded pool and records `cache_fix_validated`. Validated,
     the bound is **$23.68**.
  5. **Exact token ids without moving the protocol.**
     `uncapped_eval_token_ids.py` runs the unchanged generator with a
     read-only post-wave decode hook. Plain vs wrapped runs give identical
     records, summaries and reconstructed fingerprint (tested; two mutations
     caught). `d_series_shared_eval@v1` is unchanged, and v2 is not opened.
  6. **D2 chain:**
     - preregistration draft `d2_preregistration_v1.json`
       (`2641a820…`, K = 4);
     - `d2_session.py`, checked against it at $0;
     - `autoinit_d2_driver.py`, which records the objective commit, the
       KL-only control ranking and the objective telemetry.
- **Programme (live limits; project remaining $122.46):**

  | pricing | D2 search hard | D2 + D3 at hard | + fresh confirmation |
  |---|---|---|---|
  | records (in force) | $33.30, over cap | $131.26, does not fit | short $26.94 |
  | cache fix validated | $23.68 | $112.02, fits | short $7.70 |

  Expected: D2 + D3 $70.63.
- **Owed before a D2 search launch:**
  - the D2 launcher and grant schema (`SessionSpec`, budget spec from the
    priced plan, shell dispatch, the session-launcher registry);
  - the driver deadline from `soft_stop_minutes`. D1's launcher reads a
    non-existent `soft_stop_seconds`, so D1's driver ran with no deadline;
    D1 is closed and its file is left as is;
  - adding `phase_d2` to the formal-allowance scope (maintainer).
- **Maintainer decisions requested:**
  - grant R0 and the reference calibration (or the $1.76 / $1.42
    calibration alternative that guarantees the timing pairs at maxima);
  - approve the D2 preregistration;
  - decide the search price route: the cache-fix validation in stage L, or
    a cap decision;
  - decide the reservation rule.
- **No paid resource authorized.**

<!-- logs/budget/decisions.md lines 10710-10748 -->
## 2026-10-13 — Post-48fcc638 review: R0 and the reference calibration GRANTED

- **Context:** the independent review of `48fcc638` accepts the
  reference-cache fix direction (D1 telemetry: 15/16 DEPTH recomputes beside
  a large reserved-but-unallocated pool). It leaves D1's NO-GO, B, q2, the
  shared evaluation v1 and the D2/D3 science unchanged.
- **Decision (maintainer):**
  - **Grants:**
    - R0: **$4.00 all-in / $3.60 per session**;
    - reference calibration: the complete option, **$1.76 / $1.42**;
    - together at most **$5.76**, with teardown reserves inside each grant
      and never counted twice.
  - **Order:** R0 first, saved and reviewed, then the calibration. Ordinary
    engineering failures are repaired inside the cumulative amount, and a
    retry never resets it.
  - **Stage L must record:**
    - allocator and driver memory before and after `empty_cache()`;
    - the sketch estimate and the admission decision;
    - hits, fills and recomputes;
    - operator wall time and peak memory;
    - cached-vs-recomputed numerical agreement.

    One root DEPTH profile proves the mechanism, not every future expansion.
    The D2 search must keep recording cache modes and stop safely on a
    recompute regression.
  - **`d2_budget.py`** switches price only on hash-bound, validated stage-L
    evidence. A single timing keeps a variation margin.
  - **D2 objective `scored_v1` equivalence** needs its own GPU evidence;
    until then D2 uses `all_v1`.
  - **Programme statistics:** separate the hard ceilings from the unmeasured
    diagnostic estimates. The $590 cap is unchanged, and D2 stays at K = 4.
  - **D2 preregistration:** accepted in principle; the formal search needs
    its own grant.
  - **Next:** the D2 launcher, with `soft_stop_minutes`.
  - **The token-id wrapper** stays diagnostic until it is validated in a
    real vLLM environment.
- **Activation:** R0's `authorization.json` is written and its campaign is
  OPEN. The calibration is activated after R0's review, on its final plan.

<!-- logs/budget/decisions.md lines 10749-10801 -->
## 2026-10-13 — R0 and the reference calibration: results, closeout, re-derived D2 budget

- **Context:** both engineering sessions granted after the post-48fcc638
  review ran, in order, inside their grants.
- **Results.** Owner: `families/d_series/analyses/d2_gpu_evidence_review.md`.
  - **R0, `r0_20261013_154325`, $1.5074: PASS.**
    - DEPTH removal orders are identical (history = oracle = scored_v1) on
      both profiles.
    - Maximum candidate relative difference is 1.65e-7 and state-evaluation
      ranked drift 1.28e-7, both under the 1e-5 tolerances.
    - scored_v1 is 3.7–5% faster on DEPTH and uses about 2 GiB less peak
      memory.
  - **Reference calibration, `refcal_20261013_170714`, $0.8069: complete.**
    - λ = 7.34 and thresholds high_confidence 0.776, high_kl 13.85,
      low_topk_mass 0.432, all frozen in contract revision 5 (`a01b1be7…`).
    - **The cache fix is validated on the GPU.** With a 34.9 GiB hoard and
      0.25 GiB driver-free, the reference was cached (67 fills, 0
      recomputes).
    - Cached and recomputed references are EXACT; recomputing is 1.83×
      slower.
    - D2 objective overhead: +0.184 s per DEPTH candidate and +0.466 s per
      state evaluation. The raw-KL control equals D1's KL to 0.0.
    - The D2 scored-rows equivalence PASSES (2.7e-7 on DEPTH, 8.0e-7 on
      state evaluation, same choice).
    - Rescoring costs 1.83 min/probe.
- **Closeout:**
  - both pods were deleted by their launchers, with the provider confirming
    on the first attempt;
  - both campaigns are booked and CLOSED, totalling $2.3143 of $5.76;
  - no observer, worktree or resource remains.
- **Budget, re-derived automatically from the booked, hash-verified stage-L
  evidence:**
  - D2 search price in force `cache_fix_validated`: $10.80 expected,
    $22.38 planning bound (records price $32.01);
  - D2 $52.66 at hard with reserves;
  - D2 + D3 $105.32, fitting the live $120.14 remainder;
  - with a fresh confirmation $120.82, short by $0.68.

  Engineering reserves are released against the bills, because both
  campaigns are closed.
- **Engineering added this round ($0):** stage-L evidence steps; evidence-bound
  pricing; D2 launch chain (typed grant, launcher, pod branch, soft stop from
  `soft_stop_minutes`, cache-regression guard); per-row token-id alignment.
- **Maintainer decisions now open:**
  - approve the exact preregistration revision (`489f49ba…`);
  - add `phase_d2` to `funds_formal_sessions_of`;
  - choose `all_v1` or `scored_v1` for the D2 search;
  - decide how the $0.68 shortfall of the full programme is handled. The
    options are re-deriving after D2, D3 at K = 2, or a cap decision; none is
    applied.

  The D2 search is not authorized.

<!-- logs/budget/decisions.md lines 10802-10869 -->
## 2026-10-14 — D2 scientific redesign: teacher-confidence-weighted root-reference KL

- **Context.** This is a maintainer scientific decision. It authorizes
  scientific protocol revision and $0 engineering only. It authorizes no pod,
  no paid GPU validation, no formal search, no recovery training and no
  behavioural probe.
- **Decision.** D2 now minimizes
  `L_D2(x) = (1/T_x) Σ_{t∈T_x} c_T(t) KL(p_T ‖ q_C)_t`.
  - `c_T = 1 − H_T/log|V|`, the frozen original teacher's full-vocabulary
    confidence.
  - The KL is Top-200 + tail against the ROOT for every consumer, DEPTH
    included.
  - The `1/T_x` denominator is fixed. There are no thresholds, exponents or
    masks, and the candidate cannot move the weight.
  - **The scope is FULL:** the FFN/WIDTH/ATTENTION activation statistics are
    weighted too, with weighted numerators over `Σw`. The narrow scope is
    documented for comparison only.
  - **Two declared changes from D1:** the DEPTH reference (parent → root) and
    the confidence weighting. It is not "one variable".
- **Identities.**
  - The objective is `objective.d2_teacher_confidence_weighted_kl@v1`
    (`079031e3…`).
  - Contract revision 6.
  - Preregistration v2 (`d2_preregistration_v2.json`), DRAFT.
  - The SearchConfig, measurement protocol, operator configs and ranking
    identity (`OBJECTIVE_PARETO_V1` + objective hash) all move with it.
  - D3 (`7b254538…`, λ = 7.34) is unchanged. D1 and R0 are unchanged.
- **Superseded, never executed.**
  - The student-uncertainty D2 (`063bafd4…`) and preregistration v1
    (`489f49ba…`) are stamped `SUPERSEDED -- NEVER EXECUTED` outside their
    hashes.
  - Stage L's measurement of the old objective now prices D3 only.
  - Stage L's scored_v1 PASS does not extend to the new D2: the D2
    authorization refuses scored_v1 until the new D2's own GPU validation
    passes it.
- **Engineering ($0).**
  - A root reference store, built once per calibration mixture.
  - A full-vocabulary entropy computed in float32 and in chunks.
  - DEPTH on the root reference, with a round-0 parent-KL diagnostic.
  - A state-evaluator objective that reads the teacher's own entropy.
  - Generic continuous-weight activation statistics: `token_weights`,
    weighted denominators, and the weighting identity in the statistics
    cache key.
  - Stores are built up front in the search and the fixed-path replay. A
    suffix replay refuses to run without them.
  - The validity analysis `teacher_confidence.py`.
  - CPU tests for all of it.
- **Cost, re-estimated. Every new term is PROVISIONAL.**
  - **D2 search:** $11.25 expected, $25.24 planning bound, under the $30 cap.
  - **D2 GPU validation (proposal):** $0.72 expected, $1.35 bound, grant
    $1.65.
  - **Programme at hard, with reserves and the validation held:**

    | scenario | hard | outcome |
    | --- | --- | --- |
    | D2 | $57.17 | fits |
    | D2 + D3 | $109.83 | fits, $10.31 left |
    | D2 + D3 + fresh confirmation | $125.33 | **$5.19 short** |

    K stays 4 and the cap is unchanged. The levers are recorded and none is
    applied.
- **Next, needing a maintainer decision.**
  - Grant (or not) the D2 GPU validation
    (`phase_d2/plans/d2_gpu_validation_plan.json`).
  - Approve preregistration v2.
  - Add `phase_d2` to `funds_formal_sessions_of`.
  - Decide the $5.19 programme shortfall.

<!-- logs/budget/decisions.md lines 10870-10910 -->
## 2026-10-14 — D2 revision-6 review: contract revision 7, the GPU validation chain, its acceptance protocol

- **Context.** An independent review of `16d67285` passed the D2 redesign in
  principle and asked for $0 engineering before any paid validation. The
  review is not a paid authorization.
- **Contract revision 7 (`9ad4ec23…`).**
  - D2 and D3 each own their objective, motivation, scope, where-it-applies,
    diagnostics and claim boundary.
  - Revision 6 still described the student's Top-200 confidence as a shared
    signal, and FFN/WIDTH/ATTENTION as never consuming an objective.
  - The D2 objective (`079031e3…`), D3 (`7b254538…`, λ = 7.34), the ranking
    and the rules are unchanged.
- **Preregistration v2** is regenerated as `721ffddc…`, still DRAFT. The
  superseded draft `317596c4…` is recorded under `superseded_drafts`.
- **The GPU validation is stage V of `topk_adoption_driver.py`**
  (`phase_d2/d2_gpu_validation.py`). It runs on the stage-L/R0 launcher,
  remote payload, campaign and watchdog chain.
  - Booking moved in-tree: `scripts/shared/pod/book_engineering_subrun.py`.
  - The plan, proposed grant and campaign are in
    `families/d_series/validations/d2-gpu-validation/v1/`. That moves the plan
    from `phase_d2/plans/d2_gpu_validation_plan.json`.
- **Numeric acceptance is registered in three classes:**
  - **arithmetic on identical inputs** (gated);
  - **bsz=1 vs bsz=3 execution drift** (reported, never gated);
  - **all_v1 vs scored_v1 at the formal bsz=3** (R0's tolerances; decides
    scored_v1 only).

  Integrity is gated. The diagnostics are recorded as measured and never
  change a definition.
- **Proposed grant.** Not granted.
  - $0.77 expected and a $1.40 session cap, which covers the core steps at
    their bounds.
  - $1.70 all-in, with the $0.30 reserve.
  - This is $0.05 above the earlier proposal: V4/V5 now price the round-0
    parent-KL diagnostic.
  - The programme shortfall (D2 + D3 + fresh confirmation, at hard) is
    $5.24.
- **Next.** The maintainer decides whether to grant the $1.70 engineering
  validation. It is written as `authorization.json` from the proposal; the
  launch command is in the proposal.

<!-- logs/budget/decisions.md lines 10911-10951 -->
## 2026-10-14 — Stage V final review: three $0 fixes before the paid validation

- **Context.** The final independent review of `161c5ea7` accepts the
  protocol and the $1.70 proposal in principle. It names three evidence and
  safety defects to close before any paid session. The review is not a
  grant.
- **(1) Full-scope integrity.** `verdicts()` now gates every statistics
  operator.
  - Gated: FFN, WIDTH and ATTENTION executed both arms. The full arm is
    weighted by this session's root store, declares the D2 objective, and its
    collector's denominator equals the weight sum (1e-9 relative). The narrow
    arm is unweighted. Both children reach the target, finite.
  - V3 records each operator's failure against that operator. A partial V3
    is FAIL even when V4 runs on FFN's child.
  - Integrity is tri-state.
  - Selection overlaps stay diagnostics, with no threshold.
- **(2) Adoption.** `d2_gpu_validation.adopt` decides what counts as
  evidence; `d2_validation_evidence` reads through it. A run is adopted only
  when:
  - it is COMPLETE;
  - its objective, contract, preregistration and plan identities equal the
    committed records;
  - its verdicts, recomputed from its measurements, equal the recorded ones;
  - validation is PASS.

  `scored_v1` additionally needs row equivalence PASS. A failed run is booked
  and billed and unlocks nothing.
- **(3) Booking.** `book_engineering_subrun.py` is append-only.
  - The same subrun, run, cost and evidence rebooks idempotently. A different
    run under a booked id is refused.
  - `teardown_confirmed` is copied and hashed.
  - A run without it is booked with a `resource_risk` and blocks `--close`.
- **Unchanged.** The D2 objective, root KL, full scope, teacher entropy,
  D2/D3, K = 4, the registered arithmetic tolerances, drift as a diagnostic,
  and R0 / stage-L history.
- **Plan.** `plan.json` gains the integrity tolerance and the adoption rule.
  The proposal stays $0.77 expected, $1.40 cap and $1.70 all-in. The
  preregistration and the contract are unchanged.
- **Next.** The maintainer decides whether to grant the $1.70 against the
  executable commit named in `authorization.proposed.json`.

<!-- logs/budget/decisions.md lines 10952-10973 -->
## 2026-10-14 — Stage V conditional engineering authorization ($1.70) and its pre-launch fixes

- **Decision (maintainer).** The Stage V D2 GPU engineering validation is
  GRANTED $1.70 cumulative all-in. That is one L40S, a $1.40 session cap and
  $0.77 expected, with the $0.30 teardown reserve inside. It is conditional on
  three $0 fixes and on re-binding the executable commit. Ordinary repairs and
  retries stay inside the $1.70.
- **Not granted:** a D2 search, recovery, screening, confirmation, D3, or any
  cap change.
- **Fixes ($0):**
  1. V3 → V4 device handoff. V4 and V5 place V3's host-built FFN child on the
     session device. They refuse a parent, root sketch or confidence on any
     other device, and record the devices, transfer time and peak VRAM.
     `ChildBuilder`'s generic contract is unchanged.
  2. `d2_validation_evidence` adopts against the caller's repository root.
  3. The premises record the executed commit. Adoption requires it to equal
     the granted `executable_commit`.
- **Also:** the drift Jaccard is vectorized, token decoding is cached, and the
  launcher's report is tested on a stage-V record.
- **Science unchanged.** The executable commit is re-pinned in the
  authorization record.

<!-- logs/budget/decisions.md lines 10974-11014 -->
## 2026-10-14 — Stage V executed: validation PASS, campaign CLOSED ($0.6532 of $1.70)

- **Execution.** Run `d2val_20261014_103301` on L40S pod `pln3gsuw6lvlzb`
  at $1.09/h, executed commit `d09fc8f7`, under the conditional grant. The
  first acquisition attempt was a $0 capacity refusal.
  - Wall time 35.7 min; cost **$0.6532** all-in.
  - Teardown was provider-confirmed and hashed. The campaign is booked and
    CLOSED.
  - The evidence is adopted: identities, executed commit and recomputed
    verdicts all match.
- **Verdicts.**
  - **Arithmetic PASS**: entropy ≤ 2.3e-6 nats, confidence ≤ 2.1e-7,
    reduction ≤ 4.8e-9 relative, raw-KL control 0.0.
  - **Integrity PASS**: all four operators; the full-scope denominators equal
    the weight sum exactly.
  - **Row equivalence PASS**: DEPTH 0.0 relative with the same choice; state
    evaluation 8.0e-7. D2 may run scored_v1.
- **Findings** (descriptive; owner `families/d_series/analyses/d2_stage_v_evidence_review.md`).
  - c_T has a narrow range: median ≈ 0.999, IQR 0.042–0.055, ESS ≥ 99.4%.
  - It is uncorrelated with B's KL (Spearman ≈ 0). The weighted objective is
    96–97% of the raw KL.
  - On a non-root DEPTH round, weighted and unweighted root-KL rankings
    agree at ρ = 0.999 with the same choice. Root and parent rankings differ:
    ρ = 0.81, different choice.
  - Full-scope selections move only slightly: FFN Jaccard 0.984, ATTENTION
    35/36 layers identical, WIDTH subspace overlap 0.989.
  - BF16 bsz 1-vs-3 drift is real (store entropy max 1.07 nats, state
    objective max 0.235) and stays a diagnostic.
- **Re-priced from the measurements.**
  - The D2 search is $11.75 expected and $25.84 bound.
  - The programme at hard: D2 + D3 fits; adding a fresh confirmation is
    short by **$4.79**.
  - Project remaining $119.49; engineering remaining $3.68.
- **Recommendation.** Engineering GO for the formal D2 search. Before
  approving preregistration v2, the maintainer should decide whether to
  accept that D2, as frozen, mainly tests the root reference with a small
  weighting effect, or to hold for a new scientific version. Nothing is
  changed autonomously.
- **Still not authorized:** the D2 search, recovery, screening, confirmation,
  D3, and cap changes.

<!-- logs/budget/decisions.md lines 11015-11066 -->
## 2026-10-14 — D2 version 3: teacher Top-K confidence × union Top-K KL (Evidence-Informed Pre-Search Scientific Revision)

- **Context.** Stage V's adopted evidence on version 2 showed the
  full-vocabulary confidence moving the objective only 3–4% (IQR 0.042–0.055)
  and the root reference dominating the D1→D2 difference. The maintainer
  decided a new scientific version before any formal search. This round is
  authorized for $0 protocol and engineering work only: no pod, no paid GPU,
  no D2 search, recovery or behavioural probe.
- **Decision.** D2 version 3 minimizes `(1/T_x) Σ c_T(t) KL_U(t)`:
  - `c_T = 1 − H^{K+1}_T / log(K+1)`, the frozen teacher's entropy over its
    own Top-200 and one tail at absolute probabilities (categories derived);
  - `KL_U` on the teacher's Top-200 ∪ the candidate's own Top-200 + one tail
    (`reference_student_union_topk_tail_v1`, deterministic tie-break), the
    teacher's probability of candidate-only entries retrieved exactly from
    its stored final hidden state and log-normalizer through its output head;
  - the root as reference for every consumer; full scope; fixed `1/T_x`.
  - Identities: objective `90e851fd…`, contract revision 8 `1321017a…`,
    preregistration v3 `b5281092…` (DRAFT), ranking identity
    `c9a4e821…` (`ranking_identity/v2`, policy + objective + support).
  - Three declared changes from D1 (DEPTH reference, KL support, weighting);
    not single-variable; no third KL-only search.
- **Supersession.** Version 2 (`079031e3…`, revision 7 `9ad4ec23…`,
  preregistration v2 `721ffddc…`) is SUPERSEDED BEFORE FORMAL SEARCH — STAGE V
  ENGINEERING VALIDATION COMPLETED. Its science, hashes and records are
  unchanged; only status fields are stamped. Stage V's adoption now binds the
  identities its own plan registered, so its evidence stays version 2's.
- **Untouched.** D1 (no objective, `reference_topk_tail_v1`), D3 (`7b254538…`,
  λ = 7.34, its support, parent-reference DEPTH and ranking identity), R0,
  stage L and Stage V records.
- **Evidence at $0.** Core oracle and consumer tests; real-logits check on a
  stand-in checkpoint (`analyses/d2v3_real_logits_check.json`): 0 bound
  violations over 21,416 positions, union error ≤ 1.6e-5, retrieval ≤ 6e-5,
  73% bf16 boundary ties.
- **Price** (version 2's measured terms + provisional union terms): D2 v3
  search $12.36 expected, **$30.70 planning bound** against the $30 cap
  ($29.34 if v3's scored_v1 equivalence passes). Programme at hard: D2 + D3
  fits ($4.70 left); with a fresh confirmation **$10.80 short**; fits at
  expected. The cap and K are unchanged.
- **Proposed, not granted:** the minimal v3 GPU validation
  (`validations/d2v3-gpu-validation/v1/plan.json`): $0.26 expected, $0.85
  cap, $1.15 grant; no B rebuild; Stage V's mechanisms reused. Its driver stage
  is the next $0 engineering step.
- **Alternatives considered.** Approving version 2 as frozen (would test mainly
  the root reference); a teacher-only K+1 KL with the new confidence (keeps the
  tail blind spot); full-vocabulary KL (O(T·V) reference state).
- **Risks.** The provisional union terms may price the search above the cap;
  the real teacher's K+1 confidence range is unmeasured; bf16 drift between
  bsz 1 and 3 remains a diagnostic.
- **Revisit when:** the v3 GPU validation's measurements exist; then the
  maintainer decides preregistration v3, the search grant and the programme
  shortfall.

<!-- logs/budget/decisions.md lines 11067-11104 -->
## 2026-10-14 — D2 v3 W-series built at $0; the $1.22 GPU validation proposed

- **Context.** The maintainer's independent review of `8b460ab5` passed the
  v3 protocol in principle and authorized the W1–W6 engineering at $0; no
  paid GPU, preregistration v3 stays DRAFT.
- **Done.** Stage W of `topk_adoption_driver.py`
  (`phase_d2/d2v3_gpu_validation.py`), executable commit **`4248d7db`**:
  - W1 union stores, K+1 confidence vs float64, the real c_T distribution,
    bsz drift; W2 K+1-weighted FFN child; W3 union KL vs a float64 oracle on
    the **float32-head** teacher distribution (16 items × 3 candidates),
    bounds, retrieval, ties, float32-head vs native-bf16 as a protocol
    difference, synchronized component timings; W4/W5 DEPTH all_v1/scored_v1;
    W6 state evaluation with the raw-KL control inside one v3 evaluation (a
    cross-support control is refused; the historical Top-K KL is a
    diagnostic only).
  - CPU rehearsal through the driver's own `main()` (bf16 toy teacher):
    every step, verdict, flush, deadline skip and failure-evidence path.
  - Stage V's mechanisms reused; the acquisition loop is parametrized
    (`ACQ_STAGES=W`); no B rebuild.
- **Corrections found while building it.**
  - The D2 search grant's scored_v1 gate read Stage V's — version 2's —
    PASS; it now requires stage W's (version 3's own) equivalence.
  - The earlier proposal's step bounds were not measurement-based; W3 and W6
    are now priced from their parts (forwards, float32 GEMM, float64 oracle,
    suite stores). Proposal **$0.28 expected, $0.92 cap, $1.22 grant** (was
    $0.85 / $1.15).
- **Registered before any number exists:** the arithmetic/integrity/row
  tolerances, the step bounds, and a scientific **GO / HOLD / NO-GO**
  recommendation rubric referenced to version 2's Stage V values. The rubric
  recommends; it never changes K, the mapping, the tail or the support.
- **Price.** Unchanged and still provisional: D2 v3 search $12.36 expected,
  $30.70 bound; a cap-compliance plan is recorded (re-price from stage W, the
  scored_v1 lever only if v3's own equivalence passes, else a verified
  two-session journal resume, else a maintainer decision). Programme at hard:
  D2 + D3 fits; with a fresh confirmation $10.80 short (not addressed here).
- **Still not authorized:** the $1.22 W session, preregistration v3, the D2
  search, recovery, behaviour, D3, cap changes.

<!-- logs/budget/decisions.md lines 11105-11124 -->
## 2026-10-14 — D2 v3 Stage W engineering authorization ($1.22)

- **Decision.** The maintainer, after an independent review of `a23ff86e`
  (Engineering GO), authorized D2 v3's Stage W GPU engineering validation and
  confirmed it directly: one L40S, $0.28 expected, $0.92 session cap, $1.22
  cumulative all-in including the $0.30 teardown reserve, executable commit
  `4248d7db`, W0–W7 only.
- **Recorded.** `validations/d2v3-gpu-validation/v1/authorization.json`
  (GRANTED; equal to the proposal on money, plan, commit and command); the
  campaign is OPEN.
- **Live pre-launch checks (17:01 UTC).** L40S $1.09/h secure (stock Low);
  0 provider pods; project remaining $119.49 of $590; engineering remaining
  $3.68; package remaining $131.65; no pending reconciliation; campaign
  booked $0; the executable commit is on the remote branch; the launcher's
  budget derivation returns a $0.92 session ceiling (3,038 s).
- **Not covered.** The D2 search, recovery, behavioural evaluation, D3,
  approval of preregistration v3, any cap change. Preregistration v3
  (`b5281092…`) stays DRAFT; the protocol, K = 200, K = 4, the tolerances and
  the formal topology are frozen for the session.

<!-- logs/budget/decisions.md lines 11125-11180 -->
## 2026-10-14 — D2 v3 Stage W executed: validation FAIL, not adopted, campaign CLOSED ($0.2538 of $1.22)

- **Run.** `d2v3val_20261014_170824` on L40S pod `20ji79950u9arw`
  ($1.09/h), after two $0 capacity refusals. Executed commit `4248d7db`,
  which equals the grant's. Provider teardown was confirmed and hashed, and
  booking is append-only. 0 pods were listed at 17:29:40 UTC. The acquisition
  loop has exited and no observer is left running.
- **Verdicts,** recomputed from the measurements and equal to the recorded
  ones:
  - arithmetic **FAIL**, on `kl_bounds` only;
  - integrity PASS;
  - scored_v1 PASS;
  - validation **FAIL**.
- **Adoption is refused,** so the price in force keeps the provisional union
  terms.
- **The FAIL.**
  - 175 of 46,056 float32 positions fall outside the registered
    `4·eps·|log Z_teacher|` slack, against a registered maximum of 0.
  - The float64 oracle bounds hold with 0 violations.
  - Every float32 union KL is within its registered abs + rel tolerance
    (max 1.15e-4).
  - **Diagnosis:** the slack was calibrated at $0 on a CPU stand-in (1.6e-5).
    It is about ten times tighter than the plan's own float32 tolerance for
    the same quantity, and it has no relative term. This is a gate-definition
    defect, not an error in the union KL. Every upper-bound violation is
    provably within the registered tolerance.
- **No rerun under this grant.** The repair changes a registered tolerance
  after its FAIL was seen, and the grant forbids relaxing a tolerance post
  hoc. The FAIL record is kept unchanged. The campaign is CLOSED, and the
  unspent $0.9662 lapses.
- **Measured, descriptive:**
  - c_T IQR 0.123 / 0.095 and ESS 0.975 / 0.981, against v2's 0.042–0.055
    and ≥ 0.994;
  - the weighted objective is 84.9% of the raw KL mass, and
    Spearman(c_T, KL) = −0.72 on W2's child;
  - DEPTH round 0: parent → root changes the choice from 26 to 17
    (ρ 0.804);
  - root teacher-Top-K vs union: identical order;
  - unweighted vs weighted: ρ 0.997, same choice and same top 3;
  - FFN full-scope weighted vs D1 narrow: overlap 0.964;
  - state evaluation: 0 teacher forwards, 5.3 s faster.
- **Price.**
  - In force, unchanged: D2 v3 search $12.36 expected, $30.70 bound.
  - Counterfactual on the measured terms (not adopted): $24.90 all_v1 and
    $24.21 scored_v1 if the cache holds; $34.53 if it regresses.
  - Programme at hard: D2 + D3 + a fresh confirmation is now $9.91 short
    (was $10.87), because the closed campaign counts at its bill.
- **Recommendation to the maintainer: HOLD.**
  - Neither the weighting nor the union moves the measured DEPTH selection.
    A v3 search would mainly re-test the root reference.
  - Options: stop D2 v3; or run it with that claim boundary after a
    prospectively registered bounds gate and a new Stage W grant.
- **Unchanged.** Preregistration v3 (`b5281092…`) stays DRAFT. The D2
  search, recovery, behaviour, D3 and caps are not authorized.
- **Owner:** `logs/stages/stage-1/families/d_series/analyses/d2v3_stage_w_evidence_review.md`.

<!-- logs/budget/decisions.md lines 11181-11220 -->
## 2026-10-14 — D2 v3 on HOLD, not terminated; Stage W revision 2 built and proposed

- **Maintainer decision** (independent review of `193313fe`):
  - D2 v3 stays on **HOLD and is not terminated**. One parent, one profile
    and one DEPTH round do not settle whether a full search is worth running.
    Beam search, later states, WIDTH/ATTENTION paths and recovered correctness
    are unknown.
  - Nor may the weighting be claimed to improve student correctness.
  - The protocol is frozen: no v4, no change to K, the mapping, the support or
    the beam. Preregistration v3 stays DRAFT.
- **Revision 1 is kept as is.** `d2v3val_20261014_170824`, validation FAIL:
  - plan `931c7502…` and evidence `66a80d17…` are unchanged;
  - the campaign stays CLOSED;
  - the unspent $0.9662 is not reused.
  - A versioned erratum (`validations/d2v3-gpu-validation/v1/erratum_validity_report.json`)
    corrects the validity report's stated definition. Its numbers are
    unaffected.
- **Revision 2** (executable commit `7ef64f3b`, plan `31377a77…`):
  - **Accuracy.** Both partition KLs are checked against float64 at
    abs 1e-4 + rel 1e-4 × KL64, from one registered error budget.
  - **Order.** The float64 order is checked at a 1e-12 × (1 + KL) slack.
  - **Crossings.** Float32 crossings are checked against the combined
    triangle-inequality bound. Each side is recorded with its counts, maximum
    magnitude and float64 values. Every position near a tolerance is recorded
    in full.
  - **Attribution.** A same-input pass separates float32 rounding from the
    store's teacher-input path.
  - **Validity report.** The teacher-confidence report (schema v2) reads its
    definition from the store's declared identity.
  - **Tests.** A predicate table, seven mutants (including revision 1's
    slack), an independent oracle, and float32 extremes on both paths.
  - **Unchanged.** Steps, sample, objective, support and every other
    tolerance.
- **Proposed grant** (`v2/authorization.proposed.json`): $0.28 expected,
  $0.92 cap, **$1.22** all-in. It is a new grant with a new campaign. The
  programme holds it as outstanding engineering, so the shortfall for D2 + D3
  + a fresh confirmation at hard is $11.13 until the grant closes.
- **Not covered:** the D2 search, recovery, behavioural screening and
  confirmation, D3, and approval of preregistration v3.

<!-- logs/budget/decisions.md lines 11221-11262 -->
## 2026-10-14 — D2 v3 Stage W revision 2 executed: validation PASS, ADOPTED, campaign CLOSED ($0.2493 of $1.22)

- **Run.** `d2v3r2val_20261014_185259` on L40S pod `ehienq52s3pjzp`
  ($1.09/h), on the first attempt.
  - Executed commit `7ef64f3b`, which equals the grant's.
  - Provider teardown confirmed and hashed; booking append-only.
  - 0 pods and 0 volumes at 19:07:31 UTC. The acquisition loop exited, and
    no observer is left.
  - Stage W across both revisions: $0.5031.
- **Verdicts.** Recomputed verdicts equal the recorded ones:
  - arithmetic PASS (9/9);
  - integrity PASS;
  - scored_v1 PASS;
  - validation PASS.
  - `d2v3_validation_evidence` adopts it.
- **KL gate.**
  - Teacher-Top-K and union KL: max |float32 − float64| 1.146e-4, 0
    violations, worst excess −9.08e-5.
  - Float64 order: 0 violations.
  - Crossings: 89 lower (max 4.8e-7) and 15,266 upper (max 1.01e-4), all
    within the combined bound.
  - **0 anomalies.**
  - Attribution: the float32 reduction alone is ≤ 3.4e-5; the largest error
    comes from the store's teacher input path.
  - Revision 1's slack would flag the same 175 positions, so these numbers
    reproduce revision 1's.
- **Re-pricing** (adopted measured terms):
  - D2 v3 search: $11.32 expected, **$24.32** bound (fits $30); $23.69 at
    scored_v1, now eligible; $33.94 if the cache regresses.
  - Programme at hard: D2 + D3 + a fresh confirmation is **$3.78 short**. The
    reservation rule is not yet satisfied.
- **Registered rubric, literal outcome: "between".** It is not GO: the
  choices do not differ, ρ is 0.997, and the IQR is 0.123/0.095. It is not
  HOLD: IQR > 0.06 and ESS < 0.99.
- **Recommendation:** proceed to the maintainer's review of preregistration
  v3 and the formal search, with the claim boundary stated. Settle the $3.78
  reservation shortfall first.
- **Not authorized:** the D2 search, recovery, behaviour, D3 and caps.
  Preregistration v3 (`b5281092…`) stays DRAFT; its non-science budget block
  was re-derived and its hash is unchanged.
- **Owner:** `logs/stages/stage-1/families/d_series/analyses/d2v3_stage_w_r2_evidence_review.md`.

<!-- logs/budget/decisions.md lines 11263-11318 -->
## 2026-10-14 — D2 v3 GO: preregistration v3 approved, project cap $590 → $595, one formal search granted

- **Decision** (maintainer, Post-Stage-W-R2 independent review of `7211e142`,
  confirmed directly).
  - **Scientific GO for the D2 v3 Full Search under the frozen protocol.**
    This is the maintainer's research-investment decision. The registered
    Stage W rubric's literal result was BETWEEN and is **not** rewritten as GO.
  - **Preregistration v3 `b5281092…` APPROVED.** Its status field records
    this; the hash is unchanged.
  - Frozen and unchanged:
    - the objective `90e851fd…`;
    - Top-200 + tail teacher confidence;
    - teacher ∪ candidate Top-200 + tail KL against the root reference;
    - full scope; beam width 6; Top-4 quality retention;
    - bsz 3, length_sorted_v1, scored_v1;
    - recovery, behavioural protocol, seeds, statistics and guardrails.
  - No v4, no KL-only search, no formula change.
  - **Attribution.** D2 changes three things against D1: the DEPTH reference,
    the KL support and the weighting. Stage W's single-round DEPTH difference
    came mainly from the root reference. That does not show the full beam and
    the recovered behaviour are determined by it.
- **Budget amendment** (`configs/stages/stage-1/phase_c1/authorization.json`,
  `_amendment_2026_10_14_d2v3_search`):
  - project cumulative cap $590 → **$595** (+$5.00);
  - `phase_d2` is added to `funds_formal_sessions_of`;
  - formal, engineering, package and the $30 per-session envelope are
    unchanged;
  - no history is rewritten.
  - Derived after it: spent $471.0152; project remaining **$123.9848**.
  - The programme reservation now holds (scored_v1 price in force): D2 at hard
    leaves $70.01 against $68.16 needed for D3 and a fresh confirmation, so
    D2 + D3 + fresh is $122.13, with $1.85 left. The $5 is not free budget.
- **Row selection.** `scored_v1` is approved. `d2_budget` / `d2_authorization`
  now price the declared selection, and scored_v1's price exists only on the
  adopted stage-W equivalence. Hard $23.69 against all_v1's $24.32; the $0.63
  saving is real only on that evidence.
- **Search durability, checked at $0.**
  - Root cause of D1's loss: the account balance. It is now gated before
    create, at max($30, hard + $5); the live balance is $142.30.
  - The search's append-only journals (`states.jsonl`, `telemetry.jsonl`,
    `journal.jsonl`) are now relayed off the pod on every poll.
  - The Top-4 checkpoints are fetched before teardown and re-identified from
    the bytes that arrived. The teardown gate refuses deletion until all 4 are
    secured.
  - The success-path artifact spec matched all 5 classes on a driver-shaped
    tree.
  - Restore requires bytes and digest matches; no resume is planned.
- **Grant** (`logs/budget/approvals/autoinit_d2_grant.json`): ONE formal D2
  search session, search and Top-4 only.
  - About $11.14 expected; about $23.69 planning hard at $1.09/h; $0.30
    teardown reserve; ≤ $30 per session; ≤ $595 cumulative.
  - The issuer re-derives the exact ceiling at the live quote. A ceiling
    above that range stops and needs a new decision.
- **Not authorized:** D2 recovery, screening and confirmation; D3; a fresh
  confirmation; any promotion.

<!-- logs/budget/decisions.md lines 11319-11360 -->
## 2026-10-15 — D2 v3 formal search COMPLETE; programme re-derived from actual spend; screening not authorized

- **Context.** The one D2 search granted on 2026-10-14 ran as
  `d2_search_20261015_051722` (session commit `d64490ee`, scored_v1, L40S at
  $1.09/h).
  - It completed 92/92 expansions and 12 complete leaves, and committed the
    preregistered Top-4 by the objective ranking with no lineage diversity.
  - All four checkpoints were fetched off-pod and re-identified before the
    teardown gate allowed deletion; their sha256 were recomputed on the dev
    box.
  - The provider confirms 0 pods.
  - Closeout: `logs/stages/stage-1/phase_d2/runs/d2_search_20261015_051722/closeout/outcome.json`.
  - Review: `logs/stages/stage-1/families/d_series/analyses/d2_search_evidence_review.md`.
- **Cost.** $5.5364 all-in (GPU $5.2679 + 400 GB disk $0.2685, 289.98 min),
  against $11.14 expected and the $23.6923 hard cap. The provider debit was
  $5.5053; the larger derived figure is booked.
  - After the session: formal remaining $122.4260; engineering $3.1804;
    package $125.6064; project $118.4484 of $595.
- **Decision (accounting, autonomous).** `d2_budget.programme_scenarios` now
  carries a COMPLETE D2 search through its closeout (`d2_search_completed`)
  instead of planning it again at its hard ceiling. Its actual cost is already
  inside the live limits, so the old view counted it twice.
  - D2 remaining = screening + confirmation = $29.98 at hard with reserves.
  - After it, $88.47 remains against $68.16 for D3 plus a fresh confirmation.
    The reservation holds with $20.31 to spare.
- **Descriptive results (proxy only, not behaviour).**
  - The Top-4 by the objective, by the raw union KL and by D1's PARETO_V1
    (KL-only control) are the same four states (4/4). Across leaves,
    Spearman(objective, raw union KL) = 0.993.
  - The root reference changed DEPTH's first removed layer in 12/12 non-root
    expansions. The weighting changed 13 of 112 greedy choices.
  - The Top-4 is one lineage, WIDTH(dom) → DEPTH(dom), with removed layers
    4 9 13 18 30 32 34 35.
  - On D1's own state metric, D2's best leaf scores 7.2009 against D1's best
    of 7.4341.
- **Not authorized:** D2 recovery screening and confirmation; D3; a fresh
  confirmation; any promotion. Each needs a separate maintainer grant.
  - Screening also needs a D2 behavioural session chain first; D1's is bound
    to D1.
- **Revisit when** the maintainer decides on D2 screening. The frozen field is
  four near-siblings.

<!-- logs/budget/decisions.md lines 11361-11421 -->
## 2026-10-15 — D2 screening chain built at $0; search evidence corrected and made durable; screening grant PROPOSED, not authorized

- **Context.** This is the maintainer's Post-D2-v3-Search Independent Review of
  `7dd31165`. It accepted the search as COMPLETE and kept K = 4. It
  authorized $0 work only: the screening driver, launcher and governance;
  verification of inputs and evidence durability; tests; and a grant proposal.
  No pod and no probe.
- **Budget contract (autonomous, $0).** A completed D2 search now leaves the
  programme plan only when exactly one run satisfies nine machine-readable
  clauses (`families/d_series/search_completion.py`):
  - the grant's identity;
  - the terminal state;
  - the full trajectory;
  - the committed Top-K;
  - the secured checkpoints;
  - the manifest and archive;
  - the teardown;
  - a cost the budget authority books;
  - no unsettled resource.

  The old string-prefix rule is gone. Mutation tests cover every clause and
  every missing record. The real run passes, and project remaining stays
  $118.4484.
- **Erratum to derived evidence** (`evidence/derived_evidence_erratum_v1.json`).
  - The two "shared" D1/D2 states are one artifact. That is one comparison,
    |Δ| 4.3e-5 under different teacher-logit protocols.
  - The leaf field labelled D1's metric is D2's unweighted union KL.
  - The 7.2009 vs 7.4341 comparison is a cross-protocol proxy.
  - The v1 files are frozen. The `_v2` files and the review's erratum section
    correct them. Raw data, ranking and digests are unchanged.
- **Durability.**
  - The four committed checkpoints and the evidence archive are on the relay
    (`stage1/phase_d2/d2_search_20261015_051722/`). They were restored into an
    independent directory and re-identified at all four identities.
  - `states.jsonl` re-expanded from the archive matches the manifest.
  - They are registered in the checkpoint registry with their consumers, and
    are not retirable while screening and the confirmation are open.
- **Screening chain.**
  - New files: `d2_screening.py` (contract), `d2_screening_authorization.py`
    with its issuer, `autoinit_d2_screening_launch.py`,
    `autoinit_d2_screening_driver.py`, `rescore_d2_probe.py`,
    `rank_d2_screening.py` (off-pod), the setup branch, artifact specs and the
    pod preflight.
  - It reuses D1's probe functions and durability functions. D1's are now
    parameterized by path, with D1's defaults unchanged.
  - The arms come from the relay, not from re-materialization.
  - Host admission requires the protocol's exact image identity
    (`…@595.91.07`).
  - The training runtime and the attested evaluation protocol must equal the
    shared rung's before training and before generation.
  - The token-id sidecar and the rescoring are failure-isolated diagnostics.
- **Price (live $1.09/h).** Screening is expected $15.0704 and hard $19.4558,
  plus $0.30 reserve. All four money conditions pass.
  - D2 remaining is $28.27 at hard. After it, $90.18 remains against $66.45
    for D3 plus a fresh confirmation.
- **Proposal.** `logs/stages/stage-1/phase_d2/plans/d2_screening_grant_proposal.json`
  asks for one screening session within a $25.00 cumulative envelope.
- **Not authorized:** any pod; the eight probes; the shared confirmation;
  B/q2 retraining; D3; a fresh confirmation; any promotion.
- **Revisit when** the maintainer decides on the screening grant.

<!-- logs/budget/decisions.md lines 11422-11466 -->
## 2026-10-15 — D2 screening: conditional $25.00 cumulative grant; three $0 repairs before issuance

- **Context.** The maintainer's D2 Behavioural Screening Final Independent
  Review of `8e8ae849` confirmed the $0 preparation: the four committed D2 v3
  initializations, the two frozen seeds, eight probes,
  `e1_p1_kd_heavy@0.86M`, `d_series_shared_eval@v1`, B's two imported units as
  the comparator (q2 descriptive), the off-pod frozen ranking, and exactly one
  candidate advancing or none. No protocol change; K stays 4; B and q2 are not
  retrained.
- **Decision.** A **$25.00 cumulative all-in grant** for ONE frozen screening
  rung (`approvals/autoinit_d2_screening_grant.json`), issued only after three
  $0 repairs, their tests, commit, push and the executable-commit rebinding:
  - **A.** The off-pod ranking verifies each candidate unit's label, seed,
    arm and initialization against the frozen unit, its admission record,
    its rows and generations by the shared protocol's checks, a re-score by the
    pinned scorer reproducing every figure, and its training records against
    the protocol's recovery block. Self-hash-valid but contradictory records
    are refused.
  - **B.** The run manifest and completion record the ranking reads are
    required, digest-verified training records under D2's layout. They are
    secured independently of the checkpoint copy, are part of the resume set,
    and gate the release, "evidence complete" and the prune. D1's default
    layout is unchanged.
  - **C.** An issuance requires the envelope's remainder to cover the derived
    session hard ceiling PLUS the $0.30 teardown reserve. Any earlier attempt
    without a booked cost and verified teardown (or a record that nothing was
    created) refuses the issuance; a potentially paid attempt is never $0.
- **Money.** Expected about $15.07 and planning hard about $19.46 at the live
  rate, each re-derived at issuance; reserve $0.30; per-session cap $30;
  project cap $595. The $25 is cumulative, not a session ceiling, and is not
  spent to fill it. Host redraws are paid time in the same ledger. The
  D3/fresh-confirmation reservation is never drawn on.
- **Runtime.** B's training and evaluation runtime identity is kept. On a
  mismatch the session stops before training or generation, and the
  comparability problem is reported. No other torch, transformers, vLLM or
  driver is substituted.
- **Correction.** The readiness review now marks the pod-side identity,
  training-runtime and evaluation-protocol checks as mandatory gates still to
  run, not as completed verification.
- **Not authorized:** the D2 shared confirmation; B/q2 retraining or
  regeneration; D3; a fresh confirmation; any promotion; a cap change.
  Screening stops at the confirmation authorization boundary.
- **Revisit when** the screening rung completes, or its envelope cannot fund
  a full session plus the reserve.

<!-- logs/budget/decisions.md lines 11467-11496 -->
## 2026-10-15 — D2 screening attempts 1–2: no admitted host; draws constrained to the protocol hosts' country

- **Context.** Two attempts under the $25.00 screening grant ended before
  setup:
  - `d2_screening_20261015_183412` hit provider capacity. No pod id, $0.
  - `d2_screening_20261015_183734` drew five L40S hosts, and host admission
    refused all five: 580.126.09 four times in SE, 580.167.08 once in US. It
    is booked at **$0.4518** (conservative; the provider balance moved
    $0.1393).

  No measurement began in either.
- **Diagnosis.**
  - The protocol's 595.91.07 hosts — B's two screening/confirmation
    sessions — were in **AU**.
  - Every unconstrained draw since 2026-10-06 that landed in SE carried
    580.126.09 (the D1 search's, the D2 search's and four today).
- **Decision (ordinary engineering, P12.1).** The launcher may now constrain
  the provider create to a country.
  - `SessionRunner.placement()` passes `--country-code` only when a launcher
    declares it, so every other launcher's command is unchanged.
  - The next attempt asks for AU. Host admission still requires the exact
    595.91.07 identity: this narrows where hosts are drawn, never what is
    accepted.
  - If AU offers no capacity or its hosts are refused too, the session stops
    and the comparability problem is reported. No other driver, torch,
    transformers or vLLM is substituted.
- **Money.** The envelope remainder is $25.00 − $0.4518 = $24.5482, which
  still covers the session's $19.4558 hard ceiling plus the $0.30 reserve.
- **Revisit when** an AU-constrained attempt is refused or finds no capacity.

<!-- logs/budget/decisions.md lines 11497-11531 -->
## 2026-10-16 — D2 screening COMPLETE: c4 advances by the frozen rule; confirmation NOT recommended; stopped at the confirmation boundary

- **Context.** Attempt 4, `d2_screening_20261015_203346`, ran on an admitted
  AU host (`…@595.91.07`) under the $25.00 cumulative grant.
  - All eight probes trained, generated, scored and verified off-pod; the
    runtime and evaluation identities equal the shared protocol's.
  - The pod was torn down and confirmed gone.
  - Cost is $12.5212 all-in; the rung total over four attempts is $12.9730
    ($12.0270 of the envelope unspent).
- **Result** (owner `…/evidence/d2_screening_ranking.json`).
  - The frozen rule advances **c4** (`3a4173e4…`), pooled correct 0.02765 vs
    B's 0.02175 (Δ +0.0059). It leads c3 by 0.0006, and no candidate was
    vetoed.
  - All four candidates raise usable rollout over B by +7.5 to +10.4 points.
    That is descriptive; the guardrail is veto-only.
- **Budget.** The completed rung leaves the programme plan through the new
  contract `families/d_series/screening_completion.py` (seven clauses, mutation
  tested).
  - Project remaining is $105.4754.
  - D2 now holds only the confirmation, $8.51 at hard.
  - After it, $96.97 remains against $66.45 for D3 plus a fresh confirmation.
- **Recommendation (the maintainer's to decide).** Do not fund the shared
  confirmation of c4.
  - Its screening Δ (+0.0059) is already below the registered SESOI (0.01)
    before winner's-curse shrinkage.
  - q2 screened higher on these rows (+0.00825) and confirmed at −0.0004.
  - The paired evidence is +3 and +7 net prompts of 850.
  - The usable-rollout gain and the near-floor correctness (2–3% for every
    arm) are inputs to a future preregistration, not a re-reading of this
    one.
- **Stopped at the confirmation authorization boundary.** Not started: the
  shared confirmation; D3; a fresh confirmation; any promotion.
- **Revisit when** the maintainer decides on the confirmation, or on what D3's
  preregistration should measure.

<!-- logs/budget/decisions.md lines 11532-11576 -->
## 2026-10-16 — Maintainer decision: run c4's D2 shared confirmation ($12.00 cumulative); the executor's recommendation is not adopted

- **Record governance (additive).** The 2026-10-16 screening entry above
  carries the EXECUTOR's recommendation not to fund the confirmation. It was
  advice to the maintainer, never a maintainer decision. It is not rewritten;
  this entry records what the maintainer decided.
- **Context.** The maintainer's D2 Screening Independent Review of `6bc472f6`
  accepts the screening as COMPLETE and its frozen result unchanged:
  `ONE_CANDIDATE_ADVANCES: c4` (`3a4173e4…`). The screening evidence and the
  frozen ranking are untouched.
- **Decision.** Run c4's shared confirmation. D2 is not stopped early because
  the screening Δ is below the SESOI. The maintainer's reasons:
  - the frozen screening rule selected the best unvetoed candidate and did not
    register Δ ≥ SESOI as an entry condition for the confirmation;
  - two fixed seeds (1,700 scorable prompt-seeds) leave the screening
    estimate highly uncertain;
  - q2's screening→confirmation drop argues for an independent confirmation,
    not for a presumed failure;
  - the budget covers it without touching the D3 + fresh-confirmation
    reservation.

  This is a research-investment decision, not a claim that c4 is better than
  B.
- **Frozen protocol.** Candidate c4 only, from its INITIAL committed
  checkpoint. Seeds 396880939, 766527341, 1004399678. The `d1_confirmation`
  battery (950 prompts, 850 scorable), `e1_p1_kd_heavy@0.86M`, and the shared
  confirmation rung's generation and scoring. Comparator: B's three imported
  units; q2 is descriptive.
  - The verdict is registered: `correct_overall`, SESOI 0.01, one-sided α
    0.025, the frozen bootstrap at seed 450870042, ≥ 2 of 3 seed deltas
    positive, the usable-rollout veto. The outcomes are SHARED_GO / NO_GO /
    INCONCLUSIVE, and INCONCLUSIVE is terminal.
- **Grant.** $12.00 cumulative all-in
  (`approvals/autoinit_d2_confirmation_grant.json`).
  - About $6.59 expected and $8.21 hard, each re-derived at the live rate.
    Reserve $0.30, per-session cap $30, project cap $595.
  - Issuance requires: the screening complete by its contract; every attempt's
    cost known; remainder ≥ hard ceiling + reserve; and the D3 +
    fresh-confirmation reservation intact with the envelope's remainder held.
- **Not authorized:** c1/c2/c3, re-screening, B/q2 retraining, reuse of
  screening-trained weights, D3, a fresh confirmation, any promotion, a cap
  change. Stop at the next scientific authorization boundary after the
  verdict.
- **Revisit when** the confirmation verdict is recorded.

<!-- logs/budget/decisions.md lines 11577-11612 -->
## 2026-10-16 — D2 shared confirmation of c4: NO_GO (frozen verdict); D2 complete; stopped at the scientific boundary

- **Context.** The confirmation ran once, as `d2_confirmation_20261016_105802`,
  under the maintainer's $12.00 grant.
  - Host: an admitted AU host (`…@595.91.07`); draw 1 (AU, 580.178.04) was
    refused.
  - Probes: three, from c4's INITIAL checkpoint, every identity equal to the
    shared protocol's.
  - Verification and teardown: every unit verified off-pod; the pod was torn
    down and confirmed gone.
  - Cost: $5.0260 all-in.
- **Verdict.** The registered rule gives **NO_GO**. Owner:
  `…/evidence/d2_confirmation_verdict.json`.
  - Δ (c4 − B) is −0.0106, with one-sided 97.5% UCB −0.0016 < SESOI 0.01.
  - Seed deltas are −0.0094, −0.0176 and −0.0047, so 0 of 3 are positive.
  - The usable guardrail passed (+0.067 pooled).
  - The verdict is terminal for c4 on these rows. Screening's +0.0059 was a
    selected, optimistic estimate.
  - The usable-rollout gain is secondary evidence and does not replace the
    endpoint.
- **Budget.** The confirmation leaves the programme plan by the rung
  completion contract; D2 is complete, at $23.5354 measured.
  - Project remaining is $100.4494; formal $104.4270; package $107.6074.
  - D3 plus a fresh confirmation needs $66.45 at hard, leaving $34.00 spare.
- **Evidence.** Both behavioural archives have a second, relay copy, restored
  and re-hashed. The checkpoint registry records no open consumer for the
  four D2 initializations; they are retained pending the next decision.
- **Executor's recommendation (the maintainer's to decide).**
  - No fresh confirmation for c4: it is undefined after a NO_GO.
  - Before D3, a $0 design pass on what it measures. Two candidates (q2, c4)
    raised usable rollout over B without raising correctness at the 0.86M
    recovery budget, where correctness is 2–6% for every arm.
  - Owner: `d2_confirmation_result_review.md` §7.
- **Not authorized:** D3, a fresh confirmation, any promotion, a cap change.
- **Revisit when** the maintainer decides D3's design and grant.

