# phase_d3: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 11684-11728 -->
## 2026-10-16 — Maintainer: the new D3 is a fixed-q2 DEPTH teacher-reference ablation; its probe plan is three recovery probes

- **Context.** In the same clarification, the maintainer stated that:
  - the new D3 is the **fixed-q2 DEPTH teacher-reference ablation**;
  - the original student-confidence D3 (objective `7b254538…`, λ 7.34) is
    cancelled and unexecuted.

  The maintainer also corrected the new D3's probe plan. An earlier instruction
  had proposed five behavioural probes, inherited from D1's two screening and
  three confirmation seeds. The new D3 has one predefined treatment, not a
  Top-K candidate field.
- **Decision: the probe plan.**
  1. First complete the structural ablation.
  2. If the final initialization is byte-identical to q2's, do not retrain.
  3. If it changes, propose **three recovery probes** on D1's three historical
     confirmation seeds and the corresponding battery.
  4. Compare against the historical q2 and B results with per-seed, paired and
     per-domain evidence.
  5. These reused-battery comparisons are **exploratory**, not a fresh
     independent confirmation.
  6. The two historical screening seeds are optional supplementary evidence.
     Any rule for adding them is registered before any D3 behavioural outcome
     is observed.
- **Claim boundary.**
  - The historical batteries measure the mixed-domain protocol, not the
    clarified fluid-reasoning objective.
  - An improvement in the old overall correctness or usable rollout is not a
    demonstration of superior fluid reasoning.
  - A capability-aligned, contamination-controlled evaluation is designed
    separately. The historical B/q2 checkpoints are retired, so a new battery
    cannot reuse their scores.
- **Gap on record.**
  - The repository holds no record of the instruction that defined the new D3
    and cancelled the original, or of the boundary it set for the $0
    implementation. This session did not receive it. This entry records what
    the clarification states.
  - The D3 treatment, its structural-ablation procedure and its implementation
    boundary must be supplied before the $0 implementation starts.
  - The programme snapshot `d_series_programme_budget.json` still prices the
    cancelled D3 (screening plus confirmation). It is re-derived when the new
    D3 is defined.
- **Not authorized.** Paid GPU execution, behavioural probes, the fresh
  independent confirmation, any promotion.
- **Revisit when** the new D3's defining instruction is on record.

<!-- logs/budget/decisions.md lines 11729-11807 -->
## 2026-10-16 — New D3 defined (maintainer): fixed-q2 DEPTH teacher-reference ablation; $0 readiness built; stopped at the paid boundary

- **Context.** The maintainer supplied the complete definition of the new D3
  that the earlier entry recorded as missing. The cancellation of the
  student-confidence D3 and the probe-plan correction stand as recorded
  above; they are not restated or rewritten here.
- **Question.** On D1-q2's exact path, does choosing DEPTH's layers by
  `KL(T ‖ C(S))` (the original teacher) instead of `KL(P ‖ C(S))` (the parent
  after q2's FFN step) give a better initialization for recovery?
- **What differs from q2.** One declared variable. Everything else is q2's:
  - the reference-defined Top-200 + tail;
  - the supervised positions and the aggregation;
  - the calibration data;
  - the greedy removal, the 36 → 28 geometry and the tie-break;
  - FFN, WIDTH and ATTENTION and their own rules;
  - D1's evaluator.

  No D2 weighting, reward, union support or path is introduced. The
  reference's own Top-K defines the support, so the support's token ids
  change with the reference; that is part of the declared switch.
- **Decision: what was built at $0.**
  - **Core.** A versioned, generic `kl_reference` operator-config key
    (`scoring/kl_reference.py`):
    - absent is the historical parent, with no recorded hash moved;
    - `root_reference/v1` makes DEPTH read the stored teacher reference
      through the existing store, built by `materialize_fixed_path` from the
      root before step 0 and bound to the root, mixture, support and
      execution protocol;
    - missing, mismatched, unbound or conflicting declarations are refused;
    - the parent-reference KL of every candidate is recorded as a diagnostic.

    It is declared in the CUDA-surface guard.
  - **D3 records.**
    - The registration: `phase_d3/plans/d3_registration_v1.json`,
      `43156f21…`; treatment path `5948a3c9…`; DEPTH config `b5dfa707…`.
    - The control evidence (`d3_control_q2.json`).
    - The structural outcome rule: NO_STRUCTURAL_CHANGE, STRUCTURAL_CHANGE or
      UNEXPLAINED_BYTE_DIFFERENCE.
    - The conditional three-probe rung (D1 confirmation seeds and battery,
      q2 primary, B anchor) with an EXPLORATORY descriptive rule: no alpha,
      no SHARED_GO, no promotion, no screening seeds.
  - **Sessions.**
    - The structural driver and launcher, `SESSION_KIND d3_structural`, with
      AU host admission to the protocol image.
    - The probes as a third rung of the shared behavioural driver.
    - Two one-use authorization types, the issuer, the setup branches and
      the artifact specs.
    - The pod preflights, the closeout with relay durability, and the
      exploratory analysis.
- **Price.** Owner: `d3_budget_v1.json`.

  | Session | Expected | Hard | Hard + reserve |
  |---|---|---|---|
  | Structural | $0.86 | $3.02 | $3.32 |
  | Probes | $6.59 | $8.21 | $8.51 |

  The old D3/fresh reservation is not transferred. Live limits: project
  $100.4494, formal $104.4270, package $107.6074, engineering $3.1804. Both
  sessions at hard with reserves leave $88.62.
- **Proposed, not granted** (`d3_grant_proposal.json`).
  - Structural envelope $7.00 now.
  - Probes envelope $12.00 after STRUCTURAL_CHANGE.
  - Adding `phase_d3` to `funds_formal_sessions_of` is a maintainer
    amendment.
- **D1 test debt.** 27 historical D1 tests were repaired, test files only:
  - 24 chain tests had test grants typing the $590 cap; they now derive the
    live cap;
  - 3 design tests now assert the recorded snapshot (the 2026-10-14
    amendment's `before`) or pin the recorded money for regeneration.

  No frozen record was edited. The stale D-series objective navigation is
  regenerated: its generator reads the current D3 from the registration.
- **Not authorized:** paid structural or behavioural execution, a Full
  Search, reopening D1/D2, the cancelled D3, data downloads or generation,
  Stage-0/2/4 experiments, promotion, cap changes.
- **Revisit when** the maintainer decides the structural grant and the
  funding amendment. Owner of the readiness facts:
  `phase_d3/analyses/d3_readiness_review.md`.

<!-- logs/budget/decisions.md lines 11808-11871 -->
## 2026-10-17 — Maintainer: D3 structural GO ($7.00 cumulative) after two $0 repairs; phase_d3 on the formal book

- **Context.** The maintainer's independent review of `0375d7d8` (D3
  Independent Review / Conditional Structural Grant) accepted the registered
  Fixed-q2 DEPTH Teacher-Reference Ablation:
  - registration `43156f21…`, treatment path `5948a3c9…`;
  - control `KL(P_parent ‖ C(S))`, treatment `KL(T_root ‖ C(S))`.

  The original student-confidence D3 stays cancelled and unexecuted.
- **Decision.**
  - **Science: GO** for the structural ablation, subject to two `$0`
    execution-integrity repairs.
  - **Funding scope.** `phase_d3` is added to
    `execution_package.funds_formal_sessions_of` as an additive amendment,
    recorded at top-level `_amendment_2026_10_17_d3_structural`. Nothing else
    moves: project cap $595, formal $256.6523, engineering $25.0741, package
    $281.7264, per session $30. No historical D1/D2 funding changes.
  - **Grant.** The STRUCTURAL rung gets a **$7.00** cumulative all-in envelope
    (`approvals/autoinit_d3_structural_grant.json`). It is not a spending
    target; every issuance must fit its freshly priced hard ceiling plus the
    teardown reserve.
- **The two repairs.**
  - **A: a fail-closed parent-reference comparability gate.** The treated
    DEPTH step's round-0 parent diagnostic must cover exactly q2's 36
    candidates, each finite, within `|d3 − q2| ≤ atol + rtol·|q2|`, with argmin
    26.
    - The tolerance was fixed before execution in
      `phase_d3/plans/d3_parent_reference_admission_v1.json` from existing GPU
      evidence. q2's own DEPTH repeated bit-identically (260 of 260). The
      root's DEPTH, D1 decision vs D2 diagnostic, moved by at most 4.95e-05
      abs and 4.43e-04 rel, giving `atol` 5e-05 and `rtol` 5e-04, rounded up.
      All 29 other round-0 tables in both journals are refused.
    - A failure is INADMISSIBLE, not a fourth outcome. The driver stops before
      WIDTH, the closeout re-derives off-pod, and the probes refuse.
    - Stated residual: D3's 595.91.07 driver has digest-level evidence only.
  - **B: a supplied root store is always checked.** With no `root_identity`
    declared, it must declare the spec's own root. There are negative tests,
    including the real suffix entry point.

  Both are execution validity. The treatment objective, the registration and
  the frozen D1/D2 records are unchanged.
- **Alternatives considered.**
  - An exact tolerance (0). Rejected: the cross-session evidence on the same
    quantity is nonzero, and a tolerance that cannot be relaxed after a FAIL
    must be fixed from GPU measurements beforehand
    (cf. 2026-10-14 Stage W).
  - Widening the tolerance for the driver change. Rejected: no measurement
    supports any particular widening.
- **Risks.** A driver effect beyond the tolerance would make the run
  inadmissible, costing one structural session and producing no conclusion.
  That direction is conservative.
- **Does not authorize.**
  - The three-probe session.
  - Screening seeds.
  - A Full Search.
  - The cancelled D3.
  - D1/D2 reruns.
  - A fresh confirmation.
  - Promotion.
  - Stage-0/2/4 data work, data generation or downloads.
  - A cap change.
- **Revisit when.** The structural session closes. On STRUCTURAL_CHANGE, stop
  at the separate probe funding boundary.

<!-- logs/budget/decisions.md lines 11872-11919 -->
## 2026-10-17 — D3 structural session: STRUCTURAL_CHANGE (admitted, re-derived off-pod); stopped at the probe funding boundary

- **Run.** `d3_structural_20261017_083554`, session commit `74dbf942`
  (executable `60c06c05`). Pod `7gth4ukh0lwxgf` was admitted on the first AU
  draw (`…@595.91.07`).
- **Timing.** Setup took 3.1 min. The driver ran 19.2 min:
  - the teacher reference store, then step 0;
  - step 0 (FFN) reproduced q2's pinned digest `292e36f1…`;
  - DEPTH took 1040 s, WIDTH 29 s, ATTENTION 8 s.
- **Comparability gate: ADMITTED.** Round 0's parent-reference diagnostic
  matched q2's recorded scores bit for bit at all 36 candidates (max |Δ| 0.0)
  on the 595.91.07 driver; the parent-reference argmin was 26. The stated
  driver residual did not materialize.
- **Structural result: STRUCTURAL_CHANGE.**
  - The pod's outcome was re-derived off-pod from the step records and agrees.
  - Teacher-referenced removal order: `[17, 18, 31, 10, 11, 32, 8, 16]`.
    q2's: `[26, 32, 18, 17, 11, 10, 30, 16]`.
  - The treatment keeps layers 26 and 30 and removes 8 and 31; q2 does the
    reverse. The other six removals are shared.
  - At the treatment's own states, the parent reference would have chosen a
    different layer in 7 of 8 rounds.
  - The final state's KL: teacher reference 1.9677, parent reference 0.5939
    (q2's own parent-greedy state: 0.5806). These are DEPTH-local numbers,
    not evidence of downstream quality.
- **Product: a new initialization.**
  - Artifact `4f3e3eb734f405db…`, weights `e61ca76a…`, shard `a2a67b25…`,
    arch `09147a5c…`; 596,049,920 parameters.
  - It was fetched and re-identified at all four identities before teardown.
  - It was uploaded to the relay
    (`stage1/phase_d3/d3_structural_20261017_083554/products/…`); the LFS
    oids match, and a restore into an independent directory re-identified at
    all four identities.
- **Money.**
  - All-in $0.5571: GPU $0.5488 for 30.2 min at $1.09/h, plus container disk
    $0.0083. The provider balance moved by $0.5528. The teardown is verified
    by the provider.
  - Structural envelope: $6.4429 of $7.00 remains. This is not a budget for
    anything else, and a valid completed result is not rerun.
  - Limits after: project $99.8923, formal $103.8699, package $107.0503,
    engineering $3.1804 (unchanged). The deriver books the session on the
    formal book via the 2026-10-17 scope amendment.
- **Decision.** Stop at the separate three-probe funding boundary, as granted.
  The probes are proposable, not authorized; the proposal record remains
  `phase_d3/plans/d3_grant_proposal.json`. The probes contract and launcher
  now build on this tree, because they name this product. That is `$0`
  readiness only.
- **Revisit when.** The maintainer decides on the three-probe rung.

<!-- logs/budget/decisions.md lines 11920-11975 -->
## 2026-10-17 — Maintainer: D3 structural PASS; three-probe rung granted ($12.00) after a $0 probes-closeout repair

- **Context.** The maintainer's independent review of `721e803c` accepted
  `d3_structural_20261017_083554`:
  - STRUCTURAL_CHANGE, admitted, complete and terminal; it is not to be rerun;
  - the D3 initialization is `4f3e3eb734f405db…`;
  - it is a structural difference, not behavioural or fluid-reasoning
    superiority.

  The review found one execution-readiness gap: no D3 probes closeout. D2's
  closeout is D2-specific in its CLI, record names and decision fields.
- **Decision.**
  - **Grant.** A cumulative all-in envelope of **$12.00** for the D3
    three-probe rung (`approvals/autoinit_d3_probes_grant.json`). It is
    executable only after the closeout repair is tested and committed.
  - **Scope.** One session at a time, and pre-science retries only inside
    the envelope. The structural grant's unspent $6.4429 does not transfer.
- **The repair (`phase_d3/closeout_d3_probes.py`).**
  - **Reuse.** D2's helpers are reused, given D3's layout: the evidence plan,
    the rescoring diagnostics and the money model. D2's own rungs are
    unchanged.
  - **Analysis.** The scientific reading is `analyze_d3_probes.analyze_run`:
    every unit is verified by D2's `verify_unit`, including the pinned
    re-score; it must be aligned with BOTH q2 and B, and the session's arm
    verification must cover the D3 initialization (added). Then the
    registered exploratory comparison. D2's verdict contract is not used.
  - **COMPLETE requires nine named proofs:**
    - the authorization (it must load, and name the run, the registration
      and the re-derived contract);
    - driver complete, contract bound, all probes scored;
    - units verified and paired;
    - the archive verified against its manifest;
    - a second durable relay copy, re-hashed (the `archive` action);
    - evidence secured, and teardown verified.
  - **Otherwise INCOMPLETE.** It names what is missing, books the money and
    states no result. A run outside `d3_probes_`, or one whose grant does not
    load, is refused.
  - **Profiles.** The profiles now report per set and per domain, with
    generation lengths for all three arms.
  - **Test evidence (not a measurement).** A fully simulated closeout files
    D2's three c4 confirmation units as a D3 run with a real
    `D3ProbesAuthorization` and the real pinned scorer. It reproduces D2's
    recorded deltas exactly (vs B −0.0106, vs q2 −0.0102, every seed delta).
  - **Negatives.** Each missing proof yields INCOMPLETE.
- **Records refreshed.** `d3_budget_v1.json` and `d3_grant_proposal.json` now
  derive their state from the funding scope, the grant files and the booked
  closeouts:
  - structural spent $0.5571;
  - probes $8.51 at hard plus reserve still to fund;
  - project $91.38 left after the probes at hard.

  The cancelled D3's reservation stays out.
- **Does not authorize.** D1/D2 reruns, a Full Search, extra seeds, a fresh
  confirmation, promotion, the cancelled D3, data work, Stage-0/2/4, or a cap
  change.

<!-- logs/budget/decisions.md lines 11976-12037 -->
## 2026-10-17 — D3 three probes: COMPLETE; vs q2 and vs B both INCONCLUSIVE (exploratory); stopped at the scientific review boundary

- **Run.** `d3_probes_20261017_110022`, session commit `c10ad811`
  (executable `8db0fff7`, contract `5297bf31`). Pod `6gqbeysqtywflq` was
  admitted on the first AU draw (`…@595.91.07`).
- **Probes.** Three of `e1_p1_kd_heavy@0.86M` (1023 steps each), all from
  the D3 initialization `4f3e3eb7…`, at seeds 396880939, 766527341 and
  1004399678, on `d1_confirmation` (950 prompts, 850 scorable).
  - Every unit was generated, scored, secured off-pod and release-acked.
  - The preserved trained copies were pruned once their probes were scored
    (P8.4).
  - The pod was deleted after 273.3 min; the provider confirms it gone.
- **Closeout: COMPLETE** (`closeout_d3_probes.py`), with all nine proofs.
  - Each unit was re-scored by the pinned scorer, which reproduced every row
    and figure. The training identity is the protocol's.
  - Each unit is aligned id-for-id with q2's and B's imported units at its
    seed.
  - The session archive verifies against its 97-file manifest. The second
    relay copy matched (`c58b2d70…`).
- **Exploratory comparison.** The registered rule: correct_overall over the
  850 scorable prompts, a two-sided 95% stratified prompt-cluster bootstrap,
  and seed signs.

  | Comparison | Δ | 95% interval | per seed (396…, 766…, 1004…) | label |
  |---|---|---|---|---|
  | D3 − q2 (primary) | −0.0067 | [−0.0157, +0.0024] | −0.0059, −0.0165, +0.0024 | INCONCLUSIVE |
  | D3 − B (anchor) | −0.0071 | [−0.0161, +0.0020] | −0.0129, −0.0059, −0.0024 | INCONCLUSIVE |

  - **Mean correct_overall.** D3 0.0333, q2 0.0400, B 0.0404.
  - **Usable (descriptive).** Against q2, +0.0018 [−0.020, +0.024]. Against
    B, +0.0968 [+0.074, +0.120]. D3's usable rate is 0.691; q2's is 0.689,
    B's 0.594.
  - **correct_given_usable.** D3 0.0465, q2 0.0553, B 0.0627.
  - **Per domain** (correct, then usable, D3 / q2 / B):
    - reasoning_math: 0.011/0.012/0.011, then 0.71/0.71/0.59;
    - rag_multihop: 0.074/0.090/0.093, then 0.81/0.88/0.82;
    - general: 0.009/0.016/0.009;
    - tool: 0.013/0.010/0.017, with usable 0.64/0.46/0.63;
    - code: unscorable; usable 0.50/0.44/0.19.
  - **Mean generation length.** 633 / 568 / 640 tokens. No arm hit the
    context limit.
- **Reading.** Neither label is an improvement. The point estimates are
  slightly negative against both comparators, but both intervals contain zero
  and the effect sizes are under one percentage point.
  - Against B, all three seed deltas are negative; against q2, two of three.
  - Usable rollout matches q2 and exceeds B, as q2 does.
  - On this mixed-domain battery, choosing DEPTH by the teacher reference
    does not separate from the parent reference.
  - Nothing here measures fluid reasoning (P10.2). No claim follows about
    rule induction, composition or interactive reasoning.
  - As registered, both references are carried to a future capability-aligned
    evaluation.
- **Money.**
  - All-in $5.0395: GPU $4.9646 + disk $0.0749. The provider balance moved
    $4.9883.
  - Probes envelope: $6.9605 of $12.00 left. D3 total: $5.5966.
  - Limits after: project $94.8528, formal $98.8304, package $102.0108,
    engineering $3.1804 (unchanged).
- **Stop.** At the scientific review boundary. The following are not
  authorized: more seeds, a fresh confirmation, promotion, D1/D2 reruns,
  a Full Search, or a cap change.

