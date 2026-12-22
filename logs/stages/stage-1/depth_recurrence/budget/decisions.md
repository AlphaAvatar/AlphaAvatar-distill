# depth_recurrence: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 17536-17584 -->
## 2026-11-28 (UTC) — DMR1 variant 2 revised: both initializations x seed 20260726, prepared at $0 for review

- Context: V1 (depth_merge) seed 20260726 read below SOB1's same-seed depth_only (thinking −3.86 pp [−6.79, −0.87]),
  and the maintainer stopped V1 during seed 2 (entry above). The maintainer's brief of 2026-11-28 asks whether the
  merge's single-execution deficit persists under recurrent execution. That needs both initializations under
  recurrence, not the one a C1 two-seed rule would have selected.
- Decision (design `configs/stages/stage-6/depth_recurrence/design.json`, revised; the old rule, arms and
  comparisons are kept under `superseded_2026_11_28`; DMR1_REVIEW.md section 0R):
  - **conditions:** two, each with a fixed base and one seed (20260726):
    - V2-D (`depth_loop_kept`, over SOB1's depth init);
    - V2-M (`depth_loop_merged`, over V1's verified alpha-merged init);
    - both from their training-pre initialization;
  - **only the initialization differs:** the schedule (16 blocks, 36 calls), data, packing, steps, optimizer, loss
    and protocol are SOB1's depth recipe in both; no hidden-state term, no residual scaling, no arm-specific
    learning rate;
  - **analysis:** R1 = V2-D − D, R2 = V2-M − M, R3 = V2-M − V2-D and R4 = (V2-M − V2-D) − (M − D), each with an
    item-paired group-bootstrap interval; descriptive, single seed, no test. The controls' sealed same-seed sets are
    reused;
  - **engine validation:** an explicit first stage of V2-D's session (`engine_check.py`), budgeted; a FAIL trains
    nothing;
  - **diagnostics:** an eval-only state probe per logical layer (core `hidden_state.StateProbe`), declared, never a
    loss;
  - **variant 3:** not started;
  - **C1:** not completed and not forged; V1's seed 2 is not resumed for it.
- Money (`logs/stages/stage-6/depth_recurrence/plans/proposal_dmr1_loop_train.json`, proposed):
  - expected $60.39 for the two sessions;
  - hard caps $113.25, plus $2.00 of reserves;
  - the project cap leaves $46.99 now, so the proposal needs a cap raise (about $68.3 for both sessions at their
    caps, about $11.2 for V2-D alone);
  - V1's grants do not carry over.
- Storage (`plans/storage_plan.json`, live 10:25Z): the relay accepts 27.22 GiB, but the two sessions need 28.09 GiB
  with one save-point copy, or 47.58 GiB with the registered two. Proposed:
  - a single copy (implemented: TPI1 `savepoint_copies`, SOB1 `rotation_need`);
  - removal of the relay copies of SOB1's residual_width and ffn_attention inits (7.50 GiB; their dev-box copies are
    verified);
  - result: 6.64 GiB of margin. Nothing was deleted or bought.
- Alternatives considered:
  - the registered two-copy rotation: does not fit even after the removal, unless V1's seed-2 save point goes, and
    the maintainer keeps it;
  - save points only on the pod: no relay room needed, but a pod loss would cost a whole unit;
  - a GPU validation session separate from training: a second pod setup for the same check, and P8.3 asks for none.
- Risks:
  - the step time (1.8x) and the memory (1.85 GiB margin on the L40S) are not measured until the first steps;
  - the vLLM half of the engine check has never run;
  - one seed is limited evidence;
  - the single save-point copy leaves a window of a few minutes per save point with no durable save point.
- Revisit when: the maintainer reviews section 0R (budget, project cap, storage), and again after V2-D and V2-M are
  evaluated.

<!-- logs/budget/decisions.md lines 17620-17655 -->
## 2026-11-28 (UTC) — DMR1 V2 pre-launch fixes after the maintainer's review of 1e42b144 ($0)

- Context: the maintainer approved V2's design and the Stage 1 / Stage 3 classification, and refused four things
  before any launch:
  - the single-copy save-point rotation (no durable copy during each copy, up to 2.86 h);
  - an engine-check reuse that trusted a PASS string;
  - unbound D / M controls;
  - an imprecise statement of V1 seed 2's resumable progress.

  The maintainer also asked for storage and money to be recomputed from one ledger reading.
- Decision (DMR1_REVIEW.md section 0U):
  - **Rotation.** The single-copy rotation is removed; the registered two-copy rotation is the only one. Takeover
    from a durable save point is proven through `train_driver.main --resume` at four cut points (upload,
    verification, unfinished handoff, refused removal);
  - **Engine record.** It is bound to the schedule, the control, the inputs and pack, the gate, the implementation
    (docstring-free ast digests) and the environment, but not to the weights. It is reused only after re-deriving
    the binding, the completeness and the verdict. V2-M reuses V2-D's adopted record and trains only if it stands
    for V2-M's plan, checked on the dev box (pinned in the artifact, a launch gate) and on the pod. An empty or
    partial result is FAIL;
  - **Controls.** D and M are bound to their registered completion records and final weights (`5635c33e…`,
    `ed0ee3e1…`), on the default and on explicit paths;
  - **V1 seed 2.** Stopped at 6,590; durable save point 5,520; a resume recomputes 1,070 steps;
  - **Storage.** Each V2 session needs 39.99 GiB, and the relay accepts 27.22 GiB: V2-D is short 12.77 GiB, V2-M
    20.36 GiB. Nothing authorized closes the gap, and nothing was deleted or bought. The options (free V1 seed 2's
    save point plus the two SOB1 duplicates; buy storage; a second backend) are the maintainer's;
  - **Money** (11:58:20Z): the caps with reserves are $115.25, against a project-cap remainder of $46.41 (a raise of
    $68.84) and a balance of $95.35 (a $19.90 top-up for both sessions at their caps). Nothing is approved.
- Alternatives considered: keeping a single copy with a smaller window (refused by the review: any window without a
  durable copy breaks cross-attempt reuse); running the engine check again in V2-M's session (needless: the same
  execution path, re-checked by its record's binding).
- Risks:
  - the storage gap blocks both sessions until a decision;
  - the vLLM half of the engine check still has not executed;
  - the L40S memory margin is still unmeasured.
- Revisit when: the maintainer decides storage, money and the grant.

<!-- logs/budget/decisions.md lines 17656-17678 -->
## 2026-11-28 (UTC) — Storage option (a) executed; the launch gate's margin and the engine record's provenance fixed

- Context: the maintainer's brief after the review of 277586ba:
  - resuming V1 seed 2 is abandoned;
  - storage option (a) is approved: retire seed 2's step-5,520 save point, and the HF copies of SOB1's
    residual_width and ffn_attention initializations, after re-verifying their dev-box copies;
  - two fixes are owed: the launch gate omitted the registered 1 GiB margin, and the engine record lacked its
    provenance and the pack's content identity.
- Decision:
  - **The three retirements.** Executed with tombstones first (`retire_dmr1_storage_option_a.py`; record
    `logs/maintenance/storage/dmr1_storage_option_a_20261128.json`). 27.00 GiB was freed; the relay went from 27.22 to
    54.22 GiB free. The init copies' `mapping/` files stay, as they have no dev-box copy;
  - **The margin.** `session.training_relay_need` is the one computation for the launch gate and the storage plan:
    peak + the registered margin, first run and takeover alike. 39.50 GiB of headroom now refuses a 39.99 GiB first
    run. V2-D's margin is 14.23 GiB; V2-M's, after V2-D's final, 6.64 GiB;
  - **The engine record.** It carries its `source` (the registered V2-D's arm, unit, init record, execution and
    weights), checked on adopt, takeover and reuse. The pack is bound by content hashes. `prompts_sha256` is verified
    by rebuilding the prompts from the re-hashed pack. D → M reuse stays valid without equal weights.
- Alternatives considered: buying storage (not needed after (a)).
- Risks: V1 seed 2 can no longer be resumed (accepted by the maintainer). The money is unchanged and still needs
  approval: $115.25 at the caps with reserves, a $68.84 project-cap raise and a $19.90 top-up.
- Revisit when: the maintainer reviews money, the grant and the paid start.

<!-- logs/budget/decisions.md lines 17770-17827 -->
## 2026-11-29 (UTC) — v1-new's closeout finished; V2 re-prepared at $0 with a new V2-M over v1-new's blocks; READY_FOR_REVIEW

- Context: the maintainer's brief after reviewing v1-new's result and an independent audit of `7898158f`:
  - v1-new's science is complete and kept: no second seed, no parameter-matched control;
  - prepare V2-D and a new V2-M, one seed each, V2-M executing v1-new's independently merged run layers;
  - close v1-new's two finished kinds in code;
  - fix the partial-posting under-count in the shared budget code;
  - correct two report wordings;
  - recompute money, storage and artifact dependencies;
  - no V2 run, no V2 grant, no cap raise, no top-up, no merge into `main`.
- Decision / what was done (review report `docs/stages/stage-1/reasoning_inheritance/DMR1_REVIEW.md` section 0Y):
  - **Kind closures.** `kinds.<kind>.closed` in each grant, remainder void:
    - v1-new: `dmr1_split_build` $0.6693 of $4.30 (void $3.6307); `dmr1_split_train` $16.4247 of $35.94 (void
      $19.5153);
    - V1, per the maintainer's statement that its grants are closed: `dmr1_merge_build` $1.6091 of $5.43;
      `dmr1_merge_train` $26.7722 of $64.46 (void $37.6878).
    - The real issue and launch refuse all four at $0 and write nothing; the study, V2's kind, closeout, retain and
      the records stay open. Nothing moves to V2.
  - **Partial posting.** `mixed_governance.posted_by_pod` / `still_owed`: inside the posting window a pod counts at
    max(posted, recorded). The same rule applies in the shared position, the campaign subruns (one pod owed once) and
    H1-PA's position. 8 regression cases, including the next issue refused through `SE.issue`.
  - **The new V2-M** (`depth_loop_split`): v1-new's 18 blocks, each once per teacher layer of its span, on 36 logical
    layers, from v1-new's untrained init (`1d556a8d…`); control v1-new (`2ffba057…`). The 16-block V2-M
    (`depth_loop_merged`) is superseded: kept as a record by sha256, no arm, never run.
  - **V2-D** unchanged in substance: SOB1's 16 kept blocks from D's init; control D.
  - **Schedules from the real mappings.** V2-D calls teacher layer 13 six times and 25 five times; V2-M calls 13 once,
    then M(14-18) five times, and 25 once, then M(26-29) four times. Per base: `schedules.KEPT` / `schedules.SPLIT`
    and their recurrent configs.
  - **Engine validation** in each session, against a stock control of the base's depth. Reuse is derived, and allowed
    only for an identical schedule and control, so neither arm reuses this round.
  - **Execution settings.** Both arms run under v1-new's measured memory remedy from the first step
    (`configs/stages/stage-1/depth_recurrence/execution.json`), bound in each plan and authorization, never in a
    config hash.
  - **Comparisons.** R1 = V2-D − D, R2 = V2-M − v1-new, R3 = V2-M − V2-D, R4 = (V2-M − v1-new) − (V2-D − D);
    descriptive, one seed; R3 and R4 compare whole schemes.
  - **Money** (v1-new's measured basis): V2-D expected $28.35, cap $56.56; V2-M expected $28.37, cap $57.14; $115.70
    at the caps with reserves against a $29.32 project remainder (raise $86.38) and a $78.26 balance (top-up $37.44).
  - **Storage.** No order fits both sessions as the relay stands (41.72 GiB accepted; V2-D needs 39.99 GiB, V2-M
    44.51). V1's init (3.73 GiB, its only copy) meets AGENTS.md 2.5 and is marked eligible, not retired: an only copy
    and nothing launches. Every fitting plan also frees one maintainer-decided object after the first session.
    v1-new's init (V2-M's base), D's init, v1-new's final with its evidence, and V1's final are kept.
  - **Wording.** 0X.4's memory headroom is reported as allocated / reserved / device free (0.257 GiB minimum). 158.9M
    is labelled packed token positions executed; the data is 11,862,564 unique supervised tokens before packing.
- Alternatives considered:
  - letting V2-M reuse V2-D's engine record: refused, the schedules differ;
  - putting V2's execution settings in `depth_merge/execution.json`: refused, it would move the sha256 v1-new's
    committed plan binds;
  - retiring V1's init now: deferred to the storage decision;
  - a parameter-matched arm or V1's loop as a third condition: excluded by the maintainer.
- Expected upside: two recurrent conditions, each against its own same-parameter single-execution control.
- Risks:
  - **V2-M memory:** about 42.8 GiB allocated against a 43.8 GiB pool, a HIGH out-of-memory risk, measured in the
    first steps.
  - **Not measured:** the recurrent step time.
  - **Not parameter-matched:** the two schemes are not, so R3 and R4 are whole-scheme comparisons.
  - **Storage:** needs a maintainer decision.
- Revisit when: the maintainer reviews the design, the grant, the project cap and balance, and the storage choice.

<!-- logs/budget/decisions.md lines 17828-17874 -->
## 2026-11-29 (UTC) — V2-D authorized alone; project cap $1,189.30; V1's two weights retired; two pre-run fixes

- Context: the maintainer's approval of `11165a9c`:
  - run V2-D (`depth_loop_kept`) only, one seed, to a complete closeout; the new V2-M stays planned and is not
    started;
  - raise the project cap from $1,161.06 to $1,189.30;
  - grant `dmr1_loop_train` for V2-D alone: $56.56 cumulative over every attempt, plus a $1.00 teardown reserve;
    no top-up;
  - retire V1's untrained merged init (`99f63821…`) and V1 seed 20260726's final (`ed0ee3e1…`), only copies included,
    lifting the final's earlier retention;
  - load the engine check at the formal evaluation's context;
  - correct the reserve wording.
- Decision / what was done:
  - **Grant** (`launch.py grant --kind dmr1_loop_train --arms depth_loop_kept --project-cap-usd 1189.30`).
    `SE.write_grant(arms=...)` keeps only V2-D's terms: ceiling = per-session cap = $56.56. The two-arm proposal's
    totals stay under `proposal_totals`, and the proposal itself is unchanged as the later plan. The grant binds
    V2-D's plan, plan sha256, init record sha256 and unit order (`bound`). `session.grant_scope_problems` refuses
    another arm or a moved plan in budget, issue and launch. The newest grant states $1,189.30, which
    `derive_budget.latest_project_cap` reads.
  - **Retirement.** `retire_eligible_checkpoints.py` gained a relay-only path for an only copy, allowed only on a
    maintainer decision quoted in the row. It still checks identity (the LFS `file_oid` against the registry's
    sha256), surviving evidence (every listed record present), references (each code or config mention classified as
    identity-only) and declared launchers.
    - The tombstone is written first; then permanent LFS deletion, and absence verified.
    - V1's init (4,007,724,000 B) and V1's final (8,015,427,400 B) are gone: tombstones `DMR1-M_99f638218762ee3d` and
      `DMR1-M_ed0ee3e1841e5982`, registry rows retired.
    - The relay's listed LFS usage fell 45.854 → 34.657 GiB; its headroom rose 41.72 → 52.92 GiB once the quota
      caught up.
    - V1 seed 1's evaluation and training records were committed first
      (`runs/dmr1_merge_train_20261127_201532/evidence/depth_merge-s20260726`); its raw generations stay on the dev
      box. Its statistics, records and hashes stay.
  - **Engine context.** `engine_check.engine_context`: the plan's `evaluation_protocol.context.tokens` through the
    runners' `uncapped_eval.resolve_context` gives 8,192. The vLLM probes load at it, record the length the engine
    reports, and the record binds it (`binding.engine_context`). The inputs stay 4 × (384 + 64) tokens.
  - **Reserve wording** (proposal `money_rules`): every attempt is bounded by the ceiling alone; the reserve sits
    outside it, the project remainder and the balance each cover cap + reserve, and nothing is deducted twice. The
    code already did this.
- Alternatives considered:
  - a grant of both arms with V2-M unfunded: refused, a grant must not cover an arm the maintainer did not authorize;
  - keeping V1's final: the maintainer lifted its retention, and its sealed sets are what comparisons read.
- Risks:
  - **Not reversible.** V1's init and final are not byte-reconstructible.
  - **Reserve margin.** At the live position (committed $1,131.749: the records of five recent DMR1 pods sit $0.0121
    above their bills, inside the posting window) the $1,189.30 cap leaves $57.551, $0.009 short of $56.56 + $1.00.
    V2-D's artifact is therefore issued at $56.55, its cumulative ceiling staying $56.56.
- Revisit when: V2-D closes out; then the new V2-M's grant and a top-up are the maintainer's.

<!-- logs/budget/decisions.md lines 17875-17914 -->
## 2026-11-30 (UTC) — DMR1 V2-D complete; its grant closed for its arm, remainder void; the new V2-M not executed

- Context: the maintainer's 2026-11-29 brief:
  - run V2-D (`depth_loop_kept`) alone to its terminal state: trained, final durable, both modes evaluated, the
    comparison with D, billing reconciled, resources gone, records pushed;
  - then void the grant's unused remainder, moving none of it to V2-M, while keeping V2-M possible later.
- What happened:
  - Three attempts:
    - `dmr1_loop_train_20261129_130930`, $0.269: engine check FAIL against a mis-specified control;
    - `dmr1_loop_train_20261129_133701`, $0.7012: engine PASS, then admission could not read the recurrent config;
    - `dmr1_loop_train_20261129_142639`, $26.9245: COMPLETE.
  - The first two failed before training (DMR1_REVIEW.md 0Z.2). Each was repaired inside the grant (P12.1), and no
    measurement was retried.
  - Attempt 3:
    - 9,701/9,701 steps at 8.32 s/step;
    - peak 39.48 GiB allocated;
    - final `b5d60710…` verified on the relay;
    - both modes evaluated under D's protocol hashes;
    - pod deleted 14:42:53Z, the provider confirming it gone.
  - R1 = V2-D − D, descriptive at one seed:
    - thinking +1.93 pp [−1.39, +5.18];
    - non-thinking +1.05 pp [−1.76, +3.89];
    - `results/recurrence_seed20260726.json`.
- Decision / what was done:
  - **The grant is closed for its arm.** `dmr1_dmr1_loop_train_grant.json :: arms_closed.depth_loop_kept`:
    $27.8947 spent of $56.56, $28.6653 VOID, transferred to nothing.
  - `session.grant_scope_problems` now refuses an arm a grant closed. Issue and budget refuse V2-D at $0 and write
    nothing.
  - The kind stays open: a later grant may fund `depth_loop_split` through `arms_granted`.
  - **Billing.** REST v2 snapshot `logs/budget/provider/runpod_billing_v2_2026-11-30T1536Z.json`: the three pods billed $27.7838 against $27.8947 recorded, attempt 3's last day row still filling; balance $50.37 unchanged since 14:50Z, spend $0/h, no pod, no volume. Committed $1,159.64 of $1,189.30 ($29.66 left).
  - **Storage.** V2-D's final is kept (KEEP rule). The storage plan is V2-M-only (`v2m_after_v2d`): V2-M needs
    44.51 GiB against 45.28 GiB of headroom.
- Alternatives considered:
  - closing the whole kind: it would also close V2-M's route, which the brief keeps open;
  - leaving the remainder open: the brief voids it.
- Risks:
  - V2-M's estimated memory (42.79 GiB of a 43.82 GiB pool) stays a HIGH out-of-memory risk.
  - The storage margin before V2-M is 0.78 GiB.
- Revisit when: the maintainer decides on V2-M (a grant, a cap raise and a top-up: DMR1_REVIEW.md 0Z.9).

<!-- logs/budget/decisions.md lines 17915-17959 -->
## 2026-11-30 (UTC) — DMR1 V2-M granted ($49.00 over every attempt + $1.00 reserve; project cap $1,210.00) as its arm's own grant

- Context: the maintainer's 2026-11-30 decision after reviewing V2-D (`f1004b4a`):
  - run the new V2-M (`depth_loop_split`, v1-new's untrained init `1d556a8d…`, 18 blocks, 36 logical layers, seed
    20260726, the full 9,701 steps, both modes) to its terminal state;
  - $49.00 cumulative for every attempt, $1.00 teardown reserve outside it;
  - project cap $1,189.30 → $1,210.00; no top-up.
  - The decision adds two conditions:
    - re-derive V2-M's time limit from V2-D's measurement with the existing pricing code;
    - give V2-M a NEW $49 without deducting V2-D's spend and without restoring V2-D's void remainder.
- Decision / what was done:
  - **An arm's own grant in the kind's existing file.**
    - `study_engineering.write_arm_grant` writes it under `dmr1_dmr1_loop_train_grant.json :: arm_grants.depth_loop_split`.
    - The file's top level is byte-for-byte V2-D's grant, its `arms_closed` and void $28.6653: only the new key was added.
    - `SE.grant(..., arm=)` reads the arm's block. `envelope` counts only runs whose artifact names that arm.
    - `issue` and the launch gate pass the artifact's arm.
    - `derive_budget.latest_project_cap` reads the arm's block, so the raised cap of $1,210.00 is in force.
    - V2-D is still refused, as closed and void.
  - **V2-M re-priced** (`proposal_dmr1_loop_train_depth_loop_split.json`):
    - Basis: V2-D's measured 8.343 s/step (80,931 s for 9,701 steps, save points included), evaluation 1.49 h, and
      relay copies at 146–558 MB/s.
    - Bounds use SOB1's bound/measured ratios.
    - Driver bound 38.51 h (was 47.29). Training stops at 33.7 h, or earlier if the session deadline less a
      floor-rate copy of one save point and the final comes first.
    - Cap $46.72 per session, expected $27.54. The grant's ceiling is the decision's $49.00, so a retry's cap is at
      most what $49.00 leaves.
    - The 2026-11-29 two-arm proposal stays as V2-D's grant bound it.
  - **Live checks at $0** (18:4xZ):
    - `budget` V2-M: fundable. Envelope $49.00 with $0 spent; committed $1,159.64; remainder $50.36; balance $50.37.
    - `budget` / `issue` V2-D: refused, closed and void.
    - A dry-run `issue` of V2-M at $46.72 passes. At $46.73 it is refused.
    - Regression `test_a_later_grant_of_v2m_funds_v2m_alone_inside_its_own_cumulative_ceiling`: V2-D's runs are
      not counted against V2-M; V2-M's attempts accumulate; a cap past what $49 leaves is refused; a second grant
      for the same arm and a grant for a closed arm are refused.
  - **Storage, live:** relay headroom 45.28 GiB against V2-M's 44.51 GiB (0.78 GiB margin); dev box 3.44 GiB free.
- Alternatives considered:
  - overwriting the grant with a $49 ceiling: V2-D's $27.8947 would be deducted from V2-M's money, and V2-D's
    record would be lost;
  - a second grant file per arm: every kind-keyed reader would need the arm to find its file.
- Risks:
  - Memory is estimated at 42.49 GiB allocated (V2-D measured 39.48 + 3.01 resident) of a 43.82 GiB pool: HIGH.
    The answer is the design's `on_oom` (a smaller `loss.kd_chunk`); a card change needs the maintainer.
  - Cash margin: the cap plus the reserve is $47.72 against a $50.37 balance.
- Revisit when: V2-M closes out; its arm's grant is then closed and the remainder voided.

<!-- logs/budget/decisions.md lines 17960-17989 -->
## 2026-11-30 (UTC) — DMR1 V2-M attempt 1 ran out of memory at step 257; the registered on_oom step (loss.kd_chunk 512 → 256) adopted

- Context: `dmr1_loop_train_20261130_185329` (pod `zk83m33vi2bhmy`, US-TX-4, $1.09/h):
  - setup in 6 min; engine check PASS at 8,192 (the unrolled control, 8.04 GB, built outside the evidence and removed);
  - training from 19:07Z at 8.4 s/step;
  - memory probe peak 42.864 GiB allocated / 43.836 GiB reserved, 0.199 GiB of the device free (step 2);
  - step 257: `torch.OutOfMemoryError` in `forward_loss`, in a student block's MLP: 152 MiB requested with 136 MiB
    free (42.56 GiB allocated, 0.78 GiB reserved but unallocated).
  - Before the first save point (step 1,104), so nothing durable to resume. Pod deleted 19:48:11Z, provider
    confirms gone. $0.9806, counted in V2-M's envelope ($48.0194 left of $49.00).
- Decision / what was done (AGENTS.md P12.1; the maintainer's 2026-11-30 brief: on a real OOM, first the
  registered protocol-preserving memory measure):
  - The design's `training.memory.on_oom` next step for the forward / KD phase: `loss.kd_chunk` 512 → 256. It is
    the same CE and Top-K + tail KD sums over the same rows, in smaller blocks; the peak scratch memory and the
    largest blocks halve.
  - The step lives in V2-M's own `configs/stages/stage-1/depth_recurrence/execution_depth_loop_split.json`. It
    inherits `execution.json`'s environment and the 2026-11-29 adoption. `execution.json` is unchanged because
    V2-D's completed plan binds it.
  - `plan.py` writes the entry's `loss` into the unit's config and allows only `kd_chunk`. V2-M's plan is now
    `63cabbcd…`. The arm grant is amended for it: `bound.depth_loop_split.plan_sha256`, everything else and the
    study identity unchanged.
  - Attempt 2 trains the same unit and seed from the same init `1d556a8d…`. It is one replacement endpoint, not
    a second measurement.
- Alternatives considered: an 80 GB card (the maintainer's decision, and only after the registered step fails on a
  measured OOM); a shorter sequence or another batch size (forbidden by the protocol).
- Risks: the OOM was raised during the student forward, whose own peak a smaller KD chunk does not lower; what it
  removes is the KD stage's ~0.5 GiB of scratch memory and the large blocks that leave fragments. If attempt 2
  runs out of memory again, the run stops with the measurements and a card-change proposal for the maintainer.
- Revisit when: attempt 2's memory probe and first save point.

<!-- logs/budget/decisions.md lines 18017-18048 -->
## 2026-12-01 (UTC) — DMR1 V2-M attempt 2 ran out of memory at step 7,486; gradient host offload (same numbers) and a resume from save point 6,624

- Context: `dmr1_loop_train_20261130_195548` (pod `jzh2jywf5s1jg1`, US-NC-1, $1.09/h, $20.2887 all-in):
  - engine check PASS, then 7,485 optimizer steps at 8.49 s/step (median) under every registered on_oom step: expandable segments, AdamW foreach=False, loss.kd_chunk 256;
  - save points 1,104 … 6,624 uploaded, verified and handed off (two-copy rotation; 6,624 is the live one);
  - step 7,486: `torch.OutOfMemoryError` in the second micro-batch's forward (a student block's MLP, 152 MiB requested, 155.94 MiB free; 42.57 GiB allocated, 0.75 GiB reserved but unallocated);
  - the memory outside PyTorch's caching allocator had grown from 0.516 GiB (steps 1–4) to 0.94 GiB, which used up the 0.335 GiB margin the probe measured at step 2;
  - pod deleted, provider confirms gone. V2-M so far: $0.9806 + $20.2887 = $21.2693 of $49.00.
- Where the peak is: the second micro-batch's forward. It holds the base (fp32 parameters 8.23 GiB, AdamW moments 13.5 GiB, bf16 teacher 7.5 GiB), the first micro-batch's gradients (6.77 GiB), and the forward's checkpointed inputs plus autocast weight copies (about 6.4 GiB). Step 1's probe shows the same 6.8 GiB step from micro-batch 1's forward to micro-batch 2's.
- Decision: the gradients' host offload between micro-batches (`AADISTILL_GRAD_HOST_OFFLOAD=1`, `aadistill.training.train.GradHostOffload`), then attempt 3 resumes save point 6,624.
  - What it does: the first micro-batch's gradients wait in pinned host memory during the second micro-batch's forward and backward, and are then added back.
  - Numerics: the result is `g_2 + g_1` where in-place accumulation gives `g_1 + g_2`. That is one commutative IEEE-754 addition, so the update rule and the training protocol are unchanged. Bitwise equality was checked on CPU only, for a small recurrent student under Top-K KD, bf16 autocast and gradient checkpointing over 6 steps (`tests/training/test_train.py :: test_the_gradient_host_offload_changes_no_number`; a mutation that drops the add-back fails it). [Scope corrected 2026-12-02: this line first said the gradients, clip, update and losses were "identical bit for bit" without that limit; no GPU comparison exists, and the resumed GPU run did not match attempt 2 bit for bit. See the 2026-12-02 V2-M closeout entry.]
  - Cost: one device-to-host and one host-to-device copy of 6.77 GiB per step (about 0.6 s expected).
  - Identity: the setting is execution only, outside the unit config and its hash (3c1c39f7…), so the trainer accepts the save point. Attempt 2's steps 6,625–7,485 are retrained from it, not kept.
  - Where it is recorded: V2-M's own execution file `configs/stages/stage-1/depth_recurrence/execution_depth_loop_split.json`, V2-M's plan (`7495d7b9…`), and the arm grant's bound plan sha (amendment).
- Why this is not a card change: the brief of 2026-11-30 says 「实际 OOM 时先使用已登记、保持实验协议的显存措施；如果仍无法运行，再报告实测依据和换卡方案」.
  - The registered steps were exhausted.
  - This measure keeps the protocol and every number, and changes neither the card, the budget nor the recipe. It is an engineering repair inside the authorization (P12.1).
  - The brief also requires a new attempt to reuse the saved checkpoint: 「同一实验的新 attempt 必须复用已经有效保存的 checkpoint」.
  - If attempt 3 still runs out of memory, it stops and the measured evidence and a card plan go to the maintainer.
- Alternatives considered:
  - autocast `cache_enabled=False`: about 3.4 GiB saved, but recurrent blocks would sum their per-execution bf16 weight gradients in fp32 instead of bf16, which is a numerics change mid-run;
  - optimizer-state CPU offload: larger saving, larger code change, not bitwise;
  - a smaller `loss.kd_chunk`: it is in the config hash, so the save point could not be resumed;
  - an 80 GB card: needs the maintainer.
- Attempt 3 money: hard cap $27.73 (the envelope leaves $27.7307; cap + $1.00 reserve ≤ the $29.0884 the project cap leaves and the $29.11 balance); expected about $11.5.
- Risks:
  - host RAM for 8 GiB of pinned memory (pinned allocations round up to a power of two);
  - the copy time;
  - the save point restore at the relay's floor rate (up to 2.5 h, inside the cap).
- Revisit when: attempt 3's memory probe (its first four steps after the resume) reads the new peak.

<!-- logs/budget/decisions.md lines 18049-18080 -->
## 2026-12-02 (UTC) — DMR1 V2-M complete (attempt 3 resumed save point 6,624); R1-R4 computed; its arm's grant closed, remainder void

- Context: `dmr1_loop_train_20261201_143710` (pod `e9060h6gt10fim`, US-TX-4, $1.09/h, 563.6 min, $10.4315 all-in):
  - resumed attempt 2's verified save point 6,624 (model, AdamW state, scheduler, RNG, data position), config hash
    and resume identity checked; engine PASS carried from attempt 2 (M's own, not D's);
  - gradient host offload on: probe 37.77 GiB allocated / 5.47 GiB free; after the step-7,272 validation 40.26 / 40.83
    GiB to the end; no out-of-memory error; steps 6,625-9,701 at 8.80 s (logged), save points 7,728 and 8,832 rotated;
  - final `2cfa7bed…` (8,822,876,448 B) uploaded, re-downloaded, re-hashed and kept on the relay; both modes complete
    and bound to it (thinking 70.0 min, non-thinking 13.4 min); session COMPLETE; pod deleted, provider confirms gone.
- Result (static fluid formal core, 570 items / 558 groups, percentile 95% group-bootstrap, one seed, descriptive;
  thinking / non-thinking): V2-M 16.14% / 17.37%.
  - R1 = V2-D − D +1.93 [−1.39, +5.18] / +1.05 [−1.76, +3.89] pp (unchanged);
  - R2 = V2-M − v1-new +0.35 [−2.48, +3.18] / +0.53 [−2.46, +3.53];
  - R3 = V2-M − V2-D −1.93 [−5.10, +1.22] / −1.23 [−4.29, +1.76];
  - R4 = (V2-M − v1-new) − (V2-D − D) −1.58 [−6.15, +3.01] / −0.53 [−4.52, +3.50]. Every interval covers 0.
  - `logs/stages/stage-1/depth_recurrence/results/recurrence_seed20260726.json`; DMR1_REVIEW.md section 0M.
- Decision / what was done (the maintainer's 2026-11-30 brief: 「完成后关闭本轮 M 授权并作废余款，不自动启动 V3、第二个种子或其他实验」):
  - `arms_closed.depth_loop_split` in `logs/budget/approvals/dmr1_dmr1_loop_train_grant.json`: spent $31.7008
    ($0.9806 + $20.2887 + $10.4315) of $49.00; $17.2992 VOID, transferred to nothing. `budget` / `issue` refuse it.
  - Billing (`logs/budget/provider/runpod_billing_v2_2026-12-02T0016Z.json`): attempts 1-2 billed in full; attempt
    3 $9.4726 posted of $10.4315 (the last rows still posting); balance $18.67, spend $0/h, no pod, no volume.
    Committed $1,191.34 of the $1,210.00 cap ($18.66 left).
  - Storage: V2-M's final classified KEEP (`storage.INVENTORY_RULES`); relay 50.68 GiB used, 36.89 GiB headroom.
  - A shared accounting defect found and fixed: the grant file's top level (V2-D) counted V2-M's runs in its envelope
    (`study_engineering.envelope` filtered by arm only for an arm's own grant); now it leaves out arms with a grant
    of their own. Nothing was funded or refused wrongly (both arms closed); regression added.
  - Nothing else is started: no V3, no second seed, no other experiment.
- Alternatives considered: none for the closure (the brief fixes it).
- Risks: one seed; eval-set-1 is development-exposed; compute is not matched (36 layer applications per token against
  v1-new's 18 and D's 16); the offload is an engineering measure outside the registered `on_oom` list.
- Revisit when: the maintainer decides on seeds, V3 or another structure.

<!-- logs/budget/decisions.md lines 18081-18093 -->
## 2026-12-02 (UTC) — DMR1 V2-M closeout finished: billing settled, closure checked on the real paths, the offload's numerics claim scoped

- Context: the maintainer's brief of 2026-12-02 (V2-M's remaining closeout before V1-mix): settle once the provider's last rows post; confirm the closure on the issue and launch paths; locate the final, both modes' evaluations, the raw generations and the resume source by hash; correct the wording 「CPU 梯度暂存逐位不改变任何数字」 to what the evidence supports.
- Settlement (`logs/budget/provider/runpod_billing_v2_2026-12-02T1006Z.json`, sha256 `2ae6566b…`; written into the grant's `arms_closed.depth_loop_split.provider_settlement`):
  - billed per pod $0.9764 + $20.2905 + $10.4315 = $31.6984 against $31.7008 recorded (−$0.0024);
  - balance $50.37 (2026-11-30 15:36Z) → $18.6742, a $31.6958 drop;
  - project (`shared.project_position`): provider-billed $1,191.3253 + $0.0131 still owed in the posting window = committed $1,191.3384 of $1,210.00, $18.6616 left. Each pod counted once from the bill; no run missing, none counted under two grants. 0 pods, 0 volumes.
- Closure on the real paths, at $0: `depth_recurrence/launch.py issue --dry-run --arm depth_loop_split` and `launch --arm depth_loop_split` both print `REFUSED at $0` (the arm closed, $17.2992 void) and write nothing; `budget` lists the closure first.
- Located by hash (read-only): the final (`final.json`, `storage/finals_depth_loop_split.json`); each mode's `completion.json` `generations_sha256` for all 20 units, every raw generation file on the dev box matching; the resume source save point 6,624 (attempt 2's `savepoints.json`; attempt 3's restore record and `resume_loaded` event), its bytes removed after the final's handoff (recorded). DMR1_REVIEW 0M.6.
- Wording corrected: the gradient host offload keeps the update rule and the training protocol (one commutative IEEE-754 addition); bitwise equality was checked on CPU only (`test_the_gradient_host_offload_changes_no_number`, a small recurrent student, 6 steps). No GPU comparison was run; the trainer does not enable deterministic CUDA algorithms; and attempt 3's GPU rerun of steps 6,625-7,480 did NOT match attempt 2 bit for bit (step 6,630 loss 0.279789 vs 0.279856; median relative difference over 86 logged steps 0.11% loss, 0.21% gradient norm; validation CE at 7,272 0.593476 vs 0.593443), cause not isolated. Corrected in DMR1_REVIEW 0M.1/0M.2/0M.8, the 2026-12-01 entry above, `logs/state/current.md`, the core comment (`aadistill.training.train.GRAD_HOST_OFFLOAD_ENV`), the CPU test's docstring and SOB1's `train_driver.TRAINER_ENV_KEYS` comment. The frozen, sha-bound records that carry the old phrase (V2-M's `execution_depth_loop_split.json`, its plan `7495d7b9…`, the grant's amendment) are not rewritten; this entry scopes them. No GPU was used for this.
- Alternatives considered: a GPU A/B of the offload to rescue the strong wording — not done (the brief: 不要为了保留这句强表述另开 GPU 或重训).
- Risks: none to the results; the V2-M trajectory after step 6,624 is attempt 3's own, as recorded.
- Revisit when: a later run needs bitwise GPU reproducibility (then deterministic algorithms and a controlled comparison are the work).

## 2026-12-11 (UTC) — Maintainer: V3-MSE research opened; only V3-MSE-R's pre-training gradient diagnostic granted (v3_mse_diag)

- Context: the maintainer's brief of 2026-12-11, written after reviewing v1.1-mix's diagnostic and closeout. It
  accepts that round's science, then opens V3-MSE. V3-MSE is variant 3 revised: recurrent execution on R's init plus
  a hidden-state MSE on every logical layer. This round covers its design, implementation, gradient diagnostic and
  analysis, and stops at READY_FOR_REVIEW. v1.1-mix stays COMPLETE, R stays `stage1.depth.real_margin_v1`, Stage 1
  depth research stays OPEN, and v1.1-mix's weights stay retired.
- Decision (the maintainer's): one grant of its own, for `v3_mse_diag` only:
  - $3.00 single-session hard cap;
  - $5.00 over every attempt;
  - $1.00 separate closeout reserve, $6.00 in all;
  - project cap stays $1,350, no top-up, no raise, no closed grant's remainder;
  - one L40S preferred, any datacenter, no network volume;
  - an A100 only after a reported, measured L40S out-of-memory that protocol-neutral measures cannot remove;
  - a plan that does not fit is reported, never shrunk.
  - Proposal: `plans/proposal_v3_mse_diag.json`, expected $0.89, all-in bound $1.72. Position read at
    2026-12-11T09:59Z: committed $1,310.2807, $39.7193 left under the cap, balance $49.75.
- Not authorized: V3-MSE-R recovery training, eval-set-1, V3-MSE-Mix (intent registered only; any future rebuild must
  match `71a5930d…`), V2-R, a second seed, other auxiliary losses, a cap raise or storage, closing Stage 1 depth.
- Science fixed before any reading (`configs/stages/stage-1/depth_recurrence/v3_mse_design.json`):
  - eight batches of R's seed-20260726 stream at steps floor(k x 9701 / 8);
  - the three candidates (plain, per-layer energy, per-token energy) on all 36 logical layers at the KD rows;
  - the lambda grid {0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0} and the ratio targets {10, 25, 50, 100}%;
  - no automatic choice of error, lambda or promotion.
- Risks:
  - a single init and eight batches: the gradient ratios describe the untrained init, not training;
  - without V2-R the eventual V3-MSE-R vs R comparison cannot isolate the auxiliary loss.
- Revisit when: the maintainer has reviewed the diagnostic and fixed the error and lambda, or chosen not to.

## 2026-12-11 (UTC) — V3-MSE-R's gradient diagnostic COMPLETE; v3_mse_diag closed; READY_FOR_REVIEW

- Context: the grant of the entry above (v3_mse_diag: $3.00 per session, $5.00 cumulative, $1.00 reserve).
- What ran:
  - Attempt 1, `v3_mse_diag_20261211_100514`: refused at setup ($0.0924). The pod-side conditions resolved the
    baseline record in full, including an unshipped `artifacts/` calibration file (`closeout/diagnosis.md`). Repaired
    in `v3_mse.baseline`, with a regression test. Before attempt 2 the conditions were recomputed in a clean worktree
    of the session commit.
  - Attempt 2, `v3_mse_diag_20261211_101527`: COMPLETE (US-NC-1, $1.09/h, 17.06 min, $0.3137). All eight batches
    were measured and the teardown gate passed automatically. The pod is deleted and the provider confirms it.
  - Parameters and init bytes are unchanged and no optimizer step ran.
- Money: $0.4061 in all. The grant is CLOSED and its remainder void ($4.5939 plus the $1.00 reserve). Live read
  2026-12-11T10:37:31Z: committed $1,310.6868, $39.3132 under the $1,350 cap, balance $49.35, no pod, no volume.
- Results (`results/v3_mse_diagnostic.json`; `docs/stages/stage-1/depth_recurrence/V3_MSE.md`):
  - At the init, rho (lambda = 1) is 3.21 for raw, 0.076 for layer and 0.090 for token.
  - The cosine with CE + KD is 0.35-0.38 for all three, and layer x token is 0.987.
  - The 9-call block is the least aligned (0.18).
  - Massive-activation positions dominate the layer error's denominators at teacher layers 17-25 in some batches.
  - The step costs about +2%; the formal peak is about 40.1 GiB, and one recovery about $27.3-27.5.
- Recommendation, for review only: token-normalized MSE with lambda = 2.5 (about 22% of CE + KD's gradient at the
  init); the alternative is layer-normalized with lambda = 3.0. Nothing is frozen or promoted automatically.
- Not authorized and not started: formal V3-MSE-R training and evaluation, V3-MSE-Mix, V2-R, a second seed.
- Revisit when: the maintainer has reviewed and fixed the error and lambda, then grants the formal run.

## 2026-12-11 (UTC) — V3-MSE-R frozen (per-token MSE, lambda 2.5); its formal recovery prepared at $0; READY_FOR_REVIEW

- Decision (maintainer, after an independent review of 6aef60c2; the diagnostic is accepted and not rerun):
  - the first V3-MSE-R uses the per-token normalized MSE (`relative_squared_error_v1`) at a FIXED lambda = 2.5:
    L_total = 0.25 CE + KD + 2.5 L_MSE, on every one of the 36 logical layers, at the same rows as CE and KD;
  - from R's untrained init (`a16c81ad…`, artifact `f7bff85a…`), seed 20260726, the full 9,701 steps;
  - fixed-step read-only gradient monitoring during training;
  - this round's budget is $0: no grant, no paid resource, no training.
- What was done (no money spent):
  - core fixes: the per-token error's missing non-finite checks; refusal of non-finite losses, gradient norms and
    checkpoint state; a memory-friendly read-only gradient monitor (`gradient_monitor`);
  - the diagnostic result re-exported as strict JSON (24 undefined final-norm cosines now null with their reason);
  - the training design, the REAL init record, the plan, the preflight (PASSED against R's unit), the monitor's
    step 0 from the diagnostic's records, and the proposal (`plans/proposal_v3_mse_train.json`).
- Proposal (a quote, NOT a grant): $36.00 per session, $38.00 over all attempts, a $1.00 closeout reserve, $39.00 in
  all.
  - Expected spend $27.35 (24.6 h).
  - The launcher's all-in bound is $35.9999.
  - Training may run 15% slower than V2-D's measured pace before the training deadline.
- Live read 2026-12-11T20:14Z: committed $1,310.6868, $39.3132 under the $1,350 cap; balance $49.35; no pod or volume.
  The relay would accept the session's 39.99 GiB need.
- Risks:
  - a host more than 15% slower than V2-D ends the session INCOMPLETE, and after a full-length attempt the $38
    ceiling cannot fund the resume;
  - memory is estimated (about 40.1 GiB allocated, 42.1 GiB reserved of 44.39), not measured with AdamW's state;
  - without V2-R the comparison with R measures the combined scheme only.
- Not authorized: the formal training and evaluation, a GPU canary, V2-R, V3-MSE-Mix, another normalization, a
  second seed, a dynamic lambda, a cap raise or top-up, deleting protected weights, closing Stage 1 depth research.
- Revisit when: the maintainer has reviewed the preparation and grants (or declines) the `v3_mse_train` session.

## 2026-12-12 (UTC) — V3-MSE-R reviewed: science passed; $38 / $38 / $1 selected; the review's $0 fixes; READY_FOR_REVIEW

- Decision (maintainer, after an independent review of 6792129f): the science design passes and stays frozen (init,
  36-layer mapping and supervision, per-token MSE at lambda 2.5, data, packing, optimizer, 9,701 steps, seed 20260726,
  R's same-seed control). The budget option selected: one session up to $38.00, every attempt together up to $38.00, a
  $1.00 closeout reserve outside it, $39.00 in all; the project cap unchanged; one L40S at most $1.11/h, a 150 GB
  container disk. This round is $0: no grant, no paid resource, no training, canary or eval-set-1.
- What was done (no money spent; `docs/stages/stage-1/depth_recurrence/V3_MSE_R_TRAINING.md` section 0):
  - core: the finiteness checks keep only detached scalars (a dict of the terms had kept the graph of every
    unweighted branch alive into the next micro-batch's forward: 16 / 14 saved tensors in the monitor's base /
    auxiliary pass on a CPU model); the monitor's passes build only the terms they weigh; the step's learning rate is
    written into `param_groups` only after every check; refusal evidence is written whole (atomic rename);
  - the driver minutes are searched over integer ticks of 0.1 minute (the float bisection looped at $37.9076 and
    $35.95); every attempt's cap, minutes and training deadline are recomputed at issue from what is left and what
    the earlier attempt's secured evidence holds, bound into its artifact (`depth_merge/attempt_budget.py`);
  - the save-point mirror secures `nonfinite/*.json` per attempt (`train/nonfinite/<attempt>/`);
  - the kd_chunk 512 -> 256 fallback recorded as a NEW identity under the current protocol (config and plan sha256
    change; the trainer refuses a 512 save point): never a resume, a maintainer decision.
- Proposal (a quote, NOT a grant): $38.00 per session, $38.00 over all attempts, $1.00 reserve, $39.00 in all.
  - Through the launcher: 1,869.9 driver minutes, all-in $37.9981 (1,870.0 min: $38.0001); training deadline
    28.07 h (22.5% over the expected 22.92 h); expected $27.35.
  - Later attempts: recomputed (e.g. after a $0.35 setup failure: $37.65, 1,852.3 min, 27.78 h; a resume whose
    remaining work does not fit is refused).
- Live read 2026-12-12T11:05Z: committed $1,310.6715, $39.3285 under the $1,350 cap; balance $49.35; no pod or
  volume. The relay would accept the session's 39.99 GiB need; the dev box has 51.93 GiB free.
- Risks: a host more than 22.5% slower than V2-D ends the session INCOMPLETE and, after a full-length attempt, the
  ceiling leaves no feasible resume; memory is estimated (about 40.1 GiB allocated), not measured with AdamW's state;
  an OOM after the first save point cannot be met with kd_chunk 256 under the same identity.
- Not authorized: the formal training and evaluation, a GPU canary, a diagnostic rerun, V2-R, V3-MSE-Mix, another
  normalization, a second seed, a dynamic lambda, a cap raise or top-up.
- Revisit when: the maintainer has reviewed this round and grants (or declines) the `v3_mse_train` session.

## 2026-12-13 (UTC) — V3-MSE-R COMPLETE (v3_mse_train_20261212_122313, $26.8905; $27.0435 over two attempts); grant closed; waiting for review

- Decision executed: the maintainer's 2026-12-12 approval of V3-MSE-R's full experiment phase (after re-reviewing
  5b3d8c51): the two pre-launch $0 fixes (an attempt fits both of the driver's deadlines and the driver re-checks
  before training; `attempt_budget.py` in the authorization's harness), then the grant ($38 per session, $38 over all
  attempts, $1 reserve; one Secure Cloud L40S at most $1.11/h, 150 GB, no volume), the session, the analysis, the
  closeout.
- Attempts:
  - `v3_mse_train_20261212_115644`: RUN_FAILED at the engine check before any training, $0.153 (the vLLM plugin and
    the control read R's inner-model init names; repaired in 09e06b0d; closeout/diagnosis.md);
  - `v3_mse_train_20261212_122313`: ALL_DONE, OC-AU-1, $1.09/h, 1,452.8 min, $26.8905 (cap recomputed to $37.84):
    9,701 steps (exit 0, 22.55 h, peak 40.86 / 43.50 GiB, no OOM, no non-finite refusal), six monitor nodes (39 s each,
    the peak not raised), nine save points rotated, final `8eef0301…` durable on the relay before the evaluation,
    eval-set-1 both modes complete and bound to it; teardown gate passed, pod deleted, provider confirms, watchdog
    ended (pod_gone).
- Result (`docs/stages/stage-1/depth_recurrence/V3_MSE_R_RESULT.md`; `results/v3_mse_r_result.json`), single seed,
  exploratory, no decision rule:
  - static fluid core vs R s20260726: thinking 143 vs 120 (+4.04 pp [+0.52, +7.54]), non-thinking 146 vs 97
    (+8.60 pp [+4.90, +12.22]); R's own seed-to-seed difference -4.04 / +2.28 pp;
  - final validation CE / KD: V3 0.535 / 0.396, V2-D 0.542 / 0.405, R 0.582 / 0.445; 36-layer hidden-state error
    0.139 (V2-D 2.044); block 14's error still grows over its nine executions (x1.41), at a tenth of the init's level;
  - costs: decode work and KV cache 2.25x R's (KV tokens 255,728 vs 575,408), training step 1.71x, more
    degeneration stops (thinking core 186 vs 148).
  - Scope: recurrence and the term together (no V2-R); no attribution to the term alone; no baseline replacement.
- Grant `dmr1_v3_mse_train_grant.json` CLOSED: $27.0435 spent, the $10.9565 remainder and the $1.00 reserve void.
- Live read 2026-12-13T12:39Z: committed $1,337.715, $12.285 under the $1,350 cap, balance $22.31; no pod or volume.
- Not started: V2-R, V3-MSE-Mix, another normalization, a second seed, a dynamic lambda, a baseline change, closing
  Stage 1 research. R's init and both finals untouched.
- Revisit when: the maintainer has reviewed the result.

## 2026-12-13 (UTC) — Maintainer review of V3-MSE-R: main measurements accepted; the V2 route cancelled; closeout revision and post-hoc diagnostics at $0

- Decision (maintainer, after an independent review of the V3-MSE-R result):
  - accept V3-MSE-R's main measurements; keep the single-seed exploratory reading; no promotion threshold, no baseline
    replacement; R stays the Stage 1 depth initialization baseline;
  - keep V3-MSE-R's final, training evidence, evaluation generations and records, and R's init and both finals;
    Stage 1 depth compression research stays OPEN;
  - CANCEL the V2 route: the V2-R idea is withdrawn; no further V2 experiment is designed, prepared, priced or run;
    V2-D and V2-M keep their historical records and conclusions; no historical code, evidence, record or decision is
    deleted or rewritten;
  - V3-MSE-R's interpretation stays the combined effect of recurrence and the hidden-state term; that the two cannot
    be separated is accepted, and no V2 control will be added.
- Executed this round ($0, offline, nothing generated; frozen design, protocols and evidence untouched):
  - `v3_mse_result.py` corrected and re-run: decoding by scope (the whole 720-task fluid run with its wall and
    generation-phase throughput; the 714 formal core and the 570 static core with per-turn rates only, their throughput
    "not available"; each capability unit's own wave and the nine pooled); validation rows export `val_hidden` and
    `val_hidden_by_layer`; new `layers` (35/36 improved on the 613-row probe and on the 64 sequences, layer 0 not),
    `structure` (V2-D vs V3: 25/36 positions differ, longest run 6 vs 9, another init), V2-D background readings
    (secured log sha256 246d82b5…, checked against its committed final evaluation), `validation_rises`, save points.
  - The formal evaluation section is byte-identical before and after (accuracies, per-item transitions, bootstrap
    intervals, terminations, scored digests); the monitor, block 14, KV cache and money sections too.
  - New `v3_mse_posthoc.py` -> `results/v3_mse_r_posthoc.json`: task families, the outcome-class transition matrix,
    thinking vs non-thinking, degeneration, hidden states and gradients; refuses rows that do not score like the
    result. Confirmed: non-thinking counterfactual_arith 4 -> 21 and defined_ops 15 -> 24 give 26 of the net +49; both
    naturally terminated net +24 / +48; accuracy among own natural terminations 31.01 -> 41.33 / 19.09 -> 29.67.
  - Reports: `V3_MSE_R_RESULT.md` revised (section 0 lists every correction), `V3_MSE_R_POSTHOC.md` new.
  - Found and repaired: `storage/finals_depth_loop_real_mse.json` as committed in c3d30f96 was a test's (INCOMPLETE,
    `verified: false`, `last_run: v3_mse_train_closeout_test`): `test_v3_mse_training.py`'s closeout test ran the
    closeout on the repository root and overwrote the real closeout's COMPLETE record (12:37:29Z). Restored by the
    closeout's own retention check (`single_operator_budget.launch.retain`, the real run and scratch directory, a
    read-only relay listing): COMPLETE, verified, 13:48:58Z. The test now runs under its own root and asserts the real
    record byte-unchanged. The final on the relay was never affected.
- Not done (forbidden this round): any grant, paid resource, GPU, canary, training or regeneration; any V2 work;
  V3-MSE-Mix, a second seed, another normalization, a dynamic lambda; designing or pricing a next round; deleting or
  moving model assets; a cap raise or top-up; a baseline change; closing Stage 1.
- Revisit when: the maintainer has reviewed the closeout revision and chosen the next research direction.

## 2026-12-13 (UTC) — Maintainer closeout review of V3-MSE-R: closeout COMPLETE after the last $0 repairs

- Decision (maintainer, after an independent review of the closeout revision): the formal results, the 14
  corrections, the finals record's restoration, the test isolation and the post-hoc diagnostics' main measurements
  pass review. The remaining small repairs below are done at $0, and with them V3-MSE-R's closeout ends: formal
  experiment COMPLETE, main results ACCEPTED, closeout COMPLETE, the single-seed exploratory reading kept. R stays the
  baseline; the V2 route stays cancelled; Stage 1 stays OPEN; the model assets and all evidence are kept.
- Executed ($0, offline, nothing generated; frozen design, protocols and evidence untouched):
  - `v3_mse_result.decoding`: a pooled time (the capability units' generation time, the capability run's wall time,
    the fluid run's wall and generation time) is the sum over EVERY part whose tokens are counted; a part whose time
    is missing, zero, negative, non-finite or not a number makes that total and its throughput "not available", with
    the part named (`_seconds`, `_total`). The old sum counted a missing time as 0 s and kept the unit's tokens (the
    review's counterexample: 50 tokens / 5 s and 150 tokens / 5 s pool to 20 tokens/s; with the second time deleted,
    40). The formal data's times are complete: the recomputed result equals the committed file apart from
    `computed_utc`, so the committed file is unchanged.
  - Post-hoc report and `results/v3_mse_r_posthoc.json`: section 2's "degeneration neither cost correct answers nor
    added any" removed (9 R-right -> V3-degeneration and 9 R-degeneration -> V3-right items in thinking, 3 and 4 in
    non-thinking: nearly cancelling overall, both directions per item); section 3's 81 non-thinking gains are 77
    natural wrong answers and 4 degeneration stops in R's non-thinking mode; training CE/KD "above R" holds for the
    interval means only (row by row, 127 CE and 140 KD rows of 970 have V3 below R); added the items right in at
    least one mode (R 149/570, V3 205/570, +56: a post-hoc union, not a deployment accuracy or a formal metric) and
    the 81 gains by R's thinking answer (27 right, 54 R both modes wrong). Rounding: every figure rounded once from
    its original precision (three family percentages, one median and one result-report rate, 93.9 -> 93.8, had been
    rounded twice); three section references in the result report corrected.
  - State: `logs/state/current.json :: budget` names the records' remainder `records_remaining_under_cap_usd`
    ($63.7209: the anchor plus recorded closeouts, which miss provider charges no run owns, so NOT the headroom)
    beside the newest committed provider snapshot (`provider_snapshot`, 2026-12-03T08:01Z, $11.8425) and the newest
    recorded live read (`latest_live_read`, this grant's closure at 2026-12-13T12:39:07Z, $12.285), each derived
    (`derive_budget.snapshot_position`, `derive_budget.latest_live_read`) with its source and time; a paid launch is
    decided only by a live provider read at issue. `latest_run` and `running.run` are derived from the newest run
    across experiments by its own records' time (they had named `a3_attempt38` and the 12-11 diagnostic); stale
    pointers (`next_starting_point`, `read_order`, `blocker`, `stage_ladder._next_is_null_because`, storage notes)
    replaced; the stage index row for this experiment updated. No amount typed, no live state claimed, no historical
    budget decision changed.
- Not done (forbidden this round): any grant, GPU, paid resource, training or regeneration; deleting or moving model
  assets; a budget change; designing, preparing or pricing a next round; any V2 work.
- Revisit when: the maintainer chooses the next research direction.

## 2026-12-14 (UTC) — Maintainer brief: endpoint-preserving inits and two parallel V3 recoveries; preparation at $0, READY_FOR_REVIEW

- Brief (maintainer): prepare, without any paid resource, R-FL (R's real-margin search with the first and the last
  teacher block protected), U-FL-16 (uniform 14 interior groups between the kept endpoints), and V3-MSE-R's recovery
  from each (V3-MSE-R-FL, V3-MSE-U-FL), the two trained in PARALLEL (one L40S each, a synchronized start); quote a
  Phase A (search and inits) and a Phase B (both trainings and evaluations); stop at READY_FOR_REVIEW. R stays the
  baseline, V3-MSE-R the direct control; Stage 1 OPEN; nothing else in scope (no V2, no second seed, no Mix, no other
  loss, no 19-layer init).
- Prepared (report `docs/stages/stage-1/depth_recurrence/V3_MSE_FL.md`):
  - arms `depth_loop_rfl_mse` (base RFL) and `depth_loop_ufl_mse` (base UFL), kind `v3_mse_fl_train`, a PAIR kind
    (`depth_merge.session.pair_kinds`: one session, one pod, one GPU per arm; `--arm` runs one arm alone);
  - design `v3_mse_fl_training_design.json` derived from V3-MSE-R's committed design; every changed leaf under a
    declared key (`results/v3_mse_fl_design_diff.json`); the monitor reads step 0 in the run (core `train.py`,
    observation only);
  - U-FL-16's mapping derived (`depth_selection.uniform_endpoint_kept`, the registered table), its recurrent config
    written; R-FL's mapping, configs, init records and both plans PENDING Phase A;
  - `pair_driver` (children pinned to their GPUs, one start barrier, one relay lock), rehearsed at $0 in five scenarios
    (`results/pair_rehearsal.json`);
  - quotes (`results/fl_quote.json`, proposals `plans/proposal_v3_mse_fl_train.json` and
    depth_margin_selection's `plans/proposal_dms_select_fl.json`).
- Positions read live (read-only): provider 2026-12-14T10:01Z, $12.2986 under the $1,350 cap, balance $22.31, no pod or
  volume; relay 50.08 GiB headroom (37.44 GiB used); two-L40S pods showed no stock at 09:54Z.
- Phase A: cap $2.96 (expected $1.37), fundable now. Phase B: cap $71.37 (expected $56.59), NOT fundable: it needs the
  project cap raised by >= $61.44, the balance topped up by >= $51.43 and >= 17 GiB more relay storage (the pair needs
  59.49 GiB with the relay lock; 42.61 GiB would be left after Phase A).
- Not done: any grant, paid resource, search, build, training or evaluation; any deletion (no relay object that AGENTS.md
  2.5 lets retire would close the storage gap); any cap raise or top-up; no change to R, V3-MSE-R or their assets.
- Revisit when: the maintainer has reviewed the preparation and decided Phase A, the resource option and Phase B's
  budget and storage.

## 2026-12-14 (UTC) — Maintainer review of the FL round: project cap $1,415; Phase A granted; Phase B $0 only

- Decision (maintainer brief received 2026-12-14T16Z, review base `7ce0b420`): the four-item science design passed
  (R-FL, U-FL-16 `[0, 1, 3, 6, 8, 11, 13, 16, 18, 20, 23, 25, 28, 30, 33, 35]`, V3-MSE-R-FL, V3-MSE-U-FL; V3-MSE-R's
  recipe unchanged; single-seed, exploratory, no promotion threshold). Project cap $1,350 -> $1,415 (recorded in the
  Phase A grant, `depth_margin_selection/budget/approvals/dms_select_fl_grant.json`); top-up $55 arrived.
- Phase B (`v3_mse_fl_train`): the resource plan is accepted (one pod, two L40S, one GPU and one training process per
  model, 300 GB container disk, released together, independent after the release); this round funds only its $0
  engineering fixes (P1-B1 barrier, P1-B2 relay accounting, P1-B3 final closeout path, P1-B4 pair -> one-arm resume,
  P1-B5 dynamic attempt budget), tests, rehearsals, the two training plans and a new quote. Formal training waits for
  the next review. No extra storage is bought, no paid resource added, no GPU canary.

## 2026-12-14 (UTC) — After Phase A: both inits COMPLETE; Phase B's $0 fixes done; plans derived; re-quoted (not granted)

- Phase A COMPLETE (`depth_margin_selection` decisions, same date): U-FL-16 and R-FL inits checked, durable, handed off.
- Derived from the real inits (`v3_mse_fl.py`): `recurrent_config_rfl.json`; the FL training design (R-FL no longer
  PENDING); `inits/RFL`, `inits/UFL`; `plans/training_plan_depth_loop_{rfl,ufl}_mse.json`, each compared leaf by
  leaf with V3-MSE-R's plan (585 leaves; 99 and 102 changed, none outside the declared keys;
  `results/v3_mse_fl_plan_diff_<arm>.json` lists each with both values and its reason). The first real derivation
  found five descriptive leaves the projected diff had not (execution prose and evidence, the seed decision's text):
  declared leaf by leaf; the seed value, trainer environment and recipe stay compared.
- Phase B fixes P1-B1..B5 implemented at $0 (`docs/stages/stage-1/depth_recurrence/V3_MSE_FL_REVIEW_FIXES.md`).
- Re-quoted live (2026-12-14T17:41Z, `results/fl_quote.json`, `plans/proposal_v3_mse_fl_train.json`): expected
  $56.48; one cap $71.9681 for the pair session and every attempt together (the barrier's 25-minute allowance now
  priced as executed), $1.00 reserve; a later attempt of one arm alone at most $35.3253 and never more than the kind's
  envelope leaves. Fits the $76.14 the $1,415 cap leaves and the $76.19 balance: no cap raise, no top-up. The relay
  is $0-short by 16.94 GiB (pair need 59.49 GiB, headroom 42.55 GiB). Not granted: formal training waits for the
  maintainer's next review; no storage bought, no paid resource, no GPU canary.

## 2026-12-14 (UTC) — Maintainer accepted Phase A; storage for Phase B made; P1 relay capacity fixed; plans re-derived; re-quoted (not granted)

- Decision (maintainer brief dated 2026-12-15, third FL review, base `d39cd8c9`; received 2026-12-14 UTC): Phase A's
  results accepted; R-FL's and U-FL-16's selections and mappings kept (R-FL's T0 executing twice accepted); no
  re-search, no rebuild. Phase B stays one pod, two L40S, one GPU and one process per model, a synchronized start,
  then independent progress; waiting for two-L40S stock at $0 in any datacenter is accepted. No HF storage bought, no
  switch to sequential single-arm runs, project cap stays $1,415. This round authorized the checkpoint cleanup, the
  relocation and the $0 fixes only: Phase B training, a GPU canary, extra paid storage and a budget increase are not
  authorized.
- Storage: transport copies retired and three protected models relocated to the dev box, verified
  (`logs/maintenance/decisions.md`, same date). Relay headroom 42.55 → 62.30 GiB; the launch's relay gate
  (`session.relay_room`, kind `v3_mse_fl_train`) ACCEPTS the pair's 59.49 GiB (`logs/maintenance/storage/phase_b_storage_20261214.json :: launcher_relay_gate`).
- P1 (the relay ledger's capacity was an exact sum of formula sizes; real objects are larger): each relay object is
  now priced and admitted at formula + a measured allowance (1 MiB = 4 x the largest overhead of V3-MSE-R's sealed
  objects, `storage.object_allowance` in the FL design); the launch replays the measured sizes; the pod reports an
  object above its bound, a deferral and a stalled rotation. Same-input replay (`results/fl_capacity_replay.json`):
  `d39cd8c9` 2 of 16 save points durable, finals of a resume from 8,832 refused; fixed 16 of 16 (15 of 16 with one
  failed handoff, recovered), last durable step 8,832, finals put. Lesson:
  `logs/experiences/stage-1/training/price-a-relay-object-at-the-size-it-is-written.md`.
- FL design regenerated (two storage leaves: `storage.object_allowance`, the protected models' placement text);
  both training plans re-derived: against the pre-round plans only `design_sha256` changed
  (`results/v3_mse_fl_plan_vs_prior.json`); against V3-MSE-R's plan 99 and 102 of 585 leaves changed, none outside
  the declared keys (`results/v3_mse_fl_plan_diff_<arm>.json`).
- Re-quoted live (`results/fl_quote.json`): expected $56.48, one cap $71.9681, reserve $1.00 (unchanged); fits what
  the $1,415 cap leaves ($76.14) and the balance ($76.14): no cap raise, no top-up; storage shortfall 0. L40S stock
  (2026-12-14T20:03Z, read-only): Low in EUR-IS-2 only; the provider publishes no two-GPU stock. Not granted: formal
  training waits for the maintainer's review.

## 2026-12-15 (UTC) — Storage round accepted; save reliability fixed at $0 (P1-1, P1-2, P2); READY_FOR_REVIEW (not granted)

- Decision (maintainer brief, review base `02f13c2b`): the storage cleanup, the three relocations, the protection
  registration and the capacity fix accepted; Phase A's results, R-FL's T0 mapping and the six protected models kept;
  no further deletion or relocation of model assets; no HF storage bought, no cap raise, no top-up; one pod, two L40S,
  a synchronized start kept; expected $56.48, cap $71.9681 per session and cumulative, $1.00 reserve accepted as the
  formal quote; any datacenter, $0 waiting for stock. Authorized: $0 engineering fixes, validation and preparation
  only. Not granted: formal training, a GPU canary, paid resources, evaluation.
- P1-1 (an uncertain upload blocked the ledger for good): each intent carries its bytes' identity; the ledger keys
  objects by unit, kind, tag or prefix and identity and asks a retry of the same object only what it adds; an
  uncertain object is settled by reading the relay (`relay.probe`): complete → verified by download, never sent twice;
  otherwise cleaned under its own prefix and confirmed absent; unreadable → kept and counted. Bounded, tracked
  removal retries; an ended arm's leftovers settled by the pair coordinator; `RELAY_ROTATION_STALLED` whatever the
  cause. Lesson: `logs/experiences/stage-1/training/an-uncertain-object-is-keyed-by-its-bytes-and-settled.md`.
- P1-2 (a resumed pair's second final waited on the first arm's removal): `pair_relay_need` holds every final still
  to be put at once beside its arm's last save point; a first training is unchanged (59.49 GiB), a pair resume from
  8,832 is 16,032,911,360 B (was 8,016,455,680); a trained unit's relay upkeep runs while it evaluates. Lesson:
  `.../training/no-final-waits-on-another-arm-s-removal.md`.
- P2 (the final's one-hour wait was not a bound): the relay lock takes a deadline (a blocking waiter that gives up);
  lock and room together end by min(start + `final_room_wait_s`, the hard deadline − the final's floor-rate copy, one
  listing read and the closeout reserve); each phase's seconds recorded. The storage report's sentence corrected.
  Lesson: `logs/experiences/stage-1/pods/a-bounded-wait-is-still-a-blocking-waiter.md`.
- Replay (`results/fl_relay_rehearsal.json`, two processes, real lock, ledger, mirror, final and capacity
  derivation): at `02f13c2b` the review's four counterexamples fail in both arm orders (ledger 62,804,296,101 of
  62,806,861,824 B, last durable 1,104 or 2,208, finals refused after 3,600 s); fixed: every scenario of section 5
  accepted, the ledger never under the relay's real bytes.
- Readiness (read-only, `results/phase_b_readiness_20261215.json`): the launch's relay gate ACCEPTS 59.49 GiB of
  62.297 GiB; the launcher's budget is fundable with no problems (project remaining $76.1352, balance $76.1433);
  the quote is unchanged; L40S $1.09/GPU-h, Low in 8 of 9 datacenters (06:16Z); no pod, no volume; both training
  plans re-derive byte for byte. Report: `docs/stages/stage-1/depth_recurrence/V3_MSE_FL_PHASE_B_RELIABILITY.md`.

## 2026-12-16 (UTC) — Phase B granted and COMPLETE (v3_mse_fl_train_20261215_153450, $54.7794 in one attempt); kind closed; waiting for review

- Decision executed: the maintainer's 2026-12-15 brief after the independent review of `649a0034` -- the model-safety
  fixes, the trajectory record, the multi-seed rule, P8.5, Phase B's science, both frozen plans and the formal quote
  accepted; the last two recovery-path fixes first (`c592c69b`: a restore tells absent / incomplete / unreadable /
  complete apart and takes the latest legal checkpoint; the evidence's verified final is checked on the relay before
  anything is retired under it; `results/fl_model_safety_649a0034.json`: base 0 of 5 new counterexamples, fixed 24 of
  24); then `v3_mse_fl_train` granted: $56.48 expected, $71.9681 per session and over every attempt, $1.00 reserve,
  one pod with two L40S at most $1.11/h each, any datacenter, 300 GB (150 GB for one arm), no volume, no storage
  bought, project cap $1,415 unchanged, seed 20260726 only. Grant
  `approvals/dmr1_v3_mse_fl_train_grant.json` (the whole proposal: `--arms` would have rewritten the pair's caps).
- Attempt `v3_mse_fl_train_20261215_153450` (issued at $71.96, session commit `5eb7d506`): 21 capacity refusals at $0,
  then US-MO-1, 2 x L40S, $2.18/h, 1,479.8 min, ALL_DONE. Both arms released together at 17:35:17Z; 9,701 steps each
  (22.6 h, 8.2 s/step, peak 40.79 / 43.4 GiB, no OOM, no non-finite refusal); eight save-point rotations each, all
  verified and handed off before the previous one was removed. One real HF quota refusal: U-FL's step-3,312 save
  point (01:22:37Z, 403 "Private storage limit reached", no byte sent; 13 s after R-FL's step 2,208 was removed and
  confirmed absent) was accepted on the driver's retry at 01:24:38Z and handed off at 01:27:46Z, U-FL's step 2,208
  kept until then. No relay alert: the refusal raises none, and `RELAY_ROTATION_STALLED` needs two save points in a
  row not durable (recorded in the save point's `earlier_tries`); finals `30cf7115…` (R-FL) and
  `ae09d277…` (U-FL) durable on the relay; eval-set-1 both modes complete and bound to them. Money: $53.7665 GPU +
  $1.0129 disk = $54.7794 (provider balance $76.1433 → $21.3585).
- The runner's teardown gate held the pod: `products_secured` required `store/out/report.json`, which a pair session
  does not write (it writes `pair.json` and one `report.json` per arm). Every file was verified secured (273, each
  hash-equal to the pod's final listing); the check fixed (`reasoning_inheritance.launch.report_secured`, tested on
  the runner's real gate harness), the pod released by hand with the provider's confirmation (18:01:45Z, about 2.6
  min after the gate refused at 17:59:11Z; corrected 2026-12-17 from "3.6"), the session record and the closeout
  re-derived (COMPLETE). The pair launch's own artifact
  check (`arm_binding_problems`) had also raised on a pair artifact before launch ($0; fixed `f9ca71f1`).
- Result (`docs/stages/stage-1/depth_recurrence/V3_MSE_FL_RESULT.md`, `results/v3_mse_fl_result.json`), single seed,
  exploratory: the 570-item static fluid core, thinking R 120 / V3-MSE-R 143 / R-FL 144 / U-FL 146, non-thinking
  97 / 146 / 145 / 141; R-FL − V3-MSE-R +0.18 pp [−3.82, +4.18] / −0.18 [−3.87, +3.49]; U-FL − V3-MSE-R +0.53
  [−3.02, +4.06] / −0.88 [−4.37, +2.81]; both FL arms against R +4.2 to +8.4 pp, intervals above 0. No baseline
  change; R stays the Stage 1 depth initialization baseline.
- Kind closed (`kinds.v3_mse_fl_train.closed`): spent $54.7794, the $17.1887 left and the $1.00 reserve void.
- Kept: both finals (relay, finals records COMPLETE); the training save points deleted by the protocol's own
  rotation (not a retirement under 2.5); both FL inits kept (relay); no protected model and nothing else retired.
- Revisit when: the maintainer has reviewed the result (a second seed, or another direction).

## 2026-12-17 (UTC) — FL Phase B reviewed: experiment, handoff and closeout accepted; no second seed for now

- Context: the maintainer's review of FL Phase B (`v3_mse_fl_train_20261215_153450`, entry of 2026-12-16 above) and
  of `V3_MSE_FL_RESULT.md`. The experiment, the model handoff and the resource closeout are accepted; the last two
  recovery-path issues are closed; no retraining, re-evaluation, core suite or GPU canary is asked for.
- Decision:
  - No second seed for now. A research-priority decision: not a finding that the methods are equivalent, and not a
    claim that a second seed could not change the conclusion.
  - R stays the Stage 1 depth initialization baseline; Stage 1 stays OPEN.
  - Both finals, both FL inits and the whole evidence kept for now; no storage bought, no budget raise, no next round
    started automatically, no merge to main.
  - A one-time $0 revision of the report from existing evidence, done the same day:
    - the conclusions read as point estimates close to V3-MSE-R with no clear extra overall FL gain, equivalence not
      established; the intervals are item-group bootstraps at fixed checkpoints with no training randomness, and
      eval-set-1 is development-exposed;
    - the gain over R is an observation about the combined recipe; recurrence, the hidden-state term, the extra
      compute and layer selection are not separated, nor endpoint protection from re-selection;
    - the thinking-mode generation trade-off is in the main conclusions (mean generated tokens +15.08% / +11.25%;
      context-limit hits 6.67% -> 14.91% / 15.26%; degeneration stops 32.63% -> 29.12% / 26.14%); natural termination
      is not read as usable rollout;
    - the teacher-layer-6 anomaly is placed from the committed probe and monitor readings (0-based layers; R-FL equal to
      V3-MSE-R on logical layers 0-6, diverging from layer 7; the auxiliary/base gradient ratio at steps 0 and 100);
      its mechanism and long-term effect are not separated and no rule protecting teacher layer 6 or 7 follows;
    - the closeout details above corrected (the step-3,312 quota refusal and its retry, the 2.6-minute teardown delay,
      rotation deletion against retirement).
- Alternatives considered: a second seed now (not chosen: research priority); retiring the FL inits (not chosen: kept
  for now).
- Expected upside: the record states what one seed at fixed checkpoints can and cannot say, before a next direction.
- Risks: a real difference of a few points between the FL arms and V3-MSE-R stays undetected at one seed.
- Revisit when: the maintainer chooses the next direction (including whether the teacher-layer-6 question, or a
  second seed, is worth spending on).

## 2026-12-17 (UTC) — U-FL-Merge: the next question prepared at $0 (aligned equal-weight merge on U-FL's structure); nothing granted

- Context: the maintainer's brief of 2026-12-17. The three recurrent models are close in overall point estimates on
  this seed; that supports a change of research priority, not a finding that layer choices are equivalent. Layer
  selection is paused; the next question is weight merging on U-FL's fixed recurrent structure and V3-MSE-R's
  recovery, the existing U-FL model the direct comparator.
- Decision:
  - New round **U-FL-Merge** (V3-MSE-U-FL-Merge), arm `depth_loop_ufl_merge_mse`, base `UFLM`, one candidate and one
    seed (20260726). Two kinds, each its own grant: `ufl_merge_build` (the init) and `ufl_merge_train` (recovery and
    eval-set-1 in both modes). M-avg, M-act and V3-MSE-Mix keep their identities and code.
  - Candidate `M-align-eq`: for each multi-member span, each teacher layer's RMSNorm gains folded, each member aligned
    onto U-FL's anchor by M-act's function-preserving permutations, then the plain mean (1/|S| on every slot); a
    one-member span is U-FL's block unchanged. Core: `layer_merge.merge_aligned_uniform` (it composes the existing
    functions; none of them changes).
  - Everything U-FL is imported from its sealed records by sha256 (`ufl_merge_design.json :: imports`); the training
    design is the FL design with only the arm and its init replaced; the projected plan differs from U-FL's committed
    plan only in declared leaves (585 compared, 71 changed, none outside).
  - The alignment statistics reuse RI-LM1's and DMR1 V1's calibration definition and statistics code (identities equal
    on the cuda device); only DMR1 V1's pair 1->2 may be reused, under identical inputs; 19 pairs are new.
  - Quote: build $1.44 expected (cap $3.00, ceiling $4.00, reserve $1.00); training $27.34 expected (cap and ceiling
    $38.00, reserve $1.00). Live 2026-12-17T19:49Z: $21.359 left under the $1,415 cap, balance $21.358, no pod or
    volume. The build fits; build and training together are $22.641 short; no cap raise or top-up is made here.
  - Relay 47.297 GiB free; 3.506 GiB slack after the build and the training; no new storage.
- Alternatives considered: building on the dev box (not possible: 30 GB RAM shared, no GPU, 15.1 GB of Pearson moments
  beside the 8 GB teacher); reusing DMR1 V1's statistics file (it holds other pairs); separate fold, alignment and
  averaging arms (not this round's question); training from U-FL's final (excluded by the brief).
- Expected upside: one controlled answer on whether merging a span's layers carries more of the teacher into each
  shared block than copying its first layer, at U-FL's structure, recipe and budget.
- Risks: one seed is exploratory; folding and permutation keep each layer's function but not the optimizer's
  trajectory, so the comparison is between two initialization methods, not a pure alignment ablation; the merged
  blocks may start far from every member (the step-0 diagnostics will show it, and set no threshold).
- Revisit when: the maintainer reviews `docs/stages/stage-1/depth_recurrence/UFL_MERGE.md` (section 12): the build
  grant first, then the training grant and its funding.

## 2026-12-18 (UTC) — U-FL-Merge review of f9e0acff: the build's takeover repaired, the dev-box archive plan, the dev box cleaned ($0); nothing granted

- Context: the maintainer's review of `f9e0acff` (2026-12-18) accepted `M-align-eq` and the fixed U-FL comparison, and
  asked for $0 repairs before the build: the build's `--resume`, the dev box's disk (storage space, not RAM; the
  build stays on one L40S) and four report wordings. A $50 top-up is planned after the review passes; it is not
  received and is not counted.
- Decision:
  - **Takeover**: `ufl_merge_build.py --resume` called `depth_margin_selection.driver.restore`, which restores
    `journals/*.json` and `inits/*.json` only: 0 files of this build's evidence from a directory and from an archive
    alike. It now calls `ufl_merge_build.take_over`: the existing relative-path takeover
    (`teacher_parent_initialization.train_driver.take_over`), the archive's manifest checked
    (`depth_merge.train_driver.resume_manifest_problems`: this kind, this arm, no plan, every file re-hashed), the
    earlier attempt's `report.json` / `failure.json` / `restored.json` left behind, and a FAILED report written on
    failure. Reuse stays by identity (`run`): COMPLETE ends without the teacher, ON_RELAY hands off, BUILT with a
    legal relay copy hands off, complete statistics are reused, unfinished statistics are recollected around the
    persisted pairs.
  - **Archive plan** (`ufl_merge_design.json :: storage.archive`; tool `relocate_dms_option_a.py --ufl-merge`, the
    2026-12-14 relocations' procedure): the merged init is fetched to the dev box after adoption (its relay copy stays,
    the training's input) and its relay copy is removed only after the training unit is COMPLETE and closed out (the
    tool checks the closeout); the final is fetched at the training's closeout and its relay copy removed once the
    local copy verifies; the statistics file stays on the relay. Relay: 43.502 GiB after the build, 3.506 GiB slack at
    the training's rotation peak, about 0.188 GiB kept after the closeout (11.386 GiB if nothing were archived). Dev
    box: 13.198 GiB at the peak, about 20.3 GiB left. The removal of these two relay copies waits for the maintainer's
    acceptance of the plan.
  - **Dev box**: cleaned within existing rules (`logs/maintenance/decisions.md`, same date): 3,222,810,624 B released,
    33.50 GiB free. No protected model, current checkpoint or valid evidence was touched.
  - Identities re-derived on the cuda device: unchanged (statistics `49934c47…`, checkpoint `b8e2f15f…`, session
    `457d5adb…`). The merge design is now `ec58e63b…` (storage section and status only); training design `04e0e962…`;
    design diff 293 leaves and projected plan diff 71 leaves, none outside the declared ones; quote and proposals
    regenerated live (2026-12-18T05:55:57Z: $21.359 left under the $1,415 cap, balance $21.358, no pod or volume).
  - Requests unchanged: build cap $3.00, ceiling $4.00, reserve $1.00; training cap and ceiling $38.00, reserve $1.00.
    A balance top-up does not raise the project cap: training stays $22.641 short under the $1,415 cap until the
    maintainer decides the cap.
- Alternatives considered: relocating U-FL's and R-FL's models to the dev box now (22.4 GiB: it would leave the shared
  disk too little room for this round's own 13.2 GiB, and the training already fits the relay); removing the init's
  relay copy after the first save point (it is every fresh attempt's input; the frozen training chain is not changed).
- Risks: the dev box is shared, so its free space can fall without this project; each fetch re-reads it and keeps a
  2 GiB reserve. Until the archive is executed the round's weights are on the relay only.
- Revisit when: the maintainer reviews `docs/stages/stage-1/depth_recurrence/UFL_MERGE.md` (section 12).

## 2026-12-18 (UTC) — U-FL-Merge review of ae00119e: the final's relay copy waits for its evaluation ($0); nothing granted

- Context: the maintainer's review of `ae00119e` (2026-12-18) accepted the build's takeover repair, the dev-box cleanup
  grounds, the local-first archive direction and the capacity and budget arithmetic. It asked for one $0 repair:
  `ufl_merge.archive_object()` gave only the init a retire gate. A real session can train the final, persist it, lose
  its evaluation and have its pod deleted; a later attempt's `final_record()` / `restore_final()` then still reads
  the final from the relay, so "no pod and a verified local copy" cannot license removing it. The planned $50 top-up
  is not received and is not counted; the cap is not raised.
- Decision:
  - `relocate_dms_option_a.py --ufl-merge final RUN --fetch` stays available as soon as the final's sealed record is
    secured, so the dev-box backup can come before the evaluation.
  - `--retire` asks `ufl_merge.retire_problems` (the init's gate unchanged, `training_closed_out`; the final's
    `final_evaluated`) before the re-hash, the tombstone and any relay call. The final's relay copy may go only when
    some `ufl_merge_train` session's closeout record (`runs/<run>/closeout/session_completion.json`, written by
    `depth_merge.session.completion` from `completion.session`) meets all of these:
    - it is COMPLETE with nothing unfinished;
    - it shows unit `depth_loop_ufl_merge_mse-s20260726`'s final as THIS `model.safetensors` sha256, with no problems;
    - it shows both modes' evaluation sets complete and bound to this unit, mode and sha256;
    - its grant names the same training plan (path and sha256) as the producing session's grant.

    That session may be the producing attempt or a later legal attempt that took the same final over. A COMPLETE
    record of another final, unit, arm or plan licenses nothing. The tool's existing checks then still apply.
  - Storage declarations corrected: `storage.archive.objects.final.fetch` / `relay_copy_removed` and
    `relay_holds.closeout`. The merge design is now `31b32cbc…` (storage section and status only); the training design
    is `b97e7fec…`. The design diff (293 leaves) and the projected plan diff (71 leaves) are unchanged, none outside the
    declared leaves. Identities were re-derived on cuda and are unchanged (statistics `49934c47…`, checkpoint
    `b8e2f15f…`, session `457d5adb…`). Quote and proposals were regenerated live at 2026-12-18T09:11:51Z: build
    `0a669ef5…`, training `377bc827…`. Only the storage wording and live readings moved: $21.359 left under the $1,415
    cap, balance $21.358, no pod or volume. Dev box 32.88 GiB free on the shared disk; this round's peak of 13.198 GiB
    still fits with its 2 GiB reserve.
  - Cleanup record clarified, no cleanup redone (`logs/maintenance/decisions.md`, same date): the four group figures
    are per-path and not additive; only the release, 3,222,810,624 B, is net.
  - Requests unchanged: build cap $3.00, ceiling $4.00, reserve $1.00; training cap and ceiling $38.00, reserve $1.00.
    Training stays $22.641 short under the cap until the maintainer decides it.
- Alternatives considered:
  - Gate the final on any COMPLETE closeout of the kind, as the init is gated. Refused: another final or plan would
    pass.
  - Require the producing attempt itself to be COMPLETE. Refused: a legal resume that evaluated the same final would
    never license the removal.
- Risks: a final whose evaluation never completes keeps its relay copy (7.47 GiB) until the maintainer decides. The
  permanent 0.188 GiB after closeout assumes the evaluation completes.
- Revisit when: the maintainer reviews `docs/stages/stage-1/depth_recurrence/UFL_MERGE.md` (section 12).

## 2026-12-18 (UTC) — Maintainer: review of 63b86106 passed; $50 top-up arrived; cap $1,415 -> $1,465; ufl_merge_build granted

- Decision (maintainer, review of `63b86106`):
  - The final's retire gate is accepted, and the earlier finding is closed.
  - The dev-box-first archive plan is accepted. The reviewed completion conditions and integrity checks are the
    ground for later removing this round's redundant init and final relay copies.
  - The maintainer topped the provider balance up by $50.
  - The project cumulative cap rises from $1,415 to $1,465. The build's and the training's own caps are unchanged.
- `ufl_merge_build` granted (`budget/approvals/dmr1_ufl_merge_build_grant.json`, the owner of the new cap: its
  `project_cumulative_cap_usd` is 1465 and `project_cap_before_usd` 1415):
  - Caps: $3.00 per session, $4.00 cumulative, $1.00 closeout reserve.
  - Resources: one secure L40S at no more than $1.11/h, in any suitable datacenter with stock; a container disk of at
    most 100 GB; the reviewed storage plan.
  - Work: the real teacher statistics, 20 alignments, equivalence checks, candidate build, save and reload, recurrent
    load, and relay verification and handoff. `M-align-eq` stays unchanged: no change to the calibration, spans,
    weight treatment, precision or merge rule.
  - Repair: engineering failures inside the cumulative budget are repaired and resumed, reusing verified statistics,
    pairs and build products. The session stops and reports if the budget is short or the method or resource caps
    would have to change.
  - Scope: the grant runs until the build, its adoption, the init's dev-box archive and the real training plan are
    done. `ufl_merge_train` is not issued; seed 20260726 only; no second seed; no merge into main.
- Ledger (`results/ledger_2026-12-18T0947Z.json`, read-only, 2026-12-18T09:47Z):
  - Billed and committed $1,393.641; balance $71.3585 ($21.3585 -> $71.3585: the top-up arrived, +$50.00); no pod, no
    volume.
  - Under the new cap: $71.359 left.
  - Relay: 40.219 GiB used, 47.297 GiB headroom.
- Checks before the issue:
  - The launcher's `budget --kind ufl_merge_build` is fundable with no problems ($4.00 ceiling, $0 spent).
  - A clean clone of `63b86106` passes the experiment's tests and `test_layer_merge` (47), and derives the kind's
    conditions with no pin problems.

## 2026-12-18 (UTC) — ufl_merge_build COMPLETE in two attempts ($1.2174); the merged init adopted and archived on the dev box; real training plan written; ufl_merge_train not issued

- Attempt 1, `ufl_merge_build_20261218_094817`: INCOMPLETE, $0.9927, 53.96 min. Pod `hrsnfh8e2fjuu4`, OC-AU-1,
  $1.09/h; deleted, the provider confirms it gone.
  - Done: the statistics (79 packed sequences, 231,242 positions, as designed) and all 20 alignments. 19 pairs were
    computed; 1->2 was DMR1 V1's persisted pair, reused because its inputs were the same, as registered. The
    statistics file `48cdb4f1…` was secured.
  - Failure: the statistics' relay verification found no `--work` directory (`runs/.../closeout/diagnosis.md`).
  - Repair: `main` creates `--work`; regression through `main` (commit `6aafe1b3`).
- Attempt 2, `ufl_merge_build_20261218_105258`: COMPLETE, $0.2247, 12.21 min. Pod `7es0amoi20bcw4`, US-MO-1,
  $1.09/h; deleted, the provider confirms it gone.
  - It took over attempt 1's evidence through the launcher's resume archive: 22 files, manifest without problems,
    attempt 1's report and failure left behind. No statistic or pair was recomputed. The statistics' relay copy (attempt
    1's upload) was found present and verified.
  - It ran the equivalence checks, built the candidate, saved, reloaded, ran the recurrent load, put the init and
    handed it off.
- Build total $1.2174 of the $4.00 ceiling (expected $1.44); every check passed:
  - Equivalence: 34 blocks, worst 2.48e-6 against 1e-4.
  - State and file: 178 tensors; the 24 outside the merged blocks equal U-FL's; all 11 tensors of each of the 14
    merged blocks differ from U-FL's; the config is U-FL's file.
  - Reload: Qwen3ForCausalLM, nothing missing or unexpected, finite logits, 2,003,851,776 parameters.
  - Recurrent load: 16 blocks on 36 logical layers, finite logits with and without cache.
  - Relay: the init uploaded, downloaded again and re-hashed, then handed off.
- Init:
  - `model.safetensors` `0cb46f99a7aeecfe…` (4,007,722,928 B); `config.json` `58e415c0…` (U-FL's).
  - Artifact digest `e7c526fd…`; execution digest `2b30bb0e…`.
  - Identities as derived before the build: statistics `49934c47…`, checkpoint `b8e2f15f…`.
  - Relay prefix `durable/stage1_depth_recurrence/depth_loop_ufl_merge_mse/init/e7c526fd510dd825`.
- Adopted at $0: `inits/UFLM/merge_record.json` `2da6aaea…` and `init_record.json` `c94a4c5e…`.
  - On the way, the dev-box CLI refused its own build: run as a script it digested `__main__.<name>`. The script now
    runs the package module, with a regression test.
  - Training design `afbe974b…`.
  - Real training plan `plans/training_plan_depth_loop_ufl_merge_mse.json` `c3fc2974…`. Against U-FL's plan it differs
    in 60 leaves, none outside the declared ones. Against the reviewed projection it differs in 28 leaves: 4
    placeholders filled, the projection marker removed, 19 fields of the real relay and handoff record, and 4 digests
    derived from the weights. Nothing else.
- Init archived on the dev box (`relocate_dms_option_a.py --ufl-merge init --fetch`, 297 s):
  - Every file re-hashed; structure checked on the meta device (178 BF16 tensors, 2,003,851,776 parameters, 16
    layers).
  - `storage/init_depth_loop_ufl_merge_mse.json` kept_on dev_box. The relay copy stays as the training's input; its
    retire waits for the training to close out.
- Quote regenerated live (2026-12-18T11:18:42Z):
  - Training unchanged: $27.34 expected, 1,869.9 driver minutes, $38.00 cap.
  - Funding: committed $1,394.8584, $70.1416 left under the $1,465 cap, balance $70.1489, no pod, no volume. The
    training's $39.00 with its reserve fits; the launcher's `budget --kind ufl_merge_train` is fundable with no
    problems.
  - Relay: 44.093 GiB used, 43.422 GiB headroom, 3.426 GiB slack at the training's rotation peak.
  - Dev box: 28.32 GiB free; 8.97 GiB to come; 19.35 GiB left at the peak.
  - Two quote double counts after the build were repaired: the init counted again on the relay (a negative slack), and
    the done stages counted again on the dev box. Both have tests.
- Not done: `ufl_merge_train` is neither granted nor issued, as the maintainer decided; seed 20260726 only.

## 2026-12-18 (UTC) — Maintainer: review of 0094f9d7 passed; ufl_merge_train granted; the real plan frozen

- Decision (maintainer, review of `0094f9d7`): the real merged init, its adoption, its dev-box archive and the real
  training plan are accepted.
  - Frozen: the plan `plans/training_plan_depth_loop_ufl_merge_mse.json` (`c3fc2974…`) and the init weights
    `0cb46f99…`.
  - Scope: one `M-align-eq` candidate on U-FL's fixed recurrent structure, recurrence + MSE, seed 20260726, 9,701
    steps, the registered evaluation protocol in both modes. U-FL is the direct comparator (its sealed results
    reused); R and V3-MSE-R are references.
- `ufl_merge_train` granted (`budget/approvals/dmr1_ufl_merge_train_grant.json`, arm `depth_loop_ufl_merge_mse`, bound
  to the plan's sha256, the init record `c94a4c5e…` and the unit order):
  - Caps: $38.00 per session and $38.00 cumulative over every attempt of the kind, plus a separate $1.00 closeout
    reserve.
  - Resources: one secure L40S at no more than $1.11/h in a suitable datacenter with stock; a container disk of at
    most 150 GB. The project cap stays $1,465.
  - Coverage: the arm's own engine checks (HF cache, vLLM, the shared-cache fault injection, as registered), the
    recovery training, checkpoint persistence and resumption, the final's persistence, both modes' evaluation, the
    result and the closeout.
  - Repair: engineering failures inside the science, the hardware and the cumulative cap are repaired and resumed,
    reusing verified checkpoints or the final; an interrupted evaluation continues from its final. The session stops
    and reports when the budget is short or the protocol or resource caps would have to change.
  - Storage: the dev box stays the long-term archive, with the existing rotation and the reviewed init and final
    retire gates.
  - Position: single seed, exploratory on a development-exposed evaluation set; no second seed, no baseline change, no
    merge into main.
- Two $0 record fixes asked for before the launch (commit `3e7d9f31`):
  - The strict real-plan diff against the 63b86106 sealed projection: 32 leaves, all from the build
    (`results/ufl_merge_plan_vs_projection.json`).
  - `used_after_closeout_gib` no longer adds the closeout holds to a reading that already holds the init.
- Live before the issue (2026-12-18T11:44:31Z): committed $1,394.8584, $70.1416 left under the $1,465 cap, balance
  $70.1489, no pod, no volume; the kind's envelope is $38.00 with $0 spent; `budget --kind ufl_merge_train` is fundable
  with no problems.

## 2026-12-18 (UTC) — FL-Next prepared at $0 (maintainer brief 2026-12-18); v3_mse_fl_next_train proposed, nothing granted

- Brief (maintainer 2026-12-18): finish U-FL-Merge as frozen; prepare, at $0, two arms that keep R-FL's and U-FL's kept
  layers and untrained weights and fill each deleted logical position with the NEXT kept layer's block
  (`depth_loop_rfl_next_mse`, `depth_loop_ufl_next_mse`), each compared with its original FL arm; train them together
  in one pair session only after U-FL-Merge's training, evaluation and closeout, the review of this preparation, a
  top-up and a new budget grant. Funding is a condition of the issue, not of the preparation.
- Proposed (`plans/proposal_v3_mse_fl_next_train.json`, `results/fl_next_quote.json`; NOT granted):
  - one pod, two secure L40S at no more than $1.11/h each, any datacenter with stock, Container Disk at most 200 GB
    (the FL pair's derived 146.2 GB peak plus margin; a single-arm attempt 150 GB), no network volume;
  - expected $55.43 (the FL pair's measured 1,479.81 billed minutes at $2.22/h plus 200 GB), per-session and
    cumulative cap $72.8696 over every attempt (the launcher's own pricing of 1,802.1 driver minutes), closeout reserve
    $1.00; a later attempt of one arm alone at most $36.0138 and what the cumulative cap leaves.
- Funding (read live 2026-12-18T18:58Z; nothing changed): cap $1,465, committed $1,403.188, $61.812 left, balance
  $62.19. U-FL-Merge kept apart: $8.00 incurred so far (inside the committed figure), $19.34 not yet incurred to its
  expected $27.34 ($30.00 to its $38.00 cap), its $1.00 reserve released at its closeout. This round needs $73.8696:
  short $31.07 after U-FL-Merge at its expected cost, $41.73 at its cap. Recommended: a $45 top-up and the project cap
  $1,465 -> $1,510, re-derived from U-FL-Merge's actual cost after its closeout.
- Storage (read live 2026-12-18T18:59Z): after U-FL-Merge's closeout the relay has 46.96 GiB of headroom; the pair
  needs 59.49 GiB (short 12.53 GiB). Proposed: the two FL finals (14.93 GiB, protected) moved to the dev box by a
  verified relocation (2.40 GiB of slack), which needs the maintainer's approval; the dev box then has 1.60 GiB left at
  the evidence bounds (below its 2 GiB reserve). No relay object of U-FL-Merge is touched by this preparation.

## 2026-12-19 (UTC) — FL-Next revision prepared at $0 (maintainer revision of 12d4bf9c); still nothing granted

- Maintainer (2026-12-19): the science of both FL-Next arms is ACCEPTED (each arm's original kept teacher layers and
  untrained weights, only the next-kept fill; 16 parameter blocks, 36 logical layers; MSE at logical position p
  against teacher layer p). Both arms stay. They run as one pair after U-FL-Merge's training, both-mode evaluation
  and closeout. Funding does not hold back the $0 preparation. Five $0 items were asked for before any top-up:
  1. clean the dev box and keep its 2 GiB margin;
  2. implement and validate the relocation of the two FL finals;
  3. keep the frozen pins valid through a verified relocation;
  4. make the quote phase-aware;
  5. add the pre-issue checks and the complete commands.

  The direction "R-FL's and U-FL's finals kept on the dev box for the pair's relay room" is accepted. Their relay
  copies go only after this revision's review, U-FL-Merge's complete closeout with no pod, and the local verification
  and retention record.
- Done (commit on research/reasoning-inheritance; no paid session issued, nothing granted, the project cap untouched):
  - Dev box: this preparation's two temporary clones and one duplicate readback cache were removed, freeing 1.023 GiB
    net (df). Historical scratch was audited for consumers, canonical copies and unique evidence, and kept
    (`storage/fl_next_dev_box_cleanup.json`).
  - Relocation: `relocate_dms_option_a.py --fl-next-final ARM` (`fl_next.relocation_object`): the full sealed
    manifest, identity bound to the sealed `final.json` and the pinned FL result, a fetch gate (the dev-box plan) and a
    retire gate (the kind's grant and U-FL-Merge COMPLETE). A read-only dry run found both relay copies as recorded.
    Nothing has been fetched or retired.
  - Pins: `artifact_location.pinned_record_holds`. A retention import holds through verified relocation steps of the
    same final only. This is used by `fl_next` and by U-FL-Merge's design pin of U-FL's record. The kind conditions of
    U-FL-Merge are unchanged (54f81f31, 17 items) and its plan c3fc2974 re-derives.
  - Quote: the live state plus only the writes and releases still to come:
    - releases on the relay are counted per object, with shared objects kept;
    - after U-FL-Merge's closeout, funding reads its actual cost, the live project cap and the balance;
    - the planning cases are labelled as planning.
  - Pre-issue checks: `Variant.issue_checks`, recorded beside the artifact. U-FL-Merge complete, no pod (read from the
    unfiltered pod listing), each arm bound, relay room now, the dev-box plan's 2 GiB, funding. The commands carry
    `--gpu-count 2` and were parsed through the real entry points. A real `issue --dry-run` refused at $0 with four
    reasons: U-FL-Merge running, its pod, relay room, funding.
- Live (2026-12-19T07:35Z, read-only):
  - Funding: cap $1,465; committed $1,417.1678; $47.8322 left; balance $48.21; U-FL-Merge's watchdog accrual
    $21.58.
  - Planning: short $31.07 to $41.73 against the cap and $31.42 to $42.08 against the balance. Recommended: a $45
    top-up and the cap raised to $1,510.
  - Relay: 2.40 GiB of slack at the pair's peak once the FL finals have moved; 12.53 GiB short without the move.
  - Dev box: the lowest remaining stage keeps 2.358 GiB (reserve 2 GiB).

## 2026-12-19 (UTC) — FL-Next second revision at $0: pre-issue checks on the real attempt; still nothing granted

- Maintainer (2026-12-19, review of 4430fca9), accepted:
  - the science and both real plans, unchanged;
  - the dev-box cleanup;
  - the two FL finals' relocation entry;
  - the pin checks through a relocation;
  - the first launch's quote and its six checks.

  The 2 GiB margin stays. The tool_pool duplicate stays as it is (no hard link). The worktree's freed bytes go into
  the cleanup record (done: 418,017,280 B; 1,516,777,472 B in all).

  Asked for at $0: the readiness checks must use the attempt being issued, not the first one:
  1. Funding per attempt: the requested cap, the arm, the resume source and the cumulative remainder, through the
     existing envelope, available, attempt and reserve checks.
  2. The relay from the legal save points and final already held, with the remaining rotation only.
  3. Evidence room per arm: one arm done does not close the pair.
  4. The real `issue --arm --resume-from --dry-run` path.
  5. The shell commands in the report.
- Done (no paid session granted or issued; the project cap untouched; the funding plan stays a $45 top-up and the
  cap raised to $1,510):
  - The issuer passes this attempt's context to `issue_checks(arm, request)`: hard cap, resume, grant, envelope,
    live position.
    - Funding uses `session_terms`, `reserve_problems`, `funding_problems` and `session.attempt`.
    - The relay is checked through `relay_basis`: `relay_state` read-only, `training_relay_need` from that state,
      and the resume basis (record, pair release, same save-point files). It never removes anything.
    - The dev box uses `arms_done`, completion per arm.
    - A seventh check, `resume_basis`, is added.
  - Review's counterexample: cap $1,510, U-FL-Merge at $27.34, first attempt $30. That leaves $42.8696 of the kind
    and $57.8016 of the project; a one-arm resume at $36.01 + $1.
    - Before: refused (need $73.8696, short $16.07).
    - After: passes through the real issue entry.
  - Resume with a held save point at step 4,416: the relay need is 20.50 GiB (it was 40.00 GiB from an empty state).
  - A done, B still to come: B's 1.5 GiB evidence is reserved (it was 0).
  - The report's shell commands now export PYTHONPATH and use shell variables. They were checked by `bash -n` and by
    running the $0 entries.

## 2026-12-19 (UTC) — FL-Next: the maintainer's full execution authorization; the last $0 fix (a relay newer than the archived evidence)

- Maintainer (2026-12-19, review of adce2008), accepted: the per-attempt funding check, the remaining rotation from
  what the relay holds, the evidence room per arm and the command fixes. The scientific configuration, both real
  plans, the relocation plan and the budget scope are unchanged.
- Authorized, in this order, once the $0 fix below has passed every existing check:
  1. U-FL-Merge closes out completely (training, both-mode evaluation, closeout, archive) and the account holds no
     pod.
  2. The main tree is fast-forwarded once Merge's launcher has exited. A read-only check confirms the $45 top-up has
     arrived. The project cap $1,465 -> $1,510 and the kind's grant are recorded.
  3. A re-quote from Merge's actual cost and the storage now.
  4. The two FL finals are downloaded, verified and registered: R-FL 30cf7115..., U-FL ae09d277.... Each needs the
     full manifest, a per-file re-hash, the structure check and the retention record. Their relay copies are then
     removed under the existing gates; the models, identities and evidence stay.
  5. The seven pre-issue checks, the real dry runs, and the session's bindings frozen.
  6. The pair session is issued and launched; both arms' evaluations, the evidence and the resource closeout follow.

  The kind `v3_mse_fl_next_train`:
  - expected $55.43;
  - cap $72.8696 per session and across every attempt;
  - reserve $1.00;
  - caps rounded down to the cent;
  - a one-arm resume at most $36.0138 and within what the cumulative ceiling and the funds leave;
  - retries, repairs and resumes never reset the ceiling or raise the project cap.

  Scope: the two arms only, seed 20260726, 9,701 steps each, both modes. Hardware and storage:
  - first session: one secure pod with two L40S, each at most $1.11/h (the pod at most $2.22/h), any datacenter
    with stock, at most 200 GB of Container Disk;
  - a one-arm resume: one L40S and at most 150 GB;
  - no network volume, no HF storage purchase, no second seed, no retraining or re-evaluation of sealed comparators;
  - the new finals stay on the relay; the dev box keeps 2 GiB at every write; the tool_pool duplicate is unchanged.

  Engineering failures inside this scope and budget are repaired and resumed from a legal checkpoint or final. Any
  change of science, cap, storage or hardware stops the new action and is reported.
- The last $0 fix, done:
  - The issue: `_resume_basis_problems` demanded the archived evidence's step on the relay. It refused a resume the
    protocol supports: evidence through 4,416, and the relay holding a complete, legal 5,520 of the same resume
    identity, with 4,416 rotated away.
  - The fix: the check now takes the save point the pod's restore would take (`train_driver.restore_savepoint`:
    the latest listed save point whose files the relay holds whole). It must be at the evidence's step or later,
    and pass `_listed_problem`:
    - this arm's and unit's planned step;
    - verified;
    - LFS sha256 equal to the record's;
    - every small file's content probed (`published_check`).
  - Identity: at the same step it must hold the evidence's files; at a later step, the evidence's
    `resume_identity.json` (`reclaim_superseded`'s rule). It writes no evidence and removes nothing.
  - Result: before (adce2008) refused; after, it passes, the relay need is 20.50 GiB, and the pod's restore takes
    5,520. A newer save point of another resume identity, incomplete, unreadable, unplanned or with other LFS bytes
    is refused, including through the real `issue --arm --resume-from --dry-run`.
  - Tests: test_fl_next.py 51 passed (7 new); 4 mutations caught; depth_recurrence 297 passed.

## 2026-12-19 (UTC) — FL-Next: the check and the real restore agree (maintainer review of 5ef62f2f); authorization unchanged

- Maintainer: 5ef62f2f is accepted. An independent review reproduced two disagreements in the same restore flow; they
  are fixed locally at $0, with the science, plans, budget scope and the earlier execution authorization unchanged.
  1. Capacity used a bad newer save point. Evidence through 7,728; the relay holds a legal 7,728 and an 8,832 with
     its LFS objects right but one small file's content wrong.
     - Before: `relay_state` counted both, so the need was 8.47 GiB, while the restore takes 7,728 (20.50 GiB
       needed, about 12.03 GiB under-asked).
     - After: `relay_state(content=...)` (`session.restorable_content`, `published_check`) counts only what a restore
       can take. The pre-issue check and the launch gate's `relay_room` both ask 20.50 GiB.
     - The bad object stays in the live use: it advances no step, cuts no later upload and earns no early removal
       credit.
  2. The check's choice differed from the restore's. Evidence through 4,416; the relay holds a legal 4,416 and a
     complete, unplanned 5,000.
     - Before: the check skipped 5,000 and passed, while `restore_savepoint` takes 5,000.
     - After: the check uses the restore's own selection, `train_driver.savepoint_choice` (the side-effect-free half
       of `restore_savepoint`, extracted unchanged). It passes only when THAT save point is:
       - at or after the evidence's step;
       - legal (`_listed_problem`);
       - the same run.
       A complete but illegal candidate the pod would take refuses; no fallback is assumed.
- Verified:
  - test_fl_next.py: 56 passed (5 new, including the invariant "a pass means the restore's choice was accepted").
    The 4,416-evidence / legal-5,520 resume still passes. Five mutations, each caught.
  - Affected suites: 443 passed. One existing test's `relay_state` stub took the new keyword.
  - The probe stand-in now reports only what the relay holds at a prefix.
  - Nothing is removed and no evidence is rewritten by a check; the real restore still downloads and re-hashes before
    it adopts.

## 2026-12-19 (UTC) — U-FL-Merge COMPLETE (ufl_merge_train_20261218_114503, $26.7984); archived; no pod

- The session ran its whole plan in one attempt:
  - its engine check PASSED;
  - 9,701 steps;
  - the final was durable 10:43:34Z;
  - thinking evaluation 10:43-11:41Z, non-thinking evaluation 11:41-11:51Z;
  - ALL_DONE 11:51:08Z.
  The pod was deleted at 11:54:43Z and the provider confirms it gone; the watchdog ended "pod_gone".
- Closeout: outcome COMPLETE (products secured: 123 files, each sha256 equal to the pod's listing); session completion
  COMPLETE with nothing unfinished.
- Money: $26.7984 all-in (GPU $26.3028 at $1.09/h, disk $0.4955 for 150 GB, 1,447.86 min) of the $38.00 granted.
  With the two builds ($1.2174) the round cost $28.0158. The kind's ceiling is closed by its completion.
- Result (`results/ufl_merge_result.json`, the frozen analysis): the 570-item static fluid core, paired, with a 95%
  group bootstrap.
  - Thinking: 72 vs U-FL 146 (-12.98 pp [-16.52, -9.47]) and R 120 (-8.42 pp [-11.46, -5.46]).
  - Non-thinking: 72 vs U-FL 141 (-12.11 pp [-15.87, -8.33]) and R 97 (-4.39 pp [-7.21, -1.58]).
  - Single seed, exploratory; R stays the baseline.
- Archive, under the approved gates:
  - The final 0a14ff10... was fetched to the dev box and verified, then its relay copy was retired (tombstone first;
    0 paths left; local re-hash equal).
  - The init's relay copy was retired the same way.
  - The statistics file stays on the relay.
  - Live after the archive (12:09:11Z): no pod, no volume, committed $1,421.6569, cap $1,465, balance $93.35.

## 2026-12-19 (UTC) — FL-Next: top-up verified, project cap $1,510 and the kind's grant recorded (maintainer's execution authorization)

- Top-up (read-only, 12:09:11Z): balance $93.35, $50.23 above the $43.12 the provider's billing leaves from the
  08:21Z reading. The $45 top-up has arrived.
- Re-quote (12:11Z, ACTUAL basis):
  - U-FL-Merge's ledger cost is $26.7984. Committed $1,421.6569; under the $1,465 cap, $43.34 remains, $30.53 short
    of the round's $73.8696.
  - The balance covers the need.
  - Relay: 47.09 GiB of headroom now; 2.53 GiB of slack at the pair's peak once the two FL finals move.
  - Dev box: the lowest remaining stage is 3.126 GiB.
- Recorded from the maintainer's decision (`budget/approvals/dmr1_v3_mse_fl_next_train_grant.json`, written by
  `launch.py grant` from the re-quoted proposal):
  - the project cap $1,465 -> $1,510;
  - the kind `v3_mse_fl_next_train`: expected $55.43; $72.8696 per session and cumulative; reserve $1.00; each arm
    alone at most $36.0138;
  - hardware: 2 x L40S at most $1.11/h each, gpu_count_max 2;
  - granted at f1d2a595.

## 2026-12-19 (UTC) — FL-Next: the two FL finals relocated to the dev box (approved), relay copies retired

- `relocate_dms_option_a.py --fl-next-final {depth_loop_rfl_mse,depth_loop_ufl_mse}`: a dry run, `--fetch` (12:18-12:38Z,
  603 s and 598 s), then `--retire` (12:40:19Z, 12:41:47Z). The steps are recorded in
  `storage/relocation_fl_next.json`; the tombstones are `relay_fl_next_<arm>_final_*`.
- Each final:
  - the full sealed manifest (4 files) was re-hashed on the dev box and equals the sealed record;
  - its safetensors header and one tensor were read back;
  - the structure check passed: `RecurrentDepthForCausalLM`, 2,003,851,776 F32 parameters, 36 logical layers, none
    missing, extra or misshaped;
  - its retention record now names the dev box (`finals_depth_loop_{rfl,ufl}_mse.json`);
  - the relay copy was removed after the tombstone, with 0 paths left and the local re-hash equal.
- Places:
  - R-FL 30cf7115...: `~/aad-artifacts/stage1_depth_recurrence/depth_loop_rfl_mse-s20260726/final/30cf71155f6c8c3a`;
  - U-FL ae09d277...: `.../depth_loop_ufl_mse-s20260726/final/ae09d2776e6b1a29`.
  The models, their identities and their evidence are unchanged.
- Every pin of the FL-Next and U-FL-Merge designs holds through the verified chain (`pin_problems` empty;
  `fl_next.py check` ok). The dev box keeps 4.59 GiB; the pair's evidence bound (1.5 GiB) still leaves more than
  2 GiB.
- Tests: the relocation fixtures now start from the pinned bytes recovered from git history. test_fl_next,
  test_ufl_merge and test_artifact_location: 98 passed.

## 2026-12-19 (UTC) — FL-Next pair session issued and launched (v3_mse_fl_next_train_20261219_124641)

- Issued at $72.86 (the cap $72.8696 rounded down to the cent; expected $55.43): 1,801.8 driver minutes, hard
  terminate 1,943.9 min, 200 GB Container Disk. The seven pre-issue checks passed again in the issuer, recorded in
  `governance/readiness.json`. Session commit 5dcafc2e; bundle aad_autoinit_5dcafc2e.bundle.
- Real dry runs passed every gate:
  - 2 x L40S at no more than $2.22/h, quoted $2.18/h;
  - all-in $72.8578 inside $72.86;
  - the relay accepted 59.49 GiB;
  - the evidence room held;
  - one GPU per arm.
- Launched 12:50:48Z: pod nffoa0jov81h9r at $2.18/h; watchdog hard 1,944 min ($71.92); setup done 12:55:55Z.
  - Both arms' own engine checks PASSED (U-FL-Next 13:00:10Z, R-FL-Next 13:00:15Z): HF cache and vLLM equal to the
    unrolled control, the shared-cache fault detected, every logical layer's cache entries right.
  - The pair was released at 13:00:30Z; both train at about 8.3 s/step.

## 2026-12-20 (UTC) — FL-Next COMPLETE (v3_mse_fl_next_train_20261219_124641, $53.6149): no overall gain from the next-kept fill (single seed)

- Session: one attempt, the whole plan, both arms on one pod (one L40S each).
  - Both engine checks PASS; 9,701 steps each (U-FL-Next trained 11:25:00Z, R-FL-Next 11:37:05Z).
  - Finals durable on the relay (11:26:30Z, 11:38:40Z): R-FL-Next 3ebf4979..., U-FL-Next b152b15e...; they stay
    there as planned. Each arm's 8 save points (1,104-8,832) were removed after the next handoff, verified absent.
  - Thinking and non-thinking evaluations for both arms; ALL_DONE 13:06:46Z.
  - The pod nffoa0jov81h9r was deleted at 13:08:07Z, the provider confirms it gone; the watchdog ended `pod_gone`.
    The closeout's reconciliation and a direct listing read 0 pods and 0 network volumes.
- Closeout: outcome COMPLETE (269 files secured, each sha256 equal to the pod's final listing). Evidence copied into
  `runs/<run>/evidence` in the pair layout (54 files).
- Money: $53.6149 all-in (GPU $52.9499 at $2.18/h, disk $0.6650 for 200 GB, 1,457.34 min); expected $55.43,
  authorized $72.86. The project cap stays $1,510.
- Result (`results/fl_next_result.json` by `fl_next_result.py`, the frozen analysis; the 570-item static fluid core,
  paired, 95% group bootstrap over 558 groups):
  - R-FL-Next against R-FL: thinking 108 vs 144, -6.32 pp [-9.74, -2.84]; non-thinking 113 vs 145, -5.61 pp
    [-9.40, -1.76].
  - U-FL-Next against U-FL: thinking 135 vs 146, -1.93 pp [-5.63, +1.76]; non-thinking 131 vs 141, -1.75 pp
    [-5.46, +1.93] (not distinguished; not equivalence).
  - Beside R (120 / 97): R-FL-Next -2.11 / +2.81 pp (both intervals include 0); U-FL-Next +2.63 pp [-1.04, +6.24]
    / +5.96 pp [+2.47, +9.47].
  - Thinking mode: by correct items lost, both arms' largest drop is in inductive rule discovery (-16, -12).
    Non-thinking, each arm apart: R-FL-Next deduction -13, compositional -12, inductive -7; U-FL-Next compositional
    -10, inductive -8, deduction +12. No common mechanism is claimed.
  - Validation (teacher-forced, diagnostic): from step 1,212 to 9,701 every node is above the original arm's. Step 0
    apart: hidden MSE R-FL-Next 6.40 vs R-FL 253,146; U-FL-Next 124,163 vs U-FL 267.47.
  (Wording of these two items and of the heading revised 2026-12-20 at the maintainer's review; see that entry.)
  - Single seed, exploratory: no winner, threshold or second seed; R stays the Stage 1 depth baseline; not merged to
    main.

## 2026-12-20 (UTC) — FL-Next accepted at review; the report's wording scoped ($0); no second seed, Next does not replace the current fill

- Context: the maintainer reviewed FL-Next (`FL_NEXT.md`, `results/fl_next_result.json`, commit df1c87e3).
- Decision:
  - Accepted: the training's execution, the main results, the evaluation binding and the resource closeout. The two
    fixes from the review of 5ef62f2f (the fourth revision: the pre-issue check accepts only the save point the real
    restore takes, and the relay capacity need is computed from that save point's remaining rotation) are confirmed
    in the code that issued; those issues are closed.
  - A $0 wording revision only (no retraining, re-evaluation, GPU diagnostic or full core rerun), in `FL_NEXT.md`
    (section 13.3) and every summary of it:
    1. the conclusion is scoped: under this seed, the fixed recovery budget and the recurrence + MSE recipe, the
       next-kept fill showed no overall gain; R-FL-Next fell below R-FL in both modes; U-FL-Next's point estimate is
       slightly lower, its difference not distinguished from zero, which is no proof of equivalence. Single seed,
       development-exposed eval-set-1, item-group bootstrap at fixed checkpoints, no training randomness, no
       multiplicity correction; never widened to "the next-kept fill is generally worse";
    2. "both arms lose most in inductive rule discovery" holds in thinking mode only (by correct items lost);
       non-thinking is described per arm; no common mechanism;
    3. decode speed: "the recorded median per-turn decode rates are close" (thinking 7.60 vs 7.42, 8.48 vs 8.45;
       non-thinking 19.54 vs 19.69, 19.68 vs 19.99 token/s); not speed equivalence, not task throughput;
    4. validation keeps "steps 1,212 to 9,701"; step 0 is listed apart (hidden MSE 6.40 vs 253,146; 124,163 vs
       267.47): a lower initial hidden MSE does not guarantee better final reasoning under the same budget; not
       attributed to T6 alone, and the initial anomaly is not claimed to have had no effect;
    5. generation: fewer tokens are reported beside more degeneration stops and the accuracy results, with the
       right-censoring note; fewer tokens are not called an efficiency gain.
  - Research priority: no second seed; the next-kept fill does not replace the current schemes. This neither confirms
    U-FL-Next equivalent to U-FL nor proves the next-kept fill generally worse than the previous-kept fill.
  - R stays the Stage 1 depth baseline; Stage 1 stays OPEN. The finals, inits and evidence stay as registered. The
    grant's remaining $19.2547 starts no new work. Not merged to main; the next research decision is the maintainer's.
- Alternatives considered: a second seed, or retraining / re-evaluating to settle U-FL-Next against U-FL; not chosen
  (research priority).
- Expected upside: the record states what one seed under one budget and recipe shows, no more.
- Risks: U-FL-Next against U-FL stays unresolved at one seed.
- Revisit when: the maintainer's next research decision.

## 2026-12-20 (UTC) — FL-Next closed; the layer-selection and fill-rule exploration ends; U-FL's second training seed prepared at $0 (READY_FOR_REVIEW)

- Context: the maintainer accepted 4aefc215's five wording revisions and closed FL-Next (no more wording, training,
  evaluation or diagnostics for it), then decided the next work.
- Decision (maintainer, 2026-12-20; the full text is `ufl_training_design_s20260801.json :: training.seed_decision`):
  - The current depth layer-selection and fill-rule exploration ends: no new kept-layer search, no seed for R-FL-Next
    or U-FL-Next. A research-priority decision, never "selection is proven irrelevant", "every selection is
    equivalent" or "uniform selection is best". The earlier "no second seed" of FL-Next stands; for U-FL the FL round's
    2026-12-17 "no second seed for now" is superseded by this decision.
  - Next: the original U-FL (`depth_loop_ufl_mse`: uniform selection, previous-kept fill, the untrained copy init,
    recurrence + MSE) trained at the second seed of the registered order, 20260801, from its sealed untrained init
    (the same bytes and relay object), the full 9,701 steps, both evaluation modes, registered apart from seed
    20260726; seed 1's plan, results and evidence untouched; the init not rebuilt. The recipe, data, pack, packing,
    attention, budget, optimizer, schedule, precision, freezing, monitor and evaluation protocol are U-FL's. The training
    seed acts through the existing mechanism; the evaluation's randomness keeps its protocol.
  - R stays the historical comparison baseline; Stage 1 stays OPEN. Only U-FL's one new seed: no new training of R,
    R-FL, V3-MSE-R, Next or Merge, no third seed. Paid execution needs its own authorization after this preparation's
    review. FL-Next's remaining $19.2547 does not fund it.
- Prepared at $0 (`docs/stages/stage-1/depth_recurrence/UFL_SEED2.md`):
  - design `configs/stages/stage-1/depth_recurrence/ufl_training_design_s20260801.json`, registered in
    `depth_merge.common.EXTRA_DESIGNS` for `depth_loop_ufl_mse` (R's second seed's mechanism); its diff from the FL
    design: 152 leaves, all under the allowed keys, the arm differing only by its seeds;
  - plan `plans/training_plan_depth_loop_ufl_mse_s20260801.json` (`a7bd7476...`): 42 of 590 leaves differ from seed 1's
    frozen plan, all the seed and what it derives; the unit's config differs in `seed`, `run_name`, `out_dir` alone;
  - the seed's effects read from the trainer and the sealed pack (`results/ufl_s2_seed_effects.json`): the per-epoch
    order of the 6,467 packed sequences, the one sequence the last step reads from a fourth epoch (exposure -889
    supervised tokens) and the validation order (the state probe's two sequences); the pack, its packing and the
    evaluation's sampling seeds are unchanged; the gradient monitor's fixed batches are seed 1's steps 0 and 4,850;
  - the kind `v3_mse_ufl_train_s20260801` (one L40S, `kind_designs`, its own finals record and dev-box archive,
    eight pre-issue checks `ufl_seed2.ready_for_issue`); `relocate_dms_option_a.py --ufl-s2-final RUN_ID`;
  - the analysis frozen (both seeds per mode, their mean and paired difference with items' two seeds resampled
    together, R at both seeds beside, V3-MSE-R at seed 20260726; descriptive, no multiplicity correction);
  - quote (live 2026-12-20T19:17Z): expected $27.86; $36.1008 per session and cumulative; reserve $1.00; one L40S at
    most $1.11/h, 150 GB; need $37.1008 against $34.7209 left under the $1,510 cap (short $2.3799; proposal: cap
    $1,515) and a $39.7282 balance (sufficient); relay 40.00 GiB needed of 47.02 GiB; dev box peak 8.97 GiB of 42.13
    GiB free; no cleanup needed;
  - real entries at $0: `budget`; `issue --dry-run` refused at $36.10 by the cap's remainder and passed at $33.72 (a
    scratch artifact); `launch --dry-run` passed every precheck up to the session-commit gate (no resource created);
    the study's gates read-only (`results/ufl_s2_dry_runs.json`).
- Alternatives considered: issuing at the $33.72 the cap leaves now (feasible, but the training deadline keeps 1.48 h
  over the slowest measured training instead of 3.5 h); a top-up (not needed: the balance covers the need).
- Expected upside: a second draw of the U-FL recipe at a fixed budget, reported beside the first, to read its
  repeatability descriptively.
- Risks: two seeds do not characterize training randomness; the seed-2 model's generation lengths are unknown until
  its evaluation (the bound is 1.5 x the longest measured evaluation).
- Revisit when: the maintainer's review of the preparation (grant, cap, archive plan).

## 2026-12-21 (UTC) — U-FL seed 2 accepted at review; the resume command's plan binding fixed ($0); execution authorized

- Context: the maintainer reviewed 9b77509f (the seed-2 preparation) and accepted its science design, the real
  training plan, the analysis scope and the storage plan.
- Found at review: the `resume` template's `stage-resume` carried no `--arm`, so the archive's real
  `resume_manifest.json` held `arm: null, plan: null` and the pod skipped the archived plan's sha256 check.
- Decision (maintainer, 2026-12-21):
  - $0 fix first: `stage-resume --arm depth_loop_ufl_mse` in the template; a targeted test through the real archive
    chain (the manifest names the arm and the seed-2 plan's path and sha256; after the takeover the pod's real check
    passes the seed-2 plan and refuses another); no core or broad suite. The quote's "only a late failure resumes
    inside what is left" is replaced by: a later attempt is judged afresh from the actual spend, the legal resume
    position and the training and evaluation still to do (the attempt algorithm unchanged).
  - Funding: the project cap $1,510 -> $1,515; no top-up at the current balance.
  - Grant `v3_mse_ufl_train_s20260801`: the original U-FL at seed 20260801 from the sealed untrained init, the full
    9,701 steps, this session's engine check and both modes' full evaluation under the original protocol; expected
    $27.86; $36.1008 per session and cumulative over every attempt; $1.00 teardown reserve that is never training
    money; one secure L40S at most $1.11/h in any datacenter with stock; at most 150 GB Container Disk; no network
    volume, no HF storage purchase, no disk or hardware change of its own accord. FL-Next's remainder does not fund it.
    The issued amount is what the entry computes as available (the full plan: $36.10); the driver limit and the
    training deadline are derived from it; the funding and feasibility checks stay.
  - Inside the cumulative budget, ordinary engineering failures are diagnosed, minimally fixed and continued; an
    interrupted training or evaluation resumes through the registered resume path, reusing this seed's products; a
    unit with a complete valid result is not rerun. No third seed, no seed change, no change of plan on interim
    results. Report only for a larger budget, a science or hardware change, or unknown resource or billing state.
  - Storage: the final's dev-box archive plan accepted (the init stays on the relay; after both modes' evaluation and
    a complete closeout, the final is fetched to the dev box with full re-hash, read-back, structure check and
    retention record; with no pod and every deletion gate passing, a tombstone first, then its relay copy removed and
    re-checked). Seed 1's model and evidence are kept; no other model is cleaned to start.
  - R stays the historical comparison baseline; Stage 1 stays OPEN; the research branch is not merged to main.
- Done at $0 (this entry's commit): the template passes `--arm`; the issuer's resume check reads the manifest from the
  staged archive itself (at the record's sha256) and refuses one without this arm or the seed-2 plan
  (`ufl_seed2.archive_manifest_problems`); `test_ufl_seed2.py` gains the real-chain test (25 tests); the quote's and
  proposal's resume wording replaced (the quote's readings unchanged).
- Next: the live re-read of funding, price and storage, the grant (cap $1,515), the real pre-issue checks, then issue,
  session commit, bundle, launch, evaluation, closeout and the final's archive.
- Granted 2026-12-21 (`budget/approvals/dmr1_v3_mse_ufl_train_s20260801_grant.json`, at da3c574e): project cap
  $1,515; ceiling and per-session cap $36.1008; reserve $1.00. Live re-read 05:46-05:48Z: committed $1,475.2791,
  $39.7209 left under $1,515, balance $39.7282, no pod or volume; L40S secure $1.09/h (stock Low in five
  datacenters); relay 40.00 GiB needed of 47.02 GiB; dev box 42.07 GiB free (8.97 GiB peak). Readiness: all eight
  checks pass. The entry's available cap: $36.10 (binding: the per-session cap), driver 1,773.9 min. `issue --dry-run`
  at $36.10 passed; `launch --dry-run` passed every precheck to the session-commit gate.

## 2026-12-21 (UTC) — U-FL seed 2, attempt 1 (v3_mse_ufl_train_s20260801_20261221_054945): engine validation FAIL before training, $0.2301

- Issued at $36.10 (the entry's available cap); session commit 607e11ac; pod 1 x L40S at $1.09/h in US-MO-1; setup
  2.1 min; the session's engine validation failed `vllm_generation` (recurrent top-1 0.6094 against the control's
  0.6484 - 0.02); nothing trained; pod deleted after 12.43 min, $0.2301; 0 pods, 0 volumes.
- Diagnosis (`runs/.../closeout/diagnosis.md`; wording corrected 2026-12-22 on the maintainer's review): in
  `vllm_generation` vLLM generates the recurrent and the unrolled model's continuations and HF re-scores them (HF
  generates none). Seed 1's PASS on the same init had the same two figures swapped: the two sessions' generated token
  sequences are the same, exchanged between the engines, under equal bindings (the recorded log-probabilities of one
  matched pair differ by up to 2.3e-5, so not bit-identical outputs). Under the fixed recorded configuration vLLM's
  continuations varied across sessions, and the relative gate is sensitive to which continuations were generated (the
  spread 0.039 is wider than the 0.02 slack). Withdrawn as beyond the measurements: "not a code defect" and the
  near-uniform init as the cause. The registered gate unchanged.
- Repair inside the grant (the maintainer's 2026-12-21 repair scope): one retry under the unchanged gate, a fresh
  artifact at what the kind's ceiling leaves (nothing trained: a fresh start); a second FAIL of the same form stops
  the session for the maintainer (this round's rule, not a standing one). Raised, not changed: scoring both engines
  along one common continuation.
- Also at $0: `ufl_seed2_result.py` (the frozen analysis, on the existing readers; `v3_mse_result.decoding` and
  `kv_cache` take the unit's seed); smoke-tested on the sealed units with seed 1 standing in for seed 2.

## 2026-12-21 (UTC) — U-FL seed 2, attempt 2 (v3_mse_ufl_train_s20260801_20261221_060914) issued and launched

- Issued at $35.87 (the entry's available cap: binding, what the kind's $36.1008 ceiling leaves after attempt 1's
  $0.2301), driver 1,762.3 min, a fresh start (nothing trained); readiness: all eight checks pass; session commit
  ba037985; pod `wk42q82fbn1ly9` 1 x L40S at $1.09/h in US-MO-1; setup 2.1 min.
- Engine validation PASS under the unchanged gate (recurrent top-1 0.7500 / |dlogp| 0.4332, control 0.6094 /
  0.5190): a third greedy continuation in three runs of the check on this init (attempt 1's diagnosis, amended).
- Training from 06:20:49Z; step-0 validation hidden-state MSE 267.470343, seed 1's value (the same init and the same
  64 validation sequences); step 10 at 8.46 s.

## 2026-12-22 (UTC) — U-FL seed 2 COMPLETE (v3_mse_ufl_train_s20260801_20261221_060914, $28.2941; kind total $28.5242); final archived on the dev box, relay copy retired; no pod, no volume

- Training 9,701 steps in one segment (06:20:49Z to 05:49:02Z, 84,472.7 s, median 8.47 s/step, peak 40.79 GiB; no
  nonfinite step, no OOM); the final put, re-downloaded and re-hashed on the relay at 05:50:19Z. Save points (wording
  corrected 2026-12-22): one held in the steady state; two briefly at each handoff, the old one deleted once the new
  one was verified; all eight (1,104-8,832) removed that way, each removal verified. Both modes evaluated; ALL_DONE; pod deleted 07:39:29Z after
  1,528.7 min, provider confirms gone. Closeout COMPLETE: 141 products on the dev box, each sha256 equal to the pod's
  final listing; 0 pods, 0 volumes. Evidence copied into `runs/<run>/evidence/` (27 files, U-FL-Merge's layout).
- Money: attempt 1 $0.2301 + attempt 2 $28.2941 = $28.5242 of the $36.1008 ceiling (expected $27.86); $7.5766 unused.
  Provider balance readings before and after attempt 2 (wording corrected 2026-12-22): $39.5022 at the issue's live
  read (2026-12-21T06:10:40Z), $11.2033 live at 2026-12-22T07:56Z, a $28.2989 drop; attempt 2's recorded bill
  $28.2941; difference $0.0048. The kind's total stays the recorded bills' $28.5242.
- Result (`results/ufl_seed2_result.json`, the frozen analysis; `UFL_SEED2.md` section 14). Static fluid core 570
  items (558 groups), per mode:
  - thinking: U-FL s1 146, s2 131; R s1 120, s2 97;
  - non-thinking: U-FL s1 141, s2 145; R s1 97, s2 110.
  - U-FL seed difference (s2 − s1): thinking −2.63 pp [−6.00, +0.70], non-thinking +0.70 pp [−2.98, +4.38].
  - U-FL − R:
    - seed 20260726: +4.56 / +7.72 pp;
    - seed 20260801: +5.96 / +6.14 pp;
    - both seeds: +5.26 pp [+2.54, +7.94] / +6.93 pp [+4.22, +9.74];
    - every interval excludes 0; the seeds agree in sign.
  - Descriptive: two seeds, development-exposed set, item-sampling intervals at fixed checkpoints, no multiplicity
    correction. R stays the Stage 1 depth baseline; Stage 1 depth stays OPEN.
- Archive (maintainer 2026-12-21, section 4): `relocate_dms_option_a.py --ufl-s2-final`:
  - fetch: 07:54:32Z, full re-hash, read back, structure checked (178 tensors, F32);
  - tombstone `relay_ufl_s2_final_a8dac0ac49702871` written 07:55:14Z, before the relay delete;
  - relay re-check: 0 paths left (07:55:38Z).
  - The init stays on the relay; seed 1's final and evidence untouched.
- Owed to the maintainer: review of the results. Raised, not changed: the engine validation's `vllm_generation` gate
  on an untrained init (attempt 1's diagnosis). Nothing follows automatically.

## 2026-12-22 (UTC) — U-FL seed 2 accepted; the original U-FL's two-seed check complete; the current depth-selection exploration ends

- Context: the maintainer's review of the seed-2 report (`UFL_SEED2.md` sections 14-15, commit f5893997).
- Decision:
  - The scientific results and the execution closeout of U-FL seed 2 are accepted. No third seed; no other arm is
    retrained or re-evaluated in this round.
  - The original U-FL's two-seed check is complete, and the current depth-selection exploration ends.
  - The original U-FL's uniform selection, previous-kept fill and recurrence + MSE are the fixed structural reference
    for later related experiments. R stays the historical depth baseline; Stage 1 as a whole stays OPEN.
  - This is a decision on research priority and later configuration. It does not show that uniform selection is
    optimal, that different layer selections are equivalent, or that reasoning ability is independent of specific
    layers.
- Wording revised at $0 on the same review:
  - Kept: U-FL - R positive at both seeds in both modes, with the limits:
    - fixed-checkpoint item-group bootstrap;
    - development-exposed set;
    - no multiplicity correction;
    - two seeds cannot estimate the distribution of training randomness.
  - A seed interval containing 0 is not stated as equivalence or proven stability.
  - Thinking-mode generation listed in full: tokens +11.49%, context-limit hits +29, repetition or degeneration stops
    -24, natural stops -5, correct -15. Not summarized as a uniform efficiency gain or a one-way degradation.
  - Engine check:
    - The implementation is described as it is: vLLM generates both models' continuations; HF re-scores them.
    - Conclusion limited to: vLLM continuations varied across sessions under the fixed recorded configuration, and
      the relative gate is sensitive to the continuation.
    - "Implementation ruled out" and "the near-uniform init is the cause" are withdrawn.
    - The swap is described as same generated token sequences.
    - Attempt 1 FAIL and attempt 2 PASS both stay; the retry's PASS does not repair the gate.
  - Corrected in: attempt 1's diagnosis, the experience entry (renamed
    `a-check-along-each-engine-s-own-continuation-depends-on-the-continuation.md`), this file's two entries above,
    and the state summaries.
  - The balance drop is stated with its $0.0048 difference from the recorded bill.
  - The save-point rotation is stated as one in the steady state, two briefly at a handoff.
- Engine-check improvement (separate): a $0 plan for comparing every path along one pre-fixed continuation, with a
  minimal validation plan, in `docs/stages/stage-1/depth_recurrence/ENGINE_CHECK_FIXED_CONTINUATION.md`. It covers:
  - real token-by-token decoding;
  - independent KV caches per logical layer;
  - detection of the known faulty cache implementation on HF and vLLM;
  - pre-constraint log-probabilities for forced tokens.

  A full-sequence prefill score is not a substitute. It does not change this round's frozen gate. Any GPU validation
  is submitted separately with its scope and quote; the kind's unused $7.5766 does not fund new work.
- Kept: both seeds' finals on the dev box, the U-FL init on the relay, all evidence.
- Alternatives considered: a third seed, or retraining other arms (declined by the maintainer); changing the frozen gate
  retroactively (declined).
- Expected upside: later depth experiments start from one fixed structural reference with a two-seed record beside R.
- Risks: the reference rests on two seeds on a development-exposed set; the engine check's sensitivity to the
  continuation stays until a revised check is accepted and validated.
- Revisit when: the maintainer reviews the fixed-continuation plan, or opens a new depth experiment.

## 2026-12-22 (UTC) — U-FL seed 2 round closed out; the fixed-continuation engine check deferred

- Context: the maintainer accepted the $0 record revisions (commit e65c3ab4) and asked only for the closeout.
- Decision:
  - The 6 tests of `depth_recurrence/tests/test_ufl_seed2.py` that asserted the prepared state (no grant, nothing spent,
    the seed-2 unit not done) while copying the live records were repaired in their fixtures. The live records had
    reached the completed state on 2026-12-21.
    - A temporary copy builds the three states explicitly:
      - prepared: the copied records without this kind's sessions, its grant, the finals and relocation records, and
        the result;
      - granted: `_granted`;
      - completed: `_completed`.
    - This kind's session-record reads (`ufl_seed2.closeouts`) point at the copy.
    - Unchanged: every assertion line and every production check, and the sealed records. No skip, no xfail, no
      loosened assertion.
    - Result: 25 of 25 pass.
    - Mutation checks: a `unit_done` that never finds a completed session fails 2 of them; reads pointed back at the
      live records fail 5 of the 6.
  - The fixed-continuation engine-check plan (`docs/stages/stage-1/depth_recurrence/ENGINE_CHECK_FIXED_CONTINUATION.md`)
    is kept as an unstarted follow-up engineering item. It is not implemented, quoted or GPU-validated in this round,
    and it is not a closeout condition.
  - The round ends here. Unchanged:
    - the science accepted above;
    - the original U-FL as the fixed structural reference;
    - R as the historical depth baseline;
    - Stage 1 OPEN;
    - models, inits and evidence in place.

    No training or evaluation is added.
- Alternatives considered:
  - Pointing the readiness at a full copy of everything it reads. Its plan derivation reaches the selection inits, the
    depth-baseline record, its data and other experiments' results (34 MB of data alone), none of which the round
    changed.
  - Monkeypatching `unit_done` to a constant. This would test the readiness without the production check.
- Expected upside: the kind's test file is green again, and it tests the rule in each state rather than the round's
  outcome.
- Risks: the copy's prepared state is derived by removing what the round added (`AFTER_PREP` and the kind's run
  directories). A later record of this kind would have to be added there.
- Revisit when: the maintainer opens a new depth experiment, or decides to start the engine-check plan.
