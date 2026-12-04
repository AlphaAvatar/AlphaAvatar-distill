# depth_residual_selection: preparation, round 2 (READY_FOR_REVIEW, 2026-12-04)

Stage 1. This round is preparation only, on the dev box.

**Money.** The residual arm's new spending in this round is **$0**: no grant, no paid resource, no formal
selection, initialization, training or evaluation. The project is not idle, though.
depth_margin_selection's gradient-arm training (`dms_train_20261204_005858`, pod `b7fux6gg12f6tj`) keeps running and
billing under its own authorization. Its real-margin arm follows under that same authorization. Neither is changed,
paused or read from by this work.

Round 1 was reviewed on 2026-12-04: the design was accepted in principle. This report answers that review.

**Round 3 (2026-12-04, the maintainer's approval with two execution-chain repairs).** Both repairs are done on this
branch:
- **The search identity binds the compute conditions.** `driver.compute_conditions` covers torch, transformers and
  Python versions, the GPU model, CUDA, cuDNN, the SDPA backends allowed, TF32 for matmul and cuDNN, the float32
  matmul precision, deterministic algorithms, cuDNN deterministic and benchmark. These enter `identity_terms`. A
  pod id, a time or a device ordinal does not. `test_a_change_of_one_compute_condition_refuses_the_old_journal`
  asserts that a journal written under one value of cuDNN's TF32 flag, or of cuDNN's deterministic flag, is refused
  under the other, with exactly that one field differing, and that the unchanged identity resumes.
- **Reuse of an identical initialization reaches the analysis.**
  - `reuse.record` writes the reuse record when the residual init is a condition's, tensor for tensor. It binds the
    source condition, both init identities, the source's final checkpoint sha256, the seed, the training plan by
    sha256, the evaluation protocol, and the final record and both modes' formal reports by sha256.
  - `reuse.record_problems` re-hashes every bound file.
  - `analysis.run(outs, reuse=...)` then reads E from the source's evidence. There is no `depth_residual` unit. It
    reports E against its source as `identical_by_reuse` (never as an independent run) and refuses a record that does
    not hold.
  - Tests: `test_a_reuse_record_binds_the_source_s_training_and_evaluation` and
    `test_the_analysis_reads_a_reused_condition_as_e_and_never_as_an_independent_run`.
- **Wording.** The differences are on an approximate rounding scale, not a strict ULP count. The second relocation
  candidate is "the same size". The storage numbers are the plan file's at generation.
- **Tests:** 36 pass.
Design: [`design.json`](../../../../configs/stages/stage-1/depth_residual_selection/design.json). Budget record:
[`budget/decisions.md`](../../../../logs/stages/stage-1/depth_residual_selection/budget/decisions.md).

## 1. Review branch and commits

- **Review branch:** `research/depth-residual-selection-prep` on `origin`. It carries the complete code, design,
  records, report and tests.
  - `8d598afe`: round 1.
  - The commit carrying this report (parent `8d598afe`): round 2.
- **Base:** both commits branch from `8d727da9`, the gradient arm's session commit, i.e. depth_margin_selection's
  code exactly as its sessions run it.
- **Not touched:** `research/reasoning-inheritance` (§3) and `main`.

## 2. The metric: formula, order, implementation, tests

**Scope (unchanged).**
- Start from the full teacher's 36 blocks and remove one per round down to 16.
- Every round re-derives the surviving neighbours, the window inputs and every candidate's score on the current
  student.
- Kept blocks are the teacher's own weights, each run once.
- No block is protected; the boundary windows are two blocks long.
- No merge, recurrence, parameter compensation or residual training loss.
- The calibration file, packing, scored positions, full-set weights and recovery recipe are D's.

**The formula.** Let A, B, C be adjacent **surviving** blocks of the current student and B the candidate. Let x be the
current student's actual hidden state entering A. A removed block never re-enters a window.

    y = C(B(A(x))),    y_-B = C(A(x))
    N_i(B) = Σ_{p∈M_i} ||y_-B,p − y_p||²,    D_i(B) = Σ_{p∈M_i} ||y_p − x_p||²
    E(B) = Σ_{i=1}^{558} w_i · N_i(B) / (D_i(B) + 10⁻¹²)

- **What `i` is.** `i` is one of the **558 original calibration conversation turns** (`calib.hybrid_d4_base@v2`,
  532 examples). It is never a round of the search.
- **Norm.** ||·||² is the squared L2 norm summed over the hidden dimension (2,560), not divided by it.
- **Boundary windows.** The first surviving block uses C(B(x)) against C(x), with x its input (the embedding
  output). The last surviving block uses B(A(x)) against A(x).

**The order, as implemented** (`scripts/stages/stage-1/depth_residual_selection/metric.py`):

| step | what | where |
| --- | --- | --- |
| 1 | per original turn i: N_i and D_i accumulated over **every packed placement of that turn**. A fragment cut at a row's end and its prefix restart in the next row each keep their own context; a repeated position counts once per placement, which is the frozen rule D's KL and depth_margin_selection's margin use. | `ResidualScorer.sums` (`metric.py:113-125`): a `[candidate, turn, (N, D, alt, dot)]` float64 tensor summed row by row; per row and turn, `window_residual.masked_sums` |
| 2 | one normalised error per turn: N_i / (D_i + 10⁻¹²) | `scores_from`, `e_i = num / (den + EPS)` (`metric.py:159`) |
| 3 | the frozen weights over the 558 turns | `E = (self.w * e_i).sum(-1)` (`metric.py:160`); w = `contract.full_set_weights`, sha256 `6850895aa136a485…` (checked by `data.load`, `WEIGHTS_SHA256`) |

E is **never** Σ_i N_i / Σ_i D_i over the whole set, and **never** a mean of per-token ratios.

**Precision.**
- x, y and y_-B are converted to float64 **before** any subtraction, square or sum (`window_residual.masked_sums`,
  `window_residual.py:154-168`). Every sum (per position, per turn, over rows) is float64.
- The model's forward runs in **bf16** on the pod. It is recorded apart, as `forward_dtype`, in every round record,
  in the search identity (`execution.dtype`) and in every refusal and preflight record. The float64 belongs to the
  statistics, not to the forward.
- The scored positions are the prediction positions: the hidden state at p whose next token p+1 is a
  `supervised_target_v1` target. The forward covers the whole row with its full causal context; the mask only selects
  which positions are summed.

**Stop rules, fixed before any measurement.**
- **Zero reference energy.** The round refuses if D_i(B)/|M_i| < 10⁻⁶.
  - ||·||² is summed over the hidden dimension, not divided by it.
  - |M_i| is the turn's scored placement positions, counted by the same repeated-position rule.
- **Non-finite values.** Any non-finite value refuses the round the same way.
- **What a refusal does.** The round makes no choice and `refusal.json` is saved. It holds the candidate and its
  window, the original turn, N_i, D_i, alt, dot, |M_i|, the per-position energy against the threshold, the current
  student, the forward dtype and the execution conditions. The marker is `NUMERICAL_REFUSAL`, and the search stops
  for review.
- **What a refusal does not do.** No turn is skipped, nothing is re-normalised, no candidate is excluded, and the
  threshold is not changed.
- **Reading a small reference energy.** It can come from a near-identity window or from residual updates that
  cancel. It is not by itself a data or model error, and the record says so.

**The bf16 preflight** runs on the pod before round 1, inside the formal selection session. There is no separate
canary.
- **Cases.** A first, a middle and a last candidate of the full teacher, and a middle candidate after one removal.
- **Standard.** The cached window output must equal a full bypass forward bit for bit (`torch.equal`).
- **On a mismatch,** `preflight.json` keeps, per differing case:
  - the number of differing elements, the max absolute difference and the max difference on an approximate
    rounding scale (eps(dtype) × the local magnitude; not a strict ULP count);
  - whether each path repeats itself bit for bit;
  - a reading: `execution_path_nondeterminism` (a path does not repeat itself), `floating_point_rounding_scale`
    (within twice that approximate rounding scale: another kernel path) or `implementation_suspect` (larger);
  - the execution conditions: torch, transformers, CUDA, cuDNN, GPU model, SDPA backends, TF32, float32 matmul
    precision, the determinism flags. The same compute conditions are part of the search identity (round 3).

  The session then refuses (`PREFLIGHT_MISMATCH`). The standard is never relaxed.

**Tests.** 33 tests pass: 30 in `scripts/stages/stage-1/depth_residual_selection/tests/test_drs.py` and 3 core tests
in `tests/initialization/test_window_residual.py`. All run on CPU, on a tiny random Qwen3 in float64 (the driver
rehearsal in float32).

| claim | test |
| --- | --- |
| formula and order: per-turn ratio, then weights, never pooled | `test_the_order_is_per_turn_ratio_then_weights_never_pooled`: E equals Σ w·N/(D+ε) **exactly**; it differs from Σ w N / Σ w D and from Σ N / Σ D; turn 0's N and D equal the sum of its two rows' placements |
| E equals a brute force from full forwards (three removal sets, a turn split over two rows) | `test_the_score_is_the_weighted_ratio_of_sums_over_every_placement` (1e-10 relative) |
| the mask restricts the statistics, not the context | `test_the_mask_restricts_statistics_but_not_the_context` |
| float64 statistics over the given positions only | `test_masked_sums_are_float64_sums_over_the_positions_only`, `test_masked_sums_use_only_the_given_positions` |
| the cached window equals the real bypass, bitwise | `test_the_cached_window_equals_a_full_bypass_forward` (five removal sets, every candidate), `test_cached_equals_bypass_and_the_replay_stops` |
| windows and inputs come from the CURRENT student | x and y equal, bitwise, a physically pruned copy's (same tests); `test_each_round_scores_the_student_it_holds` |
| after a removal the successor is recomputed, with no stale hidden state or KV | `test_the_replay_recomputes_the_successor_s_attention_on_the_changed_input` asserts that perturbing the candidate's input at position 0 changes the replayed output at position 5. `test_no_state_of_an_earlier_student_is_reused` asserts that a round scored after another round on the same scorer gives the same scores as a fresh scorer, and different scores from the same windows scored on the full teacher; it also asserts `config.use_cache` is False (no key/value cache exists to be reused). `test_cached_equals_bypass_and_the_replay_stops` asserts that only the window's block after the candidate runs in a replay |
| boundary windows | `test_boundary_windows_compare_two_blocks` |
| window rule: neighbours, never a removed block | `test_the_window_holds_the_current_neighbours_never_a_removed_block`, `test_windows_are_runs_of_consecutive_surviving_blocks` |
| stop rules and their record | `test_the_numerical_rules_refuse_instead_of_guessing`, `test_a_refusal_keeps_what_the_reviewer_needs`, `test_the_driver_saves_a_refusal_and_stops` (no round is committed and no init is built) |
| preflight mismatch: recorded, read, refused | `test_a_preflight_mismatch_is_recorded_read_and_refused`: an injected shift of 1.0 in one element reads `implementation_suspect`; an injected shift of eps × the element's magnitude reads `floating_point_rounding_scale`; both write `preflight.json` with `ok` false and the execution conditions, and refuse before any journal |
| resume equals an uninterrupted run | `test_an_interrupted_search_resumes_to_the_uninterrupted_result` (orders, round records and per-turn sums identical; the re-score is exact); `test_a_journal_of_another_identity_or_with_altered_sums_is_refused` |
| the session entry | `test_the_driver_selects_builds_and_resumes`, `test_a_takeover_after_the_build_reuses_the_descriptor`, `test_restore_copies_the_journal_its_sums_and_the_init_record` |
| registering the arm changes no existing experiment | `test_registering_the_arm_changes_no_existing_arm` (against `8d727da9`), `test_the_margin_experiment_s_identity_and_plans_are_unchanged` (depth_margin_selection's designs and plans are byte-identical; re-deriving both plans reproduces their bytes) |

**Real calibration data, checked on CPU** (`data.load`), all equal to D's record:
- packing `f134fa8c…`;
- 79 sequences, 636 segments, 78 fragments;
- 231,217 scored placements, of which 20,014 are repeats;
- weights `6850895a…`, summing to 1.0;
- every one of the 558 turns holds at least 4 scored positions.

## 3. Isolation from depth_margin_selection, and integration

- **The running gradient arm is untouched.** All work is in a separate worktree (`~/AlphaAvatar-distill-drs`) at
  `8d727da9`. The main working tree, which the running orchestrator executes from and a takeover would use, is
  unchanged. So are:
  - the gradient arm's run directory, session bundle, configs, authorization and checkpoints;
  - its resume path (the relay save points).

  The training pod is used for nothing here.
- **The real-margin arm keeps its fixed snapshot.** It will be issued and launched from the main tree, at
  depth_margin_selection's own code: `8d727da9` plus only that experiment's records. None of this experiment's
  shared-code changes reaches a DMS session:
  - `depth_merge` common, plan, train_driver and storage;
  - the setup branch;
  - stage attribution.
- **Integration into `research/reasoning-inheritance`** happens only after depth_margin_selection's sessions and
  closeout. It is a **merge** of the review branch:
  - every DMS session and result record committed in the meantime is kept;
  - it is not a rebase over them and there is no force push;
  - generated indexes are regenerated after the merge.

  It is not merged into `main`.
- **The formal execution binds what is actually run:**
  - `issue` writes the authorization into a session commit, and the pod refuses an artifact whose study identity
    (the two design files), harness (every script's sha256) or bound records differ from its own checkout;
  - the search journal's identity binds the sha256 of the 20 files that decide a score, choice or init, the metric's
    rules, the data identities, the teacher and the execution.

## 4. Budget (amounts unchanged; nothing issued)

Two measures, kept apart:
- **Expected actual spending: $18.07.** One attempt of each session, at measured and stated rates.
- **Authorized capacity plus reserves: $51.11.** Ceilings over every attempt ($49.11) plus two closeout reserves
  ($2.00). This is what the grants would hold against the project cap, not an estimate of spending.

| session | expected | per-session hard cap | all-attempt ceiling | closeout reserve |
| --- | ---: | ---: | ---: | ---: |
| residual selection and initialization (`drs_select`) | $1.36 | $2.99 | $4.49 | $1.00 |
| single-seed recovery and both evaluation modes (`drs_train`) | $16.71 | $33.05 | $44.62 | $1.00 |

**What the estimates rest on.**
- **Measured:**
  - block forward 16.45 ms per block per 8,192-token sequence (D's KL rounds);
  - session parts from depth_margin_selection's selection: create to teacher loaded 6.2 min, init build 1.0 min, put and verify 0.7 min, margin pass 1.3 min;
  - training 4.83 s/step and evaluation 1.22 h (D; the live gradient arm runs 4.80 s/step);
  - training memory, D's peaks: 39.39 GiB allocated, 2.90 GiB least free.
- **Assumed:**
  - replay overhead and float64 statistics, 3.5 of the search's 26 expected minutes;
  - the selection's memory, about 10.8 GiB.

**Grants at one reading** (`plans/funding_ledger.json`; provider read 2026-12-04T11:33:39Z):
- project cap $1,310.00; committed $1,213.7007; **remaining $96.2993**; balance $146.7429.
- Closure is read as the issuer enforces it: `kinds.<kind>.closed` (also in a sibling grant of the same study),
  top-level `closed` (study), and `arms_closed` per arm.
- A child grant (`arm_grants`) is its own envelope and is counted once; the parent counts its own arms only
  (`study_engineering.envelope`).
- The running pod's spend is its billed rows **in this same snapshot**, which is what `committed` already counts.

| grant (file) | kind / envelope | ceiling | spent | unspent + reserve held | state |
| --- | --- | ---: | ---: | ---: | --- |
| `depth_margin_selection/…/dms_select_grant.json` | dms_select | $19.00 | $6.9961 | $12.0039 + $1.00 = **$13.0039** | OPEN (its selection is complete; closed at DMS closeout) |
| `depth_margin_selection/…/dms_train_grant.json` | dms_train (both arms) | $89.23 | $10.5466 (pod billed so far) | $78.6834 + $1.00 = **$79.6834** | OPEN (running) |
| `depth_recurrence/…/dmr1_dmr1_loop_train_grant.json` | dmr1_loop_train, parent: V2-D | $56.56 | $27.8947 | $0 | closed by `arms_closed.depth_loop_kept` 2026-11-30 (void $28.6653) |
| same file, `arm_grants.depth_loop_split` | dmr1_loop_train, child grant: V2-M | $49.00 | $31.7008 | $0 | closed by `arms_closed.depth_loop_split` 2026-12-02 (void $17.2992) |
| `projected_residual/…/projected_residual_engineering_grant.json` | B-E | $3.00 | $0.4366 | $0 | closed **this round from its existing record** (see below) |
| 16 other grant files (DMR1 merge build/train, split build/train, mix select; P1; layer merge; RI diagnosis; SOB1 study and phase 2; TPI1; DMS generate and resample; Research A's A-D4, A-E and A-TM) | | | | $0 | closed (kind or study) |
| 42 legacy grants (Stage-1 autoinit per-attempt grants, Stage-0 and Stage-2 programmes) | | | | $0 | finished: closed, a per-attempt grant consumed by its session, or a programme closeout (H1-PA COMPLETE 2026-10-25; Stage-0 programme closeout); none unresolved |

**Answers to the review.**
1. **The round-1 "$92.49".** It was dms_select ($19.00 − $6.9961 + $1.00 = $13.00) plus dms_train ($89.23 −
   $10.74 + $1.00 = $79.49). The $10.74 was an uptime estimate. At one reading it is the pod's billed $10.5466, so
   DMS holds **$92.6873**.
2. **The two old grants were not in that amount.** They were the separate "$60.56" ($56.56 + $1.00 + $3.00), and
   counting them was an error:
   - `dmr1_loop_train` was already closed for both of its granted envelopes (`arms_closed`), and the issuer refuses
     both arms. My first-round scan read only `closed`. No grant-level closure is added: that would close study
     DMR1-R as a whole, including the never-granted V3 arm, which no decision covers.
   - `projected_residual_engineering` has a closure decision on record. Its 2026-10-28 decision record says "both
     authorized validations closed": B-E FAIL, not retried, $2.5634 unused and not transferable. Only the grant's
     machine-readable closure was missing. It is now written from that record, with the attempt's closeout time
     2026-10-28T10:18:32Z.
   - Writing these closures changes no spending, records no income and transfers nothing.
3. **One derivation from the table:**
   - **Free now:** $96.2993 − $92.6873 = **$3.61**. The gap is $51.11 − $3.61 = **$47.50**. Read before the B-E
     closure was written, free was $0.61 and the gap $50.50.
   - **After depth_margin_selection** (a projection): its remaining sessions bill $22.87, i.e. the gradient arm's
     $16.71 expected less its $10.5466 billed, plus the real-margin arm's $16.71. Both its grants then close with
     their remainders void. Remaining becomes $96.2993 − $22.87 = **$73.43**; nothing else is held, so free is
     $73.43 ≥ $51.11.
   - **Round 1's other figures.** Round 1's "$75.02" (remaining after DMS) was the same projection at an earlier
     reading. Its "$36.65" gap is withdrawn: it rested on the two grants counted in error.

**No cap raise, top-up or residual grant this round.** The funding decision waits for depth_margin_selection's
settled ledger.

## 5. Storage (two-copy rotation unchanged)

**Sizes:**
- init bf16: 3.733 GiB with its config;
- one save point: 19.497 GiB;
- fp32 final: 7.465 GiB;
- closeout archive: 0.125 GiB;
- session bundle: 0.06 GiB;
- the training gate requires the peak plus the registered 1 GiB margin.

**Start of the walk:**
- **relay:** 41.302 GiB headroom after depth_margin_selection's two trainings and option A relocations. This is
  a projection from its 00:56Z live read; every gate re-reads the relay live.
- **dev box:** 20.02 GiB free at the plan's generation, less 15.22 GiB for depth_margin_selection's two finals and their evidence,
  leaving 4.80 GiB (`plans/storage_plan.json`; every gate re-reads it live).

**Plan R: the final stays on the relay.** This is now the design's proposed placement, `finals_placement: relay`.
The chain supports it: V2's finals were placed the same way, and `retain` checks the LFS sha256 there.

| point (in the order the objects exist) | the residual arm holds on the relay | headroom | against the 1 GiB margin |
| --- | --- | ---: | ---: |
| 1. selection done, init handed off | init 3.733 + bundle 0.06 = 3.79 | 37.51 | — |
| 2. two save points overlapping while the newer is uploaded and verified | init + 2 bundles + 2 × 19.497 = 42.85 | **−1.55** | **gap 2.55** |
| 3. final uploaded, verified and handed off while the last save point exists | init + bundles + 19.497 + 7.465 = 30.82 | 10.49 | +9.49 |
| 4. last save point retired; closeout archive | init + bundles + final + archive = 11.44 | 29.86 | — |
| 5. kept long term | init + final + archive = 11.32 | 29.98 | — |

- **Dev box under plan R:** it receives only the two sessions' evidence (0.65 GiB at most) and keeps 4.15 GiB. The
  dev-box placement would instead need 7.61 GiB and is **3.31 GiB short**.
- **Plan R alone does not close the relay gap.** Point 2 holds no final, so the final's location cannot change it.

**Closing point 2 needs one more decision.** No relay weight object has a verified copy anywhere else, so every
candidate below is the only copy.

| object | copies | retention | consumers | rebuild inputs | frees | after it |
| --- | --- | --- | --- | --- | ---: | --- |
| D's init (`durable/stage1_single_operator_budget/depth_only/init/36888440ef83bfd6`, model.safetensors `76c8ca19…`) | **unique** (its dev-box copy was retired 2026-12-01, tombstone `devbox_20261201_sob1_depth_only_init_copy`) | KEEP, maintainer 2026-11-29 | no planned session reads the bytes (V2-D, the last reader, is complete); D's identity is bound by sha256 and by `depth_init_tensor_digests.json` (the reuse rule reads that file, not the bytes) | the teacher, D's kept blocks, SOB1's build code and seed: a recipe, not a verified byte-identical rebuild | 3.733 GiB relay | point 2 margin **+1.19 GiB**; dev box after the move 0.42 GiB |
| a margin arm's init (`durable/stage1_depth_margin_selection/<arm>/init/…`) | **unique** | KEEP ("the training session stages it from here, its only copy") | that arm's training session (none once depth_margin_selection ends); identity by sha256 in its init record and in this experiment's reuse rule | the teacher, the arm's kept list, `keep_blocks` with seed 20260726, code at `8ec11a8d`: deterministic by construction, not verified | 3.733 GiB relay | same; available only after depth_margin_selection's sessions |

- **What the move is.** Either candidate is a **relocation**, not a deletion: one verified copy stays on the dev
  box. It follows option A's procedure (download, manifest and hashes, registration, record and tombstone, relay
  removal, re-check), done before `drs_train` with no pod running.
- **The dev box is then tight.** 0.42 GiB would be left on a dev box shared with another project. The room-making
  step that touches no product is clearing the **uv package cache** (about 11.6 GiB; rebuildable by re-download; not
  a checkpoint, record or protected product).
- **Not proposed:**
  - deleting any init: rebuildable is not authorized for deletion, and a verified byte-identical rebuild would need
    the 8 GB teacher on the dev box or a paid session;
  - the V2-M and v1-new finals (KEEP by maintainer decision);
  - the pod wheelhouses;
  - reducing the rotation;
  - buying storage.

depth_margin_selection's own authorized relocations and closeout go ahead as planned.

## 6. This round's spending and verification

- **Spending:** $0 for the residual arm. depth_margin_selection's sessions continue under their own authorization.
- **Tests:** the residual suite and its core tests pass, 33/33 (§2).
- **Related existing suites.** Run once in round 1 on this worktree and on a clean `8d727da9` worktree, they fail
  the **identical 54 test ids**: 34 failures and 20 errors, from four causes.

| cause | tests | touches the residual arm's formal inputs or setup? |
| --- | --- | --- |
| older sessions' frozen assets absent from a fresh worktree (`artifacts/stages/stage-1/state_eval_v1`) | `test_session_setup_contract`, `test_setup_env_requirements`, one `test_pod_script_paths` test (phase_d1, autoinit, d2/d3, h1, B-E, IGV sessions) | **no**: those sessions' setup roots; the residual session's setup branch is DMS's, whose pod setup ran with it |
| V1's build state-evaluation asset absent (`artifacts/stages/stage-2/teacher_modes/state_eval_hybrid_v3`) | `depth_merge` build tests, `test_split` | **no**: V1 / v1-new builds |
| the local gold files of depth_margin_selection's verdict rules absent (`data/stages/stage-2/stage2_v1/train/*.jsonl`); its generation requests absent | 9 `test_dms` tests | **no**: the residual search reads no verdicts. Its margin diagnostic reads the frozen pair set and contract, both tracked, through the materialization depth_margin_selection's selection already ran on the pod with the same staged inputs |
| a stale assertion: "the gradient arm's init record does not exist", committed in `944df2d0` | `test_adopting_an_init_record_refuses_an_incomplete_one` | **no** (a depth_margin_selection test to update after its sessions) |

The residual session's formal inputs are:
- the session bundle (code, designs, the tracked frozen pairs and contract);
- the calibration items file, staged as the kind's local asset and bound by sha256 at issue and on the pod;
- the teacher, downloaded by its pinned revision and checked byte by byte.

The launch spec prices at $2.9838 all-in, inside the $2.99 cap.

**Records not yet produced** stay pending:
- no init record exists;
- the training plan is a template with the initialization `PENDING_BINDING`;
- the retention rule for the future init is a rule, not a record of a product.

## 7. Decisions owed to the maintainer

1. Approve the metric as registered (§2), including the refusal threshold's dimension and the preflight's standard.
2. **Funding.** After depth_margin_selection's settled closeout: grants for `drs_select` ($2.99 / $4.49 / $1.00) and
   `drs_train` ($33.05 / $44.62 / $1.00). By this ledger they fit once its grants close.
3. **Storage.**
   - Confirm plan R (the final on the relay).
   - Choose how to close the 2.55 GiB training-peak gap: relocate D's init or a margin arm's init to the dev box,
     with the uv cache cleared for room, or another decision.
