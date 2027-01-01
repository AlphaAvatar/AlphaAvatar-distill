# Current state

**Updated:** 2027-01-01 (UTC). MOI round 3: moi_r3_prep COMPLETE ($0.8644, one attempt); the three candidates adopted and frozen (lambda 1.8 / 2.0 / 4.4), formal plans and the round's allocator ready; the formal training READY_FOR_REVIEW: need $81.4321, short $53.3997; nothing granted for it. Round 2 CLOSED -- INCONCLUSIVE.
named beside it, and this file restates none of them from memory — a second
hand-maintained copy of a cost or a status is how two documents come to
disagree.

Start at [`README.md`](../README.md) if you do not know which document you want.

## Right now

**STAGE 1: OPEN. MULTI-OPERATOR INITIALIZATION (MOI): ROUND 1 (~2B) CLOSED; ROUND 2 (~1.66B) CLOSED -- INCONCLUSIVE; ROUND 3 (~1.39B) PREP COMPLETE, FORMAL TRAINING READY_FOR_REVIEW 2027-01-01. BASELINE: Q24 + MOS (~2.029B, LAMBDA 3.8). NO POD, NO VOLUME (as read live 2027-01-01T21:06Z; a session reads the provider live before acting).**
- **MOI ROUND 3: moi_r3_prep COMPLETE 2027-01-01; THE FORMAL TRAINING READY_FOR_REVIEW (`docs/stages/stage-1/multi_operator_initialization/ROUND3_PREP_RESULT.md`; `budget/decisions.md`).** The maintainer's review accepted the design and the 32 alignment; three $0 fixes first (R3-W16's whole formal chain tested; the round's relay peak counted once from the live state, `round2_parallel.round_accounting`: 60.73 of 70.42 GiB before prep; `round2_relocate` by the candidate's round). `moi_r3_prep_20270101_192835` (one L40S $1.09/h, 46.99 min, $0.8644; pod gone) COMPLETE in one attempt: every gate equal on every tensor, inits durable (`7576f44a...`, `d7155851...`, `922e9f12...`), smoke (W16's FFN 1,568 included), 8 full + 8 robust batches, engineering. Frozen: R3-W24 lambda 1.8, FFN {2,3,4,16}; R3-W16 2.0, FFN {1-5,16}; R3-D24 4.4, attention {31}, FFN {2,3,4,5,7,13,15,16,35} (FFN 7 at 3,306). Typical steps 5.83 / 5.14 / 5.99 s (no FFN-1568 penalty), 33.1 GiB reserved peak. Formal plans standing (`results/moi_round3_formal_plans.json`); allocator created at $0 (capacity 61.58 GiB, need 52.70). Quote (live 21:02Z): $27.2632 / $24.4973 / $26.6716 (+ $1 each), need $81.4321, $28.0324 left: short $53.3997 (cap >= $1,758.3997, top-up >= $43.3498). Next: the maintainer's review and the trainings' funding.
- **MOI ROUND 2 CLOSED -- INCONCLUSIVE 2027-01-01 (`docs/stages/stage-1/multi_operator_initialization/ROUND2_RESULT.md` sections 6-8; `results/moi_round2_analysis.json`; `budget/decisions.md`).** The maintainer accepted the result after an independent review: no second seed, no retraining or re-evaluation, lambdas and exclusions unchanged. Three independent single-L40S pods, each 9,701 steps (19,402 packed sequences = 3 epochs + 1; cumulative CE = KD positions 39,462,683, exact from the pack and the trainer's order: `shared/training_exposure.py`), both modes evaluated. Thinking (570 items, Holm m = 3): W24 217, W16 195, D24 205, every pair NOT_DISTINGUISHED (W24 - W16 +3.86 pp, p 0.057, Holm 0.170); non-thinking 183 / 173 / 181 descriptive. All below the ~2.029B Q24 + MOS baseline (294 / 243), descriptive. W24 = the ~1.66B exploratory first choice, not a baseline. D24: after recovery every shared block's second execution errs more (8/8, FFN 1.94x, attention 2.33x; unshared W24 / W16 at the same positions ~1.0x), descriptive. Settled $63.0095 (W24 $22.0793, W16 $19.4594, D24 $21.4708; void $21.4786); kind closed. FAA Q8 retired (11.21 GiB); the round's five code bundles retired from the relay. Next: the maintainer's next-stage decision (non-uniform per-layer width, recovery data volume: not started).
- **MOI ROUND 2: THREE-POD PARALLEL TRAINING STOPPED AT THE REVIEW POINT 2026-12-31 (`docs/stages/stage-1/multi_operator_initialization/ROUND2_PREPARATION.md` section 13; `results/moi_round2_parallel_storage.json`).** The second review decided W24, W16, D24 at once on three independent L40S pods (cap $1,705, need $87.4881; balance $101.91 after the top-up). $0 fixes: the stock run config (`initialization.run_config`) bound, written on the pod and checked on the final before evaluation; `round2_relocate.settle` makes the relay retire resumable. Worst-case storage: independent rotations 97.44 GiB, one global swap at a time 64.42 GiB (needs a new cross-pod allocator), against 45.20 GiB relay free (60.28 after relocating MOI's kept objects): short 4.13 GiB at best. Options A / B / C in section 13.6. No grant, no issue, no pod.
- **MOI ROUND 2: moi_r2_prep COMPLETE 2026-12-31; THE FORMAL TRAINING READY_FOR_REVIEW (`docs/stages/stage-1/multi_operator_initialization/ROUND2_PREPARATION.md` section 12; `logs/stages/stage-1/multi_operator_initialization/budget/decisions.md`).** The maintainer's review accepted the three candidates and the statistics; P1/P2 repaired at $0 (one record check on the pod and the dev box, per-batch resume, engineering re-derived at the candidate's own lambda, per-candidate persistence, exclusive parameter categories). Attempt 1 `moi_r2_prep_20261231_074559` ($0.3457) failed at W24's vLLM smoke (its loading config declared Qwen3Model; repaired); attempt 2 `moi_r2_prep_20261231_081716` ($1.2019) COMPLETE: the inits bit for bit on every tensor and durable (`396d070b...`, `b126ec45...`, `ddbfdb3c...`), smoke, calibration, engineering. Frozen: W24 lambda 1.4, FFN {2,3,4}; W16 2.4, FFN {1-5}; D24 5.0, FFN {3,4,5,7,13,15,16} (FFN 7 at 2,431.5). Formal plans `plans/training_plan_<arm>.json`. Quote (live 09:31Z): trainings need $87.4881, $21.8563 under the cap: short $65.6319 (cap >= $1,700.6319). Sequential one L40S W24 -> W16 -> D24, each final relocated to the dev box (`round2_relocate.py`). Next: the maintainer's decision on the frozen coefficients and the training funding.
- **MOI ROUND 2 PREPARED AT $0, READY_FOR_REVIEW 2026-12-30 (`docs/stages/stage-1/multi_operator_initialization/ROUND2_PREPARATION.md`; `configs/stages/stage-1/multi_operator_initialization/round2.json`).** Redirected by the maintainer (sixth brief and its supplement): the ~1B three-arm proposal of d679bcef SUPERSEDED (`plans/round2/superseded_1b_three_arms.json`). Three candidates, each one slicing step from FAA's untrained Q24 init `1d37d5f9...` (2,028,862,976): W24 `moi_r2_ffn1920_q24` (Q24, FFN 1,920, 36 blocks; 1,674,968,576), W16 `moi_r2_ffn2560_q16` (Q16, FFN 2,560, 36 blocks; 1,663,172,096), D24 `moi_r2_ffn3200_q24_u28` (Q24, FFN 3,200, U-FL 28 blocks on 36 positions; 1,664,439,808); counts on the real model classes equal the maintainer's. Selections nested and checked on real bytes at $0 (`results/moi_round2_slice_check.json`). Exclusion sets and lambdas UNDETERMINED (robust rule per candidate). Three pairs W24 - W16, D24 - W24, D24 - W16 (Holm m = 3 per mode, serial gatekeeping). Kinds `moi_r2_prep` / `moi_r2_train` registered with readiness, closeout and resume; entries verified at $0. Quote (live 19:19Z): expected $63.85, need $87.91 (calibration $3.86 fits; trainings $84.05), $23.40 under the $1,635 cap: short $64.50. Relay sequential peak 54.36 of 54.67 GiB free. Next: the maintainer's round-2 review; nothing follows automatically.
- **MOI: ROBUST MOS RECOVERY COMPLETE 2026-12-30 (`docs/stages/stage-1/multi_operator_initialization/ROBUST_RESULT.md`; `logs/stages/stage-1/multi_operator_initialization/budget/decisions.md`).** `moi_robust_train_20261229_232138`: one session (the first create a capacity refusal), pod `1ht4dfl3egbc1b` (one L40S, $1.09/h, 150 GB, no volume); the hybrid `moi_ffn4864_q24_u28-s20260726` from its untrained init 761ba4aa..., 9,701 steps (7.007 s/step mean, least free 1.80 GiB, no fault, retry or resume), final `7f241b85...` on the relay; eight save points each handed off then removed (8832 after the final), all verified absent. Registered decision (`results/moi_robust_analysis.json`, the 570-item static fluid core against the sealed Q24 + MOS seed 20260726): thinking 270 vs 294, -4.21 pp [-8.17, -0.18], p 0.0485, `mos_q24_BETTER`; non-thinking 223 vs 243, -3.51 pp [-7.22, +0.35], p 0.089, `NOT_DISTINGUISHED`. The four excluded FFN terms (3, 4, 7, 13) lost almost all of their initial error early (validation mean 554.7 -> 0.888 by step 1,212) and then plateaued (0.879 at 9,701; FFN 7 1.44 -> 1.66), unlike the retained terms (corrected 2026-12-30). Scope: a unified rule, not identical weights; parameters close (-0.325%), compute not (1.114x FLOPs per token); a method iteration; one seed; eval-set-1 development-exposed. Money $23.2307 recorded, bill $23.2336 (`closeout/billing.json` RECONCILED); kind closed, $7.4769 + $1.00 void; $23.4039 under the $1,635 cap. Accepted and round 1 CLOSED 2026-12-30.
- **MOI: ROUND 1 STOPPED 2026-12-29; ROBUST MOS RECALIBRATION COMPLETE 2026-12-29 (lambda_robust 7.2 COMPUTED; section 7) (`docs/stages/stage-1/multi_operator_initialization/ROBUST_CALIBRATION.md`; `logs/stages/stage-1/multi_operator_initialization/budget/decisions.md`).** moi_train: attempt 1 $0.6661 (loader picked by arm, fixed), attempt 2 $18.6121 (stopped; the hybrid's module-output MSE stayed at 1.00-1.14 from about step 100 under lambda 0.019); its dead save points (the hybrid's and Q24's step_001104, Q24's partial step_003312) were retired from the relay 2026-12-29 (47.04 GiB, `storage/retirement_round1_savepoints.json`); the MOS final lives on the dev box (option A relocation). Robust calibration: rule log1p + modified z (MAD) > 3.5 in at least 5 of 8 batches, attention and FFN apart (`src/aadistill/training/module_outliers.py`); `loss.module_output.excluded_terms` in the core term (absent = the term before, bit for bit); sets frozen in `configs/.../robust_exclusion.json`. moi_recal_20261229_201109 ($0.329, closed): median rho_robust 0.03487, lambda_robust 7.2, lambda x rho_full 94.2 (53.8-698.0), lambda x rho_robust 0.251; base / attention reproduce the sealed session within 0.03% at the median. Then the robust recipe (`docs/stages/stage-1/multi_operator_initialization/ROBUST_RECIPE.md`): 7.2 FROZEN for the robust MOS only, plan `_rmos`, kind `moi_robust_train`, cap $30.7076 + $1.00 (the relay shortfall then resolved by the retirement). Then (fourth brief) the dead save points retired and the recipe run: the bullet above.
- **MOS COMPLETE AND CLOSED OUT 2026-12-27 (`docs/stages/stage-1/module_output_supervision/RESULT.md`; `logs/stages/stage-1/module_output_supervision/budget/decisions.md`).** Lambda = 3.8 FROZEN (`configs/stages/stage-1/module_output_supervision/coefficient.json`); the joint / split gradient consistency item RESOLVED by `mos_numerics_20261226_170807` (`DIAGNOSTIC.md` sections 20-21). `mos_train_20261226_185111`: the one unit `mos_q24-s20260726` from the untrained Q24 init, 9,701 steps, both modes evaluated, the registered analysis (`results/mos_analysis.json`): against FAA's Q24 on the 570-item static fluid core, thinking +12.11 pp, non-thinking +6.14 pp, MOS better in both (one seed; item groups on fixed checkpoints; eval-set-1 not blind). Billing reconciled (recorded $21.7303, provider final bill $21.7315, `runs/mos_train_20261226_185111/closeout/billing.json`); the `mos_train` kind CLOSED, its remainder void. Final `e4175b18…` on the relay. Next: none -- the maintainer's discussion decides the next step; nothing is planned, quoted or issued.
- **History, superseded (not a current task): the MOS preparation at $0 2026-12-26, as it stood then (`docs/stages/stage-1/module_output_supervision/REVIEW.md`; `logs/stages/stage-1/module_output_supervision/budget/decisions.md`).** Core `aadistill.training.module_output` (`loss.module_output`; adapter `residual_writes`): targets in host memory, the student's term saving nothing that checkpointing recomputes. Expected plan `plans/expected/training_plan_mos_q24.json`: 35 leaves differ from FAA's Q24 plan (11 the term, 5 execution, 19 run identity; `results/mos_plan_diff.json`). Evidence re-checked (`results/mos_evidence.json`: the run's config sha 68ebea61…, both sets 225 / 208). Then: lambda not yet frozen, no formal plan, `mos_train` refused. Review fixes ($0, 2026-12-26): `diagnostic.verify` / `freeze` / `coefficient_problems`, `driver.take_over`, anomaly records (REVIEW.md section 8). Its next step then, the maintainer's second review of `mos_diag`, is done; superseded by the freeze (e7574a4d) and the closed-out training (c75e95c4, c3f9a61a).
- **FAA training and evaluation COMPLETE 2026-12-24 (`docs/stages/stage-1/ffn_attention_allocation/RESULT.md`; build `BUILD.md`; preparation `REVIEW.md`; `logs/stages/stage-1/ffn_attention_allocation/budget/decisions.md`).** Arms `faa_ffn3200_q24` (final `8ff9cf7d…`) and `faa_ffn4480_q8` (final `269b8f18…`), both 9,701 steps, both modes, against SOB1's sealed unit `ffn_attention-s20260726` (reused). Static fluid core 570, after recovery: thinking 225 / 196 / 109, non-thinking 208 / 173 / 108 (Q24 / central / Q8). Not run: the untrained initializations' formal eval-set-1 evaluation (damage and recovery unmeasured; deviation kept, RESULT.md 4.4). First four steps: Q24 least free 1.20 GiB, Q8 2.00 GiB. Finals and inits on the relay (22.54 GiB, `storage/finals_<arm>.json`); evidence on the dev box and in `runs/faa_train_20261223_170329/evidence/`. Remainders fund nothing ($1.34 build, $13.84 train). Next: the maintainer's review; a second seed or follow-up is a new decision.
- **U-FL seed 2 COMPLETE 2026-12-22, ACCEPTED 2026-12-22 (`v3_mse_ufl_train_s20260801_20261221_060914`; `UFL_SEED2.md` sections 14-15; `budget/decisions.md` 2026-12-22).** Static fluid core 570 items (558 groups), correct per mode, thinking / non-thinking: U-FL s1 146 / 141, s2 131 / 145; R s1 120 / 97, s2 97 / 110. U-FL s2 − s1: −2.63 pp [−6.00, +0.70] / +0.70 pp [−2.98, +4.38] (an interval containing 0 is not equivalence or proven stability). U-FL − R positive at both seeds in both modes, each interval excluding 0; both seeds: +5.26 pp [+2.54, +7.94] / +6.93 pp [+4.22, +9.74]. Limits: fixed-checkpoint item-group bootstrap, development-exposed set, no multiplicity correction, two seeds cannot estimate the training-randomness distribution. Thinking-mode generation s2 vs s1, listed in full: tokens +11.49%, context-limit hits +29, repetition or degeneration stops −24, natural stops −5, correct −15 (neither a uniform efficiency gain nor a one-way degradation). Engine check (corrected 2026-12-22): vLLM generates the recurrent and unrolled models' continuations and HF re-scores them; under the fixed recorded configuration vLLM's continuations varied across sessions and the relative gate is sensitive to the continuation; attempt 1 FAIL and attempt 2 PASS both stand; "implementation ruled out" and "near-uniform init as the cause" withdrawn. Money $28.5242 of $36.1008 (balance $39.5022 → $11.2033 around attempt 2, a $28.2989 drop, $0.0048 above its $28.2941 bill). Save points: one in the steady state, two briefly at each handoff. Final on the dev box (`~/aad-artifacts/stage1_depth_recurrence/depth_loop_ufl_mse-s20260801/final/a8dac0ac49702871`), relay copy retired (tombstone first); seed 1's final unchanged on the dev box; the init on the relay. Closed out 2026-12-22 (maintainer; `UFL_SEED2.md` section 15 item 6; `budget/decisions.md`): the 6 tests of `depth_recurrence/tests/test_ufl_seed2.py` that copied the live records and asserted the prepared state now build the prepared, granted and completed states in a temporary copy and read this kind's session records there (assertions, production checks and sealed records unchanged); 25 of 25 pass. The fixed-continuation engine-check plan (`ENGINE_CHECK_FIXED_CONTINUATION.md`) is kept as an unstarted follow-up engineering item: not implemented, quoted or GPU-validated, not a closeout condition; the unused $7.5766 funds nothing. Nothing follows automatically: waiting for the next research discussion and task.
- **U-FL seed 2 ACCEPTED and AUTHORIZED 2026-12-21 (prepared at $0 2026-12-20; `UFL_SEED2.md`).** The original U-FL (`depth_loop_ufl_mse`: uniform selection, previous-kept fill, the untrained copy init, recurrence + MSE) at seed 20260801, 9,701 steps from U-FL's sealed untrained init (`inits/UFL/init_record.json`, the same relay object), both modes; kind `v3_mse_ufl_train_s20260801` (one L40S) under `ufl_training_design_s20260801.json` (`EXTRA_DESIGNS`, `kind_designs`); plan `training_plan_depth_loop_ufl_mse_s20260801.json`: 42 of 590 leaves differ from seed 1's frozen plan, all the seed and what it derives (`results/ufl_s2_plan_diff.json`). The seed controls the data order and the validation order only (`results/ufl_s2_seed_effects.json`); the pack, packing and evaluation sampling seeds are unchanged. Seed 1's records pinned and untouched; its completion, save points and final never count for seed 2 (eight pre-issue checks, the pod driver's plan check, the unit's own relay prefix and finals record). Analysis frozen: both seeds per mode, their mean and paired difference (items' two seeds resampled together), R at both seeds beside. Quote (live 19:17Z): $27.86 expected, $36.1008 cap and ceiling, $1.00 reserve; $34.7209 left under the $1,510 cap (short $2.3799; proposal $1,515), balance $39.7282 (no top-up needed); relay 40.00 GiB needed of 47.02; dev box peak 8.97 GiB of 42.13 free; the final archived to the dev box after its evaluation. Real entries at $0: `budget`, `issue --dry-run` (refused at $36.10 by the cap's remainder; passed at $33.72), `launch --dry-run` (every precheck to the session-commit gate). FL-Next's remaining $19.2547 is not transferred. Review fix at $0 (2026-12-21): the resume template's `stage-resume --arm depth_loop_ufl_mse` (without it the archive's manifest named no arm and no plan and the pod skipped its plan check); the issuer reads the manifest from the staged archive; a real-chain test. Authorized: cap $1,515, $36.1008 per session and cumulative, $1.00 reserve; granted on file 2026-12-21 and executed (COMPLETE, above); no third seed; no other arm retrained.
- **FL-Next COMPLETE AND ACCEPTED 2026-12-20 (`v3_mse_fl_next_train_20261219_124641`, one attempt, $53.6149 of $72.86; `FL_NEXT.md`, `results/fl_next_result.json`).** Both engine checks PASS, 9,701 steps per arm, both modes evaluated; pod deleted 13:08:07Z, provider confirms gone. Static fluid core (570, paired, 95% group bootstrap): R-FL-Next − R-FL thinking −6.32 pp [−9.74, −2.84], non-thinking −5.61 pp [−9.40, −1.76]; U-FL-Next − U-FL −1.93 pp [−5.63, +1.76] / −1.75 pp [−5.46, +1.93]. Beside R: U-FL-Next non-thinking +5.96 pp [+2.47, +9.47], the rest include 0. Thinking mode: both arms' largest drop (correct items lost) is inductive rule discovery; non-thinking differs per arm. Validation above the original's at every node from step 1,212 to 9,701 (step 0 apart, hidden MSE: R-FL-Next 6.40 vs R-FL 253,146; U-FL-Next 124,163 vs U-FL 267.47). Thinking: fewer tokens beside more degeneration stops and no accuracy gain, not an efficiency gain; median per-turn decode rates close. Single seed, development-exposed eval-set-1, fixed-checkpoint item bootstrap, no multiplicity correction. Finals, inits and evidence stay as registered (finals on the relay: R-FL-Next `3ebf4979…`, U-FL-Next `b152b15e…`); all save points removed. **Maintainer 2026-12-20:** accepted (and closed out in the second review); the fourth revision's two fixes (restore choice, capacity need) closed; no second seed for R-FL-Next or U-FL-Next; Next does not replace the current fill (neither U-FL-Next equivalence nor the next-kept fill being generally worse is claimed). Nothing follows automatically.
- **FL-Next revision PREPARED at $0 (maintainer 2026-12-19: science accepted; `FL_NEXT.md` section 13).** Dev box: 1.023
  GiB freed (df), lowest remaining stage 2.358 GiB. `relocate_dms_option_a.py --fl-next-final ARM` implemented and
  dry-run (nothing fetched or retired). Pins hold through verified relocations (`artifact_location.pinned_record_holds`).
  Quote = live state + what is still to come; `issue` runs `fl_next.ready_for_issue` (`Variant.issue_checks`) and
  refused a real dry run at $0. Second revision: readiness checks THIS attempt (funding through the issuer's own
  checks, the relay's held save points, the resume basis, evidence room per arm). **First round (2026-12-18):** Arms
  `depth_loop_rfl_next_mse` / `depth_loop_ufl_next_mse` (bases `RFLN` / `UFLN`): R-FL's and U-FL's 16 kept layers and
  untrained weights (the same bytes and relay copies), each deleted position filled by `a_next(p) = min{k in K : k >= p}`
  (core `layer_merge.spans_to_next_kept_block`); the brief's four execution counts hold. Plans derived (67 of 584 leaves
  differ from the original plans, all declared); pair kind `v3_mse_fl_next_train` registered (200 GB disk). Proposed:
  expected $55.43, cap $72.8696, reserve $1.00; $31.07-$41.73 short after U-FL-Merge (planning; recommend $45 top-up,
  cap $1,510); relay 12.53 GiB short after U-FL-Merge's closeout, 2.40 GiB of slack once the two FL finals move.
  Developed in the worktree `~/AlphaAvatar-distill-next`; U-FL-Merge's design, plan, evidence and pod untouched.
- **U-FL-Merge training (COMPLETE 2026-12-19; maintainer review of `0094f9d7`, 2026-12-18).** `ufl_merge_train` granted:
  $38.00 per session and cumulative, $1.00 reserve, one secure L40S at most $1.11/h, 150 GB. Plan `c3fc2974…` frozen
  (the grant binds it and the init record `c94a4c5e…`). Session `ufl_merge_train_20261218_114503`: pod
  `q9llnlcynjis03` created 11:46:53Z at $1.09/h, the arm's own engine check PASSED (HF cache and vLLM equal to the
  control; the shared-cache fault fails), training from 11:56:21Z at ~8.7 s/step. Launcher in tmux `uflm_train`, log
  `~/aad-artifacts/stage1_depth_recurrence/ufl_merge_train_20261218_114503/launch.log`. $0 fixes before it: the strict
  plan diff against the 63b86106 projection (32 leaves, all from the build), `used_after_closeout` corrected.
- **U-FL-Merge build (maintainer review of `63b86106`, 2026-12-18; $1.2174).**
  - Granted: `ufl_merge_build` at $3.00 per session, $4.00 cumulative, $1.00 reserve; the cap rose to $1,465 after the
    $50 top-up arrived.
  - Attempt 1 (`ufl_merge_build_20261218_094817`, $0.9927): the statistics (79 / 231,242, as designed) and all 20
    alignments, then the statistics' relay verification failed for lack of a `--work` directory. Repaired.
  - Attempt 2 (`ufl_merge_build_20261218_105258`, $0.2247): took attempt 1 over and built, checked, put and handed off
    the init. Every check passed (equivalence worst 2.48e-6 against 1e-4).
  - Init `0cb46f99…`; identities statistics `49934c47…`, checkpoint `b8e2f15f…`, as derived before the build.
  - Adopted (`inits/UFLM/`, after a $0 CLI identity fix) and archived on the dev box; the relay copy stays as the
    training's input.
  - Real plan `c3fc2974…`: 60 declared leaves against U-FL's; against the projection, only the values the build
    filled.
  - Funding: $70.1416 left under the cap, balance $70.1489; the training is fundable but NOT granted.
- **U-FL-Merge second revision (maintainer review of `ae00119e`, 2026-12-18; $0).** The takeover repair, the cleanup
  grounds, the local-first archive and the arithmetic accepted. The final's relay copy is removed only after a
  `ufl_merge_train` closeout record shows THIS final (by sha256), this unit and both modes' evaluation complete under
  the producing session's training plan, from the producing attempt or a later resume
  (`ufl_merge.final_evaluated`, checked by `relocate_dms_option_a.py --retire` before any tombstone or relay call);
  its `--fetch` may come before the evaluation. Merge design `31b32cbc…`, training design `b97e7fec…`; diffs,
  identities and requests unchanged; quote and proposals regenerated live (09:11Z). Cleanup groups marked
  non-additive (3,222,810,624 B net). Still owed: the maintainer's review of this gate, the build grant, then the
  training grant and the cap.
- **U-FL-Merge revision (maintainer review of `f9e0acff`, 2026-12-18; $0).** `M-align-eq` and the U-FL comparison
  accepted. The build's `--resume` called a restore that recovered 0 files of this build's evidence; it now takes
  over the launcher's archive at the same relative paths (`ufl_merge_build.take_over`, manifest checked, the earlier
  report left behind, a FAILED report on failure). Dev box cleaned under existing rules: 3,222,810,624 B released,
  33.50 GiB free (`logs/maintenance/storage/devbox_cleanup_20261218.json`). Archive plan
  (`ufl_merge_design.json :: storage.archive`): init and final kept on the dev box, relay copies removed after
  verification (the init's after the training closes out; the final's after its evaluation, see above). Relay slack 3.506 GiB at the rotation peak, ~0.188 GiB
  kept after closeout; dev box peak 13.198 GiB. Identities unchanged; quote and proposals regenerated live; requests
  unchanged. A $50 top-up is planned, not received; it would not raise the $1,415 cap.
- **U-FL-Merge (maintainer brief 2026-12-17; $0; `docs/stages/stage-1/depth_recurrence/UFL_MERGE.md`).** Arm
  `depth_loop_ufl_merge_mse` (base `UFLM`), kinds `ufl_merge_build` and `ufl_merge_train`, each its own grant;
  direct comparator U-FL's sealed unit, R and V3-MSE-R as references; one seed (20260726).
  - Candidate `M-align-eq`: each multi-member span's teacher layers folded (RMSNorm gains into their readers),
    aligned onto U-FL's anchor (M-act's permutations), then 1/|S| on every slot; singletons [0], [35] U-FL's.
    Core: `layer_merge.merge_aligned_uniform`; build driver `ufl_merge_build.py`; design `ufl_merge_design.json`.
  - Checked at $0: spans imported from U-FL's sealed record; training design vs FL design and projected plan vs
    U-FL's plan, nothing outside declared fields (585 leaves, 71 changed); calibration identity on cuda equals
    DMR1 V1's; CPU tiny-model tests. Verified on CPU only, NOT on the real teacher: the init is not built.
  - Quote: build $1.44 expected, cap $3.00 (+$1 reserve), one L40S; training $27.34 expected, cap $38.00
    (+$1). Live 2026-12-17T19:49Z: $21.359 left under the cap, balance $21.358. The build fits; build and
    training together are $22.641 short. Relay 47.297 GiB free, 3.506 GiB slack at the training's save-point rotation peak; no new storage.
- **Review (2026-12-17):** the experiment, the model handoff and the closeout accepted; the last two recovery-path
  issues closed; no retraining, re-evaluation, core suite or GPU canary asked. No second seed for now (superseded for U-FL on 2026-12-20: its second seed is prepared, `UFL_SEED2.md`): a research
  priority, not a finding of equivalence, and not a claim that a second seed could not change the conclusion. Both
  finals, both FL inits and the evidence kept; no storage bought, no budget raise, no next round started, no merge.
- **Phase B (`v3_mse_fl_train_20261215_153450`, granted 2026-12-15): ALL_DONE in one attempt, $54.7794** (US-MO-1,
  2 x L40S, $2.18/h, 1,479.8 min; kind closed, $17.1887 + $1.00 void). Both arms 9,701 steps, eight verified
  rotations each (U-FL's step-3,312 save point: one real HF quota refusal, 403, accepted on the retry 2 min later;
  no relay alert, which needs two save points in a row not durable); training save points deleted by the protocol's
  rotation, nothing retired under 2.5; finals `30cf7115…` (R-FL) and `ae09d277…` (U-FL) on the relay, eval-set-1
  both modes bound to them. The teardown gate held the pod over a pair-session report path (fixed:
  `report_secured`); released by hand with the provider's confirmation about 2.6 min after the gate refused.
- **Result (`docs/stages/stage-1/depth_recurrence/V3_MSE_FL_RESULT.md`, `results/v3_mse_fl_result.json`; single
  seed, exploratory; eval-set-1 development-exposed):** 570-item static fluid core, thinking R 120 / V3-MSE-R 143 /
  R-FL 144 / U-FL 146, non-thinking 97 / 146 / 145 / 141.
  - FL − V3-MSE-R: point estimates within 1 pp, no clear extra overall gain; the intervals (item-group bootstrap at
    fixed checkpoints, no training randomness) run from about −4.8 to +4.2 pp, so equivalence is not established.
  - FL − R: +4.2 to +8.4 pp (intervals above 0), as V3-MSE-R − R; the combined recipe's, its parts not separated.
  - Thinking mode against V3-MSE-R: mean generated tokens +15.08% / +11.25%; context-limit hits 6.67% -> 14.91% /
    15.26%; degeneration stops 32.63% -> 29.12% / 26.14%. Per-axis differences are unconfirmed and exploratory.
  - Step 0: both FL inits drop teacher layer 7 (0-based) and execute layer 6 again; R-FL reads exactly as V3-MSE-R
    on logical layers 0-6 and diverges from layer 7 (norm x3.18, x330, x875 on layers 7-9); the auxiliary/base
    gradient ratio 9e4 at step 0 (R-FL), back to V3-MSE-R's range by step 100. Mechanism and long-term effect not
    separated; no rule protecting teacher layer 6/7 follows. No baseline change.
- **Last recovery-path fixes (maintainer review of `649a0034`; $0).** `results/fl_model_safety_649a0034.json`: base
  fails 5 of 5 new counterexamples, fixed 24 of 24; targeted tests 41 + 217 passed. Report section 12 of
  `docs/stages/stage-1/depth_recurrence/V3_MSE_FL_PHASE_B_MODEL_SAFETY.md`. The pair launch's artifact check
  (`arm_binding_problems`) fixed at `f9ca71f1` (it raised KeyError on a pair artifact).
- **Phase B model safety, round 2 (maintainer's sixth FL review, base `a77acf57`; budget $0).**
  - Fixed: `relay.probe` hashes small files (LFS by the server's sha256) before any adoption; `final_record` tells
    absent / complete / incomplete / unreadable / conflict, an incomplete final is repaired, recovered from a legal
    checkpoint or the unit stops; the ledger counts stored objects once; `a1_units.effective_trajectory` feeds the
    loss curve and training statistics. Rules: AGENTS 4.1 (first seed first), P8.5 (storage capacity and cost).
  - `results/fl_model_safety_a77acf57.json`: base fails 5 of 5 new counterexamples, fixed 19 of 19; rehearsal 36/36.
    Storage `results/phase_b_storage_2026-12-15.json`: 300 GB holds a 146.2 GB peak; no unauthorized storage ever.
    Readiness `results/phase_b_readiness_2026-12-15T0956Z.json`: gate ACCEPTED, fundable, plans identical, both FL
    inits complete on the relay; L40S no stock status at 09:56Z.
- **Phase B model safety (maintainer's fifth FL review, base `08e8f625`; budget $0).**
  - Accepted: the save-reliability fixes (36 runs re-run by the reviewer), the plan, design, storage and the formal
    quote; a first training's minutes-long wait for another arm's pending removal. Not granted: training, canary, evaluation.
  - P1-A: `relay.probe` reads the published record, `verify` tells an error from a mismatch, `remove`/`put` refuse a
    prefix publishing other files; reconcile adopts or protects published objects; a takeover reads the listing first
    and stops on an unsettled final. P1-B: tries of one object folded; baseline at the lower bound. P2: latest start.
  - `results/fl_model_safety.json` (relay.py real over a hub stand-in, `run_unit` on the FL plans): base fails 11 of 11
    counterexamples, fixed 14 of 14; rehearsal 36 of 36 again. Readiness `results/phase_b_readiness_2026-12-15T0913Z.json`:
    gate ACCEPTED (59.49 of 62.3 GiB), fundable ($76.1352 left, balance $76.1433), plans byte-identical; L40S one GPU
    Low, two GPUs no stock status at 09:11Z.
- **Phase B save reliability (maintainer's fourth FL review, base `02f13c2b`; budget $0).**
  - Accepted: the storage round (cleanup, three relocations, protection, capacity fix); the quote $56.48 / cap
    $71.9681 per session and cumulative / $1.00 reserve as formal. No further deletion or relocation, no storage
    bought, no cap raise. Not granted: formal training, GPU canary, evaluation.
  - P1-1: intents carry their bytes' identity; the ledger keys objects by identity and asks a same-object retry
    only what it adds; uncertain objects are probed: complete → verified, else cleaned and confirmed absent,
    unreadable → kept. P1-2: a resumed pair's capacity holds both finals (16,032,911,360 B; a first training
    unchanged, 59.49 GiB); trained units keep their relay upkeep running. P2: the relay lock takes a deadline.
  - Replay `results/fl_relay_rehearsal.json`: base fails the review's counterexamples in both orders; fixed
    accepts every scenario. Readiness `results/phase_b_readiness_20261215.json`: gate ACCEPTED (59.49 of
    62.297 GiB), budget fundable ($76.1352 left, balance $76.1433), plans byte-identical, L40S Low in 8 of 9 DCs.
- **Phase B storage and capacity (maintainer's third FL review, brief dated 2026-12-15; budget $0).**
  - Accepted: Phase A's results, R-FL's and U-FL-16's selections and mappings. Phase B stays one pod, two L40S, a
    synchronized start; no HF storage bought, no sequential single-arm runs, cap $1,415. Not authorized: Phase B
    training, a GPU canary, paid storage, a budget increase, deleting a protected model's last copy.
  - Cleanup: 25 relay transport objects and bundles (1.088 GiB; tombstones). Relocated to the dev box, verified file by
    file and structurally, relay copies deleted: R's seed-20260801 final `c3e85848…`, V3-MSE-R's final `8eef0301…`,
    R's init `a16c81ad…` (`logs/maintenance/decisions.md`, 2026-12-14). Relay headroom 42.55 -> 62.30 GiB; the
    launch's relay gate ACCEPTS the pair's 59.49 GiB. Place is resolved by `shared/artifact_location.py`; the frozen
    baseline record is unedited. AGENTS.md 2.5 now holds the lifecycle table.
  - P1: relay objects priced and admitted at formula + a measured 1 MiB allowance; replay `d39cd8c9` 2/16 save points
    durable vs fixed 16/16 (`results/fl_capacity_replay.json`). Plans: only `design_sha256` differs from the prior
    ones. Quote unchanged ($56.48 / $71.9681 / $1.00); fits $76.14 left. L40S: Low in EUR-IS-2 only (20:03Z).
- **FL round after the maintainer's review (2026-12-15 brief; project cap $1,350 -> $1,415; top-up $55 arrived).**
  - Phase A (`dms_select_fl_20261214_163419`, one L40S, 63.2 min, $1.1693 of $2.9601; kind CLOSED): R's rounds 1-13
    imported, the fork round's T11 re-scored bit for bit, rounds 14-20 searched; R-FL keeps
    0,2,3,5,6,10,13,14,15,16,17,19,25,33,34,35; U-FL-16 keeps 0,1,3,6,8,11,13,16,18,20,23,25,28,30,33,35. Each init
    checked before upload (178 tensors both ways, sources by content, T0/T35 verbatim, 2,003,851,776 parameters
    counted, clean reload, logits bitwise equal), verified on the relay, handed off, COMPLETE.
  - Review fixes at $0 (`V3_MSE_FL_REVIEW_FIXES.md`): init check (P1-A1..A3, before Phase A); pair barrier, byte relay
    ledger, pair final closeout root, per-arm resume chain, dynamic attempt budget (P1-B1..B5), each counterexample
    rerun before/after; end-to-end rehearsal of seven scenarios.
  - Plans `training_plan_depth_loop_{rfl,ufl}_mse.json` derived from the real inits, 585 leaves compared with
    V3-MSE-R's, every change declared. Phase B quote: expected $56.48, cap $71.9681 (every attempt), $1.00 reserve;
    fits the $76.14 left and the $76.19 balance. Needed then: the maintainer's grant, ~17 GiB more relay storage
    (since made, above), and 2x L40S stock (none at 17:08Z).
- **V3-MSE-R closeout finished (maintainer's second review 2026-12-13; budget $0).**
  - Accepted: the formal results, the 14 corrections, the finals record's restoration, the test isolation and the
    post-hoc diagnostics' main measurements. Registered: formal experiment COMPLETE, main results ACCEPTED, closeout
    COMPLETE (single seed, exploratory).
  - Fixed: `v3_mse_result.decoding` refuses a pooled time when any part's time is missing, zero, negative,
    non-finite or not a number (it had counted a missing time as 0 s and kept the unit's tokens); the formal result
    recomputes identically apart from `computed_utc`. Post-hoc report: the degeneration sentence (9 / 9 thinking and
    3 / 4 non-thinking transitions both ways), the 81 gains' R outcomes (77 natural wrong, 4 degeneration), training
    CE/KD "above R" scoped to interval means (127 CE and 140 KD of 970 rows below R), percentages and medians rounded
    once from the original precision; added either-mode coverage (R 149, V3 205 of 570; post hoc, not a metric) and
    the 81 gains by R's thinking answer (27 right, 54 both modes wrong). Result report: 93.9 -> 93.8, three section
    references.
  - State: `budget` names three positions by basis and time (records $63.7209, NOT headroom; the 12-03 provider
    snapshot $11.8425; the 12-13T12:39Z live read $12.285); a paid launch reads the provider live. `latest_run` and
    `running.run` derived from the newest run across experiments (they had named `a3_attempt38` and the 12-11
    diagnostic).
  - Not authorized: any grant, GPU, paid resource, training or regeneration; any V2 work; designing, preparing or
    pricing a next round; deleting or moving model assets; a budget change.
- **V3-MSE-R closeout revision (maintainer review 2026-12-13; budget $0).**
  - Decisions: main measurements accepted; single-seed exploratory, no threshold, no baseline change; all V3-MSE-R and
    R assets kept; the V2 route (V2-R included) cancelled, V2-D / V2-M records kept; Stage 1 depth OPEN.
  - Corrected (`v3_mse_result.py`, re-run): decoding by scope (720-task run vs 714 formal core vs 570 static core, the
    last two without a time of their own); 35/36 layers improved (layer 0 not) on the probe and the 64 sequences;
    `val_hidden_by_layer` exported; V2-D differs from V3 in init, schedule (25/36 positions) and the term; V3's val KD
    falls overall (9696 -> 9701 +0.00006); R's final val KD 0.4445. The formal evaluation section is byte-identical.
  - Post-hoc (`v3_mse_posthoc.py`, `results/v3_mse_r_posthoc.json`, `V3_MSE_R_POSTHOC.md`): non-thinking
    counterfactual_arith + defined_ops = 26 of +49; both naturally terminated +24 / +48; extra degeneration sits inside
    the thinking span, in inductive and grid families, and nets about zero in the paired transitions.
  - Repaired: the committed finals record `storage/finals_depth_loop_real_mse.json` was a closeout test's (INCOMPLETE);
    restored by the real retention check (COMPLETE, verified, 13:48:58Z); the test now uses its own root.
  - Not authorized: any grant, GPU, training or regeneration; any V2 work; V3-MSE-Mix, a second seed, another
    normalization, a dynamic lambda; designing or pricing a next round.
- **V3-MSE-R COMPLETE (maintainer approval 2026-12-12 after re-reviewing 5b3d8c51).**
  - Attempt 1 `v3_mse_train_20261212_115644` stopped at the engine check ($0.153; inner-model init names, repaired
    09e06b0d); attempt 2 `v3_mse_train_20261212_122313` ALL_DONE ($26.8905): 9,701 steps, final `8eef0301…` on the
    relay, eval-set-1 both modes; pod deleted, provider confirms, watchdog ended.
  - Static fluid core vs R s20260726: thinking 143 vs 120 (+4.04 pp [+0.52, +7.54]), non-thinking 146 vs 97 (+8.60 pp
    [+4.90, +12.22]); final validation KD 0.3958 (V2-D 0.4051, R 0.4445); 36-layer probe relative squared error 0.139
    (35/36 layers improved; V2-D 2.044, another init and schedule); 36 vs 16 logical block executions per token (KV per
    token likewise 2.25x), measured decoding 0.26-0.70x R's. Single seed, combined scheme; no baseline change.
  - Report `docs/stages/stage-1/depth_recurrence/V3_MSE_R_RESULT.md`; result `results/v3_mse_r_result.json`; grant
    CLOSED ($10.9565 + $1 void). Ledger 2026-12-13T12:39Z: committed $1,337.715, $12.285 left, balance $22.31.
- **V3-MSE-R review fixes (maintainer 2026-12-12, after reviewing 6792129f; budget $0).**
  - Science passed and frozen; budget option selected: $38 per session, $38 over all attempts, $1 reserve ($39).
  - Fixed: the finiteness checks hold only detached scalars and the monitor's passes build only the terms they weigh
    (an unweighted branch's graph had outlived its micro-batch); integer-tick search of the driver minutes (the float
    bisection looped at $37.9076); every attempt's cap, minutes and training deadline recomputed at issue from what is
    left and from the earlier attempt's secured evidence (`depth_merge/attempt_budget.py`); the learning rate written
    only after every check; refusal evidence secured per attempt; kd_chunk 256 recorded as a new identity.
  - Quote through the launcher: 1,869.9 driver minutes, all-in $37.9981, training deadline 28.07 h (22.5% margin),
    expected $27.35. Ledger 2026-12-12T11:05Z: committed $1,310.6715, $39.3285 left, balance $49.35; no pod or volume.
- **V3-MSE-R formal recovery (maintainer 2026-12-11, after reviewing 6aef60c2; budget $0).**
  - Frozen: L_total = 0.25 CE + KD + 2.5 L_MSE (`relative_squared_error_v1`, all 36 logical layers, the KD rows); R's
    untrained init; seed 20260726; 9,701 steps; monitor steps 100 / 1,212 / 3,636 / 6,060 / 8,484 / 9,701 (step 0
    reused from the diagnostic).
  - Prepared: arm `depth_loop_real_mse`, kind `v3_mse_train` (DMR1 chain); design `v3_mse_training_design.json`;
    plan, REAL init record, preflight PASSED against R's unit (R control re-scored 120/570 and 97/570), proposal
    `plans/proposal_v3_mse_train.json` (then quoted $36 / $38 / $1; replaced 2026-12-12 by $38 / $38 / $1).
  - Core fixes: per-token non-finite checks, non-finite refusal of the update and of checkpoints, read-only
    `gradient_monitor`; the diagnostic result re-exported as strict JSON.
  - Report: `docs/stages/stage-1/depth_recurrence/V3_MSE_R_TRAINING.md`. NOT authorized: the training, a canary,
    eval-set-1, V2-R, V3-MSE-Mix, another normalization, a second seed, a dynamic lambda, a cap raise.
  - Ledger 2026-12-11T20:14Z: committed $1,310.6868, $39.3132 under the $1,350 cap, balance $49.35; no pod or volume.
- **V3-MSE diagnostic (maintainer 2026-12-11; DMR1 variant 3 revised).**
  - Design: R's untrained init on 36 logical layers, block 14 (teacher layer 25) run 9 times, plus a hidden-state MSE on
    every logical layer. Design and references: `docs/stages/stage-1/depth_recurrence/README.md` sections 6-7; report:
    `docs/stages/stage-1/depth_recurrence/V3_MSE.md`; result: `logs/stages/stage-1/depth_recurrence/results/v3_mse_diagnostic.json`.
  - Diagnostic COMPLETE: `v3_mse_diag_20261211_101527`, US-NC-1, $0.3137; attempt 1 was refused at setup ($0.0924,
    repaired). Grant `dmr1_v3_mse_diag_grant.json` CLOSED, $0.4061 spent.
  - At the init, ||g_k|| / ||g_base|| at lambda = 1: raw 3.21, layer 0.076, token 0.090. The cosine with CE + KD is
    0.35-0.38, and layer x token is 0.987. The 9-call block is the least aligned (0.18). The step costs about +2%; the
    formal peak is about 40.1 GiB, and a single-seed recovery about $27.3-27.5.
  - Recommendation (token-normalized MSE, lambda 2.5) accepted and frozen by the maintainer (entry above).
- v1.1-mix $0 corrections, 2026-12-11:
  - the isolation wording narrowed to what the audit covers (`results/isolation_scope_check.json`);
  - the margin diagnostic's closeout addendum;
  - a real teardown-gate test (`depth_merge/tests/gate_harness.py`).
- Ledger 2026-12-11T10:37:31Z: committed $1,310.6868, $39.3132 under the $1,350 cap, balance $49.35.
- Maintainer 2026-12-11 (`logs/stages/stage-1/depth_margin_selection/budget/decisions.md`): v1.1-mix's formal results accepted; R stays `stage1.depth.real_margin_v1`; no second v1.1-mix seed; v1.1-mix has no evidence to replace R.
- Margin-retention diagnostic COMPLETE (`dms_margin_diag_20261210_182726`, EU-NL-1, 18.22 min, $0.3351; report `docs/stages/stage-1/depth_margin_selection/V1_1_MIX.md` section 6; result `logs/stages/stage-1/depth_margin_selection/results/margin_diagnostic.json`): both inits reproduce their selection J/P/Q bit for bit; recovered J R s20260726 0.068676, R s20260801 0.071817, v1.1-mix 0.071341 (teacher 0.117365); the init increment +0.013971 shrank to +0.002665, below R's seed-to-seed +0.003141; A_pref 91.45 / 91.47 / 89.90%. The teardown gate held the pod on a report-path gap (deleted by hand, repaired; `logs/experiences/stage-1/records/a-gate-on-a-file-is-tested-on-its-writer-s-output.md`).
- v1.1-mix recovery COMPLETE (`dms_train_mix_20261209_093937`, $16.0372; V1_1_MIX.md section 4): static fluid core thinking R 120 / v1.1-mix 112 (-1.40 [-4.56, +1.78]), non-thinking 97 / 97.
- Grants `dms_mix_select`, `dms_train_mix`, `dms_margin_diag` CLOSED (remainders void). Ledger 2026-12-10T18:50:37Z: committed $1,310.3428, $39.6572 under the $1,350 cap, balance $49.7525.
- Weights: v1.1-mix's init `71a5930d…` and final `e43e1229…` RETIRED 2026-12-10 (AGENTS.md 2.5, maintainer closeout decision; tombstones `relay_20261210_dms_depth_margin_mix_*`; `logs/maintenance/decisions.md` 2026-12-10); the diagnostic's transfer copy of R's seed-20260726 final removed. R's init `a16c81ad…` (relay) and finals `e8b05426…` (dev box) / `c3e85848…` (relay) untouched. Relay 29.73 GiB used, 57.80 GiB headroom (18:55Z).

**V1.1-MIX SELECTION (kind `dms_mix_select`): COMPLETE 2026-12-08, reviewed and accepted by the maintainer 2026-12-09.**
- Report `docs/stages/stage-1/depth_margin_selection/V1_1_MIX.md` (section 0); result `logs/stages/stage-1/depth_margin_selection/results/mix_selection.json`; design `configs/stages/stage-1/depth_margin_selection/mix_design.json` (consistency gates registered before formal scoring).
- Only segment 2 merged (Alpha of teacher blocks 8-9 at 8's place); the other nine Keep, the 26-33 run included: 16 layers, parameters as R. J(R) 0.094274 -> 0.108245 (+0.013971) on the selection's calibration pairs only (not eval-set-1, not after recovery).
- Gates: J(R) bit for bit twice; bypass vs standalone and vs DMS's recorded J(R) |dJ| = 0.0; final standalone vs selection |dJ| = 0.0.
- New init `c9912f82…` (model.safetensors `71a5930d…`) on the relay, verified and handed off; record `logs/stages/stage-1/depth_margin_selection/inits/depth_margin_mix/init_record.json`; relay 33.33 GiB used, 54.19 GiB headroom.
- `dms_mix_select` CLOSED: $1.9797 over two attempts (attempt 1 stopped at its base gate, $0.1635, repaired); committed $1,294.1080, $15.8920 under the $1,310 cap (22:34Z), balance $66.11. Recovery training was authorized 2026-12-09 (cap raised to $1,350) and is COMPLETE; the init's weights were retired 2026-12-10 (above).

**STAGE 1 DEPTH INITIALIZATION BASELINE: R (maintainer decision 2026-12-08). NOTHING RUNNING; NOTHING BILLING: NO POD, NO VOLUME.**
- Cite `configs/stages/stage-1/depth_initialization_baseline.json` (`stage1.depth.real_margin_v1`) through `stages.depth_margin_selection.baseline` (`resolve`, `initialization`, `comparator(seed)`); AGENTS.md 4.3; decision `logs/stages/stage-1/depth_margin_selection/budget/decisions.md` 2026-12-08. The forward baseline (`configs/shared/baselines/selection.json`, v3) is unchanged.
- Same teacher and 36 -> 16: reuse R's init `a16c81ad…` (artifact `f7bff85a…`, relay). Seed-matched comparators: 20260726 -> R final `e8b05426…` (dev box), 20260801 -> R final `c3e85848…` (relay), with the existing evidence.
- Per-item diagnostic (thinking; `results/item_diagnostic_thinking.json`, REPORT_SEED2.md 3a): deduction 18 -> 0 = R net -17, D net +1; compositional 14 -> 1 = R -8, D +5; R's lost items mostly answered-and-wrong (38 of 46 natural terminations).
- Cleanup (`logs/maintenance/storage/checkpoint_cleanup_20261208.json`): retired the residual and end-residual inits and finals (relay, 22.39 GiB) and D's init and seed-20260726 final plus v1-new's init (dev box, 15.31 GiB); tombstones `*_20261208_*`. Relay 58.05 GiB free (29.48 GiB used); dev box 53.91 GiB free.

**REAL-MARGIN SECOND SEED (STAGE 1, `depth_margin_selection`, kind `dms_train_real_s20260801`): COMPLETE 2026-12-08 -- WAITING FOR REVIEW; NOTHING RUNNING; NOTHING BILLING: NO POD, NO VOLUME.**
- Report `docs/stages/stage-1/depth_margin_selection/REPORT_SEED2.md`; results `logs/stages/stage-1/depth_margin_selection/results/comparisons_two_seeds.json` (descriptive; each item's two seeds kept paired); D's seed-20260801 control VERIFIED (`results/control_depth_only_s20260801.json`).
- Static fluid core, thinking / non-thinking: R-D seed 20260726 +4.91 [+1.78, +8.04] / -0.53; seed 20260801 -0.35 [-3.84, +3.12] / +1.75 [-1.89, +5.30]; two seeds +2.28 [-0.09, +4.69] / +0.61 [-2.02, +3.25]; R seed-to-seed -4.04 [-7.17, -0.88] in thinking. Final validation KD 0.4404 (first seed 0.4445).
- Session `dms_train_real_s20260801_20261207_095731` $16.6257 (US-MO-1, 898 min, one attempt); grant CLOSED (remainder void); committed $1,292.1910 of $1,310 at 01:32Z ($17.8090 left), balance $68.07.
- Weights: the untrained init and the second seed's final `c3e85848…` on the relay; the first seed's final on the dev box (all three now the depth baseline's anchors); the pure-gradient init's weights deleted 2026-12-07 (maintainer; tombstone `relay_20261207_dms_depth_margin_grad_init`).

**DEPTH END-RESIDUAL SELECTION (STAGE 1, `depth_end_residual_selection`): COMPLETE 2026-12-07 -- WAITING FOR REVIEW; NOTHING RUNNING; NOTHING BILLING: NO POD, NO VOLUME.**
- Report `docs/stages/stage-1/depth_end_residual_selection/REPORT.md`; comparisons `logs/stages/stage-1/depth_end_residual_selection/results/comparisons_seed20260726.json` (one seed, descriptive; every condition read checked as its registered result).
- Static fluid formal core (570 items), thinking / non-thinking: end residual 15.44% / 14.56%; F-D -0.70 [-3.55, +2.11] / -2.98 [-5.84, -0.18]; F-G +2.63 / +1.93; F-R -5.61 [-8.54, -2.67] / -2.46; F-E -1.40 / -2.46. Final validation KD 0.4190 (D 0.4104). Thinking context-limit hits 20 (D 31).
- Sessions, one attempt each: select `ders_select_20261206_120129` $3.5639 (kept 0, 1, 4-7, 17-19, 22, 24, 27, 31, 33-35; init `51fe0f17…`; not a reuse); train `ders_train_20261206_151957` $17.4906 (9,701 steps, final `2c207a3a…`, both modes). No stop rule, no protocol change, no takeover.
- Grants ders_select and ders_train CLOSED (remainders void); committed $1,275.6558 of $1,310 at 07:13Z ($34.3442 left).
- Weights: init and final RETIRED 2026-12-08 (maintainer cleanup; tombstones `relay_20261208_ders_*`); records and sealed sets stay.

**DEPTH MARGIN SELECTION (STAGE 1, `depth_margin_selection`): ROUND 8 COMPLETE 2026-12-05 -- WAITING FOR REVIEW; NOTHING RUNNING; NOTHING BILLING: NO POD, NO VOLUME.**
- Report `docs/stages/stage-1/depth_margin_selection/REPORT.md`; comparisons `logs/stages/stage-1/depth_margin_selection/results/comparisons_seed20260726.json` (one seed, descriptive).
- Static fluid formal core (570 items, 558 groups), thinking / non-thinking: D 16.14% / 17.54%; real margin 21.05% / 17.02% (R-D +4.91 [+1.78, +8.04] / -0.53 [-3.68, +2.77]); pure gradient 12.81% / 12.63% (G-D -3.33 [-6.56, -0.34] / -4.91 [-7.84, -2.10]). Final validation KL D 0.4104, real 0.4445, gradient 0.5029.
- Sessions: select `dms_select_20261203_183219` $6.9961; real `dms_train_20261204_214016` $15.6994; gradient `dms_train_20261204_005858` (final lost at the upload, repaired) + four failed takeover draws + `dms_train_20261204_175158` $3.9182 = $20.9050. Waste about $5.30 (lessons `logs/experiences/stage-1/`).
- Grants: dms_generate, dms_resample, dms_select and dms_train all CLOSED (remainders void); experiment total $44.6419; committed $1,238.2734 of $1,310 at 12:05Z.
- Weights: the real-margin final on the dev box (`storage/finals_<arm>.json`, relay copies retired); the pure-gradient final's weights retired 2026-12-06 (maintainer, dev-box disk; tombstone `devbox_20261206_dms_depth_margin_grad_s20260726_final`; its record and sealed sets stay); the real-margin init on the relay (both seeds stage it); the pure-gradient init's weights deleted 2026-12-07 (maintainer; tombstone `relay_20261207_dms_depth_margin_grad_init`; its record stays).

**DEPTH RESIDUAL SELECTION (STAGE 1, `depth_residual_selection`): COMPLETE 2026-12-06 -- WAITING FOR REVIEW; NOTHING RUNNING; NOTHING BILLING: NO POD, NO VOLUME.**
- Report `docs/stages/stage-1/depth_residual_selection/REPORT.md`; comparisons `logs/stages/stage-1/depth_residual_selection/results/comparisons_seed20260726.json` (one seed, descriptive).
- Static fluid formal core (570 items, 558 groups), thinking / non-thinking: residual 16.84% / 17.02%; E-D +0.70 [-2.46, +3.85] / -0.53 [-3.74, +2.69]; E-G +4.04 [+0.87, +7.24] / +4.39 [+1.58, +7.29]; E-R -4.21 [-7.41, -1.03] / 0.00 [-3.16, +3.11]. Final validation KL 0.4603 (D 0.4104, real 0.4445). Init margin -0.0490 (diagnostic only).
- Sessions, one attempt each: select `drs_select_20261205_122840` $0.7846 (kept 0, 5-17, 34, 35; not a reuse); train `drs_train_20261205_131358` $15.6089 (9,701 steps, both modes). No stop rule triggered; no protocol change.
- Grants: drs_select and drs_train CLOSED 2026-12-06 (remainders void); committed $1,254.6397 of $1,310 at 03:22Z ($55.3603 left).
- Weights: init `52e2a262…` (artifact `04f38895…`) and final `e5797762…` RETIRED 2026-12-08 (maintainer cleanup; tombstones `relay_20261208_drs_*`); records and sealed sets stay.

**P1 (DEPTH REASONING IMPORTANCE, STAGE 1, `depth_reasoning_importance`): MEASUREMENT COMPLETE 2026-12-02, WAITING FOR REVIEW -- NOTHING RUNNING; NOTHING BILLING: NO POD, NO VOLUME.**
- Report `docs/stages/stage-1/depth_reasoning_importance/REPORT.md`; design `configs/stages/stage-1/depth_reasoning_importance/design.json` (amendment 1: complete-turn readout, before any importance measurement); results `logs/stages/stage-1/depth_reasoning_importance/results/p1_measurement.json`.
- First-order gradient importance vs the REAL single-block deletion on the full teacher (non-thinking direct-decision proxy, 4 static types, measurement + independent validation sets): Spearman +0.158 [+0.083, +0.280] / +0.268 [+0.132, +0.331]; sign agreement at chance; Top-4/6/8 hold the least damaging block (25), regret 0, in this one round only; existing metrics rank damage better (rho 0.48-0.76) but miss block 25. Recommendation: no gradient-only Top-4/Top-6 prefilter on this evidence.
- Money: kind `p1_dri_measure` closed, $1.6185 of $8.00 over four runs, $6.3815 and the $1.00 reserve void; committed $1,193.64 (unposted tails counted), $16.36 left under the cap, balance $16.40 (21:57Z).
- Not started: the 36 -> 16 search, recovery training, a second seed, V1/V2/V3, Stage 6.

**V1-MIX (DMR1-M arm `depth_merge_mix`, STAGE 1): INITIALIZATION SELECTION COMPLETE 2026-12-02 -- NO NEW INITIALIZATION (every span kept D's block) -- NOTHING RUNNING; NOTHING BILLING: NO POD, NO VOLUME.**
- Report `docs/stages/stage-1/reasoning_inheritance/DMR1_REVIEW.md` section 0V; result `logs/stages/stage-1/depth_merge/results/mix_selection.json`; design `configs/stages/stage-1/depth_merge/mix_design.json`.
- Per span Keep / Alpha (V1's M-act) / Delta (unit difference sum) scored as whole students by the teacher KL on calib.hybrid_d4_base@v2: D 3.4558, every Alpha and Delta higher, Keep nine times; held-out D 3.4694 (state_eval_hybrid@v3).
- The final is D: D's training and evaluation stand; no V1-mix training. Selection kind closed: $0.6924 of $4.50 over three runs, $3.8076 void.
- Budget records now live in each experiment's `budget/` (index `logs/budget.md`).

**DMR1 VARIANT 1 (ALPHA-MERGED INIT AT SOB1'S DEPTH STRUCTURE, THEN SOB1'S DEPTH RECOVERY): STOPPED BY THE MAINTAINER DURING SEED 2 (2026-11-28) -- NOTHING RUNNING; NOTHING BILLING: NO POD, NO VOLUME.**
- Report `docs/stages/stage-1/reasoning_inheritance/DMR1_REVIEW.md` section 00; decisions.md 2026-11-28.
- Seed 20260726 complete (final `ed0ee3e1...`, relay; resumed once from save point 6,624 after attempt 1's
  poll-limit teardown, repaired in core: `session_runner.poll_lifetime`). On the static fluid core, descriptive and
  one seed, V1 is below SOB1's same-seed depth-only:
  - thinking: 12.28% vs 16.14%, −3.86 pp [−6.79, −0.87];
  - non-thinking: 12.11% vs 17.54%, −5.44 pp [−8.39, −2.46].
- The pre-fixed seed-1 rule read CONTINUE (`runs/dmr1_merge_train_20261127_201532/evidence/seed1_stop_check.json`).
  The maintainer then stopped seed 20260801 at step 6,590 of 9,701. Its last durable save point is step 5,520
  (model, optimizer, RNG, data position); the maintainer then ABANDONED its resume and the save point was retired
  (2026-11-28, storage option (a), tombstone relay_dmr1_merge_train_20261127_201532_depth_merge-s20260801_step_005520).
  Not the registered two-seed completion; C1 not tested.
- Money: training kind $26.7722 of $64.46 (two attempts); build kind $1.6091 of $5.43. Neither grant carries over.

**DMR1 VARIANT 2 (STAGE 1: RECURRENT EXECUTION, STAGE 3 RECOVERY, SEED 20260726): COMPLETE -- V2-D (2026-11-30) AND THE NEW V2-M (2026-12-02), R1-R4 COMPUTED, BOTH ARMS' GRANTS CLOSED -- NOTHING RUNNING; NOTHING BILLING: NO POD, NO VOLUME.**
- Report `docs/stages/stage-1/reasoning_inheritance/DMR1_REVIEW.md` sections 0M (V2-M, R1-R4) and 0Z (V2-D); design
  `configs/stages/stage-1/depth_recurrence/design.json`; decisions.md 2026-11-30 to 2026-12-02; result
  `logs/stages/stage-1/depth_recurrence/results/recurrence_seed20260726.json`.
- Arms, each block run once per teacher layer of its span on 36 logical layers:
  - V2-D `depth_loop_kept`: SOB1's 16 kept blocks from D's init; final `b5d60710...` (moved to the dev box 2026-12-04, its weights retired 2026-12-06 by the maintainer; record and sealed sets stay);
  - V2-M `depth_loop_split`: v1-new's untrained 18-block init `1d556a8d`; final `2cfa7bed...` kept on the relay.
- V2-M's runs, one L40S at $1.09/h:
  - `dmr1_loop_train_20261130_185329`, $0.9806: out of memory at step 257; the registered step `loss.kd_chunk`
    512 -> 256 adopted;
  - `dmr1_loop_train_20261130_195548`, $20.2887: 7,485 steps, save points to 6,624 verified; out of memory at step
    7,486; repaired with the gradients' host offload between micro-batches (same update rule, execution only;
    bitwise equality checked on CPU only, not on the GPU);
  - `dmr1_loop_train_20261201_143710`, $10.4315, COMPLETE: resumed save point 6,624, steps 6,625-9,701, peak 40.26
    GiB allocated, both modes evaluated, pod gone and provider-confirmed.
- Static fluid formal core (570 items; descriptive, one seed, not FLOPs-matched, eval-set-1 development-exposed),
  thinking / non-thinking:
  - V2-M 16.14% / 17.37%, v1-new 15.79% / 16.84%, V2-D 18.07% / 18.60%, D 16.14% / 17.54%;
  - R1 = V2-D − D: +1.93 pp [−1.39, +5.18] / +1.05 pp [−1.76, +3.89];
  - R2 = V2-M − v1-new: +0.35 pp [−2.48, +3.18] / +0.53 pp [−2.46, +3.53];
  - R3 = V2-M − V2-D: −1.93 pp [−5.10, +1.22] / −1.23 pp [−4.29, +1.76];
  - R4 = (V2-M − v1-new) − (V2-D − D): −1.58 pp [−6.15, +3.01] / −0.53 pp [−4.52, +3.50];
  - thinking terminations (natural / degeneration / context limit): V2-M 424 / 117 / 29, V2-D 358 / 164 / 48.
- Money: V2-D $27.8947 of $56.56, remainder $28.6653 VOID (`arms_closed.depth_loop_kept`); V2-M $31.7008 of $49.00,
  remainder $17.2992 VOID (`arms_closed.depth_loop_split`); neither moved anywhere. Project committed $1,191.34 of
  the $1,210.00 cap; balance $18.67 (00:16Z 2026-12-02).
- Storage (`plans/storage_plan.json`, live 00:20Z): relay 50.68 GiB used, 36.89 GiB headroom; kept: both V2 finals,
  D's init, v1-new's init and final.
- Not started (the maintainer's decision): a second seed, V3, any other experiment.

**DMR1 V1-NEW (STAGE 1: SOB1'S DEPTH SELECTION, RUNS OF >= 3 REMOVED LAYERS MERGED INTO A NEW LAYER, 18 LAYERS / 2,205,713,408 PARAMETERS, STAGE 3 RECOVERY, SEED 20260726): COMPLETE AND KEPT (reviewed 2026-11-29: no second seed, no matched control); ITS KINDS CLOSED -- NOTHING RUNNING; NOTHING BILLING: NO POD, NO VOLUME.**
- Report `docs/stages/stage-1/reasoning_inheritance/DMR1_REVIEW.md` section 0X (0W: the design); decisions.md
  2026-11-29; result `logs/stages/stage-1/depth_merge/results/split_seed20260726.json`.
- Runs, one L40S at $1.09/h:
  - build `dmr1_split_build_20261128_171251`, $0.6693, COMPLETE: init `1d556a8d...` on the relay;
  - training `dmr1_split_train_20261128_180923`, $0.1779: a measured out-of-memory error in AdamW's multi-tensor
    step, repaired as an execution-only deviation (`configs/stages/stage-1/depth_merge/execution.json`);
  - training `dmr1_split_train_20261128_184258`, $16.2468, COMPLETE: 9,701/9,701 steps, peak 41.39 GiB, final
    `2ffba057...` kept on the relay, both modes evaluated, pod gone and provider-confirmed.
- Static fluid formal core (570 items; descriptive, one seed, NOT parameter-matched, eval-set-1
  development-exposed), thinking / non-thinking:
  - v1-new 15.79% / 16.84%, D 16.14% / 17.54%, M (V1) 12.28% / 12.11%;
  - v1-new - D: -0.35 pp [-3.51, +2.83] / -0.70 pp [-3.71, +2.13];
  - v1-new - M: +3.51 pp [+0.70, +6.35] / +4.74 pp [+1.93, +7.42].
- Money: build kind $0.6693 of $4.30; training kind $16.4247 of $35.94; both kinds CLOSED in code 2026-11-29 (remainders
  void; V1's two kinds likewise).
- Kept: v1-new's init (now V2-M's base), its final and its full evidence; not retired for V2.

**SOB1 (STAGE 1 SINGLE-OPERATOR COMPRESSION AT N ~ 2): COMPLETE (2026-11-25) -- NOTHING RUNNING; NOTHING BILLING: NO POD, NO VOLUME.**
- Report `docs/stages/stage-1/single_operator_budget/REPORT.md`; decision `logs/stages/stage-1/single_operator_budget/
  results/study_completion.json` (COMPLETE: 6/6 finals, 12/12 sets, one protocol per mode); decisions.md 2026-11-25.
- Result, static fluid formal core (570 items, 558 groups, both seeds pooled, Holm m = 3 per mode):
  - thinking (primary): FFN + attention 32.72% > residual width 29.56% (+3.16 pp [+0.35, +6.03], p 0.031) > depth
    16.75% (each pair rejected);
  - non-thinking: FFN + attention 29.82% and residual width 31.75% NOT_DISTINGUISHED (−1.93 pp, p 0.160), both above
    depth 17.54% (p < 0.0001).
  - Teacher 85.79% / 70.53%; untrained arms 0%. "Compress depth first at N ≤ 2" is not supported here.
  - eval-set-1 is development-exposed. Scope: ~2.0B, the registered initialization, one recovery recipe. The
    intervals and the test work over items with each arm's two checkpoints fixed, so they do not measure training randomness; two
    seeds agreeing in sign is limited evidence about it (REPORT.md section 5).
- Runs, one L40S at $1.09/h, each once, ALL_DONE, pod gone and provider-confirmed, no out-of-memory, recipe
  unchanged:
  - `sob1_train_residual_width_20261121_074426` $42.6771, peak reserved 43.40 / 43.70 GiB;
  - `sob1_train_depth_only_20261122_223829` $31.6179, 40.90 / 40.98 GiB;
  - `sob1_train_ffn_attention_20261124_033254` $37.7671, 42.89 / 42.51 GiB (of 44.39).
- Money: total $112.0621 (expected $114.70; ceiling $185.87).
  - The kind is closed (`kinds.sob1_train.closed`, `phase_2_closed` in the phase-2 grant); the $73.8079 remainder
    and the $1.00 reserve lapse.
  - Provider balance $235.8108 → $123.7283 (−$112.0825). Billing settled 2026-11-25 18:46Z: $112.0825 for the three
    pods (+$0.0204 against the records; grant `phase_2_closed.provider_settlement`). Project: $1,086.2713 committed,
    $74.7887 under the $1,161.06 cap.
- Finals:
  - residual width `00b430fd…` / `b701868f…` and depth `5635c33e…` / `e4159f1f…` on the dev box
    (`~/aad-artifacts/stage1_single_operator_budget/<arm>-s<seed>/final/`), their relay copies retired
    (tombstones `relay_sob1_train_*`);
  - FFN + attention `589acf28…` / `64292e50…` on the dev box since 2026-11-26 (moved from the relay, maintainer storage
    option a; relay copies retired, tombstones `relay_sob1_train_ffn_attention_*`).
  - Since retired from the dev box (maintainer, disk): the three seed-20260801 finals 2026-12-01
    (`devbox_20261201_sob1_*`); the width and FFN + attention seed-20260726 finals and both their inits 2026-12-06
    (`devbox_20261206_sob1_*`). D's final `5635c33e…` and init stay. Records and sealed sets of every unit stay.

  Paths and sha256: REPORT.md section 8, `storage/local_retention_phase2.json`.
- Owed to the maintainer: the review of the report, when to merge, and the next round's path. The six finals stay at
  their approved placement; the three phase-1 initializations are kept until the next round's plan is fixed, then
  decided by its explicit consumers (AGENTS.md 2.5). Re-hashed and relay-listed 2026-11-26: registry, records and
  storage agree.
- Architecture check (`tests/architecture/test_cuda_surface_preserved.py`): the five core files SOB1 changed
  (DEPTH resume and progress, the trainer's memory probe and OOM phase record) are declared as round `181f2d22`;
  the OOM phase record's extra-stream case was corrected.
- Phase 1: `sob1_phase1_20261119_194259`, $4.4348, COMPLETE and closed in code.

**Baseline (maintainer, 2026-11-18):** TPI1's A (teacher-parent initialization) is the reasoning-inheritance research's
default baseline; B a historical reference (`docs/stages/stage-1/reasoning_inheritance/README.md`; decisions.md
2026-11-18).

**TPI1 (STAGE 1 TEACHER-PARENT INITIALIZATION): COMPLETE AND CLOSED (2026-11-18) -- NOTHING RUNNING; NOTHING BILLING: NO POD, NO VOLUME.**
- Design `configs/stages/stage-1/teacher_parent_initialization/design.json`; report
  `docs/stages/stage-1/teacher_parent_initialization/REPORT.md`. A_teacher_parent (every selection on the original
  teacher; the residual PCA from the teacher's statistics at the kept layers) against B_packed_top1 (A-MIX-6cat-sr,
  reused) after the same Stage-3 recipe, two seeds, both modes, all of eval-set-1.
- Result (`logs/stages/stage-1/teacher_parent_initialization/analyses/teacher_parent.json`, formal): thinking-mode
  static fluid core, both seeds pooled, A 11.67% vs B 10.26%, +1.40 pp, p 0.195, interval [-0.53, +3.45] pp:
  NOT_DISTINGUISHED (not equivalence). Non-thinking +2.37 pp, descriptive (fixed sequence). Both seeds agree in sign.
  A starts far worse (step-0 validation CE 22.09 vs 7.32; state KL 19.58 vs 6.78) and ends lower in validation CE in
  both seeds. eval-set-1 is development-exposed.
- Runs: init `tpi_init_20261117_142049` ($0.4217); `tpi_train_20261117_145734` aborted at $0;
  `tpi_train_20261117_145939` lost to the provider at step 2540 ($3.0779; `evidence/failure.json`);
  `tpi_train_20261117_180111` resumed the verified step_002208 save point and completed both seeds ($19.6325).
- Closed on the grant's own terminal condition (`logs/stages/stage-1/teacher_parent_initialization/budget/approvals/stage1_teacher_parent_init_grant.json ::
  closed`): $23.1321 of $31.50; $8.3679 and the $1.00 reserve lapse. `require_open` refuses TPI1 issue and launch.
- Storage: A's init, mapping, statistics and both finals on the dev box only for the weights (kept 2026-11-19: the baseline's)
  (`~/aad-artifacts/stage1_teacher_parent_init/`, `storage/local_retention.json`); the relay weight copies retired
  2026-11-18 (tombstones `relay_20261118_tpi1_*`); mapping, statistics and the evidence archive also on the relay.
- After closeout ($0): `restore_final` reads the resumed completion record, save points and finals hand off on
  the relay before any deletion, the protocol check records missing fields; re-check of all four cells agrees item
  by item (REPORT section 10). A merge into `main` is the maintainer's.
- Owner: `logs/stages/stage-1/teacher_parent_initialization/budget/decisions.md` 2026-11-18.

**RI-S1 (STAGE 1 STRUCTURAL ABLATION): COMPLETE AND CLOSED (2026-11-14) -- NOTHING RUNNING; NOTHING BILLING: NO POD, NO VOLUME.**
- Branch `research/reasoning-inheritance` from `main` `50ed1a4f` (not merged). Four untrained groups from one frozen
  mapping of the packed search's Top-1 (mapping digest `91343366...`, historical Top-1 reproduced exactly): T, D (8 of
  36 blocks removed), W (FFN, width, query heads), DW (both); state evaluation and all of eval-set-1 in both modes.
- Result (`logs/stages/stage-1/reasoning_inheritance/analyses/structural_ablation.json`; report
  `docs/stages/stage-1/reasoning_inheritance/REPORT.md`): static fluid T 89.6% / 68.9% (thinking / non-thinking),
  D 5.6% / 7.9%, W and DW 0 on every formal unit; interactive episodes T 43.1% / 34.0%, the rest 0. Only T-D and the
  state KL (D 0.65, W 6.45, DW 6.78) have range; on eval-set-1 correctness the W/DW contrasts and the interaction are
  floor-limited. eval-set-1 is development-exposed. D's losses: degeneration stops in thinking mode; in non-thinking
  mode 162 of its 308 well-formed static replies state no answer the scorer reads, 101 a wrong one, 45 are correct.
  Corrections after review (three rounds): REPORT.md section 12 (no score changed). Teacher reuse: a missing prompt
  field is never a match; the non-fluid prompts' content identity is derived from the commits that ran and the
  dev-box rendering of the registered items, not compared (`analyses/teacher_reuse.json` v2).
- Engineering: vLLM V1 `abort_request` takes a list; the shared runners passed a bare id, so degeneration-stopped
  requests ran on to the context (sealed records unaffected, 8,881 stops checked; fixed `30494d3b`).
- Closed by the maintainer 2026-11-14 (the grant's `closed` block): $19.9554 of $35 over six attempts; $15.0446
  lapsed. `require_open` refuses RI-S1 issue and launch.
- Storage (maintainer 2026-11-14, `logs/maintenance/decisions.md`): D, W and DW (DW = the packed Top-1), the mapping,
  the teacher tokenizer / template and source records on the dev box only,
  `~/aad-artifacts/stage1_reasoning_inheritance/913433664fce0fed/`
  (`logs/stages/stage-1/reasoning_inheritance/storage/local_checkpoints.json`); their relay weight copies deleted
  (8.44 GiB freed). The three volumes `thprcgh7s9`, `4rhubprswo`, `am5m373kuq` deleted 10:46Z, provider-confirmed;
  the eight Stage-3 weights retired from the dev box, and A-MIX-6cat-sr-s20260801's relay copy at 13:10Z (no
  consumer; tombstones). Evidence archives stay on the dev box and relay. The 29 older relay weight files were
  then audited object by object (`logs/maintenance/inventories/relay_weight_audit_20261114.json`): 24 retired under
  AGENTS.md 2.5 (38.86 GiB; E1 x6, Stage-0 finalists x12, the D3 product, Stage-3 s1/s2 x5), 6 kept with their uses
  (0.6B init and its random control, two permanent controls, D4-Augmented's D4 Top-1 for the pending independent-gated
  proposal, RI-S1's mapping). Relay LFS 25.30 GiB. Tombstones keep a recipe's kind, byte identity and same-hash
  copies apart; D's and W's byte-identical rebuild is not yet verified (not shown impossible).
- Dev box 95% used, 11 GB free (2026-11-15, after the two RI-LM1 deltas, 2.3 GiB).
- RI-LM1 (layer merging at D's fixed structure) -- COMPLETE and CLOSED 2026-11-15
  (`docs/stages/stage-1/reasoning_inheritance/LAYER_MERGE_REPORT.md`): both training-free merges are WORSE than
  deletion on the registered primary comparison (thinking-mode static fluid: M-avg 0.00%, M-act 0.35%, D 5.61%; Holm
  p 2e-5 each); every other unit points the same way (descriptive). Two attempts, $4.0989 of the $13.00 ceiling, the
  rest lapses. Kept on the dev box: D (protected) plus each candidate's verified span-block delta
  (`storage/layer_merge_local.json`); the relay deltas retired, the statistics and the evidence archive kept.
- Live 2026-11-15T14:19Z (`shared.project_position`): balance $12.57, $966.19 of $1,000 committed, $0.00/h, 0 pods,
  0 volumes. A merge into `main` and
  any follow-up study are the maintainer's.
- Owner: `logs/stages/stage-1/reasoning_inheritance/budget/decisions.md` 2026-11-13 / 11-14 / 11-15.

**RESEARCH A: CLOSED (maintainer, 2026-11-11) -- CURRENT_METHOD_NO_GO FROZEN; EVERY PAID AUTHORIZATION CLOSED; THE BRANCH SQUASH-MERGED INTO `main`. NOTHING RUNNING; NOTHING BILLING BUT THE THREE VOLUMES.**
- Verdict (`analyses/research_a_closeout.json`): static fluid 7.19% (A1), 10.96% (A2), 10.26% / 11.23% (A-MIX
  thinking / non-thinking) at 4.52x A1's compute: the combination of structural initialization, teacher-native data
  and recovery KD is NO_GO. Not a verdict on 596M capacity or on thinking distillation; not caused by the decoding
  parameters or the few truncated targets. Registered and descriptive comparisons unchanged; nothing rescored.
- Closed as studies: the A-TM and A-E grants end with a `closed` block (remainders $21.7557 and $2.7911 lapse);
  Research A v1's since 2026-10-31. `study_engineering.require_open` refuses issue, launch (an issued, unused artifact
  included) and the runner's first precheck for every kind; read-only work reads `grant_record`.
- Research B: its teacher stays `pending`; nothing formal runs, and this integration authorizes nothing for it.
- Storage, unchanged: eight students' weights on the dev box and evidence archive `fadea626...` on the dev box and
  the relay, re-hashed 2026-11-11T09:41Z; the relay lacks seven weights (a later $0 upload, not authorized here).
  Volumes kept; `storage/volume_retirement_proposal_20261110.json` stays a proposal. The Research A v1 evidence in
  `~/aad-artifacts/research_a/` is hard links: one physical copy, not a second one.
- Live 2026-11-11T09:39Z: balance $41.93, 0 pods, three volumes at $1.75/day (~24 days); project committed $964.60
  of $1,000. This decision spent $0.
- `main` carries the whole research branch (Research A v2, A-TM's 14 kinds, Stage 3 and A-MIX, Research B's
  engineering validations, the closure); the branch is kept and tagged
  `archive/research-teacher-modes-and-projected-residual-2026-11-11`. New work starts on a fresh branch from `main`.
- Not authorized: new GPU work, Stage 4/5/6, Research B, a re-search, deleting a volume, the relay upload.
- Owner: `logs/stages/stage-2/teacher_modes/budget/decisions.md` 2026-11-11; `PACKED_ROUND.md` sections 20-21.

**RESEARCH A: A-MIX-6cat-sr COMPLETE (2026-11-10) -- TWO SEEDS TRAINED, EACH EVALUATED IN BOTH MODES. NOTHING RUNNING; NOTHING BILLING BUT THE THREE VOLUMES.**
- Run `a_train_sr_mix_20261109_193709`: one L40S on `thprcgh7s9`, one attempt, $23.4143 of $40.31 (cumulative $45.17);
  pod deleted, provider confirms gone. Live balance $43.13 (2026-11-10T17:27Z): about 24 days of the three volumes.
- Result (`analyses/mixed_result.json`, descriptive): static fluid correctness 10.26% thinking, 11.23% non-thinking;
  mixed-thinking - A1 +3.07 pp [+0.71, +5.68] INCONCLUSIVE; mixed-non-thinking - A2 +0.26 pp NO_GO; thinking -
  non-thinking -0.96 pp NO_GO. Twice the unique data and 4.52x A1's compute: not a pure mode-mixing effect. The
  registered A1 - A2 INCONCLUSIVE and A1 - C1 NO_GO are unchanged.
- Backup: all eight Stage-3 students' final weights on the dev box, hash-verified (`storage/stage3_devbox_backup.json`);
  A-MIX s20260801 also on the relay. Evidence archive `fadea626...` (all eight units) on the dev box and the relay.
- Retired 2026-11-10: ten HF-only weights (22.21 GiB) and fifteen dev-box weights (6.66 + 25.54 GiB, the August
  E-series by the maintainer's decision), all behind tombstones. Dev box 82% used.
- Open, maintainer: the next retirement decision for `4rhubprswo` and `thprcgh7s9` (search states, closed trainer
  state); no volume deletion is authorized. Not authorized: Stage 4/5/6, a merge into main.
- Owner: `logs/stages/stage-2/teacher_modes/budget/decisions.md` 2026-11-09 / 11-10; `PACKED_ROUND.md` sections 18-19.

**RESEARCH A: STAGE 3 OF six_category_schema_restored@v1 COMPLETE (2026-11-08) -- SIX UNITS TRAINED AND EVALUATED.**
- Result (`analyses/stage3_sr_result.json`): static fluid correctness on eval-set-1, two-seed means A1-6cat-sr 7.19%,
  A2-6cat-sr 10.96%, C1-6cat-sr 4.47%; registered A1 - A2 INCONCLUSIVE (-3.77 pp, 97.5% [-7.21, -1.03], not
  compute-matched); A1 - C1 (descriptive) NO_GO (+2.72 pp [+0.85, +4.83]).
- Cost: $30.7961 of the $73.24 caps (A1 $7.7554, A2 $15.6086, C1 $7.4321 over two attempts); all pods deleted with
  the provider's confirmation. Project cap $1,000, Research A $262.04, ceiling $158.3762.
- Open result-persistence item: the six trained weights are only on `thprcgh7s9`; the relay (92.11 of 93.13 GiB)
  refuses them. The provider balance ($19.97, 2026-11-08T18:35Z) funds the three volumes ($1.76/day) for ~11 days;
  an unfunded account's volumes may be terminated. The 2026-11-08 application (HF PRO, a `persist_sr` session) is
  superseded 2026-11-09: the dev box is the backup target, carried by `train_sr_mix` (above).
- Closeout 2026-11-08: verdicts kept; the $0 failure analysis (`analyses/stage3_failure_analysis.json`) finds the
  thinking students fail inside the reasoning, and no training-side defect; PACKED_ROUND.md section 17.
- Corrected 2026-11-08: the behaviour unit's aggregates in every hybrid-template report were rescored under each
  record's think state (`audit/behaviour_aggregate_rescoring.json`); no correctness number or comparison changed.
- Owner: `logs/stages/stage-2/teacher_modes/budget/decisions.md` 2026-11-08 (two entries); `PACKED_ROUND.md` sections 15-17; runs `a_train_sr_*`.

**RESEARCH A: THE PACKED FULL SEARCH IS COMPLETE (2026-11-06) -- TOP-1 `1f5e4b42...`, ONE ATTEMPT, $28.17 OF $55.72.**
- Top-1: FFN(base) -> DEPTH(base) -> WIDTH(rh) -> ATTENTION(rh), 596,049,920 parameters, single shard `b74dede8...`; on
  the volume `thprcgh7s9` and on the private relay (`runs/a_packed_search_20261105_195011/evidence/products.json`).
- Measured: 1,521.8 pod minutes, state evaluation 70.6 s median, peak VRAM 36.2 of 46 GB
  (`audit/packed_search_measurement.json`). Nothing is running or billing; volumes `thprcgh7s9`, `4rhubprswo`, `am5m373kuq`.
- Accepted by the maintainer 2026-11-07; Stage 3 prepared from it (above).

Earlier the same round:
- Inputs: the frozen calibration v2 profiles + `state_eval_hybrid@v3` (`c39d0ec9...`, protocol `b760ab7e...`,
  reproduced by the check-only); `@v2-lc1` kept for sensitivity only. The Top-1 is for A1-6cat-sr / A2-6cat-sr.
- Grant: kind `packed_search`, $55.72 cumulative over every attempt; ceiling $135.2489, project cap $930, Research A
  $211.25. Volume `thprcgh7s9` (350 GB, US-TX-3, reserve $13.34) is the only one the search may attach.
- Not authorized: Stage 3's six units, any formal benchmark, Stage 5 rollout, a merge into main.
- Owner: `logs/stages/stage-2/teacher_modes/budget/decisions.md` 2026-11-05 ("Packed Full Search authorized"); `PACKED_ROUND.md` section 13.

**RESEARCH A: R1 GENERATION COMPLETE -- A1/A2/C1-6cat-sr FROZEN AT THE REGISTERED COMPOSITION (schema_arguments ~15%), state_eval_hybrid@v3 FROZEN; STOPPED AT THE FULL SEARCH'S AUTHORIZATION BOUNDARY (2026-11-05).**
- Source: `schema_synth@v1` admitted in the extension `e771393a...` (220 training instances per domain; the independent
  semantic review's 226 ambiguous requests left out; `audit/tool_source_admission_schema_synth.json`).
- Generation: three sessions, $1.3776 of the caps $6.16 + $2.31 (hybrid $1.0480, Thinking-2507 $0.3296); every cell
  of `plans/schema_restoration_plan.json` REACHED. Measured schema_synth admission: non-thinking 42.7%, thinking 76.9%,
  Thinking-2507 90.5% of attempted tasks.
- Frozen: `audit/six_category_schema_restored_freeze.json` (schema_arguments 14.98% / 14.94% / 15.24% of the tool type;
  A2/A1 3.53x the packed sequences); `audit/state_eval_hybrid_v3_freeze.json` (`c39d0ec9...`, protocol `b760ab7e...`);
  `@v2-lc1`, the -cs packs and the calibration v2 profiles unchanged.
- The packed Full Search's application was approved 2026-11-05 (above).
- Owner: `logs/stages/stage-2/teacher_modes/budget/decisions.md` 2026-11-05 (R1 approved; R1 generation complete); `PACKED_ROUND.md` section 12.

**RESEARCH A: THE REGISTERED TOOL COMPOSITION CAN BE RESTORED -- DESIGN R1 READY FOR ONE DECISION; THE PACKED FORWARD RE-PRICED ON THE FROZEN INPUTS (2026-11-05, $0, nothing generated, searched, trained or evaluated).**
- schema_arguments supply recounted (`audit/schema_arguments_supply_v3.json`): non-thinking EXHAUSTED (all 1,928
  Pivot tasks tried, 17,290 / 74,013); thinking UNTRIED beyond the pilot (124 tried, 27,837); Thinking-2507 above
  target (75,152 / 73,888).
- New source prepared, not admitted: `schema_synth@v1` (3,750 programmatically verified tasks,
  `audit/schema_synth_v1_audit.json`) as the pool extension `tool_pool@v1+schema_synth@v1` (`6139e647...`, base
  byte for byte); sealed sessions reused by task identity; per-source strata and cells.
- The one decision owed: design R1 (`configs/.../six_category_schema_restored.json`), caps hybrid $6.16 + Thinking-2507
  $2.31 (expected $1.12); application `logs/stages/stage-2/teacher_modes/budget/applications/research_a_schema_restoration_2026-11-05/`.
- Packed forward (`audit/packed_forward_compute.json`): 84-86% fewer forwards, about 1.4x the FLOPs per pass on the
  same items; the search re-priced at $34.12 expected ($26.46-$39.09) vs $25.58 for the same inputs read alone;
  unmeasured on a GPU. The search still needs its suite binding (`@v2-lc1` or a v3), a ~350 GB volume and a raised
  project cap ($27.17 left).
- Unchanged: the -cs packs, `@v2-lc1`, the calibration v2 profiles, every sealed shard. No pod, no watcher; volumes
  `4rhubprswo` and `am5m373kuq` untouched.
- Owner: `PACKED_ROUND.md` sections 9 and 11; the decision record is `logs/stages/stage-2/teacher_modes/budget/decisions.md` 2026-11-05.

**RESEARCH A: TOOL GENERATION COMPLETE FOR ALL THREE ARMS; `six_category_common_support@v1` FROZEN (A1/A2/C1-6cat-cs); `state_eval_hybrid@v2-lc1` FROZEN; `@v2` PENDING (maintainer review of `f06ccd4`, 2026-11-05).**
- Done (2026-11-05 UTC):
  - cross-plan import of completed tool sessions (`tool_generation_import.build_session`); every import reconciles
    exactly with its session's own record;
  - `six_category_common_support@v1` registered (`configs/.../six_category_common_support.json`) and the plan rebuilt
    on it (training split only);
  - Thinking-2507's top-up: attempts 3 and 4, $0.7137; every cell REACHED; the kind $1.9566 of its cumulative $2.78;
  - the hybrid's formal generation: attempts 1 and 2, $3.5885 of the cumulative $9.13; 51 of 52 cells REACHED, the
    remaining one the registered limited-coverage cell (non-thinking state-eval schema_arguments, 1,063 / 1,800,
    source exhausted);
  - the three -cs arms frozen and packed (`audit/six_category_common_support_freeze.json`): A2/A1 3.47x the packed
    sequences, optimizer steps and training FLOPs for the same unique supervised tokens;
  - calibration v2 profiles COMPLETE; `state_eval_hybrid@v2-lc1` FROZEN (protocol `d09a4849`).
- Repaired: the teardown gate's sticky `listing_unknown` retained hybrid attempt 1's pod for 2.1 minutes after every
  product was secured. The pod was released by hand after re-verification (`closeout/teardown.json`), and the
  listing now lets its latest answer decide.
- No pod and no watcher is left; the provider holds only the two accounted volumes. The envelope has $23.94 left; the
  project cap has $27.18 left.
- **Not authorized:** the packed full search (its binding to `@v2-lc1` and a raised project cap are owed), Stage 3
  training, formal benchmark evaluation, a merge.
- Owner: `PACKED_ROUND.md` sections 8 and 9; the decision record is `logs/stages/stage-2/teacher_modes/budget/decisions.md` 2026-11-05.

**RESEARCH A TOOL PILOT: COMPLETE AND ACCEPTED (`a_tool_pilot_20261104_164531`; $0.4328 estimated, $0.4286 posted by the provider). THE BOUNDED TOOL GENERATION: REVISED ON IT, READY FOR ONE REVIEW, NOT AUTHORIZED.**
- Revised (2026-11-04, $0): measured priors, an explicit import of the pilot's 794 tasks, the plan's sealed /
  projected / bounded / unmeasured units per cell, a measured price (hybrid $2.54 expected, cap $8.47; Thinking-2507
  unmeasured, cap $2.77), the formal kinds on the pilot's placement with receipts and a relayed task file, the refusal
  diagnosis, the schema_arguments design. Owner: `PACKED_ROUND.md` section 8, "The bounded tool generation, revised".
Attempt 1 (`a_tool_pilot_20261104_140656`) ended at $0 (no L40S in EUR-IS-2). Attempt 2, on any Secure Cloud L40S,
was created after 15 minutes and finished ALL_DONE in 23.4 billed minutes. The pod is confirmed gone.
- **Measured:** first-candidate admission rate 99/397 (non-thinking) and 118/397 (thinking); admission yield of up to
  two candidates 105/397 and 135/397.
- **Supervised tokens before packing:** 14,037 and 91,490.
- **SHORTFALL projected for non-thinking `schema_arguments`** (training and state evaluation), not approved.
- **Owner:** `PACKED_ROUND.md` section 8, "Pilot result"; awaiting the maintainer's review.
- **Storage and placement:** no network volume. The session writes to the pod's container disk, sealed shards are
  pulled to the dev box on every poll, and a replacement pod resumes from that copy (`--resume-from`).
- **Cap:** $2.50 cumulative over every attempt (`token_matched_phase.kind_cap_problems`); each attempt is a new run
  with a new one-use artifact.
- **Unchanged:** the frozen 397 tasks / 794 runs, both modes, the candidate rule, the teacher, the generation and
  verification protocols, and the L40S card.
- **Tooling, the same day:** runpodctl 3.0.1 (REST v2); billing read from REST v2 (v1 retires 2026-11-15); the
  runner's per-attempt deadline, datacenter rotation and reconciliation of ambiguous creates; the official
  `runpodctl` skill from `runpod-plugins-official`; the project skill `aadistill-gpu-experiments`; AGENTS.md P17.1.
- **Owners:** [`docs/stages/stage-2/teacher_modes/PACKED_ROUND.md`](../../docs/stages/stage-2/teacher_modes/PACKED_ROUND.md)
  section 8; the decision record is `logs/stages/stage-2/teacher_modes/budget/decisions.md` 2026-11-04.
- **Already in force (2026-11-04):**
  - the generation-scoped L40S gate admits the pilot (`l40s_check.generation_scope_problems`), and the whole-phase gate
    still refuses every other A-TM generation kind;
  - the metric contract is `docs/shared/METRIC_CONTRACT.md` (AGENTS.md P10.3): the pilot reports teacher data
    admission rates, never a benchmark score.
- **Not authorized:** formal tool generation, packed full search, training, formal evaluation, a SHORTFALL approval,
  a merge.

**RESEARCH A PACKED ROUND: PREPARATION_BLOCKED (2026-11-04; maintainer brief "Stage-1 Forward / Stage-3 Training Packing 重构及 Research A 前置准备"). Code, identities, tests, $0 audits, the new full-search chain, the training plans and the bounded tool-generation plan are done; nothing searched, trained, generated or evaluated (only candidate-source and decontamination-reference files downloaded, gitignored); no pod; no cap raised.**
The owner: [`docs/stages/stage-2/teacher_modes/PACKED_ROUND.md`](../../docs/stages/stage-2/teacher_modes/PACKED_ROUND.md)
(design `configs/stages/stage-2/teacher_modes/packed_round_design.json`). Decision record: `logs/stages/stage-2/teacher_modes/budget/decisions.md`
2026-11-03 (sequential packing). AGENTS.md P19 states the rule by stage.
- **The rule:** Stage-1 search forwards and Stage-3 training read examples randomly shuffled, sequentially packed
  with truncation (the maintainer's `packing_conversation`) and standard causal attention; Stage-5 rollouts keep
  their real context and are never packed. Core: `aadistill.data.sequence_packing`; Stage 1's `ForwardContext`;
  Stage 3's `pack_sequential`.
- **Forward baseline version 2 selected then** (`configs/shared/baselines/initialization_forward_baseline_v2.json`): D1's
  method in the packed context, fingerprint `1dcaad69…`. Version 1 superseded, still loadable; Research A v2 and
  Stage-0 drivers pin it, and the v2 search's identities reproduce exactly. (Superseded 2026-11-26 by v3, which declares
  the width stream weighting; the packed search pins v2.)
- **Measured at $0** (`audit/packing_audit.json`): Stage-1 sets re-score 10–13% of scored positions in fragments; A1's
  documents add 18.7% repeated supervised tokens (1,288 sequences vs 1,102), A2's 4.3%; on this data
  `truncate=False` gives the same sequences.
- **The maintainer's reviews of `649d25dd` and `77be6e13` (2026-11-03).** The packing core stands: fragments are
  accepted, formal data is counted before packing, and loss normalization is kept. Both rounds of $0 repairs are done.
  - **Bounded generation.** Tool generation is bounded by a frozen plan (`tool_generation_plan.py`): per-category
    targets in the consumer's unit, frozen orders, rounds, a hard bound. Priced over the dry pool at
    $2.27 / $3.72 / $11.01, cap $12.11 with the single-step tier (was $3.62 / $10.31, cap $11.34); 5,238 tasks
    expected, 10,129 at the bound (`plans/tool_generation_plan_dry_run.json`).
  - **Pool identity.** Every split file is sha256-registered and re-verified at every read.
  - **Isolation.** Exact prompts and tool identities are isolated across splits.
  - **Fail closed.** Schema validation and the reference caches fail closed. T3 now checks xLAM-60k and Glaive-v2.
  - **Pivot.** Pivot Conversational is rebuilt (9,051 tasks, step gold); Pivot Function-Calling fails T3.
  - **Evidence.** The dry pool: 83,764 tasks (`audit/tool_pool_dry_run_v3.json`). The `a_search` position
    reconciliation is repaired, and the four experiment-suite failures are closed.
- **Third review, of `acbbbbfb`.** Two repairs are done:
  - per-category gates on calibration v2 and `state_eval_hybrid@v2`: an unapproved SHORTFALL or THIN freezes nothing;
  - every consumer reads through `tool_generation_plan.verified`.

  The maintainer allows Toucan SFT and Pivot Conversational to be PREPARED as priority sources; this is not
  generation.
- **Review of `fc6fa1d6` (2026-11-04).** Done at $0:
  - selection, proportion validation, admission / freeze and packing are four functions (`packed_packs.select`,
    `proportions` -> core `aadistill.data.mixture.validate_proportions`, `admit` -> `data_manifest.json`, `pack`); the
    packing judges no proportion, and `packed_training_plan.bind` reads only a pack `verify_pack` accepts;
  - the agent's `share_check` (2% per type, fluid 49-51%) is withdrawn: it was looser than the registered tolerance,
    which every arm's real data passes (`audit/proportion_tolerance_audit.json`);
  - option 1 vs option 2 for `schema_arguments` measured (`audit/schema_arguments_options.json`).
- **Review of `647eea0e` (2026-11-04).** The packing core and the decoupling are accepted and frozen. Done at $0:
  - the admission takes only the proportion report of the selection it admits (`packed_packs.selection_identity`:
    tokens, masks, types, categories, splits, tool cells, sources, quota designs; the report sealed);
  - the training binding verifies the actual packed tokens and supervision (`packed_content_sha256` recorded at
    packing, every document against the manifest, the sequences re-derived exactly);
  - `single_step_gold_tool_call@v1` implemented (`six_category_design.json :: protocol.episode_shapes`; Pivot
    Conversational, schema_arguments only, a second tier of the pool's frozen order); dry pool v4 and plan
    (`audit/single_step_supply_audit.json`): every earlier task unchanged;
  - the token identity audit's intermittent failure: a cold first-forward CPU effect on eight threads, repaired by a
    single-threaded probe (PACKED_ROUND.md section 10);
  - the L40S pilot's application prepared, not authorized
    (`logs/stages/stage-2/teacher_modes/budget/applications/research_a_tool_pilot_2026-11-04/application.json`).
- **Review of `2468c1aa` (2026-11-04).** The identity hardening and the single-step protocol are accepted. Done at $0:
  - `verify_pack` re-derives the packed sequences from the documents the admission froze (`data_documents.npz`), so
    `truncate=True` is verified rather than refused;
  - `tool_verification@v2`: V1's tail rule on every call turn (0 of the hybrid's 22 recorded call turns affected);
  - the L40S pilot's execution preparation: kind `tool_pilot`, frozen cells (`plans/tool_pilot_plan.json`, 397 tasks,
    794 runs), `tool_session.py --pilot`, telemetry, the runner's hard-cap check, a pilot-only source admission
    (unsigned) and the re-verified application. Owed: the signature, the grant's cap, option A ($1.80) or B ($2.50).
- **Final authorization review of `56381f55` (2026-11-04): conditional GO for option B ($2.50).** Done at $0: issue
  requires the grant's pilot-only `tool_pilot` block (amendment drafted, not applied; envelope $29.9159 left of
  $79.5289, no unknown cost); resumption bound to the pilot plan, round input, protocol, verification version and
  generation implementation. Owed: the signature, the amendment, the final authorization.
- **Review of `29b62c93` (2026-11-04).** Option B ($2.50) recommended for the pilot; done at $0: the pilot report reads
  partial, verified sealed results (COMPLETE / PARTIAL / INCOMPLETE / FAILED, UNMEASURED never 0); one strict check of
  the source admission's signature at issue and on the pod; the volume checked read-only and measured on the pod.
  Owed: the signature, the grant's cap, the final authorization.
- **Blocked on tool calling.**
  - The non-thinking `schema_arguments` SHORTFALL: option 1 is implemented; at the priors it fills training and leaves
    state evaluation short (~1,400 of 1,800). No SHORTFALL is approved, so the A2-6cat admission refuses and the suite
    cannot freeze, hence no search. The pilot would measure the real supply.
  - The generation (and the pilot) are paid sessions to authorize.
  Calibration v2, `state_eval_hybrid@v2` and therefore the new search wait for it.
- **Next: the maintainer's ruling** on:
  - source admission;
  - the expected SHORTFALLS: non-thinking `schema_arguments`, and "ask for the missing value";
  - the isolation costs and the validation-coverage gaps;
  - the L40S pilot (signature, grant cap, option B $2.50 recommended; not authorized);
  - a raised cap: generation plus search is $36.15 expected against $30.05 left (live 2026-11-04T08:06Z);
  - volume `4rhubprswo`.

  0 pods; the two volumes are retained.

**RESEARCH A: SIX BASE-CORPUS TYPES — A1-6cat, A2-6cat, C1-6cat DESIGNED AT $0 (2026-11-03; maintainer brief "Thinking-2507 六类数据对照方案补充"). STOPPED at the maintainer's review: nothing generated, downloaded, searched, trained or evaluated; no pod; no cap raised.**
The owner: [`docs/stages/stage-2/teacher_modes/SIX_CATEGORY.md`](../../docs/stages/stage-2/teacher_modes/SIX_CATEGORY.md)
(design `configs/stages/stage-2/teacher_modes/six_category_design.json`). Decision record: `logs/stages/stage-2/teacher_modes/budget/decisions.md`
2026-11-03.
- **Sources** (`audit/tool_calling_source_review.json`): none covered outright. Proposed under conditions:
  Toucan-1.5M, the two NeMo Gym Pivot sets and WorkBench. Glaive, xLAM and everything built from them are excluded.
  Three gaps (gold parallel arguments, missing-parameter questions, an MCP success check) are SHORTFALL risks.
- **C1-6cat** (`audit/c1_tool_replacement.json`): replaces only the 1,479 tool-only training sequences (492,587
  supervised tokens) and 6 validation sequences; 989 + 10 sequences are kept byte for byte; `D4A_merged_whole` is
  untouched.
- **Persistence** (`audit/six_category_persistence.json`): the hybrid Top-1's only copy is on `4rhubprswo`
  (reserve to 2026-11-15T12:55Z); the D4 Top-1 was re-hashed on the dev box and relay.
- **Next: the maintainer's ruling** on sources, category shares, a tool-calling evaluation, the volume, and a
  phase-by-phase budget (six trainings about $47.58 expected). Nothing is running and nothing is billing apart from
  the two retained volumes (0 pods).

**RESEARCH A v2: THE A1 PHASE IS COMPLETE (2026-11-03; maintainer 2026-11-01, "Execute A1 First"). Both seeds trained and evaluated; A1 spent $33.74 of its $63.66 sessions envelope plus the volume's $13.34 storage reserve (cap $77.00). STOPPED: A2, C1 and Research B are NOT authorized; no merge.**
The owner: [`docs/stages/stage-2/teacher_modes/TOKEN_MATCHED.md`](../../docs/stages/stage-2/teacher_modes/TOKEN_MATCHED.md)
section D. Decision record: `logs/stages/stage-2/teacher_modes/budget/decisions.md` 2026-11-01 (three entries). Grant:
`logs/stages/stage-2/teacher_modes/budget/approvals/teacher_modes_token_matched_grant.json` (amended). Branch
`research/teacher-modes-and-projected-residual`; `main` stays at `72492e46`.
- **Resources:** the new 350 GB volume `4rhubprswo` (US-TX-3, record `storage/a1_phase_volume_4rhubprswo.json`);
  `am5m373kuq` kept as the archive. One L40S at a time.
- **Phase A (inputs): done** (`a_inputs_20261101_125916`, $0.5713): profiles COMPLETE, `state_eval_hybrid@v1`
  frozen (1,135 items, protocol `1c830524`).
- **Phase B (search): COMPLETE** (`a_search_20261101_153803`, $23.96 of $41.21): 93 states, 12 complete leaves;
  Top-1 `159e73be` (DEPTH(base) → FFN(base) → ATTENTION(base) → RESIDUAL_WIDTH(rh), 596,049,920 parameters,
  `model.safetensors` `3459b9c9…`) on volume `4rhubprswo`, sha256-verified there. Pod gone; no observers remain.
- **Phases C and D (A1's two seeds trained and evaluated): COMPLETE** (`a_train_a1_20261102_184122`, $8.7766 of
  $13.85; pod gone, no observers remain). Both seeds ran all 1,653 steps (validation CE 0.790 / 0.791). On eval-set-1
  v2's 570 formal static items each seed scored 30 (5.3%; deduction 26/189, induction 2/142, composition 2/144,
  abstract 0/95) against the thinking-mode teacher's 511 (89.6%); interactive 0 and 2 of 144 (teacher 62).
  Result: `analyses/a1_result.json`; TOKEN_MATCHED.md D has the tables, the volume's contents and A2's plan.
  Attempts 1 ($0.2436) and 2 ($0) ended before any training step and were repaired. No GO / NO-GO is made.
- **Next: the maintainer's decision** on A2 / C1 (C1's tool data is now redesigned as C1-6cat, above) and on
  volume `4rhubprswo` (reserve to 2026-11-15T12:55Z).
  Nothing is running and nothing is billing apart from the two retained volumes (0 pods, provider-confirmed).
- **Spent before the phase:** A-TM $15.8689; project position read at issue: $67.21 left after the new volume's reserve.

**RESEARCH A AND B: A-E ($3.50) AND B-E ($3.00) PAID ENGINEERING VALIDATIONS AUTHORIZED (maintainer, 2026-10-28 UTC). A-E: PASS (attempt 2 `ae_20261028_093428`; $0.7089 of $3.50 across two attempts). B-E: FAIL (`be_20261028_095332`, $0.4366 of $3.00): trainer smoke OOM on the L40S at the frozen E1 recipe, so resume unmeasured; vLLM median |Δ log-prob| 0.234 > 0.1 nat. Initialization, both fold checks, checkpoint identity and GPU isolation PASS. Both closed; no pod; committed $725.4993 of $740. STOPPED at the maintainer's next decision.**
Decision record: `logs/stages/stage-2/teacher_modes/budget/decisions.md` 2026-10-28 "A-E ($3.50) and B-E ($3.00) ... authorized". Neither PASS is a scientific GO; A1–A3, B1 and 600M stay unauthorized. The text below is the $0 readiness state the authorization was granted on.
The maintainer agreed in principle to A-E ($3.50) and B-E ($3.00) and issued no grant
(`logs/stages/stage-2/teacher_modes/budget/decisions.md` 2026-10-28). Branch `research/teacher-modes-and-projected-residual`; `main` stays at
`72492e46`, and this branch is NOT merged. Nothing runs. The account holds 0 pods and the retained volume
`am5m373kuq`.
- **The issuance chain** (`shared.study_engineering`; instances `ae_launch.py`, `be_launch.py`):
  - grant from the maintainer's decision only; until then each study's proposal
    (`plans/engineering_grant_proposal.json`), which funds a dry run and nothing else;
  - per-study cumulative envelope; one-use authorization bound to the study identity and the harness;
  - the live project position at issue and at launch (fail closed); the balance a necessary condition, never
    headroom;
  - the shared session runner (watchdog, hard deadline from the accepted price, pinned train and vLLM
    environments, the evidence relayed and hash-checked, teardown confirmed by the provider), and a closeout that
    re-derives the driver's verdict.
- **$0 dry runs:** `logs/stages/stage-2/teacher_modes/validations/a-e/dry_runs/` and
  `logs/stages/stage-1/projected_residual/validations/b-e/dry_runs/` hold, per study, the dry-run artifact and
  the runner's own record of every pre-provider gate.
  - The final runs (`20261028T0625Z`, commit `6b1fb231`) end `DRY_RUN_GATES_PASSED` for both studies.
  - The only refusal is the expected one: no relay bundle until the granted commit exists.
  - Nothing was created. The first run found a $0 defect, fixed in `19fcab54`.
- **Budget, four views kept apart** (owner `logs/stages/stage-2/teacher_modes/budget/provider/runpod_billing_2026-10-28T0537Z.json` through
  `scripts/shared/project_position.py`; the 2026-10-27 audit stays CLOSED):
  - *provider bill and live resources*: billed $720.2558; 0 pods; `am5m373kuq` only. The balance ($139.18) is
    not a grant.
  - *project commitment*: $724.3538 of the $740 cap, headroom $15.6462. A-E + B-E caps would take it to $730.8538.
    Every one of the 55 campaign subruns has a confirmed teardown (25 by their own records, 30 by
    `logs/stages/stage-2/teacher_modes/budget/reconciliations/campaign_teardowns_2026-10-28.json`); an unconfirmed one now refuses whatever its
    age.
  - *historical budget records*: as booked. `current.json`'s records-based remainder is not headroom.
  - *unfinished attribution*, NOT explained: +$37.53 billed before the 2026-09-11 anchor beyond the maintainer's
    stated anchor; 55 pre-anchor pods ($77.33) named by no record; $0.35 of volume rows outside every recorded
    lifetime; pod `gbiz85xcmiq6gh` named by two subruns and billed once.
- **Research A, hybrid teacher thinking vs non-thinking:** `docs/stages/stage-2/teacher_modes/DESIGN.md`.
  - Teacher `Qwen/Qwen3-4B@1cfa9a72`; token-in/token-out documents; `kd_scope="assistant"`.
  - **Both context strategies supported** (`batch.context_strategy`: `cross_context`, the default and H1/H1-PA's,
    a deliberate design; `document_isolated`). The study declares `document_isolated` for every arm so the
    context distribution does not move with the mode. The strategy itself is not compared in round 1.
  - A-E driver `engineering_validation.py`: prompt token identity in both modes, vLLM generation in both modes,
    the real teacher teacher-forced (packed vs alone, fp32/bf16), the assistant-target KL mask, a 20-step
    isolated-pack smoke on the E1 PCA stand-in, `preclosed` scoring. One A100-SXM4-80GB, at most $1.87/h.
  - Applied for: A-E $3.50, then A1-A3 + storage + reserve, $60.00 in all.
- **Research B, 900M full-width residual + per-layer trainable PCA:** `docs/stages/stage-1/projected_residual/DESIGN.md`.
  - 902,911,488 parameters (513,955,328 trainable), architecture unchanged.
  - B-E driver `engineering_validation.py`:
    - the CPU float32 structural fold check, plus a CUDA fp32/bf16 fold check on 7 fixed eval-set-1 prompts
      against `fold_acceptance`;
    - smoke, resume and checkpoint identity, on the requested device;
    - vLLM in its own process on a clear GPU, on the same prompts, against the HF reference.
    - One L40S, at most $1.14/h.
  - Applied for: B-E $3.00, then B1 $21.00 (needs a project cap of $749 or more). 600M reserved only.
- **Disk:** 16 GiB free (`logs/maintenance/storage/devbox_cleanup_20261028.json`). The suite has its own simulator
  floor (`AAD_TEST_PODSIM_MIN_FREE_GIB`); a real sweep's floor cannot be lowered. The 14 retire-listed checkpoints,
  D1's weights without a relay copy and other projects' assets are kept for the maintainer.
- **Next:** the maintainer's decision on the two grants. On approval:
  1. `<launcher> grant --decision ...`;
  2. `issue`;
  3. commit;
  4. `stages.phase_c1.bundle.stage_bundle` for that commit;
  5. `launch`.

**MIXED CALIBRATION 2x: COMPLETE; PREREGISTERED M = NO_GO (2026-10-27).**
Owner: [`docs/stages/stage-0/calibration_volume/MIXED.md`](../../docs/stages/stage-0/calibration_volume/MIXED.md)
section 13; `logs/stages/stage-0/calibration_volume/analyses/mixed_result.json`. Grant (closed):
`logs/stages/stage-0/calibration_volume/budget/approvals/mixed_calibration_grant.json`. Nothing is running and nothing is billing apart from the
retained volume `am5m373kuq` (provider 2026-10-26T23:57Z: 0 pods; `closeout/mixed_position_final.json`).
- **M = Mix-Augmented - D4-Augmented** (static fluid correctness, 570 items x 2 seeds, nucleus_v1): 3.25% vs 4.56%,
  -1.32 pp [-2.71, -0.17] -> NO_GO (a >= 5 pp difference is excluded; the small loss is below the SESOI). Deduction
  9.3% vs 13.5% INCONCLUSIVE; the other three axes NOT_RESOLVED at the floor. E (vs PCA-Original) +1.93 pp, descriptive.
- **Runs:** MC1 `mixs_20261026_103634` (Top-1 `9311dcde`, DEPTH->ATTENTION->FFN->RESIDUAL_WIDTH; attempt 1
  `mixs_20261026_102914` died pre-science), its volume deleted; MC2 `mixr_20261026_140539`, both units one attempt.
- **Money:** $17.3366 of $33.05 (MC1 $6.4246, MC2 $10.912); project committed $723.30 of $740.
- **Checkpoints:** `am5m373kuq` holds the four D4 and the two Mix-Augmented checkpoints, kept for the review.
- **Next:** the maintainer's review; 4x or anything else is the maintainer's decision.

**H1-PA: PA2v + PA2 COMPLETE; PREREGISTERED RESULT INCONCLUSIVE (FLOOR_A) (2026-10-25 UTC).** Granted by the maintainer
(`logs/stages/stage-2/reasoning_data/budget/approvals/h1pa_training_grant.json`: $50.00 cumulative over PA2v + PA2, project cap $731).
Owner: [`docs/stages/stage-2/reasoning_data/H1PA.md`](../../docs/stages/stage-2/reasoning_data/H1PA.md)
sections 14-16, `analyses/h1pa_result.json`.
H1-PA itself runs and bills nothing apart from its retained volume `am5m373kuq` ($2.10/month, booked in its storage
record; provider query 2026-10-25 15:09Z, `runs/h1pa2_20261025_055042/closeout/outcome.json ::
provider_reconciliation_after`).
- **Result** (static fluid correctness, 570 items x 2 seeds, `nucleus_v1`):
  - B (primary, D4-Augmented - D4-Original): +3.51 pp, CI +1.89 to +5.15 → INCONCLUSIVE, flag FLOOR_A;
  - A (D4-Original - PCA-Original): both below the 2% floor → NOT_RESOLVED (FLOOR);
  - C is descriptive.
  - Interactive episodes are exploratory.
  - Every absolute rate is low (best unit 4.6%). It authorizes nothing.
- **Done:** six formal units, one attempt each, in `runs/h1pa2_20261024_203226` ($10.2715) and
  `runs/h1pa2_20261025_055042` ($10.3232); both pods deleted, provider confirms gone.
  - Evidence: relay `stage2_h1pa/units/evidence/`, dev box `artifacts/.../h1pa/units/evidence/`.
  - Reports and rows: git `units/<unit>/`.
- **Money:** phase $26.1874 of $50 ($21.9874 sessions + $4.20 reserved storage); project $706.8547 of $731
  (`h1pa_governance.remaining_envelope`). Provider snapshot `runpod_billing_2026-10-25T1512Z.json`.
- **Storage:** volume `am5m373kuq` (30 GB, EUR-IS-2, $2.10/month) holds the four D4 checkpoints (9.54 GB).
  - They are kept until the maintainer's independent review.
  - Consumer audit and retirement proposal: `storage/h1pa_volume_am5m373kuq.json`.
- **PA2v:** five attempts, $1.39 (H1PA.md section 14).
- **Next:** the maintainer's independent scientific review; the checkpoints are retained through it and through the
  mixed-calibration study (above). Nothing paid runs, and nothing is merged, without a new maintainer decision.

**STAGE-2/3 H1: ANNULLED FOR PROMOTION (maintainer, 2026-10-24; `plans/h1_annulment.json`). As executed: P1g PASSED, P2's FOUR FORMAL UNITS COMPLETE; THE FROZEN DECISION WAS NOT_RESOLVED (FLOOR).**
Branch `stage2/reasoning-data` (cut from `main` `2a8bae78`; nothing merged).
Its 30 GB volume `1980hnh75i` was retired on 2026-10-24
(`storage/h1_volume_1980hnh75i.json`).
Evidence: [`docs/stages/stage-2/reasoning_data/H1.md`](../../docs/stages/stage-2/reasoning_data/H1.md)
§17–§19; `analyses/h1_result.json`, `units/`, `runs/h1p1g_*`, `runs/h1p2*`.
- **Result:** B − A = +0.0053 (95% CI −0.0009 to +0.0136) on static fluid
  correctness, A 0.44% / B 0.96%: both arms at the floor → NOT_RESOLVED
  (FLOOR); deduction INCONCLUSIVE (FLOOR_A); interactive 0/144 everywhere
  (exploratory). No equivalence, no gain excluded.
- **Money:** the P1g/P2 phase spent $17.64 in sessions plus $4.20 reserved
  storage of its $50; the absolute project cap is $712.17.
- **Kept:** the four formal checkpoints on the volume; every unit's evidence
  on the dev box, the relay and (reports, rows) in git.
- **Superseded:** by H1-PA above. The grant is closed, and its $28.16 remainder
  funds nothing.

**STAGE-0 CALIBRATION-VOLUME PROGRAMME CLOSED (final $0 closeout, 2026-10-21).**
Verdict: **EXECUTION COMPLETE / DOWNSTREAM REASONING FLOOR / VOLUME EFFECT ON
REASONING NOT RESOLVED**, held as four separate answers (structure, step-0
state, usable output, reasoning) in
[`programme_closeout.json`](../stages/stage-0/calibration_volume/closeout/programme_closeout.json) `:: programme_verdict`.
Stage-0 volume CLOSED; Stage-0 mixture ratio DEFERRED (never run); D-series
CLOSED; forward baseline D1 + `scored_v1`.
At Stage-0's close the account held 0 pods, 0 volumes, `$0/h` (provider query 2026-10-21 16:33Z,
[`runpod_billing_2026-10-21.json`](../stages/stage-0/calibration_volume/budget/provider/runpod_billing_2026-10-21.json) `:: account`).
- **Budget, reconciled against the provider's billing**
  ([`budget_reconciliation.json`](../stages/stage-0/calibration_volume/closeout/budget_reconciliation.json);
  ledger and decisions 2026-10-21):
  - after the $90 authority: $107.9227 booked, $104.9604 billed, of $126
    authorized ($90 + $30 + $6); no overrun against any cap in force; the six
    authorizations that needed a raise came after it was recorded;
  - the "$108 missing" was the run-index gap, not historical spend; the
    deriver now finds runs the index misses, and launches refuse while the
    account holds a resource the records do not account for;
  - **open for the maintainer:** RunPod billed this account $32.57 more than
    the records hold, all before 2026-10-18 ($37.93 before the 2026-09-11
    anchor); 53 pods are named by no record. UNVERIFIED attribution; if it is
    all project spend, the $643.6571 cap is exceeded by $14.49.
- **Assets.** 12 initialization candidates on the relay (12/12 sha256
  verified), PROTECTED in `checkpoint_registry.json`; 24 recovered students'
  weights retired, tombstoned in `checkpoint_tombstones.json`. The two probe
  volumes' contents are DERIVED / NOT DIRECTLY VERIFIED.
- **Next:** Stage-2 teacher-native reasoning data, then Stage-3 recovery — a
  new session under its own authorization. Facts:
  [`docs/shared/STAGE2_3_HANDOFF.md`](../../docs/shared/STAGE2_3_HANDOFF.md).

- **Formal analysis** (preregistered):
  [`design/formal_analysis.json`](../stages/stage-0/calibration_volume/design/formal_analysis.json).
  - H2: every fluid contrast (static pooled and each axis; 2x-1x, 4x-2x, 4x-1x)
    is NO-GO, because it is at the floor: 1, 0 and 1 of 714 formal items correct.
    Usable over the 570 formal static items: 60.2% (d1), 59.3% (d2), 56.1% (d4).
  - H1: root selections agree far above chance (DEPTH removes the same 8 layers
    at every dose). The Top-1 order changes at 4x: ATTENTION first, where 1x and
    2x put DEPTH first.
- **Top-4 extension:**
  [`design/extension_analysis.json`](../stages/stage-0/calibration_volume/design/extension_analysis.json).
  24/24 units (3 A100 Top-1 + 21 L40S), 588 paired contrasts, correct AND usable
  for every unit of eval-set-1.
  - Correctness is at the floor everywhere (at most 3/570 static, 0/144
    episodes).
  - Static usable ranges 40.0-71.4%. Seed 20260727 beats 20260726 in all 9
    same-session pairs, by +3.9 to +24.9 points (8/9 CIs exclude 0). Rank k
    against rank 1 moves it −11.9 to +10.5 points.
  - Not claimed: that rank predicts capability, stability beyond two seeds, or
    a hardware effect.
  - Probe sessions: d1 $15.392, d4 $14.6187, d2 $16.0872 (pod `3weh7q3l8p0ms1`
    deleted, confirmed gone).
- **Volumes retired** (AGENTS.md 2.5, weights only): `ugllmlv19t`, `b9jwu0g1eg`
  and `wn3avnine2` are deleted. Their tombstones are at
  `runs/netvol_*/closeout/tombstone.json`, and actual cost replaced the
  reservations. Every record on the 300 GB volume was fetched first
  (`runs/volaudit_20261021_142638`).
- **Money.** The programme spent $125.4326 of its $143.5099 ceiling. Its runs
  are now in `logs/index.json`, so the project row below counts them. Owner:
  `programme_closeout.json :: money`.
- **Reporting** (maintainer 2026-10-20/21): every capability unit of eval-set-1,
  correct AND usable side by side, formal denominators first (fluid 714 items; usable over the 570 formal static
  items, episodes separately), no pooled score.
- **Owners.** The run closeouts, `decisions.md` 2026-10-19/20, and
  [`volume_preregistration.json`](../stages/stage-0/calibration_volume/plans/volume_preregistration.json)
  (design, d1 → d2 → d4 order, retry_policy, budget rule).

**PERMANENT EVALUATION REGISTRY (maintainer decisions 2026-10-18/19).**
`data/eval-set/eval-set-1` is **FROZEN** at identity 2 (`62a1a5d3`, 2026-10-19;
AGENTS.md P10.3).
- **Components:**
  - `fluid_reasoning_720` (the Stage-0 dev battery, development-exposed);
  - `stage3_capability_846` (TriviaQA withheld from git and outside the
    formal core; measured as supplementary from a staged local copy);
  - `stage3_legacy_150` (in-sample regression only).
- **Frozen contents:** validity mask v1 (6 items excluded; formal 714 = 570
  static + 144 interactive), verified-equivalence independence groups, the
  formal core, scorer protocol v2 and action protocol v2 with conformance
  vectors. Historical results stay on v1.
- **Open maintainer decisions** (`data/eval-set/registry.json`): xLAM's
  terms, a TriviaQA redistribution basis, and the Code Owners setting on
  `main`.
- **Owners:** [`data/eval-set/README.md`](../../data/eval-set/README.md) and
  `decisions.md` 2026-10-18 and 2026-10-19.

**STAGE-0 CALIBRATION VOLUME, ROUND 2 (2026-10-18; superseded 2026-10-19 by
the preregistered formal study above, after the overhead fix and the
maintainer's amendment made it fundable).**
- **The design.** 1x/2x/4x, one D1 full search and one fixed recovery each.
  - Priced at $86.98 expected; $77.82 with the per-expansion overhead fix.
  - Available: $65 in the formal phase and $77.34 in the project.
  - The 4x search splits across sessions on a network volume.
- **Resolution check** (on `fluid_reasoning_720`):
  - Qwen3-0.6B (exactly the student geometry, the students' 8,192-token
    allowance) scores 257/720.
  - Every PCA-initialized fixed-recipe student from 0.86M to 5.50M recovery
    tokens scores 0–10/720.
  - So the set resolves student-scale models on deduction, composition and
    induction (not analogy or interactive), and the recipe keeps students at
    the floor. A D1-initialized student is unmeasured; it is the formal
    study's first gate.
- **Money.** The programme spent $17.51 of $92: round 2 added $4.06 for three
  resolution attempts, two of them repaired engineering failures.
- **H1 root-level pilot (exploratory, round 1).** FFN and RESIDUAL_WIDTH
  stabilize with volume, ATTENTION shows no detectable effect, DEPTH is
  unlabeled.
- **Owners.**
  [`REPORT.md`](../stages/stage-0/calibration_volume/closeout/REPORT.md)
  (round 2 first),
  [`programme_closeout.json`](../stages/stage-0/calibration_volume/closeout/programme_closeout.json)
  and `decisions.md` 2026-10-18.
- **Next.** Maintainer decisions:
  - fund the amended design (about $90, or about $81 with the overhead fix,
    which needs a project-cap increase), or authorize a 1x/2x subset (about
    $46.67);
  - settle eval-set-1's open decisions.

  Resolved 2026-10-19: the study is preregistered and d1 is running.

**THE D-SERIES IS CLOSED (maintainer final decision, 2026-10-17). D1 +
`scored_v1` IS THE OFFICIAL FORWARD BASELINE.** It is a selection, not a
verdict: D1's NO-GO, D2's NO_GO and D3's STRUCTURAL_CHANGE with INCONCLUSIVE
probes all stand unchanged.
- **The baseline.** `stage1_init.d1_target_aware.scored_v1@v1`.
  - Its record is
    [`configs/shared/baselines/initialization_forward_baseline_v1.json`](../../configs/shared/baselines/initialization_forward_baseline_v1.json),
    selected by its sha256 in `selection.json`.
  - Forward work resolves it through `shared.forward_baseline`, which uses
    the generic `aadistill.initialization.baseline`.
  - Its terms:
    - D1's four operators;
    - `positions.supervised_target_v1@v1`;
    - `reference_topk_tail_v1`, K=200;
    - DEPTH against the parent and state evaluation against the teacher;
    - beam width 6 with `delayed_prune` and `pareto@v2`;
    - micro-batch 3, `length_sorted_v1`, **`scored_v1`**.
- **Identities kept apart.** The historical reference initialization is D1-q2
  (`afd50c9f…`, digest `3a4b4ede…`), materialized under `all_v1`. When the
  method was selected (2026-10-17) the forward profile (fingerprint
  `e627f461…`) had no materialization; that was the state AT SELECTION. Since
  then the Stage-0 searches materialized 12 candidates under that exact
  fingerprint, and H1's fixed initialization (D4 Top-1, digest `457e194c…`) is
  one of them, bound in
  `logs/stages/stage-2/reasoning_data/assets/d4_top1_materialization.json`.
  The frozen baseline record still lists `forward_materializations: []` and is
  not edited. The resolver never offers q2's digest as a forward expectation.
  B stays the archived historical comparator.
- **Authorities.** All 11 D-series grants are CLOSED, and every D-series
  issuer refuses them. D3's unspent $6.4429 (structural) and $6.9605
  (probes) are closed, not transferred.
- **Checkpoints.** q2 is canonical and protected. The other D-series
  initializations and duplicates (14 units, 16.69 GB) have no consumer and
  are retirement-eligible. None was deleted.
- **Owners.**
  [`programme_closeout.json`](../stages/stage-1/families/d_series/closeout/programme_closeout.json)
  and `decisions.md` 2026-10-17 (last entry).
- **Next.** Taken up by the Stage-0 calibration-volume programme above.

**THE PRIMARY TARGET IS FLUID REASONING (maintainer clarification,
2026-10-16).** The project prioritizes fluid reasoning and adaptive
problem-solving over broad factual-knowledge retention.
- **Where it is written.** AGENTS.md P10.2 holds the capability taxonomy,
  the no-proxy rule, the ARC-AGI policy and evaluation isolation. Stage
  clauses are in §4.2, §4.4, §4.5 and §4.6.
- **Capability scope.** Re-declared for future mixtures: `code_math` and
  `multihop_qa` are now mixed-capability groups.
- **Forward design.**
  [`REASONING_TRANSFER_DESIGN.md`](../../docs/shared/REASONING_TRANSFER_DESIGN.md)
  covers Stage 0, 2 and 4 and the capability-aligned evaluation they need
  first.
- **Unchanged.** Frozen D1/D2 evidence and every historical verdict.
- **Authorizes nothing.** No data experiment, dataset download or
  generation, and no paid GPU.

**D3 COMPLETE (2026-10-17): STRUCTURAL_CHANGE; THREE PROBES INCONCLUSIVE vs q2
AND vs B (exploratory). STOPPED AT THE SCIENTIFIC REVIEW BOUNDARY.** The
fixed-q2 DEPTH teacher-reference ablation (the student-confidence D3 is
cancelled and unexecuted).
- **Structural.** `d3_structural_20261017_083554`: STRUCTURAL_CHANGE,
  admitted, $0.5571. The treatment keeps layers 26 and 30 and drops 8 and 31.
- **Probes.** `d3_probes_20261017_110022`. Closeout COMPLETE (all nine
  proofs), $5.0395.
  - **vs q2:** Δ −0.0067 [−0.0157, +0.0024]; seeds −0.0059, −0.0165,
    +0.0024.
  - **vs B:** Δ −0.0071 [−0.0161, +0.0020]; seeds −0.0129, −0.0059, −0.0024.
  - Both labels are INCONCLUSIVE.
  - Usable is on par with q2 (0.691 vs 0.689) and above B (0.594).
- **Reading.** On this mixed-domain battery the teacher reference does not
  separate from the parent reference. Nothing here measures fluid reasoning.
- **Money.** D3 total $5.5966. Both D3 envelopes were closed unspent by the
  D-series closure.
- **Owners.** `phase_d3/runs/*/closeout/outcome.json`,
  `d3_probes_20261017_110022/evidence/d3_probes_comparison.json`,
  `decisions.md` 2026-10-17.

**D2 COMPLETE: c4's SHARED CONFIRMATION is NO_GO (2026-10-16).** Run
`d2_confirmation_20261016_105802`: three probes from c4's initial checkpoint
on an admitted AU host, every identity equal to the protocol's.
- **Verdict.** Δ vs B −0.0106, one-sided UCB −0.0016 < SESOI 0.01; 0 of 3
  seeds positive. The usable guardrail passed (+0.067).
- **Cost.** $5.0260; D2's measured total is $23.5554.
- **Budget.** Project remaining $100.4494; the D3 plus fresh-confirmation
  reservation holds with $34.00 to spare.
- **Next.** D3 as redefined above.
- **Owners.**
  [`d2_confirmation_result_review.md`](../stages/stage-1/families/d_series/analyses/d2_confirmation_result_review.md);
  `decisions.md` 2026-10-16.

**D2 SCREENING COMPLETE (2026-10-16); STOPPED AT THE CONFIRMATION BOUNDARY.**
Run `d2_screening_20261015_203346`: eight probes on an admitted AU host
(`…@595.91.07`), every identity equal to the shared protocol's.
- **Selection.** By the frozen rule, **c4** (`3a4173e4…`) advances: Δ +0.0059
  vs B. It leads c3 by 0.0006, and no candidate was vetoed.
- **Cost.** $12.5212; the rung total is $12.9730 of the $25 envelope.
- **Programme.** Project remaining is $105.4754. D2 now holds only the
  confirmation ($8.51 at hard), and the D3 plus fresh-confirmation reservation
  holds with $30.52 to spare.
- **Executor's recommendation, not adopted.** It advised against funding the
  shared confirmation (c4's Δ is below the 0.01 SESOI). The maintainer has
  decided to run it: **c4 shared confirmation GRANTED, $12.00 cumulative**
  (`decisions.md` 2026-10-16), under the registered verdict.
- **Owners.**
  [`d2_screening_result_review.md`](../stages/stage-1/families/d_series/analyses/d2_screening_result_review.md);
  `decisions.md` 2026-10-16.

**D2 SCREENING GRANT (2026-10-15 UTC).** The record is kept below. Its three
$0 repairs are done, and attempts 1–3 are closed out:
- 183412: no capacity, $0;
- 183734: five SE/US hosts on 580.x refused, $0.4518;
- 193502: no AU capacity, $0.

**D2 v3 FORMAL SEARCH COMPLETE (2026-10-15).** Run `d2_search_20261015_051722`
(session commit `d64490ee`, scored_v1, L40S at $1.09/h).
- **Result.**
  - 92/92 expansions and 12 complete leaves.
  - The preregistered Top-4 is committed by the objective ranking, with no
    lineage diversity.
  - All four checkpoints were fetched before teardown and re-identified
    (MATCHED). Their sha256 were recomputed on the dev box; the bytes live at
    `<scr>/products`, outside git.
  - The provider confirms the pod is gone.
- **Cost.** **$5.5364** all-in, against $11.14 expected and $23.69 hard.
- **What the proxy shows (descriptive).**
  - The Top-4 is one lineage, WIDTH(dom) → DEPTH(dom).
  - It is identical under the objective, the raw union KL and the KL-only
    control (4/4).
  - The root reference changed DEPTH's first removed layer in 12/12 non-root
    expansions; the weighting changed 13 of 112 greedy choices.
  - D2's best root teacher-top-k KL is 7.2009, against D1's 7.4341 on its
    own evaluator. That is a cross-protocol proxy (erratum v1), not
    behaviour.
- **Owners.**
  [`closeout/outcome.json`](../stages/stage-1/phase_d2/runs/d2_search_20261015_051722/closeout/outcome.json);
  [`d2_search_evidence_review.md`](../stages/stage-1/families/d_series/analyses/d2_search_evidence_review.md).
- **Programme, re-derived from actual spend.** Superseded by the chain
  paragraph above:
  - D2 remaining is now $28.27.
  - After it, $90.18 is left against $66.45.
  - Project remaining is $118.4484 of $595.
  - Owners: `derive_budget.py`, `d_series_programme_budget.json`.
- **Not authorized:** D2 screening and confirmation; D3; a fresh confirmation;
  any promotion.

**D2 VERSION 3 (maintainer scientific decision, 2026-10-14; contract
revision 8 `1321017a…`, preregistration v3 `b5281092…`, APPROVED 2026-10-14).** An
Evidence-Informed Pre-Search Scientific Revision; the decision covers $0
protocol and engineering work only.
- **The objective.** `(1/T_x) Σ c_T(t) KL_U(t)`: `c_T = 1 − H^{K+1}/log(K+1)`
  is the frozen teacher's Top-200 + tail confidence; `KL_U` is on the
  teacher's Top-200 ∪ the candidate's own Top-200 + one tail
  (`reference_student_union_topk_tail_v1`), with exact retrieval of the
  teacher's candidate-only entries. Root reference for every consumer; full
  scope. Identity `objective.d2_teacher_topk_confidence_weighted_union_kl@v1`
  (`90e851fd…`). Three declared changes from D1.
- **Superseded.** Version 2 (`079031e3…`, prereg v2 `721ffddc…`): SUPERSEDED
  BEFORE FORMAL SEARCH — its Stage V validation (`d2val_20261014_103301`,
  $0.6532, PASS) stays version 2's adopted evidence. The student-uncertainty
  D2 and prereg v1: SUPERSEDED — NEVER EXECUTED.
- **Implemented and verified at $0.** Core support/objective/store/head,
  DEPTH, state evaluation, weighted statistics and the beam's metrics;
  oracle, consumer and refusal tests; a real-logits check on a stand-in
  checkpoint (0 bound violations, 73% bf16 boundary ties).
- **Price in force** (Stage W revision 2's measured terms, adopted;
  row selection scored_v1):
  - D2 v3 search: $11.14 expected, **$23.69** bound (fits the $30 cap).
    all_v1 would be $24.32. If the cache regresses: $33.32, and the driver
    stops.
  - Programme at hard, at the $595 cap: before the search, D2 + D3 + a
    fresh confirmation left $1.85. After the search's actual $5.54, it
    leaves $20.31 (re-derived 2026-10-15).
  - Owners: `d2_budget_v1.json`, `d_series_programme_budget.json`.
- **Stage W built and rehearsed at $0** (executable commit `4248d7db`):
  W1–W6 on Stage V's infrastructure, no B rebuild; the CPU rehearsal runs the
  driver's own `main()`. The D2 search's scored_v1 gate now needs stage W's
  evidence (Stage V's PASS was version 2's).
- **Stage W EXECUTED 2026-10-14:** run `d2v3val_20261014_170824`, **$0.2538**
  of the $1.22 grant. The campaign is CLOSED.
  - **Validation FAIL, not adopted.** The arithmetic gate `kl_bounds` failed:
    175 float32 positions fall outside a `4·eps·|log Z|` slack.
  - The float64 oracle bounds hold exactly, and every float32 union KL is
    within its registered tolerance.
  - Diagnosis: a gate-definition defect (the slack was calibrated on a CPU
    stand-in). It is not rerun, because fixing it would relax a registered
    tolerance after the FAIL. Integrity PASS; scored_v1 PASS.
- **Science (descriptive).**
  - c_T IQR 0.123 / 0.095, against v2's 0.042–0.055.
  - Neither the weighting nor the union moves the DEPTH choice (ρ 0.997 and
    1.000). The root reference alone moves it (26 → 17).
  - **Maintainer decision: HOLD, NOT terminated.** One round on one parent
    does not settle a full search. The protocol is frozen and there is no v4.
  - Owner:
    [`d2v3_stage_w_evidence_review.md`](../stages/stage-1/families/d_series/analyses/d2v3_stage_w_evidence_review.md).
- **Stage W REVISION 2 built at $0** (executable commit `7ef64f3b`, plan
  `31377a77…`, `validations/d2v3-gpu-validation/v2/`).
  - **The corrected KL gate.** Both partition KLs are checked against
    float64 from one error budget; the float64 order is checked; float32
    crossings are checked against the combined bound, per side, with
    per-position records.
  - **The validity report** now states the store's declared definition.
    Revision 1 has an erratum.
  - **Tests:** a predicate table, mutants, an independent oracle, and
    extremes.
  - **Grant:** a new grant, $1.22 all-in, $0.92 cap, with its own campaign.
    Revision 1 stays FAIL and CLOSED.
- **Stage W REVISION 2 EXECUTED 2026-10-14:** run
  `d2v3r2val_20261014_185259`, **$0.2493** ($0.5031 for Stage W in total).
  - **Validation PASS, ADOPTED.** Arithmetic 9/9, integrity, scored_v1.
  - **0 KL anomalies:** both KLs ≤ 1.146e-4 from float64, the float64 order
    is exact, and every crossing is inside the combined bound.
  - The campaign is CLOSED.
  - **Rubric, literal: "between".** **Recommendation:** proceed to the
    maintainer's preregistration v3 / formal-search review, with the claim
    boundary stated, once the $3.78 reservation shortfall is settled.
  - Owner:
    [`d2v3_stage_w_r2_evidence_review.md`](../stages/stage-1/families/d_series/analyses/d2v3_stage_w_r2_evidence_review.md).
- Owners:
  - [`d2_d3_objective_design.md` §12](../stages/stage-1/families/d_series/plans/d2_d3_objective_design.md);
  - `logs/stages/stage-1/phase_d2/budget/decisions.md`, entry for 2026-10-14 (D2 version 3).

**D3 OBJECTIVE (maintainer decision, 2026-10-13; unchanged by the D2
redesign).** D3 reads the candidate student's own Top-200 conditional entropy,
`c_s = 1 − H_s/log 200`.
- D3 minimizes `(1/T_x) Σ [KL − λ c_s]`, with λ = 7.34 frozen by a registered
  rule (`7b254538…`).
- The generic core support is bound into identity, and is absent when
  undeclared, so D1, R0 and the shared protocol are unchanged.
- DEPTH and state evaluation use it exactly. FFN/WIDTH/ATTENTION keep D1's
  local statistic, because no candidate exists at their selection.
- Motivation (contract revision 2): **capacity-aware student reasoning**.
  - Confidence is a proxy for structure selection, judged only by behaviour
    after recovery.
  - Teacher-native calibration is kept.
  - Own-rollout diagnostics apply to new candidates only, because B/q2 have
    no logits or checkpoints.
  - The B/q2 text-level baseline is in `analyses/d1_rollout_profile.json`.
- Owner:
  [`d2_d3_objective_design.md`](../stages/stage-1/families/d_series/plans/d2_d3_objective_design.md).

**R0 PASSED AND THE REFERENCE CALIBRATION IS DONE (2026-10-13); THE D2
SEARCH IS NOT AUTHORIZED.**

Owners:
[`d2_gpu_evidence_review.md`](../stages/stage-1/families/d_series/analyses/d2_gpu_evidence_review.md)
and `logs/budget/decisions.md`.

- **R0** (`r0_20261013_154325`, $1.5074): `scored_v1` is equivalent on the
  KL path.
  - DEPTH removal orders are identical.
  - Candidate scores differ by at most 1.65e-7 and state evaluation by
    1.28e-7, against a tolerance of 1e-5.
- **Reference calibration** (`refcal_20261013_170714`, $0.8069):
  - λ = 7.34 and the thresholds are frozen; contract revision 5 is
    `a01b1be7…`.
  - **The cache fix is validated on the GPU**: with a 34.9 GiB hoard, the
    reference was cached with 0 recomputes.
  - Cached and recomputed references are EXACT.
  - The objective since superseded (the old D2) adds +0.184 s per DEPTH
    candidate and +0.466 s per state evaluation. That measurement now prices
    D3.
  - Its scored-rows equivalence PASSES. It does not extend to the new D2.
  - Rescoring costs 1.83 min/probe.
- **Both sessions are closed:** pods deleted and confirmed, $2.3143 of the
  $5.76 granted.
- **D2 price** (redesigned D2): see the D2 paragraph above. The owners are
  `d2_budget_v1.json` and `d_series_programme_budget.json`.
- **D2 launch chain built at $0:** typed grant, launcher, pod branch, a soft
  stop taken from `soft_stop_minutes`, and a cache-regression guard. All of
  it is now on preregistration v3.
- **D2 v3 GO (maintainer, 2026-10-14).**
  - Preregistration v3 is APPROVED (hash unchanged).
  - The project cap moved $590 → $595 and `phase_d2` is on the formal book.
    The reservation rule holds: $1.85 is left at hard for D2 + D3 + a fresh
    confirmation.
  - ONE formal search is granted: scored_v1, about $23.69 hard at $1.09/h,
    search and Top-4 only.
  - The rubric's literal BETWEEN stays as recorded.
  - Owner: `logs/stages/stage-1/phase_d2/budget/decisions.md` 2026-10-14.
- **Not authorized:** D2 recovery, screening and confirmation; D3; a fresh
  confirmation.

**NEXT ROUND: R0 → D2 → D3 ON A SHARED BEHAVIOURAL EVALUATION (maintainer
decision, 2026-10-13).** D2/D3 do not retrain B or q2.
- A new, versioned protocol `d_series_shared_eval@v1` (`protocol_hash`
  `5ed198ae…`) reuses `d1_screening` / `d1_confirmation`, D1's seeds, recipe
  and evaluation protocol, and imports B's and q2's ten measured units.
- The $0 audit verified **10/10 units**: hashes match, and the raw generations
  re-score byte-exactly. Re-derived through the shared path, D1's verdict and
  ranking are identical. Checkpoints are retired, so the units are reusable
  **as measured** only.
- D2/D3 are controlled jointly at a one-sided α of 0.025 each. A pass on the
  shared rows (`SHARED_GO`) nominates for a fresh confirmation on the
  reserved d2/d3 battery and never promotes.
- **R0 is done:** PASS, $1.5074 (see above).
- Owner:
  [`families/d_series/plans/d2_d3_shared_evaluation_design.md`](../stages/stage-1/families/d_series/plans/d2_d3_shared_evaluation_design.md).

**THE D1 ROUTE IS KEPT (maintainer decision, 2026-10-12).** The NO-GO below
stands and nothing is promoted.
- B (`53e30566…`) stays the incumbent and the anchor of every formal comparison.
- q2 (`3a4b4ede…`) is the **working initialization baseline** for method work.
- Pre-vocabulary position selection is now implemented, opt-in and versioned,
  as `ExecutionConfig.prediction_rows="scored_v1"`. Only scored rows reach the
  output head; the historical path and every recorded identity are unchanged.
  It is verified on CPU, and its GPU equivalence validation (R0) needs an
  engineering grant.
- Owner of the code review, the measured Top-K benefits, the Stage-0
  teacher-native data gap and the next-round design:
  [`analyses/d1_followup_technical_review_and_next_round.md`](../stages/stage-1/phase_d1/analyses/d1_followup_technical_review_and_next_round.md).

**D1 CONFIRMATION IS COMPLETE. THE VERDICT IS `NO-GO`.** q2 does not confirm
against B, so B remains the standing incumbent and nothing is promoted. The run
was `d1_behavioural_20261012_064341` on pod `wzr7llw0shqc2k` (NVIDIA L40S,
$1.09/h). All six probes were trained and evaluated uncapped on
`d1_confirmation` at the three frozen confirmation seeds. They were scored in ONE
session under ONE attested evaluation protocol (`c82260e0…`), and every
generation admission was comparable. The teardown gate passed all twelve checks,
and the launcher deleted the pod itself.

```text
probe                correct_overall    usable_rollout
q2  s396880939     0.0353 (30/850)    0.6958
q2  s766527341     0.0576 (49/850)    0.7137
q2  s1004399678    0.0271 (23/850)    0.6579
B   s396880939     0.0424 (36/850)    0.6147
B   s766527341     0.0471 (40/850)    0.6000
B   s1004399678    0.0318 (27/850)    0.5674

pooled          q2 0.0400 (102/2550)   B 0.0404 (103/2550)
delta q2 - B    -0.000392   one-sided 95% [-0.007843, +0.007451]   SESOI 0.010
per-seed        -0.007059, +0.010588, -0.004706   (1 of 3 positive, 2 required)
usable delta    +0.0951 pooled; +0.0811, +0.1137, +0.0905 per seed (guardrail: pass)
verdict         NO-GO: the upper bound is below the SESOI; 0 vetoes
```

Owners: [`evidence/confirmation_verdict.json`](../stages/stage-1/phase_d1/runs/d1_behavioural_20261012_064341/evidence/confirmation_verdict.json)
(sha `4c0db018…`, verdict_sha256 `dea0678e…`) and the run's
[`closeout/outcome.json`](../stages/stage-1/phase_d1/runs/d1_behavioural_20261012_064341/closeout/outcome.json).
The verdict was computed ONCE, off-pod, by `behavioural_verdict.py`. It read the
durable store at a clean commit (`da7a0711`) and used C0's rule unchanged: the
stratified prompt-cluster bootstrap with 20000 iterations and D1's own seed
188612737. No measurement was repeated.

**The usable-rollout gain is real but it is not the endpoint.** q2 raises the
usable-rollout rate by about 9.5 points on every confirmation seed, as it did in
screening. Under the frozen design that is a guardrail, and it passed. It cannot
turn a NO-GO into a GO. A claim built on it needs its own preregistration.

**D1 SCREENING IS COMPLETE.** In attempt 8 (`d1_behavioural_20261011_135910`),
all ten probes trained, were evaluated uncapped on `d1_screening` and were
scored in ONE session under ONE attested evaluation protocol, and every
generation admission was comparable. The frozen rule **advanced q2**.

```text
probe              correct_overall   usable_rollout
q1  s614923639   0.0306 (26/850)   0.6853
q1  s516448251   0.0271 (23/850)   0.6368
q2  s614923639   0.0376 (32/850)   0.7347
q2  s516448251   0.0224 (19/850)   0.6789
q3  s614923639   0.0235 (20/850)   0.6105
q3  s516448251   0.0212 (18/850)   0.5474
q4  s614923639   0.0200 (17/850)   0.5979
q4  s516448251   0.0141 (12/850)   0.6474
B   s614923639   0.0176 (15/850)   0.5453
B   s516448251   0.0259 (22/850)   0.6284

pooled over both seeds; B = 0.02175
arm correct   delta_vs_B  guardrail
q2  0.03000  +0.00825  pass  ADVANCES
q1  0.02885  +0.00710  pass
q3  0.02235  +0.00060  pass
q4  0.01705  -0.00470  pass      (runner-up q1 by 0.00115)
```

Owner: the run's [`closeout/outcome.json`](../stages/stage-1/phase_d1/runs/d1_behavioural_20261011_135910/closeout/outcome.json).
`rank_screening_offpod.py` recomputed the ranking and the selection from the
secured store, and both are identical. The screening delta carries the winner's
curse, so only the confirmation rung estimates the effect. A GO would promote
nothing on its own.

```text
subrun                         all-in      min   ended on
d1_behavioural_20261010_082900  0.1712      9.4   root_loader seam called without its spec
d1_behavioural_20261010_090343  1.4934     81.2   incumbent loader never supplied
d1_behavioural_20261010_103442  3.1238    169.5   engine probe could not import its own dep
d1_behavioural_20261010_132919  3.5421    192.3   evaluator had no image digest in its env
d1_behavioural_20261010_200001  0.0000      0.0   budget boundary, no pod (funding model)
d1_behavioural_20261011_083610  3.3565    182.8   scorer passed filenames, not set specs
d1_behavioural_20261011_114853  0.6837     38.0   stopped by the maintainer, not a failure
d1_behavioural_20261011_135910 18.1148    982.1   COMPLETE: 10/10 scored, q2 advances
d1_behavioural_20261012_064341 10.3446    561.0   COMPLETE: 6/6 scored, confirmation NO-GO
                               -------  -------
                               40.8301   2216.3   of the $130.00 phase allowance
```

Owner of every figure: each run's `closeout/outcome.json`, summed by
`behavioural_authorization.consumed_by_prior_subruns`. The project-wide books
come from `derive_budget.py` (table near the end of this file).

**Attempt 8 was the first D1 behavioural session to reach ALL_DONE, and its
teardown gate blocked on two closeout links no earlier attempt had executed.**
The artifact specs declared `results/`, `per_sample/` and `generations/` as
bare directories, but the manifest counts files. And the per-probe fetch
entries carry no `rc`, so the runner's fail-closed reader rejected all ten
secured probes. The pod was held under its watchdog. Its whole evidence tree
was pulled and verified byte-identical to the poll-secured copies, and only
then was the pod deleted through the provider. Both links are repaired in
`351f6e99`, and the archive chain was verified on the real output. One gap
remains: the per-step `train_log.jsonl` survives only for the two B probes.
Every probe's training identity is in its scored result, and preservation now
keeps those records.

**Frozen and unchanged:** design `f9c6688f…`, preregistration `aa70338a…`, arms
q1–q4 plus standing incumbent B (`53e30566…`), seeds 614923639 and 516448251,
the `d1_screening` battery, the recovery recipe, the scorers and the ranking
rule.

**THE CONTROL ARM WAS THE ARM C1 BEAT, and that is now corrected.** The design
declared `fe9683e6` / `c313d1b4` — C1's `attention.weight_proxy_v0` arm. C1
returned GO, so the checkpoint that stands is C1's **treatment**:

```text
standing incumbent B   53e30566c5f795f1870d76c1fa6a970ddc507fa5459047f3010ff…
                       attention.activation_importance_v1, calib.domain_balanced@v1
NOT                    c313d1b4081b9a3b410dddf7a29ebcaad8dd0759179d51e1d7612…

C1's delta between the two arms   +0.013725
the D-series SESOI                 0.010
```

The margin exceeds the bar, so the error could not merely add noise — it lowered
the bar by more than the bar, identically for every candidate.

**It was not a new scientific choice and the maintainer's decision says so.**
Repository evidence already established it: `c1_arm_identities.json` names which
arm is which, C1 returned GO, and Phase-C2 defines `B_ARTIFACT_DIGEST =
53e30566…` while describing B as "the frozen C1 treatment". The old D1 identity
was a defect. Owner of the finding and its resolution:
[`analyses/d1_control_arm_identity.json`](../stages/stage-1/phase_d1/analyses/d1_control_arm_identity.json).

**The identity is DERIVED now, not typed.** `write_d1_design.py`'s two constants
are gone; `phase_d_series/incumbent.py` reads C1's recorded verdict and C1's
measured arm identities. The design block carries all four content identities
and `state_id: null` — the arm's own shape, since the promoted arm was built as
a fixed path.

**The blocker and the refusal are KEPT.** The design is a file and the
derivation is code, so `incumbent identity` stays in `BLOCKER_SPECS` and
`arms()` still refuses a design that disagrees. The regression drives that
refusal through the exact historical value, so it stays exercised now that the
live design passes.

**THE SEEDS ARE REBOUND, prospectively.**

```text
design_hash    f9c6688f91dc9d47…      (was bc811dc027faf874…)
screening      614923639, 516448251
confirmation   396880939, 766527341, 1004399678
excluded       20260726, 20260801, 20260813, 696460635, 1635674081, 1656475568
```

C0 requires the seeds materialized and hash-bound **before** any candidate
behavioural result exists, and none does: no probe trained, no authorization
issued, no pod created. The execution preregistration that hash-binds these
values was written afterwards, before any launch (`aa70338a…`).

**AND THE ARM-MATERIALIZATION COST WAS PRICED ONCE FOR FIVE ARMS.**
`parent_replay_and_incumbent_rebuild: 22.0` sat in the *fixed* session
overhead — C3's figure, for a session that had one arm to rebuild. It is now a
per-arm term against a **required** `n_arms`:

```text
screening     10 probes · 5 arms   110.0 mat + 82.0 overhead   1355.71 min  $25.0053
confirmation   6 probes · 2 arms    44.0 mat + 82.0 overhead    824.23 min  $15.2025
chain                                                                       $61.6975
```

22.0 min is C3's own component figure, and the rematerialization campaign then
measured two of these four candidate paths end to end on the same L40S at
**16.05** and **21.34** min — both inside it, so the bound that contains the
measurements is what is priced. Screening fits the `$30.0000` per-session
envelope and the chain fits `$68.7925` of remaining formal allowance. Pricing
repair, not execution: nothing was authorized.

**AND A THIRD REPAIR, FOUND WHILE CLOSING THE ROUND.**
`phase_d_series/source_evidence.py` produced a **hash-seed dependent** record,
so `autoinit_d_series_source_evidence.json` could not regenerate identically
and its test passed only when the ambient `PYTHONHASHSEED` matched the one in
use when it was last written. Two causes, both ties broken by set iteration
order: the rare-token choice in `near_duplicate_screen`, and the first-strict-
maximum partner scan in `bare_problem_screen` — which returned `17` at one seed
and `458` at another as "the consumed problem this candidate resembles". Total
orders fixed both; verified one digest across seeds 1, 7 and 13.

What moved in the record: two descriptive `with_any_neighbour` counts and the
review list's partner choice and tie order. What did **not**: every
`at_or_above` band, `n_to_review`, and every eligibility, survivor, admitted
count, content hash, status and blocker. The screen declares itself
`_not_an_acceptance_criterion` and nothing a decision rests on changed.

**BOTH UNRETAINED FINALISTS ARE REPRODUCED AND SECURED.** The
rematerialization campaign is CLOSED.

```text
q2  afd50c9ff0e3d20542bb5473ea745b55    963.2 s   adopted, differ: []
q4  3fcaf42eaa91b3ed02eab6c2f3213bfc   1280.3 s   adopted, differ: []

artifact_digest · weights_digest · single_shard_sha256 · arch_signature
all four match, both leaves, all eight pinned steps
```

Identity-verified three times: on the pod against each step's pin, on arrival
from the bytes that transferred, and again independently on this host. Owner:
[`d1_replay_002/closeout/outcome.json`](../stages/stage-1/phase_d1_replay/runs/d1_replay_002/closeout/outcome.json).

**The campaign settled `$3.4490` of `$10.0000` over seven subruns.** Four
failed, and every one was
the same class — an **input** the completed search recorded and the replay did
not carry. Not one was a property of the checkpoints.

```text
r4  the root state       use_cache on the loaded teacher
r5  the operator config  Top-200 support + supervised_target, vs sha256({})
r6  the execution knobs  mbs=3, length_sorted_v1 — which no hash covers
```

r6 was the informative one: DEPTH reproduced byte-exactly there while FFN did
not, and that asymmetry identified the cause. DEPTH's greedy block choice
compares KL gaps far larger than batch-order float noise; FFN keeps the top
3072 of 9728 neurons, and near that cutoff a different reduction order flips
the kept set. Three `$0` agreement checks now cover the three classes of
input, each derived from the search's own records and each mutation-verified:

```text
derive_root_state          the parent the operators start from
verify_operator_configs    the protocol they run under
verify_execution_config    the runtime shape they reduce in
```

**The host driver was never the discriminator.** r7 ran on `595.91.07` where
the search and r6 both ran `580.126.09`, and reproduced exactly across that
difference.

**THE BEHAVIOURAL BATTERY IS NOT A BLOCKER, and a stale pointer made it look
like one.** `d1_evidence_capacity.json` reports `batteries_remaining: 0`,
binding on MATH-500 — correct for the question it answers, which is how many
further batteries the ORIGINAL C1 source populations can yield. The realized
D-series family superseded it on 2026-10-03:

```text
family_id                 d_series_behavioural_v1
status                    BUILT / VERIFIED
capacity_source_blocker   CLOSED
d1_evidence_blocker       CLOSED
roles required by D1      d1_screening, d1_confirmation
each role                 950 prompts, 850 scorable, frozen stratum balance
realized on disk          14 of 14 D1 files match the manifest byte-for-byte
```

The design's `evidence.status` has said CLOSED all along and `open_blockers` has
been empty; what misled a reader was `inputs` listing the capacity record as a
peer of the live ones. It is now named `_superseded_capacity_record` with its
reason, the live owners are named, and a regression asserts all of it. The
capacity record is KEPT — it is the provenance showing why the family was
necessary.

**THE D1 FORMAL TARGET-AWARE SEARCH IS COMPLETE.** Run
`d1_search_20261006_210210` ran its full trajectory, produced **12 complete
leaves**, committed a **Top-4** candidate set, and secured all four checkpoints
off-pod with every digest matching what the search itself recorded. `$10.0277`
of `$21.4897`, 552 of 1125.55 authorized minutes. Owner:
[`runs/d1_search_20261006_210210/closeout/outcome.json`](../stages/stage-1/phase_d1/runs/d1_search_20261006_210210/closeout/outcome.json).

```text
terminal          ALL_DONE            92/92 expansions · 172 states · 12 leaves
teardown gate     allowed, NOT emergency, 11 of 11 checks true, failed_check null
products          4 of 4 secured and identity-verified, 1.11 GiB each
manifest          5 of 5 required, nothing missing, streams quiescent
pod               gw4ofgfphr07ea deleted, provider-confirmed gone
```

It is the first of three attempts to reach a clean, non-emergency teardown
gate. The pod recomputed `design_hash 83cd49ff2e833909` and `config_hash
8fa0a2c91079b24a` and both match the authorization, so the Top-4 design is
confirmed on the device rather than argued about.

**AND THE RANKING CARRIES A FINDING THE RETENTION DECISION NEEDS.** Top-4 is
**not** the four best leaves by the proxy. `beam.pareto_multi_objective@v2`
rotates selection over distinct **lineages** across Pareto fronts, so widening
2 to 4 bought structural diversity and not score breadth:

```text
dom  SEL   equal_mean   state_id            why
  1  TOP4    7.434143   e5e3edb0477b2514…   front 0, ffn-first lineage
  2    -     7.650625   afd50c9ff0e3d205…   shares a selected lineage
  3  TOP4    8.233053   56388d47b6a71e1b…   front 2, depth-first lineage
  4    -     8.310306   3fcaf42eaa91b3ed…   shares a selected lineage
  5  TOP4    9.682548   a2b2f04ae642ac69…   front 2, attention-first lineage
  6    -     8.322881   46875b77689f2acc…   shares a selected lineage
 ...
 11  TOP4   15.226753   ea4fe4d356b8c8f4…   front 6, the ONLY width-first leaf
 12    -    18.393698   e2b84a6d1c935d66…
```

The fourth finalist is **dominance rank 11 of 12**, at `15.226753` against
`7.434143` for the first — **2.05x** the teacher KL, and worse than seven leaves
that were not selected. The widening was adopted so the cheap ranking could not
eliminate a candidate it cannot reliably rank, meaning the ones at ranks 2 and 4
(`7.65`, `8.31`); those are **still excluded**, because they share lineages with
the states already kept. Retention WIDTH and retention CRITERION are different
choices and widening the first did not change the second.

The complete 12-leaf ranking is preserved in full at
`evidence/complete_leaf_ranking.json` with every objective value, operator path,
calibration profile and digest, precisely because only four are products: a
retention-width decision must not destroy the ranking that informed it.

**THE MAINTAINER ANSWERED IT ON 2026-10-07, AS A STANDING RULE.** From D1
onward and for every future full search, lineage diversity is used only during
search-time beam **pruning**; final post-search Top-K selection is **quality
order alone** — the ε-Pareto fronts, best to worst, with the deterministic
within-front tie-break, concatenated, first K. No new scalar score, and the
completed search is **not** rerun. Owner:
[`decisions/post_search_finalist_retention.json`](../stages/stage-1/phase_d1/decisions/post_search_finalist_retention.json).

So D1's behavioural finalists are quality positions 1–4:

```text
q1  e5e3edb0477b25147de952153da8fc21   RETAINED, secured, identity-verified
q2  afd50c9ff0e3d20542bb5473ea745b55   NOT RETAINED — rematerializing
q3  56388d47b6a71e1b49e44929e48d4061   RETAINED, secured, identity-verified
q4  3fcaf42eaa91b3ed02eab6c2f3213bfc   NOT RETAINED — rematerializing
```

The lineage-diverse 1/3/5/11 selection above remains **historical evidence of
what the search actually committed** and is not rewritten; Phase-B and C2 keep
the selection semantics they ran under. `a2b2f04ae642ac69…` and
`ea4fe4d356b8c8f4…` are retained as measurements and hashes, and their weight
bytes are retired once q2 and q4 are secured.

**Behavioural screening is BUILT and EXERCISED ON REAL HARDWARE; its live
state is the top of this section.** Four candidates at two recovery seeds plus
the incumbent at two matched seeds is ten screening probes, then one advancing
candidate, then a fresh three-seed confirmation against B. The first four
subruns reached, in order, arm materialization, the incumbent's build, the
engine probe, and a PASSING attestation plus a fully trained first probe,
which the per-probe generation admission then correctly refused.
The priced cell below (1355.71 min / $25.0053) is the PRE-RUN estimate; the
MEASURED model is 981.7 min / $17.84 and lives in
`analyses/d1_screening_budget_boundary.json`, which supersedes the estimate for
planning while leaving the authorized cell untouched.

What exists and is verified at `$0`: the five-arm field, with the four
candidates' secured bytes hashed against all four recorded identities and the
incumbent's construction spec checked to pin the same four the design binds; the
probe schedule and its agreement with the priced design; the `d1_screening` role
re-hashed against the realized family (950/850, 7 of 7 files, both roles
disjoint); the rebound seeds; the frozen recovery recipe and the refusal of any
config that differs outside C1's override set; the mechanical ranking across its
five decision cases; the scorer, pinned to the role with no `--battery` flag; and
the driver, which asserts the whole contract before any weights load.

**All five arms are materialized ON THE POD** along digest-pinned paths. The
candidates' local copies are evidence for the `$0` identity check, not the
execution path: a 1.19 GiB checkpoint fits neither transport — scp has a
hardcoded 600 s per-asset timeout against a 0.72 MB/s uplink, and the relay has
about 1.756 GiB of private-storage headroom. B has no local bytes at all and is
rebuilt from `phase_c2.baseline.frozen_baseline_spec`, the one owner of that
construction, as C2's and C3's behavioural sessions did.

**The launcher, the authorization issuer, the sweep contract and the execution
preregistration EXIST NOW** — built by the 2026-10-10 readiness round this
document's "Right now" section describes. The paragraph that stood here said
they did not exist, deliberately, because building them was gated on the
maintainer's readiness process; that process is the one that built them.

**Three attempts, and the two failures bought the gates the third needed.**

```text
d1_search_20261006_055409   $0.2513   stage A, driver attribute name
d1_search_20261006_101725   $8.1716   RunPod account balance exhausted mid-beam
d1_search_20261006_210210  $10.0277   COMPLETE
TOTAL                      $18.4506
formal remaining  $68.7925 of $156.6523   ·   package $73.8184 of $176.6523
```

The second failure produced `SessionRunner.check_account_funds`, which this run
reports passing: *the provider account holds `$199.9506` against the `$30.0000`
this session must be able to fund*. It also produced the generic
emergency-closeout repair — `finish_emergency` now passes
`streams_at_risk(None, streams)`, and `observed_stop_cause` classifies a stop
from the watchdog journal instead of asserting a watchdog termination that never
happened.

**The non-root DEPTH finding is corroborated across two hosts.** `31.1` min here
against `32.0` on the previous host, both against a `22.9759`-min priced cell —
agreeing to within 3% because the operator is GPU-bound. **1.36x**, applicable to
D2/D3 full-search pricing and to any future non-root `depth.causal_kl_greedy_v1`,
and NOT to screening or confirmation, which never execute it. CPU-bound work did
vary with the host — other operators `0.45` vs `0.77` min, materialization
overhead `0.26` vs `1.02` min per expansion — which is why stage C finished in
528 min against a 778-876 min projection built from the slower host.

## The test suite has a boundary now, and the trees line up

**`pytest` means the CORE suite: 3,030 tests, ~4m50s.** Reusable framework
behaviour and generic integration contracts, nothing else. It aims to be
**green** — a red test in it means a current core problem, not a closed
experiment's record. AGENTS.md **§2.8a** names the three suites and
`testpaths = ["tests"]` makes the first the default.

```text
pytest                                              core full suite
pytest scripts/stages/stage-1/phase_d1/tests   a current experiment
pytest scripts/stages/stage-1/phase_c2/tests   historical verification
```

**The eleven "expected" failures are gone from the default run, and none was
repaired to get there.** Every one was a closed experiment's historical-state
assertion — C1's readiness gates and session contract, C2's behavioural proposal
and three full-search chain proposals, C2's full-search budget/determinism/
headroom, C1's provider-resource agreement, continuation-B's preregistration
digest. They live with their experiments and still run on request.

**The experiment tree mirrors the evidence tree, row for row.** One owner per
`logs/stages/index.json` experiment id — the E-series ladder has `e3`…`e8b`, and
the C2 family's four separate ids (`phase_c2_full_search`, `phase_c2_replay`,
`phase_c2_behavioural`, `phase_c2_baseline_completion`) plus `continuation_b` own
their own tests rather than sharing a prefix.

```text
scripts/stages/stage-1/phase_d1/   <->  logs/stages/stage-1/phase_d1/
scripts/stages/stage-1/phase_c3/   <->  logs/stages/stage-1/phase_c3/
scripts/stages/stage-3/tests/      <->  logs/stages/stage-3/
```

**Specific experiment imports from the core suite: ZERO**, enforced by
`tests/architecture/test_core_suite_boundary.py` — no core file imports an
experiment package, every `experiments.*` import from core is a shared
application module, no core file loads a named experiment launcher, and no core
file reads a concrete historical run. The allowed set is derived from the tree,
so adding an experiment cannot widen it.

**And the core result no longer depends on historical evidence existing.**
Archiving attempt 12's records, its preserved leaves or C1's cuda-stage-f
directory changes nothing — not even a skip. The Stage-1 importer's nine
refusals are proved against a two-leaf search built under `tmp_path`; the CUDA
launcher's budget accounting against an authorization and ledger the test
writes. All 14 core skips are live declarations, not absent records.

**NEXT SESSION, BEFORE RESUMING D1.** `review/d1-target-aware` (`161215c9`)
diverged from this refactor at `4dc579ba` — three commits on its side, four
behind. Once this refactor is on `main`, **rebase the D1 work onto the new main
first**; continuing on the old tree would reintroduce `tests/autoinit/` and the
flat `scripts/experiments/phase_d1/` paths this round removed.

Stage ownership comes from [`index.json`](../stages/index.json), not
from names: Stage 1 holds `phase_a`, `phase_a3`, `phase_b`, `phase_c1`,
`phase_c2`, `phase_c3`, `phase_d1`, `measurement` and `recovery_continuation`;
Stage 3 holds the E-series ladder. **A3 is its own package now** — the index has
always called it its own experiment, while its six modules sat inside
`phase_c3`.

`stage-1` is not a Python identifier, so `scripts/stages/__init__.py`
extends `__path__` over the stage directories and `experiments.phase_d1` keeps
resolving. No import in the repository grew a stage, and core knows nothing about
stages — the closure deriver follows a grouped package by globbing one level,
reading no directory name.

**What a session's pod gate runs is now declared POSITIVELY.**
`SetupManifest.test_paths` names the suite; the ignore-complement is gone.
`autoinit_c1_launch` recorded that complement going stale six times, once per
experiment preflight directory created after C1 closed — each one a directory a
C1 pod would have collected on its own meter. And `scripts/shared/pod/setup.sh` ran the
whole suite **twice**, once for a `tail -3` and once for an exit status; it is one
invocation with `tee` and `PIPESTATUS[0]`.

## What `main` carries

**Research A (v1, A-E, v2 / A-TM) and Research B's design and engineering validation, integrated 2026-11-11 (UTC)
by SQUASH AND MERGE per AGENTS.md P12.2, on the maintainer's instruction ("Research A 最终关闭与 Squash Merge
Main").** One commit on `main` collapses everything on top of `72492e46` (the Stage-2 squash): the 233 commits up to
the reviewed `e79c8f6a`, plus this round's closure and pre-integration record commit after it.
- Research A v1 (D4 scale): STOPPED 2026-10-31, its grant closed; A-E PASS; B-E FAIL (engineering only);
- Research A v2 / A-TM: the supplement, the inputs, the hybrid full search, A1, the packed round (packed full search,
  tool generation, six_category_schema_restored), Stage 3 A1/A2/C1-6cat-sr and A-MIX-6cat-sr; verdict
  CURRENT_METHOD_NO_GO; the A-TM and A-E grants closed (`study_engineering.require_open`);
- Research B (projected residual): design and engineering validation; its teacher `pending`, nothing formal;
- every record, raw evidence file, checkpoint identity and closed grant, unchanged. Weights are not in git: on the
  three volumes, the eight final students on the dev box, the packed Top-1 and one student on the relay.

```text
source branch : research/teacher-modes-and-projected-residual   (NOT deleted -- P12.2)
archive tag   : archive/research-teacher-modes-and-projected-residual-2026-11-11 (the final tip)
merge base    : 72492e468bf1449ecdd4bcadb6611003f7c175b9   (main before)
reviewed tip  : e79c8f6a81ea8817f015f82f78bd2445c57d91f6
branch tip    : named by the squash commit and the tag; a record on the branch cannot carry its own hash
squash commit : `git log -1 main`
```

- **What was tested** on the final tree: the core full suite and the experiment suites of every directory the branch
  changed (teacher_modes, shared, projected_residual, calibration_volume, reasoning_data, migration), reported apart;
  the counts are in `logs/stages/stage-2/teacher_modes/budget/decisions.md` 2026-11-11. Four failures of the closed migration suite fail on
  `main` as well and are left as they are.
- **Reachability.** 769 commit hashes the records cite resolve; 139 exist only on the source branch, which is why
  it and its tag are kept permanently.
- **Left byte-for-byte as recorded:** the raw `launch.log` evidence of two A1 runs keeps its trailing spaces (the
  provider CLI's own usage text), so `git diff --check` reports them; they are evidence, not formatting.

**Stage 2 (H1, H1-PA) and the mixed calibration 2x, integrated 2026-10-27
(UTC) by SQUASH AND MERGE per AGENTS.md P12.2, on the maintainer's
instruction.** One commit on `main` collapses everything on top of `2a8bae78`
(the Stage-0 squash): the 75 commits up to the tested tree `d5f1c6f2`, plus the
pre-integration record commit after it.
- Stage-2/3 H1: P1g PASSED, P2's four formal units, frozen decision
  NOT_RESOLVED (FLOOR); annulled for promotion by the maintainer
  (`plans/h1_annulment.json`);
- H1-PA: PA2v and PA2's six formal units, preregistered result INCONCLUSIVE
  (FLOOR_A);
- the mixed calibration 2x (MC1, MC2): preregistered M = NO_GO; grant closed;
- every record, raw evidence file, checkpoint identity and closed grant of the
  three, unchanged. The checkpoints' bytes are on volume `am5m373kuq`, not in
  git.

```text
source branch : stage2/reasoning-data   (NOT deleted -- P12.2)
merge base    : 2a8bae7848f99076eded2a7c6bf7038f166247c4   (main before)
tested tree   : d5f1c6f2a89471f99d9477b3b39e11178998b47b
branch tip    : named by the squash commit; a record on the branch cannot
                carry its own hash
squash commit : `git log -1 main`
```

- **What was tested**, on `d5f1c6f2`: the core full suite 3,828 passed / 27 failed / 38 skipped
  (13 min). All 27 were in `tests/integration/test_simulator_restore.py`: 25 the
  pod simulator refusing below 20 GiB free (the dev box has 5 GiB), 2 the
  threshold tests reading the session's override. That file rerun with only
  `PODSIM_MIN_FREE_GIB=3`: 36 passed. The stage-2 `reasoning_data` and stage-0
  `calibration_volume` experiment suites: 495 passed.
- **The honest limit.** The tip adds only pre-integration records on top of
  `d5f1c6f2`: this section, `current.json`'s `branch`, and
  `decisions.md`.
- **Reachability.** Every commit hash the records cite was checked before the
  squash: zero unreachable. The source branch is where this round's commit
  hashes live, so it is kept permanently.
- **Budget: four things kept apart** (maintainer, 2026-10-27). None of them
  substitutes for another.
  1. *The provider's bill and live resources*: the provider's own billing and
     account listing. `main`'s newest committed snapshot is
     `closeout/mixed_position_final.json` (2026-10-26T23:57Z). Newer snapshots
     are on `research/teacher-modes-and-projected-residual`.
  2. *The project's cumulative commitment* against the $740 cap: $723.30 in
     that closeout. The provider-based accounting audit of 2026-10-27 is newer
     and puts it at $724.345 (headroom $15.655). It lives on
     `research/teacher-modes-and-projected-residual` (commit `811664f9`,
     `logs/stages/stage-0/calibration_volume/budget/audits/`), verdict CLOSED, and reaches `main` only with that
     branch.
  3. *Historical budget records*: run records, grants and closeouts as booked.
     `derive_budget.py` on `main` still reads the stale $712.17 cap of the C1
     package (the audit's finding 1, fixed on the research branch). A
     records-based remainder is never spendable headroom.
  4. *Unfinished attribution and governance*, NOT explained by the audit:
     - the provider billed $37.53 more before the 2026-09-11 anchor than the
       maintainer's stated anchor, and 55 pods ($77.33) billed before it are
       named by no record. Whether that is project spend is unverified;
     - network-volume rows carry no volume id; $0.34 of them lies outside
       every recorded volume lifetime;
     - the issuers do not scan engineering-campaign subruns for unposted
       pods. **Before any paid authorization** the issuing chain must cover
       campaign subruns, and the provider's live billing and resources must be
       read again.
- **Where work continues.** On `research/teacher-modes-and-projected-residual`
  (Research A and B, $0), which descends from `d5f1c6f2`. It takes `main` by a
  merge commit rather than a rebase, so its pushed commits and the identities
  its records cite are not rewritten. `main` then becomes its ancestor, and a
  later squash of it collapses only its own commits.

**The Stage-0 calibration-volume programme, integrated 2026-10-21 (UTC) by
SQUASH AND MERGE per AGENTS.md P12.2, on the maintainer's instruction.** One
commit on `main` collapses everything on top of `32246d12` (the D-series
squash): the programme's commits up to the closeout tree `fa311c67`, plus the
pre-integration record commits after it.
- the data audit, eval-set-1 (frozen, identity 2) and its registry;
- the root-level pilot, the resolution check, the search-cost bench;
- the preregistered formal study (d1/d2/d4) and the Top-4 extension (24
  students), both analysed;
- the volumes' retirement, the provider-verified budget reconciliation, the
  index-gap and provider-resource fixes, and the Stage-2/3 handoff.

```text
source branch : stage0/calibration-volume-mixture   (NOT deleted -- P12.2)
merge base    : 32246d126ee8b6920a9282a0793dfa81d2f47fae   (main before)
branch tip    : named by the squash commit; a record on the branch cannot
                carry its own hash
squash commit : `git log -1 main`
closeout tree : fa311c679cbf0454966ed50034849cb48dbf5385
```

- **What was tested.** The broad convergence ran on the closeout content of
  `93a7f1c5`: docs, infrastructure, architecture, data and integration suites
  1645 passed / 31 skipped / 0 failed (the pod-simulator file excluded: it
  refuses below 20 GiB free and the dev box has 13 GiB); the calibration_volume
  experiment suite 94 passed. After it, `76c50bb3` added the cap chain to the
  reconciliation writer (run, output committed) and the docs suite passed again
  (166) at `fa311c67`.
- **The honest limit.** The tip adds only pre-integration records on top of
  `fa311c67`: this section, `current.json` and `decisions.md`.
- **Reachability.** Every commit hash the records cite was checked before the
  squash: zero unreachable. The source branch is where this round's commit
  hashes live, so it is kept permanently.
- **Where work continued.** On `stage2/reasoning-data`, cut fresh from that
  squash commit (itself integrated 2026-10-27, above).

**The D-series and its closure, integrated 2026-10-17 (UTC) by SQUASH AND
MERGE per AGENTS.md P12.2, on the maintainer's instruction.** One commit on
`main` collapses everything on top of `c8f714af`: the 149 commits up to the
tested tree `27c279b6`, plus the pre-integration record commits after it.
- D1's behavioural rungs: screening, then the NO-GO confirmation;
- D2: search, screening, and the NO_GO shared confirmation;
- D3: structural STRUCTURAL_CHANGE, probes INCONCLUSIVE;
- the D-series closure and the forward baseline D1 + `scored_v1`;
- the Stage-0 handoff.

```text
source branch : exec/d1-behavioural-readiness   (NOT deleted -- P12.2)
merge base    : c8f714afb346aaea3e269230c94cef526cb6f76b   (main before)
branch tip    : named by the squash commit; a record on the branch cannot
                carry its own hash
squash commit : `git log -1 main`
tested tree   : 27c279b6b10d93f75e0a3a7d5b11131cf03345d8
```

- **What was tested.** The tested tree is the closure commit `27c279b6`:
  - core 3680 passed / 32 skipped / 0 failed;
  - every touched experiment suite green.
- **The honest limit.** The tip adds only pre-integration records on top:
  this section, `current.json`, `decisions.md`, the handoff's `main` line and
  the regenerated log inventory. Nothing executable changed after
  `27c279b6`.
- **Reachability.** Every commit hash the records cite was checked before the
  squash: zero unreachable. The source branch is where this round's commit
  hashes live, so it is kept permanently.
- **Where work continued.** On `stage0/calibration-volume-mixture`, cut fresh
  from that squash commit (itself integrated 2026-10-21, above).
- **Earlier integrations** (`git log main` owns the hashes):
  - `c8f714af`, 2026-10-10: the six-tree information architecture, source
    `migration/info-architecture`;
  - `4500d775`, 2026-10-05: the Top-K protocol, source
    `prep/d-series-topk-tail`;
  - `06cab9c8`, 2026-10-03: the test-suite boundary, described below.

**The test-suite boundary refactor, integrated 2026-10-03 by SQUASH AND MERGE
per AGENTS.md P12.2.** One commit on `main` collapsing six:

```text
squash commit : 06cab9c8f106ed6f35db4c5cd6bf9d47288da139   on `main`
source branch : refactor/test-suite-boundary   (NOT deleted -- P12.2)
branch tip    : c7a39f3b070dc0b8fba16e7dff3b0b6c26c0a778
merge base    : 4dc579ba4938e1a2bfb05565d0b3594077bb531e
tested tree   : a2dab91ceb773699079cab4d15b03dfb67691ed2
```

**What the `2945 passed` measurement does and does not cover — corrected
2026-10-03 on maintainer review.** The squash was correct and is not being
rewritten; the claim made about it was too strong. Precisely:

```text
a2dab91c  the measured implementation/test tree, and the approved commit
c7a39f3b  adds pre-integration state/decision records on top
          (logs/state/current.json, logs/state/current.md,
           logs/budget/decisions.md -- nothing executable)
06cab9c8  tree == c7a39f3b tree, byte for byte, verified before pushing
          tree != a2dab91c tree
```

The earlier wording said the squash preserved *the measured tree*. It preserved
the **branch tip's** tree, which is a different object: `c7a39f3b` edits three
records, and **6, 4 and 1 core test files read them respectively** — the suite
asserts *on* those documents, so "touches nothing the suite executes" was wrong.
No executable implementation changed after `a2dab91c`, which is why a rerun was
not thought necessary; but those final state-only changes were **not separately
rerun at that point**, and that is the honest limit of the evidence.

The later D1 reconciliation's green core suite is new validation covering those
records — on a different tree again, with its own content. Where a record needs
the commit that produced the `2945 passed` measurement, it is `a2dab91c`.

**The branch is kept permanently, and it is load-bearing.** 623 distinct commit
hashes across the records resolve through branches, not through squash commits —
`session_commit`, `authorized_session_commit`, `head_commit`,
`swept_base_commit`, `declared_at_commit`, `git_commit` and the commit a
comparison names as having computed it. Checked before the squash and again
after: zero unreachable. The usual post-squash branch cleanup would invalidate
every one of them.

What changed: `pytest` now means the **core suite** and nothing else;
experiment-owned tests live with their experiments under
`scripts/experiments/stage-<n>/<experiment_id>/tests/`, mirroring `logs/stages/`
row for row; the core suite is **green** rather than carrying eleven standing
failures; and a static guard refuses a core test that imports a specific
experiment package, loads a named experiment launcher, or reads a concrete
historical run. **43m20s → 3m18s.**

**A merge records work. It is not a release, not a promotion, not a grant and not
a public claim.** `README.md` is unchanged by the whole range. No GPU or paid
resource is authorized by it, and no scientific result moved.

The validation of that integration, and its exact limit, is stated above — it
is not restated here, because the earlier version of this paragraph claimed the
squash "preserves the tree byte for byte, so it stands for `main` without a
second run", which is the sentence the correction above retracts. **The current
validation of the live tree is `test_suites.core` in the snapshot**, which is a
different and later measurement.

**Before `main` carried this, it stood at `4dc579ba`**: the C3, A3 and D1-design
rounds, fast-forwarded on 2026-10-03 in a 597-commit integration that is the
reason P12.2 exists. `git log main` owns the hashes.

**The operational consequence, and it bites immediately.** A squash commit does
not have the branch's commits as ancestors, so `refactor/test-suite-boundary` is
no longer an ancestor of `main` and `main..refactor/test-suite-boundary` still
lists all six. **Continuing on it would re-apply the whole range** — cut a fresh
branch from `main` instead, and keep the old one: P12.2 forbids deleting it, and
it is where this round's commit hashes live.

## The D1 EVIDENCE BLOCKER is CLOSED, and the family is on `main`

**Maintainer decision 2026-10-03, on independent review of the realized six-role
family.** Integrated per AGENTS.md P12.2.

```text
source branch        prep/d-series-batteries   (NOT deleted -- P12.2)
merge base           bc31175f764fda3134a48f20a29834a7edda090c
construction commit  29f99b9abc4c0cabce6066dc8ef306e2fc61b7f6   clean tree
allocation rule v3   f6047343c1c1ad2172f500e979c704c1
family_content_id    1e3445f1b6769169287f6d091e50086e3cf9b66398d1138af8f137b31e74cd58
superseded identity  c773fad0c658da76d6193e876c6a80e60b9a9b4f568f95a0813203080dfc196a
branch tip           named by the squash commit on `main`, not here
```

**The branch must be kept.** `29f99b9a` is the commit the family's construction
provenance names — the manifest records it with `dirty: false` — and a squash
commit is not it.

**What exists.** Six behavioural roles, 950 prompts / 850 scorable each, 5,700
items in `artifacts/stages/stage-1/families/d_series/batteries/d_series_behavioural_v1` (22 MB, gitignored). The
record is `logs/stages/stage-1/families/d_series/analyses/autoinit_d_series_family_manifest.json`, which
carries all 42 output-file digests; `family_content_id` binds those bytes, not
merely which source rows the ids refer to.

**What was verified independently**: the 42 byte-hashes recomputed from disk; a
changed `gold` or `prompt_text` with ids intact detected; the frozen mixture in
every role; identical membership after moving to clean provenance; pairwise
disjointness across six roles; every item against the complete historical
exclusion contract on all four coordinates, including recovery-training,
calibration and state-evaluation source ids; and renderer/scorer parity.

**D1's blocker state, in full:**

```text
EVIDENCE               CLOSED
FUNDING AUTHORIZATION  OPEN / CATEGORICAL   phase_d1 absent from
                                            funds_formal_sessions_of
PER-SESSION ENVELOPE   OPEN / UNRESOLVED    needs the GPU qualification
```

**Closing the evidence blocker authorized nothing.** The short engineering GPU
qualification is **owed, not approved** — it needs an explicit maintainer
authorization. Its scope when granted is narrow: verify the incumbent path still
rebuilds the frozen incumbent artifact on real CUDA; verify the target-aware bsz=3
path under CUDA/bf16; measure state-eval peak memory against the derived budget;
measure representative batched expansion timing; reprice the chain. **Formal D1
does not begin next.**

## The D-series source-prep round, integrated by SQUASH AND MERGE

**Approved on review 2026-10-03 and integrated per AGENTS.md P12.2.** One commit
on `main` collapsing **six**:

```text
source branch : prep/d-series-sources   (NOT deleted -- P12.2)
merge base    : aac482d58206987cd37533f1f57a76f6b413ab6d
branch tip    : named by the squash commit on `main`, not here
```

The tip is left to the squash commit for the reason the previous round
established the hard way: a record that is itself the last commit on the branch
cannot name its own hash, and naming the *then-current* HEAD is how this section
came to cite `909d1c8b` after `ccf1c1c4` landed on top.

**What `main` gains.** The D-series evidence blocker is scientifically closed:
the source decision is made and implemented, and all three short strata clear
their six-role shortfall under a **strengthened** exclusion contract — the
historical chain plus canonical problem-content identity, with the historical
chain itself unmodified so frozen C1/C2/C3 membership stays reproducible.

```text
code           eligible 463   shortfall 321
gsm8k          eligible 5433  shortfall 11    (conservative; see below)
math_verified  eligible 4670  shortfall 830
```

`math_verified` is pinned at `EleutherAI/hendrycks_math` revision
`21a5633873b6a120296cce3e2df9d5550074f4a3`, licence **mit**, **test splits
only**, SHA256 per file. Allocation rule **v2** supersedes v1 `ced017a1`, which
stays recomputable; v2 binds the split-aware ranking identity, three isolation
coordinates, the frozen duplicate review and the source policy.

**NOT materialized, and two things still block construction:** GSM8K's
split-aware renderer does not exist — so its 5,433 is capacity evidence and not
final rendered membership — and the materialization decision has not been taken.

Validation on this tree: D-series 105 passed, D1 43, `tests/docs` 158, both
record regenerators at a fixed point. **No `src/` change in the whole range**, so
no core suite was run and the CUDA-surface ledger is untouched. The only network
use was the authorized MATH fetch.

**Cut a fresh branch from the new `main`** — `prep/d-series-batteries` — to
implement the renderer and build the six roles. Continuing here would re-apply
the range.

## The D1 identity round, integrated into `main` by SQUASH AND MERGE

**Approved on review 2026-10-03 and integrated per AGENTS.md P12.2.** One commit
on `main` collapsing **eight**:

```text
source branch : review/d1-identity-correction   (NOT deleted -- P12.2)
merge base    : 06cab9c8f106ed6f35db4c5cd6bf9d47288da139
branch tip    : ccf1c1c47200a7a3e10a06dc1f31f3e52f3d68c9
squash commit : aac482d58206987cd37533f1f57a76f6b413ab6d   on `main`
squash tree   : bbd19a76243157ba98937edd66a9d1c5b9435f7d   == the tip's tree
commits       : 8
```

**What was validated on which tree, as three separate statements:**

```text
core executable validation : b0ca0fec   core suite 3019 passed / 14 skipped / 0 failed
                                        the last commit that changed executable code
records/docs validation    : ccf1c1c4   tests/docs 158 passed, on a clean tree at that
                                        exact tree hash -- re-verified 2026-10-03
pre-integration state tip  : ccf1c1c4
squash tree                : bbd19a76   == ccf1c1c4's tree, so the integration carries
                                        exactly what both statements describe
```

`909d1c8b` is **not** the tip and never was a tree anything was finally measured
on. This block previously named it as the "measured tree" and then claimed the
tip and the measured tree were the same commit — written while `909d1c8b` was
HEAD, and made stale one commit later by `ccf1c1c4` landing on top of it. **That
is the third time a record on a branch has tried to pin its own branch's tip**;
the first two were caught before merging and this one was not. The lesson is not
"name the tip more carefully": it is that a validated-tree hash written inside a
commit that will be followed by more commits is wrong by construction, and has
to be re-derived at the end or left to the squash commit.

Also corrected: this block said "seven". The range is eight, which the squash
commit itself recorded correctly — so the prose disagreed with the commit message
beside it.

D1 + D-series 86 passed and the CUDA ledger 46 passed during the round; both
record regenerators are at a fixed point. 623 cited commit hashes resolve, zero
unreachable — checked by `converge_before_sweep.py`'s own implementation, which
this branch is what brought to `main`.

**The source branch is NOT deleted.** `review/d1-target-aware` is kept too: it
holds `e93b627c 38c46a32 161215c9`, the replayed round's original commits.

**Cut a fresh branch from the new `main`.** A squash commit does not have this
branch's commits as ancestors, so continuing here re-applies all eight.

### What the round was

**`review/d1-identity-correction`, cut fresh from `06cab9c8`.** The D1 identity
round was **replayed**, not merged: `review/d1-target-aware` is no longer an
ancestor of `main`, so merging it would have re-applied its whole range and
recreated `tests/autoinit/` and the flat `scripts/experiments/phase_d1/` the
refactor removed. The old branch is kept — P12.2 — and its commits
`e93b627c 38c46a32 161215c9` are where the round's own hashes live.

Where the files landed, by §2.8a's question — what would change when this
experiment closes?

```text
tests/initialization/test_scoring_content_identity.py        CORE
tests/initialization/test_target_aware_scoring_end_to_end.py CORE
tests/initialization/test_materialization_identity.py        CORE
scripts/stages/stage-1/phase_d1/tests/test_d1_design.py          D1's
scripts/stages/stage-1/families/d_series/{__init__,battery_family}.py
scripts/stages/stage-1/families/d_series/tests/                     the series'
```

**The battery family's placement was the real judgement.** Flat under
`scripts/experiments/` would have made the boundary guard read it as SHARED
APPLICATION LAYER — the guard derives that from tree position — and let any core
test import one series' arms. It is Stage-1 program material spanning D1, D2 and
D3, so it sits under `stage-1/`, where `experiments/__init__.py`'s existing
`stage-*` path extension already resolves it: no new mechanism, and
`from experiments.phase_d_series import battery_family` is unchanged. Its record
stays in `logs/shared/analyses/`, covered by that directory's existing
declaration as Stage-1 material belonging to no single experiment.

**Two defects the reconciliation itself found.** The reachability gate P12.2
names was blind to `git_commit` — the field AGENTS.md §3.6 names for an
experiment log, used by 20 records — found by comparing a hand sweep's 622
hashes against the tool's 606; now 623, zero unreachable. And
`phase_b_result` was reclaimed a second time on the claim that nothing reads it,
when eight assertions in a continuation_b test do; one grep had the wrong
subscript spelling and the other was truncated by `| head`. Restored, and
because those readers are an *experiment* test the core suite could not have
caught it, so `test_every_snapshot_key_a_test_reads_still_exists` now scans both
trees.

**Nothing scientific moved.** No GPU, no pod, no provider resource, `$0`, no
grant or authorization change, no frozen evidence rewritten, and D1 remains
blocked on the same three blockers.

## D1 — target-aware search. DESIGNED, NOT AUTHORIZED, BLOCKED.

**The A3 precondition is MET.** The A3 closeout refused to let A-bsz3 enter
D1/D2/D3 until the repository bound the numerical execution fingerprint to
materialization/resume identity: `compute_state_id` binds neither the
`ExecutionConfig` nor the artifact digest, so `53e30566c5f7` and `7dd2f6f6980b`
— two different artifacts from one path, one `result_spec_hash` — would have
collided on one resumable, deduplicable state id.
`aadistill.initialization.specs.materialization` adds a second coordinate
rather than forking the hypothesis:

```text
semantic_state_id                 scientific/path identity, still blind to execution
numerical_execution_fingerprint   batch size, packing, device class, dtypes
materialization_id                semantic + fingerprint -- what resume may key on
artifact_digest                   the bytes, observed and bound once
```

Resume, deduplication, the statistics-cache key and the operator/measurer policy
check all key on the right one, and every refusal is mutation-tested. No fake
operator identity was created: the registry is asserted clean of ids naming a
batch size.

**OWNERSHIP, not only checking — the 2026-10-03 correction round.** Detecting a
mismatch is not owning a destination, and four gaps were closed:

* **Checkpoint paths are materialization-keyed.** `_materialize_and_measure`
  wrote `workdir/states/<state_id>`, so two materializations of one path owned
  one directory. `BeamSearch.checkpoint_dir()` is now the single owner of
  `states/<semantic_state_id>/<materialization_id>/`.
* **Resume finds ITS materialization**, via `latest_by_materialization_id()`
  beside an unchanged `latest_by_state_id()` — the semantic view collapses
  materializations and cannot find an earlier matching one once another
  protocol has written newer records. The frozen C2 canonical-record rule reads
  the semantic view, so it was left alone rather than migrated.
* **Parent lineage is bound:**
  `materialization_id = H(semantic_state_id, fingerprint, parent_materialization_id)`,
  because a child's bytes depend on the parent bytes actually consumed. The root
  derives its identity from the pinned teacher revision, not from an experiment
  special case. All three terms were shown to move the id independently.
* **The scoring MASK is bound to scientific identity.** A mixture's
  `content_sha256` hashes item ids and token ids only, so two assets could share
  every hash in the operator path and carry different supervised masks — a
  scientific identity collision. `scoring/content.py` binds item id, token
  content, the aggregation labels and **the position metadata the policy
  declares it reads**, asked of the policy rather than named here, so a D2/D3
  policy reading `final_answer` binds the right thing with no edit. The word
  `assistant` appears nowhere in it.

**One measurement identity replaced a growing list of comparisons.**
`scoring/protocol_identity.py` combines the suite's **structural** identity,
the suite's **content** identity, the scoring content, the policy, the
reduction semantics (chunk, reference strategy, aggregation rule) and the
execution fingerprint into one `measurement_protocol_id`, which `StateEvaluator`
stamps into every evaluation; `_restore` asks one question instead of the two it
had and the three it would have grown. A record predating the identity is judged
by its own historical fields and is **never** reinterpreted — its id is not
reconstructed, because that would mean asserting a reduction nobody recorded.

**And the suite's content is bound THERE, not in `suite_hash` — the first
version of this repair got that wrong.** `load_state_eval.py` was constructing
its suite without the manifest's `content_sha256`, so the obvious fix was to
pass it in. That moved `suite_hash` for an unchanged asset, from `6421fa4c…` to
`a39df3c0…`, and `suite_hash` is the **structural** identity by this project's
own design: `autoinit_phase_a_driver` pins it as "the STRUCTURAL suite hash —
suite_id/version/domains/subtypes/critical_tags" with
`STATE_EVAL_CONTENT_SHA256` pinned beside it as a separate field, **45
committed records bind the structural value**, and the C2 baseline driver
refuses a measurement whose staged suite hash differs from the one its frozen
candidates were measured under — which is exactly what it did, in five tests.
The repair now: the loader still **requires** the manifest to carry a content
hash, so a caller cannot bind `None`, and `StateEvaluator` takes it as
`suite_content_sha256` and binds it in the new protocol id, which pins nothing
historical. An unbound content identity is recorded as the literal `unbound`
rather than refused, so the omission stays visible.

**And it is `unbound` in production today, which is the one piece of wiring
this round deliberately did not do.** `load_state_eval.load()` returns the
manifest, so every caller already holds the content hash; passing it is one
keyword argument. The caller that would pass it is `phase_a_search.py`, which
four declared source sets name by digest — three of them belonging to closed
experiments — so editing it to improve a metadata field would spend frozen-set
drift on nothing. **D1's driver is the first production caller that must pass
`suite_content_sha256`**, and until one does, every stamped protocol id records
`unbound` for the suite content: honest, visible, and not yet the full
binding.

**The scoring policy is generic and hash-bound.** One
`ScoringPositionPolicy`, consumed by all four operators, by the global state
evaluator and therefore by the beam — a candidate selected on supervised
positions cannot be pruned on all of them, and a search whose operators and
measurer disagree is refused with a named error.
`positions.supervised_target_v1` reads each frozen mixture's **own**
`assistant` tag rather than re-deriving a chat-template rule, and admits
`74.9%` of `calib.domain_balanced@v1`'s prediction positions, `78.4%` of
`calib.reasoning_heavy@v2`'s and `73.0%` of `state_eval_v1`'s. Untemplated
raw-LM items keep every prediction position, so D1's **data** is identical to
the incumbent search's.

**The incumbent policy is numerically inert, and that was measured rather than
argued.** A four-operator toy chain rebuilt against this branch's merge base
produces the same artifact digest, the same kept layers, the same kept neurons
and the same kept heads. The treatment moves all four.

**Batched execution is global from D1 onward**, at `batch_size=3` /
`length_sorted_v1`: DEPTH, FFN, RESIDUAL_WIDTH, ATTENTION, the calibration
statistics, the causal scoring, the global state evaluation and the beam
candidate evaluation. A maintainer **uniformity** decision, not a performance
claim — A3 measured it 8-10% *slower* on the ATTENTION scorer. The value is
configuration, never a core constant. Every reduction obeys
`score = sum_t(w_t·v_t)/sum_t(w_t)` with `w_t = 0` at padding.

**The behavioural design is a judgement, with the arithmetic beside it rather
than behind it.** Top-K **2**, **2** screening seeds, **3** confirmation seeds
on a fresh disjoint battery — retained as a pragmatic balance of behavioural
breadth, two-seed screening stability (C2's specific weakness was a single-draw
ordering), fresh independent confirmation and cost. **Not** a demonstrated
optimum.

The 2026-10-03 review corrected the argument that first justified those
numbers. The max-of-K inflation is the winner's curse **on the screening
estimate**; a confirmation rung on genuinely fresh disjoint prompts and fresh
seeds is unbiased under the global null however inflated the screening number
was. So `screening bias < SESOI` is **not** a validity condition, and nothing
admits or rejects a design by that comparison — the filter that did was
removed, together with the test that had encoded it. What governs detection is
`P(a good candidate is in the Top-K) x P(advance | in Top-K)`: the second is
`0.7808` at the point estimate but `0.549`–`0.932` across the per-seed spread's
own 95% interval, because that spread comes from **three** A3 deltas; the first
is **UNKNOWN**, and C2's negative result argues against assuming it is near 1.
Owner:
[`selection_noise.py`](../../scripts/stages/stage-1/phase_d1/selection_noise.py),
whose quadrature is self-checked against two closed forms and whose
`CLAIM_BOUNDARY` travels into the design record. No C2 figure is re-analysed.

**The search stage:** 384 reachable leaves (24 orderings × 16 calibration
assignments), 92 expansions at the standing beam width 6 / warmup 1, planning
ceiling `$31.1577`. The per-expansion minutes come from unbatched telemetry and
D1 runs batched — in an **unmeasured direction**, since A3 measured the
ATTENTION scorer 8–10% slower at batch 3 while causal-KL's length-sorted
packing won `1.1884x`. The earlier claim that batching "can only reduce the
time per expansion" was removed; A3 refutes it.

**One engineering gap is identified and deferred to D2 on purpose.** The
activation collectors implement only the binary form of a position policy —
their divisor is an `int64` token count. D2's continuous `c_ref(t)` needs a
weighted denominator in `StatsSpec` and three divisor call sites.
`require_binary_token_weights` refuses by name rather than rounding a confidence
weight to a mask.

## The D-series behavioural battery family. BUILT AND BOUND TO ITS BYTES.

> This heading read `DESIGNED, NOT MATERIALIZED` while the section above it said
> the family was built and on `main`, which is the worse of the two failures: a
> reader who scrolled here would have concluded the 22 MB of evaluation data did
> not exist. Six batteries exist, `family_content_id`
> `1e3445f1b6769169287f6d091e50086e3cf9b66398d1138af8f137b31e74cd58` binds their
> 42 output files, and the allocation rule is
> `f6047343c1c1ad2172f500e979c704c1`. The producer derives this now — see
> [`battery_family.py`](../../scripts/stages/stage-1/families/d_series/battery_family.py)'s
> `_realization()` — so building or removing the family moves the record without
> an edit. The description below of the ROLES and the RULE is unchanged and still
> accurate.

**Six roles, one rule, frozen before any D1 outcome exists.** `d1_screening`,
`d1_confirmation`, `d2_screening`, `d2_confirmation`, `d3_screening`,
`d3_confirmation` — each disjoint from the others and from every historical role
by stable id **and** normalized prompt content. Owner:
[`battery_family.py`](../../scripts/stages/stage-1/families/d_series/battery_family.py);
record:
[`autoinit_d_series_battery_family.json`](../stages/stage-1/families/d_series/analyses/autoinit_d_series_battery_family.json).

It adds **no selection code**: `battery_render.rank_take` already orders a pool
by `SHA256(base_digest : rank_domain : stratum : stable_id)`, which is how
`c2_screening_v1` was drawn beside `c1_confirmation_v1`. Distinct rank domains
give *independent* samples, not disjoint ones, so disjointness comes from a
fixed build order in which each role excludes every role before it. There is no
seed and no date in the rule — nothing an agent could choose after seeing a
result. `allocation_rule_id` `ced017a1f3f155ba5aaf383e61156c12` is computable
with no pool and no source decision, which is what makes "frozen prospectively"
checkable; `family_content_id` is **null**, because binding source pins and
realized items today would be invented provenance.

**It is a NEW behavioural distribution and says so.** Stratum names, domains and
counts are inherited unchanged from the C1 mixture (imported, never restated),
so the balance and the 950/850 denominators hold. The population changes, so
`d_series_behavioural_v1` is **not** the `c1_confirmation` distribution: B's
historical C1 number is not imported, and C0's SESOI is carried forward as a
**recorded assumption** about this population. That is sound because every
D-series comparison re-measures challenger and incoming incumbent together, on
the same fresh battery, under one protocol — no D-series decision reads a
historical score.

**What the derivation found.** Six roles need `6x` the mixture at once, and at
that scale **three** strata are short rather than one:

```text
stratum         per role    x6   eligible   short   roles fundable
math_verified        150   900         70     830                0
code                 100   600        279     321                2
gsm8k                150   900        889      11                5
knowledge/multihop/rag/tool                      0             36+
```

`gsm8k` and `code` are answerable from files of repositories **already pinned at
frozen revisions**; MBPP's remaining splits may not cover 321, and if they do
not, a second code source or a smaller behaviour-only code component is a
maintainer decision — the second moves the `usable_rollout_rate` denominator.
`math_verified` needs the full Hendrycks MATH release: a new dataset, so
licence, revision, digests, renderer parity and contamination all have to be
recorded first. **Nothing was fetched and no source is pinned.**

## A3 IS TERMINAL. A-bsz3 IS A DISTINCT NUMERICAL MATERIALIZATION PROTOCOL.

**Finished 2026-10-03 on `a3_attempt38`.** One chain — initialization →
recovery training → evaluation → aggregation → closeout — answered the
practical question once. Owner:
[`a3_closeout.md`](../stages/stage-1/phase_a3/analyses/a3_closeout.md), every
figure derived by `scripts/stages/stage-1/phase_a3/aggregate_a3.py` into
[`a3_comparison.json`](../stages/stage-1/phase_a3/analyses/a3_comparison.json)
(`75f2641041a66882…`), computed **off pod at `$0`**.

```text
A_bsz1   53e30566c5f7   == the frozen C3 incumbent, rebuilt on fresh hardware
A_bsz3   7dd2f6f6980b   DIFFERENT
         -> DISTINCT_NUMERICAL_MATERIALIZATION_PROTOCOL
result_spec_hash         IDENTICAL
```

**The registered prediction held.** `attn_out` reduces shape-dependently on an
L40S and only `bsz=1` unpadded is exactly reproducible, so the digest was
predicted *before* the GPU ran not to match. Each protocol reproduces its
**own** digest across four interleaved rounds, so this is determinism, not
noise. One kept-head slot of 448 differs — layer 7, head 13 vs 12, margin
`0.00047`, a near-tie. Rank correlation `0.9999997`, max score drift `0.0034`,
peak VRAM `3.1737 GiB`. The masking invariant holds and the `$0` position
prediction matched observation exactly: 67 forwards / 0 padded for bsz1, 23
forwards / 2,398 padded for bsz3.

**bsz=3 is SLOWER, on every pod that measured it.** Scorer means, 3 timed
rounds each with the warm-up excluded: `2.8073 / 3.0807` on attempt34 (9.7%),
`2.8548 / 3.0892` on attempt35 (8.2%), `2.7868 / 3.0647` on attempt36 (10.0%)
— **mean 9.3%, and the sign never flips**. Peak VRAM `2.4480 → 3.1737 GiB`
(+29.6%), identical on all three. It is also a modest slowdown in a small part
of the work: the whole ATTENTION suffix differs by `0.4%`, inside each arm's
own round-to-round spread.

**No runtime threshold was inherited** — the `1.25x` bar belongs to the
causal-KL packing pilot, which is a different workload. Fitting
`T = N·F + P·c` to each operator's two batch points explains the sign:
causal-KL pays `+12.91 ms` per invocation across `60,099` forwards and has
something to amortize; activation-importance fits a physically impossible
`−3.45 / −2.57 / −3.56 ms` across **67** forwards and has nothing. The
per-position term meanwhile clusters at `50.57–50.78 µs` across the three
fits — the real term is stable and the fixed term is the model being wrong.
Two batch points per session is an exactly-determined fit, so `F` and `c` are
not independently identified; drawing the curve needs a third batch size, not
a third session.

**No detectable correctness effect.** Paired over the three frozen C3 seeds,
`n_scorable = 850` each, controls **reused from attempt75 and not retrained**:

| seed | Δ correct | McNemar b/d | Δ usable |
| --- | --- | --- | --- |
| 217230555 | **+0.012941** | 29 / 18 | +0.0811 |
| 1151307191 | **−0.011765** | 16 / 26 | −0.0094 |
| 2045359208 | **+0.007059** | 29 / 23 | +0.0674 |

Pooled correctness delta `+0.002745`, descriptive 95% CI
`[−0.006275, +0.012157]`, one-sided LCB `−0.005098`, pooled usable delta
`+0.046367`, no guardrail fired. Mixed signs with a pooled delta an order of
magnitude below the `±0.022353` seed-level spread C3 measured is the signature
of no effect — which one near-tie slot flip is what would predict.

**The usable-rollout axis moved more, and it is the axis the session caveat
bites hardest.** Every component is reported in the comparison artifact rather
than averaged. The three *treatment* non-empty rates cluster at
`0.8526 / 0.7726 / 0.8463` while the *controls* spread
`0.7863 / 0.8116 / 0.6821`, and the largest positive delta is the one whose
control is the outlier — more consistent with between-session variation than
with a batching-protocol effect, and A3 cannot separate the two. No sample hit
the context limit on either side.

**Three things this evidence may NOT be used to claim.** It is **not** a
non-inferiority result: three seeds support no population claim, the interval
is descriptive (prompt-level, seeds as fixed blocks), the SESOI `0.01` is
reported as the *scale* of a material loss and decided nothing, and the
withdrawn `−0.030` is the measured seed-level noise band, never an equivalence
margin. **Session is an unquantified alternative explanation** — treatment and
control were measured on different physical hardware, bounded only in part by
A-bsz1 rebuilding `53e30566c5f7` there. And **A-bsz3 may not enter D1/D2/D3**
until the byte-identity gap below is bound.

**Adoption: nothing to adopt.** The protocol is slower, builds a different
artifact, and shows no correctness effect. It is not rejected on quality
grounds; it simply is not an optimization on this operator. The cheap test for
a future operator is the intercept of per-invocation time against sequence
length at batch 1.

**The probes were restored, not retrained.** `a3_attempt35` trained all three
treatment probes and was then refused by the protocol admission; AGENTS.md
P8.4 state 2 says a trained, durable, unscored checkpoint is resumed at
scoring. `a3_attempt38` ran the ladder `B, C, F(restore), G, H` and cited D and
E from the preserving attempt. The three probes stay durable at
`a3_preserved_probes/a3_attempt35/` with per-file digests, now P8.4 **state 1**
— archival evidence, not an execution dependency, eligible for the standing
retirement policy once no declared consumer reads the bytes. The comparison
consumed per-sample rows and scored records, never weights.

**Cost: `$13.4600` across 34 pods**, every one provider-confirmed deleted.
Terminal run 78.9 min, `$1.43`, clean `DRIVER_EXITED:0`. Four limits after
execution: formal `$7.2431` of `$76.6523` · GPU engineering `$1.9395` of
`$10.0000` · package `$9.1826` of `$86.6523` · project `$23.8977` of
`$410.0000`. Owner: [`budget.md`](../budget.md).

## The 21 paid rediscoveries of one missing dictionary entry

**The maintainer's round-4 judgement, and the repair it required.** A3's
launcher did not put `SESSION_FROZEN_EXPECT` in the pod environment, the shared
setup script requires it with `${VAR:?}`, and the session therefore died during
setup — **21 times, for `$2.7400`**, each time on a freshly created provider
resource. The failure was fully deterministic and knowable at `$0`. The
maintainer accepted the root-cause fix and the direct contract regression and
**forbade** building a canary or rehearsal subsystem for it.

**Two mechanisms exist now, and both are small.**
`tests/integration/test_setup_env_requirements.py` parses the shell's own `${VAR:?}`
requirements and asserts every session launcher supplies them — the contract,
checked from the side that breaks.
[`failure_signature.py`](../../src/aadistill/infrastructure/failure_signature.py)
normalizes a failure to `CLASS:token` and `same_failure_gate` refuses a paid
retry of an identical deterministic signature **without a corrective change**.
Transients — provider capacity, cold host, unreachable — return `None` by
design, so the existing backoff and reacquisition policy still applies to them
untouched.

**And one host question moved before the money.** `a3_attempt35` trained three
probes across a `$4.46` session and was then refused, because the host NVIDIA
driver *branch* had moved `580 → 595` — which `generation_compat@v2` calls a
real runtime event
rather than provenance. The property is knowable one ssh round trip after the
pod answers, so `SessionSpec.host_admission` now asks it between the confirmed
image identity and setup, and a refusal is **redrawable** exactly like a cold
host. Default `None`, so no prior session changes behaviour.

## The A3 chain — what it was, and what each gate caught

**Every failure in A3 was found by a gate rather than by reading**, and each
one produced a durable repair plus a `$0` regression. The ones worth carrying
forward:

* **The aggregation never ran on the meter.** attempt75 trained, preserved and
  scored nine probes over 919 min and `$16.71`, then lost its decision artifact
  to a crash in on-pod stage I. A3's driver **ends at preservation** and the
  ladder has no stage I. That removes the failure class instead of guarding it.
* **Three wrong historical comparability sides, in sequence** — A3's own
  attestation under v1, then the controls' *train* runtime, then the
  aggregator demanding exact fingerprint equality. All replaced by v2 against
  the controls' **engine probe**, verified from each pod's own admission
  record (`comparable is true`, the v2 rule id, `identities_equal`,
  `driver_branch_equal`). Four runtimes live in this repo and picking the
  wrong one looks like a science failure.
* **The wrong ATTENTION calibration profile** (`reasoning_heavy@v2` where the
  frozen arm says `domain_balanced@v1`). Derived from the frozen arm now; the
  frozen design document came out byte-identical, which is what proves it was
  an engineering repair and not a science change.
* **The pod's blocking test gate was undeclared**, so the shared setup would
  have run the whole repository suite on a billing L40S and exited non-zero on
  the documented development-only failures. It is `tests/a3_preflight` by
  derived complement now.
* **The disk floor was estimated at 18.61 GiB and measured 50.3 GiB** — the
  third disk exhaustion in this programme. Container disk is provisioned from
  the measured floor with a `1.5×` margin: 110 GB.
* **A driver writing markers to a path its launcher does not poll** made every
  marker invisible on attempt75, `ALL_DONE` included. The status path is named
  once.

**The production-path rehearsal is the part attempt75 never had.** It drives
the **real** `A3Driver.run` with only hardware-bound calls faked, emitting the
real filesystem layout, and it found a pod-fatal defect before a pod existed:
stage H handed `C1ProbeRecord` empty `counts` and `rates`, which that type
refuses by construction — three trainings and three evaluations into a paid
session. The resume ladder got the same treatment, and a `$0` admission dry run
proved the host rule satisfiable before anything was created.

**The comparison is tested on a replica of a finished run.** An identical field
reports exactly `0.0` with zero discordant McNemar pairs; a planted `+17/850`
improvement comes back at `+0.02` with the right sign; four integrity refusals
fire (generation fingerprint, scoring contract, battery, wrong estimand). The
bootstrap moves with its seed — the C3 defect where every record asserted
`654678655` while the resampler used C1's `816109261`.

## The D-series directive is recorded and NOT started

**Received 2026-10-01.** D1 (target-aware search), D2 (target-aware +
reference-confidence weighting) and D3 (target-aware + KL + pure student
confidence) are **global** scoring/search experiments — not attention-only —
applied consistently to DEPTH, FFN, RESIDUAL_WIDTH, ATTENTION, every other
calibration-consuming structural operator, global state evaluation and beam
ranking/pruning. Operator set, beam width, beam schedule, target geometry,
calibration data and search breadth stay identical across the three; the
scoring semantics are the variable. A search-stage metric does not name the
winner: the best candidates from each, plus the incumbent anchor, enter ONE
common behavioural-selection design.

Then **Stage-0 teacher-native v2**, with data scale as a first-class variable
on a deterministic *nested* ladder of ~60k → ~240k → ~960k → ~3.84M target
positions.

**Order, and it is the maintainer's:** A3 is done; **do not start the FFN
experiment and do not start D1/D2/D3.** When the maintainer resumes the
programme the recorded sequence is FFN, then freeze the current-best
implementation for every structural kind, then design and price D1/D2/D3 and
push the protocol for independent review *before* any paid execution. Owner:
[`phase_c_roadmap.md`](../stages/stage-1/phase_c1/plans/phase_c_roadmap.md).

## A-bsz3 — what the implementation is

**A-bsz3 is canonical A under B3's batching protocol.** Same operator
(`attention.activation_importance_v1`), same composition, same scientific
identities, same frozen shared parent — executed at
`calibration_forward_batch_size = 3` and
`calibration_batch_packing = length_sorted_v1`. It is **not** a new operator,
imports nothing from causal-KL, and has **no implementation id of its own**:
both knobs are `ExecutionConfig` fields and neither enters a hash, so A-bsz1
and A-bsz3 are **the same scientific state**. That is the point — giving the
knob an impl id would have answered the equivalence question by definition.

**The shared parent is untouched.** `micro_batch_size: 1` on the prefix stays
pinned; the comparison drives `materialize_fixed_path_suffix`, which starts
from the already-verified parent and applies the override to the ATTENTION tail
alone.

**The old negative result did not transfer, which is why this was measured.**
`bsz=4` at `0.946×` for the statistics collector was measured at
*original-order* packing, costing **36.73%** padding; length-sorting at bsz3
costs **4.01%**. Neither did causal-KL's `1.1884×`. A3 measured the right
thing and the answer was still no.

**The operator emits the evidence the comparison reads, and none of it is
identity.** `OperatorStep.identity()` does not look at `trace`, and the
artifact digest comes from the written bytes. Per-head score vectors, the
forward / executed / valid / padded counters **counted by the loop as it ran**,
and a CUDA-synchronized `scorer_seconds` around the statistics pass alone. The
counters matter because `padding_profile` already predicts the same three from
item lengths — a trace that restated that prediction could never contradict it,
and these can. The loop's `valid_positions` and the collector's independent
`calibration_tokens` give a masking invariant a consumer checks rather than
trusts.

## Scientific identity is not materialization identity

**The branch below that fired is the second one.** A-bsz3's digest differs, so
it is a **distinct numerical materialization protocol**, and the obligation is
now live rather than hypothetical: **A-bsz3 may not enter D1/D2/D3 execution**
until the repository binds the numerical execution fingerprint to
materialization/resume identity. It did not stop A3 — the differing digest was
recorded as a finding and the chain continued to a behavioural result — and no
materialization-identity framework was built during the experiment, which is
why this remains an open precondition and not a completed one.

**The gap is stated and tested.** `compute_state_id` binds the root
teacher, the target spec, each step's implementation id and signature, the
calibration profile hash, the operator config hash and the seed. It binds
**neither the `ExecutionConfig` nor the artifact digest** — correctly, because
otherwise two runs of the same science at different batch sizes would be
different *scientific* states, a resume would not find its own journal, and
whether A-bsz1 and A-bsz3 agree would be settled by definition instead of
measured.

But a semantic id cannot own bytes, and today it is the only id the beam has.
So:

* **digests identical** → A-bsz3 would be a **transparent execution
  optimization**, keeping one scientific *and* one materialization identity,
  with adoption turning on runtime alone. **This branch did not fire.**
* **digests differ** ← **MEASURED.** A-bsz3 is a **distinct numerical
  materialization protocol**, and **A-bsz3 may not enter D1/D2/D3 execution**
  until the repository binds the numerical execution fingerprint to
  materialization/resume identity. Two artifacts that differ in bytes must
  never share a resumable, deduplicable state id. A3's behavioural result
  passed and does **not** clear this — it is an engineering correctness
  property, not a behavioural one.

**A second implementation id is forbidden as the fix.**
`attention.activation_importance_bsz3` would fork the *scientific* identity to
repair a *materialization* problem, and would answer the equivalence question
by definition — the exact error this study exists to avoid.

**The hazard is where the resume reads.** `BeamSearch._restore` looks a state
up by `state_id`, then re-identifies the checkpoint on disk and refuses if the
bytes disagree with the record. That catches a stale or tampered checkpoint; it
cannot catch a record that is internally consistent and was written by a
different numerical protocol. The guard that *does* hold is now locked by
`test_resume_refuses_a_record_from_a_different_numerical_protocol`, which
appends such a record to the real journal — same state id, another protocol's
digest — and requires the refusal. It was mutation-checked: disabling the
digest comparison in `_restore` turns it red.

**The `−0.030` seed-1 stop is an engineering catastrophic-regression stop.** It
is **not** an equivalence margin and must never be reported as one: clearing it
means the protocol is not visibly broken at one seed, and bounds nothing.

**FORMAL C3 MEASURED ALL NINE PROBES AND THEN FAILED TO AGGREGATE THEM.**
`attempt75`, secure L40S at `$1.09/h`, **`$16.7083`** of a `$22.1452` derived
ceiling. Both frozen digest gates passed. All three arms rebuilt to the exact
identities attempt66 recorded. **9 of 9 trained, 9 of 9 preserved, 9 of 9
scored**, zero argparse errors. Then stage I raised before writing the decision:

```text
C1ResultsError: autoinit.v1.phase_c3.A_incumbent.217230555:
                unknown arm 'A_incumbent';
                this record allows ['incumbent', 'treatment']
```

**The measurement is complete and durable; the on-pod decision artifact is
not.** 235 files across 19 classes came home — nine per-sample row files, nine
scored aggregates, nine generation-admission records, 63 generation files —
and live at `/home/ecs-user/aad-artifacts/phase_c3/attempt75`. Owner:
[`attempt75/closeout/outcome.json`](../stages/stage-1/phase_c3/runs/attempt75/closeout/outcome.json).

**The field is protocol-uniform, which is the property C2's was not.** One
generation fingerprint `c318d1c62197…` across all nine, one scoring contract,
one battery, `comparable=true` on every admission record.

## C3 IS COMPLETE. THE VERDICT IS `NO_GO`.

**Authorized by the maintainer decision of 2026-10-01**, which accepted that
attempt75 completed the measurement the preregistered design needs and that
stage I is deterministic post-measurement analysis whose failure justifies no
retraining. The aggregation ran **off pod, at `$0`**, from attempt75's
immutable evidence alone.

```text
Delta_primary   -0.001961      B_causal_b1 - A_incumbent
LCB one-sided   -0.009412
UCB one-sided   +0.005490
SESOI           +0.010         -> UCB < SESOI, so NO-GO
```

**Nothing failed to produce this verdict.** No behavioural veto fired, and seed
robustness *passed* 2 of 3. The result rests on the effect being bounded below
the smallest effect worth having — an informative NO_GO, not an unresolved one.

* **B remains the incumbent.** causal-KL does not promote on the primary C3
  operator-isolation claim.
* **C4 remains NOT AUTHORIZED and must not start.**
* The B1-vs-B3 protocol choice stays a post-C3 maintainer decision.

**Both secondary contrasts and the usable-rollout result are reported
completely, and do not redefine the primary verdict.** `Delta_batch`
(B3 − B1) `+0.001961`; `Delta_practical` (B3 − incumbent) `+0.000000`. On the
secondary axis causal-KL was **better**: pooled usable-rollout delta
`+0.025263`. It produced more usable rollouts, just not more correct answers.

**It is reproducible from the committed record.** Byte-identical across two
runs except the commit field, which necessarily moves when the artifact is
committed. The artifact binds all 27 consumed input files by `sha256`, the
preregistration hash `ac44662c…`, the isolation plan hash, and the
implementation's commit and module hashes — and it refuses to run on a dirty
tree, because a commit recorded beside uncommitted edits names bytes that did
not execute. Owner:
[`attempt75_stage_i/c3_decision.json`](../stages/stage-1/phase_c3/analyses/attempt75_stage_i/c3_decision.json),
produced by `scripts/stages/stage-1/phase_c3/aggregate_c3_stage_i.py`.

**attempt75's stage-I failure remains historical fact** and is not rewritten as
though the live session had reached stage I successfully.

## The `$0.9492` formal overspend — HISTORICAL, against the old `$55.00`

**It is a fact about attempt75, not the current balance.** The 2026-10-01
amendment raised the formal allowance to `$65.6523`, so the live remaining is
`$9.7031` — read the summary table, not this heading. What follows is why
attempt75 was issued against a book it exceeded, and it is **not** rewritten
into compliance: the authorization-gate defect, the seven earlier sessions that
also spend the allowance, and the `$55.9492` already spent all stand exactly as
recorded. A forward-looking raise is not retroactive permission.

**`derive_budget` attributed the formal allowance to one hardcoded
experiment**, `FORMAL_EXPERIMENT = "phase_c1"`, so every formal C3 session
reached the project cumulative and spent nothing from the `$55.00` allowance
the 2026-09-28 amendment funds it from — the same amendment that makes
*remaining formal allowance ≥ derived session ceiling* a C3 issuance condition.
A session that must pass a formal-allowance gate is a session that spends it.

Repaired: the funding scope is package **configuration** now, and a run stating
its own `package_id` is attributed by that instead. The exact derivation is
worse than the estimate that prompted the repair, because **seven earlier C3
formal sessions also spend the allowance** — every one created a provider
resource under a formal launcher invocation, which the package's own
`attempt_counting` rule makes a formal session:

```text
phase_c1   $22.6176
phase_c3   $33.3316   = $2.9533 pre-science + $13.6700 attempt66 + $16.7083 attempt75
           --------
total      $55.9492   of $55.0000   ->   OVER by $0.9492
```

**One stated ground for accepting attempt75 does not hold.** The 2026-10-01
decision accepted it partly because *"total actual formal spend remains below
`$55.00`"*; under the exact derivation it does not. The project cap is still
respected — `$383.3623` of `$400.0000`.

**The authorization-gate defect is larger than estimated, and it is
attempt75's alone.** Reconstructed chronologically by
`scripts/maintenance/consolidation/audit_formal_allowance.py`:

| session | formal remaining before | derived ceiling | gate |
| --- | --- | --- | --- |
| attempt66 | `$29.4291` | `$22.1452` | **would have PASSED** |
| attempt67–74 | `$15.7591` | `$22.1452` | would have been refused — all `$0` |
| **attempt75** | **`$15.7591`** | **`$22.1452`** | **refused, short `$6.3861`** |

attempt66 was correctly authorized. attempt75 should not have been issued. The
defect affected the risk ceiling and the accounting gate, not arms, seeds,
training, evaluation, scoring or the estimand — which is the ground on which
the maintainer accepted its evidence retrospectively. That acceptance is **not
a budget increase and not permission to spend further.** Owner:
[`formal_allowance_audit.json`](../stages/stage-1/phase_c3/analyses/formal_allowance_audit.json).

**No further C3 session is issuable, on either book.** `formal_pricing.assess`
returns `FUNDABLE=False` on both approved devices and now fails **two**
conditions rather than one — project cap short `$5.5075` (L40S) / `$0.1046`
(L40), and formal allowance short `$23.0944` / `$17.6915`.

**Four chains were consumed at `$0` before it.** attempts **71–74** each passed
every pre-provider gate — including the new `durable_capacity_gate` — and were
then refused at the create call with *"no longer any instances available"*.
That is the ordinary behaviour of `Low` stock on this account, already seen at
attempts 67–69. Each is a consumed one-use chain under P12.1, not a retried
experiment: no provider resource existed and nothing billed.

**Three more defects were found, and the third IS scientific.**

**0. The bootstrap seed was C1's.** `stratified_cluster_bootstrap` defaults to
`isolation.bootstrap_seed()`, domain-separated as `phase-c1:bootstrap` =
**816109261**. C3's preregistration declares **654678655** under
`phase-c3:bootstrap`, the authorization certifies that figure and the session
contract reports it — and nothing passed it to the resampler. So every C3
record asserted a seed the computation did not use. It moves the *interval*,
not the point estimate, and a verdict reads the LCB, so it is a scientific
defect rather than a cosmetic one. Repaired: the driver now passes
`CS.bootstrap_seed()` explicitly. **On this data it changed nothing** — the
replay reports both seeds side by side and the LCB and the verdict are
identical, which is a measured fact rather than an assumption.

**Two operational defects. Neither is scientific.**

**1. The driver's markers went to a file the launcher does not read.** The C3
driver writes `mark()` to `/workspace/autoinit_c3.status`; the C3 launcher
declares `status_path = /workspace/autoinit_c1.status` and polls it with
`tail -1`. So **every** driver marker — `STAGE_PASSED:D`, `STAGE_START:G`,
and `ALL_DONE` itself — was invisible to the launcher, which saw only the
setup script's markers and stopped at `SETUP_DONE`. This is not new: it is why
attempt66's session record says `terminal = DRIVER_EXITED:40` rather than
naming a marker, and it is the same defect the C2 replay driver hit on its
attempt 9 — *"the label is wrong; the result is not"*.

Two consequences, one harmless and one not:

* **harmless** — a successful run would be classified by exit code, so
  `collect_and_teardown` would use the FAILED artifact spec. The two C3 specs
  carry **identical patterns** and differ only in `min_matches`/`required`, so
  everything still comes home; what is lost is the completeness *assertion*,
  not the evidence.
* **not harmless** — `c3_acquire.sh` decides whether to launch ANOTHER paid
  attempt by grepping the launcher log for `ALL_DONE` or `STAGE_START:G`. With
  the markers invisible, a completed formal run reads as *"no measurement
  began"* and the loop builds the next chain and launches a **second formal
  attempt**. That is a scientific and budget violation, not a labelling one.

Repaired mid-run, at the supervision channel and nowhere near the science: a
detached `tail -F /workspace/autoinit_c3.status >> /workspace/autoinit_c1.status`
on the pod. The launcher resumed echoing markers immediately
(`MARKER:STAGE_START:F` at `$1.44`). **The source fix — one status path, named
once — is owed after this run, because editing the tree a live session is
bound to is not a repair.**

**2. The `$0` capacity watch does not back off.** `c3_acquire.sh` sleeps only
when the approved tier is *dry*, and `Low` stock that never converts reads as
usable. The loop rebuilt a chain roughly every 66 seconds and would have spent
all forty of its rounds in about 44 minutes rather than pacing them over hours.
attempt75 acquired on round 5, so it cost nothing this time. A backoff after a
capacity refusal is owed before the next acquisition run.

**attempt66 stands closed with no result, and ONE FRESH FORMAL C3 ATTEMPT IS
AUTHORIZED.** attempt66 trained all **nine** formal probes on L40S over 12.5
hours for `$13.67` and passed **both** frozen digest gates. Then two things
happened: stage H exited 2 on a scorer CLI argument, and every one of the nine
2.22 GiB checkpoints was refused by Hugging Face for private-storage quota. So
there is a trained nine-probe matrix with **zero** evaluations and **zero**
surviving weights, and **no C3 verdict**. It is not resumed, not pooled and not
reinterpreted as a partial measurement. See
[C3 — nine probes trained, no result](#c3--nine-probes-trained-no-result).

**The maintainer decision of 2026-09-30 authorizes a NEW measurement**, not a
retry: the same three arms, the same three preregistered seeds, the same digest
gates, recipe, battery, scoring contract, estimands, bootstrap and decision
rule. No fourth seed, no protocol change, no reuse of attempt66. **C4 remains
NOT AUTHORIZED** and no budget increase was granted.

**Storage was the blocker and it is cleared — measured, not estimated.**
Fourteen E1 scaling arms were permanently retired from the relay under the
consumer rule (AGENTS.md P8.4): `31.0869 GiB`, every one a completed and validly
scored arm of an experiment that closed on 2026-08-02, with its config, run
manifest, holdout, behaviour and GSM8K evaluations all git-tracked and its
content hash recorded in a tombstone. The five arms any record names as a
checkpoint source or behavioural anchor were **kept**. Headroom went `1.4374
GiB` → `32.5244 GiB`, and the LFS batch endpoint was then asked with **fresh
random oids** — an oid that already exists dedups and returns a false PASS:

```text
 2.22 GiB  (one C3 probe)    -> 200, 1/1 granted an upload action
19.98 GiB  (nine C3 probes)  -> 200, 9/9 granted an upload action
```

Owner:
[`archival_retirement_20260930.json`](../maintenance/inventories/archival_retirement_20260930.json).

**That check is now a pre-provider gate, not a fact someone remembers.**
`durable_capacity_gate` asks the same question at launch, at the measured
per-probe size (`2,384,236,592` bytes, from attempt66's own preservation
payload) and at the true nine-probe total, and refuses at `$0`. AGENTS.md names
this failure twice — C1 attempt 18 lost six probes to it, C3 attempt66 lost
nine — and nothing had ever asked.

**Padded tensor batching is not invariant; parallel B=1 item forwards ARE.**
Bitwise identical to sequential B=1 on both objects, repeatable, independent of
stream identity — but no useful speedup (best `1.034×`). The investigation is
MEASURED and its findings are derived, on branch `review/c3-operator-batching`, which is **not merged
into `main`**. In one line: a batched forward is not the same computation as a
solo one because a GEMM whose reduction is deep relative to its output width
reduces in a shape-dependent order, and in bf16 that moves an FFN top-k in most
layers. See
[C3 — the operator, the pilots, and the formal run](#c3--the-operator-the-pilots-and-the-formal-run)
below. **Nothing was changed in response** — no default, no identity semantics,
no operator definition.

*This paragraph used to end "C3 itself remains NOT STARTED and its `$25.00`
stage envelope is untouched", which contradicted this file's own stage ladder
two screens down. Both halves were stale: C3 executed on 2026-09-28, and the
`$25.00` envelope was superseded by the 2026-09-28 amendment — the live bound
is a `$30.00` per-session envelope with the ceiling derived from the selected
device's live price. C3's state is the ladder's row and
[Nine probes trained, no result](#nine-probes-trained-no-result); its money is
the summary table's `project cap` row. Neither is restated here.*

## Stage ladder

```text
C0  COMPLETE
C1  COMPLETE / GO
C2  CLOSED WITHOUT PROMOTION            <- maintainer decision, 2026-09-24
      full joint search                 completed
      screening                         completed
      behavioural confirmation          executed
      historical observations           pointed NO_GO (attempt13, attempt14)
      final confirmation evidence       MIXED evaluation-protocol identities
      canonical C2 promotion verdict    NOT claimed
      new incumbent named by C2         NONE
      accepted incumbent after C2       B = frozen C1 treatment
C3  COMPLETE / NO_GO                    <- canonical verdict, 2026-10-01
      three-arm preregistration         corrected and re-frozen
      attempt66 (2026-09-28)            9 trained, 0 scored, 0 preserved
      attempt75 (2026-09-29/30)         the authorized fresh measurement
        hardware qualification          L40S PASSED both digest gates
        three arm identities            all reproduce attempt66's
        nine formal probes              ALL TRAINED
        nine checkpoints                ALL PRESERVED   19.9844 GiB
        nine evaluations                ALL SCORED      protocol-uniform
        stage I aggregation             FAILED on the pod (C1 arm vocabulary)
      stage-I aggregation, off pod      AUTHORIZED and RUN at $0
      PRIMARY verdict                   NO_GO   UCB +0.005490 < SESOI +0.010
      incumbent after C3                B, unchanged; causal-KL does not promote
      B1 vs B3 protocol choice          a post-C3 maintainer decision, open
A3  COMPLETE 2026-10-03                 <- DISTINCT_NUMERICAL_MATERIALIZATION_PROTOCOL
FFN CLOSED: SKIPPED                     <- maintainer instruction, 2026-10-03
D1  COMPLETE / NO-GO 2026-10-12         q2 did not confirm against B
D2  COMPLETE / NO_GO 2026-10-16         c4 did not confirm against B
D3  COMPLETE 2026-10-17                 STRUCTURAL_CHANGE; probes INCONCLUSIVE
D-series  CLOSED 2026-10-17             <- forward baseline: D1 + scored_v1 (a selection)
S0 volume  TERMINAL 2026-10-18 (rnd 2)  formal NOT RUN: amended design not fundable
      root-level pilot (exploratory)    FFN/WIDTH stabilize with volume; ATTENTION no effect
S0 mixture  NOT AUTHORIZED              later; docs/shared/STAGE0_HANDOFF.md
C4  NOT AUTHORIZED
```

**B stands because no valid C2 challenger displaced it** — not because a clean
canonical NO_GO experiment ruled against the candidate. The search and
screening did produce a candidate; the behavioural confirmation did not produce
a sufficiently clean, protocol-consistent result to replace the incumbent.

**C2 is not described here as a canonical NO_GO**, because its decision archive
does not pass the protocol-consistency gate added in the same repair. The six
confirmation probes share one battery, one scoring contract and one metric
contract, and carry **three distinct generation protocol fingerprints** — with
the third seed's pair spanning two of them, so the confound sits inside the
pair. Owner:
[`c2_behavioural_verdict_20260923.md`](../stages/stage-1/phase_c2_behavioural/analyses/c2_behavioural_verdict_20260923.md).

**Both historical observations stand, unaveraged.** attempt13 measured
`delta −0.008235…`; attempt14's reconstruction measured `delta −0.009019…`; the
difference is two prompts of 850 on probe 11. Neither is selected as more
correct. Protocol/runtime drift is a live alternative explanation and cannot be
separated from any candidate-versus-B effect at that seed using this evidence.
The earlier attribution to greedy-decoding nondeterminism was asserted, not
established, and has been withdrawn.

**Further C2 scientific spend is not authorized.** No re-evaluation of the six
checkpoints, no uniform six-probe replay, no new seeds, no attempt15.

**Artifacts follow consumers, not campaigns** — AGENTS.md **P8.4**, adopted
2026-09-23 as a standing rule for C2, C3, C4, Stage 2/3 and every later stage.
Never move a large artifact onto an execution resource because it exists or
belongs to the same campaign; ask what exact downstream operation will read the
bytes, and if there is none, do not move them. A completed and validly scored
probe contributes evidence; its checkpoint is archival. For this campaign the
working set is **8.1 MiB against 22.21 GiB — 0.035% of the bytes**. Owner:
[`consumer_derived_working_set_20260923.md`](../stages/stage-1/phase_c2_behavioural/analyses/consumer_derived_working_set_20260923.md).

**The project cumulative was under-reporting by `$1.9299`.** `project_balance`
summed run closeouts alone, and an engineering campaign is not a run — so four
CUDA validations and the durable staging reached their packages' books and
nothing else. The repair made the campaign term a reported, derived component
of the project balance, so every provider dollar counts against the cap
whichever book authorized it. The total itself is **not restated here** — it is
derived on every render; read the `project cap` row of the summary table.
Owner: `derive_budget.py :: project_balance`.

**C2's execute-to-completion authorization is SPENT and CLOSED.** It was
granted on 2026-09-23 — a `$25.00` all-in stage envelope for all remaining C2
work, managed internally rather than per category, under a `$42.0000`
cumulative behavioural campaign ceiling. That window is over: the maintainer
closed C2 without promotion on 2026-09-24 and **no further C2 scientific spend
is authorized**. Remaining allowance under either figure is not permission and
must not be spent. The project envelope did not move during that window; it has been `$400.0000` since the 2026-09-28 amendment.

**C2 owes no probes.** All twelve were trained and scored — six screening, six
confirmation. What the stage did *not* produce is a promotion verdict: the six
confirmation probes do not form one uniform evaluation-protocol field, so no
canonical NO_GO is claimed and no new incumbent is named. **B, the frozen C1
treatment, remains the accepted incumbent by absence of a valid challenger.**
Owner:
[`c2_behavioural_verdict_20260923.md`](../stages/stage-1/phase_c2_behavioural/analyses/c2_behavioural_verdict_20260923.md).

**behavioural attempt8 was retired at `$0` without acquiring a machine.** All
**ten** pre-provider gates passed — the first chain to clear every one — and
then eight consecutive create calls over 35 minutes were refused with "no
longer any instances available with the requested specifications". The session
had pinned itself to **EU-NL-1** in order to attach the network volume, and
`volume_gate` had just reported that no probe needs its weights on the pod. It
narrowed its own hardware supply to one datacenter to attach a volume nothing
was going to read. No pod id was ever returned, so nothing billed. The
repair derives the attachment from need and clears volume, mount and
datacenter together when no remaining operation reads a pre-staged
checkpoint — P8.4 applied to the acquisition constraint, not just to the
bytes. Owner:
[`attempt8/closeout/outcome.json`](../stages/stage-1/phase_c2_behavioural/runs/attempt8/closeout/outcome.json).

**The durable backend is a network volume, not an object store.** The
object-store route was built, tested and never run: every store reachable from
this environment needs an account creation and payment step only a maintainer
can complete, and the Hugging Face account that exists has **2.62 GiB** of
private headroom — bisected at `$0` through the LFS batch endpoint — against
22.21 GiB needed. A volume needs no credential anywhere, and attaching it
removes the transfer from the billed session entirely. **It is then not
attached at all**, because P8.4 left nothing for it to carry: the reserve is
**10 minutes** for re-reading 8.1 MiB of evidence, and a session that attaches
the volume anyway buys a one-datacenter draw for no consumer — which is how
attempt8 failed. The volume is a restore *source* only; a newly trained probe
is preserved the other way, by `_fetch_and_verify` pulling it to the launcher
host and re-identifying it there. `runtime/durable_store.py` and
`experiments/durable_stores.py` are kept, annotated as having no production
caller. Owner:
[`durable_backend_decision_20260923.md`](../stages/stage-1/phase_c2_behavioural/analyses/durable_backend_decision_20260923.md).

**A session may no longer be authorized to spend past what its campaign has
left.** The continuation gate charged the campaign for the work a session
PLANS; nothing charged it for what that session could cost if the work went
wrong, because `all_in_hard_usd` came from the frozen full-session
decomposition and was the same figure for the first attempt and the fifth. With
`$2.5425` settled that was safe by one cent. With `$22.2466` settled a full
session would have been authorized to reach `$55.4565` against a `$42.0000`
campaign ceiling, and every gate it passed would have said yes. The ceiling is
now shortened to the campaign's remaining money — `$19.7533` over 1070.96
minutes — with the runtime shortened alongside it and the limit floored rather
than rounded. The work owes 491.51 minutes, so nothing scientific is shortened.
Owner: `behavioural_governance.session_ceiling_under_campaign`.

**Settled campaign spend has one owner now.** It was derived in the pricer and
again inside the launcher's gate, and the issuer derives a session ceiling from
it — so two readers disagreeing would cap a session against one figure and
charge it against another. `behavioural_governance.settled_campaign_all_in`
reads the closeouts; the gate keeps its stricter per-resource R9 reconciliation
and refuses when the two disagree in the dangerous direction.

**attempt5 measured ten of twelve probes and then ran out of disk.** The
trainer hit `No space left on device` writing probe 11; all ten completed
probes are trained, scored and durable off-pod with their per-prompt rows.
**There is no verdict**, and that is R5 working: the estimand is a paired
difference over three seeds and four confirmation probes are not that quantity.
`$19.7041`. The remaining two probes were measured by attempt12 (which trained
one and preserved it unscored) and attempt13 (which restored it, scored it
without retraining, trained B, and returned the verdict), and attempt14
reproduced probe 11 for `$2.0670`. The authoritative totals are derived, not
restated here — see the `project cap` row of the summary table and
`budget` in `current.json`, both written by `derive_budget.py`. This sentence
used to restate them anyway, and went stale the moment the C3 engineering
campaign booked `$0.0822`.

**GO was arithmetically excluded before the third seed ran** — both completed
confirmation seeds put the candidate behind B (−0.0036, −0.0035) and the frozen
rule needs 2 of 3 positive. The third seed, measured by attempt12 and attempt13,
did not change the direction, and the rule returned **`NO_GO`** with
`delta −0.008235` and `lcb −0.016863`. B scored `0.0412` on the confirmation battery against C1's
treatment pooling `105/2550 = 0.0412` on the same battery, so B reproduces its
own lineage and the `0.0247` screening figure was a disjoint, harder prompt
set rather than a regression.

**The root cause was a storage derivation that contradicted its own config,
and I had found it fourteen hours earlier and bounded the wrong quantity.**
`storage_requirement` charged a trained probe at the size of the bf16 leaf it
started from while the recipe declares `dtype: float32`. I recorded that,
then computed headroom from the 2.22 GiB durable artifact size instead of the
~5.6 GiB a probe actually occupies locally, and called it comfortable.

Repaired, and the repairs are the point rather than the number:

* the byte model is generic and lives in `aadistill.runtime.cost` — every
  dtype is an argument, an unknown dtype raises instead of defaulting, and no
  parameter count, model family or experiment name appears in it;
* **container residency and durable capacity are two resources.**
  `destination_gate` charges the derived durable requirement (26.654 GiB, was
  a hardcoded 13.3) and a new `container_gate` charges peak local residency
  (72.174 GiB) against the provisioned disk. The derived provision fell from a
  double-counted 140 GB to 100 GB; the authorization stays at 120;
* **the probe-local lifecycle has a real acknowledgement boundary.** The
  launcher writes a release ack only after a probe's bytes arrived off-pod AND
  re-identified there; the driver releases acked probes before training the
  next one and refuses to continue if a release fails. `announce_durable`
  could never have authorized this — it runs before the transfer;
* **and the driver measures.** `require_probe_headroom` reads the filesystem
  before each probe and refuses if it cannot hold the next one, so a wrong
  derivation costs a clean stop with every finished probe durable.

**Nothing is prepared for launch.** The next chain is **attempt9** and it has
no grant, readiness record, authorization or bundle; attempts 1–8 hold theirs
as consumed evidence. Four of those were consumed at `$0`: attempt4 by a dry
run that recorded a run (which is why that flag now writes to a separate run
id), attempt6 and attempt7 by two further defects in the dry-run mechanism
itself, and attempt8 by a provider that had no L40S in the one datacenter the
session had pinned itself to. Each was found for free, which is what the
rehearsal is for — but a launcher repair moves the executable closure, so each
costs a fresh chain. Owner: [`current.json`](current.json) `:: prepared_launch`.

**attempt3 FAILED in stage P and there is no verdict.** Not `NO_GO`, not
`INCONCLUSIVE` — those are complete results of a run that measured something.
This one stopped in initialization, having trained no probe. `$2.5425` all-in.

**All five frozen Top-5 candidates rebuilt to their exact recorded digests** on
fresh hardware, each identity-gated before it was announced — a real second
reproduction of the replay, and it survives the failure. `1d284448` among them,
the leaf that failed at step 0 in replay attempt 8: the evidence-bound root pin
holds on new hardware.

The sixth arm, incumbent B, completed all seven greedy rounds of
`depth.causal_kl_greedy_v1` in 32.8 min and then died at `Writing model shards`
with **`No space left on device`**. No digest mismatched. The cause:
`materialize_fixed_path` writes every step of a four-step path and nothing
deleted the intermediates, so all six arms' full paths stayed resident — while
the storage derivation charged that transient exactly ONCE, "released when it
is verified". Nothing released it. Repaired: intermediates are now freed after
the identity gate and after the durable announcement. 120 GB remains correct;
peak residency with the repair is ~59 GiB.

**The campaign ceiling has been raised twice.**
attempt3 spent `$2.5425` and produced no probe, so a fresh full attempt no
longer fitted under the original `$33.2099`. The maintainer raised the
**cumulative campaign** ceiling to **`$35.7600`** (+`$2.5501`) on 2026-09-20,
and to **`$42.0000`** on 2026-09-23 alongside the execute-to-completion
authorization. No science changed: the plan hash has never moved and is
still `31088b98…`.

**The two ceilings are now separate numbers.** They were one figure doing two
jobs, which is why a gate reading either passed every test:

```text
session (fresh)    1800.53 min · GPU 32.7097 · disk 0.5002 · all-in 33.2099
session (continued) 1070.96 min · GPU 19.4558 · disk 0.2975 · all-in 19.7533
campaign                                                    all-in 42.0000
```

The continued session line is the fresh derivation SHORTENED to what the
campaign has left after `$22.2466` settled, and it is re-derived per attempt —
unchanged across attempts 6 to 9 because no attempt since has settled a cent. The campaign figure is the
maintainer's; the two session lines are derived.

`all_in_hard_usd` bounds ONE attempt and is what the window, the watchdog and
every in-pod spend check are built from. `campaign_all_in_hard_usd` bounds the
campaign cumulatively and is the only figure prior spend is charged against. The
larger campaign ceiling buys another attempt and nothing else — no runtime, no
disk, no probes, no seeds, no scientific scope. Owners:
`behavioural_governance.CAMPAIGN_ALL_IN_CEILING_USD` and
`authorization_terms`; the separation is asserted by driving the two apart in
`scripts/stages/stage-1/phase_c2/tests/test_behavioural_continuation.py`.

**Cleanup failure now fails closed at the caller.** `release_intermediates`
stays non-raising — a cleanup error must not destroy a verified, announced arm
— but if anything failed to delete, stage P stops there and no next arm is
built. The 120 GB provision is derived on the assumption that a verified arm's
intermediates are freed; a failed release falsifies it, and attempt3 is what
discovering that five arms later costs.

**The project cumulative is `$331.4509`** of the `$370.0000` cap, leaving
`$38.5491`. It was corrected from `$309.2043` to `$311.7468` before attempt5
and attempt5's `$19.7041` took it to `$331.4509`. The `$2.5425` was invisible for two independent reasons, both
closed: no behavioural run was in `logs/index.json`, and the extractor read only
`budget.this_attempt` and `cost.actual_usd` while the behavioural closeout
states `money.all_in_usd` — the only one of the three that is all-in. An
affirmative `provider_resource_created: false` is now read as a stated `$0.0000`;
a genuinely unknown cost still stays UNKNOWN, leaving **`$58.2532`**. Owner:
[`budget.md`](../budget.md), derived by `derive_budget.py`.

**attempt3's grant carries a wrong date.** `granted_utc = 2026-09-21` while the
session ran on 2026-09-20 UTC — a local-timezone date in a UTC field. The grant
is consumed evidence and is not rewritten; the anomaly is recorded in
[`attempt3/closeout/README.md`](../stages/stage-1/phase_c2_behavioural/runs/attempt3/closeout/README.md)
and it distorts no money. Issuance now refuses a grant dated after the current
UTC date.

Earlier: the REPLAY's attempt 3 pod
`ulit767od813i8` was deleted behind its teardown gate after 386.2 min; the
provider confirms it is gone and an account-wide list returns `[]`.

**The C2 behavioural launch is AUTHORIZED and the chain is being built.** An
independent final review returned **GO** on `197088e` and the maintainer
granted the spend: campaign `c2-behavioural-12probe-v1`, a
**cumulative** all-in ceiling of `$33.2099` — **since raised to `$35.7600`
and then to `$42.0000`**, see above — across every run attempt and
provider resource, at a quoted L40S securePrice of `$1.09/h`. (The grant's
`granted_utc = 2026-09-21` is the timezone anomaly noted above; the real date
was 2026-09-20 UTC.) The live
securePrice was re-queried at issuance and is `$1.09/h` — the reviewed basis
unchanged, so no dollar authorization was materially altered and no return to
the maintainer was owed. Owner:
[`attempt1/governance/grant.json`](../stages/stage-1/phase_c2_behavioural/runs/attempt1/governance/grant.json).

Chain order, and it is binding: grant → launch-bound readiness → commit only
the record → authorization → commit only the artifact → exact-session bundle →
final live quote and all pre-provider gates → provider resource → formal
execution → evidence, closeout, provider-confirmed teardown.

**attempts 1 and 2 are RETIRED at `$0`, before any provider contact;
attempt3 is the live chain.** Two launcher repairs, each found by running the
eight pre-provider gates before creating a resource rather than discovering
them on a meter, each moving the executable closure and so each forcing a fresh
chain. Neither spent anything, so the cumulative `$33.2099` ceiling was entirely
intact when attempt3 launched. Closure `f08d2aaf…` → `d99ef79c…` → `ec2c894c…`;
**the plan hash never moved**, so no science changed. Both amendments are
recorded in attempt3's grant. Running the eight pre-provider gates
before creating a resource — rather than discovering them on a meter — found
that `readiness_gate` compared `record.get("kind")` when no readiness record
this repository writes carries that field. It is `record_kind`. The gate could
not have passed for any record, and it never checked the sweep's verdict
either, so a FAILED sweep would have satisfied it. Both halves are repaired and
regression-tested. The repair is inside the executable closure, so the closure
moved `f08d2aaf…` → `d99ef79c…` and attempt1's authorization — which binds the
old one — is superseded rather than edited. Nothing billed; the whole
`$33.2099` campaign ceiling is intact. The amendment is recorded in attempt2's
grant with the before/after closure and the reason. **The plan hash is
byte-identical: no science moved.**

**All five Top-5 checkpoints are reconstructed, exact, and durable off-pod.**
Attempt 9 (pod `i0uku41wc6ph3e`, 113.8 min, `$2.07`) reproduced every one of the
20 intermediate artifact digests and every leaf identity attempt 3 recorded.
Verified again independently after teardown, against the frozen selection rather
than the run's own claims: **5/5 exact**, each 1,192,135,096 bytes, at
`/home/ecs-user/aad-artifacts/phase_c2_full_search/attempt3_replay/`.

| leaf | first operator | time | result |
| --- | --- | --- | --- |
| `d005dfb2` | DEPTH causal-KL | 22.2 min | exact |
| `7da1e4e2` | ATTENTION | 32.1 min | exact |
| `1d284448` | FFN | 24.8 min | exact — **failed at step 0 in attempt 8** |
| `88086555` | DEPTH positional | 2.5 min | exact — never attempted before |
| `1a2b5b03` | WIDTH | 20.6 min | exact — never attempted before |

The repair was the **evidence-bound root pin**. Path 3 failed in attempt 8 with
expected `449c71cf…` and actual `5c479cd3…`; under the derived root state
`use_cache=False` it produced `449c71cf…` exactly. The two paths the `$0`
forensic predicted would fail at step 0 both reproduced completely. One bit of
unpinned mutable state was the entire divergence, and `artifact_digest` was
never weakened to find that out.

Each leaf was fetched, re-identified from the delivered bytes and given a
durable ACK **while the next path computed** — the first at 11:32, all five
before teardown. The closeout reported *"5 leaf/leaves already secured during
the run"* and transferred nothing again. Attempt 8's loss cannot recur on this
path.

One defect remains recorded rather than hidden: attempt 9's session record says
`INCOMPLETE` because the runner reads the driver's markers from the **status
file** and this driver wrote them only to stdout, so `C2_REPLAY_ALL_DONE` was
never seen and the session was classified by exit code. The driver exited 0. The
label is wrong; the result is not, and the driver now appends its markers to the
file the launcher tails.

**The C2 behavioural selection is FULLY IMPLEMENTED and PROPOSED, not
authorized.** Twelve probes exactly — six screening over the five reconstructed
candidates plus incumbent B on one preregistered seed, then six confirmation on
the one advanced candidate plus B over three paired seeds. Only confirmation may
name an incumbent; `NO_GO` and `INCONCLUSIVE` are results.

**The six arms are BUILT on the pod, not shipped to it.** This changed after
measuring, not after guessing. Each arm is a 1.19 GB checkpoint and neither
transport can carry six: `local_assets` are scp'd *after* the pod exists, with a
hardcoded 600 s per-asset timeout against a dev-box uplink needing ~1650 s for
one of them — the arithmetic that killed recovery-continuation attempt 2 at
exactly this size — and the hub relay, which repaired that attempt, refuses
5.95 GB for private-storage quota. The LFS batch endpoint was asked directly at
`$0` on 2026-09-19 and again on 2026-09-20: one 1.19 GB object ACCEPTED, 5.95 GB
REFUSED. So every arm is materialized from the teacher along a path pinned at
every step to the digest the frozen record holds — the mechanism the replay just
proved by reproducing all five byte-for-byte — and gated on its exact identity
before any probe starts. It is not a search: no beam, no expansion, no ranking.
*A maintainer freeing or buying HF storage would remove these minutes; that is a
maintainer decision, never an autonomous repair.*

B is built the same way for a different reason: baseline-completion attempt 8
preserved its evidence and not its bytes. Its construction is bound from C1's
own constructor, spec hash `3a233a9017b3…` matching what C1's preregistration
froze. Preparing the six arms is initialization, bounded at **155.83 min**
(125.68 for the candidates + 30.15 for B) from attempt 3's telemetry bounded per
operator *implementation*. The protocol stays at twelve probes.

Derived, not inherited: storage **120 GB**, converted GiB→GB through the
repository's recorded basis. At a live `$1.09/h` L40S quote the ceiling is
**`$33.2099` all-in** (`$32.7097` GPU + `$0.5002` disk) with `$23.8832`
expected — up from `$30.8918` because the arms are now built rather than
staged. Project headroom if the shortened session ceiling were spent in full:
**`$18.7958`**,
derived by `write_c2_behavioural_proposal.py` from the `$311.7468` cumulative
**as it stood when the proposal was written**. The live project figure is
`$333.3808` (above); this paragraph records the proposal's own derivation and
is not a second opinion about today's balance.

What is built: the launch governance and its one-use authorization type, the
launcher with eight `$0` prechecks, a **standalone** driver (it does *not*
subclass `C1Driver`, which would inherit C1's authorization, plan identity,
seeds and audit roots), the C2 decision module, a screening scorer pinned to its
own battery identity record, per-poll off-pod durability with destination
re-identification against all six identity fields, and a registered resume
policy. One `$0` production-path rehearsal drives the real driver P→D and
reaches **all three terminal states** from separate deterministic fixtures, and
a second rehearsal completes the same campaign from a *replacement* run attempt
without retraining a probe.

### The final launch review's five corrections are implemented

A `$0` independent review of `147b2c6` accepted the behavioural science and
refused the launch for four execution/governance blockers and one
authorization-scope error. All five are closed, and none needed a GPU.

**One budget model.** The launcher built a second budget on top of the
proposal's final one: it subtracted the materialization term out of the already
final 1800.53-minute window, fed the remainder into a fresh `BudgetSpec` beside
its own setup/transfer/materialize phases, and applied the frozen probe model's
10% contingency and artifact-recovery reserve a *second* time. `plan_session`
answered **2036.62 hard minutes, ≈`$36.9987`** of GPU — larger than the whole
proposed `$33.2099` all-in ceiling, so a correct authorization would have
refused the launch at the gate for reserves nobody granted twice. There is now
ONE canonical decomposition, `behavioural.session_decomposition`, which both the
proposal and the launcher's `BudgetSpec` consume; it reconciles against the
frozen pricing record's own expected and hard figures and refuses if either has
moved. The ceiling was **not** raised to pay for the duplication: expected
`$23.8832` and hard `$33.2099` are unchanged.

**The closure names what the executable reads.** The prepare stage calls
`build_replay_leaves`, whose output is decided by attempt 3's frozen selection,
compact state journal, telemetry and architecture-spec lineage — which is to say
by *which six checkpoints get built* — and none of the four was declared. They
are now named through `replay_specs`' own constants. The closure went 128 → 133
files: those four plus `selection_pricing.py`, which the budget decomposition
reads. All five are git-tracked and travel in the bundle.

**Campaign identity ≠ run identity.** `--campaign` was `ctx.args.run_id`, so a
replacement resource became a new *campaign* and R1 forced it to refuse every
probe its predecessor had trained and verified off-pod — the rule against
cross-experiment pooling was preventing continuation of one experiment. There is
now a stable `BG.CAMPAIGN_ID`, carried by the authorization and in the plan
hash; the run attempt stays unique per invocation and resource. The durable
store is keyed campaign-then-attempt, restored probes are checked against the
descriptor their rung derives (not only against their own record), screening
**commits once** per campaign, and a `$0` `campaign_continuation_gate` requires
every prior resource to be provider-confirmed non-billing and bounds cumulative
campaign spend.

### Continuation is now REACHABLE, not merely expressible

The second review accepted A/B/D/E and refused C on production grounds: the
campaign id made the policy expressible while three things kept it unreachable.
All three are closed.

**A replacement pod could not get the probes.** `load_campaign_journal` reads
`audit/probes/*.json` and each entry's `model_dir` — both of which die with the
producing pod. The old continuation test handed attempt 2 attempt 1's own
`--audit-dir`/`--eval-dir`/`--b-workdir`, so it proved only that a second
*process* can read a first process's files. There is now a real handoff:
`behavioural_continuation.py` reads the campaign's verified state from the
durable destination, and the launcher's `materialize_inputs` step — after setup,
before the driver starts, pod torn down on failure — pushes each eligible
probe's bytes and science evidence to a **new** pod path with a manifest naming
the identity to reproduce there. Verified three times: at the destination when
the probe landed, on the host before it is sent, and **on the replacement pod
from the bytes that arrive**. Only probes whose `durable_ack.json` records a
matched destination re-identification are eligible. *The bytes are not
ceremony:* a probe trained but not validly scored resumes at scoring, and
scoring reads the weights.

A gap inside that: the probe records, scores and per-sample rows were collected
only by the **success** artifact spec, so on the one path where continuation is
needed — a failed session — the science evidence never came home and the
campaign's screening commitment did not either. Both are now secured beside the
bytes during the run, on every poll, and again at closeout.

**A paid attempt that finished no probe was invisible.** `campaign_attempts`
derived predecessors from durable probes alone, so the most ordinary failure
there is — a pod that bills and dies in setup or arm materialization — returned
`[]`, and the next attempt called itself the campaign's *first resource*,
summing no spend and checking no release. It is now the union of the campaign's
**run records** and the durable store: the run record is the authority for *a
resource existed*, the store only for *it left science*. A run naming another
campaign is excluded; a run whose campaign cannot be read is included and
refuses as UNKNOWN.

**A continuation reserved a whole fresh session.** `planned = gpu_hard + disk_hard`
meant `settled + 33.2099 > 33.2099` for any prior spend above `$0`, so no
continuation could ever pass. `session_decomposition` now prices **remaining
work** — and a fresh campaign's remaining work is all of it, so the full session
and every continuation come from one derivation, with the authorized `$23.8832`
/ `$33.2099` unchanged at the defaults. A completed probe is never priced again;
the arms its *remaining* probes need are, because a replacement filesystem must
rebuild them; the restore is a phase, bounded at the slowest recorded uplink
(0.23 MB/s, ~80 min per 1.11 GiB probe) because it is billed pod time. A
complete campaign owes nothing and the gate refuses to continue it at all —
GO, NO_GO and INCONCLUSIVE are terminal.

*Still fail-closed where it matters:* if the remainder does not fit the approved
campaign ceiling the gate refuses and returns to the maintainer. The experiment
is never shortened to fit and the ceiling is never raised. **A maintainer
freeing Hugging Face private storage would move the restore to the `$0` pre-pod
relay and delete those billed minutes entirely** — that is the single largest
lever on continuation cost, and it is a maintainer decision.

### Four places the production path disagreed with all that

The third review accepted the handoff and refused C again on four mismatches
between what was *priced* or *written down* and what the driver actually does.

**Stage P now consumes `arms_needed`.** `remaining_work` charged a continuation
for only the arms its remaining probes need — `{advanced, B}` after a committed
screening — while `stage_p` rebuilt all six unconditionally. The budget could
therefore sit *below* the GPU work, which is the one direction a budget must
never be wrong in. Stage P reads `arms_needed` from the continuation manifest
(the set the launcher priced before a pod existed), builds only those, and
records both sets in its stage evidence. Every candidate's frozen **metadata**
is assembled either way, so the schedule, the ranking and the frozen tie-break
are unchanged by building two arms instead of six; a non-materialized
candidate's `durable_path` is a sentinel that names its own reason, and
training from one is a refusal.

**`run_rung` has three states, not two.** Its only test was `name in
self.scores`, so a probe that trained, became destination-verified, and then
failed scoring was **retrained** on the replacement — against R3 and against
this repository's own continuation text. A restored trained-but-unscored probe
now resumes at scoring through `score_existing`, which never calls the trainer
and charges the battery only.

**The training descriptor is durable before scoring.** The per-probe record was
written only after a *successful* score, so the real failure sequence — train,
become durable, scoring dies, pod dies — left the destination holding verified
bytes and an ack carrying only the checkpoint's identity, with nothing to say
which probe it was. It is now written when training finishes and again after
the durability announcement, both before scoring is attempted. Bytes without
that descriptor are preserved and explicitly **not** consumable. The old
rehearsal fixture hid this by pre-writing a completed record, which is stronger
than anything production produces; the new test drives the real order and
pre-writes nothing.

### R10's last two edges: a cost proxy is not an identity, and three states price as three

**A cost proxy was deciding which candidate's bytes exist.** While screening is
uncommitted the confirmation rung's candidate is unknown, so the dearest
admissible candidate was substituted as a materialization bound — sound as a
*cost* figure, and then handed to Stage P as an *arm identity*. Screening
scores decide who wins and have nothing to do with build cost, so a ranking
that advanced any other leaf would meet `NOT_MATERIALIZED` at stage C and the
campaign would fail for a perfectly legitimate winner. The old
partial-screening test stopped at "a partial field cannot rank" and never ran
`P → S → R → C`, so it could not see it.

**Plan A**, chosen over deferring the winner's build to after the ranking:
while screening is uncommitted, every candidate that can still be advanced is
materialized. The bound is more conservative than one worst case and it is
*exactly what executes*, which is the property a proxy cannot have. The
alternative saves a couple of arms and buys a new conditional materialization
between stages R and C — new machinery on the paid path for about `$0.8`.
Once screening has committed, only the advanced candidate and the anchor are
owed.

**Remaining work now prices the three states the driver executes.** A
trained-but-unscored probe resumes at scoring, so it owes the battery and not
the trainer, and owes no arm rebuild at all — it already holds its trained
checkpoint. `session_decomposition` takes `train_and_score_probes` and
`score_only_probes`; `arms_needed` is derived from the *untrained* probes only.
The split is not invented: the frozen record carries per-probe `train_minutes`
and `eval_minutes` as means and observed maxima, twelve times each
reconstructs its own `bounding_basis` totals, and that reconstruction is
checked — a record whose parts stop summing refuses rather than being split on
an assumption. Defaults still reproduce `1294.87` / `1800.53` exactly.

**Cumulative campaign spend is all-in.** `SessionRunner` records
`cost.actual_usd` from `self.usd()`, which is GPU only — the provider bills the
provisioned container disk separately and the runner never sees it. Summing
that against `all_in_hard_usd` checked `prior GPU + future GPU + future disk`
and dropped every predecessor's disk. `prior_attempt_actual` now derives it
from the authorization's own disk rate times that resource's elapsed minutes,
ceiled to the 4-decimal quantum because a spend accumulating against a ceiling
rounds up. A created resource whose cost or minutes cannot be read is
**UNKNOWN and refuses** — never `$0`. Generic core is unchanged: the arithmetic
belongs to whoever holds the all-in ceiling.

**Live-rate authorization.** `authorized_gpu_usd()` derived from the `$1.09/h`
constant and `main()` called `window_minutes(args.max_price)` without the
authorization's own GPU amount, so a valid authorization re-quoted at another
rate still inherited the old dollar window. The authorization now carries
`rate_usd_per_hour`, `hard_runtime_minutes`, `gpu_hard_usd`, `disk_hard_usd` and
`all_in_hard_usd` distinctly; its loader refuses a missing amount and reconciles
the dollars against the runtime and the all-in against the sum; and the deadline
is the **shorter** of what the authorized dollars buy at the live rate and the
authorized runtime. `--max-price` above the authorized rate is a `$0` refusal.

**Scope.** The authorization said "Plus ONE materialization of B"; six execute.
It now states six exact-digest-gated fixed-path materializations followed by
exactly twelve probes, and still forbids every beam, re-ranking, B
state-eval remeasurement, fourth seed, C3 and C4.

Three defects were found adjacent to this work and fixed, all `$0`:

* the launcher's `record_run` call passed `present=` and `stage_id=`, neither of
  which exists in that signature, so every invocation raised `TypeError` into a
  `finally`'s `except` and printed a warning — **the run manifest was never
  written on any path**, including the `$0` refusals whose only evidence it is.
  The continuation gate reads those records, which is how it surfaced.
* **a pod-side test asserted a dev-box path.**
  `test_the_durable_store_can_hold_twelve_probes` lived in the pod selection and
  asserted `/home/ecs-user/aad-artifacts` is a directory. True on the dev box,
  true under `simulate_pod_env.sh` — which isolates `$HOME` as an *environment
  variable* and does not hide absolute paths outside the repository — and false
  on a container that has no `/home/ecs-user`. So the launch-bound readiness
  sweep would have been green about a gate that fails at TESTS_OK a minute or
  two into a billing pod. Reproduced at `$0` with `unshare -r -m` and a tmpfs
  over the store: **at `147b2c6` the selection fails; on this tree all 121 pass.**
  The check moved to `scripts/stages/stage-1/phase_c2/tests/test_c2_behavioural_launch_governance.py`
  with the other three dev-box-only cases, and its real production caller,
  `destination_gate`, now has tests — it had none, and had drifted to reading
  the `DURABLE_STORE` constant while the fetcher honoured `--ckpt-store`.
* the three new `tests/**/test_*.py` files staled the committed skip-predicate
  audit digest, as they always do; regenerated.
* **a one-in-eight flake inside the paid pod's blocking gate.** The rehearsal's
  per-sample fixture seeded itself from Python's built-in `hash()`, which is
  randomized per process, so the decision the real rule reached on that data
  moved between runs: at `PYTHONHASHSEED=7`,
  `test_a_null_effect_does_not_manufacture_a_winner` comes out GO and fails.
  Confirmed identical at `147b2c6` in a detached worktree. That test runs in
  `tests/c2_behavioural_preflight/`, which IS the pod's TESTS_OK gate — so
  roughly one launch in eight would have died at setup on a billing machine for
  a reason nobody could reproduce. The seed is now a stable sha256 of the
  probe's identity.

**The grant now exists; the rest of the chain is being built in order.** What
this section said before — that no grant existed and none could be created
without a maintainer decision — was true until 2026-09-21, when that decision
was made. Owners:
[`c2_behavioural_grant_proposal.json`](../stages/stage-1/phase_c2_behavioural/plans/c2_behavioural_grant_proposal.json)
(regenerate with `scripts/stages/stage-1/phase_c2_behavioural/write_c2_behavioural_proposal.py`) and
[`c2_behavioural_resume_preregistration.json`](../stages/stage-1/phase_c2_behavioural/plans/c2_behavioural_resume_preregistration.json).

**No scientific run is in flight.** Replay campaign: `$4.77` authorized,
`$3.27` spent across nine attempts, `$1.50` left and no further replay owed.
Project: `$309.2043` of `$370.0000` — owner
`scripts/maintenance/consolidation/derive_budget.py --json :: project`.

## HISTORICAL — the 38 red, before the suite had a boundary

> **This describes the OLD monolithic suite**, when one `pytest` run mixed
> reusable-core tests with closed experiments' state assertions. AGENTS.md
> **§2.8a** split them, and almost every failure counted below was a closed
> experiment's historical-state assertion that now lives with its experiment and
> runs on request. The current core suite aims to be **green** — see *The test
> suite has a boundary now* above for what `pytest` means today and where each
> figure is measured. Kept because the attribution work was real and a future
> reader may need to know which families these were.

A permanently red suite is a hazard — it is what let 14 failures sit unnoticed
at a remote HEAD once — so the count is named here rather than left as folklore.
Every one of the 38 fails in the direction that REFUSES rather than permits, and
none blocks development.

**35 were already red at `c87f876`**, verified by running each failing module in
a detached worktree at that commit. They are two long-standing families, both
needing a maintainer because re-cutting a frozen digest is a change to a frozen
record:

| family | count | what it says |
| --- | --- | --- |
| Phase-B / continuation-B frozen executable drift | 21 | the declared set no longer describes the tree; launch gates refuse, correctly |
| C1 session contract and readiness | 13 | C1's committed readiness record no longer binds the live harness, for an experiment closed by a verdict |
| C2 full-search proposal + architecture declarations | 4 | recorded proposals and core-change declarations predate later commits |

**3 are new, and they are mine.** All three are the same fact: this round edited
two files that belong to *other phases'* declared harness sets —
`src/aadistill/runtime/leaf_durability.py` (one identity construction shared by
sender and receiver) and `scripts/shared/pod/autoinit_preflight_setup.sh` (the
`SESSION_KIND=c2_behavioural` branch, without which the session cannot
authenticate at all). Both edits are required and neither is revertible without
breaking the work they enable.

* `test_phase_b_historical_amendments.py::test_the_writer_refuses_to_reaccount_for_the_same_tree`
* `test_continuation_b_executes.py::test_the_SHARED_commit_gate_accepts_the_continuation_source_identity`
* `test_continuation_b_executes.py::test_the_gate_probe_itself_can_fail`

The repository HAS the mechanism for this — the Phase-B historical amendment
ledger, 19 entries, which records why a shared-owner file moved and why it does
not invalidate the frozen experiment. **It was deliberately not used here.** Its
writer takes a `--maintainer` argument, and the family it would touch is the one
a previous session explicitly reserved: *"re-freezing is a change to a frozen
record."* Recording an amendment autonomously would move a frozen record's
status without the decision that owns it. It is offered as the obvious repair,
not taken.

One core change WAS declared, because that mechanism is agent-usable and has no
maintainer field: `tests/architecture/test_cuda_surface_preserved.py` gained a
round declaring the `leaf_durability.py` extraction, which closed 10 failures.

## The full joint re-search RAN, produced a Top-5, and then lost it

**Attempt 3, 386.2 min, `$7.02`, RETURNED TO REVIEW — not retried.** Formal
measurement had begun, so the instruction is preserve, tear down, reconcile and
return, and that is what happened: no fourth chain, no grant, no sweep, no
provider resource.

What the beam produced, before anything went wrong:

| | |
| --- | --- |
| expansions | **108** — width 34, FFN 26, ATTENTION 22, DEPTH-causal 16, DEPTH-positional 8, composite 2 |
| states journalled | **202** — 20 at path length 1, 120 at 2, 50 at 3, 12 at 4 |
| complete leaves ranked | **14** |
| **selected** | **5**, with the selection carrying its own `sha256` and the journal's |
| operator + load time | 354.1 min of the 386.2 |

That is the shape beam width 6 with one warmup level produces over a
four-operator space, and the selection records the policy hash, the config
hash, the seed `20260815`, the suite and both profiles. **Whether it is an
admissible scientific result is a review judgment**: the driver's own terminus,
`commit_top_k`, never executed.

### What failed, and that it was written down

After the line `stage-1 selection committed: … (5 leaves)`:

```
OSError: Repo id must be in the form 'repo_name' or 'namespace/repo_name':
'/workspace/aad/artifacts/stages/stage-1/qwen3_0p6b_init_v0/checkpoint'
```

`run_phase_a_search` injects the canonical 0.6B control as its measured control
once the beam finishes. This session **deliberately does not stage it** — the
driver passes `conditional_candidates=None` and its own comment says *"B is now
measured and frozen, and this session compares nothing"*. Absent on the pod,
the path was read as a HuggingFace repo id.

**Search-1's preflight predicted this in as many words.**
`test_the_canonical_control_checkpoint_is_readable` says: *"`run_phase_a_search`
injects it as the measured control and verifies its frozen single-file sha256;
**a missing config aborts after the search**."* I read that test while building
this session's preflight, used it to conclude the control was Search-1's
concern, and asserted positively that this session does not stage it. I checked
the **driver** and the **launcher** for `CANONICAL_INIT` and found nothing. I
did not check the shared search entry point they call, which is where the
reference lives.

No gate could have caught it: every gate and all 18 preflight tests run
*before* the beam. This line is reached only after a complete beam finishes.

### The five checkpoints are lost

`commit_top_k` never ran, so the failed-run artifact policy collected evidence
rather than weights, and the pod was deleted. The five are **identified
exactly** — state ids, paths, artifact digests, `checkpoint_sha256` each, and
596,049,920 parameters — and their bytes are gone. This is the failure mode
AGENTS.md names outright: C1 attempt 17 trained six probes over ten hours and
lost every one the same way.

Re-materializing them is a **deterministic replay** in principle, not a new
search: the seed, config hash, space, policy, operator paths and calibration
profiles are all recorded. Whether that replay is scientifically equivalent,
and whether it may stand in for the originals, is a decision for review — and
it costs GPU time no authorization covers.

### Evidence preserved

`evidence/` holds the selection, 108 telemetry rows, a 202-state compact
journal with every digest and checkpoint hash, the driver's record, and a
pointer to the 61.4 MiB full journal — which lives out of tree per §2.5, with
its `sha256` matching the one the selection itself recorded. That journal is on
**one machine**; if it matters beyond the compact form, a durable-storage
decision is owed.

`$7.16` of the `$34.8742` ceiling is spent across three attempts. Project
cumulative `$305.8841` of `$370.0000`.

**TWO DECISIONS ARE OWED, and the second one arrived today.** The launch review
is the first. The second is that adopting the measured `state_eval`
optimization moved an evaluator hash that C2's **frozen** baseline-completion
protocol binds by content, so that protocol's gate now refuses a future B
re-measurement — correctly. No completed result is affected and the full search
is not gated on it, but amending a frozen protocol, re-measuring B, and
reverting a measured optimization are all maintainer calls. The options are
laid out under *[The full suite is not green](#the-full-suite-is-not-green-20-failures-two-families-one-of-them-new)*
and nothing was done in any of those directions.

**B WAS MEASURED, THE B→C COMPARISON EXISTS, AND IT HAS BEEN REVIEWED AND
ACCEPTED** as valid **search-stage** evidence. Baseline-completion attempt 8
(`$0.5872`) rebuilt the frozen C1 treatment baseline to its expected digest
`53e30566…`, measured it once on the frozen `state_eval@v1` suite, and computed
the preregistered comparison:
[`c2_baseline_comparison.json`](../stages/stage-1/phase_c2_baseline_completion/runs/attempt8/evidence/c2_baseline_comparison.json).
Verdict `CANDIDATE_IN_A_BETTER_FRONT_THAN_BASELINE` — front 0 holds four
candidates, B sits in front 1 with one, and B is dominated on all three ranked
objectives by two candidates while dominating none. All of that evidence is now
**frozen**.

**The next C2 step changed.** The maintainer decision of 2026-09-17 **withdrew**
the preregistered local Search-2 refinement. Search-1 is kept as a
**restricted-space validation experiment**: its value is that after promoting
`attention.activation_importance_v1`, changing order and composition *alone*
produced a real structural signal on the cheap metric. That is evidence about
the **search procedure**, so the informative next step is to widen the search
rather than polish locally inside a restriction.

```text
C2 Search-1 restricted search [DONE / FROZEN]
  → C2 full joint re-search
  → Top-K / Top-5 candidate selection
  → bounded 0.86M behavioural recovery selection
  → C2 incumbent
```

**The full joint space is derived, and `576` is not the space.** Enumerating the
live registry gives **578** reachable leaves — **576** four-operator leaves plus
**2** single-step `COMPOSITE_STAGE1` leaves that reach the target directly.
Phase B's comparable space was **290**, and the growth is exactly one extra
branching factor: the promoted ATTENTION operator consumes calibration where
`attention.weight_proxy_v0` declared `CalibrationNeed.NONE` and was therefore
offered once however many mixtures were active. Nothing is pinned — every
applicable implementation, every applicable profile and every order compete, so
calibration choices can affect pruning. Owner:
[`full_search_space.py`](../../scripts/stages/stage-1/phase_c2/full_search_space.py),
with a test that refuses those integers as literals.

**One exclusion, and it is scientific, not economic.**
`attention.weight_proxy_v0` is out because **C1 is** the isolation experiment
between it and the promoted operator, and it has a completed `GO` verdict.
Re-admitting the loser would cost ~50% more search (866 leaves) to re-decide a
closed question. The cheap alternatives `depth.positional_v0` and
`composite.stage1_sandwich_v0` are **in**.

**Cost is better measured than it was.** The table pools both committed searches
and takes the per-cell maximum. `attention.activation_importance_v1` is **no
longer an unmeasured input** — Search-1 priced it at `1.5×
width.global_pca_v0`, C2 attempt 4 then ran it 14 times *below* that proxy, so
the margin was conservative in the safe direction and is retired. One cell moved
the other way and it is the one the price turns on:
`depth.causal_kl_greedy_v1` deeper, `31.10 → 36.07` min.

**C2's BEHAVIOURAL QUESTION IS NOW STATED SIMPLY.** Two rounds of review
corrected it. C1 already established the behavioural incumbent **B**: after the
frozen `0.86M` recovery, pooled `correct_overall` was `105/2550 = 4.12%` against
the old incumbent's `70/2550 = 2.75%`, a paired `+0.01372549` with a `GO`
verdict. Neither Search-1 nor the full joint search performs any recovery
training, so the only behavioural question after the search is:

> Does the selected full-search initialization **C**, after the same frozen
> `0.86M` recovery, outperform **B**?

**The original control is no longer a C2 arm.** For this comparison it answers
nothing extra: a candidate that beats the old control but loses to B must not
promote, and one that beats B gains no promotion information from it. The
guardrails use the incumbent-relative semantics C1 already used, with B in the
comparator position. That also keeps the cycle scalable — C4 and beyond challenge
whatever incumbent the previous turn left, instead of repeatedly retraining the
project's original initialization.

**Screening is now disjoint in BOTH dimensions, and it had to be.** Disjoint
recovery seeds alone are insufficient: C0's inferential unit is the **prompt**,
and it measured substantial same-prompt cross-seed dependence — ICC `0.25 ±
0.095`, `P(correct | correct on another seed) = 0.257` against a `0.022`
marginal, an `11.7×` lift. Selecting and confirming on the same prompts would
leak the selection into the confirmation however fresh the seeds were. So
[`c2_screening_v1`](../stages/stage-1/phase_c2/plans/c2_screening_battery.json)
was built and frozen: 950 prompts / 850 scorable, C1's mixture preserved exactly,
content `0ad76fc7…`, and **measured** disjoint from
`c1_confirmation_v1` by stable id *and* normalized prompt content — zero shared
on both — as well as from calibration, `state_eval`, the recovery corpus and the
reserved final-promotion battery. It produces no verdict and may promote nothing.

> **It was rebuilt once, for a real bug.** `rank_take` accepted a `domain`
> argument and did not forward it to `rank_key`, so the first build silently used
> C1's rank domain: disjoint and deterministic, but drawn under an ordering its
> own manifest did not claim. The repaired sample differs in **every** stratum
> (`c04d9d64…` → `0ad76fc7…`). Three regressions now cover it,
> each confirmed to fail with the bug reinstated — including one that re-derives
> a stratum under the declared domain and requires the frozen sample to be that
> one and *not* the default domain's, which is the provenance claim itself.

| rung | seeds | arms | battery | probes | decides |
| --- | --- | --- | --- | --- | --- |
| screening | 1 | Top-5 + B | `c2_screening_v1` | 6 | which **one** candidate advances |
| confirmation | 3 | C + B | `c1_confirmation_v1` | 6 | the C2 incumbent |

**12 probes, exact** — down from 15, and no conditional rung. The screening rule
is frozen: maximize the paired single-seed Δ`correct_overall`(candidate − B), B
as anchor, `usable_rollout` never positive credit, ties broken by the frozen
full-search ordering then the deterministic state id.

**The interpretation boundary is recorded.** The search stages are
initialization-search only and train nothing; their KL/`state_eval` output is
hypothesis-generation and candidate-selection evidence that may never promote;
C1's `4.12%` is a *post-recovery* measurement, not raw initialization accuracy;
and C2 promotion depends only on the fresh recovery comparison of C against B.

**The search execution path exists and was run for real.** The
[full-search driver](../../scripts/stages/stage-1/phase_c2_full_search/autoinit_phase_c2_full_search_driver.py)
does `bind_identities` → `full_joint_search` → `commit_top_k` and **stops**, with
no code path into a behavioural stage. It was executed end to end at toy scale —
real operators, real checkpoints, real reloads, real measurement — which found
and closed a real defect (a `relative_to` that raises when the workdir sits
outside the repository). The behavioural session and the launcher/governance
chain are **owed at authorization time** and deliberately unbuilt: two
authorizations, never one.

**THE BLOCKER IS BUDGET, NOT DESIGN.** A funding decision is required, at the
**standing** beam width 6.

| | expected | ceiling |
| --- | --- | --- |
| full search, **beam 6 — standing design** | `$16.0998` | `$33.1829` |
| behavioural selection (12 probes) | `$20.6926` | `$29.8788` |
| full search, container disk (400 GB) | | `$1.6913` |
| behavioural selection, disk upper bound | | `$1.5229` |
| **complete standing chain, TOTAL** | **`$36.7924`** | **`$66.2759`** |
| remaining headroom | | `$72.1205` |
| **headroom after the chain's total** | | **`$5.8446`** |
| minimum cumulative cap that contains both | | `$364.1554` |
| *(estimate only)* optimized window, not the ceiling | | *`$26.2607` GPU over `1445.54` min* |

**The window above is the CONSERVATIVE one, deliberately.** The measured
component speedups imply `1445.54` bounding minutes and `$27.5992`, and that
figure is recorded — in the pricing record's `optimized_planning_estimate`
block — as an engineering **planning estimate**. Review kept `1826.57` as the
authorization basis for the first optimized formal search: a hard ceiling
derived by component-level extrapolation can under-authorize a run, and an
optimized implementation that finishes early simply spends less than its
ceiling. After that search completes, **its own** per-expansion telemetry
becomes the measured basis and the adjustment retires.

The two ceiling rows above are **GPU runtime only**. The provider bills
Container Disk separately at `$0.10/GB/month`, and this session
provisions 400 GB of it, so a GPU-only ceiling did not cover the
session — and no figure in the record disagreed with any other, which is
why review found it rather than a gate. The GPU rate is re-quoted live;
the storage price is a dated stated basis and
[`provider_storage_pricing.json`](../../configs/shared/infrastructure/provider_storage_pricing.json)
says so in a field a machine reads. The behavioural session's disk term
is **bounded, not derived**: its launcher and provision do not exist yet,
so it is bounded above by the search's own 400 GB and should fall when
that session is bound.

The chain **fits the accounting envelope and is still NOT AUTHORIZED**: the
maintainer raised the cumulative cap to `$370.0000` on 2026-09-17 as an
accounting envelope, explicitly not a spend authorization and not transferable
to C3 or C4. Fitting is not permission.

Stating that minimum is **not** requesting it, and these are **not yet**
funding-decision numbers: the behavioural protocol they price has just been
repaired and is awaiting review.

**Beam 2/3/4 are priced as scientific alternatives, not as cost options.**
Narrowing the beam merely to fit the existing cap is not permitted; the scope was
not shrunk to fit.

**A mean is not doing a bound's job.** The per-probe ceiling rests on the
observed **maxima** from C1 attempt 18's per-probe marker stream — training
spread `1.003×` and is effectively deterministic, scoring spread `1.241×` and is
not, so a named `generation_length_risk` reserve funds a doubling of its observed
maximum for unseen checkpoints.

**A >1-session search is not currently available.** Search state ids are
content-derived, which gives a state an identity — not its bytes. The frozen
Search-1 plan records that the multi-gigabyte search workdir *cannot be relayed
for resume*, so a fresh provider resource must re-derive lost state. No durable
cross-session mechanism was implemented or validated this round, and none was
built: it is a possible future design option and no plan here assumes it.

**Every probe is trained fresh.** The historical-probe-reuse ruling records
`reuse_verified: false` — all eleven examined probes fail
`scoring_contract_matches_live` — so there is no admissible reuse to net off.

**The roadmap is now C1–C4**, and the repeated shape is written down once as a
family-neutral pattern in
[`OPERATOR_PROMOTION_CYCLE.md`](../../docs/stages/stage-1/OPERATOR_PROMOTION_CYCLE.md):
operator R&D → isolation → promotion → full joint re-search → behavioural
selection → new incumbent. C3 is causal-KL ATTENTION isolation on the C2
incumbent and cannot start before C2 names one; C4 is conditional on C3
promoting.

## The state-eval certification — `$0.8446`, and what it did and did not settle

**Closed 2026-09-19.** The full-suite certification review made a launch
precondition. Evidence:
[`validations/state-eval-certification/v1/closeout.json`](../stages/stage-1/phase_c2/validations/state-eval-certification/v1/closeout.json)
· the collected report is in
[`c2_state_eval_cert/runs/c2_state_eval_cert_20260919_s2/artifacts/`](../stages/stage-1/c2_state_eval_cert/runs/c2_state_eval_cert_20260919_s2/artifacts/).

Run on the **complete** frozen suite — 80 items, `74,022` prediction positions,
5 domains, 7 sub-types, 4 declared critical-token classes — with the full
`StateEvaluation` reconstructed under both implementations on **provably
identical** logits (a sha256 per id sequence, checked on every later forward in
any pass).

| predeclared requirement | result |
| --- | --- |
| ranked-objective **absolute** drift `< 1e-5` | **`9.032e-06`** on `worst_domain` — **MET**, `11.1×` below the `1e-4` epsilon |
| identical objective ordering | **MET** |
| identical Pareto front membership and selected ids | **MET** — `[['m0_05'], ['m0_35'], ['m1_0']]` under both |
| identical decisions at the epsilon boundary | **NOT MET** — 2 of 5 cases changed |
| every emitted metric present on both sides | MET |
| identical critical-token position counts | MET, all 6 emitted tags |
| top-1 agreement | drift **exactly `0`** |

**The drift is proportional to the metric, not a fixed offset.** Relative
disagreement is ~`1.7e-05` at every magnitude, so the absolute figure tracks
the value: `9.032e-06` at `m=1.0` where `worst_domain` KL is `0.316`, and
`1.4e-09` at `m=0.05` where it is `0.0008`. What this certifies is the
coefficient; a real candidate's absolute drift depends on how far that
candidate sits from the teacher.

**The two boundary cases that changed are the two closer to the boundary than
the drift.** `at_epsilon` sits at `0` from it and `just_outside_epsilon` at
`1.0e-07`, against a drift of `9.032e-06`. The three cases placed at or beyond
the drift all held — including both placed at exactly `ε ± drift`. Reproduced
at `$0`.

That is **not a finding about the optimization**: any nonzero disagreement
flips a decision for a pair whose gap lies within it of `ε`, including the
float32 noise of one implementation against itself, which this project has
never measured. The requirement as I implemented it was unsatisfiable —
placing a pair `1e-07` outside a boundary and applying a `9e-06` disagreement
must cross it, and at *exactly* `ε` the rule turns on `>` versus `≥` of a
difference floating point does not represent exactly. **I did not re-engineer
the construction or re-run.** The instruction was that an exceeded target stops
the run and the judgment returns to review.

> **What review is being asked:** whether a `9.032e-06` absolute drift is
> acceptable against a `1e-4` epsilon, knowing it can only move a decision for
> candidates whose gap on a ranked objective lies within ~9% of `ε` of the
> boundary, that the real-candidate decisions were identical, and that the
> drift scales with the metric value.

### The 76× does not survive the complete suite

| | old | new | ratio |
| --- | --- | --- | --- |
| whole state-eval pass | `228.7 s` | `86.8 s` | **`2.63×`** |
| the reduction alone | `133.3 s` | `13.3 s` | **`10.06×`** |
| the forward (unchanged) | | `73.6 s` | |

The four-item benchmark measured the new reduction at `0.0246` ms/position and
reported `76.0×`. On the complete suite it is `13.256 s / 74,022 = 0.179`
ms/position — **seven times slower per position** — while the old path
reproduces almost exactly (`1.80` against `1.8699` ms/position). So the honest
full-suite figures are `10.06×` on the reduction and `2.63×` on the pass.

**This is precisely the extrapolation review forbade, and it is why keeping the
conservative `1826.58`-minute window was right**: the planning estimate applied
the `76×` figure to the whole `state_evaluation` phase. Nothing here re-prices
anything — and this pass is not an expansion either, since an expansion
forwards a 596M student where this perturbs the teacher's own logits.

Two subruns, `$0.8446` of a `$1.50` ceiling, both pods provider-confirmed gone,
one billing resource at a time. **s1 failed on my instrumentation and cost
`$0.4925` of evidence**: `--out` defaulted to `None` while the launcher
collects `artifacts/shared/validation` and passes no `--out`, so the run measured all
three candidates and wrote nothing. Its repairs — report on every exit path, a
diagnostic bound that does not divide by a near-zero value, the forward timed
apart from the reduction, and the candidate reusing the reference forward — are
each held by a `$0` test.

## The performance round — `$0.2252`, and the price it moved

**Closed 2026-09-18.** Four candidates, two adopted, one refused on evidence
and one instrumented to a negative finding. **No scientific semantics changed:**
the 578/576 space, beam 6 / warmup 1, both calibration profiles, every
calibration item, the 260-evaluation causal-KL greedy rule, the frozen
`state_eval` suite, the Pareto and ranking policy, Top-5 semantics and the C2c
behavioural protocol are all as they were. Evidence:
[`validations/full-search-performance/v1/closeout.json`](../stages/stage-1/phase_c2/validations/full-search-performance/v1/closeout.json)
· [`analyses/full_search_performance_round.md`](../stages/stage-1/phase_c2/analyses/full_search_performance_round.md).

| candidate | outcome | measured |
| --- | --- | --- |
| **1.** keep the `state_eval` reduction on the card | **ADOPTED** | **`76.0×`** (`1.8699` → `0.0246` ms/position) |
| **2.** DEPTH forward-KL-only hot path | **ADOPTED** | `1.10×` on the scoring loop |
| **3.** reuse reference-side normalization | **NOT ADOPTED** | needs `33.83 GiB` against a `16.91 GiB` constraint |
| **4.** diagnose reference-cache variability | **instrumented only** | `0.013 GiB` reclaimable; cache admits `67/67` |

**What that round measured, and two corrections review made to how it was
read.** Worst **relative** drift `3.03e-05`, on pooled per-item KL over four
calibration items; item ordering identical, top-1 agreement exact, DEPTH's
removal order `[17, 18]` in three independent measurements. That is a valid
**kernel-level** result. It was reported as a decision-level one, twice over:

* **`0.007782` is not the search's decision threshold.** It is C2's pre-B
  numerical-**sensitivity disclosure** trigger — the tightest gap observed
  *between the frozen C candidates* on `worst_domain` — and its own record says
  it is "NOT an estimated noise bound, NOT a measurement of cross-session
  variance, and NOT evidence of numerical determinism". The Pareto decision
  epsilon is **`1e-4` absolute**, per objective. Dividing an absolute gap by a
  *relative* drift also gives a number in no units, so the `257×` was not a
  safety factor.
* **`sqrt(V)·ε` is an error-scale heuristic, not a hard floor.** It is fine for
  setting a tolerance and proves nothing about what agreement is achievable.

The decision-level claim is the
[state-eval certification](../stages/stage-1/phase_c2/validations/state-eval-certification/v1/)'s:
**absolute** drift on the ranked objectives over the complete frozen suite,
against the `1e-4` epsilon, with the Pareto decisions checked directly.

**Candidate 4 refuted its own hypothesis.** It was instrumented to test whether
allocator hoarding explains the historical `2.6 GiB`-free observations. On a
card holding only the teacher there is nothing for `empty_cache()` to return
and the whole cache is admitted, so the answer is **live tensors elsewhere in
the search** — and the measurement has to be taken mid-search, not on a clean
card. **Nothing was flushed and no saving is claimed.** The reference-cache
recompute waste — `182,780` recomputes against `323,180` ablated forwards,
`36.1%` of every forward pass — remains the largest known saving in the search
and is deliberately **not** priced in.

**The cost model was refreshed from the measurement, not from the speedup.**
Each cell is adjusted by the component saving it actually contains, capped at
the phase that saving belongs to — never a ratio applied to a whole cell —
and every input is named in
[`phase_c2_measured_optimization.json`](../stages/stage-1/phase_c2/plans/phase_c2_measured_optimization.json).
DEPTH `36.07` → `30.79` min, the others `3.93` → `1.65` and below. Beam 6 is
unchanged and was never a lever.

**One thing for a reviewer to notice:** the protocol document *embeds its own
cost model*, so re-pricing moved its hash from `26de0bb6` to `d7678d7d`. Exactly
**two** top-level keys differ — `cost_model` and the document's own
`protocol_sha256` — which is `29` changed leaves plus the self-hash. The
science subtree hashes **identically** before and after at
`4897d470eed2b5a3…` — the document with those two keys removed and the rest
canonicalized with sorted keys, so `git show HEAD:<protocol>` against the
working tree reproduces both figures. A document
declared frozen as science should probably not move when a price does; that is
a structural remark, not a change made here.

Three subruns, all on the formal target card, all torn down
provider-confirmed, `$0.2252` of a `$1.50` ceiling — the `$0.90` soft stop was
never reached. Each failure was in the instrumentation rather than in the
optimizations, and each is written down with its root cause.

## Getting here cost three aborted sessions and `$0.1033`

The maintainer decision of 2026-09-17 authorized two formal sessions to establish
B, measure it once on the frozen suite, and compute the preregistered B→C
comparison. **Both were consumed without reaching a rebuild.**

**The retry rule then changed shape.** The decision of 2026-09-16 continued the
work, raised **no** envelope, and prospectively replaced the two-session limit
with a **money** boundary: a fresh formal chain requires
`cumulative completion spend + $1.1950 <= $2.3900`. There is no fixed maximum
attempt number, and an incrementing attempt number is not a scope expansion — a
cheap pre-measurement abort consumes its actual cost and its one-use chain,
nothing more. The ceiling, the `$1.09/h` L40S boundary and every frozen
scientific identity stayed unchanged throughout; the project cap was
`$320.0000` for those attempts and is now `$370.0000`, owned by
`configs/stages/stage-1/phase_c1/authorization.json ::
accepted_pricing.cumulative_cap_usd`. Attempts 7
and 8 both ran under that rule, and it is what let the work finish without
another approval round.

| attempt | where it stopped | cost |
| --- | --- | --- |
| [5](../stages/stage-1/phase_c2_baseline_completion/runs/attempt5/closeout/outcome.json) | the launcher's **first statement**: `claim_output_root` took the stage id positionally where the signature takes `outputs` by keyword. No gate ran, no price was queried, **no provider resource existed**. The chain was consumed anyway — its one-use rule counts the invocation | `$0.0000` |
| [6](../stages/stage-1/phase_c2_baseline_completion/runs/attempt6/closeout/outcome.json) | **10/10 `$0` gates passed** and setup refused at **`ROPE_OK`**, which globs `artifacts/stages/stage-1/*/checkpoint/config.json`. This session stages no checkpoint — it rebuilds B on the pod — so the step had nothing to look at. `SETUP_RC=1`, no driver stage | `$0.0412` |
| [7](../stages/stage-1/phase_c2_baseline_completion/runs/attempt7/closeout/outcome.json) | **10/10 `$0` gates passed twice**, the pod came up and SSH answered — and the **launcher process was killed two minutes in**, by the agent's own blocking tool call. Setup never ran; `stages` is `{}`. The pod outlived its orchestrator and an explicit provider query removed it | `$0.0621` |
| [8](../stages/stage-1/phase_c2_baseline_completion/runs/attempt8/closeout/outcome.json) | **COMPLETE.** `SETUP_RC=0`, driver detached and confirmed by descriptor probe, both stages passed, B rebuilt to its expected digest, measured once, comparison computed. Pod deleted behind its teardown gate | `$0.5872` |

**Attempt 7 was not a repository failure, and recording it as one would hide the
real defect.** Every gate passed, the live price sat exactly on the `$1.09/h`
boundary, the bundle round-tripped to the authorized commit. The launcher was
started from a single tool call that also contained a foreground `sleep`, which
that harness blocks; the call ran to its two-minute timeout and was killed, and
the kill took the whole process tree — the `setsid`-detached launcher included.
**`setsid` defeats a process-*group* signal, not a supervisor that walks
descendants.** Worse, the watchdog was inside the tree it was meant to outlive:
its journal has exactly two polls, `13:10:28Z` and `13:11:29Z`, so the recorded
65.78-minute hard terminate could never fire, and this project has never once
seen the provider's own `--terminate-after` fire either. Attempt 8 starts the
launcher inside a **`tmux`** server — not a descendant of the starting call —
and that call returns immediately. No repository code changed, no gate was added,
and the closure and all six frozen identities are byte-identical.

Attempts 5 and 6 share a different class, and it is the one this repository keeps
paying for: **an inherited declaration rather than an inherited need.** C1
attempt 2 died on that same `ROPE_OK` line for `$0.1013`.

The repair does not drop the marker's job. `transformers` 4.x reads the flat
`rope_theta` where 5.x records the nested one and the two disagree by 500×, so a
loader taking the wrong field would give B a different positional basis and a
silently wrong `state_eval` — the one number the session exists to produce. The
guard **moved to where the artifact exists**: onto the rebuilt B, in the
interpreter that measures it, after materialization and before the measurement,
through the same two helpers the setup step uses. Its reading is carried into the
durable measurement block.

The six identities the decision froze by value are **unchanged**, derived through
the production assembler and now asserted by a regression — the completion
closure moved, as that decision said it would, so a moved closure is no longer
the only visible difference between a permitted repair and a change to closed
science:

| artifact | identity |
| --- | --- |
| frozen candidate side of B→C | [`c2_frozen_comparison_inputs.json`](../stages/stage-1/phase_c2/runs/attempt4/evidence/c2_frozen_comparison_inputs.json) · `55f6677067392fd0…` |
| completion protocol | [`phase_c2_baseline_completion_protocol.json`](../stages/stage-1/phase_c2/plans/phase_c2_baseline_completion_protocol.json) · `9f566eb6f8d71d57…` |
| completion pricing | [`phase_c2_baseline_completion_pricing.json`](../stages/stage-1/phase_c2/plans/phase_c2_baseline_completion_pricing.json) · `dcc64bcf9b3dc9fb…` |
| the reserve defect | [`c2_baseline_reserve_defect.json`](../stages/stage-1/phase_c2/analyses/c2_baseline_reserve_defect.json) · `f389350cca7782ca…` |
| completion executable closure | [`c2_baseline_completion_closure.json`](../stages/stage-1/phase_c2/analyses/c2_baseline_completion_closure.json) — **derived live and expected to move; the digest is pinned there, not restated here** |

The **driver and a thin formal launcher** were repaired against seven execution
defects that would each have surfaced only after B had been rebuilt and measured
— the suite root, an unprimed evaluator, a second teacher, a caller-supplied
search identity, the wrong ranking citation, a nested verdict key, and a record
mutated after its own hash — then against six authorized enforcement repairs,
then against the two failures above. An eighth, a missing `SESSION_KIND` branch
in the shared setup script, would have exited 98 on a billing pod. Every one is
held by a mutation-verified regression, and the chain machinery has now been
executed end to end at `$0`: entry path, all ten gates, closeout.

The authorization is a **distinct type** reporting `authorizes_c2_search1 =
False`, and the two loaders refuse each other's schemas, so a completion grant
cannot buy a beam. The derived closure contains no Search-1 module.

The completion is priced at **`$0.7212` expected and a `$1.1950` hard ceiling**
(39.70 / 65.78 min at `$1.09/h`) — derived from attempt 4's own telemetry, not
from the reserve that failed. **No budget increase is requested**, the rate
boundary is unchanged, and the old Search-1 pricing document is preserved
exactly as the authorization basis attempts 2–4 ran under.

**Attempt 7 runs under the money rule, and it stops at the measurement.** A
failure *before* the durable `baseline_measurement` exists is handled
autonomously — teardown with provider-confirmed zero billing, preserve,
reconcile, diagnose, minimal repair, minimal regression, fresh identity, fresh
chain — for as long as `spend + $1.1950 <= $2.3900` holds, and an identical
unchanged failure is never retried. The instant that measurement exists the
authority inverts: **no GPU remeasurement of B**, no second `state_eval`, and a
downstream comparison failure is repaired at `$0` from the durable measurement
plus the frozen five. `$2.3488` of the `$2.3900` envelope is unspent and that is
still not permission for anything outside this scope.

**One open question belongs to the maintainer.** Cross-session numerical
comparability is preserved structurally — every checkpoint is scored
independently against the original teacher under `RECOMPUTE`, with no
candidate normalized against another — but its *magnitude* is unmeasured: no
state was ever measured twice anywhere in this project, the per-measurement
`runtime` block is empty, and the image name does not pin the host driver
(attempt 3 saw `595.91.07`, attempt 4 `580.126.09`). The five candidates are
separated by 78–1273 epsilons, so the front structure is not balanced at that
scale; the protocol therefore pre-registers a disclosure rule, before B exists,
for any B→C margin at or below the tightest observed gap of `0.007782`.

Attempts 2 and 3 aborted **before** the beam for `$0.0552` and `$0.1674` and
measured nothing; both root causes are repaired and both repairs were confirmed
on real hardware by attempt 4 — setup and stage A passed, and the artifact
collection that raised `ArtifactError` in attempt 3 returned `manifest rc=0`
with all 7 files and `missing: []`.

**C1 is COMPLETE.** Attempt 18 executed the whole frozen protocol — both replay
gates, both arms, six probes trained, six evaluated on the frozen battery — and
the frozen Stage-I rule returned **`GO`** at `$10.2018`, under its own planning
floor. A complete valid verdict ends the round.

| | | owner |
| --- | --- | --- |
| phase | C0 **COMPLETE**. C1 — fixed-path ATTENTION isolation, **CLOSED by a `GO` verdict**. C2 — **CLOSED WITHOUT PROMOTION** (maintainer decision 2026-09-24): Search-1 DONE and FROZEN, the local Search-2 refinement WITHDRAWN, the full joint re-search COMPLETE with an accepted frozen Top-5, screening complete, and all twelve behavioural probes trained and scored — but the confirmation field mixed evaluation-protocol identities, so **no canonical promotion verdict is claimed and no new incumbent is named**. **B, the frozen C1 treatment, remains the accepted incumbent.** C3 (causal-KL isolation) **EXECUTED and returned no result** — nine probes trained, none evaluated, none preserved; the row in the stage ladder owns its state | [`phase_c2/plans/phase_c2_full_search_protocol.json`](../stages/stage-1/phase_c2/plans/phase_c2_full_search_protocol.json) · [`phase_c1/plans/phase_c_roadmap.md`](../stages/stage-1/phase_c1/plans/phase_c_roadmap.md) |
| replay | **MEASURED — 2/2 PASS**, for the third time (attempts 9, 17, 18). Passing replay is not a result: 9 and 17 are **NO DECISION**, pre-treatment aborts that measured no endpoint. Attempt 18 is the only attempt that decided anything | [`attempt18/closeout/outcome.json`](../stages/stage-1/phase_c1/runs/attempt18/closeout/outcome.json) |
| treatment, endpoint | **MEASURED** — six probes trained and six evaluated on the frozen battery; the frozen Stage-I rule returned **`GO`**. Figures in the block below | [`attempt18/evidence/c1_decision.json`](../stages/stage-1/phase_c1/runs/attempt18/evidence/c1_decision.json) |
| launch chain | **every C2 chain is consumed and nothing is prepared** — Search-1 attempts 1–4, baseline completion 5–8, and behavioural 1–14. **No C2 chain may be built:** the stage is closed and no further C2 scientific spend is authorized. No further C1 attempt is authorized or prepared either; a complete verdict ended that round. The **C3 batching-adoption pilot is authorized** (`$5.00` all-in) but has no readiness record, authorization document or bundle yet; **formal C3 has no chain of any kind** | [`phase_c2_baseline_completion/runs/attempt8/governance/`](../stages/stage-1/phase_c2_baseline_completion/runs/attempt8/governance/) |
| last attempt | **behavioural attempt14 — COMPLETE, `$2.0670`.** It reconstructed probe 11's evaluation for the P4 repair and reproduced the terminal state with a recorded two-prompt discrepancy, which is preserved rather than resolved. It also left a pod billing ~116 min behind a blocked artifact gate; that defect is repaired and accounted as PHB-HA-026/027 | [`attempt8/closeout/outcome.json`](../stages/stage-1/phase_c2_baseline_completion/runs/attempt8/closeout/outcome.json) |
| blocker | **NOTHING IS BLOCKED.** C2 is **CLOSED WITHOUT PROMOTION**: no probes owed, no canonical verdict claimed, no new incumbent, **B stands by absence of a valid challenger**, no C2 launch prepared, and **no further C2 scientific spend authorized** — remaining allowance under the `$25.00` stage envelope or the `$42.0000` campaign ceiling is not permission. **Formal C3 is FUNDED** by the 2026-09-28 amendment (project cap `$400.0000`, per-session envelope `$30.0000`, formal allowance `$55.0000`) and its 3-arm/9-probe design is preregistered and hash-bound; the envelope is not the grant, and C3's one-use authorization takes the ceiling **derived from live `securePrice` at issuance**. All three C3 engineering pilots are closed and are not formal C3 | [`budget.md`](../budget.md) · [`c3_preregistration.json`](../stages/stage-1/phase_c3/plans/c3_preregistration.json) |
| spend | owned by the budget block below | [`budget.md`](../budget.md) |

## C3 — the operator, the pilots, and the formal run

**Formal C3 has now executed and is stopped without a result** — see
[Nine probes trained, no result](#nine-probes-trained-no-result) at the end
of this section, which is the part a reader wants first. Everything before
it is the engineering that got there: the operator-topology refactor, the
batch-invariance investigation and the three adoption pilots. Those were
written while C3 had not yet started and are kept as they were measured.

**Branch `review/c3-operator-batching`.** `main` was `ab53ba14` when this
section was written.

**What the branch contains.** The operator-topology migration
(`operators/{attention/gqa,ffn/dense,width/residual,depth,composite}`) and
calibration micro-batching, delivered as one refactor. Batch size is a
**runtime** input — `ExecutionConfig`, threaded through `OperatorContext` and
never hashed — so it cannot enter a state identity. `batch_size=1` is
bit-identical to the pre-refactor path for all six operators. Every
initialization-side KL over variable-length items goes through one masked
batched per-item reduction, `forward_kl_mean_batch`; a pooled
`sum(KL*mask)/sum(mask)` is a token-weighted batch mean, is a different
objective, and is refused by test.

**The a4 CUDA finding was returned to review as insufficiently attributed.**
Four subruns totalling `$0.0822` produced a headline — a batched forward
differing from a solo one by `4.88e-02` relative on the logits in bf16, with
FFN top-k selection moving in 26 of 28 layers — and the maintainer rejected the
attribution on 2026-09-26. Two reasons, both accepted: the decisive numbers
came from ad-hoc scripts rather than a committed executable, and the
environment was unpinned. The record is **kept unchanged** as history:
[`finding.json`](../stages/stage-1/phase_c3/validations/batching-refactor-cuda/v1/finding.json).

**Nothing was applied in response to it.** `DEFAULT_MICRO_BATCH_SIZE` is still
`4`; state identity semantics are unchanged; no operator definition, seed or
recipe moved.

**This repository contains FOUR runtimes, and which one a number came from is
the point.** The formal operator search and every recovery probe execute under
`/opt/train` — python 3.12, **torch 2.11.0+cu128, transformers 5.13.1**,
installed offline from the relay wheelhouse
(`POD_IMAGE['remote_python']`, and C1 attempts 17/18 evidence). Rollout runs in
a deliberately separate `/opt/vllm` at torch 2.13.0+cu130 / transformers 5.15.0
— `continuation_b/runs/attempt5/continuation_evidence.json` shows both inside
one formal run. The engineering CUDA validations run the image's own python at
**torch 2.9.1+cu130 / transformers 5.17.0** (`c2_full_search_cuda`,
`c2_full_search_perf`). The rejected a4 run used a fourth: image `1.0.3-cu1281`,
torch 2.9.1+cu128, and `pip install transformers` with no version pin.

**The root-cause investigation is the current work.** Ceiling **`$3.00`
cumulative, inheriting the `$0.0822`** already spent; `$2.9178` remains and no
part of it is C3's envelope. Its executable is
`scripts/shared/validation/batch_invariance_diagnostic.py`, and the point of it is
that every number a conclusion rests on is emitted by that file: the verdict is
COMPUTED by `derive_conclusion()` from the stage outputs rather than written
beside them, and that function is tabled and mutation-checked in
`scripts/stages/stage-1/phase_c3/tests/test_batch_invariance_conclusion.py`. Records:
[`scope.json`](../stages/stage-1/phase_c3/investigations/batch-invariance-root-cause/v1/scope.json),
[`authorization.json`](../stages/stage-1/phase_c3/investigations/batch-invariance-root-cause/v1/authorization.json),
[`campaign.json`](../stages/stage-1/phase_c3/investigations/batch-invariance-root-cause/v1/campaign.json).

**Five `$0` CPU rehearsals ran the real executable before any pod existed**, and
found five defects in it — two of them verdict defects that would have been
paid for. The largest: `derive_conclusion` read "not every backend diverges" as
"some backend is exact", and returned locus `attention_backend_kernel` for a run
in which nothing diverged at all.

**The measurement was made: six reports, one L40S, `$0.1694`, 9.2 minutes.**
Attempt `bi_20260926_d3`, pod `hdwsp4btdq5t1n`, teardown provider-confirmed, all
six from ONE executable (`6f096fc5…`). It follows `d2`, which answered the root
cause on four reports for `$0.1005` and whose numbers `d3` reproduces — a
cross-session check that cost `$0.10` and was worth it. Cumulative diagnostic
spend `$0.4006` of `$3.00`. Owner:
[`finding.json`](../stages/stage-1/phase_c3/investigations/batch-invariance-root-cause/v1/finding.json),
**derived** by `scripts/shared/validation/batch_invariance_finding.py` from the four
raw reports in
[`evidence/`](../stages/stage-1/phase_c3/investigations/batch-invariance-root-cause/v1/evidence/),
not typed.

**Verdict: the a4 finding is CONFIRMED in substance and its cause is
relocated.** On the a4 checkpoint under the pinned science runtime, FFN top-k
selection moves in **25–26 of 28 layers at every keep ratio and every micro
batch size** — a4 reported 22–27 of 28 across the same four ratios. On the
**parent**, which is what C3's operators actually calibrate on, it is worse:
**32–36 of 36**.

**It is not a subsample artefact, and the prediction that said so was half
wrong.** Those numbers read 8 of the mixture's 67 items, so a prediction was
recorded and committed BEFORE the check
([`fullmix_prediction.json`](../stages/stage-1/phase_c3/investigations/batch-invariance-root-cause/v1/fullmix_prediction.json)):
the relative drift should fall by roughly `sqrt(8) ≈ 2.8×`, and the selection
should still move. At all 67 items (59,830 tokens):

| | drift at bs=4 | fell by | layers moved, keep 0.50 |
| --- | --- | --- | --- |
| parent | `1.094e-03` → `4.183e-04` | **2.62×** | 34/36 → **34/36** |
| a4 596M | `3.932e-02` → `2.824e-03` | **13.92×** | 26/28 → **21/28** |

The `2–4×` prediction holds for the parent and is **wrong by 3.5× for the
596M** — recorded as a miss rather than reinterpreted. The consequence claim
survives on both: the minimum relative cutoff margin also grew (`1.9e-07` →
`2.6e-06` on the parent), and the drift still exceeds it by two orders of
magnitude.

**The cause is a shape-dependent GEMM, not attention, not masking, not the
operator code, and not the dtype alone.** Only some projections move, and what
separates them is the reduction depth over the output width, `K/N` — the
split-K signature:

| | exact, `K/N` | shape-dependent, `K/N` |
| --- | --- | --- |
| parent | q `0.63`, gate `0.26`, up `0.26`, lm_head `0.017` | k `2.5`, v `2.5`, attn_out `1.6`, ffn_out `3.8` |
| 596M | q `0.5`, k `1.0`, v `1.0`, gate `0.33`, up `0.33`, lm_head `0.0067` | attn_out `2.0`, ffn_out `3.0` |

Every bit-identical projection has `K/N ≤ 1.0`; every divergent one `≥ 1.6`.
The separation is clean in all four reports.

**It reproduces exactly across pods.** The four labels `d2` and `d3` share
agree to every digit on two different pods hours apart — `A_vs_E` relative
`1.218718e-02` both times on the parent, the same 34 of 36 layers, the same
statistic drift, the same locus. Within-run repeatability was already
bit-identical; this is the stronger claim, and it is what makes "deterministic
divergence" a fair description rather than a contradiction.

**Four things it is NOT**, each measured rather than argued:

* **not nondeterminism** — each shape repeats itself bit-identically, 3×;
* **not cross-row contamination** — the focal row is *exactly* independent of
  neighbour token content (`C_vs_D` bitwise identical), and an all-ones mask
  changes nothing (`A_vs_B` identical). Batching changes the schedule, not the
  arithmetic's inputs;
* **not attention** — every backend diverges and none is exact (eager, sdpa,
  sdpa:MATH, sdpa:CUDNN). On Qwen3's GQA with a mask, SDPA falls back to math
  anyway: flash, memory-efficient and cuDNN all report themselves disabled;
* **not the collector's accumulation order** — re-summing the *same* captured
  activations in both groupings drifts by exactly `0.000e+00`. The forward
  moved; the float64 accumulator did not.

**The dtype is the scale, not the cause.** float32 has the *same* shape-dependent
GEMM — `fp32_gemm_also_shape_dependent` is `true` in all four reports — but the
logit-level magnitude is `876×` to `28,044×` smaller. So "that is the dtype
through 28 layers" was the wrong reading of the right observation.
`torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False`
does **not** remove it either, and on the parent it made the logit `max_abs`
*worse* (`1.88 → 2.61`).

**The runtime was not the explanation.** torch `2.11.0+cu128` (science) and
`2.9.1+cu130` (engineering) give the same answer on the same checkpoint: 26
layers moved either way, statistic drift `3.374e-02` vs `3.349e-02`. Pinning the
environment was the right thing to demand and it changed nothing.

**`batch_size=1` with no padding is exactly bit-identical, in every sweep.**
That is why the pre-refactor code was reproducible: it always put one item in a
forward. The refactor did not introduce this — it made the execution shape a
variable, and this property was already there.

### The split-K causal control — the intervention that had never been run

**Review found a material defect in the diagnostic, and it is mine.**
`torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False` does
**not** disable split-K. torch's parser is explicit — `if isinstance(value, bool):
return value, True` — so the boolean form turns off reduced-precision
accumulation and leaves `allow_splitk = True`. Only the tuple form reaches the
second flag. My stage called itself "turn off bf16 split-k reduction" and its
`_reading` said the knob did not remove the divergence, a conclusion drawn at
the LOGIT level while the per-projection table underneath already showed
`attn_out` and `ffn_out` going **bit-exact** under the boolean and k/v halving.
I reported the summary and missed my own data.

**The three states are now named** so the ambiguity cannot recur: `default`,
`reduced_precision_off_splitk_on` (what actually ran), and
`reduced_precision_off_splitk_off`. Historical reports are unchanged.

**Two facts the runtime supplied, not my reading of it:**

* torch **2.9.1+cu130 cannot express the tuple at all** —
  `set_allow_bf16_reduction_cublas expects a bool`. Recorded UNSUPPORTED.
* torch **2.11.0+cu128 accepts `(False, False)` at the setter and refuses at
  the first GEMM** — `allow_splitk=False requires the cuBLASLt backend`, raised
  inside `F.linear`. Attempt `bi_20260926_d4` (`$0.0934`) lost four stages to
  this because `supported` meant "setattr returned".

**Three repairs, and the third is the one that matters scientifically.**
`supported` now means a real bf16 GEMM executed under the policy. The BLAS
library is selected explicitly and its readback checked, because
`preferred_blas_library` can accept a name and leave the backend where it was.
And a **fourth control**, `cublaslt_defaults`, isolates the backend switch
alone — `allow_splitk=False` requires cuBLASLt, so the intervention changes two
things, and without that control an improvement could not be attributed to
either. `improvement_attributable_to` is a derived field for exactly that.

**The control ran, and the answer is SPLIT_K_PARTIAL.** Derived by
`batch_invariance_finding.py` into
[`splitk_finding.json`](../stages/stage-1/phase_c3/investigations/batch-invariance-root-cause/v1/splitk_finding.json)
from five reports across three pods (`d4` `$0.0934`, `d5` `$0.1543`, `d6`
`$0.0424`).

**Fixed — every bare GEMM becomes bit-exact**, and the fourth control was
needed to say why. On the parent the two changes repair **disjoint** sets:

| control | BLAS | split-K | still shape-dependent |
| --- | --- | --- | --- |
| default | cuBLAS | on | attn_out, ffn_out, k, v |
| reduced-precision off | cuBLAS | on | k, v |
| cuBLASLt alone | cuBLASLt | on | attn_out, ffn_out |
| **both off** | **cuBLASLt** | **off** | **none** |

On the 596M the backend alone suffices. So neither "split-K was the cause" nor
"cuBLASLt was the cause" is right on its own, and the derived field reads
`both_changes_are_needed_and_repair_disjoint_sets`.

**Not fixed, and one of these is disqualifying.** The **historical solo output
changes** under the new policy — `max_abs 1.812` on the parent, argmax
`0.9873`. That is the condition the review named: batch and solo agreeing at a
*third* value is not invariance. FFN selection still moves **31 of 36** layers
(from 34). And batching buys nothing on this workload anyway: `bs=4` runs at
`0.946×` the speed of `bs=1` for the statistics collector, while split-K-off
itself costs only `1.005×`.

**ATTENTION was never the problem** — 0 of 28 layers on the 596M, 1–2 of 36 on
the parent, at every control including the default.

**The residual is the PADDING path, and it enters inside attention.** Under
split-K off on the parent: mask presence exact, neighbour content exact,
**equal-length batch now bit-identical to solo**, ragged padded batch still
`2.312`. The first divergent tap of 362 is **`L00.out.attn_out`** — the q, k
and v projections are exact, so the difference is introduced by the attention
computation over a padded width, not by any linear. On the 596M the
equal-length batch is not yet exact either, so its residual is
`batch_dimension_and_padding`.

**API facts, from the runtimes rather than from reading them.** torch
`2.11.0+cu128` accepts the tuple and exposes a readable `..._split_k`, but
`allow_splitk=False` **requires the cuBLASLt backend** — it accepts at the
setter and raises inside `F.linear`, which is why every policy here is proved
by running a real bf16 GEMM under it. torch `2.9.1+cu130` cannot express the
tuple at all: `set_allow_bf16_reduction_cublas expects a bool`. Recorded
UNSUPPORTED.

### Parallel independent B=1 item forwards — EXACT, and no faster

**A different architecture from padded tensor batching**, and the distinction
is the point: each item is presented to the model as `[1, T_i]` exactly as it
was historically — no padding, no batch dimension, the same attention path, the
**historical** numerical policy with no split-K intervention. Only the schedule
changes: N forwards submitted to N CUDA streams, one synchronize.

**Verdict `PARALLEL_B1_EXACT_BUT_NO_SPEEDUP`, on both objects**
(`bi_20260926_d7`, pod `y1rg8rsl4qy4lp`, `$0.0412`, 26 s of compute).

The scientific requirement passes completely:

| check | parent 4B | 596M |
| --- | --- | --- |
| logits vs sequential B=1 | **bitwise identical**, `max_abs 0.000e+00` | **bitwise identical** |
| 3 parallel waves repeat | bitwise | bitwise |
| identity / reversed / rotated stream assignment | all bitwise | all bitwise |
| causal KL vs scalar oracle | `1.101e-07` rel, inside the `1e-6` bound | `1.084e-08` |
| causal-KL item ranking | identical | identical |

The causal-KL bar is the reducer's own validated contract rather than
bitwise — that comparison is the scalar oracle against the batched reducer, two
reductions of the same logits, and the bound was declared before the run. The
**forwards** are what must be bitwise, and they are.

**But concurrency buys nothing here.** Best speedup `1.034×` on the parent and
`1.053×` on the 596M, against a `1.10×` bar declared before the measurement:

| concurrency | parent seq → par | 596M seq → par |
| --- | --- | --- |
| 1 | `0.0412 → 0.0435` (`0.947×`) | `0.0299 → 0.0399` (`0.750×`) |
| 2 | `0.0792 → 0.0779` (`1.018×`) | `0.0619 → 0.0587` (`1.053×`) |
| 4 | `0.1615 → 0.1562` (`1.034×`) | `0.1198 → 0.1190` (`1.007×`) |
| 8 | — | `0.2356 → 0.2471` (`0.953×`) |

Peak VRAM rises modestly: parent `8.13 → 8.96 GiB` at c=4, 596M `2.59 → 3.54`
at c=8. The likely mechanism is simply that a 4B forward already saturates the
L40S, so concurrent streams find no idle SMs — there is nothing to overlap.

**Scope, so this is not over-read:** the throughput figures are for **plain
forwards only**. The real calibration workload also carries the float64
`residual_sqsum` accumulation, which is not in this measurement. Phase 3 (the
statistics path with per-item buffers merged in item order) was **not built** —
the review's own outcome for this result is to return with the throughput
evidence and decide whether the concurrency machinery is worth retaining.

**What it means for C3, stated but NOT acted on.** Operators whose output is a
dense top-k over activation statistics are not reproducible across
`micro_batch_size` on this hardware in bf16, and `DEFAULT_MICRO_BATCH_SIZE` is
`4`. The causal-KL scorer is affected more mildly — the mean moves `0.14%`–`0.43%`
on the parent because both sides share a batch composition and the perturbation
largely cancels — but the per-item **ranking is not preserved**. Nothing here
has been changed in response: no default, no identity semantics, no operator
definition. That is a maintainer decision.

**Two corrections to the previous round's report.** It claimed `0` new failing
nodeids against `ab53ba14`; there were **three**, all found here and all now
fixed: `test_every_pod_script_is_classified` (two new `scripts/pod` entries
never catalogued) and two budget-snapshot tests left stale by the `$0.0822`
booking.

**And a correction to my own correction.** I wrote that the `torch 2.9.1+cu130 /
transformers 5.17.0` pair named in the investigation brief did not describe the
formal environment. That is true, but I first reported finding no record of
transformers 5.17.0 at all, and there is one: it is exactly what the
`c2_full_search_cuda` and `c2_full_search_perf` engineering validations ran
under. An a4-style CUDA validation is that kind of session, so naming that
runtime was reasonable — it is simply not the one the operator search executes
in. Both were measured here, and they agree.

### The C3 batching-adoption pilot: implemented, priced, NOT launched

The acceptance question moved, by maintainer decision: not *does padded
batching reproduce every top-k choice* but *is the B4 causal scorer materially
faster while producing a practically equivalent downstream model after frozen
recovery*. Two arms differing in one config value.

**`attention.causal_kl_v1` exists** at
[`operators/attention/gqa/causal_kl.py`](../../src/aadistill/initialization/operators/attention/gqa/causal_kl.py).
Each query head is scored by one-shot causal ablation — forward KL of the
parent against the parent with that head's `o_proj` column block zeroed,
aggregated domain-balanced exactly as DEPTH aggregates — then the shared
per-GQA-group top-k selects. One shot, no rescoring, no joint search.

Three properties are load-bearing and each is tested by execution, not
assertion:

* **zeroing the columns equals deleting the head, bit-for-bit.** Checked
  against an independent deletion mechanism (zeroing the head's *input* to
  `o_proj`), because the same mechanism twice would be a tautology. The
  columns are restored in a `finally`, and a full scoring run leaves every
  parameter of the model it was handed unchanged.
* **the batch size is hashed, not runtime.** Alone among the operators it
  reads `calibration_forward_batch_size` from its own step config and never
  `ctx.execution` — an AST check enforces that the source cannot mention
  `micro_batch_size`. An undeclared batch size is `1`, never the
  process-wide default of `4`.
* **it joins nothing by being imported.** Absent from `BUILTIN_OPERATORS`,
  registered only by an explicit `register()`, and the regenerated C1
  executable closure still names 105 files without it.

**The prefix had two real defects, both found by the maintainer and both
fixed.** `prefix_steps()` gave all three pre-ATTENTION operators
`calib.domain_balanced@v1`; WIDTH actually ran against
`calib.reasoning_heavy@v2`, so the replay would have reconstructed a
*different* parent — refused by the digest gate, but only after paying for the
replay. And `step_operator_config` let a step override `n_calibration_items`,
which would have PLANNED an operator against 8 items while EXECUTING it
against 67; it now fails closed, and the test that had blessed the override is
reversed.

**The B=1 pin is now proved by running the pilot's own path.** `replay_prefix`
is the single function that materializes anything for this pilot, it takes no
`execution` parameter, and the evidence reads the batch size each prefix
operator *recorded* after a real toy execution. The earlier version asserted
that a call it had just written passed a `1`, which a pilot that forgot the
argument entirely would also have passed.

**Pricing is conservative and arm-identical**, derived by
[`phase_c3/pricing.py`](../../scripts/stages/stage-1/phase_c3/pricing.py) from the
frozen mixture through the real loader and the real grouper:

| | groups | item-forward equiv. | physical invocations | padded positions | pad/valid |
| --- | --- | --- | --- | --- | --- |
| B1 | 67 | 60,099 | 60,099 | 0 | 0.0000 |
| B4 | 17 | 60,099 | 15,249 | 21,978 | 0.3673 |

67 items, 59,830 valid tokens, 28 layers x 32 heads = 896 ablations plus one
reference. `operator_cost` cannot price the two arms differently — it has no
config parameter — so ~1130 GPU-seconds per arm, about `$0.68` for both at an
*estimated* `$1.09/h`. **That is not a quote**; the live `securePrice` is
re-queried immediately before acquisition, and
`L40S_MEASURED.price_per_hour_usd = $0.99` is historical profile metadata that
must never be used as one.

**The padding overhead is the pilot's most useful pre-run number.** B4
computes 36.7% more token-positions than B1. A 1.25x speedup gate is therefore
asking the packing to win back that overhead *and* a quarter again — which is
exactly why the gate was predeclared rather than chosen afterwards.

**It is visible and stoppable.** 897 corpus passes is tens of minutes to
hours, and the first version had neither a progress line nor a deadline check
— the pair whose absence let `depth.causal_kl_greedy_v1` run 10.78 h against a
3.0 h budget, silent for 10 h 47 m. One line and one `ctx.deadline.check()`
per (group, layer): 28 per group rather than 896. A stop names the group, the
layer and the forwards completed, and — tested by stopping it — leaves every
parameter of the model it was handed unchanged.

### The pilot RAN, and B4 is slower: `B4_NOT_WORTH_ADOPTION_PILOT`

**Measured 2026-09-27, `c3pilot_20260927_a5`, `$2.1113`, pod `m8t9tf8ftqlmh3`.**
Owner: [`result.json`](../stages/stage-1/phase_c3/pilots/batching-adoption/v1/result.json).

|  | scorer | physical invocations | item-forward equiv. | padded positions | peak VRAM |
| --- | --- | --- | --- | --- | --- |
| causal-B1 | **2190.2 s** | 60,099 | 60,099 | 0 | 3.94 GiB |
| causal-B4 | **3187.2 s** | 15,249 | 60,099 | 21,978 | 11.76 GiB |

**Speedup 0.6872× against a predeclared 1.25× gate**, so the gate is not met
and no recovery was triggered — the speed gate is first, and that ordering was
frozen before either clock was read. Issuing a quarter of the kernel launches
did not make it faster: the pre-run derivation had already shown this protocol
computes **36.7% more token-positions** than B1 on this mixture, and the
measured penalty exceeds even that.

**WHAT THIS DOES AND DOES NOT ESTABLISH.** The measured protocol was
`batch_size=4` **and** original frozen item order **and** consecutive grouping
**and** right padding to each group's longest item — four things varied at
once. The verdict belongs to that protocol. It does **not** establish that
padded model batching is unhelpful in general: the generic batcher states
plainly that it never sorts by length, so a smaller batch with deterministic
length-aware packing is an obvious degree of freedom that has not been
measured. That is what the packing-optimization pilot below tests.

**The frozen parent reproduced exactly, twice.** One replay per pilot, at B=1:
DEPTH 1225.9 s, FFN 45.2 s, RESIDUAL_WIDTH 34.0 s → `eea90c91346a0745…` in
22.1 min, and again on attempt a4 in 21.5 min. Both arms re-identified that
one checkpoint from disk before scoring (`premise: verified`). This is the
first time this tree has been shown to reconstruct the C1 pre-ATTENTION parent
bit-for-bit.

**The head maps do differ, and far less than the layer count suggests:**

```text
layers          5 / 28        <- the number that overstates
GQA groups     16 / 224
retained slots 16 / 448       = 3.57%
```

All 16 changed selections are "wide" crossings, but the margins are small in
absolute terms (1.94e-06 … 6.76e-03) and 15 of the 16 sit in layers 1–4.
Rank correlation is 0.981 overall (per-layer min 0.793); score drift has
abs_max 0.284 with a median relative drift of 0.24% and a p95 of 27.5%. **This
is descriptive only** — the pilot may not and does not produce a GO/NO_GO, a
confidence interval or an incumbent.

**Four attempts preceded it, all engineering, all repaired, each caught
earlier than the last:** a1 `$0.7209` (staged one of the two calibration
mixtures; found 24 min in at WIDTH), a2 `$0.0000` (provider capacity — and my
pod-id regex matched the word `specifications` out of the refusal), a3
`$0.0391` (`ssh` ate the push list; **a1's repair caught a1's failure in 2
minutes instead of 24**), a4 `$0.4765` (the prefix reproduced `eea90c91…`,
then the parent loaded on cpu against a `cuda:0` path — the CPU-rehearsal
blind spot). Every pod torn down and confirmed.

**Pilot spend `$3.3478` of the `$5.00` ceiling. Project `$346.0499` of
`$370.00`.**

**Formal C3 was NOT STARTED and had no frozen seed set when this pilot ran.** Both changed afterwards: the 3-arm design was preregistered with three mechanical seeds, and the 2026-09-28 amendment funded it. The old `$25.00` envelope was never current permission and still is not. The pilot seed
`1139220455` is pilot-only.

### The packing-optimization pilot: the screen is measured, the full scorer is not funded

**Measured 2026-09-27, `c3pack_20260927_b2`.** Owner:
[`screen_result.json`](../stages/stage-1/phase_c3/pilots/packing-optimization/v1/screen_result.json).

The previous pilot's verdict was about ONE protocol. `micro_batches` states
plainly that it never sorts by length, so consecutive B4 paid 36.73% padding.
The `$0` table said sorting would fix most of that, and the screen measured
what it buys — 67 items, 32 heads, layers `[0, 13, 27]`:

|    | B | packing | wall | invocations | valid pos/s | peak VRAM | vs P0 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P0 | 1 | original | 292.5 s | 6,499 | 19,633 | 3.94 GiB | 1.000 |
| P1 | 2 | original | 289.3 s | 3,298 | 19,852 | 6.55 GiB | **1.011** |
| P2 | 2 | sorted | 252.6 s | 3,298 | 22,737 | 6.53 GiB | **1.158** |
| P3 | 4 | sorted | 250.7 s | 1,649 | 22,912 | 11.30 GiB | **1.167** |

**Packing buys the speed; batch size alone does not.** P1 and P2 issue the
same 3,298 invocations over the same items and differ only in which items
share a forward: 1.011× against 1.158×. And **B4 failed on its packing, not
its batch size** — P3 is 1.167× faster where consecutive B4 measured 0.687×.

P3 advances the 1.10× screen gate, by wall time alone. **That is not the
adoption gate**: 1.25× on the full 28-layer scorer remains unmeasured.

**The ±5% comparability rule fired.** This session's P0 is 1.2467× the scaled
prior full B1, so the prior may not serve as the reference and the chain needs
**two** full scorers, a fresh B1 and the candidate.

**STOPPED under §18.** Ceiling `$3.00`, spent `$1.2760`, `$1.6240` after the
teardown reserve = 89 min at `$1.09/h`. The chain needs 100–109 min. Running
only the candidate would be dropping the fresh B1 the comparability rule
requires, so the pilot stops rather than silently dropping it.

Three subruns: b1 `$0.0000` (the launcher asked its own driver for a mode
that lived in the other driver; fail-closed, no pod), b2 `$0.7897` (parent
verified a third time, screen complete, then the full scorer hit the *same*
unprepared-items line the screen had hit earlier in the session — one fix,
one call site, and the toy path supplies its own items so the real branch
never ran), b3 `$0.4863` (the toy preflight hung for 23+ minutes against 16 s
on the batching pilot's pod, and was unbounded; terminated by removing the
pod). All torn down, provider confirms **pods 0, volumes 0**.

**To resume**, a new ceiling of about `$2.00` covers the parent replay and
both full scorers. The measured screen is reusable — pushable with
`SCREEN_FROM`, sha256 recorded — so it is not re-paid for. Three repairs are
required first: bound the preflight, run it on `cuda:0` or pin its thread
count from the cgroup quota, and stream its output.

### Packing v2: `PACKED_BATCH_NOT_WORTH_ADOPTION` at 1.1884×

**Measured 2026-09-27, `c3pack2_20260927_v6`, `$2.6378`.** Owner:
[`v2/result.json`](../stages/stage-1/phase_c3/pilots/packing-optimization/v2/result.json).

The counterbalanced screen — round A `R0→R2→R3→R4`, round B its exact
reverse, selection on the pooled sum:

|    | round A | round B | pooled | var | vs R0 | peak VRAM | inv |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R0 B1 orig | 293.33 s | 293.18 s | 586.509 s | 0.05% | 1.000 | 3.94 GiB | 6,499 |
| R2 B2 sort | 252.92 s | 252.61 s | 505.523 s | 0.12% | 1.160 | 6.53 GiB | 3,298 |
| **R3 B3 sort** | 246.33 s | 246.23 s | **492.553 s** | 0.04% | **1.191** | 9.12 GiB | 2,231 |
| R4 B4 sort | 250.41 s | 250.61 s | 501.018 s | 0.08% | 1.171 | 11.30 GiB | 1,649 |

**B3 wins, and it had never been measured.** v1's single pass put R4
marginally ahead; pooling reorders them. R3 is fastest *and* lower-memory
than R4, so the near-tie rule confirms the choice rather than overriding it.

**Position was not the confound.** Variation is 0.04–0.12% everywhere, and
R4 ran position 4 then position 1 for 250.41 s and 250.61 s. On this card
position is worth ~0.1%, so v1's 0.76% gap was real but small —
counterbalancing did not correct a bias, it produced a clean enough number
to reorder two genuinely close candidates.

**The full pair:** fresh full B1 **2720.66 s**, R3 **2289.37 s** →
**1.1884×** against the 1.25× gate. **Not adopted.** No structural
comparison (the gate did not clear) and no recovery (not authorized in v2);
the pilot seed `1139220455` remains unconsumed.

**Two things the protocol earned:**

* **The ±5% comparability rule changed the sign of the answer.** The fresh
  B1 measured 2720.66 s against the prior session's 2190.17 s — 1.242×,
  matching the 1.2467× v1 predicted. The stale reference would have given
  `2190.17/2289.37 = 0.957×`, reporting the candidate as *slower*. The rule
  did not tighten a number; it prevented a wrong conclusion in the opposite
  direction.
* **The three-layer screen predicted the full scorer to 0.2%** — 1.1908×
  against 1.1884×. A cheap screen over all items and all heads is a very
  good predictor of the full ratio on this workload.

**So: length-aware packing is worth about 19% of a full causal-KL scorer.**
Real, reproducible across two sessions, and below the threshold set for
adopting it.

Campaign `$2.7048` of `$4.00`; project `$350.0307` of `$370.00`. Six
acquisition attempts: four L40S capacity refusals at `$0.00`, one `$0.067`
where the repaired preflight caught a toy root on the wrong device in five
seconds, then this one. All torn down, provider confirms **pods 0,
volumes 0**.

### Nine probes trained, no result

**The headline.** `attempt66`, on secure **L40S**, 12.5 hours, **`$13.67`**.
Stages B, C, D, E, F and G all passed — including **both** frozen digest
gates — and **all nine formal recovery probes trained**. Then stage H exited
2 before evaluating any of them, and the nine trained checkpoints were lost.
So C3 has a complete trained matrix, **zero** evaluations and **zero**
surviving weights, and **no C3 verdict is claimed**.

```text
B  teacher fetch + verify      PASS   3 shards
C  register operator           PASS   both experimental implementations
D  replay parent               PASS   reproduced eea90c91…
E  replay incumbent B          PASS   reproduced 53e30566…
F  materialize arms            PASS   three initializations, built once each
G  recovery probes             PASS   9 of 9 trained
H  evaluate                    FAIL   argparse exit 2, nothing evaluated
```

**Stage H, in full:**

```text
score_c1_confirmation.py: error: argument --arm: invalid choice:
'A_incumbent' (choose from 'incumbent', 'treatment')
```

The same C1-constant class as every earlier defect, in the one place the
static checks could not reach: an argparse `choices` constraint inside a
**separate script** the driver shells out to. The driver passed C3's arm id;
the scorer accepted C1's two role names. Nothing in the driver's imports,
names or digests can see another process's parser.

**Repaired — on the caller's side, after I first repaired the wrong file.**
My first fix widened the scorer's `--arm` to accept any label. That was
wrong: `score_c1_confirmation.py` is named by **C1's frozen executable
closure and its execution preregistration**, and by C3's closure and
C2-behavioural's grant proposal. Editing it moved a digest a **completed GO
experiment** binds, and the closeout suite went from 11 failures to 23 —
thirteen new ones, the whole candidate/closure/preregistration family,
every one caused by that edit. The scorer is restored byte for byte.

The repair now lives where C3 owns it: **the driver no longer passes
`--arm` at all.** That flag's vocabulary is C1's two *roles*; C3 has three
*arms*. C3 needs nothing from it — `--label` is the probe id, which carries
the arm, and the driver keys `(arm, seed)` off the **training** record,
never off the scorer's output.

**The gate that should have caught it already existed.** The driver has a
`scorer_preflight` stage. It passed on attempt66. It sent **four** flags
where the real stage-H call sent **eight** — and a flag the preflight never
sends is a flag it cannot prove the scorer accepts. That is the actual
defect: not a missing gate, a gate supplying its own inputs. It now sends
every flag the real call sends and fails loudly on argparse exit 2
specifically. Verified by running the repaired command for real against the
frozen battery: exit 1, reaches `no generations for [...]`, zero argparse
errors.

Two `$0` checks added: no call site may pass `--arm`, and the preflight's
flag set must be a **superset** of the real call's. Both by AST over every
call site — the driver invokes the scorer twice, and an index-based slice
grabbed the preflight one. This does **not** authorize a rerun; it means the
next authorized attempt does not buy this defect again.

**The checkpoints.** All nine durability uploads were refused:

```text
BadRequestError: Private repository storage limit reached
```

The mechanism behaved exactly as designed — it never raised, it disturbed no
stage, and it recorded each unit's identity, its inputs' hashes and a content
hash together with the exact reason. It preserved nothing, because the
backend is full. AGENTS.md documents this failure twice and says to confirm a
durable backend has **room** before a long experiment that will produce large
artifacts. That check was not run before launching. Nine trained probes at
2.22 GiB each are the cost.

**One thing of scientific value survived.** Stage F built all three
initializations from the same verified frozen pre-ATTENTION parent, once
each, and they are distinct:

```text
A_incumbent    attention.activation_importance_v1   53e30566…  (= frozen B)
B_causal_b1    attention.causal_kl_v1   b=1, original_order_v1  6eb231ca…
C_causal_b3    attention.causal_kl_v1   b=3, length_sorted_v1   dec88683…
```

`B_causal_b1 ≠ C_causal_b3` at full scale on the real operator: the
calibration batch shape and packing order really do change which heads
`causal_kl_v1` selects, so the secondary contrast is **not** degenerate and
B3 cannot be assumed to stand in for B1. This is a **structural** fact about
the initializations — it is not a behavioural result and decides nothing
about the operator, which is what the nine lost evaluations were for.

**The blocker is live, not historical.** Re-asked at `$0` on 2026-09-29 via
the LFS batch endpoint against `AlphaAvatar/aadistill-artifacts`, with **fresh
random oids** — an oid that already exists dedups and returns success
regardless of quota, which is a false pass:

```text
2.22 GiB  (one probe)    -> 403 Private repository storage limit reached
19.98 GiB (nine probes)  -> 403 Private repository storage limit reached
```

A fresh nine-probe attempt launched today would lose its checkpoints the same
way. This is the call that should have run *before* attempt66; it costs
seconds and moves no bytes.

**Why this stops here rather than retrying.** Formal measurement has begun:
nine probes trained. §13 freezes the session at that point and forbids
restarting the matrix, splicing probes, substituting seeds or pooling
attempts unless an existing resume contract supports it. No resume contract
covers *re-evaluate checkpoints that no longer exist*, and inventing one is
explicitly forbidden. Buying storage or permanently deleting historical LFS
objects is a maintainer decision, never an autonomous repair.

**The acquisition history.** Seventy attempt identities; **three** ever
created a pod.

| attempt | reached | outcome |
| --- | --- | --- |
| 1–6 | pre-provider gates | six distinct C1 constants in the ported chain, each fixed and covered by a `$0` preflight check |
| 7 | **a pod ran** | driver refused C1's authorization by type. `$0.15`, torn down |
| 10 | **a pod ran** | never produced an SSH endpoint in 15 min. `$0.26` |
| 49 | *orphaned* | I killed the loop's tmux session mid-launch; its pod billed 46 min unattended before a routine poll found it. **`$0.8617`** |
| 61, 65 | stage D gate | parent came back `d6d8d7ee` / `4cf33ed0`, not `eea90c91` — the missing execution config |
| **66** | **stage H** | **nine probes trained**, evaluation failed, checkpoints lost. **`$13.67`** |
| 67–69 | provider | capacity refusal at `$0`; chains consumed and closed |
| 70 | grant only | the loop was stopped here; PREPARED, never authorized |

**The defect that cost attempts 61 and 65** was the material one:
`materialize_fixed_path` was called without `execution=`, so DEPTH ran at the
repository default micro-batch instead of the plan's pinned `micro_batch_size:
1`. L40S GEMMs reduce shape-dependently, so round 7 chose layer 21 over 17 by
a margin of `1.403e-03` and the parent digest came out wrong. Runtime knobs
are deliberately not hashed into any state id — which is exactly why the plan
must pin this one and the driver must apply it. No digest catches it until
the digest itself is wrong.

**Money.** `$13.67` for attempt66; **phase_c3 total `$16.6233`**. Cumulative
project spend **`$366.654`**, remaining **`$33.346`** of the amended
**`$400.00`** cap; formal allowance **`$32.3824`** of `$55.00` remaining.
Provider state verified clean: **pods 0, network volumes 0**. Owners:
[`derive_budget.py`](../../scripts/maintenance/consolidation/derive_budget.py) and
[attempt66's closeout](../stages/stage-1/phase_c3/runs/attempt66/closeout/outcome.json).

## Readiness

<!-- readiness:begin -->

| readiness | | owner |
| --- | --- | --- |
| latest POINTED-TO sweep — C1 attempt18 | **launch_bound — PASS**, swept at `e80eb60b`; **does not describe the current tree** | [`c1_pod_environment_verification.json`](../stages/stage-1/phase_c1/analyses/c1_pod_environment_verification.json) |
| every other experiment's readiness | **run-owned and not pointed at from here** — one record per attempt, under that attempt's `governance/readiness.json`, so a later sweep cannot overwrite what an earlier one launched under | [`stages/stage-1/`](../stages/stage-1/) |
| launch-bound for the next session | **not prepared** — no launch-bound sweep describes the current tree. Whether one is owed depends on whether a launch is authorized, which this file's launch-chain section owns | this file's launch-chain section |
| last launch-bound failure | swept at `82745981` on 2026-09-12 — kept as history, not a current state | [`readiness_history.json`](../stages/stage-1/phase_c1/history/readiness_history.json) |

*Generated from the record by `scripts/maintenance/consolidation/render_log_navigation.py`; do not edit by hand — it went stale within hours when it was prose.*

<!-- readiness:end -->

## Three suites, and the core one is green

AGENTS.md 2.8a split what used to be one 43-minute run into three, because a
default `pytest` that spent most of its time on experiments closed weeks earlier
told a developer almost nothing about the framework.

```text
core full suite   3019 passed / 14 skipped / 0 failed   4m06s
D1 + D-series     targeted, run per round
historical        run on request, never part of core completion
```

**The eleven documented failures below are HISTORY.** Every one was a closed
experiment's state assertion — C1/C2 closure and preregistration gates, a
consumed proposal tracking a balance it can never spend — and they now live with
the experiments that own them. `N passed + 11 expected failures` is no longer an
acceptable normal state for core, and none of the eleven was repaired to get
there: a closed phase's records still refuse, in the refusing direction, where
their own suite can see it.

**One known red, and it is not core.** `phase_d_series`
`test_source_evidence::test_it_regenerates_identically`, pre-existing at
`bc31175f` and gated on out-of-tree assets. The near-duplicate **screen** is
nondeterministic across processes — gsm8k `with_any_neighbour` measured at
6461/6484/6488 on three runs of the same tree — so **regenerating the record
cannot fix it**; the generator has to become deterministic first. Review ruled it
non-blocking: the record is evidence for a maintainer source decision and admits
no row anywhere. Whoever picks it up should fix the ordering, not the number.

The counts that follow belong to the trees they were taken on, kept because a
suite result that was wrong for a knowable reason is worth more than one quietly
replaced.

**THE FIRST FULL SUITE OF THIS ROUND READ 28, AND 17 WERE MINE.** Five causes,
not seventeen — and three were records the round owed rather than code defects:

* **the executable closure went stale a third time** (12 of the 17).
  `derive_closure.py --write` ran, then three more core and script files
  changed, and every grant-issuing gate correctly refused a closure that no
  longer described the tree. Running the convergence tool *before* the last
  edit is not running it.
* **the C2 evaluator lineage owed a second entry for `planning/metrics.py`.**
  The frozen baseline-completion protocol binds four evaluator files BY
  CONTENT, and the test asserts the drift SET equals the DOCUMENTED set — the
  mechanism working. Making the global state metric target-aware *is* a change
  to that evaluator, so the obligation was to record it, with the superseded
  prefix kept rather than overwritten. **The protocol stays frozen exactly as
  it is, and that is the point:** a `B` measurement taken under a target-aware
  policy measures a different quantity and must not join the old series.
* **`phase_d1` had no stage-index row.** A directory under a stage with no row
  is the drift the index exists to prevent, so the row was owed before the
  directory existed.
* **the snapshot's size contract, and a word a gate reads.** `current.json`
  stood at 13,739 of 14,000, so 261 bytes of headroom had to absorb a fourth
  live subject and could not. `a_bsz3` was consolidated to its live facts
  first — A3 is terminal and its closeout owns the figures — and the ceiling
  then moved to 15,500 with the arithmetic in the guard's own docstring. The
  squeeze also dropped "Top-5 **ACCEPTED** and FROZEN" and the attempt-4 gate
  refused, which is the **third** time that squeeze has broken that gate.
* **one phrasing lock of the round's own making.** A test written this round
  matched the sentence "collision A3 found"; a later pass removing a
  campaign's experiment label from reusable core rewrote it. The refusal was
  still correct and the test had locked the wording. It asserts the content
  now.

**The eleventh documented failure is named below for the first time.** The
`<details>` block enumerated ten while the prose said eleven, so attributing
`test_the_headroom_verdict_matches_what_plan_session_actually_does` cost a
HEAD-worktree run to establish it was not this round's. A list that claims to
enumerate the set should be the set.

**An earlier full suite in this round read 15, and four were mine.** Each was
one mistake: a producer changed and its consumers not enumerated. Adding
`host_not_admitted` to the runner's redrawable set broke a test that pinned
the set as the exact literal `('cold', 'no_endpoint')`; pointing `latest_run`
at `phase_a3` broke two tests under `tests/pod` and one under `tests/runtime`.
All four are repaired by asserting the property rather than the coincidence,
and the redrawable one is mutation-checked in both directions.

**Repairing them found the same blind spot a THIRD time, in a second
producer.** `record_run_index` also read only `classification`, so all 38
`phase_a3` and 17 `phase_c3` runs were filed under "predates the run-manifest
convention" while every one of them states a `status` — the index said nothing
about why a run that *finished* had no manifest. The tables now live in
`scripts/maintenance/consolidation/closeout_reader.py` and both producers import them, so a
fourth family needs one edit in one place.

**Two derived records went stale twice each and were regenerated, not
waived** — `skip_predicate_audit.json` after each batch of test edits, and
`logs/stages/index.json` after the new analyses appeared. A third failure was
a real omission, and the same one as last round: trimming the snapshot under
its 14 KB contract dropped the word the attempt-4 consistency gate requires,
that C2's Top-5 ruling is recorded as **accepted** rather than owed.

**A partial selection's total is not comparable to the full suite's.** A
convergence run over five test directories read 22 failed with 15 errors, of
which the bulk were `phase_c2_full_search_chain` collection errors — the
documented order-dependent inflation from process-global operator registry
pollution, which appears and disappears by collection order. Per-file isolated
counts are the trustworthy reading mid-round; only a full run is comparable to
a previous full run.

**The order-dependent inflation is gone from the full suite.** It used to
report 22–29 failed with 15–20 errors, of which only eleven were real. The
cause was process-global operator registry pollution: the C3 launcher's
`spec()` registers the experimental ATTENTION implementations, the
launcher-loading tests never unregistered, and C2's joint-space enumeration
then met `attention.causal_kl_v1` — which its cost model has never measured —
and raised `CostModelError`. `BeamSearch._allowed_impl_ids` falls back to
*every* registered implementation when `allowed_impls` is None, so a leaked
registration silently adds a branch to an unrelated search, exactly as
`register.py` warns.

A module-scoped `conftest` fixture now removes whatever a test module added.
**The first version of it made things worse** — it snapshotted the whole
mapping and restored it, so a module that legitimately *unregistered* a leaked
implementation had it put back, carrying the leak forward instead of clearing
it, and the suite went 23 → 29 failures. It removes additions and nothing else
now, then calls the builtin registrar, which is documented idempotent.

**Eleven real failures, and they are the same eleven.** Five are committed
records that no longer bind the live tree — C1/C2 executable-closure and
preregistration gates — and six are a closed phase's consumed proposal
tracking a balance it can never spend. None is repaired deliberately: C2 is
CLOSED WITHOUT PROMOTION and authorizes no further spend, so nothing will ever
launch from those records, and rewriting a closed phase's history to make a
test green would be editing the past. Each failure points in the refusing
direction.

<details><summary>all eleven, by nodeid</summary>

```text
autoinit/test_c1_readiness_gates.py::test_the_committed_record_still_binds_the_live_executable
autoinit/test_c2_behavioural_proposal.py::test_the_ceiling_fits_the_project_cap_with_headroom
autoinit/test_phase_c2_full_search.py::test_the_budget_position_is_derived_not_restated
autoinit/test_phase_c2_full_search.py::test_the_documents_are_deterministic_and_regenerating_verifies_them
autoinit/test_phase_c2_full_search.py::test_the_headroom_verdict_matches_what_plan_session_actually_does
pod/test_c1_one_provider_resource.py::test_M_the_live_grant_and_the_launcher_agree_on_acquisition
pod/test_c1_session_contract.py::test_the_writer_refuses_to_rewrite_the_frozen_preregistration
pod/test_continuation_b_one_probe_contract.py::test_the_preregistration_binds_the_live_executable_digest
pod/test_phase_c2_full_search_chain.py::test_the_proposal_regenerates_byte_identically
pod/test_phase_c2_full_search_chain.py::test_the_proposal_reproduces_the_live_identities
pod/test_phase_c2_full_search_chain.py::test_the_proposal_states_the_figures_a_launch_review_needs
```

*The fifth entry is the one the list used to omit. It refuses because the C2
full-search pricing record says the beam-6 search session fits while
`plan_session` says it does not — a closed phase's proposal tracking a balance
it can never spend, which is the same reason as its three `_chain` siblings. It
is red at `4ae52e2e` too, measured in a detached worktree, so a reader
attributing a suite result does not have to re-establish that.*

*Reading it off a `<details>` block is also not the way to attribute a result.
Diff the observed node-ids against this list programmatically; eleven entries
and a summary that said ten is exactly the kind of near-miss an eye slides
over.*

</details>

**The C2 cap test was repaired, not the C2 records** (2026-09-28 round, kept
as history). A funding amendment made it fail because it pinned C2's
full-search config to the project's canonical cap, while C2's config, grant
and proposals all name `$370.00` and are internally consistent with the
decision they ran under. A closed phase's mirror cannot match both its own
grant and a later amendment — and this has now happened twice, because the cap
moved again to `$410.00` on 2026-10-02. The repair was to assert the invariant
that actually matters: the historical config matches the C2 authorization it
ran under and is **not** the current canonical project-cap owner, whose figure
is read from the authorization rather than pinned here. That is why a second
cap amendment did not break it a second time.

**An earlier run of this same suite read 23 failures.** Thirteen were mine,
from repairing the stage-H defect inside a file named by C1's frozen
executable closure and preregistration. The scorer was restored and the
repair moved to the caller; all thirteen went with it. That measurement is
recorded here because a suite result that was wrong for a knowable reason is
worth more than one quietly replaced.

## Budget — four limits that do not transfer

Derived by [`scripts/maintenance/consolidation/derive_budget.py`](../../scripts/maintenance/consolidation/derive_budget.py)
from the approved package and each session's own closeout. **Do not restate
these by hand; run the deriver.**

<!-- budget:begin -->

| limit (the C1 execution package 2026-09-11: historical) | remaining |
| --- | --- |
| formal sessions | `$98.8304` of `$256.6523` |
| GPU engineering | `$3.1804` of `$25.0741` |
| package | `$102.0108` of `$281.7264` |
| project cap, records basis (run and campaign closeouts) | `$1625.6205` spent of `$1705.0000`, leaving `$79.3795`: misses provider charges no run record owns, so it is NOT the headroom |
| project cap, newest committed provider snapshot (fetched 2027-01-01T21:06:51+00:00, `logs/stages/stage-1/multi_operator_initialization/budget/provider/runpod_billing_v2_2027-01-01T2106Z.json`) | committed `$1676.9676`, leaving `$28.0324` |
| project cap, newest recorded live provider read (2027-01-01T19:31:25+00:00, `logs/stages/stage-1/multi_operator_initialization/runs/moi_r3_prep_20270101_192835/runtime/session.json :: live_position`) | committed `$1676.1032`, leaving `$28.8968`, balance `$38.9137` |

**A paid launch reads the provider LIVE at issue (study_engineering.live_position); none of these figures authorizes or bounds one.**

**Full-ceiling sessions the C1 package's FORMAL allowance funds: 3** (historical: the current experiments are funded by their own grants). 4 ceilings cost `$120.0000` and the formal allowance has `$98.8304`. Dividing the PACKAGE balance instead gives 3, which is the error: the engineering allowance cannot pay for a formal probe.

*Generated by `scripts/maintenance/consolidation/render_log_navigation.py` from `derive_budget.py`; do not edit by hand.*

<!-- budget:end -->

Remaining balance is not permission.

## The C1 result

The verdict and every figure behind it live in
[`runs/attempt18/evidence/c1_decision.json`](../stages/stage-1/phase_c1/runs/attempt18/evidence/c1_decision.json).
Cited, not restated from memory:

| | |
| --- | --- |
| verdict | **`GO`** |
| delta, `correct_overall` | `0.013725` |
| one-sided LCB | `0.005490` — above zero |
| two-sided CI | `[0.004314, 0.023137]` |
| SESOI | `0.010` — the point estimate clears it |
| seed robustness | 3 of 3 positive, 2 required |
| guardrails | passed, **no vetoes** |
| per-seed delta | `0.01529`, `0.00941`, `0.01647` |

**Read it with care, and read the record.** Absolute correctness is low on both
arms: of 850 scorable prompts the incumbent scores 18 / 26 / 26 and the treatment
31 / 34 / 40. A 1.37-point delta on a ~2.7% base is a large relative change over
a small absolute one. `usable_rollout` covers 555–605 prompts of 850 for the
incumbent and 582–605 for the treatment, so roughly a third of the battery
produces no usable rollout on either arm.

The decision record states its own claim boundary: *prompt-distribution
uncertainty conditional on the three preregistered fresh recovery-seed
checkpoint pairs — not a CI over hypothetical future recovery seeds.* This is
selection evidence about one operator under a fixed 0.86M-token recovery budget.
It is not a capability claim and not a statement about a trained model, and
**nothing has been added to the README Optim record**: an official record needs
the full §3.8 package and maintainer approval.

## Two engineering defects attempt 18 exposed

Neither affects the C1 result, and both are held separately from it.

**1. The relay stream copy of `c1_evidence.json` arrived corrupted — REPAIRED.**
The driver rewrites that document on every state change; the relay mirrors files
by byte offset because its other streams are append-only. It had synced 11,343
bytes of an early version, the driver replaced the file with a 23,425-byte one,
and `tail -c +11344` appended the new document's tail to the old document's
head. Exactly the right size, and not JSON.

`RelaySpec` now carries `whole_file`, and such a spec is written by temp file
plus atomic `os.replace` — the local copy becomes exactly the new bytes or is
left alone — and refuses rather than writing a document truncated at the chunk
cap. The evidence document is the one spec that declares it; the event streams
are still appended, because re-reading a growing train log every poll is what
the offset scheme exists to avoid.

Two regressions cover it, and both were confirmed by mutation: a long document
replaced by a shorter one leaves exactly the shorter one and parses; and a
`whole_file` spec ignores a *stored* offset rather than merely never writing
one — the first version of the fix passed every other test with that guard
removed, and an offsets file written by the attempt-18 relay carries `11343`
for exactly this path.

The closeout also noted that **the collector still prefers the stream copy**.
That is no longer a defect and needs no change: the preference was only
dangerous because the preferred copy could be corrupt. The runner performs a
final `sync_once` after the terminal marker, which for a whole-file spec is a
complete re-read, so the stream copy is now the finished document.

**2. The probe-durability mechanism preserved nothing — NOT repaired, and not
mine to repair.** Added before this run so completed probes survive a later
failure, it ran on all six and every upload was refused: *"Private repository
storage limit reached"*, 2.22 GiB per probe. The mechanism behaved correctly —
never raised, disturbed no stage, recorded each probe's identity, seed, config
hash, content hash and the exact reason — but the bytes are gone with the pod.
It cost this run nothing because the run succeeded; had stage H failed again,
six probes would have been lost a second time.

What it needs is a durable large-artifact backend with capacity. The private
quota is account-wide, and freeing it means permanently deleting historical LFS
objects or changing a paid plan — a maintainer decision either way. The
requirement is recorded for future long experiments in AGENTS.md P8.2.1.

**It does not block C2 Search-1.** Search-1 trains no probes and exports no
checkpoint: its candidates are measured on the pod and their identities come
home in the search journal, which is kilobytes. The capacity decision becomes a
precondition only for a later behavioural-confirmation experiment, which would
produce six 2.22 GiB probes and is separately authorized.

## The launch chain — nothing is prepared; the next one waits on funding

**No chain is owed and none is prepared.** C1's round ended with a verdict and
C2's baseline completion ended with a measurement. The seven steps below have
now been executed four times end to end (completion attempts 5–8), so the
ordering below is not theoretical — and the next chain cannot be built until the
full joint re-search is funded. The readiness
block above says the latest sweep does not describe the current tree; that is
correct and is not a debt — a `launch_bound` sweep describes the tree a launch
will use, so it is run once, when a launch is actually imminent (AGENTS.md P8.3).

One authorization funds one launcher session: up to three acquisition draws
inside it, never two billing resources, all sharing that session's single
ceiling. The ordering constraints, which cost real money to learn:

1. the run's **grant**, committed on a clean tree
2. a **`launch_bound` sweep** on that clean pre-authorization tree
3. commit **ONLY the readiness record**
4. the one-use **authorization**, issued against that clean commit. The issuer
   refuses a dirty tree by default since attempt 15 skipped step 3
5. commit **ONLY the authorization artifact**
6. the exact-session **bundle**, staged with `--run-id`
7. a live quote, every pre-provider gate, the single launch

Steps 3 and 5 are separate commits because `session_commit_and_lineage` permits
exactly one tracked path to differ between the authorized base and the session
commit. Attempt 15 combined them and was refused at `$0`.

Step 2 must follow step 1: `verify_record` permits exactly two tracked paths to
differ after a sweep — the readiness record and the issued authorization — so a
grant committed after a sweep invalidates it.

A chain is consumed by the launcher's invocation, whether or not a provider
resource followed, and is never reused. A launcher invocation that aborts before
formal training is an engineering subrun: it is closed, repaired and retried
under a fresh chain without a further approval (AGENTS.md P12.1). That exception
governs retries **before** measurement and never after a complete verdict.

Full terms — attempt counting, the six retry conditions, the stop list:
`execution_package` in
[`../../configs/stages/stage-1/phase_c1/authorization.json`](../../configs/stages/stage-1/phase_c1/authorization.json).
Those terms are C1's. A C2 session would need its own grant and its own ceiling;
neither the project headroom above nor C1's unused formal allowance is
authorization for one.

## D1 IS FUNDED. The execution chain exists and nothing has launched.

**The 2026-10-05 PHASE amendment**, prospective and current-only:

```text
formal allowance         76.6523 -> 131.6523   (+55.0000)
package total            96.6523 -> 151.6523   (+55.0000)
project cumulative cap  410.0000 -> 465.0000   (+55.0000)
GPU engineering           20.0000 -> 20.0000    UNCHANGED
per-session envelope      30.0000 -> 30.0000    UNCHANGED
phase_d1 added to funds_formal_sessions_of
```

It funds the complete derived D1 chain — `$21.4897` search + `$14.7966` screening
+ `$14.7966` confirmation = **`$51.0829`** — and the headroom beyond it is
deliberate: a phase envelope, so an ordinary setup failure does not send the
experiment back for a micro-budget approval. It authorizes **no scientific
repetition**, and D2/D3 are not authorized.

```text
derived after the amendment      formal $62.2431  package $67.2690  project $61.2641
after reserving the chain        formal $11.1602  package $16.1861  project $10.1812
open_blockers                    []
```

**What exists now, all at `$0`:**

```text
d1_session.py          every wiring requirement discharged in ONE function, and
                       assert_session_contract() checks the result against the
                       DESIGN rather than against the module's intentions
d1_authorization.py    the one-use artifact, FOUR money conditions each refused
                       on its own, typed permissions, and a load round-trip
autoinit_d1_driver.py  four stages; the contract asserted before the teacher is
                       loaded; evidence written on every path out
autoinit_d1_launch.py  one SessionSpec; SESSION_KIND="d1" with its own dispatch
                       branch; D1's own suite as the pod's blocking test gate
d1_search_artifacts    success and failure specs; nothing `required` on the
                       failure path, because an early refusal may produce none
autoinit_d1_grant.json what the maintainer decided, and nothing derived
```

**Four conditions, not three.** The 2026-10-01 note records that the package total
binds separately and looked implied only while it equalled formal + engineering —
which an amendment can change, and this one did. Each is driven to failure
independently in the tests, and the refusal names which.

**D1 is the first of these sessions that actually runs a beam search.** Its
dispatch branch therefore asserts `allows_beam_search is True` where every other
dedicated branch asserts it False — stated rather than inherited, because a branch
copied from C1 or A3 would refuse the one artifact that is supposed to search.

**Two defects the `$0` work caught before a pod could.** The driver imported
`WallClockDeadline` from `planning.search`, where the type is `Deadline` — inside
`_run_search`, so nothing before the beam would have touched it; a deferred-import
probe now resolves every name the driver's unreachable stages use. And the launcher
was invisible to the dispatch probe because its parser lived inside `main`, which
is precisely how a launcher's missing `SESSION_KIND` branch goes unnoticed.

**Nothing is launched and no paid resource may be created** before the final formal
launch review. The next paid action is one `$21.4897` search session.

## `main` carries this round, as of 2026-10-05

```text
main            4500d7753aee6358eef5578830ed20fc4fef71d5
squashes        prep/d-series-topk-tail  (34 commits from df41bee0)
source branch   PRESERVED, and must stay
working branch  prep/d1-funding-decision, cut fresh from main
```

**What it added.** `reference_topk_tail_v1` at `K=200` as the D-series KL
protocol — reference-defined Top-K support plus one aggregate tail bucket, the tail
computed from the complement's own logits — carried end to end:
`SearchConfig.distribution_support` → `_expand_one` → `OperatorContext`, with the
state evaluator checked per measurement against the partition it actually reduced
over. Historical full-vocabulary identity is preserved by the field being absent at
its default. The full-vocabulary reducer stays as the oracle.

**What it settled.** Zero lower-bound violations; zero of eight DEPTH decisions
moved; reference state 16.91 GiB → 137.5 MiB; the production DEPTH operator
invocation measured at 19.9044 min, giving a `$21.4897` search session inside the
`$30.00` per-session envelope and a derived `$51.0829` D1 chain.

**What it does NOT do.** It authorizes nothing. `phase_d1` is still absent from
`funds_formal_sessions_of`, no allowance or cap moved, and formal D1 has not
started. The one remaining blocker is a maintainer funding decision.

**Why the source branch is kept.** 637 distinct commit hashes are cited by 1,074
record files and resolve only through that branch's history — confirmed reachable
in 0.28 s immediately before and after the merge, by
`scripts/maintenance/consolidation/converge_before_sweep.py`. Deleting it, which the host offers
by default after a squash, would invalidate every one of them.

**Why a fresh working branch.** A squash commit does not have the branch's commits
as ancestors, so `prep/d-series-topk-tail` is not an ancestor of `main` and
`main..prep/d-series-topk-tail` still lists all 34. Continuing there would
re-apply the whole range at the next integration.

## What ends a round

A complete `GO`, `NO-GO` **or** `INCONCLUSIVE` all end it. `INCONCLUSIVE` is a
result and is never re-run in pursuit of a `GO`.

Stop and report if: the first probe has started training, or whether it started
cannot be confirmed; a real replay mismatch at stage D or E; an input-identity
conflict; a limit reached; or a resource whose billing state is unknown.

## The log tree: stage-first, and every experiment attributed

`logs/` is **Stage → Experiment → Run**. Four stages have repository evidence
and therefore exist — stage-0 and stage-2 as pipeline activity with no
experiment-run logs, stage-1 and stage-3 with both.

Every historical experiment has a stage, rebuilt from repository facts and
checked rather than asserted: [`stages/index.json`](../stages/index.json) is the
stage index. It carries the evidence for each assignment and the rules that
decided it, and it also says what each stage is *for*, what it consumes and
produces, and where its canonical configs, data manifests and artifacts live —
so `logs/stages/` is the pipeline's stage-level entry point rather than a run
container. **20 experiments, 20 in one stage, 0 genuinely cross-stage, 0
unresolved.** There is no `cross-stage/` directory, because no experiment takes
several pipeline stages as its subject; a run whose stage nobody declared is
refused rather than shelved.

Five Stage-3 experiments ran and produced no log files of their own — `ttb`,
`p0_real`, `d0`, `p0`, `p2`. They are listed in
[`stages/stage-3/`](../stages/stage-3/) with their configs, artifacts and index
sections, and given no directory: an empty one would assert material that does
not exist. `e2` now has one, holding the single document it left behind.

`migrations/` and `archive/` are gone. A superseded document is deleted, since
git history holds it; a historical document that is still part of the record —
a preregistration, a consumed authorization, the pre-layout experiment
chronology — sits under the experiment or stage that owns it. The few old paths
current tooling must still resolve are a flat table in
[`index.json`](../index.json)`.historical_paths`.

One declared exception: `shared/analyses/autoinit_*` and four
`shared/validations/` directories are **Stage-1 material, not stage-neutral**.
They stay where they are because frozen pod drivers read those exact paths —
recorded in the stage index with its blocker rather than left looking ownerless.

This changed no experiment result, no authorization and no frozen evidence, and
the launch chain is unaffected by it.

## Engineering, not results

The initialization migration and the two CUDA validations are engineering
records. The stage-F device repair is **CONFIRMED ON REAL CUDA** at execution
SHA `7027a8f4`. Neither is a C1 result and neither authorizes anything:
[`maintenance/source-relocations/initialization-core/v1/`](../maintenance/source-relocations/initialization-core/v1/) ·
[`phase_c1/validations/cuda-stage-f/v1/`](../stages/stage-1/phase_c1/validations/cuda-stage-f/v1/)

The **C2 full-search driver** is likewise **CONFIRMED ON REAL CUDA**: one
L40S (cc 8.9, bf16, torch 2.9.1+cu130) drove all three driver stages to
`ALL_DONE` over the real 578-leaf joint space, and every one of the 35
materialized states reloaded on `cuda` in `bfloat16`; the real 1024x28
student (596,049,920 parameters) built, saved, reloaded canonically and kept
its rope base of `5000000.0` and its tied head, peaking at 1.118 GiB. Three
subruns, `$0.1453` of a `$0.9000` ceiling, every teardown provider-confirmed.
Two of the three failed first, each on a different producer of non-source
input, which is now derived from code rather than listed. It measures no
behaviour and authorizes nothing, least of all the formal search:
[`phase_c2/validations/full-search-cuda/v1/`](../stages/stage-1/phase_c2/validations/full-search-cuda/v1/)

The **performance round** is a third engineering campaign on the same card:
`$0.2252` of a `$1.50` ceiling, three subruns, all torn down
provider-confirmed. It changed no science, adopted two optimizations on
measured equivalence, refused one on memory evidence and refuted candidate 4's
hypothesis. It is what the current price rests on — see the section above:
[`phase_c2/validations/full-search-performance/v1/`](../stages/stage-1/phase_c2/validations/full-search-performance/v1/)

## History

This file holds the current state only. The narrative lives with what it is
about, and is unedited:

* [`phase_c1/history/operational_history.md`](../stages/stage-1/phase_c1/history/operational_history.md)
  — every C1 session, its cost, failure and repair
* [`stages/stage-3/history/EXPERIMENTS.md`](../stages/stage-3/history/EXPERIMENTS.md)
  — the pre-layout experiment chronology, and the only record several Stage-3
  experiments have
* [`experiment_index.md`](experiment_index.md) — what each experiment proved,
  what it does **not** support, and which conclusions still bind
* [`phase_index.md`](phase_index.md) — the same history organized by phase
* [`budget.md`](../budget.md) — decision records
* [`budget.md`](../budget.md) — every cost, per session
