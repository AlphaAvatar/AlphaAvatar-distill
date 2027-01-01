# stage-1 — Projection and structural initialization

Pipeline stage **1**: build a student checkpoint from teacher structure and teacher activations rather than random weights (AGENTS.md 4.3).

Generated from [`../index.json`](../index.json). It records the
evidence behind every claim below; a path in a code span is a
pointer to its canonical owner, which is where the revisions,
counts, hashes and configs live. Stage membership is read from
repository facts — a config's stage field, the
`configs/stage<N>/` directory it lives in, a declared `stage_id`,
or an experiment's own subject and product — never guessed from a
name.

## Purpose

Build a complete student checkpoint from teacher structure and teacher activations instead of random weights, and decide which initialization operators and operator order to use.

## Inputs

What this stage receives from the pipeline before it.

* Stage 0's statistics cache, named by the recipe as `stats_dir`
* the same pinned teacher checkpoint
* a declared student geometry — 1024 hidden, 28 layers, FFN 3072, 16 query and 8 key/value heads, tied embeddings — which the recipe states and this page does not own

## Data

* `data/stages/stage-0/warmup/holdout_v1.manifest.json` — purpose: "Held-out perplexity eval for Stage 1 gate"; the gate compares the initialized student against a random baseline

## How it runs

Only what helps to understand the stage; the config is the
source of truth.

* embedding and lm-head by activation PCA, attention by sandwich initialization, FFN width by activation-importance selection and depth by a teacher-span map — the recipe is the source of truth for which operators a given checkpoint used
* the initialization is deterministic from its config and seed, which is what lets a regenerated Stage-0 cache be checked by hash rather than by rerunning the comparison

## Outputs

* `artifacts/stages/stage-1/qwen3_0p6b_init_v0` — the pinned init checkpoint every Stage-3 recovery run forks from, plus the random baseline saved beside it for comparison
* `artifacts/stages/stage-1/state_eval_v1` — the state-evaluation suite the AutoInitializer search scores candidate initializations with
* `artifacts/stages/stage-1/e8_contribution_init_v1` — the contribution-guided depth variant, built for E8

## This stage's own areas

Material that belongs to the stage rather than to one of its
experiments.

| area | what it holds |
| --- | --- |
| [`families/`](families/) | experiment FAMILIES — material owned by a group of sibling experiments (e.g. D1/D2/D3) rather than any single one; each family directory carries its own current.json |
| [`history/`](history/) | records spanning this stage's experiments, kept verbatim |

## Pipeline activity

The stage's own work, and measurements supporting it. Not
studies *of* it.

| what | kind | logs | status |
| --- | --- | --- | --- |
| PCA / sandwich structural initialization of the 0.6B student | `pipeline-activity` | none | complete |
| Causal-depth runtime measurement — pricing a Stage-1 operator | `engineering-measurement` | [`measurement/`](measurement/) | complete |
| D-series family and source records, spanning D1/D2/D3 | `experiment-spanning` | logs/stages/stage-1/families/d_series/analyses | CLOSED 2026-10-17 -- MAINTAINER SELECTED D1 + scored_v1 AS FORWARD BASELINE; programme closeout in closeout/ |
| AutoInit program analyses and harness validations, spanning the Stage-1 experiments | `experiment-spanning` | logs/shared/ (BLOCKED — pinned by frozen sources) | pinned in place |

`autoinit_program_material` is stage-1 material that stays where it is: scripts/stages/stage-1/phase_b/autoinit_phase_b_driver.py and scripts/stages/stage-1/continuation_b/autoinit_continuation_b_driver.py read these exact paths and are named with a digest by consumed Phase-B and continuation-B authorizations, now under each phase's own history/superseded_authorizations/. Moving it would mean editing frozen-set members to tidy a directory. Declared rather than left looking stage-neutral.

## Experiments

What each one asked of this stage.

| experiment | what it asked | logs | status |
| --- | --- | --- | --- |
| `phase_a` — AutoInitializer Phase A — greedy search over initialization operator paths | Under one fixed calibration distribution, which initialization operator path gives the best behavioural starting point? | [`phase_a/`](phase_a/) | complete |
| `phase_b` — AutoInitializer Phase B — does the preferred composition change with the calibration distribution? | Does the preferred composition change when the calibration distribution is allowed to vary? | [`phase_b/`](phase_b/) | complete |
| `continuation_b` — Continuation B — resolving the Phase-B behavioural selection at rung 2 | Which Phase-B candidate wins once the behavioural comparison is carried to rung 2? | [`continuation_b/`](continuation_b/) | complete |
| `recovery_continuation` — Recovery continuation — finishing Phase A's search under the repaired harness | Finished under the repaired harness, which of Phase A's searched states survive? | [`recovery_continuation/`](recovery_continuation/) | complete |
| `phase_c1` — Phase C1 — fixed-path ATTENTION isolation | Does a replacement ATTENTION operator beat the frozen incumbent with every other operator held on a fixed path? | [`phase_c1/`](phase_c1/) | authorized — not launched |
| `phase_c2_full_search` — Phase C2 full joint re-search — all four operator kinds, Top-5 | After ATTENTION was promoted by C1, which JOINT assignment of DEPTH, FFN, RESIDUAL_WIDTH and ATTENTION -- including their order and each step's calibration mixture -- produces the best initialization on the frozen state_eval metrics? Search-1 could not answer it: it fixed three operators at the incumbent's assignment and varied one, so an ATTENTION change that moved the best DEPTH or WIDTH was invisible to it. The answer is a preregistered Top-5 candidate set, not an incumbent: which candidate becomes the incumbent is a BEHAVIOURAL question a separate session asks. | [`phase_c2_full_search/`](phase_c2_full_search/) | chain built — NOT AUTHORIZED, no grant approved |
| `phase_c2_replay` — Phase C2 replay-only artifact reconstruction — attempt 3's Top-5 checkpoints | Can the five checkpoints behind the frozen Top-5 be rebuilt byte-for-byte from the committed evidence? The full joint re-search committed its selection and then lost the weights when the pod was torn down, so the ranking survives and the artifacts it ranked do not. This session replays each selected path with EVERY step pinned to the artifact digest attempt 3 recorded, and either reproduces each leaf's exact identity or stops. It decides nothing: no beam, no ranking, no selection, no selection-bearing evaluation, no control comparison and no behavioural work. A digest mismatch would be a scientific finding, not a retryable engineering failure. | [`phase_c2_replay/`](phase_c2_replay/) | built and gated — $4.77 all-in derived, inside the original $5.00; chain not yet consumed |
| `phase_c2_behavioural` — Phase C2 behavioural selection — 12 probes over the frozen Top-5 | Does any of the five reconstructed Full-Search candidates beat the behavioural incumbent B, and by enough to take its place? Cheap-metric order is not behavioural order, so the search's own ranking cannot promote anything. Six screening probes rank the five candidates against B on one preregistered seed; exactly one advances; six confirmation probes test that one against B on three disjoint paired seeds under C1's frozen decision rule. Only the confirmation rung may name a C2 incumbent, and NO_GO and INCONCLUSIVE are results. | [`phase_c2_behavioural/`](phase_c2_behavioural/) | PROPOSED — not authorized; no grant, readiness, authorization or bundle |
| `phase_c3` — Phase C3 — ATTENTION causal-KL isolation, 3 arms x 3 seeds | Does initializing ATTENTION with `attention.causal_kl_v1` beat the incumbent `attention.activation_importance_v1` after the same frozen 0.86M recovery? Three arms -- the incumbent A, and causal-KL at two calibration protocols B1 and B3 -- over three fresh paired seeds, each evaluated once on `c1_confirmation_v1`. The primary contrast is A vs B1; the B1/B3 comparison is secondary and names no winner. | [`phase_c3/`](phase_c3/) | EXECUTED, NO RESULT — nine probes trained, none evaluated, none preserved |
| `phase_a3` — A3 — the ATTENTION calibration batching protocol, end to end | Does running the incumbent `attention.activation_importance_v1` at `calibration_forward_batch_size=3` with `calibration_batch_packing=length_sorted_v1` build the same artifact as the bsz=1 incumbent, and if it does not, does the artifact it DOES build recover to the same behaviour? One treatment arm over attempt75's three control seeds, each evaluated once on `c1_confirmation_v1`. An engineering adoption study: it names no population-level non-inferiority claim and inherits no runtime threshold. | [`phase_a3/`](phase_a3/) | EXECUTING — one chain, no result yet |
| `phase_d1` — D1 — target-aware search | Does making structural scoring and global candidate evaluation SUPERVISED-TARGET-AWARE produce a better initialization than the incumbent full-sequence scoring, under the same operator set, the same calibration data, the same beam and the same recovery recipe? The four structural implementations are frozen at the current best per kind, so the scoring semantics are the only experimental variable. The first of three global scoring/search experiments; D2 and D3 are not started. | [`phase_d1/`](phase_d1/) | COMPLETE / historical NO-GO 2026-10-12. D-series CLOSED 2026-10-17; D1's method + scored_v1 SELECTED as the forward baseline (a selection, not a verdict: configs/shared/baselines/) |
| `phase_d2` — D2 — teacher Top-K confidence x union Top-K KL search | Under the capacity limit, does weighting each scored position's root-reference union Top-K KL -- and the structural operators' activation statistics -- by the frozen original teacher's Top-200 + tail confidence select a structural initialization that, after the frozen recovery recipe, recovers more autonomous task correctness than the standing incumbent B? Three declared changes from D1 (DEPTH reference parent -> root, KL support teacher Top-K -> teacher ∪ student Top-K, and the weighting); operators, profiles, beam, seed and the shared behavioural protocol are D1's. | [`phase_d2/`](phase_d2/) | COMPLETE / NO_GO 2026-10-16 (search d2_search_20261015_051722, screening d2_screening_20261015_203346 advanced c4, shared confirmation d2_confirmation_20261016_105802 NO_GO). D-series CLOSED 2026-10-17; preregistration v3 approved 2026-10-14; versions 1-2 superseded before formal search |
| `phase_d3` — D3 — fixed-q2 DEPTH teacher-reference ablation | Given D1-q2's exact structural path, does choosing the DEPTH layers by minimizing KL against the original teacher instead of the FFN-compressed parent give a better initialization for downstream recovery? One declared change: DEPTH's KL reference (kl_reference: root_reference/v1); every operator, profile, position policy, support, aggregation, geometry and tie-break is q2's. | [`phase_d3/`](phase_d3/) | COMPLETE 2026-10-17. Structural (d3_structural_20261017_083554): STRUCTURAL_CHANGE, admitted, $0.5571. Three probes (d3_probes_20261017_110022): closeout COMPLETE, INCONCLUSIVE vs q2 and vs B (exploratory), $5.0395. Replaces the cancelled, unexecuted student-confidence D3. D-series CLOSED 2026-10-17; both D3 grants closed unspent |
| `phase_c2` — Phase C2 — ATTENTION-aware composition/order re-search | With that ATTENTION operator now fixed, does re-optimizing the operator order and ATTENTION's calibration profile beat the frozen C1 treatment? | [`phase_c2/`](phase_c2/) | planned — space implemented and priced, NOT authorized |
| `phase_c2_baseline_completion` — Phase C2 baseline completion — the B side of B→C | What does the frozen C1 treatment baseline B score on the same state_eval suite the five selected Search-1 candidates were measured on -- so that the B→C comparison Attempt 4 collected its ranking to ask can finally be computed? | [`phase_c2_baseline_completion/`](phase_c2_baseline_completion/) | granted — attempt5 grant committed, NOT yet authorized |
| `projected_residual` — Full-width residual stream with per-layer trainable PCA (Research B) | Keeping the teacher's 2,560-wide residual stream, embedding and head and computing each layer's attention and FFN in a 1,024-wide space reached through a trainable per-layer PCA projection, does a student recover better fluid-reasoning correctness than D4-Augmented under its teacher, data, recipe and evaluation? | [`projected_residual/`](projected_residual/) | $0 READY 2026-10-27, NOT AUTHORIZED: the 900M full-width-residual student (902,911,488 parameters, per-layer trainable PCA projections), its initializer, exact counters and folded evaluation route implemented and host-validated; design and decision rule drafted, frozen only on the maintainer's approval; B-E engineering validation ($3.00 cap) and B1 formal ($21.00 cap) applied for. 600M reserved |
| `reasoning_inheritance` — Structural ablation of the packed Top-1: depth only, non-depth only, both (RI-S1) | How much of the teacher's fluid reasoning does the current initialization lose to depth pruning alone, to all non-depth compression alone and to both, untrained, and do the two interact? | [`reasoning_inheritance/`](reasoning_inheritance/) | COMPLETE and CLOSED 2026-11-14 (RI-S1, six attempts, $19.9554 of $35, the rest lapsed): untrained D static fluid 89.6% -> 5.6% thinking / 68.9% -> 7.9% non-thinking; W and DW at the floor on every formal unit; eval-set-1 development-exposed. RI-LM1 (layer merging at D's structure) COMPLETE and CLOSED 2026-11-15 ($4.0989 of $13): M-avg 0.00% and M-act 0.35% static fluid (thinking) against D's 5.61%, both WORSE than deletion (Holm p 2e-5) |
| `teacher_parent_initialization` — Teacher-parent initialization vs the packed Top-1 after the same Stage-3 recovery (TPI1) | Does initializing the fixed 596M student from selections made on the original teacher, with the residual PCA re-aggregated from the teacher's statistics at the kept layers, recover more fluid reasoning after the A-MIX Stage-3 recipe than the packed Top-1? | [`teacher_parent_initialization/`](teacher_parent_initialization/) | COMPLETE and CLOSED 2026-11-18 (study TPI1, $23.1321 of $31.50): both seeds trained and evaluated on all of eval-set-1 in both modes; the registered primary (thinking-mode static fluid core, A - B pooled over both seeds) NOT_DISTINGUISHED, +1.40 pp, p 0.195, interval [-0.53, +3.45] pp; non-thinking +2.37 pp, descriptive under the fixed sequence. Since 2026-11-18 (maintainer) A's method is the reasoning-inheritance research's default baseline, B a historical reference |
| `single_operator_budget` — Single-operator compression at the same parameter budget: depth only vs FFN + attention only vs residual width only (SOB1) | From the same ~4B teacher compressed to about the same real parameter count, how much fluid reasoning does compressing only depth, only the FFN and attention, or only the residual width lose, and after the same Stage-3 recovery which keeps more? | [`single_operator_budget/`](single_operator_budget/) | PREPARED at $0 (study SOB1; protocol fixed and corrected by the maintainer 2026-11-19; nothing authorized, no run): three ~2.0B structures (N ~ 2), A's method on the teacher, the width arm on TPI1's sealed statistics, DEPTH resumed from the recorded search's round 9 and persisted per round, every evaluation at 8,192 tokens and complete only on its files, phase 1 proposed ($22.92 cap), phase 2 a separate draft |
| `depth_merge` — Depth recovery, variant 1: importance-merged initialization at SOB1's depth-only structure (DMR1-M) | At SOB1's depth-only structure, does writing each kept block from its whole span by the alpha merge, instead of keeping it as it is, leave more static fluid reasoning after the same Stage-3 recovery? | [`depth_merge/`](depth_merge/) | EXECUTED and STOPPED by the maintainer during seed 2 (DMR1 variant 1, 2026-11-27/28): the build COMPLETE; seed 20260726 trained and evaluated, reported descriptively (below SOB1's same-seed depth_only); seed 20260801 stopped at step 6,590 (durable to 5,520), its resume abandoned and save point retired 2026-11-28; not the two-seed completion. v1-new (arm depth_merge_split: runs of >= 3 removed layers merged into a new layer, 18 layers, seed 20260726) PREPARED at $0, READY_FOR_REVIEW 2026-11-28, nothing granted |
| `depth_recurrence` — Depth recovery, variants 2 and 3: recurrent execution of the kept blocks from both initializations, and per-iteration hidden-state distillation (DMR1-R, DMR1-RH) | Does the alpha merge's single-execution deficit persist when the same blocks are executed recurrently, from the kept and from the merged initialization alike, after the same Stage-3 recovery? | [`depth_recurrence/`](depth_recurrence/) | V3-MSE-R COMPLETE 2026-12-13 (variant 3 as revised 2026-12-11: R's init on 36 logical layers with the per-token hidden-state MSE; v3_mse_train, $27.0435 over two attempts, grant closed): static fluid 143/570 thinking and 146/570 non-thinking against R's same-seed 120 and 97, single seed, exploratory, the combined effect of recurrence and the term; main results ACCEPTED and closeout COMPLETE (maintainer 2026-12-13); R stays the baseline. V2-D COMPLETE 2026-11-30; the V2 route CANCELLED 2026-12-13. V3-MSE-R-FL and V3-MSE-U-FL COMPLETE 2026-12-16 (one pair session, $54.7794; point estimates close to V3-MSE-R, equivalence not established; reviewed 2026-12-17). U-FL-Merge: init BUILT 2026-12-18 ($1.2174), training running (ufl_merge_train, granted). 2026-12-18: FL-Next (the next-kept fill of R-FL's and U-FL's structures, one pair session) PREPARED at $0; science accepted and the revision PREPARED at $0 2026-12-19, nothing granted |
| `depth_reasoning_importance` — Depth reasoning importance (P1): a gradient estimate of each block's decision importance against its real single-block deletion | Does a first-order gradient estimate of each teacher block's reasoning-decision importance rank the blocks by the damage their real single-block removal causes, well enough to keep only the K lowest-scored blocks as removal candidates? | [`depth_reasoning_importance/`](depth_reasoning_importance/) | MEASUREMENT COMPLETE 2026-12-02, waiting for review (P1, the maintainer's brief of 2026-12-02): gradient vs real single-block deletion on the full teacher, rank agreement weak (Spearman +0.16 / +0.27), Top-4/6/8 hold the least damaging block (regret 0, one round); kind closed, $1.6185 of $8.00 over four runs, remainder void; the 36 -> 16 search and any training not started |
| `depth_margin_selection` — Depth margin selection: KL vs signed-gradient vs real-margin greedy depth selection at 36 -> 16 | With the calibration task, the final structure and the recovery training fixed, does changing the depth-selection metric improve the recovered student's real capability? | [`depth_margin_selection/`](depth_margin_selection/) | COMPLETE 2026-12-05 (round 8, $44.6419; dms_generate, dms_resample, dms_select and dms_train closed): real margin +4.91 pp over D in thinking mode, pure gradient below D in both modes (one seed, descriptive). 2026-12-08: the real-margin arm's SECOND training seed 20260801 COMPLETE (dms_train_real_s20260801, $16.6257, closed): R-D thinking -0.35 at seed 20260801, +2.28 [-0.09, +4.69] over both seeds (REPORT_SEED2.md). 2026-12-14: the endpoint-preserving selection (R-FL with R's rounds 1-13 imported, U-FL-16) COMPLETE (dms_select_fl_20261214_163419, $1.1693, closed): R-FL kept 0,2,3,5,6,10,13,14,15,16,17,19,25,33,34,35; both inits checked and durable |
| `depth_residual_selection` — Depth residual selection: greedy 36 -> 16 by the local window residual-update error of bypassing a block | With the calibration task, the final structure and the recovery training fixed, does choosing the kept blocks by the local window residual-update error improve the recovered student's abilities over the KL, signed-gradient and real-margin selections? | [`depth_residual_selection/`](depth_residual_selection/) | COMPLETE 2026-12-06 ($16.3935; drs_select and drs_train closed): the residual arm is not distinguished from D in either mode (+0.70 / -0.53 pp) and is below the real-margin arm in thinking mode (-4.21 pp); its init and final kept on the relay; waiting for the maintainer's review (REPORT.md section 9) |
| `depth_end_residual_selection` — Depth end-residual selection: greedy 36 -> 16 by the absolute end-of-stack representation change of actually bypassing a block | With the same calibration data and recovery training, does choosing the kept blocks by the absolute change of the end-of-stack representation (before the final norm) when a block of the current student is actually removed give a better recovered student than the KL, signed-gradient, real-margin and local window residual selections? | [`depth_end_residual_selection/`](depth_end_residual_selection/) | COMPLETE 2026-12-07 ($21.0545; ders_select and ders_train closed): the end-residual arm is not distinguished from D in thinking mode (-0.70 pp) and below it in non-thinking mode (-2.98 pp), below the real-margin arm in thinking mode (-5.61 pp); its init and final kept on the relay; the maintainer chooses the second-seed method (REPORT.md section 7) |
| `ffn_attention_allocation` — FFN / attention allocation: moving capacity between the FFN and attention at the same ~2x compression | Near the ~2x FFN + attention baseline, does moving parameters from the FFN to attention, or from attention to the FFN, change reasoning after the same recovery? | [`ffn_attention_allocation/`](ffn_attention_allocation/) | training and evaluation COMPLETE 2026-12-24 (faa_train_20261223_170329, $40.9459; build $0.5695), for review: two FFN / attention splits near SOB1's ~2x FFN + attention arm (FFN 3,200 / 24 query heads and FFN 4,480 / 8 query heads, 8 KV heads, 36 blocks), trained 9,701 steps at once on one pod with two L40S and evaluated in both modes; after recovery, static fluid core, seed 20260726: Q24 above the central split, Q8 below, in both modes (registered Holm decision). Not every registered analysis: the two new arms' untrained initializations were never evaluated formally on eval-set-1, so initialization damage and recovery are unmeasured (a design / execution deviation, kept) |
| `module_output_supervision` — Module-output supervision: Q24 recovered with each block's attention / FFN output supervised | With Q24's structure, untrained init, data and recovery budget fixed, does supervising each block's attention output and FFN output against the teacher's improve the recovered model's reasoning and generation behaviour? | [`module_output_supervision/`](module_output_supervision/) | coefficient diagnostic COMPLETE 2026-12-26 (mos_diag, $0.5034; sealed NO COEFFICIENT under the seven hard criteria); rule revision r1 ($0): lambda 3.8 PROPOSED and NOT FROZEN (open: joint / split gradient consistency, closed only with a recorded basis); the mos_numerics check prepared and dry-run, not granted; review plan only, mos_train not issued; for review (FAA's Q24 + per-token relative MSE on every block's attention and FFN output) |
| `multi_operator_initialization` — Multi-operator initialization: how width and depth share the parameter deletion at a fixed budget | With the final parameter budget fixed, how should width (the existing attention + FFN initialization) and depth (U-FL's uniform selection, previous-kept fill and recurrent sharing) share the deletion? | [`multi_operator_initialization/`](multi_operator_initialization/) | round 1 STOPPED by the maintainer 2026-12-29 (moi_train closed, $19.2782); robust calibration moi_recal COMPLETE ($0.329, closed); robust MOS recovery moi_robust_train_20261229_232138 COMPLETE 2026-12-30 (kind closed): the hybrid with lambda 7.2 x the 68-term robust MOS vs Q24 + MOS on the 570-item static fluid core, thinking 270 vs 294 (-4.21 pp, p 0.0485: mos_q24_BETTER), non-thinking 223 vs 243 (-3.51 pp, p 0.089: NOT_DISTINGUISHED); one seed; round 1 (~2B) CLOSED by the maintainer 2026-12-30 (Q24 + MOS the ~2B baseline); round 2 redirected 2026-12-30 (the ~1B proposal superseded): three ~1.66B candidates W24 / W16 / D24 from the untrained Q24 init; accepted in the 2026-12-31 review; moi_r2_prep COMPLETE in two attempts ($1.5476, kind closed): lambda 1.4 / 2.4 / 5.0 frozen with FFN exclusions, formal plans derived; the third review's three-pod parallel training COMPLETE 2027-01-01 (moi_r2_train closed, $63.0037 in all; a cross-pod relay allocator): thinking W24 217, W16 195, D24 205 of 570, every pair NOT_DISTINGUISHED (Holm m = 3; W24 - W16 +3.86 pp, p 0.057, Holm 0.170), the non-thinking family descriptive only (serial gate); all three below the ~2.029B Q24 + MOS baseline (294); round 2 CLOSED -- INCONCLUSIVE by the maintainer 2027-01-01 after an independent review ($63.0095 settled; W24 the ~1.66B exploratory first choice, not a baseline; Q24 + MOS lambda 3.8 stays the baseline); round 3 (~1.39B: R3-W24 Q24 + FFN 896, R3-W16 Q16 + FFN 1,568, R3-D24 Q24 + FFN 1,920 on 28 blocks, from round 2's untrained W24 init) accepted in the 2027-01-01 review (FFN alignment 32 for round 3); moi_r3_prep COMPLETE in one attempt ($0.8644, kind closed): lambda 1.8 / 2.0 / 4.4 frozen, formal plans derived, the round's allocator created at $0; the formal training READY_FOR_REVIEW: need $81.4321, short $53.3997 |

## Runs

**329** run(s) are registered for this stage's
experiments. An experiment's plans, analyses, results, history,
validations and runs are all inside its own directory; the
canonical run list, across every stage, is
[`../../index.json`](../../index.json).

## Canonical configs

`configs/` is the source of truth. A run's manifest records
the config path and hash it ran under.

* `configs/stages/stage-1/c2_full_search_cuda/c2_full_search_cuda.json`
* `configs/stages/stage-1/c2_full_search_perf/c2_full_search_performance.json`
* `configs/stages/stage-1/c2_state_eval_cert/c2_state_eval_certification.json`
* `configs/stages/stage-1/depth_end_residual_selection/design.json`
* `configs/stages/stage-1/depth_margin_selection/design.json`
* `configs/stages/stage-1/depth_merge/design.json`
* `configs/stages/stage-1/depth_reasoning_importance/design.json`
* `configs/stages/stage-1/depth_recurrence/design.json`
* `configs/stages/stage-1/depth_residual_selection/design.json`
* `configs/stages/stage-1/ffn_attention_allocation/design.json`
* `configs/stages/stage-1/module_output_supervision/design.json`
* `configs/stages/stage-1/multi_operator_initialization/design.json`
* `configs/stages/stage-1/phase_c1/authorization.json`
* `configs/stages/stage-1/phase_c2_baseline_completion/baseline_completion_authorization.json`
* `configs/stages/stage-1/phase_c2_full_search/full_search_authorization.json`
* `configs/stages/stage-1/phase_c2_replay/c2_replay_artifacts.json`
* `configs/stages/stage-1/phase_c3/batching_refactor_cuda.json`
* `configs/stages/stage-1/phase_d1/d1_replay_artifacts.json`
* `configs/stages/stage-1/projected_residual/design.json`
* `configs/stages/stage-1/qwen3_0p6b_from_4b_thinking.json`
* `configs/stages/stage-1/qwen3_0p6b_from_4b_thinking_contribution.json`
* `configs/stages/stage-1/reasoning_inheritance/design.json`
* `configs/stages/stage-1/single_operator_budget/design.json`
* `configs/stages/stage-1/source_sets.json`
* `configs/stages/stage-1/teacher_parent_initialization/design.json`
* `logs/stages/stage-1/phase_c2/plans/phase_c2_full_search_protocol.json`
* `logs/stages/stage-1/phase_c3/plans/a3_design.json`
* `logs/stages/stage-1/phase_c3/plans/c3_preregistration.json`
* `logs/stages/stage-1/phase_d1/plans/d1_design.json`
* `logs/stages/stage-1/phase_d2/plans/d2_preregistration_v3.json`
* `logs/stages/stage-1/phase_d3/plans/d3_registration_v1.json`

## Canonical data and artifact manifests

A dataset manifest lives beside the data it describes, and
an artifact lives outside git with its manifest. Neither is
copied here.

* `data/stages/stage-0/warmup/holdout_v1.manifest.json`
* `artifacts/stages/stage-1/qwen3_0p6b_init_v0`
* `artifacts/stages/stage-1/state_eval_v1`
* `artifacts/stages/stage-1/e8_contribution_init_v1`

## Decisions

* logs/stages/stage-2/teacher_modes/budget/decisions.md -- 2026-10-27: the next research programme (Research A and B) opened at $0
* logs/stages/stage-1/reasoning_inheritance/budget/decisions.md -- 2026-11-13: RI-S1 opened; 2026-11-14: RI-S1 complete; 2026-11-14: volumes retired, checkpoints on the dev box only; 2026-11-14: RI-S1 closed; 2026-11-14: review fixes (teacher prompt check, tombstones, A-MIX relay copy, the next round's layer-merging plan); 2026-11-14: third review (M-act, literature, decision rule, retirement tool, 24 relay weights retired, RI-LM1 prepared); 2026-11-15: fourth review (Holm over both registered comparisons, per-candidate durability, capability sealing, reuse by identity, centered Pearson moments, candidates kept as D + delta); 2026-11-15: RI-LM1 granted, executed, closed (both merges WORSE than deletion; relay deltas retired)
* logs/stages/stage-1/teacher_parent_initialization/budget/decisions.md -- 2026-11-17: TPI1 prepared at $0 (first experiment of the new round); 2026-11-17: granted; 2026-11-17: training session lost to the provider, resumed; 2026-11-18: COMPLETE and closed (primary NOT_DISTINGUISHED; relay weight copies retired); 2026-11-18: A becomes the research's default baseline (driver repairs and the protocol re-check, $0)
* logs/stages/stage-1/teacher_parent_initialization/budget/decisions.md -- 2026-11-18: A becomes the research's default baseline
* logs/stages/stage-1/single_operator_budget/budget/decisions.md -- 2026-11-19: SOB1's protocol fixed; dev-box checkpoint retirement
* the maintainer's brief of 2026-11-26 (DMR1: three variants; variant 1 first, after review)
* the maintainer's brief of 2026-11-28 (v1-new registered beside V1; one seed per condition)
* the maintainer's brief of 2026-11-26 (DMR1: variants 2 and 3 prepared, not authorized)
* the maintainer's brief of 2026-11-28 (variant 2: both initializations x seed 20260726, at $0 to READY_FOR_REVIEW)
* the maintainer's stage correction of 2026-11-28 (Stage 1 research, Stage 3 recovery; moved from stage-6, AGENTS.md 4.8 clarified)
* the maintainer's reviews of 2026-12-13 (V3-MSE-R main results accepted, the V2 route cancelled; closeout complete after the second review)
* the maintainer's brief of 2026-12-02 (P1: gradient-based reasoning importance for depth selection; measurement only, $8.00 + $1.00)
* the maintainer's brief of 2026-12-03 (preparation of the depth-selection-metric comparison; stop at READY_FOR_REVIEW)
* the maintainer's review of 948d4e6c (2026-12-03: repairs, execution chain, re-derived budget and storage; stop at READY_FOR_REVIEW, generation awaiting its own authorization)
* the maintainer's brief of 2026-12-03, third round (dms_generate only, $2.06 / $3.09 / $1.00; stop at READY_FOR_DATA_REVIEW)
* the maintainer's brief of 2026-12-03, fourth round (verdict repairs, re-read of existing outputs, two approved negative-construction rules; no paid generation; stop at READY_FOR_DATA_REVIEW)
* the maintainer's review of 2b8c3717 (2026-12-03, fifth round: four verdict repairs, per-item readings, resample preparation at $0; stop at the data review and resample authorization boundary)
* the maintainer's review of 9a911a62 (2026-12-03, sixth round: dms_resample A+B granted, $1.56 / $2.34 / $1.00; the open QA and tool turns; stop at READY_FOR_DATA_REVIEW)
* the maintainer's seventh-round brief (2026-12-04: evidence-backed preference pairs where no correct response exists; contract v2; stop at READY_FOR_DATA_REVIEW)
* the maintainer's brief of 2026-12-04 (a fourth depth-selection metric: the local window residual-update error; preparation only, $0; stop at READY_FOR_REVIEW)
* the maintainer's review of 8d598afe (2026-12-04: design accepted in principle; $0 repairs, grant ledger, final-on-relay storage plan, a separate review branch; stop at READY_FOR_REVIEW)
* the maintainer's approval of d1ce6c28 (2026-12-04, third brief: two execution-chain repairs; the budget, the storage plan and the formal execution once depth_margin_selection closes out)
* the maintainer's brief of 2026-12-06 (one more depth-selection method: the absolute end-of-stack residual of an actual bypass; preparation only, $0; stop at READY_FOR_REVIEW)
* the maintainer's approval of 4f920a75 (2026-12-06: review repairs at $0, then the formal selection, initialization, one-seed recovery, evaluation and closeout; grants in sequence)
* the maintainer's brief of 2026-12-23 (FFN / attention capacity allocation near the ~2x baseline; $0 preparation only; two new arms trained at once on two L40S; stop at READY_FOR_REVIEW)
* the maintainer's decision of 2026-12-23 (preparation accepted; $50 top-up; project cap $1,515 -> $1,565; the quote repair, then faa_build only; faa_train after the build's review)
* the maintainer's decision of 2026-12-23 (the build accepted; faa_train granted: training, both modes' evaluation, analysis and closeout; seed 20260726 only)
* the maintainer's brief of 2026-12-26 (Q24 + attention-output / FFN-output relative MSE; one candidate, one seed; $0 preparation to READY_FOR_REVIEW; the diagnostic and the training as two separate requests)
* the maintainer's brief of 2026-12-27 (round 1: one hybrid at ~2B and Q24 + MOS seed 20260801 in parallel; round 2 registered; $0 preparation only; deletions approximate, query heads >= 24)
* the maintainer's brief of 2026-12-28 (round 1's hybrid: 24 heads, FFN 4,864, 28 blocks; round 2: width-only ~1B, hybrid 2:1 and 3:1 registered; the preparation chain's limited repairs; $0 only)
* the maintainer's second brief of 2026-12-28 (the takeover's source verification and the quote's accounting first; moi_prep authorized at $1.5243 cumulative; attempt 1 failed, the next one over the ceiling by $0.1155: stopped)
* the maintainer's decisions of 2026-12-28 raising moi_prep to $1.6398, then $5.00 (「直接给你5美元，继续直到成功」): attempt 3 COMPLETE
* the maintainer's sixth brief of 2026-12-30 and its supplement (round 2 redirected: the ~1B proposal superseded; W24, W16 and D24 from the untrained Q24 init, three pairs; $0 preparation only)
* the maintainer's review of 2026-12-31 (the candidates and statistics accepted; the calibration evidence's integrity, resume and engineering repaired at $0; moi_r2_prep authorized at $2.8576 + $1.00; sequential single-L40S training W24 -> W16 -> D24 with each final relocated to the dev box)
* the maintainer's second review of 2026-12-31 (three independent single-L40S pods in parallel, cap $1,705, conditional on a worst-case storage fit at $0: the condition fails; stopped at review)
* the maintainer's third review of 2026-12-31 (three independent pods kept; historical relay weights retired under 2.5; a cross-pod allocator with unified admission; launch directly once every condition holds): built at $0, trained, evaluated and closed out 2027-01-01
* the maintainer's acceptance of 2027-01-01 after an independent review (the $0 corrections of the training-scale readings, D24's position map and the causal wording; D24's eight shared blocks; FAA Q8 retired; round 2 CLOSED -- INCONCLUSIVE, no second seed, no new test)
* the maintainer's brief of 2027-01-01 after round 2's closeout review (round 3: three ~1.39B candidates from round 2's untrained W24 init, the same recovery recipe, three pods; $0 design, implementation, entry checks and quote only, stopped at READY_FOR_REVIEW)
* the maintainer's review of round 3's preparation of 2027-01-01 (the design and the 32 alignment accepted; three $0 fixes; moi_r3_prep authorized at $2.777 + $1.00; after it the $0 formal plans and a new quote; no moi_r3_train grant, top-up or cap raise)

## Current status

**Complete for the canonical recipe; the operator search is the open work.** `qwen3_0p6b_init_v0` exists and is pinned. Phase A ended `unresolved_equivalence` with no winner; Phase B resolved one, but by a margin its own record puts at about 3.6% of a single correct answer, and its winner is not distinguishable from Phase A's leader. Phase C1 — the ATTENTION isolation that would give the first operator-level causal claim — is authorized and has never been executed. The figures are in `logs/state/experiment_index.md`, which owns them.

Money, authorizations and what is running right now are not
here: they belong to each experiment's `budget/` (index: [`../../budget.md`](../../budget.md)) and
[`../../state/`](../../state/).
