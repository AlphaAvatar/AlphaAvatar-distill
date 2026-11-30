# DMR1 variant 2 (revised 2026-11-29): recurrent execution of SOB1's kept blocks and of v1-new's blocks

Stage 1 owns this variant: it is structural-initialization and reasoning-inheritance research, from a
teacher-derived student before any recovery; the training that tests it is Stage 3 recovery (`stage3_recovery`, its
registered recipe and packing). It is DMR1's second variant (review report:
[`../reasoning_inheritance/DMR1_REVIEW.md`](../reasoning_inheritance/DMR1_REVIEW.md), section 0Y for this revision,
0R and 0S before it; variant 1 and v1-new: [`../depth_merge/README.md`](../depth_merge/README.md)). Variant 3
(per-iteration hidden-state distillation) is NOT STARTED; its term is kept in section 4 as designed. Stage 6 is not
started.

**Status (2026-11-30 UTC): V2-D COMPLETE; the new V2-M NOT EXECUTED.** V2-D (`depth_loop_kept`) was granted alone
(2026-11-29), trained in full at seed 20260726 and evaluated in both modes (`dmr1_loop_train_20261129_142639`,
final `b5d60710…` on the relay); R1 = V2-D − D is in
[`results/recurrence_seed20260726.json`](../../../../logs/stages/stage-1/depth_recurrence/results/recurrence_seed20260726.json)
and the review report's section 0Z. Its grant is closed for its arm, the remainder void. V2-M is not granted and
not run; R2-R4 wait for it. The design below is unchanged (its `status` line keeps its 2026-11-29 preparation
wording: the design is bound by hash into the proposal V2-M would run under).

The maintainer's 2026-11-29 brief replaced V2-M: it now executes v1-new's own blocks -- each long removed run merged
into its OWN layer after the unchanged kept layer -- instead of V1's alpha-merged blocks, which include the preceding
kept layer (merge(2,3,4,5) in the brief's example). The earlier V2-M (`depth_loop_merged`) is kept as a record under
the design's `superseded_2026_11_29` and is no arm; it is not run as a third condition.

| file | what it is |
| --- | --- |
| [`configs/stages/stage-1/depth_recurrence/design.json`](../../../../configs/stages/stage-1/depth_recurrence/design.json) | the recurrent-execution identity, one schedule per base (`schedules`), each arm's fixed base, the engine validation, the state probe, R1-R4, the compute accounting; the 16-block V2-M under `superseded_2026_11_29`, the 2026-11-26 selection under `superseded_2026_11_28` |
| [`recurrent_config.json`](../../../../configs/stages/stage-1/depth_recurrence/recurrent_config.json), [`recurrent_config_split.json`](../../../../configs/stages/stage-1/depth_recurrence/recurrent_config_split.json) | the two recurrent configs: KEPT (`3b8c0a8a…`, from `base_config.json`, `191c51bb…`) and SPLIT (`c83c6be5…`, from v1-new's `split_config.json`, `b79e231d…`) |
| [`execution.json`](../../../../configs/stages/stage-1/depth_recurrence/execution.json) | both arms' execution settings (expandable segments, single-tensor AdamW), adopted before the first step |
| [`logs/stages/stage-1/depth_recurrence/plans/proposal_dmr1_loop_train.json`](../../../../logs/stages/stage-1/depth_recurrence/plans/proposal_dmr1_loop_train.json), [`programme_budget.json`](../../../../logs/stages/stage-1/depth_recurrence/plans/programme_budget.json) | the two sessions' time, money and memory (proposed), and the gap before each issue |
| [`logs/stages/stage-1/depth_recurrence/plans/storage_plan.json`](../../../../logs/stages/stage-1/depth_recurrence/plans/storage_plan.json) | the relay's live room against the two sessions in each order, as is and with each candidate freed |
| [`scripts/stages/stage-1/depth_recurrence/`](../../../../scripts/stages/stage-1/depth_recurrence/) | `schedule.py` (schedules, configs, each arm's recurrent init record), `engine_check.py`, `launch.py`, `tests/` |
| `src/aadistill/initialization/adapters/recurrent_depth.py`, `recurrent_depth_vllm.py`; `src/aadistill/training/hidden_state.py` | the core: the family (HF and vLLM), the trainer's hidden-state term and its eval-only state probe |

## 1. Question and conditions

What does recurrent execution add over single execution at SOB1's depth selection? One training seed (20260726),
four conditions:

| | single execution | recurrent (36 logical layers) |
| --- | --- | --- |
| SOB1's 16 kept blocks (2,003,851,776 parameters) | D: SOB1 depth_only (sealed, reused) | V2-D `depth_loop_kept` |
| v1-new's 18 blocks (2,205,713,408 parameters) | v1-new: depth_merge_split (sealed, reused) | V2-M `depth_loop_split` |

Each recurrent condition starts from its base's TRAINING-PRE initialization, never from a recovered final: v1-new's
trained final (`2ffba057…`) is the single-execution control, not V2-M's starting point.
- R1 = V2-D − D and R2 = V2-M − v1-new each hold the parameters fixed and change only single vs recurrent execution.
- R3 = V2-M − V2-D and R4 = (V2-M − v1-new) − (V2-D − D) compare the two WHOLE schemes: 16 vs 18 blocks and two
  initializations, never "only the initialization".

All four are descriptive single-seed estimates with item-paired group-bootstrap intervals and no test. No
parameter-matched arm is added (the maintainer, 2026-11-29), and no mechanism is concluded.

## 2. The schedules (from the real mappings)

Block j runs once per teacher layer of its span S_j, consecutively; logical layer p stands where teacher layer p
stood (0-based spans; `schedule.py schedule --base <KEPT|SPLIT>`).

| V2-D (KEPT) | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | | |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| span | 0 | 1-3 | 4 | 5 | 6 | 7-9 | 10-11 | **12-17** | 18 | 19-21 | 22 | 23 | **24-28** | 29-30 | 31-33 | 34-35 | | |
| executions | 1 | 3 | 1 | 1 | 1 | 3 | 2 | **6** | 1 | 3 | 1 | 1 | **5** | 2 | 3 | 2 | | |

| V2-M (SPLIT) | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| span | 0 | 1-3 | 4 | 5 | 6 | 7-9 | 10-11 | **12** | **13-17** | 18 | 19-21 | 22 | 23 | **24** | **25-28** | 29-30 | 31-33 | 34-35 |
| kind | kept | absorbed | kept | kept | kept | absorbed | absorbed | kept | separate | kept | absorbed | kept | kept | kept | separate | absorbed | absorbed | absorbed |
| executions | 1 | 3 | 1 | 1 | 1 | 3 | 2 | **1** | **5** | 1 | 3 | 1 | 1 | **1** | **4** | 2 | 3 | 2 |

In 1-based teacher layers: V2-D calls layer 13 six times and layer 25 five times; V2-M calls the original layer 13
once, then M(14-18) five times, and layer 25 once, then M(26-29) four times. The seven short runs keep v1-new's
merge (V1's blocks, byte for byte) and loop over the teacher layers they cover. v1-new's threshold (a run of three or
more removed layers becomes its own block) is not widened to every run. Both schedules have 36 logical layers; the
core takes a schedule as data (`schedule_from_spans`), and nothing in `src/aadistill` names a count or a span.

**What an iteration is.** A whole Qwen3 decoder block -- input RMSNorm, attention with q/k RMSNorm and RoPE, residual
add, post-attention RMSNorm, gated FFN, residual add -- with the block's shared parameters. Each iteration's input is
the previous one's output; the same token keeps its position id at every iteration; each logical layer has its own KV
cache entry (36 for each arm). Gradients flow through every iteration and sum into the shared parameters (tested on
both real schedules at tiny width).

## 3. The initializations, and how they are bound

Each arm's base is fixed by the design (`arms.<arm>.base`), with no selection; no search, statistics pass or merge is
re-run:

| arm | base | single-execution control |
| --- | --- | --- |
| `depth_loop_kept` | KEPT: SOB1's depth init (record `413686f2…`, weights `76c8ca19…`) | SOB1's `depth_only` seed-20260726 final `5635c33e…` and sealed sets |
| `depth_loop_split` | SPLIT: v1-new's COMPLETE build record (`81f0a40f…`, weights `1d556a8d…`, artifact `75428050…`), the one v1-new's committed plan binds | v1-new's seed-20260726 final `2ffba057…` and sealed sets |

The recurrent init is the base's weights, byte for byte, with the base's recurrent config. Its identity is weights
AND config: `execution_digest(weights, config)` (KEPT `c09176af…`, SPLIT `345038fe…`). Commands:
- `schedule.py config --base <KEPT|SPLIT> [--write]`;
- `schedule.py init-record --arm <arm> --write` writes `inits/<KEPT|SPLIT>/init_record.json`;
- `plan.py --arm <arm> --init-record <it> --write` writes the arm's plan.

`init_record_problems` refuses anything else: another base than the arm's, a record of another arm, another base's
config, another schedule, or a digest that is not the execution digest. The earlier V2-M's record
(`inits/MERGED/init_record.json`) and plan stay as written; the design pins them by sha256.

## 4. Variant 3's hidden-state term (NOT STARTED; kept as designed 2026-11-26)

    L = 0.25 L_CE + 1.0 L_KD + lambda_hidden L_hidden,    lambda_hidden = 1.0

| | |
| --- | --- |
| pairs | every logical layer p with teacher layer p: 36 pairs |
| what is compared | the raw output of the whole block call (residual stream after the block), student and teacher alike, before any final norm; the last logical layer against teacher layer 35's raw output. The final RMSNorm's output reaches the loss only through the head (CE / KD) |
| iterations | every iteration of a looped block, the first included |
| single-execution blocks | included (0, 4, 5, 6, 18, 22, 23): the one-iteration case of the same rule |
| rows | the KD rows (assistant prediction positions): row t is the position whose state predicts token t + 1, the same rows, with no extra offset, whose final states reach the head for KD |
| error | per (pair, row) `||s - h||^2 / ||h||^2`: a per-position **relative** squared error (each term divided by that row's target energy), not ordinary MSE (whose scale would follow the residual norm at each depth and position); dimensionless, the width cancels, not bounded above |
| normalization | the step's sum over pairs and rows / (36 x the step's KD rows) |
| teacher side | the same packed ids, no position ids (cross_context), no gradient; layer outputs by forward hooks in the forward the KD sketch comes from, each layer once; targets only, never the student's input |
| student side | handed over by the model's own logical-layer loop, outside the checkpointed block calls (a recomputation never registers it twice); no detach between iterations |

lambda_hidden = 1.0 is a **proposal**, not tuned and not validated (no search, no eval-set-1 reading); 0.25 is an
equally unvalidated alternative, not a "KD-dominant" setting. Measured at $0 on the dev box's CPU
(`logs/stages/stage-1/depth_recurrence/plans/step0_diagnostic_20261126.json`) is only the scalar size at step 0: on
the KEPT recurrent init the hidden term is 14.56 against KD 12.30. That does not make their gradient contributions
similar (not measured); the global gradient-norm clip rescales the summed gradient and so neither guarantees that KD
dominates nor changes the terms' shares; and it bounds the gradient's norm, not AdamW's per-coordinate update. The
same diagnostic shows the untrained init itself starts degenerate (CE 12.46 against the single-execution base's
3.46 on the same two sequences): evidence about this initialization, not a verdict on recovery training, and no
reason to change the registered schedule, scaling or initialization. Review report, section 5.

## 5. Training, evaluation, compute

SOB1's depth recipe for both arms, compared field by field (`plan.py`): only the names, run name, paths,
`lineage.initialization` and the eval-only `state_probe` change (`stage` stays `stage3_recovery`). The two plans
differ in the initialization, the structure (`initialization.execution`, the checkpoint sizes) and the names.
- **Same as the single-execution controls:** the teacher lineage, data, proportions, order, packing (sequential,
  truncation allowed, causal attention), sequence length, 9,701 steps and pre-packing token budget. No hidden-state
  term. Recurrence deepens the computation per token and adds no training token; the loop arms are not shortened to
  match FLOPs.
- **Execution settings:** both arms train from their first step under v1-new's measured memory remedy
  (`execution.json`: expandable segments, AdamW's single-tensor implementation), bound into each plan and its
  authorization and never into a config's hash; the first four steps' memory probe stays on.
- **Not the same compute:** each recurrent arm is parameter-matched with its own control, the two with each other not;
  no comparison is FLOPs- or latency-matched. Per training token the teacher's 36 layer forwards plus about 4
  forward-equivalents per logical layer (D 100, v1-new 108, each loop arm 180); decode work and KV cache 2.25x D's, 2x
  v1-new's. Measured GPU time, memory and evaluation time are reported.

Evaluation: SOB1's protocol verbatim, through vLLM 0.27.1 with the recurrent out-of-tree model (one KV cache per
logical layer); V2-D's sets ran under the same protocol hashes as D's and v1-new's. EACH session runs
`engine_check.py` on its own arm before any training -- the two schedules differ, so V2-D's PASS never stands for
V2-M:
- HF cached vs no-cache, and vLLM's greedy generation re-scored by HF, loaded at the formal evaluation's context
  (8,192);
- each against the same function as a stock model: the recurrent weights unrolled into a 36-layer Qwen3 (until
  2026-11-29 a stock model of the base's depth, a different computation: `design.json ::
  engine_validation.control_revised_2026_11_29`), built outside the evidence and removed after the check;
- a shared-cache fault that must fail;
- a FAIL trains nothing.
