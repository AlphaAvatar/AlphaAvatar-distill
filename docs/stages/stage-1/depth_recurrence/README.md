# DMR1 variant 2 (revised 2026-11-29): recurrent execution of SOB1's kept blocks and of v1-new's blocks

Stage 1 owns this variant: it is structural-initialization and reasoning-inheritance research, from a
teacher-derived student before any recovery; the training that tests it is Stage 3 recovery (`stage3_recovery`, its
registered recipe and packing). It is DMR1's second variant (review report:
[`../reasoning_inheritance/DMR1_REVIEW.md`](../reasoning_inheritance/DMR1_REVIEW.md), section 0Y for this revision,
0R and 0S before it; variant 1 and v1-new: [`../depth_merge/README.md`](../depth_merge/README.md)). Variant 3
(per-iteration hidden-state distillation) was revised by the maintainer on 2026-12-11 as **V3-MSE** (section 6): its
pre-training gradient diagnostic on R's init is the only authorized work; section 4 keeps the 2026-11-26 design as it
was. Stage 6 is not started.

**Status (2026-12-22 UTC, latest): U-FL's second training seed COMPLETE and ACCEPTED; the original U-FL's two-seed check is complete and the current depth-selection exploration ends** ([`UFL_SEED2.md`](UFL_SEED2.md) sections 14-15). `v3_mse_ufl_train_s20260801_20261221_060914` trained 9,701 steps and evaluated both modes ($28.5242 over two attempts, of $36.1008). U-FL − R is positive at both seeds in both modes (both seeds: thinking +5.26 pp [+2.54, +7.94], non-thinking +6.93 pp [+4.22, +9.74]); the U-FL seed difference's intervals contain 0, which is not read as equivalence or proven stability. Limits: fixed-checkpoint item-group bootstrap, development-exposed eval-set-1, no multiplicity correction, two seeds. The maintainer made the original U-FL's uniform selection, previous-kept fill and recurrence + MSE the fixed structural reference for later related experiments; R stays the historical depth baseline; Stage 1 stays OPEN. This is a research-priority decision, not a proof that uniform selection is optimal, that layer selections are equivalent or that reasoning is independent of specific layers. The engine check's `vllm_generation` (vLLM generates each model's continuation, HF re-scores it) is sensitive to which continuation was generated; the frozen gate is unchanged. A $0 plan to compare every path along one pre-fixed continuation ([`ENGINE_CHECK_FIXED_CONTINUATION.md`](ENGINE_CHECK_FIXED_CONTINUATION.md)) is kept as an unstarted follow-up engineering item: not implemented, quoted or GPU-validated. The round was closed out on 2026-12-22 ([`UFL_SEED2.md`](UFL_SEED2.md) section 15, item 6).

**Status (2026-12-20 UTC): U-FL's second training seed PREPARED at $0, READY_FOR_REVIEW; nothing granted**
([`UFL_SEED2.md`](UFL_SEED2.md)). The maintainer closed FL-Next and the current layer-selection and fill-rule
exploration, and asked for the original U-FL (uniform selection, previous-kept fill, the untrained copy init,
recurrence + MSE) to be trained once more at seed 20260801 from its sealed untrained init, as a repeatability check.
The kind `v3_mse_ufl_train_s20260801` trains `depth_loop_ufl_mse` under its own registered design
(`ufl_training_design_s20260801.json`); its plan differs from seed 1's frozen plan only in the seed and what the seed
derives (42 of 590 leaves). The seed controls the data order (and the validation order) alone; the pack, its packing
and the evaluation's sampling seeds are unchanged. Quote $27.86 expected, $36.1008 cap and ceiling, $1.00 reserve, one
L40S; the project cap is $2.38 short (proposal: $1,510 -> $1,515), the balance suffices. The FL round's 2026-12-17
"no second seed for now" is superseded for U-FL by this decision; R-FL, R-FL-Next and U-FL-Next get no further seed.

**Status (2026-12-20 UTC): FL-Next COMPLETE and ACCEPTED** ([`FL_NEXT.md`](FL_NEXT.md), its header and
section 13.3). One pair session (`v3_mse_fl_next_train_20261219_124641`, $53.6149) trained and evaluated both arms; the
maintainer accepted the execution, the main results, the evaluation binding and the closeout, and asked for a $0
wording revision only. Under this seed, the fixed recovery budget and the recurrence + MSE recipe, the next-kept fill
showed no overall gain: R-FL-Next fell below R-FL in both modes; U-FL-Next's point estimate is slightly lower, its
difference not distinguished from zero (no proof of equivalence). Single seed, development-exposed eval-set-1,
fixed-checkpoint item-group bootstrap, no multiplicity correction; not widened to "the next-kept fill is generally
worse". No second seed of R-FL-Next or U-FL-Next; the next-kept fill does not replace the current schemes. R stays the Stage 1 depth baseline
and Stage 1 stays OPEN; finals, inits and evidence stay as registered; not merged to main.

**Status (2026-12-19 UTC): FL-Next science ACCEPTED, its revision PREPARED at $0, nothing granted;
U-FL-Merge training running** ([`FL_NEXT.md`](FL_NEXT.md) section 13). The maintainer accepted both arms' science and
asked for five $0 items before any top-up. All five are done; nothing has been fetched, retired, granted, issued or
run.

- The dev box is cleaned: 1.023 GiB freed (df). Its lowest remaining stage keeps 2.358 GiB.
- The two FL finals' relocation is implemented and dry-run (`relocate_dms_option_a.py --fl-next-final`).
- The frozen pins hold through a verified relocation (`artifact_location.pinned_record_holds`).
- The quote counts only what has not happened yet.
- The issuer runs separate pre-issue checks (`Variant.issue_checks`); a real dry run refused at $0. In the second
  revision (2026-12-19) they check the attempt being issued: its cap, arm and resume against what the kind has
  left, the relay's held save points, and evidence room per arm (seven checks).

**Status (2026-12-18 UTC): FL-Next PREPARED at $0, nothing granted; U-FL-Merge training running**
([`FL_NEXT.md`](FL_NEXT.md), [`UFL_MERGE.md`](UFL_MERGE.md)). The maintainer's brief of 2026-12-18: finish U-FL-Merge
as frozen (`ufl_merge_train_20261218_114503`, granted after the review of `0094f9d7`), and prepare two new arms that
keep R-FL's and U-FL's kept layers and untrained weights but fill each deleted logical position with the NEXT kept
layer's block (`a_next(p) = min{k in K : k >= p}`, the core's `layer_merge.spans_to_next_kept_block`): V3-MSE-R-FL-Next
and V3-MSE-U-FL-Next, each compared with its original arm in both modes, trained together in one pair session after
U-FL-Merge's closeout. The four execution counts of the brief hold; both arms reuse their original arm's weights and
relay copy byte for byte; their real plans differ from the original plans only in the declared leaves (67 of 584).
The pair needs $72.8696 (expected $55.43) and 12.53 GiB more relay room than U-FL-Merge's closeout leaves; the
proposal recommends a $45 top-up and cap, and moving the two FL finals to the dev box. Nothing issued or run.

**Status (2026-12-18 UTC, later): U-FL-Merge BUILT** ([`UFL_MERGE.md`](UFL_MERGE.md) sections 7 and 10). Granted
after the review of `63b86106` (the $50 top-up arrived; the project cap rose to $1,465), `ufl_merge_build` finished in
two attempts for $1.2174: the first did the statistics and all 20 alignments and failed on a missing work directory,
and the second took that evidence over and built, checked, put and handed off the init (`0cb46f99…`). Every check
passed. The init is adopted (`inits/UFLM/`) and archived on the dev box; its relay copy stays as the training's input.
The real training plan differs from the reviewed projection only in the values the build filled. `ufl_merge_train`
is not granted; $70.1416 is left under the cap.

**Status (2026-12-18 UTC): U-FL-Merge revised at $0 after the review of `f9e0acff`, READY_FOR_REVIEW again**
([`UFL_MERGE.md`](UFL_MERGE.md)): the candidate and the U-FL comparison are accepted; the build's `--resume` now takes
over the build's own evidence (it restored nothing before), the round's init and final are archived on the dev box
with their relay copies removed after verification (the dev box cleaned first: 3.00 GiB released, 33.50 GiB free),
and the quote and proposals are regenerated. Still nothing granted, issued or run; the training remains $22.641 short
under the $1,415 cap.

**Status (2026-12-17 UTC): U-FL-Merge PREPARED at $0, READY_FOR_REVIEW** ([`UFL_MERGE.md`](UFL_MERGE.md)). The
next question (maintainer brief 2026-12-17): with U-FL's recurrent structure and V3-MSE-R's recovery fixed, does
initializing each shared block from the aligned equal-weight merge of its teacher span (`M-align-eq`: RMSNorm gains
folded, members aligned onto U-FL's anchor, 1/|S| on every slot, singletons unchanged) beat copying the anchor? Layer
selection is paused. Implemented and checked at $0: the core merge, the build driver, the arm
`depth_loop_ufl_merge_mse` and two kinds (`ufl_merge_build`, `ufl_merge_train`), the training design and the projected
plan (no change outside declared fields against U-FL's), CPU tiny-model checks. The real init is NOT built (a paid
L40S build, $1.44 expected, cap $3.00). Training ($27.34 expected, cap $38.00) does not fit what is left: $22.641
short with the build. Nothing granted, issued or run.

**Status (2026-12-17 UTC): FL Phase B COMPLETE and reviewed (single seed, exploratory); no second seed for now**
([`V3_MSE_FL_RESULT.md`](V3_MSE_FL_RESULT.md), revised after the review). Granted 2026-12-15 after the review of
`649a0034` (last recovery-path fixes in [`V3_MSE_FL_PHASE_B_MODEL_SAFETY.md`](V3_MSE_FL_PHASE_B_MODEL_SAFETY.md)
section 12); `v3_mse_fl_train_20261215_153450` ALL_DONE in one attempt, $54.7794, kind closed.
- On the 570-item static fluid core, this seed's overall accuracy point estimates for R-FL and U-FL are close to
  V3-MSE-R's (within 1 pp in both modes): no clear extra overall gain from FL. The intervals (item-group bootstrap
  at fixed checkpoints, no training randomness; eval-set-1 is development-exposed) still allow differences of
  several points either way, so equivalence is not established.
- Both exceed R by +4.2 to +8.4 pp, as V3-MSE-R does: an observation about the combined recipe (recurrence, the
  hidden-state term, the extra compute, layer selection), not a separation of their contributions.
- Thinking mode against V3-MSE-R: mean generated tokens +15.08% / +11.25%, context-limit hits 6.67% -> 14.91% /
  15.26%, degeneration stops 32.63% -> 29.12% / 26.14%.
- The maintainer's decision (2026-12-17): no second seed for now (a research-priority decision, not a finding of
  equivalence); R stays the baseline, Stage 1 stays OPEN; both finals, both FL inits and the evidence kept.

**Status (2026-12-15 UTC, after the maintainer's sixth review): the first model-safety round ACCEPTED; its remaining items fixed at $0, READY_FOR_REVIEW** ([`V3_MSE_FL_PHASE_B_MODEL_SAFETY.md`](V3_MSE_FL_PHASE_B_MODEL_SAFETY.md), sections 7-11).
Small files of a published checkpoint are checked by content before it is adopted (LFS by the server's sha256); a
published but incomplete final is repaired from this pod's bytes, else recovered from a legal checkpoint, else the
unit stops; the relay ledger counts stored objects once (shared LFS objects); a resumed run's loss curve and training
statistics read only the effective trajectory. AGENTS 4.1 gains the first-seed-first rule, P8.5 the storage-capacity
rule; the launcher refuses a Container Disk above the kind's own size. Phase B's 300 GB disk holds a derived 146.2 GB
peak; the storage history shows no unauthorized creation or expansion. Not granted.

**Status (2026-12-15 UTC, after the maintainer's fifth review): the save reliability ACCEPTED; Phase B's model safety and capacity counting fixed at $0, READY_FOR_REVIEW** ([`V3_MSE_FL_PHASE_B_MODEL_SAFETY.md`](V3_MSE_FL_PHASE_B_MODEL_SAFETY.md)).
A published final or save point is never deleted on an evidence copy pulled before it, a download that did not finish
or a foreign-bytes refusal: a takeover reads the relay's listing first, a reconciliation adopts or protects what the
relay publishes, and `relay.remove` / `put` refuse a prefix publishing other files (P1-A). A refused retry never lowers
what an earlier try of the same object may hold, and a takeover's ledger baseline counts an uncertain object at 0
(P1-B). No final or save-point copy starts after its latest start, the relay lock free or not (P2). On the same inputs,
with `relay.py` real over a stand-in of the hub's API and `run_unit` on both FL plans, the review base fails all 11
counterexamples and this tree passes all 14 scenarios; the earlier 36-run rehearsal passes again. Plans byte-identical,
quote unchanged, budget fundable, relay gate accepted. Not granted.

**Status (2026-12-15 UTC, after the maintainer's fourth review): the storage round ACCEPTED; Phase B's save reliability fixed at $0, READY_FOR_REVIEW** ([`V3_MSE_FL_PHASE_B_RELIABILITY.md`](V3_MSE_FL_PHASE_B_RELIABILITY.md)).
An uncertain upload is settled against the relay and never priced twice (P1-1); a resumed pair holds both finals
at once (P1-2: 16,032,911,360 B, a first training unchanged at 59.49 GiB); the final's wait for the relay lock is
bounded by the session's deadline (P2). A two-process replay with injected faults accepts every scenario; the
review base fails the four counterexamples in both arm orders. The launch's relay gate accepts 59.49 GiB of
62.297 GiB; the budget is fundable; the quote is unchanged; the plans re-derive byte for byte. Not granted.

**Status (2026-12-14 UTC, after the maintainer's third review): Phase A ACCEPTED; Phase B's storage made and its relay
capacity bug fixed, READY_FOR_REVIEW** ([`V3_MSE_FL_PHASE_B_STORAGE.md`](V3_MSE_FL_PHASE_B_STORAGE.md)). Relay transport copies
retired; R's init, R's seed-20260801 final and V3-MSE-R's final relocated to the dev box, verified; the relay holds
62.30 GiB of headroom for the pair's 59.49 GiB and the launch's relay gate accepts it. Relay objects are now priced at
formula + a measured allowance. Plans and quote unchanged in substance; the grant is the maintainer's.

**Status (2026-12-14 UTC, after the maintainer's review): Phase A COMPLETE, Phase B READY_FOR_REVIEW**
([`V3_MSE_FL_PHASE_A.md`](V3_MSE_FL_PHASE_A.md); fixes [`V3_MSE_FL_REVIEW_FIXES.md`](V3_MSE_FL_REVIEW_FIXES.md);
preparation [`V3_MSE_FL.md`](V3_MSE_FL.md)). Both endpoint-preserving 16-block inits exist, checked tensor by tensor,
reloaded and forward-checked bit for bit, durable on the relay (`dms_select_fl_20261214_163419`, $1.1693): U-FL-16
keeps 0,1,3,6,8,11,13,16,18,20,23,25,28,30,33,35; R-FL (R's rounds 1-13 imported, the fork round re-scored bit for
bit, rounds 14-20 searched) keeps 0,2,3,5,6,10,13,14,15,16,17,19,25,33,34,35. The two training plans are derived and
compared leaf by leaf with V3-MSE-R's; the pair's barrier, relay accounting, closeout, resume chain and dynamic budget
are repaired and rehearsed at $0. Phase B (cap $71.9681, expected $56.48) fits the $1,415 cap and the balance; it needs
about 17 GiB more relay storage (or two single-arm sessions one after the other) and the maintainer's grant.

**Status (2026-12-13 UTC): V3-MSE-R COMPLETE (single seed, exploratory); main results ACCEPTED by the maintainer's
review; closeout COMPLETE after the second (closeout) review** ([`V3_MSE_R_RESULT.md`](V3_MSE_R_RESULT.md); post-hoc
diagnostics [`V3_MSE_R_POSTHOC.md`](V3_MSE_R_POSTHOC.md)). R's untrained init executed on 36 logical layers with the per-token
hidden-state MSE at lambda 2.5 (`v3_mse_train_20261212_122313`, 9,701 steps, eval-set-1 in both modes): static fluid
core 143/570 thinking and 146/570 non-thinking against R's same-seed 120 and 97 (+4.04 pp [+0.52, +7.54], +8.60 pp
[+4.90, +12.22]); 35 of the 36 logical layers' hidden states closer to the teacher's (layer 0 slightly worse); 36
logical block executions per token against R's 16 (2.25x, the KV cache per token likewise), measured decoding 0.26-0.70x
R's. A combined effect of recurrence and the term; R stays the baseline; $27.0435 over two attempts, the grant closed.

**The V2 route is CANCELLED (maintainer 2026-12-13).** No further V2 experiment (V2-R included) is designed, prepared,
priced or run. V2-D and V2-M keep their records and conclusions below; nothing historical is deleted or rewritten.
V2-D is background to V3-MSE-R only: another initialization (SOB1 depth_only's kept layers), another executed schedule
(25 of 36 positions map to a different block; longest run 6 against V3's 9) and no hidden-state term.

Design and preparation: [`V3_MSE_R_TRAINING.md`](V3_MSE_R_TRAINING.md); the diagnostic: [`V3_MSE.md`](V3_MSE.md). Below,
V2's status as of 2026-11-30 (historical):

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
| error | per (pair, row) ‖s − h‖² / ‖h‖²: a per-position **relative** squared error (each term divided by that row's target energy), not ordinary MSE (whose scale would follow the residual norm at each depth and position); dimensionless, the width cancels, not bounded above |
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

## 6. V3-MSE (variant 3 revised, maintainer 2026-12-11): diagnostic COMPLETE; V3-MSE-R FROZEN, its recovery prepared

V3-MSE adds a hidden-state term on every logical layer to the recurrent execution of an init. It stays Stage 1 depth
initialization research; a recovery would use Stage 3's chain unchanged. Design:
[`configs/stages/stage-1/depth_recurrence/v3_mse_design.json`](../../../../configs/stages/stage-1/depth_recurrence/v3_mse_design.json)
(derived by `scripts/stages/stage-1/depth_recurrence/v3_mse.py design`); results and science:
[`V3_MSE.md`](V3_MSE.md).

| arm | init | parameter blocks | logical layers | auxiliary loss | this round |
| --- | --- | ---: | ---: | --- | --- |
| R | real margin (`stage1.depth.real_margin_v1`) | 16 | 16 | none | reused |
| v1.1-mix | real margin + Alpha | 16 | 16 | none | reused (closed out, weights retired) |
| V3-MSE-R | R's untrained init `a16c81ad…` | 16 | 36 | per-token normalized MSE, lambda 2.5 (frozen) | COMPLETE 2026-12-13 (`v3_mse_train_20261212_122313`), review accepted its main measurements |
| V3-MSE-Mix | v1.1-mix's untrained init | 16 | 36 | hidden-state MSE | intent registered only: no init, grant or run |

- **No V2-R; the V2 route is cancelled (maintainer 2026-12-13).** V3-MSE-R vs R measures the combined scheme
  (recurrence and hidden-state supervision together). It cannot identify the auxiliary loss's causal share, and no V2
  control will be run to separate them: the limitation is accepted.
- **V3-MSE-Mix, if ever run:** its init is rebuilt byte for byte from v1.1-mix's selection and build records and
  checked against sha256 `71a5930d…`. The merge is never re-selected.

**The schedule** comes from R's kept layers in its init record, never from typed numbers, using V2-D's rule. Block j
runs once per teacher layer of its span (its kept layer and the removed layers after it). Logical layer p stands where
teacher layer p stood, and each logical layer has its own KV cache entry. The result equals the maintainer's expected
table (teacher layers 1-based):

| teacher layer kept | 1 | 3 | 4 | 6 | 7 | 8 | 10 | 11 | 12 | 15 | 16 | 18 | 20 | 23 | **25** | 34 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| calls | 2 | 1 | 2 | 1 | 1 | 2 | 1 | 1 | 3 | 1 | 2 | 2 | 3 | 2 | **9** | 3 |

The recurrent config, `recurrent_config_real.json`, is R's own `config.json` (`base_config_real.json`, the relay
copy re-hashed to `58e415c0…`) passed through `recurrent_depth.recurrent_config_from`. Its execution identity covers the
weights and the config together. Same parameters as R, and no new trainable parameter. The shared blocks are one
parameter object each, with full backpropagation through every call (no detach).

**The objective.** L_total = 0.25 L_CE + L_KD + lambda L_MSE, where R's 0.25 CE + KD (Top-200 + tail) is unchanged.
**Frozen 2026-12-11 (maintainer, after the diagnostic's review): candidate C at lambda = 2.5** --
L_total = 0.25 L_CE + L_KD + 2.5 L_MSE (`v3_mse_training_design.json :: arms.depth_loop_real_mse.hidden_state`). The
three candidates the diagnostic compared are `aadistill.training.hidden_state`'s errors, each over L = 36 pairs
(logical layer p against teacher layer p). M is the KD rows of the whole effective batch (every micro-batch of the
optimizer step), ∣M∣ their number, and d = 2,560. h^S and h^T are the residual stream after the whole block; the last
layer is read before the final norm.

| candidate | error id | formula |
| --- | --- | --- |
| A, plain | `squared_error_v1` | 1/(L ∣M∣ d) Σ_l Σ_t ‖h^S − h^T‖² |
| B, per-layer energy (SquareHead) | `layer_relative_squared_error_v1` | 1/L Σ_l [Σ_t ‖h^S − h^T‖²] / [Σ_t ‖h^T‖²] |
| **C, per-token energy (frozen, lambda 2.5)** | `relative_squared_error_v1` (section 4's, unchanged) | 1/(L ∣M∣) Σ_l Σ_t ‖h^S − h^T‖² / ‖h^T‖² |

- **B over the effective batch, not per micro-batch.** The trainer runs every micro-batch's teacher half (Top-K sketch
  and layer targets, no graph) first and sums the step's layer energies E_l. Each micro-batch's student half then adds
  Σ_l (1/E_l) Σ_{t in M_i} ‖h^S − h^T‖² and runs its own backward. So the sum over micro-batches is the formula
  exactly, no micro-batch's graph waits for another's, and the extra memory is the step's teacher targets: L x |M| x
  d x 2 bytes, measured 0.17-1.18 GB per optimizer step on the diagnostic's eight batches. A mean of per-micro-batch ratios would be another estimator and is
  not computed.
- **The rows.** The supervised rows are KD's: the same prediction positions, causal context, packing and truncation.
  The teacher is frozen and its states are targets only.
- **Numerics.** float32 accumulation, with float64 sums for energies. For every error a non-finite target and a
  non-finite loss are refused; C also refuses a zero or non-finite row energy and an inverse energy that overflows, B a
  zero layer energy (2026-12-11: C's target and loss checks were missing before; `NonFiniteHiddenState`). The trainer
  refuses the update on any non-finite CE, KD, term, total or gradient norm, with its evidence, and never writes a
  checkpoint of non-finite state. Nothing is clamped, skipped or re-weighted, and no epsilon is added.
- **Weight 0.** The term is computed and reported but not added; the step is bit-identical to the step without the key.
- **No other loss.** No unit-vector normalization, cosine, residual-update or other auxiliary loss is a branch here.

**The diagnostic (this round; kind `v3_mse_diag`, its own grant: $3.00 per session, $5.00 cumulative, $1.00
reserve).** It runs at V3-MSE-R's untrained init with the real teacher, on R's seed-20260726 data and packing (A-MIX,
2 sequences of 8,192 tokens per step, 1 per micro-batch).

- **The batches.** Eight batches at steps floor(k x 9701 / 8), fixed before any reading; the same batches serve
  every pass.
- **Statistics, no graph:** per layer and row ‖h^S‖², ‖h^T‖², ‖h^S − h^T‖² and ⟨h^S, h^T⟩.
- **Gradient passes** through `train.objective_gradient`, the trainer's own accumulation over the step's
  micro-batches, with the gradient left pre-clip and no optimizer step:
  - g_base for (0.25, 1, 0), on a trainer without `loss.hidden_state`;
  - g_raw, g_layer and g_token for (0, 0, 1);
  - per tensor, float64 squared norms and inner products, from which come rho_k = ‖g_k‖ / ‖g_base‖ and
    C_k = cos(g_base, g_k), for the whole model, per block, per category and per call count;
  - lambda's effect computed from those: ‖lambda g_k‖ / ‖g_base‖ and cos(g_base, g_base + lambda g_k).
- **The 9-call block's per-term decomposition:** for each logical layer from its first call on, the gradient of that
  layer's own term on the block.
- **The formal-training estimate:** AdamW-sized state buffers beside the model and one combined pass per candidate,
  giving time and peak memory.
- **Guards:** every trainer's `optimizer.step` is a refusal, and the parameters' digest and the init file's sha256
  are compared before and after.

eval-set-1 is not read and selects nothing. No error, lambda or promotion threshold was chosen automatically: the
maintainer chose C at lambda 2.5 after review (2026-12-11).

**The formal recovery (prepared at $0, NOT granted): [`V3_MSE_R_TRAINING.md`](V3_MSE_R_TRAINING.md).** Arm
`depth_loop_real_mse`, kind `v3_mse_train` on DMR1's training chain; its training design
[`v3_mse_training_design.json`](../../../../configs/stages/stage-1/depth_recurrence/v3_mse_training_design.json),
execution settings [`execution_v3_mse.json`](../../../../configs/stages/stage-1/depth_recurrence/execution_v3_mse.json),
the REAL init record, plan, preflight, monitor step 0 and proposal under
[`logs/stages/stage-1/depth_recurrence/`](../../../../logs/stages/stage-1/depth_recurrence/), all written by
`scripts/stages/stage-1/depth_recurrence/v3_mse_training.py`.

## 7. References (read 2026-12-11 from the papers; what was adopted, what we changed, what is our hypothesis)

| paper | what the paper does (verified in its text) | what V3-MSE takes | what differs here |
| --- | --- | --- | --- |
| Kurtic, Kuznedelev, Frantar, Goin, Alistarh. *Sparse Fine-tuning for Inference Acceleration of Large Language Models* (SquareHead). [arXiv:2310.06927](https://arxiv.org/abs/2310.06927) (v2, 2023-10-13). | Sec. 2.1, Eq. (2), **SquareHead**: L_feat^l = MSE(f_t^l, f_s^l) / MSE(f_t^l, 0), where f is the layer-l output of shape B x seq x d_model and MSE is the mean over the N elements with padding discarded. The denominator is the teacher's mean energy over the same batch tensor, so the normalization is per layer over the batch (the text implies this by the shape; it does not state it outright). Total loss L_task + L_feat summed over layers, equal weights. Motivation: activation scales differ across layers and unnormalized MSE "leads to instabilities in training" for some models. | Candidate B's ratio: per layer, the summed squared error over the batch divided by the summed teacher energy over the same rows. | The rows are KD's, and we take a mean over layers where the paper sums (a factor L). The student is depth-compressed and recurrent, not sparsified; the term is added to 0.25 CE + KD with a lambda to be chosen. The introduction's phrase "per-token l2" is not candidate C. |
| Bercovich, Ronen et al. (NVIDIA). *Puzzle: Distillation-Based NAS for Inference-Optimized LLMs.* [arXiv:2411.19146](https://arxiv.org/abs/2411.19146) (v5, 2025-06-03). | Sec. 3, Blockwise Local Distillation (BLD), with no equation number: L = MSE(o_p, o_c) / MSE(o_p, 0), the parent block output against the child block output. Each child block is trained independently and in parallel on the parent's activations, which are the only thing passed between layers. BLD uses this loss alone; global KD is a later, separate stage. How MSE is aggregated over tokens and dims is not specified. | Normalizing a block-output error by the teacher's own block-output energy. | Here every logical layer runs on the STUDENT's previous output, end to end, jointly with CE + KD; nothing is local or independent. The student's blocks are shared across calls. |
| Huang, Shi, Chen, Wen, Liu, Xing, Ma. *Towards Looped Models Done Right, Part II: Rethinking at Fixed Points.* [arXiv:2610.06833](https://arxiv.org/abs/2610.06833) (v1, 2026-10-05). | Sec. 3.2, Eq. (4): L = E_x[ ‖ẑ − z^R(x)‖_F² / (N d σ_T²) + (1/N) Σ_t KL(p_t ‖ p̂_t) ]. sigma_T^2 is "a fixed teacher-state energy calibrated on training data", a constant. Only the loop's END point at depth R is supervised, from a frozen teacher. | The teacher state's energy as the scale of a looped model's hidden-state error, added to a KL term. | Our denominators are per layer (B) or per row (C) and are computed from the step's targets, not a calibrated constant. We supervise EVERY logical layer, not only the end point, and the teacher is the uncompressed model, not a looped one. |
| Conchello Vendrell, Padrés Masdemont, Grillo, Ros-Giralt, Behboodi, Massoli (Qualcomm AI Research). *Memory-Efficient Looped Transformer: Decoupling Compute from Memory in Looped Language Models* (MELT). [arXiv:2605.07721v2](https://arxiv.org/abs/2605.07721v2) (v1 2026-05-08, v2 2026-05-19, v3 2026-09-28; the cited formula is v1/v2's). | v1/v2 Sec. 3.3, "Attention-aligned distillation" (unnumbered display): L = L_KD + β (1/(NT)) Σ_{l=1}^N Σ_{t=1}^T ‖o_MELT^(l,t) − sg(o_LoopLM^(l,t))‖₂². Here o is the post-attention representation at layer l and loop t, the teacher is the frozen initial LoopLM, and the term covers "all layers and loops". There is **no teacher-energy denominator** (only the count NT). The v3 body (PDF read) keeps only "knowledge distillation on all loops" and drops this display. | Supervising every layer of every loop iteration, the first included, beside KD. Candidate A is the unnormalized form. | We read the block output, not the post-attention state; the teacher is a different, uncompressed model, not the looped starting model; A divides by the width d, and B and C use energy denominators. |

**Claims kept apart.**

- **What the papers do:** the table above.
- **What we adapted:** the papers' normalization of a block-output error by the teacher's own energy (SquareHead and
  Puzzle per layer over the batch; Part II a calibrated constant), applied PER TOKEN in the frozen choice C (our
  variant, chosen on the diagnostic's measurements: B's per-layer denominators depend on a few massive-activation rows);
  every logical layer of every loop iteration supervised, as MELT v1/v2 do with an unnormalized term; the mean over 36
  logical layers, every call included; the combination with R's 0.25 CE + KD at a fixed weight 2.5.
- **Our own hypotheses, untested:**
  - that per-layer supervision of a depth-compressed recurrent student improves its recovered reasoning;
  - that per-token normalization (C) keeps the layers balanced through training as it does at the init;
  - that the 22% gradient ratio measured at the init stays a useful weight during recovery (the monitor measures it,
    it changes nothing).

None of these papers shows that this structure improves reasoning accuracy. The diagnostic measures gradients at
the init, not accuracy.

