# A reported number carries its scope: what it identifies, where it was observed, what it is divided by

- **Date:** 2026-12-08 (UTC); again 2026-12-13 (V3-MSE-R's result, found by the maintainer's review), and a third
  time the same day (its closeout review); a fourth time 2027-01-01 (MOI round 2's result, the maintainer's
  independent review)
- **Status:** corrected in the reports (`docs/stages/stage-1/depth_margin_selection/REPORT_SEED2.md` sections 1, 2 and 4;
  the paired units also in `docs/stages/stage-1/depth_end_residual_selection/REPORT.md` section 4); 2026-12-13: repaired
  in code (`v3_mse_result.decoding` reads one scope per statistic, `layers` counts improved layers, `structure`
  compares the executed schedules), regressions in `depth_recurrence/tests/test_v3_mse_result.py`, report section 0;
  the third time: `v3_mse_result._total`, `derive_budget.latest_live_read` / `snapshot_position`, regressions in
  `test_v3_mse_result.py`, `test_v3_mse_posthoc.py` and `tests/docs/test_log_organisation.py`. The fourth time:
  `scripts/shared/training_exposure.py` (the exact exposure, checked against every logged step) read by
  `round2_analysis.training` and `robust_analysis._train_resources`; `round2_analysis.position_roles` derives
  every depth-map role; regressions in `scripts/shared/tests/test_training_exposure.py` and `test_round2.py`.
- **Where:** the real-margin second seed's report, found by the maintainer's review.
- **Applies to:** every report that states an identity check, a memory or timing reading, or a rate of a unit whose
  scored rows are not its prompts.
- **Cost:** $0. No decision moved; three statements were wrong in a way a later reader could have acted on.

## What happened

Three statements in one report each named the right number but the wrong scope:

1. The initialization was called "verified" because step 0's validation CE and KD were "bit for bit" equal to the
   first seed's. The identity was actually established by the weight sha256 that the trainer recomputed at load
   (`lineage_verified :: initialization_rehashed`). Equal losses at 5 decimals are consistent with the same init; they
   do not prove it, and "bit for bit" was not what was compared.
2. "Reserved peak 41.00 GiB, least free 2.87 GiB" merged two observation windows. The first four steps' memory probe
   recorded 41.004 GiB reserved and 2.874 GiB minimum free. The training log, one row every 10 steps over the whole
   run, recorded a reserved peak of 41.30 GiB and no free memory at all.
3. The paired answerability and safety units were labelled with their prompt counts (120 and 100), but their
   headline `pair_correct` is a rate over pairs (60 and 50).

The second occurrence (2026-12-13, `docs/stages/stage-1/depth_recurrence/V3_MSE_R_RESULT.md`), four more:

4. A "static fluid" decode rate divided the whole 720-task fluid run's tokens (interactive episodes and the six
   excluded items included) by that run's wall time. The 570 static items ran inside the one batched run and have no
   wall time of their own.
5. A "capability units" rate put eight units' tokens over a run time that covered nine.
6. "Every layer is closer to the teacher" was written when 35 of 36 were; layer 0 had moved away.
7. V2-D was called "the same structure, the same recurrence" because the schedule RULE was the same; the executed
   `layer_to_block` differed at 25 of 36 positions and the init differed too.

The third occurrence (2026-12-13, the closeout review), four more:

8. A pooled throughput summed the parts' times with a missing time read as 0 s while the part's tokens stayed in the
   numerator (50 tokens / 5 s and 150 tokens / 5 s pool to 20 tokens/s; with the second time deleted, 40).
9. "V3's training CE/KD is always above R's" was true of the eight interval means and false row by row (127 CE and
   140 KD of the 970 paired rows had V3 below R).
10. Figures rounded twice: a value stored at 2 or 4 decimals and rounded again for the report (21/46 = 45.65% stored,
    45.6% written; 61/65 stored as 0.9385, 93.9% written; both are 45.7% and 93.8% from the count).
11. The state snapshot printed the RECORDS' remainder under the cap as `remaining_usd` ($63.7209) while the provider's
    own positions left $11.8425 (the newest committed snapshot) and $12.285 (the newest live read).

The fourth occurrence (2027-01-01, MOI round 2's result and round 1's robust result), three more:

12. The training scale was read from the LAST periodic `train_step` row: 9,700 steps and `tokens_seen` 158,924,800.
    The trainer logs every 10th step, so step 9,701 had no row; the terminal record (`run_completion.json`) says
    9,701 steps and 19,402 sequences. `tokens_seen` is also the logical capacity (sequences x 8,192, padding
    included): round 1's report had called it "executed positions", and it is not the supervised-token exposure
    (39,462,683 CE positions, exact).
13. A depth-map role was written by hand: position 13 was called a shared block's second execution; `layer_to_block`
    runs block 10 there, once, right after block 9's second execution at 12.
14. "Recovered under CE + KD" credited two losses with what every remaining objective did: an excluded term is out
    of the loss, but its parameters still receive CE, KD, the other MOS terms' and later layers' gradients.

## Cause

Each number was copied from a summary field without reading which record and which window produced it. The
denominator came from `n` (the prompts) rather than from the metric's own `pairs`.

## Lesson

A number answers a question only within its scope. An identity is the hash a check computed. A peak belongs to the
window it was sampled in. A rate is over the units its metric counts. A matching side value (an equal loss, a nearby
peak, a prompt count) reads as the same fact and is not.

## How to apply

- State an identity by the hash and the event that recomputed it. Report agreeing measurements as consistent with it,
  never as its proof.
- Give each resource reading its source and window: probe steps 1–4, or the training log every N steps. Never merge
  two windows into one number.
- For a unit whose headline is not per prompt, read the metric's own denominator (`metrics.pairs` for
  `pair_correct`) and write both counts: "120 prompts, 60 pairs".
- Write "bit for bit" only when bytes or tensors were compared.
- Compute a rate in code from ONE scope's records: numerator and denominator from the same set. When a subset ran
  inside a larger batched run, report its tokens and per-turn rates and write "not available" for its throughput.
- Count, never generalize: "35/36 layers improved" is a computed count with the exception named; "every" needs the
  count to say so.
- Call two arms "the same structure" only after comparing what they executed (the schedules position by position, the
  init), not the rule that produced them.
- A pooled rate needs EVERY part's time: one part without a valid time (missing, zero, negative, non-finite, not a
  number) makes the pool "not available", never a sum that drops the time and keeps the tokens.
- Say which aggregate a comparison holds for ("the interval means", "row by row: 127 of 970"); "always" needs the rows.
- Round once, from the count or the record's own precision; store medians and ratios unrounded until their one
  rounding.
- Name a money figure by its basis and time (records, a provider snapshot fetched at T, a live read at T); none of them
  is the permission, which is a live read at issue.
- A run's totals come from its terminal record, never from the last periodic row; an exact cumulative count is
  reconstructed from the frozen inputs and the deterministic order and checked against every logged row, otherwise
  it is labelled an estimate. A sampled mean (every N-th step) is called a sample.
- Keep apart what the data holds once (unique supervised tokens, supervised positions after packing), what the run
  exposed (cumulative CE / KD positions over its epochs) and what it computed (executed positions, FLOPs); the logical
  capacity (sequences x length) is none of them.
- A position's role in a depth map is derived from `layer_to_block` in code, never typed.
- An objective left out of the loss is "no direct supervision at that position", not "trained by the others alone".

## Reflection

The 2026-12-13 slips are the same failure in the same place: sentences written by hand from a summary field. Each was
caught by recomputing from the records, which is what the code now does.

All three slips were in the descriptive part of the report, not in the comparisons. The comparisons were computed by
code from the records, and these sentences were written by hand from summaries.

The fourth time is the same pattern one level down: the wrong numbers came from code, but from code that copied a
summary field (the last log row, a hand-typed role) instead of the record that owns the fact. The fix is the same:
the code now reads the owner (the terminal record, the frozen pack, `layer_to_block`).
