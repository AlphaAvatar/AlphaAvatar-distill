# A reported number carries its scope: what it identifies, where it was observed, what it is divided by

- **Date:** 2026-12-08 (UTC)
- **Status:** corrected in the reports (`docs/stages/stage-1/depth_margin_selection/REPORT_SEED2.md` sections 1, 2 and 4;
  the paired units also in `docs/stages/stage-1/depth_end_residual_selection/REPORT.md` section 4).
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

## Reflection

All three slips were in the descriptive part of the report, not in the comparisons. The comparisons were computed by
code from the records, and these sentences were written by hand from summaries.
