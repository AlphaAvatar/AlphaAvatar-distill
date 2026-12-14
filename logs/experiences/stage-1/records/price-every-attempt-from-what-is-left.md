# Price every attempt from what is left, in integer ticks

- **Date:** 2026-12-12 (UTC); caught at $0 by the maintainer's review of `6792129f`, before any grant
- **Status:** repaired (the commit after `6792129f`): `stages/depth_merge/attempt_budget.py`, wired into
  `depth_merge.session` (issue binds `attempt_terms`; launch, the gate and the driver's command read them); regression
  `scripts/stages/stage-1/depth_recurrence/tests/test_v3_mse_attempt_budget.py`
- **Where:** V3-MSE-R's quote, `docs/stages/stage-1/depth_recurrence/V3_MSE_R_TRAINING.md` section 0.2
- **Applies to:** every Stage-1 training kind on the DMR1 / SOB1 chain whose session may be retried, and every
  search over a rounded grid (minutes, dollars, steps)
- **Cost:** $0. Unrepaired: a quote at some caps never returned ($37.9076, $35.95); a retry would have reused the
  first attempt's 28.07 h training deadline in a shorter session and trained into the evaluation's time.

## What happened

`_max_driver_minutes` bisected floats rounded to 0.1: at $37.9076 it reached lo 1865.3 and hi 1865.4, whose
difference is 0.10000000000013642 > 0.1, and whose midpoint rounds back to 1865.3, forever. Separately, the grant
fixed one driver-minute figure and one training deadline per arm; a retry's cap was what the ceiling left, but its
deadline was still the first attempt's.

## Cause

A loop whose exit compares rounded floats, and an envelope that priced one attempt and was read as the price of all.

## Lesson

Search a rounded quantity over integers and return the largest feasible one with its neighbour's cost; refuse when
nothing fits. Every attempt's cap, minutes and deadline are recomputed from the money left and the work left.

## How to apply

- Integer bisection with the invariant `fits(lo) and not fits(hi)`; an upper bound derived from the cap; assert the
  tick fits and the next does not.
- At issue, read the earlier attempt's SECURED evidence (latest verified save point, final, completed modes), not its
  plan; bind the recomputed terms into the one-use artifact; refuse an attempt whose remaining work does not fit.

## Reflection

The quote was tested at $36 and $38, where the float loop happened to end. Boundary and neighbour-cap tests would
have found it.

## Second occurrence (2026-12-15, the pair kind `v3_mse_fl_train`, caught in review)

The pair proposal and both per-arm entries carried no `attempt_rule`, so `attempt()` returned None, the artifact bound
no attempt terms and the pod's `start_gate` was None: the dynamic budget was silently off for a new kind, and a later
one-arm attempt would have been priced from the first attempt's full window. Repaired: the proposal derives a pair rule
(barrier allowance, the other arm's serialized relay steps, the assumed slowdown) and a one-arm rule from V3-MSE-R's
measurements (`fl_quote.attempt_rules`), `attempt_budget.pair_attempt_terms` prices every arm over the same minutes,
the launch refuses an artifact of a ruled kind without terms, and the pod refuses a pair kind's training without
them. A rule that is optional in the code is checked present for every new kind before its grant.
