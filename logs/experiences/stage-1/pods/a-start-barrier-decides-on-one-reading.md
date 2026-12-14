# A start barrier decides on one reading of every party

- **Date:** 2026-12-15 (UTC; maintainer review of `7ce0b420`)
- **Status:** repaired at $0 (`shared/pod/parallel_units.py`: `Barrier.coordinate`, `StartBarrier`;
  `single_operator_budget/train_driver.ready_and_wait`); caught in review, before any paid pair session
- **Where:** the pair session's synchronized start (`depth_merge/pair_driver.py`, kind `v3_mse_fl_train`)
- **Applies to:** any coordination that releases several paid units together.
- **Cost:** nothing spent.

## What happened

Called directly, the coordinator RELEASED both arms when one had written READY and then exited, and when the two
READY times were 2,701 s apart against a 2,700 s bound. It released as soon as every READY file existed, before the
liveness and spread checks ran. And each unit computed its training deadline only after the release, so a unit could
be released and then refuse for time or money while the other trained alone.

## Cause

The decision was made on the first condition that held (files present), with the other conditions on later branches
that the release had already short-circuited; and the unit's own feasibility was checked after the point of no
return.

## Lesson

Read every party's state once (this attempt's READY, its checks, its process alive, the spread), decide on that one
reading, and write release or abort atomically; equal to a bound is inside it. Each unit checks everything it can --
including its time and budget window as it will be after the LONGEST wait the barrier allows -- before READY, so a
release never leads to a refusal. A unit takes only a release that names its own READY of this attempt, and gives up
when the coordinator stops beating.
