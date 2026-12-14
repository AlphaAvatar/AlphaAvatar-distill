# A lock serializes; it does not bound

- **Date:** 2026-12-15 (UTC; maintainer review of `7ce0b420`)
- **Status:** repaired at $0 (`parallel_units.RelayLedger`, `SavepointMirror.finish_rotation` and its intent record,
  `single_operator_budget/train_driver.final_room`); caught in review
- **Where:** two arms rotating save points on one relay (`v3_mse_fl_train`)
- **Applies to:** any shared quota several writers use: the relay, a volume, a dev box disk.
- **Cost:** nothing spent; the claimed 59.49 GiB peak (three save points) did not hold.

## What happened

With the real `SavepointMirror` and a simulated relay: arm A held one save point, arm B one; A uploaded its second
and its handoff failed, so A kept both; B then uploaded its second. Four save points (78.99 GiB) at once, every step
under the lock.

## Cause

The lock made each rotation atomic with respect to the others but counted nothing: what a failed step left behind was
invisible to the next holder, which allocated as if the normal sequence had run.

## Lesson

Count the shared resource in bytes from each writer's durable records (held objects, removals not confirmed, uploads
in flight or failed at their planned size), against the room the launch verified; admit each upload under the lock
only if it fits, else defer it (the writer keeps its last recoverable copy); write the intent before any byte moves so
a crash leaves it counted; and prove the bound by measured bytes under injected failures, not by counting objects in
the normal sequence.

## Measuring the bound (2026-12-14, the rehearsal)

The first rehearsal sampled the relay's total every 5 ms and compared the absolute peak with the allowance. Both were
wrong in a way that showed up only intermittently: a sampler misses a peak that lasts milliseconds (it reported
400,000 bytes where the exact peak was the full 600,000), and a resumed session starts with the earlier run's save
points already held, which the allowance -- like the launch's headroom reading -- excludes. Log the total at the
event that adds bytes (each put, serialized by the lock) and compare what was ADDED since the start; a sampled peak is
only a lower bound.
