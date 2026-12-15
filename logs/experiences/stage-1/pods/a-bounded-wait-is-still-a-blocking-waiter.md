# A bounded wait is still a blocking waiter

- **Date:** 2026-12-15 (UTC; maintainer review of `02f13c2b`, P2, and this round's own regression)
- **Status:** repaired at $0 (`parallel_units.relay_lock`'s ``deadline`` / ``stop``, `_acquire_bounded`).
- **Where:** the relay lock of a pair session; `single_operator_budget.train_driver.secure_final`'s wait.
- **Applies to:** any lock or queue whose wait must end by a deadline.
- **Cost:** none.

## What happened

`secure_final` claimed a one-hour bound on its wait for room, but checked the time only after a `NoRelayRoom`; the
lock itself was a blocking `flock` with no bound (the review: a 0.1 s bound waited out a 0.3 s hold). The first fix
polled the lock non-blocking every second. The pair rehearsal then lost its overlap: the arm that released the lock
took it again before the other's next poll, and the other arm stopped rotating until the first had finished (its
deferrals fell from 1-2 to 0).

## Lesson

Bound the wait without leaving the queue. A waiter keeps its place as a blocking waiter, woken the moment the lock is
released (a helper thread holds the blocking `flock`); the caller gives up at its deadline or when told to stop, and
a waiter that is given up releases the lock the instant it gets it. A free lock is taken at once whatever the
deadline. The wait's bound is part of the session's budget: lock and room together end early enough for the final's
floor-rate copy, one listing read and the closeout reserve before the hard deadline (`wait_deadline`).

## Reflection

A timing test that only checks the deadline misses starvation; the rehearsal that ran two real processes caught it.
Keep one test of each kind: the bound (a 0.1 s deadline against a held lock) and the wake-up (a 5 s poll that still
returns at the release).
