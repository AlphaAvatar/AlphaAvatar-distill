# No arm's final waits on another arm's removal

- **Date:** 2026-12-15 (UTC; maintainer review of `02f13c2b`, P1-2)
- **Status:** repaired at $0 before the session (caught in review).
- **Where:** `depth_merge.session.pair_relay_need` (the pair's capacity: quote, launch gate, pod command, ledger),
  `single_operator_budget.train_driver.run_unit` (the trained unit's relay upkeep, `train_driver.RelayKeeper`).
  Replay: [fl_relay_rehearsal.json](../../../stages/stage-1/depth_recurrence/results/fl_relay_rehearsal.json).
- **Applies to:** any capacity shared by units that each end with a large object they must keep (a final, an
  export), and any plan that frees room by deleting.
- **Cost:** none. At `02f13c2b`, two arms resuming from step 8,832 were given one final's room
  (8,016,455,680 B): when the first arm's old save point failed to delete once, or its final's handoff failed, the
  second final waited 3,600 s and failed, in both orders.

## Cause

The pair's capacity was the serialized rotation's peak: it assumed each arm's removal after its final succeeds before
the other arm needs the room. A removal that fails once was retried only after the arm's evaluations (hours), and a
handoff that failed kept the save point by design. The second arm's final depended on the first arm's delete.

## Lesson

A capacity must hold every object a unit cannot give up at the moment it needs room for its own. For finals: every
arm that still puts a final holds it at once beside its last save point. A final already durable adds nothing. The save
points still rotate one arm at a time. Deleting is a way to get room back, not a precondition for the next unit's
save.

## How to apply

- `pair_relay_need` takes the largest of the rotation peak, every arm's final holding together
  (``finals_bytes``) and the ends: a first run is unchanged (2 S + 2 F < 3 S: 59.49 GiB), a pair resume from 8,832
  is two finals (16,032,911,360 B), an evaluation-only resume adds no final.
- A trained unit keeps its relay upkeep running while it evaluates (`RelayKeeper`: the final's handoff and the
  superseded save points' removals, bounded and recorded), so a removal that failed once is retried in minutes.
- What capacity cannot cover is reported, not assumed: with one arm's removal pending mid-rotation, the other arm's
  next save point waits for that retry.

## Reflection

The pair's need was derived once from the normal sequence, and its rehearsal ran the normal sequence. The review
found the gap by failing a single delete. A shared bound is checked under one failure of each step the other units'
progress depends on.
