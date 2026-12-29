# An operator's deletion records no cost

- **Date:** 2026-12-29 (UTC)
- **Status:** FIXED in the shared runner 2026-12-29 (`SessionRunner.settle_cost` / `close_gone_resource`,
  `tests/infrastructure/test_pod_gone_cost_is_settled.py`); this run's own record stays as reconstructed by hand
  (`runtime/session.json :: cost.reconstructed`, closeout re-run), never rewritten.
- **Where:** `moi_train_20261228_193605`: the maintainer ordered the whole session stopped at once; the operator
  deleted the pod (`runpodctl pod delete`, 07:35:02Z); the launcher read POD_GONE (07:35:58Z) and exited 11.
- **Applies to:** every session stopped by deleting its pod outside the runner (a maintainer's stop, a manual cleanup).
- **Cost:** $18.6121 that the closeout first recorded as `all_in_usd: null` (gpu 0.0).

## What happened

`SessionRunner` writes `cost` only in `teardown_now`; on POD_GONE it runs `finish_emergency` and returns. The closeout
then read no cost, so the kind's envelope and the project position would have counted the session as unknown.

## Lesson

- When a stop must be immediate, prefer the runner's own teardown path (it records the cost and the provider's
  confirmation); when the pod is deleted outside it, write the cost from the runner's own start (`pod_record.createdAt`)
  to the gone read, mark it reconstructed, and re-run the closeout before any envelope or budget is read.
- An immediate stop also decides what is lost: a save point that exists only on the pod's disk (here both arms'
  step_003312, 21 GB each) cannot be preserved in the minutes left (pod to dev box 0.75 MB/s, about 8 h). Say so before
  deleting.

## The fix (2026-12-29)

`SessionRunner.settle_cost` settles the cost ONCE on every path out of a session that created a resource: the orderly
teardown and POD_GONE alike (an operator's deletion, a provider reclaim, the watchdog). On POD_GONE,
`close_gone_resource` releases a pod the provider still lists, otherwise confirms it gone by a fresh read (a failed
read is unknown, never gone) and books the runner's clock from the resource's start to the first poll that saw it not
billing (the conservative end; the last billing poll is kept as the lower bound). The record is
`PROVISIONAL_UNTIL_POSTED`; the provider's posting is reconciled per pod by the existing rule
(`mixed_governance.position`: the larger of the posted rows and the record inside the posting window, the bill after
it). A repeated closeout returns the settled record unchanged; a created resource with no recorded start books the
authorization's hard cap, never zero.

## How to apply

After any deletion outside the runner: check `runtime/session.json :: cost.basis` (`pod_gone_observed`) and
`outcome.json :: money.all_in_usd` (a number); the provider's rows reconcile it when they post. A session recorded
before the fix (no `cost`) is still reconstructed by hand, as this one was.
