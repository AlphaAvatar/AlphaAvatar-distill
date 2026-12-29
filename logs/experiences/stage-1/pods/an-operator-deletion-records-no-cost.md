# An operator's deletion records no cost

- **Date:** 2026-12-29 (UTC)
- **Status:** reconstructed by hand for this run (`runtime/session.json :: cost.reconstructed`, closeout re-run);
  the runner's POD_GONE path is unchanged (a proposed fix: record the cost there from the start to the gone read).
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

## How to apply

After any manual deletion: `outcome.json :: money.all_in_usd` must be a number; reconcile it with the provider's billing
rows once they post.
