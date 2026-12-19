# A position read that expects a pod cannot prove there is no pod

- **Date:** 2026-12-19 (UTC)
- **Status:** caught at $0 by a real `issue --dry-run` while preparing FL-Next's pre-issue checks. The check reads the
  snapshot's unfiltered pod list (`fl_next.live_provider :: every_pod_on_the_account`). It refuses a reading that
  lacks that list.
- **Where:** depth_recurrence, FL-Next (`docs/stages/stage-1/depth_recurrence/FL_NEXT.md` section 6).
- **Applies to:** every check of the form "the account holds no pod", or of any resource state, built on a position
  read.
- **Cost:** none. Unnoticed, "no pod" would have passed while U-FL-Merge's pod was running. That gate guards the
  removal of a relay copy and the issue of a new session.

## What happened

A quote reads the project position while U-FL-Merge runs. It passes `expect_pods=(its pod,)` so that the read does
not refuse. `mixed_governance.position` then leaves the expected pods out of `account_pods`. The first version of the
readiness check took `account_pods == []` to mean "no pod". The dry run showed `no_pod` passing next to "U-FL-Merge is
running".

## Cause

`account_pods` answers "is there a pod the records do not expect?", not "is there a pod?". The expectation that made
the read work while a session runs also emptied the field the check read.

## Lesson

A filtered listing proves only what its filter allows. To show that something is absent, read the unfiltered source.
Keep the filter's inputs beside it, so that a reader can see what was left out.

## How to apply

- A "no pod" or "no volume" gate reads the provider snapshot's own list, never a position's `account_pods` taken
  with `expect_pods`.
- Test such a gate with an expected pod present (it must refuse) and with a reading that lacks the unfiltered list
  (it must refuse).
- Run the real dry run of a new gate while the expected resource exists. A stub would have passed.

## Reflection

The test fixture had built the reading by hand with `account_pods: []`, so the filter was never exercised. The live
dry run caught the bug before any record depended on it.
