# Finish the last save point's copy before putting the final

- **Date:** 2026-12-04 (UTC)
- **Status:** repaired in edc71463 (the training driver waits for the copy). The teardown gate's part is open.
- **Where:** depth_margin_selection, `dms_train_20261204_005858` (pure-gradient arm):
  [diagnosis](../../../stages/stage-1/depth_margin_selection/runs/dms_train_20261204_005858/closeout/diagnosis.md).
  The save point was recovered in [savepoint_step_007728_recovery.json](../../../stages/stage-1/depth_margin_selection/runs/dms_train_20261204_005858/closeout/savepoint_step_007728_recovery.json).
- **Applies to:**
  - every Stage-1 training chain that copies save points to the relay through `SavepointMirror`: SOB1's
    `train_driver.train_unit`, which DMR1, depth_margin_selection and depth_residual_selection run, and TPI1's
    mirror;
  - any session whose relay room is counted as "the rotation's peak, then one save point plus the final".
- **Cost:** the session's $14.68. About 162 min of it (about $3.00) is discarded: steps 7,729–9,701 and the teardown.
  A takeover retrains those steps.

## What happened

All 9,701 steps trained. The relay's quota then refused the final (7.46 GiB, 403), because two save points
(19.5 GiB each) were on the relay instead of one. The newer one's verifying download was still running, at about
2.2 MB/s. The teardown gate flagged `ARTIFACT_LOSS_RISK` and deleted the pod anyway, so the final was lost.

## Cause

`SavepointMirror.close()` joined its watcher for 60 s only. `secure_final` then ran while a copy was still in flight.
The relay gate counts the end of training as one save point plus the final, which holds only if the last rotation has
finished.

## Lesson

When a gate's arithmetic relies on an ordering, enforce that ordering in code; never assume it from typical timings.
Relay transfer times for the same 20.9 GB save point ranged from 57 s to 9,471 s within one session, so any "this copy
will be done by then" eventually fails.

## How to apply

- **At the end of training**, wait for the in-flight save-point copy before the final is put. The copy is the upload,
  the verifying download, the handoff and the removal of the previous save point. The wait is bounded by that copy's
  own timeout plus the handoff (`transfer_seconds(save_point) + 1800`), inside the reserve the training deadline
  keeps. The wait is recorded as `savepoint_mirror_closed`.
- **After any failed training session**, list the LFS objects under the unit's relay prefix. An uploaded save point
  without a handed-off record still holds quota, but `reclaim_superseded` and `relay_state` cannot see it.
- **To recover a save point whose pod died during its verification**:
  1. re-download it on the dev box;
  2. re-hash each file against the uploader's LFS sha256;
  3. publish it with the chain's own handoff.

## Reflection

- The relay-room gate was tested for its arithmetic, not for the ordering it assumes. The 60 s join came from TPI1,
  where save-point copies took about a minute, and no one asked whether it still held at 20 GB per save point on a
  slow relay.
- The slowdown was visible about 1.5 h before training ended: step_006624's copy returned after 9,471 s at 12:44Z.
  The session was monitored for steps and loss, but the slow copy was not connected to the end-of-training quota
  count. A save-point copy slower than the training time left is now read as a warning about the final.
- The teardown gate treats `ARTIFACT_LOSS_RISK` as a warning: it reported the risk and deleted the pod. Open
  question, not changed in this round: should a teardown with unsecured products retry the secure step before
  deleting the pod, inside the watchdog's hard deadline?
