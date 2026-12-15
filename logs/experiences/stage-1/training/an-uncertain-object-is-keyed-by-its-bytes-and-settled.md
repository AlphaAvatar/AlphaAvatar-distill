# An uncertain upload is keyed by its bytes and settled, never priced again

- **Date:** 2026-12-15 (UTC; maintainer review of `02f13c2b`, P1-1)
- **Status:** repaired at $0 before the session (caught in review).
- **Where:** depth_recurrence, `v3_mse_fl_train` (the pair session). Code: `parallel_units.RelayLedger.admit` (``key``),
  `train_driver.reconcile` / `SavepointMirror.upload` / `settle_unit`, `relay.probe` / `verify` / `remove`
  (``whole_prefix``), `single_operator_budget.train_driver._secure_final`. Two-process replay at the review base and
  at the fix: [fl_relay_rehearsal.json](../../../stages/stage-1/depth_recurrence/results/fl_relay_rehearsal.json)
  (`scripts/stages/stage-1/depth_recurrence/fl_relay_rehearsal.py`); tests
  `scripts/stages/stage-1/depth_recurrence/tests/test_relay_reliability.py`.
- **Applies to:** every writer that counts what it MAY have left on shared storage after a failed write: the relay
  ledger, a volume or disk quota, any upload with a retry.
- **Cost:** none (no session ran). At `02f13c2b` one timed-out save-point upload, with nothing or everything written,
  stopped both arms' rotations for good (last durable step 1,104 or 2,208) and both finals timed out.

## What happened

A save point's put timed out. The ledger rightly kept counting it at its planned bytes (it may be on the relay). The
next round sent the same save point again, to the same prefix, and asked the ledger for a whole save point more: the
same object was priced twice (62,804,296,101 B held against 62,806,861,824 B). Every later save point and both finals
were refused. Nothing could ever release the count: only a confirmed removal freed an uncertain record, and nothing
ever tried to remove one.

## Cause

The count was keyed by tag, the admission by size alone. A retry of the same bytes and an upload of new bytes looked
the same to the ledger. The record of a failed upload did not say which bytes it meant to write, so nothing could ask
the relay whether those bytes were there, partly there, or absent.

## Lesson

A conservative count needs a way out. Record the identity of the bytes (every file's sha256) before any byte moves;
key the count by unit, kind, tag or prefix, and identity; credit a retry of the same object with what its key already
holds; and settle every uncertain object by reading the relay against that identity. A complete one is verified by a
download and becomes the record's copy without a second upload. Anything else is cleaned under its own prefix and
confirmed absent. A relay that cannot be read changes nothing.

## How to apply

- An intent carries ``files_sha256``; `RelayLedger.admit(..., key=object_key(...))` asks only what the upload adds;
  an earlier try of OTHER bytes stays counted on its own until confirmed absent (`parallel_units._tries`).
- A put to a prefix never writes over other bytes (``no_overwrite``): an overwritten LFS object stays in the history
  and holds quota no record counts.
- An uncertain save point older than the current one: recovered when complete and newer than the last durable one,
  else cleaned; a cleanup waits ``uncertain_settle_seconds`` after the upload ended (a landing commit).
- A unit whose process ended cannot settle its own objects: its coordinator does (`pair_driver.settle_ended`), or
  the other units wait for the session's end.
- The monitor reports a rotation that stalls for ANY reason (`RELAY_ROTATION_STALLED` after two save points that did
  not become durable), not only deferrals; `RELAY_UPLOAD_UNCERTAIN`, `RELAY_STATE_UNKNOWN`, `RELAY_REMOVAL_STUCK`.

## Reflection

- The previous round's lesson ("a lock serializes; it does not bound") made failed uploads count. Its test checked that
  they stay counted, not that they ever stop being counted. A bound that only grows needs a test that the session
  completes after the failure, not only that it is safe during it.
- The rehearsal's own fault double first counted calls per rule and returned at the first match, so a second or third
  fault fired late or never, and three scenarios passed without exercising what they claimed. A fault injector is
  checked by the faults it records as fired, scenario by scenario, before its verdicts are read.
