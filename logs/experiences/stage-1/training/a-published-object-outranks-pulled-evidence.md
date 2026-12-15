# A published object outranks the evidence pulled before it, and only a fact licenses a deletion

- **Date:** 2026-12-15 (UTC; maintainer review of `08e8f625`, P1-A1 and P1-A2; amended after the reviews of `a77acf57` and `649a0034`)
- **Status:** repaired at $0 before the session (caught in review).
- **Where:** depth_recurrence, `v3_mse_fl_train` (the pair session); every driver on TPI1's durability helpers. Code:
  `relay.probe` (the published record), `relay.verify` (``outcome``), `relay.remove` / `relay.put` (a prefix that
  publishes other files is refused), `train_driver.reconcile` / `adopt` / `SavepointMirror.foreign_at_prefix` /
  `restore_savepoint`, `single_operator_budget.train_driver.reconcile_final_at_takeover` / `foreign_final` /
  `run_unit`. Before/after on the same inputs: [fl_model_safety.json](../../../stages/stage-1/depth_recurrence/results/fl_model_safety.json)
  (`scripts/stages/stage-1/depth_recurrence/fl_model_safety.py`, `relay.py` real over a stand-in of the hub's API);
  tests `scripts/stages/stage-1/depth_recurrence/tests/test_model_safety.py`.
- **Applies to:** any takeover or cleanup that decides from an evidence copy, a download, or a write refusal whether
  a durable object may be deleted.
- **Cost:** none (no session ran). At `08e8f625` both FL arms would have deleted their published final at a takeover
  after one download timeout and gone back to training; a second attempt's other weights at a published save point's
  prefix deleted all five published files.

## What happened

1. The final's upload intent was pulled to the dev box; the session then uploaded, verified and published the final
   and retired the save points; the pod was lost. The next session held only the pulled intent ("uploading"). It
   probed the final's prefix (complete), downloaded the weights to verify them, met one `TimeoutError`, took the
   failed verification for a verdict, and cleaned the whole prefix -- the published final, its pointer and its LFS
   objects. No save point was left, so the unit trained again from the start of its last segment.
2. Attempt A2, whose evidence lacked attempt A1's record of step 8,832, put other weights at 8,832's prefix. The relay
   rightly refused them as foreign; the mirror then cleaned the whole prefix and deleted A1's published save point.

## Cause

Three readings were treated as permission to delete:

- an evidence copy older than the relay's own record (the relay had published the final after the pull);
- a verification that never finished (an exception during a download) -- unknown, read as "not these bytes";
- a write refusal (``foreign``) -- a conflict, read as "bytes nobody owns".

## Lesson

Only a fact licenses a deletion. A published record (the pointer beside the files, what every takeover restores) is
a newer durable fact than any evidence pulled before it, and is never deleted by a reconciliation: it is ADOPTED when
it names exactly the bytes the evidence meant (verified, handed off, nothing sent again), and PROTECTED otherwise.
A verification has three outcomes: match, a definite mismatch (every file downloaded, a hash differs), and an error
(nothing known); only the first two decide anything. Foreign bytes are cleaned only when nothing publishes them,
and the relay itself refuses to remove, overwrite or write beside a prefix that publishes other files, whatever its
caller believes.

## How to apply

- At a takeover, read the relay's listing BEFORE acting on an uncertain record: a listed final is the unit's final
  (adopted; only the evaluations still missing run); a listed save point replaces the evidence's in-flight copy of the
  same bytes at the restore.
- `reconcile` order: unreadable -> kept; a pointer -> adopted (these bytes, all files there) or protected; complete
  and recoverable -> verify (error -> kept, counted, retried up to ``verify_attempts_max``; mismatch -> cleanup);
  otherwise cleanup after the settle window, by a `relay.remove` that refuses a published prefix of other files.
- A final whose state stays unknown after the bounded tries stops its unit (`RELAY_STATE_UNKNOWN`): never trained
  over, never deleted. Another published final at a final's prefix is `FinalConflict`.
- Alerts: `RELAY_IDENTITY_CONFLICT` (adopted or protected), `RELAY_VERIFY_DEFERRED`, `RELAY_STATE_UNKNOWN`.

## Amended after the review of `a77acf57`: a pointer's claims are not the bytes

The first fix adopted a published object when its pointer named the intended files and `probe` called it complete --
but `probe` checked a small (non-LFS) file by its SIZE only. A `resume_identity.json` or a config of the same size and
other content passed, the object was adopted, and the last legal checkpoint it "superseded" was deleted. And
`final_record` skipped a published final whose files were not all there, so an incomplete final read as "no final"
and the unit trained again without a word. Now a small file is hashed by its content (LFS stays on the server's
sha256), the evidence changes only after the chosen checkpoint restored and re-hashed, and a final is absent,
complete, incomplete, unreadable or a conflict -- an incomplete one is repaired from local bytes, recovered from a
legal checkpoint with a record, or the unit stops. A check that stands in for content (a size, a path, a pointer)
is a check of something else.

## Amended after the review of `649a0034`: every "durable" claim is checked where it would license a deletion

Two paths still decided from a claim instead of the relay. `restore_savepoint` skipped a listed pointer whose files the
listing did not show (`present` False) without recording it, so with no evidence of it a unit holding an incomplete
published checkpoint read "nothing to restore" and trained from step 0; and it trusted the evidence's own save points
without a check, so an incomplete latest one stopped the restore instead of yielding to an earlier legal one. And
`final_record` returned the evidence's verified final unchecked: at a takeover its historical handoff retired the
pending save points (`retry_pending_removals` under `final_is_published`, then `publish` -> `retire_save_points`) even
when the relay no longer held the final whole. Now a restore tells four states apart (absent / incomplete / unreadable
/ complete) and takes the latest complete one; an evidence record the relay holds incomplete is marked
``relay_incomplete`` and no longer counts as durable (it supersedes nothing, retires nothing); the takeover retries only
removals under a later save point it checked whole, and never under the final before `final_record` checked it; the
evidence's final goes through `published_check` and the same five states. The ledger follows the same fact: a file
the relay was read not to hold leaves the usage AND the baseline (`RelayLedger.rebase`), a repair is asked for every
byte it sends, and a set-aside incomplete final is still counted.

## Reflection

The previous round added the probe-verify-cleanup path so that uncertain objects stop blocking the ledger; its tests
fed it only uploads this session had made, so "uncertain" always meant "possibly ours, possibly garbage". The review
fed it the same path from a stale evidence copy and a transient error. A cleanup path is tested with the inputs that
must NOT be deleted -- a published object, an unfinished download, another attempt's bytes -- before the inputs that
should.
