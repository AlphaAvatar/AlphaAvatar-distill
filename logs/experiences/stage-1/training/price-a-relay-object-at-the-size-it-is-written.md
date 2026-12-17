# Price a relay object at the size it is written, not at its formula

- **Date:** 2026-12-14 (UTC)
- **Status:** repaired at $0 before the session (caught in the maintainer's review of Phase B, P1).
- **Where:** depth_recurrence, `v3_mse_fl_train` (the pair session of V3-MSE-R-FL and V3-MSE-U-FL). Same-input replay
  at the review base `d39cd8c9` and at the fix:
  [fl_capacity_replay.json](../../../stages/stage-1/depth_recurrence/results/fl_capacity_replay.json)
  (`scripts/stages/stage-1/depth_recurrence/fl_capacity_replay.py`); tests
  `scripts/stages/stage-1/depth_merge/tests/test_relay_capacity.py`.
- **Applies to:** every capacity that a launch computes and a pod enforces object by object: the relay ledger
  (`parallel_units.RelayLedger`), the one-arm resume's capacity (`session.training_relay_need`), `final_room`, and any
  later quota or disk bound that sums declared sizes.
- **Cost:** none (no session ran). It would have cost Phase B its resume points: at `d39cd8c9` the replay of
  both arms' eight save points made 2 of 16 durable (the last at step 1,104 for both arms) and refused the finals of a
  resume from step 8,832 ("no relay room").

## What happened

The launch gave the pod a ledger capacity equal to the pair's rotation peak computed from formula sizes
(20,934,572,032 B per save point; 8,015,407,104 B per fp32 final). The ledger admits each upload at the size of
the files on disk. V3-MSE-R's sealed objects are larger: a save point is 20,934,765,367 B (+193,335 B: safetensors
header, two JSON configs, the optimizer state's pickle framing, `resume_identity.json`), a final 8,015,444,943 B
(+37,839 B). At the peak the sum of the real sizes is above the capacity, so the ledger deferred the upload that
completes a rotation. The deferred save point then held its place and every later one deferred too. The quota itself
had room; the bound was the zero-slack capacity.

## Cause

One quantity was read from two sources. The capacity was an exact sum of formula sizes and the admission read real
sizes, with no allowance between them. Every test and the pair rehearsal built objects of exactly the priced sizes
(the rehearsal's 200,000 B save points priced at 200,000 B), so the two sources always agreed and the gap could not
show. The deferral was silent: a rotation that never completes looked like slow uploads.

## Lesson

When a launch computes a bound and the pod enforces it per object, both sides must use the same size for an object,
and that size must cover what the writer adds. If a bound is an exact sum, it has no slack, so any file larger than
its formula breaks it. Test with objects slightly above the price.

## How to apply

- Each relay object is priced and admitted at its **admission size**: the formula plus a per-object allowance
  derived from sealed, measured objects (`v3_mse_fl.object_allowance`: 4 x the largest measured overhead, rounded up
  to a MiB; recorded in the training design's `storage.object_allowance`). The quote, the launch's relay gate, the
  ledger's capacity, the one-arm resume and `final_room` all read it (`session.admission_sizes`).
- The launch gate also replays the measured sizes through the rotation and refuses when they do not fit
  (`training_relay_need.measured`).
- The pod reports what it used to absorb silently: `RELAY_OBJECT_ABOVE_BOUND` (an object above formula + allowance),
  `RELAY_DEFERRED`, and `RELAY_ROTATION_STALLED` after two consecutive deferrals (`relay_alerts.jsonl`, driver
  markers).
- A test of a bound uses files a few hundred kB above their formula, a two-held-save-point resume and a final during
  the other arm's rotation, not only the priced sizes.

## Reflection

- The earlier lesson ("A lock serializes; it does not bound") added the ledger. Its tests checked that the ledger
  bounds the sum, not which number it sums. When two figures coincide in every fixture, a test cannot show which one
  the code reads.
- The overhead is small (0.001 % of a save point), but a bound with zero slack breaks at any overhead. Whether a
  margin is big enough depends on the slack at the peak, not on the margin's size relative to the object.

## Seen in the run (2026-12-16; recorded after the maintainer's review of 2026-12-17)

In `v3_mse_fl_train_20261215_153450` the ledger admitted U-FL's step-3,312 save point, but HF refused the upload
itself (403 "Private storage limit reached", no byte sent). This was 13 s after R-FL's step-2,208 save point had been
removed and confirmed absent. The driver's retry 2 min later was accepted, and U-FL's previous save point stayed
until the new one was handed off. Why HF refused is not measured: the likely reading is that its quota count lagged
the deletion. No alert fired, because a refusal raises none and `RELAY_ROTATION_STALLED` needs two save points in a
row not durable. The first closeout said "no relay alert" and nothing about the refusal.

- The ledger's admission is not the provider's: the bytes on the relay and the provider's own count can disagree for
  seconds after a deletion. A refused put is retried by the rotation, never treated as final.
- A report reads refusals from each save point's `earlier_tries` (`savepoints.json`). "No relay alert" is written
  beside them, never in place of them.
