# A slow host starves the shared relay lock

- **Date:** 2026-12-29 (UTC)
- **Status:** repaired in the shared durability code at $0 2026-12-29 (stall vs slow by byte progress, small evidence
  on its own thread, the relay lock narrowed to admission, intent, state changes, handoff and removals; tests
  `scripts/shared/tests/test_relay_durability.py`). Not yet exercised on a real large object on a pod: the next formal
  training's first save point is the check. The session itself was stopped by the maintainer for another reason.
- **Where:** `moi_train_20261228_193605` (MOI pair session, pod `s5299ycmwdy119`); decisions in
  `logs/stages/stage-1/multi_operator_initialization/budget/decisions.md` (2026-12-29).
- **Applies to:** every pair session whose arms rotate save points through one relay lock
  (`shared.pod.parallel_units.relay_lock`), and every final put whose verifying download runs on the pod.
- **Cost:** none directly (training ran at full speed); about 3 h with no durable save point for either arm.

## What happened

The drawn host's inbound path fell from about 10 MB/s at setup to 0.27-2.4 MB/s during training. Each 21 GB save point
is uploaded (12 MB/s) and then downloaded again in full to verify it, under the pair's one lock: Q24's first save
point took 1.9 h. The hybrid's verifying download then stopped reading (05:38:58Z: no socket, no xet log line) and was
waited out to its 3.06 h bound (killed 07:03:17Z, RELAY_UPLOAD_UNCERTAIN), leaving 5.2 GiB of scratch on the disk. The
whole time the other arm's rotation waited, and so did BOTH drivers' evidence copies: the dev box secured nothing from
02:09Z to 04:01Z.

## Cause

Three things share one wait: a save point's upload and verify, the other arm's rotation, and each driver's copy of its
small evidence (the mirror's round blocks on the lock). The verify's timeout is sized from the plan's download floor
(2.6 MB/s), so a stalled client is detected only at the bound. A fresh process on the same pod read the same relay at
8.64 MB/s (xet) and 3.86 MB/s (plain HTTP): the stall was the one client's, not the network's.

## Lesson

- A stall is not slowness: watch the verifying download's byte count and restart it when it stops for minutes, rather
  than waiting out a bound sized for the slowest healthy rate.
- Keep the small evidence copy off the relay lock; it is what the dev box needs if the pod is lost.
- Read the drawn host's relay rate at setup (the wheelhouse fetch measures it at $0) and state it, because the final's
  verify has a fixed bound (76 min for an 8.1 GB final at 2.6 MB/s): at 0.27 MB/s a final would fail before
  evaluation.

## How to apply

Before trusting a pair session's durability, check the rotation's first save point end to end (upload, verify,
handoff, removal) and the evidence timestamps on the dev box; a gap of an hour in `secured` lines means a driver is
waiting on the lock.

## The repair (2026-12-29)

- **Stall vs slow** (`relay._run_watched`, `train_driver.secure_copy`): a put or verify runs in its own process group
  and transfer directory; a change in what it downloaded, re-hashed or listed resets a stall clock
  (`durability.stall_seconds`, default 900 s: at the 2.6 MB/s floor about 35 of hf_xet's largest 64 MiB ranges in
  flight before anything lands; the incident's client read nothing for 84 min); the upload phase keeps the whole-copy
  bound. A stalled client is killed with its children, its directory removed, and the copy VERIFIED again (never
  re-uploaded, never priced again), bounded by `stall_retries`, the copy's own bound, the session's end and
  `verify_attempts_max`.
- **Evidence** (`EvidenceSync`): its own thread; temp name and rename; a `.jsonl` copied to its last complete line, a
  `.json` only when it parses.
- **Lock scope**: under the lock, upkeep decisions, admission with the intent (planned bytes, identity, a lease), every
  state change, handoff and removals; outside it, the upload, the verifying download and recovery verifies, protected
  by the reservation and the lease (`lease_live`) that every cleanup and settle path honours. A unit short of room only
  because another's copy is in flight waits for it without the lock (the pair's pricing is unchanged).
- **Not covered**: an upload-phase stall (whole-copy bound only); the takeover's final reconcile and `_repair_final`'s
  put; the third lesson (read the host's relay rate at setup).
