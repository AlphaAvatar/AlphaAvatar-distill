# dms_train_20261204_161100 (depth_margin_grad takeover from step_007728, second draw): setup stalled, aborted at 33 min

## Session

- The second draw of the takeover of `dms_train_20261204_005858`, after `dms_train_20261204_145702` ran out its
  setup hour (see its `closeout/diagnosis.md`). Same plan, same resume archive.
- Every launch precheck passed at 16:12Z. Pod `vpbhyfi99x74gl`, one NVIDIA L40S at $1.09/h, created at 16:12:21Z.
  - Its address was in 202.181.159.x, the same range as the first draw; the provider's record named no datacenter.
  - TCP 22 after 2.5 min; setup started at 16:15:17Z.
- Aborted at 16:49:11Z and the pod deleted at 16:49:22Z; the provider confirms it gone.
- 37.0 min, **$0.6856** all in. The authorization was $17.86.

## What failed

The setup's relay fetches were slow and then stalled. The dev box read the pod every minute:

- **The repo bundle** (66 MB): 2.3 min, 16:15:27-16:17:45Z.
- **The training wheelhouse** (`transfer/wheelhouse_cu128_cp312`, 91 files, 3.82 GiB):
  - 0 to 2.9 GB in 5 min;
  - flat at about 3.0 GB from 16:24 to 16:34Z;
  - 3.7 GB at 16:35Z;
  - back to 3,543 MB (files being fetched again) and flat from 16:43 to 16:48Z.
- **The same transfer from the dev box at 16:38Z:** the relay served the wheelhouse's largest file (torch, 782 MiB) at
  9.6 MiB/s.

The normal setup takes 2-3 min (OC-AU-1 twice, US-MO-1, EUR-IS-1; 202.181.159.x too, on 2026-12-03). At 33 min this
one was still in its first wheelhouse.

The maintainer asked for a check every 10 minutes instead of waiting for the runner's one-hour setup bound. The setup
script was therefore stopped on the pod at 16:49Z. A line in its `setup.log` records why. The runner then took its
own `setup_failed` path: teardown, cost and record. The launcher was not interrupted.

## Cause

The relay's transfers to this datacenter were slow and stalling. Both of the day's draws in 202.181.159.x were slow.
The first session's pod in EUR-IS-1 had also read the relay at about 2.2 MB/s from about 10:00Z. The dev box read
the relay normally throughout. This is a transport condition between the relay and some datacenters, not a code,
data or authorization fault. Nothing ran on the pod and nothing was written to the relay.

## Retry

Yes, under the same grant ($0.6856 counted against it), with two changes in the draw, not in the plan:

- **The draw is limited to the datacenters where setup was fast:** `--data-center-ids OC-AU-1,US-MO-1`.
- **The dev box checks every 10 minutes:**
  - a setup not done at the first check, or showing no progress, is stopped the same way;
  - after setup, a restore or training that makes no progress over 10 minutes is investigated at once.

Logs: `~/aad-artifacts/stage1_depth_margin_selection/dms_train_20261204_161100/` (`orchestrator.log`, `launch.log`,
watchdog journal); the per-minute readings are in this session's notes. Records: `runtime/session.json`,
`closeout/outcome.json`, `closeout/session_completion.json`.
