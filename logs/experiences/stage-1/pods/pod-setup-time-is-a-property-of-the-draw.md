# Pod setup time is a property of the draw

- **Date:** 2026-12-04 (UTC)
- **Status:** not changed in code. The dev box now checks a session every 10 minutes and stops a stalled setup at
  the first check, instead of waiting for the runner's one-hour bound (maintainer, 2026-12-04).
- **Where:** depth_margin_selection, the takeover of the pure-gradient arm:
  - `dms_train_20261204_145702`, setup ran out its hour:
    [diagnosis](../../../stages/stage-1/depth_margin_selection/runs/dms_train_20261204_145702/closeout/diagnosis.md);
  - `dms_train_20261204_161100`, setup stalled and was stopped at 33 min:
    [diagnosis](../../../stages/stage-1/depth_margin_selection/runs/dms_train_20261204_161100/closeout/diagnosis.md).
  - `dms_train_20261204_170130`, a third datacenter (EUR-IS-2) stalled the same way; stopped at 20 min:
    [diagnosis](../../../stages/stage-1/depth_margin_selection/runs/dms_train_20261204_170130/closeout/diagnosis.md).
    All three slow setups had installed huggingface_hub 2.6.0, released that afternoon; see
    [Pin every network install on the paid path](pin-every-network-install-on-the-paid-path.md).
- **Applies to:** every Stage-1 pod session that builds its environment from the relay. That is every kind of
  depth_margin_selection, depth_residual_selection and DMR1: the training and vLLM wheelhouses (7.4 GiB) and the
  session's relay inputs. The mechanism is not specific to Stage 1, and it applies to any pod session.
- **Cost:** $1.17, $0.69 and $0.45, each the whole session.

## What happened

The same setup script and inputs finished in 2.8 min on one L40S pod (EUR-IS-1, 01:07-01:10Z). On the next draw,
3 h later, setup was still fetching the vLLM wheelhouse when its hour ran out (177 of 196 files; the time per file
had risen from about 1 s to 38 s). The runner aborted (`setup_failed`) and deleted the pod. Nothing was written and
nothing was lost.

## Cause

Slow transfer from the relay on that draw. Whether the host or the route was slow cannot be told apart afterward:
`setup.log` lived on the pod, and only its last 40 lines were read before teardown. A relay-side slowdown is also
possible. The first session's verifying downloads ran at about 2.2 MB/s for hours, while the dev box read the relay
at 10.9 MiB/s.

## Lesson

Setup time varies per draw by more than an order of magnitude. It is not a constant to quote.
- **Price it:** a session's expected cost carries one abandoned draw, at the setup bound times the hourly rate (about
  $1.2 on an L40S).
- **Treat a slow setup as a capacity event:** retry it unchanged on a fresh draw. It is not a code failure.

## How to apply

- When pricing an expected cost, add one abandoned draw; the hard cap already covers it.
- Check every 10 minutes through pod creation, setup, restore and the first resumed training steps; once training
  steps flow normally, every 30 minutes (maintainer, 2026-12-04). A setup not done at the first check is not normal:
  - read the pod's progress;
  - if it is stalled, stop the setup script on the pod. The runner then takes its own `setup_failed` path and tears
    the pod down; never kill the launcher.
- On `setup_failed`:
  1. Close out with the run's kind (see [A closeout takes the run's kind from the command line](../records/closeout-takes-the-kind-from-the-command-line.md)).
  2. Compare the setup with the last good one's duration.
  3. Probe the relay from the dev box with one wheel.
  4. Retry on a fresh draw, unchanged.
- If two consecutive draws are slow, suspect the route between the relay and that datacenter. Both of 2026-12-04's
  slow draws were in 202.181.159.x, while the dev box read the relay at 9.6 MiB/s. The next draw is limited with
  `--data-center-ids` to datacenters whose setup was fast.

## Reflection

- The takeover's expected $5.02 carried no abandoned draw. The same variance had been seen before (setup 5 min vs
  150 min on identical pods, 2026-08), but it was not carried into this price.
- The evidence that would separate a slow host from a slow relay (per-step setup timings) was on the pod and was
  lost with it. Open improvement: before teardown, pull the setup log's step timestamps along with its tail.
