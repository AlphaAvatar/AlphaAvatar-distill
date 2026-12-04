# Pod setup time is a property of the draw

- **Date:** 2026-12-04 (UTC)
- **Status:** not changed. The runner's one-hour setup bound already caps the loss per draw; the repair is a fresh
  draw.
- **Where:** depth_margin_selection, `dms_train_20261204_145702` (the takeover of the pure-gradient arm):
  [diagnosis](../../stages/stage-1/depth_margin_selection/runs/dms_train_20261204_145702/closeout/diagnosis.md).
- **Applies to:** every Stage-1 pod session that builds its environment from the relay. That is every kind of
  depth_margin_selection, depth_residual_selection and DMR1: the training and vLLM wheelhouses (7.4 GiB) and the
  session's relay inputs. The mechanism is not specific to Stage 1, and it applies to any pod session.
- **Cost:** $1.17, the whole session.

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
- On `setup_failed`:
  1. Close out with the run's kind (see [A closeout takes the run's kind from the command line](closeout-takes-the-kind-from-the-command-line.md)).
  2. Compare the setup with the last good one's duration.
  3. Probe the relay from the dev box with one wheel.
  4. Retry on a fresh draw, unchanged.
- If two consecutive draws are slow, suspect the relay rather than the host, and measure before a third draw.

## Reflection

- The takeover's expected $5.02 carried no abandoned draw. The same variance had been seen before (setup 5 min vs
  150 min on identical pods, 2026-08), but it was not carried into this price.
- The evidence that would separate a slow host from a slow relay (per-step setup timings) was on the pod and was
  lost with it. Open improvement: before teardown, pull the setup log's step timestamps along with its tail.
