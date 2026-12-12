# A check that keeps a loss keeps its graph

- **Date:** 2026-12-12 (UTC); caught at $0 by the maintainer's review of `6792129f`, before any paid run
- **Status:** repaired (the commit after `6792129f`): `train._accumulate` checks detached scalars only, and the
  gradient monitor's passes build only the terms they weigh (`build_unweighted=False`); regression
  `tests/training/test_micro_batch_graph_lifetime.py`
- **Where:** V3-MSE-R's preparation, `docs/stages/stage-1/depth_recurrence/V3_MSE_R_TRAINING.md` sections 0.1 and 7
- **Applies to:** every trainer path that inspects a loss before or after its backward (finiteness checks,
  diagnostics, monitors) and every pass that computes a term with weight 0 -- the gradient monitor, `objective_gradient`
  and any later per-term measurement
- **Cost:** $0. Unrepaired, the formal V3-MSE-R run's monitor nodes would have held about 2.8 GiB more (derived) than a
  training step, above the 0.08-2.6 GiB the device had free in the diagnostic: a likely out-of-memory error mid-run.

## What happened

The non-finite guard added on 2026-12-11 checked CE, KD, the hidden-state sum and the total through a dict of the
tensors themselves. The loop deleted `loss`, `ce_sum`, `kd_sum` and the supervision at its end, but not the dict, so
the dict lived until the next micro-batch's forward reassigned it. In training every term reaches the backward, which
frees the graph. In the monitor's base pass the hidden-state term (weight 0) never does, nor do CE and KD in its
auxiliary pass: their saved tensors (every logical layer's output, the head rows) overlapped the next micro-batch. A
second, older form of the same fault: a pass that builds a weight-0 term at all holds its graph through the whole
backward, which a training step releases layer by layer.

## Cause

A tensor kept "only for a check" is a graph root. The guard's tests checked values and refusals, and the monitor's
tests checked numbers and read-only behaviour; none counted what a pass leaves alive.

## Lesson

Read a loss for a check through `.detach()` (or a Python float), and do not build what no backward will consume.

## How to apply

- In any loop over micro-batches, every name that holds a graph-carrying tensor is cleared before the next forward,
  including containers built for logging or checks.
- A measurement pass builds only the terms it weighs; report the others from the pass that builds them.
- Test lifetimes with real autograd: `torch.autograd.graph.saved_tensors_hooks` tagging each saved tensor with its
  micro-batch, then count the earlier ones alive at each forward and after each backward. Store a DETACHED view in the
  pack hook: a saved output kept with its own `grad_fn` sits in a reference cycle and stays alive by itself.

## Reflection

The guard was reviewed for numerics and refusal, not for memory, and the CPU tests could not show memory. A lifetime
count is cheap on CPU and would have caught it the day it was written.
