# A greedy-generation check on an untrained model compares two draws, not two engines

- **Date:** 2026-12-21 (UTC)
- **Status:** not changed in code; the registered gate unchanged; one retry under it; the gate's design raised with
  the maintainer.
- **Where:** depth_recurrence, U-FL's second training seed, attempt 1 `v3_mse_ufl_train_s20260801_20261221_054945`:
  [diagnosis](../../../stages/stage-1/depth_recurrence/runs/v3_mse_ufl_train_s20260801_20261221_054945/closeout/diagnosis.md).
- **Applies to:** every recurrent arm's engine validation (`depth_recurrence/engine_check.py`, `vllm_generation`) and
  any check that compares two engines through their own greedy continuations, most of all on an untrained,
  near-uniform model.
- **Cost:** $0.2301 (one session stopped before training).

## What happened

The session's engine validation failed `vllm_generation` on the sealed untrained U-FL init: the recurrent engine's
HF top-1 agreement 0.6094 against the control's 0.6484 - 0.02. Seed 1's session had passed on the same init with the
same two numbers the other way round.

## Cause

The two sessions' vLLM outputs were bit-identical and swapped between the recurrent and control engines, under
identical bindings (implementation, environment, GPU, inputs, weights). vLLM's greedy generation of this model takes
one of two reproducible outcomes from run to run, whatever the model path. On a near-uniform model the HF agreement
along a continuation depends on which continuation it is, and the two continuations diverge within a few tokens. The
gate compared one engine's draw with the other's. The spread (0.039) is wider than its 0.02 slack.

The retry (attempt 2, same binding) PASSED: its control engine reproduced attempt 1's recurrent continuation bit for bit, and its recurrent engine produced a third continuation (agreement 0.7500). Three runs of one check on one init gave three different greedy continuations.

## Lesson

- **A gate that compares two engines through their own greedy continuations measures the continuations as much as the
  engines.** On an ill-conditioned model the spread between draws can exceed the slack. Before a threshold is
  trusted, compare it with the run-to-run spread of the SAME engine; or score both engines along one common
  continuation.
- **A PASS and a FAIL with identical bindings mean the check is nondeterministic, not that the code changed.** Compare
  the outputs token by token across sessions before diagnosing an implementation.
- **A nondeterministic gate is not repaired by retrying until it passes.** Retry at most once, unchanged, and record
  both draws. A change to the gate itself is the maintainer's decision.
