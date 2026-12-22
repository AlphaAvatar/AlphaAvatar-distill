# A check that scores each engine along its own continuation depends on which continuation was generated

- **Date:** 2026-12-21 (UTC); entry corrected 2026-12-22 on the maintainer's review (the implementation described as it
  is; the cause narrowed to what was measured)
- **Status:** not changed in code: the registered gate stays as frozen for the plans that bind it. A $0 plan for a
  check along one pre-fixed continuation is prepared for the maintainer
  ([`ENGINE_CHECK_FIXED_CONTINUATION.md`](../../../../docs/stages/stage-1/depth_recurrence/ENGINE_CHECK_FIXED_CONTINUATION.md));
  nothing of it is implemented or validated on a GPU.
- **Where:** depth_recurrence, U-FL's second training seed, attempt 1 `v3_mse_ufl_train_s20260801_20261221_054945`:
  [diagnosis](../../../stages/stage-1/depth_recurrence/runs/v3_mse_ufl_train_s20260801_20261221_054945/closeout/diagnosis.md).
- **Applies to:** every recurrent arm's engine validation (`depth_recurrence/engine_check.py`, `vllm_generation`), and
  any check that compares two engines or model paths through figures each one earns along its own generated
  continuation.
- **Cost:** $0.2301 (one session stopped before training).

## What happened

The session's engine validation failed `vllm_generation` on the sealed untrained U-FL init. Seed 1's session had
passed on the same init with the same two figures, the recurrent and control models' roles exchanged. Attempt 2, under
the same binding and the unchanged gate, passed with a third set of recurrent continuations. The diagnosis owns the
figures.

## Cause (measured, and its limits)

In this check vLLM generates a greedy continuation for the recurrent model and for its unrolled control, and HF
re-scores each model's own continuation without a cache; HF generates nothing. Under the fixed recorded configuration
vLLM's continuations varied across sessions for both models, and the same token sequences received the same HF
agreement whichever engine produced them. So the relative gate's outcome followed which continuations were generated,
and the spread between them was wider than its slack.

Not established: that an implementation problem is ruled out, that the init's near-uniform distribution is the cause,
or which source of run-to-run variation is at work.

## Lesson

A gate that compares two paths through figures each earns along its own generated continuation measures the
continuations as well as the paths. Its threshold is meaningful only against the run-to-run spread of the same path
under the same configuration, or once both paths are scored along one fixed continuation.

## How to apply

- Before trusting such a gate, compare its slack with the measured spread between repeated runs of one path.
- When two sessions with equal bindings disagree, compare their outputs as generated token sequences first, and keep
  the comparison of the recorded log-probabilities separate: equal token sequences are not bit-identical outputs.
- Report a diagnosis as the measured comparison plus what it leaves open. An implementation cause is neither confirmed
  nor ruled out by matching outputs alone.
- A gate outcome that varies between draws is not repaired by retrying. Any retry is the grant's or the maintainer's
  decision for that round (here: one retry under the unchanged gate), never a standing rule. A retry that passes leaves
  both outcomes on record and the gate's question open.

## Reflection

The gate was designed to compare engine paths; its inputs were each path's own greedy continuation, so a property of
the generation entered the comparison unmeasured. The first diagnosis then went past its measurements: it called the
swapped outputs bit-identical, while one pair's log-probabilities differ by up to 2.3e-5. It also read matching token
sequences as evidence against an implementation problem, and named the init's near-uniform distribution as the cause,
which was not tested. Now the description follows the code path (who generates, who re-scores), and the conclusion is
stated at the precision of what was compared.
