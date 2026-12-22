# v3_mse_ufl_train_s20260801_20261221_054945: engine validation FAIL before training (attempt 1)

- **When:** 2026-12-21 05:51-06:04 UTC; pod `04s5vktzauw3nq` (1 x L40S, US-MO-1, $1.09/h), 12.43 min, **$0.2301**;
  deleted, the provider confirms it gone; 0 pods and 0 volumes after.
- **What failed:** the session's own engine validation (`engine_check.py`, plan `engine_validation: required`) on the
  sealed untrained U-FL init, before any training step. `checks`: complete, hf_cache, sensitivity_fault_fails and
  cache_entries PASS; **vllm_generation FAIL**: the recurrent path's top-1 agreement with HF 0.6094 against the
  control's 0.6484 - 0.02 = 0.6284 (mean |dlogp| 0.5190 against 3 x 0.5312 + 0.02: inside). Nothing was trained; the
  driver stopped (`ENGINE_CHECK_FAILED`, `RUN_FAILED`) and the runner tore down.
- **Evidence:** `../evidence/engine_check/` (the record, both engines' outputs, both HF rescorings, the log).

## What the check compares (the implementation)

`vllm_generation` (`engine_check.py`: `run`, `vllm_main`, `hf_rescore`): vLLM generates a greedy continuation of 64
tokens per prompt, separately for the recurrent model and for its unrolled control, each in its own engine process.
HF (bf16, no cache) then re-scores EACH model's own vLLM continuation: per generated position, whether HF's argmax is
vLLM's token (top-1 agreement) and |HF logp - vLLM logp| of that token. HF generates no continuation of its own in this
path. The gate compares the recurrent model's two figures with the control's (top-1 >= the control's - 0.02, mean
|dlogp| <= 3 x the control's + 0.02), so whenever the two engines' greedy outputs differ, the two figures are measured
along two different continuations.

## What was measured

Three sessions of the same check on the same sealed untrained U-FL init: seed 1's (`v3_mse_fl_train_20261215_153450`,
`depth_loop_ufl_mse`, PASS), this one (FAIL) and attempt 2 (`v3_mse_ufl_train_s20260801_20261221_060914`, PASS).

- **Bindings:** the three records' `binding` (41 leaves: schedule, control config, inputs and prompts, pack, gate, the
  implementation's digests, the train and vLLM environments, the GPU) are equal leaf for leaf, and so are the
  validated weights' sha256. All three ran in US-MO-1 on the same image and driver (595.112.07).
- **`hf_cache` and the shared-cache fault:** the same figures in all three sessions (top-1 0.7656, mean |dlogp| 0.3282
  for both models; the fault 0.1133 / 3.354, failing the gate as required).
- **vLLM's continuations** (4 prompts x 64 tokens), compared by generated token sequence:
  - this session's recurrent engine produced the same token sequences as seed 1's control engine, and its control
    engine the same token sequences as seed 1's recurrent engine;
  - attempt 2's control engine produced the same token sequences as this session's recurrent engine; attempt 2's
    recurrent engine produced token sequences seen in no earlier record;
  - the log-probabilities recorded with the matched sequences are equal at the recorded precision in two of the three
    matched pairs and differ by up to 2.3e-5 in the third (seed 1's recurrent engine vs this session's control
    engine). The matched outputs share their generated token sequences; they are not bit-identical outputs;
  - different continuations of one prompt part within the first 1-20 generated tokens.
- **HF's figures along a continuation:** the same token sequences received the same HF top-1 agreement whichever engine
  generated them: 0.6094 along one set, 0.6484 along another, 0.7500 along attempt 2's recurrent set.

## Conclusion, limited to what was measured

Under the fixed recorded configuration (the binding above), vLLM's greedy continuations of this init varied from
session to session, for the recurrent engine and for the control engine alike. The registered relative gate compares
the two engines' figures along their own continuations, and over these three sessions its outcome followed which
continuations were generated: the same two sets of continuations gave PASS in seed 1's session and FAIL in this one,
with the engines' roles exchanged. The spread between them (0.039 top-1) is wider than the gate's 0.02 slack.

Not established by these measurements, and not claimed (an earlier version of this diagnosis asserted the first two;
withdrawn 2026-12-22 on the maintainer's review):

- that an implementation problem in the recurrent path is ruled out. That the recurrent engine produced token sequences
  the control engine also produced in another session does not show that the two paths compute the same distribution;
- that the init's near-uniform output distribution causes the variation;
- which source of run-to-run variation makes the continuations differ (the record does not bind every one).

## What was done

- The registered gate, thresholds and inputs are unchanged (a change to a registered gate is the maintainer's decision).
- Under the maintainer's 2026-12-21 repair scope: one retry under the unchanged gate, a fresh artifact at what the
  kind's ceiling leaves (nothing trained: a fresh start); this round's stop rule: a second FAIL of the same form stops
  the session and goes to the maintainer. That was this round's decision, not a general rule, and a retry that passes
  does not repair the gate.
- Raised for the maintainer: comparing every path along one pre-fixed continuation. On the maintainer's 2026-12-22
  review a $0 plan was prepared:
  [`ENGINE_CHECK_FIXED_CONTINUATION.md`](../../../../../../../docs/stages/stage-1/depth_recurrence/ENGINE_CHECK_FIXED_CONTINUATION.md).
  It does not change this round's frozen gate.
- Lesson: `logs/experiences/stage-1/training/a-check-along-each-engine-s-own-continuation-depends-on-the-continuation.md`.

## The retry (attempt 2, `v3_mse_ufl_train_s20260801_20261221_060914`)

Same gate, inputs and binding; PASS (2026-12-21 06:20:49Z): recurrent top-1 0.7500, mean |dlogp| 0.4332; control
0.6094, 0.5190; `hf_cache` again 0.7656 / 0.3282 for both. Three runs of the same check on the same init have produced
three different sets of recurrent-engine continuations (HF agreement 0.6094, 0.6484, 0.7500). Both outcomes stay on
record: attempt 1 FAIL, attempt 2 PASS. The PASS is a reading of this session's continuations under the unchanged
gate; it does not show that the gate's sensitivity to the continuation is resolved.
