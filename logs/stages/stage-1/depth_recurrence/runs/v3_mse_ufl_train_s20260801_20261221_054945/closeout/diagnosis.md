# v3_mse_ufl_train_s20260801_20261221_054945: engine validation FAIL before training (attempt 1)

- **When:** 2026-12-21 05:51-06:04 UTC; pod `04s5vktzauw3nq` (1 x L40S, US-MO-1, $1.09/h), 12.43 min, **$0.2301**;
  deleted, the provider confirms it gone; 0 pods and 0 volumes after.
- **What failed:** the session's own engine validation (`engine_check.py`, plan `engine_validation: required`) on the
  sealed untrained U-FL init, before any training step. `checks`: complete, hf_cache, sensitivity_fault_fails and
  cache_entries PASS; **vllm_generation FAIL**: the recurrent path's top-1 agreement with HF 0.6094 against the
  control's 0.6484 - 0.02 = 0.6284 (mean |dlogp| 0.5190 against 3 x 0.5312 + 0.02: inside). Nothing was trained; the
  driver stopped (`ENGINE_CHECK_FAILED`, `RUN_FAILED`) and the runner tore down.
- **Evidence:** `../evidence/engine_check/` (the record, both engines' outputs, both HF rescorings, the log).

## Cause: two draws of a nondeterministic generation, not two engines

Seed 1's session ran the same check on the same init (`v3_mse_fl_train_20261215_153450`, `depth_loop_ufl_mse`) and
PASSED with the same two figures, the other way round: recurrent 0.6484 / 0.5312, control 0.6094 / 0.5190.

- The two vLLM outputs of this session are **bit-identical** to seed 1's, swapped: this session's recurrent engine
  produced exactly the token ids seed 1's control engine produced, and its control engine exactly seed 1's recurrent
  output (all 4 prompts x 64 tokens).
- The two records' `binding` is identical leaf for leaf: schedule, control config, inputs and prompts, pack, gate,
  the implementation's digests, the train and vLLM environments and the GPU. Same validated weights, same
  datacenter, same image and driver (595.112.07), same engine order (recurrent first) and the same compile-cache
  directories, compiled fresh in both.
- The HF figures are identical in both sessions and identical between the recurrent and control models (top-1 0.7656,
  0.3282), as expected for one function in HF.
- On this init the two vLLM engines' greedy continuations diverge within the first 4-18 tokens of every prompt. The
  untrained recurrent model is near-uniform (HF with and without its cache agree on 77% of top-1 tokens), so the
  HF agreement along a continuation is a property of WHICH continuation was generated: 0.6094 along one, 0.6484
  along the other, whichever engine generated it.

So vLLM's greedy generation of this model takes one of (at least) two bit-reproducible outcomes from run to run,
whatever the model path, and the gate compares the recurrent engine's draw with the control engine's draw. The
spread (0.039 top-1) exceeds the gate's 0.02 slack. Seed 1's PASS was the favourable assignment of the same two
outcomes; this FAIL is the other. The recurrent path itself reproduced, bit for bit, an output the stock path
produced: no evidence of an implementation defect.

## What was done

- Not a deterministic failure (identical bindings gave PASS and FAIL), so not a code defect to repair here; the
  registered gate, thresholds and inputs are unchanged (changing a registered gate is the maintainer's decision).
- One retry under the registered gate, a fresh artifact at what the kind's ceiling leaves (nothing trained, a fresh
  start); the stop rule: a second FAIL of the same form stops the session and goes to the maintainer.
- Raised for the maintainer (not changed): on an untrained, near-uniform init this check compares two draws of a
  nondeterministic generation; scoring both engines along one common continuation would remove the confound.
- Lesson: `logs/experiences/stage-1/training/a-greedy-check-on-an-untrained-model-compares-two-draws.md`.

## The retry (attempt 2, `v3_mse_ufl_train_s20260801_20261221_060914`)

Same gate, inputs and binding; PASS (2026-12-21 06:20:49Z): recurrent top-1 0.7500, mean |dlogp| 0.4332; control
0.6094, 0.5190; HF again 0.7656 / 0.3282 for both. Its control engine produced attempt 1's recurrent continuation
bit for bit; its recurrent engine a third continuation, seen in no earlier run. Three runs of the same check on the
same init have produced three different vLLM greedy continuations (HF agreement 0.6094, 0.6484, 0.7500): the
generation is nondeterministic run to run, as diagnosed. The PASS is this draw's; attempt 1's FAIL stays on record.
