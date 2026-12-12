# Map the real input file through every loader the session runs

- **Date:** 2026-12-12 (UTC)
- **Status:** repaired (`recurrent_depth_vllm.checkpoint_parameter_name`, used by the vLLM plugin and the engine
  check's control); regressions in `tests/models/test_recurrent_depth.py` and `test_depth_recurrence.py`
- **Where:** depth_recurrence, `v3_mse_train_20261212_115644`:
  [diagnosis](../../../stages/stage-1/depth_recurrence/runs/v3_mse_train_20261212_115644/closeout/diagnosis.md)
- **Applies to:** every session whose pod loads an input file no earlier paid session loaded on the same path: a new
  initialization in vLLM (engine checks, evaluation of an untrained init), a control built from it, a converter.
- **Cost:** $0.153 and one attempt.

## What happened

V3-MSE-R's first formal session stopped at its engine check, 48 s in: the vLLM plugin refused R's untrained init
(`embed_tokens.weight has no vLLM parameter`). The file was saved from the inner model, so its names carry no
`model.` prefix. The trainer (Hugging Face) had loaded it many times.

## Cause

Every CPU test of the plugin and of the control used a file the test itself saved from the causal-LM class. The real
file had only ever passed through Hugging Face's loader, which forgives the missing prefix.

## Lesson

A loader is validated on the real file's names, not on a file the test writes. A tensor-name mismatch is visible in
the file's header, which costs nothing to read.

## How to apply

- Before a new input's first paid session, read its header (a safetensors header is the first few KB; a ranged
  request to the relay is $0) and map every name through each loader the session will run.
- A loader accepts the names the producer's own library accepts (here `base_model_prefix`), or refuses before the pod.

## Reflection

The preparation re-derived the file's hashes, its execution identity and its schedule, and never its names. The
check that would have caught it was the cheapest one available.
