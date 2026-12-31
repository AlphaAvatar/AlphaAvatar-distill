# A model config copied from a base-model save declares the base class, and vLLM then serves it as a pooling model

- **Date:** 2026-12-31 (UTC), MOI round 2's first prep attempt
- **Status:** repaired at $0 (`round2_structure.config_texts`: a stock candidate's LOADING config declares the
  teacher's generative class; the saved child kept as built), with a regression test
  (`test_every_candidate_loads_as_a_generative_model_and_keeps_its_saved_child`)
- **Where:** `moi_r2_prep_20261231_074559`: the three inits built, gated bit for bit and durable on the relay; W24's
  vLLM smoke check loaded the weights, captured its CUDA graphs and refused `LLM.generate()` ("only supported for
  generative models"); the driver stopped 13 min after setup
  (`~/aad-artifacts/stage1_multi_operator_initialization/moi_r2_prep_20261231_074559/store/out/moi_r2_ffn1920_q24/checks/vllm_smoke.json`).
- **Applies to:** every config a stage derives from another stage's SAVED config, and every first stock (non-recurrent)
  candidate of an experiment whose earlier arms were all recurrent.
- **Cost:** $0.3457 (18.8 min, one attempt). Nothing lost: the three inits stayed durable on the relay under
  content-addressed prefixes, so the next attempt rebuilt the same bytes and uploaded nothing.

## What happened

Round 2's stock candidates' configs (W24, W16) came from `structure.base_config`, which takes every saved field from
R's 16-block init config (`configs/stages/stage-1/depth_recurrence/base_config_real.json`). That file's
`architectures` is `["Qwen3Model"]` -- the base class R's build happened to save. vLLM picks its runner from
`architectures`: the base class is an embedding model, so the engine loaded and refused to generate.

## Cause

Round 1's hybrid and every earlier user of `base_config` loaded through a recurrent config, which writes its own
`architectures` (`RecurrentDepthForCausalLM`): the inherited field was never read. Round 2 is the first time a stock
child was LOADED with the derived config. HF's `AutoModelForCausalLM` ignores `architectures` (it maps
`model_type`), so every CPU test and the pod's own reload passed; only the evaluation engine reads it. FAA's
evaluated configs had `Qwen3ForCausalLM` because FAA saved from the causal-LM class.

## How to apply

- A config that an engine will load is checked against the field the ENGINE reads (`architectures` for vLLM), not only
  against the HF loader that tests use.
- When a derived config reuses another stage's saved fields, list which saved fields carry meaning for a loader and
  take them from the model being built (here the teacher's generative class), not from the reference.
- Keep a built artifact's own bytes when they are already durable and only their loading config is wrong: compose the
  right config at load time, so the relay copy is not replaced.

## Reflection

The smoke check is exactly the step that was meant to catch this, and it did, at $0.35. What would have caught it at
$0 was one assertion on the derived config's `architectures`; the registered context and weights were checked, the
class name was not.
