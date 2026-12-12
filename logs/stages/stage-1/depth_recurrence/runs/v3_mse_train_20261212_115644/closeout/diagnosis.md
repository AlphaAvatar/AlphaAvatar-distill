# v3_mse_train_20261212_115644 (V3-MSE-R formal attempt 1): stopped at the engine check -- diagnosis

- **Outcome:** RUN_FAILED before any training step. Pod `copmed2a1g7ocf` (L40S, $1.09/h) created 11:58:23Z,
  setup done 12:03:25Z, `ENGINE_CHECK_START` 12:03:35Z, `RUN_FAILED` 12:04:23Z; deleted by the launcher's own teardown
  12:06:37Z, provider confirms gone. Cost **$0.153** all-in (8.26 min). No weight, save point or evaluation was made;
  nothing scientific was measured.
- **Error:** the engine check's vLLM load of the staged init raised `KeyError: 'checkpoint weight embed_tokens.weight
  has no vLLM parameter (embed_tokens.weight)'` (`store/out/engine_check/engine_check.log`, the plugin's
  `RecurrentDepthForCausalLM.load_weights`).
- **Cause:** R's untrained init (`a16c81ad…`, the arm's frozen initialization) was saved from the inner model: its 178
  tensors are named `embed_tokens.*`, `layers.*`, `norm.*`, without the `model.` prefix (read from the relay's file
  header at $0). Hugging Face loads such a file into the causal-LM class through `base_model_prefix` -- the trainer
  and the diagnostic did -- but the vLLM plugin required the prefix, and the engine check's control builder
  (`engine_check.unrolled_dir`) only unrolled `model.layers.*` names. V2-D's init carried the prefix, R's own
  evaluation loaded its trained final (the trainer saves the prefixed names), and the diagnostic never loaded the init
  in vLLM: this path had not run on this file.
- **Classification:** an ordinary engineering failure before formal training (AGENTS.md P12.1): repaired, regression
  added, a fresh attempt with a new one-use artifact.
- **Repair:** `recurrent_depth_vllm.checkpoint_parameter_name` (an inner-model name read as the class names it, as
  Hugging Face does); the plugin's `load_weights` and `engine_check.unrolled_dir` map every name through it. No weight,
  configuration, init file or scientific setting changed.
- **Regression:** `tests/models/test_recurrent_depth.py::test_an_inner_model_checkpoint_maps_to_the_causal_lm_names`;
  `scripts/stages/stage-1/depth_recurrence/tests/test_depth_recurrence.py::test_the_control_is_built_from_an_inner_model_file_as_from_a_causal_lm_file`
  (the control from the inner file equals the one from a prefixed file, tensor for tensor, and gives the recurrent
  model's logits).
- **Next attempt:** priced from what is left ($38.00 - $0.153: cap $37.84), the same plan, init and science.
- **Checked on the real file at $0 before the next attempt:** the 178 tensor names of R's init header (relay, ranged read) map
  through `checkpoint_parameter_name` one to one onto the 178 parameters of `RecurrentDepthForCausalLM` built from
  `recurrent_config_real.json` (tied embeddings), with equal shapes.
