# moi_r2_prep_20261231_074559 -- attempt 1: FAILED at W24's vLLM smoke check ($0.3457)

- **Tried:** the round-2 prep session (one L40S, pod `9k1grucldzajv6`, US-MO-1, $1.09/h, container 125 GB of the
  90.0 GB admission, 100 GB disk, no volume), 07:48:02-08:06:49Z.
- **Done and kept:** the start fetched and re-hashed; the teacher loaded; W24, W16 and D24 each built by one slice,
  all five gates equal bit for bit on every tensor (398 / 398 / 310), reloaded with a finite forward, and made durable
  BEFORE the next was built (the watched copy, re-downloaded and re-hashed): relay prefixes
  `durable/stage1_multi_operator_initialization_r2/<arm>/init/{99935bbef48fc54a,4a69a6378478ce4f,8278dd40278d630e}`,
  weights `396d070b...`, `b126ec45...`, `ddbfdb3c...`; the three init records and build / relay records secured.
- **Failed:** W24's smoke check: vLLM loaded the weights and refused `LLM.generate()` ("only supported for generative
  models"). Its loading config declared `architectures: ["Qwen3Model"]`, inherited from R's saved init config through
  `structure.base_config`; vLLM serves the base class as a pooling model (`evidence: store/out/moi_r2_ffn1920_q24/
  checks/vllm_smoke.json`). Nothing was calibrated.
- **Why it was not caught at $0:** every earlier user of the derived config loaded it through a recurrent config, and
  HF's loader ignores `architectures`; no test asserted the field the engine reads.
- **Repair ($0):** a stock candidate's loading config declares the teacher's `Qwen3ForCausalLM`; the saved child (the
  durable init's own config.json) kept as built, in its own file; a regression test. Lesson:
  `logs/experiences/stage-1/pods/a-config-copied-from-a-base-save-loads-as-a-pooling-model.md`.
- **Retry:** yes, inside the kind's cumulative $2.8576 ($2.5119 left): the structure record changed, so the next
  attempt rebuilds the same bytes at the same content-addressed prefixes (the relay sends nothing it holds) and
  continues to the calibration.
