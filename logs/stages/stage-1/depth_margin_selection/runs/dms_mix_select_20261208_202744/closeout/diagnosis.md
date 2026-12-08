# dms_mix_select_20261208_202744 (v1.1-mix selection, attempt 1): the base gate compared the wrong tensor names

## Session

- Every launch precheck passed at 20:29Z (relay room 4.97 GiB accepted; dev box 53.55 GiB free). Two capacity
  refusals ($0), then pod `zmt0y3bmxrpqaf`, one NVIDIA L40S at $1.09/h in US-TX-3, created 20:33:06Z.
- TCP 22 after 3.1 min; setup 20:37:17-20:39:43Z (2.4 min); driver detached 20:39:48Z.
- `MARKER:TEACHER_LOADED` 20:39:57Z; R's init fetched from the relay and re-hashed (a16c81ad...); then
  `MARKER:DRIVER_FAILED` 20:40:31Z at the base gate. The runner deleted the pod at 20:41:54Z; the provider confirms it
  gone; the account holds no other resource.
- 8.8 min, **$0.1635** all in ($0.1604 GPU, $0.0030 container disk). The authorization was $5.36.

## What failed

```
stages.depth_margin_selection.mix.MixError: R's init is not the teacher at R's mapping:
['model.embed_tokens.weight', 'model.layers.0.self_attn.q_proj.weight', ...] /
extra ['embed_tokens.weight', 'layers.0.input_layernorm.weight', ...]
```

Every name differed and every file name was "extra": the comparison, not the weights. No J was measured, no
statistics, no candidate; nothing was written to the relay. The full log stays on the dev box at
`~/aad-artifacts/stage1_depth_margin_selection/dms_mix_select_20261208_202744/relay/stage1_depth_margin_selection_run.log`.

## Cause

`mix_driver.base_gate` compared R's file with the causal LM's state dict (`model.embed_tokens.weight`, ...,
`lm_head.weight`). R's file was written by `inits.build`, which saves the INNER model
(`adapter.save(getattr(child, "model", child))`): its names carry no `model.` prefix and no head (tied). No CPU test
ran `base_gate` on a file that writer produced. An engineering defect in this session's own gate, not a data, model or
science fault.

## Repair (P12.1, inside the grant)

- `base_gate` compares the inner model's state dict (the names `inits.build` writes) and refuses an untied head.
- `tests/test_mix.py::test_the_base_gate_and_the_standalone_load_read_the_file_inits_build_writes`: the real writer
  (`inits.build`) on the toy teacher, then the gate (passes; one changed tensor and another mapping refused) and
  `load_standalone` on that file (every tensor equal to the teacher at the mapping, head tied). Reverting the fix
  fails it.
- Retry: a fresh run identity from the start (nothing was secured to resume from); the design, the bounds and the
  grant are unchanged. Spent in the kind: $0.1635 of the $8.04 ceiling.
