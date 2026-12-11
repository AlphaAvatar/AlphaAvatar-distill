# A gate that reads a file is tested on the file its writer produces

- **Date:** 2026-12-08, 2026-12-10 (UTC)
- **Status:** repaired both times (`mix_driver.base_gate`; `margin_diag_driver.write_report`), each with a regression
  test on the writer's real output
- **Where:** v1.1-mix's selection, attempt 1 (`logs/stages/stage-1/depth_margin_selection/runs/dms_mix_select_20261208_202744/closeout/diagnosis.md`);
  the margin-retention diagnostic (`logs/stages/stage-1/depth_margin_selection/runs/dms_margin_diag_20261210_182726/closeout/outcome.json`).
- **Applies to:** every gate that reads a file a driver writes: an on-pod gate that compares a saved checkpoint (an
  init, a final, a candidate) with tensors computed in the session, and the runner's teardown gate that reads a new
  driver's report.
- **Cost:** $0.1635 and one draw; nothing secured was lost. Second time: about $0.02 of idle pod time (the pod held
  from 18:45:23Z until a manual delete at 18:46:07Z); nothing lost.

## What happened

The base gate refused R's untrained init one minute into the session: every tensor "differed" and every file key
was "extra". The weights were right; the names were not. The gate read the causal LM's state dict
(`model.embed_tokens.weight`, `lm_head.weight`), while the file had been written by `inits.build`, which saves the
inner model (`adapter.save(getattr(child, "model", child))`: `embed_tokens.weight`, no head).

## Cause

The gate was written from the in-memory model, not from the writer. The CPU tests covered the selection, the
assembly and every new refusal, but none produced a file through the real writer and ran the gate on it, so the
first reading of a real file was on a paid pod.

## Lesson

A gate that compares a file is tested on bytes its real writer produced (call the writer in the test, not a
hand-built dict), and on one mutated copy it must refuse. Before a paid session, list the session's gates that read
files and check each has such a test.

## Second occurrence (2026-12-10, the margin-retention diagnostic)

`dms_margin_diag_20261210_182726` measured all five models and secured every record, then the runner's teardown gate
held the pod: `reasoning_inheritance.launch.products_secured` requires `store/out/report.json`, and the new driver
wrote its report only at `out/margin_diag/report.json`. The gate was right to refuse on what it reads; the driver
had never been run against it. The evidence was re-checked on the dev box (`margin_diag.completion_problems` empty,
the gate's own final listing verified, every pulled size equal) and the pod deleted by hand
(`closeout/outcome.json :: manual_teardown`). Repair: `margin_diag_driver.write_report` writes the session-level
report too; a test reads the file the gate requires from the driver's output, and a mutation that drops the write
fails it.

## How to apply (both occurrences)

- List every reader of a new driver's output before its first paid session: its own completion check, and the
  runner's -- the teardown gate (`products_secured`: `MARKER:ALL_DONE` and `store/out/report.json`) and the artifact
  manifest's patterns.
- For each, a test produces the file through the real writer and checks it where that reader looks.
- Call the reader itself, not a string of its source: `depth_merge/tests/gate_harness.py` runs the runner's real `products_secured` on a local directory standing for the pod (only the pod shell and the copy are replaced), after the driver's own `main` wrote into the paths the session gives it (`test_margin_diag.test_the_real_driver_output_passes_the_teardown_gate`, 2026-12-11, replacing a test that only searched the gate's source). A new custom driver's tests use the same harness.
