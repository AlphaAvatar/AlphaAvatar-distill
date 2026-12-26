# A gate that reads a file is tested on the file its writer produces

- **Date:** 2026-12-08, 2026-12-10, 2026-12-18, 2026-12-26 (UTC)
- **Status:** repaired each time (`mix_driver.base_gate`; `margin_diag_driver.write_report`; `ufl_merge_build.take_over`;
  `numerics_driver.write_report`), each with a regression test on the writer's real output; the third and fourth near
  misses at $0, caught in review
- **Where:** v1.1-mix's selection, attempt 1 (`logs/stages/stage-1/depth_margin_selection/runs/dms_mix_select_20261208_202744/closeout/diagnosis.md`);
  the margin-retention diagnostic (`logs/stages/stage-1/depth_margin_selection/runs/dms_margin_diag_20261210_182726/closeout/outcome.json`);
  U-FL-Merge's build driver before its first session (`docs/stages/stage-1/depth_recurrence/UFL_MERGE.md` section 6).
- **Applies to:** every gate that reads a file a driver writes: an on-pod gate that compares a saved checkpoint (an
  init, a final, a candidate) with tensors computed in the session, and the runner's teardown gate that reads a new
  driver's report.
- **Cost:** $0.1635 and one draw; nothing secured was lost. Second time: about $0.02 of idle pod time (the pod held
  from 18:45:23Z until a manual delete at 18:46:07Z); nothing lost. Third and fourth time: $0 (no session had run).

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

## Third occurrence (2026-12-18, U-FL-Merge's build takeover; near miss at $0)

The maintainer's review of `f9e0acff` found that `ufl_merge_build.py --resume` called
`depth_margin_selection.driver.restore`, which copies only `journals/*.json` and `inits/*.json`: on this build's own
evidence (`ufl_merge/init_record.json`, `ufl_merge/records/build.json`, `records/alignments/*.json`,
`records/merge_statistics.safetensors`) it restored 0 files, from the directory and from the archive alike. The
reader was borrowed from another driver whose writer has another layout; no test ran it on what the launcher's
`stage_resume` writes. A second defect sat behind it: a whole-tree takeover would also have carried the earlier
attempt's `report.json`, so a failed attempt could close out as the earlier attempt's COMPLETE. Repair: `take_over`
reuses the relative-path takeover (`teacher_parent_initialization.train_driver.take_over`), checks the archive's
manifest (`depth_merge.train_driver.resume_manifest_problems`), leaves the attempt's own files behind and writes a
FAILED report on failure; the tests build the archive with the launcher's own `resume_archive` + `resume_manifest`
and run the driver's `main` on it (`test_ufl_merge.py`). Record: `docs/stages/stage-1/depth_recurrence/UFL_MERGE.md`
section 6.

## Fourth occurrence (2026-12-26, MOS's numerics check; near miss at $0)

The maintainer's review of `e14954b3` found that the new `mos_numerics` driver wrote its report only at
`out/module_output_supervision_numerics/report.json`, while the gate (`report_secured`) reads `store/out/report.json`:
the second occurrence's defect again, in a driver written beside one (`module_output_supervision/driver.py`) that
already followed the two-place convention. Its real-entry test wrote into a scratch directory and stopped at the
driver's own completion check; it never ran the teardown gate. Run on the pre-fix driver through the gate harness,
the gate refused a COMPLETE run (`driver done: True, pending: 0, final listing: verified`) and
`artifact_gate.evaluate_teardown` gave a non-emergency block at `required_products_secured`: the pod would have been
held to the watchdog's hard cap. Repair: `numerics_driver.write_report` (both places, every terminal state: COMPLETE,
STOPPED_DEADLINE, REFUSED_HOST_MEMORY, FAILED_UNCHANGED_CHECK, FAILED; ALL_DONE only after COMPLETE); the real-entry
test runs into the session's pod paths and through `gate_harness.teardown_gate` and `evaluate_teardown`, with the
pre-fix layout as its refused mutation; a parametrized test does the same for a stop, a failure and a refused
resume (`test_mos.py`).

## How to apply (every occurrence)

- List every reader of a new driver's output before its first paid session: its own completion check, and the
  runner's -- the teardown gate (`products_secured`: `MARKER:ALL_DONE` and `store/out/report.json`) and the artifact
  manifest's patterns.
- For each, a test produces the file through the real writer and checks it where that reader looks.
- A takeover (`--resume`) is a reader too: its test takes over the archive the launcher's `stage_resume` writes (its
  real `resume_archive` and `resume_manifest`), through the driver's own entry point, and checks every product lands
  where `run` reads it. An attempt's own conclusion (its report) is never taken over.
- Call the reader itself, not a string of its source: `depth_merge/tests/gate_harness.py` runs the runner's real `products_secured` on a local directory standing for the pod (only the pod shell and the copy are replaced), after the driver's own `main` wrote into the paths the session gives it (`test_margin_diag.test_the_real_driver_output_passes_the_teardown_gate`, 2026-12-11, replacing a test that only searched the gate's source). A new custom driver's tests use the same harness.
- A driver added beside another of the same study inherits none of its conventions by being near it: its real-entry
  test runs into the session's pod paths and through the harness from the start, not after a review asks.
