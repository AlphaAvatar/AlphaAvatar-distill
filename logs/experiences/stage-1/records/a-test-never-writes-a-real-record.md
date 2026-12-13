# A test never writes a real record: run the writer under a root of its own and assert the real file unchanged

- **Date:** 2026-12-13 (UTC); found during V3-MSE-R's closeout revision (the record had been wrong since 2026-12-13T12:51Z)
- **Status:** repaired: `scripts/stages/stage-1/depth_recurrence/tests/test_v3_mse_training.py ::
  test_the_closeout_reads_the_arm_s_own_design_and_reports_an_empty_store_incomplete` runs the closeout under
  `tmp_path/root` (a copy of the plan) and asserts the real finals record byte-unchanged; the record restored by the
  closeout's own retention check (`single_operator_budget.launch.retain`, COMPLETE, verified, 13:48:58Z)
- **Where:** `logs/stages/stage-1/depth_recurrence/storage/finals_depth_loop_real_mse.json`
- **Applies to:** every Stage-1 test that calls a closeout, a retain, a record writer or an index generator whose
  default root is the repository
- **Cost:** $0. Unrepaired: the committed record said the V3-MSE-R final was NOT verified on the relay, while the report
  said it was; a later retirement audit or resume reading the record would have acted on the test's state.

## What happened

The test called `depth_merge.session.completion` with the repository as its root. The closeout writes two files: the
run's `closeout/session_completion.json` (the test deleted that one) and the arm's finals record. The test deleted
the finals record only if it had not existed before, and never restored an existing one. After the real closeout
wrote COMPLETE (12:37:29Z), the next experiment-suite run rewrote it as INCOMPLETE with `last_run:
v3_mse_train_closeout_test`, and that file was committed with the result (c3d30f96). The same test had already put a
test-made record into git on 2026-12-12 (09e06b0d), before any real run.

## Cause

A cleanup written for one file (delete what I created) applied to a writer that changes a second file in place. A
test on the real root has no way to undo an overwrite it did not snapshot.

## Lesson

A test runs a writer on a tree of its own. Cleanup is not isolation: "delete if I created it" loses every byte a
real run wrote before.

## How to apply

- Pass `root=tmp_path / "root"` and copy into it the few files the writer reads (the plan); never the repository.
- Assert the real file's bytes are unchanged after the call. That turns any future leak into a failing test.
- Before committing, read the diff of every tracked record: a `last_run` or `run_id` naming a test is pollution.

## Reflection

The diff of c3d30f96 showed the finals record changing from `"products": {}` to a product with `"verified": false`
and `last_run` naming a test, beside a report that called it COMPLETE. The record was reviewed as "regenerated"
without being read.
