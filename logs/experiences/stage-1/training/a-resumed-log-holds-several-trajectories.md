# A resumed run's log holds several trajectories; only one is the model's

- **Date:** 2026-12-15 (UTC; maintainer review of `a77acf57`, item 4)
- **Status:** repaired at $0 before the session (caught in review).
- **Where:** every driver on `single_operator_budget.train_driver.train_unit` (the `resume_source` marker in
  `train_log.jsonl`), `teacher_parent_initialization.train_driver.restore_savepoint` (what was restored, from which
  attempt), `teacher_modes.a1_units.effective_trajectory` / `train_telemetry`, `depth_recurrence.v3_mse_result.training`.
  Tests `scripts/stages/stage-1/depth_recurrence/tests/test_model_safety.py`.
- **Applies to:** any loss curve, training statistic or final-model evidence read from a log that more than one attempt
  appended to.
- **Cost:** none (no session ran).

## What happened

The trainer appends to one log across resumes. An attempt that trained past its last durable checkpoint and was lost
left steps in the log that the next attempt trained again from that checkpoint; with checkpoints adopted across
attempts, a resume can also continue ANOTHER attempt's checkpoint of the same step. The formal curve and the training
statistics read every `train_step` row: rows of an abandoned trajectory would have entered the curve beside the
trajectory the final weights really continue.

## Lesson

Record what each resume continued, where the rows are: the driver writes a `resume_source` row (attempt, step, the
checkpoint's identity and the attempt that wrote it) before the trainer starts, and a reader keeps only the
effective trajectory -- each resumed segment continues the segment that wrote its checkpoint, up to that step; every
other row with a step is abandoned and counted; a source attempt whose rows are not in the log is a gap, never filled
with another trajectory's rows. A log with no resume reads unchanged.

## Reflection

Bitwise determinism was never required, so two legal checkpoints of one step are normal; what was missing was a record
of which one the model came from. Evidence that several writers append to needs each writer's boundary in it.
