# Pass the evidence root; never rebuild it from the session's directory

- **Date:** 2026-12-15 (UTC; maintainer review of `7ce0b420`)
- **Status:** repaired at $0 (`single_operator_budget.launch.retain(out=...)`, `session.stage_resume` per-arm archives
  with a manifest, `train_driver.take_over`'s per-unit unpack directory, the pair command's `--resume`)
- **Where:** the pair session's closeout and its resume chain (`v3_mse_fl_train`)
- **Applies to:** every consumer of a run's evidence once a new layout (per arm, per unit) exists.
- **Cost:** nothing spent.

## What happened

A pair session keeps each arm's evidence under `store/out/<arm>/`. The closeout found the arm's evidence there, then
called `retain` with the session directory, which rebuilt `store/out/<unit>/final.json` and reported a valid final
INCOMPLETE. The resume archive kept `<arm>/<unit>/...`, which the single-arm takeover reads as `<unit>/...`; both
arms unpacked into one `.resume` directory; and the pair command built a resume argument it never passed.

## Cause

Several functions each re-derived the evidence path from the session directory, encoding the single-arm layout in
places the new layout never reached.

## Lesson

The caller that found the evidence passes its root to every consumer; an archive is rooted at the unit it resumes and
carries a manifest (source run, arm, plan sha256, every file's sha256) that the taker verifies; isolated units get
isolated scratch; and a rehearsal runs the whole chain -- command, driver, pull, closeout, stage-resume, takeover on a
new pod -- with stand-ins only where the hardware or the provider would be.
