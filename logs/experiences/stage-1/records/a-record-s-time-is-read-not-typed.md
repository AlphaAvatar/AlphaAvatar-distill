# A record's time is read, never typed

- **Date:** 2026-12-07 (UTC)
- **Status:** corrected in the record (`ders_select_grant.json :: kinds.ders_select.closed.utc_correction`); no tool
  writes a closure's time yet (open).
- **Where:** depth_end_residual_selection, the closure of `ders_select` (found by the maintainer's review of the
  report).
- **Applies to:** every hand-written time in a grant closure, a decision record or a report: closures, retirements,
  "read at" lines.
- **Cost:** $0. Nothing reads the closure time, so no money or gate moved.

## What happened

The closure of `ders_select` was recorded at 15:30:00Z, a round value typed while writing the record. The closure was
committed at 15:16:39Z, and `ders_train` was granted at 15:19:07Z and created at 15:19:57Z. As recorded, the training
session looked as if it had started before the selection grant was closed, which is the one order the approval required.

## Cause

The time was typed from an approximate sense of "about now" instead of being read from a clock or a commit. The record
had no field that tied it to the commit that wrote it.

## Lesson

A time in a record makes a claim about order. A typed time can contradict the order that actually held, and a reader
then has no way to tell which is wrong.

## How to apply

- Take a closure's or retirement's time from `date -u` at the moment the record is written, or from the commit that
  writes it (`git show -s --format=%cI <commit>`), never from memory.
- When a record says one step preceded another, check the two times against each other before committing.
- Correct a wrong time in place: keep the first value and the reason beside the new one.

## Reflection

The closure's spend, remainder and void were all read from the ledger and the run records. Only the time was not, because it
looked too trivial to read. The same session's other times (`granted_utc`, the run ids) were machine-written and
were right.
