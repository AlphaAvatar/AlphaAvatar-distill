# A closeout takes the run's kind from the command line

- **Date:** 2026-12-04 (UTC)
- **Status:** open (near miss, caught before commit; nothing recorded wrong)
- **Where:** depth_margin_selection, the manual closeout of `dms_train_20261204_145702`
  ([diagnosis](../../../stages/stage-1/depth_margin_selection/runs/dms_train_20261204_145702/closeout/diagnosis.md)).
- **Applies to:** every study whose launcher runs on `shared.study_engineering`: depth_margin_selection,
  depth_residual_selection and the other `launch.py {issue,launch,closeout,...}` studies.
- **Cost:** $0.

## What happened

A manual `launch.py closeout --run-id … --scr …` without `--kind` and `--arm` wrote `closeout/outcome.json` with
`kind: dms_generate`, the study's first kind, for a dms_train run. The completion check then looked for the wrong
products. Reading the record back caught the error, and the closeout was rerun with
`--kind dms_train --arm depth_margin_grad`.

## Cause

`closeout` builds its launch spec from the command line. With no `--kind`, the spec falls back to the study's first
kind (`study.kinds[0]`). The run's own `governance/authorization.json` names the kind and the arm, but the closeout
does not read them.

## Lesson

A record about a run takes the run's identity from the run's own authorization, never from a command-line default.

## How to apply

- Until this is fixed, always pass `--kind` and `--arm` to `closeout`, then read `outcome.json :: kind` back.
- Fix candidate: `closeout` reads the kind and arm from `runs/<run_id>/governance/authorization.json`, and refuses a
  command line that disagrees with them.

## Reflection

The command was typed from memory. The launcher's usage line names `--kind`, but a default that fills an identity
field fails silently. The same pattern (defaults that bind silently) has bitten tests before, and it is the
reason to prefer refusal over defaulting for anything that names what a record is about.
