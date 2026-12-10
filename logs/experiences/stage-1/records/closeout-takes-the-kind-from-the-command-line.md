# A closeout takes the run's kind from the command line

- **Date:** 2026-12-04, again 2026-12-10 (UTC)
- **Status:** fixed 2026-12-10 (`depth_merge.session.run_identity`; test
  `depth_margin_selection/tests/test_mix_training.py::test_a_closeout_takes_the_kind_and_arm_from_the_runs_own_authorization`).
  Two near misses, both caught before commit; nothing recorded wrong.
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

**It happened again on 2026-12-10**, in the closeout of `dms_train_mix_20261209_093937` (v1.1-mix's recovery):
`outcome.json` said `kind: dms_generate` and the study completion `INCOMPLETE` (`unfinished: requests`). Rerun with
`--kind dms_train_mix`, the closeout was `COMPLETE`; both runs write the same files, so the wrong record was
overwritten before any commit. The workaround below lived only in this record, and the command was again typed from
memory.

## Cause

`closeout` builds its launch spec from the command line. With no `--kind`, the spec falls back to the study's first
kind (`study.kinds[0]`). The run's own `governance/authorization.json` names the kind and the arm, but the closeout
does not read them.

## Lesson

A record about a run takes the run's identity from the run's own authorization, never from a command-line default.

## How to apply

- Fixed in the shared launcher (`depth_merge.session.main`, used by every `launch.py` built on it): `closeout` reads
  the kind and arm from `runs/<run_id>/governance/authorization.json :: stage_conditions`, and refuses at $0 a command
  line that disagrees with them. A run with no authorization record still falls back to the command line.
- Still read `outcome.json :: kind` back after a closeout.
- A workaround that lives only in a record does not prevent a repeat: when a near miss recurs, fix it in the code.

## Reflection

The command was typed from memory. The launcher's usage line names `--kind`, but a default that fills an identity
field fails silently. The same pattern (defaults that bind silently) has bitten tests before, and it is the
reason to prefer refusal over defaulting for anything that names what a record is about.
