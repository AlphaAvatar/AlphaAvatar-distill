# A copy is redundant only to the readers that can reach the other copy

- **Date:** 2026-12-18 (UTC)
- **Status:** repaired at $0 before the session (caught in the maintainer's review of `ae00119e`):
  `ufl_merge.retire_problems` / `final_evaluated`, checked by `relocate_dms_option_a.py --retire` before any
  tombstone or relay call
- **Where:** depth_recurrence, U-FL-Merge's archive plan (`configs/stages/stage-1/depth_recurrence/ufl_merge_design.json
  :: storage.archive`; `docs/stages/stage-1/depth_recurrence/UFL_MERGE.md` section 10). No run had happened.
- **Applies to:** every relocation of a training object off the relay (an init, a save point, a final, a statistics
  file): `relocate_dms_option_a.py`, `relocate_relay_finals.py` and any later archive plan.
- **Cost:** none (no session ran). Under the earlier plan, a final whose evaluation was interrupted after the final was
  persisted, with the pod gone, could have had its relay copy removed as soon as the dev box's copy verified. The resume
  attempt then finds no final on the relay.

## What happened

The archive plan gave the init a retire gate (the training unit closed out) and the final none: "right after its
dev-box copy verifies, no pod on the account". A real session can persist the final, lose its evaluation and have
its pod deleted. The next attempt is a resume. It reads the final from the relay (`train_driver.final_record`,
`restore_final`), never from the dev box: a pod cannot read the dev box, whose uplink carries no checkpoint.

## Cause

The local copy was treated as making the relay copy redundant. It is redundant only for readers that can reach the
local copy. The final's remaining reader, a resume pod, cannot. "No pod" says nothing is reading now, not that
nothing will.

## Lesson

A copy may be removed only when every reader that can reach only that copy is done. "Done" is shown by a fact bound
to the object itself: its sha256, its unit and the plan it was made under. A run id or any COMPLETE of the same kind
is not enough. The fact may come from any legal attempt, since a resume that finishes the work on the same bytes
counts as much as the attempt that produced them.

## How to apply

- For each object an archive plan relocates, list who reads the copy being removed: a fresh attempt, a retry, a
  resume, an evaluation. Gate the removal on each one's completion record.
- Bind the gate to the object. The final's gate needs a `ufl_merge_train` closeout record that is COMPLETE, whose
  `completion.session` shows this unit's final at this `model.safetensors` sha256 and both modes' sets bound to it,
  and whose grant names the same training plan (path and sha256) as the producing session's.
- Let the backup (`--fetch`) run early: a verified local copy never licenses the removal by itself.
- Test through the tool's real `--retire`, with the relay call stood in, on a closeout record the real writer produced.
  Check the refusals (no record, one or both modes interrupted, another final, unit, plan or arm), check that no
  tombstone is written and no remove is called, and check the one licensed removal (`test_ufl_merge.py`).

## Reflection

The init's gate was written because the init is the training's input, obviously. The final was treated as an output,
so its relay copy looked spent once evaluated "on the pod". The plan assumed the evaluation runs in the same session
as the training. A session that loses its pod between the two was not considered. The archive plan now names each
copy's readers, not its role.
