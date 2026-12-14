# A completeness check starts from the expected set, never from the file

- **Date:** 2026-12-15 (UTC; maintainer review of `7ce0b420`)
- **Status:** repaired at $0 before the session (`depth_margin_selection/init_check.py`, `d37e1771`); caught in review
- **Where:** `fl_driver.tensor_check` (the endpoint-preserving inits, `dms_select_fl`)
- **Applies to:** every check that an artifact holds what it should: an init's tensors, a final's files, an archive's
  members, a set's items.
- **Cost:** nothing spent; the defect would have let an incomplete init reach training.

## What happened

The review loaded a tiny model through the real check and removed, one after another, a block's
`mlp.down_proj.weight`, the final `norm.weight` and `embed_tokens.weight`: the check said PASS each time. It walked
the tensors present in the student file and compared each with its teacher source, so a tensor that was absent was
never compared, and a block that kept any tensor still counted as present.

## Cause

The loop's domain was the file under test. A comparison over what is there can only find differences, never
absences; the block count and the "every compared tensor equal" flag both stayed true.

## Lesson

Derive the expected set independently (here: from the teacher's module tree, the kept list and the writer's
serialization), compare names in both directions, then compare each tensor's dtype, shape, element count and bytes;
count what the file really holds (parameters) against the expectation and the config's formula; and confirm a reload
by the real loader neither reports missing keys nor fills anything (bytes again). Test with removals, additions and
substitutions, one at a time and cumulatively, and mutate each gate to see a test fail.
