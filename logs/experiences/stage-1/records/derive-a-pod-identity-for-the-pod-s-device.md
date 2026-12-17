# Derive a pod product's identity for the device the pod will use

- **Date:** 2026-12-17 (UTC), a near miss caught at $0 before any session
- **Status:** not changed in code: the identity is right as defined (the device is part of the session's execution);
  the $0 check is run with `--device cuda` and the report states the cuda identity
- **Where:** depth_recurrence, U-FL-Merge's build preparation (`ufl_merge_build.py --check-only`;
  `docs/stages/stage-1/depth_recurrence/UFL_MERGE.md` section 5)
- **Applies to:** every $0 precomputation of an identity that a pod session derives again: the build drivers'
  `--check-only` (U-FL-Merge, DMR1 V1), the packed search's session contract, any statistics or checkpoint identity
  built from `packed_full_search.build_session` on the dev box
- **Cost:** $0

## What happened

The build driver's $0 check on the dev box, run with `--device cpu`, derived a calibration identity whose session
config hash (`80f93491…`) differed from DMR1 V1's sealed build (`457d5adb…`), although the profile, positions, packing,
operator config hashes and statistics code were all equal. Run again with `--device cuda` (no GPU is needed to build
the session's config), it derived `457d5adb…`, DMR1 V1's.

## Cause

The packed search's session config carries the device it was built for, so its config hash differs between `cpu` and
`cuda`. The identity of a product made on the pod includes that hash.

## Lesson

An identity derived at $0 to stand for a pod's product is derived with the pod's own arguments, the device included;
an identity from a dev-box default describes a session nobody will run.

## How to apply

- Run `--check-only` with `--device cuda` when its identity is to be compared with a pod's record or quoted in a
  report; compare part by part with the sealed record before reading "the same calibration".
- When a part differs, find which argument it comes from before concluding that a definition changed.

## Reflection

The first reading looked like a changed calibration. The part-by-part comparison against DMR1 V1's sealed identity
showed a single differing field and pointed at the argument, before anything was written into the report.
