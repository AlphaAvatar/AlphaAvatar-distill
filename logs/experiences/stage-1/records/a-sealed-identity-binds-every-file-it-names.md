# A sealed identity binds every file it names

- **Date:** 2026-12-29 (UTC)
- **Status:** repaired at $0 before any session (caught by the targeted suites: 34 MOI tests and 1 MOS test failed).
- **Where:** MOI's robust recipe added a no-gradient diagnostic of the excluded MOS terms in
  `src/aadistill/training/module_output.py` and a log line in `train.py`. Three frozen measurements (MOS's 3.8, the
  hybrid's round-1 0.019, moi_recal's 7.2) carry implementation identities that name both files; the compatibility rule
  allowed only `module_output.py` to differ, and its record (the sealed term swapped into the CURRENT trainer) cannot
  vouch for a trainer change at all.
- **Applies to:** every change to a file a sealed calibration or diagnostic identity names, however small (a log line).

## Lesson

A sealed measurement stands for this tree only if each file that differs is shown, at exactly its bytes, to compute
what the sealed file computed -- by a record that runs the OLD file, not the current one under an old label. A record
that swaps one module into the current code certifies that module only. The trainer needs a cross-tree run: the
measured commit's `src` exported from git and each tree's own trainer run on the same cases.

## How to apply

- Before touching a file an identity names, list the identities that name it (`implementation.files_sha256`) and the
  paths they were measured on; certify each path (`multi_operator_initialization/compat_tree.py`: the robust, the
  plain recurrent and the ordinary paths).
- An identity check through several records is transitive through this tree (`calibration.certified_to_current`):
  each side's bytes certified equal to the current file, never one record stretched to bytes it did not compare.
- Keep a non-vacuity test: with the cross-tree record gone, every sealed identity must stop matching.
