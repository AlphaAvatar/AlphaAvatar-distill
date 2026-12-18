# ufl_merge_build_20261218_094817 — attempt 1: the statistics' relay copy failed to verify (no work directory)

- **Outcome:** INCOMPLETE ($0.9927 all-in, 53.96 min; pod `hrsnfh8e2fjuu4`, OC-AU-1, $1.09/h). The provider confirmed
  the pod gone, and the account holds no resource (`outcome.json`).
- **Science reached:** all of the statistics and all 20 alignments.
  - Statistics: 79 packed sequences and 231,242 positions (the design's expected values), 222.1 s.
  - Alignments: 19 pairs computed in 2,512.3 s. Pair 1->2 is DMR1 V1's persisted pair, reused because its inputs were
    the same, as the design registers (`build.json :: statistics.alignment_reuse`).
  - Statistics file `merge_statistics.safetensors`: sha256 `48cdb4f1aeaf7e45…`, 4,228,392 B, saved at
    10:47:36Z and secured on the dev box (`evidence/alignments_index.json`).
- **Failure (10:47:42Z, 6 s after the last pair):** `put_statistics` raised `BuildError: the statistics' relay copy did
  not verify: {'verified': False, 'error': "FileNotFoundError: ... '/workspace/dmr1_depth_recurrence_work/tmpx00bel_t'"}`
  (`evidence/failure.json`). The driver wrote its own FAILED report, and the runner secured every file (final
  listing verified, nothing pending), passed its teardown gate and deleted the pod.

## Cause (verified)

The relay's `put` verifies an upload by downloading it into a temporary directory under `scratch`
(`relay._download_hashes`: `tempfile.TemporaryDirectory(dir=scratch)`); the driver passes its `--work` as `scratch`.
`ufl_merge_build.main` created `--out` but never `--work`, and nothing before the statistics' put needed the directory:
the contract and the teacher do not write there, and `weights_step` creates `work/init` with its parents only later.
So the first relay call of the session found no `/workspace/dmr1_depth_recurrence_work`. The CPU tests never ran
`put_statistics` through `main`: the takeover tests end before it, and the statistics test calls the step directly.
The dev box's check-only run does not touch the relay.

Deterministic, engineering only. The method, the statistics and the alignments are unaffected.

## Repair (P12.1)

- `main` creates `--work` before any step (`ufl_merge_build.py`).
- Regression test `test_the_work_directory_exists_before_the_statistics_relay_put`: it takes over exactly this
  attempt's state (statistics saved, relay copy unverified) through the driver's `main`, with a fresh `--work`.
  A stand-in relay uses `scratch` as the real one does. The driver records the statistics' verified relay copy and
  reaches the weights step without collecting the statistics again. With the fix removed, the test fails with this
  attempt's own `FileNotFoundError` signature.

## Retry

Attempt 2 takes this attempt's secured evidence over (`stage-resume`, then `issue --resume-from`). It restores the
statistics file by sha256 and does not recompute the statistics or any pair. It puts the statistics: the relay sends
nothing already at its path with the intended bytes and only verifies. Then it builds the candidate, runs the checks,
puts the init and hands it off. Funded by what the $4.00 cumulative cap leaves after this attempt's closeout.
