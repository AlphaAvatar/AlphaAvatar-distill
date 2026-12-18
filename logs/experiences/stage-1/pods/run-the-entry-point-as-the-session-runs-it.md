# Run a new driver's entry points as the session runs them: from fresh directories, as the script it is

- **Date:** 2026-12-18 (UTC), twice in U-FL-Merge's first build
- **Status:** repaired (`ufl_merge_build.main` creates `--work`; `ufl_merge.py`'s `__main__` runs the package
  module's `main`), each with a regression test and a mutation that reproduces the real failure
- **Where:**
  1. `ufl_merge_build_20261218_094817`: the statistics' relay copy failed to verify after all 20 alignments
     ([diagnosis](../../../stages/stage-1/depth_recurrence/runs/ufl_merge_build_20261218_094817/closeout/diagnosis.md)).
  2. The same build's adoption on the dev box: `ufl_merge.py adopt` refused the real init as "built under other
     statistics or candidate code" (`docs/stages/stage-1/depth_recurrence/UFL_MERGE.md` section 10).
- **Applies to:** every new pod driver and every dev-box CLI that computes or compares an identity.
- **Cost:**
  1. $0.9927 and one attempt. Nothing was lost: the statistics, every pair and the takeover were reused, and
     attempt 2 cost $0.2247.
  2. $0: caught before any record was written.

## What happened

1. `main` created `--out` and never `--work`. The first step that used `--work` as a directory was the relay's
   verifying download (`tempfile.TemporaryDirectory(dir=scratch)`), 52 minutes into the session.
2. `method_identity` digests each function under its module's name. Run as a script, `ufl_merge.py` digested
   `__main__.build_candidate` and the other candidate functions, where the pod's driver, which imports the package,
   had digested `stages.depth_recurrence.ufl_merge.build_candidate`. The same code got two identities.

## Cause

The CPU tests called the steps and the functions directly. They ran `main` only for takeovers that end before the
first relay call, with temporary directories the tests had created, and they compared identities inside one imported
module. Neither entry point was run the way the session runs it: `main` on a pod's fresh directories through every
step, and the CLI as `python ufl_merge.py <cmd>`.

## Lesson

A test of a new driver or CLI runs its entry point as the session invokes it: through `main`, on directories that
do not exist yet, past every external call (a stand-in that uses its arguments as the real call does), and as the
script it is when it computes an identity.

## How to apply

- Run the driver's `main` with fresh `--out` / `--work` paths to the end of each phase. A relay stand-in uses
  `scratch` and `dest` as `relay.put` / `get` / `verify` do.
- A CLI that computes, stamps or compares a code identity runs the package module (`__main__` delegates to the
  package's `main`), and a test runs it with `runpy.run_path(..., run_name="__main__")`.

## Reflection

The first occurrence came after a review that had checked every reader of the driver's output (the takeover, the
teardown gate). The writer's own first external call was not in that list. The second had passed every dev-box check
before the build: `check` and `--check-only` compute identities from the driver's side, never from the CLI.
