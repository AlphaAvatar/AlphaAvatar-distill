# Run a new driver's entry points as the session runs them: from fresh directories and a fresh process, as the script it is

- **Date:** 2026-12-18 (UTC), twice in U-FL-Merge's first build; a third time 2026-12-26 (MOS's first diagnostic); a
  fourth and a fifth 2026-12-28 (MOI's first two prep attempts); a sixth 2026-12-28 (MOI's first pair
  training attempt); a seventh 2026-12-31 (MOI round 2's first concurrent trainings)
- **Status:** repaired (`ufl_merge_build.main` creates `--work`; `ufl_merge.py`'s `__main__` runs the package
  module's `main`; `prep_driver.main` fills the adapter registry), each with a regression test and a mutation that
  reproduces the real failure
- **Where:**
  1. `ufl_merge_build_20261218_094817`: the statistics' relay copy failed to verify after all 20 alignments
     ([diagnosis](../../../stages/stage-1/depth_recurrence/runs/ufl_merge_build_20261218_094817/closeout/diagnosis.md)).
  2. The same build's adoption on the dev box: `ufl_merge.py adopt` refused the real init as "built under other
     statistics or candidate code" (`docs/stages/stage-1/depth_recurrence/UFL_MERGE.md` section 10).
  3. `mos_diag_20261226_100626`: the driver's preflight re-derived the design, which read the training pack at its
     repository path before the driver had fetched it
     ([diagnosis](../../../stages/stage-1/module_output_supervision/runs/mos_diag_20261226_100626/closeout/diagnosis.md)).
  4. `moi_prep_20261228_094253`: the build's first model call, `full_search.load_root`, resolved the teacher's adapter
     from the process-default registry, which a fresh interpreter leaves empty ("no architecture adapter registered
     for family 'qwen3'"); the driver never called `register_builtin_adapters()`
     (`logs/stages/stage-1/multi_operator_initialization/runs/moi_prep_20261228_094253/evidence/report.json`).
  5. `moi_prep_20261228_103258`: past the teacher's load, the mapping's save through SOB1's `phase1_driver.
     save_mapping` asked SOB1's bound design whether the MOI arm declares a residual width (`KeyError` on the arm).
  6. `moi_train_20261228_135952`: the Q24 + MOS arm's training driver picked the authorization's loader by its ARM
     (MOS) before reading the kind; MOS's loader refused `moi_train` 5 s in, and the pair aborted
     (`logs/stages/stage-1/multi_operator_initialization/budget/decisions.md`).
  7. `moi_r2_train_20261231_130651` (W16) and `moi_r2_train_20261231_130559` (W24): a new LAUNCHER module,
     `depth_merge/concurrent.py`, sat in the training driver's directory; the driver runs as a script, so that
     directory is `sys.path[0]`, and `import concurrent.futures` (asyncio, through huggingface_hub's tqdm) loaded it:
     "No module named 'concurrent.futures'; 'concurrent' is not a package", one second into the driver
     (`runs/moi_r2_train_20261231_130651/` secured `report.json`). Renamed `concurrent_sessions.py`.
- **Applies to:** every new pod driver and every dev-box CLI that computes or compares an identity; every new module
  in a directory a driver runs from.
- **Cost:**
  1. $0.9927 and one attempt. Nothing was lost: the statistics, every pair and the takeover were reused, and
     attempt 2 cost $0.2247.
  2. $0: caught before any record was written.
  3. $0.1271 (6.9 min, stopped 8 s after setup; nothing measured).
  4. $0.1509 (8.2 min, 38 s after setup; nothing built). With a cumulative ceiling sized to one attempt, it also left
     the next attempt's registered bound outside the grant ($0.1155 short).
  5. $0.1513 (8.23 min, 51 s after setup; nothing saved); the raised ceiling again short for the next attempt
     ($0.1513).
  6. $0.6661 (18.1 min, 5 s after the driver started, after a 5 h wait for stock at $0); the kind's envelope then
     funded one more full window only at the provider's list price.

  7. W16 $0.1386 (7.5 min, nothing trained); W24 its draws' setups (its closeout records the figure); D24's first
     artifact consumed at $0 by an unrelated gate. Each candidate's next attempt stays inside its cumulative cap.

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

3. MOS's driver ran `design.design_problems()` at its preflight. The design's derivation reads the A-MIX pack from
   the repository's artifacts tree, which exists on the dev box and not on the pod (a custom kind stages no relay
   input; the driver fetches the pack later, into its work directory).

## Cause, the third time

The driver's tests did run `main` on fresh directories, past the stand-in fetch, but in a world that STUBBED the one
preflight that reads a dev-box-only file. A stand-in for a check that is cheap on the dev box removed exactly the
difference between the dev box and the pod.

## Cause, the fourth time

Registration is explicit (`aadistill.initialization.adapters`: importing registers nothing). Every test of the MOI
driver ran in a pytest process whose earlier imports had already filled the registry, and no test ran the build's
model calls in a fresh interpreter. The process-global state the pod starts from was never the state the tests ran in.

## Cause, the fifth time

A helper borrowed from another study (SOB1's mapping save) reads THAT study's bound design. Each borrowed helper was
unit-tested where it lives, and the MOI build was tested in pieces; `build` itself, which strings the helpers
together under MOI's records, had never run anywhere before the pod.

## Cause, the sixth time

MOI's pair is the first to train an arm of ANOTHER study (MOS's `mos_q24`) under a new study's kind. The test
checked the function the driver should call (`launcher_of(arm, kind)`), not the driver: `main` looked the
loader up by the arm first and asked for the kind only after loading. A new session shape (an arm under a kind
its own study does not have) reached a line that every earlier shape passed by coincidence.

## Cause, the seventh time

The new module was imported by every test as a package module (`stages.depth_merge.concurrent`), where its name is
harmless; no test ran the training driver as the script it is after the file was added beside it. The rule was
already known (2026-10-28, `teacher_modes/statistics.py`) and lived only in memory, with no check.

## Lesson

A test of a new driver or CLI runs its entry point as the session invokes it: through `main`, on directories that
do not exist yet, past every external call (a stand-in that uses its arguments as the real call does), and as the
script it is when it computes an identity.

## How to apply

- Never stub, in the driver's test world, a check the driver runs on the pod; make it fail loudly instead if it must
  not run there (a stand-in that raises). A driver checks what only it holds -- the inputs it fetched -- and leaves the
  repository's identity to setup, which binds it by sha256.

- A driver's whole phase runs end to end in a test before a pod does: the driver's own function, the records in
  their real formats (shrunk), only the expensive source (the teacher's weights) and the network (the relay) stood
  in. Its pieces passing is not the phase passing: helpers borrowed from another study read that study's state.
- Process-global state (a registry, an environment variable, a cwd) is tested in a fresh interpreter (a subprocess
  that first asserts the state is empty, then runs the entry point): a pytest process has usually filled it already.
- When a session gives an existing driver a new shape (an arm under another study's kind, a new pair), run its
  `main` once per arm with the real artifact and the committed plan up to the first expensive call before the
  pod (`read_authorization` and every gate after it run real).
- Run the driver's `main` with fresh `--out` / `--work` paths to the end of each phase. A relay stand-in uses
  `scratch` and `dest` as `relay.put` / `get` / `verify` do.
- No module under `scripts/` is named like a standard-library module: enforced by
  `tests/docs/test_repository_structure.py::test_no_script_module_is_named_like_a_standard_library_module`
  (2026-12-31). A rule that lives only in a note is not a check.
- A CLI that computes, stamps or compares a code identity runs the package module (`__main__` delegates to the
  package's `main`), and a test runs it with `runpy.run_path(..., run_name="__main__")`.

## Reflection

The first occurrence came after a review that had checked every reader of the driver's output (the takeover, the
teardown gate). The writer's own first external call was not in that list. The second had passed every dev-box check
before the build: `check` and `--check-only` compute identities from the driver's side, never from the CLI.
