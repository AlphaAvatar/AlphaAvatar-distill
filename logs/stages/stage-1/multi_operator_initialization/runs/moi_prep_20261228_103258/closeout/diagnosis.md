# moi_prep_20261228_103258: diagnosis (attempt 2 of moi_prep)

- **Tried:** the registered preparation under the grant's supplement attempt2 (cumulative $1.6398), session commit
  ee81f643, with attempt 1's repair (the adapters registered at the driver's entry). One secure L40S in US-TX-4 at
  $1.09/h (pod c6bdaotkxo87rd), created at the first try; the create answer's 188 GB admitted against 86.8 GB; setup
  2.0 min.
- **Measured before the failure:**
  - contract and host gate: 5 s;
  - cgroup at the gate: 43,455,197,184 bytes used of 187,999,997,952;
  - container disk free 51,572,645,888 of 107,374,182,400 bytes;
  - fetch: 26.8 s;
  - the teacher loaded on the GPU in 12 s (`TEACHER_LOADED`): attempt 1's repair held.
- **Failed:** 1 s later, saving the width step's mapping. SOB1's `phase1_driver.save_mapping` builds the manifest
  with `common.mapping_manifest`, which asks SOB1's bound design whether the arm declares a residual-width projection
  (`design()["arms"][arm]["build"]`). The MOI arm is in no SOB1 design: `KeyError: 'moi_ffn4864_q24_u28'`. Nothing was
  materialized, saved or uploaded.
- **Why the tests missed it:** the build path past the teacher's load had never been run. Its pieces were tested
  (the width -> depth composition and the gates on tiny models, `persist` with a relay stand-in), but not `build`
  itself.
- **Repair:**
  - `prep_driver.save_mapping` saves and reloads the mapping by its content digest without the design lookup. MOI
    declares no width projection; the mapping must hold none and owns `mapping.json` only.
  - `prep_driver.package_problems` (in the contract) refuses unless SOB1's package rule and teacher, which the smoke
    check's packaging reads, are MOI's design's. They are today.
- **Regression:** `build` -> `persist` end to end on a tiny world in the records' own formats (the driver's own code;
  only the teacher's source and the relay are stand-ins; the Q24 file built from the same teacher by Q24's selection):
  every gate equal, the reload finite, 12 terms on 6 logical positions, the init record legal but for the smoke. The
  test reproduces this attempt's KeyError on the unrepaired driver.
- **Not run:** a real-size CPU rehearsal was attempted on the dev box and killed by the kernel (it exceeded the shared
  machine's memory): not repeated.
- **Teardown:** the runner's gate after RUN_FAILED; pod deleted at 10:43:14Z, the provider confirms it gone; no pod,
  no volume. 8.23 min, $0.1513 recorded.
- **Retry:** not issued. The kind has spent $0.3022 of $1.6398. The next attempt at the registered 1.5x bound needs
  $1.4889, $1.7911 cumulatively: short $0.1513. Nothing of this attempt is reusable: it ended before anything was
  saved.
