# moi_prep_20261228_094253: diagnosis (attempt 1 of moi_prep)

- **Tried:** the registered preparation, session commit a08c831d, one secure L40S in US-NC-1 at $1.09/h (pod
  xk981veovtmr3y; the first create at 09:45 found no capacity, the second at 09:50 drew it). Admitted before setup:
  the create answer states 188 GB, against the 86.8 GB the host plan derives. Setup 1.8 min.
- **Measured before the failure:**
  - contract and host gate: 7 s;
  - cgroup at the gate: limit 187,999,997,952 bytes, usage 43,478,740,992 bytes;
  - container disk: 107,374,182,400 bytes total, 51,572,449,280 free (setup left 55,801,733,120 bytes);
  - fetch of the Q24 init and the pack: 24.1 s, 4,392,564,878 bytes.
- **Failed:** 38 s after setup, at the build's first model call. `full_search.load_root` resolves the teacher's
  adapter from the process-default registry: "no architecture adapter registered for family 'qwen3'; registered: []".
  The driver never called `register_builtin_adapters()`. Nothing was built, uploaded or measured on the GPU.
- **Why the tests missed it:** registration is explicit, and every test ran in a pytest process whose imports had
  already filled the registry. Lesson: `logs/experiences/stage-1/pods/run-the-entry-point-as-the-session-runs-it.md`
  (the fourth occurrence).
- **Repair:** `prep_driver.main` registers the built-in adapters before anything else. Regression: a subprocess that
  asserts the registry is EMPTY, then runs `main` and resolves 'qwen3' when `run` starts; it fails on the unrepaired
  driver. The real selection's mapping was also checked against the teacher's spec on the meta device
  (`frozen_mapping.problems`: none).
- **Teardown:** the runner's gate after RUN_FAILED (PRODUCTS_UNSECURED: nothing to secure but the report); pod deleted
  at 09:58:19Z, the provider confirms it gone; the account holds no pod and no volume. 8.2 min, $0.1509 recorded.
- **Retry:** not issued. The kind's cumulative ceiling is $1.5243 and this attempt spent $0.1509. The next attempt,
  priced at the registered 1.5x bound from this kind's own measured parts, needs $1.4889, so the cumulative need is
  $1.6398 (short $0.1155). A shorter window was not used to fit the ceiling (the maintainer's rule). Nothing of this
  attempt is reusable: it ended before the build.
- **Evidence:** `evidence/report.json`, `evidence/driver.status`; launch log in the local store
  (`~/aad-artifacts/stage1_multi_operator_initialization/moi_prep_20261228_094253/launch.log`).
