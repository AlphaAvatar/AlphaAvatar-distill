# v3_mse_diag_20261211_100514 (attempt 1): refused at setup, AUTHORIZATION_MISMATCH

- **What ran:** pod `kdzg5o6qc2kcnc` (L40S, $1.09/h) created at 10:07:26Z; setup began at 10:10:05Z and stopped at
  10:12:14Z (`SETUP_RC=98`). The pod was deleted at 10:12:25Z and the provider confirms it is gone. 5.02 minutes,
  $0.0924 all in (`outcome.json`). The driver never started; no measurement was made.
- **What failed:** setup recomputes the kind's bound conditions on the pod (`launch.v3_conditions` ->
  `v3_mse.conditions` -> `design_problems` -> `baseline()`). `baseline()` called
  `depth_margin_selection.baseline.initialization`, which resolves EVERY binding of the baseline record. That
  includes `method.frozen_inputs.calibration_items`, an untracked `artifacts/` file this session does not ship.
  The pod's resolve raised `BaselineError ... calibration_v3/calib.hybrid_d4_base.v2.items.jsonl is missing`, and
  setup refused.
- **Why it was not caught at $0:** every dev-box check, the issue and the tests ran where `artifacts/` exists. The
  standing lesson (run setup's binding snippet in a clean `git worktree` of the session commit before a new kind's
  first paid launch) was not applied.
- **Repair:**
  - `v3_mse.baseline` re-checks every baseline binding the session holds. It leaves out only bindings to untracked
    `artifacts/` files absent locally, which this study never reads. On the dev box all are present and checked.
    The derived values and the bound conditions are unchanged.
  - Regression: `test_v3_mse.test_the_conditions_hold_without_the_untracked_artifacts`.
  - Before attempt 2: the kind's conditions were computed in a clean worktree of the tree, with no `artifacts/`.
- **Retry:** yes, as a new run with a new one-use authorization, inside the same grant. Attempt 1's $0.0924 counts
  against the $5.00 cumulative ceiling.
