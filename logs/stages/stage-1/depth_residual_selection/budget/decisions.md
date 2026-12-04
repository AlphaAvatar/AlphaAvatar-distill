# depth_residual_selection — budget decisions

Stage 1 experiment adding a fourth depth-selection metric (the local window residual-update error) to the same
36 -> 16 comparison as depth_margin_selection. Records here follow AGENTS.md 3.2 (budget records live with the
experiment).

## 2026-12-04 — Preparation at $0; proposal for review; funding gap stated

- Context: the maintainer's brief of 2026-12-04 asked for the preparation only (stop at READY_FOR_REVIEW; no grant,
  no paid resource, no formal selection, init, training or evaluation). depth_margin_selection's gradient-arm training
  (`dms_train_20261204_005858`) keeps running under its own authorization; this round adds $0 to it.
- Ledger read once, live, at 2026-12-04T10:44:34+00:00 (`proposal.py`, the running pod `b7fux6gg12f6tj` expected):
  - provider billed $1211.2273; committed $1212.7781;
  - project cap $1310.00; remaining $97.2219;
  - account balance $147.6639; spend $1.107/h (the gradient-arm pod).
- Proposal (`plans/proposal_formal.json`, `plans/proposal_drs_select.json`, `plans/proposal_drs_train.json`):
  - `drs_select`: expected $1.36 (32.8 driver min), hard cap
    $2.99 (100.1 driver min bound), all attempts $4.49
    (x1.5), reserve $1.00;
  - `drs_train`: expected $16.71, hard cap $33.05, all attempts
    $44.62 (x1.35), reserve $1.00;
  - ceilings and reserves together $51.11.
- Funding against what the cap leaves NOW:
  - depth_margin_selection's open grants hold $92.49 (unspent ceilings
    and reserves of dms_select and dms_train): free $4.73,
    gap $46.38;
  - two older grants record no closure (dmr1_loop_train, projected_residual_engineering: $60.56
    with reserves); counting them too, the gap is $106.94.
- Projection after depth_margin_selection's sessions (they bill their expected $22.20 and its grants close): remaining
  $75.02; fits without the two closure-less grants
  (gap $0.00), gap $36.65 with them.
- Decision: nothing is issued. No closed grant's remainder is reused; the project cap is not raised; the two
  closure-less grants are reported for a bookkeeping closure by the maintainer, not closed here.
- Revisit when: the maintainer reviews `docs/stages/stage-1/depth_residual_selection/REVIEW.md`.
