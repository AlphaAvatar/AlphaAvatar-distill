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

## 2026-12-04 — Second preparation round: one-reading grant ledger; two accounting errors corrected; B-E's closure written

- Context: the maintainer's second brief of 2026-12-04 accepted the design in principle and asked for a grant-by-grant
  ledger at one reading, the closure of finished grants whose machine-readable state was missing (after checking
  their scope), and no grant, top-up or cap raise.
- Ledger (`plans/funding_ledger.json`, one provider read at 2026-12-04T11:33:39Z; the running gradient-arm pod's
  billed rows of that same snapshot count as dms_train's spend, so nothing is counted twice):
  - project cap $1,310.00; committed $1,213.7007; remaining $96.2993; balance $146.7429;
  - open: `dms_select` ceiling $19.00, spent $6.9961, unspent $12.0039 + reserve $1.00 = $13.0039;
    `dms_train` ceiling $89.23, spent $10.5466 (pod b7fux6gg12f6tj, billed so far), unspent $78.6834 + reserve $1.00
    = $79.6834; together $92.6873;
  - every other grant holds $0: closed by kind (`kinds.<kind>.closed`), by study (`closed`) or by arm
    (`arms_closed`), or a finished legacy programme.
- Corrections to the first round's figures (10:42Z):
  - `dmr1_loop_train` ($56.56 + $1.00) was counted as open: wrong. Both of its granted envelopes are closed by
    `arms_closed`: the parent grant's V2-D arm (2026-11-30, $27.8947 spent, $28.6653 void) and the child grant of V2-M
    (`arm_grants.depth_loop_split`, $49.00 ceiling, 2026-12-02, $31.7008 spent, $17.2992 void). Each is counted
    once, as its own envelope. The issuer already refuses both arms (`study_engineering`). No grant-level closure is
    added: it would close study DMR1-R as a whole, including the never-granted V3 arm, which no decision covers.
  - `projected_residual_engineering` (B-E, $3.00): its decision record of 2026-10-28 closes it ("both authorized
    validations closed"; FAIL, not retried; $2.5634 unused, not transferable). Only the grant's machine-readable
    closure was missing; it is written now from that record (`closed`, utc = the attempt's closeout,
    2026-10-28T10:18:32Z). The remainder is void; this records no new spending and no income.
  - dms_train's spend in the first round was an uptime estimate ($10.74); it is now the provider's billed rows of
    the same reading.
- Residual arm (unchanged amounts): expected actual spending $18.07 (one attempt each); authorized capacity
  $49.11 of ceilings + $2.00 of reserves = $51.11.
- Funding at this reading: free $96.2993 − $92.6873 = $3.61; gap $51.11 − $3.61 = $47.50 (as it read before the B-E
  closure was written: free $0.61, gap $50.50). After depth_margin_selection (its remaining sessions billing
  $22.87 = the gradient arm's $16.71 expected less its $10.5466 billed, plus the real-margin arm's $16.71; both its
  grants closed): remaining $73.43, free $73.43 ≥ $51.11. This is a projection; the funding decision waits for
  depth_margin_selection's settled ledger.
- Decision: nothing issued; no cap raise or top-up; no closed grant's remainder is transferred.

## 2026-12-04 — Approved: metric, budget, storage; formal execution after depth_margin_selection closes out

- Context: the maintainer's third brief of 2026-12-04 (review of d1ce6c28) approves the registered metric and stop
  rules, the budget, and the storage plan (the final on the relay; D's old init relocated). It authorizes two
  execution-chain repairs, the storage handling and the formal execution once its conditions hold, with no further
  request for the same items.
- Budget approved as the residual arm's own grants:
  - `drs_select`: $2.99 per session, $4.49 over every attempt, $1.00 closeout reserve;
  - `drs_train`: $33.05 per session, $44.62 over every attempt, $1.00 closeout reserve;
  - $49.11 of ceilings plus $2.00 of reserves = $51.11 authorized capacity.
- Issue conditions:
  - depth_margin_selection's two arms are closed out and its grants closed with their remainders void;
  - the live ledger is re-read, unposted costs and open grants included;
  - the cap and the balance cover the grants;
  - D's init has been relocated and the live storage gates pass;
  - the execution binds the integrated commit.
- Not allowed: a cap raise, a top-up, a storage purchase, or reuse of a closed grant's remainder. A real shortfall at
  issue is reported and waits.
- Nothing is issued now: depth_margin_selection's gradient arm is still training. The grant files are written when
  the conditions hold.

## 2026-12-05 — Issue conditions met; drs_select and drs_train granted

- depth_margin_selection is closed out: both arms COMPLETE, `dms_select` and `dms_train` CLOSED with their remainders
  void (`depth_margin_selection/budget/decisions.md`, 2026-12-05).
- The review branch was merged by merge commit c63ad1f4 (no rebase, no force push, main untouched). Each conflict was
  in a generated index; this branch's side was kept and the indexes regenerated.
- Storage, in the brief's order:
  1. `uv cache clean` (uv 0.11.11) removed 144,365 files (nominal 11.2 GiB) but freed 2.7 GiB (3,537 -> 6,295 MB):
     most cache files were hard links shared with the virtual environments, which still import.
  2. The relocation then read 6.99 GiB free, short by 0.24 GiB of the 3.5 GiB margin after the 3.73 GiB init. The
     agent's own scratch copies of already-uploaded session bundles (0.48 GiB, no record or protected object) were
     removed, which left 7.45 GiB.
  3. D's old init (`76c8ca19…`, prefix `durable/stage1_single_operator_budget/depth_only/init/36888440ef83bfd6`)
     was fetched and re-hashed per file against its record, then registered
     (`single_operator_budget/storage/init_depth_only.json`).
  4. Only then was the relay copy removed (12:24:04Z), with a tombstone; both ends were re-checked.
  - This is a relocation: the logical product is kept and its identity is unchanged.
  - 3.72 GiB were free afterwards.
- Live ledger (12:20Z, `plans/funding_ledger.json`): project remaining $71.7266, no other open grant holding headroom,
  free $71.73 >= $51.11 authorized capacity and reserves; provider balance $121.94; no pod or volume.
- Grants written from the re-read proposals (`budget/approvals/drs_{select,train}_grant.json`, granted at c63ad1f4):
  `drs_select` $2.99 / $4.49 / $1.00 and `drs_train` $33.05 / $44.62 / $1.00. No cap raise, top-up, storage
  purchase or closed remainder.
- Next: `drs_select` (dry run, issue, session commit, launch), then the reuse check, then `drs_train` unless reused.

## 2026-12-06 — COMPLETE; drs_select and drs_train closed

- Selection `drs_select_20261205_122840` COMPLETE in one attempt ($0.7846 of $2.99; US-TX-4, 42.4 min): kept 0, 5-17,
  34, 35; no numerical refusal; bf16 preflight bitwise in all 4 cases; not a reuse (`plans/reuse_check.json`).
- Training `drs_train_20261205_131358` COMPLETE in one attempt ($15.6089 of $33.05; EUR-IS-2, 843.3 min): 9,701 steps,
  final `e5797762…` durable on the relay, both eval-set-1 modes complete; pod deleted, the provider confirms it gone,
  the account holds no pod and no volume.
- Comparisons (`results/comparisons_seed20260726.json`; one seed, descriptive), static fluid core thinking /
  non-thinking: residual 16.84% / 17.02%; E-D +0.70 [-2.46, +3.85] / -0.53 [-3.74, +2.69]; E-G +4.04 [+0.87, +7.24] /
  +4.39 [+1.58, +7.29]; E-R -4.21 [-7.41, -1.03] / 0.00 [-3.16, +3.11]. Report:
  `docs/stages/stage-1/depth_residual_selection/REPORT.md`.
- Grants closed (`kinds.<kind>.closed`, 2026-12-06T03:25:00Z), remainders void, nothing carried over:
  - `drs_select`: spent $0.7846; $3.7054 of the $4.49 ceiling and the $1.00 reserve void;
  - `drs_train`: spent $15.6089; $29.0111 of the $44.62 ceiling and the $1.00 reserve void;
  - experiment total $16.3935 against $51.11 authorized capacity ($18.07 expected).
- Ledger read 2026-12-06T03:22:04Z: provider billed $1,253.3518; committed $1,254.6397 with the unposted tails
  (drs_train $14.5126 posted of $15.6089); $55.3603 left under the $1,310 cap. No cap raise, top-up, storage
  purchase or closed remainder.
- Weights: the residual init (3.73 GiB) and final (7.46 GiB) stay on the relay as the brief directs; all eight save
  points removed and verified absent. Evidence on the dev box (`~/aad-artifacts/stage1_depth_residual_selection/`).
- Revisit when: the maintainer reviews REPORT.md section 9 (any continuation of the residual metric; how long the relay
  keeps the residual init and final).
