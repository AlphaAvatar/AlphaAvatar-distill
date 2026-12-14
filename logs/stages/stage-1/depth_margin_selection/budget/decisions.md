# depth_margin_selection — budget decisions

Stage 1 experiment comparing three depth-selection metrics for the same 36 -> 16 student (KL baseline D, signed
gradient margin, real-bypass margin). Records here follow AGENTS.md 3.2 (budget records live with the experiment).

## 2026-12-03 — Top-up verified; no authorization issued (preparation round)

- Context: the maintainer reported a $150 RunPod top-up and asked, in the same message, for the preparation of this
  experiment only (stop at READY_FOR_REVIEW; no formal selection, initialization, training or evaluation).
- Ledger read once, live, at 2026-12-03T08:01:37Z
  (`provider/runpod_billing_v2_2026-12-03T0801Z.json`, `scripts/shared/project_position.py --snapshot`):
  - account balance $166.3952 (previous snapshot 2026-12-02T21:57Z: $16.3952, so +$150.0000 arrived);
  - current spend $0.00/h; no pods; no network volumes;
  - provider billed $1,193.6043; committed $1,193.6403 (seven partially posted tails, $0.0360 in all);
  - project cap $1,210.00 (newest grant stating one:
    `logs/stages/stage-1/depth_merge/budget/approvals/dmr1_dmr1_mix_select_grant.json`); remaining $16.3597.
- Decision: the top-up raises the account balance only. It does not raise the project cap and does not reopen any
  closed grant's void remainder. No grant or authorization is issued in this round; every paid step of the formal
  phase is priced in the proposal (`plans/`) for the maintainer's review, with the cap difference stated there.
- Alternatives considered: none; the brief rules out treating the top-up as a cap raise.
- Revisit when: the maintainer reviews the READY_FOR_REVIEW report.

## 2026-12-03 — Formal-phase proposal for review; project-cap shortfall stated

- Context: the preparation is complete at $0 (`docs/stages/stage-1/depth_margin_selection/REVIEW.md`).
- Proposal (`plans/proposal_formal.json`, estimates from D's measured DEPTH timing and training unit and this data's
  own sizes; the tree-mask penalty 1.3x is assumed, not measured):
  - `dms_generate`: expected $0.76, hard cap $2.26, reserve $1.00;
  - `dms_select`: expected $8.23, hard cap $9.47, reserve $1.00;
  - `dms_train` x 2: expected $32.51, hard caps $36.39, reserves $2.00;
  - total expected $41.50; hard caps with reserves $52.12.
- Against the live position (remaining $16.3597 under the $1,210.00 cap): short by $35.76 in hard caps with
  reserves ($25.14 at the expected cost). The $166.40 balance covers either; the cap is the maintainer's decision.
- Decision: none issued. No grant, kind or authorization exists for this experiment.
- Revisit when: the review decides the data definition, the cap and the storage (REVIEW.md section 9).

## 2026-12-03 — Round 2 (review of 948d4e6c): proposal re-derived; generation first; no authorization issued

- Context: the maintainer's review kept the experiment and asked for repairs, the execution chain and a re-derived
  budget and storage plan; no grant, no cap raise, no use of closed remainders; paid generation awaits its own approval.
- Ledger read live at 2026-12-03T10:47Z (`SE.live_position`): committed $1,193.6403, cap $1,210.00, remaining
  $16.3597, balance $166.40, no pods or volumes (unchanged since 08:01Z).
- Proposals (`plans/proposal_{dms_generate,dms_select,dms_train}.json`, summary `plans/proposal_formal.json`; the
  selection priced from an ESTIMATED branch layout until generation exists):
  - `dms_generate`: expected $1.15, hard cap $2.06, ceiling over attempts $3.09, reserve $1.00;
  - `dms_select`: expected $7.34, hard cap $14.10, ceiling $21.15, reserve $1.00;
  - `dms_train` x 2 arms: expected $33.42, hard caps $66.10, ceiling $89.23, reserve $1.00;
  - totals: expected $41.91 (running cost alone), hard caps + reserves $85.26, ceilings + reserves $116.47.
  - Last round's figures are superseded: its $41.50 was the expected running cost without reserves and its $52.12
    the hard caps with reserves, both under a tree-mask path this round retired.
- Cap: a raise of $68.90 (hard caps + reserves, one attempt each) or $100.11 (every kind's retry ceiling + reserves);
  the balance covers either. Generation alone ($3.09 + $1.00) fits the current remainder.
- Storage (`plans/storage_plan.json`, live inventory `storage/inventory_2026-12-03T1020Z.json`): a training session
  needs 39.99 GiB against 36.44 GiB relay headroom; with no decision the first training is 11.39 GiB short. Option A
  (relocate the V2-D final and the v1-new init to the dev box, confirm the bundle rule for 21 rebuildable session
  bundles, each DMS final to the dev box) fits with a 1.36 GiB relay margin and 3.16 GiB dev-box free at the end;
  option C (buy >= 14 GiB) fits with 2.61 / 14.74 GiB. No named object meets AGENTS.md 2.5's standing rule.
- Decision: none issued. `launch.py budget` (read-only) shows generation and selection within the remainder and
  each training session outside it; no grant file exists for any kind.
- Revisit when: the maintainer decides generation first (REVIEW.md section 7, item 1), then the cap and storage.

## 2026-12-03 — Round 3: dms_generate granted (the maintainer's brief); nothing else

- Decision (maintainer, quoted in `budget/approvals/dms_generate_grant.json`): authorize `dms_generate` only;
  single attempt hard cap $2.06; every attempt, round 1 and a necessary round 2 together inside $3.09; $1.00 reserve
  for closeout only (never extra generation); $4.09 in all. The project cap stays $1,210.00; no top-up; no closed
  grant's remainder.
- Before the grant: live ledger committed $1,193.6403, remaining $16.3597, balance $166.40, no pods or volumes.
- Round 1 binds `requests_v3/round1.jsonl` sha256 090d9945... (2,520 requests); a round 2 is issued only after round
  1 is applied, with its own request file, hash and artifact, inside what round 1 leaves of $3.09.
- Not granted: dms_select, dms_train, any cap raise or storage action.

## 2026-12-03 — Round 3: generation COMPLETE ($0.7207 of $3.09); kind closed; data INCOMPLETE, pending review

- Runs: dms_generate_20261203_113338 aborted at $0 before any resource (a bound condition's type; fixed);
  dms_generate_20261203_113721 round 1 COMPLETE $0.5482 (2,520/2,520 sealed, pod 29.7 min, provider confirms gone);
  dms_generate_20261203_121005 round 2 COMPLETE $0.1725 (12/12 sealed, 9.4 min, provider confirms gone).
- The kind is CLOSED in its grant (`kinds.dms_generate.closed`): $2.3693 of the ceiling and the $1.00 reserve void.
- Ledger at 12:21Z: committed $1,194.3610 (unposted tails counted), project remaining $15.639, balance $165.74, no pods
  or volumes; the provider's rows for both pods not yet posted.
- Data: `generated_v3/round2` (pairs sha256 c27a75b5...), 212 of 558 turns ready, ready weight 0.6519 -- INCOMPLETE,
  PENDING DATA REVIEW; the data contract stays PROPOSED.
- Re-priced from the generated data (`plans/proposal_after_generation.json`): selection $6.53 expected / $12.60 cap /
  $18.90 ceiling; training x 2 unchanged ($33.42 / $66.10 / $89.23); remaining phases need +$65.06 (hard caps +
  reserves) or +$94.49 (ceilings + reserves) of project cap. Relay headroom 36.20 GiB (12:22Z).
- Revisit when: the maintainer reviews DATA_REVIEW.md (decisions in its section 9).

## 2026-12-03 — Round 4 ($0): verdict and construction repairs; existing outputs re-read; no generation

- Brief: the maintainer's fourth-round brief of 2026-12-03 approves two construction rules (counterfactual same-type
  QA answers; deterministic terminal edits of verified responses) and grants no paid generation, GPU session, cap
  raise, storage purchase or later-stage authorization. `dms_generate` stays CLOSED; its void remainder funds nothing.
- Spent this round: $0. No pod, no volume, no relay write; the ledger was only read (13:39Z: committed $1,194.361,
  project remaining $15.639, balance $165.68; the earlier $165.74 moved as the provider posted round 3's tails).
- Data: `generated_v4/candidate` (pairs sha256 recorded in `data_contract.json :: candidate`), 333 of 558 turns ready,
  ready weight 0.9125 -- INCOMPLETE, PENDING DATA REVIEW; the data contract stays PROPOSED and accepts the approved
  `terminal_edit` mechanism.
- Re-priced (`plans/proposal_after_generation.json`, schema v3): closed generation's ACTUAL $0.7207 is listed apart
  (`closed_actuals`); future sessions only, all estimates: selection $6.56 expected / $12.67 cap / $19.00 ceiling,
  training x 2 $33.42 / $66.10 / $89.23; future hard caps + reserves $80.77, ceilings + reserves $110.23; project cap
  raise +$65.13 / +$94.59. `DATA_REVIEW.md` round 4 states the same figures.
- A further generation round (positive resamples, listed in DATA_REVIEW.md round 4, R4.9) is a request, not a grant.
- Revisit when: the maintainer reviews DATA_REVIEW.md round 4.

## 2026-12-03 — Round 5 ($0): four verdict repairs, per-item readings, round-3 resample proposal (no grant)

- Brief: the maintainer's fifth-round review of 2b8c3717 -- $0 repairs, readings, derived-data construction and execution
  preparation; no GPU generation, selection, initialization, training or evaluation; no grant, cap raise or storage.
  `dms_generate` stays CLOSED and its void remainder is not reused.
- Spent this round: $0. No pod, no volume, no relay write; the ledger was only read (15:08Z: committed $1,194.361,
  provider billed $1,194.3188, project remaining $15.639, balance $165.68, no pods or volumes).
- Data: `generated_v5/candidate` (sha256 in `data_contract.json :: candidate`), 515 of 558 turns ready (92.29%), ready
  weight 0.9556 -- INCOMPLETE, PENDING DATA REVIEW; the data contract stays PROPOSED.
- Proposed, NOT granted: a new kind `dms_resample` (round 3: 784 positive resamples, tier A 13 turns x 16, tier B 18
  turns x 32 more; `pairs_v5/requests_manifest.json`, requests sha256 a3382d58...). `plans/proposal_dms_resample.json`:
  expected $0.31 (measured overhead), per-attempt hard cap $1.56 (the launcher's plan: hard deadline 81.3 min,
  all-in $1.5497 at $1.11/h), every attempt together $2.34, closeout reserve $1.00 outside it -- $3.34 in all, inside
  the $15.639 the project cap leaves. `launch.py budget --kind dms_resample` reads the same figures (fundable now).
- Revisit when: the maintainer reviews DATA_REVIEW.md round 5 and decides the resample grant.

## 2026-12-03 — Round 6: dms_resample granted (the maintainer's brief); nothing else

- Decision (maintainer, quoted in `budget/approvals/dms_resample_grant.json`): authorize `dms_resample` for the
  registered A+B list only (784 requests, requests sha256 a3382d58...); single attempt hard cap $1.56; every attempt
  together $2.34; $1.00 closeout reserve, never for generation; $3.34 in all; one L40S at the proposal's price limit,
  120 GB container disk, no network volume. The project cap stays $1,210.00; no top-up; dms_generate stays CLOSED and
  its void remainder is not restored or transferred.
- Before the grant ($0): round-3 consumers (assemble.py reads its shards, freeze.py apply --manifest), QA and tool
  derived positives accepted only by readings, a real-entry test; committed cee5cb25. Launch gates at 15:44Z: funds
  $165.68, project remaining $15.639, all-in $1.5497 over 82.5 min inside $1.56.

## 2026-12-03 — Round 6: resampling COMPLETE ($0.3207 of $2.34); kind closed; data INCOMPLETE, pending review

- Run: dms_resample_20261203_154315 COMPLETE in one attempt -- 784/784 requests sealed (346,297 generated tokens,
  worker 421.6 s), pod 17.4 min at $1.09/h, provider confirms gone; no resource remains on the account.
- The kind is CLOSED in its grant (`kinds.dms_resample.closed`): $2.0193 of the ceiling and the $1.00 reserve void.
- Ledger at 16:07Z: committed $1,194.6817 (the session's $0.3207 included), project remaining $15.3183, provider
  balance $165.3638 (moved -$0.3169); the provider's billing rows for this pod were not yet posted (billed $1,194.3188
  unchanged) -- the unposted tail is this session's own.
- Data: `generated_v6/candidate` (sha256 in `data_contract.json :: candidate`), 526 of 558 turns ready, ready weight
  0.9693 -- INCOMPLETE, PENDING DATA REVIEW; the data contract stays PROPOSED.
- Revisit when: the maintainer reviews DATA_REVIEW.md round 6 (any further sampling is a new request).

## 2026-12-04 — Round 7 ($0): response-preference pairs; candidate complete under a PROPOSED contract v2

- Brief: the maintainer's seventh-round brief -- admit, for turns with no correct response, two responses ordered by
  task evidence (preferred / dispreferred), keeping absolute verdicts apart; no selection, initialization, training,
  evaluation, paid resource or reopened grant. Both generation kinds stay CLOSED.
- Spent this round: $0; the ledger was only read (17:18Z: committed $1,194.6817, remaining $15.3183, balance
  $165.36; round 6's billing rows still unposted).
- Data: `generated_v7/candidate` -- 558 / 558 ready under the PROPOSED `data_contract_v2.json` (526
  correct_vs_wrong unchanged, 32 strict preference pairs from `generated_v7/preference_readings.json`); not frozen,
  not approved.
- Re-priced from the actual pair layout (estimates, `plans/proposal_after_generation.json`, `proposal_dms_select.json`,
  `proposal_dms_train.json`): selection $6.56 expected / $12.67 cap / $19.00 ceiling; training x 2 $33.42 / $66.10 /
  $89.23; reserves $1.00 per kind; future totals $80.77 (hard caps + reserves) / $110.23 (ceilings + reserves);
  project cap raise +$65.45 / +$94.91. Storage plan unchanged (39.99 GiB per training session; relay 36.20 GiB).
- Revisit when: the maintainer reviews DATA_REVIEW.md round 7 (contract v2, the preference rule, then the grants).

## 2026-12-04 — Round 8: data approved and frozen; selection, initialization, single-seed recovery and evaluation granted; cap $1,310; storage option A

- Brief: the maintainer's eighth-round brief (review of 442147a3). Approved: `data_contract_v2.json`, `dms_pref@v1`,
  the candidate `generated_v7/candidate/pairs.jsonl` (9ce465c89c355fa180cfd2b33ebffce90003ba6d29ce0a5d9d92a76b0ca61794),
  the 526 correct–wrong pairs and the 32 evidence-backed preference pairs (the 4 bound overrides included).
- Frozen: `data/stages/stage-1/depth_margin_selection/frozen_v1/{pairs.jsonl,manifest.json}`, a copy of the reviewed
  candidate checked by its full sha256 (`contract.approve`); the contract is APPROVED over it and the formal entry
  passes (558 turns, weight 1.0, packing f134fa8c, weights 6850895a). Both searches read this one file.
- Grants (`budget/approvals/`): `dms_select` $12.67 per session / $19.00 all attempts / $1.00 reserve (both searches and
  both inits); `dms_train` $33.05 per session -- the two training sessions together $66.10 -- / $89.23 for every
  attempt of both arms, evaluation and retries included / $1.00 reserve. Ceilings + reserves $110.23.
- Project cap: $1,210 -> $1,310 (+$100), stated by both grants (`project_cap_before_usd` 1210). Both grants fell on
  UTC 2026-12-03, the day `dms_resample` stated $1,210: `derive_budget.latest_project_cap` now orders same-day caps
  by the cap a raising grant records as replaced, and still refuses an unordered pair (regression test).
- No top-up; `dms_generate` and `dms_resample` stay CLOSED and their remainders void. One registered L40S.
- Storage option A approved: relocate the V2-D final b5d60710 and the v1-new init 1d556a8d to the dev box (download,
  full manifest and hashes, registration, record and tombstone, relay removal, re-check), retire the 21 rebuildable
  session bundles under the bundle rule, relocate each new DMS final after its session.
- Revisit when: the selection session closes (adopt the init records, derive the plans), and at each training closeout.

## 2026-12-05 — Round 8: both arms COMPLETE; dms_select and dms_train closed ($6.9961 and $36.6044)

- Selection: `dms_select_20261203_183219` COMPLETE in one attempt ($6.9961). The kind is CLOSED in its grant
  (`kinds.dms_select.closed`): $12.0039 of the $19.00 ceiling and the $1.00 reserve void.
- Training, real margin: `dms_train_20261204_214016` COMPLETE in one attempt ($15.6994, 848 min, 9,701 steps and both
  eval-set-1 modes).
- Training, pure gradient, $20.9050 over six runs:
  - `dms_train_20261204_005858` ($14.6818) trained every step but lost its final at the upload; the driver was repaired.
  - The takeover from step_007728 stalled at setup three times (`_145702` $1.1709, `_161100` $0.6856, `_170130` $0.4485).
    The setup client was pinned after the third stall.
  - One draw found no capacity (`_165157`, $0).
  - The fifth draw completed (`_175158`, $3.9182).
- The dms_train kind is CLOSED in its grant (`kinds.dms_train.closed`): $36.6044 spent, $52.6256 of the $89.23 ceiling
  and the $1.00 reserve void; the issuer refuses the kind (checked at $0). No second seed is authorized.
- Ledger at 12:05Z: the provider had billed $1,237.2747; committed $1,238.2734 with the unposted tails; $71.7266 under the
  $1,310 cap; no pod or volume on the account. Experiment total over all five kinds: $44.6419.
- Storage option A: both finals relocated to the dev box (fe490875..., e8b05426...), relay copies retired with
  tombstones; both inits stay on the relay (7.46 GiB) until the maintainer decides. `uv cache clean` (residual-experiment
  brief) freed 2.7 GiB of a nominal 11.2 GiB (hard links).
- Results: `results/comparisons_seed20260726.json`; report `docs/stages/stage-1/depth_margin_selection/REPORT.md`.
- Revisit when: the maintainer reviews the report (a second seed or a follow-up on the real-margin selection needs its
  own design and grant; the inits' retention).

## 2026-12-07 — The real-margin arm's second training seed: approved, granted; launch waits on relay storage

- Decision (maintainer, 2026-12-07): train `depth_margin_real` once more at seed 20260801 from the SAME untrained init
  (`init_record.json` sha256 `3086c0be…`, model `a16c81ad…`, artifact `f7bff85a…`; never the first seed's final), the
  full 9,701 steps under D's seed-20260801 recipe and data order, both eval-set-1 modes, compared with D's same seeds
  (D's seed-20260801 unit reused, verified, not retrained); descriptive, no third seed. Own kind
  `dms_train_real_s20260801`: per session $33.05, every attempt $33.05, reserve $1.00 ($34.05). No top-up, cap raise
  or closed remainder; nothing shortened to pass a check.
- Records: design `configs/stages/stage-1/depth_margin_selection/training_design_s20260801.json` (the first seed's
  design with only the seed, arm, plan, finals' placement and record, and the first-seed / control registrations
  replaced; generated, checked); plan `plans/training_plan_depth_margin_real_s20260801.json` (D's seed-20260801 unit
  with only the declared fields replaced; the first seed's plan re-derives unchanged); proposal
  `plans/proposal_dms_train_real_s20260801.json`; grant `approvals/dms_train_real_s20260801_grant.json` (binds the plan
  `e5d6ad47…` and the init record).
- Price (one session, `depth_merge.proposal.train_session` + one abandoned draw): expected $17.82; the launcher's own
  all-in bound at $1.11/h $33.0481 <= $33.05. Measured: this arm's first seed 848.2 min $15.6994; the end-residual arm
  945.0 min $17.4906.
- Ledger read live 2026-12-07T09:42:12Z: committed $1,275.6557, $34.3443 under the $1,310 cap, balance $84.63, no pod,
  no volume, every other grant closed: the $34.05 fits ($0.2943 to spare). The launcher's `budget`: fundable.
- Control: D's seed-20260801 unit VERIFIED (`results/control_depth_only_s20260801.json`): final `e4159f1f…` (DMR1's
  registration), its completion record by sha256, recipe and protocol equal, both modes complete and bound, generation
  files hashed. Its weights were retired 2026-12-01 (tombstone); the comparison reads evidence only.
- Storage (`storage/seed2_storage_plan.json`): the training needs 39.99 GiB on the relay (two overlapping save points
  + the 1 GiB margin). Live 09:19Z 38.766 GiB; 11 session bundles retired under the standing rule (0.678 GiB,
  `logs/maintenance/inventories/relay_bundle_tombstones_20261207.json`); live 09:43Z 39.438 GiB: 0.556 GiB short (about
  0.62 GiB with the session's own bundle). No existing decision covers more: STOPPED before any paid resource; the
  maintainer chooses (recommended: relocate the pure-gradient init, 3.73 GiB, to the dev box).
- Storage decided (maintainer, in session): option A, then 「或者纯梯度的直接删除」. The pure-gradient init's weights
  (`0e9f2b51…`, 3.73 GiB) were deleted from the relay behind tombstone `relay_20261207_dms_depth_margin_grad_init`
  (`logs/maintenance/decisions.md`); live 09:55Z 43.172 GiB: the need fits with 3.18 GiB to spare. Next: issue and
  launch the one session.

## 2026-12-08 — The real-margin second seed COMPLETE; dms_train_real_s20260801 closed

- Session `dms_train_real_s20260801_20261207_095731` COMPLETE in one attempt (US-MO-1, $1.09/h, 898.2 min, all-in
  $16.6257: GPU $16.3182 + disk $0.3074): 9,701 steps (5.23 s/step), final `c3e85848…` on the relay and handed off,
  both eval-set-1 modes complete and bound to it, all eight save points removed and verified absent; pod
  `liizkvb41qp3vu` deleted, the provider confirms it gone. Before it: 16 capacity refusals ($0) and one $0 refusal
  (the session commit's code bundle not yet on the relay; nothing created, the artifact unused, relaunched after
  staging it).
- Results (`results/comparisons_two_seeds.json`; descriptive; every unit read checked as its registered result),
  static fluid core thinking / non-thinking: R-D seed 20260726 +4.91 [+1.78, +8.04] / -0.53; seed 20260801 -0.35
  [-3.84, +3.12] / +1.75 [-1.89, +5.30]; two seeds pooled by group +2.28 [-0.09, +4.69] / +0.61 [-2.02, +3.25]; R
  seed-to-seed -4.04 [-7.17, -0.88] / +2.28. Final validation KD 0.4404 (first seed 0.4445). Report
  `docs/stages/stage-1/depth_margin_selection/REPORT_SEED2.md`.
- `dms_train_real_s20260801` CLOSED (2026-12-08T01:32:52Z, from `date -u`): spent $16.6257; $16.4243 of the ceiling
  and the $1.00 reserve void; the issuer refuses the kind (checked).
- Ledger read 2026-12-08T01:32:39Z: billed $1,290.8661; committed $1,292.1910 ($16.5353 above 09:42Z: the session
  less $0.0904 of five 2026-12-04 DMS training pods' tails that left the 72-hour posting window); $17.8090 under the
  $1,310 cap; balance $68.0712; no pod, no volume. No cap raise, top-up, purchase or closed remainder.
- Weights: the second seed's final (7.46 GiB) stays on the relay (`storage/finals_depth_margin_real_s20260801.json`);
  the untrained init stays on the relay; the first seed's final stays on the dev box. Relay 35.656 GiB headroom at
  01:33Z. Evidence on the dev box (150 MB).
- Revisit when: the maintainer reads REPORT_SEED2.md (no third seed, no winner rule).


## 2026-12-08 — Stage 1 depth initialization baseline: R, the real-margin layer selection (maintainer decision)

- Context: the real-margin arm (R, `depth_margin_real`) was trained at two seeds against D (SOB1's KL greedy
  selection). Thinking mode, 570-item static fluid core: seed 20260726 R − D +28/570 items (+4.91 pp [+1.78, +8.04]);
  seed 20260801 −2/570 (−0.35 [−3.84, +3.12]); both seeds pooled by independence group +2.28 [−0.09, +4.69]. The
  interval fixes the four trained checkpoints and reflects item-group resampling only. The first seed's advantage did
  not replicate in the second seed (`docs/stages/stage-1/depth_margin_selection/REPORT_SEED2.md`).
- Decision (maintainer brief 2026-12-08: 「我确认，采用真实响应偏好边际选层组 R（depth_margin_real）作为
  AlphaAvatar-distill 的 Stage 1 深度初始化基线。」): R is the Stage 1 depth initialization baseline. D stays a
  historical control; completed experiments keep the baselines they registered.
  - Method: per round, with the current student S as reference, bypass each candidate block l and score
    Δ_l = J(S) − J(S∖l) on R's frozen calibration data, preference pairs and weights; delete the block with the
    smallest signed Δ_l; re-score on the smaller student; 36 → 16. The core operators stay generic; the kept layers
    live in the experiment's init record.
  - Initialization: R's registered untrained init `a16c81ad…` (artifact `f7bff85a…`), reused directly for the same
    teacher and the same 36 → 16 setting.
  - Comparators: seed-matched (a new experiment at 20260726 against R's 20260726 unit, at 20260801 against R's
    20260801 unit), on the existing full eval-set-1 evidence.
- Registered at: `configs/stages/stage-1/depth_initialization_baseline.json` (`stage1.depth.real_margin_v1`),
  resolved and checked by `scripts/stages/stage-1/depth_margin_selection/baseline.py` (tests `tests/test_baseline.py`);
  AGENTS.md 4.3, "Depth initialization baseline" (`docs/agents/4-training-workflow.md`); REPORT_SEED2.md section 8;
  this entry. `configs/shared/baselines/selection.json` is not edited (other experiments bind it by sha256).
- Alternatives considered: keep D (the forward baseline's KL greedy DEPTH operator) as the default depth comparator;
  a third seed before deciding (not started).
- Expected upside: one fixed depth starting point and seed-matched comparators for the next depth experiments, with
  nothing re-selected, rebuilt, retrained or re-evaluated.
- Risks: in thinking mode the two seeds disagree in sign and the pooled interval includes 0, so the baseline is a
  maintainer decision, not a demonstrated superiority. The full-structure forward baseline (version 3) still names the
  KL greedy DEPTH operator; moving it would need the margin selection as a registered core operator (a separate
  decision).
- Revisit when: a later depth experiment's seed-matched comparison, or a change of teacher or depth target.
- Same brief: the per-item diagnostic (REPORT_SEED2.md section 3a, `results/item_diagnostic_thinking.json`), three
  report corrections (initialization identity by weight hash, two memory observation scopes, paired units' pair
  denominators) and the checkpoint cleanup (`logs/maintenance/decisions.md`, 2026-12-08).

## 2026-12-08 — v1.1-mix prepared ($0): Keep / Alpha / Delta per deletion run of R, chosen by J; selection quoted, nothing granted

- Context: maintainer brief 2026-12-08 (after the R baseline round): start Stage 1's v1.1-mix from R's untrained
  init; this round only the merge selection, stopping at review; recovery training (single seed 20260726) after it.
- Decision: registered `configs/stages/stage-1/depth_margin_selection/mix_design.json` before any measurement:
  - 10 segments from R's mapping (6 single, 3 double, 1 eight-layer run, the last SEPARATE);
  - Keep / Alpha (V1's M-act, statistics recomputed for R's 10 groups and 19 pairs) / Delta (unit coefficients);
  - the metric is R's J alone (no KL), one greedy pass in teacher order, ties Keep > Alpha > Delta;
  - tolerance 0, behind two reproducibility gates.
  New kind `dms_mix_select` (its own grant), `mix.py`, `mix_driver.py`, `tests/test_mix.py` (13 CPU tests on a tiny
  36-block Qwen3 at R's mapping); `--check-only` passes at $0.
- Quote (`plans/proposal_dms_mix_select.json`): expected $2.64; per session hard cap $5.36; all attempts $8.04;
  reserve $1.00. Ledger 2026-12-08T09:59Z: committed $1,292.191, $17.809 under the $1,310 cap, balance $68.07; the
  launcher's `budget` says fundable against the proposal. No grant, no issue, no pod.
- Alternatives considered: reusing V1's statistics file (refused: it is D's spans); KL as a co-metric (excluded by
  the brief).
- Risks: CUDA numerics, the 4B teacher's memory and relay transfer are only shown on the pod; the gates stop the
  session before a decision on a non-reproducible J. The later training (~$16-17) does not fit the remaining cap
  after this selection.
- Revisit when: the maintainer grants (or not) `dms_mix_select`. Report `docs/stages/stage-1/depth_margin_selection/V1_1_MIX.md`.

## 2026-12-08 — v1.1-mix: selection approved; consistency gates registered before formal scoring; dms_mix_select granted

- Context: the maintainer reviewed `33c4571c` and approved v1.1-mix's design and this round's L40S selection, after
  $0 repairs: the driver only RECORDED the differences between independent executions of the same student (J(R) by
  bypass against the standalone R init; the final standalone J against the last accepted candidate and J(R) + the
  increments) and would have uploaded whatever they were.
- Decision (maintainer): repair, then grant, issue, run and close out without stopping at preparation again.
  - `mix_design.json :: consistency`, registered before any formal measurement and kept out of the choice
    (selection tolerance 0 and Keep > Alpha > Delta unchanged):
    - every formal reading finite (J, P, Q, A) with |J - (P - Q)| <= 1e-12 x A, else STOPPED_INVALID_READING
      before it is used (a non-finite candidate is never a winner; `mix.decide` refuses one too);
    - one student across executions within 5e-5 in J; over it before the statistics, STOPPED_CROSS_EXECUTION;
      over it at the final, REFUSED_CROSS_EXECUTION with nothing uploaded. Basis: expected 0 (same modules, shapes
      and kernels, batch 1 unpadded; 19 of 19 same-execution re-measurements in R's search bit-identical); a single
      block moves J by >= 5.10e-4 over R's 530 measured deletions; bypass vs standalone never measured on a GPU.
  - `completion_problems` derives every verdict again from the recorded numbers and the registered bounds.
  - Grant `dms_mix_select`: one NVIDIA L40S; per session $5.36; all attempts $8.04; teardown reserve $1.00; the
    project cap stays $1,310; no top-up, no cap raise, no closed grant's remainder.
- Alternatives considered: a candidate-level exclusion of an invalid reading (refused: a rule the registration did
  not have; a stop keeps the choice rule as registered and the decided segments resume).
- Risks: the cross-execution bound is not GPU-measured for bypass vs standalone; a stop there costs at most the
  session and keeps every reading. Recovery training is NOT authorized and does not fit the cap left.
- Revisit when: the selection completes or stops. Report `docs/stages/stage-1/depth_margin_selection/V1_1_MIX.md`.

## 2026-12-08 — v1.1-mix selection COMPLETE: segment 2 Alpha, the other nine Keep; 16 layers; dms_mix_select closed ($1.9797)

- Context: the selection granted above (`dms_mix_select`, $5.36 / $8.04 / $1.00).
- Outcome (`logs/stages/stage-1/depth_margin_selection/results/mix_selection.json`, report `V1_1_MIX.md` section 0):
  - only segment 2 (teacher layer 9 removed, 1-based) merged: Alpha of teacher blocks 8-9 at block 8's place;
    every other segment Keep, the 26-33 run included (no 17th layer; 16 layers, 2,003,851,776 parameters, as R);
  - J(R) 0.094274 -> J(v1.1-mix) 0.108245 (+0.013971; P -0.5810, Q -0.5949): a selection-set result on the 558
    frozen pairs, not eval-set-1 and not after recovery;
  - every gate passed: J(R) twice bit for bit; the standalone R init, DMS's recorded J(R) and both final comparisons
    at |dJ| = 0.0 (bound 5e-5); every J_Keep re-read equal to the previous choice; every reading valid;
  - the new init `c9912f82...` (model.safetensors `71a5930d...`) on the relay, verified on the pod and handed off,
    re-checked from the dev box; its record `logs/stages/stage-1/depth_margin_selection/inits/depth_margin_mix/init_record.json`;
    inventory KEEP pending the training decision.
- Attempts: `dms_mix_select_20261208_202744` RUN_FAILED at the base gate ($0.1635; wrong tensor names; repaired at
  7a1db417); `dms_mix_select_20261208_204404` COMPLETE by the study completion, its runner terminal RUN_FAILED for
  the driver's missing ALL_DONE marker ($1.8162; repaired; diagnosis in its closeout). Grant CLOSED 22:34:59Z,
  remainder void. Live 22:34Z: committed $1,294.1080, $15.8920 under the $1,310 cap, balance $66.11, no pod or volume.
- Revisit when: the maintainer reviews the selection and decides on the single-seed recovery (needs its own grant and
  more than the $15.89 the cap leaves).

## 2026-12-09 — v1.1-mix single-seed recovery approved and granted (`dms_train_mix`); project cap $1,310 -> $1,350

- Context: the maintainer reviewed the selection (e5c58547) and approved, in one brief, v1.1-mix's single-seed
  recovery, its formal evaluation, the comparison with R and the closeout, without stopping at READY_FOR_REVIEW.
- Decision (maintainer):
  - from v1.1-mix's saved, verified untrained init (`depth_margin_mix`, model.safetensors `71a5930d...`, artifact
    `c9912f82...`, 16 layers, 2,003,851,776 parameters); no re-selection, no recomputed Alpha statistics, no rebuild,
    never R's trained final;
  - seed 20260726, the full 9,701 steps, every recipe field R's seed-20260726 unit's (teacher, data and its order,
    sequential packing with truncation, standard causal attention, batch, loss, KD, optimizer, schedule, frozen
    scope, validation cadence); the preference pairs stay in Stage 1, no margin loss;
  - one NVIDIA L40S, any datacenter with stock, no A100 without a measured out-of-memory error and a new approval;
  - eval-set-1 in both modes after training; R's seed-20260726 training and evaluation reused as the same-seed control
    (verified, never retrained or re-evaluated);
  - grant `dms_train_mix`: per session $33.05; every attempt together $44.62 (a ceiling, not a target: about
    $16-18 expected); closeout reserve $1.00; project cap $1,310 -> $1,350; no top-up, no further raise, no closed
    grant's remainder; nothing shortened, no evaluation dropped, the checkpoint recovery kept;
  - keep v1.1-mix's init and this final; R's init and both finals are baseline anchors; one seed only, no automatic
    second seed, no automatic baseline replacement.
- $0 preparation (this commit): arm `depth_margin_mix` on DMR1's chain (`depth_merge.common.ARMS`), its generated
  training design `training_design_mix.json` (R's design with only the arm, the seed's decision, the finals' placement,
  the comparator and the analysis replaced), its plan `plans/training_plan_depth_margin_mix.json`; the plan against
  R's unit differs ONLY in `lineage.initialization` (weights and provenance record), `run_name`, `student_path`,
  `out_dir`, the unit/arm names and the initialization block (`results/mix_training_preflight.json`, PASSED, R's
  control VERIFIED); the lineage gate reads v1.1-mix's init record (`initialization_provenance.INIT_RECORD_SCHEMAS`).
- Pricing (live read): expected $17.82 (one session plus one abandoned draw); the launcher's all-in bound $33.0481 at
  $1.11/h within the $33.05 cap; at the new cap $55.95 left for $44.62 + $1.00; balance $66.11.
- Risks: one training seed per arm, so training randomness is not measured (R's own two seeds differed by -4.04 pp in
  thinking mode); a draw on a slow host costs more but stays inside the cap.
- Revisit when: the session completes or stops. Report `docs/stages/stage-1/depth_margin_selection/V1_1_MIX.md`.


## 2026-12-10 — v1.1-mix's single-seed recovery COMPLETE; dms_train_mix closed

- Session `dms_train_mix_20261209_093937` COMPLETE in one attempt (US-MO-1, $1.09/h, 866.45 min, all-in $16.0372:
  GPU $15.7406 + disk $0.2965): 9,701 steps (5.04 s/step; peak allocated 39.234 GiB, at least 3.40 GiB free), final
  `e43e1229...` on the relay, verified and handed off, all eight save points removed and verified absent; both
  eval-set-1 modes complete and bound to the final; pod `xn3owpbt1uocyj` deleted, the provider confirms it gone.
- Results (`results/mix_training_comparison.json`; descriptive; both units read as their registered results; R's
  seed-20260726 unit reused, never retrained or re-evaluated), 570-item static fluid core:
  - thinking: R 120 (21.05%), v1.1-mix 112 (19.65%), v1.1-mix - R -1.40 pp [-4.56, +1.78]; 46 items R right /
    v1.1-mix wrong, 38 the reverse;
  - non-thinking: both 97 (17.02%), 0.00 [-2.82, +2.83]; 33 / 33;
  - final validation CE / KD: R 0.5816 / 0.4445, v1.1-mix 0.5866 / 0.4482 (step 0: +0.54 / +0.54);
  - selection-set J (frozen, unchanged): 0.094274 -> 0.108245.
  - Answer to the maintainer's question: no improvement at this seed; the difference is inside R's own seed-to-seed
    spread (-4.04 [-7.17, -0.88] / +2.28 [-0.70, +5.36]).
- `dms_train_mix` CLOSED (2026-12-10T00:12:19Z, from `date -u`): spent $16.0372; $28.5828 of the ceiling and the $1.00
  reserve void; the issuer refuses the kind (checked with a dry-run issue).
- Ledger read 2026-12-10T00:12:05Z: billed $1,308.9028; committed $1,310.0715; $39.9285 under the $1,350 cap; balance
  $50.0692; no pod, no volume. No top-up, no further cap raise, no closed remainder used.
- Weights: v1.1-mix's init (3.73 GiB) and final (7.46 GiB) stay on the relay (`storage/finals_depth_margin_mix.json`);
  R's init and both finals untouched. Relay 40.86 GiB used, 46.66 GiB headroom at 00:14Z. Checkpoint registry
  regenerated. Evidence: 888 KB in the run, 147 MB on the dev box.
- Repair: the manual closeout without `--kind` again recorded the run as `dms_generate` (second time after
  2026-12-04); rerun with the kind, COMPLETE, nothing wrong committed. Fixed in `depth_merge.session`: `closeout`
  takes the kind and arm from the run's authorization and refuses a command line that disagrees.
- Not done (per the brief): no second seed, no baseline replacement. Revisit when: the maintainer reads
  `docs/stages/stage-1/depth_margin_selection/V1_1_MIX.md` sections 4-6.

## 2026-12-11 — Maintainer: v1.1-mix accepted as measured, R stays the baseline; the margin-retention diagnostic granted (dms_margin_diag)

- Decision (maintainer brief 2026-12-11, UTC 2026-12-10T18Z): v1.1-mix's formal seed-20260726 training and
  evaluation results are accepted; R (`depth_margin_real`, `stage1.depth.real_margin_v1`) stays the Stage 1 depth
  initialization baseline; no second v1.1-mix seed. Stage 1 depth initialization research stays OPEN: V3 (auxiliary
  losses on top of the earlier recurrent-computation mechanism) is to be discussed after this round; nothing of V3 is
  designed, frozen, implemented or run now.
- Granted: `dms_margin_diag`, a post-hoc diagnostic of margin retention through recovery: J, P, Q and the preference
  coverage A_pref of R seeds 20260726 / 20260801 and v1.1-mix seed 20260726 on the frozen 558 pairs, with the
  selection's own scorer, materialization, weights and protocol (`configs/.../margin_diag_design.json`). One L40S;
  per session $3.00; every attempt together $5.00; $1.00 closeout reserve; project cap stays $1,350; no top-up, no
  raise, no closed remainder; nothing cut, skipped or shortened to fit. The inits' P/Q/J are reported from their
  verified selection records; the session also re-reads both inits as the reproduction gate (each within the
  registered 5e-5 of its record before any final is read) and for the per-pair values the flips need.
- Priced at $0 against the live ledger (2026-12-10T18:24Z: $39.9923 under the cap, balance $50.07): expected $1.08
  (driver 17.9 min); bound 88.2 driver minutes, all-in $2.73 at $1.11/h; capacity and reserve $6.00 fit.
- Session input: R seed 20260726's final lives only on the dev box (storage option A), so a TRANSFER copy was put at
  `transfer/stage1_depth_margin_selection/margin_diag/...` (2026-12-10T18:19:46Z, verified by re-download;
  `storage/margin_diag_transfer.json`); the tombstoned durable path is untouched; the copy is removed after closeout.
- After the diagnostic: v1.1-mix's closeout; its weights may be retired under AGENTS.md 2.5 if no use remains and every
  result, generation, diagnostic and provenance is saved and re-checked. Never touched: R's init and both finals, and
  any protected artifact the V3 recurrence work may need.

## 2026-12-14 (UTC) — Endpoint-preserving selection prepared at $0 (kind dms_select_fl, not granted)

- Brief (maintainer 2026-12-14): R-FL (R's real-margin search, the first and the last teacher block never candidates)
  and U-FL-16 (no search: the endpoints and the first block of each of 14 near-equal interior groups) as the inits of
  two V3 recoveries (depth_recurrence).
- Prepared: arms `depth_margin_real_fl` and `depth_uniform_fl`, kind `dms_select_fl` (`fl_driver.py`, one L40S);
  `fl_design.json`; R's rounds 1-13 (364 of 490 evaluations) imported into R-FL's own journal identity
  (`inherit.py`, `fl/inherited_rounds_real_fl.json`: journal `bc903af8...`, code at f012e176, fork at round 13 -> T11);
  the pod refuses the import unless its execution, data and teacher are R's and the fork round's choice re-scores bit
  for bit; proposal `plans/proposal_dms_select_fl.json`: cap $2.96, expected $1.37 (a full protected re-search, if the
  import is refused: $9.07 / $5.18).
- Not done: any grant or paid resource; R's records, init and finals untouched.
- Revisit when: the maintainer decides Phase A.

## 2026-12-14 (UTC) — Maintainer: project cap $1,350 -> $1,415; Phase A (dms_select_fl) granted after the P1-A fixes

- Decision (maintainer brief received 2026-12-14T16Z, 「V3-MSE-FL 独立审核结论、工程修复与阶段 A 执行授权」, review base
  `7ce0b420`): the science design passed review; the project cumulative cap rises from $1,350 to $1,415 (+$65: both
  phases' hard caps with a $1.00 reserve each, $76.3268, less what the cap left); 「此次预算调整不自动授予其他实验的执行
  权限」. The maintainer topped the provider balance up by $55.
- Phase A granted on condition of the P1-A1/A2/A3 fixes, their regression tests and the pre-launch checks: kind
  `dms_select_fl`, one NVIDIA L40S at most $1.11/h, any datacenter, 150 GB container disk, no network volume; expected
  $1.37; single session hard cap $2.9601; every attempt together $2.9601; closeout reserve $1.00
  (`budget/approvals/dms_select_fl_grant.json`, `project_cumulative_cap_usd` 1415, `project_cap_before_usd` 1350: the
  owner of the cap, `derive_budget.latest_project_cap`). The full protected re-search ($9.0655) is NOT granted: if the
  import is refused or the fork round does not re-score bit for bit, the valid products are secured and reported.
- Ledger before the grant (2026-12-14T16:19:48Z, read-only, `depth_recurrence/results/ledger_2026-12-14T1619Z.json`):
  billed $1,337.6911, committed $1,337.6955, balance $77.3085 (the top-up arrived: $22.3085 -> $77.3085), no pod, no
  volume; relay 37.44 GiB used, 50.08 GiB headroom. After the grant: $77.3045 under the $1,415 cap.
- Fixed before the launch (`d37e1771`): `init_check.py` (the expected tensors derived from the teacher, compared both
  ways; bytes; block sources by content; endpoints; counted parameters; reload; forward under the frozen rule
  `bitwise_v1`); `fl_driver.secure_init` checks before any upload, handoff or COMPLETE and stops the session before the
  search if U-FL-16 is not COMPLETE; a takeover reuses only a check bound to its artifact. R's scoring path is
  unchanged (`inherit.problems` empty: the import record and its code equivalence stand).
- Not granted: Phase B formal training, the full re-search, any GPU canary, extra storage, deletion or migration of
  model assets.

## 2026-12-14 (UTC) — dms_select_fl COMPLETE ($1.1693); the kind CLOSED

- Session `dms_select_fl_20261214_163419` (one L40S at $1.09/h, created 16:36:26Z, deleted 17:39:35Z, 63.17 min
  billed; all-in $1.1693 of the $2.9601 cap; expected $1.37). Closeout COMPLETE (`completion_problems` empty: both
  inits COMPLETE, each carrying a passed check whose binding was re-derived from its record); teardown gate passed;
  the provider confirms the pod gone.
- U-FL-16 (`depth_uniform_fl`): kept 0,1,3,6,8,11,13,16,18,20,23,25,28,30,33,35 (the registered table); weights
  `22dffb40...`; checked 16:42:35Z (18 s) before any upload; relay `durable/stage1_depth_margin_selection/
  depth_uniform_fl/init/0e56ba04a21d7a50`, verified by a fresh download, handed off.
- R-FL (`depth_margin_real_fl`): R's rounds 1-13 imported (364 evaluations), the fork round's choice T11 re-scored on
  the pod bit for bit (0.007958317386919107, |d| 0), rounds 14-20 searched (126 evaluations, 51.4 min); deleted in
  rounds 14-20: T23, T20, T9, T29, T24, T7, T22; kept 0,2,3,5,6,10,13,14,15,16,17,19,25,33,34,35 (J 0.0395; R's
  final J 0.0943); weights `e5f9947a...`; relay `.../depth_margin_real_fl/init/f3775e4a4c4d8e18`, verified and
  handed off.
- Both inits: 178 tensors expected = in file = byte-equal; every block's source found by content equals the kept
  list; T0 and T35 verbatim; 2,003,851,776 parameters counted = expected = formula; config = R's 16-block config;
  clean reload by `Qwen3ForCausalLM` with every loaded parameter the teacher's bytes; logits bitwise equal to the
  teacher's with the other blocks bypassed on the frozen 8,192-token probe (rule `bitwise_v1`, max |d| 0.0).
- Records adopted: `inits/depth_uniform_fl/{init_record,checks}.json`, `inits/depth_margin_real_fl/{...}` (byte
  copies of the run's evidence). The full Phase A report: `docs/stages/stage-1/depth_recurrence/V3_MSE_FL_PHASE_A.md`.
- `dms_select_fl` CLOSED (`budget/approvals/dms_select_fl_grant.json :: kinds.dms_select_fl.closed`): the $1.7908
  the ceiling left and the $1.00 reserve fund nothing.
- Ledger after (2026-12-14T17:41:13Z, live): $76.1352 under the $1,415 cap, balance $76.1886, no pod, no volume;
  relay headroom 42.55 GiB.
