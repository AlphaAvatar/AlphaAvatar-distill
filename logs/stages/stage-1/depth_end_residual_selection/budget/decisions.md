# depth_end_residual_selection — budget decisions

Stage 1 experiment adding one more depth-selection metric to the same 36 -> 16 comparison: the absolute change of the
end-of-stack representation (before the final norm) when a block of the current student is actually bypassed. Records
here follow AGENTS.md 3.2 (budget records live with the experiment).

## 2026-12-06 — Preparation at $0; proposal for review; funding and storage gaps stated

- Context: the maintainer's brief of 2026-12-06 asked for the design, the implementation and the execution chain only,
  stopping at READY_FOR_REVIEW: no grant, no paid resource, no formal selection, initialization, training or
  evaluation, no cap raise, top-up, storage purchase or closed grant's remainder; read-only checks of the live ledger,
  balance, open grants and storage.
- Ledger read live at 2026-12-06T11:03:40Z, the same figures as a first read at 10:49:23Z (`plans/funding_ledger.json`,
  written by `proposal.py --write`; no pod expected):
  - provider billed $1,254.3909; committed $1,254.6397;
  - project cap $1,310.00; remaining $55.3603;
  - provider balance $105.6086; spend $0/h; no pod, no volume;
  - every grant closed (25 grant rows, 42 legacy grants finished, none unresolved): open grants hold $0.
- Proposal (`plans/proposal_formal.json`, `plans/proposal_ders_select.json`, `plans/proposal_ders_train.json`):
  - `ders_select` (the end-residual search 36 -> 16 and its init): expected $5.18 (one session $4.07 plus one abandoned
    draw $1.11), per-session hard cap $7.99 (352.6 driver min bound), every attempt $11.99 (x1.5), closeout reserve
    $1.00. The search is priced from what it computes: 7,620 block forwards per packed sequence over its 20 rounds
    (7.3x the local window search), 172.4 min expected;
  - `ders_train` (one seed, D's recipe, 9,701 steps, both modes evaluated): expected $16.71, per-session hard cap
    $33.05, every attempt $44.62 (x1.35), closeout reserve $1.00;
  - expected spending $21.89; authorized capacity $56.61 plus $2.00 reserves = $58.61.
  - The launch specs price, as the runner does at $1.11/h all-in, at $7.9794 (`ders_select`) and $33.0481
    (`ders_train`), inside the caps.
- Funding against what the cap leaves now: free $55.3603.
  - Both grants at once: gap **$3.25** ($58.61 against $55.36).
  - In sequence (issue `ders_select`, close it with its remainder void, re-read the ledger, then issue `ders_train`):
    the training grant ($45.62 with its reserve) fits if the selection bills at most $9.74. Its expected $5.18 and one
    session at its $7.99 hard cap both do; a second selection attempt past $9.74 would not.
- Storage (`plans/storage_plan.json`; relay read live 2026-12-06T10:48:26Z, nothing stored: headroom 33.656 GiB, used
  53.866 GiB; dev box 3.48 GiB free):
  - the selection fits (the init 3.79 GiB and the 1 GiB margin);
  - the training's peak (the init, two overlapping save points and the bundles, 42.85 GiB, plus the 1 GiB margin) is
    **10.19 GiB short**; after the training the arm keeps 11.32 GiB on the relay (init, final, archive);
  - closing the gap needs a decision about objects that are each the only copy (depth_residual_selection's final and
    init, depth_margin_selection's inits; 11.2 GiB in any of the listed combinations) or a purchase; relocating them
    to the dev box is not executable now (2.84 GiB left after the evidence, 11.86 GiB short of the 3.5 GiB margin).
- Decision: nothing is issued, bought, deleted or moved. No closed grant's remainder is reused; the project cap is not
  raised.
- Revisit when: the maintainer reviews `docs/stages/stage-1/depth_end_residual_selection/REVIEW.md`.

## 2026-12-06 — Storage update after the dev-box cleanup (same day, later)

- The maintainer retired six dev-box weight files (37.44 GiB; `logs/maintenance/decisions.md`, 2026-12-06; tombstones
  `devbox_20261206_*`), after the unprotected room was cleared (0.73 GiB). The dev box now has 41.62 GiB free.
- `plans/storage_plan.json` regenerated: after this arm's evidence the dev box keeps 40.97 GiB, so relocating any of
  R1-R3 (11.2 GiB) from the relay to the dev box is now executable and leaves 29.77 GiB, above the 3.5 GiB margin.
  The relay figures are unchanged (live read 10:48:26Z): the training peak is still 10.19 GiB short until one of
  R1-R5 is decided.
- Decision: nothing moved on the relay; the choice among R1-R5 stays with the maintainer.

## 2026-12-06 — Approved; review repairs done at $0; grants in sequence

- The maintainer approved the design (review of 4f920a75), the budget as proposed (`ders_select` $7.99 / $11.99 /
  $1.00, `ders_train` $33.05 / $44.62 / $1.00), the init and final on the relay, and the formal execution after the
  review repairs, granted IN SEQUENCE: `ders_select` first; after its selection, init handoff and closeout its grant is
  closed and its remainder void; the live ledger is re-read and the cap and resource checks must hold before
  `ders_train` is issued. No cap raise, top-up, storage purchase, closed remainder or protected-object handling.
- Repairs (tests in `tests/test_ders.py`): every condition read by the analysis is its registered result (final,
  both modes, binding, committed evidence byte-identical to the files read, generation files re-hashed); reuse needs
  complete evidence and a record whose every file is the reused condition's own, the init match and protocol checked
  again; one reuse decision (`reuse.decision`) for the plan derivation and every session entry; a diagnostic that
  cannot be computed is null with its reason; the dev box's evidence peak (1.5 GiB for the training, the launch gate's
  bound) is kept apart from what stays.
- Ledger re-read 2026-12-06T11:59:25Z (proposals regenerated against the approved design): committed $1,254.6397,
  remaining $55.3603, balance $105.6086, no pod, every grant closed. `ders_select` alone ($12.99 with its reserve)
  fits; `ders_train` ($45.62) fits after it if the selection bills at most $9.74.

## 2026-12-06 — ders_select COMPLETE and closed; the relay room for the training

- Selection `ders_select_20261206_120129` COMPLETE in one attempt (US-TX-4, $1.09/h, 192.5 min, all-in $3.5639 of the
  $7.99 cap): bf16 preflight bitwise in all its checks; 20 rounds, 173.8 min of search; kept 0, 1, 4-7, 17-19, 22, 24,
  27, 31, 33-35; init `51fe0f17…` on the relay, handed off; not a reuse (the decision: tensor-identical to no
  condition); the training plan derived. Pod deleted, the provider confirms it gone, the account holds nothing.
- `ders_select` CLOSED (2026-12-06T15:30:00Z as first recorded; corrected 2026-12-07 to 15:16:39Z, see the entry of that date): spent $3.5639; $8.4261 of the ceiling and the $1.00 reserve void.
- Ledger re-read live: billed $1,256.8651, committed $1,258.1974, $51.8026 under the cap: `ders_train`'s $44.62 ceiling
  and $1.00 reserve fit.
- Relay: the training's peak was 10.19 GiB short. The maintainer then allowed deleting historical checkpoints that have
  their results ("可以删除有结果的历史checkpoint"); the two DMR1 finals (v1-new `2ffba057…`, V2-M `2cfa7bed…`, 16.43
  GiB) are retired after the pod is gone (`logs/maintenance/decisions.md`, 2026-12-06), then the relay is re-read live
  before `ders_train` is issued.

## 2026-12-07 — COMPLETE; ders_train closed

- Training `ders_train_20261206_151957` COMPLETE in one attempt (US-MO-1, $1.09/h, 945.0 min, all-in $17.4906 of the
  $33.05 cap): 9,701 steps, final `2c207a3a…` on the relay and handed off, both eval-set-1 modes complete and bound to
  it, all eight save points removed and verified absent; pod deleted, the provider confirms it gone.
- Comparisons (`results/comparisons_seed20260726.json`; one seed, descriptive; every condition read checked as its
  registered result), static fluid core thinking / non-thinking: end residual 15.44% / 14.56%; F-D -0.70 [-3.55, +2.11]
  / -2.98 [-5.84, -0.18]; F-G +2.63 / +1.93; F-R -5.61 [-8.54, -2.67] / -2.46; F-E -1.40 / -2.46. Report:
  `docs/stages/stage-1/depth_end_residual_selection/REPORT.md`.
- `ders_train` CLOSED (2026-12-07T07:20:00Z): spent $17.4906; $27.1294 of the ceiling and the $1.00 reserve void.
  Experiment total $21.0545 (expected $21.89; authorized capacity with reserves $58.61).
- Ledger read 2026-12-07T07:13:37Z: billed $1,274.2943; committed $1,275.6558; $34.3442 under the $1,310 cap; balance
  $84.6348; no pod, no volume. No cap raise, top-up, storage purchase or closed remainder.
- Weights: the init (3.73 GiB) and the final (7.46 GiB) stay on the relay (approved); relay 38.77 GiB headroom at
  07:14Z. Evidence on the dev box (`~/aad-artifacts/stage1_depth_end_residual_selection/`, 192 MB).
- Revisit when: the maintainer chooses the second-seed method (REPORT.md section 7).

## 2026-12-07 — Review corrections ($0)

- Closure time: `ders_select` was recorded CLOSED at 15:30:00Z, a typed value. The closure was committed in `f32a693d`
  at 2026-12-06T15:16:39Z, before `ders_train`'s grant (`9d399a99`, 15:19:07Z), its issue (granted_utc 15:20:02Z) and
  its session (`ders_train_20261206_151957`, created 15:19:57Z), so the approved sequence held. The grant now records
  15:16:39Z with the first value and the reason under `closed.utc_correction`; spend, remainder and void unchanged.
- Ledger differences: committed rose $3.5577 after `ders_select` (session $3.5639) and $17.4584 after `ders_train`
  (session $17.4906). The $0.0062 and $0.0322 are not this experiment's: between the reads, four earlier pods passed
  the 72-hour posting window and their never-posted tails stopped counting (`shared.project_position`): `dms_generate`
  `zg6shhssg18t78` $0.0032 and `v46hdtki3cyvcq` $0.0030; `dms_resample` `4cqw5uqee1bytu` $0.0038 and `dms_select`
  `mogrbv30kka61r` $0.0285. Reproduced by evaluating the rule at the three read times on the provider snapshot of
  2026-12-07T09:21:31Z. This experiment's own tails ($0.0164 and $0.0643 unposted then) leave committed the same way
  when their windows close (2026-12-09T15:15Z, 2026-12-10T07:10Z) unless the provider posts them.
- Report wording (`docs/stages/stage-1/depth_end_residual_selection/REPORT.md`): termination subsets and denominators
  (the static fluid core's 570 turns per mode; `eval_behavior_v0`'s 65-prompt formal core), the intervals'
  multiplicity (8 descriptive intervals, uncorrected), and the speed difference stated as coinciding with different
  hosts, not attributed to the datacenter.
- Reuse entry (`reuse.search_source`, `reuse.decision`): a candidate init must be this experiment's own record and
  bind its search source (selection run, committed journal by sha256, search identity, removal order, the run's copy of
  the record, the run COMPLETE) before any tensor comparison; otherwise refused, neither reused nor trained.

