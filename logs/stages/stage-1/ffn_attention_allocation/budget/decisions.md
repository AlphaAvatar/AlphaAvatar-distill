# ffn_attention_allocation — budget decisions

Stage 1 experiment on the FFN / attention capacity allocation near SOB1's ~2x FFN + attention arm: FFN 3,200 with 24
query heads and FFN 4,480 with 8 query heads (8 KV heads, 36 blocks, hidden 2,560), built from the original teacher
with SOB1's operators and recovered with SOB1's recipe, both new arms trained at once on one pod with two L40S.
Records here follow AGENTS.md 3.2 (budget records live with the experiment).

## 2026-12-23 (UTC) — Preparation at $0, READY_FOR_REVIEW; proposals, funding and storage gaps stated

- Context: the maintainer's brief of 2026-12-23 asked for the implementation, validation, plans, quote, storage plan
  and proposals, stopping at READY_FOR_REVIEW. It authorizes $0 preparation only: no paid resource, GPU build or
  check, training or evaluation; no artifact issued; the project cap unchanged.
- Decision (this preparation's, for review):
  - Structures: the brief's three counts reproduce from the real implementation (2,028,862,976 / 2,017,066,496 /
    2,005,270,016); each side differs from the central arm by 11,796,480 (+/-0.585%), reported as near the same
    scale, never strictly parameter-matched.
  - Attention: the 24- and 8-head selections are taken from the packed search journal's recorded full score table on
    the teacher (state 87ee6206), every input identity checked and the 16-head selection reproduced; the build
    re-measures the table on the pod and stops unless the 24 / 16 / 8 selections are identical.
  - FFN: no full score table exists under the FFN profile, so the build runs one teacher statistics pass on an L40S
    (gates: 3,072 = the journal's state, 3,840 = SOB1's child) and keeps the scores for later reuse.
  - Two kinds on DMR1's session mechanism: `faa_build` (one L40S, 100 GB) and `faa_train` (a pair kind: one pod, two
    L40S, one independent single-GPU trainer per arm, released together; 200 GB). A single-arm attempt is failure
    recovery only, from that arm's own save points.
  - Plans: expected plans (`plans/expected/`, initialization identity null); the formal plans are derived from the
    adopted init records after the build and must differ from the expected ones in that identity alone.
  - The central comparator (SOB1 `ffn_attention-s20260726`) is reused: both sets complete on their files, bound to the
    final `589acf28...` and to the protocol hashes the new arms will bind; its weights' bytes were retired 2026-12-06
    (tombstone), which the comparison does not need.
- Live readings (read-only, 2026-12-23T09:29Z): provider billed $1,503.7963, committed $1,503.8004, project cap
  $1,515.00, remaining $11.1996, balance $11.2033, no pod, no volume; relay used 40.63 GiB, headroom 46.89 GiB; dev box
  17.0 GiB free; L40S listed at $1.09/h, stock Low.
- Proposals (`plans/proposal_faa_build.json`, `plans/proposal_faa_train.json`; nothing granted):
  - `faa_build`: expected $0.88, cap $1.9078 (driver 46.3 min);
  - `faa_train`: expected $43.03 (1,148.7 billed pod minutes until the slower arm ends; the faster arm's GPU idles
    about 162 min, priced), cap $54.7861 per session and cumulative (driver 1,342.3 min, unit deadline 19.09 h);
    one-arm attempt caps $26.93 / $23.42;
  - need $57.6939 (both caps + one $1.00 reserve) against $11.20 left under the cap and $11.20 of balance: short
    $46.49 on each; proposed (rounded up to $5) a $50 cap raise to $1,565 and a $50 top-up. The build alone is
    fundable now.
- Storage: the pair's relay peak needs 60.07 GiB against 39.37 GiB after the build (short 20.70 GiB). The dev box
  cannot take the four FL-family relay objects (22.40 GiB). Feasible combinations need a maintainer decision on kept
  weights (B: relocate the four and retire U-FL-Merge's init and final on the dev box; C: retire FL-Next's two finals
  and relocate the two FL inits) or a storage purchase (D). Nothing was moved, retired or bought.
- Alternatives considered:
  - deriving the 24- and 8-head lists from the 16-head list, or the FFN sizes from the kept 3,072 / 3,840 lists
    (refused: a kept list is not a ranking);
  - reusing TPI1's FFN sums (refused: another calibration profile);
  - building the inits inside the pair session (refused: the plans bind the init's identity before a session is
    issued);
  - training the two arms one after the other or with DDP (refused by the brief).
- Expected upside: a decision-ready round in which only the review, the funding and the storage choice stand
  between the brief and a launch.
- Risks:
  - the 24-head arm's conservative memory estimate exceeds the L40S (expected margin 1.33 GiB; the central arm's
    least free 0.99 GiB);
  - two near-ties in the attention selections (0.28% / 0.05% relative), guarded by the build's re-measurement gate;
  - two L40S on one machine at Low stock.
- Revisit when: the maintainer reviews this preparation (`docs/stages/stage-1/ffn_attention_allocation/REVIEW.md`).

## 2026-12-23 (UTC) — Storage closed out and four $0 engineering repairs; READY_FOR_REVIEW again

- Context: the maintainer's brief of 2026-12-23 (second, after the first review): the science stays; finish the
  storage closeout and four $0 repairs, then submit for review. 「暂不授权 faa_build、GPU 检查或正式训练。」「不合并 main，
  不签发或运行付费会话，不调整项目上限。」
- Storage (decision and outcome: `logs/maintenance/decisions.md` 2026-12-23): seven finished depth-branch objects
  retired (relay 20,038,577,728 B, dev box 28,054,028,288 B of allocated blocks), seven session bundles retired
  (508,920,023 B of relay), and -- the relay still 1.578 GiB short at the pair's peak -- the U-FL baseline's untrained
  init relocated to the dev box (4,007,724,076 B off the relay). Live 11:13Z: relay used 17.766 GiB, headroom 69.750
  GiB; after the build 62.228 GiB against the pair's 60.07 GiB (slack 2.157 GiB); dev box 52.45 GiB free, 50.45 after
  this round's writes. No storage bought, no volume.
- Repairs (no science change; the expected plans re-derived, the unit configs and their hashes unchanged):
  - the FFN score export runs on the operator's own device path (`stats_to` to the teacher's device) and the saved
    table must reproduce every kept set, else the build stops (`build_driver.verify_ffn_scores`);
  - GPU objects released and the room read before the vLLM smoke check; the smoke check is its own record bound to
    the weights, its verdict re-derived from what was measured; a failed check is rerun on the persisted products by
    the next attempt, never rebuilt and never passed by a flag;
  - a partial build is taken over (directory or archive), an arm built earlier keeps its run id, adoption checks the
    takeover against the earlier attempt's own secured record and writes every arm or none;
  - `--max-price` is the pod's price: $1.11/h for the build and a one-arm attempt, $2.22/h for the pair.
- Execution setting registered (both arms alike, the trainer processes only):
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (`configs/stages/stage-1/ffn_attention_allocation/execution.json`;
  not in a unit's config or hash; not claimed bitwise-equal or a memory guarantee; the vLLM processes keep their own).
- Resume costs corrected: an attempt is issued only when its CAP fits what the kind's ceiling leaves after every
  earlier attempt's ACTUAL spend, the project cap's remainder and the balance less the reserve. From step 4,416 a
  one-arm attempt needs $16.62 (24 heads) / $14.70 (8 heads) and from step 8,832 $6.30 / $5.99, the 150 GB disk
  included; if the pair spends its expected $43.03 the ceiling leaves $11.75 (only the later resumes fit), if it
  spends its cap nothing is left.
- Unchanged: the proposals' caps ($1.9078 build, $54.7861 pair), the funding gap ($57.69 needed vs $11.20 left under
  the cap and $11.20 of balance, read 11:12Z) and the proposed +$50 cap raise and $50 top-up. Nothing granted.
- Revisit when: the maintainer reviews `docs/stages/stage-1/ffn_attention_allocation/REVIEW.md`.

## 2026-12-23 (UTC) — Top-up verified, project cap $1,515 -> $1,565, quote repair, faa_build granted and COMPLETE

- Context: the maintainer accepted the second preparation (4bd9220b), its storage closeout and repairs; topped up $50;
  approved the project cap $1,515 -> $1,565 (the kinds' own ceilings unchanged); asked for one $0 quote repair and
  then the build: 「本条只授权构建，不授权 faa_train。」「不启动第二个 seed，不合并 main。」
- Top-up (read-only, 15:58:38Z): balance $11.2033 -> $61.2033.
- Quote repair (1783823c): the relay, dev-box and funding plans count the live state plus what is still to happen;
  an arm's init is still to be written unless a COMPLETE record of it has every file on the relay at its hashes;
  objects no legal record verifies stay in the use; a secured complete build adds no evidence and no build cap;
  the original whole-round budget ($57.6939) is kept beside what is still needed.
- Grant (`approvals/faa_build_grant.json`, at 1783823c): $1.9078 per session and cumulative, $1.00 reserve, one
  secure L40S at most $1.11/h for the pod, any datacenter, 100 GB Container Disk, no network volume; it records the
  project cap $1,565 (before $1,515).
- Session `faa_build_20261223_160231` (session commit daa2b24e; issued at the cap $1.9078: the launcher's all-in
  bound at $1.11/h is exactly that, so $1.90 would refuse): pod 33xzeel3ukho8y, US-MO-1, $1.09/h, created
  16:09:17Z, deleted 16:40:13Z (provider confirms); 30.96 billed minutes, **$0.5695 all-in** (GPU $0.5624, disk
  $0.0071); one attempt, no takeover. The kind's remaining $1.3383 funds nothing (both arms adopted; the build
  readiness refuses a rebuild).
- Results: FFN gates 3,072 / 3,840 equal by artifact digest, the score table reproduces every kept set; attention
  16-head child equal, the re-measured 24 / 16 / 8 selections equal; both inits durable on the relay, adopted; both
  vLLM smoke checks pass at 8,192 / 0.85; formal plans derived, each differing from its expected plan in 24 leaves,
  all the initialization's identity (`docs/stages/stage-1/ffn_attention_allocation/BUILD.md`).
- Live after (16:41-16:42Z): committed $1,504.3699, cap $1,565, remaining $60.6301, balance $60.6960, no pod, no
  volume; relay 25.350 used / 62.172 GiB headroom, the pair's peak 60.07 GiB (slack 2.101); dev box 44.11 GiB free.
  Still needed for the round: $55.7861 (the pair's cap + the reserve): no shortfall.
- Revisit when: the maintainer reviews the build report and the formal plans and decides on `faa_train`.

## 2026-12-23/24 (UTC) — faa_train granted, run once and COMPLETE ($40.9459); both arms trained, evaluated and analysed

- Context: the maintainer accepted the build (65bb9406) and approved `faa_train`: training, both modes' formal
  evaluation, analysis and closeout; seed 20260726 only; 「不自动启动第二个 seed，不合并 main。」
- Grant (`approvals/faa_train_grant.json`, at b85d081f): $54.7861 per session and cumulative over every attempt,
  $1.00 reserve, project cap $1,565 (unchanged), one pod with two secure L40S at most $2.22/h, 200 GB Container Disk,
  no network volume. Issued at the budget tool's available cap $54.78 (attempt terms 1,342.1 driver minutes, hard
  terminate 1,461.2); the real launcher dry run passed every $0 gate first.
- Session `faa_train_20261223_170329` (session commit e4d85cae): six capacity refusals ($0), pod 64kfbwqoeztvcg
  OC-AU-1 $2.18/h created 2026-12-23T17:36:24Z, both arms released together 17:43:00Z, Q8 done 08:24:20Z, Q24 done
  12:08:16Z, pod deleted 2026-12-24T12:09:20Z (provider confirms); 1,112.97 billed minutes, **$40.9459 all-in** (GPU
  $40.438, disk $0.508; expected $43.03). One attempt: no OOM, no resume, no on_oom deviation.
- Results (`docs/stages/stage-1/ffn_attention_allocation/RESULT.md`; `results/faa_analysis.json`): static fluid core,
  registered decision formal in both modes -- Q24 - central +5.09 pp (thinking) / +6.14 pp (non-thinking), Q24
  better; Q8 - central -15.26 / -11.40 pp, central better; Q24 - Q8 +20.35 / +17.54 pp, Q24 better (Holm m = 3; the
  non-thinking family tested because the thinking family rejected all three). One seed, development-exposed set,
  near the same parameter scale, the whole split compared.
- Storage: both fp32 finals kept on the relay (placement relay; `storage/finals_<arm>.json`), every save point
  removed; FAA holds 22.54 GiB on the relay (two inits, two finals). Live 2026-12-24T12:13Z: committed $1,545.3117,
  $19.69 left under the $1,565 cap, balance $19.69, no pod, no volume; relay 40.45 used / 47.06 GiB headroom; dev box
  30.07 GiB free.
- The kinds' remainders fund nothing (the round is complete): `faa_build` $1.3383, `faa_train` $13.8402.
- Revisit when: the maintainer reviews RESULT.md (a second seed, the finals' retention and any follow-up are new
  decisions).

## 2026-12-24 (UTC) — Review of 1dbbd2f7: five $0 report revisions; scope of COMPLETE stated

- Context: the maintainer reviewed the round at `research/reasoning-inheritance @ 1dbbd2f7` and asked for $0
  revisions of the report and the status records only; the next research step is to be discussed first (no second
  seed, no new candidate, no further evaluation prepared or run).
- Decision (what changed; the record of each is `docs/stages/stage-1/ffn_attention_allocation/RESULT.md` section 9):
  1. Scope of COMPLETE, the same in RESULT.md (status, sections 0, 4.4, 6, 7), `logs/state/current.md`,
     `current.json` and `stage_attribution.py` (so `logs/stages/index.json` and the Stage 1 README): the training
     session and its closeout are COMPLETE, and so are both arms' training, both modes' formal evaluation and the
     registered post-recovery comparison; the two new arms' untrained initializations were never evaluated formally
     on eval-set-1, so initialization behavioural damage and post-training behavioural recovery are unmeasured -- a
     design / execution deviation, kept as such. The frozen design (`evaluation.per_arm_report`) and the grants are
     not changed to remove it; step-0 CE / KD stays a diagnostic and replaces nothing. The evidence supports "after
     recovery, the Q24 split scores higher on the static fluid core", not that Q24 kept more reasoning untrained,
     recovered more, or recovered faster. The 2026-12-23/24 entry's "analysed" means that registered comparison.
  2. Lengths (RESULT.md 4.3; `analysis.py::generated_tokens` docstring): the all-turn mean counts the tokens each turn
     actually generated, context-limit hits included (`mean_all_turns` always covered all 570 turns); the
     natural-termination mean covers that subset only; a context-limit hit's natural length is unknown and not
     estimated; each model's natural-termination subset differs. The text said context-limit hits were "not counted";
     the computation and every number are unchanged.
  3. Idle tail (RESULT.md 1): quoted 162.1 min, $3.00 (`faa_quote.json` / `proposal_faa_train.json ::
     idle_gpu_tail_*`, kept as quoted); measured 223.93 min (Q8 SESSION_COMPLETE 08:24:20Z, Q24 12:08:16Z), about
     $4.07, 61.83 min longer; $40.9459 all-in stays below the expected $43.03. The text said the tail matched.
  4. Intervals (RESULT.md 0, 3): the 95% interval is the group-bootstrap effect interval, not adjusted for
     multiplicity; the decision rests on the Holm-adjusted p and the serial gatekeeping (`faa_analysis.json ::
     registered.effect_interval`). Nothing recomputed.
  5. Abstract / analogical (RESULT.md 4.1): 95 items per model and mode; 0-15 is the number correct.
- Alternatives considered: run the missing untrained-init evaluation now (not asked: whether to measure it is the
  next discussion's, neither cancelled nor required here); amend the frozen design to drop `per_arm_report` (refused:
  the deviation stays visible).
- Expected upside: summary, body and status records state the same scope; no claim beyond the measured
  post-recovery comparison.
- Risks: none to results: models, initializations, generations, scoring, statistics, decisions, frozen plans,
  original quotes and retention are untouched; no GPU work, $0.
- Revisit when: the maintainer decides the next research step (including whether to evaluate the untrained
  initializations).

## 2027-01-01 (UTC) -- the FAA Q8 arm's weights retired from the dev box (the maintainer lifts the 2026-12-28 keep)

- Decided by the maintainer (2027-01-01, after MOI round 2's result report): 「解除开发机上 FAA Q8 臂（11.2 GiB）」. This
  lifts the 2026-12-28 decision that kept every byte of the Q8 final and the Q8 untrained init (relocated to the dev
  box, not retired).
- Objects: the Q8 final `faa_ffn4480_q8-s20260726` (model.safetensors `269b8f18...`, fp32, 8,021,125,576 B) and the
  Q8 untrained init `faa_ffn4480_q8` (init/model.safetensors `b1476de5...`, bf16, 4,010,585,896 B); the dev-box copies
  are the only copies of these weights (the relay keeps only the init's mapping.json); link count 1 (no shared inode).
- Consumer audit: no code reads these weights -- `depth_merge.common` / `plan` name the arm, `round2_structure` reads
  its `units.json` record, MOI's `quote.py` describes the completed 2026-12-28 relocation; FAA's trained result, both
  modes' evaluations and the registered analysis are in `results/faa_analysis.json` and the runs' evidence. The open
  question of evaluating the untrained initializations (2026-12-24 entry) can no longer use the Q8 init's bytes: a
  rebuild (faa_build, byte identity not verified) or a new decision would be needed.
- Kept: every config, selection, mapping, hash, init record, sealed final record, training log, generation and score;
  tombstones `devbox_20270101_faa_q8_final_269b8f18` and `devbox_20270101_faa_q8_init_b1476de5`.
- 2027-01-01, the maintainer's acceptance of MOI round 2: the 2026-12-28 keep on the Q8 final and Q8 untrained init is
  formally lifted (the retirement above) and the pending evaluation of the Q8 untrained initialization is CANCELLED;
  FAA Q24's final and untrained init stay KEPT (the common start of later structure studies; the CE + KD recovery
  control). Dev box `/` 20 GiB free after the retirement (df, from 8.3 GiB).
