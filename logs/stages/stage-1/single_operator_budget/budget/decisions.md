# single_operator_budget: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 16908-16937 -->
## 2026-11-19 (UTC) — SOB1 protocol fixed for its $0 preparation; dev-box checkpoint retirement authorized

- Context: the maintainer reviewed `181f2d22` (TPI1 closeout, SOB1 proposed) and accepted TPI1's closeout as
  COMPLETE / NOT_DISTINGUISHED. The dev box had 3.3 GB free; SOB1's phase 1 needs about 11.24 GiB locally for the
  three initializations, and phase 2 another 44.94 GiB for six fp32 finals.
- Decision (maintainer, 2026-11-19, quoted): 「本次授权你完成全部 $0 准备工作，包括清理开发机上符合退役条件的旧
  checkpoint、补齐执行代码、验证和推送。付费 Pod、正式实验和 main 合并等我审阅后再启动。」 and 「如果本地磁盘不足，
  我授权你直接删除本项目中已完成测量、证据已封存、没有现有或已登记后续消费者、且符合 AGENTS.md 退役规则的历史
  checkpoint。先核对 registry、实际引用和保留用途，写墓碑后删除权重，保留配置、哈希、日志、生成结果和测量证据。
  符合条件的可以直接处理，无需逐个问我。共享磁盘上其他项目的文件不在授权范围内。」
  - SOB1 is fixed as: Stage 1 study, recovery executed under stage3_recovery; the three ~2B arms (16 layers;
    FFN 3,840 with 16 / 8 heads; width 1,280), each built directly from TPI1's registered teacher with A's operators
    and their calibration data. N ≈ 2 is the first compression point examined; the compression priority is decided
    after recovery.
  - Every evaluation (untrained arms, recovered arms, the teacher reference) runs at 8,192 tokens with the same items,
    both modes, decoder and scorer. An identity-matched teacher record is reused; what is missing enters phase 1's
    budget. The 40,960 results stay as historical reference.
  - Holm over the three thinking-mode pairs uses m = 3 always; a formal verdict needs all three arms x both seeds.
    Initial KL, CE and generation scores eliminate nothing.
  - DEPTH resumes the recorded 36 -> 28 search from round 9 when its reference, calibration, packing, removal order,
    scoring and tie rule match.
- Alternatives considered: keeping the pre-recovery evaluation at 40,960 (rejected: it does not match the recovered
  arms' 8,192); a new 36 -> 16 search from round 1 (rejected: 260 candidate subsets already scored on the same
  teacher and inputs).
- Expected upside: initialization damage, recovery and the gap to the teacher are read under one context; the depth
  search pays for 270 candidates instead of 530.
- Risks: an 8,192-token context censors long thinking-mode generations of the teacher and the untrained arms
  (right-censored, reported apart).
- Revisit when: phase 1's measurements exist, or the maintainer reviews phase 2's budget.

<!-- logs/budget/decisions.md lines 16938-16979 -->
## 2026-11-19 (UTC) — SOB1 completion on real artifacts, reuse of paid compute, dev-box peak, phase-1 comparison

- Context: the maintainer reviewed `5622c573` (SOB1's $0 preparation and dry run). Phase 1 stays: the three
  structures, the original teacher, 8,192 tokens, both modes, every registered item; expected $10.20, a proposed
  $22.55 hard cap and the $1 teardown reserve. The grant is issued after these corrections are reviewed.
- Decision (maintainer, 2026-11-19, summarized; the brief is the source): $0 corrections only.
  - Completion is checked on the real artifacts of all eight sets (three arms and the teacher, two modes): item
    coverage, repeats, generation records, the protocol summary and model identity against the registered manifest.
    A `{}` report, missing items or a missing summary are taken over from the sealed records and only the missing
    part is produced. The remote listing is retried; at closeout the evidence hashes are checked against the final
    listing. Local retention is complete only when all three initializations are on the disk with equal hashes;
    partial results are kept for the next takeover. Regressions: an empty report, a failed remote listing, a missing
    arm's weights.
  - Paid compute is reused: the residual-width arm loads TPI1's sealed `teacher_residual_statistics.safetensors`
    (registered hash and statistics positions checked) for its 1,280 PCA; DEPTH keeps rounds 1-8 and the round-8
    anchor, persists each of rounds 9-20 as it completes and resumes from the latest verified round.
  - The dev box's space is accounted at the real landing paths, at the peak where evidence, temporary downloads and
    archives coexist; the `evaluation/live/` path is excluded from sync and resume archives; the launch check runs on
    the filesystem that meets the actual requirement. Closed checkpoints with complete evidence and no consumer may be
    retired (tombstone first); A's only copy, this round's three inits and resume dependencies are kept.
  - Phase 1 writes a three-arm comparison from the final sealed records (teacher and arm accuracy, the item-paired
    teacher-minus-arm difference in pp with its interval, thinking and non-thinking apart). Generation evaluation
    builds prompts per item; random sequential packing is for calibration and training. All three arms are kept
    until after recovery.
  - Phase 2 is decided separately: two seeds and the recipe stay; the six finals' storage (about 44.94 GiB) is solved
    before the training budget; the L40S memory is recorded on the residual-width arm's first four formal optimizer
    steps (online KD, backward, AdamW update).
- Done ($0): `completion.py` (the five conditions, the smallest repair), the driver's per-set loop and phase check,
  `analysis.phase1_table`; the width build loads the sealed statistics (a relay input at the sha256 TPI1's committed
  init record gives); core `OperatorContext.on_progress` and `resume_state.anchors` (DEPTH rounds persisted to
  `depth_only/records/depth_rounds.json`); the listing retried and never read as empty, `final_hash_check`, `live/`
  excluded at any depth; `retain` complete only with every arm re-hashed on the disk; `disk.py` and the launch's
  `the_dev_box_has_room`. No checkpoint met 2.5's conditions this time (0 B freed; `e5` holds no weights). The test
  suite's simulator runs use their own floor (`AAD_TEST_PODSIM_MIN_FREE_GIB`): they move a synthetic tree of a few KB.
- Revised phase 1 (proposed, not approved): expected $10.21, hard cap $22.92 (the statistics' floor-rate download and
  the completion checks), teardown reserve $1.00, total $23.92.
- Alternatives considered: re-running the width statistics pass (rejected: the maintainer asked to reuse the paid
  pass; it also saves 3 min expected); judging a set complete by its report file (rejected: a `{}` report passed).
- Risks: the statistics' download at the 2.6 MB/s floor is 16 min; a unit whose runner summary was lost is generated
  again (its records kept as superseded evidence).
- Revisit when: the maintainer reviews the corrections and the phase-1 grant.

<!-- logs/budget/decisions.md lines 16980-17028 -->
## 2026-11-19 (UTC) — SOB1, second correction: one product manifest per arm, part provenance before a merge, phase 1's completion on both closeout paths

- Context: the maintainer reviewed the corrections (`8012d22e`, `06d9fd39`, `8b85bb62`). Phase 1 keeps its design;
  its budget is prepared at $10.21 expected, a $22.92 session hard cap and the $1.00 teardown reserve. Three $0 fixes
  come before the grant; the reused PCA statistics, the journal's DEPTH rounds and TPI1's baseline stay as they are;
  phase 2's training budget and durable storage are decided separately.
- Decision (maintainer, 2026-11-19, the second brief that day, summarized; the brief is the source):
  - The build's mapping files follow `frozen_mapping.save`'s returned record: every arm needs `mapping.json`, only
    an arm that declares a width projection needs the tensor file; build, upload, restore and local `retain` share
    that list. Regression: three small mappings through the real save, reload, hash manifest and takeover, both arms
    without a width projection covered.
  - On a resumed evaluation, the existing parts' weights identity, mode and protocol are checked before completed
    items are merged, also where an attempt stopped with only `parts/` and no generations file; parts whose provenance
    is shown are reused, only the wrong or unverifiable ones isolated and regenerated. Regression: an old model left
    partial answers, the new attempt loads the right model.
  - The scientific completion is wired into the formal `launch` and the manual `closeout`. An empty relay list or an
    empty file list does not show weights saved. Phase 1 is registered COMPLETE only after all eight sets are complete
    and the three initializations and their mappings are verified locally against the manifest; a failed or
    interrupted session still tears down, reconciles, keeps resumable products and records what is unfinished.
- Done ($0):
  - The defect: `build()` hashed `mapping.json` AND `tensors.safetensors` for every arm, so the FFN + attention and
    depth arms would have raised `FileNotFoundError` right after saving their mappings (the tensor file exists only
    for a width projection). Now `common.mapping_manifest` derives the list from save's record and the design's
    declaration (`width_declared`: the arm's build runs RESIDUAL_WIDTH); `common.products` / `product_problems` are
    the one manifest `persist`, `durable_init`, `model_for`, `completion.init_problems` and `retain` read. The relay's
    `put` refuses an empty upload; an empty manifest or relay list is never verified.
  - Part provenance: each generation round is `<attempt>-g<n>`; its package record (weights, target, mode,
    `protocol_sha256`, the parts already sealed) is written before anything is generated, and the runners' sealer
    names each part `part_NNNN.<generation>.jsonl` (numbered past the highest, so a gap never overwrites a kept part).
    `completion.provenance` checks every part (its generation's record, then its own records' per-record protocol, a
    teacher EOS id ending a natural stop) with or without a generations file; a generations record must be one a
    proven part holds. `repair` isolates what cannot be shown under `superseded/<generation>/` with its reason, keeps
    the proven parts and the whole `packages.json`, supersedes a generations file holding an unproven record, and
    keeps only proven generations' runs in the fluid history. The earlier import of a generations file's records into
    the parts is removed: a record no proven part holds cannot be shown, so it is regenerated.
  - `Launch.completion_check` (shared closeout, after the money record is written; a failing check is recorded, never
    raised) runs `launch.phase1_completion` on every phase-1 closeout: `completion.phase` on the secured copy, then
    `retain`; `closeout/phase1_completion.json` is COMPLETE only when both hold. SOB1's own closeout wrapper is
    removed (the manual path is the shared one).
  - The design's `phase_1.completion` texts (rule, takeover, dev_box) now describe these mechanisms; nothing else in
    the design changed. `structures.json` and `proposal.json` were regenerated for the new design hash only (every
    figure unchanged).
- Alternatives considered: attributing parts by snapshots of the parts present before each generation (rejected: a
  package record that never reached the dev box would attribute a later generation's parts to an earlier one); keeping
  the import of a generations file's records into parts (rejected: those records have no provable source).
- Risks: a unit whose last sample was sealed in the seconds before its runner summary was written has no runner
  summary and is generated again (the runners process units one at a time, so this window is one unit's last write).
- Revisit when: the maintainer reviews this round and the phase-1 grant.

<!-- logs/budget/decisions.md lines 17029-17058 -->
## 2026-11-19 (UTC) — SOB1 phase 1 approved; two $0 corrections before the grant

- Context: the maintainer reviewed `ee2ffc6b`, `8fa9f84c` and `c4ae2551` (the second correction and its dry run).
- Decision (maintainer, 2026-11-19, the third brief that day, summarized; the brief is the source): SOB1 phase 1 is
  approved: one L40S, expected $10.21, a $22.92 hard cap cumulative over every attempt, plus $1.00 kept for closing
  resources only; the live balance, price and landing space are re-read at issue and launch; recoverable failures
  are repaired inside what remains, taking over verified checkpoints, DEPTH rounds and per-item results first. Before
  the grant, two $0 corrections, verified together, then the final dry run and the launch:
  - a generation id names the attempt, the target model, the think mode and the round; on takeover of fluid and
    capability parts, every record's runner `label` is checked against the expected target; regression on real
    record formats: the residual-width arm's parts filed in the depth-only arm's set are isolated, the right parts
    reused, only missing items generated;
  - after the final listing is read, the dev box's synced active files are reconciled: a part the pod moved into
    `superseded/` leaves the dev box's active tree too, its evidence kept; regression: pull, isolate, take over --
    the old part enters neither the completion count nor the next resume.
  - The final report gives, per mode, the static fluid core's 570 items: the teacher's and each arm's accuracy, the
    teacher-minus-arm difference in pp with its interval, and each arm's degeneration stops; scientific completion is
    `study_completion.status` with the three arms' local weight and mapping records; actual cost and the pod's
    teardown. If the cumulative budget runs out, every resumable product is kept and the completed scope reported.
    The approval covers SOB1 phase 1 only: phase 2's storage, Stage 3 recovery budget and the merge into main are
    separate decisions.
- Done ($0): `completion.generation_id` (`<attempt>-<target>-<mode>-g<n>`) and `parse_generation`; a part whose id
  names another target or mode, or whose records carry another runner label (`label_of`), is isolated.
  `reasoning_inheritance.launch.withdraw_moved` runs inside `final_hash_check` once the final listing is read; the
  poll's `pending` counts the listing's files not yet held (a pod-side move drove the old formula below 0, so the
  products could never read as secured). The phase-1 table counts each set's terminations (natural, degeneration
  stop, context-limit hit) for the 570-item core and the whole set. The design's `phase_1.completion` texts follow;
  `structures.json` and `proposal.json` regenerated for the hash only.
- Revisit when: phase 1 closes.

<!-- logs/budget/decisions.md lines 17059-17091 -->
## 2026-11-20 (UTC) — SOB1 phase 1 COMPLETE: three ~2.0B initializations durable, the teacher and each untrained arm evaluated

- Context: `sob1_phase1_20261119_194259` (pod `heuxh6fau92b4c`, one L40S at $1.09/h) ran 2026-11-19 19:44Z to 23:44Z:
  239.6 min, $4.4348 all-in (GPU $4.3528, container disk $0.0820), one attempt, ALL_DONE; the pod deleted and the
  provider confirms it gone; 0 pods, 0 volumes after. Balance $40.2437 before the create, $35.8108 after (-$4.4329).
  - Builds: residual width only (1280, TPI1's sealed statistics, the 1,024-dim diagnostics reproduced exactly), FFN +
    attention only (FFN 3840, 16 / 8 heads; the FFN and ATTENTION artifacts equal to the journal's), depth only (DEPTH
    resumed the journal at round 9, kept 16 layers, causal KL 3.545). Each was uploaded to the relay, downloaded again
    and verified by sha256 when it finished (`INITS_DURABLE` at 21:45Z).
  - Evaluations: the teacher and each untrained arm on all of eval-set-1 in both modes at 8,192 tokens, 8 of 8 sets
    complete on their files (`completion.json`, `stored_report_matches`).
  - Closeout (the formal launch's): `study_completion.status` COMPLETE (`closeout/phase1_completion.json`); the three
    inits and mappings fetched to `~/aad-artifacts/stage1_single_operator_budget/` and re-hashed against their
    manifests (`storage/local_retention.json`; the width arm's mapping holds `tensors.safetensors`, the other two
    `mapping.json` only). Re-hashed once more by hand at 00:05Z: all ten files equal.
- Result (`runs/sob1_phase1_20261119_194259/evidence/comparison/`, descriptive; re-derived on the dev box, byte-identical
  to the pod's): static fluid formal core, 570 items (558 groups). Thinking mode: teacher 85.79%, each arm 0.00%,
  teacher minus arm 85.79 pp [82.87, 88.58]. Non-thinking: teacher 70.53%, each arm 0.00%, 70.53 pp [66.73, 74.30].
  Degeneration stops on the core, thinking / non-thinking: width 570 / 570, FFN + attention 570 / 568, depth 551 / 549
  (teacher 6 / 4; teacher context-limit hits 54 / 0). The untrained arms' outputs are degenerate text (repeated digits,
  spaces, symbol runs): the 0% is the models', read in their raw generations, not the harness's.
- Decision: phase 1 reached its terminal state COMPLETE. The grant records it (`phase_1_closed`): $4.4348 of the
  $22.92 ceiling; no further `sob1_phase1` session (a complete valid measurement is not rerun); the unspent $18.4852
  and the $1.00 reserve are not carried into phase 2. The study is not closed: phase 2 stays the maintainer's.
- Storage: the three inits and mappings (11.3 GiB) are on the relay and on the dev box (7.0 GiB free after). The relay
  copies are kept: `plan.py` derives an arm's training plan only from relay copies that verify, so phase 2 is their
  declared consumer. Raw generations (~200 MB) stay outside git in the run's secured copy; the run directory holds
  the records (`evidence/`: init records, build/relay/DEPTH records, per-set completion, formal reports, packages,
  the comparison).
- Owed to the maintainer (unchanged): phase 2's storage (six fp32 finals, 44.94 GiB; the dev box now has less room
  than before), its budget, the Stage 3 recovery allowance, and the merge into main.
- Revisit when: the maintainer decides phase 2.

<!-- logs/budget/decisions.md lines 17092-17147 -->
## 2026-11-20 (UTC) — SOB1 phase 2 prepared at $0: takeover and completion fixed, phase 1 closed in code, plans, storage and money in figures

- Context: the maintainer accepted phase 1 as COMPLETE and asked for phase 2's $0 preparation before the project cap
  and phase 2's grant are approved together (quoted): 「SOB1 第一阶段我接受 `COMPLETE`。……三组全部进入原定的双种子比较。」
  and 「我会亲自给服务商账户一次性充值 $151.06……现在请先完成下面的 $0 修复和启动准备。……项目上限调整和正式训练 grant
  等我看过修复结果、实际存储和最新账本后一起批准。」 The four items: fix the training takeover and the scientific
  completion; make phase 1's closure effective in code; establish where the checkpoints really live; prepare the formal
  training entry. Plus: report the three arms' existing KL and top-1 agreement as pre-recovery diagnostics.
- Done ($0):
  - **Takeover and completion.** Reproduced the defect on `84c48bea`: `a1_units.state` (TPI1's driver, which SOB1's
    phase 2 ran) returned `done` from report FILES, so a `{}` report in both modes without final weights skipped a
    unit. SOB1's phase 2 now has its own state machine (`train_driver.py`, TPI1's durability helpers unchanged):
    * a unit is done only with its seed's final durable and published AND both sets complete against that final's
      sha256 (`completion.check`, generalized to recovered models);
    * every set is bound to the arm, seed, mode, protocol and those weights;
    * a `{}` report is rescored from the sealed generations, other seeds' parts are isolated, only the missing items
      are generated, and an existing final is restored, never retrained.

    `launch.phase2_completion` runs on the automatic and the manual closeout. `launch.study_completion` checks six
    finals and twelve sets and recomputes the registered pairs with Holm (m = 3) from the sealed records
    (`analysis.phase2_readout`).
  - **Phase 1 closed in code.** `study_engineering` gained kind-scoped grants (PHASES) and a per-kind closure: the
    study grant's `kinds.sob1_phase1.closed` makes `issue`, `launch` and the runner's first precheck refuse phase 1,
    while closeout, retain and the completion check stay open. `budget --kind sob1_phase1` now reports CLOSED with
    remaining $0 (it showed $18.4852 before). Phase 2 has its own proposal and, once granted, its own grant. Its
    envelope counts only `sob1_train` runs, and the Stage-3 recovery training and its evaluation are one budget.
  - **Plans.** `plans/training_plan_{residual_width,depth_only,ffn_attention}.json` are derived from phase 1's three
    committed init records (`plan.py --check`). Outside the declared fields they equal A-MIX's unit and TPI1's A unit
    of the same seed: the original teacher as the online KD teacher, the same pack and pre-packing counts, random order,
    sequential packing with truncation, 8,192 tokens, causal attention, micro-batch 1 x 2 accumulation, `stage3_recovery`.
    The residual-width arm goes first, and its first four formal optimizer steps record the memory.
  - **Storage, read-only.**
    * Dev box: `/` has 6.96 GiB free (one ext4 filesystem on the 200 GiB system disk). Phase 2 peaks at 53.83 GiB bound
      (45.66 GiB expected) after its third session: six finals of 44.94 GiB plus evidence and archives. The shortfall,
      with the measured 4.37 GiB swing kept free, is 51.25 GiB bound. No further checkpoint meets AGENTS.md 2.5.
    * Relay: 48.77 GiB free with the three inits on it. The real rotation peak (one final + two save points) is
      49.55 GiB for the residual-width arm, 0.8 GiB short. The launcher's old 57.04 GiB (two of each) never coexists,
      and it now asks for the real peak.
    * Phase 1's raw generations are now one archive with a per-file manifest (29.6 MB, sha256 `1968636e…`), on the dev
      box and the relay. Its extracted copy re-checks 8 of 8 sets, and its recomputed comparison is byte-identical to
      the committed one (`storage/phase1_evidence_archive.json`).
  - **Diagnostics** (`results/pre_recovery_diagnostics.json`, state evaluation suite): teacher KL (equal-domain mean)
    and top-1 agreement are depth only 3.47 / 34.08%, residual width only 7.70 / 27.05%, FFN + attention only
    9.35 / 6.37%. Descriptive: all three arms go to the two-seed comparison.
- Position (live, 2026-11-20 08:30Z): committed $974.1887 of the $1,000 cap, $25.8113 left; provider balance
  $35.8108; 0 pods, 0 volumes. Phase 2 needs a project cap of $1,161.06 (committed + the $185.87 ceiling + the $1.00
  reserve, rounded up to the cent; the maintainer's 2026-11-19 estimate was $1,161.07). After the maintainer's $151.06
  top-up the balance would be $186.87, exactly the ceiling plus the reserve.
- Decision: none taken here beyond the $0 work. Phase 1's kind is closed and its remainder void, as the brief
  instructs. Raising the project cap, writing phase 2's grant (`launch.py grant --kind sob1_train`) and the storage
  are the maintainer's: grow the dev box's system disk by 64 GiB (reference ~$4.90/month), and either upgrade the hub
  account to PRO ($9/month, 1 TB) or delete the teacher statistics' redundant relay copy and remove each arm's relay
  finals after local verification.
- Revisit when: the maintainer approves the cap, the grant and the storage together; then the residual-width session
  is issued first.

<!-- logs/budget/decisions.md lines 17148-17193 -->
## 2026-11-20 (UTC) — SOB1 phase 2 fixes, storage inventory (maintainer's second brief of the day)

- Decision (maintainer, quoted): 「继续在 `research/reasoning-inheritance` 分支工作，以 `99121ef1` 为本轮审查基准。……本轮先完成
  **$0 修复、存储清理和启动验证**。正式训练 grant、付费扩盘和 HF 订阅由我另行批准，请等最终复核后再创建 Pod。」 Four fixes
  (the authorized arm against the plan actually run; final weights traceable to their seed; the relay preflight by what a
  resume really adds; a failed removal never read as retired), a project-wide checkpoint inventory on the dev box and the
  hub, and: 「单独复核 HF 上 1.81 GiB 的教师统计量：确认开发机同哈希副本可读、第一阶段归档完整、第二阶段和其他已登记计划均不依赖该远端对象后，
  可按冗余副本退役。」 and 「优先采用免费 relay 轮转：每组两个种子的最终权重都已在开发机逐文件核验、该组评测证据已持久化后，再退役远端冗余副本。」
- Done ($0, plus one authorized hub deletion):
  - **The four fixes**, each with a counter-example through the real entry point (SOB1 tests):
    1. the launcher refuses, at $0 and before the bundle, the provider or the relay, an artifact whose arm, plan or
       init record is not what `--arm` runs, and the runner's gate and the pod's driver check the same: a
       residual-width artifact with the depth plan is refused all three ways;
    2. a takeover checks the final's arm, seed, relay path and the completion record archived with it (its sha256
       against the evidence's `train/` copy, its config hash, all its steps): swapped `final.json` files are refused,
       never adopted or retrained;
    3. the relay preflight asks for what the remaining rotation adds from the valid objects the relay holds:
       first run 49.55 GiB, one 21.03 GiB save point held 28.52 GiB, seed 1's final durable 42.06 GiB;
    4. a removal counts only when `verified_absent`; a failed one stays pending and is retried before the next large
       upload and at a takeover. `relay.remove` now keeps LFS objects that kept paths share, and save points seen only
       in the relay listing are now tracked.
  - **The free relay rotation** (the maintainer's preference): after an arm's session is COMPLETE, its evidence
    archive goes to the relay, and each final's relay copy is tombstoned and removed once the dev box's copy
    re-hashes.
  - **Inventory** (`logs/maintenance/storage/inventory_20261120.json`), from the files and LFS objects of both private
    repos and every local root, de-duplicated by inode:
    * dev box: no checkpoint eligible, 0 B freed. All ten weights are kept: the baseline, SOB1's inits, the
      registry-protected ones and data. The duplicates found are hard links, so removing one frees 0 B;
    * hub: the teacher statistics' redundant relay copy retired, after its dev-box copy re-hashed and every code reader
      was classified (`relay_weight_dispositions_20261120.json`; tombstone
      `relay_20261120_tpi1_teacher_residual_statistics`). Headroom went from 48.74 GiB to 50.55 GiB.
  - **Kept and listed for the maintainer:** 7.75 GiB of session bundles, 7.41 GiB of wheelhouses, Phase A's 5.55 GiB
    of leaves, 4.44 GiB of permanent controls, the 1.11 GiB random baseline and the 1.11 GiB Stage-0 finalist. The
    registry was regenerated: SOB1's inits are now protected, and the statistics row no longer names a relay copy.
- Measured after the cleanup:
  - dev box `/` 5.34 GiB free (other projects moved it from 6.96 GiB);
  - relay 50.55 GiB free;
  - committed $974.1887 of the $1,000 cap ($25.8113 left), balance $35.8108, 0 pods, 0 volumes (09:50Z).
- Capacity:
  - dev box: each session's bound peak is 18.50 GiB, and three sessions peak at 54.84 GiB bound (45.74 GiB
    expected). The shortfall, with the 4.37 GiB swing, is 53.87 GiB bound, so the system disk needs +64 GiB
    (reference ~$4.90/month);
  - relay: on the free plan with the rotation the width arm's first run fits by 1.00 GiB and the later arms by
    4.09 / 3.75 GiB, so HF PRO is not needed.
- Revisit when: the maintainer approves the project cap ($1,161.06), phase 2's grant and the disk.

<!-- logs/budget/decisions.md lines 17194-17250 -->
## 2026-11-20 (UTC) — SOB1 phase 2: this project's dev-box cleanup, the finals without a larger disk, two relay interruptions fixed (maintainer's third brief)

- Context: the maintainer will top up $151.06 and decided: 「开发机维持现有 200 GiB，不批准扩盘；HF 使用免费档。」 The $0 work
  asked for: 「从整个开发机文件系统的实际占用开始，优先清理本项目无用的代码副本、资源和 checkpoint。」 For the shared partition:
  「整个共享分区可以只读盘点。……其他项目的文件不要直接删除。」 And: 「给出一套不扩盘、能保住六份最终权重的存储安排」, plus fixes
  for the free relay rotation's two interruption cases. 「本轮不创建 Pod，不购买存储，也不合入 `main`。」
- Decision / done ($0; no pod, no storage purchased, no hub deletion this round):
  - **This project's cleanup** (`logs/maintenance/storage/devbox_cleanup_20261120.json`): `/` went from 5.39 to
    **16.12 GiB free, 10.73 GiB freed** (measured; hard links count once):
    * the 19 earlier Claude sessions' scratch (0.31 GiB), after archiving the 47 files without a copy elsewhere;
    * this session's dry-run outputs (0.69 GiB);
    * closed experiments' extracted copies (4.54 GiB), removed only file by file where the archive beside them holds the
      same path and sha256 (restore command left beside each);
    * byte-identical duplicates in archival zones made hard links of one copy (388 groups, 779 paths, about 5.5 GiB).

    No weight, baseline, initialization, mapping, teacher statistics or registered control was touched.
  - **Other projects' files: inventoried read only** (same record), none changed. The decision list for the maintainer:
    * the stale demo-service error log (14.88 GiB, no write since 2026-09-21; root truncation, since the running
      service holds it open);
    * the live demo log (up to 19.16 GiB);
    * speaker-eval session features (13.24 GiB) and its dataset archives (up to 4.69 GiB);
    * old IDE server builds (about 3.8 GiB);
    * the shared uv cache (at most 2.76 GiB);
    * the root reserve (about 6.2 GiB).
  - **The arrangement** (`design.json :: storage.phase_2_finals.placement`):
    * residual width's and depth's finals on the dev box (29.91 GiB), each re-hashed, with their relay copies rotated
      off;
    * FFN + attention's two finals on the relay (15.03 GiB), checked by LFS sha256 (`launch.retain`), with no local
      copy. Only the last arm needs no relay room for a later rotation.

    Each launch's need is `disk.py --total`: 18.50 / 33.68 / 33.94 GiB against 16.12 GiB free. The gap is **2.38 GiB for
    the first arm, 17.82 GiB over the study** (22.19 GiB keeping the 4.37 GiB swing free). No threshold was lowered.
  - **Two interruptions fixed**, each with an offline counter-example:
    1. Two save points left on the relay by a failed removal (8.50 GiB of headroom, 21.03 GiB asked). The launch's
       relay gate now reclaims first on the dev box (`launch.reclaim_superseded`): it checks the save point a takeover
       restores, removes the older valid ones of the same resume identity (confirmed absent), and then asks the live
       headroom (28.52 of 29.52 GiB).
    2. A final's retirement interrupted after its tombstone (removal failed, or removed with the answer lost). The next
       closeout continues the same tombstone: local re-hash, idempotent removal, records completed. It never writes a
       second tombstone, and stops on a tombstone of that id for other bytes.
  - **Report corrected:** a takeover's margin is against the live headroom, which already excludes what is held. With
    one save point, or seed 1's final held, the width arm's margin is about 1.00 GiB, not 22.03 / 8.49 GiB.
- Measured: committed $974.1887 of $1,000 ($25.8113 left), balance $35.8108, 0 pods, 0 volumes (15:44Z); relay
  50.55 GiB free (15:44Z); dev box 16.12 GiB free.
- The $0 dry run on `7b7e8655` (`plans/dry_run_20261120c.json`): every check passes except the owed decisions:
  * `issue` is refused for the grant, the cap and funding, and the teardown reserve for funding;
  * the dev box's room: 16.10 GiB free for the first arm's 18.50 GiB.

  The relay's reclaim found nothing held, and the relay accepted every arm's rotation.
- Alternatives considered: all six finals on the dev box (a 32.8 GiB gap at the third launch); finals left on the relay
  during a later arm's run (no room: 1.00-4.09 GiB beside a rotation); fewer save points held at once (gives up the
  handoff that keeps a resumable save point across a lost pod).
- Risks: FFN + attention's finals have one copy (on the hub), like the dev box's four; the dev box is shared, and its
  free space moves with the other projects.
- Revisit when: the maintainer decides on the other projects' files (or another source of about 18 GiB), the project
  cap ($1,161.06) and phase 2's grant.

<!-- logs/budget/decisions.md lines 17251-17282 -->
## 2026-11-20 (UTC) — The dev box's demo service retired; SOB1 phase 2's dev box no longer short (maintainer's decision)

- Context: after the third brief the dev box was 17.82 GiB short over SOB1 phase 2 (22.19 GiB keeping the swing free).
  The maintainer decided: 「我确认，开发机上的 demo-agent 可以退役。请直接停用对应服务并删除日志，不需要保留服务运行。」
  The scope: 「清理范围限于这个 demo 实例及其日志。」 And: 「开发机维持现有容量。RunPod 充值由我操作，项目总上限、第二阶段
  grant 和付费启动等我另行确认。」
- Decision / done (`logs/maintenance/storage/demo_agent_retirement_20261120.json`; $0, no pod, no purchase):
  - The two logs were held only by the 11 processes of `alphaavatar-demo.service` (nothing outside its cgroup).
  - The service was stopped (SIGTERM ignored for the 90 s stop timeout, then SIGKILL from systemd) and disabled. Its unit
    file and its `multi-user.target.wants` link were removed (a copy and its sha256 are kept), and systemd was
    reloaded. Nothing else (timer, socket, crontab, other unit) referred to the demo.
  - With no handle left, `/var/log/alphaavatar/demo-agent.err.log` and `demo-agent.log` were deleted. Rechecked: no
    unit, no process, no log recreated.
  - `/` went from **16.09 to 55.39 GiB free: 39.30 GiB freed** (same mount, df before and after). 34.04 GiB is the two
    logs' allocated bytes exactly. 5.26 GiB was released when the demo's processes exited, before any deletion (most
    likely files it had deleted but still held open).
  - Nothing else was touched: the AlphaAvatar repository, its `.venv` and `.env.demo`, and the now-empty log directory.
- The $0 dry run on `c7f8a832` (`plans/dry_run_20261120d.json`):
  * **every arm's dev-box room passes**. In launch order the needs are 18.50 / 33.68 / 33.94 GiB; with the 4.37 GiB
    swing kept free the margins are 32.52 / 17.34 / 17.08 GiB. The study's 39.81 GiB bound peak plus the swing,
    44.18 GiB, leaves 11.21 GiB;
  * the relay accepted every arm's rotation, and its headroom, bisected again at 19:23Z, is still 50.55 GiB (the width
    arm's margin is 1.00 GiB);
  * only `issue` (grant, cap, funding) and the teardown reserve (funding) are refused.
- Measured: committed $974.1887 of $1,000 ($25.8113 left), balance $35.8108, 0 pods, 0 volumes (19:23Z).
- Alternatives considered: truncating the logs and keeping the service (the maintainer chose retirement); other
  projects' files (not needed now).
- Risks: the relay margin for the width arm is 1.00 GiB on the free plan, and the hub quota is the account's, so
  another private upload to the same account during that arm's run would reach it. The whole ceiling plus reserve fits
  the planned balance by $0.0008 and the planned cap by $0.0013.
- Revisit when: the maintainer decides the project cap ($1,161.06), tops up, and grants phase 2.

<!-- logs/budget/decisions.md lines 17283-17305 -->
## 2026-11-21 (UTC) — SOB1 phase 2 GRANTED; the project cap raised to $1,161.06 (maintainer's decision)

- Context: phase 2 was prepared at $0 (`plans/proposal_phase2.json`, fourth dry run `plans/dry_run_20261120d.json`).
  The maintainer decided: 「RunPod 已充值 $151.06。我批准将项目累计支出上限调整为 **$1,161.06**，批准按
  `proposal_phase2.json` 签发 **SOB1 第二阶段 grant**，并授权在 `research/reasoning-inheritance` 分支正式启动。」 And:
  「检查通过后直接启动，三个组无需逐组再向我确认。」 Budget: expected $114.70, $185.87 cumulative over every attempt, $1.00
  for teardown; one L40S; residual width ($63.43), then depth ($61.09), then FFN + attention ($61.35).
- Decision: `logs/budget/approvals/stage1_single_operator_budget_phase2_grant.json`, written by `launch.py grant --kind
  sob1_train` from the proposal unchanged but for the decision. It states the project cap $1,161.06, which
  `derive_budget.latest_project_cap` now reads (committed $974.1887 + the $185.87 ceiling + the $1.00 reserve, rounded
  up).
- Measured before the grant (2026-11-21 07:40-07:42Z): committed $974.1887 (unchanged since 2026-11-20); **balance
  $235.8108**, i.e. $200.00 above the $35.8108 before the top-up rather than the $151.06 stated. The extra balance is
  not budget: every limit is the cap and the grant's ceiling, and the balance only has to cover each session's hard cap
  plus the reserve. 0 pods, 0 volumes. Dev box: 55.22 GiB free on `/`. Relay: 50.55-50.59 GiB headroom (bisected,
  12 calls), so the width arm's 49.55 GiB rotation keeps a 1.00 GiB margin before the 54 MiB session bundle.
- Alternatives considered: none open; the storage arrangement (four finals on the dev box, two on the free relay) and
  the dev box's capacity were decided on 2026-11-20.
- Risks: the width arm's relay margin (about 0.95 GiB after its bundle) on an account-wide quota; the memory of the
  width arm is derived (conservative peak reserved 44.58 GiB of 44.99), measured on its first four optimizer steps.
- Revisit when: an arm cannot run on the L40S after the recipe-preserving memory steps (a new proposal), a ceiling or
  cap is reached, or the study completes.

<!-- logs/budget/decisions.md lines 17306-17355 -->
## 2026-11-25 (UTC) — SOB1 phase 2 COMPLETE and its kind closed: depth-only compression keeps the least fluid accuracy

- Context: the three phase-2 sessions ran once each, in order, on one L40S at $1.09/h, under the 2026-11-21 grant:
  - residual width `sob1_train_residual_width_20261121_074426`: 2,305.8 min, $42.6771;
  - depth `sob1_train_depth_only_20261122_223829`: 1,708.3 min, $31.6179;
  - FFN + attention `sob1_train_ffn_attention_20261124_033254`: 2,040.5 min, $37.7671.

  For every session:
  - ALL_DONE, the pod deleted, the provider confirms it gone.
  - Both seeds trained 9,701 of 9,701 steps, with no out-of-memory error and no recipe or memory change.
  - Peak reserved on the first four optimizer steps: 43.40 / 43.70 (width), 40.90 / 40.98 (depth) and 42.89 / 42.51
    GiB (FFN + attention), against the 44.39 GiB the device reports.
  - All four sets per arm were evaluated on all of eval-set-1.
- Result (`results/study_completion.json`, COMPLETE, the registered decision formal in both modes; report
  `docs/stages/stage-1/single_operator_budget/REPORT.md`). Static fluid formal core, 570 items, 558 groups, both seeds
  pooled, Holm m = 3 per mode:
  - Thinking mode (primary) rejects all three pairs:
    - FFN + attention 32.72% − residual width 29.56%: +3.16 pp [+0.35, +6.03], p 0.031;
    - FFN + attention − depth 16.75%: +15.96 pp [+13.00, +19.01], p < 0.0001;
    - residual width − depth: +12.81 pp [+9.93, +15.68], p < 0.0001.
  - Non-thinking mode (second family, opened because the first rejected all three):
    - FFN + attention 29.82% − residual width 31.75%: −1.93 pp [−4.44, +0.54], p 0.160, NOT_DISTINGUISHED;
    - FFN + attention − depth 17.54%: +12.28 pp [+9.41, +15.25], p < 0.0001;
    - residual width − depth: +14.21 pp [+11.40, +17.14], p < 0.0001.
  - Both seeds agree in sign everywhere.
  - "At N ≤ 2, compress depth first" is not supported at this point under this recipe.
- Decision: the phase reached its terminal condition (the maintainer's 「……全部核验完成」).
  - The grant's `kinds.sob1_train.closed` is written by the agent on that condition, so `require_kind_open` refuses any
    further `sob1_train` session; `phase_2_closed` records the terminal state.
  - Money: $112.0621 of the $185.87 ceiling (expected $114.70). The unspent $73.8079 and the $1.00 reserve lapse.
    The project cap ($1,161.06) is unchanged.
  - Provider: balance $235.8108 → $123.7283 (−$112.0825, +$0.0204 against the records). Billed per pod: width
    $42.6850 (+$0.0079) and depth $31.6237 (+$0.0058); the FFN + attention pod's last day was still posting at
    14:03Z ($36.9745; `logs/budget/provider/runpod_billing_v2_2026-11-25T1403Z.json`). 0 pods, 0 volumes.
- Storage:
  - Residual width's and depth's four finals are on the dev box, verified file by file. Their relay copies were
    retired behind tombstones `relay_sob1_train_*` (the 2026-11-20 rotation decision).
  - FFN + attention's two finals stay on the relay by design (`589acf28…`, `64292e50…`; LFS sha256 checked).
  - Every session's evidence archive is on the dev box and the relay. All 48 save points were removed after their
    hand-off.
  - The three phase-1 initializations are kept until the maintainer reviews the report.
  - During arm 3, another project's Claude job filled `~/.claude/jobs/206b5fe3/tmp` (13 GB). On the maintainer's
    permission (「可以清理 ~/.claude/jobs/」) only that tmp was deleted, after checking that the job was idle there.
- Alternatives considered: none open; the protocol, the order and the placement were fixed before the grant.
- Risks: eval-set-1 is development-exposed. The width-vs-FFN + attention thinking-mode difference passes only at
  Holm's last step, and one point (N ≈ 2, one recipe) speaks only for its neighbourhood. The dev box holds the only
  copies of four finals.
- Revisit when: the maintainer reviews the report (a merge into `main` is the maintainer's), or a later round consumes
  these finals or initializations.

<!-- logs/budget/decisions.md lines 17356-17407 -->
## 2026-11-26 (UTC) — SOB1 $0 closeout round: what the intervals measure, the core changes declared, billing settled

- Context: the maintainer asked for a $0 repair and closeout of SOB1 on `research/reasoning-inheritance` before the
  next round and the merge are discussed. No paid resource was created and no scientific record was re-run. The
  preregistered rule, the formal verdicts and the raw results are unchanged.
- Decision:
  - **Reading of the result** (REPORT.md sections 1 and 5; README).
    - The group bootstrap resamples eval-set-1's independence groups, and the group sign-flip test flips the signs
      of their paired differences, with each arm's two trained checkpoints fixed. They measure the uncertainty from the items and groups given these two seeds'
      checkpoints, not training randomness.
    - More independent, undeveloped items would test generalization to other items; more training seeds would
      estimate training randomness and how stable the ranking is. The report had said the smallest effect needs "more
      independent items, not more seeds"; that sentence is replaced.
    - The two seeds agree in sign on every pair, which supports the direction but is limited evidence about training
      randomness.
    - Every conclusion is scoped to about 2.0B parameters, the registered initialization method, the one recovery
      recipe and the development-exposed eval-set-1. The next round's compression threshold and path are left to
      its design discussion.
  - **Core changes declared** (`tests/architecture/test_cuda_surface_preserved.py`, round `181f2d22`). Five core files
    changed after RI-LM1 without a declaration, so the check failed 16 times. The files are `operators/base.py`,
    `planning/fixed_path.py`, `operators/depth/causal_kl_greedy.py`, `statistics/contribution.py` and
    `training/train.py`:
    - the DEPTH search continuing from committed rounds;
    - per-round progress handed to the caller;
    - the greedy-record check;
    - the trainer's execution-only memory probe and OOM phase record.

    Each declaration names its implementing commits (`f56b72c0`, `8012d22e`), its tests and where it ran on CUDA.
    The DEPTH resume ran in SOB1 phase 1 at `b0bc53cb`; the memory probe ran in the six phase-2 units at `d72a9b46`,
    `1b368f1e` and `614e7e60`, whose bytes of these files equal the tree's. The historical 7027a8f4 binding is
    untouched.
  - **One implementation defect fixed:** the OOM record called the phase after the last micro-batch's backward
    "forward_loss or clip", which is wrong on a step the extra stream joins. That phase is now `extra_stream`, and
    the phase in progress is derived from the micro-batch index (regression in `tests/training/test_dual_stream.py`).
    SOB1 has no extra stream, so nothing it logged changes.
  - **Billing settled** (`logs/budget/provider/runpod_billing_v2_2026-11-25T1846Z.json`; the grant's
    `phase_2_closed.provider_settlement`):
    - per pod: $42.6850, $31.6237 and $37.7738 (the last pod's 2026-11-25 bucket had been posting at 14:03Z);
    - total $112.0825, equal to the balance drop, +$0.0204 against the booked $112.0621;
    - project: $1,086.2713 committed, $74.7887 under the $1,161.06 cap; balance $123.7283; 0 pods, 0 volumes;
    - the phase-2 grant's unused authorization stays void.
  - **Retention.** The six finals stay at their approved placement. The three phase-1 initializations are kept
    until the next round's plan is fixed, then decided by its explicit consumers. A read-only re-hash and relay
    listing found the registry, the retention records and the storage in agreement. The registry's `referenced_by`
    now matches a unit's identifying name rather than a generic one, so the three `init` directories no longer list
    README.md as a reference.
- Alternatives considered: rewriting the 2026-11-25 entry. Not done: that entry is not wrong, and this one records
  the clarification.
- Risks: unchanged from 2026-11-25 (a development-exposed set, two seeds, the smallest effect at Holm's last step, the
  only copies of four finals on the dev box).
- Revisit when: the maintainer has reviewed this closeout and decides the merge and the next round.

