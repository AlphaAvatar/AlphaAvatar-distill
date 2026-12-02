# reasoning_inheritance: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 16475-16496 -->
## 2026-11-13 (UTC) — RI-S1 opened: Stage 1 structural ablation (four untrained groups), its own grant

- Context: the maintainer's brief "开启新一轮推理继承研究" (research/reasoning-inheritance, base `50ed1a4f`): Stage 1
  structural ablation of the packed search's Top-1 -- T (teacher), D (depth pruning only), W (all non-depth
  compression only), DW (both) -- built from one frozen mapping, measured on `state_eval_hybrid@v3` and every unit of
  eval-set-1 in both modes; no recovery training, no full search; Stage 6 redefined as recurrent depth. "本消息授权完成
  上述 Stage 1 阶段所需的实现、GPU forward、评估和普通工程修复"; "为本轮建立独立的实验与资源记录，不能复用已关闭
  Research A grant ... 遵守真实硬上限".
- Decision: study RI-S1 (`scripts/stages/stage-1/reasoning_inheritance/launch.py`, `shared.study_engineering`), grant
  `approvals/stage1_reasoning_inheritance_grant.json`: ceiling $35.00 cumulative over every attempt (the project cap's
  remainder $35.3988, read live 2026-11-13T09:44Z, rounded down), $24.00 per session (the balance $38.41 then keeps
  about a week of the three volumes' storage at $1.75/day), L40S at no more than $1.09/h, one GPU, project cap $1,000
  unchanged. Study identity `cd84cc1d...` (design + frozen selection). T's evaluation is reused from
  `a_teacher_20261030_012648` (both archives and every unit's identity verified, rescored with the current scorer).
- Alternatives considered: reusing the closed Research A grant (forbidden by the brief and by `require_open`); a
  ceiling above the project remainder (needs the maintainer); one session at the full ceiling (would leave the balance
  about 2 days of volume storage).
- Risks: W and DW are untrained; if they generate to the 40,960-token context on most items, the full evaluation may
  not fit the ceiling. Finished units are kept (sealed parts, per-poll securing) and the remainder becomes a budget
  decision, never a reason to shorten the context or the set. The balance needs a top-up before a second session.
- Revisit when: the first session closes out (measured generation cost per group and mode).

<!-- logs/budget/decisions.md lines 16497-16516 -->
## 2026-11-14 (UTC) — RI-S1 complete: every unit measured in six attempts, $19.9554 of $35

- Context: RI-S1 (opened 2026-11-13, above). Attempts 1-5 ($8.3789) ended before the evaluation was complete: a
  setup refusal (the artifact was not in the session commit; repaired by a $0 precheck), then four sessions starved by
  a shared-runner defect -- vLLM V1's `abort_request` takes a list, the runners passed a bare id, and every
  degeneration-stopped request kept generating to the context. Records were taken at the stop, so no score anywhere
  changed; the fix is commit `30494d3b`.
- Decision: attempt 6 `ri_diagnosis_20261113_193508` (L40S, OC-AU-1, session commit `8f74bc94`, hard cap $23.36) took
  over the sealed parts and generated every remaining unit of D, W and DW in both modes; ALL_DONE 05:59Z, pod deleted
  06:02Z with the provider's confirmation, all-in $11.5765 (625.5 min). Study total $19.9554 of the $35.00 ceiling;
  $15.0446 unspent, no further session planned, the study left open for the maintainer to close.
- Result (`logs/stages/stage-1/reasoning_inheritance/analyses/structural_ablation.json`; REPORT.md): untrained, D
  (8 of 36 blocks removed) static fluid 89.6% -> 5.6% thinking, 68.9% -> 7.9% non-thinking, interactive episodes
  43.1% / 34.0% -> 0; W and DW answer no formal item correctly in either mode (floor-limited contrasts and
  interaction). eval-set-1 is development-exposed.
- Live 2026-11-14T06:07Z: balance $16.92, 0 pods, the three recorded volumes ($1.75/day, about 9.7 days). Project
  committed rises by this study's $19.9554 (cap $1,000 unchanged).
- Risks: the balance funds the volumes for under ten days; topping up or retiring a volume is the maintainer's.
- Revisit when: the maintainer decides the next round (REPORT.md section 11) or closes RI-S1.

<!-- logs/budget/decisions.md lines 16558-16573 -->
## 2026-11-14 (UTC) — RI-S1 closed: $19.9554 of $35; the unspent $15.0446 lapses

- Context: maintainer brief of 2026-11-14 (review of `09b48be9`), section 5: "关闭 RI-S1 study，记录累计实际费用 $19.9554、
  原上限 $35，未使用的 $15.0446 授权额度失效，不自动转给下一轮。" and "本条授权当前收尾、必要迁出和退役；下一轮研究先形成明确
  方案，不启动新的付费科学实验或恢复训练。"
- Decision: the grant `approvals/stage1_reasoning_inheritance_grant.json` carries a `closed` block (spent $19.9554 over
  six runs by `study_engineering.spent`, none unknown; unspent $15.0446 lapses, not carried, refunded or transferred;
  closeout cost $0). `study_engineering.require_open` refuses any issue or launch of RI-S1 from now on.
- Report corrections at the same time (REPORT.md section 12): failure types split by what the registered scorer read
  (no score changes), teacher reuse checked item by item, the abort repair's claim limited to the sealed records, the
  bootstrap grouping stated against the registration, wording on KL and on the floor tightened.
- Alternatives considered: keeping the study open for the next round (excluded: the next round needs its own plan,
  study and grant).
- Risks: none beyond the storage decision above.
- Revisit when: the maintainer approves the next round's plan (REPORT.md section 11).

<!-- logs/budget/decisions.md lines 16574-16618 -->
## 2026-11-14 (UTC) — RI-S1 review fixes: teacher prompt check, tombstone semantics, A-MIX relay copy retired, next-round plan revised

- Context: maintainer review of `b191d555` (2026-11-14): "本条授权范围是：$0 工程修正、已有证据核对、符合既有退役规则的遗留权重清理，
  以及下一轮方案修订。RI-S1 保持 CLOSED，原未使用额度继续失效；下一轮付费实验、恢复训练和合入 main 另行决定。"
- Decision:
  - Teacher reuse: a prompt field absent or invalid on either side is "not recorded", never equal (`False` is a
    value); prompt fields and prompt content identity are reported apart. The non-fluid units' content identity is
    derived from the construction path (same registered item files, staging and rendering statements at the teacher's
    session commit `f93d83a7` and this round's `8f74bc94`) and the registered items rendered on the dev box with the
    teacher's verified tokenizer, and is stated as derived, not compared; the fluid unit's is verified from its text.
    The historical records hold no prompt text or ids for the non-fluid units; that limit stays and is not a reason to
    regenerate the teacher.
  - Tombstones: `deterministic_reconstruction_possible` means a rebuild verified to give back the same bytes; the
    recipe's kind (retrain / rebuild / copy) and any same-hash copy are recorded apart (`retire_artifact.py`,
    `retire_eligible_checkpoints.py`). This round's twelve entries corrected in place with the old value kept; the 32
    earlier entries that read true with a retrain recipe are listed in the file's `field_semantics_20261114`, not
    rewritten.
  - A-MIX-6cat-sr-s20260801's relay copy (`9370c470...`, 2.22 GiB) retired under AGENTS.md 2.5 after an object-level
    consumer audit (no code reader, no launcher declaring it, no registry protection, Research A closed). "Outside the
    decision" was never a reason to keep it.
  - REPORT.md section 11 rewritten as the next round's plan: layer merging at D's fixed structure (28 blocks, 3.215B),
    D the direct-deletion control, M-avg (direct parameter averaging) and M-act (aligned, activation-weighted) fixed in
    advance with the decision rule; no state-metric gate before generation; the common-budget depth-against-width
    study separate and not a prerequisite; estimated $5-9 on one L40S. It authorizes nothing.
- Alternatives considered: regenerating the teacher's evaluation to record prompt ids (excluded by the brief: the
  derivation and its limit are stated instead); keeping the A-MIX copy as "outside the decision" (no consumer).
- Risks: the non-fluid content identity rests on the commits that ran, not on recorded prompts. The relay still holds
  29 weight files (46.63 GiB) of earlier rounds that were not audited object by object here.
- Revisit when: the maintainer decides the next round's plan and grant, or a retirement pass over the remaining relay
  weights.
- Done (2026-11-14, $0, no pod):
  - `teacher_reuse.py` -> `analyses/teacher_reuse.json` (schema v2): both modes reusable, every check passed; every
    non-fluid unit's recorded prompt fields equal the dev-box rendering of the registered items (T, D, W and DW); no
    field missing; the rescored reports' content digests unchanged. Regression
    `scripts/stages/stage-1/reasoning_inheritance/tests/test_teacher_reuse.py`.
  - Tombstone `relay_20261114_stage3_sr_A-MIX-6cat-sr-s20260801` written 13:10:02Z; the path removed (relay commit
    `92f9f4fc`) and the LFS object permanently deleted 13:10:37Z; read back: oid gone, path not in HEAD, configs kept;
    relay LFS 71,278,955,715 -> 68,894,720,747 bytes. Registry rebuilt (relay 1,694 files, 64.96 GiB).
  - Scope, exactly: RI-S1's D, W and DW relay weight copies are gone (`relay_20261114_ri_s1_*`), and so is every copy
    of Research A's eight Stage-3 students. Still on the relay: 29 weight files of earlier rounds (Stage-0
    calibration-volume finalists 13, E1 scaling 6, Stage-3 s1/s2 5, the 0.6B initialization 2, permanent controls 2, a
    D3 product 1), not audited here.
  - REPORT.md: GSM8K (D, non-thinking: 49 / 49 / 1 / 1 over 100 items), the bootstrap's "every" (11 of 12), sections 10
    and 11, corrections in section 12; LITERATURE.md: LaCo, Verma et al., MKA.

<!-- logs/budget/decisions.md lines 16619-16675 -->
## 2026-11-14 (UTC) — Third review: M-act re-stated, literature corrected, the decision rule executable, the retirement tool's copy check repaired, 24 relay weights retired, RI-LM1 prepared

- Context: maintainer review of `bf577e3d` (2026-11-14 UTC): "下一轮继续按固定 D 结构的 D / M-avg / M-act 三组推进准备 …
  本轮免费准备和符合常设条件的退役自主完成。付费启动及合入 main 仍按各自明确授权执行。" Six items: M-act's
  interpretation, the Verma et al. correspondence, an executable statistical rule, numerical boundaries, the
  retirement tool's copy verification and the remaining relay weights, and the next round prepared to the launch
  point.
- Decision:
  - M-act: the claim that weights summing to 1 keep one block's output scale is withdrawn (convex weights guarantee
    neither the output scale nor the span's cumulative update). M-act stays a heuristic to be tested; the attention,
    FFN and whole-span update norms and normalized reconstruction errors on the calibration positions are diagnostics
    only. No fit, training or candidate added.
  - Literature: Verma et al. v2 §3.3 ties the averaged parameters and keeps every original FF execution; this round
    removes the absorbed blocks from execution. Their Appendix A already treats SwiGLU (the gated product as the
    feature) and the main text includes OLMo-7B; the parameter-sharing scheme is recorded as Stage 6 related work.
  - Decision rule: a two-sided paired sign-flip test over the 558 independence groups of the 570 static items (708 is
    the whole fluid unit's), Holm over the two candidates, the group-bootstrap percentile interval reported apart as an
    unadjusted effect interval; rule-family intervals supplementary (`layer_merge_analysis.py`).
  - Numerics: fixed rules for zero variance, zero importance denominators and assignment ties; positions stated
    exactly; streaming float64 sums; fold and permutation forward equivalence (float32, 1e-4 of the block's update);
    the 22 unchanged blocks bit for bit against D's per-tensor digests; no instance value in `src/aadistill`.
  - Retirement: `retire_artifact.py` verifies every declared same-hash copy (exists; complete, member by member;
    outside the deletion scope, a hard link and the same repository's LFS object included; a remote copy by the
    object the hub serves) and refuses a verified rebuild without a recipe; it can retire one relay object.
  - D and W: a byte-identical rebuild is not yet verified (built once, never compared), not shown impossible.
- Alternatives considered: scipy for the assignment (not in the pinned environment; a dependency is the maintainer's
  to add), so the same algorithm is implemented in torch and checked against brute force; subsampling the statistics
  positions (unnecessary: ~350 TFLOP of cross products, minutes on an L40S); copying the candidates to the dev box
  (15 GB free on a shared disk; the relay copy is durable).
- Risks: M-act's attention alignment and importance weights are untested heuristics; the paired comparison resolves
  about 3 pp at D's 5.6%; the dev box still holds the only copy of D, W and DW.
- Revisit when: the maintainer decides RI-LM1's grant, or a later round needs a retired weight.
- Done (2026-11-14 UTC, $0, no pod, no GPU):
  - `retire_artifact.py` (`verify_copies`, relay-object mode, the recipe rule) with regressions in
    `tests/docs/test_storage_inventory.py`; a mutation that skips a missing copy fails them.
  - Relay audit (`audit_relay_weights.py` -> `logs/maintenance/inventories/relay_weight_audit_20261114.json`, reviewed
    dispositions `relay_weight_dispositions_20261114.json`): 30 weight files; 24 retired under AGENTS.md 2.5 -- six E1
    scaling students, twelve Stage-0 calibration-volume finalists, the D3 structural product, five early Stage-3
    recoveries (38.86 GiB; tombstones `relay_20261114_*`, each written before its deletion and read back) -- and six
    kept with their uses: the 0.6B initialization and its random-initialization control, the two permanent controls
    (all protected), D4-Augmented's D4 Top-1 (the independent-gated proposal is pending; Research B's selection), RI-S1's
    mapping. Relay LFS 64.16 -> 25.30 GiB; registry rebuilt (relay 1,670 files).
  - D/W tombstones carry `byte_identical_reconstruction_note_20261114` ("not yet verified").
  - RI-LM1 prepared: `configs/stages/stage-1/reasoning_inheritance/layer_merge/` (design, D's 310 tensor digests,
    artifact spec), `src/aadistill/initialization/planning/layer_merge.py` (generic), `layer_merge.py`,
    `layer_merge_driver.py`, `layer_merge_launch.py`, `layer_merge_analysis.py`, the setup branch
    `stage1_layer_merge`, the proposal `plans/layer_merge_proposal.json` (ceiling $13.00 for sessions, $1.00 teardown
    reserve outside it, $11.00 per session, $2.00 smallest useful attempt, BUDGET_EXHAUSTED terminal state; RI-S1's
    lapsed $15.0446 funds nothing). Live position 2026-11-14T20:57Z: $963.24 of $1,000 committed, balance $16.63.
  - Record dates: the first records of this round carried 2026-11-15 (the +08:00 clock) and were corrected to UTC.
  - $0 dry run (2026-11-14T21:08Z, session commit `67c87938`): `issue --dry-run` passed every funding check;
    `launch --dry-run` priced 510 min / $9.27 expected, hard deadline 582 min / $10.57, all-in $10.80 inside
    $11.00, and passed every gate up to the two a real launch adds (the artifact committed as the session
    commit, the bundle staged); the reserve and relay-room gates pass directly (12.04 GiB admitted).
- Not done, by the brief: no paid launch, no grant written, no merge into `main`, no volume, no upload of historical
  weights, no rebuild of D or W.

<!-- logs/budget/decisions.md lines 16676-16721 -->
## 2026-11-15 (UTC) — Fourth review: Holm over both registered comparisons, per-candidate durability, capability sealing, reuse by identity, centered Pearson moments, candidates kept as D + delta

- Context: the maintainer reviewed `d9a429f8` (direction unchanged: D / M-avg / M-act at D's structure, state
  evaluation diagnostic only, both candidates generated in full; the 24 relay retirements accepted) and asked for
  these fixes before any launch, autonomously and at $0; not a grant, not a merge. Quoted: "按已登记的两个主比较执行；
  两候选主单元未完整完成时，只报告描述性结果，不给正式 BETTER/WORSE 判定"; "每个候选独立完成构建、保存、验证、转存与登记后，
  再进入下一候选"; "完整单元写出后立即原子封存，不等待下一单元的 summary"; "不要用整个 commit 必须相同来强迫重建";
  "用中心化协方差和稳定的跨批累积处理……不要用提高阈值或 clamp 掩盖问题"; "新 checkpoint 不能默认长期只留 relay";
  "第二个完整 $11 session 若超过累计上限，需要调整 grant，充值本身不能解除上限。当前仍不签发 grant".
- Decision (implemented):
  - Analysis: Holm over the two registered comparisons, m = 2 always; verdicts only when both primary units cover the
    570 registered items (count and sha256 `40293ab1...` pinned in the design, derived from the eval set and its
    masks); otherwise `descriptive_only` for a measured candidate and `not_measured` for the other. D's records must
    cover the 570.
  - Driver: one candidate at a time -- build, save, span-block delta, reconstruction (D rebuilt + the delta file ->
    the candidate's artifact digest), relay copy re-hashed, `records/candidates/<g>.json` durable -- then the next.
    Every product carries an identity (teacher; calibration data, packing, positions; statistics and merge method
    and the syntax trees of the code computing them; D; artifact digests; evaluation protocol) and is reused only
    under this attempt's; another identity is superseded with its reason, never deleted.
  - Capability: the runner writes a unit's generations, then its summary, atomically, and streams finished samples
    (`--stream-completed`, additive); the driver seals a unit at its own summary and seals streamed samples; a later
    attempt takes sealed samples by id and seed and generates only the missing ones. Protocol and scorer unchanged.
  - Numerics: Pearson from centered float64 moments merged by Chan, Golub and LeVeque's update (float32 centered
    product at full precision, TF32 refused, exact rounding correction); non-finite inputs and correlations refused,
    |r| > 1 + 1e-3 refused, nothing clamped; a bf16-exact 1000 +/- 4 feature is the regression. Equivalence checks
    fail on any non-finite error.
  - Storage: candidates kept on the dev box as D (protected; its registry entry and local record name the dependency)
    plus each pulled 1.13 GiB delta (`layer_merge_launch.py retain`); the relay-room check asks for the two deltas.
  - Budget statement corrected: the $16.63 balance covers $13.00 + $1.00; after a full session at the expected $9.27
    the ceiling leaves $3.73, so a second $11.00 session needs a changed grant, not a top-up.
  - `retire_artifact.py`: a directory copy whose member links (hard or symbolic) to any file of the target is refused.
- Alternatives considered: per-unit runner invocations for capability (an engine start per unit, ~10 units); keeping
  full checkpoints on the dev box (12.9 GB of 15 GB free); keying reuse to the commit (rebuilds on any edit); a
  manually bumped method version (forgettable) instead of the code's syntax trees.
- Risks: the capability runner's source digest moves (no record pins it; comparisons check protocol fields); D's
  dev-box copy is now also the base of both candidates' local copies; the span-block delta is restored on the pod
  from D rebuilt off the teacher, so a change in that rebuild would refuse the restore (the candidate is then rebuilt
  from the kept statistics).
- Revisit when: the maintainer decides RI-LM1's grant.
- Done (2026-11-15 UTC, $0, no pod, no GPU): code, design, proposal text, REPORT.md section 11 and section 12's
  fourth review, README, the checkpoint registry's D entry, `storage/local_checkpoints.json`; regressions in
  `scripts/stages/stage-1/reasoning_inheritance/tests/test_layer_merge.py`, `tests/initialization/test_layer_merge.py`,
  `tests/docs/test_storage_inventory.py`. The analysis on D's real records: D as both candidates `formal`, delta 0,
  p 1; D as one `descriptive_only`.
- Not done, by the brief: no grant, no paid launch, no merge into `main`, no new GPU canary, no historical re-audit.

<!-- logs/budget/decisions.md lines 16722-16739 -->
## 2026-11-15 (UTC) — Maintainer: RI-LM1 granted on the proposal's terms; three pre-launch fixes

- Context: review of `34b0fd3a` accepted Holm, Pearson, capability streaming and resume, and the D + delta local
  storage. Quoted: "批准 RI-LM1 按现有草案执行：全部 session 累计上限 $13.00；另留 $1.00 关闭资源预留，总额 $14.00；单
  session 硬上限 $11.00；使用单张 L40S，遵循当前价格与项目总预算约束；不转用 RI-S1 已失效的额度，不自动充值或提高预算。"
  Before the launch, three fixes; after them "即可在本条授权范围内签发 grant 和启动". Not a merge into `main`.
- Decision: the grant `logs/budget/approvals/stage1_layer_merge_grant.json` (written from the proposal at
  `c9cac11f`: sessions $13.00 cumulative, $1.00 teardown reserve outside it, $14.00 in all, $11.00 per session, $2.00
  smallest useful attempt, one L40S at no more than $1.09/h). Fixed first (`c9cac11f`): a failed fold/permutation
  check is never reused (`passed_checks`); a built, verified, not yet durable delta crosses attempts (`carried_deltas`,
  `resume_archive`, `take_over(subdirs)`); a restored delta is renamed into its recorded path (`fetch_delta`).
- Terminal duties set by the maintainer: local retention verified (D the protected base, each candidate's delta
  checked); after the study's terminal state and that verification, the relay's weight deltas of this round are
  retired (statistics, evaluation evidence and deletion records kept); teardown, cost reconciliation, report.
- Stop only for: all registered work done; the budget exhausted or too small for a useful recovery attempt; a real
  blocker outside this authorization. An incomplete primary comparison gets no formal verdict.
- Revisit when: the study reaches a terminal state.

<!-- logs/budget/decisions.md lines 16740-16765 -->
## 2026-11-15 (UTC) — RI-LM1 executed and CLOSED: both training-free merges are WORSE than deletion; $4.0989 of $13

- Context: the grant above; two attempts on one L40S at $1.09/h.
- Result (registered rule, `logs/stages/stage-1/reasoning_inheritance/analyses/layer_merge.json`): thinking-mode
  static fluid formal core, 570 registered items in 558 groups, paired with D's sealed records: M-avg 0/570 (0.00%),
  M-act 2/570 (0.35%), D 32/570 (5.61%); delta -5.61 pp and -5.26 pp; group sign-flip p 1.0e-5 each, Holm over the
  two registered comparisons 2.0e-5 each; both WORSE (formal: both primary units complete). Unadjusted group-bootstrap
  intervals [-7.58, -3.82] and [-7.23, -3.48] pp. Non-thinking mode (D 7.89%, M-avg 0.00%, M-act 1.58%), the
  interactive episodes and every supporting unit point the same way (descriptive). Diagnostics: in every span D's
  kept block reproduces the teacher span's update more closely than either merge (normalized error D 0.06-0.55,
  M-act 0.50-0.76, M-avg 0.78-0.97); state KL D 0.647 < M-act 0.733 < M-avg 1.067.
- Runs: `ri_merge_20261115_103303` ($0.2147, RUN_FAILED: the configuration check compared a canonical-JSON hash with
  a file hash; fixed in `config_against_d`, regression added, design untouched) and `ri_merge_20261115_104816`
  ($3.8842, ALL_DONE, every unit). Provider balance $16.6313 -> $12.5693 (-$4.0620) against $4.0989 booked; no pod,
  no volume.
- Terminal duties: local retention verified (`storage/layer_merge_local.json`: D the protected base; each delta
  re-hashed and its 66 span tensors equal to the pod's digests; hard-linked, one physical copy); evidence archived to
  the relay and re-hashed (`durable/stage1_reasoning_inheritance/layer_merge/evidence/ri_merge_20261115_104816/
  d8b200f2dd71eb56/evidence.tgz`); the two relay deltas retired (`relay_20261115_rilm1_{M-avg,M-act}_delta`,
  `byte_identical_duplicate` against the verified dev-box copies; LFS objects read back absent); the statistics kept
  on the relay; the checkpoint registry rebuilt; the grant's `closed` block written (unspent $8.9011 and the $1.00
  reserve lapse).
- Not done: no merge into `main` (the maintainer's); no follow-up study.
- Revisit when: the maintainer decides what follows (Stage 3 learned fusion, Stage 6 recurrent depth, or the
  separate depth/width study).

