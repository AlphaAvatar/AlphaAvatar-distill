# depth_merge: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 17408-17449 -->
## 2026-11-26 (UTC) — Forward baseline v3: the width stream weighting declared; SOB1's FFN + attention finals moved to the dev box (maintainer's third DMR1 brief)

- Context: the maintainer's review of `d92f48f8` (brief dated 2026-11-27) found that the core no longer holds the
  residual-width projection's 9 / 1 / 8 stream weighting, but the default entry for new work did not pass one: the
  selected forward baseline (v2) declared none, `shared.forward_baseline.session_terms` carried none, the packed
  search's `SearchConfig` received none, and `width.global_pca_v0.apply` refused only after its statistics pass. It
  also authorized storage option a for DMR1 variant 1's chain, which was 8.28 GiB short on the relay.
- Decision:
  - **Forward baseline v3** (`configs/shared/baselines/initialization_forward_baseline_v3.json`, selected; v2
    superseded and still sha256-bound for replays):
    - v2's method unchanged (operators, signatures, positions, support, KL references, search, ranking, forward
      context, execution), plus `method.operator_configs`: `width.global_pca_v0` gets the historical recipe
      `endpoints_9_1_8_v0`, its source inline — the same values the core used to hold;
    - the declaration enters the width operator's hashed config, so v3 width invocations have new config hashes;
      the version changes with them (the brief: 「新配置身份需要版本变化时，建立新的版本化绑定；使用既有配方数值，不借此改变初始化方法」).
  - **Who reads which version:**
    - new searches built from `session_terms` pass its `operator_configs` as `SearchConfig.operator_configs`;
    - the packed full search pins v2, because its journal and every session built on it are v2's (TPI1, SOB1,
      DMR1's statistics session). Their identities and derived config hashes are unchanged;
    - a v2 replay still derives its recorded width hash, but cannot apply width; no closed v2 search is re-run.
  - **Refusal before compute:** an implementation's `required_config` (width and the composite: `stream_weighting`)
    is refused when undeclared:
    - by a search, when its root is known and before the first forward;
    - by a fixed path, before its root is loaded;
    - by the operator, before its statistics pass (a malformed declaration too).
  - **Storage option a, executed:** SOB1 `ffn_attention`'s two fp32 finals (seeds 20260726 and 20260801) were
    fetched to `~/aad-artifacts/stage1_single_operator_budget/`. Each file was re-hashed on the disk and read back,
    and the retention record updated. Each relay copy was then tombstoned and removed, and confirmed absent
    (`scripts/maintenance/consolidation/relocate_relay_finals.py`). SOB1's design keeps its historical placement;
    its readers honour the recorded relocation.
- Alternatives considered:
  - keeping v2 selected and passing the recipe from each caller: rejected, because the default entry is the record,
    and a term every new search needs belongs to the method;
  - letting the packed search float to v3: rejected, because that would change the identity of a completed search
    and of the sessions built on it;
  - buying storage (option b): not chosen by the maintainer.
- Risks:
  - the 9 / 1 / 8 weighting was measured once, for the 0.6B geometry (2026-07-14), and not re-validated for the
    hybrid teacher;
  - the dev box now holds the only copies of all six SOB1 finals, on a disk shared with another project.
- Revisit when: a new initialization search is designed (it reads v3), or the dev box's disk changes.

<!-- logs/budget/decisions.md lines 17450-17475 -->
## 2026-11-27 (UTC) — DMR1 variant 1 authorized and executed: two grants, the build in two attempts

- Context: the maintainer's independent review of `6e3ee3a7` accepted the third repair round, asked for two
  non-blocking fixes (the init record's top-level method; the search's pre-forward config check for operators that
  never apply) and authorized variant 1's two kinds, with V2 / V3 and their GPU engine validation explicitly not
  authorized.
- Decision:
  - grants written by `launch.py grant` from the reviewed proposals, unchanged but for the decision:
    `dmr1_merge_build` $5.43 and `dmr1_merge_train` $64.46, each cumulative over its attempts, each + $1.00 teardown
    reserve ($71.89 total), under the unchanged $1,161.06 project cap;
  - the build ran twice. Attempt 1 (`dmr1_merge_build_20261127_081622`, $0.2048) ran out of the L40S's memory in
    the statistics pass, an engineering failure before any science; the collector was made span-major with
    bitwise-equal statistics. Attempt 2 (`dmr1_merge_build_20261127_083526`, $1.4043) completed: the init and its
    statistics are durable on the relay. Two dev-box identity checks were corrected to derive the pod's identity (the
    build device; `ast.dump`'s form across Python versions); no product changed;
  - the training plan was derived from the committed init record and the training session launched under the
    second grant.
- Alternatives considered: an A100 for the build (refused: the L40S fits once the collector streams by span; AGENTS.md
  P8.2 and the card rule); raising the build's driver bound (not needed: 210 min against 95 expected, within the
  envelope after attempt 1).
- Expected upside: C1 (the alpha-merged init vs deletion at the same structure and recovery) measured on
  eval-set-1's static fluid core in both modes.
- Risks: the merged init starts far from the teacher (state KL 7.20 vs 3.47; a diagnostic only); two seeds; eval-set-1
  is development-exposed.
- Revisit when: the training session closes (its completion, C1, the report).

<!-- logs/budget/decisions.md lines 17476-17507 -->
## 2026-11-27 (UTC) — DMR1 V1 training attempt 1 ended by the launcher's poll limit; seed 1 resumes from its save point

- Context: `dmr1_merge_train_20261127_095843` (one L40S, $1.09/h) trained V1 seed 20260726 to step 7,310 of 9,701
  and was then torn down by its own launcher at 605.6 min: `polling ended: POLL_LIMIT`. The plan's hard bound was
  3,420 min. The shared study launcher (`study_engineering.build_parser`) gave `--poll-limit-min` a fixed default of
  600 min, and the launch did not set it. Phase B met the same failure on 2026-08-27 and fixed it in its own launcher
  only (`poll_lifetime_gate`), so the shared launcher never received the fix. The launcher secured the evidence,
  the provider confirmed the pod gone, and the closeout recorded the attempt INCOMPLETE ($11.2083 all-in). No final
  exists and no evaluation started. Seed 1's last durable save point is step 6,624 (model + trainer state, uploaded,
  downloaded again and re-hashed: `savepoints.json`); steps 6,625–7,310 (~57 min) are lost.
- Decision:
  - an engineering failure inside the granted envelope, repaired in the shared core rather than per launcher:
    `session_runner.poll_lifetime` derives an unset limit from the priced plan's hard bound plus two poll intervals,
    and refuses at $0, before any provider resource exists, a given limit that would end polling before the pod's hard
    bound. `--poll-limit-min` now defaults to unset in the shared parser. Regression: `tests/infrastructure/test_poll_lifetime.py`;
  - attempt 2 resumes seed 1 from step 6,624 through the registered state machine (SOB1 phase 2: the latest
    verified save point is restored with its optimizer, scheduler, RNG and data position; a unit with no final is
    trained, never retrained from step 0), then trains and evaluates seed 2. It is the same frozen unit and seed
    under the same protocol, one replacement endpoint, with no pooling and no measurement repeated;
  - attempt 2's bound uses the proposal's own term model (`proposal.train_session`):
    - seed 1: 3,077 steps at 7.241 s, the save point's restore at the bound download rate, the rest of seed 1's
      copies, and its evaluation;
    - seed 2: everything;
    - total 2,575.8 driver minutes, a hard cap of $51.97 (expected $22.86);
    - the kind's envelope leaves $53.2517, so with the $1.00 reserve this fits.
- Alternatives considered: retraining seed 1 from step 0 (refused: it repeats 9 h of paid training that the design's
  save points exist to keep); asking for more budget (not needed).
- Risks: seed 1's endpoint comes from a resumed run (resume identity checked by the trainer); kernel
  nondeterminism means the resumed steps are not bitwise those an uninterrupted run would take; the cap leaves
  $0.28 of margin, so a third attempt is not fundable without a new decision.
- Revisit when: attempt 2 closes.

<!-- logs/budget/decisions.md lines 17508-17535 -->
## 2026-11-28 (UTC) — DMR1 V1 stopped by the maintainer during seed 2; seed 1 reported descriptively

- Context: training attempt 2 (`dmr1_merge_train_20261127_201532`, one L40S, $1.09/h) resumed seed 20260726 from
  its step-6,624 save point, trained it to step 9,701 (final `ed0ee3e1...`, durable on the relay) and evaluated
  eval-set-1 in both modes. The maintainer's seed-1 stop rule (`plans/seed1_stop_rule.json`, fixed before any seed-1
  result) read CONTINUE at seed 2's start. Thinking mode was −3.86 pp (V1 12.28% vs depth-only 16.14%), with a 95%
  group-bootstrap interval of [−6.79, −0.87], above the −5.0 pp line. Non-thinking mode is reported and not in the
  rule: −5.44 pp [−8.39, −2.46] (`runs/.../evidence/seed1_stop_check.json`). Seed 2 trained. The maintainer read the
  result and asked to stop ("先停下来"). The driver's process group was ended at 10:00 UTC with seed 2 at step 6,590
  of 9,701. The launcher waited its 900 s grace (DRIVER_UNKNOWN), secured the evidence and deleted the pod; the
  provider confirmed it gone and the account holds no pod and no volume. Closeout INCOMPLETE, $15.5639 all-in
  (`closeout/outcome.json`).
- Decision:
  - V1 is not completed. C1 has one seed and stays descriptive only, with no test and no verdict. The two-seed
    comparison does not run;
  - the products are kept as they are, and nothing is deleted:
    - seed 1's final (7.46 GiB) on the relay;
    - seed 2's latest verified save point, step 5,520 (19.50 GiB: model + trainer state), on the relay;
    - the secured evidence on the dev box;
  - the training kind has spent $26.7722 of $64.46 over two attempts and the build kind $1.6091 of $5.43. Neither
    grant is used again without the maintainer's decision.
- Alternatives considered: continuing seed 2 to completion (about $6 more at the stop; the maintainer chose not to).
  Resuming it later from step 5,520 stays possible under the registered resume contract, as a maintainer decision.
- Risks: one seed is limited evidence about training randomness; eval-set-1 is development-exposed. Seed 2's
  validation CE gap to depth-only (+0.090 at step 6,060) tracked seed 1's (+0.091 at the same step, +0.099 final), so
  the training-time diagnostic points the same way, but it is not a score.
- Revisit when: the maintainer reviews V1 (resume seed 2, close V1 as one seed, or retire its relay bytes).

<!-- logs/budget/decisions.md lines 17585-17619 -->
## 2026-11-28 (UTC) — DMR1's stage corrected: Stage 1 research with Stage 3 recovery; Stage 6 clarified (maintainer)

- Context: the V2 revision kept DMR1's variants 2 and 3 under `stage-6` (execution stage `stage6_recurrent_depth`),
  following AGENTS.md 4.8 as worded on 2026-11-13 ("the study of recurrent forward execution ... and the training
  such a student needs"). The maintainer corrected this:
  - all three DMR1 variants are Stage 1 research on structural initialization and reasoning inheritance;
  - each starts from a teacher-derived student before any recovery;
  - the training that tests them is Stage 3 recovery;
  - Stage 6 starts from the model Stage 5 completes, and has no experiment yet.
- Decision:
  - **AGENTS.md 4.8.** It keeps its generic name ("Recurrent depth: shared-parameter repeated execution"; the README
    is unchanged, at the maintainer's request). A 2026-11-28 clarification adds the starting point (the Stage-5
    model) and the boundary: recurrent structural initializations recovered by Stage 3 are Stage 1. Status: NOT
    STARTED. The maintainer's references (HRM-Text notes and paper) are queued, not adopted as a design. P19's
    Stage-6 row says such Stage-1 studies train under Stage 3's rule;
  - **The moves.** `configs|scripts|docs|logs/stages/stage-6/depth_recurrence` → `.../stage-1/depth_recurrence` by
    `git mv`, content unchanged at the move (`logs/maintenance/source-relocations/dmr1-stage-correction/v1`). The
    old paths are mapped in `logs/index.json :: historical_paths.map`. V1's run records and its design keep the old
    paths verbatim;
  - **The design.** It becomes `aadistill.stage1.depth_recurrence.design/v1`, stage 1, execution stage
    `stage3_recovery`. `config.stage` is no longer a changed field: V2's units keep SOB1's `stage3_recovery`. The
    relay root is `durable/stage1_depth_recurrence` (nothing was ever written under the stage-6 one);
  - **The derived records.** The init records, plans, proposal and storage plan were regenerated. The execution
    identities are unchanged (KEPT `c09176af…`, MERGED `ccdc8f5e…`) and so are the weights, the bases and their
    relay copies;
  - **The attribution.** The stage attribution moves the experiment to Stage 1 and drops the Stage-6 definition:
    no stage-6 directory remains, since a stage exists only with evidence;
  - **What does not change:** the two V2 conditions, the seed, the recurrent schedule, the losses and the budget
    terms.
- Alternatives considered: keeping a `stage-6/README.md` placeholder. It is refused by the repository's own rule (P2,
  `test_every_stage_present_has_repository_evidence`); the stage-level definition lives in AGENTS.md 4.8.
- Risks: records written between 2026-11-13 and 2026-11-28 still say "Stage 6" for DMR1. AGENTS.md 4.8's history
  note and the path map state the current reading.
- Revisit when: Stage 6 is designed, from a Stage-5-complete model.

<!-- logs/budget/decisions.md lines 17679-17716 -->
## 2026-11-28 (UTC) — DMR1 v1-new registered beside V1 and prepared at $0; one seed per condition becomes the default

- Context: the maintainer's brief of 2026-11-28:
  - register v1-new beside V1, keeping V1's design, results and identity: SOB1's depth selection, with each run of
    three or more removed layers merged into a NEW layer after the unchanged kept layer (shorter runs merged as in
    V1), the alpha formula kept;
  - compare it only with the same-seed SOB1 depth-only and V1 (reused), with no matched control;
  - make one seed per condition the default for later depth-initialization experiments;
  - keep V2's plans as they are;
  - no top-up for now; $0 only.
- Decision:
  - **The rule, in core:** `layer_merge.groups_from_kept_blocks` (separate_run_min 3 from
    `configs/stages/stage-1/depth_merge/split.json`).
  - **The instance:** `split.py` (groups, config, parameter count, candidate). 18 layers and 2,205,713,408
    parameters, counted on the meta device.
  - **The design:** `split_design.json`, V1's design outside the keys `split.CHANGED` names.
  - **Identity:** its own build identity (the groups, the derived config, the candidate code, the V1 init reused).
  - **The chain:** two kinds, `dmr1_split_build` and `dmr1_split_train`, on V1's launcher; their proposals are at
    `logs/stages/stage-1/depth_merge/plans/proposal_dmr1_split_{build,train}.json`.
  - **The comparisons:** descriptive X1 and X2 (`analysis.py split`).
  - **The seed rule:** AGENTS.md 4.3 "One seed per condition by default"; the design's `training.single_seed`,
    copied into the plan by `plan.py`, which refuses a second seed under it.
  - **Recommended order:** v1-new first, then V2-D, then V2-M (`plans/programme_budget.json`,
    `plans/programme_storage_plan.json`).
- Alternatives considered:
  - replacing V2-M's init with v1-new's: refused by the brief;
  - a matched 18-layer control or a 36 -> 18 search: not this round (the maintainer);
  - V2 first: it needs a project-cap raise before anything runs, and v1-new's build is then 9.76 GiB short of relay.
- Expected upside: a quick, cap-fitting reading of whether giving long removed runs a layer of their own does better
  than deletion and V1's merge.
- Risks:
  - **Not parameter-matched:** 18 layers / 2.206B against 16 / 2.004B, so a difference is the whole scheme's.
  - **Memory:** HIGH out-of-memory risk on the L40S (estimated about 42.4 GiB allocated).
  - **Storage:** no order fits all four sessions without freeing about 6 GiB of finished objects.
  - **Evidence:** single-seed results are exploratory.
- Revisit when: the maintainer has reviewed it (the order, the two grants, the storage decision before V2-M).


<!-- logs/budget/decisions.md lines 17717-17769 -->
## 2026-11-29 (UTC) — DMR1 v1-new built, trained in full and evaluated under the maintainer's two grants; READY_FOR_REVIEW

- Context: the maintainer's brief of 2026-11-29:
  - finish v1-new's build, its single-seed full recovery, its evaluation and its closeout, then hand it over;
  - V2-D, V2-M and V3 deferred; not merged into `main`;
  - first fix the final's placement in `split.design_doc()`;
  - grants `dmr1_split_build` (cap $4.30, reserve $1.00) and `dmr1_split_train` (cap $35.94, reserve $1.00):
    at most $42.24, expected $19.69;
  - the project cap stays $1,161.06: no raise, no top-up;
  - the single L40S; on a real out-of-memory error, protocol-neutral memory measures only; no change of card
    authorized;
  - keep v1-new's init, final and evaluation evidence; retire nothing for V2; start no V2.
- Decision / what was done (review report `docs/stages/stage-1/reasoning_inheritance/DMR1_REVIEW.md` section 0X):
  - **The placement** (`c90e6417`, $0). The design generates `phase_2_finals.placement = {depth_merge_split: relay}`.
    The design and the proposals' `design_sha256` were regenerated; V1's design is unchanged. A regression runs a
    complete v1-new session through the real closeout: COMPLETE, final on the relay, nothing downloaded.
  - **The grants** (`24960c40`), as briefed.
  - **The build** (`dmr1_split_build_20261128_171251`, first attempt): $0.6693, 36.2 min, COMPLETE. The init
    (`model.safetensors` `1d556a8d...`, 18 layers, 2,205,713,408 parameters) is durable on the relay; every
    provenance check holds.
  - **Training attempt 1** (`dmr1_split_train_20261128_180923`): $0.1779, 9.6 min, INCOMPLETE. A measured
    out-of-memory error in step 2's optimizer step: step 1 peaked at 43.01 of 44.39 GiB, including about 6.8 GiB of
    AdamW multi-tensor temporaries. Nothing trained survived.
  - **The repair** (`3c587030`). The design's `training.memory.on_oom` optimizer-step rule: expandable segments
    plus AdamW `foreach=False` (the same update). It is a deviation of execution in
    `configs/stages/stage-1/depth_merge/execution.json`, bound by the next authorization and outside the config
    hash. The context, data, steps, batch size, attention and loss are unchanged.
  - **Training attempt 2** (`dmr1_split_train_20261128_184258`): $16.2468, 877.8 min, COMPLETE.
    - 9,701 of 9,701 steps at 5.03 s per step; peak 41.39 GiB allocated.
    - The final `2ffba057...` is on the relay, verified by a fresh download.
    - Both modes evaluated in full; the closeout is COMPLETE with the final retained on the relay.
    - The pod is confirmed gone, and the account holds no pod and no volume.
  - **Results** (`logs/stages/stage-1/depth_merge/results/split_seed20260726.json`; static fluid formal core, 570
    items; descriptive, no test):
    - thinking: v1-new 15.79%, D 16.14%, M 12.28%; X1 = v1-new - D -0.35 pp [-3.51, +2.83], X2 = v1-new - M
      +3.51 pp [+0.70, +6.35];
    - non-thinking: 16.84% / 17.54% / 12.11%; X1 -0.70 pp [-3.71, +2.13], X2 +4.74 pp [+1.93, +7.42].
  - **Money.** $17.0940 in all: build $0.6693 of $4.30; training $16.4247 of $35.94 over both attempts.
    Provider-billed $17.0892 for the three pods (DMR1_REVIEW.md 0X.6). Nothing more is drawn on either grant.
- Alternatives considered:
  - an 80 GB card: not authorized, and not needed after the measured repair;
  - KD chunking: not the phase that failed (the optimizer step was);
  - the allocator setting alone: it would have left under 1 GiB of margin at every one of 9,701 optimizer steps.
- Expected upside: a full single-seed reading of whether giving long removed runs a layer of their own beats V1's
  merge and deletion.
- Risks:
  - **Not parameter-matched:** 18 layers / 2.206B against 16 / 2.004B.
  - **One seed:** the intervals measure item sampling only.
  - **Exposure:** eval-set-1 is development-exposed.
  - **Numerics:** AdamW's single-tensor path is not claimed bitwise equal to the multi-tensor one on CUDA.
- Revisit when: the maintainer reviews v1-new (a second seed, a matched control, V2's order and money, and the
  final's retention).


## 2026-12-02 (UTC) — V1-mix registered and its initialization selection granted ($4.50 over every attempt + $1.00 reserve); recovery training NOT granted

- Context: the maintainer's brief of 2026-12-02: 「完成 V2-M 收尾 → 执行 V1-mix 初始化构建与选择 → 报告是否改善，等待审核 → 获准后进行单种子恢复训练和完整评测」; 「本消息允许在上述现有边界内签发并使用仅覆盖候选构建与初始化选择的 grant；金额必须具体、可复核」. V2-M's closeout and the logs/budget/ migration are done first.
- Decision:
  - V1-mix = arm `depth_merge_mix` of DMR1-M, its design `configs/stages/stage-1/depth_merge/mix_design.json` (registered before any selection measurement): D's untrained init and mapping; per span in teacher-layer order Keep / Alpha (V1's M-act, V1's statistics file `d3e9cd16…` reused and required to reproduce V1's `99f63821…` bytes) / Delta (theta_a + sum (theta_i - theta_a), unit coefficients, every parameter tensor, no folding or permutation); each candidate written into the CURRENT student and the whole student scored by the forward baseline's state evaluation (KL(teacher || student), T = 1, Top-200 + tail, supervised_target_v1 positions, equal sub-type then equal domain) on the calibration profile `calib.hybrid_d4_base@v2` (558 examples; the data D's DEPTH selection and V1's statistics read; not eval-set-1); Keep within 1e-4 nats of the minimum keeps the weights, else the first of Alpha, Delta within it; held-out check on `state_eval_hybrid@v3` (D and the final only); residual-update diagnostics for all 27 candidates.
  - Kind `dmr1_mix_select` (DMR1-M's launcher, driver `mix_driver.py`), funded by a grant of its own, `logs/stages/stage-1/depth_merge/budget/approvals/dmr1_dmr1_mix_select_grant.json`, from `plans/proposal_dmr1_mix_select.json`: ceiling $4.50 cumulative over every attempt, per-session hard cap $4.50, teardown reserve $1.00 outside it; expected $1.70 (66 driver minutes + 25 setup at $1.1105/h); one L40S, no volume.
  - Fits: the live position (2026-12-02 11:37Z: committed $1,191.3384, provider-billed $1,191.3253, 0 pods, 0 volumes, $0/h); $4.50 + $1.00 = $5.50 against $18.6616 under the $1,210.00 cap and the $18.6742 balance. No cap raise, no top-up, no closed grant's remainder.
  - NOT granted: V1-mix's recovery training and evaluation. They wait for the maintainer's review of the selection report (no promotion threshold is set here).
- Alternatives considered: selecting on `state_eval_hybrid@v3` (then the only out-of-selection data, the calibration, would be in-sample for Alpha's statistics); a per-step relay copy of the accepted student (4 GB a span; the accepted student is instead rebuilt from the teacher, the statistics and the recorded decisions and must reproduce its recorded identity).
- Risks: the selection is in-sample for Alpha (its statistics read the same calibration): the held-out suite measures whether it generalizes; one greedy pass is not a global optimum; a KL gain at initialization is not a recovery result.
- Revisit when: the selection report is reviewed.

## 2026-12-02 (UTC) — V1-mix selection attempt 1 refused at $0 by the launcher's own plan; the driver bound lowered to 175 min

- Context: `dmr1_mix_select_20261202_113855` (issued with a $4.50 hard cap, `--minutes 200`): the launcher priced its plan at 262 billable minutes, $4.85 at $1.11/h (setup, the contingency, the soft stop and the recovery reserve on top of the 200 driver minutes), above the $4.50 the artifact authorizes, and aborted before any provider call. No pod, $0; the one-use artifact is consumed and closed out.
- Cause: the proposal's arithmetic (235 billable minutes, $4.35) is not the launcher's (`study_engineering.all_in` with its contingency and reserves); the plan was not dry-run before the issue.
- Decision: a new attempt under a new run id, the same grant ($4.50 cumulative, nothing spent), `--minutes 175`: the launcher's own dry run prices it at 235.8 min hard, $4.36 hard ($3.79 expected), inside $4.50. 175 driver minutes is still 2.6x the 66 expected. Nothing else changes.
- Revisit when: never for this attempt; a later attempt re-runs the launcher's dry-run price first.

## 2026-12-02 (UTC) — V1-mix selection attempt 2 failed at its first step (the statistics' relay record); repaired, attempt 3

- Context: `dmr1_mix_select_20261202_114103` (pod `wm6z8xnb4qg363`, US-TX-3, $1.09/h, 8.8 min, $0.1628 all-in): setup passed, the teacher and D loaded (D rebuilt from the teacher and checked against its digests), then `fetch_statistics` asked the relay for V1's statistics file with a hand-built record; the relay helper refuses a record that was never verified (`RelayError: ... the record was never verified`). Nothing was scored; the pod was deleted, the provider confirms it gone; the evidence is secured.
- Cause: an ordinary implementation error in `mix_driver.fetch_statistics` (AGENTS.md P12.1): the relay's `get` takes the verified record the upload wrote, not a sketch of it.
- Repair: the driver reads V1's own verified relay record, committed with V1's build evidence (`mix_design.json :: candidates.alpha_reuse.statistics.relay_record`), checks it names the pinned file and sha256, restores through it and re-hashes. Verified at $0 on the dev box: the 3.8 MB file restored, sha256 `d3e9cd16...`, 118 tensors. The design's science is unchanged (only where the pinned bytes are fetched from).
- Money: attempts 1-2 $0.1628 of the $4.50 ceiling; attempt 3 issued at $4.30 (what the ceiling leaves, rounded down), the launcher's dry-run price at 175 driver minutes $4.36 hard -> attempt 3 runs at --minutes 165 ($4.17 hard).

## 2026-12-02 (UTC) — V1-mix's selection COMPLETE: every span kept Keep, no new initialization; the kind closed, $3.8076 void

- Context: `dmr1_mix_select_20261202_115213` (pod `fcpyev6rk3j7zg`, US-MO-1, $1.09/h, 28.6 min, $0.5296), attempt 3 after attempts 1 ($0) and 2 ($0.1628).
- Result (`logs/stages/stage-1/depth_merge/results/mix_selection.json`; DMR1_REVIEW section 0V):
  - gates passed: D rebuilt from the teacher (178 tensors equal to its digests); V1's fold / permutation checks (worst 2.5e-6); D with V1's nine Alpha blocks saved to V1's `99f63821…` bytes exactly; Delta over each two-block span equals its later block bit for bit;
  - selection-set KL (calib.hybrid_d4_base@v2, equal-domain, Top-200 + tail): D 3.4558; at every span Alpha (3.50 to 5.71) and Delta (3.85 to 17.44) were higher; Keep each time; the re-scored Keep matched the accepted value to 0.0;
  - the final is D (identity `53a1633e…` = D's digests); held-out D 3.4694 on state_eval_hybrid@v3 (historical 3.4685); no change on either set.
- Decision (the brief: 「如果最终全部选择 Keep，或最终模型张量与 D 相同，就明确报告没有得到不同于 D 的新初始化，复用已有 D 的训练与评测，不重复训练 D」): no new initialization; nothing uploaded; no recovery training for V1-mix; D's training and sealed evaluations stand. The selection kind is closed (`kinds.dmr1_mix_select.closed`): spent $0.6924 of $4.50 over three runs, $3.8076 and the $1.00 reserve void, transferred to nothing.
- Money: provider snapshot `depth_merge/budget/provider/runpod_billing_v2_2026-12-02T1242Z.json` (the two pods not yet posted, counted at their records): committed $1,192.0308 of $1,210.00, $17.9692 left; balance $17.9908; 0 pods, 0 volumes.
- Revisit when: the maintainer reviews the report (another candidate family, another selection set or a non-greedy order would be a new design).
