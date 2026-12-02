# teacher_modes: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 14262-14313 -->
## 2026-10-27 — The next research programme (Research A and B) opened at $0; mixed-calibration accounting closed

- **Context.** The maintainer's brief "Next Research Programme: Teacher Reasoning
  Modes & Trainable PCA Architecture" opens two independent research lines.
  - It authorizes $0 engineering, design, tests and preparation only: no paid
    teacher generation, search, recovery, GPU experiment or 600M work.
  - It requires the mixed-calibration $0 budget attribution and the audit of
    historical unposted sessions to close first, with an independent
    conclusion.
- **Accounting audit** (`logs/budget/audits/accounting_audit_2026-10-27.json`,
  read-only, from snapshot `runpod_billing_2026-10-27T1011Z`): **CLOSED**.
  - Committed $724.345 (provider-billed $720.1945, with nothing unposted) of the
    $740 cap; headroom $15.655.
  - The mixed study reconciles to its grant's $17.3366.
  - Every billed pod since the 2026-09-11 anchor is attributed. One pod was
    attributed by evidence: the C3 packing pilot's subrun v6, which its campaign
    had booked under v5's pod id.
  - The provider − records gap of +$32.79 is +$37.53 before the anchor (the
    maintainer's call) and −$4.74 since.
  - `derive_budget` now reads the project cap from the newest grant ($740)
    instead of the stale package value ($712.17). No record was edited.
  - Owed before any paid engineering: the next issuer counts
    engineering-campaign subruns among unposted sessions.
- **Research A** (`docs/stages/stage-2/teacher_modes/DESIGN.md`): hybrid
  `Qwen/Qwen3-4B@1cfa9a72`, thinking against non-thinking. **$0 READY.**
  - Implemented: the teacher identity and both modes pinned; token-in/token-out
    documents; document-isolated packing (`batch.document_isolation`);
    `kd_scope="assistant"` on generated tokens; the `preclosed` think state in
    the parsers and scorers (no earlier verdict changes).
  - Finding on H1-PA's own data: none of 767 fluid sessions trained on exactly
    the generated tokens.
  - Requests: A-E $3.50 (fits the cap), then A1–A3 + storage + reserve, $60.00
    in all.
- **Research B** (`docs/stages/stage-1/projected_residual/DESIGN.md`): a 900M
  full-width-residual student, 902,911,488 parameters, with per-layer trainable
  PCA projections initialized from D4 Top-1's selections. **$0 READY.**
  - Implemented: the model type, an exact fold to stock Qwen3 for vLLM, the
    initializer, and the exact counters.
  - Requests: B-E $3.00 (fits the cap), then B1 $21.00. B1 needs a project cap
    of $749 or more.
  - 600M is reserved only.
- **Decision.** Nothing paid is started. The maintainer decides which grants to
  issue and in what order.
- **Risks / limits.**
  - Both lines will likely measure near the eval-set-1 floor on three static
    axes. A difficulty ladder is planned (`docs/shared/REASONING_DIFFICULTY_LADDER.md`),
    not implemented.
  - Research A's data budget is derived from a pilot slice before the rest is
    generated.
- **Revisit when.** The maintainer's grant decision on A-E / B-E and the
  formal phases.

<!-- logs/budget/decisions.md lines 14337-14383 -->
## 2026-10-27 — Maintainer: cross-context training is a supported strategy; `preclosed` scoring accepted; $0 preparation for A-E and B-E

- **Context.** After the Stage-2 integration (entry above, accepted by the
  maintainer), the maintainer corrected this branch's 2026-10-27 reading of the
  historical packing and set the $0 preparation before any A-E / B-E grant.
- **Decision.**
  - **Cross-context training is deliberate, not a defect.** Several documents
    in one causal context, teacher and student on the same composed sequence,
    is a supported training distribution. Document isolation is a second,
    opt-in strategy for exact teacher-native conditioning. The trainer's
    `batch.context_strategy` (`cross_context` default, `document_isolated`)
    replaces the boolean added on this branch, and both packers record their
    composition. Calling the earlier packing "leakage" was wrong.
  - **Research A declares `document_isolated` for every arm**, because under
    cross-context the number of preceding foreign documents would follow the
    mode (1.87 against 6.61 documents per sequence, 29% against 84% of
    supervised tokens behind foreign context; `token_identity_audit.json ::
    context_strategy_estimate`). The strategy itself is not compared in round 1.
  - **Token identity is a separate serialization question.** Classified on
    H1-PA's 767 sessions: the template's prefilled `<think>\n` (1,534 positions,
    0.052%) and 578 re-tokenizations of identical text (1,102 positions, 0.037%);
    no whitespace or content change. Nothing is inferred about H1-PA's validity
    or its correctness.
  - **`preclosed` is accepted** as the hybrid non-thinking mode's scoring
    extension, for records that state `think_state` only. Each mode now has an
    evaluation identity (`configs/stages/stage-2/teacher_modes/evaluation_identity.json`).
    Every registered conformance vector rewritten into the thinking and
    non-thinking forms scores as it did historically. This is a $0 design; it
    authorizes no paid evaluation.
  - **Budget.** `scripts/shared/project_position.py` counts engineering-campaign
    subruns (audit finding 3, fixed). The re-read position
    (`logs/budget/audits/accounting_audit_2026-10-27T1913Z.json`) is $724.3509
    of $740; A-E + B-E ($6.50 in caps) fit the project cap and the balance.
  - **Disk.** 11.95 GiB of tool caches with no consumer were deleted
    (`logs/maintenance/storage/devbox_cleanup_20261027.json`); 16 GiB free. The
    rest needs the maintainer.
- **Kept unchanged.** H1, H1-PA and the mixed calibration's records and
  verdicts; eval-set-1, its scorers and conformance vectors; nucleus_v1; the
  $740 cap; the pre-anchor attribution questions (still open).
- **Dates.** Records are dated in UTC. The integration's pre-integration
  record, its squash commit message and the entry above first said
  "2026-10-28", which is the dev box's +08:00 date. They are corrected to
  2026-10-27 here. `main` 72492e46 keeps the original text until the next
  integration.
- **Not authorized.** A-E, B-E, any formal phase, any rise in the cap.
- **Revisit when.** The maintainer decides the A-E / B-E grants.

<!-- logs/budget/decisions.md lines 14384-14490 -->
## 2026-10-28 — Research A/B engineering readiness: the A-E / B-E chains built at $0, the teardown boundary, the suite's own disk floor

- **Context.** The maintainer reviewed `f0f99f35` ("Research A/B Engineering
  Readiness Review"). They accepted the $0 direction and agreed in principle to
  A-E ($3.50) and B-E ($3.00), but issued no paid authorization. They asked for
  every remaining $0 issuance, launch, driver and validation step now, three
  corrections to the B-E driver, a stricter campaign-subrun boundary and a test
  floor separate from the launch floor.
- **Decision.**
  - **One mechanism for a study's engineering validation**: `shared.study_engineering`.
    Research A's instance is `scripts/stages/stage-2/teacher_modes/ae_launch.py`;
    Research B's is `scripts/stages/stage-1/projected_residual/be_launch.py`.
    - *Grant.* Written only from the maintainer's decision
      (`logs/budget/approvals/<study>_engineering_grant.json`, by `grant
      --decision`). Until then each study holds a proposal (`plans/engineering_grant_proposal.json`,
      status `proposed`). A proposal funds only a dry run, whose artifact is
      marked, lands outside the run directory, and is refused by the
      launcher's gates and by setup.
    - *Envelope.* Cumulative per study: the grant's ceiling less every
      session's closeout cost. A session with a resource and no cost refuses.
      No other grant's remainder and no account balance funds it.
    - *Authorization.* One use per run id, bound to the study identity (design,
      check config, preregistration, bound records) and the harness digest.
    - *Live position.* `project_position` re-reads the provider at issue and
      at launch and fails closed. The hard cap must fit the per-session cap,
      the envelope and the project remainder. The balance must cover the hard
      cap as a necessary condition; it is never headroom.
    - *Session.* The shared session runner, as for H1-PA: watchdog; hard
      deadline from the accepted price; setup with the pinned train and vLLM
      environments; the evidence relayed and hash-checked on every poll;
      teardown confirmed by the provider; a closeout that re-derives the
      driver's verdict from the secured evidence.
  - **Why the session runner rather than the stock-image engineering
    launcher.** A-E and B-E must validate the stack the formal phases will run
    on: the offline-pinned train environment, the vLLM 0.27.1 wheelhouse and
    the relay inputs. A stock image would validate a different torch and
    transformers.
  - **Setup.** The teacher is now a session input (`TEACHER_MODEL`, defaulting
    to Thinking-2507, so every earlier session is unchanged). One
    authorization branch serves both study kinds.
  - **B-E driver**, per the review:
    - The CPU float32 fold check stays as the structural check.
    - A separate CUDA check compares factored and folded models in fp32 and
      bf16 on the L40S, on 7 fixed eval-set-1 prompts, against
      `fold_acceptance`. Probe, threshold, reference error and numeric
      identity are fixed in the check config, which is bound into the study
      identity.
    - The PyTorch checks run in a child process that exits. vLLM starts only
      after `nvidia-smi` shows the GPU clear (`shared.validation.vllm_check.run_isolated`).
    - vLLM runs the same fixed prompts, and its teacher-forced log-probabilities
      are compared with the HF reference. This is an engineering check, not a
      measurement.
    - The A-E review found a second defect: `Trainer(...)` was called without
      `device=`, so it would have run on CPU. Fixed, and both drivers' verdicts
      now refuse a smoke that ran on another device.
  - **A-E driver**: prompt token identity in both official modes; generation
    under vLLM in both modes; the real teacher teacher-forced, packed against
    each document alone, in fp32 and bf16; the assistant-target KL mask; a
    20-step isolated-pack trainer smoke on the E1 PCA stand-in; the H-N/H-T
    records through the eval-set-1 scorers. No cross-context arm is added and
    the main design is unchanged.
  - **Teardown boundary.** A campaign subrun whose teardown is unconfirmed
    refuses issuance whatever its age or billing; a missing bill is not
    evidence that a pod is gone. The 30 historical subruns that predate the
    field are confirmed by `logs/budget/reconciliations/campaign_teardowns_2026-10-28.json`.
    That record is written from the 2026-10-28 snapshot's resource listing
    and re-checked against it at every read. Pod `gbiz85xcmiq6gh` is named by
    two subruns and billed once; the attribution stays open.
  - **Disk.** The suite's simulator runs have their own floor
    (`tests/support/podsim.py`, `AAD_TEST_PODSIM_MIN_FREE_GIB`). A real
    sweep's floor (`record_pod_environment.min_free_gib`) can be raised by
    its override and never lowered. Nothing checkpoint-like was deleted
    (`logs/maintenance/storage/devbox_cleanup_20261028.json`).
- **Position** (`logs/budget/provider/runpod_billing_2026-10-28T0537Z.json`
  through `project_position`):
  - billed $720.2558;
  - committed $724.3538 of $740 (headroom $15.6462);
  - A-E + B-E caps take committed to $730.8538;
  - balance $139.18, not a grant; 0 pods; only `am5m373kuq`.
- **Proposed, not granted:**
  - A-E: $3.50 on one A100-SXM4-80GB at no more than $1.87/h (quoted $1.79);
  - B-E: $3.00 on one L40S at no more than $1.14/h (quoted $1.09).
  - Each rate ceiling is the highest price at which the planned session's
    all-in bound fits its cap.
- **$0 dry runs** (`logs/stages/stage-2/teacher_modes/validations/a-e/dry_runs/`,
  `logs/stages/stage-1/projected_residual/validations/b-e/dry_runs/`).
  - The issuer reads the proposal and writes a marked artifact outside the run
    directory. The launcher then runs the shared runner's own pre-provider
    gates against the provider read live: the plan, the quote, funds,
    resources, every precheck and the relay listing.
  - The first run (`20261028T0622Z`) found a defect at $0: the funds gate
    called a property. Fixed in `19fcab54`.
  - `20261028T0624Z` and the final `20261028T0625Z` (`6b1fb231`) end
    `DRY_RUN_GATES_PASSED` for both studies:
    - A-E: all-in $3.3495 ≤ $3.50 over 111.25 min at $1.79/h, balance needed $3.28;
    - B-E: all-in $2.8583 ≤ $3.00 over 155 min at $1.09/h, balance needed $2.79;
    - account resources: only `am5m373kuq`.
  - The one refusal is the expected one: the session commit's bundle is not on
    the relay. It is staged for the granted commit at launch.
  - `refusals.txt` records a real issue refused without a grant, and a real
    launch refused without its artifact, both at $0.
- **Not authorized.** Any pod, GPU or volume; A-E and B-E themselves; any
  formal phase; any rise in the $740 cap; a merge.
- **Revisit when.** The maintainer decides the two grants. Then: `grant
  --decision`, `issue`, commit, `stages.phase_c1.bundle.stage_bundle` for that
  commit, `launch`.

<!-- logs/budget/decisions.md lines 14491-14540 -->
## 2026-10-28 — Maintainer: A-E ($3.50) and B-E ($3.00) paid engineering validations authorized; A-E executed: PASS

- Context: the maintainer's "A-E / B-E Engineering Validation Formal Authorization" (reviewed HEAD
  `0b5043de`), which:
  - approves the two paid engineering validations: A-E with a new cumulative hard cap of $3.50,
    B-E with $3.00, at most $6.50 of new spending in all;
  - keeps the project cap at $740, never raised;
  - keeps the two envelopes independent: every attempt and retry counts against its own study, and
    a failure resets nothing;
  - binds the scope to the reviewed proposals, the frozen study identities, the check configs and
    the implementation;
  - makes neither PASS a scientific GO;
  - authorizes none of A1–A3, B1, 600M, teacher-data generation, formal recovery or evaluation, or
    a merge to main.
- Decision (A-E, executed first as the maintainer suggested):
  - **Grant.** `logs/budget/approvals/teacher_modes_engineering_grant.json`, written from that
    decision by `ae_launch.py grant`. It binds study identity `d5eb76a1…` at `0b5043de`. The grant
    writer no longer copies the proposal's own "authorizes: nothing" note into a grant.
  - **Attempt 1** (`ae_20261028_091943`, pod `oodcj3rhp5mkgp`, A100-SXM4-80GB at $1.79/h):
    `RUN_FAILED` 20 s into the driver; $0.2275 all in. Diagnosis:
    `runs/ae_20261028_091943/closeout/diagnosis.md`.
    - Cause: the driver's offline `snapshot_download(local_files_only=True)` of the whole teacher
      repository raised `IncompleteSnapshotError`. Setup fetches only weights, configs, the
      tokenizer and the chat template, and huggingface_hub 1.x refuses that partial snapshot.
    - This was a harness assumption, not a finding. No check that needs the teacher ran.
    - Repair: `shared.pod.teacher_cache.local_snapshot` asks for exactly the files setup fetched,
      and a test keeps the two pattern lists equal. B-E's vLLM tokenizer now uses the same local
      directory.
  - **Re-price.** The envelope left $3.2725, and at $1.79 the 110-minute plan bounds at $3.3496.
    - Setup was re-priced 25 → 20 min; attempt 1 measured 3.7 min from create to `SETUP_DONE`.
    - The plan is now a 103.75-minute hard deadline: $3.1613 all in at $1.79 and $3.2663 at $1.85,
      the highest rate inside $3.2725.
    - The validation phase, its checks and the granted $1.87/h ceiling are unchanged.
  - **Attempt 2** (`ae_20261028_093428`, pod `57q3hvyv6sstse`, $1.79/h, hard cap $3.2725):
    **PASS**. All six checks passed: prompt identity, generation, teacher forward, assistant-target
    KL, trainer smoke, `preclosed` scoring.
    - The verdict was re-derived off-pod from the secured archive (sha256 `de28e9e9…`), and it
      agrees with the pod's.
    - Cost: 15.99 min, $0.4814.
    - The pod was deleted and the provider confirms it is gone; the account holds only
      `am5m373kuq`.
  - **A-E envelope:** spent $0.7089 of $3.50, so $2.7911 remains, which no other study may use.
- Alternatives considered:
  - a retry at the unchanged 110-minute plan: it does not fit the remainder at any rate at or above
    the $1.79 quote;
  - shrinking the validation: forbidden.
- Risks: the 20-minute setup allowance is short for a genuinely cold host. A slow setup would end the
  session INCOMPLETE at the hard deadline; it would not overspend.
- Revisit when B-E closes; a single entry then reports both.

<!-- logs/budget/decisions.md lines 14583-14625 -->
## 2026-10-28 — Maintainer: revised Research A/B programme and engineering principles; $0 implementation done; phase application submitted (PENDING)

- Context: the maintainer's brief "Revised Research A/B Programme & Engineering Principles"
  (reviewed HEAD `4c588844`) replaced the pending Research A/B follow-ups. It authorizes the
  new design and its engineering implementation, **no paid resource and no cap increase**.
  A-E PASS, B-E FAIL and every record of them stay as they are.
- Decision (the maintainer's):
  - **Research B** adopts the full-width residual with four independent trainable projections
    per layer and identity-initialized learnable SiLU gates (1,123,227,136 parameters,
    734,270,976 trainable), PCA for initialization only, no folding, native HF and vLLM
    inference; the GPU is chosen by measured need (L40S, else A100 80GB, else multi-GPU).
  - **Training baseline** for new distillation: KD at the assistant target positions with the
    teacher's Top-200 + one complement-logsumexp tail bucket, CE on the same positions, rows
    selected before the output head; not the full-vocabulary KL.
  - **D4-Augmented is retrained once per seed** under that protocol from D4 Top-1 as Research
    B's matched control; H1-PA's D4-Augmented is reported beside as the old protocol.
  - **Research A** runs directly at D4-Augmented's training scale (S and C, two seeds), no 10%
    pilot; long thinking trajectories are never cut into training data.
  - Expensive completed work is persisted and resumed rather than redone; consumer-less
    historical weights retire under AGENTS.md 2.5.
- Done at $0 (branch `research/teacher-modes-and-projected-residual`):
  - core: `aadistill.training.topk_kd` and `Trainer` (`loss.kd_support`,
    `loss.exclude_template_prefill`, `checkpoint.bind_identity`, `monitor`, CUDA RNG in save
    points); the four-projection gated model, its cost counts, its four-basis initialization;
    `aadistill.evaluation.function_error`; the vLLM out-of-tree model and its general plugin;
    an offline-safe teacher revision pin;
  - Research B: `independent_gated_design.json`, its preregistration, `recovery_driver.py` on
    H1-PA's unit driver (both arms), the engineering validation driver with a host rehearsal
    through the formal entry point, its launcher `igv_launch.py` and setup branch;
  - Research A: `d4_scale_design.json` and its preregistration;
  - retirement: 13 historical checkpoint weights (14.43 GiB dev box, 4 relay objects 4.44 GiB),
    tombstoned; D3's product kept (a launcher still declares it).
- **Application (PENDING):** `logs/budget/applications/research_ab_2026-10-28/application.json`,
  phase hard cap $177.21 (expected $102.41), project cap requested **$903** (committed
  $725.4993). The formal launchers and Research A's data/recovery chain are owed $0 engineering
  inside the phase.
- Alternatives considered: a fixed 0.1 nat vLLM criterion for the new model (rejected by the
  maintainer); a multi-GPU training topology (not needed: both models fit one card at batch 2).
- Risks: document-isolated training measured 5.19 s/step on an A100 (A-E), above the
  cross-context 3.62 s/step, which dominates Research A's conservative cost; length censoring at
  8,192 may bias S.
- Revisit when the maintainer decides on the application.

<!-- logs/budget/decisions.md lines 14626-14667 -->
## 2026-10-28 (UTC) — Maintainer: Research A first; Research B's teacher deferred; A's standalone application

- Context: the maintainer reviewed `e70c1d92` (brief "Research A First, Research B Teacher Selection
  Deferred", received 2026-10-28 UTC). The $0 implementation is accepted; the joint A+B application
  and the $903 cap are **not approved**.
- Decision (maintainer):
  - **Research A runs first, alone**, at D4-Augmented's scale with S and C, document isolation, the
    Top-200 + tail KD, token-native data and the frozen eval set; no pilot; generation in persisted
    waves is an execution strategy, not a gate.
  - **Research B's teacher is pending** Research A's complete result and the maintainer's choice
    (Thinking-2507, hybrid thinking, hybrid non-thinking, or no formal B for now): checkpoint, mode,
    corpus, PCA calibration, initialization and the matched control's data all wait. B's
    architecture and teacher-independent engineering stay. B's $43.30 is not requested.
  - The 20% length threshold is a DESCRIPTIVE warning; a generation reaching 8,184 minus the
    prompt is training-length-limited (right-censored), never a context-limit hit (the teacher
    supports 40,960).
  - Fix B's seed-identity check; move B's engine admission off eval-set-1 onto engineering text.
- Done at $0 (branch `research/teacher-modes-and-projected-residual`):
  - Research B: the design's teacher `pending` with a declared engineering stand-in;
    `recovery_driver.load_plan` and `formal_teacher` refuse every formal use while pending; the
    three seed lists must be identical (the chained `!=` accepted two of three differing); the
    engine-admission probe is six engineering texts isolated from eval-set-1 (`probe_ids`).
  - Research A: the task order frozen at $0 (17,762 tasks: V 240, E 3,522, X 14,000;
    `data/stages/stage-2/teacher_modes/tasks/order_v1.*`, R0-R9 pass); the teacher session's
    driver (calibration, the common initialization on D4 Top-1's path, waves, X, the teacher's
    evaluation), the dev box's admission (exact stopping rule, X, packs), the recovery driver
    (packs rebuilt on the pod and hash-checked, H1-PA's unit driver per GPU, each mode evaluated in
    its own template), the bound decision rule, the analysis, and the phase's issuer and launcher
    (`phase.py` on `shared.study_engineering`, now able to carry a formal phase's kinds).
- **Application (PENDING):** `logs/budget/applications/research_a_2026-10-29/application.json`:
  phase hard cap **$161.97** (teacher session $49.76, recovery $89.61, storage $12.60, engineering
  reserve $10.00), expected $105.51; project cap requested **$888** (committed $725.4883 at
  20:27Z). A new 60 GB volume in an A100 datacenter is needed (EUR-IS-2 has no A100 SXM). The
  provider balance ($138.01) covers the teacher session; it needs a top-up before recovery.
- Alternatives considered: recovery on L40S (cheaper, but its memory under the new loss is
  unmeasured and the volume must sit where the A100s are); a separate teacher-evaluation session
  (costs another setup).
- Risks: E's size and the X generation follow the teacher's own yields (the forecast's admission
  0.55-0.70); at 2 points the C mixture rule may fall to its registered fallback; the
  initialization and the generation drivers have run only on fakes and a tiny repository.
- Revisit when the maintainer decides on the application.

<!-- logs/budget/decisions.md lines 14668-14718 -->
## 2026-10-29 (UTC) — Maintainer: Research A L40S-first; the A100-default application not approved; the L40S application

- Context: the maintainer reviewed `99655ad7` (brief "Research A L40S-First Hardware and Budget
  Correction", 2026-10-29). The science is accepted; the $161.97 application and the $888 cap are
  **not approved** because they made the A100 the default, against the standing L40S-first rule.
- Decision (maintainer): every Research A operation defaults to the L40S 48 GB (generation,
  calibration, the D4 initialization, the teacher's evaluation at 40,960, every recovery unit,
  every student evaluation). An A100 needs a MEASURED out-of-memory after memory management that
  changes no protocol, and then covers that operation alone under its own application; "unmeasured",
  "faster" or "already priced" are not reasons. One phase grant; storage re-compared (expanding
  `am5m373kuq` against a new L40S-datacenter volume) at one and two GPUs; the double-booked storage
  checked; nothing scientific changes; Research B stays pending.
- Done at $0:
  - Hardware: `phase.py` runs every kind on `NVIDIA L40S` (the proposal lists no other card);
    `d4_scale_design.json :: execution.hardware/sessions` state the rule.
  - A bounded L40S engineering check as the phase's third kind (`check`, its artifact claims
    engineering_validation only: `Study.kind_claims` in `shared.study_engineering`):
    `l40s_check.py` runs the formal code paths on DIAGNOSTIC inputs -- the teacher session's
    generation runner on 64 tasks built for it (`build_tasks.py diagnostic`, disjoint from T0, the
    order, the pools, eval-set-1's held-out prompts and the calibration prompts), the evaluation
    engine at 40,960, the formal training step per mode (Top-200 + tail at the target positions,
    kd_scope assistant, document isolation, 8,192, micro-batch 1), D4 Top-1's path on the hybrid
    with the Stage-0 profiles -- recording peak allocated and reserved memory, the free margin
    (4 GiB wanted), step time and throughput. The teacher kind's artifact binds its committed
    record and is priced from it.
  - Memory: the formal training step is UNKNOWN (E1 39.96 GiB and PA2v 38.98 GiB on the L40S and
    A-E's 38.5 GiB on the A100 all ran full-vocabulary KD; the Top-K path removes every
    [8,192 x 151,936] tensor, so it is expected lower). The initialization is likely to run out of
    memory at micro-batch 3 (DEPTH widens 12.05-12.97 GiB of scored rows on the d4 items; the
    same operator OOMed an L40S at 11.68 GiB, pilot_20261018_122808): the design now declares its
    one fallback, micro-batch 1 (the reference path) after a CUDA out-of-memory exit, never repeated.
  - Storage: `am5m373kuq`'s 30 GB to 2026-12-24 ($4.20) is already in the committed position; the
    A100 application booked it again -- removed. The check and the teacher session fit its current
    30 GB (15.3 GB free); recovery needs 55 GB (one GPU) or 65 GB (two): expanding in place costs
    $3.50 / $4.90 for two months against $4.90 / $7.00 for a new volume, with no migration.
- **Application (PENDING):** `logs/budget/applications/research_a_2026-10-29/application.json`:
  phase hard cap **$142.19** (check $4.56, teacher session $63.76, recovery $58.97, storage
  $4.90, engineering reserve $10.00), expected $84.73, conservative $127.11; project cap
  requested **$868** (committed $725.4912 at 09:24Z). No A100. The balance ($137.97) covers the
  conservative phase and is $4.22 short of its hard cap.
- Dry runs ($0): check refused only on the project cap ($740 against the proposal's $868); teacher
  refused for the missing check record; recovery for the missing admission and initialization
  records (`dry_run_issue_2026-10-29.json`).
- Alternatives considered: the A100 for the teacher session alone (faster and, at the assumed
  L40S throughput, cheaper -- not a memory need, so not allowed); a new volume (dearer during the
  phase; releasable on its own).
- Risks: L40S generation throughput is assumed (0.40 x the A100's, conservative 0.30): the teacher
  session is the one part dearer on the L40S than on the A100; the formal training step's reserved
  peak and the initialization's micro-batch-1 fit are measured only by the check; L40S stock is Low.
- Revisit when the maintainer decides on the application, and again after the check's record.

<!-- logs/budget/decisions.md lines 14719-14766 -->
## 2026-10-29 (UTC) — Maintainer review of `d4b08344`: the check gates each formal kind fail-closed; X's stop across sessions; the price bounds

- Context: the maintainer accepted the L40S-first revision (every operation on the L40S, the
  initialization's micro-batch 3 → 1 fallback, expanding `am5m373kuq` before recovery) and asked for
  three execution fixes before the grant (brief "Research A Final Authorization Gate Corrections").
  The science is unchanged; $0; nothing created; no merge.
- Decision / done:
  - **The check gates each formal kind, fail-closed** (`l40s_check.gate`, from `phase.kind_conditions`
    at issue and on the pod). Before, the teacher kind only needed the record to exist (a test let
    `{"verdict": {}}` through). Now the record must name the phase identity and the check config
    as they are, the run's committed check authorization and its shared closeout (archive verified,
    verdict agreeing with the pod), and committed evidence (`runs/<run>/check_evidence`, written by
    `l40s_check.py record --run-id --scr`) that hashes to the record and re-derives exactly its
    verdict and the pod's report. Each operation the kind runs (`l40s_check.json :: gates`: teacher —
    generation, evaluation_engine, initialization; recovery — both training steps) must be MEASURED
    with 4 GiB free. A smaller margin refuses until a protocol-neutral memory optimization and a new
    check, or an explicit maintainer decision for that operation (`--accept-margin`); it never names
    an A100. Recovery now needs the gate too.
  - **X's stopping rule across sessions** (`teacher_session.py`): `verdicts`/`done_stages` were
    process-local, so `--phases x` after `--phases waves` had no target and would have generated all
    14,000 X tasks. A session that generated no waves now reads T0/V and E back from their
    identity-verified sealed shards (`run_stage(replay=True)`, never generating) and applies the same
    rule; unsealed waves block X. Regression: one session and three bounded sessions generate the same
    calls and seal the same groups (the test fails with the replay disabled).
  - **Dependencies:** a phase starts only when what it needs is complete on the volume — no
    initialization on a partial calibration, no generation or teacher evaluation before the
    initialization is persisted; a failure stops everything after it.
  - **Price:** every cost is at the live $1.09; $1.19 is the proposal's ceiling. The teacher's $63.76
    cap is exactly the conservative 57.42 h at $1.09; at $1.19 it buys 52.67 h, and the conservative
    case as run (two bounded sessions) is $64.41 at $1.09 and $70.21 at $1.19. One session's artifact
    admits at most 46.07 h of work at $1.09 (42.14 h at $1.19; the shared planner's own bound). Not
    raised: the teacher work runs bounded — first calibration, the initialization and W00
    (`--phases ...,waves@w00`), then the rest re-priced from W00's measured rate, issued only inside
    the teacher envelope's remainder, else stop and ask. The phase's conservative case as run is
    $139.52 at $1.19, inside the $142.19 hard cap only by eating the engineering reserve, which is the
    maintainer's reallocation. Two GPUs per recovery pod are an ESTIMATE from a unit schedule
    (17.99 h wall-clock against 35.39 h; $39.59 against $39.31), not exactly half at the same cost.
  - The application keeps hard cap $142.19 and the requested project cap $868 (`application.json ::
    price`, `forecast.json :: bounds`); dry runs re-run (the gates changed the phase identity): check
    refused only on the project cap, teacher on the gate, recovery on its missing records.
- Alternatives considered: raising the teacher cap to its conservative-at-ceiling cost (declined by
  the maintainer: bounded sessions and re-pricing come first); merging several check runs'
  per-operation results into one gate (more machinery; a second check is an engineering subrun).
- Risks: the engine's nvidia-smi free margin is set by `gpu_memory_utilization` 0.90 (about 4.5 GiB),
  close to the 4 GiB wanted; the conservative check (the initialization's fallback at its slowest)
  does not fit one $4.56 session, so the initialization, last in order, may need a second check.
- Revisit when the maintainer decides on the application, after the check's record, and after W00.

<!-- logs/budget/decisions.md lines 14767-14913 -->
## 2026-10-29 (UTC) — Maintainer: Research A's L40S phase APPROVED ($142.19 phase, $868 project); no margin exception

- Context: the maintainer reviewed `09dfae86` (brief "Research A Phase Approval and Execution").
- Decision (maintainer): the L40S phase application is approved — phase cumulative hard cap $142.19,
  project cumulative hard cap $868, the NVIDIA L40S the only approved card; A100 not authorized;
  Research B's teacher stays pending and nothing of B is authorized. One phase grant, executed along
  the implemented chain (check → teacher → admission → recovery → analysis) with autonomous repair of
  ordinary engineering failures inside it; no change to the frozen design, admission, decoding,
  evaluation or statistics. Recovery prefers 2 x L40S (one unit per GPU) when live stock, card, memory
  margin and budget allow, else 1; `am5m373kuq` is expanded in place before recovery to 55 GB (one GPU)
  or 65 GB (two), not earlier, and no historical checkpoint is deleted. Each session is issued at the
  live price; the $10 engineering reserve is not moved into formal generation or recovery; a shortfall
  stops what has not started, keeps everything valid and is reported, never funded automatically.
- Fixed before the grant: `l40s_check.py record --accept-margin` let any non-empty string declare a
  maintainer decision. Removed: a margin below 4 GiB always refuses (`l40s_check.gate`), a hand-edited
  record's `margin_accepted` is ignored, and an exception, if the maintainer ever approves one, is a
  new mechanism citing that decision. The check config's text changed with it, so the grant binds the
  updated phase identity.
- **Check attempt 1, `a_check_20261029_164345`: engineering failure, $0.6347 all-in (34.3 min, pod
  `939had81aqfs8c` deleted, the provider confirms it gone).** Measured on the L40S: generation (Thinking
  437 tok/s, Non-Thinking 263 tok/s on the 64 diagnostic tasks, engine start included), the evaluation
  engine at 40,960 (KV cache 228,144 tokens, 5.57 full-length sequences; 4.27 GiB free), the formal
  training step (peak reserved 19.03 / 18.47 GiB, 25 GiB free; 6.22 / 5.66 s per step). Two defects:
  - the initialization never started: `KeyError: no operator implementation
    'attention.activation_importance_v1'` -- `initialization.fixed_path_spec` built the spec before
    anything registered the operators (registration ran only inside `materialize`; nothing registers on
    import). The formal initialization built its spec the same way, so the teacher session would have
    failed there too. Fix: `initialization.register_operators()` before the spec; a fresh-interpreter
    regression test (it fails without the fix).
  - generation left 3.63 GiB free (below 4): the engine's KV cache over-ran its 0.90 request by about
    0.6 GiB. Fix, an engine setting only (decoding, limits and seeds unchanged): the generation engine runs
    at `gpu_memory_utilization` 0.87 (`teacher_session.GENERATION_GPU_MEMORY_UTILIZATION`), about 5 GiB
    free at about 27 full-length sequences. The teacher's evaluation engine stays at 0.90 (4.27 GiB free).
  Neither is a protocol change or a reason for another card; a new check measures both. Its evidence is
  kept under the run.
- **Check attempt 2, `a_check_20261029_172423`: complete, $1.7508 all-in (94.6 min; pod `betvewsu0anx8c`
  gone, the provider confirms).** Every operation MEASURED; the closeout's re-derived verdict agrees with
  the pod. Generation at 0.87: 4.97 GiB free (Thinking 339 tok/s, Non-Thinking 264 tok/s, engine start
  included; KV cache 218,234 tokens, 26.7 full-length sequences). The 40,960 engine: 4.27 GiB free. Training:
  25.1 / 25.9 GiB free, 6.29 / 5.73 s per step. Initialization: micro-batch 3 ran out of memory in DEPTH
  (exit 75, as forecast), micro-batch 1 completed in 2,614.7 s (DEPTH 2,365.7 s) -- but with 0.64 GiB free by
  peak RESERVED memory (43.75 GiB) against 26.68 GiB peak ALLOCATED: the caching allocator fragments at one
  item per forward over growing lengths. The gate admits recovery's training step and refuses the teacher
  kind on that margin, as fail-closed requires. Memory optimization, protocol-neutral (named in the
  application's memory section): the initialization's process runs with `PYTORCH_CUDA_ALLOC_CONF=
  expandable_segments:True` (`initialization.ALLOCATOR`, set by both parents, recorded in its record).
  A third check measures it.
- **Check attempt 3, `a_check_20261029_190241`: PASS, $1.3815 all-in (74.6 min; pod `20irs4efpf9nh1` gone,
  the provider confirms).** The gate admits both formal kinds (`assets/l40s_check.json`, committed with
  `runs/a_check_20261029_190241/check_evidence`): generation 4.76 GiB free (Thinking 437 tok/s, Non-Thinking
  259 tok/s, engine start included), the 40,960 engine 4.27 GiB, training 25.6 / 25.9 GiB (6.21 / 5.66 s per
  step), the initialization at micro-batch 1 after micro-batch 3's out-of-memory exit 17.51 GiB free (peak
  reserved 26.88 GiB = allocated 26.62 with expandable segments; 2,626 s). No exception, no A100. The three
  checks cost $3.7670 together, inside the $4.56 check envelope: nothing was drawn from the reserve.
- **Teacher re-priced from it** (`phase_forecast.py --from-check`): the first session (calibration, the
  initialization, W00) 15.42 h expected ($17.13), 16.90 h conservative ($18.77); after W00 34.89 / 46.05 h
  ($38.74 / $51.14) -- the conservative total would exceed the $63.76 teacher envelope, which W00's own
  measured rate decides before anything after W00 is issued.
- **Teacher session 1, `a_teacher_20261029_201915`: COMPLETE, $5.3342 all-in (288.2 min at $1.09; pod
  `8s9bie3edgr9y9` deleted, the provider confirms it gone; 74 of 74 finished items secured off-pod).**
  Calibration (160 prompts x 2 modes), the common initialization (persisted on `am5m373kuq`, micro-batch 3, the
  forward baseline's, no out-of-memory; 596,049,920 parameters; record copied to
  `assets/common_initialization.json`, which recovery binds) and W00 (T0 1,761 + V 240 tasks, both modes, two
  candidates; 15,287.5 s, 13,747,648 generated tokens) are sealed. Evidence: `runs/a_teacher_20261029_201915/
  {runtime,closeout,evidence}`.
  - The shared closeout first wrote `status: INCOMPLETE`: it knew only an evidence archive, and the formal kinds
    keep none (their products are secured on every poll). Fixed (`study_engineering.closeout`): a kind without a
    verdict is COMPLETE when the launcher recorded its products secured and the driver finished; regression in
    `scripts/shared/tests/test_study_engineering.py` (fails without the fix). Re-run at $0: COMPLETE.
  - The dev box's admission had never run on real records and raised at once: `admission.admit` read
    `c.answer.state`, but `CandidateRecord.answer` is the state string. The chain test's stand-in verifier
    returned exactly the wrong shape, so it passed. Fixed in `admission.py`; the stand-in is now the real
    `CandidateRecord` and the test checks each candidate's correctness against the censoring rows (it fails
    without the fix). The pod's own bound (`teacher_session.verdict`) never read that field.
- **W00 by the exact rule (dev box, every verifier, MBPP included):** I = 676 tasks (the pod bounded it at
  597-701), H-T-S 201 sequences (pod 183-212), H-N-S 54. Per T0 task: H-T admitted 988 / 1,761, H-N 791; H-T
  first candidates length-limited 321 (18%). LENGTH_CENSORED (descriptive, > 20% of a primary cell's H-T first
  candidates): five cells in abstract/analogical, compositional, interactive and deduction strata. H-N candidates
  with a correct answer and not admitted fail P1v's step check ("reference conclusions not stated": 112 H-N, 24
  H-T) -- the frozen verifier, identical in both modes, not a harness defect.
- **The scale (preregistered rule, no decision taken):** at W00's rate E's whole slice (3,522 tasks) brings
  H-T-S to about 603 sequences, a quarter of the 2,468 target, so E runs all of W01-W09 and the reached count is
  the scale (`d4_scale_design.json :: tasks.stopping_rule`: "or the last of E (the reached count is then the
  scale, reported)"). X needs about 10,639 of its 14,000 tasks for H-N-C to reach H-T-S's count; C's feasibility
  and fallback stay the dev box's exact decision after X.
- **The rest re-priced from W00** (`phase_forecast.py --from-w00`, inputs committed under the run): H-T 6.33 s
  and H-N 1.13 s per task (each group's start and tail, 90 s, counted per group); after W00 18.61 h of work
  expected ($21.31: E 8.20 h, X 4.70 h, the teacher's evaluation 5.71 h, the forecast's) and 26.53 h
  conservative ($30.11: E and X x 1.25, X's whole slice, the evaluation 9.25 h). The teacher envelope holds
  $58.43 after session 1, so the rest is ONE bounded session (`--phases waves,x,teacher_eval`) planned for the
  conservative work. Recovery shrinks with the scale (about 905 / 242 / 905 optimizer steps per seed for H-T-S /
  H-N-S / H-N-C instead of 3,702 for each).
- **Admission rehearsed on W00 at $0 (scratch, not the record):** `admission.py` end to end on real records and
  `recovery_units.load_plan` on its output: the six units, two GPUs partitioned by seed. One defect: each mode's
  validation tail re-packed the documents of the V pack's first 16 sequences in a new shuffle, which can need one
  more -- H-T's came to 17 against the design's "at most 16 sequences" (diagnostics only, never a decision). Fixed:
  the tail is the first 16 sequences as packed (H-T 16, H-N 9 on W00); regression in the chain test (fails with
  the re-pack). Teacher session 2 does not build packs; the recovery session's harness carries the fix.
- **Teacher session 2 (`a_teacher_20261030_012648`, $21.7443 all-in of its $38.30): COMPLETE.** 1,174.8 min on
  1 x L40S at $1.09/h; pod deleted, provider confirms gone, only `am5m373kuq` remains; 106 sealed groups.
  E: W01-W09 all generated (8.7 h), not reached. X: 32 groups (12,800 tasks), stopped by its bound. The teacher's
  evaluation on eval-set-1 under nucleus_v1 at 40,960 in both modes, persisted and secured (archives hashed).
  W00 replayed from session 1's sealed shards; calibration and W00 in the store identical to session 1's.
- **Admission's isolation recheck did not enforce R9 (fixed before any training, $0).** The first dev-box
  admission reported `isolation_recheck.pass: false` (R9 mechanism equivalence) and admitted the items anyway:
  the recheck removed only R1/R2-flagged records, while its documented rule is that an admitted record "passes
  the isolation recheck (`check_pool`)" and the design's isolation is R0-R9. Cause: `order_v1`'s isolation report
  covered its 21,336 new tasks only; the pooled supply it reused (`s0_generators_v2_calsplit`, calibration
  families) carried 117 E tasks of R9's three refused families (`string_induction@v2/str.caesar`,
  `str.double_last`, `str.duplicate_each`, rule-equivalent to eval-set-1's `letter_analogy@v2` families), so the
  order manifest's "R0-R9 pass" holds for its new tasks, not for all 17,762. The frozen order is not rebuilt (its
  hash binds the study identity). Fix (`admission.isolation_recheck`): R9's refused families are removed with
  R1/R2's flags, then `check_pool(refuse=True)` must pass on the rest; regression in the chain test (fails without
  the removal). 193 admitted records removed; the recheck now passes on the remaining 10,774.
- **The admission record (`logs/stages/stage-2/teacher_modes/data/admission.json`):** E exhausted, the reached
  count is the scale: I = 1,969 tasks; H-T-S 591 sequences (887 optimizer steps per seed), H-N-S 154 (231).
  C: FALLBACK by the registered rule -- X reached H-T-S's count, but `supporting.code_algorithmic`'s share is
  5.11 points under I's (the order's code supply was exhausted, its substitutions recorded in the manifest),
  beyond the 2 points; so H-T-C, a seeded whole-task prefix of I's H-T documents at H-N-S's count (154 sequences,
  231 steps), against H-N-S. LENGTH_CENSORED (descriptive) in five primary cells. Before the fix: I 2,057, H-T-S
  614, H-N-S 161 (kept in scratch for the audit, never used).
- **Recovery on ONE L40S; am5m373kuq expanded to 55 GB (2026-10-30T21:18Z, as approved).** The live query for 2 x L40S
  (secure cloud, any datacenter and EUR-IS-2) returned no stock at 21:15Z; one L40S in EUR-IS-2 "Low" at $1.09/h.
  So one GPU and 55 GB (no historical checkpoint deleted). The expansion's 25 GB x $0.07 x 2 months ($3.50) is booked
  in the volume's storage record (`reserved_usd` 7.70, `expansions`), inside the phase application's storage line
  ($4.90); the phase envelope's run list does not carry storage, so the phase's cumulative is its runs plus $3.50.
- **Recovery priced from measurement** (`a_recovery_20261030_211948`): the six units' optimizer steps from the admission record (887 /
  231 / 231 per seed), the check's measured L40S step (6.214 s H-T, 5.6648 s H-N), 10 min fixed per unit, and the
  student evaluation's 3,917.1 s per unit (all of eval-set-1, L40S, the forecast's measured row) at the forecast's
  scenario factors: expected (step 1.0, evaluation 0.75) 10.48 h of work, conservative (1.25, 1.0) 13.26 h = 796 min.
  The planner at 796 min: all-in $19.36 over 1,050 min; issued expected $12.10, hard cap $20.00 (recovery envelope
  $58.97; phase spent $30.85 + $3.50 storage).
- **Teacher evaluation, both modes (eval-set-1, scorer v2, nucleus_v1, 40,960; secured archives re-hashed).** Static
  fluid formal core (714 items): thinking 573 (80.3%), non-thinking 442 (61.9%). Per axis, thinking / non-thinking:
  task-contained deduction 189/189 and 161/189, inductive rule discovery 130/142 and 90/142, compositional
  generalization 129/144 and 103/144, abstract/analogical 63/95 and 39/95, interactive adaptation 62/144 and
  49/144. No turn reached the context limit in either mode; the right-censored turns are degeneration-check stops
  (thinking 27 of 1,272 fluid turns, non-thinking 19 of 1,592). Static generated tokens: thinking median 1,998,
  p90 8,082, max 17,407, 57 of 576 over 8,192 (15 of them correct); non-thinking median 422, p90 1,019, max 3,584.
- **A scorer limitation for the maintainer (eval-set-1 is frozen; nothing changed).** The strict answer rule
  (`aadistill.evaluation.strict_answer`) reads `\boxed{}` or a line starting with "Final Answer:"/"Answer:" after
  markup characters only; the non-thinking teacher writes "### ✅ Final Answer:" (63 of its 100 GSM8K outputs), so
  55 of 100 score `no_final_answer` and GSM8K reads 38% (thinking 88%). A post-hoc diagnostic that admits any
  non-word prefix finds 38 of those 55 equal to gold -- beside the formal number, never in it. The S/C decision
  (static fluid, boxed answers: non-thinking 7 `unusable` of 714) is unaffected; the supporting math units and any
  non-thinking student that imitates this heading are. Changing the rule is a new scorer identity: the maintainer's.

<!-- logs/budget/decisions.md lines 14914-14964 -->
## 2026-10-31 (UTC) — Maintainer: Research A v1 stopped; v2 token-matched data, a new hybrid D4 full search (proposed), the lineage invariant and the final 3 x 2 matrix

- **Context.** Four maintainer briefs on 2026-10-31: (1) "Research A Immediate STOP and Token-Matched Data
  Completion"; (2) "Research A STOP, Token-Matched data completion and D4 Full Search plan review" (supersedes 1);
  (3) the calibration rule (reuse v1's hybrid calibration first, keep D4's Base/Reasoning-Heavy design and scale,
  references from the hybrid); (4) "Teacher-Student Lineage Invariant and Final 3 x 2 Training Matrix". And one
  answer in session: the base-corpus category corresponds to E1's corpus_v2 type by type.
- **Stop.** `a_recovery_20261030_211948` was stopped at the nearest persistence boundary: unit 6 (H-T-C s20260801)
  had trained 231/231 steps and persisted its checkpoint; its evaluation had just started and was killed. Pod
  deleted 08:07:47Z, provider confirms gone, observers closed; $11.9562 all-in. Five units trained and scored, the
  sixth trained and not scored; every product stays on am5m373kuq as Research A v1's historical evidence, none read
  or used by v2 (`runs/a_recovery_20261030_211948/closeout/maintainer_stop.json`).
- **Decision: scale by unique supervised tokens.** Per mode 5,923,021 = 2,960,507 (E1's base-corpus position) +
  2,962,514 (fluid); whole tasks; total excess <= 0.5%, category share within 0.5 points; no padding, repetition,
  cutting, re-rendering or lowered correctness (`configs/stages/stage-2/teacher_modes/token_matched_design.json`).
- **E1 audited.** E1's 2,960,507 tokens are corpus_v2's six types at about 1/6 each (openmath 494,130, gsm8k
  494,582, multihop 492,790, rag 493,581, code 492,837, tool calling 492,587), Thinking-2507-generated, hygiene-only
  acceptance (openmath 35.8% wrong, code and tool calling unverifiable), 352 traces cut. None is knowledge
  reasoning: math and code are learned procedure, rag and multihop read supplied evidence. Research A v1's
  "supporting" strata (math, code, answerability) are not E1: no GSM8K, no answerable reading, and an answerability
  stratum E1 never had.
- **Decision (maintainer, in session): the base-corpus category mirrors E1 type by type**, one fifth each:
  competition math (MATH train), GSM8K train, SQuAD v2 answerable, HotpotQA, code (MBPP capped at the smaller mode's
  supply, reasoning_core's code modules for the rest); tool calling dropped (no legal training source). E1's own
  prompts first (rendered byte for byte: 1,698 / 4,100 / 1,074 of 1,698 / 4,100 / 1,074 identical).
- **Fluid composition:** D4's increment cell shares; ProntoQA dropped from both modes (H-N admits 0 of 575: no
  verifiable step chain), its share spread inside deduction. Inside a cell, families toward the two modes' mean
  family shares, differences reported.
- **Supply audit ($0, `audit/supply_audit.json`).** Every sealed v1 record through the frozen verdict: H-T admits
  5,575,708 fluid / 2,200,042 supporting tokens, H-N 2,971,518 / 1,016,559 (V included). Refusals: H-N mostly
  incorrect answers (4,933) and repetition stops (1,242), H-T training-length limits (760). X's non-thinking
  records are reused where their cells are design cells.
- **Calibration audit ($0, `audit/calibration_coverage.json`).** D4's 4x profiles (180,000 scored positions each)
  with half per mode per cell: v1's sealed hybrid calibration covers H-T (one cell 829 short) but H-N only about
  27,500 of 90,000 per profile. 801 further D4-pool units in D4's cell order (`calibration_v2.jsonl`: all 801 in H-N,
  12 of them also in H-T) are generated; all held out of training.
- **New identity and grant.** Study A-TM (`token_matched_phase.py`, identity 0d39ad93 after the preregistration's v2
  amendment) with its own grant: ceiling $95.8883 = $142.19 - v1's $42.8017 (six sessions) - $3.50 storage; the
  A-D4 grant is closed for new work. order_v2: 80,771 new tasks, R0-R9 pass, disjoint from every v1 task, both
  calibration sets and eval-set-1's held-out prompts; 232 MB, kept outside git as a sha256-bound gzip.
- **Lineage invariant (maintainer).** A student starts from its own teacher's weights and is distilled by that
  teacher. Implemented at $0: `aadistill.training.lineage` (declared lineage vs observed KD teacher, snapshot weights,
  template, RoPE, student config and bytes, pack bytes; fail closed), called by the trainer at runtime when a config
  declares a lineage, by the training plan's config validation and by its launch admission.
- **Final matrix (maintainer):** A1 (hybrid Top-1, hybrid thinking), A2 (the same Top-1, non-thinking), C1
  (Thinking-2507 D4 Top-1 `fc28e0dd...`, Thinking-2507, D4-Augmented's pack), seeds 20260726 and 20260801: six runs,
  no other arm. C1's identities verified from the bytes (`audit/c1_identity_audit.json`): the pack's three files
  match h1pa.json, both parts' targets are Thinking-2507's, the Top-1's sha256 matches.
- **Not authorized and not run:** the hybrid D4 full search (`full_search_proposal.json`), any initialization,
  recovery or student evaluation, Research B.

<!-- logs/budget/decisions.md lines 14965-14998 -->
## 2026-11-01 (UTC) — Research A v2: the supplement completed, the token-matched data admitted; stopped at the maintainer's review

- **Context.** The supplement (study A-TM, one-use authorizations under `teacher_modes_token_matched_grant.json`)
  generates the hybrid teacher's missing thinking and non-thinking examples for the token-matched design, then the dev
  box admits A1's and A2's data at $0. Owner of the numbers: `docs/stages/stage-2/teacher_modes/TOKEN_MATCHED.md` A.
- **First session failed before science** (`a_supplement_20261031_092108`, $5.7873). Rounds 0 and thinking round 1
  sealed; non-thinking round 1 failed in 21.5 s before the engine loaded: `run_battery.py` read its JSON Lines input
  with `str.splitlines()`, which also splits at U+2028 (a GSM8K train problem carries one raw). Reproduced at $0;
  fixed in 7d31676f (the runner's input reader and the shard sealer split on "\n" only; closeout also pulls the
  runner logs). An ordinary engineering failure inside the envelope (P12.1).
- **Replacement** (`a_supplement_20261031_144618`, f0bcdcb3, hard cap $17.00 so that the supplement stays inside
  its original $23.00): replayed the sealed rounds without regenerating, then non-thinking rounds 1 and 2.
  `ALL_DONE`, $10.0816; pod deleted, provider confirms only `am5m373kuq`. Shards written by both sessions carry
  different `runner_sha256` values; no study consumer reads that field, and the runner's behaviour on the inputs
  both sessions generated is the same (the fix changes only how a line separator inside a record is read).
- **Admission: two dev-box defects found and fixed (e5d34d3a).**
  - The record reader skipped v1's calibration groups (`cal_`) but not the supplement's round 0 (`s00t_`, `s00n_`):
    `CALIBRATION_GROUPS` now names both.
  - **Code verdicts were not reproducible.** `aadistill.data.code_exec` ran the child with `-I`, which ignores
    `PYTHONHASHSEED`, so string hashing was random per process. One MBPP candidate (`d934be3a…`, unpacking
    `set(s)` into two names) passed in the supply audit and failed in the first admission, leaving the
    non-thinking MBPP cell 171 tokens short of its cap. v4 runs the child with `-s -P` and `PYTHONHASHSEED=0`. Of
    v1's 812 MBPP candidates it is the only hash-dependent one (seeds 0-3); it passes at seed 0 and is admitted,
    disclosed as a known false pass. Whether to drop it (171 tokens of the MBPP cap move to reasoning_core's code
    cell) is the maintainer's call.
  - `aadistill.training.lineage` (e151b84b) had not been declared in the core-change test; now declared with v4.
- **Result: `ADMITTED`.** A1 5,930,273 supervised tokens (+0.122%), A2 5,923,670 (+0.011%); category shares within
  0.060 and 0.005 points. A2's non-padding tokens are 4.2x A1's, so its training costs about 3.2x A1's per seed.
- **Exact budget (TOKEN_MATCHED.md, "Budget").** Inputs session $1.25-1.50, the hybrid full search $22.35-27.90,
  search storage about $5, six trainings $57.78: $86.38 expected, $92.18 conservative, against $80.0194 left in
  Research A and $81.6772 in the project. The gap ($6.36-$12.16) is reported; no cap is raised and no A100 is used.
- **Stopped here.** Nothing searches, initializes, trains or evaluates before the maintainer's independent review;
  Research B is not started.

<!-- logs/budget/decisions.md lines 14999-15066 -->
## 2026-11-01 (UTC) — Research A v2 after the maintainer's independent review: the $0 repairs, audits and re-costing; stopped at the paid boundary

- **Context.** The maintainer reviewed d2c3e1fd (TOKEN_MATCHED.md A–C, the type table, the profiles, the training
  plan, the budget). Accepted in principle: A1/A2's data; the matrix A1, A2, C1 on two seeds, three epochs, 8,192
  context, Top-200+tail KD + CE; the 13 types / 5 domains in both sets and modes, interactive adaptation excluded,
  reasoning_core / reasoning_gym training-only, no sixth domain; one L40S at micro-batch 1, D4's search otherwise,
  a ~300 GB network volume over `prune_weights`. Authorized now: only $0 repairs, audits, configuration, regression
  tests and the budget's re-estimate. Not authorized: the calibration top-up, the state evaluation's generation, the
  full search, the six trainings; Research B stays pending.
- **The MBPP false pass removed, data re-admitted** (`data/token_matched_admission.json`, `ADMITTED`). `d934be3a…`
  (171 supervised tokens; seeds 0/1/5/6 pass, 2/3/4/7 fail) is refused by the admission's new code-stability recheck
  (`code_stability.recheck`, before the isolation recheck: MBPP under hash seeds 0-7 and 0 twice, else the next
  candidate; program golds under the same seeds, else the task in both modes). By the registered rule the MBPP cap
  is the smaller mode's admitted supply, 38,431 -> 38,260, and the reasoning_core code quota +171; A2's reasoning_core
  code cell was already above it, so the selection gave the last tokens to SQuAD (+72) and HotpotQA (+75). A2:
  49,830 examples, 53,136 turns, 4,577 packed sequences, 5,923,646 supervised tokens (+0.011%, category 0.005
  points), 6,866 optimizer steps; pack rebuilt (`a583763d…`, `506e42e9…`, `e75c1ddd…`), the superseded one kept
  outside git. A1 byte-identical. No other verdict loosened; C1's pack untouched.
- **Code-stability audit** (`audit/code_stability.json`): 862 MBPP candidates (663 pass at every seed, 198 fail at
  every seed, 1 unstable: the one above); 1,029 training `controlled_code_execution` golds and the full search's 31
  program golds stable; 1,028 `dynamic_programming` tasks hash nothing and are not executed. Core
  `code_exec.run_asserts_across_seeds` (and a `hash_seed` argument whose default keeps every v4 verdict); tests in
  core and `teacher_modes/tests/test_code_stability.py`.
- **Mode-aware critical-token aggregation** (core, $0): a suite may declare `critical_groups` and each item its
  group; `state.critical_token_kl` (and the objective's `critical_token`) is then the mean over groups of each
  group's mean over its own classes (`group_balanced/v1`), recorded in the reduction semantics so the protocol id is
  new; a class with no scored position in its group is refused; undeclared suites (`state_eval@v1`) keep their values
  and ids. The hybrid binding requires one group per mode. Tests: `test_critical_token_groups.py` (the 60:40 flat
  weighting is shown and refused), mutation-checked.
- **Lineage / tokenizer gaps closed** (core `aadistill.training.lineage`, `train_stage3.py`, `training_plan.py`):
  - every unit's config carries `tokenizer_sha256`; A1/A2's tokenizer source is the hybrid's pinned files staged by
    sha256 (`artifacts/stages/stage-2/teacher_modes/tokenizers/qwen3_4b_1cfa9a72`), C1's the PCA directory; the
    lineage binds the files (the two teachers' vocabularies hash alike);
  - an unstated structural field is a refusal, and the gate reads the EFFECTIVE config (a config.json without its
    RoPE base loads at 10,000) before and after loading; C1's effective RoPE base is 5,000,000;
  - the initialization is bound by its search record (root id, shard-set hash reproducing D4's `6de20cc7…`,
    checkpoint sha256), not the declared model id;
  - a resume must carry the checkpoint's lineage stamp for this lineage and its verified initialization; staged
    initialization bytes are re-hashed.
  Tests for missing fields, wrong teacher, wrong RoPE, wrong tokenizer, wrong pack and resume mixing; the four new
  clauses mutation-checked. C1's two units pass launch admission on the dev box with nothing pending; A1/A2's four
  have no problems and wait only for the search's Top-1 (and the hybrid's shards, checked on the pod).
  Disclosed: v1's units named Thinking-2507's tokenizer files (identical vocabulary, pre-tokenized packs).
- **Full search** (`full_search_proposal.json`, revised): the micro-batch-1 numerical execution fingerprint
  `24787ea9…` (micro-batch 3 reproduces `e627f461…`); the L40S validation owed inside the search session (all
  operators at level 0, the evaluation under the new protocol id, the ranking, epsilon repeatability); completion
  conditions for the calibration top-up and the state evaluation; storage on a network volume without
  `prune_weights` — 350 GB, or 300 GB with non-Top-1 states retired after the evidence audit (maintainer); EU-NL-1 or
  US-TX-3. The per type and mode audit (`audit/full_search_data_audit.json`): 10 short calibration cells
  (string_induction and code in both modes, rag_evidence H-N; both profiles), thin H-T cells listed, state-evaluation
  queues ≥ 1.36x their expected need; training sources mapped to axes (types stand for 66.3% of the fluid quota,
  98.7% of the base-corpus quota).
- **C1's tool-calling sources** (`audit/c1_tool_calling_sources.json`): glaive-function-calling-v2 (482,892
  supervised tokens, Apache-2.0 tag, provenance undocumented: unproven) and xlam-function-calling-60k (9,695;
  CC-BY-4.0, research only, DeepSeek-generated rows: conditional) are both restricted, for the maintainer's ruling.
  C1 is not launched and the pack is not edited.
- **Budget re-estimated** (`plans/budget_v2.json`, provider facts `audit/provider_resources_20261101.json`):
  lower / expected / deadline $68.98 / $82.74 / $132.18 (inputs $1.13-2.65, search $22.59-41.41, volume
  $2.10-13.34, six trainings $43.16-74.78); with a $10 reserve $92.74 (minimum) and $142.18 (conservative). The state
  evaluation forwards about 1.0 M tokens (2.9 h over the search, not 0.9 h); trainings priced per arm from measured
  L40S steps (C1 3.6 s, A2 5.66 s, not 6.7 s); per-unit deadlines A1 6.35 h, A2 17.91 h, C1 8.54 h. Left: Research A
  $80.02, project $81.68, provider $79.23 with an $80 account spend limit. Minimum funding: Research A cap >= $154.91,
  project >= $879.06, provider +$13.51 and the spend limit raised; conservative: $204.35, $928.50, +$62.95. The
  maintainer's suggested $165 / $890 / +$25-30 covers the minimum with about $10 to spare, not every phase at its
  deadline; staged authorization phase by phase keeps the bound. These are requests, not changes: no cap is
  raised.
- **Stopped at the paid boundary.** No pod; only `am5m373kuq`. No cap raised, no A100.

<!-- logs/budget/decisions.md lines 15067-15094 -->
## 2026-11-01 (UTC) — Research A v2: execute A1 first (maintainer); the A1 phase's grant, inputs and drivers at $0

- **Decision (maintainer, 'Research A v2: Execute A1 First').** Complete A1 end to end -- the hybrid D4 full search's
  inputs, the search, A1's two seeds trained and formally evaluated -- with the 3 x 2 matrix unchanged; A2 and C1 are
  not trained or evaluated and consume no budget. A1's new spend has a hard cap of $77.00 (phase caps: inputs $2.65,
  search $41.41, 350 GB storage for 14 days $13.34, each seed $7.05), inside Research A's $142.19 and the project's $868,
  neither raised; no A100; stop on any protocol change, quota shortfall, deadline overrun, lineage/hash gate failure,
  cap or provider limit. Research B pending; no merge.
- **Grant amended** (`approvals/teacher_modes_token_matched_grant.json`): sessions ceiling $79.5289 (the supplement's
  $15.8689 + $63.66), per-kind caps inputs $2.65 / search $41.41 / train_a1 $14.10 (enforced at issue; the
  supplement closed at 0), the new volume's $13.34 reserve outside the session envelope, so all new spend <= $77.00.
- **Corrected:** the provider's `spendLimit` $80 is per HOUR (provider docs), not a cumulative cap; the 2026-11-01
  review report and budget_v2 had read it as cumulative. The cumulative provider constraint is the balance ($79.22).
- **State evaluation re-queued before any generation** (the maintainer's minimum of 5 independent tasks per (type,
  mode), registered in `build_state_eval_hybrid.SE_MIN_TASKS` and `inputs_protocol.json`): queues at 2x the expected
  need (2,459 prompts; 1,716 of the first build's 1,722 unchanged in place), code prompts re-exported at the same seed
  bases with reasoning-core 0.5.0 (supersets of the first exports), the isolation proof regenerated (R1-R4, R7, R9 pass;
  0 shared prompt keys, ids or contents with calibration). Cost unchanged: the pod takes each queue in order only until
  its quota and minimum are met.
- **Calibration top-up** (`tasks/calibration_topup_v1.jsonl`, `audit/calibration_topup.json`): 22 string_induction
  units (refill + reserve, D4's order) and the 14 code prompts in both modes. rag_evidence H-N was not short: its two
  refill units were the ones the supplement's isolation check had removed (R2); passed over, the existing records reach
  its quota. Calibration quotas unchanged; cells under 5 tasks are reported THIN.
- **Drivers at $0:** `inputs_session.py` (kind `inputs`), `freeze_state_eval.py`, `full_search.py` (kind `search`);
  tests with a fake teacher.
- **Blocked on the provider:** L40S secure stock is currently only in US-MO-1, which has no network storage; the phase
  needs a datacenter with both (EU-NL-1, US-TX-3, US-IL-1, US-NC-1). Nothing is created until one has both.

<!-- logs/budget/decisions.md lines 15095-15111 -->
## 2026-11-01 (UTC) — Research A v2, A1 phase A done: the inputs generated, the suite frozen, the profiles complete

- **Session** `a_inputs_20261101_125916` (one L40S, US-TX-3, volume `4rhubprswo`): pod `q5prmo0lqbvemn` created at
  13:45 after a $0 create window (no L40S anywhere 12:58-13:45), `ALL_DONE` in 30.9 min, pod deleted, provider confirms
  gone. $0.5713 all-in of the $2.65 kind cap. Two earlier launches were refused at $0 with nothing created
  (`a_inputs_20261101_125520`: 90 planned minutes over the cap; `a_inputs_20261101_125709`: a single create with no
  stock); each consumed its one-use artifact.
- **Calibration** (`hybrid_d4_profiles.json`: COMPLETE, 0 short cells): Base H-T 103,961 / H-N 93,123 scored positions
  (565 items, 472,966 tokens); RH 105,057 / 93,149 (377 items, 339,452 tokens). Thin cells (under 5 tasks) are reported,
  quotas unchanged. The profile document now declares its sources, sample rule and leakage exclusions (the core
  `CalibrationProfile` requires them; caught by the search driver's $0 check-only run).
- **State evaluation** (`audit/state_eval_hybrid_freeze.json`: FROZEN): 1,135 items, all 26 (type, mode) cells at
  >= 12,000 scored positions and >= 5 tasks; H-T 146 items / 192,246 positions, H-N 989 / 158,169; every critical
  class present in each mode's group. Measurement protocol id `1c8305246073213e58d0c1098ba4e4e0` (group_balanced/v1).
- **Search driver $0 check-only** with the real inputs: config hash `1dcae927...`, the evaluator's protocol id equals
  the frozen record's, numerical execution fingerprint `24787ea9...` (micro-batch 1). Phase B next.

<!-- logs/budget/decisions.md lines 15112-15165 -->
## 2026-11-03 (UTC) — Maintainer: six base-corpus types for A1, A2 and C1 (A1-6cat, A2-6cat, C1-6cat); the $0 design, source review and C1 replacement audit

- **Context.** The maintainer's brief "Thinking-2507 六类数据对照方案补充" (2026-11-03), after A1's phase completed.
  Only $0 design, source audit, data protocol and feasibility analysis are authorized: no teacher generation,
  full search, student training or formal evaluation, no pod, no download or generation of data assets, no raised
  cap. Owner of the numbers: `docs/stages/stage-2/teacher_modes/SIX_CATEGORY.md`.
- **Decision (maintainer).**
  - A future A1 retrains with the base-corpus category back at six types, about 1/6 of its supervised tokens each.
  - C1 uses tool-calling data of the same kind, source and task composition as the new A1, generated natively by
    Thinking-2507. It never uses D4-Augmented's Glaive / xLAM records.
  - C1's change is limited to replacing the tool data (plus the re-packing that forces). Its model, D4 Top-1
    (`fc28e0dd…`), Top-200 + tail KD, CE 0.25 / KD 1.0 / T 1.0, 3 epochs, seeds and evaluation are unchanged.
  - Steps are re-derived, and the historical D4 packing strategy is kept and disclosed.
  - Three identities are kept apart: Historical D4-Augmented, C1-6cat and A1-6cat. A2-6cat shares A1-6cat's recipe
    and Top-1 with its own mode's outputs.
  - No full search is re-run. A tool-calling state evaluation may be prepared as a separate version that is never
    applied retroactively.
- **Done at $0.**
  - **Source review** (`audit/tool_calling_source_review.json`; 25 sources, read only, eight re-checked
    independently). No source is covered outright. Proposed under conditions:
    - Toucan-1.5M (Apache-2.0; per-row generator allowlist; replay of recorded MCP responses);
    - the two NeMo Gym Pivot sets (CC-BY-4.0; trajectories rebuilt so that the teacher runs from step one);
    - WorkBench (MIT; regenerated template tasks; executable sandbox with a final-state check).
  - **Excluded:**
    - by rule T3: xLAM, Glaive and every set built from them (When2Call train included, by default);
    - unproven, OpenAI-generated or non-commercial: ToolACE, ToolBench, APIGen-MT, ToolScale;
    - benchmarks, evaluation-only: BFCL, tau-bench, ToolSandbox, NESTFUL, API-Bank, ToolHop.
  - **Gaps with no legal deterministic source:** parallel calls with gold arguments, "ask for the missing
    parameter", and an MCP success check beyond recorded-trajectory agreement.
  - **Pool design** (`configs/stages/stage-2/teacher_modes/six_category_design.json`): `tool_pool@v1`, seven
    categories with proposed shares, splits by tool family, isolation T1–T5, and a 6,144-token prompt bound.
  - **Generation and verification protocol:** each teacher's template and preset; run_episodes' loop; protocol,
    schema, gold, execution and task-success checks; whole-episode admission; only native assistant ids supervised.
  - **C1 replacement audit** (`c1_tool_replacement.py` → `audit/c1_tool_replacement.json`):
    - every tool turn sits in a tool-only sequence, so the 1,479 training sequences to replace (1,610 turns, 492,587
      supervised tokens) and the 6 validation sequences (13 turns, 12,624) are listed;
    - 989 training and 10 validation sequences are kept byte for byte;
    - the `glaive-000941` train/validation crossing leaves with Glaive;
    - the target is 492,587 (−0.168% from 2,960,507 / 6).
  - **Feasibility:** step and cost method with lower / expected / upper per seed: A1-6cat $4.02 / $4.79 / $7.97,
    A2-6cat $11.29 / $14.02 / $26.15, C1-6cat $3.42 / $4.98 / $9.79. Six trainings $37.46 / $47.58 / $87.82;
    generation about $3.3–4.4 with a pilot. Beyond the A-TM envelope's $29.92: a new budget decision.
  - **Persistence** (`audit/six_category_persistence.json`): the hybrid Top-1 has one copy, on `4rhubprswo` (reserve
    to 2026-11-15T12:55Z). The D4 Top-1, `D4A_merged_whole`, A1's trained models (archive) and D4-Augmented's
    evidence were re-hashed today on the dev box and/or relay.
- **Owed to the maintainer:**
  - the source ruling (including the Pivot reconstruction and whether G2 agreement counts as task success);
  - the category shares and the prompt bound;
  - a tool-calling evaluation (eval-set-2): eval-set-1 has 5 formal-core tool prompts;
  - volume `4rhubprswo`'s lifecycle, or a second copy of the hybrid Top-1;
  - phase-by-phase authorizations: pool construction, a generation pilot, the three lineages' generation, the six
    trainings.
- **Not authorized and not run:** anything paid; A2, C1, C1-6cat, A1-6cat, A2-6cat; Research B; a merge.

<!-- logs/budget/decisions.md lines 15166-15218 -->
## 2026-11-03 (UTC) — Maintainer: sequential packing for Stage-1 forwards and Stage-3 training; Research A's packed round prepared at $0; stopped at PREPARATION_BLOCKED

- **Context.** The maintainer's brief "Stage-1 Forward / Stage-3 Training Packing 重构及 Research A 前置准备"
  (2026-11-03). Authorized: code, data protocol, $0 data preparation, tests and cost estimates. Not authorized: any
  full search (hybrid or Thinking-2507), any student training, formal evaluation, paid teacher generation, a new GPU
  resource, a change to `main`, deleting a checkpoint with a consumer. Owner of the numbers:
  `docs/stages/stage-2/teacher_modes/PACKED_ROUND.md`.
- **Decision (maintainer).**
  - Stage-1 search forwards and Stage-3 recovery / SFT / KD training: random shuffle → sequential packing (the
    maintainer's `packing_conversation`, `truncate=True`) → standard causal attention, continuous positions. No best
    fit, no `document_isolated` in new experiments.
  - Stage-5 on-policy distillation: the context is fixed before rollout; no random packing; standard causal
    attention on the real context; rollouts never re-composed.
  - The changed Stage-1 input distribution means the hybrid full search is re-run (later, under its own
    authorization), with tool calling in calibration and state evaluation.
  - The base-corpus category is six types at about 1/6 each (supporting ~2,960,507 and fluid ~2,962,514 unique
    supervised tokens); A1-6cat, A2-6cat, C1-6cat each follow their own teacher lineage.
- **Done at $0.**
  - Core: `aadistill.data.sequence_packing` (the reference function verbatim; the prefix-restart materialization;
    the sha256-keyed shuffle; token accounting); `token_documents.pack_sequential` and `MaskedDocument`; the Stage-1
    packed forward context through every forward consumer, its identity in operator configs, protocol ids, the
    search config hash and the statistics-cache key; AGENTS.md P19; the rollout context contract.
  - Forward baseline version 2 selected (`initialization_forward_baseline_v2.json`, fingerprint `1dcaad69…`):
    D1's method unchanged, read in the packed context. Version 1 is listed as superseded and stays loadable;
    Research A v2's and Stage-0's drivers pin it, and the v2 search's identities reproduce exactly (config hash
    `e8a43631…`, protocol `1c830524…`).
  - Audits on existing data (`audit/packing_audit.json`): Stage-1 sets pack into 64 / 47 / 131 sequences with
    10–13% of scored positions re-scored in fragments; A1's documents into 1,288 sequences (1,102 isolated) with
    1,110,226 repeated supervised tokens (18.7%), A2's into 4,935 (4,577) with 257,500 (4.3%); C1's kept 3,681
    sessions into 1,042 sequences with 23.3% repeated. On this data `truncate=False` gives the same sequences.
  - The new search's driver and a $0 dry run over v1's inputs; its cost estimate $23.72 / $32.43 / $42.14 (proposed
    cap $46.35); the three trainings' plan $37.82 / $50.38 / $85.18 for six trainings.
  - The five existing base types re-selected at 1/6 each from the verified records (`data/six_category_selection.json`:
    no shortfall; A1-6cat 5,436,912 and A2-6cat 5,430,311 supervised tokens before tool calling).
- **Tool calling, code and review.** The chain from source rows to trained arms is written and tested at $0
  (`aadistill.data.tool_calls`; `run_battery --env-factory`; `tool_episodes`, `tool_admission`, `tool_pool`,
  `tool_session`, `packed_inputs`, `packed_packs`; `PACKED_ROUND.md` section 5a). The sources are CANDIDATES under the
  maintainer's review, none approved (`audit/tool_calling_source_review_v2.json`): recommended base Toucan-1.5M (real
  MCP executions) plus the NeMo Gym Pivot pair (deterministic per-step gold); Nemotron-SFT-Agentic-v4 conditional on
  its OpenMDW-1.1 terms, GLM-5.2 output terms and tool-set provenance; Nemotron-Agentic-v1's `tool_calling` subset out
  (Glaive tool sets), its `interactive_agent` on hold; ToolACE not recommended. Toucan's SFT config assembles dry into
  91,044 tasks over 5,401 tool families, every category in every split.
- **Blocked.** Tool calling: the maintainer's ruling on the candidates, then the paid teacher-native generation.
  Calibration v2 and `state_eval_hybrid@v2` (and so the search) wait for those items; the three packs wait for the
  tool turns.
- **Budget.** Position read 2026-11-03T09:06Z: $836.73 committed of the $868.00 cap, $31.27 left; 0 pods; volumes
  `4rhubprswo` and `am5m373kuq`. The Full Search Authorization (generation + search, ~$37 expected) needs a raised cap.
- **Risks / owed.** The fragments' repeated exposure under `truncate=True`; the step-level loss weighting
  (reading carries 1.13–1.28x its exposure share, unchanged from the isolated packs); the non-thinking tool
  state-evaluation floor; the v2 Top-1's single copy; eval-set-2 for tool-call success; whether a Thinking-2507
  packed search is wanted (not needed for C1-6cat as registered; ~$35–50).
- **Revisit when:** the maintainer rules on the items above.

<!-- logs/budget/decisions.md lines 15219-15265 -->
## 2026-11-03 (UTC) — Maintainer: independent review of the packed round (649d25dd); fragments accepted, formal data counted before packing; $0 repairs

- **Context.** The maintainer's "Research A Packed Round 独立审查修复（Maintainer 修订版）" reviewed
  `research/teacher-modes-and-projected-residual@649d25dd`. Stage-1 / Stage-3 random sequential packing,
  truncate=True and standard causal attention were judged correct; the core and its consumers stay.
- **Decision (maintainer).**
  - The packing behaviour `prefix_restart_v1` is the accepted protocol. A fragment's positions count in CE/KD and KL;
    there is no context-only mask, no extra supervision mask and no loss re-weighting. It is no longer a decision owed.
  - Every formal data volume, proportion and quota is counted BEFORE packing (examples, turns, unique supervised
    tokens with their reasoning / answer / tool-calling split, fluid : supporting 50:50, six supporting types ~1/6,
    calibration and state-evaluation unique scored positions and their quotas, critical-token counts). Packing-layer
    counts are packing / compute / exposure measures only. Recorded in AGENTS.md P19 and `stage3_packing`.
- **Repairs ($0).**
  - `tool_pool.py` v2:
    - splits per atom: a declared MCP server, or a tool no declared server owns;
    - a task whose atoms disagree is refused, so no atom is in two splits;
    - decontamination against eval-set-1 (prompt keys, 13-gram containment, tool names and identities) and against
      the pinned BFCL v3 / When2Call / API-Bank / tau-bench / ToolSandbox copies (`tool_benchmarks.py`);
    - T4 between splits, and replay conflicts refused;
    - the length bound run by `main` through each teacher's tokenizer and template;
    - exclusions counted by reason, source, category and split.
  - `tool_sources_toucan.py`:
    - parallel means two or more calls in one step;
    - an error is one the response reports; `error_recovery` is split into `corrected_retry` and `tool_failure`;
    - conflicting recorded responses are listed, never chosen;
    - every tool is attributed to its server.
  - `aadistill.data.tool_calls.verify_episode` reports `LEVELS`: protocol, schema validity, recorded execution, step
    gold, tool selection, task success. A level without a verifier is `None`, and a target-tools check is tool
    selection.
  - `tool_session.py` runs each lineage under its own kind (`tool_generation` / `tool_generation_t2507`). Both pass
    the L40S teacher gate.
  - `packed_packs.py`:
    - every validation document is kept (the 16-sequence cap dropped part of A1-6cat's validation);
    - the tool type is cut to its target, as whole episodes in the frozen order;
    - the six-type / fluid shares are checked before packing;
    - the validation coverage gaps are listed.
  - Outdated source statements fixed in `tool_generation_protocol.json` and `six_category_design.json`.
- **Evidence.**
  - `audit/tool_pool_dry_run_v2.json`: Toucan dry pool, 82,083 of 119,287 admitted. Refused: T5 25,107, atoms
    across splits 5,707, between-split near-duplicates 2,199, eval-set-1 tool names 1,878, replay conflicts 1,321,
    length 990, benchmark prompts 2. Every task verifies tool selection at most.
  - `audit/experiment_suite_baseline_20261103.json`: the four experiment failures reproduce at `b7ee0c93` and
    `c861d704`.
- **Not authorized and not done.** Paid teacher generation, the formal full search, student training, new GPU
  resources, a merge to main.
- **Revisit when:** the maintainer completes the source admission review and the phased budget review.

<!-- logs/budget/decisions.md lines 15266-15311 -->
## 2026-11-03 (UTC) — Maintainer: independent review of 77be6e13; bounded tool generation, pool identity, cross-split prompts, fail-closed schema and caches, Pivot; $0 repairs

- **Context.** "77be6e13 独立复核结论及剩余修复" confirmed the packing protocol, the pre-packing accounting, CE/KD/KL
  and loss normalization (kept, no further ruling owed) and the earlier repairs. It found execution-chain defects to
  repair at $0 before any paid authorization is reviewed.
- **Repairs.**
  - P0, bounded generation. `tool_generation_plan.py` and `bounded_plan` in `tool_generation_protocol.json`.
    - Targets per lineage, mode, split and category, in the consumer's unit before packing: training supervised
      tokens by the design's (unchanged) shares; calibration 4,200 and state evaluation 12,000 scored positions;
      validation as registered.
    - Frozen orders; rounds stop at the target; a hard bound at the pessimistic-yield prefix; SHORTFALL recorded.
    - `tool_session.py` runs rounds (round inputs carry each task's system text: `run_battery` renders a task's own
      `system`) and verifies on the pod. Admission, packs and packed inputs select by the same rule.
    - Priced over the dry pool: $2.27 / $3.62 / $10.31, cap $11.34, replacing the unbounded $4.4 / $6.6. The session
      would have generated about 238,790 first candidates; the plan expects 4,698 tasks, 8,547 at the bound.
  - P0, pool identity.
    - `pool.json` (schema v3) registers every split file's sha256, count, sources and order, and a content sha256.
    - `load_pool` re-verifies all of it at every read: the session, admission and plan building. It fails closed.
    - The tool kinds bind `pool.json` and the plan.
  - P0, cross-split prompts. T4 now also refuses an earlier split's exact prompt key and tool identity. A regression
    covers a templated prompt repeated across servers.
  - Schema and caches.
    - `aadistill.data.tool_calls.schema_problems` enforces the common assertion keywords; any other keyword fails
      closed. The pool refuses such tasks up front.
    - `tool_benchmarks.fetch` re-verifies every registered file and now also pins the T3 lineage sources: xLAM-60k
      @26d14ebf and Glaive-v2 @e7f4b645, the latter downloaded as a decontamination reference only.
  - Pivot. `tool_sources_pivot.py` rebuilds tasks from the first user turn (step gold, partial replay).
    - Conversational: 9,051 tasks.
    - Function-Calling fails T3: 15 of its 78 rebuildable tasks repeat xLAM / Glaive prompts.
  - Records and tests.
    - `mixed_governance.position` accepts a closeout's provider-confirmed teardown when the launcher's gate refused
      (a_search_20261101_153803: outcome.json `provider_confirms_gone` true, reconciliation `[]` / 404;
      runtime/session.json never edited).
    - Three historical test literals now read their records: the $868 cap, am5m373kuq's $7.70 reservation, the live
      volumes.
    - An end-to-end consumer regression: pool → plan → admission → profiles, suite and freeze → the C1-6cat pack →
      plan binding.
- **Evidence.**
  - `audit/tool_pool_dry_run_v3.json`: 83,764 of 128,338 tasks admitted, content 811f4870….
  - T3 signature matches are counted, not refused: refusing them removed 20,536 real MCP tasks through 22 generic
    API signatures.
  - `audit/pivot_conversion_v1.json`; `plans/tool_generation_plan_dry_run.json`.
- **Not authorized and not done.** Teacher generation, the full search, student training, formal evaluation, GPU
  resources, a merge to main.
- **Revisit when:** the maintainer admits the sources and reviews the phased budget.

<!-- logs/budget/decisions.md lines 15312-15348 -->
## 2026-11-03 (UTC) — Maintainer: third review of acbbbbfb; per-category gates and the consumers' identity; source preparation allowed, not generation

- **Context.** "acbbbbfb 第三轮独立复核" confirmed the bounded generation, the pool manifest, cross-split isolation,
  the validator, the Pivot converter, the budget reconciliation and the consumer regression. The packing protocol,
  the pre-packing accounting, CE/KD, loss normalization and the Stage-5 boundary stand. Two $0 repairs remained.
- **Decision (maintainer).**
  - Toucan SFT and Pivot Conversational may be prepared as priority candidate task sources, keeping their licence,
    revision, attribution, provenance and verification level.
  - Pivot Function-Calling is not adopted; Nemotron-SFT-Agentic-v4 stays deferred.
  - This is not a paid generation authorization. The $11.34 estimate is not approved; the L40S pilot decides the
    real cost.
- **Repairs.**
  - `packed_inputs.tool_cell`: a calibration tool cell or a state-evaluation mode is met only when every category
    meets its own share and task minimum. Another category's surplus never covers it, and a category with no
    admitted episode is short. An unapproved SHORTFALL or THIN freezes nothing; `bounded_plan.approved_shortfalls`
    is empty.
  - `tool_generation_plan.verified` is now the one identity check for the session and every consumer
    (`for_consumers`).
    - Pool side: `load_pool` re-verifies files, counts, sources and orders, and a content sha256 that now covers the
      orders.
    - Plan side: the plan must bind pool.json's exact bytes, the protocol, the design shares and the approvals, and
      its cells must equal a rebuild.
  - Regressions: total met but a category short or thin refuses the freeze; only an approval lets it freeze; an
    edited order with the old content sha, a rewritten pool.json, an edited target, bound, approval or share all
    refuse, including through `packed_inputs` and `packed_packs`.
- **Evidence.**
  - The dry pool rerun is byte-identical except its new content sha `98fed03b…`.
  - `verified` passes at full scale in 10.8 s.
  - `audit/schema_arguments_shortfall.json`: non-thinking training reaches 43,277 of 74,013 tokens and state
    evaluation 823 of 1,800 positions at the expected yield. This refuses the A2-6cat pack and blocks the suite's
    freeze, hence the search.
  - Options: call-only gold episodes (minimal; approve the episode shape), WorkBench G1, or an approved SHORTFALL;
    Toucan relabelling is rejected.
- **Not authorized and not done.** Generation, search, training, formal evaluation, GPU resources, a merge.
- **Revisit when:** the maintainer rules on the schema_arguments option and the phased budget.


<!-- logs/budget/decisions.md lines 15349-15407 -->
## 2026-11-04 (UTC) — Maintainer: review of fc6fa1d6; data selection, proportion validation, admission / freeze and packing separated; the agent's share check withdrawn; schema_arguments options compared at $0

- **Context.** The maintainer's review of `fc6fa1d6` kept the scientific protocol unchanged:
  - the packing rule;
  - pre-packing accounting;
  - the per-category gates;
  - the unified pool / plan identity;
  - the isolation rules and the source directions (Toucan SFT and Pivot Conversational prepared; Pivot
    Function-Calling not adopted; v4 deferred; Glaive and xLAM references only).

  It ruled that the proportion validation must stay but be independent of the packing, and asked whether
  `stage3_packing.share_check` matched the frozen tolerance.
- **Decision (maintainer).** Four functions:
  1. selection;
  2. proportion validation, a reusable pure function;
  3. admission / freeze, which accepts only approved exceptions;
  4. sequential packing, which knows no proportion and may only verify its input against the frozen manifest.

  A workflow runs them in order and refuses formal training material whose admission failed. The tool-calling
  categories' internal proportion stays the plan's own protocol and is not the six-type check. Calibration and state
  evaluation keep their registered domain and mode weights. Option 1 and option 2 were to be compared at $0, with
  neither implemented. No SHORTFALL is approved.
- **Implemented.**
  - Core: `aadistill.data.mixture.validate_proportions(counts, quotas, shares)`. It takes generic keys and the caller's
    tolerances, and imports and packs nothing.
  - `packed_packs.py`: `select` -> `proportions` (with `registered_quotas`) -> `admit` (writes
    `<pack>/data_manifest.json` sealed by `content_sha256`, or raises `AdmissionError` and writes nothing) -> `pack`
    (input = the manifest's documents, else refused; `pack_sequential` at `stage3_packing`). `build` is the workflow.
  - `verify_pack` is the formal consumer's check, called by `packed_training_plan.bind`. It requires an admitted,
    unchanged manifest, exactly its documents, and the design's packing spec.
  - `packed_round_design.json`: the new `data_admission` block, with `approved_exceptions: []`. `share_check` is removed
    from `stage3_packing`.
- **Tolerance finding** (`audit/proportion_tolerance_audit.json`). The withdrawn check (introduced at `77be6e13`, the
  agent's own, never approved) is not the registered rule. The registered rule is
  `token_matched_design.json :: scale.tolerance` with its whole-task selection:
  - fluid and supporting each at least their targets, and the total at most 0.5% over;
  - fluid's share within ±0.5 points;
  - each type within one largest whole unit per selection cell;
  - C1's kept types and fluid exact.

  The withdrawn check had no floor, allowed fluid ±1 point, did not bound the total, and was wider for most types. All
  three arms' real five types and fluid pass the registered rule.
- **Options for the non-thinking schema_arguments SHORTFALL** (`audit/schema_arguments_options.json`,
  `schema_arguments_audit.py`).
  - Option 1: 1,595 training and 22 state-evaluation call-only candidates. Non-thinking training reaches 85,015 of
    74,013 at the expected pass rate. State evaluation reaches about 1,399 of 1,800, because a call turn is about 50
    tokens; reaching 1,800 needs a pass rate of at least ~0.70.
  - Option 2 (WorkBench@49c7dfd0, MIT): only 2 of 69 templates are single-call schema_arguments, with one tool.
    WorkBench is one environment, so it falls in one split (state evaluation: 4%). It cannot supply state evaluation
    under the frozen isolation.
- **Corrections.**
  - `audit/schema_arguments_shortfall.json` had three `$0` expanded to `/bin/bash`; restored.
  - Its option-1 state-evaluation reach ("about the target") assumed 40–120 tokens per call turn; corrected.
- **Not authorized and not done.** Option 1 or 2, generation, search, training, formal evaluation, GPU resources, a
  merge. The $3.62 / $11.34 and $32.43 figures remain estimates.
- **Revisit when:** the maintainer chooses the schema_arguments option. After the pilot measures the pass rate, the
  state-evaluation remainder.


<!-- logs/budget/decisions.md lines 15408-15458 -->
## 2026-11-04 (UTC) — Maintainer: fourth review of 647eea0e; report and pack identity, the single-step gold tool call at $0, the token identity audit's failure, the L40S pilot application

- **Context.** The maintainer accepted and froze the packing protocol (seeded shuffle, sequential packing, truncation,
  standard causal attention; `prefix_restart_v1`; Stage-5 unpacked), pre-packing accounting, the four-step decoupling,
  the withdrawn tolerance, CE/KD, Top-200 + tail, loss normalization, the measurement identities, the pool / plan
  identity and the seven-category gates. Two identity gaps (P1) and option 1's implementation remained.
- **Decision (maintainer).**
  1. The admission must bind the proportion report to the selection it validated, without validating again and
     without coupling validation to packing.
  2. The training binding must verify the actual packed tokens and supervision against an identity fixed at packing,
     not document ids, the rung, the spec or a hash recomputed at binding.
  3. Option 1 is accepted in principle as `single_step_gold_tool_call` for the non-thinking `schema_arguments` gap:
     $0 code, conversion, static audits and synthetic tests only. No SHORTFALL is approved; no share, quota or 5-task
     floor is lowered; calibration and state evaluation may not be COMPLETE while short; WorkBench is not the route.
  4. Diagnose `test_the_token_identity_audit_regenerates_identically`; record the environment-blocked tests; recover
     A2's missing task from the frozen records; prepare (not run) an L40S pilot application.
- **Implemented.**
  - `packed_packs.selection_identity` / `report_problems`: the report carries `selection_sha256` (every document's id,
    data type, category, unit, supervised tokens and token content with its mask, per split; the tool cells; the
    sources; the quota designs) and `report_sha256`; `admit` recomputes the identity and refuses another selection's
    report, an edited report and any drift after the validation; the manifest records `selection_sha256`.
  - `packed_packs.pack` records `packed_content_sha256` (ids, supervision mask, content mask, named, dtype- and
    shape-normalized, with the training-sequence count) before writing; `verify_pack` recomputes it from `blocks.npz`,
    reads every document back from its final placement, checks it against the manifest and re-packs them, which must
    reproduce every sequence and placement; the bound lineage carries it. One changed token, a mask bit, a replaced
    file and a forged pack with a re-sealed identity are refused.
  - `single_step_gold_tool_call@v1` (`six_category_design.json :: protocol.episode_shapes`): core
    `verify_episode(unexecuted_final_call=True)` (the calls must exist, carry no response, pass protocol, schema and
    gold; `recorded_execution` None); `tool_episodes` (the shape's task rules, the environment ending after the call,
    nothing after the call but the stop token, levels protocol + schema_validity + step_gold); `tool_sources_pivot`
    (Conversational trajectories skipped only for an unanswered first gold call, structured -> 1,709 tasks;
    unstructured first calls, 7,034, counted and not converted); `tool_pool` schema v4 (full episodes first in every
    split's frozen order, then single steps; T5 keeps the full episode); `tool_admission` counts by shape.
  - Dry pool v4: every earlier task admitted as before, in the same split and relative order; single steps admitted
    1,560 training, 72 calibration, 22 state evaluation, 19 validation, 1 reserve (35 refused by the screens). Plan:
    every thinking-mode and Thinking-2507 cell unchanged; non-thinking `schema_arguments` training expected 891 tasks
    (bound 1,928) and state evaluation all 29; price $2.27 / $3.72 / $11.01, cap $12.11
    (`audit/single_step_supply_audit.json`, `plans/tool_generation_plan_dry_run.json`).
  - Token identity audit: the first 8,192-token packed forward in a fresh process moved by up to 1.2e-4 against an
    identical second forward on eight threads (14 of 90 processes), never on one thread (0 of 30); the probe now runs
    on one intra-op thread, recorded as `intra_op_threads: 1`. Assertion and 1e-9 tolerance unchanged.
  - A2's missing task `79c86b17e0b933ee3483` (MBPP, 14 supervised tokens) recovered from the v1 store, admitted, not
    isolation-flagged; with it the five types and fluid equal the selection record (`audit/a2_recovery_audit.json`).
  - The L40S pilot application (`logs/budget/applications/research_a_tool_pilot_2026-11-04/application.json`): 794
    hybrid tasks, one round, $0.97 / $1.14 / $1.64, hard cap $1.80. Not authorized.
- **Not authorized and not done.** Paid generation, the pilot, the packed search, training, formal evaluation, a pod,
  a cap change, any SHORTFALL approval, deleting from `4rhubprswo`, a merge.
- **Revisit when:** the maintainer rules on the pilot application and the source admission; after the pilot, on the
  measured state-evaluation supply of non-thinking `schema_arguments`.


<!-- logs/budget/decisions.md lines 15459-15497 -->
## 2026-11-04 (UTC) — Maintainer: fifth review of 2468c1aa; truncation verified at binding, V1's tail rule on every call turn, the L40S pilot's $0 execution preparation

- **Context.** The maintainer accepted the report–selection binding, the packed-content check, the single-step gold
  tool call and the token identity repair, and kept every frozen protocol (packing, pre-packing accounting, the
  four-step decoupling, CE/KD, KL, loss normalization, the proportions). Three items remained, plus the pilot's
  preparation.
- **Decision (maintainer).**
  1. `verify_pack` must stay strict and accept documents the formal `truncate=True` packing truncates (not by changing
     the packing or excluding overlong documents).
  2. V1's registered tail rule (nothing but whitespace after the last `</tool_call>`) must hold for full episodes'
     call turns, not answer turns, for new data; historical data and identities untouched.
  3. The 794-task pilot design is accepted in principle; prepare its execution at $0: its own kind, plan identity and
     refusals, the session wiring, candidates and resumption, GPU telemetry, the hard cap with setup, execution,
     teardown and storage, the live re-read before launch, L40S only, the refusal paths, a pilot-only source
     admission, and a re-verified application. Not a paid authorization.
- **Implemented.**
  - The admission freezes the documents beside the manifest (`data_documents.npz`, sha256 in the manifest, schema
    `data_manifest/v2`); `verify_pack` checks them and re-packs them by the formal algorithm, which must reproduce
    every sequence and placement -- truncation and prefix restarts included. Regressions cover an overlong example
    (truncated tail, restarts, unique supervised tokens counted whole, binds) and tampering with the truncated
    placement or the frozen documents.
  - `tool_verification@v2` (`tool_episodes.text_after_last_call`, registered in `six_category_design.json`, recorded
    by every admission). `audit/v1_tail_audit.json`: 0 of the hybrid's 22 recorded call turns have text after the
    call; Thinking-2507 has no recorded raw tool output locally. No measured change to the admission set or cost.
  - The pilot: `tool_pilot.py` (frozen cells and a 4.8 MB task file with every task's sha256 instead of the 700 MB
    pool; the pilot-only source admission, PREPARED and unsigned; GPU and engine telemetry; the runner's hard cap;
    the application); kind `tool_pilot` in `token_matched_phase.py` (teacher generation only; refuses without the
    grant's cap, the L40S check, the frozen files or the signed admission; L40S only at launch);
    `tool_session.py --pilot` (one round, second candidates for refusals only, resumption through sealed shards);
    `run_battery --engine-metrics` (preemptions, KV-cache usage).
  - Hard cap by the runner's own arithmetic: the plan-priced $1.80 did not include the runner's contingency and
    reserves. Option A: $1.80 with 27 driver minutes (all-in $1.79 at $1.19/h), the expected workload. Option B:
    $2.50 with 55 minutes ($2.50 at $1.19/h), the upper workload in one session. Live position 2026-11-04T08:45Z:
    $837.95 committed of $868.00, $30.05 left, 0 pods, volumes 4rhubprswo and am5m373kuq.
- **Not authorized and not done.** The pilot, any generation, search, training or evaluation, a pod, a cap change, a
  SHORTFALL approval, the canonical pool under data/, anything on 4rhubprswo, a merge.
- **Revisit when:** the maintainer signs the pilot's source admission, sets its cap in the grant and chooses A or B.


<!-- logs/budget/decisions.md lines 15498-15526 -->
## 2026-11-04 (UTC) — Maintainer: sixth review of 29b62c93; option B recommended for the pilot; partial-report integrity, the admission's signature, the volume

- **Context.** The maintainer accepted `data_manifest/v2` with re-packing at binding, `tool_verification@v2`, the
  single-step semantics and the pilot's structure, and recommended option B ($2.50 hard cap, 55 driver minutes) so that
  one session can finish the 794 runs and measure all 29 state-evaluation `schema_arguments` tasks -- a recommendation,
  not an authorization: no grant change, no signature, no pod.
- **Decision (maintainer).** Before the final authorization review: the pilot report must survive partial, forced or
  resumed sessions; the pilot-only source admission's signature must be checked strictly, by one rule at issue and on
  the pod; the volume must be checked read-only and the pilot must not write over existing results; unreadable
  metrics are UNMEASURED, never 0.
- **Implemented.**
  - `tool_pilot.report`: sealed shards read without `.complete`, verified by sha256 and the launch identity; outcomes
    per task and candidate (admitted, rejected, attempted but unsealed, unattempted); candidate 1 only where candidate 0
    was rejected; states COMPLETE / PARTIAL / INCOMPLETE / FAILED; the identity from the caller when
    `tool_session.json` is missing (the gap recorded, an ambiguous identity refused); resumed copies merged, a task
    sealed differently refused; UNMEASURED telemetry. Regressions use the real generation driver's sealing after a
    synthetic interruption.
  - `tool_pilot.admission_problems`: signer, approval token, decision, date window, signed plan / task file / count,
    exact scope and exclusions, plan, task file, count and sources -- used by `token_matched_phase.pilot_problems` and
    `tool_session.run_pilot` alike; the record's signature block now has all seven fields (unsigned).
  - Storage: the provider (read-only, 2026-11-04T09:54Z) reports am5m373kuq 55 GB EUR-IS-2, 4rhubprswo, 0 pods, no used
    bytes; the records give at least 14.3 GB used plus unlisted Research A v1 entries. The pod requires 2 GB free and a
    pilot-only directory before generating (`storage_problems`); the launch refuses any volume but am5m373kuq.
  - The application updated for option B, with every issue, launch and pod check and what $0 cannot verify.
- **Not authorized and not done.** The grant change, the signature, the pilot, any generation, search, training or
  evaluation, a pod, a cap change, a SHORTFALL approval, a merge.
- **Revisit when:** the maintainer's final authorization review of the pilot.


<!-- logs/budget/decisions.md lines 15527-15551 -->
## 2026-11-04 (UTC) — Maintainer: final authorization review of 56381f55; conditional GO for the $2.50 L40S pilot (option B); the grant's pilot scope and the resumption identity at $0

- **Context.** The partial report, the strict signature check and the volume protection were accepted; option B
  (one L40S, $2.50 hard cap, 55 driver minutes) chosen in principle -- not yet a paid authorization.
- **Decision (maintainer).** Two $0 items: the study grant (the historical A1 phase's) needs an explicit pilot-only
  scope, not just a kind cap, and the envelope must be reconciled read-only without raising anything; resumed episodes
  must match the pilot plan, the round input, the protocol and verification version and the generation implementation,
  not only the study identity.
- **Implemented.**
  - `token_matched_phase.pilot_grant_problems` (from `kind_cap_problems`): the grant's `tool_pilot` block must approve
    exactly 'tool_pilot measurement only', be granted by the maintainer with a decision and a date, and name the plan
    and task file sha256, the source admission, the cap, the L40S, am5m373kuq and the ceiling written under.
  - `tool_pilot.envelope_reconciliation` / `grant_amendment`
    (`logs/budget/applications/research_a_tool_pilot_2026-11-04/grant_amendment_proposal.json`, a proposal): 11 sessions,
    no unknown cost, $49.613 spent of $79.5289, $29.9159 left ($27.4159 after the pilot); A1 phase $47.0841 of $77.00;
    Research A cumulative $109.2541 of $142.19 ($111.7541 with the pilot); the ceiling, the per-session cap, the $868
    project cap, the card list, `never`, the A1 caps and `phase_a1` unchanged; the grant file untouched.
  - `tool_pilot.pilot_identity` (study identity + pilot plan + protocol + verification version + implementation sha256)
    as the sealing and resumption identity, and `tool_session.resumable` (each sealed episode's group input, protocol
    and runner sha256 before reuse); regressions: same study identity and task ids under another plan, protocol or
    implementation refuse, and so does an episode sealed from another round input.
- **Not authorized and not done.** Signing the source admission, the grant amendment, issue, launch, a pod, any spend.
- **Revisit when:** the maintainer's authorization decision on the $2.50 pilot.


<!-- logs/budget/decisions.md lines 15552-15588 -->
## 2026-11-04 (UTC) — Maintainer: metric review, the L40S generation-scoped gate, the pilot authorized (option B)

- **Context.** The pilot's issue path refused before signing: `l40s_check.gate` binds Research A v1's whole phase
  identity (`848f6508…`, 19 files), and `configs/shared/baselines/selection.json` changed on 2026-11-03 (forward
  baseline v2), so every A-TM generation kind refused. Separately, the maintainer required every accuracy, pass rate,
  task success, pass@k and pass^k to take its benchmark's official definition, and an audit of the current scorers.
- **Decision (maintainer).** (1) A strict generation-scoped compatibility gate for the pilot, in the experiment layer,
  instead of re-running the L40S check: historical record, config and evidence unmodified; the generation measurement
  re-verified; the pilot's real generation dependencies compared; the forward-baseline change shown not to reach the
  generation path; evaluation engine and initialization never carried over. (2) The pilot authorization stands:
  `tool_pilot`, the hybrid in both modes, 397 tasks / 794 runs, one L40S, 55 driver minutes, new-cost hard cap $2.50,
  am5m373kuq; sign the pilot-only admission and apply the minimal grant amendment. (3) A reusable metric contract;
  benchmark metrics never redefined; internal metrics under their own names; no SHORTFALL approved.
- **Implemented.**
  - `l40s_check.generation_scope_problems` + `GENERATION_SCOPE` (`logs/.../audit/l40s_generation_scope.json`, written
    from git by `l40s_check.py generation-scope`): the 19 identity files at the check's session commit `f37578a7`
    reproduce `848f6508…` exactly; since then only selection.json changed; it is no pilot input and no module of the
    generation path (the runner, the generation driver, the env factory, the verifier and core parser with their import
    closures, the session's own modules: 49 files) names it; the engine equals the check's (Qwen/Qwen3-4B@1cfa9a72, the
    teacher identity's tokenizer and template, `LLM(model, dtype='bfloat16', max_model_len=8184, …)`, stop ids, vLLM
    pins, both modes' switch and sampling) with two declared allowances: gpu_memory_utilization 0.80 ≤ the check's
    0.87, and `--engine-metrics`' stats-logging flag. The check measured generation at 40.23 of 44.99 GiB (4.76 free).
    `gate` (whole identity) unchanged and still refuses every other kind. 7/7 mutations of the gate caught.
  - Metric review: `verify_episode` no longer reports `recorded_execution: True` for an episode without a call (None);
    `calls_tools` reports `target_tools_called` (recall), not `tool_selection`; `contains_all` -> task_success removed
    (no source registers it); `tool_pilot.report` v3 names first-candidate admission rate and admission yield of up to
    two candidates (not pass@2), every count, per-level pass/fail/unverified and coverage. `score_battery` and
    `eval_set_scoring` are not changed: their bytes bind Research A v1's `evaluation_identity.json`, so the contract
    defines each pooled `rate`'s parts and reads them from the rows. Admission verdicts and `tool_verification@v2`
    unchanged. `docs/shared/METRIC_CONTRACT.md`; AGENTS.md P10.3.
  - The admission signed and the grant amended exactly as proposed (`session_hard_caps_usd.tool_pilot = 2.5`, the
    `tool_pilot` block, scope / amendments / authorizes appended); nothing else in the grant changed.
- **Not authorized.** Formal tool generation, packed full search, training, formal evaluation, a second paid session,
  a budget or cap increase, a SHORTFALL approval, a merge; the generation-scoped gate covers `tool_pilot` only.
- **Revisit when:** the pilot's closeout, or a decision to give another generation-only kind the same gate.


<!-- logs/budget/decisions.md lines 15589-15607 -->
## 2026-11-04 (UTC) — Research A tool pilot `a_tool_pilot_20261104_140656`: no L40S in EUR-IS-2; launch aborted at $0, nothing created

- **Run.** One-use artifact issued 14:06:56 (hard cap $2.50, expected $1.14). Session commit `1725ee48` (the
  authorization) on code `1c9c2226`; bundle `aad_autoinit_1725ee48.bundle` staged and verified. Every pre-provider gate
  passed: L40S $1.09/h; all-in $2.2905 over 123.75 min, inside $2.50; funds; account resources; study identity
  `2a24101c2c92`; bound files; project cap ($29.8123 left); volume am5m373kuq; kind records; L40S only.
- **Outcome.** The launcher's $0 create window -- 10 attempts, 120 s apart, 14:08:19-14:26:23 -- found no L40S instance
  in EUR-IS-2 on any attempt ("There are no longer any instances available with the requested specifications").
  ABORT: could not create a pod. `provider_resource_created: false`, $0.00 all-in
  (`runs/a_tool_pilot_20261104_140656/closeout/outcome.json`). Provider after: 0 pods, only 4rhubprswo and am5m373kuq;
  balance $92.6083, unchanged.
- **Consequences.** The artifact is consumed by this launch, and nothing was generated, sealed or measured: every pilot
  metric is UNMEASURED. Under the maintainer's terms, a second artifact is not issued: another attempt needs a new
  maintainer authorization. Nothing else (cap, GPU, volume, datacenter, protocol) was changed.
- **Revisit when:** the maintainer authorizes another attempt. Its stock risk is EUR-IS-2's, because am5m373kuq locks
  the datacenter. The create window's provider `--terminate-after` is set once at the first attempt, so a longer
  window shortens a late pod's backstop. It never lengthens it, and the bill stays inside the cap.


<!-- logs/budget/decisions.md lines 15608-15661 -->
## 2026-11-04 (UTC) — Tool pilot placement, acquisition windows, REST v2 and the official RunPod skill (maintainer "GPU/RunPod 操作知识更新、Pilot 跨数据中心调度与恢复修正")

- **Context.** The pilot's only artifact (`a_tool_pilot_20261104_140656`) ended at $0 because `am5m373kuq` locked the
  draw to EUR-IS-2, which had no L40S. Read-only facts found this round:
  - RunPod REST v1 retires 2026-11-15, and GraphQL retires in early 2027.
  - runpodctl 2.7.1 used REST v1 for pod list, get and delete, volumes and billing. For GPU create it used GraphQL,
    which takes only the first datacenter.
  - The provider never enforced `--terminate-after` (runpodctl 2.12 removed the flag).
  - `provider_billing.fetch`, which every issue and launch reads through the live project position, called v1.
- **Decision (maintainer, this message).**
  - The pilot may run on any Secure Cloud L40S datacenter.
  - The $2.50 cap is cumulative over every attempt. Each attempt is a new run with a new one-use artifact.
  - Card, protocol, tasks, teacher and verification are unchanged.
- **Done.**
  - **Placement and storage.** The pilot attaches no volume (`tool_pilot.PLACEMENT`). It writes to the container disk.
    The poll pulls each sealed shard to the dev box (`secure_pilot`), and a replacement pod resumes from that copy
    (`--resume-from`). `kind_cap_problems` makes the kind cap cumulative.
  - **Grant.** The grant's `tool_pilot` block was amended: `network_volume` set to none, plus `placement`,
    `cap_is_cumulative` and `amended`, with scope, authorizes and amendments appended.
  - **Runner `create()`.**
    - The deadline is computed at each create, from this session's first resource.
    - Each answer is classified: id, capacity refusal, or unknown. An unknown answer is settled from the account
      listing: a pod found is owned, an unreadable account stops everything.
    - `--data-center-ids` groups rotate when no volume is attached.
    - The CLI's version and its flag support are recorded, and `--terminate-after` is passed only to a CLI that has it.
  - **CLI.** runpodctl was upgraded to 3.0.1, which uses REST v2 throughout. The binary's sha256 `b66d11ec…` equals
    the release asset's, and 2.7.1 is kept as `~/.local/bin/runpodctl-2.7.1`. Legacy `remove pod` and `pod delete`
    call the same v2 delete. Closed experiments' own launchers still pass `--terminate-after`; with 3.x they refuse
    at create, at $0, and are not edited (frozen harnesses).
  - **Billing.** Billing reads REST v2 (`/v2/billing/pods`, `/v2/billing/network-volumes`). Rows are normalized to
    the names readers use (`amount`, `time`, `startDate`), and each answer's records are checked against its
    totals. The v2 per-volume rows are netted against their own volume, capped at size × hours × $0.07/720
    (`mixed_governance.netted_posted`).
  - **Official skill.** The skill was updated from `runpod/runpod-plugins-official@bdfe4259`
    (`plugins/runpod/skills/runpodctl`), replacing `runpod/skills@a743ab97`. The old copy was unmodified: its folder
    hash reproduces the lock's `1a9b6033…`. The new lock hash is `26d4d94d…`. No plugin is installed beside it, so
    there is one `runpodctl` entry. The project skill is `.agents/skills/aadistill-gpu-experiments`.
  - **AGENTS.md.** P17.1 was added: one teacher lineage per student.
- **Measured at the switch** (2026-11-04 ~16:20Z, read-only, same window):

  | billing source | billed | committed | project remaining |
  | --- | --- | --- | --- |
  | v1 | $817.7704 | $838.2664 | $29.7336 |
  | v2 | $817.4307 | $834.8803 | $33.1197 |

  - Pods: v2 $811.73 against v1 $810.91. v2 includes CPU pods ($0.79).
  - Volumes: v2 $5.70 against v1 $6.86. v1's rows have no volume id and overbilled.
  - The rest of the difference is storage netting. v2 names each volume, so posted storage is subtracted from that
    volume's reservation on days it shares (4rhubprswo $2.55, am5m373kuq $1.04), where v1 could not attribute it.
  - No cap moved and nothing was rebooked.
- **Revisit when:** GraphQL's retirement date is fixed. The provider's polling, terminate fallback and the placement
  read are GraphQL.


<!-- logs/budget/decisions.md lines 15662-15703 -->
## 2026-11-04 (UTC) — Research A tool pilot `a_tool_pilot_20261104_164531`: COMPLETE, $0.4328 all-in

- **Run.** The artifact was issued at 16:45:31 with a hard cap of $2.50. Together with attempt 1's $0.00 it fits the
  cumulative $2.50.
  - Session commit `766acb69` on code `b0edfd55`; bundle `e46f5849…`.
  - Acquisition window: 144 × 300 s. Attempts 1-3 met a capacity refusal; attempt 4 created `ugfmxda8y1tuyo` at
    17:01:52, $1.09/h, on any Secure Cloud datacenter with no volume.
  - Setup took 2.6 min. The driver ran 17:07-17:23 and ended ALL_DONE.
  - Teardown 17:25:15: the provider confirms the pod gone and the watchdog ended `pod_gone`. The account holds 0 pods
    and only 4rhubprswo and am5m373kuq.
  - runpodctl 3.0.1 was used, and `--terminate-after` was not passed.
- **Measured** (teacher data admission, never a benchmark score; `evidence/tool_pilot_report.json` v3).

  | mode | first-candidate admission rate | admission yield, up to two candidates | supervised tokens | scored positions |
  | --- | --- | --- | --- | --- |
  | non-thinking | 99/397 | 105/397 | 14,037 | 1,835 |
  | thinking | 118/397 | 135/397 | 91,490 | 28,386 |

  - Candidate 1 was required for 298 and 279 tasks and admitted 6 and 17.
  - Level pass rates at candidate 0 (non-thinking / thinking):

    | level | non-thinking | thinking |
    | --- | --- | --- |
    | protocol | 0.610 | 0.574 |
    | schema validity | 0.980 | 0.985 |
    | gold tool call match | 45/262 | 65/262 |
    | recorded execution | 59/160 | 58/161 |

  - Task success: UNMEASURED.
  - Telemetry: peak VRAM 37,965 MiB; decode 536-1,020 tokens/s; TTFT p50 45.6 s.
- **Refusals diagnosed at $0** (`evidence/refusal_diagnosis.json`). The verifier behaved as registered, so no harness
  defect was found. There are two causes:
  - replay coverage: an unrecorded call gets no answer, so the episode ends on a call;
  - G2 gold disagreement: another tool, no call, another value, or a free-text argument worded differently. The last
    covers 20 and 23 single-step tasks.
  - No admission rule was changed. That would be a new verification version.
- **SHORTFALL projected, not approved:** non-thinking `schema_arguments` training (20,088 of 74,013 supervised tokens)
  and state evaluation (1,063 of 1,800 scored positions).
- **Revisit when:** the maintainer reviews the pilot. Open questions: formal tool generation's cap re-priced from these
  rates; the two SHORTFALL cells; whether G2 on free-text arguments and replay coverage stay as registered.


<!-- logs/budget/decisions.md lines 15704-15744 -->
## 2026-11-04 (UTC) — The bounded tool generation revised on the accepted pilot; create protection; billing reconciled ($0)

- **Context.** The maintainer accepted the tool pilot (`a_tool_pilot_20261104_164531`) as a completed
  `tool_verification@v2` measurement of admission, throughput and cost. The brief: keep every sealed artifact, revise
  everything before formal tool generation, and do not re-run the pilot or launch anything.
- **Done.**
  - **Priors measured** (`audit/tool_generation_priors.json`). The plan is rebuilt on them
    (`plans/tool_generation_plan_dry_run.json`, candidate pool v4 `be4652d7`). Each cell reports apart its sealed
    units, the whole-supply projection by shape, the bound, the unmeasured share and a status.
  - **The pilot's tasks imported, not regenerated** (`plans/tool_generation_import.json`). All checks equal: input,
    lineage, execution and seeds, teacher identity, vLLM pins, generation code.
  - **The formal kinds use the pilot's placement.** No volume; sealed shards are receipted; resume is from receipted
    copies; the bound task file goes by the relay. The generation-scoped gate admits the hybrid and refuses
    Thinking-2507.
  - **Create protection** (`SessionRunner.create`):
    - each request has a unique name and a recorded start;
    - the pod's start is the provider's `createdAt` when it can be read, else the request's start;
    - an uncertain answer is reconciled across a window, and a pod that appears late is owned;
    - further pods of the session's requests are released with confirmation and billed;
    - the datacenter is recorded.
  - **Refusals diagnosed** (`evidence/refusal_diagnosis.json`, `audit/tool_pilot_free_text_review.json`); v2 unchanged.
  - **schema_arguments** (`audit/schema_arguments_shortfall_v2.json`): no adaptation defect and no compliant supply;
    a recommended design.
- **Billing reconciled.** Read the same window from both APIs, item by item
  (`logs/budget/provider/runpod_billing_v1_v2_2026-11-04T1833Z.json`, raw beside it).
  - All 361 pods the two APIs share are equal to the cent.
  - The 16 pods only v2 bills are CPU pods: $0.816.
  - Volume days: v1 bills $1.156 more than v2. v2's per-volume rows equal size x hours x $0.07/720 exactly; v1's
    single daily row exceeds it.
  - The pilot pod is posted at $0.4286 by both APIs (GPU $0.4216, disk $0.0069, 23.21 billed minutes), against the
    closeout's estimated all-in of $0.4328. The envelope keeps the higher figure.
  - Not recoverable: the account balance updates with a lag, so no snapshot here confirms the cash ledger
    independently of either billing API.
  - The next tool-generation caps ($8.47 + $2.77) fit the v1-basis remainder without the v2 headroom.
- **Owed from the maintainer** (one review):
  - the formal source admission (Toucan SFT and Pivot Conversational), so the canonical pool can be built (content
    `be4652d7`);
  - the grant's caps for `tool_generation` ($8.47) and `tool_generation_t2507` ($2.77, unmeasured);
  - the schema_arguments design;
  - Thinking-2507's L40S evidence: the generation-scoped gate refuses it.

<!-- logs/budget/decisions.md lines 15745-15779 -->
## 2026-11-04 (UTC) — Formal tool sources admitted; Thinking-2507's tool generation authorized with an in-session L40S device admission; the A2 schema exception refused

- **Context.** The maintainer reviewed `a143b7ed`:
  - approves Toucan-1.5M SFT and Pivot Conversational as formal tool-calling task sources (section 1);
  - refuses the non-thinking `schema_arguments` training SHORTFALL as an A2-6cat proportion exception (section 2);
  - asks for a versioned limited-coverage plan for the non-thinking state evaluation's `schema_arguments` (section 3);
  - authorizes Thinking-2507's device admission and formal `tool_generation` within a cumulative new $2.78 (section 4);
  - defers the hybrid's generation grant (section 5).
- **Decision.**
  - **Source admission.** Signed in `audit/tool_source_admission.json` under the pilot admission's signature contract,
    the fields filled on the written instruction to register it. It is bound to content `be4652d7` and the two
    `dataset@revision`. Targets and online KD are teacher-native only. No other source is admitted. It authorizes no
    stage and no spend.
  - **Canonical pool.** Rebuilt with current code: split files identical, `pool.json` sha `4b75c1ed`. The plan was
    rebuilt on it, unchanged.
  - **Thinking-2507.** Its kind's gate is an in-session device admission (`t2507_device_admission.json`) instead of the
    generation-scoped gate, which measured only the hybrid's engine. It checks:
    - teacher files and shards by sha256 at `768f209d`;
    - one invocation on the first task of each cell;
    - template `3802169b`, the vLLM pin, the 8,184 context, the KV cache, no OOM, and at least 4 GiB free at peak.
  - **Grant.** `tool_generation_t2507` gets $2.78 (the runner's $2.7742 rounded up), cumulative, L40S, no volume.
- **Alternatives considered.**
  - A separate L40S check run: rejected by the maintainer, no full pilot.
  - Treating the first formal invocation as the admission: rejected, because a wrong teacher identity would then be
    found only after most of the generation.
  - Reusing corpus_v2's `tokenizer_sha256` `3ec3c124`: its convention is not reproducible from the files, so each
    tokenizer file is checked instead.
- **Risks.**
  - The admission's one extra engine start, about 4 minutes, sits inside the plan's 66 driver minutes and the $2.78
    cap.
  - Thinking-2507's yields are protocol priors, not measured: cells may end SHORTFALL. Any real shortfall is reported,
    never pre-approved.
- **Revisit when:** the run closes. Its priors are then measured, and the hybrid grant is revisited after the A2 design
  and the state-evaluation coverage plan.

<!-- logs/budget/decisions.md lines 15780-15810 -->
## 2026-11-04 (UTC) — Thinking-2507's tool generation run; two $0 designs for the A2 schema shortfall and the state evaluation's coverage

- **Context.** The same review (`a143b7ed`), sections 2 to 4.
- **Attempt 1, $0.1459.** It failed at pod setup: the binding step recomputes `kind_conditions` from the pod's own
  files, and the tool-generation branch read the dev-box-only pool. This was an ordinary engineering failure. The fix:
  `kind_conditions` reads only the plan and its bound task file, and `issue_problems` checks the pool at issue. It was
  verified at $0 in a pool-less worktree before attempt 2.
- **Attempt 2, $1.097.**
  - The device admission PASSED.
  - Two rounds; six cells REACHED.
  - error_recovery and mcp_agent are SHORTFALL at their prior-derived bounds, with supply left; not approved.
  - The dev-box admission reproduces the session's counts.
- **Designs owed to the maintainer:**
  - **`six_category_common_support@v1`**, a new identity that never replaces or stands in for the registered A1/A2:
    - one tool-type composition for all three arms;
    - schema_arguments fixed before generation at the non-thinking cell's projected lower bound (11,800 tokens);
    - the six other tool categories x1.148;
    - 1.05% of an A arm's tokens moved; every cell REACHABLE;
    - hybrid plan $2.65 expected, runner all-in $9.127.
  - **`state_eval_hybrid@v2-lc1`**, a limited-coverage identity:
    - the same KL, positions and aggregation;
    - the cell is 0.157% of the equal-domain mean;
    - Kish effective count 5.0 episodes; an episode jackknife;
    - a leave-the-cell-out reporting rule; registration bound separately.
  - **The Thinking-2507 top-up composition:** registered or common-support.
- **Arithmetic correction.** The refused v2 shortfall record double-counted the tool type: its 14.29% share is really
  1/6, and its -1.56% whole-set change is -0.91% of an A arm. The record is kept as written.
- **Revisit when:** the maintainer decides the design, the coverage identity and the top-up. The hybrid grant follows
  those decisions.


<!-- logs/budget/decisions.md lines 15811-15853 -->
## 2026-11-05 (UTC) — Cross-plan reuse, six_category_common_support@v1 registered, the Thinking-2507 top-up and the hybrid's formal generation

- **Context.** The maintainer's independent review of `f06ccd4` (2026-11-05): T2507's admission and generation
  accepted; its two SHORTFALLs not approved; `six_category_common_support@v1` approved in principle as a new identity;
  `state_eval_hybrid@v2-lc1` approved conditionally as an independent LIMITED_COVERAGE evaluation; the T2507 top-up
  and the hybrid's formal tool_generation authorized; no Full Search, Stage 3 training, formal benchmark evaluation
  or merge.
- **Cross-plan reuse.** A rebuilt plan's session cannot resume an earlier plan's shards (they are bound to the earlier
  launch identity). `tool_generation_import.build_session` imports a COMPLETED formal store under its own identity:
  its 22 shards untouched, each candidate re-derived under today's verifier, and every cell reconciled exactly with
  the session's own record (753 tasks, 390 admitted, 1,148 candidates). A rebuilt plan binds every import record, so
  its cells start from the imported units and attempt only new tasks; the dev box admits old and new shards side by
  side, each under its own identity.
- **Common support registered** (`configs/.../six_category_common_support.json`): the training split's tool
  composition (schema_arguments 11,800 tokens of the A arms' 493,417.83; C1 the same share), the fallback registered
  before generation and reading only verified teacher supply, the freeze before any search or training, and the
  limits (a supervised-token-budget and composition-matched comparison, not a compute-matched one; C1 vs A1
  secondary, confounded by its initialization search protocol). Calibration and state evaluation keep the
  registered shares.
- **The plan.** Thinking-2507's bounds come from its own measured strata (error_recovery 15, mcp_agent 93 new tasks);
  its round 1 takes the bound because its real remainder ($1.5371) holds about one round. The non-thinking training
  schema_arguments cell is bound by its whole remaining supply (1,804 tasks). The last round takes the whole bound;
  a session stops at a round boundary at its driver deadline.
- **Device admission reuse.** Thinking-2507's admitted result is registered and reused; the new pod hashes the teacher
  snapshot first and confirms on its first formal invocation.
- **Budget.** tool_generation_t2507: cumulative $2.78, spent $1.2429 (closeout estimates; provider posted $0.1417 and
  $1.0943), so attempt 3 is capped at $1.53. tool_generation: cumulative $9.13 (the runner's $9.127 rounded up).
- **Revisit when:** both sessions close; then the selection freeze per arm and the state-evaluation suite's
  identity, coverage and freeze check.
- **Outcome (2026-11-05, same day).**
  - **Thinking-2507:** attempt 3 ($0.3752) reached mcp_agent; attempt 4 ($0.3385), on the 95% reach bound,
    reached error_recovery. Every cell REACHED; the kind spent $1.9566 of $2.78.
  - **Hybrid:** attempt 1 ($3.1438, 156 driver minutes) reached the non-thinking schema_arguments training cell on
    its whole supply (17,290 / 11,800; no fallback) and the AT_RISK multi_turn state cell. Attempt 2 ($0.4447)
    reached every cell attempt 1 left short at a bound. 51 of 52 cells REACHED; the one left is the registered
    `@v2-lc1` cell. The kind spent $3.5885 of $9.13.
  - **Teardown gate:** it retained attempt 1's pod because of a stale listing failure. The pod was released by hand
    after re-verification, and the defect was repaired (`phase.listing_outcome`, a one-retry `_listing`).
  - **Freeze:** A1/A2/C1-6cat-cs admitted, frozen and packed; calibration v2 COMPLETE; `state_eval_hybrid@v2-lc1`
    FROZEN; `@v2` PENDING.
  - **Remaining before the packed full search:** the maintainer's binding of the search to `@v2-lc1` (an identity
    change), a raised project cap, and the search's own authorization.

<!-- logs/budget/decisions.md lines 15854-15899 -->
## 2026-11-05 (UTC) — Restoring the registered tool composition (schema_synth@v1, design R1) and the packed forward's real cost

- **Context.** The maintainer's brief "原始数据配比恢复、Packed Forward 效率审查与 Full Search 前置准备" (2026-11-05)
  replaces the pending request to prepare the Full Search on `@v2-lc1`: restore the registered seven-category
  proportions (schema_arguments 15% of the tool type, counted before packing); a new source is an independent
  scientific design; keep every legal product and identity; re-examine the packed forward's cost against the v2
  search's one-item forwards; launch nothing paid.
- **Supply, recounted** (`audit/schema_arguments_supply_v3.json`). Three different situations, not one SHORTFALL:
  the non-thinking mode attempted all 1,928 Pivot schema_arguments training tasks (17,290 of 74,013 supervised
  tokens) and all 29 state-evaluation ones (1,063 of 1,800 scored positions): exhausted. The thinking mode attempted
  only the pilot's 124 (27,837 tokens): 1,804 untried, about 46,176 tokens short at the registered share. Thinking-2507
  attempted 136 full episodes and holds 75,152 (above its 73,888). Equal supervised tokens are very unequal decisions:
  per admitted training episode the non-thinking mode writes 37 (single step) to 147 (full) tokens, 62% of them tool
  call, against 702-1,010 (thinking, 92% reasoning) and 1,927 (Thinking-2507, 92% reasoning).
- **Public sources.** A survey of 27 candidates (beyond reviews v1/v2) finds none that closes the gap legally and
  robustly; argilla/Synth-APIGen-v0.1 is the only conditional candidate (xLAM few-shot lineage, Llama/Qwen attribution
  terms, no enums, units or dates) and is not proposed.
- **Decision (prepared, not taken): a programmatic source and a source-matched design.**
  `schema_synth@v1` (`scripts/.../schema_synth.py`): 30 domains, 3,750 tasks whose gold call is computed by the
  program from a sampled ground truth, verified by the unchanged tool_verification@v2 (`audit/schema_synth_v1_audit.json`:
  gold admitted in both modes; a changed leaf, a dropped field, an unrequested optional field and a reordered array
  refused; deterministic; no tool name or signature shared with eval-set-1, the benchmarks or the excluded lineage
  sources -- eleven matching names were renamed before anything ran). It enters as `tool_pool.extend`: tool_pool@v1
  byte for byte plus an addition (content `6139e647...`); sealed records are reused by TASK identity
  (`tool_generation_plan.import_records`), so no task is attempted twice. Design R1
  (`configs/.../six_category_schema_restored.json`, DESIGN): the registered shares, and within schema_arguments every
  arm holds Pivot 17,200 (C1 17,171) plus schema_synth for the rest (`source_groups`), so the source composition does
  not move with the mode. R2 (only the non-thinking cell from the new source) is priced and not recommended: 77% of
  A2's schema tokens would be synthetic against 0% of A1's.
- **Price** (`plans/schema_restoration_plan_dry.json`; application `logs/budget/applications/research_a_schema_restoration_2026-11-05/`):
  R1 $0.66 / $1.12 / $6.29, hard caps hybrid $6.16 and Thinking-2507 $2.31 (schema_synth priced at Pivot's measured
  yield, a labelled proxy); R2 $0.37 / $0.64 / $3.72, cap $4.96. Project remaining $27.17 (2026-11-05T13:46Z).
- **Packed forward** (`audit/packed_forward_compute.json`, code review in the round's notes). The v2 search read each
  item alone at micro-batch 1 with no padding (8,192 was a data limit). On the same frozen v2 items, packing cuts
  forward calls 84-86%, adds 13-17% computed positions (repeated fragment prefixes; neither execution pads), multiplies
  the causal-attention term 4.0-4.6x and the scored rows 1.09-1.12x, so FLOPs per pass rise about 1.4x (DEPTH
  1.27-1.68x by parent geometry). Re-priced from v2's measured seconds with the frozen inputs: $34.12 expected
  ($26.46-$39.09) against $25.58 for the same inputs read one item at a time -- packing is not expected to be faster
  unless the GPU does about a third more work per second on 8,192-token sequences, which is unmeasured. The old
  $32.43 / $46.35 used v1 inputs plus assumed tool items. The first packed state evaluation now writes
  `evaluation_cache.jsonl` (teacher forwards run and skipped, sketch bytes, peak memory).
- **Alternatives considered.** Keep common support only (rejected by the brief as the sole path; kept intact); R2;
  Synth-APIGen as a bridge (conditions unresolved); WorkBench (one tool, no state-evaluation supply).
- **Revisit when:** the maintainer decides R1 (or R2); then the source admission record, registration and grants, and
  after generation the selection freeze and the state-evaluation choice (`@v2-lc1` or a v3 with the synthetic cell).

<!-- logs/budget/decisions.md lines 15900-15939 -->
## 2026-11-05 — R1 approved: schema_synth@v1 admitted, six_category_schema_restored@v1 registered, two generation kinds

- Context: the maintainer's R1 approval ("原则批准方案一 R1", 2026-11-05): restore schema_arguments = 15% of the tool
  type instead of common support's 2.39%; extend the new source's training instances before signing; describe its
  verification honestly; run an independent semantic review; then launch the two generation sessions inside
  cumulative caps of $6.16 (hybrid) and $2.31 (Thinking-2507), $8.47 together, and stop at the Full Search boundary.
- Decision:
  - **Supply extended before signing.** `schema_synth.PER_DOMAIN` training 160 -> 220 along the same deterministic
    instance indices (5,070 instances); every earlier instance keeps its bytes.
  - **Independent semantic review** (`audit/schema_synth_v1_semantic_review.json` and `.md`): every gold re-derived
    from the request and the stated date alone, 5,070 / 5,070 equal, no leakage, 0 computation defects; 226 requests
    with a second reasonable call (parking vehicle contradiction 59, "the X after next" 123, "last week" on a Sunday
    39, DOUBLE for one guest 7). They are LEFT OUT by `schema_synth.ambiguity`, whose set equals the reviewer's
    exactly; every kept task byte for byte unchanged (3,581 of the first 3,750 kept), nothing edited. Exact-match
    admission on them would only reject a teacher's other reasonable reading and lean admission toward the
    generator's convention.
  - **Verification described as it is** (`schema_synth_audit.VERIFICATION_STRENGTH`): schema validity structural;
    step_gold an exact match with the program's reference call; recorded execution a replay hit keyed by that same
    call -- with step_gold ONE piece of correctness evidence; G2, never G1 environment success. The renderer check:
    the generation's own episode loop and template render identical prompts with the reference replaced, and no
    prompt holds the gold call (4,844 tasks, both modes).
  - **Admitted:** the extension `tool_pool@v1+schema_synth@v1` (content `e771393a...`, 4,843 schema_synth tasks
    admitted: training 4,625, state evaluation 110, calibration 58, validation 40, reserve 10), signed in
    `audit/tool_source_admission_schema_synth.json`; the base record unchanged. The unsigned drafts `6139e647...` and
    `5e17f3c9...` were never admitted.
  - **Registered:** `six_category_schema_restored@v1` (A1-6cat-sr / A2-6cat-sr / C1-6cat-sr), its protocol
    `tool_generation_protocol_sr.json` (the common-support protocol's engine terms unchanged; its own pool, plan, task
    files and arm names; round 1 the expected prefix and later rounds sized from the session's own measurement) and
    plan `plans/schema_restoration_plan.json` (the six import records reused by task identity; price $0.66 / $0.79 /
    $5.08, runner caps $4.85 hybrid and $2.06 Thinking-2507, inside the granted $6.16 and $2.31).
  - **Kinds** `tool_generation_sr` and `tool_generation_sr_t2507` (token_matched_phase.GENERATION_LINEAGE): their own
    records, grant blocks and cumulative caps; the common-support kinds' spend never counts toward them.
- Alternatives considered: signing `6139e647...` first (refused by the brief); keeping the ambiguous tasks (biases
  admission); rewriting the generator's phrasing (changes admitted bytes; a later version if ever needed).
- Expected upside: the registered composition restored with the same per-source tokens in every arm.
- Risks: schema_synth's language is compositional, not organic; its held-out domains test domain hold-out under a
  shared generator, not real unseen tool tasks; its admission rate is a proxy until round 1 measures it.
- Revisit when: the two sessions close (freeze of the -sr arms, state_eval_hybrid@v3), or a cap or source boundary
  stops them.

<!-- logs/budget/decisions.md lines 15940-15969 -->
## 2026-11-05 — R1 generation complete: the three -sr arms and state_eval_hybrid@v3 frozen; stop at the Full Search boundary

- Context: the R1 approval's two generation kinds, then the freeze (sections IV-V).
- Decision (executed):
  - **Generation** (Secure Cloud L40S, no network volume, one pod at a time): hybrid attempt 1
    `a_tool_generation_sr_20261105_153741` ($0.7919, 42.8 min), attempt 2 `a_tool_generation_sr_20261105_162909`
    ($0.2561: the non-thinking state-evaluation schema_synth cell, short at its first bound at 686 / 800), Thinking-2507
    `a_tool_generation_sr_t2507_20261105_164515` ($0.3296; the registered device admission reused and confirmed).
    $1.3776 in all, against caps of $6.16 and $2.31. After attempt 1 measured the source, each lineage's round 1 took
    its 95% reach bound (tool_generation_protocol_sr.json), so no third session was needed.
  - **Measured on schema_synth** (two candidates, tool_verification@v2): non-thinking training 1,108 / 2,593 tasks
    admitted (42.7%), state evaluation 9 / 29; thinking training 173 / 225 (76.9%), state evaluation 5 / 5;
    Thinking-2507 153 / 169 (90.5%). Refusals are teacher errors (date arithmetic, phone format, an empty array against
    minItems); yield varies by domain, so admitted data leans toward the domains a teacher computes correctly.
  - **Frozen** (`audit/six_category_schema_restored_freeze.json`): A1-6cat-sr / A2-6cat-sr / C1-6cat-sr, each within
    its registered proportions. schema_arguments of the tool type before packing: 14.98% / 14.94% / 15.24% (Pivot
    17,779 / 17,241 / 17,900 + schema_synth 56,940 / 56,908 / 59,411 supervised tokens; whole-episode overshoot).
    A2/A1 3.53x the packed sequences, optimizer steps and training FLOPs for the same unique supervised tokens.
  - **state_eval_hybrid@v3 FROZEN** (`audit/state_eval_hybrid_v3_freeze.json`, content `c39d0ec9...`, protocol
    `b760ab7e...`): every category and source group met in both modes; `@v2-lc1` unchanged.
  - **Durable copies** of the three session archives on the private relay (`storage/schema_restored_session_archives.json`).
  - **Next** (not authorized): the packed Full Search, application
    `logs/budget/applications/research_a_packed_full_search_2026-11-05/` (bind to calibration v2 + `@v3`, a new ~350 GB
    volume, cap $55.72 + $13.34 reserve, project cap >= $912).
- Alternatives considered: a third hybrid attempt sized at the mean yield (another setup at a coin-flip reach);
  leaving the non-thinking state-evaluation cell short (v3 could not freeze).
- Risks: the training overshoot (admitted episodes beyond each target) stays unused; schema_synth is compositional
  language and its held-out domains share the generator.
- Revisit when: the maintainer decides the Full Search application.

<!-- logs/budget/decisions.md lines 15970-16006 -->
## 2026-11-05 — Packed Full Search authorized: bound to calibration v2 + state_eval_hybrid@v3, cap $55.72 cumulative, volume thprcgh7s9, project cap $930

- Context: the maintainer's "AlphaAvatar-distill — Packed Full Search 正式授权" (2026-11-05), after an independent
  review of `3a81ea53`: the three -sr arms accepted; the search's inputs, budget, hardware and stop boundary decided;
  launch authorized once the $0 binding passes, without a second approval.
- Decision (executed at $0 unless stated):
  - **Inputs** (`packed_round_design.json :: full_search.formal_inputs = v3`): the frozen calibration v2 profiles and
    `state_eval_hybrid@v3` (content `c39d0ec9...`, protocol `b760ab7e...`, v2's critical groups and type table), the
    forward baseline v2 (`stage1_init.d1_target_aware.scored_v1@v2`). `packed_full_search.input_problems` refuses a
    missing freeze record and any content, protocol or calibration-items identity that differs from it.
    `@v2-lc1` stays frozen, for a sensitivity re-evaluation only. The never-built v2 input set is marked NOT_BUILT.
  - **Check-only** (dev box, nothing loaded): the session reproduces protocol `b760ab7e...`, config hash
    `80f93491...`; packing identities calibration base `f134fa8c...` (79 packed sequences), rh `20a2d0c1...` (59),
    v3 `f0738b75...` (217). v3's items share no prompt context, unit or tool family with the calibration items.
  - **Grant** (`teacher_modes_token_matched_grant.json`, amendment 2026-11-05): kind `packed_search` $55.72
    cumulative over every attempt (`kind_cap_problems`), its block naming the volume and the protected ones; ceiling
    $79.5289 -> $135.2489 (sessions only); per-session cap $41.41 -> $55.72; Research A's cumulative cap $142.19 ->
    $211.25 (obligations at the new ceiling $208.23: v1 $46.30 + ceiling + two volume reserves $26.68); project cap
    $868 -> $930 (the grant now carries `granted_utc`, which `derive_budget.latest_project_cap` reads).
  - **Volume** (paid, ~$0.82/day): `thprcgh7s9`, 350 GB, US-TX-3, created 2026-11-05T19:40:35Z
    (`logs/stages/stage-2/teacher_modes/storage/packed_search_volume_thprcgh7s9.json`, reserve $13.34). L40S stock
    moved between four datacenters within minutes; of those only US-TX-3 and EU-NL-1 support network storage, and the
    v2 search ran 21.7 h on US-TX-3's L40S hosts. 4rhubprswo is in the same datacenter: the launch refuses any volume
    but the granted one and every protected one (`the_search_volume_is_the_granted_one`).
  - **Evidence the search adds**: nvidia-smi peaks throughout (`search_packed/gpu_samples.json`), and the Top-1's
    off-volume copy (`packed_full_search.copy_off_volume`: uploaded to the private relay, downloaded again and
    re-hashed); the closeout reads the relay's own LFS sha256 before the copy counts (`top1_off_volume`). The relay
    accepts objects of this size now (LFS batch endpoint, 2026-11-05T19:3xZ: 2 x 1.3 GB and 1 x 3 GB granted).
- Position before launch (2026-11-05T19:33Z): provider-billed $825.81, committed $842.20, balance $84.15; no pods.
- Alternatives considered: EU-NL-1 for the volume (no record of the image's driver there); a ceiling of spent +
  $55.72 (equivalent for the search, since every kind is capped; the chosen ceiling keeps Research A's accounting
  continuous with the A1 phase's).
- Risks: the estimate ($35.61 expected, $38.98 runner all-in) is unvalidated until the first state evaluation and
  DEPTH round measure the packed forward; L40S stock in US-TX-3 is intermittent, so a resume may wait for capacity.
- Revisit when: the search completes, or a hard boundary (the cumulative cap, the balance, a measured OOM, a science
  or identity mismatch) stops it.

<!-- logs/budget/decisions.md lines 16007-16041 -->
## 2026-11-06 — Packed Full Search COMPLETE: Top-1 1f5e4b42..., one attempt, $28.17 of $55.72

- Context: the maintainer's 2026-11-05 authorization (entry above); attempt 1 `a_packed_search_20261105_195011`.
- Decision (executed):
  - **Run**: one Secure Cloud L40S in US-TX-3 ($1.09/h) on `thprcgh7s9`, created 2026-11-05T21:09Z after a $0
    capacity wait of 68 min; driver 21:16:51Z -> `ALL_DONE` 2026-11-06T22:28:38Z; pod deleted 22:31Z, the provider
    confirms it gone. No failure, no resume, no second attempt. All-in $28.1677 (GPU $27.6468 + container disk $0.5208;
    the provider had posted $27.0853 by 22:33Z); the kind has $27.5523 of its cumulative $55.72 left.
  - **Search**: 92 expansions (attention 30, FFN 16, width 30, DEPTH 16), 93 states, 12 complete leaves; the first
    state evaluation's device check passed (both modes' critical groups; 10 repeats, range 0.0 < epsilon 1e-4).
  - **Top-1** (`stage1_selection.json`, selection `728a1119...`, beam.pareto_multi_objective@v2 on state_eval_hybrid@v3):
    `1f5e4b420125a345f1d190f0b8f87cad`, FFN(base) -> DEPTH(base) -> WIDTH(rh) -> ATTENTION(rh), 596,049,920 parameters;
    equal-domain mean KL 6.777, worst-domain KL 7.912, critical-token KL 12.567 against the root on v3 (not comparable
    with v2's numbers: another suite and protocol). artifact `536742c5...`, weights `4640af77...`, single shard
    `b74dede8...`. Copies: the volume (`search_packed/top1`) and the private relay
    (`durable/packed_full_search/research_a_packed_hybrid_full_search/1f5e4b42.../`), uploaded from the pod,
    re-downloaded and re-hashed there, and its LFS sha256 re-read from the dev box.
  - **Measured** (`audit/packed_search_measurement.json`): 1,521.8 pod minutes against the estimate's 1,496.9 / 1,930.4 /
    2,212.2 (lower / expected / upper); DEPTH 4,699 s per expansion (v2 3,711 s, x1.27) and two more DEPTH expansions
    than v2; state evaluation 70.6 s median (25.1k tokens/s, 6,651 scored positions/s), 0.66x v2's total, the teacher
    read once (217 packed forwards) and served from its 1.06 GiB sketch cache thereafter; peak VRAM 36.2 GB by
    nvidia-smi of 46 GB (torch 24.7 GiB in state evaluation). These measure this run; packing is the protocol, not a
    claimed speed-up.
  - **Evidence**: the run's `evidence/` (selection, record, products, telemetry, evaluation cache, GPU peaks); the
    archive `d781ab9a...` (journal included) under `artifacts/.../search_sessions/` and on the relay.
  - **Dev-box disk** (maintainer 2026-11-06, '删除一些无用的checkpoint'): the two byte-identical `relay_retired`
    second copies retired (2.92 GiB, tombstoned, protected copies kept) and this session's redundant scratch copies
    removed; the registry's two `retire` rows refused by `retire_eligible_checkpoints` and kept.
  - **Found, not acted on**: `converge_before_sweep.py` reports NOT READY on drift outside this experiment (two
    generators exit non-zero; regeneration would rewrite closed experiments' C1/C3 executable closures and D1's
    current.json; the "unreachable" 49c7dfd0 is WorkBench's upstream revision). Restored; owed as a maintenance item.
- Not done (not authorized): Stage 3's six units, formal benchmarks, Stage 5, a merge.
- Revisit when: the maintainer authorizes A1-6cat-sr / A2-6cat-sr training from this Top-1, or decides the volume's
  lifecycle (reserve to 2026-11-19T19:40Z).

<!-- logs/budget/decisions.md lines 16042-16073 -->
## 2026-11-07 — Stage 3 of six_category_schema_restored@v1 prepared; one authorization requested

- Context: the maintainer accepted the packed Full Search COMPLETE and its Top-1 (`1f5e4b42...`, `b74dede8...`,
  Qwen/Qwen3-4B@1cfa9a72, state_eval_hybrid@v3, protocol `b760ab7e...`) and asked for the whole of Stage 3 -- six units
  and their formal evaluation -- to be prepared for one review: no paid pod, no training, no re-search, no new data.
- Decision (prepared, NOT authorized):
  - **Units** (`plans/packed_training_plan.json`): A1-6cat-sr / A2-6cat-sr / C1-6cat-sr x seeds 20260726, 20260801,
    kinds `train_sr_a1`, `train_sr_a2`, `train_sr_c1` (replacing the never-run `train_6cat_*`). Each binds its arm's
    frozen pack (verified by re-derivation and against the freeze record, never copied or rebuilt), its unique
    supervised tokens before packing, and its own lineage: A1/A2 the packed Top-1 in place on `thprcgh7s9` (provenance:
    the search's committed record), C1 Thinking-2507's D4 Top-1 `fc28e0dd...` (relayed). The frozen recipe unchanged.
  - **Save points**: about one per hour of expected step time (A1 890, A2 1,064, C1 858 steps), keep_last 1; a later
    attempt resumes from the latest one, evaluates a trained unit without retraining it, and skips a scored one.
  - **Cost** (`plans/packed_training_budget.json`): $31.19 / $35.60 / $59.15 for the six units with their evaluations
    (28.1 / 32.1 / 48.9 GPU hours), priced on D4-Augmented's measured cross-context L40S steps; cumulative kind caps
    $18.33 / $37.54 / $17.37 = $73.24 (one resumed attempt reserved for A1 and C1, two for A2).
  - **Request** (`logs/budget/applications/research_a_stage3_sr_2026-11-07/application.json`): the three caps; A-TM
    ceiling $135.2489 -> $158.3762 (the packed search closed, its unspent $27.55 not carried); project cap $930 -> $989
    (committed $883.71 + Stage 3 + thprcgh7s9's and 4rhubprswo's next 14 days + $5 billing lag); Research A cap
    $211.25 -> $258.04; a provider top-up of at least $35 (balance $53.33; $50 recommended).
  - **Storage**: reuse `thprcgh7s9` as is (55.7 GB high water against ~65-76 GB of room; each session measures the room
    first); nothing deleted; the relay holds the packs but not six trained-weight copies (1.68 GiB headroom).
  - **Maintenance**: `converge_before_sweep.py` now identifies WorkBench's 49c7dfd0 as an upstream revision; its two
    other historical problems are registered open (`logs/maintenance/inventories/convergence_findings.json`), not
    Stage 3 dependencies.
- Alternatives considered: one kind for all six units (one cap, but one teacher reload per arm either way and no
  lineage separation of the caps); T // 2 save points (loses up to half a unit); copying the packs by scp while a GPU
  bills (A2's 262 MB at the dev box's 0.72 MB/s).
- Risks: the Top-200 + tail support under cross-context attention is unmeasured on the L40S (priced x1.05 / x1.44);
  the search's own footprint on the volume after its last level is estimated, not measured.
- Revisit when: the maintainer decides the request; or the first A1 unit measures a step outside the priced range.

<!-- logs/budget/decisions.md lines 16074-16100 -->
## 2026-11-07 — Stage 3 of six_category_schema_restored@v1 authorized; launched A1 -> A2 -> C1

- Context: the maintainer reviewed `1b9052cd` and approved the six units and their eval-set-1 evaluations ("Stage 3
  六单元正式授权"), asking for one pre-launch correction (declare the attention) and for the trained weights to get a
  verified off-volume copy.
- Decision:
  - **Grant** (`teacher_modes_token_matched_grant.json`): kinds `train_sr_a1` / `train_sr_a2` / `train_sr_c1` at
    $18.33 / $37.54 / $17.37, cumulative over attempts ($73.24); the `stage3_sr` block binds the amended plan and
    budget by sha256; ceiling $135.2489 -> $158.3762 (spent $85.1362 + $73.24); project cap $930 -> **$1,000**;
    Research A cumulative cap $211.25 -> **$262.04** (v1 $46.30 + ceiling + four 14-day volume reserves $53.36 +
    the <= 50 GB / <= $4 expansion reserve of `thprcgh7s9`); `packed_search` closed for new attempts. The project
    cap's extra room funds no Stage 3 GPU beyond $73.24 and no other experiment.
  - **Storage records**: `thprcgh7s9` and `4rhubprswo` reserves +$13.34 each (14 days); committed $883.71 -> $910.39.
  - **Plan**: `batch.context_strategy = "cross_context"` declared in all six configs; asserted at launch admission
    (`packed_training_plan.attention_problems`) and against the trainer's own step log after training.
  - **Off-volume copy**: `a1_units.persist_off_volume` uploads a unit's final fp32 weights to the relay when its quota
    admits them, re-downloads and re-hashes them; refused today (1.73 GiB left of the account's 100 GB private storage,
    2.22 GiB per unit). No relay object was retired: every candidate is either its experiment's only copy or still
    declared by a launcher. The network volume stays protected as the weights' store until storage is added or a
    retirement is decided -- an open result-persistence item, not a reason to delete anything.
- Alternatives considered: retiring the transport repo's five Phase-A leaves (5.55 GiB, local copies verified by the
  registry) -- refused because the recovery continuation's launcher still declares them; a bf16 copy (not the trained
  checkpoint); a second network volume (not authorized).
- Risks: until storage is added, the volume is a single point of loss for the six trained models (their evaluations
  and evidence leave the pod at each closeout).
- Revisit when: private relay storage is added (the next session copies every owed unit), or Stage 3 completes.

<!-- logs/budget/decisions.md lines 16101-16115 -->
## 2026-11-08 — train_sr_c1 attempt 1 failed at its first evaluation (no template); repaired, attempt 2

- Context: `a_train_sr_c1_20261108_082548` trained C1-6cat-sr-s20260726 completely (1,892 steps, 3.98 s/step, final weights
  `ed98d6e6...` on `thprcgh7s9`) and failed 2 minutes into its formal evaluation: the engine started, the first
  `apply_chat_template` raised "tokenizer.chat_template is not set". The evaluation package carried Thinking-2507's
  `tokenizer.json` and `tokenizer_config.json` only; its template is `chat_template.jinja`. No generation, row or
  score was written (the evaluation directory is empty). $2.5133 of the cumulative $17.37; pod deleted.
- Decision: an ordinary engineering failure in the harness (P12.1), not a measurement: `a1_units.py` now packages
  C1 with the lineage's pinned files (`training_plan.T2507_TOKENIZER_FILES`, the historical C1 package's three
  sidecars, verified by sha256), with a regression that loads the package's tokenizer and requires its template.
  Attempt 2 (a fresh one-use artifact) resumes from the volume: unit 1 is evaluated only, unit 2 trained and
  evaluated; its cap $10.59 (454 driver minutes) fits the $14.86 the kind has left.
- Risks: none to the science: unit 1's training is complete and unchanged; its evaluation runs once, as registered.
- Revisit when: attempt 2 closes.

<!-- logs/budget/decisions.md lines 16116-16135 -->
## 2026-11-08 — Stage 3 of six_category_schema_restored@v1 COMPLETE: six units trained and evaluated

- Context: the maintainer's 2026-11-07 authorization ("Stage 3 六单元正式授权"); sessions A1 -> A2 -> C1 on one
  Secure L40S at a time on `thprcgh7s9` (US-TX-3, $1.09/h).
- Decision / result (owner: `logs/stages/stage-2/teacher_modes/analyses/stage3_sr_result.json`; PACKED_ROUND.md
  section 16):
  - all six units trained to their final step from their own lineage's initialization (every trainer logged
    `cross_context`) and were formally evaluated on eval-set-1 v2 under nucleus_v1; static fluid correctness, two-seed
    means: A1-6cat-sr 7.19%, A2-6cat-sr 10.96%, C1-6cat-sr 4.47%;
  - registered rule: A1 - A2 INCONCLUSIVE (-3.77 pp, 97.5% [-7.21, -1.03]; excludes zero, not the 5 pp SESOI);
    A1 - C1 (descriptive) NO_GO (+2.72 pp [+0.85, +4.83]);
  - cost $30.7961 of the $73.24 cumulative caps (A1 $7.7554, A2 $15.6086, C1 $7.4321 over two attempts); every pod
    deleted with the provider's confirmation; nothing billing but the three volumes.
- Not decided here: A2's advantage is not compute-matched (3.53x steps and FLOPs, 4.6x tool-calling turns, 0.88x
  exposure); C1 - A1 is not a pure teacher difference; eval-set-1 is not a closed-loop tool-task evaluation; no
  release, Stage 4/5 or merge follows.
- Open: the six trained weights' off-volume copy (relay quota); `thprcgh7s9` must be kept until it exists. Its
  reserve (extended to 2026-12-03) and `4rhubprswo`'s (to ~2026-11-29) are booked.
- Revisit when: the maintainer reads the result, or private storage is added.

<!-- logs/budget/decisions.md lines 16136-16159 -->
## 2026-11-08 (UTC) — Behaviour-unit aggregates rescored under each record's think state (hybrid-template reports)

- Context: reading A2-6cat-sr's full eval-set-1 result, its formal reports said every `eval_behavior_v0` answer was
  empty, while the unit's own rows (`rows/*.rows.jsonl`) said none was. `scripts/shared/evaluation/eval_set_scoring.py`
  re-scored that unit for its aggregates (the unit's metrics and each `[group=...]` capability slice) without the
  record's `think_state`, so `behavior.split_generation` read every reply as a preopened think block. The per-row
  scorer (`score_behavior`, the manifest's registered adapter) always passed it.
- Decision (maintainer 2026-11-08 (UTC), "修复已发现问题"): an ordinary defect in the harness, not a protocol change.
  `eval_set_scoring.behavior_scored` now feeds both aggregates each record's think state, as the row scorer does, with
  a core regression (`tests/data/test_eval_set_registry.py::test_the_behaviour_aggregates_score_each_record_under_its_think_state`).
  `configs/stages/stage-2/teacher_modes/evaluation_identity.json` was regenerated for the changed scorer source.
- Rescoring ($0, from saved generations): every eval-set-1 evaluation under the hybrid template: the teacher in both
  modes, A1 (2026-11-02), A1-6cat-sr and A2-6cat-sr. Before the fix the same rendering reproduced all eight original
  reports exactly; after it only the behaviour unit and its three capability slices differ. The six committed reports
  were replaced (each carries a `rescored` pointer with its original sha256; the originals stay in the evidence
  archives and in git), and `a1_result.json` and `stage3_sr_result.json` were regenerated. They reproduced exactly from
  the original reports first, and afterwards only behaviour cells changed. Owner:
  `logs/stages/stage-2/teacher_modes/audit/behaviour_aggregate_rescoring.json`.
- Effect: A2-6cat-sr empty answers 100% -> 0%, valid format 0 -> 93.8 / 90.8%; A1-6cat-sr and A1 `think_closed` /
  `format_ok` 0 -> 0.60-0.75 (their empty-answer rate was already right); the teacher's non-thinking mode empty 100% -> 0%.
- Unaffected: every correctness unit, fluid reasoning, the registered A1 - A2 and A1 - C1 comparisons, and every
  Thinking-2507-lineage report (its preopened template is the default).
- Revisit when: never, for these records. A future scorer change re-renders the reports it touches the same way.

<!-- logs/budget/decisions.md lines 16160-16197 -->
## 2026-11-08 (UTC) — Stage 3 scientific closeout: verdicts kept, $0 failure analysis, storage audit and one backup application

- Context: the maintainer's "Stage 3 科学收尾、模型备份与失败原因分析" (review of `fefa7dfd`) accepted the six units and
  the behaviour-aggregate fix, and asked for a read-only storage audit, a $0 root-cause analysis and a corrected
  scoring statement. No training, search, generation, pod or storage purchase was authorized.
- Decision (science): the registered verdicts stand. A1 - A2 is INCONCLUSIVE and A1 - C1 NO_GO. The difference is not
  attributed to the thinking mode (3.53x compute). Two training seeds are not a seed sample, and no student is a
  generalization GO. The formal rate is `usable AND verified answer` over all 570 static items: degeneration and
  context-limit stops score 0, and "right-censored" applies to length statistics only.
- Result (owners: `analyses/stage3_failure_analysis.json`, `stage3_failure_analysis.py`; PACKED_ROUND.md section 17):
  - About 70% of A2 - A1 comes from usability: per seed +2.99 / +2.40 pp, against +0.17 / +1.98 pp from correctness
    among usable rollouts.
  - The thinking students fail inside the reasoning: hypothesis loops that the detector stops as rambling or cycles,
    rising with item difficulty, with no correct answer cut off.
  - A2 terminates but is wrong on 88% of its usable rollouts.
  - No training-side defect was found: every A1/A2 target ends in a supervised `<|im_end|>` and KD reads the same
    positions. Templates, think states and system message match the evaluation, and the detector flags 0 / 4 / 0
    teacher targets.
  - Termination supervision is 9x denser for A2.
  - C1's 350 cut targets are an inherited, disclosed property.
- Storage audit (owner: `logs/stages/stage-2/teacher_modes/storage/stage3_storage_audit.json`):
  - The six final weights (13.32 GiB) and their trainer state (+19.69 GiB) exist only on `thprcgh7s9`. US-TX-3 has
    no S3 API, so a pod is the only reader.
  - The relay (free-tier user account) holds 92.11 of 93.13 GiB and refused one 2.38 GB object today.
  - The provider balance is $19.97 against $1.7617/day of volumes: about 11 days, to around 2026-11-20. RunPod may
    terminate an unfunded account's network volumes, and each of the three holds a unique artifact.
  - Nothing was deleted.
- Application (owed to the maintainer; nothing is done before it):
  1. Top up the provider balance, at least $30.
  2. Subscribe the AlphaAvatar HF account to PRO ($9/month, 1 TB private).
  3. Grant one bounded persistence session, kind `persist_sr`, $2.00 cumulative:
     - one Secure L40S in US-TX-3 attaching `thprcgh7s9` only;
     - `a1_units.py copy-final` for each unit, then `resume_identity.json`, plus `trainer_state.pt` if kept;
     - every file re-downloaded and re-hashed.
     - Expected $0.6-0.9.
  4. Only after verified copies exist, decide whether `thprcgh7s9` (about $24.5/month) is retired.
- Revisit when: the maintainer answers the application, or the balance falls below one week of storage.

<!-- logs/budget/decisions.md lines 16225-16262 -->
## 2026-11-09 (UTC) — A-MIX-6cat-sr prepared at $0; one-use authorization requested (kind train_sr_mix)

- Context: the same brief, sections I-VI: a joint thinking + non-thinking Stage 3 arm from A1-6cat-sr's and
  A2-6cat-sr's frozen documents, a fresh student from the packed search's Top-1, one joint sequential packing, one
  hybrid teacher's two modes under a multi-mode lineage, each checkpoint evaluated in both modes. Stop at the paid
  boundary with the cap, the data hashes, the evaluation design and the budget revision.
- Done ($0; owners: PACKED_ROUND.md section 18, `audit/mixed_6cat_sr_freeze.json`,
  `audit/mixed_6cat_sr_isolation.json`, `plans/mixed_training_plan.json`, `plans/mixed_training_budget.json`,
  `storage/stage3_devbox_backup.json`):
  - **Data.** 56,408 turns and 11,862,564 unique supervised tokens before packing (50.04 : 49.96). Every span is in
    its mode's think state, and isolation is zero on every key. One stream gives 6,467 packed sequences; the formal
    consumer re-derived them.
  - **Units.** Two units of 9,701 optimizer steps each; save every 1,104 steps.
  - **Core change.** `aadistill.training.lineage` gained `modes` with one source per mode, with a core regression,
    instead of exempting the pack by `mode: null`.
  - **Driver.** `a1_units.py` evaluates a unit once per listed mode, each in its own directory.
  - **Kind.** `train_sr_mix` has its own grant block, `stage3_mix`; the six units' block never covers it. Its polls
    carry the six -sr weights (and its own) to the dev box.
  - **Analysis.** `mixed_analysis.py` is checked on stand-ins.
- Application (`logs/budget/applications/research_a_mix_2026-11-09/application.json`):
  - **Kind cap.** `train_sr_mix` cumulative $45.17, first attempt $40.31; expected $23.70 / 21.3 GPU h; upper
    $38.27. One Secure L40S on `thprcgh7s9`, no separate pilot. US-TX-3 was absent from the L40S stock list when read;
    the session waits for capacity rather than changing the card.
  - **Budget revisions.** Close `stage3_sr`; its unspent $42.44 is not carried. The A-TM ceiling goes from $158.3762
    to $161.1023 and the Research A cap from $262.04 to $264.77. The project cap stays $1,000 (committed $879.71 ->
    $924.88).
  - **Top-up.** Provider balance $18.80 at 2026-11-09T10:17Z, about 10.7 days of the three volumes: at least $30,
    $60 recommended.
  - **Withdrawn.** The 2026-11-08 HF PRO request ("不用优先考虑 HF PRO").
  - **For your decision, not done.**
    - Retire `4rhubprswo`. It holds the v2 Top-1, the A1 (2026-11-02) units and the v2 search state, none with an
      active consumer. It is the only copy of those bytes, so the deletion is irreversible. It would save about
      $24.5/month.
    - After A-MIX and the verified dev-box copies, retire `thprcgh7s9`'s trainer states, then the volume.
- Science: every mixed comparison is descriptive (2.0x unique data, 0.9985x A1 + A2's FLOPs). The registered
  A1 - A2 INCONCLUSIVE and A1 - C1 NO_GO stand.
- Revisit when: the maintainer answers the application.

<!-- logs/budget/decisions.md lines 16263-16306 -->
## 2026-11-09 (UTC) — A-MIX Stage 3 authorized (kind train_sr_mix); CPU-pod backup not feasible; committed figure corrected

- Context: maintainer 2026-11-09, "AlphaAvatar-distill — A-MIX Stage 3 与 Dev Box 备份正式授权" (review of 1cbedaa7).
  Accepts the frozen data, the joint packing, the lineage, the two-seed plan and the two-mode evaluation; approves
  `train_sr_mix`; conditionally allows a CPU-pod backup kind (cumulative <= $2.00).
- Decision (grant `teacher_modes_token_matched_grant.json`, amendment 2026-11-09):
  - **Kind cap.** `train_sr_mix` $45.17 cumulative over its attempts; the first attempt is at most $40.31. One Secure
    L40S on `thprcgh7s9`. A recovery reuses the checkpoints and never resets the cap. No stock means wait, never an
    A100. The `stage3_mix` block binds the mixed plan, budget and freeze record by sha256.
  - **Closed.** `stage3_sr` (spent $30.7961; its unspent $42.4439 is not carried).
    `token_matched_phase.stage3_grant_problems` now refuses a closed Stage-3 block, as it already did for
    `packed_search`.
  - **Ceilings.** The A-TM ceiling goes $158.3762 -> $161.1023 and Research A $262.04 -> $264.77. The project cap
    stays $1,000.
- CPU-pod backup: NOT FEASIBLE, no resource created
  (`logs/stages/stage-2/teacher_modes/storage/stage3_cpu_backup_probe.json`).
  - The provider's CPU stock query (`cpuFlavors.specifics`) returns no stock for any CPU flavor or size in US-TX-3.
    The same query returns High/Medium in 15 other datacenters.
  - A network volume attaches only in its own datacenter. Price would have been $0.06/h for 2 vCPUs.
  - The $2.00 allowance is not taken; the ceilings above exclude it.
  - The six -sr weights ride on `train_sr_mix`'s polls as planned (`stage3_backup.py`).
- Correction to the 2026-11-09 application's position. Its committed $879.7063 was an UNDERCOUNT, not a release.
  - **Cause.** Its snapshot (`runpod_billing_v2_2026-11-09T1017Z.json`) was fetched with a billing window starting
    2026-08-01. `mixed_governance.provider_snapshot` and every issuer read from 2026-06-01, so the 2026-06/07 pod
    charges, $61.4776 already spent, were missing.
  - **Correct position.** Re-read at 2026-11-09T18:49Z with the rule's window
    (`runpod_billing_v2_2026-11-09T1849Z.json`): provider-billed $891.7166, committed $941.1838, project remaining
    $58.8162, balance $18.2096.
  - **What moved since 11-08.** From $940.165 at 2026-11-08T15:15Z, committed rose $1.02, all money already spent.
    The balance fell $20.19 -> $18.21 = $1.98, the three volumes' days alone, so no pod charge happened after that
    read. The extra $1.02 billed was charged before it and posted later: C1 attempt 2's pod `rewxclkmglugal` had just
    ended, and the 11-08T18:35Z snapshot holds its full $4.9182. The $1.98 of volume-days moved from the storage
    reservations into the bill, with no net change.
  - **What committed never contains.** No authorization release enters "committed": it is provider-billed + unposted
    sessions + the volumes' future reservations. Unspent grant remainders (stage3_sr's $42.44, packed_search's
    $27.55) live only in the ceilings, and closing them refunds nothing at the provider.
  - **With this kind.** $941.18 + $45.17 = $986.35 <= $1,000 (the application's $924.88 was wrong by the same
    $61.48).
- Funding at issue: the issuer requires the live balance to cover the session's hard cap. At $18.21 the dry run
  refuses for that reason alone (`REFUSED at $0: ... holds $18.2095660244, less than the $40.31 hard cap`). Launch
  waits for the maintainer's top-up to land; a planned top-up is not money.
- Revisit when: the balance covers $40.31 (launch), or the A-MIX units and all eight dev-box copies are verified
  (volume retirement proposal).

<!-- logs/budget/decisions.md lines 16374-16395 -->
## 2026-11-10 (UTC) — A-MIX-6cat-sr COMPLETE: two seeds, both modes, one attempt ($23.4143 of $40.31)

- Context: the maintainer's 2026-11-09 brief "A-MIX Stage 3 与 Dev Box 备份正式授权" authorized `train_sr_mix`
  ($45.17 cumulative, first attempt $40.31) and asked for both seeds' training and dual-mode evaluation without a
  further approval.
- Done: `a_train_sr_mix_20261109_193709`, one Secure Cloud L40S on `thprcgh7s9`, 1,265 min; both units 9,701 steps,
  each checkpoint scored on eval-set-1 v2 in thinking and non-thinking mode; ALL_DONE 17:21:50Z; pod deleted,
  provider confirms gone; the account holds only the three recorded volumes. All-in $23.4143 (GPU $22.9813, container
  disk $0.4329); the kind's cumulative is $23.4143 of $45.17. The separate $2.00 backup allowance was not used: the
  backup rode on the training pod's polls.
- Result (`analyses/mixed_result.json`, descriptive): static fluid correctness 10.26% (thinking) and 11.23%
  (non-thinking); mixed-thinking - A1 +3.07 pp [+0.71, +5.68] INCONCLUSIVE; mixed-non-thinking - A2 +0.26 pp
  [-1.72, +2.08] NO_GO; thinking - non-thinking of the same checkpoint -0.96 pp [-3.08, +1.18] NO_GO. Not a pure
  mode-mixing effect (twice the unique data, 4.52x A1's / 1.28x A2's compute). Registered A1 - A2 INCONCLUSIVE and
  A1 - C1 NO_GO unchanged.
- Backup: all eight students' final weights on the dev box, hash-verified (`storage/stage3_devbox_backup.json`); the
  keep-condition on `thprcgh7s9` is met, and no volume deletion is authorized by this brief. Evidence archive
  `fadea626...` (all eight units) on the dev box and the relay, verified.
- Not done, by the brief: no Stage 4/5/6, no merge, no volume deleted, no HF upload retried.
- Revisit when: the next explicit retirement decision (`4rhubprswo`, `thprcgh7s9`'s search states and closed
  trainer state).

<!-- logs/budget/decisions.md lines 16396-16418 -->
## 2026-11-10 (UTC) — Research A closed: CURRENT METHOD NO_GO; storage retirement prepared, nothing deleted

- Context: the maintainer's brief "AlphaAvatar-distill — Research A 最终科学收尾与存储退役准备" (review base
  `c7d7950b`): accept A-MIX, register the verdict, explain `validation_passed`, re-verify the backups, query the relay's
  real quota, prepare a volume retirement list. No new GPU work, no deletion.
- Decision: **CURRENT METHOD NO_GO** for the combination of structural initialization (packed Top-1), teacher-native
  six-category data and recovery KD: static fluid 7.19% (A1), 10.96% (A2), 10.26% / 11.23% (A-MIX thinking /
  non-thinking) at 4.52x A1's compute. Not a verdict on 596M capacity; not attributed to decoding, a few truncated
  targets or EOS. A restart first measures the teacher's reasoning retained through initialization and objective.
  Registered and descriptive comparisons unchanged; nothing rescored (`analyses/research_a_closeout.json`).
- `validation_passed`: False by construction on every formal kind (no `Launch.verdict`); the frozen outcomes are not
  rewritten; `study_engineering.closeout` writes `null` with a `validation` note from now on.
- Backups: eight Dev Box weights and the evidence archive re-verified; relay 72.59 GiB used, 20.54 GiB admitted (the
  22.21 GiB retirement was freed). Proposed: upload the seven weights the relay lacks from the dev box ($0, ~7 h).
- Storage: `storage/volume_retirement_proposal_20261110.json` (PROPOSED): retire `thprcgh7s9` after the upload,
  `4rhubprswo` without a rescue (the v2 Top-1 and A1 v1's weights are historical, no consumer), `am5m373kuq` once
  H1-PA's and the mixed calibration's reviews are confirmed closed. Research A v1's evidence, found only under the
  disposable `.scratch/research_a/`, was hard-linked into `~/aad-artifacts/research_a/scratch_evidence_20261110/`.
- Budget terminal: A-TM $139.3466 of $161.1023; project committed $964.60 of $1,000; balance $43.03, 0 pods.
- Open: the retirement list; the relay upload; the two reviews; closing the A-TM grant's remaining kinds (only
  `packed_search` and `stage3_sr` are marked closed).
- Revisit when: the maintainer approves the retirement list.

<!-- logs/budget/decisions.md lines 16419-16474 -->
## 2026-11-11 (UTC) — Research A CLOSED: every paid authorization closed; the research branch squash-merged into main

- Context: the maintainer's "AlphaAvatar-distill — Research A 最终关闭与 Squash Merge Main" (independent review of
  `e79c8f6a`): accept CURRENT_METHOD_NO_GO; close every new paid execution of Research A with one study-level gate;
  one convergence validation; squash-merge the branch into `main`. No GPU work, no volume deletion, no upload.
- Decision (science, frozen): CURRENT_METHOD_NO_GO for the combination of the current structural initialization,
  teacher-native data and recovery KD. Not: 596M parameters too few, thinking distillation ineffective, the decoding
  parameters or the few truncated targets the main cause. Every preregistered and descriptive comparison and every
  frozen `validation_passed` record unchanged; nothing regenerated, rescored or retrained.
- Decision (authorization): the A-TM grant (`approvals/teacher_modes_token_matched_grant.json`, all 14 kinds) and the
  A-E grant (`approvals/teacher_modes_engineering_grant.json`, Research A's engineering validation) end with a `closed`
  block: the decision, UTC time and source, the spend (A-TM by kind), the lapsed remainder (A-TM $21.7557 of
  $161.1023, A-E $2.7911 of $3.50: not carried forward, refunded or transferred) and the commit and sha256 of the grant
  before closure. Everything above the block is unchanged, `status: granted` included. Research A v1's grant was
  closed 2026-10-31.
- Mechanism: `study_engineering.require_open`, one study-level gate, in `grant` (so `issue` and the funding
  precheck), in `launch_main` before an artifact, the bundle or the provider is read, and as the runner's first
  precheck (`the_study_is_open`); `token_matched_phase.main` checks it before any kind's gate or launch spec.
  Read-only work reads `grant_record` (tool_pilot's envelope reconciliation and amendment draft moved to it).
- Alternatives considered: a `closed` marker per kind block (the brief asked for one study-level gate; a kind added
  later would be open by default); `status: "closed"` (loses the record that the grant was valid when it funded each
  run); removing the grant (destroys the historical amounts).
- Tests: `scripts/stages/stage-2/teacher_modes/tests/test_research_a_closure.py`, 62 tests: issue and launch through
  the study's own command and the shared functions for all 14 kinds, real and dry-run; a real issued artifact under an
  unused run refused by the closed grant and passing the gate under the grant's historical snapshot; the runner's
  first precheck; A-E and v1 closed; read-only reads of the closed grant; the pre-closure bytes. Provider, session,
  runner and relay are trapped: none is reached. With `require_open` a no-op, 60 of 62 fail.
- Regressions the convergence run found, repaired without weakening an assertion: two `test_study_engineering` tests
  unpacked the prechecks by position (now by name); five registry tests still required bytes retired on this branch
  behind tombstones (D1 finalists q1, q3, q4 on 2026-10-28; the Phase-A leaf C1 beat on 2026-11-09, its protection
  lifted by the maintainer's 2026-11-09 decision): they now require the identity, the tombstone and that decision,
  and the zero-copy lifecycle test removes q2, the finalist that still has a copy; the forward-baseline registry test
  compared against the historical v1 instead of the selected v2 (both name q2); two A-MIX tests and one B-E test
  asserted the state before A-MIX ran and before the two Research A volumes existed (now: a historical grant
  snapshot, the record's eight units, the volumes the live storage records own); one docs test re-imported its own
  module as `tests.docs...`, which a1_units' `sys.path` entry shadows with calibration_volume's `tests` package in a
  shared process (it now patches itself). Four failures of the closed migration suite exist on `main` as well and
  are left: a registry row without a field, two dev-box-local data paths and a stale D1 pause text.
- Final suites on the final tree (AGENTS.md 2.8a, reported apart): core full suite 4,104 passed / 25 failed / 50
  skipped (16 min); the 25 are all `tests/integration/test_simulator_restore.py`, the pod simulator refusing below
  its 20 GiB free-disk floor (the dev box had 7.2 GB), and that file with `AAD_TEST_PODSIM_MIN_FREE_GIB=3` passes
  36/36. Experiment suites (teacher_modes, shared, projected_residual, calibration_volume, reasoning_data,
  migration): 1,408 passed / 4 failed / 4 skipped (5 min); the 4 are the migration failures that also fail on
  `main`. Historical suites of other closed experiments: not run.
- Research B: its teacher stays `pending`; nothing formal runs; this integration authorizes nothing for it.
- Storage: the three volumes unchanged; the retirement list stays a proposal; the eight students' weights (dev box,
  32 files) and the evidence archive `fadea626...` (dev box, relay LFS sha256) re-hashed 2026-11-11T09:41Z, all
  equal. The seven relay uploads are a later $0 storage closeout. The Research A v1 evidence in
  `~/aad-artifacts/research_a/` is hard links: one physical copy, not cross-storage redundancy.
- Provider, read-only 2026-11-11T09:39Z: balance $41.93, 0 pods (all states), three volumes at $0.073/h; billed
  $917.9966, committed $964.6011 of $1,000. This decision spent $0.
- Integration: AGENTS.md P12.2 squash, source `research/teacher-modes-and-projected-residual` kept and its final tip
  tagged `archive/research-teacher-modes-and-projected-residual-2026-11-11`; merge base `72492e46`; the squash
  commit names the tip. 769 cited commits resolve, 139 of them only on the branch.
- Revisit when: the maintainer decides the volume retirement list, or opens a new study.

