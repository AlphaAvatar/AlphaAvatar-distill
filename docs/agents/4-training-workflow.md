# 4. Training Experiment Workflow

> Agent contract, section 4. Indexed by [`AGENTS.md`](../../AGENTS.md), which lists every clause and when to read it.

## 4.1 Stage advancement rule

The training workflow is staged. Agents must follow the stage order below.

Do not skip stages unless there is a documented reason. A later stage may start only when one of these is true:

1. the current stage passes its validation gate;
2. the current stage has plateaued under a predefined budget;
3. the user explicitly approves moving forward with a logged reason.

A plateau means the current stage no longer improves meaningfully under the agreed budget. By default, use one of:

* no meaningful improvement across three comparable runs;
* less than 1% relative improvement in the stage target metric;
* improvement smaller than measured run-to-run variance;
* the current bottleneck clearly belongs to the next stage rather than the current stage.

Do not cherry-pick lucky runs. Official claims should report the number of runs and variance when possible.

**Multi-seed comparisons: the first seed first (maintainer decision 2026-12-15).** When models are compared over
several seeds, the first seed's full training and evaluation may finish before any further seed starts.
- **A clearly worse first seed may stop there.** If the first seed's model is clearly worse than its comparator, the
  further seeds need not start: the work stops at review and the maintainer decides.
- **No common threshold.** No promotion threshold is set across experiments. Each review judges its own result in its
  own context.
- **One seed is exploratory.** A single-seed result is never confirmatory evidence, whichever way it points.
- **Registered plans stand.** A registered plan's seeds are not changed by this rule, and a frozen plan stays frozen.

Before starting any stage, the agent must decide and record one of:

* **Ask user first**: required for expensive, irreversible, public-facing, or ambiguous actions.
* **Act directly**: allowed for small, local, reversible, clearly scoped implementation, verification, logging, or documentation work.

Every stage must be reproducible, recorded, and resumable.

---

## 4.2 Stage 0 — Initialization warm-up data collection

Goal: collect the teacher signals needed for teacher-aware student initialization.

**Stage 0/1 primary objective (clarified 2026-08-05).** Stage 0 and Stage 1 are
the student-*initialization* stages. Their immediate primary objective is to give
the student a **materially lower true step-0 initialization NLL** than a random or
naive initialization under the same architecture, tokenizer, corpus and evaluation
protocol.

They are **not** expected to complete autonomous behaviour recovery. Their role is
to provide a better starting point for the offline Stage 2/3 experiments, so their
downstream value must be **tested rather than assumed**. A successful
initialization should ideally produce: lower step-0 NLL; faster Stage 2/3
behaviour recovery; fewer supervised tokens or steps to reach a usable-rollout
level; greater seed stability; less behavioural collapse during training; and,
once behaviour is comparable, better secondary correctness.

**Do not equate lower initialization NLL with recovered behaviour** unless matched
downstream experiments demonstrate that relationship. Keep initialization NLL,
teacher-native CE, FineWeb NLL and teacher-forced top-1 as **separate** metrics;
do not silently substitute one for another or combine them into a common scale.

This stage is specifically for initialization, not for full offline distillation.

Inputs may include:

* teacher model;
* tokenizer;
* small initialization warm-up dataset;
* target student architecture draft;
* target device or latency budget;
* target dtype or quantization mode.

Collect only what is needed under a logged cache budget:

* selected residual stream hidden states;
* final hidden states;
* embedding/token frequency statistics;
* FFN intermediate activations;
* attention outputs when needed;
* top-k logits or sampled logits when needed for lm-head projection;
* prompt metadata for coverage analysis.

The initialization warm-up data should be small but diverse enough to support stable projection and structural initialization. It may include general text, instruction samples, reasoning snippets, RAG/evidence-reading examples, tool-format examples, code/math subsets, and refusal/uncertainty examples.

**Reasoning-oriented calibration (maintainer decision 2026-10-16).** Stage 0 remains the collection of teacher signals for structural initialization, not a training stage. Future Stage-0 dataset-volume and mixture experiments:

* prioritize coverage of abstract rule induction, analogy, compositional reasoning, contextual rule application, multi-step deduction and problem-solving, with diverse task structures and reasoning lengths;
* keep the supporting language, numerical and procedural data the reasoning signal depends on, but do not allocate data merely to imitate the teacher's whole knowledge distribution;
* account in **effective supervised/scored token positions**, not only raw token counts, and measure whether sampling preserves the reasoning positions and structural signals it is meant to carry;
* measure how dataset size and mixture move DEPTH, FFN, WIDTH and ATTENTION selection, initialization stability and the downstream retained capabilities on the P10.2 axes;
* compare calibration mixtures under controlled structural and training conditions.

Teacher-native reasoning traces remain the signal source, but their length, fluency or low KL alone does not establish reasoning quality. Completed experiments' frozen calibration evidence is not changed.

Default action policy:

* **Act directly** for toy data collection, fake/tiny teacher dry runs, cache schema implementation, and deterministic validation scripts.
* **Ask user first** before downloading large datasets, using paid APIs, running large teacher inference, or storing large activation caches.

Validation gate:

* dataset manifest exists;
* tokenizer identity and hash are logged;
* teacher checkpoint ID and revision are logged;
* activation cache manifest exists if a cache is created;
* cache size and sampling policy are logged;
* teacher deterministic validation passes or variance is measured;
* projection dry run can read the collected signals;
* the run can be reproduced or resumed from logged metadata.

---

## 4.3 Stage 1 — Projection and structural initialization

Goal: create a complete student checkpoint initialized from teacher structure and teacher activations instead of random weights.

Default initialization direction:

* embedding uses embedding PCA or token-frequency weighted embedding PCA;
* lm head uses a logit-preserving projection when practical;
* hidden width uses grouped teacher activation PCA projections;
* attention uses sandwich initialization of the form `P_out^T W_t P_in`;
* FFN intermediate width uses activation-importance top-k neuron selection instead of a full dense intermediate projection;
* depth compression uses teacher-span-to-student-layer mapping, with late teacher layers compressed less aggressively;
* projection matrices are used for initialization and early alignment, then removed from the final student graph unless explicitly justified.

Baselines to compare when practical:

* random student initialization;
* random projection;
* global PCA projection;
* grouped PCA projection;
* ordinary SVD for local low-rank cases;
* activation-aware SVD for local linear compression cases.

**Forward baseline (maintainer decision 2026-10-17).** New initialization work
runs the selected forward baseline unless its own registered protocol declares
a deviation.
- **Where the method lives.** One versioned record under
  `configs/shared/baselines/`, resolved by `shared.forward_baseline` through the
  generic `aadistill.initialization.baseline`. The record holds the operators,
  scoring positions, distribution support, KL references, execution profile
  and search.
- **Read it, don't copy it.** Take every term from the resolver; never retype
  one into an experiment.
- **Identities do not cross profiles.** A recorded artifact is the expected
  artifact only for the execution fingerprint it was materialized under. A
  historical reference initialization is not the expected artifact of a new
  materialization under a different profile.
- **Historical comparators are a separate question.** `standing_incumbent()`
  keeps answering for past rounds, and selecting a baseline rewrites no
  historical verdict.

**One seed per condition by default (maintainer decision 2026-11-28).** New
depth-initialization experiments train and evaluate each condition once, at
seed 20260726, unless their own registered design says otherwise.
- **Nothing is shortened.** Each condition gets the full recovery: the
  recipe's steps, data and evaluation.
- **Then report and wait.** A second seed is never started automatically. The
  report does not invent a promotion threshold; whether to add seeds is the
  maintainer's decision after review.
- **Read it as exploration.** A single-seed result is exploratory evidence. An
  interval from resampling items measures item sampling with each checkpoint
  fixed. It is not evidence about training randomness.
- **Where it lives.** The design's `training.single_seed`. Plan generation
  copies it into the plan and refuses a plan with more than one seed under it.
- **History is unchanged.** Earlier experiments keep their registered seeds and
  protocols.

**Depth initialization baseline (maintainer decision 2026-12-08).** Stage 1
depth-initialization work starts from R: the real-response preference-margin
layer selection (`depth_margin_selection`, arm `depth_margin_real`).
- **Where it lives.** `configs/stages/stage-1/depth_initialization_baseline.json`
  (`stage1.depth.real_margin_v1`), resolved by
  `stages.depth_margin_selection.baseline`. Cite its path and sha256; never
  retype a term from it.
- **The method.** With the current student S as reference, bypass each
  candidate layer l and score Δ_l = J(S) − J(S∖l) on R's frozen calibration
  data, preference pairs and weights. Delete the layer with the smallest
  signed Δ_l, then re-score on the smaller student, until 36 → 16. The core
  operators stay generic; the kept layers live in the experiment's init record.
- **Reuse.** With the same teacher and the same 36 → 16 setting, reuse R's
  registered untrained init (`a16c81ad…`, artifact `f7bff85a…`).
- **Comparators are seed-matched.** A new experiment trained at seed 20260726
  compares with R's 20260726 unit, and one at 20260801 with R's 20260801 unit,
  on the existing full eval-set-1 evidence.
- **History is unchanged.** D (SOB1's KL greedy selection) stays a historical
  control, and completed experiments keep the baselines they registered. The
  full-structure forward baseline above is not changed by this decision.

Default action policy:

* **Act directly** for implementing initialization code, toy-model shape checks, small CPU/GPU dry runs, local baseline scaffolding, and metadata logging.
* **Ask user first** before selecting an official teacher, committing to a serious student architecture, running expensive initialization, or declaring an initialization recipe as the official baseline.

Validation gate:

* initialized student checkpoint loads;
* forward pass works;
* parameter count matches the target;
* shape checks pass for embedding, lm head, attention, FFN, and norm layers;
* initialization recipe hash is logged;
* initial evaluation report exists;
* at least one baseline comparison exists, or the reason for deferring it is logged;
* checkpoint metadata exists;
* resume or reload path works.

---

## 4.4 Stage 2 — Offline warm-up data collection

Goal: collect or prepare the offline training data used after structural initialization.

This stage is separate from Stage 0. Stage 0 collects data for initialization; Stage 2 prepares the broader offline warm-up and distillation data used to teach the initialized student.

Inputs may include:

* SFT data;
* teacher-generated answers;
* teacher top-k logits or sampled logits;
* hidden/span distillation targets when needed;
* RAG/evidence-grounded reasoning data;
* tool-use formatting data;
* refusal and uncertainty data;
* code/math subsets;
* realtime interaction data;
* long-context samples.

The data should be organized by intended training use, not mixed into an opaque blob. Each model recipe must label data groups as primary capability transfer, supporting capability, non-negotiable safety/deployment constraint, evaluation-only, or out of scope. Mixture weights must follow the declared target capability instead of assuming that every teacher capability deserves equal preservation.

The recommended groups below are candidates, not mandatory coverage requirements. Before adding a group to the training mixture, record why it is needed for the recipe's target capability or constraints, what capacity or compute it consumes, and how its alignment tax will be measured. Groups that are not required — including refusal or uncertainty for a reasoning-focused recipe — may be omitted from training and retained only for evaluation.

**Reasoning-transfer priority (maintainer decision 2026-10-16).** Stage 2 data should transfer the teacher's problem-solving *process*, not simply its factual answers. Prioritize:

* self-contained reasoning tasks with independently verifiable solutions;
* novel rule induction from examples, and symbolic and spatial transformations;
* compositional and counterfactual reasoning, and in-context adaptation to rules not supplied during training;
* algorithmically generated tasks with controlled difficulty;
* teacher reasoning trajectories that lead to verified correct results;
* the supporting language and conceptual knowledge these tasks need.

Data-quantity and mixture experiments treat raw quantity, effective reasoning-token count, difficulty, rule-family diversity, trajectory quality and mixture proportion as separate factors. A longer chain of thought is not better by default. The teacher-native thinking and output protocol is kept (P17) unless a separately authorized experiment changes it.

Recommended data groups:

* self-contained and generated reasoning tasks (rule induction, transformation, composition) — the primary-transfer candidates for a fluid-reasoning recipe (P10.2);
* general instruction following;
* RAG reading and evidence-grounded reasoning;
* multi-hop QA;
* tool calling and structured outputs;
* refusal, uncertainty, and safety behavior;
* code and math subsets;
* realtime interaction;
* long-context understanding;
* quantization-sensitive calibration/eval samples.

Teacher-generated targets should preserve the selected teacher's native output protocol consistently across every data group selected by the recipe. Refusal is not a framework-level special answer type and is not a mandatory training slice. If refusal or uncertainty is included, do not retain a public target, reject a teacher target, or change the data mixture solely because the teacher's refusal is longer than an annotator-written refusal. If it is excluded, the reason must be capability scope or a measured alignment-tax tradeoff, not a refusal-specific formatting shortcut. Generic hygiene rules may reject truncated, malformed, corrupted, or unparseable generations; correctness and quality checks must be explicit, logged, and applied according to the task rather than through a refusal-specific word-count shortcut.

Default action policy:

* **Act directly** for creating data manifest schemas, tiny sample manifests, validation scripts, local format converters, and deduplication checks.
* **Ask user first** before downloading large datasets, generating large teacher-output datasets, using paid teacher APIs, adding license-restricted data, or changing the official data mixture.

Validation gate:

* data manifests exist;
* dataset names, revisions, licenses, and hashes are logged where available;
* filtering and deduplication rules are logged;
* teacher-generated data includes teacher ID, revision, decoding config, and prompt template;
* data can be loaded by the intended training pipeline;
* small-batch dry run passes;
* data mixture is reproducible;
* the capability role of every included data group and every intentional omission is recorded;
* teacher-generated targets preserve the recorded teacher protocol across the task groups that are included;
* target acceptance or fallback decisions are not based solely on generic answer length;
* alignment tax is measured or a concrete ablation plan is logged for auxiliary or alignment-oriented slices;
* known data risks or license constraints are recorded.

---

## 4.5 Stage 3 — Student recovery

Goal: recover the initialized student before full on-policy training.

**Stage 2/3 primary objective (clarified 2026-08-05).** Stage 2 and Stage 3 are
the offline student-*behaviour-recovery* stages. Their primary objective is to
restore **stable autonomous rollout capability**, so the student can later produce
usable trajectories for Stage 5/6 on-policy distillation.

This usable-rollout objective is a **recovery-readiness** criterion: it says the
student produces trajectories worth training on. It is not the programme's
ultimate objective, which is reasoning transfer measured on the P10.2 axes
(maintainer decision 2026-10-16), and a usable-rollout gain is never reported as
a reasoning gain.

Evaluation hierarchy — do not invert it:

* **Primary — autonomous rollout behaviour:** non-empty output; natural
  termination; no severe repetition or degeneration; no context-limit failure;
  protocol-valid output.
* **Secondary — task performance:** overall correctness; per-task correctness;
  correctness conditional on a behaviour-valid/usable rollout.
* **Diagnostic only:** teacher-forced reasoning top-1 and mean rank;
  teacher-native CE; FineWeb NLL; training loss.

The primary sample-level metric is

```
usable_rollout = non_empty AND natural_termination AND no_severe_repetition
                 AND no_context_limit AND protocol_valid
```

implemented in `src/aadistill/evaluation/usable_rollout.py`. Report
`usable_rollout_rate` **together with every component rate**. Do not hide
trade-offs inside an arbitrary weighted average, and note that the components are
not independent — `protocol_valid` subsumes two of them by construction, so the
conjunction must not be presented as five agreeing checks.

`usable_rollout` is blind to correctness by construction: a terse contentless but
well-formed reply scores perfectly. That is why correctness is a separate
secondary axis and must never be folded in.

Any Stage 2/3 pass threshold must be **registered prospectively**, before the run
it judges. Post-hoc re-analysis may rank candidates and inform a future gate; it
must not be cited as though it had been pre-registered.

This stage may include multiple recovery sub-stages, but they belong to the same high-level stage:

1. FFN and norm recovery;
2. attention + FFN block recovery;
3. student-forced span recovery;
4. optional full-model offline KD/SFT warm-up.

The purpose is to repair structural compression damage and reduce mismatch between teacher-forced training and real student execution. Stage 3 is selective: it should prioritize the model recipe's declared reasoning and agent-decision target rather than indiscriminately imitate every teacher capability. Any alignment- or behaviour-shaping component must be evaluated for alignment tax against the primary capability metrics.

Recovery losses may include:

* CE/SFT loss;
* top-k logit KD;
* hidden or span distillation;
* projected teacher span output reconstruction;
* cosine alignment;
* RAG/evidence-grounded reasoning loss;
* tool-use formatting loss;
* refusal and uncertainty examples;
* quantization-aware loss when target deployment is quantized.

Recommended recovery order:

1. freeze attention and recover FFN/norm when useful;
2. unfreeze attention and train compressed blocks as functional units;
3. use student-generated intermediate hidden states for student-forced span recovery;
4. train all final student parameters with offline KD/SFT once local recovery is stable.

Do not force attention-map equality when head count, hidden width, or GQA grouping differs. Prefer block output loss, projected hidden/span loss, and generation behavior.

When Stage 3 uses teacher-generated SFT targets, use the teacher's native output protocol consistently across every task group selected by the model recipe. Refusal and uncertainty are optional capability slices, not framework requirements. If selected, they follow the same generation, storage, hygiene, and quality rules as other examples; the core must not impose a special refusal answer, generic maximum word count, or fallback to a public target merely to make the answer shorter. If omitted, record the capability-scope or alignment-tax reason and keep any required safety evaluation as a separate guard rail. Any task-specific brevity requirement must be explicit in the prompt or recipe and must not override correctness, relevance, or completeness. Realtime goals must be measured through deployment and runtime metrics rather than manufactured by shortening training answers.

Default action policy:

* **Act directly** for toy recovery loops, unit tests, loss implementation, checkpoint/resume tests, and small local dry runs.
* **Ask user first** before starting long-running training, using paid GPUs, changing the official recovery recipe, or declaring a recovery result as an optimization record.

Validation gate:

* recovery run is reproducible from logged command and config;
* checkpoint can resume;
* training loss and validation proxy are logged;
* no exploding activations or severe generation collapse;
* generation smoke test produces valid tokens;
* autoregressive behavior improves or failure is explained;
* teacher-generated targets are not accepted, rejected, or replaced solely by generic answer length;
* response quality and protocol fidelity are evaluated separately from latency and answer length;
* primary reasoning or agent-capability metrics are reported separately from alignment, safety, style, and format metrics;
* any alignment tax introduced by the data mixture, objective, filtering, or protocol constraints is measured, or explicitly logged as unresolved before adoption;
* latency and memory are measured when relevant;
* quantized evaluation is run if the target deployment is quantized;
* stage result is documented in experiment logs.

---

## 4.6 Stage 4 — Online data collection

Goal: collect data from the student’s own generation distribution for on-policy distillation and preference optimization.

This stage addresses the mismatch between offline teacher-forced training and real student rollouts.

Process:

1. student generates rollouts;
2. teacher, verifier, rule-based checker, reward model, or human feedback evaluates outputs;
3. positive, negative, corrected, or ranked examples are stored;
4. data is filtered, deduplicated, and assigned to an on-policy training mixture.

**Rollout generation runs on an efficient, isolated rollout service, not in the training process.** This is the intended architecture for Stage 3, Stage 4 and Stage 5 alike, and it follows normal practice in modern LLM RL systems: an inference-optimized engine generates rollouts, asynchronously and at a different cadence from the trainer, and the resulting policy mismatch is handled **explicitly** rather than avoided. In-stack `model.generate` is retained only as a reference implementation, a debugging path, a small-scale correctness oracle, or a fallback when no efficient engine is available. It is not the planned production rollout path.

**Byte-for-byte or greedy token agreement with the training stack is not an adoption requirement for a rollout engine.** A different engine implementation produces a measurable policy mismatch; that is a quantity to correct, not a disqualification. Requiring token equality would also be self-defeating, since decoding is not even batch-invariant within a single stack. Mismatch is instead handled through: token-in/token-out rollout records; rollout-policy log probabilities; trainer-policy log probabilities; policy/checkpoint versioning; bounded staleness and weight synchronization; token- or sequence-level importance sampling; clipping, masking, or rejection of excessively off-policy samples; and reproducible hashed snapshots of the exact rollout tokens and metadata. The question an engine must answer is whether its mismatch can be **quantified and corrected within a pre-registered stability bound** — not whether it reproduces another engine's tokens.

No engine becomes the standing choice on a single measurement. A candidate is compared against at least one other serious candidate under a fixed budget before adoption, and the comparison is recorded as a decision record.

**Every engine is benchmarked in a compatible, engine-native environment — its own current official image, on host hardware and drivers that image supports.** Do not force an engine onto the training image, and do not downgrade an engine to fit the training environment: a version pinned backwards for compatibility is not a measurement of that engine, because scheduler, kernels, CUDA-graph behaviour, throughput, log-prob support and operational characteristics all move between releases. Select the host, GPU and image before launch from the engine's requirements and cost, rather than inheriting whatever the previous session used. An engine that cannot run because the *infrastructure* was chosen wrongly has not lost the comparison and must not be recorded as if it had; fix the infrastructure or substitute another candidate.

Because engines ship their own images, expect one pod per engine rather than one pod per session, and budget accordingly.

Every arm pins and reports: engine name and exact version or commit; official image digest; CUDA runtime and host driver version; torch and transformers versions; GPU architecture; dtype and quantization; attention and sampling backend; and the observed rollout token/log-prob API behaviour. A benchmark that cannot state these is not reproducible and does not support an adoption decision (P4).

Online data may include:

* student answers and teacher corrections;
* preferred vs rejected responses;
* tool-use success/failure traces;
* RAG answer faithfulness checks;
* self-correction traces;
* refusal/uncertainty comparisons;
* realtime interaction rollouts;
* code/math verifier outcomes.

**Reasoning-oriented online data (maintainer decision 2026-10-16).** Prioritize trajectories that teach the student to reason and adapt during its own execution: exploration of unfamiliar tasks; reasoning from observations and feedback; corrective reasoning after failed attempts; hypothesis formation and testing; multi-step planning and action selection; interactive environments with verifiable outcomes. Keep successful **and** unsuccessful trajectories, with their feedback and provenance.

Measure real task success, generalization to unseen tasks, improvement through feedback, and action/sample efficiency — for ARC-AGI-3-like tasks, environment completion and adaptation efficiency, not whether a well-formed response was produced. Do not reward valid formatting, natural termination, short answers or confident predictions by themselves. Policy identity, rollout evidence, feedback/verifier identity and the off-policy correction requirements of this section apply unchanged.

Default action policy:

* **Act directly** for implementing rollout schemas, small local rollout tests, verifier interfaces, and toy preference data.
* **Ask user first** before generating large-scale rollouts, using paid teacher/verifier APIs, collecting human feedback, storing sensitive data, or changing the official online data policy.

Validation gate:

* rollout generation is reproducible or randomness is logged;
* student checkpoint ID is logged;
* teacher/verifier/reward model identity is logged;
* preference or correction schema is documented;
* filtering rules are logged;
* data quality checks pass;
* data can be loaded by the on-policy trainer;
* privacy, license, and safety risks are recorded;
* the online dataset can be traced back to source prompts and student checkpoints.

A rollout engine additionally qualifies on these criteria, which replace any notion of exact cross-stack token agreement:

* correct token-in/token-out transport, with no text round-trip anywhere in the path;
* exact recording of rollout token IDs, snapshotted to a hashed artifact before anything trains on them;
* rollout-policy log probabilities available per token;
* measured KL and importance-ratio distribution against the trainer policy;
* bounded off-policy rate and bounded staleness, with weight synchronization logged;
* stable corrected training demonstrated in a small pilot;
* throughput, cost, and operational reliability under the intended workload.

---

## 4.7 Stage 5 — On-policy Distillation

Goal: improve the student on its own generation distribution using preference, correction, or reinforcement-style objectives.

The following methods are initial baseline or reference candidates for this stage. They are not considered supported until they are implemented, tested, logged, and compared under a fixed budget:

* GKD: Generalized Knowledge Distillation;
* SDPO: Reinforcement Learning via Self-Distillation;
* TIP: Token Importance in On-Policy Distillation;
* rejection fine-tuning;
* teacher correction distillation;
* verifier-guided preference optimization;
* GRPO-style methods;
* other logged on-policy objectives.

Before implementing any candidate method, the agent should record why it is relevant, what baseline it will be compared against, what data it needs, what risks it introduces, and how it will be validated.

The objective must be explicitly recorded. Do not silently change preference loss, beta, reward normalization, sampling policy, rollout policy, data filtering, or data mixture. On-policy alignment or preference objectives must also report their alignment tax against the declared reasoning and agent-capability targets. A gain in refusal rate, style compliance, or aggregate reward is not sufficient if it hides a material loss in reasoning quality, correctness, or task usefulness.

Default action policy:

* **Act directly** for implementing small-scale objective tests, toy preference training, toy rollout checks, data loader checks, and reproducibility checks.
* **Ask user first** before running serious on-policy training, changing the official objective mix, using expensive GPUs/APIs, or claiming an optimization record.

Validation gate:

* on-policy training config is logged;
* objective mix is logged;
* baseline/reference method is recorded;
* rollout policy is logged;
* preference or correction dataset manifest is logged;
* checkpoint can resume;
* on-policy model improves over student recovery or gives a clearly documented tradeoff;
* tool-use format is not broken;
* refusal and uncertainty behavior is not degraded;
* RAG faithfulness does not regress severely;
* latency remains within target without using generic answer truncation or terseness as a substitute for runtime optimization;
* final evaluation is reproducible;
* result is documented before any README Optim record entry is added.

---

## 4.8 Stage 6 — Recurrent depth: shared-parameter repeated execution

**MAINTAINER DECISION 2026-11-13.** Stage 6 is the study of **recurrent
forward execution**: a block (or a span of blocks) whose parameters are shared
and executed repeatedly, one recurrent iteration after another, and the
training such a student needs. It replaces Stage 6's earlier role; deployment
validation is kept, as an engineering duty rather than a numbered stage
(below). There is no Stage 7.

Goal: find out what repeated execution of shared parameters adds to the reasoning of the model Stage 5 completes,
and at what compute and latency cost.

**MAINTAINER CLARIFICATION 2026-11-28: the starting point and the boundary.**
- **Starting point.** Stage 6 starts from the model Stage 5 completes, after recovery training (Stage 3) and Stage 5's
  on-policy / RL training.
- **Designed when it begins.** How a recurrent model is built from that model, which structure it takes, and how it
  is trained and evaluated are designed separately, when Stage 6 begins. Nothing here fixes a structure, an
  implementation or a training recipe, and no paper's method is adopted by default.
- **Not Stage 6.** Shared-parameter repeated execution used as a structural initialization of a student derived
  from the teacher before any recovery is Stage 1 research on initialization and reasoning inheritance (4.3), and the
  training that tests its recovery is Stage 3 (4.5), under Stage 3's recipe and packing (P19). Examples:
  - kept blocks executed once per teacher layer of their span, from unmerged or merged initializations;
  - the same with a hidden-state alignment loss during recovery.

  DMR1's variants 2 and 3 are such Stage 1 research; their trees moved from `stage-6` on 2026-11-28
  (`logs/index.json :: historical_paths.map`).
- **The mechanisms stay.** A recurrent model family, one KV cache per logical layer and a hidden-state term are
  reusable core (P3) whichever stage uses them.

**Status: NOT STARTED.** Stage 6 has no experiment, plan, budget, initialization record or measurement, and nothing is
pre-built for it (P2).

What a Stage-6 design must decide and record before its first run, because
nothing is inherited by default:
- its starting checkpoint, a Stage-5-complete model, and its identity;
- the recurrent structure, and how it is built from that model;
- the training data, its organisation and packing (P19);
- its objective and its teacher lineage (P17.1);
- how compute is counted: recurrent iterations multiply FLOPs per token without adding parameters, so
  parameter-matched, FLOPs-matched and latency-matched comparisons are different comparisons and are reported
  separately.

Its evaluation is the permanent registry's (P10.3), each capability apart.

References the maintainer provided (2026-11-28; queued, not yet read for this project):
* HRM-Text reading notes —
  <https://aipapernotes.alphaavatar.io/architecture/transformer/recurrent-transformer/2026/HRM-Text>
* HRM-Text paper — <https://arxiv.org/abs/2605.20613>

Default action policy: as Stage 5's -- toy implementations, unit tests and small
local runs directly; serious training, paid GPUs or a new official recipe after
the maintainer approves it.

**History.** Nothing is rewritten.
- Records written before 2026-11-13 that name "Stage 6" mean deployment validation and keep that meaning.
- Records written between 2026-11-13 and 2026-11-28 that call DMR1's recurrent variants "Stage 6" keep their
  wording; the current classification is the clarification above.

## Deployment validation (engineering duty, at any stage)

Before a checkpoint is proposed for release, or claimed to run in a target
runtime, it passes deployment validation. This was Stage 6 until 2026-11-13; its
requirements are unchanged.

Goal: confirm that the student works in the intended runtime, target precision, and deployment environment.

Validate:

* local inference;
* answer correctness, relevance, completeness, and protocol fidelity in the deployed runtime;
* preservation of the model recipe's declared reasoning and agent-capability target after alignment, quantization, and runtime integration;
* alignment tax relative to the pre-alignment or pre-deployment checkpoint, when applicable;
* quantized inference;
* time to first token, inter-token latency, end-to-end latency, throughput, and response-length distribution as separate measurements;
* memory footprint;
* target device behavior;
* compatibility with RAG/tool/persona/memory assumptions;
* failure behavior under uncertainty;
* checkpoint loading from external artifact storage;
* model card and license constraints.

Do not define realtime readiness from answer length alone. Response length is part of the workload, while realtime performance is determined by the combined model architecture and size, inference engine and kernels, precision and quantization, decoding and streaming strategy, memory system, and target hardware. Deployment validation must not report a latency win obtained by degrading answer quality.

Default action policy:

* **Act directly** for local inference tests, toy export tests, small quantization checks, and model card draft updates.
* **Ask user first** before uploading checkpoints, publishing model cards, changing release notes, declaring a release, or marking an optimization record as official.

Gate to release:

* deployment validation passes;
* model card is complete;
* checkpoint is uploaded outside GitHub;
* artifact manifest includes URL or ID, revision, size, hash, license, and creation command;
* README Optim record entry is backed by a reproducible record;
* release lineage is documented;
* user or maintainer approves the release.
