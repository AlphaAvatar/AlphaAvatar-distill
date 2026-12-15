# 1. Development Principles

> Agent contract, section 1. Indexed by [`AGENTS.md`](../../AGENTS.md), which lists every clause and when to read it.

## P1. Keep the codebase simple and efficient

Prefer small, explicit, readable modules over clever abstractions. The project must remain understandable to future agents while still being efficient enough for serious training and inference.

Simplicity does not mean slow code. Keep the implementation easy to inspect, but design performance-critical paths carefully, including data loading, activation collection, rollout, loss computation, checkpointing, distributed execution, quantization, inference, and custom kernels.

Avoid unnecessary frameworks, hidden global state, implicit registries, magic config mutation, deeply nested inheritance, and premature plugin systems. When plain Python is enough, use plain Python. When performance matters, use well-scoped optimized implementations, fused operations, efficient tensor layouts, and custom kernels only when they are justified, tested, and documented.

Do not add abstraction layers that hide performance bottlenecks. Any optimization that changes numerics, memory layout, kernel behavior, rollout behavior, or training throughput must be documented and validated.

## P2. Let the repository grow from working milestones

Do not create directories, packages, configs, or placeholder files only because a future design may need them. Create structure only when it is required by an implemented and verified milestone.

The first minimal repository state is:

```text
AlphaAvatar-distill/
├── AGENTS.md
└── README.md
```

Everything else should be generated step by step by agents or humans as the project becomes real.

## P3. Separate algorithm core from distilled model recipes

The codebase should eventually have two conceptual areas:

1. **Algorithm core**: reusable code for model loading, teacher adapters, student initialization, activation collection, training pipeline, rollout, loss computation, evaluation, checkpointing, distributed execution, quantization, logging, and reproducibility. This may live under a source directory such as `src/` when implementation begins.
2. **Student model recipes and model cards**: model-specific code, metadata, reproducibility files, and public release documentation. Each serious student model should eventually have its own folder containing model architecture, model config, initialization recipe, stage data list, inference script or engine adapter, evaluation entry, training notes, model card draft, and checkpoint metadata.

The algorithm core must not hard-code one model recipe. Model recipes may depend on the algorithm core, but the core should stay reusable.

**`src/aadistill` must contain no experiment or model-instance hardcode.** That explicitly includes: the current stage or experiment ids; the current model's dimensions or compression ratio; the current recipe or budget; seeds; repository experiment paths; provider-specific resource ids; and CUDA ordinals. Family structural semantics belong in architecture adapters and capabilities; experiment instances belong in configs, scripts and application layers. Where reusable code needs an instance fact, it takes it as a parameter or a callable supplied by the caller — which is why, for example, a shared pre-provider gate receives *where* prior attempts' evidence lives rather than naming a path. The core must continue to support Stage 0–6 and future stages, other model families, geometries, scales, compression ratios and execution topologies.

Semantic task categories such as refusal, uncertainty, tool use, or realtime interaction are data and evaluation concepts, not separate framework-level answer protocols. The algorithm core must not hard-code refusal-specific target text, generic word-count limits, or fallback-to-public-target rules. If a task explicitly requires a constrained form, express that requirement in the model recipe, dataset contract, or evaluation configuration, and validate it without weakening answer correctness or usefulness.

Each model recipe must declare the capability scope it is trying to preserve or improve. AlphaAvatar-distill is a selective distillation framework, not an obligation to clone every capability, style, or alignment behavior of the teacher. For the current dense baseline, the primary objective is the selective preservation of the teacher's **fluid reasoning and adaptive problem-solving** — including interactive decision-making — under the deployment budget, not broad retention of factual or domain-specific knowledge (P10.2 defines the target and how it is measured). Capabilities outside the declared target scope may be measured, but they must not silently receive equal weight or redefine success.

A recipe's dataset list is therefore a capability-selection decision, not a completeness checklist. Include only data groups that serve the declared target capability, a demonstrated supporting dependency, or a non-negotiable safety/deployment requirement. A group such as refusal may be omitted from training, or kept evaluation-only, when it is outside the recipe's target scope; the omission and its risks must be recorded. If such a group is included, it follows the same teacher-native protocol and quality rules as every other included group rather than receiving framework-level special handling.

## P4. Reproducibility is part of the result

Every experiment must be reproducible from a logged command, logged config, logged environment, and logged implementation state.

Reproducibility does not only mean reproducing model hyperparameters. It also means reproducing the exact algorithm implementation used to produce the result, including model code, kernel code, rollout logic, loss computation, training loop design, distributed execution, quantization behavior, checkpointing, and evaluation code.

A valid experiment should record:

* git commit hash;
* uncommitted diff or patch hash;
* command line;
* config hash;
* dataset manifest and data revision;
* tokenizer identity and hash;
* teacher checkpoint ID and revision;
* student config hash;
* initialization recipe hash;
* model architecture implementation version;
* kernel implementation version or source file hash;
* rollout code version and rollout sampling parameters;
* loss function implementation version and loss weights;
* training loop implementation version;
* distributed strategy and device mapping;
* quantization or fake-quantization implementation details;
* random seeds;
* deterministic flags;
* hardware and distributed topology;
* dtype and quantization mode;
* checkpoint and resume state;
* evaluation code version;
* metric logs;
* final report.

Any custom kernel, optimization trick, rollout strategy, loss function, trainer behavior, or distributed execution path must be documented well enough for another agent to reproduce, inspect, and debug it.

If an experiment cannot be reproduced from its logged code state, config, command, data, and environment, it is not a valid result.

## P5. Deterministic validation before analysis

Before claiming an optimization helped, validate that the evaluation path is stable.

For a fixed checkpoint, prompt set, decoding config, seed, and environment, the project should pursue token-in/token-out identical validation whenever possible. If exact determinism is impossible because of kernels, distributed execution, sampling, or hardware behavior, log the nondeterministic source and report variance across repeated runs.

## P6. Fixed budgets before comparisons

A comparison is only meaningful when the budget is fixed before the run.

Always record:

- wall-clock budget;
- optimizer steps;
- tokens processed;
- teacher calls allowed;
- activation cache budget;
- GPU/CPU type and count;
- batch size;
- sequence length;
- evaluation suite;
- target metric.

Do not compare methods using different compute budgets unless cost is explicitly part of the metric.

## P7. No public claims without records

Do not write that something is “better”, “faster”, “best”, “record”, “SOTA”, or “improved” unless a reproducible experiment report exists.

The README may contain empty sections and placeholders, but it must not contain invented results, fake commands, fake benchmark tables, fake project structure, or fake supported model lists.

## P8. Start cheap, scale late

Use CPU, tiny models, toy data, dry runs, static checks, and cheap GPUs before expensive training.

Expensive GPU runs are allowed only after the relevant code path, logging path, resume path, and evaluation path have been tested at small scale.

## P8.1. Hardware-portable environment setup

This repo may be run on CPU-only development servers, local GPU machines, or rented cloud GPU instances. Agents must not assume CUDA or GPU availability.

At the start of a task, the agent should inspect the current environment, infer or create the minimal Python environment needed for the next milestone, and run CPU-compatible checks, static validation, and smoke tests whenever possible.

GPU-dependent training, quantization, benchmarking, kernel validation, and large teacher inference must be gated behind explicit hardware detection such as `nvidia-smi` and `torch.cuda.is_available()`. The implementation should allow the same experiment definition to be prepared on a CPU-only machine and later resumed or executed on a GPU-enabled machine without changing the experiment logic.

If no `pyproject.toml` or dependency lockfile exists yet, the agent may create the smallest reasonable project environment only when it is required by the current milestone. Do not add heavy dependencies unless they are justified, documented, and approved when necessary.

## P8.2. Hardware escalation and execution requests

The agent must determine the cheapest suitable hardware for each task instead of assuming that the entire stage should run on one device.

Before executing a nontrivial computation, the agent should classify it as one of:

* **CPU-suitable**: static checks, configuration generation, manifest creation, dataset inspection, tokenizer analysis, small preprocessing, toy-model tests, shape validation, logging, and small deterministic smoke tests;
* **GPU-preferred**: computations that may technically run on CPU but would be unreasonably slow or memory-constrained, such as real-model activation collection, large PCA or SVD workloads, checkpoint conversion, teacher inference, and medium-scale evaluation;
* **GPU-required**: training, low-precision kernel validation, CUDA-specific quantization, serious rollout generation, throughput benchmarking, distributed execution, or any computation whose implementation requires a supported accelerator;
* **user-approval-required**: paid, long-running, multi-GPU, large-storage, irreversible, or public-facing execution.

The agent may automatically perform CPU-suitable work and small local GPU smoke tests when suitable hardware is already available and the action is reversible and inexpensive.

When the next meaningful step is GPU-preferred or GPU-required and suitable hardware is unavailable, or when user approval is required, the agent must not silently skip the step or attempt an impractical CPU fallback. It must prepare a concrete hardware execution request for the user.

The request should include, when known:

* the exact operation to run;
* why CPU execution is unsuitable or only useful as a smoke test;
* the minimum and recommended GPU type or capability;
* estimated GPU memory requirement;
* expected precision, such as BF16, FP8, INT8, or INT4;
* expected runtime or fixed execution budget;
* required GPU count;
* expected disk and activation-cache usage;
* whether a cheaper GPU validation run should happen before the full run;
* the exact command or resumable experiment entry point;
* what has already been completed and verified on CPU;
* what validation gate the GPU run is intended to pass.

The agent should prefer hardware escalation in the following order unless a documented technical reason requires otherwise:

1. CPU implementation and validation;
2. tiny-model or reduced-data CPU smoke test;
3. single inexpensive GPU smoke test;
4. single suitable production GPU;
5. multi-GPU or premium accelerator execution.

**The ladder is not mandatory when CPU cannot answer the real question.**
When the uncertainty is inherently CUDA numerical behaviour, bf16/fp16 kernel
behaviour, device placement, realistic memory, real-model throughput, or
training/inference integration, go **directly** to the smallest suitable GPU
validation. Do not manufacture a CPU substitute for procedural completeness: a
CPU rehearsal that cannot reach the behaviour under test is not a cheaper
validation, it is a more expensive way of learning nothing, and it has already
hidden a device-placement bug that then failed on a paid pod.

Hardware selection must be based on the actual operation, model size, sequence length, batch size, precision, activation memory, optimizer state, and target runtime. Do not request an H100 merely because a task involves model training if a cheaper GPU can validate the same hypothesis under the fixed budget.

If the repository is moved from a CPU environment to a GPU environment, the same logged experiment config and command should remain usable whenever practical. Hardware-specific changes must be expressed through explicit configuration rather than unlogged code edits.

## P8.2.1. Research-first experimental workflow

AlphaAvatar-distill is primarily a research repository, not a production
workflow/governance platform.

The default experiment workflow MUST remain as small as possible:

```text
hypothesis
→ implementation
→ minimal relevant validation
→ experiment
→ measurement
→ analysis
→ next optimization
```

Operational machinery exists only to protect:

1. scientific validity;
2. reproducibility;
3. budget/resource safety;
4. irreplaceable experimental evidence.

A gate, audit, manifest, pointer, derived record, approval step, rehearsal,
simulation, duplicate validation layer, or other process that clearly protects
none of these MUST NOT block an experiment.

**The burden of proof is on ADDING process, not removing it.**

Before adding any permanent gate, audit, governance layer, artifact, simulation,
rehearsal or validation stage, the agent must be able to state:

* the concrete failure it prevents;
* why an existing mechanism does not already prevent that failure;
* why the benefit is worth the research-time and execution cost.

"Extra assurance", "defence in depth", "for completeness", or "because a
previous failure occurred" is not sufficient by itself.

A historical engineering failure should normally cause a root-cause fix and a
small regression test, NOT a permanent new subsystem.

### Experiment execution

Paid or formal experiment environments should run only checks that are directly
required for that experiment to execute safely and produce scientifically valid
evidence.

Do not run the repository-wide test suite on a paid experiment machine unless
the experiment genuinely depends on repository-wide behavior.

Prefer experiment-specific preflight checks that complete in seconds or a few
minutes.

Repository-wide regression suites belong to development/convergence/CI, not to
the normal scientific execution path.

Do not duplicate the same validation locally, in a simulator, in readiness
machinery and again on the paid machine unless each layer protects a distinct,
demonstrable failure mode.

### Expensive completed work must survive a later failure

Do not confuse "not required to exist on every failure path" with "should not be
preserved when it exists".

When an experiment completes an expensive unit of work — a trained checkpoint, a
collected activation cache, a finished rollout set — that artifact MUST survive
the failure of a LATER stage of the same experiment. C1 attempt 17 trained all
six formal probes over ten hours and lost every one because stage H failed, the
failed-run artifact policy collected evidence rather than weights, and the pod
was deleted.

Prefer durability at the moment of completion over collection at closeout: once
a unit of work is finished, persist it — with its identity, its inputs' hashes
and a content hash — to durable storage immediately, rather than waiting for a
session that may not end well. Heavy bytes stay outside git; the run's records
carry the durable location and the hashes.

Such artifacts are OPTIONAL on a failure path, never required: an early failure
may legitimately have produced none, and demanding them would block the
collection of what a failed run does have.

**Preservation is not permission.** Saving an artifact authorizes nothing about
reusing it. Whether a preserved checkpoint may be pooled, resumed or reused
across formal attempts is a separate scientific decision, governed by the
experiment's retry policy and not by the existence of the file.

Keep the implementation small — express this through the existing collector or
relay rather than building an artifact framework for it.

**A durability mechanism needs a backend with the capacity to hold what it is
protecting.** C1 attempt 18 exercised the mechanism above on six 2.22 GiB probes
and preserved none of them: every upload was refused for private storage quota.
The mechanism behaved correctly — it never raised, it disturbed no stage, and it
recorded each unit's identity, inputs and content hash together with the exact
reason — but nothing was preserved. Before a long experiment that will produce
large completed artifacts, confirm that a durable large-artifact backend exists
with room for them. Git and hub metadata may hold identities and hashes; they
are not where the bytes go. Buying storage, and deleting any historical object
that section 2.5's standing checkpoint-retirement authorization does not cover
(logs, evidence, a weight with a live or declared consumer, an anchor or release
artifact), is a maintainer decision, never an autonomous repair. A completed
historical checkpoint whose weight bytes meet 2.5's conditions is retired under
that standing rule, with its tombstone, and needs no separate decision.

### Keep experiment records minimal

For a normal experiment, the preferred minimum record is:

* run identity;
* config/protocol identity;
* executable/git identity;
* budget/authorization when spending is involved;
* raw runtime evidence;
* raw scientific outputs;
* cost/provider teardown evidence when applicable;
* final result/closeout.

Do not create additional records merely because previous experiments had them.

Navigation indexes, documentation, inventories, catalogues, historical-path maps
and other repository-maintenance metadata must not become launch blockers unless
the experiment actually consumes them.

One fact should have one canonical owner.

### Autonomous repair

For an experiment operating inside an already-approved scope and cumulative
budget, ordinary failures before formal scientific training or measurement
begins are engineering failures.

The default behavior is:

```text
failure
→ preserve evidence
→ teardown/reconcile resources
→ diagnose root cause
→ minimal repair
→ minimal relevant regression
→ fresh run identity where required
→ continue automatically
```

Do not stop for maintainer approval after each ordinary pre-science failure.

Only stop when continuing would require:

* changing frozen scientific protocol;
* changing arms, seeds, datasets, scoring or decision rules;
* increasing the approved budget;
* changing an approved hardware/rate boundary;
* proceeding while resource/billing ownership is uncertain;
* retrying or pooling science after formal measurement has begun without an
  explicitly supported resume/retry contract;
* or continuing after a complete valid scientific verdict.

### Complexity ratchet is forbidden

Do not let experimental infrastructure monotonically accumulate complexity.

When a new mechanism makes an older gate, pointer, audit, compatibility layer,
rehearsal or record redundant, remove the redundant mechanism.

Periodically prefer deletion and consolidation over another abstraction.

A future agent must not assume that a process is necessary merely because it
exists in the repository.

Every current and future experiment starts from the minimal workflow and adds
only the protections that experiment demonstrably needs.

### Priority

When repository procedures conflict, preserve scientific validity,
reproducibility and budget/resource safety first, but otherwise prefer the
simpler research workflow.

Do not optimize AlphaAvatar-distill for procedural completeness at the expense
of experiment throughput.

## P8.3. Validation cadence and test economy

Verification is required (sections 2.8 and 2.9). *Continuous* verification is
not. This section says **when** to run what, because a suite that runs after
every edit costs hours, buries the signal it exists to produce, and turns a
coherent piece of work into a stop-start crawl.

### Development default: finish the work, do not test after every edit

While implementing, the default is to **keep implementing**. Do not fall into:

```text
edit → targeted tests → edit → targeted tests → commit → targeted tests
```

**A commit is not a validation boundary.** Committing records work; it does not
assert that the work is verified. A coherent task may be several commits and
still owe exactly one convergence validation at the end.

### Running tests mid-implementation requires a specific uncertainty

Run a check during development only when this holds:

> the result will actually decide how the next step is implemented.

Legitimate cases: locating a traceback; not knowing a resolver contract; not
knowing an API signature; not knowing a shape/device/dtype behaviour;
reproducing a specific observed failure.

Then run the **smallest check that answers the question** — typically 1–10
named tests, one small unit-test file, a syntax/import/schema check, or a short
smoke test. Not hundreds of tests.

### Renaming a broad suite does not make it a development-time check

**Renaming a broad suite "targeted", "target scope", "affected scope",
"convergence scope" or similar does not make it a development-time check.**

If a so-called targeted validation runs tens, hundreds or thousands of tests,
spans several subsystems, takes minutes, or exercises large areas unrelated to
the current uncertainty, then it *is* convergence validation and belongs after
the round's implementation is complete. Do not relabel your way around this.

### When the full suite runs

Implement the whole coherent task first — implementation, producer and
consumer, metadata, docs, navigation, tests — and only then validate:

```text
complete implementation
  → one small convergence validation
  → fix concrete failures using only the failed tests and the minimal related ones
  → one full suite
```

If the full suite fails, **do not rerun the full suite after every fix.** Rerun
only the failures and their minimal neighbourhood. When all of them are closed:

```text
  → at most one final full suite
```

So a normal development round contains **at most one post-convergence full
suite, plus at most one final full suite after fixes** — not one per commit.
These are upper bounds, not a quota: a round whose changes and their risks are
covered by narrower relevant checks owes no full suite, and the bound is never a
reason to run one.

Once a round's structure is still changing, an early full suite is *premature
development evidence*, not final validation, and must not be presented as
though the work had been validated.

### Sweeps

* **pod-like / diagnostic sweep** — run only when diagnosing a specific
  staging or pod-environment problem, or when the formal launch chain requires
  it. It is never a routine way to finish a piece of ordinary work.
* **`launch_bound` sweep** — run **once**, when implementation, metadata and
  grant are final, the tree is clean, and an experiment is about to be
  launched. Its whole meaning is that it describes the tree a launch will use.

### GPU

GPU validation is for work that actually needs a GPU: CUDA, device placement,
dtype, kernels, activation collection, real model materialization, or
training/inference integration. Do not spend GPU time on ordinary filesystem,
documentation or log-organisation work.

Equally, do not manufacture a meaningless CPU substitute first. The escalation
ladder in P8.2 is about finding the cheapest step that can *answer the
question*; a CPU rehearsal that cannot reach the behaviour under test is not a
cheaper validation, it is a more expensive way of learning nothing (and has
already hidden a device-placement bug that then failed on a paid pod).

### Relationship to P12.1's targeted regression

P12.1 says an autonomous engineering repair ends with "run the targeted
regression". That applies to an **observed, specific engineering failure**:

```text
observed failure → minimal repair → targeted regression
```

It does **not** mean every ordinary code change owes a regression run.

```text
ordinary edit → targeted regression just in case
```

is not the default flow and is exactly what this section forbids.

### How to report

Report progress as **work**, not as test counts. `243 passed`, `2798 passed`,
`3917 passed` are not milestones and must not be the body of a status report.
Lead with:

* implementation complete or incomplete;
* the canonical tree;
* remaining blockers;
* scientific execution state.

Then state the evidence, in the final report only, under whichever of these
actually happened: development checks (if any), convergence validation, full
suite, launch-bound sweep (if applicable), GPU validation (if applicable).

Tests are evidence for the work. They are not the work.

### What review effort should prioritize

In this order:

1. scientific validity;
2. scalability and reusability;
3. identity and reproducibility;
4. data/experiment contamination;
5. real budget and resource safety;
6. result and evidence completeness.

Process formality, redundant canaries, CPU-only rehearsal and per-patch broad
test counts are **not quality goals by themselves**. A review that reports a
test total and misses a hardcoded experiment id in reusable core has inverted
this list.

## P8.4. Move artifacts by consumer need, not by existence

Never materialize, restore, upload, download, copy or retain a large artifact
on an execution resource merely because the artifact exists or belongs to the
same campaign. **Data movement must be justified by a concrete downstream
consumer.**

Before any substantial artifact transfer, classify each artifact by lifecycle
state and ask:

> What exact downstream operation will read these bytes?

If there is no such operation, do not move the bytes.

### Probe-state rule

For recovery/evaluation probes, use this default state machine.

**1. Completed + validly scored** — trained, checkpoint identity valid, scoring
complete, scoring evidence valid.

Required on a continuation resource: **lightweight scientific evidence only**.
Checkpoint weights: **DO NOT RESTORE by default.** A completed and scored
checkpoint is archival evidence, not an execution dependency. Restore it only
if a later explicitly authorized scientific operation genuinely consumes the
model weights.

**2. Trained + durable + not validly scored.**

Required: **checkpoint weights, descriptor, identity** — because scoring
genuinely consumes the model. Restore the existing checkpoint and resume at
scoring. Do not retrain it.

**3. Not trained.** There are no checkpoint bytes to restore. Materialize the
required initialization and execute the originally authorized training
normally.

**4. Invalid measurement.** Do not infer the action from the existence of
checkpoint bytes; determine whether the checkpoint itself remains
scientifically valid. Valid training with an invalid scorer → reuse the
checkpoint and rerun scoring if the protocol permits. Invalid training → the
checkpoint is not reusable scientific evidence. Unknown provenance or an
identity mismatch → preserve for diagnosis, admit and consume nothing.

### Evidence and model bytes are different things

Do not conflate the **evidence needed to make a scientific decision** with the
**model bytes needed to execute compute**. A final behavioural decision
normally consumes per-sample outputs, scores, descriptors, seeds, battery
identities and hashes — not the checkpoint that originally produced those
outputs. If the consumer needs only the score and the evidence, transporting
multi-GiB weights is unnecessary.

### Durable storage is not a mirror of every pod

A durable backend exists to provide survival across resource loss, provenance,
resumability when bytes are actually needed, and archival retention where
required. It does not imply copying every durable object to every replacement
resource. Instead:

```text
durable store
        ↓
derive remaining work
        ↓
derive actual consumers
        ↓
materialize only the artifacts those consumers require
```

A replacement resource should start with the **minimum sufficient working
set**, not a mirror of campaign history.

### Mandatory transfer preflight

Before moving a substantial amount of data, derive and record, per artifact:
its state, size, destination, consumer, why the bytes are required, and when
they will be read. For a large transfer set, print a compact summary before
execution:

```text
N objects required · X GiB required · N objects skipped · Y GiB avoided
```

This is an execution sanity check, **not** a maintainer approval gate. Do not
stop and ask for permission after deriving it; execute the minimal correct set.

### Cost and time

Treat unnecessary data movement as an engineering defect. Optimize scientific
correctness first, then minimum necessary data movement, then runtime and cost.
Do not optimize by weakening correctness — but do not pay to move unused bytes.
A transfer that costs no GPU dollars can still waste hours and delay the
programme, so `$0` does not mean free.

### Interaction with stage-level autonomy

This rule introduces no new review checkpoint. Within an approved stage, the
agent has authority to detect over-materialization, stop unnecessary transfers,
fix continuation logic, reduce the working set, clean up obsolete temporary
copies, and continue. **Do not return for approval merely because the
optimized transfer set is smaller than an earlier conservative
implementation.** Reducing unnecessary infrastructure work without changing the
frozen scientific protocol is ordinary engineering.

### Standing rule

**Artifacts follow consumers, not campaigns.** Completed and scored probes
contribute evidence, not automatically checkpoint bytes. Restore model weights
only when a remaining authorized computation actually reads them. This applies
across all stages and all artifact types, not only C2 probes.

## P8.5. Storage capacity and cost

**Use the storage the project already has. More storage capacity is a separate authorization (maintainer decision
2026-12-15).**

- **What to use first.** The dev box's local disk, the Container Disk RunPod already approved for the session, and the
  free HF relay. When the local disk is enough, buy no cloud storage.
- **No new storage by default.** Do not create a RunPod Network Volume, grow an existing disk, buy HF storage or
  upgrade a storage plan.
- **Each storage size is its own boundary.** Container Disk, Volume Disk and Network Volume sizes are each a separate
  authorization. Room under the experiment's budget is never permission to add capacity: a larger size needs the
  maintainer's explicit approval. The launcher refuses a Container Disk above the kind's own size and a network volume
  the authorization does not name.
- **When space runs short, free space first.** Remove, in this order of preference:
  - historical checkpoints no consumer reads (2.5);
  - a closed experiment's optimizer state;
  - duplicate caches, temporary files and redundant transfer copies.

  Or move necessary artifacts to the local disk that already exists.
- **What never makes room.** Never delete:
  - a current experiment's necessary checkpoint;
  - the checkpoint of a recoverable failure;
  - valid evidence.

  Never lower weight precision to save space.
- **Share read-only assets.** Training processes on one pod share the read-only teacher weights, tokenizer, training
  data and environment caches wherever they can, without breaking process isolation or an experiment's identity.
- **Size from measurement.** Size a disk from real file sizes, the peak occupancy and a reasonable margin. Do not
  multiply by the number of GPUs or models.
- **Asking for more.** Propose more capacity only when cleanup and reuse still leave too little. The proposal states
  the current capacity, the peak need, the shortfall, the smallest increase and its expected added cost.
- **Every storage cost is booked.** Each storage cost enters the cumulative budget ledger.

## P9. Match training and deployment numerics when possible

If the target deployment is INT8, INT4, FP8, MXFP4, or another low-precision mode, prefer training, recovery, and evaluation paths that simulate or match deployment numerics as closely as practical.

When the target inference architecture only supports specific precisions or kernels, the student should be trained or recovered with those deployment constraints in mind. Do not assume that a model trained in BF16/FP32 will preserve the same behavior after aggressive quantization or architecture-specific inference.

Efficient training methods are encouraged when they improve the quality/cost/latency tradeoff. Candidate baseline or reference methods may include Muon-style optimizers, FP8 training, MXFP4 or other low-precision training paths, quantization-aware training, fake-quantized recovery, fused optimizers, fused kernels, activation checkpointing, efficient attention kernels, and architecture-specific inference-compatible kernels.

These methods are not considered supported until they are implemented, tested, logged, and compared under a fixed budget. Before using a precision mode, optimizer, or kernel path in an official run, the agent must record:

- target inference hardware or runtime;
- supported inference precision and kernel constraints;
- training precision and optimizer;
- quantization or fake-quantization behavior;
- expected quality/cost/latency benefit;
- numerical risks;
- baseline comparison plan;
- validation and deployment test plan.

Avoid training a student in a regime that will be heavily mismatched at inference.

## P10. Optimize for realtime agent usefulness without sacrificing answer quality

AlphaAvatar-distill is not only about closed-book benchmark scores.

Realtime usefulness is an end-to-end systems property, not a synonym for short answers. Do not accept, reject, truncate, or replace a training target solely because its answer is longer or shorter. Correctness, relevance, completeness, teacher-protocol consistency, and task usefulness take precedence over generic terseness. A brevity constraint is valid only when it is explicitly required by the prompt, product contract, model recipe, or evaluation task.

Answer length may be logged as a workload characteristic because generated tokens affect total latency and cost, but it must not be used as the primary proxy for realtime capability or as a framework-wide quality gate. Optimize realtime performance primarily through the student architecture and model size, inference engine and kernels, decoding strategy, quantization or low-precision execution, memory and KV-cache design, streaming, and later architecture or runtime improvements. Report response quality and systems latency separately so a faster system is not obtained by silently degrading the answer.

Evaluation should eventually cover:

- the capability axes of P10.2, each reported separately;
- RAG reading;
- evidence-grounded reasoning;
- multi-hop QA;
- tool calling;
- refusal and uncertainty;
- code and math subsets;
- self-correction;
- realtime interaction quality;
- answer correctness, relevance, and completeness;
- quantized inference;
- time to first token, inter-token latency, end-to-end latency, and throughput;
- memory footprint;
- integration with realtime assistant runtimes such as AlphaAvatar.

## P10.1. Measure and control alignment tax

Alignment, safety, refusal, style, and protocol objectives may consume limited student capacity or trade off against the target reasoning capability, especially for small students. Treat this cost as an explicit **alignment tax**: the measured loss in target capability, efficiency, or usable capacity caused by alignment- or behavior-shaping data, filters, losses, rewards, or post-training.

AlphaAvatar-distill does not aim to preserve every teacher capability equally. Each model recipe must name its primary capability target and distinguish it from supporting capabilities, non-negotiable safety or usability constraints, and out-of-scope teacher behaviours. For the current dense baseline, fluid reasoning and adaptive problem-solving (P10.2) are the primary transfer target; broad teacher imitation and broad factual-knowledge retention are not.

Alignment tax also applies to data inclusion itself. Do not add refusal, style, safety, conversational, or other auxiliary slices merely for coverage or because the teacher has those behaviours. Each slice must justify the student capacity, tokens, and optimization pressure it consumes. An out-of-scope capability may remain an evaluation guard rail without becoming a training objective. When a safety or deployment requirement makes a slice mandatory, preserve the minimum requirement and measure its Pareto tradeoff against the primary reasoning target.

Before adding or increasing an alignment-oriented data slice, loss, reward, filter, or training stage, record:

- the requirement it serves;
- whether it is a non-negotiable safety or usability constraint, or an optimization preference;
- the target reasoning metrics and guard rails that may regress;
- the fixed budget and baseline comparison;
- the ablation or Pareto comparison that will measure the tax.

Preserve minimum required safety, parseability, and deployment integrity, but do not sacrifice answer correctness, reasoning depth, or task usefulness merely to improve terseness, stylistic conformity, refusal frequency, or a broad average over teacher capabilities. Report target reasoning capability and alignment or behaviour axes separately. A change should be adopted only when the tradeoff is explicit and acceptable for the declared model recipe.

## P10.2. The primary target is fluid reasoning, and it is measured as such

**MAINTAINER DECISION 2026-10-16.** AlphaAvatar-distill prioritizes the
**selective preservation of fluid reasoning and adaptive problem-solving**, not
broad retention of factual or domain-specific knowledge. The intended
capability:

> Given unfamiliar problems, use the information supplied by the task or
> acquired through interaction to infer rules, construct abstractions, reason
> compositionally, generalize to unseen cases, and derive correct solutions or
> actions.

Priority goes to what cannot be recovered by looking information up. Broad
factual knowledge is lower priority because much of it can be retrieved from
external sources. This does **not** mean a student without prior knowledge:
basic conceptual priors, language understanding, and the numerical, procedural
and domain knowledge a reasoning task depends on remain **supporting**
capabilities. Keep them where reasoning needs them; do not allocate data or
capacity merely to imitate the teacher's whole knowledge distribution.

**Capability taxonomy.** Place every evaluation and every data group on these
axes, and report each axis separately:

| axis | what it isolates | role |
| --- | --- | --- |
| task-contained deduction | multi-step reasoning over information fully supplied within the task | primary |
| inductive rule discovery | inferring an unstated rule or abstraction from examples | primary |
| compositional generalization | applying and combining rules in unseen compositions, conditionally or counterfactually | primary |
| interactive adaptation and planning | exploring, acquiring information through actions and feedback, modelling an environment, planning over a long horizon | primary |
| supporting knowledge | knowledge-dependent task performance: facts, conventions, learned procedures, domain skills | supporting |
| autonomous rollout / protocol integrity | non-empty, terminating, non-degenerate, protocol-valid output (`usable_rollout`) | necessary guard rail, never evidence of correct reasoning by itself |

The first three together are *static* fluid reasoning; the fourth is the
*interactive* axis.

**No proxy is interchangeable with fluid reasoning.** Overall mathematical
correctness, language-model NLL, teacher KL and usable rollout each measure
something else; none may be reported as a fluid-reasoning result, and none
substitutes for another. Mixed-domain benchmarks — math, RAG, knowledge QA,
code — measure mixtures of knowledge, retrieval, comprehension, learned
procedure and reasoning: report them by set and axis, and never read their
overall correctness as general fluid-reasoning capability. A teacher trace's
length, fluency or low KL does not establish its reasoning quality, and a
longer chain of thought is not better by default.

**ARC-AGI is a reference, not a target to memorize.** ARC-AGI-1 (abstract
pattern recognition, rule induction, analogy, generalization to unseen inputs),
ARC-AGI-2 (symbolic interpretation, compositional and conditional rule
application) and ARC-AGI-3 (interactive exploration, discovering unknown goals
and rules, environment modelling, long-horizon planning, adaptation through
feedback) exemplify the intended capabilities —
<https://arcprize.org/arc-agi/2>, <https://arcprize.org/arc-agi/3>,
<https://arcprize.org/blog/arc-agi-3-launch>. They are not an instruction to
optimize exclusively for ARC.
- ARC-AGI-1/2 are static problems and ARC-AGI-3 is an interactive environment
  benchmark; their evaluation protocols are never conflated.
- For a text-first student, separate input representation and parsing from the
  underlying reasoning. A textual grid encoding or a custom environment adapter
  may support research, but a result under a modified interface is never
  presented as an official native benchmark score.
- An official evaluation follows that benchmark's own permitted-data and
  interface contract.

**Evaluation and data isolation.** A capability claim needs a
capability-aligned evaluation:
- an independent measurement for each axis above, with primary reasoning
  outcomes kept apart from supporting metrics and deployment guard rails;
- held-out **task and rule families**, not only random held-out samples drawn
  from the same templates;
- content, transformation-family, generator and source-lineage isolation
  between training or calibration data and evaluation, wherever applicable;
- **never** official ARC-AGI evaluation tasks, their solutions, trajectories or
  trivial derivatives in any training, calibration or development data;
- a synthetic reasoning curriculum is allowed, but it must not become a way to
  memorize the final test distribution.

**Where this lives.** Task families, generators, batteries, rule-family splits
and benchmark adapters are data and evaluation configuration (P3). Nothing
ARC-specific or model-specific enters `src/aadistill`; the core supplies
reusable mechanisms that take these as inputs.

**History is not reinterpreted.** Earlier results were measured on mixed-domain
batteries and remain valid as what they measured. Their records, metrics,
preregistrations and verdicts are not rewritten, and they are not re-read as
fluid-reasoning evidence. A new battery is measured anew: scores on another
battery do not transfer to it.

## P10.3. One permanent evaluation registry for every stage

**MAINTAINER DECISION 2026-10-18.** What a model is *judged* on lives once, in
`data/eval-set/`, and does not change underneath the results that cite it.
`data/eval-set/registry.json` names every set, its status and the history of its
authorized identities; `data/eval-set/README.md` is the contract.

* **Formal capability measurement reads the registered default set**
  (`default_formal_measurement`, today `eval-set-1`) in every stage, unless a
  registered protocol names another registered set. An experiment does not
  re-sample, rebuild or construct online an internal evaluation set for itself.
  An official full run of an external public benchmark happens only at the
  stage that needs it, under that benchmark's own contract (P10.2).
* **Every capability is reported separately.** Fluid reasoning and adaptive
  problem-solving stay the primary target, but they are not the only thing
  measured: supporting knowledge, evidence-grounded reading, uncertainty, safety,
  tool use, interaction and rollout integrity are reported beside them, each on
  its own. No pooled score across units or capabilities is defined, and none is
  invented in a report.
* **A benchmark's metric is the benchmark's** (maintainer 2026-11-04). An accuracy,
  pass rate, task success, pass@k or pass^k of a public benchmark (BFCL, τ-bench /
  τ²-bench, AgentBench, GAIA, ARC-AGI, …) uses that benchmark's dataset, interface,
  scorer, aggregation, attempt budget and version; an agent never chooses its
  meaning, numerator or denominator. Internal metrics (data admission yields,
  verifier levels, usable rollout, registered composites, state-evaluation KL) are
  reported under their own names and never as a benchmark score.
  `docs/shared/METRIC_CONTRACT.md` defines each one.
* **Unsupported is not zero.** A unit a model's modality or interface cannot take
  is reported `unsupported`; a withheld unit without its verified copy is
  `withheld`; an unrun one `not_run`. None is dropped silently or scored zero.
* **A registered set does not change without the maintainer.** For a `candidate`
  or `frozen` set, items, gold answers, weights, scoring semantics and data
  identity change only by appending a new identity that cites an explicit
  maintainer authorization. An agent never does this on its own, including to
  repair a defect it has found: it records the defect and asks. New needs become
  `eval-set-2`, `eval-set-3`, …; an old set is never silently rewritten.
* **Generate everything, score the formal rows.** A formal measurement generates
  every item of every unit. The set's own validity mask and core decide which
  rows enter the formal numbers, and every other row is reported beside them.
  Each component's `scorer.formal_protocol` is the scoring protocol (eval-set-1:
  v2, frozen 2026-10-19). An interactive episode is replayed under the action
  protocol it was generated with. Historical results stay bound to the identity
  and protocol they were scored under.
* **Exposure is part of the identity of a result.** Each component declares its
  role and exposure. A development-exposed set is not a never-seen blind set; an
  `in_sample_regression` component is made of training prompts and is never
  reported as generalization or beside held-out numbers as one score (the
  historical Stage-3 ~20% correctness came from such a set).
* **Isolation is enforced, not assumed.** Training, calibration and search data
  share no prompt or content key with a held-out unit
  (`shared.eval_sets.require_disjoint`; data builders reserve
  `shared.eval_sets.held_out_paths()`).
* **Every read is verified.** Readers go through `shared.eval_sets`, which
  refuses a set whose bytes differ from its authorized identity; the registered
  conformance vectors pin scoring semantics. The core test
  `tests/data/test_eval_set_registry.py`, CI and `.github/CODEOWNERS` make an
  unauthorized change loud.
* **The core stays agnostic.** `aadistill.evaluation.eval_registry` knows no set,
  benchmark, stage or path; every instance is data, configuration or application
  code (P3).

## P11. Failed experiments must remain useful

A failed run should still help the next agent. Record what was tried, what failed, why it likely failed, what logs exist, and whether to retry, modify, or discard the approach.

## P12. Human review is required for expensive or irreversible actions

Agents may autonomously code, refactor, test, create logs, run small experiments, and update documentation.

Agents must request human confirmation before:

- starting paid, long-running, or multi-GPU training;
- uploading checkpoints or model cards;
- deleting logs or artifacts;
- replacing official evaluation data;
- changing record rules;
- adding heavy dependencies;
- changing the public project mission;
- declaring an official optimization record.

## P12.1. Autonomous engineering repair inside an approved envelope

Once a maintainer has approved an **engineering validation** with a stated
budget and scope, ordinary engineering failures inside that envelope are the
agent's to diagnose, repair and revalidate **without a further approval**. This
applies across the whole pipeline, not to one phase.

Ordinary means: setup failed; a dependency is missing; an interpreter or
environment is wrong; a CUDA/device/dtype/shape integration test failed; an
engineering launcher or artifact check needs a narrow repair. For each one:
preserve the exact environment, command, exit status and traceback; classify
the failure; implement the smallest coherent fix; run the targeted regression;
record a reproducible implementation identity; and rerun.

"Run the targeted regression" is scoped to the **observed** failure being
repaired — the smallest set of tests that shows this failure is gone and
nothing next to it broke. It is not a licence to run a broad suite under that
name, and it does not extend to ordinary edits that no failure prompted. See
P8.3.

The envelope is what makes this safe, and it is **not** elastic:

* **The budget is cumulative across every resource and subrun of the task.** A
  rerun does not reset it, and a replacement resource does not receive a fresh
  allocation. Before each paid action, compute settled plus outstanding plus
  active cost, verify a useful attempt still fits before the soft stop, and
  preserve the teardown reserve. Deadlines are derived from the accepted
  billing rate, never fixed independently of price.
* **At most one active or potentially billing resource at a time**, and one
  create call per acquisition invocation. A corrected attempt is an explicit
  new subrun, not an invisible provider retry.
* Every rerun needs a recorded failure, a corrective action, a new subrun
  identity and sufficient remaining budget. Repeating an identical failure
  unchanged is not a repair.
* If ownership or billing status is ever unknown: create nothing else,
  prioritise reconciliation and teardown, and escalate if the safety boundary
  cannot be restored.

This authority ends where engineering ends. It never covers additional budget,
changes to frozen scientific protocols, retries of formal experiments, formal
recovery or confirmation evaluation, a release, or a merge. A scope or budget
expansion needs a new maintainer decision; routine repair inside the envelope
does not.

**A formal launcher invocation that aborts before measurement begins is an
engineering subrun, not a retried experiment.** When a task-specific governance
artifact explicitly authorizes autonomous pre-science retries inside a
cumulative budget, an invocation that ends before formal training or
measurement starts produced no measurement to retry. Preserve and close that
attempt — it consumed its one-use chain even at $0 — then diagnose, repair,
build a **fresh** chain under a new attempt identity, and retry, without asking
for another approval. Do not reuse the consumed chain, and do not treat the
incrementing attempt number as a scope expansion.

This exception is about retry governance only. It never permits retrying,
resuming, pooling, or re-running a scientific measurement once formal training
or measurement HAS begun, and it never widens the budget: the cumulative
envelope above still governs every subrun. If it is uncertain whether formal
measurement started, that uncertainty is itself a stop condition.

**A deterministic paid failure may not be retried unchanged.** If a new paid
attempt would terminate with the same normalized deterministic failure
signature as the preceding paid attempt, and nothing in code, config or
environment has changed that could plausibly address it: **DO NOT CREATE
ANOTHER PROVIDER RESOURCE.** Diagnose first. A new paid retry requires
preserved prior failure evidence, an identified cause, an actual corrective
action, a new implementation/config/environment identity where relevant, the
smallest regression proving the observed failure is addressed, and sufficient
remaining phase budget.

Provider capacity, a cold host and a transient acquisition failure are
different: when the evidence supports a provider transient, the ordinary
backoff and reacquisition policy applies. The distinction is classified, not
assumed — `aadistill.infrastructure.failure_signature` returns a signature for
a deterministic failure and `None` for a transient one, and
`session_prechecks.same_failure_gate` is the enforcement, immediately before
the create call. A3 created twenty-one paid pods discovering one missing setup
variable because this rule was written down and nothing executed it.

**Phase-level authorization does not need intermediate approvals.** Once a
maintainer explicitly authorizes an entire experimental phase with frozen
science, a cumulative budget, a hardware boundary and an artifact/evidence
contract, ordinary engineering implementation, diagnosis, correction and
retries inside that phase proceed without returning. Do not manufacture
approval boundaries between driver, launcher, rehearsal, GPU execution,
evaluation and aggregation — they are one authorized phase, not six.

**Formal-measurement failure handling.** The goal is terminal completion, not
stopping at every engineering failure. If formal measurement has NOT begun,
ordinary engineering failures are repaired and retried inside the phase
envelope. If formal work HAS begun but an engineering failure prevents that
unit from producing a complete valid endpoint: preserve the failed or
incomplete attempt, do not pool partial measurements, do not selectively
retain favourable results, repair the defect, and rerun the SAME frozen
unit/seed under the same protocol — but only where that produces one
*replacement* complete endpoint rather than an optional second measurement. If
a complete valid measurement already exists, do not rerun it looking for
another result.

Stop and report when the remaining budget cannot fund a corrected test plus
teardown, when a cumulative boundary is reached, when a resource may still be
billing and cannot be reconciled, when continuation would require changing
frozen science or permissions, or when the validation passes. Do not stop
merely because another ordinary engineering test failed.

**A WRONG ASSUMPTION IN YOUR OWN IMPLEMENTATION IS AN ORDINARY FAILURE.**
**MAINTAINER DECISION 2026-10-07.** This is the clause that was missing, and
the one most often read backwards. An instruction to stop on an identity
mismatch, a verification failure, a digest divergence or a comparison that
disagrees exists to prevent **adopting a wrong result**. It does not ask for a
maintainer review every time the *harness that produced the comparison* is
itself wrong. Those are different events and they get different handling:

```text
the mechanism is wrong        → ordinary engineering failure → repair, retry
the mechanism is right and
the RESULT still disagrees    → material → preserve, report, do not adopt
```

So do **not** return merely because:

* an asset was not staged, or was staged under the wrong name;
* a registry, adapter or process-global was not initialized;
* a path, journal, config or artifact lookup was wrong;
* **a reconstruction, replay or reproduction assumption was wrong** — including
  an assumption about historical execution state;
* a launcher, driver, collector or pod harness had an ordinary implementation
  bug;
* the check you wrote read an adjacent field instead of the one the consumer
  reads.

Diagnose, repair and retry inside the existing budget. The stop condition is
narrower than "the comparison failed": it is **the comparison failed after the
mechanism demonstrably reproduced the conditions it claims to reproduce.**
Until that is true, a mismatch is evidence about the harness, not about the
science, and must not be reported as a finding about the artifact.

**Reproducing a historical execution state is reconstruction, not search.**
When a replay must start from state that an earlier run held in memory rather
than on disk, derive the finite set of candidate states **from the execution
mechanism** — the loader, the documented in-place mutations, the deterministic
expansion order, the committed identities — and let the recorded identity pick
which one was actually used. Record the derivation. Do **not** sweep
configuration values until one happens to match: a root fitted to an outcome
proves nothing about the outcome, and a derivation that cannot name its
candidate set is a search wearing a replay's name.

**Operator-internal measurement required to reproduce a fixed path is part of
rematerialization**, not a new experiment. Re-running a causal-KL sweep inside
a DEPTH operator because that is how the operator decides what to remove is
replaying the operator, and it does not reopen any selection the search made.

**Each task's dollar amounts live in that task's governance artifact, never in
reusable core.**

## P12.3. Close a run's observers in its own terminal path

When a run reaches a terminal state — success, failure, teardown, abort — close
its monitors, tails, pollers and background watchers **in the same code path
that handles the terminal state**. Not in the next status report, not when
someone notices them later.

An observer left armed on a finished run is not harmless. It keeps producing
output that reads as live, it re-invokes the agent on a run that has nothing
left to say, and it hides whether anything is actually still executing — which
is precisely the question a session must be able to answer before it creates
another paid resource. In this programme the maintainer has had to point out
leftover watchers on a completed run more than once; each time the terminal
handling had already run and simply did not include this step.

Terminal handling owes, together and in one place: the terminal marker or
status, the evidence write, the resource teardown, **and the observer
shutdown**. A report that says a run is finished must be able to say that its
watch set is empty.

## P12.2. Integration to `main` is SQUASH AND MERGE

**MAINTAINER DECISION 2026-10-03.** Every integration of a working branch into
`main` from now on is a **squash and merge**: one commit on `main` per
integration, whatever the branch's internal commit count. Fast-forward and
ordinary merge commits are no longer the route.

This does not relax P12.1. A merge still needs a maintainer decision; this says
only what shape the merge takes once that decision exists.

**Why a squash, and what it costs.** A round's internal history is working
material — a sequence of repairs, regenerated records and corrected
measurements that is useful while the round is live and noise afterwards. The
2026-10-03 integration landed **597 commits** on `main` in one step, nine days
of campaign history, and nothing about `main` is easier to read for having them
individually. One commit per integration makes `main` a list of completed
rounds.

**The cost is real and it is a reproducibility cost, so it is handled rather
than accepted.** This repository binds scientific evidence to specific commit
hashes — `session_commit`, `authorized_session_commit`, `head_commit`,
`swept_base_commit`, `declared_at_commit`, and the commit a comparison artifact
names as having computed it. **785 records did so as of 2026-10-03.** Those
hashes exist on the working branch and a squash commit is not one of them, so
P4's requirement that an experiment be reproducible from its logged code state
depends entirely on those commits remaining reachable.

Therefore, every squash integration owes all three of:

* **The source branch is NOT deleted.** Not after the merge, not later as
  tidying. It is the only thing keeping 785 records' commit hashes reachable,
  and the usual post-squash cleanup — the one the host offers by default —
  would silently invalidate every one of them. A branch whose commits a record
  cites is evidence, not clutter.
* **The squash commit names the range it collapses**: the source branch, its
  tip hash, and the merge base. A reader holding a hash from an experiment log
  must be able to find which integration carried it without searching every
  branch.
* **The state docs say what `main` carries**, recorded on the branch *before*
  the integration, so `main` lands on a tree that describes itself rather than
  trailing the record of its own contents.

The first of those three is **checked, not merely required**:
`scripts/maintenance/consolidation/converge_before_sweep.py` resolves every commit hash the
records cite against the object store in one batch call — 606 hashes across 788
files in 0.14 s — and reports an unreachable one as a launch-blocking problem
naming the record that cites it. It is skipped on a shallow or single-commit
checkout, which legitimately cannot answer. A rule whose violation is invisible
until someone needs a hash is not a rule.

**After a squash integration, cut a FRESH working branch from `main`.** This is
the operational consequence and it bites immediately: a squash commit does not
have the branch's commits as ancestors, so the branch is no longer an ancestor
of `main` and `main..branch` still lists everything already integrated.
Continuing on the old branch and squashing again would re-apply the whole
range. Cut a new branch from `main`, keep the old one — P12.2 forbids deleting
it anyway, and now it has a second job: it is where the integrated round's
commit hashes live.

The branch name is worth choosing at that moment rather than inherited. The
2026-10-03 integration left `review/c3-operator-batching` holding the A3 round
and the whole D1 design, which is a name that stopped describing its contents
two rounds earlier.

**If preserving the branch ever becomes impractical** — too many stale
branches, a host-side limit — the answer is not to delete one a record cites.
It is to decide, as a maintainer decision with its own record, how
commit-bound evidence is re-anchored first. Deleting the branch and
discovering the breakage afterwards is the failure this clause exists to
prevent.

## P13. Actively search for better techniques

AlphaAvatar-distill is a research-driven engineering project. Agents should actively search for relevant new techniques, papers, repositories, kernels, training recipes, and evaluation methods when they may improve the project.

Do not assume the current implementation or current plan is optimal. Before implementing a nontrivial algorithm, compression method, initialization recipe, training objective, rollout strategy, quantization path, distributed strategy, or custom kernel, the agent should consider whether there are recent or well-known references worth checking.

Prefer primary and high-signal sources:

* original papers;
* official repositories;
* technical reports;
* benchmark code;
* framework documentation;
* kernel implementation notes;
* strong open-source baselines;
* reproducible experiment writeups.

However, searching is not a substitute for engineering judgment. Do not blindly add complexity because a method is new or popular. Any borrowed technique must be adapted to this project’s goals: simplicity, reproducibility, training/inference efficiency, quantization compatibility, realtime agent usefulness, and low-cost experimentation.

When a searched or borrowed technique influences implementation, record the reference and explain:

* what was used;
* why it is relevant;
* what was changed for AlphaAvatar-distill;
* what assumptions or risks remain;
* how it will be validated against baselines.

## P14. Separate plans, hypotheses, and implemented facts

Agents must clearly distinguish between planned ideas, active hypotheses, implemented features, and validated results.

Do not describe a method as supported until code, tests, logs, and reproducible usage exist. Do not describe a result as improved until it is backed by an experiment record.

README may contain empty sections and future-facing notes, but public-facing claims must be grounded in implemented and validated project state.

## P15. Protect secrets, licenses, and sensitive data

Agents must never commit API keys, tokens, credentials, private datasets, user data, paid service credentials, or sensitive rollout traces.

Before adding a dataset, checkpoint, teacher output corpus, or external artifact, agents must check and record license constraints, redistribution rules, and privacy risks.

If a task may expose secrets, personal data, or restricted data, ask the user before proceeding.

## P16. Maintain repository hygiene before generating artifacts

Agents must protect the repository before creating code, environments, caches, logs, datasets, checkpoints, or experiment artifacts.

At bootstrap, `.gitignore` is an allowed safety file even if the repository otherwise starts with only `AGENTS.md` and `README.md`. Creating `.gitignore` does not count as pre-generating project structure.

Before running commands that may generate local files, the agent should ensure `.gitignore` covers common local and heavy artifacts, including Python environments, caches, build outputs, editor files, logs when appropriate, datasets, model checkpoints, optimizer states, activation caches, wandb or similar tracking directories, Hugging Face caches, downloaded model weights, temporary experiment outputs, secrets, and local environment files.

Do not commit generated artifacts unless they are intentionally small, reviewable, and useful for reproducibility, such as code, configs, manifests, small metadata, small plots, documentation, model card drafts, or reproducibility records.

If the agent introduces a new artifact location, cache directory, training output path, logging backend, dataset path, or model download path, it must also check whether `.gitignore` and artifact documentation need to be updated.

Repository hygiene is part of the definition of done: the final summary should mention whether new generated files were created, whether they are tracked or ignored, and whether any large or sensitive artifacts were avoided.

## P17. Teacher-behaviour fidelity and optimization first

AlphaAvatar-distill MUST preserve the target teacher's behavioural contract
during compression. For a thinking-only teacher, the student training target
MUST preserve thinking mode, chat-template semantics, reasoning delimiters,
final-answer behaviour and natural termination, unless a different product
behaviour is explicitly approved and evaluated as a separate objective.

Training difficulty, slow convergence, long reasoning, or failure during a short
experiment MUST NOT be addressed by silently replacing teacher behaviour with an
easier no-think, empty-think, final-only, manually shortened, or otherwise
behaviourally incompatible target.

Before rejecting a teacher-aligned recipe or changing its behavioural mode,
experiments MUST investigate convergence, data coverage, data ordering within
the same teacher mode, target rendering, loss masks, trainable parameters,
optimization, packing, distillation objectives, on-policy mismatch, numerical
precision, quantization, kernels and target-runtime alignment.

A curriculum MAY progress from easier or naturally shorter valid teacher-native
examples to more difficult or longer teacher-native examples. It MUST preserve
the teacher protocol. Introducing no-think or empty-think behaviour is a
target-behaviour change and MUST be evaluated separately — it must never be
assumed as a prerequisite curriculum, because it first trains the student to
close `<think>` immediately and later asks it to produce genuine reasoning.

Short fixed-compute runs are **diagnostics** unless convergence evidence
demonstrates sufficient data coverage and optimization. A short-run failure MUST
NOT by itself reject the teacher-aligned route.

## P17.1. One teacher lineage per student

**MAINTAINER DECISION 2026-11-04.** A student is initialized directly from its
own teacher, and everything that later trains it belongs to that same teacher
lineage: offline SFT and KD targets, the online KD teacher, the tokenizer, the
chat template and the model configuration. Initializing a student from
teacher A and then distilling or training it with teacher B is forbidden.

A lineage is one teacher checkpoint identity (repository and revision) and
what is derived from it: calibration, search, initialization, generated data,
online KD teacher and checkpoints. The same model family or the same
architecture is NOT the same lineage. Each experiment records its lineage's
identities and compatibility requirements in its configuration and manifests;
`src/aadistill` names no teacher (P3).

## P18. Unrestricted generation during model measurement

Formal model measurement MUST NOT impose an artificial reasoning-token or
generation-token budget.

Each evaluated sample MUST be allowed to generate until either:

1. the model naturally emits its configured EOS / `<|im_end|>`; or
2. the model reaches its actual maximum supported context length.

The generation allowance MUST be derived per sample as
`actual_supported_context_length - complete_rendered_prompt_length`. Smaller
limits such as 512, 1024 or 2048 tokens MUST NOT be used as stopping conditions,
acceptance gates, or proxies for the intended inference budget. Where an
inference API requires `max_tokens` / `max_new_tokens`, it MUST be set to that
full remaining capacity.

The actual supported context MUST be resolved from the model configuration, the
tokenizer/template requirements, the RoPE or context-scaling configuration, and
the runtime engine's effective maximum model length. It MUST NOT be silently
lowered because of batching or memory pressure — reduce batch size or use
appropriate hardware instead, and record the resolved value and its derivation.

Token positions such as 512, 1024 and 2048 MAY be analyzed **only post hoc** from
complete saved generations. They MUST NOT alter generation.

A sample that reaches the maximum context length MUST be recorded as
`context_limit_reached` and treated as a **right-censored** observation. A
context-limit hit alone MUST NOT be classified as an empty answer, malformed
output, or a failed training recipe; it MUST be inspected separately for valid
reasoning, repetition, degeneration, delimiter errors, and the presence of a
final answer.

Censoring describes the LENGTH, not the answer. In length and termination
statistics a context-limit hit is right-censored: its length is a lower bound,
and it is reported as censored, apart from natural terminations and
degeneration stops. In the formal score the unit's registered scorer decides as
for every other sample: a sample without a valid final answer is not correct,
and it stays in the denominator. A censored sample is never dropped from a
denominator, never counted as a success, and never scored under a rule of its
own.

The complete raw generation MUST be saved for every evaluated sample.

Evaluation MUST separately report natural termination, context-limit hits,
reasoning length, final-answer length, repetition or degeneration, answer
correctness, time to first token, decode throughput, total latency and peak
memory.

Fixed **training**-compute budgets remain valid for controlled comparisons. They
MUST NOT be conflated with **inference** reasoning budgets.

Realtime behaviour MUST be achieved through student scale, architecture,
distillation, numerical format, quantization, operators, kernels, target
hardware and deployment-runtime optimization — not by truncating or changing the
intended model behaviour during model-quality measurement.

## P19. Packing and attention by stage

**MAINTAINER DECISION 2026-11-03.** How examples are composed into sequences is
part of what a measurement or a training run IS, so it is decided per stage and
never changed as a performance optimization.

| stage | context |
| --- | --- |
| Stage 1 search forwards (calibration statistics, DEPTH causal KL, teacher reference, candidates, state evaluation) | random shuffle → sequential packing → truncation → standard causal attention |
| Stage 3 recovery / SFT / KD training | the same |
| Stage 0 | not packed by rule; data a Stage-1 forward consumes is read under Stage 1's rule |
| Stage 2 | prepares teacher-native data; builds Stage 3's packed training set |
| Stage 4 / 5 rollout and on-policy training; deployment validation | the real context, fixed BEFORE generation; standard causal attention; rollouts are batched (padding), never packed together or re-composed after generation |
| Stage 6 (recurrent depth) | decided by its own research design and recorded as scientific identity before its first run; neither Stage 3's packing nor the deployment rule above is inherited by default. A Stage-1 initialization study whose student Stage 3 recovers -- recurrent initializations included -- trains under Stage 3's rule |

The packing is the maintainer's reference algorithm
(`aadistill.data.sequence_packing.packing_conversation`, `truncate=True`) over a
seeded shuffle of stable ids: no best fit, no length sorting or bucketing, no
skipping ahead. Every placement is a prefix of its example; an example that does
not fit the room left fills it with its first tokens (a fragment, trained and
scored like any placement and counted as repeated exposure) and is read again
from its first token in the next sequence. Position ids run continuously over
the packed sequence; there is no block-diagonal mask and no per-example reset.
Padding appears only at the end of the last sequence.

* The packing (rules, sequence length, seed) is SCIENTIFIC identity: it enters
  hashed operator configs, measurement protocol ids and data identities.
  `document_isolated` and best-fit packers stay only so historical packs remain
  readable; no new experiment uses them.
* Sequence length and seed are each experiment's configuration, never core
  constants (P3).
* Report a packed data set's three layers apart: the selected data before
  packing (unique supervised tokens), what the sequences train on (repeated,
  truncated and padding tokens, supervised-token exposure), and the loss
  weighting.
* **Fragments are accepted as specified** (maintainer 2026-11-03): a
  fragment's supervised and scored positions count in CE/KD and KL like any
  other placement. No context-only mask, no extra supervision mask, no loss
  re-weighting. The new contexts and repeated scoring packing creates are part
  of the measurement identity, not a defect to correct.
* **Formal data volumes and proportions are counted BEFORE packing**
  (maintainer 2026-11-03): examples and turns; unique supervised tokens,
  split into reasoning, answer and tool-calling tokens; fluid : supporting
  50:50 and each supporting type's share; calibration and state-evaluation
  unique scored positions, their domain / subtype / mode quotas and critical-
  token counts. Packed sequences, non-padding, repeated, truncated and padding
  tokens and supervised-token exposure are recorded as packing, compute and
  exposure measures only. They never redefine a data set's size or its
  proportions, and no loss weight corrects a quota.
