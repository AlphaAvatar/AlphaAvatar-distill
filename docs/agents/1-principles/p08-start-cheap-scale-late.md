# P8. Start cheap, scale late

> Agent contract, section 1 (Development Principles). Indexed by [`AGENTS.md`](../../../AGENTS.md), which lists every clause cited by number.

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
