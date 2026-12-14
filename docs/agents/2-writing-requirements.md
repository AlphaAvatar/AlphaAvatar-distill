# 2. Project Writing Requirements

> Agent contract, section 2. Indexed by [`AGENTS.md`](../../AGENTS.md), which lists every clause and when to read it.

## 2.1 Agent autonomy

All code in this project may be written step by step by coding agents.

For each nontrivial task, the agent should:

1. read this `AGENTS.md`;
2. inspect the current repository state;
3. inspect existing logs if logs already exist;
4. create a short implementation plan;
5. make the smallest coherent change;
6. run the smallest relevant verification;
7. update logs or README when needed;
8. summarize what changed, what passed, what failed, and what should happen next.

Do not stop after writing code. Verification and documentation are part of the implementation.

## 2.2 Directory creation policy

At bootstrap, do not create any directory except when needed by the current task.

When a new directory is needed, the agent should create the minimal structure required by the implemented feature. Avoid empty placeholder trees.

The future project may naturally grow into areas such as:

- algorithm core code;
- model recipe folders;
- scripts;
- tests;
- logs;
- docs;
- local artifacts.

However, these should appear only after the agent has a concrete reason to create them.

## 2.3 Algorithm core writing requirements

The algorithm core should contain reusable implementation for the distillation system.

It may include:

- teacher model loading;
- student model loading;
- tokenizer handling;
- activation collection;
- teacher activation PCA;
- embedding/head projection;
- sandwich initialization;
- activation-aware SVD utilities;
- FFN activation-importance neuron selection;
- depth and layer-span mapping;
- loss computation;
- training loops;
- rollout;
- on-policy preference data generation;
- distributed helpers;
- quantization-aware or fake-quantized paths;
- evaluation harness;
- checkpoint and resume;
- structured logging.
- efficient optimizer experiments such as Muon-style optimizers when justified;
- FP8, MXFP4, or other low-precision training paths when supported by the target hardware/runtime;
- quantization-aware training and fake-quantized recovery;
- fused optimizers, fused kernels, and efficient tensor layouts;
- inference-compatible precision and kernel validation;

Requirements:

- keep model-specific constants out of the core;
- make execution config-driven;
- fail loudly when a requested model, dtype, dataset, kernel, or checkpoint is missing;
- support dry runs before expensive runs;
- support checkpoint resume;
- prefer explicit function boundaries;
- add tests for shape correctness, loss correctness, deterministic behavior, and resume behavior when those components are implemented.
- do not add a new optimizer, low-precision mode, or custom kernel without a baseline comparison plan;
- do not use a precision mode that the target inference architecture cannot support unless it is only an explicitly logged ablation;
- document numerical behavior, hardware support, fallback behavior, and validation coverage for every low-precision or custom-kernel path;
- prefer efficient training methods only when they preserve reproducibility, debuggability, and deployment compatibility.

## 2.4 Student model recipe and model card requirements

Each serious distilled student model should eventually have its own model recipe folder.

A model recipe is the internal reproducibility package for building, training, evaluating, and releasing a student model. It is not the same as a model card.

A model recipe may contain:

- model architecture file, if custom;
- model config;
- teacher and student metadata;
- tokenizer compatibility notes;
- initialization recipe;
- declared capability scope: the primary capability target, supporting capabilities, non-negotiable safety/deployment constraints, and out-of-scope teacher behaviours (P3, P10.1);
- dataset list for each training stage, with every group classified against that scope;
- training stage config;
- inference script or engine adapter;
- evaluation script;
- local model README;
- local agent notes if useful;
- Hugging Face model card draft;
- checkpoint manifest.

The model card is the public-facing release document derived from the recipe. It should summarize what the model is, how it was trained, what data and checkpoints were used, evaluation results, intended use, limitations, license constraints, and citation information.

A model recipe must be understandable without reading chat history. A model card must not claim a released model exists until deployment validation and artifact publication are complete.

## 2.5 Model checkpoint policy

Never commit model checkpoints, optimizer states, activation caches, or large datasets to GitHub.

GitHub may contain:

- code;
- configs;
- manifests;
- small metadata;
- logs;
- small plots;
- model cards;
- reproducibility records.

Large artifacts should be stored outside GitHub, such as Hugging Face or another artifact store.

Every external artifact should eventually have a manifest containing:

- artifact ID or URL;
- revision;
- size;
- hash;
- license;
- creation command;
- related experiment log.

**Historical checkpoint weight retirement is a STANDING authorization.** A
completed historical checkpoint's weight bytes SHOULD be retired automatically
when all of the following hold:

* its experiment or unit is terminal;
* valid measurement/evaluation evidence is durable;
* artifact, config and input hashes are preserved;
* no active or declared downstream consumer requires the bytes;
* it is not the live incumbent, a release artifact, or another explicitly
  retained anchor.

Perform a real consumer audit before deletion — launchers that declare the
prefix, setups that fetch it, registries that protect it, and code that reads
it. After deletion, preserve the manifest, the artifact digest, the
config/protocol identity, the measurements and evaluations, the closeout, and
a **tombstone** stating what was deleted and why.

This standing policy removes the need for a separate maintainer approval for
each dead historical checkpoint. It authorizes nothing else: it never permits
deleting logs or evidence, and never permits deleting an artifact with an
unresolved consumer.

**Lifecycle by model state** (maintainer decision 2026-12-15; applied after
every experiment, without a new decision each time):

| model state | weights |
| --- | --- |
| current formal baseline | kept long-term |
| current experiment's initialization | kept |
| model in training | its necessary resumable save points kept |
| failed, to be resumed | its last valid save point kept |
| has a declared downstream consumer | kept until the consumer is done |
| experiment complete, no decision yet | kept for now |
| compared and clearly superseded | deleted after the consumer audit |
| retired, no further use | deletable, even when it is the only copy |
| redundant copy of a valid primary | the redundant copy deleted after verification |
| cache that can be rebuilt safely and has no use | cleared |

A weaker single result does not by itself override an explicit earlier
keep-decision; an object whose use cannot be established is kept and reported.
Deleting weights keeps everything that makes the result: design, structure and
config, init source, kept layers and mapping, weight sha256 and artifact
identity, training records, evaluations, sealed generations and per-item
scores, statistics, conclusions and decisions, costs, and the deletion record
with its tombstone. Later comparisons read the formal evaluation evidence, not
the weights.

**Place is not identity.** A model that must be kept may change where it is
kept (relay or the dev box): download to a separate directory, re-hash every
file against its manifest, check that the weights load (tensors, parameters,
dtype, structure), register the new place, write the migration record and the
tombstone of the old copy, then delete the old copy and re-check. A frozen
record that bound the old place keeps holding only through the recorded,
verified relocation steps (`scripts/shared/artifact_location.py`); no hash
check is skipped and no deleted copy is claimed to exist. A pod that needs a
relocated model gets it re-uploaded and verified before the pod is created.
Precision is never reduced, and weights are never quantized, re-initialized or
compressed lossily, to save space.

## 2.6 Local agent instruction files

The root `AGENTS.md` is the only required instruction file at bootstrap.

After the repository grows, agents may create additional local `AGENTS.md` files only when they reduce ambiguity for future work. Good places include a nontrivial algorithm module, a serious model recipe folder, a complex experiment folder, or a safety-sensitive scripts folder.

A local `AGENTS.md` may include:

- directory purpose;
- owned files;
- allowed changes;
- forbidden changes;
- local commands;
- current status;
- notes for future agents;
- links to detailed logs.

Do not duplicate the full root `AGENTS.md` inside local files.

## 2.7 README writing requirements

`README.md` is agent-editable, but it must not contain fake content.

The README is a concise, English-only landing page for users -- not an
experiment report, a technical specification or a maintenance log. It keeps
exactly these seven top-level sections, in this order, with their emoji
(maintainer decisions 2026-10-23):

1. `## 🧠 Overview and Goals` -- short; fluid reasoning and adaptive
   problem-solving as the primary objective;
2. `## 📈 Performance Trend` -- the trend figure and a short reading, no
   experiment tables;
3. `## 🤖 Running the agent` -- the original introduction (coding agents,
   `AGENTS.md` as the agent contract, the first compression-experiment prompt,
   agent-driven and reproducible work, paid actions under maintainer approval),
   extended with short copyable example prompts rather than replaced;
4. `## 🗂️ Project structure` -- the annotated directory tree, kept as a tree,
   with its links;
5. `## 🏆 Optim record history` -- organised by stage: one `###` subsection per
   Stage 0-6 with its emoji (🧪 🧩 📚 🛠️ 🔁 🎯 🚀). Each stage gets its own
   record table once it has an officially approved record, and says
   `_No records yet._` until then; an experiment or attempt is never listed as
   a record;
6. `## 🔎 References` -- titles and links;
7. `## 📚 Citation` -- the existing text and BibTeX, unchanged.

Experiment tables, procedures, commands, budgets, run-specific numbers and
status snapshots stay in their owning logs and docs, which the README links.

Empty sections are allowed. Placeholder text is allowed only when it clearly says the content is not available yet.

Do not add fake installation commands, fake repository structure, fake supported models, fake metrics, or fake records.

## 2.8 Verification requirements

Agents should run the smallest available check first.

Before code exists, verification may be limited to:

- Markdown formatting review;
- link review;
- consistency review;
- ensuring no fake results or generated structure were added.

After code exists, agents should add and run appropriate checks, such as:

- linting;
- unit tests;
- smoke tests;
- deterministic output tests;
- shape tests;
- loss tests;
- checkpoint resume tests.

If a check cannot run because the code, dependency, data, or hardware does not exist yet, document that explicitly.

**P8.3 governs when each of these runs.** This section says what verification a
mature component owes; P8.3 says that the debt is settled once per coherent
round of work, not after every edit or every commit.

## 2.8a Three suites, and which one "the full suite" means

**MAINTAINER DECISION 2026-10-03.** There are three test suites in this
repository and they answer different questions. Conflating them is what made a
default run take 43 minutes to tell a developer mostly about experiments that
closed weeks earlier.

**1. The core full suite — `pytest` from the repository root.**

```text
FULL SUITE = tests of reusable core code, core functionality and generic
             integration contracts.
```

It is the default and `testpaths = ["tests"]` makes it so. It **must not**
automatically include tests whose purpose is to validate a specific historical
experiment, a historical grant or readiness chain, a historical budget balance,
a historical checkpoint digest or candidate set, a closed experiment's
preregistration, a closed experiment's proposal or readiness state, whether
current `main` still matches a historical snapshot, or any C1/C2/C3/A3-specific
wiring or outcome record.

**The core suite aims to be GREEN.** A red test in it means a current core
problem. `N passed + 11 expected historical failures` is no longer an acceptable
normal state, and the eleven that used to be quoted that way were every one of
them a closed experiment's historical-state assertion; they now live with their
experiments.

**2. A current experiment suite — `pytest scripts/stages/stage-<n>/<experiment>/tests`.**

That experiment's wiring, config, preflight and protocol. Explicitly invoked,
because it validates one experiment rather than the framework. A session may
also hand it to a pod: `SetupManifest.test_paths` is the positive declaration,
and the pod gate collects exactly that.

**3. Historical verification — the same command, for a closed experiment.**

Never part of ordinary full-suite completion. Closed experiments stay auditable:
their tests live with them and run on request. They do not run during ordinary
development, a core full suite, pod setup for an unrelated experiment, or CI
meant to validate reusable core. Historical git commits already preserve the
historical executable tree; current `main` is not permanently constrained by
every old experiment's state assertions.

**Reporting.** Report these separately, always. One number covering all three
describes nothing:

```text
core full suite      : N passed / M failed, T minutes
<phase> experiment   : N passed / M failed            (if run)
GPU validation       : ...                            (if separately authorized)
historical suites    : not run  (or: which, and why)
```

**Classify by what the assertion protects, not by the filename.** A historical
experiment that exposed a *generic* core defect leaves its regression in core —
state and materialization identity, resume and dedup isolation, beam behaviour,
adapter contracts, scoring and masking arithmetic, weighted reductions, generic
budget refusal, provider and resource safety, artifact lifecycle, config and
schema validation, device and dtype behaviour, operators as reusable
implementations. What belongs to the experiment is its own state: C2's Top-5
identities, C3's arms, A3's protocol and result, a specific authorization, a
specific budget balance, a frozen run's digest, an old phase's expected proposal,
a closed preregistration's contents. **When one file mixes both, split it.**

Shared test helpers live in `tests/support/`, which contains no tests and is
importable as `support.<module>` from every suite — so moving a test to its
owning experiment does not strand its fixtures.

## 2.9 Definition of done

A task is done only when:

- the requested change is implemented;
- no unnecessary files or directories were created;
- no fake benchmark, fake command, fake structure, or fake supported model was added;
- relevant verification was run or explicitly documented as unavailable;
- logs are updated if logs exist and the change affects project state;
- README is updated if the change affects public project information;
- the next useful action is clear.

## 2.10 Use the field's standard terminology

**MAINTAINER DECISION 2026-10-24.** Call every concept by the name the
machine-learning and LLM-training community uses for it: the name found in
the primary papers and in mainstream frameworks (PyTorch, Hugging Face
Transformers / TRL, DeepSpeed, Megatron-LM, vLLM). This applies to reports,
docs, logs, commit messages, code comments and replies to the maintainer, in
every language. Do not coin a name for a concept that already has one, and do
not describe a standard concept in invented wording.

* **Prose uses the standard term; identifiers stay as they are.** Where the
  code names something non-standardly, write the standard term. If the reader
  needs the key, add it in a code span: "batch size (`batch.blocks_per_step`)".
  Do not rename identifiers for this; frozen configs and records bind them by
  hash.
* **A standard term keeps its standard meaning.** Never use an established
  term for something else. Never describe a metric by its field name when the
  name misdescribes it; say what was measured. For example,
  `truncated_at_cap` counts every non-EOS stop, most of them repetition
  stops, so it is not "truncated at the context limit".
* **A project-specific term is only for a project-specific concept,** one no
  standard term covers (for example an H1 unit: one arm × seed). Define it
  once in the document that owns it, and never present it as a field term.
* **In Chinese, use the established Chinese term,** or the English term where
  the field normally keeps it in English (batch size, epoch, checkpoint,
  token, padding). Never translate an identifier literally.
* **When unsure which term is standard, check a primary source (P13)** instead
  of guessing.

Terms this repository's code spells non-standardly:

| in code | standard term | in Chinese |
| --- | --- | --- |
| block, `block_len` | packed sequence (training sequence); its length is the sequence length | 打包序列（训练序列）、序列长度 |
| `blocks_per_step` | batch size: sequences per optimizer step | batch size（批大小） |
| `micro_blocks` | micro-batch size; gradient accumulation steps = `blocks_per_step / micro_blocks` on one GPU | micro-batch、梯度累积步数 |
| passes | epochs | epoch（轮） |
| real / executed positions | non-padding tokens | 非 padding token |
| pack | packed training set | 打包后的训练集 |
