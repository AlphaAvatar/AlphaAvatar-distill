# AlphaAvatar-distill Agent Instructions

This file is the root working contract for autonomous coding agents working on AlphaAvatar-distill. It is an
**index**: every clause lives in its own file under [`docs/agents/`](docs/agents/), and the repository cites
clauses by number (P8.3, 2.5, 4.3, ...). The table below maps each number to its file.

At project bootstrap, the repository should contain only this file and `README.md`. Agents must create all code directories, logs, configs, scripts, tests, and model recipe folders only when they are needed for the next concrete milestone. Do not pre-generate empty project structure.

`AGENTS.md` and the clause files it indexes are the single source of truth for agent instructions. Do not maintain a separate `agent.md`, and do not restate a clause elsewhere: link to it.

## How to use this index

- **Only this index is loaded at the start of a session** (`CLAUDE.md` imports it). The clause files are not.
  Every clause binds whether or not it was opened.
- **Before acting in an area, open the clause files that "Read before" names for it, and read them in full.**
  The one-line summaries below say what a clause covers. They do not replace it, and an action is never justified
  by a summary alone.
- **When a document, record, comment or reply cites a clause by number, open that clause's file.**
- **To change the contract, edit the clause's file.** Adding, renaming or retiring a clause also updates this
  index in the same commit. Changing a rule is a maintainer decision (P12).

## Read before

| before you ... | read |
| --- | --- |
| start any nontrivial task | 2.1, 2.9 |
| write or change code in `src/aadistill` | P1, P3, 2.3 |
| run tests or validate work, or report validation | P8 (P8.3), 2.8 |
| plan, price, launch, retry or close out paid GPU work, or create or delete provider storage | P6, P8 (P8.2, P8.2.1, P8.4), P12 (P12.1, P12.3), 2.5 |
| touch data, calibration, evaluation sets or a capability claim | P3, P10 (P10.2, P10.3), P17, P19 |
| measure a model: generation and scoring | P5, P18, P10 (P10.3) |
| pack sequences, or train | P19, P9, P17, the stage's clause in section 4 |
| write a report, a status update, the README or a reply to the maintainer | P7, P14, 2.10, 2.7 for the README |
| write or move logs, budget records or decision records | 3.1, 3.2, 3.3, 3.5, 3.6 |
| integrate a branch into `main` | P12 (P12.2) |
| start or advance work in a stage | 4.1 and that stage's clause |
| add a dependency, dataset, checkpoint or other external artifact | P12, P15, P16, 2.5 |
| adopt a technique from a paper or repository | P13, 3.9 |

## 1. Development Principles — [`docs/agents/1-principles/`](docs/agents/1-principles/)

| clause | covers |
| --- | --- |
| [P1](docs/agents/1-principles/p01-simple-and-efficient.md) | Small explicit modules, no hidden global state, registries or premature abstraction; performance paths designed carefully; any optimization that changes numerics is documented and validated. |
| [P2](docs/agents/1-principles/p02-grow-from-milestones.md) | Create directories, packages and configs only when an implemented, verified milestone needs them. |
| [P3](docs/agents/1-principles/p03-core-vs-recipes.md) | `src/aadistill` holds no experiment or model-instance hardcode (ids, dimensions, budgets, seeds, paths, provider ids, CUDA ordinals); recipes declare their capability scope; a dataset list is a capability-selection decision. |
| [P4](docs/agents/1-principles/p04-reproducibility.md) | A result is valid only if it reproduces from its logged code state, command, config, data, tokenizer, teacher revision, seeds and environment. |
| [P5](docs/agents/1-principles/p05-deterministic-validation.md) | Make the evaluation path stable (token-in/token-out identical where possible) before analysis; otherwise log the nondeterminism and report variance. |
| [P6](docs/agents/1-principles/p06-fixed-budgets.md) | Fix wall-clock, steps, tokens, hardware, batch, sequence length, evaluation suite and target metric before comparing. |
| [P7](docs/agents/1-principles/p07-no-claims-without-records.md) | No "better / faster / SOTA / record" without a reproducible report; no invented content in the README. |
| [P8](docs/agents/1-principles/p08-start-cheap-scale-late.md) | With P8.1-P8.4: hardware-portable setup; hardware escalation and execution requests; the research-first workflow (minimal process, autonomous pre-science repair, preserve expensive work at completion); validation cadence and test economy; move artifacts only for a consumer. |
| [P9](docs/agents/1-principles/p09-deployment-numerics.md) | Train, recover and evaluate under the deployment precision and kernels where practical; record precision, kernels and risks before an official run. |
| [P10](docs/agents/1-principles/p10-realtime-usefulness.md) | With P10.1-P10.3: no length-based targets or gates; alignment tax is measured; the primary target is fluid reasoning, measured axis by axis; one permanent evaluation registry (`data/eval-set/`) for every stage. |
| [P11](docs/agents/1-principles/p11-failed-experiments.md) | A failed run records what was tried, what failed, why, where its logs are, and whether to retry. |
| [P12](docs/agents/1-principles/p12-human-review.md) | With P12.1-P12.3: ask before paid or long training, uploads, deletions, evaluation-data replacement, rule changes and heavy dependencies; autonomous engineering repair inside an approved envelope; integration to `main` is squash and merge and the source branch is never deleted; close a run's observers in its terminal path. |
| [P13](docs/agents/1-principles/p13-search-techniques.md) | Check primary sources before a nontrivial method; record what was borrowed, what changed and how it is validated. |
| [P14](docs/agents/1-principles/p14-plans-vs-facts.md) | Keep planned, hypothesised, implemented and validated apart. |
| [P15](docs/agents/1-principles/p15-secrets-and-licenses.md) | Never commit credentials or private data; record licenses before adding data, checkpoints or outputs. |
| [P16](docs/agents/1-principles/p16-repository-hygiene.md) | `.gitignore` covers heavy and local artifacts before they are generated; only small, reviewable artifacts are tracked. |
| [P17](docs/agents/1-principles/p17-teacher-fidelity.md) | With P17.1: keep the teacher's behavioural protocol (thinking mode, template, delimiters, termination), never swap in no-think or empty-think targets to ease training; one teacher lineage per student. |
| [P18](docs/agents/1-principles/p18-unrestricted-generation.md) | No artificial generation budget in formal measurement: generate to EOS or the supported context; a context-limit hit is right-censored in length and scored as usual. |
| [P19](docs/agents/1-principles/p19-packing-by-stage.md) | Packing and attention per stage: Stage-1 search and Stage-3 training use a seeded shuffle, sequential packing with truncation and standard causal attention; rollouts are never packed; packing is scientific identity. |

## 2. Project Writing Requirements — [`docs/agents/2-writing/`](docs/agents/2-writing/)

| clause | covers |
| --- | --- |
| [2.1](docs/agents/2-writing/2.1-agent-autonomy.md) | The per-task loop: read the contract, inspect, plan, make the smallest coherent change, verify, log, summarize. |
| [2.2](docs/agents/2-writing/2.2-directory-creation.md) | Create only the minimal structure the current feature needs. |
| [2.3](docs/agents/2-writing/2.3-algorithm-core.md) | What the core may contain and what it owes: config-driven, no model constants, loud failures, dry runs, resume, tests; no new optimizer, precision or kernel without a baseline plan. |
| [2.4](docs/agents/2-writing/2.4-model-recipes.md) | What a model recipe folder holds, including its declared capability scope; a model card claims no release before deployment validation. |
| [2.5](docs/agents/2-writing/2.5-checkpoint-policy.md) | No weights or caches in git; manifests for external artifacts; the standing authorization to retire dead historical checkpoint weights after a consumer audit, with a tombstone. |
| [2.6](docs/agents/2-writing/2.6-local-agent-files.md) | A local `AGENTS.md` only where it reduces ambiguity; never a copy of the root contract. |
| [2.7](docs/agents/2-writing/2.7-readme.md) | The README is an English landing page with exactly seven sections in a fixed order; no results, procedures or fake content. |
| [2.8](docs/agents/2-writing/2.8-verification.md) | With 2.8a: the smallest check first; three suites (core, current experiment, historical), reported separately. |
| [2.9](docs/agents/2-writing/2.9-definition-of-done.md) | Done means implemented, no unnecessary files, no fake content, verified or documented as unverifiable, logs and README updated, next action clear. |
| [2.10](docs/agents/2-writing/2.10-terminology.md) | The field's standard terms in all prose, in every language; identifiers keep their spelling; the table of code terms and their standard names. |

## 3. Project Development and Maintenance Log Requirements — [`docs/agents/3-logs/`](docs/agents/3-logs/)

| clause | covers |
| --- | --- |
| [3.1](docs/agents/3-logs/3.1-logs-are-memory.md) | Logs, not chat history, answer what the project's state, experiments, failures and next steps are. |
| [3.2](docs/agents/3-logs/3.2-log-layout.md) | `logs/stages/stage-<id>/<experiment>/` is the standing layout; budget records live in the experiment's `budget/`; `logs/budget/` is never recreated. |
| [3.3](docs/agents/3-logs/3.3-current-state.md) | `logs/state/current.md` is the living handoff snapshot: what it holds and when it is updated. |
| [3.4](docs/agents/3-logs/3.4-supported-models.md) | The supported-model table and its allowed status values. |
| [3.5](docs/agents/3-logs/3.5-decision-records.md) | The decision-record template and the decisions that need one. |
| [3.6](docs/agents/3-logs/3.6-experiment-logs.md) | What every nontrivial run's experiment log contains. |
| [3.7](docs/agents/3-logs/3.7-training-logs.md) | Training logs are append-only and machine-readable; never overwritten. |
| [3.8](docs/agents/3-logs/3.8-optimization-records.md) | Official optimization records are stricter; nothing enters the README's record history without one. |
| [3.9](docs/agents/3-logs/3.9-references.md) | Reference entries: fields, status and topic values; cite only what was read or used. |

## 4. Training Experiment Workflow — [`docs/agents/4-workflow/`](docs/agents/4-workflow/)

| clause | covers |
| --- | --- |
| [4.1](docs/agents/4-workflow/4.1-stage-advancement.md) | Stage order; advance on a passed gate, a plateau or a logged approval; decide "ask first" or "act directly" before each stage. |
| [4.2](docs/agents/4-workflow/4.2-stage-0.md) | Stage 0: teacher signals for initialization; reasoning-oriented calibration; validation gate. |
| [4.3](docs/agents/4-workflow/4.3-stage-1.md) | Stage 1: projection and structural initialization; the forward baseline is resolved, never copied; one seed per condition by default; validation gate. |
| [4.4](docs/agents/4-workflow/4.4-stage-2.md) | Stage 2: offline data organised by capability role; reasoning-transfer priority; teacher-native targets; validation gate. |
| [4.5](docs/agents/4-workflow/4.5-stage-3.md) | Stage 3: student recovery; usable rollout is primary, correctness secondary, teacher-forced metrics diagnostic; thresholds registered prospectively; validation gate. |
| [4.6](docs/agents/4-workflow/4.6-stage-4.md) | Stage 4: online rollout data from an isolated, efficient rollout service; policy mismatch is measured and corrected; how engines are benchmarked. |
| [4.7](docs/agents/4-workflow/4.7-stage-5.md) | Stage 5: on-policy distillation; the objective is recorded and its alignment tax reported; validation gate. |
| [4.8](docs/agents/4-workflow/4.8-stage-6.md) | Stage 6: recurrent depth from a Stage-5 model; not started; what its design must decide before a first run. |
| [Deployment validation](docs/agents/4-workflow/deployment-validation.md) | An engineering duty at any stage before a release or a runtime claim; the gate to release. |
