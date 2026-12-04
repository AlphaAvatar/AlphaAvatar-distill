# 3. Project Development and Maintenance Log Requirements

> Agent contract, section 3. Indexed by [`AGENTS.md`](../../AGENTS.md), which lists every clause and when to read it.

## 3.1 Logs are project memory

Logs are the shared memory for humans and agents. Once logs exist, agents should use them instead of relying on chat history.

The log system should let a new agent quickly answer:

- What is the current project status?
- What files exist and why?
- What models are supported?
- What experiments have been run?
- What stage is each model in?
- What failed recently?
- What did earlier failures in this stage teach (3.10)?
- What is the current best reproducible result?
- What should be tried next?

## 3.2 Log directory creation policy

Do not create a log directory at bootstrap unless the current task needs it.

When the first meaningful code or experiment session begins, the agent should create a minimal log area.

The log area may eventually contain:

- current project state;
- supported model list;
- decision records;
- experiment logs;
- training logs;
- optimization record logs;
- artifact manifests;
- experience records: failure lessons by stage, `logs/experiences/stage-<id>/` (3.10).

Create only the logs needed by the current milestone.

**The structured layout is the STANDING rule, not a proposal:**

```text
logs/stages/stage-<id>/<experiment>/...
```

with a README or index at the relevant experiment and stage level. Keep
monitoring it; do **not** redesign the logging system again. A new experiment
adds a row to the stage attribution and gets its directory from the same
layout helper every other experiment uses.

**Budget records belong to their experiment** (maintainer decision
2026-12-02). Grants and issued authorizations, applications and forecasts,
the provider snapshots an experiment fetches or settles, its reconciliations
and audits, and its decision records live in
`logs/stages/stage-<id>/<experiment>/budget/` (`approvals/`, `applications/`,
`provider/`, `reconciliations/`, `audits/`, `decisions.md`; a stage-neutral
validation uses its own `logs/shared/validations/<name>/budget/`).
`scripts/shared/budget_records.py` is the one place that says where they are;
code finds grants, snapshots and reconciliations through it, never by a
hard-coded directory. A run's cost stays in its own `closeout/` and is never
copied into a second editable ledger. `logs/budget.md` is the root index,
rendered from those sources (`render_budget_index.py`); it authorizes nothing
and no issuer reads a figure from it. An account-wide provider snapshot is
kept once, by the experiment that fetched it; other experiments cite it, and a
pod no run record created stays unattributed. `logs/budget/` was dissolved on
2026-12-02 and is never recreated; a record written before then keeps the path
it names, and `logs/index.json :: historical_paths` resolves it.

## 3.3 Current state log

Once the first meaningful implementation or experiment session begins, maintain a single current-state file at:

```text
logs/state/current.md
```

`STATE.md` is the canonical handoff document for the repository. It should allow a new human or coding agent to continue the project without relying on chat history.

It is a living snapshot of the current repository state, not an append-only operation history. Update or replace stale information instead of accumulating outdated session notes. Historical decisions, experiments, training events, and optimization records should be stored in their dedicated logs and linked from `STATE.md` when relevant.

The file should clearly distinguish between:

* implemented but not verified;
* verified on a toy or smoke-test path;
* verified on the real model or dataset;
* planned but not implemented;
* blocked or waiting for user approval;
* failed or intentionally abandoned.

`STATE.md` should include, when applicable:

* last updated date and time, including timezone;
* current branch, commit, and whether the working tree is dirty;
* concise current project status;
* active teacher, student target, model recipe, and training stage;
* current environment and important hardware constraints;
* existing directories and important files, including why they exist;
* latest known working command;
* latest successful verification and its scope;
* latest failure or unresolved issue;
* generated artifacts and whether they are tracked, ignored, or stored externally;
* ordered next actions;
* decisions or approvals currently required from the user;
* links to relevant experiment logs, decision records, manifests, or training logs.

Update `logs/state/current.md`:

* after meaningful implementation, experiment, environment, dependency, model, or repository-structure changes;
* after a stage passes, fails, pauses, or changes status;
* after discovering or resolving a significant bug;
* before ending or interrupting a nontrivial work session;
* before handing the repository to another agent.

Do not record speculative results as facts. Explicitly state when a real run, test, dataset download, checkpoint creation, or evaluation has not occurred.

Keep `STATE.md` concise enough to scan quickly. Detailed commands, metrics, hypotheses, and run histories belong in experiment or training logs rather than being duplicated here.

## 3.4 Supported models log

When model recipes exist, maintain a supported model log.

It should include:

| Model | Teacher | Student target | Status | Stages passed | Best checkpoint | Notes |
| --- | --- | --- | --- | --- | --- | --- |

Allowed status values should include:

- planned;
- scaffolded;
- init-ready;
- stage0-running;
- stage0-passed;
- stage1-passed;
- stage2-passed;
- stage3-passed;
- stage4-passed;
- stage5-passed;
- stage6-passed;
- released;
- paused;
- failed.

`stage6-passed` means the Stage 6 in force when it was recorded: deployment
validation before 2026-11-13, recurrent depth after (4.8). `released` requires
deployment validation whatever stage a model reached.

Do not list unsupported or imaginary models as supported.

## 3.5 Decision records

Important technical decisions should be logged.

Decision records should include:

```markdown
## YYYY-MM-DD — Decision title

- Context:
- Decision:
- Alternatives considered:
- Expected upside:
- Risks:
- Revisit when:
```

Use decision records for:

- architecture changes;
- benchmark rules;
- data mixture changes;
- initialization recipe changes;
- training stage changes;
- quantization policy changes;
- infrastructure choices;
- public release decisions.

## 3.6 Experiment logs

Every nontrivial training, initialization, evaluation, or ablation run should have an experiment log.

A useful experiment log should include:

- date;
- human or agent;
- git commit;
- objective;
- hypothesis;
- teacher;
- student;
- stage;
- hardware;
- budget;
- command;
- config;
- data manifest;
- result;
- verdict;
- next action;
- resume instructions if interrupted.

The log should be enough for another agent to reproduce, resume, or intentionally discard the run.

## 3.7 Training logs

Training logs should be append-only and machine-readable when possible.

A training event may include:

```json
{"time":"2026-07-06T12:00:00Z","step":100,"stage":"stage2_ffn_recovery","loss":1.234,"lr":0.0003,"tokens":1048576,"gpu_mem_gb":21.4}
```

Useful event categories include:

- run_start;
- config_loaded;
- dataset_loaded;
- teacher_loaded;
- student_loaded;
- init_complete;
- train_step;
- eval_start;
- eval_result;
- checkpoint_saved;
- resume_loaded;
- run_end;
- error.

Training logs should support recovery and later analysis. Do not overwrite logs from previous runs.

## 3.8 Optimization record logs

Official optimization records should be stricter than ordinary experiments.

An official record should include:

- exact commit;
- exact command;
- hardware;
- environment;
- dataset and tokenizer hashes;
- teacher checkpoint revision;
- student config hash;
- initialization recipe hash;
- training budget;
- metrics log;
- final evaluation report;
- artifact manifest;
- maintainer approval.

A result should not enter README Optim record history unless the corresponding reproducible record exists.

## 3.9 Research references and reading queue

The project should maintain a place where humans and agents can add papers, repositories, docs, blog posts, benchmark reports, kernel notes, and implementation references that may be useful for future work.

At bootstrap, this can live in the `README.md` References section. Once the project grows, agents may create a dedicated references log only when needed.

A reference entry should include:

* title;
* authors or organization;
* year or date;
* link;
* topic area;
* why it is relevant;
* whether it has been used, rejected, or is only queued for future reading;
* related project stage, if any;
* related experiment log or decision record, if any.

Suggested status values:

* `queued`;
* `reading`;
* `used`;
* `partially-used`;
* `rejected`;
* `superseded`.

Suggested topic values:

* `initialization`;
* `activation-pca`;
* `svd-compression`;
* `ffn-pruning`;
* `depth-compression`;
* `distillation`;
* `offline-data`;
* `on-policy`;
* `dpo-sdpo`;
* `rollout`;
* `quantization`;
* `kernel`;
* `distributed-training`;
* `evaluation`;
* `runtime-deployment`;
* `agent-research`.

Agents may add references when they actually use them or when a human explicitly provides them as useful reading material. Do not add large fake bibliographies. Do not cite sources that were not read or used.

When a reference directly affects code, training design, evaluation rules, or public claims, the agent should also update the relevant decision record or experiment log.

## 3.10 Experience records

Maintainer decision 2026-12-05. `logs/experiences/` holds what failures taught. Each entry is a lesson that carries
beyond the run that failed to other experiments of the same stage, with the reflection on why the failure got
through. It is split by stage:

```text
logs/experiences/
├── README.md               the layout and the entry template
└── stage-<id>/
    ├── README.md           the stage's entries by topic: lesson, date, status
    └── <topic>/            e.g. training, pods, data, evaluation, storage, records
        └── <lesson-slug>.md    one lesson per file
```

- **When to write.** At the closeout of a failed, repaired or abandoned run (P11), and after a near miss caught before
  it cost anything, whenever the cause or the repair applies to other experiments of the stage. The lesson must be a
  mechanism: a code path, a gate, an estimate, a transport or a protocol step. A failure with nothing to teach beyond
  its own run stays in that run's `closeout/diagnosis.md` only.
- **Where.** Under the stage the failure happened in, in a topic subdirectory. Choose the topic by the mechanism the
  lesson is about. Topics may be added, merged or renamed as the stage's lessons grow (maintainer, 2026-12-05).
  The `stage-<id>/` and `<topic>/` directories are created with their first entry (2.2). A lesson whose mechanism is not specific to the stage (pods, the relay, the provider) is still filed there,
  and its "applies to" line states the wider scope.
- **What an entry holds** (the template is in `logs/experiences/README.md`):
  - the lesson as its title;
  - the date (UTC) and a status: repaired (with the commit), open, or not changed (and why);
  - where it happened: the experiment and runs, linked to their diagnoses;
  - what it applies to;
  - its cost;
  - what happened;
  - the cause, verified or labelled as a hypothesis (P14);
  - the lesson;
  - how to apply it;
  - the reflection: which assumption, estimate, gate or process step let the failure through, and what is done
    differently now.
- **One fact, one owner.** The run's diagnosis owns the facts. An entry summarizes them and links to it, and never
  becomes a second ledger of figures.
- **Living records.** Entries may be updated, replaced or deleted at any time, without asking (maintainer decision
  2026-12-05; P12's "deleting logs" does not cover this directory). The evidence an entry draws on stays in the runs'
  own records, which this does not touch.
  - A recurrence or a better understanding updates the existing entry; it does not add a second one.
  - An entry that is wrong, obsolete or absorbed by a better one is rewritten, replaced or deleted.
  - The stage's `README.md` is updated in the same commit.
- **Read before.** Before planning, pricing or launching work in a stage, read
  `logs/experiences/stage-<id>/README.md` and the entries that bear on the work.
