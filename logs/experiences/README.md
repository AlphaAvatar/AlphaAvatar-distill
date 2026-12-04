# logs/experiences

What failures taught: lessons that carry beyond the run that failed to other experiments of the same stage, each
with the reflection on why the failure got through. The rules are [AGENTS.md 3.10](../../docs/agents/3-log-requirements.md#310-experience-records).

Before planning, pricing or launching work in a stage, read that stage's index and the entries that bear on the work.

| stage | index |
| --- | --- |
| Stage 1, projection and structural initialization | [`stage-1/`](stage-1/README.md) |

A stage directory is created with its first entry. Entries are living records: update, replace or delete one at any
time, and keep the stage index in step in the same commit. The facts stay in each run's own diagnosis.

## Layout

```
logs/experiences/
├── README.md               this file: layout and entry template
└── stage-<id>/
    ├── README.md           the stage's entries by topic: lesson, date, status
    └── <topic>/            e.g. training, pods, data, evaluation, storage, records
        └── <lesson-slug>.md    one lesson per file
```

Topics are chosen by whoever writes the entry and may be added, merged or renamed as the stage's lessons grow; a topic
directory is created with its first entry.

## Entry template

```markdown
# <the lesson, stated as a rule>

- **Date:** YYYY-MM-DD (UTC) of the failure; later recurrences are added under "Where"
- **Status:** repaired (commit) | open | not changed (why)
- **Where:** experiment, run ids, each linked to its `closeout/diagnosis.md`
- **Applies to:** the experiments, code paths and session kinds of this stage it bears on (and wider scope, if any)
- **Cost:** what the failure cost, from the runs' closeouts

## What happened
A few lines. The run's diagnosis owns the facts; link it, do not restate it.

## Cause
The verified mechanism, or a labelled hypothesis (P14).

## Lesson
The rule that generalizes.

## How to apply
The check, step or bound that prevents it next time, and where it lives in code if it does.

## Reflection
Which assumption, estimate, gate or process step let it through, and what is done differently now.
```
