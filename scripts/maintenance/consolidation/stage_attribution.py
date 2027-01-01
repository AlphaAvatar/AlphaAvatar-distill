#!/usr/bin/env python3
"""Which pipeline stage each experiment belongs to, and the evidence for it.

    PYTHONPATH=src python scripts/maintenance/consolidation/stage_attribution.py
    PYTHONPATH=src python scripts/maintenance/consolidation/stage_attribution.py --json
    PYTHONPATH=src python scripts/maintenance/consolidation/stage_attribution.py --write

`--write` regenerates `logs/stages/index.json`, the machine-readable stage index
every stage README and `logs/README.md` is rendered from. There is no second,
hand-maintained stage table anywhere.

It states a **current** fact — which stage an experiment belongs to — not the
history of how the tree came to hold it. Where an object used to live is git's
to answer, and the few old paths current tooling must still resolve are a flat
table in `logs/index.json`.

WHAT THIS FILE IS
-----------------
A curated inventory whose every claim is **checked**, not a heuristic. Each row
names concrete repository objects, and `verify()` asserts that each one exists
and that each quoted field really says what the row claims. A row that drifts
from the repository fails loudly instead of quietly becoming fiction.

THE CLASSIFICATION RULES, applied uniformly
-------------------------------------------
Not every directory under `configs/stage<N>/` is an experiment, and not every
experiment has a directory. The kinds are:

* ``experiment`` — its own question, its own result, its own record. This is
  what a stage README lists.
* ``arm`` — a configured variant *inside* one experiment: `e8a` is arm A of
  `e8` (`configs/stages/stage-3/e8/arms.json`), and `sa`/`sb` are seed arms. Filed with
  its experiment; never counted as an experiment.
* ``protocol`` — a named training recipe established by one experiment and
  reused by later ones. `p2` is both: the experiment P2-ceheavy established it,
  and `e4`/`e6b` are *different* experiments that reuse it at other rungs.
* ``pipeline-activity`` — the stage's own production work, not a study of it:
  Stage-0 activation collection, the Stage-1 structural init, the Stage-2
  mixture builds, the Stage-3 baseline recovery runs.
* ``engineering-measurement`` — a paid runtime/cost measurement supporting a
  stage's work, which registers `scientific_use: false`.
* ``alias`` — a name for checkpoints that already existed. `P1` retrains
  nothing, so it is not an experiment.
* ``stage-neutral`` — infrastructure owned by no stage.

SUBJECT vs INSTRUMENT — why every autoinit experiment is Stage 1
-----------------------------------------------------------------
Every autoinit experiment touches two stages: it reads a Stage-1 checkpoint and
measures candidates with a Stage-3 recovery battery. Read naively that is
"cross-stage", and it would be wrong — the repository has already settled the
question in a declaration. **`phase_c1` declares `stage_id: "1"`** while doing
exactly that: it selects a Stage-1 initialization operator and measures it with
Stage-3 recovery probes.

The probe is the *instrument*, not the subject. An experiment whose product is a
Stage-1 initialization decision is Stage 1 however it measures; an experiment
whose product is a recovered checkpoint is Stage 3 however it was initialized.
The rule is applied to the one experiment that declares its own stage too, so
declaration and lineage agree on C1 — which is what makes the rule checkable
rather than convenient.

That agreement calibrates the rule; it does **not** attribute the others. Each
autoinit experiment carries its own evidence chain below, naming its own
preregistration, its own subject and its own product. None of them is filed as
Stage 1 because it belongs to the autoinit family.

`cross-stage` MEANS SOMETHING
------------------------------
It means *this experiment genuinely takes several pipeline stages as its
subject*. It does not mean "no `stage_id` field was found". Using it for the
second is how six historical experiments once landed in a bucket that explained
nothing. When no repository fact decides an experiment, this file reports it
``unresolved`` — a finding to go and settle, never a shelf.

SCOPE
-----
Rows cover named experiments, pipeline activities and measurements that exist as
repository objects at HEAD — a config, a log directory, an artifact run
directory, or a numbered section of the historical experiment index. Supporting
assets (evaluation batteries, corpora, calibration sets, smoke runs, probes) are
inputs to experiments, not experiments, and are not enumerated here.
"""
from __future__ import annotations

import argparse
import functools
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

STAGE_INDEX = "logs/stages/index.json"
SCHEMA = "aadistill.logs.stage_index/v1"

#: Stage 3's own historical experiment record. Its numbered sections are the
#: repository's record of what was run before the stage-first layout existed,
#: and several experiments have no other log material — which is why it is
#: retained under the stage that owns it rather than shelved.
INDEX = "logs/stages/stage-3/history/EXPERIMENTS.md"

#: Kinds that count as an experiment in the totals.
EXPERIMENT_KINDS = ("experiment",)


def E(path: str, says: str, **check) -> dict:
    """One piece of evidence: a repository path, and what it says.

    `check` may carry `field` (a dotted path into a JSON document) and `equals`
    (what it must read), which `verify()` enforces.
    """
    return {"path": path, "says": says, **check}


#: ===========================================================================
#: WHAT EACH STAGE IS
#: ===========================================================================
#: `logs/stages/` is the pipeline's stage-level entry point, not a container for
#: run logs. A stage that produced no experiment-run logs is not an empty stage:
#: Stage 0 collected the statistics Stage 1 initializes from, and Stage 2 built
#: the mixtures Stage 3 trains on. A README saying only "no logs yet" reports
#: the absence of one kind of material as the absence of the stage.
#:
#: These rows are the NAVIGATION layer. They say what a stage is for, what it
#: consumes, what it produces, and where its canonical material lives. They do
#: NOT restate revisions, sample counts, hashes, frozen identities or configs:
#: those belong to `configs/`, to the dataset manifests beside their data, and
#: to the artifact manifests, and a second copy here would be one more thing to
#: keep in sync. Every path cited is checked by `verify()`.
STAGES = [
    dict(
        stage_id="0",
        purpose=(
            "Collect the teacher signals a teacher-aware student "
            "initialization needs. Stage 0 trains nothing and produces no "
            "model — its product is statistics."),
        inputs=[
            "the teacher checkpoint `Qwen/Qwen3-4B-Thinking-2507`, pinned by "
            "revision in the collection config",
            "a small, deliberately diverse warm-up corpus — general text, "
            "instructions, grade-school math and short programs — so the "
            "statistics are not fitted to one distribution",
        ],
        data=[
            E("data/stages/stage-0/warmup/warmup_v1.jsonl",
              "the warm-up corpus itself: five families — FineWeb-Edu, "
              "Dolly-15k, GSM8K, MBPP and a small project-authored set — "
              "deduplicated on content hash"),
            E("data/stages/stage-0/warmup/warmup_v1.manifest.json",
              "owns the per-source dataset id, revision, license, sample count "
              "and output hash. Read it rather than this page for any number"),
            E("data/stages/stage-0/warmup/holdout_v1.jsonl",
              "held-out FineWeb-Edu documents, disjoint from the warm-up "
              "corpus, kept for the Stage-1 perplexity gate"),
        ],
        execution=[
            "the teacher runs in BF16 at a 1024-token sequence length, under a "
            "logged activation-cache budget",
            "the collector caches streaming **sufficient statistics**, not raw "
            "activations (decision 2026-07-12) — which is why a cache of this "
            "size can stand in for a corpus pass",
        ],
        outputs=[
            E("artifacts/stages/stage-0/qwen3_4b_thinking_v1",
              "the statistics cache Stage 1 initializes from. Outside git; "
              "regenerable from the config and the corpus"),
        ],
        configs=[
            E("configs/stages/stage-0/qwen3_4b_thinking.json",
              "the collection recipe: teacher id and revision, dtype, sequence "
              "length, corpus and cache budget"),
            E("configs/stages/stage-0/qwen3_4b_thinking_v1.json",
              "the v1 recipe, which produced the cache now in use"),
        ],
        code=[
            E("scripts/shared/training/collect_stage0.py", "the collector"),
        ],
        status=(
            "**Complete.** The v0 cache was lost and v1 was regenerated; the "
            "initialization hash gate then passed, so the Stage-1 result is "
            "unchanged by the regeneration (decisions 2026-08-10). No "
            "experiment ran on top of the collection, so there are no "
            "experiment-run logs — and none are invented."),
    ),
    dict(
        stage_id="1",
        purpose=(
            "Build a complete student checkpoint from teacher structure and "
            "teacher activations instead of random weights, and decide which "
            "initialization operators and operator order to use."),
        inputs=[
            "Stage 0's statistics cache, named by the recipe as `stats_dir`",
            "the same pinned teacher checkpoint",
            "a declared student geometry — 1024 hidden, 28 layers, FFN 3072, "
            "16 query and 8 key/value heads, tied embeddings — which the "
            "recipe states and this page does not own",
        ],
        data=[
            E("data/stages/stage-0/warmup/holdout_v1.manifest.json",
              'purpose: "Held-out perplexity eval for Stage 1 gate"; the gate '
              "compares the initialized student against a random baseline"),
        ],
        execution=[
            "embedding and lm-head by activation PCA, attention by sandwich "
            "initialization, FFN width by activation-importance selection and "
            "depth by a teacher-span map — the recipe is the source of truth "
            "for which operators a given checkpoint used",
            "the initialization is deterministic from its config and seed, "
            "which is what lets a regenerated Stage-0 cache be checked by hash "
            "rather than by rerunning the comparison",
        ],
        outputs=[
            E("artifacts/stages/stage-1/qwen3_0p6b_init_v0",
              "the pinned init checkpoint every Stage-3 recovery run forks "
              "from, plus the random baseline saved beside it for comparison"),
            E("artifacts/stages/stage-1/state_eval_v1",
              "the state-evaluation suite the AutoInitializer search scores "
              "candidate initializations with"),
            E("artifacts/stages/stage-1/e8_contribution_init_v1",
              "the contribution-guided depth variant, built for E8"),
        ],
        configs=[
            E("configs/stages/stage-1/qwen3_0p6b_from_4b_thinking.json",
              "the canonical initialization recipe"),
            E("configs/stages/stage-1/qwen3_0p6b_from_4b_thinking_contribution.json",
              "the contribution-guided depth variant E8 initialized from"),
        ],
        code=[],
        status=(
            "**Complete for the canonical recipe; the operator search is the "
            "open work.** `qwen3_0p6b_init_v0` exists and is pinned. Phase A "
            "ended `unresolved_equivalence` with no winner; Phase B resolved "
            "one, but by a margin its own record puts at about 3.6% of a "
            "single correct answer, and its winner is not distinguishable from "
            "Phase A's leader. Phase C1 — the ATTENTION isolation that would "
            "give the first operator-level causal claim — is authorized and "
            "has never been executed. The figures are in "
            "`logs/state/experiment_index.md`, which owns them."),
    ),
    dict(
        stage_id="2",
        purpose=(
            "Prepare the offline data the initialized student is taught with. "
            "**The product of this stage is data.** It trains nothing, and no "
            "training run is invented to make the log tree look symmetrical."),
        inputs=[
            "public instruction, QA, tool-calling, code, math and long-context "
            "datasets, each pinned by revision in the manifest",
            "no teacher-generated targets in v0 or v1 — the manifest records "
            "that explicitly; the teacher-generated corpus is a separate pilot",
        ],
        data=[
            E("data/stages/stage-2/stage2/stage2_offline_v0.manifest.json",
              "mixture v0: the first grouped build, from public sources only"),
            E("data/stages/stage-2/stage2_v1/stage2_offline_v1.manifest.json",
              "mixture v1: the approved ~4.5x train scale-up for data-limited "
              "Stage-3 recovery. The current mixture"),
            E("data/stages/stage-3/stage3_pilot/manifest.json",
              "the teacher-generated pilot: a control/treatment 2x2 over one "
              "shared accepted prompt subset, which is what Stage 3 actually "
              "trains on today"),
        ],
        groups=[
            ("instruction", "general instruction following"),
            ("rag_evidence", "answering from supplied evidence"),
            ("multihop_qa", "questions needing more than one hop"),
            ("tool_calling", "structured / function-call outputs"),
            ("refusal_uncertainty", "unanswerable and under-specified prompts"),
            ("code_math", "programs and grade-school to competition math"),
            ("short_realtime", "short conversational turns"),
            ("long_context", "long documents"),
        ],
        splits=[
            "**train** — what recovery optimizes on",
            "**val** — held out from train, for in-training validation",
            "**calib** — a small per-group sample reserved for calibration and "
            "quantization-sensitivity work, never trained on",
        ],
        sources=[
            "OpenAssistant oasst2, smol-smoltalk, everyday-conversations "
            "(instruction, short_realtime)",
            "SQuAD v2 (rag_evidence, refusal_uncertainty), HotpotQA "
            "(multihop_qa)",
            "Glaive function-calling v2 and xLAM function-calling 60k "
            "(tool_calling)",
            "GSM8K, OpenMathInstruct-2, Magicoder-OSS-Instruct (code_math)",
            "FineWeb-Edu (long_context)",
        ],
        execution=[],
        outputs=[
            E("data/stages/stage-2/stage2_v1",
              "the v1 mixture on disk: `train/`, `val/` and `calib/` per group. "
              "Untracked; rebuildable from the manifest and its builder"),
        ],
        code=[
            E("scripts/shared/data/build_stage2_v0.py", "the v0 builder"),
            E("scripts/shared/data/build_stage2_v1.py", "the v1 builder"),
            E("scripts/shared/data/build_stage3_pilot.py",
              "the teacher-target pilot builder"),
        ],
        status=(
            "**Complete — v0 and v1 built, and the teacher-target pilot "
            "exists.** Every group's dataset revision, license, sample count "
            "and content hash is owned by the manifests above; the split rule "
            "and the deduplication and holdout-exclusion rules are recorded "
            "there too. Which groups a given recipe should actually train on "
            "is a capability-scope decision (AGENTS.md P3, P10.1), not a "
            "completeness checklist — a group existing here does not mean it "
            "enters a mixture."),
    ),
    dict(
        stage_id="3",
        purpose=(
            "Recover the structurally initialized student offline — repair the "
            "damage compression did — until it can produce usable autonomous "
            "rollouts, which is what Stage 4/5 on-policy work needs from it."),
        inputs=[
            "the pinned Stage-1 init checkpoint "
            "`artifacts/stages/stage-1/qwen3_0p6b_init_v0/checkpoint`, which every arm "
            "forks from so that arms differ only in what is under test",
            "the same pinned teacher, loaded to produce KD targets rather than "
            "to be imitated wholesale",
            "Stage-2 data: today the teacher-target pilot corpus, with the "
            "public mixtures behind it",
        ],
        data=[
            E("data/stages/stage-3/stage3_pilot/manifest.json",
              "the recovery corpus in use: control and treatment arms over one "
              "shared accepted prompt subset, grouped code_math / multihop_qa "
              "/ rag_evidence, with per-arm token and packing statistics"),
            E("data/stages/stage-3/stage3_pilot/treatment",
              "the treatment arm the canonical config points at by default"),
            E("data/eval-set/eval-set-1/stage3_capability_846/eval_behavior_v0",
              "the behaviour evaluation set the stage is judged on — "
              "autonomous rollout, not held-out loss"),
        ],
        execution=[
            "a run differs from the canonical config only in `data_dir` — the "
            "token-ladder subset it trains on — and in `schedule.total_steps`. "
            "That is what makes the rungs comparable",
            "best-fit packing at an 8192-token block length with gradient "
            "checkpointing; FP32 master weights under BF16 autocast",
            "a combined CE + top-k KD objective; the weights, the KD scope and "
            "the trainable-parameter patterns are declared per config, and "
            "swapping them is what several experiments below are about",
        ],
        outputs=[
            "recovered checkpoints under `artifacts/stages/stage-3/<run_name>/`, each "
            "with its own run manifest. Outside git; the checkpoint registry "
            "and the tombstones record which still exist and what was frozen "
            "before any were deleted",
        ],
        configs=[
            E("configs/stages/stage-3/recovery.json",
              "the canonical recovery config, runnable as committed. Its "
              "`_purpose` states the contract every arm keeps: a run differs "
              "from it only in `data_dir` and `schedule.total_steps`",
              field="stage", equals="stage3_recovery"),
        ],
        code=[],
        status=(
            "**The stage where the open problem lives.** Recovery reliably "
            "restores autonomous *stability* — the student terminates, stays "
            "in protocol and stops degenerating — and eleven interventions "
            "have not moved reasoning *correctness*. Scale, objective weights, "
            "attention restriction, prefix conditioning and extra general-text "
            "KD have all been tested; the conclusions and the ones they do "
            "**not** support are in `logs/state/experiment_index.md`."),
    ),
]


#: ---------------------------------------------------------------------------
#: STAGE 0 -- initialization warm-up collection (AGENTS.md 4.2)
#: ---------------------------------------------------------------------------
STAGE_0 = [
    dict(
        id="stage0_activation_collection",
        kind="pipeline-activity",
        stage_id="0",
        status="complete",
        title="Teacher activation / statistics collection for student initialization",
        canonical_config="configs/stages/stage-0/qwen3_4b_thinking.json",
        evidence=[
            E("configs/stages/stage-0/qwen3_4b_thinking.json",
              'declares stage "stage0_init_warmup_collection"',
              field="stage", equals="stage0_init_warmup_collection"),
            E("configs/stages/stage-0/qwen3_4b_thinking_v1.json",
              "the v1 collection config, after the cache-loss regeneration"),
            E("scripts/shared/training/collect_stage0.py", "the collector"),
            E("data/stages/stage-0/warmup/warmup_v1.manifest.json",
              'purpose: "Stage 0 initialization warm-up statistics (not training data)"'),
            E("artifacts/stages/stage-0/qwen3_4b_thinking_v1",
              "the regenerated cache this stage produced"),
        ],
        external_material=[
            "configs/stages/stage-0/ — collection configs (source of truth; not copied here)",
            "data/stages/stage-0/warmup/ — dataset and manifests, beside the data they describe",
            "artifacts/stages/stage-0/ — the activation cache itself, outside git",
        ],
        decisions=[
            "logs/stages/stage-0/history/decisions.md — 2026-07-12: Stage 0 caches streaming "
            "sufficient statistics, not raw activations",
            "logs/stages/stage-3/e8/budget/decisions.md — 2026-08-10: the Stage 0 activation cache "
            "was lost; regenerate it and prove the initialization is unchanged",
            "logs/stages/stage-3/e8/budget/decisions.md — 2026-08-10: RESOLVED, the Stage 0 / "
            "initialization hash gate passed",
        ],
        canonical_log_destination=None,
        classification_reason=(
            "Pipeline production work, not a study: it collects the teacher "
            "signals Stage 1 initializes from. It has configs, a collector, a "
            "dataset manifest and an artifact, and no experiment-run logs — so "
            "the stage is represented by a README, and no run, experiment or "
            "manifest is invented to fill it."),
    ),
]

#: ---------------------------------------------------------------------------
#: STAGE 1 -- projection and structural initialization (AGENTS.md 4.3)
#: ---------------------------------------------------------------------------
STAGE_1 = [
    dict(
        id="stage1_structural_init",
        kind="pipeline-activity",
        stage_id="1",
        status="complete",
        title="PCA / sandwich structural initialization of the 0.6B student",
        canonical_config="configs/stages/stage-1/qwen3_0p6b_from_4b_thinking.json",
        evidence=[
            E("configs/stages/stage-1/qwen3_0p6b_from_4b_thinking.json",
              "the initialization recipe"),
            E("configs/stages/stage-1/qwen3_0p6b_from_4b_thinking_contribution.json",
              "the contribution-guided depth variant E8 initialized from"),
            E("artifacts/stages/stage-1/qwen3_0p6b_init_v0",
              "the pinned init checkpoint every recovery run forks from"),
            E("data/stages/stage-0/warmup/holdout_v1.manifest.json",
              'purpose: "Held-out perplexity eval for Stage 1 gate"'),
        ],
        external_material=[
            "configs/stages/stage-1/ — initialization recipes",
            "artifacts/stages/stage-1/ — init checkpoints and the state-eval suite",
        ],
        decisions=[],
        canonical_log_destination=None,
        classification_reason=(
            "The stage's own production work: it builds the student checkpoint. "
            "Its gate result (holdout NLL 11.748 vs 12.13 random) is recorded in "
            f"{INDEX} §2. No experiment-run logs of its own."),
    ),
    dict(
        id="phase_a",
        kind="experiment",
        stage_id="1",
        status="complete",
        title="AutoInitializer Phase A — greedy search over initialization operator paths",
        canonical_config="configs/stages/stage-1/source_sets.json",
        evidence=[
            E("logs/stages/stage-1/phase_a/plans/autoinit_phase_a_preregistration.json",
              "its subject is `target_architecture` — the student spec being "
              "initialized — searched over a `search_space` of DEPTH, WIDTH, FFN "
              "and ATTENTION structural operators plus "
              "`composite.stage1_sandwich_v0`. Those are the Stage-1 operators of "
              "AGENTS.md 4.3, and its product is which operator path to use"),
            E("configs/stages/stage-1/phase_a/recovery_policy.json",
              "the recovery battery it scores candidates with — the INSTRUMENT; "
              "the search does not produce a recovered checkpoint"),
            E("artifacts/stages/stage-1/state_eval_v1",
              "the Stage-1 state-evaluation suite named by the preregistration"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/phase_a",
        classification_reason=(
            "Its own preregistration names a student architecture and a space of "
            "structural initialization operators. Subject and product are both "
            "Stage 1; the stage-3 battery is how it measures."),
    ),
    dict(
        id="phase_b",
        kind="experiment",
        stage_id="1",
        status="complete",
        title="AutoInitializer Phase B — does the preferred composition change with the calibration distribution?",
        canonical_config=None,
        evidence=[
            E("logs/stages/stage-1/phase_b/plans/autoinit_phase_b_preregistration.json",
              'hypothesis: "Does the AutoInitializer\'s preferred composition '
              'change when the calibration distribution changes? Phase A searched '
              'one distribution, so its ranking is conditional on it." The '
              'subject is the initialization composition'),
            E("logs/stages/stage-1/phase_b/analyses/autoinit_phase_b_session.json",
              "its own paid sessions, separate from Phase A's"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/phase_b",
        classification_reason=(
            "Its registered hypothesis is about the initialization composition's "
            "sensitivity to calibration data. A composition of initialization "
            "operators is a Stage-1 object."),
    ),
    dict(
        id="continuation_b",
        kind="experiment",
        stage_id="1",
        status="complete",
        title="Continuation B — resolving the Phase-B behavioural selection at rung 2",
        canonical_config=None,
        evidence=[
            E("logs/stages/stage-1/continuation_b/plans/autoinit_continuation_b_preregistration.json",
              "`stage1_evidence` is imported COMPLETE with a pinned selection "
              "digest, `no_search_guarantee` is registered, and the session "
              "resolves which initialization candidate wins"),
            E("logs/stages/stage-1/continuation_b/analyses/autoinit_continuation_b_session.json",
              "its own sessions"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/continuation_b",
        classification_reason=(
            "It imports Phase B's Stage-1 selection artifact and finishes that "
            "selection. Its product is a Stage-1 decision; it writes no recovered "
            "checkpoint."),
    ),
    dict(
        id="recovery_continuation",
        kind="experiment",
        stage_id="1",
        status="complete",
        title="Recovery continuation — finishing Phase A's search under the repaired harness",
        canonical_config=None,
        evidence=[
            E("logs/stages/stage-1/recovery_continuation/analyses/autoinit_recovery_continuation_session.json",
              "`stage1_source` and `selected_state_ids`: it continues the search "
              "over initialization states and selects among them"),
            E("logs/stages/stage-1/recovery_continuation/analyses/autoinit_recovery_search_v2_build.json",
              "the recovery battery build — the instrument it scores with"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/recovery_continuation",
        classification_reason=(
            "It continues Phase A's operator-path search and selects state ids. "
            "`trains_anything: true` describes its probes, which are the "
            "instrument; the product is the Stage-1 path selection."),
    ),
    dict(
        id="phase_c1",
        kind="experiment",
        stage_id="1",
        status="authorized — not launched",
        title="Phase C1 — fixed-path ATTENTION isolation",
        canonical_config="configs/stages/stage-1/phase_c1/authorization.json",
        evidence=[
            E("configs/stages/stage-1/phase_c1/authorization.json",
              'declares stage_id "1"', field="stage_id", equals="1"),
            E("logs/stages/stage-1/phase_c1/validations/cuda-stage-f",
              "its engineering validation, filed under the experiment it serves"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/phase_c1",
        classification_reason=(
            "The only experiment in the repository that declares its own stage. "
            "It also measures with stage-3 confirmation probes, which is what "
            "calibrates the subject-vs-instrument rule for the others."),
    ),
    dict(
        id="phase_c2_full_search",
        kind="experiment",
        stage_id="1",
        status="chain built — NOT AUTHORIZED, no grant approved",
        title="Phase C2 full joint re-search — all four operator kinds, Top-5",
        question=("After ATTENTION was promoted by C1, which JOINT assignment "
                  "of DEPTH, FFN, RESIDUAL_WIDTH and ATTENTION -- including "
                  "their order and each step's calibration mixture -- produces "
                  "the best initialization on the frozen state_eval metrics? "
                  "Search-1 could not answer it: it fixed three operators at "
                  "the incumbent's assignment and varied one, so an ATTENTION "
                  "change that moved the best DEPTH or WIDTH was invisible to "
                  "it. The answer is a preregistered Top-5 candidate set, not "
                  "an incumbent: which candidate becomes the incumbent is a "
                  "BEHAVIOURAL question a separate session asks."),
        canonical_config="configs/stages/stage-1/phase_c2_full_search/full_search_authorization.json",
        evidence=[
            E("configs/stages/stage-1/phase_c2_full_search/full_search_authorization.json",
              'declares stage_id "1"', field="stage_id", equals="1"),
            E("logs/stages/stage-1/phase_c2/plans/phase_c2_full_search_protocol.json",
              "the frozen protocol: the space, the ranking policy and what a "
              "Top-5 may be read as"),
            E("logs/stages/stage-1/phase_c2/plans/phase_c2_full_search_grant_proposal.json",
              "what a launch review reads. A PROPOSAL: it approves nothing and "
              "the issuer refuses it"),
            E("logs/stages/stage-1/phase_c2/validations/full-search-cuda/v1/closeout.json",
              "its engineering validation, filed under the experiment it serves"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/phase_c2_full_search",
        classification_reason=(
            "Stage 1 because it is an initialization search: it generates "
            "student states and ranks them on the frozen cheap state_eval "
            "metrics. It trains nothing and measures no behaviour, so it is a "
            "Stage-1 experiment whose instrument is not a Stage-3 probe. It is "
            "separate from `phase_c2` because Search-1's restricted space is a "
            "consumed, frozen measurement and this searches all four operator "
            "kinds jointly -- a different question with its own authorization "
            "type, so its runs do not sit among Search-1's attempts."),
    ),
    dict(
        id="phase_c2_replay",
        kind="experiment",
        stage_id="1",
        status=("built and gated — $4.77 all-in derived, inside the "
                "original $5.00; chain not yet consumed"),
        title=("Phase C2 replay-only artifact reconstruction — attempt 3's "
               "Top-5 checkpoints"),
        question=("Can the five checkpoints behind the frozen Top-5 be rebuilt "
                  "byte-for-byte from the committed evidence? The full joint "
                  "re-search committed its selection and then lost the weights "
                  "when the pod was torn down, so the ranking survives and the "
                  "artifacts it ranked do not. This session replays each "
                  "selected path with EVERY step pinned to the artifact digest "
                  "attempt 3 recorded, and either reproduces each leaf's exact "
                  "identity or stops. It decides nothing: no beam, no ranking, "
                  "no selection, no selection-bearing evaluation, no control "
                  "comparison and no behavioural work. A digest mismatch would "
                  "be a scientific finding, not a retryable engineering "
                  "failure."),
        canonical_config="configs/stages/stage-1/phase_c2_replay/c2_replay_artifacts.json",
        evidence=[
            E("logs/stages/stage-1/phase_c2_replay/plans/replay_requirement.json",
              "the derived money, corrected once and recording both figures",
              field="derived_all_in_usd", equals=4.77),
            E("logs/stages/stage-1/phase_c2_full_search/runs/attempt3/evidence/"
              "stage1_selection.json",
              "the frozen Top-5 this session reconstructs, named by its own "
              "commitment hash",
              field="selection_sha256",
              equals="7271091c91416b523865ea1320190e4a9ceafb97ecc68bc1b0e49f621573b673"),
            E("logs/stages/stage-1/phase_c2_replay/plans/leaf_destination_decision.md",
              "why the leaves go to the development host's store and not the "
              "hub, measured at the LFS batch endpoint for $0"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/phase_c2_replay",
        classification_reason=(
            "Stage 1 because it reconstructs Stage-1 initialization artifacts. "
            "It is separate from `phase_c2_full_search` because it is not an "
            "attempt of that search and must never be counted as one: the "
            "search is complete, its selection is frozen and accepted, and the "
            "review that authorized this work was explicit that there is no "
            "fourth Full Search attempt. It produces no ranking and no "
            "measurement of its own -- only the weights behind a decision that "
            "was already made."),
    ),
    dict(
        id="phase_c2_behavioural",
        kind="experiment",
        stage_id="1",
        status="PROPOSED — not authorized; no grant, readiness, authorization or bundle",
        title="Phase C2 behavioural selection — 12 probes over the frozen Top-5",
        question=("Does any of the five reconstructed Full-Search candidates "
                  "beat the behavioural incumbent B, and by enough to take its "
                  "place? Cheap-metric order is not behavioural order, so the "
                  "search's own ranking cannot promote anything. Six screening "
                  "probes rank the five candidates against B on one "
                  "preregistered seed; exactly one advances; six confirmation "
                  "probes test that one against B on three disjoint paired "
                  "seeds under C1's frozen decision rule. Only the "
                  "confirmation rung may name a C2 incumbent, and NO_GO and "
                  "INCONCLUSIVE are results."),
        canonical_config=("logs/stages/stage-1/phase_c2/plans/"
                          "phase_c2_full_search_protocol.json"),
        evidence=[
            E("logs/stages/stage-1/phase_c2_behavioural/plans/"
              "c2_behavioural_grant_proposal.json",
              "the proposal: protocol binding, candidate manifest, derived "
              "storage and derived money. Authorizes nothing",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/phase_c2/plans/"
              "phase_c2_full_search_protocol.json",
              "the frozen protocol whose behavioural_selection block is the "
              "science this session executes"),
            E("logs/stages/stage-1/phase_c2_replay/runs/attempt9/closeout/"
              "outcome.json",
              "the reconstruction that produced its five inputs"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/phase_c2_behavioural",
        classification_reason=(
            "Stage 1 because it selects a Stage-1 initialization, even though "
            "its instrument is a Stage-3 recovery probe. It is separate from "
            "`phase_c2_full_search` because the search ranks on frozen cheap "
            "metrics and explicitly cannot promote, and separate from "
            "`phase_c2_replay` because that reconstructed artifacts and "
            "decided nothing. This is the only experiment that may name a C2 "
            "incumbent."),
    ),
    dict(
        id="phase_c3",
        kind="experiment",
        stage_id="1",
        status="EXECUTED, NO RESULT — nine probes trained, none evaluated, none preserved",
        title="Phase C3 — ATTENTION causal-KL isolation, 3 arms x 3 seeds",
        question=("Does initializing ATTENTION with `attention.causal_kl_v1` "
                  "beat the incumbent `attention.activation_importance_v1` "
                  "after the same frozen 0.86M recovery? Three arms -- the "
                  "incumbent A, and causal-KL at two calibration protocols B1 "
                  "and B3 -- over three fresh paired seeds, each evaluated "
                  "once on `c1_confirmation_v1`. The primary contrast is A vs "
                  "B1; the B1/B3 comparison is secondary and names no winner."),
        canonical_config=("logs/stages/stage-1/phase_c3/plans/"
                          "c3_preregistration.json"),
        evidence=[
            E("logs/stages/stage-1/phase_c3/plans/c3_preregistration.json",
              "the frozen three-arm design: arms, seeds, recovery recipe, "
              "battery, estimands, bootstrap and decision rule",
              field="stage", equals="C3"),
            E("logs/stages/stage-1/phase_c3/runs/attempt66/closeout/outcome.json",
              "the formal attempt: all nine probes trained on L40S over 12.5 "
              "hours, stage H failed before evaluating any, and all nine "
              "checkpoints were refused by the durable backend for quota"),
            E("logs/stages/stage-1/phase_c3/runs/attempt66/evidence/"
              "c3_arm_identities.json",
              "the one scientific fact attempt66 established: the three "
              "initializations are distinct at full scale, so B3 cannot stand "
              "in for B1"),
            E("logs/maintenance/inventories/archival_retirement_20260930.json",
              "the storage retirement that made a fresh attempt possible, and "
              "the fresh-oid capacity measurement that proves it"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/phase_c3",
        classification_reason=(
            "Stage 1 because it decides a Stage-1 ATTENTION initialization, "
            "even though its instrument is a Stage-3 recovery probe -- the "
            "same reason `phase_c2_behavioural` is Stage 1. It was declared a "
            "stage AREA rather than an experiment while it held only "
            "engineering validations and no runs; that stopped being true once "
            "it acquired a frozen preregistration and a formal attempt, and "
            "the area declaration was why its README said `Runs: none "
            "recorded` beside seventy registered runs. The engineering "
            "validations filed beneath it keep their own rows and remain "
            "`engineering`: they train nothing and decide nothing."),
    ),
    dict(
        id="phase_a3",
        kind="experiment",
        stage_id="1",
        status="EXECUTING — one chain, no result yet",
        title="A3 — the ATTENTION calibration batching protocol, end to end",
        question=("Does running the incumbent "
                  "`attention.activation_importance_v1` at "
                  "`calibration_forward_batch_size=3` with "
                  "`calibration_batch_packing=length_sorted_v1` build the same "
                  "artifact as the bsz=1 incumbent, and if it does not, does "
                  "the artifact it DOES build recover to the same behaviour? "
                  "One treatment arm over attempt75's three control seeds, "
                  "each evaluated once on `c1_confirmation_v1`. An engineering "
                  "adoption study: it names no population-level "
                  "non-inferiority claim and inherits no runtime threshold."),
        canonical_config="logs/stages/stage-1/phase_c3/plans/a3_design.json",
        evidence=[
            E("logs/stages/stage-1/phase_c3/plans/a3_design.json",
              "the frozen design: one arm, three reused control seeds, the "
              "asymmetric digest gate, the six integrity stops and the seven "
              "things that are explicitly not stops. Its `design_sha256` is "
              "checked by the document's own self-hash and by the "
              "authorization that binds it, so it is not restated here",
              field="stage", equals="A3"),
            E("logs/stages/stage-1/phase_c3/plans/a3_pricing.json",
              "the chain priced as ONE shape, against four limits"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/phase_a3",
        classification_reason=(
            "Stage 1 because it decides how a Stage-1 ATTENTION "
            "initialization is MATERIALIZED, even though its instrument is a "
            "Stage-3 recovery probe -- the same reason `phase_c3` and "
            "`phase_c2_behavioural` are Stage 1. It is a separate experiment "
            "from `phase_c3` rather than one of its attempts: C3 is complete "
            "with a canonical NO_GO on a different question (which operator), "
            "and this asks about an execution protocol for the operator C3 "
            "left standing. It reuses C3 attempt75's three controls as "
            "evidence and retrains none of them."),
    ),
    dict(
        id="phase_d1_replay",
        kind="engineering",
        stage_id="1",
        status=("5 paid subruns, $1.5300 of $10.0000 after the 2026-10-07 "
                "ceiling amendment; the sixth is issued against the "
                "remainder, capped by the engineering allowance"),
        title=("D1 finalist rematerialization — the two quality-order "
               "finalists the search measured and did not retain"),
        question=(
            "Can the checkpoints behind D1's quality positions 2 and 4 be "
            "rebuilt byte-for-byte from the completed search's own evidence? "
            "The search ranked all twelve complete leaves and retained the "
            "four its Stage-D policy committed, which under lineage rotation "
            "were quality positions 1, 3, 5 and 11; the standing retention "
            "rule of 2026-10-07 makes the behavioural finalists positions 1 to "
            "4, and two of those were discarded with the pod. This session "
            "replays each of those two paths with every one of its four steps "
            "pinned to the artifact digest the search recorded, starting from "
            "the ROOT STATE derived from the search's own records, and either "
            "reproduces each leaf's exact identity or stops. It decides "
            "nothing: no beam, no ranking, no selection, no measurement and no "
            "behavioural work."),
        canonical_config="configs/stages/stage-1/phase_d1/d1_replay_artifacts.json",
        evidence=[
            E("logs/stages/stage-1/phase_d1/validations/"
              "finalist-rematerialization/v1/campaign.json",
              "cumulative cost across every resource and subrun; a rerun does "
              "not reset it, so the next attempt's ceiling is this ceiling "
              "minus the settled spend minus the teardown reserve -- and, "
              "since the 2026-10-07 amendment raised it above its own funding "
              "source, capped by the GPU engineering allowance as well",
              field="ceiling_usd", equals=10.0),
            E("logs/stages/stage-1/phase_d1/decisions/"
              "post_search_finalist_retention.json",
              "which two leaves this session rebuilds -- READ from the "
              "maintainer's retention decision, never recomputed, so a replay "
              "cannot quietly re-select"),
            E("logs/stages/stage-1/phase_d1_replay/runs/d1_replay_001/"
              "evidence/root_state_derivation.json",
              "the historical root state, derived from the execution mechanism "
              "and resolved against all eight recorded level-0 config "
              "identities at $0"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/phase_d1_replay",
        classification_reason=(
            "Stage 1 because it reconstructs Stage-1 initialization "
            "artifacts. `engineering`, not an experiment: it trains nothing, "
            "measures nothing and ranks nothing, which is why it is booked "
            "against the GPU engineering allowance rather than D1's formal "
            "sessions. It is SEPARATE from `phase_d1` and must never be "
            "counted as one of its attempts -- the search is complete, its "
            "ranking is frozen and accepted, and there is no fourth D1 search. "
            "It produces only the weights behind a decision already made."),
    ),
    dict(
        id="phase_d1",
        kind="experiment",
        stage_id="1",
        #: STABLE status only. Readiness is DYNAMIC and has one owner,
        #: `logs/stages/stage-1/phase_d1/current.json`, which derives it from
        #: the realized family, the blocker predicate and the maintainer
        #: pause. This string said "blocked on evidence and funding" for a
        #: month after the realized family closed the evidence blocker --
        #: because a hand-written status cannot notice -- and the 2026-10-09
        #: review found it contradicting D1's own current.json. The index owns
        #: ownership and navigation; it points at readiness.
        status=("COMPLETE / historical NO-GO 2026-10-12. D-series CLOSED "
                "2026-10-17; D1's method + scored_v1 SELECTED as the forward "
                "baseline (a selection, not a verdict: configs/shared/"
                "baselines/)"),
        title="D1 — target-aware search",
        question=("Does making structural scoring and global candidate "
                  "evaluation SUPERVISED-TARGET-AWARE produce a better "
                  "initialization than the incumbent full-sequence scoring, "
                  "under the same operator set, the same calibration data, the "
                  "same beam and the same recovery recipe? The four structural "
                  "implementations are frozen at the current best per kind, so "
                  "the scoring semantics are the only experimental variable. "
                  "The first of three global scoring/search experiments; D2 "
                  "and D3 are not started."),
        canonical_config="logs/stages/stage-1/phase_d1/plans/d1_design.json",
        evidence=[
            E("logs/stages/stage-1/phase_d1/plans/d1_design.json",
              "the derived protocol: the hypothesis, the two scoring policies "
              "and their hashes, the frozen operator set and its exclusions, "
              "the search space and its coverage, the behavioural design "
              "derived from the measured per-seed noise, the owed GPU "
              "validation, and all three blockers. Generated by "
              "scripts/stages/stage-1/phase_d1/write_d1_design.py, which derives rather than "
              "transcribes",
              #: The COUNT is derived in the writer, so this pins the list
              #: rather than the sentence. `equals` on the prose would go stale
              #: the next time a blocker opens or closes -- which is exactly
              #: what happened when the per-session ceiling became the third.
              #: The LIST has now been wrong in both directions -- it read two
              #: before the per-session ceiling appeared and three after the
              #: realized family closed the evidence one. What endures is that
              #: the design authorizes nothing, built family or not.
              field="_authorizes", equals="nothing"),
            #: HISTORICAL ANALYSIS, not a live blocker. It measured the
            #: ORIGINAL C1 prompt pool and found it exhausted; the realized
            #: D-series family then became the battery source and closed that
            #: blocker. The record says so itself (`record_role`,
            #: `live_state: false`, `superseded_for_readiness_by`), and this
            #: entry pins those fields so the index cannot reintroduce the
            #: exhausted pool as an active constraint.
            E("logs/stages/stage-1/phase_d1/analyses/d1_evidence_capacity.json",
              "how many further disjoint behavioural batteries the ORIGINAL "
              "C1 prompt pool supports: zero, which is why the D-series "
              "family was built. Historical; superseded for readiness by the "
              "realized family manifest",
              field="live_state", equals=False),
            E("logs/stages/stage-1/families/d_series/analyses/"
              "autoinit_d_series_family_manifest.json",
              "the realized battery family D1 actually consumes -- six roles "
              "over 42 item files -- which is the readiness authority the "
              "capacity analysis points at",
              field="family_id", equals="d_series_behavioural_v1"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/phase_d1",
        classification_reason=(
            "Stage 1 because it varies how a Stage-1 initialization is SCORED, "
            "even though its instrument is a Stage-3 recovery probe -- the "
            "same reason `phase_c3`, `phase_a3` and `phase_c2_behavioural` are "
            "Stage 1. It is not a per-operator isolation: the operator set is "
            "held frozen and the scoring semantics are the variable, which is "
            "why it is a separate experiment from the C-series rather than "
            "another of its rungs."),
    ),
    dict(
        id="phase_d2",
        kind="experiment",
        stage_id="1",
        status=("COMPLETE / NO_GO 2026-10-16 (search d2_search_20261015_051722, "
                "screening d2_screening_20261015_203346 advanced c4, shared "
                "confirmation d2_confirmation_20261016_105802 NO_GO). D-series "
                "CLOSED 2026-10-17; preregistration v3 approved 2026-10-14; "
                "versions 1-2 superseded before formal search"),
        title="D2 — teacher Top-K confidence x union Top-K KL search",
        question=("Under the capacity limit, does weighting each scored "
                  "position's root-reference union Top-K KL -- and the "
                  "structural operators' activation statistics -- by the "
                  "frozen original teacher's Top-200 + tail confidence "
                  "select a structural initialization that, after the frozen "
                  "recovery recipe, recovers more autonomous task correctness "
                  "than the standing incumbent B? Three declared changes from "
                  "D1 (DEPTH reference parent -> root, KL support teacher "
                  "Top-K -> teacher ∪ student Top-K, and the weighting); "
                  "operators, profiles, beam, seed and the shared behavioural "
                  "protocol are D1's."),
        canonical_config=("logs/stages/stage-1/phase_d2/plans/"
                          "d2_preregistration_v3.json"),
        evidence=[
            E("logs/stages/stage-1/phase_d2/runs/d2_search_20261015_051722/"
              "closeout/outcome.json",
              "the D2 v3 formal search closeout: 92/92 expansions, 12 complete "
              "leaves, the committed Top-4 with digests, products secured and "
              "re-identified, provider teardown, $5.5364 all-in",
              field="classification",
              equals=("COMPLETE FORMAL SEARCH: 92/92 expansions, 12 complete "
                      "leaves, Top-4 committed and secured")),
            E("logs/stages/stage-1/families/d_series/analyses/"
              "d2_search_evidence_review.md",
              "the D2 search evidence review: Top-4 and ranking evidence, raw "
              "vs weighted union KL, DEPTH reference attribution, beam "
              "trajectory and timing, the four budget limits, integrity, "
              "teardown and readiness for screening"),
            E("logs/stages/stage-1/phase_d2/runs/d2_search_20261015_051722/"
              "evidence/derived_evidence_erratum_v1.json",
              "erratum v1 to the search's derived evidence: one shared "
              "artifact (two state records), the mislabelled union-KL field, "
              "the cross-protocol proxy; raw records, ranking and digests "
              "unchanged",
              field="schema",
              equals="aadistill.phase_d2.derived_evidence_erratum/v1"),
            E("logs/stages/stage-1/phase_d2/runs/d2_search_20261015_051722/"
              "evidence/product_durability.json",
              "the committed Top-4 and the evidence archive verified at rest, "
              "persisted on the relay and restored byte-exactly into an "
              "independent directory",
              field="schema",
              equals="aadistill.phase_d2.product_durability/v1"),
            E("logs/stages/stage-1/phase_d2/analyses/d2_screening_inputs.json",
              "the screening rung's $0 input verification: the four "
              "initializations at all four identities, B's (and q2's) imported "
              "screening units re-hashed and re-scored byte-exactly, the "
              "contract hash", field="all_verified", equals=True),
            E("logs/stages/stage-1/phase_d2/plans/d2_screening_grant_proposal.json",
              "the D2 screening one-use authorization PROPOSAL: bound "
              "identities, the live-rate price, the four money conditions, "
              "the programme reservation and the grant template",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/families/d_series/analyses/"
              "d2_screening_readiness_review.md",
              "the D2 screening readiness review: executable commit, the "
              "frozen eight-probe plan, identity checks, B reuse, the session "
              "contract, durability and failure semantics, the re-derived "
              "cost and reservation, the proposal"),
            E("logs/stages/stage-1/phase_d2/plans/d2_preregistration_v3.json",
              "the versioned preregistration v3 (contract revision 8): "
              "objective, support and contract hashes, the three declared "
              "changes from D1, the frozen full scope, the versioned ranking "
              "identity, the teacher-confidence validity checks, retention "
              "Top-K, the shared behavioural rungs and the prerequisites. "
              "Generated by scripts/stages/stage-1/phase_d2/"
              "write_d2_preregistration.py",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/phase_d2/plans/d2_preregistration_v2.json",
              "preregistration v2 (the full-vocabulary teacher-confidence "
              "D2), kept with its science and hash intact and stamped "
              "superseded before formal search",
              field="status", equals=("SUPERSEDED BEFORE FORMAL SEARCH -- "
                                      "STAGE V ENGINEERING VALIDATION "
                                      "COMPLETED")),
            E("logs/stages/stage-1/phase_d2/plans/d2_preregistration_v1.json",
              "preregistration v1 (the student-uncertainty D2), kept with its "
              "science and hash intact and stamped superseded",
              field="status", equals="SUPERSEDED -- NEVER EXECUTED"),
            E("logs/stages/stage-1/families/d_series/validations/"
              "d2v3-gpu-validation/v1/plan.json",
              "version 3's minimal GPU validation (Stage W), revision 1, "
              "reusing Stage V's mechanisms: granted $1.22, executed once "
              "($0.2538), validation FAIL, closed, frozen",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/families/d_series/validations/"
              "d2v3-gpu-validation/v2/plan.json",
              "Stage W revision 2: the same steps with the corrected KL "
              "arithmetic gate (both partition KLs against float64 from one "
              "error budget, the float64 order, crossings within the "
              "combined bound) and the validity report's stated definition. "
              "Generated by scripts/stages/stage-1/phase_d2/"
              "d2v3_gpu_validation_plan.py",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/families/d_series/analyses/"
              "d2v3_stage_w_r2_evidence_review.md",
              "the Stage W revision 2 GPU evidence review: validation PASS "
              "with 0 KL anomalies, adopted; the literal rubric outcome, the "
              "descriptive science, the re-priced search and the programme "
              "reservation"),
            E("logs/stages/stage-1/families/d_series/analyses/"
              "d2v3_stage_w_evidence_review.md",
              "the Stage W GPU evidence review (version 3): the float32 "
              "bound-slack FAIL and its diagnosis, the five scientific "
              "questions, the price in force and the HOLD recommendation"),
            E("logs/stages/stage-1/families/d_series/analyses/"
              "d2v3_real_logits_check.json",
              "version 3's union-KL numerics on real logits at $0 (a stand-in "
              "checkpoint): bounds, retrieval, ties, union size, confidence "
              "range. Engineering evidence, not a D2 measurement",
              field="bounds.upper_violations_beyond_float32_slack", equals=0),
            E("logs/stages/stage-1/families/d_series/validations/"
              "d2-gpu-validation/v1/plan.json",
              "version 2's GPU validation plan (Stage V of "
              "topk_adoption_driver.py): executed, PASS, closed; its "
              "evidence stays version 2's and its mechanisms are reused",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/families/d_series/analyses/"
              "d2_stage_v_evidence_review.md",
              "the Stage V GPU evidence review (version 2): validation PASS, "
              "scored_v1 PASS, the teacher-confidence diagnostics that "
              "informed version 3"),
            E("logs/stages/stage-1/families/d_series/plans/"
              "d2_d3_objective_contract_v1.json",
              "the objective contract D2's preregistration reads its "
              "objective, support, scope, ranking identity and claim "
              "boundary from",
              field="d2.objective.objective_id",
              equals="objective.d2_teacher_topk_confidence_weighted_union_kl"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/phase_d2",
        classification_reason=(
            "Stage 1 for the reason D1 is: it varies how a Stage-1 "
            "initialization is SCORED, measured through a Stage-3 recovery "
            "probe. A separate experiment from D1 because its objective is a "
            "different estimand, not a rerun -- D1 is complete and its "
            "records are not edited."),
    ),
    dict(
        id="phase_d3",
        kind="experiment",
        stage_id="1",
        status=("COMPLETE 2026-10-17. Structural "
                "(d3_structural_20261017_083554): STRUCTURAL_CHANGE, admitted, "
                "$0.5571. Three probes (d3_probes_20261017_110022): closeout "
                "COMPLETE, INCONCLUSIVE vs q2 and vs B (exploratory), $5.0395. "
                "Replaces the cancelled, unexecuted student-confidence D3. "
                "D-series CLOSED 2026-10-17; both D3 grants closed unspent"),
        title="D3 — fixed-q2 DEPTH teacher-reference ablation",
        question=("Given D1-q2's exact structural path, does choosing the "
                  "DEPTH layers by minimizing KL against the original teacher "
                  "instead of the FFN-compressed parent give a better "
                  "initialization for downstream recovery? One declared "
                  "change: DEPTH's KL reference (kl_reference: "
                  "root_reference/v1); every operator, profile, position "
                  "policy, support, aggregation, geometry and tie-break is "
                  "q2's."),
        canonical_config=("logs/stages/stage-1/phase_d3/plans/"
                          "d3_registration_v1.json"),
        evidence=[
            E("logs/stages/stage-1/phase_d3/plans/d3_registration_v1.json",
              "the registration: the control (D1-q2 by state id and digest), "
              "the single-factor treatment and its derived identities, the "
              "structural outcome rule, the conditional three-probe rung and "
              "its exploratory classification rule, the claim boundary. "
              "Generated by scripts/stages/stage-1/phase_d3/"
              "write_d3_registration.py",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/phase_d3/plans/d3_control_q2.json",
              "the control as evidence: q2's four pinned steps and its DEPTH "
              "removal order, kept layers and every greedy round's "
              "parent-reference table, from the D1 search journal and "
              "checked against the committed replay plan",
              field="schema", equals="aadistill.phase_d3.control_record/v1"),
            E("logs/stages/stage-1/phase_d3/plans/"
              "d3_parent_reference_admission_v1.json",
              "the parent-reference comparability gate's tolerance and the "
              "GPU evidence it was fixed from before execution: q2's DEPTH "
              "repeated bit-identically, the root's DEPTH across the D1 and "
              "D2 searches, and every other round-0 table refused. Generated "
              "by scripts/stages/stage-1/phase_d3/write_d3_admission.py",
              field="schema",
              equals="aadistill.phase_d3.parent_reference_admission/v1"),
            E("logs/stages/stage-1/phase_d3/plans/d3_budget_v1.json",
              "the price: the structural session from q2's measured replay "
              "and search DEPTH, the probes as D2's shared confirmation "
              "session; the live limits; the old D3 reservation not "
              "transferred",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/phase_d3/runs/d3_probes_20261017_110022/"
              "evidence/d3_probes_comparison.json",
              "the three probes' exploratory comparison with q2 and B: "
              "verified units, deltas, intervals, seed signs, labels, "
              "per-set and per-domain profiles",
              field="schema",
              equals="aadistill.phase_d3.probes_exploratory_comparison/v1"),
            E("logs/stages/stage-1/phase_d3/analyses/d3_readiness_review.md",
              "the $0 readiness review: design and treatment identity, the "
              "core mechanism, outcomes, the conditional probes, price and "
              "proposal, provider readiness and what stays unauthorized"),
            E("logs/stages/stage-1/phase_d3/plans/d3_grant_proposal.json",
              "the PROPOSED grants: the structural envelope now, the "
              "conditional probes envelope after STRUCTURAL_CHANGE, and the "
              "funding amendment D3 needs",
              field="authorizes", equals="nothing"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/phase_d3",
        classification_reason=(
            "Stage 1 for the reason D1 and D2 are: it varies how a Stage-1 "
            "initialization is SELECTED -- here one operator's KL reference "
            "on a frozen path -- and measures the result through a Stage-3 "
            "recovery probe. A separate experiment from D2 because it is a "
            "single-factor fixed-path ablation, not a search, and a "
            "different estimand from the cancelled student-confidence D3."),
    ),
    dict(
        id="calibration_volume",
        kind="experiment",
        stage_id="0",
        status=("CLOSED 2026-10-21: EXECUTION COMPLETE / DOWNSTREAM REASONING "
                "FLOOR / VOLUME EFFECT ON REASONING NOT RESOLVED. Formal study "
                "d1/d2/d4 (one D1 full search and one fixed recovery each) and "
                "the Top-4 extension (24 students) measured on all of "
                "eval-set-1: fluid correct at most 3/570 static and 0/144 "
                "episodes, so every preregistered contrast sits at the floor; "
                "static usable 40.0-71.4%, moved more by the recovery seed than "
                "by the candidate. Volumes retired; budget reconciled against "
                "the provider's billing. Mixture ratio DEFERRED (never run)"),
        title="Stage-0 calibration volume dose-response (first Stage-0 study)",
        question=("With teacher, geometry, the forward-baseline method and the "
                  "recovery recipe fixed, does more independent, "
                  "capability-aligned Stage-0 calibration data stabilize the "
                  "AutoInitializer's structural selection (H1), improve the "
                  "recovered student's reasoning on unseen rule families "
                  "(H2), and saturate (H3)?"),
        canonical_config="configs/stages/stage-0/calibration_volume/pilot_design.json",
        evidence=[
            E("logs/stages/stage-0/calibration_volume/audit/data_audit.json",
              "the $0 audit of corpus_v2, the D1 profiles, state_eval@v1, the "
              "0.86M recovery rung and the historical batteries: "
              "independence, effective signal, length selection, quality, "
              "contamination",
              field="schema", equals="aadistill.stage0.calibration_data_audit/v1"),
            E("logs/stages/stage-0/calibration_volume/design/dev_analysis.json",
              "the dev battery's solvability (teacher), floor (two 0.86M "
              "controls, the 2.96M reference) and resolution",
              field="schema", equals="aadistill.stage0.dev_analysis/v1"),
            E("logs/stages/stage-0/calibration_volume/plans/pilot_analysis_plan.json",
              "the root-level pilot's analysis plan, frozen before its result",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-0/calibration_volume/design/pilot_structure_agreement.json",
              "the pilot's root-level selection agreement under the frozen plan",
              field="schema", equals="aadistill.stage0.structure_agreement/v2"),
            E("logs/stages/stage-0/calibration_volume/plans/formal_design_proposal.json",
              "the amended formal study (one draw per dose) priced from measured "
              "telemetry; its resolution gate, split 4x execution and budget gap",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-0/calibration_volume/design/resolution_check.json",
              "whether eval-set-1's fluid_reasoning_720 resolves student-scale "
              "models: teacher, same-geometry reference, five recovered students",
              field="schema", equals="aadistill.stage0.resolution_check/v1"),
            E("logs/stages/stage-0/calibration_volume/plans/volume_preregistration.json",
              "the formal study's preregistration: design, order, statistics, "
              "budget rule and retry policy",
              field="schema", equals="aadistill.stage0.calibration_volume.preregistration/v1"),
            E("logs/stages/stage-0/calibration_volume/design/formal_analysis.json",
              "the preregistered analysis of d1/d2/d4: H1 structure, step-0 "
              "state, H2 on every unit of eval-set-1, kept separate",
              field="schema", equals="aadistill.stage0.calibration_volume.formal_analysis/v1"),
            E("logs/stages/stage-0/calibration_volume/design/extension_analysis.json",
              "the Top-4 extension's 24 students, correct and usable per unit, "
              "and the paired contrasts it describes",
              field="schema",
              equals="aadistill.stage0.calibration_volume.extension_analysis/v1"),
            E("logs/stages/stage-0/calibration_volume/closeout/budget_reconciliation.json",
              "the programme's money against the authorizations in force and "
              "the provider's own billing",
              field="schema",
              equals="aadistill.stage0.calibration_volume.budget_reconciliation/v1"),
            E("logs/stages/stage-0/calibration_volume/closeout/programme_closeout.json",
              "the programme's terminal record: every figure read from its "
              "owner, every verdict computed",
              field="authorizes", equals="nothing"),
        ],
        external_material=[],
        decisions=["logs/stages/stage-0/calibration_volume/budget/decisions.md -- 2026-10-18: Stage-0 "
                   "calibration-volume programme started; battery valid, "
                   "students at floor, root-level pilot; pilot attempt 1 OOM "
                   "repaired on an 80 GB card; programme terminal; permanent "
                   "evaluation registry; resolution attempts 1-2 repaired; "
                   "design amended to one draw per dose, still NOT RUN",
                   "logs/stages/stage-0/calibration_volume/budget/decisions.md -- 2026-10-19: $90 new-spend "
                   "authority, eval-set-1 frozen, formal study preregistered and "
                   "run; 2026-10-20: Top-4 extension (+$30, +$6, two sessions at "
                   "once); 2026-10-21: final closeout at $0"],
        canonical_log_destination="logs/stages/stage-0/calibration_volume",
        classification_reason=(
            "Stage 0 by subject and product: it varies the teacher-signal "
            "calibration data a Stage-1 initialization is built from (AGENTS.md "
            "4.2, reasoning-oriented calibration). The Stage-1 search and any "
            "Stage-3 probe are its instruments, as Stage-3 probes were for "
            "Stage-1 experiments."),
    ),
    dict(
        id="batching_refactor_cuda",
        kind="engineering",
        stage_id="1",
        status="in progress — engineering evidence, authorizes nothing",
        title="Operator topology + calibration batching — real-CUDA validation",
        canonical_config="configs/stages/stage-1/phase_c3/batching_refactor_cuda.json",
        evidence=[
            E("logs/stages/stage-1/phase_c3/validations/batching-refactor-cuda/"
              "v1/scope.json",
              "what it answers, what it is not, and the pre-existing "
              "depth_span_map finding the $0 rehearsal turned up"),
            E("logs/stages/stage-1/phase_c3/validations/batching-refactor-cuda/"
              "v1/authorization.json",
              "its engineering authorization and the $0.25 cumulative ceiling, "
              "separate from the C3 science envelope"),
            E("logs/stages/stage-1/phase_c3/validations/batching-refactor-cuda/"
              "v1/campaign.json",
              "cumulative cost across every resource and subrun"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination=(
            "logs/stages/stage-1/phase_c3/validations/batching-refactor-cuda"),
        classification_reason=(
            "Stage 1 for the same reason the other CUDA validations are: what "
            "it validates is Stage-1 initialization machinery. `engineering`, "
            "not an experiment -- it trains nothing, measures no behaviour and "
            "ranks nothing. Filed under `phase_c3` because the refactor it "
            "certifies is what C3 will execute on, and kept SEPARATE from the "
            "2026-09-10 validation because that one ran a different workload "
            "on the pre-migration flat layout at its own execution SHA."),
    ),
    dict(
        id="c2_full_search_perf",
        kind="engineering",
        stage_id="1",
        status="in progress — engineering evidence, authorizes nothing",
        title="C2 full-search hot path — old-vs-new performance and equivalence",
        canonical_config="configs/stages/stage-1/c2_full_search_perf/c2_full_search_performance.json",
        evidence=[
            E("logs/stages/stage-1/phase_c2/validations/full-search-performance/v1/authorization.json",
              "its engineering authorization, filed under the experiment it serves"),
            E("logs/stages/stage-1/phase_c2/analyses/full_search_performance_round.md",
              "what the round measured, what it adopted and what it refused"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/c2_full_search_perf",
        classification_reason=(
            "Stage 1 for the same reason the CUDA validation is: validation "
            "material is Stage-1 material rather than stage-neutral, and what "
            "it validates is a Stage-1 initialization search. It is "
            "`engineering`, not an experiment -- it trains nothing, measures no "
            "behaviour and ranks no candidate. Separate from the CUDA "
            "validation because the subject differs: that one certified the "
            "driver's device integration, this one benchmarks the reduction "
            "kernels and their equivalence."),
    ),
    dict(
        id="c2_state_eval_cert",
        kind="engineering",
        stage_id="1",
        status="in progress — engineering evidence, authorizes nothing",
        title=("C2 state-eval reduction — full-suite equivalence and "
               "Pareto-decision certification"),
        canonical_config="configs/stages/stage-1/c2_state_eval_cert/c2_state_eval_certification.json",
        evidence=[
            E("logs/stages/stage-1/phase_c2/validations/state-eval-certification/v1/authorization.json",
              "its engineering authorization, with the drift target and the "
              "Pareto-decision requirements predeclared before execution"),
            E("logs/stages/stage-1/phase_c2/plans/phase_c2_evaluator_lineage.json",
              "which evaluator implementation measured what, and what may "
              "therefore be compared with what"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/c2_state_eval_cert",
        classification_reason=(
            "Stage 1, engineering, for the same reasons as the two validations "
            "above: it trains nothing, measures no behaviour and ranks no "
            "scientific candidate. Separate from the performance round because "
            "the subject differs -- that one benchmarked the reduction on four "
            "calibration items, this one certifies the aggregate metrics and "
            "the PARETO_V1 decisions over the COMPLETE frozen state_eval "
            "suite, which is the decision path the earlier evidence did not "
            "reach."),
    ),
    dict(
        id="c2_full_search_cuda",
        kind="engineering",
        stage_id="1",
        status="PASS — engineering evidence, authorizes nothing",
        title="C2 full-search driver — real-CUDA engineering validation",
        canonical_config="configs/stages/stage-1/c2_full_search_cuda/c2_full_search_cuda.json",
        evidence=[
            E("logs/stages/stage-1/phase_c2/validations/full-search-cuda/v1/authorization.json",
              "its engineering authorization, filed under the experiment it serves"),
            E("logs/stages/stage-1/phase_c2/validations/full-search-cuda/v1/closeout.json",
              "its terminal verdict and the money it cost"),
            E("logs/stages/stage-1/c2_full_search_cuda/runs",
              "its three subruns, in the SAME stage its governance lives in"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/c2_full_search_cuda",
        classification_reason=(
            "Stage 1 because the repository has declared that validation "
            "material is Stage-1 material rather than stage-neutral, and "
            "because the thing it validates is a Stage-1 initialization search. "
            "It is `engineering`, not an experiment: it trains nothing, "
            "measures no behaviour, produces no correct_overall and ranks no "
            "candidate for promotion. Its runs sit in their own destination "
            "rather than among phase_c2's formal attempts, so 'show me the C2 "
            "attempts' does not return an engineering probe -- while still "
            "sharing the stage, so one validation's evidence is not split "
            "across two stage areas. The first run to use the launcher's "
            "`shared` default created an undeclared stage area, which is what "
            "surfaced this."),
    ),
    dict(
        id="phase_c2",
        kind="experiment",
        stage_id="1",
        status="planned — space implemented and priced, NOT authorized",
        title="Phase C2 — ATTENTION-aware composition/order re-search",
        #: No config, because there is no authorization to configure. C2 owns a
        #: space and a price; the launch chain that would need a config does not
        #: exist and cannot be run by accident.
        canonical_config=None,
        evidence=[
            E("logs/stages/stage-1/phase_c2/plans/phase_c2_search1_plan.md",
              "the Search-1 plan, its predicted size and its price. Authorizes "
              "nothing"),
            E("scripts/stages/stage-1/phase_c2/search_space.py",
              "the configured space and the structural cost bound, both "
              "derived from committed evidence"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/phase_c2",
        classification_reason=(
            "It re-optimizes the Stage-1 initialization composition around the "
            "operator C1 selected, and its product is a Stage-1 path "
            "selection. Like `phase_c1` it would measure with stage-3 "
            "confirmation probes if a confirmation were ever authorized; those "
            "are the instrument, not the subject."),
    ),
    dict(
        id="phase_c2_baseline_completion",
        kind="experiment",
        stage_id="1",
        status="granted — attempt5 grant committed, NOT yet authorized",
        title="Phase C2 baseline completion — the B side of B→C",
        #: A separate experiment id rather than another phase_c2 attempt,
        #: because it binds a different launcher, session, harness, readiness
        #: schema and authorization TYPE: a completion grant cannot buy a beam
        #: and a Search-1 grant cannot buy a completion.
        canonical_config=(
            "configs/stages/stage-1/phase_c2_baseline_completion/baseline_completion_authorization.json"),
        evidence=[
            E("logs/stages/stage-1/phase_c2/plans/"
              "phase_c2_baseline_completion_protocol.json",
              "the protocol: establish the frozen B once, measure it once on "
              "the frozen suite, and compute the preregistered B→C comparison "
              "against the five candidate measurements Attempt 4 froze. "
              "Authorizes nothing"),
            E("logs/stages/stage-1/phase_c2/plans/"
              "phase_c2_baseline_completion_pricing.json",
              "the price, derived line by line from Attempt 4's own telemetry "
              "rather than from the reserve that failed: $0.7212 expected, "
              "$1.1950 ceiling at $1.09/h"),
            E("logs/stages/stage-1/phase_c2/runs/attempt4/evidence/"
              "c2_frozen_comparison_inputs.json",
              "the frozen candidate side of the comparison, extracted "
              "deterministically from the journal Attempt 4's selection binds"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination=(
            "logs/stages/stage-1/phase_c2_baseline_completion"),
        classification_reason=(
            "It completes a Stage-1 initialization measurement Attempt 4 began "
            "and did not finish: the candidate side of a Stage-1 path "
            "comparison is already measured and frozen, and this supplies the "
            "baseline side on the same frozen suite. Its product is the same "
            "Stage-1 path selection evidence, which is why it belongs to the "
            "stage rather than to the confirmation instrument."),
    ),
    dict(
        id="measurement",
        kind="engineering-measurement",
        stage_id="1",
        status="complete",
        title="Causal-depth runtime measurement — pricing a Stage-1 operator",
        canonical_config=None,
        evidence=[
            E("logs/stages/stage-1/measurement/analyses/autoinit_measurement_session.json",
              'plan_id "autoinit.causal_depth_measurement"; `scientific_use` is '
              'false, `trains_anything` false, `selects_a_depth_map` false. Its '
              'harness includes the depth operator, recorded under its '
              'then-current path src/aadistill/autoinit/operators/depth.py',
              field="scientific_use", equals=False),
            E("scripts/stages/stage-1/measurement/measure_causal_depth_runtime.py", "the measurement"),
            E("src/aadistill/initialization/operators/depth/causal_kl_greedy.py",
              "the Stage-1 structural operator whose runtime it prices — the "
              "same algorithm, cited at its LIVE path. It has moved twice: the "
              "initialization-core migration renamed the package, and the "
              "2026-09-25 topology migration split the flat depth module into "
              "its two algorithms. The run's own harness records name the paths "
              "that existed when it ran and are not rewritten"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/measurement",
        classification_reason=(
            "Not a scientific experiment — it registers `scientific_use: false` "
            "and answers a cost question. It is Stage 1 because the operator it "
            "prices is a Stage-1 depth-compression operator and the search it "
            "prices for is the Stage-1 autoinit search."),
    ),
    dict(
        id="d_series",
        kind="experiment-spanning",
        stage_id="1",
        status=("CLOSED 2026-10-17 -- MAINTAINER SELECTED D1 + scored_v1 AS "
                "FORWARD BASELINE; programme closeout in closeout/"),
        title="D-series family and source records, spanning D1/D2/D3",
        canonical_config=None,
        evidence=[
            E("logs/stages/stage-1/families/d_series/closeout/programme_closeout.json",
              "the terminal record of the D-series programme: each phase's "
              "outcome read from its terminal closeouts and bound by sha256, "
              "every closed authority bound by its file hash, the money from "
              "the budget deriver, and the provider state at closure. "
              "Generated by scripts/stages/stage-1/families/d_series/"
              "programme_closeout.py, whose refuse_closed_authority every "
              "D-series issuer runs",
              field="status",
              equals="CLOSED -- MAINTAINER SELECTED D1 + scored_v1 AS FORWARD BASELINE"),
            E("logs/stages/stage-1/families/d_series/analyses/autoinit_d_series_battery_family.json",
              "the six-role behavioural battery family: the allocation rule "
              "frozen before any outcome, the per-stratum requirement, and the "
              "shortfall. Generated by "
              "scripts/stages/stage-1/families/d_series/battery_family.py",
              #: `status` is now DERIVED from whether the realized manifest
              #: exists, so pinning its text would go stale the moment the
              #: family is built or removed. `_authorizes` is the enduring
              #: claim: this record never authorizes anything, built or not.
              field="_authorizes", equals="nothing"),
            E("logs/stages/stage-1/families/d_series/analyses/autoinit_d_series_family_manifest.json",
              "the MANIFEST of the six built behavioural batteries: each role's "
              "realized item digest, the per-file source digests, the allocation "
              "rule id and the family_content_id. The 22 MB of items are "
              "gitignored artifacts; this record is what describes them and is "
              "enough to verify they are the ones it names. Generated by "
              "scripts/stages/stage-1/families/d_series/build_batteries.py",
              field="allocation_rule_version", equals=3),
            E("logs/stages/stage-1/families/d_series/analyses/autoinit_d_series_source_evidence.json",
              "measured evidence for the candidate source extension of each "
              "short stratum: upstream row counts, overlap against the "
              "consumed pools and the recovery training corpus, renderer "
              "identity behaviour, and a near-duplicate screen of what the "
              "exact-match exclusion chain would miss. No row is called "
              "eligible. Generated by "
              "scripts/stages/stage-1/families/d_series/source_evidence.py",
              field="_authorizes", equals="nothing"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/stages/stage-1/families/d_series/analyses",
        classification_reason=(
            "Stage 1, and genuinely owned by no single experiment: the "
            "allocation rule and the source evidence span D1, D2 and D3, so "
            "freezing either inside `phase_d1/` would make the next round "
            "inherit a record named for its predecessor. The 2026-10-08 "
            "information-architecture migration gave the family its own home "
            "— `logs/stages/stage-1/families/d_series/` — because "
            "cross-experiment within one stage is ownership, not "
            "stage-neutrality: these records sat in `logs/shared/` and a "
            "reader inferring readiness from their neighbours mistook a "
            "historical capacity analysis for a live blocker. The family's "
            "live state is `current.json` beside them. All three are "
            "generated, authorize nothing, and materialize nothing."),
    ),
    dict(
        id="autoinit_program_material",
        kind="experiment-spanning",
        stage_id="1",
        status="pinned in place",
        title="AutoInit program analyses and harness validations, spanning the Stage-1 experiments",
        canonical_config=None,
        evidence=[
            E("logs/shared/analyses/autoinit_v1_search_space.json",
              "the Stage-1 operator search space, shared by Phase A and Phase B"),
            E("logs/shared/analyses/autoinit_historical_probe_reuse.json",
              "probe reuse across Phase-B and continuation-B attempts"),
            E("logs/shared/validations/depth-backend/autoinit_depth_backend_equivalence.json",
              "equivalence of the depth operator's backends"),
            E("scripts/stages/stage-1/phase_b/autoinit_phase_b_driver.py",
              "reads logs/shared/analyses/autoinit_historical_probe_reuse.json at "
              "a hard-coded path, and is named with a digest by consumed Phase-B "
              "authorizations"),
        ],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/shared/ (BLOCKED — pinned by frozen sources)",
        blocked_by=(
            "scripts/stages/stage-1/phase_b/autoinit_phase_b_driver.py and "
            "scripts/stages/stage-1/continuation_b/autoinit_continuation_b_driver.py read these exact "
            "paths and are named with a digest by consumed Phase-B and "
            "continuation-B authorizations, now under each phase's own "
            "history/superseded_authorizations/"),
        classification_reason=(
            "Stage-1 AutoInit program material that belongs to no single "
            "experiment, and it is NOT stage-neutral. It stays under "
            "`logs/shared/` because roughly twenty-five scripts read these exact "
            "paths, including `autoinit_phase_b_driver.py` and "
            "`autoinit_continuation_b_driver.py`, which consumed Phase-B and "
            "continuation-B authorizations name by digest. Moving the files means "
            "editing frozen-set members to tidy a directory, which is not a trade "
            "this project makes. Declared here as a known exception with its "
            "blocker rather than left looking stage-neutral."),
    ),
    dict(
        id="projected_residual",
        kind="experiment",
        stage_id="1",
        status=("$0 READY 2026-10-27, NOT AUTHORIZED: the 900M full-width-residual student "
                "(902,911,488 parameters, per-layer trainable PCA projections), its initializer, exact "
                "counters and folded evaluation route implemented and host-validated; design and "
                "decision rule drafted, frozen only on the maintainer's approval; B-E engineering "
                "validation ($3.00 cap) and B1 formal ($21.00 cap) applied for. 600M reserved"),
        title="Full-width residual stream with per-layer trainable PCA (Research B)",
        question=("Keeping the teacher's 2,560-wide residual stream, embedding and head and "
                  "computing each layer's attention and FFN in a 1,024-wide space reached "
                  "through a trainable per-layer PCA projection, does a student recover better "
                  "fluid-reasoning correctness than D4-Augmented under its teacher, data, recipe "
                  "and evaluation?"),
        canonical_config="configs/stages/stage-1/projected_residual/design.json",
        evidence=[
            E("configs/stages/stage-1/projected_residual/design.json",
              "the architecture, selection, calibration, initialization, recovery, "
              "evaluation route and what is not matched",
              field="authorizes", equals="nothing"),
            E("configs/stages/stage-1/projected_residual/d4_top1_selection.json",
              "D4 Top-1's kept layers, heads and FFN neurons, bound to its search journal",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/projected_residual/analyses/architecture_report.json",
              "exact parameters, FLOPs, KV cache and memory against D4 and the teacher",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/projected_residual/plans/preregistration.json",
              "comparison P, the decision rule, what would recommend 600M",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/projected_residual/plans/application.json",
              "the engineering and formal requests and the project-cap consequence",
              field="authorizes", equals="nothing"),
        ],
        external_material=[],
        decisions=["logs/stages/stage-2/teacher_modes/budget/decisions.md -- 2026-10-27: the next research programme "
                   "(Research A and B) opened at $0"],
        canonical_log_destination="logs/stages/stage-1/projected_residual",
        classification_reason=(
            "Stage 1 by subject and product: a student architecture and its structural "
            "initialization from teacher activations (AGENTS.md 4.3). Stage-3 recovery and "
            "eval-set-1 are its instruments, the rule phase_c1 declares."),
    ),
    dict(
        id="reasoning_inheritance",
        kind="experiment",
        stage_id="1",
        status=("COMPLETE and CLOSED 2026-11-14 (RI-S1, six attempts, $19.9554 of $35, the rest lapsed): untrained D static fluid 89.6% -> 5.6% "
                "thinking / 68.9% -> 7.9% non-thinking; W and DW at the floor on every formal unit; "
                "eval-set-1 development-exposed. RI-LM1 (layer merging at D's structure) COMPLETE and CLOSED "
                "2026-11-15 ($4.0989 of $13): M-avg 0.00% and M-act 0.35% static fluid (thinking) against D's 5.61%, "
                "both WORSE than deletion (Holm p 2e-5)"),
        title="Structural ablation of the packed Top-1: depth only, non-depth only, both (RI-S1)",
        question=("How much of the teacher's fluid reasoning does the current initialization lose to depth "
                  "pruning alone, to all non-depth compression alone and to both, untrained, and do the two "
                  "interact?"),
        canonical_config="configs/stages/stage-1/reasoning_inheritance/design.json",
        evidence=[
            E("configs/stages/stage-1/reasoning_inheritance/design.json",
              "the four groups, the frozen-mapping rules, the evaluation and the analysis",
              field="authorizes", equals="nothing"),
            E("configs/stages/stage-1/reasoning_inheritance/frozen_selection.json",
              "the Top-1's kept blocks, heads and FFN neurons, read from the search journal",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/reasoning_inheritance/analyses/teacher_reuse.json",
              "the teacher's reused evaluation, every identity checked, rescored",
              field="schema", equals="aadistill.stage1.reasoning_inheritance.teacher_reuse/v2"),
            E("logs/stages/stage-1/reasoning_inheritance/analyses/structural_ablation.json",
              "every unit per group and mode, the contrasts, retention, failure types, state KL/NLL",
              field="schema", equals="aadistill.stage1.reasoning_inheritance.structural_ablation/v1"),
            E("logs/stages/stage-1/reasoning_inheritance/storage/local_checkpoints.json",
              "where D, W, DW and the mapping are kept (the dev box only), with every hash",
              field="schema", equals="aadistill.stage1.reasoning_inheritance.local_checkpoints/v1"),
            E("configs/stages/stage-1/reasoning_inheritance/layer_merge/design.json",
              "the next round (RI-LM1): spans, candidates, statistics rules, checks, diagnostics, decision rule",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/reasoning_inheritance/plans/layer_merge_proposal.json",
              "RI-LM1's budget draft: own ceiling, teardown reserve, per-session cap, terminal state",
              field="status", equals="proposed"),
            E("logs/stages/stage-1/reasoning_inheritance/analyses/layer_merge.json",
              "RI-LM1's registered decision (formal: both WORSE), the secondary units, the supporting units",
              field="schema", equals="aadistill.stage1.reasoning_inheritance.layer_merge.analysis/v1"),
            E("logs/stages/stage-1/reasoning_inheritance/storage/layer_merge_local.json",
              "where RI-LM1's candidates are kept: D (the base) plus each verified span-block delta, the dev box",
              field="schema", equals="aadistill.stage1.reasoning_inheritance.layer_merge.local/v1"),
        ],
        external_material=[
            "docs/stages/stage-1/reasoning_inheritance/REPORT.md, LITERATURE.md -- the round's report and reading",
            "docs/stages/stage-1/reasoning_inheritance/LAYER_MERGE_REPORT.md -- RI-LM1's report",
            "~/aad-artifacts/stage1_layer_merge/ -- RI-LM1's span-block deltas (with D, the candidates)",
            "artifacts/stages/stage-1/reasoning_inheritance/ -- each attempt's secured evidence (dev box); the "
            "mapping and the final evidence archive also on the private relay",
            "~/aad-artifacts/stage1_reasoning_inheritance/ -- D, W, DW (= the packed Top-1), the mapping and the "
            "teacher tokenizer, the only copy (MANIFEST.json)",
        ],
        decisions=["logs/stages/stage-1/reasoning_inheritance/budget/decisions.md -- 2026-11-13: RI-S1 opened; 2026-11-14: RI-S1 complete; "
                   "2026-11-14: volumes retired, checkpoints on the dev box only; 2026-11-14: RI-S1 closed; "
                   "2026-11-14: review fixes (teacher prompt check, tombstones, A-MIX relay copy, the next "
                   "round's layer-merging plan); 2026-11-14: third review (M-act, literature, decision rule, "
                   "retirement tool, 24 relay weights retired, RI-LM1 prepared); 2026-11-15: fourth review (Holm "
                   "over both registered comparisons, per-candidate durability, capability sealing, reuse by "
                   "identity, centered Pearson moments, candidates kept as D + delta); 2026-11-15: RI-LM1 granted, "
                   "executed, closed (both merges WORSE than deletion; relay deltas retired)"],
        canonical_log_destination="logs/stages/stage-1/reasoning_inheritance",
        classification_reason=(
            "Stage 1 by subject: what the structural initialization of the packed search's Top-1 keeps "
            "of the teacher before any training (AGENTS.md 4.3); eval-set-1 and the state suite are its "
            "instruments."),
    ),
    dict(
        id="teacher_parent_initialization",
        kind="experiment",
        stage_id="1",
        status=("COMPLETE and CLOSED 2026-11-18 (study TPI1, $23.1321 of $31.50): both seeds trained and evaluated on "
                "all of eval-set-1 in both modes; the registered primary (thinking-mode static fluid core, A - B "
                "pooled over both seeds) NOT_DISTINGUISHED, +1.40 pp, p 0.195, interval [-0.53, +3.45] pp; "
                "non-thinking +2.37 pp, descriptive under the fixed sequence. Since 2026-11-18 (maintainer) A's method "
                "is the reasoning-inheritance research's default baseline, B a historical reference"),
        title="Teacher-parent initialization vs the packed Top-1 after the same Stage-3 recovery (TPI1)",
        question=("Does initializing the fixed 596M student from selections made on the original teacher, with the "
                  "residual PCA re-aggregated from the teacher's statistics at the kept layers, recover more fluid "
                  "reasoning after the A-MIX Stage-3 recipe than the packed Top-1?"),
        canonical_config="configs/stages/stage-1/teacher_parent_initialization/design.json",
        evidence=[
            E("configs/stages/stage-1/teacher_parent_initialization/design.json",
              "the two arms, A's selection sources, the PCA point rule, the build order, the training derivation, "
              "B's protocol and the registered analysis",
              field="authorizes", equals="nothing"),
            E("configs/stages/stage-1/teacher_parent_initialization/selection.json",
              "A's FFN, DEPTH and ATTENTION selections and the width gate, read from the journal's teacher-level states",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/teacher_parent_initialization/audit/b_evidence.json",
              "B's sealed A-MIX evidence: complete, every protocol field and identity bound",
              field="schema", equals="aadistill.stage1.teacher_parent_initialization.b_evidence/v1"),
            E("logs/stages/stage-1/teacher_parent_initialization/plans/proposal.json",
              "TPI1's budget draft: ceiling, teardown reserve, per-kind caps, terminal state",
              field="status", equals="proposed"),
            E("logs/stages/stage-1/teacher_parent_initialization/analyses/teacher_parent.json",
              "the registered A - B decision (formal: H-T NOT_DISTINGUISHED), per seed, axes, interactive, "
              "terminations, supporting units",
              field="status", equals="formal"),
            E("logs/stages/stage-1/teacher_parent_initialization/runs/tpi_train_20261117_180111/evidence/evidence_archive.json",
              "the training session's whole evidence archive (sha256, dev-box and relay copies) and the files committed",
              field="schema", equals="aadistill.stage1.teacher_parent_initialization.evidence_archive/v1"),
            E("logs/stages/stage-1/teacher_parent_initialization/storage/local_retention.json",
              "where A's init, mapping, statistics and both finals are kept (the dev box), with every hash",
              field="schema", equals="aadistill.stage1.teacher_parent_initialization.local/v1"),
        ],
        external_material=[
            "docs/stages/stage-1/teacher_parent_initialization/README.md -- the round's design and how to run it",
            "docs/stages/stage-1/teacher_parent_initialization/REPORT.md -- the round's report",
            "~/aad-artifacts/stage3_sr/a_train_sr_mix_20261109_193709/extracted/ -- B's sealed generations (A-MIX)",
            "~/aad-artifacts/stage1_teacher_parent_init/ -- A's init, mapping, statistics, both finals (the only copy "
            "of the weights) and the training session's evidence archive (also on the private relay)",
        ],
        decisions=["logs/stages/stage-1/teacher_parent_initialization/budget/decisions.md -- 2026-11-17: TPI1 prepared at $0 (first experiment of the new round); "
                   "2026-11-17: granted; 2026-11-17: training session lost to the provider, resumed; 2026-11-18: "
                   "COMPLETE and closed (primary NOT_DISTINGUISHED; relay weight copies retired); 2026-11-18: A "
                   "becomes the research's default baseline (driver repairs and the protocol re-check, $0)"],
        canonical_log_destination="logs/stages/stage-1/teacher_parent_initialization",
        classification_reason=(
            "Stage 1 by subject: the structural initialization method (which parent each operator selects on, and "
            "the PCA's points) is what is compared (AGENTS.md 4.3); the Stage-3 recovery (execution stage "
            "stage3_recovery) and eval-set-1 are its fixed instruments."),
    ),
    dict(
        id="single_operator_budget",
        kind="experiment",
        stage_id="1",
        status=("PREPARED at $0 (study SOB1; protocol fixed and corrected by the maintainer 2026-11-19; nothing "
                "authorized, no run): three ~2.0B structures (N ~ 2), A's method on the teacher, the width arm on "
                "TPI1's sealed statistics, DEPTH resumed from the recorded search's round 9 and persisted per round, "
                "every evaluation at 8,192 tokens and complete only on its files, phase 1 proposed ($22.92 cap), "
                "phase 2 a separate draft"),
        title="Single-operator compression at the same parameter budget: depth only vs FFN + attention only vs "
              "residual width only (SOB1)",
        question=("From the same ~4B teacher compressed to about the same real parameter count, how much fluid "
                  "reasoning does compressing only depth, only the FFN and attention, or only the residual width lose, "
                  "and after the same Stage-3 recovery which keeps more?"),
        canonical_config="configs/stages/stage-1/single_operator_budget/design.json",
        evidence=[
            E("configs/stages/stage-1/single_operator_budget/design.json",
              "the arms' geometries, A's operators, profiles, reused selections and gates, the recovery, evaluation "
              "before and after recovery, the registered three-pair analysis, the cost model",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/single_operator_budget/plans/structures.json",
              "the three structures from transformers' Qwen3 on the meta device: per-module counts, N, legality, "
              "checkpoint sizes, FLOPs and a memory estimate",
              field="schema", equals="aadistill.stage1.single_operator_budget.structures/v1"),
            E("configs/stages/stage-1/single_operator_budget/selection.json",
              "the reused selections and gates: the eight committed DEPTH rounds verbatim with their resume checks, "
              "the 16 / 8 heads, the FFN and width gates",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/single_operator_budget/plans/proposal.json",
              "phase 1's proposal (ceiling, per-session hard cap, teardown reserve) and phase 2's draft, with the "
              "storage each phase needs",
              field="status", equals="proposed"),
            E("logs/stages/stage-1/single_operator_budget/plans/dry_run_20261119.json",
              "the $0 dry run of phase 1: the driver's contract, the budget check, a dry-run artifact, the runner's "
              "and the study's pre-provider gates; nothing created",
              field="provider_resource_created", equals=False),
            E("logs/stages/stage-1/single_operator_budget/plans/dry_run_20261119b.json",
              "the second $0 dry run of phase 1, after the corrections: the driver's contract, the budget check, a "
              "dry-run artifact, the runner's and the study's pre-provider gates (the dev box's room included); "
              "nothing created",
              field="provider_resource_created", equals=False),
            E("logs/stages/stage-1/single_operator_budget/plans/dry_run_20261119c.json",
              "the third $0 dry run of phase 1, after the second correction (one product manifest per arm, part "
              "provenance, phase 1's completion on both closeout paths); nothing created",
              field="provider_resource_created", equals=False),
            E("logs/stages/stage-1/single_operator_budget/plans/dry_run_20261119d.json",
              "the final $0 dry run before the grant, after the third brief's two corrections; nothing created",
              field="provider_resource_created", equals=False),
            E("logs/stages/stage-1/single_operator_budget/plans/disk_peak.json",
              "where phase 1's bytes land on the dev box and the bound peak when they coexist (disk.py)",
              field="schema", equals="aadistill.stage1.single_operator_budget.disk_peak/v1"),
            E("logs/stages/stage-1/single_operator_budget/plans/resource_snapshot.json",
              "the project position, the relay's headroom and the dev box's free space as read on 2026-11-19",
              field="schema", equals="aadistill.stage1.single_operator_budget.resource_snapshot/v1"),
        ],
        external_material=[
            "docs/stages/stage-1/single_operator_budget/README.md -- the design for review",
            "docs/stages/stage-1/reasoning_inheritance/README.md -- the research index and the baseline decision",
        ],
        decisions=["logs/stages/stage-1/teacher_parent_initialization/budget/decisions.md -- 2026-11-18: A becomes the research's default baseline",
                   "logs/stages/stage-1/single_operator_budget/budget/decisions.md -- 2026-11-19: SOB1's protocol fixed; dev-box checkpoint retirement"],
        canonical_log_destination="logs/stages/stage-1/single_operator_budget",
        classification_reason=(
            "Stage 1 by subject: which structural compression operator to apply at a parameter budget, and the "
            "initialization it gives (AGENTS.md 4.3); the Stage-3 recovery (execution stage stage3_recovery) and "
            "eval-set-1 are its fixed instruments."),
    ),
    dict(
        id="depth_merge",
        kind="experiment",
        stage_id="1",
        status=("EXECUTED and STOPPED by the maintainer during seed 2 (DMR1 variant 1, 2026-11-27/28): the build "
                "COMPLETE; seed 20260726 trained and evaluated, reported descriptively (below SOB1's same-seed "
                "depth_only); seed 20260801 stopped at step 6,590 (durable to 5,520), its resume abandoned and save point "
                "retired 2026-11-28; "
                "not the two-seed completion. v1-new (arm depth_merge_split: runs of >= 3 removed layers merged into "
                "a new layer, 18 layers, seed 20260726) PREPARED at $0, READY_FOR_REVIEW 2026-11-28, nothing granted"),
        title="Depth recovery, variant 1: importance-merged initialization at SOB1's depth-only structure (DMR1-M)",
        question=("At SOB1's depth-only structure, does writing each kept block from its whole span by the alpha "
                  "merge, instead of keeping it as it is, leave more static fluid reasoning after the same Stage-3 "
                  "recovery?"),
        canonical_config="configs/stages/stage-1/depth_merge/design.json",
        evidence=[
            E("configs/stages/stage-1/depth_merge/design.json",
              "the base (SOB1's depth init and control), the spans, the alpha merge, the statistics, the reuse, the "
              "recovery recipe and the storage",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/depth_merge/plans/proposal_dmr1_merge_build.json",
              "the build session's proposal", field="status", equals="proposed"),
            E("logs/stages/stage-1/depth_merge/plans/proposal_dmr1_merge_train.json",
              "the training session's proposal", field="status", equals="proposed"),
            E("configs/stages/stage-1/depth_merge/split_design.json",
              "v1-new's design: V1's outside its declared keys (the groups, the separate runs' statistics, the reuse "
              "of V1's init, one seed, the descriptive comparisons with D and M)",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/depth_merge/plans/proposal_dmr1_split_build.json",
              "v1-new's build session's proposal", field="status", equals="proposed"),
            E("logs/stages/stage-1/depth_merge/plans/proposal_dmr1_split_train.json",
              "v1-new's one-seed training session's proposal", field="status", equals="proposed"),
        ],
        external_material=[
            "docs/stages/stage-1/depth_merge/README.md -- variant 1's design",
            "docs/stages/stage-1/reasoning_inheritance/DMR1_REVIEW.md -- the round's review report",
        ],
        decisions=["the maintainer's brief of 2026-11-26 (DMR1: three variants; variant 1 first, after review)",
                   "the maintainer's brief of 2026-11-28 (v1-new registered beside V1; one seed per condition)"],
        canonical_log_destination="logs/stages/stage-1/depth_merge",
        classification_reason=(
            "Stage 1 by subject: how the initialization of a depth-compressed student is written (AGENTS.md 4.3); "
            "the Stage-3 recovery (execution stage stage3_recovery) and eval-set-1 are its fixed instruments."),
    ),
    dict(
        id="depth_recurrence",
        kind="experiment",
        stage_id="1",
        status=("V3-MSE-R COMPLETE 2026-12-13 (variant 3 as revised 2026-12-11: R's init on 36 logical layers with "
                "the per-token hidden-state MSE; v3_mse_train, $27.0435 over two attempts, grant closed): static "
                "fluid 143/570 thinking and 146/570 non-thinking against R's same-seed 120 and 97, single seed, "
                "exploratory, the combined effect of recurrence and the term; main results ACCEPTED and closeout "
                "COMPLETE (maintainer 2026-12-13); R stays the baseline. V2-D COMPLETE 2026-11-30; the V2 route "
                "CANCELLED 2026-12-13. V3-MSE-R-FL and V3-MSE-U-FL COMPLETE 2026-12-16 (one pair session, $54.7794; "
                "point estimates close to V3-MSE-R, equivalence not established; reviewed 2026-12-17). U-FL-Merge: "
                "init BUILT 2026-12-18 ($1.2174), training running (ufl_merge_train, granted). 2026-12-18: FL-Next "
                "(the next-kept fill of R-FL's and U-FL's structures, one pair session) PREPARED at $0; science "
                "accepted and the revision PREPARED at $0 2026-12-19, nothing granted"),
        title="Depth recovery, variants 2 and 3: recurrent execution of the kept blocks from both initializations, "
              "and per-iteration hidden-state distillation (DMR1-R, DMR1-RH)",
        question=("Does the alpha merge's single-execution deficit persist when the same blocks are executed "
                  "recurrently, from the kept and from the merged initialization alike, after the same Stage-3 "
                  "recovery?"),
        canonical_config="configs/stages/stage-1/depth_recurrence/design.json",
        evidence=[
            E("configs/stages/stage-1/depth_recurrence/design.json",
              "the schedule, each loop arm's fixed base (the old selection kept as superseded), the engine "
              "validation, the state probe, R1-R4 and the compute accounting",
              field="stage", equals=1),
            E("logs/stages/stage-1/depth_recurrence/plans/proposal_dmr1_loop_train.json",
              "the revised variant 2's two sessions' time, money and memory, proposed and not granted",
              field="status", equals="proposed"),
        ],
        external_material=[
            "docs/stages/stage-1/depth_recurrence/README.md -- variants 2 and 3's design",
            "docs/stages/stage-1/reasoning_inheritance/DMR1_REVIEW.md -- the round's review report",
        ],
        decisions=["the maintainer's brief of 2026-11-26 (DMR1: variants 2 and 3 prepared, not authorized)",
                   "the maintainer's brief of 2026-11-28 (variant 2: both initializations x seed 20260726, at $0 "
                   "to READY_FOR_REVIEW)",
                   "the maintainer's stage correction of 2026-11-28 (Stage 1 research, Stage 3 recovery; moved from "
                   "stage-6, AGENTS.md 4.8 clarified)",
                   "the maintainer's reviews of 2026-12-13 (V3-MSE-R main results accepted, the V2 route cancelled; "
                   "closeout complete after the second review)"],
        canonical_log_destination="logs/stages/stage-1/depth_recurrence",
        classification_reason=(
            "Stage 1 by subject: how the initialization of a depth-compressed student is written and executed "
            "(AGENTS.md 4.3), from the teacher before any recovery -- not a Stage-5 model (4.8); the Stage-3 "
            "recovery (execution stage stage3_recovery) and eval-set-1 are its fixed instruments."),
    ),
    dict(
        id="depth_reasoning_importance",
        kind="experiment",
        stage_id="1",
        status=("MEASUREMENT COMPLETE 2026-12-02, waiting for review (P1, the maintainer's brief of 2026-12-02): "
                "gradient vs real single-block deletion on the full teacher, rank agreement weak (Spearman +0.16 / "
                "+0.27), Top-4/6/8 hold the least damaging block (regret 0, one round); kind closed, $1.6185 of "
                "$8.00 over four runs, remainder void; the 36 -> 16 search and any training not started"),
        title="Depth reasoning importance (P1): a gradient estimate of each block's decision importance against its "
              "real single-block deletion",
        question=("Does a first-order gradient estimate of each teacher block's reasoning-decision importance rank "
                  "the blocks by the damage their real single-block removal causes, well enough to keep only the K "
                  "lowest-scored blocks as removal candidates?"),
        canonical_config="configs/stages/stage-1/depth_reasoning_importance/design.json",
        evidence=[
            E("configs/stages/stage-1/depth_reasoning_importance/design.json",
              "the registered protocol: data, prompt protocol, packing, the gradient and deletion definitions, the "
              "aggregation, the ranking, K, the bootstrap, the comparisons, the Taylor check",
              field="authorizes", equals="nothing"),
            E("data/stages/stage-1/depth_reasoning_importance/p1_probes_v1/manifest.json",
              "the frozen probe data: 512 verified problems (4 types x 2 template families x 64), 1,024 prompts, "
              "their packing and isolation checks",
              field="schema", equals="aadistill.stage1.depth_reasoning_importance.probe_data/v1"),
            E("logs/stages/stage-1/depth_reasoning_importance/plans/proposal_p1_dri_measure.json",
              "the measurement session's proposal", field="kind", equals="p1_dri_measure"),
            E("logs/stages/stage-1/depth_reasoning_importance/results/p1_measurement.json",
              "the registered analysis of the measurement: agreement, Top-K, regret, comparisons, Taylor check",
              field="schema", equals="aadistill.stage1.depth_reasoning_importance.results/v1"),
        ],
        external_material=[
            "docs/stages/stage-1/depth_reasoning_importance/README.md -- the design",
            "docs/stages/stage-1/depth_reasoning_importance/REPORT.md -- the measurement report for review",
        ],
        decisions=["the maintainer's brief of 2026-12-02 (P1: gradient-based reasoning importance for depth "
                   "selection; measurement only, $8.00 + $1.00)"],
        canonical_log_destination="logs/stages/stage-1/depth_reasoning_importance",
        classification_reason=(
            "Stage 1 by subject: which teacher blocks a depth-compressed initialization keeps (AGENTS.md 4.3); "
            "measured on the full teacher, no student is built or trained."),
    ),
    dict(
        id="depth_margin_selection",
        kind="experiment",
        stage_id="1",
        status=("COMPLETE 2026-12-05 (round 8, $44.6419; dms_generate, dms_resample, dms_select and dms_train closed): "
                "real margin +4.91 pp over D in thinking mode, pure gradient below D in both modes (one seed, "
                "descriptive). 2026-12-08: the real-margin arm's SECOND training seed 20260801 COMPLETE "
                "(dms_train_real_s20260801, $16.6257, closed): R-D thinking -0.35 at seed 20260801, +2.28 "
                "[-0.09, +4.69] over both seeds (REPORT_SEED2.md). 2026-12-14: the endpoint-preserving selection "
                "(R-FL with R's rounds 1-13 imported, U-FL-16) COMPLETE (dms_select_fl_20261214_163419, $1.1693, "
                "closed): R-FL kept 0,2,3,5,6,10,13,14,15,16,17,19,25,33,34,35; both inits checked and durable"),
        title="Depth margin selection: KL vs signed-gradient vs real-margin greedy depth selection at 36 -> 16",
        question=("With the calibration task, the final structure and the recovery training fixed, does changing "
                  "the depth-selection metric improve the recovered student's real capability?"),
        canonical_config="configs/stages/stage-1/depth_margin_selection/design.json",
        evidence=[
            E("configs/stages/stage-1/depth_margin_selection/design.json",
              "the protocol: arms, fixed conditions, calibration identity, objective, selection rules, training, "
              "evaluation, analysis", field="authorizes", equals="nothing"),
            E("data/stages/stage-1/depth_margin_selection/pairs_v6/manifest.json",
              "the classified positive/negative pairs (v6): verification, mechanisms, coverage, sources by sha256",
              field="version", equals="dms_pairs@v6"),
            E("data/stages/stage-1/depth_margin_selection/generated_v7/candidate/manifest.json",
              "the candidate pair set pending data review (dms_verify@v6 verdicts, dms_pref@v1 pairs): coverage, "
              "identity rechecks, inputs by sha256",
              field="authorizes", equals="nothing"),
            E("data/stages/stage-1/depth_margin_selection/data_contract_v2.json",
              "the data contract v2: full-set frozen weights, correct and preference pairs accepted, approval (APPROVED over frozen_v1)",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/depth_margin_selection/plans/proposal_formal.json",
              "the formal phase's budget, memory and storage estimate", field="authorizes", equals="nothing"),
            E("configs/stages/stage-1/depth_margin_selection/training_design_s20260801.json",
              "the real-margin arm's second training seed (maintainer 2026-12-07): the first seed's training design "
              "with only the seed, plan, finals' placement and the first-seed / control registrations replaced",
              field="schema", equals="aadistill.stage1.depth_margin_selection.training_design_seed2/v1"),
        ],
        external_material=[
            "docs/stages/stage-1/depth_margin_selection/REVIEW.md -- the preparation report for review",
            "docs/stages/stage-1/depth_margin_selection/DATA_REVIEW.md -- the data generation report for review",
            "docs/stages/stage-1/depth_margin_selection/REPORT.md -- the completion report (2026-12-05)",
            "docs/stages/stage-1/depth_margin_selection/REPORT_SEED2.md -- the real-margin arm's second training seed "
            "(2026-12-08)",
        ],
        decisions=["the maintainer's brief of 2026-12-03 (preparation of the depth-selection-metric comparison; "
                   "stop at READY_FOR_REVIEW)",
                   "the maintainer's review of 948d4e6c (2026-12-03: repairs, execution chain, re-derived budget and "
                   "storage; stop at READY_FOR_REVIEW, generation awaiting its own authorization)",
                   "the maintainer's brief of 2026-12-03, third round (dms_generate only, $2.06 / $3.09 / $1.00; "
                   "stop at READY_FOR_DATA_REVIEW)",
                   "the maintainer's brief of 2026-12-03, fourth round (verdict repairs, re-read of existing outputs, "
                   "two approved negative-construction rules; no paid generation; stop at READY_FOR_DATA_REVIEW)",
                   "the maintainer's review of 2b8c3717 (2026-12-03, fifth round: four verdict repairs, per-item "
                   "readings, resample preparation at $0; stop at the data review and resample authorization boundary)",
                   "the maintainer's review of 9a911a62 (2026-12-03, sixth round: dms_resample A+B granted, $1.56 / "
                   "$2.34 / $1.00; the open QA and tool turns; stop at READY_FOR_DATA_REVIEW)",
                   "the maintainer's seventh-round brief (2026-12-04: evidence-backed preference pairs where no correct "
                   "response exists; contract v2; stop at READY_FOR_DATA_REVIEW)"],
        canonical_log_destination="logs/stages/stage-1/depth_margin_selection",
        classification_reason=(
            "Stage 1 by subject: which teacher blocks a depth-only initialization keeps (AGENTS.md 4.3); its "
            "recovery runs under the stage3_recovery entry without changing the study's stage."),
    ),
    dict(
        id="depth_residual_selection",
        kind="experiment",
        stage_id="1",
        status=("COMPLETE 2026-12-06 ($16.3935; drs_select and drs_train closed): the residual arm is not "
                "distinguished from D in either mode (+0.70 / -0.53 pp) and is below the real-margin arm in thinking "
                "mode (-4.21 pp); its init and final kept on the relay; waiting for the maintainer's review "
                "(REPORT.md section 9)"),
        title="Depth residual selection: greedy 36 -> 16 by the local window residual-update error of bypassing a block",
        question=("With the calibration task, the final structure and the recovery training fixed, does choosing the "
                  "kept blocks by the local window residual-update error improve the recovered student's abilities "
                  "over the KL, signed-gradient and real-margin selections?"),
        canonical_config="configs/stages/stage-1/depth_residual_selection/design.json",
        evidence=[
            E("configs/stages/stage-1/depth_residual_selection/design.json",
              "the protocol: arms, fixed conditions, calibration identity, the metric and its numerical rules, "
              "selection, training, evaluation, analysis, storage", field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/depth_residual_selection/plans/proposal_formal.json",
              "the budget, memory and funding position of the two proposed kinds", field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/depth_residual_selection/plans/funding_ledger.json",
              "every grant at one ledger reading: ceiling, spent, unspent, reserve, closure", field="authorizes",
              equals="nothing"),
            E("logs/stages/stage-1/depth_residual_selection/plans/storage_plan.json",
              "the storage walk and retention plan, with its gaps", field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/depth_residual_selection/plans/training_plan_template_depth_residual.json",
              "the training plan template, initialization PENDING_BINDING", field="authorizes", equals="nothing"),
        ],
        external_material=[
            "docs/stages/stage-1/depth_residual_selection/REVIEW.md -- the preparation report for review",
            "docs/stages/stage-1/depth_residual_selection/REPORT.md -- the completion report (2026-12-06)",
        ],
        decisions=["the maintainer's brief of 2026-12-04 (a fourth depth-selection metric: the local window "
                   "residual-update error; preparation only, $0; stop at READY_FOR_REVIEW)",
                   "the maintainer's review of 8d598afe (2026-12-04: design accepted in principle; $0 repairs, grant "
                   "ledger, final-on-relay storage plan, a separate review branch; stop at READY_FOR_REVIEW)",
                   "the maintainer's approval of d1ce6c28 (2026-12-04, third brief: two execution-chain repairs; the "
                   "budget, the storage plan and the formal execution once depth_margin_selection closes out)"],
        canonical_log_destination="logs/stages/stage-1/depth_residual_selection",
        classification_reason=(
            "Stage 1 by subject: which teacher blocks a depth-only initialization keeps (AGENTS.md 4.3); its "
            "recovery would run under the stage3_recovery entry without changing the study's stage."),
    ),
    dict(
        id="depth_end_residual_selection",
        kind="experiment",
        stage_id="1",
        status=("COMPLETE 2026-12-07 ($21.0545; ders_select and ders_train closed): the end-residual arm is not "
                "distinguished from D in thinking mode (-0.70 pp) and below it in non-thinking mode (-2.98 pp), below "
                "the real-margin arm in thinking mode (-5.61 pp); its init and final kept on the relay; the maintainer "
                "chooses the second-seed method (REPORT.md section 7)"),
        title=("Depth end-residual selection: greedy 36 -> 16 by the absolute end-of-stack representation change of "
               "actually bypassing a block"),
        question=("With the same calibration data and recovery training, does choosing the kept blocks by the absolute "
                  "change of the end-of-stack representation (before the final norm) when a block of the current "
                  "student is actually removed give a better recovered student than the KL, signed-gradient, "
                  "real-margin and local window residual selections?"),
        canonical_config="configs/stages/stage-1/depth_end_residual_selection/design.json",
        evidence=[
            E("configs/stages/stage-1/depth_end_residual_selection/design.json",
              "the protocol: arms, fixed conditions, calibration identity, the metric and its numerical rules, "
              "selection, training, evaluation, analysis, storage", field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/depth_end_residual_selection/plans/proposal_formal.json",
              "the budget, memory and funding position of the two proposed kinds", field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/depth_end_residual_selection/plans/funding_ledger.json",
              "every grant at one ledger reading: ceiling, spent, unspent, reserve, closure", field="authorizes",
              equals="nothing"),
            E("logs/stages/stage-1/depth_end_residual_selection/plans/storage_plan.json",
              "the storage walk and retention plan, with its gaps", field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/depth_end_residual_selection/plans/training_plan_template_depth_end_residual.json",
              "the training plan template, initialization PENDING_BINDING", field="authorizes", equals="nothing"),
        ],
        external_material=[
            "docs/stages/stage-1/depth_end_residual_selection/REVIEW.md -- the design and preparation report for review",
            "docs/stages/stage-1/depth_end_residual_selection/REPORT.md -- the completion report (2026-12-07)",
        ],
        decisions=["the maintainer's brief of 2026-12-06 (one more depth-selection method: the absolute end-of-stack "
                   "residual of an actual bypass; preparation only, $0; stop at READY_FOR_REVIEW)",
                   "the maintainer's approval of 4f920a75 (2026-12-06: review repairs at $0, then the formal selection, "
                   "initialization, one-seed recovery, evaluation and closeout; grants in sequence)"],
        canonical_log_destination="logs/stages/stage-1/depth_end_residual_selection",
        classification_reason=(
            "Stage 1 by subject: which teacher blocks a depth-only initialization keeps (AGENTS.md 4.3); its "
            "recovery would run under the stage3_recovery entry without changing the study's stage."),
    ),
    dict(
        id="ffn_attention_allocation",
        kind="experiment",
        stage_id="1",
        status=("training and evaluation COMPLETE 2026-12-24 (faa_train_20261223_170329, $40.9459; build $0.5695), "
                "for review: two FFN / attention splits near SOB1's ~2x FFN + attention arm (FFN 3,200 / 24 query "
                "heads and FFN 4,480 / 8 query heads, 8 KV heads, 36 blocks), trained 9,701 steps at once on one pod "
                "with two L40S and evaluated in both modes; after recovery, static fluid core, seed 20260726: Q24 "
                "above the central split, Q8 below, in both modes (registered Holm decision). Not every registered "
                "analysis: the two new arms' untrained initializations were never evaluated formally on eval-set-1, "
                "so initialization damage and recovery are unmeasured (a design / execution deviation, kept)"),
        title="FFN / attention allocation: moving capacity between the FFN and attention at the same ~2x compression",
        question=("Near the ~2x FFN + attention baseline, does moving parameters from the FFN to attention, or from "
                  "attention to the FFN, change reasoning after the same recovery?"),
        canonical_config="configs/stages/stage-1/ffn_attention_allocation/design.json",
        evidence=[
            E("configs/stages/stage-1/ffn_attention_allocation/design.json",
              "the protocol: arms, selections, training, evaluation, analysis, storage", field="authorizes",
              equals="nothing"),
            E("configs/stages/stage-1/ffn_attention_allocation/selection.json",
              "the attention heads from the journal's recorded score table, the FFN steps and gates",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/ffn_attention_allocation/plans/structures.json",
              "the two structures from the real model implementation, sizes, memory and step estimates",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/ffn_attention_allocation/results/faa_quote.json",
              "the build and pair terms, caps, storage stages and funding", field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/ffn_attention_allocation/results/faa_formal_plan_check.json",
              "each formal plan differs from its expected plan in the initialization's identity alone", field="ok",
              equals=True),
            E("logs/stages/stage-1/ffn_attention_allocation/results/faa_analysis.json",
              "the registered decision from the sealed sets: three pairs per mode, Holm m = 3",
              field="decision._rule.m", equals=3),
        ],
        external_material=[
            "docs/stages/stage-1/ffn_attention_allocation/REVIEW.md -- the preparation report for review",
            "docs/stages/stage-1/ffn_attention_allocation/BUILD.md -- the build report and the formal plans for review",
            "docs/stages/stage-1/ffn_attention_allocation/RESULT.md -- the training, the formal evaluation and the "
            "registered analysis",
        ],
        decisions=["the maintainer's brief of 2026-12-23 (FFN / attention capacity allocation near the ~2x baseline; "
                   "$0 preparation only; two new arms trained at once on two L40S; stop at READY_FOR_REVIEW)",
                   "the maintainer's decision of 2026-12-23 (preparation accepted; $50 top-up; project cap $1,515 -> "
                   "$1,565; the quote repair, then faa_build only; faa_train after the build's review)",
                   "the maintainer's decision of 2026-12-23 (the build accepted; faa_train granted: training, both modes' "
                   "evaluation, analysis and closeout; seed 20260726 only)"],
        canonical_log_destination="logs/stages/stage-1/ffn_attention_allocation",
        classification_reason=(
            "Stage 1 by subject: the structural initialization's FFN / attention capacity allocation (AGENTS.md "
            "4.3); its recovery runs under the stage3_recovery entry without changing the study's stage."),
    ),
    dict(
        id="module_output_supervision",
        kind="experiment",
        stage_id="1",
        status=("coefficient diagnostic COMPLETE 2026-12-26 (mos_diag, $0.5034; sealed NO COEFFICIENT under the seven "
                "hard criteria); rule revision r1 ($0): lambda 3.8 PROPOSED and NOT FROZEN (open: joint / split "
                "gradient consistency, closed only with a recorded basis); the mos_numerics check prepared and "
                "dry-run, not granted; review plan only, mos_train not issued; for review (FAA's Q24 + per-token "
                "relative MSE on every block's attention and FFN output)"),
        title="Module-output supervision: Q24 recovered with each block's attention / FFN output supervised",
        question=("With Q24's structure, untrained init, data and recovery budget fixed, does supervising each block's "
                  "attention output and FFN output against the teacher's improve the recovered model's reasoning "
                  "and generation behaviour?"),
        canonical_config="configs/stages/stage-1/module_output_supervision/design.json",
        evidence=[
            E("configs/stages/stage-1/module_output_supervision/design.json",
              "the protocol: the arm, the term, the coefficient's status, the diagnostic, training, evaluation, "
              "analysis, storage", field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/module_output_supervision/results/mos_evidence.json",
              "the untrained Q24 init, the teacher, FAA's Q24 plan and run, its final and both sealed sets re-checked",
              field="ok", equals=True),
            E("logs/stages/stage-1/module_output_supervision/results/mos_plan_diff.json",
              "every leaf differing from FAA's Q24 plan is the auxiliary objective, its execution or the run's "
              "identity", field="ok", equals=True),
            E("logs/stages/stage-1/module_output_supervision/results/mos_quote.json",
              "the diagnostic's and the training's terms, caps, storage and funding (live read 2026-12-26)",
              field="authorizes", equals="nothing"),
        ],
        external_material=[
            "docs/stages/stage-1/module_output_supervision/REVIEW.md -- the preparation report for review",
        ],
        decisions=["the maintainer's brief of 2026-12-26 (Q24 + attention-output / FFN-output relative MSE; one "
                   "candidate, one seed; $0 preparation to READY_FOR_REVIEW; the diagnostic and the training as two "
                   "separate requests)"],
        canonical_log_destination="logs/stages/stage-1/module_output_supervision",
        classification_reason=(
            "Stage 1 by subject: a recovery objective of the structural initialization (AGENTS.md 4.3), compared with "
            "FAA's Q24 unit; its recovery runs under the stage3_recovery entry without changing the study's stage."),
    ),
    dict(
        id="multi_operator_initialization",
        kind="experiment",
        stage_id="1",
        status=("round 1 STOPPED by the maintainer 2026-12-29 (moi_train closed, $19.2782); robust calibration "
                "moi_recal COMPLETE ($0.329, closed); robust MOS recovery moi_robust_train_20261229_232138 COMPLETE "
                "2026-12-30 (kind closed): the hybrid with lambda 7.2 x the 68-term robust MOS vs Q24 + MOS on the "
                "570-item static fluid core, thinking 270 vs 294 (-4.21 pp, p 0.0485: mos_q24_BETTER), non-thinking "
                "223 vs 243 (-3.51 pp, p 0.089: NOT_DISTINGUISHED); one seed; round 1 (~2B) CLOSED by the maintainer "
                "2026-12-30 (Q24 + MOS the ~2B baseline); round 2 redirected 2026-12-30 (the ~1B proposal "
                "superseded): three ~1.66B candidates W24 / W16 / D24 from the untrained Q24 init; accepted in the "
                "2026-12-31 review; moi_r2_prep COMPLETE in two attempts ($1.5476, kind closed): lambda 1.4 / 2.4 / "
                "5.0 frozen with FFN exclusions, formal plans derived; the third review's three-pod parallel "
                "training COMPLETE 2027-01-01 (moi_r2_train closed, $63.0037 in all; a cross-pod relay allocator): "
                "thinking W24 217, W16 195, D24 205 of 570, every pair NOT_DISTINGUISHED (Holm m = 3; W24 - W16 "
                "+3.86 pp, p 0.057, Holm 0.170), the non-thinking family descriptive only (serial gate); all three "
                "below the ~2.029B Q24 + MOS baseline (294); round 2 CLOSED -- INCONCLUSIVE by the maintainer "
                "2027-01-01 after an independent review ($63.0095 settled; W24 the ~1.66B exploratory first choice, "
                "not a baseline; Q24 + MOS lambda 3.8 stays the baseline); round 3 (~1.39B: R3-W24 Q24 + FFN 896, "
                "R3-W16 Q16 + FFN 1,568, R3-D24 Q24 + FFN 1,920 on 28 blocks, from round 2's untrained W24 init) "
                "accepted in the 2027-01-01 review (FFN alignment 32 for round 3); moi_r3_prep COMPLETE in one "
                "attempt ($0.8644, kind closed): lambda 1.8 / 2.0 / 4.4 frozen, formal plans derived, the round's "
                "allocator created at $0; the formal training READY_FOR_REVIEW: need $81.4321, short $53.3997"),
        title="Multi-operator initialization: how width and depth share the parameter deletion at a fixed budget",
        question=("With the final parameter budget fixed, how should width (the existing attention + FFN initialization) "
                  "and depth (U-FL's uniform selection, previous-kept fill and recurrent sharing) share the deletion?"),
        canonical_config="configs/stages/stage-1/multi_operator_initialization/design.json",
        evidence=[
            E("configs/stages/stage-1/multi_operator_initialization/design.json",
              "the hybrid's training design: the arm, the term per logical call, the coefficient's status, the engine "
              "validation, the analysis, storage", field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/multi_operator_initialization/plans/structure.json",
              "the three stages' real-model counts, each step's deletion, the depth schedule, the estimates, round 2's "
              "feasibility", field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/multi_operator_initialization/results/moi_mos_compat.json",
              "the new module_output.py computes the sealed term bit for bit on the ordinary path (CPU)",
              field="status", equals="EQUAL"),
            E("logs/stages/stage-1/multi_operator_initialization/results/moi_plan_diff_seed2.json",
              "every leaf of the second seed's plan differing from seed 1's is the seed or this round's names",
              field="ok", equals=True),
            E("logs/stages/stage-1/multi_operator_initialization/results/moi_plan_diff_hybrid.json",
              "every leaf of the hybrid's expected plan differing from Q24 + MOS's is declared", field="ok", equals=True),
            E("logs/stages/stage-1/multi_operator_initialization/results/moi_quote.json",
              "the prep and pair requests' terms, caps, storage and funding (live read 2026-12-28T11:48Z)",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/multi_operator_initialization/results/moi_round2_slice_check.json",
              "round 2's slicing of the untrained Q24 init checked bit for bit against the teacher on real bytes ($0)",
              field="all_equal", equals=True),
            E("logs/stages/stage-1/multi_operator_initialization/results/moi_round2_quote.json",
              "round 2's three candidates' trainings priced by the launcher from their measured engineering steps, "
              "with funding and storage (live read 2026-12-31T09:31Z)", field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/multi_operator_initialization/results/moi_round2_analysis.json",
              "round 2's registered three-pair decision on the 570-item static fluid core, both modes, with the "
              "readings for the maintainer's questions 3-5", field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/multi_operator_initialization/results/moi_round2_parallel_storage.json",
              "round 2's parallel-training storage audit: the relay and dev box live, each way's worst-case peak and gap",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/multi_operator_initialization/results/moi_round2_calibration.json",
              "round 2's prep session adopted: per candidate its init record, outliers, lambda and engineering, every "
              "record checked", field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/multi_operator_initialization/results/moi_round3_slice_check.json",
              "round 3's slicing of round 2's untrained W24 init checked bit for bit against the teacher on real bytes "
              "($0)", field="all_equal", equals=True),
            E("logs/stages/stage-1/multi_operator_initialization/results/moi_round3_plan_diff.json",
              "every round-3 expected plan's training config equals round 2's but for the init, the names and the "
              "undetermined term", field="ok", equals=True),
            E("logs/stages/stage-1/multi_operator_initialization/results/moi_round3_quote.json",
              "round 3's prep and three trainings priced by the launcher from round 2's measured sessions, with "
              "funding and storage (live read 2027-01-01T12:29Z)", field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/multi_operator_initialization/results/moi_round3_parallel_storage.json",
              "round 3's three-pod storage audit: each way's worst-case peak against the live relay, the finals' "
              "placement", field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/multi_operator_initialization/results/moi_round3_entry_checks.json",
              "round 3's $0 entry checks: the launcher's budget and readiness, the isolated driver contract",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/multi_operator_initialization/results/moi_round3_calibration.json",
              "round 3's prep session adopted: per candidate its init record, outliers, lambda and engineering, every "
              "record checked", field="authorizes", equals="nothing"),
            E("logs/stages/stage-1/multi_operator_initialization/results/moi_round3_formal_plans.json",
              "round 3's three formal training plans with what each binds and the checks that make it standing",
              field="standing", equals=True),
            E("logs/stages/stage-1/multi_operator_initialization/results/moi_round3_init_errors.json",
              "round 3's initialization errors per point and position beside round 2's, D24's shared executions "
              "(descriptive)", field="round", equals=3),
        ],
        external_material=[
            "docs/stages/stage-1/multi_operator_initialization/PREPARATION.md -- the preparation report for review",
            "docs/stages/stage-1/multi_operator_initialization/ROBUST_RESULT.md -- round 1's robust MOS result and its "
            "2026-12-30 corrections",
            "docs/stages/stage-1/multi_operator_initialization/ROUND2_PREPARATION.md -- round 2's $0 preparation "
            "(W24 / W16 / D24 from the untrained Q24 init)",
            "docs/stages/stage-1/multi_operator_initialization/ROUND2_RESULT.md -- round 2's result, its 2027-01-01 "
            "corrections, D24's shared blocks, the frozen conclusions and the closure",
            "docs/stages/stage-1/multi_operator_initialization/ROUND3_PREPARATION.md -- round 3's $0 preparation "
            "(R3-W24 / R3-W16 / R3-D24 from round 2's untrained W24 init), with its post-review corrections",
            "docs/stages/stage-1/multi_operator_initialization/ROUND3_PREP_RESULT.md -- round 3's prep session, the "
            "frozen lambdas, the formal plans, the new quote; the formal training READY_FOR_REVIEW",
        ],
        decisions=["the maintainer's brief of 2026-12-27 (round 1: one hybrid at ~2B and Q24 + MOS seed 20260801 in "
                   "parallel; round 2 registered; $0 preparation only; deletions approximate, query heads >= 24)",
                   "the maintainer's brief of 2026-12-28 (round 1's hybrid: 24 heads, FFN 4,864, 28 blocks; round 2: "
                   "width-only ~1B, hybrid 2:1 and 3:1 registered; the preparation chain's limited repairs; $0 only)",
                   "the maintainer's second brief of 2026-12-28 (the takeover's source verification and the quote's "
                   "accounting first; moi_prep authorized at $1.5243 cumulative; attempt 1 failed, the next one over "
                   "the ceiling by $0.1155: stopped)",
                   "the maintainer's decisions of 2026-12-28 raising moi_prep to $1.6398, then $5.00 (「直接给你5美元，继续"
                   "直到成功」): attempt 3 COMPLETE",
                   "the maintainer's sixth brief of 2026-12-30 and its supplement (round 2 redirected: the ~1B proposal "
                   "superseded; W24, W16 and D24 from the untrained Q24 init, three pairs; $0 preparation only)",
                   "the maintainer's review of 2026-12-31 (the candidates and statistics accepted; the calibration "
                   "evidence's integrity, resume and engineering repaired at $0; moi_r2_prep authorized at $2.8576 + "
                   "$1.00; sequential single-L40S training W24 -> W16 -> D24 with each final relocated to the dev box)",
                   "the maintainer's second review of 2026-12-31 (three independent single-L40S pods in parallel, cap "
                   "$1,705, conditional on a worst-case storage fit at $0: the condition fails; stopped at review)",
                   "the maintainer's third review of 2026-12-31 (three independent pods kept; historical relay weights "
                   "retired under 2.5; a cross-pod allocator with unified admission; launch directly once every "
                   "condition holds): built at $0, trained, evaluated and closed out 2027-01-01",
                   "the maintainer's acceptance of 2027-01-01 after an independent review (the $0 corrections of the "
                   "training-scale readings, D24's position map and the causal wording; D24's eight shared blocks; "
                   "FAA Q8 retired; round 2 CLOSED -- INCONCLUSIVE, no second seed, no new test)",
                   "the maintainer's brief of 2027-01-01 after round 2's closeout review (round 3: three ~1.39B "
                   "candidates from round 2's untrained W24 init, the same recovery recipe, three pods; $0 design, "
                   "implementation, entry checks and quote only, stopped at READY_FOR_REVIEW)",
                   "the maintainer's review of round 3's preparation of 2027-01-01 (the design and the 32 alignment "
                   "accepted; three $0 fixes; moi_r3_prep authorized at $2.777 + $1.00; after it the $0 formal "
                   "plans and a new quote; no moi_r3_train grant, top-up or cap raise)"],
        canonical_log_destination="logs/stages/stage-1/multi_operator_initialization",
        classification_reason=(
            "Stage 1 by subject: a structural initialization composed of the width and depth operators (AGENTS.md "
            "4.3), recurrent sharing used as an initialization before any recovery (4.8's boundary); its recovery runs "
            "under the stage3_recovery entry without changing the study's stage."),
    ),
]

#: ---------------------------------------------------------------------------
#: STAGE 2 -- offline warm-up data (AGENTS.md 4.4)
#: ---------------------------------------------------------------------------
STAGE_2 = [
    dict(
        id="stage2_offline_mixture",
        kind="pipeline-activity",
        stage_id="2",
        status="complete — v0 and v1 built",
        title="Offline warm-up / distillation mixtures v0 and v1",
        canonical_config="data/stages/stage-2/stage2_v1/stage2_offline_v1.manifest.json",
        evidence=[
            E("data/stages/stage-2/stage2/stage2_offline_v0.manifest.json",
              'purpose: "Stage 2 offline warm-up/distillation data for post-init '
              'student recovery (Stage 3+); grouped by training use"'),
            E("data/stages/stage-2/stage2_v1/stage2_offline_v1.manifest.json",
              'purpose: "Stage 2 offline mixture v1: approved ~4.5x train '
              'scale-up for data-limited Stage 3 recovery"'),
            E("scripts/shared/data/build_stage2_v0.py", "the v0 builder"),
            E("scripts/shared/data/build_stage2_v1.py", "the v1 builder"),
            E("artifacts/stages/stage-2/v0/dry_run_v1_report.json", "its build gate"),
        ],
        external_material=[
            "data/stages/stage-2/stage2/, data/stages/stage-2/stage2_v1/ — mixtures and manifests, beside the "
            "data they describe",
            "data/stages/stage-3/stage3_pilot/, artifacts/stages/stage-2/v2/ — the teacher-generated "
            "corpus pilot",
            "artifacts/stages/stage-2/v0/ — build console and dry-run reports",
        ],
        decisions=[
            "logs/stages/stage-2/history/decisions.md — 2026-07-21: Stage 2 offline mixture v0, "
            "grouped public sources, no teacher-generated data",
            "logs/stages/stage-2/history/decisions.md — 2026-07-21: offline data rendering, "
            "assistant-span masking, empty-think targets",
            "logs/stages/stage-2/history/decisions.md — 2026-07-26: Stage 2 mixture v1, approved "
            "4x scale-up, carry-plus-fresh design, named val sets",
            "logs/stages/stage-2/history/decisions.md — 2026-08-01: difficulty-aware mixture "
            "replaces equal four-way balance",
        ],
        canonical_log_destination=None,
        classification_reason=(
            "Data production, not a study of it. Its records are the dataset "
            "manifests, which live beside the data by the same rule that keeps "
            "configs in `configs/`, plus four decision records. The two "
            "2026-07 build notes were folded into the historical index and the "
            "decision log; nothing is reconstructed to give the stage a run."),
    ),
    dict(
        id="reasoning_data",
        kind="experiment",
        stage_id="2",
        status=("H1 CLOSED AT ITS SCIENTIFIC TERMINAL 2026-10-24: the frozen decision is NOT_RESOLVED "
                "(FLOOR) -- B - A = +0.0053 on static fluid correctness (95% CI -0.0009 to +0.0136), A 0.44% / "
                "B 0.96%, both arms at the floor; deduction INCONCLUSIVE (FLOOR_A); interactive 0/144 "
                "(exploratory). P1 ($3.33) and P1t ($0.64) generated arm B's @v3 data; P1g passed; P2's four "
                "formal units completed on an A100 ($17.64 in sessions + $4.20 reserved storage of the $50 "
                "phase grant). The four checkpoints stay on the network volume. A floor diagnostic "
                "(plans/h3_candidates.json) awaits the maintainer. 34 pods / $58.33 unattributed"),
        title="Stage-2 verified teacher-native reasoning data, measured through "
              "Stage-3 controlled recovery",
        question=("Under one fixed initialization and the fixed historical "
                  "recovery recipe, does verified teacher-native reasoning data "
                  "lift a 0.6B student off the fluid-reasoning floor where "
                  "corpus_v2 left it, and how does that scale over a nested "
                  "0.86M-5.50M ladder?"),
        canonical_config="configs/stages/stage-2/reasoning_data/corpus_spec.json",
        evidence=[
            E("logs/stages/stage-2/reasoning_data/audit/asset_audit.json",
              "the $0 audit of corpus_v2, the historical ladder, base_pool_v1, "
              "teacher_cal and the E1 fluid scores under the new target "
              "contract and the isolation rules",
              field="schema", equals="aadistill.stage2.reasoning_data.asset_audit/v1"),
            E("logs/stages/stage-2/reasoning_data/audit/packing_dry_run.json",
              "the master-ladder builder run on existing material: the old "
              "arm cut at 2.96M and the 519 fluid units, token-exact against "
              "base_pool_v1, read back through the trainer's own reader",
              field="schema", equals="aadistill.stage2.reasoning_data.packing_dry_run/v1"),
            E("data/stages/stage-2/reasoning_data/tasks/train_tasks_v2.manifest.json",
              "the verifiable primary-axis task pool: calibration-split "
              "families less the three R9 excludes, the training seed range, "
              "isolation rules R0-R9 passed",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/plans/initialization_selection.json",
              "the fixed-initialization proposal by Pareto dominance on the "
              "searches' step-0 objectives; no recovered outcome read",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/plans/comparison_design.json",
              "the PROPOSED 2.96M old-vs-new treatment comparison",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/plans/ladder_plan.json",
              "the PROPOSED nested data ladder",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/plans/cost_forecast.json",
              "GPU, CPU and storage forecast from measured rates",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/plans/durability_plan.json",
              "what must survive and where; the relay's measured headroom",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/plans/authorization_proposal.json",
              "the H1 application: decisions and phased budget the maintainer is asked for",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/assets/d4_top1_materialization.json",
              "H1's fixed initialization: method and materialization identity, "
              "relay metadata and a hash-verified dev-box read-back",
              field="verified", equals=True),
            E("logs/stages/stage-2/reasoning_data/budget/h1_budget_position.json",
              "records, provider billing, resources and balance, with every "
              "pod no run record created attributed from existing evidence",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/plans/h1_accounting.json",
              "U, E, C, steps and effective batch for both arms (A measured, "
              "B estimated) under the frozen and the matched contract",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/plans/h3_candidates.json",
              "TIP registered as an H3 research candidate, not implemented",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/audit/external_source_samples.json",
              "the named external generators' $0 validation samples: teacher-"
              "token lengths, gold leakage, scorer partial credit, and R1/R2 "
              "isolation against eval-set-1",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/audit/code_verifier_check.json",
              "the code verifier calibrated on MBPP's human reference solutions, "
              "inside the sandbox teacher code will run in",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/audit/generation_adapter_validation.json",
              "the post-generation path (verify, assess, select, whole-unit "
              "sessions, pack) run on the 672 Stage-0 teacher records",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/audit/external_tasks_validation.json",
              "an isolated third-party export turned into tasks that pass "
              "isolation rules R0-R9, with every drop counted",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/plans/source_plan.json",
              "each corpus variant's per-source targets, approval state and "
              "shortfalls against the built pools",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/plans/generation_plan.json",
              "P1's generation list: verifiable tasks per cell, named rate "
              "bases, the token upper bound and the run inputs' hashes",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/audit/arm_b_chain_validation.json",
              "the generation-to-pack chain run end to end on real teacher "
              "text at $0 (not arm B)",
              field="authorizes", equals="nothing"),
            E("data/stages/stage-2/reasoning_data/tasks/external_tasks_v1.manifest.json",
              "the demand-sized third-party pool from isolated exports, "
              "isolation rules R0-R9 passed",
              field="authorizes", equals="nothing"),
            E("data/stages/stage-2/reasoning_data/tasks/supporting_reuse_v1.selection.manifest.json",
              "the corpus_v2 targets B reuses: ids and hashes only, each "
              "re-verified under B's contract",
              field="authorizes", equals="nothing"),
            E("data/stages/stage-2/reasoning_data/tasks/external_tasks_v2.manifest.json",
              "the third-party pool with whole-answer comparator types, "
              "isolation rules R0-R9 passed (supersedes v1)",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/runs/h1gen_20261022_190653/closeout/outcome.json",
              "P1's outcome: shards re-hashed, both passes complete, cost, provider "
              "teardown confirmation and the reconciliation after it",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/audit/p1v_verification.json",
              "P1v: verified and selected units, the isolation recheck with the "
              "teacher text, supply per cell and the gaps",
              field="authorizes", equals="nothing"),
            E("configs/stages/stage-2/reasoning_data/h1_units.json",
              "the four formal units, their packs' identities and the "
              "driver's launch refusals",
              field="authorizes", equals="nothing"),
            E("configs/stages/stage-2/reasoning_data/corpus_v2_candidate.json",
              "the maintainer's $0 feasibility candidate @v2: its own id and "
              "salt, its base named by sha256, never the chosen variant",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/audit/corpus_v2_feasibility.json",
              "@v2 on the formal ladder: the refusal, every cell's supply, "
              "run-dry point and validation units, independence, isolation, "
              "and plan 2's stand-in forecast",
              field="authorizes", equals="nothing"),
            E("configs/stages/stage-2/reasoning_data/corpus_v3.json",
              "@v3, arm B's corpus (the maintainer's choice of plan 2): @v1's "
              "capability shares, analogy from the project generator alone, the "
              "de-allocated cells named; frozen by P1t's plan",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/plans/abstract_topup_application.json",
              "plan 2's paid top-up application, priced from P1's measured "
              "session; not authorized",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/plans/p1t/generation_plan.json",
              "P1t's frozen list: the application's 59 unused tasks re-drawn by "
              "P1's rule, P1's pools and protocol, its own launch identity",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/plans/p1t/authorization_request.json",
              "what a P1t grant must name: run, launch identity, harness, the "
              "launcher's budget at P1's price, provider occupancy; not authorized",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/runs/h1p1t_20261023_094007/closeout/outcome.json",
              "P1t's outcome: shards re-hashed, both passes complete, cost, provider "
              "teardown confirmation and the reconciliation after it",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/audit/code_reverification_h1gen_20261022_190653.json",
              "P1's saved MBPP programs judged by code verifier v2 and v3 in the "
              "probed sandbox, nothing regenerated: every verdict and the ones that moved",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/audit/code_verifier_check_v3.json",
              "code verifier v3 on MBPP's own references and mutants",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/analyses/h1_result.json",
              "H1's result: the frozen decision on the four formal units, every fluid axis "
              "and tier, every capability apart, and the accounting",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/runs/h1p1g_20261023_191644/closeout/outcome.json",
              "P1g's outcome: the passed GPU validation's cost, evidence and teardown",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/runs/h1p2b_20261023_205037/closeout/outcome.json",
              "P2's B session: both B units complete, evidence re-hashed, cost, teardown",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/runs/h1p2a_20261023_232905/closeout/outcome.json",
              "P2's A session: both A units complete, evidence re-hashed, cost, teardown",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/reasoning_data/audit/corpus_v3_feasibility.json",
              "@v3 on the formal ladder from P1 + P1t: both sessions' admission and "
              "provenance, the set-aside unit, every cell's supply, independence, "
              "isolation, and arm B's built pack",
              field="authorizes", equals="nothing"),
        ],
        external_material=[],
        decisions=["logs/stages/stage-2/reasoning_data/budget/decisions.md -- 2026-10-21: Stage-2/3 "
                   "reasoning-data round opened at $0: audit, contracts and a "
                   "PROPOSED design",
                   "logs/stages/stage-2/reasoning_data/budget/decisions.md -- 2026-10-21: Maintainer: H1 "
                   "fixes D4 Top-1; budget and durability first; TIP as an H3 "
                   "candidate",
                   "logs/stages/stage-2/reasoning_data/budget/decisions.md -- 2026-10-22: Independent review "
                   "of H1 preparation: eight targeted corrections at $0, no "
                   "paid authorization",
                   "logs/stages/stage-2/reasoning_data/budget/decisions.md -- 2026-10-22: Maintainer: H1 "
                   "design choices (arm B = stage2.reasoning_master@v1, "
                   "interactive exploratory); two corrections and the P1 + P1v "
                   "application at $0",
                   "logs/stages/stage-2/reasoning_data/budget/decisions.md -- 2026-10-22: Maintainer: P1 must "
                   "be launchable; comparators, completion-time saving and launch "
                   "wiring at $0, final P1 + P1v application",
                   "logs/stages/stage-2/reasoning_data/budget/decisions.md -- 2026-10-22: Maintainer: two "
                   "launch-boundary checks before any P1 grant",
                   "logs/stages/stage-2/reasoning_data/budget/decisions.md -- 2026-10-22: Maintainer: H1 P1 + "
                   "P1v formally authorized; P1 executed ($3.33), P1v stopped at "
                   "four short cells",
                   "logs/stages/stage-2/reasoning_data/budget/decisions.md -- 2026-10-23: Maintainer: a $0 "
                   "corpus revision before any top-up; @v2 infeasible, plan 2 "
                   "applied for",
                   "logs/stages/stage-2/reasoning_data/budget/decisions.md -- 2026-10-23: Maintainer: B's "
                   "corpus is @v3; P1t prepared at $0 for a separate grant",
                   "logs/stages/stage-2/reasoning_data/budget/decisions.md -- 2026-10-23: Maintainer review of "
                   "P1t: the all-in bound and complete-run admission ($0)",
                   "logs/stages/stage-2/reasoning_data/budget/decisions.md -- 2026-10-23: Maintainer: H1 P1t "
                   "authorized; P1t executed ($0.64), arm B's pack built, M1 "
                   "measured, code verifier v3",
                   "logs/stages/stage-2/reasoning_data/budget/decisions.md -- 2026-10-23: Maintainer: H1 P1g "
                   "+ P2 authorized ($50); protocol frozen; P1g passed; P2 started",
                   "logs/stages/stage-2/reasoning_data/budget/decisions.md -- 2026-10-24: H1 P2 executed: the "
                   "frozen decision is NOT_RESOLVED (FLOOR); scientific terminal"],
        canonical_log_destination="logs/stages/stage-2/reasoning_data",
        classification_reason=(
            "Stage 2 by subject and product: it varies the offline training "
            "DATA a recovered student is taught with (AGENTS.md 4.4, "
            "reasoning-transfer priority). Stage-3 recovery and eval-set-1 are "
            "its instruments, as Stage-3 probes were for the Stage-0 and "
            "Stage-1 experiments."),
    ),
    dict(
        id="teacher_modes",
        kind="experiment",
        stage_id="2",
        status=("$0 READY 2026-10-27, NOT AUTHORIZED: the hybrid Qwen3-4B identity and both modes "
                "pinned; token-in/token-out documents, document-isolated packing, kd_scope "
                "assistant on generated tokens and the preclosed think state implemented and "
                "host-validated; the re-rendered H1-PA path audited (0 of 767 sessions trained on "
                "exactly the generated tokens); design and decision rule drafted; A-E engineering "
                "validation ($3.50 cap) and the formal phases ($60.00 total) applied for"),
        title="Hybrid teacher: thinking against non-thinking distillation (Research A)",
        question=("With one hybrid teacher, one student architecture, one common initialization "
                  "and one recipe, does the teacher's native thinking or non-thinking "
                  "distribution give a small student better fluid-reasoning correctness -- on "
                  "the same tasks, and at the same training compute?"),
        canonical_config="configs/stages/stage-2/teacher_modes/design.json",
        evidence=[
            E("configs/stages/stage-2/teacher_modes/teacher_identity.json",
              "the hybrid teacher's revision, hashes, template, vocabulary and both modes",
              field="authorizes", equals="nothing"),
            E("configs/stages/stage-2/teacher_modes/design.json",
              "modes, token protocol, packing, supervision, tasks, initialization, arms, "
              "recovery and evaluation",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/teacher_modes/audit/token_identity_audit.json",
              "the re-rendered path against the generated tokens on H1-PA's data, and "
              "isolated packing on real documents",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/teacher_modes/plans/preregistration.json",
              "comparisons S and C, the decision rule and the data-budget rules",
              field="authorizes", equals="nothing"),
            E("logs/stages/stage-2/teacher_modes/plans/application.json",
              "the engineering and formal requests and the project-cap consequence",
              field="authorizes", equals="nothing"),
        ],
        external_material=[],
        decisions=["logs/stages/stage-2/teacher_modes/budget/decisions.md -- 2026-10-27: the next research programme "
                   "(Research A and B) opened at $0"],
        canonical_log_destination="logs/stages/stage-2/teacher_modes",
        classification_reason=(
            "Stage 2 by subject and product: which native teacher distribution the offline "
            "training data is generated from (AGENTS.md 4.4). The initialization, Stage-3 "
            "recovery and eval-set-1 are its instruments."),
    ),
]

#: ---------------------------------------------------------------------------
#: STAGE 3 -- student recovery (AGENTS.md 4.5)
#: ---------------------------------------------------------------------------
def _s3(id, kind, status, title, section, **kw):
    d = dict(id=id, kind=kind, stage_id="3", status=status, title=title,
             canonical_config=kw.pop("canonical_config", None),
             evidence=kw.pop("evidence", []),
             external_material=kw.pop("external_material", []),
             decisions=kw.pop("decisions", []),
             canonical_log_destination=kw.pop("canonical_log_destination", None),
             classification_reason=kw.pop("classification_reason", ""))
    d["index_section"] = section
    assert not kw, kw
    return d


#: Every config directly under `configs/stages/stage-3/` declares `stage3_recovery`, so
#: config location settles the stage for everything below it. What each row adds
#: is the *kind*: which of these is an experiment, and which is not.
STAGE_3 = [
    _s3("recovery", "pipeline-activity", "complete",
        "Stage-3 sub-stage 1 — FFN + norm recovery (`s1_ffn_norm`)", "§3",
        canonical_config="configs/stages/stage-3/recovery.json",
        evidence=[E("configs/stages/stage-3/recovery.json",
                    'declares stage "stage3_recovery", run_name "recovery"',
                    field="stage", equals="stage3_recovery"),
                  E(INDEX, "§3 lists `s1_ffn_norm` (660 steps), holdout 4.21, "
                           "gate passed")],
        classification_reason=(
            "The recovery recipe the stage exists to run, not an experiment "
            "about it. Every E-series experiment forks from its line.")),
    _s3("s2_ab", "pipeline-activity", "complete",
        "Stage-3 sub-stage 2 sizing — freeze-set A/B (`s1_ext_v0` vs `s2_blocks_v0`)", "§3",
        evidence=[E("artifacts/stages/stage-3/s1_ext_v0/run_manifest.json", "arm A, the continuation control"),
                  E("artifacts/stages/stage-3/s2_blocks_v0/run_manifest.json", "arm B, attention unfrozen"),
                  E(INDEX, "§3: freeze-set sizing; attention-unfrozen adopted")],
        decisions=["logs/stages/stage-3/history/decisions.md — 2026-07-25: Stage 3 sub-stage 2 "
                   "sizing, fixed-budget A/B from s1@660"],
        classification_reason=(
            "A sizing decision for the stage's own recovery recipe — which "
            "tensors to unfreeze — taken before the E-series existed. Recorded "
            "as pipeline activity, with its decision record.")),
    _s3("s2v1_from_init", "pipeline-activity", "complete",
        "Stage-3 sub-stage 2 on mixture v1 — the standing branch point", "§3",
        canonical_config="configs/stages/stage-3/s2v1_from_init.json",
        evidence=[E("configs/stages/stage-3/s2v1_from_init.json",
                    'declares stage "stage3_recovery"',
                    field="stage", equals="stage3_recovery"),
                  E("artifacts/stages/stage-3/s2v1_from_init/run_manifest.json", "its run"),
                  E(INDEX, "§3: holdout 3.8285 at step_002700, the standing "
                           "branch point")],
        decisions=["logs/stages/stage-3/history/decisions.md — 2026-07-27: Stage 3 sub-stage 2 "
                   "verdict on mixture v1"],
        classification_reason=(
            "The stage's own recovery run on mixture v1. Its checkpoint is an "
            "input to later experiments, which does not make it one.")),
    _s3("ttb", "experiment", "complete — diagnostic, no route claim",
        "Teacher-native vs public target, 2x2 from the Stage-1 init", "§5",
        evidence=[E("artifacts/stages/stage-3/ttb_ctrl_a/run_manifest.json", "control arm, seed a"),
                  E("artifacts/stages/stage-3/ttb_treat_a/run_manifest.json", "treatment arm, seed a"),
                  E(INDEX, "§5.2: the corrected baseline forked from the pinned "
                           "Stage-1 init, and §5.3 the unrestricted pilot that "
                           "voided its apparent result")],
        classification_reason=(
            "Its own question (which target style), its own arms, its own "
            "verdict. Four run directories, no config directory and no log "
            "directory — it predates both.")),
    _s3("p0_real", "experiment", "complete",
        "P0-real — the first full-scope KD recovery arms", "§16, §17",
        evidence=[E("artifacts/audit/three_mode/P0-real-sa", "its retained evaluation"),
                  E("artifacts/audit/three_mode/P0-real-sb", "second seed"),
                  E(INDEX, "§17.1: \"P0-real's immutable manifests\"; P0-assistant "
                           "differs from it only in `loss.kd_scope`, `run_name`, "
                           "`out_dir`, `_purpose`")],
        classification_reason=(
            "A real training experiment whose checkpoints were later reclaimed. "
            "Its evaluation survives under artifacts/audit/three_mode/, and the "
            "index treats it as the baseline P0-assistant and D0 are measured "
            "against.")),
    _s3("d0", "experiment", "complete",
        "D0 — no-training diagnostics on P0-real-sa/sb", "§16",
        evidence=[E(INDEX, "§16: D0, 2026-08-04, $1.15"),
                  E("artifacts/audit/three_mode/P0-real-sa",
                    "the checkpoints it diagnosed")],
        classification_reason=(
            "Its own section, its own budget line and its own verdict "
            "(\"evidence supports proceeding to the assistant-only KD-scope P0 "
            "arms\"). It trains nothing — a diagnostic experiment is still an "
            "experiment, as E6 also is.")),
    _s3("p0", "experiment", "complete — does not beat P0-real",
        "P0-assistant — assistant-only KD with assistant-token normalization", "§17",
        canonical_config="configs/stages/stage-3/p0/p0_assistant_sa.json",
        evidence=[E("configs/stages/stage-3/p0/p0_assistant_sa.json",
                    'declares stage "stage3_recovery", run_name "p0_assistant_sa"',
                    field="stage", equals="stage3_recovery"),
                  E("artifacts/stages/stage-3/p0_assistant_sa/run_manifest.json", "seed a run"),
                  E("artifacts/stages/stage-3/p0_assistant_sb/run_manifest.json", "seed b run"),
                  E(INDEX, "§17: 2026-08-05, $2.75, no arm clears the P0-real "
                           "seed spread")],
        classification_reason=(
            "An experiment: one question (does assistant-only KD scope help), "
            "two seed arms, a registered comparison and a verdict. `sa`/`sb` are "
            "its arms, not two experiments.")),
    _s3("p2", "experiment", "complete — adopted as a protocol",
        "P2-ceheavy — swapping the CE/KD loss weights", "§18",
        canonical_config="configs/stages/stage-3/p2/p2_ceheavy_sa.json",
        evidence=[E("configs/stages/stage-3/p2/p2_ceheavy_sa.json",
                    'declares stage "stage3_recovery", run_name "p2_ceheavy_sa"',
                    field="stage", equals="stage3_recovery"),
                  E("artifacts/stages/stage-3/p2_ceheavy_sa/run_manifest.json", "seed a run"),
                  E("configs/stages/stage-3/e4/e4_p2_r1600k_sa.json",
                    "E4 reuses the protocol this experiment established, at "
                    "another rung — a different experiment, same recipe"),
                  E(INDEX, "§18: 2026-08-05, $2.88")],
        classification_reason=(
            "Both an experiment and a protocol. The experiment P2-ceheavy "
            "established the CE-heavy recipe; `e4` and `e6b` are separate "
            "experiments that reuse it, which is why `p2` appearing inside "
            "`e4_p2_r1600k_sa` does not make E4 part of P2.")),
    _s3("e1", "experiment", "complete",
        "Experiment 1 — data-scaling matrix, 24 arms", "§11",
        canonical_config="configs/stages/stage-3/e1/e1_r1600k_sa_pca.json",
        evidence=[E("configs/stages/stage-3/e1/e1_r1600k_sa_pca.json",
                    'declares stage "stage3_recovery"',
                    field="stage", equals="stage3_recovery"),
                  E("logs/stages/stage-3/e1/analyses/e1_test_cases.md", "its analyses"),
                  E(INDEX, "§11: COMPLETE 2026-08-02, 24 arms, $47.6")],
        canonical_log_destination="logs/stages/stage-3/e1",
        classification_reason="Config location; 24 arms across 6 rungs x 2 inits x 2 seeds."),
    _s3("e2", "experiment", "phase 1 complete; phases 2-3 never authorized",
        "Experiment 2 — three sequential 0.86M diagnostics", "§12",
        canonical_config="configs/stages/stage-3/e2/e2_d1_sa_pca.json",
        evidence=[E("configs/stages/stage-3/e2/e2_d1_sa_pca.json",
                    'declares stage "stage3_recovery", run_name "e2_d1_sa_pca"',
                    field="stage", equals="stage3_recovery"),
                  E("configs/stages/stage-3/e2/e2_d1_sb_pca.json", "the second seed arm"),
                  E("artifacts/stages/stage-3/e2_d1_sa_pca/run_manifest.json",
                    "D1 ran: its run manifest and train log are on disk"),
                  E("artifacts/stages/stage-3/e2_d1_corpus_audit.json", "its corpus audit"),
                  E("artifacts/stages/stage-3/e2_selection_rule_audit.json", "its selection-rule audit"),
                  E("logs/stages/stage-3/e2/plans/PROPOSAL.md",
                    "its phases 2-3 proposal, registered and never authorized; "
                    "two builders name it as their pre-registration"),
                  E(INDEX, "§12: phase 1 COMPLETE 2026-08-04; phases 2-3 unauthorized")],
        decisions=["logs/stages/stage-3/e2/budget/decisions.md — 2026-08-03: Experiment 2 is three "
                   "sequential 2.96M diagnostics, not a mixture study",
                   "logs/budget/decisions.md — e2_d1_sb_pca@127 holds the best "
                   "held-out NLL of its lineage with 98.7% degeneration"],
        canonical_log_destination="logs/stages/stage-3/e2",
        classification_reason=(
            "A real experiment that RAN — two D1 arms, two audits, a decision "
            "record — and wrote no run logs of its own. Its one surviving "
            "document is the phases 2-3 proposal, which is a plan for this "
            "experiment and now sits in `plans/` under it; the directory holds "
            "that and nothing invented. Its runs remain absent because they "
            "were never recorded, not because they are filed elsewhere."),
    ),
    _s3("e3", "experiment", "complete",
        "Experiment 3 — restricting attention updates at the 0.86M rung", "§20",
        canonical_config="configs/stages/stage-3/e3/e3_a1_frozen_attn_sa.json",
        evidence=[E("configs/stages/stage-3/e3/e3_a1_frozen_attn_sa.json",
                    'declares stage "stage3_recovery"',
                    field="stage", equals="stage3_recovery"),
                  E("logs/stages/stage-3/e3/analyses/e3_registration.json", "its registration"),
                  E("artifacts/stages/stage-3/e3_a1_frozen_attn_sa/run_manifest.json", "A1 seed a")],
        canonical_log_destination="logs/stages/stage-3/e3",
        classification_reason="Config location; `a1`/`a2` are its arms."),
    _s3("e4", "experiment", "complete",
        "Experiment 4 — P2 CE-heavy scaled from the 0.86M to the 1.60M rung", "§21",
        canonical_config="configs/stages/stage-3/e4/e4_p2_r1600k_sa.json",
        evidence=[E("configs/stages/stage-3/e4/e4_p2_r1600k_sa.json",
                    'declares stage "stage3_recovery"',
                    field="stage", equals="stage3_recovery"),
                  E("logs/stages/stage-3/e4/analyses/e4_registration.json", "its registration"),
                  E("artifacts/stages/stage-3/e4_p2_r1600k_sa/run_manifest.json", "seed a run")],
        canonical_log_destination="logs/stages/stage-3/e4",
        classification_reason=(
            "Config location. It reuses the P2 protocol, which is a recipe it "
            "borrows, not the experiment it belongs to.")),
    _s3("e5", "experiment", "complete — 5 aborted attempts, then a result",
        "Experiment 5 — teacher-prefix continuation vs student-prefix recovery", "§22-§27",
        canonical_config="configs/stages/stage-3/e5/e5_c_sa.json",
        evidence=[E("configs/stages/stage-3/e5/e5_c_sa.json",
                    'declares stage "stage3_recovery"',
                    field="stage", equals="stage3_recovery"),
                  E("configs/stages/stage-3/e5/nested_rung.json",
                    "a second config location, added when the rung shape changed"),
                  E("logs/stages/stage-3/e5/analyses/e5_registration.json", "its registration"),
                  E(INDEX, "§27: COMPLETE 2026-08-07")],
        canonical_log_destination="logs/stages/stage-3/e5",
        classification_reason=(
            "Config location. `c`/`r` are its arms and attempts 1-5 are its "
            "runs, not six experiments.")),
    _s3("e6", "experiment", "complete",
        "Experiment 6 — the E1 PCA scale curve normalized onto the frozen battery", "§28",
        evidence=[E("logs/stages/stage-3/e6/analyses/e6_registration.json",
                    '`kind: "evaluation-only"`, `trains_anything: false`, and '
                    'five registered questions. Its arms cite E1\'s configs under '
                    'configs/stages/stage-3/e1/, so its subjects are Stage-3 recovery '
                    'checkpoints',
                    field="trains_anything", equals=False),
                  E("logs/stages/stage-3/e6/analyses/e6_results.json", "its results"),
                  E("logs/stages/stage-3/e6/analyses/e6_report.md", "its report"),
                  E(INDEX, "§28: COMPLETE 2026-08-08, $2.36")],
        canonical_log_destination="logs/stages/stage-3/e6",
        classification_reason=(
            "An experiment in its own right, NOT merely the predecessor named in "
            "e6b's provenance: it has its own registration, results and report, "
            "and its own section and budget line. It has no "
            "`configs/stages/stage-3/e6/` because it trained nothing and so needed no "
            "training config — its registration names the E1 configs it "
            "re-scored. Stage 3 by the subjects it evaluates."),
    ),
    _s3("e6b", "experiment", "complete",
        "Experiment 6b — P2 CE-heavy at the 2.96M rung", "§29",
        canonical_config="configs/stages/stage-3/e6b/e6b_p2_r2960k_sa.json",
        evidence=[E("configs/stages/stage-3/e6b/e6b_p2_r2960k_sa.json",
                    'declares stage "stage3_recovery"',
                    field="stage", equals="stage3_recovery"),
                  E("configs/stages/stage-3/e6b/provenance.json",
                    "names its parents under configs/stages/stage-3/e4/ and configs/stages/stage-3/e1/"),
                  E("logs/stages/stage-3/e6b/analyses/e6b_results.json", "its results"),
                  E(INDEX, "§29: 2026-08-09, $7.68, $0.56 over its authorization")],
        canonical_log_destination="logs/stages/stage-3/e6b",
        classification_reason=(
            "Config location. A separate experiment from E6 — it trains at a new "
            "rung, where E6 trained nothing — and separate from P2, whose "
            "protocol it reuses.")),
    _s3("e7", "experiment", "complete",
        "Experiment 7 — general language modelling restored; behaviour unmoved", "§31, §34",
        canonical_config="configs/stages/stage-3/e7/e7_control_r1600k_sa.json",
        evidence=[E("configs/stages/stage-3/e7/e7_control_r1600k_sa.json",
                    'declares stage "stage3_recovery"',
                    field="stage", equals="stage3_recovery"),
                  E("logs/stages/stage-3/e7/analyses/e7_preregistration.md", "its preregistration"),
                  E("logs/stages/stage-3/e7/history/e7_canary", "its canary session"),
                  E(INDEX, "§34: 2026-08-09, $10.49")],
        canonical_log_destination="logs/stages/stage-3/e7",
        classification_reason="Config location; control/fineweb are its arms."),
    _s3("e8", "experiment", "complete",
        "Experiment 8 — contribution-guided depth initialization", "§35, §36",
        canonical_config="configs/stages/stage-3/e8/e8_contrib_r2960k_sa.json",
        evidence=[E("configs/stages/stage-3/e8/e8_contrib_r2960k_sa.json",
                    'declares stage "stage3_recovery"',
                    field="stage", equals="stage3_recovery"),
                  E("configs/stages/stage-3/e8/arms.json", "defines its arms"),
                  E("logs/stages/stage-3/e8/analyses/e8_step0_report.md", "its step-0 report"),
                  E("logs/stages/stage-3/e8/plans/e8_preregistration.md",
                    "the original 2.96M preregistration, cancelled before execution")],
        canonical_log_destination="logs/stages/stage-3/e8",
        classification_reason=(
            "Config location. It initializes from a contribution-guided depth "
            "map — a Stage-1 operator — and its subject is whether that map "
            "recovers better, which is a Stage-3 question about recovery.")),
    _s3("e8a", "arm", "complete",
        "E8 arm A", "§36",
        evidence=[E("configs/stages/stage-3/e8/arms.json", "defines the arms; A is one of them"),
                  E("configs/stages/stage-3/e8/artifacts_a.json", "arm A's artifact list"),
                  E("configs/stages/stage-3/e8/completion_markers_a.json", "arm A's markers"),
                  E("logs/stages/stage-3/e8/analyses/e8a_session_evidence.json",
                    "its session evidence, filed with E8")],
        canonical_log_destination="logs/stages/stage-3/e8",
        classification_reason=(
            "An ARM of E8, not an experiment: it has no arms file, no "
            "registration and no verdict of its own, and its files are E8's "
            "`*_a.json` half. Not counted in the experiment totals."),
    ),
    _s3("e8b", "experiment", "strategically terminated — no valid comparison",
        "E8b — depth-map x compression interaction", "§37-§42",
        canonical_config="configs/stages/stage-3/e8b/e8b_dc_r1600k_sa.json",
        evidence=[E("configs/stages/stage-3/e8b/e8b_dc_r1600k_sa.json",
                    'declares stage "stage3_recovery"',
                    field="stage", equals="stage3_recovery"),
                  E("configs/stages/stage-3/e8b/arms.json", "its four arms DC/DP/FC/FP"),
                  E("logs/stages/stage-3/e8b/analyses/e8b_analysis.json", "its analysis"),
                  E("logs/stages/stage-3/e8b/plans/e8b_preregistration.md", "its preregistration"),
                  E(INDEX, "§41: DP-sa trained, DC-sa OOM'd, 80 GB is marginal")],
        canonical_log_destination="logs/stages/stage-3/e8b",
        classification_reason=(
            "Config location. `s1`-`s4` are its paid sessions and DC/DP/FC/FP "
            "its arms; a terminated experiment is still one experiment.")),
    _s3("p1", "alias", "n/a",
        "P1 — a name for existing checkpoints", "§17.5",
        evidence=[E("artifacts/audit/three_mode/P1-1600k-sa",
                    "retained under the P1 name"),
                  E(INDEX, "§17.5: \"P1 aliases the P0-real arms, not the "
                           "P0-assistant arms... Nothing is retrained; P1 is a "
                           "name for existing checkpoints\"")],
        classification_reason=(
            "Not an experiment: nothing was trained and no question was asked. "
            "A label over checkpoints that already existed. Not counted."),
    ),
]

#: ---------------------------------------------------------------------------
#: Genuinely stage-neutral: infrastructure whose subject is the machine, the
#: provider or the transport, not any pipeline stage.
#: ---------------------------------------------------------------------------
SHARED = [
    dict(
        id="device_canary",
        kind="stage-neutral",
        stage_id=None,
        status="terminated — two authorized sessions, zero canary runs",
        title="Provider / device canary",
        canonical_config=None,
        evidence=[E("logs/shared/validations/device-canary/autoinit_device_canary_session.json",
                    "its session record")],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/shared/validations/device-canary",
        classification_reason=(
            "Its subject is whether a rented machine can run the stack at all. "
            "No stage owns it, and any session may need it."),
    ),
    dict(
        id="relay_mirror",
        kind="stage-neutral",
        stage_id=None,
        status="complete",
        title="Artifact relay mirror verification",
        canonical_config=None,
        evidence=[E("logs/shared/validations/relay-mirror/relay_mirror_verification.json",
                    "the verification record")],
        external_material=[],
        decisions=[],
        canonical_log_destination="logs/shared/validations/relay-mirror",
        classification_reason=(
            "Its subject is the artifact transport between the dev box, the "
            "relay and paid pods. Stage 1 and Stage 3 both used it; neither "
            "owns it."),
    ),
]

#: What each experiment asked OF ITS STAGE, in one line. A stage README that
#: lists fifteen identifiers and their status tells a first-time reader how much
#: was done and nothing about what was being found out. Every line below is the
#: question recorded for that experiment in `logs/state/experiment_index.md`;
#: `verify()` requires one for every row classified `experiment`, so a new
#: experiment cannot be added without saying what it is for.
QUESTIONS = {
    "phase_a": "Under one fixed calibration distribution, which initialization "
               "operator path gives the best behavioural starting point?",
    "phase_b": "Does the preferred composition change when the calibration "
               "distribution is allowed to vary?",
    "continuation_b": "Which Phase-B candidate wins once the behavioural "
                      "comparison is carried to rung 2?",
    "recovery_continuation": "Finished under the repaired harness, which of "
                             "Phase A's searched states survive?",
    "phase_c1": "Does a replacement ATTENTION operator beat the frozen "
                "incumbent with every other operator held on a fixed path?",
    "phase_c2_baseline_completion":
        "What does the frozen C1 treatment baseline B score on the same "
        "state_eval suite the five selected Search-1 candidates were measured "
        "on -- so that the B→C comparison Attempt 4 collected its ranking to "
        "ask can finally be computed?",
    "phase_c2": "With that ATTENTION operator now fixed, does re-optimizing "
                "the operator order and ATTENTION's calibration profile beat "
                "the frozen C1 treatment?",
    "ttb": "Teacher-native targets or public targets — which recovers better "
           "from the Stage-1 init?",
    "p0_real": "What does full-scope KD recovery reach from the pinned init?",
    "d0": "What can the P0-real checkpoints be shown to do without training "
          "anything further?",
    "p0": "Does restricting the KD scope to assistant tokens, normalized over "
          "assistant tokens, help?",
    "p2": "Does swapping the CE/KD loss weights toward CE improve recovery?",
    "e1": "How does recovery scale with the supervised token budget, and does "
          "structural initialization beat random?",
    "e2": "Do targeted recipe variations at the 0.86M rung move behaviour?",
    "e3": "Does freezing or LoRA-restricting attention help recovery?",
    "e4": "Does the CE-heavy objective scale as well as KD-heavy from the "
          "0.86M rung to the 1.60M rung?",
    "e5": "Does conditioning recovery on student-generated prefixes beat "
          "teacher prefixes?",
    "e6": "What does the E1 scale curve look like once every rung is "
          "normalized onto the frozen battery?",
    "e6b": "Does the CE-heavy objective behave differently at the 2.96M rung?",
    "e7": "Does restoring general language modelling improve autonomous "
          "reasoning?",
    "e8": "Does position-based depth compression discard teacher blocks that "
          "are disproportionately important to the teacher's predictions?",
    "e8b": "Is the contribution depth map good on its own, or does it only "
           "fail once composed with width/FFN/attention compression?",
}

#: The field names the stage index publishes. The rows above are authored with
#: short keys because they are read as source; one normalizer turns them into
#: the published shape, so there is exactly one place where a field is named
#: and no consumer has to know both spellings.
def _owner_legs(exp_id: str, stage_id: str | None) -> dict:
    """The owner's per-tree legs, DERIVED by convention.

    The six trees share one namespace — `stages/stage-<n>/<owner>` (with
    `families/<owner>` for an experiment family) — so the legs are computed
    from the id and checked against the tree rather than typed per row. A leg
    that does not exist is `None`: a row never claims a directory the
    repository does not have.
    """
    legs = {"canonical_scripts": None, "canonical_artifacts": None,
            "canonical_configs": None, "canonical_data": None,
            "canonical_docs": None, "live_state": None}
    if stage_id is None:
        return legs
    for shape in (f"stages/stage-{stage_id}/{exp_id}",
                  f"stages/stage-{stage_id}/families/{exp_id}"):
        for tree, leg in (("scripts", "canonical_scripts"),
                          ("artifacts", "canonical_artifacts"),
                          ("configs", "canonical_configs"),
                          ("data", "canonical_data"),
                          ("docs", "canonical_docs")):
            if (REPO_ROOT / tree / shape).is_dir():
                legs[leg] = f"{tree}/{shape}"
        cur = REPO_ROOT / "logs" / shape / "current.json"
        if cur.is_file():
            legs["live_state"] = f"logs/{shape}/current.json"
    return legs


def _row(rec: dict) -> dict:
    r = dict(rec)
    out = {
        "experiment_id": r.pop("id"),
        "stage_id": r.pop("stage_id"),
        "classification": r.pop("kind"),
        "status": r.pop("status"),
        "title": r.pop("title"),
        "question": QUESTIONS.get(rec["id"]),
        "canonical_path": r.pop("canonical_log_destination", None),
        "canonical_config": r.pop("canonical_config", None),
        "evidence": r.pop("evidence"),
        "external_material": r.pop("external_material", []),
        "decisions": r.pop("decisions", []),
        "classification_reason": r.pop("classification_reason", ""),
    }
    out.update(_owner_legs(out["experiment_id"], out["stage_id"]))
    #: `blocked_by` and `index_section` only appear on the rows that have them.
    out.update(r)
    return out


INVENTORY = [_row(r) for r in (*STAGE_0, *STAGE_1, *STAGE_2, *STAGE_3, *SHARED)]


def _dig(doc, dotted: str):
    for part in dotted.split("."):
        if not isinstance(doc, dict) or part not in doc:
            return KeyError
        doc = doc[part]
    return doc


@functools.lru_cache(maxsize=4)
def _tracked(root: str) -> frozenset[str]:
    """Everything git tracks. Empty if git cannot answer, which fails STRICT."""
    out = subprocess.run(["git", "-C", root, "ls-files"],
                         capture_output=True, text=True)
    return frozenset(out.stdout.split()) if out.returncode == 0 else frozenset()


def _check(root: Path, where: str, evidence) -> list[str]:
    """Every cited path exists; every quoted field reads what is claimed.

    Existence is required of TRACKED paths only. A stage index names the
    canonical owner of each stage's material, and for `artifacts/` and the
    large datasets that owner is deliberately outside git — so whether it is on
    disk is a fact about the checkout, not about the index. Twenty-six of the
    ninety-five cited paths are untracked, and a view that stages only what a
    pod needs has none of them: reporting that as drift made `verified` false,
    made the regenerated index disagree with the committed one, and failed a
    launch-bound sweep twice on a repository that was correct.

    Untracked material is still verified when it IS present, and
    `tests/docs/test_log_organisation.py` asserts on a complete checkout that
    every cited path — tracked or not — is really there.
    """
    problems: list[str] = []
    tracked = _tracked(str(root))
    for ev in evidence:
        p = root / ev["path"]
        if not p.exists():
            if ev["path"] in tracked:
                problems.append(f"{where}: cited path missing: {ev['path']}")
            continue
        if "field" not in ev:
            continue
        if p.suffix != ".json":
            problems.append(f"{where}: field check on non-JSON {ev['path']}")
            continue
        got = _dig(json.loads(p.read_text()), ev["field"])
        if got != ev["equals"]:
            problems.append(f"{where}: {ev['path']}:{ev['field']} is {got!r}, "
                            f"claimed {ev['equals']!r}")
    return problems


def verify(root: Path = REPO_ROOT) -> list[str]:
    """Every cited path exists, and every quoted field says what is claimed.

    This is what separates an inventory from an assertion. A row whose evidence
    has moved, been deleted or changed its mind fails here.
    """
    problems: list[str] = []
    seen: set[str] = set()
    for rec in INVENTORY:
        if rec["experiment_id"] in seen:
            problems.append(f"{rec['experiment_id']}: duplicate id")
        seen.add(rec["experiment_id"])
        if not rec["evidence"]:
            problems.append(f"{rec['experiment_id']}: no evidence cited")
        if not rec["classification_reason"]:
            problems.append(f"{rec['experiment_id']}: no classification reason")
        problems += _check(root, rec["experiment_id"], rec["evidence"])
        cfg = rec.get("canonical_config")
        if cfg and not (root / cfg).exists():
            problems.append(f"{rec['experiment_id']}: canonical_config missing: {cfg}")
        dest = rec.get("canonical_path")
        if dest and "BLOCKED" not in dest and not (root / dest).exists():
            problems.append(f"{rec['experiment_id']}: destination missing: {dest}")
        #: An experiment with no stated question produces a stage README that
        #: lists what ran and not what was being found out.
        if rec["classification"] in EXPERIMENT_KINDS and not rec.get("question"):
            problems.append(f"{rec['experiment_id']}: no question stated")

    #: The stage-level rows carry the same burden as the experiment rows: every
    #: path they point a reader at has to be there, and every quoted field has
    #: to say what is claimed. A navigation layer that has quietly stopped
    #: describing the tree is worse than none, because it is still read.
    stage_ids = {s["stage_id"] for s in STAGES}
    for sid in sorted({r["stage_id"] for r in INVENTORY if r["stage_id"]}):
        if sid not in stage_ids:
            problems.append(f"stage-{sid}: experiments are filed under it and "
                            "it has no stage description")
    for s in STAGES:
        where = f"stage-{s['stage_id']}"
        if not s.get("purpose") or not s.get("status"):
            problems.append(f"{where}: no purpose or no status")
        for key in ("data", "outputs", "code", "configs"):
            problems += _check(root, f"{where}.{key}",
                               [i for i in (s.get(key) or [])
                                if isinstance(i, dict)])
    return problems


def totals() -> dict:
    """Counts that must be mechanically consistent with the rows themselves."""
    exps = [r for r in INVENTORY if r["classification"] in EXPERIMENT_KINDS]
    single = [r for r in exps if r["stage_id"] is not None]
    cross = [r for r in exps if r["stage_id"] is None
             and r.get("stages_involved")]
    neutral = [r for r in INVENTORY if r["classification"] == "stage-neutral"]
    unresolved = [r for r in exps
                  if r["stage_id"] is None and not r.get("stages_involved")]
    return {
        "experiment_total": len(exps),
        "single_stage": len(single),
        "true_cross_stage": len(cross),
        "stage_neutral": len(neutral),
        "unresolved": len(unresolved),
        "identity": ("experiment_total = single_stage + true_cross_stage; "
                     "stage_neutral is counted separately because it is not an "
                     "experiment"),
        "holds": len(exps) == len(single) + len(cross) and not unresolved,
        "unresolved_ids": [r["experiment_id"] for r in unresolved],
        "non_experiment_rows": {
            k: len([r for r in INVENTORY if r["classification"] == k])
            for k in sorted({r["classification"] for r in INVENTORY}
                            - set(EXPERIMENT_KINDS))},
    }


def by_stage() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for rec in INVENTORY:
        key = f"stage-{rec['stage_id']}" if rec["stage_id"] else "shared"
        out.setdefault(key, []).append(rec)
    return {k: out[k] for k in sorted(out)}


def stages_present() -> list[str]:
    """Stages with repository evidence. Never a hardcoded 0-6 range."""
    return [k for k in by_stage() if k.startswith("stage-")]


#: Classifications that are the stage's own work rather than a study of it.
ACTIVITY_KINDS = ("pipeline-activity", "engineering-measurement",
                  "experiment-spanning")


def _runs_by_experiment(root: Path) -> dict[str, int]:
    """How many runs the run index holds per experiment, recorded or not."""
    p = root / "logs/index.json"
    if not p.is_file():
        return {}
    idx = json.loads(p.read_text())
    out: dict[str, int] = {}
    for e in [*idx.get("runs", []), *idx.get("unrecorded", [])]:
        out[e["experiment_id"]] = out.get(e["experiment_id"], 0) + 1
    return out


def stage_rows(root: Path = REPO_ROOT) -> list[dict]:
    """The stage-level view: what each stage is, plus what it actually holds.

    The counts exist because "experiments: 0" reads as an empty stage, and
    Stage 0 and Stage 2 are not empty — they produced the statistics cache and
    the mixtures the later stages consume. Reporting pipeline activity,
    canonical configs and canonical data manifests separately says which kind
    of material a stage produced rather than implying it produced none.
    """
    per_exp = _runs_by_experiment(root)
    out = []
    for s in STAGES:
        sid = s["stage_id"]
        rows = [r for r in INVENTORY if r["stage_id"] == sid]
        exps = [r for r in rows if r["classification"] in EXPERIMENT_KINDS]
        stage_dir = root / "logs/stages" / f"stage-{sid}"
        with_logs = [r for r in exps
                     if (stage_dir / r["experiment_id"]).is_dir()]
        #: The stage's own declared configs, plus whatever its rows name. A
        #: stage may have a config no single experiment claims -- Stage 0's v1
        #: collection config is the one that produced the live cache, and no
        #: experiment row owns it.
        configs = sorted({r["canonical_config"] for r in rows
                          if r.get("canonical_config")}
                         | {c["path"] for c in (s.get("configs") or [])})
        manifests = [d["path"] for d in (s.get("data") or [])
                     if isinstance(d, dict) and d["path"].endswith(".json")]
        rec = dict(s)
        #: JSON has no tuple. A `(group, what)` pair authored as one comes back
        #: from the committed file as a list, so the regeneration check would
        #: report permanent drift against a document that is byte-identical.
        rec["groups"] = [list(g) for g in s.get("groups") or []]
        rec["activity"] = {
            "pipeline_activity": len([r for r in rows
                                      if r["classification"] in ACTIVITY_KINDS]),
            "experiments": len(exps),
            "experiments_with_logs": len(with_logs),
            "runs": sum(per_exp.get(r["experiment_id"], 0) for r in rows),
            "canonical_configs": len(configs),
            "canonical_data_manifests": len(manifests),
            "_note": ("a stage with 0 experiments is not an empty stage: its "
                      "material may be configs, datasets and artifacts, whose "
                      "canonical owners are outside logs/"),
        }
        rec["canonical_configs"] = configs
        rec["canonical_data_manifests"] = manifests
        out.append(rec)
    return out


def document(root: Path = REPO_ROOT) -> dict:
    return {
        "schema": SCHEMA,
        "_what_this_is": (
            "The stage index: which pipeline stage each experiment belongs to "
            "and the evidence for it, generated by "
            "scripts/maintenance/consolidation/stage_attribution.py. Every stage README and "
            "the logs/README.md stage section is rendered from this file; there "
            "is no second hand-maintained stage table. It states where an "
            "experiment belongs NOW; git history holds where its files used to "
            "be."),
        "_fields": (
            "stage_id | experiment_id | classification | evidence | "
            "canonical_path. `evidence` is the repository objects the "
            "assignment rests on, each with what it says and, where it is "
            "checkable, the field and value verify() enforces. `canonical_path` "
            "is where this experiment's logs live, or null when it produced "
            "none."),
        "_rules": {
            "subject_vs_instrument": (
                "An experiment's stage is decided by its subject and product, "
                "not by the batteries it measures with. phase_c1 DECLARES "
                "stage_id 1 while measuring with stage-3 recovery probes, which "
                "calibrates the rule; each other experiment still carries its "
                "own evidence chain."),
            "cross_stage": (
                "An experiment that genuinely takes several pipeline stages as "
                "its subject would be reported here with stages_involved, and "
                "would get its own directory then. No such experiment exists, "
                "so no such directory does either. It is never a home for an "
                "experiment whose stage has not been established -- that is "
                "reported unresolved."),
            "classifications": (
                "experiment | arm | protocol | pipeline-activity | "
                "engineering-measurement | experiment-spanning | alias | "
                "stage-neutral. Only 'experiment' is counted in the totals."),
            "empty_stages": (
                "A stage appears in logs/stages/ when the repository holds "
                "evidence that it happened, not because 0-6 exist in "
                "AGENTS.md. A stage with no experiment-run logs gets a README "
                "and no fabricated run."),
        },
        "verified": not verify(root),
        "problems": verify(root),
        "totals": totals(),
        "stages_present": stages_present(),
        "stages": stage_rows(root),
        "experiments": INVENTORY,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--write", action="store_true",
                    help=f"regenerate {STAGE_INDEX}")
    a = ap.parse_args()
    doc = document()

    if a.write:
        p = REPO_ROOT / STAGE_INDEX
        p.parent.mkdir(parents=True, exist_ok=True)
        body = json.dumps(doc, indent=1) + "\n"
        changed = not p.exists() or p.read_text() != body
        p.write_text(body)
        print(f"{'rewrote' if changed else 'unchanged'} {STAGE_INDEX}")
        return 1 if doc["problems"] else 0
    if a.json:
        print(json.dumps(doc, indent=1))
        return 1 if doc["problems"] else 0

    for stage, rows in by_stage().items():
        print(f"\n=== {stage}")
        for r in rows:
            print(f"  {r['experiment_id']:28s} {r['classification']:24s} {r['status']}")
    t = doc["totals"]
    print(f"\nexperiment total   {t['experiment_total']}")
    print(f"  single-stage     {t['single_stage']}")
    print(f"  true cross-stage {t['true_cross_stage']}")
    print(f"stage-neutral      {t['stage_neutral']}")
    print(f"unresolved         {t['unresolved']} {t['unresolved_ids']}")
    print(f"identity holds     {t['holds']}")
    print(f"other rows         {t['non_experiment_rows']}")
    if doc["problems"]:
        print("\nPROBLEMS:")
        for p in doc["problems"]:
            print("  ", p)
        return 1
    print("\nevidence verified: every cited path exists and every quoted field matches")
    return 0


if __name__ == "__main__":
    sys.exit(main())
