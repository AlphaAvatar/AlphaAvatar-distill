# Repository layout

Where things live and which rule governs each area. This is **reference**: it
changes when the structure changes, not when a run finishes. No live facts —
those are in [`logs/state/current.json`](../../logs/state/current.json).

Every path named here must exist; `tests/docs/test_repository_structure.py`
fails otherwise, so this page cannot rot into a description of a repository that
no longer exists.

## Top level

| path | what it is |
| --- | --- |
| `AGENTS.md` | the binding working contract for coding agents. Read first. |
| `CLAUDE.md` | includes `AGENTS.md`; there is no second instruction file |
| `README.md` | timeless public overview. Owns **no** live facts |
| `src/aadistill/` | the algorithm core — reusable, model-recipe-agnostic |
| `scripts/` | executables: data, training, evaluation, rollout, pod sessions |
| `tests/` | **the CORE suite, and only that** — reusable framework behaviour, organised by subsystem: `architecture/ data/ docs/ evaluation/ infrastructure/ initialization/ integration/ models/ rollout/ runtime/ training/ validation/`, plus `tests/support/` which holds shared helpers and no tests. `pytest` from the root collects exactly this (`testpaths`). An experiment's own tests live with the experiment, under `scripts/stages/stage-{n}/{experiment}/tests/`, and are invoked explicitly — AGENTS.md §2.8a names the three suites |
| `configs/` | configurations, owner-first: `configs/stages/stage-{n}/{experiment}/` for experiment-owned specs/authorizations/frozen-asset declarations, `configs/stages/stage-{n}/` for stage pipeline configs and stage-level registries, `configs/shared/` for stage-neutral infrastructure/validation/datasets/pod configs, `configs/maintenance/` for repository tooling; `configs/index.json` is the generated ownership projection |
| `logs/` | project memory. See [`logs/state/ownership.md`](../../logs/state/ownership.md) |
| `logs/stages/` | **stage → experiment → run.** `logs/stages/stage-{stage_id}/{experiment_id}/` holds that experiment's `plans/ analyses/ results/ history/ validations/` and its `runs/{run_id}/` — each run with `manifest.json` and five areas: **governance** (what permitted it), **runtime** (how it executed), **evidence** (what it observed), **artifacts** (what it produced), **closeout** (how it ended). The stage is read from repository facts — an explicit `stage_id`, the `configs/stage<N>/` directory a config lives in, or the experiment's own subject and product — and is never inferred from a name; `logs/stages/index.json` is the stage index — it records the evidence for every assignment, what each stage is for, and what each stage's canonical configs, data manifests and outputs are, and every stage README is rendered from it. A stage may also hold a stage-level history area, for a record spanning its experiments — `logs/stages/stage-3/history/` is the only one today. `logs/cross-stage/{experiment_id}/` would have the same shape and is for an experiment that genuinely spans several stages; **it does not exist**, because every experiment resolved to one stage on evidence, and an experiment whose stage is not established is reported `unresolved` rather than shelved. The layout module still composes that path for an undeclared stage — it is a frozen C1 harness member, and moving its digest to delete a fallback to a directory that is already absent is not a trade this project makes. The convention is `scripts/shared/run_layout.py`; the mechanism is `src/aadistill/runtime/run_layout.py`, which names no directory. `logs/index.json` registers every run across every stage, reports under `unrecorded` any run directory without a manifest, and carries `historical_paths`: old path → current path, for the frozen payloads that name a path an object no longer has. Reviewable text only — an artifact archive stays in the session's scratch and the manifest carries its hash. A maintainer grant is authored as `grant.json` in that run's **governance** area before the run opens, and declared to `open_run` as `prepared` |
| `docs/` | durable reference, owner-first: `docs/stages/`, `docs/shared/`, `docs/maintenance/`, plus `docs/agents/`, the agent contract's four sections (indexed by the root `AGENTS.md`); start at `docs/README.md` |
| `data/` | corpora, owner-first: `data/stages/stage-{n}/{dataset}/` for what a stage trains or calibrates on (manifests tracked, large files gitignored), and `data/eval-set/` for the permanent cross-stage evaluation sets (items tracked and hash-verified against `data/eval-set/registry.json`; see AGENTS.md P10.3 and `data/eval-set/README.md`); `data/index.json` is the generated ownership projection. The 2026-10-18 relocations into `data/eval-set/` are declared in `scripts/maintenance/migration/eval_set_registry.py` |
| `artifacts/` | durable local scientific products, **by owner**: `artifacts/stages/stage-{n}/{experiment}/`, `artifacts/stages/stage-{n}/families/{family}/`, `artifacts/shared/`, plus `artifacts/audit/` (the runtime session-audit namespace). Local-only bytes, gitignored except the tree's own `README.md` and generated `index.json`; identity lives in the checkpoint registry, not beside the bytes — see [`artifacts/README.md`](../../artifacts/README.md) |

## Storage that is not in the tree

Most of the project's bytes are not under this directory, and a reader who
assumes otherwise will mis-plan a cleanup. There are four areas; sizes are
measured into [`logs/maintenance/storage/storage_measurements.json`](../../logs/maintenance/storage/storage_measurements.json)
and their contents inventoried in
[`logs/maintenance/inventories/checkpoint_registry.json`](../../logs/maintenance/inventories/checkpoint_registry.json).

| area | where | what it holds |
| --- | --- | --- |
| repository working tree | this directory | code, configs, logs, manifests |
| local artifact storage | `artifacts/` **and `/home/ecs-user/aad-artifacts/`** | run outputs; the out-of-tree store is where pod sessions collect checkpoints and optimizer states, and it is the larger of the two by two orders of magnitude |
| relay / LFS | the **AlphaAvatar/aadistill-artifacts** repository | the artifact store pods fetch from and push to; manifests in [`logs/state/artifact_manifests.md`](../../logs/state/artifact_manifests.md) |
| scratch / session | `/home/ecs-user/aad-scratch/` | per-session working directories, bundles, poller output, pod-simulator quarantine |

## `src/aadistill/` — the algorithm core

| path | responsibility |
| --- | --- |
| `src/aadistill/initialization/` | the AutoInitializer: search, operators, ranking, recovery, authorization |
| `src/aadistill/initialization/device.py` | **the Stage-1 device contract**, `autoinit.stage1_device_contract@v1` |
| `src/aadistill/initialization/planning/search.py` | the beam engine and the materialize → reload → validate → measure cycle |
| `src/aadistill/initialization/operators/` | the five frozen operator kinds and their implementations |
| `src/aadistill/initialization/planning/recovery.py` | the successive-halving plan, pooling, selection rules |
| `src/aadistill/initialization/planning/generation.py`, `src/aadistill/initialization/planning/generation_compat.py` | evaluation-protocol identity and `generation_runtime_comparability@v2` |
| `src/aadistill/governance/authorization.py` | `SpendAuthorization` — the type whose `allows_phase_a` is always `False` |
| `scripts/stages/stage-1/phase_a/plan.py` | the Phase-A **schema and frozen plan**. Carries no grant prose |
| `scripts/stages/stage-1/phase_b/plan.py` | the Phase-B session plan, its own executable-source identity, and the `PhaseBAuthorization` type whose `allows_phase_a` is False by type |
| `src/aadistill/initialization/statistics/reweight.py` | the R1–R5 calibration reweighting rule. Build-time only; the pod never runs it |
| `src/aadistill/initialization/planning/fixed_path.py` | **Phase C1**: replays one frozen operator sequence with a fail-stop artifact-digest gate. Not a search — no enumeration, ranking, pruning or profile branching |
| `scripts/stages/stage-1/phase_c1/authorization.py` | **Phase C1**: the `C1Authorization` type (hard-`False` `allows_phase_a`/`allows_beam_search`, refused by schema at load), the declared C1 harness file set, and `c1_budget_spec` — which derives the enforceable ceiling from `logs/stages/stage-1/phase_c1/plans/phase_c1_pricing.json` so it exists in one place |
| `scripts/stages/stage-1/phase_c1/bundle.py` | **Phase C1**: the transport identity — the canonical bundle name derived from the session commit, the staging build/verify/upload (which may mutate the relay and refuses to overwrite a different object), and the READ-ONLY round-trip the pre-provider gate runs: download the object the pod would fetch, hash it, `git bundle verify`, clone, check out the session commit, and require the authorization and harness digest inside it to be the authorized ones |
| `scripts/stages/stage-1/phase_c1/session.py` | **Phase C1**: the ten-stage session contract, the two fail-stop replay gates, and `build_arm_specs`, which refuses to construct the treatment arm until the operator has been explicitly registered |
| `scripts/stages/stage-1/phase_c1/isolation.py` | **Phase C1**: the two-arm isolation plan (no rungs, no survivors, no tie-break), the seed-derivation rule, the paired prompt-cluster bootstrap and the frozen three-way decision |
| `src/aadistill/initialization/operators/attention/gqa/` | the grouped-query-attention **topology**: `weight_proxy.py`, `activation_importance.py`, the shared selection topology in `_common.py`, and the per-head second moment in `_statistics.py`. A topology, not a model family — an adapter declaring `ATTENTION_GQA` reaches these whatever family it is. **Import is inert**: `activation_importance` registers only when a consumer calls `register()`, because an unrestricted `BeamSearch` enumerates the whole registry |
| `src/aadistill/initialization/operators/{ffn/dense,width/residual,depth,composite}/` | the other kinds, same rule: a topology directory exists only where there is a real structural distinction, which is why DEPTH has no artificial topology level |
| `src/aadistill/initialization/calibration/batching.py` | padded micro-batches for calibration-item forwards, and the means to take each item's own result back out. Right padding, explicit mask, per-item reduction preserved |
| `src/aadistill/initialization/execution.py` | `ExecutionConfig` — HOW an operator runs. Separate from the `config` that is hashed into the state id, so a batch size cannot fork a scientific identity |
| `src/aadistill/initialization/` | Stage-0/1 primitives: activation statistics, contribution, sandwich init |
| `src/aadistill/data/`, `src/aadistill/evaluation/`, `src/aadistill/models/`, `src/aadistill/rollout/` | corpora, scorers, student construction, rollout |
| `src/aadistill/infrastructure/` | provider, budget, watchdog, artifact gate, log relay, manifests |
| `src/aadistill/infrastructure/session.py` | the typed, immutable `SessionSpec` a paid session IS |
| `src/aadistill/infrastructure/session_runner.py` | the one runner that executes a spec. Never subclassed |
| `src/aadistill/infrastructure/session_prechecks.py` | the shared $0 gates a session lists in `precheck` |

## `scripts/` — one owner per executable

Three trees, by ownership. An experiment's scripts live WITH the experiment;
`scripts/shared/` is reserved for the genuinely stage-neutral;
`scripts/maintenance/` is repository tooling. The move map that produced this layout is
`scripts/maintenance/migration/info_architecture.py`, and a frozen record
naming a pre-2026-10-08 path resolves forward through
`logs/index.json :: historical_paths.map`.

| path | responsibility |
| --- | --- |
| `scripts/stages/` | experiment instances — plans, seeds, digests, budgets, drivers, launchers, issuers and their tests. **Organised by STAGE, mirroring `logs/stages/` name for name**: `scripts/stages/stage-1/phase_d1/` is the code whose evidence is `logs/stages/stage-1/phase_d1/`, and stage ownership comes from `logs/stages/index.json` rather than from a name. `scripts/stages/stage-1/families/d_series/` is the D-series FAMILY — material owned by D1/D2/D3 together, mirrored at `logs/stages/stage-1/families/d_series/`. `stage-1` is not a Python identifier, so `scripts/stages/__init__.py` extends `__path__` over the stage and family grouping directories and `stages.phase_d1` / `stages.d_series` resolve — the import name says which experiment or family, and the stage is where its evidence lives |
| `scripts/shared/` | the shared application layer (`shared.calibration`, `shared.run_layout`, `shared.recipes`, …: cross-stage conventions, owned by no stage) and the stage-neutral CLI capabilities: `scripts/shared/data/`, `scripts/shared/evaluation/`, `scripts/shared/training/`, `scripts/shared/rollout/`, `scripts/shared/validation/`, and `scripts/shared/pod/` — the session setup script, watchdog, collectors and other pod infrastructure every session shares, catalogued in [`docs/shared/POD_SCRIPTS.md`](../shared/POD_SCRIPTS.md) |
| `scripts/maintenance/` | repository tooling, not science: `scripts/maintenance/architecture/` (run index, closures, source-relocation machinery), `scripts/maintenance/consolidation/` (stage attribution, navigation rendering, budget derivation, inventories, convergence), `scripts/maintenance/migration/` (the 2026-10-08 information-architecture move map) |

## `configs/`

| path | contents |
| --- | --- |
| `configs/stages/stage-1/{experiment}/` | experiment-owned material: artifact specifications, authorizations, frozen-asset expectation documents, executable-closure snapshots |
| `configs/stages/stage-1/` | stage-level registries: `configs/stages/stage-1/source_sets.json` (the live scorer/trainer/generation source sets), `configs/stages/stage-1/operator_ledger.json`, `configs/stages/stage-1/calibration/profiles.json`, and the stage-1 init configs |
| `configs/stages/stage-3/` | the stage-3 pipeline: the frozen recovery run configs (one directory per E/P experiment) and `configs/stages/stage-3/recipes/recovery.json`; `configs/stages/stage-3/e1/e1_r0860k_sa_pca.json` is the Phase-A probe base |
| `configs/shared/` | stage-neutral: `configs/shared/infrastructure/` (provider, pod image, pricing), `configs/shared/validation/` (engineering CUDA validations), `configs/shared/datasets/assets.json`, `configs/shared/pod/` (preflight, micro-preflight, device-canary specs) |
| `configs/maintenance/architecture/` | repository-tooling configuration (core boundary baseline) |
| frozen spellings | a frozen record naming a pre-migration configuration path (configs/autoinit, configs/experiments, configs/stage0, configs/stage1, configs/stage3, configs/calibration, configs/datasets, configs/infrastructure, configs/recipes, configs/validation — no longer directories) resolves through `logs/index.json` :: historical_paths.map |

## `docs/`

| file | contents |
| --- | --- |
| `docs/maintenance/REPO_LAYOUT.md` | this file |
| `docs/agents/` | the agent contract, one file per section (`docs/agents/1-development-principles.md`, `docs/agents/2-writing-requirements.md`, `docs/agents/3-log-requirements.md`, `docs/agents/4-training-workflow.md`); the root `AGENTS.md` is their index |
| `docs/shared/SESSION_ARCHITECTURE.md` | how a paid session is specified and run: the inheritance problem, and the IMPLEMENTED replacement |
| `docs/shared/POD_SCRIPTS.md` | every pod script, classified |
| `docs/stages/stage-1/AUTOINIT_REFERENCE.md` | AutoInitializer binding rules, pinned assets, protocol requirements |
| `docs/stages/stage-1/POST_PHASE_B_GENERALIZATION.md` | the generalization backlog — **not to be started before Phase B completes** |
| `docs/stages/stage-1/archive/` | superseded stage-1 documents, kept for provenance and clearly bannered |
| `docs/README.md` | the docs entry point — where every class of document lives |

## Rules that govern the layout

1. **The algorithm core holds no model-recipe constants.** Teacher ids, target
   geometry and frozen hashes live in the scripts and configs that own them.
2. **One owner per fact** (`logs/state/ownership.md`). A file that does not own a fact
   links to the one that does.
3. **Nothing is created before a milestone needs it** (AGENTS.md P2). Empty
   scaffolding is a defect, not preparation.
4. **Generated artifacts are never committed** — code, configs, manifests, small
   metadata and logs only (AGENTS.md §2.5).
5. **Historical implementations are not deleted for tidiness.** Reproducing a
   recorded result means reproducing the implementation that produced it
   (AGENTS.md P4), so retired experiment machinery stays and is classified
   instead.
