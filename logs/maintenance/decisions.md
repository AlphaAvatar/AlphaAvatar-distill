# Repository maintenance: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 819-883 -->
## 2026-10-03 — D1 is replayed onto the squashed `main`, not merged into it

- **Context:** the squash integration above put the test-suite boundary on `main`
  and, as P12.2 warns, left `review/d1-target-aware` no longer an ancestor of
  `main`. Merging it would have re-applied the whole range and recreated
  `tests/autoinit/` and the flat experiment directory the refactor removed. Its
  three commits were therefore **replayed** onto a fresh branch cut from `main`:
  `review/d1-identity-correction`.

- **Placement, by §2.8a's question — what would change when this experiment
  closes?** `test_scoring_content_identity.py` and
  `test_target_aware_scoring_end_to_end.py` are CORE: they prove
  `scoring/content.py` and `protocol_identity.py` bind what they claim, for any
  policy and any suite. `test_d1_design.py` is D1's, and the D-series battery
  family went to `scripts/experiments/stage-1/phase_d_series/` with its test
  beside it.

  **The battery family's placement was the one real judgement.** Flat under
  `scripts/experiments/` would have made the boundary guard treat it as SHARED
  APPLICATION LAYER — the guard derives that from tree position — and let any core
  test import one series' arms. It is Stage-1 program material spanning D1, D2 and
  D3, so it belongs under `stage-1/`, which is also where
  `experiments/__init__.py`'s existing `stage-*` path extension already resolves
  it: no new mechanism, and the import line is unchanged. Its record stays in
  `logs/shared/analyses/`, covered by that directory's existing declaration as
  Stage-1-owned material belonging to no single experiment.

- **Three conflicts were science, not paths, and the newer side won each.**
  The behavioural-design rationale: the superseded text justified the design by
  `screening bias < SESOI`, and the 2026-10-03 review retired exactly that
  argument — max-of-K inflation is the winner's curse on the SCREENING estimate
  and is not a validity condition for a fresh disjoint confirmation. The corrected
  text replaced it in `current.md` and in `decisions.md`. The CUDA-surface ledger
  took BOTH rounds as separate entries, and the D1 round's base is `main`'s squash
  commit rather than the old `4dc579ba`: measuring it from the older base would
  fold the test-boundary round's changes into D1's diff and defeat the
  undeclared-edit check the ledger exists for.

- **Two defects were found by the reconciliation itself.**

  1. **The reachability gate P12.2 names was blind to `git_commit`.** The rule's
     text and its implementation were written in one commit on the D1 branch, so
     `main` had neither; the integration ran a hand sweep instead, and comparing
     622 hashes by hand against the tool's 606 isolated two missing fields.
     `git_commit` is the one AGENTS.md §3.6 names for an experiment log and 20
     records use it. Now 623 covered, zero unreachable.
  2. **"Nothing reads `phase_b_result`" was asserted a second time, by an agent
     who had already read the correction saying it was wrong.** Eight assertions
     in a continuation_b test read it. Two greps missed it: one had the wrong
     subscript spelling, the other had the right pattern and ended in `| head`.
     Restored. And since those readers are an EXPERIMENT test, the core suite can
     no longer catch this — so
     `test_every_snapshot_key_a_test_reads_still_exists` now scans both trees for
     readers of a reclaimed key. Mutation-verified: deleting the key names the
     real reader.

- **The snapshot needed no new raise.** Both branches had raised the ceiling
  independently from one base — 16_000 and 16_500 — and the union fits under the
  higher of those two at 16_299, after reclamation that also found a
  contradiction: five fields described why D1 is blocked and two still said TWO
  after a third blocker appeared. `d_series.blockers` owns the reasons now.

- **Cost:** `$0`. No pod, no GPU, no grant, no authorization change, no scientific
  result moved, and no frozen evidence rewritten.

<!-- logs/budget/decisions.md lines 884-990 -->
## 2026-10-03 — The test refactor integrates into `main` by SQUASH AND MERGE

- **Context:** `refactor/test-suite-boundary@a2dab91c` was reviewed on the remote
  and approved for merge. The maintainer first asked for a fast-forward, then
  directed that AGENTS.md governs — so **P12.2** applies as written: every
  integration of a working branch into `main` is a squash and merge, one commit on
  `main` per integration, whatever the branch's internal commit count.

- **Decision:** squash and merge. Six commits on the branch become one on `main`.

  ```text
  source branch : refactor/test-suite-boundary
  merge base    : 4dc579ba4938e1a2bfb05565d0b3594077bb531e
  tested tree   : a2dab91ceb773699079cab4d15b03dfb67691ed2
  branch tip    : named by the squash commit on `main`
  collapsing    : 9fb6123c  the boundary: core, experiment, historical
                  a8aa0a15  a test is not an execution path
                  fa6149b0  two historical-suite failures that were mine, two not
                  de3c4dab  one owner per experiment id, and the static guard
                  a2dab91c  the last two historical-evidence dependencies leave core
                  <this>    this record, written before the integration
  ```

  The approved and measured tree is `a2dab91c`; the sixth commit is this record on
  top of it and changes nothing the suite executes. A later record needing the
  commit that produced the measurement wants `a2dab91c`, not the branch tip.

  **The tip is named by the squash commit, not here.** This record is the branch's
  last commit, so writing the tip would mean containing its own hash. P12.2's
  "names the range it collapses" is an obligation on the squash commit, which is
  created afterwards and can state it; the range resolves as
  `4dc579ba..refactor/test-suite-boundary` by name for as long as the branch is
  kept, which is forever.

- **P12.2's three obligations, all owed and all met.**

  1. **The source branch is NOT deleted**, now or later as tidying. It is what
     keeps the branch's commit hashes reachable, and this repository binds
     scientific evidence to specific hashes — `session_commit`,
     `authorized_session_commit`, `head_commit`, `swept_base_commit`,
     `declared_at_commit`, and the commit a comparison names as having computed
     it. A squash commit is none of them.
  2. **The squash commit names the range it collapses** — the branch, its tip and
     the merge base — so a reader holding a hash from an experiment log can find
     which integration carried it without searching every branch.
  3. **This entry and `logs/state/current.md` say what `main` carries**, recorded
     on the branch *before* the integration, so `main` lands on a tree that
     describes itself.

  **Neither P12.2's text nor its enforcement was on the integrated branch — and
  this entry first said otherwise.** It claimed "the rule's text reached `main`
  ahead of its implementation", which was wrong: the rule and
  `converge_before_sweep.py`'s reachability check were written together in one
  commit on `review/d1-target-aware`, and `main` had neither until the D1
  reconciliation that carries this correction. What governed the integration was
  the maintainer's instruction to go by AGENTS.md, against the AGENTS.md of the
  session's working tree — where P12.2 was already a 2026-10-03 maintainer
  decision. The rule applied; only my account of where its bytes lived was false.

  The check was therefore performed inline for that integration — the fields
  above, swept over `logs/**/*.json`, resolved in one `git cat-file
  --batch-check`:

  ```text
  622 distinct commit hashes cited across 1,742 record files · 0 unreachable
  ```

  A squash keeps all six reachable regardless, because the branch survives. That
  is the clause doing the work, not the sweep.

- **What this merge is NOT.** Not a release, not a scientific promotion, not a
  grant, not an authorization change. No GPU or paid resource is authorized by it.
  `README.md` is unchanged by the whole range, so nothing public-facing moved.

- **Validation evidence, and its exact limit — CORRECTED 2026-10-03 on maintainer
  review.** The core suite measured `2959 collected, 2945 passed / 14 skipped, 0
  failed, 3m18s` on `a2dab91c`. This entry first said the squash "preserves the
  tree byte for byte … so that measurement is the validation for `main`". That
  conflated two trees:

  ```text
  a2dab91c  the measured implementation/test tree, and the approved commit
  c7a39f3b  + pre-integration state/decision records (this file,
            logs/state/current.json, logs/state/current.md)
  06cab9c8  tree == c7a39f3b tree  (verified)
            tree != a2dab91c tree
  ```

  What the squash preserved was the **branch tip's** tree. `c7a39f3b` edits three
  records that **6, 4 and 1 core test files read respectively** — the suite
  asserts on those documents, so describing them as untouched by anything the
  suite executes was wrong. The accurate statement is: no executable
  implementation changed after the measured tree, and the state-only changes on
  top of it were **not separately rerun at that point**.

  The squash itself is correct and is NOT rewritten; this correction is recorded
  prospectively. Validation for the records now comes from the D1
  reconciliation's green core suite, which is a third tree with its own content.

- **The operational consequence, per P12.2.** A squash commit does not have the
  branch's commits as ancestors, so `refactor/test-suite-boundary` is no longer an
  ancestor of `main` and `main..refactor/test-suite-boundary` still lists all five.
  Continuing on it would re-apply the whole range. The next work therefore starts
  on a **fresh branch cut from `main`** — which is also what the D1 reconciliation
  needs, since `review/d1-target-aware` must be replayed onto the new test
  architecture rather than merged as-is.

<!-- logs/budget/decisions.md lines 991-1061 -->
## 2026-10-03 — The last two historical dependencies leave the core suite

Final cleanup on the test boundary. `$0`, no pod, no GPU. Two concrete
dependencies, named by review, and one guard.

- **`test_stage1_import.py` was a Phase-A integration test wearing a core name.**
  It read `logs/stages/stage-1/phase_a/runs/attempt12` and five preserved
  1.11-GiB checkpoints from `/home/ecs-user/aad-artifacts/autoinit/phase_a`, under
  a `skipif`. The skip was the problem, not the fix: the CORE suite's result
  depended on whether a closed experiment's bytes were still on this host, so
  archiving them turned "core is green" into "core is green with skips", which is
  a different statement.

  Fourteen tests moved to
  `scripts/experiments/stage-1/phase_a/tests/test_phase_a_attempt12_import.py`,
  where the historical evidence IS the subject and a `skipif` is right. The
  importer's fail-closed behaviour — nine refusals that decide whether a
  continuation is safe to start — is reusable core and had no other coverage, so
  it is now proved against a search built under `tmp_path`: two toy leaves and a
  toy control, 32-wide and 2-layer, saved and re-read through the real
  `save`/`identify_checkpoint` path so every digest is recomputed from files. Two
  leaves rather than five, because the ordering check needs exactly two to swap.
  Mutation-tested: weakening the digest check, the geometry check and the
  evaluation-binding check fails exactly the three tests that name them.

- **The core CUDA-launcher test no longer reads the 2026-09-10 campaign.** It used
  C1's cuda-stage-f authorization and ledger as TEMPLATES. The launcher reads four
  numbers — three in `resource_contract`, plus `booked_usd` from the ledger beside
  it — so the test builds both documents itself. The three tests that asserted the
  historical authorization's CONTENTS (its withdrawn count-based clauses, its
  reserve inside its ceiling, what it declined to authorize) moved to
  `scripts/experiments/stage-1/phase_c1/tests/test_c1_cuda_stage_f_authorization.py`.

  Two details worth keeping: the synthetic authorization computes its own
  `authorization_sha256` over itself rather than carrying an invented one, and the
  synthetic ledger's `subruns` list AGREES with its `booked_usd` — a ledger
  claiming money with no subruns to show for it makes the next booking look like a
  refund, which is how the first version of it failed.

- **A fourth boundary rule.** `test_stage1_import.py` had bypassed both existing
  rules: it imported nothing from `experiments` and loaded no launcher, yet it read
  a concrete run. The new rule flags a string literal naming
  `logs/stages/stage-*/<experiment>/runs/<id>` **joined to `REPO`** — which is what
  reading the real tree looks like. It deliberately does not match the same path in
  a docstring, in synthetic test data, or found through `logs/index.json`; three
  core files do one of those today and all three are legitimate. A pattern that
  flagged them would have been dropped rather than grown into machinery. Verified
  both ways: it refuses the real dependency when reintroduced, and passes the
  docstring and test-data shapes.

- **The invariant now holds.** Archiving attempt 12's evidence, its preserved
  leaves, or C1's cuda-stage-f directory changes the core suite's result not at
  all — it does not gain skips either. All 14 core skips are live declarations:
  a launcher that asks for no `ROPE_OK`, a script with fewer than two
  status-file references, a client library present on the host, and a shell-lint
  allowlist keyed on three E-series launcher FILES rather than on their evidence.

```text
core full suite : 2959 collected, 2945 passed / 14 skipped, 0 failed, 3m18s
```

- **Alternatives considered:** keep the historical integration in core behind a
  better skip — refused, a skip changes the result; reproduce five real leaves
  under `tmp_path` to keep it in core — refused for the obvious reason, and the
  historical version had already hit ENOSPC copying them; drop the importer's
  refusal coverage from core entirely — refused, those refusals are what make a
  continuation safe to start and they are reusable.

- **Revisit when:** the C2 sub-experiments' modules are worth moving (deferred in
  the previous entry), or a fourth suite is proposed.

<!-- logs/budget/decisions.md lines 1062-1150 -->
## 2026-10-03 — One owner per experiment id, and a guard that keeps it

Convergence round on the test boundary, accepted in direction and sent back for
these. `$0`, no pod, no GPU.

- **The experiment tree now mirrors `logs/stages/index.json` row for row.** Stage
  3 was one flat `tests/` directory while the evidence tree has `e1`..`e8b`; the
  claim that the trees matched "name for name" was not yet true. 42 files moved
  into the experiment that owns them, and the index's own rows decided which:

  ```text
  stage-3/e3  e4  e6  e6b  e7  e8  e8b                 (the E-series ladder)
  stage-1/phase_c2_behavioural  phase_c2_full_search
          phase_c2_replay  phase_c2_baseline_completion  continuation_b
  ```

  Those five Stage-1 ids were collapsed under `phase_c2` and `phase_b` by prefix.
  They are separate experiments in the index, so they are separate owners here —
  the same reason A3 was separated from C3 in the previous round. Nothing was left
  at a stage-level `tests/`: no file turned out to be about a stage as a whole.

- **Specific experiment imports from the core suite: ZERO.** The residual coupling
  the previous round reported as debt is closed. Nine imports remain and all nine
  are the shared application layer — `run_layout` (x2), `calibration`,
  `datasets`, `deployment` (x2), `durable_stores`, `operator_ledger`,
  `source_sets` — which is a deliberate core-to-application contract:
  `run_layout`'s convention is checked against `aadistill.runtime.run_layout`'s
  mechanism precisely because the two must agree.

  What moved, and what replaced it in core:

  | left core | core now proves the mechanism by |
  | --- | --- |
  | A3's controls driver branch | synthetic admission callables |
  | C3's pilot step constructor | the operator's own refusal |
  | C1's harness measuring the summariser | the summariser's behaviour |
  | C1's `RecordContract` instance | TWO synthetic contracts |
  | C1's launcher run identity (30 tests) | synthetic callers under `tmp_path` |
  | C1's log records (10 tests) | the renderers and the stage index |
  | C1's cuda-stage-f booked dollars | a campaign built under `tmp_path` |
  | C1's seam, scratch ownership, rope inputs, prefix profiles | enumeration over every launcher |
  | the continuation's claim about Phase A's science | the structural spec rules |
  | Phase A's authorization schema | DISCOVERY of every `*_AUTHORIZATION` constant |
  | Phase A's driver memory constants | the handoff mechanism |

  The discovery case is the one worth noting: that test named three authorization
  constants, so a fourth experiment's grant could have carried attempt prose with
  nothing looking. It now walks the experiments tree, which is both generic and
  stronger.

- **`tests/support/historical_declarations.py` became
  `scripts/experiments/historical_declarations.py`.** It knew which completed
  experiments declared what — Phase B's amendments, the C2 replay's buildability
  — which three experiments' suites ask about and no core test should need. Test
  support is for helpers reusable across suites; historical experiment knowledge
  is application layer.

- **A static guard now holds the line**
  (`tests/architecture/test_core_suite_boundary.py`, five tests): no core file
  imports a specific experiment package, every `experiments.*` import from core
  is a shared module, and no core file loads a named experiment launcher.
  Enumerating every launcher stays allowed, because "what every session must
  satisfy" is genuinely generic. The allowed set is DERIVED from the tree — a
  module directly under `scripts/experiments/` is shared, a module inside a stage
  directory is an experiment's — so adding an experiment cannot widen the
  allowance and adding a shared module needs no edit. It is mutation-tested
  against three synthetic violations, including a deferred import inside a
  function, which a module-scope-only reader would have missed.

- **Alternatives considered:** a marker or ignore list instead of ownership —
  refused in the previous round and still wrong, since filtering is not ownership;
  keeping `phase_c2_*` under `phase_c2` because they share a prefix — refused, the
  index gives each its own id; moving the C2 sub-experiments' MODULES as well as
  their tests — deferred, not refused: `session.py` and its siblings are shared
  across the C2 family and their paths are named by frozen declared source sets,
  so moving them would move more digests for symmetry alone. Recorded here so the
  next round can take it deliberately.

- **Risks:** 16 core files still name a historical log path. Three are
  repository-governance invariants that must read `logs/` (the budget ledger's
  arithmetic, the snapshot's self-consistency, the log layout); the rest are
  prose or skip-guarded, so an archived record SKIPS the core suite rather than
  reddening it. `test_stage1_import.py` still uses Phase-A attempt12's real search
  result as a fixture under a `skipif`; a synthetic fixture would be better and is
  not free.

- **Revisit when:** the C2 sub-experiments' modules are worth moving, or a
  fourth suite is proposed.

<!-- logs/budget/decisions.md lines 1151-1221 -->
## 2026-10-03 — The test suite has a boundary: core, experiment, historical

- **Context:** the default `pytest` run had become 43 minutes and ~5.6k tests, and
  most of it validated experiments that closed weeks earlier — their grants,
  budget balances, preregistration bytes, frozen candidate sets and snapshots.
  The eleven failures quoted as a standing "expected" set were, every one of
  them, a closed experiment's historical-state assertion. A developer touching
  reusable core paid 43 minutes to be told about C1's readiness chain.

  The pathology is documented in the repository's own voice. `autoinit_c1_launch`
  records that a C1 pod once "ran 3892 tests for 16 minutes of billed L40S to
  prove that AlphaAvatar-distill passes on that machine", and then its
  ignore-complement going stale **six times** — once per experiment preflight
  directory created after C1 closed, each one a directory a C1 pod would have
  collected on its own meter.

- **Decision (MAINTAINER, superseding the assumption that a closing full suite
  runs every historical experiment test):** three suites, named in AGENTS.md
  §2.8a.

  ```text
  pytest                                              -> CORE: framework only
  pytest scripts/experiments/stage-1/phase_d1/tests   -> a current experiment
  pytest scripts/experiments/stage-1/phase_c2/tests   -> historical verification
  ```

  `testpaths = ["tests"]` makes the first the default. **The core suite aims to
  be GREEN**; a red test in it means a current core problem, and
  `N passed + 11 expected failures` is no longer an acceptable normal state.

- **And the experiment tree is organised by STAGE, mirroring `logs/stages/`.**
  `scripts/experiments/stage-1/phase_d1/` is the code whose evidence is
  `logs/stages/stage-1/phase_d1/`. Stage ownership is taken from
  `logs/stages/index.json` — the repository's own answer — not from names: it
  puts `phase_a`, `phase_a3`, `phase_b`, `phase_c1`, `phase_c2`, `phase_c3`,
  `phase_d1`, `measurement` and `recovery_continuation` in Stage 1, and the
  E-series ladder (`e1`-`e8b`) in Stage 3. The E-series tests had been filed
  under a `historical/` name invented for them; the index says Stage 3, so that
  is where they went.

  `stage-1` is not a Python identifier, so `experiments/__init__.py` extends
  `__path__` over the stage directories and `experiments.phase_d1` keeps
  resolving. That is not a compatibility shim for the old flat layout: an import
  name says WHICH experiment, and the stage is a property of where its evidence
  lives. No import in the repository had to grow a stage.

- **What it cost and what it bought.**

  ```text
  before : pytest = 266 files, ~5.6k tests, 43m20s, 11 expected failures
  after  : pytest = core only, 3030 tests, ~4m50s, aiming green
           + 2892 experiment tests, invoked per experiment
  ```

- **Alternatives considered:** keep everything under `tests/` and add markers or
  an ignore list — refused by the directive and correctly, since the complement
  mechanism is exactly what drifted six times and filtering is not ownership;
  delete the historical tests — refused, closed experiments stay auditable and
  their tests run on request; a `stage1/` or `stage_1/` name Python could import
  directly — refused, the point is one obvious mapping to `logs/stages/stage-1/`.

- **Risks:** a core test that still reads a historical run's artifacts is a
  residual coupling, and the refactor report enumerates them rather than
  claiming zero. `src/aadistill/initialization/device.py` keeps a stale docstring
  path on purpose — it sits on the historical CUDA surface, whose bytes are the
  evidence that the 2026-09-10 validation covered that code, and editing a
  comment would either break that byte comparison or require declaring the
  surface changed and owing a new GPU validation.

- **Revisit when:** a fourth suite is proposed. Three is the number of questions
  this repository actually asks; a fourth needs the same argument.
<!-- logs/budget/decisions.md lines 1222-1269 -->
## 2026-10-03 — Integration to `main` becomes SQUASH AND MERGE

- **Context:** `main` had been left at the 2026-09-24 C2 snapshot repair while
  nine days of C3, A3 and D1-design work accumulated on
  `review/c3-operator-batching`. The maintainer authorized the integration and
  it went in as a fast-forward: **597 commits, 1,491 files, 1,129,146 inserted
  lines**, 85% of it `logs/` evidence. `main`'s history is now nine days of
  working material rather than a list of completed rounds, and nothing about it
  is easier to read for having each repair individually.

- **Decision:** every future integration of a working branch into `main` is a
  **squash and merge** — one commit on `main` per integration. Recorded as
  **AGENTS.md P12.2**, next to P12.1's statement that a merge needs a
  maintainer decision, because the two are one subject. P12.1 is unchanged: the
  decision is still required, and P12.2 says only what shape the merge takes
  once it exists.

- **What the decision costs, and why it is a clause rather than a caveat.**
  This repository binds scientific evidence to specific commit hashes —
  `session_commit`, `authorized_session_commit`, `head_commit`,
  `swept_base_commit`, `declared_at_commit`, and the commit a comparison
  artifact names as having computed it. **785 records did so when this was
  decided**, and they are reachable today only because the 2026-10-03
  integration was a fast-forward. A squash commit is not any of those hashes.
  So P4's requirement that an experiment be reproducible from its logged code
  state now depends on the working branch surviving, and P12.2 requires three
  things of every squash integration: the source branch is **not deleted**, the
  squash commit **names the range it collapses** (branch, tip, merge base), and
  the state docs say what `main` carries, recorded *before* the integration.

- **Alternatives considered:** keeping fast-forward — rejected by the
  maintainer, and the 597-commit integration is the evidence; a merge commit
  per integration — it would keep the hashes on `main` and the integration
  point visible, but leaves the same working history in `main`'s log, which is
  the thing being removed; squashing **and** deleting the branch, which is the
  host's default offer — refused outright, because it is the one combination
  that silently invalidates 785 records.

- **Risks:** stale working branches accumulate, and the first instinct when
  they do will be to delete them. P12.2 names that instinct and forbids acting
  on it for any branch a record cites; re-anchoring commit-bound evidence is a
  separate maintainer decision with its own record, taken *before* a deletion
  rather than discovered after one.

- **Revisit when:** branch accumulation becomes a real constraint, or when
  commit-bound evidence stops being how this project establishes
  reproducibility.

<!-- logs/budget/decisions.md lines 3447-3458 -->
## 2026-08-22 — The Hugging Face private-storage limit is ACCOUNT-WIDE, not per-repository

- **Context:** the maintainer directed that the five Attempt-12 leaves reach a pod through a second private HF repo, citing an existing project measurement — 2026-08-13 recorded that "a 1 MiB write to a different private repo succeeded, so the limit binds per-repo, not account-wide". That premise is **wrong**, and this record supersedes it.
- **What happened.** A dedicated private repo `AlphaAvatar/aadistill-transport` was created and the leaves uploaded in the frozen selected order. It accepted **exactly one leaf — 1.110 GiB** — and then refused with `BadRequestError: Private repository storage limit reached`.
- **The measurement.** `aadistill-transport` 1.1103 GiB (6 files, brand new) + `aadistill-artifacts` 92.1687 GiB (1162 files) = **93.279 GiB**, against the ~**93.13 GiB** limit recorded on 2026-08-13. A fresh repository received no allowance of its own; it consumed the account's remaining slack and stopped. Recorded in `logs/autoinit_leaf_transport_quota_finding.json`.
- **Why the earlier inference failed, and it is the reusable lesson.** A 1 MiB write succeeding is equally consistent with an account-wide limit that happens to have ≥1 MiB of slack — which is exactly what it had. A token-sized probe cannot distinguish "per-repo" from "account-wide"; only a write at **representative size** can. The probe was real and the conclusion drawn from it was not entailed by it.
- **Consequence: transport is still unsolved.** The leaves are 5.55 GiB. scp needs 1.99 MB/s against a dev box measured this session at **0.69 MB/s** (leaf 1 took 28.8 min, 2.9× over the 600 s per-asset timeout). The main relay has ~1.6 GiB of headroom. The second-repo route is now measured to add nothing.
- **What was built anyway, and is worth keeping.** The multi-repo contract is implemented and mutation-verified, and it is transport-agnostic: `RelayInput` carries `repo` (defaulting to the main relay, so nothing existing moved), `SESSION_RELAY_INPUTS` serializes it, the shared setup fetches each item from its declared repo and names none of its own, and the `$0` precheck groups declared inputs by repository and lists every one. Whatever transport is chosen, a session can now declare where its bytes come from. The continuation declares the leaves as relay inputs and **refuses at `$0`** while no verified transport manifest exists.
- **Nothing was deleted.** The 1.110 GiB now in the transport repo is a re-creatable copy whose canonical original is intact and verifying on the dev box. Removing it would reclaim account quota, but that is a deletion decision and is left to the maintainer.
- **Options, none taken:** raise the HF plan's private storage; free account-wide quota (which on this account means the main relay, explicitly excluded); publish the leaves to a **public** repo, if public storage is not counted against the private limit — plausible but **unmeasured**, and this record is precisely why that must be tested at representative size rather than with a token write, and it is also a disclosure decision; keep the leaves on the scp path with a size-derived rather than fixed per-asset timeout (a ~2.2 h transfer, ≈$2.20 of billing, well inside the $16.7456 ceiling) — the maintainer excluded raising the timeout; or another storage backend entirely.
- **Revisit when:** the maintainer picks a transport. Frozen science, the selected ids and order, the tokenizer, control measurement, recovery, pricing, provider resilience and the $16.7456 ceiling are all untouched.

<!-- logs/budget/decisions.md lines 3899-3936 -->
## 2026-08-02 (maintainer) — Reclaim relay storage by squashing history; old checkpoint revisions are intentionally invalidated

- **Context:** the private HF relay hit its storage limit mid-session (99.38 GB),
  and checkpoint uploads began failing with *"Private repository storage limit
  reached"*. Deleting the 8 superseded `tt2x2`/`ttb` diagnostic weight files
  (19.07 GB, maintainer-approved) dropped the working tree to 80.31 GB but
  **did not** reclaim quota: HF counts LFS storage including git history, so the
  blobs stay billed while any commit references them.
- **Decision (maintainer):** squash the relay's history to reclaim the space.
  Old checkpoints do not need preserving — **only their manifests matter**. Do
  **not** upgrade the HF plan.
- **What this intentionally destroys:** every commit revision previously recorded
  in [`artifact_manifests.md`](../state/artifact_manifests.md) — `b955bd2f…` (stage1
  init), `b1b5170c…` (s2_blocks_v1), `526caa78…` (sub-stage 2 A/B), `727c837e…`
  (s1 recovery), and the start-point ablation entries. Those revision pointers
  are **deliberately invalidated**; the artifacts they name are either still in
  the current tree (addressed by content hash, which is unaffected) or were
  superseded diagnostics. Per-file sha256 manifests remain the identity of
  record, which is why they were kept when the weights were deleted.
- **Ordering, which is the safety property:** squash only **after** every
  remaining artifact is fetched to the dev box **and hash-verified against its
  pod-side manifest**. A squash is irreversible and the pods are transient; doing
  it while data still lived only on a pod would risk losing an arm to reclaim
  disk. The four un-uploaded arms are then uploaded from the dev box and verified
  against the relay.
- **Alternatives considered:** upgrade the plan — rejected by the maintainer;
  leave the four arms dev-box-only — rejected, it splits the session's artifacts
  across two stores and breaks the manifest scheme; delete more `stage3/`
  history — rejected, it contains the standing branch point.
- **Risks:** the relay's commit history is gone, so "which upload happened when"
  is answerable only from these logs, not from the repo. Content hashes still
  pin every artifact. If a future session needs revision-level provenance on the
  relay, it must record it here at upload time rather than relying on HF history.
- **Revisit when:** relay usage again approaches the limit — the next lever is
  pruning `e1_scaling_20260801` checkpoints once the P18 readouts have been
  computed from them, since after that the weights are reproducible from the
  logged config, pack hashes and seed.

<!-- logs/budget/decisions.md lines 6014-6064 -->
## 2026-08-15 — The relay deletion reclaimed nothing, and the wheelhouse is blocked on it

- Context: the vLLM wheelhouse needs 1.0697 GiB more on the relay (21 of 196
  wheels: torch 502 MiB, vllm 298 MiB, triton 189 MiB, and 18 small ones). The
  relay is at its private-storage limit. Under maintainer approval, exactly one
  non-protected historical checkpoint was deleted —
  `e1_scaling_20260801/e1_r0860k_sa_pca/step_001023`, TIER_3_RECORD_ONLY,
  hash-bound, deterministically reconstructible. Its relay LFS sha256 was
  confirmed identical to the tombstone (`18ee10a10333481d…`) *before* deleting,
  and the tombstone was updated first so it no longer claims a surviving relay
  copy.
- Measurement: the deletion removed 2.2324 GiB from the tracked tree
  (93.2200 → 90.9876 GiB). Billed `usedStorage` did **not** move: 92.6730 GiB,
  headroom 0.4570 GiB, unchanged across 25+ minutes of five-minute polling.
  **The space was not reclaimed, so nothing was uploaded.**
- Why: Hugging Face bills LFS storage including history. Deleting a file in a new
  commit leaves the object referenced by earlier commits. This was already
  measured on this exact repo on 2026-08-02, when deleting 19.07 GB of
  superseded weights freed nothing. The current result is that finding
  reproducing, not a new one — and it should have been raised *before* the
  deletion rather than after it. The checkpoint is gone and bought nothing.
  The loss is bounded: TIER_3_RECORD_ONLY, no manifest depends on it, and the
  tombstone carries the reconstruction recipe.
- Decision: **stop and report rather than route around the quota.** The approval
  was explicitly conditioned on proving reclaim before uploading anything else;
  that condition failed, so a second artifact store is a different plan and is
  not taken unilaterally.
- Verified, so the options can be judged: **no project artifact pins a relay
  commit sha.** Every relay-backed artifact is pinned by content sha256, which
  survives any history operation. The `768f209d…` revisions in the configs are
  the teacher model's, not the relay's.
- Options, for the maintainer:
  1. `super_squash_history` on the relay — the only operation that actually
     frees the objects. Would reclaim ~1.6854 GiB (billed 92.6730 → tracked
     90.9876), giving 2.1424 GiB headroom, enough for the 1.0697 GiB. Breaks no
     project pin. Irreversible: it destroys relay commit history, so anything
     deleted in the past — including the checkpoint above and the 19.07 GB
     removed on 2026-08-02 — becomes unrecoverable from the relay.
  2. A second private repo for the 21 wheels. Probed and confirmed feasible: a
     1 MiB write to a different private repo succeeded, so the limit binds
     per-repo, not account-wide. Non-destructive and reversible. Costs a second
     fetch path in setup; identity is unaffected, because the gate verifies the
     merged directory against one manifest. (A leftover probe repo,
     `AlphaAvatar/aadistill-quota-probe`, holds a 1 MiB `probe.bin` and should
     be deleted.)
  3. Let the pod fetch those 21 from PyPI. Rejected: it reinstates the network
     on the paid critical path, which is the failure that cost $2.07 across
     attempts 2 and 4.
- Revisit when: the maintainer picks 1 or 2. The wheel bytes are frozen and
  committed either way, so the choice is transport only.

<!-- logs/budget/decisions.md lines 6065-6097 -->
## 2026-08-14 (UTC) — Targeted LFS deletion reclaimed the space; the relay is 196/196

- Outcome of the entry above. Neither listed option was used. The maintainer
  named a narrower operation: HF's LFS inventory/permanent-delete API, targeting
  one already-retired object rather than squashing the whole relay.
- Selection was by **exact identity, never by prefix**. `list_lfs_files` returned
  288 objects; exactly one matched `file_oid`
  `18ee10a10333481d…` — `e1_scaling_20260801/e1_r0860k_sa_pca/step_001023/model/
  model.safetensors`, 2384234968 bytes (2.2205 GiB), ref `refs/heads/main`,
  pushed 2026-08-01. The same script asserted, before deleting: exactly one
  match, the exact expected filename, size in the 2.20-2.30 GiB band, no
  protected control name in the path, and that the path was already absent from
  the current revision.
- **Note the field**: the tombstoned sha256 is the object's `file_oid`, not its
  `oid`. Matching on `oid` returns zero hits and would look like "not found".
- Measured, before/after:

  | | billed usedStorage | LFS inventory |
  | --- | --- | --- |
  | before | 92.6730 GiB | 288 objects, 92.6730 GiB |
  | after targeted deletion | 92.6730 GiB (cached) | 287 objects, **90.4525 GiB** |
  | after uploading 21 wheels | **91.5219 GiB** | 302 objects, 91.5219 GiB |

  91.5219 = 90.4525 + 1.0694. The reclaim is exactly the object's bytes, and the
  billed figure caught up once new data was written — it lags, it does not lie.
- The paid gate is met: the 21 wheels uploaded (5 s), and a **fresh relay fetch
  verified 196/196** against the frozen byte manifest using the pod's own gate
  extracted from the setup script.
- Setup source did not change, so the plan hash `79da6d7a…` is unchanged. The
  harness digest did move to `a1d1f3fc…`, because `granted_utc` lives in
  `continuation.py`, which is inside the harness set.
- `AlphaAvatar/aadistill-quota-probe` and its `probe.bin` are deleted.

<!-- logs/budget/decisions.md lines 7195-7244 -->
## 2026-08-18 — Maintenance baseline: cleanup, consolidation, handoff

- **Scope:** maintenance only. No pod, no authorization, no science change, no
  prepared launch.
- **Consolidated, behaviour-preserving.** `model_device` had two import paths —
  its home in `autoinit/device.py` and a re-export from `search.py`; the
  re-export is gone and callers import the contract module. `depth.py` now reads
  the compute device from the weights (`model_device(model)`) instead of
  `ctx.device`, which makes it the last operator to obey category 1 of the
  contract. The two agree on every path the search takes, so no behaviour moves;
  what goes away is an operator reading the *intent* rather than the *fact*.
- **Deliberately NOT consolidated:** `init/collect.py` keeps its own
  `next(model.parameters()).device`. Importing `autoinit.device` from `init`
  would invert the layering — `autoinit.operators` already depends on `init` —
  to save one line. A comment points at the contract instead.
- **Tests: nothing removed.** Reviewed for redundancy and found none that a
  stronger replacement has superseded. `test_phase_a_rehearsal.py` covers the
  plan/lifecycle contract that `test_phase_a_stages1_5_execute.py` does not;
  `test_search_materialize_device_boundary.py` and
  `test_search_operator_device_split.py` cover different halves of the device
  contract; `test_phase_a_search_executes.py` covers resume and the frozen-hash
  control injection that the stage-1 execution does not. Every paid failure
  class keeps its regression. Removing anything here would have cost coverage to
  look tidy.
- **Historical experiment machinery RETAINED.** `scripts/pod/` still carries
  d0diag, e2diag, e2p1, e3–e8b, p0asst and p2. They are the implementations that
  produced recorded results, and P4 makes reproducing the implementation part of
  reproducing the result. Deleting them would make E7's $10.49 unreproducible
  from HEAD.
- **STATE.md restructured.** Two sections dropped as superseded and duplicated:
  an old Phase-A repricing ($13.02/$21.01, replaced twice since) and a "What
  remains" narrative that the new handoff replaces. Both sets of facts survive —
  the repricing figures and both `gpu_fraction` measurements are in
  `autoinit_phase_a_repricing.md`, and the per-attempt narratives are in this
  file and in `autoinit_phase_a_attempt{6,7}/`. A new **Handoff** section at the
  top answers, unambiguously: what is frozen, what is complete, what failed and
  why, which infrastructure fixes are canonical, what is abandoned, the spend and
  cap, that nothing is authorized, and the exact next starting point.
  `current_state.json` carries the same under a `handoff` key.
- **Residue: only the byte-regenerable.** `__pycache__`, `.pytest_cache`, nine
  local git-bundle copies (each is a `git bundle create` of a commit on
  origin/main, and the ones a pod consumed are on the relay), and other sessions'
  scratchpads — 365 MB.
- **Residue RETAINED on purpose:** all 42 session directories under
  `aad-scratch/` (launcher logs, poll logs, collected stores) and the 87 GB of
  permanent controls under `aad-artifacts/`. Those carry accountability, and
  P12 puts deleting them behind explicit approval.
- **Verification:** 1780 passed / 7 skipped on the dev box; 1740 passed / 18
  skipped under the pod simulator in 4m13s; `verify_frozen_assets.py` passed.

<!-- logs/budget/decisions.md lines 7245-7292 -->
## 2026-08-18 — Documentation and fact ownership normalized

- **Problem:** the same fact lived in several files and most copies were stale.
  The README carried `$191.5462 against a $213.00 cap` through two cap raises and
  claimed no `PhaseAAuthorization` existed after four had been issued;
  `current_state.json` had grown to 33 KB and 28 keys by absorbing per-attempt
  history that already lived in the per-run directories; `STATE.md` was 1,182
  lines, most of it durable reference rather than state; `REPO_LAYOUT.md`
  described directories with nothing checking they existed.
- **Rule adopted: one owner per fact.** A file that does not own a fact links to
  the one that does and does not restate it. Written down in
  [`logs/CATALOG.md`](../state/ownership.md) with five classes — CURRENT, REFERENCE,
  HISTORICAL, SUPERSEDED, TERMINATED — and what may be edited in each.
- **The three live-fact owners:** `current_state.json` (machine),
  `STATE.md` (its human view), `BUDGET_LEDGER.md` (spend and caps). The README
  owns none.
- **Moved, not deleted:**
  * `docs/HANDOFF_AUTOINITIALIZER.md` → `docs/archive/…_20260812.md`, with a
    banner saying it is provenance and not a plan. It was the brief the
    implementation was written against; reading a result without its brief is
    how a decision becomes unexplainable.
  * `logs/STATE.md`'s reference half (525 lines: binding rules, pinned assets,
    protocol requirements, implementation state) → `docs/AUTOINIT_REFERENCE.md`,
    unchanged. STATE.md is a snapshot; that material changes when the *design*
    changes.
  * the pre-normalization `current_state.json` → `logs/archive/`, so the 33 KB
    version is recoverable without git archaeology.
- **New:** `logs/CATALOG.md` and `docs/POD_SCRIPTS.md`. The latter classifies all
  76 pod scripts; the thirteen retired experiment triples (D0, E2, E2P1, E3–E8b,
  P0asst, P2) are **HISTORICAL and retained** — P4 makes reproducing the
  implementation part of reproducing the result, so deleting E7's launcher would
  make its $10.49 unreproducible from HEAD.
- **The paid device-canary path is recorded TERMINATED** in both the catalog and
  the snapshot: two authorized sessions, $0.1240, zero canary runs. Its script
  and launcher are kept — the evidence is accountable spend, the workload is a
  correct description of what a canary would do, and its generic lesson is being
  moved into structure rather than prose. Nothing about it is prepared.
- **Structural checks** in `tests/docs/test_repository_structure.py`: the README
  states no dollar amount and no authorization status; every path named in
  `REPO_LAYOUT.md` exists; `STATE.md` and `current_state.json` agree on money,
  running and authorized; the snapshot stays under 12 KB and carries the frozen
  identities unchanged; every `logs/` entry and every `scripts/pod/` file is
  classified. Two mutations verified: a spend figure re-added to the README, and
  a drifted number in STATE.md.
- **Deliberately deferred:** the layout does not yet name `session.py`,
  `session_runner.py` or `SESSION_ARCHITECTURE.md`. Documentation describes what
  exists; those arrive with the refactoring commit.

<!-- logs/budget/decisions.md lines 7343-7409 -->
## 2026-08-18 — Log and checkpoint-storage cleanup: inventory first, then seven retirements

- **Context:** the brief asked for a dedicated cleanup phase that is not directory
  renaming, with a complete inventory before any deletion, tombstones for every
  deleted checkpoint, and before/after storage measured in four areas separately.
- **The inventory moved the numbers before it justified anything.**
  `checkpoint_registry.json` said "3 checkpoints, 4.47 GiB" because it globbed
  `model.safetensors` under `artifacts/` and nothing else. The project's
  checkpoints are collected into `/home/ecs-user/aad-artifacts` — out of tree,
  named in no document, **86.3 GiB**. Local artifact storage was 93.27 GiB, not
  6.92. `docs/REPO_LAYOUT.md` now names all four storage areas so this is not
  rediscovered a third time.
- **Decision — the five deletion criteria are the only warrant, and they are
  enforced by a tool rather than by care.** `scripts/consolidate/retire_artifact.py`
  refuses a path the registry marks protected, refuses a `verified_stale_cache`
  claim without `--relay-verified`, refuses a `--canonical` survivor that is not
  on disk, and writes the tombstone before it deletes. Its guards are
  mutation-verified.
- **Retired: 3.660 GiB in seven units,** each with a tombstone carrying location,
  size, per-file hashes, experiment, role, references at deletion, criterion,
  reason, timestamp, reconstruction recipe and cost, and the surviving evidence.
  The wheelhouse (3.620 GiB) is the bulk; the rest are two byte-identical ladder
  packs, the toy dry-run materializations, the simulator's nesting-defect backup
  and its quarantine.
- **"There is a copy on the relay" was made into a measurement.**
  `verify_relay_mirror.py` checks file by file and records which method covered
  which file, because a Hugging Face repository does not expose a sha256 for
  everything: an LFS oid **is** the content sha256 and verifies without transfer,
  while a smaller file's `blob_id` is a git sha1 over a different byte string and
  proves nothing. The wheelhouse: 123 by oid, 73 downloaded and hashed, 196/196.
- **Decision — a hash-verified relay copy does NOT by itself retire a local
  copy.** `qwen3_0p6b_init_v0`, `e8_contribution_init_v1`, the Stage-0 activation
  cache and `p2_ceheavy` are all mirrored and all stay: canonical
  initializations, a living recovery path, artifacts the experiment index names.
  The registry records the eligibility **and** the clause that overrides it, so
  the tension is visible rather than resolved silently.
- **Not deleted, and the largest thing that could be: 39.38 GiB of
  `trainer_state.pt`.** It matches none of the five criteria — the runs
  completed, the bytes are unique, the relay has no copy, and reproducing them
  costs a paid GPU. `scripts/pod/retain_checkpoints.py` already argues optimizer
  state exists to resume a run rather than to analyse one, which is the precedent
  a maintainer would decide on; it is surfaced as `review` with that argument
  attached. Same for E2p1's five intermediate step checkpoints (11.1 GiB) of a
  closed diagnostic.
- **Logs: seven files, 116,386 bytes, no facts.** Six were byte-identical to a
  copy that survives; the canonical one was *derived* from who references it, not
  chosen. Each directory that lost a file gained a README naming the survivor and
  its sha256 — attempts 6 and 7 having a probe byte-identical to the Stage-3
  run's IS the evidence they ran the preregistered engine, and that evidence is
  the hash, not a third copy of it. The seventh was a snapshot of a living-state
  file, byte-identical to `git show 3261f6b6…:logs/current_state.json`, verified
  on every inventory run.
- **32 broken links, both classes created by the previous reorganization.** A
  cross-reference is what replaces a deleted copy, so this had to be fixed in the
  same pass and gated: a broken relative link anywhere now fails a test.
- **A hung process, seven days old.** `fetch_fineweb_docs.py` finished its work on
  2026-08-10 — output written, manifest written, sha256 recorded — and never
  exited, holding 504 MB. Killed. It held no handle on its output.
- **Risks:** the retired wheelhouse and ladder pack must be refetched before the
  next vLLM or training pod session; both recipes are in their tombstones and
  both are what the setup scripts already do. Nothing scientific, frozen or
  paid-for was touched.
- **Revisit when:** a maintainer decides on the 39.38 GiB of optimizer state and
  the 11.1 GiB of E2p1 intermediates, or when relay storage (92.12 GiB) becomes
  the binding constraint — noting that deleting from a Hugging Face repo's current
  revision reclaims no quota.

<!-- logs/budget/decisions.md lines 13654-13662 -->
## 2026-10-23 — Maintainer: the root README is a seven-section landing page

- **Decision.** `README.md` is a concise, English-only entry point for users,
  with seven sections: Overview and Goals, Performance Trend, Running the
  Agent, Project Structure, Optim Record History, References, Citation.
  AGENTS.md §2.7 follows. Experiment tables, procedures, commands, budgets
  and status snapshots stay in their owning logs and docs.
- **Done.** Commit `7e9120fe`.

<!-- logs/budget/decisions.md lines 16198-16224 -->
## 2026-11-09 (UTC) — Dev-box checkpoint retirement by consumer: 18 closed checkpoints, 24.33 GiB, behind tombstones

- Context: the maintainer's "Research A 新增 Hybrid Mixed Stage 3 与 Checkpoint 精简", section 5: "不再默认永久保留所有历史
  checkpoint"; first clean closed optimizer / trainer state with no continuation consumer, rebuildable caches,
  duplicate weights and historical intermediate checkpoints without a consumer; D4's initialization may be retired;
  the old v2 Top-1, non-winning search states and other historical initializations are reviewed by the same rule;
  keep configs, manifests, metrics and raw generation evidence. The dev box's `/` was at 97% (5.9 GiB free), and
  20-25 GiB were wanted before the six Stage-3 weights are copied there.
- Decision: retire, each behind a tombstone (`checkpoint_tombstones.json :: devbox_20261109_*`, via
  `retire_artifact.py`):
  - the two permanent controls' `trainer_state.pt` (6.56 GiB). Their recovery continuation is complete. The
    controls' weights stay, locally and on the relay.
  - C2's five non-promoted Top-5 replay inits (5.56 GiB). C2 closed without promotion; the replay recipe is kept.
  - Phase A's eight search leaves (8.89 GiB), the C1 incumbent arm among them. Phase A, B, continuation B, the
    recovery continuation and C1 are complete.
  - D3's structural product (1.11 GiB), and the local copies of the D4 Top-1 (C1-6cat-sr's initialization) and of the
    mixed-v2 Top-1 (2.22 GiB). Their relay copies were re-verified by LFS sha256 first.
  The consumer audit read code and configs, not the registry's loose `referenced_by`. Every hit was a closed
  experiment's driver, launcher or historical test, or inventory tooling. `retire_artifact.py` gained
  `--maintainer-decision` (the tombstone carries the protection it lifted) and now advances the tombstones' running
  totals and keeps the file's format. The registry was regenerated with `--hash --relay` (60 local units, 35.78 GiB).
- Result: `/` 159 of 197 GB, 31 GiB free.
- Not touched: every evaluation record, configuration and manifest; the E-series canonical weights; the
  controls' weights; the packed search's Top-1 (A-MIX's initialization); and every volume.
- Revisit when: the E-series canonical weights or the other session's 35 GB under `/var/log/alphaavatar`
  (not this project's) are the next lever.

<!-- logs/budget/decisions.md lines 16307-16332 -->
## 2026-11-10 (UTC) — Ten historical HF-only checkpoint weights retired (22.21 GiB) to give the relay room

- Context: during A-MIX Stage 3, the relay refused A-MIX-6cat-sr-s20260726's off-volume copy at 05:24:28Z
  ("REFUSED (403) Private storage limit reached"). Private LFS stood at 86.92 GiB (artifacts) + 5.55 GiB (transport)
  against the account-wide ~93.13 GiB.
- Decision (maintainer, 2026-11-10): "你可以自主决定删除一些HF上无用的checkpoint".
- Retired: the 2026-11-08 storage audit's consumer-free candidates
  (`stage3_storage_audit.json :: relay.candidates_without_a_code_or_config_consumer`), 10 objects of 2,384,234,968 B.
  - `stage3/kdconf_{ctrl,nothink}_{a,b}` and `stage3/s2v1_bl2048{,_seedB}`: closed 2026-07-28 Stage-3 ablations.
    Each run's evaluations, run manifest, train log and artifact-hash list stay on the relay beside them.
    The hash list names each deleted object's sha256.
  - `a3_preserved_probes/a3_attempt35/*` (3): A3 probes, completed and validly scored by a3_attempt38.
    `a3_probe_inventory.json` keeps their results and file hashes.
  - `a3_preserved_probes/a3_attempt36/...217230555`: a retrain from an attempt that aborted before scoring.
- How: each object matched by exact filename, file_oid and size (one match each); then a git grep of src/, configs/
  and scripts/ outside tests (only A3's closed driver and the inventory parser name the prefixes). Ten tombstones
  were written to `logs/maintenance/inventories/checkpoint_tombstones.json` before
  `permanently_delete_lfs_files(rewrite_history=True)`.
- Not touched: `transfer/` (wheelhouses, staged packs), `durable/` (the packed Top-1 copy, Stage-3 evidence), `e1_*`,
  `stage0_calvol/`, `permanent_controls/`, the canonical initialization and the transport repo.
- Result: artifacts 86.92 -> 64.72 GiB. The LFS batch endpoint (no bytes sent) admits one, two and eight 2.22 GiB
  objects. A-MIX seed 20260801's copy, made by the driver after training, therefore has room.
  - Seed 20260726's relay copy is not retried by this session: the driver re-attempts it only at a later session's
    start, and the brief said not to retry HF uploads. Its dev-box copy is verified.
- Irreversible; no copy of the ten weights survives. Reconstruction is a paid retrain from each run's recorded config.

<!-- logs/budget/decisions.md lines 16333-16351 -->
## 2026-11-10 (UTC) — Dev-box cleanup: three unprotected historical weights retired (6.66 GiB); protected E-series reported

- Context: the maintainer, during A-MIX Stage 3: "本地磁盘空间看看也做一下必要清理，有哪些太久远的checkpoint". `/` was at
  99% (about 3.7 GiB free) with the eighth student's 2.22 GiB Dev Box backup still owed.
- Decision: under AGENTS.md 2.5's standing rule, each behind a tombstone (`checkpoint_tombstones.json ::
  devbox_20261110_*`):
  - Research A v1's two A1 final weights (2026-11-03), carried home as evaluation-package copies inside
    `a1_evidence.tgz`. The archive's other 166 files (train logs, generations, rows, reports; 151 MiB) were extracted,
    re-hashed and moved from the disposable `.scratch/` to `~/aad-artifacts/research_a/a_train_a1_20261102_184122/`,
    then the archive was deleted. An unverified copy stays on `4rhubprswo`.
  - C2's last trained probe (confirmation rung of non-promoted candidate `1a2b5b030e7e`, 2026-09-23), in
    `~/aad-scratch/c2b-p4-root`. Its scoring evidence stays in `~/aad-artifacts/phase_c2_behavioural/`.
  The sha256 of all three matched their records before deletion. No code or config reads any of them.
- Not touched: the seven Dev Box student copies; every registry-protected checkpoint (E1/E4/E6b/E7/P2/E8 weights, the
  two permanent controls, the 0.6B init, D1's forward-baseline product, Stage 0's activation cache; about 32 GiB,
  most without a relay copy); other projects' files. The protected set needs a maintainer decision.
- Result: 9.4 GiB free (`logs/maintenance/storage/devbox_cleanup_20261110.json`).
- Irreversible for the C2 probe (no other copy); the A1 v1 weights survive only on `4rhubprswo`.

<!-- logs/budget/decisions.md lines 16352-16373 -->
## 2026-11-10 (UTC) — August E-series weights retired from the dev box (maintainer: "8 月旧检查点可移除")

- Context: the cleanup entry above reported the registry-protected August checkpoints and recommended retiring two
  groups: E4 / E6b / E7 / P2 (ten final weights, 2026-08-05 to 08-10) and E1's rescued `e1_r2960k_sb_pca` plus E8's
  contribution-guided initialization (2026-08-02 / 08-11). The maintainer answered "8 月旧检查点可移除" (2026-11-10).
- Decision: retire the twelve `model.safetensors` files of those two groups (25.53 GiB), each behind a tombstone that
  quotes this decision and the protection it lifts (`retire_artifact.py --maintainer-decision`). Only the weight file
  goes; each checkpoint's config, tokenizer, chat template and hash files stay, as do the run logs, side archives
  (`e4_side.tar.gz`, `p2_side.tar.gz`, `e6b_artifacts.tar.gz`) and every evaluation record.
- Consumer audit (scripts, src, configs, tests): every hit is a closed experiment's driver, launcher, config or
  historical test (E1, E3–E8b, P2), H1-PA's complete study (its PCA-Original arm re-evaluated E1 sb; result
  INCONCLUSIVE, 2026-10-25), maintenance tooling (registry builder, stage attribution), podsim's hidden-path list,
  usage examples in two evaluation scripts, and one docstring in `stage1_sandwich.py`. None reads the bytes for any
  open experiment. All twelve belong to the Qwen3-4B-Thinking-2507 lineage, not the current Qwen3-4B@1cfa9a72
  (P17.1).
- Surviving copies: E1 sb's weight is on the relay (`e1_scaling_20260801/e1_r2960k_sb_pca/step_002916`, LFS sha256
  b658fe39… equal to the registry). The other eleven have no other copy: E4/E6b/E7/P2 reconstruct only by a paid
  retrain from their configs; E8's initialization rebuilds on CPU (`build_and_stage_e8_init.py`).
- Not touched: the two permanent controls `preflight_ctl_r0860k_sa/sb` (relay copies), `qwen3_0p6b_init_v0`, D1's
  forward-baseline product, Stage 0's `activation_stats` and E5's diagnostic store. They are the ones the report
  recommended keeping.

<!-- logs/budget/decisions.md lines 16517-16557 -->
## 2026-11-14 (UTC) — All three volumes retired; necessary checkpoints kept on the dev box only

- Context: maintainer brief "RI-S1 的四组测量完成状态可以接受。本轮先完成以下收尾" (2026-11-14, review of `09b48be9`),
  section 1: "我已决定退役全部三个保留卷：`4rhubprswo`、`am5m373kuq`、`thprcgh7s9`。必要 checkpoint 仅在开发机本地
  磁盘保留。不要再把充值、继续保卷或重新上传所有历史权重作为待我选择的方案。已有消费者需要的产物迁移到本地；历史
  '保留云卷直到有两份副本'等要求，按本次决定更新。" Section 2: "先清理已有合法证据且没有后续消费者的历史 checkpoint、
  已关闭训练的 optimizer/resume state、重复缓存，为必要产物留足空间。不要删除新实验 checkpoint 来腾空间" and "完成本地
  迁移后，按'仅本地保留必要 checkpoint'清理对应的远端权重中转副本；轻量证据、manifest 和删除记录保留。"
- Decision: the kept set is RI-S1's D, W and DW (DW is the packed Top-1 `1f5e4b42`, the same bytes `b74dede8...`,
  one local canonical copy), the frozen mapping (P, norms, FFN / head / layer indices), configs, the teacher's
  tokenizer and chat template, descriptors and source records, under `~/aad-artifacts/stage1_reasoning_inheritance/`.
  Everything else on the three volumes and every other weight without a consumer is retired under AGENTS.md 2.5 with
  this decision lifting the registry's protection: the volume retirement proposal of 2026-11-10
  (`logs/stages/stage-2/teacher_modes/storage/volume_retirement_proposal_20261110.json`) is superseded where it asked
  for a relay upload of the Stage-3 weights before `thprcgh7s9` goes, for H1-PA's and the mixed calibration's anchor
  reviews before `am5m373kuq` goes, and for a verified copy of the v2 Top-1 before `4rhubprswo` goes.
- Alternatives considered: topping up the balance and keeping the volumes, or re-uploading the historical weights to
  the relay (both excluded by the brief).
- Risks: the dev box holds the only copy of the kept checkpoints (one disk); every retired weight can come back only
  by re-materialization or retraining, never bit-exactly guaranteed.
- Revisit when: a later round needs a retired weight, or a second store for the kept set is funded.
- Done (2026-11-14, $0, no pod):
  - Room first: the eight Stage-3 students' final weights (Research A, closed; 17.76 GiB) retired from the dev box
    under AGENTS.md 2.5 with this decision lifting the registry's protection (`retire_artifact.py`, tombstones
    `devbox_20261114_stage3_sr_*`); their receipts, configs, resume identities and evaluation evidence (archive
    `fadea626...`, dev box and relay) stay. A-MIX-6cat-sr-s20260801's relay copy is outside this decision and stays.
  - Kept set pulled from the relay into `~/aad-artifacts/stage1_reasoning_inheritance/913433664fce0fed/`, every file
    re-hashed against the products record and each group's artifact digest recomputed equal; the teacher's tokenizer,
    chat template and configs copied beside them (equal to `teacher_identity.json`); `MANIFEST.json` `4be21033...`;
    record `logs/stages/stage-1/reasoning_inheritance/storage/local_checkpoints.json`.
  - Volume evidence: Research A v1 unit 6's train log, run manifest, train inputs and descriptors were already on the
    dev box (pulled by both supplement sessions, identical); nothing else on the volumes was an only copy of evidence
    (`volume_retirement_proposal_20261110.json`, corrected there).
  - Volumes deleted 10:46:42-43Z (`runpodctl network-volume delete`, read back 404 each, list empty, no pod); each
    storage record carries a `retirement` block (`DELETED`, members, preserved, lost, actual cost: thprcgh7s9
    $7.0362, 4rhubprswo $10.5411, am5m373kuq $2.2937). Snapshot `provider/runpod_billing_v2_2026-11-14T1048Z.json`:
    balance $16.63, spend $0.00/h, no pod, no volume.
  - Relay: the four weight paths removed (commit `599a1300`) and the three LFS objects (D `9de449db...`, W
    `64d367fe...`, DW = packed Top-1 `b74dede8...`) permanently deleted after tombstones `relay_20261114_ri_s1_*`:
    74.827 -> 66.384 GiB. The mapping, the group configs and every evidence archive stay.

<!-- logs/budget/decisions.md lines 17990-18016 -->
## 2026-12-01 (UTC) — Dev-box disk: five checkpoint weight files retired (maintainer decision)

- Context: the dev box's `/` was at 99% (3.3 GiB free of 197 GiB) while DMR1 V2-M trains. Pruning the uv cache
  freed 0.3 GiB; the project's scratch holds raw generation records with no other copy. The space is in weights the
  checkpoint registry keeps as protected, most of them only copies.
- Decision: the maintainer (2026-12-01, in session: "好的", accepting the proposed list) retires the weight bytes
  (`model.safetensors` only) of:
  - D's training-pre init, dev-box copy `depth_only/init/36888440ef83bfd6/init` (`76c8ca19…`, 3.73 GiB): the relay
    copy `durable/stage1_single_operator_budget/depth_only/init/36888440ef83bfd6/init/model.safetensors` stays and
    is what V2-D's session read; nothing is lost;
  - SOB1's three seed-20260801 finals: depth only `e4159f1f…`, residual width `b701868f…`, FFN + attention
    `64292e50…` (22.4 GiB): second-seed replicates, evaluated, results in SOB1's report and study completion;
  - TPI1's two finals, `1a02ba42…` (seed 20260726) and `19396052…` (seed 20260801) (4.44 GiB): TPI1 closed
    2026-11-18 (NOT_DISTINGUISHED); its method, not these weights, became the default baseline.
- Kept: D's seed-20260726 final `5635c33e…` (DMR1's registered control), the width and FFN + attention seed-20260726
  finals (one per SOB1 arm), SOB1's width and FFN + attention inits (only copies), TPI1's init and statistics,
  `artifacts/stages/stage-2/teacher_modes`. Every config, completion record, evaluation, hash and record stays; each
  retired file gets a tombstone in `logs/maintenance/inventories/checkpoint_tombstones.json` before it goes.
- Consumers (audit 2026-12-01): no session launcher or driver reads these bytes. The DMR1 designs name
  `e4159f1f…` only as an identity (`finals_sha256`), and `depth_merge/merge.py`'s usage line names the D init's
  dev-box path for V1's `$0` digests command (V1 stopped; the relay copy restores the same bytes).
- Alternatives considered: moving them to other storage (no backend with room); retiring every SOB1 final (D's is
  DMR1's control; FFN + attention, the strongest arm, may be a later starting point).
- Risks: the five retired finals can no longer be re-evaluated or trained further (their recorded scores stay); a
  new measurement of those units means retraining.
- Revisit when: the dev box needs space again (next candidate: the width seed-20260726 final, 7.49 GiB).


## 2026-12-02 (UTC) — logs/budget/ dissolved: every budget record moved to the experiment that owns it; logs/budget.md is the root index

- Context: the maintainer's brief of 2026-12-02 (预算记录应归入对应实验，重构完成后不再保留 `logs/budget/`), done after V2-M's settlement and before V1-mix's grant. Records and reading paths only: no cost, cap, grant state or scientific result changes.
- Decision / what was done:
  - **Moved, bytes unchanged (`git mv`, 123 files):** every grant and issued authorization to `<experiment>/budget/approvals/` (by its study: C1, C3, A3, Phase A/B, D1, D1 replay, D2, D3, measurement, the continuations, H1/H1-PA, the calibration volume and the mixed calibration, RI-S1/RI-LM1, TPI1, SOB1, DMR1 V1/v1-new, DMR1 V2, Research A, Research B); the device canary's and the micro-preflight's authorizations to their own `logs/shared/validations/<v>/budget/`; Research A's applications (and the joint Research A/B one) to `stage-2/teacher_modes/budget/applications/`; the 2026-10-27 accounting audit to `stage-0/calibration_volume/budget/audits/`; the Research A/B teardown reconciliation to `stage-2/teacher_modes/budget/reconciliations/`; each of the 36 provider snapshots to the `budget/provider/` of the experiment that fetched or settled it (account-wide by nature, kept once, cited by the others).
  - **Split by owner, entry by entry:** `decisions.md` (460 pieces: 459 entries and the opening) and `ledger.md` (63 pieces) into the owners' `budget/decisions.md` / `budget/ledger.md`; entries no single experiment owns into `logs/stages/stage-<n>/history/decisions.md`, `logs/shared/decisions.md` (project-wide) and `logs/maintenance/decisions.md` (repository maintenance). The cumulative project ledger to 2026-08-26 (E1-E8b, the micro-preflight, the continuations, the measurement, Phase A and the cap chain) is kept whole in `logs/stages/stage-1/history/ledger.md`: its running totals do not split. Each piece is headed by its source lines; reassembled in line order the pieces reproduce the original files byte for byte (checked before relative links were re-based).
  - **Record of the move:** `logs/maintenance/source-relocations/logs_budget_2026-12-02.json` (every file's old and new path, sha256 and owner with the reason; every entry's lines, title, owner and basis). `logs/index.json :: historical_paths` gained 126 exact pairs (each moved file; the two split files and the README to the record / `logs/budget.md`) and 35 earlier targets under `logs/budget/` were redirected; no directory-level key, so no old path maps to a fragment by prefix.
  - **Code:** `scripts/shared/budget_records.py` is the one place that knows the layout (`approvals`, `reconciliations`, `provider_snapshots`, `decision_records`, `resolve` -- refuses an unmapped or missing pre-move path --, `refuse_legacy` for writers). `derive_budget.latest_project_cap` scans every owner's grants (a grant that does not parse refuses); `project_position.reconciled_teardowns` reads every owner's reconciliations and resolves the snapshot each cites; `provider_billing`'s billing-evidence exclusions and snapshot citations match every owner's `budget/provider/` and `budget/audits/` (and the split decision pieces inherit the old file's billing-derived status by their source marker); `study_engineering.write_grant`, `project_position --write-reconciliation` and `accounting_audit --write` refuse a path under `logs/budget/`; every study's grant path, DMR1's `Variant.grant_path` (its experiment's `budget/approvals/`), the snapshot pickers and the issuers' and tests' paths point at the new addresses. `render_budget_index.py` renders `logs/budget.md` (rules, the one source of each figure, the project position from `shared.project_position` on the newest committed snapshot, that snapshot's pods by the experiment whose run created each, unattributed kept as such) and each owner's `budget/README.md`.
  - **Not rewritten:** frozen payloads (grants, authorizations, closeouts, sha-bound configs and the eval-set registry) keep the paths they were written with; the six C1/C3 executables bound by their `executable_closure.json`; the D-series programme closeout keeps its closure-time paths as identity and reads through `budget_records.resolve`.
  - AGENTS.md 3.2 records the convention; `logs/README.md`, the generated stage and experiment READMEs and `logs/state/*` point at the new places.
- Verification (same snapshot `runpod_billing_v2_2026-12-02T1006Z`, same records, same 'now'):
  - project position identical: provider-billed $1,191.3253, committed $1,191.3384, cap $1,210.00 (the newest grant: V2-M's arm grant, now under `depth_recurrence/budget/approvals/`), remaining $18.6616; every unposted tail and campaign subrun the same;
  - every study's and DMR1 kind/arm's envelope, closure and refusal identical (the only differences: a prose string and the never-written IGV grant's path); V2-M, V2-D and DMR1-M's kinds refuse at $0 on `issue`/`launch`;
  - provider attribution identical on the 2026-12-02 and 2026-10-27 snapshots (201/140 pods created by a run record, 155/148 only mentioned, 64/56 unattributed, the same dollars by month) -- once the new files were staged: `mentioned` reads `git grep`;
  - the 51 affected test files re-run; every remaining failure is the pre-migration commit's own (run in a worktree at 413e4b22).
- Alternatives considered: one global `logs/shared/budget/` (refused by the brief); splitting the cumulative early ledger line by line (would change its totals); rewriting frozen payloads (refused).
- Risks: an old script outside the checked set that hard-codes a `logs/budget/` path now fails loudly (FileNotFoundError or `BudgetRecordError`), never reads zero.
- Revisit when: a new experiment starts (its grant goes in its own `budget/approvals/` from the first day).


## 2026-12-06 (UTC) — Dev-box disk: six checkpoint weight files retired (maintainer decision)

- Context: the dev box's `/` was at 98% (3.5 GiB free of 197 GiB) after depth_end_residual_selection's preparation.
  That left the pod simulator's suite refused (it needs 20 GiB) and no room for the relay-to-dev-box relocation that
  depth_end_residual_selection's storage plan lists. The unprotected room was cleared first: the pushed
  depth_residual_selection prep worktree (0.36 GiB; its branch and commits stay) and six rebuildable session bundles
  of depth_margin_selection (0.37 GiB; every commit is on the remote, the relay copies already retired 2026-12-04
  under the same rule), giving 4.2 GiB. Everything left is protected weights, each the only copy.
- Decision: the maintainer (2026-12-06, in session, selecting all four offered groups: "纯梯度组 final, V2-D final,
  SOB1 宽度/FFN 两个初始化, SOB1 宽度/FFN 两个 final") retires the weight bytes (`model.safetensors` only) of:
  - depth_margin_selection's pure-gradient final `fe490875…` (7.46 GiB): the weakest arm; both modes evaluated and
    reported (REPORT.md, `results/comparisons_seed20260726.json`); its init stays on the relay;
  - DMR1 V2-D's final `b5d60710…` (7.46 GiB; kept by the maintainer 2026-11-29, relocated to the dev box
    2026-12-04): evaluated, R1-R4 computed (`depth_recurrence/results/recurrence_seed20260726.json`);
  - SOB1's residual-width and FFN + attention initializations `c853640b…`, `4429c949…` (7.50 GiB; kept "until the next
    round's plan is fixed", then the maintainer's decision, 2026-11-26): phase 2 complete, no run consumes them;
  - SOB1's residual-width and FFN + attention seed-20260726 finals `00b430fd…`, `589acf28…` (15.00 GiB): the
    endpoints SOB1's report measured; their sealed sets and every score stay.
- Kept: D's init and seed-20260726 final (the registered control), the real-margin final, v1-new's init, TPI1's init
  and statistics, D1's canonical reference initialization. Every config, completion record, `final.json`, sealed
  evaluation set, hash and report stays; each retired file gets a tombstone in
  `logs/maintenance/inventories/checkpoint_tombstones.json` before it goes (`retire_artifact.py`, which re-hashes it).
- Consumers (audit 2026-12-06): no launcher, driver, setup or design reads these bytes. The comparisons and the
  completion checks read `final.json` records and sealed sets (`single_operator_budget.completion.final_problems`),
  never the weights; depth_end_residual_selection's design names `fe490875…` only as an identity and its reuse rule
  reads the final record. The remaining mentions are records and finished maintenance tools (relocations, option A).
- Alternatives considered: other storage (the relay is itself 10.19 GiB short at depth_end_residual_selection's
  training peak); keeping every final (leaves the dev box at 4.2 GiB).
- Risks: the six retired files can no longer be re-evaluated or trained further. A new measurement of those units
  means retraining (one paid L40S session each) or, for the two inits, a paid rebuild that is not verified
  byte-identical.
- Revisit when: the dev box needs space again.


## 2026-12-06 (UTC) — Relay: two historical DMR1 finals retired for depth_end_residual_selection's training peak (maintainer decision)

- Context: depth_end_residual_selection's training needs its init, two overlapping save points and the registered
  1 GiB margin on the relay; the live read (2026-12-06T10:48:26Z, 33.656 GiB headroom) left the peak 10.19 GiB short.
  The maintainer's approval of the formal run (2026-12-06) said not to delete or move a protected only copy without a
  decision; then, in session: "可以删除有结果的历史checkpoint" (historical checkpoints that have their results may be
  deleted).
- Decision (the agent's choice inside that permission, the smallest set that clears the gap without touching an
  initialization a second seed could need or a decision still open): retire, as relay LFS objects, the two DMR1
  trained finals whose results are recorded:
  - v1-new's final `2ffba057…` (`durable/stage1_depth_merge/depth_merge_split/depth_merge_split-s20260726/final/`,
    8.22 GiB): v1-new evaluated in both modes; its sealed sets and records on the dev box
    (`~/aad-artifacts/stage1_depth_merge/dmr1_split_train_20261128_184258`); the V2-M comparison's control by identity;
  - V2-M's final `2cfa7bed…` (`durable/stage1_depth_recurrence/depth_loop_split/depth_loop_split-s20260726/final/`,
    8.22 GiB): evaluated, R1-R4 computed (`depth_recurrence/results/recurrence_seed20260726.json`); sealed sets on the
    dev box (`~/aad-artifacts/stage1_depth_recurrence/dmr1_loop_train_20261201_143710`).
  Together 16.43 GiB: the training's peak then fits with about 6.2 GiB above the registered margin.
- Kept: every initialization on the relay (the real-margin, pure-gradient and local residual inits), the local residual
  final (its retention is still open), the permanent controls, anchors, finalists and wheelhouses. Both finals'
  `final.json`, completion records, sealed sets, hashes and reports stay.
- Consumers (audit 2026-12-06): no launcher, driver, setup or analysis reads these bytes. The recurrence design names
  `2ffba057…` and its relay prefix in `base.split_control` as the control's identity; `depth_merge.analysis` reads the
  completion record and the sealed sets, never the weights. Every other mention is a record or report.
- Order: after the selection session's pod is gone (no permanent relay deletion while a pod exists), each object
  tombstoned before its permanent deletion (`retire_artifact.py --relay-object`), the relay re-read live afterwards.
- Risks: the two finals can no longer be re-evaluated or trained further; a new measurement means retraining (one paid
  L40S session each).


## 2026-12-07 (UTC) — Relay: eleven session code bundles retired (standing bundle rule)

- Context: depth_margin_selection's second-seed training (`dms_train_real_s20260801`) needs 39.99 GiB on the relay;
  the live read 09:19Z found 38.766 GiB.
- Rule: the maintainer's 2026-11-26 brief (code packages kept by their real consumers and recoverability), executed by
  `scripts/maintenance/consolidation/retire_relay_bundles.py --execute`: a session bundle whose commit is on a pushed
  ref is rebuildable transport with no consumer once its session ended; none is read while no pod exists (none did).
- Done: 11 bundles (728,369,336 B) tombstoned in `logs/maintenance/inventories/relay_bundle_tombstones_20261207.json`,
  then permanently deleted by `file_oid`; 20 kept (0.069 GiB) whose commit is on no pushed ref. Live 09:43Z: 39.438
  GiB headroom.
- Not done: no weight, data or evidence object; the remaining 0.556 GiB gap waits for the maintainer
  (`logs/stages/stage-1/depth_margin_selection/storage/seed2_storage_plan.json`).

## 2026-12-07 (UTC) — Relay: the pure-gradient arm's untrained init retired for the real-margin second seed (maintainer decision)

- Context: after the bundle retirement the real-margin second seed's training still lacked 0.556 GiB of its
  registered peak (39.99 GiB; live 39.438 GiB). Options: `logs/stages/stage-1/depth_margin_selection/storage/
  seed2_storage_plan.json`.
- Decision (maintainer, 2026-12-07, in session): option A (the pure-gradient init off the relay), then
  「或者纯梯度的直接删除」 -- delete it directly. Deleted rather than relocated: no consumer reads the bytes and the shared
  dev box is spared 4 GB.
- Object: `durable/stage1_depth_margin_selection/depth_margin_grad/init/be4e3bde706b0cff/init/model.safetensors`
  (`0e9f2b51…`, 4,007,722,928 B, its only copy). Tombstone `relay_20261207_dms_depth_margin_grad_init` written first
  (`retire_artifact.py --relay-object`, criterion AGENTS.md 2.5 with this decision), then the permanent LFS deletion and
  a re-listing. Its 1,148-byte `config.json`, the init record (`inits/depth_margin_grad/init_record.json`), the search
  journal, the arm's training and evaluation evidence and results stay.
- Consumers (audit 2026-12-07): no launcher, setup, driver or analysis reads the bytes; the designs of
  depth_residual_selection and depth_end_residual_selection name the init RECORD (its hashes, for the reuse check);
  `depth_merge/storage.py` classifies it (now RETIRED); the dms_train kind that staged it is closed.
- Result: live 09:55Z 43.172 GiB headroom: the training's need fits with 3.18 GiB to spare.
- Risks: the pure-gradient init can no longer be staged; a rerun rebuilds it from the committed kept blocks (one L40S
  session; byte identity not verified).


## 2026-12-08 (UTC) — Checkpoint cleanup after the Stage 1 depth baseline decision (maintainer decision)

- Context: the maintainer made R (`depth_margin_real`) the Stage 1 depth initialization baseline
  (`logs/stages/stage-1/depth_margin_selection/budget/decisions.md`, 2026-12-08) and, in the same brief, authorized
  the cleanup of finished checkpoints that have complete results and no downstream user.
- Decision (maintainer brief 2026-12-08, section 4): 「本轮明确授权清理已经结项、有完整结果且没有后续使用方的
  checkpoint，包括符合这些条件的初始化权重和 final。请执行清理，不要只返回候选清单。」
  - R's untrained init and both seeds' finals: 「保留，作为正式基线」.
  - The local-residual and end-residual inits and finals: 「优先清理……若完整结果和评测证据已封存，且没有登记的后续任务
    实际需要权重，可直接退役，包括唯一权重副本。此前‘留待我决定’的保留要求，按本条决定处理。」
  - This series' other historical weights: 「没有恢复、续训、复用或已登记评测用途的，按现有规则清理」; historical
    controls: 「历史比较只读取这些证据时，不需要为此保留大权重」.
- Objects retired (each its only copy; tombstone first, then deletion and a re-check), 7 weight files:
  - relay: `depth_residual` init `52e2a262…` (3.73 GiB) and seed-20260726 final `e5797762…` (7.46 GiB);
    `depth_end_residual` init `51fe0f17…` (3.73 GiB) and seed-20260726 final `2c207a3a…` (7.46 GiB);
  - dev box: D's (SOB1 `depth_only`) seed-20260726 final `5635c33e…` (7.46 GiB) and untrained init `76c8ca19…`
    (3.73 GiB), superseding the keep of 2026-11-26 and the relocate-and-keep of 2026-12-05; v1-new's
    (`depth_merge_split`) untrained 18-block init `1d556a8d…` (4.11 GiB).
- Consumer audit (2026-12-08): every experiment that trained or evaluated from these weights is COMPLETE and its kinds
  are closed; no launcher, setup, plan, grant or pending design stages the bytes. DMR1 variant 3 is NOT STARTED with
  no plan, grant or base. The designs and reuse checks of depth_residual_selection and depth_end_residual_selection,
  `depth_merge/merge.py` and the DMS option-A relocation tool read records and tensor digests, not these files. No
  relay LFS object shares its sha256 with another path.
- Evidence check before deletion: both committed comparisons that read these units reproduce exactly from the secured
  evidence alone (`depth_end_residual_selection/results/comparisons_seed20260726.json`, all five conditions;
  `depth_margin_selection/results/comparisons_two_seeds.json`): same scored digests, same numbers.
- Kept, as R's baseline anchors: R's init `a16c81ad…` (relay), R's seed-20260726 final `e8b05426…` (dev box), R's
  seed-20260801 final `c3e85848…` (relay). Outside this series and unchanged: the forward baseline's reference
  initialization q2, the canonical 0.6B init, TPI1's init and statistics, the permanent controls, Stage-0's finalists.
- Every config, mapping, init and finals record, hash, training log, budget record, generation, score and completion
  record stays. None of the seven is marked exactly rebuildable: no byte-identical rebuild was ever verified.

## 2026-12-10 (UTC) — Relay: v1.1-mix's untrained init and seed-20260726 final retired after its closeout (maintainer decision)

- Context: the maintainer accepted v1.1-mix's formal results, kept R as the Stage 1 depth baseline and authorized no
  second v1.1-mix seed; after the margin-retention diagnostic (`dms_margin_diag_20261210_182726`) v1.1-mix is closed
  out (`logs/stages/stage-1/depth_margin_selection/budget/decisions.md`, 2026-12-11 entry).
- Decision (maintainer brief 2026-12-11, section 7): 「诊断和收尾完成后，检查 v1.1-mix 的初始化和 final 是否还有明确后续用途。
  如果确实不再需要其权重，且所有实验结果、逐题生成、诊断和完整 provenance 已经保存并复核，可以按现有 checkpoint 退役流程写墓碑、
  清理并复核，不保留没有用途的大型重复产物。」「不得删除 R 基线的未训练初始化和两个种子的 final，也不要清理可能被 V3 循环计算研究需要的
  已保护产物。」
- Objects retired (each its only copy; tombstone first, then deletion and a re-read), 2 weight files, 11.19 GiB:
  - `depth_margin_mix` init `71a5930d…` (artifact `c9912f82…`, 3.73 GiB), tombstone
    `relay_20261210_dms_depth_margin_mix_init`, deleted 2026-12-10T18:54:14Z;
  - `depth_margin_mix-s20260726` final `e43e1229…` (7.46 GiB), tombstone
    `relay_20261210_dms_depth_margin_mix_final_s20260726`, deleted 2026-12-10T18:54:32Z.
  - Their small files (configs, `run_completion.json`, pointers) stay at their prefixes, as on 2026-12-08.
- Consumer audit (2026-12-10): no launcher, setup, plan, grant or open design stages the bytes. `dms_mix_select`,
  `dms_train_mix` and `dms_margin_diag` are CLOSED; V3 has no design; the recurrence designs
  (`configs/stages/stage-1/depth_recurrence/`) name D's init, not v1.1-mix's; no relay LFS object shared either sha256.
- Evidence check before deletion: `mix_training.run` re-derived `results/mix_training_comparison.json` exactly from
  the secured evidence (every key but `computed_utc`; the four scored digests equal); the per-item generations stay on
  the dev box (`~/aad-artifacts/stage1_depth_margin_selection/dms_train_mix_20261209_093937/store`, 147 MB); the
  diagnostic's per-item records are in the repository (`runs/dms_margin_diag_20261210_182726/evidence`, byte-identical
  to the dev box's copy); the selection's records and every hash stay.
- Kept, as R's baseline anchors: R's init `a16c81ad…` (relay), R's seed-20260726 final `e8b05426…` (dev box,
  re-hashed 2026-12-10T18:51Z), R's seed-20260801 final `c3e85848…` (relay). The transfer copy of R's seed-20260726
  final that the diagnostic read was removed (`storage/margin_diag_transfer_removal.json`); its durable copy is the dev
  box's.
- Relay after (2026-12-10T18:55:24Z, `depth_merge.storage.live`): 29.73 GiB used, 57.80 GiB headroom. Checkpoint
  registry regenerated (relay 1,378 files, 30.52 GiB).
- Neither object is marked exactly rebuildable: the init's rebuild is the selection session (not verified
  byte-identical), the final's a retraining (new weights).

## 2026-12-14 (UTC) — Phase B storage: relay transport copies retired; R's init, R's seed-20260801 final and V3-MSE-R's final relocated to the dev box (maintainer decision)

- Decision (maintainer brief dated 2026-12-15, third FL review, base `d39cd8c9`, section 3; received 2026-12-14 UTC):
  「这次将存储处理顺序调整为先清理已确定退役的 checkpoint，再按实际容量缺口迁移需要长期保留的历史模型」;
  「必须保留模型本身，允许改变模型的物理存储位置。」; migrate in the order R seed 20260801 final → V3-MSE-R final →
  R's untrained init, re-measuring after each; 「任何一份受保护模型没有完成上述必要核验之前，不得删除其 relay 副本。」;
  no extra storage bought, no precision reduction, quantization or lossy compression. The lifecycle-by-state table
  is now the contract's ([AGENTS.md 2.5](../../docs/agents/2-writing-requirements.md#25-model-checkpoint-policy)).
- Retired weights first: none left to free. Every retired or eliminated checkpoint on the relay and the dev box was
  already deleted with its tombstone (2026-12-08, 2026-12-10); each remaining large object is protected, current, or
  kept by an explicit decision (`logs/maintenance/storage/relay_transfer_cleanup_20261214.json :: kept_with_reason`).
- Caches and redundant copies (1.088 GiB freed on the relay, readings in `storage/phase_b_storage_20261214.json`):
  - 10 session bundles (678,373,321 B), each commit on a pushed ref, so each is rebuildable
    (`retire_relay_bundles.py --execute`; tombstones `inventories/relay_bundle_tombstones_20261214.json`);
  - 15 transport objects (490,378,821 B; `retire_relay_transfer.py` from a reviewed table, tombstone written first,
    by exact `file_oid`): the closed teacher-modes study's A1 / A2 / C1 packs (byte-identical local primaries,
    re-hashed at deletion), the resume archives of 8 closed kinds, and the three July 2026 pilot tarballs. Consumer
    audit per object in the record.
  - Kept, with the reason recorded: the A-MIX training pack (Phase B stages it), `stage2_data_20260726.tar.zst`
    (named by `run_env.sh`), the tool-generation task files (no verified local copy), the wheelhouses, the recovery
    corpus, permanent controls, the canonical 0.6B init, Stage-0's finalists, `durable/`.
  - Dev box: nothing in the project's stores was deleted. Every large object there is protected or kept by a decision
    (the forward baseline's reference init, TPI1's init and statistics, the canonical 0.6B init, R's seed-20260726
    final, the superseded packs TOKEN_MATCHED.md keeps); the HF cache is kept (offline readers). Only this session's
    own scratch clones were removed.
- Relocated, each by `relocate_dms_option_a.py --phase-b <object>` (record `storage/relocation_fl_phase_b_20261214.json`):
  download to its own directory, every file re-hashed against the sealed manifest, safetensors read, the model class
  built from its own config on the meta device and its state-dict names, shapes, parameter count, dtype and depth
  checked; retention record rewritten (`kept_on: dev_box`, `path`, `relocated`) with each rewrite's before/after
  sha256; tombstone; relay copy deleted (LFS object permanently freed); relay re-read and the local copy re-hashed.
  | object | sha256 | structure | relay copy | freed |
  | --- | --- | --- | --- | --- |
  | R's seed-20260801 final | `c3e85848…` | Qwen3ForCausalLM, 178 tensors, 2,003,851,776 params, F32, 16 layers | deleted 19:41:47Z, tombstone `relay_phase_b_r_s20260801_final_c3e8584820a3d42c` | 8,015,427,400 B |
  | V3-MSE-R's final | `8eef0301…` | RecurrentDepthForCausalLM, 178 tensors, 2,003,851,776 params, F32, 36 logical layers | deleted 19:53:30Z, tombstone `relay_phase_b_v3_mse_r_final_8eef0301ee26eac8` | 8,015,427,400 B |
  | R's untrained init | `a16c81ad…` | Qwen3ForCausalLM, 178 tensors, 2,003,851,776 params, BF16, 16 layers | deleted 19:59:57Z, tombstone `relay_phase_b_r_init_a16c81adb7f88059` | 4,007,722,928 B |
- Not moved: R-FL's and U-FL-16's inits (`e5f9947a…`, `22dffb40…`; Phase B stages them), R's seed-20260726 final
  (already on the dev box since 2026-12-05).
- Identity unchanged; place resolved: the frozen baseline record (`configs/stages/stage-1/depth_initialization_baseline.json`)
  and every design are unedited. `scripts/shared/artifact_location.py` lets a binding to a retention record follow
  only recorded, verified relocation steps; `baseline.init_location` / `comparator` report where each model is now;
  the checkpoint registry protects all six models (V3-MSE-R's final and the FL inits newly registered) and names a
  relay copy only while one exists. A pod that needs a relocated model gets it re-uploaded and verified first.
- Relay headroom 42.547 → 43.625 (cleanup) → 50.922 → 58.391 → 62.297 GiB; dev box free 51.15 → 53.17 → 34.50 GiB.
  Phase B's pair needs 59.49 GiB: the launch's own relay gate accepts it (2.80 GiB to spare).

## 2026-12-18 (UTC) — Dev-box cleanup for U-FL-Merge's archive plan: 3.00 GiB released under existing rules

- Context: the maintainer's review of U-FL-Merge (`f9e0acff`, 2026-12-18), section 1: use the dev box's disk first;
  clean what existing authorizations and retirement records cover (retired objects' local residue, closed
  experiments' optimizer states, duplicate caches and temporary files with no consumer, redundant download or
  transfer copies of a verified kept copy); keep current checkpoints, recoverable failures' checkpoints, valid
  evidence and the protected models' copies; keep an object whose ground is missing.
- Checked first: the 2026-12-05 and 2026-12-14 relocations (R's two finals, R's init and V3-MSE-R's final are on the
  dev box as their only copies: kept); no local path of the 198 tombstones still holds a file; no optimizer state is on
  the dev box (save points live on the relay only).
- Done (record `logs/maintenance/storage/devbox_cleanup_20261218.json`, every object with its ground; the per-file
  list of the duplicates out of tree at `~/aad-artifacts/maintenance/devbox_cleanup_20261218_scratch_files.json`,
  `205d3616…`):
  - this project's own Claude session scratch (26 items: clones and bundles of pushed commits, test outputs, two
    finished sessions' directories): 2,214,387,712 B;
  - 41 session git bundles whose commits are all on pushed refs (the 2026-11-26 bundle rule, applied to the dev box on
    2026-12-06; their relay copies tombstoned 2026-11-26); Research A's sealed evidence package was not touched:
    518,434,816 B;
  - 5,445 `aad-scratch` files byte-identical (re-hashed at deletion) to a kept copy under `logs/`, `artifacts/` or
    `aad-artifacts/` (the 2026-08-31 scratch closeout's method): 247,947,264 B;
  - one aborted Hub download (`tool_sources/nvidia__Nemotron-Agentic-v1@650d5909/.cache`, not in the sources'
    manifest; the review's range-head rows stay): 268,304,384 B.
- Released 3,222,810,624 B (allocated blocks of inodes whose last link went); the shared filesystem's free space rose
  3,272,794,112 B; free after: 35,966,185,472 B (33.50 GiB). Readings before and after in
  `logs/maintenance/storage/storage_measurements.json`.
- Clarified 2026-12-18 (the maintainer's review of `ae00119e`; no cleanup redone): the four group figures above count
  each removed path's allocated blocks and are not additive. Their sum, 3,249,074,176 B, exceeds the release by
  26,263,552 B: an inode that still had another link, kept or removed under another group, is counted in its group
  although removing that path freed nothing. Only the release counts what the disk got back (the record's
  `groups_note`).
- Kept without a ground to remove: `aad-scratch`'s unique raw generation streams and calibration records (~0.9 GiB, no
  copy elsewhere), Research A's evidence package, TPI1's init and statistics (the 2026-12-06 keep list), the HF cache
  (offline readers; 0.84 GiB of it is corpus_v2's inode). The other project's directories on the shared disk were not
  touched.

## 2026-12-23 (UTC) — Depth-branch checkpoint retirement after the depth-selection exploration ended (maintainer decision)

- Context: the maintainer ended the current depth-selection exploration on 2026-12-22 (the original U-FL is the fixed
  structural reference, R the historical depth baseline) and, in the brief of 2026-12-23 that also keeps FAA's
  science, decided the retention of the depth-research weights so that FAA's pair session gets its relay room.
- Decision (maintainer brief 2026-12-23, item 1): 「深度选择探索已经结束。我现在明确决定：保留当前 U-FL 基线的未训练初始化，
  以及两个训练 seed 的 final；已结束、没有当前用途的其他深度分支 checkpoint 可以退役。这项决定更新此前相关分支'暂时保留'
  的安排。」「本轮优先处理：relay：R-FL-Next final、U-FL-Next final、R-FL 未训练 init。开发机：U-FL-Merge init／final、
  V3-MSE-R final、R-FL final。」「R 的旧 init／final及其他已结束深度模型，也按是否仍有实际权重消费者核对；没有当前用途的可以在
  本次范围内退役。只有历史比较或记录引用，不等于仍需保留权重。」「允许退役无后续用途模型的唯一权重副本，不要求先把它搬到
  另一处再删除。」「若 relay 仍不足，允许将 U-FL 未训练初始化完整迁到开发机……基线模型本身继续保留，物理位置可以改变。」
- Procedure: the inventory, completion state, physical objects, consumer audit and evidence check first (record
  `logs/maintenance/storage/depth_retirement_20261223.json`, `retire_depth_branches.py`); each object's tombstone
  before its bytes (`retire_artifact.py`, criterion `agents_2_5_standing_retirement`, this entry quoted as the
  maintainer decision); the deletion read back; the live capacity read again; only then a relocation of the U-FL
  init if the relay is still short (`relocate_dms_option_a.py --ufl-init`).
- Kept: the U-FL baseline's untrained init (one relay LFS object that U-FL's and U-FL-Next's records both name) and
  both U-FL seeds' finals; every design, config, mapping, init and finals record, identity, training and closeout
  record, generation, per-item score, evaluation set, budget record and tombstone; FAA's teacher, data, calibration
  inputs and environment. R's untrained init and its two finals are kept and reported (the record names why: AGENTS.md
  4.3 declares R's init the reuse source of 36 -> 16 work, and the depth baseline record it cites, pinned by sha256 in
  frozen designs and authorizations, declares the finals retained anchors; retiring them changes that record and the
  contract, the maintainer's to decide).
- Outcome (2026-12-23, UTC; nothing paid, no pod, no volume, no storage bought):
  - Retired, each tombstone written before its bytes and the deletion read back (`depth_retirement_20261223.json`;
    the five depth results re-derived identically before and after the deletions -- `v3_mse_result` differs only in
    its later-added trajectory bookkeeping): on the relay R-FL-Next's final (`3ebf4979...`), U-FL-Next's final
    (`b152b15e...`) and R-FL's untrained init (`e5f9947a...`), each the only path of its LFS object; on the dev box
    U-FL-Merge's init (`0cb46f99...`) and final (`0a14ff10...`), V3-MSE-R's seed-20260726 final (`8eef0301...`) and
    R-FL's seed-20260726 final (`30cf7115...`), each a single-link inode. The relay's LFS sum fell 20,038,577,728 B
    (the registered payload; bisected headroom +20,031,995,904 B); the dev box released 28,054,028,288 B of allocated
    blocks (registered payload 28,054,005,128 B; df rose 25,335,205,888 B, the shared disk's other project moving too).
  - The evidenced cache cleanup: seven session code bundles whose commits are on the remote (the 2026-11-26 rule,
    `retire_relay_bundles.py`; tombstones `logs/maintenance/inventories/relay_bundle_tombstones_20261223.json`):
    508,920,023 B of relay LFS. Twenty bundles whose commits are on no pushed ref stay.
  - The relay was still 1.578 GiB short of FAA's pair peak (read 11:06Z), so the U-FL baseline's untrained init was
    relocated to the dev box (`relocate_dms_option_a.py --ufl-init`; record
    `logs/maintenance/storage/relocation_ufl_init_20261223.json`, retention
    `logs/stages/stage-1/depth_margin_selection/storage/init_depth_uniform_fl.json`): weights and original config
    re-hashed to the sealed record, read structurally (Qwen3, 16 blocks, 2,003,851,776 BF16 parameters), registered
    with its identity chain (the selection's record and checks, U-FL's and U-FL-Next's recurrent init records and
    recurrent configs, by sha256), then the relay copy removed (tombstone `relay_20261223_ufl_init_copy_22dffb40546cfe5f`,
    4,007,724,076 B). A pod that needs it again gets it re-uploaded from the dev box and verified by a fresh download.
  - Live after (11:13Z): relay used 17.766 GiB, headroom 69.750 GiB (from 40.634 / 46.891 before); FAA's pair peak
    now has 2.157 GiB of slack after the build. Dev box 52.45 GiB free. The relay's and the dev box's releases are
    separate quantities and are not added.
  - Kept and not touched: R's untrained init (`f7bff85a...`) and both R finals (`e8b05426...`, `c3e85848...`), the
    U-FL init and both U-FL finals; on the dev box no other finished depth model's weights remain.

## 2026-12-30 (UTC) -- E5 arm-R corpora: the history-only relay object `f646ca9e...` retired after a consumer and copy audit

- Decision (maintainer, fifth MOI brief, 2026-12-30 UTC, section 三.2): 「对以下对象进行 $0 消费者与唯一副本审计：
  `e5_start/e5_arm_r_corpora.tar.gz` … 若确认已经退役、没有消费者且不存在唯一必要数据丢失风险，则按现有治理流程登记
  tombstone、删除遗留 LFS 对象并更新 registry。若仍有消费者、属于必要的唯一副本或无法完成充分核验，则保留，并准确修正其
  当前状态。」
- What the audit found (read-only, 2026-12-30): the brief's description (path deleted, registry stale) was the earlier
  write-up's misreading (MOI `ROBUST_RESULT.md` §7 and the 2026-12-30 entry of MOI's `budget/decisions.md`). The path is
  still in the relay's HEAD tree and serves E5 attempt 8's object `867029bece693a6c...` (pushed 2026-08-07T21:24:37Z,
  relay commit `af911c82`), which the registry (`checkpoint_registry.json`) and `logs/state/artifact_manifests.md` pin
  correctly. The leftover is a DIFFERENT object pushed to the same path an hour earlier by attempt 7
  (`_retain_corpora`, `scripts/stages/stage-3/e5/e5_driver.py:191-224`): `f646ca9e8b1a2225a8dd4c0f9be4c12005754a3ebb41c148d8d184a3e7d7a4bf`,
  4,343,690 B, in relay history only (the only one of the relay's 265 LFS objects no HEAD path carries).
  - Identity: downloaded at relay revision `4458ee82...`, it hashes to `f646ca9e...` and is byte-identical (`cmp`) to
    the dev-box file `~/aad-artifacts/e5/side7/artifacts/audit/e5_arm_r_corpora.tar.gz`. Its uncompressed tar
    (`9c0adb2149df4f6e...`, 63,406,080 B) equals the HEAD object's: the two gzip files differ only in the header's
    timestamp. Its six members (`e5_arm_r_{sa,sb}/{examples.jsonl,manifest.json,system_ids.json}`) match the full
    sha256 pinned in `scripts/stages/stage-3/e1/verify_staged_r.py:44-52` and
    `logs/stages/stage-3/e5/analyses/e5_registration.json:755-761`; the same six files are inside `e5_arm_r.tar.gz`
    (`e2cbbd45...`, E5's declared input) and extracted on the dev box under `~/aad-artifacts/e5/*/`.
  - Consumers: none. No code downloads `e5_arm_r_corpora.tar.gz` (E5 re-runs read `e5_arm_r.tar.gz` and
    `e5_arm_c.tar.gz`); a fetch of the path gets the HEAD object; no record pins `f646ca9e` or the relay revisions
    that still reference it (`git log --all -S` finds nothing). E5 ended 2026-08-07.
  - Why it looked out of sync: the attempt-8 push replaced the path's pointer, the attempt-7 object stayed in
    history; the registry lists HEAD only (`build_checkpoint_registry.py :: relay_listing`), `list_lfs_files` reports
    the orphan under its push-time filename.
- Disposition: RETIRE the history-only object, criterion `byte_identical_duplicate` (the dev-box copy, re-hashed at
  deletion), by object id: `retire_artifact.py --relay-history-object f646ca9e...` (new mode, 2026-12-30: matched by
  `file_oid` alone, refused if any HEAD path carries it, no path deleted, the HEAD object at the same path checked
  unchanged afterwards). The existing path-based tools would have removed the LIVE object (`--relay-object` resolves
  HEAD; `retire_relay_copies.py` selects by filename) and were not used.
- Kept: the HEAD object `867029be...` at `e5_start/e5_arm_r_corpora.tar.gz`, `e5_start/e5_arm_r.tar.gz`
  (`e2cbbd45...`), both dev-box tarballs and the extracted corpora. Registry: no change (its row is the HEAD object and
  stays correct).
- Outcome (2026-12-30T16:14Z, UTC; no pod and no volume on the account, read 16:13Z): tombstone
  `relay_20261230_e5_arm_r_corpora_attempt7_f646ca9e8b1a2225` written first
  (`logs/maintenance/inventories/checkpoint_tombstones.json`), then the object permanently deleted; read back: no LFS
  object with `f646ca9e` remains, the relay's LFS sum fell 35,267,073,986 -> 35,262,730,296 B (4,343,690 B), and
  `e5_start/e5_arm_r_corpora.tar.gz` still serves `867029be...` (unchanged). Registry unchanged.
