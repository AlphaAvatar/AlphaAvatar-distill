# phase_a: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 3298-3308 -->
## 2026-08-24 — Phase-A closeout: what it selected, what it did not decide, and what comes next

- **Context:** a `$0` closeout on the completed Phase A, before Phase B is opened in a fresh session. No GPU work, no grant, no science redesign.
- **The launcher defect is fixed at its narrowest point.** `session_runner` now computes `all(fetch_result_ok(f) for f in fetched)`. `fetch_result_ok` judges a **transfer result** by `rc == 0` and treats an **identifier** (`finalists_to_fetch`'s `canonical_id` strings, which transfer nothing because those bytes are already off-pod) as nothing to fail. A dict without `rc` is *not* a success. Whether a session secured what it owes remains a separate question answered by `products_secured`, precisely because `all([])` is vacuously true. Artifact-selection policy and Phase-A science are untouched. **3 mutations**, each turning a passing state into a failing one: the crash restored at the call site, failed transfers waved through, and a missing `rc` defaulted to 0.
- **Phase A is recorded as a SELECTION experiment, consistently.** It searches initialization and operator order under the fixed `calib.domain_balanced@v1`, and its 0.86M matched probes are **selection probes to distinguish initialization quality** — not the project's recovery training, which remains later Stage 2/3 work. The small absolute correctness rates are **not** recovered-model capability; they sit near the floor in every arm including the control, exactly as the Stage-3 controls do at 0.0118.
- **The result stays as the plan returned it.** `unresolved_equivalence`, `winner: None`. `cca699c93f34…` is the **numerical/provisional leader** and **is** separated from the canonical initialization (0.020588 > 0.011695); it and `85bde4ded2c3…` were **not separated from each other** after the full frozen sa/sb/sc procedure. **Neither searched leaf is described anywhere as the resolved Phase-A winner.**
- **The two "controls" are kept distinct in every document.** `preflight_ctl_r0860k_{sa,sb}` are the historical permanent Stage-3 controls that materialized the thresholds and were **imported, never retrained**. `qwen3_0p6b_init_v0` is the Phase-A canonical **initialization** control, hash-injected, which correctly received matched fresh selection probes. Conflating them was raised as a possible protocol blocker during attempt 7 and resolved against the live execution path.
- **The next sequence is recorded and NOT started:** (1) **Phase B** — calibration/data-distribution sensitivity, planned `calib.reasoning_heavy@v1` against `calib.domain_balanced@v1`, because Phase A searched one distribution only and its ranking is conditional on that; (2) complete **final initialization selection** after Phase B; (3) the **canonical Stage-1 NLL diagnostic** on the finally selected initialization under the established Stage-1 contract — **diagnostic only, never a promotion criterion**, and **not** the `state_eval@v1` search-side NLL fields, which are a different measurement; it has never been run; (4) only then the formal **Stage 2/3 recovery training**.
- **Budget, re-derived and normalized:** `$230.0350` spent of `$234.00`, **`$3.9650` remaining, which authorizes no new paid session.** Phase B or any subsequent GPU work needs a new explicit maintainer budget decision.
- **Revisit when:** Phase B is reviewed and authorized from a fresh session.

<!-- logs/budget/decisions.md lines 3309-3320 -->
## 2026-08-24 — PHASE A IS COMPLETE: unresolved_equivalence, and no fourth seed

- **Context:** recovery continuation attempt 7, the seventh authorized continuation and the last the budget could fund, ran 779.3 min for **$12.8587** — under the $14.9233 expected — and reached `ALL_DONE`. Six stages, **eleven probes trained and scored**: 6 in rung 1 on seed sa, 3 in rung 2 on sb, 2 in the conditional rung 3 on sc.
- **The result, and what it does not say.** `decision_status: unresolved_equivalence`, `winner: None`, `tie_break_ran: true`. Pooled `correct_overall`: `cca699c93f34` **0.029412**, `85bde4ded2c3` 0.019608, `control-qwen` 0.008824, against the frozen interval **0.011695**. The two searched leaves differ by 0.009804 — inside the interval, so they remain unresolved even after the third seed, and **no fourth seed follows**: that is the frozen rule and `unresolved_equivalence` is a result rather than a condition to resolve. `cca699c9` **is** separated from the canonical control (0.020588 > interval) and is also ahead on the behaviour axis (0.6561 vs 0.4947 usable rollout); `85bde4de` is not (0.010784). **This record claims no win.** The plan's own winner rule returned `None`, and absolute correctness is small in every arm including the control — a property of the 0.86M recovery rung, not of the comparison. What follows scientifically is the maintainer's call.
- **Comparability held.** `comparable_identity 70a26e0b…` live equals historical, `bound_to_stage3_thresholds: true`. The run's raw `evaluation_protocol_hash 7327e880…` differs from the frozen `250f72ef…` only in the driver patch (580.178.04 vs 580.159.03), which `generation_runtime_comparability@v2` declares non-material — the rule that exists so comparability is not a host lottery, doing exactly its job.
- **Every carried-in repair held on hardware.** The device handoff freed to `0.01 GiB` with `live_retention: false`; the checkpoint resolver found every probe; and the evaluation tokenizer materialized (`copied, copied, copied`) before all eleven batteries, with `tokenizer_source` remaining *"the evaluated checkpoint"*. Probe training ran **61.0–61.1 min** against the **61.55** priced, so attempt 6's 71.9 min was host variance rather than a systematic underestimate — the pricing basis is confirmed.
- **The launcher then crashed after collection, and it is a real defect.** `session_runner.py` computes `all(f.get("rc") == 0 for f in fetched)`, but Phase A's `fetch_products` is `finalists_to_fetch`, which returns **`canonical_id` strings**, not transfer-result dicts. `AttributeError` — on a line **only a successful Phase A reaches**, which is precisely why six prior attempts never hit it. Consequence: the session records `passed: false` / `INCOMPLETE` despite `DRIVER_EXITED:0`, the teardown gate was skipped and teardown ran as an emergency delete. **A successful Phase A cannot currently be recorded as successful.** Not fixed here — nothing further is authorized.
- **Nothing was lost.** The crash fired after all 9 reports and the artifact archive were fetched (`local_hash_problems: []`, all 11 probe trees extracted), and nothing was owed off-pod: the two retained finalists are *initializations* already preserved canonically at 1.2 GiB each and mirrored in the transport repo, both verified present.
- **A ledger correction, found while recording this.** `actual cumulative spend` had drifted from its own itemization between attempts 4 and 7 — the per-attempt terms were always appended, the header total was not re-summed. Re-derived: the terms sum to **$230.0350** exactly, and $234.00 − $230.0350 = **$3.9650**.
- **Budget is now exhausted for practical purposes.** `$3.9650` funds no paid session of any kind: a continuation ceiling is $16.7456 and a Phase-A attempt $23.0484.
- **Revisit when:** the maintainer decides what `unresolved_equivalence` means for the recipe, and whether to fix the launcher defect. Full record: [`autoinit_recovery_continuation_attempt7/`](../../recovery_continuation/runs/attempt7/).

<!-- logs/budget/decisions.md lines 3536-3542 -->
## 2026-08-14 — Both `gpu_fraction` measurements are kept; Phase A repriced

- **`0.5609` (attempt 3) and `0.5177` (attempt 4) are both valid.** Same script, same frozen mixture and parameters, same image tag and driver, identical peak memory — two different physical hosts. The *split* moves 4.3 points while the *total pass* moves 3.5% (8.303 s vs 8.021 s), and the faster-GPU host spent proportionally more time on the CPU term. Neither replaces the other; the pair is recorded as a **range** with its pooled value (0.5397), and repricing uses the **total**, not the fraction. [`autoinit_phase_a_repricing.md`](../analyses/autoinit_phase_a_repricing.md).
- **Phase A repriced from measured values: $13.02 expected / $21.01 hard**, against the superseded $17.00 / $26.21. The reduction is almost entirely the probe: 61.55 min measured end-to-end (twice) against a priced 84.9 min, because the arm runs at 3.15 s/step rather than 4.15. The 1.20 overhead factor is retired — the measurement subsumes it.
- **Still unmeasured and labelled as such:** the battery evaluation cost for *this* battery (Stage 3 has never completed; the $0.236 carried from E6 is a different battery) and operator build compute. Both are covered by the gap to the hard column, not hidden in the expected one.
- **Against $23.6298 of unused authorization the repriced hard backstop leaves $2.62.** Thin. Phase A remains unauthorized and should be decided against this table.

<!-- logs/budget/decisions.md lines 6230-6299 -->
## 2026-08-15 — The Phase-A harness did not exist; it is now built and rehearsed

- **Context:** the session handoff asked for a fresh Phase-A authorization bound
  to "the actual harness digest". Investigation found there was no Phase-A
  harness to digest. The *science* was implemented and frozen as a library —
  `BeamSearch`, ε-Pareto ranking, `select_rung1_survivors`, `select_final_winner`
  with `unresolved_equivalence`, the catastrophic per-capability gate — but the
  orchestration that runs it on paid hardware had never been written.
  `BeamSearch(` was instantiated only in `dry_run_search.py` and tests;
  `probe_configs`/`admit_leaves` had no consumer outside the same two places, and
  `recovery.py:2068` says so outright: *"Descriptors only — nothing here launches
  anything."* `run_phase_a` existed only as a **forbidden string** in two
  rehearsal tests.
- **Decision:** build the harness rather than redesign anything. Nothing frozen
  was touched: 48 decomposed P=1 paths, warmup 1 then beam 6, 5 searched leaves +
  the injected canonical control on sa, best 2 + control on sb, the conditional
  sc rung, ε-Pareto with NLL diagnostic-only, and the selection rules are all
  unchanged.
- **`PhaseAAuthorization` is a separate type, not a relaxation.**
  `SpendAuthorization.allows_phase_a` is still a hard `False` and its `load()`
  still refuses an artifact claiming Phase A — verified by test in **both**
  directions: a spend artifact cannot load as a Phase-A grant (refused by
  schema), and a Phase-A artifact cannot load as a spend one (refused by the
  pre-existing guard, which was not edited). `autoinit_preflight_setup.sh` keeps
  `assert a.allows_phase_a is False` literally intact for every non-Phase-A
  session; only `SESSION_KIND=phase_a` routes to the type that can say yes.
- **The search runs in the driver's process, not as a subprocess.**
  `InitializationState` has no `from_dict` — the journal is append-only evidence
  — so a driver that shelled out would have to rebuild candidates from JSON and
  would lose `admit_leaves`, the gate that refuses an intermediate which cannot
  be a recovery candidate at all.
- **The tie-break rung is built in the driver, not in `recovery.py`.**
  `probe_configs` indexes `plan.seeds` and refuses rung 3. Extending it would
  mean editing `recovery.py`, which is inside the frozen
  `recovery_search_scoring@v2` source set, moving a digest pinned in the
  preregistration and in the attested protocol.
- **Resume is per probe.** Nine probes at ~71 min each, on infrastructure that
  has failed four of the last eight attempts. A probe is restored only when the
  student artifact digest, the seed and the evaluation protocol hash all still
  match — the same binding rule `BeamSearch._restore` applies to search states.
  Mutation-tested: relaxing the seed check makes the suite fail.
- **Rehearsed, not inspected.** `scripts/experiments/stage-1/phase_a/tests/test_phase_a_rehearsal.py` (40 tests)
  drives the driver's full lifecycle, and `scripts/experiments/stage-1/phase_a/tests/test_phase_a_search_executes.py`
  (6 tests) executes the real `run_phase_a_search` at toy scale on CPU —
  real operators, real checkpoints, real reload, real hashing, real measurement,
  real control injection, and a real resume that proves the second pass
  re-measures nothing.
- **Two defects were caught by validating rather than assuming.** `ArtifactSpec`
  takes no `note` kwarg, so the first artifact specs would have died on the pod
  after the run finished, exactly as collection did once before; and
  `test_launcher_forwards_setup_env.py` correctly flagged a new setup variable
  the preflight launcher does not forward. The second was fixed by removing the
  variable: setup had no executing plan to compare a science hash against, so
  the check could only compare two strings the launcher supplied. The driver's
  Stage 0 binds the **rebuilt** plan instead, which is strictly stronger.
- **A test that used its own subject as its oracle was found and fixed.** The
  probe-override test asserted `changed <= mod.PROBE_OVERRIDES`; widening that
  constant to admit `loss` kept it green. It now asserts a literal set, and the
  mutation fails as it should.
- **Alternatives considered:** relaxing `SpendAuthorization` (rejected: weakens a
  fail-closed gate protecting two other session types); a standalone search
  script (rejected: loses `admit_leaves`); extending `probe_configs` for rung 3
  (rejected: moves a pinned digest); pricing only 9 probes (rejected: the
  watchdog would kill a legitimate tie-break mid-probe).
- **Risks:** the operator-build compute is still the one unmeasured term in the
  search, covered by the 180-minute allowance rather than by measurement. The
  searched-leaf storage plan is unresolved and is flagged, not decided.
- **Revisit when:** Phase A is authorized and run, or the operator build is
  measured.

<!-- logs/budget/decisions.md lines 6300-6327 -->
## 2026-08-15 — Project cap raised to $213.00 for Phase A

- **Context:** Phase A did not fit under `$211.07`. Repriced from the measured
  Stage-3 battery it was `$12.36 expected / $20.13 hard` against `$19.5238`
  remaining — short by `$0.61`.
- **Decision:** the maintainer approved raising the cap, stating "e.g. $213-214".
  `$213.00` was selected from that range as the conservative end and recorded in
  `BUDGET_LEDGER.md`. Nothing has been spent against it.
- **Alternatives considered and declined:** dropping the conditional third seed
  (hard would fall to `$16.60`, but Stage 3 measured real seed disagreement —
  GSM8K 0.5667 vs 0.3000, math_verified 0.4000 vs 0.0667 — and sc is the escape
  hatch for exactly that, so this is a design change, not an accounting one);
  cutting the `$3.00` infrastructure reserve (four of eight continuation attempts
  hit an infrastructure event).
- **The binding price is the launcher's, not the document's.**
  `logs/autoinit_phase_a_repricing.md` priced search and probes but not the
  session around them. `make_plan` prices setup, attestation, selection,
  manifest, synchronization, transfer, a 10% contingency and a 20-minute
  artifact-recovery reserve, and computes **expected $17.8933 / soft $19.6826 /
  hard $20.0126**, of which `$3.5328` is the conditional tie-break rung. Expected
  cost of a Phase A that resolves after two seeds is **$14.3604**. Margin after a
  worst-case run: `$1.4412`.
- **Phase A is prepared, not authorized.** No `PhaseAAuthorization` artifact has
  been issued; the launcher refuses to create a pod without one, and the raised
  cap does not by itself authorize a launch.
- **Revisit when:** an authorization is issued, or the operator-build measurement
  moves the search allowance.

<!-- logs/budget/decisions.md lines 6328-6396 -->
## 2026-08-15 — Searched-leaf durability: measured, and it needs no relay growth

- **Context:** the last open item before a Phase-A authorization. Settled before
  the harness digest is computed, because the retention rule lives in the
  launcher and driver — deciding it afterwards would invalidate an issued digest.
- **Measured, not inferred:** relay `usedStorage` **91.54 GiB**
  (98,287,134,179 B via `?expand[]=usedStorage`; LFS inventory sum 92.03 GiB over
  1,143 files) against the still-inferred 100 GB / 93.13 GiB limit — **1.60 GiB
  of headroom**. A 596M bf16 initialization is **1.121 GiB**
  (`stage1/qwen3_0p6b_init_v0/checkpoint`, corroborated by the 1.12 GiB
  `size_human` already in `checkpoint_tombstones.json`), so five leaves are
  **5.61 GiB**. They do not fit; neither do two.
- **Decision:** relay staging of searched leaves is **off**. The requirement is
  met on the pod's 200 GB container disk instead. All five leaves stay
  materialized through rung 1 and the materialization of the sa survivor
  decision; the two survivors and the control stay through rung 2 and any
  conditional rung 3; only the finalists are pulled to the dev box.
- **This is a property of the frozen search, not new machinery.**
  `BeamSearch._release_weights` fires only for states pruned from the beam,
  inside the `if partial:` branch; a complete leaf is appended to `self.leaves`
  and never released (`keep_leaf_weights=True`). Verified at the call site.
- **What a rejected leaf keeps:** `audit/autoinit_phase_a/leaf_retention.json`,
  written the moment the rung-1 selection materializes, in the shape
  `checkpoint_tombstones.json` uses — artifact digest, weights sha256, search
  lineage, sa probe id, sa result, sa evaluation-protocol hash, selection rule
  and rejection reason, for **all five** leaves and the control. It loses its
  bytes and keeps its accountability.
- **Nothing is deleted and nothing is shrunk.** Rejected leaves are simply not
  fetched; the pod is destroyed at teardown either way. The design is unchanged:
  5 searched leaves, the canonical control, sa → best 2 + control → sb,
  conditional sc, no fourth seed.
- **`transfer/` is left alone.** It is 7.66 GiB of superseded git bundles, all
  reproducible from git, and the obvious place to find headroom if the relay is
  ever needed for this. Reclaiming it is a deletion and therefore a maintainer
  decision (P12); Phase A does not need it, so it is recorded and untouched.
- **Exposure accepted, stated plainly:** off-pod durability *during* the run is
  not provided. A pod lost before teardown loses the leaves, and since weight
  hashes are not reproducible across sessions a relaunch re-searches rather than
  resumes. That is a cost exposure bounded by the session's hard threshold, not a
  scientific-integrity one — and the alternative costs 5.61 GiB of permanent,
  irreclaimable quota that does not exist.
- **Also corrected:** the launcher previously fetched only a *winner*. An
  `unresolved_equivalence` outcome has no winner and both tied candidates are the
  result, so it now fetches the finalists.
- **Revisit when:** the relay limit is confirmed from the billing page, or a
  future session actually needs leaf checkpoints off-pod.

### Correction, same day: `transfer/` is not 7.66 GiB of reclaimable bundles

The entry above recorded `transfer/` as "7.66 GiB of superseded git bundles, all
reproducible from git" and named it the obvious reclaim option. **That inherited
the 2026-08-14 characterization, when the group really was 0.17 GiB of bundles,
and it is wrong now.** Measured today:

```
transfer/wheelhouse_cu128_cp312    3.821 GiB   91 files   offline train env
transfer/wheelhouse_vllm_cp312     3.620 GiB  196 files   offline vLLM env
loose files (mostly *.bundle)      0.219 GiB   85 files   ~0.19 GiB reclaimable
```

The wheelhouses are what keep PyPI off the paid setup's critical path — four of
five host draws once died resolving and downloading from it. Deleting them would
break every future pod and cost dev-box uplink to restore.

Genuinely reclaimable: **~0.19 GiB**, not 7.66. The conclusion is unchanged and
in fact firmer — reclaiming everything reclaimable still leaves ~1.79 GiB against
5.61 GiB of leaves — but the escape hatch recorded above does not exist and
should not be reached for by a future session.

<!-- logs/budget/decisions.md lines 6397-6438 -->
## 2026-08-15 — Phase A attempt 1: setup gate failed closed at $0.1075, nothing ran

- **Outcome:** pod `ky8j0kbft9mp61`, L40S, 6.51 min, **$0.1075**. Aborted after
  draw 1, pod deleted, provider confirms gone. The driver never started, no
  stage ran, nothing was trained, and no permanent artifact was touched.
- **Cause:** the pod's blocking CPU test suite failed exactly one test,
  `test_setup_verifies_THIS_sessions_authorization_and_fails_closed`.
- **The setup gate was RIGHT; the test's environment was not controlled.** The
  launcher invokes setup as `SESSION_KIND=phase_a bash autoinit_preflight_setup.sh`,
  which puts that variable in setup's environment and therefore in every child's
  — including the pytest gate. That test extracts setup's authorization block and
  executes it, popping `SESSION_AUTH_PATH` and `SESSION_PLAN_HASH` from the
  environment but not `SESSION_KIND`. So on a Phase-A pod it ran the block's
  `phase_a` branch against the **continuation's** `SpendAuthorization` artifact,
  which `PhaseAAuthorization.load` correctly refuses with exit 98. The refusal is
  the designed behaviour; the test asserted `returncode == 0`.
- **Why nothing local could catch it.** With `SESSION_KIND` unset the test takes
  the `spend` branch and passes. It passed in the full suite (1694), under the
  pod simulator (1670, zero failures), and standalone. It fails **only** when a
  Phase-A launcher supplies the variable — i.e. only on a real Phase-A pod.
  Reproduced on the dev box afterwards with `SESSION_KIND=phase_a pytest ...`,
  and a full suite under that environment isolates the blast radius to this one
  test: 1693 passed, 1 failed.
- **Fix:** one line — the test pops `SESSION_KIND` alongside the two session
  variables it already controls. Verified passing both with the variable set and
  unset.
- **The harness digest is UNCHANGED.** `tests/` is not in
  `PHASE_A_HARNESS_SOURCE_FILES_V1`, so the fix leaves the digest at
  `ea2f360b…` — the authorization still covers byte-identically the same
  executable, and no reissue is needed on identity grounds.
- **But the authorization is spent on scope.** Its own `scope_note` reads "Phase
  A only, **one launcher invocation**", and that invocation has occurred. A
  relaunch is a second invocation and needs a fresh grant, exactly as the eight
  continuation attempts each did. Stopping here is the authorization boundary the
  maintainer named, not a judgement call.
- **The generalisable lesson**, which this project has now paid for three times
  in different costumes: a test that reads ambient environment is a test whose
  result depends on who invoked it. The pod simulator hides *artifacts* and does
  not simulate the *environment*, so it cannot catch this class. Running the
  suite under the launcher's own setup environment is what would have.
- **Revisit when:** a fresh authorization is issued for attempt 2.

<!-- logs/budget/decisions.md lines 6439-6482 -->
## 2026-08-15 — Phase A attempt 2: stage-0 gate failed closed at $0.4665

- **Outcome:** pod `fa2sgl62t3l8q0`, L40S, 28.27 min, **$0.4665**. Terminal
  `PHASE_A_FAILED`, pod deleted, provider confirms gone. No stage passed, nothing
  was trained, no permanent artifact was touched.
- **Setup PASSED.** The `SESSION_KIND` fix from attempt 1 held: the pod's
  blocking CPU test suite cleared at 16:43:57 and the driver detached at
  16:44:05, confirmed by descriptor probe. Attempt 1's failure mode is closed.
- **The driver then died one second later, in its own stage 0.** The
  engine-probe invocation omitted `--model`, which
  `scripts/pod/autoinit_engine_probe.py` marks `required=True`; argparse exited
  rc=2 before vLLM loaded anything. The continuation driver passes
  `--model CANONICAL_INIT --out … --image-digest …`; the Phase-A driver was
  written with only `--out`.
- **No gate misbehaved.** Stage 0 refused a non-zero return code exactly as
  written, the session failed closed, the artifact gate collected under the
  reduced spec, and teardown was provider-confirmed. The defect is mine, in the
  driver.
- **Why nothing caught it.** `scripts/experiments/stage-1/phase_a/tests/test_phase_a_rehearsal.py` drives the
  driver's full lifecycle with every stage **scripted** — `stage0()` in the
  rehearsal returns a canned pass and never builds the real argv. So the line
  had never executed anywhere: not locally, not in the simulator, not under
  `SESSION_KIND=phase_a`. This is the same class as the `KeyError: 'metrics'`
  that cost $0.29 in the micro-preflight, and it is the fourth time this project
  has paid for a never-executed line.
- **Fix:** pass `--model CANONICAL_INIT` and `--image-digest`, matching the
  continuation's working call.
- **Regression:** one test that reads each callee's REAL parser for
  `required=True` flags and each caller's argv, across **all five** scripts the
  driver invokes — not just the one that broke. Audited at the time: the other
  four (`train_stage3`, `uncapped_eval`, `score_recovery_search`,
  `verify_frozen_assets`) already supply every required argument, so this was the
  only defect of its class. Mutation-verified by re-removing `--model`.
- **Consequence for the grant:** the driver is inside
  `PHASE_A_HARNESS_SOURCE_FILES_V1`, so this fix moves the harness digest and
  **voids** `autoinit.phase_a.2026-08-15T1610Z` (`d7fa15f3…`). A third attempt
  needs a fresh commit, digest, authorization and bundle. Not self-authorized;
  stopped at the boundary and reported.
- **Standing lesson, now paid for four times:** a rehearsal that scripts a stage
  proves the *lifecycle*, not the *stage*. Any external command a driver builds
  must have its argv checked against the callee's own parser, because the
  cheapest place to discover a missing required flag is a unit test and the most
  expensive is a GPU.

<!-- logs/budget/decisions.md lines 6483-6526 -->
## 2026-08-15 — Phase A attempt 3: stage-0 gate failed closed at $0.2103

- **Outcome:** pod `6mzp8m92qksalv`, 12.75 min, **$0.2103**. `PHASE_A_FAILED`,
  pod deleted, provider confirms gone. No stage passed, nothing trained.
- **Setup passed in 5.2 min** (warm image, against 21 min on attempt 2 — the 30×
  setup variance again). Driver detached, confirmed by descriptor probe.
- **Cause:** `TypeError: declared_generation_protocol() takes 0 positional
  arguments but 1 was given`. The driver passed it the engine-probe JSON; the
  function takes none. The continuation's working form is
  `declared_generation_protocol().materialized(generation_source_digest=…,
  degeneration_source_digest=…)`. I invented a signature.
- **No gate misbehaved**, again. Stage 0 refused, the session failed closed, the
  artifact gate collected 7 files under the reduced spec, teardown was
  provider-confirmed.

### The pattern is now unambiguous, and it is not bad luck

Three attempts, three defects, **all in setup or stage 0, none in the science**:

| attempt | cost | defect | class |
| --- | ---: | --- | --- |
| 1 | $0.1075 | a test read ambient `SESSION_KIND` | environment |
| 2 | $0.4665 | engine-probe argv missing `--model` | external argv |
| 3 | $0.2103 | `declared_generation_protocol()` called with an argument | in-process call |

Total **$0.7843** for zero stages passed. Every one was found on a paid pod, and
every one is the same root cause: **`scripts/experiments/stage-1/phase_a/tests/test_phase_a_rehearsal.py` drives
the driver's lifecycle with all six stages SCRIPTED.** Its `stage0()` returns a
canned pass. The real `stage0()` body — the engine probe invocation, the
protocol construction, the `assert_preregistered` binding, the threshold
materialization — has never executed anywhere: not locally, not under the pod
simulator, not under `SESSION_KIND=phase_a`.

The attempt-2 regression fixed the *symptom class* it had just seen (argv for
external scripts) rather than the cause. A static signature audit run after
attempt 3 finds exactly one arity mismatch across the ten imported callables the
driver invokes — but arity cannot see a wrong-typed argument, a missing
`.materialized(...)`, or a protocol comparison built the wrong way round, so
that is a **lower bound**, not an all-clear.

- **Not self-authorized.** Stopped at the boundary and reported, as instructed.
- **Budget:** $192.3305 spent, $20.6695 remaining against a $20.0126 hard bound
  — **$0.6569** of margin. A fourth attempt fits only if it is the last one.

<!-- logs/budget/decisions.md lines 6527-6568 -->
## 2026-08-15 — Phase A attempt 4: the Stage-3 binding refused, and it was right to

- **Outcome:** pod `vt3qm7j9vpct6c`, 12.44 min, **$0.2052**. `PHASE_A_FAILED`,
  deleted, provider confirms gone. No stage passed, nothing trained.
- **This is not a fifth code defect.** Stage 0's real body ran end to end — the
  ported protocol construction, verified at $0, held — and the **new Stage-3
  binding then refused**, exactly as designed. Observed protocol `17218f7c…`
  against the pinned `250f72ef…`.
- **The cause is one field.** Every observation that governs generation
  semantics matched exactly: vLLM 0.27.1, transformers 5.15.0, torch
  2.13.0+cu130, bfloat16, `gpu_memory_utilization` 0.9, `max_num_seqs` 256,
  `max_num_batched_tokens` 8192, `enforce_eager` False, `tokenizer_sha256`,
  `chat_template_sha256`, `resolved_context` 8192, `context_source`,
  `stop_token_ids`. Only `runtime_digest` differed — and inside the runtime,
  only `image_digest`:

```
stage 3    runpod/pytorch:1.1.0-cu1300-torch291-ubuntu2404@580.159.03
attempt 4  runpod/pytorch:1.1.0-cu1300-torch291-ubuntu2404@580.126.09
```

  Same image tag. The suffix is the **host NVIDIA driver version**, appended by
  `Preflight.read_image_digest` (`nvidia-smi --query-gpu=driver_version` when
  `/etc/podinfo/image_digest` is absent).

- **So the binding is currently gated on a host lottery.** RunPod assigns
  whatever host is free. Across four attempts the drawn drivers were
  `580.159.03`, `580.126.09`, `580.126.09`, `580.126.09`; Stage 3 ran on
  `580.159.03`. Attempt 2 would have matched. This is not a property the science
  requires — the driver version does not enter generation semantics — but it is
  transitively inside the protocol hash.
- **The gate is not wrong, and it is not being softened here.** It is enforcing
  precisely what was specified: candidates must be measured under the protocol
  the selection thresholds came from. Whether `image_digest` should carry the
  host driver, or whether the Stage-3 protocol should be re-materialized under a
  currently-drawable runtime, is a **scientific/infrastructure decision for the
  maintainer**, not something to patch mid-effort.
- **Stopped at the boundary.** No attempt 5 is authorized, implied, or prepared.
- **Position:** $192.5357 spent, $20.4643 remaining, **$0.4517** of margin
  against a $20.0126 hard bound. Four attempts have cost **$0.9895** with zero
  stages passed.

<!-- logs/budget/decisions.md lines 6569-6632 -->
## 2026-08-15 — Runtime comparability v2, and the verification tool that corrupted the tree

**generation_runtime_comparability@v2** (`src/aadistill/autoinit/generation_compat.py`,
new module, deliberately outside `generation_source_digest` and the scoring
contract so `250f72ef…` does not move). It splits the field named `image_digest`,
which in the fallback path is really `imageName@nvidia_driver_version`: a real
container digest is material in full; otherwise the image ref is material and the
driver is recorded as provenance, under an explicit **same-580-branch**
constraint. This is not a claim that drivers are irrelevant — a branch change
still fails closed.

Reconstructed independently at $0 from the two saved engine probes:

```
                       v1 exact hash    v2 comparable identity
stage 3   (580.159.03)   250f72ef…          70a26e0b…
attempt 4 (580.126.09)   17218f7c…          70a26e0b…   converge
```

Sole formerly-material difference: the driver patch. Stage 0 now requires BOTH
that the thresholds still bind to the untouched `250f72ef…` and that the live
protocol is v2-comparable to it. Stage-3 artifacts are byte-identical, hashed
into `logs/autoinit_phase_a_protocol_compat_v2.json` as evidence.

Four mutations caught: dropping the branch constraint, demoting the image,
demoting the user-space stack, mishandling a real content digest. The last one
initially passed — no live evidence exercises the content-digest branch — and is
now covered directly.

### The verification tool was corrupting the repository

`simulate_pod_env.sh` restored with `mv "$saved" "$dest"`. When the run had
RECREATED the destination — `artifacts/audit` is recreated by any driver
rehearsal — `mv` nested the saved directory inside the recreation. It happened
twice on 2026-08-15, burying the real `artifacts/audit` at
`artifacts/audit/artifacts@audit/artifacts@audit/` and turning 11 tests into
**skips**. Skips are not failures, so the suite read green at "1714 passed, 18
skipped"; it was caught only because the skip COUNT looked wrong. Cause: two
sweeps overlapping, which nothing prevented.

Repaired: restore reproduces the exact pre-simulation state and quarantines a
recreated destination rather than nesting or deleting it; a `mkdir` lock makes a
concurrent sweep exit 3 without running or restoring; a non-empty `$HIDE` at
startup exits 4 rather than adopting a dead sweep's files. The anti-race property
is the trap being armed only AFTER the lock — an in-function holder guard was
written, found unreachable by mutation, and removed rather than left as
decoration that invites false confidence.

Verified on the real thing: the sweep hit the exact bug condition (`quarantined a
recreated artifacts/audit`), the artifact-tree fingerprint is identical before
and after (`670e17cf…`, 72 entries under `artifacts/audit`), the hide dir is
empty and the lock released. Normal suite back to **1732 passed / 7 skipped**.

`artifacts/audit` was repaired non-destructively (backup at
`artifacts/_audit_nested_bak`, holding only regenerated
`frozen_asset_verification.json` copies) and `artifacts/stage3/ladder_uniform`
re-fetched from the relay. Nothing tracked, scientific, or on the relay was
affected; `artifacts/` is gitignored.

`generation_compat.py` is imported by the paid Stage-0 path and is therefore in
`PHASE_A_HARNESS_SOURCE_FILES_V1` (13 files), while remaining outside both
historical digests — verified: generation `a1b51736…` and scoring `808080a7…` are
unchanged.

<!-- logs/budget/decisions.md lines 6633-6668 -->
## 2026-08-16 — Attempt 5: stage 0 PASSED at last; stage 1 failed on an unstaged input

- **Outcome:** pod `s797g6xphdibms`, 38.94 min, **$0.6426**. `PHASE_A_FAILED` at
  stage 1. Pod deleted, provider confirms gone, nothing trained. The 38.9 min
  includes a redrawn host (`vvsohv60cuuokx` was abandoned).
- **Stage 0 passed — the first time in five attempts.** The attestation was
  written with `evaluation_protocol_hash` `250f72ef…`, comparable identity
  `70a26e0b…`, and the Stage-3 binding satisfied. The real-body rehearsal and the
  v2 migration did what they were built to do.
- **Honest caveat:** this pod drew driver **580.159.03**, the *same* as Stage 3,
  so `driver_patch_differs` was `False` and the old v1 exact-equality rule would
  have passed here too. v2 is still correct and is proven at $0 against
  attempt-4's 580.126.09 evidence, but on hardware it has not yet been the thing
  that made the difference. Do not cite this run as v2's on-pod validation.
- **Stage 1 failed on its first real execution:**

```
CalibrationError: calib.domain_balanced@v1:
  /workspace/aad/artifacts/stage1/e8_calibration_v1/items.jsonl is missing
```

  `scripts/autoinit/phase_a_search.py:124` calls `DOMAIN_BALANCED_V1.resolve()`,
  which reads that file. It is **not** in the launcher's `LOCAL_ASSETS`, **not**
  in the relay precheck's `need` list, and **incomplete on the dev box** (only
  `docs.jsonl` and `general_disjointness.json` are present). It *is* on the relay
  at `e8_inputs_20260810/calibration_v1/items.jsonl`.
- **This is the predicted class.** Stages 1–5 are scripted in the lifecycle
  rehearsal, so stage 1's body had never executed. The fix is a staging and
  precheck change, not science: fetch the calibration from the relay and add it
  to the $0 precheck so a missing required input fails before a pod exists.
- **The budget no longer fits.** $193.1783 spent, $19.8217 remaining against a
  $20.0126 hard bound — **short by $0.1909**. Five attempts have cost $1.6321
  with one stage passed. A sixth attempt needs a cap decision, not merely an
  authorization, and neither is in hand.
- Stopped at the boundary. No attempt 6 authorized, implied, or prepared.

<!-- logs/budget/decisions.md lines 6669-6749 -->
## 2026-08-16 — Stages 1–5 executed for real at $0; two pod-fatal defects fixed

- **Context:** attempt 5 passed stage 0 and died in stage 1 on the un-staged
  calibration mixture. Stages 1–5 were still *scripted* in the lifecycle
  rehearsal, so their bodies had still never executed anywhere. The maintainer
  authorized one final rehearsal expansion: stage the frozen
  `calib.domain_balanced@v1` input, execute the real `stage1()` at toy scale
  with the production calibration dependency, then execute the real
  `stage2()`–`stage5()` orchestration with only training/generation stubbed.
- **Decision:** execute them, and fix what execution found.

  [`scripts/experiments/stage-1/phase_a/tests/test_phase_a_stages1_5_execute.py`](../../../../../scripts/stages/stage-1/phase_a/tests/test_phase_a_stages1_5_execute.py)
  runs the real `PhaseADriver` stages **0 → 5** end to end on CPU. Substituted:
  the teacher/target geometry (32-wide/6-layer teacher, 16-wide/4-layer target,
  at the **real** 151,936 vocabulary so production calibration token ids are
  valid), the item counts, the vLLM engine probe, and the probe training
  subprocess + generation battery. `run_probe`'s journal and resume binding,
  `probe_config`'s `PROBE_OVERRIDES` derivation, pooling, both selections, leaf
  retention, both stage-4 branches and the final report all run for real. The
  battery stub's shape is copied from a real
  `preflight_ctl_r0860k_sa_recovery_search.json` rather than invented.

- **Three defects, all in never-executed code, all pod-fatal:**

  1. **`ids` vs `input_ids`.** The frozen mixture stores tokens under `ids` (a
     list); every operator reads `i["input_ids"]` (a `[1, T]` LongTensor).
     `dry_run_search.py` built its own items already in the operator shape, so
     no zero-cost run had ever handed a real one to an operator. Adapted in
     `phase_a_search.as_operator_items`, deliberately **not** in
     `calibration.py`: the stored form is what `mixture_content_sha256` and the
     pinned `d65c1f40…` are defined over.
  2. **`stage1` read `manifest["suite_hash"]`.** That key does not exist in
     `state_eval_v1/manifest.json` and never has. The `KeyError` would have been
     raised *after* the full GPU beam search — the most expensive point in the
     session. Replaced with two pinned bindings: the preregistered
     `content_sha256` `a1197205…` (what `verify_frozen_assets.py` re-derives)
     and the structural suite hash `6421fa4c…` (what the ranking reads). Pinned
     rather than re-read from the staged manifest, because a check that loads
     both sides from the same directory verifies nothing.
  3. **`depth.causal_kl_greedy_v1` held 33.8 GiB of reference logits.** It
     cached the unbypassed parent's logits for the whole mixture,
     unconditionally, widened to float32 on the host: 59,763 positions ×
     151,936 vocabulary × 4 B, per invocation. The first execution against the
     real mixture was killed by the OOM killer.

- **Alternatives considered for (3):** raise the pod's host memory (leaves an
  unquantified failure mode and cannot run the rehearsal at all); store the
  cache in float16 (changes nothing about the missing budget check); reorder
  `greedy_removal` to item-outermost (touches `contribution.py`, which E8a also
  uses). Chosen instead: **restore the policy E8a already shipped and the port
  dropped** — size the cache, check it against the memory that binds, cache when
  it fits, recompute per candidate when it does not, and say so loudly.
  Recomputing is numerically identical, asserted rather than assumed: identical
  removal order, identical kept layers and identical candidate score tables in
  [`tests/initialization/test_depth_reference_cache.py`](../../../../../tests/initialization/test_depth_reference_cache.py).
  The headroom is read from the **host** (cgroup grant ∩ `/proc/meminfo`), not
  from `torch.cuda.mem_get_info`: E8a's cache lived on the accelerator, this one
  is `.cpu()`, and copying the probe would have compared a host allocation
  against free VRAM. The decision is recorded in `artifacts`, not `trace`,
  because `trace` is compared field-for-field between two invocations and which
  path ran depends on the host.
- **Not changed:** the operator ledger (`ok: True`, no `changed`), the
  preregistered `signature_hash` `81066046…`, the objective, the equivalence
  interval, the feasibility floor, the seeds, the search space, the recovery
  design, and the price. Declared semantics did not move; only the memory path.
- **Also fixed:** `leaf_retention.json` counted the control inside `n_advancing`
  next to `n_leaves: 5`, so stage 2 logged "3 leaves advance" for two leaves.
  Now `n_advancing + n_rejected == n_leaves`, with `n_control_advancing`
  separate.
- **Measured:** one depth invocation over the **complete** 59,763-position
  mixture now peaks at **4.36 GiB** instead of 33.8, in 349 s
  ([`autoinit_phase_a_full_mixture_depth.json`](../analyses/autoinit_phase_a_full_mixture_depth.json)).
- **Risk that remains, unmeasured:** on the pod the model is bf16, so the cache
  is **16.91 GiB** and needs ≳25.6 GiB of host headroom to be taken. RunPod
  advertises 94 GB at the 1×L40S price point, so the cached path — the one the
  180-minute search allowance is priced from — is *expected*. The pod's actual
  cgroup grant has never been measured. If the fallback engages, that operator
  costs ~2× its forward passes and the search may exceed its allowance; the run
  now says which path it took instead of failing silently.
- **Revisit when:** the first pod records a `reference_cache` decision.

<!-- logs/budget/decisions.md lines 6750-6819 -->
## 2026-08-16 — Reference-cache fallback audit: the hard bound is repriced to $22.4508

- **Context:** the cgroup-aware cache decision plus a numerically-identical
  recompute fallback is sufficient for memory *safety*. What was not established
  was **runtime coverage**: how much extra search time the fallback costs if the
  pod's cgroup cannot take the 16.91 GiB (bf16) reference cache. Derived at $0;
  no pod was created and host RAM was not measured.
- **Topology.** Under the frozen schedule (width 6, warmup 1, one profile), a
  DEPTH operator can only be invoked by a parent that has not yet applied DEPTH.
  Worst case every beam slot holds such a parent: **1 + 3 + 6 + 6 = 16**
  `depth.causal_kl_greedy_v1` invocations. Consistent with the preregistration's
  39–56 states / 7–13 leaves.
- **Cost.** Priced on `L40S_MEASURED`, whose 88.83 effective TFLOP/s is
  calibrated on E8a's **measured** 1,300 s for 260 subset evaluations over this
  exact mixture — and the model reproduces that 1,300 s for the level-0
  invocation, which is the round trip. Worst case: **133.59 min cached**,
  **+147.77 min** if every invocation falls back. The overhead is **2.10×**, not
  2×, because the recompute path performs a full-depth intact forward per
  candidate evaluation while the ablated forwards it parallels run at the mean
  31.66 surviving blocks.
- **It is binary.** The cache size is `positions × vocab × itemsize` and does not
  depend on the parent's width, so it is 16.91 GiB at every level: either all 16
  invocations cache or none do.
- **Measured, and deliberately not used as the ratio.** The same operator on 12
  real calibration items: cached 26.08 s / 6.09 GiB peak, recompute 30.88 s /
  3.20 GiB peak, **identical removal order and identical candidate score
  tables**. The 1.18× there is not the pod's ratio — at toy width the cost is
  dominated by the 151,936-wide lm_head and the float32 `distortion` reduction,
  which both paths pay per (item, candidate) and which cancel out of the
  difference. The measurement establishes agreement and behaviour, the FLOP
  model establishes the ratio.
- **Verdict: it does not fit.** 147.77 min exceeds the 180-minute search
  allowance's headroom and pushes the session past its 1,212.88-minute hard
  contingency.
- **Decision:** add the fallback minutes as an explicit reserve on the **hard
  bound only**, the way the 20-minute artifact-recovery reserve is added.
  Expected and soft describe the cached path and do not move.

  | | before | after |
  | --- | ---: | ---: |
  | expected | $17.8933 | $17.8933 |
  | soft stop | $19.6826 | $19.6826 |
  | **hard terminate** | **$20.0126** | **$22.4508** |

  Minimum cumulative cap for one complete attempt: **$215.6291**.
- **Consequence if the fallback engages.** With the soft stop unchanged, the run
  spends the extra 147.77 min in the search and then soft-stops ~0.55 probe
  early. Rungs 1 and 2 (9 probes) still fit; the **conditional** tie-break rung
  would be truncated. Protecting the full 12-probe design under the fallback
  costs $22.6947 hard instead.
- **Alternatives considered:** buy a pod to measure the cgroup grant (forbidden,
  and it would price one host draw rather than the class); require a host RAM
  minimum (a host lottery, and the same mistake the v1 image-digest rule made);
  cache only as many items as fit (strictly better and numerically identical,
  but an implementation change that was not requested and would need its own
  validation — recorded as available, not taken).
- **Separate finding, NOT folded into the reprice.** The 180-minute allowance
  predates any measured operator-build term:
  `autoinit_phase_a_repricing.md` prices the search as "39–56 states × (≈2.6 min
  evaluation + ≈8 s statistics) with the operator build **unmeasured** and
  covered by the gap to the hard column". This audit puts one operator's build
  alone, **cached**, at 133.59 min — 74% of the whole allowance before any
  evaluation, statistics or other operator. The project's own model for the
  frozen configuration (`L40S, 1 profile, beam 6`) gives 56.1–216.2 min against
  the 180 priced; the 180 appears to come from the **beam-4** row (182.07 min).
  Folding that in as well would put the hard bound at $23.0483 and the minimum
  cap at $216.2266. Reported for a maintainer decision.
- **Revisit when:** a pod records its `reference_cache` decision and its actual
  stage-1 wall clock.

<!-- logs/budget/decisions.md lines 6820-6873 -->
## 2026-08-17 — Budget-semantics correction: both reserves move BEFORE the soft stop

- **Context:** yesterday's reprice put the 147.77-minute fallback reserve on the
  hard bound only, and left the beam-6 pricing gap out entirely. The maintainer
  rejected both halves.
- **Why hard-only was wrong.** The fallback is consumed *entirely inside
  stage 1*, and `PhaseADriver.afford()` refuses to **start** work that would
  cross the **soft** stop. A reserve after the soft stop therefore moves only
  the watchdog's kill time: it protects the pod and not the experiment. The
  search would have spent its extra 147.77 min and then `afford()` would have
  refused later probes — including a legitimately triggered conditional seed-sc
  rung. The frozen design retains the full third-seed path, so that trade is not
  available.
- **Why the beam-6 gap is now folded in.** `SEARCH_MINUTES = 180` was taken from
  the cost model's **beam-4** row (182.07 min). The frozen schedule is **beam 6**,
  whose row is 12,972.95 s = 216.22 min. A 36.22-minute difference between the
  priced allowance and the model's own figure for the configuration actually
  frozen is a **pricing defect**, not an unmeasured contingency, and defects are
  corrected rather than reserved against.
- **Decision.** `plan_session` gains `soft_stop_reserves`: named reserves added
  **after** the contingency multiplier and **before** the soft stop. Placement is
  the whole point and is asserted in `tests/infrastructure/test_budget.py` — a
  reserve folded into `expected` would be multiplied by the contingency and
  would inflate the figure an authorization request quotes; one added after the
  soft stop would not protect the work.

  ```
  expected  = 1084.4400 min = $17.8933   (cached path, unchanged)
  soft      = expected x 1.10
              + 147.7683  stage1_reference_cache_fallback
              +  36.2158  beam6_search_pricing_correction
            = 1376.8681 min = $22.7183
  hard      = soft + 20.0 artifact recovery
            = 1396.8681 min = $23.0483
  ```

  Reproduced by `PhaseA.make_plan` at $0 and pinned in
  `scripts/experiments/stage-1/phase_a/tests/test_phase_a_rehearsal.py`, which also asserts that the worst case
  — the full 180-minute search allowance plus **both** reserves plus all 12
  probes — lands inside the soft stop with the entire 10% contingency still
  intact. That is the property that keeps seed sc reachable.
- **Authorization cap `$23.0484`, not `$23.0483`.** The priced figure is
  `$23.048325` and `require_within_cap` refuses `projected > cap`, so the cap is
  the 4-dp **ceiling**; rounded down, the launcher would refuse its own plan by
  2.5e-5 dollars. Pinned to within 1e-4 of the priced value so it cannot drift
  into a loose grant either.
- **Cap position.** Minimum cumulative cap **$216.2267** against $193.1783 spent.
  The maintainer **recommends $217.00**; it is **not approved and not recorded**
  in `BUDGET_LEDGER.md`, and no Attempt-6 authorization is issued until it is.
  All three pricing bases ($20.0126, $22.4508, $23.0483) are recorded there as
  superseded, because a threshold that moves silently is how E6b overran.
- **Not changed:** the search, the schedule, the seeds, the thresholds, the
  recovery design, the science. No partial caching. No rehearsal expansion.

<!-- logs/budget/decisions.md lines 6874-6932 -->
## 2026-08-16 — Attempt 6: STAGE 0 PASSED, stage 1 died on device placement ($0.3552)

- **Result:** `PHASE_A_FAILED`, blocking stage 1. Pod `wgm2tamw8nu9f5` deleted,
  provider confirms gone, 21.5 min, **$0.3552** of the $23.0484 authorization.
  Nothing was trained; the permanent controls were inputs and are untouched.
- **Stage 0 passed for the second time**, in 3.1 min: frozen assets, the frozen
  science plan, both thresholds, the engine probe, the generation protocol, the
  Stage-3 binding under `generation_runtime_comparability@v2` and the
  attestation. The three defects fixed on 2026-08-16 all held — in particular
  **the calibration mixture staged** (`precheck OK: 3 relay inputs`, where every
  previous attempt reported 2), so the attempt-5 failure did not recur.
- **The failure:**

```
RuntimeError: Expected all tensors to be on the same device, but got index is on
cuda:0, different from other tensors on cpu
(when checking argument in method wrapper_CUDA__index_select)
```

- **Exact cause, and it is certain.** `BeamSearch._validate`
  (`src/aadistill/autoinit/search.py`) compares the operator's in-memory child
  against the reloaded checkpoint:

  ```python
  ids = torch.tensor([[1, 2, 3, 4, 5]], device=self.config.device)  # cuda:0
  a = produced(ids).logits     # <- `produced` is on CPU
  b = reloaded(ids).logits     # <- reloaded via adapter.load(..., device=...)
  ```

  `reloaded` is placed by `adapter.load(..., device=self.config.device)`.
  `produced` is `outcome.model`, built by `ChildBuilder` →
  `Qwen3Adapter.build_model` → `build_student`, which does `.to(dtype)` and
  **never `.to(device)`**. On a GPU the embedding lookup then indexes CPU
  weights with a CUDA index. The run log confirms the position: teacher loaded,
  child written (`Writing model shards`), child reloaded (`Loading weights`),
  then the failure — i.e. inside `_validate`, before the measurement.
- **Why $0 could not have caught it, and this is the point.** Every zero-cost
  execution of this path — including the full real-body stage-1 run on
  2026-08-16 — passes `device="cpu"`. With `config.device == "cpu"` the ids are
  on CPU, the child is on CPU, and the comparison succeeds. **The one
  substitution the rehearsal makes is the one that erases the bug.** A rehearsal
  that stubs the model boundary cannot test device placement, by construction;
  it is not that the rehearsal was too shallow, it is that CPU is not a weaker
  GPU.
- **Second finding:** the driver records `f"{type(exc).__name__}: {exc}"` for an
  in-process stage failure and keeps no traceback. Subprocess stages keep a log
  tail; stages 1 and 5 run in-process and do not. The frame was recoverable here
  only because the message named `index_select` and the run log fixed the
  position. That is luck, not evidence.
- **Status: STOPPED.** The maintainer's instruction was "If it fails closed,
  stop; no Attempt 7 is implied." No Attempt 7 is prepared, authorized or
  funded. $23.8217 remained under the $217.00 cap before this run; $23.4665
  remains after it, which is not permission.
- **If a seventh attempt is ever authorized**, the fix is one placement — put the
  produced child on `config.device` before `_validate` forwards through it (or
  place it in `ChildBuilder`) — and the test that would have caught it must run
  the validation path with `config.device` set to a device the model is not on,
  which is testable on CPU by asserting the placement rather than the arithmetic.

<!-- logs/budget/decisions.md lines 6933-6990 -->
## 2026-08-17 — The device fix, at the boundary rather than globally

- **Context:** attempt 6's stage-1 failure. `BeamSearch._validate` forwards the
  produced child and the canonical reload through **one** input, and that input
  was built on `SearchConfig.device` — where the reload was placed, but not
  necessarily the child.
- **Decision:** fix it at the materialize/reload boundary. `ChildBuilder` still
  produces a CPU child; `build_student` is untouched.

  ```
  validation_device = model_device(model)        # where the child ACTUALLY is
  reloaded = adapter.load(ckpt, device=validation_device)
  _validate(..., device=validation_device)       # one numerical backend
  reloaded = reloaded.to(config.device)          # then measure on the search device
  ```

  `model_device` reads the weights rather than the config, which is the whole
  bug in one function. `validation_device` and `measurement_device` are recorded
  in `state.notes["validation"]`.
- **Why not move the children to CUDA globally.** Three reasons, and the first
  is the one that matters: a save/reload check that compared a host forward
  against a device forward would be measuring the **backend**, not the
  serialization — the number it reports, `reload_max_logit_diff`, would no
  longer mean what it says. Second, placing every child would duplicate it into
  VRAM to be checked, changing the memory model the search was priced under.
  Third, `build_student` is shared with Stage-1/Stage-3 code that has its own
  placement expectations.
- **One regression**,
  [`test_search_materialize_device_boundary.py`](../../../../../tests/initialization/test_search_materialize_device_boundary.py):
  drives the real `_materialize_and_measure` with the produced model on the host
  and `config.device` elsewhere, asserting the reload is loaded on the produced
  model's device, moved to the search device, and that the save/reload
  comparison still runs on one backend. It **records** placement instead of
  performing it, because the dev box has no GPU — which is precisely why the
  original bug survived every $0 run. Under the old assumption it raises
  `Torch not compiled with CUDA enabled` from
  `torch.tensor(..., device="cuda:0")`, verified by reverting the fix.
  The Phase-A rehearsal is **not** extended.
- **Tracebacks preserved.** `PhaseADriver.preserve_traceback` writes the full
  frame to `AUDIT/stage{n}_traceback.log` — collected with the rest of the audit
  directory — and into the evidence JSON, for the three **unexpected**
  `except Exception` sites. The short one-line reason is unchanged; it is what
  `record()` reports and what the launcher prints. The
  `RecoveryAdmissionError`/`AuthorizationError` branch is deliberately left
  alone: those are refusals whose message *is* the explanation. Attempt 6's
  frame was recoverable only because the message happened to name
  `index_select`.
- **Test hygiene note.** The new file is named `test_search_materialize_...` and
  imports `fake_family` lazily. Both are required: the lazy import keeps
  collection clean and the name sorts after `test_registry.py`, whose
  `test_the_kind_set_is_open` asserts the toy kinds are absent. Undoing the
  registrations afterwards is not an option — a module imports once, so
  unregistering what its import performed strands `test_search.py`.
- **Not changed:** search, science, thresholds, seeds, recovery, pricing, the
  harness file set, or the cumulative cap.
- **Status: STOPPED for a fresh one-use Attempt-7 authorization decision.** The
  previous approval stopped at attempt 6; the unused $23.4665 is not permission.

<!-- logs/budget/decisions.md lines 6991-7040 -->
## 2026-08-17 — Attempt 7: further into stage 1, a SECOND device bug ($0.3955)

- **Result:** `PHASE_A_FAILED`, blocking stage 1. Pod `n2kfqhyoya4zzj` deleted,
  provider confirms gone, 24.0 min, **$0.3955** of the $23.0484 per-launch
  authorization. Nothing trained; the permanent controls are inputs and are
  untouched. Cumulative spend **$193.9290**; **$23.0710** remains under the
  unchanged $217.00 cap.
- **Stage 0 passed for the third time**, in 3.0 min.
- **The attempt-6 fix held.** The search materialized, canonically reloaded,
  validated and MEASURED one state — `attention.weight_proxy_v0`, journalled at
  `validity: measured` — so `_materialize_and_measure` / `_validate` now work on
  a GPU. Stage 1 ran 5.7 min against attempt 6's 1.0 min and failed strictly
  later, in a different operator.
- **The traceback preservation paid for itself on its first run.** The whole
  frame is in
  [`autoinit_phase_a_attempt7/stage1_traceback.log`](../runs/attempt7/stage1_traceback.log),
  collected as a fifth artifact class. No guessing was required this time.

```
composite.stage1_sandwich_v0
  -> collect_activation_stats            operators/_common.py:127
  -> ActivationCollector.process         init/collect.py:76
  -> down_proj forward-pre-hook          init/collect.py:67
        self.ffn_abs_sum[idx] += a.abs().sum(0)
RuntimeError: Expected all tensors to be on the same device, but found at least
two devices, cuda:0 and cpu!
```

- **Cause.** `ActivationCollector.__init__` allocates every accumulator with
  `torch.zeros(...)` and no `device=`: `res_sum`, `res_sqsum`, `ffn_abs_sum`,
  `ffn_sq_sum`, `token_counts` are all on the host. The model runs on `cuda:0`,
  so the forward hook receives a CUDA activation and adds it into a CPU
  accumulator.
- **Why this had never fired.** `init/collect.py` is Stage-0 code. Its only
  previous execution is the Stage-0 regeneration recorded in
  `DEVBOX_CPU_MEASURED` — "949,859 tokens of 4.02B forward + float64 X^T X
  accumulation in 4,972 s" — **on the CPU-only dev box**, where the model and
  the accumulators are on the same device by accident. Phase A is its first GPU
  execution.
- **Same class as attempt 6, different site.** Both are "the model and this
  tensor are on the same device", true on CPU and false on GPU. Fixing the one
  the pod happened to reach first only revealed the next one. This is the third
  time a CPU-only $0 path has certified GPU-only code, and it is now clear that
  a *device-placement audit of every tensor the search touches on a GPU* is a
  different and larger piece of work than fixing whatever the last pod hit.
- **Status: STOPPED.** The authorization covered exactly one launcher
  invocation, it is spent, and its lineage gate refuses every later commit by
  construction. **No Attempt 8 is authorized, funded, prepared or implied.** The
  remaining $23.0710 is not permission. No fix has been implemented.

<!-- logs/budget/decisions.md lines 7473-7568 -->
## 2026-08-18 — The relay-side twin of the LOCAL_ASSETS defect, found and closed

- **Context:** a Phase-A readiness check, asked as a question rather than a task:
  is the shared setup's behaviour *fully* driven by the session declarations, or
  does `autoinit_preflight_setup.sh` still hold session-specific knowledge about
  checkpoint companion files, calibration, recovery packs, destinations or
  hashes? Seven properties were named to verify mechanically. **All seven
  failed.**
- **The finding.** The 2026-08-18 session refactor fixed the **dev-box** side —
  `SESSION_ASSETS`, so a session that declares no local asset gets none — and
  left the **relay** side exactly as it was. The shell went on naming three relay
  prefixes, ten filenames, four sha256 pins and a probe-to-ladder directory walk,
  unconditionally, for every session:

  | session | declared | staged for it | undeclared |
  | --- | ---: | ---: | ---: |
  | micro-preflight | 2 | 10 | 8, including the calibration mixture |
  | Phase A | 3 | 10 | 7 |
  | continuation | 2 (+2 transported) | 10 | 8, including the calibration mixture |
  | device canary | 2 | 10 | 8, including the whole recovery pack |

- **`RelayInput` documented the hole in its own docstring**: *"`None` means the
  setup script already knows and this entry exists only for the $0 precheck."*
  All eleven declarations across all four sessions used `dest=None`, and all used
  `sha256=None`. The field was consumed by exactly one line —
  `session_runner.py:222`, an existence check against the relay listing — with no
  connection to what setup staged. **Deleting a declaration therefore removed its
  $0 precheck while setup fetched the file anyway.** That is the exact failure
  mode of Phase-A attempt 5 ($0.6426 on an unstaged calibration), which is the
  failure the field was added to prevent, and the micro-preflight and the
  continuation were sitting in it for the calibration at the moment of this audit.
- **Seven of the ten were declared by no session at all** — the five checkpoint
  companion files `config.json`, `generation_config.json`, `tokenizer.json`,
  `tokenizer_config.json` and `chat_template.jinja`, plus the recovery pack's
  `ladder.json` and `audit.jsonl`. The five companions went undeclared on the
  reasoning that the weights are the artifact;
  `logs/autoinit_control_sb_packaging_repair.json` is the write-up of a control
  whose identity gates all passed and which could not be evaluated, because it
  shipped without its tokenizer.
- **Nothing would have caught a new one.** The single structural check over the
  setup script,
  `test_the_setup_script_installs_only_what_a_session_declares`, scans for
  `$WS/assets/<name>` — the local-asset path. Adding
  `fetch("e8_inputs_20260810/whatever", ...)` to the shared shell passed every
  test in the repository.
- **Decision — make the existing manifest authoritative, and change nothing
  else.** `RelayInput` now carries source, destination, digest and the second
  destination the recovery pack is mirrored to. `SESSION_RELAY_INPUTS` hands
  setup that manifest as JSON. The shell stages what it is given and verifies
  every declared digest **at every destination the file lands in**; it names no
  relay path, no destination and no digest of its own. `dest=None` survives and
  now means one thing — setup does not stage this — which is true of the
  continuation's two permanent controls, staged by `--transport`.
- **Alternatives rejected.** Reusing `aadistill.autoinit.datasets.DatasetAsset`:
  it carries the consumer-side path and hash but no relay source, so it would
  have needed relay-store knowledge added to the core — broader, and against
  `docs/REPO_LAYOUT.md` rule 1. Narrowing what each session stages to what it
  actually needs: that is a behaviour change, and a session pruned wrongly fails
  on a paid pod. **Every session stages the same ten files it staged before**;
  this fixed where the staging is declared, not what any session receives.
- **The declarations live in `scripts/pod/autoinit_science_inputs.py`**, not in
  `src/`, because `docs/REPO_LAYOUT.md` rule 1 keeps frozen hashes in the scripts
  that own them. Sessions compose them by name, so "the micro-preflight stages
  the calibration mixture" is a line a reader can see. The calibration pin is
  restated from `datasets.E8A_CALIBRATION` and a test pins the two equal — one
  hash, two homes, and nothing had compared them.
- **The staging block is executed, not inspected.** The `FETCHEOF` body is
  extracted from the shell file itself and run against a temporary tree with a
  stub relay: staging, mirroring, digest refusal, fetch failure, the empty
  declaration, and each of the four real session manifests end to end. Four paid
  pods have now died inside lines no $0 path could reach; `REPO` became an inline
  environment assignment rather than the literal `/workspace/aad` specifically so
  this code could be run for free.
- **Every new gate is mutation-verified.** Eight mutations against the shell, the
  declarations and a launcher; four against `validate()`. One gate did **not**
  fail on the first attempt: the mirror check asserted `"for rel in landed" in
  body`, which `for rel in landed[:1]` still contains. It was replaced with an
  assertion on the block's output — `verified 2 digests` — and now fails on both
  the skipped verification and the skipped copy.
- **What was preserved exactly:** Phase-A pricing `$17.8933 / $22.7183 /
  $23.0483` with reserves `147.7683` and `36.2158` min; the four frozen digests,
  unchanged; the fetch retry policy (five attempts, linear backoff); every
  session's staged file set; the frozen-asset verifier passing with no problems.
- **Risks:** the ten declarations are now the only description of what a pod
  stages, so a wrong `dest` is a wrong staging — which is why `validate()`
  refuses absolute, escaping, out-of-tree, empty and duplicated destinations, and
  why the real manifests are executed at $0. The block has not run on hardware;
  it is transformed from the proven one rather than rewritten, and the retry path
  is the only part that was ever load-bearing on a real host.
- **Not done, deliberately:** the micro-preflight still has no session-commit
  gate. Untouched, for the reason recorded above it — closing it is a behaviour
  change and belongs in its own decision.
- **Revisit when:** a session should stage *less* than the shared ten. That is
  now a one-line change to its `relay_inputs` and a real behaviour change, so it
  gets its own decision and its own record.

<!-- logs/budget/decisions.md lines 7569-7635 -->
## 2026-08-18 — Phase-A attempt 8: failed closed at the setup test gate, $0.19

- **Context:** the maintainer gave an explicit GO for attempt 8 after the
  readiness closure at `7ede650`, superseding the device-canary condition that
  had previously gated it. The full chain was executed: grant document,
  pre-authorization base `0b03d366`, issuance as
  `autoinit.phase_a.2026-08-18T1244Z` against the current harness digest
  `24d89b9f…`, authorization-only commit `4563d106` differing from its base in
  exactly one path, bundle upload and round-trip verification, and every
  pre-provider $0 gate.
- **Outcome: no stage ran.** Pod `2maapdxqg566r5`, 11.28 min, **$0.19**, deleted
  by the launcher with provider confirmation. Terminal state `setup_failed` on
  draw 1; the driver never started, so there is no driver terminal marker.
- **What this run PROVED, and it is not nothing.** Setup reached `ROPE_OK` —
  eight markers in — which is the first hardware execution of the relay-staging
  fix:
  - `ASSETS_STAGED`: all **10** declared science inputs fetched from
    `SESSION_RELAY_INPUTS`, every declared digest verified at every destination;
  - `ASSETS_READY`: the pod-side frozen-asset gate passed against the
    preregistered constants;
  - `ROPE_OK`: the staged checkpoint loaded through `AutoConfig.from_pretrained`
    in **both** venvs, each reading stored RoPE base 5,000,000 — direct evidence
    the five companion files staged correctly, since a checkpoint without
    `config.json` cannot be read at all.
  The $0 precheck also covered 10 relay inputs where attempt 7 covered 3.
- **What failed: the blocking CPU test gate**, `2 failed, 1789 passed, 63 skipped`.
  Both failures are tests that **cannot pass in a container**, and both were
  added by this repository's own 2026-08-18 inventory and cleanup work:
  - `test_every_path_named_in_the_repo_layout_exists` — `docs/REPO_LAYOUT.md`
    names the absolute host paths `/home/ecs-user/aad-artifacts/` and
    `/home/ecs-user/aad-scratch/`. The test evaluates `(REPO / ref).exists()`,
    and `pathlib` **discards the base** when the right operand is absolute, so
    the assertion reads the dev box's literal filesystem. Introduced by
    `69b2e74`.
  - `test_no_tombstoned_path_is_still_on_disk` — the tombstone
    `stage3_ladder_uniform_local_cache` names `artifacts/stage3/ladder_uniform`,
    and the pod's setup **stages the recovery pack into exactly that
    directory**. It always has: it is the mirror the recovery-corpus loader
    reads, beside the `ladder_uniform_probe` copy `p2_driver.py` reads.
    Introduced by `dded03e`.
- **The second one is the same defect `dded03e` itself diagnosed.** That commit
  withdrew the `podsim_quarantine_residue` tombstone because a tombstone asserts
  something stopped existing, and the simulator recreates that quarantine by
  design. `artifacts/stage3/ladder_uniform` is a destination the pod's setup
  recreates by design. The precedent for withdrawal is exact; **the decision is
  the maintainer's and is not taken here.**
- **Why no $0 path caught it, which is the transferable lesson.** Every prior
  paid failure was *code no $0 path could execute*. This one is the inverse: a
  $0 path that **does** run on the dev box and asserts **dev-box filesystem
  state**. The pod simulator cannot reproduce either condition — it cannot unmake
  an out-of-tree path, and for the tombstone it produces the **opposite** of the
  pod's state, because it *hides* that gitignored directory and the assertion
  then passes for the wrong reason. A simulator that hides what a pod stages is
  not simulating the pod.
- **Attempt 7 never ran these tests.** It launched 2026-08-17, before both
  commits. Attempt 8 is the first paid session to execute them, which is why a
  defect introduced by zero-cost maintenance surfaced only on a billing pod.
- **Disposition:** failed closed exactly as instructed — evidence recorded, pod
  terminated with provider confirmation, stopped for review. No repair on the
  live pod, no retry, no follow-on. The grant covered one launch and is spent.
- **Open for the reviewer:** whether the layout test should tolerate a path it
  cannot check in a container, or `REPO_LAYOUT.md` should name those two
  differently; whether `stage3_ladder_uniform_local_cache` should be withdrawn;
  whether the pod's blocking gate should run `tests/docs` at all, given that it
  asserts properties of the dev box; and whether a further attempt is warranted.
- **Revisit when:** the reviewer decides. Nothing here authorizes attempt 9.

<!-- logs/budget/decisions.md lines 7636-7705 -->
## 2026-08-18 — The two assertions that killed attempt 8, fixed at $0

- **Context:** Phase-A attempt 8 failed closed at the pod's blocking test gate on
  two tests with invalid environment semantics. The maintainer directed a narrow
  fix: keep the real external storage paths in `docs/REPO_LAYOUT.md`, make the
  layout test host-aware on the existing precedent, withdraw the offending
  tombstone, and add one structural regression that does not depend on which
  directories happen to exist. The `tests/docs` suite stays in the pod gate —
  attempt 8 showed the other 1789 tests are container-clean.
- **Decision 1 — the layout test partitions its references instead of weakening.**
  Repository-relative references must still exist, unchanged. Absolute references
  are a different kind of claim, and `Path(REPO) / "/home/ecs-user/…"` **discards
  the base**, so the old assertion demanded that every execution environment be
  the maintainer's machine. They are now checked the way
  `test_the_registry_covers_the_out_of_tree_store` already checks that store:
  verified where they exist, skipped where they do not. What is **not** skipped
  is that each absolute path is *declared* in the document's own "Storage that is
  not in the tree" section — an invented or typo'd absolute path still fails, so
  the document cannot smuggle a host assumption into another section.
  `REPO_LAYOUT.md` is unchanged: those two paths are real operational facts.
- **Decision 2 — `stage3_ladder_uniform_local_cache` is WITHDRAWN, and the
  deletion stands.** The 3 files were a genuine stale dev-box cache, were
  hash-verified against the relay before removal, and 19.40 MiB was genuinely
  reclaimed. The error is the **class**: `artifacts/stage3/ladder_uniform` is a
  routine session materialization destination — the mirror the recovery-corpus
  loader reads — so it exists again the moment any session runs. A tombstone
  asserts a path stopped existing; this one cannot. Same semantic error and same
  withdrawal as `podsim_quarantine_residue`. The old cache is **not** recreated,
  the deletion is **not** erased, and the per-file sha256 remain the record of
  exactly what was removed.
- **Active-tombstone accounting is now owned, not inferred.** A `totals` block in
  `checkpoint_tombstones.json` carries the counts and bytes, and a test derives
  them from the list so they cannot drift. It also states plainly that the
  physical figure and the active figure legitimately differ and neither corrects
  the other: the cleanup removed **7 units / 3.660 GiB** and
  `storage_measurements.json` measured that on disk; **16 tombstones / 3.6406
  GiB** are now active, because two were withdrawn as a class error.
- **Decision 3 — the regression asks about declarations, not the filesystem.**
  `test_no_active_tombstone_names_a_routine_staging_destination` reads the four
  real `SessionSpec`s and refuses any active tombstone naming a declared `dest`
  or `also_stage_to`, in either containment direction. It touches no path, so it
  gives the same answer on the dev box, under the simulator and on a pod — which
  is the whole point. **The old test could not have caught this at $0**: on the
  dev box the simulator *hides* that gitignored directory, so it passed for the
  wrong reason. A simulator that hides what a pod stages is not simulating the
  pod, and that is the transferable lesson from attempt 8.
- **Mutation-verified, seven mutations.** Layout test: a declared root made absent
  **skips** (the pod case), a missing repo-relative path **fails** (strength
  preserved), an undeclared absolute path elsewhere **fails**. Tombstone gates:
  un-withdrawing the ladder entry **fails** — i.e. the attempt-8 defect is now
  caught at $0 — `totals.active` off by one **fails**, one byte off **fails**,
  and removing the mirror declaration correctly **passes** (the collision is gone).
  Additionally, the pod's exact condition was reproduced on the dev box: with
  `artifacts/stage3/ladder_uniform` present, `test_no_tombstoned_path_is_still_on_disk`
  now **passes**, and the directory was removed again afterwards.
- **Verified:** full suite **1874 passed, 11 skipped, 0 errors** (19:32); focused
  docs/storage/session **395 passed, 5 skipped**; pod simulator **1834 passed, 22
  skipped**, artifact tree restored **exactly** (1598 entries identical);
  frozen-asset verifier passed. Phase-A pricing `$17.8933 / $22.7183 / $23.0483`
  with reserves `147.7683` and `36.2158` min, and every frozen science identity,
  unchanged.
- **Risks:** the layout test now skips rather than fails where a declared storage
  root is absent, so a genuinely broken out-of-tree store on the maintainer host
  would not be caught by *this* test — that is
  `test_the_registry_covers_the_out_of_tree_store`'s job, and it uses the same
  skip. The tombstone regression covers declared staging destinations; a
  directory some *driver* creates without declaring it would still be missed.
- **Revisit when:** a session declares a new staging destination that collides
  with a retired path, or a driver is found creating an undeclared directory.

<!-- logs/budget/decisions.md lines 7706-7780 -->
## 2026-08-18 — Phase-A attempt 9: Stage 0 passed, Stage 1 died on a third unplaced tensor

- **Context:** the maintainer gave GO for attempt 9 after the $0 fix for
  attempt 8's two invalid test assertions, ruling explicitly that Stages 0-5 not
  having run under the exact current harness is the uncertainty Phase A
  exercises rather than a reason for another surrogate. The full chain ran: grant,
  pre-auth base `ab4138a7`, authorization `autoinit.phase_a.2026-08-18T1512Z`,
  authorization-only commit `9f3ff7f5` differing in exactly one path, bundle
  round trip, and every pre-provider $0 gate.
- **The harness digest was IDENTICAL to attempt 8** — `24d89b9f…` — because the
  fix touched only `tests/docs/` and `logs/`, neither in the harness source set.
  Attempt 9 therefore ran the same measured harness with the test gate's two
  invalid assertions removed, which is the cleanest possible test of that fix.
- **The fix held.** Setup reached `SETUP_DONE` in 7.4 min and the blocking
  `tests/docs` suite **passed** on the pod. That question is closed.
- **Stage 0 PASSED and attested**, the fourth time on hardware:
  `evaluation_protocol 250f72ef`, `comparable_identity 70a26e0b`,
  `science_plan 02be33b9`, `generation_source_digest a1b51736`, under torch
  2.11.0+cu128 / transformers 5.13.1 / cuda 12.8 / sdpa. As on attempt 5 the host
  drew driver `580.159.03`, the same as Stage 3, so this run does not by itself
  discriminate comparability v2 from v1.
- **Stage 1 FAILED**, and for the first time the cause came home rather than
  dying with the pod:

  ```
  RuntimeError: Expected all tensors to be on the same device,
                but found at least two devices, cuda:0 and cpu!
      src/aadistill/init/project.py:60   avg += w * (m / m.trace())
  ```

  `project.py:57` allocates `avg = torch.zeros(d_teacher, d_teacher,
  dtype=torch.float64)` with **no `device=`**, so it lands on CPU, while
  `uncentered_moment(state, p)` follows `state` — CPU on the dev box, `cuda:0` on
  a pod.
- **This is the third Stage-1 device-placement defect**, and the pattern is now
  unambiguous:

  | attempt | cost | unplaced tensor |
  | --- | ---: | --- |
  | 6 | $0.3552 | `_validate` probe built on `config.device` |
  | 7 | $0.3955 | `ActivationStatsCollector` accumulators |
  | 9 | $0.3400 | `stream_projection`'s `avg` accumulator |

  `autoinit.stage1_device_contract@v1` was written after 6 and 7 and closed both.
  It did not reach a freshly-allocated accumulator two call levels below the
  operator, in a helper the contract's authors had no reason to visit.
- **Why every $0 gate passes over this line, and will keep doing so.** On a
  CPU-only machine `state` is on CPU, both operands agree, and the arithmetic is
  *correct*. The full suite, the pod simulator and every precheck exercise this
  code and get the right answer. **A CPU rehearsal cannot see this class by
  construction** — it is the exact lesson already recorded as "assert placement,
  not arithmetic", and it has now been paid for three times.
- **NOT FIXED, deliberately.** The instruction was to preserve the evidence and
  stop on failure, and the scope question is genuinely the maintainer's: one line,
  or an audit of every `torch.zeros`/`empty`/`ones` on the Stage-1 path for a
  missing `device=`. Given three defects at three call depths, a one-line fix has
  a poor track record here — but that is a judgement about how much to spend, not
  a judgement I should make while a grant is spent and no new one exists.
- **Also open:** whether the device contract should assert placement rather than
  arithmetic, and whether a $0 GPU-free placement check is possible at all — a
  meta-device or fake-tensor pass over the Stage-1 path would catch this class
  without a GPU, and would be the first thing in this project that could.
- **What is now demonstrated to work end to end on hardware:** setup, the
  manifest-driven relay staging, the pod-side frozen-asset gate, the blocking
  test gate, Stage 0 and its three frozen identities, the artifact manifest
  (rc=0, 10 files, streams quiescent), the teardown gate, provider-confirmed
  teardown, and traceback recovery.
- **Disposition:** failed closed. Evidence preserved in
  `logs/autoinit_phase_a_attempt9/`, pod terminated with provider confirmation,
  stopped for review. Nothing trained; no checkpoint, probe or search leaf was
  produced; the permanent controls are inputs here and were untouched. The grant
  is spent and **no attempt 10 is authorized**.
- **Revisit when:** the maintainer decides the fix scope. Cumulative spend
  $194.5830 of $219.00.

<!-- logs/budget/decisions.md lines 7781-7865 -->
## 2026-08-19 — The bounded Stage-1 device-allocation audit

- **Context:** attempt 9 died at $0.34 on `project.py`'s `avg`, and the reviewer
  identified a **second, latent defect in the same helper before any code was
  written**: once `avg` follows the statistics, `proj` becomes device-side and
  the orthonormality diagnostic's `torch.eye` is the next host tensor to meet
  it. Fixing only `avg` would have moved the same `RuntimeError` eleven lines
  down and cost the next session. Scope: one bounded audit of the execution
  closure reachable from the frozen Stage-1 operators — not another readiness
  project.
- **The closure, and every fresh tensor factory in it.** Fifteen sites across
  `autoinit/operators/`, `autoinit/search.py` and the reachable `init/` helpers
  (`project`, `sandwich`, `collect`, `contribution` via `depth`). Each is
  classified, and the classification is the deliverable:

  | site | class | verdict |
  | --- | --- | --- |
  | `project.py:57` `avg` | device-coupled | **FIXED** — follows `state["residual_sqsum"].device` |
  | `project.py:72` `eye` | device-coupled | **FIXED** — follows `proj.device` |
  | `sandwich.py:137` `_head_rows` | device-coupled | **FIXED** — gained `device`, call site passes the parent weight's |
  | `_common.py:119` `head_rows` | device-coupled | already correct; callers pass the weight's device |
  | `search.py:324` probe `ids` | device-coupled | already correct and documented |
  | `collect.py:64-70` accumulators | device-coupled | already correct, explicit `device=dev` |
  | `width.py:124,126` `ones_like` | device-coupled | correct **by construction** — `*_like` inherits |
  | `attention.py:112` `scores` | host-only | correct, and already documented as deliberate |
  | `sandwich.py:123` `scores` | host-only | correct — `.item()` in, Python ranking out |
  | `collect.py:128` `residual_count` | host cache | correct by design; consumers take `int(...)` |

  `contribution.distortion` allocates nothing and is host on **both** sides:
  `depth.py` `.cpu()`s the logits and the targets deliberately, to keep a 152k
  vocabulary softmax off the device holding the teacher.
- **Two host-only sites were deliberately NOT moved.** Both build a per-head
  score vector out of Python floats and rank it in Python; neither ever indexes
  or multiplies a parameter. Moving them would be the mirror-image error, and a
  test now pins `select_q_heads`' vector as host so a later "consistency" pass
  cannot quietly move it.
- **Decision — extend `autoinit.stage1_device_contract@v1` rather than replace
  it.** A fifth category: a fresh factory on this path is either device-coupled
  and must name a device derived from what it meets, or intentionally host-only
  and must not be mechanically moved. The ID is unchanged, as directed, and the
  category is dated in the source so a record citing v1 can be placed. Category
  3 already stated the underlying rule — **nothing checked it**, which is the
  whole finding.
- **Why the existing instrument could not have caught this.** `HostCacheTensor`
  labels the persistent cache and fires when an unmoved cache tensor meets a
  model-side one. After `stats_to` the working copy is a plain tensor, so a
  *freshly allocated* host tensor mixed into the same arithmetic is plain too and
  there is nothing to bite on. The two instruments are duals and neither sees the
  other's class.
- **Placement is asserted, not arithmetic.** `tests/support/factory_placement.py`
  (~40 lines, a sibling of `device_split.py`, no dispatch of its own) records
  each factory call and whether it named a device. On one device the fixed and
  broken versions produce identical numbers; they are trivially distinguishable
  by what the factory was *told*. Where a device value had to be compared,
  `meta` is used rather than `cpu` — a real second device present on every
  machine.
- **Mutation-verified, five mutations, and one gate failed first time.**
  Removing the device from `avg`, from the `eye`, or from the `_head_rows` call
  site each fails; mechanically moving a host-only score vector fails. The fifth
  — `_head_rows` ignoring the device it is handed — **passed**, because
  `assert rows.device == cpu` is true on a CPU box either way. That is the same
  one-device blind spot in miniature, inside the very test written to close it.
  Rewritten against `meta`, it now fails.
- **The harness digest is UNCHANGED at `24d89b9f…`, 16 files, not expanded.**
  None of the three edited implementation files is in it, by design: the
  Attempt-10 authorization will bind the new clean pre-auth commit, and the
  session-commit lineage is what carries the fix. Expanding the digest to cover
  implementation would be a different decision with a different blast radius.
- **Verified:** full suite **1881 passed, 11 skipped, 0 errors** (19:48);
  `tests/init/` + `tests/autoinit/` **335 passed**; pod simulator **1841 passed,
  22 skipped** with the artifact tree restored **exactly** (1609 entries);
  frozen-asset verifier passed. Phase-A pricing `$17.8933 / $22.7183 / $23.0483`
  and reserves `147.7683` / `36.2158` min unchanged; science `02be33b9`, session
  `9377a2dc`, Stage-3 `250f72ef`, interval and floor unchanged. The Stage-1
  mathematics, operator ids and declared semantics are untouched — only where
  three tensors are allocated.
- **Risks:** the audit covers the closure reachable from the frozen operators. A
  future operator, or a helper reached only under a config this audit did not
  exercise, is not covered by construction; the placement instrument is per-call
  and only sees code a test actually runs. Stages 2-5 remain unexercised on
  hardware.
- **Revisit when:** a new Stage-1 operator or helper is added, or a fourth
  device defect appears — which would mean per-call interception is not enough
  and a static sweep is warranted.

<!-- logs/budget/decisions.md lines 7866-7953 -->
## 2026-08-19 — Attempt 10 stopped: a runtime cost nothing priced or bounded

- **Context:** attempt 10 passed setup and Stage 0, entered Stage 1, and 10 h
  47 m later had written no new search state, completed no probe, and left the
  paid L40S at 0-1 % utilisation while 192 driver threads saturated a 13-vCPU
  cgroup. The maintainer ordered a stop rather than spending the remaining
  authorization to confirm it.
- **Stopped through the supported path, not by killing the pod.** The launcher's
  poll loop breaks on `DRIVER_*` when the driver is no longer alive and then runs
  its ordinary `collect_and_teardown`. So the driver was stopped (SIGTERM, exit
  143) and the launcher did the rest by itself: manifest `rc=0`, 9 files across 5
  classes, streams quiescent, teardown gate allowed, pod deleted, provider
  confirmed gone. Nothing was repaired on the pod and no profiling machinery was
  installed. $11.43 of a $23.05 ceiling.
- **The three Stage-1 device fixes held.** The composite expansion completed and
  wrote a state, which means `stream_projection` ran on CUDA — `avg`, the
  orthonormality `eye` and `_head_rows` all placed correctly. The bounded audit
  did what it was for, and attempt 9's defect did not recur.
- **The operator was identified by deterministic order, not inferred from the
  symptom.** `registered_implementations()` is `attention.weight_proxy_v0`,
  `composite.stage1_sandwich_v0`, `depth.causal_kl_greedy_v1`, … and the two
  written states are exactly the first two. The third was in flight. This
  confirmed the reviewer's hypothesis, offered before any diagnosis was run, that
  the causal-depth expansion was the consumer — and it was the right hypothesis
  to check first: my own initial guess, that `model_device(parent)` had resolved
  to CPU, was wrong. The forward runs on CUDA; it is the *scoring* that is on the
  host, by explicit design.
- **The cost, in the operator's own numbers.** `greedy_removal(36, 8)` is 260
  evaluations — `expected_evaluations`' docstring says so — and `score()` loops
  all 67 calibration items, so **17,420 forward+distortion pairs**. Each copies
  the logits device→host (`_forward_logits` returns `.cpu()`, `targets` are
  `.cpu()`) and runs a full 151,936-vocabulary softmax/KL on the CPU:

  ```
  one logits tensor, all 59,763 positions   33.8 GiB float32
  CPU traffic per evaluation                ~0.33 TiB
  CPU traffic over the expansion            ~86 TiB
  device -> host copies                     ~8.6 TiB
  ```

  The transfer is deliberate and documented — `distortion`'s docstring calls a
  full-sequence float32 softmax of both models "a needless memory spike on the
  one device that also has to hold the teacher". **The transfer was reasoned
  about; the CPU cost of the reduction was not.**
- **A second, independent multiplier.** This run's setup log reads `128 vCPUs
  visible, cgroup budget 13; cpu set 0-12`. `autoinit_preflight_setup.sh`
  computes that budget correctly and applies `OMP_NUM_THREADS` + `taskset` — **to
  the test suite only**. The driver, started by `start_job.py`, inherits neither,
  so torch sized its pools from the 128 it could see: 192 threads on 13 granted
  CPUs, ~65 min accumulated CPU each. Bandwidth alone predicts ~3 h for 86 TiB at
  10 GB/s; the observed >10.78 h without completion is consistent with that
  degraded by ~15x oversubscription, but **the two were not separated
  experimentally and this record does not claim they were.**
- **Measured versus priced.** `--search-minutes 180.0` priced the *whole* beam
  search at 3.0 h. One expansion ran 10.78 h and did not finish: **≥3.6x the
  entire search budget, as a lower bound.**
- **Nothing enforced it.** `search_minutes` is consumed only by
  `self.afford(...)` at `autoinit_phase_a_driver.py:433`, an affordability check
  *before* the search starts. `search.py` records `elapsed` and `wall_seconds`
  but never compares them to a deadline, and `_expand_one` has no clock at all. A
  single expensive expansion runs unbounded; the only backstop was the watchdog
  at the full ceiling. Had the maintainer not intervened, the session would have
  reached $23.05 and produced nothing.
- **Progress was unobservable, which is its own finding.** `greedy_removal`
  accumulates rounds in memory and the state is journalled only on completion, so
  between 18:15 and the stop the run emitted no external signal. How far through
  the 260 evaluations it reached is unknown and is not guessed at anywhere in
  this record.
- **Recorded as incomplete / operator runtime-cost failure.** Not a scientific
  result, not a Stage-1 selection result, no probe. The two states' weights were
  not in the failed-artifact spec and are gone with the pod; their specs and
  hashes survive in `search_states.jsonl`. They must not be resumed against a
  changed numerical path without demonstrated compatibility — and the loss of the
  weights makes doing so accidentally impossible.
- **Explicitly NOT decided here, and not to be fixed by reflex:** moving the
  distortion reduction to the device is **not** a matter of deleting the `.cpu()`
  calls. The causal-depth scoring and removal rule is frozen science; a backend
  change must preserve the objective's numerics and produce identical removal
  decisions, or it is a different operator wearing the same id.
- **Budget.** Cumulative $194.5830 → **$206.0130** of $219.00, leaving
  **$12.9870** — not enough for another full attempt at the $23.0484 ceiling.
  Stopping early preserved ~$11.6 of the ceiling this attempt was authorized to
  spend. A retry is a separate budget/cap decision after the runtime fix is
  reviewed.
- **Revisit when:** the reviewer rules on the reduction's device, the driver's
  thread budget, `search_minutes` as a real deadline, the cost model, and the
  budget.

<!-- logs/budget/decisions.md lines 8491-8566 -->
## 2026-08-20 — The Stage-1 runtime deadline is derived from the price, not restated

**Context.** The causal-depth runtime repair gave `BeamSearch` a real wall-clock
`Deadline`, built from `search_minutes=180.0`. The priced Stage-1 envelope,
however, is not 180 minutes: it is the base allowance **plus** two soft-stop
reserves, both consumed inside stage 1 by construction.

```
base search allowance                      180.0000 min
+ beam-6 pricing correction                 36.2158
+ reference-cache fallback reserve         147.7683
= what stage 1 is actually paid for        363.9841 min
```

The runtime deadline would therefore have killed a scientifically valid search at
180 minutes with 183.98 minutes of *already-purchased* Stage-1 time unspent — and
the kill would have read as a failed search rather than as a deadline disagreeing
with its own price. The reference-cache fallback is precisely the case: it is
numerically identical to the cached path at ~2.10× the forward work, so the run
that most needs the reserve is the one the old deadline would have truncated.

**Decision: derive the deadline from the pricing owner; do not restate it.**

`stage1_deadline_minutes(plan)` in `autoinit_phase_a_launch.py` reads the
`BudgetPlan` — the same object that produces the dollar thresholds — takes the
`stage1_beam_search` phase out of `breakdown` and adds every `soft_stop_reserve`.
The launcher passes the result as a new `--search-deadline-minutes`, and the
driver bounds the search with it.

* **`SEARCH_MINUTES` stays 180.0 and is not redefined.** Stage 1 is still
  *priced* at the base allowance; only the runtime bound consumes the reserves.
* **`afford()` still checks the base**, deliberately. Widening it to the full
  envelope would refuse to start a search expected to cost 180 minutes.
* **No duplicated constant.** A reserve added to the pricing extends the deadline
  with no edit anywhere, and the driver's `--search-minutes default=180.0` — a
  second copy of a pricing constant in a file that does not own it — is gone;
  both flags are now `required=True`.

**The pricing is unchanged, exactly:** `$17.8933` expected, `$22.7183` soft,
`$23.0483` hard, `$23.0484` ceiling. So is every frozen identity — session plan
`9377a2dc`, science plan `02be33b9` — and a test now moves both reserves and the
base allowance and asserts the session plan hash does not follow. `SearchConfig`
still has no `deadline` field: a wall-clock budget is operational, and putting it
in the identity would make every re-pricing a different search.

**Mutation-verified, seven ways.** Restoring the defect (deadline = base) fails 7
tests; dropping either reserve from the derivation fails 4; hard-coding
`363.9841` as a new constant fails 6; sending the base as the deadline, bounding
the search by the base, and reintroducing `default=180.0` each fail 1.

**One test was recording and never asserting.** The stage-1/5 rehearsal has
captured `search_minutes` at the `run_phase_a_search` boundary since the driver
grew a wall-clock budget — its docstring says the stub exists to catch exactly
this — but nothing ever checked the captured value, so it could have been
anything. It now asserts the *deadline* is forwarded and the base is not, and the
two fixture values differ so it cannot pass by accident.

**Risks.** Stage 1 may now legitimately occupy 6.07 h. That is bounded: the
session hard-terminate is 1396.87 min, so the session-level bound still dominates
by a wide margin, and `afford()` continues to govern whether later stages start.
The derivation sums *all* soft-stop reserves, which is correct only while every
reserve is a Stage-1 risk — both current ones are, and a test pins the set so a
future non-Stage-1 reserve must be classified rather than silently inflating the
search deadline.

**Not done, deliberately:** the causal-depth operator is **not** repriced upward.
Attempt 3 measured 12.07 eval/min against the 12.0 anchor, so the existing cost
model is *measured-confirmed*, not replaced. Beam width, search space and frozen
science are untouched.

**Verification**, CPU only: canonical full suite **1972 passed / 11 skipped**;
`test_phase_a_stages1_5_execute.py` **17 passed** (a real stage 0→5 orchestration,
15 min); pod simulator **1931 passed / 22 skipped** with the artifact tree
restored exactly (1167 entries, identical listing hash, hide directory empty);
frozen-asset verifier passed and was not weakened or rescoped.

<!-- logs/budget/decisions.md lines 8567-8666 -->
## 2026-08-20 — Phase-A attempt 11: the search completed, and Stage 2 refused a one-token tokenizer

**Context.** Attempt 11 launched under the $231.00 cap raise, against reviewed
implementation `16e382f`. It cost **$3.2101** in 194.5 min and reached Stage 2.

**Stage 0 and Stage 1 PASSED.** This is the first time the AutoInit beam search
has run to completion: 43 states over 4 levels, 7 complete leaves, 18 pruned,
five leaves selected at 596,049,920 parameters each, in 180.3 min.

**The scientific finding: operator ordering carries signal.** Each selected leaf
is a distinct four-operator composition, and the existing single-shot recipe
`COMPOSITE_STAGE1(calib.domain_balanced@v1)` lands on **Pareto front 4 and is not
selected** — four search-discovered orderings dominate it on equal-domain mean
KL, worst-domain KL and critical-token KL. That is exactly the question Phase A
was built to ask, and it now has a first answer. The canonical control was
injected and verified against its frozen hash.

**The leaf weights did not come home**, by design: `finalists_to_fetch` pulls
finalists after Stage-5 selection, which never ran. The record survives — the
search result, the reduced state journal, and the 25 MB full journal out of tree
— but the five checkpoints died with the pod and cost ~180 min of search to
regenerate. Worth revisiting: a search that completes but whose consumer stage
fails currently discards everything the search produced.

**The reference cache fell back all four times, and that is not a defect.**

```
16.9 GiB does not fit in 66% of 20.3 GiB free   ->  recompute per candidate
```

Measurement Attempt 3 saw **36.42 GiB** free standalone; inside the search only
**20.3 GiB** is free, because the beam holds the parent teacher and candidate
state. Four causal-depth invocations ran, each a full 260 evaluations, at
6.96 / 9.63 / 7.72 / 10.79 eval/min against the standalone 12.07 — 122.1 min,
**68% of the whole search**.

The measurement was not wrong; it measured a different memory regime. The honest
conclusion is that **the cached path may not be reachable inside the search at
this teacher size at all**, and the fallback is the operating point rather than
the contingency. That does not change the frozen science — the numbers are
identical by construction — but it does mean any future pricing should treat the
fallback as the expected path, not the risk.

**The deadline fix was load-bearing by 17 seconds.** Stage 1 took 180.283 min
against the 180.0000 base bound the search would have been killed at before
`16e382f`. The alignment's own justification predicted the reference-cache
fallback as the case that would need the reserve; the fallback engaged on the
very next run, four times out of four, and the search finished 0.283 min past the
old bound. Had that $0 change not been made, this run would have produced no
result and the finding above would still be unknown.

**Stage 2 failed closed, and the guard was right.**

```
train_stage3.py:173  ValueError: teacher and student tokenizers differ
```

Diagnosed and **reproduced at $0**:

1. `Qwen3Adapter.save()` calls `model.save_pretrained(path)`, which writes
   weights, `config.json` and `generation_config.json` and **no tokenizer
   files**. This is correct for the search, which consumes pre-tokenized
   calibration items and never needs a tokenizer.
2. Stage 2 points a probe's `student_path` at that leaf directory.
3. `AutoTokenizer.from_pretrained(leaf_dir)` **does not raise**. On a directory
   holding only `config.json` it returns a tokenizer with a **one-token
   vocabulary**, hash `42d8c56b2d86cf7b…` against the teacher's
   `7781771acc3798ee…`.

The equality guard caught it. Without that guard the probe would have trained
against a one-token vocabulary and produced numbers that looked like results.

The canonical init's own tokenizer is **not** implicated: it hashes identically
to the teacher's, 151,669 tokens, zero token or id differences. What is missing
is any step that carries those files into a *searched* leaf.

**This is the `control_sb` class of 2026-08-16 in a new place.** Every leaf passed
`materialize → reload → hash → validate` and reached `MEASURED`; every identity
gate the search owns was green. None of them asks whether a downstream trainer
can load a tokenizer, because the gates check what the **producer** needs. The
generalizable rule is the one already written down and now paid for twice: when a
checkpoint crosses a stage boundary, the gate belongs to the **consumer's**
requirements, not the producer's.

**Decision: none taken here.** The failure is recorded and the run stopped for
review, per the grant. Two questions are owed to the maintainer:

1. where the tokenizer contract belongs — the producer (`save()` copies the
   files), the consumer (`train_stage3` refuses a directory with no tokenizer
   files rather than accepting a 1-token fallback), or both. A silent 1-token
   vocabulary from `AutoTokenizer` is a trap independent of this project and
   arguably deserves refusing at the consumer whatever the producer does;
2. budget. $21.3158 remains against a $23.0484 per-launch ceiling — **$1.7326
   short** of another full attempt. The cap raise funded one attempt, it has run,
   and the approval says it "does not authorize any subsequent attempt".

**Disposition.** Consumed; Stage 1 passed, Stage 2 fail-closed stop. Cumulative
**$209.6842** of $231.00. No Attempt 12 is prepared, granted, funded or implied.
Evidence: [`autoinit_phase_a_attempt11/`](../runs/attempt11/).

<!-- logs/budget/decisions.md lines 8667-8812 -->
## 2026-08-20 — The tokenizer contract belongs to the consumer, and Stage 1 now outlives Stage 2

**Context.** Phase-A attempt 11 passed Stage 0 and Stage 1 — the first completed
AutoInit beam search — and lost the probe at Stage 2 to
`teacher and student tokenizers differ`, then lost the five selected leaf
checkpoints with the pod. Two separate defects with one shape: a producer's
output crossing a stage boundary into a consumer whose requirements nobody
checked.

### 1. The tokenizer source is declared, not inferred

**The producer is not changed, deliberately.** A searched leaf is a *model*
artifact. `Qwen3Adapter.save()` writes weights and config and no tokenizer files,
which is correct: the search consumes pre-tokenized calibration items and never
needs a tokenizer. And `CheckpointIdentity.artifact_digest` folds in
`tokenizer_sha256` **when one is present**, so copying tokenizer files into an
already-measured leaf would change the identity the Stage-1 metrics are attached
to. Making `AutoTokenizer.from_pretrained(student_path)` succeed would have
falsified the search record to fix a training bug.

The contract moved to the consumer instead.
`aadistill.models.tokenizer_contract.resolve_training_tokenizer`:

* **requires** an explicit `tokenizer_source`, separate from `student_path`;
* loads it through the real loader;
* **verifies the loaded identity** against a pinned hash — a source that loads is
  not thereby the right source;
* cross-checks any tokenizer the student checkpoint itself carries, and refuses
  when the two disagree;
* refuses **before** training and before data construction.

**Presence is decided by looking for files, never by calling the loader.** That
is the whole point: attempt 11 established that
`AutoTokenizer.from_pretrained()` on a directory holding only `config.json`
**does not raise** — it returns a tokenizer with a **one-token vocabulary**, hash
`42d8c56b2d86cf7b…` against the teacher's `7781771acc3798ee…`. A `try/except`
around the loader would reproduce the bug in the code meant to prevent it.

**Only the Phase-A frozen recipe declares the contract, and that is a
correction.** The first attempt added `tokenizer_source` and `tokenizer_sha256`
to all 54 recovery configs. The full suite refused it: `test_e3_configs`,
`test_e4_configs` and `test_e8b_kd_chunk_regime` pin those configs' **file
hashes**, because reproducing a recorded result means reproducing the config that
produced it (P4). Editing 53 historical configs to fix a Phase-A bug would have
broken the tie between every E3/E4/E8b result and its own recipe. The edit was
reverted; the pins did their job.

A historical config re-run today therefore refuses with the contract's message —
strictly better than the previous behaviour of silently training against a
one-token vocabulary — and adding the two fields becomes a deliberate one-line
act by whoever re-runs it rather than a silent rewrite of the record.

**The recovery protocol fingerprint is unchanged at `ab0d8cfd…`**, measured
before and after: `phase_a_protocol` reads named fields rather than hashing the
config file, so adding keys to the recipe cannot move it.

**The toy rehearsal had been training on a one-token tokenizer.**
`test_observed_protocol_rehearsal` writes its student with `save_pretrained` — no
tokenizer files, exactly like a searched leaf — and sets `teacher: None`, which
disabled the teacher/student equality check that was the only guard. So the trap
was live inside the test suite as well, harmlessly, and unnoticed. It now
declares its source, with the hash computed rather than transcribed.

### 2. A successful Stage 1 must survive a failing Stage 2

Attempt 11 spent **180.3 minutes** producing five valid, measured, selected
leaves and kept none of them, because persistence happens after Stage-5 selection
and Stage 2 failed six seconds after Stage 1 passed.

The fix is not a new transfer path. Collection *already runs on the failure path*
— attempt 11's manifest came home with `rc=0`, thirteen files. The leaves simply
were not in it. So `aadistill.autoinit.leaf_durability.persist_selected_leaves`
writes the five selected leaves into the audit tree at the Stage-1/2 boundary,
which makes them a **collected artifact** rather than a Stage-5 fetch product.

Each copy's identity is recomputed **after** transfer and required to equal the
digest the search recorded — a copy that silently truncated passes every check
made only at the source. A persisted copy that acquired tokenizer files is
refused, because that would move the digest. A failure fails **Stage 1** closed,
so Stage 2 cannot start on an unpreserved selection. Only the five selected
leaves are preserved; the other 38 states are recorded and intentionally not.

**And the space is checked before the first byte moves**, because a persistence
step that runs out halfway has already destroyed what it was protecting.

### The blocking measurement

```
five selected leaves      5.55 GiB   (5 × 1.110, from the search's own record)
relay                    ~1.03 GiB free   (92.10 GiB LFS of an inferred 93.13)
dev box                   3.4 GiB free    (185 of 197 GiB used, 99%)
```

**No configured destination currently has room.** The boundary therefore refuses,
which is correct behaviour and also a blocker: Attempt 12 cannot preserve its
result until storage is freed, the relay quota raised, or a destination chosen.
That is a maintainer decision (P12) and was not taken here.

### Pricing: recorded, not repriced

The in-situ reference cache fell back **4/4** because the search leaves only
~20.3 GiB free against the 36.42 GiB a standalone measurement saw. Recorded in
the reserve's own provenance comment. **Not repriced**: Stage 1's complete wall
time was 180.283 min, essentially reproducing the 180.0 base allowance, so the
reserves keep their dollar semantics as contingency. `$17.8933 / $22.7183 /
$23.0483`, ceiling `$23.0484`, Stage-1 deadline `363.9841 min`, frozen beam,
search, operator and calibration science all unchanged.

### Two defects this closure introduced, caught by running it for real

**The durability destination polluted the repository.** `SELECTED_LEAF_DIR` was a
module constant computed from `REPO`, so it ignored the rehearsal's
`mod.AUDIT = tmp_path` redirection and wrote **seven real leaf directories,
193 MB**, into the repository's own artifact tree — on a box that was already out
of disk. It is now `selected_leaf_dir()`, derived from `AUDIT` at call time, and
a test asserts the returned expression starts with `AUDIT /` and never mentions
`REPO`. Restoring the constant fails it. **A test that redirects an output root
must redirect everything written under it**, and a constant computed at import
time cannot be redirected at all.

**The dev box ran out of disk mid-suite**, which produced `3 failed, 14 errors`
that were not code failures at all — `No space left on device`, with even tool
output unable to write. Recovered 5 GB by removing `/tmp/pytest-of-ecs-user`,
pytest's own scratch accumulated across ~10 full-suite runs. No project artifact
was touched. This also sharpens the storage finding above: the box does not
merely lack room for the five leaves at 5.55 GiB, it cannot hold them *and* run
its own suite, which needs roughly 5 GB of scratch to complete.

### Verification

Mutation-verified. Ten mutations of the tokenizer contract and seven of the
durability boundary fail correctly, including both original defects. **Four
mutations initially passed and exposed real holes**, each now closed:

* the trainer's **call site** was untested — rewiring it to pass `student_path`
  passed every test of the contract function;
* the tokenizer guard in the durability boundary was never *exercised*, because
  the source had no tokenizer to begin with;
* a durability failure that only warned still passed a loose source-text check;
* `carries_tokenizer_files` was checked against a docstring that names the very
  symbol being forbidden.

Full suite, real Stage-0→5 orchestration (17 passed, 15:18 — the durability
boundary executes there, since Stage 1 reports success only after it), frozen
verifier and pod simulator all run on the final tree.

<!-- logs/budget/decisions.md lines 8813-8892 -->
## 2026-08-21 — Staging is not durability: the selected leaves now leave the pod

**Context.** The 2026-08-20 closure copied the five Stage-1 selected leaves to
`artifacts/audit/autoinit_phase_a/selected_leaves` on the pod and re-verified
their digests there, and I described that as closing the attempt-11 loss. **It
did not.** The maintainer found the gap:

* neither `phase_a_artifacts.json` nor `phase_a_artifacts_failed.json` names
  `selected_leaves`, so the archive never carried them;
* `selected_leaf_durability.json` was not a fetched report;
* `fetch_finalists` returns immediately when `stage2_passed` is false.

A Stage-2 failure could therefore still delete all five leaves with the pod —
**the exact class the closure existed to prevent, with every other check green.**
Pod-side staging is a copy that dies with the pod.

**What actually closes it.**

| | |
| --- | --- |
| `selected_leaf_durability.json` | an explicitly fetched report, ordered before the products that read it |
| the Stage-1 leaf fetch | a **separate** fetch, run whenever Stage 1 staged leaves, **not gated on Stage 2** |
| destination | `<ckpt_store>/phase_a/<state_id>` — the existing `/home/ecs-user/aad-artifacts/autoinit` store, by the same `scp -r` product path `fetch_finalists` already uses |
| **not** the tarball | the collector retains the downloaded archive *and* its extracted copy during verification, so five incompressible 1.11 GiB safetensors would roughly double the temporary local footprint on a box already short of disk |
| verification | `verify_transferred_leaf` re-identifies **on the dev box** from the bytes that arrived |
| teardown | `required_products_secured`, a new `GATE_ORDER` check |

**Why a new gate check rather than reusing `checkpoint_hashes_matched`.** That
check is `all(f["rc"] == 0 for f in fetched)`, which is `all([])` — **vacuously
true when the fetch returned nothing at all**. It would have passed attempt 11
exactly as it did. The new check asks the other question: were the products this
session *owes* off-pod actually secured? An unreported check counts as False, so
it fails closed by construction, and `ArtifactPolicy.products_secured` defaults
to an explicit "this session owes no off-pod products" rather than a skip.

**Why `arch_signature` comes from the record.** No file in a checkpoint carries
it — it is the adapter's `ArchSpec` hash, which lives where the search ran.
Everything else is recomputed from local bytes: shard hashes, config hash, index,
tokenizer digest. A transfer that truncated a shard or mangled a config is caught
on the destination rather than assumed away.

**The $0 capacity gate, and why the pod-side one was not enough.**
`free_bytes_at()` inside `persist_selected_leaves` runs on the **pod** and proves
only that the pod can stage them. `ckpt_store_capacity_gate` is a pre-provider
precheck against the actual dev-box destination, and it **refuses today**:
8.30 GiB free against 5.55 GiB of leaves plus 6 GiB of working room. That margin
is not arbitrary — the box ran out of disk mid-suite on 2026-08-20 and produced
fourteen errors that were not code failures, and the suite alone needs roughly
5 GB of scratch.

**Storage cannot be provisioned from here.** `nvme0n1` is 200 GB and
`nvme0n1p3` already spans 199.8 GB: **there is no unallocated space to grow
into**. Adding ~20–30 GiB means expanding the cloud volume first — a paid
infrastructure change — then `growpart` and `resize2fs`. Measured usage:
`aad-artifacts` 83 GB (canonical, holds the retained optimizer states), `~/.cache`
25 GB of which the HF hub is 14 GB and re-downloadable, `AlphaAvatar` 15 GB,
`AlphaAvatar-distill` 8.4 GB. Nothing was deleted but pytest's own scratch.

**Mutation-verified, eight ways**, including the original defect: re-gating the
fetch on Stage 2, dropping the report, dropping the secured callable, counting an
unverified leaf as secured, dropping the capacity gate, zeroing its margin,
removing the check from `GATE_ORDER`, and — the one that initially **passed** —
the runner silently ceasing to report it. That hole is closed by asserting
`GATE_ORDER ⊆ the keys the runner reports`, which covers the next check as well
as this one.

**Unchanged, deliberately:** tokenizer semantics, search science, retention
selection, Phase-A pricing, and the five-leaf count.

**Budget.** The cumulative project cap is **$234.00**, approved 2026-08-21 as a
project ceiling only. $209.6842 spent leaves **$24.3158** — one full-ceiling
attempt with $1.2674 of margin, and nothing after it. The per-launch ceiling
remains $23.0484; Attempt 12 still requires its own one-use grant and
authorization, and $234.00 does not authorize an Attempt 13.

**Lesson, recorded because I got it wrong once.** "Verified" answers *where*, not
just *whether*. A digest checked on the machine that is about to be destroyed
proves the copy was made, not that it survives. The verification has to run on
the destination, after the transfer, or it is measuring the wrong thing.

<!-- logs/budget/decisions.md lines 8893-8979 -->
## 2026-08-21 — The headroom came from derived caches; no checkpoint was deletable

**Context.** Phase-A Attempt 12 is gated on local storage: the five selected
leaves are 5.55 GiB, the suite needs ~5 GB of scratch, and the box was at 96%
with 7.6 GiB free. The maintainer authorised a bounded cleanup of *checkpoints no
longer used by any living experiment*.

**Finding: the checkpoint inventory has nothing safely deletable.** All ten
registry units marked `review` — 23.09 GiB — fail the approved criteria, and they
fail on the same field:

| unit | GiB | why it stays |
| --- | ---: | --- |
| 2 × `e2p1/*/step_001023/trainer_state.pt` | 6.56 | optimizer states: unique, local-only, paid GPU to regenerate — protected by explicit instruction |
| 7 × `e2p1/*/step_*/model` | 15.62 | `canonical_location: local only (no second copy)`, `relay_verified: false` — sole surviving copies of unique paid-run state |
| `aad-artifacts/e5` | 0.90 | `protected: true`, `never_delete_clause: unclassified`, `status: unreviewed` — **ambiguous, retained and reported** |

Sixteen tombstones had already retired 3.64 GiB in an earlier pass, so the easy
checkpoint wins were taken long ago. Reporting the shortfall was the instructed
response, and it is the correct one: every remaining candidate would have traded
reproducibility for disk.

**The headroom came from derived caches instead**, which satisfy the same
criteria the checkpoints fail — canonical copy elsewhere, deterministic
reconstruction, no paid GPU, no scientific content of this project's own:

| | GiB | reconstruction |
| --- | ---: | --- |
| `~/.cache/uv` | 7.4181 | PyPI, via `uv sync` from the committed lockfile |
| 3 × Qwen3-4B-Thinking weight blobs | 7.4924 | the Hub, revision `768f209d9ea81521153ed38c47d515654e938aea` |
| **total** | **14.9107** | |

Free space **7.61 → 22.25 GiB**, 96% → 84.5% used, clearing the ~20 GiB target
**without deleting a single checkpoint**.

**Two pieces of evidence make this safe rather than hopeful.**

*The venv is not hardlinked to the uv cache.* Both live on the same device, so
hardlinks were possible — and of **26,363** venv regular files, **zero** have
`st_nlink > 1` and zero share an inode with the cache. Without that check,
removing the cache could have freed nothing (linked bytes stay referenced) or
broken the environment.

*The evicted blobs' hashes are measured, not transcribed.* Each blob's sha256 was
recomputed from its bytes **before** eviction and equals its cache filename. Only
one revision is cached, so no unrelated revision was at risk, and only the three
`model-0000N-of-00003.safetensors` blobs were removed — `tokenizer.json`,
`vocab.json`, `merges.txt`, both configs and the shard index all stay. Verified
afterwards under `HF_HUB_OFFLINE=1`: the teacher tokenizer still loads, 151,669
tokens, hashing to `7781771acc3798ee…`, the frozen recovery-protocol identity.

**Recorded as cleanup events, not tombstones.** A tombstone means a path is
permanently retired; both caches are recreated by routine commands, so filing
them as active tombstones would reproduce the tombstone-semantics defect this
project has already fixed twice — an active tombstone naming a path a living
session legitimately writes. `logs/maintenance/derived_cache_cleanup.json` carries the paths,
bytes, verified blob hashes, reconstruction source and revision, and the
resulting free space. The tombstone file is untouched: still 16 active, 3.6406
GiB, and no cache path appears in it.

**The storage inventory could not see any of this, and now can.** Its four areas
measure what the project *occupies*; none measured what the box has *left*, so a
14.91 GiB reclamation outside every area moved no figure and the reading looked
as though nothing had happened. Free space is also the quantity Phase A's new
pre-provider capacity gate decides on — an inventory that cannot report it cannot
answer the question being asked of it. A `filesystem` block was added: additive,
with the four area definitions untouched, so the "same definitions or the
difference means nothing" rule still holds.

**Not touched:** the sibling AlphaAvatar project's Hub caches (MinerU2.5, livekit
turn-detector, docling, plugins-persona, ~3.8 GB) — another project's working
set, and deleting it would break that project to solve this one's problem.

**Adding a gate check has a blast radius.** `required_products_secured` joined
`GATE_ORDER`, and because an unreported check counts as False, four existing
tests failed on the full suite — the documented-sequence assertion plus three
hand-built teardown states that predate the check. That is the contract working:
a session that does not answer the question does not get a teardown. Each was
updated to answer it explicitly ("this session owes no off-pod products") rather
than by relaxing the rule. The focused suites did not catch it; the canonical
full suite did, which is why it is in the gate.

**Verified after:** all 27 protected registry units present; the canonical
initialization still hashes to `86fbba78…`; `state_eval_v1`,
`recovery_search_v2`, the calibration mixture and the probe ladder all present;
frozen-asset verifier passed.

<!-- logs/budget/decisions.md lines 8980-9058 -->
## 2026-08-21 — Attempt 12: the search result survived, and the OOM is structural

**Context.** Attempt 12 launched under the $234.00 cap against tested
implementation `f331e49`. It cost **$3.7872** in 229.5 min. Stage 0 and Stage 1
passed; Stage 2 failed on a **CUDA OOM**.

### The durability closure did its job

All five Stage-1 selected leaves reached
`/home/ecs-user/aad-artifacts/autoinit/phase_a/` with `digest=MATCHED` — **after
the Stage-2 failure**, which is exactly the branch that returned early before —
and `required_products_secured` recorded `ok: true` before the teardown gate
allowed deletion. Re-verified independently afterwards from local bytes: **5/5**
on both `artifact_digest` and `single_shard_sha256`, 1.110 GiB each,
`tokenizer_sha256: None`.

Attempt 11 produced the *same five leaves* and destroyed all of them. The
difference is mechanical, not luck: the durability report is a fetched report
ordered before products, the transfer is not gated on Stage 2, and an unreported
`required_products_secured` counts as False.

**The tokenizer closure also held.** Stage 2 reached
`masked_ce → F.cross_entropy`, which is past every tokenizer check. That defect
is closed by evidence, not by argument.

### An unplanned result: the search is deterministic

| | attempt 11 | attempt 12 |
| --- | --- | --- |
| `config_hash` | `567d32789ba6dcef…` | identical |
| states / complete leaves | 43 / 7 | 43 / 7 |
| selected state ids | five | identical, in order |
| first depth invocation, ROUND 7 | layer 21, score 0.625600, runner-up 17, margin 1.529e-03 | identical |
| wall time | 180.3 min | 203.8 min |

Different pods, different hosts, three days apart, and every scientific output
matches to the digit. Only wall time differs, which is host speed. **The frozen
search is deterministic in the way the science plan claims** — a result no `$0`
test could produce, arriving free from having had to run twice. It also means the
five preserved leaves are the same artifacts attempt 11 selected, so nothing
scientific was lost by attempt 11's failure beyond the weights themselves.

### The OOM, and why it is structural

```
Tried to allocate 3.58 GiB. GPU 0 has 44.39 GiB of which 2.36 GiB is free.
Process 6820 has 24.05 GiB in use … this process has 17.97 GiB in use.
```

The driver runs the beam search **in-process**, deliberately: the rungs need live
`InitializationState` objects, and a driver that reconstructed candidates from
the append-only journal would have to skip `admit_leaves`. So at the end of
Stage 1 the driver still holds the teacher and candidate state on the device.
Stage 2 then spawns `train_stage3.py` as a **subprocess** needing its own
~17.97 GiB, while ~24.05 GiB is still resident in the parent. 44.39 GiB does not
fit both.

**This will recur on every attempt on this hardware, at the same point, six
seconds after Stage 1 succeeds.** It is not a race and not a leak.

It is the third instance of one pattern, and worth naming as such: **the search's
device residency is larger than any standalone measurement of a stage suggests.**
The reference cache found it first — 20.3 GiB free inside the search against
36.42 standalone, so the cached path never fits. Attempt 10 found it as CPU
scoring. Now Stage 2 finds it as a subprocess that cannot get memory the parent
never released. Stage boundaries that read as sequential in code are not
sequential in device memory.

**No fix applied**, per the grant. Two shapes are available and the choice is the
maintainer's: release the driver's device state at the Stage-1/2 boundary
(cheap, but the rungs' live objects are why it is in-process), or run Stage 2's
trainer against the now-preserved leaves in a session that never held the search.

**Disposition.** Consumed; Stage 1 passed with its result preserved; Stage 2
fail-closed stop. Cumulative **$213.4714** of $234.00, leaving **$20.5286** —
$2.5198 short of another full attempt. **No Attempt 13 is prepared, granted,
funded or implied.** Evidence:
[`autoinit_phase_a_attempt12/`](../runs/attempt12/).

<!-- logs/budget/decisions.md lines 9231-9266 -->
## 2026-09-01 — The ATTENTION "calib.none" reading is withdrawn

- **Context:** the Phase-C motivation of record was that competitive Phase-B
  paths repeatedly "selected `calib.none@v1`" for ATTENTION although the search
  was free to calibrate it, including a path that placed ATTENTION first. That
  reading appeared in `phase_c_roadmap.md` and in
  `phase_a_vs_phase_b_comparison.md` §4.
- **Finding:** it is not evidence. `attention.weight_proxy_v0` declares
  `CalibrationNeed.NONE` (`src/aadistill/autoinit/operators/attention.py`), and
  `BeamSearch._candidate_expansions` offers such an implementation **exactly
  once, against the `NO_CALIBRATION` sentinel**, however many profiles are
  active (`src/aadistill/autoinit/search.py`,
  `src/aadistill/autoinit/calibration.py`). The uniform `calib.none@v1` is a
  mechanical consequence of the only registered ATTENTION implementation being
  calibration-free. The search never had a second option and never declined one.
- **Decision:** withdraw the reading. The corrected motivation of record is:

  > Phase A/B exercised only `attention.weight_proxy_v0`. That implementation
  > declares `CalibrationNeed.NONE`, so its no-calibration assignment was
  > mechanical rather than a choice between competing calibration profiles.
  > No activation-based, forward-logit, or causal ATTENTION formulation competed
  > against it. Therefore Phase A/B contain no operator-level evidence that such
  > ATTENTION formulations are inferior. Phase C1 creates the missing fixed-path
  > ATTENTION comparison.

- **Alternatives considered:** deleting the old text. Rejected — the record
  should show what was believed and when it was corrected. The passages are
  retained with an explicit withdrawal notice instead.
- **Scope:** interpretation only. **No frozen Phase-A/B numerical result, metric,
  hash or artifact changed.** Phase A remains `unresolved_equivalence`; Phase B
  remains `RESOLVED` with winner `fe9683e6a9c783bbc6fe276a78c851c6`.
- **Risks:** the withdrawn claim may survive in older prose elsewhere; anyone
  meeting it should be routed here.
- **Revisit when:** a calibrated ATTENTION implementation exists and C1 has
  measured it.

<!-- logs/budget/decisions.md lines 9320-9350 -->
## 2026-09-01 — Sole-copy Phase-A evidence preserved out of scratch

- **Context:** the Phase-C0 audit found that **11 of the 12** retained Phase-A
  per-sample row files, and 90 raw generation files, were **sole copies** living
  under `aad-scratch` session directories outside the declared
  `aad-scratch/sessions/<session-id>` convention. Every `$0` variance, ICC and
  paired analysis behind the C0 design rests on them, and AGENTS.md P18 requires
  the complete raw generation to be retained for every evaluated sample.
- **Decision:** copy every sole-copy file under a session `store/extracted/` tree
  to `/home/ecs-user/aad-artifacts/autoinit/preserved_scratch_20260901/`,
  preserving the relative layout under the originating session name, with a
  `MANIFEST.json` (`aadistill.promoted_raw_evidence/v1`) recording origin path,
  size, sha256 and scientific role. **359 files, 12.95 MiB**, every one
  hash-verified after copying. **Copy, not move: the originals are retained.**
- **Verification:** all 359 re-hashed from the manifest — 0 missing, 0 mismatched;
  359/359 originals still present; and the preserved copy **alone** re-derives
  the frozen figures (`cca699` 15/510 = 0.029412 usable 0.6561, `85bde` 10/510 =
  0.019608 usable 0.5456, control 3/340 = 0.008824 usable 0.4947).
- **Why the destination is new:** the three probe-reuse verifiers all read
  `aad-artifacts/autoinit/phase_a`, and the attempt-5 `raw_evidence/MANIFEST.json`
  enumerates a fixed 89-file set. A new sibling directory disturbs neither.
- **Correction to prior wording:** `current_state.json` previously said scratch
  was "CLOSED 2026-08-31". That closeout covered only the five retired
  `$HOME/phase_b_*_scr` roots. It did **not** mean all `/home/ecs-user/aad-scratch`
  scientific evidence had been removed, and the wording is corrected accordingly.
- **Not decided here:** the 140.66 MiB of session transport bundles need no C0
  decision. The `aad-scratch` originals are **not** deleted in this phase.
- **Revisit when:** a maintainer decides whether the originals may be released.

---

