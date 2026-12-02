# phase_c1: budget ledger (historical entries)

Moved here on 2026-12-02 from the project-wide `logs/budget/ledger.md` (sha256 `3148310ff089ae28bcd510e1a5d4a2a67a2b6d07537b495a03ebac35e47f7e6a` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
Costs are no longer kept here by hand: a run's cost is its own `closeout/outcome.json`; a grant's envelope and the project position are derived (`logs/budget.md`).

<!-- logs/budget/ledger.md lines 1436-1457 -->
## Phase C1 — attempt 1, 2026-09-02

| what | cost | evidence |
| --- | --- | --- |
| C1 attempt 1: ABORT at setup, draw 1. The pod could not fetch the repo bundle — `transfer/c1` does not exist on the relay, because **no bundle was created or uploaded for this session's commit**. `SETUP_RC=1`, no scientific stage ran, pod deleted 4.8 min after creation and provider-confirmed gone | $0.0786 | `logs/experiments/phase_c1/autoinit_c1_session.json`, `/home/ecs-user/c1_scr/{launch.log,watchdog.jsonl}` |

**Cumulative: $263.8597 + $0.0786 = $263.9383 of the $283.7600 cap.** $19.8217
uncommitted. The cap was not raised.

**The authorization is consumed.** `logs/autoinit_c1_authorization.json` permitted
ONE launch attempt; that attempt was made and its outcome is recorded above. No
retry is authorized without a new maintainer review, and none was attempted.

**Why no `$0` gate caught it.** All eight pre-provider gates verify the *contents*
of the session commit — harness digest, lineage, authorization, preregistration,
frozen science, teacher binding, battery, artifact specs. None verifies that the
pod can *obtain* that commit. "Regenerate the git bundle at the current commit and
re-upload it" is a documented pre-session step in `scripts/pod/AGENTS.md`, not a
precheck, so it depends on an operator remembering it. The relay convention is
`transfer/aad_autoinit_<8hex>.bundle`; `--bundle c1` named a file that never
existed. A `bundle_staged_gate` would have refused this at `$0`.

<!-- logs/budget/ledger.md lines 1458-1485 -->
## Phase C1 — attempt 2, 2026-09-03

| what | cost | evidence |
| --- | --- | --- |
| C1 attempt 2: ABORT at setup, draw 1, at the **ROPE_OK** gate. Transport worked — the canonical bundle round-tripped and the pod checked out the exact session commit — and setup reached **TEACHER_READY** (7 of 11 markers): repo cloned, assets staged, both venvs built, vLLM ready, teacher fetched and byte-verified. Then `checking the RoPE base resolves in every venv` exited `no staged checkpoint to check`. The shared setup globs `artifacts/stage1/*/checkpoint/config.json`; C1 stages only the three tokenizer sidecars, so the glob was empty. `SETUP_RC=1`, no scientific stage ran, pod deleted at 6.1 min, provider-confirmed gone | $0.1013 | `logs/autoinit_c1_attempt2/` |

**Cumulative: $263.9383 + $0.1013 = $264.0396 of the $283.7600 cap.** $19.7204
uncommitted. The cap was not raised.

**The Attempt-2 authorization is consumed.** One launch attempt, made. No third
attempt without a new maintainer/scientific review.

**Why no `$0` gate caught it, and why that is worse than attempt 1.** The shared
setup's `ROPE_OK` step requires a *loadable* checkpoint under
`artifacts/stage1/*/checkpoint/`. C1 stages only `tokenizer.json`,
`tokenizer_config.json` and `chat_template.jinja` there — no `config.json` — so
the glob found nothing.

`tests/integration/test_session_architecture.py::test_a_checkpoint_is_staged_with_the_files_it_cannot_load_without`
**was exactly that guard**, and on 2026-09-02 I narrowed its trigger from "any
file under the canonical-init prefix" to "`model.safetensors`", reasoning that C1
loads no model from there. That reasoning was about what C1 reads. The guard was
about what the SHARED SETUP requires — the same distinction that cost the
device-canary retry `$0.0637` and the measurement session `$0.0700`, and which
this session had already applied correctly when staging `state_eval_v1` and
`recovery_search_v2` for `verify_frozen_assets`. Weakening the test removed the
only `$0` signal that would have refused this launch.

<!-- logs/budget/ledger.md lines 1486-1550 -->
## Phase C1 — attempt 3, 2026-09-04

| what | cost | evidence |
| --- | --- | --- |
| C1 attempt 3: the launcher **declined to create a pod**. All ten pre-provider gates passed when run standalone, but the launcher checks the market rate first: `NVIDIA L40S $1.09/h, stock Low` against the priced `$0.99/h`, and aborted. **No pod was created, no provider resource existed, `$0.00` spent** — `logs/experiments/phase_c1/autoinit_c1_session.json` has no `pod_id` and no `cost` block, and `stages` is empty | $0.0000 | `logs/autoinit_c1_attempt3/` |

**Cumulative unchanged: $264.0396 of the $283.7600 cap.** $19.7204 uncommitted.

**The refusal is arithmetically correct.** The whole pricing record is derived at
`$0.99/h`; at `$1.09/h` the same 834-minute hard-terminate window would cost
`$15.15`, above the `$13.7578` ceiling. Raising `--max-price` would be a
repricing decision, which this grant explicitly does not authorize.

**Not one of the enumerated failure modes.** Attempts 1 and 2 were infrastructure
aborts of a *running pod*. This is a market-price refusal before any resource
existed. Whether it consumes the grant's one launch attempt is a maintainer
question, not the launcher's and not mine. **No retry was attempted**, and
`--max-price` was not raised.

### Attempt 3, relaunch — 2026-09-04

Maintainer review defined the one launch attempt as consumed when a **provider
resource is created**, not when a launcher command is invoked, so the Attempt-3
authorization `955c9288…` stayed live and the relaunch used the same session
commit `ca519e67`, the same bundle and the same authorization bytes. The launcher
re-quoted **`$1.09/h`** and refused.

| what | cost | evidence |
| --- | --- | --- |
| C1 attempt 3, second launcher invocation: launcher refused at `$1.09/h` against the priced `$0.99/h`. **No pod, no provider resource, `$0.00`** | $0.0000 | `logs/autoinit_c1_attempt3/launch_relaunch.log` |

**Correction, 2026-09-04 — "all ten gates passed again" was false.** Both rows
above originally claimed the ten pre-provider gates passed during attempt 3.
`SessionRunner.run` is `if not self.make_plan() or not self.run_prechecks()`:
it **prices before it gates**. Both attempt-3 invocations aborted inside
`make_plan` at `0.0` elapsed, and the session record proves it — the timeline
holds three entries (budget, price, ABORT), `stages` is `{}`, and there is no
`prechecks` key at all. Attempt 3 never executed a single gate. I wrote the
claim from the expectation that gates run first; the evidence I cited says the
opposite, and it is a claim about what evidence exists, which makes it the worst
kind to get wrong.

The ten gates have now actually been executed, at `$0.0000`, by driving the real
`SessionRunner.make_plan()` and `run_prechecks()` against the live tree and
stopping before `create()` — the launcher's own `spec()`, the runner's own
`context()`, no stubs. 10/10 PASS. Evidence:
`logs/autoinit_c1_attempt3r/gate_rehearsal.txt`.

**Cumulative unchanged: $264.0396 of $283.7600.**

**A correction to the previous report.** I reported that the L40S rate had
"fallen to `$0.79/h`, below the priced `$0.99/h`". That figure was
`lowestPrice.uninterruptablePrice`, which equals `communityPrice`. The launcher
prices on **`securePrice`**, and every prior session ran on secure cloud —
attempt 2 created its pod at `$0.99/h` secure. Measured together now:

```
securePrice      1.09      <- what the launcher uses
communityPrice   0.79      <- what I reported
```

The secure price did not fall; it has been `$1.09` throughout, and my reading
described a product this launcher does not provision. The relaunch cost nothing,
but the premise for requesting it was mine and it was wrong.

<!-- logs/budget/ledger.md lines 1551-1617 -->
## 2026-09-04 — C1 Attempt-3R: repriced, launched, aborted at the pod test gate

Repriced to secure L40S `$1.09/h` (`pricing_sha256 909ed65f…`, ceiling
`$15.1475`, every minute assumption unchanged), issued authorization
`9b562e0a…` at session commit `26fd4cc9`, staged bundle
`aad_autoinit_26fd4cc9.bundle`, 10/10 pre-provider gates PASS, pod
`pj3c870n6yx70z` created at `$1.09/h`.

Setup reached **VLLM_READY → TEACHER_READY → ROPE_OK** — both previously fatal
gaps are closed and stayed closed — and then **failed the CPU test suite**:
`14 failed, 2650 passed, 103 skipped in 787.78s`. Pod deleted, provider confirms
gone.

| what | cost | evidence |
| --- | --- | --- |
| C1 attempt 3R: repriced launch, 18.85 min, **INFRASTRUCTURE ABORT at the pod test gate**. No replay, no training, no evaluation, no decision | $0.3482 | `logs/autoinit_c1_attempt3r/` |

| C1 attempt 4: launch-bound readiness, 12/12 gates, 38.46 min, **INFRASTRUCTURE ABORT at the pod test gate**. No replay, no training, no evaluation, no decision | $0.6986 | `logs/autoinit_c1_attempt4/` |

**Cumulative: $265.0864 of $283.7600.** `$18.6736` uncommitted. The attempt-4 grant is CONSUMED — a provider resource was created — and it permits no retry.
Worst case never approached: the watchdog's last poll read `$0.6986` at 38.46 min against a `$15.1475` ceiling.

Cost is the watchdog's last poll (38.46 min → `$0.6986`) rather than the launcher's own 38.3 min → `$0.70` display, on the standing rule that the
provider-polled reading wins.

**Superseded line:** **Cumulative: $264.3878 of $283.7600.** `$19.3722` uncommitted — still less than
one full C1 session at the repriced ceiling of `$15.1475`… which it now exceeds
only by about `$3.53`. A further C1 attempt is arithmetically possible exactly once
more and needs a maintainer grant.

Cost is recorded at the watchdog's last poll (19.17 min → `$0.3483`, written as
`$0.3482`) rather than the launcher's `18.85 min → $0.3424`, because the
watchdog polls the provider and the launcher measures its own wall clock; when
they disagree the more expensive reading is the honest one.

**All fourteen are now enumerated, at `$0.0000`** — by running the same suite
with `HOME` pointed at an empty directory, which is the condition a fresh pod is
actually in. `logs/autoinit_c1_attempt3r/test_gate_enumeration.json`.

| count | tests | cause |
| --- | --- | --- |
| 7 | `test_c1_battery.py` renderer parity, every group | `battery_render.py:33` reads `~/.cache/huggingface/hub` **directly**, ignoring `HF_HOME` |
| 5 | `test_leaf_transport_publish.py`, all of them | **WITHDRAWN 2026-09-04.** They fail only with `HF_TOKEN` unset, and pod setup exports it at line 36 before the gate at line 475. All five PASS under the real pod condition; `publish_selected_leaves.py` already preferred `HF_TOKEN` and was not changed. **Five of the fourteen are unexplained** |
| 1 | `test_every_log_is_classified_in_the_catalog` | my two unclassified attempt-3R log entries — FIXED |
| 1 | `test_the_live_snapshot_records_the_terminal_phase_b_state` | the snapshot said an authorization was live — FIXED |

7 + 5 + 1 + 1 = 14, and the sweep's own 13 reconciles as that set minus the two
already fixed, plus one gate test needing network the empty `$HOME` denies.

**The class was half right.** The dataset cache genuinely did hard-code
`Path.home()` and is repaired. The credential did not: `token()` had already
preferred `HF_TOKEN`, and the pod exports one. The `$0` enumeration missed
that because it reproduced with no `HF_TOKEN` at all — a condition no pod is
in. Reproducing the exact five nodeids **before** editing production code is
what caught it; the repair changed no token code and froze the behaviour in
tests instead. Five of the fourteen pod failures remain unaccounted for.

Three diagnostic notes this abort earned. `autoinit_preflight_setup.sh` runs
`tail -4 /workspace/pytest.log` then `exit 1`, so 14 failures arrived as 3 names
and the file died with the pod; one `grep '^FAILED'` would have been free.
`simulate_pod_env.sh` exists to ask "would this suite pass on a pod?" but models
only the gitignored-repo half, not `$HOME`, so it would have caught none of the
twelve environment failures. And no C1 attempt had ever reached `TESTS_OK`
before, which is why a gate that cannot pass on a pod survived three launches.

---

<!-- logs/budget/ledger.md lines 1618-1666 -->
## 2026-09-05 — C1 attempt 5: the third abort at the same gate, `$0.3150`

| what | cost | evidence |
| --- | --- | --- |
| C1 attempt 5: launch-bound readiness, 12/12 gates re-run by the launcher, 17.34 min, **INFRASTRUCTURE ABORT at the pod CPU test gate**. No replay, no training, no evaluation, no decision | $0.3150 | `logs/autoinit_c1_attempt5/` |

**Cumulative: $265.4014 of $283.7600.** `$18.3586` uncommitted. The attempt-5
grant is CONSUMED — pod `e2ghwfuerdrvni` was created — and it permits no retry.

Cost is the provider-polled reading at deletion (17.3 min → `$0.31`, recorded by
the session as `$0.315`), on the standing rule that the provider's figure wins.

**Two failures, and the sweep had certified this exact tree seventeen minutes
earlier.** Pod: `2769 passed, 99 skipped, 2 failed` in 781.84 s. Sweep:
`2770 passed, 100 skipped, 0 failed` in 673.2 s. Same 2870 tests.

| count | tests | cause |
| --- | --- | --- |
| 2 | `test_staging_contract.py::test_an_artifact_c1_does_not_stage_is_invisible`, `::test_an_undeclared_file_inside_a_staged_destination_stays_hidden` | both assert facts about files that exist only on the **dev box** — that `corpus_v2`/`battery_v2` appear in the hidden set, and that the checkpoint dir holds an undeclared file. A pod has neither, because they were never transferred |

**The root cause is the guard, not the contract.** Both tests are correctly
classified as dev-box-only — `pod_environment.DEVBOX_ONLY_NODEIDS` names these
two exact nodeids and the sweep recorded `devbox_only_skipped_as_expected: true`.
But the skip is produced by `pytest.mark.skipif(os.environ.get("AAD_SYNTHETIC_HF_TOKEN"))`,
a flag **the simulator sets and the pod does not**. The predicate encodes "am I
inside the simulator?" when the property it needed was "does this machine hold
the unstaged artifacts?". The pod is the one environment behaviourally identical
to the simulation — no unstaged artifacts — while carrying none of its markers,
so the guard is exactly inverted there: it skips where the assertion would hold
and runs where it cannot.

Attempt 4's root cause did **not** recur. The manifest-derived positive staged
view held; the 49 extra skips and 6 failures the generic `HIDDEN_PATHS`
complement produced are gone, and the pod's own staging matched contract
`9ef2356ee807`.

**One divergence remains unexplained.** If exactly those two moved skip→fail the
pod's skip count would be 98; it is 99, and the pod passed one fewer test than
the sweep. So one test that PASSED in the sweep SKIPPED on the pod. The pod
diagnostics grep `^FAILED|^ERROR` only, so a skip divergence is invisible unless
it also fails — the pod's skip list was never captured and died with the pod. It
did not cause this abort and must not be assumed benign.

The diagnostic that *did* pay off: the `grep '^FAILED'` added after attempt 3R
delivered both nodeids exactly, where attempt 3R lost fourteen failures to a
four-line tail.

---

<!-- logs/budget/ledger.md lines 1667-1715 -->
## 2026-09-06 — C1 attempt 6: the strict comparison earns its keep, `$0.3665`

| what | cost | evidence |
| --- | --- | --- |
| C1 attempt 6: launch-bound readiness, 12/12 gates re-run by the launcher, 20.17 min, **INFRASTRUCTURE ABORT at the pod CPU test gate**. No replay, no training, no evaluation, no decision | $0.3665 | `logs/autoinit_c1_attempt6/` |

**Cumulative: $265.7679 of $283.7600.** `$17.9921` uncommitted. The attempt-6
grant is CONSUMED — pod `n71opk7lv4fhzf` was created — and it permits no retry
and no replacement pod.

Cost is the provider-polled watchdog tick (20.17 min → `$0.3665`) rather than the
launcher's 19.4 min → `$0.35`, on the standing rule that the provider's figure
wins and the larger reading is the honest one.

**Pod `2791 passed / 113 skipped / 18 failed`; the sweep, on the same 2922
selected tests, `2808 / 114 / 0`.** The strict skip-set comparison fired and
named all three divergences exactly:

| shape | nodeid | cause |
| --- | --- | --- |
| expected-skip-but-RAN | `test_the_committed_record_still_binds_the_live_executable` | the recorder MOVES THE RECORD ASIDE during a sweep so it cannot certify itself, so the record is absent here and present on a pod |
| expected-skip-but-RAN | `test_the_recorded_swept_commit_is_a_real_commit_in_this_repository` | same mechanism |
| unexpected POD-ONLY skip | `test_every_path_named_in_the_repo_layout_exists` | `REPO_LAYOUT.md` names `/home/ecs-user/aad-artifacts/` as an absolute literal, which a fresh `HOME` cannot neutralize |

**Two of these are mine and one is structural.** The `REPO_LAYOUT` case is a
registry error: I gave the class `devbox_only_artifact` ONE parity claim and
asserted it for every member, and it is false for a test that reads absolute
paths out of a Markdown file. That is precisely the excuse list the registry
exists to prevent. The record-stashing pair is worse than a bug — it is a
permanent consequence of how the sweep avoids self-reference, and no
classification can make the two machines agree.

The 18 failures are all in `test_simulator_restore.py`, the one module the
parity repair made shell out to `cpu_test_env_args.py` via a `.venv` path a pod
does not have. **Attributed, not proven:** the outcomes file records skip reasons
but only failure NODEIDS, so nothing says why. At `$0` the fallback was shown
unsafe — this box's `/usr/bin/python3` is 3.6.8 and cannot parse the emitter —
which proves the fallback is untested, not that it is what failed there.

**What the money bought.** The evidence survived: `setup_failure_files` pulled
`pytest_outcomes.json` off the pod before teardown, 36,728 characters naming all
113 skips with reasons and all 18 failures — where attempt 5's list died with the
pod. The CPU-test isolation did not leak: after the gate, on the real L40S, CUDA
was available again and the teacher cache was intact. And the GPU predicate
appears in neither divergence list, so `CUDA_VISIBLE_DEVICES=""` did hide an
L40S — the one claim that could not be tested on a CPU box.

---

<!-- logs/budget/ledger.md lines 1716-1766 -->
## 2026-09-06 — C1 attempt 7: past the CPU gate at last, then argparse, `$0.4231`

| what | cost | evidence |
| --- | --- | --- |
| C1 attempt 7: launch-bound readiness, 12/12 gates, 23.29 min, **INFRASTRUCTURE ABORT — the driver exited 2 on an unrecognized argument**. No replay, no training, no evaluation, no decision | $0.4231 | `logs/autoinit_c1_attempt7/` |

**Cumulative: $266.1910 of $283.7600.** `$17.5690` uncommitted. The attempt-7
grant is CONSUMED — pod `gfd8buh5tr51qb` was created — and it permits no retry
and no replacement pod.

**The first C1 attempt ever to clear the pod CPU test gate.**
`MARKER:TESTS_OK:861s`, then `AUTHORIZATION_OK`, then `SETUP_DONE`. Attempts 3R,
4, 5 and 6 all died at that gate. The complete marker sequence survived for the
first time too, relayed off the pod while it ran rather than glimpsed through a
`tail -40` window: `ENV_READY → REPO_READY → ASSETS_STAGED → TRAIN_ENV →
ASSETS_READY → VLLM_READY → TEACHER_READY → ROPE_OK → TESTS_OK → AUTHORIZATION_OK
→ SETUP_DONE`.

All four attempt-6 repairs are now validated on real hardware. The strict
skip-set comparison is fail-closed on any difference and **did not fire**, so the
pod's complete skip set equalled the launch-bound sweep's 114 nodeids at
`ee74f9e3dd305c5d` — the first exact sweep/pod agreement in this project. The
`AAD_C1_CPU_TEST_SCOPE` skip behaved identically on a pod, the explicit
`PODSIM_PYTHON` held where there is no repo venv, and CUDA and the teacher cache
were restored after the isolated scope.

**Then the driver never ran.** Root cause **CONFIRMED**, quoted from its own
relayed stderr rather than attributed:

```
autoinit_c1_driver.py: error: unrecognized arguments: --stage all
```

`autoinit_c1_launch.py:701` builds the command with `--stage all`; the C1
driver's parser defines seven options and no `--stage`. argparse exits 2 before
a line of the driver runs.

**No `$0` gate could have caught it, and that is the finding.** Every
pre-provider gate checks the LAUNCHER's inputs — its own argument namespace, the
harness digest, the authorization, the bundle, the staged view, the readiness
record. Nothing parses the string the launcher hands the DRIVER with the driver's
own parser. This is the device-canary failure one level out: that one produced
`missing_arguments(args)` for the runner's namespace, and the launcher→driver
seam was left without the equivalent.

The failure-detail capture added after attempt 6 is what made this diagnosable in
minutes: the driver's stderr came home in `relay/autoinit_c1_run.log`. Nothing is
repaired here.

---

<!-- logs/budget/ledger.md lines 1767-1839 -->
## 2026-09-07 — C1 attempt 9: BOTH REPLAY GATES PASSED, then stage F, `$1.0440`

| what | cost | evidence |
| --- | --- | --- |
| C1 attempt 9: 12/12 gates, one L40S at $1.09/h, 57.47 min, **both frozen replay gates PASSED**, then an infrastructure failure in stage F. No training, no evaluation, no decision | $1.0440 | `logs/autoinit_c1_attempt9/` |

**Cumulative: $267.8598 of $283.7600.** `$15.9002` uncommitted. The attempt-9
grant and its authorization are CONSUMED; neither permits a retry or a
replacement pod.

```
remaining              = 283.7600 - 267.8598 = 15.9002
per-attempt ceiling    =                       15.1475
reserve after one      =  15.9002 - 15.1475 =   0.7527   >= 0  ->  IT FITS
worst case if launched = 267.8598 + 15.1475 = 283.0073   <= 283.7600
```

**Exactly one ceiling-sized attempt still fits under the cap.** It would leave
`$0.7527` and permit no second one. Headroom is not permission: whether a tenth
attempt happens is a maintainer decision against this ledger.

> **CORRECTED 2026-09-08.** As first written this entry read "`$15.9002`
> uncommitted — which is **below the `$15.1475` per-attempt ceiling by only
> `$0.7527`**, so a further full attempt no longer fits under the cap." That is
> the negation of its own arithmetic: `15.9002 - 15.1475 = +0.7527` is the
> amount by which the remaining budget CLEARS the ceiling, not a shortfall. The
> same sentence had been copied into `logs/STATE.md` and
> `logs/current_state.json`; all three are corrected, and
> `tests/docs/test_budget_arithmetic.py` now derives `full_attempt_fits` and
> `reserve_after_ceiling` from the recorded inputs rather than trusting prose.
> No money moved — only the conclusion drawn from it, which would have told a
> maintainer that Phase C1 was over for budget reasons when it is not.

**THE FIRST C1 SCIENTIFIC OBSERVATION, after ten attempt labels and nine paid
provider resources.** (Attempt 3 spent `$0.0000` — the launcher declined on
price and created no resource — so the ten labels 1, 2, 3, 3R, 4–9 bought nine
pods, totalling `$4.0001`.) Setup completed, the driver ran, and stages B, C, D and E
all PASSED. Both fail-stop replay gates matched their frozen values exactly:

```
step 2  width.global_pca_v0        eea90c91346a0745…  expected eea90c91346a0745…  MATCHED
step 3  attention.weight_proxy_v0  c313d1b4081b9a3b…  expected c313d1b4081b9a3b…  MATCHED
all_pinned_digests_matched: true   n_pinned: 2
```

The frozen `fe9683` path **reproduces its recorded identity** on an NVIDIA L40S
under torch 2.11.0+cu128, transformers 5.13.1 and CUDA 12.8. That is precisely
the property C1's two fail-stop gates exist to test, and it is now **measured
rather than assumed**. It says **nothing** about ATTENTION efficacy: no probe was
trained, none evaluated, and no endpoint computed.

**Stage F then failed** — `RuntimeError: Expected all tensors to be on the same
device, but found at least two devices, cuda:0 and cpu!` at
`src/aadistill/init/attention_stats.py:146`, inside the treatment operator
`attention.activation_importance_v1`. The persistent `StatsCache` lives on the
host **by design**; the model weights are on `cuda:0`; `head_write_energy`
multiplies the two without co-locating them. That operator had never executed on
a GPU — every `$0` regression runs it on CPU, where host stats and host weights
are trivially co-located, and no earlier attempt reached stage F at all.

**The launcher did not call this a replay mismatch**, and that is the repair
working: it printed *"a blocking C1 stage failed … this line asserts nothing
about which stage failed or why."* The post-provider ownership repair also held
on real hardware — `watchdog detached` was logged **before**
`created 8gtnsbigpgaz76`, `provider_resource_created` and
`one_use_grant_consumed` are both recorded, and exactly one watchdog owned the
pod for its whole life.

Pod `8gtnsbigpgaz76` deleted at 57.47 min; `provider_confirms_gone: true`, final
state `TERMINATED`/not billing, and an **independent read-only poller**
separately recorded an empty inventory at `15:20:22Z`. The watchdog ended
`pod_gone` after 58 ticks, never over the hard limit.

<!-- logs/budget/ledger.md lines 1840-1901 -->
## 2026-09-06 — C1 attempt 8: the driver ran, and stage D crashed, `$0.6248`

| what | cost | evidence |
| --- | --- | --- |
| C1 attempt 8: launch-bound readiness, 12/12 gates, 34.39 min, **INFRASTRUCTURE ABORT inside stage D**. No completed replay, no training, no evaluation, no decision | $0.6248 | `logs/autoinit_c1_attempt8/` |

**Cumulative: $266.8158 of $283.7600.** `$16.9442` uncommitted. The attempt-8
grant is CONSUMED — pod `fbuggw0x9efqsz` was created — and it permits no retry
and no replacement pod.

**The first C1 attempt whose DRIVER executed a stage.** Attempt 7 reached
`SETUP_DONE` and died at the driver's argument parse; the CLI-seam repair held,
`MARKER:DRIVER_START` fired, and stages B and C passed: the teacher verified at
`768f209d9ea8` with 3 shards, and `attention.activation_importance_v1`
(`1171f3b791e2`) registered against scorer `77507935f21f83eb` and battery
`a285d61f88de`. The CPU gate passed again at 1352 s with the strict skip-set
comparison silent — a second consecutive exact sweep/pod agreement.

**Then stage D crashed.** Root cause CONFIRMED with a full traceback:

```
src/aadistill/autoinit/operators/depth.py:176
    targets = [item["input_ids"][0, 1:].to(compute) for item in items]
KeyError: 'input_ids'
```

reached through `stage_de` → `materialize_fixed_path` → `impl.execute` →
`depth.apply`, after 398 weight shards had loaded.

**The launcher's own summary line is wrong, and this matters.** It printed
*"C1_REPLAY_MISMATCH is the scientific stop: the frozen path did not reproduce
its recorded digest"* — a canned sentence it emits for any blocking-stage
failure. **No digest was compared.** The stage raised before any replay digest
could be computed, so the frozen parent path has neither reproduced nor failed
to reproduce its recorded value. Recording a replay mismatch here would put a
false claim about the frozen path's reproducibility into the record, for exactly
the property C1 exists to test. The driver's own `c1_evidence.json` carries the
truth, which is why it is the artifact and the launcher line is not.

**That open question is now ANSWERED, at `$0` and with no pod (2026-09-07).**
Neither side "reads a key its supplier never promised": the supplier and the
consumer were correct and the **boundary between them was missing from this
path**. A materialized mixture stores tokens under `ids` — the form the pinned
`d65c1f40…` content identity is defined over — and every calibrated operator
reads `input_ids`. The conversion existed only in
`scripts/autoinit/phase_a_search.as_operator_items`, a *script*, so the search
had it and `fixed_path` did not. `src/aadistill/autoinit/calibration_items.py`
is now the single boundary.

A **second** defect was found beside it and would have cost the rest of the
ceiling rather than aborting: stage D declared `cuda` and loaded its root with a
bare `AutoModelForCausalLM.from_pretrained(...).eval()`, no transfer, so the
whole parent replay would have run on the host CPU inside a paid GPU hour.

**No money was spent answering this.** `$0.0000`, no pod, no grant, no
authorization. Cumulative stays **`$266.8158`** of `$283.7600`, `$16.9442`
uncommitted. The repair is **unmeasured on hardware** and C1 remains
scientifically unmeasured: no completed replay, no training, no evaluation, no
decision.

---

<!-- logs/budget/ledger.md lines 1902-1950 -->
## 2026-09-09 — CUDA stage-F ENGINEERING validation: infrastructure FAIL, `$0.0073`

**Not a C1 attempt.** This is an engineering validation under the maintainer
decision of 2026-09-10, recorded at
`logs/validations/cuda-stage-f/v1/authorization.json`. It carries no C1 grant,
no bundle and no formal authorization, and it produces no C1 observation. The
C1 attempt count is **unchanged at ten labels, nine paid**.

| what | cost | evidence |
| --- | --- | --- |
| CUDA stage-F engineering validation: one pod `ij54bzvcyldm9j`, RTX 2000 Ada at `$0.24/h`, 1.84 min, **INFRASTRUCTURE FAIL** in the launcher's dependency step. No CUDA observation was made | $0.0073 | `logs/runs/cuda_stage_f/cuda_stage_f_20260910/` |

Cumulative spend before `$267.8598` → after **`$267.8671`** of the unchanged
`$283.7600` cap. Remaining **`$15.8929`**, which still covers one full
`$15.1475` formal C1 attempt with **`$0.7454`** after it.

**The contract held; my launcher did not.** One quote pass over nine candidates,
one create attempt, the watchdog detached in the same second the pod id existed,
the actual rate confirmed at or below the quote, work stopped at the first
substantive exception, and teardown was provider-confirmed — the independent
watchdog journal records `pod_exists: false`, `pod_billing: false`,
`desired_status: TERMINATED` and `$0.0070` accrued. Final inventory: zero pods.

**What failed, and it is mine.** Two defects in
`scripts/validation/cuda_engineering_launch.py`, both in the dependency step:

1. `pip install ... 2>&1 | tail -5` makes the shell report **tail's** exit
   status, which is always 0. The install had been refused and this recorded
   `pip_rc: 0`.
2. The image's interpreter is PEP 668 *externally managed*, so a plain
   `pip install` is refused by design. The refusal names the flag it wants and
   the launcher did not pass it.

So the validation entry point ran and exited 1 four seconds later on
`ModuleNotFoundError: No module named 'numpy'`. That reads as a validation
failure and was a **setup** failure.

**This says nothing about the stage-F repair.** No operator executed, no device
placement was observed, and `attention.activation_importance_v1` still has never
run on a GPU. The repair remains **logical / CPU-structural evidence only**.

Both defects are fixed and pinned by regressions, and an import probe now runs
before the validation so a missing module costs seconds and is reported as
setup. **The fixed launcher has not been run on a GPU.** One resource was
authorized and it has been consumed; no replacement was created and none will be
without a new maintainer decision.

---

<!-- logs/budget/ledger.md lines 1951-2035 -->
## 2026-09-10 — CUDA stage-F engineering campaign: PASS at subrun 3, `$0.0400` total

**Not a C1 attempt.** Engineering validation under the maintainer decision of
2026-09-10 and its amendment 1, which permits a bounded repair loop inside the
SAME cumulative budget. The C1 attempt count is **unchanged at ten labels,
nine paid**.

| subrun | pod | GPU | cost | verdict |
| --- | --- | --- | --- | --- |
| `cuda_stage_f_20260910` | `ij54bzvcyldm9j` | RTX 2000 Ada `$0.24/h` | $0.0073 | FAIL — setup |
| `cuda_stage_f_20260910_s2` | `zoz95844krv2ze` | RTX 2000 Ada `$0.24/h` | $0.0145 | FAIL — acceptance criterion |
| `cuda_stage_f_20260910_s3` | `8tbsixglzz64ox` | RTX 2000 Ada `$0.24/h` | $0.0182 | **CUDA ENGINEERING VALIDATION PASS** |

**Cumulative engineering spend `$0.0400`** of the `$0.4000` ceiling — 10% — and
`$0.0400` of the `$0.2500` soft cap. The cap was never a per-invocation
allocation: each subrun started from what the previous ones had booked, and the
watchdog was handed the remaining ceiling, not a fresh one.

Project spend `$267.8671` → **`$267.8998`** of the unchanged `$283.7600` cap
(the first subrun's `$0.0073` was already booked on 2026-09-09; this adds
`$0.0327`). Remaining **`$15.8602`**, which still covers one full `$15.1475`
formal C1 attempt with **`$0.7127`** after it.

```text
pre-campaign               267.8598                 (attempt-9 entry above)
+ subrun 1  0.0073   ->    267.8671                 (booked 2026-09-09)
+ subrun 2  0.0145
+ subrun 3  0.0182   ->    267.8998                 = 267.8598 + 0.0400
remaining              283.7600 - 267.8998 =  15.8602
after one ceiling       15.8602 -  15.1475 =   0.7127   >= 0  ->  IT FITS
worst case if launched 267.8998 +  15.1475 = 283.0473   <= 283.7600
```

> **CORRECTED 2026-09-10, same day, before the closeout report.** As first
> written this line read "`$267.8598` → `$267.8925` … remaining `$15.8675` …
> `$0.7200` after it". The prose correctly said subrun 1 was *already booked*,
> and then the arithmetic added `$0.0327` to the baseline from *before* subrun 1
> — booking `$0.0327` of a `$0.0400` campaign and losing `$0.0073` from the
> project cumulative. The three subrun costs in the table above were right; the
> roll-up was not. The corrected chain is shown explicitly rather than restated,
> because that is how the error survived being written. The verdict does not
> change: one ceiling-sized formal attempt still fits, by `$0.7127` instead of
> `$0.7200`. `campaign.json` was never wrong — it booked `$0.0400` throughout.

**Three resources, never more than one at a time**, each provider-confirmed
non-billing before the next was created. Three creates, one per subrun, no
provider-level retries. Final inventory: zero pods.

**What the two failures were, and why neither is a defect in the code under
test.** The first was mine: a shell pipeline that reported `tail`'s exit status,
hiding a PEP 668 refusal. The second was also mine, and more interesting — the
per-operator matrix demanded the operator's CHILD be on the requested device,
while `initialization/device.py` documents that `ChildBuilder` deliberately does
not place it. On CPU that check passed trivially; on the first real GPU it
failed all eight cases while every operator had in fact succeeded. CPU did not
hide a device bug there, it hid a wrong acceptance criterion.

**What subrun 3 established, on an NVIDIA RTX 2000 Ada (cc 8.9, bf16, torch
2.9.1+cu130).** The repaired and migrated treatment suffix now **successfully
completes real-CUDA engineering validation**: both declared geometries executed
`attention.activation_importance_v1` through the real
`materialize_fixed_path_suffix` from a genuinely gated parent, kept index 3 and
`03_attention`, wrote no prefix checkpoint, and produced a treatment record that
validates. All five device placements were **observed** on `cuda:0` — the host
snapshot, exactly one `stats_to` working copy, statistics co-located with
`o_proj.weight` at every layer, the score vector allocated on the operand
device, and the returned vector host-resident.

**Two explanatory claims were corrected afterwards, at `$0.0000`**, by one
append-only amendment at
`logs/validations/cuda-stage-f/v1/interpretation_amendment_1.json`: subrun 2's
failure class is `harness_acceptance_criterion` rather than `operator` — its
suffix computations completed and the rejected condition was a wrong
requirement — and the PASS observed *operator computation on `cuda:0` with the
child host-resident per the builder contract*, not children left on the device.
No cost, outcome, device field or provider identity moved; the amendment binds
the corrected artifacts by content hash and rewrites none of them.

**This is engineering evidence only.** It is not a C1 treatment result, not an
endpoint measurement, and not a decision. Formal C1 is unchanged: replay
MEASURED 2/2 PASS, formal treatment UNMEASURED, endpoint UNMEASURED, Attempt 9
NO DECISION.

---

<!-- logs/budget/ledger.md lines 2036-2107 -->
## 2026-09-11 — APPROVED: the C1 execution package, and the cap raised to `$320.0000`

**Maintainer decision, 2026-09-11**, after independent engineering review of the
increment `55bb324a..199711af`. This is a prospective decision about a new
execution package; it does not modify any historical authorization, attempt or
record.

**The project cumulative cap rises from `$283.7600` to `$320.0000` — an increase
of `$36.2400`.** Not `$51.4425`: the old cap already covered `$15.2025` of the
package, and quoting the package total as the increase would overstate it.

| | approved |
| --- | --- |
| formal C1 attempts, **including the first** | **3**, a ceiling and not a target |
| per formal attempt | **`$15.1475`** hard ceiling — unchanged, and no minute assumption in [`phase_c1_pricing.json`](../plans/phase_c1_pricing.json) moved |
| formal allowance | **`$45.4425`** |
| GPU engineering allowance, cumulative across every subrun | **`$6.0000`** |
| package total | **`$51.4425`** |
| reconciliation margin | **`$0.6577`** — for real accounting corrections only, not a spending allowance |

```text
3 x 15.1475          =  45.4425   formal
45.4425 +  6.0000    =  51.4425   package
267.8998 + 51.4425   = 319.3423   worst case if the package is spent in full
320.0000 - 319.3423  =   0.6577   margin
320.0000 - 283.7600  =  36.2400   cap increase
```

**The five limits bind separately and may not be traded against each other.** A
cheap failure does not buy a fourth attempt. An unspent engineering allowance
does not raise the per-attempt ceiling. The margin is not an allowance. Every
real cost enters the accounting, including unsettled cost and any resource that
may still be billing; a discrepancy is reconciled before the next paid action,
never absorbed to keep an action looking affordable.

**Attempt counting, prospective for this package only.** Invoking the formal
launcher under a **new one-use authorization consumes one formal attempt**, even
if it then refuses at `$0` before a provider resource exists. Read-only checks,
code repair and engineering validation before issuance do not count. One
provider-create call and one resource per formal invocation; a replacement pod,
an internal redraw, a fresh `run_id` or a re-issuance does not evade the count.

> This **supersedes nothing historical.** The 2026-09-04 ruling — that attempt 3
> was not consumed because no provider resource was created — stands verbatim as
> the rule attempt 3 actually ran under, and is not rewritten. The new rule
> governs this package's attempts and no others.

**Autonomous formal retry inside the package requires ALL of:** it can be
*confirmed* that no formal probe training has started; the failure is an ordinary
infrastructure failure whose cause is identified and addressed; frozen science,
input contracts and the decision rule are unchanged; the previous resource is
confirmed no longer billing; the remaining count and balance still fund a
complete attempt plus teardown; and the new attempt uses a new run identity and a
complete, valid one-use authorization chain.

**Stop and report** once the first probe has *started* training — finished or
not — or when it cannot be confirmed whether training started; on a real replay
mismatch; on an input-identity conflict that cannot be restored to the frozen
binding; on anything needing a protocol change; and on any complete, valid
GO / NO-GO / INCONCLUSIVE. **An `INCONCLUSIVE` is a result, not an engineering
failure**, and re-running one in pursuit of a GO is forbidden, as is splicing
probes across attempts, substituting a seed, or selectively retaining outputs.

**Instance policy lives in [`configs/experiments/phase_c1/authorization.json`](../../../../../configs/stages/stage-1/phase_c1/authorization.json)**
under `execution_package`, where the issuer reads the cap it refuses a
mis-stated grant against. None of it is in `src/aadistill`.

**Booked against this package so far: `$0.0000`.** Cumulative project spend is
unchanged at **`$267.8998`** — an approval is not a cost.

---

<!-- logs/budget/ledger.md lines 2108-2147 -->
## 2026-09-11 — C1 attempt 10: the frozen-asset gate, `$0.1177`

| what | cost | evidence |
| --- | --- | --- |
| C1 attempt 10: 13/13 pre-provider gates passed twice — once in a read-only pre-flight that did not invoke the launcher, again by the launcher itself — pod `kabazpl889i5u5` created at `$1.09/h`, 6.48 min, **INFRASTRUCTURE ABORT during SETUP at the frozen-asset gate**, `SETUP_RC=91`. No driver stage, no replay, no training, no evaluation, no decision | `$0.1177` | [`runs/phase_c1/attempt10/`](../runs/attempt10/) |

**Cumulative: `$267.8998` + `$0.1177` = `$268.0175` of the `$320.0000` cap.**
Package booked **`$0.1177`** of `$51.4425`; **1 of 3** formal attempts used.

```text
project   267.8998 + 0.1177 = 268.0175   of 320.0000, leaving 51.9825
package     0.0000 + 0.1177 =   0.1177   of  51.4425, leaving 51.3248
attempts                          1      of 3, leaving 2
next attempt worst case  268.0175 + 15.1475 = 283.1650  <= 320.0000
```

**One provider resource, one create call, zero redraws**, watchdog detached
before the create. Teardown confirmed **three** ways: the launcher's own report,
an independent read-only poll running out of band that recorded an empty
inventory at `10:14:08Z`, and the run manifest.

**The cause, and why it was not free.** The initialization cutover relocated two
of the scoring contract's six declared files, so the contract legitimately reads
`recovery_search_scoring@v3`; the verifier's compiled-in constants still asked
the pre-migration question, and the `--expect` flag that exists for exactly that
distinction was never passed. Attempt 9 ran three days before the migration
merged, so this setup gate had never been exercised post-migration. **The check
was fully decidable on the dev box and had no dev-box counterpart** — that is
why it was discovered on a billing pod, and it is now `frozen_assets_gate`, the
fourteenth pre-provider gate, running the same script against the same committed
expectation document.

**Retry is pre-authorized.** All six conditions hold: no formal probe training
started (the driver never ran), the cause is identified and repaired, frozen
science and the decision rule are untouched, the resource is confirmed gone, and
the count and balance fund a complete attempt. Attempt 11 uses a new run
identity and a fresh one-use chain.

---

<!-- logs/budget/ledger.md lines 2148-2189 -->
## 2026-09-11 — C1 attempt 11: the host never came up, `$0.2783`

| what | cost | evidence |
| --- | --- | --- |
| C1 attempt 11: 14/14 pre-provider gates passed twice, pod `udkapuemrwqcmt` created at `$1.09/h`, **PROVIDER ACQUISITION FAILURE — `no_endpoint`**. `starting` for 840 s, no TCP 22 mapping ever appeared, abandoned at the 15-minute bound. Setup never started, so no marker was reached at all | `$0.2783` | [`runs/phase_c1/attempt11/`](../runs/attempt11/) |

**Cumulative: `$268.0175` + `$0.2783` = `$268.2958` of the `$320.0000` cap.**
Package booked **`$0.3960`** of `$51.4425`; **2 of 3** formal attempts used.

```text
project   268.0175 + 0.2783 = 268.2958   of 320.0000, leaving 51.7042
package     0.1177 + 0.2783 =   0.3960   of  51.4425, leaving 51.0465
attempts                          2      of 3, leaving 1
last attempt worst case  268.2958 + 15.1475 = 283.4433  <= 320.0000
```

**One create call, one resource, zero redraws**, watchdog detached before the
create, teardown confirmed three ways. The independent out-of-band poll recorded
`runtime: null` at three consecutive five-minute ticks — corroboration that the
host never started, independent of anything the launcher reported.

**This is not a defect in this repository and no repair here prevents it.** The
15-minute abandonment is the documented rule working: `runtime: null` at 15
minutes means the host is not starting, and continuing to wait is continuing to
pay.

**What it exposes is structural.** C1 launches with `--host-draws 1` because the
grant permits exactly one provider resource. Every earlier session in this
project drew up to three, deleting a cold host and drawing again, because this
provider produces unreachable hosts often enough to plan for — continuation
attempt 2 burned all three draws on `HOST_COLD`, continuation attempt 1 spent 29
of 38 minutes on one, and micro-preflight attempt 4 lost `~$0.41` the same way.
Under the one-resource rule, a condition every other session treated as a
retryable draw consumes an entire formal attempt.

**Stopped rather than retried.** The package pre-authorizes a retry whose cause
has been *addressed*; this cause is identified but not addressable from here,
and relaunching unchanged would bet the last of three attempts on the same
lottery. That decision is the maintainer's.

---

<!-- logs/budget/ledger.md lines 2190-2227 -->
## 2026-09-11 — AMENDED: the attempt cap and the one-resource rule are withdrawn

The entry above ends with a decision the maintainer then took. Two constraints
were **withdrawn prospectively**:

* the **cap of three formal attempts**. There is no package-level limit on how
  many times the formal launcher may be invoked. Sessions are still numbered,
  recorded and ledgered one by one; what is gone is the ceiling on the count.
* the **one-provider-resource-per-invocation rule**. A session may take up to
  **three acquisition draws**, replacing a host that was created and never
  became usable — with **at most one billing resource at any instant**, every
  draw carrying its own pod id, cost, raw provider response and watchdog
  journal, and all of them sharing the session's single `$15.1475` ceiling.

**The money did not move.** `$51.4425` package, `$15.1475` per session,
`$6.0000` engineering, `$320.0000` cap, `$0.6577` reconciliation margin — all
unchanged. What changed is that **money, not a count, now bounds how many
sessions are possible.** At `$15.1475` worst case per session, the `$51.0465`
remaining funds three full-ceiling sessions and no more; a session that cannot
be funded end to end, including evidence recovery and teardown, does not start.

**Attempts 10 and 11 keep everything they ran under** — their costs, their
numbering, their one-resource authorizations and the counting in force at the
time. A withdrawal is prospective. It does not rewrite a record.

The amendment is `execution_package._attempts_amendment_2026_09_11b` in
`configs/experiments/phase_c1/authorization.json`, which is the source the
generator reads.

**One defect was named with it and is now closed.** The redraw path deleted a
pod, ignored the result and created the next one, treating a returned
subprocess as evidence that a resource had stopped billing.
`SessionRunner.release_and_confirm` now deletes and then *waits for the
provider* to report the resource not billing, and **aborts the session** rather
than create a second resource when that cannot be confirmed.

---

<!-- logs/budget/ledger.md lines 2228-2255 -->
## 2026-09-11 — C1 attempt 12: `$0.0000`, provider refused to create

| what | cost | evidence |
| --- | --- | --- |
| C1 attempt 12: 14/14 pre-provider gates passed twice — once in a read-only pre-flight that did not invoke the launcher, and again by the launcher. One create call, **refused**: *"There are no longer any instances available with the requested specifications."* No resource existed, nothing billed, nothing needed tearing down | `$0.0000` | [`runs/phase_c1/attempt12/`](../runs/attempt12/) |

**Cumulative unchanged: `$268.2958` of the `$320.0000` cap.** Package booked
unchanged at **`$0.3960`** of `$51.4425`.

```text
project   268.2958 + 0.0000 = 268.2958   of 320.0000, leaving 51.7042
package     0.3960 + 0.0000 =   0.3960   of  51.4425, leaving 51.0465
sessions worst case  268.2958 + 15.1475 = 283.4433  <= 320.0000
```

**Capacity, not configuration.** The quote was the accepted `$1.09/h` rate, the
gates all passed, and the request was simply not satisfiable at that moment.
Host draws do not help here: a draw replaces a host that was *created* and never
became usable, and creation itself was refused, so there was nothing to replace.
A create-attempt loop would sleep and ask the same market again, which is stock
chasing and is not authorized.

**Backing off at `$0` and choosing a better moment is the handling the package
permits.** A read-only capacity watch runs at `$0`; the next session is built
only when capacity exists, because the one-use chain is consumed at invocation
and should not be spent on a market that cannot serve it. Attempt 12's grant,
authorization and bundle are **consumed** and authorize nothing further.

<!-- logs/budget/ledger.md lines 2256-2282 -->
## 2026-09-13 — C1 attempts 13 and 14: `$0.0000` and `$0.3999`

| what | cost | evidence |
| --- | --- | --- |
| C1 attempt 13: the launcher refused inside `open_run`, before pricing and before any provider call. `_RUN_PREPARED` named two of the four artifacts the documented pre-launch sequence writes into a run, so the authorization the issuer had just placed there read as a dead launcher's residue. No quote, no resource, nothing billed | `$0.0000` | [`runs/phase_c1/attempt13/`](../runs/attempt13/) |
| C1 attempt 14: 14/14 pre-provider gates passed, pod `h9hs9l127w4x99` created at `$1.09/h`, 22.01 min, **INFRASTRUCTURE ABORT during SETUP at the pod CPU test gate**, `SETUP_RC=1`, 2 failed of 3892. Pod deleted, provider confirms gone, live check `ZERO_PODS`. No driver stage, no replay, no training, no evaluation, no decision | `$0.3999` | [`runs/phase_c1/attempt14/`](../runs/attempt14/) |

**Cumulative: `$268.6957` of the `$320.0000` cap.** Package booked
**`$0.7959`** of `$51.4425`.

```text
project   267.8998 + 0.7959 = 268.6957   of 320.0000, leaving 51.3043
package     0.3960 + 0.3999 =   0.7959   of  51.4425, leaving 50.6466
sessions worst case  268.6957 + 15.1475 = 283.8432  <= 320.0000
```

Recomputed from the components rather than carried forward: attempt10 `$0.1177`
+ attempt11 `$0.2783` + attempt12 `$0.0000` + attempt13 `$0.0000` + attempt14
`$0.3999`. Two full-ceiling sessions remain fundable from the formal allowance.

**Both attempts are pre-science.** Neither reached Stage G, neither trained a
probe, and neither produced or invalidated any scientific result. Attempt 13's
was an occupancy contract with no satisfiable ordering; attempt 14's was three
divergences between the dev box and a pod, all of them premises the dev box owns
— see the decision record of the same date. Both chains are **consumed** and
authorize nothing further.

<!-- logs/budget/ledger.md lines 2283-2305 -->
## 2026-09-13 — C1 attempt 15: `$0.0000`, refused by its own lineage gate

| what | cost | evidence |
| --- | --- | --- |
| C1 attempt 15: launch-bound sweep PASS in 8.7 s (11 passed / 0 skipped / 0 failed), authorization issued, bundle staged and uploaded, launcher invoked, **REFUSED at the first pre-provider gate**. The readiness record and the authorization were committed together, so two tracked paths differed from the authorized base where `session_commit_and_lineage` permits one. A live quote was read; nothing was created | `$0.0000` | [`runs/phase_c1/attempt15/`](../runs/attempt15/) |

**Cumulative unchanged: `$268.6957` of the `$320.0000` cap.** Package booked
unchanged at **`$0.7959`** of `$51.4425`.

```text
project   268.6957 + 0.0000 = 268.6957   of 320.0000, leaving 51.3043
package     0.7959 + 0.0000 =   0.7959   of  51.4425, leaving 50.6466
sessions worst case  268.6957 + 15.1475 = 283.8432  <= 320.0000
```

**The gate was right and the ordering was mine.** The execution preregistration
has specified the sequence since it was written — commit only the record, issue,
commit only the authorization — and the issuer's clean-tree check was opt-in.
It is the default now: `--require-clean` became `--allow-dirty`. A safety
property that must be remembered is in the wrong position.

Attempt 15's chain is **consumed** and authorizes nothing further.

<!-- logs/budget/ledger.md lines 2306-2334 -->
## 2026-09-13 — C1 attempt 16: the driver ran, and stage D found an empty registry, `$0.4333`

| what | cost | evidence |
| --- | --- | --- |
| C1 attempt 16: 14/14 pre-provider gates, pod `9jhjbu4i67wb9k` at `$1.09/h`, setup complete with a **4-second** CPU gate (982 s on attempt 14), driver detached, stages B and C passed, **STAGE D FAILED** — `no architecture adapter registered for family 'qwen3'; registered: []`. Artifacts collected, pod deleted, provider confirms gone. No replay comparison, no training, no evaluation, no decision | `$0.4333` | [`runs/phase_c1/attempt16/`](../runs/attempt16/) |

**Cumulative: `$269.1290` of the `$320.0000` cap.** Package booked **`$1.2292`**
of `$51.4425`.

```text
project   267.8998 + 1.2292 = 269.1290   of 320.0000, leaving 50.8710
package     0.7959 + 0.4333 =   1.2292   of  51.4425, leaving 50.2133
sessions worst case  269.1290 + 15.1475 = 284.2765  <= 320.0000
```

**The furthest a C1 driver has reached since attempt 9**, and the first pod ever
to run the `tests/c1_preflight/` selection: the CPU gate that cost attempt 14 its
session took four seconds here.

Registration stopped being an import side effect when the adapter registry became
something a caller builds. Every other driver picked up the explicit call and
this one did not — invisible to the suite by construction, because a
process-default registry is empty in a fresh process and full in any pytest
session where another test registered it. The preflight now imports the driver in
a subprocess and resolves the adapter; mutating the fix away reproduces attempt
16's exact error.

Attempt 16's chain is **consumed** and authorizes nothing further.

<!-- logs/budget/ledger.md lines 2335-2362 -->
## 2026-09-13 — C1 attempt 17: six probes trained, zero measured, `$11.1866`

| what | cost | evidence |
| --- | --- | --- |
| C1 attempt 17: 14/14 gates, pod `3fjnnnftllfzya` at `$1.09/h` for 615.8 min. **Both replay gates PASSED** (parent 36.2 min, incumbent 22 s), both arms materialized, **all six formal probes trained** (~90 min each), then **STAGE H FAILED** in the confirmation evaluation before generating a single sample: `apply_chat_template` was handed the battery's `tools` field as a JSON string. No sample generated, none scored, no decision | `$11.1866` | [`runs/phase_c1/attempt17/`](../runs/attempt17/) |

**Cumulative: `$280.3156` of the `$320.0000` cap.** Package booked **`$12.4158`**
of `$51.4425`.

```text
project   267.8998 + 12.4158 = 280.3156   of 320.0000, leaving 39.6844
package     1.2292 + 11.1866 =  12.4158   of  51.4425, leaving 39.0267
```

**Two full-ceiling sessions still fit the formal allowance** (`$33.0267`
remaining), and one full re-run is priced at about `$13.4`.

**What the money bought.** A second independent confirmation that the frozen
fixed path replays both pinned digests. Six trained probes — whose weights are
**gone**: the FAILED artifact spec collects evidence rather than checkpoints, and
the pod is deleted. And the diagnosis of a renderer split that no gate could see:
`battery_render.py` parses the `tools` string (line 191) and `uncapped_eval.py`
does not, so the renderer-parity gate reported 7/7 PASS about the scoring path
while the generation path could not render a single tool prompt.

**Nothing was measured, so nothing can be biased by a re-run** — but the decision
to re-run is the maintainer's. Attempt 17's chain is **consumed**.

<!-- logs/budget/ledger.md lines 2363-2379 -->
## 2026-09-14 — attempt 18 approved; no spend yet

No cost. Recorded here because the package's session count moves: attempt 18 is
the ninth formal session and the first authorized by an explicit maintainer
decision to re-execute after a zero-measurement failure.

```text
project   267.8998 + 12.4158 = 280.3156   of 320.0000, leaving 39.6844
package     12.4158                        of  51.4425, leaving 39.0267
formal                                     of  45.4425, leaving 33.0267
sessions worst case  280.3156 + 15.1475 = 295.4631  <= 320.0000
```

Two full-ceiling sessions still fit the formal allowance. Attempt 18 is a fresh
complete execution of the unchanged frozen protocol; attempt 17's probes are
gone and are not reused.

<!-- logs/budget/ledger.md lines 2380-2407 -->
## 2026-09-14 — C1 attempt 18: COMPLETE, verdict GO, `$10.2018`

| what | cost | evidence |
| --- | --- | --- |
| C1 attempt 18: 14/14 gates, pod `ygtjrobs456cb5` at `$1.09/h` for 561.6 min. **Both replay gates PASSED**, both arms materialized, **all six probes trained** (61.8 min mean), **all six evaluated** on the frozen battery (26.4 min mean), frozen Stage-I decision returned. `ALL_DONE`, `LAUNCHER_EXIT=0`, 164 artifacts collected, pod deleted, provider confirms gone | `$10.2018` | [`runs/phase_c1/attempt18/`](../runs/attempt18/) |

**Cumulative: `$290.5174` of the `$320.0000` cap.** Package booked **`$22.6176`**
of `$51.4425`.

```text
project   267.8998 + 22.6176 = 290.5174   of 320.0000, leaving 29.4826
package     12.4158 + 10.2018 =  22.6176   of  51.4425, leaving 28.8249
formal                                       of  45.4425, leaving 22.8249
```

**ONE full-ceiling session now fits the formal allowance**, down from two. The
run came in `$3.24` under its own planning floor of `$13.4401`.

**The round is ended by a verdict**, not by a budget. Nothing further is
prepared and no further attempt is authorized.

Two defects this run exposed, neither affecting the result and neither repaired:
the probe-durability mechanism preserved **none** of the six probes — every
upload refused for *"Private repository storage limit reached"*, 2.22 GiB each —
and the relay stream copy of `c1_evidence.json` arrived corrupted while the
store copy was intact. The first needs relay capacity, which is a resource
decision. Both are written up in the closeout.

