# continuation_b: budget ledger (historical entries)

Moved here on 2026-12-02 from the project-wide `logs/budget/ledger.md` (sha256 `3148310ff089ae28bcd510e1a5d4a2a67a2b6d07537b495a03ebac35e47f7e6a` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
Costs are no longer kept here by hand: a run's cost is its own `closeout/outcome.json`; a grant's envelope and the project position are derived (`logs/budget.md`).

<!-- logs/budget/ledger.md lines 1231-1265 -->
## 2026-08-29 — Behavioural continuation attempt 1: $0.2513, aborted at the pod test gate

```
cumulative spend before                                      $260.0550
continuation attempt 1 (pod nuitz0ketxukpm, 15.2 min, L40S)  $  0.2513
cumulative spend after                                       $260.3063
authorized cumulative cap                                    $283.7600
remaining headroom                                           $ 23.4537
continuation session hard ceiling                            $  8.0691
```

**No scientific stage ran.** Setup reached `VLLM_READY`, `TEACHER_READY` and
`ROPE_OK`, then the CPU test gate returned **4 failed / 2300 passed / 95
skipped** and the session aborted before any probe was bought. Pod deleted at
16:20:25Z; provider confirms gone, `billing: false`. The authorization
`autoinit.continuation_b.20260829T153538Z` is **consumed**.

**The gate caught a real missing input, not a flaky test.** The continuation
launcher declares
`relay_inputs=(*CANONICAL_INIT, *RECOVERY_LADDER, *continuation_inputs())` and
`local_assets=PHASE_A_LOCAL_ASSETS`, so it stages **neither calibration
mixture**: `CALIBRATION_V1` (relay → `artifacts/stage1/e8_calibration_v1/`) and
`CALIBRATION_V2_LOCAL` (dev-box → `artifacts/stage1/reasoning_heavy_v2/`) are
both Phase B's and both were dropped. The session binds both calibration
identities in its authorization and preregistration while never staging the
bytes — and `calib.domain_balanced@v1` is the fixed distribution every probe is
measured under, so this would have failed later at far greater cost.

Reproduced at **$0** afterwards by hiding both directories and re-running the
pod's exact ignore set: the same four tests fail, and only those four. Record:
[`autoinit_continuation_b_attempt1.json`](../analyses/autoinit_continuation_b_attempt1.json).

Headroom `$23.4537` still covers one `$8.0691` continuation, but the grant
explicitly excludes a second attempt, so one needs a maintainer decision.

<!-- logs/budget/ledger.md lines 1266-1300 -->
## 2026-08-29 — Behavioural continuation attempt 2: $0.3146, aborted at driver stage 0

```
cumulative spend before                                      $260.3063
continuation attempt 2 (pod ew2ykjczuex87i, 19.1 min, L40S)  $  0.3146
cumulative spend after                                       $260.6209
authorized cumulative cap                                    $283.7600
remaining headroom                                           $ 23.1391
continuation session hard ceiling                            $  8.0691
```

**Further than attempt 1, and still no scientific stage.** The attempt-1 repair
worked: the CPU test gate **passed**, `SETUP_RC=0`, `AUTHORIZATION_OK` and
`SETUP_DONE` were reached, and the driver detached and was confirmed by
descriptor probe. Three minutes later `stage_bind` raised

```
AttributeError: 'PhaseAAuthorization' object has no attribute 'require_evidence'
```

`ContinuationDriver` never overrides `PhaseADriver`'s `AUTHORIZATION_TYPE` /
`AUTHORIZATION_PATH`, so on the pod it loaded the committed **Phase-A**
authorization instead of its own. It is the only `PhaseADriver` subclass that
sets neither; Phase B and the recovery continuation both do. The seam's own
comment names this subclass as the reason it exists.

The artifact archive was collected (9 files, 4 classes), the teardown gate
allowed, the pod deleted at 20:53:51Z and the provider confirms gone and not
billing. The authorization `autoinit.continuation_b.20260829T194657Z` is
**consumed**.

Behavioural-continuation attempts now total **$0.5659** and have bought no
science. Record:
[`autoinit_continuation_b_attempt2.json`](../analyses/autoinit_continuation_b_attempt2.json).

<!-- logs/budget/ledger.md lines 1301-1345 -->
## 2026-08-30 — Behavioural continuation attempt 3: $0.2275, stage 0 PASSED, stage 1 failed

```
cumulative spend before                                      $260.6209
continuation attempt 3 (pod qbfqbp3y6hq8iu, 13.8 min, L40S)  $  0.2275
cumulative spend after                                       $260.8484
authorized cumulative cap                                    $283.7600
remaining headroom                                           $ 22.9116
continuation session hard ceiling                            $  8.0691
```

**The furthest any continuation attempt has reached, and the first to pass a
scientific stage.** All 7 pre-provider gates passed including
`session_commit_and_lineage`; setup completed; the driver loaded its own
`ContinuationAuthorization`; and **stage 0 PASSED** — every cited identity bound,
the collapsed universe `e94f15d2e648` and Stage-1 selection `84fd64968519`
verified, the evaluation protocol attested (interval `0.011695`, floor `0.3000`),
and all **eleven** probe journals imported. The attempt-2 constructor defect is
hardware-closed.

Stage 1 then refused, in the same second:

```
85bde4ded2c31953f802e39cf2252c87 is an ADVANCING finalist but is not staged at
/home/ecs-user/aad-artifacts/autoinit/phase_a/85bde4ded2c31953f802e39cf2252c87
```

**A dev-box path used on the pod.** `build_finalist_states` resolves each
finalist as `Path(c.checkpoint_path)`, and `checkpoint_path` comes from the
frozen identity-collapse amendment, which records dev-box absolute paths. The
launcher stages the finalists at `artifacts/autoinit/phase_a_selected/<state_id>`
— which is exactly what `autoinit_phase_b_driver.py` already resolves against
(`STAGED_FINALISTS / canonical_id`, lines 110 and 362). The amendment must
**not** move: its hash `df413bd99119dab7` is bound by the authorization and the
preregistration, and its dev-box paths are correct for the machine holding those
bytes. The repair belongs in the driver.

Twenty artifacts across six classes were collected, the teardown gate allowed,
the pod deleted at 09:30:28Z and the provider confirms gone and not billing. The
authorization `autoinit.continuation_b.20260830T091529Z` is **consumed**.

Behavioural-continuation attempts now total **$0.7934** and have bought no
probe. Record:
[`autoinit_continuation_b_attempt3.json`](../analyses/autoinit_continuation_b_attempt3.json).

<!-- logs/budget/ledger.md lines 1346-1373 -->
## 2026-08-30 — Behavioural continuation attempt 4: $1.4680, COMPLETE and RESOLVED

```
cumulative spend before                                      $260.8484
continuation attempt 4 (pod hyvp7dw3zkb1zk, 89.0 min, L40S)  $  1.4680
cumulative spend after                                       $262.3164
authorized cumulative cap                                    $283.7600
remaining headroom                                           $ 21.4436
continuation session hard ceiling                            $  8.0691
```

**`ALL_DONE`.** The first behavioural-continuation session to buy a probe and
reach a terminal scientific result. All 7 pre-provider gates passed, setup and
the CPU test gate passed, stage 0 bound every cited identity, stage 3 trained and
evaluated **one** probe — `autoinit.v1.phase_a.rung2.fe9683e6a9c7.sb`, the single
mandatory missing observation — and the frozen selector resolved at the pooled
`sa+sb` stage, so **no `sc` was bought**.

Came in at **$1.4680 against the $8.0691 ceiling** and well under the $4.32
expectation, because only one of the three priced probes was needed. 44 artifacts
across 16 classes collected, teardown gate `allowed=True failed=None`, pod deleted
13:16:42Z, provider confirms gone and not billing.

Behavioural-continuation attempts total **$2.2614** across four launches; the
three that bought nothing cost `$0.7934` between them and each closed a distinct
defect. Record:
[`autoinit_continuation_b_attempt4.json`](../analyses/autoinit_continuation_b_attempt4.json).

<!-- logs/budget/ledger.md lines 1374-1406 -->
## 2026-08-30 — Behavioural continuation attempt 5: $1.5433, PHASE B RESOLVED

```
cumulative spend before                                      $262.3164
continuation attempt 5 (pod skoh6l6wmmwxce, 93.5 min, L40S)  $  1.5433
cumulative spend after                                       $263.8597
authorized cumulative cap                                    $283.7600
remaining headroom                                           $ 19.9003
continuation session hard ceiling                            $  5.4784
```

**Phase B is closed.** All 8 pre-provider gates passed; the pod independently
recomputed the corrected rung-2 decision and reproduced it exactly
(`11/340`, `9/340`, `3/340` → `tie_pending`, candidates
`{fe9683e6a9c7, 85bde4ded2c3}`); stage 4 then bought **exactly one** probe,
`autoinit.v1.phase_a.rung3.fe9683e6a9c7.sc`, and stage 5 resolved.

**Winner `fe9683e6a9c7`**, not the control, `tie_break_ran: true`, report
`8c8842b84fe85cec`. Final pooled `sa+sb+sc`: `16/510 = 0.031373` against
`10/510 = 0.019608`; the control stays at `3/340 = 0.008824` because it is
outside the interval and correctly never advanced.

**The margin clears by `0.000070`** — `0.011765` against an interval of
`0.011695`. One correct answer is `1/510 = 0.001961`, so the separation is about
**3.6% of a single correct sample**. The frozen rule was applied exactly as
preregistered; the result is what it returns, and it is not a comfortable
separation.

Came in at `$1.5433` against the `$5.4784` ceiling. Behavioural-continuation
attempts total **$3.8047** across five launches; the three that bought nothing
cost `$0.7934` and each closed a distinct defect. Record:
[`autoinit_continuation_b_attempt5.json`](../analyses/autoinit_continuation_b_attempt5.json).

