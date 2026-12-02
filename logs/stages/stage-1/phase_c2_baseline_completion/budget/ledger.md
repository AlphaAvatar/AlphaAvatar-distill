# phase_c2_baseline_completion: budget ledger (historical entries)

Moved here on 2026-12-02 from the project-wide `logs/budget/ledger.md` (sha256 `3148310ff089ae28bcd510e1a5d4a2a67a2b6d07537b495a03ebac35e47f7e6a` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
Costs are no longer kept here by hand: a run's cost is its own `closeout/outcome.json`; a grant's envelope and the project position are derived (`logs/budget.md`).

<!-- logs/budget/ledger.md lines 2524-2558 -->
## 2026-09-17 — C2 baseline completion attempts 5 and 6: two $0-and-$0.04 pre-measurement aborts

| what | cost | evidence |
| --- | --- | --- |
| Baseline completion attempt 5: complete verified chain — grant, launch_bound readiness (12/0/0), authorization, bundle round-trip — and the launcher died in its FIRST statement. `claim_output_root` was passed the stage id positionally where the signature takes `outputs` as a keyword. No gate ran, no price was queried, **no provider resource was created**. The chain was consumed at zero cost because the grant's one-use rule counts the invocation | `$0.0000` | [`runs/attempt5/`](../runs/attempt5/) |
| Baseline completion attempt 6: **10/10 `$0` gates passed**, pod `v0h4f5at4112g2` at `$1.09/h` for 2.27 min. Setup reached `TEACHER_READY` and then refused at **`ROPE_OK`**: the step globs `artifacts/stage1/*/checkpoint/config.json` and this session stages no checkpoint — it rebuilds B on the pod. `SETUP_RC=1`, no driver stage, **no B rebuild and no measurement**. Pod deleted, provider confirms gone | `$0.0412` | [`runs/attempt6/`](../runs/attempt6/) |

**Cumulative: `$296.8597` of the `$320.0000` cap.**

```text
project      296.8185 + 0.0412 = 296.8597   of 320.0000, leaving 23.1403
sub-envelope   0.0000 + 0.0412 =   0.0412   of 2.3900, leaving 2.3488
```

Both failures are the same class and it is the one this project keeps paying
for: **an inherited declaration rather than an inherited need.** Attempt 5 made
four calls into proven run-layout machinery shaped by what the session wanted
rather than by what the functions require. Attempt 6 declared `ROPE_OK` because
Search-1's marker list declares it, without asking what the step looks at — and
the step looks for a staged student checkpoint, which this session deliberately
does not stage. C1 attempt 2 died on that same line for `$0.1013`.

The repair does not simply drop the marker. The risk the step guards is worse
here than for a staged checkpoint: `transformers` 4.x reads the flat
`rope_theta` where 5.x records the nested one, and the two disagree by 500×, so
a loader taking the wrong field would give B a different positional basis and a
silently wrong `state_eval` — the one number the session exists to produce. The
guard therefore **moved to where the artifact exists**: onto the rebuilt B, in
the interpreter that measures it, after materialization and before the
measurement, through the same helpers the setup step uses. Its reading is
carried into the durable measurement block.

**Both authorized formal sessions are now consumed.** Money remains inside the
sub-envelope; permission does not. This closes at a report.

<!-- logs/budget/ledger.md lines 2559-2603 -->
## 2026-09-16 — C2 baseline completion attempt 7: the orchestrator died and the pod outlived it, `$0.0621`

| what | cost | evidence |
| --- | --- | --- |
| Baseline completion attempt 7: **10/10 `$0` gates passed twice** — once driven directly through the real `spec()` and the real issued authorization *without* invoking the launcher, then again inside it. Pod `e2abgfw36davun` at `$1.09/h`. Created 13:10:28Z, SSH reachable at 13:12:17Z, and the **launcher process was killed at ~13:12:2x** — 2.0 min after it started. Setup never ran; the session record's `stages` block is empty. **No B rebuild and no measurement.** Pod deleted, GraphQL returns `pod(...) = null` and the account-wide list returns `[]` | `$0.0621` | [`runs/attempt7/`](../runs/attempt7/) |

**Cumulative: `$296.9218` of the `$320.0000` cap.**

```text
project      296.8597 + 0.0621 = 296.9218   of 320.0000, leaving 23.0782
envelope       0.0412 + 0.0621 =   0.1033   of 2.3900, leaving 2.2867
```

`3.42` min is an **upper bound**: creation is exact from the session timeline,
termination is bounded above by the independent confirmation, so the figure is
conservative rather than measured to the second.

**This one was not the repository's fault, and saying otherwise would hide the
actual defect.** Every gate passed, the live price sat exactly on the `$1.09/h`
boundary, the bundle round-tripped to the authorized commit, the pod came up and
SSH answered. The launcher was started from inside a single agent tool call that
also contained a foreground `sleep`, which that harness blocks; the call ran to
its 2-minute timeout and was killed, and the kill took the whole process tree —
`setsid`-detached launcher included.

**The backstop was inside the tree it was supposed to survive.** The watchdog
journals every minute and has exactly two entries, `13:10:28Z` and `13:11:29Z`.
It died with the launcher, so the recorded `65.78`-minute hard-terminate could
never have fired, and this project has never once observed the provider's own
`--terminate-after` fire. Nothing but an explicit check would have stopped the
pod billing.

`setsid` defeats a process-*group* signal. It does not defeat a supervisor that
walks descendants. The operational note in this repository already said `setsid`
is not sufficient; the half of it that mattered was the other half — **never
depend on the start channel, confirm the job out of band.** Attempt 8 starts the
launcher inside a `tmux` server, which is not a descendant of the call that
starts it, and the starting call returns immediately.

No repository code was changed, no gate was added and no rehearsal layer was
built: the six frozen scientific identities and the completion closure
`bb3aa38a` over 92 files are byte-identical to what attempt 7 was authorized
against. A `$1.1950` ceiling still fits the envelope, so attempt 8 continues
automatically under the 2026-09-16 money rule.

<!-- logs/budget/ledger.md lines 2604-2643 -->
## 2026-09-16 — C2 baseline completion attempt 8: COMPLETE, B measured, B→C computed, `$0.5872`

| what | cost | evidence |
| --- | --- | --- |
| Baseline completion attempt 8: **10/10 `$0` gates passed twice**, pod `9s9pw0c8873y5g` on an L40S at `$1.09/h` for 32.32 min. `SETUP_RC=0`, driver detached and confirmed by descriptor probe, both authorized stages passed. B was **rebuilt to its expected digest `53e30566…`**, measured **once** on the frozen `state_eval@v1` suite, and the preregistered B→C comparison was computed against the five frozen candidate measurements. Pod deleted behind its teardown gate; GraphQL confirms `pod(...) = null` and the account-wide list returns `[]` | `$0.5872` | [`runs/attempt8/`](../runs/attempt8/) |

**Cumulative: `$297.5090` of the `$320.0000` cap.**

```text
project      296.9218 + 0.5872 = 297.5090   of 320.0000, leaving 22.4910
envelope       0.1033 + 0.5872 =   0.6905   of 2.3900, leaving 1.6995
```

The session finished at **49% of its `$1.1950` ceiling** and 81% of its
`$0.7212` expected cost, on the pricing derived from attempt 4's own telemetry
rather than from the reserve that failed. Every figure above is derived from the
run closeouts by `derive_budget.py`; none is restated by hand.

**What the money bought.** The verdict is
`CANDIDATE_IN_A_BETTER_FRONT_THAN_BASELINE`: front 0 holds four candidates, B
sits in front 1 with one, B is dominated on all three ranked objectives by two
candidates and dominates none. The smallest B↔C margin is `0.395971`, ~50× the
`0.007782` disclosure threshold, so `numerical_sensitivity` is `NOT_FLAGGED` —
which is **not** a determinism claim, since cross-session variance remains
unmeasured. It is **cheap-metric hypothesis generation**, not behavioural
evidence.

**The three cheap aborts that preceded it cost `$0.1033` together** and each one
closed a real line: attempt 5 four run-layout call sites, attempt 6 the inherited
`ROPE_OK` declaration, attempt 7 an agent orchestration error. The `ROPE_OK`
repair then **executed** here — on the rebuilt B, in the measuring interpreter,
before the one `state_eval` — reading stored `5000000.0` against runtime
`5000000.2415` under `transformers 5.13.1`.

**The durability boundary has inverted.** The measurement was persisted the
instant it existed, before any post-processing. No GPU remeasurement of B, no
second `state_eval`, no Search-2 and no behavioural confirmation without a new
maintainer decision. `$1.6995` remains inside the envelope and is not
permission.

