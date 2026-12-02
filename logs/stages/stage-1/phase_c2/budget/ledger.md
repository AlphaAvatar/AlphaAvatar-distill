# phase_c2: budget ledger (historical entries)

Moved here on 2026-12-02 from the project-wide `logs/budget/ledger.md` (sha256 `3148310ff089ae28bcd510e1a5d4a2a67a2b6d07537b495a03ebac35e47f7e6a` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
Costs are no longer kept here by hand: a run's cost is its own `closeout/outcome.json`; a grant's envelope and the project position are derived (`logs/budget.md`).

<!-- logs/budget/ledger.md lines 2408-2436 -->
## 2026-09-16 — C2 attempt 2: ABORTED AT SETUP, no science, `$0.0552`

| what | cost | evidence |
| --- | --- | --- |
| Phase-C2 Search-1 attempt 2: **8/8 `$0` pre-provider gates passed**, pod `o1omuvih3yb13k` at `$1.09/h` for 3.04 min. Setup reached `TRAIN_ENV` and then **refused at the frozen-asset gate**: `SETUP_RC=91`, `MARKER:FROZEN_ASSETS_FAILED`. **No driver stage, no beam level, nothing trained, nothing measured.** Pod deleted, provider confirms gone | `$0.0552` | [`runs/phase_c2/attempt2/`](../runs/attempt2/) |

**Cumulative: `$290.5726` of the `$320.0000` cap.**

```text
project   290.5174 + 0.0552 = 290.5726   of 320.0000, leaving 29.4274
```

The C2 session declared no `SESSION_FROZEN_EXPECT`, and the shared setup script
treats that as *"ask the historical question against the verifier's compiled-in
constants"* rather than as *"skip"*. Those constants are the pre-cutover C1 set,
so the gate demanded `artifacts/stage3/recovery_search_v2` — an asset C2 neither
stages nor needs — and `recovery_search_scoring@v2`, while the migrated tree
legitimately reads `@v3`. The script's own comment records that C1 attempt 10
died here for `$0.1177` for exactly this reason and that C1 fixed it by naming
its own expectation document.

**The one-use chain is consumed** — `consumed_when` counts the launcher
invocation, spend or no spend — so no part of it is reused. Repairing this needs
a source and config change inside the C2 executable closure, which moves
`c2_harness_digest` away from the approved `5a466062…` and therefore
invalidates the approved identity, the launch-bound readiness record and the
authorization. That is a new maintainer decision, so the attempt is torn down,
reconciled and STOPPED for review rather than repaired and relaunched.

<!-- logs/budget/ledger.md lines 2437-2483 -->
## 2026-09-16 — C2 attempt 3: ABORTED IN STAGE A, no science, `$0.1674`

| what | cost | evidence |
| --- | --- | --- |
| Phase-C2 Search-1 attempt 3: **9/9 `$0` pre-provider gates passed** (the new `frozen_assets_gate` among them), pod `o9m4onsnaxrjp4` at `$1.09/h` for 9.21 min. Setup **passed in 2m33s** — the attempt-2 repair confirmed on real hardware: the frozen-asset step verified C2's own expectation and the vLLM environment was never built. The driver detached and **died one second after `DRIVER_START`, in stage `bind_identities`**: `no calibration profile 'calib.domain_balanced@v1'; registered: []`. **No beam level, nothing trained, nothing measured.** Pod deleted, provider confirms gone | `$0.1674` | [`runs/phase_c2/attempt3/`](../runs/attempt3/) |

**Cumulative: `$290.7400` of the `$320.0000` cap.**

```text
project   290.5726 + 0.1674 = 290.7400   of 320.0000, leaving 29.2600
campaign    0.0552 + 0.1674 =   0.2226   of 16.2000 (absolute ceiling 306.7174)
next formal 0.2226 + 15.0446 =  15.2672  <= 16.2000, so a complete attempt still fits
```

The four calibration mixtures are **data**: they live in
`configs/calibration/profiles.json`, nothing in `src/aadistill` names them, and
`scripts/experiments/calibration.py` is the application bootstrap that loads
them. The C2 driver imported that bootstrap inside **stage B** while **stage A**
already called `get_profile`, so stage A met an empty registry. Every other
driver imports it at module scope.

No `$0` test could see it: `tests/conftest.py` imports the bootstrap, the
registry is process-global, and so it is full in every pytest process. The empty
registry exists only in a fresh interpreter — which is what a pod runs.

The abort also exposed two defects in the failure path itself, both of which
would have outlived this attempt. Both C2 artifact specs declared
`"lifecycle": "best_effort"`, which is not a lifecycle; the document was
unloadable, so the collector exited 1 and no manifest existed. **The same word
sat in the success spec**, where a completed ten-hour Search-1 would have
produced no manifest, failed the teardown gate and held a `$1.09/h` pod until
the 828-minute watchdog. And with no manifest, a session that declares no event
streams cannot satisfy the emergency gate's naming rule, so the launcher raised
`ArtifactError` mid-teardown and reported that instead of the real failure.

Teardown was nevertheless correct and confirmed: pod deleted at 9.2 min,
`provider_confirms_gone: true`, and an independent read-only query returned
`ZERO_PODS` with `pod(o9m4onsnaxrjp4) = null`.

Under the maintainer campaign decision of 2026-09-16 this is an **ordinary
pre-science engineering failure**: it ended before the beam search, so there is
no measurement to retry. Repaired, regressed and continued automatically under a
fresh attempt identity and a fresh complete governance chain. Engineering GPU
validation remains `$0.0000` of its `$0.25` allowance — the `$0` route answers
the question completely, because the real stage A now executes in a fresh
interpreter off-pod and verifies the frozen B spec `3a233a90…`.

<!-- logs/budget/ledger.md lines 2484-2523 -->
## 2026-09-16 — C2 attempt 4: the search completed, the baseline rebuild did not, `$6.0785`

| what | cost | evidence |
| --- | --- | --- |
| Phase-C2 Search-1 attempt 4: 9/9 `$0` gates, setup in 3m13s, stage A passed one second into the driver — the attempt-3 repair confirmed on real hardware. **The beam search RAN TO COMPLETION**: 4 h 56 min against a 635.96 min envelope, 7 complete leaves, 5 committed to `stage1_selection.json` at 00:00:17Z. The **conditional baseline rebuild then hit its 27.66 min allowance** inside `depth.causal_kl_greedy_v1` at round 5 candidate 26/31, 196 evaluations in. No `c2_baseline_comparison.json`, so **Search-1 is INCOMPLETE**. Pod deleted at 334.6 min, provider confirms gone, all 7 artifacts collected with `missing: []` | `$6.0785` | [`runs/phase_c2/attempt4/`](../runs/attempt4/) |

**Cumulative: `$296.8185` of the `$320.0000` cap.**

```text
project   290.7400 + 6.0785 = 296.8185   of 320.0000, leaving 23.1815
campaign    0.2226 + 6.0785 =   6.3011   of 16.2000 (absolute ceiling 306.7174)
next formal 6.3011 + 15.0446 =  21.3457  >  16.2000 — a complete attempt NO LONGER FITS
```

Spend was never the constraint: the session ended at 40.4% of its `$15.0446`
ceiling. What bound it was the 27.665-minute rebuild reserve.

The frozen C1 treatment path's first operator is `depth.causal_kl_greedy_v1`,
which runs its own greedy layer search — 31 candidates per round at the observed
7.05 evaluations/min. This repository's own Phase-B measurements put a DEPTH
expansion at roughly 32 min on an L40S, so a 27.665-minute reserve could not
fund the path's first operator, let alone the remaining three. **The rebuild was
unfundable as specified before the session started.** Nothing crashed: the
deadline mechanism stopped the work rather than running to the cost backstop,
which is exactly its purpose.

**Two independent stop conditions hold.** Formal measurement began — the beam
search completed and committed a ranking — so no autonomous retry is
authorized. And the campaign envelope can no longer fund a complete formal
attempt at the unchanged ceiling. Every candidate repair for the actual cause
would change a frozen runtime envelope, the pricing record, or the B-identity
mechanism, all of which are maintainer decisions.

The searched checkpoint weights went with the pod, which is by design: Search-1
declares no off-pod products and the private large-artifact backend has no
capacity. The loss is bounded — the search is deterministic under seed
`20260815` and the recorded config hash, and every selected leaf's
`artifact_digest` and single-shard sha256 is recorded, so a state can be
re-derived and proven identical.

<!-- logs/budget/ledger.md lines 2644-2685 -->
## 2026-09-17 — APPROVED: the project cumulative cap raised to `$370.0000`

**An accounting envelope, not a spend authorization.**

```text
cumulative spend                        297.5090   (unchanged; nothing was spent)
project cap              320.0000  ->   370.0000   +50.0000
project remaining         22.4910  ->    72.4910
```

Granted on the maintainer decision closing the Phase-C2 preparation round, so
that the accepted C2 chain fits inside the project's accounting bound:

```text
full joint search, standing beam 6   expected 16.0998   ceiling 33.1827
behavioural selection, 12 probes     expected 20.6926   ceiling 29.8788
complete C2 chain                    expected 36.7924   ceiling 63.0615
headroom after the chain                                  9.4295
```

**What did NOT move.** C1's execution-package allowances are untouched —
`$22.8249` formal, `$6.0000` engineering, `$28.8249` package — and the four
limits continue to bind separately. The headroom is **not transferable** to C3,
C4 or any unrelated experiment.

**What this does not buy.** Neither C2 session is authorized. The search still
owes a launcher, a grant, a launch-bound readiness record, a one-use
authorization, a derived executable closure, a staged bundle **and** a bounded
real-GPU engineering validation of the CUDA/device/BF16/materialization
integration the CPU toy execution cannot reach. The behavioural session is
additionally bound to a Top-5 that does not exist yet and needs its own
authorization. Remaining money is not permission.

**The `$33.1827` is planning evidence.** It rests on a quoted `$1.09/h` L40S
securePrice and must be re-quoted live immediately before authorization, with
the ceiling re-derived if the rate has moved. Beam width 6 is the standing
design and is **not** narrowed to absorb a price change.

The cap is owned by `configs/experiments/phase_c1/authorization.json ::
accepted_pricing.cumulative_cap_usd`, which `derive_budget.py` reads; every
figure above is derived from there and from the run closeouts, not restated.

