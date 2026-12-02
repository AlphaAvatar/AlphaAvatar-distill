# phase_b: budget ledger (historical entries)

Moved here on 2026-12-02 from the project-wide `logs/budget/ledger.md` (sha256 `3148310ff089ae28bcd510e1a5d4a2a67a2b6d07537b495a03ebac35e47f7e6a` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
Costs are no longer kept here by hand: a run's cost is its own `closeout/outcome.json`; a grant's envelope and the project position are derived (`logs/budget.md`).

<!-- logs/budget/ledger.md lines 927-955 -->
## 2026-08-27 — cumulative cap raised to $256.84 for ONE Phase-B execution

```
previous cumulative actual spend                             $230.0350
previous authorized cumulative cap                           $234.00
NEW authorized cumulative cap                                $256.8400
newly approved headroom                                      $ 26.8050
Phase-B SINGLE-SESSION hard ceiling                          $ 26.8049
Phase-B planning floor (NOT an expected spend)               $ 13.0800
```

**APPROVED by the maintainer**, in their own words: "Increase the
AlphaAvatar-distill cumulative budget cap from **$234.00 to $256.84**." The
reviewer's verdict on the same message: Phase-B science GO, Phase-B
implementation/readiness GO, cumulative increase APPROVED, and one Phase-B paid
execution authorized to prepare and launch subject to the frozen fail-closed
gates.

**The $0.0001 difference is deliberate.** `$256.8400 - $230.0350 = $26.8050`,
while the frozen single-session ceiling is `$26.8049`. The rounding margin
belongs to the **cumulative** cap; it does not enlarge the session ceiling, and
`PhaseBAuthorization.require_within_cap` is issued against `$26.8049`.

**`$13.0800` is a planning floor, not an expected spend.** No expected-value
assumption over survivor identity or tie-break probability is defined anywhere.

**Unused headroom is not authorization.** Whatever Phase B does not spend funds
nothing else; a later experiment needs its own maintainer decision.

<!-- logs/budget/ledger.md lines 956-969 -->
## 2026-08-26 — Phase-B attempt 1: $0.1500, aborted at setup

```
cumulative spend before                                      $230.0350
Phase-B attempt 1 (pod 4dbqycjrivhq17, 8.8 min, L40S)        $  0.1500
cumulative spend after                                       $230.1850
authorized cumulative cap                                    $256.8400
remaining headroom                                           $ 26.6550
```

Aborted at the pod-side setup test gate; **no scientific stage ran**. The pod was
deleted and the provider confirms it is gone. The one-use authorization
`autoinit.phase_b.20260826T053826Z` is **consumed**; a retry needs a new grant.

<!-- logs/budget/ledger.md lines 970-995 -->
## 2026-08-27 — cumulative cap raised to $256.99 to RESTORE the retry envelope

```
cumulative spend                                             $230.1850
previous authorized cumulative cap                           $256.8400
NEW authorized cumulative cap                                $256.9900
remaining headroom                                           $ 26.8050
Phase-B retry single-session hard ceiling  (UNCHANGED)       $ 26.8049
planning floor, not an expectation         (UNCHANGED)       $ 13.0800
```

Maintainer approval, 2026-08-27: "raise the cumulative budget cap from **$256.84
to $256.99**. Keep the frozen Phase-B retry single-session hard ceiling unchanged
at **$26.8049**. The extra `$0.15` only restores the original full retry envelope
after Attempt 1 spent `$0.15`; do not use it to enlarge the session ceiling or
fund later work."

**This is a restoration, not an increase in scope.** Attempt 1 spent `$0.1500`
without entering a scientific stage, which left `$26.6550` of headroom against a
`$26.8049` session ceiling — arithmetically short of the run it authorized. The
`$0.15` puts the retry back where it started; the ceiling and the floor did not
move, and the `$0.0001` difference remains cumulative rounding margin.

Grant document: `autoinit_phase_b_grant_retry.json`. **Unused headroom is not
authorization** — whatever the retry does not spend funds nothing else.

<!-- logs/budget/ledger.md lines 996-1017 -->
## 2026-08-27 — Phase-B attempt 2: $0.2300, aborted at the authorization gate

```
cumulative spend before                                      $230.1850
Phase-B attempt 2 (pod xgca8kkv4pm68n, 13.9 min, L40S)       $  0.2300
cumulative spend after                                       $230.4150
authorized cumulative cap                                    $256.9900
remaining headroom                                           $ 26.5750
Phase-B single-session hard ceiling                          $ 26.8049
```

The pod's **test gate passed** — the attempt-1 defect is fixed — and setup then
failed one step later at `AUTHORIZATION_MISMATCH` (`SETUP_RC=98`): the shared
setup script has no `SESSION_KIND=phase_b` branch, so it loaded a
`PhaseBAuthorization` with `SpendAuthorization.load`. **No scientific stage ran.**
The pod was deleted and the provider confirms it is gone. The one-use
authorization `autoinit.phase_b.20260826T101431Z` is **consumed**.

**Headroom `$26.5750` is now BELOW the `$26.8049` session ceiling**, so a third
attempt is arithmetically blocked without a new maintainer cap decision. Phase-B
setup attempts have cost **$0.3800** in total and produced no scientific evidence.

<!-- logs/budget/ledger.md lines 1018-1043 -->
## 2026-08-27 — cumulative cap raised to $257.22, replacing attempt 2's setup cost

```
cumulative spend                                             $230.4150
previous authorized cumulative cap                           $256.9900
NEW authorized cumulative cap                                $257.2200
remaining headroom                                           $ 26.8050
Phase-B retry single-session hard ceiling  (UNCHANGED)       $ 26.8049
planning floor, not an expectation         (UNCHANGED)       $ 13.0800
```

Reviewer/maintainer approval, 2026-08-27: "cumulative cap: raise from **$256.99 to
$257.22**; Phase-B retry single-session ceiling: **unchanged at $26.8049**. The
extra `$0.23` only replaces the setup cost already lost in Attempt 2. It does not
increase the retry's per-session scientific budget or authorize later work."

**Second replacement of the same kind.** The cap has moved twice — `$256.84` →
`$256.99` after attempt 1's `$0.1500`, then → `$257.22` after attempt 2's
`$0.2300` — each time restoring headroom to `$26.8050` against an unmoved
`$26.8049` ceiling. Phase-B setup attempts have now cost **$0.3800** and produced
**no scientific evidence**; attempts 1 and 2 must not enter the Phase-B scientific
evidence set.

Grant document: `autoinit_phase_b_grant_attempt3.json`. **Unused headroom is not
authorization.**

<!-- logs/budget/ledger.md lines 1044-1071 -->
## 2026-08-27 — Phase-B attempt 3: $9.5000, Stage 0 passed, Stage 1 ran out of time

```
cumulative spend before                                      $230.4150
Phase-B attempt 3 (pod wkausr939ts7vv, 575.9 min, L40S)      $  9.5000
cumulative spend after                                       $239.9150
authorized cumulative cap                                    $257.2200
remaining headroom                                           $ 17.3050
Phase-B single-session hard ceiling                          $ 26.8049
```

The first attempt to enter the science. **Stage 0 passed** — comparability held,
so all historical reuse was preserved — and **Stage 1 hit its 544 min search
deadline** and stopped fail-closed rather than running to the `$23.72` cost
backstop. No Top-5, no rungs, no selection: **EXECUTION_INCOMPLETE / NO_SCIENTIFIC_RESULT**. The pod was deleted
and the provider confirms it is gone. The one-use authorization
`autoinit.phase_b.20260826T164611Z` is **consumed**.

**The cost model was wrong at the top of its own range.** The P=2 search was
priced at 1.91–7.51 h; it ran 9.08 h without finishing. `depth.causal_kl_greedy_v1`
alone took **388.2 min, 71.3% of the search**, across 12 expansions averaging
**32.3 min** each. Repricing needs the measured figure, and that is a reviewer
decision.

Phase-B attempts have now cost **$9.8800** in total, of which `$0.3800` was setup
failure. Headroom `$17.3050` is below the `$26.8049` ceiling, so a fourth attempt
is arithmetically blocked without a new maintainer decision.

<!-- logs/budget/ledger.md lines 1072-1104 -->
## 2026-08-27 — pricing closure: composite, shared statistics, materialization

**No spend.** The ceiling below supersedes the `$35.7775` figure recorded earlier
the same day, which was arithmetically close but not faithful.

```
search planning range (P=2)                       $ 5.2705 - $ 9.5066
search HARD bound  (16.461 h, 987.635 min)                  $16.2960
ten priced probes @ $1.637                                  $16.3700
setup reserve                                               $ 3.0000
------------------------------------------------------------------
DERIVED session hard ceiling                                $35.6660
session floor (was $13.0800), NOT an expectation            $16.4555
plan hard terminate / soft stop                   $31.7769 / $31.4469
------------------------------------------------------------------
implied cumulative cap at $239.9150 spent                  $275.5810
```

**Three accounting corrections, and two of them were cancelling.**
`composite.stage1_sandwich_v0` reached the branching counts and was priced at
zero, while FFN/WIDTH statistics were charged per operator instead of once per
`(parent, profile)`. Fixing only one would have moved the total the wrong way.
Third, the non-FLOP path — save, hash, canonical reload, validate — is now
charged explicitly, because the `88.83 TFLOP/s` anchor was measured on forward
compute and never covered checkpoint I/O.

**The root cannot share statistics** and is now priced accordingly: `_stats_key`
returns `None` for a parent with no artifact digest, so level 0 pays **six**
collections where a level-1 parent pays two.

The net effect on the bound is small — 994.4 -> 987.6 min — and that is the point:
the composition is now faithful rather than coincidentally close.

<!-- logs/budget/ledger.md lines 1105-1134 -->
## 2026-08-27 — (superseded) first re-derivation: $35.7775

**No spend. This is a pricing correction, not a transaction.** Cumulative spend
is unchanged at **$239.9150** against the approved **$257.22** cap.

```
search planning range (P=2)                       $ 1.8950 - $ 8.0213
search HARD bound  (16.573 h, 994.395 min)                  $16.4075
ten priced probes @ $1.637                                  $16.3700
setup reserve                                               $ 3.0000
------------------------------------------------------------------
DERIVED session hard ceiling                                $35.7775
session floor, unchanged, NOT an expectation                $13.0800
plan hard terminate / soft stop                   $31.8995 / $31.5695
------------------------------------------------------------------
implied cumulative cap at $239.9150 spent                  $275.6925
```

**Why the old number was wrong.** `$26.8049` rested on a P=2 search priced at
1.91-7.51 h. That range assumed the intact causal-depth reference was computed
**once** and cached; attempt 3 recomputed it **per candidate**, ran 9.08 h — above
the whole old range — and did not finish. The corrected model prices all three
reference modes and bounds the beam by its most expensive admissible parents
instead of by `children_max x mean`, which is an average and not a bound.

**The frozen `$26.8049` was deliberately NOT changed**, so this is fail-closed
rather than applied: `plan_session` refuses the session under it by **$5.09**,
with the figure in the error. **Attempt 4 cannot launch** until the maintainer
rules on the ceiling and the cap.

<!-- logs/budget/ledger.md lines 1135-1158 -->
## 2026-08-27 — APPROVED: session ceiling $35.6660, cumulative cap $275.59

**No spend.** Maintainer decision, 2026-08-27, on the corrected pricing model.

```
cumulative spend                                            $239.9150
NEW authorized cumulative cap                               $275.5900
Phase-B attempt-4 session hard ceiling                      $ 35.6660
planning floor, NOT an expectation                          $ 16.4555
search hard bound (16.461 h, 987.635 min)                   $ 16.2960
plan hard terminate / soft stop                   $31.7769 / $31.4469
```

`$239.9150 + $35.6660 = $275.5810`; the cap is `$275.59`, so the margin is
`$0.0090` of ordinary rounding. **Unused cumulative headroom does not authorize
any later experiment.**

Attempts 1-3 remain historical: `$0.1500` and `$0.2300` of setup failure and
`$9.5000` of `EXECUTION_INCOMPLETE / NO_SCIENTIFIC_RESULT`. None of them enters
the Phase-B scientific result.

Grant document: `autoinit_phase_b_grant_attempt4.json`. Attempt 4 is authorized
only after the poll-lifetime repair and every existing gate passes.

<!-- logs/budget/ledger.md lines 1159-1186 -->
## 2026-08-28 — Phase-B attempt 4: $8.1700, search completed, summary raised

```
cumulative spend before                                      $239.9150
Phase-B attempt 4 (pod zjwpsurs2dyvw8, 495.2 min, L40S)      $  8.1700
cumulative spend after                                       $248.0850
authorized cumulative cap                                    $275.5900
remaining headroom                                           $ 27.5050
Phase-B session hard ceiling                                 $ 35.6660
```

Stage 0 passed; **Stage 1 completed its search**, measured the control and both
imported finalists and computed its ranking, then raised
`AttributeError: 'Qwen3Config' object has no attribute 'run_id'` while building
the summary — a local-name collision on a path only Phase B reaches. Stages 2-5
never ran: `EXECUTION_INCOMPLETE / NO_SCIENTIFIC_RESULT`. Pod deleted and
provider-confirmed. The authorization `autoinit.phase_b.20260827T102821Z` is
**consumed**.

**Two repairs confirmed on hardware.** The search journal came home this time
(53 MB, retained out-of-tree), and P1 ran in `partial` mode throughout: the same
12 causal-depth expansions cost **287.3 min against attempt 3's 388.2**, a 26%
reduction.

**Headroom `$27.5050` is below the `$35.6660` session ceiling**, so a fifth
attempt is arithmetically blocked without a new maintainer cap decision.
Phase-B attempts have now cost **$18.0500** with no scientific result.

<!-- logs/budget/ledger.md lines 1187-1208 -->
## 2026-08-28 — APPROVED: cumulative cap $283.76 for Phase-B attempt 5

**No spend.** Maintainer decision, 2026-08-28.

```
cumulative spend                                            $248.0850
NEW authorized cumulative cap                               $283.7600
Phase-B attempt-5 session hard ceiling  (UNCHANGED)         $ 35.6660
planning floor, NOT an expectation      (UNCHANGED)         $ 16.4555
```

`$248.0850 + $35.6660 = $283.7510`; the cap is `$283.76`, so `$0.0090` is
ordinary rounding. **The ceiling and floor have not moved** — only the spend
beneath them has. **Unused cumulative headroom authorizes nothing.**

Phase-B attempts 1-4 cost **$18.0500** and produced no scientific result:
`$0.1500` and `$0.2300` of setup failure, `$9.5000` on a search deadline, and
`$8.1700` on a search that completed and then raised in its summary. All four
remain historical evidence and none enters the Phase-B scientific result.

Grant document: `autoinit_phase_b_grant_attempt5.json`.

<!-- logs/budget/ledger.md lines 1209-1230 -->
## 2026-08-29 — Phase-B attempt 5: $11.9700, Stage 1 completed, Stage 2 failed

```
cumulative spend before                                      $248.0850
Phase-B attempt 5 (pod 37aah10zvqk4lo, 725.7 min, L40S)      $ 11.9700
cumulative spend after                                       $260.0550
authorized cumulative cap                                    $283.7600
remaining headroom                                           $ 23.7050
Phase-B session hard ceiling                                 $ 35.6660
```

**The furthest any attempt has reached.** Stage 0 passed; **Stage 1 completed the
P=2 search in 464 min of its 987.6 min allowance and emitted an authoritative
Top-5**; Stage 2 ran three new `sa` probes and then failed on
`duplicate seeds in [20260726, 20260726]`. No `sb`/`sc`, no cross-phase
selection: **`EXECUTION_INCOMPLETE / NO_SCIENTIFIC_RESULT`** for the calibration
question. Pod deleted and provider-confirmed; the authorization
`autoinit.phase_b.20260828T070326Z` is **consumed**.

**Headroom `$23.7050` is below the `$35.6660` ceiling**, so a sixth attempt needs
a new cap decision. Phase-B attempts now total **$30.0200**.

