# phase_a3: budget ledger (historical entries)

Moved here on 2026-12-02 from the project-wide `logs/budget/ledger.md` (sha256 `3148310ff089ae28bcd510e1a5d4a2a67a2b6d07537b495a03ebac35e47f7e6a` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
Costs are no longer kept here by hand: a run's cost is its own `closeout/outcome.json`; a grant's envelope and the project position are derived (`logs/budget.md`).

<!-- logs/budget/ledger.md lines 2759-2808 -->
## 2026-10-02 — SPENT: A3 burned `$2.7400` on twenty-two pods and one missing variable

Twenty-two L40S pods were created and torn down between 20:53 on 2026-10-01
and 05:04 on 2026-10-02. Every one is provider-confirmed deleted and the
account-wide query returns 0 pods and 0 network volumes. **No probe was
trained, no measurement was taken, and no scientific result exists.**

```text
21 pods, teardown-confirmed, summed from each launcher's own figure   $ 2.6600
a3_attempt28                                                         $ 0.0800
                                                                     --------
                                                                     $ 2.7400
```

Twenty of them died on ONE line of the shared setup script:

```text
autoinit_preflight_setup.sh: SESSION_FROZEN_EXPECT: a session declaring
ASSETS_READY must name its frozen-asset expectation document
```

A3's `SetupManifest` declared `ASSETS_READY` and did not set
`SESSION_FROZEN_EXPECT`. The shell states that requirement in the only form
that cannot drift — `: "${VAR:?message}"` — and **every `$0` check in this
repository looked at the MARKERS a session declares and none looked at the
VARIABLES the script needs in order to reach them.** The failure is one
missing dictionary entry; the cost is that the acquisition loop discovered it
twenty-one times without being stopped.

Two attempts cost more than the others because a cold host consumed draws:
`a3_attempt20` at 45.8 min / `$0.8300` and `a3_attempt24` at 20.9 min /
`$0.3800`. The rest were 2.3–7.2 min and `$0.04`–`$0.13` each.

**Position after this spend, derived:**

```text
formal allowance remaining    $9.7031 -> $6.9631
package total remaining      $11.6426 -> $8.9026
project cap remaining        $16.6377 -> $13.8977
A3 one complete chain         expected $5.8680 · HARD $8.2525
```

**The hard ceiling no longer fits the formal book.** The expected cost still
does, but a session whose worst case cannot be funded can be stopped by the
budget in the middle of formal training — which is the one thing the
cumulative envelope exists to prevent. A3 is therefore held pending a
maintainer decision, with the defect fixed and a regression in place.

This authorizes nothing. Remaining money is not permission.

<!-- logs/budget/ledger.md lines 2809-2844 -->
## 2026-10-02 — SPENT: two more A3 pre-science pods, `$0.6200`, both diagnostic

Under the phase envelope, both repaired autonomously and neither repeated.

```text
a3_attempt30   5.6 min  $0.1000   setup refused: skip set differed from the sweep by one nodeid
a3_attempt31  28.6 min  $0.5200   stage D: No space left on device, writing the parent replay's shards
                        --------
                        $0.6200   A3 cumulative: $3.3600 over 27 pods
```

**attempt30 was a correct refusal.** The pod ran its preflight to
`50 passed, 5 skipped, 0 failed` and the shared setup still exited 1, because
a pod that did not run the suite the launch-bound sweep certified must not
then train three probes under an unnamed difference. The one extra skip was
`test_the_controls_evidence_gate_passes_on_the_real_evidence`, whose premise
is a dev-box absolute path the pod simulator cannot hide; it is now a dev-box
test and the sweep's skip set matches the pod's four.

**attempt31 bought the measurement this chain was missing.** Setup completed,
stages B and C passed, and stage D died after ~20 minutes at
`adapter.save -> safetensors serialize`. The pod reported **58 GB of 60 GB
used before A3 wrote a byte of science**: image 14 GB, both session venvs
16 GB, FOUR wheelhouses 15.2 GB, HF teacher cache 22 GB. The floor had been
*estimated* at 18.61 GiB and is *measured* at 50.3 GiB.

That is the THIRD time this repository has run a pod out of disk, and the
second at `Writing model shards`. The derivation now anchors on `df`, the
peak derives to 67.75 GiB, the provision to 110 GB, and the chain re-prices
to `$5.9051` expected / **`$8.3047` hard** — the extra 50 GB of container
disk costs about six cents over the chain.

**Position:** formal `$17.3431` remaining, package `$19.2826`, project
`$22.5377`. The phase envelope still covers one full chain at the hard
ceiling plus six corrected restarts (`8.3047 + 6 x 1.4506 = 17.0083`).

<!-- logs/budget/ledger.md lines 2845-2884 -->
## 2026-10-02 — SPENT: `$4.4600` reached stage G, and bought the structural result

`a3_attempt35` ran 245.8 min on an L40S and completed stages B through F:
the frozen parent reproduced, A-bsz1 rebuilt the incumbent, both protocols'
diagnostics were collected, and **all three recovery probes trained** at
61.5–62.0 min each. The protocol admission then refused probe 1's generations
and the chain stopped before scoring. A3 cumulative: `$9.1500` over 30 pods,
every one provider-confirmed deleted.

**THE STRUCTURAL RESULT IS IN, and it reproduced on three pods:**

```text
A_bsz1  53e30566c5f7  == the frozen incumbent, on fresh hardware, repeatable
A_bsz3  7dd2f6f6980b  DIFFERENT, repeatable within each session
                      -> DISTINCT_NUMERICAL_MATERIALIZATION_PROTOCOL
result_spec_hash identical: same semantics, different bytes
masking invariant holds; predicted == observed for both protocols
head-score rank correlation 0.9999997, max relative drift 0.0034
kept heads: 1 slot of 448 differs (0.22%), layer 7, margin 0.00047
scorer: bsz1 2.8073 s vs bsz3 3.0807 s -- bsz3 is 9.7% SLOWER
peak VRAM 3.1737 GiB
```

**The three trained probes are DURABLE** under
`a3_preserved_probes/a3_attempt35/`, pushed at the moment each finished with
per-file hashes, so three hours of training survived the later failure. That
is the AGENTS.md durability rule doing exactly what it was written for.

**Why the admission refused, and why it was right.** All twenty material
generation fields matched attempt75's controls; the host NVIDIA driver BRANCH
had moved `580.159.03` -> `595.91.07`, and `generation_compat` declares a
branch change a real runtime event rather than provenance. The repair asks
that question before setup instead of after three trainings, and the admission
now compares against the CONTROLS under the v2 rule rather than against the
session's own attestation under the v1 exact-hash rule.

**Position:** formal `$11.5531`, package `$13.4926`, project `$20.1477`. The
envelope funds one full chain at the `$8.3047` hard ceiling plus two corrected
restarts at `$1.4597`.

<!-- logs/budget/ledger.md lines 2885-2904 -->
## 2026-10-02 — SPENT: `$1.9400`, and the operator stopped a run that was retraining durable work

`a3_attempt36` acquired cleanly, passed the new host admission on branch
`580.126.09`, and ran stages D, E and F. At 14:06 it emitted
`PROBE_TRAINED:...A_bsz3.217230555` — and that was the defect: attempt35 had
already trained all three probes and pushed them durably, and this run was
training them again from scratch. The maintainer caught it and the run was
stopped at `MARKER:A3_STOPPED_BY_OPERATOR`, `DRIVER_EXITED:143`, 106.8 min,
`$1.9400`.

**That was an AGENTS.md P8.4 violation, not a mere inefficiency.** State 2 —
trained, durable, not validly scored — says restore the checkpoint and resume
at scoring. The repair is `stage_f_resume()` in the driver and
`--resume-scoring-from`: it cites five evidence files from the preserving
attempt, restores each probe with a per-file `sha256` verify, and refuses on
seven distinct grounds. A `$0` dry run proved the restore and the admission
satisfiable before anything was created.

**A3 cumulative: `$11.0900` over 31 pods.**

<!-- logs/budget/ledger.md lines 2905-2925 -->
## 2026-10-02 — SPENT: `$0.9400` on the third wrong historical comparability side

`a3_attempt37` resumed at scoring, restored the three preserved probes, reached
stage G, and was refused:

```text
generation_runtime_comparability@v2: material identity f9d5bc543e49 != 99ef60a509cf
differing ['runtime_stack']
```

**Four runtimes live in this repository and the admission was reading the
wrong one.** attempt75's attestation carries its TRAIN environment — CUDA 12.8,
torch 2.11+cu128 — while its generations were produced by the vLLM engine at
CUDA 13.0, torch 2.13+cu130. Comparing a rollout runtime against a training
runtime can only ever refuse. The historical side is now the controls' own
**engine probe**, committed as
`attempt75_stage_i/c3_engine_probe.json`, and the off-pod aggregation verifies
from each pod's admission record that the v2 rule actually ran and asserted
`comparable`. 51.9 min, `DRIVER_EXITED:40`. **A3 cumulative: `$12.0300` over 33
pods** — one of them a `NO_ENDPOINT` draw abandoned and redrawn at `$0.29`.

<!-- logs/budget/ledger.md lines 2926-2971 -->
## 2026-10-03 — A3 IS TERMINAL: `$1.4300` bought the complete measurement

`a3_attempt38` ran the resume ladder `B, C, F(restore), G, H` in 78.9 min and
exited `DRIVER_EXITED:0`: the parent reproduced, A-bsz1 rebuilt the incumbent
`53e30566c5f7`, the three preserved probes were restored rather than retrained,
all three were generated and scored under the v2 admission, and the driver
ended at preservation. The comparison then ran **off pod at `$0`**.

```text
A_bsz3  7dd2f6f6980b  DIFFERENT from the incumbent; result_spec_hash IDENTICAL
                      -> DISTINCT_NUMERICAL_MATERIALIZATION_PROTOCOL
bsz=3 slower on all 3 pods that measured it: 9.7% / 8.2% / 10.0%, mean 9.3%
pooled correctness     +0.002745, mixed signs, no guardrail fired
```

**The structural half ended up a three-session replicate**, which the design
did not ask for and the failures paid for: attempts 34, 35 and 36 each ran it
end to end before a later stage failed, and all three produced the SAME two
digests, the same single differing kept-head slot in the same layer, the same
rank correlation to seven decimals and the same peak VRAM. Only the timing
moved between machines, and never in sign. Attempts 37 and 38 resumed at
scoring and cite attempt35's diagnostics rather than remeasuring.

Every figure and its claim boundary:
[`a3_closeout.md`](../analyses/a3_closeout.md). **A3
total: `$13.4600` over 34 pods, every one provider-confirmed deleted.** 0 pods
and 0 network volumes account-wide.

**Position, and it is DERIVED rather than restated:** formal `$7.2431` of
`$76.6523`, GPU engineering `$1.9395` of `$10.0000`, package `$9.1826` of
`$86.6523`, project `$13.1777` of `$410.0000`. Owner:
`scripts/consolidate/derive_budget.py`, which reads each attempt's own
closeout.

**The position lines in earlier entries of this ledger were computed by hand
and some of them disagree with the deriver** — the A3 pre-science attempts had
no closeout at all until `write_a3_attempt_closeouts.py` built one per attempt
from each launcher log, so the derived balance and the prose balance were
computed from different bases for several days. The deriver is the owner; the
prose remains as the narrative of what was spent and why.

**Nothing may launch.** The maintainer's order of 2026-10-01 ends the
autonomous sequence at A3: the FFN experiment and D1/D2/D3 are not to be
started, and a complete valid A3 measurement is never re-run looking for
another result.

