# measurement: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 7954-8060 -->
## 2026-08-19 — The causal-depth runtime repair: restore E8a's path, prove it moved nothing

- **Context:** attempt 10 spent $11.43 running a 151,936-vocabulary softmax/KL on
  the host, 260 x 67 times per expansion. The reviewer supplied the anchor that
  turned this from a design question into a port regression:
  `scripts/training/search_depth_map.py` — the E8a implementation
  `depth.causal_kl_greedy_v1` claims to port — keeps prepared inputs, reference
  logits, ablated logits and `distortion()` on the selected accelerator. **The
  port introduced the `.cpu()`.** So the task was not to invent a GPU algorithm;
  it was to put the tensors back where E8a left them and prove the port still
  computes the same thing.
- **What changed, and it is three lines of placement.** `_forward_logits` no
  longer returns `.cpu()`; `targets` are `.to(compute)` rather than `.cpu()`; and
  the reference-cache memory probe follows the cache to the device
  (`torch.cuda.mem_get_info` on CUDA) instead of measuring the host. The
  reduction itself was **not touched** — `distortion` was always device-agnostic,
  which is why the repair is a placement change and not a rewrite. Chunk size,
  aggregation, greedy rule, tie-break, beam, calibration and operator ids are
  untouched.
- **The previous probe was correct reasoning on a false premise.** Its docstring
  said: "E8a kept its cache on the accelerator and therefore checked
  `torch.cuda.mem_get_info`; copying that probe here would measure free VRAM
  against an allocation that never touches it." True — given the `.cpu()`. The
  author adapted the probe to the defect rather than questioning it. The fallback
  when the cache does not fit is still **recompute**, never a silent move to the
  host, because a host-resident reference drags the whole reduction back with it.
- **Equivalence, in four claims, because they are not the same claim.**
  `scripts/autoinit/verify_depth_backend_equivalence.py` reports:
  - **claim 0, the frozen greedy rule is unchanged**, by known answer — argmin
    order and the lowest-index tie-break. This exists because a mutation proved
    claims 1-3 *cannot* see a rule change: both arms share one `greedy_removal`,
    so inverting argmin to argmax cancels out and the comparison still passed.
    Without claim 0, "equivalence verified" would have read as "the science is
    unchanged" while saying nothing of the kind.
  - **claim 1, the refactor is exact**: repaired versus the old host-resident
    path, same inputs — removal decisions identical, per-round tables
    **bit-identical**, max chosen-score drift **0.0**, same forward-pass count.
  - **claim 2, the bf16 reference cache is exact**: cached versus recomputed
    delta **0.0**, re-checking E8a's claim rather than inheriting it.
  - **claim 3, decision tolerance**: per-round chosen, runner-up and margin;
    **min margin 8.195e-05**, max 1.581e-03.
  - and it states in its own output **what it cannot establish**: the actual
    CUDA-versus-CPU drift. Both arms ran on one device, so the measured drift is
    zero *by construction*. That figure must come from the GPU and be compared
    against the min margin.
- **The other two repairs.** The driver now calls `apply_cpu_budget()` before
  heavy work — attempt 10 ran 192 threads on a 13-vCPU cgroup because torch sized
  its pools from the 128 the container advertised, while the setup script has
  computed that budget correctly since E8b and applied it to the test suite only.
  And `search_minutes` became a real deadline: a `Deadline` passed to
  `BeamSearch` at construction — **not** a `SearchConfig` field, because that
  dataclass "fixes a search run, and therefore everything that hashes" — checked
  before each expansion and, via a new `on_candidate` hook, **inside**
  `greedy_removal`'s candidate loop. Fail-closed.
- **The search now says where it is.** `greedy_removal` gained `on_candidate`
  beside its existing (and never-wired) `on_round`; `depth.apply` wires both. One
  line per candidate, 260 for an expansion, each carrying evaluations, elapsed
  minutes and the running eval/min rate, plus a per-round line with the chosen
  layer, the runner-up and the margin. Attempt 10 was silent for 10 h 47 m
  because a record is written only when a round *commits*, and a round is 29-36
  evaluations. Neither hook can change a decision — both are called with what is
  already computed and their return value is discarded — and a test asserts it.
- **NO concurrency was added,** as directed. `bypassed_blocks()` mutates the
  shared model layer list, so evaluating different skip sets concurrently against
  one model is unsafe; the single-candidate GPU path is measured first.
- **The pricing answer was already in the repository.** The frozen cost model's
  hardware calibration (`logs/autoinit_v1_search_space.json`) records **E8a
  running exactly this workload — 260 evaluations, 67 items, 59,763 positions,
  4.02B full width — in 1,300 s on an L40S**: 21.7 min, **12.0 evaluations per
  minute**, with the reduction on the accelerator. An independent FLOP derivation
  reproduces it to **95.1%**. So the 180-minute assumption was **not** invalidated
  for an accelerator-resident path — it was invalidated for the host path, by a
  factor of **>= 30x**.
- **Derived bound, and what still needs a GPU.**
  `logs/autoinit_causal_depth_pricing_bound.json` carries ~21.7 min and ~25.8 GiB
  peak (model 7.49 + bf16 cache 16.91 + chunks 1.16 + one ablated item 0.25) on a
  45 GiB card, with the 0.66 gate leaving the cache **enabled**. What it does not
  establish is that the *ported code* achieves E8a's rate — attempt 10 is the
  proof that a port can differ from its ancestor in ways no CPU run reveals.
  `scripts/autoinit/measure_causal_depth_runtime.py` is the bounded job that
  would settle it: ~20 evaluations, minutes of GPU time, reporting evaluations
  per minute and peak VRAM. **It is not authorized and was not run.**
- **A bug I introduced and the suite caught:** the pre-expansion deadline check
  read `parent.spec_hash`, which `InitializationState` does not have. It surfaced
  in `test_phase_a_stages1_5_execute.py` — the file the pod gate ignores and
  which executes stages 1-5 for real at toy scale, 14 minutes of the suite's 16.
  Its `run_phase_a_search` stub also had to learn the new parameter, and it now
  **records** what was forwarded rather than tolerating it: a `**kwargs` there
  would have swallowed the budget and left the deadline silently unset on a pod.
- **Verified:** full suite **1892 passed, 11 skipped, 0 errors** (16:06); pod
  simulator **1852 passed, 22 skipped**, artifact tree restored **exactly** (1623
  entries); frozen-asset verifier passed; equivalence artifact regenerated.
  Pricing `$17.8933 / $22.7183 / $23.0483` and reserves unchanged; science
  `02be33b9`, session `9377a2dc`, Stage-3 `250f72ef`, interval, floor and seeds
  unchanged. **The harness digest moved** to `923f8436…` — the driver and the
  search module are both in the 16-file set — which is expected: a new
  authorization binds a new pre-auth commit, and the set was not expanded.
- **Mutation-verified, eight mutations.** Restoring the `.cpu()`, sending targets
  back to the host, silencing `on_candidate`, disabling the deadline, reading the
  visible CPU count first, unbinding torch's threads — each fails a test. And
  against the equivalence artifact: inverting argmin, and inverting the
  tie-break — each is refused by claim 0.
- **Revisit when:** the GPU measurement lands. If utilization is still materially
  below saturation with scoring device-resident, bounded candidate/frontier
  concurrency becomes the next question — and it needs `bypassed_blocks`' shared
  mutation addressed first.

<!-- logs/budget/decisions.md lines 8061-8131 -->
## 2026-08-19 — The measurement job was wrong in three ways; corrected before it cost anything

- **Context:** the runtime repair was accepted, but the reviewer refused to run
  `measure_causal_depth_runtime.py` and named three material defects in the job
  itself. All three were real, and a fourth — an unbacked claim — was mine too.
- **1. It timed every sample at cardinality 8.** The real 36->28 search evaluates
  skip sets of cardinality 1..8 with round weights 36,35,...,29. A larger skip
  set runs **fewer** layers, so measuring only 28-layer forwards would have
  overstated evaluations/min and understated the 260-evaluation runtime. My own
  *derivation* had accounted for this (mean surviving fraction 0.8795); the
  *measurement* had not, which is precisely the kind of gap that makes a measured
  number worse than a derived one.
  Now: `skip(c, j) = {(3j + 5k) mod 36 : k < c}` — RNG-free and recomputable by
  hand, `gcd(5,36)=1` so the layers are distinct and spread — three samples at
  each of the eight cardinalities, and `T_260 = Σ_c weight_c · mean(c)`. The
  artifact also reports the flat cardinality-8 figure, **labelled WRONG**, so the
  size of the error is visible rather than merely avoided.
- **2. It built its own reference cache**, bypassing the operator's 0.66
  free-VRAM gate and its recompute fallback — so the job would have measured a
  cache arrangement the production path might not take. Now it imports
  `_ReferenceLogits` and `_forward_logits` from the operator and reports
  `decision()` verbatim. A test asserts the job holds no private cache dict.
- **3. It accepted an unpinned Hub revision.** Now `--teacher-revision` defaults
  to the frozen `768f209d…`, an empty revision is refused with a named error, and
  a test pins that this is the same revision the session launcher uses — so the
  two cannot drift apart silently.
- **4. Mine to own: the docstring claimed the job reports GPU utilization and
  the code never sampled it.** Attempt 10's 0-1 % was found by hand on a live
  pod; a rate reported without it would leave exactly that gap. Now a background
  thread samples `torch.cuda.utilization` at 0.5 s (falling back to
  `nvidia-smi`), and reports mean/median/min/max plus the fraction below 10 %.
  When it cannot sample, it **withdraws the claim** rather than estimating.
- **A finding that changes the comparison design.** The reviewer asked for an
  E8a-versus-port score comparison. E8a **merges raw `DistortionSums` across a
  subtype's items and normalizes once** — a position-weighted mean — while the
  operator normalizes each item first and takes an **unweighted** mean, exactly
  as its own description says. On a mixture with unequal item lengths these
  disagree by construction: **measured at 0.027 on a two-item toy, ~300x the
  smallest real decision margin of 8.195e-05**. A naive score-level comparison
  would therefore have reported catastrophic "drift" on the GPU that is in fact a
  **declared aggregation choice**. The paired comparison is made where the two
  paths must agree exactly — the **per-item `DistortionSums`** — and the
  aggregation gap is reported separately, marked expected. A test pins the gap as
  non-zero and above the margin, so if it ever closes the explanation gets
  revisited rather than silently becoming wrong.
- **The job is executed, not inspected.** `run_measurement` is a seam so its
  whole body runs on the dev box at toy scale against a real tiny Qwen3, the
  production cache class and the real E8a `Searcher` — four paid pods have died
  inside lines no $0 path had run. That execution immediately caught a design bug
  of mine: the seam hard-coded `N_REMOVE = 8`, so a 6-layer toy tried to bypass
  all its layers. The schedule is now a function of both layer count and removal
  count.
- **Mutation-verified, six mutations:** reinstating cardinality-8-only sampling,
  reintroducing a private cache, dropping the revision pin, silencing the
  utilization sampler, clumping the skip sets into one adjacent block, and
  importing `greedy_removal` into the job — each fails a test.
- **No concurrency, no search, no selection.** A test asserts the job imports
  neither `greedy_removal` nor `depth_span_map`.
- **Proposed measurement-only ceiling: $1.6294** — expected $0.5431, 3x. Basis:
  24 evaluations plus one reference pass plus two E8a paired re-scorings at E8a's
  12.0 eval/min, plus 8 min teacher load, 12 min pod setup and 5 min overhead.
  That is **12.5 % of the remaining $12.9870**, and it is a measurement ask, not
  a Phase-A ask.
- **Verified:** full suite **1906 passed, 11 skipped, 0 errors** (16:57); pod
  simulator **1866 passed, 22 skipped**, artifact tree restored **exactly** (1623
  entries); frozen-asset verifier passed; the CPU equivalence artifact still
  passes and is retained as the independent proof that argmin, the tie-break and
  the cache semantics were not changed.
- **Revisit when:** the measurement lands. Only then reprice and consider a full
  Phase-A attempt.

<!-- logs/budget/decisions.md lines 8132-8181 -->
## 2026-08-19 — The measurement job could hold two 16.9 GiB caches at once

- **Context:** the corrected measurement design was accepted in principle, and
  the reviewer found one remaining GPU-only defect: the production
  `_ReferenceLogits` cache stayed live through the paired comparison while
  `Searcher(cache_reference=True)` built a second one. At the frozen mixture each
  is ~16.9 GiB, so with the 4B model, ablated logits, the float32 reduction
  workspace and activations the job would either OOM or report a
  `max_memory_allocated` describing a **dual-cache arrangement no Phase-A run
  ever has**. Neither outcome is a measurement.
- **Fix, scoped to the measurement's lifetime and nothing else:**
  - the **production peak is read immediately after the timed evaluations**,
    before any comparison object exists;
  - the production cache is cleared, dropped, `gc.collect()`-ed and
    `empty_cache()`-ed before E8a's path is built;
  - E8a runs with **`cache_reference=False`** — the pairs validate backend
    numerics, not E8a's throughput, and E8a itself defines recomputation as
    numerically identical;
  - **both peaks are reported, distinctly**, with `production_peak_gib` named as
    the Phase-A number and the comparison peak never substituted for it.
- **Releasing is safe for a stated reason, not by luck.** The port's per-item
  results are already scalars — `DistortionSums.as_dict()` — so nothing needed
  survives only inside the cache. A test asserts they are floats, so if that ever
  changes the release becomes a failure rather than a silent corruption.
- **The pairs are now explicit:** one `|skip|=1` and one `|skip|=8`, which
  bracket the schedule so a backend difference appearing only at depth cannot
  hide. Previously they were the first two dict entries — an accident of
  insertion order. The count was **not** increased.
- **A gate that could not fail, and the fix.** Mutation testing found that the
  peak-ordering test asserted *source position*: replacing the production read
  with `None` and aliasing it to the comparison peak kept the assignment where it
  was, and the test passed. On a one-device box both peaks are `None`, so no
  value comparison could tell "captured before" from "captured after and copied".
  The peak reader is now **injectable**, a test drives it with a counter, and
  both aliasing mutations fail. This is the third time in this project that a
  one-device box has made a placement or lifetime property untestable by
  inspection alone; the pattern is now: **make the ordering observable, do not
  assert the text**.
- **Cost basis recomputed for the recomputation.** `cache_reference=False` costs
  two forwards per item per pair instead of one plus a shared reference pass:
  **+0.08 min**. Expected total 27.4 min = **$0.4524**; 3x = **$1.3571**, which
  is *below* the previously proposed hard ceiling. **$1.6294 is retained** as the
  ceiling because it is more conservative, not because it is needed.
- **Verified:** full suite **1914 passed, 11 skipped, 0 errors** (17:27); pod
  simulator **1874 passed, 22 skipped**, artifact tree restored **exactly** (1623
  entries); frozen-asset verifier passed. Seven mutations against the job's
  guards, all failing correctly.
- **Revisit when:** the measurement is authorized and runs. Nothing else in the
  job changes first.

<!-- logs/budget/decisions.md lines 8247-8402 -->
## 2026-08-20 — The measurement entrypoint was untestable, and it cost $0.1834 to find out

**Context.** The replacement bounded measurement (attempt 2, pod `1dxw5aw2d112jx`,
1×L40S, 11.1 min, **$0.1834** of a $1.6294 ceiling) completed setup end to end —
`SETUP_RC=0`, all eleven markers, both frozen assets staged and verified, 6.5
minutes — and then exited 1 at `MARKER:MEASUREMENT_START`:

```
File ".../measure_causal_depth_runtime.py", line 370, in main
    from aadistill.autoinit.datasets import as_operator_items
ImportError: cannot import name 'as_operator_items'
```

It lives in `scripts/autoinit/phase_a_search.py` and always has. The attempt-1
setup-contract repair **held on hardware**, which is the one thing this launch did
establish.

**The finding is not the typo.** Twenty-two tests covered that job. Every one of
them called `run_measurement`, `skip_set`, `GpuSampler` or the stop conditions
**directly**; not one called `main()`. So the entire production entrypoint —
argument and default resolution, the pinned teacher revision, model loading,
calibration and profile resolution, `as_operator_items`, identity assembly,
`run_measurement`, report assembly, stop-condition evaluation and the artifact
write — was reachable **only from a paid pod**. The tested surface and the
executed surface were different surfaces, and the bug was in the one that had
never run.

That is a *class*. `main()` is where a job's real arguments, real identities and
real wiring live, and a `main()` that only a pod can execute is a paid test.

**Decision: the entrypoint is a callable seam, not a `main()`.**

```python
def run_entrypoint(args, *, hardware=None, teacher_loader=load_teacher,
                   calibration=resolve_calibration, repo_root=REPO_ROOT,
                   n_layers=PARENT_LAYERS, n_remove=N_REMOVE) -> dict: ...

def main() -> None:
    args = build_parser().parse_args()
    report = run_entrypoint(args)
    print(json.dumps(report, indent=2))
```

The CPU test drives `run_entrypoint` with a two-layer toy model, an injected
loader and a fake hardware object. **There is no second implementation of
`main()`** — the injection points are the CUDA-only bookkeeping and the weights,
and nothing else. A structural test parses `main()` and asserts it is parsing and
a call to the seam, so the orchestration cannot drift back out of reach.

**Alternatives considered.** (a) Just fix the import — closes the instance, leaves
the class, and the next unexecuted line in `main()` costs another pod. (b) Import
at module scope so any import of the file catches it — real but partial: it
catches import errors and nothing else about argument defaults, identity or the
stop conditions. It is now true anyway as a consequence, not as the mechanism.
(c) A separate toy `main()` — two implementations, and the paid one stays
untested by construction.

**Mutation-verified.**

| mutation | result |
| --- | --- |
| the $0.18 import restored | 1 failed |
| orchestration moved back into `main()` | 1 failed |
| the unpinned-revision guard moved after loading | 2 failed |
| the artifact written but the report not returned | 1 failed |
| `load_teacher` stops passing `revision=` | **passed — a real hole** |

The fifth is why mutation testing is worth the minutes. `load_teacher` is the one
function the entrypoint test *injects past*, so its body is precisely what the
seam cannot cover, and a mutation that would have measured against whatever the
Hub published that morning was invisible to all 27 tests. It is now covered by a
test that stubs `AutoModelForCausalLM.from_pretrained` and asserts on the call —
pinned revision, dtype, device, and `use_cache` disabled, which `bypassed_blocks`
requires. **Any seam has a blind spot exactly at its injection points, and those
points need their own tests.**

**Second decision: `evaluate_teardown` separates truncation from absence.**

The launcher did not finish cleanly either. The manifest reported
`final_streams_quiescent: False` with the one `final_required` report missing, and
the emergency path raised:

> an emergency teardown over a non-quiescent event stream must name the streams
> it is truncating

The measurement declares **no event streams** — `event_streams=lambda ctx: ()`,
by design. `final_streams_quiescent` is one name over three different failures: a
producer never signalled completion; a file is still being written; or a
`final_required` class is simply missing. The first two are a tail being cut off.
The third is an artifact that was never created, and demanding it name the streams
it truncated is asking for a list that cannot exist.

`evaluate_teardown` now takes `streams_at_risk` — the manifest's own
`completion_marker_failures + still_being_written` — and requires naming only when
there is something to name. `streams_at_risk=None`, a caller offering no evidence,
keeps the strict rule unchanged. **Fail-closed behaviour for training sessions
with incomplete event streams is preserved**: those sessions do have streams, the
manifest does name them, and they must still be named in the record. Mutation-
verified three ways: restoring the conflation fails 1, dropping the naming
requirement fails 3, giving no-evidence callers the weak rule fails 2.

**The seam immediately earned itself.** Writing the docs sentence above —
*a seam's injection points are its blind spot* — made it obvious that
`resolve_calibration` was the second injection point and had no test of its own.
Executing it found a second defect in the paid path:

`CalibrationProfile.resolve()` returns the loaded **rows**, not a filename — its
job is to resolve the profile, not a path. The measurement passed that result
straight into the report as `identities.calibration_path`, so
`str(calib_path)` would have written **734,042 characters** of serialized
mixture, every item and every token id, into a field labelled with a path. The
real path is 81 characters. The measurement itself was unaffected — 67 items and
59,763 positions either way, and `as_operator_items` takes rows — so this was an
artifact defect, not a science defect, and no recorded result is touched because
this job has never completed a run.

It is the same shape as the import: a line only a pod would execute. Now
`resolve_calibration` builds the path from `profile.items_path` and a test runs
the real resolver against the real frozen asset, asserting a `Path`, the file's
existence, `< 200` characters, and the frozen 67/59,763. Four mutations fail it,
and **the bad import now fails three tests instead of one**, because the resolver
is executed rather than matched as a string.

Testing the third injection point also exposed a hazard worth its own line.
`test_the_entrypoint_refuses_a_host_run_when_no_hardware_is_injected` is the only
test that calls `run_entrypoint` with **nothing** injected — so when a mutation
made the CUDA guard stop firing, it fell through to the real `load_teacher`,
loaded the cached 7.6 GB teacher and began a full CPU measurement. It hung for
900 s. Nothing was downloaded and nothing was damaged, but a $0 test was one
broken guard away from doing real work. It now injects a loader that raises, so
it fails in 2.9 s instead: **a $0 test must stay $0 even when the thing it
guards is broken.**

The third injection point, `Hardware`, genuinely cannot be covered at $0 — its
three `torch.cuda.*` calls need a CUDA device. What is covered is that the real
class is the default (a stand-in cannot become the production object) and that
its branch dispatch is right off CUDA. **The remaining gap is recorded rather
than papered over.**

**Expected upside.** The paid path is now executable at $0, and a teardown records
what it lost instead of raising about what it did not lose.

**Risks.** The seam's injection points remain the untested boundary; that is
inherent, and the answer is a test per injection point rather than a wider seam.
The teardown change makes one branch of an emergency path more permissive, which
is why it is gated on positive evidence rather than on the absence of it.

**Revisit when** a third job grows a `main()` — the seam shape should be the
default for any driver a pod invokes, not a repair applied after each bill.

**Disposition.** Attempt 2 recorded consumed, setup-complete, driver-entrypoint
failure. Grant and authorization spent, not reusable. Cumulative **$206.2664** of
$219.00, remaining **$12.7336**. **No measurement attempt 3 and no Phase-A attempt
11 is prepared, granted or implied.** Evidence:
[`autoinit_measurement_attempt2/`](../runs/attempt2/).

<!-- logs/budget/decisions.md lines 8403-8490 -->
## 2026-08-20 — The causal-depth port reaches E8a's throughput: 12.07/min measured

**Context.** Attempt 10 spent **$11.43** discovering that
`depth.causal_kl_greedy_v1` scored on the host: 260 evaluations × 67 items of
full-vocabulary softmax/KL on a CPU, with the paid L40S at 0–1% for 10 h 47 m and
no expansion finished. The repair moved the reduction back to the accelerator
where E8a always kept it, and CPU equivalence was proved at $0. What a CPU could
not answer was whether the repaired port reaches the ancestor's **throughput** on
real hardware, what the real peak VRAM is, and which way the production reference
cache decides at the frozen mixture.

Three bounded L40S measurements were authorized to answer that, one at a time.
Attempts 1 and 2 died in infrastructure — a hidden setup contract ($0.0700) and
an entrypoint no $0 path had ever executed ($0.1834) — and each bought a
structural closure. **Attempt 3 ran: $0.2077, 12.59 min, `ALL_DONE`.**

**Result — the frozen cost model was right.**

| | measured | anchor |
| --- | ---: | ---: |
| weighted evaluations/min | **12.07** | 12.0 |
| 260-evaluation schedule | **21.53 min** | 21.7 min |

**+0.6% against an anchor set by E8a a month earlier.** The port is not
approximately as fast as its ancestor; it is the same speed. Attempt 10's host
path needed ≥ 647 min for *one* expansion and never finished — **≥ 30× slower** —
so that $11.43 was a placement bug, not an intrinsic cost, and the pricing built
on 12.0/min never needed revising.

**Backend equality is exact, not approximate.** Max *and* mean per-item KL delta
are **0.0** at both `|skip|=1` and `|skip|=8`. Not "within tolerance" —
identically zero, on one accelerator, per item.

The aggregated scores differ by 0.0228 and 0.0340. That is the **declared**
aggregation difference — E8a merges raw sums per subtype and normalizes once
(position-weighted); the operator normalizes per item and takes an unweighted
mean — predicted at ~0.027 from the CPU work and observed at 0.023–0.034. It is
~300× the 8.195e-05 decision margin, which is precisely why the comparison
contract is per-item. Had the contract compared aggregates, this run would have
reported a false disagreement and stopped.

**The flat extrapolation is wrong by 6.7%, in the direction that matters.**
Per-evaluation cost falls monotonically with cardinality — 5.251 s at `|skip|=1`
down to 4.635 s at `|skip|=8`, because skipping more layers is less work — while
the real schedule spends most of its 260 evaluations at *low* cardinality
(weights 36, 35, … 29). Pricing from cardinality 8 alone gives 20.08 min against
the true 21.53. The artifact carries that figure under the key
`flat_cardinality_8_minutes_WRONG`, which is the point: a number that would
otherwise look like a reasonable estimate is labelled at the source.

**VRAM and the cache decision.** Production peak **26.82 GiB** on a 44.39 GiB
L40S, comparison-path peak 10.45 GiB, kept separate — the dual-cache repair holds
and neither peak carries two ~16.9 GiB caches. The production `_ReferenceLogits`
policy **caches** at the frozen mixture: 16.913 GiB estimated against 36.42 GiB
available at budget fraction 0.66, headroom read from `cuda.mem_get_info`, no
fallback. `MEASUREMENT_FALLBACK` was never approached and the priced basis stands.

**Two earlier fixes are confirmed on hardware.** GPU utilization: mean 98.3%,
median 98%, min 94, max 100 over 221 samples, with **zero** samples below 10% —
against attempt 10's 0–1% for eleven hours. And the cgroup correction:
`visible_cpus: 128`, `torch_threads_before: 128`, `torch_threads_after: 13`,
source `cgroup.v2`. The container advertised CPUs it did not have, and the driver
corrected for it rather than oversubscribing a 13-vCPU grant with 192 threads.

**What the three attempts cost, and bought.** $0.4611 total. Attempt 1 bought a
machine-independent setup contract derived from the frozen-asset verifier;
attempt 2 bought an executable entrypoint seam, which then found two further
defects at $0 before this run — a report field that would have carried 734,042
characters of serialized mixture, and a $0 test one broken guard away from
loading a 7.6 GB teacher. Attempt 3 spent $0.2077 and answered every question it
was authorized to ask, on the first host draw, with setup passing in 6.4 min and
the driver finishing in 2 min 25 s.

**Decision: nothing is decided here.** These values are **inputs to a repricing
and a separate cumulative-budget decision**, and they authorize nothing. Whatever
the measurement shows, $12.5259 remains against a $23.0484 per-launch Phase-A
ceiling, so Phase A needs its own budget decision on its own merits. **No
Phase-A attempt 11 is prepared, granted, funded or implied.**

**Revisit when** the maintainer reprices from 21.53 min / 26.82 GiB. The
measurement's own numbers are now the input; the frozen 12.0/min anchor is
corroborated rather than replaced.

**Disposition.** Attempt 3 recorded consumed and COMPLETE. Grant and
authorization spent, not reusable. Cumulative **$206.4741** of $219.00, remaining
**$12.5259**. Evidence:
[`autoinit_measurement_attempt3/`](../runs/attempt3/).

