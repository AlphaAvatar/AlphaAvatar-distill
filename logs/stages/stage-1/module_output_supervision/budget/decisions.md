# module_output_supervision (MOS): decision records

## 2026-12-26 (UTC) — MOS prepared at $0: one candidate, the coefficient rule registered, two separate requests

- Context: the maintainer's brief of 2026-12-26 fixes the next study: FAA's Q24 structure and untrained init
  (`model.safetensors` 1d37d5f9…), Q24's CE + KD recovery recipe and budget, plus one auxiliary term — a per-token
  relative MSE on every block's attention output and FFN output against the hybrid Qwen3-4B teacher at the same block.
  One candidate, one seed (20260726), FAA's sealed Q24 unit (final 8ff9cf7d…) the one comparator. This round is $0:
  design, implementation, CPU validation, evidence checks, plans and quotes. The real-number diagnostic and the formal
  training are two separate requests; neither is granted, issued or run.
- Decision:
  1. The term is implemented in the core (`aadistill.training.module_output`, `loss.module_output`): the points are
     the family adapter's residual writes (`ArchitectureAdapter.residual_writes`; Qwen3: `o_proj`, `down_proj`),
     block l against teacher block l, the KD rows, `||s − t||² / ||t||²` per (block, point, row), each point averaged
     over its blocks, the two points averaged, the step divided by its KD rows. Targets live in host memory; the
     student's term saves nothing through autograd's saved-tensor hooks, so non-reentrant checkpointing has nothing of
     it to recompute. Refusals as `hidden_state`'s token error; no epsilon, clamp or skipped row.
  2. The coefficient is NOT frozen. Rule `mos.lambda.gradient_ratio_v1`, registered in `round.json` before any
     reading: at the untrained init, on the 8 registered training batches (V3-MSE's batches, the same pack and seed),
     `λ = 0.25 / median_k(‖g_aux,k‖ / ‖g_b,k‖)`, rounded half-up to two significant digits, only if all seven
     suitability criteria pass (computable; low-energy error share ≤ 10%; single-unit share ≤ 1%; low-energy gradient
     share ≤ 10%; batch spread ≤ 3; point cancellation ≥ 0.5; linearity ≤ 1%). A failed criterion gives no coefficient
     and a revision proposal for review. Frozen only by `diagnostic.py freeze` after the maintainer's review
     (`configs/stages/stage-1/module_output_supervision/coefficient.json`, binding the analysis by sha256).
  3. The formal training's issue refuses while λ is not frozen (`launch.train_ready`), the formal plan derives only
     from the frozen coefficient (`depth_merge.plan.arm_module_output`), and the trainer refuses a null weight.
  4. No evaluation of the untrained initialization is planned (this study's question is the recovery objective from a
     fixed init); FAA's unmeasured initialization damage and recovery stay FAA's open item, not rewritten here.
  5. Proposals (live read 2026-12-26 08:30 UTC): `mos_diag` expected $0.82, cap $1.8291 (fundable now: $19.6865 left
     under the $1,565 cap, balance $19.69); `mos_train` expected $23.17, cap $34.524 on the ASSUMED step-time ratio
     (1.10 expected / 1.30 bound) — not fundable now (both together need $37.3531: short $17.67 of the cap and of the
     balance); re-priced on the measured ratio after the diagnostic. FAA's kind remainders fund nothing.
- Alternatives considered: the historical coefficient 2.5 (V3-MSE-R's whole-block term on a recurrent model) — not a
  basis for this term (brief); dynamic weighting or several coefficients — out of scope; a hook-based term that
  saves the student rows on the device — up to 2 × 2.9 GiB at the most KD rows against Q24's measured 1.20 GiB free;
  a replay of the term inside the checkpoint's recompute — correct but its hooks would have to outlive the forward.
- Expected upside: a recovery objective that supervises what each sublayer writes into the residual stream, measured
  against the same Q24 recovery with CE + KD alone.
- Risks: the term's real peak memory and step time on the L40S are unmeasured (estimate: +0.13 GiB device peak, host
  pinned 5.62 GiB (sized once for 8,191 rows), +5–10% step time); low-energy targets could dominate the relative error (a
  registered criterion); one seed is exploratory; eval-set-1 is development-exposed.
- Revisit when: the diagnostic's records are analyzed (`diagnostic.py analyze --write`) — then the maintainer's
  review freezes λ or asks for a revision, and the training quote is re-derived on the measured ratio.

## 2026-12-26 (UTC) — Review of 918dfffa: five $0 fixes before mos_diag is reviewed (science accepted in principle)

- Context: the maintainer's independent review accepts MOS's scientific plan, loss definition, points, Q24 comparator
  and statistical scope in principle, and asks for five $0 fixes before `mos_diag` is reviewed. The single candidate,
  seed 20260726, the original Q24 init and recovery budget are kept; λ stays NOT FROZEN; no paid session is authorized.
- Decision:
  1. Evidence before analysis: `diagnostic.verify` checks every record's design, implementation (objective id and the
     sha256 of `module_output.py`, `hidden_state.py`, `train.py`, `driver.py`), the design's registered inputs
     (`diagnostic.inputs`), batch, provenance (the report's run or a run it took over by name) and file bytes;
     `analyze` refuses on any problem and binds every file it reads (batch JSON, statistics, rows NPZ, engineering,
     report). `freeze` re-derives the analysis and compares it in full (only `computed_utc` excluded), and re-checks
     the report COMPLETE and the four engineering cases OK. `coefficient_problems` repeats this for a frozen record
     and gates the formal plan's derivation (`depth_merge.plan.arm_module_output`), `plans.formal_problems` and
     `launch.train_ready`.
  2. Resume: `driver.take_over` (replacing the directory-only `restore`, which restored 0 batches from the launcher's
     `.tgz`) reuses `teacher_parent_initialization.train_driver.take_over` and the manifest check; a batch is reused
     only when intact and made under this run's identity; the earlier attempt's report / engineering / error records
     are left behind; a missing or corrupt source is refused.
  3. Anomalies: the statistics (float64 kept as float64, `e32` separately) are written before the gradient passes;
     both refusal types and a non-finite Gram entry leave machine-readable records (strict JSON names non-finite
     numbers), so the analysis gives NO COEFFICIENT and is still written. The loss's refusal rules are unchanged.
  4. Wording: the cancellation criterion's false "equivalently cos ≥ −0.25" removed; ρ* = 0.25 describes only the 8
     batches at the start (no claim for later training or AdamW's update share); the KD row range is 900–6,381; the
     32 GiB host gate (now registered in the design) is read on the pod and an unreadable reading refuses.
  5. Before / after counterexamples (the reviewed code in a worktree vs the new tests): REVIEW.md section 8.
- Alternatives considered: keeping `restore` and teaching it the archive format alone (would not reuse the manifest
  check or the provenance); a separate results record of the counterexamples (the report's table and the tests own
  them).
- Expected upside: no coefficient can be frozen, and no training issued, from records that do not verify now.
- Risks: the identity is strict — any change to the four implementation files after the diagnostic refuses its
  re-analysis (by design); the GPU numbers remain unmeasured.
- Revisit when: the maintainer reviews `mos_diag` again.

## 2026-12-26 (UTC) — Review of f8351395: the takeover chain survives a failed attempt; mos_diag authorized on conditions

- Context: the maintainer accepts the fixes of the review of 918dfffa and names one remaining resume gap: `take_over`
  inherited runs only from the earlier attempt's report, so after A -> B (B failed without a report) -> C, A's reused
  batches were refused by C's final verify. The maintainer authorizes `mos_diag` once this is fixed and verified:
  expected $0.82, cap $1.8291 per session and cumulative, $1.00 reserve, one secure L40S at most $1.11/h for the pod,
  any datacenter with stock, Container Disk <= 100 GB, no network volume, project cap $1,565 unchanged, no top-up.
- Decision: `driver.inherited_chain` verifies and inherits the earlier attempt's own takeover record
  (`restored.json`, now carrying its `run_id`, written before any measurement) against the archive's manifest before
  the attempt's files are left behind; record run ids never widen the allowed set. `stats/*.json` joins the final
  artifact spec. A real-archive counterexample (A partial -> B fails without a report -> C) passes; on f8351395 it
  failed (C's chain [B] only).
- Alternatives considered: allowing every run id found in batch records (refused by the review: an unverified
  source would pass).
- Risks: none to the science; the diagnostic's money and scope are unchanged.
- Revisit when: the diagnostic is closed out and analyzed.

## 2026-12-26 (UTC) — mos_diag COMPLETE: NO COEFFICIENT (three suitability criteria fail); stopped at the result review

- Context: the conditional authorization of `mos_diag` (review of f8351395). Attempt 1 (`mos_diag_20261226_100626`,
  $0.1271) stopped at the driver's preflight before any measurement (it re-derived the design on the pod and read the
  pack at its repository path); repaired at 7707815a as an ordinary engineering failure inside the envelope. Attempt
  2 (`mos_diag_20261226_102213`, $0.3763, issued at what the ceiling left, $1.702, driver window 35 min) COMPLETE:
  8 batches and the four engineering cases; 31 files secured; both pods deleted, the provider confirms them gone;
  live 10:46:15Z no pod, no volume, $19.1831 left under $1,565. Total $0.5034 of the $1.8291 ceiling.
- Decision: the registered analysis (verified: 26 files, identity, batches, provenance) gives NO COEFFICIENT:
  single-unit share 1.94% > 1%, the FFN's low-energy gradient share 27.8% > 10%, linearity up to 3.28% > 1%; the
  other four pass (no anomaly at all; low-energy error share 3.2% / 2.4%; batch spread 2.42; pooled cancellation
  0.991). Median rho 0.0663 (a reading, not a coefficient). Engineering: step-time ratio 1.054 typical / 1.194 worst,
  peak reserved +0.000 / +0.004 GiB, least free 1.618 / 1.324 GiB, pinned host 6.04 GB, MemAvailable 1,329 GiB.
  Training re-quoted on the measured ratio: $22.27 expected, $33.4477 cap (short ~$15.26 with the $1 reserve). λ is
  not frozen; no formal plan; `mos_train` not issued. No threshold, loss or budget changed.
- Alternatives considered: changing a threshold or the loss to obtain a coefficient (forbidden by the authorization);
  revision directions are listed for discussion in DIAGNOSTIC.md section 8, none executed.
- Risks: none outstanding; the diagnostic kind's remaining $1.3257 funds nothing without a new decision.
- Revisit when: the maintainer reviews DIAGNOSTIC.md.

## 2026-12-26 (UTC) — Rule revision r1: five former criteria descriptive, correctness hard; lambda 3.8 PROPOSED (not frozen); review plan; joint / split consistency OPEN

- Context: the maintainer's review of 6d4abfaa. The original NO COEFFICIENT was given by the seven hard suitability
  criteria registered in design d8d0c8b1 (round f161a328); the sealed measurements, the sealed analysis
  (`results/mos_diagnostic.json`, sha256 36a42047...) and that conclusion stay as they are. $0 throughout: no GPU
  session, no training or evaluation, no change of the project cap.
- Decision (the maintainer's): the later decision rule changes; the loss's mathematical definition does not (per
  valid token ||s - t||^2 / ||t||^2 at the o_proj / down_proj outputs before the residual adds, attention and FFN
  one half each, the registered mean over blocks, the KD mask and the whole-batch reduction; no epsilon, clamp,
  unit-normalization or projection). The per-module / per-batch whole-energy normalization is not adopted and not
  prepared. Five former criteria (low-energy error share, single-unit share, low-energy gradient share, batch spread,
  point cancellation) become descriptive readings with their values, definitions and historical thresholds: the 10% /
  1% / 3x / 0.5 thresholds were never linked by measurement to a training failure. Hard (not weakened): identity and
  evidence, finiteness, the loss definition, reduction / weights / points / rows, the backward. Recorded in
  `configs/.../rule_revision.json` (r1), outside the design so the sealed records keep their own identity; the
  revised analysis (`diagnostic.py revise`, `results/mos_diagnostic_r1.json`) re-derives the sealed analysis under
  the sealed identity, equal in full, before reading anything new.
- Readings ($0, sealed records): every hard check that the records can decide passes -- the trainer's per-term values
  equal the float64 formula recomputed from the independently captured rows to <= 1.16e-7 (L_aux <= 1.2e-8; a-priori
  float32 bound 3.67e-4); weights, points, rows and the reduction check exactly; the forward of the joint and split
  passes is bit-identical. The joint / split gradient difference (0.87%-3.28%) is structured by depth: 0.22%-0.33% at
  the last block (the size of one bfloat16 rounding), 0.89%-5.21% at block 0, blocks 0-1 carrying 59%-81% of it; norms
  agree within 1.35%, cos(x, S) >= 0.99956. A 36-block toy on the trainer's path is linear to ~5e-7 in float32 and shows
  the same depth pattern at 0.5% in bfloat16 (`results/mos_numerics_cpu.json`), but not the real model's 1%-5% at
  blocks 0-1. No implementation error that changes the loss, the reduction or the gradient was found: the old
  calibration data stand (this tree's identity is the sealed one). The registered linearity rule's premise ("GPU
  nondeterminism only") omitted deterministic bfloat16 rounding.
- Proposal: lambda = 0.25 / median rho = 0.25 / 0.066340 = 3.7685 -> 3.8 (the registered rule; 0.25 a one-time
  empirical calibration convention, 3.8 a fixed coefficient and not an optimum, the ratio describing the raw
  pre-clip gradients of the 8 init batches only, no grid search, no separate attention / FFN coefficients). PROPOSED,
  not frozen; `freeze` refuses while `open_items.joint_split_consistency` is OPEN.
- Review plan: `plans/review/training_plan_mos_q24.json` = the expected plan with 3.8 in the coefficient's leaves (6
  leaves differ, all inside the frozen-leaf set); against FAA's Q24 plan 37 of 276 leaves differ, all classified.
  The formal plan does not derive; the issue refuses.
- GPU check (prepared, NOT run, not authorized): batch 1212 only -- M1 the same bfloat16 path twice (run-to-run
  variation), M2 a float32 student reference on the batch cut to its first 4,096 positions (implementation); outcome
  bands registered before any run (fp32 linearity <= 1e-4 explained / between 1e-4 and 1e-2 unexplained / >= 1e-2 a
  defect). Quote: $0.41 expected, $1.1822 cap; mos_diag's remainder does not fund it.
- Also fixed: the MOS test that still asserted the pre-diagnostic engineering refusal (stale since 6d4abfaa: only
  the docs tests ran then); the quote now releases a completed kind's unspent ceiling from its closeout (training
  need $34.4477, short $15.2646).
- Alternatives considered: raising the linearity threshold to cover the readings (refused by the brief); treating
  the 3.28% as an implementation failure or as the method failing (not supported); re-measuring all 8 batches
  (unneeded).
- Risks: the 1%-5% at blocks 0-1 is not reproduced at $0; CUDA-only paths (pinned async copies, CUDA index_add_, SDPA
  backward) are reviewed, not tested; run-to-run variation unmeasured.
- Revisit when: the maintainer decides on lambda 3.8, on the open item (on this evidence or after the GPU check), and
  on the training funds.

## 2026-12-26 (UTC) — mos_numerics prepared at $0 (driver, kind, proposal, real-entry dry run); M2's scope narrowed; open items close only with a basis

- Context: the maintainer accepted the research definition and the lambda = 3.8 direction (no new normalization, no
  coefficient search) and asked for four $0 corrections before any check. No paid resource, no freeze, no issue of
  formal training; the original measurement, the original NO COEFFICIENT and the loss definition unchanged.
- Decision / done: (1) M2's conclusion scope: a small float32 linearity does not show the CUDA implementation
  correct (a defect applied identically in every pass keeps additivity -- demonstrated on CPU with a 1.01 gradient
  scale: fp32 linearity < 1e-5, only the local reference sees it); a large one is not a defect verdict by its ratio.
  Added the local reference on the same actual input: at every module output of every module pass, the rows, value
  and injected gradient the production path produced in the real backward (host buffers, async copies,
  index_add_, dtype cast, the trainer's scale, checkpointing) against float64 native autograd (bounds derived: 1
  bf16 ulp; (W + 8) 2^-24 fp32). The attention kernels actually run are recorded from the profiler (the dispatcher's
  choice function on the call's own arguments misreads under autocast: MATH where flash ran). The cut: positions
  [0, 4096), 2,108 of 3,481 KD rows, 1,373 excluded. M1 stays two repeats. (2) Freeze: a required item missing or
  empty, another status, or RESOLVED without a basis refuses; a basis is a maintainer decision (text, who, UTC date)
  or a measurement record bound by sha256 naming its run; no numerical threshold. (3) Kind mos_numerics:
  numerics_driver.py (reuses driver.py unchanged), numerics.json (outside round / design), proposal (per-session
  cap = cumulative ceiling $1.1861, expected $0.42, reserve $1.00), issue dry run (checks pass) and launch dry run
  (every gate up to the session-commit authorization passes; stops at it and at the unstaged bundle, as a $0 dry run
  must). (4) Wording: the training step-time ratio's expected value is measured, its bound derived and the full
  training unmeasured; a freeze changes 5 leaves of the review plan (not 2), derived in a test.
- Alternatives considered: forcing an SDPA backend for the reference (rejected: changes the path observed); a
  fifth band of numeric verdicts for M2 (rejected: the readings locate, the maintainer decides).
- Risks: CPU runs of the driver do not stand for CUDA readings; the launch gates after the session-commit
  authorization ran only through the issue's own checks and a direct comparison of the bound records.
- Revisit when: the maintainer decides on lambda 3.8, on closing the item (decision or mos_numerics), and funds.

## 2026-12-26 (UTC) — Review of e14954b3: mos_numerics authorized after a $0 closeout fix; lambda 3.8 agreed as the round's fixed choice, not frozen

- Context: the maintainer accepts the numerics check's plan and agrees lambda = 3.8 as this round's fixed coefficient
  choice. That is not a freeze, and the joint / split consistency item is not closed by it: both are decided after
  the check's results are reviewed, as is the formal plan's derivation. Before the run, one $0 closeout fix: the new
  driver wrote its report only at `module_output_supervision_numerics/report.json`, while the runner's teardown gate
  (`reasoning_inheritance.launch.report_secured`) reads the session level `report.json`.
- Decision / done: `numerics_driver.write_report` writes both places (`driver.write_report`'s convention; driver.py
  unchanged), on every terminal path with this attempt's own state (COMPLETE, STOPPED_DEADLINE, REFUSED_HOST_MEMORY,
  FAILED_UNCHANGED_CHECK, FAILED); ALL_DONE only after COMPLETE, RUN_FAILED otherwise; COMPLETE means the measurement
  finished and the report lists `local_reference_passed` beside it. The real-entry test runs into the session's pod
  paths and through the real gate (`depth_merge/tests/gate_harness.py`: only the pod shell and the copy are local)
  and `artifact_gate.evaluate_teardown`: on the pre-fix driver the gate refused a COMPLETE run (driver done, nothing
  pending, final listing verified) with a non-emergency block at `required_products_secured` (the pod held to the
  watchdog's hard cap); after the fix it passes. Stop, failure and a refused resume keep their state, are refused by
  the gate and torn down on the recorded emergency path. Wording narrowed: a small float32 linearity supports a
  dependence on the precision and the actual computation path, not that the whole difference is bf16 backward
  rounding; the two repeats describe the run-to-run variation observed here, not every nondeterminism. Code
  d29d8dc6.
- Authorization (`approvals/mos_numerics_grant.json`, granted at d29d8dc6): expected $0.42; per-session and
  cumulative cap $1.1861; teardown reserve $1.00; one secure L40S, the whole pod at most $1.11/h; Container Disk
  100 GB; no network volume; scope as registered (batch 1212, M1 two repeats, M2 both precisions, the independent
  local reference); no more repeats, no full-length float32, no loss change, no lambda search; ordinary engineering
  failures repaired and retried inside the scope and the remaining cumulative cap, never enlarging it; project cap
  $1,565 unchanged, no top-up; no formal training or evaluation. Issued `mos_numerics_20261226_145104` at $1.1861
  (live 14:50Z: $19.1831 left under the cap, no pod, no volume).
- Alternatives considered: holding the run for a separate review of the fix (not asked: the maintainer authorized
  the run once the fix, its regression, the binding and a real dry run pass).
- Risks: the gate's archive and manifest checks (the collector on the pod) are not run by the test; they are the
  ones every MOS session already passed.
- Revisit when: the check is closed out: the maintainer decides on the open item, the freeze and the formal plan.

## 2026-12-26 (UTC) — mos_numerics_20261226_145104 refused by its host-memory gate before any fetch; not retried (the remainder cannot fund an attempt)

- Context: the first session of the authorized check (session commit bcfe947f; real dry run passed every
  pre-provider gate). Pod g4rmyx5j4l67gk, one L40S, US-TX-3, $1.09/h; setup 5.0 min.
- What happened: one second into the driver its gate read MemAvailable 349 GiB and the cgroup's headroom 17.7 GiB
  and refused against the registered 72 GB need (REFUSED_HOST_MEMORY), before any fetch. The provider's create
  answer gives the container 62 GB (`memoryInGb: 62`): the registered plan (eight host fp32 gradient copies,
  52.8 GB, plus buffers) exceeds the whole container. It had been sized against the diagnostic pod's MemAvailable
  (1,329 GiB), which a container reads from the host machine. No measurement: no M1, M2, local-reference or
  attention-kernel record. The terminal path ran as the $0 fix made it: the report at both places, RUN_FAILED, the
  gate's recorded emergency teardown; every file secured (3, sha256 verified against the final listing and the
  collector's archive); the provider confirms the pod gone; no pod or volume after it.
- Money: $0.1469 recorded (outcome.json); the provider's balance fell $0.1429 across the session (39.1930 ->
  39.0501, no other resource); its billing row had not posted at the closeout. Project: $19.0362 left under $1,565.
- Decision: not retried. The cumulative cap leaves $1.0392, a driver window of at most 2.1 min at $1.11/h (3.0 at
  $1.09/h) under the launcher's fixed terms, against 6.4 min expected (9.6 bound) before any memory repair: no
  attempt could reach a valid result. Closed out and reported as the grant says; the ceiling is not enlarged and
  the grant is not closed (its remainder funds nothing on its own).
- Alternatives considered: retrying unchanged (the same refusal); a shorter driver window (the check would stop at
  its deadline with nothing measured); a two-GPU pod for its memory (bills two GPUs; not proposed).
- Repair options for the maintainer (none done; `runs/mos_numerics_20261226_145104/closeout/diagnosis.md`): the
  comparison set's fp32 gradients staged on the container disk (26.4 GB; host need about 36 GB plus margin; the same
  bytes read back), optionally with each measurement's Gram accumulated as its passes complete. A fresh attempt at
  the kind's terms: $1.1861 all-in at 9.6 driver minutes, $1.2195 at 11.3, $1.2333 at 12.0 ($1.11/h).
- Risks: none to the science; the open item stays OPEN, lambda 3.8 agreed and NOT frozen, no formal plan, no
  mos_train. Experience record: `logs/experiences/stage-1/pods/size-host-memory-from-the-container-limit.md`.
- Revisit when: the maintainer chooses a repair and a ceiling, or closes the item by decision.

## 2026-12-26 (UTC) — mos_numerics: $0 memory repair and re-quote (the failed attempt's closeout accepted; no new authorization)

- Context: the maintainer accepts the evidence recovery and teardown of mos_numerics_20261226_145104; the check is not
  done, joint_split_consistency stays OPEN, lambda is not frozen. A $0 memory repair and a re-quote are asked for; no
  paid authorization, no check, no formal training.
- Decision / done (numerics.json :: resources; numerics_resources.py; numerics_driver.py):
  - the gradients staged on the container disk one parameter at a time, never a whole set resident or read back:
    the reference measurement keeps its four passes, the compared one reads each right after its own pass, drops it
    and writes its own; at most four sets (26.24e9 B) on disk; sha256 per tensor on write and read; fdatasync +
    POSIX_FADV_DONTNEED every 256 MiB, DONTNEED on reads; the same float64 expressions and parameter order (records
    tested equal to the in-memory path in bf16 and fp32); the local reference's captures released as consumed,
    released trainers' pinned blocks returned;
  - the accounting by stage, every input with its source: peak at the load (21.08e9 B above the gate's reading),
    need 25.38e9 B with a 4 GiB margin; setup's page cache counted as used (run 145104: 47.60e9 B at the gate), so a
    container needs 72.98e9 B (a 62 GB draw refused, 94 GB and above admitted: 112 of 123 recorded 1 x L40S draws);
  - the gates: before create, the plan is its derivation and the requested 100 GB Container Disk covers setup's
    assumed 50e9 B plus the disk need 35.63e9 B; after create and before setup, the runner's host admission reads
    the provider's memoryInGb (a refusal redraws, --host-draws 3); before the fetch, the cgroup's limit, usage,
    headroom, memory.stat and events (unread or unlimited refuses; MemAvailable recorded, never used) and the disk's
    free bytes; after the load, the trainable bytes equal the plan's;
  - shared plumbing: `study_engineering.Launch.host_admission` and `depth_merge.session.CustomKind.host_admission`
    (default None: every other kind unchanged); a spec without a session directory refuses rather than admits.
- Re-quote (results/mos_quote.json :: numerics_check, live 16:11Z): driver 13.9 min expected (7.45 of it staging at
  ASSUMED 0.5 / 1.0 GB/s disk and the dev box's MEASURED 1.69 GB/s sha256), 20.9 min bound; next attempt expected
  $0.56, cap $1.4083; the kind's cumulative ceiling with the $0.1469 spent $1.5552. The current grant leaves $1.0392:
  it funds no attempt; the next attempt's funding and ceiling are the maintainer's.
- Money: the failed attempt's provider bill posted ($0.1428, equal to the balance's fall; below the recorded $0.1469).
  Live: $19.0362 left under $1,565, balance $39.0501, no pod, no volume; training's shortfall is the project cap's
  ($15.4115), not the balance's: no top-up proposed.
- Unchanged: the rho-bound implementation (driver.py and the loss implementation), the loss definition, lambda 3.8 as
  the round's choice, M1's two repeats, M2's two precisions and cut, the local reference's scope.
- Tests: MOS 53, module_output 15, integration 310 passed / 44 skipped, docs 183; four mutations caught. Six
  failures in other studies' suites (tool pilot 4, FL selection 1, Research A closure 1) fail the same without this
  change (stash and HEAD worktree): pre-existing. The core suite was not run.
- Risks: the disk rates and setup's disk footprint are assumptions (the pod's gate refuses short at the cost of a
  setup); the pinned-allocator rounding and reuse is modelled from its documented behaviour, not measured on the pod
  (the memory trace will measure it).
- Revisit when: the maintainer decides the next attempt's funding and ceiling, or closes the item by decision.

## 2026-12-26 (UTC) — Review of b6cc9dae: mos_numerics attempt 2 authorized under a named supplement; record corrections

- Context: the maintainer accepts the disk staging, the per-stage accounting, the container memory check and the
  redraws, and asks for the real check (the consistency item is not closed by decision).
- Decision: a named supplement, `approvals/mos_numerics_grant.supplement_attempt2.json` (written at f2512266),
  restates the same mos_numerics grant: the base grant kept as written and bound by path and sha256 (a355c81d...);
  the next attempt's cap $1.4083 and the kind's cumulative ceiling $1.5552 set apart, the ceiling including the
  recorded $0.1469 (the kind's envelope keeps counting mos_numerics_20261226_145104); reserve $1.00; one secure L40S,
  the whole pod at most $1.11/h; 100 GB Container Disk, no network volume; at most three sequential draws sharing one
  budget and one hard deadline, no next pod before the previous is confirmed not billing (the runner's
  release_and_confirm); project cap $1,565, no top-up; decided on numerics.json (eb256416...). No new kind or arm.
- Checks: `budget` reads the supplement (ceiling $1.5552, spent $0.1469, $1.4083 left, fundable); a real
  `issue --dry-run` at $1.4083 binds the supplement and its envelope, at $1.4084 refuses (over the per-session cap);
  the refusal over what the ceiling leaves is tested in a copied world (`funding_problems`, the issue's own check).
  Issued `mos_numerics_20261226_165432` at $1.4083 (expected $0.56; driver window 20.9 min).
- Corrections: 47.60e9 B (setup's usage at the gate) is a conservative derivation from a measured headroom with the
  unit read as GiB, not a measurement; fdatasync bounds the dirty pages and POSIX_FADV_DONTNEED only requests reclaim;
  the check-then-train shortfall against the project cap was $16.8198 at the 16:11Z reading ($16.8164 at 16:44Z),
  $15.4115 (then) the training's alone.
- Unchanged: lambda 3.8 chosen, not frozen; the loss definition, the rho-bound implementation and the check's scope.
- Revisit when: the check is closed out: its readings go to the maintainer's review; COMPLETE closes nothing.

## 2026-12-26 (UTC) — mos_numerics_20261226_165432: three draws refused by the admission's wrong source; repaired, retried inside the ceiling

- What happened: the host admission read `memoryInGb` from `GET /v2/pods/{id}`, which does not state it; the three
  draws' create answers said 94, 94 and 188 GB (each above 72.98e9 B). All refused before setup, each released with
  the provider's confirmation before the next create; $0.123 recorded; no driver ran.
- Repair (an ordinary engineering failure, inside the authorized scope): the admission reads the create answer the
  runner writes for the drawn pod (matched by id), the v2 record only when it states the field; on this attempt's own
  create answers it admits all three. `numerics.json :: resources.admission.reads` is left as the supplement bound it;
  the code and the run's diagnosis state what is read.
- Retry: the ceiling leaves $1.5552 - $0.1469 - $0.123 = $1.2853: a new one-use artifact at $1.2853 with a 14.6-minute
  driver window (all-in $1.2844, hard window 67.3 min); expected $0.56.

## 2026-12-26 (UTC) — mos_numerics_20261226_170807 COMPLETE ($0.2718): M1, M2 and the local reference measured; the item stays OPEN for review

- Session: one draw (188 GB by its create answer, admitted), setup 1.5 min, driver 17:15:33Z-17:23:57Z ALL_DONE; the
  teardown gate passed with no failed check; 5 files secured, sha256 equal to the final listing and the archive; the
  provider confirms the pod gone; no pod or volume after it. The kind has spent $0.5417 of $1.5552.
- Readings (evidence/module_output_supervision_numerics/; DIAGNOSTIC.md section 20): M1 linearity 3.284% / 3.241%,
  repeat difference base 0.85%, attention 1.32%, ffn 0.65%, aux 1.28%; M2 float32 linearity 7e-6, registered on the
  cut 3.03%, registered against float32 base 9.43% / attention 17.13% / ffn 11.06% / aux 16.23%; teacher targets
  bit-identical; the float32 student ran the MATH attention kernel, the registered computation flash; the local
  reference passed in every module pass of every measurement (bf16 at most 1 ulp; scale and value within their
  derived bounds); parameters unchanged, no optimizer step.
- Reading scope: the float32 contrast supports a dependence on precision and the actual computation path, not by
  itself that the whole difference is bf16 backward rounding; the repeats describe the variation observed here.
  COMPLETE means the measurement finished: the open item is the maintainer's to decide; lambda 3.8 not frozen; no
  training or evaluation authorized.
- Resources measured: memoryInGb is 10^9 B (limit 187,999,997,952); setup's usage at the gate 42.43e9 (below the
  conservative 47.60e9); setup's disk ~55.8 GB, above the assumed 50 GB bound (the pod's gate passed); peak 58.73e9
  (+16.3e9 over the gate); staging 217 s against the quote's 447 s.

## 2026-12-26 (UTC) — Review of mos_numerics_20261226_170807: the consistency item RESOLVED by the measurement; lambda 3.8 FROZEN; the formal training plan derived

- Context: the maintainer accepts the check's result and closeout; no further numerical check.
- Decision / done ($0):
  1. `rule_revision.json :: open_items.joint_split_consistency` RESOLVED, kind measurement: run
     mos_numerics_20261226_170807, record `runs/mos_numerics_20261226_170807/evidence/module_output_supervision_numerics/report.json`
     bound by sha256, its m1.json, m2.json and local_reference.json bound by sha256 (and checked to be the files the report
     binds: `diagnostic.closure_problems`, extended). Reading, as limited by the decision: the added module-output
     auxiliary term's rows, value, scale and locally injected gradient pass an independent CUDA / float64 reference; no
     evidence that its implementation needs repair; formal experiments may proceed. Limits kept: the bf16 whole-network
     joint / split difference stays about 3%; the two aux repeats differ by about 1.28%; the float32 reference and the
     registered computation ran different attention kernels; neither a wholly-bf16-rounding cause nor the absence of
     run-to-run variation is claimed.
  2. lambda = 3.8 FROZEN through the existing path (`diagnostic.py revise --write`, `freeze`): the eight-batch diagnostic
     mos_diag_20261226_102213 (sealed analysis 36a42047...), the accepted rule 0.25 / median rho (0.06634 -> 3.7685 ->
     3.8); the sealed measurement and its historical NO COEFFICIENT unchanged; no recalibration, no search.
  3. Formal plan `plans/training_plan_mos_q24.json` derived (`plans.py formal --write`, `formal-check`): against the
     expected plan the coefficient's 5 leaves only; against FAA's Q24 (`results/mos_plan_diff_formal.json`, new) 273
     leaves compared, 34 differ, all classified (auxiliary objective 10, execution 5, run identity 19); the Q24 init,
     seed 20260726, 9,701 steps, data, optimizer, CE / KD, precision and evaluations FAA's.
  4. Errata kept beside the frozen records: the admission's memory source repaired from the pod record to the create
     answer (b12614e2; run mos_numerics_20261226_165432 refused by it, mos_numerics_20261226_170807 admitted by the fix);
     numerics.json left as the supplement bound it. Setup's disk measured ~55.8 GB against the assumed 50 GB bound.
  5. Quote: mos_numerics completed: no check cap planned, its unspent $1.0135 released and transferred nowhere.
     Live 18:10Z: $18.6008 left under $1,565, balance $38.6691, no pod, no volume; training and reserve $34.4477, short
     $15.8469 against the project cap (no top-up needed). The $0.0440 over the maintainer's $15.8029 is the project
     position counting attempt 2's first two draws twice (it books a multi-draw session's recorded cost on its last pod
     while the earlier pods bill too): conservative, recorded, not changed here.
- Also: `plans.check_expected` refuses (never crashes) once the coefficient is frozen; the review and expected plans
  stay as derived before the freeze.
- Not authorized: paid resources, the formal training, evaluation. The training request is
  `plans/proposal_mos_train.json` (expected $22.27, cap $33.4477); `launch.train_ready` passes; `budget` refuses on the
  project cap.
- Revisit when: the maintainer decides the training's grant and the project cap.

## 2026-12-26 (UTC) — Review of e485dc51: mos_train authorized; the project cap raised to $1,585; the multi-draw double count repaired

- Context: the maintainer accepts the check's limited conclusion, the consistency item's closure, the frozen lambda
  3.8 and the formal MOS training plan, and authorizes its training.
- Decision: the project cumulative cap from $1,565 to $1,585 (`approvals/mos_train_grant.json :: project_cumulative_cap_usd`,
  `project_cap_before_usd` 1565; no top-up: the provider balance $38.67 suffices). mos_train: expected $22.27;
  per-session and cumulative cap $33.4477 covering every attempt of the kind; reserve $1.00; one secure L40S at most
  $1.11/h for the pod; 150 GB Container Disk; no network volume; the frozen formal plan
  `plans/training_plan_mos_q24.json` (sha256 a1a4b809d41c1130...), the one unit mos_q24-s20260726 from the untrained
  Q24 init, 9,701 steps, both modes evaluated, the registered analysis, a complete closeout; lambda 3.8 with the frozen
  per-token relative MSE. Ordinary engineering repairs and lawful resumption inside the scope (its own save points
  first) within the cumulative cap; a change of the science, a larger budget, or an A100 after a measured L40S OOM are
  reported separately. No numerics check, no lambda search, no second seed; FAA's Q24 comparator reused.
- $0 first: the project position offsets a multi-draw attempt's record by every pod it attributes, once each (6eb7e6e7:
  `mixed_governance.attempt_pods`); the conservative record stands while a bill is still posting (attempt 3 of
  mos_numerics: the balance's fall is evidence only). Live 18:49Z: $18.6448 left under $1,565 (now $38.6448 under
  $1,585), balance $38.6691, no pod, no volume; relay headroom 46.72 GiB for the training's 40.56 GiB rotation.
- Issued `mos_train_20261226_185111` at $33.44 (the budget's available cap; the attempt: driver 1,639.5 min, unit deadline 24.67 h,
  feasible); readiness ok.
- Revisit when: the training closes out: finals durable, both modes evaluated, the registered analysis, billing
  reconciled.

## 2026-12-27 (UTC) — mos_train_20261226_185111 COMPLETE ($21.7303): MOS better than Q24 in both modes (registered decision); for review

- Session: one draw, setup 5.4 min, training 19:02:26Z-13:07:29Z (9,701 steps, median 6.50 s/step, least device free
  1.61 GiB, no OOM), the final durable at 13:09:04Z, both modes evaluated by 14:28:04Z, the teardown gate passed with no
  failed check, 119 files secured (sha256 equal to the final listing), the pod deleted, the provider confirms it gone,
  no pod or volume after it.
- Registered decision (results/mos_analysis.json; analysis.py written before any MOS set existed): the one pair
  mos_q24 - faa_ffn3200_q24 on the 570-item static fluid core, paired group sign-flip (B = 100,000, 558 groups), Holm
  m = 1, serial gatekeeping: thinking +12.11 pp (294 vs 225; 95% group bootstrap [+8.04, +16.13]; p 0.00001) MOS
  BETTER; non-thinking +6.14 pp (243 vs 208; [+2.43, +9.88]; p 0.0016) MOS BETTER. Same protocol digests per mode,
  both arms complete on all 570 items.
- Scope: one seed; token- and step-matched (identical packed sequences step by step), NOT FLOPs-matched (the term's
  capture and error: median step 6.50 s vs Q24's 6.20 s, different pods); descriptive readings (by axis, eval-set-1
  units, terminations, interactive episodes: MOS lower, 2 vs 7 thinking and 9 vs 13 non-thinking) decide nothing.
- Persistence: the fp32 final e4175b18... on the relay (LFS sha256 checked), storage/finals_mos_q24.json; save points
  1104-8832 removed and confirmed absent; evidence in runs/mos_train_20261226_185111/evidence (FAA's file set).
- Money: $21.7303 recorded (expected $22.27, cap $33.44); the provider's balance fell $21.7315; billing rows $20.6492
  posted at 14:33Z, still posting. The kind's $11.7174 unspent funds nothing else. mos_numerics' three attempts posted
  in full ($0.1428, $0.1124, $0.2686). Live 14:33Z: $16.9145 left under $1,585, balance $16.9376.
- Report: docs/stages/stage-1/module_output_supervision/RESULT.md.
- Revisit when: the maintainer reviews the result (a second seed, adoption, follow-ups are the maintainer's).

## 2026-12-27 (UTC) — MOS closeout: report errata, the provider's final bill, mos_train closed, handoff; stop for discussion

- Context: the maintainer's closeout instruction after reviewing c75e95c4: finish the round's closeout ($0: no retraining,
  no re-evaluation, no GPU work, no core suite), then stop; the next research step is decided after discussion.
- Report errata (docs/stages/stage-1/module_output_supervision/RESULT.md section 5; no measurement, generation, score,
  frozen plan or registered analysis changed):
  1. Scope: eval-set-1 has been used repeatedly in development, not a blind test; the test and intervals are over item
     groups on two fixed checkpoints and exclude training randomness.
  2. Log check: each training log holds 970 recorded train_step nodes (every 10 steps), not 790; both arms use the same
     pack, seed and ordering algorithm and the 970 nodes' supervised tokens, KD positions and cumulative tokens agree
     point by point; no independent read-back of every sequence id over all 9,701 steps is claimed. The entry above
     ("identical packed sequences step by step") is read with this limit.
  3. Save points: 1104-7728 were removed during training by the rotation (each after the next was verified and handed
     off); 8832 after the final's verification and handoff (13:08:46Z, removed 13:09:03Z); all eight verified absent.
- Money (runs/mos_train_20261226_185111/closeout/billing.json, RECONCILED): recorded $21.7303 (kept); the balance fell
  $21.7315 (18:56:16Z $38.6691 -> $16.9376, unchanged at 14:33Z, 14:47Z, 15:48Z); the provider's final bill $21.7315
  (two daily rows, GPU $21.3253, disk $0.4063, 1,173.87 billed minutes; read 15:48:28Z), posted in full. The $0.0012
  above the record is handled by the existing rule: the attempt counts once at the larger of bill and record, so the
  position counts the bill and no record tail. Live 15:48:44Z: billed $1,568.0619, committed $1,568.0867 (+$0.0248:
  the record-above-bill tails of the two mos_diag and three mos_numerics attempts inside the 72 h window),
  $16.9133 left under $1,585, balance $16.9376, no pod, no volume.
- mos_train CLOSED (approvals/mos_train_grant.json :: kinds.mos_train.closed): spent $21.7303; the $11.7174 the cap
  left and the $1.00 reserve void, funding no new work; require_kind_open refuses issue and launch (checked).
- Handoff (RESULT.md section 4): the MOS final e4175b18..., FAA's Q24 final 8ff9cf7d... and the shared untrained Q24 init
  1d37d5f9... on the relay, each model.safetensors' LFS sha256 re-checked equal; kept under their existing records, no
  relocation or retirement. MOS's 119 secured files and the Q24 comparator's sets on the dev box; each mode's 10 scored
  generation files bound by sha256 in the committed evidence and re-hashed equal. Pod gone, watchdog exited (pod_gone),
  launcher exited 0, this session's monitoring loop stopped; no ssh or monitor process left.
- Not decided here: MOS as a new baseline, a second seed, any new plan, quote or paid session.
- Revisit when: the maintainer opens the discussion of the next research step.
