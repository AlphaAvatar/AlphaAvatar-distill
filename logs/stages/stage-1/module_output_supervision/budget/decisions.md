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
