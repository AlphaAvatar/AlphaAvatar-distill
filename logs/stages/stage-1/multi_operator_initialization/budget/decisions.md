# multi_operator_initialization (MOI): decision records

## 2026-12-27 (UTC) — MOI round 1 prepared at $0: the hybrid ~2B and Q24 + MOS seed 2 as one pair; round 2 registered

- Context: the maintainer's brief of 2026-12-27 starts the multi-operator initialization study: with the final
  parameter budget fixed, how should width (the existing attention + FFN initialization) and depth (U-FL's uniform
  selection, previous-kept fill and recurrent sharing) share the deletion; the build order fixed as width -> depth.
  Round 1: one hybrid at ~2B (4B -> attention + FFN -> ~3B -> U-FL -> ~2B, seed 20260726) against the completed
  Q24 + MOS seed 20260726, and Q24 + MOS at seed 20260801 (the same untrained Q24 init, lambda 3.8) trained in parallel
  on one pod. Round 2 (both routes to ~1B) registered only. Two clarifications the same day: each step's deletion is
  ~1B, an approximate split, not an exact 1:1; every structure keeps at least 24 query heads. This round is $0: nothing
  granted, issued, built, calibrated, trained or evaluated; the project cap unchanged; no top-up; no storage bought.
- Decision:
  1. The structure by one registered rule (`round.json :: structure_rule`; `structure.py`, real model classes on the
     meta device): Q24's own 24-head attention selection; B = round(B*) of the equal split of the comparator's total
     deletion (22.39 -> 22); the FFN width the multiple of 128 whose final count is closest to Q24's (6,912). Teacher
     4,022,468,096 -> width 3,055,156,736 (deletes 967,311,360) -> depth 2,018,301,952 (deletes 1,036,854,784), Q24
     2,028,862,976 (difference -10,561,024, -0.52%). Width reuses FAA's full FFN score table on the teacher
     (`18aa9d88...`, no statistics pass) and Q24's head lists; depth keeps `uniform_endpoint_kept(36, 22)` on 36 logical
     positions. The ~3B intermediate is never saved.
  2. MOS per logical call in the core (`module_output.py`: layer map `logical_position`, one hook per distinct module
     whose k-th call is the k-th logical layer, the shared block's gradient summed over its calls;
     `families.BLOCK_FAMILIES`). Under `same_index` the new file computes the sealed one's numbers bit for bit on CPU
     (`results/moi_mos_compat.json`: 6 cases, outputs and 35 gradients equal); its sha256 moved a2f93d21... ->
     a09214c4.... MOS's own coefficient check refuses this tree for the implementation alone, as designed; the second
     seed's 3.8 stands through `coefficients.seed2_problems` (the sealed measurement re-derived under its own identity,
     the difference exactly the compat record's). No historical hash rewritten; MOS's two historical tests now state
     this.
  3. Plans: Q24 + MOS seed 20260801 FORMAL (`plans/training_plan_mos_q24_s20260801.json`, 26 of 278 leaves differ from
     seed 1's, all seed / names / design binding); the hybrid EXPECTED only (init identity and weight null). The
     hybrid's lambda is measured once on its built init by the round's rule on MOS's eight registered batches, then
     frozen (`calibration.py`); 3.8 is never its placeholder.
  4. Sessions on DMR1's mechanism: `moi_prep` (one L40S: build, Q24 byte gates, relay, vLLM smoke with the plugin,
     calibration passes, engineering steps) and `moi_train` (one pod, two L40S, the existing pair chain; each arm under
     its own design: `Variant.design_for`; one relay root from the plans: `kind_relay_root`; the launcher by the
     session's kind). Issue checks refuse the pair until the init is adopted, the coefficient frozen, the formal plan
     derived and the engineering steps measured without an out-of-memory error.
  5. Quote (live 2026-12-27T20:12:01Z: committed $1,568.0867, $16.9133 left under $1,585, balance $16.9376, no pod, no
     volume): `moi_prep` expected $0.64, cap $1.5440 + $1.00 reserve (fundable now); `moi_train` expected $58.45
     (1,560.6 pod-minutes, the faster arm idle 321.4 min / $5.95 included), cap $73.0151 + $1.00. Both need $76.5591:
     short $59.65 under the cap and $59.62 against the balance (cap at least $1,645). Relay: 39.09 GiB free, the pair
     needs 60.22 GiB after the prep's 4.76 GiB: short 25.89 GiB; the four movable objects (FAA Q8 final and init, FAA
     Q24 final, Q24 + MOS seed-1 final; 26.32 GiB) listed with two options (relocate all four, or retire Q8 under 2.5
     and relocate the two kept finals), slack 0.44 GiB; nothing moved.
  6. Round 2 registered (`round.json :: round_2`): at >= 24 query heads the width-only route cannot reach ~1B at 36
     blocks (smallest legal 1,179,516,416); the hybrid route is feasible (from Q24: 13 blocks 981,146,368, 14 blocks
     1,026,699,264). Not prepared.
- Report: `docs/stages/stage-1/multi_operator_initialization/PREPARATION.md`.
- Not decided here: the grants, the project cap, the top-up, the relay option, any retirement or relocation.
- Revisit when: the maintainer reviews the preparation (moi_prep first; moi_train after the prep's review).

## 2026-12-28 (UTC) — MOI round 1 revised at $0: the 28-block FFN-4,864 hybrid replaces the 22-block candidate; round 2 re-registered; the preparation chain repaired

- Context: the maintainer's brief of 2026-12-28, on the preparation of ea2728d3: round 1's hybrid becomes Q24's 24
  query heads + FFN 4,864 + 28 parameter blocks on 36 logical positions (width first, then U-FL's uniform selection
  with the previous-kept fill and recurrent sharing; no recovery between; one full recovery after); the 22-block
  FFN-6,912 candidate is withdrawn but its history kept; no 24-block or other control. Round 2 re-registered: width-only
  ~1B, hybrid 2:1, hybrid 3:1, three questions, nothing prepared. Seven limited repairs of the preparation chain. $0:
  nothing granted, issued, built, calibrated, trained or evaluated; cap unchanged; no top-up; no storage bought; no
  relay object moved or retired.
- Decision:
  1. Structure from the real model classes (`structure.py`; `round.json :: configuration`, the maintainer's choice,
     not a rule): teacher 4,022,468,096 -> width 2,488,925,696 (deletes 1,533,542,400) -> depth 2,022,266,368 (deletes
     466,659,328); r = (P_teacher - P_width) / (P_width - P_final) = 3.2862 ("approximately 3:1", of the deleted
     counts; not adjusted); against Q24 2,028,862,976: -6,596,608 (-0.325%). Kept (1-based) 1-3, 5-7, 9-12, 14-16,
     18-20, 22-24, 26-29, 31-33, 35, 36; deleted 4, 8, 13, 17, 21, 25, 30, 34, each executed by the previous kept
     block (8 blocks run twice, 20 once). FFN 4,864 per block from FAA's full score table (`18aa9d88...`, the same
     input identity; no statistics pass); Q24's 3,200 neurons inside every block's set; boundary gap 3.4e-6, no tie.
     Training FLOPs per token 1.114 x Q24's (DERIVED). The 22-block candidate is `round.json :: superseded` and
     `design.json :: design_history` (files at ea2728d3); its expected plan removed from the tree; none of its figures
     carried over.
  2. Plans: seed 2's formal plan re-derived (unit config unchanged; 26 of 278 leaves differ from seed 1's, all seed /
     names / design binding: the design's sha256 moved with the round's text); the hybrid's expected plan
     `plans/expected/training_plan_moi_ffn4864_q24_u28.json` (81 of 294 leaves differ from Q24 + MOS's, all declared).
     `module_output.py` unchanged this round: the compat record re-derives identical (EQUAL).
  3. Repairs (`prep_driver.py`, `launch.py`, `calibration.py`, `quote.py`; no new framework): (1) the calibration's
     student and trainer released before the engineering cases (`release`), a load failure recorded per case with its
     phase; (2) the launcher's real .tgz taken over with MOS's manifest and chain checks (`take_over`), a missing,
     unreadable, foreign, tampered or evidence-free source refused, the old attempt's report / takeover / engineering
     left behind; (3) one host plan (`resource_plan`): the driver's gate and the pre-setup admission both read it --
     need 39.2 GB at the calibration passes, admission 86.8 GB (setup's measured 47.6 GB + the need), disk 17.5 GB free
     / 67.5 GB quota; the old constants (48 GiB / 62 GB / 60 GB) could not hold together; (4) the engineering record
     must hold every registered case with its registered valid steps on the registered worst batch
     (`engineering_problems`); (5) the quote by current state (`prep_state`): adopted, completed or durable-not-adopted
     preps not re-priced, an init already on the relay not added, stray objects at their size; (6) disk in bytes from
     the object records (the Q24 init had entered as 4.06 bytes); (7) tests and $0 dry runs of the real entries.
  4. Quote (live 2026-12-28T07:58:21Z: committed $1,568.0867, $16.9133 left under $1,585, balance $16.9376, no pod, no
     volume): `moi_prep` expected $0.63, cap $1.5243 + $1.00; `moi_train` expected $52.48 (1,401.2 pod-minutes, the
     faster arm idle 162.0 min / $3.00 included), cap $66.1483 + $1.00. Both need $69.6726: short $52.76 under the cap
     and $52.73 against the balance (cap at least $1,638). Relay: 39.09 GiB free; the prep adds 3.77 GiB; the pair
     needs 60.26 GiB (one 1 GiB margin): short 24.94 GiB. The four candidates hold one unique LFS object each, none
     shared: 26.32 GiB freed by either option, slack 1.38 GiB; the relocation tool's dry run passes for all four (dev
     box after option A 30.89 GiB, option B 42.10 GiB).
  5. Round 2 (`round.json :: round_2`): three candidates, three questions, the common rules; no head minimum (round 1's
     24 does not bind it); width-only ~1B is reachable at 8 or 16 heads (structure.py :: round_2), so the earlier
     infeasibility read only the >= 24-head constraint.
- Report: `docs/stages/stage-1/multi_operator_initialization/PREPARATION.md`.
- Not decided here: the grants, the project cap, the top-up, the relay option, any retirement or relocation.
- Revisit when: the maintainer reviews the revised preparation (moi_prep first; moi_train after the prep's review).

## 2026-12-28 (UTC) — moi_prep authorized; the takeover's source verification and the quote's accounting corrected first

- Context: the maintainer's brief of 2026-12-28 (second): the science unchanged (moi_ffn4864_q24_u28; Q24 + MOS seed
  20260801 at 3.8; round 2 registered only). First repair the takeover's source verification and correct the quote;
  then, with the checks passing and the live quote inside it, issue and run `moi_prep` without stopping for ordinary
  engineering repairs. Authorized: kind `moi_prep`, per-session cap $1.5243, the kind's cumulative cap $1.5243 over
  every attempt and redraw, teardown reserve $1.00 (closeout only), one secure L40S at most $1.11/h for the pod, 100 GB
  Container Disk, no network volume, any datacenter passing the existing admission. NOT authorized: moi_train, round
  2, a top-up, a project-cap change, any relocation or retirement (storage option A stays the direction for later).
- Decision:
  1. Takeover (`prep_driver.source_chain` / `take_over`): with a manifest every taken file must be one it names at the
     bytes it names (report.json and restored.json included), the takeover record's and the report's run must be the
     manifest's source run, report and takeover record must agree on run and chain; everything is checked BEFORE any
     file is left behind or any run admitted; a refused source leaves none of its files. Directory sources keep the
     same record checks without the hashes.
  2. Quote: the dev box's prep evidence is deducted only while still to be written (`dev_box_writes`); setup's disk is
     the MEASURED footprint (55,778,963,456 bytes at mos_numerics_20261226_170807's gate, teacher included) and the
     teacher is never added beside it (pair peak 191.1 GB, prep quota 73.3 GB); an init counts as on the relay only
     when the live listing shows every bound file at its identity (`presence`).
  3. Live 2026-12-28T09:40:52Z: committed $1,568.0867, $16.9133 left under $1,585, balance $16.9376, no pod, no
     volume; moi_prep expected $0.63, cap $1.5243 (= the authorization): issue.

## 2026-12-28 (UTC) — moi_prep attempt 1 failed before the build ($0.1509); repaired at $0; the next attempt needs $0.1155 more than the kind's ceiling: stopped for the maintainer

- Context: `moi_prep_20261228_094253` (session commit a08c831d), issued at $1.5243 under the moi_prep grant.
- What happened: pod xk981veovtmr3y (L40S, US-NC-1, $1.09/h, 188 GB container admitted against 86.8 GB); setup 1.8
  min; the contract, host gate (container 188e9 limit, 43.5e9 used) and fetch passed; the build's teacher load failed
  on an empty adapter registry (`register_builtin_adapters()` never called). Pod deleted at 09:58:19Z, provider
  confirms gone; $0.1509 recorded (8.2 min). Diagnosis `runs/moi_prep_20261228_094253/closeout/diagnosis.md`.
- Decision:
  1. Repair: `prep_driver.main` registers the built-in adapters first; a fresh-process regression test (registry
     empty before, resolvable at `run`) fails on the unrepaired driver.
  2. The quote prices the next attempt from this kind's own measurements (contract and host 0.12 min, fetch 0.42 min
     replace the assumed 1.0 and the borrowed 0.68) at the registered 1.5x bound: driver 25.0 min, cap $1.4889. With
     the $0.1509 spent, the kind needs $1.6398 cumulatively against the granted $1.5243: short $0.1155. Fitting the
     remaining $1.3734 would need a 19.0-minute driver window (1.13x the expected 16.7 min), the shortened window the
     maintainer excluded: not issued.
  3. Setup's disk is now read from this attempt's own gate (55,801,733,120 bytes, the largest reading).
- Live 2026-12-28T10:05:16Z: committed $1,568.2376, $16.7624 left under $1,585, balance $16.7896, no pod, no volume.
- Not decided here: the moi_prep ceiling (+$0.1155 at least), and everything after (moi_train, its cap, the relay).
- Revisit when: the maintainer decides the prep's ceiling; then attempt 2 under a new run id (nothing reusable from
  attempt 1).

## 2026-12-28 (UTC) — moi_prep ceiling raised to $1.6398; attempt 2 failed at the mapping's save ($0.1513), repaired at $0; the next attempt is $0.1513 over the new ceiling: stopped for the maintainer

- Context: the maintainer's decision of 2026-12-28 on 1abde9c0: 「moi_prep 累计上限提到 $1.6398，继续 attempt 2」.
  Written as the grant's supplement attempt2 (`launch.py grant-supplement`: per session $1.4889 = the live quote's
  cap; cumulative $1.6398 including attempt 1's $0.1509; the base grant unchanged).
- What happened: `moi_prep_20261228_103258` (session commit ee81f643; L40S US-TX-4, 188 GB admitted): setup 2.0 min,
  gate, fetch and the teacher's load passed (attempt 1's repair held); the mapping's save failed in SOB1's
  `mapping_manifest`, which looks the arm up in SOB1's bound design. Pod deleted 10:43:14Z, provider confirms gone;
  $0.1513. Diagnosis `runs/moi_prep_20261228_103258/closeout/diagnosis.md`.
- Decision:
  1. Repair: `prep_driver.save_mapping` (no design lookup; no width projection, `mapping.json` only); the contract
     refuses unless SOB1's package rule and teacher, which the smoke's packaging reads, are MOI's.
     `build` -> `persist` now runs end to end in a test on a tiny world (driver's own code; teacher source and relay
     stand-ins); it reproduces this attempt's failure on the unrepaired driver.
  2. The quote reads the grant as the issuer does (its supplement applied).
  3. Next attempt at the registered bound: $1.4889; the kind has spent $0.3022: cumulative $1.7911 against $1.6398,
     short $0.1513. A window that fits the remaining $1.3376 (about 18 driver-minutes, 1.09x the expected 16.7) is
     the excluded shortening: not issued.
- Live 2026-12-28T10:51:42Z: committed $1,568.3889, $16.6111 left under $1,585, balance $16.6411, no pod, no volume.
- Not decided here: the prep's ceiling (at least $1.7911 cumulative), and everything after it.
- Revisit when: the maintainer decides the prep's ceiling; then attempt 3 under a new run id.

## 2026-12-28 (UTC) — moi_prep COMPLETE on attempt 3 ($0.3912; the kind $0.6934 of $5.00): init adopted, lambda = 0.019 frozen by the rule, the formal plan derived; stopped at the formal training review

- Context: the maintainer's decision of 2026-12-28 on b7e8d0fb: 「直接给你5美元，继续直到成功，然后给我完整报告」, read
  conservatively as moi_prep's cumulative ceiling $5.00 (attempts 1-2 included), each session at most $1.4889. Written
  as the supplement attempt3, chained to attempt2 (`study_engineering.supplement_chain`: a later supplement binds the
  one before it; MOS's test now states the chain).
- `moi_prep_20261228_110428` (session commit 3bec2cd5): three capacity refusals ($0), then pod j0hl9jc3wlfnlo, L40S at
  $1.09/h, 188 GB container admitted; setup 1.8 min; teacher on the GPU in 7.6 s; build, gates, relay copy (verified),
  init record, vLLM smoke (121.5 s, 2 x 32 tokens, finite), the eight batches (44-50 s each), both engineering cases;
  ALL_DONE 11:38:48Z; teardown gate clean, pod deleted 11:42:32Z, provider confirms gone; 21.27 min, $0.3912.
- Results:
  1. Init: model.safetensors 761ba4aa..., 2,022,266,368 parameters (28 blocks, 36 logical positions); the width
     intermediate 2,488,925,696 (counted, not saved); Q24 gates all bit-equal (28 blocks x 8 attention tensors, 3,200 Q24
     neurons per kept block, embedding and final norm); the recurrent reload finite, every parameter once, 72 terms on
     36 logical positions; relay prefix .../moi_ffn4864_q24_u28/init/3c8b051ded69d10a re-downloaded and re-hashed.
     Adopted (`inits/moi_ffn4864_q24_u28/init_record.json`, 80c4eaf2...; the smoke record merged in, both source files
     bound by sha256 -- adoption had read the init record alone: repaired at $0, tested on the real evidence).
  2. Coefficient: rho per batch 14.92, 72.66, 96.95, 10.33, 12.71, 11.99, 13.46, 7.48; median 13.0843; lambda =
     round_2sig(0.25 / 13.0843) = 0.019, FROZEN (`coefficient.json`, 9f24be6e...). Descriptive: the FFN pass carries
     rho (rho_FFN 7.4-96.9), the attention pass about 0.03 (Q24's order); cos(base, aux) -0.016..0.108; the joint term
     within 1.1% of the split sum. MOS's Q24 measurement for contrast: median 0.0663, lambda 3.8.
  3. Engineering (one L40S, the teacher resident): typical 6 steps, median 6.72 s (first 11.56 s), peak allocated
     39.82 GiB, reserved 43.57 GiB, 0.28 GiB free after; worst 3 steps, median 9.28 s, 39.84 / 42.77 / 1.09 GiB; no
     out-of-memory error. Host (cgroup v2, limit 188 GB): 42.59 GB used at the gate, peak 86.17 GB (page cache counted);
     pinned 12,884,901,901 bytes (the plan's 12 GiB exactly). Disk: setup left 55.80 GB; 42.94 GB free at the end.
  4. Formal plan `plans/training_plan_moi_ffn4864_q24_u28.json` (929da0a8...): 28 of 291 leaves differ from the
     expected plan, every one FORMAL_ONLY (`results/moi_plan_formal_vs_expected.json`); 73 of 292 from Q24 + MOS's,
     all declared. Repairs on the way, $0: the expected plan kept as committed once the coefficient is frozen; MOI's
     init record schema registered as a checkpoint-binding record (`initialization_provenance.INIT_RECORD_SCHEMAS`).
  5. Re-quote (live 11:48:56Z; the hybrid's step ratio MEASURED 1.0604 = 6.724 / 6.341 s): moi_train expected $50.21
     (1,340.5 pod-minutes; the faster arm idle 101.3 min, $1.87), cap $63.5329 + $1.00; single-arm caps $31.3209 /
     $28.8894; committed $1,568.7801, $16.2199 left under $1,585, balance $16.2522: short $48.31 (cap >= $1,634).
     Relay 35.11 GiB free (the new init 3.77 GiB and three session bundles added); the pair needs 60.26 GiB: short 25.15
     GiB; option A frees 26.32 GiB (slack 1.17).
  6. `launch.train_ready`: every check stands. moi_train is NOT authorized and was not issued.
- Not decided here: moi_train (grant, cap, top-up), the relay option.
- Revisit when: the maintainer reviews this result for the formal training.

## 2026-12-28 (UTC) — The calibration's descriptive readout ($0): the FFN error at logical position 8, and what 2.5 and 0.019 are

- Context: the maintainer's brief of 2026-12-28: a $0 diagnostic supplement and report revision; lambda 0.019, the
  init, the raw measurements, the analysis, the frozen record and the formal plan unchanged; no loss change, no search,
  no hard check restored, no GPU.
- Decision / result (`calibration.py readout` -> `results/moi_calibration_readout.json`; every source file by path and
  sha256; the hybrid's eight records the bytes the analysis verified):
  1. Weighted ratio 0.019 x rho: median 24.86% (wording now: on the eight registered initialization batches, the median
     ratio of the weighted auxiliary gradient norm to the base gradient norm is about 24.9%), range 14.2%-184.2%,
     batches 1212 and 2425 at 138.1% and 184.2%; raw parameter-gradient norms, not AdamW contributions, not a
     training-wide share; descriptive, no threshold.
  2. Per batch: rho, 0.019 x rho, each half's mean loss as the objective weights it (never re-normalized), the 8th
     logical position's FFN share of all FFN error (92.3%-98.7%; Q24 at the same batches 1.6%-2.1%) and its mean
     relative error (1,398-3,909; Q24 0.97-1.19). Batch 2425 equals the review's figures: 3,909.289 vs 1.133;
     98.67% vs 1.76%; FFN aux gradient 34,651.74 vs 44.67; base 357.42 vs 2,155.02 (fixed batch, untrained init).
  3. The position is logical, not a block: index 7 runs block 5 (copied from T6), its second call, against T7 -- the
     registered previous-kept fill; no implementation or mapping defect found.
  4. Confirmed: the FFN error concentrates there and the FFN aux gradient grows; the base gradient shrinks too (rho moves
     on both sides). Not confirmed: the mechanism. From the teacher side only (MOS's row arrays of the same teacher and
     tokens, sha256-checked): T7's FFN energy is not unusually low (min 7.7-12.2, median 72-103, 7th-8th lowest of 36),
     so the mean ||s - t||^2 there is at least 13,000-36,000; the hybrid's own outputs were not recorded, so magnitude,
     direction, the second call's input distribution or the shared parameters' gradient sum are not attributed.
  5. History (`depth_recurrence/results/v3_mse_diagnostic.json`): V3-MSE token rho median 0.0896; 2.5 gave about 22.4%;
     25% exactly needed about 2.80; R-FL and U-FL kept 2.5 as V3-MSE-R's fixed recipe to compare layer selections. The
     whole post-residual hidden state vs the pre-residual attention / FFN outputs: different vectors, denominators and
     gradients -- 2.5 and 0.019 are not comparable as numbers. Q24 seed 2 keeps 3.8; the hybrid is calibrated once.
- Report: PREPARATION.md section R.3 (rewritten). moi_train, money and storage still await the maintainer.

## 2026-12-28 (UTC) — moi_train authorized; storage option A executed (26.322 GiB freed, every byte kept); the pair re-quoted

- Context: the maintainer's brief of 2026-12-28 (after the top-up): the diagnostic supplement accepted; moi_train
  authorized: expected $50.21 (the pre-issue quote decides), per-session and cumulative cap $63.5329 over every
  attempt, reserve $1.00, project cap $1,585 -> $1,635, one pod with two secure L40S (one independent trainer each,
  released by the barrier; not DDP) at most $2.22/h, a single-arm continuation at most $1.11/h and 150 GB, 200 GB for
  the pair, any datacenter with stock, no network volume. Storage option A authorized. The prep's and closed kinds'
  remainders do not move into moi_train.
- Verified read-only (13:12:44Z): balance $66.2522 (+$50.00), committed $1,568.7801, no pod, no volume.
- Wording revisions ($0): the lower bound is derived from the old MOS session's sealed teacher energies (not a
  measurement of the hybrid's absolute error; the sessions' teacher outputs not bit-compared); the memory and step
  times come from the lambda = 1.0 engineering cases on throwaway copies (the lambda 0.019 trajectory and the whole-run
  peak not measured); 1.0604 is the two engineering cases' median step ratio.
- Option A (`relocate.py`, the verified tool with this round's decision, record `storage/relocation_option_a.json`,
  tombstone prefix `relay_moi_option_a_*` and reason, bound at 80a454b8): FAA Q8 final, FAA Q8 init (weights and
  config; its 1 MB mapping file stays at the prefix), FAA Q24 final and Q24 + MOS seed 1 final downloaded in full,
  every file re-hashed, the safetensors read back and the structure checked (2,005,270,016 / 2,028,862,976
  parameters, 36 layers, F32 finals, BF16 init); retention records moved to the dev box; tombstones first; each
  relay copy removed (one LFS object each, none shared), confirmed absent, the local copy re-hashed after: 26.322 GiB
  freed exactly as computed. Live 13:55:52Z: relay 61.42 GiB free (26.09 used), dev box 30.68 GiB free.
- Re-quote (live 13:56:56Z): moi_train expected $50.21 (1,340.5 pod-minutes, the faster arm idle 101.3 min, $1.87),
  cap $63.5329; the relay fits the pair's 60.26 GiB (slack 1.16 GiB); container disk 191.1 of 200 GB.

## 2026-12-28 (UTC) — moi_train attempt 1 failed 5 s into the pair (engineering); repaired; attempt 2 at the provider's list price

- `moi_train_20261228_135952`: 61 capacity refusals ($0) from 14:02Z; pod `md563gqfvc02lb` created 19:08:07Z in
  EU-NL-1 at $2.18/h (2 x secure L40S); setup 3.4 min; driver started 19:16:20Z. The Q24 + MOS seed-20260801 arm
  (GPU 1) died at 19:16:22Z: `train_driver.main` picked the authorization's loader by the ARM (`launcher_of(arm)`:
  MOS), and MOS's loader refused kind `moi_train` ("not a kind of MOS"). The pair aborted; the hybrid's engine check
  had PASSED (19:23:02Z) and it stopped at its barrier. Pod deleted 19:26:11Z, provider confirms gone: 18.1 min,
  $0.6661 all-in ($0.6578 GPU + $0.0083 container disk). Nothing trained, nothing to reuse.
- Cause: MOI's pair is the first that trains an arm of ANOTHER study (MOS's `mos_q24`) under a new study's kind; the
  existing test checked `launcher_of(arm, kind)`, not the driver's real call, which looked up the class before the
  kind. Repair: `train_driver.read_authorization` reads the kind the file names, picks that study's loader, and
  requires the loaded kind to be the one that picked it; regression test with a mutation that reproduces the failure
  (`test_moi.py::test_the_train_driver_reads_its_artifact_under_the_kinds_study`); DMS seed 2's driver harness now
  writes the artifact file it stands in for. No science, plan, coefficient or stopping rule changed.
- Money: the kind envelope leaves $62.8668 ($63.5329 - $0.6661). The pair's unshortened window (1,564.7 driver
  minutes, hard bound 1,696.1 min) prices at $63.5329 all-in at the granted $2.22/h ceiling, $62.9675 at $2.20/h and
  $62.4021 at $2.18/h -- the provider's list price for two secure L40S (2 x $1.09), the price attempt 1 was drawn at.
  Attempt 2 is issued at --max-price 2.18 (inside the granted <= $2.22/h), the same window and plan; nothing
  shortened, no cap raised. After it, $0.46 of the envelope is left: a third full window would not fit, so
  before the launch the real driver's `main` is run on the dev box for BOTH arms with attempt 2's real artifact and
  the committed plans, up to the training call (only the teacher lookup, the GPU engine check and the trainer stood
  in).

## 2026-12-29 (UTC) — moi_train attempt 2 stopped by the maintainer; kind closed; Robust MOS Calibration prepared at $0

- `moi_train_20261228_193605` (session commit 31361ab3): 42 capacity refusals ($0) from 19:39Z; pod `s5299ycmwdy119`
  created 23:10:03Z at $2.18/h; a slow host (SSH after 12.0 min; relay downloads about 10 MB/s; setup 24.4 min,
  attempt 1's host took 3.5); the hybrid's engine check 16.7 min (PASSED 00:03:50Z); barrier release and TRAIN_START of
  both arms 00:04:05Z. Measured 6.93 s/step (hybrid) and 6.62 s/step (Q24 + MOS seed 20260801); 43.7 / 44.1 GiB of
  the L40S's 46 GB. Save points at step 1104: the pair's one relay lock serialized them; Q24's upload + verifying
  download took 1.9 h; the hybrid's verifying download stalled (the xet client stopped reading at 05:38:58Z) and was
  killed at its 3.06 h bound (07:03:17Z, RELAY_UPLOAD_UNCERTAIN, the registered behaviour); its 5.2 GiB leftover
  scratch directory removed with no handle open (07:03:39Z).
- Maintainer orders: (1) stop the hybrid arm -- its module-output MSE stayed at 1.00-1.14 from about step 100 under
  the fixed lambda 0.019 recipe; keep Q24 + MOS seed 2; (2) stop the whole task, seed 2 included; (3) the revised
  brief: cancel both arms' continuation, retries, resumption and formal evaluation; prioritise the robust MOS
  calibration. Executed: SIGTERM to the hybrid trainer's PID only (07:23:03Z; last logged step 3770; every process
  of the pod shared one process group, so nothing group-wide was signalled), SIGTERM to the Q24 trainer's PID only
  (07:33:50Z; last logged step 4040); both trainers' own logs, configs and run manifests copied to the dev box
  (`runs/<run>/evidence/<unit>/train_at_stop/`); pod deleted by the operator (07:35:02Z), the launcher read
  POD_GONE (07:35:58Z), EXIT=11, its watchdog gone; the account holds no pod and no volume.
- What survived: the relay holds the hybrid's step_001104 (5 files; its verifying download on the pod never finished;
  stream re-hashed on the dev box after the stop, all 5 match the uploader's sha256 at 08:24:37Z,
  `closeout/relay_verify_after_stop.json`), Q24's step_001104 (verified and
  handed off), Q24's step_003312 PARTIAL (4 of 5 files, no trainer_state.pt: not a resumable save point), and the
  hybrid's untrained init. Lost with the pod: both arms' local step_003312 (the only complete copies; the
  maintainer's stop order came before an off-pod copy could finish -- pod to dev box measured 0.75 MB/s, about 8 h).
- Money: the emergency path (POD_GONE) records no cost, so `runtime/session.json :: cost` was written from the
  runner's own start (createdAt 23:10:03.725Z) to the POD_GONE read (07:35:58Z), 505.9 min, marked `reconstructed`,
  and the closeout re-run: $18.6121 all-in ($18.3812 GPU + $0.2308 disk). Kind total $19.2782 of $63.5329; the
  $44.2547 left is VOID. Provider REST v2 (`budget/provider/runpod_billing_v2_2026-12-29T1001Z.json`), fully posted:
  $19.2400 for both pods (attempt 1 $0.6583; attempt 2 $18.5818 for 505.0 billed minutes against the recorded
  $18.6121), equal to the balance's fall over both attempts; at 09:58Z the account held no pod, volume or endpoint,
  spent $0/h and its balance ($47.0122) had not moved since 07:57Z. moi_train CLOSED
  (`approvals/moi_train_grant.json :: kinds.moi_train.closed`), both arms MAINTAINER_EARLY_TERMINATION: no formal
  comparison, not a structural NO_GO of the hybrid, not a finding that lambda is the only cause, no cross-seed
  evidence for Q24. Q24 + MOS seed 20260726 stays the comparator.
- Robust MOS Calibration (maintainer brief 2026-12-29, $0): design `configs/.../robust_calibration.json` (its own
  identity beside round 1's); rule `persistent_upper_outliers/log1p_modified_z_v1` (`src/aadistill/training/
  module_outliers.py`: log1p, modified z by MAD > 3.5, upper side only, at least 5 of the 8 registered batches,
  attention and FFN independently, logical position x module type; boundary rules: non-finite refused, fewer than 5
  terms not testable, MAD = 0 -> 1.2533 MeanAD, every value equal -> none, an empty retained set refused). Applied to
  the sealed records (`robust_calibration.py analyze`, `results/moi_robust_outliers.json`): Q24 + MOS none (FFN
  position 3 in 4 of 8, attention 31 in 1 of 8), its sealed gradients give lambda 3.8 again (raw 3.7685); the hybrid's
  FFN at logical positions 3, 4, 7, 13 (0-based; 7, 8, 8, 8 of 8 batches), attention none (31 in 2 of 8, FFN 15 and
  16 in 4 of 8); the four carry 98.2% of the FFN term and 95.75% of the joint MOS (batch medians), the joint MOS
  29.2 -> 1.30. Frozen once before any gradient re-measurement (`configs/.../robust_exclusion.json`).
- Core: `loss.module_output.excluded_terms` (excluded terms not built, each point re-averaged over its retained
  terms, no parameter frozen, no path cut; absent = the term before, bit for bit) with its tests; the compatibility
  records `results/moi_mos_compat.json` (ordinary path vs the sealed a2f93d21) and `results/moi_robust_compat.json`
  (recurrent path vs the hybrid calibration's a09214c4) EQUAL on CPU -- so MOS's 3.8 and the hybrid's sealed
  0.019 calibration still stand for the computation they measured (`calibration.identity_matches`).
- GPU chain prepared, NOT granted, NOT issued: kind `moi_recal` (`recal_session.json`, `recal_driver.py`: the
  hybrid's four MOS gradient passes per registered batch at the adopted untrained init 761ba4aa with the frozen set
  excluded; the base and attention passes re-measured beside the sealed ones as the reuse check; nothing built,
  smoke-tested, engineered or trained); readout `recal_analysis.py lambda` (lambda_robust = round_2sf(0.25 / median
  rho_robust), the full and robust ratios, lambda_robust times each, attention / FFN norms; COMPUTED, not frozen).
  Quote (live 07:57Z, `results/moi_recal_quote.json`, `plans/proposal_moi_recal.json`): one secure L40S at <= $1.11/h,
  100 GB container disk, no volume; expected 21.7 billed minutes, $0.41; cap $1.7151 all-in (driver bound 36.5 min =
  1.5 x the measured 7.1 + the init's relay fetch at the plan's 2.6 MB/s floor 25.9 min; hard stop 90.3 min); need
  $2.7151 with the $1.00 reserve; balance $47.0122, $46.9417 under the $1,635 project cap. Q24 needs no GPU work.
  READY_FOR_REVIEW.

## 2026-12-29 (UTC, second brief) -- the robust recalibration's chain repaired at $0; moi_recal authorized

- Decision (maintainer, 2026-12-29): the Robust MOS Calibration of 16f8870c ACCEPTED -- the method, the outlier
  results and the frozen sets (Q24 + MOS none; `moi_ffn4864_q24_u28` FFN [3, 4, 7, 13], attention none; the hybrid's
  robust term over all 36 attention terms and the 32 retained FFN terms). Five problems repaired first, at $0, then
  `moi_recal` run inside the brief's grant. No retraining, no Q24 second seed, no round 2, no Q24 GPU work.
- Repairs (`docs/stages/stage-1/multi_operator_initialization/ROBUST_CALIBRATION.md` section 7):
  1. the pod's contract reads the issued tree only (`recal_driver.bound_problems`, `execution_problems`; the analysis,
     the sealed calibration's result and the compatibility record bound in `launch.recal_conditions`); the dev box's
     raw re-hash stays the issuer's (`launch.recal_ready`);
  2. the takeover through moi_prep's mechanism, extracted to `takeover.py` (manifest and report schema added),
     `prep_driver.py` left byte for byte (it is the sealed 0.019 calibration's implementation identity) and held to it
     by parity;
  3. the readout's set equality of each pass's supervision terms with what the config and layout derive, the
     registered batches once each, rows, recomputed finite Gram entries, positive norms, unchanged parameters and the
     reuse identity -- integrity checks, no ratio threshold;
  4. shared: `SessionRunner.settle_cost` books every path out once (POD_GONE included), conservative until posted,
     the cap when the runtime is unknown, never zero;
  5. shared: relay transfers told stalled from slow by byte progress (`durability.stall_seconds` 900 s), a stalled
     verify killed, cleaned and verified again (never re-uploaded or re-priced), small evidence on its own thread,
     the relay lock narrowed to admission, intent, state changes, handoff and removals (leases guard the copies
     outside it). Real large-object transfers are not validated by these $0 tests.
- Grant (the brief's terms): kind `moi_recal`, expected $0.41, per-session cap $1.7151, the kind's cumulative cap
  $1.7151 over every attempt, $1.00 teardown reserve (teardown only), one secure L40S at <= $1.11/h for the whole pod,
  100 GB container disk, no network volume, any datacenter with stock, project cap unchanged at $1,635; funded by its
  own grant, never by moi_train's or moi_prep's void remainders; no top-up. Live before the grant (12:08:04Z): balance
  $47.0122, $46.9486 under the project cap, no pod, no volume.
- Outcome (2026-12-29): `moi_recal_20261229_201109` COMPLETE on its first attempt (issued at 472fd958's grant, session
  commit 452e58bc, bundle `aad_autoinit_452e58bc.bundle`, launch dry run passed): pod xi6xhg86f5fvo5, one secure
  L40S in EUR-IS-1 at $1.09/h, created 12:13:57Z, the pod's portable contract CONTRACT_OK 12:20:10Z, the eight
  registered batches 12:22:21Z-12:29:05Z (none reused: a first attempt), deleted 12:31:50Z with the provider's
  confirmation; 17.88 min, $0.329 all-in (GPU $0.3249 + disk $0.0041; the runner's own teardown settlement). Every
  pass built the derived terms (0 / 36 / 32 / 68), the parameters' fingerprint unchanged, no optimizer step.
- Reading (`recal_analysis.py lambda`, `results/moi_robust_lambda.json`, problems none): median rho_robust 0.03487
  (0.02737-0.04967); lambda_robust = round_2sf(0.25 / 0.03487) = round_2sf(7.1696) = 7.2, COMPUTED, NOT frozen.
  Applied to the full MOS kept for training, lambda_robust x rho_full = 94.2 at the batch median (53.8-698.0);
  lambda_robust x rho_robust 0.251 (0.197-0.358). The base and attention norms reproduce the sealed session within
  +0.021% / +0.026% at the median (base -0.026% to +0.088%, attention -0.254% to +0.280%). No rule changed on the
  reading; a fixed coefficient, a warmup, dynamic weights or a training-time exclusion is the maintainer's next
  decision.
- Money: moi_recal CLOSED (`approvals/moi_recal_grant.json :: kinds.moi_recal.closed`), $0.329 of $1.7151; the $1.3861
  left and the $1.00 reserve VOID. Provider at 12:33:35Z: the pod not yet posted; the balance fell $47.0122 ->
  $46.6870 ($0.3252) over the session. Committed $1,588.3804, $46.6196 under the $1,635 project cap; no pod, no
  volume. Stopped at the robust calibration's review: no training, no Q24 second seed, no round 2.

## 2026-12-29 (UTC, third brief) -- the robust MOS recovery recipe: lambda 7.2 frozen; prepared at $0, READY_FOR_REVIEW

- Decision (maintainer, on 6fc721d5): the robust calibration's result and the engineering repairs ACCEPTED; the
  hybrid's formal recovery recipe CHANGED -- the outlier exclusion is used in training as well: 0.25 CE + KD + 7.2 x
  L_MOS^robust (the frozen exclusion: attention none, FFN [3, 4, 7, 13]; 68 terms on the hybrid's layout), the set and
  the coefficient fixed for all 9,701 steps (no dynamic detection, no reselection, no warmup, no dynamic or grouped
  weights). From the adopted untrained init 761ba4aa, seed 20260726, one L40S; comparator Q24 + MOS seed 20260726.
  No re-measurement, no coefficient search, no continuation of the stopped lambda = 0.019 training, no Q24 second
  seed, no round 2 preparation.
- Frozen: `configs/.../robust_coefficient.json` (7.2; the measurement `results/moi_robust_lambda.json` stays COMPUTED,
  unchanged; round 1's `coefficient.json` 0.019 stays the stopped run's historical record). 7.2 applies to the robust
  MOS ONLY -- never to the full 72-term MOS, another exclusion or another model. Design
  `configs/.../robust_recipe_design.json` (the hybrid's design with only the recipe's keys replaced), plan
  `plans/training_plan_moi_ffn4864_q24_u28_rmos.json` (12 leaves differ from round 1's formal plan, each registered:
  `results/moi_plan_diff_robust.json`), kind `moi_robust_train` (`robust_train_session.json`: one secure L40S, 150 GB,
  no volume, its own grant), its own run names and relay root `durable/stage1_multi_operator_initialization_rmos`.
- Core: `loss.module_output.diagnose_excluded` -- the excluded terms' errors read without gradient on the same
  forwards (`module_diagnostic`: per point retained / excluded / full means, the full MOS, the robust and weighted
  robust MOS; `module` stays the optimized robust term). Off: bit for bit; on: every gradient and update unchanged.
  The three frozen measurements (MOS 3.8, round-1 0.019, moi_recal 7.2) bind module_output.py and train.py: each
  difference certified by an EQUAL record (`results/moi_rmos_compat.json` cross-tree from 452e58bc on three paths;
  `moi_mos_compat.json`, `moi_robust_compat.json` regenerated).
- Quote (live 14:17:55Z, `results/moi_robust_quote.json`, `plans/proposal_moi_robust_train.json`): the hybrid's measured
  6.949 s per step (moi_train_20261228_193605) x 9,701 = 1,123.5 min; expected 1,253 billed minutes, $23.61; cap $30.7076
  all-in (driver bound 1,501.4 min, hard stop 1,628.5 min) = the kind's cumulative cap; need $31.7076 with the $1.00
  reserve; balance $46.6870, $46.6196 under the $1,635 cap: no money shortfall.
- Storage BLOCKS the issue: the relay holds 14.17 GiB free (73.35 GiB used), the recipe's peak needs 40.41 GiB --
  a 26.24 GiB shortfall. Not resolved here (no retirement, deletion or purchase without the maintainer): the options
  (relocating the stopped hybrid's step_001104 to the dev box and relocating or retiring Q24 seed 2's non-resumable
  partial step_003312, or retiring Q24 seed 2's save points) are in `ROBUST_RECIPE.md` section 7. The dry-run issue
  refuses on the relay alone; every other check passes.

## 2026-12-29 (UTC, fourth brief) -- dead checkpoints retired; moi_robust_train authorized

- Decision (maintainer, on 9d80b4f3): the robust MOS training plan, the frozen coefficient, the implementation and the
  single-L40S quote ACCEPTED; the relay made room by RETIRING the stopped runs' intermediate checkpoints (not the A / B
  / C relocations); then moi_robust_train issued and run through training, both evaluations, the analysis and the
  closeout. No Q24 second seed, no recalibration, no other candidate, no round 2.
- Retired (`storage/retirement_round1_savepoints.json`: decision, identity against the uploaders' records, consumer
  audit, tombstones written first; `relay.remove`, whole prefix; the listing read back): the hybrid's lambda = 0.019
  step_001104 (21,155,875,675 B), Q24 + MOS seed 2's step_001104 (21,235,126,648 B) and its incomplete step_003312
  (8,115,497,416 B) -- 50,506,499,739 B (47.04 GiB) of unique LFS objects freed, none shared with a kept path. Also 14
  session bundles of ended sessions (`retire_relay_bundles.py`, commits on the remote; 1,069,113,399 B;
  `logs/maintenance/inventories/relay_bundle_tombstones_20261229.json`). Kept: the hybrid's untrained init
  (761ba4aa..., verified on the relay), every final (the four option-A finals on the dev box), every record, log and
  run identity. Relay after: 62.20 GiB free (25.31 GiB used, 15:20:40Z); dev box 30.83 GiB free.
- Grant (`approvals/moi_robust_train_grant.json`, the brief's terms): expected $23.61, per-session and cumulative cap
  $30.7076, $1.00 teardown reserve, one secure L40S <= $1.11/h, 150 GB container disk, no volume, any datacenter, the
  project cap $1,635. Live before the grant (15:19:53Z): balance $46.6870, $46.6237 under the cap, no pod, no volume.
- Correction (maintainer): the full MOS's L40S memory measurement is a REFERENCE for the robust recipe, not a bound on
  the diagnostic path's peak; the CUDA memory, step pace and sync cost are measured in the formal run itself.

## 2026-12-30 (UTC) -- moi_robust_train_20261229_232138 COMPLETE: Q24 + MOS better in thinking mode, not distinguished in non-thinking (registered decision); kind closed; at the maintainer's result review

- Run (`runs/moi_robust_train_20261229_232138/`; report `docs/.../ROBUST_RESULT.md`): one session, two create
  requests -- 15:27:21Z the provider's capacity refusal (no resource), 15:32:22Z pod `1ht4dfl3egbc1b` (US-NC-1, secure
  L40S $1.09/h, 150 GB container disk, no volume). Engine check PASS 15:44:20Z; 9,701 of 9,701 steps 15:44:36Z to
  10:58:04Z (run_end 69,176.8 s; logged steps 7.007 s mean, 6.92 median); no OOM, no fault, no retry, no resume, no
  checkpoint reused (from the relay's untrained init 761ba4aa..., hashes checked). CUDA peak allocated 39.58 GiB,
  reserved 42.06 GiB, least free 1.80 GiB of 44.39 (measured in the run, as the maintainer's correction asked). Host
  memory not measured in the records (one `free -g` of the whole machine: 334 of 1,511 GiB used, not the container's).
  Final `7f241b85...` (fp32, 8,089,100,896 B) uploaded 43.9 s, re-hashed from a fresh download 14.5 s, handed off
  10:59:13Z; thinking mode 10:59:42Z, non-thinking 12:14:09Z, ALL_DONE 12:23:53Z; teardown gate passed (21 final
  files, streams quiescent), pod deleted 12:27:29Z, the provider confirms it gone; launcher EXIT=0, its tmux session
  ended; watchdog `pod_gone` 12:28:08Z. 130 files secured (sha256 equal to the pod's final listing); 27 evidence files
  copied into the run (sha256 checked); each mode's 10 generation files bound by sha256 in the committed records.
- Save points 1104-8832 (21,155,879,372 B each, planned): each uploaded once, re-hashed from a fresh download,
  handed off once, and the previous one removed only after that (8832 after the final's handoff, 10:59:28Z); all
  eight verified absent (21,155,875,739 B and 2 LFS objects each). Stall detection (900 s) never fired. The upload
  never paused training: the local write costs ~12-21 s per save (82-91 s for the 10-step window against 70 s), the
  windows after it 69-73 s. Evidence synced every 93-95 s throughout.
- Registered decision (`robust_analysis.py`, written and self-tested before any of the arm's sets existed; record
  `results/moi_robust_analysis.json`): the 570-item static fluid core, 558 groups, sign-flip B = 100,000, Holm m = 1,
  non-thinking only if thinking rejects. Thinking 270 vs 294, -4.21 pp, 95% group bootstrap [-8.17, -0.18], p 0.0485
  (4,846 / 100,000): `mos_q24_BETTER`. Non-thinking (tested: the first family rejected) 223 vs 243, -3.51 pp
  [-7.22, +0.35], p 0.0890: `NOT_DISTINGUISHED` (not equivalence). Same protocol digests (030ba2ac / fa184668),
  context 8,192 in both arms. Repeatability against seed 20260801: NOT_COMPUTED (that unit cancelled, retired).
- Losses (descriptive): the optimized robust MOS 0.431 -> 0.294 (window means, steps 971-1940 to 8732-9701); the four
  excluded FFN terms, diagnosed without gradient, did not recover (mean 0.918 -> 0.890; FFN 7 1.47 -> 1.64, FFN 3 /
  4 / 13 -9% / -16% / -15%); val CE against Q24 + MOS 1.101x at step 1,212, 1.038-1.046x from 6,060 to 9,701.
- Scope: a unified rule, not identical weights (7.2 x 68 terms vs 3.8 x 72); parameters close (2,022,266,368 vs
  2,028,862,976, -0.325%), compute not (training FLOPs per token 1.114x; step- and token-matched, not FLOPs-matched); a
  method iteration (the rule set after diagnosing the failed lambda = 0.019 training); one seed (item groups on fixed
  checkpoints); eval-set-1 development-exposed; p 0.0485 read by the registered rule only.
- Cleanup after the run: this session's code bundle `transfer/aad_autoinit_e1806db8.bundle` (78,060,410 B; its commit
  on the remote; tombstone `logs/maintenance/inventories/relay_bundle_tombstones_20261230.json`, RETIRED, 0 left); the
  dev box's scratch copy of that bundle and the analysis rehearsal's copy of Q24's sets (229,683,200 B by df). Kept:
  the hybrid's init 761ba4aa..., the Q24 init, every final (this one on the relay; MOS e4175b18 and the other
  option-A finals on the dev box), every record, log, configuration, generation and scoring record; the run's
  out-of-tree evidence store (153 MB, the generations). Found and left for the maintainer: one LFS object already
  deleted from the relay's tree (`e5_start/e5_arm_r_corpora.tar.gz`, 4,343,690 B, pushed 2026-08-07, still listed in
  `checkpoint_registry.json`): not this round's and not audited. Relay 54.67 GiB free (32.85 GiB used, the final
  7.53 GiB above the 25.31 GiB before the run), 13:18:52Z; dev box 31.02 GiB free.
- Money (`runs/moi_robust_train_20261229_232138/closeout/billing.json`, RECONCILED): recorded all-in $23.2307 (GPU
  $22.8011 at $1.09/h over 1,255.11 min + container disk $0.4295), below the $23.61 expected; the provider's final
  bill $23.2336 (posted in full by 13:30:44Z, 1,254.93 billed min, two daily rows), equal to the balance's fall
  $46.6870 -> $23.4534 and $0.0029 above the record (the position counts the bill once; the record kept). Account
  snapshot `provider/runpod_billing_v2_2026-12-30T1330Z.json`. moi_robust_train CLOSED
  (`approvals/moi_robust_train_grant.json :: kinds.moi_robust_train.closed`): $23.2307 of $30.7076; the $7.4769 left
  and the $1.00 reserve void. Live 13:31:01Z: billed $1,611.5461, committed $1,611.5961, $23.4039 under the $1,635
  project cap, balance $23.4534, no pod, no volume.
- Next: the maintainer's independent result review. Nothing follows automatically: no second seed, no
  recalibration, no other candidate or coefficient, round 2 registered and not prepared, no main merge.

## 2026-12-30 (UTC) -- MOI round 1 (~2B) CLOSED; $0 closeout; round 2 (~1B, three arms) prepared at $0, READY_FOR_REVIEW

- Decision (maintainer, fifth MOI brief, 2026-12-30): `e0d2249a`'s robust MOS result accepted. MOI round 1 (~2B) is
  CLOSED; **Q24 + MOS seed 20260726** (final `e4175b18...`) is the current ~2B best experimental baseline; the robust
  hybrid's final `7f241b85...`, init `761ba4aa...` and all evidence are kept; no further ~2B hybrid, lambda search,
  extra seed or init-order work; Stage 1 stays OPEN. The robust MOS rules are kept as a method and applied per
  structure in round 2. Scope kept: one seed, fixed checkpoints, development-exposed eval-set-1, near-equal parameters
  with unequal compute, one rule generating each recipe (not the same objective). Round 1's full-MOS lambda = 0.019
  recipe never completed a formal run, so robust MOS's own contribution to final accuracy is not quantified.
- Corrections recorded in `docs/.../ROBUST_RESULT.md` (marked 2026-12-30): the excluded terms did NOT "basically not
  recover" -- on validation their mean fell 554.720 (init) -> 0.888 (step 1,212) -> 0.879 (step 9,701), then
  plateaued, FFN 7 rising again 1.44 -> 1.66 (robust MOS 1.314 -> 0.446 -> 0.310; full MOS 32.068 -> 0.469 -> 0.340);
  158,924,800 is the step-9,700 log node's `tokens_seen` (step 9,701 has no train_step row; no 9,701-step total is
  recorded; `robust_analysis.py` now names the field `executed_positions_at_last_logged_step` with `last_logged_step`,
  the record re-derived with every other value identical); the engineering evidence covers the normal path only (no
  real download stall, external deletion or two-arm transfer conflict occurred). The 2026-12-30 entry above misread
  the E5 object (see below).
- $0 closeout:
  1. `scripts/shared/tests/test_project_position.py`'s two failures (since 16f8870c): the tests passed the 2026-10-27
     snapshot (billing to 2026-10-27, fetched 10:11:59Z) but read the LIVE tree, so every later run was "unposted"
     and round 1's hand-deleted pod `s5299ycmwdy119` (`moi_train_20261228_193605`, POD_GONE without provider
     confirmation, cost reconstructed in `runtime/session.json :: cost.reconstructed`) refused. Fixed in the test only
     (it builds the record state at the snapshot: runs begun and grants dated by then); production unchanged and as
     strict (the provider has posted $18.5818 for that pod; the live position reads it). 12 passed.
  2. E5 object: audited; the history-only object `f646ca9e...` retired by object id (`logs/maintenance/decisions.md`
     2026-12-30; tombstone `relay_20261230_e5_arm_r_corpora_attempt7_f646ca9e8b1a2225`; 4,343,690 B freed; the HEAD
     object `867029be...` unchanged; registry correct and unchanged).
  3. Container memory: `scripts/shared/pod/container_memory.py` (the process's own cgroup: limit, current, peak,
     memory.stat, OOM events; host /proc/meminfo apart and labelled; unreadable -> `unavailable`), recorded per phase by
     `depth_merge/train_driver.py` in `container_memory.json` (training, final persistence, each evaluation mode);
     collected by the poll and the artifact specs (MOI's included). Not back-filled for round 1 (the pod is gone).
  4. State and budget records regenerated by the existing generators (below).
  5-6. As corrected above.
- Round 2 prepared at $0 (`docs/.../ROUND2_PREPARATION.md`, `configs/.../round2.json`): three arms at the common budget
  P_ref = the width-only arm's real count 1,014,365,696 (target P_teacher / 4 = 1,005,617,024): width-only
  `moi_r2_ffn896_q8` (36 blocks), hybrid 2:1 `moi_r2_ffn4480_q8_u14` (1,017,524,224, r 2.042), hybrid 3:1
  `moi_r2_ffn3712_q8_u16` (1,012,947,456, r 2.858); 8 query heads in every arm by rule `moi.round2.common_heads_v1`
  (proportional width; one common count); the 16-head alternative is a one-line switch. Selections reuse FAA's tables,
  checked against FAA Q8's recorded mapping. Exclusion sets and lambdas UNDETERMINED. Statistics: SOB1's three-pair rule
  (Holm m = 3 per mode, serial gatekeeping). Quote (live 16:26Z): expected $53.14, need $67.33, remaining $23.40,
  shortfall $43.92; relay peak 30.17 GiB sequential. Proposals `plans/round2/proposal_moi_r2_{prep,train}.json`
  PENDING. Nothing granted, issued, built, calibrated, trained or evaluated.
- Next: the maintainer's round-2 review (structure, ratio, multiplicity, funding, schedule); nothing follows
  automatically.

## 2026-12-30 (UTC, sixth brief and its supplement) -- round 2 redirected: three ~1.66B candidates from the untrained Q24 init; the ~1B proposal superseded; prepared at $0, READY_FOR_REVIEW

- Decided by the maintainer (sixth MOI brief and its supplement, both 2026-12-30 UTC): the ~1B three-arm proposal of
  `d679bcef` is not accepted and not revised -- compressing straight to ~1B by width or by depth sharing is too
  aggressive to see when the two methods' relative advantage changes. Round 2 instead deletes a near-equal number of
  parameters from the verified ~2B width-only structure (FAA's untrained Q24 init `1d37d5f9...`, 2,028,862,976) along
  three paths: W24 (Q24, FFN 3,200 -> 1,920, 36 blocks; 353,894,400 deleted; 1,674,968,576), W16 (Q24 -> Q16, FFN 3,200
  -> 2,560, 36 blocks; 365,690,880 = attention 188,743,680 + FFN 176,947,200; 1,663,172,096) and D24 (Q24 + FFN 3,200,
  U-FL 36 -> 28 blocks on 36 logical positions, round 1's 28-block map; 364,423,168; 1,664,439,808). The structures are
  fixed (never adjusted toward a common count); the head and block counts are the paths' own differences; the compute is
  not matched. W24 was added so that a loss of attention capacity is not read as width compression itself (FAA ~2B:
  Q24 225, Q16 196, Q8 109 in thinking mode; round 1: 36 independent blocks better than 28) -- a candidate's
  rationale, not a predicted winner.
- The ~1B proposal: SUPERSEDED (`plans/round2/superseded_1b_three_arms.json`: every file it held at `d679bcef` with its
  sha256; never granted, issued, built, calibrated or trained; its quote and its two PENDING proposals void). Its derived
  files left the tree; its arms left `depth_merge.common.ARMS`; the reusable implementation was adapted in place.
- Common: every candidate from the untrained Q24 init by ONE slicing step (no recovery between); one full recovery
  each; KD and MOS against the original sealed 4B teacher; the robust MOS rule per candidate on its own init (round 1's
  registered outlier rule; lambda = round_2sf(0.25 / median rho_b); never 3.8, 7.2 or 0.019); seed 20260726; 9,701
  steps; the robust recipe's training and evaluation verbatim. Each candidate's exclusion set and lambda UNDETERMINED.
- Three registered pairs (`round2.json :: comparisons`): W24 - W16, D24 - W24, D24 - W16, read together; SOB1's
  three-pair rule (Holm m = 3 in thinking mode; Holm m = 3 in non-thinking mode only if all three thinking pairs reject);
  every pair's accuracies, difference and interval reported in both modes; the ~2B models descriptive only.
- Prepared at $0 (`docs/.../ROUND2_PREPARATION.md`): the structure on the real model classes (every figure equal to the
  maintainer's; spread 11,796,480 = 0.709%); the selections in teacher and start coordinates (Q16 inside Q24 in every
  block, 2 per KV group; FFN 1,920 / 2,560 inside 3,200; the score table's 3,200 reproduces the start's mapping); a $0
  real-bytes slicing check on blocks 0, 17, 35 (`results/moi_round2_slice_check.json`: every candidate equal bit for bit
  to a direct slice of the teacher, D24's renumbering included); the driver (`r2_prep_driver.py`: the start fetched and
  re-hashed, three bit-for-bit gates, `--resume` takeover, its own host plan: container >= 90.0 GB, disk 78.55 GB of
  100); the launcher's kinds `moi_r2_prep` and `moi_r2_train` (one candidate per session) with readiness, bindings,
  closeout and resume. Interface faults fixed before review: the formal plan path (now where the launcher reads it),
  the pod contract's dev-box score-table read (now portable), the driver's missing `--resume`, the artifact spec's
  missing round-2 calibration patterns, the init-record schema the provenance reader accepts, the driver's missing
  adapter registration (round 1's first prep failure).
- Quote (live 2026-12-30 19:19Z; `results/moi_round2_quote.json`; proposals `plans/proposal_moi_r2_{prep,train}.json`
  PENDING): prep cap $2.8576 (need $3.8576, fits the remainder); trainings W24 $26.8793, W16 $24.9662, D24 $29.2020
  (kind ceiling $81.0475); expected total $63.85; need $87.9051 against $23.4039 remaining (cap $1,635) and $23.4534
  balance: short $64.5012 (project cap >= $1,699.5012). Relay 54.672 GiB free: sequential peak 54.36 GiB (fits, 0.31
  GiB to spare), two in parallel 80.57 GiB (short 25.9 GiB). Recommended: one L40S, four sessions in turn (~56.5 h).
- Authorizes nothing: no grant, no issue, no pod; no cap change, no top-up, no network volume, no main merge. Next: the
  maintainer's review of round 2.

## 2026-12-31 (UTC, independent review of 820962c2) -- the three candidates accepted; calibration-evidence integrity and resume repaired at $0; moi_r2_prep authorized ($2.8576 + $1.00); sequential single-L40S training decided

- Decided by the maintainer (independent review of round 2, 2026-12-31 UTC): W24, W16 and D24 (~1.66B), the common
  untrained Q24 init, the depth-sharing rule, the robust MOS method and the three-pair statistics ACCEPTED; no structure
  changes, no further candidate. Owed before the prep session, fixed at $0 (`docs/.../ROUND2_PREPARATION.md` section
  12):
  - P1 calibration results bound to the real init and measurement identity: every batch record is checked by ONE
    function on the pod (written and reused) and on the dev box (completion, adopt, freeze, standing check):
    `round2_calibration.batch_problems` = round 1's `recal_driver.step_problems` (schema, registered batch, exactly the
    four passes with exactly the derived terms, rows, finite sums, the configured reduction, every Gram entry finite and
    recomputed, positive norms) + the arm and kind, a run of the verified chain, the candidate's identity (its legal
    init's weights, config, pack, teacher, the ISSUED implementation, the student loaded as its file), the trainer's
    layout (points, logical positions, the shared-block schedule, the excluded set, the built terms), the parameters'
    fingerprint unchanged and the session's, the structure's trainable parameters and tensors, the ratio the Gram's.
    The dev box derives the context (`session_context`: report COMPLETE, every run of the chain an issued moi_r2_prep,
    the implementation at the authorization's provenance commit). The freeze reads ONLY the adoption (its adopted init
    record by sha256, its run's closeout evidence, the records it read by sha256); no path or run handed to it.
    Non-finite gradients, zero ratios, illegal numbers and an unobtainable lambda refuse with the reason; no epsilon,
    clamp or default. The outlier rule and the lambda formula unchanged.
  - P2 resume: `r2_prep_driver.passes` reuses a batch record only when it passes the same check under THIS attempt's
    identity, chain and fingerprint; an invalid one is measured again alone (the reason recorded); a test shows a
    resumed session reads the same set and lambda as one complete run.
  - P2 engineering: `r2_prep_driver.engineering_problems` re-derives completeness (round 1's
    `prep_driver.engineering_problems` + identity, chain, the candidate's set and its OWN calibrated lambda as the
    objective and in every step, finite loss / gradient norm / module term, reserved >= allocated, the case's student
    the session's init, the trainer's terms the derived ones, the persisted init re-hashed unchanged). The engineering
    steps now run the candidate's computed robust lambda (not round 1's engineering weight) on throwaway copies.
  - Persistence: each candidate's init is made durable (the training driver's watched `secure_copy`, re-downloaded and
    re-hashed) and its record written before the next candidate is built; the host and disk peaks are unchanged (a
    `build_persist` stage counted; container >= 90.0 GB, disk 78.55 GB of 100).
  - The parameter categories are exclusive at their source (`round2_structure.CATEGORIES`): attention incl. q/k norms,
    FFN, tied embedding, other norms; W24 754,983,936 / 530,841,600 / 388,956,160 / 186,880; W16 566,240,256 /
    707,788,800 / 388,956,160 / 186,880; D24 587,209,728 / 688,128,000 / 388,956,160 / 145,920; D24's deletion
    167,774,208 + 196,608,000 + 40,960 = 364,423,168. Structures unchanged.
- Training schedule decided: one L40S in turn, W24 -> W16 -> D24; no pair kind, no DDP, no paid storage. Each
  candidate's final relocated to the dev box after its COMPLETE closeout (`round2_relocate.py`: the verified relocation
  tool, its final re-hashed and read back, the finals record a dev-box entry, the relay copy retired behind its
  tombstone) before the next session: relay peak 41.96 GiB of 54.672 free (12.71 spare; the 0.31 GiB plan with every
  final on the relay is not used); dev box 23.94 GiB of 29.84 free with the tool's 3.50 GiB reserve (2.40 spare).
- Authorized: ONE moi_r2_prep session -- per-session cap $2.8576, the kind's cumulative cap $2.8576 over every attempt,
  $1.00 teardown reserve, total $3.8576; one secure L40S at <= $1.11/h, 100 GB container disk, no network volume; a
  container below the admission is redrawn by the existing admission (its billing confirmed, never called $0 unseen);
  no A100 for stock or host memory; stop and report if the repaired session's need exceeds it. After the session at
  $0: adopt, freeze, the designs re-derived, the formal plans. Not authorized: any moi_r2_train grant or session, a
  top-up, a project-cap raise, a main merge. Stop at the formal training's READY_FOR_REVIEW.

## 2026-12-31 (UTC) -- moi_r2_prep COMPLETE in two attempts ($1.5476 of $2.8576); the three candidates adopted, frozen and their formal plans derived at $0; kind closed; the formal training READY_FOR_REVIEW

- Attempt 1 `moi_r2_prep_20261231_074559` (pod `9k1grucldzajv6`, US-MO-1, $1.09/h, container 125 GB, 18.8 min,
  $0.3457 recorded / $0.3416 billed): W24, W16, D24 each built by one slice, all five gates equal bit for bit on every
  tensor, durable on the relay before the next was built; then W24's vLLM smoke check refused `generate()` -- the stock
  candidates' loading config declared `architectures: ["Qwen3Model"]` (inherited from R's saved init config through
  `structure.base_config`). Repaired at $0 (the loading config declares the teacher's `Qwen3ForCausalLM`; the durable
  inits' own config.json kept as built; regression test; experience record). Retry inside the kind's cumulative cap
  ($2.5119 left): 76 driver minutes, cap $2.4918 -- an attempt inside the grant, not a new authorization.
- Attempt 2 `moi_r2_prep_20261231_081716` (pod `dykhgmai578ow3`, EU-NL-1, $1.09/h, container 125 GB, 65.3 min,
  $1.2019 recorded, the bill posting): COMPLETE. The same bytes rebuilt at the same content-addressed prefixes (the
  relay held them: nothing uploaded); smoke checks pass (D24 with the recurrent plugin); per candidate the eight full
  batches, the rule, the robust batches (every candidate had persistent outliers), lambda, and the engineering steps at
  its own lambda. Both pods deleted, the provider confirms them gone. The kind's $1.3100 remainder and the reserve void;
  kind CLOSED in its grant.
- Adopted at $0 (`round2_calibration.py adopt`; every record checked under the session context) and frozen
  (`coefficient_<arm>.json`, from the adoption only): W24 lambda 1.4 (raw 1.3506, median rho_robust 0.1851), FFN
  {2, 3, 4}; W16 lambda 2.4 (2.3630, 0.1058), FFN {1-5}; D24 lambda 5.0 (4.9952, 0.0500), FFN {3, 4, 5, 7, 13, 15, 16}
  (D24's FFN 7 at 2,431.5 mean relative error; lambda x rho_full median 73.3, robust 0.250). The designs re-derived;
  the formal plans `plans/training_plan_<arm>.json` derived and standing (`formal_problems` empty).
- Measured: engineering steps 6.256 / 5.514 / 6.491 s typical (median), 8.921 / 8.142 / 9.081 s worst; CUDA allocated
  33.9 GiB, reserved <= 38.78 GiB, least free 5.08 GiB; cgroup peak 99.47 GiB with 65.7 GiB page cache (rss + shmem
  40.2 GiB), failcnt 0.
- Re-quote (live 2026-12-31T09:31Z): trainings W24 $28.7668, W16 $25.8723, D24 $29.8490 caps (expected $65.26 over
  57.7 h), need $87.4881 with the reserves; committed $1,613.1437, $21.8563 under the $1,635 cap, balance $21.9131:
  short $65.6319 (project cap >= $1,700.6319, balance + $65.575). Relay 12.56 GiB spare with the finals relocated;
  dev box 3.03 GiB spare after the three finals and the tool's reserve.
- Not authorized and not done: any moi_r2_train grant or session, a top-up, a cap raise, a main merge.

## 2026-12-31 (UTC, second review) -- three-pod parallel training decided, conditional on worst-case storage; the condition fails at $0: stopped at the review point; two $0 fixes done

- Decided by the maintainer (second review of 2026-12-31; the top-up done): the frozen inits, lambdas and exclusions
  accepted (no rebuild, no recalibration, no science change); the formal trainings of W24, W16 and D24 at once on three
  independent single-L40S pods coordinated by one controlling session (no multi-GPU pod, no DDP); a scoped exception
  to one-billing-resource-at-a-time for these three only (one active pod per candidate); project cap to $1,705; need
  $87.4881 (caps $28.7668 / $25.8723 / $29.8490, each + $1.00 reserve); retries inside each candidate's own cap. Launch
  only when, among others, the parallel storage plan's WORST-CASE peak fits without paid storage, without deleting
  research objects and with full recovery; otherwise stop and report the gap.
- $0 fixes done: (1) the run configuration bound end to end -- `depth_merge.plan.run_config_binding` binds a stock arm's
  loading config (`initialization.run_config`), `train_driver.stage_init` writes it (as the recurrent config), the
  final's saved config checked before it is secured and before every evaluation (`final_config_problems` through the
  shared runner's optional `final_check`), `round2.run_config_problems` binds it to the structure and the calibration;
  W24 / W16 formal plans re-derived with only `run_config` added, D24 unchanged, inits untouched. (2)
  `round2_relocate.settle`: a retire whose relay removal outran its records completes them from the dev box's
  re-hashed copy, the manifest, the tombstone and the live listing (idempotent; refuses when nothing proves it); the
  dev-box plan counts the relocation's temporary space.
- Storage audit (`results/moi_round2_parallel_storage.json`, live 10:31Z): relay 45.20 GiB free (a free account's
  private quota, shared with `aadistill-transport`'s 5.55 GiB); MOI's kept relay objects 15.08 GiB (relocatable,
  place only); dev box 29.65 GiB free (shared). Worst-case peaks: independent rotations 97.44 GiB (short 52.24; 37.16
  after relocating MOI's kept objects); one global swap at a time 64.42 GiB (short 19.22; 4.13 after relocating, and it
  needs a new cross-pod allocator); first save point only 54.84 GiB (fits after relocating but NOT full recovery). The
  launcher's account check also refuses a second concurrent pod today, and concurrent issues need an atomic budget
  reservation: neither is built.
- Not done: no moi_r2_train grant written (the cap raise to $1,705 takes effect with it), no issue, no pod. Live 10:50Z:
  balance $101.9131, committed $1,613.138, no pod, no volume. Options for the maintainer (ROUND2_PREPARATION.md 13.6):
  A $0 relocation of MOI's kept objects + a decision on >= 4.13 GiB of other stages' objects, then the cross-pod
  allocator; B paid relay storage, independent rotations; C the sequential schedule.

## 2026-12-31 (UTC, third review) -- historical relay weights retired and FAA's Q24 init moved; a cross-pod relay allocator and the concurrency governance built at $0; the parallel worst case fits; three pods launched

- Decided by the maintainer (third review of 2026-12-31): keep three independent single-L40S pods in parallel; no paid
  storage, no wider training authorization, no fallback to sequential training. Retire under AGENTS.md 2.5's standing
  rule, without asking per object: round 1's robust hybrid final and untrained init, the transport repo's Phase A
  attempt-12 selected leaves (after the consumer audit), the two old preflight controls if superseded; keep FAA's
  untrained Q24 init (moved to the dev box), the Q24 + MOS baseline, the three candidates' inits, the other formal
  baselines, every object with a consumer and all scientific evidence. Build a cross-pod storage allocator with unified
  admission (save points, finals, resume archives, uncertain uploads: one ledger; at most one candidate with a second
  copy at a time), independent authorization per pod with per-candidate cumulative caps (W24 $28.7668, W16 $25.8723,
  D24 $29.8490, each + $1.00 reserve; need $87.4881), project cap $1,705; launch the three pods directly once every
  condition holds, else stop and report the gap; finals may stay on the relay until every pod ended.
- Retired (`storage/retirement_round2_capacity.json`, tombstones `relay_moi_r2_capacity_*`, `round2_retire.py`): 9
  objects, every identity matched before removal, each removal read back absent: the robust hybrid final, the hybrid
  init, the two preflight controls (their tokenizer object, shared with E1 scaling paths, kept) and the five Phase A
  leaves (transport repo; C2 closed 2026-09-24, no downstream reader). Kept by the audit: the Stage-0 finalists
  (consumer: the PROPOSED independent-gated-E launcher) and the protected qwen3_0p6b init. FAA's Q24 init
  `1d37d5f9...`: fetched to the dev box, re-hashed (BF16, 2,028,862,976 parameters, 36 layers), its retention record
  rewritten, then its relay copy retired (`relay_moi_r2_start_faa_q24_init_*`). Live relay 11:49Z: 70.17 GiB free
  (22.79 GiB used).
- $0 engineering (no science change): `shared/pod/relay_allocator.py` (members' bases + one slot, invariant
  `sum(base) + slot + reserve <= capacity`; the pod's own `RelayLedger` admits every upload, the coordinator only sets
  its capacity under the pod's relay lock, a shrink guarded; final first, then FIFO; a grant kept through a 10-minute
  grace until used; an unreachable or ended holder keeps the slot until a reading shows it within its base; an ended
  candidate's superseded save points reclaimed from the dev box first); `depth_merge/concurrent.py` + `Variant.concurrent`
  (allocator join at launch, the other active sessions' pods accounted by the runner, at most three sessions, one per
  candidate and per directory, the live remainder net of every other active cap); the issue refuses a second open
  artifact per candidate and a budget the other open artifacts' caps exhaust; `--final-room-wait-seconds 9425` (the
  largest save point's floor-rate copy + one listing + the handoff retries).
- Re-quote (`results/moi_round2_quote.json :: schedules.parallel_three_pods`): wall clock 20.5 h expected; the
  allocator's worst case 64.70 GiB (bases 15.82 / 15.69 / 15.71, slot 15.82, reserve 0.65, margin 1.00) against 70.17
  GiB live; each candidate's expected billed time plus the final's longest slot wait inside its hard window (1,338.7 /
  1,211.4 / 1,384.5 of 1,525.5 / 1,371.9 / 1,582.9 min); a retry bound $4.61-$5.04 against $6.00-$6.72 its cap leaves
  after an expected session (a retry that does not fit stops at review).
- Grants (`budget/approvals/moi_r2_train_grant.json`): W24 the kind's top-level grant, W16 and D24 their own
  `arm_grants`, each ceiling = its cap, project cap $1,705. A $0 defect found first: a part grant's ceiling was
  rounded to the nearest cent (W16's $25.8723 became $25.87, below its own session); ceilings now round up
  (`study_engineering.ceiling_up`, 58c1b1ca) and the uncommitted grant was rewritten before any issue. Each attempt is
  issued at its cap rounded down to the cent (the attempt rule's limit): $28.76 / $25.87 / $29.84.
- Three artifacts issued 12:41-12:43Z (`moi_r2_train_20261231_124149` / `_124244` / `_124344`, session commit
  199d59d6) were closed out at $0 and never launched (`closeout/superseded_before_launch.json`): a $0 fix to the
  concurrent closeout found before launch changed the harness they bind -- the run now leaves the allocator in a
  `finally` (a completion that raises no longer skips it), the slot is released only once the pod is known gone (an
  unconfirmed teardown keeps it and keeps the artifact open), and "ended" is the closeout's `outcome.json`, which
  every launch writes. Each candidate re-issued under the fixed harness.
- First launches (session commit d5b83b8a), all three FAILED and repaired at $0 (diagnoses in each run's
  `closeout/diagnosis.md`): W16 `moi_r2_train_20261231_130651` ($0.1386) and W24 `moi_r2_train_20261231_130559`
  ($0.4269, a first host with no endpoint, then the same failure) died one second into the driver: the new launcher
  module `depth_merge/concurrent.py` shadowed the standard library's `concurrent` from the driver's directory; renamed
  `concurrent_sessions.py`, and a repository test now refuses any script module named like a standard-library module.
  D24 `moi_r2_train_20261231_130753` aborted at $0 before any create: the position refused W16's live, unposted pod;
  the concurrent kind's position reads now expect the other active sessions' pods (`live_position(expect_pods=)`,
  `session.expected_pods`), any other pod still refuses. Nothing trained and nothing written to the relay; each
  candidate re-issued inside its cumulative cap (W24 $28.7668 - $0.4269, W16 $25.8723 - $0.1386, D24 the whole cap).
- Dev-box audit (the brief's "superseded checkpoints, duplicates, caches"; `/` 26 GiB free of 197 GiB, shared with
  another project): every large weight file is a kept reference (Q24 + MOS final, R init + both finals, U-FL init and
  both U-FL finals, FAA Q24 final and init, D1, TPI1) except FAA's Q8 arm (final 7.47 GiB, init 3.74 GiB). Those two
  stay: on 2026-12-28 the maintainer kept every byte of them (relocated, not retired), and FAA's untrained-init
  evaluation is an open decision ("neither cancelled nor required"), so the standing 2.5 rule does not cover them;
  lifting that keep is the maintainer's. No duplicate weight copies; `~/.cache/uv` (19 GiB) is mostly hard-linked into
  the venvs (a prune freed 0.3 GiB on 2026-12-01). Re-derivable own scratch: 15 staged code bundles (1.06 GiB, their
  commits pushed) -- freed when the finals move, after the pods end. The finals' move needs about 24.9 GiB (18.6 GiB
  of finals + one 6.2 GiB temporary copy); measured again then, and a final stays on the relay if it does not fit.

## 2027-01-01 (UTC) -- moi_r2_train COMPLETE: three trainings in parallel, evaluated in both modes, every thinking-mode pair NOT_DISTINGUISHED; kind closed ($63.0037); for the result review

- Executed (attempt 2): W24 `moi_r2_train_20261231_135150` (pod r6idhgaoynt2lm, EUR-IS-1, 1,169.7 min, $21.6498),
  W16 `moi_r2_train_20261231_135239` (1f3z7bax6ym9yx, EUR-IS-1, 1,043.8 min, $19.3202), D24
  `moi_r2_train_20261231_135338` (daqz7wpuz4qen4, 1,159.9 min, $21.4682); each 9,701 steps, final durable, both modes
  evaluated, COMPLETE, pod confirmed gone (W16 07:20Z, D24 09:17Z, W24 09:26Z). With attempt 1 every candidate inside
  its cumulative cap: W24 $22.0767 / $28.7668, W16 $19.4588 / $25.8723, D24 $21.4682 / $29.8490; void remainders
  $6.6901 / $6.4135 / $8.3808; kind closed in its grant. Balance fell $62.9994 since 13:11Z (records $63.0037); W16's
  bill posted and RECONCILED, W24 / D24 PROVISIONAL_UNTIL_POSTED (each run's `closeout/billing.json`).
- Allocator (`storage/relay_allocator_round2.json`): 24 grants / 24 reclaims (21 save-point swaps, 3 finals), each
  199-344 s; the longest wait behind another swap 2.5 min, the largest recovery-point lag about 7 min; training never
  waited; two coordinator rounds failed at 14:03-14:04Z (a launch-log decode error, fixed at $0, restarted), the pod
  ledgers bounding uploads meanwhile; stopped by itself at 09:26:54Z.
- Registered decision (`results/moi_round2_analysis.json`; report `docs/stages/stage-1/multi_operator_initialization/
  ROUND2_RESULT.md`): thinking W24 217, W16 195, D24 205 of 570; W24 - W16 +3.86 pp [+0.17, +7.64] p 0.0566 Holm
  0.170, D24 - W24 -2.11 pp p 0.337 Holm 0.673, D24 - W16 +1.75 pp p 0.411 Holm 0.673: all NOT_DISTINGUISHED; the
  non-thinking family descriptive only by the serial gate (183 / 173 / 181). All three below the ~2B Q24 + MOS
  reference (294 / 243), descriptive. D24's excluded FFN terms at the second executions of shared blocks (3, 7, 13,
  16) did not recover under CE + KD (0.74-1.41 vs 0.357 retained); W24's and W16's did.
- Not done here: nothing follows automatically; the next step is the maintainer's review.
- Finals moved after every pod ended (the brief's order; `storage/relocation_round2_finals.json`, retention records
  `storage/finals_moi_r2_*.json`): W16 `294a6ee2...`, D24 `9d110f29...`, W24 `4a9df188...` fetched to the dev box
  (`~/aad-artifacts/stage1_multi_operator_initialization_r2/<unit>/final/`), re-hashed, then each relay copy retired
  behind its tombstone (`relay_moi_r2_final_{w16,d24,w24}_*`, KEPT on the dev box); relay used 23.01 GiB after (the
  round's start plus three code bundles). Dev box: 15 staged code bundles of pushed commits removed (own re-derivable
  scratch, 1.1 GiB); `/` 8.3 GiB free of 197 GiB (shared with another project).
- 2027-01-01, after the result report: the maintainer lifted the keep on FAA's Q8 arm (「解除开发机上 FAA Q8 臂（11.2
  GiB）」); its final `269b8f18...` and untrained init `b1476de5...` re-hashed and retired from the dev box behind
  tombstones `devbox_20270101_faa_q8_final_269b8f18` / `devbox_20270101_faa_q8_init_b1476de5` (FAA
  `budget/decisions.md`); `/` 20 GiB free.

## 2027-01-01 (UTC) -- MOI round 2 CLOSED -- INCONCLUSIVE: the maintainer accepts the result after an independent review; $0 corrections, D24's shared blocks, final verification and settlement

- Decided by the maintainer (2027-01-01, after an independent review): the round's formal result accepted; no second
  seed, no retraining, no re-evaluation, no further change of the MOS lambdas or exclusion sets; $0 corrections and
  the closeout only. Round 1 stays CLOSED, round 2 CLOSED -- INCONCLUSIVE, `moi_r2_train` stays CLOSED, Stage 1 stays
  OPEN; the baseline stays Q24 + MOS (~2.029B, lambda 3.8); W24 is the ~1.66B exploratory first choice, not a
  baseline. Possible next topics named (non-uniform per-layer width, the recovery data volume): not started.
- Corrections (from their statistics' source, not only the report):
  - Training scale: `round2_analysis.py` read the last periodic `train_step` row (step 9,700, `tokens_seen`
    158,924,800). Now `shared/training_exposure.py` reconstructs the run exactly: the terminal record
    (`run_completion.json`: 9,701 steps, 19,402 sequences = 3 epochs + 1), the frozen pack's masks (sha256 bound by the
    config's lineage) and the trainer's own block order, equal to all 970 logged steps of each arm field by field.
    Logical token capacity 158,941,184; executed positions 158,941,184 (padding not truncated); non-padding tokens
    158,940,587; cumulative CE supervised positions = KD target positions 39,462,683 (3 x 13,153,399 + 2,486); unique
    supervised tokens 11,862,564, supervised positions after packing 13,153,399. The step time is labelled a sample
    (970 logged rows); the run's wall clock per step is reported beside it. The same reading in round 1's
    `robust_analysis.py` (which called the logical capacity "executed positions") fixed the same way;
    `ROBUST_RESULT.md` corrected.
  - D24's position map: every role is derived from `layer_to_block` (`round2_analysis.position_roles`). Position 13 is
    block 10, an independent execution right after block 9's second execution at 12, not a second execution (the
    entry above listed 3, 7, 13, 16 as second executions: wrong for 13; 15 is block 12's first execution).
  - The causal wording: an excluded term is never in the loss, but its position's parameters still receive CE, KD,
    the other MOS terms' and the later layers' gradients; its recovery happens without that position's direct MOS
    supervision, not "under CE + KD" alone (the entry above). It is measured without a graph on each logged training
    step and at each validation.
  - The references: the ~2.029B Q24 + MOS and FAA's Q24 are not same-scale references; the three candidates differ in
    lambda and exclusions, so the round compares whole compression-and-recovery recipes at a near-equal parameter
    budget, not one isolated variable. Statistics, counts, p-values, intervals and the formal conclusions unchanged.
- D24's eight shared blocks (`results/moi_round2_analysis.json :: questions.shared_blocks`, $0, existing records only):
  after recovery every block's second execution has the higher error, FFN and attention alike (8/8); mean ratio second
  / first 1.94 (FFN) and 2.33 (attention); the five second executions still directly supervised 1.58 (FFN), the three
  excluded 2.58; at initialization the supervised group's FFN ratio was 1.03. The unshared W24 / W16 at the same
  position pairs: 0.997 / 0.998 (FFN), 1.025 / 1.014 (attention). Descriptive: the two executions face different
  teacher layers and inputs; sharing is not claimed as the only cause.
- Re-verification ($0): the registered analysis recomputed from the sealed sets and scorer: decision and every
  descriptive reading identical; each final's identity in both modes' evaluation packages and completions equals its
  retention record; all files of the three finals on the dev box re-hashed equal, no extra file.
- Storage: FAA Q8 retired (FAA `budget/decisions.md`; 12,031,711,472 B, `/` 8.3 -> 20 GiB free), its untrained-init
  evaluation cancelled. Relay: the round's five session code bundles (two prep, three train attempts; commits pushed,
  no pod) retired under the 2026-11-26 rule (`logs/maintenance/inventories/relay_bundle_tombstones_20270101.json`,
  396,769,355 B); the relay holds only the three candidates' inits for this round (9.33 GiB; used 22.64 GiB, 70.42
  GiB headroom); no save point, final, uncertain or partial object; the allocator has no member active and no slot
  holder. Transport: 3 small files of another stage. Kept: Q24 + MOS final, FAA Q24 init and final, the three
  candidates' inits (relay) and finals (dev box).
- Settlement (`budget/provider/runpod_billing_v2_2027-01-01T1113Z.json`; grant `kinds.moi_r2_train.closed.
  settlement`): the three formal pods fully posted, $0.0006-$0.0026 above their records, counted as posted (W24
  $21.6524, W16 $19.3208, D24 $21.4708); the attempt-1 and prep pods posted $0.003-$0.006 below their records, counted
  as recorded. Per candidate W24 $22.0793, W16 $19.4594, D24 $21.4708 ($63.0095; void $6.6875 / $6.4129 / $8.3782).
  Project committed $1,676.1071 of $1,705, $28.8929 left; balance $38.9137; no pod, no volume, $0/h.
- Concurrency mechanism: the issue check, open artifacts, the allocator's creation and the coordinator moved from MOI's
  scripts into `depth_merge/concurrent_sessions.py` (config-driven by `Variant.concurrent`; MOI keeps the binding);
  an unregistered kind is refused. What the round verified in the real environment and what it did not:
  ROUND2_RESULT.md 4.2.
- Not done: no authorization, no GPU session, no new experiment; the next stage awaits the maintainer.

## 2027-01-01 (UTC) -- MOI round 3 PREPARED at $0, READY_FOR_REVIEW: three ~1.39B candidates from round 2's untrained W24 init

- Decided by the maintainer (2027-01-01, after round 2's closeout review passed): round 3 continues the best width-only
  path below ~1.66B. Fixed structures (never searched or adjusted): R3-W24 (Q24, FFN 896, 36 blocks, 1,391,853,056),
  R3-W16 (Q16, FFN 1,568, 36 blocks, 1,388,903,936), R3-D24 (Q24, FFN 1,920, U-FL 28 blocks on 36 positions,
  1,389,188,608); start round 2's UNTRAINED W24 init `396d070b...` (never its final); round 2's recovery recipe
  unchanged; robust MOS recalibrated per candidate (lambdas and exclusions UNDETERMINED); the three registered pairs
  with Holm m = 3 and the serial gate; three independent L40S pods (registered, not authorized). $0 only: no grant,
  no GPU, no top-up, no cap change. Not in scope: non-uniform per-layer width, more recovery data, a fourth
  candidate, a ~1B experiment.
- Implemented at $0 (`docs/stages/stage-1/multi_operator_initialization/ROUND3_PREPARATION.md`): round 2's chain takes
  the round (`rounds.py`); round 2's structure, selection, configs, designs and expected plans re-derive byte for
  byte. Counts on the real model classes equal the maintainer's (spread 2,949,120 = 0.212%); the start's lists are
  round 2's recorded W24 lists, bound by its init record's `selection_sha256`; FFN 896 / 1,568 nested in 1,920, Q16
  in Q24 (2 per KV group); D24's map equals rounds 1 and 2. The real-bytes check ($0, blocks 0, 8, 13, 17, 35,
  embedding, final norm) equal for all three (`results/moi_round3_slice_check.json`). Training config equal to round
  2's but for the init and the names (`results/moi_round3_plan_diff.json`).
- Deviation for review: FFN 1,568 = 49 x 32 is not a multiple of the earlier rounds' 128 (a design granularity, not a
  kernel requirement); round 3 registers `structure_rules.ffn_alignment` 32 so the fixed structure stands; measured on
  the pod by the prep session's smoke check and engineering steps.
- Entry checks ($0, `results/moi_round3_entry_checks.json`): `moi_r3_prep` budget fundable and its live readiness
  clean; `moi_r3_train` refused per candidate (no init, coefficient, formal plan, adoption or allocator); the driver's
  contract CONTRACT_OK in an isolated export (empty HOME, offline). Fixed on the way: a training budget crashed
  reading a not-yet-created allocator (`concurrent_sessions._members`: no allocator = no member).
- Quote (live 2027-01-01T12:29Z, `results/moi_round3_quote.json`; round 2's measured prep and training sessions):
  prep cap $2.777 (+ $1.00; expected $1.44); trainings R3-W24 $27.0376, R3-W16 $24.9899, R3-D24 $29.0220 (each + $1.00;
  expected $20.89 / $18.56 / $22.51, parallel wall clock ~19.9 h); need $87.8265 against $28.8929 left under the
  $1,705 cap and a $38.9137 balance: short $58.9336; cap needed >= $1,763.9336, balance top-up >= $48.9128. The prep
  session alone ($3.777) fits today. Storage (live): the allocated three-pod peak 52.23 GiB of 70.42 GiB relay
  headroom; all three finals stay on the relay (dev box 14.8 GiB free, shared); nothing of round 2 retired.
- Round 2 record sync: `moi_round2_analysis.json` carries each arm's settlement ($63.0095 in all) beside the
  closeouts' $63.0037 (`round2_analysis.py settle`); statistics and computed_utc untouched.
- Next: the maintainer's review of round 3 and the prep session's authorization; nothing follows automatically.

## 2027-01-01 (UTC) -- MOI round 3 design ACCEPTED after an independent review; three $0 fixes; moi_r3_prep granted ($2.777 per session and cumulative + $1.00)

- Decided by the maintainer (review of round 3's preparation, 2027-01-01 UTC): the three candidates' structures, the
  init lineage, the nested selections, the robust MOS calibration and the registered statistics ACCEPTED; round 3's FFN
  alignment 32 ACCEPTED (FFN 1,568 unchanged; the 128 rule of earlier experiments unchanged). Frozen: R3-W24 Q24 / KV8
  / FFN 896 / 36 blocks (1,391,853,056); R3-W16 Q16 / KV8 / FFN 1,568 / 36 (1,388,903,936); R3-D24 Q24 / KV8 / FFN
  1,920 / 28 blocks on 36 positions (1,389,188,608); lambdas by calibration. No structure change, no new importance
  ranking, no further candidate or scientific variable.
- $0 fixes before the session (56299bc7): R3-W16's whole chain adopt -> freeze -> write -> formal -> readiness
  tested (the width from the structure to the bound loading config; readiness refuses nothing for it; other studies'
  128 unchanged); the round's relay peak counted once from the live state (`round2_parallel.round_accounting`: the
  unbuilt inits, slicing records, configs and every session's code bundle beside the allocator's capacity; a listed
  object never deducted twice; the allocator created only after every prep product is listed, at the headroom read
  then). Live before prep: 60.73 GiB peak of 70.42 GiB headroom (9.69 spare; allocator need 52.70 GiB, the training
  bundles now in its static reserve). `round2_relocate` derives kind, seed, unit, store, records, tombstone prefix
  and decision from the candidate's own round (round3.json :: storage.finals_relocation); round 2's unchanged.
- Container memory admission: the derived 86.07 GB (setup's usage and the stages' page cache counted as used) against
  round 2's MEASURED prep: non-reclaimable (rss + shmem) peak 43.18 GB, usage peak 106.81 GB of which 57.6 GB file page
  cache (`results/moi_round3_quote.json :: prep.resources.measured_basis`).
- Authorized: `moi_r3_prep` -- per-session cap $2.777, the kind's cumulative cap $2.777 over every attempt (legal
  failure-and-resume attempts inside it, each with its own one-use artifact), $1.00 teardown reserve never used for
  calibration, total $3.777; one secure L40S at <= $1.11/h, 100 GB container disk, no network volume, any datacenter;
  no A100 for stock or host memory; stop and report if the need exceeds it. After the session at $0: adopt, freeze,
  designs re-derived, the three formal plans, the allocator's $0 preparation, a new quote. Not authorized: any
  `moi_r3_train` grant or session, a top-up, a project-cap raise (kept at $1,705), a main merge. Live at the grant
  (19:27Z): committed $1,676.1032, remaining $28.8968 under the cap, balance $38.9137, no pod or volume.

## 2027-01-01 (UTC) -- moi_r3_prep COMPLETE in one attempt ($0.8644 of $2.777); the three candidates adopted, frozen and their formal plans derived at $0; the round's allocator created at $0; kind closed; the formal training READY_FOR_REVIEW

- Attempt 1 `moi_r3_prep_20270101_192835` (session commit 1463bf69; 8 capacity refusals at $0, then pod
  `rww9te941izd42` at $1.09/h, container 188 GB, cgroup v2, 100 GB disk, 46.99 min, $0.8644 recorded; the balance fell
  $0.8608, the provider's row not yet posted): COMPLETE. Each candidate built by one slice of round 2's untrained W24
  init `396d070b...` (fetched and re-hashed on the pod), all five gates equal on every tensor (W24 / W16 398, D24 310),
  durable and re-downloaded before the next build, smoke-loaded in vLLM (W16's FFN 1,568 with Qwen3ForCausalLM; D24
  with the recurrent plugin), eight full batches, the registered outlier rule, eight robust batches (every candidate
  had persistent outliers) and the engineering steps at its own lambda. Pod deleted, the provider confirms it gone.
  The kind's $1.9126 remainder and the reserve void; kind CLOSED in its grant.
- Adopted (`round2_calibration.py adopt --round 3`) and frozen from the adoption only: R3-W24 lambda 1.8 (raw 1.786,
  median rho_robust 0.1400), FFN {2, 3, 4, 16}; R3-W16 lambda 2.0 (2.033, 0.1230), FFN {1-5, 16}; R3-D24 lambda 4.4
  (4.378, 0.0571), attention {31}, FFN {2, 3, 4, 5, 7, 13, 15, 16, 35} (FFN 7 = block 5's second execution, mean
  relative error 3,306; lambda x rho_full median 38.9). Designs re-derived; formal plans `plans/training_plan_<arm>.json`
  standing (`results/moi_round3_formal_plans.json`): they equal round 2's formal plans but for the init, the frozen term
  and the names.
- Measured: engineering typical / worst medians 5.834 / 8.310 s (W24), 5.138 / 7.599 s (W16: no kernel penalty for
  1,568; ratio to W24 0.88 against FLOPs 0.87), 5.992 / 8.409 s (D24); CUDA peak 29.4 GiB allocated, 33.1 GiB reserved;
  host non-reclaimable (anon + shmem) peak 33.4 GB, usage peak 93.0 GB of which 55.3 GB file cache; disk least free
  39.2 GB of 100. Descriptive init errors against round 2 in `results/moi_round3_init_errors.json` (W24's FFN errors
  higher at positions 2-4 and its attention errors higher late, 18.1 at position 31; D24's second execution worse for
  FFN in 8/8 shared blocks): no structure, calibration or promotion rule changes for them.
- Storage after prep (live 21:03Z): relay headroom 62.58 GiB (the inits listed, never deducted again); the allocator
  needs 52.70 GiB (9.88 spare); created at $0 21:04:51Z, capacity 61.58 GiB
  (`storage/relay_allocator_round3.json`); W16's final can go to the dev box (19.89 GiB free), W24's and D24's stay on
  the relay (51.09 GiB left after the round). Nothing of round 2 retired or moved.
- Quote (live 21:02Z; each candidate's MEASURED engineering step x round 2's same-kind measured ratio; the cap's step the
  structural bound): R3-W24 $27.2632, R3-W16 $24.4973, R3-D24 $26.6716 (each + $1.00; expected $21.08 / $18.79 /
  $20.57, parallel ~18.6 h); need $81.4321 against $28.0324 left under the $1,705 cap and a $38.0823 balance: short
  $53.3997; cap needed >= $1,758.3997, top-up >= $43.3498. Not authorized: any moi_r3_train grant or pod, a top-up, a
  cap raise. Report `docs/stages/stage-1/multi_operator_initialization/ROUND3_PREP_RESULT.md`.
