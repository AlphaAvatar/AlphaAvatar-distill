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
