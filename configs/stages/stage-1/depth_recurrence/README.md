# depth_recurrence configs (Stage 1 research, Stage 3 recovery: DMR1 variant 2 revised 2026-11-29; variant 3 not started)

| file | what it is | identity |
| --- | --- | --- |
| `design.json` | DMR1-R / DMR1-RH: the recurrent-execution identity (what is shared, how often it runs, the initialization, the data and packing, the objective, the compute accounting), one 36-logical-layer schedule per base (`schedules.KEPT`, `schedules.SPLIT`), each loop arm's fixed base (V2-D KEPT, V2-M SPLIT; the 16-block V2-M under `superseded_2026_11_29`, the 2026-11-26 selection under `superseded_2026_11_28`), the engine validation, the eval-only state probe, the hidden-state term (variant 3, not started), the registered analysis (R1-R4), storage | study identity |
| `base_config.json` | a byte copy of the KEPT base's `config.json` (sha256 `191c51bb…`: SOB1's depth init and variant 1's build save the same file); the SPLIT base's is v1-new's `configs/stages/stage-1/depth_merge/split_config.json` (`b79e231d…`) | study identity |
| `recurrent_config.json` | the KEPT base's recurrent `config.json` (`schedule.py config --base KEPT`: `recurrent_depth.recurrent_config_from(base_config, layer_to_block)`), 16 blocks | study identity |
| `recurrent_config_split.json` | the SPLIT base's (`schedule.py config --base SPLIT`), 18 blocks | study identity |
| `execution.json` | both loop arms' execution settings (the trainer's environment: expandable segments, single-tensor AdamW), carried into each plan; never in a config's hash | study identity |
| `artifacts.json` | the collector's spec for `dmr1_depth_recurrence` sessions (incl. the engine check's files) | |
| `base_config_real.json`, `recurrent_config_real.json` | V3-MSE-R's base: R's untrained init's `config.json` byte for byte (`58e415c0…`) and its recurrent config over R's 16 blocks on 36 logical layers (`6ca03c64…`, `v3_mse.py config`) | V3-MSE identity |
| `v3_mse_design.json` | V3-MSE's diagnostic design (2026-12-11; COMPLETE, reviewed): the schedule from R's kept layers, the candidates, the eight batches (`v3_mse.py design`) | `v3_mse_diag` kind |
| `v3_mse_training_design.json` | V3-MSE-R's FROZEN training design (2026-12-11): R's training design with only the arm (per-token normalized MSE, lambda 2.5), the REAL schedule, the engine validation, the state probe, the read-only gradient monitor, storage and the comparator replaced (`v3_mse_training.py design`) | `v3_mse_train` kind, NOT granted |
| `execution_v3_mse.json` | V3-MSE-R's execution settings (expandable segments, single-tensor AdamW: V2-D's, adopted before the first step); never in a config's hash | `v3_mse_train` kind |
| `ufl_merge_design.json` | U-FL-Merge's registered merge design (2026-12-17): the question and its position, every U-FL record it imports (path + sha256), the mapping checked against U-FL's sealed spans, the candidate `M-align-eq` (fold, align onto the anchor, 1/\|S\| on every slot; singletons unchanged), the parameter table, the numerics, the calibration and alignment it reuses, the build's checks, hardware and storage (2026-12-18: the dev-box archive plan, `storage.archive`; the final's relay copy waits for its evaluation) | `ufl_merge_build` kind, granted 2026-12-18 and COMPLETE (the init adopted) |
| `ufl_merge_training_design.json` | U-FL-Merge's training design: the FL design with only the arm (`depth_loop_ufl_merge_mse`, base `UFLM`) and its init, the unit order, plans, seed decision, schedule (U-FL's alone), placement, comparator, analysis and execution replaced (`ufl_merge.py design`; `ufl_merge.py diff`); the built init filled in 2026-12-18 | `ufl_merge_train` kind, NOT granted |
| `execution_ufl_merge.json` | U-FL's execution settings, unchanged, under the new arm (`ufl_merge.py execution`) | `ufl_merge_train` kind |

The schedules and every count are derived from SOB1's committed mapping and v1-new's groups (`schedule.py
schedule --base <KEPT|SPLIT>`); nothing in `src/aadistill` names them. Nothing here authorizes anything; no paid run
of variant 2 or 3 is authorized now (V3-MSE-R's recovery is prepared at $0 and awaits review).
