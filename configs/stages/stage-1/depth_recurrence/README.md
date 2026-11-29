# depth_recurrence configs (Stage 1 research, Stage 3 recovery: DMR1 variant 2 revised 2026-11-29; variant 3 not started)

| file | what it is | identity |
| --- | --- | --- |
| `design.json` | DMR1-R / DMR1-RH: the recurrent-execution identity (what is shared, how often it runs, the initialization, the data and packing, the objective, the compute accounting), one 36-logical-layer schedule per base (`schedules.KEPT`, `schedules.SPLIT`), each loop arm's fixed base (V2-D KEPT, V2-M SPLIT; the 16-block V2-M under `superseded_2026_11_29`, the 2026-11-26 selection under `superseded_2026_11_28`), the engine validation, the eval-only state probe, the hidden-state term (variant 3, not started), the registered analysis (R1-R4), storage | study identity |
| `base_config.json` | a byte copy of the KEPT base's `config.json` (sha256 `191c51bb…`: SOB1's depth init and variant 1's build save the same file); the SPLIT base's is v1-new's `configs/stages/stage-1/depth_merge/split_config.json` (`b79e231d…`) | study identity |
| `recurrent_config.json` | the KEPT base's recurrent `config.json` (`schedule.py config --base KEPT`: `recurrent_depth.recurrent_config_from(base_config, layer_to_block)`), 16 blocks | study identity |
| `recurrent_config_split.json` | the SPLIT base's (`schedule.py config --base SPLIT`), 18 blocks | study identity |
| `execution.json` | both loop arms' execution settings (the trainer's environment: expandable segments, single-tensor AdamW), carried into each plan; never in a config's hash | study identity |
| `artifacts.json` | the collector's spec for `dmr1_depth_recurrence` sessions (incl. the engine check's files) | |

The schedules and every count are derived from SOB1's committed mapping and v1-new's groups (`schedule.py
schedule --base <KEPT|SPLIT>`); nothing in `src/aadistill` names them. Nothing here authorizes anything; no paid run
of variant 2 or 3 is authorized (variant 2's proposal awaits review).
