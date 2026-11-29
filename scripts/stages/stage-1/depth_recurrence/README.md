# depth_recurrence (Stage 1 research, Stage 3 recovery): DMR1 variant 2 (revised 2026-11-29) and variant 3 (not started)

Variant 2 executes two block sets on 36 logical layers, one training seed (20260726) each: `depth_loop_kept` (V2-D:
SOB1's 16 kept blocks, SOB1's depth init) and `depth_loop_split` (V2-M since 2026-11-29: v1-new's 18 blocks, v1-new's
untrained init). The two differ in the initialization AND the structure. The earlier V2-M (`depth_loop_merged`, V1's
alpha-merged init) is superseded and no arm (design `superseded_2026_11_29`). Variant 3 (`depth_loop_hidden`) is not
started: it has no base, plan or kind. Design: `configs/stages/stage-1/depth_recurrence/design.json`; evidence:
`logs/stages/stage-1/depth_recurrence/`. Status: REVISED at $0, READY_FOR_REVIEW (2026-11-29). No paid run is
authorized. The training, takeover, completion and analysis code is the round's shared chain in
`scripts/stages/stage-1/depth_merge/`.

| file | role |
| --- | --- |
| `schedule.py` | each base's schedule from its mapping (KEPT, SPLIT), its recurrent config, each loop arm's recurrent init record over the base the design fixes for it (`init-record --arm`), `init_record_problems` |
| `engine_check.py` | the GPU engine validation EACH session runs on its own arm before training: HF cached vs no-cache, vLLM's greedy generation re-scored by HF, a shared-cache fault that must fail; each against the same weights as a stock Qwen3 of the base's depth (the plan's `control_config`) |
| `launch.py` | the launcher: kind `dmr1_loop_train`, one session per arm (`--arm`); refuses until a plan, a proposal and a grant exist |
| `tests/` | `pytest scripts/stages/stage-1/depth_recurrence/tests`, including the real training driver end to end for depth_merge and both loop arms, and both real schedules on a tiny model |

The model itself is core: `aadistill.initialization.adapters.recurrent_depth` (HF) and `recurrent_depth_vllm` (vLLM),
the trainer's `loss.hidden_state` and its eval-only `state_probe` (`aadistill.training.hidden_state`).
