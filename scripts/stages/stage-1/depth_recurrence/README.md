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
| `schedule.py` | each base's schedule from its mapping (KEPT, SPLIT; REAL for V3-MSE-R, from R's kept layers), its recurrent config, each loop arm's recurrent init record over the base the design fixes for it (`init-record --arm`), `init_record_problems` |
| `engine_check.py` | the GPU engine validation EACH session runs on its own arm before training: HF cached vs no-cache, vLLM's greedy generation re-scored by HF, a shared-cache fault that must fail; each against the same weights as a stock Qwen3 of the base's depth (the plan's `control_config`) |
| `launch.py` | the launcher: kinds `dmr1_loop_train` (V2, one session per arm), `v3_mse_diag` (V3-MSE-R's diagnostic, closed) and `v3_mse_train` (V3-MSE-R's recovery, arm `depth_loop_real_mse`, prepared, not granted); refuses until a plan, a proposal and a grant exist |
| `v3_mse.py`, `v3_mse_driver.py` | V3-MSE's diagnostic: design, conditions, completion, strict-JSON analysis (`analyze --store ... [--write/--check]`); the on-pod driver |
| `v3_mse_training.py` | V3-MSE-R's recovery at $0: the training design, the REAL init record, the monitor's step 0 from the diagnostic's records, the preflight against R's unit and R's control, the proposal priced through the launcher's arithmetic (integer-tick search) with its `attempt_rule` for every later attempt |
| `v3_mse_fl.py`, `fl_quote.py`, `fl_result.py` | the FL round (V3-MSE-R-FL and V3-MSE-U-FL): design, schedules, plans, the two phases' quotes and proposals, results |
| `fl_review_counterexamples.py`, `fl_capacity_replay.py`, `fl_relay_rehearsal.py`, `fl_model_safety.py` | the maintainer reviews' before / after replays at $0: P1-A/B (review of `7ce0b420`), the relay capacity (`d39cd8c9`), the two-process fault-injection rehearsal of the relay path (`02f13c2b`: uncertain uploads, pair finals, the lock's deadline; `--review-base` writes `results/fl_relay_rehearsal.json`), and the model-safety counterexamples with `relay.py` real over a stand-in of the hub's API and `run_unit` on the FL plans (`08e8f625`: published objects never deleted, a refused retry and a takeover baseline counted, the latest start; `--review-base` writes `results/fl_model_safety.json`) |
| `ufl_merge.py`, `ufl_merge_build.py`, `ufl_merge_result.py` | U-FL-Merge (maintainer brief 2026-12-17; the build granted and COMPLETE 2026-12-18, the training NOT granted): U-FL's mapping imported from its sealed records, the candidate `M-align-eq` on the core's `layer_merge.merge_aligned_uniform`, the training design, execution file, init record, plan and their differences from U-FL's, the quote and the two proposals; the pod driver of the build kind `ufl_merge_build` (statistics, alignments, checks, the init durable on the relay; `--resume` takes over the launcher's archive at the same relative paths, 2026-12-18); the dev-box archive objects for `relocate_dms_option_a.py --ufl-merge` and their retire gates (`retire_problems`: the init's after the unit is closed out, the final's after a closeout shows that final evaluated in both modes under its plan, 2026-12-18); the result against U-FL after the `ufl_merge_train` session. Report: `docs/stages/stage-1/depth_recurrence/UFL_MERGE.md` |
| `tests/` | `pytest scripts/stages/stage-1/depth_recurrence/tests`, including the real training driver end to end for depth_merge and both loop arms, and both real schedules on a tiny model |

The model itself is core: `aadistill.initialization.adapters.recurrent_depth` (HF) and `recurrent_depth_vllm` (vLLM),
the trainer's `loss.hidden_state` and its eval-only `state_probe` (`aadistill.training.hidden_state`).
