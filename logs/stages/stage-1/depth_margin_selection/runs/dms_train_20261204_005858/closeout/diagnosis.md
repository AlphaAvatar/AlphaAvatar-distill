# dms_train_20261204_005858 (depth_margin_grad, seed 20260726): training complete, final lost, RUN_FAILED

## Session

- Pod `b7fux6gg12f6tj`, one NVIDIA L40S at $1.09/h. It was created at 01:00Z and deleted at 14:13Z; the provider
  confirms it is gone, and the account holds no other resource.
- 793.2 min, **$14.68** all in ($14.41 GPU, $0.27 container disk). The authorization was $33.05.
- Training ran 9,701 / 9,701 steps (`MARKER:TRAINED` at 14:11:40Z), at 4.8 s/step.
  - Validation at the last steps (64 packed sequences): step 9,696 KL 0.5034, CE 0.6392; step 9,701 KL 0.5029,
    CE 0.6385.
  - D, same recipe and seed, at step 9,701: KL 0.4104, CE 0.5471.
- eval-set-1 was never generated: the driver stopped at step 4 (securing the final), before any evaluation.

## What failed

`secure_final` uploads the final weights (7.46 GiB) with their completion record. The relay's quota check refused
them:

> 4 object(s), 7.46 GiB: REFUSED (403) Private storage limit reached

The driver raised `DriverError` and wrote `RUN_FAILED` at 14:11:53Z. The teardown gate flagged
`PRODUCTS_UNSECURED / ARTIFACT_LOSS_RISK` but allowed the delete, so the pod was deleted at 14:13:14Z. The final
weights (`model.safetensors` sha256 `85f763e6a46c3030…`) existed only on the pod and are lost.

## Why the relay had no room

At 14:11Z the relay held two save points of this unit (19.50 GiB each) instead of one. Its live headroom was then
2.61 GiB.

- **step_006624.** Uploaded at 10:04Z, verified at 12:44:17Z (record and pointer present).
  - Its verifying download took **9,471 s**: 20.9 GB at about 2.2 MB/s, against 57–67 s for four of the five earlier save points and 601 s for step_005520.
- **step_007728.** Uploaded at 12:46–12:48Z, the moment 6624's copy returned.
  - Its copy (upload, then the verifying download) had not returned when training ended at 14:10Z, 82 min later;
    at 6624's rate the download needs about 2.6 h.
  - So it had no record, no pointer and no handoff, and 6624 was not removed. The rotation removes a save point
    only after a later one hands off.
- **Steps 8832 and 9701.** Saved on the pod. Neither was copied: the mirror copies one save point at a time, and
  the final step is never mirrored.

At the end of training the driver called `mirror.close()`, which joined the watcher for only **60 s**. It then
called `secure_final` while the watcher thread was still downloading step_007728.

`retry_pending_removals` had nothing to remove: 6624 was the latest handed-off save point. So the final went to a
relay holding two save points.

The session's relay gate (`training_relay_need`) counts the rotation's peak as two save points. It counts the end as
one save point plus the final. Both counts are correct only if the last save point's copy has finished before the
final is put. A slow verifying download broke that ordering.

## Repair (P12.1, engineering; no protocol, data, design or budget change)

- `teacher_parent_initialization/train_driver.py`: `SavepointMirror.close(wait_s)` waits up to `wait_s` for a copy
  in progress (upload, verifying download, handoff, removal of the previous save point). It returns whether the
  watcher stopped. The default stays at 60 s, so TPI1's historical chain is unchanged.
- `single_operator_budget/train_driver.py :: train_unit`: closes the mirror with
  `transfer_seconds(save_point) + 1800 s` and records `savepoint_mirror_closed` (stopped, waited seconds).
  - That is one save point's copy at the floor rates, which is the copy's own timeout plus 600 s, plus the handoff.
  - It sits inside the reserve that `training_deadline_s` keeps for one save point and the final.
  - The final is therefore put beside one save point, as the gate counts it.
- Regression tests:
  - `test_closing_the_mirror_waits_for_the_copy_in_progress_and_its_rotation` uses a real watcher thread whose
    verifying download is still running. A short close reports it running. A close with time returns after the
    copy verified, handed off and removed the previous save point.
  - `test_training_ends_by_waiting_for_the_save_point_copy_before_the_final_is_put` runs the driver end to end and
    checks the wait, the order (mirror closed, then the final put) and the record.

## Takeover

- The latest save point a takeover can restore is step_006624.
- step_007728's bytes are complete on the relay. Its pod-side verification was cut off by the pod's deletion, not
  failed.
  - The dev box downloaded each file again and re-hashed it. The weights and trainer state were checked against the
    LFS sha256 the uploader computed from the pod's own files. The config, generation config and resume identity
    were checked against the verified step_006624 record, of which they are copies by construction.
  - If all match, the dev box publishes the record with the chain's own `handoff`. The takeover then restores 7728,
    and the launch gate's `reclaim_superseded` removes 6624.
  - The evidence is `savepoint_step_007728_recovery.json`.
- If the check had failed, the takeover would restore step_006624, and 7728's objects would be removed as an
  invalid copy.

The replacement session trains steps 7,729–9,701 under the same plan, recipe and seed. It then secures the final and
generates both eval-set-1 modes. This attempt's steps after 7,728 are discarded; its log stays in the secured
evidence, and the resumed trainer appends to it after a `resume_loaded` event. The final weights will come from a
resumed run; the report states that.

## Retry

Yes, under the same dms_train grant: "$89.23 for every attempt of every arm (retries included)". Spent so far
$14.68. See the next run's governance for the replacement session's own terms.

Logs:
- `~/aad-artifacts/stage1_depth_margin_selection/dms_train_20261204_005858/` (`orchestrator.log`, `launch.log`,
  `store/`, watchdog);
- `runtime/session.json`;
- `closeout/outcome.json`, `closeout/session_completion.json`.
