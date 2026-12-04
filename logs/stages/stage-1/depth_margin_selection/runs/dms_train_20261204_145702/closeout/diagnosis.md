# dms_train_20261204_145702 (depth_margin_grad takeover from step_007728): setup did not finish in its hour

## Session

- The takeover of `dms_train_20261204_005858` (RUN_FAILED at the final's upload; see its `closeout/diagnosis.md`).
  It was to restore step_007728, train steps 7,729-9,701, secure the final and generate eval-set-1 in both modes.
- Every launch precheck passed at 14:58Z, including the relay's room for the rotation (20.50 GiB accepted).
- Pod `nfjoxmm5or64o5`, one NVIDIA L40S at $1.09/h, created at 14:58:29Z. The provider's record named no datacenter.
  - TCP 22 at 15:01:03Z (2.6 min); setup started at 15:01:28Z.
  - The setup's hour ran out at 16:01:34Z. The runner aborted (`setup_failed`), deleted the pod at 16:01:45Z, and
    the provider confirms it gone. The account holds no other resource.
- 63.3 min, **$1.1709** all in ($1.1492 GPU, $0.0216 container disk). The authorization was $17.86.

## What failed

Setup never reached `SETUP_DONE`. The last lines of its log, read before teardown, show it still in the vLLM
wheelhouse fetch (`transfer/wheelhouse_vllm_cp312`, 196 files, 3.62 GiB from the relay):

> Fetching 196 files: 90% | 177/196 [14:51<08:25, 26.63s/it]

The fetch's per-file time rose from about 1 s to 38 s. Before it, setup had already fetched the session's relay inputs
and the training wheelhouse (`transfer/wheelhouse_cu128_cp312`, 91 files, 3.82 GiB) and built the training
environment. Their timings are not known: `setup.log` was on the pod.

No driver step ran. Nothing was written to the relay; step_007728, the initialization and the resume archive are
unchanged.

## Cause

Slow transfer from the relay on this draw. It was not a code, data or authorization fault:

- The same setup script, bundle layout and relay inputs completed in **2.8 min** on the first session's pod
  (EUR-IS-1, 01:07:01-01:09:49Z).
- From the dev box at 16:10Z, the relay served a 162 MiB wheel of the same wheelhouse at 10.9 MiB/s.

Whether the host or the route to the relay was slow cannot be told apart from what survived.

The relay was also slow for the first session's pod from about 10:00Z: step_006624's verifying download ran at
about 2.2 MB/s. A relay-side slowdown lasting hours therefore remains possible. The next draw's setup time is
the check.

## Retry

Yes. The failure is in the environment, not deterministic, and nothing was consumed but the hour.

- Same plan, same resume archive (`resume_dms_train_20261204_005858.tgz@2d81dd1d…`), new run id and a new one-use
  authorization under the dms_train grant.
- The $1.1709 counts against the grant's "$89.23 for every attempt of every arm (retries included)".
- If the next setup is also slow, the runner's one-hour bound caps that draw's loss at about $1.17.

Logs: `~/aad-artifacts/stage1_depth_margin_selection/dms_train_20261204_145702/` (`orchestrator.log`, `launch.log`,
watchdog journal); `runtime/session.json`; `closeout/outcome.json`, `closeout/session_completion.json`.
