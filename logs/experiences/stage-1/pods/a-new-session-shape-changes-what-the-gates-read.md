# A new session shape changes what the gates read

- **Date:** 2026-12-16 (UTC; `v3_mse_fl_train_20261215_153450`, the first paid pair session)
- **Status:** repaired (`reasoning_inheritance.launch.report_secured`, `depth_merge.session.arm_binding_problems`;
  tests in `depth_merge/tests/test_pair_session.py` and `test_pair_budget.py`)
- **Where:** the launcher's $0 artifact check and the runner's teardown gate (`products_secured`), for a PAIR session
  (`depth_merge.pair_driver`: one pod, one GPU and one evidence directory per arm)
- **Applies to:** any new session shape (pair, multi-arm, multi-unit) reusing gates written for one arm.
- **Cost:** about 2.6 billed minutes ($0.10) while the gate held a finished pod; nothing lost.

## What happened

1. Before launch, `launch` raised `KeyError: 'arm'`: its artifact check compared the single-arm keys (`arm`, `plan`,
   ...) with a pair artifact, which binds `pair:<arm>:*` instead. The launch tests had replaced that check with a stub.
2. At the end, the driver wrote ALL_DONE, every file (273) was secured and hash-equal to the pod's final listing --
   and the teardown gate held the pod: `products_secured` required `store/out/report.json`, and a pair session writes
   `pair.json` and one `report.json` per arm. The watchdog still owned the pod, so nothing was at risk but time.

## Cause

Both gates were written for the one-arm layout and tested only on it. The pair driver was rehearsed end to end at
$0, but the rehearsal did not run the runner's own teardown gate on the pair driver's real output, and the launch
tests stubbed the artifact check.

## Lesson

A gate is part of the session shape. When a new shape reuses a gate, run that gate on the new shape's real output
(the gate harness, `depth_merge/tests/gate_harness.py`) and never stub it in the test that adopts the shape.

## How to apply

- Before a new session shape's first paid launch, list every gate the launcher and the runner run (prechecks, the
  artifact checks, `products_secured`, the teardown gate) and run each on that shape's layout.
- A gate that holds a finished pod is checked against the secured files first; when every product is verified
  secured, fix the gate, release the pod with the provider's confirmation, record the release in the session record
  (`manual_release`) and re-derive the closeout. Never re-run a session to satisfy a gate.

## Reflection

The pair round fixed a dozen durability edges in review and none of the bookkeeping edges, because the rehearsal
stopped where the driver's work ended; the paid run was the first to reach the runner's own gates on the pair layout.
