# The pod recomputes a kind's conditions from the files it holds

- **Date:** 2026-12-11 (UTC); earlier in Stage 2 (2026-11, the tool-generation kind)
- **Status:** repaired (`v3_mse.baseline`, regression `test_v3_mse.test_the_conditions_hold_without_the_untracked_artifacts`)
- **Where:** `logs/stages/stage-1/depth_recurrence/runs/v3_mse_diag_20261211_100514/closeout/diagnosis.md`
- **Applies to:** every new session kind's `conditions` function, and everything it calls.
- **Cost:** $0.0924 and one attempt; nothing lost.

## What happened

Setup recomputes the authorization's bound conditions on the pod and compares them with the artifact. V3-MSE's
conditions resolved the Stage 1 depth baseline record in full, including a binding to an untracked `artifacts/`
calibration file that only the dev box holds. Setup refused with AUTHORIZATION_MISMATCH before the driver started.

## Cause

The conditions ran on the dev box at issue, and in every test, against a tree that held the file. No check ran
them in a tree holding what the pod holds: the commit's tracked files plus the session's relayed inputs.

## Lesson

A conditions function reads only files both machines hold. A binding to untracked bytes the session does not ship
belongs in a dev-box-only check, or is left out on the side that lacks it. Before a new kind's first paid launch,
compute its conditions in a clean `git worktree` of the session commit (`git worktree add --detach <dir> <commit>`).
That costs $0 and about a minute.

## How to apply

- When a conditions function calls a shared resolver, check which files that resolver reads, not just the files
  your study reads.
- Add a test that computes the conditions with the untracked inputs absent.
