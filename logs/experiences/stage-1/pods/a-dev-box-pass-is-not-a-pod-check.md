# A dev-box pass is not a pod check

- **Date:** 2026-12-29 (UTC)
- **Status:** repaired at $0 before the session (caught in the maintainer's independent review of 16f8870c).
- **Where:** `moi_recal` (Robust MOS Calibration): `recal_driver.contract` called `robust_calibration.check`, which
  re-reads and re-hashes the sealed calibration records at their dev-box absolute paths
  (`/home/ecs-user/aad-artifacts/stage1_*/...`); the session ships no local asset (`local_assets=()`), so the same
  check on the pod would have found nothing to read. `recal_driver.py --check-only` passed on the dev box only because
  the dev box holds those stores.
- **Applies to:** every on-pod driver whose contract reads a record that names a path outside the tree it is shipped
  in (a store, a cache, a scratch directory).

## Lesson

Two checks, two places, each named: the issuer's check on the dev box reads the raw bytes (re-hash, re-derive); the
pod's check reads only what the issuance binds and ships, by sha256, and re-derives what it can from that alone (here:
the persistent sets from the derived analysis's own term errors under the rule; the implementation and init against
the committed sealed result). A pass of a driver's `--check-only` on the dev box says nothing about the pod until it
runs on the issued files in isolation.

## How to apply

- Bind every file the pod's contract reads in the kind's conditions (setup re-derives them on the pod).
- Regress the real entry point in an isolated copy of the tracked tree with every read under the dev-box checkout and
  the artifact store refused (`multi_operator_initialization/tests/test_recal_chain.py`, an audit hook), and show the
  old check failing there (non-vacuity).
