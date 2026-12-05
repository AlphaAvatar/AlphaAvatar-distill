# A relocation back to a tombstoned path withdraws the old tombstone

- **Date:** 2026-12-05 (UTC)
- **Status:** repaired in the record (the old tombstone withdrawn, the totals re-derived); the relocation tool does not
  do it by itself (open).
- **Where:** depth_residual_selection's storage step: `relocate_dms_option_a.py --d-init` moved D's old init
  (`76c8ca19…`) from the relay to the dev box.
- **Applies to:** any tool that writes bytes to a path the tombstone inventory
  (`logs/maintenance/inventories/checkpoint_tombstones.json`) says is gone: relocations, restores, refetches.
- **Cost:** $0. `tests/docs/test_storage_inventory.py::test_no_tombstoned_path_is_still_on_disk` caught it before
  commit.

## What happened

On 2026-12-01 the dev-box copy of D's init was deleted under tombstone `devbox_20261201_sob1_depth_only_init_copy`,
because the relay copy survived. On 2026-12-05 the approved relocation fetched the same bytes back to the same path, then
removed the relay copy under a new tombstone. The inventory then asserted both that the dev-box path was gone and that
it was the surviving copy.

## Cause

The relocation tool writes the new tombstone for the copy it removes. It never reads the inventory for earlier
tombstones on its destination path.

## Lesson

A tombstone asserts a present fact (this path is gone), not only a past event. Moving bytes back to a path changes that
fact, so the record that asserted it must change in the same step.

## How to apply

- Before writing to a destination, look the path up in the tombstone inventory.
- When an entry names that path, withdraw it the way the two earlier withdrawals did:
  - `withdrawn` with the reason;
  - `no_longer_asserted`;
  - `still_true`;
  - keep the deletion record;
  - re-derive `totals`.
- Run `tests/docs/test_storage_inventory.py` after any relocation.

## Reflection

The relocation was planned in detail: margin, hashes, registration, relay removal. Every step looked forward, at the
copy being removed. None of them looked back at what the records already said about the destination.
