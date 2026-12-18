# A block's source layer is a fact of its own, not its span's first member

- **Date:** 2026-12-18 (UTC)
- **Status:** caught at $0 while preparing FL-Next, before any session. The new arms record each block's source
  teacher layer from the kept set (`fl_next.schedule :: block_source_teacher_layer`, the init records'
  `execution.block_source_teacher_layer`) and never call the span-start readers. Those readers are unchanged because
  they are right for the rule they were written for.
- **Where:** depth_recurrence, FL-Next's mapping (`docs/stages/stage-1/depth_recurrence/FL_NEXT.md` section 2.4).
- **Applies to:** every recurrent or merged schedule and every reader that names a block's teacher layer: tables,
  the longest block, endpoints, per-block gradient reports, result derivers, merge anchors.
- **Cost:** none (no session ran). Unnoticed, the first result of a next-kept arm would have reported each block
  under the wrong teacher layer. For example, R-FL-Next's longest block would have been named T26 when its weights
  are T33's, and its per-block diagnostics would have been read against the wrong layers.

## What happened

Every schedule before 2026-12-18 used the previous-kept rule (`layer_merge.spans_from_kept_blocks`): a kept layer
STARTS its span. These readers take `spans[j][0]` as block j's teacher layer:

- `v3_mse.schedule`'s table and longest block, and its gradient report's `teacher_layer_1based`;
- `v3_mse_fl.schedule`'s table and endpoints, and `v3_mse_fl.longest`;
- `fl_result`'s mapping;
- the DMR1-M build's anchor.

Under the next-kept rule, a kept layer ENDS its span. The same readers return a deleted layer.

## Cause

The source of a block's weights and the logical positions it runs at were one fact under the only rule in use,
so code stored one of them and recomputed the other from it. Nothing recorded the source.

## Lesson

Under a new schedule rule, the schedule must record which layer's weights each block holds, separately from the
positions the block runs at. A reader takes the source from that record and never derives it from a span.

## How to apply

- With a new schedule rule, list every reader that names a block's teacher layer (`git grep "spans\[.*\]\[0\]\|s\[0\]"`).
  Make each one read the recorded source, or keep it away from the new rule.
- Test a span-start reader on the new spans and assert that it differs from the recorded source. The test shows the
  reader is wrong for the new rule, not merely unused (`test_fl_next.py :: test_the_span_start_readers_would_misreport_these_spans`).

## Reflection

The brief warned against fixing the old spans and moving each init to the span's last layer. That warning concerns the
same pair of facts, seen from the writer's side: what the block holds versus where it runs. The readers had the same
blind spot, and only a search for `[0]` on spans found them.
