# A gate that reads a file is tested on the file its writer produces

- **Date:** 2026-12-08 (UTC)
- **Status:** repaired (`mix_driver.base_gate`; regression test on `inits.build`'s real output)
- **Where:** v1.1-mix's selection, attempt 1 (`logs/stages/stage-1/depth_margin_selection/runs/dms_mix_select_20261208_202744/closeout/diagnosis.md`).
- **Applies to:** every on-pod gate that compares a saved checkpoint (an init, a final, a candidate) with tensors
  computed in the session.
- **Cost:** $0.1635 and one draw; nothing secured was lost.

## What happened

The base gate refused R's untrained init one minute into the session: every tensor "differed" and every file key
was "extra". The weights were right; the names were not. The gate read the causal LM's state dict
(`model.embed_tokens.weight`, `lm_head.weight`), while the file had been written by `inits.build`, which saves the
inner model (`adapter.save(getattr(child, "model", child))`: `embed_tokens.weight`, no head).

## Cause

The gate was written from the in-memory model, not from the writer. The CPU tests covered the selection, the
assembly and every new refusal, but none produced a file through the real writer and ran the gate on it, so the
first reading of a real file was on a paid pod.

## Lesson

A gate that compares a file is tested on bytes its real writer produced (call the writer in the test, not a
hand-built dict), and on one mutated copy it must refuse. Before a paid session, list the session's gates that read
files and check each has such a test.
