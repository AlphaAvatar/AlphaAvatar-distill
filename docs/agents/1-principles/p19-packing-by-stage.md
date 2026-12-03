# P19. Packing and attention by stage

> Agent contract, section 1 (Development Principles). Indexed by [`AGENTS.md`](../../../AGENTS.md), which lists every clause cited by number.

**MAINTAINER DECISION 2026-11-03.** How examples are composed into sequences is
part of what a measurement or a training run IS, so it is decided per stage and
never changed as a performance optimization.

| stage | context |
| --- | --- |
| Stage 1 search forwards (calibration statistics, DEPTH causal KL, teacher reference, candidates, state evaluation) | random shuffle → sequential packing → truncation → standard causal attention |
| Stage 3 recovery / SFT / KD training | the same |
| Stage 0 | not packed by rule; data a Stage-1 forward consumes is read under Stage 1's rule |
| Stage 2 | prepares teacher-native data; builds Stage 3's packed training set |
| Stage 4 / 5 rollout and on-policy training; deployment validation | the real context, fixed BEFORE generation; standard causal attention; rollouts are batched (padding), never packed together or re-composed after generation |
| Stage 6 (recurrent depth) | decided by its own research design and recorded as scientific identity before its first run; neither Stage 3's packing nor the deployment rule above is inherited by default. A Stage-1 initialization study whose student Stage 3 recovers -- recurrent initializations included -- trains under Stage 3's rule |

The packing is the maintainer's reference algorithm
(`aadistill.data.sequence_packing.packing_conversation`, `truncate=True`) over a
seeded shuffle of stable ids: no best fit, no length sorting or bucketing, no
skipping ahead. Every placement is a prefix of its example; an example that does
not fit the room left fills it with its first tokens (a fragment, trained and
scored like any placement and counted as repeated exposure) and is read again
from its first token in the next sequence. Position ids run continuously over
the packed sequence; there is no block-diagonal mask and no per-example reset.
Padding appears only at the end of the last sequence.

* The packing (rules, sequence length, seed) is SCIENTIFIC identity: it enters
  hashed operator configs, measurement protocol ids and data identities.
  `document_isolated` and best-fit packers stay only so historical packs remain
  readable; no new experiment uses them.
* Sequence length and seed are each experiment's configuration, never core
  constants (P3).
* Report a packed data set's three layers apart: the selected data before
  packing (unique supervised tokens), what the sequences train on (repeated,
  truncated and padding tokens, supervised-token exposure), and the loss
  weighting.
* **Fragments are accepted as specified** (maintainer 2026-11-03): a
  fragment's supervised and scored positions count in CE/KD and KL like any
  other placement. No context-only mask, no extra supervision mask, no loss
  re-weighting. The new contexts and repeated scoring packing creates are part
  of the measurement identity, not a defect to correct.
* **Formal data volumes and proportions are counted BEFORE packing**
  (maintainer 2026-11-03): examples and turns; unique supervised tokens,
  split into reasoning, answer and tool-calling tokens; fluid : supporting
  50:50 and each supporting type's share; calibration and state-evaluation
  unique scored positions, their domain / subtype / mode quotas and critical-
  token counts. Packed sequences, non-padding, repeated, truncated and padding
  tokens and supervised-token exposure are recorded as packing, compute and
  exposure measures only. They never redefine a data set's size or its
  proportions, and no loss weight corrects a quota.
