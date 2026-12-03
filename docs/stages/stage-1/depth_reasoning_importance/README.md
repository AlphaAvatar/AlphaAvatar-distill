# P1 — gradient-based reasoning importance for depth selection

Registered 2026-12-02 (maintainer's brief, P1). The protocol is fixed in
[`configs/stages/stage-1/depth_reasoning_importance/design.json`](../../../../configs/stages/stage-1/depth_reasoning_importance/design.json)
before any measurement. The measurement is complete; the report is [`REPORT.md`](REPORT.md).

## Question

Can a first-order gradient estimate of each block's importance replace most of a full scan when picking which block
to remove next? The estimate is read on the full teacher, Qwen/Qwen3-4B@1cfa9a72 with 36 blocks. The test is whether
it ranks the blocks by the decision damage their **real** single-block removal causes. If it does, keeping only the
K lowest-scored blocks as removal candidates (K = 4, 6, 8) would rarely miss the truly least damaging block.

Only the first of three levels is tested here:

1. Does the gradient estimate predict the real single-block deletion damage on the full teacher? **Tested.**
2. Does it support a multi-round structure selection? **Not tested.** One round on the full teacher is one
   observation.
3. Does it predict reasoning correctness after recovery training? **Not tested.**

## Definitions

- **Margin.** For a decision with context `c`, correct candidate `r+` and confusable wrong candidate `r-`, both
  single label tokens read at the same position:
  `m(c) = logit(r+) - logit(r-) = log P(r+|c) - log P(r-|c)`.
- **Gradient importance.** For block `l` with residual update `Δh_l = h_{l+1} - h_l`:
  `I_grad(c, l) = Σ_t <∂m(c)/∂h_{l+1}(t), Δh_l(t)>`.
  - `t` runs over every position up to the decision in its packed sequence.
  - `h_{l+1}` is the block's **output residual state**. The core test checks this placement against the next block's
    input and the final norm's input.
  - This is the first-order Taylor term of `m(T) - m(T without l)`.
- **Real damage.** `I_actual(c, l) = m_T(c) - m_{T without l}(c)`.
  - Block `l` is bypassed with the DEPTH operator's own bypass (`contribution.bypassed_blocks`).
  - The other 35 blocks really run on the bypassed stream.
  - One block is removed at a time; nothing accumulates.
- **Sign.** Positive means removal lowers the margin. Candidates are ordered by **signed** `I_grad`, ascending. A
  negative value is not read as the block being harmful.
- **Aggregation.** A problem's value is the mean of its two option orders. A reasoning type's value is the mean over
  its 64 problems. The primary value is the unweighted mean over the four types; each type is also reported alone.

## Data — `p1_probes@v1`

Four static reasoning types. Each problem comes from a deterministic generator, and its candidates are re-derived by
an independent brute-force verifier. No teacher output decides correctness.

| Type | Measurement family | Validation family | Wrong candidate |
| --- | --- | --- | --- |
| Task-contained deduction | Implication chains | Height orders | Reversed implication or missing premise; reversed relation |
| Inductive rule discovery | `y = a·x + b` (stated range) | Eight stated list operations | A rule that fits only part of the examples |
| Compositional generalization | Invented-name sequence operations | Invented-name affine functions | Two operations applied in swapped order |
| Abstract / analogical | Letter-shift analogies | Attribute-step analogies | The surface value copied from the first pair |

- **Size.** 64 problems per family: 256 measurement problems and 256 validation problems. Each is rendered in two
  orders (correct at A, correct at B), giving 512 + 512 prompts.
- **Prompting.** The teacher's own chat template in **non-thinking** mode. This is a **direct-decision proxy**, not
  the thinking mode's reasoning.
  - Each item is a complete turn: the assistant text is prefilled with "The correct option is", and the decision is
    the next token (" A" or " B").
  - This readout comes from amendment 1 (design `amendments`). The first readout, at the first answer token after
    the empty think block, was invalid: the teacher's top-1 was `</think>` for 899 of 1,024 decisions.
  - A registered readout gate stops the session before any gradient if the label probability is not where the
    teacher's choice is.
- **Packing.** Stage 1's forward context:
  - random shuffle, then sequential packing with truncation, then standard causal attention;
  - 8,192-token sequences; shuffle seed 20261105.
- **Leakage guards.**
  - A problem's two orders are read in different passes.
  - The item's own label is the token AFTER its decision.
  - Earlier items' labels (other problems, balanced A/B) are visible, as in any packed conversation data. A
    diagnostic reports how they move the teacher's A/B preference.
- **Isolation.** No prompt or content key is shared with eval-set-1's held-out units, and no word 8-gram is shared
  with eval-set-1, the two calibration profiles or the state-evaluation suite.

## Method notes

- **Memory.** The gradient pass is a reverse sweep (`layer_importance.gradient_importance_sweep`):
  1. one forward records every block's residual states;
  2. each block is recomputed once and every decision's cotangent is pulled through it.

  The chain rule and the compute equal one backward per decision through the whole graph. The core tests check it
  against that whole-graph backward. Memory is one block's graph instead of the whole model's activations, which
  would be about 38 GB at 8,192 tokens.
- **Comparisons**, rank only and with no weighted combination:
  - Block Influence (1 − cos);
  - the residual-update norm ratio;
  - the deletions' decision KL on the same data;
  - the DEPTH operator's historical round-1 single-block KL. This one comes from `calib.hybrid_d4_base@v2`, so it is
    other data and another metric.
- **Taylor check.** Each block's update is scaled to 1 − ε, for ε ∈ {0.1, 0.5}, as an implementation and
  linearity check. It is never a substitute for the deletion.

## Not in this round

- the 36 → 16 search
- recovery training and a second seed
- V1, V2 and V3
- Stage 6
- multi-metric weighted search
