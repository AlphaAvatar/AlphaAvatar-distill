# P1 — gradient-based reasoning importance for depth selection: report

**State (2026-12-02 UTC): measurement COMPLETE, waiting for review.**

- **Run.** `p1_dri_measure_20261202_210623` completed every registered unit on the full teacher, Qwen/Qwen3-4B@1cfa9a72
  with 36 blocks:
  - the teacher pass;
  - the gradient importance of every block on 1,024 decisions;
  - 36 real single-block deletions;
  - 72 scaled-update checks.
- **Money.** Four attempts cost $1.6185 of the $8.00 grant. The kind is closed; $6.3815 and the $1.00 reserve are void.
- **Resources.** Nothing is running and nothing is billing: no pod, no volume, no watcher.
- **Not started.** The 36 → 16 search, recovery training, a second seed, V1/V2/V3 and Stage 6.

Sources: the registered design is `configs/stages/stage-1/depth_reasoning_importance/design.json`, including amendment 1
(§2). Every number below comes from
[`logs/stages/stage-1/depth_reasoning_importance/results/p1_measurement.json`](../../../../logs/stages/stage-1/depth_reasoning_importance/results/p1_measurement.json),
which `analysis.py` derives from the run's unit records
(`logs/stages/stage-1/depth_reasoning_importance/runs/p1_dri_measure_20261202_210623/evidence/records/units/`).

## 0. Summary

| Question | Answer from this round |
| --- | --- |
| Does the gradient estimate predict the **real single-block deletion damage**? *(the level tested here)* | **Weakly.** See below. |
| Is there evidence for using it in a **multi-round structure selection**? | **No.** Only one round on the full teacher was measured. |
| Is there evidence that it predicts **reasoning correctness after recovery**? | **No.** No recovery was run. |

How the gradient compares with the real deletion damage:

- **Rank agreement over the 36 blocks** (95% group bootstrap):
  - measurement set: Spearman ρ = +0.158 [+0.083, +0.280], Kendall τ_b = +0.117;
  - independent validation set: ρ = +0.268 [+0.132, +0.331].
- **Sign agreement** is at chance (0.50 / 0.56). The gradient predicts that removal would *raise* the margin for 17–19
  blocks. The real deletion raises it for one block only, block 25.
- **The gradient ranks some of the most damaging blocks as the most removable.** Blocks 0 and 6 have the largest real
  damage of all 36: removing either drops accuracy to chance and both-orders accuracy to 0.00–0.25. Their gradient
  ranks are 6 / 5 (measurement) and 1 / 6 (validation).
- **Top-K holds the truly least damaging block in this round.** Block 25 is the single block whose removal improves
  the margin, and it is gradient rank 2 in both sets.
  - So C_4, C_6 and C_8 all contain it and **Regret_K = 0**.
  - Its bootstrap frequency in C_K is 1.000 for every K on the measurement set. On the validation set it is 0.959 for
    K = 4 and 1.000 for K = 6 and 8.
  - Apart from block 25, C_K overlaps the truly K least damaging blocks in **none** of K = 4, 6, 8. The next-best
    block, 28 (measurement), has gradient rank 14.
  - This success is one observation carried by one outlier block. It is not a search success rate.
- **The cause is the perturbation size, not the implementation.** The scaled-update check shows the gradient is
  locally right but far from the deletion:

  | Perturbation (ε) | Spearman with I_grad | Median ratio, measured ÷ predicted |
  | ---: | ---: | ---: |
  | 0.1 | 0.919 | 1.01 |
  | 0.5 | 0.653 | — |
  | 1.0 (the deletion) | 0.158 | — |

- **The gradient carries different information from the existing metrics, but worse information about deletion
  damage.** Its rank correlation with the other metrics is −0.15 to +0.10. The existing metrics rank real damage much
  better (ρ 0.48–0.76), and their Top-4 holds 2–3 of the truly 4 least damaging blocks. Every one of them misses
  block 25 (Regret_4 0.69–1.06 margin units).
- **The pre-fixed teacher direct decision is near chance on three of the four types.** Deduction is 0.93 / 0.98. The
  other three are 0.45–0.64, with a strong preference for label A. On those types the margin measures little reasoning.

**Recommendation.** This round does not support a gradient-only Top-4 or Top-6 prefilter for the 36 → 16 search (§9).

## 1. Data

**Data `p1_probes@v1` problems / `p1_items@v2` items.** It lives in
`data/stages/stage-1/depth_reasoning_importance/p1_probes_v2/` and is pinned by sha256 in the design.

| Type | Measurement family | Validation family | Wrong candidate (one local error) | Verifier (independent brute force) |
| --- | --- | --- | --- | --- |
| Task-contained deduction | `ded_implication@v1`: 2–3-step implication chains plus distractor rules | `ded_ordering@v1`: 4 adjacent height comparisons, query 2–4 apart | Reversed implication or missing premise (32 / 32); reversed relation | All truth assignments; all 120 orders |
| Inductive rule discovery | `ind_affine@v1`: y = a·x + b, stated range, 3 examples | `ind_listmap@v1`: 2 examples of 1 of 8 stated list operations | A rule of the stated space that fits only part of the examples | Exactly one rule of the stated space fits |
| Compositional generalization | `comp_seqops@v1`: 4 invented-name operations, 2–3-step composition | `comp_functions@v1`: 3 invented-name affine functions, 2-step composition | The operations applied in swapped order | Independent re-implementation, both orders |
| Abstract / analogical | `ana_letters@v1`: one letter shifts at a fixed position | `ana_objects@v1`: attributes step along stated orders | The changed value copied literally from the first pair (surface value, broken relation) | Exactly one relation of the stated space fits both pairs |

- **Sizes.** 64 problems per family: 256 measurement + 256 validation problems, each in two orders, giving 1,024
  scoring items.
  - Every problem was verified; the generator met no rejection and no repeat.
  - The validation families are different templates and rule families, not resamples of the measurement templates.
- **Prompting.** The teacher's own chat template, in non-thinking mode. Each item is a complete turn:
  - the user message is the problem, the question, "A. …" and "B. …", and "Answer with only the letter …";
  - the assistant text is prefilled with "The correct option is", followed by the correct label (` A` or ` B`, one
    token each), "." and `<|im_end|>`.
  - The decision is the next-token distribution after "is". This is a **direct-decision proxy**, not thinking-mode
    reasoning.
- **Packing.** Stage 1's rule: random shuffle (seed 20261105), then sequential packing to 8,192 tokens with
  truncation, then standard causal attention with continuous positions.
  - 22 packed sequences, built from 79,274 measurement and 88,934 validation tokens before packing.
  - Fragments: 4–5 per pass. A fragment never holds a decision.
- **Leakage checks**, all verified at build time and again on the pod:
  - a problem's two orders are read in different passes, so its twin is never in its context;
  - each decision position holds the answer prefix's last token, and the next token is the item's own label;
  - each pass holds 128 A-correct and 128 B-correct items.
- **Isolation.**
  - No prompt or content key is shared with eval-set-1's held-out units (`shared.eval_sets.require_disjoint`).
  - No word 8-gram of any problem's content is shared with eval-set-1 (1,716 items), the two calibration profiles
    (946) or the state-evaluation suite (1,366).
  - The first build's validation list template shared one 8-gram, "turns each input list into an output list.", with
    one state-evaluation item. It was reworded before any measurement.
- **Amendment 1 (readout), registered before any importance measurement.**
  - The registered readout read the first answer token after the empty think block, with no answer anywhere in the
    packed input. Attempt 3's teacher unit showed it was invalid:
    - top-1 was `</think>` for 899 of 1,024 decisions;
    - P(A) + P(B) was 0.019 (the design's and the grant's amendment text say 0.017, an arithmetic slip corrected in
      `budget/decisions.md`);
    - accuracy was at chance;
    - items at the start of a packed sequence began an explanation ("We", "To").
  - The fix, made under the brief's clause 「应修正数据物化或评分位置定义」:
    - items became complete turns with the answer prefix;
    - the problems are byte-identical;
    - a readout gate was registered: per set, P(label) ≥ 0.8 and a label as top-1 ≥ 0.9.
  - Attempt 4 passed the gate:
    - measurement: P(' A') + P(' B') = 0.959, label as top-1 = 0.959;
    - validation: 0.965 and 0.965.
  - Nothing of the gradient, the deletions or any ranking existed when the amendment was made.
  - The cost of the fix: earlier items' correct labels are visible to later items in the same packed sequence. They belong to
    other problems and are balanced A/B. The effect on the teacher's logit(A) − logit(B):

    | Set | Mean after an A | Mean after a B | Spearman with the share of A before it |
    | --- | ---: | ---: | ---: |
    | Measurement | 3.02 | 2.42 | 0.08 |
    | Validation | 1.84 | 0.69 | 0.02 |

    The effect is small beside the teacher's overall A preference. It is identical for the teacher, the gradient and
    every deletion, because all read one frozen materialization.

## 2. Teacher behaviour (direct-decision proxy)

| Set / type | Prompt accuracy | Both orders | Accuracy, correct at A | Accuracy, correct at B | Median margin | P(' A') + P(' B') |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| measurement / deduction | 0.930 | 0.891 | 0.938 | 0.922 | 22.00 | 0.969 |
| measurement / induction | 0.562 | 0.250 | 0.875 | 0.250 | 1.75 | 0.977 |
| measurement / composition | 0.578 | 0.344 | 0.469 | 0.688 | 1.00 | 0.930 |
| measurement / analogy | 0.570 | 0.266 | 0.875 | 0.266 | 4.75 | 0.961 |
| measurement / all | 0.660 | 0.438 | 0.789 | 0.531 | 5.50 | 0.959 |
| validation / deduction | 0.977 | 0.953 | 0.969 | 0.984 | 25.00 | 0.984 |
| validation / induction | 0.641 | 0.406 | 0.609 | 0.672 | 4.00 | 0.938 |
| validation / composition | 0.461 | 0.172 | 0.734 | 0.188 | −1.12 | 0.992 |
| validation / analogy | 0.445 | 0.250 | 0.578 | 0.312 | −0.75 | 0.944 |
| validation / all | 0.631 | 0.445 | 0.723 | 0.539 | 5.00 | 0.965 |

- **Deduction.** The direct-decision readout measures a real decision: high accuracy, a large positive margin, and
  little difference between the two orders.
- **Induction, composition and analogy.** The non-thinking teacher is near chance and shows a strong order
  preference, for example 0.875 accuracy when the answer is A against 0.266 when it is B. On these types the margin
  mostly measures a label preference, not a reasoning decision.
- **Group construction.** Each group averages the two orders, which cancels a constant label bias.
- **Teacher-correct subset.** Groups correct in both orders: 112 measurement and 114 validation problems. It is
  reported beside the full set in §4.

## 3. The 36 blocks (primary aggregate: equal weight per type)

`I_grad` is the first-order estimate. `I_actual` is the real margin drop when the block is bypassed. Rank 1 means
the most removable (the lowest value). "KL" is the decision KL of the deletion on the same data. Accuracy is
measured after the deletion; the intact teacher scores 0.660 (measurement) and 0.631 (validation).

| Block | Meas. I_grad (rank) | Meas. I_actual (rank) | Meas. KL | Meas. accuracy | Val. I_grad (rank) | Val. I_actual (rank) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | −0.658 (6) | +6.163 (35) | 8.415 | 0.500 | −1.780 (1) | +6.232 (36) |
| 1 | −0.461 (11) | +5.983 (34) | 5.086 | 0.494 | −0.168 (16) | +2.994 (27) |
| 2 | −0.429 (12) | +0.437 (6) | 0.407 | 0.637 | −0.007 (17) | +0.494 (7) |
| 3 | +0.424 (28) | +1.963 (17) | 0.419 | 0.598 | +0.052 (20) | +0.340 (5) |
| 4 | +0.208 (26) | +1.626 (15) | 0.376 | 0.641 | +0.299 (25) | +0.550 (8) |
| 5 | −0.301 (15) | +1.413 (12) | 0.517 | 0.639 | −0.180 (15) | +0.652 (10) |
| 6 | −0.663 (5) | +6.228 (36) | 1.831 | 0.490 | −0.721 (6) | +6.163 (35) |
| 7 | −0.806 (4) | +1.194 (11) | 0.479 | 0.621 | −0.460 (8) | +0.790 (11) |
| 8 | −0.058 (17) | +2.065 (18) | 0.605 | 0.615 | −0.507 (7) | +1.084 (16) |
| 9 | −0.629 (8) | +2.604 (21) | 0.629 | 0.594 | +0.908 (32) | +1.452 (19) |
| 10 | +0.794 (34) | +2.744 (24) | 0.811 | 0.590 | +0.920 (33) | +2.137 (23) |
| 11 | +0.137 (23) | +3.514 (28) | 1.069 | 0.588 | +1.476 (36) | +3.614 (30) |
| 12 | +0.113 (21) | +3.989 (32) | 1.310 | 0.562 | −1.067 (3) | +3.156 (29) |
| 13 | −2.232 (1) | +2.669 (22) | 1.708 | 0.615 | −0.936 (5) | +1.876 (21) |
| 14 | +0.465 (30) | +3.301 (27) | 1.070 | 0.600 | +0.517 (30) | +2.886 (26) |
| 15 | +0.122 (22) | +3.975 (31) | 1.358 | 0.584 | +0.322 (26) | +3.833 (32) |
| 16 | +0.484 (31) | +2.940 (26) | 0.741 | 0.588 | +0.466 (29) | +3.925 (33) |
| 17 | −0.470 (10) | +2.708 (23) | 0.552 | 0.617 | −1.051 (4) | +1.335 (17) |
| 18 | +1.146 (35) | +2.814 (25) | 0.555 | 0.602 | +0.289 (24) | +1.562 (20) |
| 19 | +0.276 (27) | +4.118 (33) | 0.316 | 0.594 | +1.045 (34) | +4.410 (34) |
| 20 | −0.870 (3) | +1.684 (16) | 0.194 | 0.648 | +0.454 (28) | +2.145 (24) |
| 21 | −0.026 (18) | +1.538 (14) | 0.260 | 0.621 | −0.285 (12) | +1.013 (15) |
| 22 | −0.179 (16) | +1.461 (13) | 0.087 | 0.629 | +0.025 (18) | +1.383 (18) |
| 23 | +0.549 (33) | +2.396 (20) | 0.156 | 0.641 | +0.595 (31) | +2.110 (22) |
| 24 | +1.400 (36) | +3.689 (30) | 0.135 | 0.643 | +1.276 (35) | +3.022 (28) |
| **25** | **−1.339 (2)** | **−0.624 (1)** | 0.165 | 0.652 | **−1.222 (2)** | **−0.627 (1)** |
| 26 | +0.016 (20) | +0.406 (5) | 0.025 | 0.660 | −0.277 (13) | +0.151 (4) |
| 27 | −0.366 (13) | +0.147 (4) | 0.009 | 0.660 | −0.422 (10) | +0.133 (2) |
| 28 | −0.304 (14) | +0.067 (2) | 0.012 | 0.658 | −0.209 (14) | +0.346 (6) |
| 29 | +0.151 (24) | +0.577 (7) | 0.025 | 0.654 | +0.219 (22) | +0.571 (9) |
| 30 | +0.425 (29) | +1.061 (10) | 0.012 | 0.648 | +0.270 (23) | +0.991 (14) |
| 31 | −0.542 (9) | +0.118 (3) | 0.007 | 0.662 | −0.458 (9) | +0.138 (3) |
| 32 | +0.487 (32) | +0.915 (9) | 0.022 | 0.643 | +0.429 (27) | +0.877 (12) |
| 33 | +0.163 (25) | +0.866 (8) | 0.058 | 0.637 | +0.188 (21) | +0.911 (13) |
| 34 | −0.639 (7) | +2.065 (19) | 0.062 | 0.639 | −0.363 (11) | +2.324 (25) |
| 35 | −0.007 (19) | +3.570 (29) | 0.043 | 0.666 | +0.030 (19) | +3.742 (31) |

- **Real damage is a stable property of the blocks.**
  - Measurement against validation deletion ranking: ρ = 0.923.
  - The most removable blocks are late: 25, 27, 28, 31 and 26.
  - The most damaging are early (0, 6, 1) and middle (19, 16, 15, 12).
- **The gradient ranking is also fairly stable across sets** (ρ = 0.692) but disagrees with the damage. The
  disagreement is systematic, not sampling noise.
- **Sign.** The gradient is negative for 19 (measurement) and 17 (validation) blocks. The real damage is negative for
  block 25 alone.

## 4. Agreement, Top-K, regret and stability

**Agreement** (95% percentile intervals from 2,000 problem-group resamples within each type):

| View | Spearman ρ | Kendall τ_b | Sign agreement |
| --- | --- | --- | --- |
| measurement, primary | +0.158 [+0.083, +0.280] | +0.117 [+0.070, +0.200] | 0.500 [0.417, 0.556] |
| validation, primary | +0.268 [+0.132, +0.331] | +0.213 [+0.121, +0.267] | 0.556 [0.472, 0.611] |
| measurement gradient → validation deletion | +0.127 | +0.089 | 0.500 |
| validation gradient → measurement deletion | +0.202 | +0.171 | 0.556 |
| measurement / deduction · induction · composition · analogy | +0.316 · +0.538 · +0.275 · +0.262 | +0.206 · +0.397 · +0.213 · +0.206 | |
| validation / deduction · induction · composition · analogy | +0.253 · +0.227 · +0.492 · +0.452 | +0.203 · +0.175 · +0.369 · +0.378 | |
| measurement / pass 0 · pass 1 | +0.214 · +0.219 | +0.143 · +0.156 | |
| validation / pass 0 · pass 1 | +0.278 · +0.187 | +0.219 · +0.178 | |
| teacher-correct subset (112 / 114 problems) | +0.243 / +0.315 | +0.175 / +0.248 | |

**Top-K.** C_K is the K lowest primary I_grad.

| Set | K | C_K | Holds block 25 (truly least damaging) | Overlap with the true bottom K | Regret_K | Bootstrap: C_K holds the resample's best |
| --- | ---: | --- | :---: | ---: | ---: | ---: |
| measurement | 4 | 13, 25, 20, 7 | yes | 1 | 0 | 1.000 |
| measurement | 6 | + 6, 0 | yes | 1 | 0 | 1.000 |
| measurement | 8 | + 34, 9 | yes | 1 | 0 | 1.000 |
| validation | 4 | 0, 25, 12, 17 | yes | 1 | 0 | 0.959 (Regret 95%: [0, 1.43]) |
| validation | 6 | + 13, 6 | yes | 1 | 0 | 1.000 |
| validation | 8 | + 8, 7 | yes | 1 | 0 | 1.000 |

- **Stability across views.**
  - Every pass and every cross-set pairing holds block 25 at K = 4.
  - Within single types, C_4 misses the type's own least damaging block for measurement analogy (Regret 0.53) and
    measurement composition (0.12).
  - In the validation set it misses it for composition (0.27) and induction (2.11). Validation composition and
    induction recover by K = 6.
- **What the Top-K success rests on.** It comes from one block, 25, whose removal *raises* the margin and whose
  gradient is strongly negative.
  - The rest of each C_K mixes harmless blocks with the most harmful ones (0 and 6 at K = 6).
  - Excluding block 25, the truly next-best blocks have gradient ranks of 9–14 (measurement: 28 → 14, 31 → 9,
    27 → 13). This reading of the §3 table is descriptive and was not registered as a metric.
- **What a multi-round search would face.** Once 25 is removed, a gradient prefilter would have to find blocks like
  28, 31 and 27, which it ranks in the middle.

## 5. Comparison with existing metrics

| Set | Metric | ρ with real damage | ρ with I_grad | Top-4 | Top-4 overlap with true bottom 4 | Regret_4 / _6 / _8 |
| --- | --- | ---: | ---: | --- | ---: | --- |
| measurement | I_grad (this study) | +0.158 | — | 13, 25, 20, 7 | 1 | 0 / 0 / 0 |
| measurement | decision KL of the deletion (same data) | +0.739 | −0.129 | 31, 27, 30, 28 | 3 | 0.69 / 0.69 / 0.69 |
| measurement | Block Influence (1 − cos) | +0.611 | −0.019 | 31, 30, 32, 27 | 2 | 0.74 / 0.69 / 0.69 |
| measurement | residual-update norm ratio | +0.556 | −0.082 | 27, 31, 32, 28 | 3 | 0.69 / 0 / 0 |
| measurement | historical DEPTH single-block KL (calib base@v2) | +0.704 | −0.149 | 2, 3, 4, 8 | 0 | 1.06 / 0.74 / 0.74 |
| validation | I_grad | +0.268 | — | 0, 25, 12, 17 | 1 | 0 / 0 / 0 |
| validation | decision KL | +0.678 | −0.037 | 31, 27, 30, 28 | 2 | 0.76 / 0.76 / 0.76 |
| validation | Block Influence | +0.529 | +0.099 | 31, 30, 32, 27 | 2 | 0.76 / 0.76 / 0.76 |
| validation | update norm ratio | +0.481 | −0.004 | 27, 31, 28, 32 | 2 | 0.76 / 0 / 0 |
| validation | historical DEPTH KL | +0.763 | −0.095 | 2, 3, 4, 8 | 0 | 0.97 / 0.76 / 0.76 |

- **Different information.** The gradient's ordering is close to orthogonal to activation geometry and to KL
  (|ρ| ≤ 0.15).
- **Better rankings of real damage.** The KL and geometry metrics rank real damage far better and find 2–3 of the 4
  least damaging blocks. None of them puts block 25 in its Top-4: block 25's decision KL is 0.165, middling, while its
  removal improves the decision margin.
- **The historical DEPTH KL needs care.** It comes from other data and another metric. Its first removal, block 2,
  has gradient rank 12 (measurement) and 17 (validation). A gradient prefilter followed by KL scoring would therefore
  have excluded the KL search's own first choice.

## 6. Where the estimate fails, and why: evidence versus hypothesis

**Evidence from the scaled-update check** (measurement set; ratio = measured margin change ÷ ε·I_grad per block):

- **The implementation is verified.** At ε = 0.1, Spearman(Δm, I_grad) = 0.919 and the median ratio is 1.01.
  - The sign and the tensor placement are right. The CPU tests show the same, exact on a linear residual network.
  - On the GPU, the gradient pass's margins equal the teacher's exactly, and every block recomputation is bitwise
    equal.
- **Nonlinearity is the main cause.** Agreement falls as the perturbation grows: ρ is 0.653 at ε = 0.5 and 0.158 at
  the deletion. The ratio grows with ε for many blocks, for example:
  - block 15: 5.7 → 14.9 → 32.6;
  - block 12: 4.2 → 13.9 → 35.3.
- **Early blocks 0, 1 and 6.**
  - The local estimate is right at ε = 0.1 (ratios 0.75, 1.17, 0.97). It flips sign by ε = 0.5 for block 0 (−5.4).
  - The deletion is catastrophic: decision KL 8.4 / 5.1 / 1.8, accuracy 0.49–0.50, both-orders accuracy 0.00–0.15.
  - A first-order term cannot see this.
- **A vanishing first-order term.** Some blocks have |I_grad| near zero but large real damage, with ratios already
  extreme at ε = 0.1:
  - block 35: I_grad −0.007, damage +3.57, ratio −192;
  - block 21: ratio −10.8; block 26: 7.0; block 15: 5.7.
  - Higher-order terms dominate even for small perturbations.

**Evidence of measurement limits:**

- **Bf16 backward nondeterminism.** Recomputing one packed sequence's gradient changed item-level I_grad by up to 0.47
  (measurement) and 0.97 (validation). The median item-level |I_grad| is 1.6. The deletions and the teacher forward
  are bitwise repeatable.
- **The aggregate effect of that noise was not measured.** It is averaged over 128 problems per type, and the
  cross-set stability (ρ = 0.69) suggests it is not dominant.

**Task bias.**

- **Evidence.** The near-chance types carry a strong label preference (§2). Per-type agreement varies widely between
  the sets, for example induction 0.54 / 0.23 and analogy 0.26 / 0.45.
- **Not only the near-chance types.** On deduction, where the teacher decides correctly, agreement is still weak
  (0.32 / 0.25).
- **Hypothesis.** The weak agreement is not caused only by the near-chance types.

**Hypotheses, untested here:**

- **Layer interactions.** Single deletions cannot show them, and they matter for a multi-round search.
- **Early blocks.** They may carry residual-scale or attention-sink structure whose removal is a global change rather
  than a small one.

## 7. Compute and money

| Unit | GPU time (L40S) | Peak allocated |
| --- | ---: | ---: |
| teacher pass, 22 packed sequences, with the checks | 20.0 s (0.72 s per sequence) | 9.9 GiB |
| gradient, measurement set: 512 decisions, 10 sequences | 608.6 s (1.19 s per decision) | 14.8 GiB |
| gradient, validation set: 512 decisions, 12 sequences | 587.1 s (1.15 s per decision) | 14.7 GiB |
| 36 deletions × 22 sequences | 446.8 s (0.56 s per forward) | 8.3 GiB |
| 72 scaled updates × 10 sequences | 414.6 s | — |
| driver total, from start to ALL_DONE | ~35 min | |

The reverse sweep (one block's graph at a time) kept the gradient pass at 14.8 GiB. A whole-graph backward would have
held about 38 GB of activations beside the 8 GB teacher.

**Attempts.** All four on one L40S at $1.09/h, no volume:

| Attempt | Run | Cost | What happened |
| --- | --- | ---: | --- |
| 1 | `…_200521` | $0.153 | The driver did not register the model adapters, a pod-only failure that the test configuration had hidden. Fixed, with a regression test that starts from an empty registry. |
| 2 | `…_201647` | $0.4856 | The agent's error: a tmux cleanup killed the live launcher, matching a session-name prefix, right after the pod was created. The pod stood idle until it was deleted. Teardown was confirmed and reconciled by hand (`closeout/outcome.json :: manual_teardown`). |
| 3 | `…_205042` | $0.181 | The teacher unit showed the registered readout invalid. Stopped; amendment 1. |
| 4 | `…_210623` | $0.7989 | COMPLETE, 43.3 min. |

- **Totals.** $1.6185 of the $8.00 ceiling.
- **Settlement.** Provider-posted so far for attempts 1–3: $0.1488, $0.4741 and $0.0985 (the last partial). Attempt 4
  is not yet posted. The figures will settle when the tails post.
- **Position at 21:57Z.** Committed $1,193.6404, with seven unposted tails counted. $16.3596 is left under the
  $1,210.00 cap; the balance is $16.3952.

## 8. What a gradient-prefiltered search would cost

Estimates from this round's measurements and SOB1's DEPTH search, for 36 → 16: 20 rounds, 530 candidates in a full
scan.

| Search | Candidate scoring | Prefilter cost (20 rounds) | Total (estimate) |
| --- | --- | --- | --- |
| Full scan, KL scorer (SOB1's DEPTH operator, L40S) | 530 × 20.8–27.2 s | — | **3.1–4.0 h** |
| Gradient Top-4, per-decision gradient on the measurement set (as measured) | 80 × 20.8 s = 0.46 h | 608.6 s × (Σ blocks ÷ 36) = **2.5 h** | ~2.95 h |
| Gradient Top-6, the same | 120 × 20.8 s = 0.69 h | 2.5 h | ~3.2 h |
| Gradient Top-4, one summed-margin backward per sequence (not measured) | 0.46 h | ~2.3 s × 10 sequences per round ≈ 6 min | ~0.56 h |
| Full scan, real margin deletion on the measurement probes | 530 × ~5.6 s (as measured) | — | ~0.6–0.8 h |

- **With per-decision gradients, the prefilter saves nothing.** The gradient pass alone costs as much as most of the
  full KL scan. The registered measurement needed per-decision values for its intervals; a search would not.
- **A summed-margin gradient would be about 5× cheaper than the full KL scan.** That estimate is not measured.
  - It holds only if the candidates are scored by the same objective the prefilter was validated against.
  - Here the prefilter was validated against the probe margin, not against the KL scorer, and it would have excluded
    the KL search's first choice.
- **Scoring by the probe margin directly is already cheap.** About 5.6 s per candidate, so a full scan is under an
  hour and leaves little for a prefilter to save.

## 9. Recommendation

- **Do not adopt a gradient Top-4 or Top-6 prefilter for the 36 → 16 search on this evidence.** In this single round:
  - its regret is 0 only because of one outlier block;
  - its ranking of real damage is weak (ρ 0.16 / 0.27) and its signs are at chance;
  - it ranks catastrophic blocks among the most removable.
  - K = 6 and K = 8 add nothing over K = 4 here, beyond validation K = 4's 0.959 bootstrap rate.
- **If the maintainer wants to continue, the next informative test is small and needs its own decision.** Run a few
  rounds of a real greedy deletion on the probes (the margin objective), say 36 → 30.
  - In each round, recompute the gradient on the pruned model and record whether C_K holds that round's best and its
    regret. This measures the multi-round level directly. Estimated well under 1 GPU hour.
  - Optionally add a hybrid candidate set: the gradient's Bottom-K together with decision-KL's Bottom-K. This is a
    new design, not tested here.
- **For the eventual selection objective,** the probe margin, the decision KL and the calibration KL rank blocks
  differently. Which one a 36 → 16 selection should optimise is a maintainer decision. No metric here has been shown
  to predict reasoning after recovery.

## 10. Verification and records

- **Core** (`tests/initialization/test_layer_importance.py`, 19 tests). Checks:
  - exact equality on a linear residual network;
  - central finite differences on a tiny Qwen3;
  - α = 0 is the DEPTH bypass;
  - the reverse sweep equals the whole-graph backward;
  - no parameter gradient is produced and flags are restored.
- **Experiment** (`scripts/stages/stage-1/depth_reasoning_importance/tests`, 26 tests):
  - every verifier rejects its swapped candidates;
  - determinism;
  - order parity;
  - each decision precedes its own label;
  - the committed data is the build;
  - the driver end to end on a tiny model: every unit, persistence, resume without re-measuring, the readout gate, an
    empty adapter registry.
- **On the pod:**
  - data hashes, all 1,024 items re-tokenized identically, and the packing re-planned identically;
  - the teacher forward repeated (Δ = 0) and own logits equal to the adapter path (Δ = 0);
  - the readout gate;
  - block 0's bypass equal to the scaled update at α = 0 (Δ = 0).
- **Records.**
  - Design: `configs/stages/stage-1/depth_reasoning_importance/design.json`.
  - Data: `data/stages/stage-1/depth_reasoning_importance/p1_probes_v2/`.
  - Runs: `logs/stages/stage-1/depth_reasoning_importance/runs/`.
  - Results: `logs/stages/stage-1/depth_reasoning_importance/results/p1_measurement.json`.
  - Grant, closure and decisions: `logs/stages/stage-1/depth_reasoning_importance/budget/`.
