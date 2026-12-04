# depth_residual_selection: preparation (READY_FOR_REVIEW, 2026-12-04)

Stage 1, branch `research/reasoning-inheritance`, not merged. This round is preparation only, on the dev box.

**Money.** The residual arm's new spending in this round is **$0**: no grant was issued and no paid resource was
created for it. The project is not idle, though. depth_margin_selection's gradient-arm training
(`dms_train_20261204_005858`, pod `b7fux6gg12f6tj`) keeps running and billing under its own authorization. This
round does not change, restart or read from that session.

**State.** The design, the metric, the search, the session chain, the training template, the budget and the storage
plan are prepared and checked on CPU. Nothing in the formal phase has been done:
- no formal window-residual scoring has run;
- no initialization weights have been built;
- no optimizer step or evaluation has run;
- no grant, issue, provider resource or storage purchase was made;
- no protected weight was moved or deleted.

Design: [`design.json`](../../../../configs/stages/stage-1/depth_residual_selection/design.json). Budget record:
[`budget/decisions.md`](../../../../logs/stages/stage-1/depth_residual_selection/budget/decisions.md).

## 1. What is compared

Four ways of choosing which 16 of the teacher's 36 blocks a depth-only student keeps. Everything else is held fixed:
the calibration task, the final structure (16 teacher blocks verbatim, each run once, 2,003,851,776 parameters) and
D's recovery recipe.

| condition | selection | its training and evaluation |
| --- | --- | --- |
| D | the registered KL greedy search (SOB1) | reused (sealed, bound by sha256) |
| gradient arm (`depth_margin_grad`) | the signed gradient of the response preference margin | depth_margin_selection's `dms_train` (running) |
| real-margin arm (`depth_margin_real`) | the real bypass damage to the response preference margin | depth_margin_selection's `dms_train` (next) |
| **residual arm (`depth_residual`)** | **the local window residual-update error of bypassing each block (this experiment)** | proposed `drs_train` |

The residual search starts from the full teacher. It removes one block per round and re-scores every surviving block
on the current student, until 16 blocks remain. There is:
- no Keep candidate (the V1-mix "keep on a tie" rule is not used);
- no protected block;
- no merge, recurrence, parameter compensation or new training loss.

**Forward tokens differ between conditions.**
- D's KL search and the residual search read only the original packed calibration stream. The residual search reads
  no label.
- depth_margin_selection's two searches also read each turn's `dms_pref@v1` pair. Derived responses (resampled
  positives, injected or resampled negatives) are scored there as causal branches from the original context.

The four selections therefore do not all see identical forward tokens.

## 2. The metric (registered before any measurement)

Let A, B, C be three **adjacent surviving** blocks of the current student, and B the candidate. Let x be the current
student's input to A, captured in its own forward:

    y = C(B(A(x))),   y_-B = C(A(x)),   r = y - x,   r_-B = y_-B - x

    E_i(B) = Σ_{p∈M_i} ||y_-B,p − y_p||² / ( Σ_{p∈M_i} ||y_p − x_p||² + ε ),    E(B) = Σ_i w_i E_i(B)

Each round removes the block with the smallest E(B).

| rule | registered value |
| --- | --- |
| neighbours | The current student's surviving neighbours. A removed block never re-enters a window: for surviving blocks [1, 4, 7], the window of 4 compares F7(F4(F1(x))) with F7(F1(x)). Every round re-derives the neighbours, inputs and scores from a fresh forward. |
| boundary | First surviving block: C(B(x)) against C(x), with x its input (the embedding output). Last surviving block: B(A(x)) against A(x). Both windows are **two blocks long**; the denominator is that two-block window's own reference update energy. |
| scoring mask M_i | Turn i's **prediction positions** under `supervised_target_v1`: the hidden state at p whose next token p+1 is a scored target. These are the positions D's KL search reads logits at. The forward always runs over the whole row with its full causal context; the mask only selects which positions are summed. |
| placements | Numerator and denominator are each summed over every placement of the turn, then divided once. A fragment and its prefix restart in the next row each keep their own context, so a repeated position counts once per placement. This is how D's KL and the margin pool placements. The real stream has 231,217 scored placements over 558 turns, of which 20,014 are repeats. |
| no other aggregation | Never a mean of per-token ratios. The denominator is never the hidden-state energy; it is the reference residual-update energy. |
| precision | The model runs in bf16. Every statistic comes from the float64 upcast of the model's tensors and is summed in float64 per position, per turn, over rows and over turns. |
| ε | 1e-12. It only makes the formula total. Under the zero-reference rule an admitted turn has den_i ≥ 1e-6·m_i, so ε moves E_i by at most 1e-6 relative. Each round records min den_i/m_i, which shows how far the data are from that bound. |
| zero reference energy | If den_i < 1e-6·m_i (m_i = the turn's scored placements), the round **refuses** before any choice and names the turn and the window. There is no fallback and no exclusion. |
| non-finite values | A non-finite sum or score refuses the round the same way. |
| ties | The smallest E wins, then the lower teacher index (the KL search's rule, `contribution.greedy_removal`). Every candidate tied at the minimum is recorded. |
| weights w_i | The frozen full-set weights (sha256 `6850895a…`): 1/5 per domain, equal over sub-types (mode included), equal over each sub-type's turns. |

**Diagnostics.** These are recorded per candidate. They are never searched, re-screened or mixed in:
- the unnormalised squared error Σ w_i num_i;
- the reference energy Σ w_i den_i;
- the residual-update norm ratio Σ w_i √(alt_i/den_i);
- the cosine Σ w_i dot_i/√(alt_i·den_i);
- E by domain.

**What E measures.** E measures how much bypassing B perturbs the current student's local computation around B,
relative to what that window computes. It is not a measurement of the recovered student's reasoning.

The rules are bound into the search identity (`metric.RULES`) and are not adjusted on any outcome.

## 3. Implementation

- **Core** (generic, no layer index, window rule or data):
  [`window_residual.py`](../../../../src/aadistill/initialization/statistics/window_residual.py).
  - `captured_block_io`: one forward of the current model records every surviving block's input and the last block's
    output.
  - `replayed_blocks`: runs the window's blocks after the candidate on the candidate's recorded input. It runs over
    the whole sequence, with the model's own mask and rotary embeddings, and stops the forward once those blocks are
    done. The successor's attention and keys/values are therefore recomputed from the changed input.
  - `masked_sums`: the four float64 sums (num, den, alt, dot) per group of positions.
  - `bypassed_window_output`: the same quantity from a full bypass forward, used as the equivalence reference.
- **Experiment layer** ([`scripts/stages/stage-1/depth_residual_selection/`](../../../../scripts/stages/stage-1/depth_residual_selection/)):
  - `windows.py`: the window rule;
  - `data.py`: D's packed rows rebuilt and checked, the prediction positions, the frozen weights;
  - `metric.py`: E, the numerical rules, the per-round record;
  - `search.py`: the greedy loop, journal and resume;
  - `driver.py`: the pod entry;
  - `inits.py` and `teacher.py`: depth_margin_selection's mechanisms bound to this design;
  - `launch.py`, `training_design.py`, `plan.py`, `reuse.py`, `analysis.py`, `proposal.py`, `storage_plan.py`.
- **Cost of one round** over n surviving blocks, per packed sequence: one forward of the current student (n blocks)
  plus one replayed block per candidate that has a successor (n − 1). Over the 20 rounds that is 1,040 block forwards
  per sequence.
- **Each round's journal record holds:**
  - the current student: kept teacher indices, the teacher-index → position map, and a student id (sha256 of the root
    teacher and the kept list);
  - for every candidate: its window members and kind, the weighted squared error, reference energy, E and the
    diagnostics;
  - the chosen block, the ties at the minimum, and the map after removal;
  - the identity of the metric, the data (items, packing identity, weights, positions), the teacher, the code (sha256
    of 20 files) and the execution;
  - the per-turn float64 sums, in `sums/round_XX.pt`, bound by sha256.

## 4. Verification (CPU; no paid canary)

**Real calibration data, rebuilt on CPU** (`data.load`):
- packing identity `f134fa8c…`;
- 79 sequences, 636 segments, 78 fragments;
- 231,217 scored placements, 20,014 of them repeats;
- weights `6850895a…`, summing to 1.0;
- every one of the 558 turns holds scored positions (at least 4).

These are D's recorded values.

**Tests.** A tiny random Qwen3 is used throughout: float64 in [`test_drs.py`](../../../../scripts/stages/stage-1/depth_residual_selection/tests/test_drs.py) (24 tests) and [`test_window_residual.py`](../../../../tests/initialization/test_window_residual.py) (3 core tests); the driver rehearsal runs it in float32.

| claim | test |
| --- | --- |
| the cached window computation equals the actual bypass forward | **bitwise** (`torch.equal`), for every candidate under five removal sets (none, {2}, {0,3}, {5}, {1,2,4}); the replay runs only the window's later blocks and leaves no hook |
| windows and inputs come from the new current student after each removal | x and y equal, bitwise, the inputs and outputs of a physically pruned copy of the model; every journal round's windows are recomputed from that round's survivors |
| the successor's attention is recomputed | perturbing the candidate's input at position 0 changes the replayed output at position 5 |
| boundary windows | first: x is the embedding output, y_-B = C(x) equals block C run alone on it; last: y_-B equals B's input |
| mask and aggregation | E equals a brute-force computation from full forwards (turn 0 split over two rows, three weights) to 1e-10 relative; E is the weighted ratio of sums, not a mean of ratios; changing a token outside the mask changes E (full context), removing a masked position changes it too |
| numerical rules | NaN refuses, den below 1e-6 per position refuses, exact ties are recorded and resolved to the lower index |
| resume equals no interruption | a search stopped after round 1 and resumed reproduces the uninterrupted removal order, every round record and every per-turn sums file; the re-score of the last replayed choice is exact (abs diff 0.0); a journal of another identity, or with an altered sums file, is refused |
| pod entry (rehearsal) | the driver runs preflight → search → init build (tensor digests in the record) → put → handoff to COMPLETE; a takeover with everything secured replays and rebuilds nothing; a pod lost after the build recovers the upload from the relay without re-sending it (the relay is stubbed at its boundary) |
| registration changes nothing existing | every existing arm's `DC.ARMS` entry equals the committed one; the margin arms still dispatch to depth_margin_selection's launcher (`dms_train`); depth_margin_selection's design, training design and both training plans are byte-identical to 8d727da9, and re-deriving both plans reproduces the committed bytes |
| reuse | a kept set equal to D's reuses D only when every tensor digest equals D's; a margin arm is reused only on the same `model.safetensors` sha256 |

On the pod, the driver's **preflight** repeats the bitwise equivalence check before round 1 in bf16. The cases are a
first, a middle and a last candidate of the full teacher, and a middle candidate after one removal. Any difference
refuses the session.

Related suites were run once at the end, in the isolated worktree: depth_margin_selection, depth_merge and depth_recurrence, the setup and session integration tests, and the core prefix-reuse test.

- **With this round's changes:** 367 passed, 15 skipped, 34 failed and 20 errors.
- **On a clean worktree at 8d727da9, run the same way:** 340 passed, 15 skipped and the same 34 failed and 20 errors. The 54 test ids are identical.

The failures come from gitignored local artifacts and setup roots that a fresh worktree does not hold. None is introduced here, and the 27 extra passes are this round's tests.

## 5. Execution chain

- **Session kinds.** Two kinds run on DMR1's session mechanism (`depth_merge.session`), the same mechanism depth_margin_selection uses: one L40S, the container disk, no network volume. Each needs its own grant, and none exists.
  - **`drs_select`**: runs `driver.py`. It stages the calibration file as a local asset bound by sha256 and downloads the teacher by its pinned revision, which is byte-checked before load.
  - **`drs_train`**: runs DMR1's `train_driver` on the plan derived from the committed init record. Its launcher is `depth_residual_selection.launch` (variant `DRS`).
- **Setup on the pod.** `autoinit_preflight_setup.sh` has a new `stage1_depth_residual_selection` branch. It recomputes the study identity, the harness and the kind's bound records from the pod's own files.
- **Declared artifacts** (`artifacts.json`): report, error, preflight, journals, per-round sums and init records. The orchestrator secures them to the dev box on every poll. The init weights go to the relay from the driver.
- **Price check** (`$0`). The `drs_select` launch spec prices at $2.9838 all-in at $1.11/h, inside the proposed $2.99 cap. `drs_train` is refused until its plan exists. That is correct: no init exists yet.
- **Resume.**
  - **Selection:** `stage-resume` stages an earlier attempt's secured journal, sums and init record. The search replays the journal after the greedy-rule and identity checks, re-scores the last choice exactly, and continues.
  - **Init:** the state machine is `BUILT → ON_RELAY → COMPLETE`. The descriptor is written before the upload. A lost upload is recovered from the relay by its registered prefix and hashes. A COMPLETE record is reused.
  - **Training:** DMR1/SOB1's unit state machine resumes from the latest complete save point on the relay. The rotation keeps a verified copy until the next one is handed off.

## 6. Training and evaluation plan

- **Template.** [`training_plan_template_depth_residual.json`](../../../../logs/stages/stage-1/depth_residual_selection/plans/training_plan_template_depth_residual.json) is SOB1's depth unit at seed 20260726, with full 9,701 steps and D's data, order, packing, context, batch, losses, optimizer, schedule and trainable parameters.
  - Only the run name, the paths and the initialization lineage differ from D's unit.
  - These are the same fields in which the gradient arm's committed plan differs.
  - The initialization fields are **`PENDING_BINDING`**. No init record is fabricated.
- **Training design.** The training design is generated by depth_margin_selection's rule. Its recipe keys equal the margin arms' design apart from the arm list. The window residual error is not a loss.
- **Reuse.** If the built init is tensor-for-tensor an existing condition's, that condition's training and evaluation are reused and no `drs_train` runs (`reuse.py`). For D this is checked against its 178 tensor digests; for a margin arm, against the same shard sha256.
- **Evaluation.** Evaluation follows D's protocol in both modes on all of eval-set-1. The primary measure is the thinking-mode 570-item static fluid core; every other unit is reported separately.
- **Comparisons** (`analysis.py`): E − D, E − G and E − R, as paired per-item differences with a group-bootstrap 95% interval. They are descriptive, single-seed, with no threshold.
- **Diagnostics.** The init's KL and CE (the step-0 evaluation), its response preference margin by pair type, and its window errors are reported. None of them cancels the approved training.

## 7. Budget (proposal; nothing issued)

| kind | expected | per-session hard cap | all attempts (ceiling) | closeout reserve |
| --- | ---: | ---: | ---: | ---: |
| `drs_select` (search, init, preflight, margin diagnostic) | $1.36 | $2.99 | $4.49 (×1.5) | $1.00 |
| `drs_train` (9,701 steps, both modes of eval-set-1) | $16.71 | $33.05 | $44.62 (×1.35) | $1.00 |
| total | $18.07 | | $49.11 | $2.00 → **$51.11** |

**What the estimates rest on.**

Measured:
- block forward 16.45 ms per block per 8,192-token sequence (D's eleven KL rounds);
- session parts from depth_margin_selection's selection: create to teacher loaded 6.2 min, init build 1.0 min, put and verify 0.7 min, margin pass 1.3 min;
- training 4.83 s/step and evaluation 1.22 h, both from D's session. The live gradient arm runs 4.80 s/step.

Assumed, not measured:
- 2 ms per replay of set-up overhead and 3 ms per candidate-sequence for the float64 statistics: 3.5 of the search's expected 26 minutes;
- the selection's memory, about 10.8 GiB of 44.4.

Training memory is D's measured peak: 39.39 GiB allocated, 2.90 GiB least free.

**Funding**, read live at 2026-12-04T10:42Z:
- project cap $1,310.00; committed $1,212.78; remaining **$97.22**; balance $147.66.
- depth_margin_selection's open grants still hold **$92.49** in unspent ceilings and reserves (dms_select $12.00 + $1.00, dms_train $78.49 + $1.00), so **$4.73** is free for new grants. **The gap is $46.38.**
- Two older grants record no closure (`dmr1_loop_train`, $56.56 + $1.00; `projected_residual_engineering`, $3.00). Their experiments' sessions are over. If they are counted too, the gap is $106.94.
- **Projection after depth_margin_selection.** If its remaining sessions bill their expected $22.20 and its grants close, the cap leaves about $75.02. That covers $51.11 if the two closure-less grants are closed; if they are not, the gap is $36.65.
- Nothing here reuses a closed grant's remainder.

## 8. Storage and retention

Sizes:
- init bf16: 3.73 GiB;
- fp32 final: 7.47 GiB;
- one save point: 19.50 GiB;
- the training session's relay need, by the gate's own computation, is 40.05 GiB: two overlapping save points plus a 1.00 GiB margin, plus the 0.06 GiB session bundle. The rotation is not reduced.

[`storage_plan.json`](../../../../logs/stages/stage-1/depth_residual_selection/plans/storage_plan.json) walks forward
from where depth_margin_selection's own plan ends:
- **relay:** about 41.30 GiB of headroom after its two trainings and relocations (projected from the 00:56Z live read);
- **dev box:** 20.42 GiB free now, less 15.22 GiB for its two finals and their evidence, which leaves 5.20 GiB.

| step | need | headroom | result |
| --- | ---: | ---: | --- |
| `drs_select`: the init on the relay (KEEP) | 4.79 GiB | 41.30 GiB | fits |
| `drs_train`: the training's relay need | 40.05 GiB | 37.51 GiB | **gap 2.55 GiB** |
| final + evidence to the dev box (registered placement) | 7.61 GiB | 4.70 GiB | **gap 2.91 GiB** |

Options are listed for the maintainer; none is taken.
- Place the residual final on the relay (finals placement `relay`). That removes the dev-box gap at $0 but not the relay gap during training.
- Retire depth_margin_selection's two inits from the relay after its trainings (+7.47 GiB). They are KEEP and the only copies, so this needs the maintainer's decision, a consumer audit and a verified byte-identical rebuild (AGENTS.md 2.5).
- Move other objects, by decision.
- Buy storage, which is not authorized.

Retention:
- the init is KEEP on the relay (its rule is registered in `depth_merge.storage`);
- save points rotate;
- the final goes to its placement through the option A relocation procedure;
- evidence is secured to the dev box and the small records are committed.

## 9. Isolation from the running session

- **Where the work was done.** All work was done in a separate git worktree (`~/AlphaAvatar-distill-drs`) at the fixed commit `8d727da9`, the gradient arm's session commit.
- **The main working tree was not modified.** The running orchestrator executes from it, and its takeover would too. Neither the gradient arm's run directory, grant, authorization, checkpoints nor the DMS designs changed. The training pod was not used for any measurement.
- **Shared files changed.** These are additive registrations:
  - `depth_merge/common.py`: the `DRS` arm;
  - `depth_merge/plan.py` and `depth_merge/train_driver.py`: dispatch to this experiment's init check and launcher;
  - `depth_merge/storage.py`: the init's retention rule;
  - `autoinit_preflight_setup.sh`: the session branch;
  - `stage_attribution.py`: the registry entry.

  Four of these files belong to DMR1's harness identity. A DMS session issued after they enter the main tree would bind a different harness hash; its behaviour would not change. They therefore enter the main tree only after depth_margin_selection's sessions finish.
- **Branch timing.** The commit reaches `research/reasoning-inheritance` after the real-margin arm's session commit, so both margin arms run on the same code.

## 10. Decisions owed to the maintainer

1. **Approve the metric and its numerical rules as registered.** These are:
   - the prediction-position mask;
   - pooling over placements;
   - ε = 1e-12;
   - refusal below 1e-6 reference energy per position;
   - refusal on non-finite values;
   - two-block boundary windows with no protection.
2. **Funding.** Grants for `drs_select` and `drs_train`, issued when depth_margin_selection's grants close, and a bookkeeping closure of the two closure-less grants. Otherwise the remaining gap must be met another way.
3. **Storage.** Choose how to close the 2.55 GiB relay gap during training and the 2.91 GiB dev-box gap for the final.
