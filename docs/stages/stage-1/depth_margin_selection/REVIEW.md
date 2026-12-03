# depth_margin_selection: preparation for review (READY_FOR_REVIEW, 2026-12-03)

Stage 1. Branch `research/reasoning-inheritance`, not merged. Prepared at **$0**:

- no formal selection has run;
- no initialization weights exist;
- no optimizer step has run;
- no evaluation has run.

Design: [`configs/stages/stage-1/depth_margin_selection/design.json`](../../../../configs/stages/stage-1/depth_margin_selection/design.json).
Budget record: [`logs/stages/stage-1/depth_margin_selection/budget/decisions.md`](../../../../logs/stages/stage-1/depth_margin_selection/budget/decisions.md).

## 1. Question, conditions, what is fixed

> With the calibration task, the final structure and the recovery training fixed, does changing the depth-selection
> metric improve the recovered student's real capability?

The three conditions differ only in how the 20 removed blocks are chosen. Each new arm is a greedy search that starts
at the full 36-block teacher and removes one block per round, re-scoring the current model every round.

| condition | how blocks are chosen | structure | training |
| --- | --- | --- | --- |
| **D** (`depth_only`, reused) | KL greedy search, already done | 16 blocks, 2,003,851,776 parameters | seed 20260726, done; nothing re-run |
| **G** (`depth_margin_grad`) | signed gate derivative `dJ/dg_l` | 16 teacher blocks, verbatim | after review: D's recipe, seed 20260726 |
| **R** (`depth_margin_real`) | real bypass damage `J(S) − J(S∖l)` | 16 teacher blocks, verbatim | after review: same |

**D's details:**
- Kept blocks: `[0,1,4,5,6,7,10,12,18,19,22,23,24,29,31,34]`.
- Init sha256 `76c8ca19…`; final `5635c33e…`.
- Its first eight rounds came from an earlier search journal. G and R inherit nothing from that journal.

**Fixed across all three conditions:**
- the teacher `Qwen/Qwen3-4B@1cfa9a72…`, with its tokenizer, chat template and modes;
- the calibration data, packing and scored positions (§2);
- verbatim teacher blocks: no merge, no recurrence, no hidden-state loss;
- D's recovery unit field for field (§7);
- D's eval-set-1 protocol.

## 2. The original calibration data, traced from D's records

D's DEPTH search (SOB1 `build.json :: depth`, config hash `58c86cde…`) read `calib.hybrid_d4_base@v2`. Its profile record is `hybrid_profiles_v2.json`.

| identity | value | checked |
| --- | --- | --- |
| items file | `artifacts/stages/stage-2/teacher_modes/calibration_v3/calib.hybrid_d4_base.v2.items.jsonl`, sha256 `c335032d…` | re-hashed now; equal to the profile record |
| size | 532 examples, 558 turns, 211,203 unique scored positions | |
| packing | `ForwardContext(8192, 20261105)`, sha256-keyed shuffle, sequential packing with truncation, prefix restart, continuous causal positions | |
| packing identity | `f134fa8ce401bfba…` | **rebuilt on CPU by `rows.packed_rows`** with the operator's own functions; equal to the Research A search record |
| packing counts | 79 sequences, 636 segments, 78 fragments, 644,493 non-padding tokens, 231,217 scored, 20,014 repeated | **all six equal D's record** |
| scored positions | `positions.supervised_target_v1`: every assistant-tagged response token, reasoning included | |
| KL aggregation | per-item mean over all its placements, then per sub-type (mode included), then per domain, then 1/5 per domain | read from `causal_kl_greedy.py` |

The selection driver refuses to read anything unless the identity and counts equal D's
(`rows.packed_rows(check=True)`).

**What stays and what is added:**
- The calibration file is not edited.
- The negatives are derived data, registered apart under `data/stages/stage-1/depth_margin_selection/pairs_v1/`.
- They add scored inputs (§4): the forward tokens are not the KL's tokens.
- Nothing derived here enters Stage-3 training data.

## 3. Positives and negatives

**Positives are checked by each task's own verifier**, not assumed correct because the teacher wrote them:
- fluid families: `score_battery.score_static` under scoring protocol v2;
- code: `generation_adapter.external_answer`;
- gsm8k, openmath, squad_v2 and hotpot: `verify_answer_key`;
- tool turns: `tool_episodes.verify` on the whole episode.

Each non-tool row is joined to the sealed generation record that produced it by exact prompt-plus-output ids (499/499).

**Negatives use one of four mechanisms** (`pairs.py`). Each must stay in the same language and format, at similar
length, carry one locatable error, and be refused by the task's own gold or verifier. "Differs from the reference" is
never taken as wrong.

| mechanism | used for | the error | verified by |
| --- | --- | --- | --- |
| `answer_span` | non-thinking QA answers with no derivation | every occurrence of the gold span → one same-shape distractor from the supplied passage (an evidence-use error) | the span rule refuses |
| `tool_argument` | non-thinking tool calls | one numeric or enumerated argument changed (a tool-decision error) | step gold (Pivot) / recorded execution (Toucan) refuses |
| `evidence_value` | tool answer turns | one number copied from a recorded tool response changed everywhere | the recorded tool outputs |
| `injection_continuation` | every response with a visible derivation: all thinking turns; non-thinking fluid, code, math | a wrong value injected at the first derived value (or, failing that, the answer's first appearance); **the same teacher continues** under the traces' own decoder (`nucleus_v1`, 4 seeds) | accepted only if the verifier refuses the continuation's final answer; a continuation where the teacher corrects itself is recorded and passed over |

A deterministic edit is used only where nothing before the changed value derives it. Changing only the final answer
of a derivation would leave an internal contradiction a model could detect without reasoning. The brief rules that
out, so every derivation gets a continuation instead.

**Injection points:**
- The first derived value (a number the prompt does not contain) exists for 134 of the 228 plans. It sits a median
  17% into the response.
- The other 94 (names, lists, grids) can only use the answer's first appearance. That point is late: 48 of them are
  the final answer itself.

### Coverage

The deterministic negatives are built now; the continuations wait for a GPU.

| domain | mode | turns | positive verified | negative built | needs generation | unresolved | valid pairs now | upper bound after generation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| abstract_analogical | H-N | 20 | 4 | 0 | 20 | 0 | 0 | 4 |
| abstract_analogical | H-T | 6 | 6 | 0 | 6 | 0 | 0 | 6 |
| compositional_generalization | H-N | 43 | 27 | 0 | 43 | 0 | 0 | 27 |
| compositional_generalization | H-T | 10 | 10 | 0 | 10 | 0 | 0 | 10 |
| inductive_rule_discovery | H-N | 23 | 16 | 0 | 23 | 0 | 0 | 16 |
| inductive_rule_discovery | H-T | 9 | 8 | 0 | 9 | 0 | 0 | 8 |
| supporting | H-N | 340 | 316 | 254 | 35 | 51 | 254 | 284 |
| supporting | H-T | 50 | 48 | 6 | 32 | 12 | 6 | 37 |
| task_contained_deduction | H-N | 46 | 41 | 0 | 46 | 0 | 0 | 41 |
| task_contained_deduction | H-T | 11 | 11 | 0 | 11 | 0 | 0 | 11 |
| **total** | | **558** | **487** | **260** | **235** | **63** | **260** | **444** |

**Positives:**
- 428 of 499 non-tool positives pass their verifier; all 59 tool turns pass episode admission.
- The verifier refuses 71 teacher responses:
  - 44 non-thinking fluid: grid 16 of 20, scan 16 of 19, knights-and-knaves 4 of 6, string 4 of 13, list 3 of 10,
    ordering 1 of 21;
  - 1 thinking string-induction;
  - 2 code;
  - 3 math: gsm8k 1, plus openmath 2 that write no `\boxed{}` and so are unverifiable rather than shown wrong;
  - 21 QA, refused by the span rule.
- I read the 21 refused QA cases ([`adjudication.json`](../../../../data/stages/stage-1/depth_margin_selection/pairs_v1/adjudication.json)):
  - **10 are correct paraphrases** the verbatim span rule misses ("1398 to 1402" for "1398–1402", "three" for "3");
  - **11 are wrong** (Bass Rock instead of Tantallon Castle; World War I instead of the Second World War; three
    abstentions where the passage answers).
- The adjudication is not applied: `selection.accept_adjudication` is false until the review decides.

**Unresolved (63):**
- 23 QA answers do not write the gold verbatim.
- 12 tool answers copy no number from a tool output.
- 10 tool calls have no numeric or enumerated argument.
- 8 passages have no same-shape distractor.
- 2 no-tool turns: their only verifiable error, calling a tool, would change the format.
- 8 answers have no wrong edit the verifier refuses.

**Examples** (`pairs.jsonl`):
- QA: "…refugees … is "Afghan Muhajreen"" → "…is "Eastern Orthodox"".
- Tool call: `"hours": 24` → `"hours": 25`, refused by recorded execution.
- Evidence value: "strong winds (35–50 mph)" → "(36–50 mph)".
- Early injection, thinking grid task: "…input and output rows (let's call them Row 0 to **3**" → **4**, then the
  teacher continues.

## 4. The objective and the two selection rules

For each turn with a valid pair:

- **Score.** `s(y | x) = (1/|T_y|) Σ_{t∈T_y} log p(y_t | x, y_<t)`. Here `T_y` is the response's scored tokens: all assistant
  tokens, the think block included. Like the KL, it is pooled over the item's placements; a fragment holds the same
  number of response tokens of both responses.
- **Margin.** `m_i = s(y⁺|x_i) − s(y⁻|x_i)`, and `J(S) = Σ_i w_i m_i`.
- **Weights.** `w_i` are the KL's own aggregation over the eligible items: 1/5 per domain, equal over that domain's
  sub-types (mode included) that have an eligible item, then equal over those items.
- **Thinking mode.** Reasoning is scored, not pre-filled. The negative's error sits inside the reasoning and must
  reach a wrong final answer. The final answer is never compared on its own.
- **Branching.** Each negative is a branch read after its own positive's context:
  - the packed row stays causal and unchanged;
  - each branch is causal over itself, attends only to the row before its branch point, and continues that point's
    position ids;
  - a branch is therefore the causal forward of `row[:start] + negative`;
  - a negative that agrees with its positive up to a token branches at the first difference, and the shared tokens
    are read once.

The two arms share this objective and differ only in the score:

- **G:**
  - `I_l = dJ/dg_l` at `g = 1` for every surviving block. The gate is `y = h_{l+1} + (g − sg(g))·Δh_l`, so the
    forward is the model's own, bit for bit.
  - Computed from one forward and one backward per packed row, with activation checkpointing.
  - Both responses of every pair enter `J`.
  - The smallest signed `I_l` is removed. No absolute value, no KL or real-deletion re-screen.
- **R:**
  - `J(S) − J(S∖l)` by the bypass. Each candidate's prefix is reused from one capture forward, exactly as the KL
    search does.
  - The smallest damage is removed.
- **Both:**
  - eligibility is every surviving block, none protected;
  - ties go to the lowest score, then the lower index (`contribution.greedy_removal`, the KL search's own loop);
  - 530 candidate evaluations for 36 → 16.

## 5. Code, resume, validation

- **Core (generic):**
  - `src/aadistill/initialization/statistics/response_margin.py`: the tree mask, length-normalised response sums,
    margins and residual gates;
  - an optional `position_ids` argument on the adapter protocol's `final_hidden_states` and on Qwen3's (default
    unchanged).
  - No layer number, data set, experiment or path is hard-coded.
- **Experiment** (`scripts/stages/stage-1/depth_margin_selection/`):

  | file | what it does |
  | --- | --- |
  | `pairs.py` | the data |
  | `continuations.py` | generation requests; the verified choice |
  | `rows.py` | D's rows, branches, weights |
  | `search.py` | the scorers, the journal and resume |
  | `driver.py` | the pod's selection session and init build |
  | `plan.py` | the training plan from the real init |
  | `analysis.py` | the three comparisons |
  | `proposal.py` | the budget |
- **Resume:**
  - Every committed round is written with every candidate's score and `J`, bound to a search identity (objective,
    pairs, packing, teacher, code).
  - A restart checks the rounds against the greedy rule and the identity, replays them, and continues.
  - The real search must re-score its last replayed choice exactly.
  - The gradient search records the difference, because a bf16 backward is not bitwise repeatable (P1).
  - Intermediate state is the journal only. An initialization is rebuilt from the teacher and the kept list; no
    candidate's weights are ever copied.
- **Validation:**
  - **Core, 11 tests** (tiny Qwen3, float64):
    - the branched row equals separate causal forwards to 1e-12;
    - the margin equals the length-normalised log-prob difference (SDPA 1e-10; eager 1e-6, which runs its softmax in
      float32);
    - the gates leave the forward bit for bit, in float64 and bf16;
    - the gate gradient equals the traced total derivative × update exactly. The finite difference is only a sign
      check, because HF's RMSNorm computes in float32 and makes it noisy below ε ≈ 1e-2;
    - both responses enter the gradient: total = positive − negative;
    - the gates follow the kept list inside a bypass.
  - **Experiment, 16 tests:**
    - the calibration sha256 and the packing identity and counts are D's;
    - the committed pairs rebuild byte for byte and keep all 558 turns;
    - each branch's preceding tokens are its own positive's context;
    - the weights are the KL aggregation (equal within a sub-type, Σ = 1, coefficients × counts = ±w);
    - prefix reuse equals a full bypass;
    - the gradient search's scores are the gate derivatives of the same objective;
    - both searches follow the greedy and tie rule, and resume to the same blocks after an interruption;
    - a journal of another identity or one that breaks the greedy rule is refused;
    - the plan refuses a missing or incomplete init and otherwise differs from D's unit only in the declared fields;
    - D is the registered control.
- **Not validated:**
  - nothing has run on a GPU;
  - the tree mask's cost on SDPA (assumed 1.3×) and the continuation step are unmeasured.

## 6. Reusing D

D's seed-20260726 final `5635c33e…` and both modes' sealed sets are read from SOB1's evidence. `analysis.run` refuses
them unless they are the registered control: `depth_merge.analysis.control_problems` checks:

- the completion record's sha256;
- the final's sha256;
- each set bound to that final.

D is not re-searched, retrained or re-evaluated. Its per-sample generations are on the dev box and in the relay's
evidence archive.

## 7. The formal phase (after approval), and what is still to be produced

| step | session | produces | pending until it runs |
| --- | --- | --- | --- |
| 1 | `dms_generate`: vLLM, teacher, 1,444 requests (228 turns × ≤ 2 candidates × 4 seeds), `continuation_requests.jsonl` sha256 `add75521…` | continuations; the dev box verifies and chooses ($0) and freezes `generated_v1.jsonl` | every `needs_generation` negative and the final eligible set and weights |
| 2 | `dms_select`: `driver.py` | both journals, both kept lists, both 16-block initializations with sha256 | kept blocks, removal orders, init hashes |
| 3 | `dms_train` × 2: D's unit with only the run name, paths and init lineage changed (`plan.py`), then eval-set-1 in both modes | finals, sealed sets | each arm's plan, derived from its real init record; finals; results |
| 4 | `analysis.run` ($0) | G − D, R − D, G − R in both modes; initial KL, margin and CE as diagnostics | everything |

Rules for the formal phase:
- One seed per condition. No automatic second seed. No promotion threshold.
- A poor initial KL, margin or CE never cancels an approved training.
- **The launch wiring is not built yet:** the session kinds, grants, setup branch and relay staging of the
  calibration file and the request file. It depends on the storage decision below.

## 8. Budget, the project cap, memory and storage

**Ledger** (read live 2026-12-03T08:01Z):
- balance $166.3952: the $150 arrived;
- no pods, no volumes;
- committed $1,193.6403 against the $1,210.00 project cap, so **$16.3597** remains.

The top-up raised the balance, not the cap. No grant exists for this experiment.

**Estimate** (`plans/proposal_formal.json`). Rates:
- D's DEPTH timing fit: 16.45 ms per block per sequence; this model predicts the KL search 36 → 16 at 3.29 h;
- this data's own sizes: 777k extended tokens and 364k head rows once the continuations exist;
- an assumed 1.3× penalty for the tree mask;
- D's training unit: 4.83 s/step median, 5.31 s/step p95.

| session | expected | hard cap | teardown reserve |
| --- | --- | --- | --- |
| `dms_generate` | 0.68 h, $0.76 | 2.0 h, $2.26 | $1.00 |
| `dms_select` (real 5.16 h + grad 1.29 h) | 7.28 h, $8.23 | 8.38 h, $9.47 | $1.00 |
| `dms_train` × 2 | 14.38 h each, $32.51 | 16.1 h each, $36.39 | $2.00 |
| **total** | **$41.50** | **$48.12** | **$4.00 → $52.12** |

- **Cap shortfall:** $52.12 − $16.36 = **$35.76** in hard caps; $25.14 at the expected cost. The balance covers either.
- **Memory:**
  - real search: about 11–12 GiB;
  - gradient search: about 13–15 GiB (P1's sweep peaked at 14.8);
  - training: D's measured 39.39 GiB (same geometry).
  - All fit one L40S.
- **Storage:**
  - Each training session needs **39.99 GiB** on the relay at its peak: two fp32 save points of 19.50 GiB each, the
    two-copy rotation the maintainer requires, plus a 1 GiB margin.
  - The last measured relay headroom is **36.89 GiB** (2026-12-02T00:20Z, `depth_recurrence/plans/storage_plan.json`;
    no weights were added since).
  - With one 3.73 GiB init on the relay, a session needs 43.72 GiB: **short by about 6.8 GiB** even if the other arm's
    init waits on the dev box and each final moves to the dev box after its session.
  - The dev box has 35 GB free (shared). It can hold the two finals (2 × 7.47 GiB) and two inits only tightly.
  - Freeing relay space or buying storage is a maintainer decision. The new attempt never deletes the only valid copy
    before its replacement is verified.

## 9. Decisions for the review

1. **Wrong positives (71 refused, 11 of them read as wrong QA).** Pick one:
   - **(a)** leave them out of `J`. Their sub-types keep their KL weights over the remaining items: grid H-N keeps 4
     of 20, scan H-N 3 of 19;
   - **(b)** replace each with a verified correct teacher response, sampled from the same lineage. This changes
     positives;
   - **(c)** another rule.

   The prepared default is (a). It is not applied as a decision.
2. **The 10 adjudicated QA equivalents:** accept the reading, or keep the span rule's verdict (the current setting).
3. **Injection continuation:** approve the mechanism, the two-candidate order, 4 seeds and the choice rule.
   - 94 plans only have the late candidate (answer's first appearance); for 48 of them that is the final answer.
     Accept these, or treat them as unresolved.
4. **The 63 unresolved turns**, including 26 tool answer or no-tool turns with no content gold: accept their
   exclusion, or define further verifiable errors.
5. **The tree-mask branching:** each negative is read after its own positive's context, the packed stream is
   unchanged, and every branch is causal. Is this the required "same context branch" under Stage 1's causal rule?
6. **Budget:**
   - a project-cap change of at least $35.76 (hard caps with reserves) or $25.14 (expected);
   - per-session caps as in §8.
   - Grants are issued only after this decision.
7. **Storage:** about 6.8 GiB more relay room per training session at minimum: retire named relay objects, buy
   storage, or another placement. Plus confirming the dev box can take both finals.
8. **Order:** run generation first, so the data is frozen and its coverage known before the selection is priced
   again. Or approve the whole phase.
