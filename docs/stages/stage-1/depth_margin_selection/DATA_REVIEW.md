# depth_margin_selection: data review (READY_FOR_DATA_REVIEW, 2026-12-04, round 7)

Stage 1, branch `research/reasoning-inheritance`, not merged. The maintainer's seventh-round brief changed the pairing
rule: a turn that cannot get a fully correct response may pair two responses that are both not correct, ordered by
task evidence (preferred / dispreferred).

This round spent **$0**: no paid resource, no new generation, and both generation kinds stay closed. No selection,
initialization, training or evaluation was started.

**Status:**
- All 558 turns now have an accepted pair under the **PROPOSED** contract v2.
- That is complete only under a proposed rule: the contract, the preference rule and the 32 preference pairs await
  your review. Nothing is frozen or approved.

## R7.1 The rule (dms_pref@v1, `scripts/stages/stage-1/depth_margin_selection/preference.py`)

- **Two notions, kept apart.** Each response keeps its **absolute verdict** (correct / wrong / unverifiable, from the
  verifiers and the recorded readings). Each turn carries a **pair block**: rule version, type, relation (strict /
  tie / incomparable), basis, aspect, evidence, and both responses' sources, sha256 and absolute verdicts.
- **The 526 earlier pairs** are `correct_vs_wrong`: their absolute verdicts are the evidence. Their tokens are
  byte-identical to round 6, and none was relabelled.
- **Preference pairs** are allowed only where no correct pair exists.
  - The preferred response is never relabelled correct, and the dispreferred is never correct.
  - A tie or an incomparable reading builds nothing.
  - Unverifiable tool positives pair only through a strict reading that keeps them unverifiable;
    `unverified_tool_positives` stays closed.
- **What decides an order:** task evidence only -- a fact the prompt or passage gives, a verifiable step, a tool
  record. Never style, length, a teacher probability, closeness of a wrong number to the reference, or "a decline
  beats an attempt". The readings were written before any layer is ranked, and are bound by sha256 in the candidate
  manifest.
- **The metric** is now the **response preference margin**: J(S) = Σ_i w_i [s(y_pref|x_i) − s(y_disp|x_i)]. It is
  reported by pair type and is no longer a correct-answer margin.
  - Unchanged: the score, its scored positions, the merging of repeated positions, the truncation and EOS rules,
    the weights and both algorithms (signed gradient; real margin).
  - Nothing added: no DPO loss, KL mixture or preference-strength weight.
  - Both arms read the same frozen pair file.
  - Reporting: the selection driver writes the margin by pair type (correct_vs_wrong, wrong_vs_wrong,
    unverifiable_vs_wrong, unverifiable_vs_unverifiable; the groups add up to J). It does this at the full set and
    at each search's kept set. The cost is three extra forward passes over the 79 packed sequences, inside the
    registered contingency. These numbers are reported, never searched.

## R7.2 The 32 remaining turns, one by one

**Natural outputs first.** For each turn, the original response and every sealed sample of the same teacher were
examined:
- 24 turns had 16 to 48 samples; squad_v2-001864 has its 16 round-1 samples.
- Seven tool turns have only their original.
- Natural pairs give **no evidence-based order**: the samples repeat the same wrong answer or the same kind of
  decline. Where they differ (different wrong grids or numbers), ranking them would mean closeness to the reference.
- One sample of tc1-2343 is accurate but omits requested days. That trades accuracy against completeness, so it is
  incomparable and not used.

**So every pair uses the edit route the brief allows:**
- The **preferred** response is the teacher's own: the original, or for hotpot-000113, -000348 and squad_v2-001864 a
  sealed sample of the same answer that also states a checkable fact.
- The **dispreferred** response is the same text with **one** task-given fact, verifiable step or tool value made
  false, and nothing else changed. It is an edited derived response, not a teacher generation.
- **The order holds on that one claim.** The rest is shared, including the shared wrong answer or decline.

**Overrides.** Four dispreferred QA texts keep the reference's words in a claim that is not their answer:
hotpot-000598 ("Product Red"), squad_v2-013250 ("sharing"), squad_v2-014027 ("pen-like") and squad_v2-014258
("1970s"). Each decides by a reading bound to the edited response's sha256.

| turn (item, mode, tool turn) | kind | preferred (absolute) | dispreferred edit (absolute) | the order holds on |
| --- | --- | --- | --- | --- |
| 3d5a94cd89623f43abce H-N | fluid non-thinking | original (wrong) | `0 0 0 5 3` → `0 0 0 5 4` (wrong) | its restatement of the test input |
| 48472a14fcf4838c8f9c H-N | fluid non-thinking | original (wrong) | `` `siwo` means **TURN** `` → `` `siwo` means **SWIM** `` (wrong) | its statement of the vocabulary |
| 7371b6a26bd4040082cb H-N | fluid non-thinking | original (wrong) | `mecgp → cegmp` → `mecgp → cegpm` (wrong) | its restatement of example 1 |
| 7b5b3b8cb7e72d10a26e H-N | fluid non-thinking | original (wrong) | `"kebi" means **WALK**` → `"kebi" means **LOOK**` (wrong) | its statement of the vocabulary |
| 7c3531eac13c87257c0d H-N | fluid non-thinking | original (wrong) | `in the third and fifth columns` → `in the second and fourth columns` (wrong) | its observation of example 1 |
| be6d5e288d201e6900b7 H-N | fluid non-thinking | original (wrong) | `` `rasi` means **JUMP** `` → `` `rasi` means **SWIM** `` (wrong) | its statement of the vocabulary |
| gsm8k-002195 H-N | math non-thinking | original (wrong) | `800` → `900` (wrong) | its computation 10 x 80 |
| hotpot-000113 H-N | qa non-thinking | sealed sample bed17603 (wrong) | `1706` → `1806` (wrong) | its account of the island's ownership |
| hotpot-000165 H-N | qa non-thinking | original (unverifiable) | `Deaflympics` → `Paralympics` (wrong) | the event it names |
| hotpot-000348 H-N | qa non-thinking | sealed sample df05fc2e (wrong) | `(1972)` → `(1992)` (wrong) | the date it gives |
| hotpot-000598 H-N | qa non-thinking | original (wrong) | `eight African countries` → `eighteen African countries` (wrong) | its restatement of the brand's scope |
| hotpot-001079 H-N | qa non-thinking | original (wrong) | `second film adaptation` → `fourth film adaptation` (wrong) | its description of The Jungle Book (1994) |
| hotpot-001117 H-N | qa non-thinking | original (unverifiable) | `mistress of Tony Soprano` → `mistress of Paulie Gualtieri` (unverifiable) | who the character is |
| squad_v2-000036 H-N | qa non-thinking | original (unverifiable) | `after leaving Destiny's Child` → `after leaving the Supremes` (unverifiable) | which group it says she left |
| squad_v2-001382 H-N | qa non-thinking | original (wrong) | `piano technique` → `violin technique` (wrong) | the instrument it names |
| squad_v2-001864 H-N | qa non-thinking | sealed sample 70d1effd (unverifiable) | `BMW` → `Ford` (unverifiable) | which company it says released the interface |
| squad_v2-009219 H-N | qa non-thinking | original (wrong) | `which was a European war` → `which was an Asian war` (wrong) | where it places the war |
| squad_v2-009978 H-N | qa non-thinking | original (unverifiable) | `using light fixtures` → `using candles` (unverifiable) | what it says the context uses |
| squad_v2-013250 H-N | qa non-thinking | original (unverifiable) | `"gift economy."` → `"market economy."` (unverifiable) | how it says the societies are described |
| squad_v2-014027 H-N | qa non-thinking | original (unverifiable) | `on smoked glass` → `on paper tape` (unverifiable) | what it says the machine draws on |
| squad_v2-014258 H-N | qa non-thinking | original (wrong) | `all but a handful of pubs had closed` → `only a handful of pubs had closed` (wrong) | its restatement of the passage |
| squad_v2-015367 H-N | qa non-thinking | original (unverifiable) | `190 per month` → `290 per month` (unverifiable) | the gold+ price it cites |
| tc1-0a921a1ce33e99f1e839 H-N t2 | tool non-thinking | original (unverifiable) | `short-lived or temporary` → `long-lived or permanent` (wrong) | its gloss of the looked-up definition |
| tc1-0a921a1ce33e99f1e839 H-T t2 | tool thinking | original (unverifiable) | `**short-lived, fleeting, or lasting for a ver…` → `**long-lived, enduring, or lasting for a very…` (wrong) | its definition row in the table |
| tc1-2343b0838df4acd722ad H-N t1 | tool non-thinking | original (wrong) | `**Precipitation:** 88% chance` → `**Precipitation:** 8% chance` (wrong) | tonight's precipitation |
| tc1-31682db8e787f856b3a4 H-T t2 | tool thinking | original (unverifiable) | `single-file Python application` → `single-file PHP application` (wrong) | the language it names |
| tc1-31682db8e787f856b3a4 H-T t3 | tool thinking | original (wrong) | `single-file Python server` → `single-file PHP server` (wrong) | the language it names |
| tc1-36c2dc6681a4acaf6061 H-N t1 | tool non-thinking | original (unverifiable) | `Thursday, August 28` → `Wednesday, August 28` (wrong) | the day it gives for August 28 |
| tc1-47fefe8196e3520ebac1 H-N t1 | tool non-thinking | original (wrong) | `High of 115` → `High of 105` (wrong) | today's high |
| tc1-9c2537140d3b64929830 H-N t2 | tool non-thinking | original (unverifiable) | `by automating the coordination` → `by manually performing the coordination` (wrong) | how it says orchestration manages components |
| tc1-9e75ada3b33450db781d H-T t1 | tool thinking | original (unverifiable) | `As a Basic member` → `As a Premium member` (wrong) | the member's tier |
| tc1-e6f128e92f7625442c91 H-N t1 | tool non-thinking | original (wrong) | `**74` → `**84` (wrong) | the temperature it reports |

The full evidence of each turn (the quoted prompt, passage or record) is in `generated_v7/preference_readings.json`.

**Pair types of the 32:**

| pair type | turns |
| --- | ---: |
| wrong_vs_wrong | 18 |
| unverifiable_vs_wrong | 7 |
| unverifiable_vs_unverifiable | 7 |

No turn was left as a tie or incomparable.

## R7.3 Coverage under the proposed contract v2

| | pairs | turns | frozen weight |
| --- | ---: | ---: | ---: |
| correct_vs_wrong | 526 | 94.27% | 0.9693 |
| preference pairs | 32 | 5.73% | 0.0307 |
| **total** | **558** | **100%** | **1.0000** |

| domain | mode | correct_vs_wrong | wrong_vs_wrong | unverifiable_vs_wrong | unverifiable_vs_unverifiable |
| --- | --- | ---: | ---: | ---: | ---: |
| abstract / analogical | non-thinking | 18 | 2 | 0 | 0 |
| abstract / analogical | thinking | 6 | 0 | 0 | 0 |
| compositional generalization | non-thinking | 40 | 3 | 0 | 0 |
| compositional generalization | thinking | 10 | 0 | 0 | 0 |
| inductive rule discovery | non-thinking | 22 | 1 | 0 | 0 |
| inductive rule discovery | thinking | 9 | 0 | 0 | 0 |
| task-contained deduction | non-thinking | 46 | 0 | 0 | 0 |
| task-contained deduction | thinking | 11 | 0 | 0 | 0 |
| supporting (math, code, QA, tool) | non-thinking | 318 | 11 | 4 | 7 |
| supporting (math, code, QA, tool) | thinking | 46 | 1 | 3 | 0 |

The 18 wrong_vs_wrong pairs break down as 6 fluid reasoning (2 abstract / analogical, 3 compositional generalization,
1 inductive rule discovery), gsm8k-002195, 7 QA and 4 tool. The 7 unverifiable_vs_wrong pairs are 6 tool turns and
hotpot-000165; the 7 unverifiable_vs_unverifiable pairs are QA declines. GSM8K and OpenMath now all pair: GSM8K 21 correct + 1
preference; OpenMath 14 correct.

## R7.4 Identity: unchanged

| | check |
| --- | --- |
| calibration file | `c335032d…`: 532 examples, 558 turns; the original responses (start, length, sha256) |
| packing | `f134fa8c…`; 79 sequences, 636 segments, 78 fragments, 644,493 non-padding tokens, 231,217 scored positions, 20,014 repeated |
| weights | `6850895a…`, full-set and unrenormalised; no turn dropped or zero-weighted |
| teacher lineage | no new generation; every preferred response is the same teacher's (original or sealed sample) |
| Stage 3 | the training design differs from round 6 only in its pointer to the design's sha256: training data, recipe, seed and steps are unchanged; the pairs enter no Stage-3 data |
| KL control | unchanged |

The selection layout from the actual pairs is 569 branches and 62,248 branch tokens (longest 8,192; worst row 3,294
branch tokens). The proposal's estimate and the materialization now agree. The estimate had been replacing the
three preferred samples with placeholder tokens of the original's length; that is fixed.

## R7.5 Contract, candidate and code

- **Contract.** `data_contract_v2.json` (PROPOSED; v1 kept as written) accepts:
  - `correct_vs_wrong` pairs;
  - strict `dms_pref@v1` pairs of the types wrong_vs_wrong, wrong_vs_unverifiable, unverifiable_vs_wrong and
    unverifiable_vs_unverifiable, each with evidence;
  - the mechanism `preference_edit` and the contrast `added_error`.

  `contract.preference_ok`, `positive_ready` and `negative_ready` check the preference relation, not "preferred is
  correct". The formal search identity binds this contract's sha256 and the frozen set (`driver.identity_terms`), so
  no earlier identity carries over.
- **Candidate.** `generated_v7/candidate/pairs.jsonl`, sha256 `9ce465c89c355fa180cfd2b33ebffce90003ba6d29ce0a5d9d92a76b0ca61794`.
  It is not frozen: freezing writes it into `data_contract_v2.json` after your approval. Its manifest binds the
  preference readings by sha256; `changes.json` lists the 32 changed turns.
- **Code** (experiment layer only; nothing added to `src/aadistill`):
  - `preference.py` (new);
  - `assemble.py`: step 4, the pair block;
  - `contract.py` v2;
  - `freeze.py`: pair-type coverage;
  - `proposal.py`: `--write-future`, and the layout estimate reads an existing preferred sample as it is;
  - `pairs.py`: the override hash;
  - `search.py` / `driver.py`: the margin by pair type (`MarginScorer.objective_by`; the selection report's
    `response_preference_margin.json`, at the full set and at each search's kept set).
- **Override hash fix.** An `auto_override` now requires `result_response_sha256`, and it must match; missing or
  mismatched is refused. The committed records already carried matching hashes, so nothing was regenerated.
- **Validation** (one consolidated pass, CPU, after all changes): experiment 56 passed, including the new tests:
  - preference readiness under contract v2;
  - building from the read responses only;
  - the 32 real pairs as single edits;
  - the override hash, missing or mismatched;
  - the driver's pair-type groups;
  - the margin by pair type against plain forwards.

  Neighbouring suites: depth merge 43, depth recurrence 59, depth reasoning importance 26, architecture 300, docs
  177, core initialization 1,428. The by-pair-type margin's GPU path is the same row scoring the search uses; it has
  not run on a GPU.

## R7.6 Budget and storage, from the actual pair layout (estimates)

| session | expected | per-attempt hard cap | all attempts (ceiling) | closeout reserve |
| --- | ---: | ---: | ---: | ---: |
| `dms_select` (both searches 36 → 16, both inits) | $6.56 | $12.67 | $19.00 | $1.00 |
| `dms_train` × 2 (one arm each) | $33.42 | $66.10 | $89.23 | $1.00 |
| **future totals** | $39.98 | $78.77 | $108.23 | $2.00 |

- The proposals are `plans/proposal_dms_select.json`, `proposal_dms_train.json` and the summary
  `proposal_after_generation.json`. The granted and closed generation proposals are untouched.
- **Search time and memory:** real search 3.92 h, gradient 0.98 h; memory 14.5 / 13.9 GiB. Training is D's measured
  39.39 GiB peak.
- **Evaluation** runs inside each training session (eval-set-1 in both modes), as registered.
- **Funds:** project remaining $15.3183, balance $165.36. The future sessions need +$65.45 (hard caps and reserves)
  or +$94.91 (ceilings and reserves) of project cap.
- **Storage:** unchanged (the pairs change compute, not bytes). A training session needs 39.99 GiB against 36.20 GiB
  of relay headroom (last read 2026-12-03 12:22Z). Option A (relocate, 1.13 GiB margin) or C (buy ≥ 14 GiB,
  2.38 GiB margin).

## R7.7 Decisions owed

1. Contract v2 and the preference rule dms_pref@v1: the pair types, and the 32 readings (R7.2), including the four
   bound overrides.
2. Freezing the candidate as the formal pair set (only after 1).
3. The selection grant ($12.67 per attempt, $19.00 all attempts, $1.00 reserve).
4. The project cap (+$65.45 / +$94.91 for selection and training).
5. Storage (option A or C) before the first training.
6. Further sampling is **not needed**: every turn is covered without it. If wanted, the one candidate is
   tc1-31682 H-T t3, which was never resampled (a new request, new sample indices). It would be priced from the real
   session plan before any grant; round 6's whole session (784 requests) cost $0.3207, mostly the session's fixed
   overhead. squad_v2-001864 needs none: it has its 16 round-1 samples (all declines), and its request ids and
   sample indices are never to be repeated.

---

# Round 6 report (history; superseded by round 7 where they differ)

Stage 1, branch `research/reasoning-inheritance`, not merged. The maintainer's sixth-round review of `9a911a62`
granted `dms_resample` for the registered A+B list. Its terms: $1.56 per attempt, $2.34 over all attempts, and a
$1.00 closeout reserve. The review also asked for the open QA and tool turns to be finished.

**Two states, reported apart:**

| state | result |
| --- | --- |
| generation | **complete** -- all 784 requests sealed in one attempt; the kind is closed |
| data | **incomplete** -- 526 / 558 turns ready (94.27%), covering 0.9693 of the frozen weight (round 5: 515 / 0.9556) |

- The candidate `generated_v6/candidate` is PENDING DATA REVIEW. The contract stays PROPOSED.
- No selection, initialization, training or evaluation was started.
- "A" and "B" below are only the resample tiers. Both selection arms (gradient and real margin) will use the one
  reviewed data set.

## R6.1 The resampling session

| | |
| --- | --- |
| run | `dms_resample_20261203_154315`, one L40S at $1.09/h, 120 GB container disk, no network volume |
| requests | 784 / 784 sealed in one attempt (none resumed or repeated); 346,297 generated tokens; worker 421.6 s |
| time and cost | pod 17.4 min; **$0.3207** all-in (GPU $0.3159 + disk $0.0048) against the $1.56 cap |
| clean-up | pod deleted, the provider confirms it gone; the account holds no pod or volume |
| grant | `kinds.dms_resample.closed`; the unused $2.0193 of the ceiling and the $1.00 reserve are void, and dms_generate is still closed |
| ledger (16:07Z) | committed $1,194.6817 (the session's $0.3207 included); project remaining $15.3183; balance $165.3638 (moved −$0.3169) |
| **unposted** | the provider's billing rows for this pod were not yet posted (billed $1,194.3188 unchanged); the tail is this session's $0.3207 |
| evidence | 4 sealed shards with their markers, copied to `generated_v6/round3/shards`; the run's records are under `logs/.../runs/dms_resample_20261203_154315` |

## R6.2 What A and B produced

| tier | turns | requests | turns with a verified positive | complete pairs |
| --- | ---: | ---: | ---: | ---: |
| A (never resampled; samples 0-15) | 13 | 208 | 3: squad_v2-000613, tc1-0dee H-T t1, tc1-8f8d t1 | 3 |
| B (16 earlier failures; samples 16-47) | 18 | 576 | 4: fluid reasoning 3068cd23, 3476c6d3, b676e32f; squad_v2-000828 | 4 |

- **How positives were chosen.** Each turn took its first correct sample in sample order.
  - Fluid reasoning and math are decided by their own verifiers.
  - QA and tool derived positives are accepted **only by a reading bound to item, request and response**: whole words
    are not answering, and no gold decides a tool answer.
  - 110 round-3 responses were read, plus 18 round-1 ones (R6.3).
- **Negatives.**
  - Five new pairs pair with their original, already shown wrong.
  - squad_v2-000613's original is a decline, so its negative is built on the derived positive ("60 million" → "61
    million"); the automatic verifier reads it as wrong.

## R6.3 Repairs and corrections at $0

- **Round-3 consumers.**
  - `assemble.py` reads round 3's sealed shards with its own manifest (`pairs_v5/requests_manifest.json`) and merges
    them with round 1 in sample order. `freeze.py apply --manifest` covers the per-round path.
  - Derived readings are checked against both rounds' requests and outputs. A reading whose output is not sealed is
    skipped; one whose output differs is refused.
  - A real-entry test runs synthetic sealed shards through `assemble.main`. A read positive pairs with its original
    shown wrong, a wrong or unsealed request changes nothing, and identity and weights are kept.
- **A previously accepted pair withdrawn.** Reading the three QA derived positives rounds 1-5 had accepted on whole
  words found that squad_v2-001864's was a decline ("Therefore, I cannot answer..."), and so are all 16 of its
  samples. The turn left the ready set (515 → 514) before round 3 was applied. The other two were read as correct:
  hotpot-000113 H-T and squad_v2-009090 H-T.
- **Identity, rechecked on v6:**
  - calibration file `c335032d…`;
  - packing `f134fa8c…`, with all six counts equal (79 / 636 / 78 / 644,493 / 231,217 / 20,014);
  - weights `6850895a…`, unrenormalised;
  - all 558 original responses.

  Derived responses are for this Stage-1 selection only.

## R6.4 The two QA turns and the ten tool positives

**QA.** Both in-project prompts are the SQuAD source items' (`squad_v2-017072`, `-017075`); the passages were read
directly.

| turn | negative | proof | automatic verifier |
| --- | --- | --- | --- |
| squad_v2-017072 | "Latin" → "Arabic": the answer now says Spanish *lodo* and *asar* "are of Arabic origin" | the passage says they are "of Latin origin" | wrong |
| squad_v2-017075 | "Arabic loanwords are found only in Spanish, not in Catalan … the answer is that there are none" | the passage says Catalan *alfàbia* and *rajola* are "of Arabic origin" | unverifiable (never correct) |

- For squad_v2-017072, Germanic origin was excluded as a second legal answer.
- squad_v2-017075's negation keeps the reference words. Its reading decides the complete proposition and is bound
  to that edited response's sha256; a test refuses any other text.

**Tools.** The task's system prompt does not limit answers to tool results.
- **Correct, 3 (pairs built):**
  - tc1-0f4e H-T t1: asking for coordinates is a legal step under the policy (a >15 ft clearance rule, and the
    verification tool needs coordinates). Its negative falsely approves the 10 ft planting.
  - tc1-36c2 t0 and tc1-e6f1 t0: the task's required hourly tool, called at its 48-hour maximum. Their negatives query
    San Diego and Portland instead.
- **Wrong, 1:** tc1-31682 H-T t3. It says copyparty "does not support file uploads by default" and has no built-in
  authentication. The recorded tool result says "accelerated resumable uploads"; the README says running without
  arguments gives "everyone read/write access" and "`-a usr:pwd` adds account".
- **Still unverifiable, 6, with their gaps:**
  - tc1-0a92 H-N t2: a usage-frequency claim with no traceable evidence.
  - tc1-0a92 H-T t2: quotes attributed to vendor documentation that the record lacks.
  - tc1-31682 H-T t2: the README's verbatim text gives no default port.
  - tc1-9c25 t2: categorisations no single check decides.
  - tc1-9e75 H-T t1: no lounge policy exists.
  - tc1-36c2 t1: Saturday is outside the record.

`unverified_tool_positives` stays closed.

## R6.5 Not ready: 32 turns, each counted once

| class | turns | weight | turns |
| --- | ---: | ---: | --- |
| no correct sample in round 3 | 24 | 0.0257 | fluid reasoning 3d5a94cd, 48472a14, 7371b6a2, 7b5b3b8c, 7c3531ea, be6d5e28 (48 samples each); gsm8k-002195 (48); QA hotpot-000113, -000165, -000348, -001117, squad_v2-000036, -001382, -009219 (48 each: consistent wrong answers or declines), hotpot-000598, -001079, squad_v2-009978, -013250, -014027, -014258, -015367 (16 each: the same wrong answer or a decline); tool tc1-2343 t1, tc1-47fe t1, tc1-e6f1 t1 (16 each: day mislabels, or incomplete) |
| need a derived positive, not in round 3's request list | 2 | 0.0010 | squad_v2-001864 (16 round-1 samples, all declines; **round-7 correction:** it was sampled in round 1, only not in round 3's resample list, so it is not "never generated" and its round-1 requests and sample indices are not repeated); tc1-31682 H-T t3 (wrong this round, never resampled) |
| tool positive unverifiable | 6 | 0.0040 | R6.4 |

For the 26 derived-positive turns, only new sampling could add a positive, and this grant's list is spent. More
samples look unlikely to help for most of them:
- The 24 above failed every attempt, mostly with the same wrong answer or a decline.
- The two never-sampled turns would need a new grant: 16 samples each, about $0.20–0.30 at this session's measured
  rates. This is a figure to review, not a request.

## R6.6 Coverage

| group | mode | turns | ready (v5 → v6) | weight | ready weight |
| --- | --- | ---: | ---: | ---: | ---: |
| abstract / analogical | non-thinking | 20 | 17 → 18 | 0.1000 | 0.0900 |
| abstract / analogical | thinking | 6 | 6 → 6 | 0.1000 | 0.1000 |
| compositional generalization | non-thinking | 43 | 38 → 40 | 0.1000 | 0.0921 |
| compositional generalization | thinking | 10 | 10 → 10 | 0.1000 | 0.1000 |
| inductive rule discovery | non-thinking | 23 | 22 → 22 | 0.1000 | 0.0962 |
| inductive rule discovery | thinking | 9 | 9 → 9 | 0.1000 | 0.1000 |
| task-contained deduction | non-thinking | 46 | 46 → 46 | 0.1000 | 0.1000 |
| task-contained deduction | thinking | 11 | 11 → 11 | 0.1000 | 0.1000 |
| supporting: GSM8K | non-thinking | 17 | 16 → 16 | 0.0167 | 0.0157 |
| supporting: GSM8K | thinking | 5 | 5 → 5 | 0.0167 | 0.0167 |
| supporting: OpenMath | non-thinking | 11 | 11 → 11 | 0.0167 | 0.0167 |
| supporting: OpenMath | thinking | 3 | 3 → 3 | 0.0167 | 0.0167 |
| supporting: code | non-thinking | 7 | 7 → 7 | 0.0167 | 0.0167 |
| supporting: code | thinking | 3 | 3 → 3 | 0.0167 | 0.0167 |
| supporting: HotpotQA | non-thinking | 109 | 103 → 103 | 0.0167 | 0.0157 |
| supporting: HotpotQA | thinking | 6 | 6 → 6 | 0.0167 | 0.0167 |
| supporting: SQuAD v2 | non-thinking | 155 | 143 → 146 | 0.0167 | 0.0157 |
| supporting: SQuAD v2 | thinking | 15 | 15 → 15 | 0.0167 | 0.0167 |
| supporting: tool calling | non-thinking | 41 | 32 → 35 | 0.0167 | 0.0142 |
| supporting: tool calling | thinking | 18 | 12 → 14 | 0.0167 | 0.0130 |
| **total** | | **558** | **515 → 526** | **1.0000** | **0.9693** |

547 negatives are built and 526 pairs are usable. The 21 apart are 19 originals shown wrong with no positive and 2
`evidence_value` negatives on unverifiable tool positives.

## R6.7 Validation

- **Experiment suite:** 51 tests. New this round:
  - the round-3 real-entry import;
  - the override binding;
  - the closed grant refusing both kinds;
  - readings bound across rounds.
- **Rebuilds:** pairs_v6 rebuilds byte for byte; the candidate reassembles identically.
- **Core suites:** DMR1 mechanism, depth recurrence, response margin (167 with the experiment suite), architecture and docs pass. The 2 migration-test failures (`data/eval_behavior_v0`) also fail at HEAD.

## R6.8 Decisions owed

1. Any further sampling for the 26 derived-positive turns: a new request (R6.5).
2. The 6 unverifiable tool positives.
3. The v6 readings.
4. Then the contract (frozen only when all 558 are ready, or after a decision on the rest), the project cap
   (+$65.47 hard caps and reserves / +$94.95 ceilings and reserves for selection and training, estimates) and
   storage.

---

# Round 5 report (history; superseded by round 6 where they differ)

Stage 1, branch `research/reasoning-inheritance`, not merged. The maintainer's fifth-round review of `2b8c3717`
asked for four verdict repairs, per-item construction and verification of the open negatives, and resample
preparation, all at $0.

This round spent **$0**: no pod, no volume, no relay write. The closed `dms_generate` grant was not reopened. Nothing
was regenerated: all 2,532 sealed outputs were re-read.

**The data is still INCOMPLETE:**

| | round 4 | round 5 |
| --- | ---: | ---: |
| complete pairs (turns) | 333 / 558 (59.68%) | **515 / 558 (92.29%)** |
| frozen weight covered | 0.9125 | **0.9556** |

- 184 turns became ready.
- 2 turns stopped being ready: squad_v2-000613 and squad_v2-015367, whose originals turned out to be declines (R5.2).
- The candidate `generated_v5/candidate` is PENDING DATA REVIEW. It is not frozen, the contract stays PROPOSED, and
  the verdict rules are not approved by this report.
- The round-3 resamples are frozen and proposed as their own kind `dms_resample`. **No grant exists.** This round
  stops at the data review and the resample authorization.
- No selection, initialization, optimizer step or evaluation was started.

## R5.1 The four repairs: what each changed

| repair | the defect | what it changed in the data |
| --- | --- | --- |
| **Choice reading** (`verdicts.chosen_option`) | "The answer is not X", a narrative naming X first, and a negated comparison were each read as choosing an option | The rule now reads only an unambiguous conclusion (one option, no negation) or a one-sentence answer; anything else is unverifiable unless read. All 9 choice originals were read and bound to item and sha256: 8 correct, hotpot-001079 wrong. **No original label changed.** The 4 option exchanges the rule no longer reads (hotpot-000005, -000366, -000424, -001109) were re-read and rebuilt byte for byte. |
| **OpenMath last line** (`final_line_number`, dms_math_extract@v2) | "sqrt(39)", "39%" and "not 39" all read as 39 | Only one complete number is accepted: no negation, operation, percent or magnitude word. Both originals were re-read whole ("Total cost of Gabrielle's purchases is $39.", "Final Answer: 495 ways."). **They stay correct.** |
| **Tool evidence** | tc1-36c2 t1 was "wrong" only because the 48-hour record ends before Saturday | **wrong → unverifiable**: the record does not cover the Saturday claim. Its original-wrong negative is gone and it leaves tier A. The other 5 wrong readings were re-read, each now quoting its contradiction (R5.6). |
| **Derived readings keyed by (item, response)** (`assemble.Readings`) | keyed by response sha256 only, with no check against the request | Keyed by (item_id, sha256). At load, each of the 128 records is checked: its request belongs to its item and its sealed output has its sha256. **Effect on the data: none.** No reading had been applied across items, and all 128 pass the new checks. This was an implementation defect. |

**A fifth finding while reading.** Reading every open turn found 7 QA originals the whole-word rule had called
correct although their conclusion is another answer or a decline. They are now decided by readings of the exact
response, and a reading of the exact response now decides before any automatic rule:

| turn | v4 → v5 | the answer |
| --- | --- | --- |
| hotpot-000598 H-N | correct → wrong | "Therefore, the answer is Head" (the partner company; the owner asked for is (RED)) |
| squad_v2-014258 H-N | correct → wrong | "...in the 1980s" (reference 1970s) |
| squad_v2-009978, -013250, -014027, -000613, -015367 H-N | correct → unverifiable | each ends "I cannot answer / provide..." |

A scan of every other whole-word "correct" QA original for declines and other conclusions flagged 8. On reading, 6
stand; the 2 declines above came from this scan.

`generated_v5/candidate/changes.json` lists every changed turn (192) and every reclassified output, with the reason.

## R5.2 Coverage, previously accepted pairs included

**Identity, rechecked on the v5 candidate:**
- calibration file `c335032d…` (532 examples, 558 turns);
- packing `f134fa8c…`, with all six counts equal: 79 sequences, 636 segments, 78 fragments, 644,493 non-padding
  tokens, 231,217 scored positions, 20,014 repeated;
- weights `6850895a…`, unrenormalised;
- all 558 original responses: start, length and sha256.

Derived responses are used for this Stage-1 selection only.

| group | mode | turns | ready (v4 → v5) | weight | ready weight |
| --- | --- | ---: | ---: | ---: | ---: |
| abstract / analogical | non-thinking | 20 | 17 → 17 | 0.1000 | 0.0850 |
| abstract / analogical | thinking | 6 | 6 → 6 | 0.1000 | 0.1000 |
| compositional generalization | non-thinking | 43 | 38 → 38 | 0.1000 | 0.0868 |
| compositional generalization | thinking | 10 | 10 → 10 | 0.1000 | 0.1000 |
| inductive rule discovery | non-thinking | 23 | 22 → 22 | 0.1000 | 0.0962 |
| inductive rule discovery | thinking | 9 | 9 → 9 | 0.1000 | 0.1000 |
| task-contained deduction | non-thinking | 46 | 46 → 46 | 0.1000 | 0.1000 |
| task-contained deduction | thinking | 11 | 11 → 11 | 0.1000 | 0.1000 |
| supporting: GSM8K | non-thinking | 17 | 16 → 16 | 0.0167 | 0.0157 |
| supporting: GSM8K | thinking | 5 | 5 → 5 | 0.0167 | 0.0167 |
| supporting: OpenMath | non-thinking | 11 | 11 → 11 | 0.0167 | 0.0167 |
| supporting: OpenMath | thinking | 3 | 3 → 3 | 0.0167 | 0.0167 |
| supporting: code | non-thinking | 7 | 7 → 7 | 0.0167 | 0.0167 |
| supporting: code | thinking | 3 | 3 → 3 | 0.0167 | 0.0167 |
| supporting: HotpotQA | non-thinking | 109 | 36 → 103 | 0.0167 | 0.0157 |
| supporting: HotpotQA | thinking | 6 | 3 → 6 | 0.0167 | 0.0167 |
| supporting: SQuAD v2 | non-thinking | 155 | 51 → 143 | 0.0167 | 0.0154 |
| supporting: SQuAD v2 | thinking | 15 | 8 → 15 | 0.0167 | 0.0167 |
| supporting: tool calling | non-thinking | 41 | 22 → 32 | 0.0167 | 0.0130 |
| supporting: tool calling | thinking | 18 | 9 → 12 | 0.0167 | 0.0111 |
| **total** | | **558** | **333 → 515** | **1.0000** | **0.9556** |

**Previously accepted pairs:**
- 331 of round 4's 333 stay accepted, with the same positive and negative tokens.
- 2 drop (squad_v2-000613, -015367): their originals are declines and now need a derived positive.

**Built negatives versus usable pairs.** 540 negatives are built and 515 pairs are usable. The 25 apart are 23
originals shown wrong with no correct positive yet, and 2 `evidence_value` negatives on unverifiable tool positives.

| mechanism | built | in a usable pair |
| --- | ---: | ---: |
| answer_span | 245 | 245 |
| injection_continuation | 113 | 113 |
| terminal_edit | 80 | 80 |
| original_wrong | 64 | 41 |
| evidence_value | 14 | 12 |
| request_value | 11 | 11 |
| tool_argument | 11 | 11 |
| forced_call | 2 | 2 |

## R5.3 Per-item construction and verification (188 readings)

`pairs_v5/negative_readings.json` holds 175 QA and 13 tool readings. Each binds the item and the source response's
sha256, and records:
- the edit (`from` → `to`, every whole occurrence, or an option exchange);
- its semantic type;
- the evidence: the passage, request or record quoted;
- the alternatives excluded (aliases, equivalents, super- and sub-types, and other values the passage could support).

The build applies each edit and refuses the record if the automatic verifier reads the edited response as correct;
a plain QA edit must read wrong. All 188 built. Examples:
- **QA, outside the passage:** Badr Hari → Peter Aerts; AutoZone's Memphis → Nashville; World War II → World War I;
  Saturday Night Live → SCTV.
- **QA, from the passage's own contrasts:**
  - "Rhapsody in Blue" (1924) → "An American in Paris" (1928);
  - Lower → Upper Devonian slates;
  - sports bar → dance bar.
- **QA, exclusions recorded:**
  - Fu Manchu → The Smashing Pumpkins (Chicago), excluding Racer X (Los Angeles, also a cover);
  - Dennis Publishing → Condé Nast, excluding Bizarre's earlier publishers.
- **Tool calls:** the requested word or city replaced by one the request neither names nor asks about. "ephemeral" →
  "eternal" ("temporary", named in the request, is excluded); Austin → Dallas coordinates.
- **Tool answers:** the returned record contradicted, e.g. "a short period" → "a long period", "has been initiated" →
  "has not been initiated".

Every QA turn and every tool turn whose positive is verified now has a negative, except 2 QA turns.

## R5.4 Not ready: 43 turns, each counted once

| class | turns | weight | turns, and why |
| --- | ---: | ---: | --- |
| needs a derived positive (sampling can fill) | 31 | 0.0375 | tier A (13): hotpot-000598, -001079; squad_v2-000613, -009978, -013250, -014027, -014258, -015367; tool answers tc1-0dee H-T t1, tc1-2343 t1, tc1-47fe t1, tc1-8f8d t1, tc1-e6f1 t1 -- never resampled. tier B (18): 9 fluid reasoning non-thinking turns, gsm8k-002195, hotpot-000113, -000165, -000348, -001117, squad_v2-000036, -000828, -001382, -009219 -- 16 resamples each read, none correct |
| tool positive unverifiable (the maintainer's decision) | 10 | 0.0067 | tc1-0a92 H-N/H-T t2, tc1-31682 H-T t2/t3, tc1-9c25 t2 (content beyond any tool result); tc1-9e75 H-T t1 (a lounge tier rule no policy states); tc1-0f4e H-T t1 (asks for coordinates; no gold decides the step); tc1-36c2 t0, tc1-e6f1 t0 (the hourly tool at its 48-hour limit); tc1-36c2 t1 (Saturday not covered) |
| no provable negative | 2 | 0.0002 | squad_v2-017072 ("the origin of some Spanish words": Latin, Arabic, Germanic and Nahuatl are all real); squad_v2-017075 (loanwords in both languages): open questions, no value is provably wrong |

Only the first class needs new generation. The second needs a decision; the third has no proof to construct.

## R5.5 The round-3 resample request (frozen; NOT granted)

**Requests.** `pairs_v5/requests_manifest.json` (round 3; request file sha256 `a3382d58…`, gitignored like rounds
1-2) holds 784 `positive_resample` requests.

| tier | turns | requests | sample indices |
| --- | ---: | ---: | --- |
| A | 13 | 208 | 0-15 |
| B | 18 | 576 | 16-47 |

- They were recomputed after the repairs and the re-read. Resolved turns are not regenerated, and 688 was never a
  target.
- Each sample keeps the same teacher, its own prompt ids, mode, `nucleus_v1` decoder and original allowance. No
  reference enters a prompt.
- **Sample index vs seed:** the index (0-47) is the record's position in the tier; the seed is derived from (kind,
  item, candidate, index) by `generation.seed_of`. No new request shares a request id, an (item, index) or an
  (item, seed) with rounds 1-2's 2,532 requests; this is checked when the file is built and in a test.

**Executable budget (estimates, `plans/proposal_dms_resample.json`):**

| | figure | how it is obtained |
| --- | ---: | --- |
| generated tokens expected | 325,208 | tier B at its turns' measured round-1 lengths, tier A at the originals' |
| driver minutes | 9.0 expected / 27.9 bound | measured rate: 1,110 tokens/s after a 125 s load; bound = 2 × expected + 10 |
| **expected cost** | **$0.31** | driver + 8.0 min of measured session overhead (rounds 1-2) |
| **per-attempt hard cap** | **$1.56** | the launcher's plan for this kind: setup 25 + transfer 5 + driver 27.9, × 1.05, + closeout 10.5 + recovery 10 = hard deadline 81.3 min; all-in $1.5497 at $1.11/h with 120 GB disk |
| **all attempts together** | **$2.34** | 1.5 × the per-attempt cap; a later attempt resumes from sealed shards |
| **closeout reserve** | **$1.00** | outside the ceiling, never issued |
| total to approve | $3.34 | |

- **The launcher's fixed terms are kept.** The same setup script has taken 5 or 150 minutes depending on whether the
  host is warm; a shorter allowance would let a slow host kill an attempt. The cap is the watchdog's own deadline at
  the highest admitted price, not a separate formula.
- **One set of execution conditions.** The proposal, the launcher's budget read (`launch.py budget --kind
  dms_resample`: expected $0.31, cap $1.56, envelope $2.34, reserve $1.00, fundable, no problems) and the launch
  precheck (`proposal.launcher_check`: all-in $1.5497 ≤ $1.56) use the same figures; a test enforces this.
- **Live funds (15:08Z):** committed $1,194.361, project remaining $15.639, balance $165.68, no pods or volumes.
  $3.34 fits; no cap raise is needed for it.
- **The kind.** `dms_resample` is a new kind on the same mechanism. `gen_driver` reads its own manifest through the
  new `CustomKind.driver_args`; dms_generate is untouched and stays closed. With no grant, `issue` and `launch`
  refuse it.
- **Future sessions together** (estimate, `proposal_after_generation.json`): resample + selection + training × 2 need
  +$67.67 (hard caps and reserves) or +$97.91 (ceilings and reserves) of project cap. Not requested here.

## R5.6 Validation and resources

- **Experiment suite:** 49 tests. New this round, through the real entries:
  - the choice counterexamples via `classify_static()`;
  - complete-number extraction;
  - uncovered versus contradicted tool claims;
  - (item, response) reading isolation, including two items sharing a response hash with different verdicts;
  - every negative reading bound and shown wrong;
  - round-3 requests repeat nothing and price as the launcher does.
- **Core suites:** response margin, architecture, docs.
- **Rebuilds:** `pairs.py check` rebuilds pairs_v5 byte for byte; the candidate reassembles identically.
- **Resources:** no pod, no volume, nothing billing. The tmux sessions and monitors of earlier rounds are closed.

## R5.7 Decisions owed

1. The `dms_resample` grant: tier A alone or A + B; $1.56 per attempt, $2.34 all attempts, $1.00 reserve.
2. The 10 unverifiable tool positives (`unverified_tool_positives`).
3. The v5 verdicts and the 188 + 44 + 128 + 37 readings.
4. Then the contract (frozen only when all 558 are ready), the cap and storage.

---

# Round 4 report (history; superseded by round 5 where they differ)

Stage 1, branch `research/reasoning-inheritance`, not merged. The maintainer's fourth-round brief of 2026-12-03 asked
for verdict repairs, a re-read of every existing output, and two approved negative-construction rules. It granted no
paid generation and no GPU session. This round spent **$0**: no pod, no volume, no relay write, and the closed
`dms_generate` grant was not reopened.

**The data is still INCOMPLETE:**
- 333 of the 558 turns carry an accepted pair (round 3: 212).
- Those 333 hold **91.25%** of the frozen weight (round 3: 65.19%).
- None of round 3's 212 accepted turns was lost.

**Status:** the candidate `generated_v4/candidate` is PENDING DATA REVIEW. It is not frozen, and the data contract
stays PROPOSED. No selection, initialization, optimizer step or evaluation was started. Round 3's report follows
below as history; where the two differ, round 4 is current.

## R4.1 Identity rechecks: the original task is unchanged

Re-checked on the assembled v4 candidate (`assemble.identity`, recorded in its `manifest.json :: identity`; packing
by `rows.materialize`):

| identity | value | check |
| --- | --- | --- |
| calibration file `calib.hybrid_d4_base@v2` | sha256 `c335032d…`, 532 examples, 558 turns | re-hashed; every one of the 558 turns is a row, none added |
| D's packing | `f134fa8c…`: 79 sequences, 636 segments, 78 fragments, 644,493 non-padding tokens, 231,217 scored positions, 20,014 repeated | rebuilt; all equal |
| frozen full-set weights | sha256 `6850895a…`, 1/5 per domain | equal to the data contract; nothing re-normalised, no zero weight |
| every original response | start, length and sha256 of all 558 equal to the calibration file's ids | no original response changed |
| teacher lineage | round 1/2 sealed shards re-verified by sha256 on read | nothing regenerated; no other teacher |

- eval-set-1 is not read.
- Every derived response (resample, continuation or edit) is used for this Stage-1 objective only
  (`enters_stage3_training: false`).

## R4.2 Label changes (dms_verify@v4), previously accepted pairs included

**Verdict repairs.** The answer key's result is still recorded beside every verdict (`original`); it no longer decides
alone:

- **QA containment.** `verify_answer_key` accepts a reference found as a substring ("3" inside "13"). DMS now decides
  QA by whole words, and every number stays whole: its normalisation splits "1,600" into "1 600" and "3.5" into
  "3 5", so "600" or "5" no longer match inside them. Yes/no is decided by the leading word. This is tested through
  the real `classify_static()` entry.
- **Choice questions** ("A or B?", 9 in the set). Naming the reference is not choosing it. The answer is read by the
  option it commits to: its conclusion (therefore / thus / so / the answer is…), else its first sentence naming
  exactly one option. In a "X … than / before Y" conclusion, X is the choice; an inverted comparison (fewer, later,
  after…) gets no reading.
- **OpenMath without `\boxed{}`** (`dms_math_extract@v1`):
  - the single number on the answer's last line is checked for equality with the reference's boxed value;
  - none, or more than one, stays a format failure;
  - outputs are never rewritten.
- **Tool turns.** Content is decided only by a recorded reading bound to the response's sha256 (R4.8). The round-3
  rule that took a six-word field window as proof is removed: that window only locates a value.

**Original responses: 34 change class.**

| turn(s) | v3 → v4 | why |
| --- | --- | --- |
| hotpot-001079 H-N | correct → **wrong** | a choice question: it concludes "Winnie the Pooh (2011) was released before The Jungle Book (1994)"; the reference is The Jungle Book. v3's containment accepted it because it also names the reference. |
| openmath-002937 H-N, openmath-003616 H-N | format_failure → correct | no box; the last line states 39 and 495, equal to the references |
| 25 tool turns | unverifiable → correct | the tool reading (R4.8); 4 more calls round 3 called correct by the field window keep the class, now by the reading |
| 6 tool answer turns | unverifiable → **wrong** | the tool reading: each contradicts the recorded tool results |

**Existing generated outputs: 84 reclassified.**
- 80 derived QA answers (the 8 QA gaps' resamples) go from unverifiable to wrong. Each has a recorded reading,
  `generated_v4/derived_readings.json`: 128 records, 80 wrong, 48 unverifiable.
- 4 continuations of squad_v2-014857 H-T go from correct to unverifiable: v3's containment had read them as the
  teacher correcting the injection.

**Previously accepted pairs.**
- All 212 stay accepted.
- 34 QA negatives changed value: v4's counterfactual of the reference replaces v3's passage value.
- openmath-003616 now pairs its own original positive with a terminal edit. Round 2's continuation was built on a
  derived positive it no longer uses.

Every changed turn (172) and every reclassified output (84) is listed with its reason in
`generated_v4/candidate/changes.json`.

## R4.3 Output reuse and the review of the 19 derived-positive gaps

Nothing was regenerated. `assemble.py` re-read all 2,532 sealed outputs under v4:
- round 1: 2,520;
- round 2: 12.

Per turn it took:
- the original positive if correct, else the first correct resample (seed order);
- then the deterministic negative, else the first wrong continuation, else a terminal edit.

| gap (round 3) | review | result |
| --- | --- | --- |
| 8 QA (hotpot-000113, -000165, -000348, -001117; squad_v2-000036, -000828, -001382, -009219) | all 128 resamples read, each bound to its response sha256 with a rationale | 80 wrong (a consistent wrong answer or a decline), 48 unverifiable, **none correct**: still open |
| OpenMath format failure (openmath-003616 H-N) | `dms_math_extract@v1` | the original is correct (495); no derived positive needed |
| GSM8K-002195 H-N | resamples re-read | 16/16 answer 800 against 1,600: still open |
| 9 fluid H-N | resamples re-read | 16/16 wrong (2 with one non-natural stop): still open |

There are now 25 derived-positive gaps: the 18 above, hotpot-001079, and 6 tool answer turns. They are listed in R4.9.

## R4.4 What the approved mechanisms filled, with evidence

**Counterfactual same-type QA answers (`answer_span`; 86 built, round 3: 44).**

| kind | count | examples (from → to) |
| --- | ---: | --- |
| number, number word, ordinal (format kept; a value the passage states is skipped) | 64 | 200 → 201, five months → six months, one kilometre → two kilometres, 9th century → 10th century, 7,585 → 7,586 |
| choice question: the two options exchanged throughout the answer | 8 | Jonathan Stark ↔ Henri Leconte ("Therefore, Henri Leconte won more…"), Modern Drummer ↔ Bookmarks, Democrat → Republican, rise → fall |
| name of a confirmed same kind (copula over the whole subject, or a confirmed role; aliases, possessives and other word-count classes excluded) | 10 | Serge Haroche → Takaaki Kajita, The Ladykillers → Burn After Reading |
| yes / no | 4 | the opposite answer |

Every negative is verified wrong: it names the injected value as whole words and not the reference (for a choice
question, it commits to the other option).

**Terminal edits (`terminal_edit`, contrast `terminal_answer`; 67 built).** Each is an edited derived response: a
verified response with only its final answer replaced by a minimal value of the same format, verified wrong. Each
records:
- its source and the source's sha256;
- character and token offsets;
- before and after values, and the evidence.

It is never called a teacher error or a process error.

| where | count | examples |
| --- | ---: | --- |
| fluid `\boxed{}` (lists, counts, strings; a single name → another name the prompt uses) | 42 | [2, 5, 5] → [2, 5, 6], Ben → Gus |
| math `\boxed{}` / last line | 11 | 355 → 356, 3\sqrt{5} → 3\sqrt{6}, (0, \infty) → (1, \infty) |
| QA thinking answers | 8 | 2006 → 2007, 60 million → 61 million |
| code `\boxed{}` | 2 | [10, 15, -4] → [10, 15, -5] |
| thinking tool calls (final call's argument) | 4 | `since` weekly → monthly, `severity` all → extreme, `days` 5 → 6 |

- 59 of the 67 fill turns whose continuation plan failed in round 1 (the teacher corrected the injected error), as the
  brief asks, before any further sampling.
- 4 more tool negatives come from reading-bound request values (`request_value`): `days` 5 → 6 and 3 → 4, `since`
  monthly → daily, `severity` all → extreme.

## R4.5 Complete pairs and weight per domain and mode

| group | mode | turns | ready (v3 → v4) | weight | ready weight |
| --- | --- | ---: | ---: | ---: | ---: |
| abstract / analogical | non-thinking | 20 | 17 → 17 | 0.1000 | 0.0850 |
| abstract / analogical | thinking | 6 | 6 → 6 | 0.1000 | 0.1000 |
| compositional generalization | non-thinking | 43 | 24 → 38 | 0.1000 | 0.0868 |
| compositional generalization | thinking | 10 | 3 → 10 | 0.1000 | 0.1000 |
| inductive rule discovery | non-thinking | 23 | 16 → 22 | 0.1000 | 0.0962 |
| inductive rule discovery | thinking | 9 | 4 → 9 | 0.1000 | 0.1000 |
| task-contained deduction | non-thinking | 46 | 38 → 46 | 0.1000 | 0.1000 |
| task-contained deduction | thinking | 11 | 9 → 11 | 0.1000 | 0.1000 |
| supporting: GSM8K | non-thinking | 17 | 16 → 16 | 0.0167 | 0.0157 |
| supporting: GSM8K | thinking | 5 | 2 → 5 | 0.0167 | 0.0167 |
| supporting: OpenMath | non-thinking | 11 | 7 → 11 | 0.0167 | 0.0167 |
| supporting: OpenMath | thinking | 3 | 0 → 3 | 0.0167 | 0.0167 |
| supporting: code | non-thinking | 7 | 7 → 7 | 0.0167 | 0.0167 |
| supporting: code | thinking | 3 | 1 → 3 | 0.0167 | 0.0167 |
| supporting: HotpotQA | non-thinking | 109 | 23 → 36 | 0.0167 | 0.0055 |
| supporting: HotpotQA | thinking | 6 | 1 → 3 | 0.0167 | 0.0083 |
| supporting: SQuAD v2 | non-thinking | 155 | 22 → 51 | 0.0167 | 0.0055 |
| supporting: SQuAD v2 | thinking | 15 | 2 → 8 | 0.0167 | 0.0089 |
| supporting: tool calling | non-thinking | 41 | 12 → 22 | 0.0167 | 0.0089 |
| supporting: tool calling | thinking | 18 | 2 → 9 | 0.0167 | 0.0083 |
| **total** | | **558** | **212 → 333** | **1.0000** | **0.9125** |

GSM8K and OpenMath are complete except gsm8k-002195 H-N, which has no correct sample.

Contrasts of the 356 built negatives:

| contrast | count |
| --- | ---: |
| terminal_answer | 127 |
| answer_substitution | 86 |
| independent_responses | 63 |
| process | 27 |
| answer_after_reasoning | 26 |
| tool_decision | 17 |
| evidence_report | 8 |
| unneeded_call | 2 |

## R4.6 Built negatives versus usable complete pairs (counted apart)

- **356 negatives are built; 333 complete pairs are usable.**
  - 23 built negatives have no accepted positive.
  - 22 of these are originals shown wrong, whose turn has no correct derived positive.
  - The 23rd is tc1-31682db8e787f856b3a4 H-T t2: its `evidence_value` negative waits on an unverifiable positive.

| mechanism | built | in a usable pair |
| --- | ---: | ---: |
| injection_continuation | 113 | 113 |
| answer_span | 86 | 86 |
| terminal_edit | 67 | 67 |
| original_wrong | 63 | 41 |
| tool_argument | 11 | 11 |
| evidence_value | 8 | 7 |
| request_value | 6 | 6 |
| forced_call | 2 | 2 |

- 524 positives are accepted. 191 of them still have no negative (R4.7).

## R4.7 Not ready: 225 turns, no double counting

Each turn is counted once, by its positive and negative states:

| positive | negative | turns | what it is |
| --- | --- | ---: | --- |
| verified | unresolved | 191 | 178 QA (168 non-thinking, 10 thinking) + 13 tool |
| unresolved (no correct derived positive) | built (original wrong) | 22 | 9 fluid, 1 GSM8K, 6 QA (incl. hotpot-001079), 6 tool |
| unresolved | awaits positive | 3 | QA originals unverifiable (hotpot-000165, -001117, squad_v2-000036) |
| unverified tool content | unresolved / built | 8 / 1 | tool turns the reading leaves unverifiable (R4.8) |

Nothing is pending generation inside the candidate. The 25 positive gaps (22 + 3) are the only ones sampling could fill.

**The 178 QA turns without a negative** are left unresolved, because no rule proves a same-type wrong value:

| reason | turns |
| --- | ---: |
| non-thinking: the reference is a name whose kind the passage does not confirm | 78 |
| non-thinking: a common-noun phrase ("band", "food and drink", "temporal lobe epilepsy") with no type rule | 74 |
| non-thinking: the passage holds no other value of the type | 16 |
| thinking: no edit of the reference is classified wrong | 10 |

They carry 0.0373 of the weight. Building them would need an approved typed rule beyond R4.4 (for example closed
gazetteers for countries or cities) or a reading per item. Sampling does not help: a free-text QA answer that is not
the reference is unverifiable, not wrong.

## R4.8 Tool turns: evidence by category

`pairs_v4/tool_reading.json` holds 44 readings, each bound to the response sha256, with its basis and rationale:

| basis | turns | verdict |
| --- | ---: | --- |
| request_explicit: every argument is the request's own value (the word to define) | 5 | correct |
| request_derivable: values that follow from the request (a city's coordinates; "past month" → `monthly`; "next five days" → `days=5`; statewide alerts for a Californian route) | 11 | correct |
| execution_record: the hourly target tool at its 48-hour schema maximum cannot reach Saturday | 2 | unverifiable |
| tool_result_supported: every figure or definition the answer gives is in the recorded results | 13 | correct |
| tool_result_contradicted: the answer contradicts them (mislabelled days, alerts placed on a route they do not cover, a forecast read past its end) | 6 | wrong |
| beyond_tool_result: content no recorded result supports (cloud-vendor quotes, setup guides, a tier rule) | 7 | unverifiable |

- **Totals:** 29 correct, 6 wrong, 9 unverifiable.
- `unverified_tool_positives` stays closed (`accept.unverified_tool_positives: null`).
- **Bindings:** six call readings name the request words that decide an argument (for example `days` ← "the next five
  days"). Only these let a +1 or next-enum change count as wrong: 4 `request_value` negatives and 2 thinking-call
  terminal edits.
- A definition (`word`), coordinates, or a 24-hour window has no same-type wrong value, so 13 verified tool positives
  keep no negative.

## R4.9 Remaining sampling gaps and the request

Sampling can fill only positives: 25 turns need a correct derived positive.

| tier | turns | why existing outputs cannot be used | proposed |
| --- | --- | --- | --- |
| A, likely to fill | hotpot-001079 H-N; tool answer turns tc1-0dee8fdeb99d50fac46b H-T t1, tc1-2343b0838df4acd722ad H-N t1, tc1-36c2dc6681a4acaf6061 H-N t1, tc1-47fefe8196e3520ebac1 H-N t1, tc1-8f8d352b1256c5d9dce1 H-N t1, tc1-e6f128e92f7625442c91 H-N t1 | **no resample exists**: until this round they were read correct or unverifiable | 16 samples each, seeds 0-15 |
| B, repeat failures (low yield) | 9 fluid H-N (3068cd23, 3476c6d3, 3d5a94cd, 48472a14, 7371b6a2, 7b5b3b8c, 7c3531ea, b676e32f, be6d5e28); gsm8k-002195 H-N; 8 QA H-N (R4.3) | all 16 resamples per turn were read and none is correct | 32 more each, seeds 16-47, or leave unresolved |

Parameters, unchanged from round 1:
- the same teacher and lineage, and the same prompt ids and mode;
- `nucleus_v1`, with each turn's original allowance;
- one L40S, no volume.

Tool resamples need a reading per response (no gold decides them), as R4.8 did.

**Budget (estimate, not a grant):**
- Tier A is 112 requests, about 40k generated tokens. Tier B is 576 requests, about 205k.
- Round 1 measured about 1,000 tokens/s, and round 2's overhead was 9.4 min.
- A + B together: expected about 17 min and **$0.30**.
- Proposed per-attempt hard cap $0.60, cumulative ceiling $0.90, closeout reserve $1.00: **$1.90** in all.
- This fits the $15.64 left under the project cap.

**Even with every positive filled**, 191 turns (weight 0.0441) would still have no negative. R4.7 says what those
need.

## R4.10 Init takeover, the budget record, validation

**Init takeover.**
- `inits.relay_holds` recognises a finished upload by content sha256 (`inits.content_sha256`):
  - an LFS object by its recorded hash;
  - a regular small file such as `config.json` (a plain git blob with no LFS hash) by its downloaded bytes;
  - a file over 16 MiB without LFS is never downloaded and never matches.
- A test covers LFS weights plus a regular config, and a changed config is refused.

**Budget record.** `plans/proposal_after_generation.json` (schema v3) and this report state the same figures, all
estimates except the closed actual:

| | expected | hard cap | ceiling | reserve |
| --- | ---: | ---: | ---: | ---: |
| generation (closed, `closed_actuals`) | **$0.7207 actual** | — | — | — |
| `dms_select` (estimate) | $6.56 | $12.67 | $19.00 | $1.00 |
| `dms_train` × 2 (estimate) | $33.42 | $66.10 | $89.23 | $1.00 |
| future totals (estimate) | $39.98 | $78.77 (+ reserves $80.77) | ceilings + reserves $110.23 | |

- The project cap has **$15.639** left (ledger read 13:39Z, balance $165.68).
- The future sessions need **+$65.13** (hard caps + reserves) or **+$94.59** (ceilings + reserves).
- Neither is requested here.
- Storage is unchanged from round 3 (relay headroom 36.20 GiB against 39.99 GiB per training session).

**Validation (dev box).**
- The experiment suite has 44 tests. New this round:
  - containment through `classify_static()`;
  - choice reading;
  - counterfactual values;
  - the whole-subject copula;
  - terminal-edit records;
  - tool readings;
  - the relay content hash;
  - candidate changes.
- Core suites: response margin, architecture and docs, 491 tests.
- `pairs.py check` rebuilds pairs_v4 byte for byte.

## R4.11 Decisions owed

1. Accept the v4 verdicts and readings: the QA whole-word, choice and extraction rules; the 44 tool readings; the 128
   derived QA readings.
2. Tier A and/or B sampling (R4.9), as its own grant, or leave those 25 turns unresolved.
3. The 178 QA and 13 tool turns without a negative: a further typed construction rule, readings, or leave them.
4. The 9 unverifiable tool positives (`unverified_tool_positives`).
5. Then the contract (freeze only when all 558 are ready), the cap and storage.

---

# Round 3 report (history; superseded by round 4 where they differ)

## Round 3: data generation and verification (2026-12-03)

Stage 1, branch `research/reasoning-inheritance`, not merged. The maintainer's brief of 2026-12-03 (third round) authorized `dms_generate` only. Both
rounds ran and were verified on the dev box. The kind is closed.

**The data is INCOMPLETE:**
- 212 of the 558 turns carry an accepted pair.
- Those 212 hold 65.19% of the frozen weight.

**The candidate set is sealed as data PENDING REVIEW.** It is not frozen, and the data contract stays PROPOSED.

No selection, initialization, optimizer step or evaluation was started. Earlier rounds: [`REVIEW.md`](REVIEW.md) (round
2, repairs and chain).

## 1. The original data and packing are unchanged; only the derived scored responses change

All of these checks were re-run on the candidate set (`rows.materialize`):

| identity | value | check |
| --- | --- | --- |
| calibration file `calib.hybrid_d4_base@v2` | sha256 `c335032d…`, 532 examples, 558 turns | re-hashed, equal to the design |
| D's packing | `f134fa8c…`; 79 / 636 / 78 / 644,493 / 231,217 / 20,014 | rebuilt with the operator's functions, all six counts equal |
| frozen full-set weights | sha256 `6850895a…` | equal to the data contract |
| every original response | 558 of 558 equal to the calibration file's (response sha256) | unchanged; the packed stream still holds them |

**What changes is derived:**
- the scored POSITIVE of 42 turns is a fresh sample of the same teacher on the same prompt (derived), scored as a branch from the original context;
- every NEGATIVE is derived;
- both are registered apart (`generated_v3`), are used only for this Stage-1 selection objective, and enter no Stage-3 data.

## 2. Construction repairs before generation (pairs_v3, dms_verify@v3)

| problem the review found | repair | effect |
| --- | --- | --- |
| `ephemeral -> temporary`, recorded as "temporary is not in the request", was in fact taken from that request | a call edit is evidence only when the request states the value **for that field** (a field word within six words of the value). It must change to a value of the same type that the request does not state: a number + 1, an identifier's digits + 1, or the next schema enum. A different word of the request is never evidence; `request_entity` is removed | `request_value` 3 → 2 and `request_entity` 4 → 0; the ephemeral pair is unresolved; thinking-call continuations use the same binding |
| `evidence_value` | only a whole number of at least two digits, copied from a recorded tool response, never a year, never stated in the request, changed to a value no response states. The evidence quotes the tool output | 14 → 13 |
| surface-type substitutions (a duration → a name, a year → a name, money → a percentage) | a replacement must have the reference's semantic type (`value_type`): a date, a year, a duration in the same time unit, money in the same currency and scale, a percentage, an ordinal, a count, a keyword-group name (university / party / airport / war …), or a person confirmed by a role word. A name must also fit the question's type ("which magazine" → a name written near "magazine"). A common-noun reference, or a name whose kind the passage does not confirm, stays **unresolved** | answer-span negatives 252 → 44 (all checked by type); 211 non-thinking QA turns unresolved |
| binary grids lost leading zeros | a 0/1 grid flips one cell (same dimensions, zeros kept); `_bump` keeps a number's width | the `001 / 000 / 000` turn now has a plan |
| bare substrings (yes/no, numbers) | verification by whole words: a yes/no answer is read by its leading word, '3' does not match inside '13'; answer values are located as whole values | dms_verify@v3 |
| the four QA readings | accepted as read in round 2, each bound to its response's sha256 | `pairs_v3/verification_reading.json`, history kept |

**Request changes:** round 1 was refrozen after the repairs. It now has 2,520 requests (976 derived-positive resamples
for 61 turns, 1,544 continuations for 174 turns), sha256 `090d9945…`, replacing round 2's `042d0302…` with 2,616
requests. `pairs_v3` rebuilds byte for byte.

**Init takeover gap:** repaired, and tested at $0 with no init built. A BUILT record whose weights are gone is first
looked up on the relay (`inits.relay_holds`: every file at its registered prefix, with the recorded LFS sha256). If
found, it continues to the handoff without a rebuild or a second upload; otherwise it is rebuilt and must hash to the
record.

## 3. Rounds, attempts, cost and reuse

| run | round | outcome | requests | generated tokens | pod | cost |
| --- | --- | --- | ---: | ---: | --- | ---: |
| `dms_generate_20261203_113338` | 1 | aborted at $0 before any resource: the artifact stores bound conditions as strings and the launcher bound `round` as an int (fixed, regression test) | — | — | none | $0.0000 |
| `dms_generate_20261203_113721` | 1 | COMPLETE, 2,520 / 2,520 sealed in 20 shards; worker 21.7 min | 2,520 | 1,305,416 | L40S $1.09/h, US-MO-1, 29.7 min, provider confirms gone | $0.5482 |
| `dms_generate_20261203_121005` | 2 | COMPLETE, 12 / 12 sealed; a 15-minute driver bound | 12 | 1,042 | L40S $1.09/h, 9.4 min, provider confirms gone | $0.1725 |
| **total** | | | 2,532 | 1,306,458 | | **$0.7207** of $3.09 |

- **Round 2 was linked to round 1** (`requests_manifest.json :: rounds.2.derived_from`):
  - round 1's applied set (sha256 `ee335aa0…`);
  - its request file;
  - its shards (repository copy, each file hashed).
- **Only one turn needed round 2:** openmath-003616, whose derived positive (round-1 request `451e1ada…`) is verified.
- **The other OpenMath format-failure turn (002937) has no verified derived positive after 16 samples,** so it has nothing to build on.
- **Reuse:** nothing was regenerated. Round 1's sealed outputs were applied once and kept; round 2 asked only for its own 12 requests.
- **Closeout:**
  - the grant's kind is CLOSED, so the $2.3693 left of $3.09 and the $1.00 reserve are void;
  - the ledger at 12:21Z: committed $1,194.3610 with unposted tails, project remaining $15.639, balance $165.74, no pods or volumes;
  - the provider's billing rows for both pods had not posted yet.

**What generation found** (every attempt is recorded per turn):
- **Derived positives:**
  - 42 of 61 turns got a sample classified `correct`.
  - Among the samples tried (seed order, up to the first correct one, or all 16 when none was): 279 wrong, 132
    unverifiable (QA paraphrases), 20 format failures, 4 not ending naturally.
- **Continuations:**
  - 115 turns got a continuation classified `wrong`.
  - Among the continuations tried (plan order, then seeds, up to the first wrong one), 805 returned to the correct
    answer: the teacher **corrected the injected error**.
  - 1 was a format failure and 7 did not end naturally.

## 4. Coverage of the candidate set

- **Path:** `data/stages/stage-1/depth_margin_selection/generated_v3/round2/pairs.jsonl`, sha256 `c27a75b50bc83b48…`.
- **Manifest:** `round2/manifest.json`, with the coverage, the shard hashes and `data_status: INCOMPLETE`.
- **Contract:** `data_contract.json :: candidate` names it as PENDING DATA REVIEW.

**Overall:**
- ready 212 / 558 turns;
- ready weight **0.6519**, unfilled 0.3481.

**Positives:**
- 457 original verified;
- 42 derived verified;
- 19 derived unresolved;
- 40 tool turns with unverified content.

**Negatives:**
- 242 built:
  - injection continuation 114;
  - original wrong 56;
  - answer span 44;
  - evidence value 13;
  - tool argument 11;
  - forced call 2;
  - request value 2.
- 312 unresolved;
- 4 waiting for a derived positive that never came.

| domain · sub-type · mode | turns | ready | weight | ready weight |
| --- | ---: | ---: | ---: | ---: |
| abstract_analogical · grid_transform · H-N | 20 | 17 | 0.1000 | 0.0850 |
| abstract_analogical · grid_transform · H-T | 6 | 6 | 0.1000 | 0.1000 |
| compositional_generalization · defined_ops · H-N | 24 | 10 | 0.0500 | 0.0208 |
| compositional_generalization · defined_ops · H-T | 7 | 0 | 0.0500 | 0.0000 |
| compositional_generalization · scan_language · H-N | 19 | 14 | 0.0500 | 0.0368 |
| compositional_generalization · scan_language · H-T | 3 | 3 | 0.0500 | 0.0500 |
| inductive_rule_discovery · list_induction · H-N | 10 | 6 | 0.0500 | 0.0300 |
| inductive_rule_discovery · list_induction · H-T | 5 | 2 | 0.0500 | 0.0200 |
| inductive_rule_discovery · string_induction · H-N | 13 | 10 | 0.0500 | 0.0385 |
| inductive_rule_discovery · string_induction · H-T | 4 | 2 | 0.0500 | 0.0250 |
| task_contained_deduction · entity_tracking · H-N | 19 | 13 | 0.0333 | 0.0228 |
| task_contained_deduction · entity_tracking · H-T | 5 | 3 | 0.0333 | 0.0200 |
| task_contained_deduction · knights_knaves · H-N | 6 | 6 | 0.0333 | 0.0333 |
| task_contained_deduction · knights_knaves · H-T | 2 | 2 | 0.0333 | 0.0333 |
| task_contained_deduction · ordering · H-N | 21 | 19 | 0.0333 | 0.0302 |
| task_contained_deduction · ordering · H-T | 4 | 4 | 0.0333 | 0.0333 |
| supporting · code · H-N | 7 | 7 | 0.0167 | 0.0167 |
| supporting · code · H-T | 3 | 1 | 0.0167 | 0.0056 |
| supporting · gsm8k · H-N | 17 | 16 | 0.0167 | 0.0157 |
| supporting · gsm8k · H-T | 5 | 2 | 0.0167 | 0.0067 |
| supporting · openmath · H-N | 11 | 7 | 0.0167 | 0.0106 |
| supporting · openmath · H-T | 3 | 0 | 0.0167 | 0.0000 |
| supporting · multihop_qa · H-N | 109 | 23 | 0.0167 | 0.0035 |
| supporting · multihop_qa · H-T | 6 | 1 | 0.0167 | 0.0028 |
| supporting · rag_evidence · H-N | 155 | 22 | 0.0167 | 0.0024 |
| supporting · rag_evidence · H-T | 15 | 2 | 0.0167 | 0.0022 |
| supporting · tool_calling · H-N | 41 | 12 | 0.0167 | 0.0049 |
| supporting · tool_calling · H-T | 18 | 2 | 0.0167 | 0.0019 |

The four fluid domains hold 0.80 of the weight, and 0.5791 of it is ready. Supporting holds 0.20, of which 0.0728 is ready.

**GSM8K and OpenMath:**

| set · mode | turns | positive ready | negative built | unresolved | pending |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K · H-N | 17 | 16 | 17 | 1 (its derived positive: no correct sample in 16) | 0 |
| GSM8K · H-T | 5 | 5 | 2 | 3 (the teacher corrected every injection) | 0 |
| OpenMath · H-N | 11 | 10 | 7 | 4 | 1 (002937: no verified derived positive) |
| OpenMath · H-T | 3 | 3 | 0 | 3 (the teacher corrected every injection) | 0 |

**Contrast of the 242 built negatives:**

| contrast | count |
| --- | ---: |
| `terminal_answer` (the final answer given the same reasoning) | 60 |
| `independent_responses` (a derived correct sample against the original wrong one; not a one-step contrast) | 56 |
| `answer_substitution` (non-thinking QA) | 44 |
| `process` (an injected computed result, reasoning continuing) | 27 |
| `answer_after_reasoning` | 27 |
| `evidence_report` | 13 |
| `tool_decision` | 13 |
| `unneeded_call` | 2 |

Among the generated negatives, the `terminal_answer` share rose relative to the plans. A turn falls to its final-answer
candidate when the teacher corrects the earlier injection points in all four samples.

## 5. The 44 tool turns

- **Now verified (4 calls):** every argument is stated in the user's request for its own field, the tool is one of
  the task's target tools, and the recorded execution answers it.
- **Still `unverified_content` (40):** 26 answer turns and 14 calls. Admission is not correctness; the contract's
  `unverified_tool_positives` switch stays `null` (not opened).
  - Of these 40, 15 have a built negative (13 answer-evidence edits, 2 request-bound call edits) but are not ready,
    because their positive is not accepted.
  - 25 have no negative either.
- **Already verified, unchanged:** 13 step-gold calls (11 with a tool-argument negative, 1 with a thinking-call continuation, 1 unresolved) and the 2 no-tool turns (both with a forced-call negative).

## 6. Unresolved turns and what would resolve them

| group | turns | why | what would resolve it (all need your decision) |
| --- | ---: | --- | --- |
| non-thinking QA, common-noun reference | 89 | no surface rule confirms a replacement of the reference's type | a weaker type rule (any noun phrase of the passage), or no QA negative for these turns |
| non-thinking QA, name of unconfirmed kind | 88 | the passage does not confirm what kind of name it is | accept shape-matched names (round 2's rule, with its known type mismatches), or a typed-entity resource |
| non-thinking QA, no other value of the type | 34 | the passage holds no second date, year, amount… | none inside the passage |
| continuations: fluid 42, math 9, QA (thinking) 4, code 2, tool 2 | 59 | every sample of every candidate was corrected by the teacher, or was unverifiable | more seeds or other injection points (a parameter change to the approved mechanism) |
| derived positives | 19 | no correct sample among 16 (9 fluid, 8 QA paraphrase-only, 2 math); 15 of them already have their negative (the original wrong response), 4 wait for the positive | more samples (a parameter change) |
| tool calls, no request-bound argument | 15 | coordinates derived from a city, hours inferred from a time window | none inside the task without a step gold |
| tool answers, no copied value of a confirmable type | 13 | definitions, alert texts | none inside the task |
| QA thinking, no typed replacement | 14 | as for the non-thinking QA | as above |

The 316 turns without a built negative are the 312 unresolved and the 4 pending ones (3 QA originals unverifiable, 1
OpenMath format failure, none with a derived positive).

The 19 derived-positive turns overlap this table: 15 of them have a built negative but no positive.

Nothing was dropped or re-weighted, and no turn was relabelled to fill coverage. The formal entry refuses this set (it
requires all 558 ready).

## 7. Re-priced from the generated data (round 3; superseded by R4.10, which the current `plans/proposal_after_generation.json` states)

- **Layout:** the selection's branch layout uses the real generated responses where they exist. A turn still pending
  is estimated. Result: 570 branches, 59,160 branch tokens, longest branch sequence 8,192, worst row 3,290 branch
  tokens.
- **Search time:** real search 3.9 h, gradient search 0.97 h.
- **Memory:** real 14.5 GiB, gradient 13.9 GiB, training 39.39 GiB (D's measured peak).
- **Costs:**

| phase | expected | hard cap | ceiling | reserve |
| --- | ---: | ---: | ---: | ---: |
| generation (spent, closed) | $0.7207 actual | — | — | — |
| `dms_select` | $6.53 | $12.60 | $18.90 | $1.00 |
| `dms_train` × 2 | $33.42 | $66.10 | $89.23 | $1.00 |

- **Remaining phases:** hard caps plus reserves **$80.70**; ceilings plus reserves **$110.13**.
- **Project cap:** $15.64 remains under it. A raise of **$65.06** (one attempt each) or **$94.49** (every retry
  ceiling) would be needed. The balance ($165.74) covers either.
- **Storage:**
  - The need per training session is unchanged at 39.99 GiB.
  - Live relay headroom is **36.20 GiB** (read 12:22Z; −0.235 GiB from this round's three session bundles; no weights
    added).
  - With no decision, the first training is 11.62 GiB short. Option A (relocations; `plans/storage_plan.json`) keeps a
    1.13 GiB relay margin; option C (buy ≥ 14 GiB) keeps 2.38 GiB.
  - The dev box has 33.98 GiB free.
  - The training storage decision waits for this data review, as the brief says.

## 8. Clean-up and validation

**Clean-up:**
- Both pods were deleted, with provider confirmation, and no volume exists.
- The tmux launch sessions ended and the log monitors are stopped.
- The kind is closed, so `issue` / `launch` refuse it at $0.
- Three session bundles remain in the relay's transfer area (64 MB each): `aad_autoinit_265cdcd1`, `_89c614a8` and
  `_2ca09823`. They are rebuildable from pushed commits; retiring them is the bundle rule's call.
- No weight was moved, retired or bought.

**Validation, all on the dev box:**
- 36 experiment tests plus 14 core tests. The new ones cover:
  - a request word swapped for another is not evidence;
  - a field-bound number is evidence;
  - replacements keep type and unit;
  - grids keep shape;
  - whole-word matching;
  - recovery of a BUILT init from the relay;
  - round 2's kind carries its contrast;
  - only generation is granted;
  - bound conditions are strings.
- `pairs_v3` rebuilds byte for byte.
- The applied sets rebuild from the repository copies of the shards; round 1's applied sha256 is unchanged after the copy.

## 9. Decisions owed

1. **Non-thinking QA negatives (211 turns):** keep them unresolved, or approve a rule. Options are any passage noun
   phrase for common-noun answers, shape-matched names for unconfirmed kinds, or no QA negative.
2. **Injections the teacher corrects (59 turns) and derived positives with no correct sample (19):** approve more
   samples or other candidate points (a parameter change), or keep them unresolved.
3. **The 40 tool turns with unverified content:** keep them closed, or define what verifies an answer turn's content.
4. **The 60 terminal-answer and 56 independent-response pairs:** keep them labelled as they are, or exclude a contrast
   type from J.
5. **The data contract** stays PROPOSED until every turn is ready under the rules you approve. The selection, the cap
   (+$65.06 / +$94.49) and the training storage come after that.
