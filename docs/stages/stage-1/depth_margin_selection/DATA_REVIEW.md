# depth_margin_selection: data generation and verification (READY_FOR_DATA_REVIEW, 2026-12-03, round 3)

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

## 7. Re-priced from the generated data (estimates; `plans/proposal_after_generation.json`)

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
