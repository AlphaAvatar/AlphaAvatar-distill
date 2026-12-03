# depth_margin_selection: data review (READY_FOR_DATA_REVIEW, 2026-12-03, round 4)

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
