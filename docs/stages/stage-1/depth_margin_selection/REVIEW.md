# depth_margin_selection: repairs and execution preparation (READY_FOR_REVIEW, 2026-12-03, round 2)

> **Round 3 (data generation, READY_FOR_DATA_REVIEW): [`DATA_REVIEW.md`](DATA_REVIEW.md).** This page is the
> round-2 report, kept as written.

Stage 1, branch `research/reasoning-inheritance`, not merged. This round answers the review of `948d4e6c`, at **$0**.

**State.** The repairs and the execution preparation are done, and data generation awaits its own authorization.
Nothing has been done in the formal phase:

- no generation has run, so no derived positive or continuation exists and nothing is frozen;
- the data contract is PROPOSED, not approved, and the formal entry refuses it;
- no selection, initialization weights, optimizer step or evaluation exists;
- no grant, issue or provider resource was created.

Design: [`design.json`](../../../../configs/stages/stage-1/depth_margin_selection/design.json) (the arms, the objective
and the fixed recovery are unchanged in science). Budget record:
[`budget/decisions.md`](../../../../logs/stages/stage-1/depth_margin_selection/budget/decisions.md).

## 1. Repairs done and how each is verified

| review item | repair | verified by |
| --- | --- | --- |
| 1. the original task kept whole | all 558 turns keep their KL-aggregation weight on the **full** set, frozen (`contract.full_set_weights`, sha256 `6850895a…`); a turn without a ready pair leaves its weight unfilled. Nothing is excluded by default or renormalised. The formal entry (`contract.require`) refuses any set that is not APPROVED, not its named frozen bytes, not complete, or not those weights, and it does so before the teacher loads | `test_dms`: weights are frozen and not renormalised; an incomplete set, a missing domain, other weights, a PROPOSED contract or altered bytes are each refused; the committed contract is refused; the selection driver refuses before `teacher.load` is reached |
| 2. wrong positives | the original stays in the packed stream as written. A **derived** positive is a fresh sample of the same teacher on the same prompt ids (16 seeds, `nucleus_v1`, the original allowance), accepted only when its class is `correct`. The original becomes the negative only when its class is `wrong`. A derived positive is scored as a branch from the same original context, and the original's own row positions are not scored for it | `test_dms` (a derived positive is a branch from the response start); `test_response_margin` and `test_search` (a corrected positive branch equals a separate forward) |
| 3. a refusal is not an error | `verdicts.py` (dms_verify@v2) has four classes: correct, wrong (evidence-backed), unverifiable, format failure. The original verifier's result is kept beside each class. Only `correct` makes a positive and only `wrong` makes a negative (`generation.choose`) | `test_dms`: a paraphrase stays unverifiable; a missing `\boxed{}` is a format failure; a call with no replay record is not evidence; `choose` passes over not-natural, correct, unverifiable and format-failure samples |
| 3. the 21 QA span refusals | each was re-read with its passage. Question, reference, response, verdict and rationale are in [`verification_corrections.json`](../../../../data/stages/stage-1/depth_margin_selection/pairs_v2/verification_corrections.json), built from the hand reading [`verification_reading.json`](../../../../data/stages/stage-1/depth_margin_selection/pairs_v2/verification_reading.json). Each correction is keyed by the exact response (sha256) | **Four of last round's readings were wrong**: hotpot-000016 names all four members (correct, not wrong); hotpot-000165 does not give the official name asked for (unverifiable, not equivalent); squad_v2-000036 and hotpot-001117 are only indirectly answered (unverifiable, not wrong). Result: 10 correct, 8 wrong, 3 unverifiable |
| 4. the 7 thinking tool-call turns | real candidates now exist: the argument edit is injected where the think block first writes the value (else at the call), and the teacher continues. The continuation's own call is checked by the step gold, or against the user's request. Four turns have plans (5 candidates); three remain unresolved because no argument is stated verbatim in the request | `freeze.Context.classify_tool` |
| 4. injection points described accurately | `computed_result` is a **heuristic**: the first number written as the result of an arithmetic step (after `=`, `is`, `gives`… on a line with an operation). It replaces last round's "first number not in the prompt", which picked "### Step 1", "Row 3" and "Example 1" in about 15 of a 40-case sample. Every pair records its contrast (§2) | `test_dms`: no candidate follows a step/row/example label; `computed_result("### Step 1: …")` is None |
| 5. ordinary causal branches | the tree mask is retired from the core. Each response that is not the row's original is the causal sequence `row[:start] + y[d:]`, with its prefix keys and values reused from the row (`RowKV` / `BranchKV`) under the standard causal mask offset by `start` | `test_response_margin` (14): hidden states, margins and **gate gradients** equal separate plain forwards (float64), with and without activation checkpointing and inside a bypass. `test_search`: the objective equals separate forwards, and the real search's prefix reuse (row **and** branches resumed after the candidate) equals a full bypass to 1e-12 |
| 5. response lengths | one rule (`rows.placement_response`). A response is scored only on the positions its placement holds: up to a fragment's cut, otherwise up to 8,192. A short negative scores its own tokens only. A long one stops at the cut. A cut before the divergence leaves only identical shared tokens. `<|im_end|>` is an ordinary scored token. The normaliser is the count of positions actually summed, and the code checks this | `test_dms`: a short negative scores 4 positions, not the positive's 5; a long negative stops at exactly 8,192; a fragment cuts both responses at the same position; on the real rows, coefficient × count = ±w |
| 5. memory | no layout is pre-built on the GPU. A row's ids, branches and coefficients move to the device only while that row is scored, and each branch's mask is transient | the `MarginScorer` code (§5) |
| 7. formal entry, identity, chain | the data contract gate; `teacher.check` (every shard plus config, generation config and tokenizer files against the pinned identity; bf16, SDPA); a journal identity covering data, teacher as loaded, code bytes (15 files, adapter included) and execution conditions; three session kinds and a setup branch (§4) | `test_dms`: a wrong teacher is refused by its bytes; no grant exists and `kind_grant` refuses; `select_conditions` refuses the proposed contract; the training design is generated; the plan derivation accepts only a COMPLETE, durable init and changes only the declared fields |

Not verified, and not claimed:
- nothing ran on a GPU;
- the CUDA behaviour of the prefix-KV branch path is proven only on CPU (float64, tiny Qwen3);
- the vLLM worker and the relay put are exercised only by the code paths the earlier sessions ran, not in this round.

## 2. Original task coverage, positives, derived positives and negatives

`pairs_v2` (supersedes `pairs_v1`, kept at `268d64bc`): 532 examples, 558 turns, the calibration file untouched
(`c335032d…`), D's packing rebuilt exactly (`f134fa8c…`, 79 / 636 / 78 / 644,493 / 231,217 / 20,014).

| domain · mode | turns | original: correct / wrong / unverifiable / format | positive: original verified / derived (pending) / tool content unverified | negative: built / needs generation / waits for derived positive / unresolved |
| --- | ---: | --- | --- | --- |
| abstract_analogical · H-N | 20 | 4 / 16 / 0 / 0 | 4 / 16 / 0 | 16 / 4 / 0 / 0 |
| abstract_analogical · H-T | 6 | 6 / 0 / 0 / 0 | 6 / 0 / 0 | 0 / 5 / 0 / 1 |
| compositional_generalization · H-N | 43 | 27 / 16 / 0 / 0 | 27 / 16 / 0 | 16 / 27 / 0 / 0 |
| compositional_generalization · H-T | 10 | 10 / 0 / 0 / 0 | 10 / 0 / 0 | 0 / 10 / 0 / 0 |
| inductive_rule_discovery · H-N | 23 | 16 / 7 / 0 / 0 | 16 / 7 / 0 | 7 / 16 / 0 / 0 |
| inductive_rule_discovery · H-T | 9 | 8 / 1 / 0 / 0 | 8 / 1 / 0 | 1 / 8 / 0 / 0 |
| supporting · H-N | 340 | 297 / 9 / 32 / 2 | 297 / 14 / 29 | 285 / 31 / 5 / 19 |
| supporting · H-T | 50 | 33 / 2 / 15 / 0 | 33 / 2 / 15 | 10 / 34 / 0 / 6 |
| task_contained_deduction · H-N | 46 | 41 / 5 / 0 / 0 | 41 / 5 / 0 | 5 / 41 / 0 / 0 |
| task_contained_deduction · H-T | 11 | 11 / 0 / 0 / 0 | 11 / 0 / 0 | 0 / 11 / 0 / 0 |
| **total** | **558** | **453 / 56 / 47 / 2** | **453 / 61 / 44** | **340 / 187 / 5 / 26** |

**Original responses.**
- The 56 `wrong` are evidence-backed:
  - 45 fluid answers whose boxed answer parses and differs from the gold key;
  - 2 code;
  - 1 GSM8K;
  - 8 QA, by recorded correction.
- The 47 `unverifiable`:
  - 44 tool turns. Their episodes are admitted at protocol, schema, recorded execution and target-tool recall, but no gold decides their content;
  - 3 QA.
- The 2 `format_failure` are OpenMath answers with no `\boxed{}`.

**Derived positives.** 61 turns: 45 fluid, 2 code, 3 math, 11 QA.
- 56 of them are the `wrong` originals, which then serve as `original_wrong` negatives (two independent samples
  from the same prompt).
- The other 5 originals (3 unverifiable QA, 2 format failures) are neither positive nor negative. Their negatives wait for the derived
  positive:
  - QA, non-thinking: an answer span of the derived positive, built on the dev box at $0;
  - math: a round-2 continuation.

**Negatives built at $0 (340), all classified `wrong` with their evidence:**

| mechanism | count | what the evidence is |
| --- | ---: | --- |
| answer span | 252 | non-thinking QA: the reference span replaced, wherever the answer writes it, by a passage entity sharing no word or 4-letter stem with it. Shape is matched first: a date for a date, a number for a number, a name for a name |
| original wrong | 56 | the original response itself (see above) |
| evidence value | 14 | the answer misreports a number from a recorded tool response. Years are tried last |
| tool argument | 11 | an argument changed against the task's **step gold** (enum next, ID or number + 1) |
| request entity / request value | 4 / 3 | the answer or the call names another term than the one the user quotes (for example "ephemeral" → "temporary"), or a number other than the one the user states. A call with no replay record is not the evidence |

**Shape mismatches remain** in the answer-span distractors. Examples:
- "five months" → "Bolsheviks";
- "1863" → "Bell";
- "$3.5 billion" → "30.69%".

They are wrong answers, but not same-type ones. Whether type-mismatched distractors stay is a decision (§7).

**Contrast of each pair**, recorded so that no pair is read as more than it is:
- **Plans needing generation (187).** Their first candidates are:
  - `process`: 69, an injection at a computed result, with the reasoning continuing. The median sits at 25% of the response;
  - `answer_after_reasoning`: 98, the answer's first appearance with reasoning after it;
  - `terminal_answer`: 18, the final answer itself;
  - `unneeded_call`: 2.
- **The 18 terminal-only plans** are all non-thinking fluid turns. The shared prefix is the positive's complete
  reasoning, so the pair contrasts the answer given that reasoning, not the process.
- **The rule proposed for terminal-only plans:** keep them (no automatic exclusion) and report J's components by
  contrast in the analysis. Claim a process signal only from `process` pairs.
- **The other contrast types:**
  - non-thinking QA answer spans are `answer_substitution`;
  - tool edits are `tool_decision` or `evidence_report`;
  - original-wrong pairs are `independent_responses`.

**Unresolved (26), with their reasons:**
- 13 tool calls: no argument is stated verbatim in the user's request. Examples are weather coordinates derived from a
  city, and `hours: 24` for "4 PM to 6 PM". These are Toucan turns with no step gold.
- 8 tool answers: no copied value, entity or quoted term to misreport. Examples are a definition answer for
  "petrichor", and an alert answer whose only entity has no same-shape alternative.
- 4 QA:
  - 3 non-thinking: 2 yes/no answers whose opposite still contains the reference, and 1 numeric answer whose passage numbers are all accepted;
  - 1 thinking: "200", with no distractor classified wrong.
- 1 thinking grid answer, `001 / 000 / 000`: no edit is classified wrong.

What could still resolve them:
- a maintainer rule for Toucan calls, for example accepting `recorded_execution` mismatches as evidence for derived arguments (this round treats that as not evidence);
- or a generation-based negative for these answer turns;
- or leaving them unresolved. That keeps the formal entry closed until they are resolved or the contract changes.

**Coverage under the proposed contract right now:**
- 263 of 558 turns are ready, carrying 3.6% of the frozen weight.
- No fluid domain is ready yet: every fluid negative or derived positive needs generation.
- If generation succeeds everywhere, at most 532 turns could be ready (558 − 26 unresolved). The 44 tool positives count only if the contract accepts unverified tool content.

## 3. Frozen generation requests and what is still to be generated

Round 1 (`freeze.py requests`):
- the request file is `artifacts/stages/stage-1/depth_margin_selection/requests_v1/round1.jsonl` (gitignored, 10.7 MB, staged with the session), sha256 `042d0302ce7c492e…`;
- its manifest is [`requests_manifest.json`](../../../../data/stages/stage-1/depth_margin_selection/pairs_v2/requests_manifest.json).

| kind | turns | requests | samples | prompt tokens | expected new tokens |
| --- | ---: | ---: | --- | ---: | ---: |
| positive resample | 61 | 976 | 16 per turn | 312,944 | about the originals' lengths |
| continuation | 187 | 1,640 | 4 per candidate (≤ 3 candidates) | 1,201,900 | the original tails after each point |
| **total** | | **2,616** | | **1,514,844** | **≈ 1.04 M** (allowance bound 19.9 M) |

**How requests are drawn:**
- Seeds come from each request's identity (`generation.seed_of`), never its position, so a resumed request draws the same sample.
- The decoder is the originals' own `nucleus_v1`.
- There is no degeneration stop. A response that does not end on `<|im_end|>` is refused by `choose`.

**What is not yet generated:**
- all 61 derived positives;
- 187 continuation negatives;
- after round 1, the 5 negatives that wait for a derived positive. The 3 QA ones are built at $0; the 2 math ones need round 2 (a small second request file, `freeze.py` after `apply`).

Nothing is frozen until generation is applied and the maintainer approves the contract.

## 4. Execution chain, persistence and resume

The chain reuses DMR1's session mechanism (`depth_merge.session`) with a new Variant `DMS`
([`launch.py`](../../../../scripts/stages/stage-1/depth_margin_selection/launch.py)):
- setup branch `stage1_depth_margin_selection` in `autoinit_preflight_setup.sh`;
- artifact spec [`artifacts.json`](../../../../configs/stages/stage-1/depth_margin_selection/artifacts.json).

All three kinds run on one L40S with the container disk and no network volume:

| kind | driver | persisted as it happens | resume |
| --- | --- | --- | --- |
| `dms_generate` | `gen_driver.py`: checks the request file against its manifest sha256 and the teacher by its bytes, then runs a `/opt/vllm` worker over the remaining requests; each chunk of 256 is sealed (shard written atomically, then its `.done`: sha256, request-file sha256, request ids) | each sealed shard, pulled by the dev-box poll | `stage-resume` archives the secured shards; `--resume` restores them (never over a file); only unsealed requests are generated; a shard altered after sealing is refused |
| `dms_select` | `driver.py`: contract gate → teacher check → formal materialization → `real` then `grad` search → both inits | the journal after every round (with every candidate's score and J); each init record **before** its upload (BUILT), then ON_RELAY, then COMPLETE after the handoff | the journals replay under the same identity; the real search re-scores its anchor exactly; an init is reused when COMPLETE, only its handoff is retried when ON_RELAY, and its files are put when BUILT. It is rebuilt only when its weights are not on the pod, and a rebuild must hash to the recorded files |
| `dms_train` (`--arm`) | DMR1's `train_driver` (SOB1's unit state machine) through `depth_merge.common.ARMS` (variant `DMS`). The [`training_design.json`](../../../../configs/stages/stage-1/depth_margin_selection/training_design.json) is generated from v1-new's design; only declared keys change | save points (two-copy rotation), final and sets, as for D | DMR1's: a final that exists anywhere is restored, save points resume, and only missing set items are generated |

**Gates before any create** (DMR1's mechanism):
- the grant (none exists);
- the authorization in the session commit;
- cap and reserve against the live ledger;
- the kind's bound records:
  - generation: request-file sha256;
  - selection: contract and frozen set, refused unless APPROVED;
  - training: plan sha256 and init record;
- the init durable on the relay;
- relay room: the selection asks for both inits plus the margin; training asks for the remaining rotation;
- dev-box room.

**Hooks added to the DMR1 code:**
- `common.ARMS` (variant `DMS`, `is_margin_selection`);
- `plan.init_problems` (DMS init records are checked by `inits.record_problems`);
- `train_driver.launcher_of`.

**After the selection,** `plan.py adopt --arm <arm> --from <secured store/out>` copies each COMPLETE, durable init
record to `logs/stages/stage-1/depth_margin_selection/inits/<arm>/init_record.json` (refusing an incomplete one or a
different committed one). `plan.py --arm <arm> --init-record … --write` then derives the plan (tested: only run name,
student path, out dir and lineage change).

**Analysis:**
- `analysis.run` covers G − D, R − D and G − R in both modes;
- D is bound to its registered final `5635c33e…` and its sets.

**Not built:** the round-2 request writer, which runs after `apply` exists. It is the same `generation.requests`
over the applied rows, written as round 2 of the manifest.

## 5. Budget and storage, re-derived

**Ledger** (live, 2026-12-03T10:47Z; unchanged since 08:01Z):
- committed $1,193.6403;
- project cap $1,210.00, so **$16.3597** remains;
- balance $166.40;
- no pods or volumes.

**Proposals** (`plans/proposal_<kind>.json`, `proposal_formal.json`). Rates are in `proposal.py`:
- **Selection:** priced from this data's branch layout. Until generation it is estimated: 579 branches, 142,132 branch tokens, at most 4,794 branch tokens in a row.
- **Branch costs:** priced by their own tokens and query-key pairs on D's measured 16.45 ms per block-row. The model assumes a 2× attention penalty for the explicit mask and a 128-token floor per branch; neither is measured.
- **Training:** DMR1's training-session model on D's measured unit, one seed.

| session | expected | hard cap / session | cumulative ceiling (attempts) | reserve |
| --- | ---: | ---: | ---: | ---: |
| `dms_generate` (driver 21.6 min expected, 53.2 bound) | $1.15 | $2.06 | $3.09 | $1.00 |
| `dms_select` (real 4.5 h + grad 1.1 h; bound 11.0 h) | $7.34 | $14.10 | $21.15 | $1.00 |
| `dms_train` × 2 (14.4 h expected, 27.0 h bound each) | $33.42 | $66.10 | $89.23 | $1.00 |
| **total** | **$41.91** | **$82.26** | **$113.47** | **$3.00** |

- **Hard caps plus reserves:** $85.26. This total replaces last round's $52.12; last round's $41.50 was the running cost alone, without the reserves.
- **Cumulative ceilings plus reserves:** $116.47.
- **Project cap raise needed:** **$68.90** for one attempt of each session at its hard cap, or **$100.11** to cover every kind's cumulative retry ceiling. The $166.40 balance covers both. No top-up is needed.
- **Generation alone:** $3.09 ceiling + $1 reserve = **$4.09**. This fits the current $16.36 remainder, so no cap raise is needed for it.

**Memory** (estimates; the first selection session records torch's peak each round):

| session | estimate (GiB) | what it is made of |
| --- | ---: | --- |
| real search | 14.7 | teacher 7.49; row block inputs (36 blocks) 1.41; worst row's branch inputs 0.82; capture and suffix keys/values 2 × 1.12; head chunks 1.16; one block 0.6; workspace 1 |
| gradient search | 14.2 | same, with checkpointed inputs, the row's keys/values held through the backward, and one block's recompute and gradient 1.2 |
| training | 39.39 measured | D's peak, same geometry and chain |

P1's 14.8 GiB is not used: it was a different computation.

**Storage.**
- **Live inventory:** read only, 2026-12-03T10:20Z, [`storage/inventory_2026-12-03T1020Z.json`](../../../../logs/stages/stage-1/depth_margin_selection/storage/inventory_2026-12-03T1020Z.json):
  - relay headroom **36.44 GiB** with 51.13 GiB held. That is 0.46 GiB less than on 12-02: eight session bundles were added and no weights;
  - dev box **34.17 GiB** free, on a shared disk.
- **Clause 2.5:** no weight object meets the standing rule. Every one is held by a registry protection or an explicit maintainer keep:
  - relay: the V2-D, V2-M and v1-new finals, the v1-new init, D's init, the two permanent controls, the stage-0 finalist and the 0.6B init/baseline;
  - dev box: D's final, the SOB1 width and FFN+attention finals and inits, and TPI1's statistics and init.
- **What each training session needs:** **39.99 GiB** (two 19.50 GiB save points + 1 GiB margin; it ends holding the 7.47 GiB final and a 0.13 GiB archive).

| stage (option A) | relay headroom → need (margin) | dev box free after |
| --- | --- | --- |
| relocate V2-D final (7.465 GiB) and v1-new init (4.108 GiB) to the dev box; retire 21 rebuildable session bundles (1.178 GiB) | 36.44 → 49.19 | 22.59 |
| generation | 49.19 → 0.06 | 21.59 |
| selection: both inits on the relay | 49.13 → 8.53 (40.60) | 21.09 |
| training `depth_margin_grad` (both inits held) | 41.60 → 40.05 (**1.55**) | 19.59 |
| its final to the dev box, relay copy relocated | — | 12.13 |
| training `depth_margin_real` | 41.42 → 40.05 (**1.36**) | 10.63 |
| its final to the dev box | — | **3.16** |

**Option C** buys ≥ 14 GiB of relay storage instead. It fits with a minimum relay margin of 2.61 GiB and a minimum dev-box free of 14.74 GiB, and relocates nothing earlier.

**With no decision,** the first training is 11.39 GiB short. The relay gate would refuse it at $0.

Every stage is in [`plans/storage_plan.json`](../../../../logs/stages/stage-1/depth_margin_selection/plans/storage_plan.json).

## 6. Data generation first: what it needs, what it costs, when it stops

- **Authorization needed:**
  - a grant for `dms_generate` only (`launch.py grant --kind dms_generate`), with a ceiling of $3.09 and a $1.00 reserve inside the current cap;
  - then issue → commit → launch, per the mechanism.
- **Cost:** expected $1.15; hard cap $2.06 per session; $3.09 over all attempts.
- **It ends when:**
  - every request of round 1 is sealed (`MARKER:ALL_DONE`);
  - or the hard deadline or watchdog ends it at the cap; the secured shards are kept, and a second attempt resumes inside the remaining ceiling;
  - or a deterministic failure repeats (never retried unchanged);
  - or the ceiling is spent. Then it stops and reports.
- **After it, at $0 on the dev box:**
  - `freeze.py apply` verifies every shard and classifies every sample;
  - it records every attempt and builds the QA negatives that waited for a derived positive;
  - it writes the candidate frozen set with its coverage.
  - Then: the round-2 requests (2 math turns), a re-priced selection from the real layout, and the contract for approval.
- **Never:** no verdict is reached on the pod, no turn is dropped, and no output is chosen by length or log-probability.

## 7. Decisions owed

1. **Generation:** grant `dms_generate` alone ($3.09 ceiling + $1.00 reserve, inside the current cap). Then decide the selection and training only after the frozen set exists and the selection is re-priced.
2. **Tool positives:** whether the 44 tool turns' original responses count as positives. Their episodes are admitted, but no gold decides their content. This round leaves it `null`, so they are not ready.
3. **The 26 unresolved turns:**
   - define further evidence, for example for Toucan calls whose arguments are derived (coordinates, hours);
   - or approve a generation-based negative for the 8 tool answers;
   - or keep them unresolved. With them unresolved, the formal entry stays closed, since every turn must be ready.
4. **Mechanisms and contrasts:**
   - accept or drop the type-mismatched answer-span distractors;
   - accept `request_entity` / `request_value`;
   - accept the 18 terminal-only plans (the proposed rule: keep them, report J by contrast, and claim no process signal from them);
   - accept `original_wrong` (two independent samples) as a pair.
5. **The QA reading** (10 correct, 8 wrong, 3 unverifiable), including the four changes to last round's reading.
6. **The project cap:** +$68.90 (hard caps plus reserves, one attempt each) or +$100.11 (every kind's retry ceiling plus reserves). The selection's share is re-priced after generation.
7. **Storage:**
   - option A: relocate the V2-D final and the v1-new init to the dev box, confirm the bundle rule for 21 session bundles, and relocate each DMS final after its session;
   - option C: buy ≥ 14 GiB.
   - Option A leaves 3.16 GiB free on the shared dev box at the end.
8. **The finals' placement:** the dev box (proposed) or kept on the relay. Keeping them on the relay needs about 7.6 GiB more per finished arm.
