# Stage 3: stage-level decision records

Entries no single experiment of the stage owns.

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 3821-3829 -->
## 2026-08-03 — Checkpoint retention is trajectory-driven, and weights never go to the relay

- **Context:** Experiment 1 ran `keep_last: 1`, so no arm has an intermediate checkpoint or a within-run held-out-NLL trajectory — which is exactly what phase 3 needs to locate where deterioration begins. Checkpointing every eval point fixes that but costs 4.3 GB per point (2.3 GB weights + 2.0 GB optimizer state), 39 GB per arm, 310 GB across eight arms. The relay is at its private-LFS limit and the approved history squash has not run.
- **Decision:** every eval point keeps **metrics and generations**; only decision-relevant steps keep **weights** — final, best validation CE, best held-out NLL, and the two steps bracketing the onset of sustained deterioration (two consecutive rises, not one up-tick, against a 0.489-nat between-seed spread). Optimizer state is dropped from everything but the latest checkpoint. `scripts/pod/retain_checkpoints.py` derives the keep set from the run's own log, hashes what survives before deleting anything, and refuses to prune the final step. **The dev box is the primary store** (117 GB free, ~73 GB needed); only small files go to the relay. Held-out NLL is scored by the orchestrator per checkpoint and merged from `holdout_trajectory.jsonl` — **not** added to the training loop, because that would change the trainer that produced the control.
- **Alternatives considered:** keeping every checkpoint (rejected on storage); keeping only the final one as Experiment 1 did (rejected — it is the defect being fixed); running the approved relay squash to make room for weights (**deferred**: it is destructive on a shared store, it is not a prerequisite now that weights live on the dev box, and it will be confirmed on its own rather than folded into a launch).
- **Expected upside:** the complete NLL and validation-CE trajectories are reconstructable for every arm, all important checkpoints remain comparable, and nothing required is ever left only on a paid pod.
- **Risks:** the onset definition is a choice; the raw trajectory is retained so a different definition can be applied later without re-running anything. If a phase-3 arm deteriorates outside the eval grid, the bracket is only as tight as the 127-step spacing.
- **Revisit when:** phase 3 needs finer resolution than 127 steps, or the relay regains capacity.

<!-- logs/budget/decisions.md lines 3848-3856 -->
## 2026-08-03 — GSM8K scoring: boxed-or-explicit-marker, and degeneration is never correct

- **Context:** Experiment 1 scored GSM8K with `behavior.final_number`, the last number anywhere in the answer. That credits a number inside a `<tool_call>` payload on a task with no tool schema, credits prose that never states a conclusion, and lets a repetition loop containing the gold value score as correct — so degeneration could raise exact match.
- **Decision:** `aadistill.evaluation.strict_answer` becomes the scoring rule. Prefer the last brace-balanced `\boxed{...}`; otherwise require an explicit standalone `Final Answer:` / `Answer:` marker; strip `<tool_call>` payloads before reading anything; no valid final answer is **incorrect**, never "fall back to the last number"; and a protocol-invalid or degenerate generation is incorrect regardless of content. Natural termination and protocol validity are returned as separate fields and are never folded into correctness.
- **Alternatives considered:** keeping last-number extraction with a tool-call filter only (rejected: it still credits answers that state no conclusion); an LLM judge (rejected: cost, non-determinism, and P5 wants a re-derivable scorer).
- **Expected upside:** "the model learned to terminate" can no longer be reported as "the model learned to reason" — the distinction Experiment 2 exists to make.
- **Risks:** the rule is stricter than most published GSM8K harnesses, so absolute EM here is not comparable to external numbers; that is stated wherever the metric appears. Re-scoring all 25 Experiment 1 arms offline moved only two arms by one sample each, so no historical conclusion changes.
- **Revisit when:** a student produces enough correct answers that extraction-path share (`boxed` vs `marker`) starts to matter for the comparison.

<!-- logs/budget/decisions.md lines 3857-3898 -->
## 2026-08-03 — Evaluation protocol for the student line: effective context, degeneration, and one rendering

- **Context:** the first uncapped wave under P18 cost over an hour for a single
  76-prompt checkpoint and did not finish. Three separate defects were behind it
  and behind several silently wrong numbers, all found only by looking at
  artifacts rather than at metrics.
- **Decisions, now standing for every evaluation of this student line:**
  1. **Effective context is derived from the trained `block_len` (8,192)**, not
     the architectural `max_position_embeddings` (262,144) inherited from the
     Qwen3 geometry. The student has never seen a position past 8,192; running to
     262k spends ~97% of the compute measuring an out-of-distribution regime.
     The derivation is written into every summary and every per-sample record,
     and results from this path must never be described as a 262K-context
     evaluation. Zero context-limit hits at 8,192 confirm nothing is truncated.
  2. **A third degeneration signal — rambling** — catches output that keeps
     minting new tokens while re-treading phrasing, which the cycle and
     token-novelty signals both miss. Measured as the fraction of trailing-window
     8-grams unseen earlier in the same generation, held to a 2,048-token floor
     so a long-but-progressing answer is never cut for being long. **Thresholds
     are fixed constants applied identically to every checkpoint** — a per-arm
     detector would make arms incomparable.
  3. **One rendering rule:** a system message is mandatory, but a sample's own
     system prompt is *preserved* and the project default injected only when
     absent — the rule the corpus was generated under. Injecting unconditionally
     put two `<|im_start|>system` turns into 6 of 76 behaviour prompts.
- **Made mechanical, not asserted:** `scripts/evaluation/audit_prompt_rendering.py`
  checks the template hash against the corpus manifest and verifies every prompt
  in every suite (one system turn, correct system source, tools rendered, ends at
  the assistant generation prompt with `<think>` open, no assistant leakage).
  Tests pin the rambling detector and the rendering rules.
- **Cost of finding these late:** every behaviour number computed before the
  rendering fix was discarded and recomputed, and GSM8K exact match was not
  computed at all until the axis values were inspected — `score_sample` credits
  it only from a precomputed `gsm8k_answer` field the slice builder had omitted.
- **Risks:** the 8,192 effective context is a *deliberate* narrowing of P18's
  "actual supported context". It is correct for a student trained only on 8,192
  blocks and must be revisited if a future student trains on longer blocks or if
  long-context behaviour becomes the object of measurement.
- **Revisit when:** block length changes, or a checkpoint starts producing
  legitimately long answers that the rambling floor would clip.


<!-- logs/budget/decisions.md lines 3937-3990 -->
## 2026-08-01 (maintainer) — Experiment order: teacher-answer scaling first, on a neutral mixture; data mixing and curriculum come after

- **Context:** the plan folded three questions into one run. Corpus v2 was
  generated under a capability-gap-weighted mixture (`gsm8k` 22% / `rag_evidence`
  20% / `openmath` 17% / `code` 16% / `tool_calling` 15% / `multihop_qa` 10%,
  declared in supervised tokens), and the ladder was cut to that mixture, so the
  first training matrix would have measured data quantity *through* a designed
  composition. A difficulty **curriculum** was queued as a later experiment, but
  the difficulty-weighted **mixture** was already inside the first one.
- **Decision (maintainer):** *"At this stage, we should avoid introducing
  unnecessary variables. Currently, we are only comparing whether Student's
  behavioral recovery exhibits a scaling law. Data mixing and course learning
  will be considered later."* Concretely:
  1. **Experiment 1 — scaling on teacher-generated answers.** The single question
     is whether behavioural recovery scales with supervised-token count. The only
     variable is token count.
  2. **Composition is held constant across rungs and neutral**: uniform six-way
     token shares (16.67% each). Constant because a drifting composition would
     confound size with mixture; uniform because any weighting is itself a
     data-mixing decision, and that is a later experiment.
  3. **Experiment 2 — data mixing.** The capability-gap weighting is not
     withdrawn, only deferred to the experiment that can actually test it.
  4. **Experiment 3 — difficulty curriculum**, ordering samples by teacher
     candidate disagreement. Unchanged in design, still last.
- **Cost of the correction: $0.** The mixture is a parameter of the *ladder cut*,
  not a property of the generated data, so the corpus is untouched. The ladder
  was re-cut on CPU and **all six rungs are reachable at uniform shares**:
  216 / 380 / 682 / 1,174 / 1,944 / 2,941 blocks for 0.25M → 5.50M supervised
  tokens, realized within **0.3 pp** of uniform at the smallest rung and
  **0.03 pp** at the top. The weighted cut is kept for Experiment 2.
- **What it costs elsewhere, measured:**
  * **+6.2% training compute** — 7,337 blocks/epoch against the weighted cut's
    6,907, because uniform raises the share of the badly-packing `tool_calling`
    type from 15% to 16.7%. The 24-run matrix goes from ~$49 to ~**$52**, plus
    ~$5 of evals, against the $60 cap.
  * **The saturation headroom largely disappears.** Under uniform the corpus
    supports at most **6.08M** supervised tokens (bound by `multihop_qa`'s
    1,012,726 post-packing tokens), against 10.8M under the weighted cut. Rungs
    above ~6M would require either more `multihop_qa`/`tool_calling` generation
    or a non-uniform mixture — i.e. Experiment 2.
- **Neutral at the cut, not at the source.** The prompt counts the corpus was
  *generated* from were themselves chosen from the capability gaps (1,700 gsm8k,
  900 openmath, 1,200 code, 2,600 tool, 4,100 rag, 1,074 multihop). Uniform
  cutting can only rebalance what exists: `code` contributes 16.7% from a 3.48M
  pool while `multihop_qa` contributes the same 16.7% from 1.01M. This is a
  limitation of the experiment, not a property removed by the re-cut.
- **Alternatives considered:** keep the weighted mixture for Experiment 1 —
  rejected by the maintainer as an unnecessary variable; cut `tool_calling` to
  reduce padding — rejected, that is a mixing decision too, and it was already
  rejected on cost grounds earlier today.
- **Revisit when:** Experiment 1 reports a curve. If behavioural recovery does
  not scale on a neutral mixture, mixing and curriculum are the next levers to
  test — in that order.

<!-- logs/budget/decisions.md lines 4050-4059 -->
## 2026-07-28 (later) — Format competence is Stage 3's *exit gate*, because in Stage 4/5 the student is the data source

- **Context:** Maintainer, refining the metric decision below: benchmarks are gated on format compatibility, **but in Stages 4/5 the student generates the answers**, so behavioural/format matching has to be finished *in Stage 3*. This is stronger than what the previous record said and supersedes its framing of the gate.
- **Why it is stronger:** the earlier record treated format competence as the condition for a *metric* (benchmarks) to be meaningful. It is really the condition for the *stage* to be meaningful. In Stage 4 the student is not being measured, it is producing the training data. Below a format threshold the rollout corpus is mostly parse failures, and every downstream label — verifier verdict, preference pair, reward — encodes "did this parse" rather than "was this good". The project already recorded (2026-07-26) that Stage 4 inherits and amplifies Stage 3's defects; this is that principle made into a gate.
- **Decision:** (1) **Stage 3 does not exit until the student's generation format is good enough for its output to be usable as Stage 4 input.** (2) The gate is expressed on `eval_behavior_v0`'s form metrics — `format_ok`, `think_closed`, `empty_answer` — measured with **≥2 seeds** like any behaviour claim. (3) The *same* threshold gates real benchmarks, which is not a coincidence: both require the model to emit a parseable answer. (4) The exact number is set from Stage 4's measured economics when a checkpoint first approaches it, not fixed in advance.
- **The threshold is derivable, not arbitrary.** Preference learning needs ≥2 parseable candidates per prompt. At n=4 and independent parsing: `format_ok` 0.22 → only **21%** of prompts yield a usable pair (≈5× the generation budget wasted); 0.60 → 82%; 0.80 → 97%. **That calculation is optimistic**, because independence is false — this project *measured* format failures to be correlated across a model's samples (the 0.1290 noise floor was ~28 prompts flipping together). Correlated failure pushes the usable fraction toward `format_ok` itself, so the real gate should sit above what the binomial suggests.
- **Current standing against it:** baseline `s2v1_from_init@2700` reaches `format_ok` **0.2237** / `empty_answer` 0.1711 — comfortably below any usable gate, i.e. **Stage 3 is not currently exitable**. The `all_no_think` treatment arm reached `format_ok` **0.2500** / `empty_answer` **0.0000** at 1000 steps, already past the full-length baseline at 37% of the steps, which makes the CE/KD conflict fix directly relevant to whether Stage 3 can reach its exit gate at all.
- **Alternatives considered:** enter Stage 4 anyway and filter unparseable rollouts — rejected: filtering does not fix the *selection bias*, since the prompts whose rollouts parse are systematically the easy ones, so the on-policy corpus would be skewed toward what the student already does well; gate on the composite behaviour score — rejected: it mixes in axes (math, grounding) that are about capability rather than usability, and its noise floor is 0.1290.
- **Revisit when:** a Stage 3 checkpoint approaches the gate — that is when the number gets set, from the rollout accept rate actually measured in a small Stage 4 pilot rather than from the binomial estimate above.

<!-- logs/budget/decisions.md lines 4060-4076 -->
## 2026-07-28 (later) — Metrics are chosen by resolving power, not by stage number

- **Context:** Maintainer question — should evaluation metrics differ across stages (NLL at 1/2, behavior at 3/4, real benchmarks at 4/5)? Yes, they should differ, but stage number is a *proxy* for the property that actually decides it, and this session produced three measurements that make the real property concrete.
- **The rule:** a metric belongs in a stage iff it is **off its floor**, **off its ceiling**, and its **noise floor is smaller than the effect being chased**. Stage number correlates with these, but only because capability grows; when the two disagree, resolving power wins.
- **Measured violations of each, all 2026-07-28:**
  * **Floor** — `format_ok` at 1000 steps is **0.0132** (1 of 76). A comparison resting on it would be reading rounding. `math` EM has been **0.000 for every student checkpoint ever scored**, while the teacher reaches 0.714: the metric is fine, the student simply cannot attempt it yet.
  * **Ceiling** — `grounding` reaches only **0.562 for the teacher** under the credited-evidence rule. Effort spent moving a student past ~0.56 is spent against a ceiling that is not there.
  * **Noise** — `behavior_score_v0` has a seed-only floor of **0.1290**, while `holdout_v1` NLL is stable to **0.09%**. The packing/`block_len` question was decided by NLL (+2.06% and +2.15%, agreeing to 0.09%) because behavior could not resolve it at all.
- **Decision:**
  1. **NLL is not retired after Stage 2.** It is demoted from headline to guard rail (2026-07-28), but it stays *on* at every stage: it is the cheapest metric available and the only one measured to be stable, so it remains the reliable discriminator when behavior is noise-bound.
  2. **Behavior metrics apply once they are off the floor**, and only with **≥2 seeds per arm**. Report the axes individually; the composite averages six axes of very different reliability and is the thing the noise floor was measured on.
  3. **Every stage additionally carries a targeted diagnostic for the defect it is currently fixing.** This category is new and was forced by evidence: `p(</think>)` moved **0.2907 → 0.9990** under an intervention where NLL moved 0.36% and the behavior composite would have been swamped. Probes are continuous, nearly free on CPU, and aimed at the mechanism, so they resolve what the general ladder cannot.
  4. **Real benchmarks are gated on measured readiness, not on reaching Stage 4/5.** At `format_ok` 0.22 a benchmark score largely measures parse failure rather than capability. *Sharpened the same day (see the exit-gate record above): that same threshold is **Stage 3's exit gate**, because in Stage 4/5 the student generates the training data, so its format competence bounds the usability of everything downstream — not just the readability of a score.*
- **Cost gradient, which the rule happens to respect:** probes are ~free (CPU, no generation), NLL is cheap, behavior needs generation *and* ≥2 seeds, benchmarks need generation at scale. Run the cheap ones always; buy the expensive ones when they can resolve something.
- **Alternatives considered:** a fixed metric per stage as asked — rejected as written because it would retire NLL exactly where it proved most reliable, and would keep behavior metrics in stages where they are floored; one composite everywhere — rejected, that is the arrangement whose noise floor made today's ablation unreadable.
- **Revisit when:** a student first produces a non-zero `math` axis, or `format_ok` clears the threshold that gates benchmarks — both are the signals that a metric has moved off its floor and the ladder should step up.

<!-- logs/budget/decisions.md lines 4077-4089 -->
## 2026-07-28 (later) — Streaming is an optimisation that must earn its place; the warm-up loss is an open experimental question

- **Context:** Maintainer, following the stage-boundary correction: (a) which loss the warm-up should use — SFT, KD, or a hybrid — needs experimental evaluation, not assumption; (b) streaming would cost the hashable corpus that P4/P5 rest on; (c) streaming's only goal is to cut wall-clock and cost, so if separated generate-then-train achieves the same result at the lowest cost, that is acceptable; (d) a streamed run's output under the chosen configuration can still be preserved for others to reproduce.
- **Decision:**
  1. **Separated generate-then-train is the default.** Streaming is an optimisation, not a method, and is adopted only if it is *measured* to be cheaper for the same result. No result may depend on it.
  2. **The warm-up loss is an open question**, to be decided by experiment: CE-only (pure SFT), KD-only, and the CE+KD hybrid, compared on the teacher-generated corpus at a fixed budget, ≥2 seeds per arm.
  3. **If streaming is ever used, the generated data is snapshotted to a hashed artifact before it trains anything**, and consumption order is seeded rather than arrival-ordered (see the hazard below). A streamed run that cannot produce its corpus's hash is not a valid experiment.
- **The loss question cannot be answered on the current corpus, and that is not a scheduling detail.** The CE/KD conflict measured on 2026-07-28 is an **artifact of off-manifold targets**: the teacher is teacher-forced through an empty-think block it would never produce, so at `</think>` CE and KD point in opposite directions and the hybrid is internally contradictory. On *teacher-generated* targets the teacher is on its own manifold and the two objectives should agree, which changes what "hybrid" even means. A loss comparison run on the current mixture would therefore **not transfer** to the warm-up corpus. Run it on the corpus it is meant to inform.
- **The real streaming hazard is arrival order, not content.** Because the teacher is **frozen** and generation is teacher-only — not conditioned on the student — the generated content is a deterministic function of (teacher, revision, prompts, decoding config, seed). Streaming does not make the *data* irreproducible the way on-policy streaming would. What it breaks is **order**: consuming blocks as they are produced makes the training order a function of GPU scheduling and wall-clock, and this project's resume contract is that *block order is a pure function of (seed, epoch)* (`src/aadistill/train.py`). That would break silently — a resumed run would not reproduce an uninterrupted one, and nothing would report an error. Buffering with a seeded consumption order removes the hazard without giving up the overlap.
- **Alternatives considered:** stream and accept irreproducibility for speed — rejected, and the maintainer's framing already rejects it: the wall-clock saving is not worth the property every comparison rests on; snapshot *after* training from an in-memory log — rejected as strictly worse than snapshotting before, since a crash loses the corpus that explains the checkpoint; decide the loss from theory — rejected, that is what P14 exists to prevent.
- **Risks:** the loss comparison is 3 conditions × ≥2 seeds = 6 runs, which is expensive; it may need to ride on the same corpus build to be affordable, and a cheaper 2-condition version (hybrid vs the best single) may be the practical first cut.
- **Revisit when:** the warm-up corpus exists and its generation cost is measured — that number decides whether streaming is worth designing at all.

<!-- logs/budget/decisions.md lines 4129-4155 -->
## 2026-07-28 — Stage 3 warm-up trains the teacher's *unfiltered* top-n distribution; correctness selection moves to Stage 4/5

> **Status: mixed — read the two halves differently** (maintainer, 2026-07-28:
> "this is just an idea; more specific details need to be verified through
> experiments").
> **Decided (a staging/policy choice, not an empirical claim):** correctness
> selection — verifiers, reward models, environment validation, gold-key
> comparison — belongs to Stage 4/5, per AGENTS.md 4.6. This is where the
> project chooses to put that machinery.
> **Hypothesis, unmeasured:** that an unfiltered corpus produces a *better
> student* than a filtered one. No run has compared them. The supporting
> arguments below (coverage, sequence-level KD, selection bias) are reasons to
> try it, not evidence that it works.
> The 58.3% truncation figure is measured; the inference that training on those
> traces would harm termination is not.

- **Context:** Maintainer directive. For the Stage 3 SFT warm-up, keep the top-n teacher generations **regardless of correctness**, so the corpus covers the teacher's answer distribution. Answer-detection models, environment validation and gold-key comparison are introduced only in Stage 4/5, to select correct candidates out of that pool. This reverses the correctness gate the 2026-07-27 proposal had put on the corpus build.
- **Decision:** (1) The Stage 3 warm-up corpus keeps **all n sampled candidates per prompt, unfiltered for correctness**. (2) **Hygiene filtering stays** and is not correctness filtering: empty, non-terminating, cap-truncated and repetition-collapsed generations are artifacts, not samples from the teacher's distribution. (3) On the five verifiable `(group, source)` pairs, the verdict is **computed and stored as metadata but not acted on** — free, since the gold keys already exist and verification is CPU-only. (4) Correctness-based selection, verifiers, reward models and environment validation are Stage 4/5, per AGENTS.md 4.6.
- **Why this is right, not just cheaper:**
  - **The measured Stage 3 deficit is protocol, not correctness.** The student emits `</think>` on 49–63 of 76 prompts against the teacher's 88%; `format_ok` 0.22 vs 0.84. Correctness filtering does not address any of that.
  - **A correctness gate would exclude where the need is greatest.** `aadistill.verify.VERIFIABLE` covers only rag_evidence/squad_v2, multihop_qa/hotpot_qa, refusal_uncertainty/squad_v2, code_math/gsm8k and code_math/openmath_instruct_2. `instruction`, `tool_calling`, `short_realtime` and `long_context` have no mechanical key — and `tool_call` (+0.667) and `instruction` are the largest protocol gaps. Gating would shrink the warm-up to the slices that are *not* the problem, or force a judge model into Stage 3.
  - **Distribution matching is the objective.** Sequence-level KD (Kim & Rush, README References) trains the student toward the teacher's generated distribution; conditioning on correctness targets `teacher | correct` instead, which is narrower and biased toward what the teacher finds easy — the selection-bias caveat already recorded from Yuan et al.
- **The hygiene point is load-bearing, with a number:** the teacher hits the 4096 cap on **58.3% of `instruction`** prompts (15.8% overall; measured 2026-07-28). A cap-truncated trace has no closing `</think>` and no final answer, so training on it teaches exactly the non-termination defect this warm-up exists to fix. Either the generation cap rises above 4096 or truncated generations are dropped — and if they are simply dropped, the corpus skews away from `instruction`, which must then be corrected by generating more `instruction` prompts rather than by accepting the skew.
- **Alternatives considered:** Verify-and-select at Stage 3 as originally proposed — rejected for the coverage and objective reasons above; keep only *hygiene-clean and verified* on the five verifiable pairs and unfiltered elsewhere — rejected as the worst of both: it makes the corpus's filtering policy vary by slice, so any per-slice result is confounded by its own selection rule.
- **Risks:** On the two math slices the teacher is 71.4% accurate, so ~29% of those targets teach a wrong final answer. Accepted at Stage 3 because the student's math EM is already 0.000 and the stage's goal is form, but the stored verdicts make the cost measurable rather than assumed. **Open and deliberately unsettled: the value of n.** Generation cost scales linearly with n, while protocol is low-entropy (the teacher closes its think block ~88% of the time on any draw), so n=4 may buy far less than 4× for the measured deficit. The pilot measures protocol-metric gain as a function of n before any bulk spend.
- **Revisit when:** the pilot reports accept-free n-scaling; or Stage 4/5 begins, at which point the stored verdicts become the selection signal this decision defers to.

<!-- logs/budget/decisions.md lines 4181-4188 -->
## 2026-07-28 — KD scope `all` means every *real* position; the packing control is budget-matched on tokens, not on supervision

- **Context:** Wiring `best_fit_blocks` into the trainer for the packing control run exposed two things that had to be settled before spending GPU time. (a) `prediction_mask(mask, "all")` returned `ones_like(...)` — literally every position. Under concatenate-then-cut packing there is no padding, so that was every real position and the four logged runs are correct as recorded. Under best-fit, 3.8% of positions are pad, and full-vocab KD would have been trained against the teacher's distribution over a degenerate pad run, with the pad positions also inflating the KD normalizer. (b) Best-fit packing cannot hold both "tokens processed" and "supervised tokens" fixed against the concat baseline: it truncates the tails of oversized samples and pads the remainder, so the control sees 10,787,265 supervised tokens against the baseline's 11,681,472 (−7.7%) at an identical 44,236,800-token budget.
- **Decision:** (1) `"all"` scope means every **real** position: `best_fit_blocks(return_content_mask=True)` returns a real-token mask that is threaded `build_blocks` → `Trainer` → `prediction_mask`. With no content mask (concat packing) behavior is unchanged, so **no logged run is invalidated and the baseline is not re-run.** (2) The packing knob is a config field, `packing`, defaulting to `"concat"` — the four logged runs' configs stay valid and keep reproducing the path they actually ran. (3) The control run is budget-matched on **tokens processed, optimizer steps, epochs and seed** (P6), and the supervised-token asymmetry is *declared* rather than corrected, because correcting it would require changing the step budget — which is the thing P6 fixes. The asymmetry runs against the treatment (the control trains on less supervision), so it cannot manufacture a win.
- **Alternatives considered:** Pad-token-as-eos and let KD learn it — rejected: it teaches an output the deployment never wants and still inflates the normalizer; block-diagonal attention masking so packed samples cannot see each other — rejected, and separately from this decision (2026-07-28 record): a deployed assistant reads a context holding several unrelated things, so attending across them is the job; raise `block_len` to 4096 so nothing is truncated — rejected: 194 samples still exceed it, it halves the block count at fixed budget, and the teacher-scorecard finding (trace+answer p90 at the 4096 cap) says no block size absorbs the tail — counted truncation is the right handling; split oversized samples across blocks instead of truncating — deferred: it is the right fix if `long_context` regresses, and it is a bigger change than this control should carry.
- **Risks:** The control changes packing *and* `block_len` together, so a positive result does not attribute between them; a third arm would be needed and was not judged worth ~$2.6 before knowing there is an effect at all. `long_context` (group p90 5,195) is truncated hardest and may regress while the corpus average improves.
- **Revisit when:** The control run reports. If it wins, run the attribution arm before treating `block_len` 2048 as the reason; if `long_context` regresses, implement sample splitting.

<!-- logs/budget/decisions.md lines 4245-4255 -->
## 2026-07-28 — Best-fit packing instead of a bigger `block_len`

- **Context:** Option B makes targets ~10× longer, and `pack_blocks` concatenates samples and cuts fixed-length rows, so a 1.5k-token trace is torn across a boundary and its continuation trains as a sequence whose premises are absent. My proposed fix was to grow `block_len` 1024 → 4096, which costs 4× tokens/step (and 4× on the teacher's KD forward) and *still* tears anything longer. Maintainer pointed at the standard solution — fill each fixed-length sequence with whole samples until the next one will not fit, then truncate only what cannot fit at all — and at the literature.
- **Decision:** (1) Adopt **best-fit-decreasing packing** as `aadistill.data.best_fit_blocks`: samples are placed longest-first into the fullest block with room, so no sample is ever split, residual capacity is padded, and padding is never supervised. (2) A sample longer than `block_len` is truncated and **counted** — a rising count is the signal that `block_len` is too small for the corpus, which is a measurement rather than a guess. (3) Packing efficiency and truncation counts go in the run manifest, so the trade is visible per run. (4) `pack_blocks` stays, unchanged, because it is the data path of the four logged runs and removing it would silently reinterpret their history. (5) **`block_len` is now sized from data, not from fear**: the pilot's trace-length p90 sets it, and best-fit packing means it no longer has to cover the tail — 2048 with a small truncation count may beat 4096 with none, and that is now a measurable choice.
- **References:** Ding et al., *Fewer Truncations Improve Language Modeling* (ICML 2024, [arXiv:2404.10830](https://arxiv.org/abs/2404.10830)) — best-fit packing, +4.7% reading comprehension and +16.8% context following from removing unnecessary truncations at equal efficiency; Krell et al., *Efficient Sequence Packing without Cross-contamination* ([arXiv:2107.02027](https://arxiv.org/abs/2107.02027)) — the same problem formalized as bin packing, plus the block-diagonal attention that packing needs to be fully correct.
- **Cross-block attention stays on (maintainer decision, 2026-07-28).** Samples sharing a block attend to each other, which Krell et al. call cross-contamination and remove with block-diagonal masking. Not adopted here: a deployed assistant reads a context window holding several unrelated things — prior turns, retrieved passages, tool output — and its job *is* to attend across that and use only what is relevant. Masking it away trains for a context the model will never see. The counter-argument is recorded so this is revisitable: Krell et al. measure accuracy loss from contamination on classification-style workloads, and if a future eval shows the student answering from a neighbouring sample's content, this flips. No block mask is implemented, so the trainer keeps calling `self.student(ids)` with a plain causal mask.
- **Packing order is randomized, not longest-first (maintainer decision, 2026-07-28).** Best-fit-*decreasing* is what the paper specifies and packs marginally tighter, but sorting by length is itself a distribution change: it groups long samples with long and short with short, so a block's composition correlates with length in a way no real context does. Samples are visited in seeded random order with best-fit placement. **Measured cost on the v1 mixture** (1,600 samples across rag/code_math/refusal/multihop): efficiency 99.20% → 98.60% at `block_len` 1024, 99.54% → 98.36% at 2048, 99.51% → 99.04% at 4096 — i.e. **0.5–1.2 points**, which is a cheap price for training on realistic block composition. The seed keeps it reproducible, as the "(seed, epoch)" rule requires.
- **A finding that falls out of the measurement, independent of option B:** on those four slices the token-length p90 is **1,508** and the max is 2,771, against a `block_len` of **1024**. More than a tenth of those samples do not fit today — under the old concatenate-then-cut they were being torn, silently, in all four logged runs. `block_len` 2048 is indicated before traces are even considered.
- **Alternatives considered:** Grow `block_len` to 4096 and keep concatenate-then-cut — 4× cost per step, still tears the tail, and pays that cost on every sample including the short ones; drop samples that do not fit — throws away the longest traces, which are the ones B is about; one sample per block with padding — no tearing but efficiency collapses toward the mean/max length ratio, roughly 3–5× waste at these length distributions.
- **Revisit when:** The pilot's length distribution lands (sets `block_len`), or cross-block attention masking is implemented — at which point packing efficiency can rise further without changing what the model sees.

<!-- logs/budget/decisions.md lines 4256-4267 -->
## 2026-07-28 — Option B: the student is trained on the teacher's full reasoning traces

- **Context:** With the teacher generating in native thinking mode, the open question was what becomes the training target: (A) the answer only, (B) the full trace, (C) traces on reasoning-heavy slices only. Maintainer decision: **B** — the point of the framework is to obtain a smaller model that *inherits the teacher's reasoning ability* and reasons efficiently, not one that copies its conclusions. My recommendation had been (A) on cost and latency grounds; the directive overrides it, and the reasoning is sound: a student trained only on conclusions cannot learn the derivation, which is most of what a Thinking teacher knows.
- **Decision:** (1) Teacher-generated targets keep the **whole generation** — reasoning trace and answer. Stored per message as `reasoning_content` (the trace) plus `content` (the answer); the Qwen3-Thinking chat template renders exactly that for the final assistant turn, and the existing loss mask spans the whole assistant block, so the trace is supervised without a loader change. (2) The **student's empty-think convention is retired** for this line of work (it came from decision 2026-07-21 and the realtime target); the student will emit `<think>…</think>` like its teacher. (3) Three consequences are accepted, and none of them is optional — see below. (4) **vLLM/SGLang is approved as the generation engine** (pod-only, never in the dev-box lockfile, version pinned in the corpus manifest): under B the corpus is dominated by trace tokens, and HF `generate` is roughly an order of magnitude off the pace. (5) Teacher inference and student training stay **decoupled** for this experiment — see the concurrency note below.
- **Consequences, measured or derived:**
  - **`block_len` must grow from 1024 to ~4096.** `pack_blocks` concatenates samples and cuts fixed-length rows, and "a sample may straddle a block boundary" — each row is an independent sequence with no cross-block attention. At 1024 a 1.5k-token trace is *torn*, and the continuation would be trained without its own opening in context. The pilot's trace-length p90 sets the final value. Cost: tokens/step goes 16×1024 → 16×4096, i.e. **4× compute per step**, and the on-the-fly teacher KD forward scales with it — the training run moves from ~$4–5 to roughly **$16–20** at equal steps, or fewer steps at equal tokens. `micro_blocks` will likely need to drop from 4 to 1–2 for memory.
  - **`eval_behavior_v0`'s 512-token cap becomes wrong for the student.** A trace-trained student blows through it, `think_closed` and `format_ok` collapse, and the score would crater for protocol reasons — precisely the error this project just corrected on the teacher side. The student's cap rises (4096, matching the teacher's), and the reference checkpoints are **re-scored at the same cap** so the comparison stays within one device *and* one cap. Until that happens, the four logged scorecards and any new one are not comparable.
  - **Inference latency grows by roughly the trace length** (~10×/answer). That is a deliberate trade against P10's realtime target: the bet is that a 0.6B model that reasons beats a 0.6B model that guesses, and that trace length can be trained down later. Latency and streaming behaviour become Stage 6 gates rather than assumptions.
- **On running teacher inference and student training concurrently** (maintainer question): technically yes — a vLLM server and a training process coexist on one 46 GB L40S (teacher ~8 GB weights plus KV cache, student training ~10 GB), provided vLLM's `gpu_memory_utilization` is capped so it does not reserve the card. It is **not** adopted here: for an *offline* corpus the artifact is the corpus, and a corpus that changes while training reads it cannot be hashed, resumed or reproduced (P4/P5). The two also contend for the same SMs, so overlap buys wall-clock, not throughput. Where concurrency genuinely belongs is **Stage 4/5 on-policy work**, where the teacher scores or corrects student rollouts and interleaving is the point rather than an optimisation; it is recorded there as the intended architecture.
- **Alternatives considered:** (A) answer-only — cheapest, keeps the latency budget, rejected by the directive as defeating the purpose; (C) hybrid traces on math/multi-hop only — still on the table as a *cost* fallback if the pilot shows trace lengths that make full-corpus B unaffordable, and it is a config choice, not a redesign; keeping `block_len` 1024 and letting traces straddle blocks — rejected: it trains continuations without their premises, which is worse than not training on traces at all; training on traces but evaluating at the old 512 cap — rejected for the reason above.
- **Revisit when:** The pilot returns the trace-length distribution (sets `block_len`, the step budget and the real cost of B), or a trained trace-student's latency turns out to be unusable at the deployment target.

<!-- logs/budget/decisions.md lines 4277-4285 -->
## 2026-07-28 — Headline metric moves from held-out NLL to `behavior_score_v0`; the figure becomes one point per student

- **Context:** Maintainer directive: the README figure should look like the ARC-AGI leaderboard — **one point per model at its current best**, not a list of every checkpoint — and the evaluation should stop being held-out NLL: behavior evaluation now, **real-world test sets later**. The project's own evidence already pointed this way. `holdout_v1` is fineweb-edu web text, and on the start-point ablation it ranked the arms in the *opposite* order to the behavior eval: `s2_blocks_v1` has the best NLL (3.8003) and is the worst-behaved arm, while `s2v1_from_init` is +0.74% on NLL and best on every format axis. A metric that inverts the decision it is supposed to inform is not a headline metric.
- **Decision:** (1) The headline metric is **`behavior_score_v0`** — the unweighted mean of six *credited* mechanical axes over the 76 held-out `eval_behavior_v0` prompts: `format_ok` (n=76), `fluency` (76), `grounding` (16), `refusal` (12), `tool_call` (12), `math` (7). Implemented as `src/aadistill/behavior.py::behavior_score`, computed from the stored per-sample rows, no LLM judge, free and re-derivable from any scorecard. (2) **`fluency` credits only non-empty, non-echoed answers**, scoring each as `1 − rep_3gram`. This is load-bearing: a naive `1 − rep_3gram` term *rewards silence*, and s1@660 — which answers nothing on 61% of prompts — would have outranked every later checkpoint on it. (3) **Held-out NLL is demoted to a guard rail** with the existing ±1% band: a large drop is an abort signal, but it is no longer what any decision optimizes. It stays in the README run table. (4) The figure shows **one point per student at its current best**, with the previous best as a faded dot and an arrow, the teacher as a size line, and x = parameters standing in for inference cost until Stage 6 measures latency and memory. (5) **A reference with no measurement never gets a plotted y** — the teacher has never been run on this eval, so it appears as a size line labelled "not yet scored"; measuring it is part of the approved-pending pilot. (6) **Real-world suites replace the composite as the headline** once the student can attempt them meaningfully; candidates (IFEval, GSM8K, MMLU, BFCL) are named but *not chosen* — that needs a harness decision (a standard harness is a heavy dependency, P12) and a GPU budget, and comes as its own proposal. (7) Scores recorded at this decision: s1@660 **12.9%**, `s2_blocks_v1` **8.9%**, `s2v1_from_s1` **9.5%**, `s2v1_from_init` **20.2%**.
- **Alternatives considered:** Keep NLL as the headline — rejected: it is nearly blind to chat format, grounding, refusal and tool-call validity, which is where these students actually fail, and it inverted the ablation ranking; pick a single existing metric such as `format_ok` — too narrow, and it would ignore grounding and tool use entirely; weight the axes — rejected: there is no evidence for any weighting yet, and an unweighted mean is the version a reader can take apart; an LLM-judge score — rejected on 2026-07-27 (per-gate cost, not reproducible from stored artifacts); jump straight to real-world suites — a 0.6B student that emits a parseable tool call on 3/12 prompts would score at the floor on all of them, producing no gradient for decisions.
- **Expected upside:** Decisions get made on the axis the project actually cares about (P10), the figure answers "where does this model stand and how far is the teacher" in one look, and the metric has a clear succession plan instead of being defended past its usefulness.
- **Risks:** **The composite is project-defined and is not comparable to any external benchmark** — it must never be presented as a standard score, and the README states its construction. Per-axis n is small (7–76), so only large moves are evidence. Mechanical scorers measure form and grounding, not helpfulness: a model can score well and still be useless, which makes a high score weak evidence and a low score strong evidence. Averaging six axes of unequal n hides which axis moved — the per-axis numbers stay in the scorecards and must be read for any real verdict. The teacher ceiling is unmeasured, so "how far is there to go" currently has no number. Changing the headline mid-project makes older logs read NLL-first; they are left as written, with NLL kept in the table so the two are never confused.
- **Revisit when:** The teacher is scored on this eval (pilot, ~$2 — gives the ceiling), the prompt set is expanded (`eval_behavior_v1` halves the noise floor), or the student clears the floor on a real suite — at which point the headline moves again and this composite retires to a diagnostic.

<!-- logs/budget/decisions.md lines 4310-4318 -->
## 2026-07-28 — Next Stage 3 supplementary experiment: top-n sampled, verified-correct teacher targets

- **Context:** Two maintainer directives on 2026-07-28. (a) The work is **the next supplementary experiment in Stage 3** — a student-recovery run (AGENTS.md 4.5) from `s2v1_from_init@2700` on rewritten targets; the corpus build is a Stage 2 *prerequisite of that experiment*, not an experiment in its own right, and nothing here advances the pipeline past Stage 3. (b) The targets must be **teacher-generated *and* correct**, produced by **sampling n candidates per prompt and selecting a verified-correct one** (top-n / rejection sampling) rather than by a single greedy pass. The 2026-07-27 proposal draft accepted a teacher answer unless it failed a *grounding* filter (gold-span containment for `rag_evidence`/`multihop_qa`, "did not answer" for `refusal_uncertainty`) — a well-formed but wrong answer would have been accepted, and the two slices with an exact correctness key (gsm8k, OpenMathInstruct-2) were deliberately excluded on the grounds that we did not want to "launder verifiable references through the teacher". The behavior scorecard makes the cost of that exclusion concrete: gsm8k `answer_em_credited` is **0.000 on all four logged arms** (n=12).
- **Decision:** (1) A v1 target is replaced **only** by a teacher answer that passes a mechanical correctness check against a gold key; every other sample keeps its v1 public target, unchanged, tagged `target_source: v1_public`. Rejected generations are logged with a reason and never become targets. (2) **The v1 target is the gold key** — the v1 builders already wrote the reference answer as the assistant message, so verification needs no schema change and reuses `src/aadistill/behavior.py` (`contains_gold`, `is_refusal`, `final_number`) plus a ~6-line `boxed_answer()` helper. (3) Verification *admits* the math slices rather than excluding them: gsm8k (7,149, final-number EM) and OpenMathInstruct-2 (4,344, boxed-answer match) join `rag_evidence` (9,635), `multihop_qa` (1,074) and `refusal_uncertainty` (7,605) — 29,807 candidate targets, 46% of the v1 train split. Verification is precisely what prevents laundering. (4) Slices with **no mechanical key stay out** — `instruction`, `short_realtime` (would need a judge, rejected 2026-07-27), mbpp/magicoder (would need sandboxed test execution), `tool_calling` (gold is already schema-valid), `long_context` (no targets). (5) **Generation is top-n, not greedy:** `n = 4` candidates per prompt — candidate 0 greedy, candidates 1–3 sampled (temp 0.7, top_p 0.95, per-candidate seeds logged) — every candidate verified independently, one target selected. Sampling rather than beam search, because near-duplicate beams cost n× without raising accept@n. **Selection rule:** the greedy answer if it verified, else the **median-length** correct candidate (tie-break: lowest candidate index). Explicitly *not* "shortest correct", which on the math slices selects answers that skip the derivation (`The answer is 42.`) and would train the student to state answers without working them out; the pilot's length distributions confirm the rule before the bulk run. All n candidates and their verdicts are written to a sidecar file so the selection can be re-derived without regenerating. (6) A **top-n pilot comes first**: 1,000 prompts × n=4 + the teacher's own `eval_behavior_v0` scorecard, **~$2**, gating the bulk spend. It reports **accept@1 and accept@n** per slice — the gap is what the extra sampling buys — plus reject-reason histograms and correct-candidate length distributions. Slice gates: accept@n < 0.5 → no bulk rewrite without an explicit decision; < 0.2 → dropped; accept@n ≈ accept@1 → drop top-n and run the cheap greedy path. (7) **The generation engine is a pilot output, not a prior choice:** vLLM shares prefill across the n samples ($6–11 vs $24–44 for HF `num_return_sequences`), but it is a heavy GPU-only dependency needing P12 approval, pod-only, never in the dev-box lockfile. (8) Per-slice **accept rates are reported next to the result** — a behavior gain on a corpus where 40% of targets were rewritten is a different claim from one where 90% were. Revised proposal: `logs/proposals/2026-07-27_stage2_teacher_generated_answers.md`.
- **Alternatives considered:** Grounding filters only (the previous draft) — rejected by the directive: it trains on answers that are well-formed and wrong; a single greedy pass with a bounded retry — superseded by directive (b); **ship every correct candidate as its own training sample** (n-fold augmentation) — rejected: it resizes groups by the teacher's own competence, breaking mixture balance and like-for-like comparison with v1, and amplifies selection bias instead of reducing it; beam search instead of sampling — rejected (near-duplicates, no accept@n gain); "shortest correct" selection — rejected (strips derivations on the math slices); drop rejected samples instead of keeping the public target — rejected for now: uneven group shrinkage, same comparability problem (revisit if the pilot shows a bimodal-corpus effect); an LLM judge to extend correctness to the chat groups — rejected (2026-07-27 eval decision: per-gate cost, not reproducible from stored artifacts).
- **Expected upside:** The corpus can only teach the teacher's *answering behavior where that behavior is verifiably right* (rejection-sampled sequence-level KD, the STaR/RFT filter applied to a teacher). Top-n attacks the main weakness of the correctness gate directly: accept@n > accept@1 means fewer items fall back to public targets, so the corpus is less bimodal and the selection bias smaller. It also opens the one axis where every arm scores zero — gsm8k EM — which grounding-only filtering could not have touched. And ~$2 of pilot decides an $12–50 build instead of guessing at it.
- **Risks:** **Selection bias** — teacher style appears only where the teacher was right, i.e. on easier items, so the student may learn "teacher voice on easy questions, annotator voice on hard ones"; reduced but not removed by top-n, measurable after the fact via `target_source` and a difficulty proxy. **The selection rule has teeth**: choosing among n correct candidates can corrupt the training signal (the shortest-correct trap above). **Sampled targets are sloppier than greedy** — verification filters wrongness, not bad writing, which is why greedy wins whenever it verifies. The keys are proxies: span containment is not truthfulness, and final-number EM does not check the reasoning that produced it. The empty-think prefill may itself be what costs the teacher its math accuracy — the pilot measures this before bulk spend, and the fallback (allow thinking, strip it from the target, ~10× generation cost, ~40× under top-n) is a decision, not a silent default. vLLM would change the reproducibility story for generation (pinned version logged in the corpus manifest). Cost rises from $6–9 to **$12–22 (vLLM) / $30–50 (HF top-n)** end to end.
- **Revisit when:** The pilot returns accept@1/accept@n and the candidate-length distributions (they decide slice scope, the selection rule, the engine, and whether top-n earns its cost at all), a mechanical correctness key becomes available for the chat groups, or sandboxed test execution makes the code slices eligible.

<!-- logs/budget/decisions.md lines 4319-4327 -->
## 2026-07-27 — Start-point ablation verdict: retire the warm-up ladder; Stage 3 recovery becomes single-stage

- **Context:** `s2_blocks_v1` (holdout 3.8003) reached its quality through a three-leg lineage — init → s1 (660 steps, FFN+norm, mixture v0) → A/B arm B (660 steps, v0 epochs 3–4, attention unfrozen) → 2700 steps on mixture v1 — whose middle leg was *known* to have been overfitting a spent corpus. The pre-registered ablation (`logs/proposals/2026-07-27_stage3_start_point_ablation.md`) re-ran the identical final leg from two other start points at the same budget and seed. Results (1× L40S, $5.82, both arms verified): A1 `from_s1` **3.8067** (+0.17% vs A0, 3360 total steps), A2 `from_init` **3.8285** (+0.74%, 2700 total steps). Full log: `logs/experiments/2026-07-27_stage3_start_point_ablation.md`.
- **Decision:** (1) **Rule 1 fires** — the arm-B leg was neutral; stop chaining recovery runs through checkpoints that have exhausted their mixture. (2) **Rule 4 fires** — the FFN-first warm-up ladder is **unnecessary at this data scale** and is retired for this architecture. The canonical Stage 3 recovery run is now **single-stage from the Stage 1 init**: `configs/stage3_s2v1_from_init.json`, 2700 steps, attention-unfrozen freeze set, seed 20260726. (3) `s2v1_from_init@2700` becomes the **default branch point** for the next recovery experiment, even though `s2_blocks_v1` retains the best holdout NLL by 0.74%: on `eval_behavior_v0` the single-stage arm is best on every format axis (`format_ok` 0.224 vs 0.066, `think_closed` 0.605 vs 0.316, `empty_answer` 0.171 vs 0.382), is the only arm emitting parseable tool calls (0.250 vs 0.000), and has the best credited grounding (0.333 vs 0.000) — while costing a third less to produce. (4) No README Optim record entry (maintainer approval still pending).
- **Alternatives considered:** Keep the ladder because A0 holds the best holdout — rejected: +0.74% is inside the pre-registered band, and the behavior evidence points the other way across four independent metrics; adopt A1 as the compromise — rejected: it keeps a leg that measured as neutral, and is behaviorally worse than A2; re-tune lr/warmup for a from-init run before deciding — deferred: that is a separate question (A2 was deliberately run under the ladder's own hyperparameters), and A2 already clears the bar without it.
- **Expected upside:** One config instead of three, 33% fewer optimizer steps per recovery iteration, a whole GPU session saved per experiment, and no lineage confound in future comparisons. P1: this deletes machinery rather than adding it.
- **Risks:** One run per arm, no variance estimate — the 1% band is still a judgment call and A2's +0.74% is inside the band but not obviously inside noise. The behavior comparison was not pre-registered and n=76 (a 0.08 delta is ~6 prompts). A2 tested single-stage *under the ladder's hyperparameters*, so nothing here bounds what a from-init-tuned run could reach. If a future architecture or a much smaller mixture reintroduces a cold-start problem, the ladder may need to come back.
- **Revisit when:** GPU run-to-run variance is measured (would firm or loosen the band), the mixture changes substantially (e.g. teacher-generated targets), or the student architecture/compression ratio changes.

<!-- logs/budget/decisions.md lines 4328-4340 -->
## 2026-07-27 — `eval_behavior_v0` becomes a standing recovery gate, with echo credit and a 512-token cap

- **Context:** Until now the project's only behavior signal was three eyeballed generation-smoke prompts, while the gate metric (`holdout_v1`, fineweb-edu NLL) is blind to chat-format discipline, grounding, refusal and tool-call validity — exactly the defects `s2_blocks_v1` exhibits. AGENTS.md P10 requires evaluation to cover those dimensions eventually; the teacher-generated-answer proposal is explicitly blocked on being able to see them.
- **Decision:** Add `eval_behavior_v0` (76 prompts, 7 chat groups, held-out val splits, committed jsonl + manifest) and run it at **every** recovery gate next to `holdout_v1` and the INT8 evals. Scoring is **mechanical only** — no LLM judge — so it is free, deterministic and reproducible from the raw generations. Three sub-decisions are load-bearing:
  1. **Echo credit.** The rag/refusal prompts embed both the gold span and the instruction "say you cannot answer from the context", so a parroting model scores `evidence_hit` and `refusal` for free. Every content metric ships as a raw check plus a `_credited` variant requiring a non-empty, non-echoed answer (4-gram overlap < 0.5). **Comparisons use the credited variants.** Measured on s1@660 this is the difference between reporting `evidence_hit` 0.667 and 0.167.
  2. **512-token cap, truncation recorded separately.** At the initial 200-token cap, 100% of `s2_blocks_v1`'s non-terminations were cap hits, which made `terminated` a verbosity measure rather than a format one. At 512, s1@660 still truncates on 54% of prompts — genuine runaway.
  3. **Prompt cap = 1024 tokens = `block_len`**, so no prompt is outside the contiguous-context regime the student was trained in. Cost: `multihop_qa` contributes 4 prompts (hotpot p50 is 1515 tokens); its group row is indicative only and the imbalance is recorded in the manifest.
  4. **Comparability rule: only compare scorecards produced on the same device.** Scoring `s1_ffn_norm_v0@660` on both the CPU dev box and the session's L40S — identical checkpoint, prompts, cap and code — gave `format_ok` 0.079 vs 0.105, `think_closed` 0.224 vs 0.263 and `tool_call_parsed` 0.000 vs 0.083. The same comparison on `s2_blocks_v1@2700` moved `format_ok` 0.053 vs 0.066 and `answer_words` 213.3 vs 199.2. Greedy decoding is deterministic *per device*, but bf16 kernel differences flip tokens on a model this damaged, moving aggregates by 1–4 prompts (~1–5 points). Notably, on **both** checkpoints `terminated` and `truncated_at_cap` matched to the digit (0.461/0.539 and 0.329/0.671): whether the model stops at all is device-stable, while what it says is not. This is the behavioral analogue of the seed/val-subset rule already in force. **Consequence:** every checkpoint in a comparison is scored in the same session on the same GPU — which is why `score_refs.sh` runs before training rather than reusing the dev-box baselines.
- **Alternatives considered:** An LLM-judge rubric — rejected for now: costs money per gate, is not reproducible from stored artifacts, and would have hidden rather than exposed the echo artifact; reusing the 3-prompt smoke — it cannot produce rates; scoring on the train split — would not be held out; raising the prompt cap to fit hotpot — would evaluate outside the trained context length.
- **Expected upside:** The teacher-generated-answer experiment becomes readable, and recovery runs can be compared on what the student *does*, not only on its NLL. It already produced a result the primary metric could not see: `s2_blocks_v1` improves `holdout_v1` by 9.8% over s1@660 while `format_ok` does **not** improve.
- **Risks:** Mechanical scorers measure form and grounding, not answer quality — a model can score well and still be unhelpful, so a high score is weak evidence while a low score is strong. Small per-group n (12, and 4 for multihop) means group rows are noisy; only overall rows and large deltas should drive decisions. The refusal detector is a regex, calibrated to 1.000 recall on the split's gold refusals but with unmeasured precision on student text.
- **Revisit when:** A group's numbers saturate, sequence-level KD lands (targets change, so echo rates change meaning), or a cheap reproducible judge becomes available.

<!-- logs/budget/decisions.md lines 4341-4349 -->
## 2026-07-27 — Stage 3 sub-stage 2 verdict on mixture v1: gate passed, new best checkpoint, next lever is target style

- **Context:** The `s2_blocks_v1` run (2026-07-26, 1× L40S, 2700 steps ≈ 2.0 epochs of mixture v1, attention-unfrozen freeze set, from the A/B arm-B final) finished all mechanical gate checks. holdout_v1 NLL 4.2118 → **3.8003** (−9.77%; 26% of the remaining gap to the teacher closed), val_v1 ce −35.2%, **val_v0 ce −8.89% on frozen data the start point had already seen for 3–4 epochs**, INT8 degradation unchanged (+0.08% decoder / +0.21% full scope), no non-finite losses, monotone curves with no overfit signature at 2 epochs. Generation smoke: v0-corpus artifacts (`<<…>>`, `####`, `<|im_start|>` echo) are **gone**, but the student now restates the question instead of answering it, emits one stray `</think>`, and states a confidently wrong fact. Full review: `logs/experiments/2026-07-26_stage3_s2_blocks_v1_gpu_run.md`.
- **Decision:** (1) **Sub-stage 2 quality gate is PASSED**; `s2_blocks_v1` step 2700 replaces `s1_ffn_norm_v0@660` as the project's best student checkpoint and as the default start point for further recovery *pending the start-point ablation below*. (2) The 2026-07-25 "recovery is data-limited" diagnosis is **confirmed and now retired** — at ~2 epochs of the 22.1M-token mixture the constraint is no longer data volume. (3) The next binding constraint is recorded as **target style, not capacity**: on-the-fly full-vocab KD distills the teacher's distribution over *the dataset's own target tokens*, so terse extractive spans (squad/hotpot) and noisy public prose (dolly/oasst2) cap answering behavior no matter how much of them is added. The two follow-ups are written as proposals — a fixed-budget start-point ablation and a teacher-generated-answer corpus (sequence-level KD). (4) **No README Optim record entry is added**; that needs maintainer approval (AGENTS.md 3.8 / P12) and is listed as an open decision in `logs/STATE.md`.
- **Alternatives considered:** Declaring Stage 3 complete and moving to Stage 4 — premature: three eyeballed prompts are the only behavior evidence, and the observed defects are exactly the ones Stage 4 rollouts would amplify; immediately scaling the mixture again (v2 by volume) — the run shows volume is no longer binding, so it would buy little; continuing the chain with another 2700 steps on v1 (epochs 3–4) — reproduces the exact failure the A/B already documented; adding span/hidden-state losses now — still no evidence that plain KD is the bottleneck (2026-07-22 decision stands).
- **Expected upside:** The recovery ladder has a measured, reproducible checkpoint to branch from, and the next round of work is aimed at the defect that is actually visible rather than at the metric that is easiest to move.
- **Risks:** "Target style is the constraint" is an interpretation of three generation samples plus the structure of the loss, not a measurement — the behavioral eval (below) exists to make it falsifiable; the checkpoint's lineage is confounded by the arm-B leg, so "best checkpoint" is a statement about the endpoint, not about the recipe that produced it.
- **Revisit when:** `eval_behavior_v0` produces its first scorecard (it may show a different dominant defect), or the start-point ablation changes which checkpoint is best.

<!-- logs/budget/decisions.md lines 4350-4358 -->
## 2026-07-27 — Comparability rules for Stage 3 runs: pin the seed across compared runs; holdout_v1 is not a behavior metric

- **Context:** Two comparability traps surfaced while reviewing the `s2_blocks_v1` run. (1) The validation subset is a permutation seeded by `cfg["seed"] + 777` (`src/aadistill/train.py:332`), so the 64-block `val_v0` subset differed between the A/B (seed 20260725) and this run (seed 20260726) — the frozen val split preserved *data* continuity but not *subset* continuity, and the logged val_v0 numbers of the two runs are not comparable even though they look like they are. Only within-run deltas were usable. (2) Every quality claim so far rests on `holdout_v1`, which is fineweb-edu general web text; the defects actually observed (question echo, stray `</think>`, wrong facts, terse answers) are almost invisible to it, and the planned teacher-generated-answer work is expected to be **holdout-neutral by construction**.
- **Decision:** (1) **Any run intended to be compared with another must reuse that run's seed.** Seed `20260726` is pinned for the whole start-point ablation family so all arms share one train-block stream *and* one val/val_v0 eval subset; a run with a different seed may only be compared through within-run deltas, and the experiment log must say so. (2) Cross-run comparisons of `eval_blocks`-truncated val metrics are **not admissible evidence** unless the seed matches; holdout_v1 (a fixed file, seed-independent) remains the primary cross-run metric. (3) Build **`eval_behavior_v0`**, a deterministic mechanical behavior scorecard over held-out prompts from the val splits (chat-format validity, question-echo rate, degeneracy, evidence containment for RAG/multi-hop, refusal rate on unanswerable, tool-call JSON validity, gsm8k exact match), CPU-runnable and reported at every recovery gate alongside holdout_v1 and the INT8 evals. Mechanical scorers only — no LLM judge — so it stays free, deterministic, and re-runnable. (4) Treat it as a **gate prerequisite for the teacher-generated-answer experiment**: that experiment must not run before its target metric exists.
- **Alternatives considered:** Making the eval subset seed-independent in the trainer (cleaner, but silently changes every future val number and breaks continuity with the four runs already logged — rejected in favour of pinning the seed and documenting the rule); evaluating on the full val split instead of 64 blocks (costs eval time on every interval for a metric whose job is curve-watching); an LLM-judge behavior eval (needs teacher inference or a paid API on every gate, non-deterministic, violates the cheap-and-reproducible preference — revisit at Stage 5); waiting for Stage 6 to measure behavior (leaves the next two experiments unmeasurable).
- **Expected upside:** Removes a class of false comparison that had already produced one misleading-looking number, and gives the project a metric that can actually see the failures it is trying to fix — before spending GPU money on fixing them.
- **Risks:** Mechanical scorers are proxies and can be gamed by degenerate outputs (mitigated by scoring degeneracy explicitly and always reporting the raw generations); a 60–100-prompt set is small enough that per-group rates will be noisy (report counts, not just rates); greedy decoding measures one point of the output distribution only.
- **Revisit when:** The first scorecard lands (recalibrate which checks matter), or Stage 4/5 introduces a verifier that could replace the mechanical checks.

<!-- logs/budget/decisions.md lines 4377-4385 -->
## 2026-07-25 — Stage 3 sub-stage 2 sizing: fixed-budget A/B from s1@660 (extend-s1 control vs unfreeze-attention treatment)

- **Context:** s1 (FFN+norm, 660 steps) passed its gate at holdout_v1 NLL 4.2107 / val_ce 2.1805, but its val curve had not plateaued, so "train FFN longer" and "unfreeze attention" are competing explanations for the next improvement. STATE.md flags exactly this sizing question. Attention weights are still raw sandwich init (never trained).
- **Decision:** Run a controlled A/B, both arms starting from the same s1@660 checkpoint with a fresh optimizer, identical budget (660 steps × 16×1024-token blocks ≈ 2 epochs of `stage2_offline_v0`), identical loss (CE 0.25 + full-vocab KD 1.0, τ=1, scope "all"), identical schedule (peak lr 2e-4, warmup 30, cosine to 0.1×), shared new seed 20260725 (same block stream for both arms; different stream than s1 saw), on one L40S: **arm A `s1_ext_v0`** keeps the s1 freeze set (264.3M trainable) as the continuation control; **arm B `s2_blocks_v0`** additionally unfreezes all attention tensors — q/k/v/o projections + q/k norms, verified to match all 168 `self_attn` tensors in the real checkpoint — for 440.5M trainable (only the tied embedding stays frozen). Peak lr 2e-4 (below s1's 3e-4) because both arms continue a partially-recovered model and arm B wakes never-trained attention; the A/B is internally valid at any shared lr. Pre-registered decision rule: compare final holdout_v1 NLL (baseline 4.2107) and stage2 val_ce; adopt arm B's freeze set for the rest of Stage 3 if it beats arm A by ≥1% relative on holdout, otherwise attention is not yet the bottleneck and the next lever is more FFN budget or sub-stage 3/4.
- **Alternatives considered:** Unfreezing attention only (no control) — cheaper but cannot distinguish "attention helped" from "any 660 more steps would have helped"; longer single runs (2× budget per arm) — answers the same question slower and costs more; block-output/span losses for sub-stage 2 now — deferred per the 2026-07-22 decision until the plain-KD ladder shows a bottleneck; lr re-warm to 3e-4 (full cosine restart) — riskier for the recovered FFN state with no offsetting benefit for the comparison.
- **Expected upside:** One pod session cleanly attributes the next chunk of recovery to attention unfreezing (or not), fixing the Stage 3 freeze-set recipe with evidence instead of guesswork.
- **Risks:** 2e-4 may be conservative for waking attention (mitigation: warmup + monotone-val monitoring as in s1); a single run per arm cannot measure run-to-run variance (accepted at this budget; GPU drift scale ~1e-4…1e-3/step is P5-logged); starting both arms from one checkpoint means conclusions are conditional on the s1 trajectory.
- **Revisit when:** Both arms finish and the decision rule fires, or either arm shows instability (val spike/collapse) before 660 steps.

<!-- logs/budget/decisions.md lines 4386-4394 -->
## 2026-07-22 — Stage 3 recovery design: one config-driven trainer, on-the-fly full-vocab KD, fp32 master + bf16 autocast

- **Context:** Stage 3 (AGENTS.md 4.5) needs a trainer for the recovery sub-stages. Prior decisions fixed: no cached teacher logits (KD computed on-the-fly, 2026-07-21), BF16 training / INT8 deployment target (2026-07-13), assistant-span loss masks with empty-think targets (2026-07-21).
- **Decision:** (1) **One trainer, sub-stages via config**: `aadistill.train.Trainer` expresses recovery sub-stages through `trainable_patterns` (regex freeze policy) and the loss mix, instead of separate per-sub-stage training loops. Sub-stage 1 = FFN+norm trainable (attention, embeddings, `q_norm`/`k_norm` frozen); sub-stage 4 = `"all"`. (2) **Loss = masked CE + on-the-fly forward-KL KD** on the teacher's **full-vocab** distribution at τ=1, KD scope configurable ("all" prediction positions vs assistant-only); sub-stage 1 uses `kd_scope: "all"` so the terse-answer QA groups (multihop 0.6% / rag 3.9% trainable frac) still contribute dense signal on context tokens, with CE weight 0.25 as the auxiliary. (3) **Numerics**: fp32 master weights + bf16 autocast compute + fp32 loss reduction (pure-bf16 AdamW risks update underflow at bf16 resolution; autocast keeps compute in the deployment-relevant bf16 regime per P9), teacher in bf16. (4) **Exact resume**: block order is an infinite deterministic stream — epoch *e*'s permutation is a pure function of (seed, *e*) — so the dataloader position is just `step × blocks_per_step`; checkpoints carry optimizer state + config hash and refuse resume under a changed config. (5) Sub-stages 2–3 (block-output recovery, student-forced span recovery) are **deferred**: they need teacher-span/projection machinery whose value should be judged against the plain-KD baseline first; plain logit KD is the strong Minitron-style recovery baseline.
- **Alternatives considered:** Top-k KD (approximation unneeded — full softmax is affordable at 151936 vocab when computed chunked in fp32; top-k matters only if logits were cached); τ>1 softening (modern LLM KD recipes run τ=1; τ stays configurable); hidden-state/span distillation losses now (adds projection plumbing before the baseline exists; revisit if KD recovery underperforms); per-sub-stage bespoke scripts (more code paths to keep reproducible); pure-bf16 training (matches deployment closest but risks optimizer stalls; deployment numerics are exercised via autocast + the planned INT8 eval instead).
- **Expected upside:** The whole recovery ladder is config-diffable and resumable; the first GPU run tests the highest-value hypothesis (structural init + plain KD) with minimal machinery.
- **Risks:** KD on all positions trains context modeling the deployment student may not need at this ratio; CE/KD weights (0.25/1.0) and lr 3e-4 are first guesses; fp32 master weights double checkpoint size vs bf16 (acceptable at 0.6B).
- **Revisit when:** The sub-stage-1 GPU run finishes (weights/lr/scope ablations under a fixed budget), or recovery plateaus and sub-stages 2–3 (span losses) become the candidate bottleneck-breakers.

<!-- logs/budget/decisions.md lines 4621-4654 -->
## 2026-07-30 — The teacher-target fork must start from the Stage 1 init

- **Context:** the first teacher-target 2×2 forked a public-target control and a
  teacher-native treatment from `stage3/s2v1_from_init/step_002700`. That
  checkpoint is 2,700 optimizer steps of training on public targets, so the
  control resumed inside its own target distribution while the treatment had to
  move away from it. The run completed ($4.87) and its rule R2 fired "reject".
- **Decision (maintainer):** the primary baseline is invalid. Every arm forks
  from the **Stage 1 structural-initialization checkpoint**
  (`artifacts/stage1/qwen3_0p6b_init_v0/checkpoint`, `model.safetensors` sha256
  `86fbba78…`) — not Stage 3 `s1@660`, not `step_002700`. `step_002700` is kept
  as an **external reference only, never an initialization**. Optimizer and
  scheduler state reset in every arm. The completed run is relabelled a
  *post-s2v1 continuation diagnostic* and its R2 outcome must not be used to
  accept or reject teacher-native training.
- **Also decided:** the corpus is recorded as **effectively n=1** — 92.7%
  byte-identical candidate pairs indicate the implementation did not produce
  independent draws, which is *not* evidence that nucleus sampling lacks
  diversity. It is **not** regenerated for now.
- **Frozen until the corrected baseline exists:** no LR, step-budget, metric,
  final-only, trace-length or new-corpus experiments.
- **Alternatives considered:** re-scoring the completed run at a larger cap and
  with corrected probes. Rejected — re-scoring cannot remove a path-dependent
  start point; only re-forking can.
- **Expected upside:** a comparison that answers the registered question —
  whether teacher-native targets beat public targets *from the common student
  initialization* — instead of one conditioned on 2,700 steps of one arm.
- **Risks:** the corpus holds 0.71M/0.26M real tokens, so no budget on it yields
  a converged model from a cold init; and the treatment arm's 18.9× supervised
  token advantage is amplified from a cold start, so a treatment win will not
  isolate "teacher-native" from "more supervision" (proposal §11.7).
- **Revisit when:** the corrected baseline has run and its step-0 and per-arm
  metrics are recorded.

<!-- logs/budget/decisions.md lines 4655-4695 -->
## 2026-08-04 — Held-out NLL is not a checkpoint-selection metric for this recipe

- **Context:** Experiment 2 phase 1 measured held-out NLL and a 846-prompt
  capability battery at 10 eval points per seed on two D1 arms plus both D0
  endpoints. The phase's primary gate is stated in held-out NLL, and phase 3 was
  designed entirely around locating that metric's deterioration onset.
- **Decision:** **retire `best_holdout_nll` as a checkpoint-selection identity,
  and do not run phase 3 as designed.** Keep measuring held-out NLL as a
  diagnostic of general-text fit; stop treating it as a proxy for model quality
  or as the basis for selecting or ranking checkpoints.
- **Evidence:** `e2_d1_sb_pca@127` holds the best held-out NLL of its entire
  trajectory (8.5010 — better than D0's 9.3649 and better than its own endpoint)
  and produces **0 protocol-valid generations across all 726 battery prompts**,
  with 98.7% degeneration on `behavior_v0`. `e2_d1_sa_pca@508`, also
  `best_holdout_nll`, is the same failure milder. On both seeds the checkpoint
  the metric selects is the one least able to terminate a generation.
- **Mechanism:** NLL on general web text is maximised *before* the student
  specialises onto the teacher's thinking protocol. Specialisation is the
  training objective, so the metric and the objective diverge by construction,
  and the divergence is largest early in training — exactly where the onset
  detector looks.
- **Alternatives considered:** (a) keep the metric and widen the seed count —
  rejected, the problem is bias not variance, more seeds would measure the wrong
  thing more precisely; (b) keep phase 3 but change its target metric — deferred
  to the maintainer, since it is a re-scoping of an unauthorized phase, not a
  correction to an authorized one.
- **Related trap, same family:** `sa@127` reports natural termination **1.000**,
  the best figure in the phase, on a **51-token** median generation. Any single
  scalar — `natural_termination_rate`, `holdout_nll`, `behavior_score_v0` — is
  gameable by a degenerate policy. Selection must read correctness, protocol
  validity, termination and length together.
- **Expected upside:** stops a phase-3 spend on an artifact, and stops future
  recipes shipping an under-trained checkpoint because it won on perplexity.
- **Risks:** no validated replacement selection metric yet. `best_val_ce` and
  `final` remain retained but are not themselves validated as good selectors;
  at this rung every checkpoint scores at the correctness floor, so no metric can
  currently be ranked against task success.
- **Revisit when:** a rung exists at which `correct` leaves the floor, so
  selection identities can be scored against task success rather than against
  each other.

<!-- logs/budget/decisions.md lines 4723-4749 -->
## 2026-08-04 — Adopt padding-suffix truncation per config, keep the default off

- **Context:** the benchmark is complete (EXPERIMENTS §14.1). On the block
  mixture a real run consumes, truncation is **2.69× faster** per step; on the
  most padded blocks 7.96×; on dense blocks 0.996×, i.e. free when it does
  nothing. Equivalence was measured beforehand (§13.3): CE, KD, total loss and
  validation CE exactly equal, gradients agreeing to ~1e-8, cosine 1.000000000.
- **Decision:** **adopt it for new runs by setting `batch.truncate_padding: true`
  explicitly in their configs. The code default stays `false`.**
- **Why not flip the default:** the two paths are mathematically equivalent but
  **not bitwise identical** — shorter sequences reorder float32 reductions and
  Adam amplifies the residual on near-zero-gradient components. Flipping the
  default would silently change what every already-logged config computes, which
  P4 forbids. Setting it per config also changes that config's hash, so the
  manifest records which path a run took instead of leaving it to infer from the
  code version.
- **What is claimed:** mathematical equivalence, tolerance-level numerical
  agreement, and a measured wall-clock speedup. **Bitwise identity is not
  claimed** and never was.
- **Risks:** a long run under truncation will drift from an untruncated run of
  the same seed, exactly as it would across a kernel or batch-shape change. Peak
  memory is unchanged whenever any block in the microbatch is long, so this is a
  throughput win and only sometimes a memory win.
- **Revisit when:** micro_blocks > 1 is used (length bucketing would then matter),
  or if a packer is introduced that does not put padding in a contiguous suffix —
  `nonpad_extent()` raises in that case rather than mis-training.

<!-- logs/budget/decisions.md lines 4794-4810 -->
## 2026-08-04 — `protocol_valid` is template-bound and cannot compare models

- **Context:** Qwen3-0.6B scored **0 `correct` on every set under both
  protocols** while answering ~70% of GSM8K correctly ignoring protocol.
- **Cause:** `split_generation` assumes the generation begins *inside* an
  already-open `<think>`, which is true of the teacher's template and false for
  any model that opens its own; the literal `<think>` is then counted as a stray
  marker and the block never reads as closed.
- **Decision:** treat `correct` as **not comparable across models** until the
  splitter accepts a self-opened think block. Do **not** rescore or amend any
  completed result yet — raw generations are saved, so rescoring is free and can
  be done deliberately rather than mid-session.
- **Scope, measured:** 1.9% of our own 3,400 E1+E2 GSM8K generations fail this
  way versus 65% `not_terminated`, so **E1/E2 conclusions are unaffected**.
- **Revisit when:** the fix is written; then rescore the reference run from the
  stored generations and report both scorings.

<!-- logs/budget/decisions.md lines 4811-4839 -->
## 2026-08-04 — Withdraw the §14.3 recall claims; the failure is computational

- **Context:** the forensic audit (EXPERIMENTS §15) checked all six things that
  could have made §14.3 an artifact. Two of them were.
- **Decision:** **withdraw** "median prefix match 0 tokens" and "more gold prefix
  makes protocol validity worse". Both came from using the assistant message's
  `content` field as the gold target when the real target is the rendered
  `<think>{reasoning_content}</think>{content}<|im_end|>`. **Retain** the k=0
  free-generation result: correctness 0.0 with fluent output and wrong
  arithmetic, which never depended on the gold sequence.
- **What the audit cleared:** prompt rendering is token-identical between
  training and evaluation (200/200); `<think>` and `</think>` have 1.000 CE
  coverage; 93.11% of CE spans end on `<|im_end|>` (the 33 that do not are the
  33 recorded terminal truncations); and under teacher forcing on the correct
  target the model scores **1.000 on `</think>`, 0.974 on `<|im_end|>`, 0.952 on
  the answer span, ~0.92 overall** — the protocol tokens are its *best* tokens.
- **Revised diagnosis:** the model has learned the **surface form** of the
  teacher's reasoning without the computation inside it. This is a
  sequence-level capability failure, not a structural or labelling one.
- **Consequence for the on-policy question:** an exposure-bias remedy is aimed at
  a model that drifts off a distribution it can otherwise represent. This model
  represents the form correctly and gets the arithmetic wrong, so rollout
  correction is **still not indicated**. It remains paused.
- **Risks:** ~92% next-token accuracy compounds to ≈0 over a 500-token target, so
  "cannot reproduce its training target exactly" was never going to be
  informative and should not be measured that way again.
- **Revisit when:** a controlled objective experiment separates form from
  computation (see PROPOSAL §13).

<!-- logs/budget/decisions.md lines 4840-4867 -->
## 2026-08-04 — How the Qwen3-0.6B result may and may not be used

- **Decision:** record it as **evidence that the battery is achievable at
  near-identical 0.6B parameter scale** — nothing more.
- **It does support:** rejecting "0.6B is too small for these tasks" and "the
  battery is too hard". After the template-aware rescore, a 596,049,920-parameter
  model scores gsm8k 0.70, rag 0.74, math 0.62, multihop 0.60 under our own
  frozen battery and scorer.
- **It does NOT support:** that our data budget is sufficient, that our
  architecture is right, or that our initialization or recipe must therefore
  work. Qwen3-0.6B is **near**-geometry, not same-geometry (`rope_theta` 1e6 vs
  5e6, `max_position_embeddings` 40,960 vs 262,144) and — decisively — it was
  trained on a full pretraining corpus, whereas our student has seen at most
  5.5M supervised tokens from a cold structural initialization. The comparison
  bounds the *task*, not the *recipe*.
- **Risks:** this result is easy to over-read as "so our approach must work".
  Recorded here explicitly so it is not.
- **Amended 2026-08-05 — reaffirmed after I drifted past it.** Summarising the
  battery in `STATE.md` after P2, I wrote "the gap is the recipe" in three places.
  That is the *symmetric* over-read this record already warned against: it bounds
  the task, and it localises nothing. The maintainer corrected it. **Binding
  wording: the battery closes whether a model at approximately this size can
  perform substantially better; the remaining gap belongs to the broader training
  stack and trajectory — initialization, data, token budget, stages, curriculum
  and objectives — until further evidence separates them.** The guard rail existed
  and was still crossed, so the constraint is now stated in `STATE.md` and
  `EXPERIMENTS.md` §14.2 at the point of use, not only here.

<!-- logs/budget/decisions.md lines 4868-4898 -->
## 2026-08-05 — Reject assistant-only KD; P1 aliases the P0-real arms

- **Context:** D0.4 measured that 39.5% of the training loss fell on
  prompt/context positions the model never generates, and D0.3 localized the
  bottleneck to reasoning production. `kd_scope: assistant` was the minimal
  single-field change aimed at both.
- **Decision:** **reject the change.** Register `P1-sa` → `e1_r0860k_sa_pca` and
  `P1-sb` → `e1_r0860k_sb_pca` — the P0-real arms. No retraining.
- **Evidence:** free-rollout correctness (the pre-registered selector) fell from
  a P0-real mean of 0.1833 to 0.1467, was not seed-consistent (sa +0.033, sb
  −0.107), and produced a *wider* seed spread than the control. Teacher-forced
  reasoning top-1 fell 0.570/0.572 → 0.522/0.522 with mean rank blowing out from
  134/248 to 885/1,017. Held-out CE regressed +0.026–0.036 on both arms against a
  0.0063 P0-real seed spread.
- **What it did buy:** materially better free-rollout behaviour — natural
  termination 0.580→0.767, empty answers 0.307→0.147, repetition 0.413→0.247.
  Real, but not what was being selected on, and bought at the cost of the thing
  that was.
- **The methodological correction:** loss-mass accounting locates an objective's
  mass; it does not establish that the mass is misspent. The 39.5% on
  prompt/context was doing work as a general language-modelling signal. I
  inferred waste from the share and was wrong — the ablation is what settled it,
  which is why it was worth running rather than reasoning about.
- **Risks:** two seeds; the sa arm did improve, so a larger seed count could in
  principle show a smaller effect than −0.0366. But no arm cleared the control's
  spread, and the support metric regressed on *both*, so the direction is not in
  doubt.
- **Revisit when:** a mechanism is proposed that improves reasoning modelling
  without removing the general LM signal — e.g. reweighting rather than masking,
  or a separate term for context positions.

<!-- logs/budget/decisions.md lines 4899-4939 -->
## 2026-08-05 — Teacher-forced reasoning top-1 is a within-family metric, not a capacity scale

- **Context:** After §17 and §18, teacher-forced reasoning top-1 is the only
  metric in the project that resolves differences between recipes — seed spread
  **0.0025** against the free-rollout selector's **0.0600** — and it decided both
  experiments. I proposed anchoring its scale by scoring the official
  `Qwen/Qwen3-0.6B` against our teacher's gold traces on the same 150 examples,
  arguing that identical tokenizer (`tokenizer.json` sha `aeb13307…`), identical
  state_dict keys/shapes and identical 596,049,920 parameters made the comparison
  valid.
- **Decision:** **Rejected before running, by the maintainer.** Teacher-forced
  reasoning top-1 is valid only for controlled comparisons among students that
  share teacher distribution, architecture, initialization and evaluation set —
  P1, P0-assistant, P2. It **must not be promoted into a cross-model capacity
  scale**, and no model outside this family is to be scored against our teacher's
  traces for that purpose.
- **Why the proposal was wrong:** matching tokenizer and geometry are necessary
  but not sufficient. `Qwen3-0.6B` and `Qwen3-4B-Thinking-2507` were trained
  under **different reasoning regimes with different next-token distributions**.
  Scoring the official 0.6B against traces *sampled from* the 4B-Thinking teacher
  measures **compatibility with that teacher's reasoning style**, not a model-size
  ceiling and not general reasoning capability. A low score is the expected
  default for any model outside that distribution, so the measurement cannot
  separate "our students transferred something real" from "the reference writes
  differently" — which is precisely the reading the proposal leaned on hardest.
  The error was treating an *identity check on the input space* (same ids, same
  shapes) as evidence about the *output distribution*, which it is not.
- **Alternatives considered:** running it anyway as a weak lower bound — rejected,
  because an uninterpretable number in the record invites later misuse, and the
  branch structure I pre-registered would have licensed exactly that; scoring
  against a second teacher's traces — same defect, one level removed.
- **Consequence:** the capacity question needs no anchor. The completed capability
  battery (`EXPERIMENTS.md` §14.2, rescored §15.1) already establishes that the
  official 0.6B substantially outperforms the current student under our own
  protocol, which is the comparison that was actually needed. `PROPOSAL.md` §15 is
  reduced to a withdrawal record; the optional oracle component was withdrawn with
  it and never ran. **$0 was spent.**
- **Revisit when:** a candidate reference model has been trained on this teacher's
  output distribution, or a metric is proposed for cross-model use — in which case
  the construct-validity question must be answered before the cost question.

<!-- logs/budget/decisions.md lines 4989-5042 -->
## 2026-08-05 — No model has completed the Stage 2/3 objective; P1 is not confirmed by behaviour

- **Context:** P1 was selected as the reference using teacher-distribution
  metrics. The clarified hierarchy demotes those to diagnostics, so the selection
  had to be re-examined rather than inherited (`EXPERIMENTS.md` §19).
- **Decision:** **No model has demonstrated passage of a prospectively defined
  Stage 2/3 behaviour-recovery gate.** No such gate existed when any of these runs
  was launched, and **no threshold may be invented post hoc**, so this records the
  absence of a registered criterion — not a measured failure against one. Record
  the distinction explicitly:
  * **Incumbent reference checkpoint:** P1 = `e1_r0860k_{sa,sb}_pca`. It is the
    incumbent, **not the best checkpoint** — it leads on no primary measure and
    behaviour does not confirm it. Retained for continuity of comparison because
    nothing seed-consistently displaces it.
  * **Highest observed mean usable-rollout result:** **P0-assistant, 0.5867.**
    **Not seed-consistent** (0.6067 / 0.5667; paired +14 on `sa`, −4 on `sb`) and
    **its weights no longer exist**, so it cannot be re-measured or built upon. It
    is an observation, not a candidate.
  * **A model that has passed a prospectively defined behaviour gate:** **none
    exists.**
- **Evidence:** usable-rollout means P0-assistant 0.5867, P0-real 0.5533,
  P2-ceheavy 0.5333 — every gap smaller than P0-real's own **0.0800** seed spread.
  Paired at the prompt level both interventions gain on `sa` and lose on `sb`
  (P0-assistant +14 / −4, P2-ceheavy +1 / −7). 31.1% of all rollouts never
  terminate.
- **Not adopted, and why:** **P2-ceheavy is not promoted.** Its specific
  advantage is **correctness conditional on a usable rollout — `correct | usable`
  0.3590 / 0.2927, highest on both seeds.** Its overall correctness is reported
  separately: 0.2000 / 0.1800, mean 0.1900, spread 0.0200 — also the highest mean,
  but overall correctness folds the behaviour failure back in and is the weaker
  claim. Correctness is secondary either way and may only break a tie between
  behaviour-comparable candidates; it cannot substitute for a seed-consistent
  behaviour improvement, which none of them shows. **P1 is equally not
  confirmed** — it is the incumbent, not the winner.
- **Alternatives considered:** promoting P0-assistant on the highest usable-rollout
  mean — rejected, not seed-consistent, and its weights no longer exist; promoting
  P2-ceheavy on correctness — rejected as above.
- **Consequence:** the dominant open failure is **non-termination with
  repetition**, not delimiter formatting (44/900) and not fluent-but-wrong output.
  The strongest untested lead is the **token budget**: the 2.96M and 1.60M rungs
  show markedly better behaviour than the 0.86M rung every Stage 2/3 candidate was
  trained at. That evidence is **preliminary and from a different measurement** —
  **n=76 behaviour prompts, E1 behaviour-wave harness, degeneration stop ACTIVE** —
  and must never be compared directly against the 150-example three-mode rates
  (`EXPERIMENTS.md` §19.11). The higher rungs are recoverable and hash-verified
  (§19.14) but have never been run through the 150-example harness.
- **Retention risk recorded, not resolved:** P1's weights exist **only** on the
  storage-limited relay, which has an approved-but-unexecuted history squash
  pending that would invalidate existing revisions. P0-assistant's weights are
  already gone for a comparable reason. P2-ceheavy is the only Stage 2/3 candidate
  with a verified local copy.
- **Revisit when:** any candidate shows a seed-consistent usable-rollout gain
  exceeding 0.0800, measured against a prospectively registered gate.

<!-- logs/budget/decisions.md lines 5228-5255 -->
## 2026-08-09 — Checkpoint promotion is decided by autonomous rollout, never by validation CE

- **Context:** E6b is the cleanest instance yet of a dissociation this project has
  seen repeatedly. Both objectives improved teacher-forced validation CE by
  essentially the same amount — E1/P1 ≈ 1.30 → 1.15, P2 ≈ 1.31 → 1.17 — and only
  E1/P1 converted the larger rung into a behaviour gain (+0.1100 usable rollout
  against P2's +0.0267, a tie). Earlier instances: FineWeb NLL *reverses* by the
  5.50M rung while PCA-vs-random behaviour stays 8x apart (§19); E6's 2.96M →
  5.50M step, where only the diagnostics move.
- **Decision — canonical, standing:** teacher-forced CE, FineWeb/held-out NLL,
  teacher-forced top-1 and rank, and training loss are **training-health
  diagnostics only**. Checkpoint promotion, arm selection and stage advancement
  are decided on the **frozen autonomous rollout evaluation**. Do not infer
  autonomous improvement from validation CE in any future experiment, and do not
  present a CE improvement as evidence for a behaviour claim.
- **Corollary already in force:** keep the metrics on separate scales and never
  combine them (AGENTS.md 4.5). This record makes the *selection* consequence
  explicit, which the earlier phrasing left implicit.
- **Alternatives considered:** using CE as a cheap pre-filter before spending on
  rollout evaluation — not adopted as a *selection* rule, though it remains
  legitimate as a training-health check; E6b shows a CE improvement carries no
  information about which of two objectives will behave better.
- **Risks:** rollout evaluation is far more expensive than CE, so this makes
  arm selection costlier. Accepted: the alternative is selecting on a metric
  demonstrated not to track the objective.
- **Revisit when:** a diagnostic is shown to *predict* frozen-battery behaviour
  across at least three independent comparisons.

<!-- logs/budget/decisions.md lines 5362-5392 -->
## 2026-08-09 — Budget accounting: the historical cap is closed, $149.59 is the baseline

- **Context:** E6b finished at $7.68 against a $7.12 authorization, taking
  cumulative spend to $149.59 against a $149.03 cap. Planning for E7 needs one
  unambiguous baseline, and there is a temptation to restate the old cap as
  "$149.59 authorized" so the books balance.
- **Decision — preserve the historical distinction, permanently:**
  ```
  previous authorized cumulative cap: $149.03
  actual cumulative spend:            $149.59
  recorded E6b overrun:                 $0.56
  currently available authorization:    $0.00
  ```
  **Do not retroactively rewrite the historical authorized cap to conceal the
  deviation.** The $149.03 figure stays as the authorization that was exceeded;
  the $0.56 stays as an overrun, not as a retrospective allowance.
- **For all future planning, $149.59 is the actual cumulative-spend baseline.**
  Any new paid execution requires a new explicit increment **above** that
  baseline. The historical $149.03 authorization is **not** remaining balance and
  must never be treated as one — there is $0.00 available.
- **Consequence for E7:** its proposed caps are stated as
  `$149.59 + canary backstop + selected E7 backstop`, i.e. $163.23 (full) or
  $157.59 (reduced). Both are requests, not derived entitlements.
- **Alternatives considered:** restating the cap at $149.59 to zero the overrun —
  rejected, it would erase the only durable record that a stop layer failed;
  treating the $0.56 as borrowed against a future increment — rejected as the
  same thing with extra steps.
- **Risks:** none to the science; the cost is that every future request must be
  argued from zero rather than from a residual. That is the intent.
- **Revisit when:** the maintainer sets a new cumulative cap.

