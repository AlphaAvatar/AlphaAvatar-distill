# Stage 2: stage-level decision records

Entries no single experiment of the stage owns.

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 3991-4021 -->
## 2026-08-01 — Corpus generation samples at the teacher's official preset, reversing half of the 2026-07-29 untruncated-sampling decision

- **Recorded retroactively.** The change was made when the §6 validation gate was
  specified (2026-07-30/31) and carried into the corpus v2 bulk build; it was
  pinned in the gate report, the corpus manifest, `STATE.md` and `PROPOSAL.md`,
  but never written as a decision record. This entry closes that gap rather than
  announcing a new choice.
- **Context:** the 2026-07-29 record adopted DAPO-style untruncated sampling for
  answer generation — temperature 1.0 / top_p 1.0 / top_k off — explicitly
  *rejecting* the vendor's published serving preset as optimizing one good answer
  rather than n diverse candidates. Corpus v1 was generated that way.
- **Decision:** corpus v2 generates at `temperature 0.6 / top_p 0.95 / top_k 20 /
  min_p 0` — the preset published for `Qwen3-4B-Thinking-2507` — with `n=4` and
  per-candidate seeds (`seed + batch_index + candidate_index × 1000003`). What
  survives from the 2026-07-29 record: **no greedy candidate**; every candidate is
  sampled, and all four are stored with their verdicts.
- **What the corpus records support:** the gate confirmed distinct per-candidate
  seeds and non-identical candidates for all six types, which is what corpus v1
  failed (92.7% byte-identical pairs, effectively n=1). It did **not** measure
  candidate diversity *as a function of preset*, so this record cannot claim the
  preset was chosen on measured evidence — it is the teacher's own recommendation,
  applied consistently across generation, training and evaluation.
- **Risks:** DAPO's argument now applies to our corpus — top_k 20 truncates
  exactly the high-entropy branch points, so measured candidate diversity is a
  floor rather than the teacher's true spread, and the Experiment 2 difficulty
  signal (candidate disagreement) inherits that compression. Corpus v1 and v2 are
  also **not comparable draws** and must not be pooled.
- **Revisit when:** Experiment 2 measures candidate diversity and finds it too
  compressed to rank difficulty, or a run needs the untruncated distribution for
  an on-policy objective (Stage 4/5), where the 2026-07-29 reasoning still stands.

<!-- logs/budget/decisions.md lines 4022-4030 -->
## 2026-08-01 — Accept 3.35x padding rather than relax the system-prompt packing boundary

- **Context:** `tool_calling` renders each conversation's own tool schema into the rendered system block, and the packing protocol makes the system prompt a hard boundary — one system block, first, never mid-sample. Measured: **5,068 unique schemas across 7,127 conversations, 4,394 of them singletons**, median group size 1. So tool sessions almost never share a block.
- **The measured cost, at the 5.50M rung:** tool blocks are **2,074 of 2,863 (72%)** at **0.092 efficiency**, 1.11 sessions/block, 398 supervised tokens each; non-tool blocks run at 0.985 with 6.62 sessions/block. `tool_calling` supplies 15% of the supervision and consumes 72% of the blocks. The rung needs 2,863 blocks where a dense pack needs ~855 — **3.35x the training compute**, ~$35 of a $49 training bill spent on positions that are masked out of loss, KD and accounting.
- **Decision:** keep the packing rule unchanged and pay the padding; the maintainer raised the training budget to **$60** instead (2026-08-01). Packing stays strictly within a system-prompt group, and the declared mixture is restored one level up by ordering **blocks** rather than sessions.
- **Alternatives considered:** allow several system blocks per packed sample, each session rendering its own — would take efficiency 0.34 → ~0.98 and cut 24-run training from ~$49 to ~$20, and is arguably consistent with the standing cross-block-attention decision (a deployed assistant reads a context holding several unrelated things); **rejected by the maintainer**, who chose to keep the protocol fixed and spend. Cut `tool_calling` from 15% to 5% — rejected, it is the largest measured behaviour gap (+0.667). Drop the initialization axis — rejected, it is a declared axis of the study.
- **Risks:** every future rung is billed at the same 3.35x, so the saturation rungs above 5.50M the maintainer wants are correspondingly expensive. If that becomes the binding constraint, this record is the one to revisit.
- **Revisit when:** saturation rungs above 5.50M are costed, or a tool corpus with shared schemas makes the fragmentation disappear on its own.

<!-- logs/budget/decisions.md lines 4031-4039 -->
## 2026-08-01 — Multi-turn data enters by turn expansion; only the newly generated turn is supervised

- **Context:** Multi-turn sources were initially excluded because generating only the final assistant turn would leave earlier *public* assistant turns inside the supervised span, mixing public and teacher targets (P17). Maintainer supplied the resolution: expand a source `(s, u1, a1ᵒ, u2, a2ᵒ, u3, a3ᵒ)` into one independent example per eligible turn, and supervise only the newly generated `aᵗ`.
- **Decision:** (1) One example per assistant turn preceded by a `user` or `tool` message — a turn after a tool response is where tool-output use is actually exercised. (2) `final_assistant_loss_mask` supervises only the last assistant segment; system, user, template tokens and every preceding original `aᵒ` are context, excluded from loss **and** from supervised-token accounting. (3) `assistant_loss_mask` is left untouched as the data path of the logged Stage 2/3 runs. For a single-turn session the two rules coincide.
- **A convenient alignment, not a coincidence:** the Qwen3-Thinking template renders `<think>` only for the assistant turn after the last user message — which under turn expansion is exactly the teacher-generated turn. Preceding `aᵒ` are public and carry no reasoning, so nothing is lost.
- **Turn-expanded siblings may never share a packed block** (maintainer, 2026-08-01). `#t1` is supervised on `a1ᵗ` while `#t3` carries `a1ᵒ` in its context, so co-packing them inside one causal block duplicates the supervision and leaks the answer. A colliding session is deferred to a later block, never dropped; prefix nesting survives because a block's contents depend only on the ordered list up to where it closed.
- **What it unlocked:** `tool_calling` went from 2,752 usable single-turn samples to **10,855 expanded examples** (9,353 after reserved/duplicate filtering), and reached a **1.000** acceptance rate in the bulk build.
- **Revisit when:** a source family appears whose earlier turns are themselves teacher-generated — then the "preceding turns are public" premise no longer holds and the mask rule needs restating.

<!-- logs/budget/decisions.md lines 4040-4049 -->
## 2026-08-01 — Difficulty-aware mixture replaces equal four-way balance

- **Context:** Equal four-way balance could not reach 5.50M supervised tokens — it needed 1,474 prompts/type against a `hotpot_qa` pool of 1,074, capping the corpus at ~4.01M. Maintainer lifted the equal-balance requirement: data types differ in learning difficulty, so harder capabilities may take more data, with the 5.50M total held fixed.
- **Decision — shares are declared in supervised tokens, not sessions** (session lengths differ ~6x across types, so equal counts are not equal contributions): `gsm8k` 22%, `rag_evidence` 20%, `openmath` 17%, `code` 16%, `tool_calling` 15%, `multihop_qa` 10%. Fixed across all six rungs and both seeds; realized within **0.2 pp** at every rung.
- **Why this weighting:** `code_math` totals 55% because math EM is **0.000 against the teacher's 0.714**, the largest measured capability gap, and the README names reasoning and code/math as the target. `tool_calling` enters at 15% — the largest behaviour-axis gap (**+0.667**) and the README's agentic objective. `multihop_qa` is held at 10% purely by its 1,074-conversation pool ceiling.
- **`long_context` excluded:** the group is `format: "text"` — raw fineweb-edu documents with no messages, so there is no question for the teacher to answer. Including it would mean synthesizing prompts over documents, which is a new data-construction experiment rather than a mixture choice.
- **`refusal_uncertainty`, `instruction`, `short_realtime` stay out of scope** per the 2026-07-30 alignment-tax decision; multi-turn coverage comes from `tool_calling`, which is both multi-turn and on-target.
- **Leakage recomputed rather than trusted:** a source conversation is dropped whole if its content hash or first-user-message hash appears in any reserved val/calib/holdout/behaviour-eval split. This removed **2,519 tool conversations**, 15 gsm8k and 2 openmath rows — the Stage 2 build's own dedup had left 27 train rows duplicating `val` and 4 duplicating `calib`.
- **Revisit when:** saturation rungs above 5.50M are cut — `rag_evidence`, `gsm8k`, `multihop_qa` and `openmath` exhaust before ~7–8M, so higher rungs would drift toward `code` and `tool_calling` and stop being comparable to the six below them.

<!-- logs/budget/decisions.md lines 4104-4128 -->
## 2026-07-28 — n is adaptive per prompt, driven by teacher divergence, and applied within slice

> **Status: DIRECTION + HYPOTHESIS, not a validated result** (maintainer, 2026-07-28:
> "this is just an idea; more specific details need to be verified through
> experiments"). What is decided is the *shape* of the approach and that it will be
> tested. Every quantitative claim below — that adaptive `n` beats flat `n`, the
> ~25% saving, the thresholds, which divergence measure to use — is **unmeasured**.
> The code implements the measures; it does not establish that the rule helps.
> Nothing here may be cited as a result. See "How this gets verified" at the end.

- **Context:** Maintainer directive, settling the `n` question left open earlier the same day. The number of candidates kept should depend on how much the n candidates differ: wide differences mean the teacher's distribution on that prompt is divergent and multiple candidates carry information; near-identical candidates mean it is deterministic and one suffices.
- **Decision:** (1) `n` is **per prompt, not global**, chosen from measured divergence. (2) Generation is **round-based** so the saving is real: round 1 draws 2 candidates for every prompt fully batched, divergence is measured, round 2 tops up only divergent prompts to `n_max`. (3) Divergence is measured from **the teacher's own per-token predictive entropy**, logged free during generation, cross-checked against a lexical measure (distinct-n / normalized edit distance). (4) Both **answer-level agreement** and **trace-level lexical diversity** are computed; which one drives the rule is decided from pilot data, not assumed. (5) The rule is applied **within each slice**, with cross-slice mixture proportions controlled explicitly.
- **The constraint that shapes the design:** divergence is only measurable *after* generation, so naive adaptive-n saves corpus size and training skew but **not GPU cost** — the candidates are already paid for. Round-based generation is what converts it into an actual generation saving, and it preserves batching because each round is still one large batch. Expected effect if roughly half the corpus settles at 2 candidates: mean `n` ≈ 3 against a flat `n` = 4, ~25% less generation.
- **Why it is right beyond cost:** keeping k near-identical candidates is not coverage, it is a k× upweighting of that prompt with no added distributional information. Deduplicating them removes a *spurious reweighting* of the corpus, so the adaptive rule improves corpus shape independently of what it saves.
- **The risk this decision explicitly guards:** divergence correlates with open-endedness. `instruction` is divergent; `tool_calling` and `refusal_uncertainty` are schema-bound and deterministic. A global diversity heuristic would therefore downweight `tool_calling` — which is the **largest measured gap to the teacher (+0.667)** and one of the two slices the warm-up exists to fix. Applying the rule within slice and setting cross-slice proportions separately keeps a data-shaping heuristic from silently overriding the experiment's target.
- **The fork left to data:** measured on raw traces almost every prompt looks divergent (wording and exploration order vary even at a fixed conclusion); measured on extracted answers, path variety is discarded although the warm-up trains on the whole output. The pilot reports both and the rule is fixed from that, before any bulk spend.
- **Alternatives considered:** flat `n` for every prompt — rejected: it pays equally for prompts that carry no extra information and upweights them in the corpus; predicting divergence *before* generating (from prompt features or a short greedy prefix) — attractive because it would save the round-1 cost too, but rejected for now as an unvalidated proxy, revisitable if round 1 proves expensive; post-hoc dedup only, at flat `n` — rejected as strictly worse than round-based, since it fixes the corpus but pays the full bill.
- **Revisit when:** the pilot reports the entropy/lexical agreement and the trace-vs-answer comparison; or a slice's divergence profile turns out to make its `n` degenerate (all 1 or all `n_max`), which would mean the threshold, not the rule, is wrong.
- **How this gets verified (nothing above is established until these run):**
  1. **Divergence profile per slice** — generate a small candidate set and report the distribution of `lexical_diversity`, `answer_agreement` and `mean_token_entropy` per slice. *Falsifies the rule if* the measures do not separate prompts, i.e. every prompt lands in the same bucket: then adaptive `n` is a flat `n` with extra machinery, and the simpler thing wins (P1).
  2. **Do the measures agree?** Correlate teacher entropy against the two sample-based measures. *If they disagree*, the free signal (entropy) is not a substitute for the expensive one, and the choice has to be made on which predicts downstream gain rather than on cost.
  3. **Trace vs answer** — do the two views rank prompts differently? Only worth carrying both if they do.
  4. **Does it help at fixed budget?** The claim "adaptive `n` beats flat `n`" is a *training* claim and needs an A/B at matched generation cost (P6), not a corpus statistic. Until that runs, adaptive `n` is a cost-shaping heuristic with a plausible story, nothing more.
  5. **The ~25% saving** is arithmetic from an assumed 50/50 split, not a measurement. It is replaced by the profile in (1).

<!-- logs/budget/decisions.md lines 4156-4180 -->
## 2026-07-28 — Generation stays in the training stack; the target protocol is whatever the teacher natively emits

> **Status: decided as working policy; one supporting claim still unmeasured.**
> Decided: no second inference stack for now, token-ids-in/token-ids-out, and the
> target protocol is observed from the teacher rather than configured. These are
> engineering choices the project is making, and the code implements them.
> **Unmeasured:** that in-stack batched generation is *fast enough* for the
> Stage 3 warm-up, let alone Stage 4/5 rollouts. The `batch_size` 1 finding is
> measured; the throughput a batched path actually reaches is not. Also
> unmeasured: whether batch invariance survives on the real 4B teacher in bf16 —
> it is verified only on a toy model in fp32, which is the friendly case. If
> either fails, the recorded upgrade path exists precisely for that.

- **Context:** Two maintainer directives, both prompted by the packing control's finding that the student's dominant deficit is *protocol* rather than knowledge (it emits `</think>` on 49/76 prompts vs the baseline's 63/76 and the teacher's 88%). (1) A small teacher-generated **SFT warm-up belongs in Stage 3**, before large-scale rollout in Stage 4/5. (2) The generated pattern must be **aligned to the given teacher**, not fixed to a thinking or non-thinking mode. (3) Prefer a **lighter-weight inference backend than vLLM**, reusable in later stages, with **token-in/token-out** so inference and training do not drift apart.
- **Decision:**
  1. **Generation runs inside the training stack.** No serving engine is adopted now. `src/aadistill/generate.py` is batched `model.generate` over the same modeling code, kernels and dtype the trainer uses, so rollout and training numerics are identical *by construction* rather than by correction. This is the answer to directive (3): the lightest possible backend is no second backend.
  2. **The interface is token ids in, token ids out.** `decode`→`encode` is not the identity for this tokenizer, so a corpus stored as text can train the model on a different token sequence than the one it generated. Completions are stored as ids; text is derived for readability.
  3. **Batch invariance is tested, not assumed.** `assert_batch_invariant` regenerates prompts alone and batched and reports first divergence. Left-padding and reduction-order differences *can* flip an argmax, and the toy-model test passes in fp32 CPU — the friendly case — so the check is exposed as a runtime gate for the real bf16 4B teacher before any generated corpus is trusted.
  4. **The target protocol is observed from the teacher, never configured.** Generation uses the teacher's own chat template with no prefill and no mode forcing; whatever it emits is the target. Nothing in the core says "thinking". For `Qwen3-4B-Thinking-2507` that happens to be a reasoning trace, but a hybrid or non-thinking teacher would yield its own protocol with no code change. This is directive (2), and it is the model-family-agnostic rule (P3, scope decision 2026-07-28) applied to data generation.
  5. **The upgrade path is recorded, not taken:** `vllm serve --model-impl transformers` reaches native throughput on Qwen3 4B while sharing transformers modeling code. Adopt only on measured need, and only after re-running the batch-invariance and token-identity checks — the announcement makes no numerical-consistency claim.
- **Why not vLLM now:** the measured 55 s/prompt that motivated the question is **not** an engine limit — `scripts/eval_behavior.py` decodes at `batch_size` 1. Batching is the available speedup and it costs no dependency, no lockfile risk, and no numerics gap. Buying a serving engine to fix an unbatched loop would be paying a large complexity price for a bug.
- **Alternatives considered:** vLLM now (rejected: heavy dependency, separate numerics, and it solves a problem we have not yet demonstrated we have); SGLang/TensorRT-LLM (rejected: same objection, more so); importance-sampling corrections for the rollout/training gap (rejected *as a substitute*: it corrects a mismatch instead of removing one, and this project can still afford to remove it); llama.cpp/GGUF (rejected: different numerics entirely, which is the opposite of the requirement).
- **Risks:** In-stack generation may not scale to Stage 4/5 rollout volumes — the mitigation is the recorded upgrade path, and the decision to defer is explicitly revisitable on measured throughput. Batch invariance may fail on the real model in bf16; if it does, that is a *finding* about the corpus, and the fallback is smaller batches or fp32 logits for the sampled step, not silently accepting drift.
- **Revisit when:** in-stack generation is measured on the real teacher and its throughput is known; or Stage 4/5 rollout volume exceeds what it can deliver; or the FP16-vs-BF16 mismatch result (arXiv:2510.26788, README References) is evaluated for the on-policy stages.

<!-- logs/budget/decisions.md lines 4368-4376 -->
## 2026-07-26 — Stage 2 mixture v1: approved 4× scale-up, carry-plus-fresh design, named val sets in the trainer

- **Context:** The 2026-07-25 A/B concluded recovery is data-limited: both arms rode mixture-v0 epochs 3–4, holdout went flat/regressed, and generation smoke picked up corpus artifacts (gsm8k `<<…>>`/`####`, refusal-template echo, a chat-format slip). The scale-up proposal (drafted 2026-07-26) was approved by the maintainer the same day, including the auto-gated xlam-function-calling-60k add-on (gate accepted via in-browser click-through on the AlphaAvatar HF account after API-token acceptance proved impossible — HF gates require browser consent).
- **Decision:** (1) Build `stage2_offline_v1` as **v0-carry + fresh-offset + new sources**: v0 train is carried verbatim into v1 train (except gsm8k, normalized: `<<…>>` stripped, trailing `#### N` → "The answer is N."), fresh rows come only from unconsumed offsets of v0-pinned sources (offsets derived from v0 sample ids) or from five new sources (smol-smoltalk, OpenMathInstruct-2 `train_1M`, Magicoder-OSS-75K, everyday-conversations, xlam-fc-60k); global dedup is seeded with all v0 content digests, which is also the val/calib leakage guard. (2) **v0 val (771) and calib (120) stay frozen** in `data/stage2/`; v1 gets its own `val_v1` slice and a calib top-up to 200 (old 120 unchanged). (3) The trainer gains **named secondary val sets** (`extra_val` config → `val_set`-tagged `eval_result` events) so future runs log val_v0 and val_v1 separately, keeping the s1/A-B learning curves comparable across mixture versions. (4) Refusal response templates widened 3 → 12 (anti-echo). (5) Kept the same modular split rule, caps, and marker hygiene as v0; the v0 builder script is untouched (v1 reuses its builders through an offset-skipping sink).
- **Alternatives considered:** More epochs on v0 — refuted by the A/B (epochs 3–4 overfit); rebuilding the whole mixture from scratch at 24M — loses val_v0 curve continuity and re-downloads consumed prefixes for no benefit; teacher-generated data — deliberately deferred to a separate proposal (cost + provenance need their own approval); putting val_v0 and val_v1 into one merged val split — destroys cross-version comparability of the aggregate metric.
- **Expected upside:** ~2 epochs of fresh-majority data for the next attention-unfrozen recovery run (measured 22.13M train tokens, 4.11× v0), with the exact artifact sources of the observed generation defects addressed at the data level (gsm8k normalization, template variety, chat-format mass from smol-smoltalk).
- **Risks:** Heavy synthetic provenance (smoltalk/everyday/OpenMath are Llama-generated, Magicoder GPT-3.5-generated — recorded in the manifest; release-time license review flagged); mixture ratios remain judgment calls; train tokens landed 8% under the ~24M target (char→token drift + three logged source exhaustions) — sized the next run at 2,700 steps ≈ 2.0 epochs instead of 3,000; carried v0 gsm8k train samples differ from their v0 form (normalized), so v1 train is not a byte-superset of v0 train (intended, manifest-documented).
- **Revisit when:** The next recovery run's val_v0/val_v1 curves or generation smoke suggest a group is over/under-weighted, or the teacher-generated data proposal lands.

<!-- logs/budget/decisions.md lines 4395-4403 -->
## 2026-07-21 — Stage 2 offline mixture v0: grouped public sources, no teacher-generated data

- **Context:** Stage 3 recovery needs offline warm-up data organized by training use (AGENTS.md 4.4). The Stage 0 warm-up corpus (~1M tokens) was collected for init statistics only and has no group structure, no tool-call schema, and no train/val/calib discipline.
- **Decision:** Build `stage2_offline_v0`: eight groups from permissive public sources — instruction (dolly long-form + oasst2 English threads), short_realtime (dolly short no-context partition), rag_evidence (squad_v2 answerable), refusal_uncertainty (squad_v2 unanswerable with "cannot answer from context" targets + v0 handcrafted), multihop_qa (hotpot_qa distractor), tool_calling (glaive-function-calling-v2 converted to the Qwen3 nested tools/tool_calls schema + v0 handcrafted), code_math (gsm8k + mbpp), long_context (fineweb-edu 8k–24k-char docs, disjoint from holdout_v1 by stream offset ≥10000 plus content-prefix exclusion). ~21M-char (~5M-token) total budget. Deterministic modular train/val/calib split per group; the stratified `calib` split across all groups **is** the INT8 calibration set (per the 2026-07-13 precision policy) rather than a separate group. **No teacher-generated data in v0**: KD targets are to be computed on-the-fly by the Stage 3 trainer (teacher forward on the same batch); caching teacher top-k logits is deferred until Stage 3 GPU profiling shows it pays for its storage and staleness cost.
- **Alternatives considered:** Pre-caching teacher top-k logits now (large artifact, ties the corpus to one teacher revision, unjustified before throughput is measured); a 10×+ larger download now (needs user approval and no trainer exists yet to consume it); gated tool-calling sets (xlam-60k — gating friction; glaive is Apache-2.0 and ungated); a dedicated quant_calibration group (worse than a stratified slice, which mirrors the deployment mixture by construction).
- **Expected upside:** Every deployment-relevant behavior group is represented and loadable through the real trainer path from the first recovery run; scaling up later is a budget change in one script, not a redesign.
- **Risks:** Public-SFT-grade quality (dolly/oasst2 are noisy; squad/hotpot targets are terse extractive spans, not conversational answers); mixture ratios are uncalibrated first guesses; ~5M tokens is warm-up scale, not full-recovery scale; gsm8k keeps its `<<...>>` calculator annotations.
- **Revisit when:** Stage 3 profiling fixes the KD strategy; the user approves a scaled-up mixture or teacher-generated corpora; or recovery evals show a group is underweighted or harmful.

<!-- logs/budget/decisions.md lines 4404-4412 -->
## 2026-07-21 — Offline data rendering: assistant-span masking, empty-think targets

- **Context:** Loss masking for chat SFT/KD needs per-token assistant spans. The Qwen3-Thinking-2507 chat template is **not prefix-stable** — it injects an empty `<think>\n\n</think>\n\n` block into the final assistant turn only (verified 2026-07-21), so the standard per-turn prefix-diff method miscounts spans.
- **Decision:** (1) `aadistill.data.encode_sample` renders the full conversation once, finds `<|im_start|>assistant\n…<|im_end|>` segments in the rendered string, and maps character spans to tokens via fast-tokenizer offsets; builder-side hygiene rejects any sample whose content contains template control markers, so the scan cannot be spoofed by data. Trainable tokens are assistant content through the closing `<|im_end|>`; role headers, system/user/tool turns, and tool definitions are masked. (2) The injected empty think block **is trained on purpose**: the v0 offline target behavior is close-the-think-block-immediately-then-answer, matching the realtime deployment goal. Reasoning-trace distillation (teacher-generated think content) is deferred to a later, approved stage.
- **Alternatives considered:** Per-turn prefix diffing (breaks on this template); masking the think block (the runtime's generation prompt ends with `…assistant\n<think>\n`, so a student never trained to emit `</think>` could not terminate reasoning); switching to the non-thinking Qwen3 template (diverges from the teacher's native format and the intended runtime).
- **Expected upside:** Student inherits the teacher's exact chat format; realtime empty-think behavior is trained from the first offline token; masking is template-robust and O(1) renders per sample.
- **Risks:** Heavy empty-think SFT could bias against later reasoning-trace distillation; if a future tokenizer's offsets misalign with the rendered string the masks would silently shift (covered by decode-back tests in `tests/test_data_toy.py`).
- **Revisit when:** Reasoning-trace distillation is approved, or Stage 3 generation smoke tests show think-format failures.

<!-- logs/budget/decisions.md lines 4467-4476 -->
## 2026-07-29 — Answer generation samples untruncated; no greedy candidate

- **Context:** The teacher-corpus pilot generates `n` candidates per prompt, which a verifier then accepts or rejects. The previous recipe made candidate 0 greedy and sampled the rest at temperature 0.7 / top_p 0.95, and `verify.select` privileged the greedy candidate outright as "the teacher's modal answer and the only deterministic one". Maintainer directed (2026-07-29) that greedy be removed from answer generation and that top-p be revisited against mainstream on-policy rollout practice.
- **Decision:** Every candidate is an equal sampled draw. Defaults become **temperature 1.0, top_p 1.0, top_k disabled** — untruncated. `verify.select` drops the candidate-0 rule and always takes the median-length accepted candidate. `top_k` is now threaded explicitly through the engine interface rather than left to engine defaults, which disagree (HF `generate` uses 50; vLLM and SGLang disable it) and would otherwise make the benchmark arms sample from different distributions.
- **Alternatives considered:** (a) Qwen3-Thinking-2507's published serving preset (0.6 / 0.95 / top_k 20) — rejected as optimizing *one good answer*, whereas this job wants `n` diverse candidates whose distribution is the teacher's own, with the verifier rather than the sampler doing the filtering. (b) Keeping a greedy candidate 0 alongside sampled ones — rejected: it is mode-collapsed by construction, and the determinism that justified privileging it does not exist (see below). (c) Mid-range truncation (top_p 0.95, temperature 1.0) — rejected for the pilot as an unprincipled midpoint; the pilot measures accept@1/accept@n, which is the empirical evidence for revisiting it.
- **Expected upside:** Candidate diversity is what makes accept@n exceed accept@1, so untruncated sampling should raise the yield per prompt at fixed `n` — the quantity that prices the bulk build. It also makes the corpus reflect the teacher's actual distribution rather than a truncated one, which matters because DAPO/GRPO-style work reports that truncating the tail suppresses low-probability tokens at exactly the high-entropy positions where branching happens.
- **Risks:** Temperature 1.0 with no truncation can derail a thinking model into degenerate traces, and traces run to a 4096-token cap, so tail risk compounds into wasted GPU budget. Mitigated by measurement, not assumption: the pilot reports accept@1/accept@n and `truncated_at_cap` per slice. Also, `accept_at_1` changes meaning — it now reads "one sample was accepted" rather than "greedy was accepted", so it is not comparable to any pre-2026-07-29 figure.
- **Supporting measurement:** the determinism half of the old greedy justification did not survive testing. bf16 greedy decoding is **not batch-invariant** on this project's own hardware — 1/6 prompts identical between batch-1 and batch-6 with padding eliminated, versus 6/6 in fp32 ([record](../../stage-3/history/EXPERIMENTS.md) §4). Candidate 0 was never reproducible across batch compositions the way `select` assumed.
- **Revisit when:** the pilot's accept@n comes in low, or per-slice `truncated_at_cap` rises sharply against the earlier preset — either would argue for reintroducing mild truncation. Also revisit if this corpus is ever used for importance-weighted on-policy objectives, where the sampling distribution must be recorded exactly.

<!-- logs/budget/decisions.md lines 4477-4495 -->
## 2026-07-29 — `refusal_uncertainty` is dropped from teacher-target generation

> **SUPERSEDED 2026-07-30** by "Capability scope for the dense baseline" below.
> The conclusion (refusal is not a training slice for this recipe) stands, but
> **the reasoning recorded here is not a valid basis for it.** This record
> excludes the slice because the teacher's refusals are longer than the public
> targets — and P10/P10.1 now state that a target must not be rejected or
> replaced solely because its answer is longer. The correct basis is capability
> scope and alignment tax. Read the superseding record for the reasoning; this
> one is kept for the measurements it contains.

- **Context:** The 2026-07-29 pilot scored `refusal_uncertainty` at accept@1 0.000 / accept@n 0.100, with 29 of 40 candidates rejected solely as `refusal_too_long` against `REFUSAL_MAX_WORDS = 60`. The obvious reading was a miscalibrated threshold: raising it to 100 would have lifted accept@n to 0.900, and to 150 would have made it 1.000.
- **Decision:** **Leave `REFUSAL_MAX_WORDS` at 60 and stop generating teacher targets for this slice.** The low accept rate is the guard working, not a yield problem. Refusal prompts keep their v1 public targets, which is what already happened for 9 of 10 prompts in the pilot.
- **Alternatives considered:** (a) Raise the threshold to 100 — rejected: the public targets it would displace are 13–16 words (median 15) while the teacher's refusals are 66–160 (median 87), so the change would make refusals ~6× longer on 9 of 10 prompts, a direct regression against P10 (short realtime responses) bought by relaxing a rule until a metric moved. (b) Keep generating and accept the ~0 yield — rejected as pure waste: it is the second most expensive slice per candidate (median 1,628 think tokens). (c) Rewrite the refusal rule to score terseness relative to the gold rather than an absolute word count — deferred; it is a better rule but nothing currently needs it, since the slice is no longer a target source.
- **Expected upside:** Removes the slice with the worst cost-per-accepted-sample from every future generation run at zero data loss, and prevents a regression that would have looked like an improvement in the accept-rate table.
- **Risks:** If the public refusal targets are themselves weak, this decision preserves that weakness rather than fixing it — but that is a Stage 2 data-quality question, not something teacher generation was going to solve. Revisit if refusal behavior is still the student's weakest axis after the CE/KD conflict is addressed.
- **Supporting measurement:** independently, **10 of 40 candidates (25%) answered a question squad_v2 marks unanswerable** (`"Hyrule"`, `"GameCube and Wii."`, `"the answer is December 2006"`), rejected as `not_a_refusal`. This is consistent with the teacher's measured grounding ceiling of 0.562, its lowest behavior axis, and is a second independent reason not to source refusal targets from this teacher. Full analysis: [record](../../stage-3/history/EXPERIMENTS.md) §5.
- **Revisit when:** a different teacher is used for this slice, or the refusal rule is rewritten to be gold-relative.

<!-- logs/budget/decisions.md lines 4496-4504 -->
## 2026-07-29 — `openmath` is cap-bound; the fix is a measurement, not a setting

- **Context:** The pilot scored `openmath` at accept@n 0.300 with 28 of 40 candidates rejected `truncated_at_cap` and a median `think_tokens` of exactly the 4,096 cap.
- **Decision:** Treat this as a **budget** failure rather than a correctness one, and do **not** raise the cap until the yield is measured. Record the slice as unresolved rather than fixed.
- **Alternatives considered:** (a) Raise the cap to 8,192 or 16,384 immediately — rejected: the truncated candidates are censored at exactly 4,096, so nothing in the data says whether they needed 5k tokens or 50k, and at the throughput measured the same day a 16,384 cap costs ~4× per candidate. Spending 4× on an unmeasured payoff is the kind of guess P6 exists to prevent. (b) Drop the slice like `refusal_uncertainty` — rejected: unlike refusal, the evidence says the teacher *can* do this well when it finishes (accuracy 0.750 among the 12 candidates that closed their reasoning, max 2,970 think tokens).
- **Expected upside:** A cheap, well-scoped measurement (the same 10 prompts at a raised cap) either recovers a slice where the teacher is 75% accurate, or rules it out with evidence.
- **Risks:** Longer reasoning is not automatically better reasoning; the cap raise could recover completions without recovering accuracy. The measurement must report both.
- **Revisit when:** the isolated-venv engine test is bought — the cap measurement should ride along with it rather than justify its own pod.

<!-- logs/budget/decisions.md lines 4565-4574 -->
## 2026-07-30 — OpenMath cap stays at 4,096: longer reasoning is worse reasoning here

- **Context:** The pilot left openmath at accept@n 0.300 with 28/40 candidates `truncated_at_cap` and a censored median think length of exactly 4,096. Rule R3 pre-registered that the cap rises only if 16,384 both (a) closes ≥2× as many candidates and (b) does not reduce accuracy among closing candidates.
- **Decision:** **R3 does not fire; the cap stays at 4,096.** (a) fires — closure went 0.300 → 0.850, a 2.83× improvement, and the true median trace is **6,487 tokens**, so the cap genuinely was binding. (b) fails badly — accuracy among closing candidates fell **0.750 → 0.294**.
- **Interpretation:** the candidates needing more than 4,096 tokens are the ones the teacher gets **wrong**. Raising the cap converts `truncated_at_cap` rejections into `answer_mismatch` rejections (3 → 10) rather than into accepted targets. This is the pre-registered risk — "longer reasoning is not automatically better reasoning" — measured rather than assumed.
- **Economics:** cost per accepted target **doubles**, 14,931 → 29,707 tokens, to buy a +2.5 percentage-point rise in per-candidate accept rate (0.225 → 0.250). Strictly worse per unit of usable data.
- **Alternatives considered:** (a) Raise to 8,192 as a compromise — not measured, and the mechanism argues against it: the failure is not "a bit more room needed" but "hard problems produce long wrong answers". (b) Keep the long traces as training data regardless of correctness — rejected: unverified teacher text has never been allowed into training (decision 2026-07-28), and these are measurably wrong more often than right.
- **Note on P10:** raising a cap is the opposite of a terseness constraint, so this decision does **not** reject targets for being long. It rejects them for being *wrong*; length is only how the cost was counted.
- **Risks:** measured on 10 prompts, with accuracy resting on 12 and 17 candidates. The direction (0.750 → 0.294) is far larger than that uncertainty; the exact values are not. Revisit if openmath yield becomes load-bearing — the lever is then prompt selection or a different teacher, not more tokens.

