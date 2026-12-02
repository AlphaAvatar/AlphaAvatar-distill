# Project-wide decision records

Entries owned by no stage and no experiment.

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 1-2 -->
# Budget decisions

<!-- logs/budget/decisions.md lines 4090-4103 -->
## 2026-07-28 (later) — "On-policy" means the *states* come from the student. Teacher-generated data is Stage 3, however it is produced

- **Context:** Maintainer directive: move online teacher-generated answers and student learning into Stage 3, to make the meaning of "on-policy" unambiguous. **This supersedes the two earlier 2026-07-28 records** that placed teacher generation in Stage 4/5.
- **The earlier record was internally inconsistent, and that is why this correction matters.** It named the right criterion — *"whose distribution the training states come from, not whether the teacher runs in real time"* — and then classified by the wrong one. It explicitly analysed variant 1 (teacher generates targets for the corpus's own prompts, streamed during training) and concluded the training distribution "is unchanged — off-policy prompts, teacher targets — so this is a *logistics* change, not an algorithmic one" … and then assigned it to Stage 4/5 anyway, on the grounds that it was "architecturally the same shape". Architecture and timing are not the criterion. By the record's own test, variant 1 is **not on-policy** and belongs in Stage 3.
- **Decision — one sentence per stage, no overlap:**
  1. **Stage 3 owns everything whose training states come from a fixed prompt corpus**, including teacher-generated targets, and **regardless of whether generation is offline, streamed, or interleaved with training**. Production schedule is an implementation detail, not a stage boundary.
  2. **Stage 4/5 owns only work whose training states come from the student's own distribution** — the student generates, then a teacher/verifier/reward model evaluates or corrects at *those* states. That is on-policy distillation (GKD and relatives).
  3. **The word "online" is retired as a staging term** in this project. It conflates *when* data is produced with *whose distribution it comes from*, which is the exact conflation that produced the earlier inconsistency. Use "streamed" for the schedule and "on-policy" only for the distribution.
- **What actually moves:** the teacher-generated warm-up corpus (all four of the same-day directives: unfiltered top-n, adaptive n, protocol observed from the teacher, in-stack generation) is **Stage 3 work**. The earlier "large-scale teacher generation moves to Stage 4/5 entirely" record is superseded on its *staging* claim. Its other argument — that a one-teacher corpus is not reusable across teachers, so it is not "official mixture v2" — is **unaffected and still stands**: it is an argument about artifact naming and reuse, not about which stage owns the work.
- **A constraint that survives the move, and must not be lost with it:** the earlier record's objection to *streaming* was that it "costs the hashable corpus that every comparison in this project rests on (P4/P5)". That concern is real and is **independent of staging**. Moving this work into Stage 3 does not oblige us to stream it, and if we ever do, the generated data must still be snapshotted to a hashed artifact before it trains anything — otherwise a run cannot be reproduced or compared. **Staging and reproducibility are separate questions; the earlier record conflated those too.**
- **Alternatives considered:** keep teacher generation in Stage 4/5 and define on-policy loosely enough to cover it — rejected: it makes "on-policy" mean "a model is running during training", which is already true of Stage 3's KD and therefore distinguishes nothing; split by cost or scale instead of by distribution — rejected: the same algorithm does not change stage because it got bigger.
- **Consequence for the pipeline:** Stage 4/5 is now strictly smaller and strictly better defined — it starts the first time the student's own generations become training states, and not before. Stage 3 correspondingly grows to include the warm-up corpus work.
- **Revisit when:** a proposal genuinely mixes both — e.g. teacher targets on student-generated prompts. That is a real hybrid and would need its own classification, decided by where the *states* come from.

<!-- logs/budget/decisions.md lines 4189-4202 -->
## 2026-07-28 — Large-scale teacher generation moves to Stage 4/5 entirely; the Stage 3 queue drops it

> **SUPERSEDED IN PART the same day.** Its *staging* claim is reversed: teacher
> generation is Stage 3 work regardless of scale or schedule. Its other
> argument — that a one-teacher corpus is not transferable and so is not an
> "official mixture v2" — is **unaffected and still stands**, as is its point
> that the math gap most plausibly needs better reasoning supervision.

- **Context:** The plan still had a teacher-generated corpus as a *Stage 2 prerequisite of a Stage 3 run* (pilot → bulk → trace training). Maintainer reclassified it: large-scale teacher generation belongs to Stage 4/5 outright, for two reasons — **(a) the data is not transferable.** A corpus of Qwen3-4B-Thinking traces is only useful for distilling that teacher; it cannot be applied to another model, so calling it "official mixture v2" contradicts the 2026-07-28 scope decision that the pipeline stays model-family-agnostic. The Stage 2 mixtures are public, revision-pinned, reusable data; teacher outputs are a per-teacher artifact. (This is the sharper form of the "corpus staleness" risk the proposal already carried — it is not just that a teacher change invalidates the corpus, it is that the corpus was never a property of the *pipeline* in the first place.) **(b) Generation and training can run in parallel**, which makes it an online data loop — not mainstream on-policy, since the states still come from corpus prompts rather than the student, but architecturally the same shape as Stage 4/5, where a model in the loop produces data while another trains.
- **Decision:** (1) The teacher-generated-answer work — pilot, bulk generation, and the trace-target training run — is **removed from the Stage 3 queue** and reclassified as Stage 4/5. The proposal is retitled and its status changed to deferred; nothing about its design is discarded. (2) **Option B (trace targets) stands as the design** for when that work happens; it is not cancelled, it is relocated. (3) The vLLM dependency approval and the $25–145 build defer with it — **no spend is committed**. (4) Stage 3 continues with model-agnostic work only: the data path, the objective, and the public mixture. (5) Next step is the control run (item 1); the queue after it is chosen from its results rather than pre-committed.
- **Consequence worth stating plainly:** with teacher generation deferred, Stage 3's remaining levers are unlikely to close the **math gap (+0.714)** — that axis most plausibly needs better reasoning supervision. Expect Stage 3 to move form, fluency and possibly grounding, and treat math as a Stage 4/5 target. **But one check first:** the public mixture *already contains* worked-solution targets — all 7,149 gsm8k targets carry step-by-step arithmetic (mean 53 words) and all 4,344 OpenMathInstruct targets carry full derivations (mean 204 words). So the student's 0.000 EM is **not** an absence of reasoning-style supervision. Something is stopping it from using data it already has, and the packing defect is a live suspect: an OpenMath target at ~270+ tokens plus its prompt was routinely torn at `block_len` 1024. That makes the control run a real test of the math axis too, at no extra cost — and it means the case for buying teacher traces should be re-argued *after* seeing whether the student can use the derivations it was already given.
- **Alternatives considered:** Keep the pilot as a cheap scoping run (~$3–5) — rejected for now: it scopes a build that is no longer next, and the accept rates it measures will still be there when Stage 4/5 arrives; keep a small trace corpus as a Stage 3 ablation — rejected: it would create a teacher-specific "official mixture" for a comparison that the control run may make unnecessary.
- **Revisit when:** The control run reports. If form improves but math stays at zero *and* the packing fix is shown not to be the cause, that is the evidence that buys teacher-generated reasoning at Stage 4/5.

<!-- logs/budget/decisions.md lines 4203-4225 -->
## 2026-07-28 — Online teacher generation is Stage 4/5, not Stage 3; Stage 3 gets more offline experiments first

> **SUPERSEDED the same day** by "On-policy means the *states* come from the
> student" above. This record named the deciding criterion correctly — whose
> distribution the training states come from — and then classified by a
> different one (architecture/timing), assigning to Stage 4/5 a variant it had
> itself analysed as *not* on-policy. Its analysis of the two variants stands
> and is worth reading; its **Decision (1) and (3) do not.** The P4/P5 objection
> to streaming survives as a reproducibility constraint, not a staging one.

- **Context:** Maintainer question — should a teacher that generates answers in real time and feeds them to the student *during* training count as Stage 3, or as a later stage? The instinct in the question (later stage, run more Stage 3 experiments first) is the one adopted here, and the reason is worth stating precisely because "online" is the wrong axis to decide on.
- **The distinction that actually decides it — whose distribution the training states come from, not whether the teacher runs in real time.** This project *already* runs the teacher inside the training loop: Stage 3's KD forwards the same packed blocks through the teacher every step and takes full-vocab distributions, with no cached logits. Teacher-in-the-loop is not the new thing. Two very different proposals hide behind "online generation":
  1. **Teacher generates targets for the corpus's own prompts, streamed during training.** The training distribution is unchanged — off-policy prompts, teacher targets — so this is a *logistics* change (fuse corpus building into the training job), not an algorithmic one. It buys wall-clock and costs the hashable corpus that every comparison in this project rests on (P4/P5).
  2. **Teacher generates or scores at states the student produced.** Now the states come from the student's own distribution, which is the definition of on-policy distillation (GKD and relatives). That is Stage 4 (collect the rollouts) plus Stage 5 (the objective) in AGENTS.md 4.6/4.7, and it is a genuinely different algorithm, not a faster pipeline.
- **Decision:** (1) Real-time teacher generation feeding the student is **Stage 4/5 work** and stays there; it is recorded as the intended architecture for that stage, where interleaving is the point rather than an optimisation. (2) **Stage 3 keeps offline, hashable corpora** — one artifact, one hash, one config field changed per comparison. (3) Variant 1 above (streaming the corpus into training) is **not adopted even as an optimisation**: it trades the property that makes Stage 3 results comparable for wall-clock we do not currently lack. (4) Stage 3 continues with the experiment queue below before any on-policy work starts.
- **Why this order, beyond taxonomy:** option B is unvalidated — no evidence yet that trace targets help this student at all. Introducing on-policy generation now would confound "traces help" with "on-policy helps" in the same run, and the project's own record (2026-07-26) already notes that Stage 4 inherits and amplifies whatever defects Stage 3 leaves. Fixing the offline student first is what makes the on-policy stage interpretable.
- **Stage 3 experiment queue, in order:**
  1. **Packing/`block_len` control — and it is not optional bookkeeping.** The packing change plus the p90=1508 finding mean the current baseline was training on torn samples; a trace run compared against it would confound "traces" with "no longer torn". Re-run `s2v1_from_init`'s recipe with **only the data path changed** (best-fit packing, `block_len` 2048, `blocks_per_step` 8 so tokens/step and the total token budget are *identical* — P6 budget-matched, same 2700 steps, same seed). Hypothesis: grounding and multi-hop axes improve, because those are the long slices that were being cut.
  2. **Run-to-run variance**, still unmeasured and now more load-bearing than ever: the headline metric is a composite of rates over 7–76 prompts, so without a noise floor a "win" is not readable. Rides on the same pod as (1).
  3. **The trace-target run (option B)**, compared against (1) as its baseline rather than against the old torn-sample runs.
  4. **Kernel benchmark** (pre-registered in the kernel decision) as a rider on whichever session runs (3), since it needs the production `block_len`.
- **Revisit when:** (3) has a verdict — if trace targets move the behavior scorecard, on-policy becomes the next lever and this record's Stage 4/5 plan is what gets proposed.

<!-- logs/budget/decisions.md lines 4226-4244 -->
## 2026-07-28 — Efficient training kernels: measure before adopting; the logits path is the target, not attention

- **Context:** Maintainer suggestion to introduce a kernel library (e.g. `flash_attn`) for training. Longer blocks under option B make this timely — attention is O(L²), so 1024 → 4096 multiplies attention work 16× while everything else grows 4×. Before adding a dependency, two facts were checked. **(1) Attention is probably already fused:** the trainer never sets `attn_implementation`, so transformers picks its default, which is `sdpa` — torch's `scaled_dot_product_attention`, which dispatches to flash/memory-efficient CUDA kernels. So the honest baseline for FlashAttention-2 is SDPA, not naive attention, and the gain is incremental rather than transformational. **(2) The dominant cost here is not attention at all — it is the logits.** The student's vocabulary is 151,936, so one logits tensor is `micro_blocks × block_len × 151,936 × 2 bytes`, and full-vocab KD materializes it **twice** (student and teacher):
  | | micro_blocks 4 | 2 | 1 |
  |---|---|---|---|
  | block_len 1024 | 1.24 + 1.24 GB | 0.62 + 0.62 | 0.31 + 0.31 |
  | block_len 2048 | 2.49 + 2.49 GB | 1.24 + 1.24 | 0.62 + 0.62 |
  | block_len 4096 | **4.98 + 4.98 GB** | 2.49 + 2.49 | 1.24 + 1.24 |
  plus the fp32 log-softmax working set on top. A 0.6B student with a 152k vocab spends most of its activation memory on the vocabulary projection, not on attention.
- **Decision:** (1) Add a recorded `attn_implementation` knob (`sdpa` default, `flash_attention_2` opt-in) rather than a dependency — it is passed through to transformers and written into the run manifest, because attention kernels change numerics and a comparison must not silently switch them (P4/P9). (2) **No kernel library is adopted yet.** AGENTS.md 2.3 forbids a new kernel path without a baseline comparison plan, and P12 makes `flash-attn` and Liger heavy-dependency approvals. (3) The candidates are ranked by expected value *for this trainer*, and the next GPU session runs the benchmark below before anything is adopted:
  1. **Chunked / fused linear+CE+KD** — the biggest win by the table above. Computing logits per position-chunk from hidden states (with recompute in backward) removes the 2×[B,L,V] peak; Liger Kernel's fused-linear-cross-entropy is the packaged version, and a pure-PyTorch chunked version needs **no new dependency at all**. Try the dependency-free version first.
  2. **FlashAttention-2** — measured against SDPA, on the real block length. Note the varlen path that gives FA2 its largest packing win is *not applicable here*: cross-block attention is deliberately kept (decision 2026-07-28), so we want dense causal attention over the whole block, which is exactly what SDPA already does well.
  3. **Fused RMSNorm / SwiGLU / RoPE** (Liger, Triton) — moderate, uniform gains; only worth a dependency if 1 and 2 are already taken.
  4. **`torch.compile`** — free to try, but two models in one step and a changing block composition make graph breaks likely; measure, do not assume.
- **Benchmark protocol (pre-registered):** one config, one seed, ~50 steps at the production `block_len`, measuring tokens/s, peak allocated memory, and loss-curve agreement against the unfused baseline over the same steps. A kernel change is adopted only if it (a) improves throughput or memory materially, (b) leaves the loss curve within run-to-run noise of the baseline, and (c) is recorded in the run manifest so results before and after are never mixed. Any adopted path must also survive `eval_ppl` agreeing with the baseline checkpoint to the logged decimals.
- **Alternatives considered:** Adopt `flash_attn` immediately — rejected: it would be measured against an already-fused SDPA baseline, and the packing decision removes its best use case; adopt Liger wholesale — rejected for now, because its headline feature (fused linear CE) has a dependency-free equivalent worth trying first; do nothing until throughput hurts — rejected: the option-B block length makes this the moment the numbers change, which is exactly when to measure.
- **Where to look first (maintainer pointer, 2026-07-28):** read a minimal reference implementation before importing a framework — [nanochat](https://github.com/karpathy/nanochat) assembles a full training/inference stack in ~8k LOC with deliberately few dependencies, so it shows which kernels earn their place in a small codebase and how they are called. That is the cheaper first move than adopting a kernel library and discovering later which 5% of it was needed.
- **Revisit when:** The next GPU session runs the benchmark, or the teacher KD forward becomes the throughput bottleneck at the production block length.

<!-- logs/budget/decisions.md lines 4268-4276 -->
## 2026-07-28 — The teacher is evaluated and used in its native thinking mode; never forced into non-thinking

- **Context:** The README figure has a student point and no ceiling, because the teacher has never been scored on `eval_behavior_v0`. The obvious cheap fix — and what the teacher-generated-answer proposal specified for data generation — was to prefill a closed `</think>` so Qwen3-4B-**Thinking**-2507 answers directly: ~10× less decode per sample, and it matches the empty-think convention the student is trained on (decision 2026-07-21). An implementation of that was started and **reverted before commit** on the maintainer's instruction: *this is a distillation framework, so evaluation and training must judge the teacher on its actual capabilities, not on a mode we suppressed to save money.* The objection is also methodological: with the think block suppressed, a poor accept rate on the math slices would have been attributed to the teacher when it was an artifact of our prompt convention — the plan would have measured itself.
- **Decision:** (1) **The teacher always runs in its native thinking mode**, for behavior evaluation and for training-data generation alike. No prefill, no forced-direct-answer mode, in this project's code or plans. (2) The teacher's `eval_behavior_v0` scorecard is produced with **no prefill and `--max-new-tokens 4096`** so a 1k–3k-token trace fits, with the truncation rate reported rather than hidden; the harness already supports this with no code change. (3) **Mode and token budget are recorded in every scorecard**, and a thinking row is never silently compared with a direct-answer row. The student keeps its own convention (it answers directly — that is a *student* design choice tied to the realtime latency target, not a constraint on the teacher), so the comparison is "same prompts, each model in its native mode", stated wherever the numbers appear. (4) **Cost consequences are accepted and surfaced, not engineered away**: candidates cost ~1.65k tokens instead of ~150, so bulk generation moves from $6–11 to **$25–145** depending on n and slice scope, and the pilot now also measures the thinking-length distribution — the dominant unknown. Scope is cut by lowering n or dropping slices, never by suppressing reasoning. (5) The teacher scorecard (≈1 h, ~$1–1.5) is separated out as the first, cheapest approval item: it is what puts the teacher into the comparison, and nothing else depends on it.
- **Alternatives considered:** Prefill `</think>` for evaluation only — rejected: it hands the teacher `think_closed` for free while the student must earn it, and it measures the convention rather than the model; score the teacher at the student's 512-token cap — rejected: it truncates mid-thought, scores ~0 on every axis, and would be a false result rather than a missing one; measure on the CPU dev box to avoid the spend — rejected: 76 prompts × ~1.5k tokens at the box's measured 1–3 tok/s is 10–40 h on the development machine; keep the teacher out of the figure until the corpus work is funded — rejected by the directive, and the ceiling is the most useful single number the figure can gain.
- **Expected upside:** The figure gets a real ceiling instead of a dashed line, and the distillation targets come from the teacher we actually have rather than a hobbled version of it. It also removes a silent confound from the accept-rate gates that were about to drive a five-figure-token spending decision.
- **Risks:** Cost, stated above — this directive is what makes the bulk corpus expensive, and the honest levers are n, slice scope and prompt count. Protocol asymmetry: the teacher reasons and the student does not, so `answer_words`, `truncated_at_cap` and latency are not comparable across the two rows; only the answer-quality axes are. If the trace ever becomes the training target (open question in the proposal, options A/B/C), targets grow ~10×, blocks are packed at `block_len` 1024 so a trace spans blocks, and the same step budget covers roughly a tenth of the samples — a different experiment, not a variant.
- **Revisit when:** The teacher scorecard lands (gives the ceiling and the real trace-length distribution), or the maintainer decides the target-text question in favour of training on traces.

<!-- logs/budget/decisions.md lines 4286-4294 -->
## 2026-07-28 — No optimization records during the baseline; the first record point is defined

- **Context:** Four Stage 3 runs now have reproducible records (s1, the sizing A/B, `s2_blocks_v1`, the start-point ablation), and "should any of them become a README Optim record entry?" has been the standing open decision since 2026-07-27, when the maintainer held. The maintainer has now decided the rule rather than the instance.
- **Decision:** (1) **No experiment enters the README Optim record history at this stage.** Everything currently being run is baseline construction, not a record. (2) **The first record point is created only after all phases of the baseline program are complete and the results are satisfactory to the maintainer** — read as the current dense baseline carried through Stage 6 deployment validation (AGENTS.md 4.8). At that point the first entry is written from the existing logs, and it is explicitly the *first* record, not a backfill of intermediate runs. (3) Nothing changes for experiment logs, decision records, manifests, the run table or the trend figure — those are the evidence base and stay as they are; the constraint applies only to the public record table. (4) Agents must not add a record entry on their own initiative before then, and the standing open decision is closed.
- **Alternatives considered:** Backfill the four reproducible Stage 3 runs as records now — rejected: a leaderboard of intermediate baseline points invites cross-recipe comparisons the runs were never designed to support (different lineages, different mixtures, one run per arm, no variance estimate), and it would freeze a moving recipe into a public record; add a "provisional records" table — rejected: the same problem with an extra caveat sentence, and it blurs the AGENTS.md 3.8 distinction that makes records worth anything; keep deciding case by case — rejected: the maintainer wanted a rule, and a rule stops each run's write-up from re-litigating it.
- **Expected upside:** The record table keeps its meaning — the first entry will be a completed, deployment-validated baseline rather than a snapshot of work in progress. It also removes a recurring decision from every experiment write-up.
- **Risks:** "All phases complete and satisfactory" is a maintainer judgment, not a mechanical gate; the reading above (through Stage 6) is written down so it can be corrected cheaply if a narrower scope was meant. Public numbers still exist in the README run table and trend figure — they are framed as attempts, not records, and that framing must be preserved.
- **Revisit when:** The baseline reaches Stage 6 with satisfactory results (write the first record then), or the maintainer changes the rule.

<!-- logs/budget/decisions.md lines 4295-4309 -->
## 2026-07-28 — Scope: the methods must generalize to all model families; the current run is the dense baseline

- **Context:** Maintainer directive: theoretically every method that proves optimal here should apply to any model type — VLM, Omni-model, MoE, and others — not only to a dense text LLM. The repository has been built entirely around one instance (Qwen3-4B-Thinking-2507 → 0.6B dense), so the directive is about what the *core* is allowed to assume.
- **Decision:** (1) The algorithm core stays **architecture-agnostic by policy** (AGENTS.md P3): family-specific knowledge belongs in model recipes, and any new core code must fail loudly on an unsupported architecture rather than silently assume the dense-text layout — the pattern `collect.py` already uses (`"Layer {idx} has no mlp.down_proj; unsupported architecture"`). (2) The current run is recorded as **a baseline instance whose job is to validate the method**, not as the project's target model. (3) **No claim of VLM / Omni / MoE support** appears anywhere public until one is implemented *and* validated (P14); the README states intent only, and `logs/supported_models.md` gains no speculative rows. (4) Generalization is **not** implemented pre-emptively (P2, P8): no plugin layer, no abstract base classes, no second-family scaffolding until a second family is actually attempted. (5) The porting surface is inventoried now so a future agent starts from facts rather than a re-audit — see below.
- **Current dense-text assumptions, audited 2026-07-28** (this is the work a second family would have to do):
  - `student.py` constructs `Qwen3Config` / `Qwen3ForCausalLM` directly — text causal LM only, no encoder or router state.
  - `sandwich.py` assumes one residual stream and per-layer `self_attn.{q,k,v,o}_proj` + `q_norm`/`k_norm`, a dense SwiGLU `mlp.{gate,up,down}_proj`, GQA with equal KV-head counts, and tied embeddings. Depth merging maps teacher layer spans to student layers; an MoE router has no defined behaviour under that merge.
  - `collect.py` hooks `mlp.down_proj` per layer and assumes a single `intermediate_size` — for MoE the neuron-importance statistic would have to become per-expert (plus router-load statistics), and the fixed-size cache argument would change.
  - `data.py` and `behavior.py` are text-chat specific (Qwen3-Thinking template, character-offset loss masks, text-only scorers) — a VLM/Omni corpus adds non-text token spans that neither the mask logic nor the scorers currently model.
  - `quant.py` (INT8 fake-quant over Linear weights) and `train.py` (packed-block CE + full-vocab KD) are the least family-specific parts; both should port with scope-regex changes rather than redesign.
- **Alternatives considered:** Generalize the core now (introduce an architecture-adapter layer before a second family exists) — rejected: premature abstraction against a single validated example, and P1/P2 say build structure when a milestone needs it; declare the project dense-text-only — rejected by the directive; start a second family in parallel — rejected: nothing is validated end to end yet (P8), and it would double the surface while the baseline is still moving.
- **Expected upside:** The eventual claim is about a *method*, not about one checkpoint, and the audit above means the first port starts from a concrete list instead of a discovery phase. It also sharpens the record policy above: the baseline exists to prove a method that is meant to travel.
- **Risks:** "Theoretically applies to all families" is an intent, not a result — the specific recipe (activation-PCA projection, sandwich transplant, FFN top-k, span merging) has *no* evidence yet on MoE routers, vision/audio encoders, or cross-modal residual streams, and MoE in particular breaks the FFN-importance assumption the current Stage 1 leans on. Nothing in the README may read as if it does. There is also a standing tension with P1: keeping the core general must not become a plugin system built on speculation.
- **Revisit when:** The dense baseline completes (Stage 6), or a second family is actually attempted — at which point the audit list above becomes the work plan.

<!-- logs/budget/decisions.md lines 4359-4367 -->
## 2026-07-26 — GPU pod provisioning: expose TCP 22 explicitly, verify readiness via GraphQL/SSH, prefer local disk and L40S

- **Context:** The `s2_blocks_v1` session stalled twice on what looked like RunPod failing to start containers (`uptimeSeconds: 0`, `ssh info: "pod not ready"`). Investigation showed **both signals are broken, and the pods were healthy**: `runpodctl` 2.7.1 never populates `uptimeSeconds` (GraphQL `runtime.uptimeInSeconds` reported 509 s on the same pod), and `ssh info` reports "pod not ready" whenever no public TCP 22 mapping exists — which is permanent if the pod was created without `--ports "22/tcp"`. Port 22 was apparently exposed by default before 2026-07-26. Cost of the misdiagnosis: ~$0.95 in healthy pods deleted, plus a paused session. Full evidence: `logs/experiments/2026-07-26_runpod_pod_readiness_misdiagnosis.md`.
- **Decision:** (1) Always create pods with `--ports "22/tcp,8888/http"`. (2) Judge readiness from GraphQL `pod.runtime` (`null` = still starting; poll until a `tcp`/`privatePort 22` entry appears), and treat a real SSH connection as the only ground truth — never the CLI `uptimeSeconds`, and never an "N minutes at zero uptime" deletion rule. (3) Recover a portless pod in place with `pod update --ports` + `pod restart` instead of re-allocating. (4) Prefer **pod-local disk**: create with a large `--container-disk-in-gb` and `--volume-in-gb 0`, because a `/workspace` network volume can land on MooseFS, which serves stale reads after write bursts (observed in the 2026-07-22 s1 run) and silently ignores `chmod` (a 600 secret file stayed 666). (5) Prefer **L40S** for Stage 3 recovery runs so throughput/memory stay comparable with the s1 and A/B runs; RTX 6000 Ada is a verified fallback that must be noted in the experiment log.
- **Alternatives considered:** Escalating GPU type/image/region on apparent stalls — this is what produced the false failure streak, since none of those was ever the variable; keeping the MooseFS pod and relying on sha256 verification — workable (the s1 run did it) but leaves `post_run.sh`'s write-then-immediately-read checkpoint/eval/hash sequence exposed to stale reads for no benefit; rewriting the session scripts to run from `/root` — would have diverged an already hash-verified, setup-proven bundle mid-session.
- **Expected upside:** Removes a failure mode that has now cost two sessions and ~$0.95, and removes the stale-read and chmod hazards from the artifact/eval path.
- **Risks:** GraphQL is an unofficial-ish surface for this check and its schema could change (the CLI wraps it, so it is not more fragile than the CLI); `--volume-in-gb 0` means no persistence across pod deletion, which is acceptable because artifacts are uploaded to the private HF repo before teardown; a large container disk is billed but negligible at session length.
- **Revisit when:** `runpodctl` is upgraded (recheck whether `uptimeSeconds` is fixed and whether port 22 is exposed by default again), or a run needs persistence across pod restarts.

<!-- logs/budget/decisions.md lines 4422-4430 -->
## 2026-07-13 — Student architecture target: ~0.6B-class, Qwen3-0.6B geometry

- **Context:** Stage 1 was blocked on the student architecture decision. User chose among ~1.7B / ~1B / ~0.6B options.
- **Decision:** Student target is **hidden 1024, 28 layers, FFN intermediate 3072, 16 Q heads / 8 KV heads, head_dim 128, tied embeddings, vocab 151936** — the same geometry as Qwen3-0.6B (~0.6B params, ~6.7x compression of the 4B teacher).
- **Alternatives considered:** ~1.7B-class (Qwen3-1.7B geometry, recommended for pipeline de-risking) and ~1B-class (hidden 1536, 24 layers). User selected the aggressive target.
- **Expected upside:** Best realtime latency/memory for the AlphaAvatar deployment goal; Qwen3-0.6B is an exact-geometry open baseline for comparison; small enough to train/recover cheaply.
- **Risks:** 6.7x compression is aggressive — a weak first result may reflect the compression ratio rather than pipeline bugs. Depth 36→28 and width 2560→1024 both compress simultaneously.
- **Revisit when:** Stage 3 recovery plateaus below a useful quality bar, suggesting the ratio (not the method) is the bottleneck.

<!-- logs/budget/decisions.md lines 4431-4439 -->
## 2026-07-13 — Precision policy: BF16 training, INT8 deployment target

- **Context:** AGENTS.md P9 requires choosing deployment numerics before serious training.
- **Decision:** Initialize and recover in BF16; record INT8 (weight, with activation quantization to be decided at Stage 6) as the deployment target. Add fake-quant/INT8 evaluation from Stage 3 onward; quantization-sensitive calibration samples go into Stage 2 data groups.
- **Alternatives considered:** INT4-first (more aggressive, more complexity before the pipeline is proven); defer decision (risks Stage 3 rework).
- **Expected upside:** Simplest proven-numerics path for the first experiment while keeping deployment awareness on the roadmap.
- **Risks:** If the final runtime demands INT4, INT8-oriented recovery may need a QAT follow-up stage.
- **Revisit when:** Stage 6 target runtime/hardware is fixed, or INT8 eval shows unacceptable degradation.

<!-- logs/budget/decisions.md lines 4449-4457 -->
## 2026-07-12 — Teacher model: Qwen3-4B-Thinking-2507

- **Context:** First dense-model compression experiment needs a teacher. User directed the choice explicitly.
- **Decision:** Use `Qwen/Qwen3-4B-Thinking-2507`, pinned to revision `768f209d9ea81521153ed38c47d515654e938aea`, as the Stage 0 teacher.
- **Alternatives considered:** None weighed; teacher was user-specified.
- **Expected upside:** A capable 4B reasoning ("thinking") teacher that fits in 30 GB RAM on the CPU dev box and downloads to local HF cache (~7.6 GB), enabling CPU-only Stage 0 activation collection before any GPU spend.
- **Risks:** Student architecture target not yet chosen, so compression ratio and deployment precision are undefined. Thinking-style teacher may have long reasoning traces that differ from realtime deployment distribution.
- **Revisit when:** Choosing the student architecture target, or if the teacher proves mismatched to the realtime/quantized deployment goal.

<!-- logs/budget/decisions.md lines 4505-4534 -->
## 2026-07-30 — Capability scope for the dense baseline, and where refusal sits

> **REFINED 2026-10-16** by "Maintainer clarification: the primary target is
> fluid reasoning" below. The primary target is now fluid reasoning and adaptive
> problem-solving (AGENTS.md P10.2), and `code_math` and `multihop_qa` are
> re-declared as mixed-capability groups for future mixtures. This table stays
> the record of how the frozen mixtures were classified when they were built.

- **Context:** The maintainer added the alignment-tax / selective-capability-transfer principle (AGENTS.md P3, P10, P10.1). It changes both the framing of the 2026-07-29 refusal decision and the standing of the mixture as a whole. The earlier record reached a defensible conclusion by an invalid route: it excluded refusal because the teacher's refusals are ~6× longer than the public targets, and length is now explicitly not a reason to reject a target.
- **Decision:** Declare the capability scope of the `qwen3-4b-thinking-distill` recipe, and classify every Stage 2 data group against it:

  | group | class | rationale |
  | --- | --- | --- |
  | `code_math` (gsm8k, openmath) | **primary capability transfer** | reasoning and problem-solving — the declared target |
  | `multihop_qa` | **primary capability transfer** | multi-step reasoning over retrieved evidence |
  | `rag_evidence` | **supporting capability** | evidence grounding is a demonstrated dependency of the agent-decision target, not an end in itself |
  | `tool_calling` | **supporting capability** | agent-decision target requires parseable tool invocation |
  | `instruction` | **supporting capability** | carries the chat protocol the other groups are expressed in |
  | `long_context` | **supporting capability** | dependency of RAG/multi-hop at deployment lengths |
  | `short_realtime` | **evaluation-only** (provisional) | realtime quality is a systems property (P10); no measured evidence it needs a training slice |
  | `refusal_uncertainty` | **evaluation-only** | out of the declared target scope; see below |

- **Refusal, framed correctly:** refusal is **not** excluded for being verbose, and **not** included for being a standard capability category. It is evaluation-only because it is outside this recipe's declared target (reasoning, problem-solving, agent decision) and no product or safety requirement currently makes it mandatory. It therefore consumes student capacity, tokens and optimization pressure without serving the primary objective — the alignment tax is not justified for this baseline. The safety guard rail is preserved: refusal remains scored in `eval_behavior_v0` and any regression is visible there.
- **If refusal is ever trained:** it uses the **teacher's native protocol** and the **same generic hygiene and quality rules as every other included slice** — no refusal-specific word limit, no forced terseness, no fallback to a public target. Inclusion requires either an explicit product/safety requirement or a measured ablation showing the primary reasoning metrics do not regress unacceptably.
- **Alternatives considered:** (a) Keep refusal as a training slice for coverage — rejected: coverage is not a justification under P10.1, and this recipe's target does not include it. (b) Train refusal with the current terseness rule — rejected twice over: it violates P3 (framework-level special handling of a semantic category) and P10 (length as a quality gate). (c) Drop refusal from evaluation as well — rejected: scope reduction must not silently remove a safety guard rail.
- **Expected upside:** Mixture weight, generation budget and evaluation attention concentrate on the declared target instead of being spread evenly over teacher behaviours. Removes the most expensive slice per accepted sample from generation runs at no cost to the target capability.
- **Risks:** A student never trained on refusal data may refuse poorly or not at all, and the evaluation guard rail will show that without fixing it. This is an accepted, recorded scope decision rather than an oversight. Revisit if a product requirement appears, or if grounding/hallucination behaviour on unanswerable inputs becomes a deployment blocker.
- **Consequence for `short_realtime`:** classified evaluation-only **provisionally** and flagged as unverified. It is currently in the trained mixture, so this is a claim about where it *should* sit, not a description of what has been trained. Moving it requires a mixture change and an ablation; recorded here so the classification is explicit rather than assumed.
- **Revisit when:** the capability scope changes, a safety/product requirement is added, or an ablation measures the tax of any of these groups.

<!-- logs/budget/decisions.md lines 4535-4546 -->
## 2026-07-30 — Refusal-specific rules in the algorithm core are technical debt (P3)

- **Context:** AGENTS.md P3 now states that the algorithm core must not hard-code refusal-specific target text, generic word-count limits, or fallback-to-public-target rules; such constraints belong to a model recipe, dataset contract, or evaluation config.
- **Decision:** Record the existing violations as debt and do **not** refactor them in the same change as the principle update. They are inert for the current plan — refusal is evaluation-only, so the refusal verifier rule no longer runs in a corpus build — and a refactor touching the verifier would need its own tests and would not change any measurement.
- **The violations, concretely:**
  - `src/aadistill/verify.py`: `REFUSAL_MAX_WORDS = 60` (refusal-specific word limit); `MAX_ANSWER_WORDS = 600` (generic word-count limit applied to every slice via `hygiene_reason`); the `refusal` rule itself, which encodes a product preference for terseness inside a *correctness* check.
  - `scripts/generate_teacher_answers.py`: the fallback that keeps the v1 public target when no candidate verifies.
- **Alternatives considered:** (a) Refactor now — rejected as scope creep against a records-only request, and it would mix a principle change with a behaviour change in one commit. (b) Leave it unrecorded — rejected: undocumented debt against a stated principle is exactly what P14 forbids.
- **Direction when it is done:** correctness rules stay in the core; form/terseness constraints move to a per-slice dataset contract expressed in config, so a slice that genuinely requires a constrained form declares it rather than inheriting a framework default. `MAX_ANSWER_WORDS` should become a runaway-generation guard expressed in tokens against the cap, not a quality gate in words.
- **Risks:** While the debt stands, any future slice added to teacher generation silently inherits a 600-word answer ceiling that P10 says must not be a quality gate. Anyone adding a slice must check this first.
- **Revisit when:** a slice with a genuine form requirement is added, or refusal is reconsidered for training.

<!-- logs/budget/decisions.md lines 4547-4564 -->
## 2026-07-30 — vLLM adopted for Stage 3 offline corpus, banned for Stage 4/5 rollouts

> **SUPERSEDED same day** by "Rollout engine selection is reopened" below
> (maintainer correction). The **measurements** stand. The **rule does not**:
> it made exact greedy token agreement with HF an adoption gate, and on that
> basis assigned HF to Stage 4/5 permanently on the strength of a single
> measured alternative. Both halves are wrong — token equality is not a
> prerequisite for on-policy training, and one comparison cannot select a
> standing backend. Read the superseding record.

- **Context:** The isolated-venv test measured an vLLM 0.11.0 server at **213.9 tok/s / $2.27 per 1k prompts** against the in-stack path's **40.4 tok/s / $12.33** — 5.3× faster, 5.4× cheaper — while agreeing with the in-stack reference on **0 of 8 prompts** (median first divergence at token 260). Rule R2 (≥3× throughput) fires; rule R1 (≥0.90 agreement) fails, so `decision.json` mechanically records `winner: hf`.
- **Decision:** Split adoption by stage, as the pre-registration's §8 table prescribed for exactly this outcome. **Stage 3 offline teacher-target generation uses the isolated-venv vLLM server. Stage 4/5 rollouts use the in-stack path only.** The engine is recorded in every corpus manifest (`decoding.engine`), because two corpora built by different backends are not interchangeable.
- **Why the split is principled and not a relaxation of a failed rule:** R1 exists because Stage 4/5 trains on data *the model itself produced*, so a rollout engine that is a different policy from the trainer makes "on-policy" a fiction. That argument does not transfer to Stage 3 offline targets, where the requirement is not "the trainer would have emitted these tokens" but "the teacher emitted them and the verifier accepted them" — correctness is checked directly, per candidate, by `aadistill.verify`.
- **Alternatives considered:** (a) Adopt vLLM everywhere — rejected: agreement 0.000 disqualifies it precisely where policy identity matters, and vLLM is also *less* batch-invariant than in-stack (4/8 vs 7/8 identical). (b) Reject it everywhere on R1 — rejected: that would discard a 5.4× cost reduction on a stage whose correctness is verified independently, on the strength of a property that stage does not need. (c) Wait for a bitwise-consistent train/inference setup — deferred: it exists upstream but needs a CUDA-13 host, which this hardware is not.
- **Integration cost, measured:** the isolated venv works only when pinned — vLLM **0.11.0** (latest 0.26.0 is blocked by the host's CUDA-12.8 driver, not by Python), **transformers==4.57.1 inside that venv** (uv resolves 5.14.1, which removed an API vLLM 0.11 calls), and `/opt/vllm-venv/bin` on the spawned subprocess's PATH for `ninja`. Plus a separate process to supervise. Real but bounded, and now written down.
- **Risks:** A Stage 3 corpus built on vLLM is not reproducible by the in-stack path token-for-token — but the corpus was already the artifact (P5), since even greedy bf16 decoding is not batch-invariant on either engine. The new risk is *mixing*: a corpus assembled from both backends would be internally inconsistent. Mitigated by recording the engine per manifest and building any one corpus with one backend.
- **Revisit when:** a CUDA-13 host is available (enabling current vLLM and its bitwise-consistent path), or if Stage 3 targets ever feed an importance-weighted objective that needs the sampling policy to match the trainer.

<!-- logs/budget/decisions.md lines 4575-4591 -->
## 2026-07-30 — Rollout engine selection is reopened; HF `generate` is retired as the production path

- **Context:** Maintainer correction to the same day's engine decision. That record used exact greedy token agreement (0/8 vs the in-stack reference) as an adoption gate, concluded `winner: hf`, and split adoption by stage — vLLM for Stage 3, HF for Stage 4/5 permanently. Two things are wrong with it. **(a)** Byte-for-byte agreement with the training stack is not a prerequisite for on-policy training; modern LLM RL systems routinely pair an inference-optimized rollout engine with a separate training backend and correct the mismatch explicitly. **(b)** Only HF in-stack and one pinned vLLM build were ever measured, so nothing in the data supports selecting a *permanent* Stage 4/5 backend.
- **Decision:**
  1. **Do not declare HF the winner on the strength of 0/8 agreement.** The mechanical `winner: hf` in `artifacts/bench/engines_v1/decision.json` is retained as the honest output of the rule that was pre-registered, and that rule is now retired.
  2. **vLLM 0.11.0 is recorded as the first measured engine, not the engine choice.** It stays a viable candidate on its measured 5.29× throughput / 5.4× cost advantage, but is **not adopted** until compared against at least one further serious candidate — **SGLang deterministic mode** in particular, where technically feasible on the available driver.
  3. **HF `model.generate` is retired as the planned production rollout path.** It remains a reference implementation, a debugging path, a small-scale correctness oracle, and a fallback when no efficient engine is available.
  4. **Exact token agreement is removed as an adoption gate**, replaced by: correct token-in/token-out transport; exact recording of rollout token IDs; rollout log-prob availability; measured KL / importance-ratio distribution against the trainer policy; bounded off-policy rate and staleness; stable corrected training in a small Stage 4/5 pilot; and throughput, cost and operational reliability.
  5. **Stage 4/5 is designed around asynchronous generation with explicit rollout correction**, not synchronous in-process generation.
  6. **Corpus and rollout snapshots stay hashed artifacts** (P4/P5) — unchanged, and now load-bearing, since the recorded tokens are the ground truth a correction term is computed against.
  7. **No bulk corpus is built yet.** The engine benchmark proposal is revised first to compare rollout engines and to define the importance-sampling/correction experiment.
- **Alternatives considered:** (a) Keep the stage split as a conservative interim — rejected: it reads as policy, would shape Stage 4/5 design around a synchronous HF path, and is built on a gate now known to be wrong. (b) Adopt vLLM outright on throughput — rejected for the same reason the original decision was wrong in the other direction: one measured alternative is not a comparison. (c) Keep exact agreement as a *secondary* diagnostic — retained in this weaker form only; divergence remains worth logging as a mismatch signal, but it gates nothing.
- **Expected upside:** The rollout path becomes a reusable, efficient service shared across Stages 3–5 instead of a per-stage compromise, and the train/inference mismatch becomes a measured, corrected quantity rather than something avoided by giving up 5.3× throughput.
- **Risks:** Importance-sampling correction has its own failure modes — high-variance ratios, silent clipping, staleness drift — and adds machinery the project does not yet have (no log-prob path exists in `aadistill.engines` today). These are why the pilot in the revised proposal has to demonstrate *stable corrected training*, not merely a measured KL.
- **Code implication, not yet built:** the `Engine` interface returns tokens only. Rollout log probabilities, policy/checkpoint version stamping, and a hashed rollout-snapshot format are required additions before any Stage 4/5 pilot.
- **Revisit when:** the revised benchmark has compared at least two rollout engines under a fixed budget and the correction experiment has produced a stability bound.

<!-- logs/budget/decisions.md lines 4592-4608 -->
## 2026-07-30 — vLLM 0.11.0 is not a measurement of vLLM; benchmark in engine-native environments

- **Context:** Maintainer correction. The 2026-07-30 session recorded vLLM **0.11.0** as "the first measured engine" after vLLM **0.26.0** — the current stable release — failed to start. That framing is wrong: 0.11.0 was reached by pinning *backwards* until the engine fit the training image, and the gap to 0.26.0 is large enough that scheduler, kernels, CUDA-graph behaviour, throughput, log-prob support and operational characteristics may all differ materially. A compatibility build is not the engine.
- **Root cause of the 0.26.0 failure, restated:** it was an **environment-selection failure, not an engine result.** The host ran driver 570.124.06 / CUDA 12.8; current vLLM targets CUDA 13, which requires driver **>=580**. An isolated Python venv cannot repair a host-driver mismatch — the earlier log said as much and then drew the wrong conclusion from it anyway.
- **What made it avoidable:** `runpodctl pod create` accepts **`--min-cuda-version`**, and RunPod's `allowedCudaVersions` includes **13.0**. The pod was created without that constraint and landed on a CUDA-12.8 host by chance. L40S hosts with driver 580.95.05 / CUDA 13.0 do exist, so the GPU was never the problem — the unconstrained host selection was.
- **Decision:**
  1. **vLLM 0.11.0's numbers are retained as measurements of that build only** and are not carried forward as "vLLM's" throughput, cost or log-prob behaviour. The 5.29× figure is a property of an obsolete compatibility build on a mismatched host.
  2. **Benchmark every engine in its own current official image**, on hardware and drivers that image supports: `vllm/vllm-openai:v0.26.x`, `lmsysorg/sglang:v0.5.x`. Never force an engine onto the training image, never downgrade an engine to fit it.
  3. **Select host, GPU and image before launch** from engine requirements and cost. Do not inherit the previous session's L40S+cu128 image by default.
  4. **An infrastructure failure is not an engine loss.** If SGLang cannot be run on available infrastructure, substitute another serious candidate rather than recording a loss.
  5. **HF `model.generate` no longer consumes a benchmark arm.** It is a small reference/debug scorer, used where trainer-policy log-probs are needed and nowhere else.
  6. **Pin and report per arm:** engine version/commit, image digest, CUDA runtime, host driver, torch, transformers, GPU architecture, dtype/quantization, attention and sampling backend, and observed token/log-prob API behaviour.
  7. **The 2026-07-30 vLLM-0.11-vs-SGLang proposal is retired unrun** and replaced by a current-engine benchmark proposal.
- **Alternatives considered:** (a) Keep 0.11.0 as a data point in the comparison — rejected: it would silently anchor the comparison to an obsolete build, and a version chosen for compatibility rather than merit is not a candidate. (b) Test both 0.11.0 and 0.26.0 to measure the version gap — interesting but not what the project needs; the question is which engine to adopt now, and paying to characterise a build nobody would deploy is not worth an arm.
- **Risks:** `--min-cuda-version 13.0` narrows the host pool, and every candidate GPU currently shows Low-to-Medium stock, so allocation may fail. Mitigated by a pre-chosen fallback order rather than improvising at launch time. Blackwell parts guarantee a new driver but change GPU architecture, which is a confound and carries less mature kernel coverage in some engines.
- **Revisit when:** the current-engine benchmark completes, or an engine ships a build targeting the driver generation actually available.

<!-- logs/budget/decisions.md lines 4609-4620 -->
## 2026-07-31 — Two viable rollout engines; adoption deferred to the corrected-training pilot

- **Context:** The current-engine benchmark ran vLLM **0.26.0** and SGLang **0.5.12** in their own official images on the same GPU type (L40S, sm_89) with `--min-cuda-version 13.0`, giving CUDA 13.0 hosts on drivers 580.126.09 and 580.159.03. Cost **$0.93** of a $3.00 ceiling.
- **Decision:** **Neither engine is adopted yet, and neither is eliminated.** Both satisfy adoption criteria 1–5 and are indistinguishable on criterion 7. Criterion 6 (stable corrected training) is the remaining discriminator and was out of scope for this session. Provisional lean is **vLLM 0.26.0** on concurrency scaling and ecosystem breadth, with SGLang retained as a live alternative for workloads that justify deterministic inference.
- **The environment finding that made this possible:** both engines' current releases run on an L40S — the GPU type the previous session called incompatible. `--min-cuda-version 13.0` was the entire difference. The 0.26.0 "failure" and the downgrade to 0.11.0 were artifacts of unconstrained host selection, and vLLM 0.11.0's numbers are formally retired.
- **Throughput:** tied. 247.5 vs 241.0 tok/s, and on the fairer statistic — wall-clock for an identical 8-prompt workload — **57.03 s vs 56.87 s, 0.3% apart**. Both are ~5.5× the retired in-stack HF path (~44 tok/s) and, unlike it, both scale with concurrency: vLLM 2.07× from concurrency 2→8, SGLang 1.68×.
- **Deterministic inference is real but expensive:** SGLang's deterministic mode costs **55% of throughput** (241.0 → 108.6 tok/s), well above the ~34% its documentation cites. It should be a per-run option, never a default.
- **The result that settles the retired gate:** importance ratios against the trainer policy are **median 1.000, max 1.083, off-policy rate 0.000 on all three configurations** — not one token in 864 outside the [0.5, 2.0] band, with KL ~1e-4. The 2026-07-30 session measured **0/8 exact token agreement** and concluded the engine was unusable for on-policy work. Both are true simultaneously: greedy decoding takes an argmax, so a one-in-a-thousand logit difference flips a near-tied token while the distributions stay nearly identical. **Token divergence is not policy divergence**, and gating on token identity would have traded a 5.5× speedup for a KL of 0.0001.
- **Claim strength:** ratios measured on 3 sequences × 96 tokens per engine, greedy, cap 256, with the trainer scoring in fp32/CPU against bf16/GPU rollouts — so part of the residual is dtype, making these an **upper bound** on engine-attributable mismatch. Unmeasured: ratios under sampling, long sequences, staleness.
- **Owed by this session:** vLLM's cap-8192 cells were never measured, because the server was launched with `--max-model-len 8192` leaving no room for a ~410-token prompt, and two restarts failed. SGLang's cap-8192 numbers therefore **stand alone and are not a comparison**. Re-run long-context on both arms in one session.
- **Revisit when:** the corrected-training pilot runs, or an engine ships a materially different release.

<!-- logs/budget/decisions.md lines 4750-4793 -->
## 2026-08-04 — Do not enable rollout/on-policy training yet

- **Context:** the two diagnostics were run precisely to decide this
  (EXPERIMENTS §14.2–14.3).
- **Decision:** **rollout/on-policy training is not enabled.** Audit template,
  EOS supervision, loss masking and target construction first, then propose a
  *minimal* correction experiment.
- **Evidence, in the order it matters:**
  1. A released model with our student's **identical 596,049,920 parameters**
     solves ~70% of GSM8K and ~78% of RAG. Capacity and task difficulty are ruled
     out as the explanation.
  2. The overfitted control — 41 passes over the same data — reaches **0.7803
     gold-prefix next-token top-1** and **0.0 correctness**, with a **median
     prefix match of 0 tokens**.
  3. Handing it more of its own gold prefix makes protocol validity *fall*
     (0.647 at k=0 → 0.158 at k=256). A pure exposure-bias story predicts
     recovery as the handed prefix grows; the opposite happened.
- **Alternatives considered:** switching on the existing 2,075-line rollout stack
  immediately, since teacher-forced and free-generation metrics disagree.
  Rejected — that disagreement is necessary but not sufficient, and (3) actively
  argues against the on-policy remedy being the right one.
- **Competing explanations kept live:** EOS supervision, greedy decoding, entropy
  collapse, initialization, objective imbalance. Exact repetition loops are
  *consistent with* exposure bias, not proof of it.
- **Risks:** the audit may find nothing and cost time; but a rollout run started
  on a mis-specified target would cost far more and be uninterpretable.
- **Revisit when:** the template/EOS/masking/target audit reports.
- **Amended 2026-08-05 — evidence items 2 and 3 are WITHDRAWN.** The audit this
  record called for ran the same day and found the defect was **mine, not the
  model's**: `diagnose_training_recall.py` used the assistant message's `content`
  (the final answer) as the gold target instead of the rendered
  `<think>{reasoning_content}</think>{content}`. Consequently **"0.7803
  gold-prefix top-1" and "median prefix match of 0 tokens" are artifacts** — on
  the correct target the same checkpoint scores **~0.92**, and the protocol tokens
  are its *best* tokens (`</think>` 1.0000, `<|im_end|>` 0.9744). Item 3's release
  curve is likewise explained by answer-shaped text injected into an unclosed
  `<think>` block. See `EXPERIMENTS.md` §15.4–§15.7. Item 1 stands (rescored:
  ~0.70 GSM8K, ~0.74 RAG under the project protocol).
  **The decision itself stands and was strengthened, not weakened** — what
  survived the audit is that at k=0, with a correctly rendered prompt, the model
  still produces 0.0 correctness with fluent output and broken arithmetic. The
  failure is sequence-level and computational, not structural. This amendment
  exists so the withdrawn numbers are never re-quoted from here.

<!-- logs/budget/decisions.md lines 4940-4988 -->
## 2026-08-05 — Clarified Stage 0/1 and Stage 2/3 objectives, and the `usable_rollout` metric

- **Context:** Stage verdicts had drifted onto whichever metric happened to
  resolve differences — teacher-distribution metrics for P0-assistant and
  P2-ceheavy, held-out NLL before that. Neither is the objective those stages
  exist to serve, and no metric expressed "can the student roll out on its own".
- **Decision (maintainer):**
  * **Stage 0/1 are the student-initialization stages.** Stage 0 characterizes the
    teacher and produces the activation statistics, residual-stream projection and
    structural selections; Stage 1 builds the initialization from them. Their
    immediate primary objective is a **materially lower true step-0 initialization
    NLL** than a random or naive initialization under the same architecture,
    tokenizer, corpus and protocol. They are **not** expected to complete
    autonomous behaviour recovery — their role is to give Stage 2/3 a better
    starting point, and that downstream value must be **tested, not assumed**.
  * **Stage 2/3 are offline behaviour-recovery stages.** Primary objective:
    restore **stable autonomous rollout capability**, so the student can later
    produce usable trajectories for Stage 5/6 on-policy distillation.
  * **Evaluation hierarchy.** Primary: autonomous rollout behaviour. Secondary:
    correctness, per-task correctness, correctness given a usable rollout.
    Diagnostic only: teacher-forced top-1 and mean rank, teacher-native CE,
    FineWeb NLL, training loss.
  * **Primary sample-level metric:**
    `usable_rollout = non_empty AND natural_termination AND no_severe_repetition
    AND no_context_limit AND protocol_valid`, reported with **every component
    rate**. No arbitrary weighted average; trade-offs are not hidden inside a
    single scalar.
  * **Keep initialization NLL, teacher-native CE, FineWeb NLL and teacher-forced
    top-1 as separate metrics.** Do not substitute one for another or combine them
    onto a common scale. Do not equate lower initialization NLL with recovered
    behaviour unless matched downstream experiments demonstrate the relationship.
- **Implementation:** `src/aadistill/evaluation/usable_rollout.py` with 19 tests,
  including the assertion that a terse contentless reply scores a perfect usable
  rollout — the metric's documented blind spot, and the reason correctness stays a
  separate axis.
- **Known limitation, measured not assumed:** the five components are **not
  independent**. `protocol_valid` implies `non_empty` and `natural_termination` by
  construction (505/505), `not natural_termination` ⟺ `context_limit` (900/900),
  and `usable_rollout == protocol_valid` on **897/900** samples. The conjunction
  is effectively one measurement. Reporting it as five agreeing checks would
  overstate the evidence ~5×; the component rates are the honest view and must
  always accompany it (`EXPERIMENTS.md` §19.2).
- **Risks:** the metric rewards terseness and ignores correctness entirely. It
  must never be used alone to select a checkpoint for release, only to answer
  whether Stage 2/3's own objective is being met.
- **Revisit when:** a prospectively registered Stage 2/3 gate is proposed — the
  threshold must be set **before** the run that is judged by it, and the §19
  re-analysis must not be cited as if it had been.

<!-- logs/budget/decisions.md lines 5948-5989 -->
## 2026-08-15 — The vLLM environment is pinned and offline; the relay is full

- **Context:** attempt 4 proved the offline principle on hardware — the train env
  installed in **11 seconds** on the pod — and then hung **76 minutes / $1.37** on
  `pip install vllm`, the unpinned network install named as the remaining exposure
  in the commit that introduced the offline path. The failure moved to the
  adjacent step rather than being eliminated.
- **Decision:** apply the same treatment to the whole vLLM environment, not one
  wheel. `requirements-vllm.txt` is 196 exact pins from
  `uv pip compile vllm==0.27.1`; every wheel is staged on the relay and verified
  against its PyPI sha256; the install is `uv venv` + `uv pip install --offline
  --no-index --find-links`. `pip install --upgrade pip` is deleted as a second,
  unpinned network call. The two environments stay separate and the pins make
  that explicit: `/opt/train` torch 2.11.0+cu128 / transformers 5.13.1,
  `/opt/vllm` torch 2.13.0+cu130 / transformers 5.15.0.
- **Verified for real, not by dry run.** The previous session's `--dry-run` check
  passed against a warm uv cache and hid a defect that cost $0.07 to discover on
  a pod. This time: cache cleared, real venv, real install, 196 packages in 33 s,
  and `torch 2.13.0+cu130 / transformers 5.15.0 / vllm 0.27.1` — **byte-for-byte
  the versions the 2026-08-14 pod observed.** The pins reproduce the environment
  that ran rather than inventing one.
- **Pinning is not observing, and both are kept.** The engine probe still reports
  the vLLM version, torch version, dtype, resolved context and stop tokens that
  actually loaded, and the driver still attests the observed generation protocol
  against them. Nothing in that path was touched.
- **Blocked, and by a confirmed fact rather than an inference:** the relay
  returned `Private repository storage limit reached`. 175 of 196 wheels landed;
  the repo is at **93.22 GiB**, so the long-inferred ~93.13 GiB ceiling is now
  measured. The remaining 21 wheels — torch, vllm and triton among them — need
  **1.07 GiB** against **0 GiB** of headroom: short **1.15 GiB**.
- **Merging the wheelhouses was evaluated and rejected on measurement:** the two
  sets share 32 files totalling 0.02 GiB, because they differ in CUDA major,
  torch and transformers. It buys nothing.
- **Nothing was deleted.** Reclaim candidates are recorded (several 2.23 GiB
  historical stage3 checkpoints, each individually larger than the shortfall),
  but removing project artifacts is the maintainer's call, as is raising the
  storage plan.
- **Risks:** the partial wheelhouse is unusable, and deliberately so — setup
  requires `>= 196` wheels and aborts loudly at `VLLM_WHEELHOUSE_INCOMPLETE`
  rather than falling back to the network.
- **Revisit when:** storage is resolved. No further code work is required first.

<!-- logs/budget/decisions.md lines 7293-7342 -->
## 2026-08-18 — Session architecture: specified, built far enough to prove, then reverted

- **Asked for:** replace the launcher-inheritance contract with explicit
  composition — a typed immutable session specification, one shared runner, thin
  spec providers, manifest-driven setup, and an authorization schema separated
  from grant provenance.
- **What I built:** `session.py` (332 lines, nine frozen dataclasses) and
  `session_runner.py` (696 lines), the latter produced by **transforming** the
  proven `Preflight` flow rather than rewriting it, so the hardware-verified
  detached start, watchdog, relay, artifact gate and teardown survived unchanged
  in substance. The micro-preflight and Phase A were converted to spec providers
  and both validated.
- **What it proved:**
  * **Phase-A pricing reproduced exactly** — $17.8933 / $22.7183 / $23.0483, with
    both soft-stop reserves carrying their derived minutes (147.7683, 36.2158).
    That is the cheapest available proof that the transformation was
    behaviour-preserving where it matters most.
  * the runner's argument contract shrank from 21 attributes to 18 operational
    knobs, because `teacher_revision`, `uv_max_s` and `tests_max_s` became
    manifest fields — the attribute that killed canary attempt 1 stops being an
    argument at all;
  * the design is sound: `validate()` refuses an incomplete declaration, and
    there is no inheritance for a requirement to arrive through.
- **Why I reverted it.** Converting the two remaining launchers, making the setup
  script manifest-driven, splitting the authorization schema from grant
  provenance and rebinding **30 failing tests** was more than one session could
  complete *and verify*. Those 30 tests each encode a paid failure class; the
  brief said to preserve every one and not to weaken mutation coverage, and
  rebinding them in a hurry would silently stop them testing what they were
  written for. That is the one outcome worse than not refactoring — a green suite
  that no longer checks the things three pods were spent learning.
- **A half-landed refactor cannot reach the required final state.** The launchers
  and their tests are coupled, so there is no intermediate commit where the tree
  is clean. The choice was therefore between finishing and restoring, and
  restoring is the honest one at the point where the remaining work is the
  delicate part.
- **What survives:** [`docs/SESSION_ARCHITECTURE.md`](../../docs/shared/SESSION_ARCHITECTURE.md)
  — the problem stated in money, the three failures it explains, the full type
  list, the manifest-driven setup contract, the structural checks it must ship
  with, what the aborted build demonstrated, and the order to do it in, with an
  explicit note that steps 1–2 are a valid stopping point and 1–5 is not.
- **Not left behind:** no unwired modules. Two implementations of one flow is the
  duplication this task exists to remove, and a future reader finding
  `session_runner.py` next to a live `Preflight` would reasonably assume the
  wrong one is authoritative.
- **Not done, and named as not done:** items 2, 3 and 4 of the brief — explicit
  composition, manifest-driven setup, and the authorization/grant split. Item 5
  (pod-script catalog) and item 6 (canary termination) landed in the
  documentation commit; item 1 landed in full.

<!-- logs/budget/decisions.md lines 7410-7472 -->
## 2026-08-18 — Session architecture implemented: explicit composition, no inheritance

- **Context:** three paid pods ($0.2315) died to one defect — a session
  inheriting a requirement it never declared. The design was specified in
  `docs/SESSION_ARCHITECTURE.md` after being built and reverted once, because
  rebinding 30 coupled tests carelessly is worse than not refactoring. This
  session did the whole of it, in the order that document lists.
- **Decision — a session is one immutable declaration; one runner executes it.**
  `SessionSpec` (frozen) plus `SessionRunner` (never subclassed, never mutating a
  module global). The four launchers are now `spec(args) -> SessionSpec` and
  nothing else. `session_prechecks.py` is a fourth module the sketch did not
  name: the shared $0 gates run git and read the relay, and that I/O does not
  belong in the module defining the frozen types.
- **The proof it is behaviour-preserving is the price.** The runner was produced
  by transforming `Preflight`, not rewriting it, and Phase A reprices to
  **$17.8933 / $22.7183 / $23.0483** exactly, with both soft-stop reserves at
  147.7683 and 36.2158 minutes. A test fails on a one-minute drift in
  `SEARCH_MINUTES`, verified by mutation.
- **Decision — the setup script reads `SESSION_ASSETS`.** It named
  `state_eval_v1` and `recovery_search_v2` itself, so the device-canary retry,
  which had correctly declared `LOCAL_ASSETS = ()`, had them copied anyway and
  died under `set -e` at $0.0637. A session declaring nothing now installs
  nothing; a declared-but-unstaged asset and a malformed entry both exit with
  named markers. Executed for real in all four shapes, not inspected.
- **Decision — the authorization schema and the grant are separate artifacts.**
  `phase_a.py` carried attempt-7's grant prose: which attempt it covered, the
  cumulative spend at approval, what it did not authorize. That is a one-use
  maintainer decision living in executable source, where it goes stale silently
  and still reads as current. The issuer now requires `--grant`, refuses a grant
  missing any of its five fields, and refuses one that asserts an identity the
  issuer derives (timestamp, committed base, harness digest, either plan hash).
  **No grant document exists**, so Phase A cannot be issued at all.
- **Decision — the harness sets gain the session machinery and bump to v2.** The
  flow moved out of `autoinit_preflight_launch.py`; a digest that did not cover
  the runner would certify a hundred lines of declaration while the code that
  creates pods went unmeasured. Phase A's set **drops**
  `autoinit_preflight_launch.py`, which was in it only because Phase A subclassed
  that file.
- **28 tests rebound, each preserving its stated intent**, and several are now
  stronger because the thing they check became inspectable:
  - the argument-contract test checked the canary against an AST walk of the base
    class; it now checks the *declaration* against an AST walk of the runner, and
    every session's real parser against the declaration;
  - the setup-environment test pattern-matched the launcher's source for
    `VAR={self.a.x}`; it now builds the environment each session really passes;
  - the ignore-list pin compared two scripts; it compares all four sessions to
    the simulator;
  - two tests replaced hand-written argument namespaces with `build_parser()`,
    which is the difference between testing a parser and testing a transcription
    of one.
- **A visible asymmetry, deliberately not closed.** The micro-preflight has never
  had a session-commit gate; the continuation and Phase A each grew their own
  after attempt 5. With prechecks as a declared tuple this is now readable in one
  line. Adding one is a behaviour change and belongs in its own decision, not in
  a refactor whose evidence is that the prices did not move.
- **Risks:** every issued authorization is invalidated by the harness digest
  moving, which is by design and costs nothing — all of them were already
  consumed. The four sessions have never run under the new runner on hardware;
  the flow is transformed rather than rewritten and the whole suite plus the pod
  simulator pass, but the first paid run is still the first paid run.
- **Revisit when:** a session needs a capability the spec cannot express, or the
  micro-preflight's missing commit gate is decided on.

<!-- logs/budget/decisions.md lines 11613-11683 -->
## 2026-10-16 — Maintainer clarification: the primary target is fluid reasoning; the recipe's capability scope is re-declared

- **Context.** The maintainer clarified the project's long-term scientific
  objective. The project prioritizes the selective preservation of **fluid
  reasoning and adaptive problem-solving** over broad retention of factual or
  domain knowledge. The intended capability is: given unfamiliar problems, use
  the information supplied by the task or acquired through interaction to
  infer rules, construct abstractions, reason compositionally, generalize to
  unseen cases, and derive correct solutions or actions.
  - Supporting knowledge remains: conceptual priors, language understanding,
    and the knowledge reasoning needs.
  - ARC-AGI-1/2/3 exemplify the direction. They are not an optimization target,
    and static and interactive protocols are not conflated.
- **Decision. Where it is written:**
  - `AGENTS.md`:
    - P3 and P10.1 are refined, not erased; the selective-distillation and
      alignment-tax principles stand.
    - **P10.2** is new. It holds the objective, the capability taxonomy, the
      rule that no proxy is interchangeable, the ARC-AGI policy, and the
      evaluation and data-isolation rules.
    - Stage 0 (§4.2) gains reasoning-oriented calibration.
    - Stage 2 (§4.4) gains reasoning-transfer data priorities.
    - Stage 3 (§4.5) is clarified: usable rollout is a recovery-readiness
      criterion, not the ultimate objective.
    - Stage 4 (§4.6) gains reasoning-oriented online data.
  - The forward design for Stage 0, 2 and 4:
    `docs/shared/REASONING_TRANSFER_DESIGN.md`.
- **Capability scope of `qwen3-4b-thinking-distill`, re-declared for future
  mixtures.** It refines the 2026-07-30 table:

  | group | class | note |
  | --- | --- | --- |
  | self-contained, verifiable reasoning tasks: rule induction, symbolic/spatial transformation, compositional and counterfactual reasoning, in-context rule adaptation, generated tasks of controlled difficulty | **primary capability transfer** | in no mixture yet; each needs its own data authorization |
  | interactive environments with verifiable outcomes (Stage 4) | **primary capability transfer** | none collected |
  | `code_math` | **mixed**: task-contained deduction plus supporting knowledge and procedure | was primary on 2026-07-30; reported by set and axis, never as a fluid-reasoning measure |
  | `multihop_qa` | **mixed**: deduction over evidence plus reading and retrieval | was primary on 2026-07-30 |
  | `rag_evidence`, `tool_calling`, `instruction`, `long_context` | **supporting capability** | unchanged |
  | `short_realtime`, `refusal_uncertainty` | **evaluation-only** | unchanged |

- **Interpretation corrected.** c4 answered 3 of 900 GSM8K + MATH prompt-seed
  observations correctly in the D2 confirmation. This stays factually valid,
  but it is not a measure of general fluid reasoning: math, RAG, knowledge QA
  and code mix knowledge, procedure, comprehension and reasoning. Neither
  overall correctness, NLL, teacher KL nor usable rollout is a proxy for fluid
  reasoning.
- **Unchanged.**
  - The frozen D1/D2 evidence, metrics, preregistrations and verdicts.
  - Every historical Stage 2/3 verdict.
  - The mixture manifests v0/v1 and the Stage-3 pilot, together with its
    builder's `IN_SCOPE_GROUPS`, which describes that frozen pilot.
  - Nothing ARC-specific or model-specific enters `src/aadistill`.
- **Alternatives considered.**
  - Keep math correctness as the reasoning endpoint. Rejected: it mixes
    arithmetic, conventions and procedure with reasoning.
  - Optimize directly for ARC-AGI. Rejected: it is a reference, not a target,
    and its evaluation data must never be trained on.
- **Expected upside.** Data volume, mixture and evaluation effort are aimed at
  the capability the project actually wants, rather than at knowledge that
  can be retrieved.
- **Risks.**
  - No capability-aligned battery exists yet, so no current measurement can
    say whether any initialization or mixture improves fluid reasoning.
  - Generated curricula can leak their generator into evaluation unless
    family and lineage isolation is enforced.
  - Too little supporting knowledge can starve reasoning; that is measured,
    not assumed.
- **Not authorized.** No Stage-0, 2 or 4 data experiment, no substantial
  dataset download or generation, and no paid GPU execution.
- **Revisit when** a capability-aligned evaluation is designed (the design's
  §2), or a data experiment is proposed under its own authorization.

<!-- logs/budget/decisions.md lines 12335-12423 -->
## 2026-10-18 — Permanent evaluation registry; eval-set-1 registered as a candidate

- **Context.** Maintainer decision of 2026-10-18 (task instruction to the
  executing agent): one permanent, cross-stage evaluation registry in
  `data/eval-set/`, whose first set `eval-set-1` holds the Stage-0 720
  (`fluid_reasoning_720`), the historical Stage-3 846 including the 76
  behaviour prompts (`stage3_capability_846`), and the historical 150 as
  in-sample regression only (`stage3_legacy_150`). The maintainer's words fix
  the rules: no item, answer, weight, scoring semantic or data identity of a
  registered set changes without explicit maintainer authorization; new needs
  become eval-set-2, -3, …; no re-sampling to stand in for a frozen asset;
  duplicates are not independent items; no external data published without a
  license basis.
- **Decision (what was done).**
  - **Assets proven, not re-sampled** (`data/eval-set/eval-set-1/audit/provenance.json`):
    - the 720 matches its manifest and rebuilds from its generators byte
      for byte under PYTHONHASHSEED=14;
    - the battery manifest matches the sha256 recorded in
      `logs/state/artifact_manifests.md`, and every set matches it in hash,
      count and ids;
    - the 150 re-derives to the binding inclusion mask `d6e24e0b…` from the
      pack and sessions E6 recorded;
    - every scored run's prompt ids equal the set's;
    - the current scorers reproduce every historical per-sample verdict
      checked (144 teacher episodes, 620 capability rows, 300 legacy rows).
  - **Moves and copies.**
    - `dev_v1` and `eval_behavior_v0` moved verbatim. Live readers moved
      with them; frozen records keep their spellings and resolve through
      `logs/index.json :: historical_paths`.
    - Six battery files and the battery manifest were copied
      byte-identically from the durable artifact, which stays.
    - The 150 are re-derived as prompts plus source gold, never the teacher
      targets.
  - **Withheld:** TriviaQA `knowledge` (150). Its card license is
    `unknown`, and the University of Washington disclaims copyright of the
    questions; the Apache-2.0 the battery manifest recorded is the code
    repository's license. Its identity is recorded and the local copy is
    verified.
  - **Status `candidate`:** identity pinned and protected; NOT frozen.
    - Mechanism: `aadistill.evaluation.eval_registry` (generic) and
      `shared.eval_sets`.
    - Scoring semantics are pinned by conformance vectors.
    - Guard: `tests/data/test_eval_set_registry.py`, the
      `eval-set-integrity` CI workflow, and `.github/CODEOWNERS`.
- **Independent quality audit of the 720** (`audit/fluid_reasoning_720_quality.json`):
  - every static item was re-solved from its prompt with solvers that never
    read the generator code, and every episode was simulated;
  - 573/576 static golds were confirmed;
  - six items are defective: two order.seating, one graph.unreachable, the
    letter_analogy `ijk` leak, and two str.remove_vowels ambiguities;
  - 6 of the teacher's 82 failures come from those defects;
  - three generator bugs are behind them;
  - 0 exact duplicates, about 705 independent items under semantic
    equivalence;
  - the five headline items were spot-checked by the registrant.
- **Isolation** (`audit/isolation.json`):
  - nothing any model was trained, calibrated or searched on in Stage 0, the
    D-series or the Stage-3 corpus shares a key with a held-out unit;
  - `stage2_v1` train shares 4 prompt texts with `eval_behavior_v0`;
  - `eval_behavior_v0` also holds 2 exact duplicate pairs, which reports
    count once.
- **Open decisions for the maintainer** (they block `frozen`; no item was
  changed; the full list is in `registry.json :: open_decisions`):
  1. the six defective items, each a new identity whichever way it is
     decided;
  2. the generator fixes needed before another set is drawn;
  3. whether semantically equivalent items count once;
  4. the scorer's normalization gaps (`\emptyset` for "none", `\mathrm{}`,
     the Unicode minus, bolded action lines);
  5. TriviaQA's license: keep withheld, publish after review, or replace in a
     new set;
  6. the behaviour set's duplicates and Stage-2 overlaps, and its seven
     prompts from the access-gated Salesforce/xlam-function-calling-60k
     (CC-BY-4.0), public here since 2026-07-27;
  7. enable "Require review from Code Owners" on `main`. That is a repository
     setting, so the agent did not change it.
- **Alternatives considered.**
  - Copying the 720 and the 76 instead of moving them: two owners of one fact.
  - Freezing scorer bytes: it would block every refactor; the conformance
    vectors pin behaviour instead.
  - Publishing TriviaQA under the recorded Apache-2.0: that license is not the
    question text's.
- **Risks.**
  - The 720 is development-exposed and cannot be presented as a blind test.
  - `graph_paths@v1` is hash-seed dependent for 4 items, so a rebuild needs
    PYTHONHASHSEED=14.
- **Revisit when.** The maintainer settles the open decisions and declares
  the set frozen, or registers eval-set-2.

<!-- logs/budget/decisions.md lines 12592-12633 -->
## 2026-10-19 — eval-set-1 frozen (identity 2, 62a1a5d3)

- **Context.** The maintainer's 2026-10-19 decisions on the independent audit
  (entry above).
- **Applied, with no frozen byte changed** (`scripts/shared/data/finalize_eval_set_1.py`):
  - **Validity mask** (`fluid_reasoning_720/validity_v1.json`): the six audited
    defects are excluded from formal scoring. The formal set is 714 =
    570 static + 144 interactive. 71 items carry an annotation for a
    lower-severity finding: minimal-evidence ambiguities, near-trivial items,
    duplicated demonstrations, tight interactive budgets, probe prompt clarity.
  - **Independence** (`independence_v1.json`): 6 knights-and-knaves groups
    whose prompt and gold are identical under a re-derivable renaming of person
    names count once (708 independent of 720, 702 of the formal 714). The
    audit's looser "same query, different demonstrations" group is related, not
    equivalent, and is counted separately.
  - **Formal core** (`stage3_capability_846/core_v1.json`):
    - TriviaQA is supplementary: never in git and never in the core.
    - The 7 xLAM prompts are outside the core until the dataset's terms are
      confirmed.
    - The 4 Stage-2-train overlaps are outside held-out correctness.
    - The behaviour set's exact duplicate pairs count once.
  - **Scorer protocol v2** for fluid static items, the answer-correctness
    capability units and the legacy 150, and **action protocol v2** for
    episodes, with conformance vectors for v1 and v2.
    - `audit/rescoring_v1_v2.json` re-scores every local historical
      generation under both. v2 lost nothing v1 accepted. The only gains are 3
      letter-spaced answers of the Qwen3-0.6B reference (257 → 260).
    - The teacher stays at 638.
  - **Generator v2 versions** (`ordering@v2`, `graph_paths@v2`,
    `string_induction@v2`, `letter_analogy@v2`, `tasks/registry.py ::
    GENERATORS_V2`). The v1 generators still rebuild `dev_v1`,
    `calibration_v1` and `calibration_v2` byte for byte.
- **Registry.** Status `frozen`. Identity 2 cites the 2026-10-19 authorization.
  The remaining open items do not block the freeze:
  - xLAM terms;
  - a TriviaQA basis;
  - branch protection on `main`, which is a repository setting. The exact steps
    and the caveat that one shared admin account cannot bind the rule against
    itself are in `data/eval-set/README.md`.
- **Revisit when.** Any further change to eval-set-1 needs a new explicit
  maintainer authorization; new needs become `eval-set-2`.

