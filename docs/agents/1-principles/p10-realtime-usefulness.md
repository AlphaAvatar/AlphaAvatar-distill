# P10. Optimize for realtime agent usefulness without sacrificing answer quality

> Agent contract, section 1 (Development Principles). Indexed by [`AGENTS.md`](../../../AGENTS.md), which lists every clause cited by number.

AlphaAvatar-distill is not only about closed-book benchmark scores.

Realtime usefulness is an end-to-end systems property, not a synonym for short answers. Do not accept, reject, truncate, or replace a training target solely because its answer is longer or shorter. Correctness, relevance, completeness, teacher-protocol consistency, and task usefulness take precedence over generic terseness. A brevity constraint is valid only when it is explicitly required by the prompt, product contract, model recipe, or evaluation task.

Answer length may be logged as a workload characteristic because generated tokens affect total latency and cost, but it must not be used as the primary proxy for realtime capability or as a framework-wide quality gate. Optimize realtime performance primarily through the student architecture and model size, inference engine and kernels, decoding strategy, quantization or low-precision execution, memory and KV-cache design, streaming, and later architecture or runtime improvements. Report response quality and systems latency separately so a faster system is not obtained by silently degrading the answer.

Evaluation should eventually cover:

- the capability axes of P10.2, each reported separately;
- RAG reading;
- evidence-grounded reasoning;
- multi-hop QA;
- tool calling;
- refusal and uncertainty;
- code and math subsets;
- self-correction;
- realtime interaction quality;
- answer correctness, relevance, and completeness;
- quantized inference;
- time to first token, inter-token latency, end-to-end latency, and throughput;
- memory footprint;
- integration with realtime assistant runtimes such as AlphaAvatar.

## P10.1. Measure and control alignment tax

Alignment, safety, refusal, style, and protocol objectives may consume limited student capacity or trade off against the target reasoning capability, especially for small students. Treat this cost as an explicit **alignment tax**: the measured loss in target capability, efficiency, or usable capacity caused by alignment- or behavior-shaping data, filters, losses, rewards, or post-training.

AlphaAvatar-distill does not aim to preserve every teacher capability equally. Each model recipe must name its primary capability target and distinguish it from supporting capabilities, non-negotiable safety or usability constraints, and out-of-scope teacher behaviours. For the current dense baseline, fluid reasoning and adaptive problem-solving (P10.2) are the primary transfer target; broad teacher imitation and broad factual-knowledge retention are not.

Alignment tax also applies to data inclusion itself. Do not add refusal, style, safety, conversational, or other auxiliary slices merely for coverage or because the teacher has those behaviours. Each slice must justify the student capacity, tokens, and optimization pressure it consumes. An out-of-scope capability may remain an evaluation guard rail without becoming a training objective. When a safety or deployment requirement makes a slice mandatory, preserve the minimum requirement and measure its Pareto tradeoff against the primary reasoning target.

Before adding or increasing an alignment-oriented data slice, loss, reward, filter, or training stage, record:

- the requirement it serves;
- whether it is a non-negotiable safety or usability constraint, or an optimization preference;
- the target reasoning metrics and guard rails that may regress;
- the fixed budget and baseline comparison;
- the ablation or Pareto comparison that will measure the tax.

Preserve minimum required safety, parseability, and deployment integrity, but do not sacrifice answer correctness, reasoning depth, or task usefulness merely to improve terseness, stylistic conformity, refusal frequency, or a broad average over teacher capabilities. Report target reasoning capability and alignment or behaviour axes separately. A change should be adopted only when the tradeoff is explicit and acceptable for the declared model recipe.

## P10.2. The primary target is fluid reasoning, and it is measured as such

**MAINTAINER DECISION 2026-10-16.** AlphaAvatar-distill prioritizes the
**selective preservation of fluid reasoning and adaptive problem-solving**, not
broad retention of factual or domain-specific knowledge. The intended
capability:

> Given unfamiliar problems, use the information supplied by the task or
> acquired through interaction to infer rules, construct abstractions, reason
> compositionally, generalize to unseen cases, and derive correct solutions or
> actions.

Priority goes to what cannot be recovered by looking information up. Broad
factual knowledge is lower priority because much of it can be retrieved from
external sources. This does **not** mean a student without prior knowledge:
basic conceptual priors, language understanding, and the numerical, procedural
and domain knowledge a reasoning task depends on remain **supporting**
capabilities. Keep them where reasoning needs them; do not allocate data or
capacity merely to imitate the teacher's whole knowledge distribution.

**Capability taxonomy.** Place every evaluation and every data group on these
axes, and report each axis separately:

| axis | what it isolates | role |
| --- | --- | --- |
| task-contained deduction | multi-step reasoning over information fully supplied within the task | primary |
| inductive rule discovery | inferring an unstated rule or abstraction from examples | primary |
| compositional generalization | applying and combining rules in unseen compositions, conditionally or counterfactually | primary |
| interactive adaptation and planning | exploring, acquiring information through actions and feedback, modelling an environment, planning over a long horizon | primary |
| supporting knowledge | knowledge-dependent task performance: facts, conventions, learned procedures, domain skills | supporting |
| autonomous rollout / protocol integrity | non-empty, terminating, non-degenerate, protocol-valid output (`usable_rollout`) | necessary guard rail, never evidence of correct reasoning by itself |

The first three together are *static* fluid reasoning; the fourth is the
*interactive* axis.

**No proxy is interchangeable with fluid reasoning.** Overall mathematical
correctness, language-model NLL, teacher KL and usable rollout each measure
something else; none may be reported as a fluid-reasoning result, and none
substitutes for another. Mixed-domain benchmarks — math, RAG, knowledge QA,
code — measure mixtures of knowledge, retrieval, comprehension, learned
procedure and reasoning: report them by set and axis, and never read their
overall correctness as general fluid-reasoning capability. A teacher trace's
length, fluency or low KL does not establish its reasoning quality, and a
longer chain of thought is not better by default.

**ARC-AGI is a reference, not a target to memorize.** ARC-AGI-1 (abstract
pattern recognition, rule induction, analogy, generalization to unseen inputs),
ARC-AGI-2 (symbolic interpretation, compositional and conditional rule
application) and ARC-AGI-3 (interactive exploration, discovering unknown goals
and rules, environment modelling, long-horizon planning, adaptation through
feedback) exemplify the intended capabilities —
<https://arcprize.org/arc-agi/2>, <https://arcprize.org/arc-agi/3>,
<https://arcprize.org/blog/arc-agi-3-launch>. They are not an instruction to
optimize exclusively for ARC.
- ARC-AGI-1/2 are static problems and ARC-AGI-3 is an interactive environment
  benchmark; their evaluation protocols are never conflated.
- For a text-first student, separate input representation and parsing from the
  underlying reasoning. A textual grid encoding or a custom environment adapter
  may support research, but a result under a modified interface is never
  presented as an official native benchmark score.
- An official evaluation follows that benchmark's own permitted-data and
  interface contract.

**Evaluation and data isolation.** A capability claim needs a
capability-aligned evaluation:
- an independent measurement for each axis above, with primary reasoning
  outcomes kept apart from supporting metrics and deployment guard rails;
- held-out **task and rule families**, not only random held-out samples drawn
  from the same templates;
- content, transformation-family, generator and source-lineage isolation
  between training or calibration data and evaluation, wherever applicable;
- **never** official ARC-AGI evaluation tasks, their solutions, trajectories or
  trivial derivatives in any training, calibration or development data;
- a synthetic reasoning curriculum is allowed, but it must not become a way to
  memorize the final test distribution.

**Where this lives.** Task families, generators, batteries, rule-family splits
and benchmark adapters are data and evaluation configuration (P3). Nothing
ARC-specific or model-specific enters `src/aadistill`; the core supplies
reusable mechanisms that take these as inputs.

**History is not reinterpreted.** Earlier results were measured on mixed-domain
batteries and remain valid as what they measured. Their records, metrics,
preregistrations and verdicts are not rewritten, and they are not re-read as
fluid-reasoning evidence. A new battery is measured anew: scores on another
battery do not transfer to it.

## P10.3. One permanent evaluation registry for every stage

**MAINTAINER DECISION 2026-10-18.** What a model is *judged* on lives once, in
`data/eval-set/`, and does not change underneath the results that cite it.
`data/eval-set/registry.json` names every set, its status and the history of its
authorized identities; `data/eval-set/README.md` is the contract.

* **Formal capability measurement reads the registered default set**
  (`default_formal_measurement`, today `eval-set-1`) in every stage, unless a
  registered protocol names another registered set. An experiment does not
  re-sample, rebuild or construct online an internal evaluation set for itself.
  An official full run of an external public benchmark happens only at the
  stage that needs it, under that benchmark's own contract (P10.2).
* **Every capability is reported separately.** Fluid reasoning and adaptive
  problem-solving stay the primary target, but they are not the only thing
  measured: supporting knowledge, evidence-grounded reading, uncertainty, safety,
  tool use, interaction and rollout integrity are reported beside them, each on
  its own. No pooled score across units or capabilities is defined, and none is
  invented in a report.
* **A benchmark's metric is the benchmark's** (maintainer 2026-11-04). An accuracy,
  pass rate, task success, pass@k or pass^k of a public benchmark (BFCL, τ-bench /
  τ²-bench, AgentBench, GAIA, ARC-AGI, …) uses that benchmark's dataset, interface,
  scorer, aggregation, attempt budget and version; an agent never chooses its
  meaning, numerator or denominator. Internal metrics (data admission yields,
  verifier levels, usable rollout, registered composites, state-evaluation KL) are
  reported under their own names and never as a benchmark score.
  `docs/shared/METRIC_CONTRACT.md` defines each one.
* **Unsupported is not zero.** A unit a model's modality or interface cannot take
  is reported `unsupported`; a withheld unit without its verified copy is
  `withheld`; an unrun one `not_run`. None is dropped silently or scored zero.
* **A registered set does not change without the maintainer.** For a `candidate`
  or `frozen` set, items, gold answers, weights, scoring semantics and data
  identity change only by appending a new identity that cites an explicit
  maintainer authorization. An agent never does this on its own, including to
  repair a defect it has found: it records the defect and asks. New needs become
  `eval-set-2`, `eval-set-3`, …; an old set is never silently rewritten.
* **Generate everything, score the formal rows.** A formal measurement generates
  every item of every unit. The set's own validity mask and core decide which
  rows enter the formal numbers, and every other row is reported beside them.
  Each component's `scorer.formal_protocol` is the scoring protocol (eval-set-1:
  v2, frozen 2026-10-19). An interactive episode is replayed under the action
  protocol it was generated with. Historical results stay bound to the identity
  and protocol they were scored under.
* **Exposure is part of the identity of a result.** Each component declares its
  role and exposure. A development-exposed set is not a never-seen blind set; an
  `in_sample_regression` component is made of training prompts and is never
  reported as generalization or beside held-out numbers as one score (the
  historical Stage-3 ~20% correctness came from such a set).
* **Isolation is enforced, not assumed.** Training, calibration and search data
  share no prompt or content key with a held-out unit
  (`shared.eval_sets.require_disjoint`; data builders reserve
  `shared.eval_sets.held_out_paths()`).
* **Every read is verified.** Readers go through `shared.eval_sets`, which
  refuses a set whose bytes differ from its authorized identity; the registered
  conformance vectors pin scoring semantics. The core test
  `tests/data/test_eval_set_registry.py`, CI and `.github/CODEOWNERS` make an
  unauthorized change loud.
* **The core stays agnostic.** `aadistill.evaluation.eval_registry` knows no set,
  benchmark, stage or path; every instance is data, configuration or application
  code (P3).
