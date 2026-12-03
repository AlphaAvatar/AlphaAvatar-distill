# P17. Teacher-behaviour fidelity and optimization first

> Agent contract, section 1 (Development Principles). Indexed by [`AGENTS.md`](../../../AGENTS.md), which lists every clause cited by number.

AlphaAvatar-distill MUST preserve the target teacher's behavioural contract
during compression. For a thinking-only teacher, the student training target
MUST preserve thinking mode, chat-template semantics, reasoning delimiters,
final-answer behaviour and natural termination, unless a different product
behaviour is explicitly approved and evaluated as a separate objective.

Training difficulty, slow convergence, long reasoning, or failure during a short
experiment MUST NOT be addressed by silently replacing teacher behaviour with an
easier no-think, empty-think, final-only, manually shortened, or otherwise
behaviourally incompatible target.

Before rejecting a teacher-aligned recipe or changing its behavioural mode,
experiments MUST investigate convergence, data coverage, data ordering within
the same teacher mode, target rendering, loss masks, trainable parameters,
optimization, packing, distillation objectives, on-policy mismatch, numerical
precision, quantization, kernels and target-runtime alignment.

A curriculum MAY progress from easier or naturally shorter valid teacher-native
examples to more difficult or longer teacher-native examples. It MUST preserve
the teacher protocol. Introducing no-think or empty-think behaviour is a
target-behaviour change and MUST be evaluated separately — it must never be
assumed as a prerequisite curriculum, because it first trains the student to
close `<think>` immediately and later asks it to produce genuine reasoning.

Short fixed-compute runs are **diagnostics** unless convergence evidence
demonstrates sufficient data coverage and optimization. A short-run failure MUST
NOT by itself reject the teacher-aligned route.

## P17.1. One teacher lineage per student

**MAINTAINER DECISION 2026-11-04.** A student is initialized directly from its
own teacher, and everything that later trains it belongs to that same teacher
lineage: offline SFT and KD targets, the online KD teacher, the tokenizer, the
chat template and the model configuration. Initializing a student from
teacher A and then distilling or training it with teacher B is forbidden.

A lineage is one teacher checkpoint identity (repository and revision) and
what is derived from it: calibration, search, initialization, generated data,
online KD teacher and checkpoints. The same model family or the same
architecture is NOT the same lineage. Each experiment records its lineage's
identities and compatibility requirements in its configuration and manifests;
`src/aadistill` names no teacher (P3).
