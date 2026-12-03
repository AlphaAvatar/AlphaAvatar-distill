# P18. Unrestricted generation during model measurement

> Agent contract, section 1 (Development Principles). Indexed by [`AGENTS.md`](../../../AGENTS.md), which lists every clause cited by number.

Formal model measurement MUST NOT impose an artificial reasoning-token or
generation-token budget.

Each evaluated sample MUST be allowed to generate until either:

1. the model naturally emits its configured EOS / `<|im_end|>`; or
2. the model reaches its actual maximum supported context length.

The generation allowance MUST be derived per sample as
`actual_supported_context_length - complete_rendered_prompt_length`. Smaller
limits such as 512, 1024 or 2048 tokens MUST NOT be used as stopping conditions,
acceptance gates, or proxies for the intended inference budget. Where an
inference API requires `max_tokens` / `max_new_tokens`, it MUST be set to that
full remaining capacity.

The actual supported context MUST be resolved from the model configuration, the
tokenizer/template requirements, the RoPE or context-scaling configuration, and
the runtime engine's effective maximum model length. It MUST NOT be silently
lowered because of batching or memory pressure — reduce batch size or use
appropriate hardware instead, and record the resolved value and its derivation.

Token positions such as 512, 1024 and 2048 MAY be analyzed **only post hoc** from
complete saved generations. They MUST NOT alter generation.

A sample that reaches the maximum context length MUST be recorded as
`context_limit_reached` and treated as a **right-censored** observation. A
context-limit hit alone MUST NOT be classified as an empty answer, malformed
output, or a failed training recipe; it MUST be inspected separately for valid
reasoning, repetition, degeneration, delimiter errors, and the presence of a
final answer.

Censoring describes the LENGTH, not the answer. In length and termination
statistics a context-limit hit is right-censored: its length is a lower bound,
and it is reported as censored, apart from natural terminations and
degeneration stops. In the formal score the unit's registered scorer decides as
for every other sample: a sample without a valid final answer is not correct,
and it stays in the denominator. A censored sample is never dropped from a
denominator, never counted as a success, and never scored under a rule of its
own.

The complete raw generation MUST be saved for every evaluated sample.

Evaluation MUST separately report natural termination, context-limit hits,
reasoning length, final-answer length, repetition or degeneration, answer
correctness, time to first token, decode throughput, total latency and peak
memory.

Fixed **training**-compute budgets remain valid for controlled comparisons. They
MUST NOT be conflated with **inference** reasoning budgets.

Realtime behaviour MUST be achieved through student scale, architecture,
distillation, numerical format, quantization, operators, kernels, target
hardware and deployment-runtime optimization — not by truncating or changing the
intended model behaviour during model-quality measurement.
