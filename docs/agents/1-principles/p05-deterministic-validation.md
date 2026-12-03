# P5. Deterministic validation before analysis

> Agent contract, section 1 (Development Principles). Indexed by [`AGENTS.md`](../../../AGENTS.md), which lists every clause cited by number.

Before claiming an optimization helped, validate that the evaluation path is stable.

For a fixed checkpoint, prompt set, decoding config, seed, and environment, the project should pursue token-in/token-out identical validation whenever possible. If exact determinism is impossible because of kernels, distributed execution, sampling, or hardware behavior, log the nondeterministic source and report variance across repeated runs.
