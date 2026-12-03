# P1. Keep the codebase simple and efficient

> Agent contract, section 1 (Development Principles). Indexed by [`AGENTS.md`](../../../AGENTS.md), which lists every clause cited by number.

Prefer small, explicit, readable modules over clever abstractions. The project must remain understandable to future agents while still being efficient enough for serious training and inference.

Simplicity does not mean slow code. Keep the implementation easy to inspect, but design performance-critical paths carefully, including data loading, activation collection, rollout, loss computation, checkpointing, distributed execution, quantization, inference, and custom kernels.

Avoid unnecessary frameworks, hidden global state, implicit registries, magic config mutation, deeply nested inheritance, and premature plugin systems. When plain Python is enough, use plain Python. When performance matters, use well-scoped optimized implementations, fused operations, efficient tensor layouts, and custom kernels only when they are justified, tested, and documented.

Do not add abstraction layers that hide performance bottlenecks. Any optimization that changes numerics, memory layout, kernel behavior, rollout behavior, or training throughput must be documented and validated.
