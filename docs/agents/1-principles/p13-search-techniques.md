# P13. Actively search for better techniques

> Agent contract, section 1 (Development Principles). Indexed by [`AGENTS.md`](../../../AGENTS.md), which lists every clause cited by number.

AlphaAvatar-distill is a research-driven engineering project. Agents should actively search for relevant new techniques, papers, repositories, kernels, training recipes, and evaluation methods when they may improve the project.

Do not assume the current implementation or current plan is optimal. Before implementing a nontrivial algorithm, compression method, initialization recipe, training objective, rollout strategy, quantization path, distributed strategy, or custom kernel, the agent should consider whether there are recent or well-known references worth checking.

Prefer primary and high-signal sources:

* original papers;
* official repositories;
* technical reports;
* benchmark code;
* framework documentation;
* kernel implementation notes;
* strong open-source baselines;
* reproducible experiment writeups.

However, searching is not a substitute for engineering judgment. Do not blindly add complexity because a method is new or popular. Any borrowed technique must be adapted to this project’s goals: simplicity, reproducibility, training/inference efficiency, quantization compatibility, realtime agent usefulness, and low-cost experimentation.

When a searched or borrowed technique influences implementation, record the reference and explain:

* what was used;
* why it is relevant;
* what was changed for AlphaAvatar-distill;
* what assumptions or risks remain;
* how it will be validated against baselines.
