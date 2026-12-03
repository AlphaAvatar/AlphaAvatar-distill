# P4. Reproducibility is part of the result

> Agent contract, section 1 (Development Principles). Indexed by [`AGENTS.md`](../../../AGENTS.md), which lists every clause cited by number.

Every experiment must be reproducible from a logged command, logged config, logged environment, and logged implementation state.

Reproducibility does not only mean reproducing model hyperparameters. It also means reproducing the exact algorithm implementation used to produce the result, including model code, kernel code, rollout logic, loss computation, training loop design, distributed execution, quantization behavior, checkpointing, and evaluation code.

A valid experiment should record:

* git commit hash;
* uncommitted diff or patch hash;
* command line;
* config hash;
* dataset manifest and data revision;
* tokenizer identity and hash;
* teacher checkpoint ID and revision;
* student config hash;
* initialization recipe hash;
* model architecture implementation version;
* kernel implementation version or source file hash;
* rollout code version and rollout sampling parameters;
* loss function implementation version and loss weights;
* training loop implementation version;
* distributed strategy and device mapping;
* quantization or fake-quantization implementation details;
* random seeds;
* deterministic flags;
* hardware and distributed topology;
* dtype and quantization mode;
* checkpoint and resume state;
* evaluation code version;
* metric logs;
* final report.

Any custom kernel, optimization trick, rollout strategy, loss function, trainer behavior, or distributed execution path must be documented well enough for another agent to reproduce, inspect, and debug it.

If an experiment cannot be reproduced from its logged code state, config, command, data, and environment, it is not a valid result.
