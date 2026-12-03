# P9. Match training and deployment numerics when possible

> Agent contract, section 1 (Development Principles). Indexed by [`AGENTS.md`](../../../AGENTS.md), which lists every clause cited by number.

If the target deployment is INT8, INT4, FP8, MXFP4, or another low-precision mode, prefer training, recovery, and evaluation paths that simulate or match deployment numerics as closely as practical.

When the target inference architecture only supports specific precisions or kernels, the student should be trained or recovered with those deployment constraints in mind. Do not assume that a model trained in BF16/FP32 will preserve the same behavior after aggressive quantization or architecture-specific inference.

Efficient training methods are encouraged when they improve the quality/cost/latency tradeoff. Candidate baseline or reference methods may include Muon-style optimizers, FP8 training, MXFP4 or other low-precision training paths, quantization-aware training, fake-quantized recovery, fused optimizers, fused kernels, activation checkpointing, efficient attention kernels, and architecture-specific inference-compatible kernels.

These methods are not considered supported until they are implemented, tested, logged, and compared under a fixed budget. Before using a precision mode, optimizer, or kernel path in an official run, the agent must record:

- target inference hardware or runtime;
- supported inference precision and kernel constraints;
- training precision and optimizer;
- quantization or fake-quantization behavior;
- expected quality/cost/latency benefit;
- numerical risks;
- baseline comparison plan;
- validation and deployment test plan.

Avoid training a student in a regime that will be heavily mismatched at inference.
