# Deployment validation (engineering duty, at any stage)

> Agent contract, section 4 (Training Experiment Workflow). Indexed by [`AGENTS.md`](../../../AGENTS.md), which lists every clause cited by number.

Before a checkpoint is proposed for release, or claimed to run in a target
runtime, it passes deployment validation. This was Stage 6 until 2026-11-13; its
requirements are unchanged.

Goal: confirm that the student works in the intended runtime, target precision, and deployment environment.

Validate:

* local inference;
* answer correctness, relevance, completeness, and protocol fidelity in the deployed runtime;
* preservation of the model recipe's declared reasoning and agent-capability target after alignment, quantization, and runtime integration;
* alignment tax relative to the pre-alignment or pre-deployment checkpoint, when applicable;
* quantized inference;
* time to first token, inter-token latency, end-to-end latency, throughput, and response-length distribution as separate measurements;
* memory footprint;
* target device behavior;
* compatibility with RAG/tool/persona/memory assumptions;
* failure behavior under uncertainty;
* checkpoint loading from external artifact storage;
* model card and license constraints.

Do not define realtime readiness from answer length alone. Response length is part of the workload, while realtime performance is determined by the combined model architecture and size, inference engine and kernels, precision and quantization, decoding and streaming strategy, memory system, and target hardware. Deployment validation must not report a latency win obtained by degrading answer quality.

Default action policy:

* **Act directly** for local inference tests, toy export tests, small quantization checks, and model card draft updates.
* **Ask user first** before uploading checkpoints, publishing model cards, changing release notes, declaring a release, or marking an optimization record as official.

Gate to release:

* deployment validation passes;
* model card is complete;
* checkpoint is uploaded outside GitHub;
* artifact manifest includes URL or ID, revision, size, hash, license, and creation command;
* README Optim record entry is backed by a reproducible record;
* release lineage is documented;
* user or maintainer approves the release.
