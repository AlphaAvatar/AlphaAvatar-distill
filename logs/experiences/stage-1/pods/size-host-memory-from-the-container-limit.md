# Size a pod's host memory from the container's limit, never from MemAvailable

- **Date:** 2026-12-26 (UTC)
- **Status:** not changed in code; the gate that caught it worked as designed. The check's memory plan is to be
  repaired before another attempt (`runs/mos_numerics_20261226_145104/closeout/diagnosis.md`, repair options)
- **Where:** MOS's numerics check, its first session
  (`logs/stages/stage-1/module_output_supervision/runs/mos_numerics_20261226_145104/`).
- **Applies to:** every driver whose host-memory need is planned before its session: a need is compared with the
  container's limit, read from the cgroup and from the provider's create answer, never with `/proc/meminfo`.
- **Cost:** $0.1469 (one draw: setup, a refusal one second into the driver, the teardown); nothing measured, nothing
  lost. The grant's remainder ($1.0392) could no longer fund an attempt.

## What happened

The check registered a host-memory need of 72 GB (eight host fp32 copies of the trainable gradients plus buffers).
On the pod its gate read `MemAvailable` 349 GiB and the cgroup's headroom 17.7 GiB, took the smaller and refused
before any fetch. The provider's create answer had already said the container has 62 GB (`memoryInGb: 62`).

## Cause

The need was set against the diagnostic's recorded `MemAvailable` (1,329 GiB), which a container reads from the
host machine, not from its own limit: the same trap as the CPU count (`nproc` reports the host's CPUs). The plan
was never compared with the container's memory, which the create answer states.

## Lesson

A host-memory plan is checked against the pod type's container memory (the create answer's `memoryInGb`; on the pod
the cgroup's `memory.max`) before a grant is asked for. The gate reads the cgroup and refuses an unread or short
limit; it records the limit and the usage, not only their difference.

## How to apply

- Before pricing a driver with a large host-memory plan, read `memoryInGb` from a recent create answer of the same
  card (the launcher keeps it in `<scr>/create_raw_*.txt`) and keep the plan below it with a margin.
- Never read `MemAvailable` alone as the pod's memory; it is the host's.
- A gate that refuses on memory stays before any fetch, so the refusal costs only the setup.
