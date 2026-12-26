# Size a pod's host memory from the container's limit, never from MemAvailable

- **Date:** 2026-12-26 (UTC)
- **Status:** repaired at $0 (2026-12-26): the gradients staged on the container disk, a per-stage accounting with
  sourced inputs (numerics.json :: resources), the cgroup gate without a MemAvailable fallback, a disk gate, and a
  host admission before setup on the provider's memoryInGb; not yet run on a pod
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

## Repair

- The plan counts every host object alive at each stage above the gate's own reading and takes setup's page cache as
  used (its reclaim is not measured); the container needs setup's measured footprint plus that peak.
- Container memory is a property of the draw: 123 recorded 1 x L40S draws gave 62 to 251 GB. `runpodctl pod create`
  takes no memory request, so the runner's host admission (after the image identity, before setup) reads the
  provider's record and redraws a short container.
- The gate never falls back to the host's MemAvailable: an unreadable or unlimited cgroup refuses.

## Second occurrence (2026-12-26, the admission's source; $0.123, three draws)

The repaired check's host admission read `memoryInGb` from `GET /v2/pods/{id}` and refused three draws whose create
answers said 94, 94 and 188 GB: the REST v2 record does not state the container's memory. Its test had stubbed a
provider record carrying the field. Repair: the admission reads the provider's answer to the create that made the pod
(the runner's `<scr>/create_raw_d<draw>_a<attempt>.txt`, matched by pod id); the test uses a v2 record without the field
and create answers in the runner's shape (`runs/mos_numerics_20261226_165432/closeout/diagnosis.md`).

## How to apply

- Before pricing a driver with a large host-memory plan, read `memoryInGb` from a recent create answer of the same
  card (the launcher keeps it in `<scr>/create_raw_*.txt`) and keep the plan below it with a margin.
- Never read `MemAvailable` alone as the pod's memory; it is the host's.
- A gate that refuses on memory stays before any fetch, so the refusal costs only the setup.
- A gate that reads a provider field is tested on the provider's real record shape: read the field from a recorded
  answer of the same call (here: the create answer has `memoryInGb`, the v2 pod record does not) before trusting it.
