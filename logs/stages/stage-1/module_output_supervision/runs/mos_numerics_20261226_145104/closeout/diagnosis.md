# mos_numerics_20261226_145104: refused by the check's host-memory gate before any fetch (no measurement)

- **Pod:** `g4rmyx5j4l67gk`, one L40S, secure cloud, US-TX-3, $1.09/h, Container Disk 100 GB, no network volume;
  provider createdAt 14:56:04Z, setup done 15:01:06Z (5.0 min), driver started 15:01:13Z, refused 15:01:14Z, pod
  deleted 15:04:02Z; the provider confirms it gone and the account holds no pod and no volume after it
  (`outcome.json :: provider_reconciliation_after`). **Cost (recorded):** $0.1469 (7.98 min; GPU $0.1450, Container
  Disk $0.0018). The provider's own bill for the pod had not posted at the closeout; see `closeout/billing.json`
  when it is read.
- **What happened:** the driver's preflight passed (`MARKER:PREFLIGHT_OK`); its host-memory gate then read
  `/proc/meminfo :: MemAvailable` 374,633,070,592 B (349 GiB) and the cgroup's headroom (limit less usage)
  18,972,221,440 B (17.7 GiB), took the smaller, and refused against the registered need of 72,000,000,000 B
  (67.1 GiB): `REFUSED_HOST_MEMORY`, before any fetch, load or measurement
  (`evidence/module_output_supervision_numerics/report.json`, `error.json`).
- **Cause (verified):** the provider's create answer gives the pod's container memory as **62 GB**
  (`memoryInGb: 62`, the launcher's `create_raw_d1_a1.txt` on the dev box). The check's need (numerics.json ::
  host_memory: eight host fp32 copies of the trainable gradients, 52.8 GB, plus the term's host buffers, the local
  reference's captures and a margin) is larger than the whole container, whatever its page cache. The need was
  derived against `MemAvailable` as the diagnostic's pod recorded it (1,329 GiB): inside a container that file reads
  the host machine's memory, not the container's limit. The gate read the cgroup and refused correctly; only the
  registered memory plan is infeasible on this pod type. The headroom's 17.7 GiB also counts reclaimable page cache
  from setup as used; even with all of it free the container's 62 GB is below the 72 GB need.
- **Measurement:** none. No fetch, no load, no M1, M2 or local-reference record, no attention-kernel record. The
  open item (joint / split consistency) is unchanged and stays OPEN; lambda 3.8 is not frozen.
- **Terminal state, as recorded:** the report `REFUSED_HOST_MEMORY` at both places (the same bytes, sha256
  58975f81...), `MARKER:DRIVER_FAILED` then `MARKER:RUN_FAILED`, never ALL_DONE. The runner's gate refused
  `required_products_secured` (the driver is not done) and took the emergency teardown, recording
  `PRODUCTS_UNSECURED / ARTIFACT_LOSS_RISK`: that is the gate's wording for every end other than ALL_DONE. In fact
  every file the driver wrote was secured: 3 files, nothing pending, the final listing verified by sha256, and the
  collector's archive equal to the pulled copies (`evidence/`). `session_completion.json` lists `identity` and
  `files` unfinished because a report refused before the load records neither.
- **Retry: not within the grant.** The cumulative cap leaves $1.1861 − $0.1469 = $1.0392. Under the launcher's fixed
  terms (setup 25 min, transfer 5, closeout and recovery reserves) that funds a driver window of at most 2.1 min at
  the granted $1.11/h (3.0 min at $1.09/h); the check expects 6.4 min (bound 9.6) before any memory repair, so an
  attempt could not reach a valid result. As the grant says, the run is closed out and reported; the ceiling is not
  enlarged.
- **Repair options (for the maintainer; none done):**
  1. Stage the comparison set on the container disk instead of host memory: repeat 1's four fp32 gradients while
     repeat 2 runs, and the float32 reference's four while the registered computation runs on the cut (26.4 GB on
     disk). Host need about 26.4 + 6.0 + 3.9 GB + margin, inside 62 GB; the readings are the same bytes (fp32
     written and read back unchanged). Its I/O adds minutes to the estimate, to be re-quoted.
  2. Compute each measurement's Gram as its passes complete (the diagnostic's own order: two to three host copies),
     with the comparison set on disk as in 1: less host memory, more code change.
  3. A draw with more container memory (a two-GPU pod bills two GPUs): not recommended.
  Each needs a new ceiling. At the kind's terms a fresh attempt costs $1.1861 at 9.6 driver minutes, $1.2195 at
  11.3, $1.2333 at 12.0 (all-in at $1.11/h).
- **Also recorded:** the gate's record should carry the cgroup's limit and usage beside the headroom, and the
  container's memory should be checked against the need from the create answer before the setup is spent.
