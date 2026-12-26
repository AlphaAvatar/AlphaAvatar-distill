# mos_numerics_20261226_165432: three draws refused by the host admission before setup (no driver ran)

- **Draws:** `v5uo1s396m1f32` (OC-AU-1, created 16:58:14Z), `g935sykttlxs9v` (OC-AU-1, 17:00:27Z), `mnngeyqkvpe1hr`
  (US-TX-4, 17:01:02Z), each one L40S at $1.09/h, 100 GB Container Disk, no network volume; one at a time, each
  released with the provider's confirmation (`runtime/session.json :: draws[].release.confirmed_not_billing`) before
  the next was created; the last deleted at 17:04:53Z, the provider confirms it gone; the account held no pod and no
  volume after it. **Cost (recorded):** $0.123 (6.68 min from the first create; GPU $0.1214, Container Disk
  $0.0015). The provider's billing rows: `closeout/billing.json` when read.
- **What happened:** the runner's host admission (after the image identity, before setup) refused every draw:
  "the provider's record of <pod> states no container memory (None)". No setup, no driver, no measurement.
- **Cause (verified):** `numerics_resources.container_admission` read `memoryInGb` from `GET /v2/pods/{id}`
  (`RunPodProvider.pod_record`), which does not state it; the provider's create answers did: 94, 94 and 188 GB
  (`closeout/pod_resources.json`), each above the 72.98e9 B the plan demands. The test had stubbed a provider record
  that carried `memoryInGb`, so the reader was never run on the record the provider returns.
- **Repair:** the admission reads the provider's answer to the create that made the drawn pod (the runner writes
  `<scr>/create_raw_d<draw>_a<attempt>.txt` before setup), matched by pod id, and the REST v2 record only when that
  states the field; a draw with neither is not admitted. Run on this attempt's own create answers, the repaired
  admission admits all three draws. The test now reads create answers in the runner's shape with a v2 record that
  states no memory. `numerics.json :: resources.admission.reads` still names the REST v2 record: the file stays as the
  named supplement bound it (decided_on, by sha256); the code and this record state what is read.
- **Retry:** inside the supplement's ceiling: $1.5552 less $0.1469 and $0.123 leaves $1.2853; a new one-use artifact at
  that amount with a 14.6-minute driver window (all-in $1.2844 at $1.11/h, hard window 67.3 min). The driver keeps
  to the session's hard deadline, so after the startup and setup it has far more than the 13.9 minutes expected.
