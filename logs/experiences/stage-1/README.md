# Stage 1 experiences

Lessons from Stage-1 failures (projection and structural initialization: selection searches, initialization builds
and their recovery training) that apply to the stage's other experiments. Rules: [AGENTS.md 3.10](../../../docs/agents/3-log-requirements.md#310-experience-records);
template: [`../README.md`](../README.md).

## Training: the training chain, save points, finals

| lesson | date | status |
| --- | --- | --- |
| [Finish the last save point's copy before putting the final](training/finish-the-last-save-point-copy-before-the-final.md) | 2026-12-04 | repaired; teardown gate open |
| [A check that keeps a loss keeps its graph](training/a-check-that-keeps-a-loss-keeps-its-graph.md) | 2026-12-12 | repaired at $0 (caught in review) |
| [A completeness check starts from the expected set](training/a-completeness-check-starts-from-the-expected-set.md) | 2026-12-15 | repaired at $0 before the session (caught in review) |
| [Price a relay object at the size it is written, not at its formula](training/price-a-relay-object-at-the-size-it-is-written.md) | 2026-12-14 | repaired at $0 before the session (caught in review) |
| [An uncertain upload is keyed by its bytes and settled, never priced again](training/an-uncertain-object-is-keyed-by-its-bytes-and-settled.md) | 2026-12-15 | repaired at $0 before the session (caught in review, three times: a refused retry, the baseline, shared objects) |
| [A published object outranks the evidence pulled before it, and only a fact licenses a deletion](training/a-published-object-outranks-pulled-evidence.md) | 2026-12-15 | repaired at $0 before the session (caught in review, twice: small files by size, an incomplete final) |
| [A resumed run's log holds several trajectories; only one is the model's](training/a-resumed-log-holds-several-trajectories.md) | 2026-12-15 | repaired at $0 before the session (caught in review) |
| [No arm's final waits on another arm's removal](training/no-final-waits-on-another-arm-s-removal.md) | 2026-12-15 | repaired at $0 before the session (caught in review) |
| [A check that scores each engine along its own continuation depends on which continuation was generated](training/a-check-along-each-engine-s-own-continuation-depends-on-the-continuation.md) | 2026-12-21 | not changed in code; corrected 2026-12-22 (implementation and cause as measured); $0 fixed-continuation plan prepared ($0.2301) |

## Pods: acquisition, setup, monitoring, teardown

| lesson | date | status |
| --- | --- | --- |
| [A config copied from a base-model save loads as a pooling model](pods/a-config-copied-from-a-base-save-loads-as-a-pooling-model.md) | 2026-12-31 | repaired at $0 ($0.3457, one prep attempt; the inits kept durable) |
| [Pod setup time is a property of the draw](pods/pod-setup-time-is-a-property-of-the-draw.md) | 2026-12-04 | not changed in code; 10-minute checks |
| [Pin every network install on the paid path](pods/pin-every-network-install-on-the-paid-path.md) | 2026-12-04 | repaired (pinned; four normal setups since, one in the stalled datacenter); cause likely, not proven |
| [Map the real input file through every loader the session runs](pods/map-the-real-input-through-every-loader.md) | 2026-12-12 | repaired ($0.153, one attempt) |
| [A start barrier decides on one reading of every party](pods/a-start-barrier-decides-on-one-reading.md) | 2026-12-15 | repaired at $0 (caught in review) |
| [A lock serializes; it does not bound](pods/a-lock-serializes-it-does-not-bound.md) | 2026-12-15 | repaired at $0 (caught in review) |
| [A new session shape changes what the gates read](pods/a-new-session-shape-changes-what-the-gates-read.md) | 2026-12-16 | repaired ($0.10 of gate-held time) |
| [A bounded wait is still a blocking waiter](pods/a-bounded-wait-is-still-a-blocking-waiter.md) | 2026-12-15 | repaired at $0 (caught in review; the first fix starved, caught by the rehearsal; the latest start, caught in the next review) |
| [Run a new driver's entry points as the session runs them](pods/run-the-entry-point-as-the-session-runs-it.md) | 2026-12-18 (twice); 2026-12-26; 2026-12-28 (twice); 2026-12-31 | repaired ($0.9927, one build attempt; the second at $0; the third $0.1271, MOS's first diagnostic attempt, nothing measured; the fourth and fifth $0.1509 and $0.1513, MOI's first two prep attempts, nothing built; the seventh, a launcher module named like `concurrent`, two MOI round-2 trainings, nothing trained; now a repository test) |
| [Size a pod's host memory from the container's limit, never from MemAvailable](pods/size-host-memory-from-the-container-limit.md) | 2026-12-26 | repaired at $0 (disk staging, cgroup gate, admission before setup); the gate had refused at $0.1469 before any fetch (MOS's numerics check) |
| [A slow host starves the shared relay lock](pods/a-slow-host-starves-the-shared-relay-lock.md) | 2026-12-29 | repaired at $0 in the shared durability code; not yet exercised on a real pod |
| [An operator's deletion records no cost](pods/an-operator-deletion-records-no-cost.md) | 2026-12-29 | FIXED 2026-12-29 in the shared runner (`SessionRunner.settle_cost`); this run's record stays reconstructed |
| [A dev-box pass is not a pod check](pods/a-dev-box-pass-is-not-a-pod-check.md) | 2026-12-29 | repaired at $0 before the session (caught in review) |

## Records: authorization, closeout, bookkeeping

| lesson | date | status |
| --- | --- | --- |
| [A closeout takes the run's kind from the command line](records/closeout-takes-the-kind-from-the-command-line.md) | 2026-12-04, 2026-12-10 | fixed 2026-12-10 |
| [A relocation back to a tombstoned path withdraws the old tombstone](records/a-relocation-back-to-a-tombstoned-path.md) | 2026-12-05 | repaired in the record; tool open |
| [A record's time is read, never typed](records/a-record-s-time-is-read-not-typed.md) | 2026-12-07 | corrected in the record; tool open |
| [A reported number carries its scope](records/a-reported-number-carries-its-scope.md) | 2026-12-08, 2026-12-13 (twice), 2027-01-01 | corrected in the reports; 2026-12-13 repaired in `v3_mse_result`, then pooled times, rounding and the state's budget positions; 2027-01-01 exact training exposure (`shared/training_exposure.py`), derived depth-map roles |
| [A gate that reads a file is tested on the file its writer produces](records/a-gate-on-a-file-is-tested-on-its-writer-s-output.md) | 2026-12-08, 2026-12-10, 2026-12-18, 2026-12-26 | repaired four times (the third and fourth $0 near misses: a borrowed takeover; MOS's numerics report) |
| [The pod recomputes a kind's conditions from the files it holds](records/the-pod-recomputes-the-conditions-from-tracked-files.md) | 2026-12-11 (twice) | repaired (`v3_mse.baseline`, `v3_mse_training.comparator`); clean bundle clone and the experiment's tests before a new kind's grant |
| [Price every attempt from what is left, in integer ticks](records/price-every-attempt-from-what-is-left.md) | 2026-12-12, 2026-12-15 | repaired at $0 (caught in review, twice) |
| [A test never writes a real record](records/a-test-never-writes-a-real-record.md) | 2026-12-13 | repaired (test isolated; record restored by the real retention check) |
| [A sealed identity binds every file it names](records/a-sealed-identity-binds-every-file-it-names.md) | 2026-12-29 | repaired at $0 before any session (caught by the targeted suites) |
| [Pass the evidence root; never rebuild it](records/pass-the-evidence-root-never-rebuild-it.md) | 2026-12-15 | repaired at $0 (caught in review) |
| [Derive a pod product's identity for the device the pod will use](records/derive-a-pod-identity-for-the-pod-s-device.md) | 2026-12-17 | near miss at $0; checks run with `--device cuda` |
| [A copy is redundant only to the readers that can reach the other copy](records/a-copy-is-redundant-only-to-readers-of-the-other.md) | 2026-12-18 | repaired at $0 before the session (caught in review: the final's relay copy waits for its evaluation) |
| [A block's source layer is a fact of its own, not its span's first member](records/a-block-s-source-is-not-its-span-s-first-member.md) | 2026-12-18 | caught at $0 before any session (FL-Next: the next-kept rule puts the kept layer last in its span) |
| [A position read that expects a pod cannot prove there is no pod](records/a-filtered-pod-list-cannot-prove-no-pod.md) | 2026-12-19 | caught at $0 by a real `issue --dry-run` (FL-Next's pre-issue checks: `account_pods` leaves out the expected pods) |
