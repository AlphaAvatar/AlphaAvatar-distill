# P12. Human review is required for expensive or irreversible actions

> Agent contract, section 1 (Development Principles). Indexed by [`AGENTS.md`](../../../AGENTS.md), which lists every clause cited by number.

Agents may autonomously code, refactor, test, create logs, run small experiments, and update documentation.

Agents must request human confirmation before:

- starting paid, long-running, or multi-GPU training;
- uploading checkpoints or model cards;
- deleting logs or artifacts;
- replacing official evaluation data;
- changing record rules;
- adding heavy dependencies;
- changing the public project mission;
- declaring an official optimization record.

## P12.1. Autonomous engineering repair inside an approved envelope

Once a maintainer has approved an **engineering validation** with a stated
budget and scope, ordinary engineering failures inside that envelope are the
agent's to diagnose, repair and revalidate **without a further approval**. This
applies across the whole pipeline, not to one phase.

Ordinary means: setup failed; a dependency is missing; an interpreter or
environment is wrong; a CUDA/device/dtype/shape integration test failed; an
engineering launcher or artifact check needs a narrow repair. For each one:
preserve the exact environment, command, exit status and traceback; classify
the failure; implement the smallest coherent fix; run the targeted regression;
record a reproducible implementation identity; and rerun.

"Run the targeted regression" is scoped to the **observed** failure being
repaired — the smallest set of tests that shows this failure is gone and
nothing next to it broke. It is not a licence to run a broad suite under that
name, and it does not extend to ordinary edits that no failure prompted. See
P8.3.

The envelope is what makes this safe, and it is **not** elastic:

* **The budget is cumulative across every resource and subrun of the task.** A
  rerun does not reset it, and a replacement resource does not receive a fresh
  allocation. Before each paid action, compute settled plus outstanding plus
  active cost, verify a useful attempt still fits before the soft stop, and
  preserve the teardown reserve. Deadlines are derived from the accepted
  billing rate, never fixed independently of price.
* **At most one active or potentially billing resource at a time**, and one
  create call per acquisition invocation. A corrected attempt is an explicit
  new subrun, not an invisible provider retry.
* Every rerun needs a recorded failure, a corrective action, a new subrun
  identity and sufficient remaining budget. Repeating an identical failure
  unchanged is not a repair.
* If ownership or billing status is ever unknown: create nothing else,
  prioritise reconciliation and teardown, and escalate if the safety boundary
  cannot be restored.

This authority ends where engineering ends. It never covers additional budget,
changes to frozen scientific protocols, retries of formal experiments, formal
recovery or confirmation evaluation, a release, or a merge. A scope or budget
expansion needs a new maintainer decision; routine repair inside the envelope
does not.

**A formal launcher invocation that aborts before measurement begins is an
engineering subrun, not a retried experiment.** When a task-specific governance
artifact explicitly authorizes autonomous pre-science retries inside a
cumulative budget, an invocation that ends before formal training or
measurement starts produced no measurement to retry. Preserve and close that
attempt — it consumed its one-use chain even at $0 — then diagnose, repair,
build a **fresh** chain under a new attempt identity, and retry, without asking
for another approval. Do not reuse the consumed chain, and do not treat the
incrementing attempt number as a scope expansion.

This exception is about retry governance only. It never permits retrying,
resuming, pooling, or re-running a scientific measurement once formal training
or measurement HAS begun, and it never widens the budget: the cumulative
envelope above still governs every subrun. If it is uncertain whether formal
measurement started, that uncertainty is itself a stop condition.

**A deterministic paid failure may not be retried unchanged.** If a new paid
attempt would terminate with the same normalized deterministic failure
signature as the preceding paid attempt, and nothing in code, config or
environment has changed that could plausibly address it: **DO NOT CREATE
ANOTHER PROVIDER RESOURCE.** Diagnose first. A new paid retry requires
preserved prior failure evidence, an identified cause, an actual corrective
action, a new implementation/config/environment identity where relevant, the
smallest regression proving the observed failure is addressed, and sufficient
remaining phase budget.

Provider capacity, a cold host and a transient acquisition failure are
different: when the evidence supports a provider transient, the ordinary
backoff and reacquisition policy applies. The distinction is classified, not
assumed — `aadistill.infrastructure.failure_signature` returns a signature for
a deterministic failure and `None` for a transient one, and
`session_prechecks.same_failure_gate` is the enforcement, immediately before
the create call. A3 created twenty-one paid pods discovering one missing setup
variable because this rule was written down and nothing executed it.

**Phase-level authorization does not need intermediate approvals.** Once a
maintainer explicitly authorizes an entire experimental phase with frozen
science, a cumulative budget, a hardware boundary and an artifact/evidence
contract, ordinary engineering implementation, diagnosis, correction and
retries inside that phase proceed without returning. Do not manufacture
approval boundaries between driver, launcher, rehearsal, GPU execution,
evaluation and aggregation — they are one authorized phase, not six.

**Formal-measurement failure handling.** The goal is terminal completion, not
stopping at every engineering failure. If formal measurement has NOT begun,
ordinary engineering failures are repaired and retried inside the phase
envelope. If formal work HAS begun but an engineering failure prevents that
unit from producing a complete valid endpoint: preserve the failed or
incomplete attempt, do not pool partial measurements, do not selectively
retain favourable results, repair the defect, and rerun the SAME frozen
unit/seed under the same protocol — but only where that produces one
*replacement* complete endpoint rather than an optional second measurement. If
a complete valid measurement already exists, do not rerun it looking for
another result.

Stop and report when the remaining budget cannot fund a corrected test plus
teardown, when a cumulative boundary is reached, when a resource may still be
billing and cannot be reconciled, when continuation would require changing
frozen science or permissions, or when the validation passes. Do not stop
merely because another ordinary engineering test failed.

**A WRONG ASSUMPTION IN YOUR OWN IMPLEMENTATION IS AN ORDINARY FAILURE.**
**MAINTAINER DECISION 2026-10-07.** This is the clause that was missing, and
the one most often read backwards. An instruction to stop on an identity
mismatch, a verification failure, a digest divergence or a comparison that
disagrees exists to prevent **adopting a wrong result**. It does not ask for a
maintainer review every time the *harness that produced the comparison* is
itself wrong. Those are different events and they get different handling:

```text
the mechanism is wrong        → ordinary engineering failure → repair, retry
the mechanism is right and
the RESULT still disagrees    → material → preserve, report, do not adopt
```

So do **not** return merely because:

* an asset was not staged, or was staged under the wrong name;
* a registry, adapter or process-global was not initialized;
* a path, journal, config or artifact lookup was wrong;
* **a reconstruction, replay or reproduction assumption was wrong** — including
  an assumption about historical execution state;
* a launcher, driver, collector or pod harness had an ordinary implementation
  bug;
* the check you wrote read an adjacent field instead of the one the consumer
  reads.

Diagnose, repair and retry inside the existing budget. The stop condition is
narrower than "the comparison failed": it is **the comparison failed after the
mechanism demonstrably reproduced the conditions it claims to reproduce.**
Until that is true, a mismatch is evidence about the harness, not about the
science, and must not be reported as a finding about the artifact.

**Reproducing a historical execution state is reconstruction, not search.**
When a replay must start from state that an earlier run held in memory rather
than on disk, derive the finite set of candidate states **from the execution
mechanism** — the loader, the documented in-place mutations, the deterministic
expansion order, the committed identities — and let the recorded identity pick
which one was actually used. Record the derivation. Do **not** sweep
configuration values until one happens to match: a root fitted to an outcome
proves nothing about the outcome, and a derivation that cannot name its
candidate set is a search wearing a replay's name.

**Operator-internal measurement required to reproduce a fixed path is part of
rematerialization**, not a new experiment. Re-running a causal-KL sweep inside
a DEPTH operator because that is how the operator decides what to remove is
replaying the operator, and it does not reopen any selection the search made.

**Each task's dollar amounts live in that task's governance artifact, never in
reusable core.**

## P12.3. Close a run's observers in its own terminal path

When a run reaches a terminal state — success, failure, teardown, abort — close
its monitors, tails, pollers and background watchers **in the same code path
that handles the terminal state**. Not in the next status report, not when
someone notices them later.

An observer left armed on a finished run is not harmless. It keeps producing
output that reads as live, it re-invokes the agent on a run that has nothing
left to say, and it hides whether anything is actually still executing — which
is precisely the question a session must be able to answer before it creates
another paid resource. In this programme the maintainer has had to point out
leftover watchers on a completed run more than once; each time the terminal
handling had already run and simply did not include this step.

Terminal handling owes, together and in one place: the terminal marker or
status, the evidence write, the resource teardown, **and the observer
shutdown**. A report that says a run is finished must be able to say that its
watch set is empty.

## P12.2. Integration to `main` is SQUASH AND MERGE

**MAINTAINER DECISION 2026-10-03.** Every integration of a working branch into
`main` from now on is a **squash and merge**: one commit on `main` per
integration, whatever the branch's internal commit count. Fast-forward and
ordinary merge commits are no longer the route.

This does not relax P12.1. A merge still needs a maintainer decision; this says
only what shape the merge takes once that decision exists.

**Why a squash, and what it costs.** A round's internal history is working
material — a sequence of repairs, regenerated records and corrected
measurements that is useful while the round is live and noise afterwards. The
2026-10-03 integration landed **597 commits** on `main` in one step, nine days
of campaign history, and nothing about `main` is easier to read for having them
individually. One commit per integration makes `main` a list of completed
rounds.

**The cost is real and it is a reproducibility cost, so it is handled rather
than accepted.** This repository binds scientific evidence to specific commit
hashes — `session_commit`, `authorized_session_commit`, `head_commit`,
`swept_base_commit`, `declared_at_commit`, and the commit a comparison artifact
names as having computed it. **785 records did so as of 2026-10-03.** Those
hashes exist on the working branch and a squash commit is not one of them, so
P4's requirement that an experiment be reproducible from its logged code state
depends entirely on those commits remaining reachable.

Therefore, every squash integration owes all three of:

* **The source branch is NOT deleted.** Not after the merge, not later as
  tidying. It is the only thing keeping 785 records' commit hashes reachable,
  and the usual post-squash cleanup — the one the host offers by default —
  would silently invalidate every one of them. A branch whose commits a record
  cites is evidence, not clutter.
* **The squash commit names the range it collapses**: the source branch, its
  tip hash, and the merge base. A reader holding a hash from an experiment log
  must be able to find which integration carried it without searching every
  branch.
* **The state docs say what `main` carries**, recorded on the branch *before*
  the integration, so `main` lands on a tree that describes itself rather than
  trailing the record of its own contents.

The first of those three is **checked, not merely required**:
`scripts/maintenance/consolidation/converge_before_sweep.py` resolves every commit hash the
records cite against the object store in one batch call — 606 hashes across 788
files in 0.14 s — and reports an unreachable one as a launch-blocking problem
naming the record that cites it. It is skipped on a shallow or single-commit
checkout, which legitimately cannot answer. A rule whose violation is invisible
until someone needs a hash is not a rule.

**After a squash integration, cut a FRESH working branch from `main`.** This is
the operational consequence and it bites immediately: a squash commit does not
have the branch's commits as ancestors, so the branch is no longer an ancestor
of `main` and `main..branch` still lists everything already integrated.
Continuing on the old branch and squashing again would re-apply the whole
range. Cut a new branch from `main`, keep the old one — P12.2 forbids deleting
it anyway, and now it has a second job: it is where the integrated round's
commit hashes live.

The branch name is worth choosing at that moment rather than inherited. The
2026-10-03 integration left `review/c3-operator-batching` holding the A3 round
and the whole D1 design, which is a name that stopped describing its contents
two rounds earlier.

**If preserving the branch ever becomes impractical** — too many stale
branches, a host-side limit — the answer is not to delete one a record cites.
It is to decide, as a maintainer decision with its own record, how
commit-bound evidence is re-anchored first. Deleting the branch and
discovering the breakage afterwards is the failure this clause exists to
prevent.
