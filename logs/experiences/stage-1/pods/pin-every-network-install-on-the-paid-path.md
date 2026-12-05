# Pin every network install on the paid path

- **Date:** 2026-12-04 (UTC)
- **Status:** repaired in the commit that adds this entry: `huggingface_hub[hf_transfer]==2.5.0` in the shared setup,
  and a test that requires a version on every PyPI install there. Whether 2.6.0 caused the stalls is a hypothesis.
  Every setup since the pin was normal:
  - `dms_train_20261204_175158`, US-MO-1, 2.3 min;
  - `dms_train_20261204_214016`, US-TX-4, 2.0 min;
  - `drs_select_20261205_122840`, 2.0 min;
  - `drs_train_20261205_131358`, EUR-IS-2, 2.5 min.
  EUR-IS-2 is the datacenter where the fourth unpinned draw stalled. That makes the client the likely cause,
  though it is still not proven.
- **Where:** depth_margin_selection, the takeover of the pure-gradient arm:
  - `dms_train_20261204_145702`;
  - `dms_train_20261204_161100`;
  - `dms_train_20261204_170130`
    ([diagnosis](../../../stages/stage-1/depth_margin_selection/runs/dms_train_20261204_170130/closeout/diagnosis.md)).
- **Applies to:** `scripts/shared/pod/autoinit_preflight_setup.sh`, which every Stage-1 pod session runs, and any setup
  script that installs from PyPI on a paid pod.
- **Cost:** $1.17 + $0.69 + $0.45 across the three stalled setups.

## What happened

The shared setup installed its relay client with an unversioned `pip install "huggingface_hub[hf_transfer]"`.
huggingface_hub 2.6.0 was released at 13:42Z. Each of the next three pods installed it, and each stalled in the relay
wheelhouse fetches, with 0-byte `.incomplete` files open. They ran in three datacenters, two of which had set up
normally before. Under 2.5.0 the same setup had finished in 2.8 min that morning.

## Cause

Not proven. The timing matches exactly, and nothing else changed on the pods' side. The dev box cannot reproduce the
stall under either version, because its own link is the bottleneck.

## Lesson

A paid path must not change its own tools between two sessions without a commit. An unpinned install hands that
decision to whoever publishes next, at any hour, mid-campaign. It also breaks the reproducibility a run's record claims
(P4): the session commit no longer names the environment that ran.

## How to apply

- Every network install a pod setup runs names an exact version. The offline installs from the relay wheelhouses
  are already pinned by their lock files.
- When setups that used to be fast turn slow across datacenters at once, list what the pods installed from the network
  that day, and compare release times with the first slow setup.

## Reflection

The comment above this install said the paid path had "no PyPI at all", which was true of the environments but not of
the transfer client that fetched them. The audit that pinned the wheelhouses stopped at the environments, and the one
tool that every transfer depends on was left floating.
