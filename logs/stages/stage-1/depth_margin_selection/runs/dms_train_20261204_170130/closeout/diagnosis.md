# dms_train_20261204_170130 (depth_margin_grad takeover from step_007728, fourth draw): setup stalled, stopped at 20 min

## Session

- **The draw:** the datacenters rotated between two groups, EUR-IS-1 in neither.
  - Group 1: US-TX-4, US-TX-3, US-MO-1, OC-AU-1, US-NC-1, EUR-IS-2, EU-NL-1.
  - Group 2: every other datacenter.
  - Six capacity refusals, then attempt 7 created pod `ttxmwdjuot2blu` in **EUR-IS-2** at 17:14:48Z (L40S, $1.09/h).
- **Setup** started at 17:18:16Z. The dev box read the pod every minute:
  - the repo bundle took 40 s;
  - the session's relay inputs took 5 min (17:19-17:24Z);
  - the training wheelhouse reached about 1.8 GB in 4.5 min (about 7 MB/s);
  - from 17:32 to 17:37Z the workspace stayed at 3,922 MB. Five `.incomplete` wheel downloads were open; four had
    received 0 bytes.
- **Stop:** five minutes without progress counts as a stall, so the setup script was stopped on the pod at 17:38Z. The
  runner took its `setup_failed` path, and the pod was deleted at 17:39:00Z; the provider confirms it gone.
- **Money:** 24.2 min, **$0.4485** all in.

## Cause (the client is a hypothesis; the stall is measured)

A third datacenter showed the same stall, with 0-byte files open, while the dev box read the relay normally (11.2 MiB/s
for 2.5 GiB). One thing changed on the pods' side:

- **The unpinned client:** `autoinit_preflight_setup.sh` installed `huggingface_hub[hf_transfer]` without a version.
  huggingface_hub **2.6.0 was released at 13:42:26Z on 2026-12-04**.
  - The first session's pod set up at 01:07Z under 2.5.0, in 2.8 min.
  - Every slow setup since installed 2.6.0: 15:01Z (`_145702`), 16:15Z (`_161100`) and 17:18Z (this one, read on the
    pod: huggingface_hub 2.6.0, hf-xet 1.8.0).
- **The dev box does not separate the two versions:** 2.6.0 and 2.5.0 both fetched the same 2.5 GiB at 11.2 MiB/s,
  the dev box's own limit. A regression that appears only at pod bandwidth is therefore neither confirmed nor ruled
  out.
- **The other explanation remains:** step_006624's verifying download on the first pod was already slow at 10:00Z,
  under the training venv's pinned client (1.23.0), before 2.6.0 existed.

## Repair (P12.1, engineering)

`scripts/shared/pod/autoinit_preflight_setup.sh` pins `huggingface_hub[hf_transfer]==2.5.0`, the client of every
earlier fast setup. `tests/integration/test_pod_script_paths.py :: test_the_setup_pins_every_package_it_installs_from_pypi`
requires every PyPI install in the setup to name an exact version. It was checked against the unpinned line: it fails
there and passes pinned.

The training venv's client is pinned by `uv-cu128.lock` (1.23.0) and is unchanged. It is the client that restores the
save point and copies save points and the final.

## Retry

Yes, a fifth draw under the same grant, the same plan and the same rotating datacenter groups, with the pinned client
and 10-minute checks. If setup is normal (about 3 min), the client was the cause. If it is still slow, the cause is on
the relay's side, and the next step is to wait and measure, not to draw again.
