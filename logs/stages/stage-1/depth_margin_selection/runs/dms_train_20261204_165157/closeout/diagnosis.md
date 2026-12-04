# dms_train_20261204_165157 (depth_margin_grad takeover from step_007728, third draw): no capacity, stopped at $0

- **Draw:** limited to `--data-center-ids OC-AU-1,US-MO-1` after two slow setups in 202.181.159.x (see
  `dms_train_20261204_161100/closeout/diagnosis.md`).
- **Prechecks:** all passed at 16:53Z.
- **Creates:** attempt 1 (16:53:23Z) and attempt 2 (16:58:24Z) both got the provider's capacity refusal for an L40S
  in either datacenter. No pod was created.
- **Stop:** the maintainer asked for a wider draw at once, instead of the launcher's hour of retries. The launcher was
  stopped from the dev box at 17:00:24Z, while it waited between attempts 2 and 3, with no create in flight.
- **Account:** the account lists no pod; the closeout's reconciliation reads 0 resources.
- **Money:** $0. The one-use authorization is consumed.
- **Next:** a fourth draw.
  - Attempt by attempt, the datacenters rotate between two groups:
    - group 1: US-TX-4, US-TX-3, US-MO-1, OC-AU-1, US-NC-1, EUR-IS-2 and EU-NL-1, where this project's pods reported
      their datacenter and set up normally;
    - group 2: every other datacenter.
  - EUR-IS-1 is in neither group: its relay reads were slow on 2026-12-04.
  - The 10-minute checks continue.
