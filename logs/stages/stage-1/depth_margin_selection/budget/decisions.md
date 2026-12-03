# depth_margin_selection — budget decisions

Stage 1 experiment comparing three depth-selection metrics for the same 36 -> 16 student (KL baseline D, signed
gradient margin, real-bypass margin). Records here follow AGENTS.md 3.2 (budget records live with the experiment).

## 2026-12-03 — Top-up verified; no authorization issued (preparation round)

- Context: the maintainer reported a $150 RunPod top-up and asked, in the same message, for the preparation of this
  experiment only (stop at READY_FOR_REVIEW; no formal selection, initialization, training or evaluation).
- Ledger read once, live, at 2026-12-03T08:01:37Z
  (`provider/runpod_billing_v2_2026-12-03T0801Z.json`, `scripts/shared/project_position.py --snapshot`):
  - account balance $166.3952 (previous snapshot 2026-12-02T21:57Z: $16.3952, so +$150.0000 arrived);
  - current spend $0.00/h; no pods; no network volumes;
  - provider billed $1,193.6043; committed $1,193.6403 (seven partially posted tails, $0.0360 in all);
  - project cap $1,210.00 (newest grant stating one:
    `logs/stages/stage-1/depth_merge/budget/approvals/dmr1_dmr1_mix_select_grant.json`); remaining $16.3597.
- Decision: the top-up raises the account balance only. It does not raise the project cap and does not reopen any
  closed grant's void remainder. No grant or authorization is issued in this round; every paid step of the formal
  phase is priced in the proposal (`plans/`) for the maintainer's review, with the cap difference stated there.
- Alternatives considered: none; the brief rules out treating the top-up as a cap raise.
- Revisit when: the maintainer reviews the READY_FOR_REVIEW report.

## 2026-12-03 — Formal-phase proposal for review; project-cap shortfall stated

- Context: the preparation is complete at $0 (`docs/stages/stage-1/depth_margin_selection/REVIEW.md`).
- Proposal (`plans/proposal_formal.json`, estimates from D's measured DEPTH timing and training unit and this data's
  own sizes; the tree-mask penalty 1.3x is assumed, not measured):
  - `dms_generate`: expected $0.76, hard cap $2.26, reserve $1.00;
  - `dms_select`: expected $8.23, hard cap $9.47, reserve $1.00;
  - `dms_train` x 2: expected $32.51, hard caps $36.39, reserves $2.00;
  - total expected $41.50; hard caps with reserves $52.12.
- Against the live position (remaining $16.3597 under the $1,210.00 cap): short by $35.76 in hard caps with
  reserves ($25.14 at the expected cost). The $166.40 balance covers either; the cap is the maintainer's decision.
- Decision: none issued. No grant, kind or authorization exists for this experiment.
- Revisit when: the review decides the data definition, the cap and the storage (REVIEW.md section 9).
