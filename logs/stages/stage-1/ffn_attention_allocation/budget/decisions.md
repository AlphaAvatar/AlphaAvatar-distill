# ffn_attention_allocation — budget decisions

Stage 1 experiment on the FFN / attention capacity allocation near SOB1's ~2x FFN + attention arm: FFN 3,200 with 24
query heads and FFN 4,480 with 8 query heads (8 KV heads, 36 blocks, hidden 2,560), built from the original teacher
with SOB1's operators and recovered with SOB1's recipe, both new arms trained at once on one pod with two L40S.
Records here follow AGENTS.md 3.2 (budget records live with the experiment).

## 2026-12-23 (UTC) — Preparation at $0, READY_FOR_REVIEW; proposals, funding and storage gaps stated

- Context: the maintainer's brief of 2026-12-23 asked for the implementation, validation, plans, quote, storage plan
  and proposals, stopping at READY_FOR_REVIEW. It authorizes $0 preparation only: no paid resource, GPU build or
  check, training or evaluation; no artifact issued; the project cap unchanged.
- Decision (this preparation's, for review):
  - Structures: the brief's three counts reproduce from the real implementation (2,028,862,976 / 2,017,066,496 /
    2,005,270,016); each side differs from the central arm by 11,796,480 (+/-0.585%), reported as near the same
    scale, never strictly parameter-matched.
  - Attention: the 24- and 8-head selections are taken from the packed search journal's recorded full score table on
    the teacher (state 87ee6206), every input identity checked and the 16-head selection reproduced; the build
    re-measures the table on the pod and stops unless the 24 / 16 / 8 selections are identical.
  - FFN: no full score table exists under the FFN profile, so the build runs one teacher statistics pass on an L40S
    (gates: 3,072 = the journal's state, 3,840 = SOB1's child) and keeps the scores for later reuse.
  - Two kinds on DMR1's session mechanism: `faa_build` (one L40S, 100 GB) and `faa_train` (a pair kind: one pod, two
    L40S, one independent single-GPU trainer per arm, released together; 200 GB). A single-arm attempt is failure
    recovery only, from that arm's own save points.
  - Plans: expected plans (`plans/expected/`, initialization identity null); the formal plans are derived from the
    adopted init records after the build and must differ from the expected ones in that identity alone.
  - The central comparator (SOB1 `ffn_attention-s20260726`) is reused: both sets complete on their files, bound to the
    final `589acf28...` and to the protocol hashes the new arms will bind; its weights' bytes were retired 2026-12-06
    (tombstone), which the comparison does not need.
- Live readings (read-only, 2026-12-23T09:29Z): provider billed $1,503.7963, committed $1,503.8004, project cap
  $1,515.00, remaining $11.1996, balance $11.2033, no pod, no volume; relay used 40.63 GiB, headroom 46.89 GiB; dev box
  17.0 GiB free; L40S listed at $1.09/h, stock Low.
- Proposals (`plans/proposal_faa_build.json`, `plans/proposal_faa_train.json`; nothing granted):
  - `faa_build`: expected $0.88, cap $1.9078 (driver 46.3 min);
  - `faa_train`: expected $43.03 (1,148.7 billed pod minutes until the slower arm ends; the faster arm's GPU idles
    about 162 min, priced), cap $54.7861 per session and cumulative (driver 1,342.3 min, unit deadline 19.09 h);
    one-arm attempt caps $26.93 / $23.42;
  - need $57.6939 (both caps + one $1.00 reserve) against $11.20 left under the cap and $11.20 of balance: short
    $46.49 on each; proposed (rounded up to $5) a $50 cap raise to $1,565 and a $50 top-up. The build alone is
    fundable now.
- Storage: the pair's relay peak needs 60.07 GiB against 39.37 GiB after the build (short 20.70 GiB). The dev box
  cannot take the four FL-family relay objects (22.40 GiB). Feasible combinations need a maintainer decision on kept
  weights (B: relocate the four and retire U-FL-Merge's init and final on the dev box; C: retire FL-Next's two finals
  and relocate the two FL inits) or a storage purchase (D). Nothing was moved, retired or bought.
- Alternatives considered:
  - deriving the 24- and 8-head lists from the 16-head list, or the FFN sizes from the kept 3,072 / 3,840 lists
    (refused: a kept list is not a ranking);
  - reusing TPI1's FFN sums (refused: another calibration profile);
  - building the inits inside the pair session (refused: the plans bind the init's identity before a session is
    issued);
  - training the two arms one after the other or with DDP (refused by the brief).
- Expected upside: a decision-ready round in which only the review, the funding and the storage choice stand
  between the brief and a launch.
- Risks:
  - the 24-head arm's conservative memory estimate exceeds the L40S (expected margin 1.33 GiB; the central arm's
    least free 0.99 GiB);
  - two near-ties in the attention selections (0.28% / 0.05% relative), guarded by the build's re-measurement gate;
  - two L40S on one machine at Low stock.
- Revisit when: the maintainer reviews this preparation (`docs/stages/stage-1/ffn_attention_allocation/REVIEW.md`).
