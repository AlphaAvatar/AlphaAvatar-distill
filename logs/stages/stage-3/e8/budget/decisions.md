# e8: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 5610-5640 -->
## 2026-08-10 — Pin the Stage 1 environment, and fix a silent 500× RoPE misread on the measurement path

- **Context:** preparing E8 needed a fresh initialization-time NLL for the pinned
  Stage 1 checkpoint. Measured on this dev box it came out at **11.3953**; the
  Stage 1 gate recorded **11.7482** on the same weights (sha256 `86fbba78…`), the
  same 40 documents, the same 21,080 positions and the same protocol. The teacher
  reproduced exactly (2.6265 vs 2.6264), so the evaluator and the data were fine.
- **Cause:** the Stage 1 checkpoint's `config.json` was written by transformers
  5.13.1 and stores `rope_theta: 5000000` inside the transformers-5
  `rope_parameters` dict. A transformers **4.x** reader falls back to the class
  default **10,000** — 500× wrong — and nothing raises. The teacher is immune
  because its config predates the format change, which is what makes the skew
  easy to miss.
- **Decision:** the canonical environment for Stage 1 artifacts is **transformers
  5.13.1 / torch 2.13.0** (the repo `.venv`), and `assert_rope_matches_config` is
  now called on the *measurement* path too — `measure_init_nll.py` and
  `init_stage1.py` both refuse to proceed and both record the resolved base.
- **Scope of the damage: none to any trained arm.** The guard already existed and
  `scripts/pod/*_setup.sh` already asserted `ROPE_OK` in both pod venvs before
  training. What was missing was the same assertion where numbers are *read*,
  which is the only reason a wrong number was ever produced.
- **Alternatives considered:** rewriting the checkpoint's config into the 4.x
  format — rejected, it would change the pinned checkpoint directory that every
  logged run forks from; treating 11.3953 as a new baseline — rejected, it is an
  artifact of a misread config.
- **Consequence for E8:** the baseline initialization is **remeasured** on the
  same device by the same evaluator as the treatment, and the historical 11.7482
  is reported as a separately-labelled third number, never substituted.
- **Revisit when:** the pod image's transformers major version changes, or a
  checkpoint is saved by a different major version than the one that reads it.

<!-- logs/budget/decisions.md lines 5641-5672 -->
## 2026-08-10 — The Stage 0 activation cache was lost; regenerate it and prove the initialization is unchanged

- **Context:** `artifacts/stage0/qwen3_4b_thinking_v1/activation_stats.safetensors`
  (1.95 GB, sha256 `aaeb2e4c…`) is absent from the dev box and was never on the
  relay — the relay's 780 files contain no `stage0/` path. Stage 1 cannot build
  *any* initialization without it, so E8 was blocked on an artifact whose loss
  nobody had noticed. Only the config survived.
- **Decision:** regenerate it on the dev box CPU at $0 (the teacher is already
  cached at the pinned revision; ~7 h), and gate E8 on two hashes: the
  regenerated statistics against `aaeb2e4c…`, and a **rebuilt positional
  initialization** against `86fbba78…`. The second is the one that matters — it
  is what proves the treatment initialization differs from the control's in the
  depth map and nothing else.
- **Registered branch, fixed before the answer is known:** both hashes match →
  proceed; statistics drift but the rebuilt init still matches → proceed and
  record the drift; the rebuilt init does **not** match → stop and report, because
  the projection can no longer be proven shared. Retraining the control from a
  rebuilt positional init (+$6.7, 2 arms) would then be a maintainer decision.
- **Also decided:** the statistics are **not** shipped to a pod. At 1.95 GB
  against a 0.72 MB/s uplink and a relay holding 84.69 GB against a
  private-storage limit it has already hit, the cheaper artifact is the 1.19 GB
  initialized checkpoint — so the dev box builds the initialization (12 s of CPU)
  and ships that. This is what splits E8 into two pods.
- **Alternatives considered:** regenerating on a pod — rejected, the collector
  accumulates float64 on the CPU, so it would be ~7 h of paid time; a reduced
  sufficient-statistics artifact (~107 MB) — rejected as new code and a new format
  for a one-off transfer problem; moving the collector to the GPU — rejected, it
  would change the numerics and destroy the hash comparison that is the point.
- **Revisit when:** any Stage 0 or Stage 1 artifact is deleted again. The real
  lesson is that a 1.95 GB artifact on the critical path of every future
  initialization had no manifest entry and no off-box copy.

<!-- logs/budget/decisions.md lines 5673-5699 -->
## 2026-08-10 — RESOLVED: the Stage 0 / initialization hash gate passed

- **Result:** the regenerated statistics hash to `aaeb2e4c…` and a rebuilt
  positional initialization hashes to `86fbba78…` — both bit-exact against
  records written four weeks earlier, from the logged config alone.
  `energy_captured_frac` 0.9323228843289764, `top_eigenvalue`
  0.5261361586510566, `min_kept_eigenvalue` 6.677785428271654e-05,
  `final_norm_weight_range` [-0.03870667333325841, 7.125069193436976], identical
  kept-Q-head sets and depth map.
- **Consequence:** E8 is a single-variable experiment; the treatment
  initialization differs from the control's only in the depth map. No control
  retraining is required, so the cost estimate stands at $12.41 hard backstop and
  the ask stays $10.08.
- **Also confirmed:** the `kept_layers` addition leaves the default path
  untouched — it produced the pinned bytes with the new code in place.
- **Benign detail, recorded so it is not rediscovered as a bug:** `build_student`
  casts the whole module to bf16, `inv_freq` included, so the student's *runtime*
  RoPE base reads 4,986,576 against a stored 5,000,000 (0.27%). The buffer is
  non-persistent, so a reloaded checkpoint rebuilds it in fp32; the saved config
  and the saved weights are unaffected and byte-identical to the pinned artifact.
  Only the init-time smoke forward uses the degraded buffer.
- **Still open:** the statistics have **no off-box copy**. The relay has no room,
  so a future loss costs ~83 min of CPU rather than being unrecoverable — which is
  acceptable, but it is a choice, not an oversight.
- **Revisit when:** relay storage frees up, or Stage 0 is ever re-collected with a
  different warm-up set.

<!-- logs/budget/decisions.md lines 5700-5737 -->
## 2026-08-11 — Do not cancel E8 on a worse initialization NLL

- **Context:** the contribution-guided map is 3.11× better than the positional map
  under the frozen calibration objective, and its initialization is worse on every
  step-0 diagnostic — `holdout_v1` +1.51, `fineweb_val_e7` +2.82, teacher-native
  +0.90 nats, with top-1 and rank worse on both streams.
- **Decision: proceed to the two-seed 2.96M training when funded.** The
  preregistration fixed this before the numbers existed: an initialization NLL is
  diagnostic and may neither promote nor cancel, absent a catastrophic validity
  failure. All seven registered abort conditions were checked and none fired.
- **Why this is not a rationalisation:** E7 measured a −5.22-nat NLL improvement
  that moved autonomous behaviour by exactly +0.0000. On this project's own record
  the general-LM diagnostic does not predict the endpoint, in either direction. If
  a −5.22 improvement predicted nothing, a +2.82 regression cannot be treated as a
  verdict.
- **What the search actually established, and what it did not:** it established
  that bypassing `[2,3,15,16,20,21,26,32]` in the *teacher* distorts its output
  distribution 3.11× less than bypassing the positional set. It did **not**
  establish anything about the compressed student, because the objective was
  measured at full width — 2560 hidden, 9728 FFN, 32 Q heads — and the
  initialization additionally compresses to 1024 / 3072 / 16. Depth choice
  interacts with width and FFN compression and the objective never saw it.
- **Alternatives considered:** treating the step-0 regression as outcome 4 and
  rejecting the map — rejected, it is the substitution the preregistration
  forbade and E7 refuted; re-running the search with the compression in the loop —
  a different and much more expensive experiment, and it would be selecting a map
  after seeing a downstream metric, which §12 forbids; adjusting the map by hand to
  avoid adjacent removals — same objection, and it would not be the frozen
  selector.
- **Recorded hypothesis for a later, separately-registered experiment:** the
  contribution map removes three adjacent pairs (2–3, 15–16, 20–21), so a surviving
  layer's input can be two blocks of transformation from what it saw in the
  teacher; the positional map is off by at most one. A full-width teacher absorbs
  that, a 0.6B student may not. An adjacency-penalised or compression-aware
  objective is the obvious follow-up and is **not** authorized.
- **Revisit when:** the two-seed training completes and separates outcome 3 from
  outcome 4.

