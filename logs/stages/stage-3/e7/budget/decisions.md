# e7: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 5393-5455 -->
## 2026-08-09 — E7 design: dual-stream KD, matched in-domain control, one preregistered lambda

- **Context:** the E1/P1 KD-heavy lineage improves held-out FineWeb NLL to ~6.2
  by the 0.46M rung and then **gives it back**, ending ~9.6 at 1.60M, while
  autonomous correctness never leaves 0.11–0.21 anywhere. E7 asks whether adding
  general-text teacher KD restores general language modelling, and whether any
  restoration transfers to correctness.
- **Decision — the design:**
  * **Base lineage frozen** at the canonical Stage 1 PCA init, the 1.60M rung
    (1,600,353 unique CE tokens, 4,801,059 cumulative — verified from the
    loader), and the E1/P1 KD-heavy objective (ce 0.25 / kd 1.0). Not P2. Every
    trained arm forks from the init, never from a trained checkpoint.
  * **Three arms**: A retained baseline (not retrained), B FineWeb-Edu raw-text
    teacher KD, C matched extra-KD control. Two seeds for each *new* arm.
  * **The extra text is a second stream with its own cursor**, consumed inside
    the same optimizer steps — never merged into the rollout pack, which would
    move every block boundary and every example's position against the LR
    schedule and destroy comparability with the retained baseline.
  * **Independent normalizers.** Each term is a mean over its own positions;
    there is no pooled mean whose weights would depend on padding or packing
    efficiency. The rollout pack is 72% padding at this rung, so this is not a
    theoretical concern.
  * **The extra stream is present on every optimizer step**, not a subset: a
    cadence of *k* makes one step in *k* structurally different and interacts
    with the LR schedule. The budget is set by sequence length instead.
- **Decision — the matched control, exactly.** Arm C draws from the **content
  tokens of canonical-pack blocks [1174, 1853)** — after the trained rung, before
  the validation tail — re-packed densely under the same boundary policy. Both
  streams are 1761 x 1024 dense blocks, so extra KD positions (1,801,503),
  forward tokens, CE positions (0), microbatch schedule and optimizer-step count
  are **identical by construction**. Compute matching is exact; there is no
  mismatch to report.
  * **Rejected as the control: E1/P1-2.96M.** It changes unique rollout data, CE
    exposure, blocks and the training trajectory — a different experiment.
  * **Recorded caveat:** C is in-domain, and E6 showed more in-domain data
    improves stability. C is therefore a *strong* control: if it matches B, the
    honest reading is "extra KD positions did it", not "FineWeb did nothing".
- **Decision — one preregistered `lambda_extra` = 0.25, and no sweep.** It gives
  general text the weight the recipe already gives its secondary term against
  rollout KD's 1.0. The scale argument decides it: rollout KD falls through
  training (E6b val_kd 10.60 → 1.04) while FineWeb KD stays high, so λ near 1.0
  would make general text the dominant late gradient and change the experiment.
  A **non-training** preflight measures ‖∇(λ·KD_extra)‖/‖∇(rollout)‖ with a
  registered acceptance band of [0.05, 1.00]; outside it the run **stops and
  reports**. Tuning λ from that measurement is forbidden — it would be a sweep
  selected on its own result.
- **Decision — a larger FineWeb validation set, without retiring the old one.**
  `holdout_v1` is 40 documents (~25k tokens) against between-seed `holdout_nll`
  spreads of 0.23–1.34 nats. `e7_fineweb_val` is 512 x 1024 = 524,288 tokens,
  20x larger and disjoint. `holdout_v1` is preserved and still measured so the
  historical series stays continuous; the two are reported as separate columns
  and never merged.
- **Decision — general-text metrics are diagnostics.** NLL, teacher→student KL,
  top-1, rank and confidence describe what happened to the distribution over
  prose. Promotion remains the frozen autonomous rollout evaluation
  (see the promotion-rule record of the same date).
- **Risks:** two seeds per arm; a null result on behaviour is the *predicted*
  outcome and the design is built so that it is publishable rather than a failed
  run; the in-domain control may mask a real FineWeb content effect, which is
  recorded in advance rather than discovered afterwards.
- **Revisit when:** the preflight gradient share lands outside its band, or the
  canary shows the live control plane behaves differently from the simulator.

<!-- logs/budget/decisions.md lines 5456-5477 -->
## 2026-08-09 — capability-v2 has one cross-subset duplicate (incidental finding)

- **Context:** the E7 disjointness checker was pointed at every reserved artifact,
  including the seven `capability-v2` battery files, to prove the FineWeb streams
  touch none of them.
- **Finding:** the streams are disjoint from everything. But the check also
  reports one overlap **between two reserved artifacts**: `rag.jsonl` and
  `answerability_paired.jsonl` share the SQuAD item
  `squad-val-57299021af94a219006aa50c` with byte-identical prompt text. The ids
  differ only by a `pair-0118-safe:` prefix, which is presumably why the
  battery's own leakage machinery — scoped to train/eval split leakage — did not
  see it. Exactly 1 of 846 prompts; zero within-file duplicates.
- **Decision:** record it, do not rebuild the frozen battery. The magnitude is
  negligible (1/100 rag, 1/120 answerability) and rebuilding a frozen evaluation
  asset to fix one item would break comparability with every result scored on it.
  **`rag` and `answerability_paired` are not fully independent subsets**, and any
  per-subset comparison between those two must say so.
- **Decision:** the checker treats reserved-vs-reserved overlaps as informational
  and fails only on overlaps involving an E7 stream. Blocking E7 on a pre-existing
  property of someone else's artifact would be failing closed on the wrong thing.
- **Revisit when:** the battery is next rebuilt for another reason.

<!-- logs/budget/decisions.md lines 5478-5512 -->
## 2026-08-09 — The canary failed; E7 stays unlaunched, and that is the system working

- **Context:** the live control-plane canary was authorized at a $0.82 backstop
  to verify ten behaviours before E7 became their first real test. It ran for
  11.12 minutes and cost $0.045.
- **Result: FAILED, 9 of 10.** The failure was `archive_contents_verified` — the
  pod-side manifest hashed a training log at 2,166 bytes and `tar` archived
  2,230, because the job was still appending.
- **Decision: E7 is not launched**, per the authorization's own terms. No B or C
  arm was started.
- **Decision on the fix — do not relax the size check.** The obvious remedy is to
  tolerate a difference between manifest and archive. That would re-open exactly
  the hole E6b fell through, where every downstream check passed on an incomplete
  bundle. Instead the manifest is made to describe *what was archived*: read each
  file once, cap at the size observed on open, hash the bytes actually written,
  rewrite the entry. Growth is recorded; shrinkage is a hard error.
- **Three defects found, and where.** The RunPod 403-on-`Python-urllib` was found
  during price quoting, before any pod existed — free, and it would have made
  every watchdog verification poll fail on a live pod. The manifest/archive race
  was found live. The missing `--runpodctl` flag was a defect in the canary
  driver itself, found live.
- **Recorded honestly:** the flag bug was fixed and the test watchdog relaunched
  by hand against the same live pod, so criteria 5–8 rest on real provider
  evidence but **not on an unaided driver run**. A clean end-to-end pass has not
  been demonstrated and is not claimed.
- **`podTerminate` now has one live observation** and is no longer purely
  theoretical. It stays flagged `verified_transport: false` in the journal
  schema: that flag means "no CLI-level track record in this project", and one
  observation does not retire it — the same discipline that kept
  `--terminate-after` from being trusted for four experiments.
- **Not decided here:** whether to re-run the canary (~$0.05) for a clean pass,
  or accept criteria 1–8 plus the regression tests. That is the maintainer's
  call and is deliberately not pre-empted.
- **Revisit when:** the maintainer rules on the re-run, or E7 is authorized.

<!-- logs/budget/decisions.md lines 5546-5565 -->
## 2026-08-09 — The canary chain is verified; E7's remaining blocker is money

- **Context:** run 1 failed 9/10 and needed a hand-launched watchdog. Run 2 was
  authorized to prove the complete path unaided at a $0.12 backstop.
- **Result: PASSED 12/12 from one launch command**, $0.033, pod
  `3hvb5d4it6h6pb` gone and confirmed gone. Both artifact lifecycles exercised
  live on the same file in one session.
- **Decision:** the live provider/control-plane path is considered verified for
  E7's purposes. The remaining E7 blockers are authorization and the cumulative
  cap, not infrastructure.
- **Decision — do not chase duration live.** Long-session watchdog and liveness
  behaviour stays covered by deterministic local simulation against a fake
  clock: it is free, strictly more controllable, and a multi-hour live test
  would only approximate E6b rather than reproduce it.
- **`podTerminate` has two live observations now.** It stays flagged
  `verified_transport: false` in the journal schema — the flag means "no
  CLI-level track record in this project", and the discipline that kept
  `--terminate-after` from being trusted for four experiments applies here too.
- **Revisit when:** E7 is authorized, or a provider behaviour changes.

<!-- logs/budget/decisions.md lines 5566-5609 -->
## 2026-08-09 — E7: general language modelling is separable from the correctness ceiling

- **Context:** the E1/P1 lineage improves held-out FineWeb NLL to ~6.2 by the
  0.46M rung and then gives it back, ending ~9.5 at 1.60M, while autonomous
  correctness never leaves 0.11–0.21. E7 asked whether the two are connected.
- **Result — question 1, general-language restoration: YES, decisively.**
  B recovers **−5.22 nats** against the retained baseline, both seeds, on a
  metric whose between-seed spread in this lineage has been 0.23–1.34. Top-1 on
  general text rises 9×, teacher KL falls 7.34 → 1.94.
- **Result — questions 2 and 3, autonomous stability and correctness: NO.**
  Every paired comparison is inside its registered floor. B vs A on usable
  rollout is **+0.0000**. GSM8K correctness is 0.0000 on five of six arms.
- **Decision — the recorded conclusion:** *FineWeb teacher KD restores general
  language modelling and does not solve reasoning.* This is preregistered
  outcome 2, fixed before the run. It must not be reported as a FineWeb success
  on the strength of section 1 of the report.
- **Decision — do not claim B vs C on correctness.** It is +0.0400 pooled and
  seed-consistent (+0.06 / +0.02), which is the only comparison in E7 that
  points anywhere — and it is **inside the 0.0600 floor**, so by the registered
  rule it is a tie. Recorded, not claimed. One seed's CI touches zero.
- **The mechanism finding, which was not anticipated:** arm C — in-domain
  rollout text, KD-only, matched budget — recovers **−4.71 nats**, 90% of B's
  gain. FineWeb's content adds only the remaining −0.51. **What restores general
  language modelling is extra KD signal on unseen text, largely regardless of
  which text.** Arm C was included to separate content from compute, and it
  turned out to carry the finding rather than merely bound it.
- **What this closes:** the hypothesis that the rollout recipe's destruction of
  general language modelling *causes* the correctness ceiling. It does not. A
  −5.22 nat swing moved the promotion criterion by zero.
- **What this strengthens:** the promotion rule, past the point of argument. E6b
  showed two objectives moving val CE identically while only one moved
  behaviour; E7 shows a diagnostic moving five nats while behaviour moves none.
- **Behavioural anchor unchanged: E1/P1 KD-heavy 2.96M.** No E7 arm displaces
  it, and none was expected to — E7 trained at 1.60M by design.
- **Alternatives considered:** reading B's diagnostic win as a partial success —
  rejected, it is exactly the substitution the preregistration forbade;
  attributing the restoration to FineWeb — rejected by arm C, which is why the
  full design was worth its cost.
- **Not decided here:** whether to try a 2.96M + FineWeb confirmation, a
  contribution-guided initialization experiment, or anything else. Returned for
  a separate decision.
- **Revisit when:** an intervention is proposed that targets the correctness
  bottleneck directly rather than through a diagnostic.

