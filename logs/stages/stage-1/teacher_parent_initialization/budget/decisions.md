# teacher_parent_initialization: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 16766-16798 -->
## 2026-11-17 (UTC) — TPI1 (teacher-parent initialization) prepared at $0; its grant is the maintainer's

- Context: the maintainer's brief of 2026-11-17 opens the new round's first experiment. At the fixed 596M structure,
  the fixed operators and calibration profiles and the fixed Stage-3 recipe, it compares A_teacher_parent (every
  selection on the original teacher; the residual PCA re-aggregated from the teacher's per-point statistics at the kept
  layers) with B_packed_top1 (the packed Top-1, whose two A-MIX-6cat-sr seeds are trained and evaluated). Stage 1 owns
  it; the training's execution stage stays `stage3_recovery`. No merge into `main`.
- Decision (prepared, nothing paid): the design `configs/stages/stage-1/teacher_parent_initialization/design.json`.
  - A's FFN(base), DEPTH(base) and ATTENTION(rh) selections are the packed search's teacher-level states. They are
    read into `selection.json`, and the DEPTH record is checked round by round: greedy accumulation, every remaining
    layer scored against the unbypassed teacher, the lowest chosen.
  - The teacher's per-point residual statistics were never stored. The pod replays the root RESIDUAL_WIDTH(rh) state,
    gated bit for bit on its journal digest, with the statistics retained; A's P comes from points sorted({0, *K}) +
    [36], weighted 9 / 1 / 8.
  - A is built from one frozen mapping. The two training units are derived from A-MIX's plan, changing only the
    declared fields. Evaluation uses B's protocol exactly (context resolved to 8,192, as B's was), resumable by sample.
  - The analysis is registered: thinking-mode static fluid A - B pooled over both seeds, group sign-flip, fixed
    sequence to the non-thinking mode.
  - B's sealed evidence is audited complete and bound; its rescore reproduces A-MIX's 10.26%.
- Budget: proposal `logs/stages/stage-1/teacher_parent_initialization/plans/proposal.json`. Sessions $31.50 plus a
  $1.00 reserve, $32.50 in all, inside the $32.67 the $1,000 project cap leaves. Per-session caps: init $2.00, training
  $28.00. Expected ~$25.20, from A-MIX's measured 20.9 h on the same card and recipe. No closed study's allowance
  carries over, and a top-up is not a grant. Live 2026-11-17: balance $62.54 (the maintainer topped up), $967.33
  committed, 0 pods, 0 volumes.
- Alternatives considered: one session (init and training together). Rejected, because the lineage gate needs the
  initialization's provenance record committed before training (`training_plan.admit`). A network volume: none, by
  the maintainer's 2026-11-14 rule; save points and finals go to the relay instead (probed: 37 GiB accepted).
- Risks:
  - A training session that runs to its cap leaves no room for another attempt within the ceiling.
  - The dev box has 5.5 GB free, and the terminal local retention needs ~7 GB. There are no dead weights under 2.5;
    the options need a maintainer decision.
- Revisit when: the maintainer grants, changes or declines the proposal.

<!-- logs/budget/decisions.md lines 16799-16819 -->
## 2026-11-17 (UTC) — TPI1 granted on the proposal's terms; the two permanent controls' dev-box copies retired

- Context: the maintainer answered the two questions put with the prepared round.
- Decision 1 (grant): "Approve draft (Recommended)". The grant `logs/budget/approvals/stage1_teacher_parent_init_grant.json`
  was written from the proposal at `fed04669` (study identity `5fd99503...`):
  - sessions $31.50 cumulative, plus a $1.00 teardown reserve outside it, $32.50 in all;
  - per-session caps of init $2.00 and training $28.00;
  - one L40S at <= $1.11/h, no network volume;
  - inside the current $1,000 project cap, which is not raised;
  - nothing carried over from a closed study.
- Decision 2 (local room): "Retire the two controls (Recommended)". The dev-box copies of
  `preflight_ctl_r0860k_{sa,sb}/step_001023/model/model.safetensors` (2 x 2,384,234,968 B) were deleted under
  `verified_stale_cache`:
  - each was first hashed against its relay copy (`permanent_controls/preflight_ctl_r0860k_{sa,sb}/model/model.safetensors`,
    LFS sha256 `573847a7...` / `4c6adcf8...`, equal);
  - the relay copies stay canonical; the configs and tokenizer files stay on the dev box;
  - tombstones `devbox_20261117_preflight_ctl_r0860k_{sa,sb}_local`.
  `/` went from 5.5 GB free to 12 GB free. A local consumer of those paths (a closed Stage-3 launcher) now fetches from
  the relay.
- Revisit when: TPI1 reaches a terminal state.

<!-- logs/budget/decisions.md lines 16820-16841 -->
## 2026-11-17 (UTC) — TPI1 training session lost to the provider at step 2540; resumed under a fresh run identity

- Context: `tpi_train_20261117_145939` (pod `d46wi0dt91xmzj`, $1.09/h) trained `A_teacher_parent-s20260726` normally
  to step 2540 of 9701. From 17:35Z the pod stopped answering for ~15 min. When it answered again, every process of
  the job was gone, with no traceback and no `RUN_FAILED` line from the command wrapper. The launcher ended
  `DRIVER_UNKNOWN`, deleted the pod, and the provider confirms it is gone: 166.3 min, $3.0779 all-in.
  The diagnosis is in `logs/stages/stage-1/teacher_parent_initialization/runs/tpi_train_20261117_145939/evidence/failure.json`.
- Decision: classified as a provider-side loss of the running container, not a workload failure. The failure
  signature is `None` (transient). A replacement session, `tpi_train_20261117_180111`, resumes the verified
  `step_002208` save point from the relay (weights, AdamW state, step, consumed sequences, RNG), per the design's
  recovery contract. Steps 2209-2540 are a discarded branch and are never pooled.
  - Repair (not the cause): `restore_savepoint` now seeds the trainer's log, so one unit has one log across resumes.
  - Money: $3.4996 spent of the $31.50 ceiling, $28.0004 left. The replacement's cap is $28.00, the training kind's
    cap, expected ~$21.5 for ~19.3 h of remaining work. A deadline of about 1,500 min leaves ~29% margin. The project
    cap and the $1.00 reserve still fit ($50.16 project remaining, $59.88 balance).
- Alternatives considered: a tighter cap to keep a remainder for one more attempt. Rejected: the cap is billed only
  if the run uses it. A remainder under the $1.50 minimum useful attempt would fund nothing, while the full cap keeps
  the deadline margin the evaluations of an untested model may need.
- Risks: a second loss after ~6 h would leave roughly $6-7, which is not enough for the remaining work. The study
  would then end BUDGET_EXHAUSTED, with every secured unit kept.
- Revisit when: the replacement session ends.

<!-- logs/budget/decisions.md lines 16842-16877 -->
## 2026-11-18 (UTC) — TPI1 COMPLETE and closed: the primary comparison does not distinguish the arms

- Context: the replacement session `tpi_train_20261117_180111` (pod `tdxvznkx54lc4q`, $1.09/h) ran from 2026-11-17
  18:03Z to 2026-11-18 11:44Z: 1,060.7 min, $19.6325 all-in, ALL_DONE, the pod deleted, the provider confirms it gone.
  - Seed 20260726 resumed the verified `step_002208` save point and trained to step 9701.
  - Seed 20260801 trained from step 0 to step 9701 (33,054 s).
  - Both seeds were evaluated on all of eval-set-1 in both modes, under B's protocol, every unit complete.
  - The registered analysis (`logs/stages/stage-1/teacher_parent_initialization/analyses/teacher_parent.json`,
    status `formal`): thinking-mode static fluid formal core, both seeds pooled, A 11.67% vs B 10.26%, +1.40 pp,
    p = 0.195, group-bootstrap interval [−0.53, +3.45] pp: **NOT_DISTINGUISHED** (not equivalence).
  - The non-thinking key secondary is not tested under the fixed sequence: +2.37 pp, descriptive.
  - Both seeds agree in sign in both modes. A starts far worse (step-0 validation CE 22.09 vs 7.32) and ends with a
    lower validation CE in both seeds (0.721 / 0.717 vs 0.749 / 0.746).
- Decision: the study reached its terminal condition COMPLETE (report:
  `docs/stages/stage-1/teacher_parent_initialization/REPORT.md`). Its grant carries a `closed` block (written by
  the agent on the grant's own terminal condition), so `require_open` refuses any further TPI1 session.
  - Money: $23.1321 spent of the $31.50 ceiling, over 4 runs: $0.4217 + $0 + $3.0779 + $19.6325.
  - The unspent $8.3679 and the $1.00 reserve lapse.
  - Provider balance: $62.5384 before the first create, $40.2437 after the last teardown. 0 pods, 0 volumes.
- Storage, as the brief asks ("keep the needed checkpoints locally and retire remote duplicate weights"):
  - `launch.py retain` put both finals on the dev box (`~/aad-artifacts/stage1_teacher_parent_init/`), each re-hashed
    against the relay record the pod verified. The init, mapping and statistics were already there.
  - The relay copies of the three weight files (the init `9120eb2e…` and the finals `1a02ba42…` and `19396052…`, 5.55
    GiB) were then permanently deleted behind tombstones `relay_20261118_tpi1_*` (`retire_artifact.py`,
    `byte_identical_duplicate`).
  - The mapping, the teacher's statistics, the configs and the session's evidence archive (`f9cdf22c…`) stay on
    the relay. No save point remains.
  - `relay.get` now moves its downloaded blob instead of copying it, so a 2.2 GiB fetch needs one copy's space (the
    dev box had 8.1 GB free).
- Alternatives considered: keeping the finals on the relay as a second copy. Rejected: the brief asks for the remote
  duplicates to be retired, and the dev-box copies are verified.
- Risks: the dev box now holds the only copy of A's weights, with ~3.5 GB free on `/`, a disk shared with another
  project. The evidence a decision needs (generations, rows, reports) is also on the relay.
- Revisit when: a later round consumes A's weights, or the maintainer reviews the round (a merge into `main` is the
  maintainer's).

<!-- logs/budget/decisions.md lines 16878-16907 -->
## 2026-11-18 (UTC) — Teacher-parent initialization (TPI1's A) becomes the reasoning-inheritance research's default baseline

- Context: TPI1 closed COMPLETE / NOT_DISTINGUISHED. At the same 596M structure and recovery recipe, A against B:
  thinking-mode static fluid +1.40 pp (95% interval [−0.53, +3.45], p 0.195), non-thinking +2.37 pp
  ([+0.61, +4.23], descriptive under the fixed sequence). Both seeds agree in sign.
- Decision (maintainer): from now on A (`A_teacher_parent`) is the default baseline; B (`B_packed_top1`) is kept as a
  historical reference.
  - A new round reuses A's *method*: every selection on the original teacher with A's operator, profile and selection
    rule, and every width transform from the teacher's statistics.
  - A's 596M weights are a baseline only on their own structure.
  - TPI1's verdict and the descriptive status of its non-thinking result are unchanged; the report's wording that
    implied non-inferiority now gives the differences and intervals.
  - Recorded in `docs/stages/stage-1/reasoning_inheritance/README.md` (the research index) and in the next round's
    design (`configs/stages/stage-1/single_operator_budget/design.json :: baseline`).
- Same session ($0): TPI1's driver repairs.
  - `restore_final` now reads the trainer's completion record under either name, and requires the unit's config
    hash and its finished steps.
  - Save points and finals hand off on the relay before anything is deleted.
  - The protocol check records missing fields as missing.
  - Item-level re-check of all four seed × mode cells: no disagreement. The decision reproduces unchanged.
  - Regressions: `scripts/stages/stage-1/teacher_parent_initialization/tests/`.
- Alternatives considered: keeping B as the baseline (its search path is the one the packed search optimized), or
  naming no baseline until a difference is distinguished. The maintainer chose A on the measured direction.
- Expected upside: one initialization method that does not depend on a search path, so later rounds at other
  structures build their own initialization the same way.
- Risks: the primary difference is not distinguished, so the choice rests on direction, not on a finding. The
  interval still allows A to be about 0.5 pp worse.
- Revisit when: a round distinguishes A's method from another at the same structure and recipe, or a new structure
  shows the method fails to build.

