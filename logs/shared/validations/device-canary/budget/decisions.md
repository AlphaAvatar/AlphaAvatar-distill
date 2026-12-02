# device-canary: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 7041-7119 -->
## 2026-08-17 — Bounded device-placement audit of the Stage-1 GPU search path

- **Context:** three paid sessions lost to one class of defect. Fixing the site
  the last pod reached only revealed the next, so the rule is written down and
  the sites are made to follow it rather than patched one pod at a time.
- **The contract** — `src/aadistill/autoinit/device.py`,
  `autoinit.stage1_device_contract@v1`, four categories with deliberately
  different answers:

  1. **Model execution device** — read from the weights (`model_device`), never
     assumed from a config field. `SearchConfig.device` is an intent, not
     evidence about any object: a parent on CUDA routinely coexists with a
     freshly built child on the host.
  2. **Persistent statistics cache — HOST, always.** Accumulated on the model's
     device, transferred to the host **once**, and moved back per invocation by
     the consumer.
  3. **Ephemeral tensors, indices, projections** — created on, or explicitly
     moved to, the device of the parameters they meet.
  4. **Serialization/artifact boundary** — save from wherever the model is;
     reload placed explicitly and validated **on the produced model's device**;
     only then moved to the search device to be measured.

- **Why category 2 is not "allocate the accumulators on CUDA".** That would have
  been the one-line fix. The numbers refuse it: one cache entry is **1.81 GiB**
  at a 4B parent (`res_sqsum` at `(L+1, H, H)` float64 = 1.8066 of it) and
  `StatsCache.max_entries` is 1, so pinning it holds 1.81 GiB of VRAM for the
  whole expansion of a parent to save two operators one transfer. Host
  accumulation is the other wrong answer: `x.T @ x` is `(H, H)` float64 per
  collection point, ~1.85 GiB per calibration item across PCIe, ~124 GiB over
  the mixture. Accumulate on the model, transfer once, move a working copy back
  for one invocation.

- **What the audit found**, beyond the two already known:

  | site | defect |
  | --- | --- |
  | `width.global_pca_v0` | `proj` from the host cache multiplied against CUDA weights |
  | `ffn.activation_importance_v0` | `importance` and its `topk` index from the host cache, slicing CUDA weights |
  | `composite.stage1_sandwich_v0` | `init_student` math against CUDA weights with host statistics |
  | `attention.weight_proxy_v0` | `head_rows()` host index slicing CUDA weights — tolerated by advanced indexing, refused by `index_select` |
  | `init/collect.py` | every accumulator unplaced; `bincount` forced to `.cpu()` |

  `sandwich.py` needed **no** change: it writes exclusively through
  `param.copy_()`, which crosses devices, and all its math is against the
  parent. `depth.*` is internally host-side and coherent. `ChildBuilder` still
  produces an unplaced child — that is category 1, not a defect.

- **The regressions supply the second device the box does not have.**
  `tests/support/device_split.py` labels a statistics tensor as cache-resident
  and raises when it meets a model-side tensor untransferred. Each cache
  consumer runs its real `execute()` against it; removing any of the three
  `stats_to` calls fails.
- **The instrument was wrong first, and is only trustworthy because that was
  found.** It treated `.to(torch.float64)` as a device transfer, so the label
  was stripped by the first dtype cast inside a projection helper and the
  instrument passed the defect it was built to catch. `.to()` now counts as a
  transfer only when it names a device.
- **Two collector assertions were vacuous and were replaced.** `assert
  accumulator.device == model.device` passes with the attempt-7 bug reinstated
  when there is one device. Allocation is now checked against a **meta**-device
  model, and the host transfer through a named seam whose omission is
  detectable.
- **Prepared, not launched:** `scripts/pod/autoinit_device_canary.py`. One real
  invocation of each of the six frozen implementations plus the production
  materialize/reload/validate/measure lifecycle, on the 0.6B canonical student
  with four truncated calibration items. No beam search, no recovery training,
  no battery, no ranking, no selection; `scientific_use: false` in the record;
  it refuses to run on CPU. **It has no launcher** — running it needs a session
  wrapper or a supervised manual session, and neither is built.
- **Canary price, separate:** compute is ~1 s by the project's own cost model,
  so the price is entirely session overhead — **$0.6270 expected / $0.6897 soft
  / $1.0197 hard** (38.0 / 41.8 / 61.8 min).
- **Cap arithmetic.** $23.0710 remains. The canary's $1.0197 plus one Attempt-8
  hard bound of $23.0484 is $24.0681, so a cumulative cap of **$217.9971** is
  the minimum — **$0.9971 above the current $217.00**. Nothing is requested and
  nothing is authorized: **no paid canary and no Attempt 8.**
- **Not changed:** search, objectives, seeds, thresholds, recovery, pricing, the
  science and session plans. Stage 2–5 rehearsal was not expanded.

<!-- logs/budget/decisions.md lines 7120-7156 -->
## 2026-08-17 — Device canary: the canary never ran; my wrapper did not ($0.0603)

- **Result:** `LAUNCHER ERROR: AttributeError: 'Namespace' object has no
  attribute 'teacher_revision'`. Pod `qhrir27ixfu8kt` deleted 11 s later,
  provider confirms gone, 3.7 min, **$0.0603** of the $1.0197 grant.
- **This is not a canary result.** The session died in the one-use wrapper I
  wrote, between "ssh reachable" and "running setup", before the canary script
  was ever invoked. Nothing was learned about device placement on CUDA, and
  nothing about the audit is confirmed or refuted.
- **Cause.** `Preflight.run_setup` passes `--teacher-revision` through to the
  setup script from `self.a.teacher_revision`. The Phase-A launcher defines that
  argument; my wrapper's argparse did not. Reusing a base class means inheriting
  its **argument contract**, and I inherited the methods without it.
- **Why the $0 gate check missed it.** I executed `make_plan`,
  `relay_precheck`, `driver_command`, `event_streams`, `fetch_products` and the
  artifact spec before spending — and every one passed. `run_setup` was not
  among them, because it needs a live host. The check covered what could be
  checked and the gap was exactly the part that could not be, which is the same
  shape as every other failure in this project: a boundary the $0 path cannot
  cross.
- **The full gap, enumerated rather than discovered one pod at a time.** The
  base reads 21 attributes off `self.a`. Three were undefined:
  `--teacher-revision`, `--ckpt-store`, `--ckpt-fetch-limit-min`. All three are
  defined by the Phase-A launcher; none is conceptually needed by a canary that
  downloads no teacher and fetches no checkpoint, which is precisely why they
  were not written. **A future retry needs one edit, not three discoveries.**
- **Not fixed, not retried.** The grant covered one launcher invocation and
  explicitly did not authorize a retry. The three missing arguments are recorded
  above; adding them is a two-line change that I have **not** made, because
  making it would only be useful under a new authorization and would otherwise
  read as preparation for one.
- **Status: STOPPED.** Cumulative spend **$193.9893**; **$25.0107** remains
  under the $219.00 cap. Attempt 8 remains conditional on a canary that has not
  yet run, so it is **not** authorized. No Attempt 9.
- **What a retry would cost:** the same $1.0197 hard bound. The $0.0603 already
  spent is sunk and does not reduce it.

<!-- logs/budget/decisions.md lines 7157-7194 -->
## 2026-08-17 — Canary retry: the wrapper again, at a different shared contract ($0.0637)

- **Result:** `cp: cannot stat '/workspace/assets/state_eval_v1'` → `SETUP_RC=1`
  → `ABORT after draw 1: setup_failed`. Pod `ibj7s7fxuj9ttl` deleted 11 s later,
  provider confirms gone, 3.9 min, **$0.0637** of the $1.0197 grant.
- **Again not a canary result.** The canary script was never invoked. Nothing is
  known about device placement on real CUDA.
- **The argument-contract fix worked.** Setup was reached and ran: apt, the repo
  bundle at the right commit, the relay staging of all four inputs including the
  calibration mixture. It got 90 seconds further than attempt 1 and died at the
  next line that assumes something the canary did not supply.
- **Cause.** `autoinit_preflight_setup.sh` unconditionally copies two frozen
  search assets out of `$WS/assets`, which the launcher scp's from
  `LOCAL_ASSETS`. I set `LOCAL_ASSETS = ()` because the canary needs neither
  `state_eval_v1` nor `recovery_search_v2` — it builds its own two-item suite —
  and the shared setup does not care what the session needs.
- **This is the same structural mistake twice, and I made it twice.** Attempt 1:
  the base reads arguments the subclass never mentions. Attempt 2: the shared
  setup reads assets the subclass declared it did not want. Both times I reasoned
  from *what the canary needs* when the operative question was *what the
  inherited machinery requires*. Reusing proven machinery means satisfying its
  contract in full, and the contract is not visible from the subclass. The $0
  check I built after attempt 1 closed exactly one of the two surfaces, because
  I generalized from the symptom rather than from the cause.
- **The remaining contract, enumerated rather than discovered.**
  `autoinit_preflight_setup.sh` requires, beyond the arguments:
  `$WS/assets/state_eval_v1` and `$WS/assets/recovery_search_v2`, both copied
  unconditionally at line 109-110 and then content-verified. A canary would
  satisfy it by declaring `LOCAL_ASSETS` exactly as the other sessions do —
  the assets are 1.6 MB and are staged in ~1 s — rather than by editing the
  shared script, which is in the Phase-A harness digest and must not move.
- **Not fixed and not retried.** The grant was retry 1 of 1 and is consumed:
  "If the canary fails at any boundary, tear down and stop; no second canary
  retry is authorized." No change has been made.
- **Status: STOPPED.** Cumulative spend **$194.0530**; **$24.9470** remains under
  the $219.00 cap. The canary has still never run, so Attempt 8 remains
  unauthorized. No Attempt 9.

<!-- logs/budget/decisions.md lines 8182-8246 -->
## 2026-08-20 — The setup contract closed, and a process rule recorded

- **Context:** the bounded measurement launched and died at the frozen-asset gate
  for $0.07, having run no measurement. The session declared `LOCAL_ASSETS = ()`
  because it reads only the calibration and the teacher, both from the relay.
  True, and beside the point: `autoinit_preflight_setup.sh` runs
  `verify_frozen_assets.py` **unconditionally**, and that verifier checks both
  frozen roots whatever the session is doing.
- **It is the device-canary retry, sixteen days later.** $0.0637 then, $0.0700
  now, and the same sentence in both launchers: a declaration of what the session
  *needs* where the setup asks what it *requires*. The 2026-08-18 fix stopped the
  setup **copying** undeclared assets — correct, and it held here — but nothing
  could tell a session which assets it must **declare**.
- **The old diagnosis was wrong, and this is the cost of that.**
  `test_the_canary_declares_no_local_assets_and_that_is_now_honoured` recorded
  the retry as *"a correct declaration the setup script ignored"*. The
  declaration was not correct, it was **incomplete**; copying the assets unasked
  was a crude way of satisfying a real requirement, and removing the copy traded a
  `cp` failure for a verifier failure. That test has been rewritten to check the
  **mechanism** — a manifest declaring nothing produces an empty `SESSION_ASSETS`
  — on a manifest built for the purpose, so no real session's declaration has to
  be wrong for the mechanism to be demonstrated.
- **The contract, derived rather than transcribed.**
  `tests/integration/test_session_setup_contract.py` asserts, for every session:
  `verifier_required_local_roots ⊆ session_installed_local_roots`, comparing
  `install_to/dest_name` against the verifier's `root`. Two properties are
  load-bearing:
  - **declarations, not the filesystem.** Both roots exist on the dev box, so a
    presence check passes here and says nothing about a pod — the exact blindness
    that let both failures through;
  - **derived from `verify_frozen_assets.FROZEN`.** Transcribing today's two
    filenames would close today's instance and leave the class open. A mutation
    adding a third frozen root to the verifier, and to no session, fails.
- **Both offending sessions corrected**: the measurement, and the device canary,
  whose declaration was **still wrong today** and would have failed this same
  gate. Correcting a terminated session's specification is not reviving it; it is
  refusing to leave a specification that misdescribes the run it would perform —
  the same reasoning already applied to its `relay_inputs`.
- **Mutation-verified, five mutations:** dropping `state_eval_v1`, dropping
  `recovery_search_v2`, a new required root in the verifier that no session
  declares, the canary reverting to `()`, and the test transcribing the roots
  instead of deriving them. Each fails.
- **Process, recorded because the maintainer asked for it.** The launch of
  2026-08-19 **did** have a GO: the message immediately preceding it opened
  *"Measurement design accepted. GO for exactly one bounded L40S causal-depth
  runtime/backend measurement under a hard ceiling of $1.6294."* So it was not
  made in the absence of permission, and the record should say so.
  What was **not** reviewed is the machinery built to execute it. That message
  said *"Run exactly the corrected measurement job"*; there was no measurement
  session, so one was built — `measurement.py`, an issuer, a `SessionSpec`, an
  artifact spec, twelve tests — and then granted and launched in the same session.
  Newly written paid-path infrastructure went to a pod without review, and it is
  exactly where the failure occurred.
  **Rule adopted: "my intended next decision is GO" is not executable permission,
  and an explicit GO covers the workload named — not new paid-path infrastructure
  written to carry it, which is its own review.**
- **The measurement grant and authorization are CONSUMED.** One launch, spent,
  not reusable. A replacement needs a new grant and a new artifact.
- **Verified:** full suite **1944 passed, 11 skipped, 0 errors** (17:02); pod
  simulator **1904 passed, 22 skipped**, artifact tree restored **exactly** (1633
  entries); frozen-asset verifier passed, and it was **not** weakened or
  rescoped. The measurement workload, sampling, GPU placement, E8a comparison,
  cache policy, pricing and the Phase-A science are untouched.
- **Revisit when:** a replacement measurement is granted.

