# e6: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 3523-3535 -->
## 2026-08-14 — Tool rendering: the historical arm does not exist; STOPPED for a decision

The $0 full-subset audit ran (`scripts/autoinit/audit_tool_rendering.py`, all 20 frozen tool items, both libraries). It did not answer the question it was set, because **the question's first arm cannot be constructed**, and that is the finding.

- **transformers 4.57.1 cannot load this checkpoint's tokenizer at all** — `AttributeError: 'list' object has no attribute 'keys'` in `_set_model_specific_special_tokens`. A second 4.x incompatibility, independent of the known RoPE misreading. No 4.x rendering of anything is obtainable here.
- **No historical evaluation ran under 4.x.** `logs/e6_results.json` records `transformers 5.14.1` for every E6 arm. My earlier statement that historical tool evaluations ran under 4.x was an inference from older runs working, and it is **wrong**; it is corrected in STATE and in the migration note.
- **This battery's tool prompts have never been rendered.** `recovery_search_v1` was built 2026-08-12 and its first evaluation attempt crashed on the first tool prompt. There are no historical tool scores from it to preserve comparability with.
- **Measured, all 20 items, transformers 5.13.1:** the stored value renders **0/20** (`ValueError: Tools should either be a JSON schema…`, the same failure as the pod's 5.15.0); `json.loads` → xLAM list renders 20/20; converted to the project's OpenAI-style form renders 20/20; **the two renderable forms share 0/20 token-id hashes** (272 vs 296 tokens on the first item).
- **Root cause is the asset, not the library.** `recovery_search_v1` is the only tool asset in this repository storing `tools` as a JSON string of xLAM objects; every `data/stage2*/…/tool_calling.jsonl` stores a list of OpenAI-style entries. The builder copied the upstream column verbatim.
- **Decision: none taken.** The equivalence test that would have authorised a silent compatibility adapter cannot be satisfied by any option, because there is nothing to be equivalent *to*. What remains is a choice about what the model is shown in every tool prompt, which moves the `tool` capability that `recovery_search_scoring@v2` exists to measure. Options A (parse only — literal to the asset, diverges from the training distribution), B (parse and convert — matches training and every other asset, adds a documented transformation and a `required` judgement), C (rebuild the asset — changes `content_sha256 a1b22778…`, needs the preregistration, setup gate and scoring contract re-emitted). Recorded in [`autoinit_tool_rendering_migration.md`](../../../../shared/analyses/autoinit_tool_rendering_migration.md) and left to the maintainer.
- **Ruled out:** pinning the evaluator to 4.x (cannot load the tokenizer, misreads RoPE 500×, and `transformers_version` is material generation identity) and editing the frozen asset in place to satisfy an API.
- **The Stage-2 controls are untouched by any of this** and must not be retrained. Whichever option is chosen changes `uncapped_eval.py` and therefore `generation_source_digest`, so the generation protocol is re-attested at Stage 0 before Stage 3 — a Stage-0/3 re-attestation, not a Stage-2 invalidation.

<!-- logs/budget/decisions.md lines 5130-5157 -->
## 2026-08-08 — The same-session rule is about devices, not sessions

- **Context:** the 2026-07-27 comparability rule ("every checkpoint in a
  comparison is scored in the same session on the same GPU") was measured from
  **CPU dev box vs L40S** differences, which moved aggregates by 1–5 points. It
  has since been applied as though session identity itself were the risk, and it
  is what drove E6 to regenerate its 1.60M rung rather than reuse a perfectly
  good measurement.
- **Decision:** restate the rule in terms of what was actually measured. Compare
  only across a **fixed device, image, engine version and harness commit**;
  session identity is not itself a requirement. Reuse of retained generations is
  legitimate when those four agree and the raw generations are complete.
- **Evidence:** `e1_r1600k_{sa,sb}_pca` was evaluated in the E4 session and again
  in E6, on a different physical host two days later, and reproduced **token for
  token** — 150/150 identical token-id sequences and identical decoded text on
  both seeds, identical sha256 over each free-mode stream. Every rate agreed to
  the digit.
- **Consequence:** E6's cross-session comparisons carry no session penalty, and
  future experiments may re-score retained artifacts instead of paying to
  regenerate a control — which for E6 would have saved ~18 minutes of GPU and,
  more importantly, would have been the right call rather than a lucky one.
- **Boundary:** this is a statement about **greedy** decoding on **one GPU model**
  with a pinned image. It says nothing about sampling, about a different card, or
  about a different vLLM version — bf16 decoding is still not batch-invariant,
  and the CPU-vs-GPU finding stands unchanged.
- **Revisit when:** the engine version, image or GPU model changes, or a sampled
  (non-greedy) protocol is introduced.

<!-- logs/budget/decisions.md lines 5199-5227 -->
## 2026-08-09 — Two budget stop-layers were inert simultaneously

- **Context:** E6b overran its $7.12 authorization, finishing at $7.68. The
  proximate cause was a 14% step-time miss (4.15 s measured against 3.625 s
  priced from a comparable run). The structural cause is worse and is what this
  record exists for.
- **Findings, both empirical:**
  * **RunPod's `--terminate-after` did not fire.** The absolute deadline was set
    at creation for 00:28:47; the pod was still `RUNNING` at 00:34 and was
    deleted only by the launcher at 00:56. This flag has been documented as the
    last-resort budget layer since E4 and **has never once been observed to
    fire** — every prior session was torn down by its launcher first. It was
    trusted, never tested.
  * **The launcher's driver-start ssh did not detach.** The same
    `setsid nohup … < /dev/null & disown` form returned in ~74 s in E6 and here
    blocked for the entire 434-minute run, so the launcher never reached its
    polling loop and could not tear down on completion. The invocation is
    byte-identical to E6's, so the difference lies in what the driver runs.
- **Decision:** stop treating `--terminate-after` as a guarantee. Until it is
  demonstrated to fire, the budget model has **one** working automatic layer —
  the launcher's own teardown — plus a dev-box watchdog. Any future session must
  **poll the pod, not the orchestrator log**: a blocked launcher emits no lines,
  and silence then looks identical to an idle experiment. That gap is what turned
  a 14% cost miss into an unattended overrun.
- **Not adopted:** lowering the deadline to compensate. A deadline that does not
  fire is not made safer by being earlier.
- **Revisit when:** `--terminate-after` is observed to actually terminate a pod,
  or the launcher's detachment is diagnosed. Until then, assume neither.

