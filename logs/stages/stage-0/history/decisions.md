# Stage 0: stage-level decision records

Entries no single experiment of the stage owns.

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 4440-4448 -->
## 2026-07-13 — Warm-up v1: small public-corpus download approved

- **Context:** Warm-up v0 (47 handcrafted samples, 4,068 tokens) supports only ~191 of 2560 covariance directions — statistically thin for PCA-based Stage 1 init. User approved a small public download.
- **Decision:** Build `warmup_v1` (~1M tokens): fineweb-edu sample stream (ODC-By 1.0, general/edu text), databricks-dolly-15k slice (CC-BY-SA 3.0, instruction chat), gsm8k slice (MIT, math reasoning), mbpp slice (CC-BY-4.0, code), plus all 47 handcrafted v0 samples (tool/refusal/RAG coverage). The jsonl is gitignored; the builder script and a manifest with source revisions, licenses, and hashes are committed. Adds the `datasets` library as a dependency (needed anyway for Stage 2 data work).
- **Alternatives considered:** Proceed on thin v0 stats (rank-deficient PCA); defer download and only build Stage 1 code.
- **Expected upside:** ~1M tokens ≫ 2560 dims gives well-conditioned second moments for all residual points and FFN neuron importances.
- **Risks:** fineweb-edu skews educational web prose; mixture is not the deployment distribution. Acceptable for init statistics (not for training data, which is Stage 2's job).
- **Revisit when:** Stage 1 projections look distribution-sensitive, or Stage 2 defines the official data mixture.

<!-- logs/budget/decisions.md lines 4458-4466 -->
## 2026-07-12 — Stage 0 caches streaming sufficient statistics, not raw activations

- **Context:** Stage 0 must supply the signals for Stage 1 teacher-aware init (grouped activation-PCA hidden projection, activation-importance FFN neuron selection, frequency-weighted embedding PCA). Raw activation dumps over many tokens would be large and grow unboundedly.
- **Decision:** Accumulate streaming sufficient statistics in float64: per residual collection point, token count + sum vector + uncentered second moment `X^T X`; per FFN layer, per-neuron `sum|a|` and `sum a^2`; global token-frequency counts. These are exact sufficient statistics for the intended Stage 1 consumers.
- **Alternatives considered:** (a) Cache raw hidden states — rejected: unbounded size, needs a cap/sampling policy, and Stage 1 only needs second-order stats. (b) float32 accumulation — rejected: residual streams have large-magnitude outlier dims; float32 loses precision in the `E[xx^T] − μμ^T` centering step.
- **Expected upside:** Fixed, small cache (1.95 GB for 36 layers at hidden 2560), O(1) memory in token count, directly consumable by a projection dry run.
- **Risks:** `X^T X` is O(d²) per point (37 × 2560² × 8 B ≈ 1.9 GB); scales quadratically with hidden size and could become large for wider teachers. Second-moment stats are lossy relative to raw activations if a future stage needs higher-order structure.
- **Revisit when:** Moving to a much wider teacher, or if a Stage 1/3 method needs signals beyond second-order statistics.

