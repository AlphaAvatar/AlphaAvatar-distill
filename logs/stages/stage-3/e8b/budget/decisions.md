# e8b: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 5738-5784 -->
## 2026-08-11 — E8b execution backend: adopt the allocator setting, nothing else

- **Context:** E8b-S2's registered 20-step gate OOM'd on an 80 GB A100 at 79.10/79.25
  GiB, missing a 298 MiB allocation while 6.16 GiB sat reserved-but-unallocated. Speed
  and $/step had passed comfortably. A gate failure is a stop-and-re-price event, so an
  execution-backend audit was commissioned before resuming, with the scientific
  experiment held fixed.
- **Decision:** freeze the backend as **PyTorch SDPA using its flash backend (already
  in use; NOT the packaged FlashAttention/FA2, and no attention change requested) + native
  Qwen3 norms/RoPE/MLP + foreach AdamW + KD chunk 512 + one change:
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.** DP and DC, both seeds, use
  exactly this. The registered KD chunk-128 fallback was **not** needed.
  Full audit: [`e8b_backend_audit.md`](../analyses/e8b_backend_audit.md).
- **Alternatives considered:**
  * *optimized attention* — rejected as already present. Both models resolve to `sdpa`
    and the failed run's own backward emitted the flash-kernel warning from
    `attention_backward.cu`. Testing it would have measured the status quo twice.
  * *fused RMSNorm / RoPE / SwiGLU* — rejected as unavailable. `kernels`, `flash_attn`,
    `apex` and `liger_kernel` are all absent from the pinned runtime, so this is a
    dependency decision (P12), not a flag. It also would not address the bottleneck.
  * *fused AdamW* — rejected. It changes the update trajectory, and the current path is
    already `foreach`, so the gain would be speed alone against a numerical change.
  * *KD chunk 512 → 128* — held in reserve and not used. It recovers ~0.7 GB, the
    smallest of the large contributors, and is not bit-identical (float32 accumulation
    order, ~7e-8 relative), so it would have to apply to both arms of a pair.
  * *≥94 GB GPU* — not needed; would have been the next step had the allocator failed.
- **Expected upside:** the measurement is the upside. Peak allocated fell to 62.00 GiB
  with 67.31 GiB reserved in the profiler, and the gate then passed at **4.815 s/step,
  77.15 GB peak VRAM, $0.002127/step** against limits of 7.86 / 78.0 / 0.003472. The
  measured step time is 39% below the derived figure, which re-prices each depth-only
  session from $18.76 hard to $12.91 and restores $6.11 of margin.
- **Risks:** the VRAM margin is **0.85 GB**. The peak is per-microbatch rather than
  cumulative and checkpointing happens between steps at the 54.8 GB steady state, so it
  should hold for 1,761 steps — but a single unlucky allocation would end an arm
  two-thirds through. Recorded rather than mitigated, because mitigating it means
  changing the KD path.
- **Revisit when:** a student larger than 3.2B, a longer block, or a bigger vocabulary
  is proposed. At that point the intended direction is **sparse Top-K distillation** on
  a support such as `TopK_teacher ∪ TopK_student` with explicit residual/tail handling,
  which removes the need for full `[sequence, vocabulary]` tensors rather than merely
  streaming them; streaming/fused computation is an implementation technique for
  obtaining those sparse logits, not the objective. The measured ~10.9 GiB concurrent
  transient is almost entirely those full-vocabulary copies, of which `masked_ce`'s
  unchunked 4,978 MB fp32 upcast is the largest single buffer. FSDP/ZeRO would address
  the separate 46.8 GB of fp32 master weights and Adam states. Not smaller Python-level
  chunks.

<!-- logs/budget/decisions.md lines 5785-5824 -->
## 2026-08-12 — Future direction: teacher-adaptive AutoInitializer, sparse Top-K KD

Recorded as a **future architecture constraint only**. Nothing here is started, and
E8b stays scientifically frozen. Its purpose is to stop new infrastructure from baking
in assumptions that a later study would have to unpick.

- **Context:** after the current 4B → ~600M study, the project intends to extend to
  substantially larger compression settings, approximately **30B → 4.xB**.
- **Intended architecture:** a **teacher-adaptive AutoInitializer**, not a fixed
  Qwen-specific recipe. Its conceptual search is: teacher checkpoint → search over
  initialization operators, operator order, calibration-data mixture and operator
  configuration → intermediate partial checkpoints used **only** as search states and
  re-measurement points → complete leaf candidates that all exactly match the requested
  target student architecture → Beam Top-N → an identical low-budget recovery probe
  (currently envisioned around 0.86M) → Top-1 → full recovery. Two leaves might be
  `Depth → Attention → FFN → Width` and `Attention → FFN → Width → Depth`, with every
  operator conditionally recomputed from the checkpoint the preceding operators
  produced. **Intermediate checkpoints are not Top-N recovery candidates**; only
  completed target-size leaves enter the probe.
- **Consequence for runtime engineering, which is why it is recorded now:** in a
  30B → 4.xB study the Top-N leaves are themselves ~4.xB models, so memory-efficient
  recovery of *target-size* models becomes a first-class requirement rather than an
  E8b-only inconvenience. E8b's memory findings should therefore be written in
  architecture-generic terms.
- **Do not hard-code** in new infrastructure: the current 4B teacher; the current 596M
  target; fixed layer counts; fixed hidden/FFN/head sizes; a particular operator order.
  `scripts/training/audit_stream_shapes.py` and `scripts/training/replay_lifecycle.py`
  were written to this constraint — they read whatever config they are given.
- **KD direction (corrected and to be preserved):** the intended distillation direction
  is **sparse Top-K logit distillation**, not full-vocabulary KL as a permanent
  interface. Candidate support may be `TopK_teacher ∪ TopK_student` with explicit
  tail/residual probability treatment. Streaming/fused computation is an
  **implementation technique** for obtaining sparse statistics efficiently, not itself
  the desired objective.
- **Attention naming (to be preserved):** the current path is **PyTorch SDPA
  dispatching to its flash backend**. That is not the separately packaged
  FlashAttention/FA2 implementation and must not be described as such.
- **Revisit when:** the 4B → ~600M study completes. Not before; AutoInitializer, Top-K
  KD, E9 and runtime redesign are all out of scope under the current task.

