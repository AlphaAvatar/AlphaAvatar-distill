# e1: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 5087-5129 -->
## 2026-08-08 — E1-2.96M displaces P2-1.60M as the best evaluated checkpoint

- **Context:** Experiment 6 put the E1 PCA scale curve (1.60M, 2.96M, 5.50M, two
  seeds each) onto the frozen 150-prompt unrestricted protocol for the first
  time. The high rungs had only ever been measured on the retired 76-prompt
  behaviour wave with the degeneration stop active — a different prompt
  population under a stop policy that changes the termination and context-limit
  components outright. Evaluation only; nothing trained.
- **Decision:** **`e1_r2960k_{sa,sb}_pca` replaces `e4_p2_r1600k_{sa,sb}` as the
  best checkpoint the project has evaluated**, and is the start point to consider
  for Stage 4/5 work. This **supersedes the decision taken earlier the same day**
  that P2-1.60M stands — that decision was correct on the evidence then
  available, which did not include any measurement of the high rungs on this
  harness.
- **Evidence:** usable rollout 0.8400 against P2-1.60M's 0.7333, **+0.1067**
  paired, above the 0.0800 floor and in the same direction on both seeds
  (+0.1400 sa with its CI excluding zero, +0.0733 sb). Correctness ties:
  +0.0067, well inside the 0.0600 floor. Against its own lineage at 1.60M it is
  +0.1100 usable, again above the floor and seed-consistent.
- **Why 2.96M and not 5.50M:** they are **tied** on the primary axis (+0.0100,
  inside the floor, seeds disagreeing), so the registered tie-break applies —
  correctness may break a tie between behaviour-comparable candidates. 2.96M
  leads on `correct_overall` (0.2067 vs 0.1767) and `correct_given_usable`
  (0.2460 vs 0.2039), same direction on both seeds. It also costs half the
  supervised tokens and 66% of the optimizer steps. Choosing 5.50M would pay
  double for a behavioural tie and a correctness point in the wrong direction.
- **Alternatives considered:** keeping P2-1.60M for continuity — rejected, the
  gap is above the floor and seed-consistent on the axis the hierarchy calls
  primary; promoting 5.50M on its 0.8500 point estimate — rejected, the paired
  test says tied and the tie-break goes the other way.
- **Not claimed:** that any arm passed a Stage 2/3 gate. **No prospectively
  registered gate exists**, and none may be invented now. E6 ranks candidates on
  the registered hierarchy; it does not certify one. Nor is this a correctness
  result: **no correctness comparison anywhere in E6 is both above its floor and
  seed-consistent.**
- **Risks:** n=2 seeds. The 150 evaluation prompts are training prompts for every
  arm — exposure is identical across rungs (3 epochs each, so exactly 3 passes
  per prompt) and the comparison is fair, but it measures recall-style autonomous
  behaviour rather than held-out generalization. Rung and optimizer steps scale
  together, so "more data" is not separated from "more steps".
- **Revisit when:** a held-out battery is available, or a prospectively
  registered behaviour gate is proposed.

<!-- logs/budget/decisions.md lines 5158-5198 -->
## 2026-08-09 — The plateau belongs to the E1 objective, not to the data

- **Context:** E6 showed the E1/P1 KD-heavy lineage improving 1.60M → 2.96M and
  then flattening. Because the two objectives are tied at 1.60M, that left open
  whether the ceiling was a property of the corpus at this scale or of that
  particular loss. E6b trained P2 CE-heavy at 2.96M — the missing cell — from the
  same Stage 1 init, on the same nested rung, with the objective as the only
  intended difference.
- **Decision:** record three findings and change no anchor.
  * **P2 does not scale.** 1.60M → 2.96M is +0.0267 usable rollout: inside the
    0.0800 floor, seeds disagreeing (+0.0600 / −0.0067). A tie.
  * **KD-heavy wins at 2.96M.** P2-2.96M vs E1-2.96M is −0.0800 usable, at the
    floor, **−0.0800 on both seeds**, both bootstrap CIs excluding zero.
    Correctness ties (−0.0167).
  * **The objective interacts with data scale**, on the primary axis:
    difference-in-differences −0.0833, above the floor, direction-consistent.
- **Consequence for the anchor:** `e1_r2960k_{sa,sb}_pca` **remains the best
  evaluated checkpoint**. E6b does not displace it — it removes the alternative
  explanation for E6's result. The plateau after 2.96M is now known to be a
  statement about the E1 objective's curve, and separately, P2's curve is flat
  from the start.
- **The caveat that limits the interaction claim:** the per-seed interactions are
  −0.0133 and −0.1533. They agree in direction but differ by an order of
  magnitude, so the pooled figure rests almost entirely on `sb`. Read it as "P2
  does not convert the rung the way E1 does", not as a calibrated effect size.
  A difference-in-differences over four two-seed cells stacks four single draws.
- **Alternatives considered:** promoting P2-2.96M on its slightly better
  `correct_given_usable` at 1.60M — rejected, that advantage did not survive
  scaling and correctness ties everywhere in E6b; declaring P2 "regressed" —
  rejected, +0.0267 is a tie, not a regression.
- **What this does NOT say:** that CE-heavy is a worse objective in general. It
  is tied with KD-heavy at 1.60M and loses at 2.96M *on this corpus, at these two
  rungs, with this initialization*. And nothing here is about correctness: no
  correctness comparison in E6b clears its floor with consistent seeds, and GSM8K
  correctness stays at 0.00–0.05 for both objectives at both rungs.
- **P2-5.50M is not justified** and was not initiated: P2 failed to convert the
  smaller rung, so no preregistered basis exists to expect it to convert a larger
  one.
- **Revisit when:** a held-out battery exists, or an objective is proposed that
  changes the termination behaviour rather than the token-level loss weighting.

