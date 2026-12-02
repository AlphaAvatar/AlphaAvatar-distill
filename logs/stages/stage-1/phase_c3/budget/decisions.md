# phase_c3: decision records

Moved here on 2026-12-02 from the project-wide `logs/budget/decisions.md` (sha256 `c851e641cfddd3abc2da9b0614636a2778664b3d9aa9d140445980d55a6f9140` at commit `413e4b22f08330a49111269447d8b2a4f829e77b`), entry by entry, to the experiment or level that owns each entry. Every entry's text is unchanged; a comment before it names its source lines. Paths written inside an entry are where things were then (`logs/index.json :: historical_paths` resolves them). Why each entry is here: `logs/maintenance/source-relocations/logs_budget_2026-12-02.json`.
New decision records of this owner are appended below.

<!-- logs/budget/decisions.md lines 1633-1681 -->
## 2026-09-28 — C3 funding amendment: the envelope rises, the experiment does not shrink

- **Maintainer decision**, on review of `b937aebb` (branch
  `review/c3-operator-batching`). The budget stop was judged correct and no
  scientific work was reduced to fit. **Funding is declared not to be the
  limiting factor.** The complete 3-arm x 3-seed = 9-probe C3 design stays
  intact.
- **Prospective amendment**, current configuration only. Historical issued
  authorizations and historical run records are unchanged.

  | | before | after |
  | --- | --- | --- |
  | project cumulative cap | `$370.0000` | **`$400.0000`** |
  | per-session hard ceiling | `$15.1475` | **`$30.0000`** |
  | formal allowance | `$45.4425` | **`$55.0000`** |
  | GPU engineering allowance | `$10.0000` | `$10.0000` (unchanged) |
  | package total | `$55.4425` | **`$65.0000`** |

  The package total is `55 + 10 = 65` by construction, asserted in the config
  rather than restated.
- **$30 is an envelope, not the C3 grant.** C3 must NOT be issued with an
  automatic `$30` ceiling. Immediately before the formal authorization the
  chain re-queries **live L40S `securePrice`**, recomputes C3's expected cost
  and hard ceiling, and the one-use authorization receives that **derived**
  ceiling. It proceeds automatically only while all three hold:

  ```text
  derived C3 hard ceiling                      <= $30.0000
  project cumulative spend + derived ceiling   <= $400.0000
  remaining formal allowance                   >= derived ceiling
  ```

  A live price that is no longer exactly `$1.09/h` is **re-priced, not
  refused** — the provider price is a live pricing input now, not a frozen
  bound. If the derived all-in bound exceeds an amended envelope, stop and
  report.
- **Canonical owners are unchanged.** The project cap stays at
  `configs/experiments/phase_c1/authorization.json ::
  accepted_pricing.cumulative_cap_usd`, which `derive_budget.py` reads; the
  per-session envelope stays at `execution_package.per_attempt_hard_ceiling_usd`.
  **No second project-cap owner was created.** `planning_floor_usd` and
  `soft_stop_usd` were derived for C1's completed `$15.1475` session and are
  retained only because `issue_c1_authorization` prints them; they are
  explicitly marked as not the current envelope's floor and soft stop.
- **Position after the amendment**, derived live rather than restated:
  cumulative `$350.0307` of `$400.0000`, leaving `$49.9693`; formal allowance
  `$32.3824` remaining of `$55.0000`; engineering `$1.9395` of `$10.0000`.


<!-- logs/budget/decisions.md lines 10179-10232 -->
## 2026-09-27 — The GPU engineering allowance rises `$6.00` → `$10.00`, and nothing else moves

- **Context:** the C3 packing-optimization v1 screen measured that packing,
  not batch size, is the performance variable — B2-consecutive 1.011× against
  B2-sorted 1.158× at the *same* invocation count, and B4-sorted 1.167× where
  B4-consecutive had measured 0.687×. Two candidates then sat 0.76% apart on
  a single ordered pass while differing by 4.8 GiB of peak VRAM, and one
  obvious protocol — B3 — had never been derived at all. A refined,
  counterbalanced selection round is warranted.

  The obstacle was arithmetic rather than scientific. Project cumulative
  spend stood at `$347.3259` of an unchanged `$370.00` cap, leaving `$22.6741`
  of project headroom — but the **engineering** allowance had only `$0.6443`
  left. Granting a new engineering campaign without touching that would have
  been granting a ceiling nothing could be spent under.

- **Decision:** raise `gpu_engineering_allowance_usd` from `$6.00` to
  `$10.00`, and consequently `package_total_usd` from `$51.4425` to
  `$55.4425`. Recorded at the single owner,
  `configs/experiments/phase_c1/authorization.json :: execution_package`.

  **Unchanged, deliberately:** `formal_allowance_usd` `$45.4425`, the
  per-session hard ceiling `$15.1475`, and the project cumulative cap
  `$370.00`. The four limits bind separately and always have.

- **Alternatives considered:** raising the project cap instead — rejected,
  because the constraint is not project headroom and moving a cap to solve a
  sub-allocation problem would put two different pressures on one number.
  Spending the formal allowance on engineering — rejected for the same
  reason, and because it would quietly convert science money into
  infrastructure money.

- **Expected upside:** the packing question gets a robust answer before any
  full scorer is paid for. The v1 screen already says the answer matters:
  a protocol choice that costs nothing scientifically is worth 15% of every
  future causal-KL scorer run.

- **Risks:** an engineering allowance that rises once can rise again, which
  is how a soft budget becomes no budget. Two mitigations, both structural:
  the project cap did **not** move, so the outer bound is untouched; and the
  v2 campaign carries its own `$4.00` cumulative ceiling, so this allowance
  is not directly spendable.

- **What this does NOT do:** it transfers no money into formal C3, which
  remains NOT STARTED, has no frozen seed set, and is separately
  unauthorized. After a fully spent v2 campaign the project would stand at
  `$351.3259`, leaving about `$18.6741` — so the historical "`$25` formal C3
  envelope" still is not funded permission and formal C3 must be re-priced
  and separately authorized, or the cap separately amended.

- **Revisit when:** v2 reaches a terminal result, or the engineering
  allowance is exhausted again — whichever comes first. A third raise should
  be refused in favour of asking what keeps consuming it.

