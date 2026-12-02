# P1 (depth reasoning importance) -- budget and protocol decisions

## 2026-12-02 (UTC) — P1 registered; its measurement granted ($8.00 over every attempt + $1.00 reserve); no search, no training

- Context: the maintainer's brief of 2026-12-02 (P1, "Gradient-based Reasoning Importance for Depth Selection"):
  「本轮只做单层重要性测量，不直接完成 36→16 的 20 轮搜索」; 「本次只批准测量，不批准恢复训练。在现有项目总上限
  $1,210.00 内 … 所有 GPU 测量 attempts 累计执行上限 $8.00；额外 $1.00 资源关闭预留；不充值，不提高项目总上限，
  不复用已关闭实验的作废余款」; 「可以在这个范围内签发仅限本次 P1 测量的独立授权，并直接完成必要 GPU 实验。优先 L40S。」
- Decision:
  - Experiment `depth_reasoning_importance` (study P1-DRI), protocol registered BEFORE any measurement in
    `configs/stages/stage-1/depth_reasoning_importance/design.json`: the margin, the gradient importance at each
    block's output residual state, the real single-block deletion, the problem / type / equal-type aggregation,
    signed ascending ranking, K = 4 / 6 / 8, Regret_K, Spearman / Kendall tau-b / sign agreement, the bootstrap over
    problems within type (B = 2000, seed 20261202), the validation set as an independent replication, the
    teacher-correct subset beside the full set, the comparisons (Block Influence, update norm, decision KL, the
    historical DEPTH KL by rank) and the scaled-update check (eps 0.1 and 0.5).
  - Data `p1_probes@v1` built and frozen at $0 (`data/stages/stage-1/depth_reasoning_importance/p1_probes_v1/`,
    pinned by sha256 in the design): 4 static types x 2 template families (measurement / validation) x 64 verified
    problems, each in two orders; the teacher's non-thinking template (a direct-decision proxy); Stage 1's packing
    (8,192 tokens, seed 20261105), a problem's two orders in different passes, no answer token in any input. The
    first build's validation list template shared one word 8-gram ("turns each input list into an output list.")
    with one item of the state-evaluation suite; it was reworded before any measurement and the isolation check now
    attributes every shared 8-gram to its source (none remain).
  - Kind `p1_dri_measure` on DMR1's session mechanism (`stages.depth_merge.session.CustomKind`), launcher
    `scripts/stages/stage-1/depth_reasoning_importance/launch.py`, funded by its own grant
    `budget/approvals/p1_dri_measure_grant.json` from `plans/proposal_p1_dri_measure.json`: ceiling $8.00 over every
    attempt, per-session hard cap $4.00, teardown reserve $1.00 outside it; expected $1.50; one L40S, no volume.
  - Fits: the live position 2026-12-02T20:01Z -- committed $1,192.0219 (three sessions' tails still unposted, counted),
    $17.9781 left under the $1,210.00 cap, balance $17.9908, no pod, no volume; $8.00 + $1.00 = $9.00 fits both.
  - NOT granted: the 36 -> 16 search, recovery training, a second seed, V1 / V2 / V3, Stage 6.
- Alternatives considered: a whole-graph backward per decision (~38 GB of activations at 8,192 tokens on top of the
  8 GB teacher: over the L40S; replaced by the reverse sweep, the same chain rule and compute, checked equal on CPU);
  shorter sequences to save memory (would change the packing, a scientific term; refused); the decision read with the
  answer token in the packed input (a later item would see an earlier item's answer; refused).
- Risks: the non-thinking direct decision is a proxy, not the thinking mode's reasoning; a single deletion round on
  the full teacher says nothing yet about a 20-round search or about recovery; the bf16 SDPA backward may not be
  bitwise repeatable (measured in the session).
- Revisit when: the measurement is reported and reviewed.

## 2026-12-02 (UTC) — P1 attempt 1 failed before any measurement ($0.153): the driver never registered the architecture adapters; repaired, attempt 2

- Context: `p1_dri_measure_20261202_200521` (pod `8vxm9neb4s20ma`, EU-NL-1, $1.09/h, 8.3 min, all-in $0.153). Setup
  passed (AUTHORIZATION_OK); the driver passed DATA_OK, loaded the teacher, and stopped 4 s later:
  `KeyError: no architecture adapter registered for family 'qwen3'; registered: []`
  (`runs/p1_dri_measure_20261202_200521/evidence/error.json`). No unit was measured; the pod was deleted and the
  provider confirms it gone.
- Cause: registration is explicit in the core (`register_builtin_adapters()`); the repository's root `conftest.py`
  registers the builtin adapters for every test process, so the CPU end-to-end test of the driver passed while a
  bare pod process starts with an empty registry.
- Decision (ordinary pre-science engineering failure, AGENTS.md P12.1 -- repaired and retried inside the grant):
  the driver calls `register_builtin_adapters()` before resolving the adapter; the driver's end-to-end test now
  empties the process registry first (red without the repair, green with it). Attempt 2 under a fresh run id and a
  fresh one-use authorization; nothing of attempt 1 is reused (it produced no unit).
- Money: the kind's envelope $8.00 - $0.153 = $7.847 left; attempt 2's cap stays $4.00 (its plan $3.29).

## 2026-12-02 (UTC) — P1 attempt 2 lost its orchestrator to an operator error ($0.4856, no setup ran); pod deleted and reconciled; attempt 3

- Context: `p1_dri_measure_20261202_201647` created pod `4cffj7yc644wcd` ($1.09/h) at 20:17:46Z. Seconds later, tidying
  attempt 1's already-exited tmux session with `tmux kill-session -t p1_launch`, the operator (the agent) killed this
  attempt's live orchestrator: tmux resolves a target by PREFIX when no exact session exists, and the live session was
  `p1_launch2`. No setup or driver ran; the pod stood idle under the detached watchdog.
- Found at 20:43Z (the attempt's monitor was silent). Billing state known (the watchdog journal: pod RUNNING, owned):
  deleted with `runpodctl pod delete` (answer deleted: true; `pod list` empty); the watchdog's 20:44:06Z poll read it
  gone and ended (pod_gone). `launch.py closeout` ran; because the killed launcher wrote no teardown cost, the
  closeout recorded money null and the project position refused ("not confirmed gone and not posted") -- the
  fail-closed rule working. The closeout's `outcome.json` now carries `provider_confirms_gone: true` (with its own
  provider reconciliation: ok, no pods), a `manual_teardown` block, and money $0.4856 = createdAt to the first
  gone-poll (26.33 min, the upper end of the deletion window) at $1.09/h + 120 GB disk; `runtime/session.json` is kept
  as the launcher wrote it. The watchdog journal and the launch log are in the run's `evidence/`.
- Decision: attempt 3 under a fresh run id and one-use authorization, the session commit unchanged in code; launch
  sessions are named so none is a prefix of another, and no session is killed during a launch.
- Money: the kind's envelope $8.00 - $0.153 - $0.4856 = $7.3614 left; attempt 3's cap stays $4.00. Live position after
  the reconciliation: committed $1,192.6605, $17.3395 left under the cap, balance $17.3679, no pod, no volume.

## 2026-12-02 (UTC) — P1 attempt 3 stopped after the teacher unit ($0.181): the registered readout did not measure the decision; amendment 1 (readout and materialization) before any importance measurement

- Context: `p1_dri_measure_20261202_205042` (pod `pv8cci3do5po04`, $1.09/h, 9.8 min, $0.181). Setup, the data / tokenizer /
  packing re-checks and the teacher unit passed (repeat margins identical, own logits = adapter path, 0.0). The
  teacher unit's own report (`evidence/records/units/teacher.json`) showed the readout invalid:
  - at the decision position (the end of the empty think block) the teacher's top-1 token was `</think>` for 899 of
    1,024 decisions; P(A) + P(B) averaged 0.017; prompt-level accuracy 0.48-0.63, chance;
  - the 22 decisions at the start of a packed row (no earlier item) began an explanation (`We`, `To`), P(A) + P(B)
    0.002: this teacher does not put its choice on the first answer token, and a row of answer-less turns teaches it
    to close the think block again.
  The driver was stopped on the pod (SIGTERM; the session wrapper marked RUN_FAILED) during the first gradient sweep,
  which had run 2.5 min at 100% GPU and 16.8 GB of 46 GB (the reverse sweep's memory, as estimated); the launcher
  secured the evidence, deleted the pod (provider confirms gone) and closed out.
- Decision (amendment 1, `design.json :: amendments[0]`; the brief: 「如果数据格式与连续 packing 不兼容，应修正数据物化或评分
  位置定义，而不是隐式改变因果注意力协议」): items become complete turns -- the generation prompt, the prefilled answer
  prefix "The correct option is", the correct label (` A` / ` B`, one token each), `.<|im_end|>\n` -- and the decision
  is read at the prefix's last token, whose next token is the item's own label. Data `p1_probes_v2`: the problems are
  byte-identical to `p1_probes_v1`; only the items and their packing changed (still 22 rows). A registered readout gate
  (`design.json :: readout_gate`: per set, mean P(' A') + P(' B') >= 0.8 and top-1 a label >= 0.9) now stops a session
  after the teacher unit, before any gradient. A label-context diagnostic is added to the analysis.
- Seen before amending: the intact teacher's decision distribution only -- no gradient importance, deletion, scaled
  update or ranking existed. Unchanged: problems, verifiers, orders and passes, the packing rule and seed, the margin,
  the gradient and deletion definitions, the aggregation, ranking, K, bootstrap, comparisons and Taylor check.
- Risks: an earlier item's correct label is visible to later items of its row (other problems, balanced A/B within
  each pass) -- in-context examples of the format and of solved problems; it is the same for the teacher, the gradient
  and every deletion (one frozen materialization), and the diagnostic reports its effect on the A/B preference.
- Money: the kind's envelope $8.00 - ($0.153 + $0.4856 + $0.181) = $7.1804 left; attempt 4's cap stays $4.00.
- Grant rebound (2026-12-02): the issuer refused attempt 4 at $0 because the grant named the pre-amendment study
  identity (6a717fa0... vs 1d5cdf8e...); `p1_dri_measure_grant.json :: amendments[0]` records the rebinding (study
  identity and design sha256, old -> new), as DMR1 V2-D's grant did on 2026-11-29. Ceiling, caps, reserve and scope
  unchanged.
