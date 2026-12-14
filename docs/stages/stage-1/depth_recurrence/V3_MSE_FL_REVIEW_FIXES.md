# V3-MSE-FL：独立审核的工程修复（P1-A1–A3、P1-B1–B5）

本文件记录 2026-12-15 维护者独立审核（审核基准 `7ce0b420`）指出的八个 P1 问题、修复方式和修复前后的对照。阶段 A 的执行结果、
三个模型的结构对比、初始化核验、训练计划和阶段 B 报价见 [`V3_MSE_FL_PHASE_A.md`](V3_MSE_FL_PHASE_A.md)。

修复前后的对照由 `scripts/stages/stage-1/depth_recurrence/fl_review_counterexamples.py` 生成
（`results/fl_review_counterexamples.json`）：同一组输入，分别用审核基准 `7ce0b420` 的代码（`git show` 读出、在独立命名空间执行）
和当前代码运行；GPU 用 CPU 上的小型 Qwen3 替身，relay 用保存实际字节的替身。

## 1. 阶段 A 之前修复（`d37e1771`，在阶段 A 启动之前提交）

### P1-A1：初始化权重完整性检查漏检

**原因：** 旧的 `fl_driver.tensor_check` 只遍历 student 文件里**已有**的张量。完全缺失的张量从不进入比较；一个块只要还剩部分张量，
块数检查也照样通过。

**修复：** 新模块 `depth_margin_selection/init_check.py`，不含任何模型或实验常数：

1. 从教师的模块树推导预期集合：保存的子模型（有内层模型时为内层模型，与 `inits.build` 的序列化一致）、块所在的容器
   （每块 `<容器>.<i>`）、保留层列表；绑定到嵌入的 LM head 不写入文件，作为合法省略单独记录；无法表示的教师张量（未绑定却在
   子模型之外）直接拒绝。
2. 双向比较名称：缺失、多余都拒绝。
3. 每个张量比较 dtype、shape、元素数量和原始字节（uint8 视图上的 `torch.equal`），并记录每个张量字节的 sha256。
4. 每个块的教师来源**按内容**确定：每个学生块的张量摘要与 36 个教师块逐一比对，结果必须恰好等于保留层列表。
5. 首尾块必须是教师第一层和最后一层，且逐字节相同（`require_endpoints`，FL 设为必须）。
6. 参数量取文件中**实际计数**，与从教师推导的预期值、配置公式三者一致才通过。
7. 配置文件必须与 R 的 16 块配置逐字节相同（sha256）。

| 审核的反例（同一小模型、同一初始化） | 修复前 | 修复后 |
|---|---|---|
| 完整初始化 | PASS | PASS |
| 删除一个块的 `mlp.down_proj.weight` | PASS | FAIL |
| 再删除 `norm.weight` | PASS | FAIL |
| 再删除 `embed_tokens.weight` | PASS | FAIL |

回归测试（`depth_margin_selection/tests/test_fl_init_check.py`，21 项）覆盖：块内部分权重缺失、整块缺失、embedding 缺失、norm 缺失、
多余权重、多写入的 head、shape 错误、dtype 错误、单字节改动、教师来源错误、首层或末层不是教师首尾、合法的共享 head、完整初始化，
以及 reload 只能靠字节才能发现的改动。对四个关键判断各做了一次变异：其中三个被其他独立判断兜住（例如缺失张量同时破坏块来源和参数量），
因此专门补了只有字节比较才能发现的用例。

### P1-A2：核验顺序与失败处理

**原因：** 旧流程先 `driver.init_for`（上传、handoff、记为 COMPLETE），再做 FL 检查；reload 或 forward 抛异常只记录不拦截；
COMPLETE 只看 `tensors.ok`；U-FL-16 检查失败后仍会进入付费搜索。

**修复：** `fl_driver.secure_init`：

构建 → 写 BUILT 描述符 → 完整检查（`init_check.verify`：张量、用教师自己的类重新加载、冻结规则下的 forward） →
检查未通过则在任何上传之前停止（初始化保持 BUILT，失败证据保存） → 记录写入已通过且已绑定的检查 → 上传并用全新下载验证 →
handoff → COMPLETE。U-FL-16 不是 COMPLETE 时整个会话在搜索之前停止。

- 重新加载：`type(teacher).from_pretrained(..., output_loading_info=True)`，要求没有 missing、unexpected、mismatched；
  加载后模型的**每个参数**（包括共享的 head）与教师字节相同，因此任何被随机填充的权重都会被发现；head 必须与嵌入共享存储。
- forward 规则 `bitwise_v1`（在任何 GPU 测量之前冻结）：两边 logits 全部有限，且在各自 dtype 下逐位相等。依据：张量逐字节相同，
  两次 forward 使用同一个类、dtype、attention 实现、设备和输入，被保留的块执行同样的 kernel、同样的数值、同样的顺序；
  因此任何差异都视为结构缺陷，不接受任何容差，也不允许事后选容差。冻结输入是校准物化后的第一条序列（8,192 token，
  其 sha256 记录在检查文件里）。

| 反例（构建时删除 `norm.weight`） | 修复前 | 修复后 |
|---|---|---|
| 初始化记录 | COMPLETE | BUILT |
| 已上传并 handoff | 是 | 否 |
| 检查结果 | PASS（P1-A1 的漏检） | 拒绝（`DMSError`） |

### P1-A3：接续时的证据绑定

**修复：** 检查文件的 `binding` 绑定权重 sha256、配置 sha256、artifact digest、保留层及其 sha256、selection identity 与 journal
sha256、教师身份、检查代码（`init_check.py`、`fl_driver.py`）的 sha256、探针输入的 sha256 和 forward 规则；`binding_sha256`
是其规范 JSON 的 sha256。

- 接续时只有绑定与当前记录完全一致才复用检查文件；否则重新检查：本 pod 上的文件就是记录中的文件时直接检查，否则从已验证的 relay
  副本取回并重新哈希后检查，只有既不在本地也不在 relay 上的 BUILT 初始化才重建。
- 初始化记录在 handoff 之前写入通过的检查（`checks`：路径、sha256、binding）；收尾（`completion_problems`）从记录重新推导
  binding，要求检查文件的 sha256、binding 与记录一致，且张量、reload、forward 三部分都通过；训练侧
  （`v3_mse_fl.selection_record`）同样拒绝没有已通过且已绑定检查的选择记录。

| 反例（接续时旁边放着另一份权重的检查文件） | 修复前 | 修复后 |
|---|---|---|
| 结果 | 原样复用 | 因绑定不符而拒绝，重新检查 |

**R 的评分路径未受影响：** 修复只改了 `fl_driver.py`，新增 `init_check.py`；R 的 15 个评分代码文件未动，导入记录及其代码等价性
（`inherit.problems`）保持为空，阶段 A 的执行身份在 pod 上按新代码重新计算。

## 2. 阶段 B 修复（$0，在独立的 git worktree 中完成，阶段 A 运行期间不改动启动器读取的代码）

### P1-B1：双路同步启动屏障

**原因：** `Barrier.coordinate` 一发现所有 READY 文件就放行，存活和时间差检查在后面的分支里被短路；训练截止时间在放行之后才计算，
一路可能放行后又因时间或预算不足拒绝。

**修复（`shared/pod/parallel_units.py`）：**

- 协调方每次轮询**一次性**读取所有一方的状态，在这一次读数上决定放行或中止：本 attempt 的 READY、READY 中的检查全部通过、
  每个 READY 进程仍然存活、READY 时间差不超过上限（等于上限算在界内）；任一不满足即写入 abort。
- 首路长期没有 READY：超过 `first_ready_timeout` 中止；一路 READY 后另一路超过上限未到：中止。
- 遗留的旧 attempt READY 文件被忽略并记录（`stale_ignored`）；每个 READY 和放行文件都带 attempt。
- 一路只接受点名了**自己这次 READY** 的放行；协调方每次轮询写心跳，心跳超过 180 s 未更新时该路不放行。
- 每路 READY 前完成全部检查（`StartBarrier.ready` + `ready_and_wait`）：授权已在 pod 上验证、授权资助的正是这份计划、引擎验证
  PASS、attempt、GPU 绑定（`CUDA_VISIBLE_DEVICES` 恰为分配的卡，子进程中只看到一张卡，驱动进程不创建 CUDA context）、
  relay 账本、初始化已就位、attention 与数据准入，以及**按屏障允许的最长等待之后**仍可行的训练窗口和 attempt 预算。
  放行之后再用实际窗口复算一次；由于等待不超过允许值，按构造不会出现“放行后才拒绝”。
- 一路没有需要训练的内容（final 已存在）时声明 `skip`，放行不等它。
- 每路记录 READY 时间、共同放行时间、看到放行的时间、训练器开始时间和第一个记录到的 optimizer step（`train_log.jsonl`）。

| 审核的反例 | 修复前 | 修复后 |
|---|---|---|
| 两路正常 READY | RELEASE | RELEASE |
| 第一路 READY 后退出 | RELEASE | ABORT |
| 第二路 READY 后退出 | RELEASE | ABORT |
| READY 相差 2,701 s（上限 2,700 s） | RELEASE | ABORT |
| READY 恰好相差 2,700 s | RELEASE | RELEASE |

**时间口径统一：** 协调方超时 20 分钟，子进程再多等 5 分钟；每路在 READY 前按 25 分钟的最长等待检查窗口，报价的训练前上界同样
计入 25 分钟（此前报价按 15 分钟、执行按 45 分钟，不一致）。首路 READY 上限 90 分钟。三个数值写在 attempt rule 的 `pair` 中，
由 `session.command` 传给 pair driver。

### P1-B2：relay 存储峰值

**原因：** `flock` 只把轮转串行化，不计数；一路 handoff 失败后保留两份保存点，另一路拿到锁后照常上传。

**修复：**

- `RelayLedger`（`parallel_units.py`）：以**字节**计算本会话可以向 relay 新增的量。容量是启动时 relay 闸门验证过的需求（去掉余量）；
  占用从每一路自己的持久记录推导（`savepoints.json`、`final.json`）：已验证的保存点、删除未确认的保存点、上传中或失败的上传（按计划字节，
  直到删除确认其不存在）、final。同一 prefix 的重复上传只算一次。每路在自己接续之后登记基线，所有一路都登记之前不允许任何上传。
- 保存点轮转（`SavepointMirror._mirror_once`）：先重试本路未完成的轮转（handoff 失败的保存点再 handoff，成功后删除被取代的），
  然后在共享锁内向账本申请；放不下时**推迟**上传（训练继续，最后一个可恢复的保存点保持不动，下一轮再申请），绝不超额分配。
  上传前先写入 intent 记录，进程在上传中途退出时这部分字节仍被计入。
- final（`secure_final` / `final_room`）：在锁内申请；放不下时只删除本路**不是最后一个可恢复保存点**的副本（被取代的，
  或 handoff 失败、接续时找不到的较新副本）；仍放不下则在锁外等待其他路释放（默认最多 1 小时），到时安全停止：final 留在 pod，
  最后一个可恢复的保存点留在 relay。
- 账本完全由已拉回开发机的记录推导，进程退出或新 pod 接续后重新计算即可得到同样的占用。

| 审核的序列（A1、B1、A2 且 A 的 handoff 失败、B2；每个保存点同样大小） | 修复前 | 修复后 |
|---|---|---|
| 各步之后 relay 上的保存点数 | 1, 2, 3, 3 | 1, 2, 3, 3 |
| 峰值保存点数 | **4** | **3** |
| B 的第二次上传 | 上传 | 推迟 |

失败注入测试（`scripts/shared/tests/test_parallel_units.py`）用真实的 `SavepointMirror` 和保存实际字节的 relay 替身，覆盖：
上传后核验下载失败、删除失败、轮转中途进程退出、另一条路并发到达、接续后重新计算占用、final 与另一路失败轮转重叠，
以及 final 等待后安全停止。每一种情况下 relay 上的实际字节都不超过容量。

### P1-B3：双路 final 收尾路径

**原因：** `_train_completion` 在 `store/out/<arm>` 下找到证据，却把会话目录传给 `SL.retain`，后者重建出
`store/out/<unit>/final.json`。

**修复：** `retain(..., out=...)` 接收证据根目录；`_train_completion` 传入它读取证据所用的同一个根目录。final 的核验要求不变。

| 同一份有效的 final 记录 | 修复前 | 修复后 |
|---|---|---|
| 双路目录 `store/out/<arm>/<unit>` | INCOMPLETE | COMPLETE |
| 单路目录 `store/out/<unit>` | COMPLETE | COMPLETE |

### P1-B4：双路证据到接续

**修复：**

- `stage-resume`：双路会话的证据（有 `store/out/pair.json`）为**每一路**各生成一个归档，以该路自己的证据为根（接续方读到的是
  `<unit>/savepoints.json`），并写入 `resume_manifest.json`：来源会话、arm、计划路径和 sha256（计划绑定初始化身份）、该路是否已被
  双路共同放行、每个文件的 sha256。每个归档单独写接续记录（剩余工作与放行事实）。
- `--resume-from`：一路时为 `<path>@<sha256>`，双路时为 `<arm>=<path>@<sha256>,...`；两个归档都来自同一个早先会话，否则拒绝。
- pod 端：每路解压到自己的目录（`.resume.<arm>`）；接续后先核验 manifest（arm、计划 sha256、每个文件），不符即停止。
- `session.command` 的双路分支现在传递 `--resume`、各路的 attempt 截止时间、relay 容量和屏障时限。
- 单独 `--arm`：首次正式训练不允许（必须两路共同开始）；单路接续必须有该路此前已被共同放行且尚未完成的证据
  （签发时看接续记录，pod 上再看接管的证据）。已存在有效 final 的不重训，已完成的评测模式不重复生成，已完成的另一路不受影响。

### P1-B5：动态预算

**原因：** 双路提案和两路各自的条目都没有 `attempt_rule`，签发不绑定 attempt terms，pod 上的 `start_gate` 为空。

**修复：**

- 报价从 V3-MSE-R 的实测数据推导两条规则（`fl_quote.attempt_rules`）：双路规则（pod 价格为两卡，训练前上界计入屏障的 25 分钟，
  训练后上界计入另一路串行的 relay 步骤：其 final 拷贝和一次保存点轮转，步长乘以假设的 5% 双路减速）和单路规则（V3-MSE-R 自己的口径）。
- `attempt_budget.pair_attempt_terms`：两路用同一组 driver 分钟数分别计算，全部可行才可行；一路已完成时拒绝双路，提示只接续剩下的一路。
- 每次签发都从当前情况重算：单次上限、整个 kind 的累计剩余（双路和单路尝试共用一个 envelope）、项目剩余（减收尾预留）、
  实际余额（减收尾预留）、各路已完成的步数与剩余工作、串行 relay 时间、setup 与引擎验证、watchdog 硬终止。
- 签发绑定 attempt terms；`launch` 对有规则的 kind 拒绝没有 terms 的 artifact；pod 上配对 kind 没有 terms 时不训练；
  每路的 `start_gate` 读取自己那一路的规则。
- 例：累计上限 $71.3667 的情况下首次尝试已花 $50，后续单路接续最多 $21.36（envelope 剩余，按分取整），不再使用单路的完整窗口。

## 3. 真实执行链演练（$0，开发机；`depth_merge/pair_rehearsal.py`，`results/pair_rehearsal.json`）

**真实组件：** `pair_driver.run`（两个子进程、`CUDA_VISIBLE_DEVICES`、relay 锁和账本变量、协调方、标记转发、会话终态）；
`parallel_units` 的屏障、`StartBarrier`、锁和账本；训练驱动的 `start_barrier` 事实；`ready_and_wait`（READY 检查与等待后的窗口和预算）；
`secure_final`（账本申请、intent、上传、handoff、退役保存点）；`SavepointMirror`（轮转、推迟、intent）、`take_over`、
`restore_savepoint`、`retire_save_points`；会话的 `stage_resume`（每路一个归档及其 manifest）、`write_resume_record`、
`single_arm_problems`、`pair_release_of`、`attempt_budget.resume_state`；收尾的 `SL.retain`（每路自己的证据根目录）；
`attempt_budget.available_cap`。

**替身：** 训练器（每 10 步写一个 200,000 字节的保存点，最后写 80,000 字节的 final 和完成记录）、GPU（只检查
`CUDA_VISIBLE_DEVICES`）、relay（一个目录，对象就是实际字节；每次上传后立即记录总字节——上传是唯一增加字节的操作，且由锁串行——
因此峰值是**精确测量值**；另有 5 ms 采样作旁证，它会漏掉毫秒级的瞬时峰值）。容量按会话自己的算法计算（`pair_relay_need`）：
200,000 × 3 = 600,000 字节；比较的是会话开始之后**新增**的字节（接续时 relay 上已有的旧保存点和归档不计入，与启动时的余量读数一致）。

| 场景 | 结果 |
|---|---|
| 两路放行、都完成 | 共同放行，各自绑定 GPU 0 和 1，全部 READY 检查通过；ALL_DONE；relay 新增峰值 600,000 字节，恰为容量（两份稳定保存点 + 一份轮转中） |
| 一路在 READY 前失败 | 中止（“ended before the release”），两路都不训练，relay 无新增 |
| 一路 READY 迟到 | 中止（“not READY within …”），两路都不训练 |
| 放行后一路失败，另一路完成，失败的一路单独接续 | 另一路 ALL_DONE；失败的一路证据拉回后生成本路归档（根目录即该路证据，含 manifest），接续记录显示从第 20 步、已被共同放行；单路首次训练被拒，单路接续准入；在“新 pod”上从 step 20 的保存点恢复并完成；两路收尾均 COMPLETE，重复收尾结果不变；同一份双路证据按旧的重建路径收尾为 INCOMPLETE（审核的反例） |
| 一路 handoff 持续失败，另一路照常轮转 | 账本多次拒绝申请（本次记录 6 次）并推迟上传；relay 新增峰值恰为容量 600,000 字节，从未超过；两路都完成 |
| 一路提前完成 | 各自结束，ALL_DONE |
| 两路在不同保存点失败后一起接续 | 两个归档来自同一会话；分别从 step 10 和 step 20 恢复，各自解压到 `.resume.<arm>`，在接管后登记账本基线；再次共同放行，ALL_DONE；开始时 relay 已有 403,732 字节（旧保存点与归档），新增峰值 200,000 字节 |
| 接续预算 | 累计上限 $71.3667、首次尝试花 $50 时，下一次尝试上限 $21.36（envelope 剩余约束） |

## 4. 存储峰值的证明

- 需求按会话自己的算法计算（`session.pair_relay_need`）：两路各自已稳定持有的最大量（各一个保存点，19.50 GiB）之和，加上一次
  最大的单步增量（一个保存点），且不少于两路结束时的 final 与收尾归档；再加一份 1 GiB 余量：**59.49 GiB**。
- 修复前这只是正常流程下的推算；修复后它是会话可以新增的**上限**：账本按字节核算，失败路径下的上传被推迟，从不超额。
- 证明：单元测试与演练中，用真实的保存点轮转代码和保存实际字节的 relay 替身，在上传核验失败、删除失败、轮转中断、handoff 失败、
  另一路并发、final 与失败轮转重叠等情况下，relay 实际字节始终不超过容量；无锁或无账本时同一序列达到 4 个保存点。
