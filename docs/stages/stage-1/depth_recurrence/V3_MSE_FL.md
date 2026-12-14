# 首尾保护初始化与两路并行 V3 恢复：训练前准备（R-FL、U-FL-16、V3-MSE-R-FL、V3-MSE-U-FL）

**状态（2026-12-14 UTC，维护者审核之后）：本文是审核前的准备报告，保留原样作为记录。** 审核结论、P1 修复、阶段 A 的结果和阶段 B 的重新报价见 [`V3_MSE_FL_PHASE_A.md`](V3_MSE_FL_PHASE_A.md) 与 [`V3_MSE_FL_REVIEW_FIXES.md`](V3_MSE_FL_REVIEW_FIXES.md)；下文中阶段 B 的 $71.37 上限、加额与充值需求、屏障时间口径已被取代。

审核前的状态：训练前准备完成，READY_FOR_REVIEW。 本轮花费 $0：没有签发授权，没有创建任何付费资源，没有搜索、构建、训练或评测。

- 阶段 A（R-FL 剩余搜索与两份初始化）需要一张 L40S，已准备到可执行状态，按现在的实时账本可以拨付，但需要维护者先批准并签发授权（第 8 节）。
- 阶段 B（两路并行训练与评测）需要提高项目上限、充值，并扩容 relay 存储（第 8、11 节）。

## 0. 本轮范围与边界

| 编号 | 实验 | 内容 | 位置 |
|---|---|---|---|
| 1 | R-FL | 首尾教师层强制保留，其余用 Real Margin 搜索 | `depth_margin_selection`，arm `depth_margin_real_fl` |
| 2 | U-FL-16 | 首尾保留，中间 34 层均匀分 14 组取每组第一层 | `depth_margin_selection`，arm `depth_uniform_fl` |
| 3 | V3-MSE-R-FL | R-FL 初始化上的 V3 循环恢复 | `depth_recurrence`，arm `depth_loop_rfl_mse`，base `RFL` |
| 4 | V3-MSE-U-FL | U-FL-16 初始化上的 V3 循环恢复 | `depth_recurrence`，arm `depth_loop_ufl_mse`，base `UFL` |

- 1、2 只产出未训练初始化；3、4 是正式恢复训练，同一会话内并行。
- 阶段 A 的会话 kind 为 `dms_select_fl`（一个会话、一张 L40S）。
- 阶段 B 的会话 kind 为 `v3_mse_fl_train`（一个双卡会话）。
- R 继续作为 Stage 1 深度初始化基线，V3-MSE-R 是直接对照，Stage 1 保持 OPEN。
- 本轮范围外的内容都没有做，列表见第 11 节。

## 1. 实验设计与对照关系

| 比较 | 读什么 |
|---|---|
| V3-MSE-R-FL vs V3-MSE-R | 首尾保护与重新选层的**组合**效果（R-FL 与 R 的映射同时改变） |
| V3-MSE-U-FL vs V3-MSE-R-FL | 首尾都保护时，均匀选层与 Real Margin 选层的差异 |
| V3-MSE-U-FL vs V3-MSE-R | 均匀结构相对现有 V3 的整体效果 |

**训练协议**
- 两个新 arm 完全沿用 V3-MSE-R 已冻结的训练协议：`0.25 CE + KD + 2.5 L_MSE`，per-token 归一化，36 个逻辑层全部监督，KD 行。
- 其余与 V3-MSE-R 相同：种子 20260726、9,701 步、相同数据与顺序、packing、Top-200 + tail KD、batch、优化器、学习率、精度、执行设置、非有限值防护、保存点与 eval-set-1 协议。
- 允许变化的只有：选层方法、初始化权重、由保留层推导的执行映射，以及运行身份和存储位置。逐字段核对见第 5 节。
- V3-MSE-R 与 R 的封存结果直接复用，不重训也不重评。

**定位**
- 这是单种子探索性研究：不设晋级门槛，不替换基线。
- 第 1 节的问题都是待验证假设。
- 准备过程中没有读取 eval-set-1 的答案，也没有用任何评测结果调整设计。

## 2. R-FL：首尾保护搜索与历史证据复用

**方法不变，只改候选资格。**
- 删除规则仍是每轮在当前模型上对每个合法候选做实际因果旁路，删除有符号 `J(S) − J(S∖l)` 最小的一层，并列取较小的层号。
- 前缀复用、558 对冻结偏好数据、评分位置、packing、截断和普通因果注意力都与 R 相同。
- 唯一变化：受保护集合 `P = {0, 35}`（0 起编号，`depth_selection.endpoint_layers`）在任何一轮都不是候选。
- 核心的 `contribution.greedy_removal` 原本就支持 `protect`。本轮只让 `search.run` 把 `protect` 传进去：默认为空，R 的路径完全不变。另外要求搜索身份写明 `protect`。

**历史证据复核结果**（`inherit.py` 计算，导入记录为 `logs/stages/stage-1/depth_margin_selection/fl/inherited_rounds_real_fl.json`）：

| 核对项 | 结果 |
|---|---|
| 原始 journal | 已提交副本、两个封存副本的 sha256 都是 `bc903af8…`，与 R 的初始化记录 `search.journal_sha256` 一致 |
| journal 身份 | 重算 identity 为 `6bcf1502…`，与 journal 和初始化记录相同 |
| 教师与校准数据 | Qwen3-4B@1cfa9a72…（root sha256 `a8b9dec3…`）；契约 `bc3f3631…`、冻结 558 对 `9ce465c8…`、权重 `6850895a…`、校准条目 `c335032d…`、packing `f134fa8c…` |
| 评分代码 | 身份绑定的 15 个文件在 R 会话的 provenance commit `f012e176` 上逐字节吻合。当前树只有 `inits.py`（`record_problems`，与评分无关）和 `search.py`（本轮的 `run`）有变化；`MarginScorer` 等评分定义未变（AST 逐定义比较） |
| 数值执行条件 | torch 2.11.0+cu128、transformers 5.13.1、bf16、SDPA、NVIDIA L40S、Python 3.12.3、head_chunk 1024、max_length 8192、梯度检查点、keep 16。pod 上若不完全相同，导入被拒绝 |
| 每轮候选与已删除集合 | 每轮表格覆盖全部存活层；每个分数都等于该轮 `J_current − J_after[l]`（精确相等） |
| 新规则下前 12 轮 | 去掉 T0、T35 后的最小者都是 R 原来的选择：1, 4, 31, 26, 8, 30, 28, 21, 18, 27, 32, 12。到下一名的差距 3.7e-5 至 6.4e-3 |
| 分叉 | 第 13 轮（journal 第 12 轮）R 删 T35（0.006004）；首尾保护下删 **T11**（0.007958317386919107），领先 T23 2.27e-3 |
| 评估次数 | 完整受约束搜索 490；复用 364（第 1–13 轮）；剩余 126（第 14–20 轮，每轮 21 至 15 个候选） |

**复用机制**
- **独立身份：** R-FL 有自己的 journal 和身份。身份写明 `protect` 和导入记录的 sha256，从不复用 R 的身份，也不是 R 搜索的普通续跑。
- **导入：** pod 先核对执行、数据和教师条件与 R 完全相同，再把 13 个导入轮写进 R-FL 自己的 journal。
- **回放与锚点：** `search.run` 按保护规则回放检查这 13 轮，然后在 R 的第 13 轮状态上重新计算 T11 的分数，必须与导入值**逐位相同**，第 14 轮才会开始。分叉后不再使用 R 的任何分数。
- **退路：** 导入被拒绝时不做任何复用，改做完整受约束重搜：490 次评估，约 258 分钟，预计 $5.18，上限 $9.07，同样在现有余额内（`results/fl_quote.json :: phase_a.full_research_alternative`）。

## 3. U-FL-16：映射与独立核验

**通用实现**
- `aadistill.initialization.planning.depth_selection.uniform_endpoint_kept(N, K)`：`s_i = 1 + round_half_up(i(N−2)/(K−2))`，`i = 0..K−3`，再加上 `0` 和 `N−1`。
- 全部用精确整数运算，恰为一半时进位，不用浮点，跨平台一致。
- 核心代码里没有任何层号、36、16 或实验名。

**核验**
- 36 → 16 的结果正好是冻结表：保留 `0,1,3,6,8,11,13,16,18,20,23,25,28,30,33,35`（1 起编号 `1,2,4,…,34,36`）。
- 每块执行次数为 `1,2,3,2,3,2,3,2,2,3,2,3,2,3,2,1`，共 36。
- 冻结表登记在 `configs/stages/stage-1/depth_margin_selection/fl_design.json`，只用于核对，不是推导的来源。
- 测试覆盖教师深度 2 至 80 的每个合法 K：始终首尾都在、有序、各组大小相差不超过 1，并用有理数独立参考实现交叉核对。也覆盖恰为一半的情况（7 选 6：`10/4 = 2.5` 进位为 3）。

**执行映射**
- 按 V3-MSE-R 的规则推导（`spans_from_kept_blocks` → `schedule_from_spans`）。
- 首块（T0）和末块（T35）各执行一次。
- 最长循环 3 次，并列的六个块是 B2、B4、B6、B9、B11、B13（教师层 3、8、13、20、25、30）。
- 递归配置 `recurrent_config_ufl.json` 已写入。

## 4. 两份初始化 checkpoint 的状态

**两份都尚未构建**，原因：
- 开发机上没有教师权重分片。
- R-FL 必须先在 GPU 上完成第 14–20 轮。
- 开发机上传约 0.72 MB/s，一份 4 GB 的初始化要约 1.5 小时，而且 relay 配额和训练共用。

两份初始化都放在阶段 A 会话里，用同一个生产者（`inits.build` → `frozen_mapping.keep_blocks`，教师块逐字复制）构建：

1. **先构建 U-FL-16。** 它只需要教师，不等待搜索。会话先写描述记录，再上传 relay，用全新下载核验，然后 handoff。
2. **核验每份初始化**（`fl_driver.tensor_check`）：
   - 每个张量与对应教师张量逐字节比较；
   - 首尾教师层原样保留；
   - config.json 必须与 R 的 16 块配置逐字节相同；
   - 参数量 2,003,851,776；
   - 重新加载后，在一条校准样本上的 logits 与“教师旁路掉被删层”比较（作为记录）。CPU 测试中二者逐位相同。
3. **接着做 R-FL 的搜索和构建**，流程与 U-FL-16 相同。

阶段 A 完成后，`v3_mse_fl.py init-records` / `plans` 在开发机上生成递归初始化记录（执行摘要 = 权重 sha256 与递归配置 sha256）和两份训练计划。生成过程会核对：执行身份；teacher → student → 逻辑层的完整映射；初始化记录与训练配置的绑定。

## 5. 两份训练计划与 V3-MSE-R 的逐字段差异

**设计文件** `configs/stages/stage-1/depth_recurrence/v3_mse_fl_training_design.json` 由 V3-MSE-R 已提交的训练设计派生，不重新生成 V3-MSE-R 的设计。逐叶比较结果在 `logs/stages/stage-1/depth_recurrence/results/v3_mse_fl_design_diff.json`：

- 每个变化的叶子都落在允许的键下，并写明原因，没有越界项。
- 允许的键：arms、schedules、unit_order、plans、seed_decision；监控 steps 增加 0；longest_block 诊断；finals 放置；relay 锁；comparator；analysis；execution（并行）；not_authorized；authorizes。
- 每个 arm 只有 `label`、`base`、`init`、`hidden_state` 的来源说明这几项不同。
- 以下完全相同（有测试）：隐藏状态项的配置（error、weight、rows、pairs）；训练的 recipe、data、seeds、changed_fields、memory、single_seed、durability；监控的两个固定 batch。

**训练计划**
- 两份计划在阶段 A 后由 `depth_merge.plan.derive` 推导，因为推导需要 COMPLETE 的初始化记录。
- 推导后再与 V3-MSE-R 的计划逐叶比较（`v3_mse_fl.plan_diff`）。允许的差异只有：arm、unit 名、run_name、student_path、out_dir、初始化身份、执行映射、执行文件来源、监控 steps。超出任何一项都拒绝写出计划。
- 执行映射由实际保留层动态推导：
  - 共享参数只登记一次；
  - 每个逻辑调用有自己的 KV Cache 条目；
  - 循环之间保留完整梯度，不 detach。
- 上述递归执行行为由现有测试覆盖：`tests/models/test_recurrent_depth.py` 中与展开参考模型逐位相同、梯度为各次调用之和、每个逻辑层的 cache；以及 `test_depth_recurrence.py` 中的真实映射测试。

## 6. 双模型并行执行

### 6.1 资源方案评估

| 项 | 方案 1：单个 pod，两张 L40S（推荐） | 方案 2：两个独立 pod，各一张 L40S |
|---|---|---|
| 治理规则 | 符合 P12.1“同一时间至多一个计费资源” | **违反** P12.1，需要改规则（维护者决定） |
| 预算预留 | 一个会话、一个上限覆盖两路，天然原子 | 两次签发各自读取同一余额，现有代码先读后用，不是原子的 |
| watchdog | 一个 pod、一个 watchdog，不可能误拆另一路 | 两个 watchdog 各管一个 pod，账户资源检查会把另一个 pod 当作未登记资源而拒绝 |
| relay 峰值 | pod 内文件锁串行化轮转：3 个保存点，约 59.5 GiB | 无法跨 pod 加锁：4 个保存点，约 80.0 GiB |
| 同步启动 | pod 内文件屏障，无网络依赖 | 需要开发机跨 pod 协调；先就绪的一侧等待期间持续计费 |
| 一侧失败 | 进程级失败互不影响；pod 级故障两侧同时中断 | 两侧完全独立 |
| 一侧提前完成 | 证据和 final 立即保全，但 GPU 不能单独释放，空转到另一侧结束（预计数十分钟，约 $1/h） | 可以单独释放 |
| 可用性（2026-12-14 09:54Z，只读） | 两卡 pod 当前**无库存显示** | 单卡 Low |
| 磁盘 | 一个 300 GB 容器盘 | 两个 150 GB |

**推荐方案 1。** 它不需要改任何治理规则，预算预留天然原子，relay 峰值低约 20 GiB，同步简单可靠。代价是两卡 pod 可能要等库存（获取窗口内等待不计费），以及 pod 级故障会同时影响两侧。

**选方案 2 需要的最小修改**（未实施，等维护者决定）：
1. P12.1 和 GPU skill 改为“经批准的并行组内，每个单元至多一个计费资源”；
2. `SE.session_spec` 的已登记资源纳入同组会话的 pod；
3. `mixed_governance.position` 对任何存活 pod 一律拒绝，需要改为把同组 pod 按其上限计入已承诺；
4. 一个配对授权在签发时一次性预留两路上限；
5. 由开发机协调跨 pod 屏障；
6. 两路 relay 轮转错开，或者各用独立 relay 仓库。

### 6.2 已实现的机制

- **配对会话：** `v3_mse_fl_train` 是 pair kind（`Variant.pair_kinds`）。
  - 不带 `--arm` 时，一个会话同时训练两路，每路一张卡；带 `--arm` 时只跑那一路，用于接续未完成的一侧。
  - 一份授权同时绑定两路的计划和初始化记录（`pair:<arm>:*`）；pod 上各子进程只接受授权中属于本 arm 的计划。
  - launch gate 要求每路一张 GPU（`--gpu-count 2`），容器盘 300 GB，relay 按配对峰值检查。
- **配对驱动 `depth_merge/pair_driver.py`：**
  - 每路一个**未修改的** `train_driver` 子进程，各有自己的 `CUDA_VISIBLE_DEVICES`、状态文件、证据目录、初始化、units、保存点、final 和评测。
  - 子进程标记以 `MARKER:ARM_<arm>=…` 转发，从不形成会话终止。
  - 只有在两路都结束时才写会话终止：都 ALL_DONE 才是 ALL_DONE，否则 RUN_FAILED；`pair.json` 记录每路的结果。
- **同步放行 `shared/pod/parallel_units.Barrier`：**
  - 屏障位置：每路在 READY 后（合同、引擎检查、初始化就位、注意力检查、数据与教师准入都完成）、**计算训练截止时间之前**到达屏障，所以等待不会让截止时间失效。
  - 放行：两路都到达后同时放行。
  - 中止：任一路在 READY 前结束，或最后一路在第一路就绪后 45 分钟内仍未到达，则两路都中止，谁也不训练。
  - 子进程自身另有超时，防止协调进程消失时无限等待。
  - 记录：两路的就绪时间、放行时间、各自看到放行的时间。第一个 optimizer step 的时间取训练日志中第 1 步的 memory probe 记录。
- **relay 锁 `parallel_units.relay_lock`：**
  - 每次保存点轮转（上传、验证下载、handoff、删除旧保存点）和每个 final 的写入都持有 pod 内同一把 `flock`。
  - 这样同一时刻最多一个过渡保存点，也不会有两次历史重写交错。
  - 未设置时是空操作，现有单路会话完全不变。

### 6.3 同步启动演练（$0，开发机）

`depth_merge/pair_rehearsal.py` 使用真实的 `pair_driver`、屏障、relay 锁和 `train_driver.start_barrier`，训练工作用替身代替。结果记录在 `results/pair_rehearsal.json`，全部符合设计：

| 场景 | 放行 | 结果 |
|---|---|---|
| 两路都就绪 | 是 | 两路分别在 GPU 0 / 1 上训练，首步时间差 0.0 s，轮转从不重叠，ALL_DONE，会话终止只写一次且在最后一行 |
| 一路在 READY 前失败 | 否 | 另一路不训练，RUN_FAILED |
| 一路在放行后失败 | 是 | 另一路继续并完成（ALL_DONE），会话 RUN_FAILED，失败一路的状态保留 |
| 一路提前完成 | 是 | 各自独立结束，各有结束时间 |
| 一路晚于超时到达 | 否 | 两路都中止，谁也不训练 |

真实 GPU、vLLM 两个引擎同时运行，以及两路同时写 20.9 GB 保存点时的磁盘争用，只能在阶段 B 的第一个会话中实测；会话的 start check 会拒绝放不下的训练窗口。

## 7. 并发隔离、存储与失败恢复

**隔离**
- 两路的运行 id 和 unit 名不同（`<arm>-s20260726`），relay 前缀 `durable/stage1_depth_recurrence/<arm>/<unit>/…`、pod 上的 init 与 units 目录、证据目录（`out/<arm>`）、`finals_<arm>.json` 都按 arm 分开。
- 授权只有一份，由一个会话持有。账本由一个会话记录，不存在两个进程同时写账本的竞争。
- 开发机上的 `relay_reclaim.json` 只由一个 launch 进程写。

**存储**（实时读取：relay 2026-12-14T10:02Z，已用 37.44 GiB，余量 **50.08 GiB**）：

| 项 | 需求 |
|---|---|
| 阶段 A：两份初始化 + 1 GiB 余量 | 8.47 GiB，放得下；之后余量 42.61 GiB |
| 阶段 B，单路（V3-MSE-R 实测） | 39.99 GiB |
| 阶段 B，两路，加锁 | **59.49 GiB**（两个稳定保存点 + 一个过渡保存点 + 余量） |
| 阶段 B，两路，不加锁 | 79.99 GiB |
| 阶段 B 缺口（加锁 / 不加锁） | **16.88 GiB** / 37.38 GiB |

- 结论：不能直接沿用单模型的容量判断；按本轮计算，阶段 B 在现有配额下放不下。
- 可按 AGENTS.md 2.5 退役的对象合计不足约 14 GiB。占用大头的是 R 的初始化、R 的 s20260801 final 和 V3-MSE-R 的 final（基线锚点，不得删除或迁移），以及 permanent controls、0.6B 规范初始化和安装用 wheelhouse。所以本轮没有删除任何东西。
- 需要维护者决定扩容 relay（至少 17 GiB，建议 20 GiB），或选择第 11 节列出的其他做法。会话的 launch gate 会实时重查 relay，放不下就拒绝。
- 容器盘：单 pod 300 GB。V3-MSE-R 单路用 150 GB，实测足够。
- 开发机：剩余 53 GB；两路证据上限 3 GiB。

**失败恢复**
- 放行后一路失败：
  - 该路以 RUN_FAILED 结束，最后一个已验证保存点留在 relay（训练非零退出时先完成一次轮转再停）；
  - 另一路照常完成；
  - 收尾逐路执行：完成的一路 finals 记录为 COMPLETE，失败的一路为 INCOMPLETE。
- 之后获准接续时，用 `--arm <失败的一路>` 开单卡会话，从该路已保全的证据和保存点续跑，不重复已完成的一路。单路接续上限 $35.68，同时受 kind 累计上限的剩余额度约束。
- 两路都失败：各自保留最后的保存点，可以再开配对会话，或逐路接续。
- 一侧提前完成：它的 final 和评测在完成时就由轮询保全；pod 在另一侧结束后统一拆除。

## 8. 预算与资源申请（`results/fl_quote.json`；proposal 在两个实验的 `plans/`）

**实时账本（2026-12-14T10:01Z，只读）**：Provider 已计费 $1,337.69，已承诺 $1,337.70，$1,350 上限下剩余 **$12.30**，余额 **$22.31**，没有 pod 或 volume。

| | 阶段 A（`dms_select_fl`，1 × L40S） | 阶段 B（`v3_mse_fl_train`，1 pod × 2 L40S） |
|---|---|---|
| 预计驱动时间（分钟） | 65.9 | 1,519.1 |
| 上限对应的驱动时间（分钟） | 98.9（1.5 倍） | 1,752.9 |
| 预计费用 | **$1.37** | **$56.59**（每路 $28.30） |
| 单次会话上限（launcher 实算） | **$2.96**（硬终止 155.8 分钟） | **$71.37**（硬终止 1,892.5 分钟，31.5 小时） |
| 累计上限 | $2.96 | $71.37（含单路接续） |
| 收尾预留 | $1.00 | $1.00 |
| 最高计费速率 | $1.11/h + 盘 | **$2.26/h**（2 × $1.11 + 300 GB 盘） |
| 预计并行墙钟 | 约 1.2 小时 | 约 25.5 小时 |
| 最慢可接受训练速度 | — | 每步 **9.66 s**（V3-MSE-R 实测有效 8.37 s，余量 15%） |
| 按现在的账本能否拨付 | **能** | 不能：需要提高上限 **≥ $61.44**，充值 **≥ $51.43** |

**依据**（实测 / 推导 / 假设分开）：
- **阶段 A 实测：** R 选择会话的建 pod 到 SETUP_DONE 5.97 分钟、教师加载 0.23 分钟、物化 1.24 分钟、初始化构建到上 relay 1.65 分钟；第 14–18 轮采用 R 同候选数轮次的实测耗时（21 至 17 个候选：567.8、522.3、478.9、436.5、396.7 s）。
- **阶段 A 推导：** 16 和 15 个候选的两轮按斜率外推（352.0、307.4 s）；分叉锚点按 2 个候选计。
- **阶段 A 假设：** 每份初始化另加 4 分钟（handoff 与两项核验）。
- **阶段 B 实测（V3-MSE-R）：** 建 pod 到 SETUP_DONE 7.57、SETUP_DONE 到开训 4.50、训练 1,353.13、final 2.30、评测思考 71.83 / 非思考 10.73 分钟。
- **阶段 B 假设：**
  - 双卡争用使训练慢 5%（计入预计值），上限按实测训练的 1.15 倍；
  - 两个引擎检查同时进行慢 20%；
  - 屏障等待预计 5 分钟，上限 15 分钟。
- **阶段 B 推导：** 两个 final 的写入串行（2 × 实测 2.30 分钟）；step-0 监控节点按 V3 实测节点耗时 38.5–39.9 s 计 0.67 分钟。
- **价格：** 最近两个会话实测每卡 $1.09/h；上限按授权价 $1.11/h 计。
- **原子预留：** 两路在一个会话里，只有一个上限，签发和启动只读取一次余额；单路接续的上限受 kind 累计上限约束（`attempt_budget.available_cap`）。
- **本轮缺额：** 完成两个阶段，项目上限至少还要提高约 $61.44，余额至少还要补约 $51.43（各已含 $1 预留，不含任何缓冲）。另外 relay 存储至少还要 17 GiB（第 7 节）。

## 9. 训练诊断准备

- **监控节点**：0、100、1212、3636、6060、8484、9701。
  - 第 0 步在本次运行中实测：读取未训练权重，在第一次更新之前进行，续跑时不重复（核心 `train.py` 的观测性改动；有测试证明训练逐位不受影响）。
  - 不复用 V3-MSE-R 的第 0 步。
  - 两个固定 batch 与 V3-MSE-R 相同。
- **训练器本来就记录的内容：**
  - 每个逻辑层的完整验证 MSE；
  - 固定探针的相对平方误差、余弦、学生/教师范数比；
  - 每个参数块的梯度（按块正则）与辅助梯度占比；
  - CE、KD、MSE 与总损失曲线；
  - 速度、显存和执行 token。
- **由映射推导的内容：** 每个参数块的调用次数（`schedules.<base>.calls`）、每次循环执行对应的逻辑层（探针逐层）。
- **最长循环块**由各自的映射推导（`schedules.<base>.longest`，并列的都列出），不再默认是 B14 九次。
- **首尾专项、每个验证节点的逐层排名与 Top 10**：设计中已登记（`diagnostics.longest_block`）。分析脚本在训练完成后按 V3-MSE-R 结果脚本的方式编写。V3-MSE-R 结果脚本里的 `block14()` 只服务于已冻结的结果，没有改动。
- **评测**：沿用 eval-set-1 完整协议（两种模式、570 题、任务族、终止、逐题转换、配对 bootstrap、解码、KV Cache 与全部能力单元）。

## 10. 验证

整轮实现完成后跑了一次收敛验证，失败项只重跑失败测试及其相邻范围：

| 套件 | 范围 | 通过 / 失败 / 跳过 |
|---|---|---|
| 核心全量 | `pytest`（`tests/`），含架构测试 | 4,375 / 1 / 50。唯一失败是新的 `parallel_units.py` 未登记在 `docs/shared/POD_SCRIPTS.md`，已补登并重跑通过。跳过的 50 项都是对历史启动器不适用的参数化，与前几轮相同 |
| 当前实验：depth_recurrence | 含 `test_v3_mse_fl.py`（7） | 141 / 0 / 0 |
| 当前实验：depth_margin_selection | 含 `test_fl_selection.py`（12） | 121 / 0 / 0 |
| 当前实验：depth_merge | 含 `test_pair_session.py`（10）；1 项锁定 study kinds 的测试按新增 pair kind 更新后通过 | 53 / 0 / 0 |
| 共享脚本 | 含 `test_parallel_units.py`（8） | 399 / 0 / 0 |
| 修复后重跑 | `tests/docs/test_repository_structure.py`、`tests/models/test_recurrent_depth.py`（含新增的均匀映射与错误映射测试）、depth_merge | 81 / 0 / 0 |
| 干净 bundle 副本（只含 Git 已跟踪文件，等同 pod 上拿到的内容） | 本轮全部新增测试与相关核心测试；`dms_select_fl` 的绑定记录 | 86 / 0 / 1：跳过的一项需要开发机本地的校准条目，与 R 的选择测试做法相同。按 pod 的方式把校准资产放到位后，副本中计算出的 11 个绑定记录与开发机完全一致 |
| 历史实验套件 | 本轮未改动其代码，未重跑 | — |

以上测试都在临时目录或内存中运行，不写任何真实授权、运行记录或模型保留记录。U-FL 递归初始化记录的测试会断言 `inits/` 目录前后不变。

## 11. 未完成事项与需要维护者决定的问题

**需要决定**
1. **阶段 A 授权**：一张 L40S，上限 $2.96（导入被拒时的完整重搜上限 $9.07），按现有账本可以拨付。
2. **阶段 B**：
   - 资源方案：推荐方案 1（单 pod 双卡）。选方案 2 需要先修改第 6.1 节列出的治理规则。
   - 预算：项目上限至少再提高 $61.44，余额至少再充值 $51.43。
   - relay 存储：至少再扩 17 GiB。备选做法有两个，都需要决定：
     - 其中一路的保存点只留在 pod 容器盘上（耐久性降低）；
     - 从开发机拉取一路的保存点。开发机剩余 53 GB，正好放得下一路的双保存点轮转；这是新的传输路径，未实现。
3. **可用性**：两卡 L40S pod 当前无库存显示，可能需要等待。是否接受等待，或允许其他数据中心组合，由你们决定。

**真实阻塞**
- 两份初始化需要阶段 A 的 GPU；R-FL 的映射、递归配置、初始化记录和训练计划都要等它。U-FL 的映射和配置现在已完成。
- 阶段 B 受预算和存储阻塞。

**未做**：普通恢复训练、V1 Merge、R-FL-Mix、V3-MSE-Mix、Cosine / Delta 损失、循环感知搜索、19 层实验、第二个种子、重训或重评 R 与 V3-MSE-R、任何 V2 工作、充值或提高上限、删除或迁移模型资产、关闭 Stage 1。

## 12. 记录与复现

| 内容 | 位置 |
|---|---|
| 核心 | `src/aadistill/initialization/planning/depth_selection.py`；`src/aadistill/training/train.py`（step 0） |
| 阶段 A | `scripts/stages/stage-1/depth_margin_selection/{inherit,fl_driver}.py`；`configs/stages/stage-1/depth_margin_selection/fl_design.json`；导入记录 `logs/stages/stage-1/depth_margin_selection/fl/inherited_rounds_real_fl.json`；proposal `logs/stages/stage-1/depth_margin_selection/plans/proposal_dms_select_fl.json` |
| 阶段 B | `scripts/stages/stage-1/depth_recurrence/{v3_mse_fl,fl_quote}.py`；`configs/stages/stage-1/depth_recurrence/{v3_mse_fl_training_design,execution_v3_mse_fl,recurrent_config_ufl}.json`；proposal `logs/stages/stage-1/depth_recurrence/plans/proposal_v3_mse_fl_train.json` |
| 并行 | `scripts/stages/stage-1/depth_merge/{pair_driver,pair_rehearsal}.py`；`scripts/shared/pod/parallel_units.py`；`depth_merge/session.py`（pair 分支） |
| 结果 | `logs/stages/stage-1/depth_recurrence/results/{v3_mse_fl_design_diff,pair_rehearsal,fl_quote,l40s_offer_2026-12-14T0954Z}.json` |

```text
PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_margin_selection/inherit.py --write
PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_recurrence/v3_mse_fl.py {configs|design|diff} --write
PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_merge/pair_rehearsal.py --write
PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_recurrence/fl_quote.py --live --write
# 阶段 A 之后
PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_recurrence/v3_mse_fl.py {configs|design|diff|init-records|plans} --write
```
