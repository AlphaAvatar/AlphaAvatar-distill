# FL-Next（后一保留层补位）：V3-MSE-R-FL-Next 与 V3-MSE-U-FL-Next 的训练前准备

**状态（2026-12-18 UTC）：PREPARED，$0，可审核。没有签发、发行或运行任何付费会话。**

- **依据**：维护者 2026-12-18 简报。
- **启动条件**：本轮的双路训练（`v3_mse_fl_next_train`）只在三件事都落实后才能发行：
  1. U-FL-Merge 完成训练、两种模式评测和收尾；
  2. 本方案审核通过；
  3. 充值和新的预算授权到位。
- **执行环境**：本轮在单独的 git worktree 中准备。正在运行的 U-FL-Merge 的冻结设计、训练计划、证据、运行目录和 pod 都没有被修改或借用（第 6 节）。

本文件是本轮唯一的主报告。

## 0. 摘要

**研究问题（冻结）**：以下条件都不变：
- 保留教师层集合；
- 未训练初始化权重；
- 总逻辑深度（36）；
- 循环 + MSE 的恢复配方。

在此前提下，把被删逻辑位置由"前一个保留层"补位改为"后一个保留层"补位，能否改善恢复稳定性、最终推理表现或生成行为？这种变化在 R-FL 与 U-FL 两种选层下是否一致？单 seed、探索性，不预设后一层必胜。

**两组新臂**：

| 新臂 | 代码名 | base | 原对照臂（复用封存结果） |
| --- | --- | --- | --- |
| V3-MSE-R-FL-Next | `depth_loop_rfl_next_mse` | `RFLN` | V3-MSE-R-FL（`depth_loop_rfl_mse`） |
| V3-MSE-U-FL-Next | `depth_loop_ufl_next_mse` | `UFLN` | V3-MSE-U-FL（`depth_loop_ufl_mse`） |

**已完成（全部 $0）**：

- **核心**：新增函数 `layer_merge.spans_to_next_kept_block`，配置驱动，不含层号、模型名或实验名。
- **实例模块** `fl_next.py`：
  - 映射与边界核对；
  - 两份循环配置；
  - 执行设置；
  - 两份初始化执行记录；
  - 训练设计及其逐字段差异；
  - 两份实际训练计划，各自与原臂计划做逐叶差异；
  - 报价、存储方案、提案。
- **启动器接入**：新增双路 kind `v3_mse_fl_next_train`，复用 FL 轮已验证的双路流程。
- **定向验证**：22 个新测试，另有核心测试和受影响的既有测试（第 5 节）。

**关键事实**：

- **边界核对**：简报的 4 项全部成立。
  - R-FL：T0 由 2 次变 1 次，T6 由 4 次变 1 次。
  - U-FL：T6 由 2 次变 3 次，T35 由 1 次变 2 次。
- **权重与身份**：两臂的 `model.safetensors` 与原臂逐字节相同，relay 副本是同一个物理对象，因此不上传任何东西。新配置只有 `layer_to_block` 不同，所以执行身份（权重 + 配置）不同。
- **训练计划**：各与原臂计划比较 584 个叶子，变化 67 个，全部在声明字段内。权重、relay 副本、配方、MSE pairs（逻辑位置 p 对教师第 p 层）、监控、数据、评测和执行设置全部相等。

**预算（第 7 节）**：

- 预计 **$55.43**。依据是 FL 双路会话实测的 1,479.8 计费分钟，按 $2.22/h、200 GB Container Disk 计。
- 单次及累计上限 **$72.8696**。
- 收尾预留 **$1.00**。
- Merge 收尾后，项目额度剩余约 $42.80（Merge 按预计）或 $32.14（Merge 按上限）。缺口为 $31.07 或 $41.73。
- **建议充值 $45，项目上限 $1,465 → $1,510。**

**存储（第 8 节）**：

- **relay**：Merge 收尾后，按既有门槛释放 23.23 GiB，届时余量 46.96 GiB。双路峰值需要 59.49 GiB，**缺 12.53 GiB**。
- **建议**：把两个 FL final（受保护，共 14.93 GiB）经已验证的迁移移到开发机，relay 余量随之为 2.40 GiB。这需要维护者批准。
- **开发机**：保留 Merge final 外加两个 final 后，在证据上限计算下剩 1.60 GiB，低于 2 GiB 预留。只能保留"FL final 或新 final"其中一对，另一对留在 relay。

## 1. 科学定位与固定条件

- **唯一变化**：哪一个保留层的参数块补位被删除的逻辑位置。
- **不变项**：每臂的 16 个保留教师层及其未训练权重（与原臂逐字节相同），以及总逻辑深度 36 和参数块数 16。
- **配方**：沿用 FL 训练设计，逐叶相等。
  - 损失：0.25 CE + KD + 2.5 MSE（`relative_squared_error_v1`，KD 行，全部 36 个逻辑层）。
  - 训练条件：seed 20260726；9,701 步；数据及顺序、batch、packing、截断、普通因果注意力。
  - 优化与精度：优化器、学习率调度、精度、可训练参数。
  - 记录与评测：保存点、验证、只读梯度监控（第 0 步在运行中实测）、state probe，以及两种模式的 eval-set-1。
- **隐藏状态监督**：第 p 次逻辑执行的输出，监督教师第 p 层的输出（`pairs [[p, p]]`）。不随参数块的来源改为 anchor 层；位置选择、归一化和聚合不变。
- **KV cache 与梯度**：每个逻辑层有独立的 KV cache，不增加循环间 detach。
- **初始化**：新臂从各自原臂的未训练选择 init 出发，不从已训练 final 接着训练。
- **对照**：原臂的封存训练与评测直接复用，不重训、不重评。
- **U-FL-Merge**：保持自己的冻结设计，不改为后一层补位。
- **首尾保护**：在本实验中只表示首尾教师层的权重仍被保留。不附加"首尾只执行一次"的例外规则。U-FL-Next 的 T35 因此执行 2 次。

## 2. 精确映射

层号从 0 开始。设保留集合为 K：

- 前一层补位：`a_prev(p) = max{k ∈ K : k ≤ p}`（原臂）。
- 后一层补位：`a_next(p) = min{k ∈ K : k ≥ p}`（新臂）。

`layer_to_block[p]` 是 `a_next(p)` 在原保留集合中的参数块编号。保留位置 k 仍运行自己的块（`a_next(k) = k`）。

**实现路径**：

```
layer_merge.spans_to_next_kept_block(36, K) -> recurrent_depth.schedule_from_spans
```

span j 以 K[j] 结尾，块 j 在其 span 的每个位置连续执行一次。

**不采用的方案**：保留旧 span，只把块的初始化从 span 首层换成末层。`mapping_problems` 会拒绝这种映射，测试里也作为变体专门检查了一遍。

**参数块来源教师层与承担的逻辑位置是两件事，分开记录**：

- 来源：块 j 持有 K[j] 的权重，不变。
- 位置：块 j 承担的逻辑位置就是它的 span，会变化。
- 在后一层补位下，来源是 span 的**最后**一个成员。

记录中 `block_source_teacher_layer` 取自 K，从不取 `spans[j][0]`。

### 2.1 R-FL：保留 0, 2, 3, 5, 6, 10, 13, 14, 15, 16, 17, 19, 25, 33, 34, 35

| 参数块 | 来源教师层 | 原逻辑位置（前一层补位） | 新逻辑位置（后一层补位） | 执行次数 前→后 |
| --- | --- | --- | --- | --- |
| 0 | T0 | 0–1 | 0 | 2 → 1 |
| 1 | T2 | 2 | 1–2 | 1 → 2 |
| 2 | T3 | 3–4 | 3 | 2 → 1 |
| 3 | T5 | 5 | 4–5 | 1 → 2 |
| 4 | T6 | 6–9 | 6 | 4 → 1 |
| 5 | T10 | 10–12 | 7–10 | 3 → 4 |
| 6 | T13 | 13 | 11–13 | 1 → 3 |
| 7 | T14 | 14 | 14 | 1 → 1 |
| 8 | T15 | 15 | 15 | 1 → 1 |
| 9 | T16 | 16 | 16 | 1 → 1 |
| 10 | T17 | 17–18 | 17 | 2 → 1 |
| 11 | T19 | 19–24 | 18–19 | 6 → 2 |
| 12 | T25 | 25–32 | 20–25 | 8 → 6 |
| 13 | T33 | 33 | 26–33 | 1 → 8 |
| 14 | T34 | 34 | 34 | 1 → 1 |
| 15 | T35 | 35 | 35 | 1 → 1 |

- 新 `layer_to_block`：`[0, 1, 1, 2, 3, 3, 4, 5, 5, 5, 5, 6, 6, 6, 7, 8, 9, 10, 11, 11, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 14, 15]`。
- 最长块：原为 T25 执行 8 次；现为 **T33 执行 8 次**（逻辑位置 26–33）。
- 首尾：第一个逻辑层为 T0，执行 1 次；最后一个为 T35，执行 1 次。

### 2.2 U-FL：保留 0, 1, 3, 6, 8, 11, 13, 16, 18, 20, 23, 25, 28, 30, 33, 35

| 参数块 | 来源教师层 | 原逻辑位置（前一层补位） | 新逻辑位置（后一层补位） | 执行次数 前→后 |
| --- | --- | --- | --- | --- |
| 0 | T0 | 0 | 0 | 1 → 1 |
| 1 | T1 | 1–2 | 1 | 2 → 1 |
| 2 | T3 | 3–5 | 2–3 | 3 → 2 |
| 3 | T6 | 6–7 | 4–6 | 2 → 3 |
| 4 | T8 | 8–10 | 7–8 | 3 → 2 |
| 5 | T11 | 11–12 | 9–11 | 2 → 3 |
| 6 | T13 | 13–15 | 12–13 | 3 → 2 |
| 7 | T16 | 16–17 | 14–16 | 2 → 3 |
| 8 | T18 | 18–19 | 17–18 | 2 → 2 |
| 9 | T20 | 20–22 | 19–20 | 3 → 2 |
| 10 | T23 | 23–24 | 21–23 | 2 → 3 |
| 11 | T25 | 25–27 | 24–25 | 3 → 2 |
| 12 | T28 | 28–29 | 26–28 | 2 → 3 |
| 13 | T30 | 30–32 | 29–30 | 3 → 2 |
| 14 | T33 | 33–34 | 31–33 | 2 → 3 |
| 15 | T35 | 35 | 34–35 | 1 → 2 |

- 新 `layer_to_block`：`[0, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 5, 6, 6, 7, 7, 7, 8, 8, 9, 9, 10, 10, 10, 11, 11, 12, 12, 12, 13, 13, 14, 14, 14, 15, 15]`。
- 最长块：6 个块各执行 3 次（T6、T11、T16、T23、T28、T33）。
- 首尾：T0 执行 1 次，T35 执行 2 次。

两组映射中，20 个被删位置全部换了块，16 个保留位置都不变。逐位置的前后执行层、核对结果和下列旧代码清单见 `logs/stages/stage-1/depth_recurrence/results/fl_next_mapping.json`。

### 2.3 简报的边界核对（只用于核对，不用于推导）

| 核对 | 前一层补位 | 后一层补位 | 是否成立 |
| --- | --- | --- | --- |
| R-FL 的 T6 | 4 | 1 | 成立 |
| U-FL 的 T6 | 2 | 3 | 成立 |
| U-FL 的 T35 | 1 | 2 | 成立 |
| R-FL 的 T0 | 2 | 1 | 成立 |

### 2.4 按 span 起点推导 anchor 的现有代码

下列读取方把 span 的第一个成员当作块的教师层。这对前一层补位正确，对后一层补位错误：

- `v3_mse.py :: schedule`：`table_1based`、`longest_block`，以及梯度报告的 `teacher_layer_1based`（`sch["spans"][b][0]`）。
- `v3_mse_fl.py :: schedule`：`table_1based`、`endpoints`，以及 `longest`。
- `fl_result.py`：映射的 `blocks`、`teacher_layer_executed_at`、`endpoints`。
- `depth_merge/build_driver.py`：merge 构建的 anchor（`s[0]`；只属于 DMR1-M）。

本轮从不调用这些读取方。

- **测试实证**：`test_the_span_start_readers_would_misreport_these_spans` 显示，`v3_mse_fl.longest` 对 R-FL-Next 的最长块会报告教师层 T26，真实来源是 T33；同一函数对原映射则是正确的。
- **训练链本身不依赖 anchor**：
  - 核心模型、vLLM 适配器和引擎检查的展开对照，都只读 `layer_to_block`。
  - MSE 只读 `pairs`。
  - pod 上的 `stage_init` 只写计划中的配置文本。
- **结果推导**：本轮训练后的结果推导必须从初始化记录的 `block_source_teacher_layer` 取来源，不能复用上面这些读取方。

## 3. 复用的权重身份与初始化执行记录

| | R-FL-Next（`inits/RFLN`） | U-FL-Next（`inits/UFLN`） |
| --- | --- | --- |
| `model.safetensors` sha256 | `e5f9947a…`（= R-FL 原臂 = 选择 init） | `22dffb40…`（= U-FL 原臂 = 选择 init） |
| relay 副本 | `durable/stage1_depth_margin_selection/depth_margin_real_fl/init/f3775e4a4c4d8e18`（与原臂同一对象） | `…/depth_uniform_fl/init/0e56ba04a21d7a50`（同一对象） |
| 循环配置 | `recurrent_config_rfl_next.json`（`1d9ee475…`） | `recurrent_config_ufl_next.json`（`cc040f4b…`） |
| 执行身份（权重 + 配置） | `69f69680…`（原臂 `a1c0a148…`） | `6055ec33…`（原臂 `3353d2f4…`） |
| 记录 sha256 | `0338f6d2…` | `ee6fd16c…` |

- **记录结构**：初始化执行记录沿用 `depth_recurrence.schedule` 的 schema，内容是原臂记录，只替换臂、base、映射、配置和身份。
- **新增字段**：
  - `same_weights_as`：原臂记录、摘要、权重 sha256 和 relay 前缀。
  - `execution.fill = "next"`。
  - `block_source_teacher_layer` 和 `block_logical_positions`。
- **配置差异**：两份配置相对原臂只有 `layer_to_block` 不同（测试逐键核对）。
- **导入方式**：本轮导入的 20 个封存记录（原臂 init、选择 init 及其检查、配置、计划、执行文件、结果、final 记录、FL 报价与提案）都在 `fl_next_design.json :: imports` 中按 sha256 固定，读取时逐一核对。

## 4. 训练设计与实际训练计划

**训练设计**：`configs/stages/stage-1/depth_recurrence/fl_next_training_design.json`（`c583a728…`），由 FL 训练设计生成。

- 1,351 个变化叶子都在 14 个允许的顶层键内：schema、status、derived_from_fl、round、arms、unit_order、plans、seed_decision、schedules、phase_2_finals、comparator、analysis、not_authorized、authorizes。
- 每臂条目相对原臂只改 `label`、`base`、`init`（`results/fl_next_design_diff.json`）。
- 配方、MSE、监控、保存点、评测、执行设置和双路 `execution` 原样保留。

**实际训练计划**：

- R-FL-Next：`plans/training_plan_depth_loop_rfl_next_mse.json`（`b4c341ec…`）。
- U-FL-Next：`plans/training_plan_depth_loop_ufl_next_mse.json`（`44ae15a1…`）。
- 两份都由 `depth_merge/plan.py` 从各自的初始化执行记录推导，不含占位符。

**与原臂计划的逐叶差异**（`results/fl_next_plan_diff.json`）：

- **比较基准**：原臂已提交的计划（按 sha256 固定）。
- **展开方式**：两边按 `plan_diff` 展开为叶子。一侧缺失的叶子记作 `<absent>`，不当作 null。
- **结果**：各比较 584 个叶子，变化 67 个，全部在声明字段内，每个都附有原因。

**变化的类别**：

- 臂与单元名称（arm、unit_order、unit、run_name、out_dir、student_path）。
- 训练设计 sha256，init 记录的路径、sha256 和执行身份。
- 推导检查（以新单元名记录）。
- 引擎检查记录路径（每臂自己跑）。
- 执行文件路径与 sha256：条目内容与原臂相同，放在新文件 `execution_fl_next.json` 中，因为原文件已被 FL 计划按 sha256 绑定。
- seed 决定中的臂名与 kind。
- 20 个 `layer_to_block` 叶子，以及循环配置的路径、sha256 和文本。

**明确要求相等、并逐项检查的子树**：

- 权重 sha256 与 relay 副本；
- loss，包括 `hidden_state.pairs = [[p, p]]`、权重 2.5、error 和 rows；
- 优化器、调度、数据、batch、seed、梯度监控、state probe；
- `root_layer_of_layer`、逻辑层数与参数块数；
- 评测协议、checkpoint 策略、执行环境。

## 5. 定向验证（开发机 CPU、小模型与替身；不写真实记录）

**新测试**：`scripts/stages/stage-1/depth_recurrence/tests/test_fl_next.py`，22 个，全部通过。逐项对应简报第 5 节的要求：

- **映射覆盖**：每臂 36 个位置全部覆盖，16 个块都执行，执行次数合计 36；每个位置的块持有 `a_next(p)`；保留位置运行自己的块；来源等于 span 末成员等于 K；20 个被删位置全部改变。
- **边界核对**：4 项与简报一致。
- **错误映射会被发现**：前一层补位映射，以及"旧 span + 初始化改为末层"，都被 `mapping_problems` 拒绝。
- **span 起点读取方**：会把新映射的来源报错（测试实证），对原映射则正确。
- **权重不变**：init 记录的权重 sha256 等于原臂 init，也等于选择 init；relay 副本是同一对象；执行身份不同且等于 `execution_digest(权重, 配置)`；配置只有 `layer_to_block` 不同；记录通过链路的 `schedule.init_record_problems`。
- **MSE 目标逐位置对应**：
  - 用训练器自己的路径：`capture_layer_outputs`、`{s: got[t] for s, t in pairs}`、`HiddenSupervision`。
  - 在简报示例上验证（7 层教师，保留 T0、T3、T6）：逻辑位置 p 的目标是教师第 p 层；保留位置 0 的误差恰为 0；被删位置的误差大于 0。
  - 若改用来源层做目标，每个被删位置的目标都会不同。
  - 计划中的 pairs 是 `[[p, p]]`，与原臂相同。把一个被删位置的 pair 改成来源层，会被差异检查识别。
- **共享权重与逐逻辑层 cache**：
  - 5 个块只注册一次；10 个逻辑层各有自己的 cache 条目，共享同一块的逻辑层 key 互不相同。
  - 增量解码等于整段前向。
  - 与独立副本展开模型（引擎检查的对照）的 logits 与生成逐位相等。
  - 共享块的梯度等于各次调用梯度之和（无 detach）。
- **保存、重载与 pod 执行入口一致**：
  - pod 上的 `train_driver.stage_init` 走"已在 pod 上"的分支，把计划的循环配置文本写到 16 块替身 base 上，权重文件逐字节不变。
  - `AutoModelForCausalLM` 重载得到 `RecurrentDepthForCausalLM`，`layer_to_block` 等于计划的映射，每个块的权重等于 base 第 j 层。
  - 真实计划中的配置文本等于提交的配置文件，其身份等于 `execution_digest`。
- **训练计划差异**：只有已声明的变化；误改 MSE 权重或某个 pair 会被识别。
- **两路不串用**：
  - 两臂的计划、init 记录、单元名、输出目录、引擎检查记录、final 留存记录各自独立。
  - 两个新执行身份与两个原臂身份互不相同（共 4 个）。
- **独立引擎检查**：两个新映射各自 `mode: run`，各有自己的记录路径。FL 会话封存的 PASS 对原臂计划成立，对新计划被拒绝；即使把它的 arm、unit 和 init 记录字段改成新臂的，仍因执行身份不同被拒绝。真实 GPU 引擎检查安排在各自获授权的训练会话中，通过后才训练。
- **存储与资金算术**（替身读数）：每个字节只计一次；Merge 只计一次；建议额按 $5 向上取整。
- **启动器**：本 kind 的 Container Disk 为 200 GB；单臂接续为 150 GB；FL 双路 kind 仍为 300 GB。
- **脚本入口**：CLI 以包模块方式运行（`runpy`，`__main__`），`check` 通过。

**核心与受影响的既有测试**（只跑受影响部分，不跑核心全量，不做独立付费探针）：

- `tests/initialization/test_layer_merge.py`：22 个通过，含新的 6 个 span 测试。
- `tests/architecture/test_cuda_surface_preserved.py`：96 个通过。本轮在其中声明了 `layer_merge.py` 的新函数。
- `scripts/stages/stage-1/depth_recurrence/tests`、`depth_merge/tests/test_depth_merge.py`、`test_pair_session.py`、`test_split.py`：结果见第 12 节。
- **变异检查**：把核心函数改为返回前一层补位的 span，有 13 个测试失败；恢复后全部通过。

**U-FL-Merge 未受影响**：在主工作区与本 worktree 中，`ufl_merge_train` 的发行条件哈希相同（`54f81f31…`，17 项），冻结计划在两边都能逐字节重新推导。

## 6. 双路执行设计与启动器接入

**执行设计**：完全复用 FL 轮已验证的双路会话。

- 一个 pod、两张 L40S，每臂一个训练进程，固定到自己的 GPU。
- 一个起跑 barrier：两臂都 READY 后同时放行。
- 共享 relay 锁：任一时刻最多一个过渡保存点。
- 每臂有各自的保存点轮转、final、两种模式评测和收尾记录。
- 一臂失败不影响另一臂；之后的 attempt 只接续未完成的臂（`--arm`）。

本轮只有两臂，不与 U-FL-Merge 重叠，也不设计三单元并行。

**启动器接入**（`depth_recurrence/launch.py`）：

- kind `v3_mse_fl_next_train`，在 `train_kinds` 和 `pair_kinds` 中都有注册。
- 身份文件：两份设计、执行文件、FL 训练设计、两份新循环配置、base 配置、FL 选择设计。
- 脚本 `fl_next.py` 纳入 harness 身份。
- `pair_disk_gb = 200`（第 8.4 节）。

**链路登记**：

- `depth_merge/common.py`：ARMS 两项，`FL_NEXT_DESIGN`。
- `depth_merge/plan.py`：执行文件。
- `depth_recurrence/schedule.py`：base `RFLN`、`UFLN`，派生交给 `fl_next`。

**共享代码的唯一改动**：`depth_merge/session.py` 的 `Variant` 新增可选的 `pair_disk_gb`，默认为空。双路 kind 若登记了值，就以它作为整台 pod 的 Container Disk；未登记的 kind 不变（FL 双路仍为 300 GB）。

**引擎检查**：每臂在自己的会话中、训练前运行（`mode: run`，记录路径各自独立）。结果不成立时，该会话不训练任何东西（RUN_FAILED），收集证据并删除 pod。

## 7. 报价与资金

**报价**：`results/fl_next_quote.json`，提案 `plans/proposal_v3_mse_fl_next_train.json`。数值标签：实测 = 读自已提交记录；推导 = 对实测值的算术；假设 = 无实测、已注明。

**实测依据**：FL 双路会话 `v3_mse_fl_train_20261215_153450`，工作量相同：两个 16 块、36 逻辑层的训练，两次引擎检查，两个 final，四次评测。

- 计费 1,479.81 分钟，实际 $54.7794（$2.18/h，300 GB）。
- 较慢一臂的分项：setup 7.83 分钟；setup 到起训 5.52 分钟（含引擎检查 5.0 分钟）；训练 1,362.33 分钟（每步 8.426 秒）；final 落盘 1.75 分钟；思考模式评测 86.43 分钟；非思考模式评测 11.75 分钟。

**本轮条款**：沿用 FL 轮的 attempt 规则与界限因子，改用 FL 双路的实测项。

| 项 | 值 |
| --- | --- |
| 预计费用 | **$55.43**（1,479.81 分钟 × ($2.22/h + 200 GB 盘)）；若按 FL 实际价 $2.18/h 为 $54.44；每臂约 $27.71 |
| driver 分钟上界 | 1,802.1（训练前 64.9 + 训练窗口 1,571.1 + 训练后 166.1）；单元期限 26.18 h（最慢可容每步 9.686 秒） |
| 单次及累计上限 | **$72.8696**（启动器自己的计价：硬终止 1,944.2 分钟，$71.9818 GPU + $0.8877 盘），覆盖所有 attempt |
| 单臂接续上限 | $36.0138（1 张 L40S，150 GB，1,769.6 分钟），且不超过累计上限剩余部分 |
| 收尾预留 | $1.00 |
| 对照：FL 轮授权 | 1,768.1 分钟、$71.9681（300 GB）；实际 $54.7794 |

**资金区分**（只读读取，2026-12-18T18:58Z）：

- **项目**：上限 $1,465；已提交 $1,403.188；剩余 $61.812；余额 $62.19。
- **U-FL-Merge 已发生**：会话已运行 7.2 h，约 $8.00（这部分已包含在上面的已提交额中）。
- **U-FL-Merge 未发生**：到预计 $27.34 还有约 $19.34；到上限 $38.00 还有约 $30.00。
- **U-FL-Merge 预留**：$1.00，收尾时释放，不计入下面的剩余。

**本轮需要**：上限 + 预留 = **$73.8696**，须同时落在项目剩余和余额之内。

| Merge 收尾后的情形 | Merge 花费 | 项目剩余 | 缺口 |
| --- | --- | --- | --- |
| Merge 按预计 | $27.34 | $42.80 | $31.07 |
| Merge 按其上限 | $38.00 | $32.14 | $41.73 |

**建议**：

- 充值 **$45**，同时把项目上限提高 **$45**（$1,465 → **$1,510**），按最坏情形（Merge 用满上限）覆盖并向上取整到 $5。
- 余额与项目剩余相差不到 $0.01，所以两者用同一个数。
- Merge 收尾后，用其实际费用重算一次，再定最终额度。

**资金在发行前是待满足条件，不影响 $0 准备**。新费用和项目上限由维护者审核后授权。

## 8. 存储方案

**读取时间**：2026-12-18T18:59Z（relay 用 LFS 列表加余量二分，只读；开发机用 `shutil.disk_usage`）。发行前会在 Merge 收尾后重新读取。

### 8.1 relay

- 容量 87.52 GiB，当前已用 63.66 GiB，余量 23.86 GiB。
- 其中 U-FL-Merge 的对象共 23.23 GiB：当前保存点 19.50 GiB、init 3.73 GiB、统计文件 4 MB。它的 final（7.47 GiB）在训练结束时才出现。
- **本轮准备不动 Merge 的任何 relay 对象，也不占用它保存点持久化需要的空间。**

**Merge 成功收尾后，按既有门槛可释放 23.23 GiB**：

- **保存点**：final 落盘后由轮转删除。
- **init 的 relay 副本**：`relocate_dms_option_a.py --ufl-merge init --retire`，门槛 `training_closed_out`（开发机副本已校验）。
- **final 的 relay 副本**：开发机副本校验通过、且 COMPLETE 收尾显示两种模式都已评测后，用 `--ufl-merge final RUN --retire` 删除。

**届时仍须保留**：统计文件，以及收尾归档（≤ 128 MiB）。

**Merge 收尾后的 relay**：已用约 40.55 GiB，余量 **46.96 GiB**。

**双路需求**：59.49 GiB（`session.pair_relay_need`，与 FL 轮相同）。

- 构成：两臂各一个已结算保存点，加一个轮转中的保存点，共 58.49 GiB（每个对象按准入大小计），再加 1 GiB 余量。
- 两个 final 同时在 relay 时为 53.93 GiB，小于上述峰值。
- 两臂的 init 已在 relay 上（原臂选择 init 的同一对象），不需要新上传。

**缺口：12.53 GiB。**

| 选项 | 释放 | 双路峰值后余量 | 说明 |
| --- | --- | --- | --- |
| **建议**：把两个 FL final（R-FL、U-FL，受保护）经已验证的迁移移到开发机 | 14.93 GiB | **2.40 GiB** | 已有工具流程：拉取、重新哈希、结构检查、留存记录，再删 relay 副本。只改位置，不改字节与身份（AGENTS.md 2.5）。本轮没有 pod 读取它们（它们的封存结果是对照）。**需要维护者批准**（简报没有授权迁移受保护权重） |
| 不考虑 | — | — | 购买 HF 存储或 Network Volume（未授权）；删除受保护或历史权重（不在本简报范围）；保存点放开发机（上传带宽约 0.72 MB/s，恢复要数小时） |

新 final 在会话后留在 relay，正好占用 FL final 腾出的位置。之后 relay 回到约 40.6 GiB。

### 8.2 开发机（长期归档；与另一项目共用文件系统，数字会变）

| 阶段 | 剩余空间 |
| --- | --- |
| 现在 | 27.00 GiB |
| Merge final 归档后（7.47 GiB，另计 Merge 证据上限 1.5 GiB） | 18.03 GiB |
| 迁入两个 FL final 后（14.93 GiB，双路开始前） | 3.10 GiB |
| 双路会话中（证据上限 1.5 GiB） | **1.60 GiB** |
| 若改为保留 Merge final 加两个新 final（FL final 留在 relay） | 同样是 1.60 GiB |

- **结论**：开发机只能同时保留 Merge final 和"另外一对" final（FL final 或新 final），不能两对都保留；另一对留在 relay。
- **与预留比较**：按证据上限算，剩余 1.60 GiB，低于 2 GiB 预留。FL 双路实际带回的证据约 0.31 GB，按实测则约 2.8 GiB。
- **已在开发机长期保留**（受保护，永不删除）：R 的 init 与两个 final、V3-MSE-R 的 final、U-FL-Merge 的 init。
- **可安全清理的临时文件**（只列出，没有删除）：
  - `~/aad-scratch` 共 1.64 GiB，其中只有 0.06 GiB 没有被任何已跟踪文件引用；其余文件夹被记录引用，删除前须逐一核对。
  - agent 自己的临时目录约 1 GB，属于本会话，结束后清除。
  - 本轮的 worktree（只有代码）在提交并入主工作区后删除。

### 8.3 共享物理对象

- **init**：两臂读取原臂的选择 init，同一个已校验的 relay 副本，不上传。
- **教师与数据**：同一 pod 上两臂共享一份教师快照、一份 A-MIX 数据包（来自 relay 的 transfer 前缀）。
- **环境**：一个镜像，加 relay 上的 wheelhouse。
- **评测**：一份评测 battery。

### 8.4 Container Disk

建议上限 **200 GB**：

- **依据**：FL 双路的推导峰值 146.2 GB（`results/phase_b_storage_2026-12-15.json`）。
  - 共享部分 28.64 GB：镜像与环境、教师、数据包、battery。
  - 每臂 58.80 GB：init，写下一个保存点时两个保存点并存，校验下载的最大文件，final 与评测。
- **余量**：53.8 GB。
- **实测情况**：pod 上没有磁盘读数。FL 双路用 300 GB 跑完，没有磁盘错误；镜像约 20 GB 是唯一的估计项。
- **启动器登记**：已登记为该 kind 的上限，更大的 `--disk-gb` 会被拒绝。单臂接续仍为 150 GB。

## 9. 分析方案（冻结）

**主要比较**：两种模式下分别计算：

- R-FL-Next − R-FL；
- U-FL-Next − U-FL。

**统计**：

- 在 eval-set-1 的 570 个静态流体推理条目上，算逐条配对差值；用已登记的条目组 bootstrap（558 个独立组）给出 95% 区间。
- 该区间只描述两个**固定** checkpoint 上的条目抽样，不代表训练随机性。
- eval-set-1 已在开发中暴露，不是新的盲测。

**一致性**：把两组配对差值并列，描述性地阅读；不做交互检验。

**同时报告**：
- 生成 token、达到上下文上限（长度右删失）、重复 / 退化终止、自然终止；自然终止不等于可用 rollout。
- 按任务族的结果；解码速度。

**诊断**：
- 第 0 步逐逻辑层的隐藏状态误差、隐藏状态范数、梯度监控比例；
- 训练与验证曲线（与原臂按同步号比较）。

诊断不代替正式评测，不设门槛，不触发停止或改动。

**定位**：单 seed，探索性。不做检验、不选胜者、不设晋升门槛、不自动启动第二个 seed、不更换基线；R 仍是 Stage 1 深度基线。

## 10. 命令（只准备，不执行）

```bash
# $0 检查（开发机）
PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_recurrence/fl_next.py check
# Merge 收尾后的实时报价与存储复核（只读）
PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/stages/stage-1/depth_recurrence/fl_next.py quote --live --write
# 经维护者批准后：FL final 的已验证迁移（工具流程待批准时接入）

# 获授权后（顺序同 FL 轮）：
L=scripts/stages/stage-1/depth_recurrence/launch.py
PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python $L grant --kind v3_mse_fl_next_train   # 双路 kind 不带 --arms
git commit ...
PYTHONPATH=... .venv/bin/python $L issue --kind v3_mse_fl_next_train --run-id v3_mse_fl_next_train_<UTC> \
    --expected-usd 55.43 --hard-cap-usd <授权上限，向下取整到分>
git commit ... && git push                                                            # 会话提交
# stage_bundle(...)；issue --dry-run --out <新路径>；launch --dry-run --authorization <该路径>
PYTHONPATH=... .venv/bin/python $L launch --kind v3_mse_fl_next_train --run-id <同上> --max-price 2.22 \
    --disk-gb 200 --create-attempts N --create-retry-seconds 300 < /dev/null; echo EXIT=$?
PYTHONPATH=... .venv/bin/python $L closeout --kind v3_mse_fl_next_train --run-id <同上> --scr ~/aad-artifacts/stage1_depth_recurrence/<同上>
```

## 11. 待授权事项（维护者）

1. **审核本方案**：映射（第 2 节）、权重身份（第 3 节）、实际训练计划及差异（第 4 节）、验证（第 5 节）、分析方案（第 9 节）。
2. **资金**：
   - 充值（建议 $45）；
   - 项目上限 $1,465 → $1,510；
   - `v3_mse_fl_next_train` 的预计 $55.43、单次及累计上限 $72.8696、收尾预留 $1.00；
   - 硬件：一台 secure pod，2 张 L40S，每张 ≤ $1.11/h，任意有库存的数据中心，Container Disk ≤ 200 GB，不用 Network Volume。
3. **relay 空间**：批准把两个 FL final 经已验证的迁移移到开发机。替代方案由维护者给出。
4. **开发机**：按证据上限计算，剩余低于 2 GiB 预留，是否接受；或指定可清理的临时文件。
5. **发行时机**：U-FL-Merge 完成训练、两种模式评测和收尾之后，按收尾后的实时状态重新复核报价与存储，再发行。

不签发、不发行、不运行本轮付费会话；不合并 main；不启动第二个 seed。

## 12. 验证结果明细

所有测试都在开发机上的本 worktree 中运行，使用仓库 `.venv`。

| 测试集 | 结果 | 说明 |
| --- | --- | --- |
| `scripts/stages/stage-1/depth_recurrence/tests/test_fl_next.py` | 22 通过 | 本轮新增（第 5 节） |
| `tests/initialization/test_layer_merge.py` | 22 通过 | 含新增 span 测试 6 个 |
| `tests/architecture/test_cuda_surface_preserved.py` | 96 通过 | 本轮核心变更已声明（`0094f9d7` 起） |
| `depth_recurrence/tests`、`depth_merge/tests/test_depth_merge.py`、`test_pair_session.py`、`test_split.py` | 314 通过 | 首轮 1 个失败：`test_the_launchers_kinds_grants_and_an_artifact_for_another_arm_is_refused` 固定了启动器的 kind 清单，按每轮惯例加入新 kind 与 `pair_disk_gb` 后通过 |
| 文档、状态、运行布局、会话架构、预算记录、存储清单（`tests/docs/*` 中受影响的 6 个文件、`tests/runtime` 的 2 个、`tests/integration/test_session_architecture.py`、`test_pod_script_paths.py`、`scripts/shared/tests/test_budget_records.py`） | 524 通过，30 跳过；2 个失败已处理，见下 | — |

首轮 2 个失败的处理：

- **`test_the_snapshot_s_latest_run_and_running_line_are_the_newest_run`**：是真问题。U-FL-Merge 的训练会话进入运行索引后，渲染器给"尚无收尾"的运行写出的 `running` 行没有"as recorded, not read live"前缀。已修正 `render_log_navigation.running_line` 的措辞（仍是记录，不是实时读数），重新渲染后通过。
- **`test_every_cited_path_including_untracked_really_exists`**：只在 worktree 中失败，原因是 3 个未跟踪的 `data/` 文件只存在于主工作区。临时链接这些文件后通过；链接已移除。

**变异检查**：核心函数返回前一层补位的 span 时，13 个测试失败；恢复后全部通过。

**模块自检**：`fl_next.py check` 无问题。它覆盖：20 个导入固定、边界核对、配置、执行文件、两份 init 记录、训练设计与差异、两份计划与差异。

**索引**：已重新生成 `logs/index.json`、`logs/stages/index.json`、日志导航（6 份文档）和预算索引。渲染出的已提交额为 $1,396.8041，是由已提交记录推导的；正在运行的 U-FL-Merge 会话没有收尾记录，因此不计入。
