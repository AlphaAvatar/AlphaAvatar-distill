# 原版 U-FL 的第二个训练 seed（20260801）：训练前准备

**状态（2026-12-21 UTC）：审阅接受，已授权执行。** 维护者 2026-12-21 接受科学设计、实际训练计划、分析范围和存储方案，要求先完成接续命令的计划绑定修正（第 5、12 节），并授权：项目上限 $1,510 → $1,515（不充值）；本 kind 预计 $27.86，单次及累计上限 $36.1008，收尾预留 $1.00；1 张 secure L40S，≤ $1.11/h，≤ 150 GB。以下各节是执行前的准备（2026-12-20 完成）；执行和结果另行报告。

**依据**：维护者 2026-12-20 决定（全文见 `budget/decisions.md` 同日条目和设计文件的 `training.seed_decision.decision`）。

本文件是本轮唯一的主报告。

## 0. 摘要

**本轮做了什么（全部 $0）**：

- **独立设计**：`configs/stages/stage-1/depth_recurrence/ufl_training_design_s20260801.json`（`79788092…`）。它由 FL 训练设计生成，只替换 seed 及其簿记字段。逐字段差异见 `results/ufl_s2_design_diff.json`：152 个叶子，全部在允许的键内；臂条目只有 `seeds` 一处不同。
- **实际训练计划**：`plans/training_plan_depth_loop_ufl_mse_s20260801.json`（`a7bd7476…`），由既有的 `depth_merge/plan.py` 推导。
  - 与 seed 1 冻结计划逐叶比较 590 个叶子，变化 42 个，全部是 seed 及其派生的单元身份、路径和记录（`results/ufl_s2_plan_diff.json`）。
  - 单元配置只有 `seed`、`run_name`、`out_dir` 三处不同。
- **seed 作用核对**：`results/ufl_s2_seed_effects.json`，读训练器代码和封存数据包算出（第 3 节）。
- **接入**：按 R 第二 seed 已用过的机制登记：额外设计 `EXTRA_DESIGNS`，加一个单臂 kind `v3_mse_ufl_train_s20260801`。
  - 没有新增通用框架，没有改核心代码（`src/aadistill` 未动）。
  - 发行前检查共 8 项（`ufl_seed2.ready_for_issue`），由发行方执行。
- **报价、资金、存储**：
  - 报价：`results/ufl_s2_quote.json`；提案：`plans/proposal_v3_mse_ufl_train_s20260801.json`。
  - 资金与存储用实时账本、provider 余额，以及 relay 和开发机的实测余量计算。
- **真实入口 dry run**：`results/ufl_s2_dry_runs.json`。
- **定向测试**：新增 `test_ufl_seed2.py` 24 个（第 12 节）。

**关键数字**：

| 项 | 数值 |
| --- | --- |
| 预计费用 | **$27.86**（1,478.6 分钟，1 张 L40S，$1.11/h，150 GB） |
| 单次及累计上限 | **$36.1008**（driver 1,774.0 分钟，训练截止 26.25 h，硬终止 1,914.7 分钟） |
| 收尾预留 | $1.00 |
| 资金需求 | $37.1008（上限加预留） |
| 项目上限余量（provider 实测，19:17Z） | $34.7209，**缺 $2.3799** |
| provider 余额 | $39.7282，够用 |
| relay（实时） | 需要 40.00 GiB，余量 47.02 GiB，轮转峰值后余 7.02 GiB |
| 开发机（实时） | 峰值增量 8.97 GiB，余 42.13 GiB，峰值后余 33.17 GiB |

**需要维护者决定的事项**见第 13 节。主要是项目上限 $1,510 → $1,515（缺口 $2.38，向上取整到 $5），以及本 kind 的授权。

## 1. 收尾范围与下一项工作（维护者决定）

- **FL-Next 正式收尾**：4aefc215 的五项文字修订被接受。不再为这一轮补文字修订、训练、评测或诊断。
- **结束当前探索**：深度选层及前后补位规则的探索到此结束。暂不继续搜索新的保留层集合，也不为 R-FL-Next、U-FL-Next 追加 seed。
- **下一项工作**：对原版 U-FL 做第二个训练 seed 的重复性验证。原版 U-FL 指：均匀选层、前一保留层补位、原复制初始化、循环 + MSE。
- **基线与阶段**：R 继续作为历史比较基线，Stage 1 整体保持 OPEN。
- **措辞限制**：这次收尾是研究优先级决定。不写成"选层已经证明无关"、"所有选择方式等效"或"均匀选择最优"。

## 2. 固定候选与训练起点

- **候选**：原版 `depth_loop_ufl_mse`。
  - 保留层集合：0, 1, 3, 6, 8, 11, 13, 16, 18, 20, 23, 25, 28, 30, 33, 35。
  - 结构：16 个参数块，36 次逻辑执行。
  - 映射：前一保留层补位，`layer_to_block` 与 `recurrent_config_ufl.json`（`42e58c16…`）都和 seed 1 相同。
- **初始化**：封存的、尚未经过恢复训练的 U-FL 初始化。
  - 记录：`inits/UFL/init_record.json`（`31129e69…`）；`model.safetensors` 为 `22dffb40…`。
  - relay 对象：`durable/stage1_depth_margin_selection/depth_uniform_fl/init/0e56ba04a21d7a50`。
  - 新计划的 `init_record` 和 `units[0].initialization`（relay 对象、配置文本与哈希、映射）与 seed 1 计划逐字节相同。
  - 启动门槛按记录的哈希在 relay 上实时核对通过（第 10 节）。
  - 这个对象同时是 FL-Next U-FL-Next 初始化记录引用的物理对象，只计一次。不重新上传，也不重建。
- **seed**：沿用既有顺序 `[20260726, 20260801]`（SOB1 深度计划的 `seed_order`）的第二个，与第一轮分开登记。
  - 单元名：`depth_loop_ufl_mse-s20260801`。
  - 从原始初始化开始，完整执行 9,701 步。
  - 不从第一轮 final 或保存点开始，第 5 节的检查保证这一点。
- **seed 1 封存不动**：设计在 `first_seed.pins` 中按 sha256 固定了 seed 1 的记录，每次检查重新哈希（`first_seed_problems`）。被固定的记录是：
  - FL 训练设计（`cd823c49…`）；
  - seed 1 计划（`123b8cf3…`）；
  - 初始化记录；
  - seed 1 的 final 记录与保存点记录；
  - FL 正式结果；
  - final 留存记录：已于 12-19 迁到开发机，只能经核验的迁移链变化（`pinned_record_holds`）。

## 3. 科学条件与 seed 的实际作用

### 3.1 保持不变

**seed 1 计划逐叶相等**（`PLAN_EQUAL`；测试另对其中四项做了变异检查）：
- 教师及 revision、数据包与数据目录、packing 与截断规则、普通因果注意力；
- batch（每步 2 条打包序列，micro-batch 1）、9,701 步、优化器、学习率计划（warmup 485 步，余弦到 0.1）、精度、可训练参数范围；
- 损失：0.25 CE + KD + 2.5 hidden MSE，`pairs [[p, p]]` 逐逻辑位置对应；
- 验证间隔与条数、state probe 配置、只读梯度监控配置、保存点策略；
- 评测协议（eval-set-1，两种模式，`nucleus_v1`）、执行设置（`execution_v3_mse_fl.json`）；
- 引擎检查配置（`mode: run`：本会话自己跑，不复用 seed 1 的 PASS）。

**与 SOB1 对应单元的比较**：派生过程把单元与 SOB1 同 seed 的深度单元（`depth_only-s20260801`）比较。差异字段与 seed 1 对 `depth_only-s20260726` 时完全相同，共 9 个声明字段。

### 3.2 训练 seed 控制什么

依据：`aadistill.training.train` 的代码，以及在封存数据包上的实算（`results/ufl_s2_seed_effects.json`）。

- **训练数据顺序**：每个 epoch 对 6,467 条打包序列做一次随机排列，种子为 `seed × 1,000,003 + epoch`（`epoch_permutation`）。第几步读哪两条，只由（序列数，seed，步号）决定。
  - 第一步：seed 1 读 [6246, 2499]，seed 2 读 [6118, 2536]。
  - 19,402 个读取位置中，只有 5 个两种 seed 读到同一条序列。
- **超出三个完整 epoch 的那 1 条序列**：9,701 步 × 2 = 19,402 = 3 × 6,467 + 1。
  - 两种 seed 都把每条序列读 3 次，再从第 4 个 epoch 的排列中多读 1 条。这 1 条由 seed 决定：seed 1 是 1590 号，seed 2 是 5964 号。
  - 监督 token 曝光量因此相差这 1 条的监督 token：39,462,683 对 39,461,794，差 −889（约 0.002%）。
  - 计划里的 39,460,197 只计了三个完整 epoch。
- **验证顺序**：验证集 64 条序列按 `epoch_permutation(64, seed + 777, 0)` 排序。
  - 每个验证节点（每 1,212 步）64 条全部评估，所以两种 seed 的验证损失是在同一组序列上算的，只有顺序不同。
  - state probe 读排序后的前 2 条：seed 1 是 [47, 3]，seed 2 是 [57, 17]。这只影响诊断。
- **除此之外不受 seed 影响**：
  - 训练器和驱动不设置任何全局随机种子（没有 `torch.manual_seed`、`random.seed` 或 numpy seed）；
  - `attention_dropout` 为 0，没有 LoRA；
  - GPU 内核层面的浮点非确定性不受任何 seed 控制，两轮相同。

### 3.3 数据包与 packing/shuffle 如何保持

- **同一个封存数据包**：两轮用同一文件 `blocks.npz`（`4c794692…`，本地重新哈希与计划绑定的一致），`data` 段逐字节相同。
- **packing 由数据包自身决定**：哪些轮进入同一条打包序列、截断和前缀重启，都在数据包构建时由它自己的 `packing_spec`（`sequential_truncate_v1`，`prefix_restart_v1`，`sha256_keyed_v1`，`shuffle_seed` 20261106）固定，不受训练 seed 影响。
- **训练 seed 只改顺序**：它只改变已打包序列的读取顺序，以及上面那 1 条额外序列是哪一条。

### 3.4 评测采样 seed

- 评测采样 seed 由解码协议 `nucleus_v1` 的 `seed_rule` 决定：基数 20261024，键为"命名空间 | 题目 | 轮 | 样本"。协议明确写明它与模型、臂和训练 seed 无关。
- 因此两轮评测对同一题用同一采样 seed，两份计划的评测协议逐字节相同。
- 评测随机性不随训练 seed 改变。

### 3.5 由 seed 带来的诊断含义变化（声明，不是另外的条件变化）

- **只读梯度监控**的两批固定序列（[6246, 2499]、[1793, 372]）是 seed 1 在第 0 步和第 4,850 步的训练批次（设计 `v3_mse_design.json` 的规则）。
  - seed 2 读的仍是这两批，所以监控读数在两种 seed 之间可比。
  - 但它们不是 seed 2 在这两步实际训练的批次。
  - 监控是只读的，不改变任何更新。
- **state probe** 读的 2 条验证序列不同（见 3.2）。
- 这两项和验证损失都只作诊断，不代替正式评测，不设门槛。

## 4. 设计与实际训练计划

- **设计的生成**：设计由 `ufl_seed2.py design --write` 生成。相对 FL 设计，只替换以下内容：
  - schema、status、来源；
  - 臂条目（只保留 U-FL，`seeds` 改为 [20260801]）；
  - `training.seeds / unit_order / plan / plans / seed_decision`；
  - `storage.phase_2_finals / finals_record / archive`，并去掉双路的共享锁；
  - `first_seed`、`comparator`、`analysis`、`execution`（单臂）、`not_authorized`、`authorizes`。
- **设计差异的检查**：`design_diff` 对每个变化叶子给出允许键和理由。其他键（教师、数据、损失、结构、评测、引擎检查、诊断、存储轮转）与 FL 设计逐叶相等，测试另做了逐键断言。
- **计划**：`ufl_seed2.py plan --write`，即 `depth_merge/plan.py --arm depth_loop_ufl_mse --design … --init-record inits/UFL/init_record.json`。与 seed 1 计划比较的 42 个变化叶子：

| 类别 | 叶子数 | 理由 |
| --- | --- | --- |
| `units.0.seed`、`units.0.config.seed` | 2 | **训练 seed：唯一的科学变化** |
| `units.0.unit`、`unit_order`、`units.0.config.run_name`、`units.0.config.out_dir`、`units.0.effective_schedule.data_order` | 5 | 由 seed 派生的单元名、运行名、pod 输出路径、数据顺序描述 |
| `training_design`、`design_sha256` | 3 | 计划绑定的额外设计（路径与 sha256） |
| `derivation_checks` | 22 | 以新单元名为键；对照 `depth_only-s20260801`，差异字段相同 |
| `seed_decision` | 10 | 2026-12-20 决定的文本、seed、kind |

除上表外没有其他差异。第 3.2 和 3.5 节列出的是同一个 seed 变化带来的后果，不是另外的条件变化。

## 5. 接入、身份与接续

**机制**：复用既有实现，不新增通用框架。

- **登记**：
  - `depth_merge/common.py`：`EXTRA_DESIGNS` 登记新设计，只允许 `depth_loop_ufl_mse` 使用。
  - `depth_recurrence/launch.py`：新单臂 kind `v3_mse_ufl_train_s20260801` 加入 `train_kinds`，并在 `kind_designs` 中指向新设计；`kind_files` 绑定它读的设计与配置；`issue_checks` 指向 `ufl_seed2.ready_for_issue`。
- **沿用的既有路径**：计划推导、训练驱动、两种模式评测、保存点轮转、接续（`stage-resume` / `--resume-from`）、收尾和留存，都走 R 第二 seed 和 U-FL-Merge 走过的同一条链。
- **核心代码**：`src/aadistill` 没有改动，也没有写入实验名或层号。

**第二 seed 的独立绑定**：

| 对象 | seed 1 | seed 2 |
| --- | --- | --- |
| kind | `v3_mse_fl_train`（双路） | `v3_mse_ufl_train_s20260801`（单臂） |
| 计划 | `training_plan_depth_loop_ufl_mse.json` | `training_plan_depth_loop_ufl_mse_s20260801.json`（绑定设计路径与 sha256） |
| 单元 | `depth_loop_ufl_mse-s20260726` | `depth_loop_ufl_mse-s20260801` |
| relay 前缀（保存点、final） | `durable/stage1_depth_recurrence/depth_loop_ufl_mse/depth_loop_ufl_mse-s20260726` | `…/depth_loop_ufl_mse-s20260801` |
| pod 输出 | `/workspace/depth_recurrence/units/…-s20260726/train` | `…-s20260801/train` |
| final 留存记录 | `storage/finals_depth_loop_ufl_mse.json`（不写） | `storage/finals_depth_loop_ufl_mse_s20260801.json` |
| 运行与收尾 | `runs/v3_mse_fl_train_20261215_153450` | `runs/v3_mse_ufl_train_s20260801_<UTC>` |
| 授权与额度 | FL 授权（已用毕） | 本 kind 自己的授权与额度，只计本 kind 的运行 |

**四个边界的验证**（定向测试，第 12 节）：

1. **seed 1 的完成记录不会让 seed 2 被判为已完成**：
   - seed 1 的收尾 COMPLETE，但 `unit_done` 只读本 kind 的收尾，且要求单元 s20260801 的 final。
   - 把 seed 1 的证据当作 seed 2 计划的接续来源读取（`attempt_budget.resume_state`），结果是全新起点：起点第 0 步，final 未落盘。
   - 只有本 kind 的 COMPLETE 收尾才使 seed 2 完成，测试中这时发行前检查拒绝再发行。
2. **seed 1 的保存点或 final 不能作为恢复来源**，三层把关：
   - 发行前检查（`resume_problems`）拒绝不是为本 kind 会话准备的接续记录、来自 seed 1 会话的证据、单元不是 s20260801 的状态；它从开发机上的归档本身（按记录的 sha256 核对）读出 manifest，manifest 没有写明本臂或没有绑定 seed 2 计划时拒绝（`archive_manifest_problems`）；
   - pod 驱动在接管时拒绝计划 sha256 不同的归档（`resume_manifest_problems`）。这项检查只在 manifest 写有计划时起作用，所以接续模板的 `stage-resume` 明确传 `--arm depth_loop_ufl_mse`，manifest 由此写入本臂和 seed 2 计划的路径与 sha256（2026-12-21 审阅后的修正，见第 12 节）；
   - relay 前缀按单元名区分。真实发行入口用 seed 1 归档接续时，以 `resume:` 拒绝（退出码 11）。
3. **原始初始化复用，训练产物分开**：初始化记录、relay 对象与 seed 1 逐字节相同；单元、前缀、留存记录、证据目录、收尾和额度都各自独立（上表）。`archive_object` 只接受本 kind 的运行。
4. **计划、初始化、恢复身份与评测绑定一致**：
   - artifact 绑定 seed 2 计划及其 sha256，以及与 seed 1 相同的初始化记录 sha256。
   - pod 驱动核对 kind 的设计与计划绑定的设计是同一路径：seed 2 计划配 seed 1 的 kind，或反过来，都被拒绝。
   - final 的 relay 副本删除门槛要求本 kind 的收尾显示这个 final 在两种模式下完成评测，且评测集绑定单元、模式和权重。

## 6. 冻结的结果分析范围（设计 `analysis`，在任何 seed 2 生成存在之前固定）

- **评测集与 battery**：eval-set-1 的完整 battery，两种模式分别报告，不合并模式。
  - 主表：570 题静态流体核心（558 个独立组）。
  - 同时报告：生成 token、自然终止、重复/退化终止、达到上下文上限（长度右删失；自然终止不等于可用 rollout）、流体分轴、支持类单元、本次记录的单轮解码速率（不代表任务吞吐量）。
- **两个 seed 各自报告**：每个 seed 的正确数与准确率，从不只保留较好的那个。
- **描述性均值**：两个 seed 准确率的均值。区间按 558 个组重抽样，同一题的两个 seed 一起抽，不把同一批 570 题的两次评测当作 1,140 道独立题目。
- **seed 间差异**：s20260801 减 s20260726 的逐题配对差值、按题目组 bootstrap 的 95% 区间和逐题变化。区间只描述两个固定 checkpoint 上的题目抽样，不代表训练随机性。
- **对照**：复用已封存结果，不重训、不重评。
  - 按 AGENTS.md 4.3 与同 seed 的 R 对照：20260801 与 R 的 s20260801，20260726 与 R 的 s20260726，各自逐题配对。
  - 两个 seed 合并时，每题的两个 seed 一起配对、一起重抽样（`pair_comparison`，不做检验）。
  - V3-MSE-R 只在 seed 20260726 处并列，它没有第二个 seed，本轮也不训练。
- **定位**：两个 seed 仍不足以刻画训练随机性。eval-set-1 是 development-exposed。不做多重比较校正。
  - 本轮是原版 U-FL 配方的描述性重复性验证：不检验，不选胜者，不设晋升门槛，不启动第三个 seed，不替换基线。
- **结果脚本**：`depth_recurrence/ufl_seed2_result.py` 在会话之后按本节写，复用 FL 结果的读取器。

## 7. 单臂报价

**实测依据**：同一结构（16 个参数块、36 次逻辑执行）和同一配方的三个会话，单位为分钟：

| 部分 | U-FL-Merge（单臂，1 × L40S） | U-FL seed 1（FL 双路中的一臂） | V3-MSE-R（单臂） | 取用（三者最大） |
| --- | --- | --- | --- | --- |
| 启动到开训 | 4.35 | 5.52 | 4.50 | 5.52 |
| 训练（9,701 步，含验证、监控、保存点） | 1,365.45 | 1,362.33 | 1,353.13 | 1,365.45（8.445 s/步） |
| final 落盘 | 1.77 | 1.75 | 2.30 | 2.30 |
| 思考模式评测 | 58.28 | **86.43** | 71.83 | 86.43 |
| 非思考模式评测 | 9.20 | 11.75 | 10.73 | 11.75 |
| 单个保存点复制（最慢） | 3.82 | 3.62 | 4.46 | 4.46 |
| final 复制 | 1.36 | 1.35 | 1.75 | 1.75 |
| 实际（整个会话） | 1,447.86 分钟，$26.80（$1.09/h） | 双路整体 $54.78 | 1,452.84 分钟，$26.89 | — |

评测时间由模型自己的生成决定，所以取 U-FL 自己的评测时间（最长）。

**上限的推导**：用 FL 轮的单臂 attempt 规则（`fl_quote.attempt_rules`、`driver_minutes_for`，与 FL-Next 单臂接续同一规则）：
- 训练前界 38.3 分钟：实测 1.5 倍，加 30 分钟初始化下载；
- 训练窗口 1,574.9 分钟：实测步时 1.15 倍，含 7 个监控节点各 40 秒；
- 训练后界 160.8 分钟：两种评测的 1.5 倍、两次 final 复制、10 分钟收尾；
- 合计 driver **1,774.0 分钟**，训练截止 **26.25 h**。

按启动器自己的算法（25 分钟启动、5% 余量、150 GB 盘）计价：硬终止 1,914.7 分钟，GPU $35.4451 加盘 $0.6557，上限 **$36.1008**。首次 attempt 在这一上限下可行。

**预计**：U-FL-Merge 实测的 1,447.9 计费分钟，把其中的评测换成 U-FL 自己的评测，共 1,478.6 分钟，按 $1.11/h 加 150 GB 盘计，约 **$27.86**。

**累计上限**等于单次上限 $36.1008，与 U-FL-Merge 和 FL-Next 相同；收尾预留另计 $1.00。

**接续安排**：
- 后续 attempt 只能从本 kind 自己会话的归档接续（`stage-resume` 写记录，`ready --resume-from` 检查，`issue --resume-from` 发行）。
- 上限取发行时累计额度还剩多少，driver 分钟数和训练截止由同一规则重算。
- 接续恢复 relay 上本单元最后一个核验过的保存点。
- 累计上限等于一次的上限，覆盖所有 attempt。某次 attempt 失败后，下一次是否可行由发行入口按同一规则重新判断，依据三项：
  - 实际已花费用：上限取累计额度扣除此前所有 attempt 实际费用后的余额；
  - 合法的恢复位置：本单元最后一个核验过的保存点，或已落盘的 final 加尚未完成的评测模式；
  - 剩余的训练和评测工作量：driver 时限与训练截止按它重算。
  规则判定可行才发行，否则报告。

## 8. 资金（实时：provider 2026-12-20T19:17Z，发行入口 19:19-19:24Z 复读一致）

- **项目上限与余额**：上限 $1,510；provider 已计 $1,475.2791，**余 $34.7209**；余额 **$39.7282**；账户上 0 个 pod、0 个 network volume。
- **需求**：本 kind 的累计上限 $36.1008 加收尾预留 $1.00，共 **$37.1008**。
  - **项目上限缺 $2.3799**，向上取整到 $5，建议 **$1,510 → $1,515**。
  - 余额满足：发行后余 $2.63。按预计花费，会话后余额约 $11.87；花满上限时约 $3.63。**不需要充值**；若维护者希望留更多余额，可另行决定。
- **不提高上限的可选方案**：发行入口现在最多能按 $33.72 发行（项目余量减预留）。
  - 这一上限下 attempt 规则仍判定可行：driver 1,653.6 分钟，训练截止 24.24 h。
  - 但截止相对三次实测中最慢的训练（1,365.45 分钟，即 22.76 h）只留 1.48 h（约 6.5%）。按 $36.1008 发行时留 3.5 h（15%）。
  - 我建议按完整规则授权。
- **其他额度不转用**：FL-Next 授权剩余的 $19.2547 不转为本次授权，本 kind 的额度只计它自己的运行。记录口径显示已花 $1,423.8585、余 $86.1415，这不代表可用余量。

## 9. 存储（实时 19:17Z）

**relay**：
- 已用 40.496 GiB，余量 47.016 GiB（47.031 GiB 处被拒）。
- 本会话需要 **40.00 GiB**，与启动门槛同一计算：两个保存点并存的轮转峰值（每个 19.50 GiB）、1 GiB 余量、收尾归档 0.125 GiB。
- 峰值实际增量 39.00 GiB，峰值后余 **7.02 GiB**。
- 初始化已在 relay 上，不增加。真实入口用同一需要量向 relay 询问，回答 ACCEPTED。
- 会话后 final 留在 relay，占 7.47 GiB 加归档，直到存入开发机并删除 relay 副本。之后只剩收尾归档 0.125 GiB。

**开发机**（与另一项目共用文件系统）：
- 余 42.13 GiB；会话证据 1.5 GiB 加 final 归档 7.47 GiB，峰值 **8.97 GiB**；峰值后余 **33.17 GiB**，满足 2 GiB 余量。
- final 存入开发机的流程沿用既有核验与保留规则：下载、全文件重新哈希、读回、结构检查、改写留存记录、先写 tombstone、再删 relay 副本。
  - 工具：`relocate_dms_option_a.py --ufl-s2-final RUN_ID`。
  - relay 副本删除的门槛：本 kind 的收尾显示这个 final 两种模式评测完成，且授权存在。
- **清理**：不需要。按有充分依据的标准列出的候选是 4 个已完成会话的 `bundle_stage` 副本（共 0.27 GiB）和本会话的 scratch（44 MB）。余量充足，没有删除任何东西。

**Container Disk**：150 GB，V3-MSE-R 和 U-FL-Merge 的单臂会话都在这个大小上无盘错完成。

不创建 network volume，不购买 HF 存储，不扩大磁盘。

## 10. 真实入口 dry run（`results/ufl_s2_dry_runs.json`）

1. **`launch.py budget --kind v3_mse_ufl_train_s20260801`**（只读）：读提案和实时余量，现在最多可按 $33.72 发行（受项目余量约束），该上限下 attempt 可行。
2. **`issue --dry-run`，上限 $36.10**：退出码 11，输出 `REFUSED at $0: $36.1 + the $1.0 reserve exceeds the $34.7209 the project cap leaves`。发行前检查在预留检查之前执行并已通过；唯一的拒绝原因就是项目上限的缺口。
3. **`issue --dry-run`，上限 $33.72**：通过。
   - artifact 写在 scratch，不在 run 目录。
   - 发行前检查 8 项全部通过。
   - artifact 绑定 seed 2 计划 `a7bd7476…` 和初始化记录 `31129e69…`，接续为空（全新起点），attempt 为 $33.72、1,653.6 分钟、24.24 h。
4. **`launch --dry-run`**：
   - 通过了 GPU 与价格、all-in $33.7188 在上限内、150 GB 盘、研究身份、绑定文件、项目上限、provider 余额和账户资源检查。
   - 停在 `the_authorization_is_in_the_session_commit`：dry-run artifact 按设计不会提交，正式发行后先做 session commit 并准备 bundle。
   - 没有创建 provider 资源。
5. **研究门槛**（直接调用同一函数）：artifact 绑定本树的记录与计划；初始化在 relay 上且哈希一致；不复用引擎检查；relay 接受 40.00 GiB；开发机 42.13 GiB 对 1.5 GiB 证据上限；启动计划的硬终止与 artifact 的 attempt 一致（1,788.28 分钟）。
   - relay 门槛里会删除过期保存点的那一步没有调用，只调用了需要量和 relay 的回答。

## 11. 命令

`ufl_seed2.py commands` 列出每一步的 argv，按顺序为：
1. 实时报价；
2. 授权（`--project-cap-usd` 仅在决定提高上限时传）；
3. 实时就绪检查；
4. dry run；
5. 发行（发行方再跑一次 8 项检查，写 `governance/readiness.json`）；
6. session commit 并推送；
7. 准备 bundle；
8. 启动：在唯一命名的 tmux 中，`--max-price 1.11 --disk-gb 150 --create-attempts 144 --create-retry-seconds 300`；
9. 收尾；
10. final 存入开发机：dry run、`--fetch`、`--retire`。

另有接续模板：`stage-resume --kind v3_mse_ufl_train_s20260801 --arm depth_loop_ufl_mse --run-id <新运行> --from <失败运行的 scr>`，然后 `ready --resume-from`、`issue --resume-from`。测试用真实入口解析了启动、授权和存档模板，并用接续模板走了一遍真实的归档生成链（第 12 节）。

## 12. 验证（定向，开发机 CPU，$0；不写真实记录）

- **新增 `test_ufl_seed2.py`，24 个通过**（审阅后增至 25 个，见下），覆盖：
  - 设计差异及其变异检查；
  - 计划差异及四个科学叶子的变异检查；
  - seed 作用：数据包、顺序、曝光量、验证、监控、评测 seed，以及与提交记录一致；
  - kind 与计划绑定、seed 1 不变、artifact 绑定、relay 前缀与留存记录；
  - 四个边界；
  - 存档删除门槛（未评测、未授权、全部满足三种情形）；
  - seed 1 封存记录的变更会被发现；
  - 报价规则与提案一致、资金缺口、FL-Next 额度不转用；
  - 真实发行入口：缺钱拒绝，提高上限后发行全新起点并记录 readiness，从 seed 1 接续被拒；
  - 有 pod 或单元已完成时拒绝；
  - 命令模板经真实入口解析；
  - CLI 以包模块运行。
- **测试发现并修复的问题**：发行前检查把账户 pod 列表当作数字。空列表时能通过，有 pod 时会崩溃而不是拒绝，现已改为按列表计数。
- **审阅后的修正（2026-12-21）**：接续模板的 `stage-resume` 原先没有 `--arm`，实际生成的 `resume_manifest.json` 写出 `arm: null`、`plan: null`，pod 端因此跳过归档的计划 sha256 检查。修正：
  - 模板明确传 `--arm depth_loop_ufl_mse`；
  - 发行前检查改为从归档本身读 manifest，缺本臂或缺 seed 2 计划绑定即拒绝。
  - 新增定向测试，走真实生成链：用模板经真实启动器入口执行 `stage-resume`（只替换 relay 上传和记录位置），确认归档内 manifest 写有本臂、seed 2 计划路径及 sha256，发行前检查通过；pod 接管（`take_over`）后，真实的 `resume_manifest_problems` 通过 seed 2 计划，拒绝 seed 1 计划和另一臂。去掉 `--arm` 时，manifest 两项为空，pod 检查对 seed 1 计划不报错，发行前检查拒绝。
  - `test_ufl_seed2.py` 现为 25 个，全部通过。
- **受影响的既有测试**：结果见提交说明与 `logs/state/current.md`。
- **未执行**：没有改核心，不重跑核心全量，不做 GPU 测试。

## 13. 待授权事项（维护者）

1. **审核本准备**：独立设计、实际计划与 seed 1 的差异、seed 作用说明、冻结的分析范围、存档计划、发行前检查。
2. **资金**：
   - 项目上限 $1,510 → **$1,515**（缺口 $2.3799）。现有余额满足需求，不需要充值。
   - `v3_mse_ufl_train_s20260801`：预计 $27.86；单次及累计上限 **$36.1008**；收尾预留 $1.00。
   - 硬件：1 张 secure L40S，≤ $1.11/h，任意有库存的数据中心，150 GB Container Disk，不用 network volume。L40S 实测 OOM 并报告前不改 A100。
   - 或不提高上限，按 ≤ $33.72 授权：attempt 可行，但训练截止余量只有约 6.5%。
3. **存储**：final 在收尾显示两种模式评测完成后存入开发机，删除 relay 副本（存档计划）。初始化留在 relay。
4. **执行顺序**（授权后）：实时报价，授权，就绪检查，发行，session commit 并推送，准备 bundle，启动，收尾，final 存入开发机，结果（`ufl_seed2_result.py`，按第 6 节）。

本轮不签发、不发行、不运行付费会话；不合并 main；不启动第三个 seed；不自行修改项目上限。
