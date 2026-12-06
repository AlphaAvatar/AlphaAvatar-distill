# depth_end_residual_selection：设计与执行前准备（READY_FOR_REVIEW，2026-12-06）

Stage 1 深度结构初始化研究；恢复训练沿用现有 Stage 3 配方。

本轮只做设计、实现和执行前准备，花费 **$0**：
- 没有签发授权，没有创建付费资源；
- 没有正式选层、初始化构建、训练或评估；
- 没有删除或迁移任何受保护产物，没有提高上限、充值或购买存储。

设计文件：[`design.json`](../../../../configs/stages/stage-1/depth_end_residual_selection/design.json)。预算记录：
[`budget/decisions.md`](../../../../logs/stages/stage-1/depth_end_residual_selection/budget/decisions.md)。

## 0. 状态

- **实现和链路已齐备。** 包括：通用模块（`src/aadistill`）、选层会话、初始化交接、训练计划绑定、复用判定、对比分析、接续和收尾。
- **本轮新增的测试全部通过**（CPU，float64）：核心测试 11 个，本实验测试 29 个。核心全套测试中有 25 个当时因开发机磁盘不足被拒绝运行；清理开发机后重跑，已全部通过（§8）。bf16 下的逐位一致性只能在 pod 上验证，由正式选层会话开头的预检负责（§4）。
- **两个缺口需要维护者决定**（§7）：
  1. **资金。** 两个授权同时签发，缺 $3.25。按顺序签发时，只要选层实际花费不超过 $9.74，就没有缺口。
  2. **relay 存储。** 训练峰值时缺 10.19 GiB；选层阶段放得下。2026-12-06 清理开发机之后，把 relay 上约 11.2 GiB 的对象迁到开发机已经可以执行（§6），不必删除。
- **范围。**只准备这一种新增方法；J-BI 和其他残差指标没有扩展为新的实验组。局部残差实验的设计、结果和身份保持原样。
- **本实验名称和下文的组名：**
  - 新增方法称为**末端残差组**（代码里的臂名 `depth_end_residual`，对比时记作 F）；
  - 已有各组：D（KL 选层）、**纯梯度组**（G）、**真实 margin 组**（R），以及 depth_residual_selection 的**局部残差组**（E）。

## 1. 公式、搜索流程与旧实验的差异

### 1.1 公式

记号：

| 记号 | 含义 |
| --- | --- |
| S | 本轮删除前的当前学生：teacher 中存活的 block，按原顺序 |
| S\l | S 中实际旁路存活 block l；l 之后的所有存活 block 在变化后的输入上重新计算，一直到层堆栈末端 |
| H_end | 完整层堆栈末端、**final norm 之前**的残差流，即 final norm 的输入 |
| M_i | 第 i 个原始校准对话轮次的冻结评分位置，覆盖它的每个打包位置 |
| w_i | 该轮次原有的冻结权重 |
| x_i | 该轮次在 D 打包流中的实际上下文 |

    N_i(l; S) = Σ_{t∈M_i} ‖ H_end,t^{S\l}(x_i) − H_end,t^{S}(x_i) ‖₂²
    E_l^end(S) = Σ_{i=1}^{558} w_i · N_i(l; S)

- ‖·‖² 是在隐藏维度（2,560）上求和的平方 L2 范数。
- 每轮删除 E 最小的候选。
- 实现：`scripts/stages/stage-1/depth_end_residual_selection/metric.py`。逐轮次累计在 `EndResidualScorer.sums`，加权在 `scores_from`（`E = (self.w * num).sum(-1)`）。

### 1.2 七条定义及其实现

| # | 定义 | 实现位置 |
| --- | --- | --- |
| 1 | 参考是当前学生 S，每次删除后下一轮重新计算基准表示 | 每轮每条打包序列先做一次当前学生的前向（`end_residual.captured_end`），不保留上一轮的任何张量 |
| 2 | 每个候选都实际旁路，后续层一直运行到完整层堆栈末端 | `end_residual.end_without`：l 之后的**全部**存活 block 在 l 的输入上重新计算（`contribution.resumed_after_block`），再经过 final norm |
| 3 | 读出位置固定在 final norm 之前；若删除的是最后一个存活层，读删除后层堆栈的新末端 | 读数用 final norm 模块上的 hook，取它的输入；最后一个存活层被删除时，末端就是该层的输入，也就是新最后一层的输出 |
| 4 | 每个原始轮次先在全部评分位置上累计平方差，再乘冻结权重 | `sums`：形状为 `[候选, 轮次, 统计量]` 的 float64 张量，按打包序列逐条累加；之后才乘 w |
| 5 | 不除以窗口残差更新能量、隐藏状态能量、token 数或隐藏维度，不开平方 | `scores_from` 中没有任何除法；有测试断言 E 不等于除以能量的版本，也不等于 token 平均 |
| 6 | 不用固定的完整 Teacher 作每轮参考，不改成累计 Teacher 重建误差 | 参考始终取自当前学生的前向；有测试断言：删掉一层后，再以完整 teacher 为参考算出的分数与正式分数不同 |
| 7 | 前向精度与统计精度分开登记；统计先转 float64，再做减法、平方和累计 | 前向精度（pod 上为 bf16）记为 `forward_dtype`；`masked_end_sums` 先把选出的位置转为 float64，再做任何运算；有测试用 bf16 下减法和平方都会被舍入的值（1 − 2⁻⁹，(255/256)²）验证了这一点 |

- **上下文。** x_i 是该轮次在 D 打包流中的实际上下文，不为了评分改成独立、隔离的对话。
- **评分位置。** 前向覆盖整条打包序列；掩码只决定哪些位置的统计量被求和。
- **截断片段。** 被序列末尾截断的片段和它在下一条序列中的重读，各用自己的上下文；重复位置每出现在一个位置上就计一次。这与 D 的 KL 和 DMS 的 margin 规则相同。

### 1.3 搜索流程

- **起点与终点。** 从完整的 36 层开始，每轮删除一个分数最低的候选，直到剩 16 层，共 20 轮。
- **候选与并列。** 候选资格和并列规则沿用已有残差实验：
  - 每个存活 block 都是候选，没有首尾层保护，也没有 Keep 候选；
  - 并列时取分数最低者，再取 teacher 序号较小者（`contribution.greedy_removal`）；
  - 并列在最小值上的候选全部记录。
- **每轮的计算**，每条打包序列：
  - 先做一次当前学生的前向，记录每个存活 block 的输入，以及 final norm 的输入和输出；
  - 再对每个候选，用它记录下的输入重新计算其后所有存活 block。
- **前缀复用。** l 之前的 block 不读 l，所以 l 之前的计算可以复用。l 之后的隐藏状态和 key/value 一律重算：模型不开 KV 缓存（`use_cache=False`），注意力在变化后的输入上重新计算每个位置的 key 和 value。
- **复用必须与完整旁路前向一致：**
  - CPU float64 上，对多种删除集合下的每个候选逐位比对过；
  - pod 上的 bf16 情形由正式会话的预检负责（§4）。
- **日志与接续：**
  - 每轮提交后，把该轮完整记录原子写入搜索日志，每轮次的 float64 累计量按 sha256 绑定；
  - 中断后先按贪心规则和身份核对日志，回放已提交的轮次，再重新计算最后一轮的选择，必须**逐位**复现记录值，然后接着搜索；
  - 最多损失一轮：第 1 轮约 14.9 分钟，最后一轮约 3.5 分钟。

### 1.4 停机规则

- **绝对误差为零是合法结果**，不拒绝。本指标没有参考能量分母，所以局部残差组那条"参考能量过小即拒绝"的规则不再作为本组的停机条件。
- **以下情况拒绝本轮并保存证据**，搜索停下等待审核：
  - **非有限值**（`NumericalRefusal`，`refusal.json`，标记 `NUMERICAL_REFUSAL`）：记录候选、它的读出方式、轮次、各项累计量、当前学生、前向精度和执行条件；
  - **输入不完整**（`InputRefusal`，标记 `INPUT_REFUSAL`）：有轮次没有评分位置，计数或权重与打包序列对不上，或某条打包序列的结果缺候选或缺轮次；
  - **身份不一致**：搜索日志属于另一个身份时拒绝接续。身份涵盖指标规则、数据、teacher、21 个代码文件的字节、执行条件。
- **拒绝之后**不跳过、不置零、不重新归一化、不排除候选。

### 1.5 诊断（只用于解释，不参与选层、复筛或自动晋级）

以下各量取自同一次前向，每个候选每轮都记在搜索日志里：
- final norm 之后的表示误差：Σ_i w_i Σ_t ‖N(H^{S\l}) − N(H^S)‖²；
- 末端表示的余弦距离：先求每个位置的余弦距离，再在轮次内取平均，最后加权；
- 当前学生和候选的末端表示范数：每个位置的平均范数，以及加权能量；
- 按领域分开的 E；
- N_i = 0 的轮次数。

选层完成后，另外报告初始化在 DMS 偏好对上的响应偏好 margin，与其他四组一样，只作诊断。

### 1.6 与局部归一化残差组的差异

| 方面 | 局部残差组（depth_residual_selection） | 末端残差组（本实验） |
| --- | --- | --- |
| 测量位置 | 候选所在的局部窗口（相邻的三个存活 block）的输出 | 完整层堆栈末端、final norm 之前 |
| 归一化 | 每个轮次除以窗口的参考残差更新能量 ‖y − x‖² | 不归一化（绝对平方差） |
| 旁路后重算的层 | 窗口内候选之后的至多一个 block | 候选之后的**全部**存活 block |
| 参考 | 当前学生 | 当前学生（相同） |
| 校准流、权重、评分位置、片段规则 | D 的 | D 的（相同） |
| 停机规则 | 参考能量过小、非有限值 | 非有限值、输入不完整；零误差合法 |
| 每条打包序列的 block 前向总数（20 轮） | 1,040 | 7,620（7.3 倍） |

报告会写明以下三点：
- **受表示尺度影响。** final norm 之前的绝对平方差，受表示尺度影响：不同学生、不同位置的残差流幅度不同（final norm 正是为此把它归一化）。本轮没有测量真实 teacher 的末端范数，选层日志会逐轮记录。
- **增量小不等于累计偏离小。** 每轮的参考是已经删过层的学生；相对当前学生的增量变化小，不保证累计偏离 teacher 的程度小。
- **差异不能拆开归因。** 与局部残差组相比，本方案同时改变了测量位置和是否除以参考能量。两组结果的差异不能单独归因于其中任何一项。

本指标衡量的是表示扰动，不预先称为准确的推理贡献指标。初始化阶段的指标改善，也不代替恢复训练之后的验证。

## 2. 数据、配置与身份绑定

**校准数据**：完整复用 D 已登记的原始校准流，由 `data.load` 检查。

| 项 | 值 |
| --- | --- |
| 文件 | `calib.hybrid_d4_base@v2`，sha256 `c335032d…` |
| 规模 | 532 个样本，558 个轮次 |
| 打包身份 | `f134fa8c…`（shuffle `sha256_keyed_v1`，seed 20261105；`sequential_truncate_v1` 和 `prefix_restart_v1`；8,192 token；标准因果注意力） |
| 打包计数 | 79 条打包序列，636 段，78 个片段，644,493 个非 padding token |
| 评分位置 | `supervised_target_v1` 的预测位置，共 231,217 个（含 20,014 个重复位置） |
| 冻结权重 | 全集权重，sha256 `6850895a…`，逐项复用，总和 1.0 |

- **实测核对。** 在开发机 CPU 上读了真实数据：558 个轮次、79 条打包序列、231,217 个位置，78 个轮次跨两条序列，与上表一致；每个轮次至少有 1 个评分位置。对应测试为 `test_the_calibration_stream_is_d_s`。
- **不加入新数据。** 本组不增加任务或校准数据，不读 DMS 派生的偏好响应，也不读任何正确性或偏好标签。
- **加载器。** 直接调用 depth_residual_selection 的加载器，再对照本设计核对身份和计数，没有另写一套。

**训练与评测：**
- 种子 20260726，完整的 9,701 步。
- 训练计划模板（`plans/training_plan_template_depth_end_residual.json`）与 D 的 SOB1 训练单元相比，只有以下字段不同：
  - 运行名、学生路径、输出路径；
  - 初始化谱系（选层完成前为 `PENDING_BINDING`）。

  其余字段与 D 相同，`outside_declared` 为空：训练数据、packing、上下文、batch、损失、优化器、调度、可训练参数范围、评测。
- 选层完成后，计划由已提交的 COMPLETE 初始化记录推导而来（`plan.py adopt`，再用 `depth_merge/plan.py` 推导）。
- 评测协议与 D 相同：思考和非思考两种模式都完整报告，包括 570 题静态流体核心、其余各能力单元和终止行为。

**初始化**：沿用 D 的构造方式。
- 保留层直接使用 teacher 对应层的原始权重，每层只执行一次（`frozen_mapping.keep_blocks`，seed 20260726）；embedding、输出头和 final norm 也与 D 相同。
- 初始化记录依次经过 BUILT → ON_RELAY → COMPLETE 三个状态。
- 上传前先写好描述，并记录逐张量 digest。上传后用重新下载核验；接着完成 handoff；接管时复用已有记录。

**复用判定**（`reuse.py`）：新组初始化若与已有模型逐张量相同，还要核对训练配方、种子和评测协议。三者都一致时，复用已有的 final 和评测，不重复训练；本方法的搜索轨迹和初始化记录仍归本方法所有。
- **逐张量比对：**
  - D：用 D 初始化的逐张量 digest 文件比对；
  - 纯梯度组、真实 margin 组：比对 `model.safetensors` 的 sha256；
  - 局部残差组：比对 `model.safetensors` 的 sha256，再加逐张量 digest。
- **协议比对**（`protocol_differences`），要求以下各项一致：
  - 种子；
  - 评测协议；
  - 调度、训练数据和评测设置；
  - 单元配置只在声明的字段上不同。
- **现状。** 四个已有组都已核对为与本组模板协议一致。

**会话链**（study `DERS`，`launch.py`）：
- 两个会话类型：`ders_select`（选层与初始化）、`ders_train`（单种子训练与两种模式评测）。
- 授权工件绑定：
  - 两个设计文件；
  - 所有脚本的 sha256；
  - 会话类型的绑定记录：选层绑定校准文件和指标代码，训练绑定训练计划和初始化记录。
- pod 启动脚本里新增了 `stage1_depth_end_residual_selection` 分支，在 pod 上用自己的文件重新计算并核对这些绑定。

**对比**：F−D、F−G、F−R、F−E（`analysis.py`）。
- 方法：每题配对差异，加上按 558 个独立组做的百分位 95% 自助区间；单种子，仅作描述。
- 不设自动胜出规则、综合分数、晋级门槛或第二种子的自动启动条件。
- 与纯梯度组、真实 margin 组比较时，注明它们选层时读了 DMS 派生响应。
- 与局部残差组比较时，注明测量位置和归一化两项同时改变。

**已有实验不受影响**：
- depth_residual_selection 和 depth_margin_selection 的设计、代码、初始化记录、计划、运行记录和结果，与本轮起点 `f8fee05e` 逐字节相同；三个已有训练计划重新推导后，与已提交的文件逐字节相同。对应测试为 `test_the_earlier_experiments_designs_identities_and_records_are_unchanged`。
- 共享链路的登记只是新增，不改动已有组的行为：
  - `depth_merge` 的机构臂表、计划推导、训练驱动；
  - relay 保留规则；
  - pod 启动分支。

## 3. 已完成的实现与验证

**新增文件：**
- **通用模块** `src/aadistill/initialization/statistics/end_residual.py`：
  - 内容：final norm 读数、当前模型捕获、候选旁路后的全部后续层重算、按位置分组的 float64 统计；
  - 不含层号、维度或模型常量；final norm 模块由调用方通过架构 adapter 传入。
- **实验层** `scripts/stages/stage-1/depth_end_residual_selection/`：
  - 选层：`common`、`data`、`metric`、`search`、`teacher`、`inits`、`driver`；
  - 会话与训练：`launch`、`plan`、`training_design`、`reuse`、`analysis`；
  - 预算与存储：`proposal`、`storage_plan`。
- **配置** `configs/stages/stage-1/depth_end_residual_selection/`：`design.json`、`training_design.json`（生成）、`artifacts.json`。
- **记录** `logs/stages/stage-1/depth_end_residual_selection/`：
  - `plans/`：提议、账本、存储计划、训练计划模板；
  - `storage/`：relay 实时读数与清单；
  - `budget/decisions.md`。

**验证（CPU，tiny random Qwen3，float64；驱动演练用 float32）：**

| 要求 | 测试 |
| --- | --- |
| 实际旁路后的末端输出与评分实现一致 | `test_the_score_is_the_weighted_sum_of_end_errors_over_every_placement`：四种删除集合下每个候选的 E，与只用物理删层副本的独立前向算出的暴力结果一致（相对误差 1e-10） |
| 测量位置在 final norm 之前 | `test_the_end_is_the_final_norm_input`：读数等于最后一个存活 block 的输出；它的 final norm 逐位等于模型自己的输出，且不等于该输出本身 |
| 前缀复用与完整旁路前向逐位一致 | `test_the_prefix_reuse_equals_a_full_bypass_forward`：五种删除集合下每个候选，final norm 前后都逐位一致，并等于物理删层副本的末端 |
| 每轮参考来自当前学生 | `test_each_round_s_reference_is_the_current_student`、`test_no_state_of_an_earlier_student_is_reused`、`test_each_round_scores_the_student_it_holds` |
| 完整删除后，后续层用变化后的输入重算 | `test_every_later_block_reruns_and_nothing_before_the_candidate`：只有候选之后的存活 block 运行；`test_the_rerun_recomputes_attention_on_the_changed_input`：扰动位置 0 的输入会改变位置 5 的末端 |
| 删除最后一个存活层时读新末端 | `test_the_last_block_s_bypass_reads_the_new_end`（核心测试与实验测试各一个） |
| 轮次、评分位置、重复计数和冻结权重的聚合 | `test_the_order_is_per_turn_sums_then_weights_and_nothing_is_normalised`：E 恰好等于 Σ w·N；跨两条序列的轮次，其 N 等于两处之和；不等于能量归一化版本或 token 平均。另有 `test_the_mask_restricts_statistics_but_not_the_context`、`test_masked_end_sums_are_float64_sums_over_the_positions_only`、`test_the_calibration_stream_is_d_s` |
| 停机规则 | `test_zero_is_legal_and_ties_go_to_the_lower_index`、`test_non_finite_values_refuse_with_the_reviewer_s_record`、`test_incomplete_input_refuses`、`test_the_driver_saves_a_refusal_and_stops` |
| 中断接续恢复相同搜索状态 | `test_an_interrupted_search_resumes_to_the_uninterrupted_result`：删除顺序、每轮记录和累计量与不中断时相同，重算差为 0；`test_a_journal_of_another_identity_or_with_altered_sums_is_refused`；`test_a_change_of_one_compute_condition_refuses_the_old_journal` |
| 会话驱动 | `test_the_driver_selects_builds_and_resumes`（预检、搜索、初始化、接管复用）、`test_a_takeover_after_the_build_reuses_the_descriptor`、`test_restore_copies_the_journal_its_sums_and_the_init_record`、`test_a_preflight_mismatch_is_recorded_read_and_refused` |
| 复用与对比 | `test_reuse_needs_a_tensor_identical_init_and_the_same_protocol`（改学习率、种子、评测协议或 batch 中的任一项都拒绝复用）、`test_a_reuse_record_binds_the_source_and_keeps_this_method_s_identity`、`test_the_analysis_reads_five_conditions_and_never_a_reused_one_as_independent` |
| 原实验不受影响 | `test_registering_the_arm_changes_no_existing_arm`、`test_the_earlier_experiments_designs_identities_and_records_are_unchanged`、`test_the_training_design_and_the_template_are_the_generated_ones` |

**会话链（$0）：**
- `launch.py budget` 对两个会话类型都通过（fundable，没有问题项）。
- 按运行时的计价方式（$1.11/h 全包）：`ders_select` $7.9794，在 $7.99 上限内；`ders_train` $33.0481，在 $33.05 上限内。

测试结果见 §8。

## 4. 尚未在 GPU 上验证的内容，以及正式会话中的预检

**尚未在 GPU 上验证：**
- **bf16 下的逐位一致性。** 即复用前缀后重算最多 35 个后续 block 得到的末端，与完整旁路前向逐位相同。CPU float64 上已逐位验证。局部残差组的 bf16 预检在 L40S 上 4 种情况全部逐位一致，但那里重算的只有窗口内一个 block。本组重算的层数多得多，所以必须重新验证。
- **真实 teacher 上的读数位置**：读数等于 final norm 的输入，且 final norm 作用后等于模型输出。
- **实际耗时。** block 前向 16.45 ms 是实测，每个候选的准备与统计开销用的是 8.44 ms × 1.25，其中 ×1.25 是假设值。第 1 轮约 14.9 分钟。会话通过搜索日志里每轮的耗时、以及每条打包序列写一次的 `progress.json` 来测量。
- **显存。** 估计 10.7 GiB，L40S 约有 44 GiB。
- **全零 E 和大量并列在真实模型上是否出现。** 规则已经定好：零合法，并列取较小序号。

**正式选层会话中的预检**（`driver.preflight`）：在第 1 轮之前、bf16 下、第一条打包序列上执行，不另开预检会话。
1. **读数位置。** 捕获到的末端必须逐位等于最后一个 block 的输出；final norm 作用于它的结果，必须逐位等于模型自己的末层隐藏状态。
2. **前缀复用。** 以下五种情况，复用前缀算出的末端都必须与完整旁路前向逐位相同：
   - 完整 teacher 的第一层、中间层、最后一层；
   - 删除一层之后的中间层；
   - 删除最后一层之后的新最后一层。
3. **不一致时的处理。** 记录差异元素数、最大差、近似舍入尺度上的最大差、两条路径各自能否逐位复现，以及读法和执行条件。读法分三种：执行路径不确定、浮点舍入尺度、实现可疑。随后会话拒绝运行，标记 `PREFLIGHT_MISMATCH`。标准不放宽。
4. **不参与把关的项。** final norm 之后的比较只记录，不作为门槛。

## 5. 预算（只读核验，未签发）

**两个会话类型：**

| 会话 | 内容 | 预计 | 单次硬上限 | 累计上限（所有尝试） | 收尾预留 |
| --- | --- | ---: | ---: | ---: | ---: |
| `ders_select` | 选层 36→16 与初始化 | $5.18 | $7.99 | $11.99（×1.5） | $1.00 |
| `ders_train` | 单种子恢复训练与两种模式评测 | $16.71 | $33.05 | $44.62（×1.35） | $1.00 |

- **合计：**预计实际花费 $21.89；授权容量 $56.61，加收尾预留 $2.00，共 **$58.61**。
- **选层不沿用旧局部窗口选层的耗时。**
  - 每轮每条打包序列的 block 前向数是 k + k(k−1)/2，20 轮合计 7,620 个；
  - 79 条打包序列 × 16.45 ms，再加每个候选的准备与统计开销 10.55 ms，搜索预计 172.4 分钟（上界 258.6 分钟）；
  - 会话预计花费 $4.07，再加一次放弃的 pod 拉取 $1.11（见第 1 阶段经验记录"Pod setup time is a property of the draw"）。
- **训练沿用链路的计价模型**（D 实测 4.83 s/step）。对照：局部残差组的同配方训练实际是 4.86 s/step、843.3 分钟、$15.6089。
- **实时账本**（2026-12-06 11:03:40 UTC，只读；10:49:23 的第一次读数与此相同）：

  | 项 | 值 |
  | --- | --- |
  | 已计费 | $1,254.3909 |
  | 承诺支出 | $1,254.6397 |
  | 项目上限 | $1,310 |
  | 剩余 | **$55.3603** |
  | 余额 | $105.61 |
  | 当前花费速率 | $0/h，无 pod，无存储卷 |
  | 未关闭授权占用 | $0（所有授权都已关闭） |

- **缺口：**
  - 两个授权同时签发：缺 **$3.25**；
  - 按顺序签发（先签选层，收尾关闭、余额作废，重读账本后再签训练）：只要选层实际花费不超过 **$9.74**，训练授权的 $45.62（含预留）就放得下。选层预计 $5.18，即使单次会话花到硬上限 $7.99 也够；但若需要第二次选层尝试、累计超过 $9.74，就不够。

## 6. 存储计划

**relay 实时读数**（2026-12-06 10:48:26 UTC，用 LFS batch 接口二分探测，不存入任何数据）：剩余 **33.656 GiB**，已用 53.866 GiB。开发机剩余 41.62 GiB（2026-12-06 清理之后；清理前 3.48 GiB）。

| 时点（按对象出现的顺序） | 本组在 relay 上同时持有 | 剩余 | 对 1 GiB 余量 |
| --- | ---: | ---: | ---: |
| 1. 选层完成，初始化已交接 | 3.79 GiB | 29.86 | 放得下 |
| 2. 两个存档点交叠（新存档点上传并核验时） | 42.85 GiB | −9.19 | **缺 10.19 GiB** |
| 3. final 上传并交接，最后一个存档点仍在 | 30.82 GiB | 2.84 | 放得下 |
| 4. 最后一个存档点删除，收尾归档 | 11.44 GiB | 22.21 | — |
| 5. 长期保留：初始化 + final + 归档 | 11.32 GiB | 22.33 | — |

- **轮换规则不变。**两份存档点交叠轮换。final 在最后一个存档点仍存在时上传，验证通过后才删存档点。训练重试从本组最新的有效存档点接续。
- **去向：**
  - **初始化与 final** 都留在 relay，供后续评审和可能的第二种子使用。这是提议的放置方式，等待批准。
  - **证据**进开发机：选层不超过 0.5 GiB，训练约 0.15 GiB；之后开发机剩 40.97 GiB。
  - **小记录**提交到仓库。

**训练峰值缺 10.19 GiB。以下是可选方案，本轮都不执行：**

| 方案 | 腾出 | 峰值余量 | 说明 |
| --- | ---: | ---: | --- |
| R1：局部残差组的 final + 初始化 | 11.20 GiB | +1.01 GiB | 两者都是唯一副本；保留多久本来就是待决事项（depth_residual_selection REPORT.md §9） |
| R2：DMS 两个初始化 + 局部残差组的初始化 | 11.20 GiB | +1.01 GiB | 真实 margin 组的第二种子尚未决定，它要从 relay 读取初始化 |
| R3：局部残差组的 final + 纯梯度组的初始化 | 11.20 GiB | +1.01 GiB | 纯梯度组没有计划中的第二种子 |
| R4：购买 relay 存储 ≥ 10.2 GiB | — | — | 本轮不授权 |
| R5：先做选层，训练等存储决定后再做 | — | — | 选层放得下；训练会话的 relay 闸门不满足就拒绝启动。若初始化与已有组逐张量相同，就不需要训练，也就没有峰值 |

- **R1–R3 现在都能迁到开发机，不必删除。**2026-12-06 维护者退役了开发机上 6 个权重文件（37.44 GiB；`logs/maintenance/decisions.md`，墓碑 `devbox_20261206_*`），开发机从 3.48 GiB 升到 41.62 GiB。证据放进去之后剩 40.97 GiB；迁入 11.2 GiB 后仍剩 29.77 GiB，超过 3.5 GiB 的余量。这样 relay 上的对象只换位置，仍保留一份核验过的副本。

**若维护者选择迁移（而不是删除或购买），执行步骤如下：**
1. 开发机空间已经够了（2026-12-06 清理之后），这一步已完成。
2. 从 relay 下载要迁移的对象，逐个文件按记录重新计算哈希。
3. 更新存储记录（`storage/finals_*.json`、初始化记录）里登记的位置。
4. 查墓碑清单里目标路径有没有旧墓碑，有就撤回（第 1 阶段经验记录 "A relocation back to a tombstoned path"）。
5. 删除 relay 副本，写墓碑，再复核两端。
6. 运行 `tests/docs/test_storage_inventory.py`。

以上步骤按 depth_margin_selection option A 的既有流程执行，且在没有 pod 运行时进行；之后由训练会话的 relay 闸门实时复核。

- **记录修正。**relay 清单里，局部残差组的 final 原来显示为"未分类"，因为保留规则表里没有对应条目。本轮补上了 KEEP 条目，没有改动任何对象。

## 7. 需要维护者决定的事

1. **指标与流程。**是否批准：§1 的公式和七条定义、停机规则（零合法；非有限值、输入不完整、身份不一致时拒绝）、预检标准（逐位），以及诊断的地位（不参与决策）。
2. **资金：**
   - 同时签发两个授权，缺 $3.25；
   - 按顺序签发，选层实际花费不超过 $9.74 时没有缺口；
   - 或调整其中某个会话类型的累计上限倍数。

   不提高项目上限，不充值，不复用已关闭授权的余额。
3. **存储（训练峰值缺 10.19 GiB）：**
   - 在 R1–R3 中选一个，**迁到开发机**（现在可执行，不删除任何产物）或退役（需先过保留审核）；
   - 或 R4（购买存储）；
   - 或 R5（先做选层，训练等存储决定）。
4. **新组初始化和 final 的放置。**是否确认放在 relay，供评审和可能的第二种子使用。
5. **此前未决的相关事项：**
   - 局部残差组初始化和 final 的保留期限（与第 3 项相关）；
   - 真实 margin 组是否做第二种子，以及 DMS 两个初始化的去留。

批准后，执行顺序为：正式选层 → 初始化构建与身份核验 → 复用判定 → 完整单种子恢复训练 → 两种模式完整评估 → 对比报告与收尾。新组完成后，把五组的结果、差值、区间、结构、成本和行为表现整理给维护者，由维护者决定哪个方法训练第二个种子。本轮不替维护者作这个决定，也不提前启动第二个种子。

## 8. 本轮的验证与记录

| 套件 | 结果 |
| --- | --- |
| 核心全套测试（`pytest tests/`，一次，15.3 分钟） | 4,185 通过，96 失败，50 跳过。失败分两组：(a) `test_cuda_surface_preserved` 71 个，这次运行开始于补登核心改动声明之前；补登后单独重跑该文件，90 个全部通过。(b) `tests/integration/test_simulator_restore.py` 25 个，pod 环境模拟器要求所在文件系统至少 20 GiB 空闲，开发机当时只有约 4 GiB，于是拒绝运行。2026-12-06 清理开发机（42 GiB 空闲）后重跑该文件，36 个全部通过 |
| 本实验测试（`scripts/stages/stage-1/depth_end_residual_selection/tests`） | 29 个全部通过 |
| 局部残差实验测试（历史测试，因本轮改动了它依赖的共享登记而运行） | 33 个全部通过 |
| GPU 验证 | 未进行（§4） |

**对已有记录和测试的修正**（都不改动已有实验的设计、身份或运行记录）：
- **核心改动声明。**局部残差实验当时新增了核心模块 `window_residual.py`，但没有在 `tests/architecture/test_cuda_surface_preserved.py` 的核心改动声明里登记。上次报告里那 71 个"早已存在"的失败就是这个原因。本轮补登了它，并注明是迟补；同时登记了本轮的 `end_residual.py`。该文件 90 个测试现在全部通过。
- **局部残差实验的登记测试。**`test_registering_the_arm_changes_no_existing_arm` 原来断言机构臂表"相对起点只多了 depth_residual 一项"，本轮新增一组后必然失败。现在改为只核对起点时已有的各组未变，意图相同。该实验的会话身份只绑定实验脚本、不含测试文件，所以不受影响。
- **项目索引中两个已完成实验的状态。**`stage_attribution` 里，局部残差实验原来停留在"APPROVED … $0 so far"，纯梯度/真实 margin 实验原来停留在"RUNNING 2026-12-04"，都已更正为 COMPLETE。
- **relay 保留规则。**补上局部残差组 final 的 KEEP 条目，并更新其初始化条目的说明。
