# FL-Next（后一保留层补位）：V3-MSE-R-FL-Next 与 V3-MSE-U-FL-Next 的训练前准备

**状态（2026-12-20 UTC）：COMPLETE，维护者已审阅接受。** `v3_mse_fl_next_train_20261219_124641` 一次 attempt 完成全部计划内容：两臂引擎检查 PASS，各 9,701 步训练，final 落盘，两种模式评测。收尾 COMPLETE，pod 已删除且 provider 确认不存在，账户上没有 pod 和 volume。结果为单 seed、探索性；R 仍是 Stage 1 深度基线；不合并 main。

**FL-Next 正式收尾（维护者 2026-12-20，第二次审阅）**：接受 4aefc215 的五项文字修订，本轮不再增加文字修订、训练、评测或诊断。深度选层及前后补位规则的探索到此结束；下一项工作是原版 U-FL 的第二个训练 seed（[`UFL_SEED2.md`](UFL_SEED2.md)）。

**维护者审阅（2026-12-20）**：
- 接受本轮的训练执行、主要结果、评测绑定和资源收尾。
- 上一轮审阅（`5ef62f2f`）要求的恢复选择与容量计算两处修复（第四次修订：发行前检查认可的保存点就是真实恢复会取的那个；relay 所需空间按该保存点之后的轮转计算）已确认进入实际发行代码，相关问题关闭。
- 本次只做 $0 的报告文字修订：结论范围、流体分轴、解码速率、第 0 步验证、生成行为。不重训、不重评、不追加 GPU 诊断，不重跑核心全量。
- 研究优先级决定：不为 R-FL-Next、U-FL-Next 追加第二个 seed，不用后一层补位替换现有方案。这不代表确认 U-FL-Next 与 U-FL 等效，也不证明后一层补位普遍劣于前一层。
- R 继续作为 Stage 1 深度基线，Stage 1 保持 OPEN。final、初始化和证据按现有登记保留。本轮授权的剩余额度（$19.2547）不用于自动开始新工作。暂不合并 main，等待下一项研究决定。

**正式结果**（`results/fl_next_result.json`，冻结分析方案；eval-set-1 的 570 题静态流体核心，按 558 个独立组做配对 bootstrap，95% 区间。区间只描述两个固定 checkpoint 上的题目抽样，不含训练随机性。单 seed；eval-set-1 已在开发中暴露（development-exposed），不是盲测；未做多重比较校正）：

| 模式 | R-FL-Next | R-FL | U-FL-Next | U-FL | R | V3-MSE-R |
| --- | --- | --- | --- | --- | --- | --- |
| 思考 | 108/570（18.95%） | 144（25.26%） | 135（23.68%） | 146（25.61%） | 120（21.05%） | 143（25.09%） |
| 非思考 | 113/570（19.82%） | 145（25.44%） | 131（22.98%） | 141（24.74%） | 97（17.02%） | 146（25.61%） |

| 模式 | R-FL-Next − R-FL | U-FL-Next − U-FL | R-FL-Next − R | U-FL-Next − R |
| --- | --- | --- | --- | --- |
| 思考 | −6.32 pp [−9.74, −2.84] | −1.93 pp [−5.63, +1.76] | −2.11 pp [−5.50, +1.23] | +2.63 pp [−1.04, +6.24] |
| 非思考 | −5.61 pp [−9.40, −1.76] | −1.75 pp [−5.46, +1.93] | +2.81 pp [−0.70, +6.27] | +5.96 pp [+2.47, +9.47] |

- **逐题变化**（原臂对、新臂错 / 反向）：R-FL-Next 思考 71 / 35，非思考 76 / 44；U-FL-Next 思考 61 / 50，非思考 59 / 49。
- **流体分轴**（形式核心 714 题；依次为任务内演绎、归纳规则发现、组合泛化、抽象类比、交互适应；括号内为原臂）：
  - R-FL-Next 思考 63 / 9 / 32 / 4 / 5（75 / 25 / 38 / 6 / 3），非思考 64 / 11 / 34 / 4 / 9（77 / 18 / 46 / 4 / 7）；
  - U-FL-Next 思考 71 / 14 / 44 / 6 / 6（65 / 26 / 53 / 2 / 5），非思考 72 / 17 / 38 / 4 / 11（60 / 25 / 48 / 8 / 14）。
  - 思考模式下，按减少的正确题数，两臂最大的下降均出现在归纳规则发现：R-FL-Next −16（任务内演绎 −12、组合泛化 −6、抽象类比 −2、交互适应 +2），U-FL-Next −12（组合泛化 −9、任务内演绎 +6、抽象类比 +4、交互适应 +1）。
  - 非思考模式两臂分别描述：R-FL-Next 任务内演绎 −13、组合泛化 −12、归纳规则发现 −7（抽象类比 0、交互适应 +2）；U-FL-Next 组合泛化 −10、归纳规则发现 −8、任务内演绎 +12（抽象类比 −4、交互适应 −3）。
  - 以上是分轴计数的描述，不作统一的机制归因。
- **支持类单元**（思考 / 非思考；括号内为原臂）：
  - R-FL-Next：GSM8K 0.18 / 0.10（0.18 / 0.07）；多跳阅读 0.59 / 0.66（0.60 / 0.69）；基于给定证据的阅读 0.70 / 0.71（0.73 / 0.81）；证据条件下的拒答配对 0.20 / 0.22（0.13 / 0.20）；训练内样本回归 82 / 76（84 / 77）。
  - U-FL-Next：GSM8K 0.37 / 0.19（0.34 / 0.17）；多跳阅读 0.55 / 0.65（0.61 / 0.71）；基于给定证据的阅读 0.69 / 0.80（0.69 / 0.74）；证据条件下的拒答配对 0.17 / 0.18（0.15 / 0.12）；训练内样本回归 102 / 80（92 / 82）。
- **生成行为**（570 题静态核心；自然终止 / 重复或退化终止 / 达到上下文上限，括号内为原臂）：
  - 思考：R-FL-Next 298 / 193 / 79（319 / 166 / 85）；U-FL-Next 333 / 165 / 72（334 / 149 / 87）。
  - 非思考：R-FL-Next 504 / 66 / 0（513 / 57 / 0）；U-FL-Next 512 / 58 / 0（513 / 57 / 0）。
  - 静态核心生成 token 合计：思考模式 R-FL-Next 2,450,020（R-FL 2,544,974，−3.7%），U-FL-Next 2,352,023（U-FL 2,460,465，−4.4%）；非思考模式 R-FL-Next 439,966（445,592），U-FL-Next 436,455（434,957）。
  - 并列阅读：思考模式下两臂生成的 token 较少，同时重复或退化终止增加（R-FL-Next +27，U-FL-Next +16），达到上下文上限的生成减少（−6、−15），自然终止没有增加（−21、−1）；准确率没有提高（R-FL-Next 两种模式均下降，U-FL-Next 点估计略低、未与零区分）。因此 token 减少不读作效率提升。
  - 达到上下文上限的生成在长度上右删失（记录的长度只是下限），这些生成也计入上面的 token 合计。
  - 本次记录的单轮解码速率中位数接近（570 题静态核心，token/s）：思考模式 R-FL-Next 7.60（R-FL 7.42）、U-FL-Next 8.48（U-FL 8.45）；非思考模式 R-FL-Next 19.54（19.69）、U-FL-Next 19.68（19.99）。这是逐轮的解码速率，不表示速度等效，也不代表整个任务的吞吐量。
- **训练期验证**（教师强制，只作诊断，不代替正式评测）：
  - 第 1,212 至 9,701 步：两臂在每个验证节点上 CE、KD、hidden MSE 都高于原臂。最终（第 9,701 步）R-FL-Next 0.547 / 0.408 / 0.167（R-FL 0.527 / 0.389 / 0.160），U-FL-Next 0.504 / 0.367 / 0.149（U-FL 0.500 / 0.361 / 0.148）。
  - 第 0 步（未训练的初始化，另列）：hidden MSE R-FL-Next 约 6.40，R-FL 约 253,146；U-FL-Next 约 124,163，U-FL 约 267.47。同一步 CE：R-FL-Next 15.00（R-FL 12.00），U-FL-Next 10.76（U-FL 9.56）。
  - 描述性观察：R-FL-Next 第 0 步的 hidden MSE 远低于 R-FL，但在相同恢复预算下最终推理表现更低；U-FL-Next 第 0 步远高于 U-FL，最终与 U-FL 未区分。初始 hidden MSE 更低，不保证相同恢复预算下最终推理表现更好。这里不把差异单独归因于 T6，也不表示初始的数值异常没有影响。
- **一致性**（按冻结方案只并列描述，不做交互检验）：两种选层下，后一保留层补位的点估计在两种模式都低于前一保留层补位。R-FL 下差距约 6 pp，区间不含 0；U-FL 下约 2 pp，区间含 0，单 seed 无法区分（不等于等价）。
- **结论**：在本次 seed、固定恢复预算和循环 + MSE 配方下，后一保留层补位没有显示总体收益。R-FL-Next 相对 R-FL 的两种模式均出现下降；U-FL-Next 点估计略低，但差值未与零区分，不构成等效证明。相对 R，R-FL-Next 两种模式都未区分；U-FL-Next 非思考模式高于 R（+5.96 pp，区间不含 0），思考模式未区分。
  - 范围：单 seed、探索性；eval-set-1 已在开发中暴露；区间是固定 checkpoint 上按题目组的 bootstrap，只反映题目抽样，不含训练随机性；未做多重比较校正。
  - 不扩大为"后一层补位普遍更差"。

**费用**：训练会话 $53.6149（GPU $52.9499，$2.18/h；200 GB 盘 $0.6650；1,457.34 分钟）。预计 $55.43，授权 $72.86，一次 attempt。

**模型与证据位置**：
- **final**（按计划留在 relay `AlphaAvatar/aadistill-artifacts`，`final.json` 已校验）：
  - R-FL-Next `model.safetensors` `3ebf4979…`：`durable/stage1_depth_recurrence/depth_loop_rfl_next_mse/depth_loop_rfl_next_mse-s20260726/final/3ebf49798913dc75`；
  - U-FL-Next `b152b15e…`：`durable/stage1_depth_recurrence/depth_loop_ufl_next_mse/depth_loop_ufl_next_mse-s20260726/final/b152b15eac25a389`。
  - 保存记录：`logs/stages/stage-1/depth_recurrence/storage/finals_depth_loop_{rfl,ufl}_next_mse.json`。
- **save point**：每臂 8 个（第 1,104 至 8,832 步）都在下一个交接后从 relay 删除并确认已不存在。
- **初始化**：仍是原 FL 的未训练权重，作为输入留在 relay（与原臂共用同一物理对象）。
- **证据**：`logs/stages/stage-1/depth_recurrence/runs/v3_mse_fl_next_train_20261219_124641/`，包括 evidence（按两臂分目录，54 个文件）、closeout、runtime、governance。完整的生成记录在开发机 `~/aad-artifacts/stage1_depth_recurrence/v3_mse_fl_next_train_20261219_124641/store`。

**资源**：pod `nffoa0jov81h9r` 于 2026-12-20 13:08:07Z 删除，provider 确认不存在；watchdog 以 `pod_gone` 结束；收尾对账和 13:10Z 的直接查询都显示账户上 0 个 pod、0 个 network volume。

**此前状态（2026-12-19 UTC）：AUTHORIZED（维护者 2026-12-19 给出完整执行授权）。发行前 $0 修复已完成（第三、四次修订：relay 比归档证据更新时的恢复依据；检查与真实恢复一致），等待 U-FL-Merge 完整收尾后按第 10 节执行。**

- **依据**：
  - 维护者 2026-12-18 简报；
  - 2026-12-19 修订要求：接受科学方案，并要求补完开发机清理、旧 FL final 迁移适配、固定引用、报价阶段与发行前检查（第 13 节）；
  - 2026-12-19 第二次修订要求：接受第一次修订已完成的部分；发行前检查要用待发行 attempt 的真实上下文（第 13.2 节）。
- **启动条件**：本轮的双路训练（`v3_mse_fl_next_train`）只在三件事都落实后才能发行：
  1. U-FL-Merge 完成训练、两种模式评测和收尾；
  2. 本修订审核通过；
  3. 充值和新的预算授权到位。
- **执行环境**：本轮在单独的 git worktree 中准备。正在运行的 U-FL-Merge 的冻结设计、训练计划、证据、运行目录和 pod 都没有被修改或借用（第 6 节）。

本文件是本轮唯一的主报告。

## 0. 摘要

**研究问题（冻结，维护者 2026-12-19 已接受）**：以下条件都不变：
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

- **核心**：新增函数 `layer_merge.spans_to_next_kept_block`，配置驱动，不含层号、模型名或实验名。修订没有再改核心。
- **实例模块** `fl_next.py`：
  - 映射与边界核对、两份循环配置、执行设置、两份初始化执行记录；
  - 训练设计及其逐字段差异，两份实际训练计划及其逐叶差异；
  - 修订新增：旧 FL final 的迁移对象与门槛、按阶段的报价与资金、发行前检查、命令模板。
- **启动器接入**：双路 kind `v3_mse_fl_next_train`，复用 FL 轮已验证的双路流程；修订新增发行前检查钩子 `issue_checks`（第 6 节）。
- **迁移入口**：`relocate_dms_option_a.py --fl-next-final ARM`，复用既有迁移流程（第 8.3 节）。
- **开发机清理**：已执行，实测净释放 1.023 GiB（第 8.2 节）。
- **定向验证**：本轮 34 个测试（修订新增 14 个），受影响的既有测试 378 个通过（第 5、12 节）。

**关键事实**：

- **边界核对**：简报的 4 项全部成立。
  - R-FL：T0 由 2 次变 1 次，T6 由 4 次变 1 次。
  - U-FL：T6 由 2 次变 3 次，T35 由 1 次变 2 次。
- **权重与身份**：两臂的 `model.safetensors` 与原臂逐字节相同，relay 副本是同一个物理对象，因此不上传任何东西。新配置只有 `layer_to_block` 不同，所以执行身份（权重 + 配置）不同。
- **训练计划**：各与原臂计划比较 584 个叶子，变化 67 个，全部在声明字段内。修订没有改动设计或计划文件（第 4 节，第 13 节）。

**预算（第 7 节）**：

- 预计 **$55.43**；单次及累计上限 **$72.8696**；收尾预留 **$1.00**。
- Merge 仍在运行，因此资金只能给出规划数（标注为 PLANNING）。项目上限缺口为 $31.07（Merge 按预计）至 $41.73（Merge 按上限），余额缺口为 $31.42 至 $42.08。
- **建议充值 $45，项目上限 $1,465 → $1,510。** Merge 收尾后，报价改用它的实际收尾费用与当时的账本、上限和余额。

**存储（第 8 节）**：

- **relay**：Merge 收尾后余量 46.96 GiB，双路需要 59.49 GiB，不迁移则缺 12.53 GiB。按已接受的方向把两个 FL final 迁到开发机后，余量为 **2.40 GiB**。
- **开发机**：清理后，扣除所有尚未发生的必要写入，最低一档剩 **2.36 GiB**，满足 2 GiB 余量。这些写入包括 Merge 证据、Merge final 归档、两个 FL final 迁入和双路证据，均按登记上限计算。新 final 留在 relay。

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

**新测试**：`scripts/stages/stage-1/depth_recurrence/tests/test_fl_next.py`。首轮 22 个，逐项对应简报第 5 节的要求，见下面列表。修订后共 34 个，全部通过；其中首轮的存储与资金算术测试由按阶段的测试取代，见第 12 节。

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
- **存储与资金**：修订中改为按阶段的测试（第 12 节）。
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
- `pair_disk_gb = 200`（第 8.5 节）。
- `issue_checks`：本 kind 的发行前检查（见下）。

**链路登记**：

- `depth_merge/common.py`：ARMS 两项，`FL_NEXT_DESIGN`。
- `depth_merge/plan.py`：执行文件。
- `depth_recurrence/schedule.py`：base `RFLN`、`UFLN`，派生交给 `fl_next`。

**共享代码的改动**：`depth_merge/session.py` 的 `Variant` 新增两个可选字段，默认都为空：

- `pair_disk_gb`（首轮）：双路 kind 若登记了值，就以它作为整台 pod 的 Container Disk；未登记的 kind 不变（FL 双路仍为 300 GB）。
- `issue_checks`（修订）：见下面的发行前检查。

**引擎检查**：每臂在自己的会话中、训练前运行（`mode: run`，记录路径各自独立）。结果不成立时，该会话不训练任何东西（RUN_FAILED），收集证据并删除 pod。

**发行前检查**（第一次修订新增；第二次修订改为检查待发行 attempt 的真实上下文，第 13 节）：

- **钩子**：`depth_merge/session.py` 的 `Variant` 新增可选字段 `issue_checks`（kind → 检查函数），默认为空，其他 kind 的发行路径不变。
- **注册**：`depth_recurrence/launch.py` 为本 kind 登记 `fl_next_ready(arm, request)`，即 `fl_next.ready_for_issue`。
- **行为**：`issue` 先读本 kind 的累计额度（envelope）和实时持仓，再把待发行 attempt 的上下文交给检查。上下文包括：所选的臂、请求的上限 `--hard-cap-usd`、恢复来源 `--resume-from`、读到的授权、envelope 和持仓。检查不成立，就在写出任何 artifact 之前、在 $0 拒绝；成立时把结果写在 artifact 旁边（`governance/readiness.json`），随会话提交记录下来。
- **命令行**：`fl_next.py ready` 接受同样的上下文（`--arm`、`--resume-from`、`--hard-cap-usd`）。不带上限时，取授权此刻允许的最大值，即本臂的单次上限与累计额度剩余部分中较小的一个，向下取整到分。

检查分七项，各自独立，一项不能代替另一项：

| 检查 | 内容 |
| --- | --- |
| `merge_complete` | U-FL-Merge 收尾 COMPLETE，且收尾记录显示**这个** final 在其训练计划下完成两种模式评测（`ufl_merge.retire_problems`） |
| `no_pod` | 账户上没有任何 pod。读快照中未过滤的 pod 列表：持仓读数会过滤掉"预期中"的 pod，不能用它判断"没有 pod"。"没有 pod"也不代替 Merge 完整收尾 |
| `arms_bound` | 本次 attempt 训练的每一臂：计划由它自己的 init 记录推导（路径与 sha256），计划绑定该记录的执行身份，权重是原臂的，计划要求在会话中运行自己的引擎检查、不复用任何既有 PASS；整套准备检查（`fl_next.py check`）成立 |
| `resume_basis` | 首次双路 attempt：不需要恢复。单臂接续需满足：(1) 恢复记录属于本臂，且显示双路曾释放本臂（`session.single_arm_problems`）；(2) 记录绑定到所给的 archive（`resume_state_for`）；(3) 用 pod 恢复函数自己的选择逻辑 `train_driver.savepoint_choice`，读归档证据和 relay 列表，确定 pod 实际会恢复的保存点。这段逻辑是从 `restore_savepoint` 拆出来的，没有副作用。检查只在这个保存点满足以下全部条件时通过：在证据所记步数或其后；通过 `_listed_problem`（计划步、路径、已校验、LFS 一致、内容探测）；属于同一 run（同一步文件一致，较新步 `resume_identity.json` 相同）。如果 pod 会选中一个完整但非法的较新候选（例如非计划步），检查直接拒绝，不假定 pod 会回退。证据记有 final 时，relay 上须有已校验的 final。检查不写证据、不删除对象 |
| `relay_room` | relay **当前**余量覆盖本次 attempt 还要写入的部分（`relay_basis`）。先读出 relay 上每臂已有、且可被恢复实际采用的保存点和 final：`relay_state` 加内容探测 `session.restorable_content`，与启动门槛 `relay_room` 用同一读法；权重对、小文件内容不对的对象仍计入实时用量，但不推进步数、不减少后续上传预算、不提前算释放空间。再按剩余轮转算需要（`training_relay_need`；双路用 `pair_relay_need`）。已有对象已在实时用量里，不重复要求；检查只读，不删除任何对象 |
| `dev_box` | 开发机扣除所有尚未发生的必要写入后，每一档都保留至少 2 GiB（第 8.2 节）。任一臂未完成时，为下一次会话预留其证据上限（`arms_done` 按臂判断）。启动器的证据空间检查不代替这一项 |
| `funding` | 用发行方自己的检查判断本次 attempt：(1) 请求的上限不超过本臂（或双路）的单次上限（`session_terms`）；(2) 上限加预留落在累计额度剩余、项目上限剩余和余额之内（`reserve_problems`、`funding_problems`）；(3) attempt 本身可行（`session.attempt`：单臂只能接续、不超过此刻可用额度、剩余工作在可买的分钟内）。不再要求整轮最初的 $72.8696 + $1，也不绕过累计上限 |

**实际 dry-run**（2026-12-19T07:35Z，第一次修订时）：用真实入口 `launch.py issue --kind v3_mse_fl_next_train --run-id v3_mse_fl_next_train_20261219_080000 --expected-usd 55.43 --hard-cap-usd 72.86 --dry-run --out <scratch>/auth.json`。返回码 11，在 $0 拒绝，没有写出任何文件。拒绝理由：

- `merge_complete`：Merge 仍在运行，尚无封存的 final；
- `no_pod`：账户上有 Merge 的 pod `q9llnlcynjis03`；
- `relay_room`：当前余量 23.86 GiB，需要 59.49 GiB；
- `funding`：项目上限差 $41.73，余额差 $42.07（规划数）。

`arms_bound` 和 `dev_box` 两项通过。

第二次修订后，`issue` 先做发行方原有的持仓读取（不带"预期中的 pod"）。因此 Merge 运行期间，它会先以"账户上有 pod"在 $0 拒绝，再轮到七项检查；第 10 节的 shell 核对就是这个结果。七项检查在合法接续和各种拒绝情形下的表现，由真实 `issue --arm … --resume-from … --dry-run` 入口的测试验证（第 12 节）。

## 7. 报价与资金

**报价**：`results/fl_next_quote.json`（schema v2），提案 `plans/proposal_v3_mse_fl_next_train.json`。数值标签：
- **实测**：读自已提交记录或实时读数；
- **推导**：对实测值的算术，规则已注明；
- **规划**：会被后来的记录取代的数，已注明。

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

**资金按 Merge 的阶段计算**（`fl_next.funding`；修订第 4 项）：

- **项目上限、已提交额和余额**：都读自实时持仓 `project_position.position`。项目上限取最新授权记录（`derive_budget.latest_project_cap`），已提交额包含账本和 provider 账单。充值或经记录的上限调整，下一次读取就会反映出来；提案的 `project_cumulative_cap_usd` 也取这个读数，不再写死 $1,465。
- **Merge 运行中**（当前）：只能给规划数，标为 PLANNING。项目剩余 = 当前上限 − Merge 发行前的已提交额（读自其授权记录）− Merge 的预计或上限；余额 = 当前余额 −（Merge 的情形 − 其 watchdog 已累计）。
- **Merge 收尾后**：改用实际数，标为 ACTUAL。Merge 的费用取收尾记录 `closeout/outcome.json :: money.all_in_usd`（账本数）。它已包含在持仓的已提交额中，不再单独扣一次，也不再用"现在减启动时间"计算。原来的预计和上限两种情形只作为历史规划依据保留，不冒充收尾后的报价。

**当前读数**（只读，2026-12-19T07:34:57Z）：

- 项目上限 $1,465；已提交 $1,417.1678；剩余 $47.8322；余额 $48.21。
- U-FL-Merge 在运行，watchdog 已累计 $21.58（发行时授权 $38.00，预计 $27.34，预留 $1.00 收尾时释放）。

**本轮需要**：上限 + 预留 = **$73.8696**，须同时落在项目剩余和余额之内。

| Merge 收尾后的规划情形 | Merge 花费 | 项目剩余 | 上限缺口 | 余额 | 余额缺口 |
| --- | --- | --- | --- | --- | --- |
| Merge 按预计 | $27.34 | $42.80 | $31.07 | $42.45 | $31.42 |
| Merge 按其上限 | $38.00 | $32.14 | $41.73 | $31.79 | $42.08 |

**建议**：

- 充值 **$45**，同时把项目上限提高 **$45**（$1,465 → **$1,510**）。两项缺口各自向上取整到 $5，按最坏情形（Merge 用满上限）计。
- Merge 收尾后，`quote --live --write` 自动改用实际数；充值或调整上限后再读一次，缺口应为 0。

**资金在发行前是待满足条件，不影响 $0 准备**。新费用和项目上限由维护者审核后授权；我不自行修改项目上限。

## 8. 存储方案

**原则**（修订第 4 项）：每次报价都按"当前实测状态 + 尚未发生的写入和释放"计算（`relay_terms`、`dev_box_terms`）。

- **已发生的写入**：已经在实时读数里，记 0，不再扣。
- **已发生的释放**：对象已不在读数里，不再算作可释放。
- **已在 relay 上的收尾归档**：已在读数里，不再加。

这些状态读自收尾记录、留存记录和迁移记录（`merge_state`、`fl_finals_state`、`pair_closed_out`）。Merge 运行中、已收尾未归档、已归档、两个 FL final 已迁移，这四个阶段读出的结果一致，测试逐一核对（第 12 节）。

**读取时间**：2026-12-19T07:35Z。relay 读三项：LFS 列表、余量二分、整个仓库树中每个 LFS 路径的对象 sha256 与引用数，全部只读。开发机用 `shutil.disk_usage`。

### 8.1 relay

| 项 | GiB |
| --- | --- |
| 容量 | 87.52 |
| 当前已用 / 余量 | 63.66 / **23.86** |
| 尚未发生的释放：Merge 的保存点、init（既有门槛） | −23.23（均无共享对象） |
| 尚未发生的写入：Merge 收尾归档（Merge 运行中且 relay 上没有时按上限计） | +0.125 |
| Merge 收尾后已用 / 余量 | 40.55 / **46.96** |
| 双路需要（`session.pair_relay_need`） | 59.49 |
| 不迁移时 | **缺 12.53** |
| 两个 FL final 迁走后释放（各 7.465，无共享对象） | +14.93 |
| 迁移后余量 | **+2.40** |

- **释放量按对象计**：一个对象只有在仓库树里引用它的所有路径都被删除时才算释放（`releasable`）。仍被其他路径引用的对象列为 `shared_objects_kept`，本次读数中没有这种对象。
- **Merge 的 final**：训练结束时写入 relay，归档后由既有门槛删除，到双路开始时净值为 0。
- **新 final**：双路会话后留在 relay，占用 FL final 腾出的位置。
- **本轮准备不动 Merge 的任何 relay 对象**，也不占用它保存点持久化需要的空间。
- **不考虑**：购买 HF 存储或 Network Volume（未授权）；删除受保护或历史权重；把保存点放在开发机（上传带宽约 0.72 MB/s，恢复要数小时）。

### 8.2 开发机（与另一项目共用文件系统，数字会变）

**清理**（修订第 1 项；记录：`logs/stages/stage-1/depth_recurrence/storage/fl_next_dev_box_cleanup.json`）：

| 删除对象 | 核对 | 实测释放（df 前后） |
| --- | --- | --- |
| 本次准备的两个临时 git 克隆（agent 会话目录 `clean/`、`clean2/`） | 两个克隆都干净：无未提交或未跟踪文件，无 stash，无仅本地的提交；HEAD `63b86106`、`6821f684` 都在 origin 研究分支上，可随时重新克隆 | **1,098,678,272 B（1.023 GiB）** |
| `~/aad-scratch/h1pa_packs_readback`（H1-PA 数据包的回读缓存） | 4 个载荷文件与 `artifacts/` 下的规范副本 sha256 相同；8 个 HF 下载缓存元数据可重建；没有代码读取，没有记录引用 | 81,920 B（载荷是规范副本的硬链接，删除路径只释放元数据块） |
| 本轮 worktree（`~/AlphaAvatar-distill-next`） | 没有修改或未跟踪文件，没有仅本地的提交；HEAD `4430fca9` 在 origin 上 | 418,017,280 B（0.389 GiB；2026-12-19T07:52Z） |
| **合计** | | **1,516,777,472 B（1.413 GiB）** |

**审计后保留**（逐项核对消费者、规范副本与证据完整性，不按"是否被文本引用"决定）：

- **`.scratch/research_a`**（2.95 GB）：文件都有逐字节相同的副本，很多就是同一 inode 的硬链接。但有活的消费者读取这些路径：
  - `depth_margin_selection/pairs.py` 用 `.scratch/research_a/*/store/generation/...` 读取 R 的选层配对数据；
  - `configs/stages/stage-1/reasoning_inheritance/design.json` 按路径和 sha256 固定了这里的两个教师评测归档。
  - 删除会破坏读取方和冻结固定，而且大多是共享 inode，释放不了多少空间。
- **`~/aad-scratch` 其余 226 项**（1.20 GB）：
  - 581 MB 在仓库和持久存储中都没有逐字节相同的副本，属于唯一证据。主要是 `h1gen_20261022_190653` 的 278.5 MiB 生成输入，以及 `stage0_calvol` 的 114.8 MiB 检索与 battery 存储。
  - 另有 27 项被代码读取（podsim、sessions、启动器 scratch 根），94 项被记录引用。
- **发现但未处理的重复**：`tool_pool` 的 `training.tasks.jsonl` 有两份相同文件（0.575 GiB，sha256 `b24047e7…`）。一份在 `artifacts/` 的候选目录，一份在 `data/` 的登记数据集，各自被自己的记录引用。维护者 2026-12-19 决定保持原样，不改成硬链接。
- **本轮 worktree**：第一次修订推送后删除，df 实测释放 418,017,280 B。第二次修订时临时重建，推送后再次删除。

**尚未发生的必要写入与各档剩余**（读取 2026-12-19T07:35:25Z：可用 27.684 GiB；Merge scratch 已有 74.1 MB）：

| 依次发生的写入 | 写入量（GiB） | 之后剩余（GiB） |
| --- | --- | --- |
| Merge 其余证据：登记上限 1.5 GiB 减去 scratch 已有部分 | 1.431 | 26.253 |
| Merge final 归档到开发机（其归档计划） | 7.465 | 18.788 |
| R-FL final 迁入（迁移） | 7.465 | 11.323 |
| U-FL final 迁入（迁移） | 7.465 | 3.858 |
| 双路会话证据（登记上限） | 1.500 | **2.358** |

- **结论**：最低一档 2.358 GiB ≥ 2 GiB，余量满足，没有缺口。删除 worktree 后（2026-12-19T07:52Z，可用 28.06 GiB），同一张表的最低一档为 2.737 GiB。证据量用登记上限（`session.evidence_bound_gib`），不用历史实测证据量代替。
- **按臂预留**（第二次修订）：表中最后一行是"下一次会话的证据"。只要任一臂未完成，就预留它（`arms_done`）；一臂完成不代表两臂完成。
- **写入顺序**：先完成 Merge 的收尾和 final 归档，再迁入 FL final。迁移工具的 fetch 门槛（`relocation_fetch_problems`）会实时重算整张表：任何一档低于 2 GiB 就不下载。
- **新 final**：留在 relay，不写入开发机。
- **已在开发机长期保留**（受保护，永不删除）：R 的 init 与两个 final、V3-MSE-R 的 final、U-FL-Merge 的 init。

### 8.3 两个旧 FL final 迁到开发机（修订第 2 项：已实现并验证，尚未执行）

**入口**：复用既有迁移流程 `scripts/maintenance/consolidation/relocate_dms_option_a.py`，新增一个选项 `--fl-next-final ARM`，不另建框架。

迁移对象由 `fl_next.relocation_object` 生成，每项都读自记录：

| | R-FL final | U-FL final |
| --- | --- | --- |
| 臂 | `depth_loop_rfl_mse` | `depth_loop_ufl_mse` |
| 封存记录 | `runs/v3_mse_fl_train_20261215_153450/evidence/depth_loop_rfl_mse/depth_loop_rfl_mse-s20260726/final.json` | 同目录下 `depth_loop_ufl_mse` |
| relay 前缀 | `.../depth_loop_rfl_mse-s20260726/final/30cf71155f6c8c3a` | `.../depth_loop_ufl_mse-s20260726/final/ae09d2776e6b1a29` |
| `model.safetensors` | `30cf71155f6c8c3a…`（8,015,427,400 B） | `ae09d2776e6b1a29…`（8,015,427,400 B） |
| 完整清单 | `config.json`、`generation_config.json`、`model.safetensors`、`run_completion.json`，共 8,015,444,931 B | 同样 4 个文件，共 8,015,444,934 B |
| 结构核对 | 2,003,851,776 个参数，F32，36 个逻辑层 | 同 |
| 留存记录 | `storage/finals_depth_loop_rfl_mse.json` | `storage/finals_depth_loop_ufl_mse.json` |

- **结构核对的来源**：参数数取自原臂循环 init 记录，层数取自循环配置，dtype 由每个参数的字节数推出。
- **身份绑定**：weights 的 sha256 同时等于封存的 `final.json` 和固定的 `results/v3_mse_fl_result.json :: units.{RFL,UFL}.final_sha256`。迁移记录写到 `storage/relocation_fl_next.json`，tombstone 前缀为 `relay_fl_next_<arm>_final`。

**流程**（与既有对象相同）：下载 → 按完整清单逐文件重新哈希 → 读回 safetensors 头和一个张量，按配置在 meta device 上做结构核对 → 更新留存登记 → 写迁移记录 → 先写 tombstone → 删 relay 副本 → 确认不在 relay → 再次哈希本地副本。

**门槛**：

- **`--fetch`**：`relocation_fetch_problems`，即整张开发机表实时重算后每一档仍 ≥ 2 GiB。另有工具自身的检查：relay 副本按记录在位，且 LFS sha256 一致。
- **`--retire`**（删除 relay 副本）：`relocation_retire_problems`，满足以下两条：
  - 已有 `v3_mse_fl_next_train` 的维护者授权（即本修订审核通过）；
  - U-FL-Merge 收尾 COMPLETE，且其 final 两种模式都已评测。

  另有工具自身的三条检查：账户上没有 pod；开发机副本此刻重新哈希仍等于清单，且已读回；先写 tombstone。

**当前 dry-run**（只读，2026-12-19）：

- 两个对象的 relay 副本都按记录在位：4 个路径齐全，weights 的 LFS sha256 一致。
- fetch 门槛此刻可以通过。仍按命令顺序，等 Merge 收尾归档后再下载。
- retire 门槛按预期拒绝：本 kind 尚无授权；Merge 仍在运行。

**当前不动 Merge 所需的任何 relay 对象**，也没有下载或删除任何东西。

### 8.4 共享物理对象

- **init**：两臂读取原臂的选择 init，同一个已校验的 relay 副本，不上传。
- **教师与数据**：同一 pod 上两臂共享一份教师快照、一份 A-MIX 数据包（来自 relay 的 transfer 前缀）。
- **环境**：一个镜像，加 relay 上的 wheelhouse。
- **评测**：一份评测 battery。

### 8.5 Container Disk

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

**来源与验证**：命令模板只有一个来源 `fl_next.commands()`，提案里写入同一份。测试把模板送进真实的解析与 dry-run 路径（第 12 节）：

- `grant`：走 `session.main`，只替换写文件那一步；
- `issue`：首次双路发行和单臂接续 `--arm … --resume-from …`，都走真实的 dry-run 发行路径；
- `ready`：走真实命令行，带上 attempt 的参数；
- `launch`：先像 `session.main` 一样取出启动器参数，再交给 runner 的真实解析器，并跑三个门槛：每臂一张 GPU、GPU 数与价格在授权内、Container Disk 不超过本 kind 的值；
- 迁移：走真实的 `relocate_dms_option_a.main`。

**shell 写法**（第二次修订修正）：原写法 `PY="PYTHONPATH=… .venv/bin/python"; $PY …` 不能按预期执行。变量展开后，shell 把 `PYTHONPATH=…` 当作命令名，不会设置环境变量。现在改为先 `export PYTHONPATH`，再调用解释器；占位符都写成 shell 变量，不再用 `<…>`。

整段已在开发机上核对：`bash -n` 语法检查通过；前置部分实际执行，并用其中几条 $0 命令确认能进入真实入口（第 12 节）。

```bash
cd ~/AlphaAvatar-distill
export PYTHONPATH=src:scripts:scripts/stages/stage-1
PY=.venv/bin/python
L=scripts/stages/stage-1/depth_recurrence/launch.py
R=scripts/maintenance/consolidation/relocate_dms_option_a.py
F=scripts/stages/stage-1/depth_recurrence/fl_next.py
K=v3_mse_fl_next_train
EXPECTED=55.43            # 首次双路：预计费用
CAP=72.86                 # 首次双路：上限 $72.8696 向下取整到分
NEWCAP=1510               # 维护者决定的项目上限（决定里设定了才用）
DECISION='维护者决定原文'

# 1. Merge 收尾并归档后：实时报价（只读）
$PY $F quote --live --write
# 2-3. 两个 FL final：dry-run，再下载到开发机（门槛：开发机表每档 ≥ 2 GiB）
for A in depth_loop_rfl_mse depth_loop_ufl_mse; do $PY $R --fl-next-final $A && $PY $R --fl-next-final $A --fetch || break; done
# 4. 维护者授权（双路 kind 不带 --arms；--project-cap-usd 只在决定设定新上限时带）
$PY $L grant --kind $K --decision "$DECISION" --granted-by maintainer --project-cap-usd $NEWCAP
git add -A logs && git commit -m "FL-Next: maintainer grant of $K" && git push origin HEAD:research/reasoning-inheritance
# 5. 删除两个 FL final 的 relay 副本（门槛：授权、Merge COMPLETE 且已评测、无 pod、本地重新哈希、先写 tombstone）
for A in depth_loop_rfl_mse depth_loop_ufl_mse; do $PY $R --fl-next-final $A --retire || break; done
# 6-7. 发行：先记录本次 attempt 的检查（实时，$0），再发行（issue 会对同一 attempt 再查一次，并写 governance/readiness.json）
RUN=${K}_$(date -u +%Y%m%d_%H%M%S)
$PY $F ready --live --write --hard-cap-usd $CAP
$PY $L issue --kind $K --run-id $RUN --expected-usd $EXPECTED --hard-cap-usd $CAP
# 8. 会话提交
git add -A logs/stages/stage-1/depth_recurrence/runs/$RUN && git commit -m "session commit: $RUN" && git push origin HEAD:research/reasoning-inheritance
C=$(git rev-parse HEAD); C8=${C:0:8}
# 9. 打包会话提交
$PY -c "from pathlib import Path; from stages.phase_c1 import bundle as B; B.stage_bundle(Path('.'), '$C', workdir=Path('$HOME/aad-artifacts/stage1_depth_recurrence/$RUN/bundle_stage'))"
# 10. dry-run（scratch 目录，不进运行目录）
SCRATCH=$(mktemp -d)
$PY $L issue --kind $K --run-id $RUN --expected-usd $EXPECTED --hard-cap-usd $CAP --dry-run --out $SCRATCH/auth.json
$PY $L launch --kind $K --run-id $RUN --session-commit $C --bundle aad_autoinit_$C8.bundle --scr $SCRATCH/scr \
    --max-price 2.22 --gpu-count 2 --disk-gb 200 --create-attempts 144 --create-retry-seconds 300 \
    --dry-run --authorization $SCRATCH/auth.json
# 11. 启动（在 tmux 中运行，stdin 接 /dev/null）
$PY $L launch --kind $K --run-id $RUN --session-commit $C --bundle aad_autoinit_$C8.bundle \
    --scr $HOME/aad-artifacts/stage1_depth_recurrence/$RUN --max-price 2.22 --gpu-count 2 --disk-gb 200 \
    --create-attempts 144 --create-retry-seconds 300 < /dev/null; echo EXIT=$?
# 12. 收尾
$PY $L closeout --kind $K --run-id $RUN --scr $HOME/aad-artifacts/stage1_depth_recurrence/$RUN
```

**之后某一臂的接续**：只在双路释放了该臂、而该臂未完成时进行。上限取该臂自己的单次上限与累计额度剩余部分中较小的一个；单臂接续用 1 张 GPU、150 GB。

```bash
ARM=depth_loop_ufl_next_mse                                     # 未完成的臂
PREV=v3_mse_fl_next_train_YYYYMMDD_HHMMSS                       # 释放了该臂的上一次会话
RUN=${K}_$(date -u +%Y%m%d_%H%M%S)
ARCHIVE=$($PY $L stage-resume --kind $K --arm $ARM --run-id $RUN --from $HOME/aad-artifacts/stage1_depth_recurrence/$PREV | tail -1)
ARMCAP=36.01              # ≤ 该臂单次上限 $36.0138，且 ≤ 累计额度剩余；EXPECTED 取实时报价
$PY $F ready --live --write --arm $ARM --resume-from "$ARCHIVE" --hard-cap-usd $ARMCAP
$PY $L issue --kind $K --arm $ARM --resume-from "$ARCHIVE" --run-id $RUN --expected-usd $EXPECTED --hard-cap-usd $ARMCAP
# 会话提交、打包、dry-run 同上；launch 带 --arm $ARM --resume-from "$ARCHIVE"，--max-price 1.11 --gpu-count 1 --disk-gb 150
```

参数说明：

- `--max-price 2.22`：整台 pod 的价格，即 2 × $1.11。
- `--gpu-count 2`：每臂一张 GPU；不写或写 1，启动门槛会拒绝双路会话。
- `--hard-cap-usd 72.86`：首次双路上限 $72.8696 向下取整到分。
- `--create-attempts 144 --create-retry-seconds 300`：12 小时的获取窗口，与 U-FL-Merge 相同，期间不计费。

## 11. 待授权事项（维护者）

1. **审核第二次修订**：发行前检查改用待发行 attempt 的真实上下文，包括资金、relay、恢复依据和按臂的证据预留（第 6 节、第 13.2 节），以及可执行的命令（第 10 节）。第一次修订的其余部分已于 2026-12-19 接受。
2. **资金**：
   - 充值（建议 $45）；
   - 项目上限 $1,465 → $1,510；
   - `v3_mse_fl_next_train` 的预计 $55.43、单次及累计上限 $72.8696、收尾预留 $1.00；
   - 硬件：一台 secure pod，2 张 L40S，每张 ≤ $1.11/h，任意有库存的数据中心，Container Disk ≤ 200 GB，不用 Network Volume。
3. **执行顺序**（审核通过后）：
   1. Merge 完成训练、两种模式评测和收尾，final 归档到开发机；
   2. 实时报价；
   3. 下载两个 FL final；
   4. 授权；
   5. 删除两个 FL final 的 relay 副本；
   6. 发行前检查；
   7. 发行与启动。

不签发、不发行、不运行本轮付费会话；不合并 main；不启动第二个 seed；不自行修改项目上限。

## 12. 验证结果明细

所有测试都在开发机上的本 worktree 中运行，使用仓库 `.venv`。

**首轮（2026-12-18）**：

| 测试集 | 结果 | 说明 |
| --- | --- | --- |
| `test_fl_next.py`（首轮 22 个） | 22 通过 | 第 5 节 |
| `tests/initialization/test_layer_merge.py` | 22 通过 | 含新增 span 测试 6 个 |
| `tests/architecture/test_cuda_surface_preserved.py` | 96 通过 | 本轮核心变更已声明（`0094f9d7` 起） |
| `depth_recurrence/tests`、`depth_merge/tests/test_depth_merge.py`、`test_pair_session.py`、`test_split.py` | 314 通过 | 启动器 kind 清单测试按惯例加入新 kind |
| 文档、状态、运行布局、会话架构、预算记录、存储清单 | 524 通过，30 跳过 | `running` 行措辞已修正；一个失败只出现在 worktree（未跟踪数据文件），链接后通过 |

**修订（2026-12-19）**：

- **`test_fl_next.py` 共 34 个，全部通过**。首轮两个旧的存储与资金算术测试被替换；新增 14 个：

| 新测试 | 覆盖 |
| --- | --- |
| 合法迁移（R-FL、U-FL 各一） | 在临时记录副本上走真实迁移工具的 `--fetch` 和 `--retire`，只把网络、字节和账户换成替身。之后以下检查都成立：本轮 20 个固定、Merge 设计对 U-FL 留存记录的固定、`imported`、对照结果身份、整套准备检查；设计与计划文件不变 |
| 身份改变、缺迁移链、核验不完整 | 都被拒绝，具体四种情况：① 记录换了权重，且伪造一步"已核验"的改写；② 没有迁移记录；③ 读回未通过；④ 非留存记录的导入（训练计划）被改 |
| 删除步骤未复查 | relay 副本删除后，本地复查不一致：被拒绝 |
| 迁移对象 | 完整清单等于封存记录，sha256 等于固定结果；工具自身的清单检查通过；当前 retire 门槛按预期拒绝；非 FL 臂被拒绝 |
| fetch 门槛 | 开发机表任一档低于余量就不下载 |
| 开发机按阶段 | 同一物理过程在 Merge 运行、已收尾、已归档、两个 FL final 先后迁入时读出相同的最低档，不重复扣除 |
| relay 按阶段 | 已释放的不再计入，已存在的归档不再增加，共享对象不算释放；迁移后的余量在各阶段一致 |
| 资金 | 运行中为规划数；收尾后读实际费用且不重复扣除；充值或上限调整后缺口为 0，提案带出新上限 |
| Merge 状态读取 | 按收尾与归档记录判断阶段与实际费用 |
| 发行前检查 | "没有 pod"不代替 Merge 完整收尾；预期中的 pod 仍算 pod；relay 只认当前余量；开发机表不被启动器的证据检查代替；资金缺口拒绝 |
| 绑定 | 计划改为复用引擎 PASS 或指向另一份 init 记录时被拒绝 |
| 发行钩子 | 走真实 `issue --dry-run`：检查不成立时在写出 artifact 前拒绝；成立时把检查结果写在 artifact 旁边 |
| 命令模板 | `grant`、`launch`（含 `--gpu-count 2`、dry-run 变体）、迁移 dry-run 都走真实解析路径；去掉 `--gpu-count 2` 时被拒绝 |

- **变异检查**：七处逐一改坏，都被至少一个测试抓住，改动后都已还原。
  - 留存导入不经核验直接放行；
  - 不检查身份；
  - 归档后仍扣 Merge final；
  - 共享对象算作释放；
  - 实际费用重复扣除；
  - 发行忽略检查；
  - relay 把尚未发生的释放算作当前余量。
- **受影响的既有测试**：共 378 个，全部通过：
  - `scripts/maintenance/migration/tests/test_relay_storage_tools.py`
  - `scripts/shared/tests/test_artifact_location.py`
  - `depth_margin_selection/tests/test_margin_diag.py`
  - `depth_merge/tests/` 全部
  - `depth_recurrence/tests/` 全部
- **文档与状态**：运行 `tests/docs`、`tests/runtime` 的运行约定与运行布局、`test_session_architecture.py`、`test_pod_script_paths.py`、`test_session_kind_dispatch.py`、`test_budget_records.py`，结果 574 通过、30 跳过、1 失败。失败的是 `test_every_cited_path_including_untracked_really_exists`，原因与首轮相同：3 个未跟踪的 `data/` 文件只在主工作区。临时链接这 3 个文件后该测试通过，链接已删除。
- **核心未改**：本修订没有改 `src/aadistill`，CUDA 表面测试不受影响，不重跑核心全量；也没有 GPU 探针。
- **Merge 未受影响**：主工作区与本 worktree 中 `ufl_merge_train` 的发行条件哈希相同（`54f81f31…`，17 项），冻结计划 `c3fc2974…` 两边都能逐字节重新推导，Merge 设计的固定检查为空。
- **实际 dry-run**：发行路径一次（第 6 节）、迁移工具两次（第 8.3 节），都只读，$0。

**第二次修订（2026-12-19）**：

- **`test_fl_next.py` 共 44 个，全部通过。** 新增 10 个：

| 新测试 | 覆盖 |
| --- | --- |
| 审核给出的反例 | 项目上限 $1,510、Merge 按预计、首次 attempt 花费 $30。单臂接续 $36.01 加 $1 预留，落在本 kind 剩余 $42.8696 和项目剩余 $57.8016 之内：通过。按旧规则要求 $73.8696 会拒绝。双路按全额上限、超出累计额度剩余、超出本臂单次上限、项目或余额不足：都拒绝 |
| 接续的 relay 需要 | relay 已有第 4,416 步的合法保存点时，需要量等于启动门槛对同一状态的计算，小于空状态的需要 |
| 无效恢复 | 都被拒绝：relay 上没有任何对象；文件（恢复身份）不一致；只有更早的保存点；双路未释放该臂；证据属于另一臂；archive 没有恢复记录；单臂不带恢复来源 |
| 按臂完成 | 首次两臂未完成 → 接续 A 完成 → B 待接续：`arms_done` 只记 A；为 B 预留证据上限，之后仍留 ≥ 2 GiB，少 1 字节即不满足；B 完成后预留为 0 |
| 真实 `issue --arm … --resume-from … --dry-run` | 合法接续：返回 0；`readiness.json` 记录上限 $36.01、需要 $37.01、恢复来源；artifact 条件绑定该臂与 archive（命令由 `commands()` 生成） |
| 同一入口的三种拒绝 | 预算不足、恢复身份不一致、relay 空间不足：返回 11，不写 artifact，拒绝理由分别是 `funding`、`resume_basis`、`relay_room` |
| 同一入口的首次双路 | 首次双路仍按 $72.86 与 59.49 GiB 检查；空间或资金不足时拒绝 |
| `ready` 命令行 | `--arm`、`--resume-from`、`--hard-cap-usd` 进入检查；超出本臂上限时返回 1 |

- **只读**：所有接续测试都把 relay 删除函数替换为一调用就失败。检查从不删除对象。
- **变异检查**：以下五处逐一改坏，都被测试抓住，改动后都已还原：资金改回整轮上限；relay 需要改回空状态；不比较恢复身份；任一 COMPLETE 收尾都算两臂完成；发行时不传 attempt 上下文。
- **修复前后**（同一反例，旧代码取自 `4430fca9`）：

| 项 | 修复前 | 修复后 |
| --- | --- | --- |
| 资金 | 需要 $73.8696，项目和余额各差 $16.07：拒绝 | 上限 $36.01（本臂单次上限 $36.0138），需要 $37.01；本 kind 剩余 $42.8696，项目剩余 $57.8016：通过 |
| relay（已有第 4,416 步保存点） | 按空状态要求 40.00 GiB | 按剩余轮转要求 20.50 GiB，恢复依据成立 |
| 开发机（A 已完成、B 待接续） | `pair_closed_out` 命中 A 的 COMPLETE，下一次会话证据预留为 0 | `arms_done` 只记 A，为 B 预留 1,610,612,736 B（1.5 GiB） |

- **受影响的既有测试**：结果见第 13.2 节。

**第四次修订（2026-12-19，检查与真实恢复保持一致）**：

- **`test_fl_next.py` 共 56 个，全部通过**。新增 5 个：
  - **审核反例 1**：证据到第 7,728 步，relay 上 7,728 合法，8,832 的权重和 optimizer LFS 都对、路径齐全，但一个小文件内容不符。真实恢复取 7,728。发行前检查和启动门槛 `relay_room` 都按 7,728 之后的轮转要求 20.50 GiB，不再是 8.47 GiB；坏的 8,832 计为不可复用对象。
  - **审核反例 2**：证据到第 4,416 步，relay 上 4,416 合法，另有完整但非计划步的 5,000。真实恢复会取 5,000，检查拒绝。
  - **不变量**（三种情形参数化）：只要检查通过，它认可的就是真实恢复会取的保存点，且该保存点合法、不早于证据、属于同一 run。
- **原有测试保持通过**："证据 4,416、relay 合法 5,520"的接续、同一步恢复、资金、增量空间、证据预留。
- **内容探测替身改为如实比对**：只有 relay 在该前缀确实持有的文件才算完整。检查仍只允许探测，不删除、不改写证据。真实恢复仍要先下载并重新哈希，之后才采纳。
- **变异检查**：五处逐一改坏，都被测试抓住，改动后都已还原：检查不做内容探测；启动门槛不做内容探测；`relay_state` 忽略内容结果；恢复所选保存点不经合法性检查；恢复点早于证据仍放行。
- **修复前后**（旧代码取自 `5ef62f2f`）：

| 情形 | 修复前 | 修复后 |
| --- | --- | --- |
| 证据 7,728；relay 合法 7,728，加上小文件内容不符的 8,832 | 检查通过；relay 状态计为 [7728, 8832]；按 8.47 GiB 要求，低估约 12.03 GiB | 检查通过；relay 状态计为 [7728]；检查与启动门槛都按 20.50 GiB 要求；真实恢复取 7,728 |
| 证据 4,416；relay 合法 4,416，加上完整但非计划步的 5,000 | 检查通过，而真实恢复取 5,000 | 拒绝："the pod's restore would take step 5000, which is not one of this unit's planned save points" |

- **共享代码改动**：
  - `train_driver.py`：把 `restore_savepoint` 的选择部分拆成 `savepoint_choice`，行为不变，相关恢复测试全部通过；
  - `single_operator_budget/launch.py`：`relay_state` 新增可选参数 `content`，默认不变；
  - `depth_merge/session.py`：`relay_room` 用 `restorable_content` 读取 relay 状态。
- **受影响的测试**：depth_recurrence、depth_merge、single_operator_budget、teacher_parent_initialization（takeover 与 teacher_parent），合计 443 个通过。其中一个既有测试替身了 `relay_state`，按新参数更新了签名。

**第三次修订（2026-12-19，发行前最后的 $0 修复）**：

- **`test_fl_next.py` 共 51 个，全部通过**。新增 7 个：
  - **relay 比归档证据更新**：证据到第 4,416 步，relay 上只有完整、合法、恢复身份相同的第 5,520 步保存点。检查通过；relay 需要按第 5,520 步之后的轮转计算；证据不被改写。用 pod 的真实恢复入口 `train_driver.restore_savepoint` 在同一状态下恢复，取到的也是第 5,520 步。另一种情况：较新的保存点不完整、证据自己的保存点完整时，检查与真实恢复都取证据那一步。
  - **5 种拒绝**：较新保存点的恢复身份不同、内容不完整、无法读取、不是计划步、LFS 对象不一致。
  - **真实 `issue --arm … --resume-from … --dry-run`**：较新的合法保存点返回 0，`readiness.json` 记下 relay 持有第 5,520 步；恢复身份不同时返回 11，理由是 `resume_basis`。
- **原有测试保持通过**：同一步恢复、资金、增量空间、证据预留。所有检查都只允许 relay 的内容探测，删除、上传、下载一调用就让测试失败。
- **变异检查**：四处逐一改坏，都被测试抓住，改动后都已还原：较新保存点不核对恢复身份；不做内容探测；改回要求同一步；只看步数大小。
- **修复前后**：

| 情形 | 修复前（`adce2008`） | 修复后 |
| --- | --- | --- |
| 证据到 4,416，relay 有合法 5,520，4,416 已正常轮转删除 | 拒绝："no verified save point at step 4416 on the relay (held: [5520])" | 通过；relay 需要 20.50 GiB；pod 恢复取第 5,520 步 |
| 同上，但 5,520 的恢复身份不同 | 拒绝 | 拒绝："carries another resume identity than the evidence's at step 4416" |

- **受影响的测试**：depth_recurrence 全部 297 个通过。

## 13. 修订记录（2026-12-19，维护者修订要求）

| 项 | 问题 | 处理 |
| --- | --- | --- |
| 1 开发机清理 | 最低一档按证据上限只剩 1.60 GiB；原清理建议按"是否被文本引用"判断 | 删除本次的两个临时克隆和一个已核对的重复缓存，df 实测净释放 1.023 GiB；历史 scratch 逐项核对消费者、规范副本和唯一证据后保留。报价改为不重复扣除已发生的写入。最低一档 2.358 GiB，满足 2 GiB 余量（第 8.2 节） |
| 2 FL final 迁移 | 原报告写"工具流程待批准时接入" | 已实现并验证：迁移入口、完整对象清单、身份绑定、两道门槛、命令和测试。实际下载与删除 relay 副本都未执行（第 8.3 节） |
| 3 固定引用 | `fl_next_design.json` 固定了两个 FL final 留存记录的 sha256，迁移会改写这两个文件，原 `pin_problems()` 和 `imported()` 会拒绝合法迁移；Merge 设计对 U-FL 留存记录也有同样问题 | 新增共享函数 `artifact_location.pinned_record_holds`，在既有 `follows` 上加两项核对：迁移链每一步都是同一个 final 的已核验步骤；记录仍指向封存的文件。`fl_next` 和 `ufl_merge` 的固定检查都只对留存类导入使用它，其他导入仍要求逐字节相同。不跳过哈希，不假定旧位置仍在，不只换 sha |
| 4 报价阶段 | `dev_box_terms()` 无条件再扣 Merge final、Merge 证据和两个 FL final；资金用"现在减启动时间"；项目上限写死 | 改为"当前实测状态 + 尚未发生的写入和释放"。relay 按对象和共享情况计算释放；资金在 Merge 收尾后读实际收尾费用，项目上限和余额实时读取（第 7、8 节） |
| 5 发行前检查与命令 | 命令缺 `--gpu-count 2` 等参数；"没有 pod"可能被当作 Merge 已收尾；启动器的证据检查可能被当作开发机方案成立 | 发行钩子做六项独立检查，结果随 artifact 记录；命令模板补全，并走真实解析与 dry-run 路径（第 6、10 节） |

**设计与计划文件没有改动**：重新生成映射、设计差异、计划与计划差异、执行文件、配置和 init 记录后，全部逐字节不变。设计差异仍是 1,351 个叶子在允许范围内；每份计划 584 个叶子中变化 67 个，都在声明字段内。修订只改了代码、报价、提案和记录，没有引入新的科学条件变化。

**共享代码改动**：

- `scripts/shared/artifact_location.py`：新增 `pinned_record_holds`。
- `depth_merge/session.py`：`Variant.issue_checks`（可选，默认为空），以及 issue 路径里的一次调用与记录。
- `relocate_dms_option_a.py`：`--fl-next-final` 入口，以及一个可选的 fetch 门槛。对象没有这个门槛时行为不变。
- `ufl_merge.py`：留存类导入的迁移兼容。Merge 的发行条件与冻结计划不变（第 12 节）。

### 13.2 第二次修订（2026-12-19）：发行前检查使用待发行 attempt 的真实上下文

**维护者已接受**：科学配置与两份实际计划不变；开发机清理结果；两份旧 FL final 的迁移入口；迁移后的固定引用核验；首次启动的报价和六项检查。当前空间满足要求，继续保持 2 GiB 余量。`tool_pool` 的重复文件保持原样。worktree 删除后的实际释放量已补入清理记录：418,017,280 B，合计 1,516,777,472 B。

**问题**：第一次修订的 readiness 没有使用待发行 attempt 的真实上下文，一共三处，已全部修复：

| 项 | 问题 | 处理 |
| --- | --- | --- |
| 1 资金 | `ready_for_issue(arm)` 总是生成整轮双路报价，资金总要求 $72.8696 + $1，单臂接续也一样 | 发行方把本次请求的上限、臂、恢复来源、授权、envelope 和持仓传给检查（`issue_checks(arm, request)`）。检查复用发行方自己的函数：`session_terms` 的单次上限、`reserve_problems`、`funding_problems`、`session.attempt`（含 `available` 和单臂接续规则）。不再要求整轮最初的资金，也不绕过累计上限 |
| 2 relay | 单臂检查用 `training_relay_need(arm, plan, {})`，把接续当作空状态 | `relay_basis` 读出 relay 上每臂已有的合法保存点和 final（`relay_state`，只读），再按剩余轮转计算需要；已有对象已在实时用量里。另外核对恢复依据：恢复记录、双路释放、与证据一致的保存点。检查不删除任何对象 |
| 3 证据空间 | `pair_closed_out()` 把同 kind 任意一个 COMPLETE 收尾当作整轮完成 | `arms_done()` 按臂读取完成状态，包括双路会话的 `arms.<arm>.status` 和单臂会话的 `arm`。只要有一臂未完成，就为下一次会话预留证据上限 |
| 4 文档 | `PY="PYTHONPATH=… .venv/bin/python"; $PY …` 不能执行 | 改为 `export PYTHONPATH=…`、`PY=.venv/bin/python`，占位符改为 shell 变量，并加入单臂接续命令；`bash -n` 和实际执行核对（第 10 节） |

**检查项**：由六项变为七项，新增 `resume_basis`（第 6 节）。首次双路发行的全部检查保留。

**改动范围**：
- `fl_next.py`：`readiness`、`attempt_funding`、`relay_basis`、`arms_done`、`ready_for_issue`、`commands`，以及 CLI 的 `ready` 参数；
- `depth_merge/session.py`：`issue` 先读 envelope 与持仓，再把上下文交给 `issue_checks`；
- `depth_recurrence/launch.py`：`fl_next_ready(arm, request)`；
- 测试与本报告。

科学设计、权重、两份训练计划和实验范围都没有改，Merge 也不受影响：`ufl_merge.py` 本次没有改动，它的发行条件和冻结计划核对见下。

**验证**：
- `test_fl_next.py` 44 个通过（第 12 节）；
- depth_merge 与 depth_recurrence 全部测试 363 个通过；
- 文档、状态与会话架构测试 575 个通过、30 个跳过（worktree 缺的 3 个未跟踪数据文件临时链接补上，测试后已删除）；
- shell 层：`bash -n` 通过；前置部分实际执行后，`fl_next.py commands`、迁移工具 `--help`、`issue --dry-run`（在 $0 以"账户上有 pod"拒绝）和 `ready`（`ok: false`，列出 4 个问题）都进入了真实入口；旧写法报 `PYTHONPATH=…: No such file or directory`；
- 没有改核心，不重跑核心全量，不做 GPU 测试。

### 13.3 结果报告修订（2026-12-20，维护者审阅后，$0）

维护者接受训练执行、主要结果、评测绑定和资源收尾，只要求修订报告文字。数字全部取自 `results/fl_next_result.json`，没有重算、重训或重评；文件开头的结果段已按下表修改，`logs/state/current.md`、`current.json` 和 `budget/decisions.md` 中的同义表述已同步。

| 项 | 原表述 | 修订 |
| --- | --- | --- |
| 1 主结论 | "把补位改为后一保留层，没有改善恢复" | 限定为"在本次 seed、固定恢复预算和循环 + MSE 配方下，没有显示总体收益"；R-FL-Next 两种模式均下降；U-FL-Next 点估计略低，未与零区分，不构成等效证明。保留单 seed、development-exposed、固定 checkpoint 题目组 bootstrap、不含训练随机性、未做多重比较校正的说明；不扩大为后一层补位普遍更差 |
| 2 流体分轴 | "两臂在归纳规则发现上都少得最多" | 限定为思考模式下按减少的正确题数；非思考模式两臂分别列出，不作统一机制归因 |
| 3 解码速率 | "单轮解码速度中位数与原臂相同" | 改为"本次记录的单轮解码速率中位数接近"，列出两种模式的数值；不表示速度等效，不代表整个任务的吞吐量 |
| 4 训练期验证 | 只写了第 1,212 至 9,701 步 | 保留该限定；第 0 步另列 hidden MSE 与 CE，补充"初始 hidden MSE 更低不保证最终推理表现更好"的描述性观察；不单独归因于 T6，也不表示初始异常没有影响 |
| 5 生成行为 | token 减少单独列出 | token 减少、退化终止增加、自然终止与上下文上限计数和准确率并列；保留右删失说明；token 减少不读作效率提升 |
