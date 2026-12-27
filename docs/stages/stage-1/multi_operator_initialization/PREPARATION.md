# 多算子初始化（MOI）：宽度与深度如何分担参数删减——第一轮训练前准备

**状态（2026-12-27 UTC）：$0 准备完成，停在训练前审核点（READY_FOR_REVIEW）。** 没有签发或启动任何付费会话，没有 GPU
构建、定标、训练或评测，没有调整项目上限、充值或购买存储，没有合并 main。

- **依据：** 维护者 2026-12-27 的简报，以及同日的两条补充：两步删减"各约 1B"是近似要求，不要求精确 1:1；每块保留的
  query head 不少于 24 个。
- **分支：** `research/reasoning-inheritance`。
- **登记文件：**
  - [`round.json`](../../../../configs/stages/stage-1/multi_operator_initialization/round.json)：简报的固定规则和第二轮登记；
  - [`design.json`](../../../../configs/stages/stage-1/multi_operator_initialization/design.json)：混合臂的训练设计；
  - [`mos_training_design_s20260801.json`](../../../../configs/stages/stage-1/multi_operator_initialization/mos_training_design_s20260801.json)：
    Q24+MOS 第二个 seed 的附加训练设计。

**仍未完成、需要真实 GPU 的两件事：**
- **混合臂的未训练初始化尚未构建。** 它没有权重、哈希或 relay 副本，下文不写任何占位哈希。
- **混合臂的 MOS 系数尚未测量。** 它没有数值，3.8 不作为占位。

这两件事合在一次准备会话 `moi_prep` 里完成，申请见第 7 节。成对训练会话 `moi_train` 要等这两件事完成、并经审阅后才能签发。

## 0. 摘要

1. **第一轮的两个并行任务（第 1 节）：**
   - 混合约 2B（seed 20260726）：宽度先删约 1B，深度再删约 1B。
   - Q24+MOS 的第二个 seed（20260801）：复用同一份 Q24 未训练初始化，λ = 3.8。
   - 两者计划放在同一个 pod 的两张 L40S 上同时训练。
2. **混合结构由一条规则算出，不是搜索结果（第 2 节）。** 宽度保留 Q24 的 24 个 query head，FFN 为 6,912；深度保留
   U-FL 均匀选择的 22 块，执行 36 个逻辑位置。参数量为：
   - 教师 4,022,468,096；
   - 宽度后 3,055,156,736；
   - 深度后 2,018,301,952。
   - 宽度删 967,311,360，深度删 1,036,854,784。
   - 与 Q24 相差 −10,561,024（−0.52%）。
3. **循环 MOS 已在核心实现，CPU 验证通过（第 3 节）。** 新增层映射 `logical_position`：每次逻辑调用各算一个监督项，
   与教师同一位置的层对齐；共享参数只注册一次，梯度对各次调用求和；checkpointing 重算时不会重复计入。
   - 普通 Q24 路径（`same_index`）上，新实现与封存实现在 CPU 上逐位相同。
   - 第二 seed 沿用 3.8 的依据，是一份如实写明新旧哈希的兼容记录，没有回写任何历史哈希。
4. **已完成的实际计划（第 4 节）：** 第二 seed 的正式计划已派生。它与 seed 1 的冻结计划在 278 个叶子中有 26 个不同，
   全部属于种子、本轮名称或设计绑定。混合臂只有期望计划（EXPECTED），初始化身份和系数都为 null，任何签发入口都拒绝它。
5. **报价与缺口（第 7 节，2026-12-27T20:12Z 实时读取）：**
   - 准备会话：预计 $0.64，上限 $1.544，另加收尾预留 $1.00，现有额度够用。
   - 成对训练：预计 $58.45，上限 $73.0151，另加预留 $1.00。
   - 两项合计需要 $76.56；项目上限内剩余 $16.91，余额 $16.94，缺口约 $59.65。
   - relay 在准备会话之后还差 25.89 GiB（第 6 节有对象清单和方案）。
6. **第二轮只做登记（第 9 节）。** 保留 ≥ 24 个 query head 时，纯宽度路线在 36 块下无法降到约 1B：最小的合法结构是
   1,179,516,416 参数。混合约 1B 路线可行。

## 1. 第一轮两个并行任务的定义、初始化来源与对照关系

| | 混合约 2B（`moi_ffn6912_q24_u22`） | Q24+MOS 第二个 seed（`mos_q24-s20260801`） |
| --- | --- | --- |
| seed | 20260726 | 20260801 |
| 路径 | 4B → attn＋FFN（约 3B）→ U-FL 深度 → 约 2B | 4B → attn＋FFN → 2B（Q24，结构不变） |
| 初始化 | 由 `moi_prep` 从原教师构建（宽度 → 深度，中间不做恢复训练）：**尚未构建** | Q24 未训练初始化 `1d37d5f9…`（FAA 已采纳记录 `b089589b…`）；从头恢复训练，不用 seed 1 的保存点或 final `e4175b18…` |
| 目标 | 0.25 CE + KD + λ·MOS（按逻辑调用） | 0.25 CE + KD + 3.8·MOS（`same_index`，与 seed 1 相同） |
| λ | 在其真实未训练初始化上按统一规则定标一次：**尚未测量** | MOS 冻结的 3.8，不重新定标 |
| 对照 | 主要对照是已完成的 Q24+MOS seed 20260726，不是无 MOS 的 FAA Q24 | 与 seed 20260726 分别报告，另做描述性比较 |

- **共同部分：** 数据包、packing、9,701 步、batch size 2、micro-batch 1、AdamW 及其学习率计划、精度、可训练参数、
  验证节奏、保存点和两种模式的评测协议，全部与已完成的 Q24+MOS 单元相同。
- **种子的作用：** 只改变训练数据顺序和验证顺序。证据见 `results/moi_plan_diff_seed2.json :: seed_effects`：两个 seed
  在第 0 个 epoch 的前 8 个打包序列完全不同，而数据包和它自带的打包种子 20261106 不变。
- **教师：** KD 和 MOS 的目标都来自原教师 Qwen/Qwen3-4B@1cfa9a72，不换成中间压缩模型。
- **不叠加：** 不使用 U-FL 的整层 hidden-state MSE，也不带入它的 2.5 系数。混合臂的期望计划里没有 `loss.hidden_state`。

## 2. 混合候选的结构：三阶段参数量与每步删减

### 2.1 一条规则，一个配置

规则登记在 `round.json :: structure_rule`，计算在 [`structure.py`](../../../../scripts/stages/stage-1/multi_operator_initialization/structure.py)，
结果在 [`structure.json`](../../../../logs/stages/stage-1/multi_operator_initialization/plans/structure.json)。所有参数量都由
真实模型类在 meta 设备上实例化后统计：教师、Q24 和中间模型用 transformers 的 `Qwen3ForCausalLM`，最终模型用
`RecurrentDepthForCausalLM`。统计的是唯一参数：tied head 只算一次，共享块也只算一次。

1. **attention：** 直接用 Q24 自己的选择，即每块保留 32 个 query head 中的 24 个，KV head 全部保留。它来自 FAA 已有
   的 `attention.activation_importance_v1` 分数表，sha256 与 Q24 初始化记录中的 `0e486d01…` 相同。这满足"至少 24 个
   query head"的要求。这样宽度一步与 Q24 的差别只在 FFN 保留多少。
2. **块数：** 把 Q24 的总删减量 D = 1,993,605,120 等分给两步。
   - 宽度删 D/2 时，每块保留 L* = 73,241,856 参数；
   - 深度再按每块 L* 删去 D/2，得到 B* = 36 − (D/2)/L* = 22.39；
   - 取整得 B = 22。
3. **FFN 宽度：** B 定为 22 后，在 128 的倍数中选让最终参数量最接近 Q24 的宽度。128 的倍数是 FAA 对现有算子采用的
   对齐方式。连续解是 6,974.5，两个候选为：
   - 6,912：最终参数量相差 −10,561,024；
   - 7,040：最终参数量相差 +11,065,856。
   - 选 6,912。

没有训练、评测或排序任何候选。按维护者的补充，两步删减只要求近似相等，所以规则不再为凑 1:1 做调整，得到的比例原样报告。

### 2.2 参数量（真实模型统计）

| 阶段 | 结构 | 参数量 | 本步删减 |
| --- | --- | ---: | ---: |
| 原教师 | 36 块，32 个 query head / 8 个 KV head，FFN 9,728 | 4,022,468,096 | — |
| 宽度初始化后（中间模型，未训练、不保存） | 36 块，24 个 query head，FFN 6,912 | 3,055,156,736 | 967,311,360 |
| 深度初始化后（最终候选） | 22 个物理块，36 个逻辑位置 | 2,018,301,952 | 1,036,854,784 |
| 对照：Q24（Q24+MOS 的结构） | 36 块，24 个 query head，FFN 3,200 | 2,028,862,976 | 1,993,605,120（全部来自宽度） |

- **与 Q24 的差异：** 共 −10,561,024（−0.52%），可训练参数同样少 10,561,024（1,629,345,792 对 1,639,906,816）。
  - attention：每个模块少 14 个块的量，q_proj 和 o_proj 各 −110,100,480，k_proj 和 v_proj 各 −36,700,160；
  - FFN：gate、up、down 各 +94,371,840；
  - block RMSNorm：−71,680。
- **未压缩部分：** tied embedding 和 head 共 388,956,160，final norm 2,560，与教师相同。
- **执行计算量：** 混合模型执行全部 36 个逻辑层，每个 token 的训练 FLOPs 是 Q24 的 1.254 倍。因此两者是固定最终参数
  预算下的比较，按监督 token 和步数对齐，但不是按 FLOPs 对齐的比较。

### 2.3 深度：U-FL 的均匀选择、前一保留层补位、循环共享

- **保留层：** `uniform_endpoint_kept(36, 22)`，保留第一层和最后一层，内部等分成近似等长的组，每组取第一层。按 1 起计为
  1, 2, 4, 5, 7, 9, 11, 12, 14, 16, 17, 19, 21, 22, 24, 26, 28, 29, 31, 33, 34, 36。用同一函数取 16 块，能逐项复现 U-FL
  已登记的调度（有测试）。
- **补位：** 用 `spans_from_kept_blocks` 让每个被删的位置由它前面最近的保留层的块执行。逻辑位置共 36 个，与教师逐层对应。
  22 个块中有 14 块各执行两次，8 块各执行一次。
- **复制初始化：** 被保留块的张量从宽度模型原样复制。块 j 权重的来源是第 `kept[j]` 层，单独记录在
  `block_source_teacher_layer`；它执行的逻辑位置记录在 `layer_to_block`。
- **循环 config：** [`recurrent_config_hybrid.json`](../../../../configs/stages/stage-1/multi_operator_initialization/recurrent_config_hybrid.json)
  的字段集合与 U-FL 已用的循环 config 一致，即训练环境 transformers 5.13.1 保存子模型时的格式。除几何参数外，每个字段都
  核对为与教师归一化后的 config 相同。

### 2.4 宽度选择：复用原教师上的完整统计，不重新统计

- **FFN：** 用 FAA 构建时在原教师上测得的完整分数表 `ffn_scores.safetensors`（36 × 9,728，float64，sha256
  `18aa9d88…`），按算子自己的规则（每块 `topk(score, 6912).indices.sort()`）读出保留集合。教师、算子、profile
  （`calib.hybrid_d4_base@v2`）和 config hash（`58c86cde…`）都与当时相同，所以不再做统计 pass。
  - 这张表只在开发机上。保留集合以每块一个位掩码的形式写入
    [`selection.json`](../../../../configs/stages/stage-1/multi_operator_initialization/selection.json)，并附每块列表的
    sha256；pod 上直接读这份位掩码。
  - 每一块中，Q24 的 3,200 个神经元都包含在混合模型保留的 6,912 个之内。
  - 选择边界上的最小相对间隔为 2.26 × 10⁻⁸，在第 33 块，没有精确并列。因为直接读取已记录的 float64 表，不重新测量，
    所以这个间隔不会翻转。
- **attention：** 逐字复用 Q24 的列表，见上文 2.1。
- **不重新选择：** 不在深度压缩后的模型上重选宽度。中间约 3B 的模型只存在于构建会话的内存里，以结构、映射和参数量记录。

## 3. 循环 MOS 的实现、系数规则与新旧身份

### 3.1 核心改动（`src/aadistill`，不写死任何层数、块数、尺寸、模型名或实验名）

- **`training/module_output.py`：**
  - 新增层映射 `logical_position`：学生第 p 个逻辑层（循环族中执行 `config.layer_to_block[p]` 那个块）对应教师第 p 层。
    逻辑层数必须等于教师层数，由配置推出。
  - 学生端每个不同的模块和监督点只挂一个 forward hook。它第 k 次被调用时，对应调度中执行这个模块的第 k 个逻辑层。
    调用次数超出调度时拒绝；每一项都必须恰好出现一次。
  - 监督项的权重按逻辑位置平均（1/(2×36)），沿用既有的 KD mask、整个有效 batch 的 KD 行归约和数值规则。
  - `same_index` 遇到带调度的学生时拒绝，并提示改用 `logical_position`。
- **`initialization/adapters/families.py`：** 新增 `BLOCK_FAMILIES = {"aad_recurrent_depth": "qwen3"}`。循环族的块就是
  Qwen3 decoder layer，所以通过 Qwen3 适配器取 o_proj 和 down_proj。
- **没有改动：** `train.py`、`hidden_state.py`、`recurrent_depth.py`、MOS 的 `driver.py`。

### 3.2 正确性（CPU，`tests/training/test_module_output.py`，在原有测试上新增 5 个）

- **对齐：** 每次调用对齐到教师同一位置的层。对齐到权重来源层是另一个目标，测试证实两者数值不同。
- **梯度：** 项值和梯度等于按每次调用写出的 float64 参考公式的自动微分。共享块的梯度是各次调用之和，参数只注册一次。
- **checkpointing：** 打开后每次调用都会重算一次（块 0 执行两次，所以 o_proj 被调用 2 micro-batch × 2 次调用 × 2），
  但每一项只收集、只计入一次，项值和梯度与不开 checkpointing 时相同。
- **越界调用：** 调用次数超过调度时拒绝。
- **恒等调度：** 用 `logical_position` 监督普通模型时，与 `same_index` 的项值和梯度逐位相同。

### 3.3 系数规则

- **混合臂：** 在构建好的未训练初始化上，用 MOS 登记的同一组 8 个训练批次（第 0、1212、2425、3637、4850、6063、7275、
  8488 步的批次），调用 MOS 原有的 `driver.gradient_passes`，计算
  ρ_b = ‖∇L_MOS,b‖ / ‖∇(0.25 L_CE,b + L_KD,b)‖。
  - 梯度通过训练器自己的累积得到，取 clip 之前的值。范数在每个可训练张量上用 float64 内积计算，共享参数只计一次。
  - λ = 0.25 / median ρ，按两位有效数字四舍五入，使用 MOS 的 `round_sig`。
  - 冻结后在训练中保持不变（`calibration.py freeze`，只能写一次）。
  - 不恢复此前的七项经验硬门槛，不分别定 attention 和 FFN 的系数，不做网格搜索，不读取评测结果。
  - 0.25 仍是原有的经验约定，不声称它代表训练全程或 AdamW 更新中的固定比例。
- **第二 seed：** 直接用 MOS 冻结的 3.8，绑定其 sha256。

### 3.4 新旧身份

- **MOS 自己的复核会拒绝当前树，这是对的。** MOS 的冻结记录要求 4 个实现文件与封存测量时相同：`module_output.py`、
  `hidden_state.py`、`train.py`、`driver.py`。现在 `module_output.py` 从 `a2f93d21…` 变成了 `a09214c4…`，MOS 自己的
  复核因此不通过。我没有放宽这项检查，也没有改写任何历史哈希。
- **第二 seed 改由 MOI 自己的检查担保（`coefficients.seed2_problems`）。** 它要求四件事：
  1. MOS 的封存测量在它自己的身份下重新推导，结果与已提交的修订分析相同（除"当前树身份"一项外）；
  2. 当前树与封存身份的差异恰好只有 `module_output.py` 一个文件；
  3. 新旧哈希与兼容记录逐一对应；
  4. 兼容记录 [`moi_mos_compat.json`](../../../../logs/stages/stage-1/multi_operator_initialization/results/moi_mos_compat.json)
     的结论为 EQUAL。
- **兼容记录的内容：** 通过真实训练器，在 6 种情形下比较封存实现（从 git 读取 `a2f93d21…`）和新实现：训练一步和只读梯度，
  开或不开 checkpointing，两个监督点同时或单独。所有输出逐位相等，35 个参数梯度逐位相等，身份记录只有 `source_sha256`
  不同。这是 CPU 上的结论，不代表 CUDA。
- **第二 seed 的检查点绑定新实现的 `source_sha256`。** 第 5 节如实列出这项实现差异，不声称两个 seed 的会话只差种子。

## 4. 计划：已完成的实际计划与仍待构建／定标的预计计划

| 计划 | 状态 | 位置 |
| --- | --- | --- |
| Q24+MOS seed 20260801 | **正式计划，已派生**（λ 3.8，未训练 Q24 初始化） | `logs/.../multi_operator_initialization/plans/training_plan_mos_q24_s20260801.json` |
| 混合约 2B | **期望计划（EXPECTED），不能签发**：初始化身份和系数为 null，训练器拒绝 null 的系数 | `plans/expected/training_plan_moi_ffn6912_q24_u22.json` |
| 混合约 2B 的正式计划 | 不存在：等 `moi_prep` 构建并采纳初始化、测量并冻结系数之后，由 `plans.py write --formal-hybrid` 派生 | — |

- **派生方式：** 两份计划都用 `depth_merge.plan.derive` 派生，任何超出声明字段的差异都会被拒绝。
  - 第二 seed 的来源是 SOB1 的 `ffn_attention-s20260801` 单元，其上叠加 FAA 和 MOS 各自声明的改动。FAA 和 MOS 的计划
    里都没有这个 seed 的单元。
  - 混合臂的来源是 MOS 冻结的 seed 1 正式计划。
- **正式与期望计划的差异：** 正式的混合计划只能在初始化和系数相关的叶子上与期望计划不同（`plans.formal_problems`）。
- **引擎检查：** 混合臂按 U-FL 的做法在自己的训练会话里运行（mode run）。记录保存在 MOI 自己的日志目录。

## 5. 与现有 Q24+MOS 的逐项差异

逐叶比较的完整记录在两份文件中：
- 混合臂对 Q24+MOS seed 1：[`moi_plan_diff_hybrid.json`](../../../../logs/stages/stage-1/multi_operator_initialization/results/moi_plan_diff_hybrid.json)，
  294 个叶子中 82 个不同，没有未声明的差异；
- 第二 seed 对 seed 1：[`moi_plan_diff_seed2.json`](../../../../logs/stages/stage-1/multi_operator_initialization/results/moi_plan_diff_seed2.json)，
  278 个叶子中 26 个不同，没有未声明的差异。

| 方面 | 混合 2B 与 Q24+MOS s1 | Q24+MOS s2 与 s1 |
| --- | --- | --- |
| 结构 | 22 个物理块 / 36 个逻辑位置，FFN 6,912；参数 −0.52%；训练 FLOPs ×1.254 | 相同 |
| 初始化 | 新构建的混合初始化（尚未构建） | 同一份 `1d37d5f9…` |
| MOS 层映射 | `logical_position`（按逻辑调用） | `same_index`（相同） |
| λ | 自己定标（尚未测量） | 3.8（相同记录） |
| 种子 | 20260726（相同） | 20260801 |
| 引擎检查 | 增加 U-FL 的循环引擎检查 | 无（普通 Qwen3） |
| 实现 | 新 `module_output.py` | 新 `module_output.py`：`a2f93d21…` → `a09214c4…`，普通路径逐位等价（CPU） |
| 数据、packing、步数、batch、优化器、学习率计划、评测协议 | 相同 | 相同 |
| 名称、pod 路径、relay 根 | 本轮的 | 本轮的 |

## 6. 并行、恢复、收尾与存储

### 6.1 并行与恢复（复用 `depth_merge.pair_driver` 与 `train_driver`）

- **双卡链路：** 一台 pod 两张 L40S，每卡一个独立训练进程，不是 DDP。混合臂在 GPU 0，第二 seed 在 GPU 1。两臂都 READY
  之后由 barrier 同时放行；混合臂的 READY 包含它自己的引擎检查 PASS。
- **两臂分别训练在各自的设计下。** 为此给会话机制增加了一项小扩展：`kind_designs` 可以按臂指定设计
  （`Variant.design_for`）。只给出一个设计的旧用法（如 U-FL seed 2）行为不变。
- **relay 前缀根：** pair driver 对两臂只传一个前缀根。现在这个根从各臂的计划读取，两臂不一致时拒绝
  （`kind_relay_root`）。以往的每份计划，其根都等于所属臂自身设计的根，所以已有会话不受影响。
- **launcher 判定：** 训练驱动现在按会话的 kind 选择 launcher。在 `moi_train` 下，`mos_q24` 由 MOI 的 launcher 负责。
- **相互独立的部分：** 单元、计划、恢复身份、relay 前缀、输出、评测和完成状态都按臂分开。一臂完成不等于整轮完成。
  - 接续只能取本臂自己的保存点；seed 1、另一臂或另一系数的保存点都不能用（沿用 `stage_resume`、
    `resume_manifest_problems` 和 `single_arm_problems` 的既有检查）。
  - 已完成的臂不会被重训。
- **收尾：** 每臂的 final 在评测前确认已持久化；保存点按两副本轮转，最后全部删除。观察进程在终止路径中关闭（P12.3）。

### 6.2 两个进程同时运行时的资源

| 资源 | 混合 2B | Q24+MOS s2 | 依据 |
| --- | --- | --- | --- |
| GPU 峰值 allocated | 预计 40.39 GiB（保守 43.68 GiB） | 实测 39.73 GiB，最少空闲 1.61 GiB | 混合臂按两次单臂实测会话推算；保守估计放不下，**必须由 `moi_prep` 实测** |
| 每步秒数（全包） | 预计 8.41 s，上界 9.67 s | 实测 6.711 s | 混合臂按 FLOPs 比 1.254 推算；用同一 FLOPs 缩放去预测 U-FL，得 10.52 s，实测为 8.71 s，可见这种缩放偏保守 |
| 主机内存（每进程） | 载入时约 25 GB，之后约 10 GB | 同左 | 推算：bf16 教师 8 GB 与 fp32 学生 8 GB 在载入时经过主机；MOS 的两块 pinned 缓冲共 6.04 GB（72 项 × 8,191 行 × 2,560 × bf16，与 Q24+MOS 相同）全程占用 |
| 容器磁盘 | 67.4 GB | 67.8 GB | 推算：环境 30 GB 与教师 8 GB 两臂共用，总峰值 173.2 GB，登记容量 200 GB |
| 读取的数据 | 自己的初始化、共享的数据包和教师 | 同左 | 两臂都只读，不写同一份文件 |

- **容器主机内存：** 以往 2×L40S 的成对会话抽到的容器内存为 188 GB（FAA）和 503 GB（FL-Next），MOS 单卡也是 188 GB，
  都来自创建应答里的 `memoryInGb`。两进程即使同时载入，约 50 GB 也远低于这些值。
- **不为 pair 新增主机内存闸门：** 现有证据不支持（P8.2.1）。准备会话则沿用 MOS 的做法：读取 cgroup 的有效容器限制和
  用量，要求剩余至少 48 GiB；创建后先按 `memoryInGb` ≥ 62 GB 准入。不使用宿主机的 MemAvailable。

### 6.3 存储（开发机优先；"当前实测占用＋尚未发生的增量"）

| 阶段 | relay 剩余 | 开发机剩余 |
| --- | --- | --- |
| 现在（2026-12-27T20:12Z 实测） | 39.09 GiB（已用 48.43 GiB） | 56.84 GiB（与另一个项目共用） |
| `moi_prep` 之后 | 34.33 GiB（加入混合初始化 4.04 GB、mapping 和 1 GiB 余量） | 约 56.3 GiB（证据 0.5 GiB） |
| `moi_train` 峰值需要 | **60.22 GiB**：两臂各自持有保存点，交接时多一份，在 relay 锁下串行；按每个对象的准入大小计，含 1 GiB 余量 | 1.5 GiB 证据，另留 2 GiB |
| 缺口 | **25.89 GiB** | 无 |

现有的 Q24 初始化、数据包和教师都不重复计入。第二 seed 要从 relay 取 Q24 初始化，所以它必须留在原处。

**可以腾出 relay 空间的对象（本次全部未动，等审阅后决定）：**

| 对象 | 大小 | 状态 | 可选做法 |
| --- | ---: | --- | --- |
| FAA Q8 final `269b8f18…` | 7.47 GiB | FAA 已完成，Q8 低于中央臂和 Q24；没有保留决定，也未找到使用方 | 迁到开发机，或按 2.5 退役 |
| FAA Q8 未训练初始化 | 3.74 GiB | 未登记 Q8 的后续工作 | 同上 |
| FAA Q24 final `8ff9cf7d…` | 7.56 GiB | 维护者 12-27 要求保留 | 只能迁移：仅改变存放位置，经核验，身份不变 |
| Q24+MOS seed 1 final `e4175b18…` | 7.56 GiB | 维护者 12-27 要求保留；本轮分析读取封存的评测集，不读权重 | 只能迁移 |

- **方案 A：** 四项都迁到开发机，按 `artifact_location.py` 的步骤做：下载到独立目录，逐文件复哈希，做载入检查，登记新
  位置，再写 relay 副本的墓碑。共腾出 26.32 GiB，余量 0.44 GiB；开发机剩余降到 30.52 GiB。
- **方案 B：** Q8 的两项按 2.5 退役（先做使用方审计，再写墓碑，FAA 的评测集和记录全部保留），两个保留的 final 迁移。
  同样腾出 26.32 GiB，余量 0.44 GiB；开发机剩余 41.73 GiB。
- **其他对象不可动：** wheelhouse 是 pod setup 要用的；permanent_controls 和 0.6B 初始化是 relay 工具保护的对象；其余是证据。
- 两个方案的余量都只有 0.44 GiB。每次签发和启动时都会重新实时读取 relay 剩余空间。

## 7. 报价与资金缺口（2026-12-27T20:12:01Z 实时读取 provider）

| 申请 | 预计 | 上限（全包） | 收尾预留 | 时长 | 依据 |
| --- | ---: | ---: | ---: | --- | --- |
| `moi_prep`（1×L40S，不超过 $1.11/h，100 GB） | $0.64 | $1.5440 | $1.00 | 驱动预计 18.5 min，上界 27.8 min，预计计费 34.3 min，硬终止 81.2 min | 实测：MOS 定标会话的取输入、载入和梯度四遍（每批 22–32 s）及工程步；FAA 构建的教师载入、Q24 构建、relay 往返和冒烟。推算：按 FLOPs 比 1.254 缩放，冒烟 ×1.5 |
| `moi_train`（1 个 pod 2×L40S，不超过 $2.22/h，200 GB） | $58.45 | $73.0151 | $1.00 | pod 预计 1,560.6 min（约 26.0 h），驱动上界 1,805.8 min，单元期限 26.07 h | 实测：第二 seed 的每一段都来自 Q24+MOS 会话。推算：混合臂的训练时长，以及它的 setup 到起训、两种模式评测取 Q24+MOS 与 U-FL s2 的较大值。假设：FL 规则中的 5% 步速减慢、setup ×1.2、30 min 初始化获取、10 min 收尾 |

- **空置时间：** 成对会话中较快的一臂预计空置 321.4 分钟（约 $5.95），已计入预计费用和上限。
- **单臂接续：** 若某臂失败需要单独接续，单臂上限为混合臂 $36.09、第二 seed $28.89，记在提案里，只用于失败恢复。
- **资金：**
  - 已计入 $1,568.0867，项目上限 $1,585，剩余 $16.9133；余额 $16.9376；没有 pod，也没有 volume。
  - 准备会话需要 $2.544，现有上限和余额都够。
  - 两项合计需要 $76.5591：相对上限剩余缺 $59.65，相对余额缺 $59.62。
  - 项目上限至少要到 $1,645。
  - 已关闭的 `mos_train` 授权及其未用额度不复用。
- **提案：**
  - [`proposal_moi_prep.json`](../../../../logs/stages/stage-1/multi_operator_initialization/plans/proposal_moi_prep.json)
  - [`proposal_moi_train.json`](../../../../logs/stages/stage-1/multi_operator_initialization/plans/proposal_moi_train.json)
  - 状态均为 proposed，决定为 PENDING，不授权任何操作。完整的报价分项见
    [`moi_quote.json`](../../../../logs/stages/stage-1/multi_operator_initialization/results/moi_quote.json)。

**需要批准的 GPU 工作，按顺序：**
1. **`moi_prep`（现在就能资助）：**
   - 构建混合初始化，并对照 Q24 的字节做三项门槛：保留块的 attention 张量和 norm、6,912 个神经元中属于 Q24 的 3,200 个、
     embedding 和 final norm，全部逐位相等；
   - 写入 relay，重新下载复哈希；
   - 用循环插件做 vLLM 冒烟；
   - 在 8 个登记批次上做梯度四遍；
   - 做工程步，在真实初始化上实测显存和步速。

   会话结束后在 $0 下依次完成：采纳初始化、计算并冻结 λ、派生正式计划、用实测步速和显存更新成对报价，然后交审。
2. **`moi_train`（需要先决定资金和 relay 空间）：**
   - 项目上限至少提到 $1,645，充值约 $60；
   - relay 腾出约 26 GiB，选方案 A 或 B；
   - `moi_prep` 的实测结果不出现 OOM；
   - 满足后才签发。

## 8. 验证：定向测试、真实入口 dry run 与留待 GPU 的事项

**改动前的基线**（HEAD `56d1dcf7`，改动之前在同一棵树上运行）：
- 核心 module_output、循环族与 hidden_state：44 个通过；
- MOS 与 FAA 实验套件：105 个通过；
- 双卡会话与预算：21 个通过。

另在 HEAD 的独立 worktree 里跑过 CUDA surface、depth_recurrence 与 depth_merge 套件，因为缺少一个未纳入 git 的 artifacts
文件而中途报错，之前 233 个通过。这些套件改为直接在改动后的树上运行，见下表。

**改动后的定向测试：**
- MOI 实验套件：`scripts/stages/stage-1/multi_operator_initialization/tests`，26 个；
- 其余相关套件的结果见下表。

没有跑核心全量。

| 套件 | 结果 | 说明 |
| --- | --- | --- |
| MOI 实验套件 | 26 passed | 结构与计数、深度调度、宽度选择、第二轮可行性、按逻辑位置的布局、计划与差异、两个系数的资格、兼容记录、λ 规则的算术、在小模型上的宽度 → 深度门槛、准备驱动的契约、初始化记录拒绝、按臂设计、launcher 判定、引擎检查记录路径、成对会话的拒绝、提案定价、分析检查 |
| 核心：module_output、循环族、hidden_state、自定义族配置 | 50 passed | 基线 44，新增 5 个循环 MOS 测试，并纳入自定义族配置测试 |
| CUDA surface | 98 passed | 本轮核心改动已登记在 `ROUNDS` 中 |
| MOS + FAA 实验套件 | 105 passed | MOS 的两个历史测试改写为陈述新事实：MOS 自己的检查只因实现身份拒绝当前树，记录在封存身份下仍然成立 |
| depth_merge 套件 | 73 passed | 基线中双卡会话与预算为 21 个通过 |
| depth_recurrence（depth_recurrence、ufl_seed2、fl_next、v3_mse_fl、ufl_merge） | 188 passed | 第一次运行时 FL-Next 有 9 个失败，HEAD 上 57 个全部通过，确认是本次改动引入。原因是 `engine_validation.ident()` 把文字描述的 `execution` 当作字典读取，修正后全部通过 |
| integration：会话类型分派、pod 脚本路径、会话契约 | 204 passed，17 skipped | setup 新增了 MOI 分支 |
| docs 套件（状态快照、索引、预算算术） | 183 passed | 重新生成了索引；`current.json` 为 17,861 字节，低于 18,000 字节的上限 |
| 信息架构（`test_info_architecture_v2.py`） | 6 passed，2 failed | 2 个失败是旧问题：缺少 `data/stages/stage-3/eval_behavior_v0`，在 HEAD 上同样失败，与本次改动无关 |

**真实入口的 $0 运行：**
- `prep_driver.py --check-only`：契约 CHECK_ONLY 通过；
- `launch.py budget --kind moi_prep`：fundable，预计 $0.64，上限 $1.544；
- `launch.py budget --kind moi_train`：fundable 为 false，原因是混合臂的正式计划尚不存在，期望计划不能签发；
- `plans.py check`、`structure.py --check`、`design.py --check`、`analysis.py check`：全部通过。

没有运行真实的 issue。

**必须留到 GPU 上验证的事项：**
- 在 CUDA 和 bf16 autocast 下，循环 MOS 的 hook 与非重入 checkpointing 配合是否正确；
- 混合臂的真实显存峰值：保守估计会超出 44.39 GiB；
- 真实步速；
- 窄宽度（24 head，FFN 6,912）的循环模型在 vLLM 插件中能否载入，以及引擎检查是否通过；
- 准备会话中三项 Q24 字节门槛的实际结果。

## 9. 第二轮：已登记的研究计划（不视为已具备正式训练条件）

- **问题与路线：** 最终参数约 1B 时，宽度和深度如何分担删减。登记两条路线：
  - 纯 attn＋FFN：4B → 约 1B；
  - 混合：4B → attn＋FFN → 约 2B → U-FL → 约 1B。
- **共同规则：** 两臂都用 seed 20260726 同时训练，恢复预算和评测协议相同，MOS 按逻辑调用监督，每个新结构各自定标。
  第二轮的混合路线不以第一轮混合模型获胜为前提。
- **结构可行性**（`structure.json :: round_2`，按维护者要求只考虑 ≥ 24 个 query head）：
  - **纯宽度：** 36 块下无法达到约 1B。24 个 head 时，每块 attention 加 norm 已有 20,976,896 参数，超过约 1B 预算在扣除
    embedding 后留给每块的 16,973,369。最小的合法结构（FFN 128）为 1,179,516,416，32 个 head 时为 1,368,260,096。
    这条路线是放宽预算还是改用别的算子，由第二轮自己的准备决定。
  - **混合：** 可行。例如 Q24（2,028,862,976，未训练初始化已存在）保留 13 块得 981,146,368，保留 14 块得 1,026,699,264。
    中间模型也可以取 32 个 head 加 FFN 2,432 或 2,304。
- **状态：** REGISTERED, NOT PREPARED。没有结构、计划、授权或会话。第一轮审阅之后才做具体准备。

## 10. 解读范围（登记在分析里）

- **主要比较：** 混合 2B seed 20260726 − 已完成的 Q24+MOS seed 20260726。沿用 MOS 登记的配对分析：
  - 570 题静态流体核心，558 个题目组；
  - 双侧题目组配对符号翻转检验（B = 100,000），95% 题目组 bootstrap 区间；
  - Holm 校正，m = 1；串行守门，非思考模式只有在思考模式拒绝原假设后才做检验；
  - 结论只有 `HYBRID_BETTER`、`Q24_MOS_BETTER` 或 `NOT_DISTINGUISHED` 三种，NOT_DISTINGUISHED 不代表等效。
- **基线重复性：** seed 20260801 和 seed 20260726 分别完整报告，再给出差值和题目组区间，只做描述，不检验、不决策。
  - 不把一个混合 seed 和两个基线 seed 包装成双 seed 配对比较；
  - 不挑表现较低的基线 seed 作对照，主要比较的配对已在任何评测集出现之前登记。
- **局限：**
  - eval-set-1 在开发中用过，不是盲测；
  - 固定 checkpoint 的题目组区间不包含训练随机性的分布；
  - 两个 seed 不足以证明等效或稳定；
  - 只有一个混合 seed，结果属于探索性证据。
