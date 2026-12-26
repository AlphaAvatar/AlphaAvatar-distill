# 模块输出监督（MOS）训练前准备：主报告

**状态（2026-12-26 UTC）：诊断已完成；判据修订 r1 下提出拟冻结 λ = 3.8，停在统一审核点。** λ 未冻结，正式计划不存在，
`mos_train` 未发行。结果与修订见 [`DIAGNOSTIC.md`](DIAGNOSTIC.md)：第一部分是当时的结果，第二部分（第 10–17 节）是
判据修订、数值一致性、λ 提案、审核用计划、GPU 补测方案和报价。下文第 1–9 节是训练前准备时的报告，保留原样。

- **2026-12-26 审核后修订（$0）：** 维护者审核 `918dfffa` 后，原则上接受科学方案，要求先做五项修复：
  诊断分析、冻结与训练发行的证据核验；真实归档续跑；数值异常留证；规则说明；主机内存门槛。修复已完成；文中改动处标注
  "本次更正"，修订记录和修复前后的反例结果见第 8 节。

- **系数 λ 尚未冻结，待真实诊断和审核。** 预计计划中的 λ 是 null；正式训练的发行入口会拒绝，训练器也会拒绝 null 权重。
- 没有签发、创建或运行任何付费会话；没有授权、没有 pod、没有存储变动；项目上限不变。
- 设计 `configs/stages/stage-1/module_output_supervision/design.json`（由 `design.py` 生成），手写参数 `round.json`。
- 本研究的代号：MOS（module-output supervision），唯一新臂 `mos_q24`，训练单元 `mos_q24-s20260726`。

- **2026-12-26 诊断结果：** `mos_diag` 已 COMPLETE（2 个 attempt，合计 $0.5034），按登记规则得到 NO COEFFICIENT：单个位置占比、低能量梯度占比、线性检查三项未通过。见 [`DIAGNOSTIC.md`](DIAGNOSTIC.md)。λ 未冻结，`mos_train` 未发行。
- **2026-12-26 判据修订 r1（维护者决定，$0）：**
  - 损失定义不变。五项比例指标改为描述性诊断；正确性检查（身份与证据、有限性、损失定义、归约／权重／取点／行、反向实现）
    仍为硬条件。
  - 按原定标规则提出拟冻结 λ = 3.8。冻结前需要维护者批准，并关闭联合／分项梯度一致性这一待解决项。
  - 记录：`configs/.../rule_revision.json`，`results/mos_diagnostic_r1.json`；审核用计划 `plans/review/`。
- **2026-12-26 补测准备（$0）：** 最小 GPU 补测已实现为 kind `mos_numerics`，包括 driver、提案和真实入口 dry run，尚未
  授权。冻结检查改为要求待解决项有记录在案的关闭依据。见 `DIAGNOSTIC.md` 第 15、17 节。

## 1. 研究问题、损失定义、取点和对照

### 1.1 研究问题

在 Q24 的结构、未训练初始化、训练数据和恢复预算固定时，对每层 attention 与 FFN 写入残差流的输出分别施加教师监督，能否改善
恢复后的推理表现和生成行为？

- **唯一新候选：** Q24 + 原有 CE / KD + 每层 attention 输出与 FFN 输出的逐 token 相对 MSE。
- **唯一主要对照：** FAA 已封存的原 Q24 CE + KD 单元 `faa_ffn3200_q24-s20260726`。复用它的 final 和两种模式的评测集，
  不重训，不重新生成。
- **结构不变：** 36 个独立 decoder block，FFN 3,200，24 个 query head，8 个 KV head，hidden 2,560，head_dim 128，
  教师的 embedding / tied head 和各个 norm。
- **起点：** 与原 Q24 完全相同的未训练初始化（`model.safetensors` `1d37d5f9870a9c5e…`）。绝不从原 Q24 的 final
  （`8ff9cf7d2653f992…`）继续训练。
- **不做：** U-FL 循环、深度共享、层末 hidden-state MSE；attention-only、FFN-only、其他归一化或多个系数的训练臂；
  第二个 seed；未训练初始化的正式评测。FAA 中未测的初始化损伤和恢复量仍是 FAA 的待讨论项，本设计不改写它。

### 1.2 损失定义（实现：`src/aadistill/training/module_output.py`，配置键 `loss.module_output`）

记 L 为由模型推导出的 block 数（本轮 36），m ∈ {A, F} 分别是 attention 和 FFN，𝓜 为整个 optimizer step 的有效 KD 预测位置
集合，s、t 为学生和教师在同一位置的模块输出：

```
L_aux = Σ_m (1/2) · (1/(L |𝓜|)) · Σ_ℓ Σ_{u∈𝓜} ‖s_{ℓ,m,u} − stopgrad(t_{ℓ,m,u})‖² / ‖stopgrad(t_{ℓ,m,u})‖²
L     = 0.25 · L_CE + L_KD + λ · L_aux
```

- **逐位置比值，再平均。** 先对每个（block、取点、位置）单独除以该位置教师目标的能量，再求和；不是跨 token 汇总误差和能量
  后相除。学生和教师都不做单位化，保留幅值误差。
- **两类各取一半。** attention 和 FFN 各自跨 block 平均后各占一半（实现为每个取点的权重 1/(P·L_p)，P 为取点数，L_p 为带该
  取点的 block 数）。本轮每个 block 都有两个取点，所以等价于对 72 个模块输出求平均。
- **位置。** 沿用原 KD mask（`kd_scope: assistant`），位置 t 指预测 token t+1 的位置，与 KD 进入输出头的位置完全相同，
  不额外 shift。
- **梯度累积。** 每个 micro-batch 的和已带上取点权重，整个 step 的和除以整个有效 batch 的 KD 位置数。不同 KD 行数的
  micro-batch 合起来，与把它们作为一个 batch 计算的结果相同，不是 micro-batch 均值的平均（CPU 测试中，两条序列分别有
  2 个和 25 个 KD 行，两种算法的结果确实不同）。
- **数值。** 教师目标沿用原训练定义（教师 bf16、autocast 下的输出）。所有误差和能量至少用 FP32 累加（float64 状态用
  float64），按 `ROW_CHUNK = 1024` 行分块：每行的值与分块无关，分块只影响 FP32 求和的舍入。
- **拒绝原则。** 以下情况一律按 `hidden_state` 逐 token 误差已有的规则拒绝（`NonFiniteHiddenState`），并拒绝该步的更新：
  非有限的教师目标、为零或非有限的行能量、倒数溢出、非有限的损失。不加 epsilon，不 clamp，不跳过位置，不改权重。
- **系数。** 不沿用历史系数 2.5（那是循环模型整层残差监督的系数）。λ 由第 4 节登记的规则从真实诊断得出，审核后冻结；
  训练期间不动态调权。

### 1.3 取点和层对应

| 分支 | 监督位置 | Qwen3 中的模块 |
| --- | --- | --- |
| attention | `o_proj` 输出之后、第一次残差相加之前 | `self_attn.o_proj` 的输出 |
| FFN | `down_proj` 输出之后、第二次残差相加之前 | `mlp.down_proj` 的输出 |

- **只比较模块实际写入残差流的输出。** 不比较 attention 概率、单个 head、FFN 中间激活、残差相加后的状态或 final norm
  输出。在 `Qwen3DecoderLayer` 中，这两个投影的输出和各自的残差相加之间没有 norm、scale 或 dropout（已对照
  transformers 5.13.1 的源码核对）。
- **取点来自适配器，不在核心代码里写死。** 新增的适配器接口 `ArchitectureAdapter.residual_writes(block)` 返回这两个模块：
  基类默认拒绝，Qwen3 适配器给出实现；它不是 capability tag，所以任何 family 的 `identity()` 都不变。训练器按每个模型的
  `model_type` 解析适配器。
- **层对应和宽度。** 层对应为 `same_index`：学生第 ℓ 层对教师第 ℓ 层。两模型 block 数不同或 residual 宽度不同都会被拒绝
  （本轮宽度均为 2,560），不添加可学习投影，不重新做 head / 神经元匹配。
- **核心代码不含实例信息。** `src/aadistill` 中没有层数、维度、模型名或实验名；36 层、72 个取点由配置和模型推导。
- **两个网络各跑各的。** 两模型读取相同的输入：教师冻结、不建计算图，以自己的中间状态产生目标；学生用自己的中间状态，
  保留完整反向传播，不 detach 任何上游状态，也不把教师的中间状态输入学生模块。
- **误差不是单个模块的损伤。** 每个模块输出的误差都包含它上游的全部差异，所以日志和报告中不把它称为该模块独立的因果
  损伤量。

### 1.4 实现要点（对应简报中的重点处理项）

1. **Activation checkpointing。** 学生侧的每个模块项是一个自定义 autograd 函数（`_ModuleRowError`）。
   - 它不通过 saved-tensor hooks 保存任何张量；反向需要的行索引、逆能量、主机上的目标和学生行都作为 `ctx` 属性保存。
   - 因此非 reentrant checkpointing 没有可以打包或重算的东西。
   - 挂在模块上的 hook 只在学生的前向调用期间存在；反向中重算 block 时 hook 已经移除，不会重复累计损失、重复登记取点
     或改变 Python 状态。
   - 同一次前向中同一取点交来第二次，会直接拒绝。
2. **梯度路径。** CPU 测试确认了以下几点：
   - 教师参数没有梯度，学生的 q/k/v/o、gate/up/down、两个 norm 以及上游的 embedding 都收到梯度；最后一个写入点之后的
     final norm 没有梯度。
   - 梯度等于对 float64 参考公式做 autograd 的结果。
   - 两次单取点计算的梯度之和等于整项的梯度。
3. **生命周期。**
   - 教师目标在教师前向中按 KD 行收集，并立即移到主机内存（CUDA 上为 pinned）；设备上每个模块只保留每行一个逆能量。
   - 两块主机缓冲区（教师目标、学生行）每次只借给一个 micro-batch，在它的反向结束或出错后归还（`_release_module`）。
   - 所有拷贝都在同一个 CUDA stream 上，所以下一个 micro-batch 写入时，前一个反向的读取已经完成。
4. **推理兼容。** 这一项不给模型添加任何模块、参数或 buffer。保存的 checkpoint、HF 加载和 vLLM 加载都与 Q24 相同。
5. **历史兼容。** 以下语义均未改变：`loss.hidden_state` 的三种误差、整层 MSE、旧计划和旧结果。没有该配置键时，训练器的
   每条路径都与改动前相同；λ = 0 时，CE / KD 的值和梯度与不加该键时逐位相同。

## 2. 实现改动和定向验证

### 2.1 改动

| 位置 | 改动 |
| --- | --- |
| `src/aadistill/training/module_output.py` | 新模块：配置校验、按适配器解析取点、主机缓冲区、教师目标收集与拒绝检查、学生侧函数与 hook、归约、日志汇总、目标身份 |
| `src/aadistill/training/train.py` | 可选配置键 `loss.module_output`（只走 head-row 路径，不与 `loss.hidden_state` 同用）。`_accumulate` 接受第四个权重和 `module_points`，每个 micro-batch 的主体移入 `_micro_step`（逻辑不变）。`objective_gradient` 接受 `build_unweighted` 和 `module_points`。step 和验证的 `module*` 指标，目标身份写入执行记录 |
| `src/aadistill/initialization/specs/arch.py`、`adapters/qwen3.py` | `residual_writes` 接口及其 Qwen3 实现 |
| `scripts/stages/stage-1/module_output_supervision/` | `common`、`design`（设计与证据核对）、`plans`（预计计划、逐字段差异、正式计划）、`driver`（pod 上的诊断）、`diagnostic`（分析、系数规则、冻结）、`analysis`（登记的分析）、`quote`、`launch` 和测试 |
| `scripts/stages/stage-1/depth_merge/{common,plan,train_driver,session}.py` | 注册新臂；初始化记录必须是 FAA 的 Q24 记录；预计计划允许 λ 为 null；`loss.module_output` 和系数绑定进入计划；正式计划只从冻结的系数记录派生；没有正式计划时 `attempt` 明确拒绝（原来是文件不存在的崩溃） |
| `scripts/shared/pod/autoinit_preflight_setup.sh` | session kind `stage1_module_output_supervision` 的授权分支，与 FAA 的分支逐行相同，只有名字不同 |
| `tests/architecture/test_cuda_surface_preserved.py` | 新增一轮核心语义改动的登记（以 8b6600dc 为基准） |
| `tests/training/test_module_output.py` | 14 个核心 CPU 测试 |

**复用的现有能力。**

- `hidden_state`：FP32 / float64 累加规则（`_acc`）、数值拒绝类型 `NonFiniteHiddenState` 及其拒绝条件、KD 行的扁平索引
  （`flat_rows`）、逐 token 误差的逐行梯度算术。
- 训练器：`objective_gradient`、`_accumulate` 中 micro-batch 损失的有限性检查和更新拒绝、memory probe、配置哈希与
  resume identity 的恢复核验。
- V3-MSE 诊断：固定训练批次规则、逐张量 float64 Gram 项和主机暂存的做法、参数指纹检查、按批次续跑和截止时间处理。

### 2.2 定向验证（只在 CPU 上做；不是 GPU 验证）

核心测试 `tests/training/test_module_output.py` 共 14 个，全部通过，覆盖：

- 取点就是适配器给出的残差写入点，学生和教师按同一层号对应。
- 教师目标等于其模块输出在 KD 行上的值，只取一次、不建计算图；模块运行两次会被拒绝。
- 整个 step 的项等于 float64 参考公式，覆盖整个 step 的 KD 行，而不是 micro-batch 均值的平均；损失和日志的组成正确。
- 教师无梯度，学生各分支和上游都有梯度；梯度等于参考公式的 autograd 结果，两个取点之和等于整项。
- λ = 0 时 CE、KD、梯度范数和每个梯度张量都逐位相同。
- checkpointing 开启时（每个 block 都确实重算：每个 `o_proj` 每个 step 执行 4 次），损失和梯度与关闭时一致，72 个项各登记
  一次，前向结束后没有 hook 残留，缓冲区已归还。
- 零能量、NaN 目标、倒数溢出都按定义拒绝，参数和 step 计数不变，留下证据，缓冲区归还。
- 不合法的配置一律拒绝：λ 为 null、负数、inf、nan 或 bool；取点重复或未知；层数或宽度不同；没有 kd_support；与
  hidden_state 同用。
- 不同目标或不同 λ 的 checkpoint 互不恢复（配置哈希不同）。

实验测试 `scripts/stages/stage-1/module_output_supervision/tests` 共 28 个（本次更正：审核后修订新增 8 个反例测试，见第 8 节），全部通过，覆盖：

- 设计由派生得出，并写明范围（没有未训练初始化评测）。
- 已提交的证据核对结果。
- 预计计划的逐字段分类。
- λ 未冻结时没有正式计划；用临时的冻结记录派生出的正式计划，与预计计划只差系数。
- 初始化记录必须是 FAA 的 Q24 记录。
- 系数规则和七项条件，以及每项不通过时都不给系数。
- 训练发行检查在 λ 未冻结时拒绝，诊断发行检查通过。
- 冻结命令在没有系数时拒绝。
- 诊断 driver 在小型 CPU 模型上端到端运行（开启 checkpointing，工程步使用真实的 AdamW），其分析能读出全部登记量。
- 登记的分析在真实封存的 Q24 评测集上运行：用 Q24 自己的评测集冒充新臂，Δ = 0，判为 NOT_DISTINGUISHED，m = 1，
  非思考模式按串行守门只作描述。

受影响代码的定向回归结果见第 7 节。没有运行核心全量测试。没有新的 GPU 验证，也不把旧的 GPU PASS 用于这条新路径。

## 3. 与原 Q24 计划的差异

预计计划为 `logs/stages/stage-1/module_output_supervision/plans/expected/training_plan_mos_q24.json`，由
`depth_merge/plan.py` 从 FAA 的 Q24 单元派生，并绑定同一个初始化记录 `b089589b…`。逐字段差异记录在
`results/mos_plan_diff.json`，每个不同的字段都归入下面四类之一，没有不允许的变化：

| 类别 | 叶子数 | 内容 |
| --- | ---: | --- |
| 新增辅助目标 | 11 | `loss.module_output` 的 points / layers / rows / error / combine / weight（null）；计划的 `coefficient` 绑定（NOT FROZEN）；`status: EXPECTED` |
| 必要诊断 | 0 | 训练中没有诊断；系数诊断单独作为一个会话 |
| 执行实现 | 5 | 本研究自己的 `execution.json`：说明文字、路径、sha256 不同，`trainer_env`（expandable segments）与 Q24 完全相同 |
| 运行身份 | 19 | unit / arm / run_name / out_dir / student_path（同一初始化字节的 pod 路径）、study_id、design_sha256、pod_root、relay_prefix_root、derived_from、derivation_checks |

**与原 Q24 逐字段相等的部分。**

- 计划级：schema、seed_order、units_dir、durability、evaluation_protocol、checkpoint_policy、init_record、seed_policy。
- 单元的 effective_schedule、evaluations、kind、seed、initialization、lineage（教师、tokenizer、初始化、数据）。
- 配置中除上述声明字段外的所有字段：schedule（9,701 步，warmup 485，cosine 到 0.1）、batch（2 / 1，cross_context）、
  optim（AdamW 5e-5、wd 0.01、(0.9, 0.95)、eps 1e-8、clip 1.0）、seed、packing / rung / data_dir / block_len、
  trainable_patterns、dtype / autocast / gradient_checkpointing、teacher、intervals（验证每 1,212 步，64 条序列）、
  checkpoint（每 1,104 步保存，保留 1 个）。
- loss 中除 `module_output` 外的所有字段：CE 0.25、KD 1.0、温度 1.0、assistant、Top-200 + tail。

**冻结后的正式计划只能与预计计划在三处不同：** `loss.module_output.weight`、`coefficient` 和 `status`
（`plans.py formal-check`）。

**恢复身份。**

- 取点、层对应、mask、误差、归约和 λ 都在单元配置里，配置哈希绑定它们，每个 checkpoint 又绑定配置哈希。
- 该项的实现身份（目标 id、归约 id、行块大小、项数、family、`module_output.py` 源码的 sha256）由训练器写入每个
  checkpoint 的 resume identity，恢复时逐项比较；只有设置了 `loss.module_output` 时才加入，其他训练不变。
- 因此原 Q24 的保存点和 final（配置中没有该项）都不能作为新目标下的合法训练进度；不同 λ、不同实现之间也互不恢复（均有
  CPU 测试）。

## 4. 系数诊断：协议、实现、身份、命令和独立报价

### 4.1 协议（执行前登记于 `round.json :: diagnostic` 和 `design.json :: diagnostic`）

**模型和批次。**

- 模型：Q24 的未训练初始化（正式训练的起点字节），只读不训练。不以 Q24 的 final 作为读数点，因为那是另一状态、另一训练
  预算。
- 批次：seed 20260726 训练流中的 8 个 optimizer step，floor(k × 9701 / 8)，k = 0..7，即 0、1212、2425、3637、4850、
  6063、7275、8488。
- 这 8 个批次的序列索引与 V3-MSE 登记的完全相同（同一 pack、同一 seed）。KD 行数每批 900–6,381，合计 33,260（按步序
  分别为 4,584 / 3,481 / 5,028 / 2,764 / 6,106 / 900 / 4,016 / 6,381）。（本次更正：此前的摘要把范围写成了从第一批
  开始。）
- 不读 eval-set-1 和验证序列，不用正式评测集选系数。

**每个批次的测量（未训练初始化，所有 optimizer step 都被拒绝）。**

1. **统计（不建计算图，在任何拒绝规则之前）。**
   - 对每个（block、取点、KD 行）记录：教师能量 ‖t‖²（`e64`，float64）、‖s − t‖²、‖s‖²、⟨s, t⟩（float64），按 float64
     保存；训练器所用的 float32 能量另存为 `e32`（float32）。（本次更正：此前四个 float64 量被降成 float32 保存。）
   - 对每个项计数：非有限目标、零能量、非有限能量、倒数溢出。
   - 统计和计数（`rows/step_<n>.npz`、`stats/step_<n>.json`）在梯度阶段开始之前就写出，之后的任何失败都不会让它们丢失。
     （本次更正：此前它们在梯度阶段之后才写出。）
2. **四次梯度。** 都通过训练器自己的累积路径（`objective_gradient`），取裁剪前梯度，只构建有权重的项：
   - `g_b`：(0.25, 1, 0, 0)，即 0.25 CE + KD；
   - `g_A`：只算 attention 项；
   - `g_F`：只算 FFN 项；
   - `g_aux`：两项都算。
   - 单取点的两次计算保留配置中的取点权重，所以 g_aux = g_A + g_F（实现检查）。这是两次独立的辅助损失计算，不是把同一个
     损失的梯度按参数分组。
   - **拒绝和非有限值留下机器可读的记录（本次更正）。** 模块项的拒绝（`NonFiniteHiddenState`）和训练器的有限性拒绝
     （`NonFiniteTrainingError`）会连同证据写入该批次的记录；非有限的 Gram 项按名字记录（strict JSON 把非有限数写成
     名字）。分析因此明确得到 NO COEFFICIENT。拒绝规则本身不变：不加 epsilon，不 clamp，不跳过位置，不以零代替异常。
3. **Gram 项。** 对每个可训练张量计算 float64 的 bb aa ff af ba bf xx bx 和 ‖g_aux − (g_A + g_F)‖²。g_b 和 g_A（之后是
   g_A + g_F）暂存在主机内存，每次只把一个张量放到设备上。按参数类别和 block 分组的汇总只作描述，不等于分别计算的两类
   辅助损失。
4. **工程验证。** 在初始化的一次性副本上用真实 AdamW：
   - base 与该项（工程权重 1.0，只用于测量显存和时间，不是候选值）各跑典型批次 6 步、最坏情况批次 3 步；
   - 最坏情况批次是 KD 行最多的两条序列 593 和 1459，每条 7,971 行；
   - 记录步时、训练器的 memory probe、峰值 allocated / reserved、设备最少剩余显存、主机缓冲区。

**需要的读数及其来源。**

| 读数 | 来源 |
| --- | --- |
| attention、FFN 两类相对误差及其按层分布 | 统计 → `rows.by_point_layer`、`mean_relative_error` |
| 教师能量最小值和低分位数，零值、非有限值、倒数溢出计数 | `rows.teacher_energy`、`counts_total` |
| 接近零的能量是否造成异常大的误差或梯度 | 每个模块能量最低 1% 的行占误差之和的比例、占模块输出梯度平方和 Σ 4r/‖t‖² 的比例；单个位置占一个批次项的最大比例 |
| g_b、g_A、g_F 和合成梯度 | Gram 项 |
| 范数比、方向关系、两类是否抵消 | ρ = ‖g_aux‖/‖g_b‖，以及 ρ_A、ρ_F、cos(g_b, ·)、cos(g_A, g_F)、‖g_A + g_F‖²/(‖g_A‖² + ‖g_F‖²) |

### 4.2 选择固定总系数的规则（`mos.lambda.gradient_ratio_v1`）及冻结依据

> **2026-12-26 修订 r1：** 计算规则不变。本节登记的七项适用性条件已不再全部作为门槛：五项改为描述性诊断，冻结条件改为
> 硬性正确性检查加维护者批准，见 `DIAGNOSTIC.md` 第 10 节。本节保留当时的登记原文。

**规则。** λ = 0.25 / median_k ρ_k，四舍五入到两位有效数字，其中 ρ_k 为第 k 个批次在 λ = 1 时的 ‖g_aux‖/‖g_b‖。

**ρ* = 0.25 的含义（本次更正）。** 它只描述未训练初始化上、8 个登记批次的原始（裁剪前）梯度范数比的中位数：在起点上
让辅助梯度约为基础梯度的四分之一，足以起作用，同时 CE + KD 仍是主目标。V3-MSE 报告过同样的目标比例列，它被采用的系数对应
的比值为 0.22。

它不保证训练后期仍是这个比例，因为两个梯度都会随学生的学习而变化；也不代表该项在 AdamW 更新中的占比，因为 AdamW 按各坐标
的二阶矩估计缩放，裁剪作用于合成梯度。

**七项适用性条件，先于系数检查。** 任何一项不通过，规则就不给系数；报告会提出定义修订供审核，绝不在实现中自动换成另一种
损失。

| 条件 | 阈值 |
| --- | --- |
| 全部可计算：没有零能量、非有限值、倒数溢出、非有限损失；没有被拒绝的批次；没有非有限的梯度内积（本次补充后两项） | — |
| 每个模块能量最低 1% 的行占该取点相对误差之和的比例 | ≤ 10% |
| 单个（block、取点、位置）占一个批次项的比例 | ≤ 1% |
| 能量最低 1% 的行占模块输出梯度平方和的比例 | ≤ 10% |
| 批次间 ρ 的最大值与最小值之比 | ≤ 3 |
| 两类相互抵消：pooled 的 ‖g_A + g_F‖² / (‖g_A‖² + ‖g_F‖²) = 1 + 2⟨g_A, g_F⟩ / (‖g_A‖² + ‖g_F‖²)。这是对内积相对平方范数和的约束，只有两者范数相等时才等价于 cos(g_A, g_F) ≥ −0.25（本次更正：删除了原来"即 cos ≥ −0.25"的说法） | ≥ 0.5 |
| 线性检查：‖g_aux − (g_A + g_F)‖ / ‖g_aux‖ | ≤ 1% |

**只报告、不设门槛的读数：** cos(g_b, ·)、每类自身与 g_b 的比值、按层误差分布、按参数组的占比。

**冻结。**

- 审核后运行 `diagnostic.py freeze --decision "<维护者的决定和日期>"`，写入
  `configs/stages/stage-1/module_output_supervision/coefficient.json`（status FROZEN）。
- **分析前先核验（本次更正）。** `analyze` 先核对每个原始记录，任何一项不符都拒绝分析，不会给旧记录贴上当前设计的 SHA：
  - 报告、每个批次的记录 / 统计 / 行数据、工程记录都由当前代码树预期的身份产生：设计 SHA、目标实现（目标 id 及
    `module_output.py`、`hidden_state.py`、`train.py`、`driver.py` 的 sha256）、设计登记的输入（初始化、pack、教师分片）；
  - 批次是设计登记的批次；
  - 来源是报告的 run，或它按名字接管的 run；
  - 各文件的字节与记录绑定的一致。

  分析结果用 sha256 绑定它读过的全部文件：批次 JSON、统计、rows NPZ、engineering、report。
- **冻结时重新派生（本次更正）。** `freeze` 从封存记录重新派生分析，与已提交的分析做完整的规范化比较，只排除
  `computed_utc`；同时重新确认报告为 COMPLETE、四个工程场景都是 OK、规则给出了值。若文件已经存在（冻结的系数永不重写），
  也会拒绝。
- **正式计划和训练发行复核（本次更正）。** 正式计划的派生和训练的发行检查都调用 `coefficient_problems`，逐项重复以上
  核对。冻结记录对应的诊断一旦不再成立，就既不能派生计划，也不能发行：例如设计或实现变了、工程记录被更正、报告变为
  失败。
- 训练期间不动态调权，不按正式评测表现挑系数，不扩展成多个候选的训练搜索。

### 4.3 实现与身份

- **pod 端 driver：** `driver.py`，kind `mos_diag`，session kind `stage1_module_output_supervision`。
- **输入：** 从 relay 取 FAA 的 Q24 初始化（`durable/stage1_ffn_attention_allocation/faa_ffn3200_q24/init/9acc2833…`）和
  A-MIX pack，逐个重新计算哈希；教师分片按原单元的 lineage 核对；加载后的每个张量都与文件逐一比较。
- **主机可用内存门槛（本次更正）：** 32 GiB，登记在 `design.json :: diagnostic.host_memory`。依据是两份 fp32 梯度暂存约
  13 GB、pinned 缓冲区约 6 GB，加上加载模型时的主机副本。门槛在实际 pod 上读取（`/proc/meminfo :: MemAvailable`）并写入
  报告：低于门槛，或者读取失败，都在任何取数之前拒绝；读取失败不再视为通过。
- **授权绑定的记录（sha256）：** round `f161a328…` / design `d8d0c8b1…` / execution、预计计划 `4e109a90…`、原计划
  `b58942b0…`、原初始化记录 `b089589b…`。pod 端 setup 会从自己的 checkout 重新派生这些值。（本次更正：修订后的 round、
  design 和预计计划的值。）
- **dev box 端分析：** `diagnostic.py analyze --store <scr>/store/out --write` → `results/mos_diagnostic.json`。
- **输出：** 每个批次的记录、统计和行数据随每次 poll 安全拉回；到达截止时间时写 STOPPED_DEADLINE。
- **续跑（本次更正）。** `--resume` 复用已有的归档接管（`teacher_parent_initialization.train_driver.take_over`）和
  manifest 核验，同时支持目录和启动器实际生成的 `.tgz`（`depth_merge.session.stage_resume`）。
  - 来源缺失、归档损坏或 manifest 不符，一律明确拒绝。
  - 记录、统计、行数据完整，且身份与本次 run 一致的批次直接复用；其他批次另存后重新计算。
  - 旧 attempt 的 report、engineering 和 error 不带入，接管记录 `restored.json` 中会列出它们。

### 4.4 命令（全部是授权动作，等批准后才执行；本轮只运行了只读的 `budget`）

```
export PYTHONPATH=src:scripts:scripts/stages/stage-1
L=scripts/stages/stage-1/module_output_supervision/launch.py
.venv/bin/python $L grant  --kind mos_diag --decision "<决定>" --granted-by maintainer --project-cap-usd 1565
.venv/bin/python $L issue  --kind mos_diag --run-id mos_diag_<UTC> --expected-usd 0.82 --hard-cap-usd 1.8291
#   然后：session commit + push，stage_bundle，launch（--max-price 1.11 --gpu-count 1 --disk-gb 100），closeout
.venv/bin/python scripts/stages/stage-1/module_output_supervision/diagnostic.py analyze --store <scr>/store/out --write
```

### 4.5 独立报价（`results/mos_quote.json`，提案 `plans/proposal_mos_diag.json`）

- **预计：** driver 28.2 分钟（取数 3 + 加载 4 + 8 个批次 12 + 工程 8.7 + 报告 0.5，均为推算），加上 setup 5.5 分钟（Q24
  会话实测）和收尾 10 分钟，共计费约 43.7 分钟，约 **$0.82**。
- **上限：** driver 时间按 1.5 倍取 42.3 分钟；硬终止 96.4 分钟；按启动器自己的算法，单次及累计上限为 **$1.8291**
  （L40S 价格上限 $1.11/h，100 GB Container Disk）。
- **收尾预留：** $1.00。
- **资金（2026-12-26 08:30 UTC 实时读取）：** $1,565 上限下剩 $19.6865，余额 $19.69，账户中没有 pod 和 volume。诊断需要
  $2.83（上限 + 预留），在当前资金内；`launch.py budget --kind mos_diag` 给出 fundable。
- **不占用的额度：** 不使用 FAA 的任何剩余额度（build $1.34、train $13.84 都不为本研究出资）。

## 5. 正式训练：预计计划、报价、存储及接续

### 5.1 预计计划和统计登记

**计划。** 预计计划见第 3 节。λ 冻结后：`plans.py formal --write` → `plans.py formal-check`，然后
`quote.py --live --write`（按实测步时比重新报价）。

**统计（`design.json :: analysis`，在任何新臂结果存在前登记）。**

- **主要比较：** 思考模式，570 题静态流体正式核心、558 个独立组，只有一对：`mos_q24 − faa_ffn3200_q24`。
- **关键次要比较：** 非思考模式，同一对。
- **检验：** 沿用项目已有实现（`single_operator_budget.analysis.decide` 与 FAA 的评测集读取）：
  - 按独立组的逐题配对双侧 sign-flip 检验，B = 100,000；
  - 95% 组 bootstrap 效应区间，10,000 次，未校正，只列在检验旁边，不作判定依据；
  - 每种模式只有一对，所以 Holm 的 m = 1，即单独的 0.05 双侧检验。不照搬 FAA 的三对比较。
- **串行守门：** 只有思考模式的检验拒绝原假设（双侧，无论方向）时，才正式检验非思考模式；否则非思考模式只报告差值和区间。
- **正式判定的前提：** 两臂都覆盖全部 570 题。判定结果只有 `MOS_Q24_BETTER`、`FAA_FFN3200_Q24_BETTER` 或
  `NOT_DISTINGUISHED`，NOT_DISTINGUISHED 永远不解读为等价。
- **区间的含义：** 只反映固定 checkpoint 下的题目抽样，不包含训练随机性；只有一个 seed，属于探索性结果。eval-set-1 是
  development-exposed。
- **两臂必须同一协议：** 每种模式下两臂的评测集 protocol digest 必须相同（原 Q24 为 030ba2ac… / fa184668…）。
- **分别报告、不合成总分：** 其他能力单元（correct 和 usable）、终止方式、实际生成 token（全部轮次；自然终止作为子集
  单独列出）、训练时间和显存。
- **不据此宣称的事项：**
  - 辅助 MSE 或验证 loss 下降不等于能力改善；
  - 本轮没有 Q24 的整层 MSE 对照，所以不宣称"优于整层 MSE"；
  - 不计算未测的初始化行为损伤与恢复量。
- **原 Q24 的封存结果已重新核对（`results/mos_evidence.json`，全部通过）：**
  - 计划单元的配置哈希等于实际训练时的配置哈希 68ebea61…；
  - 两种模式的评测集完整，绑定到 final 8ff9cf7d…；
  - 重新评分得到 225 / 208，与 FAA 的分析一致。

### 5.2 报价（`plans/proposal_mos_train.json`；步时比尚未实测）

**依据。** 时间来自 FAA 会话中实测的 Q24 单元：

- setup 5.49 分钟，到开始训练 1.22 分钟；
- 训练 1,026.75 分钟（6.35 秒/步，在 pair pod 的一张 GPU 上测得）；
- final 2.25 分钟，思考模式评测 67.85 分钟，非思考模式评测 8.17 分钟。

**步时比是推算值。** 依据主机传输量：平均每个 micro-batch 3.75 GB，最多 14.7 GB，按 12–25 GB/s 计。预计值取 1.10，上限
取 1.30。诊断实测后，同一条命令会改用实测比值。

| 项 | 数值 |
| --- | --- |
| 预计计费时间 | 1,229.6 分钟，约 **$23.17** |
| attempt 规则 | FL 的单臂规则，不含 monitor 节点：训练前 31.8 分钟，训练窗口 1,535.0 分钟（1,334.78 × 1.15），训练后 127.5 分钟 |
| driver 时间 | 1,694.3 分钟 |
| 单元截止 | 25.58 小时 |
| 硬终止 | 1,831.0 分钟 |
| 单次及累计上限 | **$34.524**（L40S 上限 $1.11/h，150 GB Container Disk） |
| 收尾预留 | $1.00 |

**资金缺口（实时读取）。** 诊断和训练合计需要 $37.3531，而上限下剩 $19.6865、余额 $19.69，上限和余额各差约 $17.67。按
规则建议上限 +$20（至 $1,585）并充值 $20，由维护者决定，本轮没有调整。`launch.py budget --kind mos_train` 给出不可出资，
并明确写出"没有正式计划"。

### 5.3 存储

| 位置 | 情况（实时） |
| --- | --- |
| relay | 已用 40.45 GiB，剩余空间 47.06 GiB。训练需要 40.56 GiB：两个保存点轮转的峰值 2 × 21.24 GB、final 8.12 GB、收尾归档和 1 GiB 余量，放得下。初始化从 FAA 的 prefix 读取，不新增副本 |
| 开发机 | 空闲 54.05 GiB（与其他项目共用）。诊断证据上限 0.5 GiB，训练 1.5 GiB，各自都保留 2 GiB 余量 |
| Container Disk | 诊断 100 GB，训练 150 GB（FAA 单臂的值） |

本轮不购买存储、不退役任何模型、不调整项目上限。

### 5.4 显存（`results/mos_memory.json`；全部是推算，不是实测）

**对象清单。**

| 对象 | 位置 | 生命周期 | 大小（设备项按最多 7,971 个 KD 行计） |
| --- | --- | --- | --- |
| 教师目标（KD 行） | 主机（pinned） | 教师前向 → 该 micro-batch 的反向 | 3.02 GB（按 8,191 行一次分配） |
| 学生模块输出（KD 行） | 主机（pinned） | 学生前向 → 反向 | 3.02 GB（同上） |
| 逆能量和行索引 | 设备 | 教师前向 → 反向 | 2.4 MB |
| 每模块前向临时对象 | 设备 | 一个 1,024 行的块 | 52 MB |
| 每模块反向临时对象 | 设备 | 该模块反向期间：输出梯度 [B·T, H] 及其与残差路径梯度之和，加一个块 | 131 MB |
| 通过 saved-tensor hooks 保存的张量 | — | — | 0 |
| 新增的参数、buffer、optimizer 状态 | — | — | 0 |

**推算。** 原 Q24 实测峰值 allocated 39.71 GiB、reserved 42.25 GiB，最少剩余 1.20 GiB（L40S 44.39 GiB）。叠加后，设备峰值
约增加 0.13 GiB，最少剩余约 1.07 GiB；分配器碎片没有建模。

**由谁实测。** 实际峰值和吞吐由诊断的工程步实测，包括最坏情况批次。不据推算改用 A100：只有当 L40S 上出现实测的 OOM，且
在 `training.memory.on_oom` 的各步处理之后仍然存在时，才另行提出申请。

### 5.5 接续和恢复

- **执行：** 一个 L40S，DMR1 的训练链路（`single_operator_budget.train_driver`）。
- **保存点：** 每 1,104 步一个，保留 1 个，采用两份副本轮转（新保存点上传、重新下载核对并交接之后，才删除上一个）。final
  在 relay 上核对后保留。
- **恢复：** 只从本单元自己经过核对的保存点恢复。原 Q24 的保存点和 final 因配置哈希不同，会被拒绝。
- **证据回收：** 每次 poll 都拉回，收尾时按 artifact spec 归档。

**接续顺序：**

1. 诊断授权 → 会话 → `diagnostic.py analyze --write`；
2. 审核：冻结 λ，或要求修订定义；
3. `diagnostic.py freeze`；
4. `plans.py formal --write` 和 `formal-check`；
5. `quote.py --live --write`，用实测步时比重新报价；
6. 训练授权（含资金决定）→ 发行；发行前 `train_ready` 会检查冻结、正式计划和工程实测；
7. 训练与两种模式评测 → 收尾 → `analysis.py --evidence <scr>/store/out --write`。

## 6. 事实分类

| 类别 | 内容 |
| --- | --- |
| 已验证（CPU / $0 / 只读） | 核心实现及其 14 个测试；实验层 28 个测试（含第 8 节的反例）；证据核对（初始化、教师、计划、训练运行、final、两套评测集与重新评分）；8 个批次的索引和 KD 行数；预计计划与逐字段差异；λ 未冻结时正式计划和训练发行都拒绝；实时价格、库存、资金、relay 和开发机空间（2026-12-26 08:30 UTC 读取） |
| 推算 | 设备峰值增加约 0.13 GiB、最少剩余约 1.07 GiB；主机 pinned 内存约 5.62 GiB（按 8,191 行一次分配）；步时比 1.10（上限 1.30）；诊断各部分时间；训练费用 $23.17 和上限 $34.52 |
| 尚待 GPU 验证 | CUDA 上的数值和 pinned / non_blocking 拷贝；真实峰值显存与吞吐（典型和最坏情况）；主机内存是否足够；真实模型上各取点的误差、能量分布和梯度几何 |
| 尚未冻结 | λ（`loss.module_output.weight`）；正式计划；正式训练报价中的步时比 |

## 7. 当前状态及需要审核的事项

> **已更新：** 当前的状态和审核事项见 `DIAGNOSTIC.md` 第 17 节。本节是诊断前准备时的状态，保留原样。

**当前状态：** READY_FOR_REVIEW。提交并推送到 `research/reasoning-inheritance`，没有合并 main。

**需要审核的事项：**

1. **诊断申请 `mos_diag`：** 是否批准，预计 $0.82，单次及累计上限 $1.8291，在当前资金内。
2. **系数规则：** ρ* = 0.25 和七项适用性条件及其阈值是否合适；冻结只在诊断之后、经审核进行。
3. **主机内存：** 诊断前在实际 pod 上要求可用内存 ≥ 32 GiB（读取失败即拒绝）；训练期间使用约 5.6 GiB 的 pinned 缓冲区（按 micro-batch 最多 8,191 个 KD 行一次分配）。这两点都需要 pod 的实际内存支持，
   由诊断实测。
4. **资金：** 正式训练需要上限 +$20 并充值 $20（按推算的步时比；诊断后会重新报价）。
5. **统计登记：** 一对比较，m = 1，非思考模式的双侧串行守门，是否同意。
6. **范围：** 不安排未训练初始化的评测；FAA 的相应未测项保持为待讨论。

**定向回归（受影响代码；不是核心全量测试）。** 结果记录在发出的提交说明和最终回复中。

## 8. 修订记录（2026-12-26，审核 `918dfffa` 后，$0）

本节记录维护者审核 `918dfffa` 后的修复。范围不变：单候选、seed 20260726、原 Q24 初始化与恢复预算不变，λ 仍未冻结，没有授权或运行
任何付费会话。

### 8.1 修复项

| # | 位置 | 修复 |
| --- | --- | --- |
| 1 | `diagnostic.py`（`verify`、`analyze`、`freeze`、`coefficient_problems`）；`depth_merge/plan.py`（`arm_module_output`）；`plans.formal_problems`；`launch.train_ready` / `engineering_problems` / `diag_completion` | 先核验，再分析：每个原始记录的设计、实现、输入、批次、来源和文件字节都要核对，分析绑定它读过的全部文件。冻结时完整重新派生，并确认报告和工程状态。计划派生和发行检查都复核冻结记录 |
| 2 | `driver.take_over`（替换只认目录的 `restore`） | 复用已有的归档接管和 manifest 核验，支持目录和真实 `.tgz`；缺失或损坏的来源一律拒绝；只复用身份一致的批次；不带入旧 attempt 的完成状态 |
| 3 | `driver.run` / `engineering` / `write_json`；`diagnostic.write_analysis` | 统计先于梯度阶段持久化，并按计算精度保存（float64；`e32` 单独保存）。三类拒绝和非有限 Gram 都留下机器可读记录，分析得到 NO COEFFICIENT 并可以写出 |
| 4 | `round.json`（`coefficient_rule.why`、`point_cancellation_rule`、`computable_rule`、`host_memory`）、本报告 | 删除错误的"等价于 cos ≥ −0.25"；ρ* 只描述起点 8 个批次；KD 行范围改为 900–6,381；主机内存门槛在 pod 上读取，读取失败即拒绝 |

### 8.2 反例：修复前后

"修复前"一列是在 `918dfffa` 的 worktree 中用同样的小模型场景实测的结果；"修复后"一列来自实验测试
（`module_output_supervision/tests/test_mos.py`）。

| 反例 | 修复前（`918dfffa`） | 修复后 |
| --- | --- | --- |
| 旧设计的记录在新设计下重新分析 | 被接受，分析写上新设计的 SHA | 拒绝："made under another identity" |
| 另一实现的记录 | 记录中没有实现身份，无从识别 | 拒绝："batch 1: made under another identity" |
| 分析之后，工程记录被更正为 OOM（报告也重新绑定） | 冻结被接受（weight 0.0051） | 冻结拒绝："not the four OK"；冻结后再更正时，`coefficient_problems` 报告不再成立，计划派生和发行都被拒绝 |
| 分析之后，报告变为失败 | 冻结被接受 | 冻结和 `coefficient_problems` 都拒绝："not COMPLETE" |
| 用启动器的真实 `.tgz` 续跑 | 静默恢复 0 个批次 | 真实 `stage_resume` → 归档 → `driver --resume`：已完成的批次复用（`RESTORED`），只计算剩余批次（`MEASURED`）；旧 report 和 engineering 不带入；身份被改动的记录另存后重新计算 |
| 续跑来源缺失或归档损坏 | 静默视为没有可恢复的内容（来源缺失时恢复 0 个） | 拒绝，并写入 error.json |
| 训练器有限性拒绝（学生 final norm 中有 NaN） | driver 因未捕获的异常失败，没有保留 rows 或记录 | 统计已持久化；批次记录 refused = `NonFiniteTrainingError`；分析得到 NO COEFFICIENT |
| 零能量教师目标 | 统计在梯度阶段之后才写出 | 统计先写出（零能量计数 > 0）；记录 refused = `NonFiniteHiddenState`；分析得到 NO COEFFICIENT |
| 非有限 Gram 项 | 写 JSON 时抛 ValueError，记录丢失 | 按名字记录（"inf"）和 `nonfinite_tensors`；分析得到 NO COEFFICIENT，分析结果仍可写出 |
| 主机内存读取失败 | 门槛放行，直接进入取数 | 在取数前拒绝（REFUSED_HOST_MEMORY）；低于 32 GiB 同样拒绝 |

### 8.3 诊断申请是否变化

- **范围和金额不变。** 预计 $0.82，单次及累计上限 $1.8291，收尾预留 $1，仍在当前资金内。
- **授权需绑定的身份变了。** round、design 和预计计划的 sha256 都已改变，发行时要绑定修订后的值。
- **报价读数未刷新。** 本轮没有重新读取实时价格和资金，报价沿用 2026-12-26 08:30 UTC 的读数。


## 9. 第二次审核后的修订（2026-12-26，审核 `f8351395` 后，$0）

维护者接受第 8 节的修复，指出还剩一处接续问题，并在这处修复和定向验证通过后，按原范围授权执行 `mos_diag`。

| 项 | 修复前（`f8351395`） | 修复后 |
| --- | --- | --- |
| 多次接续的来源链 | `take_over` 只从上一 attempt 的 report 继承来源。B 接管 A 后异常退出、没有 report 时，C 再接管 B 得到的来源链只有 `[B]`，A 的批次虽被复用，最终 verify 却拒绝（新测试在 `f8351395` 上实测失败：`['mos_diag_b'] == ['mos_diag_b', 'mos_diag_a']`） | `driver.inherited_chain`：删除旧 attempt 文件前，先核验并承接旧 `restored.json` 的来源链。该文件在任何测量之前写出，异常退出后仍在 |
| 来源链的核验 | — | 核验内容：schema、那次接管本身通过了检查、run 名单的格式；有 manifest 时，文件字节须与 manifest 一致，run 须是归档的来源 run。不从批次记录中的 run id 扩充允许名单 |
| artifact 归档清单 | 不含 `module_output_supervision/stats/*.json`（正常增量回收已覆盖） | 已加入 `configs/stages/stage-1/module_output_supervision/artifacts.json` |

真实归档反例（`test_a_chain_of_takeovers_survives_an_attempt_that_failed_without_a_report`）的流程和结果：

- A 完成部分批次 → `stage_resume` 归档 → B 接管后异常退出，没有 report → B 的归档 → C 接管。
- A 和 B 的合法批次都被复用；C 的来源链为 `[B, A]`，`verify` 和 `analyze` 都通过。
- 记录声称来自无关 run 时被拒绝；takeover 记录与归档 manifest 的来源 run 不符时，在接管阶段就被拒绝。
