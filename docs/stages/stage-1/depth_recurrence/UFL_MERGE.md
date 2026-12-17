# U-FL-Merge（V3-MSE-U-FL-Merge）：训练前准备与审核方案

**状态（2026-12-17 UTC）：PREPARED at $0，READY_FOR_REVIEW。** 本轮没有签发、发行或运行任何付费会话。真实 merge 初始化**尚未构建**：
它需要一次付费 GPU 构建（第 10 节第一部分，独立申请）。正式训练与评测只准备了命令（第 11 节），没有执行。
已关闭的 Phase B 授权（`v3_mse_fl_train`）不资助本轮任何部分。

本文件是本轮唯一的主报告；配置、代码与记录的位置见第 2 节。

## 0. 摘要

- **研究问题**（维护者 2026-12-17）：在固定的 U-FL 循环结构与 V3-MSE-R 恢复配方下，把每个教师层段合并为共享块的初始化，
  能否在相同恢复预算下，比复制段首教师层（U-FL）得到更好的推理表现或生成行为？层选择研究暂停，转向权重 merge。
- **候选**（`M-align-eq`，对齐等权合并）：对每个多成员段 S_j，先对每个原始教师层分别做 RMSNorm gain 折叠（C）和
  功能保持的内部置换对齐（A，对齐到该段的 U-FL anchor），再对全部成员一次取等权平均 1/|S_j|；单成员段原样复制 U-FL 初始化。
- **直接对照**：已有 U-FL（`depth_loop_ufl_mse-s20260726`），复用其封存训练与评测；R 与 V3-MSE-R 作为已有参照列出。
- **已完成（$0）**：
  - 核心实现 `layer_merge.merge_aligned_uniform`。
  - 实例模块与 pod 构建驱动。
  - 新实验身份接入启动器、训练计划推导、结果绑定和收尾路径。
  - 从 U-FL 封存记录导入并核对映射。
  - 训练设计与 FL 设计的逐字段差异、预计训练计划与 U-FL 计划的逐叶差异。
  - CPU 小模型验证。
  - 开发机上无教师的真实合同与身份核对。
  - 资金、余额、relay 与开发机空间的只读读取。
  - 两份报价和提案。
- **资金**：构建可由当前余量覆盖（需 $5.00，剩 $21.359）。构建加训练需 $44.00，项目上限余量与 provider 余额各缺 **$22.641**；
  若构建按预期花 $1.44，训练（需 $39.00）还缺 **$19.081**。本轮不扩大预算、不充值（第 10 节）。
- **存储**：relay 现有余量 47.297 GiB，构建加 3.79 GiB 后为 43.502 GiB；训练需 40.0 GiB，余 3.506 GiB。不需要新存储。

## 1. 科学定位

- 现有三个循环模型（V3-MSE-R、V3-MSE-R-FL、V3-MSE-U-FL）在本 seed 下总体点估计接近，这支持调整研究优先级；
  它没有证明不同选层等效，也没有证明推理能力与具体层无关（[`V3_MSE_FL_RESULT.md`](V3_MSE_FL_RESULT.md)）。
- R 继续作为 Stage 1 深度项目基线，Stage 1 保持 OPEN。
- 本轮比较的是**两套初始化方法的整体**：U-FL 的 anchor 复制与 `M-align-eq`。不单独分离 folding、对齐和平均各自的贡献，也不为此追加实验臂。
- Folding 与置换保持每个原始层的前向函数，但这不代表后续 AdamW、梯度和 weight decay 的轨迹与参数表示无关，所以这**不是纯对齐消融**。
- 只准备一个候选、一个 seed（20260726）：不做选层、anchor、MSE 系数、循环次数、残差缩放、LoRA 或多候选组合的搜索。

## 2. 实验身份与关键位置

| 项 | 值 |
| --- | --- |
| 实验名称 | **U-FL-Merge**（模型标签 V3-MSE-U-FL-Merge），Stage 1 深度循环研究（`depth_recurrence`，研究 DMR1-R） |
| 实验臂 | `depth_loop_ufl_merge_mse`，base `UFLM`（U-FL 的结构与调度，merge 初始化） |
| 方法 ID | `M-align-eq`（与历史 `M-avg`、`M-act` 区分；V3-MSE-Mix 的身份不复用、不重新解释） |
| 会话类型 | `ufl_merge_build`（构建，自有授权）；`ufl_merge_train`（恢复训练与两种模式评测，自有授权） |
| 注册的 merge 设计 | `configs/stages/stage-1/depth_recurrence/ufl_merge_design.json`（sha256 `f1d1dde2…`） |
| 训练设计（生成） | `configs/stages/stage-1/depth_recurrence/ufl_merge_training_design.json`（`bd9cda0b…`），由 FL 设计派生 |
| 执行设置（生成） | `configs/stages/stage-1/depth_recurrence/execution_ufl_merge.json`（`cf785956…`），U-FL 条目原样 |
| 核心函数 | `src/aadistill/initialization/planning/layer_merge.py :: merge_aligned_uniform` |
| 实例与驱动 | `scripts/stages/stage-1/depth_recurrence/ufl_merge.py`、`ufl_merge_build.py`、`ufl_merge_result.py` |
| 启动器接入 | `depth_recurrence/launch.py`（两种会话类型）、`depth_merge/common.py`（实验臂）、`depth_merge/plan.py`（执行文件）、`depth_recurrence/schedule.py`（base `UFLM`，调度即 U-FL 的） |
| 差异记录 | `logs/stages/stage-1/depth_recurrence/results/ufl_merge_design_diff.json`、`ufl_merge_plan_diff.json`（预计计划） |
| 报价与提案 | `results/ufl_merge_quote.json`；`plans/proposal_ufl_merge_build.json`（`e7adcefc…`）、`plans/proposal_ufl_merge_train.json`（`95b35ab0…`） |
| 测试 | `tests/initialization/test_layer_merge.py`（核心，新增 3 项）；`scripts/stages/stage-1/depth_recurrence/tests/test_ufl_merge.py`（本实验） |

构建产物的路径：init 在 `durable/stage1_depth_recurrence/depth_loop_ufl_merge_mse/init/<摘要前 16 位>`，统计在同目录 `statistics/…`；
采纳后的记录在 `logs/stages/stage-1/depth_recurrence/inits/UFLM/`。这些路径与 U-FL 的初始化、final 以及任何已有 final 都不重合。

## 3. 候选的完整定义

对每个 |S_j| > 1 的固定段：

```text
θ_j = (1/|S_j|) · Σ_{i∈S_j} A_{j←i}( C(θ_i) )        |S_j| = 1 时 θ_j = U-FL 的块（原样）
```

- **C（gain 折叠，沿用 M-act 的 `fold_norm_gains`）**：
  - input RMSNorm 的 gain 折进读取它的 Q/K/V 输入列，post-attention RMSNorm 的 gain 折进 gate/up 输入列，即 `W (g ⊙ x̂) = (W diag g) x̂`。
  - 两个 gain 随后置 1。norm 模块、epsilon、参数数量和可训练性不变。
  - q/k head 子归一化（`q_norm`、`k_norm`，作用在投影之后、按 head_dim、各 head 共享）不折叠。
- **A（功能保持的内部置换，沿用 M-act 的 `permute_block` 与对齐）**：
  - 每段以原 U-FL anchor（段首教师层）为参考，其他成员向它对齐。
  - FFN：在 gated-product 激活（down_proj 的输入）的 Pearson 相关上做精确线性指派，gate 行、up 行、down 列同步移动。
  - Attention：先在各 KV group 汇总写入（residual write）的余弦上匹配 KV group，再在每个匹配的 group 内按 head 写入余弦匹配 query head；
    q 行、o_proj 列与该 group 的 k/v 行同步移动，head 维度从不移动。
  - 零方差特征（方差 ≤ 均方的 1e-12）与任何特征的相关为 0，零能量写入的余弦为 0，指派的平局规则固定。不新增对齐目标或搜索方法。
- **等权**：
  - FFN 神经元、query head、KV group 以及所有块级张量（`q_norm`、`k_norm`、折叠后为 1 的 gain）都取 1/|S_j|。
  - 三层段在**一次**平均中各占 1/3，不是两次 50:50。
  - 不读取、不保留 M-act 的任何 activation importance、head/group 能量或块权重：`merge_aligned_uniform` 只接受三个置换，带其他键的对齐被拒绝。
- **顺序**：先对每个原始教师层分别折叠、对齐，再平均；不先平均原始矩阵和 gain。测试证明两种顺序给出不同的块。
- **Singleton**：
  - 段 [0] 和 [35] 原样复制 U-FL 初始化：不折叠、不置换、不平均。这由通用规则（`len(span) == 1`）实现，`src/aadistill` 不写层号。
  - embedding（与 LM head 绑定）、最终 norm 和两个 singleton 块与 U-FL 初始化逐张量、逐位一致，由构建时对照 U-FL 封存的逐张量摘要证明。

| 方法 | gain 折叠 | 内部对齐 | 合并系数 |
| --- | --- | --- | --- |
| 历史 M-avg | 无 | 无 | 等权 |
| 历史 M-act | 有 | 有 | 分槽 activation importance 加权 |
| 本轮 M-align-eq | 有 | 有 | 全部槽位等权（1/\|S\|） |

**参数处理表**（`ufl_merge_design.json :: parameters`）：

| 参数 / buffer | 处理 |
| --- | --- |
| `embed_tokens.weight`（绑定 LM head） | U-FL 初始化原样（逐位） |
| `norm.weight`（最终 RMSNorm） | U-FL 初始化原样（逐位） |
| 块 0、块 15 的全部张量（段 [0]、[35]） | U-FL 初始化原样（逐位） |
| 多成员块 `input_layernorm.weight` | 每个成员的 gain 折进自己的 q/k/v 列，然后为 1；均值为 1 |
| 多成员块 `post_attention_layernorm.weight` | 每个成员的 gain 折进自己的 gate/up 列，然后为 1 |
| `self_attn.q_proj.weight` | 列乘成员的 input gain；行按 (KV group, query head) 对齐移动（head_dim 行一起）；每个 query head 1/\|S\| |
| `self_attn.k_proj.weight`、`v_proj.weight` | 列乘成员的 input gain；行按 KV group 对齐移动；每个 KV group 1/\|S\| |
| `self_attn.o_proj.weight` | 列随 query head 移动；每个 query head 1/\|S\| |
| `self_attn.q_norm.weight`、`k_norm.weight` | 不折叠、不置换；1/\|S\| |
| `mlp.gate_proj.weight`、`up_proj.weight` | 列乘成员的 post-attention gain；行按 FFN 对齐移动；每个神经元 1/\|S\| |
| `mlp.down_proj.weight` | 列按 FFN 对齐移动；每个神经元 1/\|S\| |
| bias | 本模型族没有（`attention_bias` 为 false）；`layer_merge._params` 拒绝任何未经 adapter 角色覆盖的块参数 |
| buffer（rotary `inv_freq`） | 非持久化，不在 checkpoint 文件中，由模型按 config 重算；从不平均 |
| 整数与结构字段（head 数、KV head 数、head_dim、RoPE、RMSNorm epsilon、词表、`layer_to_block`） | 来自配置文件：init 的 `config.json` 就是 U-FL 的文件（`58e415c0…`），循环配置就是 U-FL 的（`42e58c16…`）；不平均任何结构字段 |

**构建精度与数值路径**：
- 每个张量从 bf16 教师精确拷贝为 float64（`block_tensors`），折叠、置换和平均都在 float64 中进行。
- 写回块时一次转换为 bf16（round to nearest even，`write_block`）。
- 用 adapter 的序列化器保存为一个 bf16 `model.safetensors`，保存方式与 U-FL 初始化相同（`adapter.save` 内层模型）。
- 对齐统计：
  - `PearsonMoments` 用中心化的 float64 矩，每次调用的交叉积为 float32，matmul 精度为 `highest`，拒绝 TF32。
  - `GramMoments` 每次调用为 float32 einsum，累加为 float64。
- 等价检查用 bf16 教师块的 float32 副本。

## 4. 与 U-FL 的差异表

| 条件 | U-FL | U-FL-Merge | 依据 |
| --- | --- | --- | --- |
| 教师与 revision | Qwen/Qwen3-4B@`1cfa9a72…` | 同 | U-FL 封存 init 记录的 `root_teacher` |
| 参数块 / 逻辑执行 | 16 / 36 | 同 | U-FL 封存记录的 `execution`；预计计划 `units.0.initialization.execution` 与 U-FL 逐叶相同 |
| 执行顺序、每块循环次数 | `layer_to_block`，次数 [1,2,3,2,3,2,3,2,2,3,2,3,2,3,2,1] | 同 | 同上；循环配置就是 U-FL 的文件 |
| 参数共享、逐逻辑层 KV cache | 共享块，每个逻辑层一个 cache 项 | 同 | 同一循环模型族（`recurrent_depth`），同一配置 |
| 隐藏状态监督对应 | 逻辑层 p 对教师层 p（36 对） | 同 | 计划 `loss.hidden_state.pairs` 逐叶相同 |
| 初始化 | 段首教师层原样复制 | 多成员段 `M-align-eq`，singleton 原样 | 本轮唯一的科学改变 |
| seed、步数 | 20260726，9,701 | 同 | 计划 `seed`、`steps` 相同 |
| 训练数据、顺序、batch、packing、截断、普通因果注意力 | R 的 pack 与协议 | 同 | 计划 `data`、`batch`、`stage` 逐叶相同 |
| 优化器、学习率计划、精度、可训练参数、冻结规则 | AdamW（单张量实现）、R 的计划 | 同 | 计划 `optim`、`schedule`；执行环境 `trainer_env` 逐项相同 |
| 损失 | 0.25 CE + KD + 2.5 MSE（per-token 归一化、KD 行） | 同 | 计划 `loss` 逐叶相同 |
| 监控 | 梯度监控 step 0、100、1212、3636、6060、8484、9701，两个固定 batch；状态探针 | 同 | 计划 `gradient_monitor`、`state_probe` 逐叶相同 |
| 正式评测 | eval-set-1，两种模式，8,192 上下文，nucleus_v1 解码，既有打分器与终止规则 | 同 | 训练设计的 `evaluation` 与 FL 设计相同 |
| 引擎检查 | U-FL 自己的 PASS | 本臂在训练会话中**自己运行**（权重不同，U-FL 的 PASS 不覆盖） | 计划 `engine_validation.mode = run` |
| 实验身份、路径、relay 前缀、比较对象 | U-FL 的 | 本臂的 | 允许字段 |

- **训练设计 vs FL 设计**（`results/ufl_merge_design_diff.json`）：
  - 293 个叶改变，全部在声明的键下：schedules 229（移除 R-FL 的调度）、analysis 16、not_authorized 10、comparator 9、execution 5、
    merge 4、storage.phase_2_finals 4、training.seed_decision 4，以及身份字段。
  - 实验臂条目与 U-FL 的差异只有 `label`、`base`、`init`。`hidden_state`、`checkpoint_bytes`、`seeds`、`geometry`、`num_parameters`、`execution` 相同。
- **预计训练计划 vs U-FL 已提交计划**（`results/ufl_merge_plan_diff.json`）：
  - 比较 585 个叶，71 个改变，**0 个在声明字段之外**。
  - 改变的叶：实验臂与 unit 名称、设计与 init 记录的 sha256、初始化（权重、relay 副本、记录）、pod 上的路径、lineage、
    派生检查名、执行文件路径、引擎检查记录路径、seed 决定的说明。
  - 循环配置（`recurrent_config`）与执行映射被钉住，不得改变；测试中改动它们或任一配方叶都被拒绝。
  - 这是预计计划：init 的权重 sha256 是占位符。真实计划在构建采纳后推导，必须给出同一组改变的叶。

## 5. 对齐统计与校准：数据身份、复用和成本

- **定义复用**：与 RI-LM1 和 DMR1 V1 相同。
  - 校准 profile 为 `calib.hybrid_d4_base@v2`。
  - 统计位置为 FFN 算子 `ffn.activation_importance_v0` 的位置（`positions.supervised_target_v1@v1`）。
  - 会话是 packed search 自己的会话（`packed_full_search.build_session(which='v3')`），packing 为 `sequential_truncate_v1`
    （`prefix_restart_v1`、`sha256_keyed_v1` 打乱，seed 20261105），序列长度 8,192，连续位置的标准因果注意力（P19）。
  - 预期 558 个样本、79 个打包序列、231,242 个统计位置；数量不符即停止。
  - 教师为 Qwen3-4B `1cfa9a72…`。
  - 统计代码身份 `c861b512…` 与 DMR1 V1 **完全相同**。
- **核对（$0，开发机）**：构建驱动的 `--check-only` 在当前树上推导出会话合同，journal 的算子配置哈希全部匹配。
  - 以 `cuda` 设备推导时，会话 config hash 为 `457d5adb…`，与 DMR1 V1 已封存的构建相同。
  - profiles、测量协议、forward context、算子哈希、执行与位置策略的身份都与 DMR1 V1 的封存记录逐项相同。
  - pod 上产物的预期身份：统计 `49934c47…`，checkpoint `b8e2f15f…`。代码改动会改变它们，构建以 pod 上的推导为准。
- **统计的含义**：在完整、未修改的教师的一次正常前向中，于相同 token 位置读取各层**在自己的输入上**的响应，即 gated-product FFN 特征与各 query head 的写入。
  这是同一位置上的比较，**不是**不同层接收了相同的隐藏状态。eval-set-1 从不读取：没有任何评测题参与选择置换、权重或决定是否合并某段。
- **数值复用**：
  - 可复用的只有一个 pair。DMR1 V1 已计算 teacher 层 2 对齐到层 1（`records/alignments/1-2.json`，sha256 `cb1600e1…`），作为候选提供给 `pair_alignments`；
    只有本次统计的输入（相关矩阵与 head Gram 的 sha256、head 几何、对齐代码）完全相同时才复用，换 GPU 或 kernel 导致字节不同则重算。
  - 其余 19 个 pair 从未被任何一轮计算过（RI-LM1 和 DMR1 V1 的段是别的 pair），没有现成统计文件含这些层对。
  - 不可复用部分：统计前向（34 层）与 19–20 次指派。
- **成本估计**：以 DMR1 V1 的实测为准，同一统计代码、单张 L40S、20 个 pair。
  - 统计 211 s（29 层），按层数估到 34 层约 4.1 分钟（**估计**）。
  - 指派 3,306.9 s（20 个 pair），本轮 20 个 pair 约 55.1 分钟。
  - 构建的其余部分（等价检查、候选、保存、检查、relay 副本）约 5.3 分钟。
  - 等权合并本身不需要重要性统计，但对齐仍需要校准前向与匹配计算；这部分费用已计入构建报价。
- **显存**：20 个 FFN pair 的 float64 Pearson 交叉矩共 15.1 GB，加 8.0 GB 教师，再加一个打包序列在统计位置上捕获的行（34 层，约 2.75 GB），合计约 30 GB，
  在 L40S 的 44.4 GiB 内。采用 RI-LM1 的省显存收集器，即 DMR1 V1 在 29 层、20 个 pair 规模上实测修复后的版本。

## 6. 构建流程（`ufl_merge_build.py`）

1. **合同（$0）**：导入记录的 pin、U-FL 的段、U-FL 的 178 个逐张量摘要、会话的算子配置哈希、两个产物身份。
2. **统计**：教师前向、计数核对、20 个 pair 逐个对齐并在产生时持久化（带输入身份）、置换文件保存并放上 relay（验证）。
3. **权重**：
   - 等价检查：每个成员单独折叠、每个非 anchor 成员单独置换，与未修改的教师层比较，float32，误差上限 1e-4，失败即停止。
   - 从教师重建 U-FL 的 16 块初始化，并证明它**就是** U-FL 初始化（178 个张量的 sha256 全等）。
   - 只重写 14 个多成员块；对每个多成员块复算“折叠、置换后的平均”并比较（float64，≤1e-12）。
   - 候选状态对照 U-FL 摘要：多成员块之外逐位相等，每个多成员块不同。
   - 保存后逐张量检查文件，`config.json` 必须是 U-FL 的文件；一个分片，2,003,851,776 个参数。
   - 用教师的类重载：无缺失键或多余键，每个参数与文件逐字节一致，head 与 embedding 绑定，16 层，logits 有限。
   - 写入 U-FL 的循环配置后，以循环模型族加载：16 个参数块，`layer_to_block` 为 U-FL 的，36 个逻辑层，不带与带 cache 的 logits 都有限。
   - 记录在任何上传之前写为 BUILT。
4. **持久化**：两个文件放上 relay，并用新下载验证（ON_RELAY），然后交接（COMPLETE）。
5. **接管**：
   - 已在本身份下 COMPLETE 的 init 记录直接结束；ON_RELAY 只重试交接；BUILT 则从本地文件上传或从 relay 恢复，否则重建。
   - 同身份的统计复用（本地，或从 relay 取回）；同输入的 pair 复用。
   - 其他身份的记录另存一旁，从不复用。
6. **采纳（$0，开发机）**：`ufl_merge.py adopt` 采纳构建记录，`init-record --write` 写记录，`plan --write` 推导计划（必须无声明外差异），
   然后提交，`launch.py budget --kind ufl_merge_train` 才能读取计划。

诊断只做记录，不做门槛。merged init 的初始隐藏状态误差、范数和梯度比例，由训练会话的 step-0 验证、状态探针和梯度监控测量，口径与 U-FL 相同。
不为它们设事后阈值，不因有限的初始误差宣告失败、缩短恢复训练或改变损失。数值非有限、映射错误等属于工程问题，由构建检查单独处理。

## 7. 验证结果与实际限制

**真实记录 / 真实模型配置上的验证（$0，开发机，未加载教师权重）**：
- 12 个导入记录与复用候选的 sha256 全部匹配（`pin_problems` 为空）。
- U-FL 封存记录的段、U-FL 自身的推导（`uniform_endpoint_kept`）、anchor 的 `spans_from_kept_blocks`、维护者的表格四者一致。
  共 14 个多成员段、20 个 pair，singleton 为 [0]、[35]；篡改段会被拒绝。
- U-FL 封存检查中的 178 个逐张量摘要可读，并绑定 U-FL 权重。
- 会话合同（算子配置哈希）在 cpu 与 cuda 设备上推导通过；cuda 下的校准身份与 DMR1 V1 封存构建相同，统计代码身份相同。
- 训练设计、执行文件与派生一致；设计差异与预计计划差异如第 4 节，无声明外差异。
- 构建类型经启动器的预算 dry run 判为 fundable，无问题。

**CPU 小模型验证**（真实 Qwen3 结构：宽 32、4 个 query head、2 个 KV group、head_dim 8、gain 随机化，float64）：
- Norm folding、FFN 置换、GQA 置换各自保持块功能（核心既有测试；RI-LM1 的 `equivalence_checks` 在小教师上对 5 个成员全部通过，容差 1e-4）。
- 三成员合并等于一次 1/3 平均，不等于两次 50:50；先平均再折叠给出不同的块；singleton 原样（gain 不变）；带 importance 键的对齐被拒绝。
- 一个层与其两个置换副本、经逆置换对齐后合并，保持该层的函数（相对误差 < 1e-10）。
- `build_candidate`：起点与“U-FL”摘要全等。singleton 块、embedding、最终 norm 逐位不变。每个多成员块等于其成员折叠、对齐后的平均，gain 为 1。
  importance 统计改变 1000 倍时候选逐位相同（证明不读取）；缺少 pair 或起点不符时拒绝。
- 保存与重载：文件检查通过；换一个 config 文件被拒绝；重载后每个张量的 sha256 与候选相同；结构字段相同；head 与 embedding 绑定。
- 循环模型族：3 个块执行于 6 个逻辑层（`layer_to_block` [0,1,1,2,2,2]），参数只登记一次（数量等于普通模型），不带与带 cache 的 logits 都有限。
- 记录门槛：只有 COMPLETE、检查通过、relay 已验证并已交接、方法为 `M-align-eq` 的记录才可训练；构建收尾读取 report 与 init 记录。
- 结果绑定：本类型尚无训练时拒绝读取；读取 U-FL 的路径不受影响。

**尚待付费阶段**：
- 真实教师上的统计（79 个打包序列、231,242 个位置）与 20 个对齐。
- bf16 教师层上的真实等价检查。
- 真实 init 的文件、重载与循环加载检查。
- relay 放置与交接。
- 训练会话中本臂自己的引擎检查（HF cache、vLLM 重打分、共享 cache 故障注入）、恢复训练、两种模式评测。

小模型验证不等于真实教师构建成功。本报告没有把任何占位记录或小模型结果写成真实构建。

## 8. 输入、对照、模型与证据的身份与复用

| 对象 | 身份 | 复用方式 |
| --- | --- | --- |
| U-FL 循环 init 记录 | `inits/UFL/init_record.json`，`31129e69…` | 映射、调度、循环配置的来源（导入、核对） |
| U-FL 选择 init 记录 | `depth_margin_selection/inits/depth_uniform_fl/init_record.json`，`fdc3b6b5…` | 起点的文件 sha256（权重 `22dffb40…`，config `58e415c0…`） |
| U-FL init 检查 | `…/depth_uniform_fl/checks.json`，`c7343175…` | 178 个逐张量摘要：构建证明起点等于 U-FL，并检查不变部分 |
| FL 训练设计 | `v3_mse_fl_training_design.json`，`cd823c49…` | 本轮训练设计的来源（逐字段差异） |
| U-FL 训练计划 | `plans/training_plan_depth_loop_ufl_mse.json`，`123b8cf3…` | 计划差异的对照 |
| U-FL 循环配置 / 执行设置 | `recurrent_config_ufl.json` `42e58c16…` / `execution_v3_mse_fl.json` `0e7e6e13…` | 原样使用 / U-FL 条目原样复制 |
| U-FL 训练会话与 final | `v3_mse_fl_train_20261215_153450`（outcome `d7b981ef…`）；`storage/finals_depth_loop_ufl_mse.json`（`5243ae7d…`，final `ae09d277…` 在 relay） | 直接对照的封存评测；不重训、不重评、不从其 final 出发 |
| FL 结果 | `results/v3_mse_fl_result.json`（`5f771344…`） | 对照与参照的已有数字 |
| R、V3-MSE-R | `depth_margin_real-s20260726`、`depth_loop_real_mse-s20260726` 的封存评测 | 已有参照，不重跑 |
| 教师 | Qwen/Qwen3-4B@`1cfa9a72…`（`a8b9dec3…`） | 构建时由 pod 按 sha256 校验后加载 |
| 校准 | `calib.hybrid_d4_base@v2`，会话 config hash `457d5adb…`（cuda） | 与 RI-LM1、DMR1 V1 同一定义 |
| 对齐代码 | 统计代码 `c861b512…`；候选代码 `ebf62192…` | 统计为 DMR1 V1 的代码身份；候选为本轮 |
| DMR1 V1 的 pair 1→2 | `alignments/1-2.json`，`cb1600e1…` | 仅在输入相同时复用 |

受保护且本轮不动的模型：U-FL 初始化与 final、两份 FL 初始化、V3-MSE-R 的 final、R 的初始化与 final。新 init 使用独立前缀与身份，不覆盖任何已有 final 或初始化。

## 9. 分析方案

- **主要比较**：新 merge 模型减 U-FL，思考模式与非思考模式分别报告。V3-MSE-R 与 R 作为已有参照列出（`ufl_merge_result.py`，复用 FL Phase B 的读取器）。
- **570 道静态流体推理核心题**：逐题配对差异，沿用既有的 558 组 percentile 95% bootstrap（`single_operator_budget.analysis._paired`）。
  区间只描述固定 checkpoint 下的题目组抽样不确定性，不包含训练随机性。
- eval-set-1 已用于开发，不能称为新的盲测集。
- 能力轴、任务族、逐题转移及既有其他评测单元沿用原协议，作探索性表述。不做多重比较校正，不设检验、赢家、晋级阈值，不自动开始第二个 seed，不自动更换基线。
- **生成**：同时报告已生成 token、达到上下文上限、重复 / 退化终止和自然终止。达到上限的生成长度是右删失的；自然终止不能直接称为 usable rollout。
- **诊断**：初始 MSE、训练曲线与最终 KD 只用于诊断，不能代替正式推理结果。
- **流程**：完整训练一个 seed 后独立 review。

现有参照（本 seed，570 题核心，正确数 / 准确率）：

| 模型 | 思考模式 | 非思考模式 |
| --- | --- | --- |
| R | 120 / 21.05% | 97 / 17.02% |
| V3-MSE-R | 143 / 25.09% | 146 / 25.61% |
| V3-MSE-U-FL（直接对照） | 146 / 25.61% | 141 / 24.74% |

U-FL 在思考模式下相对 V3-MSE-R：平均已生成 token +11.25%，达到上下文上限 15.26%（V3-MSE-R 6.67%），
重复 / 退化终止 26.14%（32.63%），自然终止 58.60%（60.70%）。

## 10. 报价、存储峰值与资金覆盖

只读读取，2026-12-17 19:49:46 UTC：
- 已提交 $1,393.641，项目上限 $1,415，余量 **$21.359**。
- provider 余额 **$21.358**。
- 无 pod、无 network volume。
- secure L40S 价格 $1.09/h，库存 Low（OC-AU-1、US-TX-3；仅作提示）。报价按 $1.11/h 上限计。

**第一部分：前置构建（`ufl_merge_build`，独立申请）**

| 项 | 值 |
| --- | --- |
| 资源 | 一张 NVIDIA L40S，secure cloud，≤$1.11/h，任意数据中心，100 GB 容器盘，无 network volume |
| 依据 | DMR1 V1 构建实测（同一统计代码，20 个 pair）：统计 211.2 s、指派 3,306.9 s、驱动 66.9 分钟、整段 75.87 分钟、$1.4043 |
| 预计驱动时长 | 68.0 分钟：教师加载与合同 3.0、统计 4.13（**估计**，按 34/29 层放大）、指派 55.11、等价 / 候选 / 保存 / 检查 / relay 5.27、报告 0.5；另加 pod 创建到驱动启动约 9.0 分钟（实测） |
| 预计费用 | **$1.44** |
| 驱动上限 | 101.8 分钟（1.5 × 预计 + 15）；启动器 hard terminate 158.9 分钟，all-in 上界 $2.9992 |
| 申请 | 单次上限 **$3.00**，累计上限 $4.00（容纳一次重试），收尾预留 $1.00；共需 $5.00 |

**第二部分：正式实验（`ufl_merge_train`，独立申请）**

| 项 | 值 |
| --- | --- |
| 资源 | 一张 NVIDIA L40S，≤$1.11/h，150 GB 容器盘，无 network volume。显存依据：同结构、同配方的 V3-MSE-R 在同一执行设置下实测峰值 40.86 GiB allocated、43.50 GiB reserved，U-FL 也无 OOM；只有实测 L40S OOM 才提出其他 GPU |
| 依据 | V3-MSE-R 单臂会话实测（attempt rule 使用）；U-FL 在双卡会话中的实测并列：训练 1,362.3 分钟，思考模式评测 86.4 分钟，非思考模式 11.75 分钟 |
| 预计驱动时长 | 1,443.3 分钟：开始训练前 4.5、训练 1,353.8（含 step-0 监控节点）、final 2.3、思考评测 71.83、非思考评测 10.73、结束 0.1；另加创建到 setup 7.6 分钟 |
| 预计费用 | **$27.34** |
| 上限下的条件 | 驱动 1,869.9 分钟，hard terminate 2,015.4 分钟，all-in $37.998；unit deadline 28.26 h，训练余量 23.9% |
| 保存点与 final | 沿用已修复的两副本轮转（新保存点验证并交接后才删除旧的）、final 与一个保存点并存、对象按公式 + 1 MiB 计价 |
| 申请 | 单次与累计上限 **$38.00**，收尾预留 $1.00；共需 $39.00 |

**资金覆盖**：
- 构建需 $5.00，**可由当前余量覆盖**。
- 构建加训练需 $44.00：项目上限余量缺 **$22.641**，provider 余额缺 **$22.6415**。
- 若先做构建并按预期花 $1.44，余量 $19.919，训练所需 $39.00 仍缺 **$19.081**。
- 本轮不扩大预算、不充值。训练能否发行取决于维护者的上限与充值决定。
- 两项开销分别计价：初始化构建与对齐的费用独立计入，不能因恢复训练预算与 U-FL 相同就说总成本相同。

**存储峰值**：

| 位置 | 现状 | 本轮峰值 | 结论 |
| --- | --- | --- | --- |
| relay（HF） | 余量 47.297 GiB（已用 40.219 GiB） | 构建加 4,074,832,940 B（init 4.0 GB + 统计上界 64 MiB）；训练需 40.0 GiB（两副本保存点轮转峰值 41.87 GB + 1 GiB 余量；final 与一个保存点并存） | 构建后 43.502 GiB，训练后余 **3.506 GiB**；不需要新存储 |
| 开发机 | 可用 30.48 GiB（与另一项目共享） | 只存证据：构建 ≤0.5 GiB、训练 ≤1.5 GiB | 足够 |
| 构建容器盘 | — | 教师 8.0 GB、U-FL 子模型与 merged init 各 4.0 GB、统计 < 64 MiB、环境 | 100 GB 足够 |
| 训练容器盘 | — | 教师、init、一个本地保存点加正在写的下一个（各 20.9 GB）、fp32 final（8.0 GB）与评测包、环境 | 150 GB（与 V3-MSE-R、U-FL 相同） |

结束后 relay 新增永久占用：merged init 3.73 GiB 与 fp32 final 7.47 GiB；训练保存点按协议轮转删除。受保护模型全部保留，不提出任何退役。

## 11. 命令（训练与评测只准备，不执行）

`$0`，开发机（已运行过的核对）：

```bash
export PYTHONPATH=src:scripts:scripts/stages/stage-1
.venv/bin/python scripts/stages/stage-1/depth_recurrence/ufl_merge.py check
PYTHONPATH=$PYTHONPATH:scripts/stages/stage-0/calibration_volume .venv/bin/python \
    scripts/stages/stage-1/depth_recurrence/ufl_merge_build.py --check-only --out <s>/out --work <s>/w --status <s>/st --device cuda
.venv/bin/python scripts/stages/stage-1/depth_recurrence/ufl_merge.py quote --live --write
.venv/bin/python scripts/stages/stage-1/depth_recurrence/launch.py budget --kind ufl_merge_build
pytest -q tests/initialization/test_layer_merge.py scripts/stages/stage-1/depth_recurrence/tests/test_ufl_merge.py
```

构建（需维护者授予 `ufl_merge_build`）：

```bash
.venv/bin/python scripts/stages/stage-1/depth_recurrence/launch.py grant --kind ufl_merge_build ...   # 维护者的授权
.venv/bin/python scripts/stages/stage-1/depth_recurrence/launch.py issue --kind ufl_merge_build
.venv/bin/python scripts/stages/stage-1/depth_recurrence/launch.py launch --kind ufl_merge_build --run-id ufl_merge_build_<UTC> --scr ~/aad-artifacts/stage1_depth_recurrence/<run>
# pod 上由启动器执行：
#   ufl_merge_build.py --run-id <run> --out <evidence> --work /workspace/dmr1_depth_recurrence_work --status <file> --device cuda --session-deadline-utc <t>
```

构建之后（$0，开发机）：

```bash
.venv/bin/python scripts/stages/stage-1/depth_recurrence/ufl_merge.py adopt --out ~/aad-artifacts/stage1_depth_recurrence/<build run>/store/out
.venv/bin/python scripts/stages/stage-1/depth_recurrence/ufl_merge.py design --write          # init 状态与哈希写入设计
.venv/bin/python scripts/stages/stage-1/depth_recurrence/ufl_merge.py init-record --write
.venv/bin/python scripts/stages/stage-1/depth_recurrence/ufl_merge.py plan --write             # 无声明外差异才写
.venv/bin/python scripts/stages/stage-1/depth_recurrence/ufl_merge.py quote --live --write && ... proposals --write
.venv/bin/python scripts/stages/stage-1/depth_recurrence/launch.py budget --kind ufl_merge_train
```

正式训练与评测（需维护者授予 `ufl_merge_train`；**本轮不执行**）：

```bash
.venv/bin/python scripts/stages/stage-1/depth_recurrence/launch.py issue --kind ufl_merge_train
.venv/bin/python scripts/stages/stage-1/depth_recurrence/launch.py launch --kind ufl_merge_train --run-id ufl_merge_train_<UTC> --scr ~/aad-artifacts/stage1_depth_recurrence/<run>
# pod 上：depth_merge/train_driver.py --plan logs/stages/stage-1/depth_recurrence/plans/training_plan_depth_loop_ufl_merge_mse.json ...
#   引擎检查 -> 9,701 步恢复训练（保存点轮转）-> final 持久化 -> eval-set-1 思考与非思考两种模式
.venv/bin/python scripts/stages/stage-1/depth_recurrence/ufl_merge_result.py --write                   # 收尾后，$0
```

## 12. 待审核事项

1. **候选定义**：`M-align-eq` 的公式、参数处理表与数值路径（第 3 节）是否接受。
2. **统计复用规则**：复用 RI-LM1 / DMR1 V1 的校准定义与统计代码（身份逐项相同）；只在输入哈希相同时复用 DMR1 V1 的 pair 1→2，其余 19 个 pair 新算（第 5 节）。
3. **构建授权**：`ufl_merge_build`，单次 $3.00、累计 $4.00、预留 $1.00，一张 L40S、100 GB 容器盘，在当前余量内。
4. **训练授权与资金**：`ufl_merge_train`，单次与累计 $38.00、预留 $1.00。
   当前余量与余额都不够：两项一起缺 $22.641；构建按预期花费后，训练仍缺 $19.081。需要维护者决定上限与充值，本轮不自行扩大。
5. **顺序**：先构建，采纳后提交真实计划（必须与本报告的预计差异相同），再审核或发行训练。不自动开始第二个 seed，不合并 main。
