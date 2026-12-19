# U-FL-Merge（V3-MSE-U-FL-Merge）：训练前准备与审核方案

**状态（2026-12-19 UTC）：COMPLETE。** `ufl_merge_train_20261218_114503` 一次 attempt 完成全部计划内容：引擎检查 PASS，9,701 步训练，final 落盘，两种模式评测。收尾 COMPLETE，pod 已删除且 provider 确认不存在，账户上没有 pod 和 volume。结果为单 seed、探索性；R 仍是 Stage 1 深度基线。

**正式结果**（`results/ufl_merge_result.json`，冻结分析方案；eval-set-1 的 570 题静态流体核心，按 558 个独立组做配对 bootstrap，95% 区间）：

| 模式 | U-FL-Merge | U-FL | V3-MSE-R | R | Merge − U-FL | Merge − R |
| --- | --- | --- | --- | --- | --- | --- |
| 思考 | 72/570（12.63%） | 146（25.61%） | 143（25.09%） | 120（21.05%） | −12.98 pp [−16.52, −9.47] | −8.42 pp [−11.46, −5.46] |
| 非思考 | 72/570（12.63%） | 141（24.74%） | 146（25.61%） | 97（17.02%） | −12.11 pp [−15.87, −8.33] | −4.39 pp [−7.21, −1.58] |

- **逐题变化**（相对 U-FL）：思考模式 U-FL 对而 Merge 错 95 题，反向 21 题；非思考模式 94 题对 25 题。
- **流体分轴**（思考，形式核心 714 题）：Merge 依次为任务内演绎 57、归纳规则发现 4、组合泛化 10、抽象类比 1、交互适应 0；U-FL 为 65 / 26 / 53 / 2 / 5。差距集中在归纳规则发现和组合泛化。
- **支持类单元**（思考 / 非思考；括号内为 U-FL）：
  - GSM8K 0.12 / 0.09（0.34 / 0.17）；
  - 多跳阅读 0.42 / 0.53（0.61 / 0.71）；
  - 基于给定证据的阅读 0.42 / 0.63（0.69 / 0.74）；
  - 证据条件下的拒答配对 0.05 / 0.07（0.15 / 0.12）；
  - 训练内样本回归 71 / 77（92 / 82）。
- **生成行为**（570 题静态核心）：
  - 思考模式：自然终止 407、重复 / 退化终止 152、达到上下文上限 11；U-FL 为 334 / 149 / 87。
  - 非思考模式：503 / 67 / 0；U-FL 为 513 / 57 / 0。
  - 思考模式流体 720 题共生成 3,042,692 token，U-FL 为 3,826,243。Merge 回答更早结束，但正确率更低。
- **训练期验证**：每个节点的 CE、KD 和 hidden MSE 都高于 U-FL。第 9,696 步分别为 0.635 / 0.496 / 0.174，U-FL 为 0.499 / 0.359 / 0.148。
- **结论**（单 seed、探索性）：在固定的 U-FL 结构和 V3-MSE-R 恢复配方下，对齐等权合并的初始化，在相同恢复预算内两种模式都低于复制段首教师层的 U-FL，也低于 R。

**费用**：
- 训练会话 $26.7984：1,447.86 分钟，$1.09/h，另加 150 GB 盘；授权 $38.00。
- 两次构建 $1.2174。本轮合计 **$28.0158**。

**模型与证据位置**：
- **final**：`model.safetensors` `0a14ff10…`。按归档计划下载并逐文件核验，保存在开发机 `~/aad-artifacts/stage1_depth_recurrence/depth_loop_ufl_merge_mse-s20260726/final/0a14ff10075cfd91`。relay 冗余副本先写 tombstone，再删除；复查确认 relay 上已无路径，本地哈希一致。
- **merged init**：`0cb46f99…`，保存在开发机；relay 副本同样已删除。
- **统计文件**：4.2 MB，仍在 relay。
- **证据**：`logs/stages/stage-1/depth_recurrence/runs/ufl_merge_train_20261218_114503/`，包括 evidence、closeout、runtime，共 27 个证据文件。完整的生成记录在开发机 `~/aad-artifacts/stage1_depth_recurrence/ufl_merge_train_20261218_114503/store`。

**此前状态（2026-12-18 UTC，训练中）**：维护者审核 `0094f9d7` 后授权了 `ufl_merge_train`（计划 `c3fc2974…` 冻结；单次及累计
$38.00，另有 $1.00 收尾预留）。会话 `ufl_merge_train_20261218_114503` 于 11:46:52Z 建立 pod，引擎检查 PASS，11:56:21Z 起训。
按冻结计划进行 9,701 步、原定验证、两种模式评测和收尾；学习率、损失、监控和评测协议不变，不增加早停门槛、验证频次或付费诊断。

中途实测（验证集 64 个打包序列；只作诊断，不是正式结果）：

| 步 | Merge 验证 CE / KD / hidden MSE | U-FL 验证 CE / KD / hidden MSE | Merge − U-FL |
| --- | --- | --- | --- |
| 0 | 13.234 / 13.079 / 1.583 | 9.559 / 9.394 / 267.5 | — |
| 1,212 | 1.067 / 0.927 / 0.296 | 0.775 / 0.629 / 0.252 | +0.292 / +0.298 / +0.044 |
| 2,424 | 0.889 / 0.745 / 0.255 | 0.670 / 0.526 / 0.220 | +0.219 / +0.219 / +0.035 |
| 3,636 | 0.808 / 0.667 / 0.229 | 0.619 / 0.475 / 0.198 | +0.189 / +0.192 / +0.031 |
| 4,848 | 0.741 / 0.600 / 0.212 | 0.579 / 0.439 / 0.180 | +0.162 / +0.162 / +0.031 |
| 6,060 | 0.682 / 0.544 / 0.196 | 0.536 / 0.394 / 0.168 | +0.146 / +0.149 / +0.029 |
| 7,272 | 0.666 / 0.528 / 0.185 | 0.526 / 0.386 / 0.157 | +0.140 / +0.142 / +0.028 |

（2026-12-19 07:45Z 时训练到第 8,470 步。）

- 第 1,212 至 7,272 步的六个验证节点上，Merge 的 CE、KD、hidden MSE 都高于 U-FL。
- CE 与 KD 的差距在每个节点都比上一个节点小。hidden MSE 的差距在第 4,848 步与第 3,636 步持平（都是 +0.031），在其余节点都比上一个节点小。
- 初始 hidden MSE 的大幅下降（1.58 对 267.5），在这些节点上尚未转化为恢复优势。
- 训练中的验证点不能可靠判断最终结果。正式比较以训练结束后 eval-set-1 两种模式的配对结果为准。

**状态（2026-12-18 UTC）：BUILT。真实 merged init 已构建、采纳并归档到开发机，实际训练计划已生成，等待训练审核。**
维护者 2026-12-18 审核 `63b86106` 通过：接受 final 删除门槛和开发机优先归档方案；$50 充值已到账；项目累计上限由 $1,415 提高到
$1,465；授权 `ufl_merge_build`（单次 $3.00、累计 $4.00、预留 $1.00）。构建分两次 attempt 完成，共 **$1.2174**（第 7、10 节）。
训练（`ufl_merge_train`）没有授权，也没有发行：它等待本次构建结果与实际计划的审核。单 seed 20260726，不启动第二个 seed。

此前的审核：`M-align-eq` 的科学定义与固定 U-FL 对照（对 `f9e0acff`）；构建接续修复、开发机清理依据与容量预算计算（对
`ae00119e`）；final 删除门槛（对 `63b86106`）。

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
- **真实构建**（2026-12-18，第 7 节）：两次 attempt，共 $1.2174。
  - 第一次完成了统计（79 个打包序列、231,242 个位置，与设计一致）和全部 20 个对齐，随后统计文件的 relay 核验因 pod 上缺少
    `--work` 目录而失败（$0.9927）。修复后，第二次接管第一次的证据，不重算统计和 pair，完成候选构建、检查、relay 放置与交接
    （$0.2247）。
  - 全部检查通过：等价检查最差 2.48e-6（容差 1e-4）；178 个张量中，merged 块以外的 24 个与 U-FL 相同；重载与循环加载正常。
  - init `model.safetensors` 的 sha256 为 `0cb46f99…`。身份与构建前推导的一致：统计 `49934c47…`、checkpoint `b8e2f15f…`。
- **实际训练计划**（维护者 2026-12-18 审核 `0094f9d7` 后冻结，sha256 `c3fc2974…`）：与 U-FL 计划差 60 个叶子，都在声明字段内。
  - 与 `63b86106` 封存的预计计划严格比较，共 32 个叶子不同（`results/ufl_merge_plan_vs_projection.json`，`ufl_merge.py projection-diff`）：
    4 个占位符被填上；5 个由构建派生（训练设计 sha256、两个执行摘要、两个 init 记录 sha256）；23 个真实 relay 上传与交接字段，
    预计计划中没有这些叶子（其中 4 个的值为 null）。没有构建以外的差异。
  - 比较规则：预计计划只用 `63b86106` 的封存记录重建，即 U-FL 计划加上记录中的各行；两边按 `plan_diff` 的方式展开，顶层
    `projected` 标记不参与；某一边缺少的叶子记为 `<absent>`，不当作 null，null 本身是一个值。
  - 上一版报告写的“28 个叶子”用的是构建后树里现算的预计计划，并把缺少的叶子当作 null 处理，因此少数了 4 个 null 字段，也漏掉了
    训练设计的 sha256。
- **资金**（2026-12-18 11:18 UTC 只读）：$50 已到账，上限 $1,465。已提交 $1,394.8584，上限余量 **$70.1416**，余额 $70.1489；
  无 pod、无 volume。训练申请（$38.00 + 预留 $1.00 = $39.00）在余量内，启动器训练预算检查可资助（第 10 节）。
- **构建接续（修订）**：原 `--resume` 调用的 `depth_margin_selection.driver.restore` 只认 `journals/*.json`、`inits/*.json`，
  对本实验的目录和归档都恢复 0 个文件。现改用保持相对路径的既有接管实现，加清单核验，上一 attempt 的报告不再带入（第 6 节）。
- **开发机（修订）**：在既有规则覆盖的范围内清理，实测释放 3,222,810,624 B，清理后空闲 33.50 GiB（09:12 UTC 读数 32.88 GiB，
  共享盘）。新 init 与 final 改为在开发机长期归档，relay 副本在核验落盘、且其消费者完成后按方案移除：final 必须有收尾记录证明
  这份 final 已完成两种模式评测（第 10 节）。
- **存储**：init 已在 relay（训练输入）并已归档到开发机，经逐文件哈希和结构核验。
  - relay：已用 44.093 GiB，余量 43.422 GiB；训练保存点轮转峰值时余 **3.426 GiB**（峰值余量，不是永久占用）；收尾归档后
    本轮的永久占用约 0.188 GiB。
  - 开发机：现空闲 28.32 GiB；之后还要放 8.97 GiB（训练证据和 final），峰值时约剩 19.35 GiB。
  - 不需要新存储。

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
| 注册的 merge 设计 | `configs/stages/stage-1/depth_recurrence/ufl_merge_design.json`（sha256 `31b32cbc…`；2026-12-18 两次修订只改存储声明与状态，产物身份不变） |
| 训练设计（生成） | `configs/stages/stage-1/depth_recurrence/ufl_merge_training_design.json`（`afbe974b…`，init 已填入），由 FL 设计派生 |
| 执行设置（生成） | `configs/stages/stage-1/depth_recurrence/execution_ufl_merge.json`（`cf785956…`），U-FL 条目原样 |
| 核心函数 | `src/aadistill/initialization/planning/layer_merge.py :: merge_aligned_uniform` |
| 实例与驱动 | `scripts/stages/stage-1/depth_recurrence/ufl_merge.py`、`ufl_merge_build.py`、`ufl_merge_result.py` |
| 启动器接入 | `depth_recurrence/launch.py`（两种会话类型）、`depth_merge/common.py`（实验臂）、`depth_merge/plan.py`（执行文件）、`depth_recurrence/schedule.py`（base `UFLM`，调度即 U-FL 的） |
| 构建会话 | `runs/ufl_merge_build_20261218_094817`（attempt 1，INCOMPLETE，$0.9927，诊断在 `closeout/diagnosis.md`）；`runs/ufl_merge_build_20261218_105258`（attempt 2，COMPLETE，$0.2247）；授权 `budget/approvals/dmr1_ufl_merge_build_grant.json` |
| 采纳的 init 记录 | `logs/stages/stage-1/depth_recurrence/inits/UFLM/merge_record.json`（`2da6aaea…`）、`init_record.json`（`c94a4c5e…`） |
| 实际训练计划 | `logs/stages/stage-1/depth_recurrence/plans/training_plan_depth_loop_ufl_merge_mse.json`（`c3fc2974…`） |
| 差异记录 | `logs/stages/stage-1/depth_recurrence/results/ufl_merge_design_diff.json`、`ufl_merge_plan_diff.json`（实际计划） |
| 报价与提案 | `results/ufl_merge_quote.json`；`plans/proposal_ufl_merge_build.json`（`d7f90d5d…`）、`plans/proposal_ufl_merge_train.json`（`b91c23a0…`） |
| init 的开发机归档 | `~/aad-artifacts/stage1_depth_recurrence/depth_loop_ufl_merge_mse/init/e7c526fd510dd825/`；保留登记 `storage/init_depth_loop_ufl_merge_mse.json`；迁移记录 `storage/relocation_ufl_merge.json` |
| 存放方案与归档工具 | `ufl_merge_design.json :: storage.archive`；`scripts/maintenance/consolidation/relocate_dms_option_a.py --ufl-merge` |
| 开发机清理记录 | `logs/maintenance/storage/devbox_cleanup_20261218.json`（逐文件清单在 `~/aad-artifacts/maintenance/devbox_cleanup_20261218_scratch_files.json`，`205d3616…`） |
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
  - 不用 activation importance、head/group 能量或块权重决定任何合并权重：`merge_aligned_uniform` 只接受三个置换，带其他键的对齐被拒绝。
    统计文件仍按 RI-LM1 的格式保存 importance 等统计，供追溯（构建记录的 `not_read_by_the_merge` 列出这些键）；新候选只读取置换。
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
5. **接管**（2026-12-18 修订）：
   - 输入：启动器的接续归档（`stage_resume` 写的 tar.gz，以上一 attempt 的 `store/out` 为根，内含 `resume_manifest.json`），
     或该目录本身，或包含它的会话目录。
   - 恢复：`ufl_merge_build.take_over` 调用既有的 `teacher_parent_initialization.train_driver.take_over`，按**相同相对路径**
     恢复 `ufl_merge/init_record.json`、`ufl_merge/records/build.json`、`ufl_merge/records/alignments/*.json`、
     `ufl_merge/records/merge_statistics.safetensors`；不覆盖已有文件，不带入 live 流。
   - 清单核验：归档的类型必须是 `ufl_merge_build`、实验臂为本臂、不绑定训练计划；清单列出的每个文件必须恢复并重新哈希一致
     （复用 `depth_merge.train_driver.resume_manifest_problems`）。不符即停止，不进入构建。
   - 本 attempt 的报告：上一 attempt 的 `report.json`、`failure.json`、`restored.json` 不带入；驱动启动时先删除这些文件；
     失败时写本 attempt 的 `FAILED` 报告。收尾读取的 `report.json` 因此只能是本 attempt 的结论。
   - 复用由身份决定：已在本身份下 COMPLETE 的 init 记录直接结束，不加载教师；ON_RELAY 只重试交接；BUILT 时本地文件在则上传，
     relay 上已有按前缀与内容哈希核对合法的副本则直接交接，两者都没有才重建。
   - 统计：同身份且完整的统计复用（本地，或从 relay 取回）；统计未完成时重新收集，再复用已持久化且输入相同的 pair。
   - 其他身份的记录另存一旁，从不复用。
   - 修复前后（同一份最小复现：一个以 `store/out` 为根的本实验证据，含上述 4 个文件和一个旧的 COMPLETE 报告）：

     | 输入 | 修复前（`depth_margin_selection.driver.restore`） | 修复后（`ufl_merge_build.take_over`） |
     | --- | --- | --- |
     | 目录 | 恢复 0 个文件 | 恢复 4 个文件，旧报告留在原处 |
     | tar.gz（启动器的归档） | 恢复 0 个文件 | 恢复 4 个文件加清单，清单核验无问题，旧报告留在原处 |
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
- 构建接续（2026-12-18 新增，经本实验的 `main` / `run` 入口，CPU、小型证据与替身）：
  - 目录、会话目录和启动器归档三种输入都恢复同一组相对路径的文件，字节一致；旧报告与 live 流不带入；清单中文件被改、
    或归档属于别的类型时拒绝。
  - 真实的 `statistics_step` 在小教师上：上一 attempt 完成 3 个 pair 中的 2 个、统计文件未保存；接管后重新收集统计，
    2 个 pair 以“同输入”复用，第 3 个新算，置换与不中断时相同。
  - 同身份且完整的统计直接复用，不重新收集、不重新上传。
  - BUILT 且 relay 上有合法副本：不加载教师、不重建、不重新上传，只交接；ON_RELAY：只交接；COMPLETE：什么都不做。三者都写本 attempt 的 COMPLETE 报告，收尾检查通过。
  - 接管后失败：本 attempt 写 `FAILED` 报告，收尾检查判为未完成，上一 attempt 的 COMPLETE 不会留下。
  - 变异检查：恢复旧调用时，3 个接管测试和失败测试都失败；去掉“报告不带入”时，目录测试和失败测试失败。
  - 本驱动接管后的真实输出交给启动器真实的 teardown 门槛（`gate_harness`）：COMPLETE 通过且收尾检查无问题；失败的 attempt 不通过。
  - 存放方案：归档对象只从封存记录派生（构建前拒绝）；训练单元完成收尾前，迁移工具拒绝移除 init 的 relay 副本；`storage_terms` 各阶段算术。
- final 的 relay 副本删除门槛（2026-12-18 第三次修订新增，经迁移工具真实的 `--fetch` 与 `--retire` 入口；relay、provider 与
  结构核验用替身，不删除真实模型、不做模型前向）。收尾记录取自同一写入方（`depth_merge.session.completion`）对 V3-MSE-R 写出的
  真实记录，只换成本实验的臂、单元和 sha256：
  - 评测完成前，`--fetch` 已能完成本地备份并登记 `kept_on: dev_box`。
  - final 合法、本地副本核验通过、账户上没有 pod，但收尾记录缺失，或一种、两种模式评测中断：拒绝删除，不写墓碑，不调用 relay
    remove，保留登记不变（4 种情形）。
  - 存在 COMPLETE 收尾记录，但它绑定另一份 final、另一单元、另一份训练计划或另一臂：同样拒绝（4 种情形）。
  - 产出 final 的 attempt 评测未完成，之后合法的接续 attempt 对同一 final 完成两种模式评测并成功收尾：门槛通过；随后工具原有的
    检查（本地核验、再哈希、无 pod）也通过，先写墓碑再调用一次 relay remove，保留登记记为已移除。
  - 变异检查：去掉 final 门槛（即修复前的行为）时 9 项新测试中 8 项失败；单独去掉训练计划绑定、final sha256 绑定、类型与臂检查时，
    各有对应测试失败；去掉评测完成检查时 8 项失败。
- 定向测试（2026-12-18 第三次修订）：`test_ufl_merge.py` 33 项（本次新增 9 项）与 relay 存储工具测试共 44 项通过；受影响的文档、
  预算记录与状态测试另行通过（数字见本轮决定记录）。`src/aadistill` 未改，未重跑核心全量。

**真实构建结果（2026-12-18，一张 L40S，$1.09/h）**：

| attempt | 会话 | 结果 | 费用 |
| --- | --- | --- | --- |
| 1 | `ufl_merge_build_20261218_094817`（pod `hrsnfh8e2fjuu4`，OC-AU-1，53.96 分钟） | 合同核对、教师加载；统计 222.1 s（79 个打包序列、231,242 个位置，与设计一致）；19 个 pair 计算用 2,512.3 s，1->2 按登记复用 DMR1 V1 的持久化 pair（输入相同）；统计文件 `48cdb4f1…`（4,228,392 B）已拉回。随后统计文件的 relay 核验失败：relay 的核验下载要在 `--work` 下建临时目录，而驱动从未创建 `--work`。driver 写了本 attempt 的 FAILED 报告，所有文件已拉回，pod 已删除 | $0.9927 |
| 2 | `ufl_merge_build_20261218_105258`（pod `7es0amoi20bcw4`，US-MO-1，12.21 分钟） | 通过启动器的接续归档接管 attempt 1（22 个文件，清单无问题，attempt 1 的报告与 failure 不带入）；统计以同一身份复用，没有重算任何 pair；relay 上已有 attempt 1 上传的统计文件，本次只核验；等价检查、候选构建、保存、检查、init 上传与下载核验、交接全部完成 | $0.2247 |

- **修复**（P12.1）：`ufl_merge_build.main` 先创建 `--work`。回归测试经 `main` 从 attempt 1 的状态接管，用与真实 relay 一样
  使用 `scratch` 的替身；去掉修复后，测试复现 pod 上的 `FileNotFoundError`。
- **检查**（`inits/UFLM/merge_record.json :: checks`）：
  - 等价：34 个块（每层的 gain 折叠与置换），最差 2.48e-6，容差 1e-4，无非有限值。
  - 状态与文件：178 个张量；merged 块以外的 24 个与 U-FL 初始化逐位相同；14 个 merged 块每块 11 个张量都与 U-FL 不同；
    config 是 U-FL 的文件（`58e415c0…`）。
  - 重载：Qwen3ForCausalLM，无缺失或多余键，lm_head 与 embedding 绑定，logits 有限，2,003,851,776 参数，16 层。
  - 循环加载：RecurrentDepthForCausalLM，16 个参数块、36 个逻辑层，`layer_to_block` 与 U-FL 相同，有无 cache 的 logits 均有限。
    逐 token 解码与无 cache 前向的一致性留给训练会话的引擎检查。
  - relay：init 两个文件上传 22.1 s，下载核验 14.6 s，交接与列表核验通过。
- **init**：`model.safetensors` `0cb46f99a7aeecfe…`（4,007,722,928 B）、`config.json` `58e415c0…`；artifact digest
  `e7c526fd…`，执行摘要 `2b30bb0e…`；relay 前缀 `durable/stage1_depth_recurrence/depth_loop_ufl_merge_mse/init/e7c526fd510dd825`。
  产物身份与构建前推导的一致：统计 `49934c47…`、checkpoint `b8e2f15f…`。
- **采纳时发现的问题**（$0）：开发机上 `ufl_merge.py adopt` 以脚本方式运行，候选代码身份按 `__main__.<名字>` 计算，因而拒绝了
  自己的构建（pod 上的驱动按包模块计算，身份正确）。现在脚本改为运行包模块的 `main`，并有回归测试与变异检查。采纳后的记录
  在 `inits/UFLM/`。
- **未记录的诊断项**：GPU 显存峰值的诊断调用少传了 `device` 参数，`build.json` 记下了这个错误，而不是数值。已修正，下次构建生效；
  不影响任何产物或检查。
- 经验记录：`logs/experiences/stage-1/pods/run-the-entry-point-as-the-session-runs-it.md`。

**尚待训练会话**：本臂自己的引擎检查（HF cache、vLLM 重打分、共享 cache 故障注入）、恢复训练、两种模式评测。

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

受保护的模型：U-FL 初始化与 final、两份 FL 初始化、V3-MSE-R 的 final、R 的初始化与 final。“受保护”指模型本身、身份与证据必须保留，
不表示物理位置永久不能迁移（AGENTS.md 2.5：经核验的迁移可以改变位置）。本轮不迁移其中任何一个：训练在 relay 上放得下，
开发机空间留给本轮自己的权重。新 init 使用独立前缀与身份，不覆盖任何已有 final 或初始化。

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

只读读取：
- 充值核实（2026-12-18 09:47 UTC，`results/ledger_2026-12-18T0947Z.json`）：余额 $21.3585 → $71.3585，$50.00 到账；已提交
  $1,393.641 不变。
- 构建后（2026-12-18 11:18:42 UTC，`results/ufl_merge_quote.json`）：
  - 已提交 $1,394.8584（含构建两次 attempt），项目上限 **$1,465**（维护者 2026-12-18 决定，记在构建授权中），余量
    **$70.1416**；provider 余额 **$70.1489**。
  - 无 pod、无 network volume。
- 报价按 $1.11/h 上限计；两次构建实际为 $1.09/h。

**第一部分：前置构建（`ufl_merge_build`，独立申请）**

| 项 | 值 |
| --- | --- |
| 资源 | 一张 NVIDIA L40S，secure cloud，≤$1.11/h，任意数据中心，100 GB 容器盘，无 network volume |
| 依据 | DMR1 V1 构建实测（同一统计代码，20 个 pair）：统计 211.2 s、指派 3,306.9 s、驱动 66.9 分钟、整段 75.87 分钟、$1.4043 |
| 预计驱动时长 | 68.0 分钟：教师加载与合同 3.0、统计 4.13（**估计**，按 34/29 层放大）、指派 55.11、等价 / 候选 / 保存 / 检查 / relay 5.27、报告 0.5；另加 pod 创建到驱动启动约 9.0 分钟（实测） |
| 预计费用 | **$1.44** |
| 驱动上限 | 规则目标 117.0 分钟（1.5 × 预计 68.0 + 15）；受单次 $3.00 费用上限约束，取 **101.8 分钟**（再多 0.1 分钟 all-in 即为 $3.0011）。启动器 hard terminate 158.9 分钟，all-in 上界 $2.9992 |
| 申请 | 单次上限 **$3.00**，累计上限 $4.00（容纳一次重试），收尾预留 $1.00；共需 $5.00 |
| 实际 | 已授权并完成：两次 attempt 共 **$1.2174**（$0.9927 + $0.2247），66.17 分钟 pod 时间；累计上限剩 $2.7826，不再使用 |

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

**资金覆盖**（构建后）：
- 训练需 $39.00（$38.00 + 预留 $1.00）：上限余量 $70.1416、余额 $70.1489，**都够**。启动器 `budget --kind ufl_merge_train`
  判为可资助，没有问题。训练仍没有授权，也没有发行。
- 充值前的报价（构建加训练缺 $22.641）已过时，被这里的读数取代。
- 两项开销分别计价：初始化构建与对齐的费用独立计入，不能因恢复训练预算与 U-FL 相同就说总成本相同。

**开发机盘点与清理**（记录 `logs/maintenance/storage/devbox_cleanup_20261218.json`；前后读数在
`logs/maintenance/storage/storage_measurements.json`）：

- 范围：本项目的存储（`~/aad-artifacts`、仓库 `artifacts/`、`~/aad-scratch`）、缓存和本项目的会话 scratch。共享盘上另一项目的目录
  （`alphaavatar-*`、`~/.cache/alphaavatar`、`~/.local/share/alphaavatar`、`/tmp/claude-1000/-home-ecs-user-AlphaAvatar`）不动。
- 先核对既有迁移与退役记录：R 的两个 final、R 的 init、V3-MSE-R 的 final 是 2026-12-05 / 2026-12-14 迁到开发机的**唯一副本**，
  保留；198 个墓碑对应的本地路径已无残留文件；开发机上没有 optimizer 状态（保存点只在 relay，final 后由训练链路退役）。
- 实际清理（逐项依据见记录）：

  | 组 | 对象 | 依据 | 该组删除路径的分配字节（逐路径计，各组不可相加） |
  | --- | --- | --- | --- |
  | 本项目会话 scratch | 26 项：本会话的仓库克隆、bundle、测试输出；两个已结束会话的 scratch | 自己的临时文件，无记录或读取方，可由远端重建 | 2,214,387,712 B |
  | 会话 git bundle | 41 个：TPI1 4 个、SOB1 phase 1 1 个、`aad-scratch` 36 个 | 2026-11-26 维护者规则（2026-12-06 已用于开发机）：提交都在已推送 ref 上，会话已结束；relay 副本 2026-11-26 已写墓碑。Research A 封存证据包里的 bundle 不动 | 518,434,816 B |
  | scratch 重复副本 | `aad-scratch` 中 5,445 个文件 | 删除时重新计算 sha256，与 `logs/`、`artifacts/`、`aad-artifacts/` 中保留的副本相同（2026-08-31 scratch 收尾的方法） | 247,947,264 B |
  | 中断的下载 | Nemotron-Agentic-v1 `interactive_agent.jsonl` 的 `.incomplete` 与锁文件 | 不在 tool_sources 清单中；来源审核读的是 `review/` 下的 HTTP range 头部样本（保留）；可在固定 revision 重新下载 | 268,304,384 B |

- **实测释放 3,222,810,624 B（3.00 GiB）**：按最后一个链接被删除的 inode 的分配块计；同期文件系统空闲增加 3,272,794,112 B
  （共享盘，另一项目的写入也会改变它）。清理后空闲 **35,966,185,472 B（33.50 GiB）**。
- 表中四组数值不能相加作为净释放：四组之和 3,249,074,176 B，比净释放多 26,263,552 B。原因是一个 inode 若还有其他链接
  （保留的文件，或另一组里的路径），删除该路径不释放任何块，但仍计入该组。净释放只看上一条（记录的 `groups_note`）。
- 没有依据而保留：`aad-scratch` 中约 0.9 GiB 的唯一原始生成流与校准记录（别处没有副本）、Research A 证据包、两份 TPI1 产物
  （2026-12-06 保留决定）、HF 缓存（离线读取；其中 0.84 GiB 与 corpus_v2 是同一 inode）。
- 主要占用（清理后）：R 的三个模型 18.66 GiB、V3-MSE-R final 7.47 GiB、Stage-2 teacher_modes 数据 8.06 GiB、TPI1 3.20 GiB、
  Research A 证据 2.83 GiB、Stage-0 激活统计 1.81 GiB、D1 参考初始化与证据 1.32 GiB、canonical 0.6B init 1.12 GiB。

**存放方案**（`ufl_merge_design.json :: storage.archive`；工具 `relocate_dms_option_a.py --ufl-merge`，即 2026-12-14 三个迁移所用流程）：

| 对象 | 本地归档路径（`~/aad-artifacts/stage1_depth_recurrence/…`） | 封存清单与保留登记 | 结构核验 | relay 副本何时移除 |
| --- | --- | --- | --- | --- |
| merged init（bf16，4,007,724,076 B） | `depth_loop_ufl_merge_mse/init/<摘要前 16 位>/init/` | `inits/UFLM/merge_record.json :: relay.init`；`storage/init_depth_loop_ufl_merge_mse.json` | Qwen3ForCausalLM，2,003,851,776 参数，BF16，16 层 | 训练单元 COMPLETE 且会话收尾后（工具检查训练收尾记录；之前它是训练与重试的输入） |
| 训练 final（fp32，约 8.02 GB） | `depth_loop_ufl_merge_mse-s20260726/final/<sha 前 16 位>/` | `runs/<run>/evidence/<unit>/final.json`；`storage/finals_depth_loop_ufl_merge_mse.json` | 循环模型族，2,003,851,776 参数，F32，36 个逻辑层 | 本地备份可提前完成；relay 副本须等到有收尾记录证明这份 final 已完成两种模式评测（下文），再经工具原有检查后移除 |
| 对齐统计（≤ 64 MiB） | 随构建证据拉回（`store/out/ufl_merge/records/`） | 构建记录的 sha256 | — | 保留在 relay（构建接管的输入，体积小） |

- 每个对象：从已验证的 relay 记录下载到归档目录（`relay.get` 把缓存 blob 移动过去，磁盘上同时只有一份）→ 每个文件按封存清单
  重新哈希 → 读回 safetensors 头与一个张量 → 用对象自己的 config 在 meta 设备上建模型核对张量名、形状、参数数、dtype、深度 →
  改写保留登记（`kept_on: dev_box`）。之后才允许移除 relay 副本：账户上没有 pod、先写墓碑、删除后重读 relay、本地副本再哈希。
  只在本地加一份备份，不算释放 relay。
- relay 副本的移除按本方案执行，前提是维护者接受本方案（记入决定记录）。
- 必须留在 relay 的对象：构建期间是 init 的两个文件（BUILT → ON_RELAY → COMPLETE，接管按前缀与内容哈希找回）和统计文件；
  训练期间是 init（新 attempt 与任何重试的输入）、保存点轮转（始终至少一个已验证保存点，交接下一个时两个，沿用现有机制）
  和写出后的 final；收尾时是 final（直到本地副本核验通过，**并且**有收尾记录证明它已完成两种模式评测）和 init（直到训练单元
  COMPLETE）。
- **final 的删除门槛**（`ufl_merge.retire_problems` → `final_evaluated`，迁移工具 `--retire` 在写墓碑和任何 relay 调用之前检查）：
  训练可能出现这种情况：final 已持久化、评测中断、pod 已删除。此时开发机即使已有核验通过的副本，后续接续 attempt 仍要从 relay
  读 final（`train_driver.final_record` / `restore_final`），所以不能只凭“无 pod + 本地核验通过”删除。放行需要某个
  `ufl_merge_train` 会话的收尾记录（`runs/<run>/closeout/session_completion.json`，沿用 `depth_merge.session.completion` 与
  `completion.session` 的结果）同时满足：
  - 状态 COMPLETE，没有未完成项；
  - 单元 `depth_loop_ufl_merge_mse-s20260726` 的 final 正是目标 `model.safetensors` 的 sha256，且没有问题；
  - 思考与非思考两种模式的评测集都完成，并绑定这个单元、这个模式和这个 sha256；
  - 该会话授权里的训练计划（`governance/authorization.json :: stage_conditions` 的路径与 sha256）与产出 final 的会话相同。

  这个会话可以是产出 final 的 attempt，也可以是之后接管同一 final 的合法接续 attempt；绑定的是 final、单元和计划，不是 run id。
  另一份 final、另一单元、另一份计划或另一臂的 COMPLETE 记录都不能放行。
- 消费者：开发机上的读取方通过保留登记找到本地副本（`scripts/shared/artifact_location.py` 只沿已记录、已核验的迁移步骤解析）；
  pod 不读开发机（上行带宽不足以传 checkpoint），以后若有会话需要已迁移的模型，先重新上传到 relay 前缀并核验。

**各阶段峰值**（`results/ufl_merge_quote.json :: storage`）：

| 阶段 | relay：本轮占用 / 余量 | 开发机：本轮累计 |
| --- | --- | --- |
| 构建前（09:47 UTC） | 已用 40.219 GiB，余量 47.297 GiB | 空闲 32.16 GiB（共享盘） |
| 下载 / 构建（**已完成**） | init 3.73 GiB + 统计 4.2 MB（上界 0.0625 GiB）；另有两个会话 bundle 与接续归档约 0.14 GiB 在 transfer 区 | 构建证据（已在） |
| 构建收尾（**已完成**，11:18 UTC 读数） | 已用 44.093 GiB，余量 43.422 GiB（relay 副本保留为训练输入） | init 已归档，空闲 28.32 GiB |
| 训练轮转峰值 | init + 统计 + 两个保存点 39.0 GiB；启动门槛需 40.0 GiB（含 1 GiB 余量），**峰值余量 3.426 GiB** | + 训练证据 ≤ 1.5 GiB |
| 训练结束（final 写出、保存点退役） | init + 统计 + final + 收尾归档 = 11.386 GiB | 不变 |
| 训练收尾（final 本地归档；final 两种模式评测完成后移除其 relay 副本，单元 COMPLETE 后移除 init 的） | **永久占用约 0.188 GiB**（统计与收尾归档）；若不归档则为 11.386 GiB | + final 7.47 GiB：本轮累计 13.198 GiB，其中尚未放入 8.97 GiB，峰值时约剩 **19.35 GiB**（保留 2 GiB 余量后够） |

- 3.426 GiB 是训练保存点轮转峰值时的余量，不是本轮的永久占用。预计时为 3.506 GiB，相差 0.08 GiB：transfer 区的两个 bundle
  与接续归档，扣除统计文件实际只有 4.2 MB（按上界 64 MiB 预计）。
- 收尾后 relay 的总占用（`used_after_closeout_gib`）现按如下方法计算：实时读数减去收尾时要移除、且已计入读数的本轮对象（构建后
  即 init），再加上收尾归档（构建前另加统计文件）。按 11:43 UTC 读数为 40.486 GiB。此前的报价把收尾保留量直接加到已含 init 的
  读数上，没有扣除届时移除的 init。训练峰值需求的计算不变。
- 构建后第一次生成报价时，`storage_terms` 把已在 relay 上的 init 又扣了一次（峰值余量算成 −0.369 GiB），开发机侧也重复扣了
  已完成的阶段。现已改为采纳后不再扣除、只扣尚未发生的阶段，两种情况都有测试。
- 容器盘：构建 100 GB（教师 8.0 GB、U-FL 子模型与 merged init 各 4.0 GB、统计 < 64 MiB、环境）；训练 150 GB（教师、init、
  一个本地保存点加正在写的下一个，各 20.9 GB；fp32 final 8.0 GB 与评测包；环境），与 V3-MSE-R、U-FL 相同。
- 不新增存储资源，不降低模型精度，不压缩权重。受保护模型全部保留，不提出任何退役。

## 11. 命令（构建已执行；训练与评测只准备，不执行）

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
# 某个 attempt 失败后的重试（同一授权的累计上限内）：先把它的证据作为接续归档放上 relay，再带 --resume-from 发行
.venv/bin/python scripts/stages/stage-1/depth_recurrence/launch.py stage-resume --kind ufl_merge_build --run-id <failed run> --from ~/aad-artifacts/stage1_depth_recurrence/<failed run>
.venv/bin/python scripts/stages/stage-1/depth_recurrence/launch.py issue --kind ufl_merge_build --resume-from <transfer path>@<sha256>
#   pod 上：ufl_merge_build.py ... --resume <归档在 pod 上的路径>   （take_over：相对路径恢复、清单核验、旧报告不带入）
```

构建之后（$0，开发机）：

```bash
.venv/bin/python scripts/stages/stage-1/depth_recurrence/ufl_merge.py adopt --out ~/aad-artifacts/stage1_depth_recurrence/<build run>/store/out
.venv/bin/python scripts/stages/stage-1/depth_recurrence/ufl_merge.py design --write          # init 状态与哈希写入设计
.venv/bin/python scripts/stages/stage-1/depth_recurrence/ufl_merge.py init-record --write
.venv/bin/python scripts/stages/stage-1/depth_recurrence/ufl_merge.py plan --write             # 无声明外差异才写
.venv/bin/python scripts/stages/stage-1/depth_recurrence/ufl_merge.py quote --live --write && ... proposals --write
.venv/bin/python scripts/stages/stage-1/depth_recurrence/launch.py budget --kind ufl_merge_train
# init 的本地归档（relay 副本保留，作为训练输入）
PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/maintenance/consolidation/relocate_dms_option_a.py --ufl-merge init           # 干跑：清单、空间
PYTHONPATH=src:scripts:scripts/stages/stage-1 .venv/bin/python scripts/maintenance/consolidation/relocate_dms_option_a.py --ufl-merge init --fetch
```

正式训练与评测（需维护者授予 `ufl_merge_train`；**本轮不执行**）：

```bash
.venv/bin/python scripts/stages/stage-1/depth_recurrence/launch.py issue --kind ufl_merge_train
.venv/bin/python scripts/stages/stage-1/depth_recurrence/launch.py launch --kind ufl_merge_train --run-id ufl_merge_train_<UTC> --scr ~/aad-artifacts/stage1_depth_recurrence/<run>
# pod 上：depth_merge/train_driver.py --plan logs/stages/stage-1/depth_recurrence/plans/training_plan_depth_loop_ufl_merge_mse.json ...
#   引擎检查 -> 9,701 步恢复训练（保存点轮转）-> final 持久化 -> eval-set-1 思考与非思考两种模式
.venv/bin/python scripts/stages/stage-1/depth_recurrence/ufl_merge_result.py --write                   # 收尾后，$0
# 归档（$0，账户上没有 pod）：final 的 --fetch 在其封存记录取回后即可执行（可早于评测）；
# final 的 --retire 要求某个收尾记录证明这份 final 已完成两种模式评测、训练计划相同（产出 attempt 或之后的接续 attempt），否则拒绝；
# init 的 relay 副本在训练单元完成收尾后移除
.../relocate_dms_option_a.py --ufl-merge final <产出 final 的 train run> --fetch
.../relocate_dms_option_a.py --ufl-merge final <产出 final 的 train run> --retire
.../relocate_dms_option_a.py --ufl-merge init --retire          # 工具检查训练收尾记录：单元未完成则拒绝
```

## 12. 待审核事项

已接受并执行（2026-12-18 对 `63b86106` 的审核）：final 删除门槛、开发机优先归档、上限 $1,465、`ufl_merge_build` 授权。构建已
完成并采纳，init 已归档到开发机（relay 副本保留为训练输入），实际训练计划已生成。

1. **构建结果**（第 7 节）：两次 attempt 共 $1.2174。attempt 1 的工程故障（缺 `--work`）与修复，以及采纳时发现并修复的 CLI
   身份问题；全部检查结果；init 摘要 `0cb46f99…`。
2. **实际训练计划**（第 0、2、7 节）：与 U-FL 计划差 60 个声明内叶子；与 `63b86106` 封存的预计计划严格比较差 32 个叶子，全部是
   构建填入的值或由它们派生的值。维护者已接受并冻结（sha256 `c3fc2974…`）。
3. **训练授权**：`ufl_merge_train`，单次与累计 $38.00、预留 $1.00、一张 L40S ≤ $1.11/h、150 GB 容器盘；预计 $27.34。上限余量
   $70.1416 可覆盖。
4. **顺序**：训练授权之后才签发和发行。不自动开始第二个 seed，不合并 main。
