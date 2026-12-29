# 多算子初始化（MOI）：鲁棒 MOS 定标（Robust MOS Calibration）——READY_FOR_REVIEW

**状态（2026-12-29 UTC）：** 第一轮双路训练已由维护者提前终止。鲁棒定标的方法、$0 已有记录分析和 GPU 重新定标前的全部准备已完成，停在独立审核点。GPU 重新定标（`moi_recal`）已报价，未签发授权，未发行。

依据：维护者 2026-12-29 简报。

记录：
- 设计：`configs/stages/stage-1/multi_operator_initialization/robust_calibration.json`
- 冻结的异常集合：`configs/stages/stage-1/multi_operator_initialization/robust_exclusion.json`
- 会话条件：`configs/stages/stage-1/multi_operator_initialization/recal_session.json`
- 分析：`logs/stages/stage-1/multi_operator_initialization/results/moi_robust_outliers.json`
- 实现一致性：`results/moi_robust_compat.json` 与 `results/moi_mos_compat.json`
- 报价：`results/moi_recal_quote.json`，提案 `plans/proposal_moi_recal.json`
- 决策：`budget/decisions.md`（2026-12-29）

## 1. 第一轮训练的停止与收尾

| | 混合结构 `moi_ffn4864_q24_u28`（seed 20260726，λ = 0.019） | Q24＋MOS 第二 seed（20260801，λ = 3.8） |
| --- | --- | --- |
| trainer 停止 | 07:23:03Z 只向其 PID 发送 SIGTERM | 07:33:50Z 只向其 PID 发送 SIGTERM |
| 最后有记录的优化步（每 10 步记一次） | 3770 / 9,701 | 4040 / 9,701 |
| pod 本地最新完整保存点 | step_003312，随 pod 删除丢失 | step_003312，随 pod 删除丢失 |
| relay | step_001104 已上传；pod 上的回读核验超时；停止后在开发机流式重新哈希，5 个文件全部与上传方记录的 sha256 一致（`runs/moi_train_20261228_193605/closeout/relay_verify_after_stop.json`） | step_001104 已核验并交接；step_003312 不完整（5 个文件中的 4 个，缺 `trainer_state.pt`，现有 4 个文件哈希一致；不是可恢复的保存点） |
| 终态 | MAINTAINER_EARLY_TERMINATION（`moi_train_grant.json :: kinds.moi_train.closed`） | MAINTAINER_EARLY_TERMINATION |
| 原因 | λ = 0.019 的恢复配方没有表现出预期的持续模块输出拟合（约第 100 步起 MSE 停在 1.00–1.14） | 研究优先级调整；未发现训练异常 |

不做以下声明：
- 部分训练结果不构成完成的正式比较；
- 不把混合结构登记为结构性 NO_GO；
- 不声称 λ 是训练表现的唯一原因；
- 不声称 Q24＋MOS 已有跨训练 seed 的证据。

Q24＋MOS seed 20260726 的完整结果仍是主要对照。

**费用：**
- attempt 1 $0.6661。
- attempt 2 $18.6121：505.9 分钟，$2.18/h，另加 200 GB 磁盘。pod 由操作者手动删除，launcher 的应急路径不记费用，所以按 runner 自己的起点（provider createdAt）到 POD_GONE 读数重建，并标记 `reconstructed`。
- 本 kind 合计 $19.2782，剩余 $44.2547 作废。
- provider REST v2（2026-12-29T10:01Z 读数，全账户窗口自 2026-06-01 起）已全部入账，合计 $19.2400：attempt 1 $0.6583；attempt 2 $18.5818，计费 505.0 分钟，记录为 $18.6121。两次 attempt 期间余额下降 $19.2400，与入账额一致。09:58Z 时账户无 pod、无 volume、无 endpoint，每小时消费 $0，余额 $47.0122，自 07:57Z 起未变。

**资源：** pod 已删除，账户无 pod、无 volume；launcher EXIT=11，watchdog 和监视进程均已退出。

## 2. 方法定义

**研究问题：** 在保持 MOS 定义和梯度定标目标不变的情况下，排除持续性模块级异常值后，能否得到更能反映其余模块监督尺度的 λ？

**异常值规则**（`src/aadistill/training/module_outliers.py`，`persistent_upper_outliers/log1p_modified_z_v1`）：

沿用原来冻结的八个定标批次、KD mask、逐 token 相对 MSE 和逻辑位置对应关系。每个批次内，attention 与 FFN 分开处理，取各逻辑位置未加权的平均相对 MSE `e_l`：

- `x_l = log1p(e_l)`，`m = median(x)`，`MAD = median|x - m|`；
- modified Z-score：`z_l = 0.67448975 (x_l - m) / MAD`；
- 只检测上侧：`z_l > 3.5` 判为本批次的上侧异常值（等于阈值不算）；
- 同一逻辑位置的同类模块在 8 个批次中至少 5 个被判为异常，即为持续性异常模块。

3.5 和 5/8 是本轮预先确定的鲁棒统计规则，不是搜索得到的超参数。边界规则通用，每次结果都记录：

| 情形 | 规则 |
| --- | --- |
| 非有限值或负值 | 数值有效性问题：拒绝，不靠过滤掩盖 |
| 某类模块不足 5 项 | 该批次对该类不可检测，不标记任何项 |
| MAD = 0 | 改用 `z_l = (x_l - m) / (1.2533 MeanAD)`，不加 epsilon；n 个相等值中的单个极端值 z = n / 1.2533，n ≥ 5 时必被检出 |
| 全部相等 | 无异常 |
| 某类模块的保留集合为空 | 拒绝 |

共享块的每个逻辑调用是独立的监督项：排除某个调用的 FFN，不影响该物理块其他调用的 FFN 或任何 attention 项。

**鲁棒 MOS**（核心 `loss.module_output.excluded_terms`，`src/aadistill/training/module_output.py`）：

`L_MOS^robust = 1/2 (S_A 上 L_A,l 的平均 + S_F 上 L_F,l 的平均)`

- 被排除的项不构建：不取目标、不加监督项、不产生梯度。
- 不冻结任何参数，不截断任何梯度路径。
- token 级归约、KD mask、完整批次归约、逻辑位置对应、共享参数注册和 checkpointing 都不变。
- 不设这个键时，与原实现逐位相同（CPU）。

**系数：** 在构建好的未训练初始化上，按 MOS 的梯度 pass（trainer 自己的梯度累积、clip 前、按唯一可训练参数）计算

`ρ_b^robust = ||∇L_MOS,b^robust|| / ||∇(0.25 L_CE + L_KD)_b||`

再取 `λ_robust = round_2sf(0.25 / median_b ρ_b^robust)`。

不能由排除前后的标量损失比例推算，也不能减去异常项的梯度范数：必须对鲁棒目标实际 backward。

**与正式训练的区分（本轮不决定）：** 异常值排除只用于定标。今后正式训练仍拟用完整 MOS：`0.25 L_CE + L_KD + λ_robust L_MOS`。是否加 λ warmup，或在训练阶段使用过滤、裁剪、动态权重，留待重新定标结果出来后讨论。下列读数都是描述性的，不作为准入门槛。

## 3. 已有记录的 $0 异常值分析

逻辑位置从 0 计数：索引 7 即第 8 个逻辑位置。每份记录都按封存它的记录重新核对 sha256。

**Q24＋MOS**（`mos_diag_20261226_102213`）：

| 批次 | attention median log1p / MAD / 异常 | FFN median log1p / MAD / 异常 | 联合 MOS |
| --- | --- | --- | --- |
| 0 | 1.519 / 0.330 / — | 0.949 / 0.116 / — | 3.143 |
| 1212 | 1.460 / 0.292 / — | 0.908 / 0.106 / 3 | 3.117 |
| 2425 | 1.470 / 0.323 / — | 0.970 / 0.083 / 3 | 3.281 |
| 3637 | 1.459 / 0.228 / 31 | 0.919 / 0.077 / 3 | 3.057 |
| 4850 | 1.335 / 0.446 / — | 0.929 / 0.106 / 3 | 3.109 |
| 6063 | 1.525 / 0.375 / — | 0.941 / 0.078 / 4 | 3.436 |
| 7275 | 1.440 / 0.347 / — | 0.897 / 0.066 / — | 2.964 |
| 8488 | 1.554 / 0.322 / — | 0.957 / 0.111 / — | 3.104 |

各位置被判为异常的批次数：attention 31 为 1/8；FFN 3 为 4/8，4 为 1/8。

**没有持续性异常模块**，因此鲁棒 MOS 即原 MOS。用封存的梯度重算得到 λ = 3.8（原始值 3.7685），逐批梯度比与冻结系数的输入完全一致。Q24 不需要任何 GPU 工作。

**混合结构**（`moi_prep_20261228_110428`，初始化 761ba4aa）：

| 批次 | attention median log1p / MAD / 异常 | FFN median log1p / MAD / 异常 | 联合 MOS | 鲁棒联合 MOS | 被排除项占比 |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.926 / 0.093 / — | 0.736 / 0.036 / 3, 4, 7, 13, 15, 16, 35 | 31.532 | 1.290 | 96.10% |
| 1212 | 0.914 / 0.079 / 31 | 0.745 / 0.035 / 3, 4, 7, 13, 15, 16, 35 | 40.900 | 1.271 | 97.04% |
| 2425 | 0.916 / 0.106 / — | 0.748 / 0.044 / 3, 4, 7, 13, 15, 16 | 55.761 | 1.299 | 97.78% |
| 3637 | 0.909 / 0.085 / 31 | 0.757 / 0.054 / 3, 4, 7, 13 | 21.204 | 1.291 | 94.21% |
| 4850 | 0.944 / 0.115 / — | 0.762 / 0.062 / 3, 4, 7, 13 | 34.646 | 1.340 | 96.32% |
| 6063 | 0.919 / 0.081 / — | 0.772 / 0.055 / 2, 3, 4, 7, 13 | 25.735 | 1.340 | 95.06% |
| 7275 | 0.921 / 0.094 / — | 0.749 / 0.050 / 3, 4, 7, 13, 15, 16 | 26.858 | 1.301 | 95.39% |
| 8488 | 0.928 / 0.120 / — | 0.745 / 0.069 / 4, 7, 13 | 25.313 | 1.331 | 94.99% |

各位置被判为异常的批次数：
- FFN：3 为 7/8，4、7、13 为 8/8，15、16 为 4/8，35 为 2/8，2 为 1/8；
- attention：31 为 2/8。

**持续性异常集合：FFN 的逻辑位置 3、4、7、13；attention 为空。** 规则在第 8 个逻辑位置（索引 7）之外还识别出 3、4、13，照实报告，未手工恢复或增删。

| 批次中位数（范围） | 全部项 | 鲁棒（排除后） | 被排除项占比 |
| --- | --- | --- | --- |
| attention | 1.4658（1.4346–1.5207） | 相同 | 0 |
| FFN | 56.93（40.96–110.06） | 1.139（1.108–1.214） | 98.22%（97.53–99.09%） |
| 联合 MOS | 29.20（21.20–55.76） | 1.300（1.271–1.340） | 95.75%（94.21–97.78%） |

同一规则下两个模型的差异：
- Q24 不排除任何项，每个批次的联合 MOS 约 3.1。
- 混合结构排除 4 个 FFN 项，它们占其联合 MOS 的约 96%；排除后鲁棒联合 MOS 约 1.30。

以上只是标量损失，不能用来决定 λ：λ 必须由鲁棒目标的实际梯度决定。

## 4. 实现与验证（CPU，$0）

| 检查 | 结果 |
| --- | --- |
| `tests/training/test_module_outliers.py`：全部正常、单个／多个／少数批次的异常、类别独立、MAD = 0 退化、全相等、样本不足、非有限／负值、批次项不一致、保留集合为空、规则身份 | 18 通过；三处判定的变异各被检出 |
| `tests/training/test_module_output_excluded.py`：无键时逐位一致、显式保留项 float64 参考及其 autograd、共享块不同调用独立排除、checkpointing、KD 行、拒绝情形 | 12 通过；排除判定的变异被检出（3 项失败） |
| `tests/training/test_module_output.py` | 20 通过 |
| `compat.py` 普通路径对封存的 a2f93d21；`compat.py --recurrent` 递归路径对混合结构定标时的 a09214c4 | 均 EQUAL（各 6 种情形：输出、梯度、layout、目标身份一致，仅源码 sha256 不同） |
| `scripts/.../tests/test_robust_calibration.py`：从封存记录重新派生已提交分析与冻结集合、读数规则与拒绝、kind 接线／完成判定／发行前检查、报价 | 17 通过 |
| MOI `test_moi.py` 45、MOS 套件 55、pair 会话／pair 预算／seed-2 29、`test_cuda_surface_preserved.py` 99 | 全部通过 |

- 核心改动已在 `tests/architecture/test_cuda_surface_preserved.py` 申报（基线 31361ab3）。
- 在 `moi_recal` 运行前，CUDA 上未验证。
- 由于这两条一致性记录，Q24 的 3.8 与混合结构封存的 0.019 定标，对其测量时的计算仍然成立（`calibration.identity_matches`）。

## 5. GPU 重新定标（已准备，未授权）

kind `moi_recal`：
- 驱动：`recal_driver.py`。
- 授权：独立授权，文件 `budget/approvals/moi_recal_grant.json`；不使用 moi_train 或 moi_prep 的剩余额度。
- 资源：一张 secure L40S，100 GB Container Disk，无 Network Volume，任一有库存的数据中心。

内容：
- 从 relay 取已采纳的未训练初始化 761ba4aa 和数据包，并重新核验哈希。
- 原冻结教师，MOS 的 8 个登记批次。
- 冻结的排除集合 `{ffn: [3, 4, 7, 13]}`。
- 每个批次做 MOS 的 4 个梯度 pass：基础目标、attention、鲁棒 FFN、鲁棒整项。
- 不构建模型，不训练，不做 vLLM 冒烟和工程测量。
- 早先 attempt 中同一身份的批次记录直接复用。

基础目标和 attention pass 的定义与封存定标相同，与封存读数并列，作为复用完整 MOS 梯度比的核对。

运行后在开发机执行 `recal_analysis.py lambda`，报告：
- 逐批与中位数／范围；
- 完整 MOS 与鲁棒 MOS 梯度比；
- λ_robust 分别乘以两者；
- attention 与 FFN 分项范数。

λ_robust 只记为 COMPUTED，不冻结。

| | 值 |
| --- | --- |
| 实测分项（moi_prep_20261228_110428） | setup 4.61、host 0.15、取数 0.47、加载＋首批 1.12、其余 7 批 5.38 分钟 |
| driver 上限 | 1.5 × 7.1 ＋ 初始化按计划下载下限 2.6 MB/s 从 relay 拉取 25.9 = 36.5 分钟 |
| 预计 | 21.7 计费分钟，$0.41 |
| 单次上限（launcher 在该上限下的 all-in） | $1.7151（硬停止 90.3 分钟） |
| 含 $1.00 拆除预留的需要 | $2.7151 |
| 实时资金（2026-12-29T07:57Z） | 余额 $47.0122；$1,635 项目上限内剩 $46.9417；无 pod、无 volume |

发行方的检查（`launch.py budget --kind moi_recal`）在提案上以 $0 通过；目前没有授权，所以不能发行。

## 6. 本轮未做

- 没有付费会话、GPU 重新定标或混合结构重新训练；
- 没有接续 Q24 第二 seed，没有调整项目上限；
- 第二轮三个候选（约 1B 纯宽度、混合 2:1、混合 3:1）保持"已登记、未准备"。

审核后的顺序：授权并运行 `moi_recal` → 确定新的恢复配方 → 重新训练混合结构。
