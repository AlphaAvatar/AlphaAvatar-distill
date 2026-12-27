# 模块输出监督（MOS）：训练与正式评测结果

**状态（2026-12-27 UTC）：训练会话与收尾 COMPLETE，费用已与 provider 最终账单对账，`mos_train` kind 已关闭；交维护者审核。**
本文在同日按维护者审阅做过文字更正（第 5 节），登记的测量、生成、评分、冻结计划和正式分析结果均未改动。

- **已完成：**
  - `mos_q24-s20260726` 的 9,701 步训练；
  - 两种模式的正式评测；
  - 预登记的唯一比较 `mos_q24 − faa_ffn3200_q24`，两种模式都有正式判定。
- **持久化：** fp32 final 按存储方案留在 relay，已按 LFS sha256 核对；证据已回收到开发机。
- **保存点：** 前七个（1104–7728）在训练中按既定轮转规则删除，每个都在下一个保存点核验并交接后才删除；最后一个（8832）在
  final 核验并交接后删除。八个保存点均已确认不存在。
- **资源：** pod 已删除，provider 确认已不存在；没有 pod，也没有 volume；launcher、watchdog 和监视进程均已结束。
- **范围：** 只运行 seed 20260726，没有启动第二个 seed；原 Q24 对照直接复用，没有重训，也没有重新生成；没有合并 main。

- **依据：** 维护者 2026-12-26 批准 `mos_train`（审核 e485dc51），项目累计上限提高到 $1,585。
- **前序记录：** 系数与一致性见 [`DIAGNOSTIC.md`](DIAGNOSTIC.md)（第 20、21 节），准备见 [`REVIEW.md`](REVIEW.md)。
- **分析：** [`analysis.py`](../../../../scripts/stages/stage-1/module_output_supervision/analysis.py)，在任何 MOS 结果出现之前写入；
  结果见 [`mos_analysis.json`](../../../../logs/stages/stage-1/module_output_supervision/results/mos_analysis.json)。

## 0. 结论摘要

| 静态流体核心 570 题 | MOS（Q24 + 模块输出监督，λ = 3.8） | Q24（FAA，对照） | 差值 |
| --- | --- | --- | --- |
| 思考模式 | **294（51.58%）** | 225（39.47%） | **+12.11 pp** |
| 非思考模式 | **243（42.63%）** | 208（36.49%） | **+6.14 pp** |

**两臂的共同部分：**
- 结构相同：Q24，36 块，hidden 2,560，FFN 3,200，24 个 query head，8 个 KV head；
- 起点相同：同一份未训练初始化（`1d37d5f9…`）；
- seed 20260726，9,701 步；
- 数据与顺序相同：两臂使用相同的 pack、seed 和排序算法；两份训练日志各有 970 个已记录的 train_step 节点（每 10 步一个），
  这 970 个节点上的监督 token 数、KD 位置数和累计 token 数逐点一致。没有独立回读全部 9,701 步每条序列的 ID；
- 优化器、CE 0.25 + KD 1.0、精度和评测协议都相同。两种模式的协议 digest 分别为 `030ba2ac…` 和 `fa184668…`，两臂一致。

**唯一的差别：** MOS 多了逐 token 相对 MSE 的模块输出监督项（attention 与 FFN 输出，各占一半，同索引 block），权重固定为 3.8。

**登记的正式判定：**
- 方法：两侧配对组 sign-flip 检验（B = 100,000），按 558 个独立组；每个模式只有一对比较（Holm m = 1）；非思考模式只在思考模式拒绝
  后才检验（串行守门）；两臂都覆盖全部 570 题时才作判定。

| 模式 | 差值 | 95% 组 bootstrap 区间（未校正） | p（两侧） | 判定 |
| --- | --- | --- | --- | --- |
| 思考 | **+12.11 pp** | [+8.04, +16.13] | 0.00001 | **MOS 更好** |
| 非思考 | **+6.14 pp** | [+2.43, +9.88] | 0.0016 | **MOS 更好** |

- 思考模式下，136 个组的结果在两臂间不同；100,000 次 sign-flip 中没有一次达到观测值，0.00001 是检验分辨率的下限。非思考模式下有
  119 个组不同。
- 区间是未作多重比较校正的组 bootstrap 效应区间；判定依据检验和登记规则。

## 1. 结论的范围

- **单 seed：** 结论只针对 seed 20260726，没有跨 seed 的方差。
- **检验的对象：** 检验和区间针对两个固定 checkpoint 上的题目组（按 558 个独立组配对），只反映题目抽样的不确定性，不包含训练
  随机性（seed、数据顺序等）的影响。
- **不是盲测：** eval-set-1 在开发中已经反复使用（此前多轮结构与训练对照都在它上面评测），不是盲测集。
- **不是计算量匹配：** 两臂监督 token 匹配、步数匹配（相同 pack、seed 和排序算法；970 个已记录节点逐点一致），但计算量不同。新增项需要捕获教师的模块输出并计算
  相对误差：MOS 的训练步中位 6.50 s，Q24 为 6.20 s（+4.9%）。两者在不同的 pod 上测得，FAA 是一个 pod 两张卡同时跑两臂。
- **只看静态流体核心：** 正式判定只看 570 题静态流体核心。下面第 2 节的其他读数都是描述性的。
- **不是能力解释：** 这个结果不说明 MOS 为什么更好，也不说明同样的效果在其他结构、初始化或训练长度下是否成立。
- **系数：** λ = 3.8 按冻结规则一次定标，没有做系数搜索，也没有比较其他权重。

## 2. 描述性读数（不作判定）

**按推理维度，静态核心：**

| 维度（题数） | 思考：MOS / Q24 | 非思考：MOS / Q24 |
| --- | --- | --- |
| 任务内演绎（189） | 107 / 85 | 99 / 88 |
| 组合泛化（144） | 103 / 85 | 89 / 70 |
| 归纳规则发现（142） | 69 / 41 | 38 / 35 |
| 抽象类比（95） | 15 / 14 | 17 / 15 |

**交互 episode（144 个，答对）：** MOS 低于 Q24。思考模式 2 对 7，非思考模式 9 对 13。

**eval-set-1 的其他单元（答对 / 100）：**

| 单元 | 思考：MOS / Q24 | 非思考：MOS / Q24 |
| --- | --- | --- |
| math_verified | 21 / 9 | 19 / 18 |
| gsm8k | 59 / 45 | 33 / 13 |
| multihop | 72 / 61 | 75 / 66 |
| rag | 69 / 69 | 75 / 81 |
| answerability（成对答对 / 60） | 13 / 7 | 19 / 6 |

**终止与生成长度，静态核心 570 轮：**
- **思考模式：**
  - 终止方式：自然终止 411 / 419，退化终止 67 / 87，达到上下文上限 92 / 64；
  - 平均生成 token：4,051 / 3,856。达到上下文上限的轮次，其长度是右删失的下界。
- **非思考模式：** 两臂完全相同，都是自然终止 528、退化终止 42、上下文上限 0；平均生成 token 663.5 / 656.5。

**训练诊断：**
- 验证 loss 只是过程诊断，登记分析不读。
- 最终 val CE 0.4132 / 0.4699，val KD 0.2714 / 0.3299（MOS / Q24）；从 step 1212 起，每个评估点 MOS 都更低。
- 显存：最紧时剩余 1.61 GiB（Q24 为 1.20 GiB）；峰值分配 39.7 GiB；没有 OOM。

## 3. 执行与费用

**会话：** `mos_train_20261226_185111`。
- 一张 L40S（$1.09/h），150 GB Container Disk，没有 Network Volume，一次抽机。
- 时间线：
  - 18:56:29Z 创建；
  - setup 5.4 分钟；
  - 19:02:26Z 开始训练，13:07:29Z 训练完成；
  - 13:09:04Z final 落地 relay；
  - 14:19:22Z 思考模式评测完成，14:28:04Z 非思考模式评测完成；
  - 14:30:29Z pod 删除。
- 拆除检查全部通过，没有失败项。119 个文件取回，sha256 与 pod 的最终清单一致。

**final：** `durable/stage1_module_output_supervision/mos_q24/mos_q24-s20260726/final/e4175b18af54157b`。
- 在 relay 上的 `model.safetensors` 为 8,115,497,416 字节，LFS sha256 与记录一致（`e4175b18…`）。
- 存储记录：`logs/stages/stage-1/module_output_supervision/storage/finals_mos_q24.json`。
- 保存点：前七个（1104–7728）在训练中按轮转规则删除，最后一个（8832）在 final 核验并交接（13:08:46Z）后于 13:09:03Z 删除；
  八个均确认已不存在（`savepoints.json :: removed.verified_absent`）。

**费用（`closeout/billing.json`）：**

| 项目 | 金额 | 来源 |
| --- | --- | --- |
| 登记费用 | **$21.7303** | `closeout/outcome.json :: money`：GPU $21.3285（$1.09/h × 1,174.05 分钟），磁盘 $0.4018（150 GB） |
| 观察到的余额下降 | **$21.7315** | 创建前 18:56:16Z 余额 $38.6691，拆除后 14:33:46Z 余额 $16.9376 |
| provider 最终账单 | **$21.7315** | REST v2 `/v2/billing/pods`，15:48:28Z 读取：两天两行，GPU $21.3253，磁盘 $0.4063，计费 1,173.87 分钟 |

- **入账状态：** 已完整入账。账单与余额下降一致，差额小于 $0.0001；拆除后三次读取余额都不变（14:33Z、14:47Z、15:48Z）。
- **差额处理：** 账单比登记高 $0.0012。按现有机制（`mixed_governance.position`：每个 attempt 取账单与登记中较大的一个，并且
  只计一次），项目头寸现在按账单 $21.7315 计这台 pod，不再加登记的未入账尾数。登记费用保持原样，不改写。
- **kind 收尾：** `mos_train` 已关闭（`approvals/mos_train_grant.json :: kinds.mos_train.closed`）。上限 $33.4477 剩下的
  $11.7174 和 $1.00 收尾预留作废，不转给本 kind 或任何其他工作；issue 和 launch 都会拒绝这个 kind。
- **项目额度（15:48:44Z 实时）：** provider 已计费 $1,568.0619。committed $1,568.0867 多出的 $0.0248，是 `mos_diag` 和
  `mos_numerics` 五次 attempt 的登记高于账单的尾数，按现有保守规则在 72 小时入账窗口内继续计入。项目上限 $1,585 下剩
  **$16.9133**，余额 $16.9376。

**补测 kind（`mos_numerics`）入账：** 三次 attempt 都已入账，与余额下降一致：$0.1428、$0.1124、$0.2686。

## 4. 记录与交接

**模型（都在 relay `AlphaAvatar/aadistill-artifacts` 上，收尾时于 2026-12-27 15:48Z 之后按 LFS sha256 重新核对，均一致）：**

| 模型 | 位置（前缀） | `model.safetensors` sha256 | 保留记录 |
| --- | --- | --- | --- |
| MOS final | `durable/stage1_module_output_supervision/mos_q24/mos_q24-s20260726/final/e4175b18af54157b` | `e4175b18…` | `module_output_supervision/storage/finals_mos_q24.json` |
| Q24 final（对照） | `durable/stage1_ffn_attention_allocation/faa_ffn3200_q24/faa_ffn3200_q24-s20260726/final/8ff9cf7d2653f992` | `8ff9cf7d…` | `ffn_attention_allocation/storage/finals_faa_ffn3200_q24.json` |
| Q24 未训练初始化（两臂共同起点） | `durable/stage1_ffn_attention_allocation/faa_ffn3200_q24/init/9acc2833afc7d844` | `1d37d5f9…` | `ffn_attention_allocation/runs/faa_build_20261223_160231/evidence/faa_ffn3200_q24/init_record.json`；MOS 侧绑定见 `results/mos_evidence.json :: initialization` |

三者都按现有保留安排保存，本轮不迁移，也不退役。

**生成、评分、分析与运行证据：**
- **运行证据：** `logs/stages/stage-1/module_output_supervision/runs/mos_train_20261226_185111/evidence/`，与 FAA 同样的文件集合，
  共 19 个文件。哈希与开发机 store 一致。
- **MOS 的生成文本：** 开发机 `~/aad-artifacts/stage1_module_output_supervision/mos_train_20261226_185111/store/out/`。
  - 共 119 个文件，与 pod 最终清单逐个 sha256 一致（`runtime/session.json :: final_listing`）。
  - 每个模式 10 个评分用的生成文件（`generations/*.jsonl`）都由已提交的 `completion.json` / `packages.json` /
    `formal_report.json` 按 sha256 绑定，开发机上的文件重新计算后一致。parts 和日志留在同一位置。
- **Q24 对照的生成文本：** 开发机 `~/aad-artifacts/stage1_ffn_attention_allocation/faa_train_20261223_170329/store/out/faa_ffn3200_q24/`。
  - 每个模式 10 个生成文件，由 FAA 已提交证据按 sha256 绑定，重新计算后一致。
  - 复用条件见 `mos_evidence.json :: comparator`：评测集完整、绑定 final、协议一致，静态核心重新评分与 FAA 分析相同。
- **评分与分析：** `results/mos_analysis.json`，由 `analysis.py --evidence <store/out> --write` 生成，记录两臂各模式的生成目录和
  协议 digest。
- **收尾：** `closeout/outcome.json`（COMPLETE）、`session_completion.json`（final 与两个评测集都完整）、`billing.json`（最终对账）。
- **决定记录：** `logs/stages/stage-1/module_output_supervision/budget/decisions.md`。

**资源：**
- pod `0am1qhuci6tx3r` 于 14:30:29Z 删除，provider 确认已不存在；
- watchdog 于 14:31:04Z 以 `pod_gone` 退出；launcher（tmux `mostrain_185111`）退出码 0；
- 本会话的 30 分钟监视循环已停止，没有残留的 ssh 或监视进程；
- 15:48Z 实时读取：账户中没有 pod，也没有 volume。

## 5. 修订记录

**2026-12-27，按维护者审阅做的文字更正（不改动任何测量、生成、评分、冻结计划或正式分析结果）：**
1. **结论范围：** 补上两点。eval-set-1 在开发中已反复使用，不是盲测；检验和区间针对固定 checkpoint 上的题目组，不包含训练随机性。
2. **日志核对数量：** 原文写的“790 个记录步”有误，应为 970 个 train_step 记录节点。表述改为：相同 pack、seed 和排序算法，
   970 个已记录节点逐点一致；不声称独立回读了全部 9,701 步每条序列的 ID。
3. **保存点删除时序：** 原文写“8 个保存点在 final 落地后全部删除”，有误。实际是前七个在训练中按轮转规则删除，最后一个在 final
   核验并交接后删除。
4. **费用：** 原文的账单入账中读数（14:33Z 为 $20.6492）已更新为 provider 最终账单 $21.7315，并加入 kind 关闭和项目额度。
