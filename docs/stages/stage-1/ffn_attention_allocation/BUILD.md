# FFN／attention 压缩比例对照（FAA）：构建报告

> **后续（2026-12-24 UTC）：** 维护者批准了 `faa_train`。两臂训练和两种模式评测已完成，结果见 [`RESULT.md`](RESULT.md)。下文是构建报告，保持原样。

**状态（2026-12-23 UTC）：构建 COMPLETE；两个初始化已采纳，两份正式训练计划已生成；提交审核。`faa_train` 未授权、未签发、未启动。**

- **依据：** 维护者 2026-12-23 的决定：接受第二版准备，充值 $50，项目累计上限 $1,515 → $1,565，先做报价修复，再执行 `faa_build`。
- **准备报告：** [`REVIEW.md`](REVIEW.md)。科学方案和数值门槛都没有改动。
- **分支：** `research/reasoning-inheritance`，不合并 main。

本报告只陈述测得的结果。构建验证的是初始化本身；训练显存、步速和配对会话都还没有实测，见第 7 节。

## 0. 摘要

1. **门槛全部通过。**
   - FFN：一次教师统计 pass，3,072 和 3,840 两个门槛与日志状态、SOB1 子模型的 artifact digest 逐一相同。导出的分数表能重新推出全部四个尺寸的保留集合。
   - attention：16 头子模型的 digest 与日志状态相同。在 pod 上重测的分数表推出的 24／16／8 头选择，与 `selection.json` 完全一致。
2. **两个初始化：** 都已构建、重新载入（前向有限），参数量和几何与 `structures.json` 一致。权重已上传 relay，重新下载后复哈希一致，已采纳。
3. **vLLM 冒烟检查两臂都通过。** 两种 GQA 分组都在 8,192 token 的正式上下文、显存利用率 0.85 下载入，并生成了有限的 token。
4. **正式训练计划：** 两份计划与各自的预计计划逐叶比较，各 262 个叶子，各有 24 个不同，全部属于初始化身份（以及去掉 EXPECTED 标记）。与中央单元相比，没有超出已声明范围的差异。
5. **费用：** 构建一次完成，没有接续，全包 $0.5695（构建上限 $1.9078，预计 $0.88）。pod 已删除，provider 确认；没有 pod，没有 volume。
6. **修复后的重新报价：**
   - relay：两份初始化判定为已持久化，不再重复扣除；配对峰值余量 2.101 GiB。
   - 资金：当前剩余需求 $55.79（训练上限 $54.79 + 预留 $1.00）；项目上限剩余 $60.63，余额 $60.70，没有缺口。原始整轮预算 $57.69 另列保留。

## 1. 授权与资金

**充值核实（只读，15:58:38Z）：** 余额 $11.2033 → $61.2033，到账 $50.00。

**授权：** [`faa_build_grant.json`](../../../../logs/stages/stage-1/ffn_attention_allocation/budget/approvals/faa_build_grant.json)，基于 commit `1783823c`（报价修复）。
- 单次与累计上限：$1.9078；收尾预留：$1.00。
- 硬件：一张 secure L40S，整 pod 不超过 $1.11/h；Container Disk 100 GB；不用 Network Volume。
- 同一授权把项目累计上限记为 $1,565（之前 $1,515）。各 kind 自己的累计额度不变。

**签发：** 会话 `faa_build_20261223_160231`，预计 $0.88，硬上限 $1.9078。会话 commit `daa2b24e`，代码 bundle `aad_autoinit_daa2b24e.bundle`，上传后核验通过。

硬上限没有按惯例向下取整到 $1.90：启动器按 $1.11/h 算出的全包上界正好是 $1.9078，取整后会被拒绝。

## 2. 会话经过（UTC）

| 时间 | 事件 |
| --- | --- |
| 16:04:15 | 启动前各项检查全部通过；第 1 次创建遇到库存拒绝（$0） |
| 16:09:17 | 创建 pod `33xzeel3ukho8y`，US-MO-1，$1.09/h；watchdog 已启动 |
| 16:14:58 | 环境就绪，驱动开始（setup 约 5.7 分钟） |
| 16:15:12 | 教师载入；8.9 秒，三个分片哈希一致 |
| 16:21:19 | FFN 门槛通过（统计 pass 加四个尺寸，365.8 秒） |
| 16:23:13 | attention 门槛通过（114.2 秒） |
| 16:28:59–16:30:00 | Q24 构建完成，init 和 mapping 上传 relay 并核验，写入 init record |
| 16:33:02–16:33:55 | Q8 同上 |
| 16:33:58–16:36:16 | Q24 的 vLLM 冒烟检查（135.4 秒） |
| 16:36:18–16:37:05 | Q8 的 vLLM 冒烟检查（44.4 秒） |
| 16:37:05 | 驱动报告 COMPLETE |
| 16:40:13 | 证据收回；teardown 门槛通过；pod 删除，provider 确认已不存在 |

- **计费：** 30.96 分钟，GPU $0.5624，磁盘 $0.0071，全包 $0.5695。
- **驱动时长：** 实测 22.1 分钟，预计 30.9 分钟。
- **构建过程显存峰值：** allocated 19.44 GiB，reserved 35.56 GiB。这是教师统计和构建的峰值，不是训练显存。

## 3. FFN 门槛与分数表

统计配置：profile `calib.hybrid_d4_base@v2`，config hash `58c86cde…`。只做了一次统计 pass，四个尺寸共用。

| 尺寸 | 用途 | 子模型 artifact digest | 对照 | 结果 |
| --- | --- | --- | --- | --- |
| 3,072 | 门槛 | `e2c3cabb51322545…` | 日志的 FFN 状态 | 相同 |
| 3,840 | 门槛 | `aac1b7e78f9ab996…` | SOB1 的 FFN 子模型 | 相同 |
| 3,200 | Q24 臂 | `101b99e9243a4622…` | — | 已构建 |
| 4,480 | Q8 臂 | `c44c4afc41213eb2…` | — | 已构建 |

**分数表：** `records/ffn_scores.safetensors`，36 × 9,728，float64，sha256 `18aa9d88…5f2f`。
- 按算子自己的规则（各块在算子所在设备上做 topk）能重新推出全部四个保留集合；四个集合逐级嵌套。
- 这次是在 CUDA 上按设备路径导出的，第二版里"CUDA 上的设备路径仍待 GPU 验证"一项由此完成。
- 这个文件 2.8 MB，是二进制文件，不进 git。它保存在开发机的会话存储里，路径见第 11 节；证据记录了它的 sha256。

## 4. attention 门槛

- **16 头子模型：** digest `2ccbe236195b9801…`，与日志状态相同。
- **重测后的选择：** pod 上重测的完整分数表推出的 24 头、16 头和 8 头选择，与 `selection.json` 从已记录分数表推出的选择全部相同。准备报告提到的两处接近平局（相对差 0.28% 和 0.05%）没有翻转。
- **未做的数值比较：** 重测表和已记录表之间的数值差没有计算。原因是日志文件不在 pod 上，重测表也没有保存。登记的门槛是选择是否一致，这一项通过了。

## 5. 两个初始化的身份

| | Q24：FFN 3,200 / 24 query heads | Q8：FFN 4,480 / 8 query heads |
| --- | --- | --- |
| 参数量（计数，与 structures.json 一致） | 2,028,862,976 | 2,005,270,016 |
| 几何 | 36 块，hidden 2,560，KV 8，head_dim 128 | 同左 |
| `model.safetensors` sha256 | `1d37d5f9870a9c5e…` | `b1476de574432a85…` |
| `config.json` sha256 | `d9c2db82b99cc382…` | `7ffb523fca1b7d77…` |
| artifact digest | `88554488a10af27c…` | `4688af015de4d32e…` |
| mapping content digest | `9acc2833afc7d844…` | `afec56f38e5f5d6b…` |
| relay 前缀 | `durable/stage1_ffn_attention_allocation/faa_ffn3200_q24/init/9acc2833afc7d844` | `…/faa_ffn4480_q8/init/afec56f38e5f5d6b` |
| 权重字节 | 4,057,771,816 | 4,010,585,896 |
| 采纳的 init record sha256 | `b089589b2c821862…` | `6c3fd5872f176bf5…` |
| 采纳的冒烟记录 sha256 | `b472e37db84e35c2…` | `aefde3a9c9ac480a…` |
| 构建 run | `faa_build_20261223_160231` | 同左 |

两个初始化重新载入后前向有限，教师身份是设计中的根教师（`Qwen/Qwen3-4B@1cfa9a72…`，sha256 `a8b9dec3…`）。

**状态评估（仅诊断，未训练的初始化）：** 只说明两个初始化当前离教师多远，不是训练后的表现，也不用于预测训练结果。

| | Q24 | Q8 |
| --- | --- | --- |
| 与教师的 KL，等权领域平均 | 9.18 | 11.76 |
| 与教师的 KL，最差领域 | 10.49 | 12.46 |
| top-1 一致率 | 8.77% | 1.46% |

## 6. vLLM 冒烟检查

每臂先释放 GPU 对象，读空闲显存（两次都是 44.39 GiB 中空闲 43.87 GiB），再启动引擎。引擎参数：上下文 8,192，`gpu_memory_utilization` 0.85，贪心，两条提示，各最多 32 token。引擎没有继承训练进程的 allocator 设置。

| | Q24 | Q8 |
| --- | --- | --- |
| 返回码 | 0 | 0 |
| 生成 token 数 | 15、4（未到 32 上限就停止） | 32、32 |
| 数值有限 | 是 | 是 |
| 用时 | 135.4 秒 | 44.4 秒 |
| 绑定的权重 | 与 init record 相同 | 与 init record 相同 |

判定由测得的内容重新推出，不读标志位；两条记录都通过。

这项检查只说明：两种 GQA 分组都能在正式上下文下被 vLLM 载入并生成有限的 token。它不说明生成质量、吞吐，也不代表正式评测能跑满上下文。

## 7. 构建验证与尚未实测的训练显存

**本次构建已实测：**
- FFN 门槛逐位一致（按子模型 artifact digest 比较），以及 CUDA 上的设备路径；
- attention 重测选择一致；
- 两种 GQA 分组在正式上下文、显存利用率 0.85、GPU 释放后的 vLLM 载入；
- 构建阶段的显存峰值（第 2 节）。

**尚未实测（要等训练会话）：**
- **训练显存：** 不论是否设置 `expandable_segments` 都没有测过。Q24 的预计余量是 1.33 GiB，保守估计超出 L40S 0.91 GiB；中央臂实测最少空闲 0.99 GiB。构建阶段的显存峰值不能代表训练显存。
- **实际训练步速**，以及两张 L40S 配对时的减速；
- **配对会话本身：** 起跑 barrier、relay 锁，以及两臂同时轮换保存点；
- **正式评测时 vLLM 在长生成下的表现。**

## 8. 正式训练计划

两份正式计划从采纳的 init record 推导（`depth_merge/plan.py --write`），并通过 `plans.py formal-check`。检查结果写在 [`faa_formal_plan_check.json`](../../../../logs/stages/stage-1/ffn_attention_allocation/results/faa_formal_plan_check.json)。

| | Q24 | Q8 |
| --- | --- | --- |
| 正式计划 sha256 | `b58942b08a0d4479…` | `d5ef0a0f87a45161…` |
| 与预计计划比较的叶子数 | 262 | 262 |
| 不同的叶子 | 24 | 24 |
| 其中属于初始化身份或 EXPECTED 标记 | 24 | 24 |
| 与中央单元比较 | 无未声明差异 | 无未声明差异 |

**24 个不同的叶子：**
- 计划级：`status`（去掉 EXPECTED），`init_record` 的 sha256、artifact digest 和权重 sha256；
- 单元级：lineage 中初始化的权重 sha256 和 record sha256；
- 初始化的 artifact digest；
- 初始化的 relay 记录（预计计划中为空，正式计划中是 relay 返回的前缀、文件哈希、字节数和核验结果）。

**没有变化的部分：**
- 恢复预算：9,701 步、数据包、读取顺序和 packing；
- 优化器、评测协议、seed 20260726 和执行设置；
- 训练安排：一个 pod、两张 L40S、每张卡一个独立模型，由 barrier 同时开训。

## 9. 报价修复与重新报价

**修复（commit `1783823c`）：** 报价改为"实时状态 + 尚未发生的写入或支出"。

- **relay：** 每臂的初始化是否已持久化，按实际对象判定。依据是开发机上该臂的每一份记录（采纳的、提交的证据、会话存储），加上 relay 的路径列表核对，而不是只看是否已采纳。核对方式：LFS 文件比对 SHA256，小的非 LFS 文件（config、mapping）只检查是否存在。这是存储核算用的 probe，不是内容完整性检查；构建和训练各自的完整性检查（重新下载后复哈希）照常执行。
  - 合法产物已在 relay：不再扣除。
  - 没有合法记录可以核验的对象：继续计入实际占用，不假设它会被释放或可以复用，该臂的增量照常计入。
- **开发机：** 完整构建的证据已经落盘后，不再扣构建证据。
- **资金：** 原始整轮预算保留不变。另列当前剩余需求：构建完成后不再包含构建上限，未完成时按该 kind 上限减去已花费用计算。
- **测试：** 定向测试覆盖构建前、一臂已持久化、两臂已持久化、异常已有对象和仅采纳五种状态，资金和开发机在同样状态下各测一遍。

**构建后实时重新报价（16:41–16:42Z，只读）：**

| 项目 | 读数／推导 |
| --- | --- |
| relay | 已用 25.350 GiB，余量 62.172 GiB（构建前 17.766／69.750）。两臂初始化都判定为已持久化：三份记录在 relay 上都核对通过（权重的 SHA256 一致，config 和 mapping 存在）；没有未核验对象 |
| 配对峰值 | 需要 60.07 GiB，余量 62.172 GiB，**多出 2.101 GiB**。启动时 relay 门槛会按正式计划重新核算 |
| 配对收尾后 relay | 已用 40.378 GiB |
| 开发机 | 可用 44.11 GiB（共用盘，随另一项目变化）；构建证据已计入，配对收尾后约 42.61 GiB |
| provider | 已计费 $1,503.7963（本次构建尚未入账），已承诺 $1,504.3699（含本次 $0.5695）；上限 $1,565，剩余 $60.6301；余额 $60.6960；没有 pod，没有 volume |
| 当前剩余需求 | 训练上限 $54.7861 + 预留 $1.00 = **$55.7861**；项目上限和余额都够，没有缺口 |
| 原始整轮预算 | $57.6939（构建上限 + 训练上限 + 预留），保留作对照 |
| faa_build | 已花 $0.5695，剩余 $1.3383。不再支持任何构建：两臂都已采纳，就绪检查拒绝重建 |
| L40S | 16:42Z 的列表里没有 L40S；这只是提示，创建时以 provider 的实际答复为准 |

**就绪检查：**
- `faa_train` 通过：正式计划、初始化、中央、账户和开发机都没有问题；
- `launch.py budget --kind faa_train`（只读）显示可发行，单次可用上限 $54.78；
- `faa_build` 现在拒绝重建。

## 10. 待审核事项

1. 构建结果、两个初始化的身份和两份正式训练计划（第 3–8 节）。
2. 是否放行 `faa_train`。
   - 提案：[`proposal_faa_train.json`](../../../../logs/stages/stage-1/ffn_attention_allocation/plans/proposal_faa_train.json)。单次与累计上限 $54.7861，预计 $43.03；一个 pod、两张 L40S，整 pod 不超过 $2.22/h，Container Disk 200 GB，不用 Network Volume。
   - 资金已经够，不需要再调上限或充值。
3. 第 7 节列出的未实测项，要由训练会话来测。其中 Q24 训练显存的保守估计超出 L40S。按 P8.2，换 A100 只能在实测 L40S OOM 之后、经维护者批准。

## 11. 位置索引

- 会话记录：[`logs/stages/stage-1/ffn_attention_allocation/runs/faa_build_20261223_160231/`](../../../../logs/stages/stage-1/ffn_attention_allocation/runs/faa_build_20261223_160231/)，包括授权、就绪检查、运行时、收尾和证据。证据中有 report、每臂的 init record、build、relay 和冒烟记录，以及选择运行记录。
- 采纳的初始化：[`logs/stages/stage-1/ffn_attention_allocation/inits/`](../../../../logs/stages/stage-1/ffn_attention_allocation/inits/)
- 正式训练计划：`logs/stages/stage-1/ffn_attention_allocation/plans/training_plan_faa_ffn3200_q24.json`、`training_plan_faa_ffn4480_q8.json`
- 报价与存储：`results/faa_quote.json`、`results/faa_storage.json`、`results/faa_readiness.json`
- 开发机上的完整会话存储（含 FFN 分数表）：`~/aad-artifacts/stage1_ffn_attention_allocation/faa_build_20261223_160231/store/`
- 预算决定：[`budget/decisions.md`](../../../../logs/stages/stage-1/ffn_attention_allocation/budget/decisions.md)
