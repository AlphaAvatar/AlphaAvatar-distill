# 多算子初始化（MOI）：鲁棒 MOS 恢复配方——已执行

**执行（2026-12-30 UTC）：** 本配方已按第 6 节的计划执行完毕（`moi_robust_train_20261229_232138`，一次会话，COMPLETE）；训练、评测、登记判定与收尾见 [`ROBUST_RESULT.md`](ROBUST_RESULT.md)。以下是执行前的准备记录，内容未改动。

**状态（2026-12-29 UTC）：** 维护者接受 6fc721d5 的鲁棒 MOS 定标结果及工程修复，并决定：混合结构的正式恢复训练同样使用异常值排除，固定 λ = 7.2 的鲁棒 MOS（68 项），完整 9,701 步。本轮完成全部 $0 准备（配方登记、系数冻结、核心诊断、正式计划、kind、报价与存储核算），停在正式训练审核点。没有签发付费会话，没有启动 GPU，没有提高项目上限。

依据：维护者 2026-12-29 第三份简报。

## 1. 新恢复配方与冻结系数

\[ L_{\mathrm{train}} = 0.25L_{\mathrm{CE}} + L_{\mathrm{KD}} + 7.2\,L_{\mathrm{MOS}}^{\mathrm{robust}},\qquad L_{\mathrm{MOS}}^{\mathrm{robust}} = \tfrac12\Big(\tfrac{1}{|S_A|}\sum_{l\in S_A}L_{A,l} + \tfrac{1}{|S_F|}\sum_{l\in S_F}L_{F,l}\Big) \]

- 排除集合沿用冻结的 `robust_exclusion.json`（sha256 `3e1907de…`）：attention 不排除，FFN 排除逻辑位置 [3, 4, 7, 13]（0-based）。在混合结构布局上，保留项为 36 + 32 = 68，均由配置与实际布局派生。
- 排除的是对应逻辑位置的直接模块输出监督项，不是删除层：
  - 36 个逻辑位置全部正常执行；
  - 不冻结参数，不 detach；
  - CE、KD 及后续项的梯度照常经过被排除位置；
  - 同一物理块的其他逻辑调用照常受监督。
- 集合在 9,701 步内固定：不做动态检测，不重选，不加 warmup、动态或分组权重。

**冻结系数** `configs/stages/stage-1/multi_operator_initialization/robust_coefficient.json`（sha256 `b768c320…`），FROZEN，weight 7.2：

| 绑定 | 内容 |
| --- | --- |
| 测量 | `results/moi_robust_lambda.json`（sha256 `773b3fa4…`，保持 COMPUTED，未改写）；run `moi_recal_20261229_201109`；原始值 7.1695984，中位 ρ_robust 0.0348694567，λ·ρ_robust 中位 0.25106（0.19709–0.35764） |
| 规则与集合 | `robust_calibration.json`（规则设计）、`robust_exclusion.json`、`moi_robust_outliers.json`（分析） |
| 证据 | 测量会话的 report.json、closeout/outcome.json，以及 8 份批次记录的 sha256 |
| 目标 | points、layers = logical_position、rows = kd、error、combine、excluded_terms：测量时实际计算的鲁棒目标 |
| 实现 | 测量会话的 session commit `452e58bc` 中 module_output.py `d9ac3a8d…`、train.py `8bc81728…` |
| 适用范围 | 只适用于上述 68 项鲁棒 MOS；不得用于完整 72 项 MOS、其他排除集合、其他模型或布局 |

第一轮的 `coefficient.json`（λ = 0.019，完整 MOS）保持为已终止训练的历史记录，未改动，也不用于鲁棒目标。

有效性核对 `robust_recipe.coefficient_problems`：
- 所有绑定文件的字节；
- 测量仍是无问题的 COMPUTED 读数，规则仍给出 7.2；
- 设计中的项等于测得的目标（权重与诊断开关除外）；
- 当前实现等于测量时的实现，或经跨提交兼容记录证明等价。

## 2. 新旧训练计划逐项差异

新计划 `logs/stages/stage-1/multi_operator_initialization/plans/training_plan_moi_ffn4864_q24_u28_rmos.json`（sha256 `ce752e06…`）由新设计 `robust_recipe_design.json`（sha256 `a20a3007…`）派生。设计是混合结构 `design.json` 的副本，只替换配方相关的键。

与第一轮正式计划相比只有 12 个叶子不同，全部有登记理由（`results/moi_plan_diff_robust.json`，ok = true）：

| 类别 | 叶子 | 第一轮 | 新配方 |
| --- | --- | --- | --- |
| 目标 | loss.module_output.weight | 0.019 | 7.2 |
| 目标 | loss.module_output.excluded_terms.ffn | 无 | [3, 4, 7, 13] |
| 目标 | loss.module_output.diagnose_excluded | 无 | true（仅日志） |
| 目标 | coefficient.record / sha256 / weight | coefficient.json / 9f24be6e… / 0.019 | robust_coefficient.json / b768c320… / 7.2 |
| 设计绑定 | design_sha256、training_design.path / sha256、derivation_checks | design.json | robust_recipe_design.json |
| 运行身份 | config.run_name | stage1_multi_operator_initialization_… | stage1_moi_rmos_… |
| 运行身份 | relay_prefix_root | durable/stage1_multi_operator_initialization | durable/stage1_multi_operator_initialization_rmos |

保持不变（逐叶相同）：
- 教师、tokenizer、训练数据、packing、KD mask；
- 优化器与学习率计划（9,701 步、warmup 485、cosine 至 0.1）；
- batch 2 × 序列长度 8,192、精度、保存点策略（每 1,104 步、keep_last 1）；
- 评测协议、初始化（`761ba4aa…`，init record sha256 `80c4eaf2…`）。

第一轮计划、日志、停止状态和 checkpoint 均未改动。新旧单元配置的规范 JSON 哈希不同（`9dbef80b…` 与 `fcbd90d6…`），训练器拒绝在其他配置下写出的 checkpoint；relay 前缀也互不重叠。因此旧 λ = 0.019 的保存点既不会被找到，也不会被接受。

## 3. 鲁棒 MOS 接入与完整 MOS 诊断

**核心**（`src/aadistill/training/module_output.py`、`train.py`）新增可选键 `loss.module_output.diagnose_excluded`：
- 不设或为 false：与原实现逐位相同；设为 true 但没有排除项时拒绝。
- 为 true 时，同一次教师前向额外采集被排除项的目标，没有新增前向。
- 在学生已有的 hook 中，对被排除项使用与保留项相同的逐 token 相对 MSE、KD 行、1024 行分块和 float32 求和，在 `torch.no_grad()` 下用 detach 后的输出计算。结果立即移到主机，不进入 `loss_sum`、`module_by_term` 或 autograd，也不触发拒绝。
- checkpointing 重算不重复采集。
- 共享块的每个逻辑调用各有自己的保留项或诊断项。

**日志**（训练与验证）：

| 指标 | 字段 | 归约 | 参与反向 |
| --- | --- | --- | --- |
| CE / KD | `ce`、`kd` | 原定义 | 是 |
| 鲁棒 MOS（实际优化项） | `module`（= `module_diagnostic.mos_robust`） | 冻结保留集合，每类各占 1/2 | 是 |
| 加权鲁棒 MOS | `module_diagnostic.mos_robust_weighted` | 7.2 × 鲁棒 MOS | 是 |
| Attention MSE | `module_by_point.attention`；`module_diagnostic` 中 attention 的 retained | 全部 attention 项平均 | 是 |
| 保留 FFN MSE | `module_by_point.ffn`；FFN 的 retained | 保留 FFN 项平均 | 是 |
| 排除 FFN MSE | `module_diagnostic` 中 FFN 的 excluded | 排除项平均 | 否，仅诊断 |
| 完整 FFN MSE | FFN 的 full | 全部 FFN 项平均 | 诊断聚合 |
| 完整 MOS | `module_diagnostic.mos_full` | 原完整定义，每类按全部层 1/(P·L_p) | 否，仅诊断 |
| 逐逻辑位置读数 | `module_by_point_layer` | 每项（含 4 个被排除 FFN） | 保留项是，排除项否 |

- 非有限诊断值按原样写成 "inf" / "nan"，不置零，也不过滤。
- `module` 始终是实际优化的鲁棒项，不会和完整 MOS 混用。
- 所有点名、层号、项数和权重都由布局与配置派生；`objective_identity` 不随诊断开关变化，`implementation_identity` 会记录被诊断的项。

**实现身份：** module_output.py 与 train.py 已改变。MOS 的 3.8、第一轮的 0.019 和 moi_recal 的 7.2 三个冻结测量都绑定了这两个文件的 sha256，因此每个不同的文件都要由一条 EQUAL 记录证明等价：
- `results/moi_rmos_compat.json`（新，跨提交）：从测量会话的 session commit `452e58bc` 导出 `src`，与当前 `src` 各在独立进程、用各自的真实训练器运行三条路径：
  - 鲁棒循环路径，包括共享块第二次调用的 FFN 被排除；
  - 不排除的循环路径；
  - 普通 same_index 路径。

  每条路径做一步优化和只读梯度，开关 checkpointing 各一次，比较全部标量、每个参数梯度和更新后参数的字节：全部相等。诊断打开时只多出读数。
- `results/moi_mos_compat.json`、`results/moi_robust_compat.json`：重新生成，EQUAL。MOS 兼容记录只为 module_output.py 作证，train.py 必须由跨提交记录在精确字节上作证，否则不算 EQUAL。
- `calibration.identity_matches` 的规则：只允许 module_output.py、train.py 不同，且两侧字节都经 EQUAL 记录证明与当前文件等价，相当于通过当前代码做传递等价。0.019、3.8 与 7.2 的有效性核对均为空。

## 4. 额外诊断的计算与显存开销

| 项 | 依据 | 结论 |
| --- | --- | --- |
| GPU 显存 | **推导**：诊断计算的仍是原完整 MOS 的 72 个项误差，其中 4 个不进计算图，也不保留学生行。**实测参考**：第一轮 72 项全部进图的完整 MOS 在 L40S 上，engineering 用例峰值已分配 39.82 GiB、已保留 43.57 GiB、结束后剩余 0.284 GiB（`moi_calibration.json`），且 moi_train 混合结构以完整 MOS 跑到第 3,770 步无 OOM | 维护者更正（2026-12-29）：这份实测只能作为资源**参考**，不能保证新诊断路径的实际峰值不超过旧配置。每个诊断项预计只有一个分块的瞬时占用（≤ 16 × 1024 × 2560 B ≈ 40 MiB，用完即释放）外加 4 B × KD 行的逆能量，但新的 CUDA 显存、步速和设备同步开销都要在正式运行中测量（不另设 GPU canary） |
| 主机内存 | **实测**：第一轮完整 MOS 的主机目标缓冲为 6,039,060,480 B（72 项）。诊断开启后正好回到这 72 项；关闭时为 68/72 | 与已实测的完整 MOS 相同 |
| 计算 | CPU 玩具模型**实测**：3/16 项诊断时，每步中位差 +0.98 ms（213 ms 步）和 +0.87 ms（checkpointing，264 ms 步），四分位区间含 0。GPU **未实测**：每个诊断项每个 micro-batch 一次设备同步（每步 4 × 2 次） | 报价**假定**不慢于完整 MOS 的实测步速；正式训练的前几步日志即可核验 |

预计完整诊断无需采样即可在现有资源内运行；实际显存与步速以正式训练的工程监测为准。

## 5. 验证（$0，CPU）

| 项 | 检查 | 结果 |
| --- | --- | --- |
| 核心诊断 | 新增 `tests/training/test_module_output_diagnostics.py`，27 项：<br>(a) 关闭时逐位一致；<br>(b) 开启时损失、每个梯度和更新 `torch.equal`，覆盖 same_index 与逻辑位置、checkpointing 开关、2 / 25 KD 行；<br>(c) 诊断值等于 float64 参考，且与同一项被保留时的值相等；<br>(d) `mos_full` 可由逐层日志复算，并等于不排除时的完整 MOS；<br>(e) 共享块调用语义；<br>(f) 重算不重复；<br>(g) 非有限值照记，保留项非有限仍拒绝；<br>(h) 7 种拒绝 | 全部通过；15 处变异全部检出 |
| 关闭时对照 HEAD | 6 种配置下，累加值及其键顺序、梯度、步日志、参数、评测、缓冲、身份（源码哈希除外） | 完全相同 |
| 配方与冻结系数 | 新增 `test_robust_recipe.py`，20 项：<br>系数只冻结一次且值等于测量，0.019 与测量记录逐字节未变；<br>4 种设计反例被拒（7.2 用于完整 MOS、其他集合、其他层映射、其他记录）；<br>测量字节或实现变化被拒；<br>设计只改配方；计划等于派生、绑定配方、差异只在登记叶子；<br>7.2 加完整 MOS 的计划被拒；<br>旧实验不能作恢复源；计划单元配置通过训练器校验；<br>kind 接线、发行检查、relay 不足被拒、报价；<br>跨提交记录覆盖三条路径；去掉该记录后三个冻结身份全部不再成立（反例）；<br>正式入口使用新计划与新 relay 前缀 | 全部通过；4 处变异全部检出 |
| 回归 | MOI 目录、MOS 套件、核心训练（module_output、excluded、diagnostics、outliers） | 238 通过 |
| 回归 | `test_cuda_surface_preserved.py`（新增轮次登记 module_output.py、train.py） | 101 通过 |
| 实际发行入口 | `launch.py budget --kind moi_robust_train` | 可出资，无问题 |
| 实际发行入口 | `launch.py issue --dry-run`（实时账户） | 只因 relay 空间不足被拒，其余检查全部通过 |
| 实际发行入口 | launch spec | driver `depth_merge/train_driver.py --plan …_rmos.json --prefix-root durable/stage1_multi_operator_initialization_rmos`，容器盘 150 GB |

真实 launch dry run 需要 dry-run issue 签出的授权文件，因此要等存储问题解决后才能执行。

## 6. 单卡训练、评测与保存点计划

- kind `moi_robust_train`（`robust_train_session.json`）：
  - 一张 secure L40S，任一有库存的数据中心，单价不超过 $1.11/h；
  - 150 GB Container Disk（round.json 中已登记的单 arm 训练容器盘），不使用 Network Volume；
  - 单 arm 会话，不需要双臂 barrier；独立授权 `budget/approvals/moi_robust_train_grant.json`，尚未签发。
- 训练：从已采纳的未训练初始化开始，9,701 步。保存点每 1,104 步（8 个），上传后完整回读复哈希，交接后删除上一个；final 放在最后一个保存点旁边，验证后留在 relay。
- 共享工程机制（沿用 0d65a233）：
  - POD_GONE 费用结算；
  - 回读按字节进度检测停滞并有界重试；
  - 小型证据独立同步；
  - 锁外传输与对象租约、容量预留、失败接续、逐文件字节核验。
- 评测：eval-set-1 全部条目，思考与非思考两种模式，原正确率口径、配对分析与冻结 scorer。对照 Q24＋MOS seed 20260726 的封存结果直接复用，不重新生成。

## 7. 存储

| 位置 | 实时状态（2026-12-29T14:18Z） | 本轮需求 |
| --- | --- | --- |
| relay | 已用 73.35 GiB，剩余 14.17 GiB | 峰值 40.41 GiB（两份保存点并存加余量；采用第一轮为本 arm 登记的需求）；**缺口 26.24 GiB** |
| 开发机 | 剩余 30.12 GiB | 证据边界加 2 GiB 预留 |

方案 A 迁移已核实：FAA Q8 final、FAA Q8 初始化、FAA Q24 final、Q24＋MOS seed 1 final（合计 28.26 GB）都在开发机上，各文件大小与迁移记录一致。

relay 上与本实验相关的对象：

| 对象 | 大小 | 状态 |
| --- | --- | --- |
| 混合结构初始化 | 3.77 GiB | 合法，保留 |
| 混合结构 λ=0.019 step_001104 | 19.70 GiB | 5 个文件全部核验，可恢复 |
| Q24 seed 2 step_001104 | 19.78 GiB | 已核验并交接，可恢复 |
| Q24 seed 2 step_003312 | 7.56 GiB | 只有 5 个文件中的 4 个，缺 trainer_state.pt，不可恢复 |

按简报，本轮不退役、不删除旧模型，也不购买存储，所以下面的空间释放需要维护者决定（迁移保持字节不变）：

| 选项 | relay 剩余 | 开发机剩余 | 说明 |
| --- | --- | --- | --- |
| 迁移混合结构 step_001104 到开发机，并迁移 Q24 step_003312 部分副本到开发机 | 41.43 GiB | 约 2.86 GiB | 两处都只够用，开发机接近 2 GiB 预留 |
| 迁移混合结构 step_001104 到开发机，并退役 Q24 step_003312 部分副本 | 41.43 GiB | 约 10.4 GiB | 退役的是不可恢复的部分副本，但其中含有 step 3312 的完整权重文件 |
| 退役 Q24 seed 2 的两个保存点（该训练已取消，不再接续） | 41.51 GiB | 30.12 GiB | 删除一个可恢复 checkpoint |

## 8. 预算与报价

`results/moi_robust_quote.json`，提案 `plans/proposal_moi_robust_train.json`：

| 项 | 值 | 依据 |
| --- | --- | --- |
| 训练步速 | 6.949 s/步（第 10 步到第 3,770 步，26,128 s） | **实测**：moi_train 混合结构 trainer 日志（同模型、同步定义、单 L40S，含本地保存） |
| 训练 | 1,123.5 分钟（9,701 步） | 实测步速 × 步数；此前的派生值为 1,150.6 分钟 |
| setup、到开训、final、评测（思考 94.4 / 非思考 11.7 分钟） | 实测会话分段 | Q24＋MOS 单 arm 会话；评测取其与 U-FL seed 2 的较大值 |
| 预计 | 1,253 计费分钟，**$23.61** | 加 10 分钟收尾，按 $1.11/h 和 150 GB 盘计 |
| driver 时长上限 | 1,501.4 分钟（单元时限 21.54 h） | FL 单 arm 规则：实测分段 × 1.5，训练 × 1.15；假定初始化拉取 30 分钟 |
| 单次上限 | **$30.7076** all-in（硬停止 1,628.5 分钟） | launcher 自身定价 |
| kind 累计上限 | $30.7076（覆盖全部 attempt） | |
| 收尾预留 | $1.00 | |
| 需要 | $31.7076 | |
| 实时资金（14:17:55Z） | 余额 $46.6870；$1,635 上限内剩 $46.6196；已承诺 $1,588.3804；无 pod、无 volume | |
| 资金缺口 | **$0**：无需充值或提高上限 | |

## 9. 研究问题与口径

在相近的最终参数预算下，用统一的鲁棒异常检测与定标规则恢复训练，约 3.3:1 的宽度与深度混合压缩，能否优于纯 attention＋FFN 宽度压缩（Q24＋MOS seed 20260726；它的鲁棒集合为空，λ 重新派生仍为 3.8，无需重新训练）？

口径：
- 这是同一配方生成规则下的结构比较，不是相同系数和相同监督集合下的比较（3.8 / 72 项对 7.2 / 68 项）。
- 鲁棒规则是在诊断此前失败的混合训练之后建立的，属于方法迭代，不是全程未接触历史结果的确认性实验。
- 两臂最终参数量相近（2.029B 对 2.022B），但计算量不同：36 个独立块对 28 块执行 36 个逻辑位置，FFN 3,200 对 4,864。
- 单 seed，不能作为跨训练随机性的确认性证据。
- eval-set-1 按 development-exposed 口径报告。

第二轮三个候选（约 1B 纯宽度、混合 2:1、混合 3:1）保持"已登记、未准备"。若本轮证明鲁棒配方有效，再把同一套规则用于其他规模和分配，而不是直接套用 7.2。
