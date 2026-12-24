# FFN／attention 压缩比例对照（FAA）：训练前准备报告

> **后续（2026-12-23 UTC）：** 维护者接受本版，授权构建。构建已完成，两个初始化已采纳，正式训练计划已生成，结果见 [`BUILD.md`](BUILD.md)。之后训练和评测已完成，结果见 [`RESULT.md`](RESULT.md)。下文是构建前的准备报告，保持原样。

**状态（2026-12-23 UTC）：READY_FOR_REVIEW（第二版）。** 第一版之后，维护者 2026-12-23 的简报要求保持科学方案不变，先完成存储收尾和四项 $0 工程修复再提交审核。本版：
- 已按维护者决定退役已结束的深度分支权重，清理有依据的 relay bundle，把 U-FL 未训练 init 迁到开发机（第 7 节）；
- 已完成 FFN 分数导出的设备路径、GPU 显存生命周期与可接续检查、部分构建接管与采纳、启动价格四项修复（第 2.3、5 节）；
- 已预先登记训练进程的 `expandable_segments`（第 6 节）；
- 已更正接续费用的说法（第 6 节）。

没有创建付费资源，没有授权、签发或发行会话，没有做 GPU 构建、检查、训练或评测，没有调整项目累计上限，也没有购买存储。金额和容量都是只读读数或推导值，不是测量结果；需要真实构建或 GPU 才能验证的事项单列在第 10 节。

- **研究问题：** 在现有约 2× 的 FFN+attention 压缩 baseline 附近，把容量从 FFN 挪到 attention，或反过来，比较相同恢复预算后的推理表现。
- **依据：** 维护者 2026-12-23 的简报。
- **分支：** `research/reasoning-inheritance`，不合并 main。

## 0. 结论摘要

1. **结构与参数量。** 用实际模型实现（`transformers.Qwen3ForCausalLM`，meta device，教师钉住的 config）重新核算，三组结构的参数量与简报完全一致。两侧相对中央各差 11,796,480 个参数（±0.585%），属于近似同参数规模，不称为严格等参数（第 1 节）。
2. **attention 选择已在 $0 完成，FFN 选择必须在 GPU 上做。**
   - Q24 和 Q8 的保留名单来自 packed search 日志里同一 ATTENTION 状态的完整分数表，即教师 32 个 query head × 36 块的全部分数，不是由 Q16 名单推出来的。复用前逐项核对了九项输入身份，全部一致，并且这张表能逐层复现日志和 SOB1 的 Q16 名单（第 2 节）。
   - FFN 没有完整分数可复用：日志只存 3,072 个保留神经元，SOB1 只存 3,840 个。TPI1 的统计文件虽有 FFN 累计量，但属于另一个校准 profile。所以 FFN 3,200 和 4,480 需要在 GPU 上对教师做一次统计 pass。这一步列为待授权的构建会话（`faa_build`，单张 L40S，预计 $0.88，上限 $1.91）。
3. **训练计划（预计计划）。** 两份计划与中央单元逐叶比较，共 208 个叶子。凡有差异的叶子都属于已声明的类别：结构（通过初始化和 checkpoint 尺寸体现）、初始化身份、臂／单元名、输出路径，以及由它们派生的字段。恢复预算完全相同：9,701 步、同一数据包、读取顺序、packing、优化器和评测协议（第 3 节）。
4. **中央 baseline 可直接复用，不重训，不重新评测。** 两种模式的封存评测集在开发机上，按自身文件复核均完整。它们绑定的 final sha256 是 `589acf28…`，绑定的协议哈希与新臂将绑定的完全一致。中央 final 的权重字节已在 2026-12-06 按维护者决定退役，有墓碑记录、身份保留；比较只读封存评测集，不需要权重（第 4 节）。
5. **双 L40S 并行会话。** 沿用 FL 的双路机制：pair_driver 加起跑 barrier 加 relay 锁，每张卡一个独立的单 GPU 训练进程，不是 DDP。

   | 项目 | 预计 | 上限 |
   | --- | --- | --- |
   | 费用 | $43.03 | $54.79 |
   | pod 计费 | 1,148.7 分钟（约 19.1 小时） | — |

   较快一臂结束后，它的那张 GPU 空置约 162 分钟，这部分照样计费，已计入（第 5、6 节）。
6. **资金缺口：** 实时读数（11:12Z）是项目上限剩余 $11.20、余额 $11.20。本轮需要 $57.69（构建上限加训练上限，再加 $1.00 收尾预留），两边各差约 $46.49。按 $5 向上取整，建议上限上调 $50（$1,515 → $1,565）并充值 $50。构建一步本身现在就够钱（第 8 节）。
7. **存储已解决。**
   - 退役 7 个已结束的深度分支对象，清理 7 个代码 bundle，U-FL 未训练 init 迁到开发机。
   - relay 净释放 22.869 GiB，现在已用 17.766 GiB、余量 69.750 GiB。构建后余量 62.228 GiB，高于配对峰值需要的 60.07 GiB，**余 2.157 GiB**。
   - 开发机净释放约 22.40 GiB（与 relay 分开计），现可用 52.45 GiB，本轮写入后剩 50.45 GiB。
   - R 的 init 和两个 final 保留并报告（第 7、12 节）。
8. **四项工程修复都有反例验证：**
   - FFN 分数在算子自己的设备路径上计算，与实际选择逐块核对，不一致即报错；
   - 冒烟检查前释放 GPU 对象，检查失败可在下次尝试只重跑检查；
   - 部分构建可接管、保留原 run id、只构建缺的那一臂，再合法采纳并真实推导正式计划；
   - `--max-price` 按整 pod 计价：单卡 $1.11/h，双卡 $2.22/h。
   测试见第 10 节。

## 1. 三组结构与参数量

| 实验臂 | FFN intermediate | Q heads | KV heads | 每组 query head | 参数量（实际实现） | 相对中央 |
| --- | --- | --- | --- | --- | --- | --- |
| `faa_ffn3200_q24`：更多压缩 FFN，少压缩 attention | 3,200 | 24 | 8 | 3 | 2,028,862,976 | +11,796,480（+0.585%） |
| 中央 baseline：SOB1 `ffn_attention` | 3,840 | 16 | 8 | 2 | 2,017,066,496 | — |
| `faa_ffn4480_q8`：更多压缩 attention，少压缩 FFN | 4,480 | 8 | 8 | 1 | 2,005,270,016 | −11,796,480（−0.585%） |

- **共同保持不变：** 36 个独立参数块、36 层，每块执行一次；hidden_size 2,560；head_dim 128；8 个 KV head；教师的 embedding／tied head、norm、RoPE 以及其他配置。
- **合法性：** 按 SOB1 的规则检查，KV head 和 head_dim 保持不变，query head 数是 KV head 数的整数倍，尺寸不超过教师，且是 128 的倍数。
- **差异的位置：** 差异只出在 q_proj／o_proj（各 ±94,371,840）和 FFN 的 gate／up／down（各 ∓58,982,400）。
- **记录：** [`plans/structures.json`](../../../../logs/stages/stage-1/ffn_attention_allocation/plans/structures.json)，它是 `structures.py --check` 的派生结果。
- **措辞：** 这三组是近似同参数规模，报告保留上面的实际差异，不称为严格等参数。

**每 token 前向 FLOPs（SOB1 口径，打包序列平均上下文 4,096.5）：**

| 结构 | 线性层 | attention 打分 |
| --- | --- | --- |
| 中央 | 3.256 G | 1.208 G |
| Q24 | 3.279 G | 1.812 G |
| Q8 | 3.232 G | 0.604 G |

训练 FLOPs 相对中央：Q24 为 1.084×（不计 attention 时 1.004×），Q8 为 0.916×（不计 attention 时 0.996×）。

## 2. 两份结构／初始化设计

两臂都沿用 SOB1 的教师父（teacher-parent）语义：FFN 和 attention 各自在原始教师上选择，再用同一个 `FrozenMapping`（以根块索引为键）物化回教师。FFN 选择不读被 attention 裁剪过的模型，attention 选择也不读被 FFN 裁剪过的模型。保留的权重直接复制：FFN 的 gate／up 行和 down 列成套选取；attention 的 q_proj 行和 o_proj 列按 head 成组选取，KV head、head_dim 和 GQA 分组保持不变。

设计文件：[`configs/stages/stage-1/ffn_attention_allocation/design.json`](../../../../configs/stages/stage-1/ffn_attention_allocation/design.json)（由 SOB1 的设计派生）和 [`selection.json`](../../../../configs/stages/stage-1/ffn_attention_allocation/selection.json)。

### 2.1 attention：从已记录的完整分数表直接选

- **来源：** packed search 日志 `a_packed_search_20261105_195011/states.jsonl`（sha256 由 SOB1 的 selection 钉住）中的状态 `87ee6206…`，即 `attention.activation_importance_v1` 在未修改教师上的结果，profile 为 `calib.hybrid_d4_rh@v2`。
- **分数：** 它的 `trace.head_scores_per_layer` 记录了每块 32 个 query head 的分数，score = mean_t‖W_o,h a_h(t)‖²。这些分数是 float64，以精确十进制写入。
- **选择规则：** 算子的选择只取决于这张表：每个 KV 组内按分数取 top-k，分数相同按 head 序号小者优先。因此 24 个 head（每组 4 取 3）和 8 个 head（每组 4 取 1）可以由同一张表直接得出。
- **不能用 Q16 名单代替：** Q16 名单是按原索引排序的保留集合，不是完整排名，推不出 Q24 或 Q8 的名单。测试里专门构造了两张 Q16 选择相同、Q24 选择不同的分数表来证明这一点。

**复用前逐项核对，九项全部一致：**

1. 根教师；
2. 父状态是未修改的教师（深度 1，一步）；
3. 算子 id 及当前签名 `1171f3b7…`；
4. 当前统计规格 `4dd0e23a…`；
5. 校准 profile 和 TPI1 钉住的算子配置哈希 `958e14e6…`；
6. packed 前向上下文；
7. 打分位置：388 条样本，213,361 个位置；
8. 执行方式：micro-batch 1，原顺序；
9. 这张表能逐层复现日志的 trace、日志的 artifact 和 SOB1 selection 里的 Q16 名单。

统计代码在日志之后只有 2026-11-11 那次 squash 改动。它并入的正是日志运行时用的 forward_context 路径，日志 trace 里本身就记有 forward_context。

**结果：**

| 臂 | 每组保留 | 保留的写入能量份额（均值／最小） | 最小边际（绝对／相对） | 与 Q16 嵌套 |
| --- | --- | --- | --- | --- |
| Q24 | 3／4 | 0.871／0.822 | 1.25e-4（块 2 组 2，0.28%） | Q16 ⊂ Q24 |
| Q8 | 1／4 | 0.411／0.325 | 5.7e-4（块 7 组 4，0.05%） | Q8 ⊂ Q16 |

两处最小边际都很接近平局，所以构建会话在 GPU 上重测这张表（见 2.3 第 3 步），只有三种选择都与这里一致才继续。

### 2.2 FFN：必须在 GPU 上做一次教师统计

- **没有可复用的完整分数：** packed search 日志只保留 3,072 个保留神经元的名单，SOB1 只保留 3,840 个的名单，两者都是按索引排序的集合，不是排名。TPI1 的统计文件虽有 `ffn_abs_sum`，但对应的校准输入是 `calib.hybrid_d4_rh@v2`（宽度算子的 profile），而 FFN 用的是 `calib.hybrid_d4_base@v2`。输入身份不一致，不能复用。
- **做法：** 在 GPU 上对原始教师跑一次统计 pass，四个尺寸共用（`RetainingStatsCache`）：
  - 3,072：门槛，必须与日志的 FFN 状态 `e2c3cabb…` 逐位一致；
  - 3,840：门槛，必须与 SOB1 的 FFN 子模型 `aac1b7e7…` 逐位一致；
  - 3,200 和 4,480：两个新臂的尺寸。
- **保存分数供以后复用：** 这次 pass 的完整逐神经元分数（36 × 9,728，float64）存为 `records/ffn_scores.safetensors`。构建时还会检查，用这张分数表重新执行选择，能否得到每个尺寸实际保留的集合。

### 2.3 构建驱动、验证流程和预计身份

**构建驱动：** [`build_driver.py`](../../../../scripts/stages/stage-1/ffn_attention_allocation/build_driver.py)，会话类型 `faa_build`，一张 L40S，容器盘 100 GB。它复用 SOB1 phase 1 的工具，并绑定本轮的设计、selection 和 structures。

**执行顺序（教师只加载一次）：**

1. **接管与契约：** 带 `--resume` 时，先接管上一次尝试的证据（目录或归档），再检查契约：设计、selection、structures 都是各自的派生结果，且 attention 表可复用。
2. **FFN：** 一次统计 pass，过两道门槛，得到两臂的 FFN 选择，并保存分数表（见下文"FFN 分数导出"）。
3. **attention 门槛：** 在教师上以 16 个 head 运行算子，子模型必须等于日志状态 `2ccbe236…`。用它重测的分数表做出的 24、16、8 三种选择，必须与 `selection.json` 完全一致，否则停止，不在已记录的分数上继续构建。
4. **每臂构建（只构建还没有持久化的臂）：**
   1. 构造并保存 mapping，再载回；
   2. 物化到教师上，核对几何结构和参数量与 `structures.json` 一致；
   3. 重新载入，前向输出须为有限值；
   4. 做状态评估（仅作诊断）；
   5. 按清单上传 relay，重新下载、复哈希；
   6. 写 init record。只有每个产物都已持久化，它才是 COMPLETE。
5. **释放 GPU：** 教师、学生、统计缓存及其引用全部出作用域，`gc` 后 `torch.cuda.empty_cache()`，再读 `mem_get_info`。空闲显存不足以让 vLLM 按 `gpu_memory_utilization=0.85` 启动时停止，不带着残留对象启动引擎。
6. **vLLM 冒烟检查（每臂单独记录）：** 评测引擎在正式上下文 8,192 下载入模型，greedy 续写两条提示，以确认 3:1 和 1:1 的 GQA 分组能通过 vLLM 的 Qwen3 入口。
   - 结果写在 `<arm>/checks/vllm_smoke.json`，绑定该臂权重和 config 的 sha256、上下文长度、本次尝试的 run id；
   - 判定从测得内容重新推出：返回码 0，且两行都生成了 token、输出有限。记录里没有、也不读取 `ok` 之类的标志位；
   - 引擎子进程不继承训练进程的显存分配设置（`PYTORCH_CUDA_ALLOC_CONF`），用它自己的默认配置。
7. **报告：** 两臂都有 COMPLETE 的 init record 且冒烟检查通过，才是 COMPLETE；产物已持久化但检查没过，状态是 `CHECKS_INCOMPLETE`。

**FFN 分数导出（本轮修复）：** 原先 `select_ffn → cache.retained → ffn_scores → ffn_neuron_importance` 这条链把留在主机上的统计量和 GPU 上的权重混在一起。现在 `ffn_scores` 先用算子自己的 `stats_to(…, model_device(teacher))` 把统计量放到教师权重所在的设备，按算子同一路径逐块计算 `ffn_neuron_importance`，在该设备上做 top-k 选择；随后用这张表重新推出每个尺寸（两道门槛加两臂）的保留集合，与算子实际选出的集合逐块比较，任何一处不同都报错停止（`verify_ffn_scores`），不记一个 False 继续。核验通过后才把 float64 的表搬到 CPU 保存。

**失败后的接续（本轮修复）：**

- **只有检查失败：** 产物已持久化而冒烟检查没过时，下一次尝试 `--resume` 接管这些产物，不重新构建，只对已有产物重新跑冒烟检查；新检查记录写本次尝试的 run id。不能靠改标志位绕过，也不会永远停在失败状态。
- **部分构建：** 第 1 次尝试构建并持久化了 A，B 失败；第 2 次接管 A，只构建 B，再对两臂做检查。A 的 init record 保留第 1 次尝试的 run id，不被覆盖；报告的 `attempt_chain` 记录接管来源。
- **采纳（`inits.py adopt`）：** 被接管的记录只有在其 run id 属于最终报告的 `attempt_chain`、且与该次尝试自己在开发机上的封存副本逐字节相同时才被采纳。证据可以是目录，也可以是接续归档（`.tgz`，解到临时目录读取）。两臂先全部检查，任何一臂不通过就一个都不写；写入用临时文件加原子替换，中途出错会撤销已写的文件，不留下半采纳状态；已采纳的不同记录决不覆盖，相同字节重复采纳是幂等的。

**预计身份：**

- **现在已知：** 几何结构、参数量、checkpoint 尺寸（init bf16 = 2P，final fp32 = 4P，保存点 = 4P + 8T）、两臂 attention head 名单（及其 sha256）、FFN 门槛的目标摘要。
- **构建前未知：** FFN 保留集合和权重哈希。这些字段在预计计划里一律是 null，不填虚构哈希，也不用占位符。正式发行检查不接受任何 null 身份（第 3 节）。

**构建后的路径：**

1. `inits.py adopt --run-id <最终构建 run> [--evidence <目录或归档>]`：每臂的 init record 和冒烟检查记录只有通过 `record_problems`（全部门槛、head 名单、冒烟检查、产物已持久化）和上面的来源核验，才会被采纳到 `logs/.../inits/<arm>/`。
2. `depth_merge/plan.py --arm <arm> --init-record <已采纳记录> --write`：生成正式计划。
3. `plans.py formal-check`：确认正式计划与预计计划只在初始化身份上不同，并且没有任何 null 身份。

## 3. 两份训练计划（预计计划）及与中央的差异

- **预计计划：** [`plans/expected/training_plan_faa_ffn3200_q24.json`](../../../../logs/stages/stage-1/ffn_attention_allocation/plans/expected/training_plan_faa_ffn3200_q24.json)、[`…_faa_ffn4480_q8.json`](../../../../logs/stages/stage-1/ffn_attention_allocation/plans/expected/training_plan_faa_ffn4480_q8.json)，均标为 `status: EXPECTED`。它们由 DMR1 自己的派生函数生成（`depth_merge.plan.derive(..., expected=True)`），来源计划是 SOB1 的 FFN+attention 计划（设计里 `training.source_plan` 钉住其 sha256），每臂一个单元。
- **逐项比较：** [`results/faa_plan_diff.json`](../../../../logs/stages/stage-1/ffn_attention_allocation/results/faa_plan_diff.json)。

**每个单元与 `ffn_attention-s20260726` 比较 208 个叶子，有差异的只有：**

- `unit`、`arm`：单元名和臂名；
- `config.run_name`：由单元名派生；
- `config.student_path`、`config.out_dir`：pod 上的输出路径；
- `config.lineage.initialization.*`、`initialization.*`：初始化身份（预计计划里为 null）；
- `bytes.*`：由本臂参数量派生的 checkpoint 尺寸。

**计划层面有差异的字段，均有声明的理由：** schema、study、arm、status、来源、设计哈希、init_record、unit_order、pod／relay 根路径、派生检查、单 seed 规则。

**必须相同、实际也相同的：** seed_order、units_dir、durability、evaluation_protocol、checkpoint_policy；配置里其余所有字段，包括 loss、optim、schedule、batch、seed、data_dir、packing、block_len、dtype、可训练模式、checkpoint 和间隔；lineage 中初始化之外的所有字段；effective_schedule、data、evaluations、kind。

**相同的恢复预算：** 按相同步数、数据和配方定义。

- 训练量：9,701 步 = 3 个 epoch × 6,467 条 8,192 token 的打包序列；批大小 2，micro-batch 1，梯度累积 2。
- loss：0.25 CE + 1.0 KD，温度 1.0，assistant 范围，Top-200 + tail。
- 优化：AdamW，lr 5e-5，485 步 warmup，余弦衰减到 0.1。
- 其余：seed 20260726；同一数据包、读取顺序、顺序 packing 加截断、普通因果注意力；冻结规则相同（embedding 冻结）。
- 不为凑相同耗时或美元费用而改变步数。

测试里有变异检查：改 lr、改 checkpoint_policy 或改步数，比较都会拒绝。

## 4. 中央 baseline 封存结果复用清单与核对结果

结果：**REUSABLE**，无实质不兼容（[`results/central_reuse.json`](../../../../logs/stages/stage-1/ffn_attention_allocation/results/central_reuse.json)，`baseline.py`）。

| 核对项 | 结果 |
| --- | --- |
| 训练计划 | SOB1 `training_plan_ffn_attention.json` 的字节即设计钉住的 sha256；两份预计计划只在已声明的叶子上与中央单元不同 |
| 会话与模型身份 | `sob1_train_ffn_attention_20261124_033254` 收尾 COMPLETE；final 已核验，`model.safetensors` 为 `589acf286481f495…` |
| 权重字节 | relay 副本 2026-11-26 迁回开发机；开发机副本 2026-12-06 按维护者决定为腾磁盘退役（墓碑 `devbox_20261206_sob1_ffn_attention_s20260726_final`），身份保留。比较只读封存评测集 |
| 思考模式评测集 | 按自身文件复核完整：覆盖每个登记单元、生成记录、协议摘要，正式报告由当前打分器重新打分；绑定 final `589acf28…`；协议哈希 `2db89a25…` |
| 非思考模式评测集 | 同上；协议哈希 `af020e83…` |
| 新臂将绑定的协议 | FAA 设计下两种模式的协议哈希与上面完全一致：同一解码文件、上下文 8,192、系统消息、退化检查间隔、模板、tokenizer、任务文件 |
| 分析口径 | 570 个主项的 sha256 相同，558 个独立组文件相同 |
| 环境 | 中央评测用 vLLM 0.27.1，与当前链路相同；镜像 `runpod/pytorch:1.1.0-cu1300-torch291-ubuntu2404`。自中央会话 commit `614e7e60` 以来，评测路径改了 3 个文件：读 config 前先注册自定义模型族（stock Qwen3 与之前完全相同），以及 SOB1 的 `bind()`（不涉及协议字段）。当前打分器重新打分，两套评测集均完整 |

中央单元不重训，也不重新生成评测。

## 5. 双 L40S 并行方案

**会话：** `faa_train`，pair kind，一个 pod 上两张 L40S，容器盘 200 GB。

- 由 `depth_merge.pair_driver` 为每臂各起一个**独立的单 GPU 训练进程**（`depth_merge.train_driver`，用 `CUDA_VISIBLE_DEVICES` 绑定 GPU 0 或 GPU 1）。
- 两臂都 READY 之后，由起跑 barrier 同时放行：不是 DDP，也不是一臂跑完再跑另一臂。
- 如果一臂在 READY 前就结束，或者最后一臂在第一臂 READY 后 20 分钟内还没到，两臂一起中止，不让任何一臂单独开训。

**每臂独立的部分：** 模型、优化器、单元、输出目录（`/workspace/ffn_attention_allocation/units/<unit>/train`）、训练日志、save point、恢复身份（`resume_identity.json`）、final（relay 上 `durable/stage1_ffn_attention_allocation/<arm>/<unit>/final/…`）以及评测绑定（每套评测集绑定本臂 final 的 sha256）。

**共享的部分：** 教师下载、数据包、环境和评测题组。训练状态不共享。所有 relay 写操作（上传、核验、交接、删除，以及 final 的上传）都在 pod 级锁下进行，任何时刻最多只有一个过渡中的 save point。

**完成与失败：**

- 一臂完成不代表整轮完成：会话要等两个子进程都结束才收尾，`pair.json` 记录每臂的结果。
- 一臂失败，另一臂继续训练；失败臂已经持久化的保存点和 final 保留，pod 不会因此提前拆除。
- 收尾沿用已修好的双路路径，读 `pair.json` 和每臂的 `report.json`。

**合法接续（仅用于故障恢复）：** `stage-resume --kind faa_train --arm <arm>` 打包这一臂自己的证据，manifest 写明本臂和本臂计划的 sha256。之后以 `--arm` 发行单臂会话（单张 L40S，150 GB），只从这一臂自己最后一个已核验的保存点接续。

- pod 驱动会拒绝另一臂的归档，也会拒绝在中央计划下做出的归档。测试覆盖了这三种情况。
- 单臂会话只接续 pair 已经放行过的那一臂（`session.single_arm_problems`），所以不改变"两个新模型首次同时训练"的安排。

**命令：** `readiness.py commands` 依次列出：

- 构建：授权 → 发行 → session commit 与 bundle → 启动 → 收尾；
- 采纳 init 与正式计划：采纳 → 正式计划 → formal-check；
- 配对训练：实时报价 → 授权 → 发行 → 启动（`--gpu-count 2 --disk-gb 200`）→ 收尾；
- 单臂接续。

每一步都写明了它的门槛。pod 端的 setup 新增 `stage1_ffn_attention_allocation` 分支，在 pod 自己的 checkout 上重新推导授权所绑定的记录。

**启动价格（本轮修复）：** 启动器的 `--max-price` 是整个 pod 的小时价，不是每卡价。命令现在按卡数生成：单卡构建和单臂接续 `--max-price 1.11`，双卡配对 `--max-price 2.22`（两卡合计）；提案里同样写明 `max_price_per_pod_hour`。测试把生成的命令交给启动器自己的参数解析器，跑授权的价格检查（`the_gpu_and_price_are_the_grants`：pod 价 ≤ 授权的每卡价 × 卡数），并核对按该价格和磁盘算出的 all-in 等于提案的上限；旧命令让配对按单卡价 $1.11 启动：这个出价低于两卡 pod 的价格，取不到 pod，按它算出的 all-in 也只有提案上限的约一半；测试对这一点有单独断言。一个 pod 两张 L40S、每卡一臂、两模型同时训练的安排不变。

## 6. 显存、耗时与双路会话核算

**估算依据：** 中央臂在 L40S 上的实测会话（同为 36 块、同一配方和链路），按每臂结构缩放。显存从中央实测峰值分解推算，耗时按训练 FLOPs 比例缩放。没有照抄 FL 的显存、磁盘峰值、速度或费用常数，只沿用它的执行机制：barrier、relay 锁、setup ×1.2、假设 5% 的步速变慢（FL 双路实测为 0.3–0.7%）。

**中央臂实测：**

- 每步 5.682 秒（全口径，中位数 5.52 秒），训练 918.7 分钟；
- 评测：思考模式 72.5 分钟，非思考模式 8.8 分钟；
- final 复制 1.07 分钟，save point 复制最长 4.55 分钟；
- 显存探针：峰值已分配 40.49 GiB，峰值保留 42.89 GiB，设备共 44.39 GiB，最少空闲 0.99 GiB。

**每臂估计（单卡）：**

| 臂 | 每步秒数（预计／上界） | 训练分钟（预计／上界） | 峰值保留显存（预计／保守） | 余量（预计／保守） |
| --- | --- | --- | --- | --- |
| Q24 | 6.16／7.08 | 996／1,145 | 43.06／45.30 GiB | 1.33／−0.91 GiB |
| Q8 | 5.20／6.51 | 842／1,052 | 42.71／43.46 GiB | 1.68／0.93 GiB |

- **保守估计的含义：** 把中央实测峰值中"工作余量"那一部分（logit 分块、单块重算）按 FFN 宽度和 query 宽度中较大的比例放大。这是上界估计，因为其中的 logit 分块不随这两项增长。
- **Q24 的风险：** Q24 的保守估计超出显存，存在真实的 OOM 风险。每个单元的前 4 个优化步会实测显存。
- **预先登记的执行设置（本轮按简报加入）：** 两臂训练进程一致设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，登记在 [`execution.json`](../../../../configs/stages/stage-1/ffn_attention_allocation/execution.json)，由 `depth_merge/plan.py` 的 `EXECUTION_BY_ARM` 带入两份计划的 `execution` 字段，只作用于训练进程（`train_driver.trainer_env`）。
  - 它是执行设置：不进入单元 config 及其哈希，配方、有效批大小、序列长度、步数都不变；计划差异表里它是一项有声明理由的计划级差异；
  - 环境支持：本项目 V2-D、V3-MSE-R、FL、FL-Next 的 L40S 会话都用同一 PyTorch 镜像跑过这个设置；
  - 不声称它与中央臂逐位一致，也不把它当作显存保证；它只减少碎片，Q24 的保守估计仍可能 OOM；
  - vLLM 评测和冒烟检查的子进程不继承它，用引擎自己的配置。
- **OOM 时的处理：** 按设计里的 `training.memory.on_oom` 走：在已登记的 `expandable_segments` 之后，再减小 `kd_chunk`，作为偏差记录。决不缩短序列、换注意力或改有效批大小；只有这些都失败且实测 OOM，才向维护者提议换 80 GB 卡。本轮不改用 A100。

**双路会话（预计，不含界限系数）：**

| 部分 | Q24 | Q8 |
| --- | --- | --- |
| setup（pod 创建到 SETUP_DONE，两臂共用） | 5.9 | 5.9 |
| 开训前准备 ×1.2 | 0.8 | 0.8 |
| barrier 等待 | 2.0 | 2.0 |
| 训练 ×1.05（含验证和保存点轮转） | 1,045.7 | 883.6 |
| final 持久化（含锁等待） | 2.7 | 2.7 |
| 评测：思考／非思考模式 | 72.5／8.8 | 72.5／8.8 |
| 该臂合计（setup 之后） | 1,132.5 | 970.4 |

单位均为分钟。

- **pod 计费：** 计到较慢的一臂（Q24）结束，再加约 10 分钟收尾，共 1,148.7 分钟。较快一臂的 GPU 空置约 162.1 分钟（约 $3.00），照样计费，已计入预计费用 $43.03（$2.22/h 加 200 GB 容器盘）。
- **上限：** 按 FL 的 attempt 规则：开训前和评测各取 1.5 倍；训练窗口为需要量的 1.15 倍，再扣除假设的变慢；barrier 余量 25 分钟；relay 串行余量 6.66 分钟。由此得到驱动 1,342.3 分钟、单元截止 19.09 小时、硬终止 1,461 分钟，all-in $54.79。

**构建与交接：** 一张 L40S，预计计费 46.8 分钟，$0.88；驱动上限 46.3 分钟（预计 30.9 分钟 × 1.5），all-in 上限 $1.91。

- 依据是 SOB1 的 FFN+attention 构建实测：FFN 两个尺寸共 211.2 秒，日志里一次 FFN pass 185.3 秒，状态评估 212.3 秒，relay 上传与核验 55.7 秒。
- 外加假设项：输入与契约 2 分钟，vLLM 冒烟检查每臂 5 分钟。

**失败接续所需的额度与存储余量（本轮更正）：**

上一版写"预计 $43.03 与上限 $54.79 之间的 $11.76，足以覆盖一次中途单臂接续的预计花费"，这个说法不对：发行看的是该次尝试需要的**上限**，不是它的预计花费；而且剩余额度取决于此前各次尝试的**实际**累计支出，不是预计值。更正后的口径（[`results/faa_quote.json :: train.failure_resume`](../../../../logs/stages/stage-1/ffn_attention_allocation/results/faa_quote.json)）：

- **每次接续需要的上限：** 用单臂规则（`attempt_budget.bounds` 加从保存点起剩余步数的 `training_need_minutes`，乘训练界限系数）算驱动分钟，再按单臂启动的实际计价（一张 L40S $1.11/h，加 150 GB 容器盘，含 setup 与收尾）得出 all-in 上限。预计花费同样含磁盘费用。

  | 接续 | 驱动上限（分钟） | 需要的上限 | 其中磁盘 | 预计花费（含磁盘） |
  | --- | --- | --- | --- | --- |
  | Q24，从第 4,416 步 | 789.2 | $16.62 | $0.30 | $12.65 |
  | Q24，从第 8,832 步 | 267.8 | $6.30 | $0.11 | $4.11 |
  | Q8，从第 4,416 步 | 692.3 | $14.70 | $0.27 | $11.06 |
  | Q8，从第 8,832 步 | 251.8 | $5.99 | $0.11 | $3.85 |

  从头单臂重跑：上限 Q24 $26.93、Q8 $23.42，预计 $21.19、$18.28。

- **能否发行：** 只有当需要的上限 ≤ min（该类型累计上限减去此前所有尝试的实际支出，项目上限剩余减 $1.00 预留，余额减预留）时才发行（`attempt_budget.available_cap`），以发行时的实时读数为准；否则不发行，由维护者决定。
- **两个示例（只看累计上限这一项）：**
  - 配对会话恰好花了预计的 $43.03：剩 $11.75。从第 8,832 步接续（$6.30／$5.99）可以发行；从第 4,416 步接续（$16.62／$14.70）不能。
  - 配对会话花到上限 $54.79：剩 $0，任何接续都不能发行。
- **存储：** 单臂接续会话 150 GB 容器盘，推导峰值 88.3 GB。relay 上本臂的轮转需求不超过 pair 的需求。

## 7. 存储：清理结果、实时容量与各阶段峰值

**本轮已完成（维护者 2026-12-23 决定，$0，无 pod、无 volume、未购买存储）：** 先退役，再做有依据的缓存清理，读实时容量后 relay 仍不足，于是把 U-FL 未训练 init 迁到开发机。决定和结果写在 [`logs/maintenance/decisions.md`](../../../../logs/maintenance/decisions.md) 的 2026-12-23 条目。

**1. 退役（[`depth_retirement_20261223.json`](../../../../logs/maintenance/storage/depth_retirement_20261223.json)，工具 `retire_depth_branches.py`）**

删除前逐个核对了四项：
- **清单与身份：** 权重 sha256 与封存记录一致；
- **完成状态：** 所在会话均为 COMPLETE；
- **物理对象：** relay 上每个 LFS 对象只有这一条路径引用；开发机上每个 inode 只有一个链接；
- **实际消费者：** 只剩设计记录里的身份引用和已完成的工具步骤，没有任何读取这些权重字节的启动器、setup 或代码。

删除前后各重新推导一次五个深度结果：四个逐字节一致，`v3_mse_result` 只差后来加入的 trajectory 簿记字段，没有评分数字变化。每个对象都先写墓碑再删字节，删除后读回确认不存在。

| 位置 | 退役对象 | 权重 sha256 | 大小 |
| --- | --- | --- | --- |
| relay | R-FL-Next final（seed 20260726） | `3ebf4979…` | 8,015,427,400 B |
| relay | U-FL-Next final（seed 20260726） | `b152b15e…` | 8,015,427,400 B |
| relay | R-FL 未训练 init | `e5f9947a…` | 4,007,722,928 B |
| 开发机 | U-FL-Merge 未训练 init | `0cb46f99…` | 4,007,722,928 B |
| 开发机 | U-FL-Merge final（seed 20260726） | `0a14ff10…` | 8,015,427,400 B |
| 开发机 | V3-MSE-R final（seed 20260726） | `8eef0301…` | 8,015,427,400 B |
| 开发机 | R-FL final（seed 20260726） | `30cf7115…` | 8,015,427,400 B |

**2. 有依据的缓存清理：** relay 上 7 个会话代码 bundle，它们的 commit 都已在远端，按 2026-11-26 的既有规则退役（[`relay_bundle_tombstones_20261223.json`](../../../../logs/maintenance/inventories/relay_bundle_tombstones_20261223.json)），共 508,920,023 B。commit 不在任何已推送 ref 上的 20 个 bundle 保留。开发机没有找到可以有依据删除的缓存：硬链接目录只有一份物理副本；HF 缓存、教师、A-MIX 数据包、校准输入和 wheelhouse 都是 FAA 或离线读取方要用的。

**3. U-FL 未训练 init 迁到开发机（[`relocation_ufl_init_20261223.json`](../../../../logs/maintenance/storage/relocation_ufl_init_20261223.json)）：** 前两步之后读实时容量（11:06Z），配对峰值仍缺 1.578 GiB，于是按简报执行迁移。
- **物理对象：** U-FL 和 U-FL-Next 的循环 init record 指向 relay 上同一个 LFS 对象 `22dffb40…`，只迁这一个对象，基线本身不删。
- **核验：** 权重和原 config 逐文件复哈希，与封存记录一致；按结构读回为 Qwen3、16 块、2,003,851,776 个 BF16 参数。
- **登记与身份链：** 登记到保留记录 [`init_depth_uniform_fl.json`](../../../../logs/stages/stage-1/depth_margin_selection/storage/init_depth_uniform_fl.json)。身份链按 sha256 钉住 selection 的记录与检查（映射：保留的 16 个教师块）、U-FL 和 U-FL-Next 的循环 init record 与循环配置。
- **移除：** 上述完成后才移除 relay 副本（墓碑 `relay_20261223_ufl_init_copy_22dffb40546cfe5f`，4,007,724,076 B）。
- **以后要用：** 以后的 pod 需要它时，从开发机重新上传，并经新的下载核验。

**保留、未动：**
- U-FL 基线的未训练 init 和两个 seed 的 final（`ae09d277…`、`a8dac0ac…`）；
- R 的未训练 init（`f7bff85a…`）和两个 final（`e8b05426…`、`c3e85848…`），保留原因见第 12 节；
- 所有生成、逐题评分、评测集、配置、身份、训练与收尾记录、费用账本和墓碑；
- FAA 需要的教师、数据、校准输入和环境。

开发机上除这六个模型外，已经没有其他已结束深度模型的权重。

**释放量（relay 与开发机分开计，不相加）：**

| | relay（LFS 唯一对象之和，计费口径） | 开发机（inode 已分配块） |
| --- | --- | --- |
| 退役 | 20,038,577,728 B（18.662 GiB；二分探测的余量 +20,031,995,904 B） | 28,054,028,288 B（26.127 GiB；登记载荷 28,054,005,128 B，单链接 inode） |
| bundle 清理 | 508,920,023 B | — |
| U-FL init 迁移 | 4,007,724,076 B 移出 | 4,007,724,076 B 移入 |
| 净释放 | 24,555,221,827 B（22.869 GiB） | 约 24,046,304,212 B（22.395 GiB） |

开发机与另一个项目共用文件系统，df 的变化同时受对方影响：退役前后 df 增加 25,335,205,888 B，比本项目释放的已分配块少。上表按本项目自己的 inode 计，不以 df 差值冒充。

**实时读数（只读）：**

| 时间（UTC） | relay 已用／余量 | 开发机可用 |
| --- | --- | --- |
| 10:52 退役前 | 40.634／46.891 GiB | 24.45 GiB |
| 10:56 退役后 | 21.972／65.547 GiB | 48.05 GiB |
| 11:06 bundle 清理后 | 21.498／66.016 GiB | 56.56 GiB（另一项目也有变动） |
| 11:13 迁移后 | **17.766／69.750 GiB**（容量 87.516 GiB） | **52.45 GiB** |

每个对象按 sha256 只计一次。完整记录见 [`results/faa_storage.json`](../../../../logs/stages/stage-1/ffn_attention_allocation/results/faa_storage.json) 和 [`results/faa_quote.json :: storage`](../../../../logs/stages/stage-1/ffn_attention_allocation/results/faa_quote.json)。

**FAA 各阶段峰值（按 11:13Z 的读数）：**

| 阶段 | relay | 开发机可用 |
| --- | --- | --- |
| 1. 构建：两个 bf16 init 和 mapping，加 1 GiB 余量，共 9,150,396,416 B | 之后余量 62.228 GiB | 收尾证据（含 FFN 分数表）+0.5 GiB，剩 51.95 GiB |
| 2. 配对训练峰值：锁下两臂各一个已结算的保存点，加一次最大的上传，再加 1 GiB 余量，共 60.07 GiB（无锁需 80.59 GiB） | **余 2.157 GiB，可行** | 收尾证据和两种模式评测集 +1.5 GiB，剩 50.45 GiB |
| 3. 配对收尾后：两个 init、两个 fp32 final（placement: relay），保存点已删除 | 已用 40.316 GiB | — |

开发机每一步之后都保住 2 GiB 预留。

**容器盘（pair pod）：** 按 FL 的方法用本轮尺寸推导，峰值 147.1 GB，登记 200 GB，余量 52.9 GB。
- 两臂共用 28.64 GB：镜像和环境 20 GB（唯一一项估计值，从未在 pod 上实测），加教师权重、A-MIX 数据包和评测题组；
- 每臂：init，加两个轮转中的保存点，加核验下载时最大的单个文件（AdamW 状态 8T）。Q24 为 59.65 GB，Q8 为 58.84 GB；
- 单臂接续 150 GB，峰值 88.3 GB。

**本轮产物的归档：**
- 两个 init 和两个 final 留在 relay（final 的 placement 为 relay）；
- 证据和两种模式的评测集回到开发机：`~/aad-artifacts/stage1_ffn_attention_allocation/<run>/store` 和 `logs/.../runs/<run>/`；
- FFN 完整分数表随构建证据一起回到开发机。

**说明：** relay 余量 2.157 GiB 是推导值，配对会话启动时 `relay_room` 门槛会在正式计划上按实时读数重新核算。

## 8. 报价、提案与资金缺口

**提案：**

- [`plans/proposal_faa_build.json`](../../../../logs/stages/stage-1/ffn_attention_allocation/plans/proposal_faa_build.json)：上限 $1.9078，预计 $0.88，一张 L40S，pod 价封顶 $1.11/h，100 GB；
- [`plans/proposal_faa_train.json`](../../../../logs/stages/stage-1/ffn_attention_allocation/plans/proposal_faa_train.json)：累计上限也是单次上限 $54.7861，预计 $43.03，两张 L40S（一个 pod），pod 价封顶 $2.22/h，200 GB。
  - `per_arm` 写明每臂单独尝试的 attempt 规则、上限（Q24 $26.93、Q8 $23.42）、pod 价 $1.11/h，以及从头单臂尝试的预计花费（含 150 GB 磁盘：$21.19、$18.28）；
  - `terms.failure_resume` 给出从保存点接续的上限和发行条件（第 6 节）。

两份都是 `decision: PENDING`，不授权任何事项；收尾预留各 $1.00，放在上限之外。

**实时读数（2026-12-23T11:12Z，只读）：**

- provider 已计费 $1,503.80；已承诺 $1,503.80；
- 项目上限 $1,515.00，剩余 $11.20；余额 $11.20；
- 没有 pod，没有 volume。

L40S：09:29Z 读到列表价 $1.09/h、库存 Low；11:13Z 的读取中 L40S 未列出。这只是提示：同一台机器上的两张卡，以创建时 provider 的实际答复为准，采购窗口为 144 次 × 300 秒，期间 $0。

**资金需求与缺口：**

| 项目 | 金额 |
| --- | --- |
| 本轮需要（构建上限 $1.91 + 训练上限 $54.79 + $1.00 预留） | $57.69 |
| 预计花费 | $43.91 |
| 相对项目上限剩余的缺口 | $46.49 |
| 相对余额的缺口 | $46.49 |

建议（按 $5 向上取整）：项目上限上调 $50（$1,515 → $1,565），充值 $50。历史 kind 的剩余额度不自动转入本轮。

构建一步（$1.91 + $1.00）现在就在剩余额度和余额之内（`launch.py budget --kind faa_build` 显示 fundable）。配对训练需要先充值并上调上限。

## 9. 预先登记的分析范围

[`design.json :: analysis`](../../../../configs/stages/stage-1/ffn_attention_allocation/design.json)

**比较：** 两种模式分开报告。

- Q24 − 中央；
- Q8 − 中央；
- Q24 − Q8：两个新臂直接比较，训练前登记。

所有比较都在同一 seed 20260726 下对同一题目配对。

**主要比较与多重比较：**

- 第 1 族（主要）：思考模式、静态流体核心 570 项，三对比较；Holm 校正，族错误率 0.05，m 固定为 3。
- 第 2 族（关键次要）：非思考模式三对，同样 Holm，m = 3。沿用 SOB1 的串行守门：只有第 1 族三对全部拒绝时才检验第 2 族，否则第 2 族只报告差值和区间。

**统计量：**

- 检验：按 558 个独立组做双侧配对 sign-flip 检验，B = 100,000，`default_rng(20261119)`；
- 效应区间：percentile 95% 组 bootstrap，10,000 次重抽，`default_rng(20261120)`；
- 用的是 SOB1 的协议，在单 seed 下的形式。

**判定：**

- 只有三臂的记录在该模式下覆盖全部 570 项时，才给出正式判定。
- 判定结果是 X_BETTER、Y_BETTER 或 NOT_DISTINGUISHED。没有可分辨差异就写"本设计下无可分辨差异"，决不写成相等、等效或稳定。

**适用范围：**

- 单 seed；
- eval-set-1 是 development-exposed；
- 区间在固定 checkpoint 上对题目抽样，不反映训练随机性；
- 参数量是近似同规模（±0.585%），不是严格等参数；
- 差异来自整套分配（FFN 宽度和 query head 一起变），两者没有分开。

**主要判断与诊断：**

- 主要判断来自完整恢复后的正式推理评测。
- 同时报告：每个推理轴的结果；终止方式（自然终止、重复／退化终止、达到上下文上限，后者的长度为右删失）；生成 token 数；实际运行成本，包括每步秒数、显存峰值、FLOPs、分钟数和每臂分摊费用。
- 验证损失只作过程诊断。不根据中途走势更换结构、修改配方或加早停门槛。

## 10. 已完成的 $0 验证，以及仍需真实构建或 GPU 的事项

**本版新增的反例验证（`test_faa.py`）：**

- **FFN 分数导出走真实调用链：** 在一个很小的 Qwen3 上调用 `select_ffn`，用真实 FFN 算子（`ffn.activation_importance_v0.apply`，经 `ctx.cached_stats` 收集到本轮的 `RetainingStatsCache`），走 `cache.retained → ffn_scores → ffn_neuron_importance → 核验 → 保存` 整条链。
  - 只替换会话管道（`fixed_spec`、`run_step` 的固定路径）；
  - 断言统计量经算子的 `stats_to` 放到了教师所在设备；
  - 保存的 float64 表在 CPU 上能复现每个尺寸的保留集合；
  - 篡改任一保留集合时，`verify_ffn_scores` 报错停止。
  - 开发机没有 GPU，CUDA 上的这条路径仍列在下面待验证。
- **冒烟检查判定：** 记录里写 `ok: True` 但实际 0 个 token 时判失败（不读标志位）。返回码非 0、输出非有限、权重哈希不符、上下文不是 8,192、记录缺失，也都判失败。
- **显存与引擎环境：** 释放后空闲显存不足时拒绝启动引擎；引擎子进程的环境不带 `PYTORCH_CUDA_ALLOC_CONF`。
- **部分构建反例**（目录与归档两种接续方式各跑一遍）：
  - 第 1 次尝试持久化 A 后失败，报告为 FAILED，B 不存在；
  - 第 2 次 `--resume` 接管，只构建 B，A 不重建；释放 GPU 在冒烟检查之前；
  - 报告为 COMPLETE，`attempt_chain` 等于第 1 次的 run id；A 的 init record 保留第 1 次的 run id；
  - 以第 1 次的封存副本核验来源后合法采纳；
  - 在临时仓库根里用真实 `depth_merge.plan.derive` 推导两份正式计划，`formal_problems` 为空，计划绑定的权重哈希就是被采纳记录的。
- **采纳的原子性与来源：**
  - 没有第 1 次的封存副本时，什么都不采纳；
  - 封存副本内容不同时拒绝；
  - 第二臂检查不过时，第一臂也不会留下；
  - 修正后两臂一起采纳；同样字节再采纳是幂等的；
  - 已采纳的不同记录不会被覆盖。
- **只有检查失败时：** 第 1 次构建完成但冒烟检查失败，状态为 `CHECKS_INCOMPLETE`；第 2 次不构建任何一臂，只对两臂重跑检查，新检查记录写第 2 次的 run id。
- **启动价格：** 构建、配对、单臂接续三条生成的命令交给启动器自己的参数解析器，得到 (1, $1.11)、(2, $2.22)、(1, $1.11)。授权的价格检查通过；按该价格和磁盘算出的 all-in 等于提案上限；按单卡价启动配对时 all-in 不到上限的 0.6 倍。
- **执行设置：** 两臂计划的 `trainer_env` 相同，都是 `expandable_segments:True`；单元 config 里没有它；计划差异表里它有声明理由。
- **接续费用：** 每个示例都含磁盘费用；上限大于预计；"能否发行"与"上限 ≤ 剩余"一致；配对花到上限时一个都不能发行。
- **U-FL init 迁移对象**（`test_relay_storage_tools.py`）：它就是 U-FL 和 U-FL-Next 记录共同指向的那一个 relay 对象；身份链的每个文件按 sha256 复核。

**测试结果：**

| 测试 | 结果 |
| --- | --- |
| `test_faa.py` | 46 passed（第一版 30 个，部分按新的记录形式改写） |
| `test_relay_storage_tools.py` | 12 passed |
| `depth_merge` 测试（`plan.py` 有改动） | 73 passed |
| `depth_recurrence` 测试 | 328 passed；退役和迁移之后又重跑了读存储记录的 3 个文件，119 passed |
| `tests/docs`、`tests/architecture`、`scripts/maintenance/migration/tests`（文档、状态、预算、日志、登记表、墓碑与信息架构；登记表重建之后） | 538 passed，4 failed |

4 个失败都早于本轮，且已有记录：
- `test_owner_index_readiness` 1 个、`test_info_architecture_v2` 2 个：第一版已在 HEAD 的独立 worktree 里复现；
- `test_artifact_registry_identities::test_every_logical_artifact_survives_deletion_of_its_bytes`：36 行 Stage-0 登记条目缺少 `materialization`。HEAD 的登记表里是同样的 36 行，`V3_MSE_FL_PHASE_B_STORAGE.md` 也已记录。

本轮没有扩展去修这些历史问题。核心全量测试按要求没有重跑。

**存储操作本身的读回：**
- 7 个退役对象删除后读回均不存在；五个深度结果删除后重新推导，与删除前一致；
- 7 个 bundle 读回不存在；
- U-FL init 的 relay 路径读回为 0，开发机副本复哈希一致；
- 墓碑共 8 条，加 7 个 bundle 墓碑；登记表已用 `--hash --relay` 重建。

**第一版已有的验证（仍然有效）：** 真实参数量；九项身份核对和 Q16 复现；Q16 名单推不出 Q24；身份被改动时拒绝复用；设计和分析口径；预计计划是派生结果且只在声明的叶子上不同；改配方被拒绝；正式计划只能在初始化身份上不同；中央 baseline 可复用；3:1 与 1:1 GQA 在小 Qwen3 上的 mapping、重新载入和一个优化步；init record 每道门槛的变异拒绝；attention 门槛的近平局翻转与摘要不符；persist 只在清单核验后写入；pair kind 的登记、命令和门槛；构建的真实 issue 入口；配对 issue 在预计计划下被拒绝；配对 artifact 分别绑定两臂；接续归档的隔离；报价算术和 relay 缺口；就绪检查。

**仍需真实构建或 GPU 验证（不以替身结果冒充）：**

1. FFN 统计 pass 及 3,072／3,840 两道门槛的逐位一致，以及 CUDA 上 `stats_to` 设备路径的分数表核验（开发机只验证了 CPU 上的同一调用链）；
2. 用重测的 attention 分数表做出的 24／16／8 三种选择与记录一致，16 head 子模型摘要 `2ccbe236…` 一致（关系到第 2.1 节的两处近平局）；
3. 两个真实 init 的几何结构、参数量、重新载入后的有限前向；
4. vLLM 在正式上下文下能否载入 3:1 和 1:1 GQA 并生成（vLLM 没有装在开发机上），以及释放教师和学生后，空闲显存是否足够让引擎按 0.85 启动；
5. 两臂在 L40S 上的实测显存（训练进程带 `expandable_segments`），尤其是 Q24 的保守估计超过容量；
6. 真实步速、配对争用、评测时长，以及容器盘与 relay 的实测峰值；
7. pair_driver 在本轮两臂上的实际放行、单臂失败和配对收尾行为。机制已由 FL 轮实跑过，本轮只在 $0 下做了绑定检查。

## 11. 风险

- **显存：** Q24 预计余量 1.33 GiB，保守估计 −0.91 GiB；中央臂实测最少空闲 0.99 GiB。OOM 处理见第 6 节。
- **选择近平局：** Q24 最小相对边际 0.28%，Q8 为 0.05%。重测不一致时构建会停止，交维护者决定。
- **库存：** 需要同一台机器上的两张 L40S，库存显示 Low，可能等待较久。采购期间 $0，不改用 A100。
- **存储：** relay 在配对峰值时只余 2.157 GiB（推导值）。启动时的 `relay_room` 门槛按实时读数重算；若届时 relay 被其他用途占用，配对会话不会启动。

## 12. 待审核事项

1. 训练计划：两份预计计划及第 3 节的逐项差异（新增的计划级差异只有执行设置 `execution`），以及构建后补入真实身份并复核差异的路径。
2. 初始化：第 2 节的做法，即 attention 复用完整分数表加 GPU 重测门槛，FFN 在 GPU 上统计；本版的 FFN 设备路径、显存释放、可重跑的冒烟检查和部分构建接管；以及构建会话 `faa_build` 的授权（$1.91 上限，现有资金够）。
3. 并行资源：一个 pod 两张 L40S、容器盘 200 GB、barrier 和 relay 锁、单臂接续规则、按整 pod 计价的 `--max-price`（第 5 节）。
4. 显存执行设置：两臂训练进程的 `expandable_segments` 已按简报预先登记（第 6 节）。
5. 报价与资金：训练上限 $54.79、预计 $43.03；更正后的接续发行规则（第 6 节）；建议项目上限 +$50（到 $1,565）并充值 $50。
6. 存储：已按决定完成（第 7 节），无需再选。
7. **R 的权重（需要维护者确认）：** R 的未训练 init（`f7bff85a…`）和两个 final（`e8b05426…`、`c3e85848…`）本轮保留，没有退役，原因如下：
   - AGENTS.md 4.3 写明，同教师、同 36 → 16 设定的工作复用 R 已登记的未训练 init。这是契约里写明的权重消费者；
   - 4.3 引用的深度 baseline 记录（`configs/stages/stage-1/depth_initialization_baseline.json`）把两个 final 写成保留的锚点。该记录被冻结的设计和授权按 sha256 钉住；
   - 退役它们需要同时改动这份记录和契约，属于维护者的决定。若维护者决定退役，可按本轮的同一工具和流程执行：开发机上共 18.66 GiB，均为单链接 inode。
8. 中央 baseline：按第 4 节直接复用；其权重字节已退役，评测集完整。

## 13. 位置索引

- 主报告：本文件；
- 本轮配置：`configs/stages/stage-1/ffn_attention_allocation/`（`round.json` 手写；`design.json`、`selection.json` 为派生；`artifacts.json`；`execution.json`）；
- 代码：`scripts/stages/stage-1/ffn_attention_allocation/`；
- 共享链路的改动：`depth_merge/{common,plan,train_driver}.py`（本版：`plan.py` 的 `EXECUTION_BY_ARM` 加入两臂），以及 pod setup 新增的 `stage1_ffn_attention_allocation` 分支；
- 存储收尾：`logs/maintenance/decisions.md`（2026-12-23）、`logs/maintenance/storage/depth_retirement_20261223.json`、`logs/maintenance/inventories/relay_bundle_tombstones_20261223.json`、`logs/maintenance/storage/relocation_ufl_init_20261223.json`、`logs/stages/stage-1/depth_margin_selection/storage/init_depth_uniform_fl.json`、墓碑 `logs/maintenance/inventories/checkpoint_tombstones.json`；工具 `scripts/maintenance/consolidation/{retire_depth_branches,relocate_dms_option_a,retire_relay_bundles}.py`；
- 记录：`logs/stages/stage-1/ffn_attention_allocation/`（`plans/`、`results/`、`budget/decisions.md`）；
- 测试：`scripts/stages/stage-1/ffn_attention_allocation/tests/test_faa.py`。
