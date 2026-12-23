# FFN／attention 压缩比例对照（FAA）：训练前准备报告

**状态（2026-12-23 UTC）：READY_FOR_REVIEW。** 本轮只做了 $0 准备：没有创建付费资源，没有授权、签发或发行会话，没有做 GPU 构建、检查、训练或评测，也没有调整项目累计上限。下面所有金额和容量都是只读读取或推导值，不是测量结果；需要真实构建或 GPU 才能验证的事项单列在第 10 节。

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
6. **资金缺口：** 实时读数是项目上限剩余 $11.20、余额 $11.20。本轮需要 $57.69（构建上限加训练上限，再加 $1.00 收尾预留），两边各差约 $46.49。按 $5 向上取整，建议上限上调 $50（$1,515 → $1,565）并充值 $50。构建一步本身现在就够钱（第 8 节）。
7. **存储是主要待决事项。**
   - relay：配对训练峰值需要 60.07 GiB，构建后可用余量只有 39.37 GiB，缺 20.70 GiB。
   - 开发机：可用 17.0 GiB，接不下把 relay 上四个 FL 系模型全部迁来的 22.40 GiB。
   - 第 7 节给出可行组合 B／C（每个都需要维护者对已保留模型的处置决定）和购买存储的选项 D。本轮没有移动或删除任何对象。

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

1. **契约：** 设计、selection、structures 都是各自的派生结果，且 attention 表可复用。
2. **FFN：** 一次统计 pass，过两道门槛，得到两臂的 FFN 选择，并保存分数表。
3. **attention 门槛：** 在教师上以 16 个 head 运行算子，子模型必须等于日志状态 `2ccbe236…`。用它重测的分数表做出的 24、16、8 三种选择，必须与 `selection.json` 完全一致，否则停止，不在已记录的分数上继续构建。
4. **每臂：**
   1. 构造并保存 mapping，再载回；
   2. 物化到教师上，核对几何结构和参数量与 `structures.json` 一致；
   3. 重新载入，前向输出须为有限值；
   4. 做状态评估（仅作诊断）；
   5. 做 vLLM 冒烟检查：评测引擎在正式上下文 8,192 下载入模型，greedy 续写两条提示，以确认 3:1 和 1:1 的 GQA 分组能通过 vLLM 的 Qwen3 入口；
   6. 按清单上传 relay，重新下载、复哈希；
   7. 写 init record。只有每个产物都已持久化，它才是 COMPLETE。

**预计身份：**

- **现在已知：** 几何结构、参数量、checkpoint 尺寸（init bf16 = 2P，final fp32 = 4P，保存点 = 4P + 8T）、两臂 attention head 名单（及其 sha256）、FFN 门槛的目标摘要。
- **构建前未知：** FFN 保留集合和权重哈希。这些字段在预计计划里一律是 null，不填虚构哈希，也不用占位符。正式发行检查不接受任何 null 身份（第 3 节）。

**构建后的路径：**

1. `inits.py adopt`：每臂的 init record 只有通过 `record_problems`（全部门槛、head 名单、冒烟检查、产物已持久化）才会被采纳到 `logs/.../inits/<arm>/init_record.json`。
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
- **OOM 时的处理：** 按设计里的 `training.memory.on_oom` 走：先用 `expandable_segments`，再减小 `kd_chunk`，作为偏差记录。决不缩短序列、换注意力或改有效批大小；只有这些都失败且实测 OOM，才向维护者提议换 80 GB 卡。
- **待审：** 是否给两臂预先登记 `expandable_segments`（第 12 节）。它只影响显存分配，不改数值，但相对中央计划是一个额外差异，所以默认不加。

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

**失败接续所需的额度与存储余量：**

- 额度：一臂从头单独跑一次，上限为 Q24 $26.93、Q8 $23.42。从 4,416 步的保存点接续，预计 Q24 $12.42、Q8 $10.86。
- 累计上限规则与 FL 相同：pair 的上限就是该类型所有尝试的累计上限，接续只能用上限剩下的部分。预计 $43.03 与上限 $54.79 之间的 $11.76，足以覆盖一次中途单臂接续的预计花费。如果需要从头单臂重跑，必须由维护者另行决定。
- 存储：单臂接续会话 150 GB 容器盘，推导峰值 88.3 GB。relay 上本臂的轮转需求不超过 pair 的需求。

## 7. 存储：各阶段峰值与归档方案

**实时读数（2026-12-23）：**

- relay：已用 40.63 GiB，余量 46.89 GiB（容量 87.52 GiB）；
- 开发机：可用 17.0 GiB，与 AlphaAvatar 项目共用同一文件系统。

每个对象按 sha256 只计一次。完整记录见 [`results/faa_storage.json`](../../../../logs/stages/stage-1/ffn_attention_allocation/results/faa_storage.json)。

**容器盘（pair pod）：** 按 FL 的方法用本轮尺寸推导，峰值 147.1 GB，登记 200 GB，余量 52.9 GB。

- 两臂共用 28.64 GB：镜像和环境 20 GB（唯一一项估计值，从未在 pod 上实测），加教师权重、A-MIX 数据包和评测题组；
- 每臂：init，加两个轮转中的保存点，加核验下载时最大的单个文件（AdamW 状态 8T）。Q24 为 59.65 GB，Q8 为 58.84 GB；
- 单臂接续 150 GB，峰值 88.3 GB。

**relay：**

| 阶段 | 内容 | 余量／需求 |
| --- | --- | --- |
| 1. 构建 | 两个 bf16 init 和 mapping 共 7.51 GiB，加 1 GiB 余量 | 构建后余量 39.37 GiB |
| 2. 配对训练峰值 | 锁下：两臂各一个已结算的保存点，加一次最大的上传，共 59.07 GiB，再加 1 GiB 余量 = 60.07 GiB（无锁时需 80.59 GiB） | **缺 20.70 GiB** |
| 3. 收尾后 | 两个 init 和两个 fp32 final 留在 relay（placement: relay），保存点已删除 | 已用 63.19 GiB |

**开发机（不迁移任何对象时）：**

- 构建证据：+0.5 GiB，之后剩 16.5 GiB；
- 配对证据：+1.5 GiB，之后剩 15.0 GiB；
- 两步之后都保住 2 GiB 预留。

**已核查过的清理候选：**

- `.scratch/research_a` 与 `aad-artifacts/research_a/scratch_evidence_20261110` 是硬链接，物理上只有一份，没有可回收空间；
- 中央 final 的权重已经退役，那个目录只剩 24 KiB；
- 主目录下的 uv 缓存和编辑器缓存属于共用环境，不归本项目删除。

本轮没有删除任何东西。

**选项：** 维护者择一；每项都不删除受保护的唯一模型，迁移沿用既有核验和墓碑门槛。

| 选项 | 做什么 | 配对峰值时 relay 余量 | 本轮写入后开发机剩余 | 可行 |
| --- | --- | --- | --- | --- |
| A | 把 FL-Next 两个 final 和两个 FL init（共 22.40 GiB）从 relay 迁到开发机 | +1.69 GiB | −7.40 GiB | 否 |
| B | A，再退役开发机上的 U-FL-Merge init 和 final（11.20 GiB；该轮 2026-12-19 COMPLETE，低于 U-FL 和 R） | +1.69 GiB | 3.80 GiB | 是 |
| C | 退役 relay 上 FL-Next 的两个 final（14.93 GiB；该轮 2026-12-20 已接受，没有整体收益），并把两个 FL init 迁到开发机 | +1.69 GiB | 7.54 GiB | 是 |
| D | 购买至少 20.7 GiB 的 HF 存储（不是默认选项） | — | 15.0 GiB | 需购买决定 |

- U-FL 的未训练 init 是固定结构参考的初始化，在 A 到 C 里都只迁移、不删除。
- B 和 C 涉及的退役对象，目前都是之前的验收决定里"保留"的模型，退役与否必须由维护者决定。本轮没有做任何迁移、退役或购买。

**本轮产物的归档：**

- 两个 init 和两个 final 留在 relay（final 的 placement 为 relay）；
- 证据和两种模式的评测集回到开发机：`~/aad-artifacts/stage1_ffn_attention_allocation/<run>/store` 和 `logs/.../runs/<run>/`；
- FFN 完整分数表随构建证据一起回到开发机。

## 8. 报价、提案与资金缺口

**提案：**

- [`plans/proposal_faa_build.json`](../../../../logs/stages/stage-1/ffn_attention_allocation/plans/proposal_faa_build.json)：上限 $1.9078，预计 $0.88，一张 L40S，$1.11/h 封顶，100 GB；
- [`plans/proposal_faa_train.json`](../../../../logs/stages/stage-1/ffn_attention_allocation/plans/proposal_faa_train.json)：累计上限也是单次上限 $54.7861，预计 $43.03，两张 L40S（一个 pod），200 GB；每臂单独接续的 attempt 规则和上限已写入 `per_arm`。

两份都是 `decision: PENDING`，不授权任何事项；收尾预留各 $1.00，放在上限之外。

**实时读数（2026-12-23T09:29Z，只读）：**

- provider 已计费 $1,503.80；已承诺 $1,503.80；
- 项目上限 $1,515.00，剩余 $11.20；余额 $11.20；
- 没有 pod，没有 volume。

L40S 列表价 $1.09/h，库存 Low。这只是提示：同一台机器上的两张卡，以创建时 provider 的实际答复为准，采购窗口为 144 次 × 300 秒，期间 $0。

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

**已完成：**

- 定向测试 `scripts/stages/stage-1/ffn_attention_allocation/tests/test_faa.py`，30 个全部通过。覆盖：
  - 真实参数量；
  - 九项身份核对和 Q16 复现；
  - 用两张 Q16 选择相同的分数表证明 Q16 名单推不出 Q24；
  - 身份被改动时拒绝复用；
  - 设计和分析口径；
  - 预计计划是派生结果，且只在声明的叶子上不同；改配方会被拒绝；
  - 正式计划只能在初始化身份上不同，带 null 身份会被拒绝；
  - 中央 baseline 可复用；
  - **3:1 与 1:1 GQA：** 在一个很小的 Qwen3（CPU，float32）上走 SOB1 的 mapping 路径：保留的 q 行、o 列、FFN 行／列与教师逐位相同，k、v、norm 和 embedding 不变；经训练入口的加载器重新载入；按配方的可训练模式做一个优化步，结果有限；
  - init record 的每道门槛：变异会导致拒绝；
  - attention 门槛：翻转近平局时停止；子模型摘要不符时停止；
  - persist 只在清单核验通过后才写入 init record；
  - 构建契约及完成判定；
  - pair kind 的登记、命令（`--gpus 0,1`，两份计划）、两卡参数解析和 pair 门槛；
  - 构建的真实 issue 入口（dry-run 加替身）绑定本轮记录；
  - **配对训练的 issue 在预计计划下被拒绝（$0）；**
  - 配对 artifact 分别绑定两臂各自的计划和 init；
  - 接续归档的隔离；
  - 报价算术和 relay 缺口；
  - 就绪检查。
- 受影响的现有检查：`depth_merge` 测试 73 个通过，`depth_recurrence` 测试 328 个通过。除下一条外，其余 DMR1 链路已提交的计划全部仍是派生结果，逐字节相同。
- `depth_end_residual` 的计划在 HEAD 上同样与派生结果不一致：该计划提交后，其训练设计的 sha256 变了。这个问题早于本轮，本轮未改动它。
- 直接相关的文档、状态、运行目录、预算记录、pod setup 分派和信息架构检查：490 个通过，17 个跳过。另有 3 个迁移测试失败（`test_owner_index_readiness` 1 个，`test_info_architecture_v2` 2 个，原因包括缺少 `data/stages/stage-3/eval_behavior_v0/manifest.json`），在 HEAD 的独立 worktree 里同样失败，早于本轮，与本轮改动无关。核心全量测试按要求没有重跑。

**仍需真实构建或 GPU 验证（不以替身结果冒充）：**

1. FFN 统计 pass 及 3,072／3,840 两道门槛的逐位一致；
2. 用重测的 attention 分数表做出的 24／16／8 三种选择与记录一致，16 head 子模型摘要 `2ccbe236…` 一致（关系到第 2.1 节的两处近平局）；
3. 两个真实 init 的几何结构、参数量、重新载入后的有限前向；
4. vLLM 在正式上下文下能否载入 3:1 和 1:1 GQA 并生成（vLLM 没有装在开发机上）；
5. 两臂在 L40S 上的实测显存，尤其是 Q24 的保守估计超过容量；
6. 真实步速、配对争用、评测时长，以及容器盘与 relay 的实测峰值；
7. pair_driver 在本轮两臂上的实际放行、单臂失败和配对收尾行为。机制已由 FL 轮实跑过，本轮只在 $0 下做了绑定检查。

## 11. 风险

- **显存：** Q24 预计余量 1.33 GiB，保守估计 −0.91 GiB；中央臂实测最少空闲 0.99 GiB。OOM 处理见第 6 节。
- **选择近平局：** Q24 最小相对边际 0.28%，Q8 为 0.05%。重测不一致时构建会停止，交维护者决定。
- **库存：** 需要同一台机器上的两张 L40S，库存显示 Low，可能等待较久。采购期间 $0，不改用 A100。
- **存储：** 必须先做第 7 节的选择，配对会话才能通过启动门槛。

## 12. 待审核事项

1. 训练计划：两份预计计划及第 3 节的逐项差异，以及构建后补入真实身份并复核差异的路径。
2. 初始化：第 2 节的做法，即 attention 复用完整分数表加 GPU 重测门槛，FFN 在 GPU 上统计；以及构建会话 `faa_build` 的授权（$1.91 上限，现有资金够）。
3. 并行资源：一个 pod 两张 L40S、容器盘 200 GB、barrier 和 relay 锁、单臂接续规则（第 5 节）。
4. 存储：在第 7 节的 B、C、D 中择一，或另给方案。
5. 报价与资金：训练上限 $54.79、预计 $43.03；建议项目上限 +$50（到 $1,565）并充值 $50。
6. 是否给两臂预先登记 `expandable_segments`。它只影响显存分配，不改数值，但相对中央计划是一个额外差异，默认不加。
7. 中央 baseline：按第 4 节直接复用；其权重字节已退役，评测集完整。

## 13. 位置索引

- 主报告：本文件；
- 本轮配置：`configs/stages/stage-1/ffn_attention_allocation/`（`round.json` 手写；`design.json`、`selection.json` 为派生；`artifacts.json`）；
- 代码：`scripts/stages/stage-1/ffn_attention_allocation/`；
- 共享链路的改动：`depth_merge/{common,plan,train_driver}.py`，以及 pod setup 新增的 `stage1_ffn_attention_allocation` 分支；
- 记录：`logs/stages/stage-1/ffn_attention_allocation/`（`plans/`、`results/`、`budget/decisions.md`）；
- 测试：`scripts/stages/stage-1/ffn_attention_allocation/tests/test_faa.py`。
