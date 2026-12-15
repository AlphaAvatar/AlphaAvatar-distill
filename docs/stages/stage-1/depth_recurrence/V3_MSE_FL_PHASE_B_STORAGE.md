# V3-MSE-FL：阶段 B 的存储准备、容量修复与就绪状态（维护者审核 2026-12-15 之后）

**状态（2026-12-14 UTC）：READY_FOR_REVIEW。** 本轮只做 $0 工作：清理、迁移、修复和重新报价。阶段 B 的正式训练、GPU canary、
额外付费存储和预算增加都没有授权，也没有执行。

- 清理：relay 上已没有可退役的权重（2026-12-08 和 12-10 已删除）。本轮删除 25 个传输副本和缓存，释放 1.088 GiB。
- 迁移：三个受保护模型按维护者给的顺序移到 dev box（R seed 20260801 final → V3-MSE-R final → R 未训练初始化），
  每一个都先逐文件核验、结构核验并登记，再删除 relay 副本。relay 余量从 42.55 GiB 增至 62.30 GiB；
  阶段 B 需要 59.49 GiB，**launcher 自己的 relay 门禁已接受**，余 2.80 GiB。
- P1（容量低估）：每个 relay 对象现在按“公式大小 + 实测余量”计价和准入。同一输入重放，
  修复前 16 个保存点只有 2 个成为持久副本，从 8,832 步恢复时 final 被拒；修复后 16 个全部持久，final 全部上传。
- 两份训练计划重新推导：与本轮之前的计划相比，只有 `design_sha256` 变化；科学设计未变。
- 资金：预计 $56.48，上限 $71.9681，收尾预留 $1.00，三项均未改变；项目剩余 $76.14，余额 $76.14，无需加额或充值。
  两卡 L40S 库存仍是主要外部风险。

相关文件：阶段 A 结果与上一轮修复见 [`V3_MSE_FL_PHASE_A.md`](V3_MSE_FL_PHASE_A.md) 和
[`V3_MSE_FL_REVIEW_FIXES.md`](V3_MSE_FL_REVIEW_FIXES.md)。决定记录：
[`logs/maintenance/decisions.md`](../../../../logs/maintenance/decisions.md)、
[`depth_recurrence/budget/decisions.md`](../../../../logs/stages/stage-1/depth_recurrence/budget/decisions.md)（均为 2026-12-14 条目）。

## 维护者本轮的决定（已登记）

- 接受阶段 A 结果；保留 R-FL 和 U-FL-16 的层选择与映射（R-FL 的 T0 执行两次可以接受）；不重搜，不重建。
- 阶段 B 仍是一个 pod、两张 L40S：每个模型独占一张卡、一个训练进程，同步开始，放行后独立推进。
  可以在任意数据中心以 $0 等待两卡库存。不购买 HF 存储，不改为两路依次单独运行，项目上限保持 $1,415。
- 本轮授权：指定范围内的 checkpoint 清理、受保护模型迁移、必要的 $0 修复。
- 存储生命周期规则写入合同 [AGENTS.md 2.5](../../../agents/2-writing-requirements.md#25-model-checkpoint-policy)：
  按模型状态决定是否保留权重，并规定“位置不是身份”（迁移流程，冻结记录只通过已核验的迁移记录跟随新位置）。

## 1. 清理

**先找已退役或已淘汰的权重：本轮没有可删除的对象。**

- relay 和 dev box 上已退役或已淘汰的 checkpoint，在 2026-12-08（7 个）和 2026-12-10（v1.1-mix 两个）已按 2.5
  删除并写了墓碑。
- 剩下的大对象都属于以下几类：受保护模型、当前实验的输入、或有明确保留决定的对象。逐项理由见
  `logs/maintenance/storage/relay_transfer_cleanup_20261214.json :: kept_with_reason`。
- 维护者的规则是：单次表现落后不能自动推翻已有的保留决定。因此 v1.1-mix 之外有明确保留决定的对象一律未动。

**再清理缓存和冗余副本（relay，共 25 个对象，1,168,752,142 B = 1.088 GiB）：**

| 类别 | 数量 | 字节 | 删除依据 | 消费者审核 | 证据与墓碑 |
| --- | --- | --- | --- | --- | --- |
| 会话 git bundle | 10 | 678,373,321 | 每个 bundle 的提交都在已推送的 ref 上，可以原样重建（`git bundle create <commit>`） | 只有 pod 的代码传输读取 bundle；对应会话都已结束 | `logs/maintenance/inventories/relay_bundle_tombstones_20261214.json`（`retire_relay_bundles.py --execute`） |
| 已关闭研究的训练包传输副本（A1 / A2 / C1 的 `blocks.npz`，A2 的 `audit.jsonl`） | 4 | 396,408,030 | dev box 上有逐字节相同的主副本，删除前重新计算哈希 | 只有 Stage-3 `train_sr_a1/a2/c1` 会读取它们，这三个 grant 都已关闭；深度链只读取 A-MIX 包（保留） | `logs/maintenance/storage/relay_transfer_cleanup_20261214.json`（`retire_relay_transfer.py`：先写墓碑，再按 `file_oid` 永久删除 LFS） |
| 已关闭 kind 的恢复归档（4 个 RI 诊断、`dms_train`、`dmr1_merge_train`、`dmr1_loop_train`、`tpi_train`） | 8 | 83,536,365 | 所属 kind 已关闭，不会再被接管；对应运行的证据已在仓库或 dev box | 代码中没有读取这些路径的地方 | 同上 |
| 2026-07-30 试点的传输 tar 包 | 3 | 10,434,426 | 试点早已完成 | 对 scripts、src、configs 全文搜索，无任何引用 | 同上 |

**保留（及原因）：**

- A-MIX 训练包：阶段 B 的训练数据，`session.launch_spec` 会在 pod 上暂存它。
- `stage2_data_20260726.tar.zst`：`run_env.sh` 引用它。
- tool-generation 任务文件：本地没有经过核验的副本，它们是数据而不是缓存。
- wheelhouse：pod 的固定运行环境。
- recovery corpus。
- permanent controls、规范 0.6B 初始化、Stage-0 finalists：有明确的保留决定。
- `durable/` 下的受保护权重和证据。

**dev box：** 项目存储中没有删除任何对象。大对象都是受保护的或有明确保留决定的：

- forward baseline 的参考初始化；
- TPI1 的初始化和统计量（都是唯一副本）；
- 规范 0.6B 初始化；
- R seed 20260726 final；
- TOKEN_MATCHED.md 要求保留的旧训练包。

HF 缓存也保留，因为离线读取路径可能用到它。本轮只删除了本会话 scratchpad 里自己创建的干净克隆，它们不属于项目产物。

**科学结果全部保留**，包括：

- 设计、结构和 config，初始化来源、保留层和映射；
- 权重 sha256 和 artifact 身份；
- 训练记录、评测、密封的逐题生成和逐题评分、统计、结论和决定；
- 成本、删除记录和墓碑。

清理后，checkpoint 登记表已重新生成（带哈希，含 relay 列表）。

## 2. 迁移

使用 DMS 方案 A 的工具：`relocate_dms_option_a.py --phase-b <object>`。本轮增加了结构核验：用模型自身的 config
在 meta device 上构建模型类，再对照 safetensors 中的名称和形状，并核对参数量、dtype 和深度。
记录在 `logs/maintenance/storage/relocation_fl_phase_b_20261214.json`。每个对象按以下顺序进行：

1. 检查 dev box 空间（下载后剩余空间需高于 3.5 GiB 的保留量）；
2. 下载到单独的目录；
3. 逐文件重新计算 sha256，对照密封清单；
4. 读取 safetensors，抽取一个张量并检查数值有限；
5. 结构核验；
6. 改写保留记录（`kept_on: dev_box`、`path`、`relocated`），记录每次改写前后的 sha256；
7. 写墓碑；
8. 删除 relay 副本，并永久删除其 LFS 对象；
9. 重读 relay，确认对象已不在，并再次核验本地副本的哈希。

| 对象 | sha256 | 原位置 | 新位置（dev box） | 结构核验 | relay 删除 / 墓碑 | 释放 |
| --- | --- | --- | --- | --- | --- | --- |
| R seed 20260801 final | `c3e85848…` | `durable/stage1_depth_margin_selection/depth_margin_real/depth_margin_real-s20260801/final/c3e8584820a3d42c` | `~/aad-artifacts/stage1_depth_margin_selection/depth_margin_real-s20260801/final/c3e8584820a3d42c` | Qwen3ForCausalLM；178 个张量；2,003,851,776 个参数；F32；16 层；无缺失、多余或形状不符 | 19:41:47Z；`relay_phase_b_r_s20260801_final_c3e8584820a3d42c` | 8,015,427,400 B |
| V3-MSE-R final | `8eef0301…` | `durable/stage1_depth_recurrence/depth_loop_real_mse/depth_loop_real_mse-s20260726/final/8eef0301ee26eac8` | `~/aad-artifacts/stage1_depth_recurrence/depth_loop_real_mse-s20260726/final/8eef0301ee26eac8` | RecurrentDepthForCausalLM；178 个张量；2,003,851,776 个参数；F32；36 个逻辑层 | 19:53:30Z；`relay_phase_b_v3_mse_r_final_8eef0301ee26eac8` | 8,015,427,400 B |
| R 未训练初始化 | `a16c81ad…` | `durable/stage1_depth_margin_selection/depth_margin_real/init/f7bff85acd6ddbd7` | `~/aad-artifacts/stage1_depth_margin_selection/depth_margin_real/init/f7bff85acd6ddbd7` | Qwen3ForCausalLM；178 个张量；2,003,851,776 个参数；BF16；16 层 | 19:59:57Z；`relay_phase_b_r_init_a16c81adb7f88059` | 4,007,722,928 B |

- **为什么三个都要迁移：** 每迁一个都重新测量了余量（见第 4 节）。
  - 只迁前两个后，余量 58.39 GiB，仍比需要的 59.49 GiB 少 1.10 GiB。
  - 因此按维护者给的顺序，第三个（R 初始化）也迁移了。维护者原本希望它留在 relay，但只有这样容量才够。
- **未迁移：**
  - R-FL 和 U-FL-16 的初始化（`e5f9947a…`、`22dffb40…`）：阶段 B 要在 pod 上暂存它们，留在 relay。
  - R seed 20260726 final：自 2026-12-05 起就在 dev box。
- **精度和身份：** 没有降低精度，没有量化，没有有损压缩。sha256、参数量、科学身份和结论都不变。
- **位置解析：**
  - 冻结的基线记录（`configs/stages/stage-1/depth_initialization_baseline.json`）和各设计文件都没有修改。
  - 新增 `scripts/shared/artifact_location.py`。冻结记录绑定的保留记录如果后来被改写，只有当每次改写都是一条
    **已核验**的迁移步骤时，绑定才仍然成立。“已核验”指：下载核验通过，删除 relay 副本后本地哈希复核也通过。
  - 未记录的改写会被拒绝，未核验的步骤也会被拒绝。测试覆盖了这两种情况，也覆盖了缺少迁移证据时真实基线被拒绝的情况。
  - 模型当前所在的位置由单独的接口返回：`baseline.init_location()` 和 `comparator()["location"]`。
    `initialization()["placement"]` 仍是记录写入时的位置，因为 V3-MSE 等已关闭实验的条件绑定了它。
  - 记录如果声称一个不是当前的位置，只有在“绑定之后确实发生过已核验的迁移”时才被接受。这一点由变异测试发现并修复。
- **登记表与保护：**
  - 六个模型在 checkpoint 登记表中都是 `protected`。V3-MSE-R final 和两个 FL 初始化是本轮新登记的；
    此前它们只受决定文字保护。
  - 四个在 dev box 的模型状态都是 `retained_local`：各有 1 个副本，哈希已核验。
  - 登记表只在 relay 副本确实存在时才列出它（`relay_copy`）。
  - 每一行都写明取用方式：今后的 pod 如果需要已迁移的模型，先重新上传到 relay，再用全新下载核验。
  - 删除工具的保护判断（`registry_guard`）对这四个本地副本和两个 relay 副本都会拒绝删除。
- **唯一副本：** 这四个模型现在各只有一个有效副本，都在 dev box 的本地持久盘上。迁移前它们在 relay 上也各只有一个副本，
  副本数量没有变化。

## 3. 容量修复（P1）

**根本原因：** 同一个量来自两个来源。

- launch 传给 pod 的账本容量，等于两路轮换峰值按**公式大小**的精确求和，没有任何余量：
  - 保存点 20,934,572,032 B；
  - fp32 final 8,015,407,104 B。
- 账本准入每次上传时，读的是**磁盘上的实际大小**。V3-MSE-R 的密封对象比公式大：
  - 保存点 20,934,765,367 B，多 193,335 B。来源是 safetensors 头、两个 JSON config、优化器状态的 pickle 封装，
    以及 `resume_identity.json`。其中 `model.safetensors` 8,015,427,400 B，`trainer_state.pt` 12,919,335,335 B。
  - final 8,015,444,943 B，多 37,839 B。
- 结果是到峰值时总和超过容量，补全轮换的那次上传被推迟。此后的每个保存点也都被推迟，而且没有任何报警。
- 以前的测试和双路演练使用的对象大小恰好等于计价大小，所以两个来源始终一致，这个缺口不会暴露。

**修复：**

- **三种大小分开：** 公式大小、序列化（实测）大小、准入大小。
  - 准入大小 = 公式大小 + 每对象余量（`v3_mse_fl.object_allowance`）。
  - 余量从 V3-MSE-R 密封的保存点和 final 实测得出：最大开销的 4 倍，向上取整到 MiB，结果为 1,048,576 B。
  - 余量写在训练设计的 `storage.object_allowance` 中。`src/aadistill` 中没有任何硬编码字节数。
- **同一口径：** 报价（`fl_quote.storage`）、launch 的 relay 门禁（`session.training_relay_need` / `pair_relay_need` /
  `relay_room`）、账本容量（`RelayLedger.object_allowance_bytes`，由 `pair_driver` 和单路 `train_driver` 传入）、
  单路恢复和 `final_room`，都使用准入大小。
- **独立安全余量：** 1 GiB margin 仍单独保留。
- **launch 门禁增加实测重放：** 用实测大小重放轮换；不适配就拒绝。
- **pod 端报告：**
  - `RELAY_OBJECT_ABOVE_BOUND`：对象超过公式大小加余量；
  - `RELAY_DEFERRED`：上传被推迟；
  - `RELAY_ROTATION_STALLED`：连续 2 次推迟。
  - 这些都写入 `relay_alerts.jsonl`，并作为 driver marker 上报。
- **未改变：** 没有移除账本，没有降低保存频率，没有跳过保存点。

**修复前后（同一输入；`results/fl_capacity_replay.json`，`fl_capacity_replay.py --code-root <tree>`；用稀疏文件，大小等于实测大小，代码是各自树中的真实代码）：**

| 场景 | 审核基线 `d39cd8c9` | 修复后 |
| --- | --- | --- |
| 两路各 8 个保存点交错 | 容量 62,803,716,096；上传 2 / 推迟 14；最后持久步 1,104 / 1,104 | 容量 62,806,861,824；上传 16 / 推迟 0；最后持久步 8,832 / 8,832；relay 峰值 62,804,296,101（不超过容量） |
| 同上，A 路在 2,208 步 handoff 失败、3,312 步恢复 | 上传 2 / 推迟 14；最后持久步 1,104 / 1,104 | 上传 15 / 推迟 1；最后持久步 8,832 / 8,832 |
| 单路从 8,832 步恢复后上传 final | 容量 8,015,407,104；final **被拒**（8,015,444,943 > 8,015,407,104） | 容量 8,016,455,680；final 上传 |
| 两路从 8,832 步恢复后上传 final | 两个 final **都被拒** | 两个 final 都上传 |

**准入上界（阶段 B 双路）：**

- 按准入大小计算的峰值为 62,806,861,824 B；加 1 GiB margin 后需要 63,880,603,648 B，即 59.49 GiB。
- 实测大小重放的峰值为 62,804,296,101 B，能够适配。

**新测试：** `depth_merge/tests/test_relay_capacity.py`，共 9 项，覆盖：

- 真实 V3 大小；
- 两路各 8 次保存；
- 同时保存；
- 文件略大于公式大小；
- handoff 或删除失败后恢复；
- 持有两个保存点时恢复；
- 单路和双路从 8,832 步恢复并上传 final；
- 一路 final 发生在另一路轮换中；
- 真正空间不足时被拒并报告；
- 超界对象被报告。

教训记录：`logs/experiences/stage-1/training/price-a-relay-object-at-the-size-it-is-written.md`。

## 4. 阶段 B 就绪状态

**容量（只读测量，`logs/maintenance/storage/phase_b_storage_20261214.json`）：**

| 时点 | relay 已用 | relay 余量 | dev box 空闲 |
| --- | --- | --- | --- |
| 清理前（19:16Z） | 44.97 GiB（290 个 LFS 对象） | 42.55 GiB | 51.15 GiB |
| 清理后 | 43.89 GiB（265） | 43.63 GiB | 53.17 GiB |
| R seed 20260801 final 迁移后 | 36.42 GiB（264） | 50.92 GiB | 45.71 GiB |
| V3-MSE-R final 迁移后 | 28.96 GiB（263） | 58.39 GiB | 38.24 GiB |
| R 初始化迁移后（20:00Z） | 25.22 GiB（262） | **62.30 GiB** | 34.50 GiB |

- **存储需求：** 阶段 B 双路需要 59.49 GiB（加锁时；不加锁需 79.99 GiB），余 2.80 GiB。
- **launcher 真实容量检查：** `session.relay_room(..., "v3_mse_fl_train")` 返回 **ACCEPTED**：6 个对象，59.49 GiB，
  6/6 都获得上传 action；实测重放 `fits: true`。
- **pod 输入：** 阶段 B 的 pod 只暂存两个 FL 初始化（仍在 relay）和 A-MIX 包，不需要任何已迁移的模型。
- **dev box：** 34.50 GiB 空闲。阶段 B 只会把密封证据拉回 dev box，体量为数百 MB。

**计划（逐叶比较）：**

| 比较 | R-FL | U-FL-16 |
| --- | --- | --- |
| 与本轮之前的计划（`d39cd8c9`）比较 | 只有 `design_sha256` 变化 | 只有 `design_sha256` 变化 |
| 与 V3-MSE-R 的计划比较（585 个叶） | 99 个变化，没有超出声明键的 | 102 个变化，没有超出声明键的 |

`design_sha256` 变化的原因：FL 训练设计只有两个存储叶变了，`storage.object_allowance`（P1）和
`storage.phase_2_finals._placement` 的措辞（受保护模型保留，位置可以经核验迁移改变）。配方、数据、种子、步数、映射和
初始化都没有改变（`results/v3_mse_fl_plan_vs_prior.json`、`results/v3_mse_fl_plan_diff_<arm>.json`）。

**资金（2026-12-14T20:02Z 实时读数，`results/fl_quote.json`；`launch.py --kind v3_mse_fl_train budget`）：**

| 项 | 数值 |
| --- | --- |
| 账户余额 | $76.1433 |
| $1,415 上限下项目剩余 | $76.1352 |
| 阶段 B 预计花费 | $56.48（driver 预计 1,516.1 分钟） |
| 单次与累计上限（整个 pair 会话及其所有尝试合计） | $71.9681（driver 上限 1,768.1 分钟；每路单元期限 26.0 h） |
| 收尾预留 | $1.00 |
| 上限 + 预留 | $72.9681，在剩余额度内，余 $3.17 |
| launcher budget | `fundable: true`，`problems: []`，attempt 可行，训练余量比例 0.087 |
| 是否需要加额或充值 | 不需要 |

**两卡 L40S 库存（2026-12-14T20:03Z，只读，`results/l40s_offer_2026-12-14T2003Z.json`）：**

- Secure 价格 $1.09 /GPU·h。
- 按数据中心统计（`dataCenters.gpuAvailability`），只有 EUR-IS-2 显示 Low，其余 8 个数据中心没有库存。
- Provider 不公布两卡 pod 的库存，只有 create 的实际回复算数。
- 账户中没有 pod，也没有 network volume。

**剩余风险：**

1. **两卡库存：** 一个 pod 要同时拿到两张 L40S。目前只有一个数据中心显示单卡库存为 Low。获取窗口内 $0 等待，可能等很久。
2. **relay 余量只有 2.80 GiB：** 发放前 launch 门禁会重新测量。如果在此之前其他会话向 relay 写入超过 2.80 GiB，门禁会拒绝。
   这时需要再清理或再迁移，而且只能迁移允许移动的对象。
3. **四个模型各只有一个副本，都在 dev box：** 副本数量和迁移前相同，但存放位置从 HF 变成了单块本地盘。
   今后任何会话如果需要它们，都要先重新上传并核验，这会占用 relay 空间。
4. **P1 修复的验证方式：** 用真实代码和稀疏文件重放验证，没有在 GPU 上运行过。首次在 pod 上运行时，以 marker 和
   `relay_alerts.jsonl` 作为在线检查。
5. **重放没有覆盖的情况：** 两路 final 同时请求空间时，后到的一路要等先到的一路上传 final 并删除自己的保存点。
   等待上限是 `durability.final_room_wait_s`，默认 1 小时。重放中两者是依次发生的，真实运行中依赖账本加锁和这段等待；
   如果等待超时，`secure_final` 停止：final 留在 pod 上，最后一个可恢复的保存点留在 relay 上。

   **更正（2026-12-15，维护者审核 P2 和 P1-2）：** 上面“等待上限是 1 小时”在 `02f13c2b` 的代码中不成立。
   等 relay 锁是一次阻塞调用，没有上限；`secure_final` 只有在收到 `NoRelayRoom` 后才检查时间。
   双路接续时，后到一路的 final 依赖先到一路的删除；删除失败一次，就会等满 3,600 秒然后失败。
   两处都已修复：等锁和等容量现在受同一个截止时间约束，双路接续的容量覆盖两个 final 同时存在。
   见 [`V3_MSE_FL_PHASE_B_RELIABILITY.md`](V3_MSE_FL_PHASE_B_RELIABILITY.md)。

## 验证

三个测试集分开报告（AGENTS.md 2.8a）。

| 测试集 | 结果 |
| --- | --- |
| 核心完整测试（`pytest`，`tests/`，含 architecture 和 docs） | **4,376 通过，0 失败，50 跳过，15.5 分钟**（`8508070a` 加本节报告） |
| 受影响的实验测试（depth_recurrence、depth_margin_selection、depth_merge、single_operator_budget、teacher_parent_initialization、`scripts/shared/tests`、`scripts/maintenance/migration/tests`） | 899 通过，3 跳过，4 失败，10 分钟（`8508070a`） |
| 干净 bundle 克隆（`8508070a`，只补入 pod 上同样作为本地资产准备的 `calibration_v3`） | 本轮相关测试 112 项通过；两份训练计划重新推导后与提交版本逐字节相同；`v3_mse_fl_train` 的 kind conditions 与 dev box 上计算的完全相同 |
| GPU 验证 | 未运行（未授权） |
| 历史测试集 | 只运行了上表列出的 |

**4 个失败在审核基线 `d39cd8c9` 就已存在，与本轮无关：**

- `test_artifact_registry_identities.py::test_every_logical_artifact_survives_deletion_of_its_bytes`：
  在 `d39cd8c9` 的登记表中，有 39 行没有 `materialization` 字段：36 行 Stage-0 calvol，3 行深度基线锚点。
  本轮给深度相关的六行都补上了这个字段，现在只剩那 36 行 Stage-0 calvol。
- `test_info_architecture_v2.py` 两项：本地数据目录 `data/eval_behavior_v0` 和 `data/stages/stage-3/eval_behavior_v0`
  不存在，这些路径没有被 git 跟踪。
- `test_owner_index_readiness.py` 一项：`logs/stages/stage-1/phase_d1/current.json` 中暂停门禁的文字，
  这个文件自 `d39cd8c9` 以来没有改动。

**本轮自己引入、在验证中发现并修复的问题：**

1. 新的容量测试直接设置了 `AADISTILL_RELAY_LEDGER`，这个环境变量在测试结束后仍然存在，
   导致后面的保存点镜像测试读到过期的账本，出现 15 个失败；这些测试单独运行时都通过。
   修复：由 fixture 通过 `monkeypatch` 接管这个变量。
2. 双路演练手工构造的参数缺少新参数 `--relay-object-allowance-bytes`，导致 7 个错误。
3. 我曾把 `initialization()["placement"]` 改成返回当前位置，并扩展了所有设计的 `training_relay_need` 输出。
   这破坏了三个已关闭实验的重新推导：V3-MSE 的条件、DMR1 已提交的存储计划、margin 诊断的设计。
   修复：
   - `initialization()["placement"]` 恢复为记录中的位置；
   - 没有声明余量的设计，其需求输出保持原样；
   - margin 诊断用记录中仍然保留的 relay 副本描述在其设计之后才迁移的 final，它的设计测试只接受经核验迁移的记录改写。
4. 核心边界测试发现我在核心测试中导入了实验模块。修复：位置一致性检查移到 depth_margin_selection 自己的测试中。

**其他核对：**

- 封存结果在删除权重后仍可读：V3-MSE-R 的正式结果（`v3_mse_result.run`）和 R 两个种子的比较（`seed2_analysis.run`）
  都只用密封证据重新计算，与提交的记录相同，只有 `computed_utc` 不同。
- 迁移后的位置可以解析：`baseline.problems()` 为空；没有迁移证据时会被拒绝，这一点有测试。
- 保护仍然有效：删除工具的保护判断对六个模型的所有副本都拒绝删除。
- 测试没有改写真实记录：运行前后工作树完全相同。
- `src/aadistill` 没有任何改动。

## 下一步

维护者审核本文件。审核通过并正式授权两路训练后，才发放 `v3_mse_fl_train` 的 grant 和一次性 artifact。发放前会重读实时账本、
relay 余量和库存。
