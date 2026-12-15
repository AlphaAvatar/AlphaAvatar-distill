# V3-MSE-FL 阶段 B：模型安全与容量计数修复（审核 08e8f625 的 P1-A、P1-B、P2）

**状态：READY_FOR_REVIEW。** 分支 `research/reasoning-inheritance`，审核基准 `08e8f625`，本轮最终 HEAD 见文末。
没有合并 main，没有签发正式授权，没有创建任何付费资源，没有运行训练、GPU canary 或评测。

本轮只做维护者授权的 $0 工程修复和验证。上一轮的保存可靠性修复（已通过独立审核）见
[`V3_MSE_FL_PHASE_B_RELIABILITY.md`](V3_MSE_FL_PHASE_B_RELIABILITY.md)。正式训练方案、科学设计、存储方案和正式报价都已被接受，本轮不动。

修复前后的对照由 `scripts/stages/stage-1/depth_recurrence/fl_model_safety.py` 生成，记录在
[`results/fl_model_safety.json`](../../../../logs/stages/stage-1/depth_recurrence/results/fl_model_safety.json)：
同一组输入，分别用审核基准 `08e8f625` 和本轮代码各跑一遍，各自在独立进程里。

**这一组测试用的是真实的 `relay.py`。** `put`、`probe`、`verify`、`remove`、`records`、`get` 都经过
`relay._main` 运行，和 pod 上子进程的执行方式、返回值形状、异常处理完全一样。只替换了底层的 HF API 和网络
（`fl_model_safety.Hub`：仓库树、删除路径后仍保留到被永久删除的 LFS 对象、小文件的 git blob id、存储配额，以及注入的故障）。
真实运行的还有：保存点轮换（`SavepointMirror`）、对账（`reconcile`）、接续（`restore_savepoint`、final 的接续）、
final 上传（`secure_final`）、单元状态机 `run_unit`（绑定两份 FL 正式训练计划，只把 pod 路径重定向到临时目录，完成记录按 pod 上的方式核验：
`a1_units.completion`、`completion.final_identity_problems`），以及 relay 账本（`RelayLedger`）。
替身只有：HF API、权重文件（几百字节，大小取审核给的数）、训练器和评测（只记录 `run_unit` 走进了哪个分支：
`training` 表示会启动训练器，`evaluation` 表示会开始评测）。

## 1. 已交接模型被误删（P1-A）

### 根因

审核指出的两条路径，本质上是同一个错误：把三种不能说明问题的读数当成了删除许可。

| 读数 | 实际含义 | 08e8f625 的做法 |
| --- | --- | --- |
| 开发机上的旧证据（final 还是 `uploading`） | 证据是在交接之前拉回的，relay 上之后写的 pointer 才是更新的持久化事实 | 当作不确定对象去对账 |
| 验证下载抛出异常（`TimeoutError`） | 什么都不知道：字节可能完全正确 | 与哈希不符同等对待，进入清理，`whole_prefix` 删除整个 prefix |
| 上传被拒绝为 `foreign` | 同一 prefix 上有别人的字节：这是身份冲突 | 当作“没人认领的字节”，`whole_prefix` 删除 |

`relay.verify` 在子进程里抛出的异常被 `_main` 包装成 `{"verified": false, "error": ...}`，与“下载成功但哈希不符”的返回值形状几乎一样，
`TD.reconcile` 只看 `verified`，两者无法区分。`relay.probe` 只判断文件在不在，没有读 prefix 上的 pointer，所以不知道这个对象已经交接。

### 修复

**relay.py（底层，对所有调用者生效）：**

- `probe` 读取 prefix 上的 pointer（`record.json`），返回 `pointer_record`（它记录的 attempt、tag、step、文件身份）和
  `pointer_names_these_bytes`（它是否正好记录这次要核对的字节）。pointer 读不到时整个 probe 视为读失败。
- `verify` 返回 `outcome`：`match`；`mismatch`（每个文件都下载成功，且有哈希不符，这是事实）；`error`（下载没有完成：超时、
  网络、权限、服务、临时目录，什么都不知道）。
- `remove` 在 prefix 发布的 pointer 记录的文件与要删除的记录不同时拒绝（`refused`，什么都不删），不论调用者怎么判断。
- `put` 不会把 pointer 写到另一份记录的 pointer 上；带 `no_overwrite` 时，也不会把文件写到发布了其他文件的 prefix 下。
  原有的禁止覆盖不同权重的保护不变。
- 永久删除 LFS 对象的规则不变并已核对：删除路径后，任何仍被保留路径引用的 LFS 对象都不删（`shared_oids_kept`）；
  新增的拒绝规则保证一个已发布 prefix 的 LFS 对象不会因为调用者错判而被删。

**对账的决策顺序（`TD.reconcile`）：**

| relay 上的事实 | 结果 |
| --- | --- |
| 读不到 | 保留，继续计数，不删除，报 `RELAY_STATE_UNKNOWN` |
| 有 pointer，记录的正是这些字节，每个文件都在 | **adopted**：记录变为 verified、已交接，不重传、不删除 |
| 有 pointer，但记录的是其他字节，或文件缺失 | **保护**：保留，继续计数，不删除，报 `RELAY_IDENTITY_CONFLICT`，留给人判断 |
| 无 pointer，完整，需要恢复 | 下载验证：`match` → verified；`error` → 保留、计数、按节奏重试（最多 `verify_attempts_max` = 24 次），失败到第 3 次报 `RELAY_VERIFY_DEFERRED`；只有 `mismatch` 才进入清理 |
| 无 pointer，部分、不存在、foreign，或已被取代 | 等满 `uncertain_settle_seconds` 后清理整个 prefix，由 `relay.remove` 确认不存在后才不再计数 |

**接续（takeover）时先读远端事实：**

- final：`reconcile_final_at_takeover` 先读 relay 上 `<unit>/final` 的列表。如果列出了这个单元的 final（已验证、文件都在），
  直接采用它（旧证据作为 `earlier_tries` 保留），不验证、不删除；之后 `run_unit` 走已有 final 的分支，只补没有完成的评测。
  列表读不到时什么都不做，单元在 `final_record` 处停止。没有列出 final 时才对账，且有界重试（`final_put_attempts` 次，
  间隔 `upload_retry_seconds` 或剩余的落地等待时间）。
- 对账后 final 仍不确定、pod 上又没有这份 final 时，`run_unit` 停止该单元并报 `RELAY_STATE_UNKNOWN:<unit>:final`：
  不训练、不删除。双路时另一路不受影响。
- 保存点：`restore_savepoint` 读到列表上已发布的保存点，而证据里同一 tag、同一身份的记录还是上传中时，用发布的记录替换证据里的
  （保留原来的尝试历史），恢复后不再走对账。列表里有、证据里没有的保存点，补进证据时标记为已交接。
- `keep_for_final_room` 和 `retire_save_points` 先对账（采用或保护已发布的对象），再决定保留哪个、删除哪些，
  所以最后一个有效保存点不会在 final 上传前被当作不确定对象删除。

**foreign 不再是删除许可：**

- 保存点（`SavepointMirror.foreign_at_prefix`）：prefix 上有 pointer 时绝不删除。若 pointer 是本单元这个 tag 的已验证保存点
  （prefix、tag、step 一致，它自己的每个文件都在且哈希一致，`resume_identity.json` 与本 pod 这个保存点的一致，即同一配置、
  数据和初始化），就采用它作为这个 tag 的持久化保存点，本 pod 的另一份字节不再上传；否则在记录上登记冲突，此后不再向这个 prefix
  上传，下一个保存点照常轮换，并报 `RELAY_IDENTITY_CONFLICT`。没有 pointer 时（从未交接、任何接续都找不到、没有记录计数的字节）
  才清理，并由 `relay.remove` 再检查一次。读不到时什么都不删。
- final（`foreign_final`）：prefix 上有其他 final 的 pointer 时 `FinalConflict`，停止该单元，本 pod 的 final 留在 pod 上，
  什么都不删（一个单元不会有两个 final）。较早一次其他字节的 final 尝试若已发布，同样是 `FinalConflict`，不为新 final 腾空间而删除它。

同类路径已一并检查：保存点恢复（`restore_savepoint`）、父进程 settle（`settle_unit`，走同一个 `reconcile`，final 的验证次数同样有界）、
评测期间的后台 upkeep（`relay_upkeep`：只在 final 已发布后清理不确定的保存点；已发布的保存点被采用后按 final 取代的规则正常删除）、
重新接续（上面各条）。修复都在通用的 relay 持久化层，不含任何模型或实验的特殊分支，没有取消任何身份验证。

### 修复前后（同一组输入，两路各一次）

| 场景（审核要求） | 08e8f625 | 修复后 |
| --- | --- | --- |
| 已交接 final，开发机持有旧 `uploading` 证据（对照组） | probe → verify 通过 → 恢复，进入评测 | 从列表采用已发布的 final，不验证、不删除，进入评测 |
| 同上，叠加一次验证下载超时 | 故障触发；probe → verify 失败 → remove：final、pointer 和 LFS 对象全部删除，进入**训练**分支 | 从列表采用，故障没有机会触发；final 完整保留，进入**评测**分支（两个模式） |
| 已交接保存点（8,832）遇到同 prefix 不同权重（同一恢复身份） | A1 发布的 4 个文件（模型、trainer state、resume identity、pointer）全部删除 | 一个都没删；A1 的 8,832 被采用为这个 tag 的保存点，报 `RELAY_IDENTITY_CONFLICT` |
| 同上，恢复身份不同 | 同样全部删除 | 一个都没删；登记冲突，不再上传到该 prefix |
| 已交接 final 遇到身份冲突（同一权重，`generation_config.json` 不同） | 删除后被另一份 final 覆盖：`generation_config.json` 被替换，pointer 不再记录原 final | `FinalConflict` 停止该单元，未发送任何删除 |
| 完整上传后验证服务暂时不可用（新 pod 接续） | 验证失败 → 删除 → 进入训练；账本不再计数 | 3 次验证都失败后停止该单元（`RELAY_STATE_UNKNOWN:…:final`），final 完整保留，账本继续计数，未进入训练 |
| 新 pod 从旧证据接续，恢复保存点后一次验证下载超时 | 已恢复的 8,832 被删除，relay 上**没有任何保存点** | 恢复时直接采用列出的 8,832（已交接，未做 probe），relay 上保留 8,832 |
| 新 pod 从旧证据接续，final 申请空间 | 8,832 被当作不确定对象删除，保留的 7,728 早已被删，relay 上**没有任何保存点** | 8,832 被采用并保留，删除的是已被取代的 7,728 |

（数字来自 `results/fl_model_safety.json`，R-FL 和 U-FL 结果相同。）

## 2. uncertain 之后遭遇 refused 时的计价（P1-B）

### 根因

上一轮把同一身份的多次尝试合并成一个对象来计价，但这个对象的状态只取**最后一次**尝试的状态。
部分上传（2,074 B 中的 800 B 已到 relay）之后，同一对象的重试被配额拒绝：最后一次是 `refused`，于是计 0 B，
而 relay 上还有 800 B。对账只挑 `uncertain` 的记录，也再没有处理它。

另一个同类问题：新会话登记账本 baseline 时，把接续时仍不确定的对象按计划字节计入 baseline。
之后清理它，账本会释放全部计划字节（实际只释放了 relay 上真有的部分）；之后把它重新发送完整，账本又不计新增。两个方向都会让账本低于 relay 的真实新增。

### 修复（`parallel_units.py`，通用）

- 同一身份的所有尝试按时间顺序合并（`_fold`、`objects_of`、`merged_state`）：`refused` 的尝试没有移动任何字节，不改变状态；
  `removed`（relay 确认不存在）才清零；`verified` 为 held；其余为 uncertain。不同身份的旧尝试仍单独计数，直到确认不存在。
- `TD.uncertain` 使用合并后的状态，所以“部分上传后被拒”的对象会被对账：probe 为 partial → 清理并确认不存在 → 不再计数。
- 会话 baseline 按每个对象**最少**可能占用的字节登记（uncertain 计 0），当前占用按**最多**的计（uncertain 计计划字节）。
  这样无论对象最后是被清理还是被补全，账本的新增都不低于 relay 的真实新增。代价是：接续时若有不确定对象，它在被处理之前按本会话新增计数；
  它在任何新上传申请空间之前就会被对账（新保存点到来时 upkeep 强制先对账，final 申请空间时先对账）。

### 修复前后（审核的同一组输入：保存点 2,074 B，其中模型文件 800 B）

| 步骤 | 08e8f625 账本 / relay 实际新增 | 修复后 账本 / relay 实际新增 |
| --- | --- | --- |
| 第一次部分上传失败 | 2,074 / 800 | 2,074 / 800 |
| 同一对象重试被配额拒绝 | **0** / 800 | **2,074** / 800 |
| 下一个保存点上传完成 | 2,074 / **2,874**（旧对象的 800 B 一直留在 relay，没人计数也没人清理） | 2,074 / 2,074（旧对象已清理并确认不存在） |

多次交替（部分上传 → 被拒 → 又多传一个文件 → 被拒 → 成功）：08e8f625 在两次被拒后都计 0（relay 实际 800 和 874）；
修复后每一步都计 2,074，五次准入申请依次为 2,074、0、0、0、0（同一对象只计价一次）。
relay 确认对象不存在时（上传前就超时），两边都正确释放（账本 2,074 → 由新保存点占用，旧对象 0）。

接续时 baseline：final 的权重已到 relay、上传超时，新会话在同一 pod 上重新发送并发布 final、删除最后一个保存点。
08e8f625：账本新增 −2,074，relay 实际 −1,894（账本低于实际 180 B，即重传的部分没有计数）；修复后账本 +1,139，不低于实际。

每一步之后都核对了“账本新增不低于 relay 实际新增”，每个注入的故障都确认已触发。

## 3. 最晚上传开始时间的实际约束（P2）

`wait_deadline` 给出两个界：**等待的终点**（开始后 `final_room_wait_s`，且不晚于最晚开始时间）和**最晚开始时间**
（会话硬截止 − final 按最低速率上传和验证下载的时间 − 一次列表读取 − 收尾预留）。08e8f625 只执行了第一个：
锁空闲时 `_acquire_bounded` 立即拿到锁（这本身是对的），然后上传照常开始。

修复后两条规则分开执行：

| 情况 | 行为 |
| --- | --- |
| 不能再等，但仍在最晚开始时间之前（例如 `room_wait_s=0`、锁空闲、有空间） | 立即上传 |
| 已过最晚开始时间（不论锁是否空闲） | 不开始，`FinalTooLate` → 报 `RELAY_NO_TIME_FOR_FINAL`，final 留在 pod，最后一个有效保存点留在 relay |

检查位置：在锁内、任何字节移动之前；首次尝试和每次重试都检查；准入（可能要删除保存点腾空间，耗时）之后、`put` 之前再检查一次。
只剩 handoff 的 final（已验证）用它自己的最晚开始时间（不含复制时间）。训练失败后保存点镜像的最后一轮也用同样的界（`start_by`）。
没有延长任何等待，也没有放宽任何上限。

| 场景 | 08e8f625 | 修复后 |
| --- | --- | --- |
| 硬截止前 60 秒，最晚开始时间已过 2,340 秒，锁空闲 | 上传了 5 个文件 | 不开始，0 次上传 |
| 等待时间为 0，距硬截止 10 小时（最晚开始时间还有 33,600 秒） | 立即上传 | 立即上传，final 持久化 |

单元测试另外覆盖：首次尝试在界内失败、重试会在界外开始 → 不重试；准入耗时把时间推过界 → 不上传；保存点镜像 `start_by` 已过 → 不上传。

## 4. 原有 36 次演练与新增反例

**原有演练（两个独立进程、真实文件锁、真实账本、真实容量推导）：** 在本轮代码（`0087c0bd`，工作区干净）上重新运行全部
20 个场景、36 次运行，**36 次全部通过**；每个场景要求的故障都确认已触发；每一次 relay 操作之后，账本的计数都不低于 relay 实际新增的字节；
账本峰值 62,804,296,101 B，relay 实际峰值相同，都在容量 62,806,861,824 B 之内。同一份记录里，审核基准 `02f13c2b` 的 4 个反例 × 2 种顺序
重新运行，仍然 **0 / 8** 通过，失败原因与上一轮记录一致（`results/fl_relay_rehearsal.json` 已更新）。
演练里的 relay 替身已同步本轮 `relay.py` 的新语义（probe 返回 pointer、verify 区分 error 和 mismatch、remove 拒绝已发布其他文件的 prefix）。

**新增反例（`results/fl_model_safety.json`，真实 `relay.py`）：** 14 个场景，每个场景 R-FL 和 U-FL 各跑一次。

| 场景 | 类别 | 08e8f625 | 修复后 |
| --- | --- | --- | --- |
| 已交接 final，旧 `uploading` 证据 | 对照组 | 通过 | 通过 |
| 同上，叠加一次验证下载超时 | 反例 | 失败（final 被删，进入训练） | 通过 |
| 已交接保存点遇到同 prefix 不同权重（同一恢复身份） | 反例 | 失败（4 个文件被删） | 通过（采用） |
| 同上，恢复身份不同 | 反例 | 失败（4 个文件被删） | 通过（登记冲突） |
| 已交接 final 遇到身份冲突 | 反例 | 失败（被删并被另一份覆盖） | 通过（`FinalConflict`） |
| 完整上传后验证服务暂时不可用 | 反例 | 失败（被删，进入训练，不再计数） | 通过（停止该单元，保留并计数） |
| 部分上传后相同对象重试被配额拒绝 | 反例 | 失败（计 0，relay 800 B） | 通过 |
| 多次 uncertain 和 refused 交替 | 反例 | 失败（两次计 0） | 通过 |
| 远端确认对象不存在 | 对照组 | 通过 | 通过 |
| 接续时 baseline 下的 uncertain final | 反例 | 失败（账本低于实际 180 B） | 通过 |
| 新 pod 从旧证据接续（恢复后验证超时一次） | 反例 | 失败（relay 上没有保存点） | 通过 |
| 新 pod 从旧证据接续（final 申请空间） | 反例 | 失败（relay 上没有保存点） | 通过 |
| 最晚上传时间已过且锁空闲 | 反例 | 失败（上传了 5 个文件） | 通过 |
| 等待时间为零但剩余工作时间充足 | 对照组 | 通过 | 通过 |

合计：08e8f625 的 **11 个反例全部失败**，3 个对照组通过；修复后 **14 个场景全部通过**。

**回归测试：** `scripts/stages/stage-1/depth_recurrence/tests/test_model_safety.py`（25 个，含 relay.py 在 HF API 替身上的单元测试、
合并状态的 9 种顺序、baseline、P2 的 5 种时间情况、接续时列表读不到、上面全部场景、以及这份记录本身的检查）。
对 12 处新机制逐一做了变异（去掉其中一处，其余不变），**12 处全部被测试发现**；其中 3 处第一次没被发现（因为另一层保护也会兜住），
为它们分别补了只经过那一层的测试。

## 5. 训练计划和科学设计保持不变

- 两份训练计划重新推导后与已提交的逐字节相同：R-FL `77dc1252…`，U-FL `123b8cf3…`（与登记值一致）。
- `configs/`、计划目录和 `src/aadistill` 自 `08e8f625` 起没有任何改动（`git diff --stat 08e8f625 HEAD -- configs src/aadistill
  logs/stages/stage-1/depth_recurrence/plans` 为空）。
- 改动只在 relay 持久化、账本、接续和时间控制层：`relay.py`、`teacher_parent_initialization/train_driver.py`、
  `single_operator_budget/train_driver.py`、`shared/pod/parallel_units.py`，以及演练用的 relay 替身。没有改动任何科学设计、初始化、数据、
  损失函数、训练配方、映射或评测协议，没有取消任何身份验证，也没有修改任何已冻结的模型身份或历史证据。
- 容量推导没有改动：首次双路 59.49 GiB、单路 40.00 GiB、单路接续 8.47 GiB、双路接续 15.93 GiB、一路 final 已持久化另一路接续 8.47 GiB、
  仅评测 1.25 GiB，与上一轮相同。

## 6. 预算、relay 余量和 GPU 库存（2026-12-15 09:11–09:13 UTC，只读，$0）

汇总在 [`results/phase_b_readiness_2026-12-15T0913Z.json`](../../../../logs/stages/stage-1/depth_recurrence/results/phase_b_readiness_2026-12-15T0913Z.json)。
本轮只读取了报价（`fl_quote.py --live`，没有 `--write`），没有改写已接受的正式报价文件。

| 项目 | 读数 |
| --- | --- |
| 正式报价 | 预计 **$56.48**，单次及累计上限 **$71.9681**，收尾预留 **$1.00**，与已接受的相同 |
| 项目与余额 | 项目上限 $1,415，已计 $1,338.8648，剩余 **$76.1352**；账户余额 **$76.1433**；不需要提高上限，不需要充值 |
| launcher 预算检查（`launch.py budget --kind v3_mse_fl_train`） | `fundable: true`，`problems: []` |
| relay 余量 | **62.3 GiB**；launch 自己的 relay 门禁（`session.relay_room`）**ACCEPTED** 59.49 GiB，余约 2.8 GiB；门禁没有删除或写入任何东西 |
| L40S（[`results/l40s_offer_2026-12-15T0911Z.json`](../../../../logs/stages/stage-1/depth_recurrence/results/l40s_offer_2026-12-15T0911Z.json)） | Secure $1.09/GPU·h（上限 $1.11 之内）。单卡 `stockStatus` Low；**两卡同 pod 此刻没有库存状态**（上一轮 06:16Z 为 Low）；按数据中心，9 个里 4 个 Low（EU-NL-1、EUR-IS-1、OC-AU-1、US-MO-1），5 个无库存 |
| 账户资源 | 没有 pod，没有 network volume |

库存只是提示，以实际创建 pod 时的回复为准。两卡库存此刻为空不影响本轮结论：授权后按“任意数据中心、$0 等待库存”的规则获取。

## 7. 验证

（验证进行中：核心测试、受影响的实验测试和干净 git bundle 副本的结果，在下一个提交写入本节。）

## 8. 最终 HEAD 和仍存在的风险

**最终 HEAD：** 在验证完成后的提交写入本节。修复代码和测试在 `0087c0bd`；两份演练记录都从 `0087c0bd`（工作区干净）生成。

**仍存在的风险：**

1. **HF 的故障只在替身上模拟。** 本轮的替身比上一轮更接近真实：`relay.py` 本身是真实代码，只替换了 HF API。但真实 hub 的行为
   （提交后列表的一致性延迟、LFS 的细节）没有在真实 relay 上注入过。首次正式运行时，靠 `RELAY_*` 报警和 `relay_alerts.jsonl` 在线检查。
2. **状态无法确认时，单元会停下而不是继续。** 这是本轮的设计选择：已交接对象受保护、下载异常不作结论、最晚开始时间已过不再上传，
   对应的结果是 `RELAY_STATE_UNKNOWN`、`RELAY_IDENTITY_CONFLICT`（`FinalConflict`）、`RELAY_NO_TIME_FOR_FINAL`，该单元在本会话内停止，
   另一路不受影响。之后由人判断，或在下一次接续时重新读取 relay 再处理；下一次接续需要这次授权的 attempt 规则允许。
3. **冲突时采用另一个 attempt 的同 step 保存点。** 只在同一 prefix 已发布本单元同一 step、同一恢复身份（同配置、数据和初始化）的保存点时发生：
   它是同一单元在该 step 的另一条非确定性轨迹。若之后从它恢复，训练日志在这一步前后来自两条轨迹。这种情况只会在接续时 relay 列表读不到、
   单元重训了已交接的步数时出现，会报 `RELAY_IDENTITY_CONFLICT`。
4. **接续时的不确定对象先按本会话新增计数。** 它在任何新上传申请空间之前就会被对账；容量很紧时，第一次上传可能要等这次对账完成（同一轮内）。
5. **relay 只剩约 2.8 GiB 余量**（59.49 / 62.3 GiB）。发放授权前如有别的东西写入 relay，launch 门禁会拒绝。
6. **两卡 L40S 此刻（09:11Z）没有库存状态**，单卡为 Low。以实际创建 pod 时的回复为准。
7. 同一对象的删除连续失败 24 次、或完整对象的验证下载连续失败 24 次后，pod 不再尝试，该对象继续计数，留给下次 launch 前在 dev box 上处理。
