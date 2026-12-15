# V3-MSE-FL 阶段 B：模型安全与容量计数修复（审核 08e8f625 和 a77acf57）

**状态：READY_FOR_REVIEW。** 分支 `research/reasoning-inheritance`。两轮审核基准依次为 `08e8f625`（第 1–6 节）和
`a77acf57`（第 7–8 节）；最终 HEAD 见第 11 节。没有合并 main，没有签发正式授权，没有创建任何付费资源，
没有运行训练、GPU canary 或评测。

两轮都只做维护者授权的 $0 工程修复和验证。上一轮的保存可靠性修复（已通过独立审核）见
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

## 7. 第二轮修复（审核 a77acf57）

维护者接受了第 1–6 节的修复方向和反例结果，并指出四个剩余问题，另加一条项目规则。
修复前后的对照在 [`results/fl_model_safety_a77acf57.json`](../../../../logs/stages/stage-1/depth_recurrence/results/fl_model_safety_a77acf57.json)：
同一组输入，用审核基准 `a77acf57` 和修复后的 `e9650d95` 各跑一遍（各自独立进程，`relay.py` 真实运行，只替换 HF API）。
全部 19 个场景里，`a77acf57` 在本轮 5 个新反例上**全部失败**，第一轮的 14 个场景仍然通过；`e9650d95` **19 个全部通过**。

### 7.1 采纳已发布 checkpoint 前核对真实内容

**根因：** `relay.probe` 对非 LFS 的小文件只比较大小。大小相同、内容不同（例如 `resume_identity.json`、模型配置）的文件会被判为
complete，接着按 pointer 自称的哈希被采纳为 verified、已交接，旧的合法 checkpoint 随即作为“被取代”删除。

**修复（沿用现有 relay 机制，没有新增验证框架）：**
- `probe`：LFS 文件仍只用服务端的 SHA256（不下载几 GB 权重）；小文件下载内容并计算 SHA256 后比对（几百字节）。
- 只有这种按内容核对过的 complete 才能被采纳：对账、foreign 处理、`restore_savepoint` 都是如此，dev box 的 reclaim 也一样
  （它会删除被取代的保存点，现在先按内容核对要保留的那个）。
- `restore_savepoint`：列表里的保存点先核对内容才算候选。选中的那个下载并逐文件重新哈希**之后**，才改写证据、
  把列表里的保存点登记为已交接。这样，一个没有证明可恢复的 checkpoint，绝不会让最后一个合法 checkpoint 变得可删除。
- 列表里有发布的保存点，但都不完整、又没有别的可恢复保存点时，报 `CheckpointIncomplete` 并停止，不从 0 步重训。

**反例（小文件内容改变但大小相同）：** 7,728 已交接；8,832 上传并交接后，7,728 的删除没有完成，所以两者都在 relay 上。
证据是在 8,832 上传中途拉回的。之后把 relay 上 8,832 的 `resume_identity.json` 改成同样大小的其他内容，新 pod 上由 final 申请空间。

| | a77acf57 | 修复后 |
| --- | --- | --- |
| 8,832 是否被采纳 | 采纳（按大小判为 complete） | 不采纳（内容不符，作为冲突保护） |
| 最后一个合法 checkpoint 7,728 | **被删除**，relay 上只剩被改动的 8,832 | 保留，未发出任何删除 |

### 7.2 final 存在但不完整时的接续

**根因：** `final_record` 只认 `present` 的 pointer。远端已经发布、但文件缺失的 final 被当成“没有 final”，
`run_unit` 于是直接进入训练分支，没有任何报告。

**修复：** final 的状态分为五种（`train_driver.published_finals` / `final_record`）：

| 状态 | 处理 |
| --- | --- |
| 确认不存在（列表读到了，没有 final） | 照常：pod 上有 final 就上传，否则训练 |
| 完整可复用（恰好一个，每个文件都按内容核对过） | 采用，只补完没有完成的评测 |
| 存在但不完整 | `FinalIncomplete`，按下一段的顺序处理，报 `RELAY_FINAL_INCOMPLETE` |
| 读取失败（列表或 final 的文件） | `ListingUnreadable`，单元停止 |
| 冲突（两个完整的 final，或其他字节） | `DriverError` 或 `RELAY_IDENTITY_CONFLICT`，单元停止，不删除 |

不完整的 final（`settle_incomplete_final`）依次尝试：
1. **修复已有 final。** 只缺文件、没有其他字节，且缺的每个文件本 pod 或证据里都有、哈希与记录一致
   （final 模型目录、pod 或证据里的完成记录）时：只把缺的文件发到原 prefix（经账本准入），再整体核对，然后采用。
2. **从合法 checkpoint 恢复。** 不能修复时，恢复证据或 relay 上最新的、完整的保存点（下载并重新哈希），从它训练剩余步数。
   这一步会在单元记录中写明（`final_incomplete`、`restored_savepoint`）。不完整的 final 不删除；证据中指向它的 `final.json` 另存为旁边的文件。
3. **都不行就停止。** 绝不在一个已发布的 final 上从 0 步重训，什么都不删除。

**反例（本地没有最新 evidence，远端有不完整的 final pointer）：** 新 pod 的证据是训练结束后、final 上传前拉回的，没有 `final.json`。

| 远端 final 缺什么 | a77acf57 | 修复后 |
| --- | --- | --- |
| 完成记录（证据里有） | 直接进入训练，没有任何报告 | 用证据里的完成记录补齐，核对后采用，进入评测 |
| 权重，且 8,832 仍在 relay 上 | 直接进入训练，没有任何报告 | 报 `RELAY_FINAL_INCOMPLETE`，从 8,832 恢复训练，并写入记录 |
| 权重，且没有可恢复的 checkpoint | 直接进入训练（从 0 步） | 报警并停止，不训练，不删除 |

### 7.3 共享 LFS 对象下的容量账本

**根因：** 账本按逻辑 checkpoint 计数。两个 checkpoint 共用一个 LFS 对象（或同一内容的小文件）时，删除其中一个，
`relay.remove` 会保留仍被引用的对象，实际只释放了一部分；账本却释放了这个 checkpoint 的全部逻辑大小，低于真实占用。

**修复（最小实现，按唯一物理对象计价）：** `occupancy` 把每个计数对象的文件按内容 SHA256 去重后求和
（hub 每个 sha256 只存一个 LFS 对象，git 每种内容只存一个 blob），当前占用和会话 baseline 都这样算，跨单元也只算一次。
按对象的条目仍然保留，用于同一对象重试的抵扣。uncertain / refused 的合并规则不变。

**反例：** 1,104 和 2,208 的 trainer state 是同一个 LFS 对象，resume identity 是同一个 blob。新会话登记 baseline 时两者都在
（1,104 的删除此前失败）；然后删除 1,104，再上传同样共享这些对象的 3,312。

| 步骤 | a77acf57（账本 / relay 实际新增） | 修复后（账本 / relay 实际新增） |
| --- | --- | --- |
| 会话开始 | 0 / 0 | 0 / 0 |
| 删除 1,104（共享对象保留） | **−2,074** / −800 | −800 / −800 |
| 上传 3,312（与 2,208 共享） | **−2,074** / −800 | −800 / −800 |

### 7.4 跨 attempt 恢复时的训练轨迹证据

允许并优先从以前 attempt 的合法 checkpoint 恢复，不要求 bitwise 确定性。只用现有训练日志和恢复证据，没有新增轨迹管理框架：

- **恢复标记。** 训练器启动前，driver 在训练器自己的日志（`train_log.jsonl`）里写一行 `resume_source`（训练器从不读取它）。
  它记录本 attempt、恢复的 step、恢复的 checkpoint（tag、写它的 attempt、文件身份 digest、`resume_identity.json` 的 sha256），
  或第 0 步的初始化。`restore_savepoint` 的返回值同样记录这些字段。
- **resume identity 的核验。** 由已有机制完成：`relay.get` 恢复时逐文件重新哈希；训练器加载时比对 resume identity，不一致即拒绝。
- **有效轨迹。** `a1_units.effective_trajectory` 按这些标记（以及没有标记的旧日志里的 `resume_loaded`）把日志分段。
  从最后一段往回走：在第 N 步恢复的一段，接续的是写出那个 checkpoint 的 attempt 的那一段，且只取它到第 N 步为止的行。
  其余带 step 的行都属于被放弃的轨迹（某个 attempt 越过最后一个 checkpoint 训练的步数，或同一 step 另一个没有被采用的 checkpoint 所在的轨迹）。
  来源 attempt 的日志不在本日志里时，记为缺口，绝不用另一条轨迹的行补上。
- **消费者。** 正式 loss curve 和训练统计（`v3_mse_result.training`）以及 driver 的训练统计（`a1_units.train_telemetry`）
  只读有效轨迹，并附上 `trajectory`（各段、被放弃的行数、缺口）。没有恢复的日志原样不变，V3-MSE-R 的日志没有恢复，其结果不受影响。
  最终模型证据本来就对应最后一次恢复：训练器写的 `run_completion_resume_step<N>.json`，再加上本条的恢复标记。

### 7.5 项目规则（AGENTS 4.1）

把维护者的决定写入通用实验规范 4.1：多 seed 模型比较可以先完成 seed 1 的完整训练和评测；seed 1 明显劣于对比模型时可以不启动 seed 2，
停在 review。不设跨实验的统一晋级阈值，单 seed 结果不作为确认性证据，已登记的计划不变。`AGENTS.md` 的 4.1 索引同步更新。
本轮 Phase B 仍只训练 seed 20260726，冻结计划不变。

## 8. 存储容量与费用（维护者决定 2026-12-15）

**项目规则：** 新增 [AGENTS P8.5](../../../agents/1-development-principles.md#p85-storage-capacity-and-cost)（存储容量与费用），
索引和 “Read before” 表同步更新。要点：
- 先用已有存储。Container Disk、Volume Disk、Network Volume 的容量各自是独立的授权边界。
- 容量不足时先清理、复用，不删必要 checkpoint 和有效证据，不降精度。
- 磁盘按真实文件大小、峰值和余量确定。扩容申请要写明当前容量、峰值、缺口、最低扩容量和费用。
- 存储费用全部进入累计账本。

复用现有 launcher 校验，在预检查里加了一项 `the_storage_is_the_kinds`：Container Disk 大于该 kind 自己的大小时拒绝，
挂载授权里没有点名的 Network Volume 时也拒绝。

**Phase B 的 Container Disk**（[`results/phase_b_storage_2026-12-15.json`](../../../../logs/stages/stage-1/depth_recurrence/results/phase_b_storage_2026-12-15.json)）：

| 项目 | 大小 | 依据 |
| --- | --- | --- |
| 两路共享（镜像和环境、Teacher Qwen3-4B 权重、A-MIX 数据包、评测 battery） | 28.6 GB | 两份计划的 `data_dir` 相同；同一 pod 只下载一份 Teacher；镜像和环境约 20 GB 是唯一的估计值 |
| 每路峰值 | 58.8 GB | 初始化 4.0 GB；trainer 写下一个保存点、还没删除上一个时同时有两个（2 × 20.9 GB，`keep_last 1`）；验证下载时的单个最大文件 12.9 GB（逐个文件下载到本单元的临时目录）；评测包是硬链接，不复制 |
| 双路峰值（假设两路同时到达峰值） | **146.2 GB / 300 GB**，余 153.8 GB | 同步放行使两路的保存点落在相同的 step |
| 单路接续峰值 | **87.4 GB / 150 GB**，余 62.6 GB | |
| 300 GB 的费用 | 约 $0.041/h；预计 $1.05，按上限 $1.23，已含在正式报价里 | 降到 200 GB 只省约 $0.35 |

结论：保留双卡 300 GB、单路接续 150 GB，作为本轮上限，不扩大。不创建 Network Volume，不购买 HF 存储。

**历史存储审计（只读，$0）：**
- Network Volume：provider 从 2026-06-01 起共计费 10 个，合计 $21.9999。
  - 有存储记录的 8 个都由维护者决定并入账。唯一一次扩容是 am5m373kuq 在 2026-10-30 从 30 GB 扩到 55 GB，
    有维护者 2026-10-29 Research A 阶段批准，并在其预算里预留 $3.50。计费中记录的容量与记录一致，没有其他容量变化。
  - 另外 2 个（59qt99zeg5 40 GB、a0zqgxsm7p 10 GB，2026-09-22 至 24，共 $0.105）是 C2 行为评测的临时 staging volume，
    已在 2026-10-27 的会计审计中归属到它们的验证记录。
  - 所有 volume 都已在 2026-11-14 之前删除，当前账户没有 volume，也没有 pod。
- Container Disk：所有运行记录中，绝大多数不超过 150 GB。超过的只有两类：
  - 3 次 MC1 A100 会话用了 160 GB，是配置默认值，已计入各自的 all-in。
  - 1 次 Phase D2 搜索（2026-10-15）用了 400 GB，在获批会话的计价条款里（`container_disk_gb 400`），实际磁盘费 $0.2685 已入账。
- 累计：provider 计费合计 $1,338.8563（其中 volume $21.9999），累计账本已计 $1,338.8648，每一笔存储费用都在账内。
- **结论：没有发现未经授权的创建或扩容。**

## 9. 预算、relay 余量和 GPU 库存（2026-12-15 09:55–09:56 UTC，只读，$0）

汇总在 [`results/phase_b_readiness_2026-12-15T0956Z.json`](../../../../logs/stages/stage-1/depth_recurrence/results/phase_b_readiness_2026-12-15T0956Z.json)。

| 项目 | 读数 |
| --- | --- |
| 正式报价（只读，没有 `--write`） | 预计 **$56.48**，单次及累计上限 **$71.9681**，收尾预留 **$1.00**，不变 |
| 项目与余额 | 项目上限 $1,415，剩余 **$76.1352**，余额 **$76.1433**；launcher 预算检查 `fundable: true`，`problems: []` |
| relay | 余量 **62.3 GiB**；launch 自己的门禁（这次会先跑按内容核对的 reclaim）**ACCEPTED** 59.49 GiB；FL 两路在 relay 上没有保存点，reclaim 没有删除任何东西 |
| 容量计算 | 首次双路 59.49、单路 40.00、单路接续 8.47、双路接续 15.93、一路 final 已持久化另一路接续 8.47、仅评测 1.25 GiB，与上一轮相同 |
| FL 两份初始化在 relay 上 | 都是 **complete**：权重用服务端 SHA256 核对，配置下载后按内容核对；init 记录的 sha256 与计划登记值一致 |
| L40S（[`results/l40s_offer_2026-12-15T0956Z.json`](../../../../logs/stages/stage-1/depth_recurrence/results/l40s_offer_2026-12-15T0956Z.json)） | $1.09/GPU·h；单卡和两卡同 pod **此刻都没有库存状态**（09:11Z 时单卡还是 Low）；9 个数据中心里只有 EUR-IS-1 显示 Low |
| 账户资源 | 没有 pod，没有 network volume |

两份 Phase B 训练计划重新推导后仍然逐字节一致：R-FL `77dc1252…`，U-FL `123b8cf3…`。

## 10. 验证

所有修复完成后只做了一次最终验证。核心测试和受影响的实验测试在 `c9e1afb9` 上运行（全部修复加报告）。其中发现的 3 个失败
只涉及一个测试替身，修复为 `122d0cb0`，只重跑了受它影响的部分。

| 验证 | 结果 |
| --- | --- |
| 核心测试（`pytest`，`tests/`，含 architecture 和 docs） | **4,376 通过，0 失败，50 跳过**，15.5 分钟（`c9e1afb9`；之后只改了 scripts 下的一个测试文件，核心测试不受影响，直接复用） |
| 受影响的实验测试（`c9e1afb9`） | **1,180 通过，17 失败，14 跳过**，12.2 分钟。范围：depth_recurrence、depth_margin_selection、depth_merge、single_operator_budget、teacher_parent_initialization、scripts/shared、maintenance/migration，以及引用本轮改动（launcher 预检查、`train_telemetry`）的历史测试文件 |
| 其中由本轮引起的 3 个 | `test_relay_capacity` 的测试替身给每个文件同一个 sha256，账本按内容去重后把所有文件算成了一个对象。替身改为每个文件各自的内容代理（`122d0cb0`），**9/9 通过** |
| 其余 14 个（与本轮无关，单独登记） | 4 个是之前已登记的（artifact registry identities、info architecture ×2、owner index readiness）。另外 10 个在本次新纳入的历史测试里：tool_pilot ×4（冻结的生成协议 sha256）、test_ders（`configs/.../depth_margin_selection` 自 `f8fee05e` 有改动）、test_be_session 和 test_ae_session（计划与上限）、test_continuation_rehearsal、test_phase_c2_run_ownership（runner 源码文本）、test_research_a_closure（暂停说明文本）。在 `a77acf57` 的 worktree 上同样失败，与本轮改动无关 |
| 干净 git bundle 副本（`122d0cb0`） | 本轮相关测试 **206 通过**；两份训练计划重新推导**逐字节相同**；kind conditions 与 dev box 上计算的**相同**；测试前后工作区不变 |
| 本轮新增和改动的测试（`122d0cb0`） | test_model_safety 32 个、test_relay_reliability、test_parallel_units、test_study_engineering、test_relay_capacity：**118 通过** |
| 针对性变异 | 4 处新保护各去掉一次（小文件按大小、不完整 final 当作没有、逐对象计数、读整份日志），**都被测试发现** |
| 演练 | 原有 20 个场景、36 次运行，在 `e9650d95` 上 **36/36 通过**，账本始终不低于 relay 实际占用；审核基准 `02f13c2b` 仍是 0/8。运行期间工作区里只有 `study_engineering.py`（launcher 预检查）未提交，演练不经过它 |
| 新反例 | 第 7 节：`a77acf57` 上 5 个新反例全部失败，`e9650d95` 上 19 个场景全部通过 |

真实读数（只读，$0）：FL 两份初始化在 relay 上 complete。这次用的是真实 hub 上的新 `probe`：权重用服务端 SHA256，配置下载后按内容核对。
launch 自己的门禁（先跑按内容核对的 reclaim）ACCEPTED，预算检查 fundable。

## 11. 最终 HEAD、剩余风险和结论

**最终 HEAD：** 包含本节的提交（推送到 `research/reasoning-inheritance`，回复中给出 hash）。
代码和测试的最终状态是 `122d0cb0`；第二轮的修复在 `e9650d95`，P8.5 和 launcher 存储门禁在 `c9e1afb9`。没有合并 main。

**结论：READY_FOR_REVIEW。** 本轮没有签发正式授权，没有创建付费资源，没有启动训练、GPU canary 或评测。
科学设计、训练计划（逐字节一致）、预算、正式报价和模型结构都没有改变。

**仍存在的风险：**
1. **HF 只在替身上注入过故障。** `relay.py` 是真实代码，只替换了 HF API；新的按内容核对的 `probe` 也已经对真实 hub 只读跑过两份初始化。
   首次正式运行时，靠 `RELAY_*` 报警在线检查。
2. **状态无法确认时单元会停下。** 这是有意的取舍。停止的情况包括：
   - 不完整的 final 既不能修复、也没有可恢复的 checkpoint；
   - relay 上只有不完整的保存点（`CheckpointIncomplete`）；
   - 读不到、身份冲突。

   这些情况都不删除、不从 0 步重训，留给人判断或下一次接续。
3. **从合法 checkpoint 恢复时会多出一个 final。** 不完整的已发布 final 留在 relay 上，不删除；重训得到的新 final 写到它自己的 prefix。
   以后接续时，列表里一个完整、一个不完整，会采用完整的那个；不完整那份占用的空间要等人处理。
4. **跨 attempt 恢复的轨迹可能有缺口。** 来源 attempt 的日志不在本日志里时，有效轨迹里会出现一段缺口，记录在 `trajectory.gaps`，不会用别的轨迹补上。
5. **余量很小。** relay 只剩约 2.8 GiB（59.49 / 62.3 GiB）。
   L40S 在 09:56Z 单卡和两卡都没有库存状态，以实际创建 pod 时的回复为准；按规则 $0 等待库存，可以用任意数据中心。
6. **磁盘峰值里有一项估计值。** 镜像和环境按约 20 GB 估计；即使翻倍，300 GB 仍有 130 GB 以上的余量。
7. 14 个与本轮无关的历史测试失败，已单独登记，不在本轮范围内。

## 12. 最后两个恢复路径修复（审核 649a0034）

维护者接受了第 7–11 节的结果、Phase B 科学设计、两份冻结计划和正式报价，并要求先完成下面两项定向修复，测试通过、实时预算和资源门禁满足后直接开始正式 Phase B。代码在 `c592c69b`。

### 12.1 A：恢复时不跳过不完整的已发布 checkpoint

- **根因：** `restore_savepoint` 遇到列表里 `present=False` 的指针（文件缺失）直接跳过，不记入 `not_restorable`。本地没有最新 evidence 时，relay 上只有一个缺文件的已发布 checkpoint，函数返回 None，单元从 step 0 重训。另外 evidence 自己的保存点不做核对：最新一个不完整时，下载失败直接停止，不会退回较早的合法 checkpoint；接续开头的待删重试还会先把较早的那个删掉。
- **修复：**
  - 每个候选分四种状态：确认不存在、存在但不完整（缺文件、未验证的指针、其他字节、或 evidence 记录的对象在 relay 上不全）、读取失败、完整可恢复（`published_check`：LFS 用服务端 sha256，小文件按内容）。
  - 恢复最新一个完整的；较新的不完整的被跳过并记录（`listed_not_restorable`）。
  - 没有完整的：读不到 → `ListingUnreadable`；不完整 → `CheckpointIncomplete`；只有列表读到且为空、evidence 也没有记录时才返回 None。比恢复点更新的 evidence 记录读不到时也停止（它的状态未知，轮转会把它当成较新的持久保存点）。
  - evidence 里被核对为不完整的记录标为 `relay_incomplete`。它不再算持久保存点：不取代任何保存点（`superseded`、`last_durable_step`），轮转不会因为它删掉刚恢复的那个，下一轮也不在它的 prefix 上写入。记录和 relay 上的字节都保留。
  - 接续开头只重试“被较新保存点取代”的待删项，并且先核对那个较新的保存点是否完整（只在有待删项时读一次）；不完整就全部推迟。
- **修复前后（同一组输入，两路各一次）：**

  | 场景 | 649a0034 | 修复后 |
  | --- | --- | --- |
  | 本地没有最新 evidence，relay 发布的 8,832 缺 trainer state | 返回 None，从 step 0 重训 | `CheckpointIncomplete` 停止；不删除任何东西 |
  | 同上，7,728 仍完整 | 恢复 7,728，但 8,832 没有任何记录 | 恢复 7,728，8,832 记入 `listed_not_restorable` |
  | evidence 持有 7,728（待删）和 8,832，8,832 在 relay 上不完整 | 接续先删掉 7,728，随后 8,832 下载失败，单元停止，没有任何合法 checkpoint | 待删推迟；恢复 7,728；8,832 标为 `relay_incomplete`；下一轮轮转保留 7,728 |

### 12.2 B：本地 verified final 不绕过 relay 核对

- **根因：** `final_record` 遇到 evidence 里 `verified=True` 的 final 直接返回。接续时，旧 evidence 的交接状态让开头的待删重试（`final_is_published`）和 `publish` → `retire_save_points` 删掉保存点，而 relay 上的 final 可能已经不完整。
- **修复：**
  - 接续时 evidence 的 final 也走 `published_check`（只读列表和小文件，不下载权重）和五种状态：完整 → 用它；读不到 → 停止；缺文件或其他字节 → `FinalIncomplete`（来源 evidence），由 `settle_incomplete_final` 修复、从合法 checkpoint 恢复，或停止。
  - 核对出不完整时，evidence 的 final 先标为 `relay_incomplete`：`final_is_published` 为假，不在它下面退役任何保存点。
  - 接续开头不再重试“被 final 取代”的待删项；它们在 final 核对通过之后才退役（`publish`、`relay_upkeep`）。
  - `restore_final` 自己下载并重新哈希每个文件，不重复核对（`check=False`）。
- **修复：只写缺失文件。** `_repair_final` 在 relay 锁内重新读取一次：要发送的文件必须正好是仍然缺失的那些，路径上没有其他字节，prefix 下没有多余文件；否则不发送。发送的每个文件都是原记录里同一 sha256 的本地字节，`put` 只写不存在的路径，结果中有 `foreign` 即判为失败。测试中把“缺失”路径换成其他字节后，修复拒绝发送，那份字节保持不变。
- **容量：**
  - 账本按内容计数时，跳过 relay 被读到没有的文件（`relay_incomplete.missing`），会话 baseline 也同步去掉（`RelayLedger.rebase`：baseline 只保留每个对象现在仍计入的文件；之后删除的对象保留它被删除的抵扣；会话中新增的不进入 baseline）。标记与 rebase 在 relay 锁内一起完成。
  - 修复按实际发送的字节申请空间，不用原记录的大小抵扣。
  - 从 checkpoint 恢复后留在 relay 上的不完整 final（evidence 中改名为 `final_incomplete_<utc>.json`）继续计入占用。
- **修复前后：**

  | 场景 | 649a0034 | 修复后 |
  | --- | --- | --- |
  | evidence 中 final 已 verified 并交接，relay 缺权重，8,832 待删但仍完整 | 接续先删掉 8,832；单元把缺权重的 final 当成完成，直接去评测 | 不删 8,832；报告 `RELAY_FINAL_INCOMPLETE`；从 8,832 恢复并训练剩余步数；不完整的 final 留在 relay 上并继续计数 |
  | 同上，relay 缺完成记录（evidence 持有） | 删掉 8,832；缺完成记录的 final 直接评测 | 只补发完成记录，核对完整后评测；8,832 在 final 完整之后才退役 |
  | 两种情况下的账本 | 与 relay 一致（−2,074 B） | 与 relay 一致；登记 baseline 后，账本计数始终不低于 relay 实际增加的字节 |

记录：`logs/stages/stage-1/depth_recurrence/results/fl_model_safety_649a0034.json`（`fl_model_safety.py --review-base`，`relay.py` 为真实代码，只替换 HF API）：649a0034 在 5 个新反例上全部失败，修复后 24 个场景全部通过。

### 12.3 验证（只做定向测试）

- `test_model_safety.py`：41 项通过，其中本轮新增 8 项：上面三个恢复场景、两种 final 场景、`final_record` 的核对、修复只写缺失文件、账本 rebase，以及本轮的修复前后记录。
- 恢复和容量相关的回归：217 项通过（takeover、TPI1、parallel_units、relay 可靠性、model safety、FL、relay capacity、pair session、depth_merge、SOB1）。
- 按维护者要求，没有重跑核心全量测试、36 次演练、mutation testing、历史实验测试或 GPU canary；之前已通过且不受影响的结果沿用。
- 冻结计划逐字节不变（`77dc1252…`、`123b8cf3…`）。Teacher lineage、初始化、数据、packing、loss 和评测协议都没有改动：本轮只改了持久化代码（`train_driver` 两个文件、`parallel_units`）、测试替身和测试。
