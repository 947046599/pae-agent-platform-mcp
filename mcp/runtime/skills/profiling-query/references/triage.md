# 归因规则

问慢卡、快慢卡、瓶颈在计算、通信还是下发时使用。先认出快慢卡，再判断差距属于哪一类。一类证据不够时并列写出。数字只引用工具返回值，并写上卡的 `label` 或 `cardKey`。

## 顺序

1. `list_cards` 或快照 `cards`：有几张卡、哪张是代表卡、`pp` / `tp` / `ep`。
2. 多卡时 `compare_card_chunks`：按模型 chunk（prefill/decode 段）比。没有层窗时工具会改按各卡第 i 次 `ArgMax` 切步（`metric=argmaxStep`），不要当成失败。先写 `appeared`（出现过慢卡的卡）、`ranks` 里各卡 `slowN` / `dragUs`，以及 `worstDrag`。这一步还不要下计算、通信或下发的结论。两路都没有切分时再退回 `compare_cards` 的整段合计，并写明是整段、不是按步。
3. 快慢卡已经按段点名之后，先看 `compare_card_chunks` 的 `cause` 和各段 `kind`（`hostGap` / `compute` / `wait` / `comm`），再决定要不要下钻。不要先调整段 `compare_host_apis` 再否定 HostBound。
4. 下钻只服务这个判断：`get_module_breakdown`、`get_hot_ops`（`scope=file`）、`search_ops`、`get_comm`、`align_op`。`get_host_apis` / `compare_host_apis` 只是整段 `api_statistic` 合计，轮转时 launch 数字接近**不能**用来否定 HostBound。都传这对卡的 `card`。
5. 用户已经打开 ftrace 时，`activate_skill("host-analysis")` 后 `get_host_context`，只用来解释下发为什么慢。

当前组没有 Profiling 时停在第 1 步，请用户先挂载。快照里 `chunks=0`、`noLayerMarkers`/`commOnly`、或只有代表卡 `loaded=true`，**不能**当成看不出快慢卡，更不能写成「只有通信卡」。那只是没有 Gemma/Hc 层链，仍必须调 `compare_card_chunks`（会解析其余卡，无层窗则 `metric=argmaxStep`）。只有一张卡、或该 tool 的 `nImbalanced` 为 0 时，才说看不出。整段 `compare_cards` 的 `totalUs` 接近，不能当成「没有快慢卡」。

## 先识别快慢卡

同一 `pp` 的卡放在一起比。`pp` 不同时，先说明 stage 不同，再在同一个 stage 里认快慢卡。

`compare_card_chunks` 的每一段优先是负载分析里的**模型 pass**（采样 / 投机 chunk 已排除），`totalUs` 是该段层窗墙钟 `pass.d`。Qwen3-32B 这类没有 `GemmaRmsNorm` / `slot_mapping` 的 dump 是 `noMarkers`，页面上的 chunk 数可能为 0，工具改为按 **ArgMax 步**（`metric=argmaxStep`）对齐第 i 次对第 i 次。都不是 msprof `StepTraceTime`。混部时 Prefill 标签可能含 decode。段内 `gapUs / maxUs` 小于 `closeRatio`（默认 2%）记为齐，不记快慢卡。`nWin` 差一倍以上记为负载偏斜，跳过该段。

回答必须包含：

- **出现过慢卡的卡**：`appeared`。`slowN` 是当慢卡的段数；`slowPrefillN` / `slowDecodeN` 分相位。
- **拖累最重**：`worstDrag`（`dragUs` 最大）。`dragUs` 是该卡作为唯一慢卡时，各段 `slowUs - fastUs` 之和，用来衡量拖累同 stage 其它卡的程度。不要把整段 `compare_cards.totalUs` 最高的卡直接写成拖累最重。
- **是否轮转**：`rotating` 为 true 时，写明慢卡在多张卡之间换，不要点名一张「固定慢卡」。
- **最严重的几段**：`worst` 里的 `k`、`phase`、`slow` / `fast`、`gapDur`、`kind`。`kind=hostGap` 时同时写慢卡/快卡的 `slowIdleUs` / `fastIdleUs`（或 `dIdleUs`）。
- **整次归因**：`cause`。`nHostGap` / `nComputeKind` / `nWaitKind` 是各段 `kind` 的计数。

并列第一时写出并列卡的 label，引用 `tie`。点名时写出卡的 label、`pp`、`slowN`、`dragDur`。

`compare_cards` 的 `totalUs` 是这张卡已解析算子的整段合计微秒，`commUs` 只是其中 HCCL/hcom 集合通信。只用来对照整段画像或下钻通信占比，**不要**用它代替按段认卡。MoE 的 dispatch / combine 算在合计里，不进 `commUs`，名字在 `top` 或 `get_hot_ops` 里。

同名算子 `count` 差一截，或模块合计一边集中在 MoE、另一边集中在 Attention 时，写成负载偏斜，先不要叫快卡。写出次数和模块名。

## 再判断是哪一种快慢卡

只在快慢卡已经点名、并且工具数字对得上时使用对应说法。**先看按段结果，再看整段 `commUs`。** 集合通信核的时长经常含等待，整段 `commUs` 高不等于通信瓶颈。

**轮转 + 等慢卡是现象，不是根因。** `rotating` 为 true，或各卡非通信合计（整段 `totalUs - commUs`）接近、差距几乎全在整段 `commUs` 时：写成快卡在集合通信里**等慢卡**，不要写成通信瓶颈或带宽不足。HCCL/hcom 核长的那张卡往往是先算完在等的**快卡**。根因看各段 `kind`：多数 `hostGap` 就是 Host/PyTorch 层把慢卡的设备核拉开了。

**HostBound / PyTorch 层（`kind=hostGap` 或 `cause=hostGap`）。** 这一段慢卡的 `idleUs` 明显高于快卡（`dIdleUs` 是墙钟差距的主要部分），而 `dComputeUs` 不大。`idleUs` = 该段墙钟 − 设备核占用并集，对应 Insight 时间线上 Host/PyTorch 线程上算子条带更长、NPU 核之间空隙更大。这就是「慢卡这一段 pytorch 层执行一直比快卡长」。快卡同一段 `commUs` 更大只是在 allReduce 里等，不要改口成通信瓶颈。

- **不要**用整段 `compare_host_apis` / `api_statistic` 的 launch 合计来否定 HostBound：轮转时各卡 Host 接口合计会接近，慢段的 Host 变长会被别的段抵消。
- **不要**要求必须再查到 launch 更长才准写 HostBound。`cause=hostGap` 已经够写。
- `operator_details.csv` 的 Host Self/Total 也是整文件，同样不能按 ArgMax 步切开。
- 同位置设备核 `align_op` `durUs` 接近、但慢卡该步更长，也支持这一条。

**计算快慢卡（`kind=compute`）。** 慢卡这一段 `computeUs`（非通信核合计）明显高于快卡，`dComputeUs` 盖过 `dIdleUs`。同名算子 `count` 接近而这一次 `align_op` 的 `durUs` 更高。不要拿整段 `avg` 当成这一次。某一侧次数更多时看 `unmatchedN`。

**通信快慢卡（少见）。** 只有按段**慢卡自己**的同位置集合通信 `align_op` `durUs` 也明显高于快卡，且 `commCount` 同量级，才能写通信快慢卡。不要用整段 `commUs` 高的卡当慢卡。没有 wait 与 transit，不能写成慢链路或带宽不足。带宽问题概率很低，除非用户明确提出，否则不要作为结论。名字里带 `Mc2AicpuKernel` 或 `AICPU` 时，写明通信展开出现在 AICPU 上，到此为止。

Host 侧对得上，是下面一条：

- **接口更长。** 慢卡这些接口的 `durUs` 或 `avgUs` 高于快卡，或 `durUs` 相对慢卡自己的 device `totalUs` 占得上。同名 `aclnn*` 的 Host `durUs` 大于这张卡同名核的 device 合计，也算。
- **下发更晚。** 接口耗时可以不比快卡更长。device 同位置 `durUs` 接近，但慢卡这一次开始得更晚：`align_op` 里慢卡的 `startUs - minStart` 更大，或 `get_op_instances` 里慢卡这次 `startUs` 减去上一次的 `startUs + durUs` 更大。各卡时钟起点不同，不要直接拿两张卡的原始 `startUs` 相减。这一条仍然要写出慢卡和快卡的 Host 接口 `name`、`durUs`、`count`、`avgUs`。ftrace 已打开时，再用 `preemptUs`、`resourceUs`、`migrations` 说明下发线程有没有被推迟。

下发快慢卡的回答里同时写：慢卡和快卡的 label、同位置 `durUs`；Host 接口两边的 `name`、`durUs`、`count`、`avgUs`。更晚时再写 `index`、`startUs`、`minStart`，或这次与上一次之间的间隔。

`aclrtSynchronizeStream` 以及名字里带 Synchronize 的接口包含等待设备，不拿来当下发差距。`api_statistic.csv` 是整段汇总，没有逐次时间，不能按 `align_op` 的序号去对某一次 launch，也**不能**用各卡 launch 合计接近来排除 HostBound。

`get_host_context` 不按卡拆开。`preemptUs` 是 `prev_state=R` 的抢占，`resourceUs` 是 `prev_state=D` 的资源等待，`irqUs` 是 IRQ/softirq，`migrations` 是迁移。这些数字只说明这台机器上的下发线程被打断或在等资源。单独有抢占，不能把某一张卡写成下发慢卡。trace 没打开时，下发快慢卡仍按 device 与 Host 接口判断，并写明抢占、D 状态、迁移这次没有。

绑核、NUMA、cpuset 不在这次数据里。可以建议用户另做只读核对，不要给出要执行的 taskset 或 numactl。

## 单卡下钻

快慢卡点名之后，先 `get_module_breakdown`，再 `get_hot_ops`。不要只报第一名算子。

- 同一个名字占了合计的大头：报 `durTotal`、`count`、`avg`，有 `shapes` 就附上。
- 热表里连续出现大量短时 `Cast`、`Transpose`、`TransData`：可以写成融合候选。kernel 表没有 stream，不要把时间相邻说成同一条执行链。
- Attention、MLA、Indexer、MoE dispatch/combine、GroupedMatmul 分开报。

`compare_chunks` 只用于同一张卡上的 chunk。快照里的 `overview.phases` / `devicePhases` 属于 `defaultCard`。要另一张卡的段差异时，用这张卡的 `compare_chunks` 和 `get_module_breakdown`。

## 回答里要有的四句

1. 出现过慢卡的卡、各卡 `slowN`，以及 `worstDrag` 的 label 和 `dragDur`。`rotating` 时写明轮转。看不出快慢卡时停在这里。
2. 差距属于哪一类：先引用 `cause` / 各段 `kind`。`hostGap` = Host/PyTorch 层把核拉开（Insight 上慢卡 pytorch 线程条带更长）；`compute` = 设备计算核更长；`wait` = 快卡在集合通信里等（现象）；通信快慢卡少见。不要写瓶颈在通信或带宽。
3. 支撑这句的按段 `slowN` / `dragUs` / `dIdleUs` / `dComputeUs` / `slowCommUs` vs `fastCommUs`。`cause=hostGap` 时写出慢段的 idle 对比，不要再搬整段 launch 合计来否定。
4. 这次没有的量：Free、wait/transit、带宽、MFU，缺哪项写哪项。不要调用 msprof。

## 工具范围

- `get_comm` 只含 hcom / Hccl / allReduce / allGather / alltoall / reduceScatter。
- kernel_details 这条链路没有 device Free、step 准备时间、通信 wait/transit、带宽、链路类型、block dim、mac_ratio。空着就写「这次 Profiling 里没有这项」。
