# 查询用法

快照已含：数据集概览（含 Prefill/Decode 相位计数与均时 `overview.phases`）、`devicePhases`（调度混合档用）、当前树选中范围的模块/热算子 Top8、整份文件热算子 Top8、各 chunk 模块合计（最多 6 个）。

- 问整体 / 全文件 / 整份 Profiling：用 snapshot 的 `overview`、`hotOpsFile`、`chunkModules`，不要只用当前层或当前 chunk。这些数字属于 `defaultCard`。
- 快照 `cards` 列出每张卡的 label、pp/tp/ep、是否代表卡。`loaded=false` 只表示算子明细还没展开，传 `card` 后工具会按这张卡解析。
- Prefill / Decode **段耗时**用 `devicePhases` / `overview.phases`（NPU chunk，不是请求 TTFT/TPOT）。混部 Prefill 标签可能含 decode。未传 `card` 时这是默认卡的段耗时。
- 快照不够时再调工具：更多热算子 `get_hot_ops`（整体 `scope=file`）；按名/shape 搜 `search_ops`（整体同样 `scope=file`）；其它 chunk/层 `get_module_breakdown` 或 `get_hot_ops`；chunk 对比 `compare_chunks`。要另一张卡时都传 `card`。
- 多卡对比用 `compare_cards`（含 `pp`、`totalUs`、`commUs`）。问快慢卡用 `compare_card_chunks`（`slowN` / `dragUs` / `appeared` / `cause` / 各段 `kind`），不要只用整段合计。`kind=hostGap` 是该段 Host/PyTorch 空隙更大。通信分析用 `get_comm`，每张关心的卡传一次 `card`。问慢卡或瓶颈时先读 `references/triage.md`。同一位置的同名算子用 `align_op`。单卡每次调用用 `get_op_instances`。Host 接口（api_statistic.csv）用 `get_host_apis` / `search_host_apis` / `compare_host_apis`：这是整段合计，轮转时 launch 接近不能否定 HostBound。整段 `commUs` 高不要写成通信瓶颈。线程抢占、D 状态、迁移只来自 `get_host_context`，不按卡拆开。
- 不要调用 `get_overview`。引用数字时带上范围（哪张卡 / 哪个 chunk / 层）。
