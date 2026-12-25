---
name: "profiling-query"
description: "查询浏览器本地已导入的昇腾 Profiling：热算子、模块拆分、chunk 对比，并按卡查看通信、多卡差异和 Host 接口。用户问算子耗时、层、MoE、chunk、多卡对比、通信、快慢卡，或瓶颈在计算、通信还是下发时使用。先认快慢卡，再判断计算、通信或下发，顺序在 references/triage.md。数据留在浏览器。"
---

# Profiling 本地查询

按需激活。工具在浏览器执行，只读**当前数据组**已挂载的 Profiling。没有当前组或本组未挂 Profiling 时 tool 会返回 error，请用户先在工作台处理。

问慢卡、快慢卡、瓶颈在计算、通信还是下发时，先读 `references/triage.md`（`read_skill_file`，id=`profiling-query`，path=`references/triage.md`），再按其中顺序取证。先用 `compare_card_chunks` 按模型 chunk 统计每段快慢卡、`slowN` / `dragUs`，并看 `cause` 与各段 `kind`。`kind=hostGap`（慢卡 `idleUs` 更大）就是这一段 Host/PyTorch 层执行更长，把设备核拉开了；快卡 `commUs` 高是在等。整段 `commUs` 高多半是等待，不要写成通信瓶颈或带宽不足。不要只用 `compare_cards` 的整段 `totalUs` 点名一张慢卡。不要用整段 `api_statistic` / `compare_host_apis` 的 launch 合计接近来否定 HostBound（轮转时会被抵消）。

详细用法见 `references/query.md`（path=`references/query.md`）。

## 工具

- 热算子 → `get_hot_ops`（整体传 `scope=file`；其他卡传 `card`）
- 模块耗时 → `get_module_breakdown`（指定 chunk 时传 `chunkK`，其他卡传 `card`）
- 按名 / shape 搜 → `search_ops`（其他卡传 `card`）
- chunk 对比 → `compare_chunks`（其他卡传 `card`）
- 卡列表 → `list_cards`。快照里的 `cards` / `defaultCard` 已够用时不必再调
- 通信核 → `get_comm`（传 `card` 看指定卡）
- 多卡对照 → `compare_cards`（传 `a`/`b` 或 `cards`；都不传时最多对比 8 张卡的总耗时、通信耗时和热算子）。这是整卡合计，不能代替同一次调用，也不能代替按段快慢卡
- 按段快慢卡 → `compare_card_chunks`（可选 `cards`、`phase=prefill|decode`）。每段用模型 chunk 墙钟，累计 `slowN` / `dragUs`，并给出 `kind`（`hostGap`/`compute`/`wait`/`comm`）和 `idleUs`。问快慢卡优先用这个
- 同一位置的同名算子 → `align_op`（传 `q`；可选 `cards`、`index`）。各卡按执行顺序的第 i 次是同一位置，开始时间可以不同。只看第几次时传 `index`（从 1 开始）
- 某张卡上每次调用的开始时间 → `get_op_instances`（传 `q`；可选 `cards`、`t0`、`t1`）
- Host 接口汇总 → `get_host_apis` / `search_host_apis` / `compare_host_apis`。挂载 Profiling 时把每张卡的 `api_statistic.csv` 留在浏览器，查询时才解析。已经挂过、还没有这份缓存的数据组，需要重新挂载同一目录。`card` 与设备侧相同。这是 Host 侧接口耗时，不是 kernel 耗时，也不是 ftrace
- 概览已在快照里，不要调用 `get_overview`

`card` 可以用 label（如 `tp1·ep1·rank1`）、`rank1` 或卡的 key。不传 `card` 时结果属于默认卡。引用数字时带上卡名。

Host 线程时长只来自 `get_host_context`，不按 NPU 卡拆开。用户要把 Host 和某张卡对照时，用 `card` 取这张卡的算子或通信，再单独引用 Host 数字。

## 其它 Skill

用户若问显存 / KV Cache：`activate_skill` id = `kv-calculator`，再用 `estimate_memory`。不要编造显存数字。

用户若问改 mnbt / mns 之后的 TTFT / TPOT：`activate_skill` id = `vllm-scheduler`，时延只引用 `simulate_scheduler`。本组同时挂了 Profiling 时，用本 Skill 解释算子，不要用算子表代替调度 metrics。
