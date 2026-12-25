---
name: "usage-guide"
description: "平台使用说明和案例。用户问怎么用、使用场景、使用说明、案例，或不知道该问什么时使用。按案例讲场景、页面上能看什么、好处，以及怎么和助手配合。不要编造测量数字。"
---

# 使用说明和案例

MCP 工作台顶部有「使用说明和案例」。也可调用 `get_usage_guide`，通过 `resources/read` 打开图文指南。回答时按对应章节介绍操作和案例。指南中的样例指标用于说明读图方法；回答当前组的耗时、GiB、TTFT 或线程统计时，使用对应工具的结果。当前组缺少输入时，先说明工作台的挂载入口。

## 案例

- Profiling：一次推理慢在哪一层。当前组已挂 Profiling 后打开 AI负载分析，看分层、模块耗时和算子表。好处是 CSV 留在浏览器，层、chunk、算子在同一视图。配合：先 `activate_skill("profiling-query")`，再按问题用 `get_hot_ops`、`get_module_breakdown`、`compare_chunks`。多卡对比、通信或各卡差异传 `card`，或用 `compare_cards` / `compare_card_chunks` / `get_comm`。可以问「Prefill 最耗时的算子是哪些」「这一层 Decode 比 Prefill 慢在哪里」「rank0 和 rank1 的通信差多少」「哪张卡慢、瓶颈在计算还是通信」。后一个问题激活后读 `references/triage.md`，快慢卡按模型 chunk 统计当慢次数和拖累。
- KV Cache：这套卡还能放多少 KV。打开显存计算，看可用 KV、KV 池、每 token 和并发；挂了 Profiling 或服务化日志时参数已预填。好处是改长度或并行度就能对比，不必先改服务。配合：`activate_skill("kv-calculator")` 后数字只来自 `estimate_memory`。可以问「按现在的卡数和 TP，每 rank 还能放多少 KV」「输入长度改成 8192，并发大概是多少」。
- 社区日报：开一个特性之前先看社区怎么写。无需添加数据源，`search_community_prs` 会直接读取 MCP 的社区数据并按模型、特性和时间窗查询近期 PR；需要立即检查上游更新时调用 `refresh_community_daily`。编号和标题引用工具结果，社区进展可作为本组 Profiling 或显存结果的背景。

- 调度仿真：把 mnbt 从 4096 调到 8192。导入服务化日志、aisbench 分布图和实测后，看日志基准和指标卡上的仿真 / 观测对照。可以问「把 mnbt 从 4096 调到 8192，TTFT 和 TPOT 会怎么变，和 aisbench 观测差多少」。数字只来自 `simulate_scheduler`。只有调度数据时只讲方向。
- Host：python 被抢占了多久。打开 ftrace 后看线程列表和 pid 表。可以问「python 被抢占了多久、CPU 迁移有多少次」。时长只来自 `get_host_context`。说明页的 sample.ftrace 很短，且没有 vLLM 关键线程。

同一时间只有一组数据生效。不要跨组借数，也不要回答访问量和意见反馈。
