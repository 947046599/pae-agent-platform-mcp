---
name: "vllm-scheduler"
description: "本地 vllm-ascend 调度 what-if：改 max-num-batched-tokens / max-num-seqs 等，看 TTFT、TPOT、E2EL。问调度、排队、mnbt、mns 时使用。PD混部与 PD分离策略不同，先读对应 references。时延取自 optimize_scheduler 或 simulate_scheduler。"
---

# 调度仿真

与中间「调度仿真」页同一套引擎。当前数据组先选 **PD混部 / PD分离**，再挂 aisbench 请求分布图（必选）。混部挂一份服务化日志；分离分别挂 P / D 日志。无当前组时 tool 返回「请先新建并选择数据组」。缺分布图时 `simulate_scheduler` 返回 error。

## tool_call

独立 MCP 工作台里，用户要求「调整参数，让 TPOT 尽可能低」时直接调用 `optimize_scheduler({"apply":true})`。要求首 token 尽快返回时传 `objective: "ttft"`，默认目标为 TPOT。工具固定负载与 KV 容量，在一次调用中搜索并应用可完整完成全部请求且目标时延更低的方案。只问方案时省略 `apply`。如果用户指定吞吐或 TTFT 约束，分别传 `min_throughput_ratio`、`max_ttft_ratio`。

根据回包报告 `baseline` 和 `best` 的平均 TPOT、P90、TTFT、吞吐和 `applied` 状态。时延可从秒换算为毫秒。P/D 分离只返回混部近似下的比较结果。页面联动和单点试算仍可使用下面的工具。

1. `get_scheduler_context`：数据集、`pdMode`、`precision`、最近一次 metrics
2. 按 `pdMode` 读策略（不要混用）：
   - `colocated` → `read_skill_file` `references/pd_mixed.md`
   - `disagg` → `read_skill_file` `references/pd_disagg.md`
3. `simulate_scheduler`：覆盖 mnbt / mns / KV / 到达模式后取 TTFT / TPOT / E2EL
4. `precision.tier=hybrid`（本组已挂 Profiling）→ 快照 `devicePhases` / `overview.phases` 是负载分析的 Prefill/Decode **chunk 耗时**（device，不是 TTFT/TPOT）。再 `activate_skill("profiling-query")` 查热算子。时延数字仍只引用 `simulate_scheduler` 的 `metrics`
5. 若返回 `error`：请用户去工作台挂分布图或改参数，不要编数字

并发口径见 `references/concurrency.md`。配置项见 `references/config.md`。

## 精度（必须写进回答）

快照或 `get_scheduler_context` 里的 `precision`：

- `none`：未挂分布图，不能仿真
- `scheduler`：只有调度三源。可讲排队、是否顶满 mns、改参**方向**；TTFT/TPOT 是调度模型，不是 NPU 逐步锚
- `hybrid`：另挂了 Profiling。`devicePhases` 解释 NPU Prefill/Decode 段耗时；`deviceTable=false` 时仍不要声称「精准逐步仿真」或「等于下一轮压测」。混部 Prefill 相位可能含同行 decode。

`pdMode=disagg` 时引擎仍按混部统一调度计算，建议必须按 `pd_disagg.md` 降级解释。
