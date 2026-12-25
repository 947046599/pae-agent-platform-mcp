# PD 混部调度（vllm-ascend V1 统一引擎）

一份服务化日志、一套 `mnbt` / `mns`、一张 NPU 图。prefill 与 decode 同引擎、同一步抢预算。

## 每步

1. RUNNING 先每人 1 个 decode token（保 TPOT）
2. 剩余 `max-num-batched-tokens` 再收 WAITING 的 prefill（保 TTFT）
3. `max-num-seqs` 卡 RUNNING 人数；昇腾 `max_num_partial_prefills=1`，leftover 不够整段 ISL 就等

## 改服务化参数（给建议时用）

| 旋钮 | 调度 | TTFT | TPOT |
|---|---|---|---|
| `mns` 下降且卡住 RUNNING | decode batch 变瘦，leftover 变大 | 往往变差（prefill 更容易插进来排队） | 往往变好，但混入更长 prefill 可能把 decode 步拉长，**不保证单调** |
| `mnbt` 增大 | 一步能喂更长 prefill | 排队缩短时变好 | 混跑步可能变长 |
| `mnbt` &lt; 最长 ISL 且不能切块 | 长请求进不去 | 停滞 / 尾部极差 | 无意义 |
| KV / `max-model-len` 不够 | 抢占重算 | 尾部恶化 | 抖动 |

客户端 `-c` 是在途上限，不是 RUNNING 上限。详见 `references/concurrency.md`。

## 数字口径

- TTFT / TPOT **只能**来自 `simulate_scheduler` 的 `metrics`
- `precision.tier=scheduler`：只讲排队方向与是否顶满，不要当成下一轮压测绝对值
- `precision.tier=hybrid`：再看快照 `devicePhases`（负载分析 Prefill/Decode chunk 均时，可能含混跑）并激活 `profiling-query`。时延数字仍只引用 `metrics`。`deviceTable=false` 时不要说「已按 NPU 逐步锚校准」
