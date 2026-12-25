# PD 分离调度（P 实例 + D 实例）

两套引擎、两份 `mnbt` / `mns`，中间 KV 传输（`kv_producer` = P，`kv_consumer` = D）。**不是**混部那种同一步 decode 先吃预算、剩下来再收 prefill。

## 两侧

| | P（prefill） | D（decode） |
|---|---|---|
| 日志 | 工作台「P 节点日志」 | 工作台「D 节点日志」 |
| mnbt | 主要是 prefill token 预算 | 主要是 decode token 预算（每步每条约 1） |
| mns | 同时在场的 prefill 条数 | 同时在场的 decode 条数 |
| 指标 | 主导 **TTFT** | 主导 **TPOT** |

改 P 的 mns/mnbt 不直接改 D 的 decode batch；改 D 不会在 D 上「省预算去喂更长 prefill」。耦合在 KV 是否及时送到、D 的 WAITING 里有没有已就绪请求。

## 平台现状（必须据实说）

`simulate_scheduler` 仍是**单一混部引擎**。PD 分离时：

- 不要用 leftover 混跑去解释 D 侧 TPOT
- P/D 并行策略、mnbt、mns 应分开读 `get_scheduler_context` 的 `pParallel` / `dParallel` 与日志
- 给出的 TTFT/TPOT 只是统一引擎视角，建议用户：TTFT 看 P、TPOT 看 D，不要把混部 Δ 当成分离压测结果

有 Profiling 时：P、D 应是两次采集（或两个 rank 目录）。用 `profiling-query` 解释该侧算子；不要把 P 的 kernel 套到 D。
