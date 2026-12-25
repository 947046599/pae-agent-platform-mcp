# 08 — max-num-seqs（服务端）与 aisbench max-concurrency / batch_size（客户端）语义对比

> 背景：可视化平台把「并发」拆成两条口径——在途（客户端）与运行（服务端）。本文用
> 源码把两个参数的确切含义钉死，作为并发图与 what-if 的语义依据。
> 源码版本：vllm `e473e903`（本目录 vllm-src/）、vllm-ascend `5a8e3200`（本目录
> vllm-ascend-src/）、aisbench master（AISBench/benchmark，2026-09 克隆）。

## 一句话结论

**`max_num_seqs` 是服务端调度器的批宽度上限（RUNNING 队列准入门槛）；aisbench 的
`batch_size`（max-concurrency，`-c`）是压测客户端的在途请求信号量上限。** 前者管
"服务端一次批多少条序列"，后者管"客户端同时挂起多少条 HTTP 请求"，二者口径独立、
互不替代：客户端在途 = 服务端 RUNNING + 服务端 WAITING（+ 网络在途，可忽略）。

## vllm：max_num_seqs 的确切语义

| 依据 | 位置 | 原文/代码 |
|---|---|---|
| 配置定义 | `vllm/config/scheduler.py:63` | `max_num_seqs: int = Field(default=DEFAULT_MAX_NUM_SEQS, ge=1)` |
| 官方释义 | 同上 :64 | "Maximum number of sequences to be processed in a single iteration." |
| 调度器绑定 | `vllm/v1/core/sched/scheduler.py:120` | `self.max_num_running_reqs = self.scheduler_config.max_num_seqs` |
| WAITING 准入 | 同上 :786-793 | `while (self.waiting or ...) and token_budget > 0:` … `num_running = len(self.running) + self.num_waiting_for_streaming_input; if num_running >= self.max_num_running_reqs: break` |
| 不变量 | 同上 :1232 | `assert len(self.running) <= self.max_num_running_reqs` |

要点：

- **每步调度**先遍历 RUNNING（decode，1 tok/req）吃 token 预算（mnbt），再在
  **无抢占**的前提下从 WAITING 收新 prefill；收的过程只要 RUNNING 数达到 mns 就
  break——所以 RUNNING 永远 ≤ mns，mns 就是**服务端同时驻留调度的序列数上限**。
- KV 不足时的抢占（pop running 队尾、全量重算、prepend 回 WAITING）与 mns 无关，
  是另一条约束（KV 容量）——实际并发 = min(mns, KV 能驻留的请求数)。
- mns **不感知客户端**：客户端发多快、挂多少条，它都不知道，也不关心。

## vllm-ascend：不改写 mns 的调度语义

- 调度语义完全继承上游 vllm V1（上表代码在 vllm-ascend 下同样生效）。
- 平台特化只有一条会改参数：`vllm_ascend/platform.py`（Scheduler Config 段）
  **强制 `max_num_partial_prefills = 1`**（ROCm 优化参数，昇腾不支持跨步部分
  prefill）→ mnbt < ISL 时长请求永远入不了场。
- mns 在 vllm-ascend 里的其他用途都是**静态缓冲区尺寸**（attention metadata、
  cudagraph 捕获上限 `min(max_num_seqs × decode_query_len, 512)`、PLE per-request
  buffer 等）——影响显存/图捕获，不改变"RUNNING ≤ mns"这条调度规则。

## aisbench：batch_size（= max-concurrency，`-c`）的确切语义

| 依据 | 位置 | 原文/代码 |
|---|---|---|
| CLI 解析 | `ais_bench/benchmark/cli/argument_parser.py`（`_api_model_parser`） | `--batch-size, type=int`，"Batch size override in the range (0, 100000]" |
| 官方注释 | `configs/model_api_test_en.py:27` | `models[0]["batch_size"] = 1 # Maximum concurrency for sending requests` |
| 工作并发 | `openicl/icl_inferencer/icl_base_api_inferencer.py:407,410,436` | `num_workers = self.batch_size ...`；`semaphore = asyncio.Semaphore(num_workers) if num_workers and not self.use_timestamp else None`；`async with semaphore: await self.do_request(...)` |
| 压测(pressure)模式 | 同上 :437-465, :501 | 每槽位一条常驻流：请求完成 → 立即取下一条再发（prefetch 并行）；`if len(tasks) >= num_workers: # max concurrency is reached` |
| 代码自称 | 同上 :422 | 日志 `f"max_concurrency: {num_workers}"` —— batch_size 即 max_concurrency |
| 并发曲线口径 | `utils/visualization/summarize_plot.py:212-249` | `generate_concurrency_traces`：对每请求 client 侧 start/end 时间戳做扫线（start +1 / end −1）累加 |

要点：

- **普通模式 = 滑动窗口闭循环**：信号量限在途 ≤ batch_size；任意一条完成即刻放
  出一个槽位，下一条马上发出（无整批 barrier，不是"发一批等全完成再发下一批"）。
- **pressure 模式 = 常驻流**：batch_size 条流，各自完成即发下一条，语义同上。
- 例外：`use_timestamp` 回放模式下信号量被置 None（按数据集时间戳开环发压），
  batch_size 不再是在途上限。
- **aisbench 画的并发曲线是客户端口径**：#已发出 − #已完成（扫线），闭环下曲线
  plateau 即 -c（数据佐证：plot_128 稳态 λ≈4.3/s ≈ C0/E2E，Little 定律闭环自洽）。

## 对比表

| | vllm `max_num_seqs` | aisbench `batch_size`（max-concurrency） |
|---|---|---|
| 侧 | 服务端（推理引擎调度器） | 客户端（压测器发压层） |
| 本质 | 单次迭代调度的序列数上限（RUNNING 准入门槛） | 客户端在途 HTTP 请求信号量 |
| 机制 | `num_running >= mns → break`（准入检查） | `asyncio.Semaphore(batch_size)` / 常驻流 |
| 感知对方 | 否（不关心客户端行为） | 否（不关心服务端调度） |
| 拉低效果 | RUNNING 压到 mns，差额堆 WAITING → TTFT 恶化、TPOT 改善 | 在途压到 -c，服务端吃不饱 → 吞吐下降、时延变好 |
| 拉高效果 | 服务端最多吃到客户端在途数（拉过头不再起作用） | 在途升到新 -c，服务端排队加深 → TTFT 恶化 |

**关系式**：客户端在途 = 服务端 RUNNING + 服务端 WAITING（+ 网络在途）。
闭环压测（-c 不变）下拉 mns：在途不变（贴 -c）、RUNNING 压到 mns、差额全部进
WAITING——mns 的真实作用是排队/时延/吞吐，而不是让客户端并发曲线下降。

## 平台实现映射（engine.js）

| 源码语义 | 平台实现 |
|---|---|
| WAITING 准入 `num_running >= mns → break` | `while (waiting.length && running.length < mns && budget > 0)` |
| `assert len(running) <= mns` | 每步记录 `run = running.length + finishedThisStep.length`（并发图「运行·服务端」线，恒 ≤ mns） |
| 客户端信号量（在途 ≤ -c） | `inflight = launched - done`，闭环到达循环带 `launched - done < clientC` 约束（「在途·客户端」线） |
| 槽位释放立即补发 | 请求完成 → `launchReq(reqs[launched++], r.endT)`（无间隔） |
| 并发曲线 = 客户端在途扫线 | 观测曲线（绿虚线）与仿真在途（蓝粗线）同口径对比 |

**2026-09-08 修正**：Max Concurrency 上调 previously 失效——到达直接回放观测序列，
而观测到达序列在爬坡窗口之后编码的是旧 -c 的完成反馈（稳态 λ = C0/E2E），把上调
封顶在 C0。现改为：爬坡窗口（前 C0 个）内回放观测到达，窗口外按观测爬坡速率
λ_ramp 外推，在途占满 clientC 后转完成驱动补发。下调本来就直接截断。回归：

- 示例A（plot_128，C0=960）：-c×0.5 → 在途峰值 480；-c×1.5 → 1440（精确命中）
- 示例B（plot_2，C0=1024）：-c×0.5 → 512；-c×1.5 → 1536
- mns what-if 不变：mns×0.5 → 在途仍 960/1024，运行压 480/512，等待队列 489/715

连带修正：OSL 固定（如 128）的 what-if 中，客户端槽位即时回收使负载保持饱和
（真实闭循环行为），E2E 缩短幅度低于开环直觉——省下的 decode 时间部分被排队吃掉。

## 局限（平台简化项）

- **P/D 分离部署**未按两套引擎建模——`simulate_scheduler` 仍是混部统一调度。
  策略与降级口径见 `references/pd_disagg.md`；混部 leftover 语义见 `references/pd_mixed.md`。
- **rate 模式**为纯开环速率驱动，不叠加 batch_size 在途上限（aisbench 允许
  request_rate + batch_size 同时生效）；需要模拟该组合时用 closed 模式。
