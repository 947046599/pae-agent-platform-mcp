# 05 · 调度相关配置项速查

> 源码基线：vLLM main `e473e903`（2026-09-05）
> 主要来源：`vllm/config/scheduler.py`、`vllm/config/cache.py`、`vllm/engine/arg_utils.py`、`vllm/config/vllm.py`

---

## 1. SchedulerConfig 核心字段（vllm/config/scheduler.py）

### 1.1 批量与预算

| 配置项（CLI） | 默认 | 行号 | 说明 |
|---|---|---|---|
| `--max-num-batched-tokens` | 按硬件（见下） | :49 | 单次迭代 forward 的输入 token 上限（`input_budget`） |
| `--max-num-scheduled-tokens` | = `max_num_batched_tokens` | :56 | 调度器单步可发出的 token 上限（`token_budget`）；spec decode 等场景可比前者小 |
| `--max-num-seqs` | 按硬件（见下） | :63 | running 队列容量（并发请求数上限） |
| `--long-prefill-token-threshold` | 0（关闭） | :70 | 单请求单步最长调度量封顶；>0 时长 prompt 被切成更小的 chunk，防独占一步 |
| `--max-num-queued-reqs` | None | :74 | 等待+running 总量上限，超了 HTTP 503 拒绝（容量阀） |
| `--max-num-queued-tokens` | None | :81 | prefill 积压 token 上限，超了 503（TTFT QoS） |

**`max_num_batched_tokens` / `max_num_seqs` 的真实默认值**由 `arg_utils.py:2623-2708` 按 usage context 和硬件给出：

| 硬件 | LLM_CLASS（离线） | OPENAI_API_SERVER（在线） | max_num_seqs |
|---|---|---|---|
| ≥160GB（B200/B300） | 16384 | 16384 | 1024 |
| ≥70GB 且非 A100（H100/H200） | 16384 | 8192 | 1024 |
| 其余（含 A100；**昇腾若平台未覆写也落在这档**） | 8192 | 2048 | 256 |

（TPU/CPU 有专属覆写；昇腾的覆写情况见 06 篇。）

### 1.2 策略与行为开关

| 配置项 | 默认 | 行号 | 说明 |
|---|---|---|---|
| `--scheduling-policy` | `fcfs` | :130 | `fcfs` / `priority`（请求带 `priority` 字段，小值优先） |
| `--enable-chunked-prefill` | True（模型支持即开） | :105 | 关闭后超预算的新请求直接 break 等 decode 腾预算；encoder-decoder 模型强制关闭（:262-267） |
| `--scheduler-reserve-full-isl` | True | :161 | 新请求准入前检查**完整序列**是否放得下（防过度准入→抢占风暴） |
| `--watermark`（watermark_blocks） | 0.0 | :167 | 准入 waiting/preempted 请求时保留的空闲 KV 块比例，防抢占抖动 |
| `--prefill-schedule-interval` | 1 | :174 | DP 部署下每 N 步才收一次新 prefill（跨 rank 对齐） |
| `--async-scheduling` | None→默认**开启** | :179 | 详见 §2 |
| `--stream-interval` | 1 | :184 | 流式输出聚合粒度（token 数），调大降 host 开销 |
| `--disable-chunked-mm-input` | False | :138 | 多模态 item 不跨 chunk 切分 |
| `--scheduler-cls` | None | :148 | 自定义调度器类（可插拔扩展点） |

### 1.3 隐式派生值

- `max_num_encoder_input_tokens`、`encoder_cache_size`：直接取 `max_num_batched_tokens`（:273-274，暂不可配）；
- 校验：`max_num_batched_tokens >= max_num_seqs`（:298-303）；不开 chunked prefill 时必须 `>= max_model_len`（:285-296）。

---

## 2. async_scheduling 的默认解析（vllm/config/vllm.py:1270-1319）

`--async-scheduling` 不给值时按下列顺序判定，**默认 True**，以下情况回退 False：

1. pooling 模型（对 pooling 有负优化）；
2. speculative decoding 方法不在 {EAGLE 系, Ngram-GPU 系, draft_model, dspark} 白名单；
3. `disable_padded_drafter_batch=True`；
4. 当前 executor backend 不支持（DistributedExecutorBase 的能力探测）；
5. ROCm DeepEP high-throughput DBO（精度问题）。

选定后 `get_scheduler_cls()` 返回 `AsyncScheduler`（`config/scheduler.py:201-209`）。

---

## 3. CacheConfig 相关（vllm/config/cache.py）

| 配置项 | 默认 | 行号 | 说明 |
|---|---|---|---|
| `block_size` | 平台相关（通常 16） | :82 | KV 块大小（token 数）——分配单位 |
| `--enable-prefix-caching` | **True** | :139 | 前缀缓存总开关 |
| `prefix_match_unit` | None（=组间 GCD） | :106 附近 | 多 KV group 时的哈希粒度（`hash_block_size`），可细于 block_size |
| `mamba_cache_mode` | — | :193 | 混合架构 Mamba 状态缓存模式（"align" 等） |

---

## 4. 调参数应（性能专项视角）

| 现象 | 优先调 |
|---|---|
| TTFT 差、prefill 排队 | `max_num_batched_tokens` ↑（一步能吞更多 prefill）；检查 `max_num_queued_tokens` 是否在 503 |
| TPOT 差、decode 步挤 | `max_num_seqs` 与 `max_num_batched_tokens` 的比例；确认 spec decode padding 没有造成空转 |
| 抢占频繁（`num_preemptions` 高、日志 PREEMPTED 多） | `watermark` 适度调大；确认 `scheduler_reserve_full_isl=True`；根本上是 KV 容量不足（`gpu_memory_utilization`/`max_model_len`/`max_num_seqs`） |
| 长短请求混部、长 prompt 拖慢 decode | `long_prefill_token_threshold` 设为 2048~4096 量级 |
| 前缀命中低 | 确认请求间确有共享前缀；确认没有 `cache_salt`/LoRA 差异；`block_size` 是否过粗 |
| CPU 调度热点（大 batch） | 关注 `async_scheduling` 是否真的开了；`--stream-interval` 调大 |

---

## 5. 运行时可观测（make_stats，scheduler.py:2685-2721）

每个调度步产出 `SchedulerStats`：

- `num_running_reqs` / `num_waiting_reqs` / `num_skipped_waiting_reqs`
- `kv_cache_usage`（`1 - free/total`）
- `prefix_cache_stats`（queries / hits / preempted，即命中率分子分母）
- `spec_decoding_stats`、`kv_connector_stats`、`cudagraph_stats`、`perf_stats`

对应 Prometheus 指标如 `vllm:num_requests_running`、`vllm:gpu_prefix_cache_hit_rate` 等。
