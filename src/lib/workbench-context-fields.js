const number = value => typeof value === "number" && Number.isFinite(value) ? value : undefined;
const flag = value => typeof value === "boolean" ? value : undefined;
const label = value => typeof value === "string" && value.length <= 192 && !/[\u0000-\u001f]|[A-Za-z]:[\\/]|https?:\/\/|(?:^|\s)[\\/]/i.test(value)
  ? value : undefined;

function shape(source, fields) {
  if (!source || typeof source !== "object" || Array.isArray(source)) return null;
  const result = {};
  for (const [key, parse] of Object.entries(fields)) {
    if (!Object.hasOwn(source, key)) continue;
    const current = typeof parse === "function" ? parse(source[key]) : shape(source[key], parse);
    if (current != null) result[key] = current;
  }
  return result;
}

const numbers = keys => Object.fromEntries(keys.split(" ").map(key => [key, number]));
const labels = keys => Object.fromEntries(keys.split(" ").map(key => [key, label]));
const parallel = numbers("dp tp pp ep");
const hostStats = numbers("runningUs sleepingUs runnableUs preemptUs resourceUs irqUs switches migrations preemptCount resourceCount irqCount");

const memory = {
  params: {
    ...labels("model weight_repo quantization device_type kv_cache_dtype chat_mode thinking_mode spec_type"),
    ...numbers("num_npus num_ranks dies_per_card npu_hbm_gb tp dp ep input_len output_len max_model_len max_num_seqs max_num_batched_tokens gpu_memory_utilization block_size num_speculative_tokens kv_cache_memory_gb aclgraph_count cann_gb"),
    enable_dsa_cp: flag,
  },
  result: {
    gib: numbers("npu_hbm os_reserved weight_per_rank peak_activation non_torch npu_graph available_kv"),
    pool: numbers("tokens usable_blocks block_size bytes_per_token max_sequence_tokens"),
    concurrency: numbers("prefill decode effective"),
  },
};

const scheduler = {
  params: {
    ...numbers("mnbt mns mml kvTokens blockSize longTh maxPP srfTh longMaxWaitMs prefixHit rate clientC reqNum isl osl"),
    ...labels("policy mode pdMode"),
    chunked: flag, prefixCache: flag, pParallel: parallel, dParallel: parallel,
  },
  result: {
    ...numbers("n done capped preempts simDur ttftMean ttftP50 ttftP90 ttftP99 tpotMean tpotP50 tpotP90 e2eMean e2eP50 throughput outTok"),
    ...labels("breakReason"),
  },
  dataset: label,
};

const workload = {
  params: {
    ...labels("dataset model form rank kind scope cardKey"),
    ...numbers("cards passIdx chunkK layerJ w0 w1 stage t0 t1"),
  },
  result: numbers("rows totalUs"),
};

const host = {
  params: { ...labels("file format thread cpu sort"), ...numbers("chartPage threadCount"), onlyVllm: flag, timeline: flag },
  result: { ...hostStats, ...numbers("threadCount pidCount switches migrations durationUs") },
};

const model = { params: labels("model model_id version section module operator") };
const guide = { params: labels("section heading") };
const home = { mounts: labels("profiling host log logP logD plot stats"), name: label };

export const workbenchPages = Object.freeze({
  workbench: "工作台",
  "kv-calculator": "显存计算",
  "vllm-scheduler": "调度仿真",
  "workload-analysis": "AI负载分析",
  "host-analysis": "Host分析",
  "model-structure": "模型结构分析",
  "usage-guide": "使用说明和案例",
});

const fieldsByPage = {
  workbench: home, "kv-calculator": memory, "vllm-scheduler": scheduler,
  "workload-analysis": workload, "host-analysis": host, "model-structure": model, "usage-guide": guide,
};

export function cleanPageState(page, raw) {
  const fields = fieldsByPage[page];
  const { result, ...state } = shape(raw, fields) || {};
  const ready = raw?.ready === true;
  return { ...state, ready, result: ready ? result ?? null : null };
}
