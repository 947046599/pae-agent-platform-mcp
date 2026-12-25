const number = value => typeof value === "number" && Number.isFinite(value) ? value : undefined;
const flag = value => typeof value === "boolean" ? value : undefined;
const label = value => typeof value === "string" && value.length <= 192 && !/[\u0000-\u001f]|[A-Za-z]:[\\/]|https?:\/\/|(?:^|\s)[\\/]/i.test(value)
  ? value : undefined;
const message = value => typeof value === "string" && value.length <= 500 && !/[\u0000-\u001f]|[A-Za-z]:[\\/]|https?:\/\/|(?:^|\s)[\\/]/i.test(value)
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
const messages = value => Array.isArray(value)
  ? value.slice(0, 12).map(message).filter(Boolean)
  : undefined;
const parallel = numbers("dp tp pp ep");
const hostStats = numbers("runningUs sleepingUs runnableUs preemptUs resourceUs irqUs switches migrations preemptCount resourceCount irqCount");

const memory = {
  params: {
    ...labels("model weight_repo quantization device_type kv_cache_dtype chat_mode thinking_mode spec_type"),
    ...numbers("num_npus num_ranks dies_per_card npu_hbm_gb tp dp ep input_len output_len max_model_len max_num_seqs max_num_batched_tokens gpu_memory_utilization block_size num_speculative_tokens kv_cache_memory_gb aclgraph_count cann_gb"),
    enable_dsa_cp: flag,
  },
  result: {
    caliber: label,
    feasibility: {
      physical_fit: flag,
      startup_fit: flag,
      headroom_gib: number,
      required_blocks: number,
      feasible: flag,
      reasons: messages,
    },
    warnings: messages,
    assumptions: {
      ...labels("model weight_repo quantization device_type kv_cache_dtype chat_template"),
      ...numbers("num_npus tp input_len input_len_effective output_len max_model_len gpu_memory_utilization"),
      chat_template_calibrated: flag,
    },
    combo: { ...numbers("dp tp ep"), label },
    gib: numbers("npu_hbm os_reserved free_hbm vllm_budget weight_per_rank peak_activation non_torch npu_graph budget_per_rank auto_budget available_kv"),
    pool: numbers("tokens num_blocks usable_blocks block_size bytes_per_block kv_bytes_per_token bytes_per_token logical_bytes_per_token max_sequence_tokens single_max_tokens"),
    concurrency: {
      ...numbers("effective effective_total effective_per_rank steady_end admission_wave1 memory memory_total memory_per_rank vllm max_model_len_vllm typical max_num_seqs max_num_seqs_total max_num_seqs_per_rank"),
      blocks: numbers("admission_required peak_held end_held start_held sawtooth_delta"),
      prefill: numbers("total per_rank admission_blocks resident_blocks single_max_tokens"),
      decode: numbers("total per_rank remote_adm_blocks peak_held_blocks token_budget_ref_per_rank single_max_tokens"),
    },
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
