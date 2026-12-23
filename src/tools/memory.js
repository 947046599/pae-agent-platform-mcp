import { ToolError } from "../errors.js";
import { dataRoot, defaultGroupName, loadGroup } from "../groups.js";
import { estimateMemory, loadKv, resolveModel } from "../lib/kv.js";
import { getProfilingLayout, profilingSummaryForPrefill } from "../lib/profiling.js";
import { loadServiceLogBundle, serviceLogContext } from "../lib/service-log.js";
import { validateArgs } from "../validate.js";
import { TOOLS } from "./definitions.js";

const MEMORY_KEYS = [
  "model", "quantization", "device_type", "num_npus", "tp", "dp", "ep",
  "input_len", "output_len", "chat_template", "gpu_memory_utilization",
  "max_model_len", "max_num_seqs", "max_num_batched_tokens", "block_size",
  "num_speculative_tokens", "kv_cache_memory_gb", "checkpoint_weight_gb_per_npu", "weight_full_gb",
];

const SERVICE_LOG_TO_MEMORY = {
  modelId: "model",
  tp: "tp", dp: "dp", ep: "ep",
  max_model_len: "max_model_len",
  max_num_seqs: "max_num_seqs",
  max_num_batched_tokens: "max_num_batched_tokens",
  gpu_memory_utilization: "gpu_memory_utilization",
  block_size: "block_size",
  num_speculative_tokens: "num_speculative_tokens",
};

const ESTIMATE_SCHEMA = TOOLS.find((tool) => tool.name === "estimate_memory").inputSchema;

function pickMemoryFields(raw) {
  const out = {};
  if (!raw || typeof raw !== "object") return out;
  for (const key of MEMORY_KEYS) {
    if (raw[key] !== undefined && raw[key] !== null) out[key] = raw[key];
  }
  return out;
}

export async function buildMemoryContext(loaded) {
  const params = {};
  const sources = {};
  const warnings = [];
  const manifestMemory = loaded.manifest.memory;
  if (manifestMemory !== undefined && manifestMemory !== null) {
    if (typeof manifestMemory !== "object" || Array.isArray(manifestMemory)) {
      throw new ToolError("invalid_manifest", "memory 配置必须是对象");
    }
    const picked = pickMemoryFields(manifestMemory);
    validateArgs({ ...ESTIMATE_SCHEMA, properties: omitGroup(ESTIMATE_SCHEMA.properties) }, picked);
    for (const [key, value] of Object.entries(picked)) {
      params[key] = value;
      sources[key] = "memory";
    }
  }
  const bundle = await loadServiceLogBundle(loaded);
  const servicelog = serviceLogContext(loaded, bundle);
  if (servicelog.ready && servicelog.params) {
    for (const [from, to] of Object.entries(SERVICE_LOG_TO_MEMORY)) {
      if (params[to] !== undefined) continue;
      if (servicelog.params[from] === undefined || servicelog.params[from] === null) continue;
      params[to] = servicelog.params[from];
      sources[to] = "serviceLog";
    }
    if (servicelog.params.world_size != null && params.num_npus === undefined) {
      const kv = loadKv();
      const deviceType = params.device_type || "A2";
      const dies = kv.KVC.device.diesPerCard(kv.KVC.device.normalizeDeviceFamily(deviceType)) || 1;
      params.num_npus = Math.max(1, Math.ceil(servicelog.params.world_size / dies));
      sources.num_npus = "serviceLog";
    }
  }
  if (loaded.manifest.profiling) {
    try {
      const layout = await getProfilingLayout(loaded);
      const summary = profilingSummaryForPrefill(layout);
      if (summary.model && params.model === undefined) {
        params.model = summary.model;
        sources.model = "profiling";
      }
      for (const key of ["tp", "dp", "ep", "num_npus"]) {
        if (summary[key] === undefined || summary[key] === null) continue;
        if (params[key] !== undefined) continue;
        params[key] = summary[key];
        sources[key] = "profiling";
      }
    } catch (error) {
      if (!(error instanceof ToolError)) throw error;
      warnings.push(`Profiling 预填不可用：${error.message}`);
    }
  }
  if (params.model) {
    const kv = loadKv();
    const resolved = resolveModel(kv, params.model);
    if (!resolved) warnings.push(`服务日志/配置中的模型 ${params.model} 不在内置模型目录中，估算时需显式传 model`);
  }
  return {
    ok: true,
    group: loaded.group,
    name: loaded.manifest.name || loaded.group,
    ready: Object.keys(params).length > 0,
    params,
    sources,
    mounted: {
      profiling: Boolean(loaded.manifest.profiling),
      serviceLog: Boolean(loaded.manifest.serviceLog),
      host: Boolean(loaded.manifest.host),
    },
    servicelog: {
      ready: servicelog.ready,
      pdMode: servicelog.pdMode,
      slot: servicelog.slot,
      name: servicelog.name,
      params: servicelog.params,
      errors: servicelog.errors,
    },
    missing: servicelog.ready || params.model ? [] : ["memory 参数 / serviceLog"],
    warnings,
  };
}

function omitGroup(properties) {
  const copy = { ...properties };
  delete copy.group;
  return copy;
}

function memoryArgsSchema() {
  const properties = omitGroup(ESTIMATE_SCHEMA.properties);
  return { ...ESTIMATE_SCHEMA, properties };
}

export async function handleGetMemoryContext(args) {
  if (args.__webMemory) return args.__webMemory;
  const loaded = await loadGroup(args.group);
  return buildMemoryContext(loaded);
}

async function optionalGroupPrefill(args) {
  if (args.group) {
    const loaded = await loadGroup(args.group);
    const context = await buildMemoryContext(loaded);
    return context;
  }
  if (!dataRoot()) return null;
  const group = defaultGroupName();
  try {
    const loaded = await loadGroup(group);
    return await buildMemoryContext(loaded);
  } catch (error) {
    if (error instanceof ToolError && (error.code === "missing_group" || error.code === "missing_manifest")) return null;
    throw error;
  }
}

export async function handleEstimateMemory(args) {
  const webMemory = args.__webMemory;
  const explicitOnly = args.__webExplicitOnly === true;
  let prefill = null;
  if (webMemory) {
    prefill = {
      group: null,
      source: "web",
      name: webMemory.name,
      params: webMemory.params,
      sources: webMemory.sources,
      warnings: webMemory.warnings,
      ready: webMemory.ready,
    };
    if (!webMemory.ready && !hasExplicitMemoryParams(args)) {
      throw new ToolError(
        "web_memory_incomplete",
        `网页显存计算页当前没有可用的已验证参数${webMemory.error ? `（${webMemory.error}）` : ""}；请先在网页显存计算页设置参数，或显式传 model 等计算参数独立分析`,
        { hint: "set_page_params_or_explicit" },
      );
    }
  } else if (!explicitOnly) {
    prefill = await optionalGroupPrefill(args);
  }
  const merged = { ...(prefill ? prefill.params : {}) };
  const sources = { ...(prefill ? prefill.sources : {}) };
  if (webMemory) {
    // 显式改了并行/卡数，或显式更换 model / quantization 时，
    // 网页预填的每卡权重不再沿用（页面口径已变，交由引擎重新切分/读取）
    const parallelChanged = ["tp", "num_npus", "dp", "ep"].some(
      (key) => args[key] !== undefined && args[key] !== null,
    );
    const explicitModel = args.model !== undefined && args.model !== null;
    const explicitQuant = args.quantization !== undefined && args.quantization !== null;
    const modelChanged = explicitModel && String(args.model) !== String(webMemory.params.model || "");
    const quantChanged = explicitQuant && String(args.quantization) !== String(webMemory.params.quantization || "");
    if (parallelChanged || modelChanged || quantChanged) {
      delete merged.checkpoint_weight_gb_per_npu;
      delete sources.checkpoint_weight_gb_per_npu;
    }
  }
  for (const key of MEMORY_KEYS) {
    if (args[key] !== undefined && args[key] !== null) {
      merged[key] = args[key];
    }
  }
  if (!merged.model) {
    throw new ToolError("missing_argument", "缺少 model：请显式传 model，或在所选数据组的 memory 配置 / 服务日志中提供模型");
  }
  validateArgs(memoryArgsSchema(), merged);
  const result = await estimateMemory(merged);
  if (result.error) throw new ToolError(result.error.code, result.error.message, result.error.models ? { models: result.error.models } : undefined);
  if (prefill) {
    result.prefill = { group: prefill.group, source: prefill.source, sources, warnings: prefill.warnings };
  }
  return result;
}

function hasExplicitMemoryParams(args) {
  for (const key of MEMORY_KEYS) {
    if (args[key] !== undefined && args[key] !== null) return true;
  }
  return false;
}
