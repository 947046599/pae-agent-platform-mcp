import { ToolError } from "../errors.js";
import { loadGroup, readRootMarker } from "../groups.js";
import { loadWebStateForInjection, loadWebStateOutcome } from "./web-link.js";
import { getWorkbenchContext } from "./workbench-context.js";
import { canonicalMemoryResult } from "./memory-result.js";
import { TOOLS } from "../tools/definitions.js";

const PROFILING_TOOLS = new Set([
  "get_overview", "get_module_breakdown", "get_hot_ops", "search_ops", "compare_chunks",
  "list_cards", "get_comm", "compare_cards", "compare_card_chunks", "get_op_instances",
  "align_op", "get_host_apis", "search_host_apis", "compare_host_apis",
]);

const GROUP_BOUND_TOOLS = new Set([
  ...PROFILING_TOOLS,
  "get_memory_context", "estimate_memory",
  "get_servicelog_context", "get_scheduler_context", "simulate_scheduler",
  "get_host_context",
]);

const MEMORY_TOOLS = new Set(["get_memory_context", "estimate_memory"]);
const ESTIMATE_SCHEMA = TOOLS.find((tool) => tool.name === "estimate_memory").inputSchema;
const ESTIMATE_KEYS = new Set(
  Object.keys(ESTIMATE_SCHEMA.properties).filter((key) => key !== "group"),
);

function hasExplicitMemoryArgs(args) {
  for (const key of ESTIMATE_KEYS) {
    if (args[key] !== undefined && args[key] !== null) return true;
  }
  return false;
}

function clampNested(value, depth) {
  if (depth > 4) return undefined;
  if (typeof value === "string") return value.slice(0, 256);
  if (typeof value === "number") return Number.isFinite(value) ? value : undefined;
  if (typeof value === "boolean") return value;
  if (Array.isArray(value)) {
    return value.slice(0, 64).map((item) => clampNested(item, depth + 1))
      .filter((item) => item !== undefined);
  }
  if (!value || typeof value !== "object") return undefined;
  const out = {};
  for (const key of Object.keys(value).slice(0, 64)) {
    if (!/^[A-Za-z0-9_]{1,64}$/.test(key)) continue;
    const shaped = clampNested(value[key], depth + 1);
    if (shaped !== undefined) out[key] = shaped;
  }
  return out;
}

/** 从网页联动状态构建显存页上下文（params / result / 来源 / 页面信息），不扩大原始数据传输。 */
function buildWebMemory(state) {
  const context = state.context && typeof state.context === "object" ? state.context : {};
  const pageState = context.page_state && typeof context.page_state === "object" ? context.page_state : {};
  const params = {};
  const sources = {};
  for (const key of ["model", "quantization", "device_type", "num_npus", "tp", "input_len", "output_len"]) {
    const value = pageState[key];
    if (value === null || value === undefined) continue;
    if (typeof value === "string") {
      const text = value.slice(0, 120);
      if (text) { params[key] = text; sources[key] = "web"; }
    } else if (typeof value === "number" && Number.isFinite(value)) {
      params[key] = value;
      sources[key] = "web";
    }
  }
  const pageError = typeof pageState.error === "string" && pageState.error
    ? pageState.error.slice(0, 300)
    : null;
  // has_result=false 或页面报错时，不返回可能陈旧的 result
  const hasFreshResult = pageState.has_result === true && !pageError;
  // 仅本次有效结果才继承每卡权重与影响并发的既有字段；显式参数在 handler 中覆盖
  if (hasFreshResult && pageState.result && typeof pageState.result === "object") {
    const result = pageState.result;
    const positiveInt = (value) => (Number.isInteger(value) && value > 0 ? value : undefined);
    const inherit = (key, value) => {
      if (params[key] === undefined && value !== undefined) {
        params[key] = value;
        sources[key] = "web";
      }
    };
    const weight = result.gib && result.gib.weight_per_rank;
    if (typeof weight === "number" && Number.isFinite(weight) && weight > 0) {
      inherit("checkpoint_weight_gb_per_npu", weight);
    }
    const assumptions = result.assumptions && typeof result.assumptions === "object" ? result.assumptions : {};
    inherit("max_model_len", positiveInt(assumptions.max_model_len));
    const utilization = assumptions.gpu_memory_utilization;
    if (typeof utilization === "number" && Number.isFinite(utilization) && utilization >= 0.1 && utilization <= 0.99) {
      inherit("gpu_memory_utilization", utilization);
    }
    if (["none", "chat-thinking", "chat-no-thinking"].includes(assumptions.chat_template)) {
      inherit("chat_template", assumptions.chat_template);
    }
    // 并发只继承每 rank 的配置宽，不得把总并发误当 max_num_seqs
    const perRankSeqs = result.concurrency && result.concurrency.max_num_seqs_per_rank;
    inherit("max_num_seqs", positiveInt(perRankSeqs));
    const blockSize = result.pool && result.pool.block_size;
    inherit("block_size", positiveInt(blockSize));
  }
  const page = context.page && typeof context.page === "object" ? context.page : null;
  return {
    ok: true,
    source: "web",
    group: null,
    name: `网页显存计算（${context.group_name || state.web_group_id || "当前组"}）`,
    ready: Boolean(params.model),
    params,
    sources,
    result: hasFreshResult && pageState.result
      ? canonicalMemoryResult(clampNested(pageState.result, 0))
      : null,
    web: {
      status: typeof state.status === "string" ? state.status.slice(0, 24) : null,
      session_id: typeof state.session_id === "string" ? state.session_id : null,
      group_id: typeof state.web_group_id === "string" ? state.web_group_id : null,
      selection_version: Number.isFinite(Number(state.selection_version)) ? Number(state.selection_version) : null,
      page: page ? {
        id: String(page.id || "").slice(0, 64),
        title: String(page.title || page.id || "").slice(0, 64),
        route: String(page.route || "").slice(0, 80),
      } : null,
    },
    missing: params.model ? [] : ["网页显存参数"],
    warnings: pageError ? [pageError] : [],
    error: pageError,
  };
}

function markExplicitOnly(args) {
  return { ...args, __webExplicitOnly: true };
}

/** 显存工具：已配对在线且当前页为显存计算时，优先返回/使用网页实时状态；
 *  无工作台绑定、无本地数据根也能直接回答当前页问题；显式参数可脱离页面独立分析。
 *  网页在其他页时：当前网页组已有有效绑定则按旧合同使用该绑定，否则才报告缺上下文。 */
async function injectWebMemoryContext(toolName, args) {
  const explicit = hasExplicitMemoryArgs(args);
  const outcome = await loadWebStateOutcome();
  if (outcome.kind === "not_configured" || outcome.kind === "not_paired") return args;
  if (outcome.kind === "error") {
    if (explicit) return markExplicitOnly(args);
    throw outcome.error;
  }
  const state = outcome.state;
  if (!state.paired || !state.browser_connected) {
    if (explicit) return markExplicitOnly(args);
    const code = state.paired ? "web_disconnected" : "web_not_paired";
    throw new ToolError(
      code,
      "网页已断开联动轮询，无法读取实时状态；请刷新网页重新连接，或显式传 group / 计算参数独立分析",
      { hint: "explicit_args_or_group" },
    );
  }
  const context = state.context && typeof state.context === "object" ? state.context : null;
  const page = context && context.page && typeof context.page === "object" ? context.page : null;
  const pageState = context && context.page_state && typeof context.page_state === "object" ? context.page_state : null;
  if (page && page.id === "kv-calculator" && pageState) {
    return { ...args, __webMemory: buildWebMemory(state) };
  }
  // 网页在其他页：优先复用当前网页组的有效手动/自动绑定（保留根/组校验；显式 group 已提前短路）
  try {
    const bound = await injectBoundGroup(toolName, args, state);
    if (bound && bound.group) return bound;
  } catch (error) {
    if (!(error instanceof ToolError && error.code === "web_group_unbound")) throw error;
    // 无有效绑定：只有显式参数才允许脱离页面独立分析，否则报告缺上下文
  }
  if (explicit) return markExplicitOnly(args);
  const pageLabel = page && (page.title || page.id) ? String(page.title || page.id).slice(0, 64) : "其他";
  throw new ToolError(
    "web_memory_page_unavailable",
    `网页当前在「${pageLabel}」页且无有效数据组绑定，显存工具取不到显存页实时参数；请切到显存计算页、绑定当前网页组，或显式传 group / 计算参数独立分析`,
    { page_id: page ? String(page.id).slice(0, 64) : null, hint: "switch_page_bind_or_explicit" },
  );
}

async function verifyAutoBinding(bound, context, webGroupId) {
  if (bound.source !== "auto") return null;
  const mcp = context.mcp && typeof context.mcp === "object" ? context.mcp : null;
  if (
    !mcp
    || mcp.status !== "ready"
    || mcp.registered !== true
    || mcp.local_group !== bound.local_group
  ) {
    throw new ToolError(
      "web_group_not_ready",
      "网页工作台尚未完成本地数据源登记；请在网页查看联动状态并补授权或重试后，再查询当前组",
      { web_group_id: webGroupId, hint: "web_workbench_register" },
    );
  }
  let loaded;
  try {
    loaded = await loadGroup(bound.local_group);
  } catch (error) {
    if (error instanceof ToolError && error.code === "missing_group") {
      throw new ToolError(
        "web_group_missing",
        `网页组对应的本机数据组 ${bound.local_group} 不存在；请在网页工作台重新登记该组，或确认 PAE_MCP_DATA_ROOT 指向网页授权的数据根`,
        { web_group_id: webGroupId, local_group: bound.local_group, hint: "web_workbench_register" },
      );
    }
    throw error;
  }
  if (loaded.manifest.web_group_id && loaded.manifest.web_group_id !== webGroupId) {
    throw new ToolError(
      "web_group_mismatch",
      "本机数据组的登记信息属于另一个网页组；请在网页工作台重新登记当前组，避免同名组串数据",
      {
        web_group_id: webGroupId,
        registered_web_group_id: loaded.manifest.web_group_id,
        hint: "web_workbench_register",
      },
    );
  }
  const marker = await readRootMarker(loaded.root);
  const contextRoot = mcp.root_id || null;
  if (marker && marker.root_id && contextRoot && marker.root_id !== contextRoot) {
    throw new ToolError(
      "web_root_mismatch",
      "本机数据根与网页授权并登记的数据根不一致；请在网页重新选择授权根，或把 MCP 的 PAE_MCP_DATA_ROOT 指向网页授权根",
      { web_root_id: contextRoot, mcp_root_id: marker.root_id, hint: "web_authorize_root" },
    );
  }
  if (!marker || !marker.root_id) {
    throw new ToolError(
      "web_root_mismatch",
      "本机数据根缺少网页授权标记；请在网页工作台重新选择并授权同一个本地数据根",
      { web_root_id: contextRoot, hint: "web_authorize_root" },
    );
  }
  if (!contextRoot) {
    throw new ToolError(
      "web_root_mismatch",
      "网页还没有可用的数据根授权；请在网页工作台选择并授权本地数据根后重试",
      { mcp_root_id: marker.root_id, hint: "web_authorize_root" },
    );
  }
  return loaded;
}

/** 旧合同：网页组已绑定本地组时注入 group（及 Profiling 选择）；未绑定抛 web_group_unbound。 */
async function injectBoundGroup(toolName, args, state) {
  const context = state.context;
  const webGroupId = state.web_group_id || context.group_id;
  if (!webGroupId) throw new ToolError(
    "web_group_unbound",
    "网页当前没有数据组；请在网页工作台选择数据组，或显式传 group 独立分析本地数据",
    { hint: "bind_web_group" },
  );
  const bindings = Array.isArray(state.bindings) ? state.bindings : [];
  const bound = state.binding && state.binding.web_group_id === webGroupId
    ? state.binding
    : bindings.find((item) => item && item.web_group_id === webGroupId);
  if (!bound || !bound.local_group) {
    throw new ToolError(
      "web_group_unbound",
      `网页当前数据组「${context.group_name || webGroupId}」尚未绑定到本机数据组；请在网页工作台完成本地数据根授权并登记数据源（会自动绑定），或调用 bind_web_group，或显式传 group 独立分析本地数据`,
      { web_group_id: webGroupId, web_group_name: context.group_name || null, hint: "bind_web_group" },
    );
  }
  const loaded = await verifyAutoBinding(bound, context, webGroupId);
  const next = { ...args, group: loaded ? loaded.group : bound.local_group };
  if (PROFILING_TOOLS.has(toolName) && context.card && context.selection) {
    next.__webSelection = {
      card: context.card,
      selection: context.selection,
      selection_label: context.selection_label || null,
    };
  }
  return next;
}

function workbenchCard(params) {
  const card = {};
  if (typeof params.cardKey === "string" && params.cardKey) card.key = params.cardKey;
  if (typeof params.rank === "string" && params.rank) card.label = params.rank;
  const rank = {};
  const match = typeof params.rank === "string" ? /^tp(\d+)·ep(\d+)·rank(\d+)$/.exec(params.rank) : null;
  if (match) Object.assign(rank, { tp: Number(match[1]), ep: Number(match[2]), rn: Number(match[3]) });
  if (Number.isInteger(params.stage)) rank.pp = params.stage;
  if (Object.keys(rank).length) card.rank = rank;
  return Object.keys(card).length ? card : null;
}

function workbenchSelectionParams(params) {
  const kind = params.kind === "chunk" ? "pass" : params.kind;
  if (!["file", "pass", "layer", "pre", "post"].includes(kind)) return null;
  if (kind === "pass" && !Number.isInteger(params.passIdx)) return null;
  if (kind === "layer" && !Number.isInteger(params.w0)) return null;
  const selection = { kind };
  for (const key of ["passIdx", "w0", "w1", "layerJ", "t0", "t1", "chunkK"]) {
    if (Number.isFinite(params[key])) selection[key] = params[key];
  }
  if (Number.isFinite(params.stage)) selection.st = params.stage;
  return selection;
}

function injectWorkbenchProfilingSelection(toolName, args) {
  if (!PROFILING_TOOLS.has(toolName)) return args;
  const context = getWorkbenchContext();
  if (context.status === "unavailable" || context.page?.id !== "workload-analysis" ||
      !context.group || context.page_state?.ready !== true) return args;
  if (args.group !== undefined && args.group !== null && args.group !== context.group) return args;

  const explicitCard = args.card !== undefined && args.card !== null && String(args.card).trim() !== "";
  const params = context.page_state.params && typeof context.page_state.params === "object"
    ? context.page_state.params : {};
  const card = explicitCard ? null : workbenchCard(params);
  const selection = card ? workbenchSelectionParams(params) : null;
  return {
    ...args,
    group: args.group ?? context.group,
    ...(selection ? {
      __webSelection: {
        card,
        selection,
        selection_label: typeof params.scope === "string" && params.scope ? params.scope : "独立工作台当前选择",
      },
    } : {}),
  };
}

export async function injectWebContext(toolName, args) {
  if (!GROUP_BOUND_TOOLS.has(toolName)) return args;
  if (MEMORY_TOOLS.has(toolName)) {
    if (args.group !== undefined && args.group !== null) return args;
    return injectWebMemoryContext(toolName, args);
  }
  if (args.group !== undefined && args.group !== null) {
    return PROFILING_TOOLS.has(toolName) ? injectWorkbenchProfilingSelection(toolName, args) : args;
  }
  const state = await loadWebStateForInjection();
  if (!state || !state.paired || !state.browser_connected || !state.context) {
    return PROFILING_TOOLS.has(toolName) ? injectWorkbenchProfilingSelection(toolName, args) : args;
  }
  return injectBoundGroup(toolName, args, state);
}
