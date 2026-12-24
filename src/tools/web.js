import { ToolError } from "../errors.js";
import { getWorkbench } from "./workbench.js";
import { requestWorkbenchApply } from "../lib/workbench-context.js";
import { dataRoot, loadGroup } from "../groups.js";
import {
  bindWebGroup, getCommand, getWebState, hasWebSession, pairWebSession, postApplyCommand, postLocate,
  webLinkAllowUnpaired, webLinkEnabled, webSessionInfo,
} from "../lib/web-link.js";

const WAIT_DEFAULT_MS = 5000;
const WAIT_MAX_MS = 15000;
const POLL_INTERVAL_MS = 80;

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function shapeCard(card) {
  if (!card || typeof card !== "object") return null;
  const out = {};
  if (card.index !== undefined) out.index = Number(card.index);
  if (typeof card.key === "string") out.key = card.key.slice(0, 128);
  if (typeof card.label === "string") out.label = card.label.slice(0, 128);
  if (card.rank && typeof card.rank === "object") {
    out.rank = {};
    for (const axis of ["dp", "pp", "tp", "dcp", "ep", "rn"]) {
      if (card.rank[axis] !== undefined) out.rank[axis] = Number(card.rank[axis]);
    }
  }
  return out;
}

function shapeSelection(selection) {
  if (!selection || typeof selection !== "object") return null;
  const out = {};
  for (const key of [
    "kind", "passIdx", "chunkK", "w0", "w1", "t0", "t1", "layerJ",
    "spec", "specStep", "phase", "st", "op",
  ]) {
    const value = selection[key];
    if (value === undefined || value === null) continue;
    if (typeof value === "string") out[key] = value.slice(0, 256);
    else if (typeof value === "number" && Number.isFinite(value)) out[key] = value;
  }
  return out;
}

function shapeMcp(mcp) {
  if (!mcp || typeof mcp !== "object") return null;
  const out = {};
  if (typeof mcp.status === "string") out.status = mcp.status.slice(0, 24);
  if (typeof mcp.registered === "boolean") out.registered = mcp.registered;
  for (const key of ["local_group", "root_id", "root_name", "error"]) {
    if (typeof mcp[key] === "string") out[key] = mcp[key].slice(0, 200);
  }
  return Object.keys(out).length ? out : null;
}

const WEB_PAGE_IDS = new Set([
  "home", "workload-analysis", "kv-calculator", "vllm-scheduler",
  "host-analysis", "vllm-model-visualize", "community-daily", "guide",
]);
const WEB_ACTION_KINDS = new Set([
  "navigate", "group_switch", "selection", "scheduler_params", "scheduler_result",
  "memory_params", "memory_result", "host_file", "host_thread",
]);
const MAX_RECENT_ACTIONS = 8;
const MAX_ACTION_CHANGES = 5;
const WEB_PARAM_FIELDS = {
  scheduler_params: new Set([
    "mnbt", "mns", "mml", "kv_tokens", "block_size", "chunked", "long_th",
    "max_pp", "policy", "srf_th", "long_max_wait_ms", "prefix_cache", "prefix_hit",
    "mode", "rate", "client_c", "req_num", "pd_mode",
    "p_parallel.dp", "p_parallel.pp", "p_parallel.tp", "p_parallel.ep",
    "d_parallel.dp", "d_parallel.pp", "d_parallel.tp", "d_parallel.ep",
  ]),
  memory_params: new Set([
    "model", "quantization", "device_type", "num_npus", "tp", "input_len", "output_len",
  ]),
};

function shapePage(page) {
  if (!page || typeof page !== "object") return null;
  if (typeof page.id !== "string" || !WEB_PAGE_IDS.has(page.id)) return null;
  if (typeof page.route !== "string" || page.route !== `#${page.id}`) return null;
  return {
    id: page.id,
    title: typeof page.title === "string" ? page.title.slice(0, 64) : page.id,
    route: page.route,
  };
}

function shapeBoundedValue(value, depth = 0) {
  if (depth > 4) return undefined;
  if (typeof value === "string") return value.slice(0, 256);
  if (typeof value === "number") return Number.isFinite(value) ? value : undefined;
  if (typeof value === "boolean") return value;
  if (Array.isArray(value)) {
    return value.slice(0, 64).map((item) => shapeBoundedValue(item, depth + 1))
      .filter((item) => item !== undefined);
  }
  if (!value || typeof value !== "object") return undefined;
  const out = {};
  for (const key of Object.keys(value).slice(0, 64)) {
    if (!/^[A-Za-z0-9_]{1,64}$/.test(key)) continue;
    const shaped = shapeBoundedValue(value[key], depth + 1);
    if (shaped !== undefined) out[key] = shaped;
  }
  return out;
}

function shapeParamValue(value) {
  if (value === null) return null;
  if (typeof value === "boolean") return value;
  if (typeof value === "number") {
    return Number.isFinite(value) && Math.abs(value) <= 1e15 ? value : undefined;
  }
  if (typeof value === "string") return value.slice(0, 80);
  return undefined;
}

function shapeActionChanges(kind, changes) {
  const fields = WEB_PARAM_FIELDS[kind];
  if (!fields || !Array.isArray(changes)) return undefined;
  const out = [];
  for (const raw of changes.slice(0, MAX_ACTION_CHANGES)) {
    if (!raw || typeof raw !== "object" || typeof raw.key !== "string" || !fields.has(raw.key)) continue;
    if (!Object.prototype.hasOwnProperty.call(raw, "before")
      || !Object.prototype.hasOwnProperty.call(raw, "after")) continue;
    const before = shapeParamValue(raw.before);
    const after = shapeParamValue(raw.after);
    if (before === undefined || after === undefined) continue;
    out.push({ key: raw.key, before, after });
  }
  return out.length ? out : undefined;
}

const shapeBool = (value) => (typeof value === "boolean" ? value : undefined);
const shapeNumber = (value) => (
  typeof value === "number" && Number.isFinite(value) ? value : undefined
);
const shapeInt = (value) => (
  typeof value === "number" && Number.isInteger(value) ? value : undefined
);
const shapeText = (max) => (value) => (
  typeof value === "string" ? value.slice(0, max) : undefined
);
const shapeNested = (value) => shapeBoundedValue(value, 0);
const shapeFilename = (value) => {
  if (typeof value !== "string") return undefined;
  const name = value.replace(/\\/g, "/").split("/").pop().trim();
  if (!name || name === "." || name === "..") return undefined;
  return name.slice(0, 200);
};
const shapeSelectionField = (value) => {
  const out = shapeSelection(value);
  return Object.keys(out).length ? out : undefined;
};
const shapeCardField = (value) => {
  const out = shapeCard(value);
  return out && Object.keys(out).length ? out : undefined;
};

const PAGE_STATE_SPECS = {
  "workload-analysis": {
    ready: shapeBool,
    group_id: shapeText(128),
    group_name: shapeText(200),
    dataset_id: shapeText(128),
    dataset_label: shapeText(200),
    form: shapeText(32),
    model: shapeText(120),
    selection: shapeSelectionField,
    card: shapeCardField,
    selection_label: shapeText(200),
    layer_count: shapeInt,
    rank_count: shapeInt,
  },
  "kv-calculator": {
    ready: shapeBool,
    model: shapeText(120),
    quantization: shapeText(32),
    device_type: shapeText(32),
    num_npus: shapeInt,
    tp: shapeInt,
    input_len: shapeInt,
    output_len: shapeInt,
    error: shapeText(200),
    has_result: shapeBool,
    result: shapeNested,
  },
  "vllm-scheduler": {
    ready: shapeBool,
    dataset: shapeText(160),
    n_reqs: shapeNumber,
    c0: shapeNumber,
    lam: shapeNumber,
    isl: shapeNumber,
    has_log: shapeBool,
    has_obs_stats: shapeBool,
    pd_mode: shapeText(24),
    precision: shapeText(32),
    mounted: shapeNested,
    params: shapeNested,
    metrics: shapeNested,
    error: shapeText(200),
  },
  "host-analysis": {
    ready: shapeBool,
    error: shapeText(200),
    format: shapeText(32),
    file: shapeFilename,
    cpu_filter: shapeText(64),
    summary: shapeNested,
    selected: shapeNested,
    top: shapeNested,
  },
};

function shapePageState(state, pageId) {
  if (!state || typeof state !== "object" || Array.isArray(state)) return null;
  const spec = PAGE_STATE_SPECS[pageId] || { ready: shapeBool };
  const out = {};
  for (const [key, cleaner] of Object.entries(spec)) {
    if (!(key in state) || state[key] === null || state[key] === undefined) continue;
    const shaped = cleaner(state[key]);
    if (shaped !== undefined) out[key] = shaped;
  }
  return Object.keys(out).length ? out : null;
}

function shapeRecentActions(actions) {
  if (!Array.isArray(actions)) return null;
  const out = [];
  for (const action of actions) {
    if (!action || typeof action !== "object") continue;
    if (!WEB_ACTION_KINDS.has(action.kind)) continue;
    if (typeof action.page_id !== "string" || !WEB_PAGE_IDS.has(action.page_id)) continue;
    const shaped = {
      kind: action.kind,
      page_id: action.page_id,
      title: typeof action.title === "string" ? action.title.slice(0, 64) : action.page_id,
      summary: typeof action.summary === "string" ? action.summary.slice(0, 200) : "",
    };
    if (typeof action.at === "number" && Number.isFinite(action.at)) shaped.at = action.at;
    const changes = shapeActionChanges(action.kind, action.changes);
    if (changes) shaped.changes = changes;
    out.push(shaped);
  }
  return out.slice(-MAX_RECENT_ACTIONS);
}

function shapeContext(context) {
  if (!context || typeof context !== "object") return null;
  const out = {};
  for (const key of [
    "group_id", "group_name", "dataset_id", "dataset_label", "label",
    "form", "model", "selection_label",
  ]) {
    if (typeof context[key] === "string") out[key] = context[key].slice(0, 256);
  }
  if (context.ready !== undefined) out.ready = Boolean(context.ready);
  for (const key of ["layer_count", "rank_count", "layerCount", "rankCount"]) {
    if (typeof context[key] === "number" && Number.isFinite(context[key])) out[key] = context[key];
  }
  out.card = shapeCard(context.card);
  out.selection = shapeSelection(context.selection);
  out.mcp = shapeMcp(context.mcp);
  const page = shapePage(context.page);
  if (page) out.page = page;
  const pageState = shapePageState(context.page_state, page && page.id);
  if (pageState) out.page_state = pageState;
  const actions = shapeRecentActions(context.recent_actions);
  if (actions) out.recent_actions = actions;
  return out;
}

function shapeBinding(binding) {
  if (!binding || typeof binding !== "object" || !binding.local_group) return null;
  return {
    web_group_id: binding.web_group_id || null,
    local_group: binding.local_group,
    ...(binding.bound_at !== undefined ? { bound_at: binding.bound_at } : {}),
    ...(typeof binding.source === "string" ? { source: binding.source } : {}),
    ...(typeof binding.root_id === "string" ? { root_id: binding.root_id } : {}),
    ...(typeof binding.root_name === "string" ? { root_name: binding.root_name } : {}),
  };
}

function shapeBindings(bindings) {
  if (!Array.isArray(bindings)) return [];
  return bindings.map(shapeBinding).filter(Boolean);
}

function shapeWebState(state) {
  const context = shapeContext(state.context);
  const info = webSessionInfo();
  return {
    configured: true,
    paired: Boolean(state.paired),
    status: state.status || (state.paired ? (state.browser_connected ? "connected" : "browser_disconnected") : "not_paired"),
    session_id: state.session_id || (info && info.sessionId) || null,
    agent_name: state.agent_name || (info && info.agentName) || null,
    browser_connected: Boolean(state.browser_connected),
    selection_version: Number.isFinite(Number(state.selection_version)) ? Number(state.selection_version) : null,
    context,
    web_group_id: state.web_group_id || (context && context.group_id) || null,
    binding: shapeBinding(state.binding),
    bindings: shapeBindings(state.bindings),
    pair_expires_at: state.pair_expires_at !== undefined ? state.pair_expires_at : null,
  };
}

function shapeWorkbench(state) {
  const context = state.context && typeof state.context === "object" ? state.context : {};
  const wb = context.workbench;
  if (!wb || typeof wb !== "object" || !Array.isArray(wb.groups)) return null;
  const groups = [];
  for (const raw of wb.groups.slice(0, 32)) {
    if (!raw || typeof raw !== "object") continue;
    const gid = typeof raw.id === "string" ? raw.id.slice(0, 128) : "";
    if (!gid) continue;
    const out = {
      web_group_id: gid,
      name: typeof raw.name === "string" ? raw.name.slice(0, 200) : gid,
      sources: [],
    };
    const mcp = shapeMcp(raw.mcp);
    if (mcp) out.mcp = mcp;
    if (Array.isArray(raw.sources)) {
      for (const src of raw.sources.slice(0, 12)) {
        if (!src || typeof src !== "object") continue;
        const type = typeof src.type === "string" ? src.type.slice(0, 24) : "";
        const name = typeof src.name === "string" ? src.name.slice(0, 200) : "";
        if (type && name) out.sources.push({ type, name });
      }
    }
    groups.push(out);
  }
  return { ready: wb.ready === true, groups };
}

export async function handleGetWebContext() {
  if (!webLinkEnabled()) {
    return {
      configured: false,
      paired: false,
      status: "not_configured",
      hint: "设置 PAE_MCP_WEB_URL 为 PAE 网页服务地址（例如 http://127.0.0.1:3000），再从网页联动面板复制配对码并调用 pair_web_session",
    };
  }
  if (!hasWebSession() && !webLinkAllowUnpaired()) {
    return {
      configured: true,
      paired: false,
      status: "not_paired",
      hint: "请在网页联动面板复制配对码，然后调用 pair_web_session 完成配对",
    };
  }
  const state = await getWebState();
  return shapeWebState(state);
}

export async function handleGetWorkbenchMounts() {
  if (!webLinkEnabled()) {
    if (dataRoot()) return { ...await getWorkbench(), source: "local_agent" };
    return {
      configured: false,
      status: "not_configured",
      hint: "设置 PAE_MCP_WEB_URL 为 PAE 网页服务地址后，可读取网页工作台实际显示的挂载清单（即使 MCP 数据根尚未登记）",
    };
  }
  if (!hasWebSession() && !webLinkAllowUnpaired()) {
    return {
      configured: true,
      paired: false,
      status: "not_paired",
      hint: "请在网页联动面板复制配对码，然后调用 pair_web_session 完成配对",
    };
  }
  const state = await getWebState();
  const status = state.status || (state.paired ? (state.browser_connected ? "connected" : "browser_disconnected") : "not_paired");
  const base = {
    configured: true,
    paired: Boolean(state.paired),
    status,
    browser_connected: Boolean(state.browser_connected),
    selection_version: Number.isFinite(Number(state.selection_version)) ? Number(state.selection_version) : null,
    web_group_id: state.web_group_id || (state.context && state.context.group_id) || null,
    binding: shapeBinding(state.binding),
    bindings: shapeBindings(state.bindings),
    data_root_configured: Boolean(dataRoot()),
  };
  const workbench = shapeWorkbench(state);
  if (!workbench) {
    return {
      ...base,
      workbench: null,
      hint: "网页工作台还没有上报挂载清单；请确认浏览器已打开 PAE 平台、已建立数据组并已挂载数据源",
    };
  }
  return { ...base, workbench };
}

export async function handlePairWebSession(args) {
  await pairWebSession({ code: args.code, agentName: args.agent_name });
  const state = await getWebState();
  return {
    ok: true,
    ...shapeWebState(state),
    message: "网页会话已配对；令牌只保存在本 MCP 进程内，不会写入回包",
  };
}

export async function handleBindWebGroup(args) {
  const loaded = await loadGroup(args.group);
  const registeredWebGroup = typeof loaded.manifest.web_group_id === "string"
    ? loaded.manifest.web_group_id
    : null;
  if (registeredWebGroup) {
    const state = await getWebState();
    const current = state.web_group_id || (state.context && state.context.group_id) || null;
    const target = args.web_group_id || current;
    if (target && registeredWebGroup !== target) {
      throw new ToolError(
        "web_group_mismatch",
        "本机数据组的登记信息属于另一个网页组；请在网页工作台重新登记当前组后再绑定，避免同名组串数据",
        {
          web_group_id: target,
          registered_web_group_id: registeredWebGroup,
          hint: "web_workbench_register",
        },
      );
    }
  }
  const result = await bindWebGroup({
    localGroup: args.group,
    webGroupId: args.web_group_id,
  });
  const binding = shapeBinding(result.binding);
  if (!binding) throw new ToolError("web_invalid_response", "网页联动服务没有返回有效的绑定关系");
  return {
    ok: true,
    binding,
    bindings: shapeBindings(result.bindings),
    message: `网页数据组 ${binding.web_group_id || "(当前)"} 已绑定到本地数据组 ${binding.local_group}`,
  };
}

function buildTarget(args, state) {
  const target = { kind: args.kind };
  for (const key of [
    "passIdx", "chunkK", "chunk", "layerJ", "layer", "w0", "w1",
    "t0", "t1", "phase", "st", "op", "card",
  ]) {
    if (args[key] !== undefined && args[key] !== null) target[key] = args[key];
  }
  const datasetId = args.dataset_id
    || (state.context && state.context.dataset_id)
    || null;
  if (datasetId) target.datasetId = datasetId;
  return target;
}

function locateOutcome(command, requestId, expectedVersion) {
  if (command.status !== "done") return null;
  const result = command.result && typeof command.result === "object" ? command.result : {};
  if (result.ok) {
    return {
      ok: true,
      applied: true,
      status: "applied",
      request_id: requestId,
      expected_version: expectedVersion,
      message: result.message || "网页已定位到目标选择",
    };
  }
  return {
    ok: false,
    applied: false,
    status: "rejected",
    request_id: requestId,
    expected_version: expectedVersion,
    code: result.code || "rejected",
    message: result.message || "网页未应用该定位请求",
  };
}

export async function handleLocateWeb(args) {
  if (args.kind === "op" && !String(args.op || "").trim()) {
    throw new ToolError("invalid_argument", "kind=op 时必须提供 op（算子名称）");
  }
  const state = await getWebState();
  if (!state.paired) {
    throw new ToolError("not_paired", "网页会话尚未配对，请先调用 pair_web_session");
  }
  const expectedVersion = args.expected_version !== undefined
    ? Number(args.expected_version)
    : Number(state.selection_version);
  const target = buildTarget(args, state);
  const started = await postLocate({ expectedVersion, target });
  const requestId = String(started.request_id || "");
  if (!requestId) throw new ToolError("web_invalid_response", "网页联动服务没有返回定位请求编号");
  const waitMs = Math.max(50, Math.min(Number(args.wait_ms) || WAIT_DEFAULT_MS, WAIT_MAX_MS));
  const deadline = Date.now() + waitMs;
  while (true) {
    const command = await getCommand(requestId);
    const outcome = locateOutcome(command, requestId, expectedVersion);
    if (outcome) return outcome;
    if (Date.now() >= deadline) {
      return {
        ok: false,
        applied: false,
        status: "timeout",
        request_id: requestId,
        expected_version: expectedVersion,
        code: "timeout",
        message: "定位请求尚未回执；请检查网页连接后重新发起",
      };
    }
    await sleep(Math.min(POLL_INTERVAL_MS, Math.max(1, deadline - Date.now())));
  }
}

const SCHEDULER_APPLY_KEYS = [
  "mnbt", "mns", "mml", "kv_tokens", "block_size", "chunked", "long_th",
  "max_pp", "policy", "srf_th", "long_max_wait_ms", "prefix_cache", "prefix_hit",
  "mode", "rate", "client_c", "req_num", "pd_mode", "p_parallel", "d_parallel",
];
const MEMORY_APPLY_KEYS = [
  "model", "quantization", "device_type", "num_npus", "tp", "input_len", "output_len",
];

function buildApplyParams(args, keys) {
  const out = {};
  for (const key of keys) {
    if (args[key] === undefined || args[key] === null) continue;
    out[key] = args[key];
  }
  return out;
}

function shapeApplyReceipt(command, requestId) {
  const result = command && command.result && typeof command.result === "object" ? command.result : {};
  const applied = result.applied && typeof result.applied === "object" ? result.applied : null;
  if (result.ok && applied) {
    if (command.kind === "memory_params") {
      return {
        ok: true,
        applied: true,
        status: "applied",
        request_id: requestId,
        kind: "memory_params",
        web_group_id: command.web_group_id || null,
        result: applied.result && typeof applied.result === "object" ? applied.result : null,
      };
    }
    const params = applied.params && typeof applied.params === "object" ? applied.params : {};
    const metrics = applied.metrics && typeof applied.metrics === "object" ? applied.metrics : {};
    const receipt = {
      ok: true,
      applied: true,
      status: "applied",
      request_id: requestId,
      kind: command.kind || null,
      web_group_id: command.web_group_id || null,
      applied_params: params,
      dataset: applied.dataset || null,
      pd_mode: applied.pd_mode || null,
      precision: applied.precision || null,
      done: metrics.done !== undefined ? metrics.done : null,
      capped: metrics.capped !== undefined ? metrics.capped : null,
      preempts: metrics.preempts !== undefined ? metrics.preempts : null,
      sim_dur_s: metrics.sim_dur !== undefined ? metrics.sim_dur : null,
    };
    // 均值和尾延迟分开返回，单位显式标注（秒）
    if (metrics.ttft_mean !== undefined) {
      receipt.ttft = {
        unit: "s",
        mean_s: metrics.ttft_mean,
        p50_s: metrics.ttft_p50 !== undefined ? metrics.ttft_p50 : null,
        p90_s: metrics.ttft_p90 !== undefined ? metrics.ttft_p90 : null,
        p99_s: metrics.ttft_p99 !== undefined ? metrics.ttft_p99 : null,
      };
    }
    if (metrics.tpot_mean !== undefined) {
      receipt.tpot = {
        unit: "s",
        mean_s: metrics.tpot_mean,
        p50_s: metrics.tpot_p50 !== undefined ? metrics.tpot_p50 : null,
        p90_s: metrics.tpot_p90 !== undefined ? metrics.tpot_p90 : null,
      };
    }
    if (metrics.e2e_mean !== undefined) {
      receipt.e2e = {
        unit: "s",
        mean_s: metrics.e2e_mean,
        p50_s: metrics.e2e_p50 !== undefined ? metrics.e2e_p50 : null,
      };
    }
    if (metrics.throughput !== undefined) {
      receipt.throughput = { unit: "req/s", value: metrics.throughput };
    }
    if (metrics.out_tok !== undefined) receipt.out_tok = metrics.out_tok;
    return receipt;
  }
  if (result.ok) {
    return {
      ok: true,
      applied: false,
      status: "applied_without_receipt",
      request_id: requestId,
      kind: command.kind || null,
      web_group_id: command.web_group_id || null,
      message: "网页已应用，但回执缺少页面摘要",
    };
  }
  return {
    ok: false,
    applied: false,
    status: "rejected",
    request_id: requestId,
    kind: command.kind || null,
    code: result.code || "rejected",
    message: result.message || "网页未应用该请求",
  };
}

async function applyParamsOnWeb({ kind, params, expectedVersion, expectedGroupId, waitMs }) {
  const state = await getWebState();
  if (!state.paired) {
    throw new ToolError("not_paired", "网页会话尚未配对，请先调用 pair_web_session");
  }
  const currentGroup = state.web_group_id || (state.context && state.context.group_id) || null;
  const targetGroup = expectedGroupId || currentGroup;
  if (!targetGroup) {
    throw new ToolError("web_group_unbound", "网页当前没有数据组；请先在网页工作台选择数据组后再应用参数");
  }
  if (expectedGroupId && currentGroup && expectedGroupId !== currentGroup) {
    throw new ToolError(
      "group_mismatch",
      "网页当前数据组已切换，拒绝把旧请求应用到新数据组",
      { current_group_id: currentGroup, expected_group_id: expectedGroupId },
    );
  }
  const version = expectedVersion !== undefined && expectedVersion !== null
    ? Number(expectedVersion)
    : Number(state.selection_version);
  const started = await postApplyCommand({ kind, params, expectedVersion: version, expectedGroupId: targetGroup });
  const requestId = String(started.request_id || "");
  if (!requestId) throw new ToolError("web_invalid_response", "网页联动服务没有返回应用请求编号");
  const wait = Math.max(50, Math.min(Number(waitMs) || WAIT_DEFAULT_MS, WAIT_MAX_MS));
  const deadline = Date.now() + wait;
  while (true) {
    const command = await getCommand(requestId);
    if (command.status === "done") return shapeApplyReceipt(command, requestId);
    if (Date.now() >= deadline) {
      return {
        ok: false,
        applied: false,
        status: "timeout",
        request_id: requestId,
        kind,
        code: "timeout",
        message: "应用请求尚未回执；请检查网页连接后重新发起",
      };
    }
    await sleep(Math.min(POLL_INTERVAL_MS, Math.max(1, deadline - Date.now())));
  }
}

// 工作台页面表单使用的参数名（与网页联动 SCHEDULER_APPLY_KEY_MAP 一致）
const SCHEDULER_PAGE_KEY_MAP = {
  mnbt: "mnbt", mns: "mns", mml: "mml", kv_tokens: "kvTokens", block_size: "blockSize",
  chunked: "chunked", long_th: "longTh", max_pp: "maxPP", policy: "policy", srf_th: "srfTh",
  long_max_wait_ms: "longMaxWaitMs", prefix_cache: "prefixCache", prefix_hit: "prefixHit",
  mode: "mode", rate: "rate", client_c: "clientC", req_num: "reqNum", pd_mode: "pdMode",
  p_parallel: "pParallel", d_parallel: "dParallel",
};

function mapPageParams(params, keyMap) {
  return Object.fromEntries(Object.entries(params).map(([key, value]) => [keyMap[key] || key, value]));
}

function latencyBlock(metrics, prefix, unit, quantiles) {
  if (metrics[prefix + "Mean"] === undefined) return undefined;
  const block = { unit, mean_s: metrics[prefix + "Mean"] };
  for (const q of quantiles) block[q + "_s"] = metrics[prefix + q] ?? null;
  return block;
}

function schedulerWorkbenchReceipt(outcome) {
  const result = outcome.page_state?.result || {};
  return {
    ok: true, applied: true, status: "applied", request_id: outcome.id, kind: "scheduler_params",
    source: "workbench", tab_id: outcome.tab_id, group: outcome.group ?? null,
    applied_params: outcome.params, page_params: outcome.page_state?.params || null,
    ready: outcome.page_state?.ready === true,
    done: result.done ?? null, capped: result.capped ?? null, preempts: result.preempts ?? null,
    sim_dur_s: result.simDur ?? null, out_tok: result.outTok ?? null,
    ttft: latencyBlock(result, "ttft", "s", ["P50", "P90", "P99"]),
    tpot: latencyBlock(result, "tpot", "s", ["P50", "P90", "P99"]),
    e2e: latencyBlock(result, "e2e", "s", ["P50", "P90"]),
    throughput: result.throughput === undefined ? undefined : { unit: "tok/s", value: result.throughput },
  };
}

function memoryWorkbenchReceipt(outcome) {
  return {
    ok: true, applied: true, status: "applied", request_id: outcome.id, kind: "memory_params",
    source: "workbench", tab_id: outcome.tab_id, group: outcome.group ?? null,
    applied_params: outcome.params, page_params: outcome.page_state?.params || null,
    ready: outcome.page_state?.ready === true, result: outcome.page_state?.result ?? null,
  };
}

function failedWorkbenchReceipt(outcome, kind) {
  return {
    ok: false, applied: false, status: outcome.status, code: outcome.code || outcome.status,
    request_id: outcome.id ?? null, kind, source: "workbench",
    message: outcome.message || "工作台页面未能应用参数",
  };
}

/** 未配置网页联动时，直接写入独立工作台当前标签页（无需配对码）。 */
async function applyParamsOnWorkbench({ kind, page, params, expectedGroupId, waitMs }) {
  const outcome = await requestWorkbenchApply({
    page, params, expectedGroupId, waitMs: waitMs ?? WAIT_DEFAULT_MS,
  });
  if (!outcome.ok) return failedWorkbenchReceipt(outcome, kind);
  return kind === "memory_params" ? memoryWorkbenchReceipt(outcome) : schedulerWorkbenchReceipt(outcome);
}

export async function handleApplySchedulerParams(args) {
  const params = buildApplyParams(args, SCHEDULER_APPLY_KEYS);
  if (!Object.keys(params).length) {
    throw new ToolError("invalid_argument", "缺少可应用的调度参数（如 mnbt / mns / kv_tokens / policy / mode 等）");
  }
  if (!webLinkEnabled()) {
    return applyParamsOnWorkbench({
      kind: "scheduler_params", page: "vllm-scheduler", params: mapPageParams(params, SCHEDULER_PAGE_KEY_MAP),
      expectedGroupId: args.expected_group_id, waitMs: args.wait_ms,
    });
  }
  return applyParamsOnWeb({
    kind: "scheduler_params",
    params,
    expectedVersion: args.expected_version,
    expectedGroupId: args.expected_group_id,
    waitMs: args.wait_ms,
  });
}

export async function handleApplyMemoryParams(args) {
  const params = buildApplyParams(args, MEMORY_APPLY_KEYS);
  if (!Object.keys(params).length) {
    throw new ToolError("invalid_argument", "缺少可应用的显存参数（如 model / num_npus / tp / input_len 等）");
  }
  if (!webLinkEnabled()) {
    return applyParamsOnWorkbench({
      kind: "memory_params", page: "kv-calculator", params,
      expectedGroupId: args.expected_group_id, waitMs: args.wait_ms,
    });
  }
  return applyParamsOnWeb({
    kind: "memory_params",
    params,
    expectedVersion: args.expected_version,
    expectedGroupId: args.expected_group_id,
    waitMs: args.wait_ms,
  });
}
