import { createRequire } from "node:module";
import path from "node:path";
import { RUNTIME_ROOT } from "./runtime.js";
import { ToolError, safeErrorMessage } from "../errors.js";

const require = createRequire(import.meta.url);
const KV_ROOT = path.join(RUNTIME_ROOT, "kv-calculator");
const QUERY_ROOT = path.join(RUNTIME_ROOT, "query");

const registry = new Map();
function fakeEl(id) {
  if (registry.has(id)) return registry.get(id);
  const element = {
    id, value: "", checked: false, textContent: "", innerHTML: "",
    style: {}, dataset: {}, options: [],
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    addEventListener() {}, removeEventListener() {},
    appendChild() {}, setAttribute() {}, removeAttribute() {},
    querySelector: () => null, querySelectorAll: () => [],
    insertAdjacentHTML(_position, html) { this.innerHTML += html; },
  };
  registry.set(id, element);
  return element;
}

let loaded = null;

function installDomShim() {
  if (globalThis.document && globalThis.window) return;
  globalThis.document = {
    getElementById: fakeEl,
    createElement: (tag) => fakeEl("el-" + tag + "-" + registry.size),
    addEventListener() {}, removeEventListener() {},
    body: fakeEl("body"), readyState: "complete",
    querySelector: () => null, querySelectorAll: () => [],
  };
  globalThis.window = globalThis;
  globalThis.addEventListener = () => {};
  globalThis.removeEventListener = () => {};
  globalThis.requestAnimationFrame = () => 0;
  globalThis.location = { origin: "http://local", search: "", hash: "" };
  globalThis.localStorage = { getItem: () => null, setItem() {} };
}

const MODULES = [
  "js/engine/util.js", "js/engine/data.js", "js/engine/common.js", "js/engine/device.js",
  "js/engine/profile.js", "js/engine/layout.js", "js/engine/pool_solver.js",
  "js/engine/layout_v4.js", "js/engine/layout_v41.js", "js/engine/layout_glm.js",
  "js/engine/kv_index.js", "js/engine/analysis.js", "js/engine/pp.js", "js/engine/evaluate.js",
  "js/mem_model.js", "js/models.js", "js/visualizer_catalog.js", "js/repo_meta.js",
  "js/checkpoint.js", "js/format.js", "js/latex.js", "js/catalog.js",
  "js/views/kpi.js", "js/views/kv_memory.js", "js/views/structure.js",
  "js/views/concurrency_charts.js", "js/views/host_memory.js",
];

export function loadKv() {
  if (loaded) return loaded;
  installDomShim();
  for (const rel of MODULES) require(path.join(KV_ROOT, rel));
  const { slim } = require(path.join(QUERY_ROOT, "kv_calculator.js"));
  const KVC = globalThis.KVC;
  if (!KVC) throw new Error("显存计算模块加载失败：未找到 KVC 全局对象");
  KVC.catalog.installOfficialVariants();
  KVC.catalog.patchGeneratedModels();
  const families = KVC.catalog.visibleFamilies();
  const byName = new Map(families.flatMap((family) => family.models).map((model) => [model.name, model]));
  loaded = { KVC, byName, slim };
  return loaded;
}

function looseKey(text) {
  return String(text || "").toLowerCase().replace(/[^a-z0-9]/g, "");
}

export function resolveModel(kv, name) {
  const wanted = String(name || "").trim();
  if (!wanted) return null;
  if (kv.byName.has(wanted)) return kv.byName.get(wanted);
  const lower = wanted.toLowerCase();
  for (const model of kv.byName.values()) {
    if (String(model.compute_name || "").toLowerCase() === lower) return model;
    if (String(model.name || "").toLowerCase() === lower) return model;
  }
  // 日志/Profiling 的模型名常带量化与 MTP 后缀（如 DeepSeek-V4-Flash-w8a8-mtp），逐段去尾按最长前缀匹配。
  const looseWanted = looseKey(wanted);
  const tryMatch = (target) => {
    const wantedNorm = target.toLowerCase();
    const wantedLoose = looseKey(target);
    for (const model of kv.byName.values()) {
      const names = [model.name, model.compute_name].filter(Boolean);
      if (names.some((item) => item.toLowerCase() === wantedNorm || looseKey(item) === wantedLoose)) return model;
    }
    return null;
  };
  const looseExact = tryMatch(wanted);
  if (looseExact) return looseExact;
  let current = wanted;
  while (current.includes("-")) {
    current = current.replace(/-[^-]*$/, "");
    if (!current) break;
    const match = tryMatch(current);
    if (match) return match;
  }
  if (looseWanted) {
    for (const model of kv.byName.values()) {
      const names = [model.name, model.compute_name].filter(Boolean);
      if (names.some((item) => looseKey(item) === looseWanted)) return model;
    }
  }
  return null;
}

function finiteNumber(value) {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function modelServingDefaults(model) {
  const defaults = (model && model.defaults) || {};
  const serving = Object.assign({}, defaults.serving || {});
  delete serving.pipeline_parallel_size;
  delete serving.pp_layer_partition;
  delete serving.async_scheduling;
  return { defaults, serving };
}

function deviceFamily(deviceType) {
  const text = String(deviceType || "").toUpperCase();
  if (/950|A5/.test(text)) return "A5";
  const match = text.match(/\bA[23]\b/);
  return match ? match[0] : null;
}

export function buildMemoryInput(options = {}) {
  const kv = loadKv();
  const KVC = kv.KVC;
  const model = resolveModel(kv, options.model);
  if (!model) {
    const names = Array.from(kv.byName.keys()).slice(0, 20);
    return { error: { code: "unknown_model", message: "没有这个内置模型；可用 catalog 中的模型名", models: names } };
  }
  const { defaults, serving } = modelServingDefaults(model);
  const baseServing = Object.assign({}, serving);
  const deviceType = String(options.device_type || defaults.device_type || model.device_type || "A2");
  const quant = String(options.quantization || defaults.quantization || model.quantization_default || "bf16");
  const baseTp = finiteNumber(baseServing.tp);
  const baseNpus = finiteNumber(defaults.num_npus);
  const tpChanged = finiteNumber(options.tp) !== null
    && Math.trunc(options.tp) !== Math.trunc(baseTp ?? NaN);
  const npusChanged = finiteNumber(options.num_npus) !== null
    && baseNpus !== null && Math.trunc(options.num_npus) !== Math.trunc(baseNpus);
  if (finiteNumber(options.tp) !== null) serving.tp = Math.trunc(options.tp);
  if (finiteNumber(options.dp) !== null) serving.dp = Math.trunc(options.dp);
  else if ((tpChanged || npusChanged) && serving.dp !== undefined) delete serving.dp;
  const epArg = finiteNumber(options.ep);
  if (epArg !== null) {
    const epValue = Math.trunc(epArg);
    if (epValue === 0) {
      serving.enable_expert_parallel = false;
      serving.ep = Math.max(1, Math.trunc(serving.tp ?? 1));
    } else if (epValue > 0) {
      serving.enable_expert_parallel = true;
      serving.ep = epValue;
    }
  }
  if (finiteNumber(options.max_model_len) !== null) serving.max_model_len = Math.trunc(options.max_model_len);
  if (finiteNumber(options.max_num_seqs) !== null) serving.max_num_seqs = Math.trunc(options.max_num_seqs);
  if (finiteNumber(options.max_num_batched_tokens) !== null) serving.max_num_batched_tokens = Math.trunc(options.max_num_batched_tokens);
  if (finiteNumber(options.block_size) !== null) serving.block_size = Math.trunc(options.block_size);
  if (finiteNumber(options.gpu_memory_utilization) !== null) serving.gpu_memory_utilization = options.gpu_memory_utilization;
  if (finiteNumber(options.num_speculative_tokens) !== null) serving.num_speculative_tokens = Math.trunc(options.num_speculative_tokens);
  const dies = KVC.device.diesPerCard(KVC.device.normalizeDeviceFamily(deviceType)) || 1;
  const pp = Math.max(1, Math.trunc(finiteNumber(serving.pipeline_parallel_size) ?? 1));
  const numNpus = finiteNumber(options.num_npus);
  let resolvedNpus;
  if (numNpus !== null) resolvedNpus = Math.trunc(numNpus);
  else if (baseNpus !== null) resolvedNpus = Math.trunc(baseNpus);
  else {
    const baseDp = Math.trunc(finiteNumber(baseServing.dp) ?? 1);
    const baseWorld = baseDp * Math.max(1, Math.trunc(baseTp ?? 1)) * pp;
    resolvedNpus = Math.max(1, Math.ceil(baseWorld / dies));
  }
  const modelConfig = options.calculator?.config || model.model_config || null;
  const inner = KVC.util.innerConfig(modelConfig || {});
  const topk = Math.trunc(inner.num_experts_per_tok || inner.moe_topk
    || inner.num_experts_per_token || inner.moe_top_k || 0);
  const nExp = Math.trunc(inner.num_local_experts || inner.n_routed_experts
    || inner.num_experts || inner.moe_num_experts || 0);
  const activationDims = (KVC.memModel && KVC.memModel.extractActivationDims)
    ? (KVC.memModel.extractActivationDims(modelConfig, null) || {}) : {};
  const memModelDims = modelConfig ? {
    hidden: Math.trunc(inner.hidden_size || 0),
    topk,
    nExp,
    maxBS: Math.trunc(finiteNumber(serving.max_num_seqs) ?? 0),
    intermediateSize: Math.trunc(activationDims.intermediateSize || 0),
    isVL: Boolean(activationDims.isVL),
    visionHidden: Math.trunc(activationDims.visionHidden || 0),
    visionInter: Math.trunc(activationDims.visionInter || 0),
    visionHeads: Math.trunc(activationDims.visionHeads || 0),
    visionTokens: Math.trunc(activationDims.visionTokens || 0),
  } : null;
  const input = {
    model: model.compute_name || model.name,
    quantization: quant,
    device_type: deviceType,
    num_npus: Math.max(1, resolvedNpus),
    input_len: finiteNumber(options.input_len) ?? finiteNumber(defaults.input_len),
    output_len: finiteNumber(options.output_len) ?? finiteNumber(defaults.output_len),
    chat_template: options.chat_template || "none",
    kv_cache_memory_gb: finiteNumber(options.kv_cache_memory_gb),
    spec_method: finiteNumber(serving.num_speculative_tokens) > 0 ? ((model.spec_method === "dspark") ? "dspark" : "mtp") : null,
    model_config: modelConfig,
    defaults: defaults.engine_defaults || null,
    serving,
    checkpoint_weight_gb_per_npu: finiteNumber(options.checkpoint_weight_gb_per_npu),
    weight_full_gb: finiteNumber(options.weight_full_gb),
  };
  if (options.hbm_gib != null) input.npu_hbm_override_gb = options.hbm_gib;
  if (options.calculator) {
    const { variant } = options.calculator;
    input.enable_dsa_cp = options.enable_dsa_cp ?? true;
    input.kv_cache_dtype = options.kv_cache_dtype === "auto" ? null : options.kv_cache_dtype;
    input.expert_dtype = variant?.expertDtype || null;
    input.defaults = { ...input.defaults, npu_graph_count: options.aclgraph_count ?? 5, cann_gb: options.cann_gb ?? 1 };
    input.enable_prefix_caching = true;
    if (serving.num_speculative_tokens > 0 && /dspark/i.test(variant?.repo)) input.spec_method = "dspark";
  }
  if (memModelDims) input.mem_model_dims = memModelDims;
  if (input.input_len === null) input.input_len = 3500;
  if (input.output_len === null) input.output_len = 0;
  return { kv, input, model, serving };
}

function checkpointVariant(kv, model) {
  const catalog = kv.KVC.catalog;
  if (!catalog || typeof catalog.variantOptions !== "function") return null;
  const variants = catalog.variantOptions(model);
  if (!variants || !variants.length) return null;
  return typeof catalog.pickDefaultVariant === "function"
    ? catalog.pickDefaultVariant(model, variants)
    : variants[0];
}

function checkpointOptionsFor(kv, model, input) {
  const KVC = kv.KVC;
  const cfg = input.model_config || model.model_config || {};
  const inner = KVC.util.innerConfig(cfg);
  const dies = KVC.device.diesPerCard(KVC.device.normalizeDeviceFamily(input.device_type)) || 1;
  const world = Math.max(1, Math.trunc(input.num_npus)) * dies;
  const serving = input.serving || {};
  const tp = Math.max(1, Math.trunc(finiteNumber(serving.tp) ?? world));
  const pp = Math.max(1, Math.trunc(finiteNumber(serving.pipeline_parallel_size) ?? 1));
  const dp = Math.max(1, Math.floor(world / (tp * pp)));
  const runtimeSpec = Math.max(0, Math.trunc(finiteNumber(serving.num_speculative_tokens) ?? 0));
  const profile = KVC.profile.buildModelProfile(input.model, input.quantization, cfg, runtimeSpec);
  const isMoe = Boolean(profile && profile.is_moe);
  const epCfg = finiteNumber(serving.ep);
  const ep = isMoe
    ? (epCfg !== null ? Math.trunc(epCfg)
      : (serving.enable_expert_parallel === false ? tp : dp * tp))
    : Math.trunc(tp);
  return {
    isMoe,
    tp,
    ep: Math.max(1, ep),
    mainLayers: Math.trunc(inner.num_hidden_layers || 0),
    enableMtp: runtimeSpec > 0,
    modelType: String(inner.model_type || ""),
    dsaCp: input.enable_dsa_cp !== undefined ? Boolean(input.enable_dsa_cp) : true,
    useSequenceParallelMoe: Boolean(serving.use_sequence_parallel_moe ?? input.use_sequence_parallel_moe),
  };
}

async function fetchCheckpointWeight(kv, model, input, variant = checkpointVariant(kv, model)) {
  if (!variant || !variant.repo) {
    throw new ToolError("weight_unavailable",
      "该模型在目录中没有权重仓库，无法读取 checkpoint 权重；可显式传 checkpoint_weight_gb_per_npu 继续计算");
  }
  const owner = variant.owner || "Eco-Tech";
  const repo = variant.repo;
  const opts = checkpointOptionsFor(kv, model, input);
  let rows;
  try {
    const result = await kv.KVC.checkpoint.moduleRowsFor(owner, repo, opts);
    rows = result && result.rows;
  } catch (error) {
    throw new ToolError("weight_unavailable",
      `无法从 ModelScope 读取 ${owner}/${repo} 的权重清单：${safeErrorMessage(error)}。`
      + "可检查网络后重试，或显式传 checkpoint_weight_gb_per_npu 继续计算");
  }
  const perBytes = (rows || []).reduce((sum, row) => sum + (Number(row.per_bytes) || 0), 0);
  if (!(perBytes > 0)) {
    throw new ToolError("weight_unavailable", `${owner}/${repo} 的权重清单为空；可显式传 checkpoint_weight_gb_per_npu 继续计算`);
  }
  return { gb: perBytes / (1024 ** 3), owner, repo };
}

export async function estimateMemory(options = {}) {
  const built = buildMemoryInput(options);
  if (built.error) return { error: built.error };
  const kv = built.kv;
  let weightSource = "explicit";
  let weightRepo = null;
  if (!(built.input.checkpoint_weight_gb_per_npu > 0)) {
    const fetched = await fetchCheckpointWeight(kv, built.model, built.input, options.calculator?.variant);
    built.input.checkpoint_weight_gb_per_npu = fetched.gb;
    weightSource = "modelscope";
    weightRepo = `${fetched.owner}/${fetched.repo}`;
  }
  let result;
  try {
    result = kv.KVC.evaluate.evaluateFromConfig(JSON.parse(JSON.stringify(built.input)), {});
  } catch (error) {
    return { error: { code: "estimate_failed", message: safeErrorMessage(error) } };
  }
  if (!result || result.ok === false || result.error) {
    return { error: { code: "estimate_failed", message: String((result && (result.error || result.message)) || "显存估算失败") } };
  }
  const slim = kv.slim(result, built.input, null);
  return {
    ok: true,
    model: built.model.name,
    weight: {
      source: weightSource,
      repo: weightRepo,
      checkpoint_weight_gb_per_npu: built.input.checkpoint_weight_gb_per_npu,
    },
    input: {
      quantization: built.input.quantization,
      device_type: built.input.device_type,
      num_npus: built.input.num_npus,
      input_len: built.input.input_len,
      output_len: built.input.output_len,
      chat_template: built.input.chat_template,
      serving: built.input.serving,
      checkpoint_weight_gb_per_npu: built.input.checkpoint_weight_gb_per_npu,
    },
    ...slim,
  };
}
