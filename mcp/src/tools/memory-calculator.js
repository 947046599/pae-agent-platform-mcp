import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { ToolError } from "../errors.js";
import { buildMemoryInput, estimateMemory, loadKv, resolveModel } from "../lib/kv.js";
import { RUNTIME_ROOT } from "../lib/runtime.js";

const pages = new Map();
const root = path.join(RUNTIME_ROOT, "kv-calculator");
let template;

function calculatorOptions(args) {
  const kv = loadKv();
  const model = resolveModel(kv, args.model);
  if (!model) throw new ToolError("unknown_model", "请使用显存计算目录中的模型名");
  const { catalog, device, util } = kv.KVC;
  const variants = catalog.variantOptions(model);
  const variant = args.weight_repo
    ? variants.find(item => catalog.variantKey(item) === args.weight_repo)
    : catalog.pickDefaultVariant(model, variants);
  if (!variant && (args.weight_repo || !args.checkpoint_weight_gb_per_npu)) {
    throw new ToolError("weight_unavailable", "请指定当前模型的权重仓库", variants.map(catalog.variantKey));
  }
  const config = variant?.config || model.model_config;
  const defaults = model.defaults || {};
  const quantization = variant?.quant || defaults.quantization || model.quantization_default;
  if (args.quantization && args.quantization !== quantization && !args.checkpoint_weight_gb_per_npu) {
    throw new ToolError("weight_unavailable", "请使用与量化匹配的 weight_repo 或指定每 rank 权重");
  }
  const dies = device.diesPerCard(device.normalizeDeviceFamily(args.device_type)) || 1;
  const tp = args.tp ?? defaults.serving?.tp ?? 1;
  const dp = args.dp ?? Math.max(1, Math.floor((args.num_npus ?? defaults.num_npus ?? 1) * dies / tp));
  const cards = Math.ceil(tp * dp / dies);
  if (args.num_npus && args.num_npus !== cards) throw new ToolError("invalid_params", "卡数与 TP、DP 不匹配");
  return { chat_template: "chat-thinking", gpu_memory_utilization: 0.9, quantization,
    max_model_len: util.innerConfig(model.model_config || {}).max_position_embeddings,
    ...args, tp, dp, ep: args.ep ?? tp * dp, num_npus: cards, calculator: { variant, config } };
}

function pageConfig(args, options, input, model, hbm) {
  const { variant, config } = options.calculator;
  const repo = variant ? loadKv().KVC.catalog.variantKey(variant) : null;
  const fields = { ...input.serving, ...args, ep: options.ep, npu_hbm_gb: hbm,
    autoEp: args.ep == null, max_num_seqs: args.max_num_seqs,
    input_len: input.input_len, output_len: input.output_len,
    spec_type: input.serving.num_speculative_tokens ? "mtp" : "none",
    chat_mode: options.chat_template === "none" ? "none" : "chat",
    thinking_mode: options.chat_template === "chat-no-thinking" ? "off" : "on",
    enable_dsa_cp: options.enable_dsa_cp === false ? "off" : "on" };
  return { fields, repo, config, model };
}

export async function renderWorkbenchMemory(args) {
  const options = calculatorOptions(args);
  const { input, model } = buildMemoryInput(options);
  const hbm = args.hbm_gib ?? loadKv().KVC.common.DEVICE_HBM_GB[input.device_type];
  return renderPage(pageConfig(args, options, input, model.name, hbm), null, { proxy: true });
}

export async function handleMemoryCalculator(args) {
  const options = calculatorOptions(args);
  const estimate = await estimateMemory(options);
  if (estimate.error) throw new ToolError(estimate.error.code, estimate.error.message);
  const uri = "pae://memory/" + randomUUID();
  const now = Date.now();
  for (const [key, page] of pages) if (page.expires <= now) pages.delete(key);
  if (pages.size >= 128) pages.delete(pages.keys().next().value);
  const page = pageConfig(args, options, estimate.input, estimate.model, estimate.gib.npu_hbm);
  pages.set(uri, { ...page, expires: now + 1800000 });
  const title = estimate.model + " · " + args.device_type + " 推理显存";
  return { ...estimate, artifact: { uri, title, name: "memory.html", mimeType: "text/html" } };
}

async function inlineCalculator() {
  const html = await readFile(path.join(root, "index.html"), "utf8");
  const assets = [...html.matchAll(/<script src="([^"]+)"><\/script>|<link rel="stylesheet" href="([^"]+)">/g)];
  const blocks = await Promise.all(assets.map(async ([, script, css]) => {
    const source = await readFile(path.join(root, script || css), "utf8");
    return css ? "<style>" + source + "</style>" : "<script>" + source.replace(/<\/script/gi, "<\\/script") + "</script>";
  }));
  let page = html;
  for (const [index, match] of assets.entries()) page = page.replace(match[0], () => blocks[index]);
  const setup = await readFile(new URL("../lib/memory.html", import.meta.url), "utf8");
  return page.replace("</body>", () => setup + "</body>");
}

export async function readMemoryPage(uri) {
  const page = pages.get(uri);
  if (!page || page.expires <= Date.now()) return null;
  const snapshot = page.fields.checkpoint_weight_gb_per_npu || !page.repo
    ? null : loadKv().KVC.checkpoint.getCached(...page.repo.split("/"));
  return renderPage(page, snapshot);
}

async function renderPage(page, snapshot, renderOptions = {}) {
  template ??= await inlineCalculator();
  const payload = JSON.stringify({
    ...page,
    snapshot,
    proxy: renderOptions.proxy === true,
  }).replaceAll("<", "\\u003c");
  return template.replace("/*PAE_INPUT*/", () => payload);
}
