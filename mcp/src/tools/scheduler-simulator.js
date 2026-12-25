import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { ToolError } from "../errors.js";
import { loadGroup, sanitizeDisplayName } from "../groups.js";
import { RUNTIME_ROOT } from "../lib/runtime.js";
import { devicePhasesFor, parseSchedulerPlot, parseSchedulerStats } from "../lib/scheduler.js";
import { loadServiceLogBundle } from "../lib/service-log.js";
import { currentSchedulerTuning } from "./scheduler-tuning.js";

const root = path.join(RUNTIME_ROOT, "vllm-scheduler");
const pages = new Map();
const pageLifetime = 30 * 60 * 1000;
const pageLimit = 32;
const payloadLimit = 8 * 1024 * 1024;
let template;

async function loadOptionalGroup(group) {
  try {
    return await loadGroup(group);
  } catch (error) {
    if (!group && error instanceof ToolError && ["missing_data_root", "missing_group"].includes(error.code)) return null;
    throw error;
  }
}

function sourceName(entry, fallback) {
  return sanitizeDisplayName(entry?.name || fallback);
}

async function parsedSource(loaded, entry, parse, label, warnings) {
  if (!entry) return null;
  try {
    const parsed = await parse(loaded, entry);
    if (parsed) return parsed;
  } catch (error) {
    if (error instanceof ToolError) {
      warnings.push(`${label}：${error.message}`);
      return null;
    }
  }
  warnings.push(`${label}无法解析，请核对文件格式`);
  return null;
}

async function pageInput(group) {
  const loaded = await loadOptionalGroup(group);
  if (!loaded) return { group: null, plot: null, warnings: [] };
  const bundle = await loadServiceLogBundle(loaded);
  const section = loaded.manifest.serviceLog;
  const warnings = [...bundle.errors];
  const plot = await parsedSource(loaded, section?.plot, parseSchedulerPlot, "请求分布图", warnings);
  const stats = await parsedSource(loaded, section?.stats, parseSchedulerStats, "实测结果", warnings);
  return {
    group: loaded.group, name: sanitizeDisplayName(loaded.manifest.name || loaded.group),
    tuning: currentSchedulerTuning(loaded),
    pdMode: bundle.pdMode, log: bundle.logAny ? null : bundle.log,
    logP: bundle.logP || bundle.logAny, logD: bundle.logD,
    plot: plot && { ...plot, name: sourceName(section.plot, "请求分布图") },
    stats: stats && { data: stats, name: sourceName(section.stats, "实测结果") },
    hasProfiling: Boolean(loaded.manifest.profiling),
    devicePhases: plot ? await devicePhasesFor(loaded) : null,
    warnings,
  };
}

async function inlinePage() {
  let html = await readFile(path.join(root, "index.html"), "utf8");
  const scripts = [...html.matchAll(/<script src="(js\/[a-z]+\.js)"><\/script>/g)];
  const sources = await Promise.all(scripts.map(([, name]) => readFile(path.join(root, name), "utf8")));
  for (const [index, [tag]] of scripts.entries()) {
    const script = sources[index].replace(/<\/script/gi, "<\\/script");
    html = html.replace(tag, () => `<script>${script}</script>`);
  }
  return html;
}

function serialize(input) {
  const payload = JSON.stringify(input).replaceAll("<", "\\u003c");
  if (Buffer.byteLength(payload) > payloadLimit) {
    throw new ToolError("input_too_large", "数据组超出独立调度页内嵌上限，请在空白调度页导入分布图或调用 simulate_scheduler");
  }
  return payload;
}

async function renderPage(payload) {
  template ??= await inlinePage();
  return template.replace("<!--SCHEDULER_INPUT-->", () => payload);
}

export async function renderWorkbenchScheduler(args) {
  const input = await pageInput(args.group);
  return { group: input.group, revision: input.tuning?.revision ?? null, html: await renderPage(serialize(input)) };
}

export async function handleGetSchedulerSimulator(args) {
  const input = await pageInput(args.group);
  const payload = serialize(input);
  const uri = "pae://scheduler/" + randomUUID();
  const now = Date.now();
  for (const [key, page] of pages) if (page.expires <= now) pages.delete(key);
  if (pages.size >= pageLimit) pages.delete(pages.keys().next().value);
  pages.set(uri, { payload, expires: now + pageLifetime });
  const title = input.name ? `${input.name} · 调度仿真` : "调度仿真";
  return {
    ok: true, group: input.group, ready: Boolean(input.plot), nReqs: input.plot?.requests.length ?? 0,
    warnings: input.warnings, artifact: { uri, title, name: "scheduler.html", mimeType: "text/html" },
  };
}

export async function readSchedulerPage(uri) {
  const page = pages.get(uri);
  if (!page || page.expires <= Date.now()) return null;
  return renderPage(page.payload);
}
