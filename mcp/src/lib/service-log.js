import fsp from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";
import { ToolError } from "../errors.js";
import { resolveGroupPath } from "../groups.js";
import { RUNTIME_ROOT } from "./runtime.js";

const require = createRequire(import.meta.url);
const MAX_SERVICE_LOG_BYTES = 64 * 1024 * 1024;
const MAX_PLOT_BYTES = 128 * 1024 * 1024;
const MAX_STATS_BYTES = 16 * 1024 * 1024;

let parserCache = null;
let mapCache = null;

export function loadSchedulerParser() {
  if (!parserCache) {
    parserCache = require(path.join(RUNTIME_ROOT, "vllm-scheduler", "js", "parser.js"));
  }
  return parserCache;
}

export function loadServiceLogMap() {
  if (!mapCache) {
    mapCache = require(path.join(RUNTIME_ROOT, "query", "servicelog_map.js"));
  }
  return mapCache;
}

function entryOf(value) {
  if (typeof value === "string") return { path: value, name: null };
  if (value && typeof value === "object" && typeof value.path === "string") {
    return { path: value.path, name: typeof value.name === "string" ? value.name : null };
  }
  return null;
}

export async function readGroupText(loaded, entry, maxBytes, label) {
  const spec = entryOf(entry);
  if (!spec) throw new ToolError("invalid_manifest", `${label} 的清单字段必须是路径字符串或 {path,name}`);
  const filePath = await resolveGroupPath(loaded, spec.path);
  const stat = await fsp.stat(filePath);
  if (!stat.isFile()) throw new ToolError("invalid_manifest", `${label} 指向的不是文件`);
  if (stat.size > maxBytes) throw new ToolError("input_too_large", `${label} 超过允许的大小上限`);
  return fsp.readFile(filePath, "utf8");
}

function emptySlot(label) {
  return { name: label, found: {}, stats: null };
}

async function parseSlot(loaded, entry, label, errors, required) {
  if (entry === undefined || entry === null) {
    if (required) errors.push(`${label} 未在清单中配置`);
    return null;
  }
  try {
    const text = await readGroupText(loaded, entry, MAX_SERVICE_LOG_BYTES, label);
    const VPP = loadSchedulerParser();
    const parsed = VPP.parseServiceLog(text) || {};
    const found = parsed.found && typeof parsed.found === "object" ? parsed.found : {};
    if (!Object.keys(found).length) {
      errors.push(`${label} 未能识别出服务化参数`);
      return { name: label, found: {}, stats: parsed.stats || null };
    }
    return { name: label, found, stats: parsed.stats || null };
  } catch (error) {
    errors.push(`${label} 读取失败：${error instanceof ToolError ? error.message : "文件不可读取"}`);
    return null;
  }
}

export async function loadServiceLogBundle(loaded) {
  const section = loaded.manifest.serviceLog;
  if (!section || typeof section !== "object" || Array.isArray(section)) {
    return { configured: false, pdMode: null, log: null, logP: null, logD: null, logAny: null, errors: [] };
  }
  const errors = [];
  const log = await parseSlot(loaded, section.log, "服务化日志", errors, false);
  const logP = await parseSlot(loaded, section.logP, "P 节点日志", errors, false);
  const logD = await parseSlot(loaded, section.logD, "D 节点日志", errors, false);
  const hasAny = Boolean(log || logP || logD);
  if (!hasAny && section.log === undefined && section.logP === undefined && section.logD === undefined) {
    errors.push("serviceLog 未配置 log / logP / logD");
  }
  const hint = (log && log.found && log.found.pdHint) || (logP && logP.found && logP.found.pdHint) || null;
  let pdMode = section.pdMode === "disagg" || section.pdMode === "colocated" ? section.pdMode : null;
  if (!pdMode) pdMode = (logP || logD) ? "disagg" : (hint === "disagg" ? "disagg" : "colocated");
  let logAny = null;
  if (pdMode === "disagg" && log && !logP && !logD) logAny = log;
  return { configured: true, pdMode, log, logP, logD, logAny, errors };
}

export function serviceLogSnapshot(loaded, bundle) {
  return {
    group_id: loaded.group,
    group_name: loaded.manifest.name || loaded.group,
    pdMode: bundle.pdMode,
    log: bundle.log,
    logP: bundle.logP,
    logD: bundle.logD,
    logAny: bundle.logAny,
  };
}

export function serviceLogContext(loaded, bundle) {
  const map = loadServiceLogMap();
  const context = map.contextFromSnapshot(serviceLogSnapshot(loaded, bundle));
  if (!bundle.configured) {
    return { ...context, missing: ["serviceLog"], errors: [] };
  }
  if (!context.ready) {
    return { ...context, missing: context.name ? ["参数"] : ["log 记录"], errors: bundle.errors };
  }
  return { ...context, errors: bundle.errors };
}

export async function readPlotText(loaded, entry) {
  return readGroupText(loaded, entry, MAX_PLOT_BYTES, "请求分布图");
}

export async function readStatsText(loaded, entry) {
  return readGroupText(loaded, entry, MAX_STATS_BYTES, "aisbench 实测结果");
}

export function isServiceLogSection(value) {
  return Boolean(value && typeof value === "object" && !Array.isArray(value));
}

export const SERVICE_LOG_LIMITS = {
  maxServiceLogBytes: MAX_SERVICE_LOG_BYTES,
  maxPlotBytes: MAX_PLOT_BYTES,
  maxStatsBytes: MAX_STATS_BYTES,
};
