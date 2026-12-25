import path from "node:path";
import { createRequire } from "node:module";
import { ToolError } from "../errors.js";
import { RUNTIME_ROOT } from "./runtime.js";
import { resolveGroupPath, safeReadGroupFile } from "../groups.js";

const require = createRequire(import.meta.url);
const MAX_HOST_BYTES = 512 * 1024 * 1024;
let analyzer = null;

function loadAnalyzer() {
  if (!analyzer) {
    analyzer = require(path.join(RUNTIME_ROOT, "host-analysis", "js", "analyzer.js"));
  }
  return analyzer;
}

function hostSection(loaded) {
  const section = loaded.manifest.host;
  if (!section) throw new ToolError("missing_data", "该数据组未挂载 Host trace（清单缺少 host 配置）");
  if (typeof section === "string") return { path: section, name: null };
  if (typeof section === "object" && !Array.isArray(section) && typeof section.path === "string") {
    return { path: section.path, name: typeof section.name === "string" ? section.name : null };
  }
  throw new ToolError("invalid_manifest", "host 配置必须是路径字符串或 {path,name}");
}

function hostDisplayName(loaded, section) {
  if (section.name && section.name.trim()) return section.name.trim().slice(0, 120);
  const name = loaded.manifest.name && String(loaded.manifest.name).trim();
  return name ? `Host trace（${name.slice(0, 80)}）` : "Host trace";
}

function pickThread(t) {
  return {
    comm: t.comm,
    rank: t.rank,
    runningUs: t.runningUs,
    pidCount: t.pidCount,
    preemptUs: t.preemptUs,
    resourceUs: t.resourceUs,
    irqUs: t.irqUs,
  };
}

function pickTop(t) {
  return {
    comm: t.comm,
    rank: t.rank,
    runningUs: t.runningUs,
    preemptUs: t.preemptUs,
    resourceUs: t.resourceUs,
    irqUs: t.irqUs,
    preemptPct: t.preemptPct,
    resourcePct: t.resourcePct,
    irqPct: t.irqPct,
    switches: t.switches,
    migrations: t.migrations,
    pidCount: t.pidCount,
  };
}

export async function buildHostAnalysis(loaded, { timeline = false } = {}) {
  const section = hostSection(loaded);
  const real = await resolveGroupPath(loaded, section.path);
  const fileInfo = await safeReadGroupFile(loaded, real, MAX_HOST_BYTES, "Host trace 文件");
  const buffer = fileInfo.buffer;
  const ext = path.extname(real).toLowerCase();
  const bytes = (start, end) => {
    const chunk = buffer.subarray(start, end);
    return chunk.buffer.slice(chunk.byteOffset, chunk.byteOffset + chunk.byteLength);
  };
  const file = {
    name: `host-trace${ext}`, size: buffer.length,
    arrayBuffer: async () => bytes(),
    slice: (start, end) => ({ arrayBuffer: async () => bytes(start, end) }),
  };
  const HA = loadAnalyzer();
  let result;
  try {
    result = await HA.analyzeFile(file, { topN: 50, timeline });
  } catch (error) {
    throw new ToolError("host_parse_failed", `Host trace 解析失败：${error instanceof Error ? error.message : "解析器异常"}`);
  }
  if (!result || result.ok === false || !Array.isArray(result.threads)) {
    throw new ToolError("host_parse_failed", "Host trace 解析失败：未得到有效的线程统计");
  }
  return { ...result, file: hostDisplayName(loaded, section) };
}

export async function buildHostContext(loaded) {
  const result = await buildHostAnalysis(loaded);
  const threads = result.threads;
  const selected = threads[0] || null;
  return {
    ok: true,
    group: loaded.group,
    ready: true,
    file: result.file,
    format: result.format,
    summary: result.summary,
    cpuFilter: "all",
    selected: selected ? pickThread(selected) : null,
    top: threads.slice(0, 8).map(pickTop),
    threadCount: threads.length,
    truncated: false,
    notes: "线程耗时单位为微秒；运行/空闲/受限/抢占/中断/切换/迁移均为本地解析结果。",
  };
}

export function hostLimits() {
  return { maxHostBytes: MAX_HOST_BYTES };
}
