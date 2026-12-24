import fsp from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";
import { ToolError } from "../errors.js";
import { resolveInsideAuthorized, resolveManifestPath, safeReadGroupFile } from "../groups.js";
import { openZip } from "./zip.js";
import { RUNTIME_ROOT } from "./runtime.js";

const require = createRequire(import.meta.url);
const MAX_KERNEL_CSV_BYTES = 768 * 1024 * 1024;
const MAX_API_CSV_BYTES = 128 * 1024 * 1024;
const MAX_ZIP_BYTES = 1024 * 1024 * 1024;
const LINE = "ASCEND_PROFILER_OUTPUT";
const LAYOUT_CACHE_LIMIT = 8;
const FULL_SEG_CACHE_LIMIT = 8;

let apis = null;

export function loadProfilingApis() {
  if (apis) return apis;
  const wa = path.join(RUNTIME_ROOT, "workload-analysis", "js");
  const csv = require(path.join(wa, "csv.js"));
  const models = require(path.join(wa, "models.js"));
  require(path.join(wa, "stats.js"));
  require(path.join(wa, "seg.js"));
  const dataset = require(path.join(wa, "dataset.js"));
  const parseWorker = require(path.join(wa, "parse.worker.js"));
  const scanner = require(path.join(wa, "scanner.js"));
  const profiling = require(path.join(RUNTIME_ROOT, "query", "profiling.js"));
  const hostApi = require(path.join(RUNTIME_ROOT, "query", "host_api.js"));
  apis = { csv, models, dataset, parseWorker, scanner, profiling, hostApi };
  return apis;
}

function profilingSection(loaded) {
  const section = loaded.manifest.profiling;
  if (!section) throw new ToolError("missing_data", "该数据组未挂载 Profiling（清单缺少 profiling 配置）");
  if (typeof section === "string") return { path: section, name: null };
  if (typeof section === "object" && !Array.isArray(section) && typeof section.path === "string") {
    return { ...section, path: section.path, name: typeof section.name === "string" ? section.name : null };
  }
  throw new ToolError("invalid_manifest", "profiling 配置必须是路径字符串或 {path,name}");
}

export function profilingLabel(loaded) {
  const section = loaded.manifest.profiling;
  if (section && typeof section === "object" && typeof section.name === "string" && section.name.trim()) {
    return section.name.trim().slice(0, 120);
  }
  return "profiling";
}

function safeName(text, fallback) {
  const cleaned = String(text || "").replace(/[\\/]+/g, " ").trim();
  return cleaned ? cleaned.slice(0, 64) : fallback;
}

async function pickKernelAndApi(loaded, dirAbs) {
  const P = loadProfilingApis();
  let names;
  try {
    names = await fsp.readdir(dirAbs);
  } catch {
    return null;
  }
  const kernel = P.scanner.pickKernelName(names);
  if (!kernel) return null;
  const apiName = names.find((name) => /^api_statistic.*\.csv$/i.test(name)) || null;
  return {
    kernelPath: path.join(dirAbs, kernel),
    apiPath: apiName ? path.join(dirAbs, apiName) : null,
  };
}

async function dirHasAscend(loaded, dirAbs) {
  try {
    const real = await resolveInsideAuthorized(loaded, dirAbs);
    const entries = await fsp.readdir(real, { withFileTypes: true });
    return entries.some((entry) => entry.isDirectory() && entry.name === LINE);
  } catch {
    return false;
  }
}

function rankFromName(P, name) {
  return P.scanner.parseRankName(name) || { dp: 0, pp: 0, tp: 0, dcp: 0, ep: 0, rn: 0 };
}

async function collectDirTargets(loaded, sourceReal) {
  const P = loadProfilingApis();
  const entries = await fsp.readdir(sourceReal, { withFileTypes: true });
  const meta = [];
  for (const entry of entries) {
    if (entry.name === LINE && entry.isDirectory()) {
      meta.push({ name: entry.name, isDir: true, ascend: [LINE] });
    } else if (entry.isDirectory()) {
      const has = await dirHasAscend(loaded, path.join(sourceReal, entry.name));
      meta.push({ name: entry.name, isDir: true, ascend: has ? [LINE] : [] });
    } else {
      meta.push({ name: entry.name, isDir: false });
    }
  }
  const cls = P.scanner.classify(meta);
  let plans = [];
  if (cls.form === "run" && cls.ranks && cls.ranks.length) {
    plans = cls.ranks.map((rank) => ({
      name: rank.name,
      rank: rank.rank || rankFromName(P, rank.name),
      root: path.join(sourceReal, rank.name),
      form: "run",
    }));
  } else if (cls.form === "whole") {
    const base = cls.wholeTarget === "." ? sourceReal : path.join(sourceReal, cls.wholeTarget);
    plans = [{ name: sourceReal, rank: null, root: base, form: "whole" }];
  } else {
    const direct = await pickKernelAndApi(loaded, sourceReal);
    if (direct) {
      plans = [{ name: sourceReal, rank: null, root: sourceReal, form: "whole" }];
    }
  }
  if (!plans.length) throw new ToolError("no_profiling_data", "Profiling 目录中没有找到 ASCEND_PROFILER_OUTPUT 或 kernel_detail*.csv");
  const targets = [];
  for (const plan of plans) {
    const candidates = [path.join(plan.root, LINE), plan.root];
    let files = null;
    for (const dirAbs of candidates) {
      files = await pickKernelAndApi(loaded, dirAbs);
      if (files) break;
    }
    if (!files) {
      if (plan.form === "whole") throw new ToolError("no_kernel_csv", "Profiling 目录缺少 kernel_detail*.csv");
      targets.push({ fs: true, dirLabel: plan.name, rank: plan.rank || rankFromName(P, plan.name), kernelPath: null, apiPath: null, missing: "缺少 kernel_detail*.csv" });
      continue;
    }
    targets.push({
      fs: true,
      dirLabel: plan.name,
      rank: plan.rank || rankFromName(P, plan.name),
      kernelPath: files.kernelPath,
      apiPath: files.apiPath,
      form: plan.form,
    });
  }
  return { form: cls.form || (targets.length > 1 ? "run" : "whole"), targets };
}

async function collectZipTargets(loaded, sourceReal, keepArchive) {
  const P = loadProfilingApis();
  const info = await safeReadGroupFile(loaded, sourceReal, MAX_ZIP_BYTES, "Profiling zip");
  const archive = openZip(info.buffer);
  const names = archive.names();
  const groups = new Map();
  for (const name of names) {
    const parts = name.split("/");
    const fileName = parts[parts.length - 1];
    if (!/kernel_detail/i.test(fileName)) continue;
    const dir = parts.slice(0, -1).join("/");
    const ascend = parts.slice(0, -2).join("/");
    const key = /(^|\/)ASCEND_PROFILER_OUTPUT$/.test(dir) ? dir : dir;
    if (!groups.has(key)) {
      groups.set(key, { dir, ascendDir: /(^|\/)ASCEND_PROFILER_OUTPUT$/.test(dir) ? dir : null, names: [], rankDir: parts.length >= 2 ? parts[Math.max(0, parts.length - (/(^|\/)ASCEND_PROFILER_OUTPUT$/.test(dir) ? 3 : 2))] : "" });
    }
    groups.get(key).names.push(fileName);
  }
  if (!groups.size) throw new ToolError("no_kernel_csv", "zip 内没有找到 kernel_detail*.csv");
  const sorted = Array.from(groups.values()).sort((a, b) => a.dir.localeCompare(b.dir));
  const form = sorted.length > 1 ? "run" : "whole";
  return {
    form,
    ...(keepArchive ? { archive } : {}),
    targets: sorted.map((group) => {
      const kernel = P.scanner.pickKernelName(group.names) || group.names[0];
      const kernelEntry = group.dir ? `${group.dir}/${kernel}` : kernel;
      const dirParts = group.dir.split("/");
      const container = /(^|\/)ASCEND_PROFILER_OUTPUT$/.test(group.dir)
        ? (dirParts.length >= 2 ? dirParts[dirParts.length - 2] : "profiling")
        : (dirParts.length >= 1 ? dirParts[dirParts.length - 1] : "profiling");
      const apiEntry = names.find((n) => {
        const p = n.split("/");
        const d = p.slice(0, -1).join("/");
        return d === group.dir && /^api_statistic.*\.csv$/i.test(p[p.length - 1]);
      }) || null;
      return {
        zip: true,
        dirLabel: container,
        rank: rankFromName(P, container),
        form,
        kernelEntry,
        apiEntry,
      };
    }),
  };
}

async function collectCsvTarget(loaded, sourceReal, name) {
  const P = loadProfilingApis();
  if (!/kernel_detail/i.test(path.basename(sourceReal))) {
    throw new ToolError("invalid_profiling_source", "单文件 Profiling 仅支持 kernel_detail*.csv（或包含完整目录的 zip）");
  }
  const dirAbs = path.dirname(sourceReal);
  let names = [];
  try { names = await fsp.readdir(dirAbs); } catch { names = []; }
  const apiName = names.find((entry) => /^api_statistic.*\.csv$/i.test(entry)) || null;
  return {
    form: "whole",
    targets: [{
      fs: true,
      dirLabel: "whole",
      rank: { dp: 0, pp: 0, tp: 0, dcp: 0, ep: 0, rn: 0 },
      kernelPath: sourceReal,
      apiPath: apiName ? path.join(dirAbs, apiName) : null,
      form: "whole",
      singleFile: true,
    }],
  };
}

async function computeStamp(loaded, targets) {
  const parts = [];
  for (const target of targets) {
    if (target.fs) {
      for (const file of [target.kernelPath, target.apiPath]) {
        if (!file) continue;
        try {
          const real = await resolveInsideAuthorized(loaded, file);
          const stat = await fsp.stat(real);
          parts.push(`${real}:${stat.size}:${stat.mtimeMs}`);
        } catch { parts.push(`${file}:missing`); }
      }
    } else {
      const zipReal = await resolveInsideAuthorized(loaded, target.zipPath || "");
      const stat = await fsp.stat(zipReal);
      parts.push(`${zipReal}:${stat.size}:${stat.mtimeMs}:${target.kernelEntry}:${target.apiEntry || ""}`);
    }
  }
  return parts.sort().join("|");
}

async function inspectSource(loaded, keepArchive = false) {
  const section = profilingSection(loaded);
  const sourceReal = await resolveManifestPath(loaded, section);
  const stat = await fsp.stat(sourceReal);
  let source;
  if (stat.isDirectory()) {
    source = await collectDirTargets(loaded, sourceReal);
  } else if (stat.isFile() && /\.zip$/i.test(sourceReal)) {
    source = await collectZipTargets(loaded, sourceReal, keepArchive);
    for (const target of source.targets) target.zipPath = sourceReal;
  } else if (stat.isFile() && /\.csv$/i.test(sourceReal)) {
    source = await collectCsvTarget(loaded, sourceReal, section.name);
  } else {
    throw new ToolError("invalid_profiling_source", "Profiling 路径必须是目录、zip 或 kernel_detail*.csv");
  }
  const label = profilingLabel(loaded);
  source.targets.forEach((target, index) => {
    target.key = source.form === "whole" ? "whole" : `card-${index + 1}`;
    target.label = target.dirLabel && target.dirLabel !== sourceReal ? safeName(target.dirLabel, target.key) : target.key;
  });
  const stamp = await computeStamp(loaded, source.targets);
  return { source, sourceReal, stamp, label };
}

async function readTargetFile(loaded, target, kind, maxBytes, archive) {
  if (target.fs) {
    const file = kind === "kernel" ? target.kernelPath : target.apiPath;
    if (!file) return null;
    return (await safeReadGroupFile(loaded, file, maxBytes, kind === "kernel" ? "Profiling kernel CSV" : "Host API CSV")).buffer;
  }
  if (!target.zipPath) throw new ToolError("missing_data", "zip 数据源不可用");
  if (!archive) {
    const { buffer } = await safeReadGroupFile(loaded, target.zipPath, MAX_ZIP_BYTES, "Profiling zip");
    archive = openZip(buffer);
  }
  const entry = kind === "kernel" ? target.kernelEntry : target.apiEntry;
  if (!entry) return null;
  if (archive.entries.get(entry)?.uncompressedSize > maxBytes) {
    throw new ToolError("input_too_large", "Profiling 文件超过大小上限");
  }
  const data = archive.read(entry);
  if (!data) return null;
  if (data.length > maxBytes) throw new ToolError("input_too_large", "Profiling 文件超过大小上限");
  return data;
}

export async function openProfilingCsvs(loaded) {
  const { source, label } = await inspectSource(loaded, true);
  const ranks = async function* () {
    for (const target of source.targets) {
      const rank = { key: target.key, dir: target.label, ...target.rank };
      if (target.missing) {
        yield { rank: { ...rank, err: target.missing }, buffer: null };
        continue;
      }
      try {
        const buffer = await readTargetFile(loaded, target, "kernel", MAX_KERNEL_CSV_BYTES, source.archive);
        yield { rank, buffer };
      } catch (error) {
        if (source.form === "whole") throw error;
        const message = error instanceof ToolError ? error.message : "读取该卡的 Profiling 明细失败";
        yield { rank: { ...rank, err: message }, buffer: null };
      }
    }
  };
  return { form: source.form, label, ranks: ranks() };
}

const layoutCache = new Map();
const inflightLayouts = new Map();

function evictOldest(map, limit) {
  while (map.size > limit) {
    const first = map.keys().next().value;
    map.delete(first);
  }
}

async function buildLayout(loaded, inspected) {
  const P = loadProfilingApis();
  const { source, label, stamp } = inspected;
  const ranks = [];
  const slimSegs = new Map();
  const targetMap = new Map();
  for (const target of source.targets) {
    targetMap.set(target.key, target);
    const meta = { key: target.key, dir: source.form === "whole" ? "whole" : "", ...target.rank };
    if (target.missing) {
      ranks.push({ ...meta, err: target.missing });
      continue;
    }
    try {
      const buffer = await readTargetFile(loaded, target, "kernel", MAX_KERNEL_CSV_BYTES);
      const text = buffer.toString("utf8");
      const parsed = P.parseWorker.parseText(text, target.key);
      if (parsed.err) ranks.push({ ...meta, err: parsed.err });
      else {
        ranks.push({ ...meta, seg: parsed.seg });
        slimSegs.set(target.key, parsed.seg);
      }
    } catch (error) {
      const message = error instanceof ToolError ? error.message : "读取 Profiling 文件失败";
      ranks.push({ ...meta, err: message });
    }
  }
  let assembled;
  if (source.form === "run") {
    assembled = P.dataset.assemble({ form: "run", ranks, models: P.models.MODELS, sem: P.models.SEMANTICS, name: label });
  } else {
    assembled = P.dataset.assemble({ form: "whole", ranks, models: P.models.MODELS, sem: P.models.SEMANTICS });
  }
  assembled.name = label;
  const repKey = ((assembled.stages || []).map((stage) => stage.repKey).find((key) => slimSegs.has(key))) || null;
  const fallback = (assembled.ranks || []).map((rank) => rank.key).find((key) => slimSegs.has(key)) || null;
  const defaultKey = repKey || fallback || targetMap.keys().next().value || null;
  return {
    key: `${loaded.group}:${loaded.manifestStamp}:${stamp}`,
    group: loaded.group,
    source,
    rec: assembled,
    slimSegs,
    targetMap,
    defaultKey,
    label,
    fullSegs: new Map(),
  };
}

export async function getProfilingLayout(loaded) {
  if (!loaded.manifest.profiling) throw new ToolError("missing_data", "该数据组未挂载 Profiling（清单缺少 profiling 配置）");
  const inspected = await inspectSource(loaded);
  const cacheKey = `${loaded.group}:${loaded.manifestStamp}:${inspected.stamp}`;
  const cached = layoutCache.get(cacheKey);
  if (cached) {
    layoutCache.delete(cacheKey);
    layoutCache.set(cacheKey, cached);
    return cached;
  }
  if (inflightLayouts.has(cacheKey)) return inflightLayouts.get(cacheKey);
  const promise = buildLayout(loaded, inspected).then((layout) => {
    layoutCache.set(cacheKey, layout);
    evictOldest(layoutCache, LAYOUT_CACHE_LIMIT);
    return layout;
  }).finally(() => { inflightLayouts.delete(cacheKey); });
  inflightLayouts.set(cacheKey, promise);
  return promise;
}

async function fullSegFor(loaded, layout, cardKey) {
  if (layout.fullSegs.has(cardKey)) {
    const seg = layout.fullSegs.get(cardKey);
    layout.fullSegs.delete(cardKey);
    layout.fullSegs.set(cardKey, seg);
    return seg;
  }
  const target = layout.targetMap.get(cardKey);
  if (!target) throw new ToolError("invalid_argument", "没有这张卡");
  const P = loadProfilingApis();
  const buffer = await readTargetFile(loaded, target, "kernel", MAX_KERNEL_CSV_BYTES);
  const seg = P.parseWorker.parseFull(buffer.toString("utf8"), cardKey);
  if (seg.err) throw new ToolError("parse_failed", "该卡 kernel_details.csv 解析失败");
  layout.fullSegs.set(cardKey, seg);
  evictOldest(layout.fullSegs, FULL_SEG_CACHE_LIMIT);
  return seg;
}

export function probeState(layout) {
  const P = loadProfilingApis();
  return {
    rec: layout.rec,
    segs: new Map(layout.slimSegs),
    sem: P.models.SEMANTICS,
    sel: { rk: layout.defaultKey, kind: "file" },
    label: "整份文件",
    profile: null,
    cardKey: layout.defaultKey,
  };
}

export async function buildProfilingState(loaded, layout, keySpecs = [], options = {}) {
  const P = loadProfilingApis();
  const probe = probeState(layout);
  const keys = new Set();
  if (layout.defaultKey) keys.add(layout.defaultKey);
  for (const spec of keySpecs) {
    if (spec === undefined || spec === null || String(spec).trim() === "") continue;
    const card = P.profiling.resolveCard(probe, spec);
    if (card && !card.error && !card.err) keys.add(card.key);
  }
  const segs = new Map(layout.slimSegs);
  for (const key of keys) {
    if (!layout.slimSegs.has(key)) continue;
    const full = await fullSegFor(loaded, layout, key);
    segs.set(key, full);
  }
  const state = { ...probe, segs };
  if (options.hostApis) {
    state.apis = await loadHostApiRows(loaded, layout, options.hostApis, keys);
  }
  return state;
}

export function allCardKeys(layout) {
  const cards = [];
  for (const rank of layout.rec.ranks || []) {
    if (!layout.slimSegs.has(rank.key)) continue;
    cards.push(rank.key);
  }
  return cards;
}

export async function loadHostApiRows(loaded, layout, wantedKeys, alreadyLoaded) {
  const P = loadProfilingApis();
  const apisMap = new Map();
  const keys = new Set(wantedKeys);
  if (alreadyLoaded) for (const key of alreadyLoaded) keys.add(key);
  for (const key of keys) {
    const target = layout.targetMap.get(key);
    if (!target) continue;
    if (!target.apiPath && !target.apiEntry) {
      apisMap.set(key, { error: "该卡的 Profiling 输出中没有 api_statistic.csv" });
      continue;
    }
    try {
      const buffer = await readTargetFile(loaded, target, "api", MAX_API_CSV_BYTES);
      if (!buffer) { apisMap.set(key, { error: "该卡的 Profiling 输出中没有 api_statistic.csv" }); continue; }
      const parsed = P.hostApi.parseText(buffer.toString("utf8"));
      apisMap.set(key, parsed);
    } catch (error) {
      apisMap.set(key, { error: error instanceof ToolError ? error.message : "读取 api_statistic.csv 失败" });
    }
  }
  return apisMap;
}

export function profilingSummaryForPrefill(layout) {
  const P = loadProfilingApis();
  const rec = layout.rec;
  const parallel = P.scanner.summarizeParallel(rec.ranks || []);
  const parsedRanks = (rec.ranks || []).filter((rank) => layout.slimSegs.has(rank.key));
  const out = {
    model: rec.model ? rec.model.id : null,
    parallel,
    nRanks: parsedRanks.length,
    form: rec.form,
    layers: rec.layers || 0,
  };
  if (!parsedRanks.length) return out;
  if (parallel.tp) out.tp = parallel.tp;
  if (parallel.dp) out.dp = parallel.dp;
  if (parallel.ep) out.ep = parallel.ep;
  if (parsedRanks.length > 1) out.num_npus = parsedRanks.length;
  return out;
}

export const PROFILING_LIMITS = {
  maxKernelCsvBytes: MAX_KERNEL_CSV_BYTES,
  maxApiCsvBytes: MAX_API_CSV_BYTES,
  maxZipBytes: MAX_ZIP_BYTES,
};
