import fsp from "node:fs/promises";
import { createReadStream } from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { createRequire } from "node:module";
import readline from "node:readline";
import { ToolError } from "../errors.js";
import { resolveInsideAuthorized, resolveManifestPath, safeReadGroupFile } from "../groups.js";
import { openZip } from "./zip.js";
import { RUNTIME_ROOT } from "./runtime.js";
import { createProfilingAggregator } from "./profiling-aggregate.js";

const require = createRequire(import.meta.url);
const MAX_KERNEL_CSV_BYTES = 768 * 1024 * 1024;
const MAX_API_CSV_BYTES = 128 * 1024 * 1024;
const MAX_ZIP_BYTES = 1024 * 1024 * 1024;
const LINE = "ASCEND_PROFILER_OUTPUT";
const LAYOUT_CACHE_LIMIT = 8;
const FULL_SEG_CACHE_LIMIT = 8;
const DEFAULT_PAGE_LIMIT = 5000;
const MAX_PAGE_LIMIT = 10000;
const DEFAULT_PAGE_THRESHOLD_BYTES = 8 * 1024 * 1024;

let apis = null;

export function loadProfilingApis() {
  if (apis) return apis;
  const wa = path.join(RUNTIME_ROOT, "workload-analysis", "js");
  const csv = require(path.join(wa, "csv.js"));
  const models = require(path.join(wa, "models.js"));
  const stats = require(path.join(wa, "stats.js"));
  const seg = require(path.join(wa, "seg.js"));
  const dataset = require(path.join(wa, "dataset.js"));
  const parseWorker = require(path.join(wa, "parse.worker.js"));
  const scanner = require(path.join(wa, "scanner.js"));
  const profiling = require(path.join(RUNTIME_ROOT, "query", "profiling.js"));
  const hostApi = require(path.join(RUNTIME_ROOT, "query", "host_api.js"));
  apis = { csv, models, stats, seg, dataset, parseWorker, scanner, profiling, hostApi };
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
      const parsed = await parseSlimFromStream(loaded, target);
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
    sourceVersion: crypto.createHash("sha256").update(stamp).digest("hex").slice(0, 16),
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

function tokenShapeDim(value) {
  if (value === null || value === undefined || value === "") return null;
  let best = null;
  for (const part of String(value).split(/[;|]/)) {
    const match = part.match(/(\d+)/);
    if (!match) continue;
    const dimension = Number(match[1]);
    if (Number.isFinite(dimension) && dimension > 0 && (best === null || dimension > best)) best = dimension;
  }
  return best;
}

async function parseSlimFromStream(loaded, target) {
  const P = loadProfilingApis();
  const sem = P.models.SEMANTICS;
  let sourceHeader = null;
  let sourceMap = null;
  let columns = null;
  let header = null;
  let map = null;
  const rows = [];
  for await (const line of targetLinesForTarget(loaded, target)) {
    if (!line) continue;
    const parsedLine = P.csv.parseCsvText(line);
    if (!parsedLine.length) continue;
    const row = parsedLine[0];
    if (!sourceHeader) {
      sourceHeader = row;
      sourceMap = P.csv.buildHeaderMap(sourceHeader, P.stats.headerWanted(sem));
      columns = ["name", "start", "dur", "shapes"]
        .filter((key) => sourceMap.has(key))
        .map((key) => ({ key, index: sourceMap.index[key], header: sourceHeader[sourceMap.index[key]] }));
      header = columns.map((column) => column.header);
      map = P.csv.buildHeaderMap(header, P.stats.headerWanted(sem));
      rows.push(header);
      continue;
    }
    rows.push(columns.map((column) => {
      if (column.key !== "shapes") return row[column.index];
      const dimension = tokenShapeDim(row[column.index]);
      return dimension === null ? "" : String(dimension);
    }));
  }
  if (!header) return { err: `${target.key} 文件为空` };
  try {
    const seg = P.seg.parse(rows, map, sem, {});
    return { seg: P.parseWorker.slimSeg(seg) };
  } catch (error) {
    return { err: error?.message ? String(error.message) : `${target.key} 解析异常` };
  }
}

function storeRecord(loaded, layout) {
  const P = loadProfilingApis();
  const createdAt = Number(loaded.manifest?.clientState?.createdAt);
  const fallbackCreatedAt = Math.floor(Number(loaded.manifestStamp) || 0);
  return {
    ...layout.rec,
    id: loaded.group,
    name: layout.label,
    createdAt: createdAt > 0 ? createdAt : fallbackCreatedAt,
    _ver: P.dataset.ENGINE_VER,
  };
}

export async function getProfilingSegment(loaded, key, full = false) {
  const payload = await getProfilingSegmentPayload(loaded, key, { full });
  return payload.segment;
}

function pageThresholdBytes() {
  const raw = Number(process.env.PAE_PROFILING_PAGE_THRESHOLD_BYTES);
  return Number.isFinite(raw) && raw > 0 ? Math.floor(raw) : DEFAULT_PAGE_THRESHOLD_BYTES;
}

async function targetBytes(loaded, layout, key) {
  const target = layout.targetMap.get(String(key || ""));
  if (!target) throw new ToolError("invalid_argument", "没有这张卡");
  const source = target.fs ? target.kernelPath : target.zipPath;
  if (!source) throw new ToolError("missing_data", "该卡缺少 Profiling 源文件");
  const real = await resolveInsideAuthorized(loaded, source);
  return (await fsp.stat(real)).size;
}

export async function getProfilingSegmentPayload(loaded, key, { full = false } = {}) {
  const layout = await getProfilingLayout(loaded);
  const cardKey = String(key || "");
  if (!layout.targetMap.has(cardKey)) {
    throw new ToolError("invalid_argument", "没有这张卡");
  }
  const segment = layout.slimSegs.get(cardKey);
  if (!segment) throw new ToolError("missing_data", "该卡没有可用的 Profiling 结构");
  if (!full) {
    return { mode: "slim", segment, source_version: layout.sourceVersion };
  }
  const sourceBytes = await targetBytes(loaded, layout, cardKey);
  if (sourceBytes > pageThresholdBytes()) {
    return {
      mode: "paged",
      segment,
      source_bytes: sourceBytes,
      source_version: layout.sourceVersion,
    };
  }
  return {
    mode: "full",
    segment: await fullSegFor(loaded, layout, cardKey),
    source_bytes: sourceBytes,
    source_version: layout.sourceVersion,
  };
}

async function* targetLinesForTarget(loaded, target) {
  if (target.fs) {
    const real = await resolveInsideAuthorized(loaded, target.kernelPath);
    const input = createReadStream(real, { encoding: "utf8", highWaterMark: 64 * 1024 });
    const lines = readline.createInterface({ input, crlfDelay: Infinity });
    try {
      for await (const line of lines) yield line;
    } finally {
      lines.close();
      input.destroy();
    }
    return;
  }
  const buffer = await readTargetFile(loaded, target, "kernel", MAX_KERNEL_CSV_BYTES);
  for (const line of buffer.toString("utf8").split(/\r\n|\n|\r/)) yield line;
}

async function* targetLines(loaded, layout, key) {
  const target = layout.targetMap.get(key);
  if (!target) throw new ToolError("invalid_argument", "没有这张卡");
  yield* targetLinesForTarget(loaded, target);
}

function pageLimit(value) {
  const configured = Number(process.env.PAE_PROFILING_PAGE_LIMIT);
  const cap = Number.isFinite(configured) && configured > 0
    ? Math.min(Math.floor(configured), MAX_PAGE_LIMIT)
    : MAX_PAGE_LIMIT;
  const number = Number(value);
  if (!Number.isFinite(number) || number < 1) return Math.min(DEFAULT_PAGE_LIMIT, cap);
  return Math.min(Math.floor(number), cap);
}

function optionalTime(value) {
  if (value === undefined || value === null || value === "") return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

export async function getProfilingSegmentPage(loaded, key, request = {}) {
  const layout = await getProfilingLayout(loaded);
  const cardKey = String(key || "");
  const slim = layout.slimSegs.get(cardKey);
  if (!layout.targetMap.has(cardKey) || !slim) {
    throw new ToolError("invalid_argument", "没有这张卡");
  }
  const P = loadProfilingApis();
  const limit = pageLimit(request.limit);
  const skip = Math.max(0, Math.floor(Number(request.row_start) || 0));
  const t0 = optionalTime(request.t0);
  const t1 = optionalTime(request.t1);
  const rows = [];
  let header = null;
  let map = null;
  let matched = 0;
  let startIndex = null;
  let hasMore = false;

  for await (const line of targetLines(loaded, layout, cardKey)) {
    if (!line) continue;
    const parsed = P.csv.parseCsvText(line);
    if (!parsed.length) continue;
    const row = parsed[0];
    if (!header) {
      header = row;
      map = P.csv.buildHeaderMap(header, P.stats.headerWanted(P.models.SEMANTICS));
      startIndex = map.has("start") ? map.index.start : null;
      continue;
    }
    if (t0 !== null || t1 !== null) {
      const start = startIndex === null ? null : P.csv.num(row[startIndex]);
      if (start === null) continue;
      const relative = start - (Number(slim.minStart) || 0);
      if (t0 !== null && relative < t0) continue;
      if (t1 !== null && relative > t1) continue;
    }
    if (matched++ < skip) continue;
    rows.push(row);
    if (rows.length > limit) {
      rows.pop();
      hasMore = true;
      break;
    }
  }
  return {
    header,
    map,
    rows,
    next_start: skip + rows.length,
    has_more: hasMore,
    source_version: layout.sourceVersion,
  };
}

export async function getProfilingSegmentAggregate(loaded, key, request = {}) {
  const layout = await getProfilingLayout(loaded);
  const cardKey = String(key || "");
  const slim = layout.slimSegs.get(cardKey);
  if (!layout.targetMap.has(cardKey) || !slim) {
    throw new ToolError("invalid_argument", "没有这张卡");
  }
  const P = loadProfilingApis();
  let header = null;
  let map = null;
  let aggregator = null;
  for await (const line of targetLines(loaded, layout, cardKey)) {
    if (!line) continue;
    const parsed = P.csv.parseCsvText(line);
    if (!parsed.length) continue;
    const row = parsed[0];
    if (!header) {
      header = row;
      map = P.csv.buildHeaderMap(header, P.stats.headerWanted(P.models.SEMANTICS));
      aggregator = createProfilingAggregator({
        csv: P.csv,
        map,
        minStart: slim.minStart,
        sem: P.models.SEMANTICS,
        t0: optionalTime(request.t0),
        t1: optionalTime(request.t1),
        filter: request.filter,
      });
      continue;
    }
    aggregator.add(row);
  }
  return {
    source_version: layout.sourceVersion,
    ...(aggregator ? aggregator.finish() : createProfilingAggregator({
      csv: P.csv,
      map: P.csv.buildHeaderMap([], {}),
      minStart: 0,
      sem: P.models.SEMANTICS,
    }).finish()),
  };
}

function passModelWindows(seg, pass) {
  const windows = [];
  for (let index = pass.winLo; index <= pass.winHi; index++) {
    const item = seg.windows[index];
    if (item && !item.short && !item.tail && !item.spec) windows.push(item);
  }
  return windows;
}

function syntheticMap(P) {
  return P.csv.buildHeaderMap(
    ["Name", "Start Time(us)", "Duration(us)"],
    P.stats.headerWanted(P.models.SEMANTICS),
  );
}

function windowIndexAt(windows, relativeStart) {
  let low = 0;
  let high = windows.length - 1;
  let hit = -1;
  while (low <= high) {
    const middle = (low + high) >> 1;
    if (windows[middle].s <= relativeStart) {
      hit = middle;
      low = middle + 1;
    } else {
      high = middle - 1;
    }
  }
  return hit >= 0 && relativeStart < windows[hit].e ? hit : -1;
}

function gapPoint(windows, from, to) {
  let cursor = from;
  for (const item of windows) {
    if (item.e <= from) continue;
    if (item.s >= to) break;
    if (item.s > cursor) return cursor + Math.min(1, (item.s - cursor) / 2);
    cursor = Math.max(cursor, item.e);
    if (cursor >= to) return null;
  }
  return cursor < to ? cursor + Math.min(1, (to - cursor) / 2) : null;
}

async function syntheticSegFromStream(loaded, layout, key, rec) {
  const P = loadProfilingApis();
  const slim = layout.slimSegs.get(key);
  if (!slim) return null;
  const busy = new Array((slim.windows || []).length).fill(0);
  const primaryIndex = rec.form === "whole" ? (rec.primaryIdx || 0) : -1;
  const primaryPass = primaryIndex >= 0 ? slim.passes[primaryIndex] : null;
  const primaryWindows = primaryPass ? passModelWindows(slim, primaryPass) : [];
  const firstE = primaryWindows.length ? primaryWindows[primaryWindows.length - 1].e : null;
  const modelStart = Number(rec.summary?.modelStartUs);
  const modelEnd = Number(rec.summary?.modelEndUs);
  let pre = 0;
  let mainTotal = 0;
  let post = 0;
  let headerMap = null;
  let startIndex = null;
  let durationIndex = null;
  for await (const line of targetLines(loaded, layout, key)) {
    if (!line) continue;
    const parsed = P.csv.parseCsvText(line);
    if (!parsed.length) continue;
    const row = parsed[0];
    if (!headerMap) {
      headerMap = P.csv.buildHeaderMap(row, P.stats.headerWanted(P.models.SEMANTICS));
      startIndex = headerMap.has("start") ? headerMap.index.start : null;
      durationIndex = headerMap.has("dur") ? headerMap.index.dur : null;
      continue;
    }
    const absolute = startIndex === null ? null : P.csv.num(row[startIndex]);
    const duration = durationIndex === null ? null : P.csv.num(row[durationIndex]);
    if (absolute === null || duration === null || duration <= 0) continue;
    const relative = absolute - (Number(slim.minStart) || 0);
    const hit = windowIndexAt(slim.windows || [], relative);
    if (hit >= 0) busy[hit] += duration;
    if (rec.form === "whole" && Number.isFinite(modelStart) && Number.isFinite(modelEnd) && firstE !== null) {
      if (relative < modelStart) pre += duration;
      else if (relative < firstE) mainTotal += duration;
      else if (relative < modelEnd) post += duration;
    }
  }
  const rows = [["Name", "Start Time(us)", "Duration(us)"]];
  const base = Number(slim.minStart) || 0;
  for (let index = 0; index < busy.length; index++) {
    if (busy[index] > 0) {
      rows.push(["__window_total__", String(base + slim.windows[index].s), String(busy[index])]);
    }
  }
  if (rec.form === "whole" && Number.isFinite(modelStart) && Number.isFinite(modelEnd) && firstE !== null) {
    if (pre > 0 && modelStart > 0) {
      rows.push(["__pre_total__", String(base + modelStart / 2), String(pre)]);
    }
    const busyInPrimary = primaryWindows.reduce((sum, item) => sum + (busy[item.k] || 0), 0);
    const gap = Math.max(0, mainTotal - busyInPrimary);
    const gapAt = gap > 0 ? gapPoint(primaryWindows, modelStart, firstE) : null;
    if (gapAt !== null) rows.push(["__gap_total__", String(base + gapAt), String(gap)]);
    if (post > 0 && modelEnd > firstE) {
      rows.push(["__post_total__", String(base + (firstE + modelEnd) / 2), String(post)]);
    }
  }
  if (rows.length === 1) rows.push(["__empty__", String(base), "0"]);
  rows.sort((left, right) => Number(left[1]) - Number(right[1]));
  return { ...slim, rows, map: syntheticMap(P) };
}

export async function getCompactProfilingState(loaded, layout = null) {
  const selected = layout || await getProfilingLayout(loaded);
  const P = loadProfilingApis();
  const state = probeState(selected);
  const segs = new Map(selected.slimSegs);
  const keys = [];
  for (const stage of selected.rec.stages || []) {
    if (stage.repKey && !keys.includes(stage.repKey)) keys.push(stage.repKey);
  }
  if (!keys.length && selected.defaultKey) keys.push(selected.defaultKey);
  for (const key of keys) {
    const synthetic = await syntheticSegFromStream(loaded, selected, key, selected.rec);
    if (synthetic) segs.set(key, synthetic);
  }
  state.segs = segs;
  state.sel = { ...state.sel, kind: "file" };
  delete state.cardKey;
  return state;
}

async function profilingSnapshot(loaded, layout) {
  const P = loadProfilingApis();
  const state = await buildProfilingState(loaded, layout, [layout.defaultKey]);
  const api = P.profiling.withState(state);
  const overview = api.get_overview({});
  const modules = api.get_module_breakdown({});
  const hotOps = api.get_hot_ops({ topN: 20, scope: "current" });
  const hotOpsFile = api.get_hot_ops({ topN: 20, scope: "file" });
  const phaseTimings = typeof api.get_phase_timings === "function"
    ? api.get_phase_timings({})
    : null;
  const chunkModules = {};
  const chunkCount = Math.min(Math.max(Number(overview.chunks) || 0, 0), 6);
  for (let chunkK = 1; chunkK <= chunkCount; chunkK++) {
    chunkModules[chunkK] = api.get_module_breakdown({ chunkK });
  }
  return { overview, modules, hot_ops: hotOps, hot_ops_file: hotOpsFile, phase_timings: phaseTimings, chunk_modules: chunkModules };
}

export async function getProfilingStore(loaded, { includeSnapshot = true } = {}) {
  const layout = await getProfilingLayout(loaded);
  const store = {
    record: storeRecord(loaded, layout),
    segment_keys: Array.from(layout.slimSegs.keys()),
    source_version: layout.sourceVersion,
  };
  if (includeSnapshot) store.snapshot = await profilingSnapshot(loaded, layout);
  return store;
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

async function fullSegFor(loaded, layout, cardKey, { cache = true } = {}) {
  if (cache && layout.fullSegs.has(cardKey)) {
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
  if (cache) {
    layout.fullSegs.set(cardKey, seg);
    evictOldest(layout.fullSegs, FULL_SEG_CACHE_LIMIT);
  }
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
    const large = await targetBytes(loaded, layout, key) > pageThresholdBytes();
    const full = await fullSegFor(loaded, layout, key, { cache: !large });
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
