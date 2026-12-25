import fs from "node:fs";
import path from "node:path";
import { ToolError } from "../errors.js";
import { communityConfig } from "../config.js";
import { RUNTIME_ROOT } from "./runtime.js";

const FEATURES_PATH = path.join(RUNTIME_ROOT, "community-daily", "features.js");
const DEFAULT_STATE_URLS = [
  "https://raw.githubusercontent.com/hucheng-star/vllm-ascend-monitor/main/data/state.json",
  "https://fastly.jsdelivr.net/gh/hucheng-star/vllm-ascend-monitor@main/data/state.json",
  "https://gcore.jsdelivr.net/gh/hucheng-star/vllm-ascend-monitor@main/data/state.json",
];
const DEFAULT_TTL_MS = 10 * 60 * 1000;
const DEFAULT_MIN_REFRESH_MS = 30 * 1000;
const DEFAULT_TIMEOUT_MS = 20 * 1000;
const DEFAULT_MAX_BYTES = 4 * 1024 * 1024;
const CATEGORY_NAME = {
  bugfix: "修复",
  feature: "功能",
  performance: "性能",
  other: "其他",
};
const CATEGORY_ALIAS = {
  bugfix: "bugfix",
  bug: "bugfix",
  "修复": "bugfix",
  feature: "feature",
  "功能": "feature",
  performance: "performance",
  perf: "performance",
  "性能": "performance",
  other: "other",
  "其他": "other",
};

let featureCache = null;

export function loadFeatures() {
  if (featureCache) return featureCache;
  let text;
  try {
    text = fs.readFileSync(FEATURES_PATH, "utf8");
  } catch {
    throw new ToolError("feature_catalog_error", "读取特性目录失败");
  }
  featureCache = parseFeatures(text);
  return featureCache;
}

export function parseFeatures(src) {
  const calls = (src.match(/feature\(\s*"/g) || []).length;
  const re = /feature\(\s*"([^"]+)"\s*,\s*"([^"]*)"\s*,\s*"([^"]*)"\s*,\s*"(?:\\.|[^"\\])*"\s*,\s*.+?\s*,\s*\/((?:\\.|[^/])*)\/([a-z]*)/g;
  const found = [];
  let match;
  while ((match = re.exec(src)) !== null) found.push(match);
  if (calls === 0 || found.length !== calls) {
    throw new ToolError("feature_catalog_error", `特性目录解析不完整（${found.length}/${calls}）`);
  }
  const out = [];
  const seen = new Set();
  for (const [, id, title, english, pattern, flags] of found) {
    if (seen.has(id)) throw new ToolError("feature_catalog_error", `特性目录存在重复 id：${id}`);
    seen.add(id);
    const body = pattern.replace(/\\\//g, "/");
    let compiled;
    try {
      compiled = new RegExp(body, flags.includes("i") ? "i" : "");
    } catch (error) {
      throw new ToolError("feature_catalog_error", `特性 ${id} 的正则无法编译`);
    }
    out.push({
      id,
      title,
      english,
      pattern: compiled,
      public() { return { id, title, english }; },
    });
  }
  return out;
}

function todayOf(state) {
  const today = state && typeof state.today === "object" && state.today ? state.today : {};
  const day = typeof today.day === "string" ? today.day : "";
  if (day.length >= 10) return day.slice(0, 10);
  const stamp = state && typeof state.generatedAt === "string" ? state.generatedAt : "";
  return stamp.length >= 10 ? stamp.slice(0, 10) : "";
}

function dayShift(day, delta) {
  const [y, m, d] = day.split("-").map(Number);
  const date = new Date(Date.UTC(y, m - 1, d + delta));
  return date.toISOString().slice(0, 10);
}

function normName(text) {
  return String(text || "").normalize("NFKC").toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
}

function merged(item) {
  return Boolean(item.mergedAt || item.progressAction === "merged");
}

function labelsOf(item) {
  if (!Array.isArray(item.labels)) return [];
  return item.labels.filter((label) => typeof label === "string" && label.trim());
}

export function prCategory(title, titleZh, labels) {
  const text = `${title} ${titleZh} ${(labels || []).join(" ")}`;
  if (/【文档】|\[doc\]|documentation/i.test(text)) return "other";
  if (/【缺陷】|\[bug|bugfix|\bbug\b/i.test(text)) return "bugfix";
  if (/提问|咨询|\bquestion\b/i.test(text)) return "other";
  if (/性能|perf|optim|吞吐/i.test(text)) return "performance";
  if (/功能|feat|feature|enhancement|\brfc\b/i.test(text)) return "feature";
  return "other";
}

function collectRows(state) {
  const history = state.history && typeof state.history === "object" ? state.history : {};
  const groups = Array.isArray(history.groups) ? history.groups : [];
  const rows = new Map();
  for (const group of groups) {
    if (!group || typeof group !== "object") continue;
    const gid = String(group.id || "");
    const gname = String(group.name || "");
    const family = String(group.family || "");
    const days = Array.isArray(group.days) ? group.days : [];
    for (const bucket of days) {
      if (!bucket || typeof bucket !== "object") continue;
      const day = String(bucket.day || "");
      const items = Array.isArray(bucket.items) ? bucket.items : [];
      for (const item of items) {
        if (!item || typeof item !== "object" || item.kind !== "pr") continue;
        const number = Number(item.number);
        if (!Number.isFinite(number) || !Number.isInteger(number)) continue;
        let row = rows.get(number);
        if (!row) {
          row = {
            number,
            title: String(item.title || ""),
            titleZh: String(item.titleZh || ""),
            url: String(item.url || ""),
            day,
            merged: merged(item),
            labels: labelsOf(item),
            author: String(item.author || ""),
            state: String(item.state || item.progressAction || ""),
            excerpt: String(item.excerpt || ""),
            excerptZh: String(item.excerptZh || ""),
            models: [],
            families: [],
            groups: new Set(),
          };
          rows.set(number, row);
        } else if (day && (!row.day || day > row.day)) {
          row.day = day;
          row.merged = row.merged || merged(item);
        } else {
          row.merged = row.merged || merged(item);
        }
        row.groups.add(gid);
        if (gid !== "platform" && gname && !row.models.includes(gname)) row.models.push(gname);
        if (gid !== "platform" && family && family !== "平台与通用" && !row.families.includes(family)) {
          row.families.push(family);
        }
      }
    }
  }
  return Array.from(rows.values());
}

function matchableGroups(state) {
  const history = state.history && typeof state.history === "object" ? state.history : {};
  const groups = Array.isArray(history.groups) ? history.groups : [];
  return groups.filter((item) => item && typeof item === "object" && String(item.id || "") !== "platform");
}

function groupKeys(group) {
  const keys = [];
  for (const raw of [group.id, group.name]) {
    const key = normName(raw);
    if (key && !keys.includes(key)) keys.push(key);
  }
  return keys;
}

function publicGroup(group) {
  return { id: String(group.id || ""), name: String(group.name || ""), family: String(group.family || "") };
}

function matchModel(groups, query) {
  const q = normName(query);
  if (!q) return { group: null, many: [] };
  const exact = groups.filter((group) => groupKeys(group).includes(q));
  if (exact.length === 1) return { group: exact[0], many: [] };
  if (exact.length > 1) return { group: null, many: exact };
  const longer = [];
  for (const group of groups) {
    const best = Math.max(0, ...groupKeys(group).filter((key) => q.startsWith(key)).map((key) => key.length));
    if (best) longer.push({ score: best, group });
  }
  if (longer.length) {
    const top = Math.max(...longer.map((item) => item.score));
    const chosen = longer.filter((item) => item.score === top).map((item) => item.group);
    if (chosen.length === 1) return { group: chosen[0], many: [] };
    return { group: null, many: chosen };
  }
  const broader = groups.filter((group) => groupKeys(group).some((key) => key.startsWith(q)));
  if (broader.length === 1) return { group: broader[0], many: [] };
  return { group: null, many: broader };
}

function matchFeature(features, query) {
  const q = query.trim().toLowerCase();
  const exact = features.filter((feat) => q === feat.id.toLowerCase() || q === feat.title.toLowerCase()
    || q === feat.english.toLowerCase());
  const chosen = exact.length ? exact : features.filter((feat) => feat.id.toLowerCase().includes(q)
    || feat.title.toLowerCase().includes(q) || feat.english.toLowerCase().includes(q));
  if (chosen.length === 1) return { feature: chosen[0], many: [] };
  return { feature: null, many: chosen };
}

function hitFeatures(row, catalog) {
  const text = `${row.title} ${row.titleZh}`;
  return catalog.filter((feat) => feat.pattern.test(text)).map((feat) => ({ id: feat.id, title: feat.title }));
}

function publicPr(row, catalog) {
  const category = prCategory(row.title, row.titleZh, row.labels);
  return {
    number: row.number,
    title: row.title,
    titleZh: row.titleZh,
    url: row.url,
    day: row.day,
    merged: Boolean(row.merged),
    category,
    categoryName: CATEGORY_NAME[category],
    features: hitFeatures(row, catalog),
    models: row.models.slice(),
    modelIds: Array.from(row.groups || []).filter((id) => id !== "platform"),
    families: row.families.slice(),
    ...(row.author ? { author: row.author } : {}),
    ...(row.state ? { state: row.state } : {}),
    ...(row.excerpt ? { excerpt: row.excerpt } : {}),
    ...(row.excerptZh ? { excerptZh: row.excerptZh } : {}),
  };
}

export function queryPrs(state, options = {}, featuresOverride) {
  const modelQ = String(options.model || "").trim();
  const featureInput = String(options.feature || "").trim();
  const categoryInput = String(options.category || "").trim();
  if (!modelQ && !featureInput && !categoryInput) {
    return { status: 400, body: { error: "model or feature is required" } };
  }
  const daysN = options.days === undefined || options.days === null ? 30 : Number(options.days);
  const limitN = options.limit === undefined || options.limit === null ? 10 : Number(options.limit);
  const days = daysN >= 1 && daysN <= 30 ? daysN : (daysN > 30 ? 30 : 1);
  const limit = limitN >= 1 && limitN <= 20 ? limitN : (limitN > 20 ? 20 : 1);
  const catalog = featuresOverride || loadFeatures();
  let featureQ = featureInput;
  let categoryQ = categoryInput;
  const today = todayOf(state);
  const start = today ? dayShift(today, -(days - 1)) : "";
  let rows = collectRows(state);
  if (start && today) rows = rows.filter((row) => row.day && start <= row.day && row.day <= today);
  if (featureQ && !categoryQ && CATEGORY_ALIAS[featureQ.toLowerCase()]) {
    categoryQ = featureQ;
    featureQ = "";
  }
  const matchedCategory = categoryQ ? (CATEGORY_ALIAS[categoryQ.toLowerCase()] || "") : "";
  let note = "";
  if (categoryQ && !matchedCategory) note = "没有这个分类。模型页上的词条是修复、功能、性能、其他。";
  let candidates = [];
  let ambiguous = false;
  let matchedModel = null;
  let matchedFeature = null;
  if (modelQ) {
    const result = matchModel(matchableGroups(state), modelQ);
    if (result.many.length) {
      ambiguous = true;
      candidates = result.many.map(publicGroup);
    } else if (!result.group) {
      rows = [];
    } else {
      matchedModel = publicGroup(result.group);
      rows = rows.filter((row) => row.groups.has(matchedModel.id));
    }
  }
  if (featureQ && !ambiguous) {
    const result = matchFeature(catalog, featureQ);
    if (!result.feature && result.many.length) {
      ambiguous = true;
      candidates = result.many.map((item) => item.public());
      rows = [];
    } else if (!result.feature) {
      note = "没有这个特性。功能、性能、修复是模型页上的分类，请用 category。";
      if (!matchedModel) rows = [];
    } else {
      matchedFeature = result.feature.public();
      const pattern = result.feature.pattern;
      rows = rows.filter((row) => pattern.test(`${row.title} ${row.titleZh}`));
    }
  }
  let scopedRows = rows.slice();
  if (matchedCategory && !ambiguous) {
    rows = rows.filter((row) => prCategory(row.title, row.titleZh, row.labels) === matchedCategory);
  }
  rows.sort((a, b) => (b.day > a.day ? 1 : b.day < a.day ? -1 : b.number - a.number));
  if (ambiguous) rows = [];
  const body = {
    generatedAt: state.generatedAt,
    window: { start, end: today, days },
    matched: { model: matchedModel, feature: matchedFeature, category: matchedCategory || null },
    ambiguous,
    candidates,
    items: rows.slice(0, limit).map((row) => publicPr(row, catalog)),
  };
  if (matchedCategory === "performance" && !matchedFeature && !ambiguous) {
    const related = scopedRows.filter((row) => prCategory(row.title, row.titleZh, row.labels) !== "performance"
      && hitFeatures(row, catalog).length > 0);
    related.sort((a, b) => (b.day > a.day ? 1 : b.day < a.day ? -1 : b.number - a.number));
    body.relatedFeatures = related.slice(0, limit).map((row) => publicPr(row, catalog));
  }
  if (note) body.note = note;
  return { status: 200, body };
}

function configuredStateUrls() {
  const custom = communityConfig().stateUrl;
  return Array.from(new Set([custom, ...DEFAULT_STATE_URLS].filter(Boolean)));
}

function parseState(text) {
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    throw new ToolError("community_unreachable", "社区日报上游响应不是合法 JSON");
  }
  if (!data || typeof data !== "object" || Array.isArray(data)) {
    throw new ToolError("community_unreachable", "社区日报上游响应格式不正确");
  }
  return data;
}

async function readLimitedText(response, limit) {
  const declared = Number(response.headers.get("content-length"));
  if (Number.isFinite(declared) && declared > limit) {
    if (response.body) {
      await response.body.cancel().catch(() => {});
    }
    throw new ToolError("community_unreachable", "社区日报上游响应超过大小上限");
  }
  if (!response.body) throw new ToolError("community_unreachable", "社区日报上游响应为空");
  const reader = response.body.getReader();
  const chunks = [];
  let total = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > limit) {
        await reader.cancel().catch(() => {});
        throw new ToolError("community_unreachable", "社区日报上游响应超过大小上限");
      }
      chunks.push(Buffer.from(value));
    }
  } catch (error) {
    if (error instanceof ToolError) throw error;
    throw new ToolError("community_unreachable", "读取社区日报上游响应失败或超时");
  } finally {
    reader.releaseLock();
  }
  return Buffer.concat(chunks).toString("utf8");
}

async function fetchState(url, { fetchImpl, timeoutMs, maxBytes }) {
  let response;
  try {
    response = await fetchImpl(url, {
      method: "GET",
      redirect: "follow",
      headers: { "user-agent": "pae-mcp-community-daily", accept: "application/json" },
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch {
    throw new ToolError("community_unreachable", "社区日报上游暂时无法读取");
  }
  if (!response.ok) {
    await response.body?.cancel().catch(() => {});
    throw new ToolError("community_unreachable", `社区日报上游返回 HTTP ${response.status}`);
  }
  return parseState(await readLimitedText(response, maxBytes));
}

export function createCommunityDailyStore(options = {}) {
  const urls = Array.from(options.urls || configuredStateUrls());
  const now = options.now || Date.now;
  const fetchImpl = options.fetchImpl || fetch;
  const ttlMs = options.ttlMs ?? DEFAULT_TTL_MS;
  const minRefreshMs = options.minRefreshMs ?? DEFAULT_MIN_REFRESH_MS;
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const maxBytes = options.maxBytes ?? DEFAULT_MAX_BYTES;
  let cache = null;
  let inFlight = null;

  function metadata(hit, extra = {}) {
    const ageMs = cache ? Math.max(0, now() - cache.at) : 0;
    return {
      source: "community_daily",
      hit,
      stale: false,
      limited: false,
      fetchedAt: cache ? new Date(cache.at).toISOString() : null,
      ageSeconds: Math.floor(ageMs / 1000),
      ...extra,
    };
  }

  async function fetchAndStore() {
    if (inFlight) return inFlight;
    inFlight = (async () => {
      let lastError = null;
      for (const [index, url] of urls.entries()) {
        try {
          const state = await fetchState(url, { fetchImpl, timeoutMs, maxBytes });
          cache = { state, at: now(), mirror: index + 1 };
          return { state, metadata: metadata(false, { mirror: index + 1 }) };
        } catch (error) {
          if (!(error instanceof ToolError) || error.code !== "community_unreachable") throw error;
          lastError = error;
        }
      }
      throw lastError || new ToolError("community_unreachable", "未配置社区日报上游地址");
    })();
    try {
      return await inFlight;
    } finally {
      inFlight = null;
    }
  }

  async function load({ refresh = false } = {}) {
    const age = cache ? now() - cache.at : Number.POSITIVE_INFINITY;
    if (cache && age < (refresh ? minRefreshMs : ttlMs)) {
      return {
        state: cache.state,
        metadata: metadata(true, {
          limited: refresh && age < minRefreshMs,
          mirror: cache.mirror,
        }),
      };
    }
    try {
      return await fetchAndStore();
    } catch (error) {
      if (!cache) throw error;
      return {
        state: cache.state,
        metadata: metadata(true, {
          stale: true,
          mirror: cache.mirror,
          warning: "社区日报上游暂时不可用，已返回最近一次成功读取的数据",
        }),
      };
    }
  }

  return { load };
}

const communityDailyStore = createCommunityDailyStore();

function publicCache(metadata) {
  return {
    hit: metadata.hit,
    stale: metadata.stale,
    limited: metadata.limited,
    fetchedAt: metadata.fetchedAt,
    ageSeconds: metadata.ageSeconds,
  };
}

export async function searchCommunityPrs(options) {
  const { state, metadata } = await communityDailyStore.load();
  const result = queryPrs(state, options);
  if (result.status !== 200) {
    throw new ToolError("invalid_argument", result.body.error || "社区查询参数不合法");
  }
  return {
    ok: true,
    source: metadata.source,
    ...result.body,
    cache: publicCache(metadata),
    ...(metadata.warning ? { warning: metadata.warning } : {}),
  };
}

export async function refreshCommunityDaily() {
  const { state, metadata } = await communityDailyStore.load({ refresh: true });
  const history = state.history && typeof state.history === "object" ? state.history : {};
  const groups = Array.isArray(history.groups) ? history.groups : [];
  return {
    ok: true,
    source: metadata.source,
    generatedAt: state.generatedAt || null,
    day: todayOf(state) || null,
    groups: groups.filter((group) => group && String(group.id || "") !== "platform").length,
    cache: publicCache(metadata),
    ...(metadata.warning ? { warning: metadata.warning } : {}),
  };
}

function flattenToday(state, day) {
  const history = state.history && typeof state.history === "object" ? state.history : {};
  const groups = Array.isArray(history.groups) ? history.groups : [];
  const items = [];
  for (const group of groups) {
    if (!group || typeof group !== "object") continue;
    for (const bucket of Array.isArray(group.days) ? group.days : []) {
      if (!bucket || String(bucket.day || "") !== day) continue;
      for (const item of Array.isArray(bucket.items) ? bucket.items : []) {
        if (!item || typeof item !== "object" || !Number.isInteger(Number(item.number))) continue;
        items.push({
          kind: String(item.kind || "pr"),
          number: Number(item.number),
          title: String(item.title || ""),
          titleZh: String(item.titleZh || ""),
          url: String(item.url || ""),
          author: String(item.author || ""),
          state: String(item.state || item.progressAction || ""),
          merged: merged(item),
          group: String(group.name || group.id || ""),
          family: String(group.family || ""),
        });
      }
    }
  }
  const seen = new Set();
  return items.filter((item) => {
    const key = `${item.kind}:${item.number}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  }).sort((a, b) => b.number - a.number);
}

function communityStats(state, models, prs, issues, todayUpdates) {
  const source = state.stats && typeof state.stats === "object" ? state.stats : {};
  const activity = state.community?.activity || {};
  return {
    models: models.length,
    versions: Number.isFinite(Number(source.versionCount)) ? Number(source.versionCount) : null,
    recentPrs: prs.length,
    recentIssues: issues.length,
    mergedPrs: prs.filter((item) => item.merged).length,
    todayUpdates: todayUpdates.length,
    prMergedWeek: Number.isFinite(Number(activity.prMerged?.week)) ? Number(activity.prMerged.week) : null,
    prMergedMonth: Number.isFinite(Number(activity.prMerged?.month)) ? Number(activity.prMerged.month) : null,
    issuesWeek: Number.isFinite(Number(activity.issuesOpened?.week)) ? Number(activity.issuesOpened.week) : null,
    issuesMonth: Number.isFinite(Number(activity.issuesOpened?.month)) ? Number(activity.issuesOpened.month) : null,
  };
}

function communityPeople(state) {
  const people = state.community?.people || {};
  return {
    activeWeek: Number.isFinite(Number(people.activeWeek)) ? Number(people.activeWeek) : null,
    committers: (Array.isArray(people.committers) ? people.committers : [])
      .filter((item) => item && typeof item.login === "string")
      .slice(0, 8)
      .map((item) => ({ login: item.login, merged: Number(item.merged) || 0 })),
  };
}

export async function getCommunityDailyDashboard(options = {}) {
  const store = options.store || communityDailyStore;
  const { state, metadata } = await store.load({ refresh: options.refresh === true });
  const day = todayOf(state);
  const start = day ? dayShift(day, -29) : "";
  const catalog = loadFeatures();
  const rows = collectRows(state);
  const recentRows = rows
    .filter((row) => !start || !day || (row.day >= start && row.day <= day))
    .sort((a, b) => (b.day > a.day ? 1 : b.day < a.day ? -1 : b.number - a.number));
  const prs = recentRows.slice(0, 300).map((row) => publicPr(row, catalog));
  const todayUpdates = flattenToday(state, day);
  const groups = matchableGroups(state);
  const models = groups.map((group) => ({
    ...publicGroup(group),
    recentPrs: recentRows.filter((row) => row.groups.has(String(group.id || ""))).length,
  })).sort((a, b) => a.name.localeCompare(b.name, "zh-CN"));
  const issues = todayUpdates.filter((item) => item.kind !== "pr");
  return {
    ok: true,
    source: metadata.source,
    generatedAt: state.generatedAt || null,
    day: day || null,
    cache: publicCache(metadata),
    stats: communityStats(state, models, prs, issues, todayUpdates),
    people: communityPeople(state),
    models,
    prs,
    todayUpdates,
    ...(metadata.warning ? { warning: metadata.warning } : {}),
  };
}
