import { ToolError, safeErrorMessage } from "../errors.js";
import { loadGroup } from "../groups.js";
import {
  buildProfilingState, getProfilingLayout, loadHostApiRows, loadProfilingApis,
  probeState, profilingLabel, getCompactProfilingState, getProfilingSegmentAggregate,
} from "../lib/profiling.js";

const COMM_RE = /hcom_|Hccl|allReduce|allGather|alltoall|reduceScatter|all_reduce|all_gather/i;

function defaultCardKeys(layout, max) {
  const keys = [];
  for (const rank of layout.rec.ranks || []) {
    if (layout.slimSegs.has(rank.key) && keys.length < max) keys.push(rank.key);
  }
  return keys;
}

function resolveSpecs(layout, args, max) {
  const specs = [];
  if (Array.isArray(args.cards) && args.cards.length) specs.push(...args.cards.slice(0, max));
  else {
    if (args.a) specs.push(args.a);
    if (args.b) specs.push(args.b);
    if (args.card && !specs.length) specs.push(args.card);
  }
  if (!specs.length) specs.push(...defaultCardKeys(layout, max));
  const seen = new Set();
  const out = [];
  for (const item of specs) {
    const text = String(item);
    if (seen.has(text)) continue;
    seen.add(text);
    out.push(item);
    if (out.length >= max) break;
  }
  return out;
}

function resolveCardKeys(layout, specs) {
  const P = loadProfilingApis();
  const probe = probeState(layout);
  const keys = [];
  for (const spec of specs) {
    const card = P.profiling.resolveCard(probe, spec);
    if (card && !card.error && !card.err && !keys.includes(card.key)) keys.push(card.key);
  }
  return keys;
}

function sanitizeResult(value) {
  if (typeof value === "string") return value ? safeErrorMessage(value) : value;
  if (Array.isArray(value)) return value.map(sanitizeResult);
  if (value && typeof value === "object") {
    const out = {};
    for (const [key, item] of Object.entries(value)) out[key] = sanitizeResult(item);
    return out;
  }
  return value;
}

function failFromApi(out) {
  const message = out && out.error ? String(out.error) : "Profiling 查询失败";
  const details = {};
  if (out && out.candidates) details.candidates = out.candidates;
  if (out && out.cards) details.cards = out.cards;
  if (out && out.card) details.card = out.card;
  const code = /没有这张卡|卡名不唯一|多张卡|无效|只能是|请提供|参数/.test(message) ? "invalid_argument" : "tool_error";
  throw new ToolError(code, message, Object.keys(details).length ? details : undefined);
}

function decorate(loaded, layout, out) {
  if (!out || typeof out !== "object") {
    throw new ToolError("tool_error", "Profiling 查询没有返回有效结果");
  }
  if (out.error) failFromApi(out);
  return sanitizeResult({ ok: true, group: loaded.group, dataset: profilingLabel(loaded), ...out });
}

function hasExplicitCard(args, multi) {
  if (args.card !== undefined && args.card !== null && String(args.card).trim() !== "") return true;
  if (!multi) return false;
  if (Array.isArray(args.cards) && args.cards.length) return true;
  return Boolean(args.a) || Boolean(args.b);
}

function pickWebSelection(args, multi = false) {
  const injected = args.__webSelection;
  if (!injected || !injected.card) return null;
  if (hasExplicitCard(args, multi)) return null;
  return injected;
}

function resolveWebCardKey(layout, webCard) {
  const P = loadProfilingApis();
  const probe = probeState(layout);
  const ranks = layout.rec.ranks || [];
  const rank = webCard && webCard.rank && typeof webCard.rank === "object" ? webCard.rank : null;
  const axes = ["dp", "pp", "tp", "dcp", "ep", "rn"]
    .filter((axis) => rank && rank[axis] !== undefined && rank[axis] !== null && Number.isFinite(Number(rank[axis])));
  if (axes.length) {
    const matches = ranks.filter((item) => axes.every((axis) => Number(item[axis] || 0) === Number(rank[axis])));
    if (matches.length === 1) return matches[0].key;
    if (matches.length > 1) {
      const spec = webCard.label || webCard.key;
      if (spec) {
        const card = P.profiling.resolveCard(probe, spec);
        if (card && !card.error && !card.err) {
          const hit = matches.find((item) => item.key === card.key);
          if (hit) return hit.key;
        }
      }
      throw new ToolError("web_card_ambiguous", "网页当前卡无法唯一映射到本机 Profiling 卡，请显式传 card 或重新选择网页卡");
    }
    throw new ToolError("web_card_missing", "网页当前卡在本机 Profiling 数据中不存在，可能数据组不一致；请重新绑定或显式传 card");
  }
  const spec = webCard && (webCard.label || webCard.key);
  if (spec) {
    const card = P.profiling.resolveCard(probe, spec);
    if (card && !card.error && !card.err) return card.key;
  }
  if (webCard && Number.isInteger(webCard.index) && ranks[webCard.index] && layout.slimSegs.has(ranks[webCard.index].key)) {
    return ranks[webCard.index].key;
  }
  throw new ToolError("web_card_missing", "网页当前卡在本机 Profiling 数据中不存在，可能数据组不一致；请重新绑定或显式传 card");
}

function nonSamplingPassIndexes(seg) {
  const indexes = [];
  for (let i = 0; i < (seg.passes || []).length; i++) {
    if (seg.passes[i] && !seg.passes[i].sampling) indexes.push(i);
  }
  return indexes;
}

function applyWebSelection(state, key, web) {
  const selection = web.selection && typeof web.selection === "object" ? web.selection : { kind: "file" };
  let kind = typeof selection.kind === "string" ? selection.kind : "file";
  const seg = state.segs && typeof state.segs.get === "function" ? state.segs.get(key) : null;
  const sel = { rk: key, kind };
  for (const field of ["passIdx", "w0", "w1", "layerJ", "t0", "t1", "spec", "specStep", "phase", "st", "chunkK"]) {
    if (selection[field] !== undefined && selection[field] !== null) sel[field] = selection[field];
  }
  if (kind === "chunk") {
    kind = "pass";
    sel.kind = "pass";
    if (sel.passIdx === undefined && sel.chunkK !== undefined) {
      sel.passIdx = nonSamplingPassIndexes(seg)[Number(sel.chunkK) - 1];
    }
  }
  if (!["file", "pass", "layer", "pre", "post"].includes(kind)) {
    throw new ToolError("web_selection_unsupported", `网页当前选择类型「${kind}」暂不支持用于本机分析，请显式传参或在网页选择 chunk/卡`);
  }
  if (kind === "pass") {
    if (!seg || !Array.isArray(seg.passes) || sel.passIdx === undefined || !seg.passes[Number(sel.passIdx)]) {
      throw new ToolError("web_selection_missing", "网页当前 chunk 在本机 Profiling 数据中不存在，可能数据组不一致；请重新选择或显式传参");
    }
    sel.passIdx = Number(sel.passIdx);
    if (sel.chunkK === undefined) {
      const pos = nonSamplingPassIndexes(seg).indexOf(sel.passIdx);
      if (pos >= 0) sel.chunkK = pos + 1;
    }
  }
  if (kind === "layer") {
    if (!seg || !Array.isArray(seg.windows) || sel.w0 === undefined || !seg.windows[Number(sel.w0)]) {
      throw new ToolError("web_selection_missing", "网页当前层选择在本机 Profiling 数据中不存在，可能数据组不一致；请重新选择或显式传参");
    }
    sel.w0 = Number(sel.w0);
    if (sel.w1 !== undefined) {
      if (!seg.windows[Number(sel.w1)]) {
        throw new ToolError("web_selection_missing", "网页当前层范围在本机 Profiling 数据中不存在，可能数据组不一致；请重新选择或显式传参");
      }
      sel.w1 = Number(sel.w1);
    }
  }
  state.sel = sel;
  state.cardKey = key;
  state.label = web.selection_label
    || (kind === "file" ? "整份文件" : "网页当前选择");
  return state;
}

async function prepare(args) {
  const loaded = await loadGroup(args.group);
  const layout = await getProfilingLayout(loaded);
  return { loaded, layout };
}

function formatUs(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return null;
  const amount = Number(value);
  if (amount >= 1e6) return `${(amount / 1e6).toFixed(2)}s`;
  if (amount >= 1e3) return `${(amount / 1e3).toFixed(1)}ms`;
  return `${Math.round(amount)}us`;
}

function packStreamingOps(aggregate, topN) {
  const limit = Math.min(Math.max(Number(topN) || 20, 1), 50);
  return {
    nGroups: (aggregate.groups || []).length,
    nRows: aggregate.nRows,
    totalDur: formatUs(aggregate.totals?.durTotal),
    ops: (aggregate.groups || []).slice(0, limit).map((group) => ({
      name: group.name,
      shapes: group.shapes || "",
      count: group.count,
      durTotal: formatUs(group.durTotal),
      durUs: group.durTotal,
      avg: formatUs(group.avg?.v),
    })),
  };
}

function selectedAggregateRange(state, scope) {
  if (["file", "whole", "all"].includes(String(scope || ""))) return {};
  const selection = state.sel || { kind: "file" };
  const seg = state.segs.get(selection.rk);
  if (selection.kind === "pass" && selection.passIdx != null) {
    const pass = seg?.passes?.[selection.passIdx];
    return pass ? { t0: pass.s, t1: pass.e } : {};
  }
  if (selection.kind === "layer" && selection.w0 != null) {
    const first = seg?.windows?.[selection.w0];
    const last = selection.w1 != null ? seg?.windows?.[selection.w1] : first;
    return first ? { t0: first.s, t1: (last || first).e } : {};
  }
  if (selection.kind === "span" && selection.t0 != null && selection.t1 != null) {
    return { t0: selection.t0, t1: selection.t1 };
  }
  return {};
}

async function streamingOperation(name, args) {
  const { loaded, layout } = await prepare(args);
  const P = loadProfilingApis();
  const web = pickWebSelection(args, name === "compare_cards");
  const webKey = web ? resolveWebCardKey(layout, web.card) : null;
  let key = webKey;
  let cardLabel = null;
  if (!key && args.card) {
    const card = P.profiling.resolveCard(probeState(layout), args.card);
    if (!card || card.error || card.err) failFromApi(card || { error: "没有这张卡" });
    key = card.key;
    cardLabel = card.label || card.key;
  }
  key = key || layout.defaultKey;
  if (!key) throw new ToolError("missing_data", "当前数据集没有可分析的卡");
  const state = probeState(layout);
  state.sel = { rk: key, kind: "file" };
  if (web) applyWebSelection(state, key, web);
  const aggregate = await getProfilingSegmentAggregate(loaded, key, {
    ...selectedAggregateRange(state, args.scope),
    filter: name === "search_ops" ? String(args.q || args.name || "") : "",
  });
  const out = packStreamingOps(aggregate, args.topN);
  out.cardKey = key;
  out.scope = ["file", "whole", "all"].includes(String(args.scope || ""))
    ? "整份文件"
    : (web
      ? web.selection_label || state.label || "网页当前范围"
      : (cardLabel || state.label || "当前范围"));
  if (name === "search_ops") out.q = String(args.q || args.name || "");
  return { loaded, layout, aggregate, out };
}

async function singleCard(name, args, hostMode = false) {
  const { loaded, layout } = await prepare(args);
  const web = pickWebSelection(args);
  const webKey = web ? resolveWebCardKey(layout, web.card) : null;
  const specs = web ? [webKey] : (args.card ? [args.card] : []);
  const keys = web ? [webKey] : (args.card ? resolveCardKeys(layout, [args.card]) : []);
  if (args.card && !keys.length) {
    const P = loadProfilingApis();
    const card = P.profiling.resolveCard(probeState(layout), args.card);
    failFromApi(card || { error: "没有这张卡" });
  }
  const state = await buildProfilingState(loaded, layout, specs, hostMode ? { hostApis: keys.length ? keys : [layout.defaultKey] } : {});
  if (web) applyWebSelection(state, webKey, web);
  const P = loadProfilingApis();
  const api = hostMode ? P.hostApi.withState(state) : P.profiling.withState(state);
  const callArgs = { ...args };
  delete callArgs.__webSelection;
  const out = api[name](callArgs);
  return decorate(loaded, layout, out);
}

export async function handlerGetOverview(args) {
  const { loaded, layout } = await prepare(args);
  const web = pickWebSelection(args);
  const webKey = web ? resolveWebCardKey(layout, web.card) : null;
  const state = await buildProfilingState(loaded, layout, webKey ? [webKey] : []);
  if (web) applyWebSelection(state, webKey, web);
  const P = loadProfilingApis();
  const out = P.profiling.withState(state).get_overview({});
  return decorate(loaded, layout, out);
}

export async function handlerListCards(args) {
  const { loaded, layout } = await prepare(args);
  const P = loadProfilingApis();
  const probe = probeState(layout);
  const web = pickWebSelection(args);
  if (web) {
    const key = resolveWebCardKey(layout, web.card);
    probe.sel = { rk: key, kind: "file" };
    probe.cardKey = key;
  }
  const out = P.profiling.withState(probe).list_cards({});
  if (out.error) failFromApi(out);
  for (const card of out.cards || []) {
    card.loaded = Boolean(layout.slimSegs.has(card.key)) && !card.err;
    delete card.dir;
  }
  return decorate(loaded, layout, out);
}

async function multiCard(name, args, { max, hostMode = false, payload }) {
  const { loaded, layout } = await prepare(args);
  const web = pickWebSelection(args, true);
  const webKey = web ? resolveWebCardKey(layout, web.card) : null;
  const specs = web ? [webKey] : resolveSpecs(layout, args, max);
  const keys = resolveCardKeys(layout, specs);
  const options = hostMode ? { hostApis: keys } : {};
  const state = await buildProfilingState(loaded, layout, keys, options);
  if (web) applyWebSelection(state, webKey, web);
  const P = loadProfilingApis();
  const api = hostMode ? P.hostApi.withState(state) : P.profiling.withState(state);
  const callArgs = { ...args };
  delete callArgs.__webSelection;
  const out = api[name](payload(callArgs, specs));
  return decorate(loaded, layout, out);
}

export async function handlerGetModuleBreakdown(args) {
  const { loaded, layout } = await prepare(args);
  const web = pickWebSelection(args);
  const webKey = web ? resolveWebCardKey(layout, web.card) : null;
  const state = await getCompactProfilingState(loaded, layout);
  const P = loadProfilingApis();
  const callArgs = { ...args };
  delete callArgs.__webSelection;
  if (web) {
    applyWebSelection(state, webKey, web);
    if (callArgs.chunkK === undefined && state.sel.kind === "pass" && state.sel.chunkK !== undefined) {
      callArgs.chunkK = state.sel.chunkK;
    }
  }
  return decorate(loaded, layout, P.profiling.withState(state).get_module_breakdown(callArgs));
}

export async function handlerGetHotOps(args) {
  const { loaded, layout, out } = await streamingOperation("get_hot_ops", {
    ...args,
    topN: args.topN || 20,
  });
  return decorate(loaded, layout, out);
}

export async function handlerSearchOps(args) {
  if (!String(args.q || args.name || "").trim()) {
    throw new ToolError("invalid_argument", "请提供 q（算子名或 shape 子串）");
  }
  const { loaded, layout, out } = await streamingOperation("search_ops", {
    ...args,
    topN: args.topN || 20,
  });
  return decorate(loaded, layout, out);
}

export async function handlerCompareChunks(args) {
  const { loaded, layout } = await prepare(args);
  const web = pickWebSelection(args);
  const webKey = web ? resolveWebCardKey(layout, web.card) : null;
  const state = await getCompactProfilingState(loaded, layout);
  if (web) applyWebSelection(state, webKey, web);
  const P = loadProfilingApis();
  const out = P.profiling.withState(state).compare_chunks({
    a: args.a || 1,
    b: args.b || 2,
    card: web ? undefined : args.card,
  });
  return decorate(loaded, layout, out);
}

export async function handlerGetComm(args) {
  const { loaded, layout, aggregate } = await streamingOperation("get_comm", {
    ...args,
    scope: "file",
    topN: args.topN || 20,
  });
  const groups = aggregate.groups.filter((group) => COMM_RE.test(group.name || ""));
  const duration = groups.reduce((sum, group) => sum + group.durTotal, 0);
  const rows = groups.reduce((sum, group) => sum + group.count, 0);
  const out = packStreamingOps({
    groups,
    nRows: rows,
    totals: { durTotal: duration },
  }, args.topN || 20);
  out.scope = "通信";
  return decorate(loaded, layout, out);
}

export async function handlerCompareCards(args) {
  const { loaded, layout } = await prepare(args);
  const P = loadProfilingApis();
  const probe = probeState(layout);
  let specs = [];
  if (args.a) specs.push(args.a);
  if (args.b) specs.push(args.b);
  if (Array.isArray(args.cards) && args.cards.length) specs = args.cards.slice(0, 8);
  if (!specs.length) specs = layout.rec.ranks.slice(0, 8).map((rank) => rank.key);
  const cards = [];
  for (const spec of specs) {
    const resolved = P.profiling.resolveCard(probe, spec);
    if (!resolved || resolved.error || resolved.err) {
      cards.push({
        card: String(spec),
        error: resolved?.error || resolved?.err || "无法解析卡",
        candidates: resolved?.candidates,
      });
      continue;
    }
    const aggregate = await getProfilingSegmentAggregate(loaded, resolved.key, {});
    const comm = aggregate.groups.filter((group) => COMM_RE.test(group.name || ""));
    const commDuration = comm.reduce((sum, group) => sum + group.durTotal, 0);
    const commRows = comm.reduce((sum, group) => sum + group.count, 0);
    const hot = packStreamingOps(aggregate, args.topN || 5);
    cards.push({
      card: resolved.label,
      cardKey: resolved.key,
      pp: resolved.pp,
      tp: resolved.tp,
      ep: resolved.ep,
      representative: !!resolved.representative,
      totalDur: hot.totalDur,
      totalUs: aggregate.totals?.durTotal || 0,
      nRows: hot.nRows,
      commDur: formatUs(commDuration),
      commUs: commDuration,
      commCount: commRows,
      top: hot.ops.slice(0, 5),
    });
  }
  return decorate(loaded, layout, { n: cards.length, cards });
}

export async function handlerCompareCardChunks(args) {
  return multiCard("compare_card_chunks", args, {
    max: 32,
    payload: (a, specs) => {
      const out = { cards: specs };
      if (a.phase) out.phase = a.phase;
      return out;
    },
  });
}

export async function handlerGetOpInstances(args) {
  return multiCard("get_op_instances", args, {
    max: 8,
    payload: (a, specs) => ({
      q: a.q, cards: specs, t0: a.t0, t1: a.t1, limit: a.limit,
    }),
  });
}

export async function handlerAlignOp(args) {
  return multiCard("align_op", args, {
    max: 8,
    payload: (a, specs) => ({
      q: a.q, cards: specs, index: a.index, offset: a.offset,
    }),
  });
}

export async function handlerGetHostApis(args) {
  return singleCard("get_host_apis", { ...args, topN: args.topN || 20 }, true);
}

export async function handlerSearchHostApis(args) {
  return singleCard("search_host_apis", { ...args, topN: args.topN || 20 }, true);
}

export async function handlerCompareHostApis(args) {
  return multiCard("compare_host_apis", args, {
    max: 8,
    hostMode: true,
    payload: (a, specs) => ({
      q: a.q, cards: specs, level: a.level, topN: a.topN || 5,
    }),
  });
}
