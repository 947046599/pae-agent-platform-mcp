import path from "node:path";
import { createRequire } from "node:module";
import { ToolError } from "../errors.js";
import { RUNTIME_ROOT } from "./runtime.js";
import {
  loadSchedulerParser, loadServiceLogBundle, readPlotText, readStatsText, serviceLogSnapshot,
} from "./service-log.js";
import { getProfilingLayout, buildProfilingState } from "./profiling.js";

const require = createRequire(import.meta.url);
const PAR_KEYS = ["dp", "tp", "pp", "ep"];

let engineCache = null;

function loadEngine() {
  if (!engineCache) {
    engineCache = require(path.join(RUNTIME_ROOT, "vllm-scheduler", "js", "engine.js"));
  }
  return engineCache;
}

function defaultPar() {
  return { dp: 1, tp: 1, pp: 1, ep: 1 };
}

function parFromFound(found, side) {
  if (!found) return defaultPar();
  if (side === "D" && found.d && (found.d.dp != null || found.d.tp != null)) {
    return Object.assign(defaultPar(), found.d);
  }
  if (side !== "D" && found.p && (found.p.dp != null || found.p.tp != null)) {
    return Object.assign(defaultPar(), found.p);
  }
  const nested = side === "D" ? found.dParallel : found.pParallel;
  const out = defaultPar();
  for (const key of PAR_KEYS) {
    if (nested && nested[key] != null) out[key] = nested[key];
    else if (found[key] != null) out[key] = found[key];
  }
  return out;
}

function clampRound(value, min, fallback) {
  const n = Math.round(Number(value));
  return Number.isFinite(n) ? Math.max(min, n) : fallback;
}

function applyLogParams(state, found, role) {
  const f = found || {};
  const params = state.params;
  if (f.mnbt != null) params.mnbt = clampRound(f.mnbt, 16, params.mnbt);
  if (f.mns != null) params.mns = clampRound(f.mns, 1, params.mns);
  if (f.mml != null) params.mml = clampRound(f.mml, 64, params.mml);
  if (f.kvTokens != null) params.kvTokens = clampRound(f.kvTokens, 1024, params.kvTokens);
  if (f.blockSize != null) params.blockSize = clampRound(f.blockSize, 1, params.blockSize);
  if (f.longTh != null) params.longTh = clampRound(f.longTh, 0, params.longTh);
  if (f.chunked != null) params.chunked = Boolean(f.chunked);
  if (f.prefixCaching != null) params.prefixCache = Boolean(f.prefixCaching);
  const pPar = parFromFound(f, "P");
  const dPar = parFromFound(f, "D");
  if (state.pdMode !== "disagg") {
    params.pParallel = pPar;
    params.dParallel = pPar;
  } else if (role === "P") {
    params.pParallel = pPar;
    if (f.dParallel && !state.logFound.D) params.dParallel = dPar;
  } else if (role === "D") {
    params.dParallel = dPar;
    if (f.pParallel && !state.logFound.P) params.pParallel = pPar;
  } else {
    params.pParallel = pPar;
    params.dParallel = dPar;
  }
}

function defaultCalibrationOpts() {
  return { isl: 3500, osl: 0, islCv: 0.2, tpot: undefined, fixedRatio: 0.5 };
}

function anchorOk(cal, st) {
  if (!(cal && st && st.ttft && st.ttft.mean != null && st.tpot && st.tpot.mean != null)) return false;
  const obsTpot = st.tpot.mean * (st.tpot.unit === "s" ? 1 : 0.001);
  const islOk = !(st.isl && st.isl.mean != null) || Math.abs(cal.isl - Math.max(16, Math.round(st.isl.mean))) < 1;
  const oslOk = cal.oslFixed === 0 || !(st.osl && st.osl.mean != null)
    || Math.abs(cal.oslFixed - Math.max(1, Math.round(st.osl.mean))) < 1;
  const tpotOk = Math.round(cal.tpot * 1000) === Math.round(obsTpot * 1000);
  return islOk && oslOk && tpotOk;
}

function suggestParams(cal, pdMode) {
  const sg = cal.suggest || {};
  const p = defaultPar();
  return {
    mnbt: sg.mnbt || 8192,
    mns: cal.C0,
    mml: sg.mml || 8192,
    kvTokens: sg.kvTokens || 1000000000,
    blockSize: 16,
    chunked: true,
    longTh: 0,
    maxPP: 1,
    policy: "fcfs",
    srfTh: Math.max(1, Math.round(cal.isl)),
    longMaxWaitMs: 0,
    prefixCache: true,
    prefixHit: 0.8,
    mode: "closed",
    rate: Math.max(0.01, cal.lam),
    clientC: Math.max(1, Math.round(cal.C0)),
    reqNum: 0,
    pdMode,
    pParallel: { ...p },
    dParallel: { ...p },
  };
}

function applyParamsOverrides(base, over) {
  const p = { ...base, pParallel: { ...base.pParallel }, dParallel: { ...base.dParallel } };
  const o = over || {};
  if (o.mnbt != null || o.max_num_batched_tokens != null) {
    p.mnbt = clampRound(o.mnbt != null ? o.mnbt : o.max_num_batched_tokens, 16, p.mnbt);
  }
  if (o.mns != null || o.max_num_seqs != null) {
    p.mns = clampRound(o.mns != null ? o.mns : o.max_num_seqs, 1, p.mns);
  }
  if (o.mml != null || o.max_model_len != null) {
    p.mml = clampRound(o.mml != null ? o.mml : o.max_model_len, 64, p.mml);
  }
  if (o.kvTokens != null) p.kvTokens = clampRound(o.kvTokens, 1024, p.kvTokens);
  if (o.blockSize != null) p.blockSize = clampRound(o.blockSize, 1, p.blockSize);
  if (o.chunked != null) p.chunked = Boolean(o.chunked);
  if (o.longTh != null) p.longTh = clampRound(o.longTh, 0, p.longTh);
  if (o.policy) p.policy = o.policy === "srf" ? "srf" : "fcfs";
  if (o.mode) p.mode = (o.mode === "open" || o.mode === "rate") ? o.mode : "closed";
  if (o.rate != null) p.rate = Math.max(0.01, Number(o.rate));
  if (o.clientC != null || o.max_concurrency != null) {
    p.clientC = clampRound(o.clientC != null ? o.clientC : o.max_concurrency, 1, p.clientC);
  }
  if (o.reqNum != null) p.reqNum = clampRound(o.reqNum, 0, p.reqNum);
  if (o.pdMode) p.pdMode = o.pdMode === "disagg" ? "disagg" : "colocated";
  if (o.pParallel) p.pParallel = Object.assign({ ...p.pParallel }, o.pParallel);
  if (o.dParallel) p.dParallel = Object.assign({ ...p.dParallel }, o.dParallel);
  return p;
}

export function slimMetrics(m) {
  if (!m) return null;
  return {
    n: m.n, done: m.done, capped: m.capped, preempts: m.preempts,
    breakReason: m.breakReason, simDur: m.simDur,
    ttftMean: m.ttftMean, ttftP50: m.ttftP50, ttftP90: m.ttftP90, ttftP99: m.ttftP99,
    tpotMean: m.tpotMean, tpotP50: m.tpotP50, tpotP90: m.tpotP90,
    e2eMean: m.e2eMean, e2eP50: m.e2eP50,
    throughput: m.throughput, outTok: m.outTok,
  };
}

export async function devicePhasesFor(loaded) {
  if (!loaded.manifest.profiling) return null;
  try {
    const layout = await getProfilingLayout(loaded);
    const state = await buildProfilingState(loaded, layout, []);
    const P = await import("./profiling.js");
    const apis = P.loadProfilingApis();
    const phases = apis.profiling.withState(state).get_phase_timings({});
    return phases && !phases.error ? {
      nPrefill: phases.nPrefill, nDecode: phases.nDecode,
      prefill: phases.prefill, decode: phases.decode,
      mixedPrefillMayIncludeDecode: !!phases.mixedPrefillMayIncludeDecode,
    } : null;
  } catch {
    return null;
  }
}

export async function parseSchedulerPlot(loaded, entry) {
  return loadSchedulerParser().parseAisbenchHtml(await readPlotText(loaded, entry));
}

export async function parseSchedulerStats(loaded, entry) {
  return loadSchedulerParser().parseAisbenchText(await readStatsText(loaded, entry));
}

export async function prepareScheduler(loaded) {
  const bundle = await loadServiceLogBundle(loaded);
  const section = loaded.manifest.serviceLog;
  const hasPlotSpec = Boolean(section && typeof section === "object" && section.plot);
  const hasProfiling = Boolean(loaded.manifest.profiling);
  const pdMode = bundle.pdMode || "colocated";
  const logPresent = (slot) => Boolean(slot && slot.found && Object.keys(slot.found).length);
  const hasAnyLog = logPresent(bundle.log) || logPresent(bundle.logP) || logPresent(bundle.logD);
  const baseState = {
    ready: false,
    dataset: null,
    nReqs: null,
    C0: null,
    lam: null,
    isl: null,
    hasLog: hasAnyLog,
    hasObsStats: false,
    pdMode,
    precision: {
      tier: "none",
      pdMode,
      hasProfiling,
      hasPlot: false,
      deviceTable: false,
      devicePhases: null,
    },
    mounted: {
      log: logPresent(bundle.log),
      logP: logPresent(bundle.logP),
      logD: logPresent(bundle.logD),
      plot: false,
      stats: false,
      pdMode,
    },
    params: null,
    metrics: null,
    error: null,
    warnings: [...bundle.errors],
  };
  if (!section || !hasPlotSpec) {
    baseState.error = "当前数据组未挂载请求分布图";
    baseState.precision.devicePhases = await devicePhasesFor(loaded);
    return { state: baseState };
  }
  let ds;
  try {
    ds = await parseSchedulerPlot(loaded, section.plot);
  } catch (error) {
    baseState.error = error instanceof ToolError ? error.message : "请求分布图解析失败";
    baseState.warnings.push(baseState.error);
    baseState.precision.devicePhases = await devicePhasesFor(loaded);
    return { state: baseState };
  }
  baseState.mounted.plot = true;
  baseState.dataset = section.plot && typeof section.plot === "object" && section.plot.name
    ? String(section.plot.name) : "请求分布图";
  baseState.nReqs = ds.requests.length;
  baseState.precision.tier = hasProfiling ? "hybrid" : "scheduler";
  baseState.precision.hasPlot = true;

  const VPE = loadEngine();
  const initialOpts = defaultCalibrationOpts();
  const cal0 = VPE.calibrate(ds, initialOpts);
  if (!cal0) {
    baseState.error = "请求分布图没有可用的请求数据";
    baseState.precision.devicePhases = await devicePhasesFor(loaded);
    return { state: baseState };
  }
  let params = suggestParams(cal0, pdMode);
  const logFound = {};
  const logEntries = [];
  if (pdMode === "disagg") {
    if (logPresent(bundle.logP)) { logEntries.push(["P", bundle.logP]); logFound.P = true; }
    if (logPresent(bundle.logD)) { logEntries.push(["D", bundle.logD]); logFound.D = true; }
    if (logPresent(bundle.log) && !logFound.P && !logFound.D) logEntries.push(["mixed", bundle.log]);
  } else if (logPresent(bundle.log)) {
    logEntries.push(["mixed", bundle.log]);
    logFound.mixed = true;
  }
  const logState = { params, pdMode, logFound: {} };
  for (const [role, slot] of logEntries) {
    if (role === "P" && logFound.D) logState.logFound.D = true;
    applyLogParams(logState, slot.found, role);
    if (role === "P") logState.logFound.P = true;
    else if (role === "D") logState.logFound.D = true;
    else logState.logFound.mixed = true;
  }
  params = logState.params;
  if (pdMode !== "disagg") params.dParallel = { ...params.pParallel };

  let stats = null;
  const statsSpec = section.stats;
  if (statsSpec) {
    try {
      stats = await parseSchedulerStats(loaded, statsSpec);
      if (!stats) baseState.warnings.push("aisbench 实测结果未能识别");
    } catch (error) {
      baseState.warnings.push(error instanceof ToolError ? error.message : "aisbench 实测结果读取失败");
    }
  }
  const calOpts = { ...initialOpts };
  if (stats) {
    baseState.hasObsStats = true;
    baseState.mounted.stats = true;
    if (stats.tpot && stats.tpot.mean != null) {
      calOpts.tpot = stats.tpot.mean * (stats.tpot.unit === "s" ? 1 : 0.001);
    }
    if (stats.isl && stats.isl.mean != null) calOpts.isl = Math.max(16, Math.round(stats.isl.mean));
    if (stats.osl && stats.osl.mean != null) calOpts.osl = Math.max(1, Math.round(stats.osl.mean));
    if (stats.requestRate != null && Number.isFinite(stats.requestRate) && stats.requestRate >= 0) {
      params.rate = Math.max(0.01, +Number(stats.requestRate).toFixed(4));
    }
    if (stats.common && stats.common.maxConc != null && stats.common.maxConc > 0) {
      params.clientC = Math.round(stats.common.maxConc);
    }
    const nObs = stats.common && stats.common.n != null ? stats.common.n : stats.n;
    if (nObs != null && nObs > 0) params.reqNum = Math.round(nObs);
  }
  const cal = VPE.calibrate(ds, calOpts) || cal0;
  if (stats && anchorOk(cal, stats)) {
    const obsTtft = stats.ttft.mean * (stats.ttft.unit === "s" ? 1 : 0.001);
    const obsTpot = stats.tpot.mean * (stats.tpot.unit === "s" ? 1 : 0.001);
    VPE.calibrateSpeed(cal, params, { ttftMean: obsTtft, tpotMean: obsTpot });
  }
  baseState.ready = true;
  baseState.C0 = cal.C0;
  baseState.lam = cal.lam;
  baseState.isl = cal.isl;
  baseState.hasLog = logEntries.length > 0;
  baseState.precision.devicePhases = await devicePhasesFor(loaded);
  const { perToken, perTokenDec, perTokenPre, speedCalib } = cal;
  const calibration = { options: calOpts, speed: { perToken, perTokenDec, perTokenPre, speedCalib } };
  function simulate(overrides) {
    const finalParams = applyParamsOverrides(params, overrides);
    try {
      const metrics = slimMetrics(VPE.simulate(cal, finalParams)?.metrics);
      const error = metrics?.breakReason === "all_done" ? null : metrics?.breakReason ?? null;
      return { params: finalParams, metrics, error };
    } catch (error) {
      throw new ToolError("simulate_failed", "调度仿真失败：" + (error instanceof Error ? error.message : "引擎异常"));
    }
  }
  return { state: baseState, simulate, calibration };
}

export async function buildSchedulerState(loaded, overrides = {}) {
  const { state, simulate } = await prepareScheduler(loaded);
  return simulate ? { ...state, ...simulate(overrides) } : state;
}

export async function schedulerServiceLogContext(loaded, bundle) {
  const { serviceLogContext } = await import("./service-log.js");
  return serviceLogContext(loaded, bundle);
}

export { serviceLogSnapshot };
