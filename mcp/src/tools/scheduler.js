import { ToolError } from "../errors.js";
import { loadGroup } from "../groups.js";
import { buildSchedulerState } from "../lib/scheduler.js";
import { loadServiceLogBundle, serviceLogContext } from "../lib/service-log.js";

function sectionPresent(loaded) {
  return Boolean(loaded.manifest.serviceLog && typeof loaded.manifest.serviceLog === "object"
    && !Array.isArray(loaded.manifest.serviceLog));
}

export async function handlerGetServiceLogContext(args) {
  const loaded = await loadGroup(args.group);
  const bundle = await loadServiceLogBundle(loaded);
  const context = serviceLogContext(loaded, bundle);
  return {
    ok: true,
    group: loaded.group,
    name: loaded.manifest.name || loaded.group,
    ...context,
  };
}

export async function handlerGetSchedulerContext(args) {
  const loaded = await loadGroup(args.group);
  if (!sectionPresent(loaded)) {
    throw new ToolError("missing_data", "该数据组未挂载调度数据（清单缺少 serviceLog 的 plot/log/stats 配置）");
  }
  const state = await buildSchedulerState(loaded, {});
  return { ok: true, group: loaded.group, name: loaded.manifest.name || loaded.group, ...state };
}

export async function handlerSimulateScheduler(args) {
  const snapshot = args.__workbenchContext;
  const loaded = await loadGroup(args.group || snapshot?.group);
  if (!sectionPresent(loaded)) {
    throw new ToolError("missing_data", "该数据组未挂载调度数据（清单缺少 serviceLog 的 plot/log/stats 配置）");
  }
  const overrides = {};
  const pageDefaults = {
    mnbt: "mnbt",
    mns: "mns",
    mml: "max_model_len",
    kvTokens: "kvTokens",
    mode: "mode",
    rate: "rate",
    clientC: "clientC",
    policy: "policy",
  };
  for (const [pageKey, toolKey] of Object.entries(pageDefaults)) {
    const value = snapshot?.params?.[pageKey];
    if (value !== undefined && value !== null) overrides[toolKey] = value;
  }
  for (const key of ["mnbt", "max_num_batched_tokens", "mns", "max_num_seqs", "max_model_len",
    "kvTokens", "mode", "rate", "clientC", "max_concurrency", "policy"]) {
    if (args[key] !== undefined && args[key] !== null) overrides[key] = args[key];
  }
  const state = await buildSchedulerState(loaded, overrides);
  if (!state.ready) {
    throw new ToolError("missing_data", state.error || "当前数据组未挂载请求分布图");
  }
  return { ok: true, group: loaded.group, name: loaded.manifest.name || loaded.group, ...state };
}
