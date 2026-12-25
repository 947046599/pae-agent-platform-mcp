import { randomUUID } from "node:crypto";
import { ToolError } from "../errors.js";
import { loadGroup } from "../groups.js";
import { prepareScheduler } from "../lib/scheduler.js";
import { optimizeScheduler } from "../lib/scheduler-tuning.js";

const tuningByGroup = new Map();

export function currentSchedulerTuning(loaded) {
  const saved = tuningByGroup.get(loaded.dir);
  return saved?.manifestStamp === loaded.manifestStamp ? saved.tuning : null;
}

async function applyTuning(group, loaded, prepared, comparison) {
  const current = await loadGroup(group);
  if (current.dir !== loaded.dir || current.manifestStamp !== loaded.manifestStamp) {
    throw new ToolError("scheduler_group_changed", "调优期间当前组或挂载发生变化，请重新运行调优");
  }
  const tuning = {
    revision: randomUUID(),
    objective: comparison.objective,
    params: comparison.best.params,
    baseline: comparison.baseline.params,
    calibration: prepared.calibration,
  };
  tuningByGroup.delete(loaded.dir);
  if (tuningByGroup.size >= 64) tuningByGroup.delete(tuningByGroup.keys().next().value);
  tuningByGroup.set(loaded.dir, { manifestStamp: current.manifestStamp, tuning });
  return tuning.revision;
}

export async function handleOptimizeScheduler(args) {
  const loaded = await loadGroup(args.group);
  const prepared = await prepareScheduler(loaded);
  if (!prepared.simulate) throw new ToolError("missing_data", prepared.state.error || "请为数据组挂载请求分布图");

  const comparison = optimizeScheduler(prepared.simulate, args, currentSchedulerTuning(loaded)?.params);
  const canApply = args.apply && comparison.improved && prepared.state.pdMode === "colocated";
  const revision = canApply ? await applyTuning(args.group, loaded, prepared, comparison) : null;
  const warnings = [...prepared.state.warnings];
  if (prepared.state.pdMode === "disagg") {
    warnings.push("当前引擎以统一调度近似 P/D 分离，结果仅供比较，未自动应用");
  }
  return {
    ok: true, group: loaded.group, applied: Boolean(revision), revision, view: "/workbench?view=scheduler&group=" + encodeURIComponent(loaded.group),
    unit: "s", precision: prepared.state.precision, warnings, ...comparison,
  };
}
