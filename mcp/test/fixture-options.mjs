import { existsSync } from "node:fs";
import path from "node:path";
import { HOST_FIXTURE_DIR, PROFILING_ZIP, SCHEDULER_FIXTURE_DIR } from "./fixtures.mjs";

function options(paths) {
  return { skip: paths.every(file => existsSync(file)) ? false : "缺少本地采集样本，见 README 的测试说明" };
}

const scheduler = ["gsm8kdataset_plot.html", "aisbench.log", "log2.log"]
  .map(file => path.join(SCHEDULER_FIXTURE_DIR, file));

export const fixtureOptions = {
  profiling: options([PROFILING_ZIP]),
  scheduler: options(scheduler),
  profilingAndScheduler: options([PROFILING_ZIP, ...scheduler]),
  hostTable: options([path.join(HOST_FIXTURE_DIR, "cpu_trace_all.host-analysis.xlsx")]),
};
