import { ToolError } from "../errors.js";

const micros = seconds => Math.round(seconds * 1e6);
const searchBudgetMs = 750;

function canCompare(metrics, baseline) {
  return metrics?.breakReason === "all_done" && metrics.done === metrics.n && metrics.capped === 0 &&
    metrics.done === baseline.done && metrics.outTok === baseline.outTok &&
    Number.isFinite(metrics.tpotMean) && metrics.tpotMean > 0 && Number.isFinite(metrics.tpotP90) &&
    Number.isFinite(metrics.ttftMean) && Number.isFinite(metrics.ttftP90) && Number.isFinite(metrics.throughput);
}

function candidates(params, requestCount, objective) {
  const cap = Math.min(params.clientC, requestCount);
  const fractions = objective === "ttft" ? [0.5, 0.75, 1.25, 1.5, 2, 3, 4, 8] : [0.5, 0.75, 1.25, 1.5, 2];
  const budgets = new Set([params.mnbt, ...fractions.map(fraction =>
    Math.min(65536, Math.max(256, Math.round(params.mnbt * fraction / 256) * 256)))]);
  const batches = new Set([params.mns, 1, 2, 3, 4, Math.ceil(cap / 2), Math.ceil(cap * 0.75), cap]
    .filter(count => count > 0 && (count <= cap || count === params.mns)));
  return [...budgets].flatMap(mnbt => [...batches].map(mns => ({ mnbt, mns, policy: params.policy })));
}

function compareLatency(a, b, objective) {
  return micros(a[objective + "Mean"]) - micros(b[objective + "Mean"]) ||
    micros(a[objective + "P90"]) - micros(b[objective + "P90"]);
}

function compare(a, b, base, objective) {
  const edits = result => ["mnbt", "mns", "policy"].filter(key => result.params[key] !== base[key]).length;
  return compareLatency(a.metrics, b.metrics, objective) ||
    b.metrics.throughput - a.metrics.throughput ||
    a.metrics.ttftMean - b.metrics.ttftMean ||
    edits(a) - edits(b) ||
    Math.abs(a.params.mnbt - base.mnbt) - Math.abs(b.params.mnbt - base.mnbt);
}

export function optimizeScheduler(simulate, limits, appliedParams) {
  const objective = limits.objective ?? "tpot";
  const baseline = simulate();
  if (!baseline.metrics || !canCompare(baseline.metrics, baseline.metrics)) {
    throw new ToolError("scheduler_baseline_incomplete", "基线未完成全部请求、发生截断或缺少可比较的时延指标，请先检查输入和显存配置");
  }
  const { params, metrics } = baseline;
  const eligible = [baseline];
  const previous = appliedParams ? simulate(appliedParams) : null;
  let tested = previous ? 2 : 1;
  const seen = new Set([params.mnbt + "/" + params.mns + "/" + params.policy]);
  let searchLimited = false;
  const deadline = performance.now() + searchBudgetMs;
  const trial = overrides => {
    if (performance.now() > deadline) {
      searchLimited = true;
      return;
    }
    const key = overrides.mnbt + "/" + overrides.mns + "/" + overrides.policy;
    if (seen.has(key)) return;
    seen.add(key);
    const result = simulate(overrides);
    tested++;
    if (canCompare(result.metrics, metrics) &&
        result.metrics.throughput >= metrics.throughput * (limits.min_throughput_ratio ?? 0) &&
        result.metrics.ttftMean <= metrics.ttftMean * (limits.max_ttft_ratio ?? Infinity)) eligible.push(result);
  };
  for (const candidate of candidates(params, metrics.n, objective)) trial(candidate);
  const alternate = params.policy === "fcfs" ? "srf" : "fcfs";
  const rank = (a, b) => compare(a, b, params, objective);
  eligible.sort(rank);
  for (const { params: candidate } of eligible.slice(0, 4)) {
    trial({ mnbt: candidate.mnbt, mns: candidate.mns, policy: alternate });
    if (objective === "ttft") {
      trial({ mnbt: Math.max(256, candidate.mnbt - 256), mns: candidate.mns, policy: candidate.policy });
      trial({ mnbt: Math.min(65536, candidate.mnbt + 256), mns: candidate.mns, policy: candidate.policy });
    }
  }
  eligible.sort(rank);
  const best = eligible[0];
  const reference = canCompare(previous?.metrics, metrics) ? previous : baseline;
  const improved = compareLatency(best.metrics, reference.metrics, objective) < 0;
  return { objective, baseline, previous, best, improved, tested, searchLimited };
}
