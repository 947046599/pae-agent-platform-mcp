function finiteNumber(value) {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function keepTotalAliases(target, legacyKey, totalKey, perRankKey, dp) {
  const total = finiteNumber(target[totalKey]) ?? finiteNumber(target[legacyKey]);
  if (total === undefined) return;
  target[totalKey] = total;
  target[legacyKey] = total;
  if (finiteNumber(target[perRankKey]) === undefined) {
    target[perRankKey] = Math.floor(total / dp);
  }
}

export function canonicalMemoryResult(result) {
  if (!result || typeof result !== "object" || Array.isArray(result)) return result;
  const concurrency = result.concurrency;
  if (!concurrency || typeof concurrency !== "object" || Array.isArray(concurrency)) return result;
  const configuredDp = finiteNumber(result.combo?.dp);
  const dp = configuredDp === undefined ? 1 : Math.max(1, Math.trunc(configuredDp));
  const next = { ...concurrency };
  keepTotalAliases(next, "effective", "effective_total", "effective_per_rank", dp);
  keepTotalAliases(next, "memory", "memory_total", "memory_per_rank", dp);
  keepTotalAliases(next, "max_num_seqs", "max_num_seqs_total", "max_num_seqs_per_rank", dp);
  return { ...result, concurrency: next };
}
