/* analysis.js — 移植自 kv-cache-analyse/scripts/kvcap/analysis.py
   前缀命中率并发扫描 + EP-aware per-rank 权重分片。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const { roundN } = KVC.util;

  /** 前缀命中率 → 有效并发扫描(per-rank,不与 max_num_seqs 取 min)。 */
  function effectiveConcurrency(kvCacheSize, inputLen, outputLen, maxNumSeqs, hitRates, meta) {
    if (meta === undefined) meta = {};
    const il = Math.trunc(inputLen || 0);
    const ol = Math.trunc(outputLen || 0);
    const ks = Math.trunc(kvCacheSize || 0);
    const sweep = [];
    for (const p of hitRates) {
      const denom = il * (1 - p) + ol;
      // denom==0 仅当 output_len==0 且 p==1.0 → 回退 ks。
      const raw = denom > 0 ? (ks - il * p) / denom : ks;
      sweep.push({
        hit_rate: p,
        raw_concurrency: roundN(raw, 4),
        effective_concurrency: raw >= 0 ? Math.floor(raw) : 0,
      });
    }
    return {
      kv_cache_size: ks,
      kv_cache_size_source: meta.kvCacheSizeSource || "",
      max_num_seqs: Math.trunc(maxNumSeqs || 0),
      max_num_seqs_source: meta.maxNumSeqsSource || "",
      input_len: il,
      output_len: ol,
      hit_rates: hitRates.slice(),
      sweep: sweep,
    };
  }

  KVC.analysis = { effectiveConcurrency };
})(globalThis);
