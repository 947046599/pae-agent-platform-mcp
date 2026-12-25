/* servicelog_map.js — 服务化日志 found → KV 预填 params（浏览器与 node 单测共用）。 */
(function (root) {
  'use strict';

  function mapFoundToParams(f) {
    if (!f || typeof f !== 'object') return null;
    var out = {};
    if (f.model) out.modelId = String(f.model).split('/').pop();
    if (f.dp != null) out.dp = f.dp;
    if (f.tp != null) out.tp = f.tp;
    if (f.pp != null) out.pp = f.pp;
    if (f.ep != null && f.enableEP !== false) out.ep = f.ep;
    if (f.mml != null) out.max_model_len = f.mml;
    if (f.mns != null) out.max_num_seqs = f.mns;
    if (f.mnbt != null) out.max_num_batched_tokens = f.mnbt;
    if (f.gpuMemUtil != null) out.gpu_memory_utilization = f.gpuMemUtil;
    if (f.blockSize != null) out.block_size = f.blockSize;
    if (f.specTokens != null) out.num_speculative_tokens = f.specTokens;
    if (f.prefixCaching === true || f.prefixCaching === false) out.prefix_caching = f.prefixCaching;
    if (f.asyncSched === true || f.asyncSched === false) out.async_scheduling = f.asyncSched;
    if (f.worldSize != null) out.world_size = f.worldSize;
    if (f.kvTokens != null) out.kv_tokens = f.kvTokens;
    if (f.maxConc != null) out.max_conc = f.maxConc;
    if (f.kvAvailGiB != null) out.kv_avail_gib = f.kvAvailGiB;
    if (f.weightsGb && f.weightsGb.length) out.weights_gb = f.weightsGb;
    if (f.npuHbmGiB != null) out.npu_hbm_gib = f.npuHbmGiB;
    else if (f.memLines && f.memLines.length) out.npu_hbm_gib = f.memLines[0].hbmTotal;
    if (f.weightsTakeGiB != null) out.weights_take_gib = f.weightsTakeGiB;
    if (f.nonTorchGiB != null) out.non_torch_gib = f.nonTorchGiB;
    if (f.memLines && f.memLines.length) out.mem_lines = f.memLines;
    return Object.keys(out).length ? out : null;
  }

  function pickLogRecord(cur) {
    if (!cur || typeof cur !== 'object') return { rec: null, slot: null };
    function hit(rec, slot) {
      return rec && rec.found ? { rec: rec, slot: slot } : null;
    }
    var picked = null;
    if (cur.pdMode === 'disagg') {
      picked = hit(cur.logD, 'logD') || hit(cur.logP, 'logP');
    } else {
      picked = hit(cur.log, 'log');
    }
    if (picked) return picked;
    if (cur.logAny && cur.logAny.found) {
      var rec = cur.logAny;
      var slot = 'logAny';
      if (cur.log === rec) slot = 'log';
      else if (cur.logD === rec) slot = 'logD';
      else if (cur.logP === rec) slot = 'logP';
      return { rec: rec, slot: slot };
    }
    return hit(cur.logD, 'logD') || hit(cur.logP, 'logP') || hit(cur.log, 'log') || { rec: null, slot: null };
  }

  function contextFromSnapshot(cur) {
    var empty = {
      ready: false,
      group_id: cur && cur.group_id || null,
      group_name: (cur && cur.group_name) || '',
      pdMode: (cur && cur.pdMode) || null,
      slot: null,
      name: null,
      params: null
    };
    var picked = pickLogRecord(cur);
    if (!picked.rec) return empty;
    var params = mapFoundToParams(picked.rec.found);
    if (!params) return empty;
    return {
      ready: true,
      group_id: cur && cur.group_id || null,
      group_name: (cur && cur.group_name) || '',
      pdMode: (cur && cur.pdMode) || null,
      slot: picked.slot,
      name: picked.rec.name || null,
      params: params
    };
  }

  var api = {
    mapFoundToParams: mapFoundToParams,
    pickLogRecord: pickLogRecord,
    contextFromSnapshot: contextFromSnapshot
  };
  root.PA = root.PA || {};
  root.PA.servicelogMap = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : typeof window !== 'undefined' ? window : this);
